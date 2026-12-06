//! Exact sampling (greedy + temperature / top_k / top_p) and exact speculative verification for Qwen4: with the drafts
//! verified by rejection sampling against the filtered target distribution, the emitted tokens follow that distribution
//! (the tests below check it). top_k <= 0 is off (the OpenAI / vLLM convention): the whole vocabulary, softmax on the GPU.
use tch::{Device, Kind, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i64,
    pub seed: u64,
}

/// Greedy, with the request defaults of serve.rs for the rest (seed 0 = a request without a seed).
impl Default for SampleParams {
    fn default() -> Self {
        SampleParams { temperature: 0.0, top_p: 0.95, top_k: 20, seed: 0 }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f64(seed: u64, pos: u64, salt: u64) -> f64 {
    let h = splitmix64(seed ^ pos.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt.wrapping_mul(0xd6e8_feb8_6659_fd93));
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Convert sorted descending top-k `(vals, ids)` into filtered probabilities `(probs, ids)` with temperature + top_p.
fn filter_probs(vals: &[f32], ids: &[i64], temp: f32, top_p: f32) -> (Vec<f32>, Vec<i64>) {
    let n = vals.len();
    let inv_t = 1.0f32 / temp.max(1e-6);
    let max_v = vals[0];
    let mut probs = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for &v in vals {
        let e = (((v - max_v) * inv_t) as f64).exp();
        probs.push(e as f32);
        sum += e;
    }
    let inv_s = (1.0 / sum) as f32;
    for p in &mut probs { *p *= inv_s; }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        probs.truncate(keep);
        let s: f32 = probs.iter().sum();
        if s > 0.0 {
            for p in &mut probs { *p /= s; }
        }
        return (probs, ids[..keep].to_vec());
    }
    (probs, ids.to_vec())
}

fn draw_cat(probs: &[f32], ids: &[i64], u: f64) -> i64 {
    let mut cum = 0.0f64;
    for (&p, &id) in probs.iter().zip(ids) {
        cum += p as f64;
        if u < cum { return id; }
    }
    *ids.last().unwrap()
}

/// Candidate distribution `(probs, ids)` of each row of `logits [rows, VOCAB]` after temperature, top_k and top_p,
/// renormalised. top_k > 0: softmax over the top_k logits, then top_p over those (the order vLLM applies; the
/// default top_k 20 keeps this a 20-entry host copy per row). top_k <= 0: softmax over the whole vocabulary on the GPU;
/// with top_p < 1 only the sorted nucleus comes to the host (token j stays while the mass before it is < top_p, the rule
/// of `filter_probs`), else the whole row does.
fn candidates(logits: &Tensor, p: SampleParams) -> Vec<(Vec<f32>, Vec<i64>)> {
    let (rows, v) = (logits.size()[0] as usize, logits.size()[1]);
    let host_f = |t: &Tensor| Vec::<f32>::try_from(t.to_kind(Kind::Float).to_device(Device::Cpu).contiguous().view([-1])).unwrap();
    let host_i = |t: &Tensor| Vec::<i64>::try_from(t.to_kind(Kind::Int64).to_device(Device::Cpu).contiguous().view([-1])).unwrap();
    if p.top_k > 0 {
        let k = p.top_k.min(v);
        let (tv, ti) = logits.topk(k, -1, true, true);
        let (vals, ids, k) = (host_f(&tv), host_i(&ti), k as usize);
        return (0..rows).map(|r| filter_probs(&vals[r * k..(r + 1) * k], &ids[r * k..(r + 1) * k], p.temperature, p.top_p)).collect();
    }
    let probs = (logits.to_kind(Kind::Float) / p.temperature.max(1e-6) as f64).softmax(-1, Kind::Float);
    let renorm = |mut pr: Vec<f32>| { let s: f64 = pr.iter().map(|&x| x as f64).sum(); if s > 0.0 { for x in &mut pr { *x = (*x as f64 / s) as f32; } } pr };
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let (sp, si) = probs.sort(-1, true);
        let keep = host_i(&(sp.cumsum(-1, Kind::Float) - &sp).lt(p.top_p as f64).sum_dim_intlist(-1, false, Kind::Int64));
        let k = keep.iter().copied().max().unwrap_or(1).max(1);
        let (vals, ids, w) = (host_f(&sp.narrow(1, 0, k)), host_i(&si.narrow(1, 0, k)), k as usize);
        return (0..rows).map(|r| {
            let n = (keep[r].max(1) as usize).min(w);
            (renorm(vals[r * w..r * w + n].to_vec()), ids[r * w..r * w + n].to_vec())
        }).collect();
    }
    let vals = host_f(&probs);
    let w = v as usize;
    (0..rows).map(|r| (renorm(vals[r * w..(r + 1) * w].to_vec()), (0..v).collect())).collect()
}

/// Sample one token from a `[1, VOCAB]` logits tensor.
pub fn sample_one(logits: &Tensor, params: SampleParams, pos: u64) -> i64 {
    if params.temperature <= 0.0 {
        return i64::try_from(logits.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
    }
    let (probs, ids) = candidates(logits, params).swap_remove(0);
    draw_cat(&probs, &ids, uniform_f64(params.seed, pos, 1))
}

/// Exact speculative verification of `drafts` (length `k`) against target `logits [k+1, VOCAB]`.
/// Returns `(accepted_drafts: usize, emitted_tokens: Vec<i64>)` where `emitted_tokens` has length `accepted_drafts + 1`
/// (the accepted draft tokens followed by the bonus/corrected token).
pub fn verify_drafts(logits: &Tensor, drafts: &[i64], params: SampleParams, pos0: u64) -> (usize, Vec<i64>) {
    let k = drafts.len();
    assert_eq!(logits.size()[0], (k + 1) as i64);

    if params.temperature <= 0.0 {
        let picks: Vec<i64> = Vec::try_from(logits.argmax(-1, false).to_device(Device::Cpu)).unwrap();
        let mut out = Vec::with_capacity(k + 1);
        for i in 0..k {
            if picks[i] == drafts[i] {
                out.push(drafts[i]);
            } else {
                out.push(picks[i]);
                return (i, out);
            }
        }
        out.push(picks[k]);
        return (k, out);
    }

    // Rejection sampling for the deterministic drafter q = 1_{d_i}: accept d_i with probability p(d_i), else sample the
    // residual p(v) / (1 - p(d_i)), v != d_i. The emitted token then follows p exactly.
    let mut rows = candidates(logits, params);
    let mut out = Vec::with_capacity(k + 1);
    for i in 0..k {
        let (probs, fids) = &mut rows[i];
        let d = drafts[i];
        let hit = fids.iter().position(|&id| id == d);
        let p_d = hit.map_or(0.0f64, |j| probs[j] as f64);
        let u = uniform_f64(params.seed, pos0 + i as u64, 1);
        if u < p_d {
            out.push(d);
        } else {
            // Sample from residual (target with d zeroed out)
            if let Some(j) = hit {
                probs[j] = 0.0;
                let rem: f32 = probs.iter().sum();
                if rem > 0.0 {
                    for p in probs.iter_mut() { *p /= rem; }
                } else {
                    probs[j] = 1.0; // degenerate p_d == 1.0 edge case
                }
            }
            let u2 = uniform_f64(params.seed, pos0 + i as u64, 2);
            out.push(draw_cat(probs, fids, u2));
            return (i, out);
        }
    }
    // All k drafts accepted -> sample bonus token from row k
    let (probs, fids) = &rows[k];
    out.push(draw_cat(probs, fids, uniform_f64(params.seed, pos0 + k as u64, 1)));
    (k, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(rows: &[&[f32]]) -> Tensor {
        let v = rows[0].len() as i64;
        Tensor::from_slice(&rows.concat()).view([rows.len() as i64, v])
    }

    /// Target distribution of one row: the reference softmax / top_k / top_p, independent of `candidates`.
    fn target(row: &[f32], p: SampleParams) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        let k = if p.top_k > 0 { (p.top_k as usize).min(row.len()) } else { row.len() };
        let e: Vec<f64> = idx[..k].iter().map(|&i| ((row[i] - row[idx[0]]) as f64 / p.temperature as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        let (mut keep, mut cum) = (0, 0.0);
        for x in &e { keep += 1; cum += x / s; if cum >= p.top_p as f64 { break; } }
        let s2: f64 = e[..keep].iter().sum();
        let mut out = vec![0.0; row.len()];
        for j in 0..keep { out[idx[j]] = e[j] / s2; }
        out
    }

    #[test]
    fn greedy_accepts_matching_prefix() {
        let l = logits(&[&[0., 5., 1.], &[3., 0., 1.], &[0., 1., 4.], &[2., 0., 0.]]);
        let p = SampleParams::default();
        assert_eq!(verify_drafts(&l, &[1, 0, 2], p, 0), (3, vec![1, 0, 2, 0]));
        assert_eq!(verify_drafts(&l, &[1, 2, 2], p, 0), (1, vec![1, 0]));
        assert_eq!(verify_drafts(&l, &[0, 0, 2], p, 0), (0, vec![1]));
    }

    /// The first emitted token of a speculative round follows the filtered target distribution whatever the draft is:
    /// a likely draft, an unlikely one, and one outside the top_k / top_p set (never accepted).
    #[test]
    fn rejection_sampling_is_exact() {
        let row: [f32; 8] = [2.0, 1.5, 1.4, 0.3, 0.0, -0.5, -1.0, -3.0];
        let next: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let l = logits(&[&row, &next]);
        let n = 40_000u64;
        for (top_k, top_p) in [(0, 1.0), (0, 0.8), (4, 1.0), (3, 0.9)] {
            let p = SampleParams { temperature: 0.8, top_p, top_k, seed: 0 };
            let want = target(&row, p);
            for d in [0i64, 2, 6] {
                let mut hist = [0u32; 8];
                for seed in 0..n {
                    let (_, out) = verify_drafts(&l, &[d], SampleParams { seed, ..p }, 7);
                    hist[out[0] as usize] += 1;
                }
                for t in 0..8 {
                    let got = hist[t] as f64 / n as f64;
                    assert!((got - want[t]).abs() < 0.01, "top_k {top_k} top_p {top_p} draft {d}: token {t} {got:.4} vs {:.4}", want[t]);
                }
            }
        }
    }

    #[test]
    fn sample_one_follows_target() {
        let row: [f32; 6] = [1.0, 0.8, 0.2, 0.0, -1.0, -2.0];
        let l = logits(&[&row]);
        let n = 40_000u64;
        for (top_k, top_p) in [(0, 1.0), (0, 0.7), (3, 1.0)] {
            let p = SampleParams { temperature: 1.0, top_p, top_k, seed: 0 };
            let want = target(&row, p);
            let mut hist = [0u32; 6];
            for seed in 0..n { hist[sample_one(&l, SampleParams { seed, ..p }, 3) as usize] += 1; }
            for t in 0..6 {
                assert!((hist[t] as f64 / n as f64 - want[t]).abs() < 0.01, "top_k {top_k} top_p {top_p}: token {t}");
            }
        }
    }
}
