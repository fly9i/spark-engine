//! CUDA-graph decoder for one sequence store: the speculative round runs as graph replays only.
//!   verify  : target forward of [next, d1..dk] (k + 1 rows, state not written)
//!   commit n: replay of the first n verify rows into the GDN states / conv windows / PLE window (n = 1..k+1)
//!   mtp n   : MTP forward of n rows (n = 1 for draft steps, 1..k+1 for the catch-up)
//!   batch   : 1..8 sequences together (k + 1 rows each): verify, one commit graph whose per-sequence accepted
//!             row counts are read from a device buffer, and the MTP chain (catch-up on the verify stacks, then
//!             k - 1 draft steps with on-device argmax) that yields the next round's drafts
//! Inputs (ids, position, packed PLE rings, MTP hidden stacks) are copied into fixed buffers before a replay;
//! outputs stay in the graphs' pools and are read before the next replay of the same graph.
use super::cfg;
use super::model::{Model, Pending, Pick, Seq, H};
use crate::tp::graph;
use tch::{Device, Kind, Tensor};

/// Copy into a fixed (graph input) buffer: tch's copy_ wants &mut, the buffer handle is shared.
fn put(dst: &Tensor, src: &Tensor) { let mut d = dst.shallow_clone(); d.copy_(src); }

fn dev() -> Device { Device::Cuda(0) }

pub struct Verify { g: graph::Owned, ids: Tensor, pos: Tensor, packed: Option<Tensor>, pub logits: Tensor, pub x: Tensor, pend: Pending }
pub struct MtpG { g: graph::Owned, hidden: Tensor, ids: Tensor, pos: Tensor, pub logits: Tensor, pub x: Tensor }

pub struct Decoder { pub k: usize, verify: Verify, commits: Vec<graph::Owned>, mtp: Vec<MtpG> }

/// Capture into the memory pool shared by all batch graphs (they replay one after another; every tensor read across
/// graphs is kept alive by its owner), with one cuBLAS workspace for all graphs.
pub(crate) fn capture_shared<T>(f: impl FnOnce() -> T) -> (graph::Owned, T) {
    extern "C" { fn rs_graph_begin_pool(key: i64) -> i32; }
    fn cap<T>(f: impl FnOnce() -> T) -> (graph::Owned, T) {
        tch::Cuda::synchronize(0);
        assert_eq!(unsafe { rs_graph_begin_pool(1) }, 0, "graph begin");
        let out = f();
        graph::end().expect("graph end");
        (graph::Owned::take(), out)
    }
    std::env::set_var("GLM53_GRAPH_SHARED_WS", "1");
    // a pool whose graphs are all gone cannot be captured into again: one small graph keeps it for the process
    static KEEPER: std::sync::Once = std::sync::Once::new();
    KEEPER.call_once(|| {
        let t = Tensor::zeros([1], (Kind::Float, dev()));
        let (g, ()) = cap(|| { let _ = t.shallow_clone().fill_(1.0); });
        std::mem::forget(g);
        std::mem::forget(t);
    });
    cap(f)
}

/// (allocated, reserved) bytes of the CUDA caching allocator
pub fn cuda_mem() -> (i64, i64) {
    extern "C" { fn rs_cuda_memory(a: *mut i64, r: *mut i64); }
    let (mut a, mut r) = (0, 0);
    unsafe { rs_cuda_memory(&mut a, &mut r) };
    (a, r)
}

fn capture<T>(f: impl FnOnce() -> T) -> (graph::Owned, T) {
    tch::Cuda::synchronize(0);
    graph::begin().expect("graph begin");
    let out = f();
    graph::end().expect("graph end");
    (graph::Owned::take(), out)
}

impl Decoder {
    /// Capture all graphs for `seq` (its tensors are baked in: the store must keep them, `Model::reset` zeroes in place).
    pub fn capture(m: &Model, seq: &mut Seq, k: usize) -> Self {
        let r = k as i64 + 1;
        let ids = Tensor::zeros([r], (Kind::Int64, dev()));
        let pos = Tensor::zeros([1], (Kind::Int, dev()));
        let packed = m.ple_row_bytes().map(|b| Tensor::zeros([r * b], (Kind::Uint8, dev())));
        assert!(seq.pending.is_none());
        let (g, (logits, x)) = capture(|| m.run_dev(seq, &ids, &pos, packed.as_ref(), r, false, false));
        let pend = seq.pending.take().expect("verify capture leaves the pending inputs");
        let verify = Verify { g, ids, pos, packed, logits, x, pend };
        let mut commits = Vec::new();
        for n in 1..=r {
            let (g, ()) = capture(|| m.commit_with(seq, &verify.pend, n));
            commits.push(g);
        }
        let mut mtp = Vec::new();
        if m.mtp.is_some() {
            for n in 1..=r {
                let hidden = Tensor::zeros([n, H, cfg::d()], (Kind::Float, dev()));
                let ids = Tensor::zeros([n], (Kind::Int64, dev()));
                let pos = Tensor::zeros([1], (Kind::Int, dev()));
                let (g, (logits, x)) = capture(|| m.mtp_dev(seq, &hidden, &ids, &pos, true));
                mtp.push(MtpG { g, hidden, ids, pos, logits, x });
            }
        }
        Decoder { k, verify, commits, mtp }
    }

    /// Verify rows [next, drafts..] at the sequence position (state untouched); returns (logits [k+1, V], stacks).
    pub fn verify(&self, m: &Model, seq: &Seq, rows: &[i64]) -> (&Tensor, &Tensor) {
        assert_eq!(rows.len(), self.k + 1);
        let v = &self.verify;
        put(&v.ids, &Tensor::from_slice(rows));
        put(&v.pos, &Tensor::from_slice(&[seq.pos as i32]));
        if let (Some(buf), Some(h)) = (&v.packed, m.ple_pack(seq, rows)) { put(buf, &Tensor::from_slice(&h)); }
        v.g.replay();
        (&v.logits, &v.x)
    }

    /// Accept the first n verify rows (device replay + host bookkeeping).
    pub fn commit(&self, seq: &mut Seq, rows: &[i64], n: usize) {
        self.commits[n - 1].replay();
        seq.ids.extend_from_slice(&rows[..n]);
        seq.pos += n as i64;
    }

    /// MTP forward of hidden [n, 4, 2560] (device) with next tokens `ids` at positions pos0..; returns
    /// (last-row logits [1, V], output stacks [n, 4, 2560]).
    pub fn mtp(&self, hidden: &Tensor, ids: &[i64], pos0: i64) -> (&Tensor, &Tensor) {
        let g = &self.mtp[ids.len() - 1];
        put(&g.hidden, hidden);
        put(&g.ids, &Tensor::from_slice(ids));
        put(&g.pos, &Tensor::from_slice(&[pos0 as i32]));
        g.g.replay();
        (&g.logits, &g.x)
    }
}

/// Draft length policy. QWEN_SPEC_CUMCONF=θ (default 0.7; L2: drafts only, the output is unchanged):
/// the chain keeps drafting while some sequence's product of draft confidences (draft-head softmax max) stays >= θ,
/// up to QWEN_SPEC_KMAX (default 10) drafts, and each sequence verifies its drafts up to the last one inside the product
/// bound. QWEN_SPEC_CUMCONF=0: QWEN_SPEC_K (default 3) drafts every round.
#[derive(Clone, Copy, Debug)]
pub struct Policy { pub k: usize, pub kmax: usize, pub theta: Option<f64>, pub all: bool, pub rate: Option<[f64; 3]>,
                    /// per-sequence verify widths in a batch (`ragged_on`); rag: (ms per verified row, ms per padding row)
                    pub ragged: bool, pub rag: [f64; 2] }
impl Policy {
    pub fn from_env() -> Self {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        let k = num("QWEN_SPEC_K").unwrap_or(3.0) as usize;
        let theta = Some(num("QWEN_SPEC_CUMCONF").unwrap_or(0.7)).filter(|&t| t > 0.0);
        let kmax = num("QWEN_SPEC_KMAX").map_or(if theta.is_some() { 10 } else { k }, |v| v as usize).max(1);
        Policy { k: k.max(1), kmax, theta, all: false, rate: None, ragged: false, rag: [0.0, 0.0] }
    }
    /// Most drafts a chain produces.
    pub fn cap(&self) -> usize { if self.theta.is_some() { self.kmax } else { self.k } }
    /// Calibrated draft confidence: the draft head's softmax maximum mapped to the measured acceptance rate by the
    /// piecewise-linear table QWEN_SPEC_CALIB ("c:p,c:p,..", ascending c; "fit" = CALIB; unset / "0" = identity, the default:
    /// 2026-10-07 θ 0.45 / 0.55 / 0.65 on calibrated confidences vs 0.7 on raw ones, same-process A/B over 10 prompts and
    /// B = 4: within +-2% either way, no consistent gain).
    pub fn cal(c: f64) -> f64 {
        static T: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
        let t = T.get_or_init(|| std::env::var("QWEN_SPEC_CALIB").map(|v| if v == "fit" { CALIB.to_string() } else { v }).unwrap_or_default().split(',')
            .filter_map(|kv| { let (a, b) = kv.split_once(':')?; Some((a.trim().parse().ok()?, b.trim().parse().ok()?)) }).collect());
        if t.is_empty() { return c; }
        if c <= t[0].0 { return t[0].1 * c / t[0].0.max(1e-9); }
        for w in t.windows(2) {
            if c <= w[1].0 { return w[0].1 + (w[1].1 - w[0].1) * (c - w[0].0) / (w[1].0 - w[0].0); }
        }
        t[t.len() - 1].1
    }
    /// The policy for b sequences verified together, within DEC_ROWS verify rows in total (the decode kernels take up
    /// to 64 rows per weight pass). Same-process A/B 2026-10-07 (B = 2 / 4, fixed k = 3 -> adaptive with the `all`
    /// rule): prose +1% / -0.5%, mixed prompts -1.3%, structured +36% / +13%; the `max` rule lost 6..25% on prose.
    /// QWEN_SPEC_CUMCONF_BATCH: unset = the single-sequence θ, a number in (0, 1) = its own θ, 0 = fixed k.
    pub fn for_batch(&self, b: usize) -> Policy {
        let mut p = *self;
        if b > 1 {
            match std::env::var("QWEN_SPEC_CUMCONF_BATCH").ok().map(|v| v.parse::<f64>().unwrap_or(0.0)) {
                None => {}
                Some(t) if t > 0.0 && t < 1.0 && p.theta.is_some() => p.theta = Some(t),
                Some(t) if t == 1.0 => {}
                _ => { p.theta = None; p.kmax = p.k; }
            }
            // QWEN_SPEC_BATCH_RULE=max: draft / verify as deep as the most confident sequence; default (all): at least
            // k, deeper only while every sequence is inside the bound
            p.all = std::env::var("QWEN_SPEC_BATCH_RULE").as_deref() != Ok("max");
        }
        if p.theta.is_some() { p.kmax = p.kmax.min((super::model::DEC_ROWS as usize / b).saturating_sub(1)).max(1); }
        // QWEN_SPEC_RATE (several sequences; read per batch policy): the verify width that maximizes the expected tokens per
        // round time, instead of the two-width `all` rule. Default "t": only in rounds with a sampled sequence (the caller
        // clears `rate` in all-greedy rounds); 1: every round; 0: off. 2026-10-28 fixed-seed service ABBA (outputs 30/30
        // identical): every round: c4 zh_prose T=1 +10.5%, story +4.9%, but the hash-map prose benchmark (T=0) C3 / C4 -2.0 / -2.7% (the
        // calibration overrates those drafts; one-step lookahead on drafting did not fix it); sampled rounds only: c4
        // zh_prose T=1 +11.9%, story +6.3%, qa -1.5%, T=0 rounds unchanged by construction.
        // QWEN_SPEC_RATE=t: only in rounds with a sampled sequence (the caller clears `rate` in all-greedy rounds)
        if b > 1 && p.theta.is_some() && std::env::var("QWEN_SPEC_RATE").as_deref() != Ok("0") {
            let c: Vec<f64> = std::env::var("QWEN_SPEC_COST").unwrap_or_else(|_| default_cost().into())
                .split(',').filter_map(|v| v.trim().parse().ok()).collect();
            assert_eq!(c.len(), 6, "QWEN_SPEC_COST: six numbers");
            let x = (b - 1) as f64;
            p.rate = Some([c[0] + c[1] * x, c[2] + c[3] * x, c[4] + c[5] * x]);
            p.rag[0] = c[3];
        }
        // M4c (Qwen4): 3+ sequences draft at most 2 (service sweep 2026-12-05: c4 kmax 2 37.6 vs 3: 37.1, 10: 36.3 tok/s per stream)
        if b >= 3 && q4_defaults() && std::env::var("QWEN_SPEC_KMAX").is_err() && p.theta.is_some() { p.kmax = p.kmax.min(2); p.k = p.k.min(p.kmax); }
        p.ragged = b > 1 && p.theta.is_some() && ragged_widths_on();
        p.rag[1] = pad_cost();
        p
    }
    /// The rate rule's costs for an all-greedy round of b sequences (QWEN_SPEC_COST_GREEDY, same form as QWEN_SPEC_COST):
    /// greedy rounds accept on the device (no host sync before the draft steps), so their fixed part is smaller.
    /// 2026-10-28 fixed-width greedy rounds (qwen-batch, b = 2 / 3 / 4, widths 1..8): intercept 40.8 / 48.0 / 51.6 ms,
    /// 6.75 / 8.75 / 10.74 ms per width (the sampled-round fit puts the intercept at 46.7 / 57.1 / 67.6). Used with
    /// QWEN_SPEC_RATE=1 only: greedy qwen-batch A/B vs the `all` rule (with online calibration) mixed prompts c4 / c2
    /// +2.4 / +2.6%, but the hash-map prose prompt x4 / x3 -2.2 / -1.0% (a floor of 2 / 3 drafts did not fix it), so greedy
    /// rounds keep the `all` rule.
    pub fn greedy_cost(&mut self, b: usize) {
        if self.rate.is_none() { return; }
        let c: Vec<f64> = std::env::var("QWEN_SPEC_COST_GREEDY").unwrap_or_else(|_| "37.1,5.55,3.68,1.85,1.08,0.15".into())
            .split(',').filter_map(|v| v.trim().parse().ok()).collect();
        assert_eq!(c.len(), 6, "QWEN_SPEC_COST_GREEDY: six numbers");
        let x = (b - 1) as f64;
        self.rate = Some([c[0] + c[1] * x, c[2] + c[3] * x, c[4] + c[5] * x]);
        self.rag[0] = c[3];
    }
    /// QWEN_SPEC_RATE=t: the rate rule is for rounds with a sampled sequence only.
    pub fn rate_sampled_only() -> bool { !matches!(std::env::var("QWEN_SPEC_RATE").as_deref(), Ok("1")) }
    /// Verify widths the rate rule picks from (each width is a captured graph set of its own).
    const RATE_WIDTHS: [usize; 8] = [1, 2, 3, 4, 5, 6, 8, 10];
    /// Rate rule: over the widths w <= min(drafted, kmax) in RATE_WIDTHS, the one maximizing
    /// (sequences + sum over sequences and drafts j <= w of prod_{i <= j} a(conf_i)) / (base + w * verify + (w - 1) * draft),
    /// a = the measured acceptance of a draft by its confidence (CALIB). Offline on 840 rounds of 10 verified drafts
    /// (7 prompts, every 2..4-prompt combination): +11 / +8 / +6% tok/s at 2 / 3 / 4 sequences over the `all` rule.
    /// `accs`: the drafts' acceptance estimates (Cal::est of their confidences).
    pub fn rate_width(&self, accs: &[&[f64]]) -> usize { self.rate_best(accs).0 }
    /// (best width, its expected tokens per ms) of the rate rule.
    fn rate_best(&self, confs: &[&[f64]]) -> (usize, f64) {
        let [base, cv, cd] = self.rate.expect("rate policy");
        let n = confs.iter().map(|c| c.len()).min().unwrap_or(1).min(self.kmax).max(1);
        let mut p = vec![1.0; confs.len()];
        let mut e = confs.len() as f64;
        let (mut best, mut bw) = (-1.0, 1);
        for w in 1..=n {
            for (pi, c) in p.iter_mut().zip(confs) { *pi *= c[w - 1]; e += *pi; }
            if !Self::RATE_WIDTHS.contains(&w) { continue; }
            let v = e / (base + cv * w as f64 + cd * (w - 1) as f64);
            if v > best { best = v; bw = w; }
        }
        (bw, best)
    }
    /// Per-sequence verify widths (`ragged`): the batch verifies max(w) rows per sequence, a sequence's rows past its own
    /// width are padding (MoE rows reuse its first row's experts: QWEN_SPEC_RAGGED in graph.rs) and cannot be accepted.
    /// Rate rule: the widths maximizing (sequences + sum of expected accepted drafts) / round time with
    /// time = base + c_w W + c_r sum(w) + c_pad (b W - sum(w)) + draft (W - 1), W = max(w), c_r = the cost's per-sequence
    /// slope, c_w = the rest of the per-width cost; solved per cap W by Dinkelbach iterations (each sequence then picks
    /// its own width independently). Without the rate rule: each sequence's θ length. `accs`: acceptance estimates (rate
    /// rule) or confidences.
    pub fn ragged_widths(&self, accs: &[&[f64]]) -> Vec<usize> {
        let n = accs.iter().map(|c| c.len()).min().unwrap_or(1).min(self.kmax).max(1);
        match self.rate {
            Some(_) => self.ragged_best(accs).0,
            None => accs.iter().map(|c| self.verify_len(c).min(n)).collect(),
        }
    }
    fn ragged_best(&self, accs: &[&[f64]]) -> (Vec<usize>, f64) {
        let [base, cv, cd] = self.rate.expect("rate policy");
        let b = accs.len() as f64;
        let n = accs.iter().map(|c| c.len()).min().unwrap_or(1).min(self.kmax).max(1);
        let (cr, cp) = (self.rag[0], self.rag[1]);
        let cw = (cv - b * cr).max(0.0);
        // e[g][w]: expected accepted drafts of sequence g verifying w drafts
        let e: Vec<Vec<f64>> = accs.iter().map(|c| {
            let (mut p, mut s) = (1.0, 0.0);
            std::iter::once(0.0).chain(c.iter().take(n).map(|&a| { p *= a; s += p; s })).collect()
        }).collect();
        let time = |ws: &[usize]| {
            let wm = *ws.iter().max().unwrap() as f64;
            let sw: f64 = ws.iter().map(|&w| w as f64).sum();
            base + cw * wm + cr * sw + cp * (b * wm - sw) + cd * (wm - 1.0)
        };
        let value = |ws: &[usize]| (b + ws.iter().zip(&e).map(|(&w, eg)| eg[w]).sum::<f64>()) / time(ws);
        let (mut best, mut bw) = (-1.0, vec![1; accs.len()]);
        // any cap: the one-step lookahead of `more` must see n + 1
        for cap in 1..=n {
            let mut lam = 0.0;
            let mut ws = vec![cap; accs.len()];
            for _ in 0..4 {
                // maximize sum(e) - lam * time: per sequence e[w] - lam (c_r - c_pad) w, w in 1..=cap
                ws = e.iter().map(|eg| (1..=cap).max_by(|&x, &y| {
                    let f = |w: usize| eg[w] - lam * (cr - cp) * w as f64;
                    f(x).partial_cmp(&f(y)).unwrap().then(y.cmp(&x))
                }).unwrap()).collect();
                lam = value(&ws);
            }
            let v = value(&ws);
            if v > best { best = v; bw = ws; }
        }
        (bw, best)
    }
    /// The first chain of a sequence (eager, right after its prefill): at most k drafts.
    pub fn first(&self) -> Policy { Policy { kmax: self.kmax.min(self.k), ..*self } }
    /// Drafts of one sequence worth verifying (at least 1).
    pub fn verify_len(&self, conf: &[f64]) -> usize {
        let Some(th) = self.theta else { return conf.len().min(self.k).max(1) };
        let (mut d, mut p) = (0, 1.0);
        while d < conf.len() { p *= conf[d]; if p < th { break; } d += 1; }
        d.max(1)
    }
    /// Draft one more step: below the cap and (fixed k, or some sequence still inside the bound on all its drafts;
    /// `all`: at least k, then every sequence inside the bound). With the rate rule `confs` are acceptance estimates
    /// (Cal::est), otherwise the confidences.
    pub fn more(&self, confs: &[Vec<f64>]) -> bool {
        let n = confs[0].len();
        if self.ragged {
            if n >= self.cap() { return false; }
            if self.rate.is_some() {
                // per-sequence widths: one more step when the best widths with it (its acceptance guessed as the last
                // draft's) beat the best now
                let cs: Vec<&[f64]> = confs.iter().map(|c| c.as_slice()).collect();
                let (_, now) = self.ragged_best(&cs);
                let ext: Vec<Vec<f64>> = confs.iter().map(|c| { let mut v = c.clone(); v.push(*c.last().unwrap_or(&0.0)); v }).collect();
                let es: Vec<&[f64]> = ext.iter().map(|c| c.as_slice()).collect();
                let p = Policy { kmax: self.kmax.min(n + 1), ..*self };
                return p.ragged_best(&es).1 > now;
            }
            // θ widths per sequence: deeper while some sequence is still inside the bound (at least k)
            let inside = |c: &Vec<f64>| c.iter().product::<f64>() >= self.theta.unwrap_or(0.0);
            return n < self.k || confs.iter().any(inside);
        }
        if self.rate.is_some() {
            // rate rule: draft one more step only when verifying it too would beat the best width so far, its acceptance
            // guessed as the last draft's (one-step lookahead; a deeper chain that is then cut short costs its draft
            // steps: 2026-10-28 the plain "best width is the deepest" rule drafted ~2 steps too many at 4 sequences)
            if n >= self.cap() { return false; }
            let cs: Vec<&[f64]> = confs.iter().map(|c| c.as_slice()).collect();
            let (_, now) = self.rate_best(&cs);
            let [base, cv, cd] = self.rate.unwrap();
            let mut e = confs.len() as f64;
            for c in confs {
                let mut p = 1.0;
                for &x in c { p *= x; e += p; }
                e += p * *c.last().unwrap_or(&0.0);
            }
            let w = (n + 1) as f64;
            return e / (base + cv * w + cd * (w - 1.0)) > now;
        }
        let inside = |c: &Vec<f64>| c.iter().product::<f64>() >= self.theta.unwrap_or(0.0);
        n < self.cap() && (self.theta.is_none() || if self.all { n < self.k || confs.iter().all(inside) } else { confs.iter().any(inside) })
    }
    /// Verify width (drafts per sequence) of a batch from the sequences' verify lengths. `all`: k, or the cap when
    /// every sequence's verify length reaches halfway from k to the cap (two widths per batch: few graphs to keep).
    pub fn width(&self, lens: &[usize]) -> usize {
        if self.all && self.theta.is_some() {
            let m = *lens.iter().min().unwrap();
            if self.kmax > self.k && 2 * m >= self.k + self.kmax { self.kmax } else { self.k.min(self.kmax) }
        } else { *lens.iter().max().unwrap() }
    }
}

/// Online round-time model of the rate rule (QWEN_SPEC_COST_ONLINE, read per round; default on; "0": off): per batch size and round
/// kind (greedy / sampled) a recursive least-squares fit with forgetting of the measured round time
/// ms = base + cv W + cd steps (W the verify width, steps the MTP draft steps after the catch-up), starting from the
/// static cost (QWEN_SPEC_COST / _GREEDY) as the prior. A verified row costs more on text whose rows route to more
/// distinct experts (2026-10-29: ~5 ms on thinking prose, ~2.3 ms on counting), and the last few dozen rounds of the
/// batch see that. QWEN_SPEC_COST_FORGET (default 0.95). The slopes stay within 0.5..2.5x the prior's: with the
/// width stuck at one value the fit cannot separate base and per-width cost, and a per-width cost blown up by a base
/// error would keep the width small for good (seen with QWEN_SPEC_RATE=1 on greedy rounds: structured c2 226 -> 106 tok/s).
/// 2026-10-29 service ABBA x2 (seed 11, sampled thinking rounds; greedy rounds keep the θ rule): c4 prose +1.5..2.9% (every
/// on-run above every off-run), structured +0.7..2.9%, c2 0..+0.9%; greedy unchanged within noise. Fitted at c4 on
/// thinking text: per width 11.8 ms (prior 9.3), base 55 (69). QWEN_SPEC_COST_LOG=1: the fit
/// per batch kind every 200 rounds.
pub fn cost_online_on() -> bool { std::env::var("QWEN_SPEC_COST_ONLINE").as_deref() != Ok("0") }
struct Rls { th: [f64; 3], p: [[f64; 3]; 3], n: u32, prior: [f64; 3] }
const RLS_P0: [f64; 3] = [400.0, 9.0, 1.0];
static COST_RLS: std::sync::Mutex<Vec<((usize, bool), Rls)>> = std::sync::Mutex::new(Vec::new());
fn cost_forget() -> f64 {
    static F: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("QWEN_SPEC_COST_FORGET").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95))
}
/// Fold one measured round (b sequences, sampled or not, verify width w, `steps` draft steps, ms) into the model.
pub fn cost_observe(b: usize, sampled: bool, prior: [f64; 3], w: usize, steps: usize, ms: f64) {
    let mut v = COST_RLS.lock().unwrap();
    let i = match v.iter().position(|(k, _)| *k == (b, sampled)) {
        Some(i) => i,
        None => {
            let mut p = [[0.0; 3]; 3];
            for (j, row) in p.iter_mut().enumerate() { row[j] = RLS_P0[j]; }
            v.push(((b, sampled), Rls { th: prior, p, n: 0, prior }));
            v.len() - 1
        }
    };
    let r = &mut v[i].1;
    let x = [1.0, w as f64, steps as f64];
    let pred: f64 = (0..3).map(|j| r.th[j] * x[j]).sum();
    // graph captures, prefill interleaving: rounds far above the model are skipped
    if r.n > 4 && ms > 2.5 * pred.max(1.0) { return; }
    let lam = cost_forget();
    let px: Vec<f64> = (0..3).map(|j| (0..3).map(|k| r.p[j][k] * x[k]).sum()).collect();
    let den = lam + (0..3).map(|j| x[j] * px[j]).sum::<f64>();
    let k: Vec<f64> = px.iter().map(|v| v / den).collect();
    let e = ms - pred;
    for j in 0..3 { r.th[j] += k[j] * e; }
    let mut np = [[0.0; 3]; 3];
    for j in 0..3 { for l in 0..3 { np[j][l] = (r.p[j][l] - k[j] * px[l]) / lam; } }
    // no wind-up: the uncertainty never grows past the prior's
    for j in 0..3 { if np[j][j] > RLS_P0[j] { let f = (RLS_P0[j] / np[j][j]).sqrt(); for l in 0..3 { np[j][l] *= f; np[l][j] *= f; } } }
    r.p = np;
    r.th[0] = r.th[0].max(5.0);
    for j in 1..3 { r.th[j] = r.th[j].clamp(0.5 * r.prior[j], 2.5 * r.prior[j]); }
    r.n += 1;
    if r.n % 200 == 0 && std::env::var("QWEN_SPEC_COST_LOG").as_deref() == Ok("1") {
        eprintln!("[qwen-cost] b={b} sampled={sampled} n={} fit base {:.1} per-width {:.2} per-step {:.2} (prior {:.1} {:.2} {:.2})",
                  r.n, r.th[0], r.th[1], r.th[2], r.prior[0], r.prior[1], r.prior[2]);
    }
}
/// The fitted (base, per width, per draft step) once a few rounds were seen.
pub fn cost_get(b: usize, sampled: bool) -> Option<[f64; 3]> {
    COST_RLS.lock().unwrap().iter().find(|(k, _)| *k == (b, sampled)).filter(|(_, r)| r.n >= 6).map(|(_, r)| r.th)
}

/// QWEN_SPEC_RAGGED (read per batch policy and at graph capture; "1": on; default off): per-sequence verify widths in a
/// batch. "2" (diagnostic): the padding mechanism captured, widths uniform as without it. Outputs unchanged (probe:
/// every arm's tokens equal). 2026-10-29: the mechanism alone costs nothing measurable (qwen-batch -0.4 / +0.7%);
/// qwen-batch greedy, rate rule: thinking count + prose x2 +5.3% (verify 78.4 -> 72.5 ms a round), 4 x hash-map -1.3%;
/// but the service ABBA (seed 11, multi-stream decode bench) was negative: T=1 thinking structured c2 / c4 -2.0 / -5.6%,
/// prose -0.2 / -2.3%, greedy prose c2 / c4 -6.3 / -14.6% (the per-sequence θ widths draft while any sequence is inside
/// the bound, i.e. the `max` rule's long chains), greedy structured +1.0 / +3.0%. Same runs: a verified row costs
/// ~2.3 ms on counting text but ~5 ms on thinking prose (more distinct experts per row), which the fixed per-row cost of
/// the rate rule does not see; the width cost needs the routed experts, not the row count.
pub fn ragged_on() -> bool { matches!(std::env::var("QWEN_SPEC_RAGGED").as_deref(), Ok("1") | Ok("2")) }
fn ragged_widths_on() -> bool { std::env::var("QWEN_SPEC_RAGGED").as_deref() == Ok("1") }
/// QWEN_SPEC_PAD_COST (ms per padding row of a ragged batch verify; default 0.3).
fn pad_cost() -> f64 { std::env::var("QWEN_SPEC_PAD_COST").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3) }

/// A draft's acceptance by its confidence, from the CALIB table (whatever QWEN_SPEC_CALIB says): the rate rule's estimate.
fn calib(c: f64) -> f64 {
    static T: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| CALIB.split(',').map(|kv| { let (a, b) = kv.split_once(':').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) }).collect());
    if c <= t[0].0 { return t[0].1 * c / t[0].0; }
    for w in t.windows(2) { if c <= w[1].0 { return w[0].1 + (w[1].1 - w[0].1) * (c - w[0].0) / (w[1].0 - w[0].0); } }
    t[t.len() - 1].1
}

/// Online acceptance calibration for the rate rule (QWEN_SPEC_ONLINE, read once; "0": off, the static CALIB table).
/// Per confidence bucket (between CALIB knots) decayed counts of verified drafts whose earlier drafts were accepted and of
/// the accepted ones, kept per sequence and process-wide per kind (greedy / sampled requests); a sequence's estimate is
/// its counts blended with the process-wide estimate, which is blended with CALIB:
/// est = (a + W p) / (n + W), W = QWEN_SPEC_ONLINE_W (sequence, process; default 8,32), each new count decaying the
/// bucket's older ones by QWEN_SPEC_ONLINE_DECAY (default 0.98). Only the verify width changes (outputs unchanged).
/// 2026-10-28 fixed-seed service ABBA (T=1, outputs 20/20 identical per request), online vs CALIB: c4 zh_prose +3.2%,
/// story +0.3%, qa -0.4%; c2 +1.6 / +4.4 / -0.6%. With the rate rule on greedy rounds too (QWEN_SPEC_RATE=1) the
/// hash-map prose benchmark C4 still lost 4% (122.8 -> 117.7 tok/s): see greedy_cost.
const NB: usize = 12;
#[derive(Clone, Copy)]
pub struct Cal { sampled: bool, n: [f32; NB], a: [f32; NB] }
struct CalCfg { on: bool, ws: f32, wg: f32, decay: f32 }
fn cal_cfg() -> &'static CalCfg {
    static C: std::sync::OnceLock<CalCfg> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let w: Vec<f32> = std::env::var("QWEN_SPEC_ONLINE_W").unwrap_or_else(|_| "8,32".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
        CalCfg { on: std::env::var("QWEN_SPEC_ONLINE").as_deref() != Ok("0"), ws: w.first().copied().unwrap_or(8.0),
                 wg: w.get(1).copied().unwrap_or(32.0),
                 decay: std::env::var("QWEN_SPEC_ONLINE_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.98) }
    })
}
static CAL_ALL: std::sync::Mutex<[Cal; 2]> = std::sync::Mutex::new([Cal::empty(false), Cal::empty(true)]);
fn bucket(c: f64) -> usize {
    static K: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    let k = K.get_or_init(|| CALIB.split(',').map(|kv| kv.split_once(':').unwrap().0.parse().unwrap()).collect());
    k.iter().position(|&x| c <= x).unwrap_or(NB - 1)
}
impl Cal {
    const fn empty(sampled: bool) -> Cal { Cal { sampled, n: [0.0; NB], a: [0.0; NB] } }
    pub fn new(sampled: bool) -> Cal { Cal::empty(sampled) }
    fn add(&mut self, b: usize, x: bool, decay: f32) {
        self.n[b] = self.n[b] * decay + 1.0;
        self.a[b] = self.a[b] * decay + if x { 1.0 } else { 0.0 };
    }
    /// Acceptance estimate of a draft of confidence c.
    pub fn est(&self, c: f64) -> f64 {
        let cfg = cal_cfg();
        let p = calib(c);
        if !cfg.on { return p; }
        let b = bucket(c);
        let g = CAL_ALL.lock().unwrap()[self.sampled as usize];
        let pg = (g.a[b] as f64 + cfg.wg as f64 * p) / (g.n[b] as f64 + cfg.wg as f64);
        (self.a[b] as f64 + cfg.ws as f64 * pg) / (self.n[b] as f64 + cfg.ws as f64)
    }
    pub fn ests(&self, confs: &[f64]) -> Vec<f64> { confs.iter().map(|&c| self.est(c)).collect() }
    /// A verify of `verified` drafts of confidences `confs` accepted `acc`: drafts 0..=acc (within the verified ones)
    /// were judged with every earlier draft accepted.
    pub fn observe(&mut self, confs: &[f64], verified: usize, acc: usize) {
        let cfg = cal_cfg();
        if !cfg.on { return; }
        let mut g = CAL_ALL.lock().unwrap();
        let g = &mut g[self.sampled as usize];
        for (j, &c) in confs.iter().enumerate().take(verified.min(acc + 1)) {
            let b = bucket(c);
            self.add(b, j < acc, cfg.decay);
            g.add(b, j < acc, cfg.decay);
        }
    }
}

/// Default calibration table (see `Policy::cal`).
/// 2026-10-07, 982 rounds of 10 drafts (20 prompts, every draft verified): acceptance of a draft (given the earlier ones
/// accepted) by its softmax maximum: 0.2-0.3: 0.13, 0.5-0.6: 0.38, 0.7-0.8: 0.48, 0.9-0.95: 0.66, 0.95-0.98: 0.72, >= 0.98: 0.95.
const CALIB: &str = "0.15:0.05,0.25:0.13,0.35:0.24,0.45:0.33,0.55:0.38,0.65:0.42,0.75:0.5,0.85:0.66,0.92:0.69,0.965:0.72,0.99:0.95,1:0.97";

/// Mapped pinned host memory. On GB10 it is the same DRAM as device memory: graph inputs are written by the host and
/// outputs read by it in place (no copy launches; tch's blocking copies synchronized the stream on every input).
struct Mapped { host: *mut u8, dev: *mut u8, bytes: usize }
extern "C" {
    fn cudaHostAlloc(p: *mut *mut std::ffi::c_void, size: usize, flags: u32) -> i32;
    fn cudaHostGetDevicePointer(d: *mut *mut std::ffi::c_void, h: *mut std::ffi::c_void, flags: u32) -> i32;
    fn cudaFreeHost(p: *mut std::ffi::c_void) -> i32;
}
impl Mapped {
    fn new(bytes: usize) -> Self {
        let bytes = bytes.max(16);
        let (mut h, mut d) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(unsafe { cudaHostAlloc(&mut h, bytes, 3 /* portable | mapped */) }, 0, "cudaHostAlloc");
        assert_eq!(unsafe { cudaHostGetDevicePointer(&mut d, h, 0) }, 0, "cudaHostGetDevicePointer");
        unsafe { std::ptr::write_bytes(h as *mut u8, 0, bytes) };
        Mapped { host: h.cast(), dev: d.cast(), bytes }
    }
    /// Device tensor over [off, off + numel * size) (row-major).
    fn tensor(&self, off: usize, shape: &[i64], kind: Kind) -> Tensor {
        let n: i64 = shape.iter().product();
        assert!(off + n as usize * kind.elt_size_in_bytes() <= self.bytes);
        unsafe { Tensor::from_blob(self.dev.add(off), shape, &[], kind, dev()) }
    }
    fn put<T: Copy>(&self, off: usize, v: &[T]) {
        assert!(off + std::mem::size_of_val(v) <= self.bytes);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.host.add(off) as *mut T, v.len()) };
    }
    fn get<T: Copy + Default>(&self, off: usize, n: usize) -> Vec<T> {
        assert!(off + n * std::mem::size_of::<T>() <= self.bytes);
        let mut v = vec![T::default(); n];
        unsafe { std::ptr::copy_nonoverlapping(self.host.add(off) as *const T, v.as_mut_ptr(), n) };
        v
    }
}
impl Drop for Mapped { fn drop(&mut self) { unsafe { cudaFreeHost(self.host.cast()) }; } }

/// Offsets of 16-byte aligned fields in a Mapped block.
struct Lay(usize);
impl Lay { fn take(&mut self, bytes: usize) -> usize { let o = self.0; self.0 += (bytes + 15) / 16 * 16; o } }

/// Batched verify / commit / MTP chain for a fixed set of sequences (their tensors are baked in). Per verify width
/// r1 (rows per sequence, captured on first use): verify; accept (greedy on the device: target argmax, accepted counts
/// within kk[g], catch-up tokens and rows); commit; MTP catch-up on the verify stacks, which yields the first next
/// draft. Then one MTP draft-step graph replayed per further draft (its inputs are fed back on the device), so the
/// chain length is decided between replays. Inputs and outputs live in mapped host memory. A greedy round replays
/// verify, accept, commit and catch-up back to back and synchronizes once (plus once per further draft step).
pub struct BatchG { nseg: i64, parts: Vec<Option<Part>>, step: Option<StepG>,
                    /// M4c: this round's coarse-head consumers (`set_head`); Some selects the coarse-head graph set (slots past COARSE)
                    head: Option<Vec<super::sampler::HeadSeq>> }
/// Part slots of the coarse-head graphs (verify widths stay below 65).
const COARSE: usize = 128;
struct Part { r1: i64, io: Mapped, o: PartOff, g: graph::Owned, logits: Tensor, x: Tensor, accept: graph::Owned,
              commit: graph::Owned, catch: Option<graph::Owned>, catch_cpl: Option<graph::Owned>, nd_dev: Tensor, nd_map: Tensor, _keep: (Pending, Vec<Tensor>),
              /// coarse-head graphs: the certificate rows (sampler::HeadSeq::row_bytes) [b*r1], written before each replay
              hrows: Option<Mapped> }
/// Offsets in Part::io: inputs ids [b*r1] i64, pos [b] i32, kk [b] i32, packed rings; accept outputs / host-path inputs
/// nd [b] i32, cids [b*r1] i64, sel [b] i64; output greedy [b*r1] i64.
struct PartOff { ids: usize, pos: usize, kk: usize, packed: usize, nd: usize, cids: usize, sel: usize, greedy: usize, src: Option<usize> }
/// Draft step: hidden [b, 4, 2560] and tokens [b] in, (token, confidence) appended to out[cnt] (mapped: spos, out).
/// With coupled drafting (`coupled_on` at capture) also the draft temperatures [b] f32 and keys [kc, b] u64 (mapped, after
/// out), written by `set_draft_keys`, and a second step graph picking coupled tokens (`Cpl::g`; the catch-up likewise,
/// `Part::catch_cpl`), replayed in rounds with a sampled sequence: greedy rounds replay the plain graphs, unchanged.
/// QWEN_DRAFT_TOP2=1 (measurement, read at capture): also each draft's second-best token, alt[cnt] (mapped, `alts`).
struct StepG { g: graph::Owned, io: Mapped, kc: usize, hid: Tensor, d: Tensor, spos: Tensor, out: Tensor, cnt: Tensor, cpl: Option<Cpl>,
               alt: Option<(Mapped, Tensor)> }
struct Cpl { o_temps: usize, o_keys: usize, temps: Tensor, keys: Tensor, g: Option<graph::Owned>, on: std::cell::Cell<bool>,
             /// M4b (QWEN_DRAFT_XFORM at capture): per sequence the request's penalties / top-k for the draft picks (sampler::DraftX
             /// [b], mapped; written by `set_draft_x`)
             x: Option<(usize, Tensor)> }

/// QWEN_DRAFT_COUPLED (default on; 0: off; read when the graphs are captured): the draft steps of rounds with a sampled
/// sequence pick coupled tokens (serve.rs `coupled_draft_temp`).
pub fn coupled_on() -> bool { std::env::var("QWEN_DRAFT_COUPLED").as_deref() != Ok("0") }

/// Draft tokens and the (token, confidence) pairs of MTP logits; coupled with `cpl` (key row *cnt, or 0 without cnt).
/// `chain`: the draft step's (token, confidence) pairs [kc, b, 2] of the drafts before this one (their penalty counts, M4b).
fn pick_pair(m: &Model, lg: &Tensor, cpl: Option<(&Cpl, Option<&Tensor>)>, chain: Option<&Tensor>) -> (Tensor, Tensor) {
    let (d, c) = match cpl {
        Some((k, cnt)) => match &k.x {
            Some((_, xs)) => m.draft_pick_coupled_x_dev(lg, &k.temps, &k.keys, cnt, xs, chain),
            None => m.draft_pick_coupled_dev(lg, &k.temps, &k.keys, cnt),
        },
        None => m.draft_pick(lg),
    };
    let pair = Tensor::stack(&[d.to_kind(Kind::Double), c.to_kind(Kind::Double)], 1);
    (d, pair)
}

/// Wait for the current stream (not the side stream).
fn sync() { extern "C" { fn rs_stream_sync() -> i32; } assert_eq!(unsafe { rs_stream_sync() }, 0, "stream sync"); }

/// QWEN_COMMIT_SIDE=1 (experimental, off: 2026-10-07 the overlapped commit changed verified output in 1 of 6 runs,
/// a race not yet found): the state commit runs on a side stream next to the MTP chain; the next verify joins it.
/// QWEN_COMMIT_SIDE=2: side stream, joined right away (diagnostic).
fn side(f: impl FnOnce()) {
    extern "C" { fn rs_side_begin() -> i32; fn rs_side_end() -> i32; }
    let mode = std::env::var("QWEN_COMMIT_SIDE").unwrap_or_default();
    if mode != "1" && mode != "2" { return f(); }
    assert_eq!(unsafe { rs_side_begin() }, 0, "side stream begin");
    f();
    assert_eq!(unsafe { rs_side_end() }, 0, "side stream end");
    if mode == "2" { side_join(); }
}
/// Make the current stream wait for the side-stream work issued so far.
pub fn side_join() { extern "C" { fn rs_side_join() -> i32; } assert_eq!(unsafe { rs_side_join() }, 0, "side stream join"); }

/// Per sequence: drafts and their confidences.
pub type Drafts = Vec<(Vec<i64>, Vec<f64>)>;

impl BatchG {
    /// `kc`: most drafts per chain.
    pub fn capture(m: &Model, seqs: &[&Seq], kc: usize) -> Self {
        let b = seqs.len() as i64;
        let step = m.mtp.is_some().then(|| {
            let mut l = Lay(0);
            let (o_spos, o_out) = (l.take(4 * b as usize), l.take(16 * kc * b as usize));
            let ocpl = coupled_on().then(|| (l.take(4 * b as usize), l.take(8 * kc * b as usize),
                                             super::sampler::draft_xform_on().then(|| l.take(super::sampler::DRAFTX_BYTES * b as usize))));
            let io = Mapped::new(l.0);
            let mut cpl = ocpl.map(|(o_temps, o_keys, o_x)| Cpl { o_temps, o_keys, temps: io.tensor(o_temps, &[b], Kind::Float),
                                                              keys: io.tensor(o_keys, &[kc as i64, b], Kind::Int64), g: None, on: Default::default(),
                                                              x: o_x.map(|o| (o, io.tensor(o, &[super::sampler::DRAFTX_BYTES as i64 * b], Kind::Uint8))) });
            let spos = io.tensor(o_spos, &[b], Kind::Int);
            let out = io.tensor(o_out, &[kc as i64, b, 2], Kind::Double);
            let hid = Tensor::zeros([b, H, cfg::d()], (Kind::Float, dev()));
            let d = Tensor::zeros([b], (Kind::Int64, dev()));
            let cnt = Tensor::zeros([1], (Kind::Int64, dev()));
            let ones: Vec<(i64, i64)> = (0..b).map(|g| (g, 1)).collect();
            let alt = (std::env::var("QWEN_DRAFT_TOP2").as_deref() == Ok("1")).then(|| {
                let io = Mapped::new(8 * kc * b as usize);
                let t = io.tensor(0, &[kc as i64, b], Kind::Int64);
                (io, t)
            });
            let step = |k: Option<&Cpl>| capture_shared(|| {
                let (lg, xs) = m.mtp_batch_dev(seqs, &hid, &d, &spos, &ones, Pick::All);
                let (d2, pair) = pick_pair(m, &lg, k.map(|k| (k, Some(&cnt))), Some(&out));
                if let Some((_, a)) = &alt { let _ = a.shallow_clone().index_copy_(0, &cnt, &m.draft_second(&lg).unsqueeze(0)); }
                let _ = out.shallow_clone().index_copy_(0, &cnt, &pair.unsqueeze(0));
                put(&d, &d2);
                put(&hid, &xs);
                let _ = spos.shallow_clone().g_add_scalar_(1);
                let _ = cnt.shallow_clone().g_add_scalar_(1);
            }).0;
            let g = step(None);
            if let Some(k) = cpl.as_mut() { let gc = step(Some(&*k)); k.g = Some(gc); }
            StepG { g, io, kc, hid, d, spos, out, cnt, cpl, alt }
        });
        let mut bg = BatchG { nseg: b, parts: (0..=kc + 1).map(|_| None).collect(), step, head: None };
        bg.ensure(m, seqs, kc as i64 + 1);
        bg
    }

    /// Capture the graphs of verify width r1 now (they are otherwise captured on first use).
    pub fn prepare(&mut self, m: &Model, seqs: &[&Seq], r1: usize) { self.ensure(m, seqs, r1 as i64); }

    fn ensure(&mut self, m: &Model, seqs: &[&Seq], r1: i64) {
        assert!(r1 >= 2 || (r1 == 1 && self.step.is_none()), "verify width");   // 1: plain decode rows (no MTP head)
        let slot = self.slot(r1 as usize);
        if slot >= self.parts.len() { self.parts.resize_with(slot + 1, || None); }
        if self.parts[slot].is_some() { return; }
        let b = self.nseg;
        let (bu, ru) = (b as usize, r1 as usize);
        let rb = m.ple_row_bytes().unwrap_or(0) as usize;
        let mut l = Lay(0);
        let o = PartOff { ids: l.take(8 * bu * ru), pos: l.take(4 * bu), kk: l.take(4 * bu), packed: l.take(bu * ru * rb),
                          nd: l.take(4 * bu), cids: l.take(8 * bu * ru), sel: l.take(8 * bu), greedy: l.take(8 * bu * ru),
                          src: None };
        // QWEN_SPEC_RAGGED at capture: per-row MoE source rows [b*r1] i64 (identity, or a padding row's sequence row 0)
        let o = PartOff { src: ragged_on().then(|| l.take(8 * bu * ru)), ..o };
        let io = Mapped::new(l.0);
        let ids = io.tensor(o.ids, &[b * r1], Kind::Int64);
        let pos = io.tensor(o.pos, &[b], Kind::Int);
        let kk = io.tensor(o.kk, &[b], Kind::Int);
        let packed = (rb > 0).then(|| io.tensor(o.packed, &[(bu * ru * rb) as i64], Kind::Uint8));
        // accepted row counts: written by the accept graph (or copied from the host-written mapped slot) into device
        // memory, which the commit reads (possibly from the side stream)
        let nd_map = io.tensor(o.nd, &[b], Kind::Int);
        let nd = Tensor::zeros([b], (Kind::Int, dev()));
        let cids = io.tensor(o.cids, &[b * r1], Kind::Int64);
        let sel = io.tensor(o.sel, &[b], Kind::Int64);
        let greedy = io.tensor(o.greedy, &[b * r1], Kind::Int64);
        let rows: Vec<(i64, i64)> = (0..b).map(|g| (g * r1, r1)).collect();
        // QWEN_GDN_FUSED_COMMIT: the verify applies the last commit's pending rows first (their buffers exist before capture)
        let fused = super::model::fused_commit_on();
        if fused { for q in seqs { q.gpend(); } }
        let src = o.src.map(|off| io.tensor(off, &[b * r1], Kind::Int64));
        if let Some(off) = o.src { io.put(off, &(0..b * r1).collect::<Vec<i64>>()); }
        let hrows = self.head.is_some().then(|| Mapped::new(64 * bu * ru));
        let (g, (logits, x, pend)) = capture_shared(|| {
            let run = || match &hrows {
                Some(h) => super::model::with_head_topk(super::model::HEAD_CERT_TOP, || super::sampler::with_head_rows(h.dev,
                    || m.run_batch_dev(seqs, &ids, &pos, packed.as_ref(), &rows, false, false))),
                None => m.run_batch_dev(seqs, &ids, &pos, packed.as_ref(), &rows, false, false),
            };
            let run = || if fused { super::model::with_fused_commit(run) } else { run() };
            match &src { Some(t) => super::model::with_moe_src(t, run), None => run() }
        });
        // greedy accept on the device (the host repeats the same rule on the copied-out tokens)
        let spos = self.step.as_ref().map(|s| s.spos.shallow_clone());
        let (accept, ()) = capture_shared(|| {
            let gt = logits.argmax(-1, false);
            put(&greedy, &gt);
            let gv = gt.view([b, r1]);
            let rv = ids.view([b, r1]);
            let eq = gv.narrow(1, 0, r1 - 1).eq_tensor(&rv.narrow(1, 1, r1 - 1)).to_kind(Kind::Int64);
            let acc = eq.cumprod(1, Kind::Int64).sum_dim_intlist(1, false, Kind::Int64).minimum(&kk.to_kind(Kind::Int64));
            put(&nd, &(&acc + 1));
            let shifted = Tensor::cat(&[rv.narrow(1, 1, r1 - 1), rv.narrow(1, r1 - 1, 1)], 1);
            let bonus = gv.gather(1, &acc.unsqueeze(1), false);
            let col = Tensor::arange(r1, (Kind::Int64, dev())).unsqueeze(0);
            put(&cids, &bonus.expand([b, r1], false).where_self(&col.eq_tensor(&acc.unsqueeze(1)), &shifted).view([-1]));
            put(&sel, &(Tensor::arange_start_step(0, b * r1, r1, (Kind::Int64, dev())) + &acc));
            if let Some(sp) = &spos { put(sp, &(&pos + &acc + 1)); }
        });
        // own pool: the commit replays on the side stream, concurrently with graphs of the shared pool
        let (commit, ()) = capture(|| m.commit_segs(seqs, &pend, &rows, Some(&nd)));
        let catch_g = |coupled: bool| self.step.as_ref().map(|st| {
            let (g, ()) = capture_shared(|| {
                let (lg, xc) = m.mtp_batch_dev(seqs, &x, &cids, &pos, &rows, Pick::Rows(&sel));
                let (d, pair) = pick_pair(m, &lg, st.cpl.as_ref().filter(|_| coupled).map(|k| (k, None)), None);
                if let Some((_, a)) = &st.alt { let _ = a.get(0).shallow_clone().copy_(&m.draft_second(&lg)); }
                let _ = st.out.get(0).shallow_clone().copy_(&pair);
                put(&st.d, &d);
                put(&st.hid, &xc.index_select(0, &sel));
                let _ = st.cnt.shallow_clone().fill_(1);
            });
            g
        });
        let catch = catch_g(false);
        let catch_cpl = if self.coupled() { catch_g(true) } else { None };
        let keep = vec![ids, pos, kk, cids, sel, greedy].into_iter().chain(packed).chain(src).collect();
        self.parts[slot] = Some(Part { r1, io, o, g, logits, x, accept, commit, catch, catch_cpl, nd_dev: nd, nd_map, _keep: (pend, keep), hrows });
    }

    fn part(&self, r1: usize) -> &Part { self.parts[self.slot(r1)].as_ref().expect("verify width not captured") }
    fn slot(&self, r1: usize) -> usize { if self.head.is_some() { COARSE + r1 } else { r1 } }

    /// Rows of all captured verify widths (their outputs and pending inputs stay allocated: about 5 MB a row).
    pub fn rows_held(&self) -> i64 { self.parts.iter().flatten().map(|p| p.r1 * self.nseg).sum() }

    /// Write the verify inputs of rows[g] (= [next, d1..], the same width r1 for all) of seqs[g] and replay the verify.
    fn verify_replay(&mut self, m: &Model, seqs: &[&Seq], rows: &[Vec<i64>], kk: &[usize]) -> usize {
        assert_eq!(rows.len() as i64, self.nseg);
        let r1 = rows[0].len();
        side_join();
        self.ensure(m, seqs, r1 as i64);
        let p = self.part(r1);
        let flat: Vec<i64> = rows.iter().flat_map(|r| { assert_eq!(r.len(), r1); r.iter().copied() }).collect();
        p.io.put(p.o.ids, &flat);
        p.io.put(p.o.pos, &seqs.iter().map(|s| s.pos as i32).collect::<Vec<_>>());
        p.io.put(p.o.kk, &kk.iter().map(|&v| v as i32).collect::<Vec<_>>());
        if let Some(off) = p.o.src {
            // rows 0..=kk[g] of sequence g are its own; the rest are padding (its row 0's experts)
            let src: Vec<i64> = (0..rows.len()).flat_map(|g| (0..r1).map(move |i| (g * r1 + if i <= kk[g] { i } else { 0 }) as i64)).collect();
            p.io.put(off, &src);
        }
        if m.ple_row_bytes().is_some() {
            let h: Vec<u8> = seqs.iter().zip(rows).flat_map(|(s, r)| m.ple_pack(s, r).unwrap()).collect();
            p.io.put(p.o.packed, &h);
        }
        if let (Some(hr), Some(hs)) = (&p.hrows, &self.head) {
            // certificate rows: row j of sequence g counts its drafts d1..dj (the ids buffer just written)
            let ids = p.io.dev as *const i64;
            let bytes: Vec<u8> = hs.iter().enumerate().flat_map(|(g, h)| (0..r1).flat_map(move |j| h.row_bytes(unsafe { ids.add(p.o.ids / 8 + g * r1 + 1) }, j)))
                .collect();
            hr.put(0, &bytes);
        }
        p.g.replay();
        r1
    }

    /// Greedy round: verify rows[g] (width r1 for all) with at most kk[g] acceptable drafts, accept, commit and MTP
    /// catch-up on the device, one synchronization. Returns (target argmax [b][r1], verify stacks [b*r1, 4, 2560]);
    /// the host applies the same accept rule. Follow with `drafts`.
    pub fn round_greedy(&mut self, m: &Model, seqs: &[&Seq], rows: &[Vec<i64>], kk: &[usize]) -> (Vec<Vec<i64>>, Tensor) {
        let r1 = self.verify_replay(m, seqs, rows, kk);
        let p = self.part(r1);
        p.accept.replay();
        side(|| p.commit.replay());
        if let Some(c) = &p.catch { c.replay(); }
        sync();
        let g: Vec<i64> = p.io.get(p.o.greedy, self.nseg as usize * r1);
        (g.chunks(r1).map(|c| c.to_vec()).collect(), p.x.shallow_clone())
    }

    /// Verify only (sampling path): returns (logits [b*r1, V], verify stacks); then `commit_host`.
    pub fn verify(&mut self, m: &Model, seqs: &[&Seq], rows: &[Vec<i64>], kk: &[usize]) -> (Tensor, Tensor) {
        let r1 = self.verify_replay(m, seqs, rows, kk);
        let p = self.part(r1);
        (p.logits.shallow_clone(), p.x.shallow_clone())
    }

    /// Host-decided accept of the last verify (width r1): commit n[g] rows per sequence and run the MTP catch-up at the
    /// old positions p0[g] with tokens ids[g] (the r1 tokens following the verify rows, rows past n[g] - 1 arbitrary).
    pub fn commit_host(&self, r1: usize, ids: &[Vec<i64>], p0: &[i64], n: &[usize]) {
        let p = self.part(r1);
        let b = self.nseg as usize;
        p.io.put(p.o.nd, &n.iter().map(|&v| v as i32).collect::<Vec<_>>());
        put(&p.nd_dev, &p.nd_map);
        side(|| p.commit.replay());
        let catch = if self.cpl_on() { p.catch_cpl.as_ref() } else { p.catch.as_ref() };
        if let (Some(c), Some(st)) = (catch, &self.step) {
            let flat: Vec<i64> = ids.iter().flat_map(|r| { assert_eq!(r.len(), r1); r.iter().copied() }).collect();
            p.io.put(p.o.cids, &flat);
            p.io.put(p.o.sel, &(0..b).map(|g| (g * r1 + n[g] - 1) as i64).collect::<Vec<_>>());
            st.io.put(0, &(0..b).map(|g| (p0[g] + n[g] as i64) as i32).collect::<Vec<_>>());
            c.replay();
        }
    }

    /// Coupled drafting: per sequence the draft temperature (0: plain argmax) and keys of drafts 0..kc
    /// (keys[g][j] for the draft at index j). No-op unless captured with `coupled_on`. Before the catch-up replay.
    pub fn set_draft_keys(&self, temps: &[f32], keys: &[Vec<u64>]) {
        let Some(st) = &self.step else { return };
        let Some(k) = &st.cpl else { return };
        let b = self.nseg as usize;
        assert_eq!(temps.len(), b);
        k.on.set(temps.iter().any(|&t| t > 0.0));
        st.io.put(k.o_temps, temps);
        let flat: Vec<u64> = (0..st.kc).flat_map(|j| keys.iter().map(move |r| r.get(j).copied().unwrap_or(0))).collect();
        st.io.put(k.o_keys, &flat);
    }
    /// QWEN_DRAFT_TOP2: per sequence the second-best tokens of its first n drafts (after `drafts`; None when not captured).
    pub fn alts(&self, n: usize) -> Option<Vec<Vec<i64>>> {
        let st = self.step.as_ref()?;
        let (io, _) = st.alt.as_ref()?;
        let b = self.nseg as usize;
        let v: Vec<i64> = io.get(0, st.kc * b);
        Some((0..b).map(|g| (0..n.min(st.kc)).map(|j| v[j * b + g]).collect()).collect())
    }
    /// Whether the draft steps were captured coupled.
    pub fn coupled(&self) -> bool { self.step.as_ref().is_some_and(|s| s.cpl.is_some()) }
    /// Whether this round replays the coupled graphs (the last `set_draft_keys` had a positive temperature).
    fn cpl_on(&self) -> bool { self.step.as_ref().and_then(|s| s.cpl.as_ref()).is_some_and(|k| k.on.get()) }
    /// The draft step graph of this round.
    fn step_g(&self) -> &graph::Owned {
        let st = self.step.as_ref().expect("no MTP head");
        match (&st.cpl, self.cpl_on()) { (Some(Cpl { g: Some(g), .. }), true) => g, _ => &st.g }
    }

    /// After the catch-up: draft steps while the policy asks for more; returns per sequence (drafts, confidences).
    /// look[g]: a prompt-lookup proposal (tokens, per-token confidence) for sequence g; when it starts with the first MTP
    /// draft it replaces that sequence's chain (which then needs no further steps). Returns which sequences use theirs.
    /// `cals`: the sequences' acceptance calibrations (the rate rule's draft-step decisions).
    pub fn drafts(&self, pol: &Policy, look: &[Option<(Vec<i64>, f64)>], cals: &[Cal]) -> (Drafts, Vec<bool>) {
        let st = self.step.as_ref().expect("no MTP head");
        let b = self.nseg as usize;
        let out_off = (4 * b + 15) / 16 * 16;   // StepG layout: spos, then out
        let read = |j: usize| -> Vec<f64> { st.io.get(out_off + j * 16 * b, 2 * b) };
        let mut res: Drafts = vec![(vec![], vec![]); b];
        let push = |v: Vec<f64>, res: &mut Drafts| for g in 0..b { res[g].0.push(v[2 * g] as i64); res[g].1.push(Policy::cal(v[2 * g + 1])); };
        assert!(pol.cap() <= st.kc);
        let mut used = vec![false; b];
        let take = |res: &mut Drafts, used: &[bool]| for g in 0..b {
            if let (true, Some((v, p))) = (used[g], &look.get(g).and_then(|l| l.as_ref())) {
                let c0 = res[g].1[0].max(*p);
                let n = v.len().min(pol.cap());
                res[g] = (v[..n].to_vec(), (0..n).map(|i| if i == 0 { c0 } else { *p }).collect());
            }
        };
        let agree = |res: &Drafts| -> Vec<bool> { (0..b).map(|g| matches!(look.get(g), Some(Some((v, _))) if v.first() == res[g].0.first())).collect() };
        if pol.theta.is_none() {   // fixed length: all steps, one synchronization
            for _ in 1..pol.cap() { self.step_g().replay(); }
            sync();
            for j in 0..pol.cap() { push(read(j), &mut res); }
            used = agree(&res);
            take(&mut res, &used);
            return (res, used);
        }
        sync();
        push(read(0), &mut res);
        used = agree(&res);
        let mut j = 1;
        loop {
            let open: Vec<Vec<f64>> = (0..b).filter(|&g| !used[g])
                .map(|g| if pol.rate.is_some() { cals[g].ests(&res[g].1) } else { res[g].1.clone() }).collect();
            if open.is_empty() || !pol.more(&open) { break; }
            self.step_g().replay();
            sync();
            push(read(j), &mut res);
            j += 1;
        }
        take(&mut res, &used);
        (res, used)
    }
}

/// M5a: forward graphs of R rows (1..=64; plain decode R = 1, verify-shaped R > 1) of ONE sequence store, either form
/// (commit = true: the rows are committed, like `Model::run`; false: the state is left untouched and the graph's pending
/// inputs stay in `RowsG::pend` for `Model::commit_with`). Captured on first use into the shared batch-graph pool
/// (`capture_shared`; engine kernels only, no cuBLAS on the decode rows), keyed by (rows, commit, the head consumer's top-k); at most QWEN_STEP_GRAPHS
/// (default 16, read at construction) are kept, the least recently used one is dropped. Inputs are fixed device buffers
/// (ids [R] int64, position [1] int32, packed PLE contexts) written before each replay; outputs stay in the pool until the
/// same graph replays again. The store's tensors are baked in: one StepGraphs per store (`Model::reset` zeroes in place).
#[allow(dead_code)] // x / pend: for the verify (commit = false) users of the next milestone
pub struct RowsG { g: graph::Owned, ids: Tensor, pos: Tensor, packed: Option<Tensor>, pub logits: Tensor, pub x: Tensor, pub pend: Option<Pending> }
pub struct StepGraphs { list: Vec<((i64, bool, usize), RowsG, u64)>, cap: usize, tick: u64 }
impl Default for StepGraphs { fn default() -> Self { Self::new() } }
impl StepGraphs {
    pub fn new() -> Self {
        let cap = std::env::var("QWEN_STEP_GRAPHS").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize).max(1);
        StepGraphs { list: Vec::new(), cap, tick: 0 }
    }
    /// The graph of (r, commit), captured now if absent (capturing only records: the store is not touched).
    pub fn get(&mut self, m: &Model, seq: &mut Seq, r: i64, commit: bool) -> &RowsG {
        assert!((1..=super::model::DEC_ROWS).contains(&r), "step graph rows 1..=64");
        self.tick += 1;
        let t = self.tick;
        // (the output head's form depends on the declared logits consumer: model::with_head_topk)
        let key = (r, commit, super::model::head_topk());
        if let Some(i) = self.list.iter().position(|(k, _, _)| *k == key) {
            self.list[i].2 = t;
            return &self.list[i].1;
        }
        if self.list.len() >= self.cap {
            let lru = (0..self.list.len()).min_by_key(|&i| self.list[i].2).unwrap();
            self.list.swap_remove(lru);
        }
        assert!(seq.pending.is_none() && seq.pos + r <= seq.cap);
        let ids = Tensor::zeros([r], (Kind::Int64, dev()));
        let pos = Tensor::from_slice(&[seq.pos as i32]).to_device(dev());
        let packed = m.ple_row_bytes().map(|b| Tensor::zeros([r * b], (Kind::Uint8, dev())));
        let (g, (logits, x)) = capture_shared(|| m.run_dev(seq, &ids, &pos, packed.as_ref(), r, commit, false));
        let pend = seq.pending.take();
        self.list.push((key, RowsG { g, ids, pos, packed, logits, x, pend }, t));
        &self.list.last().unwrap().1
    }
    /// Device-fed replay: ids [R] int64, packed PLE inputs of the rows (device, `Model::ple_pack` layout) at the store's
    /// position. commit = true: the host bookkeeping (`Model::advance`) is the caller's (it knows the ids).
    /// `pos`: the position as a device int32 [1] (None: written from seq.pos; a host-to-device copy, which torch synchronizes).
    pub fn replay_dev(&mut self, m: &Model, seq: &mut Seq, ids: &Tensor, pos: Option<&Tensor>, packed: Option<&Tensor>, commit: bool) -> &RowsG {
        let r = ids.size()[0];
        let p0 = seq.pos;
        let g = self.get(m, seq, r, commit);
        put(&g.ids, ids);
        match pos { Some(p) => put(&g.pos, p), None => put(&g.pos, &Tensor::from_slice(&[p0 as i32])) }
        if let (Some(buf), Some(p)) = (&g.packed, packed) { put(buf, p); }
        g.g.replay();
        g
    }
    /// `Model::run` (all rows' logits) as a graph replay: returns the logits [R, vocab] (graph-pool tensor: read or copy it
    /// before this graph replays again).
    pub fn run(&mut self, m: &Model, seq: &mut Seq, ids: &[i64], commit: bool) -> Tensor {
        let idt = Tensor::from_slice(&ids.iter().map(|&t| super::vision::vocab_id(t)).collect::<Vec<_>>()).to_device(dev());
        let packed = m.ple_pack(seq, ids).map(|h| Tensor::from_slice(&h).to_device(dev()));
        let lg = self.replay_dev(m, seq, &idt, None, packed.as_ref(), commit).logits.shallow_clone();
        m.advance(seq, ids, commit);
        lg
    }
}

/// M4b: the draft picks of a coupled round with the requests' penalties / top-k (QWEN_DRAFT_XFORM, sampler.rs).
impl BatchG {
    /// Per sequence (store order) the draft transform; call after `set_draft_keys`, before the catch-up replay. A sequence with
    /// one also turns the coupled graphs on in a round without sampled sequences (greedy requests with a penalty). No-op unless
    /// captured with `coupled_on` and `draft_xform_on`.
    pub fn set_draft_x(&self, xs: &[super::sampler::DraftX]) {
        let Some(st) = &self.step else { return };
        let Some(k) = &st.cpl else { return };
        let Some((off, _)) = &k.x else { return };
        assert_eq!(xs.len(), self.nseg as usize);
        st.io.put(*off, xs);
        if xs.iter().any(|x| x.active()) { k.on.set(true); }
    }
}

/// M4c: the coarse output head for the verify / decode rows of a round.
impl BatchG {
    /// This round's head: per sequence (store order) its top-k need and penalties (coarse + exact-rescoring head, graphs captured
    /// per width on first use), or None (the exact head). Call before `round_greedy` / `verify`; it holds for the round.
    pub fn set_head(&mut self, head: Option<Vec<super::sampler::HeadSeq>>) {
        if let Some(h) = &head { assert_eq!(h.len(), self.nseg as usize); }
        self.head = head;
    }
    pub fn head_on(&self) -> bool { self.head.is_some() }
}

/// M4c: Qwen4 defaults of the draft policy (the environment overrides each): QWEN_SPEC_K 2 (first chain / batch floor), QWEN_SPEC_KMAX 3
/// with the θ = 0.7 bound (3+ sequences: 2, `for_batch`), and the rate rule's static cost QWEN_SPEC_COST (`default_cost`).
/// Service sweep 2026-12-05 (24 eval prompts x {greedy, official non-thinking, official thinking} x 192 tokens, outputs identical across
/// arms): c1 tok/s fixed k 1 / 2 / 3: 52.9 / 55.4 / 52.2, θ kmax 2 / 3 / 4 / 10: 55.0 / 55.2 / 54.8 / 55.2; c4 per stream fixed 1 / 2 / 3:
/// 36.8 / 36.3 / 33.8, θ kmax 2 / 3 / 4 / 10: 36.9 / 36.8 / 36.7 / 36.3; no drafts 36.4 (c1) / 26.3 (c4). Round time c1 27.6 ms + about
/// 3.7 ms per verified draft (2.2 verify row + 1.5 MTP draft step); acceptance d1 0.69, d2 | d1 0.40, d3 | d1 d2 0.28.
fn q4_defaults() -> bool { cfg::get().arch == cfg::Arch::Qwen4 }
fn default_cost() -> &'static str {
    // b = 1: base 28.2, per width 2.2, per draft step 1.5 (M5b curve 26.23 + 2.17 R; service sweep above); b = 4: base 38.1, 7.9 / width
    // M9: EXL3 backbone checkpoints keep 28.2. Their qwen-step curve is 18.6 + 2.30 R (FP8 checkpoint 25.6 + 2.31 R), but base 21.2
    // measured no gain in the service sweep (speed.sh ABBA, C1 0.5-1% behind 28.2 on prose / structured / code, C4 within noise)
    if q4_defaults() { "28.2,3.3,2.2,1.9,1.5,0.15" } else { "37.3,10.6,2.55,2.25,1.08,0.15" }
}
impl Policy {
    /// `from_env` with the loaded model's defaults (after Model::load).
    pub fn for_model() -> Self {
        let mut p = Policy::from_env();
        if q4_defaults() {
            if std::env::var("QWEN_SPEC_K").is_err() { p.k = 2; }
            if std::env::var("QWEN_SPEC_KMAX").is_err() && p.theta.is_some() { p.kmax = 3; }
        }
        p
    }
}
