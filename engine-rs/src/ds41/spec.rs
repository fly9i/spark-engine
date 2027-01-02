//! DSpark speculative decoding for DeepSeek-V4.1-Flash (docs/07 D6). The official repository implements only the draft
//! forward (`Transformer.forward_spec`, `DSparkBlock`, `DSparkAttention`); the verification loop is ours:
//!
//! - Draft: a sequence whose next token `tok` (position P = seq.pos) is known runs rows [tok, noise x (block - 1)] at
//!   positions P .. P + block - 1 through the three DSpark stages (ordinary blocks: window-only attention, 128-expert
//!   top-3 MoE). Their attention sees the stage's own window KV of the main model's positions [P - window, P) (seeded
//!   from the main model's target hidden states, `mtp_seed`) and all rows of the block (no causal mask inside the
//!   block). The shared head plus the Markov bias (low-rank embedding of the previous token, sequential) give the draft
//!   tokens d1 .. d_block for positions P + 1 .. P + block, and a confidence per draft.
//! - Verify: the main model runs [tok, d1 .. d_block] as one chunk (committing it), samples its own token at every row
//!   with the same per-position Gumbel key as plain decoding, and accepts the drafts while they equal those samples:
//!   with k accepted, tok and d1 .. dk stay committed, the state rolls back to P + k + 1 (`spec_rollback`: window
//!   ring slots, the compressor's open group, n-gram history, position), and the main sample at row k is the next tok.
//!   The emitted tokens are exactly the ones plain decoding with the same keys samples (the drafts only decide how many
//!   rows are verified at once); drafts sample with the same keys too, which couples them to the target.
//! - The accepted rows' target hidden states seed the stages' window KV for the next draft.
//! - DS41_SPEC_RS=1 (default off) for sampled sequences (T > 0): standard speculative sampling (Leviathan et al. 2023,
//!   Chen et al. 2023) instead of the key coupling. Drafts sample from q = softmax(draft logits / T) with their own
//!   keys (salted by seed and the round's position); the target accepts draft d at a row with probability
//!   min(1, p(d) / q(d)) (p = softmax(target logits / T), uniform of key(seed ^ SALT_U, position)), else samples
//!   max(p - q, 0) (Gumbel keys of seed ^ SALT_R) and stops; all accepted: the next row samples p as plain decoding
//!   does. Every emitted token is distributed exactly as plain sampling's (exact in exact arithmetic; the q used is the
//!   very logits the draft sampled from), not the same tokens for a seed. Its acceptance is the optimal 1 - TV(p, q) per
//!   draft, against the coupling's P(both Gumbel argmaxes agree). Greedy (T = 0) is unchanged.
use super::cfg::{Cfg, Split};
use super::load::Checkpoint;
use super::model::{attn_fused, graph_on, rmsn, rot, Fp8W, Layer, Model, Seq};
use super::ops;
use crate::rtorch::{Device, Kind, Tensor};

pub struct Mtp {
    pub layers: Vec<Layer>,
    main_proj: Fp8W,
    main_proj_mine: Option<Fp8W>,
    main_norm: Tensor,
    norm: Tensor,
    markov_embed: Tensor,   // [vocab, rank] BF16, every row (looked up by token)
    markov_head: Tensor,    // [v1 - v0, rank] BF16, this rank's vocabulary rows
    markov_fp4: Option<(Tensor, Tensor)>, // optional L2 MXFP4 [v1 - v0, 128] + [v1 - v0, 8]
    conf: Tensor,           // [dim + rank] FP32
    wkv_all: Option<Fp8W>,  // stacked [n_mtp * head_dim, dim] FP8 for single-launch mtp_seed
}

impl Mtp {
    pub(super) fn markov_head(&self) -> &Tensor { &self.markov_head }
    pub(super) fn markov_fp4_enabled(&self) -> bool { self.markov_fp4.is_some() }
    pub fn load(ck: &Checkpoint, c: &Cfg, sp: &Split, fp4: &Tensor, dev: Device) -> Mtp {
        let mut layers: Vec<Layer> = (0..c.n_mtp).map(|i| {
            let mut l = Model::load_block(ck, c, sp, &format!("mtp.{i}"), c.n_layers + i, c.mtp_experts, c.mtp_active, fp4);
            Model::pack_experts(&mut l, dev);
            l
        }).collect();
        let mode = super::kern::mtp_dense_fp4_mode();
        if dev.is_cuda() && mode > 0 {
            let saved: i64 = layers.iter_mut().map(|l| Model::quantize_mtp_fp4(l, mode)).sum();
            eprintln!("[ds41] rank{} MTP dense MXFP4 (mode={}): saved {:.1} MB", sp.rank, mode, saved as f64 / 1e6);
        }
        let last = c.n_mtp - 1;
        let main_proj = Model::fp8(ck, "mtp.0.main_proj");
        let main_proj_mine = (dev.is_cuda() && super::kern::mtp_main_proj_fp4_on() && sp.world >= 2).then(|| {
            let blocks = main_proj.n() / 32;
            let (world, rank) = (sp.world as i64, sp.rank as i64);
            let b0 = |r: i64| blocks * r / world;
            let mut mine = main_proj.rows(b0(rank) * 32, (b0(rank + 1) - b0(rank)) * 32);
            let saved = mine.quantize_fp4();
            eprintln!("[ds41] rank{} MTP main_proj slice MXFP4: saved {:.1} MB", sp.rank, saved as f64 / 1e6);
            mine
        });
        let mut markov_head = ck.rows(&format!("mtp.{last}.markov_head.head.weight"), sp.v0, sp.v1 - sp.v0, Kind::BFloat16);
        let markov_fp4 = (dev.is_cuda() && super::kern::markov_fp4_on() && markov_head.size()[1] == 256 && markov_head.size()[0] % 16 == 0).then(|| {
            let (wq, ws) = super::kern::markov_fp4_quant(&markov_head);
            eprintln!("[ds41] rank{} markov_head MXFP4: {:.1} MB (vs {:.1} MB BF16)", sp.rank, (wq.numel() + ws.numel()) as f64 / 1e6, (markov_head.numel() * 2) as f64 / 1e6);
            (wq, ws)
        });
        if markov_fp4.is_some() {
            // BF16 markov_head is unused when markov_fp4 is active; drop it before ExpertCache sizing.
            markov_head = Tensor::empty([0], (Kind::BFloat16, dev));
        }
        let wkv_stack_on = std::env::var("DS41_MTP_WKV_STACK").map_or(true, |v| v != "0");
        let wkv_all = (wkv_stack_on && dev.is_cuda() && layers.len() > 1
            && layers.iter().all(|l| l.attn.wkv.fp4.is_none() && l.attn.wkv.n() % 32 == 0)).then(|| {
            let ws: Vec<Tensor> = layers.iter().map(|l| l.attn.wkv.w.shallow_clone()).collect();
            let ss: Vec<Tensor> = layers.iter().map(|l| l.attn.wkv.s.shallow_clone()).collect();
            Fp8W { w: Tensor::cat(&ws, 0).contiguous(), s: Tensor::cat(&ss, 0).contiguous(), fp4: None, c7: None }
        });
        Mtp {
            layers,
            main_proj,
            main_proj_mine,
            main_norm: ck.get("mtp.0.main_norm.weight", Kind::BFloat16),
            norm: ck.get(&format!("mtp.{last}.norm.weight"), Kind::BFloat16),
            markov_embed: ck.get(&format!("mtp.{last}.markov_head.embed.weight"), Kind::BFloat16),
            markov_head,
            markov_fp4,
            conf: ck.get(&format!("mtp.{last}.confidence_head.proj.weight"), Kind::Float).view(-1),
            wkv_all,
        }
    }
}

/// DS41_MTP_SINGLE_GRAPH (default on; 0 off): capture all MTP stages + window attention + draft head as one CUDA graph
/// (device descriptor upload per replay instead of 3 eager window-attention breaks and 7 graph replays).
fn mtp_single_graph_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_MTP_SINGLE_GRAPH").map_or(true, |v| v != "0"))
}

struct MtpSingleGraph {
    g: crate::tp::graph::Owned,
    desc_dev: Tensor,
    slot: usize,
    host: [super::kern::HostBuf; 2],
    fence: [super::kern::Event; 2],
    calls: std::cell::Cell<usize>,
}

/// The draft body (stages + head) as CUDA graphs for B sequences: either one single graph (`single`, with device
/// descriptors for the window attentions) or per-stage S1/S3 + fin with eager window attention in between.
pub struct MtpGraph {
    pos: Tensor, h0: Tensor,
    s1: Vec<crate::tp::graph::Owned>, s3: Vec<crate::tp::graph::Owned>, fin: Option<crate::tp::graph::Owned>,
    single: Option<MtpSingleGraph>,
    mid: Vec<[Tensor; 2]>, obuf: Vec<Tensor>, xf: Tensor, logits: Tensor, _keep: Vec<Tensor>,
    mk: Option<MarkovGraph>,
    mk_margin: Option<MarkovGraph>,
}

/// The sequential part of a draft (DS41_DRAFT_GRAPH, default on) as one graph per B on top of the body graph's head
/// logits: for each of the `block` drafts the Markov bias of the previous token, the Gumbel top-1 of this rank's
/// vocabulary slice (rs_gumbel_argmax_packet, bitwise the eager noise + max_dim), the cross-rank choice
/// (head_select::choose) and the confidence. The tokens stay on the device from one step to the next, so a draft costs
/// one parameter upload and one read-back instead of a host round trip (allreduce read + confidence read) per draft.
static DRAFT_CHECK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DRAFT_CHECK_BAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub struct MarkovGraph { prev: Tensor, temps: Tensor, keys: Tensor, out: Tensor, qloc: Option<Tensor>, g: crate::tp::graph::Owned, _keep: Vec<Tensor> }

/// DS41_SPEC_RS=1: rejection-sampling verification for sampled sequences (module doc). Default off: measured 2026-10-28
/// on the service (open texts and thinking at T = 1, DS41_RS_STATS on the same rows) its expected acceptance 1 - TV is
/// only 0.615 against the key coupling's 0.603 (DSpark's q is close to p in shape), and the service speed was flat
/// (45.84 vs 45.78 tok/s, the q gather and verdict eat the +1.2% tokens per round); off keeps T > 0 output a function
/// of the seed alone (the same as plain decoding), bitwise as before.
pub fn rs_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SPEC_RS").is_ok_and(|v| v == "1")) }
const SALT_D: u64 = 0x6a09_e667_f3bc_c908;
const SALT_R: u64 = 0xbb67_ae85_84ca_a73b;
const SALT_U: u64 = 0x3c6e_f372_fe94_f82b;
/// The seed of a draft's Gumbel keys: the plain one (coupled to the target) unless rejection sampling verifies it, then
/// salted and fresh for every round (p0: the round's pending position).
fn draft_seed(seed: u64, temp: f32, p0: i64) -> u64 {
    if rs_on() && temp > 0.0 { seed ^ SALT_D ^ (p0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { seed }
}
/// DS41_DRAFT_TSCALE (key coupling only, T > 0): the drafts sample at temperature T x this. With the shared keys the
/// draft is argmax(draft logits / (T s) + G) against the target's argmax(logits / T + G): a sharper draft distribution
/// matches the target's sample more often. Only which drafts are proposed changes; every emitted token is the target's
/// own keyed sample, bitwise the same for a seed. Measured 2026-10-28 (DS41_RS_STATS_X, open texts + thinking at T = 1,
/// 3455 rows): expected acceptance 0.609 at 1.0, 0.619 at 0.6 / 0.7, 0.618 at 0.8, 0.601 at 1.1 (1 - TV: 0.622). Service
/// A/B with fixed seeds (same 15 texts byte for byte in every arm): tokens per round 1.972 / 1.984 -> 2.013 / 2.022,
/// 44.3 -> 45.5 tok/s. Default 0.7 (1 = the earlier behaviour).
pub(super) fn draft_tscale() -> f32 {
    static E: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_DRAFT_TSCALE").ok().and_then(|v| v.parse::<f32>().ok()).filter(|&x| x > 0.0).unwrap_or(0.7))
}
/// A uniform in [0, 1) from a key (splitmix64 finalizer, 53 bits).
fn unif(k: u64) -> f64 {
    let mut z = k.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn draft_graph_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_DRAFT_GRAPH").map_or(true, |v| v != "0")) }

/// How many drafts to verify: the longest prefix whose estimated probability of being accepted entirely (product of
/// sigmoid(confidence)) stays at or above DS41_SPEC_MIN_P (0.15), at most DS41_SPEC_D (all).
pub fn spec_len(conf: &[f32], max: usize) -> usize {
    let min_p = std::env::var("DS41_SPEC_MIN_P").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.15);
    let cap = std::env::var("DS41_SPEC_D").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(max).min(max);
    let mut p = 1f32;
    let mut d = 0;
    while d < cap {
        p *= 1.0 / (1.0 + (-conf[d]).exp());
        if p < min_p { break; }
        d += 1;
    }
    d
}

// Each graph owns h0 outside the graph pool. The first call fills all rows, subsequent calls
// only update the variable prefix of each block. Noise *embeddings* are constant, but positions,
// attention and all later hidden states must still be computed for every row.
fn draft_static() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_DRAFT_STATIC").map_or(true, |v| v != "0"))
}

// Optional end-to-end replay assertion, including HC expansion, inter-sequence strides and
// both stages. The extra collective is enabled explicitly on *all* ranks only in tests.
fn check_draft_input(m: &Model, h0: &Tensor, ids: &[i64], bsz: usize) {
    static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*CHECK.get_or_init(|| std::env::var("DS41_DRAFT_STATIC_CHECK").as_deref() == Ok("1")) { return; }
    let rows = h0.size()[0];
    let mut full = vec![m.c.dspark_noise; rows as usize];
    for (dst, src) in full.chunks_exact_mut(rows as usize / bsz).zip(ids.chunks_exact(ids.len() / bsz)) {
        dst[..src.len()].copy_from_slice(src);
    }
    let reference = m.embed(&super::kern::upload_i64(&full, m.dev))
        .unsqueeze(1).expand([rows, m.c.hc, m.c.dim], false).contiguous();
    assert!(h0.view_dtype(Kind::Uint8).equal(&reference.view_dtype(Kind::Uint8)));
    eprintln!("[ds41-draft] static input exact: batch={bsz} rows={rows} dynamic={}", ids.len());
}

fn refresh_draft(h0: &mut Tensor, e: &Tensor, batch: usize) {
    let (rows, hc, dim) = (h0.size()[0], h0.size()[1], h0.size()[2]);
    let b = batch as i64;
    if e.size()[0] == rows {
        h0.copy_(&e.unsqueeze(1).expand([rows, hc, dim], false));
    } else {
        let real = e.size()[0] / b;
        assert!(real > 0 && real * b == e.size()[0] && rows % b == 0);
        h0.view([b, rows / b, hc, dim]).narrow(1, 0, real)
            .copy_(&e.view([b, real, 1, dim]).expand([b, real, hc, dim], false));
    }
}

/// What a verify changed, to roll back to any accepted length.
pub struct Rollback { pos0: i64, n: i64, ring: Vec<Tensor>, saved: Option<Tensor>, epoch: Option<u64> }
/// DS41_RING_FUSED (default on; 0: an index_select / index_copy per layer): the window rings' checkpoint and rollback of
/// a speculative round in one launch each (kern::ring_save / ring_restore; the same bytes).
fn ring_fused_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_RING_FUSED").map_or(true, |v| v != "0")) }

/// FP32 rows [m, n] = x [m, k] . W^T for BF16 W (the BF16 GEMV in chunks of 16 rows).
fn head_rows(x: &Tensor, w: &Tensor) -> Tensor {
    let m = x.size()[0];
    let parts: Vec<Tensor> = (0..m).step_by(16).map(|r| super::kern::bf16_gemv(&x.narrow(0, r, 16.min(m - r)), w)).collect();
    Tensor::cat(&parts, 0)
}
impl Model {
    /// The draft rows' head logits: MXFP4 (DS41_DRAFT_HEAD_FP4=1), else FP8 copy (DS41_DRAFT_HEAD_FP8), else BF16.
    fn draft_head(&self, x: &Tensor) -> Tensor {
        if let Some(h4) = &self.head4 {
            let m = x.size()[0];
            let parts: Vec<Tensor> = (0..m).step_by(32).map(|r| super::kern::mxfp4_gemv_mx(&x.narrow(0, r, 32.min(m - r)), &h4.w, &h4.s, h4.n, h4.k)).collect();
            return Tensor::cat(&parts, 0);
        }
        let Some(h8) = &self.head8 else {
            return if self.head.size()[0] == 0 { self.logits_local(x) } else { head_rows(x, &self.head) };
        };
        let m = x.size()[0];
        let parts: Vec<Tensor> = (0..m).step_by(16).map(|r| super::kern::fp8_gemv_mx(&x.narrow(0, r, 16.min(m - r)), &h8.w, &h8.s)).collect();
        Tensor::cat(&parts, 0)
    }
}

impl Model {
    /// Samples one token per row from this rank's vocabulary slice of the logits [B, v1 - v0] (the same rule as the
    /// serve loop: temperature 0 = argmax, else argmax of logits + temperature-scaled Gumbel noise of key(seed, pos)),
    /// combined across ranks (largest value, lowest vocabulary id on ties: the global argmax).
    /// One token per row of `local` (this rank's vocabulary slice [R, v1 - v0], e.g. Model::forward_rows_local), the
    /// row's temperature and key: the same token as serve::sample on the full row (argmax of logits + T*G(key, column),
    /// the noise is per global column; ties to the lowest index), from (value, index) packets of every rank instead of
    /// the full rows. Every rank calls it (a collective); one copy to the host.
    pub fn sample_rows(&self, local: &Tensor, temps: &[f32], keys: &[u64]) -> Vec<i64> {
        let r = local.size()[0] as usize;
        assert!(temps.len() == r && keys.len() == r);
        (0..r).step_by(64).flat_map(|a| { let n = 64.min(r - a); self.sample_split(&local.narrow(0, a as i64, n as i64), &temps[a..a + n], &keys[a..a + n]) }).collect()
    }
    /// Certified L0 coarse-to-fine verify head + fused Gumbel-max argmax from final hidden states `x [R, dim]` BF16.
    /// Produces 100% bitwise-identical tokens to `sample_rows(&self.logits_local(x), temps, keys)` at both T == 0 and T > 0.
    pub fn sample_rows_from_x(&self, x: &Tensor, temps: &[f32], keys: &[u64]) -> Vec<i64> {
        let Some(c6) = self.head_c6.as_ref() else {
            return self.sample_rows(&self.logits_local(x), temps, keys);
        };
        let r = x.size()[0] as usize;
        assert!(temps.len() == r && keys.len() == r);
        let world = self.sp.world as i64;
        let rank = self.sp.rank as i64;
        let mut ws_ref = self.head_ws.borrow_mut();
        let ws = ws_ref.get_or_insert_with(|| super::kern::HeadCoarseWs::new(c6, world, self.dev));
        static STATS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let want_stats = *STATS.get_or_init(|| std::env::var("DS41_VERIFY_HEAD_STATS").as_deref() == Ok("1"));
        let mut out = Vec::with_capacity(r);
        let mut deferred_pkts: Vec<(usize, Tensor)> = Vec::new();
        let flush_deferred = |pkts: &mut Vec<(usize, Tensor)>, out: &mut Vec<i64>| {
            if pkts.is_empty() { return; }
            let flat: Vec<Tensor> = pkts.iter().map(|(_, p)| p.view([-1])).collect();
            let joined = if flat.len() == 1 { flat[0].shallow_clone() } else { Tensor::cat(&flat, 0) };
            let host: Vec<f32> = Vec::<f32>::try_from(joined.to_device(Device::Cpu)).unwrap();
            let mut off = 0usize;
            for &(n, _) in pkts.iter() {
                for row in 0..n {
                    let mut best = (host[off + row * 2], host[off + row * 2 + 1] as i64);
                    for k in 1..world as usize {
                        let (val, id) = (host[off + (k * n + row) * 2], host[off + (k * n + row) * 2 + 1] as i64);
                        if (val.is_nan() && !best.0.is_nan()) || (!best.0.is_nan() && val > best.0) { best = (val, id); }
                    }
                    out.push(best.1);
                }
                off += (world as usize) * n * 2;
            }
            pkts.clear();
        };
        for a in (0..r).step_by(32) {
            let n = 32.min(r - a);
            let xc = x.narrow(0, a as i64, n as i64);
            let pkt_opt = if let Some(hc) = &self.head_c12 {
                super::kern::c12_head_coarse_argmax_c12(&xc, hc, c6, ws, self.sp.v0, &temps[a..a + n], &keys[a..a + n], world, rank)
            } else {
                super::kern::c12_head_coarse_argmax(&xc, &self.head, c6, ws, self.sp.v0, &temps[a..a + n], &keys[a..a + n], world, rank)
            };
            let Some(pkt) = pkt_opt else {
                flush_deferred(&mut deferred_pkts, &mut out);
                out.extend(self.sample_rows(&self.logits_local(&xc), &temps[a..a + n], &keys[a..a + n]));
                continue;
            };
            if world > 1 { crate::tp::allreduce(&pkt); }
            if want_stats && rank == 0 {
                let cnts: Vec<i32> = Vec::<i32>::try_from(ws.cnt.narrow(0, 0, n as i64).to_device(Device::Cpu)).unwrap();
                let ovf: i32 = ws.overflow.int64_value(&[0]) as i32;
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let c = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if c <= 20 || c % 50 == 0 {
                    eprintln!("[ds41-head-c6] call {c} m={n} cand={cnts:?} ovf={} mask={:#010x}", u8::from(ovf != 0), ovf as u32);
                }
            }
            if r > 32 {
                deferred_pkts.push((n, pkt.copy()));
            } else {
                deferred_pkts.push((n, pkt));
            }
        }
        flush_deferred(&mut deferred_pkts, &mut out);
        if super::kern::verify_head_check() {
            let exact = self.sample_rows(&self.logits_local(x), temps, keys);
            assert_eq!(out, exact, "DS41_VERIFY_HEAD_CHECK: coarse verify head diverged from exact C12 head!");
        }
        out
    }
    fn sample_split(&self, lg: &Tensor, temps: &[f32], keys: &[u64]) -> Vec<i64> {
        extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
        let b = lg.size()[0];
        let mut l = lg.to_kind(Kind::Float).contiguous();
        if temps.iter().any(|&t| t > 0.0) {
            let noise = Tensor::zeros_like(&l);
            assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), noise.stride()[0], b as i32, l.size()[1] as i32, self.sp.v0, temps.as_ptr(), keys.as_ptr()) }, 0);
            l = l + noise;
        }
        let (v, i) = l.max_dim(-1, false);
        let world = self.sp.world as i64;
        let buf = Tensor::zeros([world, b, 2], (Kind::Float, self.dev));
        let _ = buf.get(self.sp.rank as i64).copy_(&Tensor::stack(&[v, (i + self.sp.v0).to_kind(Kind::Float)], 1));
        if world > 1 { crate::tp::allreduce(&buf); }
        let host: Vec<f32> = Vec::<f32>::try_from(buf.to_device(Device::Cpu).view(-1)).unwrap();
        (0..b as usize).map(|r| {
            let mut best = (host[r * 2], host[r * 2 + 1] as i64);
            for k in 1..world as usize {
                let (val, id) = (host[(k * b as usize + r) * 2], host[(k * b as usize + r) * 2 + 1] as i64);
                if (val.is_nan() && !best.0.is_nan()) || (!best.0.is_nan() && val > best.0) { best = (val, id); }
            }
            best.1
        }).collect()
    }

    /// main_proj.mm(hidden) with the output rows split over the ranks (DS41_MTP_SEED_SPLIT, default on; 0: every rank
    /// all of them): rank r computes 32-row blocks [r B / w, (r + 1) B / w) (each output row's GEMV is the same alone:
    /// bitwise) and one all-gather assembles them -- a third of the 79 MB weight read per round at TP3.
    fn mtp_main_proj(&self, w: &super::model::Fp8W, hidden: &Tensor) -> Tensor {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let (world, rank) = (self.sp.world as i64, self.sp.rank as i64);
        let n = hidden.size()[0];
        if !*ON.get_or_init(|| std::env::var("DS41_MTP_SEED_SPLIT").map_or(true, |v| v != "0")) || world < 2 || n > super::kern::wide_rows() || crate::tp::graph::capturing() {
            return w.mm(hidden);
        }
        let blocks = w.n() / 32;
        let b0 = |r: i64| blocks * r / world;
        let bmax = (0..world).map(|r| b0(r + 1) - b0(r)).max().unwrap();
        let mine = match self.mtp.as_ref().and_then(|mt| mt.main_proj_mine.as_ref()) {
            Some(m) => m.mm(hidden),
            None => w.rows(b0(rank) * 32, (b0(rank + 1) - b0(rank)) * 32).mm(hidden),
        };           // [n, my rows] BF16
        let pad = if mine.size()[1] == bmax * 32 {
            mine.contiguous()
        } else {
            let pad = Tensor::zeros([n, bmax * 32], (Kind::BFloat16, self.dev));
            let _ = pad.narrow(1, 0, mine.size()[1]).copy_(&mine);
            pad
        };
        let all = super::model::sp_ag_pub(&pad, world * n).view([world, n, bmax * 32]);
        if blocks % world == 0 && n == 1 {
            all.view([1, w.n()])
        } else {
            Tensor::cat(&(0..world).map(|r| all.select(0, r).narrow(1, 0, (b0(r + 1) - b0(r)) * 32)).collect::<Vec<_>>(), 1)
        }
    }
    /// The DSpark stages' window KV for main positions [pos0, pos0 + n) from their target hidden rows [n, 3 dim].
    pub fn mtp_seed(&self, seq: &mut Seq, hidden: &Tensor, pos0: i64) {
        let Some(mt) = &self.mtp else { return };
        let c = &self.c;
        let n = hidden.size()[0];
        let keep = n.min(c.window);
        let (hidden, pos0) = (hidden.narrow(0, n - keep, keep), pos0 + n - keep);
        let mp = self.mtp_main_proj(&mt.main_proj, &hidden);
        let q8_direct = super::model::decode_norm_q8_on()
            && keep <= super::kern::wide_rows().min(64)
            && mt.wkv_all.as_ref().is_some_and(|w| w.mm_bf16_q_ok(keep, mp.size()[1]));
        let (main_x, kv_all) = if q8_direct {
            match super::kern::rms_norm_cl_q8(&mp, &mt.main_norm, c.norm_eps, None, keep, false) {
                Some((_, q, s)) => (None, mt.wkv_all.as_ref().and_then(|w| w.mm_bf16_q(&q, &s))),
                None => {
                    let y = rmsn(&mp, &mt.main_norm, c.norm_eps);
                    let kv = mt.wkv_all.as_ref().map(|w| w.mm(&y));
                    (Some(y), kv)
                }
            }
        } else {
            let y = rmsn(&mp, &mt.main_norm, c.norm_eps);
            let kv = mt.wkv_all.as_ref().map(|w| w.mm(&y));
            (Some(y), kv)
        };
        if let Some(all) = &kv_all {
            if super::model::decode_norm_q8_on() && mt.layers.iter().all(|l| l.attn.wkv.n() == c.head_dim) {
                let ws: Vec<&Tensor> = mt.layers.iter().map(|l| &l.attn.kv_norm).collect();
                let fs: Vec<&Tensor> = mt.layers.iter().map(|l| l.attn.rope.freqs()).collect();
                let wins: Vec<&Tensor> = seq.mtp_win.iter().collect();
                if super::kern::mtp_seed_kv_commit(all, &ws, &fs, &wins, c.head_dim, c.rope_dim, pos0, c.window, c.norm_eps) {
                    return;
                }
            }
        }
        let pos = Tensor::arange_start(pos0, pos0 + keep, (Kind::Int64, self.dev));
        let slot = pos.remainder(c.window);
        let mut off_col = 0i64;
        for (i, layer) in mt.layers.iter().enumerate() {
            let a = &layer.attn;
            let proj = match &kv_all {
                Some(all) => { let d = a.wkv.n(); let s = all.narrow(1, off_col, d); off_col += d; s }
                None => a.wkv.mm(main_x.as_ref().unwrap()),
            };
            let kv = if super::model::decode_norm_q8_on() {
                super::kern::rmsn_rope_act_quant_strided(&proj, &a.kv_norm, c.norm_eps, &pos, a.rope.freqs(), c.rope_dim, false)
                    .unwrap_or_else(|| super::kern::act_quant(&rot(&rmsn(&proj, &a.kv_norm, c.norm_eps), &a.rope, &pos, c.rope_dim, false)))
            } else {
                super::kern::act_quant(&rot(&rmsn(&proj, &a.kv_norm, c.norm_eps), &a.rope, &pos, c.rope_dim, false))
            };
            let _ = seq.mtp_win[i].index_copy_(0, &slot, &kv);
        }
    }

    /// Seed accepted verification rows. Batching shares main_proj, its all-gather
    /// and the draft KV projections across sequences.
    pub fn mtp_seed_batch(&self, seqs: &mut [&mut Seq], hids: &[Tensor], pos0s: &[i64]) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("DS41_MTP_SEED_BATCH").map_or(true, |v| v != "0"));
        let Some(mt) = &self.mtp else { return };
        // A single accepted path can itself exceed 16 rows. Keep verification
        // projections on the same kernels as one-row decoding even when we
        // bypass batching. Prefill calls mtp_seed directly and is unaffected.
        let batched = on && seqs.len() > 1;
        let _wide = (batched || super::kern::batch_inv_on()).then(super::kern::WideScope::new);
        if !batched {
            for ((s, h), &p0) in seqs.iter_mut().zip(hids).zip(pos0s) {
                self.mtp_seed(s, h, p0);
            }
            return;
        }
        let c = &self.c;
        let mut keeps = Vec::with_capacity(seqs.len());
        let mut slices = Vec::with_capacity(seqs.len());
        let mut posv = Vec::new();
        for (h, &p0) in hids.iter().zip(pos0s) {
            let n = h.size()[0];
            let keep = n.min(c.window);
            let p_start = p0 + n - keep;
            keeps.push(keep);
            slices.push(h.narrow(0, n - keep, keep));
            posv.extend(p_start..p_start + keep);
        }
        let tot: i64 = keeps.iter().sum();
        if tot == 0 { return; }
        if tot > super::kern::wide_rows() {
            for ((s, h), &p0) in seqs.iter_mut().zip(hids).zip(pos0s) {
                self.mtp_seed(s, h, p0);
            }
            return;
        }
        let hid_cat = Tensor::cat(&slices, 0);
        let pos = super::kern::upload_i64(&posv, self.dev);
        let mp = self.mtp_main_proj(&mt.main_proj, &hid_cat);
        let q8_direct = super::model::decode_norm_q8_on()
            && tot <= super::kern::wide_rows().min(64)
            && mt.wkv_all.as_ref().is_some_and(|w| w.mm_bf16_q_ok(tot, mp.size()[1]));
        let (main_x, kv_all) = if q8_direct {
            match super::kern::rms_norm_cl_q8(&mp, &mt.main_norm, c.norm_eps, None, tot, false) {
                Some((_, q, sc)) => (None, mt.wkv_all.as_ref().and_then(|w| w.mm_bf16_q(&q, &sc))),
                None => {
                    let y = rmsn(&mp, &mt.main_norm, c.norm_eps);
                    let kv = mt.wkv_all.as_ref().map(|w| w.mm(&y));
                    (Some(y), kv)
                }
            }
        } else {
            let y = rmsn(&mp, &mt.main_norm, c.norm_eps);
            let kv = mt.wkv_all.as_ref().map(|w| w.mm(&y));
            (Some(y), kv)
        };
        let can_batch_commit = super::model::ops_fused_pub()
            && keeps.iter().all(|&k| k <= c.window)
            && seqs.iter().all(|s| s.mtp_win.iter().all(|w| w.is_contiguous()));
        let win_tbl = can_batch_commit.then(|| {
            let mut flat = Vec::with_capacity(mt.layers.len() * tot as usize);
            for i in 0..mt.layers.len() {
                for (s, &keep) in seqs.iter().zip(&keeps) {
                    let p = s.mtp_win[i].data_ptr() as u64;
                    for _ in 0..keep { flat.push(p); }
                }
            }
            super::kern::WinCommitTable::upload(&flat, self.dev)
        });
        let slot_all = (!can_batch_commit).then(|| pos.remainder(c.window));
        let mut off_col = 0i64;
        for (i, layer) in mt.layers.iter().enumerate() {
            let a = &layer.attn;
            let proj = match &kv_all {
                Some(all) => { let d = a.wkv.n(); let s = all.narrow(1, off_col, d); off_col += d; s }
                None => a.wkv.mm(main_x.as_ref().unwrap()),
            };
            let kv = if super::model::decode_norm_q8_on() {
                super::kern::rmsn_rope_act_quant_strided(&proj, &a.kv_norm, c.norm_eps, &pos, a.rope.freqs(), c.rope_dim, false)
                    .unwrap_or_else(|| super::kern::act_quant(&rot(&rmsn(&proj, &a.kv_norm, c.norm_eps), &a.rope, &pos, c.rope_dim, false)))
            } else {
                super::kern::act_quant(&rot(&rmsn(&proj, &a.kv_norm, c.norm_eps), &a.rope, &pos, c.rope_dim, false))
            };
            if let Some(wt) = &win_tbl {
                super::kern::win_commit_rows(wt.layer_ptr(i, tot as usize), &kv, &pos, c.window);
            } else {
                let sa = slot_all.as_ref().unwrap();
                let mut off = 0i64;
                for (s, &keep) in seqs.iter_mut().zip(&keeps) {
                    if keep > 0 {
                        let _ = s.mtp_win[i].index_copy_(0, &sa.narrow(0, off, keep), &kv.narrow(0, off, keep));
                        off += keep;
                    }
                }
            }
        }
    }

    /// Drafts for each sequence (toks[b] at position seqs[b].pos): (draft tokens, confidences), `block` each.
    pub fn mtp_draft(&self, seqs: &[&mut Seq], toks: &[i64], temps: &[f32], seeds: &[u64]) -> (Vec<Vec<i64>>, Vec<Vec<f32>>) {
        let (d, cf, _) = self.mtp_draft_branches(seqs, toks, temps, seeds);
        (d, cf)
    }

    /// Drafts plus optional top-2 branch candidates (DS41_SPEC_TREE) for each sequence.
    pub fn mtp_draft_branches(&self, seqs: &[&mut Seq], toks: &[i64], temps: &[f32], seeds: &[u64]) -> (Vec<Vec<i64>>, Vec<Vec<f32>>, Vec<Option<super::tree::DraftBranch>>) {
        let _g = crate::rtorch::no_grad_guard();
        let scaled: Vec<f32> = temps.iter().map(|&t| if rs_on() { t } else { t * draft_tscale() }).collect();
        let temps = &scaled[..];
        assert!(self.mtp.is_some(), "DSpark stages not loaded (DS41_MTP=1)");
        let c = &self.c;
        let dev = self.dev;
        let blk = c.dspark_block;
        let reuse = graph_on() && draft_static() && self.mtp_graphs.borrow().contains_key(&seqs.len());
        let mut ids = Vec::with_capacity(if reuse { toks.len() } else { toks.len() * blk as usize });
        let mut posv = Vec::new();
        for (s, &t) in seqs.iter().zip(toks) {
            ids.push(t);
            if !reuse { ids.extend(std::iter::repeat(c.dspark_noise).take(blk as usize - 1)); }
            posv.extend(s.pos..s.pos + blk);
        }
        let pos = super::kern::upload_i64(&posv, dev);
        let e = self.embed(&super::kern::upload_i64(&ids, dev)); // variable prefix on replay
        if graph_on() && draft_graph_on() && self.draft_debug.borrow().is_none() {
            let out = self.mtp_draft_graph(seqs, &e, &pos, toks, temps, seeds, &ids);
            static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CHECK.get_or_init(|| std::env::var("DS41_DRAFT_GRAPH_CHECK").as_deref() == Ok("1")) {
                // the eager loop on the same head logits (the body graph's outputs, untouched by the Markov graph)
                let (xf, logits) = {
                    let g = self.mtp_graphs.borrow();
                    let g = &g[&seqs.len()];
                    (g.xf.copy(), g.logits.copy())
                };
                let (d, cf) = self.markov_eager(seqs, &xf, &logits, toks, temps, seeds);
                let bad_d = d.iter().zip(&out.0).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).sum::<usize>();
                let bad_c = cf.iter().zip(&out.1).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()).sum::<usize>();
                let n = DRAFT_CHECK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let bad = DRAFT_CHECK_BAD.fetch_add((bad_d + bad_c > 0) as usize, std::sync::atomic::Ordering::Relaxed) + (bad_d + bad_c > 0) as usize;
                if bad_d + bad_c > 0 || n % 200 == 0 {
                    eprintln!("[ds41-draft-check] round {n} B {}: {bad_d} draft / {bad_c} confidence mismatches (rounds with any: {bad})", seqs.len());
                }
            }
            return out;
        }
        let (xf, logits) = if graph_on() { self.mtp_body_graph(seqs, &e, &pos, true, &ids) } else { self.mtp_body(seqs, &e, &pos, None) };
        let (d, cf) = self.markov_eager(seqs, &xf, &logits, toks, temps, seeds);
        (d, cf, vec![None; seqs.len()])
    }

    /// The Markov / sampling / confidence steps of a draft with a host round trip per draft (DS41_DRAFT_GRAPH=0, the
    /// draft probe's per-step logits, DS41_DRAFT_GRAPH_CHECK's reference).
    fn markov_eager(&self, seqs: &[&mut Seq], xf: &Tensor, logits: &Tensor, toks: &[i64], temps: &[f32], seeds: &[u64]) -> (Vec<Vec<i64>>, Vec<Vec<f32>>) {
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let dev = self.dev;
        let (bsz, blk) = (seqs.len(), c.dspark_block);
        let mut drafts = vec![Vec::new(); bsz];
        let mut confs = vec![Vec::new(); bsz];
        let mut prev: Vec<i64> = toks.to_vec();
        let conf_x = mt.conf.narrow(0, 0, c.dim);
        let conf_m = mt.conf.narrow(0, c.dim, c.dspark_markov_rank);
        let mut qs = Vec::new();
        for j in 0..blk {
            let emb = mt.markov_embed.index_select(0, &super::kern::upload_i64(&prev, dev));     // [B, rank]
            let bias = if let Some((wq, ws)) = &mt.markov_fp4 { super::kern::markov_fp4_gemv(&emb, wq, ws) } else { super::kern::bf16_gemv(&emb, &mt.markov_head) };                                 // [B, v1 - v0]
            let rows = super::kern::upload_i64(&(0..bsz as i64).map(|b| b * blk + j).collect::<Vec<_>>(), dev);
            let lg = logits.index_select(0, &rows) + bias;
            if let Some(v) = self.draft_debug.borrow_mut().as_mut() {
                let full = Tensor::zeros([bsz as i64, c.vocab], (Kind::Float, dev));
                full.narrow(1, self.sp.v0, self.sp.v1 - self.sp.v0).copy_(&lg);
                if self.sp.world > 1 { crate::tp::allreduce(&full); }
                v.push(full);
            }
            let keys: Vec<u64> = seqs.iter().enumerate().map(|(b, s)| crate::sampling::key(draft_seed(seeds[b], temps[b], s.pos), (s.pos + j + 1) as u64)).collect();
            let next = self.sample_split(&lg, temps, &keys);
            qs.push(lg.to_kind(Kind::Float));
            let cf = (xf.index_select(0, &rows).to_kind(Kind::Float).matmul(&conf_x) + emb.to_kind(Kind::Float).matmul(&conf_m)).to_device(Device::Cpu);
            let cf: Vec<f32> = Vec::<f32>::try_from(cf).unwrap();
            for b in 0..bsz { drafts[b].push(next[b]); confs[b].push(cf[b]); }
            prev = next;
        }
        self.keep_draft_q(&Tensor::stack(&qs, 0), temps);
        (drafts, confs)
    }

    /// With rejection sampling for any sampled sequence: every rank's draft logits [block, B, v1 - v0] into the whole
    /// vocabulary (draft_q, for rs_tokens); else draft_q is cleared.
    fn keep_draft_q(&self, qloc: &Tensor, temps: &[f32]) {
        if !(((rs_on() || stats_on()) && temps.iter().any(|&t| t > 0.0)) || ranks_on()) { *self.draft_q.borrow_mut() = None; return; }
        let (blk, b) = (qloc.size()[0], qloc.size()[1]);
        let q = if self.sp.world == 1 { qloc.copy() } else {
            let full = Tensor::zeros([blk, b, self.c.vocab], (Kind::Float, self.dev));
            full.narrow(2, self.sp.v0, self.sp.v1 - self.sp.v0).copy_(qloc);
            crate::tp::allreduce(&full);
            full
        };
        *self.draft_q.borrow_mut() = Some(q);
    }

    /// The verify rows' tokens of one sequence under rejection sampling: lg [d + 1, vocab] its target logits (rows of
    /// the pending token and the d drafts), q [d, vocab] the drafts' logits (draft_q), p0 the pending position. Row j < d
    /// gives drafts[j] if accepted, else a sample of max(p - q, 0); row d the plain sample. The caller accepts drafts
    /// while they equal these (an accepted draft is returned as itself, a rejected row never returns its draft).
    pub fn rs_tokens(&self, lg: &Tensor, q: &Tensor, drafts: &[i64], temp: f32, seed: u64, p0: i64) -> Vec<i64> { rs_tokens(lg, q, drafts, temp, seed, p0) }
}
/// Model::rs_tokens (any device; ds41-kernel-test DS41_KT_ONLY=rs checks its output distribution)
pub fn rs_tokens(lg: &Tensor, q: &Tensor, drafts: &[i64], temp: f32, seed: u64, p0: i64) -> Vec<i64> {
        extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
        let d = drafts.len() as i64;
        let plain_row = |j: i64| super::serve::sample(&lg.narrow(0, j, 1), temp, seed, p0 + j + 1);
        if d == 0 { return vec![plain_row(0)]; }
        let t = temp as f64;
        let lp = (lg.narrow(0, 0, d).to_kind(Kind::Float) / t).log_softmax(-1, Kind::Float);
        let lq = (q.narrow(0, 0, d).to_kind(Kind::Float) / t).log_softmax(-1, Kind::Float);
        let di = super::kern::upload_i64(drafts, lg.device()).view([d, 1]);
        let lr = (lp.gather(1, &di, false) - lq.gather(1, &di, false)).view([d]);   // log p(d) / q(d)
        let r = (lp.exp() - lq.exp()).clamp_min(0.0);
        let noise = Tensor::zeros_like(&r);
        let temps = vec![1f32; d as usize];
        let keys: Vec<u64> = (0..d).map(|j| crate::sampling::key(seed ^ SALT_R, (p0 + j + 1) as u64)).collect();
        assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), noise.stride()[0], d as i32, r.size()[1] as i32, 0, temps.as_ptr(), keys.as_ptr()) }, 0);
        let (_, res) = (r.log() + noise).max_dim(-1, false);
        let host: Vec<f32> = Vec::<f32>::try_from(Tensor::stack(&[lr, res.to_kind(Kind::Float), r.amax(&[-1i64][..], false)], 0).to_device(Device::Cpu).view(-1)).unwrap();
        let mut ys = Vec::with_capacity(d as usize + 1);
        for j in 0..d as usize {
            let u = unif(crate::sampling::key(seed ^ SALT_U, p0 as u64 + j as u64 + 1));
            let (lrj, resj, rmax) = (host[j] as f64, host[d as usize + j] as i64, host[2 * d as usize + j]);
            // (u = 0 accepts; a rejection with max(p - q, 0) all zero -- rounding when p ~ q -- samples p instead)
            let y = if u.ln() < lrj { drafts[j] } else if rmax > 0.0 { resj } else { plain_row(j as i64) };
            ys.push(y);
            if y != drafts[j] { break; }
        }
        if ys.len() == d as usize && *ys.last().unwrap() == drafts[d as usize - 1] { ys.push(plain_row(d)); }
        ys
}
/// DS41_SPEC_RANKS=<file> (measurement, rank 0): per verified draft position j (1-based), one line
/// "ts temp j acc rank p_y": ts unix ms, acc 1 / 0 / -1 (accepted / the first rejected / after it), rank the place of the
/// target's token y_j among the draft's scores at that position under the same keys (draft logits as sampled + T * G;
/// T = 0: the draft logits; 1 = the draft's own token, capped at 64), p_y the target probability of y_j at temperature
/// max(T, 1). With it the drafts' logits are kept at every temperature and the full verify logits assembled (slower).
/// What a position with K draft candidates instead of one would accept: rank <= K.
static RANKS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static STATS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// Broadcast rank 0's DS41_SPEC_RANKS / DS41_RS_STATS enablement to every rank at serve startup so multi-rank
/// collectives (keep_draft_q, logits_full) never diverge when a measurement env var is only set on rank 0.
pub fn agree_flags(rank: usize, dev: Device) {
    let r0 = rank == 0 && std::env::var("DS41_SPEC_RANKS").is_ok();
    let s0 = rank == 0 && std::env::var("DS41_RS_STATS").is_ok();
    let t = Tensor::from_slice(&[f32::from(r0), f32::from(s0)]).to_device(dev);
    if crate::tp::is_tp() { crate::tp::allreduce(&t); }
    let _ = RANKS_ON.set(t.double_value(&[0]) > 0.5);
    let _ = STATS_ON.set(t.double_value(&[1]) > 0.5);
}
pub fn ranks_on() -> bool { *RANKS_ON.get_or_init(|| std::env::var("DS41_SPEC_RANKS").is_ok()) }
/// (DS41_SPEC_RANKS) lg [d + 1, vocab] the target logits of one sequence's rows, q [>= d, vocab] its drafts' logits,
/// ys the target tokens of positions 1..=d (ys[j - 1] from row j - 1), k accepted.
pub fn spec_ranks(lg: &Tensor, q: &Tensor, drafts: &[i64], ys: &[i64], temp: f32, dseed: u64, p0: i64, k: usize) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(f) = F.get_or_init(|| std::env::var("DS41_SPEC_RANKS").ok().map(|p| std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(p).expect("DS41_SPEC_RANKS")))) else { return };
    extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
    let d = drafts.len() as i64;
    if d == 0 { return; }
    let qd = q.narrow(0, 0, d).to_kind(Kind::Float).contiguous();
    let dtemp = if rs_on() { temp } else { temp * draft_tscale() };
    let noise = Tensor::zeros_like(&qd);
    if dtemp > 0.0 {
        let temps = vec![dtemp; d as usize];
        let keys: Vec<u64> = (0..d).map(|j| crate::sampling::key(dseed, (p0 + j + 1) as u64)).collect();
        assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), noise.stride()[0], d as i32, qd.size()[1] as i32, 0, temps.as_ptr(), keys.as_ptr()) }, 0);
    }
    let sc = &qd + &noise;
    let yt = super::kern::upload_i64(&ys[..d as usize], qd.device()).view([d, 1]);
    let sy = sc.gather(1, &yt, false);
    let rank = (sc.gt_tensor(&sy).sum_dim_intlist(&[1i64][..], false, Kind::Int64) + 1).clamp_max(64);
    let py = (lg.narrow(0, 0, d).to_kind(Kind::Float) / (temp.max(1.0) as f64)).softmax(-1, Kind::Float).gather(1, &yt, false).view([d]);
    let h: Vec<f64> = Vec::<f64>::try_from(Tensor::stack(&[rank.to_kind(Kind::Double), py.to_kind(Kind::Double)], 0).to_device(Device::Cpu).view(-1)).unwrap();
    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |x| x.as_millis());
    let mut f = f.lock().unwrap();
    use std::io::Write;
    for j in 0..d as usize {
        let acc = if j < k { 1 } else if j == k { 0 } else { -1 };
        let _ = writeln!(f, "{ts} {temp} {} {acc} {} {:.6}", j + 1, h[j] as i64, h[d as usize + j]);
    }
}
pub fn stats_on() -> bool { *STATS_ON.get_or_init(|| std::env::var("DS41_RS_STATS").is_ok()) }
/// DS41_RS_STATS=<file> (with or without DS41_SPEC_RS; T > 0 rounds): per draft row of a verify, one line
/// "rs j 1-TV coupling acc check": rs whether rejection sampling verified it; 1-TV = sum min(p, q) the expected acceptance
/// of rejection sampling, coupling = P(argmax(log p + G) = argmax(log q + G)) = sum_i 1 / sum_j max(p_j / p_i, q_j / q_i)
/// that of the key coupling (both on this row's target p = softmax(lg / T) and draft q = softmax(draft logits / T); the
/// coupling over the 512 tokens of the largest p + q); acc 1 / 0 the row's draft accepted / rejected, -1 not reached;
/// check 1 if the draft token is what the gathered q samples with the draft's own keys (q is the distribution the draft
/// sampled from), else 0. lg [d + 1, vocab], q [d, vocab], k the accepted count, dseed the draft keys' seed.
pub fn spec_stats(lg: &Tensor, q: &Tensor, drafts: &[i64], temp: f32, dseed: u64, p0: i64, k: usize) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(f) = F.get_or_init(|| std::env::var("DS41_RS_STATS").ok().map(|p| std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(p).expect("DS41_RS_STATS")))) else { return };
    let d = drafts.len() as i64;
    if d == 0 || temp <= 0.0 { return; }
    let t = temp as f64;
    let p = (lg.narrow(0, 0, d).to_kind(Kind::Float) / t).softmax(-1, Kind::Double);
    let qq = (q.narrow(0, 0, d).to_kind(Kind::Float) / t).softmax(-1, Kind::Double);
    let ovl = p.minimum(&qq).sum_dim_intlist(&[-1i64][..], false, Kind::Double);
    let (_, idx) = (&p + &qq).topk(512, -1, true, false);
    let (pk, qk) = (p.gather(1, &idx, false).clamp_min(1e-300), qq.gather(1, &idx, false).clamp_min(1e-300));
    // m[r, i, j] = max(p_j / p_i, q_j / q_i)
    let m = (pk.unsqueeze(1) / pk.unsqueeze(2)).maximum(&(qk.unsqueeze(1) / qk.unsqueeze(2)));
    let cpl = m.sum_dim_intlist(&[2i64][..], false, Kind::Double).reciprocal().sum_dim_intlist(&[1i64][..], false, Kind::Double);
    // DS41_RS_STATS_X=1: also the coupling with a tempered draft q^(1 / a) (renormalized over the 512 tokens) for a in
    // DS41_RS_ALPHAS (0.6,0.7,0.8,0.9,1.1), and the list coupling: P(the target's Gumbel argmax is among the draft's
    // top 2 / top 3 under the same noise), Monte Carlo over 256 shared Gumbel draws on the 512 tokens
    let mut cols = vec![ovl, cpl];
    if std::env::var("DS41_RS_STATS_X").as_deref() == Ok("1") {
        let alphas: Vec<f64> = std::env::var("DS41_RS_ALPHAS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![0.6, 0.7, 0.8, 0.9, 1.1]);
        let pkn = &pk / pk.sum_dim_intlist(&[-1i64][..], true, Kind::Double);
        for &a in &alphas {
            let qa = qk.log() / a;
            let qa = (&qa - qa.logsumexp(&[-1i64][..], true)).exp().clamp_min(1e-300);
            let m = (pkn.unsqueeze(1) / pkn.unsqueeze(2)).maximum(&(qa.unsqueeze(1) / qa.unsqueeze(2)));
            cols.push(m.sum_dim_intlist(&[2i64][..], false, Kind::Double).reciprocal().sum_dim_intlist(&[1i64][..], false, Kind::Double));
        }
        let g = -(-Tensor::rand([d, 256, 512], (Kind::Double, lg.device())).clamp_min(1e-300).log()).log();   // Gumbel
        let tp = (pk.log().unsqueeze(1) + &g).argmax(-1, false);                                             // [d, 256]
        let (_, tq) = (qk.log().unsqueeze(1) + &g).topk(3, -1, true, true);                                   // [d, 256, 3]
        let hit = |k: i64| tq.narrow(2, 0, k).eq_tensor(&tp.unsqueeze(2)).any_dim(2, false).to_kind(Kind::Double).mean_dim(&[1i64][..], false, Kind::Double);
        cols.push(hit(1)); cols.push(hit(2)); cols.push(hit(3));
    }
    let nc = cols.len();
    let h: Vec<f64> = Vec::<f64>::try_from(Tensor::stack(&cols, 1).to_device(Device::Cpu).view(-1)).unwrap();
    let mut f = f.lock().unwrap();
    use std::io::Write;
    let dtemp = if rs_on() { temp } else { temp * draft_tscale() };
    for j in 0..d as usize {
        let chk = super::serve::sample(&q.narrow(0, j as i64, 1), dtemp, dseed, p0 + j as i64 + 1) == drafts[j];
        let acc = if j < k { 1 } else if j == k { 0 } else { -1 };
        let extra: String = (2..nc).map(|c| format!(" {:.6}", h[nc * j + c])).collect();
        let _ = writeln!(f, "{} {j} {:.6} {:.6} {acc} {}{extra}", rs_on() as i32, h[nc * j], h[nc * j + 1], chk as i32);
    }
}
/// (the draft key seed under rejection sampling, for ds41-kernel-test)
pub fn rs_draft_seed(seed: u64, temp: f32, p0: i64) -> u64 { draft_seed(seed, temp, p0) }
impl Model {

    /// The drafts through the body graph and the Markov graph (MarkovGraph): same tokens and confidences as the eager
    /// loop of mtp_draft.
    fn mtp_draft_graph(&self, seqs: &[&mut Seq], e: &Tensor, pos: &Tensor, toks: &[i64], temps: &[f32], seeds: &[u64], ids: &[i64]) -> (Vec<Vec<i64>>, Vec<Vec<f32>>, Vec<Option<super::tree::DraftBranch>>) {
        use crate::tp::graph::{begin_pool, end, Owned};
        let (bsz, blk, dev) = (seqs.len(), self.c.dspark_block as usize, self.dev);
        assert!(bsz <= 64, "the Gumbel parameter rows hold 64 sequences");
        let mut tv = vec![0f32; 64];
        tv[..bsz].copy_from_slice(temps);
        let mut kv = vec![0i64; blk * 64];
        for j in 0..blk {
            for (b, s) in seqs.iter().enumerate() { kv[j * 64 + b] = crate::sampling::key(draft_seed(seeds[b], temps[b], s.pos), (s.pos + j as i64 + 1) as u64) as i64; }
        }
        let _ = self.mtp_body_graph(seqs, e, pos, false, ids);
        let mut graphs = self.mtp_graphs.borrow_mut();
        let g = graphs.get_mut(&bsz).expect("body graph");
        // The top-two graph reads both temperature and the per-position
        // keys on every replay. The sample policy is calibrated only for
        // the ordinary 0.7 draft scale. Never take the RS/diagnostic path.
        let sampling = bsz <= 4 && temps.iter().any(|&t| t > 0.) && draft_tscale() == 0.7
            && temps.iter().all(|t| *t == 0. || (0.2f32 * 0.7..=1.2f32 * 0.7).contains(t))
            && !super::tree::spec_tree_on();
        let mode = match bsz {
            1 if sampling => super::tree::sample::mode(),
            1 => super::tree::margin::mode(),
            2..=4 if sampling => super::tree::batch_value::sample_mode(),
            2..=4 => super::tree::batch_value::mode(),
            _ => 0,
        };
        let eligible = mode > 0 && blk == 5 && (sampling || temps.iter().all(|&t| t == 0.0))
            && !rs_on() && !stats_on() && !ranks_on();
        // Retain the original graph for fallback and the exact comparison.
        let use_margin = eligible && !super::tree::spec_tree_on()
            && super::kern::markov_fused_on()
            && std::env::var("DS41_MARKOV_FIN").map_or(true, |v| v != "0");
        let mut run = |summary: bool| {
            let slot = if summary { &mut g.mk_margin } else { &mut g.mk };
            if slot.is_none() {
                super::mem::release();
                let prev = Tensor::zeros([bsz as i64], (Kind::Int64, dev));
                let tbuf = Tensor::zeros([64], (Kind::Float, dev));
                let kbuf = Tensor::zeros([blk as i64 * 64], (Kind::Int64, dev));
                let rows: Vec<Tensor> = (0..blk as i64).map(|j| Tensor::from_slice(&(0..bsz as i64).map(|b| b * blk as i64 + j).collect::<Vec<_>>()).to_device(dev)).collect();
                let qloc = (rs_on() || stats_on() || ranks_on()).then(|| Tensor::zeros([blk as i64, bsz as i64, self.sp.v1 - self.sp.v0], (Kind::Float, dev)));
                crate::rtorch::Cuda::synchronize(0);
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let out = if summary {
                    self.markov_margin(&g.xf, &g.logits, &prev, &tbuf, &kbuf, blk as i64)
                } else { None }.unwrap_or_else(|| self.markov_steps(&g.xf, &g.logits, &prev, &tbuf, &kbuf, &rows, qloc.as_ref(), true));
                end().expect("capture end");
                let mut keep = rows;
                keep.push(g.xf.shallow_clone());
                keep.push(g.logits.shallow_clone());
                *slot = Some(MarkovGraph { prev, temps: tbuf, keys: kbuf, out, qloc, g: Owned::take(), _keep: keep });
                super::mem::occupy();
            }
            let mk = slot.as_mut().unwrap();
            super::kern::upload_into(&mk.prev, toks);
            super::kern::upload_into(&mk.temps, &tv);
            super::kern::upload_into(&mk.keys, &kv);
            mk.g.replay();
            match &mk.qloc { Some(ql) => self.keep_draft_q(ql, temps), None => *self.draft_q.borrow_mut() = None }
            let stride = mk.out.size()[2] as usize;
            let host: Vec<f32> = Vec::<f32>::try_from(mk.out.to_device(Device::Cpu).view(-1)).unwrap();
            (stride, host)
        };
        let old = (mode == 2 && use_margin).then(|| run(false));
        let (stride, host) = run(use_margin);
        if let Some((old_stride, old)) = old {
            assert_eq!((old_stride, stride), (2, 4));
            assert_eq!(old.len(), 2 * blk * bsz);
            assert_eq!(host.len(), 4 * blk * bsz);
            for j in 0..blk * bsz {
                assert_eq!(old[2 * j].to_bits(), host[4 * j].to_bits(), "Markov id {j}");
                assert_eq!(old[2 * j + 1].to_bits(), host[4 * j + 1].to_bits(), "Markov confidence {j}");
            }
            eprintln!("[ds41-margin] {blk} draft pairs exact b={bsz}");
        }
        let mut drafts = vec![Vec::with_capacity(blk); bsz];
        let mut confs = vec![Vec::with_capacity(blk); bsz];
        if stride == 4 || stride == 6 || stride == 8 {
            let mut branches: Vec<Option<super::tree::DraftBranch>> = (0..bsz).map(|_| Some(super::tree::DraftBranch {
                raw_margin: eligible,
                alt_toks: Vec::with_capacity(blk),
                alt_margins: Vec::with_capacity(blk),
                alt0_chain: Vec::with_capacity(blk.saturating_sub(1)),
                alt0_confs: Vec::with_capacity(blk.saturating_sub(1)),
                alt1_chain: Vec::with_capacity(blk.saturating_sub(2)),
                alt1_confs: Vec::with_capacity(blk.saturating_sub(2)),
                lookup_branch: None,
            })).collect();
            for j in 0..blk {
                for b in 0..bsz {
                    let base = (j * bsz + b) * stride;
                    drafts[b].push(host[base] as i64);
                    confs[b].push(host[base + 1]);
                    let br = branches[b].as_mut().unwrap();
                    br.alt_toks.push(host[base + 2] as i64);
                    br.alt_margins.push(host[base + 3]);
                    if stride >= 6 && j > 0 {
                        br.alt0_chain.push(host[base + 4] as i64);
                        br.alt0_confs.push(host[base + 5]);
                    }
                    if stride == 8 && j > 1 {
                        br.alt1_chain.push(host[base + 6] as i64);
                        br.alt1_confs.push(host[base + 7]);
                    }
                }
            }
            (drafts, confs, branches)
        } else {
            for j in 0..blk {
                for b in 0..bsz {
                    drafts[b].push(host[(j * bsz + b) * 2] as i64);
                    confs[b].push(host[(j * bsz + b) * 2 + 1]);
                }
            }
            (drafts, confs, vec![None; bsz])
        }
    }

    // The second score is already available in the top-two kernel.
    // Only the winning token advances. No alternate embeddings, extra
    // model projections, or branch continuations are evaluated.
    #[allow(clippy::too_many_arguments)]
    fn markov_margin(
        &self,
        xf: &Tensor,
        logits: &Tensor,
        prev: &Tensor,
        temps: &Tensor,
        keys: &Tensor,
        blk: i64,
    ) -> Option<Tensor> {
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let b = prev.size()[0];
        let (world, rank) = (self.sp.world as i64, self.sp.rank as i64);
        if !(1..=4).contains(&b) || blk != 5 || xf.size()[0] != b * blk || !super::kern::markov_fused_on() {
            return None;
        }
        let conf_x = mt.conf.narrow(0, 0, c.dim);
        let conf_m = mt.conf.narrow(0, c.dim, c.dspark_markov_rank);
        let cf_x = xf.to_kind(Kind::Float).matmul(&conf_x).contiguous();
        let out = Tensor::empty([blk, b, 4], (Kind::Float, self.dev));
        let mut token = prev.shallow_clone();
        for j in 0..blk {
            let emb = mt.markov_embed.index_select(0, &token);
            let packet = Tensor::empty([world, b, 4], (Kind::Float, self.dev));
            let kj = keys.narrow(0, j * 64, 64);
            let ran = match &mt.markov_fp4 {
                Some((wq, ws)) => super::kern::markov_fp4_top2(
                    &emb, wq, ws, logits, blk, j, b, self.sp.v0, temps, &kj, &packet, world, rank,
                ),
                None => super::kern::c12_markov_top2(
                    &emb,
                    &mt.markov_head,
                    logits,
                    blk,
                    j,
                    b,
                    self.sp.v0,
                    temps,
                    &kj,
                    &packet,
                    world,
                    rank,
                ),
            };
            if !ran {
                return None;
            }
            if world > 1 {
                crate::tp::allreduce(&packet);
            }
            let next = Tensor::empty([b], (Kind::Int64, self.dev));
            super::kern::markov_margin_fin(&packet, world, b, &emb, &conf_m, &cf_x, blk, j, &next, &out.get(j));
            token = next;
        }
        Some(out)
    }

    /// The Markov / sampling / confidence steps of a draft on the device (captured by mtp_draft_graph): prev [B] the
    /// pending tokens, temps [64] and keys [block * 64] the Gumbel rows per draft, rows[j] the block rows of draft j.
    /// -> [block, B, 2] FP32 (token id, confidence) or [block, B, 6] FP32 with top-2 + alt0 continuation (DS41_SPEC_TREE);
    /// ids below 2^24 are exact. qloc [block, B, v1 - v0]: also keeps every draft's logits (DS41_SPEC_RS).
    fn markov_steps(&self, xf: &Tensor, logits: &Tensor, prev: &Tensor, temps: &Tensor, keys: &Tensor, rows: &[Tensor], qloc: Option<&Tensor>, allow_tree: bool) -> Tensor {
        extern "C" { fn rs_gumbel_argmax_packet(values: *const f32, rows: i32, width: i32, start: i64, temps: *const f32, keys: *const u64,
                                                part_v: *mut f32, part_i: *mut i32, packet: *mut f32, world: i32, rank: i32) -> i32; }
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let b = prev.size()[0];
        let (world, rank) = (self.sp.world as i64, self.sp.rank as i64);
        let conf_x = mt.conf.narrow(0, 0, c.dim);
        let conf_m = mt.conf.narrow(0, c.dim, c.dspark_markov_rank);
        // DS41_SPEC_TREE (b <= tree_max_batch): capture top-2 at every step plus alt0 and alt1 continuation chains in the same C12 weight pass.
        if allow_tree && super::tree::spec_tree_on() && qloc.is_none() && super::kern::markov_fused_on() && b <= super::tree::tree_max_batch() as i64 {
            let alt1_on = super::tree::alt1_chain_on() && 3 * b <= 8;
            let mut prev_m = prev.shallow_clone();
            let mut prev_a = prev.shallow_clone();
            let mut prev_a1 = prev.shallow_clone();
            let mut outs = Vec::with_capacity(rows.len());
            let mut ok = true;
            for (j, r) in rows.iter().enumerate() {
                let kj = keys.narrow(0, j as i64 * 64, 64);
                let xf_j = xf.index_select(0, r).to_kind(Kind::Float).matmul(&conf_x);
                let neg1 = Tensor::full([b], -1.0, (Kind::Float, self.dev));
                let zero = Tensor::zeros([b], (Kind::Float, self.dev));
                if j == 0 {
                    let emb = mt.markov_embed.index_select(0, &prev_m);
                    let packet2 = Tensor::empty([world, b, 4], (Kind::Float, self.dev));
                    let ran = match &mt.markov_fp4 {
                        Some((wq, ws)) => super::kern::markov_fp4_top2(&emb, wq, ws, logits, rows.len() as i64, 0, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                        None => super::kern::c12_markov_top2(&emb, &mt.markov_head, logits, rows.len() as i64, 0, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                    };
                    if !ran {
                        ok = false;
                        break;
                    }
                    if world > 1 { crate::tp::allreduce(&packet2); }
                    let (tok1, tok2, margin) = super::kern::choose_top2(&packet2);
                    let cf = &xf_j + emb.to_kind(Kind::Float).matmul(&conf_m);
                    let mut cols = vec![tok1.to_kind(Kind::Float), cf, tok2.to_kind(Kind::Float), margin, neg1.shallow_clone(), zero.shallow_clone()];
                    if alt1_on { cols.push(neg1); cols.push(zero); }
                    outs.push(Tensor::stack(&cols, 1));
                    prev_m = tok1;
                    prev_a = tok2.clamp_min(0);
                } else if j == 1 || !alt1_on {
                    let prev2 = Tensor::cat(&[prev_m.shallow_clone(), prev_a.shallow_clone()], 0);
                    let emb2 = mt.markov_embed.index_select(0, &prev2);
                    let packet2 = Tensor::empty([world, 2 * b, 4], (Kind::Float, self.dev));
                    let ran = match &mt.markov_fp4 {
                        Some((wq, ws)) => super::kern::markov_fp4_top2(&emb2, wq, ws, logits, rows.len() as i64, j as i64, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                        None => super::kern::c12_markov_top2(&emb2, &mt.markov_head, logits, rows.len() as i64, j as i64, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                    };
                    assert!(ran, "markov_top2");
                    if world > 1 { crate::tp::allreduce(&packet2); }
                    let (t1, t2, mg) = super::kern::choose_top2(&packet2);
                    let (tok1, tok2, margin) = (t1.narrow(0, 0, b), t2.narrow(0, 0, b), mg.narrow(0, 0, b));
                    let alt_next = t1.narrow(0, b, b);
                    let cf_m = &xf_j + emb2.narrow(0, 0, b).to_kind(Kind::Float).matmul(&conf_m);
                    let cf_a = &xf_j + emb2.narrow(0, b, b).to_kind(Kind::Float).matmul(&conf_m);
                    let mut cols = vec![tok1.to_kind(Kind::Float), cf_m, tok2.to_kind(Kind::Float), margin, alt_next.to_kind(Kind::Float), cf_a];
                    if alt1_on { cols.push(neg1); cols.push(zero); }
                    outs.push(Tensor::stack(&cols, 1));
                    prev_m = tok1;
                    prev_a = alt_next.clamp_min(0);
                    if j == 1 { prev_a1 = tok2.clamp_min(0); }
                } else {
                    let prev3 = Tensor::cat(&[prev_m.shallow_clone(), prev_a.shallow_clone(), prev_a1.shallow_clone()], 0);
                    let emb3 = mt.markov_embed.index_select(0, &prev3);
                    let packet2 = Tensor::empty([world, 3 * b, 4], (Kind::Float, self.dev));
                    let ran = match &mt.markov_fp4 {
                        Some((wq, ws)) => super::kern::markov_fp4_top2(&emb3, wq, ws, logits, rows.len() as i64, j as i64, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                        None => super::kern::c12_markov_top2(&emb3, &mt.markov_head, logits, rows.len() as i64, j as i64, b, self.sp.v0, temps, &kj, &packet2, world, rank),
                    };
                    assert!(ran, "markov_top2 (3b)");
                    if world > 1 { crate::tp::allreduce(&packet2); }
                    let (t1, t2, mg) = super::kern::choose_top2(&packet2);
                    let (tok1, tok2, margin) = (t1.narrow(0, 0, b), t2.narrow(0, 0, b), mg.narrow(0, 0, b));
                    let alt0_next = t1.narrow(0, b, b);
                    let alt1_next = t1.narrow(0, 2 * b, b);
                    let cf_m = &xf_j + emb3.narrow(0, 0, b).to_kind(Kind::Float).matmul(&conf_m);
                    let cf_a0 = &xf_j + emb3.narrow(0, b, b).to_kind(Kind::Float).matmul(&conf_m);
                    let cf_a1 = &xf_j + emb3.narrow(0, 2 * b, b).to_kind(Kind::Float).matmul(&conf_m);
                    outs.push(Tensor::stack(&[
                        tok1.to_kind(Kind::Float), cf_m, tok2.to_kind(Kind::Float), margin,
                        alt0_next.to_kind(Kind::Float), cf_a0, alt1_next.to_kind(Kind::Float), cf_a1,
                    ], 1));
                    prev_m = tok1;
                    prev_a = alt0_next.clamp_min(0);
                    prev_a1 = alt1_next.clamp_min(0);
                }
            }
            if ok {
                return Tensor::stack(&outs, 0);
            }
        }
        let mut prev = prev.shallow_clone();
        static MK_FIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mk_fin_on = *MK_FIN.get_or_init(|| std::env::var("DS41_MARKOV_FIN").map_or(true, |v| v != "0"));
        if mk_fin_on && qloc.is_none() && xf.size()[0] == b * rows.len() as i64 {
            let cf_x = xf.to_kind(Kind::Float).matmul(&conf_x).contiguous();
            let out_all = Tensor::empty([rows.len() as i64, b, 2], (Kind::Float, self.dev));
            for (j, r) in rows.iter().enumerate() {
                let emb = mt.markov_embed.index_select(0, &prev);
                let packet = Tensor::empty([world, b, 2], (Kind::Float, self.dev));
                let kj = keys.narrow(0, j as i64 * 64, 64);
                let fused_ok = match &mt.markov_fp4 {
                    Some((wq, ws)) => super::kern::markov_fp4_argmax(&emb, wq, ws, logits, rows.len() as i64, j as i64, self.sp.v0, temps, &kj, &packet, world, rank),
                    None => super::kern::c12_markov_argmax(&emb, &mt.markov_head, logits, rows.len() as i64, j as i64, self.sp.v0, temps, &kj, &packet, world, rank),
                };
                if !fused_ok {
                    let bias = if let Some((wq, ws)) = &mt.markov_fp4 { super::kern::markov_fp4_gemv(&emb, wq, ws) } else { super::kern::bf16_gemv(&emb, &mt.markov_head) };
                    let lg = (logits.index_select(0, r) + bias).to_kind(Kind::Float).contiguous();
                    let width = lg.size()[1];
                    let part_v = Tensor::empty([b * 32], (Kind::Float, self.dev));
                    let part_i = Tensor::empty([b * 32], (Kind::Int, self.dev));
                    assert_eq!(unsafe { rs_gumbel_argmax_packet(lg.data_ptr().cast(), b as i32, width as i32, self.sp.v0, temps.data_ptr().cast(), kj.data_ptr().cast(),
                                                                part_v.data_ptr().cast(), part_i.data_ptr().cast(), packet.data_ptr().cast(), world as i32, rank as i32) }, 0, "draft gumbel top-1");
                }
                if world > 1 { crate::tp::allreduce(&packet); }
                let next = Tensor::empty([b], (Kind::Int64, self.dev));
                super::kern::markov_step_fin(&packet, world, b, &emb, &conf_m, &cf_x, rows.len() as i64, j as i64, &next, &out_all.get(j as i64));
                prev = next;
            }
            return out_all;
        }
        let mut outs = Vec::with_capacity(rows.len());
        for (j, r) in rows.iter().enumerate() {
            let emb = mt.markov_embed.index_select(0, &prev);                                         // [B, rank]
            let packet = Tensor::empty([world, b, 2], (Kind::Float, self.dev));
            let kj = keys.narrow(0, j as i64 * 64, 64);
            let fused_ok = qloc.is_none() && match &mt.markov_fp4 {
                Some((wq, ws)) => super::kern::markov_fp4_argmax(&emb, wq, ws, logits, rows.len() as i64, j as i64, self.sp.v0, temps, &kj, &packet, world, rank),
                None => super::kern::c12_markov_argmax(&emb, &mt.markov_head, logits, rows.len() as i64, j as i64, self.sp.v0, temps, &kj, &packet, world, rank),
            };
            if !fused_ok {
                let bias = if let Some((wq, ws)) = &mt.markov_fp4 { super::kern::markov_fp4_gemv(&emb, wq, ws) } else { super::kern::bf16_gemv(&emb, &mt.markov_head) };                             // [B, v1 - v0]
                let lg = (logits.index_select(0, r) + bias).to_kind(Kind::Float).contiguous();
                let width = lg.size()[1];
                if let Some(ql) = qloc { let _ = ql.get(j as i64).copy_(&lg); }
                let part_v = Tensor::empty([b * 32], (Kind::Float, self.dev));
                let part_i = Tensor::empty([b * 32], (Kind::Int, self.dev));
                assert_eq!(unsafe { rs_gumbel_argmax_packet(lg.data_ptr().cast(), b as i32, width as i32, self.sp.v0, temps.data_ptr().cast(), kj.data_ptr().cast(),
                                                            part_v.data_ptr().cast(), part_i.data_ptr().cast(), packet.data_ptr().cast(), world as i32, rank as i32) }, 0, "draft gumbel top-1");
            }
            let next = if world > 1 {
                crate::tp::allreduce(&packet);
                crate::sampling::choose_rank_packet(&packet)
            } else {
                packet.select(2, 1).get(0).to_kind(Kind::Int64)
            };
            let cf = xf.index_select(0, r).to_kind(Kind::Float).matmul(&conf_x) + emb.to_kind(Kind::Float).matmul(&conf_m);
            outs.push(Tensor::stack(&[next.to_kind(Kind::Float), cf], 1));
            prev = next;
        }
        Tensor::stack(&outs, 0)
    }

    /// What a verify of `n` rows from the current position changes (window ring slots), to roll back later.
    pub(super) fn pending_window(&self, seq: &Seq, n: i64, epoch: u64) -> Rollback {
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ring = if *CHECK.get_or_init(|| std::env::var("DS41_WINDOW_CHECK").as_deref() == Ok("1")) {
            seq.win.iter().map(Tensor::copy).collect()
        } else { Vec::new() };
        Rollback { pos0: seq.pos, n, ring, saved: None, epoch: Some(epoch) }
    }

    pub fn spec_checkpoint(&self, seq: &Seq, n: i64) -> Rollback {
        let uniform = !seq.win.is_empty() && seq.win.len() <= 64
            && seq.win.iter().all(|r| r.is_contiguous() && r.size() == seq.win[0].size() && r.kind() == seq.win[0].kind());
        if ring_fused_on() && n <= self.c.window && uniform {
            return Rollback { pos0: seq.pos, n, epoch: None, ring: Vec::new(), saved: Some(super::kern::ring_save(&seq.win, seq.pos, n)) };
        }
        let slots = Tensor::arange_start(seq.pos, seq.pos + n, (Kind::Int64, self.dev)).remainder(self.c.window);
        Rollback { pos0: seq.pos, n, epoch: None, ring: seq.win.iter().map(|r| r.index_select(0, &slots)).collect(), saved: None }
    }

    /// The window attention of stage i for every sequence's block rows: o [R, heads, head_dim].
    fn mtp_mid(&self, i: usize, layer: &Layer, q: &Tensor, kv: &Tensor, seqs: &[&mut Seq]) -> Tensor {
        let c = &self.c;
        let (blk, w, dev) = (c.dspark_block, c.window, self.dev);
        let outs: Vec<Tensor> = seqs.iter().enumerate().map(|(b, s)| {
            let (q_b, kv_b) = (q.narrow(0, b as i64 * blk, blk), kv.narrow(0, b as i64 * blk, blk));
            let nwin = s.pos.min(w);
            let row = Tensor::cat(&[Tensor::arange(nwin, (Kind::Int64, dev)), Tensor::arange(blk, (Kind::Int64, dev)) + w], 0);
            let idx = row.unsqueeze(0).expand([blk, nwin + blk], false).contiguous();
            let scale = (c.head_dim as f64).powf(-0.5);
            attn_fused().then(|| super::kern::sparse_attn_pools(&q_b, [Some(&s.mtp_win[i]), Some(&kv_b), None], None, &idx, &layer.attn.sink, scale)).flatten()
                .unwrap_or_else(|| ops::sparse_attn(&q_b, &Tensor::cat(&[s.mtp_win[i].shallow_clone(), kv_b.shallow_clone()], 0), &idx, &layer.attn.sink, scale, 256))
        }).collect();
        Tensor::cat(&outs, 0)
    }

    /// Eager draft body from the embedded rows e [R, dim]: (hc_pre output [R, dim], this rank's head logits [R, v]).
    /// `cap`: capture mode (the graph segments are recorded around the calls; see mtp_body_graph).
    fn mtp_body(&self, seqs: &[&mut Seq], e: &Tensor, pos: &Tensor, _cap: Option<()>) -> (Tensor, Tensor) {
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let r = e.size()[0];
        let mut h = e.unsqueeze(1).repeat([1, c.hc, 1]);
        let mut pre_mix = Tensor::zeros([r, c.hc], (Kind::Float, self.dev));
        let _ = pre_mix.narrow(1, 0, 1).fill_(1.0);
        for (i, layer) in mt.layers.iter().enumerate() {
            let residual = h.shallow_clone();
            let (a_pre, a_post, a_comb) = self.hc_mixes(&h, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
            let x = rmsn(&Self::hc_pre(&h, &pre_mix), &layer.attn_norm, c.norm_eps);
            let (_qr, q, kv) = self.attn_in(layer, &x, pos);
            let o = self.mtp_mid(i, layer, &q, &kv, seqs);
            let y = self.attn_out(layer, &o, pos);
            h = Self::hc_post(&y, &residual, &a_post, &a_comb);
            let residual = h.shallow_clone();
            let (f_pre, f_post, f_comb) = self.hc_mixes(&h, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
            let x2 = rmsn(&Self::hc_pre(&h, &a_pre), &layer.ffn_norm, c.norm_eps);
            let m = self.moe(&layer.moe, &x2);
            h = Self::hc_post(&m, &residual, &f_post, &f_comb);
            pre_mix = f_pre;
        }
        let xf = Self::hc_pre(&h, &pre_mix);
        let logits = self.draft_head(&rmsn(&xf, &mt.norm, c.norm_eps));
        (xf, logits)
    }

    /// The draft body through the per-B graphs (captured on first use).
    /// `copy_out` false: the graph's own output tensors (valid until its next replay).
    fn mtp_body_graph(&self, seqs: &[&mut Seq], e: &Tensor, pos_now: &Tensor, copy_out: bool, ids: &[i64]) -> (Tensor, Tensor) {
        use crate::tp::graph::{begin_pool, end, Owned};
        let _wide = super::kern::WideScope::new();
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let bsz = seqs.len();
        let r = pos_now.size()[0];
        let mut graphs = self.mtp_graphs.borrow_mut();
        if let Some(g) = graphs.get_mut(&bsz) {
            if let Some(sg) = &g.single {
                let cur = sg.calls.get() % 2;
                sg.fence[cur].sync();
                let buf = sg.host[cur].bytes();
                for i in 0..mt.layers.len() {
                    let wins: Vec<&Tensor> = seqs.iter().map(|s| &s.mtp_win[i]).collect();
                    let nwins: Vec<i32> = seqs.iter().map(|s| s.pos.min(c.window) as i32).collect();
                    super::kern::mtp_mid_desc_fill(&wins, &nwins, &mut buf[i * sg.slot..(i + 1) * sg.slot]);
                }
                super::kern::h2d(sg.desc_dev.data_ptr(), buf);
                sg.fence[cur].record();
                let _ = g.pos.copy_(pos_now);
                refresh_draft(&mut g.h0, e, bsz);
                check_draft_input(self, &g.h0, ids, bsz);
                sg.g.replay();
                sg.calls.set(sg.calls.get() + 1);
                return if copy_out { (g.xf.copy(), g.logits.copy()) } else { (g.xf.shallow_clone(), g.logits.shallow_clone()) };
            }
            let _ = g.pos.copy_(pos_now);
            refresh_draft(&mut g.h0, e, bsz);
            check_draft_input(self, &g.h0, ids, bsz);
            for (i, layer) in mt.layers.iter().enumerate() {
                g.s1[i].replay();
                let [q, kv] = &g.mid[i];
                let o = self.mtp_mid(i, layer, q, kv, seqs);
                let _ = g.obuf[i].copy_(&o);
                g.s3[i].replay();
            }
            g.fin.as_ref().unwrap().replay();
            return if copy_out { (g.xf.copy(), g.logits.copy()) } else { (g.xf.shallow_clone(), g.logits.shallow_clone()) };
        }
        super::mem::release();
        let pos = pos_now.copy();
        let h0 = e.unsqueeze(1).repeat([1, c.hc, 1]).contiguous();
        let pre0 = Tensor::zeros([r, c.hc], (Kind::Float, self.dev));
        let _ = pre0.narrow(1, 0, 1).fill_(1.0);
        let mut keep = vec![pre0.shallow_clone()];
        let single_ok = mtp_single_graph_on() && attn_fused() && bsz <= 16
            && (c.window + c.dspark_block + 63) / 64 <= 10
            && !mt.layers.is_empty() && mt.layers[0].attn.sink.size()[0] <= 32;
        if single_ok {
            let slot = super::kern::mtp_mid_desc_bytes();
            let n_mtp = mt.layers.len();
            let desc_dev = Tensor::empty([(n_mtp * slot) as i64], (Kind::Uint8, self.dev));
            let host = [super::kern::HostBuf::new(n_mtp * slot), super::kern::HostBuf::new(n_mtp * slot)];
            let fence = [super::kern::Event::new(), super::kern::Event::new()];
            {
                let buf = host[0].bytes();
                for i in 0..n_mtp {
                    let wins: Vec<&Tensor> = seqs.iter().map(|s| &s.mtp_win[i]).collect();
                    let nwins: Vec<i32> = seqs.iter().map(|s| s.pos.min(c.window) as i32).collect();
                    super::kern::mtp_mid_desc_fill(&wins, &nwins, &mut buf[i * slot..(i + 1) * slot]);
                }
                super::kern::h2d(desc_dev.data_ptr(), buf);
                fence[0].record();
            }
            crate::rtorch::Cuda::synchronize(0);
            let scale = (c.head_dim as f64).powf(-0.5);
            let wsb = super::kern::mtp_window_attn_ws_bytes(bsz as i64, c.dspark_block, mt.layers[0].attn.sink.size()[0], c.window);
            let ws = (wsb > 0).then(|| Tensor::empty([wsb], (Kind::Uint8, self.dev)));
            if let Some(w) = &ws { keep.push(w.shallow_clone()); }
            let (mut h, mut pre_mix) = (h0.shallow_clone(), pre0.shallow_clone());
            let mut next_x_pre: Option<Tensor> = None;
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            for (i, layer) in mt.layers.iter().enumerate() {
                let (a_pre, a_post, a_comb) = self.hc_mixes_jobs(&h, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
                let x_pre = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
                let (x, x_q8) = super::model::site_z_q8_opt(&layer.attn_norm, &x_pre, c.norm_eps);
                let (_qr, q, kv) = self.attn_in_with_q8(layer, &x, x_q8.as_ref(), &pos);
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after MTP attn_in");
                let desc_i = unsafe { (desc_dev.data_ptr() as *const u8).add(i * slot) }.cast();
                static MTP_RAQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_mtp_raq = *MTP_RAQ.get_or_init(|| std::env::var("DS41_MTP_RAQ_Q8").map_or(true, |v| v != "0"));
                let y = if use_mtp_raq && self.woa_direct_q8_ok(r) {
                    let h_heads = q.size()[1];
                    let oq = Tensor::empty([r, h_heads * c.head_dim], (Kind::Uint8, self.dev));
                    let os = Tensor::empty([r, h_heads * c.head_dim / 32], (Kind::Uint8, self.dev));
                    if super::kern::mtp_window_attn_raq_q8_dev(&q, &kv, desc_i, &pos, &layer.attn.sink, layer.attn.rope.freqs(), &oq, &os, bsz as i64, c.dspark_block, c.window, scale, ws.as_ref()) {
                        self.attn_out_from_q8(layer, &oq, &os)
                    } else {
                        let o = Tensor::empty_like(&q);
                        assert!(super::kern::mtp_window_attn_dev(&q, &kv, desc_i, &layer.attn.sink, &o, bsz as i64, c.dspark_block, c.window, scale, ws.as_ref()), "mtp_window_attn_dev");
                        self.attn_out(layer, &o, &pos)
                    }
                } else {
                    let o = Tensor::empty_like(&q);
                    assert!(super::kern::mtp_window_attn_dev(&q, &kv, desc_i, &layer.attn.sink, &o, bsz as i64, c.dspark_block, c.window, scale, ws.as_ref()), "mtp_window_attn_dev");
                    self.attn_out(layer, &o, &pos)
                };
                let (h2, h2_pre) = Self::hc_post_pre(&y, &h, &a_post, &a_comb, &a_pre);
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (x2, x2_q8) = super::model::site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let m = self.moe_with_q8(&layer.moe, &x2, x2_q8.as_ref());
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after MTP moe");
                let (h3, h3_pre) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                h = h3;
                next_x_pre = Some(h3_pre);
                pre_mix = f_pre;
            }
            let xf = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
            let logits = self.draft_head(&rmsn(&xf, &mt.norm, c.norm_eps));
            end().expect("capture end");
            let sg = Owned::take();
            sg.replay();
            let out = if copy_out { (xf.copy(), logits.copy()) } else { (xf.shallow_clone(), logits.shallow_clone()) };
            graphs.insert(bsz, MtpGraph {
                pos, h0, s1: Vec::new(), s3: Vec::new(), fin: None,
                single: Some(MtpSingleGraph { g: sg, desc_dev, slot, host, fence, calls: std::cell::Cell::new(1) }),
                mid: Vec::new(), obuf: Vec::new(), xf, logits, _keep: keep, mk: None, mk_margin: None,
            });
            super::mem::occupy();
            return out;
        }
        let (mut s1, mut s3, mut mid, mut obuf) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut h, mut pre_mix) = (h0.shallow_clone(), pre0.shallow_clone());
        for (i, layer) in mt.layers.iter().enumerate() {
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            let (a_pre, a_post, a_comb) = self.hc_mixes(&h, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
            let x = rmsn(&Self::hc_pre(&h, &pre_mix), &layer.attn_norm, c.norm_eps);
            let (qr, q, kv) = self.attn_in(layer, &x, &pos);
            end().expect("capture end");
            let g1 = Owned::take();
            g1.replay();
            s1.push(g1);
            let o = self.mtp_mid(i, layer, &q, &kv, seqs);
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            let y = self.attn_out(layer, &o, &pos);
            let h2 = Self::hc_post(&y, &h, &a_post, &a_comb);
            let (f_pre, f_post, f_comb) = self.hc_mixes(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
            let x2 = rmsn(&Self::hc_pre(&h2, &a_pre), &layer.ffn_norm, c.norm_eps);
            let m = self.moe(&layer.moe, &x2);
            let h3 = Self::hc_post(&m, &h2, &f_post, &f_comb);
            end().expect("capture end");
            let g3 = Owned::take();
            g3.replay();
            s3.push(g3);
            keep.extend([h.shallow_clone(), a_pre, a_post, a_comb, x, qr, y, h2, f_post, f_comb, x2, m]);
            mid.push([q, kv]);
            obuf.push(o);
            h = h3;
            pre_mix = f_pre;
            keep.extend([h.shallow_clone(), pre_mix.shallow_clone()]);
        }
        begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
        let xf = Self::hc_pre(&h, &pre_mix);
        let logits = self.draft_head(&rmsn(&xf, &mt.norm, c.norm_eps));
        end().expect("capture end");
        let fin = Owned::take();
        fin.replay();
        let out = if copy_out { (xf.copy(), logits.copy()) } else { (xf.shallow_clone(), logits.shallow_clone()) };
        graphs.insert(bsz, MtpGraph { pos, h0, s1, s3, fin: Some(fin), single: None, mid, obuf, xf, logits, _keep: keep, mk: None, mk_margin: None });
        super::mem::occupy();
        out
    }

    /// Adaptive 2-block DSpark chaining (L2, DS41_DSPARK_CHAIN2): runs a 2nd DSpark block on
    /// `[tok, d1..d5, NOISE x (blk - 1)]` (2 * blk rows per sequence) through the 3 MTP layers with causal/block-causal
    /// prefix attention and `draft_head` + top-1 Markov steps on only `steps = max_extra.clamp(1, blk)` rows
    /// (`blk .. blk + steps`), producing `d6..d{5+steps}` and their confidence logits. Pure draft-side L2 optimization:
    /// main-model verification remains 100% bit-exact.
    pub fn mtp_draft_chain2(
        &self, seqs: &[&mut Seq], toks: &[i64], d1: &[Vec<i64>], temps: &[f32], seeds: &[u64], max_extra: usize,
    ) -> (Vec<Vec<i64>>, Vec<Vec<f32>>) {
        use crate::tp::graph::{begin_pool, end, Owned};
        let _g = crate::rtorch::no_grad_guard();
        let _wide = super::kern::WideScope::new();
        let mt = self.mtp.as_ref().unwrap();
        let c = &self.c;
        let dev = self.dev;
        let (bsz, blk) = (seqs.len(), c.dspark_block as usize);
        let blk2 = 2 * blk;
        if bsz == 0 || bsz > 4 || blk == 0 || !graph_on() || !draft_graph_on() || !mtp_single_graph_on() || !attn_fused()
            || (c.window + blk2 as i64 + 63) / 64 > 10 || mt.layers.is_empty() || mt.layers[0].attn.sink.size()[0] > 32
        {
            return (vec![Vec::new(); bsz], vec![Vec::new(); bsz]);
        }
        let steps = max_extra.clamp(1, blk);
        let gkey = (bsz, steps);
        let reuse = draft_static() && self.mtp_chain2_graphs.borrow().contains_key(&gkey);
        let scaled: Vec<f32> = temps.iter().map(|&t| t * draft_tscale()).collect();
        let temps = &scaled[..];
        let mut ids = Vec::with_capacity(bsz * blk2);
        let mut posv = Vec::with_capacity(bsz * blk2);
        let mut prev_d5 = Vec::with_capacity(bsz);
        for b in 0..bsz {
            assert!(d1[b].len() >= blk, "chain2 requires full block-1 drafts");
            ids.push(toks[b]);
            ids.extend_from_slice(&d1[b][..blk]);
            if !reuse { ids.extend(std::iter::repeat(c.dspark_noise).take(blk - 1)); }
            posv.extend(seqs[b].pos..seqs[b].pos + blk2 as i64);
            prev_d5.push(d1[b][blk - 1]);
        }
        let pos_now = super::kern::upload_i64(&posv, dev);
        let e = self.embed(&super::kern::upload_i64(&ids, dev));
        let r = (bsz * blk2) as i64;

        let prefix: i32 = match std::env::var("DS41_CHAIN2_MASK").as_deref() {
            Ok("block") => -(blk as i32),
            Ok("full") => 0,
            _ => blk as i32,
        };

        let mut graphs = self.mtp_chain2_graphs.borrow_mut();
        if let Some(g) = graphs.get_mut(&gkey) {
            let sg = g.single.as_ref().expect("chain2 single graph");
            let cur = sg.calls.get() % 2;
            sg.fence[cur].sync();
            let buf = sg.host[cur].bytes();
            for i in 0..mt.layers.len() {
                let wins: Vec<&Tensor> = seqs.iter().map(|s| &s.mtp_win[i]).collect();
                let nwins: Vec<i32> = seqs.iter().map(|s| s.pos.min(c.window) as i32).collect();
                super::kern::mtp_mid_desc_fill(&wins, &nwins, &mut buf[i * sg.slot..(i + 1) * sg.slot]);
            }
            super::kern::h2d(sg.desc_dev.data_ptr(), buf);
            sg.fence[cur].record();
            let _ = g.pos.copy_(&pos_now);
            refresh_draft(&mut g.h0, &e, bsz);
            check_draft_input(self, &g.h0, &ids, bsz);
            sg.g.replay();
            sg.calls.set(sg.calls.get() + 1);
        } else {
            super::mem::release();
            let pos = pos_now.copy();
            let h0 = e.unsqueeze(1).repeat([1, c.hc, 1]).contiguous();
            let pre0 = Tensor::zeros([r, c.hc], (Kind::Float, dev));
            let _ = pre0.narrow(1, 0, 1).fill_(1.0);
            let mut keep = vec![pre0.shallow_clone()];
            let slot = super::kern::mtp_mid_desc_bytes();
            let n_mtp = mt.layers.len();
            let desc_dev = Tensor::empty([(n_mtp * slot) as i64], (Kind::Uint8, dev));
            let host = [super::kern::HostBuf::new(n_mtp * slot), super::kern::HostBuf::new(n_mtp * slot)];
            let fence = [super::kern::Event::new(), super::kern::Event::new()];
            {
                let buf = host[0].bytes();
                for i in 0..n_mtp {
                    let wins: Vec<&Tensor> = seqs.iter().map(|s| &s.mtp_win[i]).collect();
                    let nwins: Vec<i32> = seqs.iter().map(|s| s.pos.min(c.window) as i32).collect();
                    super::kern::mtp_mid_desc_fill(&wins, &nwins, &mut buf[i * slot..(i + 1) * slot]);
                }
                super::kern::h2d(desc_dev.data_ptr(), buf);
                fence[0].record();
            }
            let tail_idx: Vec<i64> = (0..bsz as i64)
                .flat_map(|b| (b * blk2 as i64 + blk as i64)..(b * blk2 as i64 + blk as i64 + steps as i64))
                .collect();
            let tail_t = Tensor::from_slice(&tail_idx).to_device(dev);
            keep.push(tail_t.shallow_clone());
            crate::rtorch::Cuda::synchronize(0);
            let scale = (c.head_dim as f64).powf(-0.5);
            let wsb = super::kern::mtp_window_attn_ws_bytes(bsz as i64, blk2 as i64, mt.layers[0].attn.sink.size()[0], c.window);
            let ws = (wsb > 0).then(|| Tensor::empty([wsb], (Kind::Uint8, dev)));
            if let Some(w) = &ws { keep.push(w.shallow_clone()); }
            let (mut h, mut pre_mix) = (h0.shallow_clone(), pre0.shallow_clone());
            let mut next_x_pre: Option<Tensor> = None;
            begin_pool(super::mem::GRAPH_POOL).expect("chain2 capture begin");
            for (i, layer) in mt.layers.iter().enumerate() {
                let (a_pre, a_post, a_comb) = self.hc_mixes_jobs(&h, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
                let x_pre = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
                let (x, x_q8) = super::model::site_z_q8_opt(&layer.attn_norm, &x_pre, c.norm_eps);
                let (_qr, q, kv) = self.attn_in_with_q8(layer, &x, x_q8.as_ref(), &pos);
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after chain2 MTP attn_in");
                let desc_i = unsafe { (desc_dev.data_ptr() as *const u8).add(i * slot) }.cast();
                static MTP_RAQ_C2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_mtp_raq = *MTP_RAQ_C2.get_or_init(|| std::env::var("DS41_MTP_RAQ_Q8").map_or(true, |v| v != "0"));
                let y = if use_mtp_raq && self.woa_direct_q8_ok(r) {
                    let h_heads = q.size()[1];
                    let oq = Tensor::empty([r, h_heads * c.head_dim], (Kind::Uint8, dev));
                    let os = Tensor::empty([r, h_heads * c.head_dim / 32], (Kind::Uint8, dev));
                    if super::kern::mtp_window_attn_causal_raq_q8_dev(&q, &kv, desc_i, &pos, &layer.attn.sink, layer.attn.rope.freqs(), &oq, &os, bsz as i64, blk2 as i64, c.window, scale, ws.as_ref(), prefix) {
                        self.attn_out_from_q8(layer, &oq, &os)
                    } else {
                        let o = Tensor::empty_like(&q);
                        assert!(super::kern::mtp_window_attn_causal_dev(&q, &kv, desc_i, &layer.attn.sink, &o, bsz as i64, blk2 as i64, c.window, scale, ws.as_ref(), prefix), "mtp_window_attn_causal_dev");
                        self.attn_out(layer, &o, &pos)
                    }
                } else {
                    let o = Tensor::empty_like(&q);
                    assert!(super::kern::mtp_window_attn_causal_dev(&q, &kv, desc_i, &layer.attn.sink, &o, bsz as i64, blk2 as i64, c.window, scale, ws.as_ref(), prefix), "mtp_window_attn_causal_dev");
                    self.attn_out(layer, &o, &pos)
                };
                let (h2, h2_pre) = Self::hc_post_pre(&y, &h, &a_post, &a_comb, &a_pre);
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (x2, x2_q8) = super::model::site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let m = self.moe_with_q8(&layer.moe, &x2, x2_q8.as_ref());
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after chain2 MTP moe");
                let (h3, h3_pre) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                h = h3;
                next_x_pre = Some(h3_pre);
                pre_mix = f_pre;
            }
            let xf_all = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
            let xf = if bsz == 1 { xf_all.narrow(0, blk as i64, steps as i64).contiguous() } else { xf_all.index_select(0, &tail_t) };
            let logits = self.draft_head(&rmsn(&xf, &mt.norm, c.norm_eps));
            end().expect("chain2 capture end");
            let sg = Owned::take();
            sg.replay();
            graphs.insert(gkey, MtpGraph {
                pos, h0, s1: Vec::new(), s3: Vec::new(), fin: None,
                single: Some(MtpSingleGraph { g: sg, desc_dev, slot, host, fence, calls: std::cell::Cell::new(1) }),
                mid: Vec::new(), obuf: Vec::new(), xf, logits, _keep: keep, mk: None, mk_margin: None,
            });
            super::mem::occupy();
        }
        let g = graphs.get_mut(&gkey).expect("chain2 graph");
        if g.mk.is_none() {
            super::mem::release();
            let prev = Tensor::zeros([bsz as i64], (Kind::Int64, dev));
            let tbuf = Tensor::zeros([64], (Kind::Float, dev));
            let kbuf = Tensor::zeros([steps as i64 * 64], (Kind::Int64, dev));
            let rows: Vec<Tensor> = (0..steps as i64).map(|j| Tensor::from_slice(&(0..bsz as i64).map(|b| b * steps as i64 + j).collect::<Vec<_>>()).to_device(dev)).collect();
            crate::rtorch::Cuda::synchronize(0);
            begin_pool(super::mem::GRAPH_POOL).expect("chain2 markov capture begin");
            let out = self.markov_steps(&g.xf, &g.logits, &prev, &tbuf, &kbuf, &rows, None, false);
            end().expect("chain2 markov capture end");
            let mut keep = rows;
            keep.push(g.xf.shallow_clone());
            keep.push(g.logits.shallow_clone());
            g.mk = Some(MarkovGraph { prev, temps: tbuf, keys: kbuf, out, qloc: None, g: Owned::take(), _keep: keep });
            super::mem::occupy();
        }
        let mut tv = vec![0f32; 64];
        tv[..bsz].copy_from_slice(temps);
        let mut kv = vec![0i64; steps * 64];
        for j in 0..steps {
            for (b, s) in seqs.iter().enumerate() {
                kv[j * 64 + b] = crate::sampling::key(draft_seed(seeds[b], temps[b], s.pos), (s.pos + blk as i64 + j as i64 + 1) as u64) as i64;
            }
        }
        let mk = g.mk.as_mut().unwrap();
        super::kern::upload_into(&mk.prev, &prev_d5);
        super::kern::upload_into(&mk.temps, &tv);
        super::kern::upload_into(&mk.keys, &kv);
        mk.g.replay();
        let host: Vec<f32> = Vec::<f32>::try_from(mk.out.to_device(Device::Cpu).view(-1)).unwrap();
        let mut drafts = vec![Vec::with_capacity(steps); bsz];
        let mut confs = vec![Vec::with_capacity(steps); bsz];
        for j in 0..steps {
            for b in 0..bsz {
                let base = (j * bsz + b) * 2;
                drafts[b].push(host[base] as i64);
                confs[b].push(host[base + 1]);
            }
        }
        (drafts, confs)
    }

    /// Runs ids (the pending token and the drafts) as one chunk of `seq`; returns (logits [n, vocab], target hidden
    /// [n, 3 dim], what to roll back).
    pub fn spec_verify(&self, seq: &mut Seq, ids: &[i64]) -> (Tensor, Tensor, Rollback) {
        let rb = self.spec_checkpoint(seq, ids.len() as i64);
        let (lg, hid) = self.forward_rows(&mut [seq], &[ids.to_vec()]);
        (lg, hid.expect("no target hidden (DSpark stages not loaded)"), rb)
    }

    /// Restore the window rings of `seq` for positions `[rb.pos0 + keep .. rb.pos0 + rb.n)`.
    pub(super) fn restore_ring(&self, seq: &mut Seq, rb: &Rollback, keep: i64) {
        if keep >= rb.n { return; }
        let w = self.c.window;
        let new_pos = rb.pos0 + keep;
        if let Some(saved) = &rb.saved {
            super::kern::ring_restore(&seq.win, saved, rb.pos0, keep);
        } else {
            let rej = Tensor::arange_start(new_pos, rb.pos0 + rb.n, (Kind::Int64, self.dev));
            let rows = &rej - rb.pos0;
            for (r, saved) in seq.win.iter_mut().zip(&rb.ring) { let _ = r.index_copy_(0, &rej.remainder(w), &saved.index_select(0, &rows)); }
        }
    }

    /// Keeps the first `keep` rows of the verified chunk and undoes the rest.
    pub fn spec_rollback(&self, seq: &mut Seq, rb: Rollback, keep: i64) {
        if let Some(epoch) = rb.epoch {
            self.commit_prefix(seq, rb.pos0, rb.n, epoch, keep, &rb.ring);
        } else {
            self.restore_ring(seq, &rb, keep);
        }
        if keep >= rb.n { return; }
        let new_pos = rb.pos0 + keep;
        // compressor open groups: the rows of the accepted positions of the (now) open group
        for (&src, (ks, ss)) in seq.cstate.iter_mut() {
            let ratio = self.c.compress[src];
            let rem = new_pos % ratio;
            if rem == 0 { continue; }
            let (kv_all, sc_all, base, bak) = seq.comp_log.get(&src).expect("no compressor log");
            let off = new_pos - rem - base;
            if off >= 0 {
                let _ = ks.narrow(0, 0, rem).copy_(&kv_all.narrow(0, off, rem));
                let _ = ss.narrow(0, 0, rem).copy_(&sc_all.narrow(0, off, rem));
            } else {
                // ratio == 2, keep == 0 at odd start: restore pre-chunk open slot 0 if overwritten.
                debug_assert_eq!(rem, 1);
                if let Some((bk, bs)) = bak {
                    let _ = ks.narrow(0, 0, 1).copy_(bk);
                    let _ = ss.narrow(0, 0, 1).copy_(bs);
                }
            }
        }
        seq.hist.truncate(new_pos as usize);
        seq.pos = new_pos;
        seq.dec_pos = seq.dec_pos.min(new_pos);
    }

    /// One speculative round for one sequence with pending token `tok`: draft, verify, accept, roll back, seed.
    /// Returns (emitted tokens: accepted drafts + the target's next token (the new pending one), drafts proposed).
    pub fn spec_round(&self, seq: &mut Seq, tok: i64, temp: f32, seed: u64) -> (Vec<i64>, usize) {
        use super::model::prof;
        let p = seq.pos;
        let (d, conf) = prof("spec.draft", || self.mtp_draft(&[&mut *seq], &[tok], &[temp], &[seed]));
        let n_d = spec_len(&conf[0], d[0].len());
        let d = &d[0][..n_d];
        let mut ids = vec![tok];
        ids.extend(d);
        let (lg, hid, rb) = prof("spec.verify", || self.spec_verify(seq, &ids));
        let n = ids.len();
        let q = self.draft_q.borrow().as_ref().map(|q| q.select(1, 0));
        let ys: Vec<i64> = prof("spec.sample", || match &q {
            Some(q) if temp > 0.0 && rs_on() => self.rs_tokens(&lg, q, d, temp, seed, p),
            _ => (0..n).map(|j| super::serve::sample(&lg.narrow(0, j as i64, 1), temp, seed, p + j as i64 + 1)).collect(),
        });
        let mut k = 0;
        while k < d.len() && d[k] == ys[k] { k += 1; }
        if let Some(q) = &q { spec_stats(&lg, q, d, temp, draft_seed(seed, temp, p), p, k); }
        prof("spec.commit", || { self.spec_rollback(seq, rb, k as i64 + 1); self.mtp_seed(seq, &hid.narrow(0, 0, k as i64 + 1), p); });
        let mut out: Vec<i64> = d[..k].to_vec();
        out.push(ys[k]);
        (out, d.len())
    }
}
