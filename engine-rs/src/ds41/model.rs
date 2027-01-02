//! DeepSeek-V4.1-Flash forward, v0 (docs/07 D3): official `inference/model.py` semantics on libtorch ops, TP over
//! `world` ranks (docs/07 §2): attention by output group, routed/shared experts by intermediate dimension, vocabulary
//! by 128-row blocks; everything else replicated. One code path serves prefill, chunked prefill and decode: a chunk of T
//! tokens at absolute positions [seq.pos, seq.pos + T) reads the committed state (sliding-window rings, compressed KV
//! and index keys, compressor partial groups, n-gram history) and appends to it. Exact mode only (no SWA bounded replay).
//!
//! Numerics follow the official kernels: activations FP8-quantized (UE8M0 per 32) before FP8/FP4 GEMMs, whose weights
//! are dequantized exactly to BF16 (FP4 experts per call); window KV FP8, compressed KV FP4 (E4M3 per 16), indexer
//! q/k FP4 (UE8M0 per 32). The TP partial sums are summed in FP32 across ranks.
use super::cfg::{Cfg, Split};
use super::engram;
use super::kern::HcStreams;
use super::load::{dequant_fp8, dequant_mxfp4, fp4_table, Checkpoint};
use super::ops::{self, act_quant, fp4_quant, rms_norm, rope, Rope};
use std::collections::HashMap;
use std::path::Path;
use crate::rtorch::{Device, Kind, Tensor};

pub(super) struct Mxfp4W { pub w: Tensor, pub s: Tensor, pub n: i64, pub k: i64 }
impl Mxfp4W {
    pub fn from_bf16(w: &Tensor) -> Self {
        let (n, k) = (w.size()[0], w.size()[1]);
        let (wp, sp) = super::kern::quant_mxfp4_dense_bf16(w);
        Mxfp4W { w: wp, s: sp, n, k }
    }
    pub fn from_fp8(w: &Tensor, s: &Tensor) -> Self {
        let (n, k) = (w.size()[0], w.size()[1]);
        let (wp, sp) = super::kern::quant_mxfp4_dense_fp8(w, s);
        Mxfp4W { w: wp, s: sp, n, k }
    }
}
/// FP8 E4M3 linear weight as stored: bytes [n, k] (Uint8) and E8M0 scales per 32x32 block. `mm` quantizes the
/// activation (UE8M0 per 32) and multiplies: up to 8 rows with the decode GEMV (ds41.cu), more rows with the BF16 MMA
/// GEMM (ds41_fp8_mm); DS41_GEMV=0 forces the v0 exact BF16 dequantization + cuBLAS for every size.
pub struct Fp8W { pub(super) w: Tensor, pub(super) s: Tensor, pub(super) fp4: Option<Mxfp4W>, pub(super) c7: Option<super::kern::C7Weight> }
/// DS41_PARITY=1 (single rank, golden checks): round every expert's output and the shared expert's output to BF16 before
/// they are summed, like the official MoE (expert-parallel there, so each expert output is complete). With TP the
/// partial sums are kept in FP32 instead (rounding a partial is not the official operation either).
fn parity() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_PARITY").as_deref() == Ok("1")) }
// The sum over ranks of a layer output y [T, dim] FP32 (in place; the caller rounds it to BF16 next). Prefill-size
// buffers (> 64 rows) go over the BF16 transport (DS41_AR_BF16, default on): each rank's partial and the sum are
// rounded to BF16 on the wire (half the bytes on links that are at their limit; golden p2: prefill KL 0.0146 vs
// 0.0179 with the FP32 transport, both at the reference's own noise floor 0.0157).
thread_local! { static DEFER_AR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
// inside the sequence-parallel encoders: attn_out returns its BF16 partial for the BF16-input reduce-scatter (sp_rs /
// SpPending::rs take either dtype; the partial's FP32 copy is the same values). DS41_SP_RS_B16=0: FP32 as before.
thread_local! { static SP_B16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn sp_rs_b16() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_RS_B16").map_or(true, |v| v != "0")) }
/// The TP sum of a layer output, rounded to BF16; inside the two-micro-batch encoder (DEFER_AR) the FP32 partial sum
/// itself, reduced by the caller asynchronously.
fn ar_bf16(y: Tensor) -> Tensor {
    if DEFER_AR.with(|d| d.get()) { return y; }
    ar_prefill(&y);
    bf16(y)
}
/// DS41_WO_A_MMA=1 (L1, default off): prefill rows (> 64) of the grouped low-rank output projection wo_a on the
/// block-scaled MMA GEMM, all groups in one launch (kern::fp8_gemm_mx_grouped_bf16). With DS41_COMP_TF32: 32k prefill
/// 5579 -> 5483 ms (-1.7%), but the service decode ABBA -0.75% (geomean of 12 workloads; greedy text changes): off.
fn wo_a_mma() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_WO_A_MMA").is_ok_and(|v| v == "1")) }
/// DS41_AR_B16_WIRE (default on; 0 off): the TP sum of a BF16 layer output of decode / verify rows (<= 64, outside the
/// deferred encoder sums) with BF16 on the wire (shim rs_allreduce_b16): the rank-ordered FP32 sum of the same values
/// rounded to BF16 -- ar_bf16 of its FP32 copy bit for bit, half the bytes. None: not eligible.
fn moe_ar_b16_on() -> bool {
    static B16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B16.get_or_init(|| std::env::var("DS41_MOE_AR_B16").map_or(true, |v| v != "0"))
}
// The two passes share a single packed output buffer. Multi-pass column
// tiling cannot retain the initial output, so those calls use the full map.
// Default ON (DS41_EXPERT_ORDERED=0 to fall back): exact ordered reduction on TP2 split hot+cold MoE.
pub(super) fn ordered_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_EXPERT_ORDERED").map_or(true, |v| v != "0"))
}

#[allow(clippy::too_many_arguments)]
fn ordered_rows<'a>(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: super::kern::CachePoolPtrs,
                    slot_hot: &Tensor, il: i64, ne: i64, sink: super::kern::MoeSink,
                    mut front: Option<&mut super::kern::FirstScatter>,
                    finish: impl FnOnce() -> &'a Tensor) -> Option<super::kern::MoeRows> {
    let rows = prof("moe.ordered_hot", || super::kern::slot_rows_front(xq, xs, idx, rw, pool, slot_hot, il, ne, sink, true, front.as_deref_mut()));
    let cold = prof("moe.excache", finish);
    let mut rows = rows?;
    prof("moe.ordered_cold", || rows.append_cold_front(xq, xs, idx, rw, pool, cold, front));
    Some(rows)
}

#[allow(clippy::too_many_arguments)]
fn ordered_moe<'a>(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: super::kern::CachePoolPtrs,
                   slot_hot: &Tensor, full: &Tensor, il: i64, ne: i64, shared: &Tensor,
                   world: Option<usize>, finish: impl FnOnce() -> &'a Tensor) -> Tensor {
    let r = xq.size()[0];
    let Some(rows) = ordered_rows(xq, xs, idx, rw, pool, slot_hot, il, ne, super::kern::MoeSink::Local, None, finish) else {
        return if let Some(w) = world {
            moe_slot_ar(&w, xq, xs, idx, rw, pool, full, il, ne, Some(shared))
        } else {
            super::kern::moe_mx_q_slot(xq, xs, idx, rw, pool, full, il, ne, Some(shared))
        };
    };
    ordered_combine(rows, shared, world, r)
}

fn ordered_combine(rows: super::kern::MoeRows, shared: &Tensor, world: Option<usize>, r: i64) -> Tensor {
    let b16 = world.is_some() && moe_ar_b16_on() && !DEFER_AR.with(|d| d.get()) && r <= 64;
    let y = rows.combine_all(shared, b16);
    let Some(w) = world else { return y };
    if b16 {
        if w <= 1 { return y; }
        if let Some(out) = ar_b16_wire(&y) { return out; }
        return ar_bf16(y.to_kind(Kind::Float).contiguous());
    }
    ar_bf16(y)
}

fn moe_slot_ar(&self_world: &usize, xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: super::kern::CachePoolPtrs, slot_of_e: &Tensor, il: i64, ne: i64, add: Option<&Tensor>) -> Tensor {
    let r = xq.size()[0];
    if moe_ar_b16_on() && !DEFER_AR.with(|d| d.get()) && r <= 64 {
        if let Some(yb) = super::kern::moe_mx_q_slot_b16(xq, xs, idx, rw, pool, slot_of_e, il, ne, add) {
            if self_world <= 1 { return yb; }
            if let Some(out) = ar_b16_wire(&yb) { return out; }
            return ar_bf16(yb.to_kind(Kind::Float).contiguous());
        }
    }
    ar_bf16(super::kern::moe_mx_q_slot(xq, xs, idx, rw, pool, slot_of_e, il, ne, add))
}
fn ar_b16_wire(y: &Tensor) -> Option<Tensor> {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    extern "C" { fn rs_allreduce_b16(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, numel: i64) -> i32; }
    if !*E.get_or_init(|| std::env::var("DS41_AR_B16_WIRE").map_or(true, |v| v != "0")) || !crate::tp::is_tp() { return None; }
    if y.kind() != Kind::BFloat16 || y.size()[0] > 64 || DEFER_AR.with(|d| d.get()) || y.numel() % 8 != 0 || y.numel() * 2 > (1 << 20) { return None; }
    let y = y.contiguous();
    let out = Tensor::empty_like(&y);
    if y.data_ptr() as usize % 16 != 0 { return None; }
    (prof("allreduce", || unsafe { rs_allreduce_b16(y.data_ptr(), out.data_ptr(), y.numel() as i64) }) == 0).then_some(out)
}
/// DS41_SP (default on; 0 off): prefill chunks of at least DS41_SP_ROWS (256: the last rank keeps > 64 real rows, the row GEMMs their many-row path) rows run the encoder sequence-parallel
/// (Model::encoder_sp2 / encoder_sp; bitwise the TP paths encoder_two_batch / layer_forward; 8k prefill -8%).
fn sp_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP").map_or(true, |v| v != "0")) }
/// DS41_SP_SCHED (default on; 0 off): encoder_sp_parts interleaves part b - 1's FFN input with part b's attention.
fn sp_sched() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_SCHED").map_or(true, |v| v != "0")) }
fn sp_rows() -> i64 { static E: std::sync::OnceLock<i64> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(256)) }
/// Sequence-parallel reduce-scatter: y FP32 [T, n] (this rank's partial) -> BF16 [l, n], rows [rank l, rank l + l) of the
/// BF16 all-reduce's result (rows past T: zeros).
fn sp_rs(y: &Tensor, l: i64) -> Tensor {
    extern "C" { fn rs_sp_reduce_scatter(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, blk_f: i64, n_valid: i64, async_: i32) -> i32;
                 fn rs_sp_reduce_scatter_b16(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, blk_f: i64, n_valid: i64, async_: i32) -> i32; }
    let b16 = y.kind() == Kind::BFloat16;
    let y = if b16 { y.contiguous() } else { y.to_kind(Kind::Float).contiguous() };
    let n = y.size()[1];
    let out = Tensor::empty([l, n], (Kind::BFloat16, y.device()));
    let rc = prof("allreduce", || unsafe { if b16 { rs_sp_reduce_scatter_b16(y.data_ptr(), out.data_ptr(), l * n, y.numel() as i64, 0) }
                                           else { rs_sp_reduce_scatter(y.data_ptr(), out.data_ptr(), l * n, y.numel() as i64, 0) } });
    assert_eq!(rc, 0, "rs_sp_reduce_scatter");
    out
}
/// Sequence-parallel all-gather: x [l, ..] (this rank's rows) -> [T, ..] (rank order, the padding past T dropped).
fn sp_ag(x: &Tensor, t: i64) -> Tensor {
    extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
    let x = x.contiguous();
    assert!(x.data_ptr() as usize % 16 == 0, "sp_ag: input not 16-byte aligned");
    let mut shape = x.size();
    shape[0] *= crate::tp::world().world as i64;
    let out = Tensor::empty(shape.as_slice(), (x.kind(), x.device()));
    let rc = prof("allreduce", || unsafe { rs_sp_all_gather(x.data_ptr(), out.data_ptr(), x.numel() as i64 * x.kind().elt_size_in_bytes() as i64, 0) });
    assert_eq!(rc, 0, "rs_sp_all_gather");
    out.narrow(0, 0, t)
}
pub(super) fn sp_ag_pub(x: &Tensor, t: i64) -> Tensor { sp_ag(x, t) }
// Only the DS41 asynchronous gathers switch protocols. Negotiation uses
// the original fixed-size gather, before any row-dependent packet size.
fn ag_fields_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !matches!(crate::tp::world().world, 2 | 3) { return 0; }
        match std::env::var("DS41_ARN_GATHER").as_deref() {
            Ok("1") => 1, Ok("2") => 2, Ok("3") => 3, _ => 0,
        }
    })
}
/// A sequence-parallel collective in flight on the communication stream (comm mode): `finish` makes the current
/// stream wait and returns the result (sp_rs / sp_ag's); the input is kept alive until then.
struct SpPending { out: Tensor, _input: Vec<Tensor>, handle: i32 }
impl SpPending {
    fn rs(y: Tensor, l: i64) -> SpPending {
        extern "C" { fn rs_sp_reduce_scatter(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, blk_f: i64, n_valid: i64, async_: i32) -> i32;
                     fn rs_sp_reduce_scatter_b16(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, blk_f: i64, n_valid: i64, async_: i32) -> i32; }
        let b16 = y.kind() == Kind::BFloat16;
        let y = if b16 { y.contiguous() } else { y.to_kind(Kind::Float).contiguous() };
        let n = y.size()[1];
        let out = Tensor::empty([l, n], (Kind::BFloat16, y.device()));
        let handle = unsafe { if b16 { rs_sp_reduce_scatter_b16(y.data_ptr(), out.data_ptr(), l * n, y.numel() as i64, 1) }
                              else { rs_sp_reduce_scatter(y.data_ptr(), out.data_ptr(), l * n, y.numel() as i64, 1) } };
        assert!(handle >= 0, "rs_sp_reduce_scatter async");
        SpPending { out, _input: vec![y], handle }
    }
    /// `rs` of rows [a, a + n) of a routed-expert call's combine (kern::MoeRows with its add, the whole call's [R, 5120]),
    /// computed in the reduce-scatter's send (bitwise mr.combine then rs; no FP32 rows written and read back)
    fn rs_comb(mr: &super::kern::MoeRows, add: &Tensor, a: i64, n: i64, l: i64) -> SpPending {
        extern "C" { fn rs_sp_reduce_scatter_comb(pout: *const std::ffi::c_void, pair_b16: i32, pairmap: *const i32, add: *const f32, topk: i32, hcols: i32, o: *mut std::ffi::c_void, blk_f: i64, n_valid: i64, async_: i32) -> i32; }
        let (pout, pairmap, topk, layout) = mr.ptrs();
        let add_b16 = add.kind() == Kind::BFloat16;
        assert!((add.kind() == Kind::Float || add_b16) && add.is_contiguous() && add.size()[1] == 5120, "rs_comb add");
        let out = Tensor::empty([l, 5120], (Kind::BFloat16, add.device()));
        let flags = layout | if add_b16 { 2 } else { 0 };
        let add_ptr = if add_b16 { unsafe { (add.data_ptr() as *const u16).add((a * 5120) as usize) as *const f32 } }
                      else { unsafe { (add.data_ptr() as *const f32).add((a * 5120) as usize) } };
        let handle = unsafe { rs_sp_reduce_scatter_comb(pout, flags, pairmap.add((a * topk) as usize), add_ptr, topk as i32, 5120,
                                                        out.data_ptr(), l * 5120, n * 5120, 1) };
        assert!(handle >= 0, "rs_sp_reduce_scatter_comb async");
        SpPending { out, _input: vec![mr.ws(), add.shallow_clone()], handle }
    }
    fn ag(x: Tensor, t: i64) -> SpPending {
        let mut shape = x.size();
        shape[0] *= crate::tp::world().world as i64;
        let out = Tensor::empty(shape.as_slice(), (x.kind(), x.device()));
        Self::ag_into(x, &out, t)
    }
    /// `ag` into rows [0, world l) of `out` (contiguous; the gathered padding rows past t may be overwritten later, e.g.
    /// by the next part's gather on the same in-order stream): the result is out's first t rows.
    fn ag_into(x: Tensor, out: &Tensor, t: i64) -> SpPending {
        extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
        let x = x.contiguous();
        assert!(out.is_contiguous() && out.size()[0] >= x.size()[0] * crate::tp::world().world as i64 && out.data_ptr() as usize % 16 == 0, "ag_into");
        let bytes = x.numel() as i64 * x.kind().elt_size_in_bytes() as i64;
        if ag_fields_mode() != 0 && bytes >= (1 << 18) {
            return Self::ag_fields(x, out, t, None);
        }
        let handle = unsafe { rs_sp_all_gather(x.data_ptr(), out.data_ptr(), bytes, 1) };
        assert!(handle >= 0, "rs_sp_all_gather async");
        SpPending { out: out.narrow(0, 0, t), _input: vec![x], handle }
    }
    fn ag_fields(x: Tensor, out: &Tensor, t: i64, second: Option<(Tensor, Tensor)>) -> SpPending {
        use std::ffi::c_void;
        extern "C" {
            fn rs_ds41_ag_fields(x: *const c_void, out: *mut c_void, bytes: i64,
                                s: *const c_void, scales: *mut c_void, n: i64, group: i32) -> i32;
        }
        let world = crate::tp::world().world as i64;
        let bytes = |v: &Tensor, o: &Tensor| {
            assert!(v.is_contiguous() && o.is_contiguous() && v.kind() == o.kind());
            assert!(o.numel() >= v.numel() * world as usize);
            v.numel() as i64 * v.kind().elt_size_in_bytes() as i64
        };
        let (s, scales, n) = match &second {
            Some((a, b)) => (a.data_ptr() as *const c_void, b.data_ptr(), bytes(a, b)),
            None => (std::ptr::null(), std::ptr::null_mut(), 0),
        };
        let group = if ag_fields_mode() == 3 { 4 } else { 1 };
        let handle = unsafe { rs_ds41_ag_fields(x.data_ptr(), out.data_ptr(), bytes(&x, out), s, scales, n, group) };
        assert!(handle >= 0, "rs_ds41_ag_fields async");
        let mut keep = vec![x];
        if let Some((s, scales)) = second { keep.extend([s, scales]); }
        SpPending { out: out.narrow(0, 0, t), _input: keep, handle }
    }
    /// Async all-to-all scatter: `x` has shape `[world * l, cols]` (block j goes to rank j); returns `[world, l, cols]`.
    fn a2a(x: Tensor, l: i64) -> SpPending {
        extern "C" { fn rs_sp_alltoall(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
        let x = x.contiguous();
        let w = crate::tp::world().world as i64;
        let cols = x.size()[1];
        assert!(x.size()[0] == w * l && x.data_ptr() as usize % 16 == 0, "SpPending::a2a shape/align");
        let bytes = l * cols * x.kind().elt_size_in_bytes() as i64;
        let out = Tensor::empty([w, l, cols], (x.kind(), x.device()));
        let handle = unsafe { rs_sp_alltoall(x.data_ptr(), out.data_ptr(), bytes, 1) };
        assert!(handle >= 0, "rs_sp_alltoall async");
        SpPending { out, _input: vec![x], handle }
    }
    fn finish(self) -> Tensor {
        extern "C" { fn rs_ar_wait(h: i32) -> i32; }
        assert_eq!(unsafe { rs_ar_wait(self.handle) }, 0, "rs_ar_wait");
        self.out
    }
}
/// The FFN gathers of `Model::ffn_ag_fp8_ok`: per part the act_quant operands of its rows; per MoE group, once the
/// group's last part is in, this rank's rows routed (zero-padded to the group's row count) and the routing gathered.
struct FfnQ8 { q: Tensor, s: Tensor, top: Tensor, wts: Tensor, wire: Option<Tensor>, local: Vec<Option<Tensor>>, rows: Vec<(usize, SpPending, Option<SpPending>)>, pend: Vec<SpPending> }
/// Keep the first part's shared result in front of the expert pass. Later
/// parts have no readers until their own reduce-scatter. Move entire calls,
/// never GEMM rows or reductions. Invalid or unsorted plans run as before.
fn shared_prefix(parts: &[SpPart], t: i64, world: usize, rank: usize, want: usize) -> usize {
    let np = parts.len();
    if want == 0 || want > 8 || np < 2 || !(4096..=32768).contains(&t)
        || !matches!(world, 2 | 3) || rank >= world { return np; }
    let mut end = 0;
    let w = world as i64;
    for &(a, n, l, lo, nr) in parts {
        if a != end || n <= 0 || n > t - end || l != (n + w - 1) / w
            || lo != rank as i64 * l || nr != (n - lo).clamp(0, l) { return np; }
        end += n;
    }
    if end != t { return np; }
    np.saturating_sub(want).max(1)
}

fn shared_tail() -> usize {
    static TAIL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TAIL.get_or_init(|| std::env::var("DS41_SHARED_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

impl FfnQ8 {
    fn new(m: &Model, moe: &Moe, rows: i64) -> FfnQ8 {
        let (dim, dev) = (m.c.dim, m.dev);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let packed = moe.topk == 6 && m.c.n_experts == 384
            && *ON.get_or_init(|| std::env::var("DS41_ROUTE_R32").is_ok_and(|v| v == "1"));
        let wire = packed.then(|| Tensor::empty([rows, 8], (Kind::Int, dev)));
        FfnQ8 { wire, q: Tensor::empty([rows, dim], (Kind::Uint8, dev)), s: Tensor::empty([rows, dim / 32], (Kind::Uint8, dev)),
                top: Tensor::empty([rows, moe.topk], (Kind::Int64, dev)), wts: Tensor::empty([rows, if packed { 6 } else { 8 }], (Kind::Float, dev)),
                local: Vec::new(), rows: Vec::new(), pend: Vec::new() }
    }
    // Both tensors and their output views remain live until the one
    // communication event completes. The next part may overwrite padding.
    fn gather_rows(&mut self, b: usize, a: i64, n: i64, xq: Tensor, xs: Tensor) {
        let rows = self.q.size()[0] - a;
        let q = self.q.narrow(0, a, rows);
        let s = self.s.narrow(0, a, rows);
        if ag_fields_mode() >= 2 {
            let pq = SpPending::ag_fields(xq.contiguous(), &q, n, Some((xs.contiguous(), s)));
            self.rows.push((b, pq, None));
        } else {
            let pq = SpPending::ag_into(xq, &q, n);
            let ps = SpPending::ag_into(xs, &s, n);
            self.rows.push((b, pq, Some(ps)));
        }
    }
    /// Part b's local FFN input x2 [l, dim] (its first nr rows real): its operands gathered; its group routed if b is
    /// the group's last part.
    fn part(&mut self, m: &Model, moe: &Moe, parts: &[(i64, i64, i64, i64, i64)], groups: &[(i64, i64)], b: usize, x2: Tensor) {
        let (xq, xs) = super::kern::act_quant_fp8(&x2);
        self.part_q8(m, moe, parts, groups, b, x2, xq, xs);
    }
    fn part_q8(&mut self, m: &Model, moe: &Moe, parts: &[(i64, i64, i64, i64, i64)], groups: &[(i64, i64)], b: usize, x2: Tensor, xq: Tensor, xs: Tensor) {
        let (a, n, l, _, _) = parts[b];
        let rows = self.q.size()[0];
        let g = groups.iter().position(|&(g0, gn)| a >= g0 && a < g0 + gn).expect("part outside the MoE groups");
        let (g0, gn) = groups[g];
        let last = parts.iter().rposition(|p| p.0 >= g0 && p.0 < g0 + gn).unwrap();
        // P3 (L0): on a group's last part, defer the large (~10 MiB) (xq, xs) all-gather behind the tiny (~112 KiB)
        // router (top, wts) all-gather so TP2's begin_layer_split does not stall on Stream 13 behind (xq, xs).
        let defer_q8 = b == last && pf_pipe_opt();
        let mut payload = Some((xq, xs));
        if !defer_q8 {
            let (xq, xs) = payload.take().unwrap();
            self.gather_rows(b, a, n, xq, xs);
        }
        while self.local.len() <= b { self.local.push(None); }
        self.local[b] = Some(x2);
        if b != last { return; }
        // the group's router: this rank's real rows with the bits they get in the group's gn-row FP32 matmul (moe_route's):
        // only these rows (kern::router_rows), else the gn-row call with the other rows zero
        let mine: Vec<usize> = (0..parts.len()).filter(|&j| parts[j].0 >= g0 && parts[j].0 < g0 + gn).collect();
        let mut own: Option<Vec<Option<Tensor>>> = mine.iter().map(|&j| {
            let nrj = parts[j].4;
            if nrj == 0 { return Some(None); }
            prof("moe.route", || super::kern::bf16_gemm_f32(&self.local[j].as_ref().unwrap().narrow(0, 0, nrj), &moe.gate)).map(Some)
        }).collect();
        let gate_f32 = own.is_none().then(|| moe.gate.to_kind(Kind::Float).contiguous());
        if let Some(ref gate) = gate_f32 {
            own = mine.iter().map(|&j| {
                let nrj = parts[j].4;
                if nrj == 0 { return Some(None); }
                prof("moe.route", || super::kern::router_rows(&self.local[j].as_ref().unwrap().narrow(0, 0, nrj), gate, gn)).map(Some)
            }).collect();
        }
        let logits = own.is_none().then(|| {
            let z = Tensor::zeros([gn, m.c.dim], (Kind::BFloat16, m.dev));
            for &j in &mine {
                let (aj, _, _, loj, nrj) = parts[j];
                if nrj > 0 { let _ = z.narrow(0, aj + loj - g0, nrj).copy_(&self.local[j].as_ref().unwrap().narrow(0, 0, nrj)); }
            }
            prof("moe.route", || z.to_kind(Kind::Float).matmul(&gate_f32.as_ref().unwrap().tr()))
        });
        for (i, &j) in mine.iter().enumerate() {
            let (aj, nj, lj, loj, nrj) = parts[j];
            if let Some(wire) = &self.wire {
                let packet = if nrj == 0 {
                    Tensor::zeros([lj, 8], (Kind::Int, m.dev))
                } else {
                    let lg = match &own { Some(o) => o[i].as_ref().unwrap().shallow_clone(), None => logits.as_ref().unwrap().narrow(0, aj + loj - g0, nrj) };
                    let mask = vl_rows(aj + loj, nrj, false);
                    prof("moe.route", || super::kern::route_r32(&lg, &moe.bias, moe.bias_vl.as_ref().zip(mask.as_ref()), lj, m.c.route_scale))
                };
                self.pend.push(SpPending::ag_into(packet, &wire.narrow(0, aj, rows - aj), nj));
                self.local[j] = None;
                continue;
            }
            let tp = Tensor::zeros([lj, moe.topk], (Kind::Int64, m.dev));
            let wp = Tensor::zeros([lj, 8], (Kind::Float, m.dev));
            if nrj > 0 {
                let lg = match &own { Some(o) => o[i].as_ref().unwrap().shallow_clone(), None => logits.as_ref().unwrap().narrow(0, aj + loj - g0, nrj) };
                let (tj, wj) = prof("moe.route", || match (&moe.bias_vl, vl_rows(aj + loj, nrj, false)) {
                    (Some(v), Some(mask)) => super::kern::route_vl(&lg, &moe.bias, v, &mask, moe.topk, m.c.route_scale),
                    _ => super::kern::route(&lg, &moe.bias, moe.topk, m.c.route_scale),
                });
                let _ = tp.narrow(0, 0, nrj).copy_(&tj);
                let _ = wp.narrow(0, 0, nrj).narrow(1, 0, moe.topk).copy_(&wj);
            }
            self.pend.push(SpPending::ag_into(tp, &self.top.narrow(0, aj, rows - aj), nj));
            self.pend.push(SpPending::ag_into(wp, &self.wts.narrow(0, aj, rows - aj), nj));
            self.local[j] = None;
        }
        if let Some((xq, xs)) = payload {
            self.gather_rows(b, a, n, xq, xs);
        }
        let _ = (n, l);
    }
    /// Prefill next-layer cold-expert prefetch count (`DS41_EXPERT_PREFILL_PF`, default 256).
    fn prefill_pf_next() -> usize {
        static PF_NEXT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *PF_NEXT.get_or_init(|| std::env::var("DS41_EXPERT_PREFILL_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
    }
    /// The MoE of the gathered rows [0, t) (the shared expert part by part as each part's rows arrive -- row by row:
    /// the same bits as over all rows; it runs under the later parts' gathers -- then the routed experts once), each
    /// part's reduce-scatter started as soon as its rows are combined (DS41_MOE_RS_PARTS, default on;
    /// the routed call's combine by row ranges, kern::MoeRows: bitwise the whole call); returns the parts' scatters.
    fn moe_rs_deferred(self, m: &Model, moe: &Moe, parts: &[(i64, i64, i64, i64, i64)], t: i64, next_layer: usize) -> DeferredRs {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("DS41_MOE_RS_PARTS").map_or(true, |v| v != "0"));
        let (q, s) = (self.q.narrow(0, 0, t), self.s.narrow(0, 0, t));
        let sm = &moe.shared;
        use super::kern::MoeSink;
        let sink = if !on { MoeSink::Local } else if moe_rs_comb() { MoeSink::Arn } else { MoeSink::Rows };
        let use_sh_b16 = pf_sh_q8() && pf_sh_b16() && on && moe_rs_comb()
            && (m.expert_cache.is_none() || ordered_split());
        let ys = Tensor::empty([t, m.c.dim], (if use_sh_b16 { Kind::BFloat16 } else { Kind::Float }, m.dev));
        let raw_up = sm.w13.prefill_weight();
        let up = raw_up.as_ref().unwrap_or(&sm.w13);
        let down = sm.w2.original();
        let run_shared = |a: i64, n: i64| {
            prof("moe.shared", || {
                if pf_sh_q8() {
                    // swiglu_quant_fp8 rounds gu to BF16 before SwiGLU -> BF16 w13 output is L0 bit-exact!
                    let gu = up.mm_bf16_q(&q.narrow(0, a, n), &s.narrow(0, a, n)).expect("shared expert w13 bf16");
                    let (hq, hs) = super::kern::swiglu_quant_fp8_b16(&gu, m.c.swiglu_limit);
                    if use_sh_b16 {
                        super::kern::fp8_gemm_mx_q_bf16_into(&hq, &hs, &down, &sm.w2.s, &ys.narrow(0, a, n));
                    } else {
                        super::kern::fp8_gemm_mx_q_into(&hq, &hs, &down, &sm.w2.s, &ys.narrow(0, a, n));
                    }
                } else {
                    let gu = up.mm_f32_q(&q.narrow(0, a, n), &s.narrow(0, a, n)).expect("shared expert: block-scaled GEMM");
                    super::kern::fp8_gemm_mx_into(&super::kern::swiglu_quant(&gu, m.c.swiglu_limit), &down, &sm.w2.s, &ys.narrow(0, a, n));
                }
            });
        };
        // Only the first already-defined part is submitted in advance.
        // Unpacked and two-addend paths keep the normal submit order.
        let np = parts.len();
        let tail = if use_sh_b16 && self.rows.len() == np && shared_tail() > 0
            && self.rows.iter().enumerate().all(|(i, (b, _, _))| i == *b) {
            shared_prefix(parts, t, m.sp.world, m.sp.rank, shared_tail())
        } else { np };
        // Called after all input events are consumed. If no row view is
        // available the fallback must still see a fully initialized ys.
        let finish_shared = |rows: Option<&super::kern::MoeRows>, front: Option<super::kern::FirstScatter>| {
            let first = rows.and_then(|mr| {
                if let Some((out, handle)) = front.and_then(|req| req.submitted(&ys)) {
                    return Some(SpPending { out, _input: vec![mr.ws(), ys.shallow_clone()], handle });
                }
                if tail == np { return None; }
                let (a, n, l, _, _) = parts[0];
                Some(SpPending::rs_comb(mr, &ys, a, n, l))
            });
            if tail < np {
                for &(a, n, _, _, _) in &parts[tail..] { run_shared(a, n); }
                if first.is_some() {
                    static NOTE: std::sync::Once = std::sync::Once::new();
                    NOTE.call_once(|| eprintln!("[ds41-moe] first scatter overlaps shared expert schedule parts={np} kept={tail}"));
                }
            }
            first
        };
        let mut first = None;
        let mut front = if sink == MoeSink::Arn && parts.len() > 1 && parts[0].0 == 0
            && (m.expert_cache.is_none() || ordered_split()) {
            super::kern::FirstScatter::new(t, parts[0].1, parts[0].2, &ys)
        } else { None };
        let (split, y_opt, add_rs) = if let (Some(cache), Some(lid)) = (&m.expert_cache, moe.layer_id) {
            let pf_next = Self::prefill_pf_next();
            // Finish routing gathers first so begin_layer_split kicks off NVMe cold-expert reads BEFORE shared experts run!
            for p in self.pend { let _ = p.finish(); }
            let presence = self.wire.as_ref().and_then(|wire|
                super::kern::unpack_r32(wire, &self.top, &self.wts, t, m.expert_cache.is_some()));
            let top = self.top.narrow(0, 0, t);
            let wts = self.wts.narrow(0, 0, t).narrow(1, 0, moe.topk).contiguous();
            let il = m.sp.i1 - m.sp.i0;
            let split_res = cache.begin_layer_packet(lid, &top, presence.as_ref());
            for (b, pq, ps) in self.rows {
                let _ = (pq.finish(), ps.map(SpPending::finish));
                let (a, n, _, _, _) = parts[b];
                if b < tail { run_shared(a, n); }
            }
            // SP gathers and their shared-expert consumers now precede
            // the advisory projection. Issue speculative reads only after
            // settling this layer's actual cold demand.
            let bridge = if lid == 19 && pf_next != 0 {
                m.bridge.as_ref().and_then(|b| b.predict(&q, &s, t, next_layer))
            } else { None };
            let prefetch = || {
                // The next encoder call after a forecast is only one
                // token. A full scan of layer 0 can occupy every staging
                // buffer before the longer-lived forecast is issued.
                let limit = if bridge.is_some() && super::bridge::carry() == 2 { pf_next.min(3) } else { pf_next };
                cache.prefetch_layer_missing(next_layer, limit);
                if let Some(f) = &bridge { cache.prefetch_bridge(f, pf_next); }
            };
            match split_res {
                (Some((slot_hot, sp_state)), _) if ordered_split() => {
                    // Launch Pass 2 (COLD) BEFORE prefetching `next_layer` so any staging-buffer event sync
                    // inside `prefetch_layer_missing` overlaps with Pass 2 GPU compute instead of stalling it!
                    let rows = ordered_rows(&q, &s, &top, &wts, cache.pool_ptrs(), slot_hot, il, m.c.n_experts, sink,
                                            front.as_mut(), || cache.finish_layer_split(sp_state, next_layer, 0));
                    prefetch();
                    first = finish_shared(rows.as_ref(), front);
                    match rows {
                        Some(r) if on => (Some(r), None, ys),
                        Some(r) => { let ysf = ys.to_kind(Kind::Float); (None, Some(r.combine_all(&ysf, false)), ysf) }
                        None => {
                            let ysf = ys.to_kind(Kind::Float);
                            let y = super::kern::moe_mx_q_slot(&q, &s, &top, &wts, cache.pool_ptrs(), cache.slot_dev(lid), il, m.c.n_experts, Some(&ysf));
                            (None, Some(y), ysf)
                        }
                    }
                }
                (Some((slot_hot, sp_state)), _) => {
                    // Pass 1 (HOT): run cached experts + ys immediately on GPU while NVMe workers finish cold experts!
                    let y_hot = prof("moe.experts", || super::kern::moe_mx_q_slot(&q, &s, &top, &wts, cache.pool_ptrs(), slot_hot, il, m.c.n_experts, Some(&ys)));
                    let slot_cold = prof("moe.excache", || cache.finish_layer_split(sp_state, next_layer, 0));
                    // Pass 2 (COLD): run newly-loaded cold experts and fuse combine onto y_hot inside reduce-scatter!
                    let sp = if on { prof("moe.experts", || super::kern::moe_mx_q_rows_slot(&q, &s, &top, &wts, cache.pool_ptrs(), slot_cold, il, m.c.n_experts, sink)) } else { None };
                    let y = if sp.is_none() { Some(prof("moe.experts", || super::kern::moe_mx_q_slot(&q, &s, &top, &wts, cache.pool_ptrs(), slot_cold, il, m.c.n_experts, Some(&y_hot)))) } else { None };
                    prefetch();
                    (sp, y, y_hot)
                }
                (_, Some(slot_dev)) => {
                    prefetch();
                    let sp = if on { prof("moe.experts", || super::kern::slot_rows_front(&q, &s, &top, &wts, cache.pool_ptrs(), slot_dev, il, m.c.n_experts, sink, false, front.as_mut())) } else { None };
                    first = finish_shared(sp.as_ref(), front);
                    let y = if sp.is_none() { let ysf = ys.to_kind(Kind::Float); Some(prof("moe.experts", || super::kern::moe_mx_q_slot(&q, &s, &top, &wts, cache.pool_ptrs(), slot_dev, il, m.c.n_experts, Some(&ysf)))) } else { None };
                    (sp, y, ys)
                }
                _ => unreachable!(),
            }
        } else {
            for (b, pq, ps) in self.rows {
                let _ = (pq.finish(), ps.map(SpPending::finish));
                let (a, n, _, _, _) = parts[b];
                if b < tail { run_shared(a, n); }
            }
            for p in self.pend { let _ = p.finish(); }
            if let Some(wire) = &self.wire {
                let _ = super::kern::unpack_r32(wire, &self.top, &self.wts, t, false);
            }
            let top = self.top.narrow(0, 0, t);
            let wts = self.wts.narrow(0, 0, t).narrow(1, 0, moe.topk).contiguous();
            let p = moe.experts.packed.as_ref().unwrap();
            let w = [&p[0], &p[1], &p[2], &p[3], &p[4], &p[5]];
            let sp = if on { prof("moe.experts", || super::kern::resident_rows_front(&q, &s, &top, &wts, w, sink, front.as_mut())) } else { None };
            first = finish_shared(sp.as_ref(), front);
            let y = if sp.is_none() { let ysf = ys.to_kind(Kind::Float); Some(prof("moe.experts", || super::kern::moe_mx_q(&q, &s, &top, &wts, w, Some(&ysf)))) } else { None };
            (sp, y, ys)
        };
        match split {
            // the combine inside each part's reduce-scatter (DS41_MOE_RS_COMB, default on), else by row ranges before it
            Some(mr) if moe_rs_comb() => {
                DeferredRs::Comb { mr, add_rs, first }
            }
            Some(mr) => DeferredRs::CombSplit { mr, add_rs },
            None => DeferredRs::Plain { y: y_opt.unwrap() },
        }
    }
}
enum DeferredRs {
    Comb { mr: super::kern::MoeRows, add_rs: Tensor, first: Option<SpPending> },
    CombSplit { mr: super::kern::MoeRows, add_rs: Tensor },
    Plain { y: Tensor },
}
impl DeferredRs {
    fn start(&mut self, p: (i64, i64, i64, i64, i64)) -> SpPending {
        let (a, n, l, _, _) = p;
        match self {
            DeferredRs::Comb { mr, add_rs, first } => {
                if let Some(pending) = first.take() {
                    assert_eq!(a, 0, "first MoE scatter consumed out of order");
                    return pending;
                }
                SpPending::rs_comb(mr, add_rs, a, n, l)
            }
            DeferredRs::CombSplit { mr, add_rs } => {
                prof("moe.experts", || mr.combine(add_rs, a, n));
                SpPending::rs(mr.y.narrow(0, a, n), l)
            }
            DeferredRs::Plain { y } => SpPending::rs(y.narrow(0, a, n), l),
        }
    }
}
fn ar_prefill(y: &Tensor) {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    extern "C" { fn rs_allreduce_bf16t(p: *mut std::ffi::c_void, numel: i64) -> i32; }
    if *E.get_or_init(|| std::env::var("DS41_AR_BF16").map_or(true, |v| v != "0")) && y.size()[0] > 64 && !crate::tp::graph::capturing() {
        let rc = prof("allreduce", || unsafe { rs_allreduce_bf16t(y.data_ptr(), y.numel() as i64) });
        if rc == 0 { return; }
    }
    prof("allreduce", || crate::tp::allreduce(y));
}
/// DS41_ENGRAM_JIT (default on; 0 off): decode graphs upload an engram layer's rows right before its first segment.
/// DS41_MID_GRAPH (L0, default on; 0 off): the decode / verify graphs include the attention middle of the layers that are
/// neither KV nor index sources (MidGraph), up to DS41_MID_GRAPH_MAX rows (default 11: covers c1 including 2-block
/// chaining, wins on c1 and saves ~1.5 GiB graph RAM while keeping c4 12..=24 on the faster eager-middle path).
fn mid_graph_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_MID_GRAPH").map_or(true, |v| v != "0")) }
fn cache_mid_graph_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_CACHE_MID_GRAPH").map_or(true, |v| v != "0")) }
fn mid_graph_max() -> i64 { static N: std::sync::OnceLock<i64> = std::sync::OnceLock::new(); *N.get_or_init(|| std::env::var("DS41_MID_GRAPH_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(11).clamp(0, 16)) }
/// DS41_INDEX_BYPASS (L0, default on; 0 off): when all compressed keys fit in index_topk (clen <= 512), top-k selects
/// every reachable key in ascending order regardless of scores, so skip index_q + score + topk; similarly skip
/// candidate block selection when all blocks fit in candidate_topk_blocks (clen <= 16384).
fn index_bypass_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_INDEX_BYPASS").map_or(true, |v| v != "0")) }
fn engram_jit_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ENGRAM_JIT").map_or(true, |v| v != "0")) }
// Keep the old small-N split-K path and ordinary BF16 fallback intact.
fn wide_proj() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_PROJ32").map_or(true, |v| v != "0")
        && !std::env::var("DS41_C12_KS").is_ok_and(|v| v.starts_with('1')))
}
/// DS41_QAKV_SPLIT (default on; 0 off): decode-sized joint q / kv projections split by rows over the ranks plus an
/// all-gather (Attn::qakv_mine) instead of every rank projecting all rows.
fn qakv_split_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_QAKV_SPLIT").map_or(true, |v| v != "0")) }
fn c7_qakv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_C7_QAKV").as_deref() == Ok("1")
        && std::env::var("DS41_C7").as_deref() == Ok("5")
        && std::env::var("DS41_C7_QUADS").as_deref() == Ok("1"))
}
/// The block-scaled MMA GEMV (any 1..16 rows, cost independent of the row count) instead of the CUDA-core one: for 2..16
/// rows always (the CUDA-core GEMV's cost grows with the rows), for 1 row with DS41_GEMV_MX1 (default on).
fn mx_gemv_ok(m: i64, k: i64, n: i64) -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let one = *E.get_or_init(|| std::env::var("DS41_GEMV_MX1").map_or(true, |v| v != "0"));
    moe_mx_on() && m <= super::kern::wide_rows() && (m >= 2 || one) && k % 64 == 0 && n % 8 == 0
}
/// DS41_MOE_MX=0: the BF16-MMA routed-expert kernels (shim/ds41_moe.cu) instead of the block-scaled MMA ones (ds41_mx.cu).
pub(super) fn moe_mx_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_MOE_MX").map_or(true, |v| v != "0")) }
/// DS41_MOE=0: the v0 per-expert loop instead of the fused routed-expert kernels (shim/ds41_moe.cu).
fn moe_fused() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_MOE").map_or(true, |v| v != "0")) }
/// DS41_OPS=0: the v0 libtorch RMSNorm / RoPE instead of shim/ds41_ops.cu.
fn ops_fused() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_OPS").map_or(true, |v| v != "0")) }
pub(super) fn ops_fused_pub() -> bool { ops_fused() }
fn rms_generic_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_RMS_GENERIC").is_ok()) }
pub(super) fn rmsn(x: &Tensor, w: &Tensor, eps: f64) -> Tensor {
    if ops_fused() && x.kind() == Kind::BFloat16 && w.kind() == Kind::BFloat16 { super::kern::rms_norm(x, w, eps) } else { rms_norm(x, w, eps) }
}
/// SPARK_ABLATE_CLAMP on a sublayer input z (docs/abliteration.md §3): the clamp runs on fp32 rows while the DS41 stream is
/// BF16, so an upcast copy is clamped and rounded back. `ln` is the site's norm weight (registered at load with its
/// layer and site); returns z itself when SPARK_ABLATE_CLAMP is unset (zero overhead for unablated runs).
pub(super) fn clamp_z(ln: &Tensor, z: Tensor) -> Tensor {
    let Some(c) = crate::ablate::clamp() else { return z };
    let z32 = z.to_kind(Kind::Float);
    c.apply_input(ln, &z32);
    z32.to_kind(z.kind())
}
/// The sublayer input z = rmsn(x, ln) (docs/abliteration.md §3): with the clamp fused into the ds41 rms_norm vec kernel's
/// fp32 registers (GLM FUSE=2 style: no fp32 round-trip, no extra kernel) when available, else the fp32-upcast +
/// row-kernel fallback above (STATS mode, FUSE < 2, non-vec shapes). `off` is the row base of these z's rows in the
/// pass (the encoder two-micro-batch path's count gate).
pub(super) fn site_z_off(ln: &Tensor, x: &Tensor, eps: f64, off: i64) -> Tensor {
    if let Some(c) = crate::ablate::clamp() {
        if let Some(a) = c.norm_args_off(ln, x.size()[0], off) {
            if ops_fused() && x.kind() == Kind::BFloat16 && ln.kind() == Kind::BFloat16 {
                if let Some(y) = super::kern::rms_norm_cl(x, ln, eps, &a) { return y; }
            }
        }
        return clamp_z(ln, rmsn(x, ln, eps));
    }
    rmsn(x, ln, eps)
}
pub(super) fn site_z(ln: &Tensor, x: &Tensor, eps: f64) -> Tensor { site_z_off(ln, x, eps, 0) }
/// Fused `site_z` + `act_quant_fp8` for decode/verify (`DS41_NORM_Q8`, L0 bit-identical): returns `(y_bf16, Some((xq, xs)))`.
pub(super) fn decode_norm_q8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_DECODE_NORM_Q8").map_or(true, |v| v != "0"))
}
pub(super) fn site_z_q8_opt(ln: &Tensor, x: &Tensor, eps: f64) -> (Tensor, Option<(Tensor, Tensor)>) {
    if decode_norm_q8_on()
        && ops_fused() && x.kind() == Kind::BFloat16 && ln.kind() == Kind::BFloat16 {
        let nr = x.size()[0];
        let res = if let Some(c) = crate::ablate::clamp() {
            c.norm_args_off(ln, nr, 0).and_then(|a| super::kern::rms_norm_cl_q8(x, ln, eps, Some(&a), nr, true))
        } else {
            super::kern::rms_norm_cl_q8(x, ln, eps, None, nr, true)
        };
        if let Some((Some(y), xq, xs)) = res { return (y, Some((xq, xs))); }
    }
    (site_z(ln, x, eps), None)
}
/// The clamp count gate's per-row counters (crate::ablate::Clamp::gate_counts), when the gate is on.
fn gate_cnt() -> Option<Tensor> { crate::ablate::clamp().and_then(|c| c.gate_counts()).map(|c| c.shallow_clone()) }

/// FP4 fake quantization: the fused kernel (DS41_OPS) for BF16 input, else ops::fp4_quant.
fn fp4q(x: &Tensor, block: i64, e4m3_scale: bool) -> Tensor {
    if ops_fused() && x.kind() == Kind::BFloat16 { super::kern::fp4_quant(x, block, e4m3_scale) } else { fp4_quant(x, block, e4m3_scale) }
}
/// `rot` of a tensor the caller owns (a fresh result, or a buffer rewritten every step): in place when fused.
pub(super) fn rot_mut(x: Tensor, r: &Rope, pos: &Tensor, rd: i64, inverse: bool) -> Tensor {
    if ops_fused() && x.kind() == Kind::BFloat16 && x.is_contiguous() { super::kern::rope_inplace(&x, pos, r.freqs(), rd, inverse); x } else { rot(&x, r, pos, rd, inverse) }
}
pub(super) fn rot(x: &Tensor, r: &Rope, pos: &Tensor, rd: i64, inverse: bool) -> Tensor {
    if ops_fused() && x.kind() == Kind::BFloat16 { super::kern::rope(x, pos, r.freqs(), rd, inverse) } else { rope(x, &r.at(pos), rd, inverse) }
}
/// DS41_HC=0: the v0 libtorch mHC ops instead of shim/ds41_hc.cu.
fn hc_fused() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_HC").map_or(true, |v| v != "0")) }
/// DS41_ATTN=0: the v0 libtorch sparse attention instead of shim/ds41_attn.cu.
pub(super) fn attn_fused() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ATTN").map_or(true, |v| v != "0")) }
/// DS41_KV_PACKED (L0, default on; 0 off): store compressed KV (`ckv`: 288 B/row, block=16 E4M3) and index keys
/// (`ikv`: 72 B/row, block=32 UE8M0) in physically packed FP4 Uint8 format (3.56x smaller KV pool & DRAM bandwidth,
/// bitwise identical on dequantize to BF16 FP4-rounded rows).
pub(super) fn kv_packed_env() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| ops_fused() && attn_fused() && std::env::var("DS41_KV_PACKED").map_or(true, |v| v != "0"))
}
/// DS41_ATTN_RAQ (L0, default on; 0 off): fuse inverse RoPE (rd=64) + act_quant32 into sparse_attn epilogue.
fn attn_raq_flag() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ATTN_RAQ").map_or(true, |v| v != "0")) }
fn gemv_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_GEMV").map_or(true, |v| v != "0")) }
/// DS41_WO_A_GROUPED (default on; 0 off): prefill wo_a in one grouped fp8_mm launch writing BF16 (bitwise the per-group
/// fp8_mm on contiguous copies, then bf16 and cat)
/// DS41_SP_END_SPARSE (default on; 0 off): the sequence-parallel encoder gathers hc_pre(h) and only the rows of h
/// ced_finish reads (encoder_sp_parts), not all of h.
fn sp_end_sparse() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_END_SPARSE").map_or(true, |v| v != "0")) }
fn sp_defer() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_DEFER").map_or(true, |v| v != "0")) }
/// DS41_SP_FRONT_PIPE (L0, default on; 0 off): lazily launch layer l-1's FFN reduce-scatters and interleave layer l's
/// fronts with attention(b), so each rs[b+1] overlaps with attention(b) (~2.3 ms) instead of stalling fronts on comm.
fn sp_front_pipe() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SP_FRONT_PIPE").map_or(true, |v| v != "0")) }
/// DS41_PF_SLICE (L0, default 0; 2 or 4): slice `parts[0]` of `encoder_sp_parts` into S row slices so
/// `rs[0, s] -> front[0, s] -> ag(front[0, s])` pipelines on Stream 7 / Stream 13 instead of serializing part 0
/// at every encoder layer boundary (plus Engram `sp_engram_kv` pre-launch ahead of `rs[0]`).
pub(super) fn pf_slice() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("DS41_PF_SLICE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) {
        2 => 2,
        4 => 4,
        _ => 0,
    })
}
/// DS41_PF_PIPE_OPT (L0, default 0; 1 on): enable P2 (defer `AttnPend::Rs` behind `ag(front[b+1])`),
/// P3 (prioritize tiny `FfnQ8` router `ag(top, wts)` ahead of 10 MiB `(xq, xs)`), P4 (Layer 19 fused
/// `hc_post_pre` + async `sp_end_sparse`), and P5 (`attn.indexer` async Int32 `SpPending::ag` overlapped with `wq_b/rope/kv`).
pub(super) fn pf_pipe_opt() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_PIPE_OPT").is_ok_and(|v| v == "1"))
}
/// DS41_PF_IDX_ASYNC (L0, defaults to `pf_pipe_opt()`): fine-grained override for P5 async Int32 `indexer` all-gather.
pub(super) fn pf_idx_async_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_IDX_ASYNC").ok().map_or_else(pf_pipe_opt, |v| v == "1"))
}
/// DS41_PF_WOA_MX (L1, default 0; 1 on): wo_a of the sequence-parallel encoder (> 64 rows) on the block-scaled FP8 MMA,
/// fed by the MXFP8 operands sparse_attn emits. Only encoder_sp_parts: decode, verify and the decoder replay keep their kernels.
pub(super) fn pf_woa_mx() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_WOA_MX").is_ok_and(|v| v == "1"))
}
/// DS41_PF_HC_FUSE (L1 through the slices it implies, default 0; 1 on): hc_post + hc_pre + the next mixes' partial sums in
/// one kernel at the encoder's layer-internal boundaries (kern::hc_boundary).
pub(super) fn pf_hc_fuse() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_HC_FUSE").is_ok_and(|v| v == "1"))
}
/// DS41_PF_HC_S8 (L1 above 1728 rows, default 0; read by shim/ds41_hc.cu): 8 K slices in the mixes' partial sums.
pub(super) fn pf_hc_s8() -> bool { pf_hc_fuse() || std::env::var("DS41_PF_HC_S8").is_ok_and(|v| v == "1") }
/// DS41_PF_SH_Q8 (L0, default 0; 1 on): shared expert prefill SwiGLU emits FP8 directly into fp8_gemm_mx_q_into.
pub(super) fn pf_sh_q8() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_SH_Q8").is_ok_and(|v| v == "1"))
}
/// DS41_PF_SH_B16 (L1, default on; 0 off): shared expert w2 writes BF16 ys into fused rs_comb (1.8x faster w2 + 2x less DRAM).
pub(super) fn pf_sh_b16() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PF_SH_B16").map_or(true, |v| v != "0"))
}
// Sparse CED hand-off: h contains only rows whose absolute positions are in 'rows'.
// z=None means the ratio-one decoder source was committed by its row owners.
struct CedSp {
    z: Option<Tensor>,
    rows: Vec<i64>,
    side: Option<ced_stream::Side>,
}

// The communication alignment must not extend a source view into another
// owner's rows or beyond the count buffer. Only aligned full pieces can
// alias the gate until the synchronous gather returns.
fn ced_send_counts(cnt: &Tensor, at: i64, nr: i64, l: i64) -> Tensor {
    let l4 = (l + 3) / 4 * 4;
    if nr == l4 {
        let own = cnt.narrow(0, at, nr);
        return if own.data_ptr() as usize % 16 == 0 { own } else { own.copy() };
    }
    let buf = Tensor::zeros([l4], (Kind::Int, cnt.device()));
    if nr > 0 { let _ = buf.narrow(0, 0, nr).copy_(&cnt.narrow(0, at, nr)); }
    buf
}

fn ced_send() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("DS41_CED_SEND").ok().and_then(|s| s.parse().ok()).unwrap_or(2))
}

// The old tail is used only for a window crossing the chunk boundary. Each snapshot
// owns its storage so a short checkpoint cannot retain a whole group or alias replay.
fn ced_window(x: &Tensor, rows: &[i64], old: Option<&Tensor>, start: i64, p: i64, w: i64) -> Tensor {
    let take = (p - start).min(w);
    let end = if rows.is_empty() || take == 0 { p - start } else {
        let i = rows.partition_point(|&r| r < p);
        assert!(i >= take as usize && rows[i - take as usize] == p - take && rows[i-1] == p-1);
        i as i64
    };
    let new = x.narrow(0, end - take, take);
    if let Some(t) = old.filter(|_| take < w) {
        let n = t.size()[0].min(w - take);
        return Tensor::cat(&[t.narrow(0, t.size()[0] - n, n), new], 0);
    }
    new.copy()
}

mod toa;
#[cfg(test)]
mod woa_storage_tests {
    use super::{Device, Fp8W, Kind, Tensor};

    #[test]
    fn dense_projection_keeps_nested_views_and_scale_rows() {
        let k = 128;
        let group = 64;
        let opts = (Kind::Uint8, Device::Cpu);
        for parts in [&[4, 4][..], &[3, 3, 2]] {
            let owner = Fp8W {
                w: Tensor::zeros([group * 8, k], opts),
                s: Tensor::zeros([group / 32 * 8, k / 32], opts),
                fp4: None,
                c7: None,
            };
            let raw = owner.w.data_ptr() as usize;
            let scales = owner.s.data_ptr() as usize;
            let mut offset = 0;
            let mut slices = Vec::new();
            for &count in parts {
                let local = owner.rows(offset, count * group);
                assert!(local.prefill_weight().is_none());
                for i in 0..count {
                    slices.push(local.rows(i * group, group));
                }
                offset += count * group;
            }
            drop(owner);
            assert_eq!(slices.len(), 8);
            for (i, w) in slices.iter().enumerate() {
                assert_eq!(w.shape(), (group, k));
                assert_eq!(w.s.size(), [group / 32, k / 32]);
                let bytes = i * (group * k) as usize;
                assert_eq!(w.original().data_ptr() as usize, raw + bytes);
                assert_eq!(w.s.data_ptr() as usize, scales + bytes / 1024);
            }
        }
    }
}
mod ced_gather;
mod ced_runs;
mod ced_stream;
mod embed_dict;
mod embed_unique;
mod embed_pages;
mod embed_first;
mod engram_pipe;
pub(crate) mod fixed;

pub(super) type SpPart = (i64, i64, i64, i64, i64);

// The projection runs on the padded local rows p.2, even with clamping.
// Preserve the original projection on any part eligible for direct replay
// (65..=128 rows) or the GEMV family. This predicate agrees on all ranks.
fn reuse_qakv_fronts(parts: &[SpPart]) -> bool {
    parts.len() > 1 && parts.iter().all(|p| p.2 > 128)
}

/// Keep padding in the final slice only. All ranks select the same fallback.
fn pf_slice_part0(p: SpPart, world: i64, rank: i64, req: usize) -> Vec<SpPart> {
    if world <= 1 || !matches!(req, 2 | 4) { return vec![p]; }
    let rows = (p.1 + world - 1) / world;
    let local = if req == 2 { (rows + 1) / 2 } else { rows / 4 };
    if local <= 64 || rows - local * (req as i64 - 1) <= 64 { return vec![p]; }
    (0..req).map(|i| {
        let off = i as i64 * local * world;
        let n = if i + 1 == req { p.1 - off } else { local * world };
        let l = (n + world - 1) / world;
        let lo = rank * l;
        (p.0 + off, n, l, lo, (n - lo).clamp(0, l))
    }).collect()
}

fn moe_rs_comb() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_MOE_RS_COMB").map_or(true, |v| v != "0")) }
fn wo_a_grouped() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_WO_A_GROUPED").map_or(true, |v| v != "0")) }
/// DS41_WOA_Q8 (L0, default on; 0 off): emit MXFP8 (oa_q, oa_s) directly from wo_a fp8_mm_v2 into wo_b.mm_bf16_q.
fn wo_a_q8_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_WOA_Q8").map_or(true, |v| v != "0") && std::env::var("DS41_WOA_V2").map_or(true, |v| v != "0")) }
/// DS41_SP_WOA_EXCH (L0, default on; 0 off): SP encoder exchanges narrow MXFP8 wo_a outputs via all-to-all and projects all 3 wo_b shards locally on L=T/3 rows.
fn sp_woa_exch_on(world: usize) -> bool { static E: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new(); E.get_or_init(|| std::env::var("DS41_SP_WOA_EXCH").ok().map(|v| v != "0")).unwrap_or(world == 3) }
/// DS41_PF_TOA (L0/L1, Token-Owner 64-Head Encoder Attention): replicate encoder wq_b/wo_a/wo_b/sink so each rank attends all 64 heads on its own L=T/world tokens (zero q_a AG, zero wo_a A2A, zero indexer AG, zero 3/3/2 imbalance).
fn pf_toa_on(world: usize) -> bool { static E: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new(); E.get_or_init(|| std::env::var("DS41_PF_TOA").ok().map(|v| v != "0")).unwrap_or(world == 3) }
/// A BF16 matrix [n, k] (n, k multiples of 32) as FP8 E4M3 with one UE8M0 scale per 32 x 32 block (the checkpoint's
/// FP8 layout): scale 2^ceil(log2(amax / 448)) per block.
pub(super) fn quant_fp8_blocks(w: &Tensor) -> Fp8W {
    let _g = crate::rtorch::no_grad_guard();
    let (n, k) = (w.size()[0], w.size()[1]);
    assert!(n % 32 == 0 && k % 32 == 0, "quant_fp8_blocks [{n} x {k}]");
    let wf = w.to_kind(Kind::Float).view([n / 32, 32, k / 32, 32]);
    let amax = wf.abs().amax([1i64, 3].as_slice(), true).clamp_min(1e-30);
    let e = ops::log2_ceil(&(amax * (1.0 / 448.0)));
    let q = (&wf / ops::pow2(&e)).clamp(-448.0, 448.0).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8).view([n, k]).contiguous();
    let s = (e + 127).clamp(0, 254).to_kind(Kind::Uint8).view([n / 32, k / 32]).contiguous();
    Fp8W { w: q, s, fp4: None, c7: None }
}
impl Fp8W {
    pub fn k(&self) -> i64 { self.c7.as_ref().map_or_else(|| self.w.size()[1], |q| q.k) }
    pub fn n(&self) -> i64 {
        if let Some(c) = &self.c7 { return c.n; }
        self.fp4.as_ref().map_or_else(|| self.w.size()[0], |q| q.n)
    }
    fn shape(&self) -> (i64, i64) { (self.n(), self.k()) }
    // Only a small decode projection uses the coded operand. An unshared
    // projection may keep this as its only representation after loading.
    // Other consumers obtain the identical original bytes on their stream.
    fn original(&self) -> Tensor {
        if self.w.numel() != 0 { return self.w.shallow_clone(); }
        self.c7.as_ref().expect("missing FP8 source").expand()
    }
    // A compressed full projection and its decode views refer to one
    // allocation. A failed full encode leaves every view untouched.
    fn share_code(&mut self, full: &Self, start: i64) {
        if let Some(c) = &full.c7 {
            let n = self.n();
            assert_eq!(self.k(), full.k());
            let view = c.rows(start, n);
            if std::env::var("DS41_C7_AUDIT").as_deref() == Ok("1") {
                // Loading only. Compare the actual old view, including any
                // padding, before allowing the owner to be released.
                assert!(view.expand().equal(&self.w), "DS41 C7 slice mismatch at {start}+{n}");
            }
            self.c7 = Some(view);
            self.w = Tensor::empty([0], (Kind::Uint8, self.w.device()));
        }
    }
    // Expand at most once per encoder layer, outside the micro-batch
    // loop. Use the existing linear dispatch and cuBLASLt plans.
    fn prefill_weight(&self) -> Option<Self> {
        (self.w.numel() == 0 && self.c7.is_some()).then(|| Self {
            w: self.original(), s: self.s.shallow_clone(), c7: None, fp4: None,
        })
    }
    // Preserve the quantizer and output type of the full-K GEMM path.
    // A replay can stream dictionary tiles directly into the tensor core.
    fn full_mx(&self, x: &Tensor, scales: Option<&Tensor>, b16: bool) -> Tensor {
        if let Some(c) = self.c7.as_ref().filter(|c| c.replay_ok(x.size()[0])) {
            if let Some(s) = scales {
                return c.replay(x, s, &self.s, b16);
            }
            let (q, s) = super::kern::act_quant_fp8(x);
            return c.replay(&q, &s, &self.s, b16);
        }
        let w = self.original();
        match (scales, b16) {
            (Some(s), true) => super::kern::fp8_gemm_mx_q_bf16(x, s, &w, &self.s),
            (Some(s), false) => super::kern::fp8_gemm_mx_q(x, s, &w, &self.s),
            (None, true) => super::kern::fp8_gemm_mx_bf16(x, &w, &self.s),
            (None, false) => super::kern::fp8_gemm_mx(x, &w, &self.s),
        }
    }
    fn mx_q(&self, q: &Tensor, s: &Tensor, b16: bool, dst: Option<&Tensor>) -> Tensor {
        if let Some(c) = &self.c7 { return c.mm_q_to(q,s,&self.s,b16,0,dst); }
        super::kern::fp8_gemv_mx_q(q,s,&self.w,&self.s,b16)
    }
    fn mx(&self, x: &Tensor, b16: bool, dst: Option<&Tensor>) -> Tensor {
        if let Some(c) = &self.c7 {
            let (q,s) = super::kern::act_quant_fp8(&x.to_kind(Kind::BFloat16).contiguous());
            return c.mm_q_to(&q,&s,&self.s,b16,0,dst);
        }
        if b16 { super::kern::fp8_gemv_mx_bf16(x,&self.w,&self.s) }
        else { super::kern::fp8_gemv_mx(x,&self.w,&self.s) }
    }
    fn grouped_mx_q(&self, q: &Tensor, s: &Tensor, rpg: i64) -> Option<(Tensor,Tensor)> {
        if let Some(c) = &self.c7 {
            return super::kern::f32_to_act_quant_fp8(&c.mm_q(q,s,&self.s,false,rpg));
        }
        super::kern::fp8_gemv_mx_grouped_from_q8(q,s,&self.w,&self.s,rpg)
    }
    /// Convert this weight in place to packed MXFP4 (E2M1 + UE8M0 per 32) for L2 draft layers, dropping FP8 storage.
    /// Returns bytes saved (`> 0`) if converted.
    pub(super) fn quantize_fp4(&mut self) -> i64 {
        if self.c7.is_some() || self.fp4.is_some() || self.w.dim() != 2 { return 0; }
        let (n, k) = (self.w.size()[0], self.w.size()[1]);
        if n % 8 != 0 || k % 128 != 0 || !self.w.device().is_cuda() { return 0; }
        let old_bytes = self.w.numel() as i64 + self.s.numel() as i64;
        let q4 = Mxfp4W::from_fp8(&self.w, &self.s);
        let new_bytes = q4.w.numel() as i64 + q4.s.numel() as i64;
        let dev = self.w.device();
        self.w = Tensor::empty([0], (Kind::Uint8, dev));
        self.s = Tensor::empty([0], (Kind::Uint8, dev));
        self.fp4 = Some(q4);
        old_bytes - new_bytes
    }
    fn dequant(&self) -> Tensor { dequant_fp8(&self.original().view_dtype(Kind::Float8e4m3fn), &self.s) }
    /// x [.., k] -> BF16 [.., n] (FP32 accumulation, one rounding), like the official FP8 Linear.
    pub fn mm(&self, x: &Tensor) -> Tensor {
        self.mm_to(x, None)
    }
    fn mm_to(&self, x: &Tensor, dst: Option<&Tensor>) -> Tensor {
        let mut shape = x.size();
        let k = *shape.last().unwrap();
        let x2 = x.reshape([-1, k]).to_kind(Kind::BFloat16);
        let m = x2.size()[0];
        if let Some(q4) = &self.fp4 {
            let y = super::kern::mxfp4_gemv_mx_bf16(&x2, &q4.w, &q4.s, q4.n, q4.k);
            *shape.last_mut().unwrap() = q4.n;
            return y.reshape(shape.as_slice());
        }
        // the MMA paths quantize inside (E4M3 bytes); the others take the BF16 act_quant
        let xq = || super::kern::act_quant(&x2);
        let y = if !gemv_on() { xq().matmul(&self.dequant().tr()) }
                else if mx_gemv_ok(m, k, self.n()) { self.mx(&x2,true, dst) }
                else if m <= 8 { bf16(super::kern::fp8_gemv(&xq(), &self.original(), &self.s)) }
                else if m > 64 && moe_mx_on() && k % 64 == 0 { self.full_mx(&x2, None, true) }
                else { bf16(super::kern::fp8_mm(&xq(), &self.original(), &self.s)) };
        *shape.last_mut().unwrap() = self.n();
        y.reshape(shape.as_slice())
    }
    /// Rows [r0, r0 + n) (multiples of 32) as a view.
    pub fn rows(&self, r0: i64, n: i64) -> Fp8W { Fp8W { w: self.original().narrow(0, r0, n), s: self.s.narrow(0, r0 / 32, n / 32), fp4: None, c7: None } }
    /// x [m, k] BF16 (not quantized: products with the FP8 weight are exact either way) -> FP32 [m, n].
    pub fn mm_raw(&self, x: &Tensor) -> Tensor {
        let x = x.to_kind(Kind::BFloat16).contiguous();
        if gemv_on() && x.size()[0] <= 8 { super::kern::fp8_gemv(&x, &self.original(), &self.s) }
        else if gemv_on() { super::kern::fp8_mm(&x, &self.original(), &self.s) }
        else { x.to_kind(Kind::Float).matmul(&self.dequant().to_kind(Kind::Float).tr()) }
    }
    /// `mm_f32` of the act_quant operands (xq E4M3 bytes [m, k], xs UE8M0 bytes [m, k / 32]) when mm_f32 would take the
    /// block-scaled MMA GEMM for this shape (which quantizes its BF16 input into exactly these), else None.
    pub fn mm_f32_q(&self, xq: &Tensor, xs: &Tensor) -> Option<Tensor> {
        if self.fp4.is_some() || !gemv_on() { return None; }
        let (m, k) = (xq.size()[0], xq.size()[1]);
        if mx_gemv_ok(m, k, self.n()) {
            return Some(self.mx_q(xq,xs,false, None));
        }
        (m > 64 && moe_mx_on() && k % 64 == 0)
            .then(|| self.full_mx(xq, Some(xs), false))
    }
    /// True iff `mm_bf16_q` will accept pre-quantized MXFP8 input `[m, k]` directly without falling back to BF16.
    pub fn mm_bf16_q_ok(&self, m: i64, k: i64) -> bool {
        if !gemv_on() || m < 1 { return false; }
        if let Some(q4) = &self.fp4 {
            return k == q4.k && (q4.k & 127) == 0 && (q4.n & 7) == 0;
        }
        mx_gemv_ok(m, k, self.n()) || (m > 64 && moe_mx_on() && k % 64 == 0)
    }
    /// `mm_f32_q` rounded to BF16 in the GEMM's epilogue (bitwise bf16(mm_f32_q)): no FP32 rows written and read back.
    pub fn mm_bf16_q(&self, xq: &Tensor, xs: &Tensor) -> Option<Tensor> {
        self.mm_bf16_q_to(xq, xs, None)
    }
    fn mm_bf16_q_to(&self, xq: &Tensor, xs: &Tensor, dst: Option<&Tensor>) -> Option<Tensor> {
        if !gemv_on() { return None; }
        let (m, k) = (xq.size()[0], xq.size()[1]);
        if let Some(q4) = &self.fp4 {
            if m >= 1 && k == q4.k && (q4.k & 127) == 0 && (q4.n & 7) == 0 {
                if m <= 32 {
                    return Some(super::kern::mxfp4_gemv_mx_q(xq, xs, &q4.w, &q4.s, q4.n, q4.k, true));
                }
                let mut parts = Vec::with_capacity(((m + 31) / 32) as usize);
                let mut off = 0i64;
                while off < m {
                    let len = (m - off).min(32);
                    parts.push(super::kern::mxfp4_gemv_mx_q(&xq.narrow(0, off, len), &xs.narrow(0, off, len), &q4.w, &q4.s, q4.n, q4.k, true));
                    off += len;
                }
                return Some(Tensor::cat(&parts, 0));
            }
            return None;
        }
        if mx_gemv_ok(m, k, self.n()) {
            return Some(self.mx_q(xq,xs,true, dst));
        }
        (m > 64 && moe_mx_on() && k % 64 == 0)
            .then(|| self.full_mx(xq, Some(xs), true))
    }
    /// x [m, k] BF16 -> act_quant(x) . W^T FP32 [m, n] (no output rounding: TP partial sums). The MMA paths quantize
    /// inside; act_quant is idempotent, so an already quantized x gives the same result.
    pub fn mm_f32(&self, x: &Tensor) -> Tensor {
        if let Some(q4) = &self.fp4 {
            return super::kern::mxfp4_gemv_mx(x, &q4.w, &q4.s, q4.n, q4.k);
        }
        let (m, k) = (x.size()[0], x.size()[1]);
        let xq = || super::kern::act_quant(x);
        if gemv_on() && mx_gemv_ok(m, k, self.n()) { self.mx(x,false, None) }
        else if gemv_on() && m <= 8 { super::kern::fp8_gemv(&xq(), &self.original(), &self.s) }
        else if gemv_on() && m > 64 && moe_mx_on() && k % 64 == 0 { self.full_mx(x, None, false) }
        else if gemv_on() { super::kern::fp8_mm(&xq(), &self.original(), &self.s) }
        else { xq().to_kind(Kind::Float).matmul(&self.dequant().to_kind(Kind::Float).tr()) }
    }
}

/// wkv / wgate of a ratio > 1 compressor are FP32 in the checkpoint but BF16 values (checked at load): then w2 holds
/// both as one BF16 [2 head_dim, dim] weight (wkv / wgate are views of it), read by the BF16 GEMV for decode rows (x
/// is BF16, so BF16 x BF16 products with FP32 sums are the official FP32 matmul's products; a quarter of the bytes).
pub struct Compressor { g12: Option<super::kern::g12::Projection>, wkv: Tensor, wgate: Option<Tensor>, norm: Tensor, w2: Option<Tensor> }
pub struct Indexer { g12: Option<super::kern::g12::Projection>, wq_b: Fp8W, weights_proj: Tensor, wk: Option<Tensor>, k_norm: Option<Tensor> }
pub struct ToaEnc { wq_b: Fp8W, wo_a: Fp8W, wo_b: toa::Output, sink: Tensor }
pub struct Attn {
    /// wq_a and wkv stacked (they share the input; one GEMV), and views of the two
    pub(super) qakv: Fp8W,
    /// DS41_QAKV_SPLIT: this rank's equal share of qakv's 32-row blocks (rows padded with zeros to world x share), for
    /// decode-sized calls: each rank projects its share and the shares are all-gathered (`attn_qakv`)
    qakv_mine: Option<Fp8W>,
    // Load-time owner of the existing padded allocation. The unpadded
    // projection alone omits 32 rows in the three-way 1214 split.
    qakv_source: Option<Box<Fp8W>>,
    pub(super) wq_a: Fp8W, pub(super) q_norm: Tensor, pub(super) wq_b: Fp8W, pub(super) wkv: Fp8W, pub(super) kv_norm: Tensor, pub(super) sink: Tensor,
    wo_a: Fp8W,    // [local groups * o_lora, heads_per_group * head_dim] FP8 (dequantized: the official BF16 weight)
    wo_b: Fp8W,    // [dim, local groups * o_lora]
    wo_b_peers: Option<Vec<Fp8W>>, // encoder layers: all ranks' wo_b shards for narrow MXFP8 wo_a exchange
    toa: Option<ToaEnc>,           // DS41_PF_TOA: full 64-head encoder wq_b/wo_a/wo_b/sink
    comp: Option<Compressor>, idx: Option<Indexer>, pub(super) rope: Rope,
}
/// Routed experts of one layer, this rank's intermediate slice, MXFP4 (Uint8) in the checkpoint layout (v0 path), and
/// the fused kernel's tile layout (`packed`, made at load; the checkpoint copy is then dropped unless DS41_MOE=0).
pub struct Experts { w1: Tensor, w1s: Tensor, w3: Tensor, w3s: Tensor, w2: Tensor, w2s: Tensor, packed: Option<[Tensor; 6]> }
/// Shared expert: w1 and w3 stacked (one GEMV over the same input) and views of them.
pub struct Mlp { w13: Fp8W, w1: Fp8W, w3: Fp8W, w2: Fp8W }
pub struct Moe { g12: Option<super::kern::g12::Projection>, pub(super) gate: Tensor, bias: Tensor, bias_vl: Option<Tensor>, experts: Experts, shared: Mlp, topk: i64, layer_id: Option<usize> }
/// wkv: this rank's 32-row blocks of the output rows (decode: each rank reads its share), a view of `full` (the whole
/// matrix, kept for the sequence-parallel prefill: each rank projects its own rows over every output, no collective).
pub struct Engram { wkv: Fp8W, row0: i64, qk: Tensor, full: Fp8W }
pub struct Hc { pub(super) attn_fn: Tensor, pub(super) attn_base: Tensor, pub(super) attn_scale: Tensor, pub(super) ffn_fn: Tensor, pub(super) ffn_base: Tensor, pub(super) ffn_scale: Tensor }
pub struct Layer { pub id: usize, pub(super) attn_norm: Tensor, pub(super) ffn_norm: Tensor, pub(super) hc: Hc, pub(super) attn: Attn, pub(super) moe: Moe, pub(super) engram: Option<Engram> }

pub struct PredMlp {
    pub(super) w1: Tensor, // [H, dim] BF16
    pub(super) b1: Tensor, // [H] Float
    pub(super) w2: Tensor, // [n_experts, H] BF16
    pub(super) b2: Tensor, // [n_experts] Float
    pub(super) alpha: f64, // pretrained router skip weight
}

pub struct Model {
    pub c: Cfg,
    pub sp: Split,
    pub ck: Checkpoint,
    /// The original checkpoint (engram tables are read from it row by row).
    pub tables: Checkpoint,
    pub dev: Device,
    pub(super) embed: Tensor,          // [v1-v0, dim] BF16, this rank's vocabulary rows
    pub(super) head: Tensor,           // [v1-v0, dim] BF16 (used in FP32)
    pub(super) norm: Tensor,
    pub layers: Vec<Layer>,
    pub hash: Option<engram::Hash>,
    engram_plans: std::cell::RefCell<engram::spans::Plans>,
    fp4: Tensor,
    /// Captured single-token decode step (DS41_GRAPH, default on), built on the first decode.
    graph: std::cell::RefCell<HashMap<Vec<usize>, DecodeGraph>>,
    /// Use counter of the row graphs (least recently used ones are dropped beyond DS41_GRAPH_MAX).
    graph_clock: std::cell::Cell<u64>,
    /// DSpark draft stages (DS41_MTP=1).
    pub mtp: Option<super::spec::Mtp>,
    /// The DSpark drafts' copy of this rank's head rows in FP8 (32 x 32 blocks, UE8M0 scales; DS41_DRAFT_HEAD_FP8,
    /// default on): half the bytes per draft call; the verify keeps the BF16 head, so the output is unchanged
    pub(super) head8: Option<Fp8W>,
    /// Optional L2 MXFP4 copy of this rank's draft head (DS41_DRAFT_HEAD_FP4=1): 149 MB vs 280 MB FP8.
    pub(super) head4: Option<Mxfp4W>,
    /// Standalone bit-exact C12 coding of `head` (lets serving drop the dead 441-662 MB BF16 `head` copy).
    pub(super) head_c12: Option<super::kern::C12Weight>,
    /// Optional L0 Per-row FP8 Tensor Core certified coarse verify head (DS41_VERIFY_HEAD_COARSE, default on): 221 MB vs 331 MB C12.
    pub(super) head_c6: Option<super::kern::HeadC6>,
    pub(super) head_ws: std::cell::RefCell<Option<super::kern::HeadCoarseWs>>,
    /// The last forward's DSpark target hidden rows (mean over the hc copies of the attention input of the target
    /// layers, concatenated) for its last min(window, T) positions, when the MTP stages are loaded.
    pub last_hidden: std::cell::RefCell<Option<Tensor>>,
    /// Debug (ds41-dspark-golden): when Some, mtp_draft appends the full draft logits of every draft step.
    pub draft_debug: std::cell::RefCell<Option<Vec<Tensor>>>,
    /// the last draft's per-step distributions' logits, every vocabulary column ([block, B, vocab] FP32, every rank):
    /// set by mtp_draft when a sequence samples (T > 0) under DS41_SPEC_RS, read by rs_tokens
    pub draft_q: std::cell::RefCell<Option<Tensor>>,
    pub(super) mtp_graphs: std::cell::RefCell<HashMap<usize, super::spec::MtpGraph>>,
    pub(super) mtp_chain2_graphs: std::cell::RefCell<HashMap<(usize, usize), super::spec::MtpGraph>>,
    /// Global GPU expert cache + O_DIRECT NVMe streaming coordinator (`DS41_EXPERT_CACHE=1`).
    pub expert_cache: Option<super::expert_cache::ExpertCache>,
    /// Optional offline-trained cross-layer MLP expert predictors (`DS41_EXPERT_PREDICTOR=<dir>`).
    pub pred_mlps: Vec<Option<PredMlp>>,
    pub(super) ahead: Option<super::ahead::Guide>,
    pub(super) bridge: Option<super::bridge::Bridge>,
}

// Decode of one token for each of B sequences as CUDA graphs (one set per B): per layer S1 (Engram mix, mHC mix/pre, norm, Q / window KV projections) and
// S3 (output projection + rank sum, mHC post/mix/pre, MoE + rank sum, mHC post), and the final norm + logits. The
// shape-dynamic middle (compressor, indexer, pool, sparse attention; attn_mid) runs eagerly between S1 and S3 and
// writes its output into a fixed buffer; it runs per sequence on that sequence's row. The graphs touch no sequence
// state, so they serve any sequences.
thread_local! {
    /// Engram rows of later engram layers being gathered in the background for the current prefill chunk (by layer).
    static ENGRAM_PENDING: std::cell::RefCell<HashMap<usize, super::engram::AsyncGather>> = std::cell::RefCell::new(HashMap::new());
}
thread_local! {
    /// The image rows among the rows the backbone layers currently run (bool [rows] on the device; None: no image row):
    /// their MoE gates take `bias_vl` and the engram leaves them unchanged (official `token_types >= 0`).
    static VL: std::cell::RefCell<Option<Tensor>> = const { std::cell::RefCell::new(None) };
}
/// Sets the image-row mask for the layers about to run; cleared when the guard drops.
struct VlGuard;
impl Drop for VlGuard { fn drop(&mut self) { VL.with(|v| *v.borrow_mut() = None); } }
fn vl_set(mask: Option<Tensor>) -> VlGuard { VL.with(|v| *v.borrow_mut() = mask); VlGuard }
fn vl_route_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_VL_ROUTE").map_or(true, |v| v != "0"))
}
/// Rows [off, off + n) of the image-row mask, None without image rows. `exact`: only when the mask has n rows.
fn vl_rows(off: i64, n: i64, exact: bool) -> Option<Tensor> {
    VL.with(|v| v.borrow().as_ref().filter(|m| if exact { m.size()[0] == n } else { m.size()[0] >= off + n }).map(|m| m.narrow(0, off, n)))
}
/// Engram rows of a chunk: BF16, or the act_quant operands of its projection (E4M3 bytes [T, K], UE8M0 bytes [T, K / 32]).
pub(super) enum ERows { Bf16(Tensor), Q(Tensor, Tensor) }
impl ERows {
    fn refresh(&mut self, layer: usize, matches: impl FnOnce(&[i64]) -> bool, get: impl FnOnce() -> ERows) {
        if let Self::Q(q, s) = self {
            let job = ENGRAM_PENDING.with(|p| p.borrow_mut().remove(&layer));
            if let Some(job) = job {
                let (ids, host) = job.join().expect("engram gather thread");
                if matches(&ids) && host.nbytes() == q.numel() {
                    let (w, scale) = host.expand();
                    if scale.len() == s.numel() { return engram::upload_q_into(w, scale, q, s); }
                }
            }
        }
        match (self, get()) {
            (Self::Bf16(dst), Self::Bf16(x)) => dst.copy_(&x),
            (Self::Q(q, s), Self::Q(xq, xs)) => { q.copy_(&xq); s.copy_(&xs); }
            _ => panic!("engram graph input representation changed"),
        }
    }
    fn narrow(&self, r0: i64, n: i64) -> ERows {
        match self { ERows::Bf16(r) => ERows::Bf16(r.narrow(0, r0, n)), ERows::Q(q, s) => ERows::Q(q.narrow(0, r0, n), s.narrow(0, r0, n)) }
    }
}
/// DS41_ENGRAM_Q=0: prefill dequantizes the engram rows to BF16 first (the GEMM quantizes them again).
fn engram_q_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ENGRAM_Q").map_or(true, |v| v != "0")) }

/// The engram leaves image rows unchanged (its gate is shut there): `out` with those rows of `h` put back.
fn engram_skip_images(h: &Tensor, out: Tensor, off: i64) -> Tensor {
    match vl_rows(off, h.size()[0], false) { Some(m) => h.where_self(&m.view([-1, 1, 1]), &out), None => out }
}
/// DS41_SHARED_PAR (default on): in decode / verify the shared expert runs on a parallel stream beside the routed ones.
fn shared_par() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SHARED_PAR").map_or(true, |v| v != "0")) }
/// DS41_OVERLAP_ROWS (512; 0 off): prefill chunks of at least twice this many rows run the encoder as two
/// micro-batches with the all-reduces overlapped (Model::encoder_two_batch).
/// DS41_ENGRAM_ASYNC_MIN (default 256 = the behaviour before it): prompt chunks of at least this many rows gather their
/// engram rows in the background (serve's first-chunk prefetch, prefill_ced_one's per-layer gathers). Chunks of 256
/// rows and more always did; lower values add the shorter ones (the same bytes, uploaded the same way).
pub fn engram_async_min() -> i64 { static E: std::sync::OnceLock<i64> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ENGRAM_ASYNC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(1)) }
fn overlap_rows() -> i64 { static E: std::sync::OnceLock<i64> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_OVERLAP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(512)) }
/// DS41_CED_SUB (4096; 0 off): prefill_ced runs longer pieces as sub-chunks of this many tokens (the serving chunk can
/// then be a multiple: DS41_PREFILL_CHUNK); DS41_CED_PAIR=0: the sub-chunks one by one (no shared MoE call).
fn ced_sub() -> usize { static E: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_CED_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)) }
fn pair_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_CED_PAIR").map_or(true, |v| v != "0")) }
/// DS41_CED_GROUP (4 when DS41_CED_PAIR != 0; 1 off): max consecutive sub-chunks grouped in prefill_ced_group
/// (4 x 4096 = 16384 tokens: 8 overlapped 2048-row micro-batches, one routed-expert weight pass per 16K).
fn ced_group() -> usize {
    static E: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *E.get_or_init(|| if !pair_on() { 1 } else { std::env::var("DS41_CED_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(1) })
}
/// DS41_CED (default on): prompts prefill through Model::prefill_ced (decoder over the last window only).
pub fn ced_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_CED").map_or(true, |v| v != "0")) }
/// DS41_DEBUG_ROWS=1: the row graphs record row 0 of every layer's S1 outputs, middle output and layer output
/// (take_rows_debug), to find where two row signatures diverge.
fn debug_rows() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_DEBUG_ROWS").is_ok_and(|v| v == "1" || v == "2")) }
/// Record all rows for the offline verification probe.
pub(super) fn debug_rows_all() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_DEBUG_ROWS").is_ok_and(|v| v == "2")) }
thread_local! { static ROWS_DBG: std::cell::RefCell<Vec<(String, Tensor)>> = const { std::cell::RefCell::new(Vec::new()) }; }
impl Model {
    // A TP2 cold split bypasses the ordinary s3b output buffer. Only the
    // tensor actually fed to hc_post can be compared on these replays.
    fn rows_dbg(&self, i: usize, mid: &[Tensor; 4], o: &Tensor, h: &[Tensor; 5], split: Option<&Tensor>) {
        if !debug_rows() { return; }
        let output = if o.numel() == 0 && self.fuse_arn_hc(mid[2].size()[0]) { "y_local" } else { "y" };
        ROWS_DBG.with(|d| {
            let mut d = d.borrow_mut();
            for (nm, t) in [("x", &mid[0]), ("qr", &mid[1]), ("q", &mid[2]), ("kv", &mid[3]), ("o", o), (output, &h[0]), ("h2", &h[1]), ("x2", &h[2]), ("moe", split.unwrap_or(&h[3])), ("h", &h[4])] {
                // A fused projection never materializes a dense O tensor.
                if t.numel() == 0 { continue; }
                if debug_rows_all() { d.push((format!("L{i}.{nm}*"), t.to_device(Device::Cpu))); continue; }
                d.push((format!("L{i}.{nm}"), t.narrow(0, 0, 1).to_kind(Kind::Float).to_device(Device::Cpu)));
                d.push((format!("L{i}.{nm}#last"), t.narrow(0, t.size()[0] - 1, 1).to_kind(Kind::Float).to_device(Device::Cpu)));
            }
        });
    }
}
pub fn take_rows_debug() -> Vec<(String, Tensor)> { ROWS_DBG.with(|d| std::mem::take(&mut *d.borrow_mut())) }
/// DS41_MID_GRAPH: the step as segments cut only at the layers whose middle stays eager (`eager`, in order): segment k
/// runs up to the attention input of eager[k] (then its middle runs eagerly), segment k + 1 from its attention output on
/// (eager[k] None: a plain cut, before the first engram layer -- its rows are uploaded between the two);
/// the other layers' middles are inside the segments, reading `desc` (per layer `slot` bytes: the attention's Multi, the
/// rows' ring pointers at `rings_at`), rewritten before each segment.
/// `host`: two pinned staging copies of `desc` used by alternate calls (an upload reads its source when it runs on the
/// stream, not when issued, and the host may run calls ahead of the GPU): `fence[i]` follows the last call's uploads
/// from `host[i]`, waited for before the buffer is rewritten.
pub struct MidGraph { eager: Vec<Option<usize>>, segs: Vec<crate::tp::graph::Owned>, seg_layers: Vec<Vec<usize>>, seg_eng: Vec<Vec<usize>>, desc: Tensor, slot: usize, rings_at: usize, fence: [super::kern::Event; 2],
                      host: [super::kern::HostBuf; 2], calls: std::cell::Cell<usize> }
fn pinned_bytes(b: &super::kern::HostBuf) -> &mut [u8] { b.bytes() }
#[path = "split_graph.rs"]
mod split_graph;

/// Split per-layer CUDA graphs for `DS41_EXPERT_CACHE=1`:
/// - `s3a[i]`: attn_out, hc_post, ffn_norm, router (+ optional next-layer lookahead router), D2H of routing indices;
/// - `ev_route` recorded right after `s3a[i]`;
/// - `s3_sh[i]`: queued BEFORE host waits on `ev_route`! Runs `hc_mixes_jobs`, `act_quant_fp8`, and `shared_expert` on
///   the GPU in parallel while the host syncs `ev_route`, checks the expert cache (~3 us = zero GPU bubble on hits!),
///   and starts O_DIRECT demand/prefetch reads on misses;
/// - `s3b[i]`: `ds41_moe_mx_slot` (reading updated `slot_dev[l]`), allreduce, and hc_post.
pub struct CacheGraph {
    pairs: Option<split_graph::PairGraphs>,
    s13a: Vec<Option<crate::tp::graph::Owned>>,
    s1_eager: Vec<Option<crate::tp::graph::Owned>>,
    s3a: Vec<Option<crate::tp::graph::Owned>>,
    s3_sh: Vec<crate::tp::graph::Owned>,
    s3b: Vec<crate::tp::graph::Owned>,
    idx_hosts: Vec<super::kern::RouteHost>,
    wts_hosts: Vec<super::kern::RouteHost>,
    pred_hosts: Vec<super::kern::RouteHost>,
    pred_w_hosts: Vec<super::kern::RouteHost>,
    pred_l2_hosts: Vec<super::kern::RouteHost>,
    pred_l2_w_hosts: Vec<super::kern::RouteHost>,
    pred2_hosts: Vec<super::kern::RouteHost>,
    pred2_w_hosts: Vec<super::kern::RouteHost>,
    vsplit_t: Vec<[Tensor; 9]>, // [xq, xs, top, wts, ys, h2, f_post, f_comb, h3] for multi-row Verify Split-MoE
    vsplit_pre: Vec<Option<(Tensor, Tensor)>>, // optional (f_pre, h3_pre) when next layer skips hc_pre
    evs: Vec<super::kern::Event>,
    evs_s1: Vec<super::kern::Event>,
    mg_desc: Option<Tensor>,
    mg_host: Option<[super::kern::HostBuf; 2]>,
    mg_fence: Option<[super::kern::Event; 2]>,
    mg_calls: std::cell::Cell<usize>,
    mg_rings_at: usize,
    mg_slot: usize,
    total_rows: i64,
    topk: i64,
}
pub struct DecodeGraph {
    mg: Option<MidGraph>,
    cg: Option<CacheGraph>,
    pos: Tensor, h0: Tensor, rows: HashMap<usize, ERows>,
    s1: Vec<crate::tp::graph::Owned>, s3: Vec<crate::tp::graph::Owned>,
    fin_x: crate::tp::graph::Owned, fin_head: crate::tp::graph::Owned,
    mid: Vec<[Tensor; 4]>,   // S1 outputs read by the middle: x, qr, q, kv
    obuf: Vec<Tensor>,
    obuf_q8: Vec<Option<(Tensor, Tensor)>>,
    hs: Vec<[Tensor; 5]>,    // each layer's attention output, h2, FFN input, MoE output, output (DS41_DEBUG_ROWS)
    x_out: Tensor,
    logits: Tensor,
    hid: Option<Tensor>,
    used: u64,
    _keep: Vec<Tensor>,
}
thread_local! {
    /// When set around a verify forward, skip `fin_head` and return final hidden states `x_out` for certified coarse argmax.
    static SKIP_HEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn skip_head() -> bool { SKIP_HEAD.with(|f| f.get()) }
/// DS41_TOPK=0: the indexer's selection by libtorch topk + sort instead of the fused kernel.
fn topk_fused() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_TOPK").map_or(true, |v| v != "0")) }
/// DS41_ATTN_MULTI=0: decode / verify batches run the sparse attention sequence by sequence (else one launch for all).
fn attn_multi_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_ATTN_MULTI").map_or(true, |v| v != "0")) }
pub(super) fn graph_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_GRAPH").map_or(true, |v| v != "0")) }

/// Per-sequence state.
pub struct Seq {
    fixed: Option<fixed::Arena>,
    pub pos: i64,
    pub(super) win: Vec<Tensor>,            // per layer [window, head_dim] BF16 ring: slot = position % window
    pub(super) ckv: HashMap<usize, Tensor>, // KV source layer -> [cap / ratio, head_dim] compressed KV (FP4 values, BF16)
    pub(super) ikv: HashMap<usize, Tensor>, // KV source layer -> [cap / ratio, index_dim] index keys (FP4 values, BF16)
    pub(super) cstate: HashMap<usize, (Tensor, Tensor)>, // ratio > 1 sources: kv and score of the open group [ratio, head_dim] FP32
    /// ratio > 1 sources: the compressor rows of the last chunk from its open group's start (kv, score, first
    /// position, optional pre-overwrite cstate[0] backup for ratio=2 keep==0 rollback), so a speculative verify can
    /// roll the open group back to any accepted length.
    pub(super) comp_log: HashMap<usize, (Tensor, Tensor, i64, Option<(Tensor, Tensor)>)>,
    /// DSpark stages' window KV [window, head_dim] BF16 by slot = position % window (main-model positions)
    pub(super) mtp_win: Vec<Tensor>,
    pub hist: Vec<i64>,                     // compressed token ids of every committed position (engram)
    pub cap: i64,
    /// tokens covered by compressed rows ever written (also rolled-back speculative ones): reset_seq zeroes up to it
    pub(super) hw: i64,
    /// CED prefill (docs/07): the decoder layers have run every position before dec_pos (their window rings hold
    /// them); dec_pos < pos after encoder-only prefill chunks, until the closing decoder replay
    pub dec_pos: i64,
    /// CED prefill: the encoder output (residual h [n, hc, dim] BF16, pre-mix [n, hc] FP32) of the last n <= window
    /// positions ending at the given position, for the decoder replay of the prompt's last window
    pub(super) ced_tail: Option<(Tensor, Tensor, i64)>,
    /// The clamp count gate's encoder counts (Int [n]) of the positions of `ced_tail` (same n, same end), so the CED
    /// closing replay continues each replayed position's own count (ced_finish; DS41_INV_CNT)
    pub(super) ced_cnt: Option<(Tensor, i64)>,
    /// Prefix cache checkpoints inside a prefill chunk: positions strictly inside the next chunk (set by the serve loop
    /// before it) whose state is captured while the chunk runs (`ck_cap`), as if the chunk had been cut there.
    pub ck_req: Vec<i64>,
    pub ck_cap: std::collections::BTreeMap<i64, Capture>,
    /// Image input (rank 0, set by the serve loop before a prefill chunk): the chunk rows of its image positions
    /// (offsets in the chunk, rows [k, dim] FP32), written into the embedding (super::vision, crate::mm_canvas).
    pub vis: Option<(Vec<i64>, Tensor)>,
}

/// The state of a sequence at a position inside a prefill chunk that a chunk end would have: the window rings of the
/// layers that ran (the others are unchanged), the compressor's open groups, the CED encoder tail.
#[derive(Default)]
pub struct Capture { pub(super) win: HashMap<usize, Tensor>, pub(super) cs: HashMap<usize, (Tensor, Tensor)>, pub(super) ced: Option<(Tensor, Tensor)>,
                     /// the encoder counts of `ced`'s positions (DS41_INV_CNT, clamp count gate on)
                     pub(super) cnt: Option<Tensor> }

fn bf16(t: Tensor) -> Tensor { t.to_kind(Kind::BFloat16) }

impl Model {
    /// Loads this rank's share of the backbone (layers [0, n_layers); MTP not yet). `engram_hash`: the exported hash
    /// constants (None disables engram, debug only).
    pub fn load(ckpt: &Path, rank: usize, world: usize, n_layers: usize, engram_hash: Option<&Path>, dev: Device) -> Model {
        Self::load_then(ckpt, rank, world, n_layers, engram_hash, dev, |_| ()).0
    }
    /// `load`, also running `side` on the original checkpoint on the thread that opens it, while the shards load
    /// (serving: the vision encoder).
    pub fn load_then<T: Send + 'static>(ckpt: &Path, rank: usize, world: usize, n_layers: usize, engram_hash: Option<&Path>, dev: Device,
                                       side: impl FnOnce(&Checkpoint) -> T + Send + 'static) -> (Model, T) {
        let c = Cfg::load(ckpt);
        let sp = Split::new(&c, rank, world);
        let use_cache = dev.is_cuda() && super::expert_cache::enabled();
        let ck = Checkpoint::open_opt(ckpt, dev, !use_cache, Some(&sp));
        // the original checkpoint (engram tables, vision encoder): its 48 headers (~96k tensors) parsed on a thread
        // while the shards load (~2 s on the critical path before)
        let src = ck.source.clone().unwrap_or_else(|| ckpt.to_path_buf());
        let tables_open = std::thread::spawn(move || { let t = Checkpoint::open(&src, dev); let x = side(&t); (t, x) });
        let fp4 = fp4_table(dev);
        let t0 = std::time::Instant::now();
        let embed = ck.rows("embed.weight", sp.v0, sp.v1 - sp.v0, Kind::BFloat16);
        let head = ck.rows("head.weight", sp.v0, sp.v1 - sp.v0, Kind::BFloat16);
        let norm = ck.get("norm.weight", Kind::BFloat16);
        let hash = engram_hash.map(engram::Hash::load);
        let mut layers = Vec::new();
        for l in 0..n_layers.min(c.n_layers) {
            let mut layer = Self::load_layer(&ck, &c, &sp, l, &fp4);
            Self::pack_experts(&mut layer, dev);
            layers.push(layer);
            if l % 8 == 7 || l + 1 == n_layers.min(c.n_layers) {
                let (a, r) = crate::tp::graph::memory();
                eprintln!("[ds41] rank{rank} loaded layers ..{} in {:.0}s (allocated {:.1} GiB, reserved {:.1} GiB)", l + 1,
                    t0.elapsed().as_secs_f64(), a as f64 / (1u64 << 30) as f64, r as f64 / (1u64 << 30) as f64);
            }
        }
        let (tables, side_out) = tables_open.join().expect("checkpoint open thread");
        if hash.is_some() { for l in &c.engram_layers { tables.advise_random(&format!("layers.{l}.engram.embed.weight")); } }
        let mut mtp = (std::env::var("DS41_MTP").as_deref() == Ok("1") && n_layers >= c.n_layers).then(|| super::spec::Mtp::load(&ck, &c, &sp, &fp4, dev));
        if mtp.is_some() {
            let (a, r) = crate::tp::graph::memory();
            eprintln!("[ds41] rank{rank} DSpark stages loaded in {:.0}s (allocated {:.1} GiB, reserved {:.1} GiB)", t0.elapsed().as_secs_f64(),
                a as f64 / (1u64 << 30) as f64, r as f64 / (1u64 << 30) as f64);
        }
        ck.finish_prefetch();
        if dev.is_cuda() { super::kern::gemv_mx_init(); }
        let head4 = (mtp.is_some() && dev.is_cuda() && super::kern::draft_head_fp4_on() && head.size()[0] % 8 == 0 && head.size()[1] % 128 == 0).then(|| {
            let h4 = Mxfp4W::from_bf16(&head);
            eprintln!("[ds41] rank{rank} draft_head MXFP4: {:.1} MB (vs {:.1} MB FP8)", (h4.w.numel() + h4.s.numel()) as f64 / 1e6, head.numel() as f64 / 1e6);
            h4
        });
        let head8 = (mtp.is_some() && head4.is_none() && std::env::var("DS41_DRAFT_HEAD_FP8").map_or(true, |v| v != "0")).then(|| quant_fp8_blocks(&head));
        let mut head_c12 = None;
        if dev.is_cuda() && super::kern::c12_on() {
            // DS41_C12: C12 codings of the BF16 weights the decode-sized bf16_gemv reads (the sources stay for prefill,
            // except `head` which only runs through C12/head_c6/head4 and can be dropped below to free 441-662 MB/rank).
            let t1 = std::time::Instant::now();
            let mut bytes = 0i64;
            if let Some((hc, hb)) = super::kern::c12_encode_owned(&head) {
                bytes += hb;
                head_c12 = Some(hc);
            }
            let mut ws: Vec<&Tensor> = Vec::new();
            let mut code_bytes = 0;
            let mut count = 0usize;
            // Buffers are owned alongside their BF16 source. Keep the
            // existing C12 registration for every ineligible matrix.
            let mut register = |w: &Tensor, gate: bool| {
                let p = super::kern::g12::Projection::build(w, gate);
                match &p {
                    Some(g) => { count += 1; code_bytes += g.bytes(); }
                    None => bytes += super::kern::c12_register(w),
                }
                p
            };
            for l in layers.iter_mut().chain(mtp.iter_mut().flat_map(|m| m.layers.iter_mut())) {
                l.moe.g12 = register(&l.moe.gate, true);
                if let Some(cm) = &mut l.attn.comp { cm.g12 = register(cm.w2.as_ref().unwrap_or(&cm.wkv), false); }
                if let Some(ix) = &mut l.attn.idx { ix.g12 = register(&ix.weights_proj, false); }
            }
            if count != 0 {
                eprintln!("[ds41] rank{rank} G12: {count} matrices, {code_bytes} bytes verified");
            }
            if let Some(m) = &mtp { if !m.markov_fp4_enabled() { ws.push(m.markov_head()); } }
            bytes += ws.iter().map(|w| super::kern::c12_register(w)).sum::<i64>();
            let (a, _) = crate::tp::graph::memory();
            eprintln!("[ds41] rank{rank} C12 codings: {:.0} MB in {:.1}s (allocated {:.1} GiB)", bytes as f64 / 1e6, t1.elapsed().as_secs_f64(), a as f64 / (1u64 << 30) as f64);
        }
        let head_c6 = super::kern::head_c6_encode(&head).map(|h| {
            eprintln!("[ds41] rank{rank} verify_head {}: {:.1} MB (vs {:.1} MB C12)", h.format(), h.bytes() as f64 / 1e6, head.numel() as f64 * 1.5 / 1e6);
            h
        });
        let head = if head_c12.is_some() && std::env::var("DS41_KEEP_BF16_HEAD").as_deref() != Ok("1") {
            let freed_mb = (head.numel() as f64 * 2.0) / 1e6;
            drop(head);
            if use_cache { super::mem::empty_cache(); }
            let (a, _) = crate::tp::graph::memory();
            eprintln!("[ds41] rank{rank} dropped dead BF16 head ({freed_mb:.0} MB freed -> allocated {:.1} GiB)", a as f64 / (1u64 << 30) as f64);
            Tensor::empty([0, c.dim], (Kind::BFloat16, dev))
        } else { head };
        if (sp.world == 2 || sp.world == 3) && dev.is_cuda() && Self::rdma_arn_on() {
            toa::agree(sp.world as i64, dev, pf_toa_on(sp.world) && layers.len() >= c.n_layers / 2);
        }
        if (sp.world == 2 || sp.world == 3) && dev.is_cuda() && Self::rdma_arn_on() && pf_toa_on(sp.world) && layers.len() >= c.n_layers / 2 {
            let enc = c.n_layers / 2;
            let nw = sp.world;
            let nw_i = nw as i64;
            let hd = c.head_dim;
            let hls: Vec<i64> = (0..nw).map(|r| { let sr = Split::new(&c, r, nw); sr.h1(&c) - sr.h0(&c) }).collect();
            let gls: Vec<i64> = (0..nw).map(|r| { let sr = Split::new(&c, r, nw); sr.g1 - sr.g0 }).collect();
            let max_h = *hls.iter().max().unwrap();
            let max_g = *gls.iter().max().unwrap();
            let max_q_rows = max_h * hd;
            let max_a_rows = max_g * c.o_lora;
            let max_b_cols = max_g * c.o_lora;
            let my_h0 = sp.h0(&c);
            let my_h1 = sp.h1(&c);
            let my_gl = sp.g1 - sp.g0;
            let t_toa = std::time::Instant::now();
            let pad0 = |t: &Tensor, mr: i64| -> Tensor {
                if t.size()[0] == mr { return t.contiguous(); }
                let mut sh = t.size(); sh[0] = mr;
                let z = Tensor::zeros(sh.as_slice(), (t.kind(), dev));
                let _ = z.narrow(0, 0, t.size()[0]).copy_(t);
                z
            };
            let pad1 = |t: &Tensor, mc: i64| -> Tensor {
                if t.size()[1] == mc { return t.contiguous(); }
                let mut sh = t.size(); sh[1] = mc;
                let z = Tensor::zeros(sh.as_slice(), (t.kind(), dev));
                let _ = z.narrow(1, 0, t.size()[1]).copy_(t);
                z
            };
            for layer in &mut layers[..enc] {
                // wq_b: [h_local * hd, q_lora] -> [n_heads * hd, q_lora]
                let qw_all = sp_ag(&pad0(&layer.attn.wq_b.w, max_q_rows), nw_i * max_q_rows).view([nw_i, max_q_rows, c.q_lora]);
                let qs_all = sp_ag(&pad0(&layer.attn.wq_b.s, max_q_rows / 32), nw_i * (max_q_rows / 32)).view([nw_i, max_q_rows / 32, c.q_lora / 32]);
                let qw_parts: Vec<Tensor> = (0..nw).map(|r| qw_all.select(0, r as i64).narrow(0, 0, hls[r] * hd)).collect();
                let qs_parts: Vec<Tensor> = (0..nw).map(|r| qs_all.select(0, r as i64).narrow(0, 0, hls[r] * hd / 32)).collect();
                let wq_b_full = Fp8W { w: Tensor::cat(&qw_parts, 0).contiguous(), s: Tensor::cat(&qs_parts, 0).contiguous(), fp4: None, c7: None };
                drop((qw_all, qs_all, qw_parts, qs_parts));
                // Reuse wq_b_full as zero-copy view for decode local shard (frees old local shard)
                layer.attn.wq_b = wq_b_full.rows(my_h0 * hd, (my_h1 - my_h0) * hd);

                // wo_a: [gl * o_lora, k] -> [o_groups * o_lora, k]
                let ak = layer.attn.wo_a.k();
                let aw_all = sp_ag(&pad0(&layer.attn.wo_a.w, max_a_rows), nw_i * max_a_rows).view([nw_i, max_a_rows, ak]);
                let as_all = sp_ag(&pad0(&layer.attn.wo_a.s, max_a_rows / 32), nw_i * (max_a_rows / 32)).view([nw_i, max_a_rows / 32, ak / 32]);
                let aw_parts: Vec<Tensor> = (0..nw).map(|r| aw_all.select(0, r as i64).narrow(0, 0, gls[r] * c.o_lora)).collect();
                let as_parts: Vec<Tensor> = (0..nw).map(|r| as_all.select(0, r as i64).narrow(0, 0, gls[r] * c.o_lora / 32)).collect();
                let wo_a_full = Fp8W { w: Tensor::cat(&aw_parts, 0).contiguous(), s: Tensor::cat(&as_parts, 0).contiguous(), fp4: None, c7: None };
                drop((aw_all, as_all, aw_parts, as_parts));
                layer.attn.wo_a = wo_a_full.rows(sp.g0 * c.o_lora, my_gl * c.o_lora);

                // wo_b: [dim, gl * o_lora] -> [dim, o_groups * o_lora]
                let bw_all = sp_ag(&pad1(&layer.attn.wo_b.w, max_b_cols), nw_i * c.dim).view([nw_i, c.dim, max_b_cols]);
                let bs_all = sp_ag(&pad1(&layer.attn.wo_b.s, max_b_cols / 32), nw_i * (c.dim / 32)).view([nw_i, c.dim / 32, max_b_cols / 32]);
                let bw_parts: Vec<Tensor> = (0..nw).map(|r| bw_all.select(0, r as i64).narrow(1, 0, gls[r] * c.o_lora)).collect();
                let bs_parts: Vec<Tensor> = (0..nw).map(|r| bs_all.select(0, r as i64).narrow(1, 0, gls[r] * c.o_lora / 32)).collect();
                let wo_b_full = Fp8W { w: Tensor::cat(&bw_parts, 1).contiguous(), s: Tensor::cat(&bs_parts, 1).contiguous(), fp4: None, c7: None };
                drop((bw_all, bs_all, bw_parts, bs_parts));

                // sink: [h_local] Float -> [n_heads] Float
                let sk_all = sp_ag(&pad0(&layer.attn.sink, max_h), nw_i * max_h).view([nw_i, max_h]);
                let sk_parts: Vec<Tensor> = (0..nw).map(|r| sk_all.select(0, r as i64).narrow(0, 0, hls[r])).collect();
                let sink_full = Tensor::cat(&sk_parts, 0).contiguous();
                drop((sk_all, sk_parts));

                layer.attn.toa = Some(ToaEnc { wq_b: wq_b_full, wo_a: wo_a_full, wo_b: toa::Output::Dense(wo_b_full), sink: sink_full });
            }
            if sp.rank == 0 {
                let (a, _) = crate::tp::graph::memory();
                eprintln!("[ds41] encoder TOA weights gathered (world={nw}, {enc} layers) in {:.0}ms (allocated {:.1} GiB)", t_toa.elapsed().as_secs_f64() * 1e3, a as f64 / (1u64 << 30) as f64);
            }
        } else if (sp.world == 2 || sp.world == 3) && dev.is_cuda() && Self::rdma_arn_on() && sp_woa_exch_on(sp.world) && layers.len() >= c.n_layers / 2 {
            let enc = c.n_layers / 2;
            let nw = sp.world;
            let nw_i = nw as i64;
            let gls: Vec<i64> = (0..nw).map(|r| { let sr = Split::new(&c, r, nw); sr.g1 - sr.g0 }).collect();
            let max_k = *gls.iter().max().unwrap() * c.o_lora;
            let t_wb = std::time::Instant::now();
            for layer in &mut layers[..enc] {
                let wb = &layer.attn.wo_b;
                let my_k = wb.k();
                let w_pad = if my_k == max_k { wb.w.contiguous() } else {
                    let z = Tensor::zeros([c.dim, max_k], (Kind::Uint8, dev));
                    let _ = z.narrow(1, 0, my_k).copy_(&wb.w);
                    z
                };
                let s_pad = if my_k == max_k { wb.s.contiguous() } else {
                    let z = Tensor::zeros([c.dim / 32, max_k / 32], (Kind::Uint8, dev));
                    let _ = z.narrow(1, 0, my_k / 32).copy_(&wb.s);
                    z
                };
                let w_all = sp_ag(&w_pad, nw_i * c.dim).view([nw_i, c.dim, max_k]);
                let s_all = sp_ag(&s_pad, nw_i * (c.dim / 32)).view([nw_i, c.dim / 32, max_k / 32]);
                let mut peers = Vec::with_capacity(nw);
                for r in 0..nw {
                    if r == sp.rank {
                        peers.push(Fp8W { w: wb.w.shallow_clone(), s: wb.s.shallow_clone(), fp4: None, c7: None });
                    } else {
                        let kr = gls[r] * c.o_lora;
                        peers.push(Fp8W {
                            w: w_all.select(0, r as i64).narrow(1, 0, kr).contiguous(),
                            s: s_all.select(0, r as i64).narrow(1, 0, kr / 32).contiguous(),
                            fp4: None, c7: None,
                        });
                    }
                }
                layer.attn.wo_b_peers = Some(peers);
            }
            if sp.rank == 0 {
                eprintln!("[ds41] encoder wo_b peers gathered (world={nw}, {enc} layers, max_k={max_k}) in {:.0}ms", t_wb.elapsed().as_secs_f64() * 1e3);
            }
        }
        if use_cache {
            // Drop non-engram checkpoint page cache (e.g. ~1.2 GiB Vision mmap on rank1), return freed glibc
            // loader arenas, and flush any free CUDA caching-allocator blocks before sizing the expert cache.
            let engram: Vec<String> = c.engram_layers.iter().flat_map(|l| ["weight", "scale"].map(|x| format!("layers.{l}.engram.embed.{x}"))).collect();
            crate::host_memory::release_files(&tables.files_without(&engram));
            crate::host_memory::finish_loading("ds41-pre-excache");
            super::mem::empty_cache();
        }
        // C7=1 keeps the raw sources only where needed by the hot prefill
        // paths or shared views. C7=2 also retains the other originals for
        // controlled latency/footprint comparisons. Mode 3 only codes
        // projections where dropping the original storage is possible:
        // no second copy beside the gathered TOA or the shared experts.
        // Mode 4 also shares coded TOA and shared-expert row views.
        // Leave forced splits alone.
        let c7 = std::env::var("DS41_C7").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0);
        if matches!(c7, 1..=5) && dev.is_cuda() && gemv_on() && moe_mx_on()
            && std::env::var("DS41_GEMV_SPLIT").map_or(true, |s| s == "0") && (world == 2 || world == 3) {
            let t0 = std::time::Instant::now();
            let (mut total, mut skipped, mut input, mut coded, mut released) = (0,0,0i64,0i64,0i64);
            let quads = c7 == 5 && std::env::var("DS41_C7_QUADS").as_deref() == Ok("1");
            if quads { eprintln!("[ds41] FP8 C7 quad dictionary for wide matrices"); }
            let short = match std::env::var("DS41_C7_SHORT").as_deref() {
                Ok("1") => 1, Ok("2") => 2, Ok("3") => 3, _ => 0,
            };
            if quads && short != 0 { eprintln!("[ds41] FP8 C7 short dictionary level={short}"); }
            // Bit 0: regular 128-wide tiles. Bit 1: short 128/192
            // slices enabled by DS41_C7_SHORT. Never widen coverage.
            let nibble_mode = match std::env::var("DS41_C7_NIBBLES").as_deref() {
                Ok("1") => 1, Ok("2") => 2, Ok("3") => 3, _ => 0,
            };
            let mut qkv_count = 0;
            let interleave = std::env::var("DS41_C7_INTERLEAVE").as_deref() == Ok("1");
            let share_output = quads && c7 == 5 && nibble_mode & 1 != 0
                && std::env::var("DS41_TOA_OB").as_deref() == Ok("1");
            let (mut output_layers, mut output_bytes) = (0, 0);
            let use_stream = world == 2 && interleave
                && std::env::var("DS41_C7_STREAM").as_deref() == Ok("1");
            let mut streaming = 0;
            let mut striped = 0;
            let mut nibble_count = 0;
            let mut warp_count = 0;
            let mut pack = |w: &mut Fp8W, can_drop: bool, warp: bool| {
                if c7 >= 3 && !can_drop { return; }
                let warp = warp || c7 == 5;
                let quad = quads && match w.k() {
                    1280 => short >= 1, 1152 => short >= 2, 768 => short >= 3,
                    k => k >= 2048,
                };
                let use_n4 = quad && (nibble_mode & if w.k() < 2048 { 2 } else { 1 }) != 0;
                // The padded Q/KV owner and shared w13 have independent
                // 32-row views. Keep the other shapes on their old layout.
                let stream = use_stream && use_n4 && w.k() == 5120 && matches!(w.n(), 1792 | 2304);
                let encoded = if stream {
                    super::kern::C7Weight::encode_stream(&w.w)
                } else if use_n4 {
                    super::kern::C7Weight::encode_n4(&w.w, interleave)
                } else {
                    super::kern::C7Weight::encode(&w.w, warp, c7 == 5, quad)
                };
                let Some(v) = encoded else { skipped += 1; return; };
                if use_n4 {
                    streaming += usize::from(stream);
                    nibble_count += 1;
                    if interleave && w.k() >= 2048 { striped += 1; }
                }
                warp_count += usize::from(warp);
                total += 1;
                input += v.n*v.k;
                coded += v.bytes();
                if c7 != 2 && can_drop {
                    released += v.n*v.k;
                    w.w = Tensor::empty([0], (Kind::Uint8,dev));
                }
                w.c7 = Some(v);
            };
            for (i,l) in layers.iter_mut().enumerate() {
                let a = &mut l.attn;
                let decoder = i >= c.n_layers/2 && a.toa.is_none();
                pack(&mut a.wo_b, (a.toa.is_some() || decoder) && a.wo_b_peers.is_none(), true);
                if let Some(full) = a.toa.as_mut().filter(|_| c7 >= 4) {
                    if share_output {
                        if let Some(bytes) = full.wo_b.share(&a.wo_b, &c, &sp, interleave) {
                            output_layers += 1;
                            output_bytes += bytes;
                        }
                    }
                    pack(&mut full.wo_a, true, true);
                    pack(&mut full.wq_b, true, true);
                    a.wo_a.share_code(&full.wo_a, sp.g0 * c.o_lora);
                    a.wq_b.share_code(&full.wq_b, sp.h0(&c) * c.head_dim);
                } else {
                    pack(&mut a.wo_a, decoder, true);
                    pack(&mut a.wq_b, decoder, true);
                }
                if let Some(mut padded) = a.qakv_source.take().filter(|_| quads) {
                    // Same row order, FP8 scale views and original all-gather
                    // extent, including padding. Only discard the four raw
                    // views after encoding and checking their entire owner.
                    pack(&mut padded, true, true);
                    if padded.c7.is_some() {
                        let mine = a.qakv_mine.as_mut().unwrap();
                        let blk = mine.n();
                        let start = rank as i64 * blk;
                        a.qakv.share_code(&padded, 0);
                        a.wq_a.share_code(&padded, 0);
                        a.wkv.share_code(&padded, c.q_lora);
                        mine.share_code(&padded, start);
                        qkv_count += 1;
                    }
                } else if let Some(w) = &mut a.qakv_mine {
                    pack(w, false, false);
                }
                let sm = &mut l.moe.shared;
                pack(&mut sm.w13, c7 >= 4, false);
                if c7 >= 4 {
                    let split = sm.w1.n();
                    sm.w1.share_code(&sm.w13, 0);
                    sm.w3.share_code(&sm.w13, split);
                }
                pack(&mut sm.w2, c7 >= 4, false);
                if let Some(eg) = &mut l.engram { pack(&mut eg.wkv, false, false); }
            }
            if c7 >= 3 { assert!(released == input && coded <= released); }
            if quads && c7_qakv() {
                eprintln!("[ds41-c7] rank{rank} shared_qakv={qkv_count}");
            }
            if share_output { eprintln!("[ds41-c7] rank{rank} joined_wo_b={output_layers} saved_bytes={output_bytes}"); }
            if use_stream { eprintln!("[ds41-c7] rank{rank} stream_n4={streaming}"); }
            if striped != 0 { eprintln!("[ds41-c7] rank{rank} interleaved_n4={striped}"); }
            if quads && nibble_mode != 0 {
                eprintln!("[ds41-c7] rank{rank} nibble_mode={nibble_mode} verified_n4={nibble_count}");
            }
            eprintln!("[ds41-c7] rank{rank} mode={c7} verified={total} warp={warp_count} raw_fallback={skipped} input={input} coded={coded} released={released} elapsed_ms={}",t0.elapsed().as_millis());
        }
        let expert_cache = use_cache.then(|| super::expert_cache::ExpertCache::open(ckpt, rank, world, dev));
        let ahead = if use_cache && world == 2 && layers.len() == 40 && c.n_experts == 384
                && c.dim == 5120 && c.n_active == 6 && super::ahead::gap().is_some() {
            super::ahead::Guide::open(dev, c.route_scale)
        } else { None };
        let bridge = if use_cache && world == 2 && layers.len() == 40 && c.n_experts == 384
                && c.dim == 5120 && c.n_active == 6 && c.window == 128 {
            super::bridge::Bridge::open(&layers[20..20+super::bridge::LONG].iter().map(|l| (&l.moe.gate, &l.moe.bias)).collect::<Vec<_>>())
        } else { None };
        let pred_mlps = if use_cache {
            if let Ok(pdir) = std::env::var("DS41_EXPERT_PREDICTOR") {
                if !pdir.is_empty() && Path::new(&pdir).exists() {
                    let pck = Checkpoint::open(Path::new(&pdir), dev);
                    let mut v = Vec::with_capacity(layers.len());
                    let mut loaded = 0usize;
                    for i in 0..layers.len() {
                        let k1 = format!("l{i}.w1");
                        if pck.tensors.contains_key(&k1) {
                            let w1 = pck.get(&k1, Kind::BFloat16).contiguous();
                            let b1 = pck.get(&format!("l{i}.b1"), Kind::Float).contiguous();
                            let w2 = pck.get(&format!("l{i}.w2"), Kind::BFloat16).contiguous();
                            let b2 = pck.get(&format!("l{i}.b2"), Kind::Float).contiguous();
                            let alpha = if pck.tensors.contains_key(&format!("l{i}.alpha")) {
                                f64::try_from(pck.get(&format!("l{i}.alpha"), Kind::Float).to_device(Device::Cpu).view(-1).get(0)).unwrap_or(1.0)
                            } else {
                                1.0
                            };
                            v.push(Some(PredMlp { w1, b1, w2, b2, alpha }));
                            loaded += 1;
                        } else {
                            v.push(None);
                        }
                    }
                    eprintln!("[ds41-excache] rank{rank}: loaded {loaded}/{} cross-layer MLP predictors from {pdir}", layers.len());
                    v
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        if dev.is_cuda() {
            super::kern::warm_bf16_gemm_f32(c.n_experts, c.dim);
            for l in &layers {
                if let Some(cm) = &l.attn.comp {
                    if let Some(w2) = &cm.w2 {
                        super::kern::warm_bf16_gemm_f32(w2.size()[0], w2.size()[1]);
                    }
                    if cm.wkv.kind() == Kind::BFloat16 {
                        super::kern::warm_bf16_gemm_f32(cm.wkv.size()[0], cm.wkv.size()[1]);
                    }
                }
                if let Some(ix) = &l.attn.idx {
                    super::kern::warm_bf16_gemm_f32(ix.weights_proj.size()[0], ix.weights_proj.size()[1]);
                    if let Some(wk) = &ix.wk {
                        super::kern::warm_bf16_gemm_f32(wk.size()[0], wk.size()[1]);
                    }
                }
            }
            // Pre-warm cuBLASLt MXFP8 algos once at load (zero RDMA ops in flight -> immune to cuKernelSetAttribute deadlock)
            let mut seen_mx = std::collections::HashSet::new();
            let mut seen_gq8 = std::collections::HashSet::new();
            for l in &layers {
                let mut wm = |(n, k): (i64, i64), b16: bool| {
                    if seen_mx.insert((n, k, b16)) { super::kern::warm_mxfp8_prefill(n, k, b16); }
                };
                wm(l.attn.qakv.shape(), true);
                wm(l.attn.wq_b.shape(), true);
                wm(l.attn.wo_b.shape(), true);
                if let Some(toa) = &l.attn.toa {
                    wm(toa.wq_b.shape(), true);
                    wm(toa.wo_b.shape(), true);
                    let g = c.o_groups;
                    if seen_gq8.insert((g, c.o_lora, toa.wo_a.k())) {
                        super::kern::warm_mxfp8_grouped_q8(g, c.o_lora, toa.wo_a.k());
                    }
                }
                let gloc = l.attn.wo_a.n() / c.o_lora;
                if gloc > 0 && seen_gq8.insert((gloc, c.o_lora, l.attn.wo_a.k())) {
                    super::kern::warm_mxfp8_grouped_q8(gloc, c.o_lora, l.attn.wo_a.k());
                }
                wm(l.moe.shared.w13.shape(), true);
                wm(l.moe.shared.w2.shape(), true);
                // encoder_sp and the replay path also need FP32 outputs, even
                // when the pipelined CED shared expert is using BF16.
                if super::pcache::fixed_plans() {
                    wm(l.moe.shared.w13.shape(), false);
                    wm(l.moe.shared.w2.shape(), false);
                } else if !pf_sh_b16() { wm(l.moe.shared.w2.shape(), false); }
                if let Some(ix) = &l.attn.idx { wm(ix.wq_b.shape(), true); }
                if let Some(eg) = &l.engram {
                    wm(eg.wkv.shape(), true);
                    // Shards are uneven at TP3: multiplying the local width by
                    // world gives 25632 or 25536, but sp_engram_kv uses 25600.
                    wm(eg.full.shape(), true);
                }
            }
        }
        let model = Model { c, sp, ck, tables, dev, embed, head, norm, layers, hash, engram_plans: Default::default(), fp4, graph: std::cell::RefCell::new(HashMap::new()), graph_clock: std::cell::Cell::new(0), mtp, head8, head4,
                head_c12, head_c6, head_ws: std::cell::RefCell::new(None),
                last_hidden: std::cell::RefCell::new(None), draft_debug: std::cell::RefCell::new(None), draft_q: std::cell::RefCell::new(None),
                mtp_graphs: std::cell::RefCell::new(HashMap::new()),
                mtp_chain2_graphs: std::cell::RefCell::new(HashMap::new()),
                expert_cache, pred_mlps, ahead, bridge };
        if let (Some(cache), true) = (&model.expert_cache, super::expert_cache::prefetch_l0_on() && !model.layers.is_empty()) {
            let t_l0 = std::time::Instant::now();
            let vocab = model.c.vocab as usize;
            let k = model.c.n_active as usize;
            let v0 = model.sp.v0 as usize;
            let v1 = model.sp.v1 as usize;
            let l0_ids = Tensor::zeros([vocab as i64, k as i64], (Kind::Float, dev));
            let l0_wts = Tensor::zeros([vocab as i64, k as i64], (Kind::Float, dev));
            let chunk = 4096usize;
            let l0 = &model.layers[0];
            for off in (0..(v1 - v0)).step_by(chunk) {
                let n = chunk.min(v1 - v0 - off) as i64;
                let em = model.embed.narrow(0, off as i64, n);
                let x0 = rmsn(&em, &l0.ffn_norm, model.c.norm_eps);
                let (top, wts) = model.moe_route(&l0.moe, &x0);
                let _ = l0_ids.narrow(0, (v0 + off) as i64, n).copy_(&top.to_kind(Kind::Float));
                let _ = l0_wts.narrow(0, (v0 + off) as i64, n).copy_(&wts.to_kind(Kind::Float));
            }
            crate::tp::allreduce(&l0_ids);
            crate::tp::allreduce(&l0_wts);
            let ids_cpu: Vec<f32> = Vec::<f32>::try_from(l0_ids.to_device(Device::Cpu).view(-1)).unwrap();
            let wts_cpu: Vec<f32> = Vec::<f32>::try_from(l0_wts.to_device(Device::Cpu).view(-1)).unwrap();
            let mut tab = vec![([0u16; 6], [0u8; 6]); vocab];
            for t in 0..vocab {
                for j in 0..k.min(6) {
                    tab[t].0[j] = ids_cpu[t * k + j].round().clamp(0.0, 65535.0) as u16;
                    tab[t].1[j] = (wts_cpu[t * k + j] * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            cache.set_l0_table(tab);
            eprintln!("[ds41-excache] rank{rank}: built L0 token prefetch table ({vocab} toks) in {:.0}ms", t_l0.elapsed().as_secs_f64() * 1e3);
        }
        (model, side_out)
    }

    /// The fused kernel's tile layout of the routed experts (the checkpoint layout dropped).
    pub(super) fn pack_experts(layer: &mut Layer, dev: Device) {
        Self::pack_experts_tiles(layer, dev);
        if moe_mx_on() {
            if let Some(p) = layer.moe.experts.packed.as_mut() {
                for i in [0usize, 2] { p[i] = super::kern::pack_mx_up(&p[i]); }
                p[4] = super::kern::moe_pack_mx(&p[4]);
                // the scales in the 2-bit coding (DS41_MX_S2; lossless, checked when coded)
                if super::kern::moe_s2_on() {
                    let (mut nraw, mut tiles, mut before) = (0, 0, 0);
                    for i in [1usize, 3, 5] {
                        before += p[i].numel();
                        if i == 5 && matches!(p[0].dim(), 6 | 7) {
                            if let Some(coded) = super::kern::pack_down_s1(&p[i]) {
                                p[i] = coded;
                                continue;
                            }
                        }
                        let (b, r, t) = super::kern::moe_scales_s2(&p[i]);
                        p[i] = b; nraw += r; tiles += t;
                    }
                    if std::env::var("DS41_MX_S2_LOG").is_ok() {
                        eprintln!("[ds41] expert scales 2-bit: {:.1} -> {:.1} MB, {nraw} of {tiles} tiles raw", before as f64 / 1e6,
                                  [1usize, 3, 5].iter().map(|&i| p[i].numel()).sum::<usize>() as f64 / 1e6);
                    }
                }
            }
        }
    }
    fn pack_experts_tiles(layer: &mut Layer, dev: Device) {
        if !moe_fused() || parity() || layer.moe.experts.packed.is_some() || layer.moe.experts.w1.numel() == 0 { return; }
        let ex = &mut layer.moe.experts;
        let (a, b) = super::kern::moe_pack(&ex.w1, &ex.w1s);
        let (c3, d) = super::kern::moe_pack(&ex.w3, &ex.w3s);
        let (e2, f) = super::kern::moe_pack(&ex.w2, &ex.w2s);
        ex.packed = Some([a, b, c3, d, e2, f]);
        let empty = Tensor::empty([0], (Kind::Uint8, dev));
        for t in [&mut ex.w1, &mut ex.w1s, &mut ex.w3, &mut ex.w3s, &mut ex.w2, &mut ex.w2s] { *t = empty.shallow_clone(); }
    }

    pub(super) fn fp8(ck: &Checkpoint, name: &str) -> Fp8W {
        Fp8W { w: ck.get(&format!("{name}.weight"), Kind::Uint8), s: ck.get(&format!("{name}.scale"), Kind::Uint8), fp4: None, c7: None }
    }
    /// FP8 rows [r0, r0+n) (multiples of 32).
    fn fp8_rows(ck: &Checkpoint, name: &str, r0: i64, n: i64) -> Fp8W {
        assert!(r0 % 32 == 0 && n % 32 == 0);
        Fp8W { w: ck.rows(&format!("{name}.weight"), r0, n, Kind::Uint8), s: ck.rows(&format!("{name}.scale"), r0 / 32, n / 32, Kind::Uint8), fp4: None, c7: None }
    }
    /// FP8 columns [c0, c0+n) (multiples of 32).
    fn fp8_cols(ck: &Checkpoint, name: &str, c0: i64, n: i64) -> Fp8W {
        assert!(c0 % 32 == 0 && n % 32 == 0);
        Fp8W { w: ck.cols(&format!("{name}.weight"), c0, n, Kind::Uint8), s: ck.cols(&format!("{name}.scale"), c0 / 32, n / 32, Kind::Uint8), fp4: None, c7: None }
    }

    pub(crate) fn load_layer(ck: &Checkpoint, c: &Cfg, sp: &Split, l: usize, fp4: &Tensor) -> Layer {
        Self::load_block(ck, c, sp, &format!("layers.{l}"), l, c.n_experts, c.n_active, fp4)
    }
    /// One block under `p` (`layers.N` or `mtp.N`), configured as layer `l` of the config (compression, engram),
    /// with `ne` routed experts of which `topk` are active.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_block(ck: &Checkpoint, c: &Cfg, sp: &Split, p: &str, l: usize, ne: i64, topk: i64, _fp4: &Tensor) -> Layer {
        let hd = c.head_dim;
        let (h0, h1) = (sp.h0(c), sp.h1(c));
        let gl = sp.g1 - sp.g0;
        let a = format!("{p}.attn");
        let ratio = c.compress[l];
        let rope = if ratio > 0 {
            Rope::new(c.rope_dim, c.original_seq_len, c.compress_rope_theta, c.rope_factor, c.beta_fast, c.beta_slow)
        } else {
            Rope::new(c.rope_dim, 0, c.rope_theta, c.rope_factor, c.beta_fast, c.beta_slow)
        }.to(ck.dev);
        let comp = c.is_kv_source(l).then(|| {
            let wkv = ck.get(&format!("{a}.compressor.wkv.weight"), if ratio > 1 { Kind::Float } else { Kind::BFloat16 });
            let wgate = (ratio > 1).then(|| ck.get(&format!("{a}.compressor.wgate.weight"), Kind::Float));
            let norm = ck.get(&format!("{a}.compressor.norm.weight"), Kind::BFloat16);
            let exact = |w: &Tensor| w.to_kind(Kind::BFloat16).to_kind(Kind::Float).equal(w);
            match wgate {
                Some(wg) if exact(&wkv) && exact(&wg) => {
                    let hd = wkv.size()[0];
                    let w2 = Tensor::cat(&[wkv.to_kind(Kind::BFloat16), wg.to_kind(Kind::BFloat16)], 0);
                    Compressor { g12: None, wkv: w2.narrow(0, 0, hd), wgate: Some(w2.narrow(0, hd, hd)), norm, w2: Some(w2) }
                }
                wgate => Compressor { g12: None, wkv, wgate, norm, w2: None },
            }
        });
        let idx = c.is_index_source(l).then(|| Indexer {
            g12: None,
            wq_b: Self::fp8(ck, &format!("{a}.indexer.wq_b")),
            weights_proj: ck.get(&format!("{a}.indexer.weights_proj.weight"), Kind::BFloat16),
            wk: c.is_kv_source(l).then(|| ck.get(&format!("{a}.indexer.wk.weight"), Kind::BFloat16)),
            k_norm: c.is_kv_source(l).then(|| ck.get(&format!("{a}.indexer.k_norm.weight"), Kind::BFloat16)),
        });
        let wo_a_rows = Self::fp8_rows(ck, &format!("{a}.wo_a"), sp.g0 * c.o_lora, gl * c.o_lora);
        let (wq_a0, wkv0) = (Self::fp8(ck, &format!("{a}.wq_a")), Self::fp8(ck, &format!("{a}.wkv")));
        let (nq, k) = (wq_a0.n() + wkv0.n(), wq_a0.w.size()[1]);
        // DS41_QAKV_SPLIT: rows padded to world x blk (blk = the largest Part of the 32-row blocks) so that every rank's
        // share is a contiguous block of the same size; the whole qakv is a view of the first nq rows (prefill)
        let blk = if qakv_split_on() && sp.world > 1 { (nq / 32 + sp.world as i64 - 1) / sp.world as i64 * 32 } else { nq };
        let pad = blk * sp.world as i64 - nq;
        let (qw, qs) = if pad > 0 && blk < nq {
            (Tensor::cat(&[&wq_a0.w, &wkv0.w, &Tensor::zeros([pad, k], (Kind::Uint8, ck.dev))], 0),
             Tensor::cat(&[&wq_a0.s, &wkv0.s, &Tensor::zeros([pad / 32, k / 32], (Kind::Uint8, ck.dev))], 0))
        } else { (Tensor::cat(&[&wq_a0.w, &wkv0.w], 0), Tensor::cat(&[&wq_a0.s, &wkv0.s], 0)) };
        drop((wq_a0, wkv0));
        let qpad = Fp8W { w: qw, s: qs, fp4: None, c7: None };
        let qakv_mine = (blk < nq).then(|| {
            let part = crate::tp::Part::of(nq / 32, sp.rank, sp.world, 0);
            assert_eq!(part.start * 32, sp.rank as i64 * blk, "qakv share layout");
            qpad.rows(sp.rank as i64 * blk, blk)
        });
        let qakv = qpad.rows(0, nq);
        let attn = Attn {
            wq_a: qakv.rows(0, c.q_lora),
            wkv: qakv.rows(c.q_lora, c.head_dim),
            qakv,
            qakv_source: (l < c.n_layers && qakv_mine.is_some() && c7_qakv()).then(|| Box::new(qpad)),
            qakv_mine,
            q_norm: ck.get(&format!("{a}.q_norm.weight"), Kind::BFloat16),
            wq_b: Self::fp8_rows(ck, &format!("{a}.wq_b"), h0 * hd, (h1 - h0) * hd),
            kv_norm: ck.get(&format!("{a}.kv_norm.weight"), Kind::BFloat16),
            sink: ck.get(&format!("{a}.attn_sink"), Kind::Float).narrow(0, h0, h1 - h0).contiguous(),
            wo_a: wo_a_rows,
            wo_b: Self::fp8_cols(ck, &format!("{a}.wo_b"), sp.g0 * c.o_lora, gl * c.o_lora),
            wo_b_peers: None,
            toa: None,
            comp, idx, rope,
        };
        let f = format!("{p}.ffn");
        let (i0, il) = (sp.i0, sp.i1 - sp.i0);
        let skip_experts = ck.dev.is_cuda() && l < c.n_layers && super::expert_cache::enabled();
        let experts = if skip_experts {
            let empty = Tensor::empty([0], (Kind::Uint8, ck.dev));
            Experts { w1: empty.shallow_clone(), w1s: empty.shallow_clone(), w3: empty.shallow_clone(), w3s: empty.shallow_clone(),
                      w2: empty.shallow_clone(), w2s: empty, packed: None }
        } else if ck.has(&format!("{f}.experts.packed.w1")) {
            // a packed shard (ds41-shard-pack): the fused kernel's stacks as stored
            let g = |n: &str| ck.get(&format!("{f}.experts.packed.{n}"), Kind::Uint8);
            let empty = Tensor::empty([0], (Kind::Uint8, ck.dev));
            Experts { w1: empty.shallow_clone(), w1s: empty.shallow_clone(), w3: empty.shallow_clone(), w3s: empty.shallow_clone(),
                      w2: empty.shallow_clone(), w2s: empty, packed: Some([g("w1"), g("w1s"), g("w3"), g("w3s"), g("w2"), g("w2s")]) }
        } else {
            let mut ex: Vec<Vec<Tensor>> = (0..6).map(|_| Vec::new()).collect();
            for e in 0..ne {
                let x = format!("{f}.experts.{e}");
                ex[0].push(ck.rows(&format!("{x}.w1.weight"), i0, il, Kind::Uint8));
                ex[1].push(ck.rows(&format!("{x}.w1.scale"), i0, il, Kind::Uint8));
                ex[2].push(ck.rows(&format!("{x}.w3.weight"), i0, il, Kind::Uint8));
                ex[3].push(ck.rows(&format!("{x}.w3.scale"), i0, il, Kind::Uint8));
                ex[4].push(ck.cols(&format!("{x}.w2.weight"), i0 / 2, il / 2, Kind::Uint8));
                ex[5].push(ck.cols(&format!("{x}.w2.scale"), i0 / 32, il / 32, Kind::Uint8));
            }
            let st = |v: &Vec<Tensor>| Tensor::stack(v, 0);
            let experts = Experts { w1: st(&ex[0]), w1s: st(&ex[1]), w3: st(&ex[2]), w3s: st(&ex[3]), w2: st(&ex[4]), w2s: st(&ex[5]), packed: None };
            drop(ex);
            experts
        };
        let (w1, w3) = (Self::fp8_rows(ck, &format!("{f}.shared_experts.w1"), i0, il), Self::fp8_rows(ck, &format!("{f}.shared_experts.w3"), i0, il));
        let w13 = Fp8W { w: Tensor::cat(&[&w1.w, &w3.w], 0), s: Tensor::cat(&[&w1.s, &w3.s], 0), fp4: None, c7: None };
        drop((w1, w3));
        let shared = Mlp {
            w1: w13.rows(0, il),
            w3: w13.rows(il, il),
            w13,
            w2: Self::fp8_cols(ck, &format!("{f}.shared_experts.w2"), i0, il),
        };
        let moe = Moe {
            g12: None,
            gate: ck.get(&format!("{f}.gate.weight"), Kind::BFloat16),
            bias: ck.get(&format!("{f}.gate.bias"), Kind::Float),
            bias_vl: ck.has(&format!("{f}.gate.bias_vl")).then(|| ck.get(&format!("{f}.gate.bias_vl"), Kind::Float)),
            experts, shared, topk,
            layer_id: (l < c.n_layers).then_some(l),
        };
        let engram = (l < c.n_layers && c.engram_layers.contains(&l)).then(|| {
            let q = ck.get(&format!("{p}.engram.q_weight"), Kind::BFloat16).to_kind(Kind::Float);
            let k = ck.get(&format!("{p}.engram.k_weight"), Kind::BFloat16).to_kind(Kind::Float);
            // wkv's output rows split over the ranks in 32-row blocks (each rank's rows complete; a zero-padded sum
            // assembles them): the 157 MB matrix is read once per token in total instead of once per rank
            let full = Self::fp8(ck, &format!("{p}.engram.wkv"));
            let blocks = full.w.size()[0] / 32;
            let (b0, b1) = super::cfg::share(blocks, sp.world, sp.rank);
            let wkv = full.rows(b0 * 32, (b1 - b0) * 32);
            Engram { wkv, row0: b0 * 32, qk: q * k, full }
        });
        let hc = Hc {
            attn_fn: ck.get(&format!("{p}.hc_attn_fn"), Kind::Float), attn_base: ck.get(&format!("{p}.hc_attn_base"), Kind::Float),
            attn_scale: ck.get(&format!("{p}.hc_attn_scale"), Kind::Float), ffn_fn: ck.get(&format!("{p}.hc_ffn_fn"), Kind::Float),
            ffn_base: ck.get(&format!("{p}.hc_ffn_base"), Kind::Float), ffn_scale: ck.get(&format!("{p}.hc_ffn_scale"), Kind::Float),
        };
        let layer = Layer { id: l, attn_norm: ck.get(&format!("{p}.attn_norm.weight"), Kind::BFloat16), ffn_norm: ck.get(&format!("{p}.ffn_norm.weight"), Kind::BFloat16), hc, attn, moe, engram };
        // SPARK_ABLATE_CLAMP sites: 0 = the attention input (attn_norm), 1 = the MoE input (ffn_norm); the MTP blocks
        // sit past tau's layer count and stay unregistered (site() filters them anyway).
        if l < c.n_layers { if let Some(cl) = crate::ablate::clamp() { cl.register(&layer.attn_norm, l, 0); cl.register(&layer.ffn_norm, l, 1); } }
        layer
    }

    pub(super) fn quantize_mtp_fp4(l: &mut Layer, mode: u8) -> i64 {
        let mut saved = 0i64;
        if mode >= 3 {
            if let Some(qm) = &mut l.attn.qakv_mine { saved += qm.quantize_fp4(); }
        }
        if mode >= 2 {
            saved += l.attn.wq_b.quantize_fp4();
        }
        if mode >= 1 {
            saved += l.attn.wo_b.quantize_fp4();
            saved += l.moe.shared.w13.quantize_fp4();
            saved += l.moe.shared.w2.quantize_fp4();
        }
        saved
    }

    pub fn new_seq(&self, cap: i64) -> Seq {
        let mut seq = self.new_seq_fixed();
        let views: Vec<Tensor> = self.kv_arrays().iter().map(|a| Tensor::zeros([cap / a.div + 1, a.width], (a.kind, self.dev))).collect();
        self.attach_kv(&mut seq, &views, cap);
        seq
    }

    /// The KV sources present on this model, ascending: the context-proportional state of a sequence.
    fn kv_srcs(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.c.kv_sources.iter().copied().filter(|&s| s < self.layers.len()).collect();
        v.sort();
        v
    }
    /// Whether this model stores compressed KV (`ckv`) and index keys (`ikv`) in packed FP4 Uint8 format.
    #[inline]
    pub fn kv_packed(&self) -> bool { kv_packed_env() && self.c.head_dim == 512 && self.c.index_dim == 128 }
    /// The context-proportional state as KV pool arrays (crate::kv_pool): per KV source (ascending) its compressed KV
    /// rows and index keys, one row per `ratio` tokens.
    pub fn kv_arrays(&self) -> Vec<crate::kv_pool::Arr> {
        let c = &self.c;
        let packed = self.kv_packed();
        self.kv_srcs().iter().flat_map(|&s| {
            let r = c.compress[s];
            if packed {
                [crate::kv_pool::Arr { div: r, width: super::kern::CKV_PACKED_BYTES, kind: Kind::Uint8 },
                 crate::kv_pool::Arr { div: r, width: super::kern::IKV_PACKED_BYTES, kind: Kind::Uint8 }]
            } else {
                [crate::kv_pool::Arr { div: r, width: c.head_dim, kind: Kind::BFloat16 },
                 crate::kv_pool::Arr { div: r, width: c.index_dim, kind: Kind::BFloat16 }]
            }
        }).collect()
    }
    /// A fresh sequence's fixed-size state (window rings, compressor groups, DSpark windows) without its compressed
    /// KV / index keys (attach_kv) and capacity 0.
    pub fn new_seq_fixed(&self) -> Seq {
        let c = &self.c;
        let sources: Vec<_> = self.kv_srcs().into_iter().map(|s| (s,c.compress[s])).collect();
        let fixed = fixed::Arena::new(self.layers.len(), self.mtp.as_ref().map_or(0, |m| m.layers.len()),
            c.window, c.head_dim, &sources, self.dev);
        let (win, mtp_win, cstate) = if let Some(x) = &fixed {
            x.views()
        } else {
            let opts = (Kind::BFloat16, self.dev);
            let win = (0..self.layers.len()).map(|_| Tensor::zeros([c.window, c.head_dim], opts)).collect();
            let mut cstate = HashMap::new();
            for (s,r) in sources {
                if r > 1 {
                    cstate.insert(s, (Tensor::zeros([r, c.head_dim], (Kind::Float, self.dev)), Tensor::full([r, c.head_dim], f64::NEG_INFINITY, (Kind::Float, self.dev))));
                }
            }
            let mtp_win = self.mtp.as_ref().map_or(vec![], |m| (0..m.layers.len()).map(|_| Tensor::zeros([c.window, c.head_dim], opts)).collect());
            (win, mtp_win, cstate)
        };
        Seq { fixed, pos: 0, win, ckv: HashMap::new(), ikv: HashMap::new(), cstate, comp_log: HashMap::new(), mtp_win, hist: Vec::new(), cap: 0, hw: 0, dec_pos: 0, ced_tail: None, ced_cnt: None, vis: None,
              ck_req: Vec::new(), ck_cap: Default::default() }
    }
    /// The sequence's compressed KV / index keys are `views` (kv_arrays order; e.g. its KV pool lease), its capacity
    /// `cap` tokens. Rows already written stay (a grown lease keeps them).
    pub fn attach_kv(&self, seq: &mut Seq, views: &[Tensor], cap: i64) {
        for (i, s) in self.kv_srcs().into_iter().enumerate() {
            seq.ckv.insert(s, views[2 * i].shallow_clone());
            seq.ikv.insert(s, views[2 * i + 1].shallow_clone());
        }
        seq.cap = cap;
    }
    /// Back to a fresh sequence's state in place (same tensors: KV pool views stay): the fixed-size state reset and
    /// the written compressed rows zeroed, so the sequence equals a new_seq of its capacity.
    pub fn reset_seq(&self, seq: &mut Seq) { self.reset_seq_keeping_prefix(seq, 0); }
    /// Reset sequence state while preserving already-valid compressed KV/index rows for the first `keep_tokens` tokens
    /// (used by incremental pcache restore when the target store already holds matching prefix segments).
    pub fn reset_seq_keeping_prefix(&self, seq: &mut Seq, keep_tokens: i64) {
        if let Some(x) = &mut seq.fixed { x.reset(); }
        else {
            for w in seq.win.iter_mut() { let _ = w.zero_(); }
            for w in seq.mtp_win.iter_mut() { let _ = w.zero_(); }
            for (k, sc) in seq.cstate.values_mut() { let _ = k.zero_(); let _ = sc.fill_(f64::NEG_INFINITY); }
        }
        self.reset_replacing_fixed(seq, keep_tokens);
    }
    /// Clear old mutable state and unwritten suffixes. A private prefill
    /// copy overwrites all rings and compressor groups on this stream,
    /// so it can skip zeroing those fixed-size tensors first.
    pub(super) fn reset_replacing_fixed(&self, seq: &mut Seq, keep_tokens: i64) {
        let c = &self.c;
        let kt = keep_tokens.max(0);
        for (&s, t) in seq.ckv.iter_mut() {
            let keep_rows = (kt / c.compress[s]).min(t.size()[0]);
            let n = (seq.pos.max(seq.hw) / c.compress[s] + 1).min(t.size()[0]);
            if n > keep_rows {
                let _ = t.narrow(0, keep_rows, n - keep_rows).zero_();
                let _ = seq.ikv.get_mut(&s).unwrap().narrow(0, keep_rows, n - keep_rows).zero_();
            }
        }
        seq.pos = 0;
        seq.hw = 0;
        seq.dec_pos = 0;
        seq.hist.clear();
        seq.comp_log.clear();
        seq.ced_tail = None;
        seq.ced_cnt = None;
        seq.ck_req.clear();
        seq.ck_cap.clear();
    }

    /// The prefix cache's row arrays of `seq` (ds41/pcache.rs): per KV source (ascending) its compressed KV and index
    /// keys, one row per ratio tokens, complete groups only (the open group is in the fixed part).
    pub fn pcache_rows(&self, seq: &Seq) -> Vec<crate::pcache_core::Rows> {
        let c = &self.c;
        self.kv_srcs().into_iter().flat_map(|s| {
            let r = c.compress[s];
            [crate::pcache_core::Rows { name: format!("ckv.{s}"), t: seq.ckv[&s].shallow_clone(), div: r, ceil: false },
             crate::pcache_core::Rows { name: format!("ikv.{s}"), t: seq.ikv[&s].shallow_clone(), div: r, ceil: false }]
        }).collect()
    }
    /// The prefix cache's fixed regions and header fields of `seq`: window rings, compressor groups, DSpark windows,
    /// CED tail, n-gram history (host); pos, dec_pos, ced_end.
    // Validate in the same dictionary domain as ced_rows. The caller has
    // already compared raw ids, which cannot be inferred from compressed ids.
    pub(super) fn valid_encoder(&self, seq: &Seq, ids: &[i64], hist: &[i64], image: bool) -> bool {
        let n = seq.pos;
        let w = n.min(self.c.window);
        let Some((h, pm, end)) = seq.ced_tail.as_ref() else { return false };
        if n <= 0 || ids.len() as i64 != n || *end != n ||
            h.kind() != Kind::BFloat16 || h.size() != [w, self.c.hc, self.c.dim] ||
            pm.kind() != Kind::Float || pm.size() != [w, self.c.hc] { return false; }
        match &seq.ced_cnt {
            Some((c, pos)) if *pos != n || c.kind() != Kind::Int || c.size() != [w] => return false,
            None if super::kern::inv_cnt_on() && gate_cnt().is_some() => return false,
            _ => (),
        }
        // The leader additionally requires byte-identical RGB and geometry.
        // Only a local, sealed image frame can authorize salted positions.
        if image {
            return ids.len() == hist.len() && !super::stable_prefill::plain(ids)
                && self.hash.as_ref().is_some_and(|hs| ids.iter().zip(hist).all(|(&a,&b)|hs.compress(a)==b));
        }
        self.hash.as_ref().is_some_and(|hs| super::stable_prefill::valid_history(ids, hist, |t| hs.compress(t)))
    }

    pub fn pcache_fixed(&self, seq: &Seq, encoder: bool) -> (Vec<(String, crate::pcache_core::Part)>, serde_json::Map<String, serde_json::Value>) {
        use crate::pcache_core::Part;
        let dec = if encoder { 0 } else { seq.dec_pos };
        let mut f = if let Some(x) = &seq.fixed {
            let (win, mut groups, mtp) = x.capture(seq, self.pcache_rings(seq.win.len(), dec, seq.pos) as i64, encoder);
            let mut out = vec![("win".to_string(), Part::Dev(win))];
            for s in self.kv_srcs() {
                if let Some((k,sc)) = groups.remove(&s) {
                    out.push((format!("csk.{s}"), Part::Dev(k)));
                    out.push((format!("css.{s}"), Part::Dev(sc)));
                }
            }
            if let Some(w) = mtp { out.push(("mtp_win".into(), Part::Dev(w))); }
            out
        } else {
            let wins: Vec<Tensor> = seq.win.iter().map(|t| t.shallow_clone()).collect();
            let mut f = vec![("win".to_string(), Part::Dev(self.pcache_win(&wins, dec, seq.pos)))];
            // the compressor groups as copies: the writer reads the device parts after this stream's event, while the next
            // step already updates the live state in place (a shallow clone saved whatever it held by then)
            for s in self.kv_srcs() {
                if let Some((k, sc)) = seq.cstate.get(&s) { f.push((format!("csk.{s}"), Part::Dev(k.copy()))); f.push((format!("css.{s}"), Part::Dev(sc.copy()))); }
            }
            if !encoder && !seq.mtp_win.is_empty() { f.push(("mtp_win".into(), Part::Dev(Tensor::stack(&seq.mtp_win, 0)))); }
            f
        };
        let mut meta = serde_json::Map::new();
        meta.insert("pos".into(), serde_json::json!(seq.pos));
        meta.insert("dec_pos".into(), serde_json::json!(dec));
        if let Some((th, tp, end)) = &seq.ced_tail {
            f.push(("ced_h".into(), Part::Dev(th.shallow_clone())));
            f.push(("ced_pm".into(), Part::Dev(tp.shallow_clone())));
            meta.insert("ced_end".into(), serde_json::json!(end));
            // the tail's encoder counts (clamp count gate, DS41_INV_CNT)
            if let Some((cc, ce)) = seq.ced_cnt.as_ref().filter(|x| x.1 == *end) { let _ = ce; f.push(("ced_cnt".into(), Part::Dev(cc.shallow_clone()))); }
        }
        let hb: Vec<u8> = seq.hist.iter().flat_map(|t| t.to_le_bytes()).collect();
        f.push(("hist".into(), Part::Host { kind: Kind::Int64, shape: vec![seq.hist.len() as i64], bytes: std::sync::Arc::new(hb) }));
        if let Some(cache) = &self.expert_cache {
            let hot = cache.snapshot_hot_keys(48);
            if !hot.is_empty() {
                meta.insert("hot_experts".into(), serde_json::json!(hot));
            }
        }
        (f, meta)
    }
    /// The fixed regions and header fields of a checkpoint at position `p` inside the prefill chunk `seq` just ran
    /// (captured state `cap`): None unless it is complete (a CED encoder-only chunk with every encoder layer captured).
    pub fn pcache_fixed_at(&self, seq: &Seq, p: i64, cap: &Capture, encoder: bool) -> Option<(Vec<(String, crate::pcache_core::Part)>, serde_json::Map<String, serde_json::Value>)> {
        use crate::pcache_core::Part;
        let enc = self.c.n_layers / 2;
        let (ch, cp) = cap.ced.as_ref()?;
        let dec = if encoder { 0 } else { seq.dec_pos };
        if p >= seq.pos || dec > p || (0..enc.min(self.layers.len())).any(|l| !cap.win.contains_key(&l)) { return None; }
        let win: Vec<Tensor> = (0..seq.win.len()).map(|l| cap.win.get(&l).map_or_else(|| seq.win[l].shallow_clone(), |t| t.shallow_clone())).collect();
        let mut f = vec![("win".to_string(), Part::Dev(self.pcache_win(&win, dec, p)))];
        for s in self.kv_srcs() {
            if seq.cstate.contains_key(&s) { let (k, sc) = cap.cs.get(&s)?; f.push((format!("csk.{s}"), Part::Dev(k.shallow_clone()))); f.push((format!("css.{s}"), Part::Dev(sc.shallow_clone()))); }
        }
        if !encoder && !seq.mtp_win.is_empty() { f.push(("mtp_win".into(), Part::Dev(Tensor::stack(&seq.mtp_win, 0)))); }
        f.push(("ced_h".into(), Part::Dev(ch.shallow_clone())));
        f.push(("ced_pm".into(), Part::Dev(cp.shallow_clone())));
        if let Some(cc) = &cap.cnt { f.push(("ced_cnt".into(), Part::Dev(cc.shallow_clone()))); }
        let mut meta = serde_json::Map::new();
        meta.insert("pos".into(), serde_json::json!(p));
        meta.insert("dec_pos".into(), serde_json::json!(dec));
        meta.insert("ced_end".into(), serde_json::json!(p));
        let hb: Vec<u8> = seq.hist[..p as usize].iter().flat_map(|t| t.to_le_bytes()).collect();
        f.push(("hist".into(), Part::Host { kind: Kind::Int64, shape: vec![p], bytes: std::sync::Arc::new(hb) }));
        Some((f, meta))
    }
    /// The window rings a checkpoint at `p` stores (stacked): the encoder layers' only when the decoder last ran a full
    /// window before p (dec_pos + window <= p). Its rings are then never read again: the next prompt's closing replay
    /// starts at most a window before its end, i.e. after dec_pos, so it is the bounded one (window attention truncated
    /// to the replayed rows) and rewrites them (prefill_ced). Saves the 20 decoder rings (2.6 MB) of most fork
    /// checkpoints; a prompt's own end (dec_pos == pos) keeps all.
    fn pcache_win(&self, win: &[Tensor], dec_pos: i64, p: i64) -> Tensor {
        Tensor::stack(&win[..self.pcache_rings(win.len(),dec_pos,p)], 0)
    }
    fn pcache_rings(&self, n: usize, dec_pos: i64, p: i64) -> usize {
        let enc = self.c.n_layers / 2;
        if dec_pos + self.c.window <= p { enc.min(n) } else { n }
    }
    /// Installs a restored checkpoint into `seq`, whose rows (pcache_rows) already hold the restored rows and were reset
    /// before (reset_seq).
    pub fn pcache_install(&self, seq: &mut Seq, l: crate::pcache_core::Loaded) -> Result<(), String> {
        self.install_checkpoint(seq, l, false)
    }

    pub(super) fn install_checkpoint(&self, seq: &mut Seq, l: crate::pcache_core::Loaded, image: bool) -> Result<(), String> {
        let encoder = super::stable_prefill::encoder_checkpoint(l.which);
        if image && !encoder { return Err("image checkpoint requires encoder state".into()); }
        let mut o = l.owned;
        let pos = l.meta["pos"].as_i64().ok_or("pos")?;
        if pos != l.ids.len() as i64 || pos >= seq.cap { return Err(format!("position {pos} for {} ids, capacity {}", l.ids.len(), seq.cap)); }
        let win = o.remove("win").ok_or("win")?;
        let dec_pos = l.meta["dec_pos"].as_i64().ok_or("dec_pos")?;
        // all rings, or the encoder's (pcache_win) with the decoder's left as reset (never read before rewritten)
        let enc = self.c.n_layers / 2;
        if win.dim() != 3 || win.kind() != Kind::BFloat16 ||
            win.size()[1..] != seq.win[0].size()[..] { return Err("window layout".into()); }
        if encoder && (dec_pos != 0 || pos < self.c.window || win.size()[0] != enc as i64
            || o.contains_key("mtp_win")) { return Err("encoder checkpoint layout".into()); }
        let all = win.size()[0] == seq.win.len() as i64;
        if !all && !(win.size()[0] == enc as i64 && dec_pos + self.c.window <= pos) { return Err("window layers".into()); }
        if let Some(a) = &mut seq.fixed { a.install(&win,false)?; }
        else {
            for (i,w) in seq.win.iter_mut().enumerate().take(win.size()[0] as usize) { w.copy_(&win.get(i as i64)); }
        }
        for (&s, (k, sc)) in seq.cstate.iter_mut() {
            for (key, dst) in [("csk", k), ("css", sc)] {
                let src = o.remove(&format!("{key}.{s}")).ok_or(key)?;
                if src.kind() != dst.kind() || src.size() != dst.size() { return Err("compressor layout".into()); }
                dst.copy_(&src);
            }
        }
        // pc_restore_begin cleared all decoder/draft rings. An encoder
        // entry deliberately omits them. The native closing pass reseeds both.
        if !encoder && !seq.mtp_win.is_empty() {
            // entries written without the DSpark stages do not seed them: not usable
            let mw = o.remove("mtp_win").ok_or("mtp_win")?;
            if let Some(a) = &mut seq.fixed { a.install(&mw,true)?; }
            else {
                for (i,w) in seq.mtp_win.iter_mut().enumerate() { w.copy_(&mw.get(i as i64)); }
            }
        }
        let hist = o.remove("hist").ok_or("hist")?;
        if encoder && (hist.kind() != Kind::Int64 || hist.size() != [pos]) { return Err("history shape".into()); }
        seq.hist = Vec::<i64>::try_from(hist).map_err(|e| e.to_string())?;
        seq.pos = pos;
        seq.hw = pos;
        seq.dec_pos = dec_pos;
        if let Some(cache) = &self.expert_cache {
            if let Some(arr) = l.meta.get("hot_experts").and_then(|v| v.as_array()) {
                let keys: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
                cache.prefetch_keys_async(&keys, 16);
            }
        }
        seq.ced_tail = match (o.remove("ced_h"), o.remove("ced_pm"), l.meta["ced_end"].as_i64()) {
            (Some(th), Some(tp), Some(end)) => Some((th, tp, end)),
            _ => None,
        };
        // the tail's encoder counts (DS41_INV_CNT); an entry without them (saved with DS41_INV_CNT=0) restores none
        seq.ced_cnt = match (o.remove("ced_cnt"), &seq.ced_tail) {
            (Some(cc), Some((th, _, end))) if cc.dim() == 1 && th.dim() == 3 && cc.size()[0] == th.size()[0] => Some((cc, *end)),
            _ => None,
        };
        if encoder && !self.valid_encoder(seq, &l.ids, &seq.hist, image) {
            return Err("invalid encoder tail, counters or Engram history".into());
        }
        Ok(())
    }

    /// Embedding of `ids` [T] (vocabulary rows of this rank, summed across ranks).
    pub(super) fn embed(&self, ids: &Tensor) -> Tensor { self.embed_vis(ids, None, false) }
    /// `embed` with image rows (rank 0: chunk offsets, rows [k, dim] FP32) written before the sum: a salted placeholder
    /// is outside every rank's vocabulary slice, so every rank holds zeros there and the sum is the image row.
    /// `has_img` MUST be derived identically on every rank (e.g. salted placeholders in `ids`), never from `vis.is_some()`
    /// (which is true on rank 0 only), so every rank issues the exact same collective wire format.
    pub(super) fn embed_vis(&self, ids: &Tensor, vis: Option<(Vec<i64>, Tensor)>, has_img: bool) -> Tensor {
        if !has_img && vis.is_none() && ops_fused() && self.embed.kind() == Kind::BFloat16 && self.embed.is_contiguous() {
            if ids.size()[0] <= 64 {
                let eb = super::kern::embed_slice_b16(&self.embed, ids, self.sp.v0, self.sp.v1 - self.sp.v0);
                if self.sp.world <= 1 { return eb; }
                if let Some(out) = ar_b16_wire(&eb) { return out; }
                return ar_bf16(eb.to_kind(Kind::Float).contiguous());
            }
            let e = super::kern::embed_slice_f32(&self.embed, ids, self.sp.v0, self.sp.v1 - self.sp.v0);
            return ar_bf16(e);
        }
        let local = ids - self.sp.v0;
        let ok = local.ge(0).logical_and(&local.lt(self.sp.v1 - self.sp.v0));
        let rows = self.embed.index_select(0, &local.clamp(0, self.sp.v1 - self.sp.v0 - 1));
        let e = rows.to_kind(Kind::Float) * ok.unsqueeze(-1).to_kind(Kind::Float);
        let mut e = e.contiguous();
        if let Some((offs, r)) = vis { let _ = e.index_copy_(0, &Tensor::from_slice(&offs).to_device(self.dev), &r); }
        crate::tp::allreduce(&e);
        bf16(e)
    }
    /// The sequence-parallel encoder's input rows (encoder_sp_parts): this rank's rows of every part, [l, hc, dim] each
    /// (rows past the part: zeros), from a BF16 row reduce-scatter of every rank's vocabulary-slice partial instead of
    /// embed's FP32 all-reduce of all rows and their copies (one rank holds each row, so both sums are the row exactly;
    /// the same partials summed in rank order). DS41_SP_EMBED_RS=0: embed of all rows as before.
    fn sp_embed_rs_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS41_SP_EMBED_RS").map_or(true, |v| v != "0"))
    }
    fn sp_embed_partial(&self, ids: &Tensor) -> Tensor {
        let local = ids - self.sp.v0;
        let ok = local.ge(0).logical_and(&local.lt(self.sp.v1 - self.sp.v0));
        let rows = self.embed.index_select(0, &local.clamp(0, self.sp.v1 - self.sp.v0 - 1));
        (rows * ok.unsqueeze(-1).to_kind(Kind::BFloat16)).contiguous()
    }
    fn sp_embed_parts(&self, ids: &[i64], parts: &[SpPart]) -> Option<embed_first::Embeddings> {
        if !Self::sp_embed_rs_on() { return None; }
        let dense = || {
            let e = self.sp_embed_partial(&super::kern::upload_i64(ids, self.dev));
            parts.iter().map(|&(a, n, l, _, _)| sp_rs(&e.narrow(0, a, n), l).unsqueeze(1).repeat([1, self.c.hc, 1])).collect::<Vec<_>>()
        };
        let Some(v) = embed_unique::expand(self, ids, parts) else { return Some(embed_first::Embeddings { residuals: dense().into_iter().map(HcStreams::from).collect(), dict: None }); };
        if embed_unique::mode() == 2 { embed_unique::check(&v.residuals, &dense()); }
        Some(v)
    }

    /// Logits [T, vocab] FP32 of the final hidden states x [T, dim] (rank slices assembled by a zero-padded sum).
    pub fn logits(&self, x: &Tensor) -> Tensor { self.logits_full(&self.logits_local(x)) }
    /// This rank's vocabulary slice [T, v1 - v0] of the logits (the head's rows of this rank).
    pub fn logits_local(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        if let Some(hc) = &self.head_c12 {
            if gemv_on() || self.head.size()[0] == 0 {
                // (16-row chunks also under DS41_GEMV32: one 17..32-row call of the head is FMA-bound, slower than 16 + rest,
                // ds41-kernel-test w32 24 rows 3390 vs 3120 us; bit-exact to BF16 for all m)
                let parts: Vec<Tensor> = (0..m).step_by(16).map(|r| super::kern::bf16_gemv_c12(&x.narrow(0, r, 16.min(m - r)), hc)).collect();
                return if parts.len() == 1 { parts.into_iter().next().unwrap() } else { Tensor::cat(&parts, 0) };
            }
        }
        if gemv_on() && m <= 64 {
            let parts: Vec<Tensor> = (0..m).step_by(16).map(|r| super::kern::bf16_gemv(&x.narrow(0, r, 16.min(m - r)), &self.head)).collect();
            if parts.len() == 1 { parts.into_iter().next().unwrap() } else { Tensor::cat(&parts, 0) }
        } else { x.to_kind(Kind::Float).matmul(&self.head.to_kind(Kind::Float).tr()) }
    }
    /// The full logits from every rank's slice (a zero-padded sum: exact; a collective, every rank calls it).
    pub fn logits_full(&self, local: &Tensor) -> Tensor {
        if self.sp.world == 1 { return local.shallow_clone(); }
        let full = Tensor::zeros([local.size()[0], self.c.vocab], (Kind::Float, self.dev));
        full.narrow(1, self.sp.v0, self.sp.v1 - self.sp.v0).copy_(local);
        crate::tp::allreduce(&full);
        full
    }

    pub(super) fn hc_mixes(&self, h: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor) -> (Tensor, Tensor, Tensor) {
        if hc_fused() { return super::kern::hc_mix(h, f, scale, base, self.c.norm_eps, self.c.hc_eps, self.c.hc_iters); }
        let t = h.size()[0];
        let x = h.reshape([t, -1]).to_kind(Kind::Float);
        let rs = (x.square().mean_dim([-1].as_slice(), true, Kind::Float) + self.c.norm_eps).rsqrt();
        let mixes = x.matmul(&f.tr()) * rs;
        ops::hc_split_sinkhorn(&mixes, scale, base, self.c.hc, self.c.hc_iters, self.c.hc_eps)
    }
    /// `hc_mixes` as side jobs of the next two MX GEMVs (DS41_HC_JOBS, default on; kern::hc_mix_jobs), else at once.
    pub(super) fn hc_mixes_jobs(&self, h: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor) -> (Tensor, Tensor, Tensor) {
        static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *E.get_or_init(|| std::env::var("DS41_HC_JOBS").map_or(true, |v| v != "0"));
        if on && hc_fused() && gemv_on() && mx_gemv_ok(h.size()[0], self.c.dim, self.c.dim) {
            if let Some(m) = super::kern::hc_mix_jobs(h, f, scale, base, self.c.norm_eps, self.c.hc_eps, self.c.hc_iters) { return m; }
        }
        self.hc_mixes(h, f, scale, base)
    }
    pub(super) fn hc_pre(h: &Tensor, pre: &Tensor) -> Tensor {
        if hc_fused() { return super::kern::hc_pre(h, pre); }
        bf16((pre.unsqueeze(-1) * h.to_kind(Kind::Float)).sum_dim_intlist([1].as_slice(), false, Kind::Float))
    }
    /// y[k] = post[k] x + sum_j comb[j][k] res[j]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_post_pre_sum(xs: &[&Tensor], res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor) -> (Tensor, Tensor) {
        super::kern::hc_post_pre_sum(xs, res, post, comb, pre)
    }
    /// The hyper-connection boundary of the encoder: hc_post (over the ranks' partial sums xs) + hc_pre, and the next mixes
    /// with (f, scale, base) over `rows` rows when the fused kernel ran (DS41_PF_HC_FUSE; else the caller's hc_mix_as).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn hc_close_open(&self, xs: &[&Tensor], rows: i64, res: &HcStreams, post: &Tensor, comb: &Tensor, pre: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor, emit: super::kern::HcEmit)
                     -> (HcStreams, Tensor, Option<(Tensor, Tensor, Tensor)>) {
        if pf_hc_fuse() && hc_fused() {
            let c = &self.c;
            if let Some((y, p, m)) = super::kern::hc_boundary(xs, rows, res, post, comb, pre, f, scale, base, c.norm_eps, c.hc_eps, c.hc_iters, emit) { return (y, p, Some(m)); }
        }
        let res = res.dense();
        let (y, p) = if xs.len() == 1 { Self::hc_post_pre(xs[0], res, post, comb, pre) } else { Self::hc_post_pre_sum(xs, res, post, comb, pre) };
        (y.into(), p, None)
    }
    pub(super) fn hc_post_pre(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor) -> (Tensor, Tensor) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if hc_fused() && *ON.get_or_init(|| std::env::var("DS41_HC_POST_PRE").map_or(true, |v| v != "0")) {
            return super::kern::hc_post_pre(x, res, post, comb, pre);
        }
        let y = Self::hc_post(x, res, post, comb);
        let p = Self::hc_pre(&y, pre);
        (y, p)
    }
    pub(super) fn hc_post(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor) -> Tensor {
        if hc_fused() { return super::kern::hc_post(x, res, post, comb); }
        let a = post.unsqueeze(-1) * x.to_kind(Kind::Float).unsqueeze(1);
        let b = (comb.unsqueeze(-1) * res.to_kind(Kind::Float).unsqueeze(2)).sum_dim_intlist([1].as_slice(), false, Kind::Float);
        bf16(a + b)
    }
    pub(super) fn hc_post_into(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, y_dst: &Tensor) {
        if hc_fused() {
            super::kern::hc_post_into(x, res, post, comb, y_dst);
            return;
        }
        let y = Self::hc_post(x, res, post, comb);
        let _ = y_dst.shallow_clone().copy_(&y);
    }
    pub(super) fn hc_post_pre_into(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor, y_dst: &Tensor, pre_dst: &Tensor) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if hc_fused() && *ON.get_or_init(|| std::env::var("DS41_HC_POST_PRE").map_or(true, |v| v != "0")) {
            super::kern::hc_post_pre_into(x, res, post, comb, pre, y_dst, pre_dst);
            return;
        }
        let (y, p) = Self::hc_post_pre(x, res, post, comb, pre);
        let _ = y_dst.shallow_clone().copy_(&y);
        let _ = pre_dst.shallow_clone().copy_(&p);
    }

    /// The image-row mask of positions [a, b) (bool on the device), None when none of them is an image position: image
    /// positions are the DEAD entries of the n-gram history (salted placeholders, engram::Hash::compress).
    fn image_rows(&self, seq: &Seq, a: i64, b: i64) -> Option<Tensor> {
        let h = seq.hist.get(a as usize..b as usize)?;
        if !h.contains(&engram::DEAD) { return None; }
        let m: Vec<bool> = h.iter().map(|&t| t == engram::DEAD).collect();
        Some(Tensor::from_slice(&m).to_device(self.dev))
    }

    /// DS41_ENGRAM_EARLY=1 (default off): at the start of a speculative round (before the draft), warm the page cache
    /// with the engram rows of each sequence's pending token -- the verify's first row, whose n-gram is known before the
    /// draft (the draft rows' n-grams are not). The verify still gathers every row itself (rows_graph: the same rows,
    /// the same bytes); only the cold-page faults of the first rows move ahead, under the draft (~3.5 ms).
    /// MoE-SpeQ early L0 (+ L1 coact) NVMe expert prefetch overlapping MTP drafting.
    pub(super) fn prefetch_layer0_early(&self, toks: &[i64]) {
        if let Some(cache) = &self.expert_cache {
            if super::expert_cache::early_l0_on() {
                cache.prefetch_layer0_tokens(toks);
            }
        }
    }
    pub(super) fn engram_early(&self, seqs: &[&mut Seq], toks: &[i64]) {
        static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*E.get_or_init(|| std::env::var("DS41_ENGRAM_EARLY").is_ok_and(|v| v == "1")) { return; }
        let Some(hs) = &self.hash else { return };
        let mut rows = vec![Vec::new(); hs.layer_ids.len()];
        for (s, &t) in seqs.iter().zip(toks) {
            let n = s.hist.len();
            let mut h: Vec<i64> = s.hist[n.saturating_sub(hs.max_ngram() - 1)..].to_vec();
            h.push(hs.compress(t));
            hs.at_into(&h, &mut rows);
        }
        for (li, &l) in hs.layer_ids.iter().enumerate() {
            if self.layers.iter().any(|x| x.id == l) { engram::warm(&self.tables, l, std::mem::take(&mut rows[li]), hs.head_dim); }
        }
    }

    /// Appends `ids` to the sequence's n-gram history; the engram hash ids [engram layer][T * cols].
    pub(super) fn push_hashes(&self, seq: &mut Seq, ids: &[i64]) -> Vec<Vec<i64>> {
        let Some(hs) = &self.hash else { return Vec::new() };
        let mut hashes = vec![Vec::with_capacity(ids.len() * hs.cols()); hs.layer_ids.len()];
        for &id in ids {
            seq.hist.push(hs.compress(id));
            let n = seq.hist.len();
            hs.at_into(&seq.hist[n.saturating_sub(4)..], &mut hashes);
        }
        hashes
    }

    /// Computes engram hash ids for every node of `tree` using each node's exact ancestor token chain
    /// (without mutating `seq.hist`; `commit_tree` pushes the accepted path later).
    pub(super) fn hashes_tree(&self, seq: &Seq, tree: &super::tree::VerifyTree) -> Vec<Vec<i64>> {
        let Some(hs) = &self.hash else { return Vec::new() };
        let mut hashes = vec![Vec::with_capacity(tree.len() * hs.cols()); hs.layer_ids.len()];
        let mut ctx = [0i64; 4];
        for u in 0..tree.len() {
            let anc = tree.ancestors(u);
            let take_anc = anc.len().min(4);
            let need_hist = 4 - take_anc;
            let h0 = seq.hist.len().saturating_sub(need_hist);
            let mut len = 0usize;
            for &h in &seq.hist[h0..] {
                ctx[len] = h;
                len += 1;
            }
            for &a in &anc[anc.len() - take_anc..] {
                ctx[len] = hs.compress(tree.ids[a]);
                len += 1;
            }
            hs.at_into(&ctx[..len], &mut hashes);
        }
        hashes
    }

    fn issue_sp_rows(&self, hs: &engram::Hash, rows: &engram::spans::Local, parts: &[SpPart], ensure: bool) {
        for (&layer, r) in hs.layer_ids.iter().zip(rows) {
            if self.layers.iter().any(|x| x.id == layer) {
                if let Some(n) = engram_pipe::cut(layer, parts, r.len(), hs.cols()) {
                    let cut = n * hs.cols();
                    for span in [0..cut, cut..r.len()] {
                        engram::io::prefetch_range(&self.tables, layer, r.clone(), span, hs.head_dim, ensure);
                    }
                } else {
                    engram::io::prefetch_shared(&self.tables, layer, r.clone(), hs.head_dim, ensure);
                }
            }
        }
    }

    /// Commit all compressed ids but evaluate only the locally consumed n-grams.
    /// A missed/cancelled lookahead is harmless: rebuild from the committed sequence.
    fn ced_rows(&self, seq: &mut Seq, ids: &[i64], plan: Option<&[SpPart]>, enc: usize) -> engram::spans::Rows {
        use engram::spans::{self, Rows};
        if let (Some(hs), Some(parts)) = (&self.hash, plan) {
            if spans::supported(hs, enc, ids.len(), parts) {
                let prepared = self.engram_plans.borrow_mut().take(&seq.hist, ids, parts);
                if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") {
                    eprintln!("[ds41-engram] spans {} {}/{} positions", if prepared.is_some() { "reused" } else { "built" },
                        parts.iter().map(|p| p.4).sum::<i64>(), ids.len());
                }
                let p = prepared.unwrap_or_else(|| spans::Plan::build(hs, &seq.hist, ids, parts));
                let rows = p.commit(&mut seq.hist);
                self.issue_sp_rows(hs, &rows, parts, true);
                return Rows::Local(rows);
            }
        }
        Rows::Full(self.push_hashes(seq, ids))
    }

    /// Start the next chunk's row gathers using its actual left context.
    pub fn engram_prefetch(&self, prev: &[i64], next: &[i64]) {
        self.engram_prefetch_step(prev, next, false);
    }
    pub(super) fn engram_prefetch_step(&self, prev: &[i64], next: &[i64], resume: bool) {
        let Some(hs) = &self.hash else { return };
        let enc = self.c.n_layers / 2;
        let cols = hs.cols();
        let sub = ced_sub();
        let has_img = next.iter().any(|&x| crate::mm_canvas::is_salted(x));
        let pairable = |p: &[i64]| { let t = p.len() as i64; self.sp_eligible(t, enc) && overlap_rows() > 0 && t >= 2 * overlap_rows() && t / 2 > 64 };
        let emit = |off: usize, len: usize, plan: Option<Vec<(i64, i64, i64, i64, i64)>>| {
            let mut hist: Vec<i64> = prev.iter().chain(&next[..off]).rev().take(3).map(|&id| hs.compress(id)).collect();
            hist.reverse();
            let ids = &next[off..off + len];
            if let Some(p) = &plan {
                if !has_img && engram::spans::supported(hs, enc, len, p) {
                    let prepared = engram::spans::Plan::build(hs, &hist, ids, p);
                    self.issue_sp_rows(hs, &prepared.rows, p, false);
                    self.engram_plans.borrow_mut().remember(prepared);
                    return;
                }
            }
            let mut per: Vec<_> = hs.layer_ids.iter().map(|_| Vec::with_capacity(len * cols)).collect();
            for &id in ids {
                hist.push(hs.compress(id));
                hs.at_into(&hist[hist.len().saturating_sub(4)..], &mut per);
            }
            let rows: Vec<_> = hs.layer_ids.iter().copied().zip(per)
                .filter(|(l, _)| self.layers.iter().any(|x| x.id == *l))
                .map(|(l, r)| match &plan {
                    Some(p) if l < enc => (l, Self::sp_local_rows(p, &r, cols)),
                    _ => (l, r),
                }).collect();
            engram::prefetch(&self.tables, rows, hs.head_dim);
        };
        if sub == 0 || next.len() <= sub {
            let plan = self.sp_piece_plan(next.len() as i64, has_img, resume);
            emit(0, next.len(), plan);
            return;
        }
        let pieces: Vec<&[i64]> = next.chunks(sub).collect();
        let grp = ced_group();
        let (mut i, mut off) = (0usize, 0usize);
        while i < pieces.len() {
            let a = pieces[i];
            if !has_img && grp >= 2 && i + 1 < pieces.len() && pairable(a) {
                let mut k = 1usize;
                while k < grp && i + k < pieces.len() && pairable(pieces[i + k]) { k += 1; }
                if k >= 2 {
                    let mut plan = Vec::new();
                    let mut gl = 0i64;
                    for ch in &pieces[i..i + k] {
                        if let Some(pc) = self.sp_plan(ch.len() as i64) {
                            plan.extend(pc.into_iter().map(|(x, n, l, lo, nr)| (gl + x, n, l, lo, nr)));
                        }
                        gl += ch.len() as i64;
                    }
                    let exp = (!plan.is_empty()).then(|| self.sp_expand_parts(&plan, false).0);
                    emit(off, gl as usize, exp);
                    off += gl as usize;
                    i += k;
                    continue;
                }
            }
            let a_has_img = a.iter().any(|&x| crate::mm_canvas::is_salted(x));
            let plan = self.sp_plan(a.len() as i64).map(|p| self.sp_expand_parts(&p, a_has_img).0);
            emit(off, a.len(), plan);
            off += a.len();
            i += 1;
        }
    }

    /// Logits [1, vocab] FP32 of the last of `ids` appended to `seq`: one token through the decode graphs, otherwise
    /// (several tokens, DS41_GRAPH=0, DS41_PARITY=1, DS41_DUMP_LAYERS) the eager forward.
    pub fn step_logits(&self, seq: &mut Seq, ids: &[i64]) -> Tensor {
        if ids.len() == 1 { return self.decode_logits(&mut [seq], ids); }
        let last = ids.len() as i64 - 1;
        let x = self.forward(seq, ids, Some(&[last]));
        self.logits(&x)
    }

    /// One token for each sequence (ids[i] appended to seqs[i]) in one batch: logits [B, vocab] FP32.
    pub fn decode_logits(&self, seqs: &mut [&mut Seq], ids: &[i64]) -> Tensor {
        assert_eq!(seqs.len(), ids.len());
        if graph_on() && !parity() && dump_layers().is_empty() { return self.decode_graph(seqs, ids); }
        let rows: Vec<Tensor> = seqs.iter_mut().zip(ids).map(|(s, &id)| { let x = self.forward(s, &[id], None); self.logits(&x) }).collect();
        Tensor::cat(&rows, 0)
    }

    fn decode_graph(&self, seqs: &mut [&mut Seq], ids: &[i64]) -> Tensor {
        let per: Vec<Vec<i64>> = ids.iter().map(|&i| vec![i]).collect();
        self.logits_full(&self.rows_graph(seqs, &per, false).0)
    }

    /// Several rows for each sequence (ids[b] appended to seqs[b], committed) through CUDA graphs keyed by the rows per
    /// sequence: logits [R, vocab] FP32 of every row (sequences in order), and with the DSpark stages loaded the target
    /// hidden rows [R, 3 dim]. Single-token decode (rows 1 each) and speculative verification (1 + drafts) both use it;
    /// the middle runs per sequence on its rows (a chunk of attn_mid).
    pub fn forward_rows(&self, seqs: &mut [&mut Seq], ids: &[Vec<i64>]) -> (Tensor, Option<Tensor>) {
        let (lg, hid) = self.forward_rows_local(seqs, ids);
        (self.logits_full(&lg), hid)
    }
    /// Whether certified coarse verify head (`DS41_VERIFY_HEAD_COARSE`) is available for this model.
    pub fn head_c6_ready(&self) -> bool { self.head_c6.is_some() }

    /// Run `f` skipping `fin_head` so `forward_trees_local` / `forward_rows_local` returns final hidden `x_out [R, dim]`
    /// instead of `[R, v1 - v0]` logits (paired with `sample_rows_from_x`).
    pub fn with_skip_head<T>(&self, f: impl FnOnce() -> T) -> T {
        let old = SKIP_HEAD.with(|c| c.replace(true));
        let r = f();
        SKIP_HEAD.with(|c| c.set(old));
        r
    }

    /// forward_rows with this rank's vocabulary slice of the logits [R, v1 - v0] (Model::sample_rows samples from it with
    /// every rank taking part; logits_full assembles the full rows). The decode / verify graphs end with the slice.
    pub fn forward_rows_local(&self, seqs: &mut [&mut Seq], ids: &[Vec<i64>]) -> (Tensor, Option<Tensor>) {
        if graph_on() && !parity() && dump_layers().is_empty() { return self.rows_graph(seqs, ids, false); }
        let mut lg = Vec::new();
        let mut hid = Vec::new();
        let skip = skip_head();
        for (s, r) in seqs.iter_mut().zip(ids) {
            let x = self.forward(s, r, None);
            lg.push(if skip { x } else { self.logits_local(&x) });
            if let Some(h) = self.last_hidden.borrow_mut().take() { hid.push(h); }
        }
        (Tensor::cat(&lg, 0), (!hid.is_empty()).then(|| Tensor::cat(&hid, 0)))
    }

    /// Tree-aware verification forward (DS41_SPEC_TREE): delegates to `forward_rows_local` with zero overhead when every
    /// sequence is a linear chain; otherwise evaluates every tree node along its exact ancestor path (Engram, RoPE, window
    /// attention, ratio-1/ratio-2 compression & indexing) reusing the captured `DecodeGraph` for `total` rows.
    /// Returns `(local_logits [R, v1 - v0], target_hidden, per_seq_tree_state)` (None for chain sequences).
    pub fn forward_trees_local(
        &self,
        seqs: &mut [&mut Seq],
        trees: &[super::tree::VerifyTree],
    ) -> (Tensor, Option<Tensor>, Vec<Option<TreeState>>) {
        assert_eq!(seqs.len(), trees.len());
        if trees.iter().all(|t| t.is_chain()) {
            let ids: Vec<Vec<i64>> = trees.iter().map(|t| t.ids.clone()).collect();
            let (lg, hid) = self.forward_rows_local(seqs, &ids);
            return (lg, hid, (0..seqs.len()).map(|_| None).collect());
        }
        self.rows_graph_trees(seqs, trees)
    }

    /// Commit an accepted tree path `path` (`path[0] == 0`, length `k + 1`) produced by `forward_trees_local`.
    pub fn commit_tree(&self, seq: &mut Seq, rb: super::spec::Rollback, ts: TreeState, path: &[usize]) {
        let _g = crate::rtorch::no_grad_guard();
        let start = ts.start;
        let k_keep = path.len() as i64;
        let new_pos = start + k_keep;
        let is_main_prefix = path.iter().enumerate().all(|(j, &u)| u == j);
        let path_i64: Vec<i64> = path.iter().map(|&u| u as i64).collect();
        let path_t = super::kern::upload_i64(&path_i64, self.dev);
        // 1. Window rings: if main prefix won, rings already hold [0..k_keep) with zero races; just restore rejected tail.
        //    If an alternate branch won, restore all checkpointed slots and commit the accepted path's keys cleanly.
        if is_main_prefix {
            self.restore_ring(seq, &rb, k_keep);
        } else {
            self.restore_ring(seq, &rb, 0);
            let ppos = Tensor::arange_start(start, new_pos, (Kind::Int64, self.dev));
            let graphs = self.graph.borrow();
            let g_mid = ts.graph_loc.as_ref().and_then(|(gk, _, _)| graphs.get(gk)).map(|g| &g.mid);
            for l in 0..self.layers.len() {
                let acc_kv = if !ts.win_kv.is_empty() {
                    ts.win_kv[l].index_select(0, &path_t)
                } else {
                    let (_, off, len) = ts.graph_loc.as_ref().expect("tree win_kv or graph_loc");
                    g_mid.expect("tree graph_loc present")[l][3].narrow(0, *off, *len).index_select(0, &path_t)
                };
                if ops_fused() && seq.win[l].is_contiguous() {
                    super::kern::win_commit(&seq.win[l], &acc_kv, &ppos);
                } else {
                    let _ = seq.win[l].index_copy_(0, &ppos.remainder(self.c.window), &acc_kv);
                }
            }
        }
        // 2. Ratio-1 KV sources (e.g. layer 20): copy accepted nodes into [start .. new_pos).
        for (l, (k_nodes, lat_nodes)) in &ts.kv1 {
            let _ = seq.ikv.get_mut(l).unwrap().narrow(0, start, k_keep).copy_(&k_nodes.index_select(0, &path_t));
            let _ = seq.ckv.get_mut(l).unwrap().narrow(0, start, k_keep).copy_(&lat_nodes.index_select(0, &path_t));
        }
        // 3. Ratio-2 KV sources (e.g. layers 2, 8, 14): copy accepted odd-position groups and update open cstate.
        for (l, (kv_p, sc_p, odd_nodes, k_groups, lat_groups, _old_cs)) in &ts.kv2 {
            let base = start / 2;
            let acc_slots: Vec<i64> = path.iter()
                .filter(|&&u| (start + ts.tree.depths[u] as i64) % 2 == 1)
                .map(|&u| odd_nodes.iter().position(|&x| x == u).expect("odd tree node") as i64)
                .collect();
            if !acc_slots.is_empty() {
                let ng = acc_slots.len() as i64;
                let st = super::kern::upload_i64(&acc_slots, self.dev);
                let _ = seq.ikv.get_mut(l).unwrap().narrow(0, base, ng).copy_(&k_groups.index_select(0, &st));
                let _ = seq.ckv.get_mut(l).unwrap().narrow(0, base, ng).copy_(&lat_groups.index_select(0, &st));
            }
            if new_pos % 2 == 1 {
                let last_u = *path.last().unwrap() as i64;
                let (ks, ss) = seq.cstate.get_mut(l).unwrap();
                let _ = ks.narrow(0, 0, 1).copy_(&kv_p.narrow(0, last_u, 1));
                let _ = ss.narrow(0, 0, 1).copy_(&sc_p.narrow(0, last_u, 1));
            }
        }
        // 4. Engram history + positions.
        if let Some(hs) = &self.hash {
            for &u in path {
                seq.hist.push(hs.compress(ts.tree.ids[u]));
            }
        }
        seq.pos = new_pos;
        seq.dec_pos = new_pos;
        seq.hw = seq.hw.max(new_pos);
    }

    // Only [n] is reusable by ordinary multi-store verification. [n, 0]
    // belongs to a single deferred chain, even for the same row count.
    pub(super) fn warm_row_totals(&self) -> std::collections::HashSet<usize> {
        self.graph.borrow().keys().filter_map(|key| match key.as_slice() {
            [n] => Some(*n),
            _ => None,
        }).collect()
    }

    // A speculative linear call can leave all KV in the graph until sampling returns.
    // Its key is disjoint from both ordinary and tree replays. The server serializes
    // verify -> sample -> commit, and the generation check rejects stale graph storage.
    pub(super) fn deferred_epoch(&self, seq: &Seq, n: usize) -> Option<u64> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS41_WINDOW_LATE").as_deref() == Ok("1"))
            || !(1..=8).contains(&n) || !seq.ck_req.is_empty() || !graph_on() || parity()
            || !ops_fused() || !dump_layers().is_empty() || !self.woa_direct_q8_ok(n as i64)
            || self.c.window < n as i64 || self.c.head_dim % 8 != 0
            || !(1..=64).contains(&seq.win.len()) || seq.win.len() != self.layers.len()
            || seq.win.iter().any(|r| !r.is_contiguous() || r.kind() != Kind::BFloat16) {
            return None;
        }
        Some(self.graph_clock.get() + 1)
    }

    pub(super) fn deferred_forward(&self, seqs: &mut [&mut Seq], ids: &Vec<i64>)
        -> (Tensor, Option<Tensor>, Vec<Option<TreeState>>) {
        let (lg, hid) = self.rows_graph(seqs, std::slice::from_ref(ids), true);
        (lg, hid, vec![None])
    }

    pub(super) fn commit_prefix(&self, seq: &Seq, pos: i64, n: i64, epoch: u64, keep: i64, shadow: &[Tensor]) {
        assert!(0 <= keep && keep <= n && seq.pos == pos + n);
        let graphs = self.graph.borrow();
        let g = graphs.get(&[n as usize, 0][..]).expect("deferred graph evicted during verify");
        assert_eq!(g.used, epoch, "deferred graph replayed before commit");
        super::kern::ring_prefix(&seq.win, &g.mid, pos, keep);
        if !shadow.is_empty() {
            for (i, r) in shadow.iter().enumerate() {
                if keep > 0 {
                    super::kern::win_commit(r, &g.mid[i][3].narrow(0, 0, keep), &g.pos.narrow(0, 0, keep));
                }
                assert!(r.view_dtype(Kind::Uint8).equal(&seq.win[i].view_dtype(Kind::Uint8)), "ring layer {i}");
            }
            eprintln!("[ds41-verify] exact window pos={pos} accepted={keep}/{n}");
        }
    }

    fn rows_graph(&self, seqs: &mut [&mut Seq], ids: &[Vec<i64>], deferred: bool) -> (Tensor, Option<Tensor>) {
        use crate::tp::graph::{begin_pool, end, Owned};
        let _g = crate::rtorch::no_grad_guard();
        let _wide = super::kern::WideScope::new();
        let c = &self.c;
        let dev = self.dev;
        assert_eq!(seqs.len(), ids.len());
        let key: Vec<usize> = ids.iter().map(|r| r.len()).collect();
        let offs: Vec<i64> = key.iter().scan(0i64, |a, &n| { let o = *a; *a += n as i64; Some(o) }).collect();
        let total: i64 = key.iter().sum::<usize>() as i64;
        let starts: Vec<i64> = seqs.iter().zip(&key).map(|(s, &n)| { assert!(s.pos + n as i64 <= s.cap, "sequence capacity {} exceeded", s.cap); s.pos }).collect();
        let hashes: Vec<Vec<Vec<i64>>> = seqs.iter_mut().zip(ids).map(|(s, r)| self.push_hashes(s, r)).collect();
        let flat: Vec<i64> = ids.iter().flatten().copied().collect();
        if let Some(cache) = &self.expert_cache { cache.prefetch_layer0_tokens(&flat); }
        let e = self.embed(&super::kern::upload_i64(&flat, dev));                  // [R, dim]
        let engram_layers: Vec<usize> = self.hash.as_ref().map_or(vec![], |h| h.layer_ids.iter().copied().filter(|l| self.layers.iter().any(|x| x.id == *l)).collect());
        // the engram rows of every engram layer gathered (host) on background threads from here on, so the reads overlap
        // this call's set-up and the layers before them (engram_rows takes them; the same bytes)
        // DS41_ENGRAM_ASYNC=0 (test): no background gathers here, each engram layer's rows read on this thread at its
        // upload. 10-28: with warm table pages about +2% tok/s (with DS41_ENGRAM_WILLNEED=0), but cold rows then fault
        // one by one on this thread (service ABBA: some runs -15..-25%), so the default stays the background gather.
        static EA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let eng_async = *EA.get_or_init(|| std::env::var("DS41_ENGRAM_ASYNC").map_or(true, |v| v != "0"));
        let eng_async_max = super::kern::inv_rows().max(32);
        // Staged L1 -> L14 async dispatch: launch ONLY L1 before Layer 0 so L14 never head-of-line blocks L1 on
        // the single per-peer TCP worker; L14 dispatches immediately after L1 uploads (overlapping L1..L13).
        let eng_started = std::cell::Cell::new(0usize);
        let start_engram_async = |li: usize| {
            if li < eng_started.get() { return; }
            eng_started.set(li + 1);
            if let (Some(hs), true) = (&self.hash, engram_jit_on() && total <= eng_async_max && eng_async) {
                if let Some(&l) = engram_layers.get(li) {
                    let all: Vec<i64> = hashes.iter().flat_map(|h| h[li].iter().copied()).collect();
                    let hd = engram::rows_async(&self.tables, l, all, hs.head_dim);
                    ENGRAM_PENDING.with(|p| p.borrow_mut().insert(l, hd));
                }
            }
        };
        start_engram_async(0);
        let rows_now = |li: usize, l: usize| -> ERows {
            let all: Vec<i64> = hashes.iter().flat_map(|h| h[li].iter().copied()).collect();
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let out = if total <= super::kern::wide_rows().min(60) && gemv_on() && moe_mx_on() && Self::rdma_arn_on() && self.sp.world > 1 && !parity()
                && *ON.get_or_init(|| std::env::var("DS41_DECODE_ENGRAM_Q").map_or(true, |v| v != "0")
                    && std::env::var("DS41_ENGRAM_AG").map_or(true, |v| v != "0")) {
                self.engram_rows_q(l, &all, total)
            } else { ERows::Bf16(self.engram_rows(l, &all, total)) };
            start_engram_async(li + 1);
            out
        };
        let posv: Vec<i64> = starts.iter().zip(&key).flat_map(|(&s, &n)| s..s + n as i64).collect();
        let pos_now = super::kern::upload_i64(&posv, dev);
        let want_hid = self.mtp.is_some();
        let win_tbl = (!deferred
            && seqs.len() > 1
            && key.iter().all(|&k| (k as i64) <= c.window)
            && ops_fused()
            && seqs.iter().all(|s| s.ck_req.is_empty() && s.win.iter().all(|w| w.is_contiguous())))
        .then(|| {
            let mut flat = Vec::with_capacity(self.layers.len() * total as usize);
            for l in &self.layers {
                for (b, seq) in seqs.iter().enumerate() {
                    let p = seq.win[l.id].data_ptr() as u64;
                    for _ in 0..key[b] { flat.push(p); }
                }
            }
            super::kern::WinCommitTable::upload(&flat, dev)
        });
        let mut graphs = self.graph.borrow_mut();
        let run_mid = |layer_idx: usize, layer: &Layer, mid: &[Tensor; 4], pos: &Tensor, obuf: Option<&Tensor>, sh: &mut Vec<Shared>, seqs: &mut [&mut Seq]| -> Option<Tensor> {
            let [x, qr, q, kv] = mid;
            // several sequences: each one's compressor / indexer, then the sparse attention of all rows in one launch
            if let (Some(ob), true) = (obuf, seqs.len() > 1 && attn_fused() && attn_multi_on()) {
                let mut preps = Vec::new();
                let need_iq = c.is_index_source(layer.id) && (!index_bypass_on() || parity() || {
                    let ratio = c.compress[layer.id];
                    ratio <= 0 || starts.iter().zip(&key).any(|(&st, &n)| (st + n as i64) / ratio > c.index_topk)
                });
                let iq = need_iq.then(|| self.index_q(layer, x, qr, pos));
                let cp = (c.is_kv_source(layer.id) && c.compress[layer.id] > 0 && !sh.iter().any(|s| s.skip_compress)).then(|| self.comp_proj(layer, x));
                let batched_comp = c.is_kv_source(layer.id) && c.compress[layer.id] > 0
                    && prof("attn.compress", || self.compress_batch(layer, seqs, &offs, &key, pos, &starts, sh, cp.as_ref()));
                for (b, seq) in seqs.iter_mut().enumerate() {
                    let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                    if let Some((q, w)) = &iq { sh[b].index_q = Some((r(q), r(w))); }
                    if batched_comp {
                        sh[b].skip_compress = true;
                    } else if let Some(p) = &cp {
                        sh[b].comp_in = Some(r(p));
                    }
                    preps.push(self.attn_prep(layer, &r(x), &r(qr), seq, &r(pos), starts[b], &mut sh[b]));
                    if batched_comp { sh[b].skip_compress = false; }
                }
                let kvs: Vec<Tensor> = (0..seqs.len()).map(|b| kv.narrow(0, offs[b], key[b] as i64)).collect();
                let descs: Vec<_> = preps.iter().zip(&kvs).enumerate().map(|(b, ((ring, ckv, ci), kb))| (ring, kb, ckv.as_ref(), ci, starts[b], sh[b].win_lo)).collect();
                let scale = (c.head_dim as f64).powf(-0.5);
                let done = prof("attn.sparse", || super::kern::sparse_attn_multi_raq(q, &descs, c.window, pos, &layer.attn.sink, scale, ob, self.attn_raq_on().then(|| layer.attn.rope.freqs())));
                if !done {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("[ds41] batched sparse attention not applicable here (rows {total}); per sequence"));
                }
                if !done {
                    for b in 0..seqs.len() {
                        let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                        let (ring, ckv, ci) = &preps[b];
                        let _ = self.attn_core(layer, &r(q), &r(kv), ring, ckv.as_ref(), ci, &r(pos), starts[b], sh[b].win_lo, Some(&r(ob)));
                    }
                }
                if !deferred {
                    if let Some(wt) = &win_tbl {
                        super::kern::win_commit_rows(wt.layer_ptr(layer_idx, total as usize), kv, pos, c.window);
                    } else if key.iter().all(|&k| (k as i64) <= c.window) && ops_fused() && seqs.iter().all(|s| s.win[layer.id].is_contiguous() && s.ck_req.is_empty()) {
                        let mut ring_ptrs = Vec::with_capacity(total as usize);
                        for (b, seq) in seqs.iter().enumerate() {
                            let p = seq.win[layer.id].data_ptr() as u64;
                            for _ in 0..key[b] { ring_ptrs.push(p); }
                        }
                        super::kern::win_commit_batch(&ring_ptrs, kv, pos, c.window);
                    } else {
                        for (b, seq) in seqs.iter_mut().enumerate() {
                            let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                            self.attn_commit(layer, seq, &r(kv), &r(pos), starts[b]);
                        }
                    }
                }
                return None;
            }
            let mut outs = Vec::new();
            for (b, seq) in seqs.iter_mut().enumerate() {
                let n = key[b] as i64;
                let r = |t: &Tensor| t.narrow(0, offs[b], n);
                let into = obuf.map(|ob| ob.narrow(0, offs[b], n));
                let o = self.attn_mid(layer, &r(x), &r(qr), &r(q), &r(kv), seq, &r(pos), starts[b], &mut sh[b], into.as_ref());
                if obuf.is_none() { outs.push(o) }
            }
            obuf.is_none().then(|| Tensor::cat(&outs, 0))
        };
        let run_mid_q8 = |layer_idx: usize, layer: &Layer, mid: &[Tensor; 4], pos: &Tensor, obuf: Option<(&Tensor, &Tensor)>, sh: &mut Vec<Shared>, seqs: &mut [&mut Seq]| -> Option<(Tensor, Tensor)> {
            let [x, qr, q, kv] = mid;
            let h = q.size()[1];
            let hd = c.head_dim;
            let (oq, os) = match obuf {
                Some((q0, s0)) => (q0.shallow_clone(), s0.shallow_clone()),
                None => (Tensor::empty([total, h * hd], (Kind::Uint8, dev)), Tensor::empty([total, h * hd / 32], (Kind::Uint8, dev))),
            };
            if seqs.len() > 1 && attn_fused() && attn_multi_on() {
                let mut preps = Vec::new();
                let need_iq = c.is_index_source(layer.id) && (!index_bypass_on() || parity() || {
                    let ratio = c.compress[layer.id];
                    ratio <= 0 || starts.iter().zip(&key).any(|(&st, &n)| (st + n as i64) / ratio > c.index_topk)
                });
                let iq = need_iq.then(|| self.index_q(layer, x, qr, pos));
                let cp = (c.is_kv_source(layer.id) && c.compress[layer.id] > 0 && !sh.iter().any(|s| s.skip_compress)).then(|| self.comp_proj(layer, x));
                let batched_comp = c.is_kv_source(layer.id) && c.compress[layer.id] > 0
                    && prof("attn.compress", || self.compress_batch(layer, seqs, &offs, &key, pos, &starts, sh, cp.as_ref()));
                for (b, seq) in seqs.iter_mut().enumerate() {
                    let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                    if let Some((q, w)) = &iq { sh[b].index_q = Some((r(q), r(w))); }
                    if batched_comp {
                        sh[b].skip_compress = true;
                    } else if let Some(p) = &cp {
                        sh[b].comp_in = Some(r(p));
                    }
                    preps.push(self.attn_prep(layer, &r(x), &r(qr), seq, &r(pos), starts[b], &mut sh[b]));
                    if batched_comp { sh[b].skip_compress = false; }
                }
                let kvs: Vec<Tensor> = (0..seqs.len()).map(|b| kv.narrow(0, offs[b], key[b] as i64)).collect();
                let descs: Vec<_> = preps.iter().zip(&kvs).enumerate().map(|(b, ((ring, ckv, ci), kb))| (ring, kb, ckv.as_ref(), ci, starts[b], sh[b].win_lo)).collect();
                let scale = (hd as f64).powf(-0.5);
                let done = prof("attn.sparse", || super::kern::sparse_attn_multi_raq_q8(q, &descs, c.window, pos, &layer.attn.sink, scale, &oq, &os, layer.attn.rope.freqs()));
                if !done {
                    // When total rows > 16, greedily partition contiguous complete sequences into subgroups with <= 16 rows
                    // so multi-seq RAQ attention still fuses instead of falling back to per-seq launches for all sequences.
                    let mut g0 = 0usize;
                    while g0 < seqs.len() {
                        let mut g1 = g0 + 1;
                        let mut sub_rows = key[g0] as i64;
                        while g1 < seqs.len() && sub_rows + key[g1] as i64 <= 16 {
                            sub_rows += key[g1] as i64;
                            g1 += 1;
                        }
                        let sub_done = if g1 - g0 >= 2 {
                            let off0 = offs[g0];
                            let q_sub = q.narrow(0, off0, sub_rows);
                            let pos_sub = pos.narrow(0, off0, sub_rows);
                            let oq_sub = oq.narrow(0, off0, sub_rows);
                            let os_sub = os.narrow(0, off0, sub_rows);
                            prof("attn.sparse", || super::kern::sparse_attn_multi_raq_q8(&q_sub, &descs[g0..g1], c.window, &pos_sub, &layer.attn.sink, scale, &oq_sub, &os_sub, layer.attn.rope.freqs()))
                        } else {
                            false
                        };
                        if !sub_done {
                            for b in g0..g1 {
                                let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                                let (ring, ckv, ci) = &preps[b];
                                self.attn_core_q8(layer, &r(q), &r(kv), ring, ckv.as_ref(), ci, &r(pos), starts[b], sh[b].win_lo, (&r(&oq), &r(&os)));
                            }
                        }
                        g0 = g1;
                    }
                }
                if !deferred {
                    if let Some(wt) = &win_tbl {
                        super::kern::win_commit_rows(wt.layer_ptr(layer_idx, total as usize), kv, pos, c.window);
                    } else if key.iter().all(|&k| (k as i64) <= c.window) && ops_fused() && seqs.iter().all(|s| s.win[layer.id].is_contiguous() && s.ck_req.is_empty()) {
                        let mut ring_ptrs = Vec::with_capacity(total as usize);
                        for (b, seq) in seqs.iter().enumerate() {
                            let p = seq.win[layer.id].data_ptr() as u64;
                            for _ in 0..key[b] { ring_ptrs.push(p); }
                        }
                        super::kern::win_commit_batch(&ring_ptrs, kv, pos, c.window);
                    } else {
                        for (b, seq) in seqs.iter_mut().enumerate() {
                            let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
                            self.attn_commit(layer, seq, &r(kv), &r(pos), starts[b]);
                        }
                    }
                }
                return obuf.is_none().then_some((oq, os));
            }
            for (b, seq) in seqs.iter_mut().enumerate() {
                let n = key[b] as i64;
                let r = |t: &Tensor| t.narrow(0, offs[b], n);
                let (ring, ckv, ci) = self.attn_prep(layer, &r(x), &r(qr), seq, &r(pos), starts[b], &mut sh[b]);
                self.attn_core_q8(layer, &r(q), &r(kv), &ring, ckv.as_ref(), &ci, &r(pos), starts[b], sh[b].win_lo, (&r(&oq), &r(&os)));
                if !deferred { self.attn_commit(layer, seq, &r(kv), &r(pos), starts[b]); }
            }
            obuf.is_none().then_some((oq, os))
        };
        self.graph_clock.set(self.graph_clock.get() + 1);
        // the graphs depend on the total row count only: their segments work row by row, the per-sequence middle
        // runs eagerly between them with this call's split (so any split of R rows over the sequences shares a graph)
        let gkey = if deferred { vec![total as usize, 0] } else { vec![total as usize] };
        if let Some(g) = graphs.get_mut(&gkey) {
            g.used = self.graph_clock.get();
            let _ = g.pos.copy_(&pos_now);
            let _ = g.h0.copy_(&e.unsqueeze(1).expand([total, c.hc, c.dim], false));
            // DS41_ENGRAM_JIT (default on; 0: all rows before layer 0): an engram layer's rows are fetched (host) and
            // uploaded right before its S1, so the fetch overlaps the GPU running the layers before it (same rows,
            // same stream order before their only reader)
            let jit = engram_jit_on();
            let upload = |l: usize, rows: &mut HashMap<usize, ERows>| {
                if let Some(li) = engram_layers.iter().position(|x| *x == l) {
                    if let Some(r) = rows.get_mut(&l) {
                        prof("engram", || r.refresh(l, |ids| hashes.iter().flat_map(|h| h[li].iter()).eq(ids), || rows_now(li, l)));
                        start_engram_async(li + 1);
                    }
                }
            };
            if !jit { for &l in &engram_layers { upload(l, &mut g.rows); } }
            let mut sh: Vec<Shared> = (0..seqs.len()).map(|_| Shared::default()).collect();
            if g.mg.is_some() {
                let DecodeGraph { mg, rows, mid, pos, obuf, obuf_q8, hs, .. } = &mut *g;
                let mg = mg.as_ref().unwrap();
                // this call's staging buffer: the call two back uploaded from it, wait until those copies ran
                let cur = mg.calls.get() % 2;
                mg.fence[cur].sync();
                for k in 0..mg.segs.len() {
                    if jit { for &l in &mg.seg_eng[k] { upload(l, rows); } }
                    if let (Some(&f), Some(&last)) = (mg.seg_layers[k].first(), mg.seg_layers[k].last()) {
                        let buf = pinned_bytes(&mg.host[cur]);
                        for &i in &mg.seg_layers[k] {
                            assert!(self.mid_fill(&self.layers[i], &mid[i][3], pos, seqs, &offs, &key, &starts, &mut sh, mg.rings_at, &mut buf[i * mg.slot..(i + 1) * mg.slot]),
                                    "captured attention middle no longer applicable");
                        }
                        super::kern::h2d(unsafe { (mg.desc.data_ptr() as *mut u8).add(f * mg.slot) }.cast(), &buf[f * mg.slot..(last + 1) * mg.slot]);
                    }
                    let snaps = self.mid_ck_pre(&mg.seg_layers[k], seqs, &key, &starts);
                    prof("graph.seg", || mg.segs[k].replay());
                    self.mid_ck_post(snaps, mid, pos, seqs, &offs, &starts);
                    if let Some(&Some(i)) = mg.eager.get(k) {
                        if let Some((oq, os)) = &obuf_q8[i] { let _ = run_mid_q8(i, &self.layers[i], &mid[i], pos, Some((oq, os)), &mut sh, seqs); }
                        else { let _ = run_mid(i, &self.layers[i], &mid[i], pos, Some(&obuf[i]), &mut sh, seqs); }
                    }
                }
                mg.fence[cur].record();
                mg.calls.set(mg.calls.get() + 1);
                if !hs.is_empty() { for i in 0..self.layers.len() { self.rows_dbg(i, &mid[i], &obuf[i], &hs[i], None); } }
                prof("graph.fin_x", || g.fin_x.replay());
                let skip = skip_head();
                if !skip { prof("graph.fin", || g.fin_head.replay()); }
                if !skip && debug_rows() { ROWS_DBG.with(|d| d.borrow_mut().push(("logits".into(), self.logits_full(&g.logits).narrow(0, 0, 1).to_device(Device::Cpu)))); }
                for (s, &n) in seqs.iter_mut().zip(&key) { s.advance(n as i64); }
                return (if skip { g.x_out.copy() } else { g.logits.copy() }, g.hid.as_ref().map(|h| h.copy()));
            }
            if g.cg.is_some() {
                let DecodeGraph { cg, rows, mid, pos, obuf, obuf_q8, hs, .. } = &mut *g;
                let cg = cg.as_ref().unwrap();
                let cache = self.expert_cache.as_ref().unwrap();
                let n_idx = (cg.total_rows * cg.topk) as usize;
                let pf_s1 = super::expert_cache::prefetch_s1_on();
                let pf_s2 = super::expert_cache::prefetch_s2_on();
                let pf_l2 = super::expert_cache::prefetch_l2_on() || super::expert_cache::prefetch_l2_idle_on();
                let cur = cg.mg_calls.get() % 2;
                if let Some(fence) = &cg.mg_fence { fence[cur].sync(); }
                for (i, layer) in self.layers.iter().enumerate() {
                    if jit { upload(layer.id, rows); }
                    if let Some(g13a) = &cg.s13a[i] {
                        let buf = pinned_bytes(&cg.mg_host.as_ref().unwrap()[cur]);
                        let slot = cg.mg_slot;
                        assert!(self.mid_fill(layer, &mid[i][3], pos, seqs, &offs, &key, &starts, &mut sh, cg.mg_rings_at, &mut buf[i * slot..(i + 1) * slot]),
                                "captured cache attention middle no longer applicable");
                        super::kern::h2d(unsafe { (cg.mg_desc.as_ref().unwrap().data_ptr() as *mut u8).add(i * slot) }.cast(), &buf[i * slot..(i + 1) * slot]);
                        let snaps = self.mid_ck_pre(&[i], seqs, &key, &starts);
                        prof("graph.s13a", || g13a.replay());
                        self.mid_ck_post(snaps, mid, pos, seqs, &offs, &starts);
                    } else {
                        prof("graph.s1", || cg.s1_eager[i].as_ref().unwrap().replay());
                        if pf_s2 { cg.evs_s1[i].record(); }
                        if let Some((oq, os)) = &obuf_q8[i] { let _ = run_mid_q8(i, layer, &mid[i], pos, Some((oq, os)), &mut sh, seqs); }
                        else { let _ = run_mid(i, layer, &mid[i], pos, Some(&obuf[i]), &mut sh, seqs); }
                        if pf_s2 {
                            cg.evs_s1[i].sync();
                            let p2i = unsafe { std::slice::from_raw_parts(cg.pred2_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                            let p2w = unsafe { std::slice::from_raw_parts(cg.pred2_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                            cache.refine_prefetch(layer.id, p2i, p2w, cg.total_rows);
                        }
                        prof("graph.s3a", || cg.s3a[i].as_ref().unwrap().replay());
                    }
                    cg.evs[i].record();
                    // Queue shared_expert + act_quant BEFORE host syncs evs[i] so GPU stays busy during cache lookup & I/O!
                    prof("graph.s3_sh", || cg.s3_sh[i].replay());
                    let early = self.issue_hot(cg, i);
                    cg.evs[i].sync();
                    let idx_slice = unsafe { std::slice::from_raw_parts(cg.idx_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                    let wts_slice = unsafe { std::slice::from_raw_parts(cg.wts_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                    let next_pred = (pf_s1 && i + 1 < self.layers.len()).then(|| {
                        let ps = unsafe { std::slice::from_raw_parts(cg.pred_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                        let pw = unsafe { std::slice::from_raw_parts(cg.pred_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                        (self.layers[i + 1].id, ps, cg.pred_hosts[i].ranking(pw), cg.total_rows)
                    });
                    let next2_pred = (pf_l2 && i + 2 < self.layers.len()).then(|| {
                        let ps = unsafe { std::slice::from_raw_parts(cg.pred_l2_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                        let pw = unsafe { std::slice::from_raw_parts(cg.pred_l2_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                        (self.layers[i + 2].id, ps, Some(pw), cg.total_rows)
                    });
                    let (pending, append) = prof("moe.excache", || {
                        cache.begin_verify_split(layer.id, idx_slice, Some(wts_slice), cg.total_rows, next_pred, next2_pred, early)
                    });
                    let split = if let Some((slot_hot, sv)) = pending {
                        let wave = cache.verify_wave_size(&sv, cg.total_rows);
                        self.run_pairs(cg, i, slot_hot, wave, |sink| {
                            cache.finish_verify_split(sv, next_pred, next2_pred, sink)
                        })
                    } else {
                        if early { Self::finish_pairs(cg, i, append); }
                        else { prof("graph.s3b", || cg.s3b[i].replay()); }
                        None
                    };
                    if !hs.is_empty() { self.rows_dbg(i, &mid[i], &obuf[i], &hs[i], split.as_ref()); }
                }
                if let Some(fence) = &cg.mg_fence {
                    fence[cur].record();
                    cg.mg_calls.set(cg.mg_calls.get() + 1);
                }
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    if jit { upload(layer.id, &mut g.rows); }
                    prof("graph.s1", || g.s1[i].replay());
                    if let Some((oq, os)) = &g.obuf_q8[i] { let _ = run_mid_q8(i, layer, &g.mid[i], &g.pos, Some((oq, os)), &mut sh, seqs); }
                    else { let _ = run_mid(i, layer, &g.mid[i], &g.pos, Some(&g.obuf[i]), &mut sh, seqs); }
                    prof("graph.s3", || g.s3[i].replay());
                    if !g.hs.is_empty() { self.rows_dbg(i, &g.mid[i], &g.obuf[i], &g.hs[i], None); }
                }
            }
            prof("graph.fin_x", || g.fin_x.replay());
            let skip = skip_head();
            if !skip { prof("graph.fin", || g.fin_head.replay()); }
            if !skip && debug_rows() { ROWS_DBG.with(|d| d.borrow_mut().push(("logits".into(), self.logits_full(&g.logits).narrow(0, 0, 1).to_device(Device::Cpu)))); }
            for (s, &n) in seqs.iter_mut().zip(&key) { s.advance(n as i64); }
            return (if skip { g.x_out.copy() } else { g.logits.copy() }, g.hid.as_ref().map(|h| h.copy()));
        }
        // first use of this row signature: capture each static segment, replay it at once (a capture computes
        // nothing), run the middle (the memory budget's occupation is returned first and retaken after). Every
        // signature holds its own memory pool: beyond DS41_GRAPH_MAX (48; warm-up captures totals 1..24) the least recently used one is dropped.
        let max = std::env::var("DS41_GRAPH_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(48).max(1);
        while graphs.len() >= max {
            let old = graphs.iter().min_by_key(|(_, g)| g.used).map(|(k, _)| k.clone()).unwrap();
            graphs.remove(&old);
        }
        super::mem::release();
        let pos = pos_now;
        let h0 = e.unsqueeze(1).repeat([1, c.hc, 1]).contiguous();
        let mut rows = HashMap::new();
        for (li, l) in engram_layers.iter().enumerate() { rows.insert(*l, rows_now(li, *l)); }
        let pre0 = Tensor::zeros([total, c.hc], (Kind::Float, dev));
        let _ = pre0.narrow(1, 0, 1).fill_(1.0);
        let mut keep = vec![pre0.shallow_clone()];
        // A decoding layer consumes Q on the replay stream before the
        // next layer starts, even at a captured/eager boundary. The tree
        // and prefix commits keep each layer's KV, never Q. The first
        // layer owns the scratch for the lifetime of this graph key.
        // Debug observers require a separate Q for every layer.
        fn replay_q(mid: &[[Tensor; 4]]) -> Option<&Tensor> {
            if debug_rows() { None } else { mid.first().map(|m| &m[2]) }
        }
        let (mut s1, mut s3, mut mid, mut obuf, mut hs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut obuf_q8: Vec<Option<(Tensor, Tensor)>> = Vec::new();
        let direct_q8 = self.woa_direct_q8_ok(total);
        assert!(!deferred || (direct_q8 && seqs.len() == 1));
        let (mut h, mut pre_mix) = (h0.shallow_clone(), pre0.shallow_clone());
        let mut sh: Vec<Shared> = (0..seqs.len()).map(|_| Shared::default()).collect();
        let mut hid_parts = Vec::new();
        if mid_graph_on() && self.expert_cache.is_none() && total <= mid_graph_max() && attn_fused() && attn_multi_on() && ops_fused() && !parity() && graph_on() {
            // DS41_MID_GRAPH: one capture per segment (see MidGraph); a captured middle's descriptor for this step is
            // filled while capturing and uploaded before the segment's first replay
            let mb = super::kern::attn_multi_bytes();
            let rings_at = (mb + 255) / 256 * 256;
            let slot = rings_at + 16 * 8;
            let nl = self.layers.len();
            let desc = Tensor::zeros([(nl * slot) as i64], (Kind::Uint8, dev));
            let pinned = [super::kern::HostBuf::new(nl * slot), super::kern::HostBuf::new(nl * slot)];
            let host = pinned_bytes(&pinned[0]);
            let (mut eager, mut segs, mut seg_layers, mut seg_eng) = (Vec::new(), Vec::new(), vec![Vec::new()], vec![Vec::new()]);
            let scale = (c.head_dim as f64).powf(-0.5);
            // ends the open capture, uploads its descriptors, replays it (checkpoint rings around the replay)
            let close = |segs: &mut Vec<Owned>, layers_k: &[usize], host: &[u8], mid: &[[Tensor; 4]], seqs: &mut [&mut Seq]| {
                end().expect("capture end");
                let g = Owned::take();
                if let (Some(&f), Some(&last)) = (layers_k.first(), layers_k.last()) {
                    super::kern::h2d(unsafe { (desc.data_ptr() as *mut u8).add(f * slot) }.cast(), &host[f * slot..(last + 1) * slot]);
                }
                let snaps = self.mid_ck_pre(layers_k, seqs, &key, &starts);
                g.replay();
                self.mid_ck_post(snaps, mid, &pos, seqs, &offs, &starts);
                segs.push(g);
            };
            let mut next_x_pre: Option<Tensor> = None;
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            for (i, layer) in self.layers.iter().enumerate() {
                let l = layer.id;
                // End the open segment right before every Engram layer (L1 and L14) when non-empty, so each
                // Engram upload waits right before its layer (overlapping L0 for L1, and full L1..L13 for L14).
                if engram_jit_on() && engram_layers.contains(&l) && i > 0 && (segs.is_empty() || !seg_layers.last().unwrap().is_empty()) {
                    close(&mut segs, seg_layers.last().unwrap(), host, &mid, seqs);
                    eager.push(None);
                    seg_layers.push(Vec::new());
                    seg_eng.push(Vec::new());
                    begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                }
                if engram_layers.contains(&l) { seg_eng.last_mut().unwrap().push(l); }
                let hh = match (&layer.engram, rows.get(&l)) { (Some(en), Some(r)) => self.engram_decode(en, &h, r), _ => h.shallow_clone() };
                if want_hid && c.dspark_targets.contains(&l) { hid_parts.push(hh.mean_dim([1].as_slice(), false, Kind::BFloat16)); }
                let (a_pre, a_post, a_comb) = self.hc_mixes_jobs(&hh, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
                let x_pre = match next_x_pre.take() { Some(p) if !engram_layers.contains(&l) => p, _ => Self::hc_pre(&hh, &pre_mix) };
                let (x, x_q8) = site_z_q8_opt(&layer.attn_norm, &x_pre, c.norm_eps);
                let (qr, q, kv) = self.attn_in_to(layer, &x, x_q8.as_ref(), &pos, replay_q(&mid));
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after the attention input");
                let m4 = [x, qr, q, kv];
                let in_graph = self.mid_in_graph(l)
                    && self.mid_fill(layer, &m4[3], &pos, seqs, &offs, &key, &starts, &mut sh, rings_at, &mut host[i * slot..(i + 1) * slot]);
                let fuse_ar = direct_q8 && self.fuse_arn_hc(total);
                let (o, oq8_opt, y) = if direct_q8 {
                    let h_heads = m4[2].size()[1];
                    if in_graph {
                        let v = self.mid_seqs(layer, &m4[3], &pos, seqs, &offs, &key, &starts, &mut sh);
                        let refs: Vec<_> = v.iter().map(|(a, b, cc, ix, st, lo)| (a, b, cc.as_ref(), ix, *st, *lo)).collect();
                        let oq = Tensor::empty([total, h_heads * c.head_dim], (Kind::Uint8, dev));
                        let os = Tensor::empty([total, h_heads * c.head_dim / 32], (Kind::Uint8, dev));
                        let md = unsafe { (desc.data_ptr() as *const u8).add(i * slot) };
                        let _ = super::kern::sparse_attn_multi_dev_raq_q8(&m4[2], &refs, c.window, &pos, &layer.attn.sink, scale, &oq, &os, md.cast(), layer.attn.rope.freqs());
                        if !deferred { super::kern::win_commit_rows(unsafe { md.add(rings_at) }.cast(), &m4[3], &pos, c.window); }
                        seg_layers.last_mut().unwrap().push(i);
                        let y = self.attn_out_q8_impl(layer, &oq, &os, fuse_ar);
                        if debug_rows() { keep.extend([oq, os]); }
                        (Tensor::empty([0], (Kind::BFloat16, dev)), None, y)
                    } else {
                        close(&mut segs, seg_layers.last().unwrap(), host, &mid, seqs);
                        eager.push(Some(i));
                        let (oq, os) = run_mid_q8(i, layer, &m4, &pos, None, &mut sh, seqs).unwrap();
                        seg_layers.push(Vec::new());
                        seg_eng.push(Vec::new());
                        begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                        let y = self.attn_out_q8_impl(layer, &oq, &os, fuse_ar);
                        (Tensor::empty([0], (Kind::BFloat16, dev)), Some((oq, os)), y)
                    }
                } else {
                    let o = if in_graph {
                        let v = self.mid_seqs(layer, &m4[3], &pos, seqs, &offs, &key, &starts, &mut sh);
                        let refs: Vec<_> = v.iter().map(|(a, b, cc, ix, st, lo)| (a, b, cc.as_ref(), ix, *st, *lo)).collect();
                        let o = Tensor::empty_like(&m4[2]);
                        let md = unsafe { (desc.data_ptr() as *const u8).add(i * slot) };
                        let _ = super::kern::sparse_attn_multi_dev_raq(&m4[2], &refs, c.window, &pos, &layer.attn.sink, scale, &o, md.cast(), self.attn_raq_on().then(|| layer.attn.rope.freqs()));
                        if !deferred { super::kern::win_commit_rows(unsafe { md.add(rings_at) }.cast(), &m4[3], &pos, c.window); }
                        seg_layers.last_mut().unwrap().push(i);
                        o
                    } else {
                        close(&mut segs, seg_layers.last().unwrap(), host, &mid, seqs);
                        eager.push(Some(i));
                        // (the middle reads the S1 outputs of this layer, already in `m4`; earlier layers' via `mid`)
                        let o = run_mid(i, layer, &m4, &pos, None, &mut sh, seqs).unwrap();
                        seg_layers.push(Vec::new());
                        seg_eng.push(Vec::new());
                        begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                        o
                    };
                    let y = self.attn_out_ex(layer, &o, &pos, self.attn_raq_on());
                    (o, None, y)
                };
                let (h2, h2_pre) = if fuse_ar {
                    super::kern::arn_hc(&y, &hh, &a_post, &a_comb, &a_pre, None)
                } else { Self::hc_post_pre(&y, &hh, &a_post, &a_comb, &a_pre) };
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (x2, q8) = site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let m = self.moe_with_q8(&layer.moe, &x2, q8.as_ref());
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after the MoE");
                let fuse_next = i + 1 >= self.layers.len() || !engram_layers.contains(&self.layers[i + 1].id);
                let (h3, h3_pre) = if fuse_next {
                    let (h3, hp) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                    (h3, Some(hp))
                } else {
                    (Self::hc_post(&m, &h2, &f_post, &f_comb), None)
                };
                next_x_pre = h3_pre;
                if debug_rows() {
                    if let Some(hp) = &next_x_pre { keep.push(hp.shallow_clone()); }
                    let hd = [y.shallow_clone(), h2.shallow_clone(), x2.shallow_clone(), m.shallow_clone(), h3.shallow_clone()];
                    keep.extend([hh, a_pre, a_post, a_comb, y, h2, f_post, f_comb, x2, m]);
                    hs.push(hd);
                }
                mid.push(m4);
                obuf.push(o);
                obuf_q8.push(oq8_opt);
                h = h3;
                pre_mix = f_pre;
                if debug_rows() { keep.extend([h.shallow_clone(), pre_mix.shallow_clone()]); }
            }
            close(&mut segs, seg_layers.last().unwrap(), host, &mid, seqs);
            if !hs.is_empty() { for i in 0..mid.len() { self.rows_dbg(i, &mid[i], &obuf[i], &hs[i], None); } }
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            let fin_pre = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
            let x = crate::ablate::clamp_final(rmsn(&fin_pre, &self.norm, c.norm_eps));
            let hid = (!hid_parts.is_empty()).then(|| Tensor::cat(&hid_parts, 1));
            end().expect("capture end");
            let fin_x = Owned::take();
            fin_x.replay();
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            let logits = self.logits_local(&x);
            end().expect("capture end");
            let fin_head = Owned::take();
            let skip = skip_head();
            if !skip { fin_head.replay(); }
            if !skip && debug_rows() { ROWS_DBG.with(|d| d.borrow_mut().push(("logits".into(), self.logits_full(&logits).narrow(0, 0, 1).to_device(Device::Cpu)))); }
            if debug_rows() { keep.extend(hid_parts); }
            for (s, &n) in seqs.iter_mut().zip(&key) { s.advance(n as i64); }
            let out = (if skip { x.copy() } else { logits.copy() }, hid.as_ref().map(|h| h.copy()));
            let fence = [super::kern::Event::new(), super::kern::Event::new()];
            fence[0].record();
            let mg = MidGraph { eager, segs, seg_layers, seg_eng, desc, slot, rings_at, fence, host: pinned, calls: std::cell::Cell::new(1) };
            graphs.insert(gkey, DecodeGraph { mg: Some(mg), cg: None, pos, h0, rows, s1: Vec::new(), s3: Vec::new(), fin_x, fin_head, mid, obuf, obuf_q8, hs, x_out: x, logits, hid, used: self.graph_clock.get(), _keep: keep });
            super::mem::occupy();
            return out;
        }
        let (mut s13a, mut s1_eager, mut s3a, mut s3_sh, mut s3b, mut idx_hosts, mut pred_hosts, mut pred_w_hosts, mut pred_l2_hosts, mut pred_l2_w_hosts, mut pred2_hosts, mut pred2_w_hosts, mut vsplit_t, mut evs, mut evs_s1) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut vsplit_pre: Vec<Option<(Tensor, Tensor)>> = Vec::new();
        let mut wts_hosts: Vec<super::kern::RouteHost> = Vec::new();
        let mut next_x_pre: Option<Tensor> = None;
        let pf_s1 = super::expert_cache::prefetch_s1_on();
        let pf_s2 = super::expert_cache::prefetch_s2_on();
        let pf_l2 = super::expert_cache::prefetch_l2_on() || super::expert_cache::prefetch_l2_idle_on();
        let use_cmg = mid_graph_on() && cache_mid_graph_on() && !pf_s2 && self.expert_cache.is_some()
            && total <= mid_graph_max() && attn_fused() && attn_multi_on() && ops_fused() && !parity() && graph_on();
        let mb = if use_cmg { super::kern::attn_multi_bytes() } else { 0 };
        let mg_rings_at = if use_cmg { (mb + 255) / 256 * 256 } else { 0 };
        let mg_slot = if use_cmg { mg_rings_at + 16 * 8 } else { 0 };
        let nl = self.layers.len();
        let mg_desc = use_cmg.then(|| Tensor::zeros([(nl * mg_slot) as i64], (Kind::Uint8, dev)));
        let mg_host = use_cmg.then(|| [super::kern::HostBuf::new(nl * mg_slot), super::kern::HostBuf::new(nl * mg_slot)]);
        let mg_fence = use_cmg.then(|| { let f = [super::kern::Event::new(), super::kern::Event::new()]; f[0].record(); f[1].record(); f });
        let scale = (c.head_dim as f64).powf(-0.5);
        let dbg = debug_rows();
        let mut shared_o: Option<Tensor> = None;
        let mut shared_oq8: Option<(Tensor, Tensor)> = None;
        // TP2 CacheGraph cross-layer reusable buffers (!dbg): avoids pinning 40 distinct [T, 4, D] h2 & h3 + [T, D] pre
        // buffers in GRAPH_POOL across layers (only one layer executes at a time; h3 ping-pongs across 2 buffers so layer i
        // reads h_buf[(i-1)%2] and writes h_buf[i%2] with zero aliasing).
        let cg_shared = (self.expert_cache.is_some() && !dbg).then(|| (
            Tensor::empty([total, 4, c.dim], (Kind::BFloat16, dev)),
            Tensor::empty([total, c.dim], (Kind::BFloat16, dev)),
            [Tensor::empty([total, 4, c.dim], (Kind::BFloat16, dev)), Tensor::empty([total, 4, c.dim], (Kind::BFloat16, dev))],
            Tensor::empty([total, c.dim], (Kind::BFloat16, dev)),
        ));
        if let Some((sh2, sh2p, [sh3a, sh3b], sh3p)) = &cg_shared {
            keep.extend([sh2.shallow_clone(), sh2p.shallow_clone(), sh3a.shallow_clone(), sh3b.shallow_clone(), sh3p.shallow_clone()]);
        }
        let n_idx = (total * c.n_active) as usize;
        for (i, layer) in self.layers.iter().enumerate() {
            let l = layer.id;
            let has_ec = self.expert_cache.is_some();
            let idx_h_opt = has_ec.then(|| super::kern::RouteHost::new(n_idx * 8));
            let wts_h_opt = has_ec.then(|| super::kern::RouteHost::new(n_idx * 4));
            let pred_h_opt = (has_ec && pf_s1).then(|| super::kern::RouteHost::prediction(n_idx * 8, dev));
            let pred_w_h_opt = (has_ec && pf_s1).then(|| super::kern::RouteHost::new(n_idx * 4));
            let pred_l2_h_opt = (has_ec && pf_l2).then(|| super::kern::RouteHost::new(n_idx * 8));
            let pred_l2_w_h_opt = (has_ec && pf_l2).then(|| super::kern::RouteHost::new(n_idx * 4));
            let ev_opt = has_ec.then(super::kern::Event::new);
            let p2_h = (has_ec && pf_s2).then(|| super::kern::RouteHost::new(n_idx * 8));
            let p2w_h = (has_ec && pf_s2).then(|| super::kern::RouteHost::new(n_idx * 4));
            let ev_s1 = (has_ec && pf_s2).then(super::kern::Event::new);
            begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
            let hh = match (&layer.engram, rows.get(&l)) { (Some(en), Some(r)) => self.engram_decode(en, &h, r), _ => h.shallow_clone() };
            if want_hid && c.dspark_targets.contains(&l) { hid_parts.push(hh.mean_dim([1].as_slice(), false, Kind::BFloat16)); }
            // the attention input reads the previous mixes (pre_mix); this sublayer's mixes are first read by its hc_post
            // after the attention, so with DS41_HC_JOBS they run inside the joint q / kv projection's grid (partial sums)
            // and wq_b's (finalize) instead of before them (kern::hc_mix_jobs)
            let (a_pre, a_post, a_comb) = self.hc_mixes_jobs(&hh, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
            let x_pre = match next_x_pre.take() { Some(p) if !engram_layers.contains(&l) => p, _ => Self::hc_pre(&hh, &pre_mix) };
            let (x, x_q8) = site_z_q8_opt(&layer.attn_norm, &x_pre, c.norm_eps);
            let (qr, q, kv) = self.attn_in_to(layer, &x, x_q8.as_ref(), &pos, replay_q(&mid));
            assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after the attention input");
            let m4 = [x, qr, q, kv];
            let in_cmg = use_cmg && self.mid_in_graph(l) && {
                let host0 = pinned_bytes(&mg_host.as_ref().unwrap()[0]);
                self.mid_fill(layer, &m4[3], &pos, seqs, &offs, &key, &starts, &mut sh, mg_rings_at, &mut host0[i * mg_slot..(i + 1) * mg_slot])
            };
            if in_cmg {
                // Fused s1 + mid (sparse_attn_multi_dev + win_commit_rows) + s3a in ONE CUDA Graph!
                let cache = self.expert_cache.as_ref().unwrap();
                let idx_h = idx_h_opt.unwrap();
                let wts_h = wts_h_opt.unwrap();
                let pred_h = pred_h_opt;
                let pred_w_h = pred_w_h_opt;
                let pred_l2_h = pred_l2_h_opt;
                let pred_l2_w_h = pred_l2_w_h_opt;
                let ev = ev_opt.unwrap();
                let v = self.mid_seqs(layer, &m4[3], &pos, seqs, &offs, &key, &starts, &mut sh);
                let refs: Vec<_> = v.iter().map(|(a, b, cc, ix, st, lo)| (a, b, cc.as_ref(), ix, *st, *lo)).collect();
                let md = unsafe { (mg_desc.as_ref().unwrap().data_ptr() as *const u8).add(i * mg_slot) };
                let fuse_ar = direct_q8 && self.fuse_arn_hc(total);
                let (o, y) = if direct_q8 {
                    let h_heads = m4[2].size()[1];
                    let oq = Tensor::empty([total, h_heads * c.head_dim], (Kind::Uint8, dev));
                    let os = Tensor::empty([total, h_heads * c.head_dim / 32], (Kind::Uint8, dev));
                    let _ = super::kern::sparse_attn_multi_dev_raq_q8(&m4[2], &refs, c.window, &pos, &layer.attn.sink, scale, &oq, &os, md.cast(), layer.attn.rope.freqs());
                    if !deferred { super::kern::win_commit_rows(unsafe { md.add(mg_rings_at) }.cast(), &m4[3], &pos, c.window); }
                    let y = self.attn_out_q8_impl(layer, &oq, &os, fuse_ar);
                    if dbg { keep.extend([oq, os]); }
                    (Tensor::empty([0], (Kind::BFloat16, dev)), y)
                } else {
                    let o = Tensor::empty_like(&m4[2]);
                    let _ = super::kern::sparse_attn_multi_dev_raq(&m4[2], &refs, c.window, &pos, &layer.attn.sink, scale, &o, md.cast(), self.attn_raq_on().then(|| layer.attn.rope.freqs()));
                    if !deferred { super::kern::win_commit_rows(unsafe { md.add(mg_rings_at) }.cast(), &m4[3], &pos, c.window); }
                    let y = self.attn_out_ex(layer, &o, &pos, self.attn_raq_on());
                    (o, y)
                };
                let (h2, h2_pre) = if fuse_ar {
                    super::kern::arn_hc(&y, &hh, &a_post, &a_comb, &a_pre, cg_shared.as_ref().map(|v| (&v.0, &v.1)))
                } else if let Some((sh2, sh2p, _, _)) = &cg_shared {
                    Self::hc_post_pre_into(&y, &hh, &a_post, &a_comb, &a_pre, sh2, sh2p);
                    (sh2.shallow_clone(), sh2p.shallow_clone())
                } else {
                    Self::hc_post_pre(&y, &hh, &a_post, &a_comb, &a_pre)
                };
                let (x2, x2_q8) = site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let (top, wts) = self.graph_route(&layer.moe, &x2, None, &idx_h, &wts_h,
                    pred_hosts.last().and_then(super::kern::RouteHost::correction));
                if pf_s1 && i + 1 < self.layers.len() {
                    self.predict_next(i, &x2, &h2_pre, (&top, &wts), pred_h.as_ref().unwrap(), pred_w_h.as_ref().unwrap(),
                                      dbg, &mut keep);
                }
                if pf_l2 && i + 2 < self.layers.len() {
                    let x2_l2 = rmsn(&h2_pre, &self.layers[i + 2].ffn_norm, c.norm_eps);
                    let (ptop2, pwts2) = self.graph_route(&self.layers[i + 2].moe, &x2_l2, None,
                        pred_l2_h.as_ref().unwrap(), pred_l2_w_h.as_ref().unwrap(), None);
                    if dbg { keep.extend([ptop2, pwts2]); }
                }
                end().expect("capture end");
                let g13a = Owned::take();
                let host0 = pinned_bytes(&mg_host.as_ref().unwrap()[0]);
                super::kern::h2d(unsafe { (mg_desc.as_ref().unwrap().data_ptr() as *mut u8).add(i * mg_slot) }.cast(), &host0[i * mg_slot..(i + 1) * mg_slot]);
                let snaps = self.mid_ck_pre(&[i], seqs, &key, &starts);
                g13a.replay();
                mid.push(m4);
                self.mid_ck_post(snaps, &mid, &pos, seqs, &offs, &starts);
                ev.record();
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (xq, xs) = match x2_q8 { Some(pair) => pair, None => super::kern::act_quant_fp8(&x2) };
                let ys = self.moe_shared_q(&layer.moe, &x2, Some((&xq, &xs)));
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after s3_sh");
                end().expect("capture end");
                let g3_sh = Owned::take();
                g3_sh.replay();
                ev.sync();
                let idx_slice = unsafe { std::slice::from_raw_parts(idx_h.bytes().as_ptr() as *const i64, n_idx) };
                let wts_slice = unsafe { std::slice::from_raw_parts(wts_h.bytes().as_ptr() as *const f32, n_idx) };
                let next_pred = (pf_s1 && i + 1 < self.layers.len()).then(|| {
                    let ps = unsafe { std::slice::from_raw_parts(pred_h.as_ref().unwrap().bytes().as_ptr() as *const i64, n_idx) };
                    let pw = unsafe { std::slice::from_raw_parts(pred_w_h.as_ref().unwrap().bytes().as_ptr() as *const f32, n_idx) };
                    (self.layers[i + 1].id, ps, pred_h.as_ref().unwrap().ranking(pw), total)
                });
                let next2_pred = (pf_l2 && i + 2 < self.layers.len()).then(|| {
                    let ps = unsafe { std::slice::from_raw_parts(pred_l2_h.as_ref().unwrap().bytes().as_ptr() as *const i64, n_idx) };
                    let pw = unsafe { std::slice::from_raw_parts(pred_l2_w_h.as_ref().unwrap().bytes().as_ptr() as *const f32, n_idx) };
                    (self.layers[i + 2].id, ps, Some(pw), total)
                });
                let _ = cache.ensure_layer(l, idx_slice, Some(wts_slice), next_pred, next2_pred);
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let il = self.sp.i1 - self.sp.i0;
                let m = moe_slot_ar(&self.sp.world, &xq, &xs, &top, &wts, cache.pool_ptrs(), cache.slot_dev(l), il, c.n_experts, Some(&ys));
                let fuse_next = i + 1 >= self.layers.len() || !engram_layers.contains(&self.layers[i + 1].id);
                let (h3, h3_pre) = if let Some((_, _, sh3_pair, sh3p)) = &cg_shared {
                    let h3_dst = &sh3_pair[i % 2];
                    if fuse_next {
                        Self::hc_post_pre_into(&m, &h2, &f_post, &f_comb, &f_pre, h3_dst, sh3p);
                        (h3_dst.shallow_clone(), Some(sh3p.shallow_clone()))
                    } else {
                        Self::hc_post_into(&m, &h2, &f_post, &f_comb, h3_dst);
                        (h3_dst.shallow_clone(), None)
                    }
                } else if fuse_next {
                    let (h3, hp) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                    (h3, Some(hp))
                } else {
                    (Self::hc_post(&m, &h2, &f_post, &f_comb), None)
                };
                end().expect("capture end");
                let g3b = Owned::take();
                g3b.replay();
                vsplit_pre.push(h3_pre.as_ref().map(|hp| (f_pre.shallow_clone(), hp.shallow_clone())));
                next_x_pre = h3_pre;
                s13a.push(Some(g13a));
                s1_eager.push(None);
                s3a.push(None);
                s3_sh.push(g3_sh);
                s3b.push(g3b);
                idx_hosts.push(idx_h);
                wts_hosts.push(wts_h);
                if let (Some(ph), Some(pwh)) = (pred_h, pred_w_h) { pred_hosts.push(ph); pred_w_hosts.push(pwh); }
                if let (Some(pl2), Some(pl2w)) = (pred_l2_h, pred_l2_w_h) { pred_l2_hosts.push(pl2); pred_l2_w_hosts.push(pl2w); }
                if let (Some(p2), Some(p2w)) = (p2_h, p2w_h) { pred2_hosts.push(p2); pred2_w_hosts.push(p2w); }
                vsplit_t.push([xq.shallow_clone(), xs.shallow_clone(), top.shallow_clone(), wts.shallow_clone(), ys.shallow_clone(), h2.shallow_clone(), f_post.shallow_clone(), f_comb.shallow_clone(), h3.shallow_clone()]);
                evs.push(ev);
                if let Some(es1) = ev_s1 { evs_s1.push(es1); }
                if dbg {
                    let hd = [y.shallow_clone(), h2.shallow_clone(), x2.shallow_clone(), m.shallow_clone(), h3.shallow_clone()];
                    keep.extend([hh, a_pre, a_post, a_comb, y, x2, m]);
                    self.rows_dbg(mid.len() - 1, mid.last().unwrap(), &o, &hd, None);
                    hs.push(hd);
                }
                obuf.push(o);
                obuf_q8.push(None);
                h = h3;
                pre_mix = f_pre;
                if dbg { keep.extend([h.shallow_clone(), pre_mix.shallow_clone()]); }
                continue;
            }
            if pf_s2 {
                if let (Some(p2h), Some(p2wh)) = (p2_h.as_ref(), p2w_h.as_ref()) {
                    let x_s2 = rmsn(&x_pre, &layer.ffn_norm, c.norm_eps);
                    let (p2top, p2wts) = self.graph_route(&layer.moe, &x_s2, None, p2h, p2wh, None);
                    if dbg { keep.extend([p2top, p2wts]); }
                }
            }
            end().expect("capture end");
            let g1 = Owned::take();
            g1.replay();
            if pf_s2 { if let Some(ev) = ev_s1.as_ref() { ev.record(); } }
            if self.expert_cache.is_some() {
                s1_eager.push(Some(g1));
                s13a.push(None);
            } else {
                s1.push(g1);
            }
            let (o, oq8_opt) = if direct_q8 {
                let (oq, os) = if dbg {
                    run_mid_q8(i, layer, &m4, &pos, None, &mut sh, seqs).unwrap()
                } else {
                    let (soq, sos) = shared_oq8.get_or_insert_with(|| {
                        let hh = m4[2].size()[1];
                        (Tensor::empty([total, hh * c.head_dim], (Kind::Uint8, dev)),
                         Tensor::empty([total, hh * c.head_dim / 32], (Kind::Uint8, dev)))
                    });
                    let _ = run_mid_q8(i, layer, &m4, &pos, Some((soq, sos)), &mut sh, seqs);
                    (soq.shallow_clone(), sos.shallow_clone())
                };
                (Tensor::empty([0], (Kind::BFloat16, dev)), Some((oq, os)))
            } else {
                let oo = if dbg {
                    run_mid(i, layer, &m4, &pos, None, &mut sh, seqs).unwrap()
                } else {
                    let so = shared_o.get_or_insert_with(|| Tensor::empty_like(&m4[2]));
                    let _ = run_mid(i, layer, &m4, &pos, Some(so), &mut sh, seqs);
                    so.shallow_clone()
                };
                (oo, None)
            };
            if pf_s2 {
                if let (Some(cache), Some(ev), Some(p2h), Some(p2wh)) = (&self.expert_cache, ev_s1.as_ref(), p2_h.as_ref(), p2w_h.as_ref()) {
                    ev.sync();
                    let p2i = unsafe { std::slice::from_raw_parts(p2h.bytes().as_ptr() as *const i64, n_idx) };
                    let p2w = unsafe { std::slice::from_raw_parts(p2wh.bytes().as_ptr() as *const f32, n_idx) };
                    cache.refine_prefetch(l, p2i, p2w, total);
                }
            }
            let (y, h2, f_pre, f_post, f_comb, x2, m, h3) = if let Some(cache) = &self.expert_cache {
                let idx_h = idx_h_opt.unwrap();
                let wts_h = wts_h_opt.unwrap();
                let pred_h = pred_h_opt;
                let pred_w_h = pred_w_h_opt;
                let pred_l2_h = pred_l2_h_opt;
                let pred_l2_w_h = pred_l2_w_h_opt;
                let ev = ev_opt.unwrap();
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let fuse_ar = oq8_opt.is_some() && self.fuse_arn_hc(total);
                let y = if let Some((oq, os)) = &oq8_opt { self.attn_out_q8_impl(layer, oq, os, fuse_ar) } else { self.attn_out_ex(layer, &o, &pos, self.attn_raq_on()) };
                let (h2, h2_pre) = if fuse_ar {
                    super::kern::arn_hc(&y, &hh, &a_post, &a_comb, &a_pre, cg_shared.as_ref().map(|v| (&v.0, &v.1)))
                } else if let Some((sh2, sh2p, _, _)) = &cg_shared {
                    Self::hc_post_pre_into(&y, &hh, &a_post, &a_comb, &a_pre, sh2, sh2p);
                    (sh2.shallow_clone(), sh2p.shallow_clone())
                } else {
                    Self::hc_post_pre(&y, &hh, &a_post, &a_comb, &a_pre)
                };
                let (x2, x2_q8) = site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let (top, wts) = self.graph_route(&layer.moe, &x2, None, &idx_h, &wts_h,
                    pred_hosts.last().and_then(super::kern::RouteHost::correction));
                if pf_s1 && i + 1 < self.layers.len() {
                    self.predict_next(i, &x2, &h2_pre, (&top, &wts), pred_h.as_ref().unwrap(), pred_w_h.as_ref().unwrap(),
                                      dbg, &mut keep);
                }
                if pf_l2 && i + 2 < self.layers.len() {
                    let x2_l2 = rmsn(&h2_pre, &self.layers[i + 2].ffn_norm, c.norm_eps);
                    let (ptop2, pwts2) = self.graph_route(&self.layers[i + 2].moe, &x2_l2, None,
                        pred_l2_h.as_ref().unwrap(), pred_l2_w_h.as_ref().unwrap(), None);
                    if dbg { keep.extend([ptop2, pwts2]); }
                }
                end().expect("capture end");
                let g3a = Owned::take();
                g3a.replay();
                ev.record();
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (xq, xs) = match x2_q8 { Some(pair) => pair, None => super::kern::act_quant_fp8(&x2) };
                let ys = self.moe_shared_q(&layer.moe, &x2, Some((&xq, &xs)));
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after s3_sh");
                end().expect("capture end");
                let g3_sh = Owned::take();
                g3_sh.replay();
                ev.sync();
                let idx_slice = unsafe { std::slice::from_raw_parts(idx_h.bytes().as_ptr() as *const i64, n_idx) };
                let wts_slice = unsafe { std::slice::from_raw_parts(wts_h.bytes().as_ptr() as *const f32, n_idx) };
                let next_pred = (pf_s1 && i + 1 < self.layers.len()).then(|| {
                    let ps = unsafe { std::slice::from_raw_parts(pred_h.as_ref().unwrap().bytes().as_ptr() as *const i64, n_idx) };
                    let pw = unsafe { std::slice::from_raw_parts(pred_w_h.as_ref().unwrap().bytes().as_ptr() as *const f32, n_idx) };
                    (self.layers[i + 1].id, ps, pred_h.as_ref().unwrap().ranking(pw), total)
                });
                let next2_pred = (pf_l2 && i + 2 < self.layers.len()).then(|| {
                    let ps = unsafe { std::slice::from_raw_parts(pred_l2_h.as_ref().unwrap().bytes().as_ptr() as *const i64, n_idx) };
                    let pw = unsafe { std::slice::from_raw_parts(pred_l2_w_h.as_ref().unwrap().bytes().as_ptr() as *const f32, n_idx) };
                    (self.layers[i + 2].id, ps, Some(pw), total)
                });
                let _ = cache.ensure_layer(l, idx_slice, Some(wts_slice), next_pred, next2_pred);
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let il = self.sp.i1 - self.sp.i0;
                let m = moe_slot_ar(&self.sp.world, &xq, &xs, &top, &wts, cache.pool_ptrs(), cache.slot_dev(l), il, c.n_experts, Some(&ys));
                let fuse_next = i + 1 >= self.layers.len() || !engram_layers.contains(&self.layers[i + 1].id);
                let (h3, h3_pre) = if let Some((_, _, sh3_pair, sh3p)) = &cg_shared {
                    let h3_dst = &sh3_pair[i % 2];
                    if fuse_next {
                        Self::hc_post_pre_into(&m, &h2, &f_post, &f_comb, &f_pre, h3_dst, sh3p);
                        (h3_dst.shallow_clone(), Some(sh3p.shallow_clone()))
                    } else {
                        Self::hc_post_into(&m, &h2, &f_post, &f_comb, h3_dst);
                        (h3_dst.shallow_clone(), None)
                    }
                } else if fuse_next {
                    let (h3, hp) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                    (h3, Some(hp))
                } else {
                    (Self::hc_post(&m, &h2, &f_post, &f_comb), None)
                };
                end().expect("capture end");
                let g3b = Owned::take();
                g3b.replay();
                vsplit_pre.push(h3_pre.as_ref().map(|hp| (f_pre.shallow_clone(), hp.shallow_clone())));
                next_x_pre = h3_pre;
                s3a.push(Some(g3a));
                s3_sh.push(g3_sh);
                s3b.push(g3b);
                idx_hosts.push(idx_h);
                wts_hosts.push(wts_h);
                if let (Some(ph), Some(pwh)) = (pred_h, pred_w_h) { pred_hosts.push(ph); pred_w_hosts.push(pwh); }
                if let (Some(pl2), Some(pl2w)) = (pred_l2_h, pred_l2_w_h) { pred_l2_hosts.push(pl2); pred_l2_w_hosts.push(pl2w); }
                if let (Some(p2), Some(p2w)) = (p2_h, p2w_h) { pred2_hosts.push(p2); pred2_w_hosts.push(p2w); }
                vsplit_t.push([xq.shallow_clone(), xs.shallow_clone(), top.shallow_clone(), wts.shallow_clone(), ys.shallow_clone(), h2.shallow_clone(), f_post.shallow_clone(), f_comb.shallow_clone(), h3.shallow_clone()]);
                evs.push(ev);
                if let Some(es1) = ev_s1 { evs_s1.push(es1); }
                (y, h2, f_pre, f_post, f_comb, x2, m, h3)
            } else {
                begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
                let fuse_ar = oq8_opt.is_some() && self.fuse_arn_hc(total);
                let y = if let Some((oq, os)) = &oq8_opt { self.attn_out_q8_impl(layer, oq, os, fuse_ar) } else { self.attn_out_ex(layer, &o, &pos, self.attn_raq_on()) };
                let (h2, h2_pre) = if fuse_ar {
                    super::kern::arn_hc(&y, &hh, &a_post, &a_comb, &a_pre, None)
                } else { Self::hc_post_pre(&y, &hh, &a_post, &a_comb, &a_pre) };
                // (likewise: the FFN input reads a_pre, these mixes are first read by the hc_post after the MoE; the jobs go
                // to the shared expert's two GEMVs)
                let (f_pre, f_post, f_comb) = self.hc_mixes_jobs(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
                let (x2, q8) = site_z_q8_opt(&layer.ffn_norm, &h2_pre, c.norm_eps);
                let m = self.moe_with_q8(&layer.moe, &x2, q8.as_ref());
                assert!(super::kern::hc_jobs_done(), "mHC mix jobs left after the MoE");
                let fuse_next = i + 1 >= self.layers.len() || !engram_layers.contains(&self.layers[i + 1].id);
                let (h3, h3_pre) = if fuse_next {
                    let (h3, hp) = Self::hc_post_pre(&m, &h2, &f_post, &f_comb, &f_pre);
                    (h3, Some(hp))
                } else {
                    (Self::hc_post(&m, &h2, &f_post, &f_comb), None)
                };
                end().expect("capture end");
                let g3 = Owned::take();
                g3.replay();
                if dbg { if let Some(hp) = &h3_pre { keep.push(hp.shallow_clone()); } }
                next_x_pre = h3_pre;
                s3.push(g3);
                (y, h2, f_pre, f_post, f_comb, x2, m, h3)
            };
            if dbg {
                let hd = [y.shallow_clone(), h2.shallow_clone(), x2.shallow_clone(), m.shallow_clone(), h3.shallow_clone()];
                keep.extend([hh, a_pre, a_post, a_comb, y, h2, f_post, f_comb, x2, m]);
                self.rows_dbg(mid.len(), &m4, &o, &hd, None);
                hs.push(hd);
            }
            mid.push(m4);
            obuf.push(o);
            obuf_q8.push(oq8_opt);
            h = h3;
            pre_mix = f_pre;
            if dbg { keep.extend([h.shallow_clone(), pre_mix.shallow_clone()]); }
        }
        if let Some(f) = &mg_fence { f[0].record(); }
        let cg = self.expert_cache.is_some().then(|| CacheGraph {
            pairs: self.capture_pairs(&vsplit_t, &vsplit_pre, total),
            s13a, s1_eager, s3a, s3_sh, s3b, idx_hosts, wts_hosts, pred_hosts, pred_w_hosts, pred_l2_hosts, pred_l2_w_hosts, pred2_hosts, pred2_w_hosts, vsplit_t, vsplit_pre, evs, evs_s1,
            mg_desc, mg_host, mg_fence, mg_calls: std::cell::Cell::new(1), mg_rings_at, mg_slot, total_rows: total, topk: c.n_active,
        });
        begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
        let fin_pre = match next_x_pre.take() { Some(p) => p, None => Self::hc_pre(&h, &pre_mix) };
        let x = crate::ablate::clamp_final(rmsn(&fin_pre, &self.norm, c.norm_eps));
        let hid = (!hid_parts.is_empty()).then(|| Tensor::cat(&hid_parts, 1));
        end().expect("capture end");
        let fin_x = Owned::take();
        fin_x.replay();
        begin_pool(super::mem::GRAPH_POOL).expect("capture begin");
        let logits = self.logits_local(&x);
        end().expect("capture end");
        let fin_head = Owned::take();
        let skip = skip_head();
        if !skip { fin_head.replay(); }
        if !skip && debug_rows() { ROWS_DBG.with(|d| d.borrow_mut().push(("logits".into(), self.logits_full(&logits).narrow(0, 0, 1).to_device(Device::Cpu)))); }
        if dbg { keep.extend(hid_parts); }
        for (s, &n) in seqs.iter_mut().zip(&key) { s.advance(n as i64); }
        let out = (if skip { x.copy() } else { logits.copy() }, hid.as_ref().map(|h| h.copy()));
        graphs.insert(gkey, DecodeGraph { mg: None, cg, pos, h0, rows, s1, s3, fin_x, fin_head, mid, obuf, obuf_q8, hs, x_out: x, logits, hid, used: self.graph_clock.get(), _keep: keep });
        super::mem::occupy();
        out
    }

    /// DS41_MID_GRAPH: layers whose middle (sparse attention + window commit) runs inside the decode / verify graphs: not a
    /// KV or index source (those keep their compressor / indexer in the eager middle).
    fn mid_in_graph(&self, l: usize) -> bool { !self.c.is_kv_source(l) && !self.c.is_index_source(l) }
    /// The sparse attention inputs of a captured middle for this step's sequences: (ring, the sequence's chunk keys,
    /// compressed pool, indices, start, lo) as attn_prep gives them (no compressor / indexer work for these layers).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn mid_seqs(&self, layer: &Layer, kv: &Tensor, pos: &Tensor, seqs: &mut [&mut Seq], offs: &[i64], key: &[usize], starts: &[i64], sh: &mut [Shared])
        -> Vec<(Tensor, Tensor, Option<Tensor>, Tensor, i64, i64)> {
        seqs.iter_mut().enumerate().map(|(b, seq)| {
            let r = |t: &Tensor| t.narrow(0, offs[b], key[b] as i64);
            let kb = r(kv);
            let (ring, ckv, ci) = self.attn_prep(layer, &kb, &kb, seq, &r(pos), starts[b], &mut sh[b]);
            (ring, kb, ckv, ci, starts[b], sh[b].win_lo)
        }).collect()
    }
    /// The device descriptor bytes of a captured middle (attention Multi at 0, ring pointers per row at `rings_at`) for
    /// this step; false when the batched attention does not take these sequences.
    #[allow(clippy::too_many_arguments)]
    fn mid_fill(&self, layer: &Layer, kv: &Tensor, pos: &Tensor, seqs: &mut [&mut Seq], offs: &[i64], key: &[usize], starts: &[i64], sh: &mut [Shared],
                rings_at: usize, buf: &mut [u8]) -> bool {
        let v = self.mid_seqs(layer, kv, pos, seqs, offs, key, starts, sh);
        if v.iter().any(|s| !s.0.is_contiguous() || s.0.kind() != Kind::BFloat16) { return false; }
        let refs: Vec<_> = v.iter().map(|(a, b, c, i, s, l)| (a, b, c.as_ref(), i, *s, *l)).collect();
        // (a fused capture needs at most MAXT tiles per split: K <= window + index top-k stays far below that)
        if super::kern::attn_multi_build(&refs, self.c.window, pos, self.sp.local_heads(&self.c), &mut buf[..rings_at]) != Some(true) { return false; }
        let mut row = 0;
        for (b, s) in v.iter().enumerate() {
            for _ in 0..key[b] { buf[rings_at + 8 * row..rings_at + 8 * row + 8].copy_from_slice(&(s.0.data_ptr() as u64).to_le_bytes()); row += 1; }
        }
        true
    }
    /// Checkpoint positions (prefix cache) inside this step's rows: the ring of every captured-middle layer in `layers`
    /// as a chunk ending there leaves it (attn_commit's ck_req handling): copies taken before the replay commits ...
    fn mid_ck_pre(&self, layers: &[usize], seqs: &[&mut Seq], key: &[usize], starts: &[i64]) -> Vec<(usize, i64, usize, Tensor)> {
        let mut v = Vec::new();
        if !ops_fused() { return v; }
        for (b, seq) in seqs.iter().enumerate() {
            for &p in &seq.ck_req {
                if p > starts[b] && p <= starts[b] + key[b] as i64 {
                    for &i in layers { let l = self.layers[i].id; if seq.win[l].is_contiguous() { v.push((b, p, i, seq.win[l].copy())); } }
                }
            }
        }
        v
    }
    /// ... and, after it, the chunk's rows up to the checkpoint committed into those copies.
    fn mid_ck_post(&self, snaps: Vec<(usize, i64, usize, Tensor)>, mid: &[[Tensor; 4]], pos: &Tensor, seqs: &mut [&mut Seq], offs: &[i64], starts: &[i64]) {
        for (b, p, i, ring) in snaps {
            let n = p - starts[b];
            super::kern::win_commit(&ring, &mid[i][3].narrow(0, offs[b], n), &pos.narrow(0, offs[b], n));
            seqs[b].ck_cap.entry(p).or_default().win.insert(self.layers[i].id, ring);
        }
    }

    /// Tree-aware verification forward (DS41_SPEC_TREE). Reuses already-captured `DecodeGraph` (including `MidGraph`
    /// with per-row ancestor tables and null ring pointers for branch rows) when available, falling back to an exact
    /// eager layer loop otherwise.
    fn rows_graph_trees(
        &self,
        seqs: &mut [&mut Seq],
        trees: &[super::tree::VerifyTree],
    ) -> (Tensor, Option<Tensor>, Vec<Option<TreeState>>) {
        let _g = crate::rtorch::no_grad_guard();
        let _wide = super::kern::WideScope::new();
        let c = &self.c;
        let dev = self.dev;
        let key: Vec<usize> = trees.iter().map(|t| t.len()).collect();
        let offs: Vec<i64> = key.iter().scan(0i64, |a, &n| { let o = *a; *a += n as i64; Some(o) }).collect();
        let total: i64 = key.iter().sum::<usize>() as i64;
        let starts: Vec<i64> = seqs.iter().zip(trees).map(|(s, t)| {
            let need = if t.is_chain() { t.len() as i64 } else { (t.len() as i64) * 2 };
            assert!(s.pos + need <= s.cap, "sequence capacity {} exceeded", s.cap);
            s.pos
        }).collect();
        let hashes: Vec<Vec<Vec<i64>>> = seqs.iter_mut().zip(trees).map(|(s, t)| {
            if t.is_chain() { self.push_hashes(s, &t.ids) } else { self.hashes_tree(s, t) }
        }).collect();
        let flat: Vec<i64> = trees.iter().flat_map(|t| t.ids.iter().copied()).collect();
        if let Some(cache) = &self.expert_cache { cache.prefetch_layer0_tokens(&flat); }
        let e = self.embed(&super::kern::upload_i64(&flat, dev));
        let engram_layers: Vec<usize> = self.hash.as_ref().map_or(vec![], |h| h.layer_ids.iter().copied().filter(|l| self.layers.iter().any(|x| x.id == *l)).collect());
        static EA_TREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let eng_async = *EA_TREE.get_or_init(|| std::env::var("DS41_ENGRAM_ASYNC").map_or(true, |v| v != "0"));
        let eng_async_max = super::kern::inv_rows().max(32);
        let eng_started = std::cell::Cell::new(0usize);
        let start_engram_async = |li: usize| {
            if li < eng_started.get() { return; }
            eng_started.set(li + 1);
            if let (Some(hs), true) = (&self.hash, engram_jit_on() && total <= eng_async_max && eng_async) {
                if let Some(&l) = engram_layers.get(li) {
                    let all: Vec<i64> = hashes.iter().flat_map(|h| h[li].iter().copied()).collect();
                    let hd = engram::rows_async(&self.tables, l, all, hs.head_dim);
                    ENGRAM_PENDING.with(|p| p.borrow_mut().insert(l, hd));
                }
            }
        };
        start_engram_async(0);
        let rows_now = |li: usize, l: usize| -> ERows {
            let all: Vec<i64> = hashes.iter().flat_map(|h| h[li].iter().copied()).collect();
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let out = if total <= super::kern::wide_rows().min(60) && gemv_on() && moe_mx_on() && Self::rdma_arn_on() && self.sp.world > 1 && !parity()
                && *ON.get_or_init(|| std::env::var("DS41_DECODE_ENGRAM_Q").map_or(true, |v| v != "0")
                    && std::env::var("DS41_ENGRAM_AG").map_or(true, |v| v != "0")) {
                self.engram_rows_q(l, &all, total)
            } else { ERows::Bf16(self.engram_rows(l, &all, total)) };
            start_engram_async(li + 1);
            out
        };
        let posv: Vec<i64> = starts.iter().zip(trees).flat_map(|(&st, t)| t.depths.iter().map(move |&d| st + d as i64)).collect();
        let pos_now = super::kern::upload_i64(&posv, dev);
        let want_hid = self.mtp.is_some();
        let anc_tabs: Vec<Vec<[u8; 16]>> = trees.iter().map(|t| t.anc_table()).collect();
        let anc_tensors: Vec<Option<Tensor>> = trees.iter().zip(&anc_tabs).map(|(t, tab)| {
            if t.is_chain() { return None; }
            let flat_anc: Vec<i64> = tab.iter().flat_map(|r| r.iter().map(|&x| x as i64)).collect();
            Some(super::kern::upload_i64(&flat_anc, dev).view([t.len() as i64, 16]))
        }).collect();
        let main_masks: Vec<Vec<bool>> = trees.iter().map(|t| t.main_chain_mask()).collect();
        let mut tstates: Vec<Option<TreeState>> = trees.iter().zip(&starts).map(|(t, &st)| {
            (!t.is_chain()).then(|| TreeState {
                tree: t.clone(),
                start: st,
                win_kv: Vec::new(),
                graph_loc: None,
                kv1: HashMap::new(),
                kv2: HashMap::new(),
                tail_map: HashMap::new(),
                tail_cnt: HashMap::new(),
                idx_maps: HashMap::new(),
            })
        }).collect();
        let mut sh: Vec<Shared> = (0..seqs.len()).map(|_| Shared::default()).collect();

        let run_mid_tree = |layer: &Layer, mid: &[Tensor; 4], pos: &Tensor, obuf: Option<&Tensor>,
                            sh: &mut Vec<Shared>, seqs: &mut [&mut Seq], tstates: &mut [Option<TreeState>]| -> Option<Tensor> {
            let [x, qr, q, kv] = mid;
            let mut outs = Vec::new();
            for (b, seq) in seqs.iter_mut().enumerate() {
                let n = key[b] as i64;
                let r = |t: &Tensor| t.narrow(0, offs[b], n);
                let into = obuf.map(|ob| ob.narrow(0, offs[b], n));
                let o = if let Some(ts) = tstates[b].as_mut() {
                    self.attn_mid_tree(layer, &r(x), &r(qr), &r(q), &r(kv), seq, &r(pos), starts[b],
                                       &anc_tabs[b], anc_tensors[b].as_ref().unwrap(), &mut sh[b], ts, into.as_ref())
                } else {
                    self.attn_mid(layer, &r(x), &r(qr), &r(q), &r(kv), seq, &r(pos), starts[b], &mut sh[b], into.as_ref())
                };
                if obuf.is_none() { outs.push(o); }
            }
            obuf.is_none().then(|| Tensor::cat(&outs, 0))
        };
        let run_mid_tree_q8 = |layer: &Layer, mid: &[Tensor; 4], pos: &Tensor, obuf: (&Tensor, &Tensor),
                               sh: &mut Vec<Shared>, seqs: &mut [&mut Seq], tstates: &mut [Option<TreeState>]| {
            let [x, qr, q, kv] = mid;
            let (oq, os) = obuf;
            for (b, seq) in seqs.iter_mut().enumerate() {
                let n = key[b] as i64;
                let r = |t: &Tensor| t.narrow(0, offs[b], n);
                if let Some(ts) = tstates[b].as_mut() {
                    self.attn_mid_tree_q8(layer, &r(x), &r(qr), &r(q), &r(kv), seq, &r(pos), starts[b],
                                          &anc_tabs[b], anc_tensors[b].as_ref().unwrap(), &mut sh[b], ts, (&r(oq), &r(os)));
                } else {
                    let (ring, ckv, ci) = self.attn_prep(layer, &r(x), &r(qr), seq, &r(pos), starts[b], &mut sh[b]);
                    self.attn_core_q8(layer, &r(q), &r(kv), &ring, ckv.as_ref(), &ci, &r(pos), starts[b], sh[b].win_lo, (&r(oq), &r(os)));
                    self.attn_commit(layer, seq, &r(kv), &r(pos), starts[b]);
                }
            }
        };

        let gkey: Vec<usize> = vec![total as usize];
        self.graph_clock.set(self.graph_clock.get() + 1);
        let mut graphs = self.graph.borrow_mut();
        if graph_on() && !parity() && dump_layers().is_empty() {
            if let Some(g) = graphs.get_mut(&gkey) {
                g.used = self.graph_clock.get();
                let _ = g.pos.copy_(&pos_now);
                let _ = g.h0.copy_(&e.unsqueeze(1).expand([total, c.hc, c.dim], false));
                let jit = engram_jit_on();
                let upload = |l: usize, rows: &mut HashMap<usize, ERows>| {
                    if let Some(li) = engram_layers.iter().position(|x| *x == l) {
                        if let Some(r) = rows.get_mut(&l) {
                            prof("engram", || r.refresh(l, |ids| hashes.iter().flat_map(|h| h[li].iter()).eq(ids), || rows_now(li, l)));
                            start_engram_async(li + 1);
                        }
                    }
                };
                if !jit { for &l in &engram_layers { upload(l, &mut g.rows); } }
                if g.mg.is_some() {
                    let DecodeGraph { mg, rows, mid, pos, obuf, obuf_q8, .. } = &mut *g;
                    let mg = mg.as_ref().unwrap();
                    let cur = mg.calls.get() % 2;
                    mg.fence[cur].sync();
                    for k in 0..mg.segs.len() {
                        if jit { for &l in &mg.seg_eng[k] { upload(l, rows); } }
                        if let (Some(&f), Some(&last)) = (mg.seg_layers[k].first(), mg.seg_layers[k].last()) {
                            let buf = pinned_bytes(&mg.host[cur]);
                            for &i in &mg.seg_layers[k] {
                                assert!(self.mid_fill_trees(&self.layers[i], &mid[i][3], pos, seqs, trees, &anc_tabs, &main_masks,
                                                            &tstates, &offs, &key, &starts, &mut sh, mg.rings_at, &mut buf[i * mg.slot..(i + 1) * mg.slot]),
                                        "captured attention middle no longer applicable (tree)");
                            }
                            super::kern::h2d(unsafe { (mg.desc.data_ptr() as *mut u8).add(f * mg.slot) }.cast(), &buf[f * mg.slot..(last + 1) * mg.slot]);
                        }
                        prof("graph.seg", || mg.segs[k].replay());
                        if let Some(&Some(i)) = mg.eager.get(k) {
                            if let Some((oq, os)) = &obuf_q8[i] { run_mid_tree_q8(&self.layers[i], &mid[i], pos, (oq, os), &mut sh, seqs, &mut tstates); }
                            else { let _ = run_mid_tree(&self.layers[i], &mid[i], pos, Some(&obuf[i]), &mut sh, seqs, &mut tstates); }
                        }
                    }
                    mg.fence[cur].record();
                    mg.calls.set(mg.calls.get() + 1);
                    prof("graph.fin_x", || g.fin_x.replay());
                    if !skip_head() { prof("graph.fin", || g.fin_head.replay()); }
                } else if g.cg.is_some() {
                    let DecodeGraph { cg, rows, mid, pos, obuf, obuf_q8, .. } = &mut *g;
                    let cg = cg.as_ref().unwrap();
                    let cache = self.expert_cache.as_ref().unwrap();
                    let n_idx = (cg.total_rows * cg.topk) as usize;
                    let pf_s1 = super::expert_cache::prefetch_s1_on();
                    let pf_s2 = super::expert_cache::prefetch_s2_on();
                    let pf_l2 = super::expert_cache::prefetch_l2_on() || super::expert_cache::prefetch_l2_idle_on();
                    let cur = cg.mg_calls.get() % 2;
                    if let Some(fence) = &cg.mg_fence { fence[cur].sync(); }
                    for (i, layer) in self.layers.iter().enumerate() {
                        if jit { upload(layer.id, rows); }
                        if let Some(g13a) = &cg.s13a[i] {
                            let buf = pinned_bytes(&cg.mg_host.as_ref().unwrap()[cur]);
                            let slot = cg.mg_slot;
                            assert!(self.mid_fill_trees(layer, &mid[i][3], pos, seqs, trees, &anc_tabs, &main_masks,
                                                        &tstates, &offs, &key, &starts, &mut sh, cg.mg_rings_at, &mut buf[i * slot..(i + 1) * slot]),
                                    "captured cache attention middle no longer applicable (tree)");
                            super::kern::h2d(unsafe { (cg.mg_desc.as_ref().unwrap().data_ptr() as *mut u8).add(i * slot) }.cast(), &buf[i * slot..(i + 1) * slot]);
                            prof("graph.s13a", || g13a.replay());
                        } else {
                            prof("graph.s1", || cg.s1_eager[i].as_ref().unwrap().replay());
                            if pf_s2 { cg.evs_s1[i].record(); }
                            if let Some((oq, os)) = &obuf_q8[i] { run_mid_tree_q8(layer, &mid[i], pos, (oq, os), &mut sh, seqs, &mut tstates); }
                            else { let _ = run_mid_tree(layer, &mid[i], pos, Some(&obuf[i]), &mut sh, seqs, &mut tstates); }
                            if pf_s2 {
                                cg.evs_s1[i].sync();
                                let p2i = unsafe { std::slice::from_raw_parts(cg.pred2_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                                let p2w = unsafe { std::slice::from_raw_parts(cg.pred2_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                                cache.refine_prefetch(layer.id, p2i, p2w, cg.total_rows);
                            }
                            prof("graph.s3a", || cg.s3a[i].as_ref().unwrap().replay());
                        }
                        cg.evs[i].record();
                        prof("graph.s3_sh", || cg.s3_sh[i].replay());
                        let early = self.issue_hot(cg, i);
                        cg.evs[i].sync();
                        let idx_slice = unsafe { std::slice::from_raw_parts(cg.idx_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                        let wts_slice = unsafe { std::slice::from_raw_parts(cg.wts_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                        let next_pred = (pf_s1 && i + 1 < self.layers.len()).then(|| {
                            let ps = unsafe { std::slice::from_raw_parts(cg.pred_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                            let pw = unsafe { std::slice::from_raw_parts(cg.pred_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                            (self.layers[i + 1].id, ps, cg.pred_hosts[i].ranking(pw), cg.total_rows)
                        });
                        let next2_pred = (pf_l2 && i + 2 < self.layers.len()).then(|| {
                            let ps = unsafe { std::slice::from_raw_parts(cg.pred_l2_hosts[i].bytes().as_ptr() as *const i64, n_idx) };
                            let pw = unsafe { std::slice::from_raw_parts(cg.pred_l2_w_hosts[i].bytes().as_ptr() as *const f32, n_idx) };
                            (self.layers[i + 2].id, ps, Some(pw), cg.total_rows)
                        });
                        let (pending, append) = prof("moe.excache", || {
                            cache.begin_verify_split(layer.id, idx_slice, Some(wts_slice), cg.total_rows, next_pred, next2_pred, early)
                        });
                        if let Some((slot_hot, sv)) = pending {
                            let wave = cache.verify_wave_size(&sv, cg.total_rows);
                            let _ = self.run_pairs(cg, i, slot_hot, wave, |sink| {
                                cache.finish_verify_split(sv, next_pred, next2_pred, sink)
                            });
                        } else if early {
                            Self::finish_pairs(cg, i, append);
                        } else {
                            prof("graph.s3b", || cg.s3b[i].replay());
                        }
                    }
                    if let Some(fence) = &cg.mg_fence {
                        fence[cur].record();
                        cg.mg_calls.set(cg.mg_calls.get() + 1);
                    }
                    prof("graph.fin_x", || g.fin_x.replay());
                    if !skip_head() { prof("graph.fin", || g.fin_head.replay()); }
                } else {
                    for (i, layer) in self.layers.iter().enumerate() {
                        if jit { upload(layer.id, &mut g.rows); }
                        prof("graph.s1", || g.s1[i].replay());
                        if let Some((oq, os)) = &g.obuf_q8[i] { run_mid_tree_q8(layer, &g.mid[i], &g.pos, (oq, os), &mut sh, seqs, &mut tstates); }
                        else { let _ = run_mid_tree(layer, &g.mid[i], &g.pos, Some(&g.obuf[i]), &mut sh, seqs, &mut tstates); }
                        prof("graph.s3", || g.s3[i].replay());
                    }
                    prof("graph.fin_x", || g.fin_x.replay());
                    if !skip_head() { prof("graph.fin", || g.fin_head.replay()); }
                }
                for b in 0..seqs.len() {
                    if let Some(ts) = tstates[b].as_mut() {
                        ts.graph_loc = Some((gkey.clone(), offs[b], key[b] as i64));
                    } else {
                        seqs[b].advance(key[b] as i64);
                    }
                }
                return (if skip_head() { g.x_out.copy() } else { g.logits.copy() }, g.hid.as_ref().map(|h| h.copy()), tstates);
            }
        }
        drop(graphs);
        // Eager tree fallback (used when graph for `total` is not yet captured or DS41_GRAPH=0 / kernel tests).
        let mut h = e.unsqueeze(1).repeat([1, c.hc, 1]).contiguous();
        let mut pre_mix = Tensor::zeros([total, c.hc], (Kind::Float, dev));
        let _ = pre_mix.narrow(1, 0, 1).fill_(1.0);
        let mut hid_parts = Vec::new();
        for layer in &self.layers {
            let l = layer.id;
            let hh = match (&layer.engram, engram_layers.iter().position(|&x| x == l)) {
                (Some(en), Some(li)) => self.engram_decode(en, &h, &rows_now(li, l)),
                _ => h.shallow_clone(),
            };
            if want_hid && c.dspark_targets.contains(&l) { hid_parts.push(hh.mean_dim([1].as_slice(), false, Kind::BFloat16)); }
            let (a_pre, a_post, a_comb) = self.hc_mixes(&hh, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base);
            let x = site_z(&layer.attn_norm, &Self::hc_pre(&hh, &pre_mix), c.norm_eps);
            let (qr, q, kv) = self.attn_in(layer, &x, &pos_now);
            for b in 0..seqs.len() {
                if let Some(ts) = tstates[b].as_mut() { ts.win_kv.push(kv.narrow(0, offs[b], key[b] as i64).copy()); }
            }
            let m4 = [x, qr, q, kv];
            // Use the same output projection as the captured graph. The BF16
            // fallback can switch the grouped reduction even when the decoded
            // operands agree, making the first tree depend on warm-up order.
            let y = if self.woa_direct_q8_ok(total) {
                let width = m4[2].size()[1] * c.head_dim;
                let oq = Tensor::empty([total, width], (Kind::Uint8, dev));
                let os = Tensor::empty([total, width / 32], (Kind::Uint8, dev));
                run_mid_tree_q8(layer, &m4, &pos_now, (&oq, &os), &mut sh, seqs, &mut tstates);
                self.attn_out_from_q8(layer, &oq, &os)
            } else {
                let o = run_mid_tree(layer, &m4, &pos_now, None, &mut sh, seqs, &mut tstates).unwrap();
                self.attn_out_ex(layer, &o, &pos_now, self.attn_raq_on())
            };
            let (h2, h2_pre) = Self::hc_post_pre(&y, &hh, &a_post, &a_comb, &a_pre);
            let (f_pre, f_post, f_comb) = self.hc_mixes(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base);
            let x2 = site_z(&layer.ffn_norm, &h2_pre, c.norm_eps);
            let m = self.moe(&layer.moe, &x2);
            h = Self::hc_post(&m, &h2, &f_post, &f_comb);
            pre_mix = f_pre;
        }
        let xf = crate::ablate::clamp_final(rmsn(&Self::hc_pre(&h, &pre_mix), &self.norm, c.norm_eps));
        let out0 = if skip_head() { xf } else { self.logits_local(&xf) };
        let hid = (!hid_parts.is_empty()).then(|| Tensor::cat(&hid_parts, 1));
        for b in 0..seqs.len() {
            if tstates[b].is_none() { seqs[b].advance(key[b] as i64); }
        }
        (out0, hid, tstates)
    }

    #[allow(clippy::too_many_arguments)]
    fn mid_fill_trees(
        &self, layer: &Layer, kv: &Tensor, pos: &Tensor, seqs: &mut [&mut Seq],
        trees: &[super::tree::VerifyTree], anc_tabs: &[Vec<[u8; 16]>], main_masks: &[Vec<bool>],
        tstates: &[Option<TreeState>], offs: &[i64], key: &[usize], starts: &[i64], sh: &mut [Shared],
        rings_at: usize, buf: &mut [u8],
    ) -> bool {
        let c = &self.c;
        let l = layer.id;
        let ratio = c.compress[l];
        let v: Vec<(Tensor, Tensor, Option<Tensor>, Tensor, i64, i64)> = seqs.iter_mut().enumerate().map(|(b, seq)| {
            let n = key[b] as i64;
            let kb = kv.narrow(0, offs[b], n);
            let ring = seq.win[l].shallow_clone();
            let (ckv, ci) = if ratio > 0 {
                let src = c.kv_source_of(l).expect("compressed layer without KV source");
                let clen = match &tstates[b] {
                    Some(ts) => starts[b] / ratio + ts.tail_cnt[&src],
                    None => (starts[b] + n) / ratio,
                };
                (Some(seq.ckv[&src].narrow(0, 0, clen.max(1))), sh[b].topk.as_ref().expect("no index source before reuse layer").shallow_clone())
            } else {
                (None, Tensor::empty([n, 0], (Kind::Int64, self.dev)))
            };
            (ring, kb, ckv, ci, starts[b], sh[b].win_lo)
        }).collect();
        if v.iter().any(|s| !s.0.is_contiguous() || s.0.kind() != Kind::BFloat16) { return false; }
        let refs: Vec<_> = v.iter().enumerate().map(|(b, (a, kb, cc, ix, st, lo))| {
            let anc = (!trees[b].is_chain()).then_some(anc_tabs[b].as_slice());
            (a, kb, cc.as_ref(), ix, *st, *lo, anc)
        }).collect();
        if super::kern::attn_multi_build_tree(&refs, c.window, pos, self.sp.local_heads(c), &mut buf[..rings_at]) != Some(true) {
            return false;
        }
        let mut row = 0usize;
        for (b, s) in v.iter().enumerate() {
            let ptr = s.0.data_ptr() as u64;
            for u in 0..key[b] {
                let wptr = if trees[b].is_chain() || main_masks[b][u] { ptr } else { 0u64 };
                buf[rings_at + 8 * row..rings_at + 8 * row + 8].copy_from_slice(&wptr.to_le_bytes());
                row += 1;
            }
        }
        true
    }

    /// Exact tree middle for one sequence: tree compression, true-position tree indexing, ancestor-masked window attention,
    /// and main-chain-only window ring commit (branch nodes committed later only if accepted).
    #[allow(clippy::too_many_arguments)]
    fn attn_mid_tree(
        &self, layer: &Layer, x: &Tensor, qr: &Tensor, q: &Tensor, kv: &Tensor, seq: &mut Seq,
        pos: &Tensor, start: i64, anc_tab: &[[u8; 16]], anc_t: &Tensor, sh: &mut Shared, ts: &mut TreeState, into: Option<&Tensor>,
    ) -> Tensor {
        let c = &self.c;
        let l = layer.id;
        let n = x.size()[0];
        let w = c.window;
        let ring = seq.win[l].shallow_clone();
        let mut ckv = None;
        let mut ci = Tensor::empty([n, 0], (Kind::Int64, self.dev));
        let ratio = c.compress[l];
        if ratio > 0 {
            let src = c.kv_source_of(l).expect("compressed layer without KV source");
            if c.is_kv_source(l) && !sh.skip_compress {
                prof("attn.compress", || self.compress_tree(layer, x, seq, pos, start, ts));
            }
            let clen_tmp = start / ratio + ts.tail_cnt[&src];
            if c.is_index_source(l) {
                sh.topk = Some(prof("attn.indexer", || self.indexer_tree(layer, x, qr, seq, pos, start, src, ratio, w + n, sh, ts)));
            }
            ci = sh.topk.as_ref().expect("no index source before reuse layer").shallow_clone();
            ckv = Some(seq.ckv[&src].narrow(0, 0, clen_tmp.max(1)));
        }
        let scale = (c.head_dim as f64).powf(-0.5);
        // Fast single-launch path (no arange/kpos/gather/where/cat): sparse_attn_multi_tree reads anc_tab directly.
        let raq = self.attn_raq_on();
        let o = if attn_fused() && n <= 16 {
            let ob = match into {
                Some(b) if b.is_contiguous() && b.kind() == Kind::BFloat16 && b.size() == q.size() => b.shallow_clone(),
                _ => Tensor::empty_like(q),
            };
            let ok = prof("attn.sparse", || super::kern::sparse_attn_multi_tree_raq(q, &[(&ring, kv, ckv.as_ref(), &ci, start, sh.win_lo, Some(anc_tab))], w, pos, &layer.attn.sink, scale, &ob, raq.then(|| layer.attn.rope.freqs())));
            if ok {
                match into {
                    Some(b) if !b.is_set_to(&ob) => { let mut b = b.shallow_clone(); let _ = b.copy_(&ob); b }
                    _ => ob,
                }
            } else {
                let off = Tensor::arange(w, (Kind::Int64, self.dev));
                let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);
                let d = (&kpos - start).clamp(0, 15);
                let anc_slot = anc_t.gather(1, &d, false) + w;
                let widx = anc_slot.where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(sh.win_lo.max(0)), -1);
                let full_idx = Tensor::cat(&[widx, ci], 1);
                let o2 = prof("attn.sparse", || {
                    super::kern::sparse_attn_into_raq(q, [Some(&ring), Some(kv), ckv.as_ref()], None, sh.win_lo, &full_idx, &layer.attn.sink, scale, into, raq.then(|| (pos, layer.attn.rope.freqs())))
                        .unwrap_or_else(|| {
                            let mut full = vec![ring.shallow_clone(), kv.shallow_clone()];
                            if let Some(k) = &ckv { full.push(if k.kind() == Kind::Uint8 { super::kern::fp4_unpack(k, c.head_dim, 16, true) } else { k.shallow_clone() }); }
                            let o = ops::sparse_attn(q, &Tensor::cat(&full, 0), &full_idx, &layer.attn.sink, scale, 256);
                            if raq && o.kind() == Kind::BFloat16 { super::kern::rope_act_quant(&o, pos, layer.attn.rope.freqs(), c.rope_dim, true) } else { o }
                        })
                });
                match into {
                    Some(b) if !b.is_set_to(&o2) => { let mut b = b.shallow_clone(); let _ = b.copy_(&o2); b }
                    _ => o2,
                }
            }
        } else {
            let off = Tensor::arange(w, (Kind::Int64, self.dev));
            let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);
            let d = (&kpos - start).clamp(0, 15);
            let anc_slot = anc_t.gather(1, &d, false) + w;
            let widx = anc_slot.where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(sh.win_lo.max(0)), -1);
            let full_idx = Tensor::cat(&[widx, ci], 1);
            let o2 = prof("attn.sparse", || {
                attn_fused().then(|| super::kern::sparse_attn_into_raq(q, [Some(&ring), Some(kv), ckv.as_ref()], None, sh.win_lo, &full_idx, &layer.attn.sink, scale, into, raq.then(|| (pos, layer.attn.rope.freqs())))).flatten()
                    .unwrap_or_else(|| {
                        let mut full = vec![ring.shallow_clone(), kv.shallow_clone()];
                        if let Some(k) = &ckv { full.push(if k.kind() == Kind::Uint8 { super::kern::fp4_unpack(k, c.head_dim, 16, true) } else { k.shallow_clone() }); }
                        let o = ops::sparse_attn(q, &Tensor::cat(&full, 0), &full_idx, &layer.attn.sink, scale, 256);
                        if raq && o.kind() == Kind::BFloat16 { super::kern::rope_act_quant(&o, pos, layer.attn.rope.freqs(), c.rope_dim, true) } else { o }
                    })
            });
            match into {
                Some(b) if !b.is_set_to(&o2) => { let mut b = b.shallow_clone(); let _ = b.copy_(&o2); b }
                _ => o2,
            }
        };
        // Commit only the main chain rows into seq.win[l] (unique positions, zero sibling race).
        let main_len = ts.tree.main_chain_len() as i64;
        self.attn_commit(layer, seq, &kv.narrow(0, 0, main_len), &pos.narrow(0, 0, main_len), start);
        o
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_mid_tree_q8(
        &self, layer: &Layer, x: &Tensor, qr: &Tensor, q: &Tensor, kv: &Tensor, seq: &mut Seq,
        pos: &Tensor, start: i64, anc_tab: &[[u8; 16]], anc_t: &Tensor, sh: &mut Shared, ts: &mut TreeState, out_q8: (&Tensor, &Tensor),
    ) {
        let c = &self.c;
        let l = layer.id;
        let n = x.size()[0];
        let w = c.window;
        let ring = seq.win[l].shallow_clone();
        let mut ckv = None;
        let mut ci = Tensor::empty([n, 0], (Kind::Int64, self.dev));
        let ratio = c.compress[l];
        if ratio > 0 {
            let src = c.kv_source_of(l).expect("compressed layer without KV source");
            if c.is_kv_source(l) && !sh.skip_compress {
                prof("attn.compress", || self.compress_tree(layer, x, seq, pos, start, ts));
            }
            let clen_tmp = start / ratio + ts.tail_cnt[&src];
            if c.is_index_source(l) {
                sh.topk = Some(prof("attn.indexer", || self.indexer_tree(layer, x, qr, seq, pos, start, src, ratio, w + n, sh, ts)));
            }
            ci = sh.topk.as_ref().expect("no index source before reuse layer").shallow_clone();
            ckv = Some(seq.ckv[&src].narrow(0, 0, clen_tmp.max(1)));
        }
        let scale = (c.head_dim as f64).powf(-0.5);
        let ok = attn_fused() && n <= 16 && prof("attn.sparse", || {
            super::kern::sparse_attn_multi_tree_raq_q8(q, &[(&ring, kv, ckv.as_ref(), &ci, start, sh.win_lo, Some(anc_tab))], w, pos, &layer.attn.sink, scale, out_q8.0, out_q8.1, layer.attn.rope.freqs())
        });
        if !ok {
            let off = Tensor::arange(w, (Kind::Int64, self.dev));
            let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);
            let d = (&kpos - start).clamp(0, 15);
            let anc_slot = anc_t.gather(1, &d, false) + w;
            let widx = anc_slot.where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(sh.win_lo.max(0)), -1);
            let full_idx = Tensor::cat(&[widx, ci], 1);
            let ok2 = attn_fused() && prof("attn.sparse", || {
                super::kern::sparse_attn_into_raq_q8(q, [Some(&ring), Some(kv), ckv.as_ref()], None, sh.win_lo, &full_idx, &layer.attn.sink, scale, out_q8.0, out_q8.1, pos, layer.attn.rope.freqs())
            });
            if !ok2 {
                let mut full = vec![ring.shallow_clone(), kv.shallow_clone()];
                if let Some(k) = &ckv { full.push(if k.kind() == Kind::Uint8 { super::kern::fp4_unpack(k, c.head_dim, 16, true) } else { k.shallow_clone() }); }
                let o = ops::sparse_attn(q, &Tensor::cat(&full, 0), &full_idx, &layer.attn.sink, scale, 256);
                let o = if o.kind() == Kind::BFloat16 { super::kern::rope_act_quant(&o, pos, layer.attn.rope.freqs(), c.rope_dim, true) } else { o };
                let (oq, os) = super::kern::act_quant_fp8(&o.reshape([q.size()[0], -1]));
                let _ = out_q8.0.shallow_clone().copy_(&oq);
                let _ = out_q8.1.shallow_clone().copy_(&os);
            }
        }
        let main_len = ts.tree.main_chain_len() as i64;
        self.attn_commit(layer, seq, &kv.narrow(0, 0, main_len), &pos.narrow(0, 0, main_len), start);
    }

    fn compress_tree(&self, layer: &Layer, x: &Tensor, seq: &mut Seq, pos: &Tensor, start: i64, ts: &mut TreeState) {
        let c = &self.c;
        let l = layer.id;
        let a = &layer.attn;
        let cm = a.comp.as_ref().unwrap();
        let ratio = c.compress[l];
        let n = ts.tree.len();
        let proj = self.comp_proj(layer, x);
        let packed = self.kv_packed();
        if ratio == 1 {
            let latent = rmsn(&proj, &cm.norm, c.norm_eps);
            let k_nodes = if let Some(ix) = &a.idx {
                if let (Some(wk), Some(kn)) = (&ix.wk, &ix.k_norm) {
                    let k = rmsn(&Self::tree_index_projection(&latent, wk), kn, c.norm_eps);
                    let kr = rot_mut(k, &a.rope, pos, c.rope_dim, false);
                    Some(if packed { super::kern::fp4_pack(&kr, 32, false, super::kern::IKV_PACKED_BYTES) } else { fp4q(&kr, 32, false) })
                } else { None }
            } else { None };
            let lr = rot_mut(latent, &a.rope, pos, c.rope_dim, false);
            let lat_nodes = if packed { super::kern::fp4_pack(&lr, 16, true, super::kern::CKV_PACKED_BYTES) } else { fp4q(&lr, 16, true) };
            if let Some(kn) = &k_nodes {
                let _ = seq.ikv.get_mut(&l).unwrap().narrow(0, start, n as i64).copy_(kn);
            }
            let _ = seq.ckv.get_mut(&l).unwrap().narrow(0, start, n as i64).copy_(&lat_nodes);
            let tmap: Vec<Vec<usize>> = (0..n).map(|u| ts.tree.ancestors(u)).collect();
            ts.tail_map.insert(l, tmap);
            ts.tail_cnt.insert(l, n as i64);
            if let Some(kn) = k_nodes {
                ts.kv1.insert(l, (kn, lat_nodes));
            }
            return;
        }
        assert_eq!(ratio, 2, "compress_tree: expected ratio 1 or 2, got {ratio}");
        let hd = c.head_dim;
        let (kv_p, sc_p) = (proj.narrow(1, 0, hd), proj.narrow(1, hd, hd));
        let old_cs = {
            let (ks, ss) = seq.cstate.get(&l).unwrap();
            (ks.copy(), ss.copy())
        };
        let base = start / 2;
        let odd_nodes: Vec<usize> = (0..n).filter(|&u| (start + ts.tree.depths[u] as i64) % 2 == 1).collect();
        let m = odd_nodes.len();
        let (k_groups, lat_groups) = if m > 0 {
            let mut kpairs = Vec::with_capacity(m);
            let mut spairs = Vec::with_capacity(m);
            let mut gpos_v = Vec::with_capacity(m);
            for &u in &odd_nodes {
                let (pkv, psc) = if u == 0 {
                    (old_cs.0.narrow(0, 0, 1), old_cs.1.narrow(0, 0, 1))
                } else {
                    let p = ts.tree.parents[u] as i64;
                    (kv_p.narrow(0, p, 1), sc_p.narrow(0, p, 1))
                };
                kpairs.push(Tensor::cat(&[pkv, kv_p.narrow(0, u as i64, 1)], 0));
                spairs.push(Tensor::cat(&[psc, sc_p.narrow(0, u as i64, 1)], 0));
                gpos_v.push(((start + ts.tree.depths[u] as i64) / 2) * 2);
            }
            let kvg = Tensor::stack(&kpairs, 0);
            let scg = Tensor::stack(&spairs, 0).softmax(1, Kind::Float);
            let lat = (kvg * scg).sum_dim_intlist([1].as_slice(), false, Kind::Float);
            let latent = rmsn(&bf16(lat), &cm.norm, c.norm_eps);
            let gpos = super::kern::upload_i64(&gpos_v, self.dev);
            let kg = if let Some(ix) = &a.idx {
                if let (Some(wk), Some(kn)) = (&ix.wk, &ix.k_norm) {
                    let k = rmsn(&Self::tree_index_projection(&latent, wk), kn, c.norm_eps);
                    let kr = rot_mut(k, &a.rope, &gpos, c.rope_dim, false);
                    let k = if packed { super::kern::fp4_pack(&kr, 32, false, super::kern::IKV_PACKED_BYTES) } else { fp4q(&kr, 32, false) };
                    let _ = seq.ikv.get_mut(&l).unwrap().narrow(0, base, m as i64).copy_(&k);
                    k
                } else if packed { Tensor::empty([0, super::kern::IKV_PACKED_BYTES], (Kind::Uint8, self.dev)) }
                else { Tensor::empty([0, c.index_dim], (Kind::BFloat16, self.dev)) }
            } else if packed { Tensor::empty([0, super::kern::IKV_PACKED_BYTES], (Kind::Uint8, self.dev)) }
            else { Tensor::empty([0, c.index_dim], (Kind::BFloat16, self.dev)) };
            let lr = rot_mut(latent, &a.rope, &gpos, c.rope_dim, false);
            let lg = if packed { super::kern::fp4_pack(&lr, 16, true, super::kern::CKV_PACKED_BYTES) } else { fp4q(&lr, 16, true) };
            let _ = seq.ckv.get_mut(&l).unwrap().narrow(0, base, m as i64).copy_(&lg);
            (kg, lg)
        } else if packed {
            (Tensor::empty([0, super::kern::IKV_PACKED_BYTES], (Kind::Uint8, self.dev)), Tensor::empty([0, super::kern::CKV_PACKED_BYTES], (Kind::Uint8, self.dev)))
        } else {
            (Tensor::empty([0, c.index_dim], (Kind::BFloat16, self.dev)), Tensor::empty([0, hd], (Kind::BFloat16, self.dev)))
        };
        let tmap: Vec<Vec<usize>> = (0..n).map(|u| {
            ts.tree.ancestors(u).into_iter()
                .filter(|&a| (start + ts.tree.depths[a] as i64) % 2 == 1)
                .map(|a| odd_nodes.iter().position(|&x| x == a).unwrap())
                .collect()
        }).collect();
        ts.tail_map.insert(l, tmap);
        ts.tail_cnt.insert(l, m as i64);
        ts.kv2.insert(l, (kv_p, sc_p, odd_nodes, k_groups, lat_groups, old_cs));
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_tree(
        &self, layer: &Layer, x: &Tensor, qr: &Tensor, seq: &Seq, pos: &Tensor, start: i64,
        src: usize, ratio: i64, offset: i64, sh: &mut Shared, ts: &mut TreeState,
    ) -> Tensor {
        let c = &self.c;
        let l = layer.id as i64;
        let n = ts.tree.len() as i64;
        let base = start / ratio;
        let m = ts.tail_cnt[&src];
        let clen_tmp = base + m;
        let max_clen = (start + ts.tree.max_depth() as i64 + 1) / ratio;
        let k_top = c.index_topk.min(max_clen);
        let is_cand = l == c.candidate_source;
        let use_cand = !is_cand && c.candidate_source >= 0 && c.candidate_source < l;
        if k_top == 0 {
            if is_cand { sh.candidates = None; }
            return Tensor::full([n, 0], -1, (Kind::Int64, self.dev));
        }
        let bypass = index_bypass_on() && !parity();
        let cand_all = bypass && max_clen <= c.candidate_topk_blocks * c.candidate_block;
        let t_true = max_clen - base;
        if m > 0 && t_true > 0 && !ts.idx_maps.contains_key(&src) {
            let tmap = &ts.tail_map[&src];
            let mut gi = Vec::with_capacity((n * t_true) as usize);
            let mut si = Vec::with_capacity((n * t_true) as usize);
            let mut vt = Vec::with_capacity((n * t_true) as usize);
            for u in 0..n as usize {
                for g_off in 0..t_true as usize {
                    if g_off < tmap[u].len() {
                        let s = tmap[u][g_off] as i64;
                        gi.push(s); si.push(s); vt.push(1i64);
                    } else {
                        gi.push(0); si.push(m); vt.push(0i64);
                    }
                }
            }
            // Async pinned staged_upload (never pageable to_device, which drains the CUDA stream!).
            let g_t = super::kern::upload_i64(&gi, self.dev).view([n, t_true]);
            let s_t = super::kern::upload_i64(&si, self.dev).view([n, t_true]);
            let v_t = super::kern::upload_i64(&vt, self.dev).view([n, t_true]).ne(0);
            ts.idx_maps.insert(src, (g_t, s_t, v_t));
        }
        let (gather_idx, scatter_idx, valid_true) = match ts.idx_maps.get(&src) {
            Some((g, s, v)) => (Some(g.shallow_clone()), Some(s.shallow_clone()), Some(v.shallow_clone())),
            None => (None, None, None),
        };
        if bypass && max_clen <= c.index_topk {
            if is_cand { sh.candidates = None; }
            let lens = (pos + 1).floor_divide_scalar(ratio);
            let ar = Tensor::arange(k_top, (Kind::Int64, self.dev)).unsqueeze(0);
            let ids_true = ar.expand([n, k_top], false).masked_fill(&ar.ge_tensor(&lens.unsqueeze(-1)), -1);
            return if let Some(gi) = &gather_idx {
                let is_tail = ids_true.ge(base);
                let rel = (ids_true.clamp_min(base) - base).clamp_max(t_true - 1);
                let mapped = gi.gather(1, &rel, false) + base;
                let ids_local = mapped.where_self(&is_tail, &ids_true);
                (&ids_local + offset).masked_fill(&ids_true.lt(0), -1)
            } else {
                (&ids_true + offset).masked_fill(&ids_true.lt(0), -1)
            };
        }
        let k_pool = seq.ikv[&src].narrow(0, 0, clen_tmp.max(1));
        let (nh, id) = (c.index_heads, c.index_dim);
        let fused = attn_fused() && nh == 32 && id == 128;
        let cand_k = index_cand_on();
        let compact_cand = use_cand
            && !cand_all
            && base >= k_top
            && sh.candidates.as_ref().is_some_and(|cd| cd.kind() == Kind::Int)
            && fused
            && cand_k
            && k_pool.kind() == Kind::Uint8
            && ops_fused()
            && topk_fused();
        let allow_pack = !use_cand || cand_all || compact_cand || !cand_k;
        let (q, wts) = self.index_q_mode(layer, x, qr, pos, allow_pack);
        let lens = (pos + 1).floor_divide_scalar(ratio);
        let remap_ids_true = |ids_true: Tensor| -> Tensor {
            if let Some(gi) = &gather_idx {
                let is_tail = ids_true.ge(base);
                let rel = (ids_true.clamp_min(base) - base).clamp_max(t_true - 1);
                let mapped = gi.gather(1, &rel, false) + base;
                let ids_local = mapped.where_self(&is_tail, &ids_true);
                (&ids_local + offset).masked_fill(&ids_true.lt(0), -1)
            } else {
                (&ids_true + offset).masked_fill(&ids_true.lt(0), -1)
            }
        };

        // Fast path (L24/L28/L32/L36 use_cand): native SM121 MXFP4 compact candidate scoring over [0..base)
        // plus exact merge of the uncommitted tree tail rows [base..max_clen) (0-ULP bit-exact).
        if compact_cand && q.kind() == Kind::Uint8 {
            let cd = sh.candidates.as_ref().unwrap();
            let blk = c.candidate_block;
            let nc = cd.size()[1] * blk;
            let k_base = k_pool.narrow(0, 0, base);
            if m == 0 || t_true <= 0 {
                let ids_true = prof("idx.cand_compact", || {
                    super::kern::index_cand_compact_topk(&q, &k_base, &wts, pos, ratio, cd, blk, k_top, 0)
                });
                return remap_ids_true(ids_true);
            }
            let pos_base = Tensor::full([n], base * ratio - 1, (Kind::Int64, self.dev));
            let score_pre = prof("idx.cand_compact", || {
                super::kern::index_score_cand_blocks_mxf4(&q, &k_base, &wts, &pos_base, ratio, cd, blk)
            });
            let k_tail = k_pool.narrow(0, base, m);
            let pos_tail = Tensor::full([n], m * ratio - 1, (Kind::Int64, self.dev));
            let s_tail_raw = super::kern::index_score(&q, &k_tail, &wts, &pos_tail, ratio);
            let s_tail_true = if let (Some(gi), Some(vt)) = (&gather_idx, &valid_true) {
                s_tail_raw.gather(1, gi, false).masked_fill(&vt.logical_not(), f64::NEG_INFINITY)
            } else {
                s_tail_raw.narrow(1, 0, t_true)
            };
            let tail_blks = ((Tensor::arange(t_true, (Kind::Int64, self.dev)) + base).floor_divide_scalar(blk)).to_kind(Kind::Int);
            let in_cand = cd.unsqueeze(2).eq_tensor(&tail_blks.view([1, 1, t_true])).any_dim(1, false);
            let s_tail_masked = s_tail_true.masked_fill(&in_cand.logical_not(), f64::NEG_INFINITY);
            let all_scores = Tensor::cat(&[score_pre, s_tail_masked], 1);
            let whole = Tensor::full([n], nc + t_true - 1, (Kind::Int64, self.dev));
            let sel = super::kern::topk_idx(&all_scores, &whole, 1, k_top, 0);
            let is_t = sel.ge(nc);
            let sel_pre = sel.clamp_max(nc - 1);
            let ids_pre = super::kern::cand_map_idx(&sel_pre, cd, pos, ratio, blk, base, k_top, 0);
            let ids_tail = (&sel - nc) + base;
            let ids_true = ids_tail.where_self(&is_t, &ids_pre).masked_fill(&sel.lt(0), -1);
            let ids_true = ids_true.masked_fill(&ids_true.ge_tensor(&lens.unsqueeze(-1)), -1);
            return remap_ids_true(ids_true);
        }

        let cand_tmp = if use_cand {
            if cand_all && sh.candidates.is_none() {
                None
            } else {
                let cand_true = sh.candidates.as_ref().expect("candidate source not run");
                if let (Some(si), Some(vt)) = (&scatter_idx, &valid_true) {
                    let c_tail = Tensor::zeros([n, m + 1], (Kind::Bool, self.dev))
                        .scatter(1, si, &cand_true.narrow(1, base, t_true).logical_and(vt))
                        .narrow(1, 0, m);
                    Some(if base > 0 { Tensor::cat(&[cand_true.narrow(1, 0, base), c_tail], 1) } else { c_tail })
                } else {
                    Some(cand_true.narrow(1, 0, clen_tmp))
                }
            }
        } else {
            None
        };
        let pos_all = Tensor::full([n], clen_tmp * ratio - 1, (Kind::Int64, self.dev));
        let pre = match (&cand_tmp, fused && cand_k && !is_cand) {
            (Some(cd), true) => prof("idx.score_cand", || super::kern::index_score_cand(&q, &k_pool, &wts, &pos_all, ratio, cd)),
            _ => None,
        };
        let masked = pre.is_some();
        let mut score_tmp = if let Some(s) = pre { s } else if fused {
            prof("idx.score", || super::kern::index_score(&q, &k_pool, &wts, &pos_all, ratio))
        } else {
            let ku = if k_pool.kind() == Kind::Uint8 { super::kern::fp4_unpack(&k_pool, id, 32, false) } else { k_pool.shallow_clone() };
            let s = q.matmul(&ku.tr().unsqueeze(0)).relu();
            (s * wts.unsqueeze(-1)).sum_dim_intlist([1].as_slice(), false, Kind::BFloat16)
        };
        if let (Some(cd), false) = (&cand_tmp, masked) {
            score_tmp = score_tmp.masked_fill(&cd.logical_not(), f64::NEG_INFINITY);
        }
        // Remap temporary tail slots into each node's exact true compressed positions [0 .. max_clen).
        let score_true = if let (Some(gi), Some(vt)) = (&gather_idx, &valid_true) {
            let s_tail = score_tmp.narrow(1, base, m).gather(1, gi, false).masked_fill(&vt.logical_not(), f64::NEG_INFINITY);
            if base > 0 { Tensor::cat(&[score_tmp.narrow(1, 0, base), s_tail], 1) } else { s_tail }
        } else {
            score_tmp.narrow(1, 0, max_clen)
        };
        if is_cand {
            sh.candidates = if cand_all {
                None
            } else {
                Some(prof("idx.cand_sel", || {
                    if fused && cand_k && base >= k_top && q.kind() == Kind::Uint8 && k_pool.kind() == Kind::Uint8 && ops_fused() && topk_fused() {
                        let bs = super::kern::block_max_bf16(&score_true, c.candidate_block);
                        super::kern::select_cand_blocks(&bs, &lens, c.candidate_topk_blocks, c.candidate_block)
                    } else {
                        select_candidate_blocks(&score_true, &lens, c.candidate_topk_blocks, c.candidate_block)
                    }
                }))
            };
        }
        let ids_true = if ops_fused() && topk_fused() {
            prof("idx.topk", || super::kern::topk_idx(&score_true, pos, ratio, k_top, 0))
        } else {
            let (_, ids) = score_true.topk(k_top, -1, true, false);
            let (ids, _) = ids.sort(-1, false);
            ids.masked_fill(&ids.ge_tensor(&lens.unsqueeze(-1)), -1)
        };
        remap_ids_true(ids_true)
    }

    /// One chunk: tokens `ids` at positions [seq.pos, seq.pos + T). Returns the final hidden states [T, dim] BF16 of the
    /// rows in `keep` (all rows when None), and commits the chunk to `seq`.
    pub fn forward(&self, seq: &mut Seq, ids: &[i64], keep: Option<&[i64]>) -> Tensor {
        let _g = crate::rtorch::no_grad_guard();
        let c = &self.c;
        let t = ids.len() as i64;
        let start = seq.pos;
        assert!(start + t <= seq.cap, "sequence capacity {} exceeded", seq.cap);
        let dev = self.dev;
        let ids_t = super::kern::upload_i64(ids, dev);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        let hashes = self.push_hashes(seq, ids);   // engram hash ids [engram layer][T * cols]
        let has_img = ids.iter().any(|&x| crate::mm_canvas::is_salted(x));
        let mut h = self.embed_vis(&ids_t, seq.vis.take(), has_img).unsqueeze(1).repeat([1, c.hc, 1]);    // [T, hc, dim]
        let _vl = vl_set(self.image_rows(seq, start, start + t));
        let mut pre_mix = Tensor::zeros([t, c.hc], (Kind::Float, dev));
        let _ = pre_mix.narrow(1, 0, 1).fill_(1.0);
        let mut shared = Shared::default();
        let mut hid: Vec<Tensor> = Vec::new();
        for layer in &self.layers {
            self.layer_forward(layer, &mut h, &mut pre_mix, seq, &pos, start, &mut shared, &hashes, &mut hid, false);
        }
        seq.pos += t;
        if seq.dec_pos == start { seq.dec_pos = seq.pos; }
        seq.ced_tail = None;
        seq.ced_cnt = None;
        if !hid.is_empty() { *self.last_hidden.borrow_mut() = Some(Tensor::cat(&hid, 1)); }
        let x = Self::hc_pre(&h, &pre_mix);
        let x = match keep { Some(rows) => x.index_select(0, &super::kern::upload_i64(rows, dev)), None => x };
        crate::ablate::clamp_final(rmsn(&x, &self.norm, c.norm_eps))
    }

    /// CED prefill of one prompt chunk (DS41_CED, docs/07; tech report 2.2 and 3.2.2): the encoder layers (the
    /// bottom half) over every token, the decoder's KV source (its compressor and index keys, projected from the
    /// encoder output) over every token, and the encoder output of the last window kept in `seq.ced_tail`. With
    /// `last`, the decoder layers then run over the prompt's tail only: exactly from `seq.dec_pos` when the tail
    /// reaches back to it (the decoder windows are complete), else over the last window with the window attention
    /// truncated to it (Decoder SWA Bounded Replay: approximate, as the model was trained to expect). Returns the final
    /// normed hidden state of the last position [1, dim] (and sets `last_hidden` from the replayed rows) for `last`.
    ///
    /// Prompt pieces longer than DS41_CED_SUB (4096; 0: whole) run as consecutive sub-chunks of that size, exactly as
    /// prefill_ced on each in turn; two consecutive sub-chunks that both take the sequence-parallel two-micro-batch
    /// encoder (no image rows) advance together (prefill_ced_pair: one routed-expert call per layer for both).
    pub fn prefill_ced(&self, seq: &mut Seq, ids: &[i64], last: bool) -> Option<Tensor> {
        self.prefill_ced_step(seq, ids, last, false)
    }
    pub(super) fn prefill_ced_step(&self, seq: &mut Seq, ids: &[i64], last: bool, resume: bool) -> Option<Tensor> {
        if let Some(cache) = &self.expert_cache { cache.begin_prompt(ids.len(), last); }
        // DS41_PDL_PREFILL=1 keeps PDL in prefill (default: plain launches there, shim/ds41_pdl.cuh; the same results)
        extern "C" { fn ds41_pdl_prefill(on: i32) -> i32; }
        struct Restore(i32);
        impl Drop for Restore { fn drop(&mut self) { unsafe { ds41_pdl_prefill(self.0); } } }
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let _pdl = (!*KEEP.get_or_init(|| std::env::var("DS41_PDL_PREFILL").is_ok_and(|v| v == "1"))).then(|| Restore(unsafe { ds41_pdl_prefill(1) }));
        let sub = ced_sub();
        if resume {
            let first = seq.pos as usize % sub;
            assert!(!last && first >= super::stable_prefill::DEFAULT_MIN
                && (first..=first+1).contains(&ids.len()) && first + ids.len() < sub);
        }
        if sub == 0 || ids.len() <= sub { return self.prefill_ced_one(seq, ids, last, false, resume); }
        let vis = seq.vis.take();
        // image rows anywhere in the chunk: from the salted placeholders, which every rank holds (the rows themselves, `vis`,
        // exist on rank 0 only; a branch on them would let the ranks issue different collectives and hang)
        let has_img = ids.iter().any(|&x| crate::mm_canvas::is_salted(x));
        let pieces: Vec<&[i64]> = ids.chunks(sub).collect();
        let enc = self.c.n_layers / 2;
        let pairable = |p: &[i64]| { let t = p.len() as i64; self.sp_eligible(t, enc) && overlap_rows() > 0 && t >= 2 * overlap_rows() && t / 2 > 64 };
        let grp = ced_group();
        let (mut out, mut i, mut off) = (None, 0, 0i64);
        while i < pieces.len() {
            let a = pieces[i];
            if !has_img && grp >= 2 && i + 1 < pieces.len() && pairable(a) {
                let mut k = 1usize;
                while k < grp && i + k < pieces.len() && pairable(pieces[i + k]) { k += 1; }
                if k >= 2 {
                    let chs = &pieces[i..i + k];
                    let end = (off as usize) + chs.iter().map(|p| p.len()).sum::<usize>();
                    out = self.prefill_ced_group(seq, &ids[off as usize..end], chs, last && i + k == pieces.len(), i + k < pieces.len());
                    off = end as i64;
                    i += k;
                    continue;
                }
            }
            // this piece's image rows (offsets within the piece)
            seq.vis = vis.as_ref().and_then(|(o, r)| {
                let k: Vec<i64> = (0..o.len() as i64).filter(|&j| o[j as usize] >= off && o[j as usize] < off + a.len() as i64).collect();
                (!k.is_empty()).then(|| (k.iter().map(|&j| o[j as usize] - off).collect(), r.index_select(0, &super::kern::upload_i64(&k, r.device()))))
            });
            out = self.prefill_ced_one(seq, a, last && i + 1 == pieces.len(), i + 1 < pieces.len(), false);
            off += a.len() as i64;
            i += 1;
        }
        out
    }

    /// The stage plan groups a full service chunk into a single pass.
    /// Each piece has two independent SP parts. Slicing just the first
    /// part would give a resumed piece a different projection shape.
    pub(super) fn tail_stride(&self, width: usize) -> Option<usize> {
        let sub = ced_sub();
        let enc = self.c.n_layers / 2;
        let min = super::stable_prefill::DEFAULT_MIN as i64;
        (width == 32768 && matches!((self.sp.world, sub), (2, 4096) | (3, 8192))
            && ced_group() == width / sub && ced_on() && pf_slice() == 0
            && overlap_rows() > 0 && overlap_rows() <= min / 2
            && self.sp_eligible(min, enc) && super::kern::inv_cnt_on()
            && self.c.window == 128 && self.c.dim == 5120
            && super::pcache::fixed_plans()).then_some(sub)
    }

    /// prefill_ced of one piece. `inner`: a sub-chunk followed by more of the caller's piece (a checkpoint at its end
    /// is captured here, as the caller's chunk-end save would take it).
    fn prefill_ced_one(&self, seq: &mut Seq, ids: &[i64], last: bool, inner: bool, resume: bool) -> Option<Tensor> {
        let _g = crate::rtorch::no_grad_guard();
        let c = &self.c;
        let t = ids.len() as i64;
        let start = seq.pos;
        assert!(start + t <= seq.cap, "sequence capacity {} exceeded", seq.cap);
        let dev = self.dev;
        let enc = (c.n_layers / 2) as usize;
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        // the later engram layers' rows (layer 14) load on background threads while the layers before them compute
        // (tech report 2.4: deterministic addressing lets them be prefetched; the tables are on NVMe here)
        let has_img = ids.iter().any(|&x| crate::mm_canvas::is_salted(x));
        let plan = self.sp_piece_plan(t, has_img, resume);
        let hashes = self.ced_rows(seq, ids, plan.as_deref().filter(|_| !has_img), enc);
        if let (Some(hs), engram::spans::Rows::Full(hashes)) = (&self.hash, &hashes) {
            // chunks under 256 rows (short prompts, DS41_ENGRAM_ASYNC_MIN): every engram layer's rows in the background,
            // the first one's too (a serving prefetch of them is taken over: engram::rows_async), so layer 1's gather
            // overlaps the embedding and layer 0, and layer 14's the layers before it
            let small = t < 256 && t >= engram_async_min();
            if t >= 256 || small {
                for (li, &l) in hs.layer_ids.iter().enumerate().skip(if small { 0 } else { 1 }) {
                    if self.layers.iter().any(|x| x.id == l) {
                        // sequence-parallel: only this rank's positions' rows (a third of the reads)
                        let rows = match &plan { Some(p) if l < enc => Self::sp_local_rows(p, &hashes[li], hs.cols()), _ => hashes[li].clone() };
                        let hd = engram::rows_async(&self.tables, l, rows, hs.head_dim);
                        ENGRAM_PENDING.with(|p| p.borrow_mut().insert(l, hd));
                    }
                }
            }
        }
        let two = overlap_rows() > 0 && t >= 2 * overlap_rows() && t / 2 > 64;
        // the two-micro-batch sequence-parallel encoder without image rows embeds this rank's rows only (sp_embed_parts);
        // with image rows every rank takes embed_vis's all-reduce (rank 0 adds the rows). Decided from the salted
        // placeholders, not seq.vis (rank 0 only): the ranks must issue the same collectives
        let sp_ids = (self.sp_eligible(t, enc) && two && !has_img && Self::sp_embed_rs_on()).then_some(ids);
        let vl = vl_set(self.image_rows(seq, start, start + t));
        let mut h = if sp_ids.is_some() { Tensor::new() } else { self.embed_vis(&super::kern::upload_i64(ids, dev), seq.vis.take(), has_img).unsqueeze(1).repeat([1, c.hc, 1]) };
        let mut pre_mix = Tensor::zeros([t, c.hc], (Kind::Float, dev));
        let _ = pre_mix.narrow(1, 0, 1).fill_(1.0);
        let mut sh = Shared::default();
        let mut hid = Vec::new();
        // The fused clamp carries each micro-batch's row base in the offset count pointer (norm_args_off), so the
        // two-micro-batch overlap stays on; only an UNFUSED active clamp (STATS mode / FUSE < 2) must disable it
        // (per-batch z rows would then be locally indexed in the row kernel).
        let mut z = None;
        if resume {
            // The first SP part is already committed. Run the original
            // second part once, with its cold per-rank row count and origin.
            let parts = plan.as_ref().unwrap();
            let hs0 = sp_ids.and_then(|ids| self.sp_embed_parts(ids, parts));
            z = self.encoder_sp_parts(&mut h, &mut pre_mix, seq, &pos, parts, &[start], &hashes,
                enc, last, &[(0, t)], hs0, 1);
        } else if self.sp_eligible(t, enc) && two {
            z = self.encoder_sp2(&mut h, &mut pre_mix, seq, &pos, start, &hashes, enc, last, sp_ids, has_img);
        } else if self.sp_eligible(t, enc) {
            self.encoder_sp(&mut h, &mut pre_mix, seq, &pos, start, &hashes, enc);
        } else if overlap_rows() > 0 && t >= 2 * overlap_rows() && self.sp.world > 1 && !crate::ablate::unfused_active() {
            self.encoder_two_batch(&mut h, &mut pre_mix, seq, &pos, start, hashes.full(), enc);
        } else {
            for layer in self.layers.iter().filter(|l| l.id < enc) {
                self.layer_forward(layer, &mut h, &mut pre_mix, seq, &pos, start, &mut sh, hashes.full(), &mut hid, false);
            }
        }
        self.ced_finish(seq, &h, &pre_mix, z.as_ref(), 0, start, t, last, inner, vl, sh, None)
    }

    /// prefill_ced_one on a, then on b, bit for bit, both taking the sequence-parallel two-micro-batch encoder: the
    /// encoder layers advance the four halves together (encoder_sp_parts; each half's attention follows the earlier
    /// halves' window and KV commits, as in turn), with one routed-expert call per layer over both chunks (router and
    /// shared expert per chunk) -- the routed experts' weights are read once per two chunks. `inner`: more sub-chunks
    /// follow b.
    fn prefill_ced_group(&self, seq: &mut Seq, all_ids: &[i64], chunks: &[&[i64]], last: bool, inner: bool) -> Option<Tensor> {
        let _g = crate::rtorch::no_grad_guard();
        let c = &self.c;
        let dev = self.dev;
        let enc = (c.n_layers / 2) as usize;
        let total = all_ids.len() as i64;
        let s0 = seq.pos;
        assert!(s0 + total <= seq.cap, "sequence capacity {} exceeded", seq.cap);
        let pos = Tensor::arange_start(s0, s0 + total, (Kind::Int64, dev));
        let mut parts = Vec::with_capacity(chunks.len() * 2);
        let mut starts = Vec::with_capacity(chunks.len() * 2);
        let mut groups = Vec::with_capacity(chunks.len());
        let mut off = 0i64;
        for ch in chunks {
            let t = ch.len() as i64;
            let h0 = t / 2;
            parts.push(self.sp_part(off, h0));
            parts.push(self.sp_part(off + h0, t - h0));
            starts.push(s0 + off);
            starts.push(s0 + off + h0);
            groups.push((off, t));
            off += t;
        }
        let (parts, slices) = self.sp_expand_parts(&parts, false);
        // the later engram layers' rows of this rank's positions across all grouped chunks, in the background
        let hashes = self.ced_rows(seq, all_ids, Some(&parts), enc);
        if let (Some(hs), engram::spans::Rows::Full(hashes)) = (&self.hash, &hashes) {
            let last = (all_ids.len() - chunks.last().unwrap().len()) * hs.cols();
            for (li, &l) in hs.layer_ids.iter().enumerate().skip(1) {
                if self.layers.iter().any(|x| x.id == l) {
                    let rows = if l < enc { Self::sp_local_rows(&parts, &hashes[li], hs.cols()) } else { hashes[li][last..].to_vec() };
                    let hd = engram::rows_async(&self.tables, l, rows, hs.head_dim);
                    ENGRAM_PENDING.with(|p| p.borrow_mut().insert(l, hd));
                }
            }
        }
        let _ = seq.vis.take();
        let hs0 = self.sp_embed_parts(all_ids, &parts);
        let mut h = if hs0.is_some() { Tensor::new() } else {
            let emb = |ids: &[i64]| self.embed_vis(&super::kern::upload_i64(ids, dev), None, false).unsqueeze(1).repeat([1, c.hc, 1]);
            let embs: Vec<Tensor> = chunks.iter().map(|ch| emb(ch)).collect();
            Tensor::cat(&embs, 0)
        };
        let vl = vl_set(None);
        let mut pre_mix = Tensor::zeros([total, c.hc], (Kind::Float, dev));
        let _ = pre_mix.narrow(1, 0, 1).fill_(1.0);
        let z = self.encoder_sp_parts(&mut h, &mut pre_mix, seq, &pos, &parts, &starts, &hashes, enc, last, &groups, hs0, slices);
        // Keep a single immutable snapshot over all pieces. Only the
        // closing replay writes back to the gate, after taking its tail.
        let counts = if z.as_ref().is_some_and(|sp| sp.side.is_some()) { None } else { gate_cnt() };
        let saved = counts.as_ref().filter(|_| super::kern::inv_cnt_on()).map(|c| c.narrow(0, 0, total).copy());
        if let Some(cnt) = counts {
            let &(lo, lt) = groups.last().unwrap();
            let lc = match &saved {
                Some(v) => v.narrow(0, lo, lt),
                None => cnt.narrow(0, lo, lt).copy(),
            };
            let _ = cnt.narrow(0, 0, lt).copy_(&lc);
        }
        let mut out = None;
        let mut vl_opt = Some(vl);
        let ng = groups.len();
        for (gi, &(o, t)) in groups.iter().enumerate() {
            let oc = saved.as_ref().map(|v| v.narrow(0, o, t));
            let is_last_g = gi + 1 == ng;
            let v = vl_opt.take().unwrap_or_else(|| vl_set(None));
            out = self.ced_finish(
                seq,
                &h,
                &pre_mix.narrow(0, o, t),
                z.as_ref(), o,
                s0 + o,
                t,
                last && is_last_g,
                if is_last_g { inner } else { true },
                v,
                Shared::default(),
                oc,
            );
        }
        out
    }

    /// The end of a CED prefill chunk after its encoder layers (h / pre_mix the chunk's encoder output): the decoder's
    /// KV source over the chunk, the encoder tail and the checkpoints inside it, and with `last` the decoder replay.
    /// `sh`: the chunk's shared state after its encoder layers (the KV source's compressor reads it).
    #[allow(clippy::too_many_arguments)]
    /// `z`: hc_pre(h, pre_mix) when the encoder computed it (encoder_sp_parts: then h holds only the rows read below).
    #[allow(clippy::too_many_arguments)]
    fn ced_finish(&self, seq: &mut Seq, h: &Tensor, pre_mix: &Tensor, sp: Option<&CedSp>, off: i64, start: i64, t: i64, last: bool, inner: bool, vl: VlGuard, mut sh: Shared,
                  own_cnt: Option<Tensor>) -> Option<Tensor> {
        let c = &self.c;
        let dev = self.dev;
        let enc = (c.n_layers / 2) as usize;
        let rows = sp.map_or(&[][..], |v| v.rows.as_slice());
        let h = if rows.is_empty() { h.narrow(0, off, t) } else { h.shallow_clone() };
        if sp.is_some_and(|v| v.z.is_none()) {
            seq.hw = seq.hw.max(start + t);
        } else {
            for layer in self.layers.iter().filter(|l| l.id >= enc && c.is_kv_source(l.id)) {
                let z = match sp {
                    Some(out) => out.z.as_ref().unwrap().narrow(0, off, t),
                    None => Self::hc_pre(&h, pre_mix),
                };
                let x = rmsn(&z, &layer.attn_norm, c.norm_eps);
                prof("attn.compress", || self.compress(layer, &x, seq, start, &x, &mut sh));
            }
        }
        let w = c.window;
        // The clamp's count gate (SPARK_ABLATE_CLAMP_MIN > 1, crate::ablate) counts per row the triggered sites of one
        // forward pass, from layer 0's attention input on; a site edits a row once the row's count reaches m. Under CED a
        // position's pass is split: its encoder layers run in its prompt chunk, its decoder layers in the closing replay
        // below, which reads the counters of rows [0, r) without a reset. DS41_INV_CNT (default on; 0: the previous
        // behaviour): those rows get each replayed position's own encoder count (carried with the encoder tail, through
        // chunks and prefix-cache checkpoints), i.e. what one uninterrupted pass over the prompt counts. Before, the
        // replay read rows [0, r) as left by the last GPU pass -- this chunk's FIRST rows (not the replayed positions)
        // and, when the chunk is shorter than the replay window (the prefix-cache cut before the last token, a restored
        // checkpoint), rows of the previous pass on the GPU: another sequence's chunk or decode step, a previous request.
        let gate = gate_cnt().filter(|_| super::kern::inv_cnt_on());
        let prev = seq.ced_tail.take().filter(|v| v.2 == start);
        // Snapshot only the consumed rows. A window straddling a piece
        // reads a suffix of the previous snapshot and a prefix here.
        let side = sp.and_then(|s| s.side.as_ref());
        let extra = if side.is_some() { rows } else { &[] };
        let pm_input = side.map_or(pre_mix, |s| &s.pm);
        let tc = gate.as_ref().map(|cnt| match side {
            Some(s) => s.cnt.as_ref().expect("streamed count rows").shallow_clone(),
            None => own_cnt.unwrap_or_else(|| cnt.narrow(0, 0, t)),
        });
        let pc = tc.as_ref().and_then(|_| {
            let prior = seq.ced_cnt.take();
            prev.as_ref().map(|(th, _, _)| match prior {
                Some((pc, end)) if end == start => pc,
                _ => Tensor::zeros([th.size()[0]], (Kind::Int, dev)),
            })
        });
        let window = |p: i64| {
            let h = ced_window(&h, rows, prev.as_ref().map(|v| &v.0), start, p, w);
            let pm = ced_window(pm_input, extra, prev.as_ref().map(|v| &v.1), start, p, w);
            let cnt = tc.as_ref().map(|v| ced_window(v, extra, pc.as_ref(), start, p, w));
            (h, pm, cnt)
        };
        for &p in &seq.ck_req {
            if p > start && (p < start + t || (inner && p == start + t)) {
                let (h, pm, cnt) = window(p);
                let cap = seq.ck_cap.entry(p).or_default();
                cap.ced = Some((h, pm));
                cap.cnt = cnt;
            }
        }
        // A following piece cannot read this group's tail when every
        // live window starts at or past its end. In-chunk checkpoints
        // above were captured before dropping the now-dead tail.
        if !last && !rows.is_empty() && rows.binary_search(&(start + t - 1)).is_err() {
            seq.ced_tail = None;
            seq.ced_cnt = None;
            seq.pos += t;
            drop(vl);
            return None;
        }
        let (th, tp, cnt) = window(start + t);
        seq.ced_tail = Some((th, tp, start + t));
        seq.ced_cnt = cnt.map(|c| (c, start + t));
        seq.pos += t;
        drop(vl);
        if !last { return None; }
        let end = seq.pos;
        let (th, tp, _) = seq.ced_tail.as_ref().unwrap();
        let have = th.size()[0];
        let (r0, lo) = if seq.dec_pos >= end - have { (seq.dec_pos, 0) } else { (end - have, end - have) };
        let r = end - r0;
        if let (Some(cnt), Some((cc, _))) = (&gate, &seq.ced_cnt) { let _ = cnt.narrow(0, 0, r).copy_(&cc.narrow(0, have - r, r)); }
        // DS41_CNT_TRACE=1 (diagnostic, rank 0): the count-gate rows the replay starts from
        static TR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TR.get_or_init(|| std::env::var("DS41_CNT_TRACE").is_ok_and(|v| v == "1")) && self.sp.rank == 0 {
            if let Some(cnt) = crate::ablate::clamp().and_then(|cl| cl.gate_counts()) {
                let v = Vec::<i32>::try_from(cnt.narrow(0, 0, r).to_device(Device::Cpu)).unwrap_or_default();
                let (nz, h) = v.iter().enumerate().fold((0, 0u64), |(nz, h), (i, &x)| (nz + (x != 0) as usize, h.wrapping_mul(1_000_003).wrapping_add((x as u64) ^ i as u64)));
                eprintln!("[ds41] cnt-trace replay end {end} rows {r} chunk {t}: nonzero {nz}, sum {}, hash {h:016x}, head {:?}", v.iter().map(|&x| x as i64).sum::<i64>(), &v[..v.len().min(12)]);
            }
        }
        let mut hr = th.narrow(0, have - r, r).copy();
        let mut pr = tp.narrow(0, have - r, r).copy();
        let rpos = Tensor::arange_start(r0, end, (Kind::Int64, dev));
        let mut sh = Shared { win_lo: lo, skip_compress: true, ..Default::default() };
        let mut hid = Vec::new();
        let _vl = vl_set(self.image_rows(seq, r0, end));
        for layer in self.layers.iter().filter(|l| l.id >= enc) {
            // This is the only caller whose result is narrowed to the last
            // row. All MTP targets are captured on input to their layer.
            self.layer_forward(layer, &mut hr, &mut pr, seq, &rpos, r0, &mut sh, &[], &mut hid, layer.id + 1 == c.n_layers);
        }
        // DS41_CNT_TRACE: replayed rows whose count reached the gate's m (edited at some site of the pass), and the
        // replayed positions' encoder counts already at m
        if *TR.get_or_init(|| false) && self.sp.rank == 0 {
            if let Some(cl) = crate::ablate::clamp().filter(|cl| cl.gate_counts().is_some()) {
                let m = cl.min_m() as i64;
                let after = cl.gate_counts().unwrap().narrow(0, 0, r).ge(m).sum(Kind::Int64).int64_value(&[]);
                let enc_m = seq.ced_cnt.as_ref().map(|(cc, _)| cc.narrow(0, have - r, r).ge(m).sum(Kind::Int64).int64_value(&[]));
                eprintln!("[ds41] cnt-trace replay end {end}: rows at m={m} after the decoder {after}, encoder-only {enc_m:?}");
            }
        }
        seq.dec_pos = end;
        if !hid.is_empty() { *self.last_hidden.borrow_mut() = Some(Tensor::cat(&hid, 1)); }
        let x = Self::hc_pre(&hr.narrow(0, r - 1, 1), &pr.narrow(0, r - 1, 1));
        Some(crate::ablate::clamp_final(rmsn(&x, &self.norm, c.norm_eps)))
    }

    /// The encoder layers of a prefill chunk as two micro-batches (rows [0, T/2) and [T/2, T)) interleaved per layer, so
    /// each all-reduce runs on the communication stream while the other micro-batch computes (tech report 3.2:
    /// communication-computation overlap): A attention, (A reduce || B attention), (B reduce || A FFN), (A reduce || B
    /// FFN), ... Causal order holds (B's attention follows A's window and KV commits); the result is that of two
    /// chunks of T/2.
    #[allow(clippy::too_many_arguments)]
    fn encoder_two_batch(&self, h: &mut Tensor, pre_mix: &mut Tensor, seq: &mut Seq, pos: &Tensor, start: i64, hashes: &[Vec<i64>], enc: usize) {
        extern "C" {
            fn rs_comm_mode(on: i32) -> i32;
            fn rs_allreduce_bf16t_async(p: *mut std::ffi::c_void, numel: i64) -> i32;
            fn rs_ar_wait(h: i32) -> i32;
        }
        let c = &self.c;
        let t = h.size()[0];
        let ta = t / 2;
        let rows = [(0, ta), (ta, t - ta)];
        let mut hs: Vec<Tensor> = rows.iter().map(|&(a, n)| h.narrow(0, a, n).contiguous()).collect();
        let mut pms: Vec<Tensor> = rows.iter().map(|&(a, n)| pre_mix.narrow(0, a, n).contiguous()).collect();
        let poss: Vec<Tensor> = rows.iter().map(|&(a, n)| pos.narrow(0, a, n)).collect();
        let starts = [start, start + ta];
        let mut shs = [Shared::default(), Shared::default()];
        let launch = |y: &Tensor| -> Option<i32> {
            let hd = unsafe { rs_allreduce_bf16t_async(y.data_ptr(), y.numel() as i64) };
            if hd >= 0 { Some(hd) } else { ar_prefill(y); None }
        };
        let wait = |hd: Option<i32>| { if let Some(x) = hd { assert_eq!(unsafe { rs_ar_wait(x) }, 0, "rs_ar_wait"); } };
        assert_eq!(unsafe { rs_comm_mode(1) }, 0, "rs_comm_mode");
        DEFER_AR.with(|d| d.set(true));
        // the FFN sum of the previous layer for B, still in flight while A's next attention runs
        let mut pending_b: Option<(Tensor, Option<i32>, Tensor, Tensor, Tensor, Tensor)> = None;
        for layer in self.layers.iter().filter(|l| l.id < enc) {
            let l = layer.id;
            // attention of A then B, each sum started as soon as it exists (A's runs under B's attention)
            let mut att: Vec<(Tensor, Option<i32>, Tensor, Tensor, Tensor, Tensor)> = Vec::new();
            // the engram rows of the whole chunk, gathered once
            let erows = match (&layer.engram, &self.hash) {
                (Some(_), Some(hsh)) => { let li = hsh.layer_ids.iter().position(|&x| x == l).unwrap(); Some(self.engram_rows_q(l, &hashes[li], t)) }
                _ => None,
            };
            for b in 0..2 {
                if b == 1 {
                    // B's input: the previous layer's FFN sum (it ran under A's attention)
                    if let Some((y2, hd2, h2, f_pre, f_post, f_comb)) = pending_b.take() {
                        wait(hd2);
                        hs[1] = prof("hc", || Self::hc_post(&bf16(y2), &h2, &f_post, &f_comb));
                        pms[1] = f_pre;
                    }
                }
                let n = rows[b].1;
                if let (Some(e), Some(er)) = (&layer.engram, &erows) {
                    DEFER_AR.with(|d| d.set(false));
                    hs[b] = prof("engram", || engram_skip_images(&hs[b], self.engram_q(e, &hs[b], &er.narrow(rows[b].0, n)), rows[b].0));
                    DEFER_AR.with(|d| d.set(true));
                }
                let residual = hs[b].shallow_clone();
                let (a_pre, a_post, a_comb) = prof("hc", || self.hc_mixes(&hs[b], &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base));
                let x = site_z_off(&layer.attn_norm, &Self::hc_pre(&hs[b], &pms[b]), c.norm_eps, rows[b].0);
                let y = self.attention(layer, &x, seq, &poss[b], starts[b], &mut shs[b]);
                let hd = launch(&y);
                att.push((y, hd, residual, a_pre, a_post, a_comb));
            }
            // the FFN of A and B in one call (the routed experts' weights are read once per chunk)
            let mut x2s = Vec::new();
            let mut ctx = Vec::new();
            for (b, (y, hd, residual, a_pre, a_post, a_comb)) in att.into_iter().enumerate() {
                wait(hd);
                let (h2, h2_pre) = prof("hc", || Self::hc_post_pre(&bf16(y), &residual, &a_post, &a_comb, &a_pre));
                let (f_pre, f_post, f_comb) = prof("hc", || self.hc_mixes(&h2, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base));
                x2s.push(site_z_off(&layer.ffn_norm, &h2_pre, c.norm_eps, [0, ta][b]));
                ctx.push((h2, f_pre, f_post, f_comb));
            }
            let y2 = self.moe(&layer.moe, &Tensor::cat(&x2s, 0));
            let (ya, yb) = (y2.narrow(0, 0, ta), y2.narrow(0, ta, t - ta));
            let hda = launch(&ya);
            let hdb = launch(&yb);
            let mut ctx = ctx.into_iter();
            let (h2, f_pre, f_post, f_comb) = ctx.next().unwrap();
            wait(hda);
            hs[0] = prof("hc", || Self::hc_post(&bf16(ya), &h2, &f_post, &f_comb));
            pms[0] = f_pre;
            let (h2, f_pre, f_post, f_comb) = ctx.next().unwrap();
            pending_b = Some((yb, hdb, h2, f_pre, f_post, f_comb));
        }
        if let Some((y2, hd2, h2, f_pre, f_post, f_comb)) = pending_b.take() {
            wait(hd2);
            hs[1] = prof("hc", || Self::hc_post(&bf16(y2), &h2, &f_post, &f_comb));
            pms[1] = f_pre;
        }
        DEFER_AR.with(|d| d.set(false));
        assert_eq!(unsafe { rs_comm_mode(0) }, 0, "rs_comm_mode");
        *h = Tensor::cat(&hs, 0);
        *pre_mix = Tensor::cat(&pms, 0);
    }

    /// Whether the encoder of a t-row chunk runs sequence-parallel (encoder_sp): DS41_SP, TP, at least DS41_SP_ROWS rows,
    /// the fused row kernels, no capture / dump hook and no unfused clamp (they see whole chunks; the fused clamp's count
    /// gate takes each rank's global row base, sp_z) and no DSpark target among the encoder layers (their hidden rows are
    /// taken per layer).
    fn rdma_arn_on() -> bool {
        extern "C" { fn rs_rdma_arn_on() -> i32; }
        unsafe { rs_rdma_arn_on() != 0 }
    }
    fn sp_eligible(&self, t: i64, enc: usize) -> bool {
        self.sp.world > 1 && Self::rdma_arn_on() && sp_on() && t >= sp_rows() && hc_fused() && ops_fused() && gemv_on() && !crate::tp::graph::capturing()
            && !crate::ablate::unfused_active() && !crate::ablate::capturing() && dump_layers().is_empty()
            && !(self.mtp.is_some() && self.c.dspark_targets.iter().any(|&l| l < enc))
    }

    /// The engram key / value rows of a rank's share (encoder_sp): rows [r0, r0 + nr) of the chunk's engram rows projected
    /// by the whole wkv, rounded to BF16, padded with zero rows to l -- the BF16 all-reduce of the zero-padded column
    /// shares gives each element its one rank's BF16 value plus zeros, i.e. that value with -0 turned into +0 (the + 0).
    fn sp_engram_kv(&self, e: &Engram, er: &ERows, r0: i64, nr: i64, l: i64) -> Tensor {
        let kv = match er {
            ERows::Bf16(r) => e.full.mm(&r.narrow(0, r0, nr)),
            ERows::Q(q, s) => { let (q, s) = (q.narrow(0, r0, nr), s.narrow(0, r0, nr)); e.full.mm_bf16_q(&q, &s).unwrap_or_else(|| e.full.mm(&engram::dequant(&q, &s))) }
        };
        if nr == l { return kv; }
        let out = Tensor::zeros([l, kv.size()[1]], (Kind::BFloat16, self.dev));
        let _ = out.narrow(0, 0, nr).copy_(&kv);
        out
    }

    /// A sublayer input z of a rank's share (encoder_sp): `x` [l, dim] of which the first `nr` rows are real, the pass's
    /// rows [off, off + nr). With the clamp, only the real rows go through site_z_off (its count gate indexes the pass's
    /// rows: a padding row would land on another row's count) and the padding stays zero.
    fn sp_z(&self, ln: &Tensor, x: &Tensor, nr: i64, off: i64) -> Tensor {
        let eps = self.c.norm_eps;
        if crate::ablate::clamp().is_none() { return rmsn(x, ln, eps); }
        let l = x.size()[0];
        let z = site_z_off(ln, &x.narrow(0, 0, nr), eps, off);
        if nr == l { return z; }
        let out = Tensor::zeros([l, x.size()[1]], (z.kind(), z.device()));
        let _ = out.narrow(0, 0, nr).copy_(&z);
        out
    }
    fn sp_z_q8_ex(&self, ln: &Tensor, x: &Tensor, nr: i64, off: i64, want_y: bool) -> Option<(Option<Tensor>, Tensor, Tensor)> {
        if !ops_fused() || x.kind() != Kind::BFloat16 || ln.kind() != Kind::BFloat16 { return None; }
        let eps = self.c.norm_eps;
        let l = x.size()[0];
        if let Some(c) = crate::ablate::clamp() {
            let a = c.norm_args_off(ln, nr, off)?;
            super::kern::rms_norm_cl_q8(&x.narrow(0, 0, nr), ln, eps, Some(&a), l, want_y)
        } else {
            super::kern::rms_norm_cl_q8(&x.narrow(0, 0, nr), ln, eps, None, l, want_y)
        }
    }

    /// After a sequence-parallel encoder with the clamp's count gate: each rank counted its own rows only; gather the
    /// counters of the pass's rows [a, a + n) of every part (a, n, l, lo, nr) back from their owners, so the decoder
    /// replay (no count reset) sees the counts every rank would have had.
    fn sp_gather_counts(&self, parts: &[(i64, i64, i64, i64, i64)]) {
        let Some(cnt) = crate::ablate::clamp().and_then(|c| c.gate_counts()) else { return };
        let w = self.sp.world as i64;
        for &(a, n, l, lo, nr) in parts {
            let mine = ced_send_counts(cnt, a + lo, nr, l);
            let l4 = mine.size()[0];
            let g = sp_ag(&mine, w * l4).view([w, l4]).narrow(1, 0, l).reshape([w * l]).narrow(0, 0, n);
            let _ = cnt.narrow(0, a, n).copy_(&g);
        }
    }

    /// This rank's rows of a t-row chunk under the sequence-parallel encoder (None: the chunk runs TP): per part (the
    /// whole chunk, or its two micro-batches) (part start a, part rows n, rows per rank l, this rank's first row lo
    /// within the part, its real rows nr) -- encoder_sp / encoder_sp2's split.
    fn sp_plan(&self, t: i64) -> Option<Vec<(i64, i64, i64, i64, i64)>> {
        let enc = self.c.n_layers / 2;
        if !self.sp_eligible(t, enc) { return None; }
        let w = self.sp.world as i64;
        let two = overlap_rows() > 0 && t >= 2 * overlap_rows() && t / 2 > 64;
        let rows = if two { vec![(0, t / 2), (t / 2, t - t / 2)] } else { vec![(0, t)] };
        Some(rows.into_iter().map(|(a, n)| { let l = (n + w - 1) / w; let lo = self.sp.rank as i64 * l; (a, n, l, lo, (n - lo).clamp(0, l)) }).collect())
    }
    // A resumed half must use the same plan for engram prefetch and execution.
    fn sp_piece_plan(&self, t: i64, image: bool, resume: bool) -> Option<Vec<SpPart>> {
        if resume {
            assert!(!image && self.sp_eligible(t, self.c.n_layers / 2));
            Some(vec![self.sp_part(0, t)])
        } else {
            self.sp_plan(t).map(|p| self.sp_expand_parts(&p, image).0)
        }
    }

    /// sp_plan of a piece of t rows as prefill_ced runs it (sub-chunks of DS41_CED_SUB, each its own plan at its row
    /// base; a sub-chunk that runs TP: all its rows), None when none of them is sequence-parallel.
    fn sp_plan_pieces(&self, t: i64) -> Option<Vec<(i64, i64, i64, i64, i64)>> {
        let sub = ced_sub() as i64;
        if sub == 0 || t <= sub { return self.sp_plan(t); }
        let mut out = Vec::new();
        let mut any = false;
        for a in (0..t).step_by(sub as usize) {
            let n = sub.min(t - a);
            match self.sp_plan(n) {
                Some(p) => { any = true; out.extend(p.into_iter().map(|(b, m, l, lo, nr)| (a + b, m, l, lo, nr))); }
                None => out.push((a, n, n, 0, n)),
            }
        }
        any.then_some(out)
    }
    /// The engram table rows of this rank's positions (sp_plan) out of a chunk's rows (`cols` per position, in order).
    pub(super) fn sp_local_rows(plan: &[(i64, i64, i64, i64, i64)], rows: &[i64], cols: usize) -> Vec<i64> {
        let mut out = Vec::new();
        for &(a, _, _, lo, nr) in plan { out.extend_from_slice(&rows[(a + lo) as usize * cols..(a + lo + nr) as usize * cols]); }
        out
    }

    /// The encoder layers of a prefill chunk sequence-parallel (DS41_SP): every rank keeps rows [r l, r l + l) of the
    /// stream (l = ceil(T / world), the last rank's tail zero rows) and runs the row-wise work -- engram gate, mHC
    /// mixes / pre / post, the sublayer norms -- on them only; each sublayer input is all-gathered for the attention /
    /// MoE (which split heads / experts as before, over all T rows) and their partial outputs are reduce-scattered back
    /// to the row shares. Bitwise the single-batch path (layer_forward): the reduce-scatter gives each element the BF16
    /// all-reduce's value, the row kernels do not depend on the other rows (mHC keeps the K slices of a T-row call).
    #[allow(clippy::too_many_arguments)]
    fn encoder_sp(&self, h: &mut Tensor, pre_mix: &mut Tensor, seq: &mut Seq, pos: &Tensor, start: i64, hashes: &engram::spans::Rows, enc: usize) {
        let c = &self.c;
        let t = h.size()[0];
        let w = self.sp.world as i64;
        // equal row blocks (the RDMA row collectives move world blocks of one size), not a weight split
        let l = (t + w - 1) / w;
        let lo = self.sp.rank as i64 * l;
        let nr = (t - lo).clamp(0, l);
        let local = |x: &Tensor| -> Tensor {
            if nr == l { return x.narrow(0, lo, l).contiguous(); }
            let mut shape = x.size();
            shape[0] = l;
            let z = Tensor::zeros(shape.as_slice(), (x.kind(), x.device()));
            if nr > 0 { let _ = z.narrow(0, 0, nr).copy_(&x.narrow(0, lo, nr)); }
            z
        };
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| if self.sp.rank == 0 { eprintln!("[ds41] sequence-parallel encoder: {t} rows, {l} per rank"); });
        let mut hl = local(h);
        let mut pm = local(pre_mix);
        // this rank's image rows (engram passes them through)
        let img = vl_rows(0, t, true).map(|m| local(&m));
        let mut sh = Shared::default();
        DEFER_AR.with(|d| d.set(true)); SP_B16.with(|f| f.set(sp_rs_b16()));
        for layer in self.layers.iter().filter(|l| l.id < enc) {
            let li = layer.id;
            if let (Some(e), Some(hs)) = (&layer.engram, &self.hash) {
                let k = hs.layer_ids.iter().position(|&x| x == li).unwrap();
                // this rank's positions only (sp_plan; the prefetches asked for exactly these rows)
                let rows = hashes.select(k, &[(0, t, l, lo, nr)], hs.cols());
                let kv = prof("engram", || self.sp_engram_kv(e, &ERows::Bf16(self.engram_rows(li, &rows, nr)), 0, nr, l));
                let g = prof("engram", || super::kern::engram_gate(&hl, &kv, &e.qk, c.norm_eps));
                hl = match &img { Some(m) => hl.where_self(&m.view([-1, 1, 1]), &g), None => g };
            }
            let residual = hl.shallow_clone();
            let (a_pre, a_post, a_comb) = prof("hc", || super::kern::hc_mix_as(&hl, t, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base, c.norm_eps, c.hc_eps, c.hc_iters)).expect("hc_mix_as");
            let x = prof("hc", || self.sp_z(&layer.attn_norm, &Self::hc_pre(&hl, &pm), nr, lo));
            let y = if self.attn_needs_x(li) {
                let x = sp_ag(&x, t);
                self.attention(layer, &x, seq, pos, start, &mut sh)
            } else {
                // this rank's rows of the joint low-rank projection, gathered (a third of x's bytes)
                let qakv = sp_ag(&prof("attn.qkv", || layer.attn.qakv.mm(&x)), t);
                self.attention_qakv(layer, &qakv, seq, pos, start, &mut sh)
            };
            let y = sp_rs(&y, l);
            let (hn, h_pre) = prof("hc", || Self::hc_post_pre(&y, &residual, &a_post, &a_comb, &a_pre));
            hl = hn;
            let residual = hl.shallow_clone();
            let (f_pre, f_post, f_comb) = prof("hc", || super::kern::hc_mix_as(&hl, t, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base, c.norm_eps, c.hc_eps, c.hc_iters)).expect("hc_mix_as");
            let x = prof("hc", || self.sp_z(&layer.ffn_norm, &h_pre, nr, lo));
            let x = sp_ag(&x, t);
            let y = self.moe(&layer.moe, &x);
            drop(x);
            let y = sp_rs(&y, l);
            hl = prof("hc", || Self::hc_post(&y, &residual, &f_post, &f_comb));
            pm = f_pre;
        }
        DEFER_AR.with(|d| d.set(false)); SP_B16.with(|f| f.set(false));
        self.sp_gather_counts(&[(0, t, l, lo, nr)]);
        *h = sp_ag(&hl, t);
        *pre_mix = sp_ag(&pm, t);
    }

    /// encoder_sp as two micro-batches (rows [0, T/2) and [T/2, T), each split over the ranks) in the order of
    /// encoder_two_batch, its result bit for bit (each half's engram, mHC with the K slices of a T/2-row call, attention;
    /// the FFN of both halves in one MoE call): the collectives run on the communication stream in issue order, each
    /// reduce-scatter under the other half's work --
    ///   A: front, gather, attention, scatter.. | B: (FFN scatter of the last layer) front, gather, attention, scatter..
    ///   | A: post, FFN front, gather | B: post, FFN front, gather | MoE, scatter A.., scatter B.. | A: post.
    #[allow(clippy::too_many_arguments)]
    fn encoder_sp2(&self, h: &mut Tensor, pre_mix: &mut Tensor, seq: &mut Seq, pos: &Tensor, start: i64, hashes: &engram::spans::Rows, enc: usize, last: bool, ids: Option<&[i64]>, has_img: bool) -> Option<CedSp> {
        let t = pre_mix.size()[0];
        let ta = t / 2;
        let parts = [self.sp_part(0, ta), self.sp_part(ta, t - ta)];
        let (parts, slices) = self.sp_expand_parts(&parts, has_img);
        let hs0 = ids.and_then(|ids| self.sp_embed_parts(ids, &parts));
        self.encoder_sp_parts(h, pre_mix, seq, pos, &parts, &[start, start + ta], hashes, enc, last, &[(0, t)], hs0, slices)
    }

    /// The sequence-parallel share of the part of `n` rows at row `a` of a pass: (a, n, rows per rank l, this rank's
    /// first row lo within the part, its real rows nr).
    // Engram prefetch, embedding and the encoder must agree on row ownership.
    fn sp_expand_parts(&self, parts: &[SpPart], image: bool) -> (Vec<SpPart>, usize) {
        if image || parts.len() < 2 || pf_slice() == 0 || !sp_defer() || !sp_sched() || !sp_front_pipe() {
            return (parts.to_vec(), 1);
        }
        let mut out = pf_slice_part0(parts[0], self.sp.world as i64, self.sp.rank as i64, pf_slice());
        let slices = out.len();
        out.extend_from_slice(&parts[1..]);
        (out, slices)
    }

    fn sp_part(&self, a: i64, n: i64) -> (i64, i64, i64, i64, i64) {
        let w = self.sp.world as i64;
        let l = (n + w - 1) / w;
        let lo = self.sp.rank as i64 * l;
        (a, n, l, lo, (n - lo).clamp(0, l))
    }

    /// encoder_sp2 over any sequence of parts (consecutive row ranges of the pass, each its own micro-batch: its
    /// attention at `starts[b]` follows the earlier parts' window and KV commits, as consecutive chunks would): per
    /// layer every part's front and attention in order, then one routed-expert call over all rows -- the router and the
    /// shared expert per MoE group `groups` (row ranges: the calls a group's rows alone would make) -- and the
    /// reduce-scatters back, the last part's under the next layer's fronts.
    #[allow(clippy::too_many_arguments)]
    /// `hs0`: this rank's input rows of every part (sp_embed_parts; then h is not read).
    fn encoder_sp_parts(&self, h: &mut Tensor, pre_mix: &mut Tensor, seq: &mut Seq, pos: &Tensor, parts: &[(i64, i64, i64, i64, i64)], starts: &[i64],
                        hashes: &engram::spans::Rows, enc: usize, last: bool, groups: &[(i64, i64)], hs0: Option<embed_first::Embeddings>, slices: usize) -> Option<CedSp> {
        extern "C" { fn rs_comm_mode(on: i32) -> i32; }
        let c = &self.c;
        let t = pre_mix.size()[0];
        let np = parts.len();
        let wide_fronts = reuse_qakv_fronts(parts);
        let all_wide = toa::all_wide(parts, self.sp.world as i64);
        // The same compressed-index tensor can be reused on later layers.
        // Its offset depends on the window layout. Keep that layout fixed
        // across all encoder layers of the part or disable trimming.
        let tails = toa::mode() != toa::Mode::Full && slices == 1 && c.window == 128
            && c.head_dim == 512 && self.layers.iter().filter(|l| l.id < enc).all(|l| l.attn.toa.is_some());
        let trim = tails.then(|| parts.iter().enumerate().map(|(b,&(_,n,l,_,_))|
            toa::layout(n, l, c.window, self.sp.world as i64, starts[b], &seq.ck_req)).collect::<Vec<_>>());
        let pair = toa::pair_mode() != toa::Mode::Full && slices == 1 && c.head_dim == 512;
        let whole = pair.then(|| parts.iter().enumerate().map(|(b,&(_,n,l,_,_))|
            toa::pair_plan(n, l, self.sp.world as i64, starts[b], &seq.ck_req)).collect::<Vec<_>>());
        let local = |x: &Tensor, b: usize| -> Tensor {
            let (a, _, l, lo, nr) = parts[b];
            if nr == l { return x.narrow(0, a + lo, l).copy(); }   // (own storage: the whole x is released below)
            let mut shape = x.size();
            shape[0] = l;
            let z = Tensor::zeros(shape.as_slice(), (x.kind(), x.device()));
            if nr > 0 { let _ = z.narrow(0, 0, nr).copy_(&x.narrow(0, a + lo, nr)); }
            z
        };
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| if self.sp.rank == 0 { eprintln!("[ds41] sequence-parallel encoder, micro-batches: {t} rows, {:?} per rank", parts.iter().map(|p| p.2).collect::<Vec<_>>()); });
        let (hs0, mut dict) = hs0.map_or((None, None), |v| (Some(v.residuals), v.dict));
        let mut hs: Vec<HcStreams> = match hs0 {
            Some(v) => v,
            None => (0..np).map(|b| HcStreams::from(local(h, b))).collect(),
        };
        let mut pms: Vec<Tensor> = (0..np).map(|b| local(pre_mix, b)).collect();
        *h = Tensor::new();   // (the whole stream is rebuilt at the end: not held through the layers)
        let img: Vec<Option<Tensor>> = (0..np).map(|b| vl_rows(0, t, true).map(|m| local(&m, b))).collect();
        // Attention, position tensors and shared index state retain the unsliced geometry.
        let micro = |b: usize| b.saturating_sub(slices - 1);
        let first_n = parts.get(slices).map_or(t, |p| p.0) - parts[0].0;
        let mix_rows = |b: usize| if b < slices { first_n } else { parts[b].1 };
        let poss: Vec<Tensor> = (0..np).filter(|&b| b == 0 || b >= slices)
            .map(|b| pos.narrow(0, parts[b].0, mix_rows(b))).collect();
        let mut shs: Vec<Shared> = (0..np).map(|_| Shared::default()).collect();
        // part b's first row among this rank's engram rows (sp_local_rows: the parts' real rows in order)
        let er0: Vec<i64> = parts.iter().scan(0, |acc, p| { let r = *acc; *acc += p.4; Some(r) }).collect();
        let nloc: i64 = parts.iter().map(|p| p.4).sum();
        // the gathered FFN inputs: part b's gather writes w l_b rows at its row a_b (in issue order, over the earlier
        // parts' padding rows)
        let x2rows = parts.iter().map(|p| p.0 + self.sp.world as i64 * p.2).max().unwrap();
        assert_eq!(unsafe { rs_comm_mode(1) }, 0, "rs_comm_mode");
        DEFER_AR.with(|d| d.set(true)); SP_B16.with(|f| f.set(sp_rs_b16()));
        // the last part's FFN scatter of the previous layer, still in flight (with its residual and mixes)
        // the FFN scatters of the previous layer still in flight (with their residuals and mixes): the last part's always
        // (it finishes just before that part's front), every part's with DS41_SP_DEFER (default on: part b's finishes at
        // its own front, so the later parts' scatters run under the earlier fronts; the same calls on the same rows)
        let defer = sp_defer();
        // Keep packed residuals local to pairs of fused, single-input
        // boundaries. The outer gather, engram and final FFN stay dense.
        let pack = defer && HcStreams::enabled();
        let interleave = sp_sched();
        let front_pipe = defer && interleave && sp_front_pipe() && np >= 2;
        let mut def_rs: Option<(DeferredRs, Vec<Option<(HcStreams, Tensor, Tensor, Tensor)>>)> = None;
        let mut pending: Vec<Option<(SpPending, HcStreams, Tensor, Tensor, Tensor)>> = (0..np).map(|_| None).collect();
        let start_def = |b: usize, parts: &[(i64, i64, i64, i64, i64)],
                         def_rs: &mut Option<(DeferredRs, Vec<Option<(HcStreams, Tensor, Tensor, Tensor)>>)>,
                         pending: &mut [Option<(SpPending, HcStreams, Tensor, Tensor, Tensor)>]| {
            if let Some((drs, ctx_opt)) = def_rs.as_mut() {
                if let Some((h2, f_pre, f_post, f_comb)) = ctx_opt[b].take() {
                    pending[b] = Some((drs.start(parts[b]), h2, f_pre, f_post, f_comb));
                }
            }
        };
        for layer in self.layers.iter().filter(|l| l.id < enc) {
            let li = layer.id;
            let pack_ffn = pack && li + 1 < enc
                && self.layers.get(li + 1).is_some_and(|l| l.id == li + 1 && l.engram.is_none());
            // the engram rows of this rank's positions of every part (sp_plan; the prefetches asked for exactly these)
            let erows = match (&layer.engram, &self.hash) {
                (Some(_), Some(hsh)) => {
                    let k = hsh.layer_ids.iter().position(|&x| x == li).unwrap();
                    Some(engram_pipe::Input::load(self, li, hashes, k, parts, hsh.cols(), nloc))
                }
                _ => None,
            };
            let early_kv = if slices > 1 {
                layer.engram.as_ref().zip(erows.as_ref()).map(|(e, er)| {
                    prof("engram", || er.project(self, e, er0[0], parts[0].4, parts[0].2))
                })
            } else { None };
            let front_buf = (slices > 1).then(|| {
                let cols = if self.attn_needs_x(li) { c.dim } else { layer.attn.qakv.n() };
                Tensor::empty([parts[slices-1].0 + parts[slices-1].2 * self.sp.world as i64, cols], (Kind::BFloat16, self.dev))
            });
            let woa_exch = sp_woa_exch_on(self.sp.world) && sp_rs_b16() && (self.sp.world == 2 || self.sp.world == 3)
                && layer.attn.wo_b_peers.is_some()
                && gemv_on() && wo_a_grouped() && wo_a_q8_on() && !wo_a_mma() && moe_mx_on() && self.attn_raq_on()
                && parts.iter().all(|p| p.2 > 64 && p.1 > 64);
            let toa_on = pf_toa_on(self.sp.world) && (self.sp.world == 2 || self.sp.world == 3)
                && slices == 1 && layer.attn.toa.is_some()
                && gemv_on() && wo_a_grouped() && wo_a_q8_on() && !wo_a_mma() && moe_mx_on() && self.attn_raq_on() && pf_woa_mx()
                && all_wide;
            // 'slices' describes only the first part. TOA requires one
            // slice but still projects each of the np parts on this rank.
            // Project exactly the old rows. Only the raw weight is reused.
            let reuse = (toa_on && wide_fronts)
                || (!self.attn_needs_x(li) && (slices > 1 || wide_fronts));
            let qakv_raw = if reuse { layer.attn.qakv.prefill_weight() } else { None };
            if qakv_raw.is_some() && wide_fronts {
                static NOTE: std::sync::Once = std::sync::Once::new();
                NOTE.call_once(|| eprintln!("[ds41-c7] rank{} one QAKV expansion for {np} parts, slices={slices} toa={toa_on}", self.sp.rank));
            }
            let qakv = qakv_raw.as_ref().unwrap_or(&layer.attn.qakv);
            let run_front = |b: usize, hs: &mut [HcStreams], pms: &mut [Tensor],
                             pending: &mut [Option<(SpPending, HcStreams, Tensor, Tensor, Tensor)>]|
                             -> (SpPending, HcStreams, Tensor, Tensor, Tensor) {
                let (a, n, l, lo, nr) = parts[b];
                let has_engram = layer.engram.is_some() && erows.is_some();
                let mut h_pre_opt: Option<Tensor> = None;
                let mut mix_opt = None;
                if let Some((p, res, f_pre, f_post, f_comb)) = pending[b].take() {
                    let y = p.finish();
                    if !has_engram {
                        let (hn, hp, mix) = prof("hc", || self.hc_close_open(&[&y], mix_rows(b), &res, &f_post, &f_comb, &f_pre, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base, super::kern::HcEmit::after_ffn(pack && !woa_exch)));
                        hs[b] = hn;
                        h_pre_opt = Some(hp);
                        mix_opt = mix;
                    } else {
                        hs[b] = prof("hc", || Self::hc_post(&y, res.dense(), &f_post, &f_comb)).into();
                    }
                    pms[b] = f_pre;
                }
                if let (Some(e), Some(er)) = (&layer.engram, &erows) {
                    let kv = match &early_kv {
                        Some(kv) if b == 0 => kv.shallow_clone(),
                        _ => prof("engram", || er.project(self, e, er0[b], nr, l)),
                    };
                    let g = prof("engram", || super::kern::engram_gate(hs[b].dense(), &kv, &e.qk, c.norm_eps));
                    hs[b] = match &img[b] { Some(m) => hs[b].dense().where_self(&m.view([-1, 1, 1]), &g), None => g }.into();
                }
                let residual = hs[b].shallow_clone();
                let (a_pre, a_post, a_comb) = mix_opt.unwrap_or_else(|| prof("hc", || super::kern::hc_mix_as(hs[b].dense(), mix_rows(b), &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base, c.norm_eps, c.hc_eps, c.hc_iters)).expect("hc_mix_as"));
                let x = if !self.attn_needs_x(li) && qakv.fp4.is_none() && l > 64 && gemv_on() && moe_mx_on() && !mx_gemv_ok(l, c.dim, qakv.n()) {
                    let hp = prof("hc", || match h_pre_opt { Some(hp) => hp, None => Self::hc_pre(hs[b].dense(), &pms[b]) });
                    if let Some((_, xq, xs)) = prof("hc", || self.sp_z_q8_ex(&layer.attn_norm, &hp, nr, a + lo, false)) {
                        prof("attn.qkv", || qakv.mm_bf16_q(&xq, &xs).expect("qakv mm_bf16_q"))
                    } else {
                        let z = prof("hc", || self.sp_z(&layer.attn_norm, &hp, nr, a + lo));
                        prof("attn.qkv", || qakv.mm(&z))
                    }
                } else {
                    let z = prof("hc", || {
                        let hp = match h_pre_opt { Some(hp) => hp, None => Self::hc_pre(hs[b].dense(), &pms[b]) };
                        self.sp_z(&layer.attn_norm, &hp, nr, a + lo)
                    });
                    if self.attn_needs_x(li) { z } else { prof("attn.qkv", || qakv.mm(&z)) }
                };
                let pg = match &front_buf {
                    Some(buf) if b < slices => SpPending::ag_into(x, &buf.narrow(0, a, buf.size()[0] - a), n),
                    _ => SpPending::ag(x, n),
                };
                (pg, residual, a_pre, a_post, a_comb)
            };
            // every part's FFN input, then one MoE call (the routed experts' weights read once per pass)
            let fp8 = self.ffn_ag_fp8_ok(&layer.moe, parts, groups, t);
            let mut x2s = Vec::new();
            let x2buf = Tensor::empty([if fp8 { 0 } else { x2rows }, c.dim], (Kind::BFloat16, self.dev));
            let mut ctx = Vec::new();
            // the FP8 gather (ffn_ag_fp8_ok): the act_quant operands of the rows and their routing instead of BF16 rows
            let mut q8 = if fp8 { Some(FfnQ8::new(self, &layer.moe, x2rows)) } else { None };
            enum AttnPend {
                Rs(SpPending),
                WoaExch { pq: SpPending, ps: SpPending, y_self: Tensor },
                Ready(Tensor),
            }
            let max_k = layer.attn.wo_b_peers.as_ref().map_or(0, |ps| ps.iter().map(|w| w.k()).max().unwrap_or(0));
            // part b's FFN input from its attention sum: hc, its gather started
            let mut ffn_in = |b: usize, (ap, residual, a_pre, a_post, a_comb): (AttnPend, HcStreams, Tensor, Tensor, Tensor)| {
                let (a, n, _, lo, nr) = parts[b];
                let close = |xs: &[&Tensor]| prof("hc", || self.hc_close_open(xs, mix_rows(b), &residual, &a_post, &a_comb, &a_pre, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base, pack_ffn.into()));
                let (h2, h2_pre, mix) = match ap {
                    AttnPend::Rs(p) => {
                        let y = p.finish();
                        close(&[&y])
                    }
                    AttnPend::Ready(y) => close(&[&y]),
                    AttnPend::WoaExch { pq, ps, y_self } => {
                        let (all_q, all_s) = (pq.finish(), ps.finish());
                        let peers = layer.attn.wo_b_peers.as_ref().unwrap();
                        let nw = self.sp.world;
                        let me = self.sp.rank;
                        let mut ys: Vec<Option<Tensor>> = (0..nw).map(|_| None).collect();
                        ys[me] = Some(y_self);
                        prof("attn.out", || {
                            for r in 0..nw {
                                if r == me { continue; }
                                let kr = peers[r].k();
                                let rq = all_q.select(0, r as i64).narrow(1, 0, kr).contiguous();
                                let rs = all_s.select(0, r as i64).narrow(1, 0, kr / 32).contiguous();
                                ys[r] = Some(peers[r].mm_bf16_q(&rq, &rs).expect("wo_b peer mm_bf16_q"));
                            }
                        });
                        let yrefs: Vec<&Tensor> = ys.iter().map(|t| t.as_ref().unwrap()).collect();
                        close(&yrefs)
                    }
                };
                let (f_pre, f_post, f_comb) = mix.unwrap_or_else(|| prof("hc", || super::kern::hc_mix_as(h2.dense(), mix_rows(b), &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base, c.norm_eps, c.hc_eps, c.hc_iters)).expect("hc_mix_as"));
                match q8.as_mut() {
                    Some(q) => {
                        if let Some((Some(x2), xq, xs)) = prof("hc", || self.sp_z_q8_ex(&layer.ffn_norm, &h2_pre, nr, a + lo, true)) {
                            q.part_q8(self, &layer.moe, parts, groups, b, x2, xq, xs);
                        } else {
                            let x2 = prof("hc", || self.sp_z(&layer.ffn_norm, &h2_pre, nr, a + lo));
                            q.part(self, &layer.moe, parts, groups, b, x2);
                        }
                    }
                    None => {
                        let x2 = prof("hc", || self.sp_z(&layer.ffn_norm, &h2_pre, nr, a + lo));
                        x2s.push(SpPending::ag_into(x2, &x2buf.narrow(0, a, x2rows - a), n));
                    }
                }
                ctx.push((h2, f_pre, f_post, f_comb));
            };
            if li != 0 || !toa_on { dict = None; }
            if toa_on {
                let toa = layer.attn.toa.as_ref().unwrap();
                let raw_q = toa.wq_b.prefill_weight();
                let wq_b = raw_q.as_ref().unwrap_or(&toa.wq_b);
                let wo_a = toa.wo_a.original();
                let wo_b = toa.wo_b.weight();
                let a_mod = &layer.attn;
                let need_comp = c.is_kv_source(li);
                let need_idx = c.is_index_source(li);
                let ratio = c.compress[li];
                let scale = (c.head_dim as f64).powf(-0.5);
                let mut first = dict.take().and_then(|d| {
                    if li != 0 || need_comp || need_idx || ratio != 0 || layer.engram.is_some()
                        || qakv.fp4.is_some() || mx_gemv_ok(parts[0].2, c.dim, qakv.n()) { return None; }
                    prof("hc", || embed_first::First::new(self, layer, parts, d))
                });
                if let Some(f) = &mut first {
                    prof("attn.qkv", || f.prepare_queries(self, layer, qakv, wq_b));
                }
                let run_front_toa = |b: usize, hs: &mut [HcStreams], pms: &mut [Tensor],
                                     pending: &mut [Option<(SpPending, HcStreams, Tensor, Tensor, Tensor)>]|
                                     -> (toa::Pending, Option<toa::Projection>, Tensor, Option<Tensor>, HcStreams, Tensor, Tensor, Tensor) {
                    let (a, n, l, lo, nr) = parts[b];
                    let has_engram = layer.engram.is_some() && erows.is_some();
                    let mut h_pre_opt: Option<Tensor> = None;
                    let mut mix_opt = None;
                    if let Some((p, res, f_pre, f_post, f_comb)) = pending[b].take() {
                        let y = p.finish();
                        if !has_engram {
                            let (hn, hp, mix) = prof("hc", || self.hc_close_open(&[&y], mix_rows(b), &res, &f_post, &f_comb, &f_pre, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base, super::kern::HcEmit::after_ffn(pack)));
                            hs[b] = hn;
                            h_pre_opt = Some(hp);
                            mix_opt = mix;
                        } else {
                            hs[b] = prof("hc", || Self::hc_post(&y, res.dense(), &f_post, &f_comb)).into();
                        }
                        pms[b] = f_pre;
                    }
                    if let (Some(e), Some(er)) = (&layer.engram, &erows) {
                        let kv = prof("engram", || er.project(self, e, er0[b], nr, l));
                        let g = prof("engram", || super::kern::engram_gate(hs[b].dense(), &kv, &e.qk, c.norm_eps));
                        hs[b] = match &img[b] { Some(m) => hs[b].dense().where_self(&m.view([-1, 1, 1]), &g), None => g }.into();
                    }
                    let residual = hs[b].shallow_clone();
                    let replay = || first.as_ref().and_then(|f| f.piece(b, parts[b], qakv));
                    let ready = if embed_first::checking() { None } else { replay() };
                    let (a_pre, a_post, a_comb, qakv_loc, z_opt) = if let Some(v) = ready {
                        (v.pre, v.post, v.comb, v.qakv, None)
                    } else {
                        let (a_pre, a_post, a_comb) = mix_opt.unwrap_or_else(|| prof("hc", || super::kern::hc_mix_as(hs[b].dense(), mix_rows(b), &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base, c.norm_eps, c.hc_eps, c.hc_iters)).expect("hc_mix_as"));
                        let hp = prof("hc", || match h_pre_opt { Some(hp) => hp, None => Self::hc_pre(hs[b].dense(), &pms[b]) });
                        let (qakv_loc, z_opt) = if !need_comp && !need_idx && qakv.fp4.is_none() && !mx_gemv_ok(l, c.dim, qakv.n()) {
                            if let Some((_, xq, xs)) = prof("hc", || self.sp_z_q8_ex(&layer.attn_norm, &hp, nr, a + lo, false)) {
                                if embed_first::checking() { if let Some(f) = &first { f.verify_input(b, &xq, &xs); } }
                                (prof("attn.qkv", || qakv.mm_bf16_q(&xq, &xs).expect("toa qakv mm_bf16_q")), None)
                            } else {
                                let z = prof("hc", || self.sp_z(&layer.attn_norm, &hp, nr, a + lo));
                                (prof("attn.qkv", || qakv.mm(&z)), None)
                            }
                        } else if qakv.fp4.is_none() && !mx_gemv_ok(l, c.dim, qakv.n()) {
                            if let Some((Some(z), xq, xs)) = prof("hc", || self.sp_z_q8_ex(&layer.attn_norm, &hp, nr, a + lo, true)) {
                                (prof("attn.qkv", || qakv.mm_bf16_q(&xq, &xs).expect("toa qakv mm_bf16_q")), Some(z))
                            } else {
                                let z = prof("hc", || self.sp_z(&layer.attn_norm, &hp, nr, a + lo));
                                (prof("attn.qkv", || qakv.mm(&z)), Some(z))
                            }
                        } else {
                            let z = prof("hc", || self.sp_z(&layer.attn_norm, &hp, nr, a + lo));
                            (prof("attn.qkv", || qakv.mm(&z)), Some(z))
                        };
                        if embed_first::checking() {
                            if let Some(v) = replay() { v.verify(b, &a_pre, &a_post, &a_comb, &qakv_loc); }
                        }
                        (a_pre, a_post, a_comb, qakv_loc, z_opt)
                    };
                    let pos_loc = poss[b].narrow(0, lo, nr);
                    let kv_nr = prof("attn.qkv", || {
                        let kv_slice = qakv_loc.narrow(0, 0, nr).narrow(1, c.q_lora, c.head_dim);
                        if decode_norm_q8_on() && ops_fused() {
                            super::kern::rmsn_rope_act_quant_strided(&kv_slice, &a_mod.kv_norm, c.norm_eps, &pos_loc, a_mod.rope.freqs(), c.rope_dim, false)
                                .unwrap_or_else(|| super::kern::act_quant(&rot_mut(rmsn(&kv_slice, &a_mod.kv_norm, c.norm_eps), &a_mod.rope, &pos_loc, c.rope_dim, false)))
                        } else {
                            super::kern::act_quant(&rot_mut(rmsn(&kv_slice, &a_mod.kv_norm, c.norm_eps), &a_mod.rope, &pos_loc, c.rope_dim, false))
                        }
                    });
                    let pg_kv = toa::Pending::begin(kv_nr, parts[b], c.window, self.sp.world as i64, trim.as_ref().and_then(|t| t[b].as_ref()));
                    let pg_comp = if need_comp {
                        let z = z_opt.as_ref().unwrap();
                        let cloc = prof("attn.compress", || self.comp_proj(layer, z));
                        let paired = if ratio == 2 {
                            whole.as_ref().map_or(toa::Pair::Full, |v| v[b])
                        } else { toa::Pair::Full };
                        Some(toa::Projection::begin(cloc, n, l, paired, self.sp.rank as i64))
                    } else { None };
                    let wp_loc = if need_idx {
                        let z_nr = z_opt.as_ref().unwrap().narrow(0, 0, nr);
                        let ix = a_mod.idx.as_ref().unwrap();
                        let wp = prof("attn.indexer", || {
                            if let Some(y) = super::kern::bf16_gemm_f32(&z_nr, &ix.weights_proj) { bf16(y) }
                            else { z_nr.matmul(&ix.weights_proj.tr()) }
                        });
                        Some(wp * ((c.index_dim as f64).powf(-0.5) * (c.index_heads as f64).powf(-0.5)))
                    } else { None };
                    drop(z_opt);
                    (pg_kv, pg_comp, qakv_loc, wp_loc, residual, a_pre, a_post, a_comb)
                };
                let mut fronts: Vec<Option<_>> = (0..np).map(|_| None).collect();
                for b in 0..if front_pipe { 1 } else { np } {
                    fronts[b] = Some(run_front_toa(b, &mut hs, &mut pms, &mut pending));
                }
                if front_pipe { start_def(1, parts, &mut def_rs, &mut pending); }
                for b in 0..np {
                    let (_, n, l, lo, nr) = parts[b];
                    let pos_loc = poss[b].narrow(0, lo, nr);
                    let (pg_kv, pg_comp, qakv_loc, wp_loc, residual, a_pre, a_post, a_comb) = fronts[b].take().unwrap();
                    // Overlap 64-head wq_b (+ indexer q_idx) on local nr tokens while pg_kv / pg_comp fly over RDMA!
                    let (qr_loc, q_loc, raw, q_map) = prof("attn.qkv", || {
                        let mapped = first.as_ref().and_then(|f| f.query(b));
                        if let Some((q, map)) = &mapped {
                            if !embed_first::checking() { return (None, q.shallow_clone(), true, Some(map.shallow_clone())); }
                        }
                        let q_slice = qakv_loc.narrow(0, 0, nr).narrow(1, 0, c.q_lora);
                        let index = need_idx.then(|| &a_mod.idx.as_ref().unwrap().wq_b);
                        let qr = toa::Query::new(&q_slice, &a_mod.q_norm, c.norm_eps, wq_b, index);
                        let qp = qr.mm(wq_b);
                        let q = qp.view([nr, c.n_heads, c.head_dim]);
                        let raw = toa::rope_mode() != toa::Mode::Full && ops_fused() && nr > 16
                            && c.n_heads == 64 && c.head_dim == 512 && c.rope_dim == 64
                            && q.kind() == Kind::BFloat16 && q.is_contiguous();
                        let q = if raw { q } else { rot_mut(q, &a_mod.rope, &pos_loc, c.rope_dim, false) };
                        if let Some((table, map)) = mapped {
                            assert!(raw && !need_idx);
                            embed_first::check_q(b, &q, &table, &map);
                            (None, table, true, Some(map))
                        } else { (Some(qr), q, raw, None) }
                    });
                    drop(qakv_loc);
                    let q_idx_opt = if need_idx {
                        let ix = a_mod.idx.as_ref().unwrap();
                        Some(prof("attn.indexer", || self.pack_index_q(rot_mut(qr_loc.as_ref().unwrap().mm(&ix.wq_b).view([nr, c.index_heads, c.index_dim]), &a_mod.rope, &pos_loc, c.rope_dim, false))))
                    } else { None };
                    drop(qr_loc);
                    let window = pg_kv.finish(parts[b], starts[b], c.window);
                    let prefix = c.window + window.keys.size()[0];
                    if need_comp {
                        prof("attn.compress", || pg_comp.unwrap().finish(self, layer, seq, starts[b], n));
                    }
                    let (ckv, ci) = if ratio > 0 {
                        let src = c.kv_source_of(li).expect("compressed layer without KV source");
                        let clen = (starts[b] + n) / ratio;
                        if need_idx {
                            let k_top = c.index_topk.min(clen);
                            let bypass = index_bypass_on() && !parity();
                            let ci_loc = prof("attn.indexer", || {
                                if bypass && clen <= c.index_topk {
                                    if k_top == 0 { return Tensor::full([nr, 0], -1, (Kind::Int64, self.dev)); }
                                    let lens = (&pos_loc + 1).floor_divide_scalar(ratio);
                                    let ar = Tensor::arange(k_top, (Kind::Int64, self.dev)).unsqueeze(0);
                                    (&ar + (prefix)).expand([nr, k_top], false).masked_fill(&ar.ge_tensor(&lens.unsqueeze(-1)), -1)
                                } else {
                                    let k = seq.ikv[&src].narrow(0, 0, clen.max(1));
                                    let (mine, _) = self.index_blocks(q_idx_opt.as_ref().unwrap(), wp_loc.as_ref().unwrap(), &k, &pos_loc, ratio, clen, k_top, prefix, false, None);
                                    mine.to_kind(Kind::Int64)
                                }
                            });
                            shs[b].topk = Some(ci_loc);
                        }
                        (Some(seq.ckv[&src].narrow(0, 0, clen.max(1))), shs[b].topk.as_ref().expect("no index source").shallow_clone())
                    } else {
                        (None, Tensor::empty([nr, 0], (Kind::Int64, self.dev)))
                    };
                    drop((q_idx_opt, wp_loc));
                    let w_all = c.n_heads * c.head_dim;
                    let oq = Tensor::empty([nr, w_all], (Kind::Uint8, self.dev));
                    let os = Tensor::empty([nr, w_all / 32], (Kind::Uint8, self.dev));
                    let ok = prof("attn.sparse", || {
                        super::kern::sparse_attn_sp_raq_q8(&q_loc, [Some(&seq.win[li]), Some(&window.keys), ckv.as_ref()], Some((c.window, window.start, &pos_loc)), shs[b].win_lo, &ci, &toa.sink, scale, &oq, &os, &pos_loc, a_mod.rope.freqs(), raw, q_map.as_ref())
                    });
                    assert!(ok, "TOA sparse_attn_into_raq_q8 failed (H={}, nr={nr})", c.n_heads);
                    if window.reference.is_some() || (raw && toa::rope_mode() == toa::Mode::Check) || (q_map.is_some() && embed_first::checking()) {
                        let (full, base, ci_ref) = if let Some(full) = &window.reference {
                            let ci_ref = (&ci + (n - window.keys.size()[0])).masked_fill(&ci.lt(0), -1);
                            (full, starts[b], ci_ref)
                        } else { (&window.keys, window.start, ci.shallow_clone()) };
                        let q = if raw {
                            let dense = q_map.as_ref().map(|v| q_loc.index_select(0, v));
                            super::kern::rope(dense.as_ref().unwrap_or(&q_loc), &pos_loc, a_mod.rope.freqs(), 64, false)
                        } else { q_loc.shallow_clone() };
                        let (q_ref, s_ref) = (oq.empty_like(), os.empty_like());
                        assert!(super::kern::sparse_attn_sp_raq_q8(&q, [Some(&seq.win[li]), Some(full), ckv.as_ref()],
                            Some((c.window, base, &pos_loc)), shs[b].win_lo, &ci_ref, &toa.sink, scale,
                            &q_ref, &s_ref, &pos_loc, a_mod.rope.freqs(), false, None));
                        assert!(q_ref.equal(&oq) && s_ref.equal(&os), "TOA attention differs at layer {li} part {b}");
                    }
                    window.commit(self, layer, seq, &poss[b], starts[b]);
                    drop((q_loc, window, ckv, ci));
                    let joined = prof("attn.out", || {
                        toa::project_pair(&oq, &os, &wo_a, &toa.wo_a.s, &wo_b, l, c.o_groups, c.o_lora)
                    });
                    let y_loc = if let Some(y) = joined {
                        drop((oq, os));
                        y
                    } else {
                        let (woa_q, woa_s) = prof("attn.out", || {
                            super::kern::fp8_gemm_mx_grouped_q8_pad(&oq, &os, &wo_a, &toa.wo_a.s, c.o_lora, c.o_groups, l, c.o_groups * c.o_lora).expect("toa wo_a grouped_q8")
                        });
                        drop((oq, os));
                        prof("attn.out", || wo_b.mm_bf16_q(&woa_q, &woa_s).expect("toa wo_b mm_bf16_q"))
                    };
                    if front_pipe && b + 1 < np {
                        fronts[b + 1] = Some(run_front_toa(b + 1, &mut hs, &mut pms, &mut pending));
                    }
                    if front_pipe && b + 2 < np { start_def(b + 2, parts, &mut def_rs, &mut pending); }
                    ffn_in(b, (AttnPend::Ready(y_loc), residual, a_pre, a_post, a_comb));
                }
            } else {
            // One attention per original microbatch. Only its output collectives
            // and local projections use the expanded row ownership.
            let mut fronts: Vec<Option<_>> = (0..np).map(|_| None).collect();
            for b in 0..if front_pipe { slices } else { np } {
                fronts[b] = Some(run_front(b, &mut hs, &mut pms, &mut pending));
                if b + 2 < slices { start_def(b + 2, parts, &mut def_rs, &mut pending); }
            }
            if front_pipe { start_def(slices, parts, &mut def_rs, &mut pending); }
            let mut prev = Vec::new();
            for b in (0..np).filter(|&b| b == 0 || b >= slices) {
                let end = if b == 0 { slices } else { b + 1 };
                let mb = micro(b);
                let mut state = Vec::with_capacity(end - b);
                let mut gathered = Tensor::new();
                for f in &mut fronts[b..end] {
                    let (pg, res, pre, post, comb) = f.take().unwrap();
                    gathered = pg.finish();
                    state.push((res, pre, post, comb));
                }
                let x = if end - b > 1 { front_buf.as_ref().unwrap().narrow(0, 0, first_n) } else { gathered };
                let mut next_front = || {
                    if front_pipe && end < np {
                        fronts[end] = Some(run_front(end, &mut hs, &mut pms, &mut pending));
                    }
                };
                let mut att = Vec::with_capacity(end - b);
                if woa_exch {
                    let pad = parts[b..end].iter().map(|p| p.2).sum::<i64>() * self.sp.world as i64;
                    let (oq, os) = self.attention_woa_q8(layer, &x, self.attn_needs_x(li), seq, &poss[mb], starts[mb], &mut shs[mb], pad, max_k);
                    drop(x);
                    for &(a, _, l, lo, _) in &parts[b..end] {
                        let block = |v: &Tensor| v.narrow(0, a - parts[b].0, self.sp.world as i64 * l);
                        let pq = SpPending::a2a(block(&oq), l);
                        let ps = SpPending::a2a(block(&os), l);
                        let k = layer.attn.wo_b.k();
                        let q = block(&oq).narrow(0, lo, l).narrow(1, 0, k).contiguous();
                        let s = block(&os).narrow(0, lo, l).narrow(1, 0, k / 32).contiguous();
                        let y_self = prof("attn.out", || layer.attn.wo_b.mm_bf16_q(&q, &s).expect("wo_b self mm_bf16_q"));
                        att.push(AttnPend::WoaExch { pq, ps, y_self });
                    }
                    next_front();
                } else {
                    let y = if self.pf_woa_ok(layer, x.size()[0]) { self.attention_out_mx(layer, &x, self.attn_needs_x(li), seq, &poss[mb], starts[mb], &mut shs[mb]) }
                            else if self.attn_needs_x(li) { let o = self.sp_attention_mid(layer, &x, true, seq, &poss[mb], starts[mb], &mut shs[mb], None);
                        self.attn_out_ex(layer, &o, &poss[mb], self.attn_raq_on()) }
                            else { self.attention_qakv(layer, &x, seq, &poss[mb], starts[mb], &mut shs[mb]) };
                    drop(x);
                    if pf_pipe_opt() { next_front(); }
                    for &(a, n, l, _, _) in &parts[b..end] {
                        att.push(AttnPend::Rs(SpPending::rs(y.narrow(0, a - parts[b].0, n), l)));
                    }
                    if !pf_pipe_opt() { next_front(); }
                }
                if front_pipe && end + 1 < np { start_def(end + 1, parts, &mut def_rs, &mut pending); }
                if interleave {
                    for (j, v) in prev.drain(..) { ffn_in(j, v); }
                }
                for ((j, ap), (res, pre, post, comb)) in (b..end).zip(att).zip(state) {
                    prev.push((j, (ap, res, pre, post, comb)));
                }
            }
            for (j, v) in prev { ffn_in(j, v); }
            }
            drop(ffn_in);
            // All front launches consume the weight on the same stream.
            // Return this per-layer allocation before the MoE workspace.
            drop(qakv_raw);
            // Release layer l-1's MoeRows & add_rs before allocating layer l's MoE workspace.
            def_rs = None;
            // On non-last prefill chunks, layer enc-1 is followed by layer 0 of the next chunk (not decoder layer enc).
            let next_layer = if layer.id + 1 == enc && !last { 0 } else { layer.id + 1 };
            let mut drs: DeferredRs = if let Some(q) = q8 { q.moe_rs_deferred(self, &layer.moe, parts, t, next_layer) } else {
                // a MoE group's gathers finished just before its router (the next group's still in flight under it)
                let mut x2s: Vec<Option<SpPending>> = x2s.into_iter().map(Some).collect();
                let mut ready = |g: usize| {
                    let (g0, gn) = groups[g];
                    for (b, p) in parts.iter().enumerate() { if p.0 >= g0 && p.0 < g0 + gn { if let Some(x) = x2s[b].take() { let _ = x.finish(); } } }
                };
                let x2 = x2buf.narrow(0, 0, t);
                let y2 = self.moe_groups(&layer.moe, &x2, groups, &mut ready, next_layer);
                assert!(x2s.iter().all(|x| x.is_none()), "encoder_sp_parts: a gather outside the MoE groups");
                DeferredRs::Plain { y: y2 }
            };
            if front_pipe {
                let mut ctx_opt: Vec<Option<(HcStreams, Tensor, Tensor, Tensor)>> = ctx.into_iter().map(Some).collect();
                let (h2, f_pre, f_post, f_comb) = ctx_opt[0].take().unwrap();
                pending[0] = Some((drs.start(parts[0]), h2, f_pre, f_post, f_comb));
                def_rs = Some((drs, ctx_opt));
                if slices > 1 { start_def(1, parts, &mut def_rs, &mut pending); }
            } else {
                for (b, (h2, f_pre, f_post, f_comb)) in ctx.into_iter().enumerate() {
                    let p = drs.start(parts[b]);
                    if defer || b + 1 == np { pending[b] = Some((p, h2, f_pre, f_post, f_comb)); continue; }
                    let y = p.finish();
                    hs[b] = prof("hc", || Self::hc_post(&y, h2.dense(), &f_post, &f_comb)).into();
                    pms[b] = f_pre;
                }
            }
        }
        let sparse_pipe = pf_pipe_opt() && sp_end_sparse();
        let streamed = ced_stream::plan(self, seq, parts, groups);
        let full_side = streamed.is_none() || ced_gather::mode() == 4;
        if !sparse_pipe {
            for b in 0..np { start_def(b, parts, &mut def_rs, &mut pending); }
        }
        let mut pg_async = Vec::new();
        let mut zg_async = Vec::new();
        for b in 0..np {
            if sparse_pipe {
                start_def(b, parts, &mut def_rs, &mut pending);
                if b + 1 < np { start_def(b + 1, parts, &mut def_rs, &mut pending); }
                let n = parts[b].1;
                let z = if let Some((p, res, pre, post, comb)) = pending[b].take() {
                    if full_side { pg_async.push(SpPending::ag(pre.shallow_clone(), n)); }
                    let y = p.finish();
                    let (hn, z) = prof("hc", || Self::hc_post_pre(&y, res.dense(), &post, &comb, &pre));
                    hs[b] = hn.into();
                    if streamed.is_some() { pms[b] = pre; }
                    z
                } else {
                    if full_side { pg_async.push(SpPending::ag(pms[b].shallow_clone(), n)); }
                    Self::hc_pre(hs[b].dense(), &pms[b])
                };
                zg_async.push(SpPending::ag(z, n));
                continue;
            }
            if let Some((p, res, f_pre, f_post, f_comb)) = pending[b].take() {
                let y = p.finish();
                hs[b] = prof("hc", || Self::hc_post(&y, res.dense(), &f_post, &f_comb)).into();
                pms[b] = f_pre;
            }
        }
        DEFER_AR.with(|d| d.set(false)); SP_B16.with(|f| f.set(false));
        drop(def_rs);
        if full_side { self.sp_gather_counts(parts); }
        let pg: Vec<Tensor> = if sparse_pipe || !full_side { Vec::new() } else { (0..np).map(|b| sp_ag(&pms[b], parts[b].1)).collect() };
        if !sp_end_sparse() {
            let hg: Vec<Tensor> = (0..np).map(|b| sp_ag(hs[b].dense(), parts[b].1)).collect();
            assert_eq!(unsafe { rs_comm_mode(0) }, 0, "rs_comm_mode");
            *h = Tensor::cat(&hg, 0);
            *pre_mix = Tensor::cat(&pg, 0);
            return None;
        }
        // Only tail and checkpoint rows of h survive. The canary poisons unused gather slots.
        // KV inputs travel as hc_pre(h) or, for eligible parts, as owner-projected packed keys.
        let wd = self.sp.world as i64;
        let sources: Vec<_> = self.layers.iter().filter(|l| l.id >= enc && c.is_kv_source(l.id)).collect();
        // All ranks must take the same branch. Keep small row counts on the original GEMV/GEMM path.
        let send_keys = !sparse_pipe && ced_send() == 2 && self.kv_packed() && sources.len() == 1
            && c.compress[sources[0].id] == 1 && sources[0].attn.comp.is_some()
            && sources[0].attn.idx.as_ref().is_some_and(|i| i.wk.is_some() && i.k_norm.is_some())
            && parts.iter().all(|&(_, n, l, _, _)| n - (wd - 1) * l > 64);
        let mut key_jobs = Vec::new();
        let mut zg = Vec::new();
        let mut direct = None;
        if !sparse_pipe {
            let rows = parts.iter().map(|&(a, _, l, _, _)| a + wd * l).max().unwrap();
            let mut jobs = Vec::new();
            if !send_keys && ced_send() != 0 {
                direct = Some(Tensor::empty([rows, c.dim], (Kind::BFloat16, self.dev)));
            }
            for (b, &(a, n, l, lo, nr)) in parts.iter().enumerate() {
                let z = prof("hc", || Self::hc_pre(hs[b].dense(), &pms[b]));
                if send_keys {
                    let layer = sources[0];
                    let cm = layer.attn.comp.as_ref().unwrap();
                    let x = rmsn(&z.narrow(0, 0, nr), &layer.attn_norm, c.norm_eps);
                    let lat = rmsn(&self.comp_proj(layer, &x), &cm.norm, c.norm_eps);
                    let (ck, ik) = self.compress_keys(layer, lat, &pos.narrow(0, a + lo, nr));
                    let gather = |v: Tensor| {
                        if nr == l { return SpPending::ag(v, n); }
                        let pad = Tensor::zeros([l, v.size()[1]], (v.kind(), self.dev));
                        pad.narrow(0, 0, nr).copy_(&v);
                        SpPending::ag(pad, n)
                    };
                    key_jobs.push((a, n, gather(ck), gather(ik.unwrap())));
                } else if let Some(buf) = &direct {
                    // The next gather overwrites only previous padding, on the same stream.
                    jobs.push(SpPending::ag_into(z, &buf.narrow(0, a, rows - a), n));
                } else {
                    zg.push(sp_ag(&z, n));
                }
            }
            for job in jobs { let _ = job.finish(); }
        }
        let transfer = ced_gather::prepare(self, seq, &hs, parts, groups);
        let legacy = if (transfer.is_none() && streamed.is_none()) || matches!(ced_gather::mode(), 2 | 4) {
            let w = c.window;
            let mut need = vec![false; t as usize];
            for &(g0, gn) in groups {
                let b0 = parts.iter().position(|p| p.0 == g0).expect("a MoE group not at a part");
                let s0 = starts[micro(b0)];
                for r in (g0 + gn - gn.min(w))..(g0 + gn) { need[r as usize] = true; }
                for &p in &seq.ck_req {
                    if p > s0 && p <= s0 + gn { let e = p - s0; for r in (g0 + (e - w).max(0))..(g0 + e) { need[r as usize] = true; } }
                }
            }
            let owned = |b: usize, r: i64| { let (a, n, l, _, _) = parts[b]; let lo = r * l; (a + lo, (n - lo).clamp(0, l)) };
            let cnt = |b: usize, r: i64| { let (r0, nr) = owned(b, r); (r0..r0 + nr).filter(|&x| need[x as usize]).count() as i64 };
            let k = (0..np).flat_map(|b| (0..wd).map(move |r| (b, r))).map(|(b, r)| cnt(b, r)).max().unwrap_or(0).max(1);
            let me = self.sp.rank as i64;
            // this rank's slots [b k, b k + its count): its needed rows of part b, in order
            let (hc, dim) = (c.hc, c.dim);
            let shape = [np as i64 * k, hc, dim];
            let buf = if std::env::var("DS41_SP_GATHER_CANARY").is_ok_and(|v| v == "1") {
                Tensor::full(shape, f64::NAN, (Kind::BFloat16, self.dev))
            } else { Tensor::zeros(shape, (Kind::BFloat16, self.dev)) };
            let mut row_ids = Vec::new();
            let mut offsets = vec![0i64];
            for b in 0..np {
                let (r0, nr) = owned(b, me);
                row_ids.extend((r0..r0 + nr).filter(|&x| need[x as usize]).map(|x| x - r0));
                offsets.push(row_ids.len() as i64);
            }
            let mut rows = Vec::new();
            for b in 0..np {
                for r in 0..wd {
                    let (r0, nr) = owned(b, r);
                    for (i, x) in (r0..r0 + nr).filter(|&x| need[x as usize]).enumerate() {
                        rows.push(seq.pos + x);
                        row_ids.push(r * np as i64 * k + b as i64 * k + i as i64);
                    }
                }
            }
            let indices = super::kern::upload_i64(&row_ids, self.dev);
            for b in 0..np {
                let n = offsets[b+1] - offsets[b];
                if n > 0 {
                    buf.narrow(0, b as i64 * k, n).copy_(&hs[b].dense().index_select(0, &indices.narrow(0, offsets[b], n)));
                }
            }
            Some((buf, wd * np as i64 * k, indices, offsets[np], rows))
        } else { None };
        for (a, n, ck, ik) in key_jobs {
            let id = sources[0].id;
            seq.ckv.get_mut(&id).unwrap().narrow(0, seq.pos + a, n).copy_(&ck.finish());
            seq.ikv.get_mut(&id).unwrap().narrow(0, seq.pos + a, n).copy_(&ik.finish());
        }
        let pg = if sparse_pipe { pg_async.into_iter().map(SpPending::finish).collect() } else { pg };
        let zg = if sparse_pipe { zg_async.into_iter().map(SpPending::finish).collect() } else { zg };
        let dense = legacy.map(|(buf, len, indices, from, rows)| {
            let gat = sp_ag(&buf, len);
            (gat.index_select(0, &indices.narrow(0, from, rows.len() as i64)), rows)
        });
        let (compact, side) = match streamed {
            Some(p) => {
                let (v, extra) = ced_stream::gather(self, p, parts, &hs, &pms);
                (Some(v), Some(extra))
            }
            None => (transfer.map(ced_gather::Work::finish), None),
        };
        assert_eq!(unsafe { rs_comm_mode(0) }, 0, "rs_comm_mode");
        let (hidden, rows) = if let Some(result) = compact {
            if let Some(old) = dense { ced_gather::check(old, &result); }
            result
        } else { dense.expect("CED gather missing") };
        *h = hidden;
        if full_side {
            *pre_mix = Tensor::cat(&pg, 0);
            if let Some(s) = &side { ced_stream::check(s, &rows, seq.pos, pre_mix); }
        }
        let z = if send_keys { None } else { Some(direct.map_or_else(|| Tensor::cat(&zg, 0), |x| x.narrow(0, 0, t))) };
        Some(CedSp { z, rows, side })
    }

    /// DS41_FFN_AG_FP8 (default on; 0 off): the sequence-parallel encoder gathers the FFN input as the act_quant operands
    /// (E4M3 + UE8M0 per 32: 5280 bytes a row instead of 10240) and every rank routes its own rows before the gather (the
    /// router's FP32 GEMM over the group's row count with the other rows zero: the same bits per row as over the
    /// gathered rows, ds41-gemm-bench), the routing gathered with them. The shared and routed experts quantize their
    /// input into exactly these operands, so the result is the same bits. Needs the fused block-scaled paths, every MoE
    /// group > 64 rows (the shared expert over all rows on the FP8 GEMM, the router's FP32 matmul) and the local VL
    /// bias selected with the part's absolute row offset for mixed blocks.
    fn ffn_ag_fp8_ok(&self, m: &Moe, parts: &[(i64, i64, i64, i64, i64)], groups: &[(i64, i64)], t: i64) -> bool {
        static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *E.get_or_init(|| std::env::var("DS41_FFN_AG_FP8").map_or(true, |v| v != "0"))
            && ops_fused() && gemv_on() && moe_mx_on() && !parity() && (m.experts.packed.is_some() || (self.expert_cache.is_some() && m.layer_id.is_some()))
            && parts.iter().all(|p| p.1 > 64) && groups.iter().all(|g| g.1 > 64)
            && (vl_route_on() || vl_rows(0, t, true).is_none()) && self.c.dim % 64 == 0
    }

    /// One layer of a chunk (eager): h / pre_mix [T, hc, dim] / [T, hc] in and out; engram rows from `hashes` (the
    /// chunk's own tokens); the DSpark target hidden states (last window rows) appended to `hid`.
    #[allow(clippy::too_many_arguments)]
    fn layer_forward(&self, layer: &Layer, h: &mut Tensor, pre_mix: &mut Tensor, seq: &mut Seq, pos: &Tensor, start: i64, shared: &mut Shared,
                     hashes: &[Vec<i64>], hid: &mut Vec<Tensor>, ced_end: bool) {
        let c = &self.c;
        let t = h.size()[0];
        let n_hid = t.min(c.window);
        let pos = pos.shallow_clone();
        let mut hl = h.shallow_clone();
        {
            let l = layer.id;
            if let (Some(e), Some(hs)) = (&layer.engram, &self.hash) {
                let li = hs.layer_ids.iter().position(|&x| x == l).unwrap();
                hl = prof("engram", || engram_skip_images(&hl, self.engram(e, &hl, &self.engram_rows(l, &hashes[li], t)), 0));
                if dump_layers().contains(&(1000 + l)) { DUMP.with(|d| d.borrow_mut().push((1000 + l, hl.to_kind(Kind::Float).to_device(Device::Cpu)))); }
            }
            if self.mtp.is_some() && c.dspark_targets.contains(&l) {
                hid.push(hl.narrow(0, t - n_hid, n_hid).mean_dim([1].as_slice(), false, Kind::BFloat16));
            }
            let residual = hl.shallow_clone();
            let (a_pre, a_post, a_comb) = prof("hc", || self.hc_mixes(&hl, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base));
            // site_z takes the pre-norm input (it normalizes itself); x stays the plain normalized value for the
            // capture / dump hooks and, without a clamp, for the attention (as before 6595e5e, which passed the
            // already normalized x to site_z and so normalized twice).
            let xin = Self::hc_pre(&hl, &*pre_mix);
            let x = prof("hc", || rmsn(&xin, &layer.attn_norm, c.norm_eps));
            if crate::ablate::capturing() { crate::ablate::capture(l, &x); }   // ds41-refusal-dir: the raw sublayer input
            if dump_layers().contains(&(4000 + l)) { DUMP.with(|d| d.borrow_mut().push((4000 + l, x.to_kind(Kind::Float).to_device(Device::Cpu)))); }
            let x = if crate::ablate::clamp().is_some() { site_z(&layer.attn_norm, &xin, c.norm_eps) } else { x };
            let x = self.attention(layer, &x, seq, &pos, start, shared);
            if dump_layers().contains(&(5000 + l)) { DUMP.with(|d| d.borrow_mut().push((5000 + l, x.to_kind(Kind::Float).to_device(Device::Cpu)))); }
            let (hl_new, h2_pre) = prof("hc", || Self::hc_post_pre(&x, &residual, &a_post, &a_comb, &a_pre));
            hl = hl_new;
            if dump_layers().contains(&(2000 + l)) { DUMP.with(|d| d.borrow_mut().push((2000 + l, hl.to_kind(Kind::Float).to_device(Device::Cpu)))); }
            let residual = hl.shallow_clone();
            let (f_pre, f_post, f_comb) = prof("hc", || self.hc_mixes(&hl, &layer.hc.ffn_fn, &layer.hc.ffn_scale, &layer.hc.ffn_base));
            let x = prof("hc", || site_z(&layer.ffn_norm, &h2_pre, c.norm_eps));
            let x = if ced_end {
                self.ced_final_moe(&layer.moe, &x)
            } else if shared.skip_compress && self.expert_cache.is_some()
                && (65..=128).contains(&t) && (20..39).contains(&l)
                && self.sp.world == 2 && self.layers.len() == 40 && c.n_experts == 384 && c.dim == 5120
                && layer.moe.layer_id == Some(l) && layer.moe.topk == 6
                && super::window_scan::config().is_some() && ordered_split()
                && super::expert_cache::scan_pf() && FfnQ8::prefill_pf_next() > 0
                && super::expert_cache::split_prefill_on() && super::expert_cache::prefetch_on()
                && !crate::tp::graph::capturing() && dump_layers().is_empty() && vl_rows(0, t, true).is_none() {
                self.moe_rows(&layer.moe, &x, None, false, Some(&h2_pre))
            } else {
                self.moe(&layer.moe, &x)
            };
            hl = prof("hc", || Self::hc_post(&x, &residual, &f_post, &f_comb));
            *pre_mix = f_pre;
            if dump_layers().contains(&l) { DUMP.with(|d| d.borrow_mut().push((l, hl.to_kind(Kind::Float).to_device(Device::Cpu)))); }
            if dump_layers().contains(&(3000 + l)) { DUMP.with(|d| d.borrow_mut().push((3000 + l, hl.to_kind(Kind::Float).to_device(Device::Cpu)))); }
        }
        *h = hl;
    }

    /// Engram rows of the chunk's hashes for layer l: [T, cols * head_dim] BF16 (host gather from the tables).
    pub(super) fn engram_rows(&self, l: usize, hashes: &[i64], t: i64) -> Tensor {
        let hs = self.hash.as_ref().unwrap();
        // a gather started at the chunk's start (prefill_ced) for exactly these rows
        if let Some(h) = ENGRAM_PENDING.with(|p| p.borrow_mut().remove(&l)) {
            let (ids, host) = h.join().expect("engram gather thread");
            if ids == hashes && host.nbytes() as i64 == t * hs.cols() as i64 * hs.head_dim {
                let (w, s) = host.expand();
                return engram::upload(w, s, t * hs.cols() as i64, hs.head_dim, self.dev).view([t, hs.cols() as i64 * hs.head_dim]);
            }
        }
        engram::rows(&self.tables, l, hashes, hs.head_dim).view([t, hs.cols() as i64 * hs.head_dim])
    }
    /// The chunk's engram rows for prefill: the act_quant operands straight from the table bytes (DS41_ENGRAM_Q, default
    /// on; engram::host::Rows::upload), else BF16 as engram_rows.
    pub(super) fn engram_rows_q(&self, l: usize, hashes: &[i64], t: i64) -> ERows {
        if !engram_q_on() { return ERows::Bf16(self.engram_rows(l, hashes, t)); }
        let hs = self.hash.as_ref().unwrap();
        let (n, w) = (t * hs.cols() as i64, hs.cols() as i64 * hs.head_dim);
        let pending = ENGRAM_PENDING.with(|p| p.borrow_mut().remove(&l)).map(|h| h.join().expect("engram gather thread"));
        let (q, s) = match pending {
            Some((ids, host)) if ids == hashes && host.nbytes() as i64 == n * hs.head_dim => host.upload(self.dev),
            _ => engram::rows_q(&self.tables, l, hashes, hs.head_dim),
        };
        ERows::Q(q.view([t, w]), s.view([t, w / 32]))
    }
    fn engram_decode(&self, e: &Engram, h: &Tensor, rows: &ERows) -> Tensor {
        match rows {
            ERows::Bf16(r) => self.engram(e, h, r),
            ERows::Q(q, s) => {
                let part = e.wkv.mm_bf16_q(q, s).unwrap_or_else(|| e.wkv.mm(&engram::dequant(q, s)));
                self.engram_part(e, h, part)
            }
        }
    }
    pub(super) fn engram(&self, e: &Engram, h: &Tensor, rows: &Tensor) -> Tensor {
        static AG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ag_on = *AG.get_or_init(|| std::env::var("DS41_ENGRAM_AG").map_or(true, |v| v != "0"));
        let part = if ag_on && Self::rdma_arn_on() && self.sp.world > 1 && h.size()[0] <= 60 {
            e.wkv.mm(rows)
        } else {
            e.wkv.mm_f32(rows)
        };
        self.engram_part(e, h, part)
    }
    /// `engram` of the act_quant operands of the rows (ERows::Q) where the projection takes them directly.
    pub(super) fn engram_q(&self, e: &Engram, h: &Tensor, rows: &ERows) -> Tensor {
        match rows {
            ERows::Bf16(r) => self.engram(e, h, r),
            ERows::Q(q, s) => {
                let part = e.wkv.mm_f32_q(q, s).unwrap_or_else(|| e.wkv.mm_f32(&engram::dequant(q, s)));
                self.engram_part(e, h, part)
            }
        }
    }
    /// The engram after the projection: `part` this rank's wkv output rows (BF16 or FP32).
    fn engram_part(&self, e: &Engram, h: &Tensor, part: Tensor) -> Tensor {
        let c = &self.c;
        let t = h.size()[0];
        let n_full = (c.hc + 1) * c.dim;
        let world = self.sp.world as i64;
        let blocks = n_full / 32;
        let bmax = (blocks + world - 1) / world;
        let blk = bmax * 32;
        static AG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ag_on = *AG.get_or_init(|| std::env::var("DS41_ENGRAM_AG").map_or(true, |v| v != "0"));
        let kv = if self.sp.world > 1 && ag_on && Self::rdma_arn_on() && t <= 64 && t * blk * 2 <= (1 << 20) {
            // D8 (L0): all-gather each rank's 32-row block slice in BF16 (6x fewer RDMA bytes than zero-padded full AR;
            // bitwise identical to summing one nonzero rank per element and rounding to BF16).
            let pb = if part.kind() == Kind::BFloat16 { part } else { bf16(part) };
            let y = if pb.size()[1] == blk {
                pb.contiguous()
            } else {
                let pad = Tensor::zeros([t, blk], (Kind::BFloat16, self.dev));
                let _ = pad.narrow(1, 0, pb.size()[1]).copy_(&pb);
                pad
            };
            let out = Tensor::empty([world, t, blk], (Kind::BFloat16, self.dev));
            extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
            let rc = prof("allreduce", || unsafe { rs_sp_all_gather(y.data_ptr(), out.data_ptr(), t * blk * 2, 0) });
            assert_eq!(rc, 0, "rs_sp_all_gather (engram)");
            let rem = blocks % world;
            if rem == 0 || rem == world - 1 {
                if t == 1 {
                    out.view([1, world * blk]).narrow(1, 0, n_full)
                } else {
                    out.permute([1, 0, 2]).contiguous().view([t, world * blk]).narrow(1, 0, n_full)
                }
            } else {
                Tensor::cat(&(0..self.sp.world).map(|r| {
                    let (a, b) = super::cfg::share(blocks, self.sp.world, r);
                    out.select(0, r as i64).narrow(1, 0, (b - a) * 32)
                }).collect::<Vec<_>>(), 1)
            }
        } else {
            // this rank's output rows, zero-padded and summed over the ranks (exact), then rounded like the full Linear
            // decode / verify rows: the BF16-wire sum of the BF16-rounded parts (ar_b16_wire: one nonzero part per element,
            // summed in rank order like the FP32 path -- the same bits, half the bytes)
            let wire = (self.sp.world > 1 && t <= 64 && t * n_full * 2 <= (1 << 20)).then(|| {
                let fb = Tensor::zeros([t, n_full], (Kind::BFloat16, self.dev));
                let _ = fb.narrow(1, e.row0, part.size()[1]).copy_(&part);
                ar_b16_wire(&fb)
            }).flatten();
            match wire { Some(kv) => kv, None => {
                let full = Tensor::zeros([t, n_full], (Kind::Float, self.dev));
                let _ = full.narrow(1, e.row0, part.size()[1]).copy_(&part);
                // (prefill: BF16 transport, the same bits here: every element has one nonzero part and is rounded to BF16)
                if self.sp.world > 1 { ar_prefill(&full); }
                bf16(full)                                                   // [T, (hc+1) dim]
            } }
        };
        if ops_fused() && h.kind() == Kind::BFloat16 { return super::kern::engram_gate(h, &kv, &e.qk, c.norm_eps); }
        let key = kv.narrow(1, 0, c.hc * c.dim).to_kind(Kind::Float).view([t, c.hc, c.dim]);
        let value = kv.narrow(1, c.hc * c.dim, c.dim);
        let hf = h.to_kind(Kind::Float);
        let eps = c.norm_eps;
        let rstd = (hf.square().mean_dim([-1].as_slice(), false, Kind::Float) + eps).rsqrt()
            * (key.square().mean_dim([-1].as_slice(), false, Kind::Float) + eps).rsqrt();
        let dot = (&hf * e.qk.unsqueeze(0) * &key).sum_dim_intlist([-1].as_slice(), false, Kind::Float) * rstd * (c.dim as f64).powf(-0.5);
        let gate = dot.abs().clamp_min(1e-6).sqrt().copysign(&dot).sigmoid();
        bf16(hf + gate.unsqueeze(-1) * value.to_kind(Kind::Float).unsqueeze(1))
    }

    fn attention(&self, layer: &Layer, x: &Tensor, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared) -> Tensor {
        let (qr, q, kv) = prof("attn.qkv", || self.attn_in(layer, x, pos));
        let o = self.attn_mid(layer, x, &qr, &q, &kv, seq, pos, start, sh, None);
        self.attn_out_ex(layer, &o, pos, self.attn_raq_on())
    }
    /// Whether the attention of a layer reads its input x beyond the qakv projection (a KV / index source's compressor and
    /// indexer); otherwise the sequence-parallel encoder gathers the rows' qakv instead of x (attention_qakv).
    fn attn_needs_x(&self, l: usize) -> bool { self.c.is_kv_source(l) || self.c.is_index_source(l) }
    /// `attention` of a layer that does not need x (attn_needs_x false) from qakv [T, q_lora + head_dim].
    fn attention_qakv(&self, layer: &Layer, qakv: &Tensor, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared) -> Tensor {
        debug_assert!(!self.attn_needs_x(layer.id));
        let (qr, q, kv) = prof("attn.qkv", || self.attn_in_qakv(layer, qakv, pos));
        // attn_prep takes only the row count from x here (no compressor / indexer)
        let o = self.attn_mid(layer, qakv, &qr, &q, &kv, seq, pos, start, sh, None);
        self.attn_out_ex(layer, &o, pos, self.attn_raq_on())
    }
    /// SP encoder narrow MXFP8 wo_a path: runs attention through wo_a into `[world*l, max_k]` MXFP8 `(oq, os)` for all-to-all exchange.
    #[allow(clippy::too_many_arguments)]
    fn attention_woa_q8(&self, layer: &Layer, x_or_qakv: &Tensor, needs_x: bool, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared, pad_rows: i64, max_k: i64) -> (Tensor, Tensor) {
        let c = &self.c;
        let a = &layer.attn;
        let gl = self.sp.g1 - self.sp.g0;
        if self.pf_woa_ok(layer, x_or_qakv.size()[0]) { return self.attention_woa_mx(layer, x_or_qakv, needs_x, seq, pos, start, sh, pad_rows, max_k); }
        let o = self.sp_attention_mid(layer, x_or_qakv, needs_x, seq, pos, start, sh, None);
        let t = o.size()[0];
        prof("attn.out", || super::kern::fp8_mm_grouped_q8_pad(&o.view([t, -1]), &a.wo_a.original(), &a.wo_a.s, c.o_lora, gl, pad_rows, max_k))
    }

    /// DS41_PF_WOA_MX for an encoder attention of t rows: sparse_attn's fused MXFP8 epilogue, the grouped FP8 MMA and wo_b's
    /// FP8 GEMM all apply (the same answer on every rank: shapes and switches only).
    fn pf_woa_ok(&self, layer: &Layer, t: i64) -> bool {
        let a = &layer.attn;
        pf_woa_mx() && t > 64 && self.attn_raq_on() && gemv_on() && moe_mx_on() && wo_a_grouped() && wo_a_q8_on() && !wo_a_mma()
            && a.wo_a.fp4.is_none() && a.wo_b.fp4.is_none() && a.wo_a.k() % 128 == 0 && self.c.o_lora % 32 == 0 && a.wo_b.k() % 64 == 0
    }
    /// Encoder attention through wo_a on the FP8 MMA -> [pad_rows, cols] MXFP8 (zero past this rank's rows / columns).
    #[allow(clippy::too_many_arguments)]
    fn attention_woa_mx(&self, layer: &Layer, x: &Tensor, needs_x: bool, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared, pad_rows: i64, cols: i64) -> (Tensor, Tensor) {
        let c = &self.c;
        let a = &layer.attn;
        let t = x.size()[0];
        let w = self.sp.local_heads(c) * c.head_dim;
        let oq = Tensor::empty([t, w], (Kind::Uint8, self.dev));
        let os = Tensor::empty([t, w / 32], (Kind::Uint8, self.dev));
        let _ = self.sp_attention_mid(layer, x, needs_x, seq, pos, start, sh, Some((&oq, &os)));
        let gl = self.sp.g1 - self.sp.g0;
        prof("attn.out", || super::kern::fp8_gemm_mx_grouped_q8_pad(&oq, &os, &a.wo_a.original(), &a.wo_a.s, c.o_lora, gl, pad_rows, cols)).expect("fp8_gemm_mx_grouped_q8_pad")
    }
    /// `attention_woa_mx` through wo_b: this rank's BF16 partial sum [T, dim] (the caller's reduce-scatter adds the ranks).
    fn attention_out_mx(&self, layer: &Layer, x: &Tensor, needs_x: bool, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared) -> Tensor {
        let b = &layer.attn.wo_b;
        let (q, s) = self.attention_woa_mx(layer, x, needs_x, seq, pos, start, sh, x.size()[0], b.k());
        let y = prof("attn.out", || b.mm_bf16_q(&q, &s).expect("wo_b mm_bf16_q"));
        if SP_B16.with(|f| f.get()) && DEFER_AR.with(|d| d.get()) { return y; }
        if let Some(o) = ar_b16_wire(&y) { return o; }
        ar_bf16(y.to_kind(Kind::Float).contiguous())
    }

    /// Query (low-rank, normed, rotated) and the window key/value of the chunk (rotated, FP8-quantized).
    // Only called inside encoder_sp_parts with comm mode enabled. Keep the
    // pending index local to this microbatch, including the bypass case.
    // `out_q8`: the output goes there as MXFP8 after the inverse rotation (attn_core_q8) and the result is undefined.
    #[allow(clippy::too_many_arguments)]
    fn sp_attention_mid(&self, layer: &Layer, x: &Tensor, needs_x: bool, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared, out_q8: Option<(&Tensor, &Tensor)>) -> Tensor {
        let c = &self.c;
        let l = layer.id;
        let t = x.size()[0];
        if !pf_idx_async_on() || !c.is_index_source(l) || t <= 32 || c.compress[l] <= 0
            || (c.candidate_source >= 0 && l as i64 >= c.candidate_source) {
            let (qr, q, kv) = prof("attn.qkv", || if needs_x { self.attn_in(layer, x, pos) } else { self.attn_in_qakv(layer, x, pos) });
            let Some(out) = out_q8 else { return self.attn_mid(layer, x, &qr, &q, &kv, seq, pos, start, sh, None); };
            let (ring, ckv, ci) = self.attn_prep(layer, x, &qr, seq, pos, start, sh);
            self.attn_core_q8(layer, &q, &kv, &ring, ckv.as_ref(), &ci, pos, start, sh.win_lo, out);
            self.attn_commit(layer, seq, &kv, pos, start);
            return Tensor::new();
        }
        let a = &layer.attn;
        let qakv = self.attn_qakv(layer, x);
        let qr = rmsn(&qakv.narrow(1, 0, c.q_lora), &a.q_norm, c.norm_eps);
        let ratio = c.compress[l];
        let src = c.kv_source_of(l).unwrap();
        let clen = (start + t) / ratio;
        if c.is_kv_source(l) && !sh.skip_compress { prof("attn.compress", || self.compress(layer, x, seq, start, &qr, sh)); }
        let mut pending = None;
        let ready = prof("attn.indexer", || self.indexer(layer, x, &qr, seq, pos, src, ratio, clen, c.window + t, sh, Some(&mut pending)));
        let (q, kv) = prof("attn.qkv", || self.qkv_tail(layer, &qakv, pos, a.wq_b.mm(&qr)));
        let ci = match pending { Some(p) => p.finish().to_kind(Kind::Int64), None => ready };
        let ckv = seq.ckv[&src].narrow(0, 0, clen.max(1));
        let o = match out_q8 {
            Some(out) => { self.attn_core_q8(layer, &q, &kv, &seq.win[l], Some(&ckv), &ci, pos, start, sh.win_lo, out); Tensor::new() }
            None => self.attn_core(layer, &q, &kv, &seq.win[l], Some(&ckv), &ci, pos, start, sh.win_lo, None),
        };
        sh.topk = Some(ci);
        self.attn_commit(layer, seq, &kv, pos, start);
        o
    }

    pub(super) fn attn_in(&self, layer: &Layer, x: &Tensor, pos: &Tensor) -> (Tensor, Tensor, Tensor) {
        self.attn_in_with_q8(layer, x, None, pos)
    }
    pub(super) fn attn_in_with_q8(&self, layer: &Layer, x: &Tensor, q8: Option<&(Tensor, Tensor)>, pos: &Tensor) -> (Tensor, Tensor, Tensor) {
        self.attn_in_to(layer, x, q8, pos, None)
    }
    fn attn_in_to(&self, layer: &Layer, x: &Tensor, q8: Option<&(Tensor, Tensor)>, pos: &Tensor, dst: Option<&Tensor>) -> (Tensor, Tensor, Tensor) {
        let (a, c, t) = (&layer.attn, &self.c, x.size()[0]);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let shards = (2..=32).contains(&t) && c.q_lora == 1280 && c.head_dim == 512
            && decode_norm_q8_on() && ops_fused() && mx_gemv_ok(t, c.q_lora, a.wq_b.n())
            && *ON.get_or_init(|| std::env::var("DS41_QAKV_VIEW").map_or(true, |v| v != "0"));
        let out = self.qakv_layout(layer, x, q8, shards);
        if out.dim() == 2 { return self.attn_in_qakv_to(layer, &out, pos, dst); }
        let (world, blk) = (out.size()[0], out.size()[2]);
        if let Some((qr, qq, qs)) = super::kern::rms_shards_q8(&out, &a.q_norm, c.norm_eps) {
            let proj = a.wq_b.mm_bf16_q_to(&qq, &qs, dst).unwrap_or_else(|| a.wq_b.mm_to(&qr, dst));
            let kv = out.get(world-1).narrow(1, c.q_lora - (world-1)*blk, c.head_dim);
            let (q, kv) = self.qkv_tail_slice(layer, &kv, pos, proj);
            return (qr, q, kv);
        }
        let flat = out.permute([1, 0, 2]).contiguous().view([t, world * blk]);
        self.attn_in_qakv_to(layer, &flat.narrow(1, 0, a.qakv.n()), pos, dst)
    }
    /// qakv = x . [wq_a; wkv]^T [T, q_lora + head_dim] BF16. Decode-sized x with DS41_QAKV_SPLIT: this rank's share of
    /// the rows (the MX GEMV's K split depends on K only, so each output is bitwise the whole GEMV's), the shares
    /// all-gathered (a copy) into [T, world x share] and cut to the real columns: a third of the bytes per rank (TP3).
    pub(super) fn attn_qakv(&self, layer: &Layer, x: &Tensor) -> Tensor {
        self.qakv_layout(layer, x, None, false)
    }
    fn qakv_layout(&self, layer: &Layer, x: &Tensor, q8: Option<&(Tensor, Tensor)>, shards: bool) -> Tensor {
        let a = &layer.attn;
        let t = x.size()[0];
        let k = *x.size().last().unwrap();
        let Some(mine) = a.qakv_mine.as_ref().filter(|m| Self::rdma_arn_on() && gemv_on() && !parity() && mx_gemv_ok(t, k, m.n())) else {
            return match q8 {
                Some((xq, xs)) => a.qakv.mm_bf16_q(xq, xs).unwrap_or_else(|| a.qakv.mm(x)),
                None => a.qakv.mm(x),
            };
        };
        let blk = mine.n();
        let world = self.sp.world as i64;
        let y = match q8 {
            Some((xq, xs)) => mine.mm_bf16_q(xq, xs).unwrap_or_else(|| mine.mm(x)),
            None => mine.mm(x),
        }.contiguous();                                                                 // [T, blk] BF16
        let out = Tensor::empty([world, t, blk], (Kind::BFloat16, self.dev));
        extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
        let rc = prof("allreduce", || unsafe { rs_sp_all_gather(y.data_ptr(), out.data_ptr(), t * blk * 2, 0) });
        assert_eq!(rc, 0, "rs_sp_all_gather (qakv)");
        if shards { return out; }
        let full = if t == 1 { out.view([1, world * blk]) } else { out.permute([1, 0, 2]).contiguous().view([t, world * blk]) };
        full.narrow(1, 0, a.qakv.n())
    }
    /// attn_in from the joint low-rank projection qakv = x . [wq_a; wkv]^T [T, q_lora + head_dim] (BF16).
    pub(super) fn attn_in_qakv(&self, layer: &Layer, qakv: &Tensor, pos: &Tensor) -> (Tensor, Tensor, Tensor) {
        self.attn_in_qakv_to(layer, qakv, pos, None)
    }
    fn attn_in_qakv_to(&self, layer: &Layer, qakv: &Tensor, pos: &Tensor, dst: Option<&Tensor>) -> (Tensor, Tensor, Tensor) {
        let c = &self.c;
        let a = &layer.attn;
        let t = qakv.size()[0];
        let q_slice = qakv.narrow(1, 0, c.q_lora);
        let (qr, q_proj) = if decode_norm_q8_on() && ops_fused() && t <= 32 && mx_gemv_ok(t, c.q_lora, a.wq_b.n()) {
            if let Some((Some(qr), qq, qs)) = super::kern::rms_norm_cl_q8(&q_slice, &a.q_norm, c.norm_eps, None, t, true) {
                let qp = a.wq_b.mm_bf16_q_to(&qq, &qs, dst).unwrap_or_else(|| a.wq_b.mm_to(&qr, dst));
                (qr, qp)
            } else {
                let qr = rmsn(&q_slice, &a.q_norm, c.norm_eps);
                let qp = a.wq_b.mm_to(&qr, dst);
                (qr, qp)
            }
        } else {
            let qr = rmsn(&q_slice, &a.q_norm, c.norm_eps);
            let qp = a.wq_b.mm_to(&qr, dst);
            (qr, qp)
        };
        let (q, kv) = self.qkv_tail(layer, qakv, pos, q_proj);
        (qr, q, kv)
    }

    fn qkv_tail(&self, layer: &Layer, qakv: &Tensor, pos: &Tensor, q_proj: Tensor) -> (Tensor, Tensor) {
        let c = &self.c;
        self.qkv_tail_slice(layer, &qakv.narrow(1, c.q_lora, c.head_dim), pos, q_proj)
    }
    fn qkv_tail_slice(&self, layer: &Layer, kv_slice: &Tensor, pos: &Tensor, q_proj: Tensor) -> (Tensor, Tensor) {
        let (c, a, t) = (&self.c, &layer.attn, kv_slice.size()[0]);
        let (hd, rd) = (c.head_dim, c.rope_dim);
        let hl = self.sp.local_heads(c);
        let q = rot_mut(q_proj.view([t, hl, hd]), &a.rope, pos, rd, false);
        let kv = if decode_norm_q8_on() && ops_fused() {
            super::kern::rmsn_rope_act_quant_strided(kv_slice, &a.kv_norm, c.norm_eps, pos, a.rope.freqs(), rd, false)
                .unwrap_or_else(|| super::kern::act_quant(&rot_mut(rmsn(kv_slice, &a.kv_norm, c.norm_eps), &a.rope, pos, rd, false)))
        } else {
            super::kern::act_quant(&rot_mut(rmsn(kv_slice, &a.kv_norm, c.norm_eps), &a.rope, pos, rd, false))
        };
        (q, kv)
    }

    /// The shape-dynamic middle: compressor and indexer state, the attention pool (window ring, the chunk, compressed
    /// KV) and its indices, sparse attention; commits the chunk's window keys. Returns o [T, heads, head_dim] (still
    /// rotated).
    #[allow(clippy::too_many_arguments)]
    /// `into`: where the output goes (the row graphs' middle buffer), else a new tensor.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_mid(&self, layer: &Layer, x: &Tensor, qr: &Tensor, q: &Tensor, kv: &Tensor, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared, into: Option<&Tensor>) -> Tensor {
        let (ring, ckv, ci) = self.attn_prep(layer, x, qr, seq, pos, start, sh);
        let o = self.attn_core(layer, q, kv, &ring, ckv.as_ref(), &ci, pos, start, sh.win_lo, into);
        self.attn_commit(layer, seq, kv, pos, start);
        o
    }

    /// attn_mid up to the sparse attention: compress / index this chunk as the layer does, -> (the ring of window
    /// keys, the compressed pool, the selected compressed indices [T, K - W] offset past ring + chunk).
    pub(super) fn attn_prep(&self, layer: &Layer, x: &Tensor, qr: &Tensor, seq: &mut Seq, pos: &Tensor, start: i64, sh: &mut Shared) -> (Tensor, Option<Tensor>, Tensor) {
        let c = &self.c;
        let l = layer.id;
        let t = x.size()[0];
        let w = c.window;
        // pool = [ring (w) | chunk (t) | compressed KV]; query at p sees window positions max(0, p-w+1)..=p (the kernel
        // derives those indices from pos / start) and the indexer's top-k compressed positions
        let ring = seq.win[l].shallow_clone();
        let mut ckv = None;
        let mut ci = Tensor::empty([t, 0], (Kind::Int64, self.dev));
        let ratio = c.compress[l];
        if ratio > 0 {
            let src = c.kv_source_of(l).expect("compressed layer without a KV source");
            if c.is_kv_source(l) && !sh.skip_compress { prof("attn.compress", || self.compress(layer, x, seq, start, qr, sh)); }
            let clen = (start + t) / ratio;
            if c.is_index_source(l) {
                sh.topk = Some(prof("attn.indexer", || self.indexer(layer, x, qr, seq, pos, src, ratio, clen, w + t, sh, None)));
            }
            ci = sh.topk.as_ref().expect("no index source before a reuse layer").shallow_clone();
            ckv = Some(seq.ckv[&src].narrow(0, 0, clen.max(1)));
        }
        (ring, ckv, ci)
    }

    /// The sparse attention of one sequence's chunk over its pools (attn_prep's output).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn attn_raq_on(&self) -> bool { attn_fused() && ops_fused() && attn_raq_flag() && self.c.rope_dim == 64 }
    pub(super) fn attn_core(&self, layer: &Layer, q: &Tensor, kv: &Tensor, ring: &Tensor, ckv: Option<&Tensor>, ci: &Tensor, pos: &Tensor, start: i64, win_lo: i64, into: Option<&Tensor>) -> Tensor {
        let c = &self.c;
        let a = &layer.attn;
        let (hd, w) = (c.head_dim, c.window);
        let raq = self.attn_raq_on();
        let o = prof("attn.sparse", || {
            let scale = (hd as f64).powf(-0.5);
            attn_fused().then(|| super::kern::sparse_attn_into_raq(q, [Some(ring), Some(kv), ckv], Some((w, start, pos)), win_lo, ci, &a.sink, scale, into, raq.then(|| (pos, a.rope.freqs())))).flatten()
                .unwrap_or_else(|| {
                    let off = Tensor::arange(w, (Kind::Int64, self.dev));                        // 0..w-1
                    let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);                    // [T, w] key positions
                    let widx = (&kpos - start + w).where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(win_lo.max(0)), -1);
                    let mut full = vec![ring.shallow_clone(), kv.shallow_clone()];
                    if let Some(k) = ckv { full.push(if k.kind() == Kind::Uint8 { super::kern::fp4_unpack(k, c.head_dim, 16, true) } else { k.shallow_clone() }); }
                    let o = ops::sparse_attn(q, &Tensor::cat(&full, 0), &Tensor::cat(&[widx, ci.shallow_clone()], 1), &a.sink, scale, 256);
                    if raq && o.kind() == Kind::BFloat16 { super::kern::rope_act_quant(&o, pos, a.rope.freqs(), c.rope_dim, true) } else { o }
                })
        });
        match into {
            Some(b) if !b.is_set_to(&o) => { let mut b = b.shallow_clone(); let _ = b.copy_(&o); b }
            _ => o,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_core_q8(&self, layer: &Layer, q: &Tensor, kv: &Tensor, ring: &Tensor, ckv: Option<&Tensor>, ci: &Tensor, pos: &Tensor, start: i64, win_lo: i64, out_q8: (&Tensor, &Tensor)) {
        let c = &self.c;
        let a = &layer.attn;
        let (hd, w) = (c.head_dim, c.window);
        let scale = (hd as f64).powf(-0.5);
        let ok = prof("attn.sparse", || {
            super::kern::sparse_attn_into_raq_q8(q, [Some(ring), Some(kv), ckv], Some((w, start, pos)), win_lo, ci, &a.sink, scale, out_q8.0, out_q8.1, pos, a.rope.freqs())
        });
        if !ok {
            let o = self.attn_core(layer, q, kv, ring, ckv, ci, pos, start, win_lo, None);
            let (oq, os) = super::kern::act_quant_fp8(&o.reshape([q.size()[0], -1]));
            let _ = out_q8.0.shallow_clone().copy_(&oq);
            let _ = out_q8.1.shallow_clone().copy_(&os);
        }
    }

    /// Commit the chunk's window keys into the sequence's ring.
    pub(super) fn attn_commit(&self, layer: &Layer, seq: &mut Seq, kv: &Tensor, pos: &Tensor, start: i64) {
        let l = layer.id;
        let w = self.c.window;
        let t = kv.size()[0];
        // checkpoint positions inside these rows: the ring as a chunk ending there leaves it (the same commit)
        for p in seq.ck_req.clone() {
            if p > start && p <= start + t && seq.win[l].is_contiguous() && ops_fused() {
                let ring = seq.win[l].copy();
                super::kern::win_commit(&ring, &kv.narrow(0, 0, p - start), &pos.narrow(0, 0, p - start));
                seq.ck_cap.entry(p).or_default().win.insert(l, ring);
            }
        }
        if ops_fused() && seq.win[l].is_contiguous() { super::kern::win_commit(&seq.win[l], kv, pos); } else {
            let keep = t.min(w);
            let tail = kv.narrow(0, t - keep, keep);
            let slots = pos.narrow(0, t - keep, keep).remainder(w);
            let _ = seq.win[l].index_copy_(0, &slots, &tail);
        }
    }

    #[inline]
    pub(super) fn woa_direct_q8_ok(&self, t: i64) -> bool {
        let c = &self.c;
        let gl = self.sp.g1 - self.sp.g0;
        super::kern::woa_direct_q8_on()
            && self.attn_raq_on()
            && gemv_on()
            && decode_norm_q8_on()
            && moe_mx_on()
            && t >= 1
            && t <= super::kern::grouped_max_rows().max(super::kern::wide_rows())
            && (c.head_dim & 31) == 0
            && mx_gemv_ok(t, gl * c.o_lora, c.dim)
    }
    fn fuse_arn_hc(&self, t: i64) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        (1..=8).contains(&t) && self.c.dim == 5120 && self.c.hc == 4 && (2..=3).contains(&self.sp.world)
            && *ON.get_or_init(|| std::env::var("DS41_ARN_HC").is_ok_and(|v| v == "1")
                && std::env::var("DS41_AR_B16_WIRE").map_or(true, |v| v != "0")
                && std::env::var("DS41_HC_POST_PRE").map_or(true, |v| v != "0"))
            && hc_fused() && Self::rdma_arn_on() && !DEFER_AR.with(|d| d.get())
    }
    pub(super) fn attn_out_from_q8(&self, layer: &Layer, oq: &Tensor, os: &Tensor) -> Tensor {
        self.attn_out_q8_impl(layer, oq, os, false)
    }
    fn attn_out_q8_impl(&self, layer: &Layer, oq: &Tensor, os: &Tensor, partial: bool) -> Tensor {
        let c = &self.c;
        let a = &layer.attn;
        let y = prof("attn.out", || {
            let (yq, ys) = a.wo_a.grouped_mx_q(oq, os, c.o_lora)
                .expect("fp8_gemv_mx_grouped_from_q8");
            a.wo_b.mm_bf16_q(&yq, &ys).expect("wo_b.mm_bf16_q")
        });
        if partial { return y; }
        if SP_B16.with(|f| f.get()) && DEFER_AR.with(|d| d.get()) && y.kind() == Kind::BFloat16 { return y; }
        if let Some(o) = ar_b16_wire(&y) { return o; }
        ar_bf16(y.to_kind(Kind::Float).contiguous())
    }
    /// Inverse rotation, grouped low-rank output projection, sum over ranks -> BF16 [T, dim].
    pub(super) fn attn_out(&self, layer: &Layer, o: &Tensor, pos: &Tensor) -> Tensor {
        self.attn_out_ex(layer, o, pos, false)
    }
    pub(super) fn attn_out_ex(&self, layer: &Layer, o: &Tensor, pos: &Tensor, o_raq: bool) -> Tensor {
        let c = &self.c;
        let a = &layer.attn;
        let t = o.size()[0];
        if !o_raq && o.kind() == Kind::BFloat16 && self.woa_direct_q8_ok(t) {
            let (oq, os) = super::kern::rope_act_quant_q8(o, pos, a.rope.freqs(), c.rope_dim, true);
            return self.attn_out_from_q8(layer, &oq, &os);
        }
        // official: act_quant(o.view(.., groups, hpg*hd), 32, inplace) before the einsum; hpg*hd is a multiple of 32, so
        // per-32 blocks of the flat [T, gl*hpg*hd] rows are the same blocks. Fused: the inverse rotation and the
        // quantization in one pass (kern::rope_act_quant, bitwise the two in turn), or directly in sparse_attn epilogue.
        let o = if o_raq && o.kind() == Kind::BFloat16 { o.shallow_clone() } else if ops_fused() && o.kind() == Kind::BFloat16 { super::kern::rope_act_quant(o, pos, a.rope.freqs(), c.rope_dim, true) } else {
            let o = rot(o, &a.rope, pos, c.rope_dim, true);
            if ops_fused() { super::kern::act_quant(&o) } else { act_quant(&o.to_kind(Kind::BFloat16), 32) }
        };
        // grouped low-rank output: per group [T, hpg*hd] x wo_a[g]^T -> [T, o_lora]
        let gl = self.sp.g1 - self.sp.g0;
        let y = prof("attn.out", || {
            // per group: o[:, g] [T, hpg*hd] x wo_a[g]^T -> BF16 [T, o_lora] (the official BF16 einsum; FP8 weight exact)
            let o3 = o.view([t, gl, -1]);
            let gm = super::kern::grouped_max_rows();
            if gemv_on() && t <= gm {
                // The Q8 attempt may decline (in particular, mode zero).
                // Both routes read the same bytes. Keep one expansion live
                // through the grouped projection, including graph capture.
                let wo_a = a.wo_a.original();
                if decode_norm_q8_on() && ops_fused() && moe_mx_on() && mx_gemv_ok(t, gl * c.o_lora, a.wo_b.n()) {
                    if let Some((oq, os)) = super::kern::fp8_gemv_mx_grouped_q8(&o3.reshape([t, -1]), &wo_a, &a.wo_a.s, c.o_lora) {
                        if let Some(y) = a.wo_b.mm_bf16_q(&oq, &os) {
                            return y;
                        }
                    }
                }
                let oa_f32 = super::kern::fp8_gemv_grouped(&o3.reshape([t, -1]), &wo_a, &a.wo_a.s, c.o_lora);
                drop(wo_a);
                if decode_norm_q8_on() && ops_fused() && mx_gemv_ok(t, gl * c.o_lora, a.wo_b.n()) {
                    if let Some((oq, os)) = super::kern::f32_to_act_quant_fp8(&oa_f32) {
                        if let Some(y) = a.wo_b.mm_bf16_q(&oq, &os) {
                            return y;
                        }
                    }
                }
                return a.wo_b.mm(&bf16(oa_f32));
            }
            let oa = if gemv_on() && t <= super::kern::inv_rows() && super::kern::inv_woa_on() && super::kern::wide() {
                // DS41_INV_WOA (batch invariance): grouped-GEMV chunks of grouped_max_rows() rows (up to kern::inv_rows())
                let o2 = o3.reshape([t, -1]);
                let wo_a = a.wo_a.original();
                let parts: Vec<Tensor> = (0..t).step_by(gm as usize).map(|r| bf16(super::kern::fp8_gemv_grouped(&o2.narrow(0, r, gm.min(t - r)), &wo_a, &a.wo_a.s, c.o_lora))).collect();
                Tensor::cat(&parts, 0)
            } else if gemv_on() && t > 64 && wo_a_mma() && moe_mx_on() && (o3.size()[2] % 64) == 0 {
                // prefill rows: each group on the block-scaled MMA GEMM (o is already act_quant'ed, so its E4M3 + UE8M0
                // operands are exactly o's values: the products are the BF16 einsum's, only the FP32 sum order differs)
                super::kern::fp8_gemm_mx_grouped_bf16(&o3.reshape([t, -1]), &a.wo_a.original(), &a.wo_a.s, c.o_lora, gl)
            } else if gemv_on() && t > 64 && wo_a_grouped() && wo_a_q8_on() && moe_mx_on() && (gl * c.o_lora) % 64 == 0 && !mx_gemv_ok(t, gl * c.o_lora, a.wo_b.n()) {
                let x = o3.reshape([t, -1]);
                let (oq, os) = a.wo_a.c7.as_ref()
                    .and_then(|w| w.replay_grouped(&x, &a.wo_a.s, c.o_lora, gl))
                    .unwrap_or_else(|| super::kern::fp8_mm_grouped_q8(&x, &a.wo_a.original(), &a.wo_a.s, c.o_lora, gl));
                return a.wo_b.mm_bf16_q(&oq, &os).unwrap();
            } else if gemv_on() && t > 8 && wo_a_grouped() {
                super::kern::fp8_mm_grouped_bf16(&o3.reshape([t, -1]), &a.wo_a.original(), &a.wo_a.s, c.o_lora, gl)
            } else {
                let raw = a.wo_a.prefill_weight();
                let wo_a = raw.as_ref().unwrap_or(&a.wo_a);
                let parts: Vec<Tensor> = (0..gl).map(|g| bf16(wo_a.rows(g * c.o_lora, c.o_lora).mm_raw(&o3.select(1, g)))).collect();
                Tensor::cat(&parts, 1)
            };
            a.wo_b.mm(&oa)
        });
        if SP_B16.with(|f| f.get()) && DEFER_AR.with(|d| d.get()) && y.kind() == Kind::BFloat16 { return y; }
        if let Some(o) = ar_b16_wire(&y) { return o; }
        ar_bf16(y.to_kind(Kind::Float).contiguous())
    }

    /// Batched KV-source compression across `B > 1` sequences (ratio 1 or 2, no checkpoint capture): fuses all
    /// sequences' ratio=2 softmax+sum+RMSNorm+cstate into one warp-per-group kernel and batches `wk`/`k_norm`/`rope`/`fp4_pack`.
    /// Preserves `Model::invariant_index_projection()` for 0-ULP `DS41_BATCH_INVARIANT=1` cross-shape parity.
    /// Returns `false` (leaving `sh[b].comp_in` & `cstate` untouched) when the batch falls back to per-seq `compress`.
    #[allow(clippy::too_many_arguments)]
    fn compress_batch(
        &self,
        layer: &Layer,
        seqs: &mut [&mut Seq],
        offs: &[i64],
        key: &[usize],
        pos: &Tensor,
        starts: &[i64],
        sh: &mut [Shared],
        comp_all: Option<&Tensor>,
    ) -> bool {
        let Some(cp) = comp_all else { return false; };
        let c = &self.c;
        let l = layer.id;
        let a = &layer.attn;
        let cm = a.comp.as_ref().unwrap();
        let ratio = c.compress[l];
        if (ratio != 1 && ratio != 2) || sh.iter().any(|s| s.skip_compress) || seqs.iter().any(|s| !s.ck_req.is_empty()) {
            return false;
        }
        let (latent_all, gpos_all, spans, tot_ng) = if ratio == 1 {
            for s in sh.iter_mut() { s.comp_in = None; }
            let lat = rmsn(cp, &cm.norm, c.norm_eps);
            let spans: Vec<(usize, i64, i64, i64)> = (0..seqs.len()).map(|b| (b, starts[b], key[b] as i64, offs[b])).collect();
            let tot = cp.size()[0];
            (lat, pos.shallow_clone(), spans, tot)
        } else {
            if !ops_fused() || rms_generic_on() || c.head_dim != 512 || cp.kind() != Kind::Float || !cp.is_contiguous() || cm.norm.kind() != Kind::BFloat16 {
                return false;
            }
            let mut tot_ng = 0i64;
            let mut n_bak = 0i64;
            for b in 0..seqs.len() {
                let Some((ks, ss)) = seqs[b].cstate.get(&l) else { return false; };
                if !ks.is_contiguous() || !ss.is_contiguous() || ks.kind() != Kind::Float || ss.kind() != Kind::Float { return false; }
                let t = key[b] as i64;
                if t == 0 { continue; }
                let pre = starts[b] & 1;
                let ng = (pre + t) / 2;
                let rem = (pre + t) & 1;
                tot_ng += ng;
                if pre == 1 && rem == 1 { n_bak += 1; }
            }
            if tot_ng > 64 { return false; }
            let bak_buf = (n_bak > 0).then(|| Tensor::empty([n_bak, 2, 512], (Kind::Float, self.dev)));
            let mut bak_i = 0i64;
            let mut items = Vec::with_capacity(tot_ng as usize + seqs.len());
            let mut spans = Vec::with_capacity(seqs.len());
            let mut gpos_v = Vec::with_capacity(tot_ng as usize);
            let mut out_off = 0i64;
            for b in 0..seqs.len() {
                sh[b].comp_in = None;
                let t = key[b] as i64;
                if t == 0 { continue; }
                let start = starts[b];
                let gs = start / 2;
                let pre = start - gs * 2;
                let ng = (pre + t) / 2;
                let rem = pre + t - ng * 2;
                let proj_b = cp.narrow(0, offs[b], t);
                let (ks_bak, ss_bak, bak_opt) = if pre == 1 && rem == 1 {
                    let row = bak_buf.as_ref().unwrap().get(bak_i);
                    bak_i += 1;
                    let bk = row.narrow(0, 0, 1);
                    let bs = row.narrow(0, 1, 1);
                    let kp = bk.data_ptr() as *mut f32;
                    let sp = bs.data_ptr() as *mut f32;
                    (kp, sp, Some((bk, bs)))
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), None)
                };
                seqs[b].comp_log.insert(l, (proj_b.narrow(1, 0, 512), proj_b.narrow(1, 512, 512), start, bak_opt));
                let p_base = proj_b.data_ptr() as *const f32;
                let (ks, ss) = seqs[b].cstate.get_mut(&l).unwrap();
                let ks_p = ks.data_ptr() as *mut f32;
                let ss_p = ss.data_ptr() as *mut f32;
                let rem_kv = unsafe { p_base.add(((t - 1) * 1024) as usize) };
                let rem_sc = unsafe { p_base.add(((t - 1) * 1024 + 512) as usize) };
                if ng == 0 {
                    if rem == 1 {
                        items.push(super::kern::CompR2Item {
                            kv0: std::ptr::null(), sc0: std::ptr::null(), kv1: std::ptr::null(), sc1: std::ptr::null(),
                            ks_dst: ks_p, ss_dst: ss_p, kv_rem: rem_kv, sc_rem: rem_sc,
                            ks_bak: std::ptr::null_mut(), ss_bak: std::ptr::null_mut(), out_row: -1, _pad: 0,
                        });
                    }
                } else {
                    for g in 0..ng {
                        let (kv0, sc0, kv1, sc1) = if pre == 1 && g == 0 {
                            (ks_p as *const f32, ss_p as *const f32, p_base, unsafe { p_base.add(512) })
                        } else {
                            let r0 = (2 * g - pre) as usize;
                            let r1 = r0 + 1;
                            unsafe {
                                (p_base.add(r0 * 1024), p_base.add(r0 * 1024 + 512),
                                 p_base.add(r1 * 1024), p_base.add(r1 * 1024 + 512))
                            }
                        };
                        let do_rem = g == 0 && rem == 1;
                        items.push(super::kern::CompR2Item {
                            kv0, sc0, kv1, sc1,
                            ks_dst: if do_rem { ks_p } else { std::ptr::null_mut() },
                            ss_dst: if do_rem { ss_p } else { std::ptr::null_mut() },
                            kv_rem: if do_rem { rem_kv } else { std::ptr::null() },
                            sc_rem: if do_rem { rem_sc } else { std::ptr::null() },
                            ks_bak: if do_rem { ks_bak } else { std::ptr::null_mut() },
                            ss_bak: if do_rem { ss_bak } else { std::ptr::null_mut() },
                            out_row: (out_off + g) as i32, _pad: 0,
                        });
                    }
                    spans.push((b, gs, ng, out_off));
                    gpos_v.extend((gs..gs + ng).map(|g| g * 2));
                    out_off += ng;
                }
            }
            let lat = super::kern::compress_r2_rmsn(&items, &cm.norm, c.norm_eps, tot_ng, self.dev);
            if tot_ng == 0 { return true; }
            let gpos = super::kern::upload_i64(&gpos_v, self.dev);
            (lat, gpos, spans, tot_ng)
        };
        if tot_ng == 0 { return true; }
        let max_ng = spans.iter().map(|s| s.2).max().unwrap_or(0);
        let min_ng = spans.iter().filter(|s| s.2 > 0).map(|s| s.2).min().unwrap_or(0);
        if let Some(ix) = &a.idx {
            if let (Some(wk), Some(kn)) = (&ix.wk, &ix.k_norm) {
                let lk = if Self::invariant_index_projection() || (gemv_on() && max_ng <= 8) {
                    bf16(super::kern::bf16_gemv(&latent_all, wk))
                } else if !gemv_on() || min_ng > 8 {
                    if let Some(y) = super::kern::bf16_gemm_f32(&latent_all, wk) { bf16(y) } else { latent_all.matmul(&wk.tr()) }
                } else {
                    let parts: Vec<Tensor> = spans.iter().filter(|s| s.2 > 0).map(|&(_, _, ng, off)| {
                        let sub = latent_all.narrow(0, off, ng);
                        if ng <= 8 { bf16(super::kern::bf16_gemv(&sub, wk)) }
                        else if let Some(y) = super::kern::bf16_gemm_f32(&sub, wk) { bf16(y) }
                        else { sub.matmul(&wk.tr()) }
                    }).collect();
                    Tensor::cat(&parts, 0)
                };
                let k = rmsn(&lk, kn, c.norm_eps);
                let kr = rot_mut(k, &a.rope, &gpos_all, c.rope_dim, false);
                let k_pk = if self.kv_packed() { super::kern::fp4_pack(&kr, 32, false, super::kern::IKV_PACKED_BYTES) } else { fp4q(&kr, 32, false) };
                for &(b, g0, ng, off) in &spans {
                    if ng > 0 {
                        let _ = seqs[b].ikv.get_mut(&l).unwrap().narrow(0, g0, ng).copy_(&k_pk.narrow(0, off, ng));
                    }
                }
            }
        }
        let lr = rot_mut(latent_all, &a.rope, &gpos_all, c.rope_dim, false);
        let lat_pk = if self.kv_packed() { super::kern::fp4_pack(&lr, 16, true, super::kern::CKV_PACKED_BYTES) } else { fp4q(&lr, 16, true) };
        for &(b, g0, ng, off) in &spans {
            if ng > 0 {
                let _ = seqs[b].ckv.get_mut(&l).unwrap().narrow(0, g0, ng).copy_(&lat_pk.narrow(0, off, ng));
                seqs[b].hw = seqs[b].hw.max((g0 + ng) * ratio);
            }
        }
        true
    }

    /// KV source: compress this chunk's tokens into completed groups (with the open group carried in `seq.cstate`),
    /// write their index keys and compressed KV.
    fn compress(&self, layer: &Layer, x: &Tensor, seq: &mut Seq, start: i64, _qr: &Tensor, sh: &mut Shared) {
        let proj = match sh.comp_in.take() { Some(p) => p, None => self.comp_proj(layer, x) };
        self.compress_projected(layer, proj, seq, start, x.size()[0]);
    }

    /// A projected chunk does not depend on the raw sliding-window keys.
    fn compress_projected(&self, layer: &Layer, proj: Tensor, seq: &mut Seq, start: i64, t: i64) {
        let c = &self.c;
        let l = layer.id;
        let a = &layer.attn;
        let cm = a.comp.as_ref().unwrap();
        let ratio = c.compress[l];
        let (latent, g0) = if ratio == 1 {
            (rmsn(&proj, &cm.norm, c.norm_eps), start)
        } else {
            let hd = c.head_dim;
            let gs = start / ratio;
            let pre = start - gs * ratio;
            let ng = (pre + t) / ratio;
            let rem = pre + t - ng * ratio;
            // Fused ratio=2 decode/verify path (ng <= 32, no checkpoint capture): 1 warp/group instead of 9 ops.
            let fused_r2 = ratio == 2 && t > 0 && hd == 512 && ops_fused() && !rms_generic_on()
                && seq.ck_req.is_empty() && ng <= 32
                && proj.kind() == Kind::Float && proj.is_contiguous() && cm.norm.kind() == Kind::BFloat16
                && seq.cstate.get(&l).is_some_and(|(ks, ss)| ks.is_contiguous() && ss.is_contiguous() && ks.kind() == Kind::Float && ss.kind() == Kind::Float);
            if fused_r2 {
                let (ks_bak, ss_bak, bak_opt) = if pre == 1 && rem == 1 {
                    let bak = Tensor::empty([2, 512], (Kind::Float, self.dev));
                    let bk = bak.narrow(0, 0, 1);
                    let bs = bak.narrow(0, 1, 1);
                    let kp = bk.data_ptr() as *mut f32;
                    let sp = bs.data_ptr() as *mut f32;
                    (kp, sp, Some((bk, bs)))
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), None)
                };
                seq.comp_log.insert(l, (proj.narrow(1, 0, 512), proj.narrow(1, 512, 512), start, bak_opt));
                let p_base = proj.data_ptr() as *const f32;
                let (ks, ss) = seq.cstate.get_mut(&l).unwrap();
                let ks_p = ks.data_ptr() as *mut f32;
                let ss_p = ss.data_ptr() as *mut f32;
                let rem_kv = unsafe { p_base.add(((t - 1) * 1024) as usize) };
                let rem_sc = unsafe { p_base.add(((t - 1) * 1024 + 512) as usize) };
                let mut items = Vec::with_capacity(ng.max(1) as usize);
                if ng == 0 {
                    if rem == 1 {
                        items.push(super::kern::CompR2Item {
                            kv0: std::ptr::null(), sc0: std::ptr::null(), kv1: std::ptr::null(), sc1: std::ptr::null(),
                            ks_dst: ks_p, ss_dst: ss_p, kv_rem: rem_kv, sc_rem: rem_sc,
                            ks_bak: std::ptr::null_mut(), ss_bak: std::ptr::null_mut(), out_row: -1, _pad: 0,
                        });
                    }
                } else {
                    for g in 0..ng {
                        let (kv0, sc0, kv1, sc1) = if pre == 1 && g == 0 {
                            (ks_p as *const f32, ss_p as *const f32, p_base, unsafe { p_base.add(512) })
                        } else {
                            let r0 = (2 * g - pre) as usize;
                            let r1 = r0 + 1;
                            unsafe {
                                (p_base.add(r0 * 1024), p_base.add(r0 * 1024 + 512),
                                 p_base.add(r1 * 1024), p_base.add(r1 * 1024 + 512))
                            }
                        };
                        let do_rem = g == 0 && rem == 1;
                        items.push(super::kern::CompR2Item {
                            kv0, sc0, kv1, sc1,
                            ks_dst: if do_rem { ks_p } else { std::ptr::null_mut() },
                            ss_dst: if do_rem { ss_p } else { std::ptr::null_mut() },
                            kv_rem: if do_rem { rem_kv } else { std::ptr::null() },
                            sc_rem: if do_rem { rem_sc } else { std::ptr::null() },
                            ks_bak: if do_rem { ks_bak } else { std::ptr::null_mut() },
                            ss_bak: if do_rem { ss_bak } else { std::ptr::null_mut() },
                            out_row: g as i32, _pad: 0,
                        });
                    }
                }
                let lat = super::kern::compress_r2_rmsn(&items, &cm.norm, c.norm_eps, ng, self.dev);
                if ng == 0 { return; }
                (lat, gs)
            } else {
                let (kv, sc) = (proj.narrow(1, 0, hd), proj.narrow(1, hd, hd));
                let (ks, ss) = seq.cstate.get_mut(&l).unwrap();
                // rows of positions [gs*ratio, start+t): the open group's earlier slots from the state, then the chunk
                let kv_all = Tensor::cat(&[ks.narrow(0, 0, pre), kv], 0);
                let sc_all = Tensor::cat(&[ss.narrow(0, 0, pre), sc], 0);
                seq.comp_log.insert(l, (kv_all.shallow_clone(), sc_all.shallow_clone(), gs * ratio, None));
                // checkpoint positions inside the chunk: the open group a chunk ending there leaves
                for p in seq.ck_req.clone() {
                    if p > start && p <= start + t {
                        let (ks, ss) = seq.cstate.get(&l).unwrap();
                        let (kp, sp) = (ks.copy(), ss.copy());
                        let r = p % ratio;
                        if r > 0 {
                            let _ = kp.narrow(0, 0, r).copy_(&kv_all.narrow(0, p - r - gs * ratio, r));
                            let _ = sp.narrow(0, 0, r).copy_(&sc_all.narrow(0, p - r - gs * ratio, r));
                        }
                        seq.ck_cap.entry(p).or_default().cs.insert(l, (kp, sp));
                    }
                }
                let (ks, ss) = seq.cstate.get_mut(&l).unwrap();
                if rem > 0 {
                    let _ = ks.narrow(0, 0, rem).copy_(&kv_all.narrow(0, ng * ratio, rem));
                    let _ = ss.narrow(0, 0, rem).copy_(&sc_all.narrow(0, ng * ratio, rem));
                }
                if ng == 0 { return; }
                let kvg = kv_all.narrow(0, 0, ng * ratio).view([ng, ratio, c.head_dim]);
                let scg = sc_all.narrow(0, 0, ng * ratio).view([ng, ratio, c.head_dim]).softmax(1, Kind::Float);
                let lat = (kvg * scg).sum_dim_intlist([1].as_slice(), false, Kind::Float);
                (rmsn(&bf16(lat), &cm.norm, c.norm_eps), gs)
            }
        };
        self.write_compressed(layer, seq, g0, latent);
    }

    fn write_compressed(&self, layer: &Layer, seq: &mut Seq, g0: i64, latent: Tensor) {
        let l = layer.id;
        let ratio = self.c.compress[l];
        let ng = latent.size()[0];
        if ng == 0 { return; }
        let gpos = Tensor::arange_start(g0, g0 + ng, (Kind::Int64, self.dev)) * ratio;
        let (lat, index) = self.compress_keys(layer, latent, &gpos);
        if let Some(k) = index {
            seq.ikv.get_mut(&l).unwrap().narrow(0, g0, ng).copy_(&k);
        }
        let _ = seq.ckv.get_mut(&l).unwrap().narrow(0, g0, ng).copy_(&lat);
        seq.hw = seq.hw.max((g0 + ng) * ratio);
    }

    // The projection feeds BF16 normalization and then FP4 packing. Even a one-ULP
    // difference before BF16 conversion can change a committed index key. In an
    // invariant verify pass use the single-row reduction for every completed
    // compression group, including groups on alternate branches. Keep eager
    // prefill and the non-invariant tree fallback on their original algorithms.
    fn invariant_index_projection() -> bool {
        super::kern::wide() && super::kern::inv_proj_on() && gemv_on()
    }

    fn tree_index_projection(latent: &Tensor, wk: &Tensor) -> Tensor {
        if Self::invariant_index_projection() {
            bf16(super::kern::bf16_gemv(latent, wk))
        } else {
            latent.matmul(&wk.tr())
        }
    }

    fn compress_keys(&self, layer: &Layer, latent: Tensor, gpos: &Tensor) -> (Tensor, Option<Tensor>) {
        let (a, c, ng) = (&layer.attn, &self.c, latent.size()[0]);
        let mut index = None;
        if let Some(ix) = &a.idx {
            if let (Some(wk), Some(kn)) = (&ix.wk, &ix.k_norm) {
                let lk = if (ng <= 8 && gemv_on()) || Self::invariant_index_projection() { bf16(super::kern::bf16_gemv(&latent, wk)) }
                         else if let Some(y) = super::kern::bf16_gemm_f32(&latent, wk) { bf16(y) }
                         else { latent.matmul(&wk.tr()) };
                let k = rmsn(&lk, kn, c.norm_eps);
                let kr = rot_mut(k, &a.rope, gpos, c.rope_dim, false);
                let k = if self.kv_packed() { super::kern::fp4_pack(&kr, 32, false, super::kern::IKV_PACKED_BYTES) } else { fp4q(&kr, 32, false) };
                index = Some(k);
            }
        }
        let lr = rot_mut(latent, &a.rope, gpos, c.rope_dim, false);
        let lat = if self.kv_packed() { super::kern::fp4_pack(&lr, 16, true, super::kern::CKV_PACKED_BYTES) } else { fp4q(&lr, 16, true) };
        (lat, index)
    }

    /// The compressor's projection of the chunk rows (row by row, so a batch computes it once for all its sequences):
    /// ratio 1 the BF16 KV rows [T, head_dim] before the norm; else [T, 2 head_dim] FP32, KV then gate scores.
    pub(super) fn comp_proj(&self, layer: &Layer, x: &Tensor) -> Tensor {
        let cm = layer.attn.comp.as_ref().unwrap();
        let t = x.size()[0];
        // DS41_INV_PROJ8 (batch invariance): more than 8 rows of a decode / verify call as <= 8-row GEMV chunks
        if gemv_on() && t > 8 && t <= 64 && super::kern::inv_proj_on() && super::kern::wide() {
            if wide_proj() {
                if self.c.compress[layer.id] == 1 { return bf16(super::kern::g12::project(x, &cm.wkv, cm.g12.as_ref())); }
                if let Some(w) = &cm.w2 { return super::kern::g12::project(x, w, cm.g12.as_ref()); }
            }
            let parts: Vec<Tensor> = (0..t).step_by(8).map(|r| self.comp_proj(layer, &x.narrow(0, r, 8.min(t - r)))).collect();
            return Tensor::cat(&parts, 0);
        }
        let gemv = gemv_on() && t <= 8;
        if self.c.compress[layer.id] == 1 {
            return if gemv { bf16(super::kern::g12::project(x, &cm.wkv, cm.g12.as_ref())) }
                   else if let Some(y) = super::kern::bf16_gemm_f32(x, &cm.wkv) { bf16(y) }
                   else { x.matmul(&cm.wkv.tr()) };
        }
        if let Some(w2) = &cm.w2 {
            if gemv { return super::kern::g12::project(x, w2, cm.g12.as_ref()); }
            if let Some(y) = super::kern::bf16_gemm_f32(x, w2) { return y; }
        }
        // (prefill: the two FP32 matmuls of the checkpoint's shapes; DS41_COMP_TF32=1 (L1, default off): on the TF32
        // tensor cores -- x and the weights are BF16 values, exact in TF32, so the products are the FP32 ones and only
        // the sum order differs; attn.compress 127 -> 67 ms of a 32k prefill, but see wo_a_mma: off)
        static TF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tf = *TF.get_or_init(|| std::env::var("DS41_COMP_TF32").is_ok_and(|v| v == "1")) && !crate::tp::graph::capturing();
        let xf = x.to_kind(Kind::Float);
        if tf { crate::tp::set_tf32(true); }
        let f = |w: &Tensor| xf.matmul(&w.to_kind(Kind::Float).tr());
        let y = Tensor::cat(&[f(&cm.wkv), f(cm.wgate.as_ref().unwrap())], 1);
        if tf { crate::tp::set_tf32(false); }
        y
    }

    /// Quantize rotated indexer queries [T, nh, id] to physically packed MXFP4 [T, nh, 80] when native SM121 MXFP4
    /// indexer MMA is supported and active, else BF16 fake-quantized FP4.
    fn pack_index_q(&self, q_rot: Tensor) -> Tensor {
        let (t, nh, id) = (q_rot.size()[0], q_rot.size()[1], q_rot.size()[2]);
        if self.dev.is_cuda() && self.kv_packed() && attn_fused() && ops_fused() && nh == 32 && id == 128 && super::kern::mxf4_indexer_supported() {
            super::kern::fp4_pack(&q_rot.view([t * nh, id]), 32, false, super::kern::IKV_PACKED_BYTES).view([t, nh, super::kern::IKV_PACKED_BYTES])
        } else {
            fp4q(&q_rot, 32, false)
        }
    }

    fn index_q_mode(&self, layer: &Layer, x: &Tensor, qr: &Tensor, pos: &Tensor, allow_pack: bool) -> (Tensor, Tensor) {
        let c = &self.c;
        let ix = layer.attn.idx.as_ref().unwrap();
        let t = x.size()[0];
        let (nh, id, rd) = (c.index_heads, c.index_dim, c.rope_dim);
        let q_rot = rot_mut(ix.wq_b.mm(qr).view([t, nh, id]), &layer.attn.rope, pos, rd, false);
        let q = if allow_pack { self.pack_index_q(q_rot) } else { fp4q(&q_rot, 32, false) };
        let wp = if gemv_on() && (t <= 8 || (t <= 64 && super::kern::inv_proj_on() && super::kern::wide() && wide_proj())) {
                     bf16(super::kern::g12::project(x, &ix.weights_proj, ix.g12.as_ref()))
                 }
                 else if gemv_on() && t <= 64 && super::kern::inv_proj_on() && super::kern::wide() {
                     // (DS41_INV_PROJ8: <= 8-row GEMV chunks, the c=1 path's rows)
                     let parts: Vec<Tensor> = (0..t).step_by(8).map(|r| bf16(super::kern::g12::project(&x.narrow(0, r, 8.min(t - r)), &ix.weights_proj, ix.g12.as_ref()))).collect();
                     Tensor::cat(&parts, 0)
                 } else if let Some(y) = super::kern::bf16_gemm_f32(x, &ix.weights_proj) { bf16(y) }
                 else { x.matmul(&ix.weights_proj.tr()) };
        let wts = wp * ((id as f64).powf(-0.5) * (nh as f64).powf(-0.5));                                         // [T, nh] BF16
        (q, wts)
    }

    /// The indexer's per-row inputs: (queries [T, nh, id] (rotated, FP4-rounded or packed MXFP4), head weights [T, nh] BF16);
    /// row by row, so a batch computes them once for all its sequences.
    pub(super) fn index_q(&self, layer: &Layer, x: &Tensor, qr: &Tensor, pos: &Tensor) -> (Tensor, Tensor) {
        self.index_q_mode(layer, x, qr, pos, true)
    }

    /// Index source: top-k compressed positions per query, as indices into the attention pool (offset by `offset`;
    /// -1 = none). The candidate source also records the block candidates for later index layers of the chunk.
    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, layer: &Layer, x: &Tensor, qr: &Tensor, seq: &Seq, pos: &Tensor, src: usize, ratio: i64, clen: i64, offset: i64, sh: &mut Shared, pending: Option<&mut Option<SpPending>>) -> Tensor {
        let c = &self.c;
        let t = x.size()[0];
        let k_top = c.index_topk.min(clen);
        let l = layer.id as i64;
        let is_cand = l == c.candidate_source;
        let use_cand = !is_cand && c.candidate_source >= 0 && c.candidate_source < l;
        let bypass = index_bypass_on() && !parity();
        if bypass && clen <= c.index_topk {
            let _ = sh.index_q.take();
            if is_cand { sh.candidates = None; sh.cand_rows = None; }
            if k_top == 0 { return Tensor::full([t, 0], -1, (Kind::Int64, self.dev)); }
            let lens = (pos + 1).floor_divide_scalar(ratio);
            let ar = Tensor::arange(k_top, (Kind::Int64, self.dev)).unsqueeze(0);
            return (&ar + offset).expand([t, k_top], false).masked_fill(&ar.ge_tensor(&lens.unsqueeze(-1)), -1);
        }
        let cand_all = bypass && clen <= c.candidate_topk_blocks * c.candidate_block;
        let need_cand = is_cand && !cand_all;
        let k = seq.ikv[&src].narrow(0, 0, clen.max(1));                                                          // [Tc, id]
        // prefill chunks: the ranks split the rows (the indexer is replicated, every row computed alone) and gather the
        // selections with one exact FP32 sum (indices < 2^24, every element from one rank) (DS41_INDEX_SPLIT_ROWS: least
        // rows, 256; 0 off). The candidate source splits too (DS41_INDEX_SPLIT_CAND, default on): the later index layers
        // of the chunk split the same rows, so a rank keeps only its rows' candidate blocks (`Shared::cand_rows`).
        static SPLIT: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        let split_rows = *SPLIT.get_or_init(|| std::env::var("DS41_INDEX_SPLIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(256));
        static SPLIT_CAND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let split_cand = *SPLIT_CAND.get_or_init(|| std::env::var("DS41_INDEX_SPLIT_CAND").map_or(true, |v| v != "0"));
        let (rank, world) = (self.sp.rank as i64, self.sp.world as i64);
        if world > 1 && split_rows > 0 && t >= split_rows && (!need_cand || split_cand) && k_top > 0 && !crate::tp::graph::capturing() {
            let rows = (t + world - 1) / world;
            // RDMA transfers 16-byte words. Preserve the old split on odd strides.
            let async_ag = pending.is_some() && k_top % 4 == 0 && rows > 64;
            let (r0, r1) = if async_ag { (rank * rows, ((rank + 1) * rows).min(t)) }
                           else { (t * rank / world, t * (rank + 1) / world) };
            let n = r1 - r0;
            let r = |v: &Tensor| v.narrow(0, r0, n);
            let (q, wts) = match sh.index_q.take() { Some((q, w)) => (r(&q), r(&w)), None => self.index_q(layer, &r(x), &r(qr), &r(pos)) };
            let cand = if use_cand {
                if cand_all && sh.candidates.is_none() { None } else {
                    let c = sh.candidates.as_ref().expect("candidate source not run");
                    Some(if sh.cand_rows.is_some() { assert_eq!(sh.cand_rows, Some((r0, n)), "candidate rows split differently"); c.shallow_clone() } else { r(c) })
                }
            } else { None };
            let (mine, cand_out) = self.index_blocks(&q, &wts, &k, &r(pos), ratio, clen, k_top, offset, need_cand, cand.as_ref());
            if is_cand { sh.candidates = cand_out; sh.cand_rows = need_cand.then_some((r0, n)); }
            if async_ag {
                let buf = Tensor::zeros([rows, k_top], (Kind::Int, self.dev));
                let _ = buf.narrow(0, 0, n).copy_(&mine);
                *pending.unwrap() = Some(SpPending::ag(buf, t));
                return Tensor::new();
            }
            let all = Tensor::zeros([t, k_top], (Kind::Float, self.dev));
            let _ = all.narrow(0, r0, n).copy_(&mine);
            crate::tp::allreduce(&all);
            return all.to_kind(Kind::Int64);
        }
        let (q, wts) = match sh.index_q.take() { Some(v) => v, None => self.index_q(layer, x, qr, pos) };
        // decode / verify at long contexts (DS41_INDEX_KEY_SPLIT: least keys, 65536; 0 off): the ranks split the keys
        // of the full-scoring layers instead (index_key_split); the later candidate layers stay replicated
        static KSPLIT: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        let key_split = *KSPLIT.get_or_init(|| std::env::var("DS41_INDEX_KEY_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(65536));
        if world > 1 && Self::rdma_arn_on() && key_split > 0 && clen >= key_split.max(world * 4 * k_top) && t <= 64 && !use_cand && k_top > 0
            && !crate::tp::graph::capturing() && attn_fused() && c.index_heads == 32 && c.index_dim == 128 && ops_fused() && topk_fused() {
            let (ids, cand_out) = prof("idx.key_split", || self.index_key_split(&q, &wts, &k, pos, ratio, clen, k_top, offset, need_cand));
            // DS41_INDEX_KEY_SPLIT_CHECK=1: also the replicated selection, asserted equal (indices and candidate blocks)
            static KCHK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *KCHK.get_or_init(|| std::env::var("DS41_INDEX_KEY_SPLIT_CHECK").as_deref() == Ok("1")) {
                let (ri, rc) = self.index_blocks(&q, &wts, &k, pos, ratio, clen, k_top, offset, need_cand, None);
                assert!(ri.equal(&ids), "index key split: indices differ (layer {l}, clen {clen})");
                if let (Some(a), Some(b)) = (&rc, &cand_out) { assert!(a.equal(b), "index key split: candidate blocks differ (layer {l})"); }
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 200 == 1 { eprintln!("[ds41] index key split check: {n} selections equal (layer {l}, rows {t}, keys {clen})"); }
            }
            if is_cand { sh.candidates = cand_out; sh.cand_rows = None; }
            return ids;
        }
        assert!(!use_cand || sh.cand_rows.is_none(), "candidate blocks hold one rank's rows only");
        let cand = if use_cand {
            if cand_all && sh.candidates.is_none() { None } else { Some(sh.candidates.as_ref().expect("candidate source not run").shallow_clone()) }
        } else { None };
        let (ids, cand_out) = self.index_blocks(&q, &wts, &k, pos, ratio, clen, k_top, offset, need_cand, cand.as_ref());
        if is_cand { sh.candidates = cand_out; sh.cand_rows = None; }
        ids
    }

    /// The selection of rows q / wts / pos (with their candidate blocks `cand` for later index layers): long contexts in
    /// row blocks whose scores (and the candidate selection's FP32 copies) stay within DS41_INDEX_MB (512) MiB; every
    /// row is computed alone, so blocks change nothing (prefill at 1M tokens: one encoder index layer's [4096, 512k]
    /// scores were 4 GiB).
    #[allow(clippy::too_many_arguments)]
    fn index_blocks(&self, q: &Tensor, wts: &Tensor, k: &Tensor, pos: &Tensor, ratio: i64, clen: i64, k_top: i64, offset: i64, is_cand: bool, cand: Option<&Tensor>) -> (Tensor, Option<Tensor>) {
        let t = q.size()[0];
        let compact_cand = cand.is_some_and(|cd| cd.kind() == Kind::Int) && q.kind() == Kind::Uint8 && k.kind() == Kind::Uint8;
        let per_row = if compact_cand {
            (cand.unwrap().size()[1] * self.c.candidate_block * 2).max(1)
        } else if is_cand && ops_fused() && topk_fused() && q.kind() == Kind::Uint8 {
            clen.max(1) * 3
        } else {
            clen.max(1) * if is_cand { 14 } else { 3 }
        };
        static MB: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        // Default 128 MiB (was 512 MiB): caps [rb, Tc] score buffer to <=85 MB at Tc=65536 (128K+), avoiding
        // unified-memory/allocator fragmentation stalls (-435 ms at 128K, +280 MiB MemAvailable) while keeping
        // full SM occupancy (100% L0 bit-exact).
        let budget = *MB.get_or_init(|| std::env::var("DS41_INDEX_MB").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(128)) << 20;
        let rb = (budget / per_row).max(1);
        if rb >= t || k_top == 0 { return self.index_rows(q, wts, k, pos, ratio, clen, k_top, offset, is_cand, cand); }
        let mut ids = Vec::new();
        let mut cands = Vec::new();
        for r0 in (0..t).step_by(rb as usize) {
            let n = rb.min(t - r0);
            let r = |x: &Tensor| x.narrow(0, r0, n);
            let (i, co) = self.index_rows(&r(q), &r(wts), k, &r(pos), ratio, clen, k_top, offset, is_cand, cand.map(r).as_ref());
            ids.push(i);
            if let Some(co) = co { cands.push(co); }
        }
        (Tensor::cat(&ids, 0), is_cand.then(|| Tensor::cat(&cands, 0)))
    }

    /// index_rows of a few rows (decode, verify) at long contexts with the keys split over the ranks: rank r scores keys
    /// [k0, k1) (contiguous, boundaries on candidate blocks), the same scores bit for bit (pos shifted by k0 * ratio: the
    /// kernel's reachable length (pos + 1) / ratio drops by exactly k0), takes its own top k_top (topk_idx: ties to the
    /// lower index) and all-gathers (score bits, key index); the merged top k_top over the ranks' lists in rank order
    /// (= index order, ties to the lower position = the lower index) is the full row's. The candidate source also
    /// all-gathers its blocks' best scores (max is exact) and selects the candidate blocks from the whole row of them as
    /// before. Needs every row's reachable keys >= k_top (decode rows sit at the end of the context).
    #[allow(clippy::too_many_arguments)]
    fn index_key_split(&self, q: &Tensor, wts: &Tensor, k: &Tensor, pos: &Tensor, ratio: i64, clen: i64, k_top: i64, offset: i64, is_cand: bool) -> (Tensor, Option<Tensor>) {
        extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
        let c = &self.c;
        let t = q.size()[0];
        let (rank, world) = (self.sp.rank as i64, self.sp.world as i64);
        let blk = c.candidate_block.max(1);
        let edge = |r: i64| if r >= world { clen } else { clen * r / world / blk * blk };
        let (k0, k1) = (edge(rank), edge(rank + 1));
        let posl = pos - k0 * ratio;
        let s = super::kern::index_score(q, &k.narrow(0, k0, k1 - k0), wts, &posl, ratio);           // [T, k1 - k0]
        static JOINT: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        let min_keys = *JOINT.get_or_init(|| std::env::var("DS41_JOINT_KEYS").ok().and_then(|v| v.parse().ok()).unwrap_or(262144));
        let m = c.candidate_topk_blocks;
        if is_cand && index_cand_on() && min_keys > 0 && clen >= min_keys && q.kind() == Kind::Uint8 && k.kind() == Kind::Uint8
            && (2..=3).contains(&world) && m > 0 && (2*k_top+m)%4 == 0
            && (0..world).all(|r| (m..=65536).contains(&((edge(r+1)-edge(r)+blk-1)/blk))) {
            let lens = (pos + 1).floor_divide_scalar(ratio);
            static CERT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let compact = *CERT.get_or_init(|| std::env::var("DS41_JOINT_COMPACT").map_or(true, |v| v != "0"));
            let (tok, blocks) = super::kern::ks_joint(&s, k_top, compact, &lens, k0, [0, edge(1)/blk, edge(2)/blk], world, blk, m, offset);
            return (tok, Some(blocks));
        }
        let loc = super::kern::topk_idx(&s, &posl, ratio, k_top, 0);                                    // [T, k_top]
        let mine = super::kern::ks_pack(&s, &loc, k0);                                                  // [T, k_top, 2]
        let all = Tensor::empty([world, t, k_top, 2], (Kind::Int, self.dev));
        assert_eq!(unsafe { rs_sp_all_gather(mine.data_ptr(), all.data_ptr(), mine.numel() as i64 * 4, 0) }, 0, "rs_sp_all_gather (index keys)");
        let (mvals, midx) = super::kern::ks_unpack(&all);                                               // [T, world k_top]
        let whole = Tensor::full([t], world * k_top - 1, (Kind::Int64, self.dev));
        let sel = super::kern::topk_idx(&mvals, &whole, 1, k_top, 0);
        let ids = super::kern::ks_final(&sel, &midx, offset);
        let cand = is_cand.then(|| {
            // the candidate blocks: every rank's block scores (padded to the widest rank's count), in rank order
            let nbs: Vec<i64> = (0..world).map(|r| (edge(r + 1) - edge(r) + blk - 1) / blk).collect();
            let lens = (pos + 1).floor_divide_scalar(ratio);
            if q.kind() == Kind::Uint8 && k.kind() == Kind::Uint8 && index_cand_on() {
                let nbm = (*nbs.iter().max().unwrap() + 7) / 8 * 8;   // (16-byte aligned BF16 for RDMA all-gather)
                let bm = super::kern::block_max_bf16(&s, blk);
                let bm = if nbm > nbs[rank as usize] { Tensor::cat(&[bm, Tensor::full([t, nbm - nbs[rank as usize]], f64::NEG_INFINITY, (Kind::BFloat16, self.dev))], 1) } else { bm }.contiguous();
                let allb = Tensor::empty([world, t, nbm], (Kind::BFloat16, self.dev));
                assert_eq!(unsafe { rs_sp_all_gather(bm.data_ptr(), allb.data_ptr(), bm.numel() as i64 * 2, 0) }, 0, "rs_sp_all_gather (block scores)");
                let parts: Vec<Tensor> = (0..world).map(|r| allb.get(r).narrow(1, 0, nbs[r as usize])).collect();
                let bs = Tensor::cat(&parts, 1);
                super::kern::select_cand_blocks(&bs, &lens, c.candidate_topk_blocks, blk)
            } else {
                let nbm = (*nbs.iter().max().unwrap() + 3) / 4 * 4;   // (the all-gather moves whole 16 bytes)
                let bm = block_max(&s, blk);                                                               // [T, nb_r]
                let bm = if nbm > nbs[rank as usize] { Tensor::cat(&[bm, Tensor::full([t, nbm - nbs[rank as usize]], f64::NEG_INFINITY, (Kind::Float, self.dev))], 1) } else { bm }.contiguous();
                let allb = Tensor::empty([world, t, nbm], (Kind::Float, self.dev));
                assert_eq!(unsafe { rs_sp_all_gather(bm.data_ptr(), allb.data_ptr(), bm.numel() as i64 * 4, 0) }, 0, "rs_sp_all_gather (block scores)");
                let parts: Vec<Tensor> = (0..world).map(|r| allb.get(r).narrow(1, 0, nbs[r as usize])).collect();
                let bs = Tensor::cat(&parts, 1);
                select_candidate_from_max(&bs, &lens, c.candidate_topk_blocks, blk, clen)
            }
        });
        (ids, cand)
    }

    /// The indexer's selection for rows q [T, nh, id] / wts [T, nh] / pos [T] against index keys k [Tc, id]: (pool
    /// indices [T, k_top], the candidate blocks [T, Tc] when `is_cand`), with `cand` the candidate blocks of these rows
    /// for later index layers.
    #[allow(clippy::too_many_arguments)]
    fn index_rows(&self, q: &Tensor, wts: &Tensor, k: &Tensor, pos: &Tensor, ratio: i64, clen: i64, k_top: i64, offset: i64, is_cand: bool, cand: Option<&Tensor>) -> (Tensor, Option<Tensor>) {
        let c = &self.c;
        let t = q.size()[0];
        let (nh, id) = (c.index_heads, c.index_dim);
        // score[t, c] = sum_h relu(q[t,h] . k[c]) w[t,h]   (BF16 like the official einsum); -inf where not reachable
        let lens = (pos + 1).floor_divide_scalar(ratio);                                                          // [T]
        let cand_k = index_cand_on();
        let fused = attn_fused() && nh == 32 && id == 128;
        if let Some(cd) = cand {
            if cd.kind() == Kind::Int && fused && cand_k && !is_cand && q.kind() == Kind::Uint8 && k.kind() == Kind::Uint8 && ops_fused() && topk_fused() {
                if k_top == 0 { return (Tensor::full([t, 0], -1, (Kind::Int64, self.dev)), None); }
                let ids = prof("idx.cand_compact", || super::kern::index_cand_compact_topk(q, k, wts, pos, ratio, cd, c.candidate_block, k_top, offset));
                return (ids, None);
            }
        }
        let pre = match (cand, fused && cand_k && !is_cand) { (Some(cd), true) => prof("idx.score_cand", || super::kern::index_score_cand(q, k, wts, pos, ratio, cd)), _ => None };
        let masked = pre.is_some();
        let mut score = if let Some(s) = pre { s } else if fused { prof("idx.score", || super::kern::index_score(q, k, wts, pos, ratio)) } else {
            let ku = if k.kind() == Kind::Uint8 { super::kern::fp4_unpack(k, id, 32, false) } else { k.shallow_clone() };
            let s = q.matmul(&ku.tr().unsqueeze(0)).relu();                                                      // [T, nh, Tc]
            let score = (s * wts.unsqueeze(-1)).sum_dim_intlist([1].as_slice(), false, Kind::BFloat16);         // [T, Tc]
            let cpos = Tensor::arange(clen.max(1), (Kind::Int64, self.dev));
            score.masked_fill(&cpos.unsqueeze(0).ge_tensor(&lens.unsqueeze(-1)), f64::NEG_INFINITY)
        };
        let mut cand_out = None;
        if is_cand {
            cand_out = Some(prof("idx.cand_sel", || {
                if fused && cand_k && q.kind() == Kind::Uint8 && k.kind() == Kind::Uint8 && ops_fused() && topk_fused() {
                    let bs = super::kern::block_max_bf16(&score, c.candidate_block);
                    super::kern::select_cand_blocks(&bs, &lens, c.candidate_topk_blocks, c.candidate_block)
                } else {
                    select_candidate_blocks(&score, &lens, c.candidate_topk_blocks, c.candidate_block)
                }
            }));
        } else if let (Some(cand), false) = (cand, masked) {
            score = score.masked_fill(&cand.logical_not(), f64::NEG_INFINITY);
        }
        if k_top == 0 { return (Tensor::full([t, 0], -1, (Kind::Int64, self.dev)), cand_out); }
        if ops_fused() && topk_fused() { return (prof("idx.topk", || super::kern::topk_idx(&score, pos, ratio, k_top, offset)), cand_out); }
        let (_, ids) = score.topk(k_top, -1, true, false);
        let (ids, _) = ids.sort(-1, false);
        // (no host scalar here: a pageable host-to-device copy would drain the queue every index layer)
        ((&ids + offset).masked_fill(&ids.ge_tensor(&lens.unsqueeze(-1)), -1), cand_out)
    }

    /// The routing of the rows x (top-k experts, weights).
    /// CUDA-graph-safe pretrained-router skip-connection residual MLP predictor:
    /// `logits_hat = alpha * next_gate(x2) + W2(SiLU(W1(x2) + b1)) + b2`, then exact `kern::route`!
    fn pred_mlp_route(&self, mlp: &PredMlp, x2: &Tensor, next_moe: &Moe) -> (Tensor, Tensor) {
        let base_logits = super::kern::g12::project(x2, &next_moe.gate, next_moe.g12.as_ref());
        let h_raw = super::kern::bf16_gemv(x2, &mlp.w1);
        let (h, logits) = if ops_fused() {
            let h = super::kern::bias_silu_bf16(&h_raw, &mlp.b1);
            let delta = super::kern::bf16_gemv(&h, &mlp.w2);
            let logits = super::kern::axpy_bias(&base_logits, &delta, &mlp.b2, mlp.alpha as f32);
            (h, logits)
        } else {
            let h = (h_raw + &mlp.b1).silu().to_kind(Kind::BFloat16);
            let delta = super::kern::bf16_gemv(&h, &mlp.w2) + &mlp.b2;
            (h, base_logits * mlp.alpha + delta)
        };
        let _ = h;
        if ops_fused() {
            super::kern::route(&logits, &next_moe.bias, next_moe.topk, self.c.route_scale)
        } else {
            let scores = logits.softplus().sqrt();
            let (_, top) = (&scores + next_moe.bias.unsqueeze(0)).topk(next_moe.topk, -1, true, true);
            let mut wts = scores.gather(1, &top, false);
            if next_moe.topk > 1 { wts = &wts / (wts.sum_dim_intlist([-1].as_slice(), true, Kind::Float) + 1e-20); }
            (top, wts * self.c.route_scale)
        }
    }

    // Advisory output has a separate type, lives only until the existing
    // route event and cannot be forwarded to an expert computation.
    fn predict_next(&self, i: usize, x: &Tensor, pre: &Tensor, route: (&Tensor, &Tensor), ih: &super::kern::RouteHost,
                    wh: &super::kern::RouteHost, dbg: bool, keep: &mut Vec<Tensor>) {
        let next = &self.layers[i + 1];
        let m = &next.moe;
        let t = x.size()[0];
        let mlp = self.pred_mlps.get(i).and_then(|o| o.as_ref());
        if super::ahead::gap().is_some() && mlp.is_none() && !dbg && ops_fused()
            && self.sp.world == 2 && self.c.n_experts == 384 && m.topk == 6
            && ih.can_mirror(wh, t) && vl_rows(0, t, true).is_none() {
            let guided = self.ahead.as_ref().and_then(|a| {
                let logits = a.logits(i, pre, &next.ffn_norm, self.c.norm_eps)?;
                Some((logits, a.prior(i).map(|table| (route.0, route.1, table))))
            });
            let (logits, prior) = guided.unwrap_or_else(|| {
                (self.moe_route_logits(m, &rmsn(pre, &next.ffn_norm, self.c.norm_eps)), None)
            });
            ih.predict(wh, &logits, &m.bias, prior);
            return;
        }
        let nx = if mlp.is_some() { x.shallow_clone() } else { rmsn(pre, &next.ffn_norm, self.c.norm_eps) };
        let (top, weights) = self.graph_route(m, &nx, mlp, ih, wh, None);
        if dbg { keep.extend([top, weights]); }
    }

    // The event bounding s3a (or s1 for the stage-2 predictor) orders CPU
    // consumption. Keep the device result too for the actual MoE graph.
    fn graph_route(&self, m: &Moe, x: &Tensor, mlp: Option<&PredMlp>,
                   ih: &super::kern::RouteHost, wh: &super::kern::RouteHost, observe: Option<&Tensor>) -> (Tensor, Tensor) {
        let t = x.size()[0];
        if ih.can_mirror(wh, t) && mlp.is_none() && ops_fused() && vl_rows(0, t, true).is_none() {
            let logits = self.moe_route_logits(m, x);
            return ih.mirror(wh, &logits, &m.bias, m.topk, self.c.route_scale, observe);
        }
        let (top, wts) = if let Some(net) = mlp { self.pred_mlp_route(net, x, m) } else { self.moe_route(m, x) };
        let top = top.to_kind(Kind::Int64).contiguous();
        let wts = wts.to_kind(Kind::Float).contiguous();
        ih.transfer(wh, &top, &wts);
        (top, wts)
    }

    fn moe_route_logits(&self, m: &Moe, x: &Tensor) -> Tensor {
        let t = x.size()[0];
        if gemv_on() && t <= 64 {
            if let Some(p) = &m.g12 { return super::kern::g12::project(x, &m.gate, Some(p)); }
            let ch = super::kern::few_rows();
            let parts: Vec<Tensor> = (0..t).step_by(ch as usize).map(|r| super::kern::bf16_gemv(&x.narrow(0, r, ch.min(t - r)), &m.gate)).collect();
            if parts.len() == 1 { parts.into_iter().next().unwrap() } else { Tensor::cat(&parts, 0) }
        } else if let Some(y) = super::kern::bf16_gemm_f32(x, &m.gate) { y } else { x.to_kind(Kind::Float).matmul(&m.gate.to_kind(Kind::Float).tr()) }
    }

    fn moe_route(&self, m: &Moe, x: &Tensor) -> (Tensor, Tensor) {
        let c = &self.c;
        let t = x.size()[0];
        {
            // FP32 router logits: the BF16 GEMV in chunks of 16 rows up to 64 rows (no cuBLAS inside the decode / verify
            // graphs: every capture stream would get its own cuBLAS workspace), FP32 matmul for prefill chunks
            let logits = self.moe_route_logits(m, x);
            let pick = |bias: &Tensor| {
                if ops_fused() { return super::kern::route(&logits, bias, m.topk, c.route_scale); }
                let scores = logits.softplus().sqrt();
                let (_, top) = (&scores + bias.unsqueeze(0)).topk(m.topk, -1, true, true);
                let mut wts = scores.gather(1, &top, false);
                if m.topk > 1 { wts = &wts / (wts.sum_dim_intlist([-1].as_slice(), true, Kind::Float) + 1e-20); }
                (top, wts * c.route_scale)
            };
            if ops_fused() && vl_route_on() {
                if let (Some(v), Some(mask)) = (&m.bias_vl, vl_rows(0, t, true)) {
                    return super::kern::route_vl(&logits, &m.bias, v, &mask, m.topk, c.route_scale);
                }
            }
            let (top, wts) = pick(&m.bias);
            // image rows: routed with the VL bias (each row's routing is its own, so routing all rows twice and taking
            // the image rows from the second is the per-row choice)
            match (vl_rows(0, t, true), &m.bias_vl) {
                (Some(mk), Some(bv)) => {
                    let (tv, wv) = pick(bv);
                    let mk = mk.unsqueeze(-1);
                    (tv.where_self(&mk, &top), wv.where_self(&mk, &wts))
                }
                _ => (top, wts),
            }
        }
    }
    /// The shared expert of the rows x (this rank's intermediate slice; FP32 partial).
    fn moe_shared_q(&self, m: &Moe, x: &Tensor, q8: Option<(&Tensor, &Tensor)>) -> Tensor {
        let lim = self.c.swiglu_limit;
        let sm = &m.shared;
        if ops_fused() {
            let gu = q8.and_then(|(xq, xs)| sm.w13.mm_bf16_q(xq, xs)).unwrap_or_else(|| sm.w13.mm(x));
            let (hq, hs) = super::kern::swiglu_quant_fp8_b16(&gu, lim);
            return sm.w2.mm_f32_q(&hq, &hs).unwrap_or_else(|| sm.w2.mm_f32(&super::kern::swiglu_quant(&gu, lim)));
        }
        self.moe_shared(m, x)
    }
    fn moe_shared(&self, m: &Moe, x: &Tensor) -> Tensor {
        let lim = self.c.swiglu_limit;
        let sm = &m.shared;
        if ops_fused() { let gu = sm.w13.mm_f32(x); return sm.w2.mm_f32(&super::kern::swiglu_quant(&gu, lim)); }
        let gu = sm.w13.mm(x).to_kind(Kind::Float);
        let il = gu.size()[1] / 2;
        let (gate, up) = (gu.narrow(1, 0, il), gu.narrow(1, il, il));
        let (gate, up) = if lim > 0.0 { (gate.clamp_max(lim), up.clamp(-lim, lim)) } else { (gate, up) };
        let hmid = bf16(gate.silu() * up);
        sm.w2.mm_f32(&hmid)
    }
    /// `moe` of the rows of several MoE groups (row ranges in order) with one routed-expert call: each group's router
    /// and shared expert exactly as `moe` of its rows alone runs them (the router's FP32 GEMM is not row-invariant),
    /// the routed experts once over all rows (each row's output is its own; their weights read once for all groups).
    /// `ready(g)`: makes group g's rows of x available (waits for their gathers); each group's router runs as soon as
    /// its rows are there (the later groups' gathers under it).
    pub(super) fn moe_groups(&self, m: &Moe, x: &Tensor, groups: &[(i64, i64)], ready: &mut dyn FnMut(usize), next_layer: usize) -> Tensor {
        let ex = &m.experts;
        let cached = self.expert_cache.is_some() && m.layer_id.is_some();
        if groups.len() == 1 || parity() || (!cached && ex.packed.is_none()) {
            for g in 0..groups.len() { ready(g); }
            if groups.len() == 1 { return self.moe(m, x); }
            let ys: Vec<Tensor> = groups.iter().map(|&(a, n)| self.moe(m, &x.narrow(0, a, n))).collect();
            return Tensor::cat(&ys, 0);
        }
        let r: Vec<(Tensor, Tensor)> = groups.iter().enumerate().map(|(g, &(a, n))| { ready(g); prof("moe.route", || self.moe_route(m, &x.narrow(0, a, n))) }).collect();
        let top = Tensor::cat(&r.iter().map(|v| v.0.shallow_clone()).collect::<Vec<_>>(), 0);
        let wts = Tensor::cat(&r.iter().map(|v| v.1.shallow_clone()).collect::<Vec<_>>(), 0);
        let y = if let (Some(cache), Some(lid)) = (&self.expert_cache, m.layer_id) {
            let pf_next = FfnQ8::prefill_pf_next();
            let topv: Vec<i64> = Vec::<i64>::try_from(top.to_device(Device::Cpu).view(-1)).unwrap();
            let il = self.sp.i1 - self.sp.i0;
            // Kick off NVMe cold-expert reads BEFORE shared experts & act_quant run on GPU!
            let split_res = cache.begin_layer_split(lid, &topv);
            let ys = if ops_fused() && gemv_on() && moe_mx_on() && groups.iter().all(|g| g.1 > 64) { prof("moe.shared", || self.moe_shared(m, x)) }
                     else { Tensor::cat(&groups.iter().map(|&(a, n)| prof("moe.shared", || self.moe_shared(m, &x.narrow(0, a, n)))).collect::<Vec<_>>(), 0) };
            let (xq, xs) = super::kern::act_quant_fp8(x);
            match split_res {
                (Some((slot_hot, sp_state)), _) if ordered_split() => {
                    let y = ordered_moe(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_hot, cache.slot_dev(lid), il, self.c.n_experts, &ys,
                                        None, || cache.finish_layer_split(sp_state, next_layer, 0));
                    cache.prefetch_layer_missing(next_layer, pf_next);
                    y
                }
                (Some((slot_hot, sp_state)), _) => {
                    let y_hot = prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_hot, il, self.c.n_experts, Some(&ys)));
                    let slot_cold = prof("moe.excache", || cache.finish_layer_split(sp_state, next_layer, 0));
                    let y = prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_cold, il, self.c.n_experts, Some(&y_hot)));
                    cache.prefetch_layer_missing(next_layer, pf_next);
                    y
                }
                (_, Some(slot_dev)) => {
                    cache.prefetch_layer_missing(next_layer, pf_next);
                    prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_dev, il, self.c.n_experts, Some(&ys)))
                }
                _ => unreachable!(),
            }
        } else {
            // the shared expert over all rows at once when every group would take the many-row FP8 GEMM (one kernel for any
            // M > 64, each output row computed alone; act_quant / swiglu_quant per row): the same values per group
            let ys = if ops_fused() && gemv_on() && moe_mx_on() && groups.iter().all(|g| g.1 > 64) { prof("moe.shared", || self.moe_shared(m, x)) }
                     else { Tensor::cat(&groups.iter().map(|&(a, n)| prof("moe.shared", || self.moe_shared(m, &x.narrow(0, a, n)))).collect::<Vec<_>>(), 0) };
            let p = ex.packed.as_ref().unwrap();
            let w = [&p[0], &p[1], &p[2], &p[3], &p[4], &p[5]];
            prof("moe.experts", || if moe_mx_on() { super::kern::moe_mx(x, &top, &wts, w, Some(&ys)) }
                                   else { super::kern::moe(&super::kern::act_quant(x), &top, &wts, w, Some(&ys)) })
        };
        ar_bf16(y)
    }
    pub(super) fn moe(&self, m: &Moe, x: &Tensor) -> Tensor { self.moe_with_q8(m, x, None) }
    pub(super) fn moe_with_q8(&self, m: &Moe, x: &Tensor, q8: Option<&(Tensor, Tensor)>) -> Tensor {
        self.moe_rows(m, x, q8, false, None)
    }

    /// Keep routing, shared expert, normalization, clamp, and rank
    /// reduction at their original shape. Only the final row's routed
    /// pairs have any consumer after CED replay. No cache, KV or draft
    /// tensor refers to the skipped rows of this layer's FFN output.
    fn ced_final_moe(&self, m: &Moe, x: &Tensor) -> Tensor {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("DS41_CED_LAST").as_deref() {
            Ok("1") => 1, Ok("check") => 2, Ok("all") => 3, Ok("verify") => 4, _ => 0,
        });
        let t = x.size()[0];
        let rows = (65..=128).contains(&t) && t > super::kern::wide_rows()
            || mode >= 3 && (2..=128).contains(&t);
        let eligible = mode != 0 && rows
            && m.topk == 6 && self.c.n_experts == 384 && self.c.dim == 5120
            && !parity() && moe_mx_on() && ops_fused()
            && !crate::ablate::capturing() && dump_layers().is_empty()
            && std::env::var_os("DS41_EXPERT_TRACE_DUMP").is_none()
            && std::env::var("DS41_MOE_STATS").as_deref() != Ok("1")
            && if self.expert_cache.is_some() { m.layer_id.is_some() && ordered_split() } else { m.experts.packed.is_some() };
        if !eligible { return self.moe(m, x); }
        let y = self.moe_rows(m, x, None, true, None);
        if mode == 2 || mode == 4 {
            // Diagnostic only. Running a second FFN also changes cache heat.
            let reference = self.moe(m, x);
            assert_eq!(reference.kind(), y.kind());
            assert_eq!(reference.size(), y.size());
            let n = self.c.dim as usize;
            let bytes = n * y.kind().elt_size_in_bytes();
            let mut old = vec![0; bytes];
            let mut new = vec![0xff; bytes];
            reference.narrow(0, t - 1, 1).copy_data_u8(&mut old, bytes);
            y.narrow(0, t - 1, 1).copy_data_u8(&mut new, bytes);
            let diff = old.iter().zip(new).filter(|(a,b)| **a != *b).count();
            assert_eq!(diff, 0, "CED last row at {t} rows");
            eprintln!("[ds41-ced] checked last at {t} rows {bytes} bytes");
        }
        y
    }

    fn window_packet(&self, lid: usize, pre: &Tensor, top: &Tensor) -> Option<super::window_scan::Packet> {
        let next = &self.layers[lid + 1];
        let logits = if let Some(q) = self.ahead.as_ref().filter(|a| a.prior(lid).is_none()).and_then(|a|
            a.logits(lid, pre, &next.ffn_norm, self.c.norm_eps)) {
            q
        } else {
            let x = rmsn(pre, &next.ffn_norm, self.c.norm_eps);
            self.moe_route_logits(&next.moe, &x)
        };
        super::window_scan::Packet::collect(top, &logits, &next.moe.bias, lid + 2 == self.layers.len())
    }

    fn moe_rows(&self, m: &Moe, x: &Tensor, q8: Option<&(Tensor, Tensor)>, last_only: bool,
                scan_pre: Option<&Tensor>) -> Tensor {
        let c = &self.c;
        let t = x.size()[0];
        let route = || {
            let (ids, weights) = self.moe_route(m, x);
            if last_only {
                // Preserve the original shape, GEMV/GEMM dispatch and
                // accumulation order. Both grouping kernels skip the same
                // sentinel and both combiners ignore negative pair slots.
                assert!(t > 1 && m.topk == 6 && ids.size() == [t, 6]);
                let _ = ids.narrow(0, 0, t - 1).fill_(-1i64);
            }
            (ids, weights)
        };
        let lim = c.swiglu_limit;
        let ex = &m.experts;
        if let (Some(cache), Some(lid)) = (&self.expert_cache, m.layer_id) {
            let (top, wts) = prof("moe.route", route);
            // Optional rank-0 trace dump for offline cross-layer MLP predictor training (`DS41_EXPERT_TRACE_DUMP=<path>`)
            if self.sp.rank == 0 {
                if let Ok(tpath) = std::env::var("DS41_EXPERT_TRACE_DUMP") {
                    if !tpath.is_empty() && t > 1 {
                        use std::io::Write;
                        static DUMP_TOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        let cap: usize = std::env::var("DS41_EXPERT_TRACE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(6000);
                        let cur = DUMP_TOK.load(std::sync::atomic::Ordering::Relaxed);
                        if cur < cap * self.layers.len() {
                            let take = (t as usize).min(1024);
                            let x_cpu = x.narrow(0, 0, take as i64).to_kind(Kind::BFloat16).to_device(Device::Cpu).contiguous();
                            let top_cpu: Vec<i64> = Vec::<i64>::try_from(top.narrow(0, 0, take as i64).to_device(Device::Cpu).view(-1)).unwrap();
                            let wts_cpu: Vec<f32> = Vec::<f32>::try_from(wts.narrow(0, 0, take as i64).to_device(Device::Cpu).view(-1)).unwrap();
                            let s1_cpu: Vec<i64> = if lid + 1 < self.layers.len() {
                                let (pt, _) = self.moe_route(&self.layers[lid + 1].moe, &x.narrow(0, 0, take as i64));
                                Vec::<i64>::try_from(pt.to_device(Device::Cpu).view(-1)).unwrap()
                            } else {
                                vec![0i64; take * self.c.n_active as usize]
                            };
                            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&tpath) {
                                let hdr: [u32; 4] = [lid as u32, take as u32, self.c.dim as u32, self.c.n_active as u32];
                                let _ = f.write_all(unsafe { std::slice::from_raw_parts(hdr.as_ptr() as *const u8, 16) });
                                let xb = unsafe { std::slice::from_raw_parts(x_cpu.data_ptr() as *const u8, take * self.c.dim as usize * 2) };
                                let _ = f.write_all(xb);
                                let top16: Vec<u16> = top_cpu.iter().map(|&v| v as u16).collect();
                                let _ = f.write_all(unsafe { std::slice::from_raw_parts(top16.as_ptr() as *const u8, top16.len() * 2) });
                                let _ = f.write_all(unsafe { std::slice::from_raw_parts(wts_cpu.as_ptr() as *const u8, wts_cpu.len() * 4) });
                                let s1_16: Vec<u16> = s1_cpu.iter().map(|&v| v as u16).collect();
                                let _ = f.write_all(unsafe { std::slice::from_raw_parts(s1_16.as_ptr() as *const u8, s1_16.len() * 2) });
                                DUMP_TOK.fetch_add(take, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            let il = self.sp.i1 - self.sp.i0;
            let y = if t > 32 {
                let pf_next = FfnQ8::prefill_pf_next();
                let demand = if last_only { top.narrow(0, t - 1, 1) } else { top.shallow_clone() };
                // Supply the exact presence bitmap and advisory margins in the same download.
                let mut packet = scan_pre.and_then(|pre| self.window_packet(lid, pre, &top));
                let split_res = if let Some(p) = packet.as_mut() {
                    cache.begin_window(lid, p, demand.numel())
                } else {
                    let topv: Vec<i64> = Vec::<i64>::try_from(demand.to_device(Device::Cpu).view(-1)).unwrap();
                    cache.begin_layer_split(lid, &topv)
                };
                let ys = prof("moe.shared", || self.moe_shared(m, x));
                let (xq, xs) = super::kern::act_quant_fp8(x);
                match split_res {
                    (Some((slot_hot, sp_state)), _) if ordered_split() => {
                        let y = if let Some(size) = cache.wave_size(&sp_state, t, il, m.topk) {
                            super::kern::window_waves(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_hot, il, &ys, |submit| {
                                cache.finish_window_split(sp_state, lid + 1, pf_next, packet.as_mut(), Some((size, submit)));
                            })
                        } else {
                            ordered_moe(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_hot, cache.slot_dev(lid), il, c.n_experts, &ys,
                                            None, || cache.finish_window_split(sp_state, lid + 1, pf_next, packet.as_mut(), None))
                        };
                        cache.prefetch_window(lid + 1, pf_next, packet.as_ref());
                        y
                    }
                    (Some((slot_hot, sp_state)), _) => {
                        let y_hot = prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_hot, il, c.n_experts, Some(&ys)));
                        let slot_cold = prof("moe.excache", || cache.finish_window_split(sp_state, lid + 1, pf_next, packet.as_mut(), None));
                        let y = prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_cold, il, c.n_experts, Some(&y_hot)));
                        cache.prefetch_window(lid + 1, pf_next, packet.as_ref());
                        y
                    }
                    (_, Some(slot_dev)) => {
                        cache.prefetch_window(lid + 1, pf_next, packet.as_ref());
                        prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_dev, il, c.n_experts, Some(&ys)))
                    }
                    _ => unreachable!(),
                }
            } else {
                let pred_opt = (lid + 1 < self.layers.len() && super::expert_cache::prefetch_s1_on())
                    .then(|| self.moe_route(&self.layers[lid + 1].moe, x));
                let ys = prof("moe.shared", || self.moe_shared(m, x));
                let (xq, xs) = super::kern::act_quant_fp8(x);
                // Negative ids never enter host indexing, frequency counts
                // or prefetch. The terminal layer has no successor.
                let (demand, weights) = if last_only {
                    assert!(pred_opt.is_none());
                    (top.narrow(0, t - 1, 1), wts.narrow(0, t - 1, 1))
                } else {
                    (top.shallow_clone(), wts.shallow_clone())
                };
                let topv: Vec<i64> = Vec::<i64>::try_from(demand.to_device(Device::Cpu).view(-1)).unwrap();
                let predv: Option<(Vec<i64>, Vec<f32>)> = pred_opt.map(|(pt, pw)| {
                    (
                        Vec::<i64>::try_from(pt.to_device(Device::Cpu).view(-1)).unwrap(),
                        Vec::<f32>::try_from(pw.to_device(Device::Cpu).view(-1)).unwrap(),
                    )
                });
                let next_pred = predv.as_ref().map(|(pv, pw)| (lid + 1, pv.as_slice(), super::ahead::Ranking::Weights(pw.as_slice()), t));
                let wtsv: Vec<f32> = Vec::<f32>::try_from(weights.to_kind(Kind::Float).to_device(Device::Cpu).view(-1)).unwrap();
                let slot_dev = prof("moe.excache", || cache.ensure_layer(lid, &topv, Some(&wtsv), next_pred, None));
                if moe_ar_b16_on() && !DEFER_AR.with(|d| d.get()) && t <= 64 {
                    return prof("moe.experts", || moe_slot_ar(&self.sp.world, &xq, &xs, &top, &wts, cache.pool_ptrs(), slot_dev, il, c.n_experts, Some(&ys)));
                }
                prof("moe.experts", || super::kern::moe_mx_q_slot(&xq, &xs, &top, &wts, cache.pool_ptrs(), slot_dev, il, c.n_experts, Some(&ys)))
            };
            return ar_bf16(y);
        }
        // shared expert, this rank's intermediate slice
        let sm = &m.shared;
        // decode / verify: the shared expert on a parallel stream beside the router and routed experts.
        // Quantize x ONCE before forking so shared w13 and routed up_mx reuse the exact same (xq, xs),
        // and emit (hq, hs) directly from swiglu_quant_fp8 into shared w2 (eliminates 2x act_quant_fp8/layer).
        if let (true, false, Some(p)) = (t <= super::kern::wide_rows() && ops_fused() && moe_mx_on() && shared_par(), parity(), ex.packed.as_ref()) {
            let w = [&p[0], &p[1], &p[2], &p[3], &p[4], &p[5]];
            let owned_q8 = q8.is_none().then(|| super::kern::act_quant_fp8(x));
            let (xq, xs) = match (q8, &owned_q8) {
                (Some((q, s)), _) => (q, s),
                (None, Some((q, s))) => (q, s),
                _ => unreachable!(),
            };
            let shared_fused = || {
                let gu = sm.w13.mm_bf16_q(xq, xs).unwrap_or_else(|| sm.w13.mm(x));
                let (hq, hs) = super::kern::swiglu_quant_fp8_b16(&gu, lim);
                sm.w2.mm_f32_q(&hq, &hs).unwrap_or_else(|| sm.w2.mm_f32(&super::kern::swiglu_quant(&gu, lim)))
            };
            static B16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_b16 = *B16.get_or_init(|| std::env::var("DS41_MOE_AR_B16").map_or(true, |v| v != "0"));
            if use_b16 && !DEFER_AR.with(|d| d.get()) && t <= 64 {
                let yb = prof("moe.experts", || super::kern::moe_mx_par_q_b16(xq, xs, route, w, shared_fused));
                if self.sp.world <= 1 { return yb; }
                if let Some(out) = ar_b16_wire(&yb) { return out; }
                return ar_bf16(yb.to_kind(Kind::Float).contiguous());
            }
            let y = prof("moe.experts", || super::kern::moe_mx_par_q(xq, xs, route, w, shared_fused));
            return ar_bf16(y);
        }
        let (top, wts) = prof("moe.route", route);
        let ys = prof("moe.shared", || self.moe_shared(m, x));
        if let (false, Some(p)) = (parity(), ex.packed.as_ref()) {
            let w = [&p[0], &p[1], &p[2], &p[3], &p[4], &p[5]];
            let y = prof("moe.experts", || if moe_mx_on() { super::kern::moe_mx(x, &top, &wts, w, Some(&ys)) }
                                          else { super::kern::moe(&super::kern::act_quant(x), &top, &wts, w, Some(&ys)) });
            return ar_bf16(y);
        }
        let mut y = Tensor::zeros([t, c.dim], (Kind::Float, self.dev));
        let topv: Vec<i64> = Vec::<i64>::try_from(top.to_device(Device::Cpu).view(-1)).unwrap();
        let mut by_e: HashMap<i64, Vec<i64>> = HashMap::new();
        for (i, &e) in topv.iter().enumerate() { by_e.entry(e).or_default().push(i as i64); }
        let mut es: Vec<_> = by_e.into_iter().collect();
        es.sort_by_key(|(e, _)| *e);
        for (e, flat) in es {
            let flat_t = Tensor::from_slice(&flat).to_device(self.dev);
            let rows = flat_t.floor_divide_scalar(m.topk);
            let xs = x.index_select(0, &rows);
            let we = wts.view(-1).index_select(0, &flat_t).unsqueeze(-1);
            let a = super::kern::act_quant(&xs);
            let fast = gemv_on() && xs.size()[0] <= 8;
            let (gate, up) = if fast {
                (bf16(super::kern::mxfp4_gemv(&a, &ex.w1.get(e), &ex.w1s.get(e))).to_kind(Kind::Float),
                 bf16(super::kern::mxfp4_gemv(&a, &ex.w3.get(e), &ex.w3s.get(e))).to_kind(Kind::Float))
            } else {
                let af = a.to_kind(Kind::Float);
                (bf16(af.matmul(&dequant_mxfp4(&ex.w1.get(e), &ex.w1s.get(e), &self.fp4, Kind::Float).tr())).to_kind(Kind::Float),
                 bf16(af.matmul(&dequant_mxfp4(&ex.w3.get(e), &ex.w3s.get(e), &self.fp4, Kind::Float).tr())).to_kind(Kind::Float))
            };
            let (gate, up) = if lim > 0.0 { (gate.clamp_max(lim), up.clamp(-lim, lim)) } else { (gate, up) };
            let hq = super::kern::act_quant(&bf16(gate.silu() * up * we));
            // FP32 partial over this rank's slice of the intermediate dimension
            let out = if fast { super::kern::mxfp4_gemv(&hq, &ex.w2.get(e), &ex.w2s.get(e)) }
                      else { hq.to_kind(Kind::Float).matmul(&dequant_mxfp4(&ex.w2.get(e), &ex.w2s.get(e), &self.fp4, Kind::Float).tr()) };
            let out = if parity() { bf16(out).to_kind(Kind::Float) } else { out };
            y = y.index_add(0, &rows, &out);
        }
        let ys = if parity() { bf16(ys).to_kind(Kind::Float) } else { ys };
        let y = (y + ys).contiguous();
        ar_bf16(y)
    }
}

thread_local! {
    /// DS41_PROFILE=1: per-section wall time (ms, the device synchronized around each section), see `prof`.
    pub static PROF: std::cell::RefCell<Vec<(&'static str, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub fn profiling() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_PROFILE").as_deref() == Ok("1")) }
/// Runs `f`, adding its time to section `name` when profiling.
pub fn prof<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    // DS41_NVTX=1: each section an NVTX range instead (no synchronization; nsys attributes the kernels)
    static NV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NV.get_or_init(|| std::env::var("DS41_NVTX").as_deref() == Ok("1")) {
        extern "C" { fn rs_nvtx_push(n: *const std::ffi::c_char); fn rs_nvtx_pop(); }
        let c = std::ffi::CString::new(name).unwrap();
        unsafe { rs_nvtx_push(c.as_ptr()) };
        let r = f();
        unsafe { rs_nvtx_pop() };
        return r;
    }
    if !profiling() || crate::tp::graph::capturing() { return f(); }
    crate::rtorch::Cuda::synchronize(0);
    let t = std::time::Instant::now();
    let r = f();
    crate::rtorch::Cuda::synchronize(0);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    PROF.with(|p| { let mut p = p.borrow_mut(); match p.iter_mut().find(|e| e.0 == name) { Some(e) => e.1 += ms, None => p.push((name, ms)) } });
    r
}
/// Takes the accumulated profile.
pub fn take_prof() -> Vec<(&'static str, f64)> { PROF.with(|p| std::mem::take(&mut *p.borrow_mut())) }

thread_local! {
    /// DS41_DUMP_LAYERS=l0,l1,..: the residual stream [T, hc, dim] after those layers, kept for `ds41-golden`.
    pub static DUMP: std::cell::RefCell<Vec<(usize, Tensor)>> = const { std::cell::RefCell::new(Vec::new()) };
}
fn dump_layers() -> &'static [usize] {
    static L: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::env::var("DS41_DUMP_LAYERS").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default())
}

impl Seq {
    /// n positions run through every layer (row graphs): the decoder keeps up when it had, the CED tail is stale.
    pub(super) fn advance(&mut self, n: i64) {
        if self.dec_pos == self.pos { self.dec_pos += n; }
        self.pos += n;
        self.ced_tail = None;
        self.ced_cnt = None;
    }
}

/// What layers of one chunk hand down: the latest top-k indices and the decoder's candidate blocks.
#[derive(Default)]
pub struct Shared {
    pub(super) topk: Option<Tensor>, pub(super) candidates: Option<Tensor>,
    /// Some((first row, rows)): `candidates` holds only this rank's rows of the chunk (the split candidate source)
    pub(super) cand_rows: Option<(i64, i64)>,
    /// SWA bounded replay: window keys before this position are not attended; the KV source does not compress again
    pub(super) win_lo: i64, pub(super) skip_compress: bool,
    /// this sequence's rows of the indexer inputs computed for the whole batch (index_q), taken by the next indexer
    pub(super) index_q: Option<(Tensor, Tensor)>,
    /// likewise the compressor's projection (comp_proj)
    pub(super) comp_in: Option<Tensor>,
}

/// Per-sequence temporary state held between `Model::forward_trees_local` and `Model::commit_tree`.
pub struct TreeState {
    pub tree: super::tree::VerifyTree,
    pub start: i64,
    pub win_kv: Vec<Tensor>,
    pub graph_loc: Option<(Vec<usize>, i64, i64)>,
    pub kv1: HashMap<usize, (Tensor, Tensor)>,
    #[allow(clippy::type_complexity)]
    pub kv2: HashMap<usize, (Tensor, Tensor, Vec<usize>, Tensor, Tensor, (Tensor, Tensor))>,
    pub tail_map: HashMap<usize, Vec<Vec<usize>>>,
    pub tail_cnt: HashMap<usize, i64>,
    pub idx_maps: HashMap<usize, (Tensor, Tensor, Tensor)>,
}

/// DS41_INDEX_CAND (default on; 0: score every key, then mask): later index layers score their candidate keys only.
fn index_cand_on() -> bool {
    static CAND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CAND.get_or_init(|| std::env::var("DS41_INDEX_CAND").map_or(true, |v| v != "0"))
}

/// Level one of the hierarchical indexer (model.py select_candidate_blocks): keep the `topk_blocks` best blocks of
/// `block` positions per query (block score = its best position; the query's newest block always kept).
fn select_candidate_blocks(score: &Tensor, lens: &Tensor, topk_blocks: i64, block: i64) -> Tensor {
    select_candidate_from_max(&block_max(score, block), lens, topk_blocks, block, score.size()[1])
}
/// The block scores of select_candidate_blocks: the best position of each `block` positions (FP32; the tail block padded
/// with -inf).
fn block_max(score: &Tensor, block: i64) -> Tensor {
    let (t, width) = (score.size()[0], score.size()[1]);
    let pad = (block - width % block) % block;
    let s = score.to_kind(Kind::Float);
    let s = if pad > 0 { Tensor::cat(&[s, Tensor::full([t, pad], f64::NEG_INFINITY, (Kind::Float, score.device()))], 1) } else { s };
    s.view([t, (width + pad) / block, block]).amax([-1].as_slice(), false)
}
/// select_candidate_blocks from the block scores bs [T, nb] of a `width`-wide score row.
fn select_candidate_from_max(bs: &Tensor, lens: &Tensor, topk_blocks: i64, block: i64, width: i64) -> Tensor {
    let (t, nb) = (bs.size()[0], bs.size()[1]);
    let last = (lens - 1).floor_divide_scalar(block);
    let blocks = Tensor::arange(nb, (Kind::Int64, bs.device()));
    let bs = bs.masked_fill(&blocks.unsqueeze(0).eq_tensor(&last.unsqueeze(-1)), f64::INFINITY);
    let (vals, ids) = bs.topk(topk_blocks.min(nb), -1, true, false);
    let keep = Tensor::zeros([t, nb], (Kind::Bool, bs.device())).scatter(1, &ids, &vals.gt(f64::NEG_INFINITY));
    keep.repeat_interleave_self_int(block, 1, None).narrow(1, 0, width)
}

#[cfg(test)]
mod shared_tail_tests {
    use super::{shared_prefix, SpPart};

    fn parts(n: i64, w: usize, r: usize, step: i64) -> Vec<SpPart> {
        (0..n).step_by(step as usize).map(|a| {
            let size = step.min(n - a);
            let l = (size + w as i64 - 1) / w as i64;
            let lo = r as i64 * l;
            (a, size, l, lo, (size - lo).clamp(0, l))
        }).collect()
    }

    #[test]
    fn full_first_and_once_only() {
        for w in [2, 3] {
            for r in 0..w {
                for t in [4095, 4096, 4097, 8191, 8192, 8193, 12289, 32767, 32768, 32769] {
                    for step in [2049, 4096, 4097, 32768] {
                        let p = parts(t, w, r, step);
                        for want in [0, 1, 2, 3, 4, 8, 9, usize::MAX] {
                            let mid = shared_prefix(&p, t, w, r, want);
                            let expected = if (1..=8).contains(&want) && (4096..=32768).contains(&t) {
                                want.min(p.len()-1)
                            } else { 0 };
                            assert_eq!(p.len() - mid, expected);
                            assert!(mid >= 1);
                            let (a, b) = p.split_at(mid);
                            let covered: i64 = a.iter().map(|x| x.1).sum();
                            assert!(covered >= p[0].1);
                            assert!(b.iter().all(|x| x.0 >= p[0].1));
                            assert_eq!(covered + b.iter().map(|x| x.1).sum::<i64>(), t);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reject_invalid_plan() {
        let p = parts(8193, 3, 2, 4096);
        let old = |v: &[SpPart]| assert_eq!(shared_prefix(v, 8193, 3, 2, 2), v.len());
        old(&[]);
        old(&p[1..]);
        old(&p[..2]);
        old(&[p[0], p[2], p[1]]);
        for bad in [(4095,4096,1366,2732,1364), (4096,i64::MAX,1366,2732,1364),
                    (4096,4096,1367,2732,1364), (4096,4096,1366,2732,1365),
                    (4096,0,1366,2732,1364), (4096,4096,1366,0,1366)] {
            old(&[p[0], bad, p[2]]);
        }
        for (w, r) in [(0,0), (2,2), (1,0), (4,0)] {
            assert_eq!(shared_prefix(&p, 8193, w, r, 2), p.len());
        }
    }
}

#[cfg(test)]
mod pf_slice_tests {
    use super::{pf_slice_part0, reuse_qakv_fronts, SpPart};

    #[test]
    fn qakv_reuses_multiple_full_gemms_without_merging_replay_rows() {
        assert!(!reuse_qakv_fronts(&[]));
        for (w, count) in [(2, 16), (3, 8)] {
            for rank in 0..w {
                let n = 32768 / count;
                let l = (n + w - 1) / w;
                let lo = rank * l;
                let mut parts: Vec<_> = (0..count)
                    .map(|a| (a * n, n, l, lo, (n - lo).clamp(0, l)))
                    .collect();
                assert!(!reuse_qakv_fronts(&parts[..1]));
                assert!(reuse_qakv_fronts(&parts));
                for rows in [1, 64, 65, 96, 127, 128, 129] {
                    let n = rows * w - 1;
                    let lo = rank * rows;
                    *parts.last_mut().unwrap() =
                        (32768, n, rows, lo, (n - lo).clamp(0, rows));
                    assert_eq!(reuse_qakv_fronts(&parts), rows > 128);
                }
            }
        }
    }

    fn plan(n: i64, w: i64, rank: i64, req: usize) -> Vec<SpPart> {
        let l = (n + w - 1) / w;
        let lo = rank * l;
        pf_slice_part0((0, n, l, lo, (n - lo).clamp(0, l)), w, rank, req)
    }

    #[test]
    fn short_slices_disable_the_whole_split() {
        for w in [2, 3] {
            for s in [2, 4] {
                assert_eq!(plan(64 * w * s as i64, w, 0, s).len(), 1);
                assert_eq!(plan(65 * w * s as i64, w, 0, s).len(), s);
            }
            assert_eq!(plan(2048, w, 0, 0).len(), 1);
            assert_eq!(plan(2048, w, 0, 3).len(), 1);
        }
    }

    #[test]
    fn tp3_padding_only_in_last_slice() {
        let sizes = |s| plan(2048, 3, 2, s).iter().map(|p| p.1).collect::<Vec<_>>();
        assert_eq!(sizes(2), [1026, 1022]);
        assert_eq!(sizes(4), [510, 510, 510, 518]);
    }

    #[test]
    fn gather_restores_unsliced_rows_and_count_offsets() {
        for w in [2, 3] {
            for n in [129, 511, 647, 1024, 1294, 1295, 2048, 4070] {
                for req in [0, 2, 4] {
                    let plans: Vec<_> = (0..w).map(|r| plan(n, w, r, req)).collect();
                    let mut rows = Vec::new();
                    for (i, &(a, size, l, _, _)) in plans[0].iter().enumerate() {
                        assert_eq!(rows.len() as i64, a);
                        if i + 1 < plans[0].len() { assert_eq!(size, w * l); }
                        for rank in &plans {
                            let (b, m, k, lo, nr) = rank[i];
                            assert_eq!((b, m, k), (a, size, l));
                            rows.extend(b + lo..b + lo + nr);
                        }
                    }
                    assert_eq!(rows, (0..n).collect::<Vec<_>>());
                }
            }
        }
    }
}


#[test]
fn compact_windows_match_dense_snapshots() {
    let int = (Kind::Int64, Device::Cpu);
    for len in [1, 7, 127, 128, 129, 257, 8192] {
        let start=900;
        let dense=Tensor::arange_start(start, start+len, int);
        for have in [0,1,60,128] {
            let old=Tensor::arange_start(start-have,start,int);
            let points=[1,60,128,2601,len].map(|q| q.min(len));
            let positions: Vec<i64> = (start..start+len).filter(|&i| points.iter().any(|&p| i < start+p && i >= start+p-128)).collect();
            let compact=Tensor::from_slice(&positions);
            for n in points {
                let prev=(have>0).then_some(&old);
                let want: Vec<_> = ((start-have).max(start+n-128)..start+n).collect();
                for (x, rows) in [(&dense,&[][..]),(&compact,positions.as_slice())] {
                    let win=ced_window(x,rows,prev,start,start+n,128);
                    assert_eq!(Vec::<i64>::try_from(win).unwrap(),want);
                }
            }
        }
    }
}


#[test]
fn ced_count_padding_at_capacity() {
    let cap = 1 << 20;
    let cnt = Tensor::arange_start(0, cap, (Kind::Int, Device::Cpu));
    for (at, nr, l) in [(cap - 1364, 1364, 1366), (cap - 7, 7, 7), (cap + 1, 0, 1), (cap - 9, 8, 8), (cap - 8, 8, 8)] {
        let got = ced_send_counts(&cnt, at, nr, l);
        let mut want = (at..at + nr).map(|v| v as i32).collect::<Vec<_>>();
        want.resize(((l + 3) / 4 * 4) as usize, 0);
        assert_eq!(Vec::<i32>::try_from(got).unwrap(), want);
    }
}
