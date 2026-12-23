//! FFI to the Qwen CUDA kernels (shim/qwen_*.cu). All launches go to torch's current stream; the kernels run the
//! instantiation of the loaded model (set_variant, from cfg::load).
use std::ffi::c_void;
use crate::rtorch::Tensor;

type St = *mut c_void;
extern "C" {
    fn rs_current_stream() -> St;
    fn qwen_exl3_had_in(x: *const c_void, x_f32: i32, ldx: i64, suh: *const c_void, xh: *mut c_void, m: i32, k: i32, st: St) -> i32;
    fn qwen_exl3_gemv(xh: *const c_void, tr: *const c_void, part: *mut c_void, m: i32, k: i32, n: i32, bits: i32, s: i32, st: St) -> i32;
    fn qwen_exl3_finish(part: *const c_void, s: i32, svh: *const c_void, y: *mut c_void, y_f32: i32, ldy: i64, m: i32, n: i32, st: St) -> i32;
    fn qwen_qsa_select(qi: *const c_void, pooled: *const c_void, r: i32, pos0: *const c_void, scores: *mut c_void, ld: i32, sel: *mut c_void, cnt: *mut c_void, sel_ld: i32, st: St) -> i32;
    fn qwen_exl3_reconstruct(tr: *const c_void, w: *mut c_void, k: i32, n: i32, bits: i32, st: St) -> i32;
    fn qwen_exl3_fold(tr: *const c_void, suh: *const c_void, svh: *const c_void, k: i32, n: i32, bits: i32, out: *mut c_void, ldo: i64, st: St) -> i32;
    fn rs_lt_mm16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, fp32: i32, algorithm: i32) -> i32;
    fn qwen_qsa_attn(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                     kc: *const c_void, ksc: *const c_void, vc: *const c_void, vsc: *const c_void, gate: *const c_void,
                     part_ml: *mut c_void, part_acc: *mut c_void, splits: i32, out: *mut c_void, st: St) -> i32;
    fn qwen_moe_route(logits: *const c_void, r: i32, idx: *mut c_void, w: *mut c_void, st: St) -> i32;
    fn qwen_moe_ws_bytes(r: i32, s: i32) -> usize;
    fn qwen_moe_experts(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, tab: *const c_void,
                        add: *const c_void, out: *mut c_void, ws: *mut c_void, s: i32, kmask: i32, st: St) -> i32;
    fn qwen_hc_ws_bytes(r: i32) -> usize;
    fn qwen_f16_ws_bytes(m: i32, n: i32, k: i32) -> usize;
    fn qwen_hc_norm(x: *const c_void, r: i32, w1: *const c_void, n: *mut c_void, st: St) -> i32;
    fn qwen_hc_mid2(d: *const c_void, ldd: i32, t: *mut c_void, post: *mut c_void, r: i32, inject: i32, st: St) -> i32;
    fn qwen_hc_mix2(g: *const c_void, n: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32;
    fn qwen_f16_gemv(x: *const c_void, ldx: i64, m: i32, w: *const c_void, k: i32, n: i32, y: *mut c_void, ldy: i64, ws: *mut c_void, st: St) -> i32;
    fn qwen_hc_mix(x: *const c_void, r: i32, w1: *const c_void, w: *const c_void, inject: i32, up: *const c_void,
                   mixed: *mut c_void, post: *mut c_void, ws: *mut c_void, st: St) -> i32;
    fn qwen_hc_apply(x: *mut c_void, post: *const c_void, y: *const c_void, r: i32, st: St) -> i32;
    fn qwen_ple_decode(packed: *const c_void, words: i32, bits: i32, head_bias: *const c_void, emb: *mut c_void, r: i32, st: St) -> i32;
    fn qwen_ple_apply(x: *mut c_void, key: *const c_void, value: *const c_void, nk1: *const c_void, nq1: *const c_void,
                      nc1: *const c_void, conv_w: *const c_void, win: *const c_void, gated: *mut c_void, nrm: *mut c_void, r: i32, st: St) -> i32;
    fn qwen_exl3_finish_h(part: *const c_void, svh: *const c_void, y: *mut c_void, ldy: i64, m: i32, n: i32, st: St) -> i32;
    fn qwen_q8_encode(w: *const c_void, n: i32, k: i32, q: *mut c_void, s: *mut c_void, st: St) -> i32;
    fn qwen_q8_ws_bytes(m: i32, n: i32, k: i32) -> usize;
    fn qwen_q8_gemv(x: *const c_void, ldx: i64, m: i32, q: *const c_void, s: *const c_void, k: i32, n: i32, y: *mut c_void, ldy: i64,
                    ws: *mut c_void, st: St) -> i32;
    fn qwen_hc_apply_norm_h(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, n: *mut c_void, scale: *mut c_void,
                            r: i32, st: St) -> i32;
    fn qwen_hc_norm_h(x: *const c_void, r: i32, w1: *const c_void, n: *mut c_void, scale: *mut c_void, st: St) -> i32;
    fn qwen_hc_mid2h(d: *const c_void, ldd: i32, t: *mut c_void, post: *mut c_void, r: i32, inject: i32, st: St) -> i32;
    fn qwen_hc_mix2h(g: *const c_void, x: *const c_void, scale: *const c_void, w1: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32;
    fn qwen_ple_commit(win: *mut c_void, nrm: *const c_void, n: i32, nd: *const c_void, st: St) -> i32;
    fn qwen_gdn_conv_segs(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                          w: *const c_void, y: *mut c_void, st: St) -> i32;
    fn qwen_gdn_conv_commit_segs(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                 nd: *const c_void, st: St) -> i32;
    fn qwen_gdn_recur_segs(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                           dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                           s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32;
    fn qwen_gdn_ws_bytes(r: i32) -> usize;
}

/// Row segments of a multi-sequence batch: (first row, rows) per sequence, with that sequence's state tensor.
pub struct Segs { r0: Vec<i32>, t: Vec<i32>, s: Vec<*mut c_void> }
impl Segs {
    pub fn new(rows: &[(i64, i64)], states: &[&Tensor]) -> Self {
        assert!(!rows.is_empty() && rows.len() <= 8 && rows.len() == states.len());
        Segs { r0: rows.iter().map(|r| r.0 as i32).collect(), t: rows.iter().map(|r| r.1 as i32).collect(),
               s: states.iter().map(|t| t.data_ptr()).collect() }
    }
    fn n(&self) -> i32 { self.r0.len() as i32 }
}

/// Select the kernels' model instantiation (shim/qwen_dims.cuh: 0 Qwen3.8, 1 Qwen4) for the whole process.
pub fn set_variant(v: i32) {
    extern "C" { fn qwen_set_variant(v: i32) -> i32; }
    assert_eq!(unsafe { qwen_set_variant(v) }, 0, "qwen kernel variant {v}");
}
/// KV cache element type of a QSA cache tensor: None = fp8 + scales (the original kernels), Some(1) bf16, Some(2) fp32, Some(3) fp16.
fn kv_wide(kc: &Tensor) -> Option<i32> {
    match kc.kind() { crate::rtorch::Kind::BFloat16 => Some(1), crate::rtorch::Kind::Float => Some(2), crate::rtorch::Kind::Half => Some(3), _ => None }
}
#[inline] fn st() -> St { unsafe { rs_current_stream() } }
#[inline] fn p(t: &Tensor) -> *mut c_void { t.data_ptr() }
#[inline] fn opt(t: Option<&Tensor>) -> *mut c_void { t.map_or(std::ptr::null_mut(), |t| t.data_ptr()) }
#[inline] fn ok(r: i32, what: &str) { assert_eq!(r, 0, "qwen kernel {what} failed ({r})"); }

pub fn exl3_had_in(x: &Tensor, suh: &Tensor, xh: &Tensor, m: i64, k: i64) {
    let f32 = (x.kind() == crate::rtorch::Kind::Float) as i32;
    ok(unsafe { qwen_exl3_had_in(p(x), f32, x.stride()[0], p(suh), p(xh), m as i32, k as i32, st()) }, "exl3_had_in");
}
pub fn exl3_gemv(xh: &Tensor, tr: &Tensor, part: &Tensor, m: i64, k: i64, n: i64, bits: i32, s: i32) {
    ok(unsafe { qwen_exl3_gemv(p(xh), p(tr), p(part), m as i32, k as i32, n as i32, bits, s, st()) }, "exl3_gemv");
}
pub fn exl3_finish(part: &Tensor, s: i32, svh: &Tensor, y: &Tensor, m: i64, n: i64) {
    let f32 = (y.kind() == crate::rtorch::Kind::Float) as i32;
    ok(unsafe { qwen_exl3_finish(p(part), s, p(svh), p(y), f32, y.stride()[0], m as i32, n as i32, st()) }, "exl3_finish");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep(qp: &Tensor, kp: &Tensor, vp: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor, qn: &Tensor, kn: &Tensor, iqn: &Tensor,
                q: &Tensor, gate: &Tensor, kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, qi: &Tensor, ring: &Tensor, yarn: i32,
                mtab: &Tensor, mctl: &Tensor) {
    extern "C" { fn qwen_qsa_prep_m(qp: *const c_void, kp: *const c_void, vp: *const c_void, ip: *const c_void, r: i32, pos0: *const c_void,
                                    qn: *const c_void, kn: *const c_void, iqn: *const c_void, q: *mut c_void, gate: *mut c_void,
                                    kc: *mut c_void, ksc: *mut c_void, vc: *mut c_void, vsc: *mut c_void, qi: *mut c_void, ring: *mut c_void,
                                    yarn: i32, mtab: *const c_void, mctl: *const c_void, st: St) -> i32; }
    if let Some(kvt) = kv_wide(kc) {
        extern "C" { fn qwen_qsa_prep_w(qp: *const c_void, kp: *const c_void, vp: *const c_void, ip: *const c_void, r: i32, pos0: *const c_void,
                                        qn: *const c_void, kn: *const c_void, iqn: *const c_void, q: *mut c_void, gate: *mut c_void,
                                        kc: *mut c_void, vc: *mut c_void, qi: *mut c_void, ring: *mut c_void,
                                        yarn: i32, mtab: *const c_void, mctl: *const c_void, kvt: i32, st: St) -> i32; }
        return ok(unsafe { qwen_qsa_prep_w(p(qp), p(kp), p(vp), p(ip), r as i32, p(pos0), p(qn), p(kn), p(iqn), p(q), p(gate),
                                           p(kc), p(vc), p(qi), p(ring), yarn, p(mtab), p(mctl), kvt, st()) }, "qsa_prep_w");
    }
    ok(unsafe { qwen_qsa_prep_m(p(qp), p(kp), p(vp), p(ip), r as i32, p(pos0), p(qn), p(kn), p(iqn), p(q), p(gate),
                                p(kc), p(ks), p(vc), p(vs), p(qi), p(ring), yarn, p(mtab), p(mctl), st()) }, "qsa_prep");
}
pub fn qsa_pool(ring: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor, ikn: &Tensor, pooled: &Tensor, yarn: i32, mtab: &Tensor, mctl: &Tensor) {
    extern "C" { fn qwen_qsa_pool_m(ring: *const c_void, ip: *const c_void, r: i32, pos0: *const c_void, ikn: *const c_void, pooled: *mut c_void,
                                    yarn: i32, mtab: *const c_void, mctl: *const c_void, st: St) -> i32; }
    ok(unsafe { qwen_qsa_pool_m(p(ring), p(ip), r as i32, p(pos0), p(ikn), p(pooled), yarn, p(mtab), p(mctl), st()) }, "qsa_pool");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_select(qi: &Tensor, pooled: &Tensor, r: i64, pos0: &Tensor, scores: &Tensor, ld: i64, sel: &Tensor, cnt: &Tensor, sel_ld: i64) {
    ok(unsafe { qwen_qsa_select(p(qi), p(pooled), r as i32, p(pos0), p(scores), ld as i32, p(sel), p(cnt), sel_ld as i32, st()) }, "qsa_select");
}
/// Effective weight W^T [N, K] fp16 of an EXL3 linear (both Hadamards and scales folded in).
pub fn exl3_fold(tr: &Tensor, suh: &Tensor, svh: &Tensor, k: i64, n: i64, bits: i32, out: &Tensor) {
    ok(unsafe { qwen_exl3_fold(p(tr), p(suh), p(svh), k as i32, n as i32, bits, p(out), out.stride()[0], st()) }, "exl3_fold");
}
/// y [M, N] fp32 = x [M, K] fp16 @ w^T (w [N, K] fp16), cuBLASLt (fp32 accumulation), its first heuristic algorithm.
pub fn lt_mm16(x: &Tensor, w: &Tensor, y: &Tensor) {
    let (m, k, n) = (x.size()[0], x.size()[1], w.size()[0]);
    ok(unsafe { rs_lt_mm16(p(x), p(w), p(y), m as i32, n as i32, k as i32, 1, 0) }, "lt_mm16");
}
/// Decode linear in one launch (had_in + gemv + finish, bitwise equal): x [M <= 64, K] fp32 -> y [M, N] fp32.
#[allow(clippy::too_many_arguments)]
pub fn exl3_linear(x: &Tensor, suh: &Tensor, tr: &Tensor, svh: &Tensor, part: &Tensor, y: &Tensor, cnt: &Tensor, m: i64, k: i64, n: i64, bits: i32, s: i32) {
    extern "C" { fn qwen_exl3_linear(x: *const c_void, ldx: i64, suh: *const c_void, tr: *const c_void, svh: *const c_void, part: *mut c_void, y: *mut c_void,
                                     ldy: i64, cnt: *mut c_void, m: i32, k: i32, n: i32, bits: i32, s: i32, st: St) -> i32; }
    ok(unsafe { qwen_exl3_linear(p(x), x.stride()[0], p(suh), p(tr), p(svh), p(part), p(y), y.stride()[0], p(cnt), m as i32, k as i32, n as i32, bits, s, st()) }, "exl3_linear");
}
pub fn exl3_reconstruct(tr: &Tensor, w: &Tensor, k: i64, n: i64, bits: i32) {
    ok(unsafe { qwen_exl3_reconstruct(p(tr), p(w), k as i32, n as i32, bits, st()) }, "exl3_reconstruct");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_attn(q: &Tensor, r: i64, pos0: &Tensor, sel: Option<(&Tensor, &Tensor, i64)>, kc: &Tensor, ks: &Tensor, vc: &Tensor,
                vs: &Tensor, gate: &Tensor, ml: &Tensor, acc: &Tensor, splits: i64, out: &Tensor) {
    let (sp, cp, ld) = sel.map_or((std::ptr::null_mut(), std::ptr::null_mut(), 0), |(s, c, l)| (p(s), p(c), l as i32));
    if let Some(kvt) = kv_wide(kc) {
        // prefill rows on a bf16 / fp16 cache: the tensor-core flash kernel (Qwen4)
        if let (true, true, Some((tq, tp))) = (r > 16, kvt != 2, attn_terms(kvt)) {
            extern "C" { fn qwen_qsa_attn_flb(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                                              kc: *const c_void, vc: *const c_void, gate: *const c_void, out: *mut c_void, tq: i32, tp: i32,
                                              kvt: i32, st: St) -> i32; }
            let rc = unsafe { qwen_qsa_attn_flb(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(vc), p(gate), p(out), tq, tp, kvt, st()) };
            if rc != -2 { return ok(rc, "qsa_attn_flb"); }
        }
        extern "C" { fn qwen_qsa_attn_w(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                                        kc: *const c_void, vc: *const c_void, gate: *const c_void, part_ml: *mut c_void, part_acc: *mut c_void,
                                        splits: i32, out: *mut c_void, kvt: i32, st: St) -> i32; }
        return ok(unsafe { qwen_qsa_attn_w(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(vc), p(gate), p(ml), p(acc), splits as i32, p(out), kvt, st()) },
                  "qsa_attn_w");
    }
    ok(unsafe { qwen_qsa_attn(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(ks), p(vc), p(vs), p(gate), p(ml), p(acc),
                              splits as i32, p(out), st()) }, "qsa_attn");
}
/// prefill QSA flash attention writing directly to `out_terms` BF16 planes [out_terms, R, HQ*D]
/// (bitwise qsa_attn_flb + bf16_split; returns false if not applicable so caller falls back to qsa_attn).
#[allow(clippy::too_many_arguments)]
pub fn qsa_attn_planes(q: &Tensor, r: i64, pos0: &Tensor, sel: Option<(&Tensor, &Tensor, i64)>, kc: &Tensor, vc: &Tensor,
                       gate: &Tensor, planes: &Tensor, out_terms: i32) -> bool {
    let Some(kvt) = kv_wide(kc) else { return false; };
    if r <= 16 || kvt == 2 || out_terms < 1 || out_terms > 2 { return false; }
    let Some((tq, tp)) = attn_terms(kvt) else { return false; };
    let (sp, cp, ld) = sel.map_or((std::ptr::null_mut(), std::ptr::null_mut(), 0), |(s, c, l)| (p(s), p(c), l as i32));
    extern "C" { fn qwen_qsa_attn_flb_p(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                                        kc: *const c_void, vc: *const c_void, gate: *const c_void, planes: *mut c_void, tq: i32, tp: i32,
                                        kvt: i32, out_terms: i32, st: St) -> i32; }
    let rc = unsafe { qwen_qsa_attn_flb_p(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(vc), p(gate), p(planes), tq, tp, kvt, out_terms, st()) };
    if rc == -2 { return false; }
    ok(rc, "qsa_attn_flb_p");
    true
}
pub fn moe_route(logits: &Tensor, r: i64, idx: &Tensor, w: &Tensor) {
    ok(unsafe { qwen_moe_route(p(logits), r as i32, p(idx), p(w), st()) }, "moe_route");
}
pub fn moe_ws_bytes(r: i64, s: i32) -> i64 { unsafe { qwen_moe_ws_bytes(r as i32, s) as i64 } }
#[allow(clippy::too_many_arguments)]
/// kmask: bit K set for every expert trellis width K in the layer (1 << 4: the uniform 4-bit kernels; anything else the mixed-K path,
/// which reads each expert's width from row 9 of `tab`).
pub fn moe_experts(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, tab: &Tensor, add: Option<&Tensor>, out: &Tensor, ws: &Tensor, s: i32, kmask: i32) {
    ok(unsafe { qwen_moe_experts(p(x), x.stride()[0], r as i32, p(idx), p(w), p(tab), opt(add), p(out), p(ws), s, kmask, st()) }, "moe_experts");
}
/// M12 (Qwen4 EXL3 experts): `moe_experts` with the shared expert's gate folded into the combine: out = routed sum +
/// sigmoid(gl[r, gcol]) * dd[r] (bitwise `moe_experts` with add = moe_gate_scale(gl, gcol, dd)).
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_gate(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, tab: &Tensor, gl: &Tensor, gcol: i64, dd: &Tensor, out: &Tensor, ws: &Tensor,
                        s: i32, kmask: i32) {
    extern "C" { fn qwen_moe_experts_gate(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, tab: *const c_void,
                                          gl: *const c_void, ldg: i64, gcol: i32, dd: *const c_void, ldd: i64, out: *mut c_void, ws: *mut c_void,
                                          s: i32, kmask: i32, st: St) -> i32; }
    assert!(gl.stride()[1] == 1 && dd.stride()[1] == 1 && out.is_contiguous(), "moe_experts_gate: row-contiguous operands");
    ok(unsafe { qwen_moe_experts_gate(p(x), x.stride()[0], r as i32, p(idx), p(w), p(tab), p(gl), gl.stride()[0], gcol as i32, p(dd), dd.stride()[0],
                                      p(out), p(ws), s, kmask, st()) }, "moe_experts_gate");
}
pub fn hc_ws_bytes(r: i64) -> i64 { unsafe { qwen_hc_ws_bytes(r as i32) as i64 } }
#[allow(clippy::too_many_arguments)]
pub fn hc_mix(x: &Tensor, r: i64, w1: &Tensor, w: &Tensor, inject: bool, up: &Tensor, mixed: &Tensor, post: Option<&Tensor>, ws: &Tensor) {
    ok(unsafe { qwen_hc_mix(p(x), r as i32, p(w1), p(w), inject as i32, p(up), p(mixed), opt(post), p(ws), st()) }, "hc_mix");
}
pub fn hc_apply(x: &Tensor, post: &Tensor, y: &Tensor, r: i64) {
    ok(unsafe { qwen_hc_apply(p(x), p(post), p(y), r as i32, st()) }, "hc_apply");
}
pub fn ple_decode(packed: &Tensor, words: i64, bits: i32, head_bias: &Tensor, emb: &Tensor, r: i64) {
    ok(unsafe { qwen_ple_decode(p(packed), words as i32, bits, p(head_bias), p(emb), r as i32, st()) }, "ple_decode");
}
#[allow(clippy::too_many_arguments)]
pub fn ple_apply(x: &Tensor, key: &Tensor, value: &Tensor, nk1: &Tensor, nq1: &Tensor, nc1: &Tensor, conv: &Tensor, win: &Tensor,
                 gated: &Tensor, nrm: &Tensor, r: i64) {
    ok(unsafe { qwen_ple_apply(p(x), p(key), p(value), p(nk1), p(nq1), p(nc1), p(conv), p(win), p(gated), p(nrm), r as i32, st()) }, "ple_apply");
}
pub fn ple_commit(win: &Tensor, nrm: &Tensor, n: i64, nd: Option<&Tensor>) {
    ok(unsafe { qwen_ple_commit(p(win), p(nrm), n as i32, opt(nd), st()) }, "ple_commit");
}
pub fn gdn_conv_segs(x: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor) {
    ok(unsafe { qwen_gdn_conv_segs(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y), st()) }, "gdn_conv_segs");
}
pub fn gdn_conv_commit_segs(x: &Tensor, sg: &Segs, nd: Option<&Tensor>) {
    ok(unsafe { qwen_gdn_conv_commit_segs(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), st()) },
       "gdn_conv_commit_segs");
}
#[allow(clippy::too_many_arguments)]
/// gdn_recur_segs whose segments first apply their fused-commit pending rows (pp[g] = (y, ab, count) device pointers).
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_p(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                        nd: Option<&Tensor>, out: Option<&Tensor>, write: bool, pp: &[[usize; 3]]) {
    extern "C" { fn qwen_gdn_recur_segs_p(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                                          dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                          s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void,
                                          py: *const usize, pab: *const usize, pn: *const usize, st: St) -> i32; }
    assert_eq!(pp.len() as i32, sg.n());
    let (py, pab, pn): (Vec<usize>, Vec<usize>, Vec<usize>) = (pp.iter().map(|p| p[0]).collect(), pp.iter().map(|p| p[1]).collect(), pp.iter().map(|p| p[2]).collect());
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen_gdn_ws_bytes(rows) } as i64], (crate::rtorch::Kind::Uint8, y.device()));
    ok(unsafe { qwen_gdn_recur_segs_p(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm), sg.n(),
                                      sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), opt(out), write as i32, p(&ws),
                                      py.as_ptr(), pab.as_ptr(), pn.as_ptr(), st()) }, "gdn_recur_segs_p");
}
/// The fused commit's copy of the first nd[g] rows of y / ab to each sequence's pending buffers (pp[g]) and their count.
pub fn gdn_pend_copy(y: &Tensor, ab: &Tensor, sg: &Segs, nd: Option<&Tensor>, pp: &[[usize; 3]], rows: i64) {
    extern "C" { fn qwen_gdn_pend_copy(y: *const c_void, ab: *const c_void, ldab: i64, nseg: i32, r0: *const i32, t: *const i32, nd: *const c_void,
                                       py: *const usize, pab: *const usize, pn: *const usize, rows: i32, st: St) -> i32; }
    let (py, pab, pn): (Vec<usize>, Vec<usize>, Vec<usize>) = (pp.iter().map(|p| p[0]).collect(), pp.iter().map(|p| p[1]).collect(), pp.iter().map(|p| p[2]).collect());
    ok(unsafe { qwen_gdn_pend_copy(p(y), p(ab), ab.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), opt(nd), py.as_ptr(), pab.as_ptr(), pn.as_ptr(),
                                   rows as i32, st()) }, "gdn_pend_copy");
}
pub fn gdn_recur_segs(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                      nd: Option<&Tensor>, out: Option<&Tensor>, write: bool) {
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen_gdn_ws_bytes(rows) } as i64], (crate::rtorch::Kind::Uint8, y.device()));
    ok(unsafe { qwen_gdn_recur_segs(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm), sg.n(),
                                    sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), opt(out), write as i32, p(&ws), st()) }, "gdn_recur_segs");
}

pub fn f16_ws_bytes(m: i64, n: i64, k: i64) -> i64 { unsafe { qwen_f16_ws_bytes(m as i32, n as i32, k as i32) as i64 } }
/// f16_gemv with the K-slice sum in the gemv's last blocks (cnt: [ceil(n / 4)] ints, zero; bitwise equal).
#[allow(clippy::too_many_arguments)]
pub fn f16_gemv_c(x: &Tensor, m: i64, w: &Tensor, k: i64, n: i64, y: &Tensor, ws: &Tensor, cnt: &Tensor) {
    extern "C" { fn qwen_f16_gemv_c(x: *const c_void, ldx: i64, m: i32, w: *const c_void, k: i32, n: i32, y: *mut c_void, ldy: i64, ws: *mut c_void, cnt: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_f16_gemv_c(p(x), x.stride()[0], m as i32, p(w), k as i32, n as i32, p(y), y.stride()[0], p(ws), p(cnt), st()) }, "f16_gemv_c");
}
pub fn moe_route_ld(logits: &Tensor, r: i64, idx: &Tensor, w: &Tensor) {
    extern "C" { fn qwen_moe_route_ld(l: *const c_void, ld: i64, r: i32, idx: *mut c_void, w: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_moe_route_ld(p(logits), logits.stride()[0], r as i32, p(idx), p(w), st()) }, "moe_route_ld");
}
pub fn moe_silu_mul(g: &Tensor, u: &Tensor, h: &Tensor) {
    extern "C" { fn qwen_moe_silu_mul(g: *const c_void, u: *const c_void, h: *mut c_void, n: i32, st: St) -> i32; }
    ok(unsafe { qwen_moe_silu_mul(p(g), p(u), p(h), g.numel() as i32, st()) }, "moe_silu_mul");
}
/// shared expert silu(g)*u writing directly to `terms` BF16 planes [terms, n] (bitwise moe_silu_mul + bf16_split).
pub fn moe_silu_mul_planes(g: &Tensor, u: &Tensor, planes: &Tensor, terms: i32) {
    extern "C" { fn qwen_moe_silu_mul_planes(g: *const c_void, u: *const c_void, planes: *mut c_void, n: i32, terms: i32, st: St) -> i32; }
    ok(unsafe { qwen_moe_silu_mul_planes(p(g), p(u), p(planes), g.numel() as i32, terms, st()) }, "moe_silu_mul_planes");
}
pub fn moe_gate_scale(gl: &Tensor, col: i64, d: &Tensor, out: &Tensor) {
    extern "C" { fn qwen_moe_gate_scale(gl: *const c_void, ldg: i64, col: i32, d: *const c_void, out: *mut c_void, r: i32, n: i32, st: St) -> i32; }
    ok(unsafe { qwen_moe_gate_scale(p(gl), gl.stride()[0], col as i32, p(d), p(out), d.size()[0] as i32, d.size()[1] as i32, st()) }, "moe_gate_scale");
}
/// X += post * y, then n = RMSNorm per stream (fp32), decode rows (bitwise equal to hc_apply + hc_norm).
pub fn hc_apply_norm(x: &Tensor, post: &Tensor, y: &Tensor, w1: &Tensor, n: &Tensor, r: i64) {
    extern "C" { fn qwen_hc_apply_norm(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, n: *mut c_void, r: i32, st: St) -> i32; }
    ok(unsafe { qwen_hc_apply_norm(p(x), p(post), p(y), p(w1), p(n), r as i32, st()) }, "hc_apply_norm");
}
/// One linear of an `exl3_multi` call: (suh, trellis, svh, bits, K slices, xh scratch [M, K] fp16, part scratch [S, M, N], y [M, N]).
pub struct MultiLin<'a> { pub suh: &'a Tensor, pub tr: &'a Tensor, pub svh: &'a Tensor, pub bits: i32, pub s: i32, pub xh: Tensor, pub part: Tensor, pub y: Tensor }
/// Up to 4 decode linears on one input in three launches (per linear bitwise equal to had_in + gemv + finish). The input is
/// x [M, K] fp32, or with `mix` = (g, n) the HC mix of g / n [M, 4K] computed here and written to `xout` [M, K].
/// flags: 1 = silu (two linears: y of the first gets silu(first) * second), 2 = one gemv launch per linear.
pub fn exl3_multi(x: Option<&Tensor>, mix: Option<(&Tensor, &Tensor)>, xout: Option<&Tensor>, m: i64, k: i64, lins: &[MultiLin], flags: i32) {
    extern "C" { fn qwen_exl3_multi(x: *const c_void, ldx: i64, mg: *const c_void, mn: *const c_void, xout: *mut c_void, m: i32, k: i32, n: i32,
                                    suh: *const *const c_void, xh: *const *mut c_void, tr: *const *const c_void, part: *const *mut c_void,
                                    nn: *const i32, s: *const i32, svh: *const *const c_void, y: *const *mut c_void, ldy: *const i64,
                                    bits: *const i32, flags: i32, st: St) -> i32; }
    let suh: Vec<*const c_void> = lins.iter().map(|l| p(l.suh) as *const c_void).collect();
    let xh: Vec<*mut c_void> = lins.iter().map(|l| p(&l.xh)).collect();
    let tr: Vec<*const c_void> = lins.iter().map(|l| p(l.tr) as *const c_void).collect();
    let part: Vec<*mut c_void> = lins.iter().map(|l| p(&l.part)).collect();
    let nn: Vec<i32> = lins.iter().map(|l| l.y.size()[1] as i32).collect();
    let ss: Vec<i32> = lins.iter().map(|l| l.s).collect();
    let svh: Vec<*const c_void> = lins.iter().map(|l| p(l.svh) as *const c_void).collect();
    let y: Vec<*mut c_void> = lins.iter().map(|l| p(&l.y)).collect();
    let ldy: Vec<i64> = lins.iter().map(|l| l.y.stride()[0]).collect();
    let bits: Vec<i32> = lins.iter().map(|l| l.bits).collect();
    let (xp, ldx) = x.map_or((std::ptr::null_mut(), 0), |t| (p(t), t.stride()[0]));
    let (mg, mn) = mix.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(g, n)| (p(g), p(n)));
    ok(unsafe { qwen_exl3_multi(xp, ldx, mg, mn, opt(xout), m as i32, k as i32, lins.len() as i32, suh.as_ptr(), xh.as_ptr(), tr.as_ptr(),
                                part.as_ptr(), nn.as_ptr(), ss.as_ptr(), svh.as_ptr(), y.as_ptr(), ldy.as_ptr(), bits.as_ptr(), flags, st()) }, "exl3_multi");
}
/// had_in of several linears from one read of x [M, K] fp32: xh[i] [M, K] fp16 with suh[i] (bitwise equal to exl3_had_in each).
pub fn exl3_had_multi(x: &Tensor, suh: &[&Tensor], xh: &[&Tensor]) {
    extern "C" { fn qwen_exl3_had_multi(x: *const c_void, ldx: i64, m: i32, k: i32, n: i32, suh: *const *const c_void, xh: *const *mut c_void, st: St) -> i32; }
    let s: Vec<*const c_void> = suh.iter().map(|t| p(t) as *const c_void).collect();
    let h: Vec<*mut c_void> = xh.iter().map(|t| p(t)).collect();
    ok(unsafe { qwen_exl3_had_multi(p(x), x.stride()[0], x.size()[0] as i32, x.size()[1] as i32, suh.len() as i32, s.as_ptr(), h.as_ptr(), st()) }, "exl3_had_multi");
}
/// Prefill GDN conv / conv commit on the unfinished qkv projection (fp16 GEMM output `part` and its svh).
pub fn gdn_conv_h(part: &Tensor, svh: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor) {
    extern "C" { fn qwen_gdn_conv_h(part: *const c_void, ldp: i64, svh: *const c_void, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                    w: *const c_void, y: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_conv_h(p(part), part.stride()[0], p(svh), sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y), st()) }, "gdn_conv_h");
}
pub fn gdn_conv_commit_h(part: &Tensor, svh: &Tensor, sg: &Segs) {
    extern "C" { fn qwen_gdn_conv_commit_h(part: *const c_void, ldp: i64, svh: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                           state: *const *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_conv_commit_h(p(part), part.stride()[0], p(svh), sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), st()) }, "gdn_conv_commit_h");
}
/// gdn_conv_h with the recurrence's prep fused (q / k normalized into ws, decay / beta too; y gets v only), then
/// gdn_recur_segs_zq on the same ws: prefill chunks (> 16 rows) only, bitwise equal to conv + prep.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv_prep_segs(x: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor, ab: &Tensor, a_log: &Tensor, dt_bias: &Tensor, ws: &Tensor) {
    extern "C" { fn qwen_gdn_conv_prep_segs(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, s: *const *mut c_void,
                                            w: *const c_void, y: *mut c_void, ab: *const c_void, ldab: i64, a_log: *const c_void,
                                            dt_bias: *const c_void, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_conv_prep_segs(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y),
                                        p(ab), ab.stride()[0], p(a_log), p(dt_bias), p(ws), st()) }, "gdn_conv_prep_segs");
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_q(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                        out: &Tensor, write: bool, ws: &Tensor) {
    extern "C" { fn qwen_gdn_recur_segs_q(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                                          dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                          s: *const *mut c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_recur_segs_q(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm), sg.n(),
                                      sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(out), write as i32, p(ws), st()) }, "gdn_recur_segs_q");
}
/// gdn_recur_segs_q with onorm writing directly to `terms` BF16 planes [terms, R, NV*D] (bitwise gdn_recur_segs_q + bf16_split).
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_qp(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                         out_tmp: &Tensor, out_planes: &Tensor, terms: i32, write: bool, ws: &Tensor) {
    extern "C" { fn qwen_gdn_recur_segs_qp(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                                           dt_bias: *const c_void, norm: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                           s: *const *mut c_void, out_tmp: *mut c_void, out_planes: *mut c_void, terms: i32,
                                           write: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_recur_segs_qp(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm), sg.n(),
                                       sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(out_tmp), p(out_planes), terms, write as i32, p(ws), st()) },
       "gdn_recur_segs_qp");
}
pub fn gdn_conv_hq(part: &Tensor, svh: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor, ab: &Tensor, a_log: &Tensor, dt_bias: &Tensor, ws: &Tensor) {
    extern "C" { fn qwen_gdn_conv_hq(part: *const c_void, ldp: i64, svh: *const c_void, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                     w: *const c_void, y: *mut c_void, ab: *const c_void, ldab: i64, a_log: *const c_void, dt_bias: *const c_void,
                                     ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_conv_hq(p(part), part.stride()[0], p(svh), sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y), p(ab),
                                 ab.stride()[0], p(a_log), p(dt_bias), p(ws), st()) }, "gdn_conv_hq");
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_zq(y: &Tensor, ab: &Tensor, zp: &Tensor, z_svh: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                         out: &Tensor, write: bool, ws: &Tensor) {
    extern "C" { fn qwen_gdn_recur_segs_zq(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, z_svh: *const c_void,
                                           a_log: *const c_void, dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                           s: *const *mut c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { qwen_gdn_recur_segs_zq(p(y), p(ab), ab.stride()[0], p(zp), zp.stride()[0], p(z_svh), p(a_log), p(dt_bias), p(norm), sg.n(),
                                       sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(out), write as i32, p(ws), st()) }, "gdn_recur_segs_zq");
}
pub fn gdn_ws_bytes(r: i64) -> i64 { unsafe { qwen_gdn_ws_bytes(r as i32) as i64 } }
/// gdn_recur_segs with z the unfinished fp16 projection part (its svh): prefill chunks (> 16 rows) only.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_z(y: &Tensor, ab: &Tensor, zp: &Tensor, z_svh: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor, sg: &Segs,
                        out: &Tensor, write: bool) {
    extern "C" { fn qwen_gdn_recur_segs_z(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, z_svh: *const c_void,
                                          a_log: *const c_void, dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                          s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32; }
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen_gdn_ws_bytes(rows) } as i64], (crate::rtorch::Kind::Uint8, y.device()));
    ok(unsafe { qwen_gdn_recur_segs_z(p(y), p(ab), ab.stride()[0], p(zp), zp.stride()[0], p(z_svh), p(a_log), p(dt_bias), p(norm), sg.n(),
                                      sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), std::ptr::null_mut(), p(out), write as i32, p(&ws), st()) }, "gdn_recur_segs_z");
}
/// qsa_prep with q from q_proj's unfinished fp16 output (row stride of `qpart`) and its svh (prefill).
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep_h(qpart: &Tensor, qsvh: &Tensor, kp: &Tensor, vp: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor, qn: &Tensor, kn: &Tensor, iqn: &Tensor,
                  q: &Tensor, gate: &Tensor, kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, qi: &Tensor, ring: &Tensor, yarn: i32,
                  mtab: &Tensor, mctl: &Tensor) {
    extern "C" { fn qwen_qsa_prep_hm(qpart: *const c_void, ldqp: i64, qsvh: *const c_void, kp: *const c_void, vp: *const c_void, ip: *const c_void, r: i32,
                                     pos0: *const c_void, qn: *const c_void, kn: *const c_void, iqn: *const c_void, q: *mut c_void, gate: *mut c_void,
                                     kc: *mut c_void, ksc: *mut c_void, vc: *mut c_void, vsc: *mut c_void, qi: *mut c_void, ring: *mut c_void,
                                     yarn: i32, mtab: *const c_void, mctl: *const c_void, st: St) -> i32; }
    ok(unsafe { qwen_qsa_prep_hm(p(qpart), qpart.stride()[0], p(qsvh), p(kp), p(vp), p(ip), r as i32, p(pos0), p(qn), p(kn), p(iqn), p(q), p(gate),
                                 p(kc), p(ks), p(vc), p(vs), p(qi), p(ring), yarn, p(mtab), p(mctl), st()) }, "qsa_prep_h");
}
pub fn f16_gemv(x: &Tensor, m: i64, w: &Tensor, k: i64, n: i64, y: &Tensor, ws: &Tensor) {
    ok(unsafe { qwen_f16_gemv(p(x), x.stride()[0], m as i32, p(w), k as i32, n as i32, p(y), y.stride()[0], p(ws), st()) }, "f16_gemv");
}

pub fn hc_norm(x: &Tensor, r: i64, w1: &Tensor, n: &Tensor) { ok(unsafe { qwen_hc_norm(p(x), r as i32, p(w1), p(n), st()) }, "hc_norm"); }
pub fn hc_mid2(d: &Tensor, t: &Tensor, post: Option<&Tensor>, r: i64, inject: bool) {
    ok(unsafe { qwen_hc_mid2(p(d), d.stride()[0] as i32, p(t), opt(post), r as i32, inject as i32, st()) }, "hc_mid2");
}
/// hc_mid2 writing t directly as `terms` BF16 planes [terms, R, rk] (bitwise hc_mid2 + bf16_split).
pub fn hc_mid2_planes(d: &Tensor, planes: &Tensor, post: Option<&Tensor>, r: i64, inject: bool, terms: i32) {
    extern "C" { fn qwen_hc_mid2_planes(d: *const c_void, ldd: i32, planes: *mut c_void, post: *mut c_void, r: i32, inject: i32, terms: i32, st: St) -> i32; }
    ok(unsafe { qwen_hc_mid2_planes(p(d), d.stride()[0] as i32, p(planes), opt(post), r as i32, inject as i32, terms, st()) }, "hc_mid2_planes");
}
pub fn hc_mix2(g: &Tensor, n: &Tensor, mixed: &Tensor, r: i64) { ok(unsafe { qwen_hc_mix2(p(g), p(n), p(mixed), r as i32, st()) }, "hc_mix2"); }
pub fn hc_norm_h(x: &Tensor, r: i64, w1: &Tensor, n: &Tensor, scale: &Tensor) {
    ok(unsafe { qwen_hc_norm_h(p(x), r as i32, p(w1), p(n), p(scale), st()) }, "hc_norm_h");
}
pub fn hc_mid2h(d: &Tensor, t: &Tensor, post: Option<&Tensor>, r: i64, inject: bool) {
    ok(unsafe { qwen_hc_mid2h(p(d), d.stride()[0] as i32, p(t), opt(post), r as i32, inject as i32, st()) }, "hc_mid2h");
}
pub fn hc_upmix(t: &Tensor, up: &Tensor, x: &Tensor, scale: &Tensor, w1: &Tensor, mixed: &Tensor, r: i64) {
    extern "C" { fn qwen_hc_upmix(t: *const c_void, up: *const c_void, x: *const c_void, scale: *const c_void, w1: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32; }
    ok(unsafe { qwen_hc_upmix(p(t), p(up), p(x), p(scale), p(w1), p(mixed), r as i32, st()) }, "hc_upmix");
}
pub fn hc_mix2h(g: &Tensor, x: &Tensor, scale: &Tensor, w1: &Tensor, mixed: &Tensor, r: i64) {
    ok(unsafe { qwen_hc_mix2h(p(g), p(x), p(scale), p(w1), p(mixed), r as i32, st()) }, "hc_mix2h");
}
pub fn exl3_finish_h(part: &Tensor, svh: &Tensor, y: &Tensor, m: i64, n: i64) {
    ok(unsafe { qwen_exl3_finish_h(p(part), p(svh), p(y), y.stride()[0], m as i32, n as i32, st()) }, "exl3_finish_h");
}
pub fn q8_encode(w: &Tensor, n: i64, k: i64, q: &Tensor, s: &Tensor) {
    ok(unsafe { qwen_q8_encode(p(w), n as i32, k as i32, p(q), p(s), st()) }, "q8_encode");
}
pub fn q8_ws_bytes(m: i64, n: i64, k: i64) -> i64 { unsafe { qwen_q8_ws_bytes(m as i32, n as i32, k as i32) as i64 } }
pub fn q8_gemv(x: &Tensor, m: i64, q: &Tensor, s: &Tensor, k: i64, n: i64, y: &Tensor, ws: &Tensor) {
    ok(unsafe { qwen_q8_gemv(p(x), x.stride()[0], m as i32, p(q), p(s), k as i32, n as i32, p(y), y.stride()[0], p(ws), st()) }, "q8_gemv");
}
pub fn hc_apply_norm_h(x: &Tensor, post: &Tensor, y: &Tensor, w1: &Tensor, n: &Tensor, scale: &Tensor, r: i64) {
    ok(unsafe { qwen_hc_apply_norm_h(p(x), p(post), p(y), p(w1), p(n), p(scale), r as i32, st()) }, "hc_apply_norm_h");
}

// ---- shared modules used by the Qwen4 (official FP8 checkpoint) path ----

/// y [M, N] fp32 = x [M <= 64, K] fp32 @ W^T, W [N, K] bf16 (shim/bf16_gemv.cu: exact BF16 weights, x split into three bf16
/// terms, fp32 accumulation; batch-independent). ws: >= bf16_ws_bytes(m, n, k) bytes.
pub fn bf16_gemv(x: &Tensor, m: i64, w: &Tensor, k: i64, n: i64, y: &Tensor, ws: &Tensor) {
    extern "C" { fn spark_bf16_gemv(x: *const c_void, ldx: i64, m: i32, w: *const c_void, k: i32, n: i32, y: *mut c_void, ldy: i64, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_bf16_gemv(p(x), x.stride()[0], m as i32, p(w), k as i32, n as i32, p(y), y.stride()[0], p(ws), st()) }, "bf16_gemv");
}
pub fn bf16_ws_bytes(m: i64, n: i64, k: i64) -> i64 {
    extern "C" { fn spark_bf16_gemv_ws_bytes(m: i32, n: i32, k: i32) -> usize; }
    unsafe { spark_bf16_gemv_ws_bytes(m as i32, n as i32, k as i32) as i64 }
}
/// One linear of `bf16_gemv_multi` (shim/bf16_gemv.cu SparkGemvJob): W BF16 [N, K] (e4 null), or its C12 coding (w = m8, e4, eb,
/// escape CSR ep / ec / ev); y [M, N] fp32 (row stride ldy); cnt: zeroed [ceil(N / 128)] int32 arrival counters (fused K-slice sum).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvJob {
    pub w: *const c_void, pub e4: *const c_void, pub eb: *const c_void, pub ep: *const c_void, pub ec: *const c_void, pub ev: *const c_void,
    pub y: *mut c_void, pub ldy: i64, pub cnt: *mut c_void, pub n: i32, pub k: i32,
}
/// y_j = x W_j^T for up to 6 linears on the same x [M <= 64, K_j] fp32 in one launch (per output bitwise `bf16_gemv`).
pub fn bf16_gemv_multi(x: &Tensor, m: i64, jobs: &[GemvJob], pdl: bool) {
    extern "C" {
        fn spark_bf16_gemv_multi_ws_bytes(m: i32, jobs: *const GemvJob, nj: i32) -> usize;
        fn spark_bf16_gemv_multi(x: *const c_void, ldx: i64, m: i32, jobs: *const GemvJob, nj: i32, ws: *mut c_void, pdl: i32, st: St) -> i32;
    }
    let b = unsafe { spark_bf16_gemv_multi_ws_bytes(m as i32, jobs.as_ptr(), jobs.len() as i32) } as i64;
    let ws = Tensor::empty([b], (crate::rtorch::Kind::Uint8, crate::rtorch::Device::Cuda(0)));
    ok(unsafe { spark_bf16_gemv_multi(p(x), x.stride()[0], m as i32, jobs.as_ptr(), jobs.len() as i32, p(&ws), pdl as i32, st()) }, "bf16_gemv_multi");
}
/// `bf16_gemv_multi` on the gated input silu(g) * u (g, u [M, K] fp32 with the same row stride; qwen_moe_silu_mul's expression,
/// computed while loading: bitwise the GEMV of the materialized product)
pub fn bf16_gemv_multi_gu(g: &Tensor, u: &Tensor, m: i64, jobs: &[GemvJob]) {
    extern "C" {
        fn spark_bf16_gemv_multi_ws_bytes(m: i32, jobs: *const GemvJob, nj: i32) -> usize;
        fn spark_bf16_gemv_multi_gu(x: *const c_void, ldx: i64, m: i32, jobs: *const GemvJob, nj: i32, ws: *mut c_void, pdl: i32, guard: *const c_void,
                                    u: *const c_void, st: St) -> i32;
    }
    assert_eq!(g.stride()[0], u.stride()[0]);
    let b = unsafe { spark_bf16_gemv_multi_ws_bytes(m as i32, jobs.as_ptr(), jobs.len() as i32) } as i64;
    let ws = Tensor::empty([b], (crate::rtorch::Kind::Uint8, crate::rtorch::Device::Cuda(0)));
    ok(unsafe { spark_bf16_gemv_multi_gu(p(g), g.stride()[0], m as i32, jobs.as_ptr(), jobs.len() as i32, p(&ws), 0, std::ptr::null(), p(u), st()) },
       "bf16_gemv_multi_gu");
}
/// Mismatching weights of the C12 coding `c` (m8, e4, eb, ep, ec, ev) against the BF16 W [n, k], decoded by the GEMV's own decoder.
pub fn bf16_c12_verify(w: &Tensor, c: &[Tensor; 6], n: i64, k: i64) -> i64 {
    extern "C" { fn spark_bf16_c12_verify(w: *const c_void, m8: *const c_void, e4: *const c_void, eb: *const c_void, ep: *const c_void,
                                          ec: *const c_void, ev: *const c_void, n: i32, k: i32, bad: *mut c_void, st: St) -> i32; }
    let bad = Tensor::zeros([1], (crate::rtorch::Kind::Int64, crate::rtorch::Device::Cuda(0)));
    ok(unsafe { spark_bf16_c12_verify(p(w), p(&c[0]), p(&c[1]), p(&c[2]), p(&c[3]), p(&c[4]), p(&c[5]), n as i32, k as i32, p(&bad), st()) },
       "bf16_c12_verify");
    bad.int64_value(&[0])
}
/// FP8 per-row copy of the BF16 head w [v, k]: q [v, k] e4m3, sc [v], b [v, 2] (shim/bf16_gemv.cu spark_head_fp8_encode)
pub fn head_fp8_encode(w: &Tensor, v: i64, k: i64, q: &Tensor, sc: &Tensor, b: &Tensor) {
    extern "C" { fn spark_head_fp8_encode(w: *const c_void, v: i32, k: i32, q: *mut c_void, sc: *mut c_void, b: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_head_fp8_encode(p(w), v as i32, k as i32, p(q), p(sc), p(b), st()) }, "head_fp8_encode");
}
/// out [m, V] = the FP8 head's logits of x [m, k] fp32
pub fn head_fp8(x: &Tensor, m: i64, q: &Tensor, sc: &Tensor, out: &Tensor) {
    extern "C" { fn spark_head_fp8(x: *const c_void, ldx: i64, m: i32, q: *const c_void, sc: *const c_void, v: i32, k: i32, out: *mut c_void, ldo: i64, st: St) -> i32; }
    let (v, k) = (q.size()[0], q.size()[1]);
    ok(unsafe { spark_head_fp8(p(x), x.stride()[0], m as i32, p(q), p(sc), v as i32, k as i32, p(out), out.stride()[0], st()) }, "head_fp8");
}
/// out [m, V]: the exact head's logits on the certified candidates (-inf elsewhere), or the full exact head (`exact`, its job) when
/// some row is not certified; guard [1] / cert [>= m] int device scratch.
#[allow(clippy::too_many_arguments)]
pub fn head_coarse(x: &Tensor, m: i64, q: &Tensor, sc: &Tensor, b: &Tensor, c: i64, top: i64, exact: &GemvJob, out: &Tensor, guard: &Tensor, cert: &Tensor) {
    extern "C" {
        fn spark_head_coarse_ws_bytes(m: i32, v: i32, c: i32) -> usize;
        fn spark_head_coarse(x: *const c_void, ldx: i64, m: i32, q: *const c_void, sc: *const c_void, b: *const c_void, v: i32, k: i32, c: i32, top: i32,
                             exact: *const GemvJob, out: *mut c_void, ldo: i64, ws: *mut c_void, guard: *mut c_void, cert: *mut c_void, st: St) -> i32;
    }
    let (v, k) = (q.size()[0], q.size()[1]);
    let ws = Tensor::empty([unsafe { spark_head_coarse_ws_bytes(m as i32, v as i32, c as i32) } as i64], (crate::rtorch::Kind::Uint8, crate::rtorch::Device::Cuda(0)));
    ok(unsafe { spark_head_coarse(p(x), x.stride()[0], m as i32, p(q), p(sc), p(b), v as i32, k as i32, c as i32, top as i32, exact, p(out), out.stride()[0],
                                  p(&ws), p(guard), p(cert), st()) }, "head_coarse");
}
/// Routed experts in FP8 E4M3 with 128 x 128 F32 block scales (shim/fp8_b128.cu): out [R, H] = add + sum_k w[r, k] *
/// expert idx[r, k](x[r]). tab: [6, E] int64 device pointers (gate / up / down weights, then their scales); mode 0 = W8A8
/// (official dynamic per-token-group-128 activation quantization), 1 = W8A16.
#[allow(clippy::too_many_arguments)]
pub fn fp8_b128_moe(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, topk: i64, tab: &Tensor, e: i64, h: i64, i: i64, add: Option<&Tensor>,
                    out: &Tensor, mode: i32, ws: &Tensor) {
    extern "C" { fn spark_fp8_b128_moe(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, topk: i32, tab: *const c_void, e: i32,
                                       h: i32, i: i32, add: *const c_void, lda: i64, out: *mut c_void, ldo: i64, mode: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_fp8_b128_moe(p(x), x.stride()[0], r as i32, p(idx), p(w), topk as i32, p(tab), e as i32, h as i32, i as i32, opt(add),
                                   add.map_or(0, |a| a.stride()[0]), p(out), out.stride()[0], mode, p(ws), st()) }, "fp8_b128_moe");
}
/// `fp8_b128_moe` with add = sigmoid(gl[:, gcol]) * dd (qwen_moe_gate_scale) folded into the combine, the grouping and the x
/// quantization in one launch (bitwise the unfused sequence)
#[allow(clippy::too_many_arguments)]
pub fn fp8_b128_moe_gate(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, topk: i64, tab: &Tensor, e: i64, h: i64, i: i64, gl: &Tensor, gcol: i64,
                         dd: &Tensor, out: &Tensor, mode: i32, ws: &Tensor) {
    extern "C" { fn spark_fp8_b128_moe_gate(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, topk: i32, tab: *const c_void, e: i32,
                                            h: i32, i: i32, gl: *const c_void, ldg: i64, gcol: i32, dd: *const c_void, ldd: i64, out: *mut c_void, ldo: i64,
                                            mode: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_fp8_b128_moe_gate(p(x), x.stride()[0], r as i32, p(idx), p(w), topk as i32, p(tab), e as i32, h as i32, i as i32, p(gl), gl.stride()[0],
                                        gcol as i32, p(dd), dd.stride()[0], p(out), out.stride()[0], mode, p(ws), st()) }, "fp8_b128_moe_gate");
}
pub fn fp8_b128_moe_ws_bytes(r: i64, topk: i64, e: i64, h: i64, i: i64) -> i64 {
    extern "C" { fn spark_fp8_b128_moe_ws_bytes(r: i32, topk: i32, e: i32, h: i32, i: i32) -> usize; }
    unsafe { spark_fp8_b128_moe_ws_bytes(r as i32, topk as i32, e as i32, h as i32, i as i32) as i64 }
}
/// The bf16 planes [terms, M, K] of x [M, K] fp32 (one split shared by several linears on the same input).
pub fn bf16_split(x: &Tensor, m: i64, k: i64, terms: i32, planes: &Tensor) {
    extern "C" { fn spark_bf16_split(x: *const c_void, ldx: i64, m: i32, k: i32, terms: i32, planes: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_bf16_split(p(x), x.stride()[0], m as i32, k as i32, terms, p(planes), st()) }, "bf16_split");
}
/// y [M, N] fp32 = planes [terms, M, K] bf16 @ W^T (W [N, K] bf16).
pub fn bf16_gemm_planes(planes: &Tensor, m: i64, k: i64, w: &Tensor, n: i64, y: &Tensor, terms: i32) {
    extern "C" {
        fn spark_bf16_gemm_planes(planes: *const c_void, m: i32, k: i32, w: *const c_void, n: i32, y: *mut c_void, ldy: i64, terms: i32, st: St) -> i32;
        fn rs_lt_bf16_f32(x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    }
    if terms == 1 && y.stride()[0] == n && std::env::var("QWEN4_BF16_LT").as_deref() != Ok("0") {
        if unsafe { rs_lt_bf16_f32(p(planes), p(w), p(y) as *mut f32, m as i32, n as i32, k as i32) } == 0 {
            return;
        }
    }
    ok(unsafe { spark_bf16_gemm_planes(p(planes), m as i32, k as i32, p(w), n as i32, p(y), y.stride()[0], terms, st()) }, "bf16_gemm_planes");
}
/// Prefill rows, BF16 HC: [x += post * y;] the bf16 planes [terms, R, 4 D] of the normed streams n and their scales [R * 4]
/// (no fp32 n; hc_mix2x recomputes n from x).
#[allow(clippy::too_many_arguments)]
pub fn hc_norm_p(x: &Tensor, apply: Option<(&Tensor, &Tensor)>, w1: &Tensor, planes: &Tensor, scale: &Tensor, r: i64, terms: i32) {
    extern "C" { fn qwen_hc_norm_p(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, planes: *mut c_void, scale: *mut c_void,
                                   r: i32, terms: i32, st: St) -> i32; }
    let (po, y) = apply.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| (p(a), p(b)));
    ok(unsafe { qwen_hc_norm_p(p(x), po, y, p(w1), p(planes), p(scale), r as i32, terms, st()) }, "hc_norm_p");
}
/// Prefill rows, BF16 HC (M5b): the up GEMM on the planes of t [terms, R, K] fused with hc_mix2x (g never stored; bitwise
/// bf16_gemm_planes + hc_mix2x).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm_hcmix(planes: &Tensor, r: i64, k: i64, up: &Tensor, d: i64, x: &Tensor, scale: &Tensor, w1: &Tensor, mixed: &Tensor, terms: i32) {
    extern "C" { fn spark_bf16_gemm_hcmix(planes: *const c_void, m: i32, k: i32, up: *const c_void, d: i32, x: *const c_void, sc: *const c_void,
                                          w1: *const c_void, mixed: *mut c_void, ldm: i64, terms: i32, st: St) -> i32; }
    ok(unsafe { spark_bf16_gemm_hcmix(p(planes), r as i32, k as i32, p(up), d as i32, p(x), p(scale), p(w1), p(mixed), mixed.stride()[0], terms, st()) },
       "bf16_gemm_hcmix");
}
/// bf16_gemm_hcmix writing mixed directly as `out_terms` BF16 planes [out_terms, R, D] (bitwise bf16_gemm_hcmix + bf16_split).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm_hcmix_planes(planes: &Tensor, r: i64, k: i64, up: &Tensor, d: i64, x: &Tensor, scale: &Tensor, w1: &Tensor,
                              out_planes: &Tensor, terms: i32, out_terms: i32) {
    extern "C" { fn spark_bf16_gemm_hcmix_planes(planes: *const c_void, m: i32, k: i32, up: *const c_void, d: i32, x: *const c_void,
                                                 sc: *const c_void, w1: *const c_void, out_planes: *mut c_void, terms: i32, out_terms: i32, st: St) -> i32; }
    ok(unsafe { spark_bf16_gemm_hcmix_planes(p(planes), r as i32, k as i32, p(up), d as i32, p(x), p(scale), p(w1), p(out_planes), terms, out_terms, st()) },
       "bf16_gemm_hcmix_planes");
}
/// Decode rows, BF16 HC (M5b): down GEMV on n [R, K] with qwen_hc_mid2 in its slice sum -> t [R, rk], post [R, 4] (bitwise GEMV + mid2).
#[allow(clippy::too_many_arguments)]
pub fn bf16_hc_down(n: &Tensor, r: i64, w: &Tensor, c12: Option<&[Tensor; 6]>, nrows: i64, k: i64, rk: i64, t: &Tensor, post: Option<&Tensor>, cnt: &Tensor) {
    extern "C" {
        fn spark_bf16_hc_down_ws_bytes(m: i32, n: i32, k: i32) -> usize;
        fn spark_bf16_hc_down(n: *const c_void, ldn: i64, m: i32, w: *const c_void, nr: i32, k: i32, rk: i32, t: *mut c_void, post: *mut c_void,
                              cnt: *mut c_void, ws: *mut c_void, st: St) -> i32;
        fn spark_bf16_hc_down_c12(n: *const c_void, ldn: i64, m: i32, m8: *const c_void, e4: *const c_void, eb: *const c_void,
                                  ep: *const i32, ec: *const i32, ev: *const c_void, nr: i32, k: i32, rk: i32, t: *mut c_void, post: *mut c_void,
                                  cnt: *mut c_void, ws: *mut c_void, st: St) -> i32;
    }
    let b = unsafe { spark_bf16_hc_down_ws_bytes(r as i32, nrows as i32, k as i32) } as i64;
    let ws = Tensor::empty([b], (crate::rtorch::Kind::Uint8, crate::rtorch::Device::Cuda(0)));
    if let Some(c) = c12 {
        ok(unsafe { spark_bf16_hc_down_c12(p(n), n.stride()[0], r as i32, p(&c[0]), p(&c[1]), p(&c[2]), p(&c[3]) as *const i32, p(&c[4]) as *const i32,
                                           p(&c[5]), nrows as i32, k as i32, rk as i32, p(t), opt(post), p(cnt), p(&ws), st()) },
           "bf16_hc_down_c12");
    } else {
        ok(unsafe { spark_bf16_hc_down(p(n), n.stride()[0], r as i32, p(w), nrows as i32, k as i32, rk as i32, p(t), opt(post), p(cnt), p(&ws), st()) },
           "bf16_hc_down");
    }
}
/// Decode rows, BF16 HC: up GEMV (BF16 or C12) on t [R, K] fused with qwen_hc_mix2 (n [R, 4 D]) -> mixed [R, D].
pub fn bf16_hc_upmix(t: &Tensor, r: i64, w: &Tensor, c12: Option<&[Tensor; 6]>, d: i64, k: i64, n: &Tensor, mixed: &Tensor) {
    extern "C" {
        fn spark_bf16_hc_upmix(t: *const c_void, ldt: i64, m: i32, w: *const c_void, d: i32, k: i32, n: *const c_void, mixed: *mut c_void,
                               ldm: i64, st: St) -> i32;
        fn spark_bf16_hc_upmix_c12(t: *const c_void, ldt: i64, m: i32, m8: *const c_void, e4: *const c_void, eb: *const c_void,
                                   ep: *const i32, ec: *const i32, ev: *const c_void, d: i32, k: i32, n: *const c_void, mixed: *mut c_void,
                                   ldm: i64, st: St) -> i32;
    }
    if let Some(c) = c12 {
        ok(unsafe { spark_bf16_hc_upmix_c12(p(t), t.stride()[0], r as i32, p(&c[0]), p(&c[1]), p(&c[2]), p(&c[3]) as *const i32, p(&c[4]) as *const i32,
                                            p(&c[5]), d as i32, k as i32, p(n), p(mixed), mixed.stride()[0], st()) },
           "bf16_hc_upmix_c12");
    } else {
        ok(unsafe { spark_bf16_hc_upmix(p(t), t.stride()[0], r as i32, p(w), d as i32, k as i32, p(n), p(mixed), mixed.stride()[0], st()) }, "bf16_hc_upmix");
    }
}
/// Prefill rows, BF16 HC (M5b): [x += post * y;] the norm scales [R * 4] and the down GEMM on n = x * sc * w1 split into `terms`
/// bf16 terms while staging (bitwise hc_norm_p + bf16_gemm_planes, no planes in memory).
#[allow(clippy::too_many_arguments)]
pub fn bf16_hc_norm_down(x: &Tensor, apply: Option<(&Tensor, &Tensor)>, w1: &Tensor, d: i64, r: i64, scale: &Tensor, wd: &Tensor, n: i64, out: &Tensor,
                         terms: i32) {
    extern "C" { fn spark_bf16_hc_norm_down(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, d: i32, r: i32, scale: *mut c_void,
                                            wd: *const c_void, n: i32, out: *mut c_void, ldd: i64, terms: i32, st: St) -> i32; }
    let (po, y) = apply.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| (p(a), p(b)));
    ok(unsafe { spark_bf16_hc_norm_down(p(x), po, y, p(w1), d as i32, r as i32, p(scale), p(wd), n as i32, p(out), out.stride()[0], terms, st()) },
       "bf16_hc_norm_down");
}
pub fn hc_mix2x(g: &Tensor, x: &Tensor, scale: &Tensor, w1: &Tensor, mixed: &Tensor, r: i64) {
    extern "C" { fn qwen_hc_mix2x(g: *const c_void, x: *const c_void, scale: *const c_void, w1: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32; }
    ok(unsafe { qwen_hc_mix2x(p(g), p(x), p(scale), p(w1), p(mixed), r as i32, st()) }, "hc_mix2x");
}
/// fp8_b128_moe for many rows (prefill): grouped GEMMs, the same per-row results (bitwise) as the decode-row entry.
#[allow(clippy::too_many_arguments)]
pub fn fp8_b128_moe_gemm(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, topk: i64, tab: &Tensor, e: i64, h: i64, i: i64, add: Option<&Tensor>,
                         out: &Tensor, mode: i32, ws: &Tensor) {
    extern "C" { fn spark_fp8_b128_moe_gemm(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, topk: i32, tab: *const c_void, e: i32,
                                            h: i32, i: i32, add: *const c_void, lda: i64, out: *mut c_void, ldo: i64, mode: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_fp8_b128_moe_gemm(p(x), x.stride()[0], r as i32, p(idx), p(w), topk as i32, p(tab), e as i32, h as i32, i as i32, opt(add),
                                        add.map_or(0, |a| a.stride()[0]), p(out), out.stride()[0], mode, p(ws), st()) }, "fp8_b128_moe_gemm");
}
/// fp8_b128_moe_gemm with the shared expert's gate folded into the combine (M5b; bitwise add = moe_gate_scale(gl, gcol, dd)).
#[allow(clippy::too_many_arguments)]
pub fn fp8_b128_moe_gemm_gate(x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, topk: i64, tab: &Tensor, e: i64, h: i64, i: i64, gl: &Tensor, gcol: i64,
                              dd: &Tensor, out: &Tensor, mode: i32, ws: &Tensor) {
    extern "C" { fn spark_fp8_b128_moe_gemm_gate(x: *const c_void, ldx: i64, r: i32, idx: *const c_void, w: *const c_void, topk: i32, tab: *const c_void,
                                                 e: i32, h: i32, i: i32, gl: *const c_void, ldg: i64, gcol: i32, dd: *const c_void, ldd: i64,
                                                 out: *mut c_void, ldo: i64, mode: i32, ws: *mut c_void, st: St) -> i32; }
    ok(unsafe { spark_fp8_b128_moe_gemm_gate(p(x), x.stride()[0], r as i32, p(idx), p(w), topk as i32, p(tab), e as i32, h as i32, i as i32, p(gl),
                                             gl.stride()[0], gcol as i32, p(dd), dd.stride()[0], p(out), out.stride()[0], mode, p(ws), st()) },
       "fp8_b128_moe_gemm_gate");
}
pub fn fp8_b128_moe_gemm_ws_bytes(r: i64, topk: i64, e: i64, h: i64, i: i64) -> i64 {
    extern "C" { fn spark_fp8_b128_moe_gemm_ws_bytes(r: i32, topk: i32, e: i32, h: i32, i: i32) -> usize; }
    unsafe { spark_fp8_b128_moe_gemm_ws_bytes(r as i32, topk as i32, e as i32, h as i32, i as i32) as i64 }
}
/// QWEN4_ATTN_TERMS (read per call) = "<q terms><P terms>", e.g. "22" (default ATTN_TERMS_DEFAULT = "33": exact operands; the
/// kernel is bound by K / V loads, 33 costs ~4% over 11): bf16 terms of q and of
/// the softmax probabilities in the bf16-KV prefill attention (attn_flb_kernel); "33" = exact operands; "11" = bf16 operands.
/// With an fp16 cache (QWEN_KV=f16) the same digits count fp16 terms (attn_flb_kernel on fp16 MMAs; 11 more bits per term,
/// so the default there is "22" = ATTN_TERMS_DEFAULT_F16: 5.7e-7 / 1.0e-6 against fp64 in test_kern_m3.py, as bf16 "33").
/// QWEN4_ATTN_TERMS=scalar: the fp32 scalar kernel (attn_w_kernel, as decode).
pub const ATTN_TERMS_DEFAULT: &str = "33";
pub const ATTN_TERMS_DEFAULT_F16: &str = "22";
fn attn_terms(kvt: i32) -> Option<(i32, i32)> {
    let v = std::env::var("QWEN4_ATTN_TERMS").unwrap_or_else(|_| (if kvt == 3 { ATTN_TERMS_DEFAULT_F16 } else { ATTN_TERMS_DEFAULT }).to_string());
    if v == "scalar" { return None; }
    let b = v.as_bytes();
    assert!(b.len() == 2 && b.iter().all(|c| (b'1'..=b'3').contains(c)), "QWEN4_ATTN_TERMS: two digits 1..3 or scalar");
    Some(((b[0] - b'0') as i32, (b[1] - b'0') as i32))
}
/// PLE rows of the resident FP8 n-gram table: ctx [R, 3] int64 (device), table [rows, RD] uint8 (e4m3) -> emb [R, D] fp32.
#[allow(clippy::too_many_arguments)]
pub fn ple_fp8_gather(ctx: &Tensor, table: &Tensor, mult: &[i64; 3], size: &[i64], off: &[i64], hpn: i64, scale: f32, emb: &Tensor, r: i64) {
    extern "C" { fn qwen_ple_fp8_gather(ctx: *const c_void, table: *const c_void, mult: *const i64, size: *const i64, off: *const i64, hpn: i32,
                                        scale: f32, emb: *mut c_void, r: i32, st: St) -> i32; }
    assert!(size.len() == 16 && off.len() == 16);
    ok(unsafe { qwen_ple_fp8_gather(p(ctx), p(table), mult.as_ptr(), size.as_ptr(), off.as_ptr(), hpn as i32, scale, p(emb), r as i32, st()) }, "ple_fp8_gather");
}
/// (QWEN4_PLE_NVME=1): decode host-gathered FP8 bytes packed [R, D] uint8 -> emb [R, D] fp32 (bitwise ple_fp8_gather).
pub fn ple_fp8_decode(packed: &Tensor, scale: f32, emb: &Tensor, r: i64) {
    extern "C" { fn qwen_ple_fp8_decode(packed: *const c_void, scale: f32, emb: *mut c_void, r: i32, st: St) -> i32; }
    ok(unsafe { qwen_ple_fp8_decode(p(packed), scale, p(emb), r as i32, st()) }, "ple_fp8_decode");
}

// ---- M9 stage C: Qwen4 HC with EXL3 down / up (shim/qwen_hcx.cu), decode / verify rows (R <= 64) ----
/// [X += post * y;] n = per-stream RMSNorm * w1 (fp32 [R, 4 D]), xh = fp16(had128(n * suh)) [R, 4 D] (the down linear's input),
/// injp [R, 4, 4] = per-stream partial dots of n with the BF16 inject rows winj [4, 4 D] (None: no inject).
#[allow(clippy::too_many_arguments)]
pub fn hcx_norm(x: &Tensor, apply: Option<(&Tensor, &Tensor)>, w1: &Tensor, suh: &Tensor, winj: Option<&Tensor>, n: &Tensor, xh: &Tensor,
                injp: &Tensor, r: i64) {
    extern "C" { fn qwen_hcx_norm(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, suh: *const c_void, winj: *const c_void,
                                  n: *mut c_void, xh: *mut c_void, injp: *mut c_void, r: i32, st: St) -> i32; }
    let (po, y) = apply.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| (p(a), p(b)));
    ok(unsafe { qwen_hcx_norm(p(x), po, y, p(w1), p(suh), opt(winj), p(n), p(xh), p(injp), r as i32, st()) }, "hcx_norm");
}
/// down finish + mid (t = silu(d / 4)) + the up linear's input transform -> xh2 [R, RK] fp16; post [R, 4] from injp (inject).
#[allow(clippy::too_many_arguments)]
pub fn hcx_mid(part: &Tensor, s: i32, svh: &Tensor, suh2: &Tensor, injp: &Tensor, xh2: &Tensor, post: Option<&Tensor>, r: i64) {
    extern "C" { fn qwen_hcx_mid(part: *const c_void, s: i32, svh: *const c_void, suh2: *const c_void, injp: *const c_void, xh2: *mut c_void,
                                 post: *mut c_void, r: i32, inject: i32, st: St) -> i32; }
    ok(unsafe { qwen_hcx_mid(p(part), s, p(svh), p(suh2), p(injp), p(xh2), opt(post), r as i32, post.is_some() as i32, st()) }, "hcx_mid");
}
/// up finish + HC mix: mixed [R, D] = mean_s sigmoid(g[s]) * n[s].
pub fn hcx_upmix(part: &Tensor, s: i32, svh: &Tensor, n: &Tensor, mixed: &Tensor, r: i64) {
    extern "C" { fn qwen_hcx_upmix(part: *const c_void, s: i32, svh: *const c_void, n: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32; }
    ok(unsafe { qwen_hcx_upmix(p(part), s, p(svh), p(n), p(mixed), r as i32, st()) }, "hcx_upmix");
}
