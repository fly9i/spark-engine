//! FFI to the Qwen4-35B-A3B CUDA kernels (`shim/qwen4_*.cu`). All launches go to torch's current stream.
use std::ffi::c_void;
use tch::Tensor;

type St = *mut c_void;

extern "C" {
    fn rs_current_stream() -> St;

    // HC (qwen4_hc.cu)
    fn qwen4_hc_apply(x: *mut c_void, post: *const c_void, y: *const c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_norm(x: *const c_void, r: i32, w1: *const c_void, n: *mut c_void, st: St) -> i32;
    fn qwen4_hc_apply_norm(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, n: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_mid2(d: *const c_void, ldd: i32, t: *mut c_void, post: *mut c_void, r: i32, inject: i32, st: St) -> i32;
    fn qwen4_hc_mix2(g: *const c_void, n: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_mid2_bf16(d: *const c_void, ldd: i32, t: *mut c_void, post: *mut c_void, r: i32, inject: i32, st: St) -> i32;
    fn qwen4_hc_upmix_bf16_outbf16(t: *const c_void, up: *const c_void, nh: *const c_void, mixed: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_apply_xbf16_yf32(x: *mut c_void, post: *const c_void, y: *const c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_norm_bf16_xbf16(x: *const c_void, r: i32, w1: *const c_void, n: *mut c_void, st: St) -> i32;
    fn qwen4_hc_apply_norm_bf16_xbf16_yf32(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, n: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_hc_apply_norm_bf16_xbf16_ybf16(x: *mut c_void, post: *const c_void, y: *const c_void, w1: *const c_void, n: *mut c_void, r: i32, st: St) -> i32;

    // PLE (qwen4_ple.cu)
    fn qwen4_ple_decode_fp8(packed: *const c_void, weight_scale: f32, emb: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_ple_apply(x: *mut c_void, key: *const c_void, value: *const c_void, nk1: *const c_void, nq1: *const c_void,
                       nc1: *const c_void, conv_w: *const c_void, win: *const c_void, gated: *mut c_void, nrm: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_ple_commit(win: *mut c_void, nrm: *const c_void, n: i32, nd: *const c_void, st: St) -> i32;

    // GDN (qwen4_gdn.cu)
    fn qwen4_gdn_ws_bytes(r: i32) -> usize;
    fn qwen4_gdn_ws_bytes_bf16(r: i32) -> usize;
    fn qwen4_gdn_conv_segs(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                           w: *const c_void, y: *mut c_void, st: St) -> i32;
    fn qwen4_gdn_conv_segs_bf16(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                w: *const c_void, y: *mut c_void, st: St) -> i32;
    fn qwen4_gdn_conv_commit_segs(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                  nd: *const c_void, st: St) -> i32;
    fn qwen4_gdn_conv_commit_segs_bf16(x: *const c_void, ldx: i64, nseg: i32, r0: *const i32, t: *const i32, state: *const *mut c_void,
                                       nd: *const c_void, st: St) -> i32;
    fn qwen4_gdn_pend_copy(y: *const c_void, ab: *const c_void, ldab: i64, nseg: i32, r0: *const i32, t: *const i32, nd: *const c_void,
                           py: *const usize, pab: *const usize, pn: *const usize, rows: i32, st: St) -> i32;
    fn qwen4_gdn_recur_segs(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                            dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                            s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32;
    fn qwen4_gdn_recur_segs_bf16(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                                 dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                                 s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void, st: St) -> i32;
    fn qwen4_gdn_recur_segs_p(y: *const c_void, ab: *const c_void, ldab: i64, z: *const c_void, ldz: i64, a_log: *const c_void,
                              dt_bias: *const c_void, norm_w: *const c_void, nseg: i32, r0: *const i32, t: *const i32,
                              s: *const *mut c_void, nd: *const c_void, out: *mut c_void, write: i32, ws: *mut c_void,
                              py: *const usize, pab: *const usize, pn: *const usize, st: St) -> i32;

    // QSA (qwen4_qsa.cu)
    fn qwen4_qsa_prep(qp: *const c_void, ldq: i64, kp: *const c_void, ldk: i64,
                      vp: *const c_void, ldv: i64, ip: *const c_void, ldi: i64, r: i32, pos0: *const c_void,
                      qn: *const c_void, kn: *const c_void, iqn: *const c_void, q: *mut c_void, gate: *mut c_void,
                      kc: *mut c_void, ksc: *mut c_void, vc: *mut c_void, vsc: *mut c_void, qi: *mut c_void, ring: *mut c_void,
                      mtab: *const c_void, mctl: *const c_void, st: St) -> i32;
    fn qwen4_qsa_prep_bf16(qp: *const c_void, ldq: i64, kp: *const c_void, ldk: i64,
                           vp: *const c_void, ldv: i64, ip: *const c_void, ldi: i64, r: i32, pos0: *const c_void,
                           qn: *const c_void, kn: *const c_void, iqn: *const c_void, q: *mut c_void, gate: *mut c_void,
                           kc: *mut c_void, ksc: *mut c_void, vc: *mut c_void, vsc: *mut c_void, qi: *mut c_void, ring: *mut c_void,
                           mtab: *const c_void, mctl: *const c_void, st: St) -> i32;
    fn qwen4_qsa_pool(ring: *const c_void, ip: *const c_void, ldi: i64, r: i32, pos0: *const c_void, ikn: *const c_void, pooled: *mut c_void,
                      mtab: *const c_void, mctl: *const c_void, st: St) -> i32;
    fn qwen4_qsa_pool_bf16(ring: *const c_void, ip: *const c_void, ldi: i64, r: i32, pos0: *const c_void, ikn: *const c_void, pooled: *mut c_void,
                           mtab: *const c_void, mctl: *const c_void, st: St) -> i32;
    fn qwen4_qsa_attn(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                      kc: *const c_void, ksc: *const c_void, vc: *const c_void, vsc: *const c_void, gate: *const c_void,
                      part_ml: *mut c_void, part_acc: *mut c_void, splits: i32, out: *mut c_void, st: St) -> i32;
    fn qwen4_qsa_attn_bf16(q: *const c_void, r: i32, pos0: *const c_void, sel: *const c_void, cnt: *const c_void, sel_ld: i32,
                           kc: *const c_void, ksc: *const c_void, vc: *const c_void, vsc: *const c_void, gate: *const c_void,
                           out_bf16: *mut c_void, st: St) -> i32;
    fn qwen4_qsa_select(qi: *const c_void, pooled: *const c_void, r: i32, pos0: *const c_void, scores: *mut c_void, ld: i32,
                        sel: *mut c_void, cnt: *mut c_void, sel_ld: i32, st: St) -> i32;

    // NVFP4 / FP8 / BF16 linear & MoE (qwen4_nvfp4.cu)
    fn qwen4_quant_nvfp4_bf16(w: *const c_void, n: i32, k: i32, scale2: f32, codes: *mut c_void, scales: *mut c_void, st: St) -> i32;
    fn qwen4_quant_fp8_bf16(w: *const c_void, n: i32, k: i32, q: *mut c_void, row_scale: *mut c_void, st: St) -> i32;
    fn qwen4_gemv_ws_bytes(m: i32, n: i32, k: i32) -> usize;
    fn qwen4_nvfp4_gemv(x: *const c_void, m: i32, w: *const c_void, s: *const c_void, scale2: f32, k: i32, n: i32,
                        y: *mut c_void, ws: *mut c_void, st: St) -> i32;
    fn qwen4_fp8_gemv(x: *const c_void, m: i32, q: *const c_void, row_scale: *const c_void, k: i32, n: i32,
                      y: *mut c_void, ws: *mut c_void, st: St) -> i32;
    fn qwen4_bf16_gemv(x: *const c_void, m: i32, w: *const c_void, k: i32, n: i32, y: *mut c_void, st: St) -> i32;
    fn qwen4_hc_down_nvfp4_mid2(x: *const c_void, m: i32, w: *const c_void, s: *const c_void, scale2: f32, k: i32, n: i32,
                                t_out: *mut c_void, post_out: *mut c_void, inject: i32, ws: *mut c_void, st: St) -> i32;
    fn qwen4_hc_upmix_nvfp4(t: *const c_void, m: i32, w: *const c_void, s: *const c_void, scale2: f32,
                            n_in: *const c_void, mixed: *mut c_void, st: St) -> i32;
    fn qwen4_hc_down_fp8_mid2(x: *const c_void, m: i32, q: *const c_void, row_scale: *const c_void, n: i32,
                              t_out: *mut c_void, post_out: *mut c_void, inject: i32, st: St) -> i32;
    fn qwen4_hc_upmix_fp8(t: *const c_void, m: i32, q: *const c_void, row_scale: *const c_void,
                          n_in: *const c_void, mixed: *mut c_void, st: St) -> i32;
    fn qwen4_moe_route(logits: *const c_void, ld: i64, r: i32, idx: *mut c_void, w: *mut c_void, st: St) -> i32;
    fn qwen4_moe_route_bf16(logits: *const c_void, ld: i64, r: i32, idx: *mut c_void, w: *mut c_void, st: St) -> i32;
    fn qwen4_moe_silu_mul(g: *const c_void, u: *const c_void, h: *mut c_void, n: i64, st: St) -> i32;
    fn qwen4_moe_silu_mul_packed(gu: *const c_void, h: *mut c_void, r: i32, i_dim: i32, st: St) -> i32;
    fn qwen4_moe_silu_mul_packed_bf16(gu: *const c_void, h: *mut c_void, r: i32, i_dim: i32, st: St) -> i32;
    fn qwen4_moe_gate_scale(gl: *const c_void, ldg: i64, col: i32, d: *const c_void, out: *mut c_void, r: i32, n: i32, st: St) -> i32;
    fn qwen4_moe_gate_scale_bf16(gl: *const c_void, ldg: i64, col: i32, d: *const c_void, out: *mut c_void, r: i32, n: i32, st: St) -> i32;
    fn qwen4_moe_use_tc(r: i32) -> i32;
    fn qwen4_moe_ws_bytes(r: i32) -> usize;
    fn qwen4_moe_experts_nvfp4(x: *const c_void, r: i32, idx: *const c_void, rw: *const c_void,
                               w1: *const c_void, s1: *const c_void, g1: *const c_void,
                               w3: *const c_void, s3: *const c_void, g3: *const c_void,
                               w2: *const c_void, s2: *const c_void, g2: *const c_void,
                               add: *const c_void, out: *mut c_void, ws: *mut c_void, st: St) -> i32;
    fn qwen4_moe_experts_nvfp4_bf16(x_bf16: *const c_void, r: i32, idx: *const c_void, rw: *const c_void,
                                    w1: *const c_void, s1: *const c_void, g1: *const c_void,
                                    w3: *const c_void, s3: *const c_void, g3: *const c_void,
                                    w2: *const c_void, s2: *const c_void, g2: *const c_void,
                                    add: *const c_void, out: *mut c_void, ws: *mut c_void, st: St) -> i32;

    // DFlash2 (qwen4_dflash.cu)
    fn qwen4_df_rmsnorm(x: *const c_void, res_in: *const c_void, w: *const c_void, out: *mut c_void, res_out: *mut c_void, r: i32, d: i32, st: St) -> i32;
    fn qwen4_df_head_norm_rope(x: *const c_void, w: *const c_void, pos0_dev: *const c_void, out: *mut c_void, r: i32, heads: i32, st: St) -> i32;
    fn qwen4_df_kv_append(k: *const c_void, v: *const c_void, ck: *mut c_void, cv: *mut c_void, meta: *mut c_void, n: i32, st: St) -> i32;
    fn qwen4_df_kv_advance(meta: *mut c_void, n_dev: *const c_void, n_const: i32, st: St) -> i32;
    fn qwen4_df_conv(x: *const c_void, delta: *const c_void, base: *const c_void, side: i32, out: *mut c_void, r: i32, st: St) -> i32;
    fn qwen4_df_attn(q: *const c_void, ck: *const c_void, cv: *const c_void, bk: *const c_void, bv: *const c_void,
                     meta: *const c_void, out: *mut c_void, n: i32, st: St) -> i32;
    fn qwen4_df_selector(unary: *const c_void, ids: *const c_void, gate: *const c_void, pred: *const c_void, succ: *const c_void,
                         anchor_dev: *const c_void, out_tokens: *mut c_void, n_slots: i32, st: St) -> i32;
    fn qwen4_df_topk16(logits: *const c_void, r: i32, v: i32, part_val: *mut c_void, part_id: *mut c_void,
                       out_val: *mut c_void, out_id: *mut c_void, st: St) -> i32;
}

pub struct Segs { r0: Vec<i32>, t: Vec<i32>, s: Vec<*mut c_void> }
impl Segs {
    pub fn new(rows: &[(i64, i64)], states: &[&Tensor]) -> Self {
        assert!(!rows.is_empty() && rows.len() <= 8 && rows.len() == states.len());
        Segs {
            r0: rows.iter().map(|r| r.0 as i32).collect(),
            t: rows.iter().map(|r| r.1 as i32).collect(),
            s: states.iter().map(|t| t.data_ptr()).collect(),
        }
    }
    fn n(&self) -> i32 { self.r0.len() as i32 }
}

#[inline] fn st() -> St { unsafe { rs_current_stream() } }
#[inline] fn p(t: &Tensor) -> *mut c_void { t.data_ptr() }
#[inline] fn opt(t: Option<&Tensor>) -> *mut c_void { t.map_or(std::ptr::null_mut(), |t| t.data_ptr()) }
#[inline] fn ok(r: i32, what: &str) { assert_eq!(r, 0, "qwen4 kernel {what} failed ({r})"); }

// ---- HC ----
pub fn hc_apply(x: &Tensor, post: &Tensor, y: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_apply(p(x), p(post), p(y), r as i32, st()) }, "hc_apply");
}
pub fn hc_norm(x: &Tensor, r: i64, w1: &Tensor, n: &Tensor) {
    ok(unsafe { qwen4_hc_norm(p(x), r as i32, p(w1), p(n), st()) }, "hc_norm");
}
pub fn hc_apply_norm(x: &Tensor, post: &Tensor, y: &Tensor, w1: &Tensor, n: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_apply_norm(p(x), p(post), p(y), p(w1), p(n), r as i32, st()) }, "hc_apply_norm");
}
pub fn hc_mid2(d: &Tensor, t: &Tensor, post: Option<&Tensor>, r: i64, inject: bool) {
    ok(unsafe { qwen4_hc_mid2(p(d), d.stride()[0] as i32, p(t), opt(post), r as i32, inject as i32, st()) }, "hc_mid2");
}
pub fn hc_mix2(g: &Tensor, n: &Tensor, mixed: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_mix2(p(g), p(n), p(mixed), r as i32, st()) }, "hc_mix2");
}
pub fn hc_mid2_bf16(d: &Tensor, t: &Tensor, post: Option<&Tensor>, r: i64, inject: bool) {
    ok(unsafe { qwen4_hc_mid2_bf16(p(d), d.stride()[0] as i32, p(t), opt(post), r as i32, inject as i32, st()) }, "hc_mid2_bf16");
}
pub fn hc_upmix_bf16_outbf16(t: &Tensor, up: &Tensor, nh: &Tensor, mixed: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_upmix_bf16_outbf16(p(t), p(up), p(nh), p(mixed), r as i32, st()) }, "hc_upmix_bf16_outbf16");
}
pub fn hc_apply_xbf16_yf32(x: &Tensor, post: &Tensor, y: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_apply_xbf16_yf32(p(x), p(post), p(y), r as i32, st()) }, "hc_apply_xbf16_yf32");
}
pub fn hc_norm_bf16_xbf16(x: &Tensor, r: i64, w1: &Tensor, n: &Tensor) {
    ok(unsafe { qwen4_hc_norm_bf16_xbf16(p(x), r as i32, p(w1), p(n), st()) }, "hc_norm_bf16_xbf16");
}
pub fn hc_apply_norm_bf16_xbf16_yf32(x: &Tensor, post: &Tensor, y: &Tensor, w1: &Tensor, n: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_apply_norm_bf16_xbf16_yf32(p(x), p(post), p(y), p(w1), p(n), r as i32, st()) }, "hc_apply_norm_bf16_xbf16_yf32");
}
pub fn hc_apply_norm_bf16_xbf16_ybf16(x: &Tensor, post: &Tensor, y: &Tensor, w1: &Tensor, n: &Tensor, r: i64) {
    ok(unsafe { qwen4_hc_apply_norm_bf16_xbf16_ybf16(p(x), p(post), p(y), p(w1), p(n), r as i32, st()) }, "hc_apply_norm_bf16_xbf16_ybf16");
}

// ---- PLE ----
pub fn ple_decode_fp8(packed: &Tensor, weight_scale: f32, emb: &Tensor, r: i64) {
    ok(unsafe { qwen4_ple_decode_fp8(p(packed), weight_scale, p(emb), r as i32, st()) }, "ple_decode_fp8");
}
#[allow(clippy::too_many_arguments)]
pub fn ple_apply(x: &Tensor, key: &Tensor, value: &Tensor, nk1: &Tensor, nq1: &Tensor, nc1: &Tensor,
                 conv: &Tensor, win: &Tensor, gated: &Tensor, nrm: &Tensor, r: i64) {
    ok(unsafe { qwen4_ple_apply(p(x), p(key), p(value), p(nk1), p(nq1), p(nc1), p(conv), p(win), p(gated), p(nrm), r as i32, st()) }, "ple_apply");
}
pub fn ple_commit(win: &Tensor, nrm: &Tensor, n: i64, nd: Option<&Tensor>) {
    ok(unsafe { qwen4_ple_commit(p(win), p(nrm), n as i32, opt(nd), st()) }, "ple_commit");
}

// ---- GDN ----
pub fn gdn_conv_segs(x: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor) {
    ok(unsafe { qwen4_gdn_conv_segs(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y), st()) }, "gdn_conv_segs");
}
pub fn gdn_conv_segs_bf16(x: &Tensor, sg: &Segs, w: &Tensor, y: &Tensor) {
    ok(unsafe { qwen4_gdn_conv_segs_bf16(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), p(w), p(y), st()) }, "gdn_conv_segs_bf16");
}
pub fn gdn_conv_commit_segs(x: &Tensor, sg: &Segs, nd: Option<&Tensor>) {
    ok(unsafe { qwen4_gdn_conv_commit_segs(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), st()) }, "gdn_conv_commit_segs");
}
pub fn gdn_conv_commit_segs_bf16(x: &Tensor, sg: &Segs, nd: Option<&Tensor>) {
    ok(unsafe { qwen4_gdn_conv_commit_segs_bf16(p(x), x.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), st()) }, "gdn_conv_commit_segs_bf16");
}
pub fn gdn_pend_copy(y: &Tensor, ab: &Tensor, sg: &Segs, nd: Option<&Tensor>, pp: &[[usize; 3]], rows: i64) {
    let (py, pab, pn): (Vec<usize>, Vec<usize>, Vec<usize>) = (
        pp.iter().map(|p| p[0]).collect(),
        pp.iter().map(|p| p[1]).collect(),
        pp.iter().map(|p| p[2]).collect(),
    );
    ok(unsafe { qwen4_gdn_pend_copy(p(y), p(ab), ab.stride()[0], sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), opt(nd),
                                    py.as_ptr(), pab.as_ptr(), pn.as_ptr(), rows as i32, st()) }, "gdn_pend_copy");
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor,
                      sg: &Segs, nd: Option<&Tensor>, out: Option<&Tensor>, write: bool) {
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen4_gdn_ws_bytes(rows) } as i64], (tch::Kind::Uint8, y.device()));
    ok(unsafe { qwen4_gdn_recur_segs(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm),
                                     sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), opt(out), write as i32, p(&ws), st()) }, "gdn_recur_segs");
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_bf16(y: &Tensor, ab_bf16: &Tensor, z_bf16: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor,
                           sg: &Segs, nd: Option<&Tensor>, out_bf16: Option<&Tensor>, write: bool) {
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen4_gdn_ws_bytes_bf16(rows) } as i64], (tch::Kind::Uint8, y.device()));
    ok(unsafe { qwen4_gdn_recur_segs_bf16(p(y), p(ab_bf16), ab_bf16.stride()[0], p(z_bf16), z_bf16.stride()[0], p(a_log), p(dt_bias), p(norm),
                                          sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), opt(out_bf16), write as i32, p(&ws), st()) }, "gdn_recur_segs_bf16");
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_segs_p(y: &Tensor, ab: &Tensor, z: &Tensor, a_log: &Tensor, dt_bias: &Tensor, norm: &Tensor,
                        sg: &Segs, nd: Option<&Tensor>, out: Option<&Tensor>, write: bool, pp: &[[usize; 3]]) {
    let (py, pab, pn): (Vec<usize>, Vec<usize>, Vec<usize>) = (
        pp.iter().map(|p| p[0]).collect(),
        pp.iter().map(|p| p[1]).collect(),
        pp.iter().map(|p| p[2]).collect(),
    );
    let rows = sg.r0.iter().zip(&sg.t).map(|(a, b)| a + b).max().unwrap_or(0);
    let ws = Tensor::empty([unsafe { qwen4_gdn_ws_bytes(rows) } as i64], (tch::Kind::Uint8, y.device()));
    ok(unsafe { qwen4_gdn_recur_segs_p(p(y), p(ab), ab.stride()[0], p(z), z.stride()[0], p(a_log), p(dt_bias), p(norm),
                                       sg.n(), sg.r0.as_ptr(), sg.t.as_ptr(), sg.s.as_ptr(), opt(nd), opt(out), write as i32, p(&ws),
                                       py.as_ptr(), pab.as_ptr(), pn.as_ptr(), st()) }, "gdn_recur_segs_p");
}

// ---- QSA ----
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep(qp: &Tensor, kp: &Tensor, vp: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor,
                qn: &Tensor, kn: &Tensor, iqn: &Tensor, q: &Tensor, gate: &Tensor,
                kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, qi: &Tensor, ring: &Tensor,
                mtab: Option<&Tensor>, mctl: Option<&Tensor>) {
    ok(unsafe { qwen4_qsa_prep(p(qp), qp.stride()[0], p(kp), kp.stride()[0], p(vp), vp.stride()[0], p(ip), ip.stride()[0],
                               r as i32, p(pos0), p(qn), p(kn), p(iqn),
                               p(q), p(gate), p(kc), p(ks), p(vc), p(vs), p(qi), p(ring), opt(mtab), opt(mctl), st()) }, "qsa_prep");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep_bf16(qp: &Tensor, kp: &Tensor, vp: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor,
                     qn: &Tensor, kn: &Tensor, iqn: &Tensor, q: &Tensor, gate: &Tensor,
                     kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, qi: &Tensor, ring: &Tensor,
                     mtab: Option<&Tensor>, mctl: Option<&Tensor>) {
    ok(unsafe { qwen4_qsa_prep_bf16(p(qp), qp.stride()[0], p(kp), kp.stride()[0], p(vp), vp.stride()[0], p(ip), ip.stride()[0],
                                    r as i32, p(pos0), p(qn), p(kn), p(iqn),
                                    p(q), p(gate), p(kc), p(ks), p(vc), p(vs), p(qi), p(ring), opt(mtab), opt(mctl), st()) }, "qsa_prep_bf16");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_pool(ring: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor, ikn: &Tensor, pooled: &Tensor,
                mtab: Option<&Tensor>, mctl: Option<&Tensor>) {
    ok(unsafe { qwen4_qsa_pool(p(ring), p(ip), ip.stride()[0], r as i32, p(pos0), p(ikn), p(pooled), opt(mtab), opt(mctl), st()) }, "qsa_pool");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_pool_bf16(ring: &Tensor, ip: &Tensor, r: i64, pos0: &Tensor, ikn: &Tensor, pooled: &Tensor,
                     mtab: Option<&Tensor>, mctl: Option<&Tensor>) {
    ok(unsafe { qwen4_qsa_pool_bf16(p(ring), p(ip), ip.stride()[0], r as i32, p(pos0), p(ikn), p(pooled), opt(mtab), opt(mctl), st()) }, "qsa_pool_bf16");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_select(qi: &Tensor, pooled: &Tensor, r: i64, pos0: &Tensor, scores: &Tensor, ld: i64, sel: &Tensor, cnt: &Tensor, sel_ld: i64) {
    ok(unsafe { qwen4_qsa_select(p(qi), p(pooled), r as i32, p(pos0), p(scores), ld as i32, p(sel), p(cnt), sel_ld as i32, st()) }, "qsa_select");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_attn(q: &Tensor, r: i64, pos0: &Tensor, sel: Option<(&Tensor, &Tensor, i64)>,
                kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, gate: &Tensor,
                ml: &Tensor, acc: &Tensor, splits: i64, out: &Tensor) {
    let (sp, cp, ld) = sel.map_or((std::ptr::null_mut(), std::ptr::null_mut(), 0), |(s, c, l)| (p(s), p(c), l as i32));
    ok(unsafe { qwen4_qsa_attn(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(ks), p(vc), p(vs), p(gate),
                               p(ml), p(acc), splits as i32, p(out), st()) }, "qsa_attn");
}
#[allow(clippy::too_many_arguments)]
pub fn qsa_attn_bf16(q: &Tensor, r: i64, pos0: &Tensor, sel: Option<(&Tensor, &Tensor, i64)>,
                     kc: &Tensor, ks: &Tensor, vc: &Tensor, vs: &Tensor, gate: &Tensor, out_bf16: &Tensor) {
    let (sp, cp, ld) = sel.map_or((std::ptr::null_mut(), std::ptr::null_mut(), 0), |(s, c, l)| (p(s), p(c), l as i32));
    ok(unsafe { qwen4_qsa_attn_bf16(p(q), r as i32, p(pos0), sp, cp, ld, p(kc), p(ks), p(vc), p(vs), p(gate), p(out_bf16), st()) }, "qsa_attn_bf16");
}

// ---- NVFP4 / FP8 / BF16 linear & MoE ----
pub fn quant_nvfp4_bf16(w: &Tensor, n: i64, k: i64, scale2: f32, codes: &Tensor, scales: &Tensor) {
    ok(unsafe { qwen4_quant_nvfp4_bf16(p(w), n as i32, k as i32, scale2, p(codes), p(scales), st()) }, "quant_nvfp4_bf16");
}
pub fn quant_fp8_bf16(w: &Tensor, n: i64, k: i64, q: &Tensor, row_scale: &Tensor) {
    ok(unsafe { qwen4_quant_fp8_bf16(p(w), n as i32, k as i32, p(q), p(row_scale), st()) }, "quant_fp8_bf16");
}
pub fn gemv_ws_bytes(m: i64, n: i64, k: i64) -> i64 { unsafe { qwen4_gemv_ws_bytes(m as i32, n as i32, k as i32) as i64 } }
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_gemv(x: &Tensor, m: i64, w: &Tensor, s: &Tensor, scale2: f32, k: i64, n: i64, y: &Tensor, ws: Option<&Tensor>) {
    ok(unsafe { qwen4_nvfp4_gemv(p(x), m as i32, p(w), p(s), scale2, k as i32, n as i32, p(y), opt(ws), st()) }, "nvfp4_gemv");
}
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv(x: &Tensor, m: i64, q: &Tensor, row_scale: &Tensor, k: i64, n: i64, y: &Tensor, ws: Option<&Tensor>) {
    ok(unsafe { qwen4_fp8_gemv(p(x), m as i32, p(q), p(row_scale), k as i32, n as i32, p(y), opt(ws), st()) }, "fp8_gemv");
}
pub fn bf16_gemv(x: &Tensor, m: i64, w: &Tensor, k: i64, n: i64, y: &Tensor) {
    ok(unsafe { qwen4_bf16_gemv(p(x), m as i32, p(w), k as i32, n as i32, p(y), st()) }, "bf16_gemv");
}
#[allow(clippy::too_many_arguments)]
pub fn hc_down_nvfp4_mid2(x: &Tensor, m: i64, w: &Tensor, s: &Tensor, scale2: f32, k: i64, n: i64,
                          t_out: &Tensor, post_out: Option<&Tensor>, inject: bool, ws: &Tensor) {
    ok(unsafe { qwen4_hc_down_nvfp4_mid2(p(x), m as i32, p(w), p(s), scale2, k as i32, n as i32,
                                         p(t_out), opt(post_out), inject as i32, p(ws), st()) }, "hc_down_nvfp4_mid2");
}
#[allow(clippy::too_many_arguments)]
pub fn hc_upmix_nvfp4(t: &Tensor, m: i64, w: &Tensor, s: &Tensor, scale2: f32, n_in: &Tensor, mixed: &Tensor) {
    ok(unsafe { qwen4_hc_upmix_nvfp4(p(t), m as i32, p(w), p(s), scale2, p(n_in), p(mixed), st()) }, "hc_upmix_nvfp4");
}
#[allow(clippy::too_many_arguments)]
pub fn hc_down_fp8_mid2(x: &Tensor, m: i64, q: &Tensor, row_scale: &Tensor, n: i64,
                        t_out: &Tensor, post_out: Option<&Tensor>, inject: bool) {
    ok(unsafe { qwen4_hc_down_fp8_mid2(p(x), m as i32, p(q), p(row_scale), n as i32,
                                       p(t_out), opt(post_out), inject as i32, st()) }, "hc_down_fp8_mid2");
}
pub fn hc_upmix_fp8(t: &Tensor, m: i64, q: &Tensor, row_scale: &Tensor, n_in: &Tensor, mixed: &Tensor) {
    ok(unsafe { qwen4_hc_upmix_fp8(p(t), m as i32, p(q), p(row_scale), p(n_in), p(mixed), st()) }, "hc_upmix_fp8");
}
pub fn moe_route(logits: &Tensor, r: i64, idx: &Tensor, w: &Tensor) {
    ok(unsafe { qwen4_moe_route(p(logits), logits.stride()[0], r as i32, p(idx), p(w), st()) }, "moe_route");
}
pub fn moe_route_bf16(logits: &Tensor, r: i64, idx: &Tensor, w: &Tensor) {
    ok(unsafe { qwen4_moe_route_bf16(p(logits), logits.stride()[0], r as i32, p(idx), p(w), st()) }, "moe_route_bf16");
}
pub fn moe_silu_mul(g: &Tensor, u: &Tensor, h: &Tensor) {
    ok(unsafe { qwen4_moe_silu_mul(p(g), p(u), p(h), g.numel() as i64, st()) }, "moe_silu_mul");
}
pub fn moe_silu_mul_packed(gu: &Tensor, h: &Tensor, r: i64, i_dim: i64) {
    ok(unsafe { qwen4_moe_silu_mul_packed(p(gu), p(h), r as i32, i_dim as i32, st()) }, "moe_silu_mul_packed");
}
pub fn moe_silu_mul_packed_bf16(gu: &Tensor, h: &Tensor, r: i64, i_dim: i64) {
    ok(unsafe { qwen4_moe_silu_mul_packed_bf16(p(gu), p(h), r as i32, i_dim as i32, st()) }, "moe_silu_mul_packed_bf16");
}
pub fn moe_gate_scale(gl: &Tensor, col: i64, d: &Tensor, out: &Tensor) {
    ok(unsafe { qwen4_moe_gate_scale(p(gl), gl.stride()[0], col as i32, p(d), p(out), d.size()[0] as i32, d.size()[1] as i32, st()) }, "moe_gate_scale");
}
pub fn moe_gate_scale_bf16(gl: &Tensor, col: i64, d: &Tensor, out: &Tensor) {
    ok(unsafe { qwen4_moe_gate_scale_bf16(p(gl), gl.stride()[0], col as i32, p(d), p(out), d.size()[0] as i32, d.size()[1] as i32, st()) }, "moe_gate_scale_bf16");
}
pub fn moe_use_tc(r: i64) -> bool { unsafe { qwen4_moe_use_tc(r as i32) != 0 } }
pub fn moe_ws_bytes(r: i64) -> i64 { unsafe { qwen4_moe_ws_bytes(r as i32) as i64 } }
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_nvfp4(x: &Tensor, r: i64, idx: &Tensor, rw: &Tensor,
                         w1: &Tensor, s1: &Tensor, g1: &Tensor,
                         w3: &Tensor, s3: &Tensor, g3: &Tensor,
                         w2: &Tensor, s2: &Tensor, g2: &Tensor,
                         add: Option<&Tensor>, out: &Tensor, ws: &Tensor) {
    ok(unsafe { qwen4_moe_experts_nvfp4(p(x), r as i32, p(idx), p(rw),
                                        p(w1), p(s1), p(g1), p(w3), p(s3), p(g3), p(w2), p(s2), p(g2),
                                        opt(add), p(out), p(ws), st()) }, "moe_experts_nvfp4");
}
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_nvfp4_bf16(x_bf16: &Tensor, r: i64, idx: &Tensor, rw: &Tensor,
                              w1: &Tensor, s1: &Tensor, g1: &Tensor,
                              w3: &Tensor, s3: &Tensor, g3: &Tensor,
                              w2: &Tensor, s2: &Tensor, g2: &Tensor,
                              add: Option<&Tensor>, out: &Tensor, ws: &Tensor) {
    ok(unsafe { qwen4_moe_experts_nvfp4_bf16(p(x_bf16), r as i32, p(idx), p(rw),
                                             p(w1), p(s1), p(g1), p(w3), p(s3), p(g3), p(w2), p(s2), p(g2),
                                             opt(add), p(out), p(ws), st()) }, "moe_experts_nvfp4_bf16");
}

// ---- DFlash2 ----
pub fn df_rmsnorm(x: &Tensor, res_in: Option<&Tensor>, w: &Tensor, out: &Tensor, res_out: Option<&Tensor>, r: i64, d: i64) {
    ok(unsafe { qwen4_df_rmsnorm(p(x), opt(res_in), p(w), p(out), opt(res_out), r as i32, d as i32, st()) }, "df_rmsnorm");
}
pub fn df_head_norm_rope(x: &Tensor, w: &Tensor, pos0_dev: &Tensor, out: &Tensor, r: i64, heads: i64) {
    ok(unsafe { qwen4_df_head_norm_rope(p(x), p(w), p(pos0_dev), p(out), r as i32, heads as i32, st()) }, "df_head_norm_rope");
}
pub fn df_kv_append(k: &Tensor, v: &Tensor, ck: &Tensor, cv: &Tensor, meta: &Tensor, n: i64) {
    ok(unsafe { qwen4_df_kv_append(p(k), p(v), p(ck), p(cv), p(meta), n as i32, st()) }, "df_kv_append");
}
pub fn df_kv_advance(meta: &Tensor, n_dev: Option<&Tensor>, n_const: i64) {
    ok(unsafe { qwen4_df_kv_advance(p(meta), opt(n_dev), n_const as i32, st()) }, "df_kv_advance");
}
pub fn df_conv(x: &Tensor, delta: &Tensor, base: &Tensor, side: i32, out: &Tensor, r: i64) {
    ok(unsafe { qwen4_df_conv(p(x), p(delta), p(base), side, p(out), r as i32, st()) }, "df_conv");
}
#[allow(clippy::too_many_arguments)]
pub fn df_attn(q: &Tensor, ck: &Tensor, cv: &Tensor, bk: &Tensor, bv: &Tensor, meta: &Tensor, out: &Tensor, n: i64) {
    ok(unsafe { qwen4_df_attn(p(q), p(ck), p(cv), p(bk), p(bv), p(meta), p(out), n as i32, st()) }, "df_attn");
}
#[allow(clippy::too_many_arguments)]
pub fn df_selector(unary: &Tensor, ids: &Tensor, gate: &Tensor, pred: &Tensor, succ: &Tensor,
                   anchor_dev: &Tensor, out_tokens: &Tensor, n_slots: i64) {
    ok(unsafe { qwen4_df_selector(p(unary), p(ids), p(gate), p(pred), p(succ), p(anchor_dev), p(out_tokens), n_slots as i32, st()) }, "df_selector");
}
pub fn df_topk16(logits: &Tensor, r: i64, v: i64, part_val: &Tensor, part_id: &Tensor, out_val: &Tensor, out_id: &Tensor) {
    ok(unsafe { qwen4_df_topk16(p(logits), r as i32, v as i32, p(part_val), p(part_id), p(out_val), p(out_id), st()) }, "df_topk16");
}
