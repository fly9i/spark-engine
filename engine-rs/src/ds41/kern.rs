//! FFI to the DeepSeek-V4.1-Flash decode kernels (shim/ds41.cu), each checked against the libtorch reference ops of
//! ops.rs by `ds41-kernel-test`.
use crate::rtorch::{Kind, Tensor};

extern "C" {
    fn ds41_fp8_gemv(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mxfp4_gemv(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_act_quant32(x: *const std::ffi::c_void, out: *mut std::ffi::c_void, numel: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_ex(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, xs: i32, rpg: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_bx(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, xs: i32, rpg: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_mx_grouped_q8(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, yq: *mut std::ffi::c_void, ys: *mut std::ffi::c_void, m: i32, n: i32, k: i32, xs: i32, rpg: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_mx_grouped_f32(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, xs: i32, rpg: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_route(logits: *const f32, bias: *const f32, idx: *mut i64, w: *mut f32, t: i32, e: i32, k: i32, scale: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_engram_gate(h: *const std::ffi::c_void, kv: *const std::ffi::c_void, qk: *const f32, qk_stride: i32, out: *mut std::ffi::c_void,
                        t: i32, hc: i32, d: i32, eps: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_win_commit(ring: *mut std::ffi::c_void, kv: *const std::ffi::c_void, pos: *const i64, t: i32, w: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp4_quant(x: *const std::ffi::c_void, y: *mut std::ffi::c_void, n: i64, block: i32, e4m3: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp4_pack(x: *const std::ffi::c_void, y: *mut std::ffi::c_void, rows: i64, d: i32, block: i32, e4m3: i32, row_bytes: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp4_unpack(x: *const std::ffi::c_void, y: *mut std::ffi::c_void, rows: i64, d: i32, block: i32, e4m3: i32, row_bytes: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_swiglu_quant(gu: *const f32, out: *mut std::ffi::c_void, t: i32, i: i32, lim: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_swiglu_quant_fp8(gu: *const f32, q: *mut std::ffi::c_void, s_out: *mut std::ffi::c_void, t: i32, i: i32, lim: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_swiglu_quant_fp8_b16(gu: *const std::ffi::c_void, q: *mut std::ffi::c_void, s_out: *mut std::ffi::c_void, t: i32, i: i32, lim: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_embed_slice_f32(emb: *const std::ffi::c_void, ids: *const i64, out: *mut f32, t: i32, d: i32, v0: i64, vlen: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_embed_slice_b16(emb: *const std::ffi::c_void, ids: *const i64, out: *mut std::ffi::c_void, t: i32, d: i32, v0: i64, vlen: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_act_quant_fp8(x: *const std::ffi::c_void, q: *mut std::ffi::c_void, s: *mut std::ffi::c_void, numel: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_requant_fp8(wq: *const std::ffi::c_void, ws: *const std::ffi::c_void, q: *mut std::ffi::c_void, s: *mut std::ffi::c_void, numel: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemm_mx_ex(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut std::ffi::c_void,
                           m: i32, n: i32, k: i32, bf16out: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemm_mx_grouped(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, groups: i32, bf16out: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemm_mx_grouped_q8(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, yq: *mut std::ffi::c_void, ysc: *mut std::ffi::c_void, m: i32, n: i32, k: i32, groups: i32, ld_out: i32, st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_hc_boundary(x0: *const std::ffi::c_void, x1: *const std::ffi::c_void, x2: *const std::ffi::c_void, res: *const std::ffi::c_void, post: *const f32, comb: *const f32, pre: *const f32, y: *mut std::ffi::c_void, pre_out: *mut std::ffi::c_void,
                        f: *const f32, scale: *const f32, base: *const f32, npre: *mut f32, npost: *mut f32, ncomb: *mut f32, part: *mut f32,
                        t: i32, rows: i32, d: i32, norm_eps: f32, eps: f32, iters: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemm_mx(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32,
                        m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_mx_q(x: *const std::ffi::c_void, aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void,
                          ws: *const std::ffi::c_void, y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, ob16: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_gemv_mx_init() -> i32;
    fn ds41_fp8_gemv_mx_smem_max() -> usize;
    fn ds41_quant_mxfp4_dense_bf16(w_bf16: *const std::ffi::c_void, w_pack: *mut std::ffi::c_void, s_pack: *mut std::ffi::c_void, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_quant_mxfp4_dense_fp8(w_fp8: *const std::ffi::c_void, s_fp8: *const std::ffi::c_void, w_pack: *mut std::ffi::c_void, s_pack: *mut std::ffi::c_void, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mxfp4_gemv_mx_q(x: *const std::ffi::c_void, aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void,
                            ws: *const std::ffi::c_void, y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, ob16: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_bf16_gemv_mx(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_moe_mx_ws_bytes(r: i32, i: i32, topk: i32, e: i32) -> usize;
    fn ds41_moe_mx_set_s2(on: i32);
    fn rs_lt_rows_find(w: *const f32, full: i32, n: i32, k: i32, verbose: i32) -> i32;
    fn rs_lt_rows_mm(x: *const f32, w: *const f32, y: *mut f32, full: i32, m: i32, n: i32, k: i32) -> i32;
    fn rs_lt_bf16_f32_warm(n: i32, k: i32) -> i32;
    fn rs_lt_mxfp8_warm(n: i32, k: i32, bf16out: i32) -> i32;
    fn rs_lt_mxfp8_grouped_q8_warm(g: i32, n: i32, k: i32) -> i32;
    fn rs_lt_bf16_f32_safe(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    fn ds41_d2h(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, n: usize, st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_moe_mx_slot(xq: *const std::ffi::c_void, xs: *const std::ffi::c_void, r: i32, idx: *const i64, rw: *const f32, w1: *const std::ffi::c_void,
                        s1: *const std::ffi::c_void, w3: *const std::ffi::c_void, s3: *const std::ffi::c_void, w2: *const std::ffi::c_void,
                        s2: *const std::ffi::c_void, slot_of_e: *const i32, i: i32, add: *const f32, y: *mut f32, ws: *mut std::ffi::c_void,
                        topk: i32, e: i32, skip: i32, st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_moe_mx_slot_s2(xq: *const std::ffi::c_void, xs: *const std::ffi::c_void, r: i32, idx: *const i64, rw: *const f32,
                           w1: *const std::ffi::c_void, d1: *const std::ffi::c_void, c1: *const std::ffi::c_void, r1: *const std::ffi::c_void,
                           w3: *const std::ffi::c_void, d3: *const std::ffi::c_void, c3: *const std::ffi::c_void, r3: *const std::ffi::c_void,
                           w2: *const std::ffi::c_void, d2: *const std::ffi::c_void, c2: *const std::ffi::c_void, r2: *const std::ffi::c_void,
                           slot_of_e: *const i32, i: i32, add: *const f32, y: *mut f32, ws: *mut std::ffi::c_void,
                           topk: i32, e: i32, skip: i32, st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_moe_mx_ex(xq: *const std::ffi::c_void, xs: *const std::ffi::c_void, r: i32, idx: *const i64, rw: *const f32, w1: *const std::ffi::c_void,
                      s1: *const std::ffi::c_void, w3: *const std::ffi::c_void, s3: *const std::ffi::c_void, w2: *const std::ffi::c_void,
                      s2: *const std::ffi::c_void, i: i32, add: *const f32, y: *mut f32, ws: *mut std::ffi::c_void, topk: i32, e: i32, skip: i32,
                      st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_markov_step_fin(packet: *const f32, world: i32, b: i32, emb: *const std::ffi::c_void, conf_m: *const f32, rank_dim: i32,
                            cf_x: *const f32, blk: i32, j: i32, next_out: *mut i64, out_j: *mut f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_compress_r2_rmsn(items: *const CompR2Item, n_items: i32, w: *const std::ffi::c_void, y: *mut std::ffi::c_void, eps: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_moe_mx_combine_rows(ws: *mut std::ffi::c_void, r: i32, i: i32, topk: i32, e: i32, add: *const f32, y: *mut f32, r0: i32, nr: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_moe_mx_col_passes(r: i32, topk: i32, e: i32) -> i32;
    fn ds41_moe_mx_ws_ptrs(ws: *mut std::ffi::c_void, r: i32, i: i32, topk: i32, e: i32, out: *mut *mut f32, pairmap: *mut *mut i32) -> i32;
    fn ds41_moe_mx_pair_b16(r: i32, topk: i32, e: i32) -> i32;
    fn ds41_moe_mx_combine(ws: *mut std::ffi::c_void, r: i32, i: i32, topk: i32, e: i32, add: *const f32, y: *mut f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_moe_mx_combine_b16(ws: *mut std::ffi::c_void, r: i32, i: i32, topk: i32, e: i32, add: *const f32, y_b16: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn rs_stream_fork(n: i32) -> i32;
    fn rs_stream_set(i: i32) -> i32;
    fn rs_stream_join(n: i32) -> i32;
    fn ds41_moe_mx(xq: *const std::ffi::c_void, xs: *const std::ffi::c_void, r: i32, idx: *const i64, rw: *const f32, w1: *const std::ffi::c_void,
                   s1: *const std::ffi::c_void, w3: *const std::ffi::c_void, s3: *const std::ffi::c_void, w2: *const std::ffi::c_void,
                   s2: *const std::ffi::c_void, i: i32, add: *const f32, y: *mut f32, ws: *mut std::ffi::c_void, topk: i32, e: i32,
                   st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_mm_grouped_bf16(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, groups: i32, xs: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_mm_grouped_q8(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, yq: *mut std::ffi::c_void, ysc: *mut std::ffi::c_void, m: i32, n: i32, k: i32, groups: i32, xs: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_mm_grouped_q8_strided(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, yq: *mut std::ffi::c_void, ysc: *mut std::ffi::c_void, m: i32, n: i32, k: i32, groups: i32, xs: i32, ys: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_fp8_mm(x: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_slices(t: i32, d: i32) -> i32;
    fn ds41_hc_mix_as(h: *const std::ffi::c_void, f: *const f32, scale: *const f32, base: *const f32, pre: *mut f32, post: *mut f32, comb: *mut f32,
                      part: *mut f32, t: i32, rows: i32, d: i32, norm_eps: f32, eps: f32, iters: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_mix(h: *const std::ffi::c_void, f: *const f32, scale: *const f32, base: *const f32, pre: *mut f32, post: *mut f32, comb: *mut f32,
                   part: *mut f32, t: i32, d: i32, norm_eps: f32, eps: f32, iters: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_pre(h: *const std::ffi::c_void, pre: *const f32, out: *mut std::ffi::c_void, t: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_post(x: *const std::ffi::c_void, res: *const std::ffi::c_void, post: *const f32, comb: *const f32, y: *mut std::ffi::c_void, t: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_post_pre(x: *const std::ffi::c_void, res: *const std::ffi::c_void, post: *const f32, comb: *const f32, pre: *const f32, y: *mut std::ffi::c_void, pre_out: *mut std::ffi::c_void, t: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_hc_post_pre_sum(x0: *const std::ffi::c_void, x1: *const std::ffi::c_void, x2: *const std::ffi::c_void, res: *const std::ffi::c_void, post: *const f32, comb: *const f32, pre: *const f32, y: *mut std::ffi::c_void, pre_out: *mut std::ffi::c_void, t: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_index_score_cand(q: *const std::ffi::c_void, k: *const std::ffi::c_void, k_packed: i32, w: *const std::ffi::c_void, pos: *const i64, ratio: i32, cand: *const bool, out: *mut std::ffi::c_void, t: i32, tc: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_index_score(q: *const std::ffi::c_void, k: *const std::ffi::c_void, k_packed: i32, w: *const std::ffi::c_void, pos: *const i64, ratio: i32, out: *mut std::ffi::c_void,
                        t: i32, tc: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mxf4_indexer_supported() -> i32;
    fn ds41_index_score_mxf4(q_pack: *const std::ffi::c_void, k_pack: *const std::ffi::c_void, w: *const std::ffi::c_void, pos: *const i64, ratio: i32, out: *mut std::ffi::c_void, t: i32, tc: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_index_score_cand_blocks_mxf4(q_pack: *const std::ffi::c_void, k_pack: *const std::ffi::c_void, w: *const std::ffi::c_void, pos: *const i64, ratio: i32, cand_blocks: *const i32, m: i32, blk_sz: i32, out_compact: *mut std::ffi::c_void, t: i32, tc: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_block_max_bf16(score: *const std::ffi::c_void, t: i32, tc: i32, blk: i32, out: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mark_last_block_bf16(bs: *mut std::ffi::c_void, lens: *const i64, t: i32, nb: i32, blk: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_cand_map_idx(sel: *const i64, cand_blocks: *const i32, pos: *const i64, ratio: i32, t: i32, m: i32, blk_sz: i32, tc: i32, k: i32, offset: i64, out: *mut i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn(q: *const std::ffi::c_void, a: *const std::ffi::c_void, na: i32, b: *const std::ffi::c_void, nb: i32, c: *const std::ffi::c_void, c_packed: i32,
                        w: i32, start: i64, lo: i64, pos: *const i64, idx: *const i64, sink: *const f32, out: *mut std::ffi::c_void,
                        t: i32, h: i32, k: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_raq(q: *const std::ffi::c_void, a: *const std::ffi::c_void, na: i32, b: *const std::ffi::c_void, nb: i32, c: *const std::ffi::c_void, c_packed: i32,
                            w: i32, start: i64, lo: i64, pos: *const i64, idx: *const i64, sink: *const f32, freqs: *const f32, out: *mut std::ffi::c_void,
                            t: i32, h: i32, k: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_ws_bytes(t: i32, h: i32) -> usize;
    fn ds41_topk_idx(score: *const std::ffi::c_void, pos: *const i64, ratio: i32, t: i32, tc: i32, k: i32, offset: i64, out: *mut i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_multi(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, out: *mut std::ffi::c_void,
                              h: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_raq_q8(q: *const std::ffi::c_void, a: *const std::ffi::c_void, na: i32, b: *const std::ffi::c_void, nb: i32,
                               c: *const std::ffi::c_void, c_packed: i32, w: i32, start: i64, lo: i64, pos: *const i64, idx: *const i64, sink: *const f32, freqs: *const f32,
                               oq: *mut std::ffi::c_void, os: *mut std::ffi::c_void, t: i32, h: i32, k: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_multi_raq(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, freqs: *const f32, out: *mut std::ffi::c_void,
                                  h: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_multi_raq_q8(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, freqs: *const f32, oq: *mut std::ffi::c_void, os: *mut std::ffi::c_void,
                                     h: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_bf16_gemv(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rms_norm(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut std::ffi::c_void, rows: i32, n: i32, eps: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rms_norm_cl(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut std::ffi::c_void, rows: i32, n: i32, eps: f32, cl: *const std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rms_norm_cl_q8(x: *const std::ffi::c_void, w: *const std::ffi::c_void, y: *mut std::ffi::c_void, yq: *mut std::ffi::c_void, ys: *mut std::ffi::c_void, rows: i32, pad_rows: i32, n: i32, x_ld: i32, eps: f32, cl: *const std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_f32_to_act_quant_fp8(x: *const f32, q: *mut std::ffi::c_void, s: *mut std::ffi::c_void, rows: i32, n: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rmsn_rope_act_quant_strided(x: *const std::ffi::c_void, x_ld: i32, w: *const std::ffi::c_void, pos: *const i64, freqs: *const f32, out: *mut std::ffi::c_void, rows: i32, d: i32, rd: i32, eps: f32, inverse: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mtp_seed_kv_commit(kv_all: *const std::ffi::c_void, ws: *const *const std::ffi::c_void, freqs: *const *const f32, wins: *const *mut std::ffi::c_void, rows: i32, n_mtp: i32, d: i32, rd: i32, pos0: i64, window: i64, eps: f32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rope(x: *const std::ffi::c_void, pos: *const i64, freqs: *const f32, y: *mut std::ffi::c_void, rows: i32, h: i32, d: i32, rd: i32, inverse: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rope_act_quant(x: *const std::ffi::c_void, pos: *const i64, freqs: *const f32, y: *mut std::ffi::c_void, rows: i32, h: i32, d: i32, rd: i32, inverse: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_rope_act_quant_q8(x: *const std::ffi::c_void, pos: *const i64, freqs: *const f32, oq: *mut std::ffi::c_void, os: *mut std::ffi::c_void, rows: i32, h: i32, d: i32, rd: i32, inverse: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_bias_silu_bf16(x: *const f32, b: *const f32, out: *mut std::ffi::c_void, rows: i32, cols: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_axpy_bias(base: *const f32, delta: *const f32, b: *const f32, out: *mut f32, alpha: f32, rows: i32, cols: i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_moe_ws_bytes(r: i32, i: i32, topk: i32, e: i32) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn ds41_moe(xq: *const std::ffi::c_void, r: i32, idx: *const i64, rw: *const f32, w1: *const std::ffi::c_void, s1: *const std::ffi::c_void,
                w3: *const std::ffi::c_void, s3: *const std::ffi::c_void, w2: *const std::ffi::c_void, s2: *const std::ffi::c_void, i: i32,
                add: *const f32, y: *mut f32, ws: *mut std::ffi::c_void, topk: i32, e: i32, st: *mut std::ffi::c_void) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}

/// act_quant (UE8M0 per 32) of a contiguous BF16 tensor, returned dequantized (BF16).
pub fn act_quant(x: &Tensor) -> Tensor {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let out = Tensor::empty_like(&x);
    assert_eq!(unsafe { ds41_act_quant32(x.data_ptr(), out.data_ptr(), x.numel() as i64, rs_current_stream()) }, 0, "ds41_act_quant32");
    out
}

/// y [m, n] FP32 = x [m, k] (BF16, already act-quantized) . W^T for W FP8 E4M3 [n, k] (Uint8 bytes) with E8M0 [n/32, k/32].
pub fn fp8_gemv(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    assert_eq!(unsafe { ds41_fp8_gemv(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_fp8_gemv");
    y
}

/// y [m, n] FP32 = x [m, k] . W^T for BF16 W [n, k] and m <= 16 (FP32 products and sums, as the official FP32 head).
/// A weight registered with `c12_register` is read from its C12 coding (shim/c12.cu c12_gemv_f32: 12 of 16 bits, the
/// same FMA sequence and reduction as ds41_bf16_gemv on the exact BF16 values: bitwise equal, L0).
pub fn bf16_gemv(x: &Tensor, w: &Tensor) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    if m > 8 && c12_lookup(w).is_none() {
        // (the BF16 kernel takes up to 8 rows)
        let parts: Vec<Tensor> = (0..m).step_by(8).map(|r| bf16_gemv(&x.narrow(0, r, 8.min(m - r)), w)).collect();
        return Tensor::cat(&parts, 0);
    }
    if let Some(c) = c12_lookup(w) {
        extern "C" { fn glm53_c12_gemv_f32_cuda(x: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
            ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, pdl: i32, st: *mut std::ffi::c_void) -> i32;
            fn ds41_pdl_enabled() -> i32; }
        assert_eq!(unsafe { glm53_c12_gemv_f32_cuda(x.data_ptr(), c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(),
            c[5].data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, ds41_pdl_enabled(), rs_current_stream()) }, 0, "c12_gemv_f32");
        return y;
    }
    assert_eq!(unsafe { ds41_bf16_gemv(x.data_ptr(), w.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_bf16_gemv");
    y
}

/// DS41_C12 (default on; 0 off): the decode-sized BF16 GEMVs (head, routers, compressor / indexer projections, the
/// draft's Markov head) read a C12 coding of the weight; the BF16 source stays for the prefill-sized FP32 matmuls.
pub fn c12_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_C12").map_or(true, |v| v != "0")) }
type C12Parts = [Tensor; 6];
/// Standalone C12 weight coding (allows dropping the original BF16 source tensor, e.g. `Model::head`, to reclaim 441-662 MB/rank).
pub struct C12Weight {
    parts: C12Parts,
    pub n: i64,
    pub k: i64,
}
impl C12Weight {
    fn shallow_parts(&self) -> C12Parts {
        [self.parts[0].shallow_clone(), self.parts[1].shallow_clone(), self.parts[2].shallow_clone(),
         self.parts[3].shallow_clone(), self.parts[4].shallow_clone(), self.parts[5].shallow_clone()]
    }
}
pub fn c12_encode_owned(w: &Tensor) -> Option<(C12Weight, i64)> {
    if !c12_on() || w.kind() != Kind::BFloat16 || w.dim() != 2 || !w.is_contiguous() || !w.device().is_cuda() { return None; }
    let (n, k) = (w.size()[0], w.size()[1]);
    if n % 16 != 0 || k % 256 != 0 { return None; }
    let p = crate::c12::encode_parts(w);
    extern "C" { fn glm53_c12_verify_exact_cuda(src: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
        ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, n: i32, k: i32, bad: *mut u64, st: *mut std::ffi::c_void) -> i32; }
    let bad = Tensor::zeros([1], (Kind::Int64, w.device()));
    assert_eq!(unsafe { glm53_c12_verify_exact_cuda(w.data_ptr(), p[0].data_ptr(), p[1].data_ptr(), p[2].data_ptr(), p[3].data_ptr().cast(), p[4].data_ptr().cast(),
        p[5].data_ptr(), n as i32, k as i32, bad.data_ptr().cast(), rs_current_stream()) }, 0, "c12_verify_exact");
    let b = bad.int64_value(&[0]);
    assert_eq!(b, 0, "DS41 C12: {b} decoded weights of [{n}, {k}] differ from the BF16 source");
    let bytes: i64 = p.iter().map(|t| t.numel() as i64 * t.kind().elt_size_in_bytes() as i64).sum();
    Some((C12Weight { parts: p, n, k }, bytes))
}
pub fn bf16_gemv_c12(x: &Tensor, w: &C12Weight) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    assert_eq!(k, w.k, "bf16_gemv_c12 k mismatch");
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, w.n], (Kind::Float, x.device()));
    extern "C" { fn glm53_c12_gemv_f32_cuda(x: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
        ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, y: *mut f32, m: i32, n: i32, k: i32, pdl: i32, st: *mut std::ffi::c_void) -> i32;
        fn ds41_pdl_enabled() -> i32; }
    let c = &w.parts;
    assert_eq!(unsafe { glm53_c12_gemv_f32_cuda(x.data_ptr(), c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(),
        c[5].data_ptr(), y.data_ptr() as *mut f32, m as i32, w.n as i32, k as i32, ds41_pdl_enabled(), rs_current_stream()) }, 0, "c12_gemv_f32");
    y
}
/// Codings keyed by (data pointer, rows, cols) of the BF16 source; process lifetime (the sources live as long).
fn c12_map() -> &'static std::sync::Mutex<std::collections::HashMap<(usize, i64, i64), C12Parts>> {
    static M: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(usize, i64, i64), C12Parts>>> = std::sync::OnceLock::new();
    M.get_or_init(Default::default)
}
fn c12_lookup(w: &Tensor) -> Option<C12Parts> {
    if !c12_on() || w.dim() != 2 { return None; }
    let key = (w.data_ptr() as usize, w.size()[0], w.size()[1]);
    c12_map().lock().unwrap().get(&key).map(|p| [p[0].shallow_clone(), p[1].shallow_clone(), p[2].shallow_clone(), p[3].shallow_clone(), p[4].shallow_clone(), p[5].shallow_clone()])
}
/// Encode a BF16 [n, k] weight for `bf16_gemv` (n % 16 == 0, k % 256 == 0, contiguous; others are skipped) and prove
/// at load that every decoded weight equals its BF16 bits. Returns the coded bytes (0 when skipped).
pub fn c12_register(w: &Tensor) -> i64 {
    if !c12_on() || w.kind() != Kind::BFloat16 || w.dim() != 2 || !w.is_contiguous() || !w.device().is_cuda() { return 0; }
    let (n, k) = (w.size()[0], w.size()[1]);
    if n % 16 != 0 || k % 256 != 0 { return 0; }
    let key = (w.data_ptr() as usize, n, k);
    if c12_map().lock().unwrap().contains_key(&key) { return 0; }
    let p = crate::c12::encode_parts(w);
    extern "C" { fn glm53_c12_verify_exact_cuda(src: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
        ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, n: i32, k: i32, bad: *mut u64, st: *mut std::ffi::c_void) -> i32; }
    let bad = Tensor::zeros([1], (Kind::Int64, w.device()));
    assert_eq!(unsafe { glm53_c12_verify_exact_cuda(w.data_ptr(), p[0].data_ptr(), p[1].data_ptr(), p[2].data_ptr(), p[3].data_ptr().cast(), p[4].data_ptr().cast(),
        p[5].data_ptr(), n as i32, k as i32, bad.data_ptr().cast(), rs_current_stream()) }, 0, "c12_verify_exact");
    let b = bad.int64_value(&[0]);
    assert_eq!(b, 0, "DS41 C12: {b} decoded weights of [{n}, {k}] differ from the BF16 source");
    let bytes: i64 = p.iter().map(|t| t.numel() as i64 * t.kind().elt_size_in_bytes() as i64).sum();
    c12_map().lock().unwrap().insert(key, p);
    bytes
}

/// DS41_MARKOV_FUSED (default on; 0 off): fuse Markov head C12 GEMV (K = 256) + head logits addition + Gumbel top-1
/// argmax into one kernel pass (bitwise identical to bf16_gemv + logits + rs_gumbel_argmax_packet).
pub fn markov_fused_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_MARKOV_FUSED").map_or(true, |v| v != "0")) }
#[allow(clippy::too_many_arguments)]
pub fn c12_markov_argmax(
    emb: &Tensor, w: &Tensor, logits: &Tensor, blk: i64, step_j: i64, start: i64,
    temps: &Tensor, keys: &Tensor, packet: &Tensor, world: i64, rank: i64,
) -> bool {
    if !markov_fused_on() { return false; }
    let Some(c) = c12_lookup(w) else { return false; };
    let (m, k) = (emb.size()[0], emb.size()[1]);
    let n = w.size()[0];
    if !(1..=8).contains(&m) || k != 256 || n % 16 != 0 { return false; }
    if logits.kind() != Kind::Float || !logits.is_contiguous() || logits.size() != [m * blk, n] { return false; }
    let x = emb.to_kind(Kind::BFloat16).contiguous();
    const NB: i64 = 192;
    let part_v = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let part_i = Tensor::empty([m * NB], (Kind::Int, x.device()));
    extern "C" {
        fn glm53_c12_markov_argmax_cuda(
            x: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
            ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, logits: *const f32, blk: i32, step_j: i32,
            m: i32, n: i32, k: i32, start: i64, temps: *const f32, keys: *const u64,
            part_v: *mut f32, part_i: *mut i32, packet: *mut f32, world: i32, rank: i32, nb: i32, pdl: i32,
            st: *mut std::ffi::c_void,
        ) -> i32;
        fn ds41_pdl_enabled() -> i32;
    }
    assert_eq!(unsafe { glm53_c12_markov_argmax_cuda(
        x.data_ptr(), c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(), c[5].data_ptr(),
        logits.data_ptr() as *const f32, blk as i32, step_j as i32, m as i32, n as i32, k as i32, start,
        temps.data_ptr().cast(), keys.data_ptr().cast(), part_v.data_ptr().cast(), part_i.data_ptr().cast(), packet.data_ptr().cast(),
        world as i32, rank as i32, NB as i32, ds41_pdl_enabled(), rs_current_stream()) }, 0, "c12_markov_argmax");
    true
}

/// Fused Markov head C12 GEMV (K = 256) + logits add + Gumbel top-2 argmax (DS41_SPEC_TREE).
/// `b_mod <= m` allows packing primary chain (`0..b_mod`) and alt0 branch (`b_mod..2*b_mod`) in one weight pass.
#[allow(clippy::too_many_arguments)]
pub fn c12_markov_top2(
    emb: &Tensor, w: &Tensor, logits: &Tensor, blk: i64, step_j: i64, b_mod: i64, start: i64,
    temps: &Tensor, keys: &Tensor, packet2: &Tensor, world: i64, rank: i64,
) -> bool {
    if !markov_fused_on() { return false; }
    let Some(c) = c12_lookup(w) else { return false; };
    let (m, k) = (emb.size()[0], emb.size()[1]);
    let n = w.size()[0];
    if !(1..=8).contains(&m) || b_mod < 1 || b_mod > m || k != 256 || n % 16 != 0 { return false; }
    if logits.kind() != Kind::Float || !logits.is_contiguous() || logits.size() != [b_mod * blk, n] { return false; }
    let x = emb.to_kind(Kind::BFloat16).contiguous();
    const NB: i64 = 192;
    let pv1 = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let pi1 = Tensor::empty([m * NB], (Kind::Int, x.device()));
    let pv2 = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let pi2 = Tensor::empty([m * NB], (Kind::Int, x.device()));
    extern "C" {
        fn glm53_c12_markov_top2_cuda(
            x: *const std::ffi::c_void, m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
            ptr: *const i32, col: *const i32, val: *const std::ffi::c_void, logits: *const f32, blk: i32, step_j: i32, b_mod: i32,
            m: i32, n: i32, k: i32, start: i64, temps: *const f32, keys: *const u64,
            pv1: *mut f32, pi1: *mut i32, pv2: *mut f32, pi2: *mut i32, packet2: *mut f32,
            world: i32, rank: i32, nb: i32, pdl: i32, st: *mut std::ffi::c_void,
        ) -> i32;
        fn ds41_pdl_enabled() -> i32;
    }
    assert_eq!(unsafe { glm53_c12_markov_top2_cuda(
        x.data_ptr(), c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(), c[5].data_ptr(),
        logits.data_ptr() as *const f32, blk as i32, step_j as i32, b_mod as i32, m as i32, n as i32, k as i32, start,
        temps.data_ptr().cast(), keys.data_ptr().cast(), pv1.data_ptr().cast(), pi1.data_ptr().cast(), pv2.data_ptr().cast(), pi2.data_ptr().cast(),
        packet2.data_ptr().cast(), world as i32, rank as i32, NB as i32, ds41_pdl_enabled(), rs_current_stream()) }, 0, "c12_markov_top2");
    true
}

/// Fused Markov head MXFP4 quantizer (K = 256 -> 5.9 MB vs 16.6 MB C12 / 22.1 MB BF16).
pub fn markov_fp4_quant(w: &Tensor) -> (Tensor, Tensor) {
    let w = w.to_kind(Kind::BFloat16).contiguous();
    let (n, k) = (w.size()[0], w.size()[1]);
    assert!(k == 256 && n % 16 == 0, "markov_fp4_quant [{n} x {k}]");
    let wq = Tensor::empty([n, 128], (Kind::Uint8, w.device()));
    let ws = Tensor::empty([n, 8], (Kind::Uint8, w.device()));
    extern "C" { fn glm53_markov_fp4_quant_cuda(w: *const std::ffi::c_void, wq: *mut std::ffi::c_void, ws: *mut std::ffi::c_void, n: i32, st: *mut std::ffi::c_void) -> i32; }
    assert_eq!(unsafe { glm53_markov_fp4_quant_cuda(w.data_ptr(), wq.data_ptr(), ws.data_ptr(), n as i32, rs_current_stream()) }, 0, "markov_fp4_quant");
    (wq, ws)
}

/// Exact row-major MXFP4 GEMV fallback for `markov_fp4_quant` weights (`wq [N, 128]`, `ws [N, 8]`, `K = 256`).
/// Native CUDA kernel matching `markov_fp4_argmax_part` FMA + UE8M0 scale + warp reduction bit-for-bit:
/// zero host LUT uploads, zero intermediate tensors, and 100% CUDA Graph capture-safe.
pub fn markov_fp4_gemv(emb: &Tensor, wq: &Tensor, ws: &Tensor) -> Tensor {
    let x = emb.to_kind(Kind::BFloat16).contiguous();
    assert_eq!(x.dim(), 2, "markov_fp4_gemv emb rank");
    let (m, k) = (x.size()[0], x.size()[1]);
    assert!(m >= 1 && k == 256, "markov_fp4_gemv emb [{m} x {k}]");
    assert_eq!(wq.dim(), 2, "markov_fp4_gemv wq rank");
    assert_eq!(ws.dim(), 2, "markov_fp4_gemv ws rank");
    let n = wq.size()[0];
    assert!(
        n > 0 && n % 16 == 0 && wq.size() == [n, 128] && ws.size() == [n, 8]
            && wq.kind() == Kind::Uint8 && ws.kind() == Kind::Uint8
            && wq.is_contiguous() && ws.is_contiguous()
            && wq.device() == x.device() && ws.device() == x.device() && x.device().is_cuda()
            && (x.data_ptr() as usize) % 16 == 0 && (wq.data_ptr() as usize) % 4 == 0,
        "markov_fp4_gemv invalid weights/alignment: wq={:?}/{:?} ws={:?}/{:?} dev={:?} x_ptr={:p} wq_ptr={:p}",
        wq.size(), wq.kind(), ws.size(), ws.kind(), x.device(), x.data_ptr(), wq.data_ptr()
    );
    let out = Tensor::empty([m, n], (Kind::Float, x.device()));
    extern "C" {
        fn glm53_markov_fp4_gemv_cuda(
            x: *const std::ffi::c_void, wq: *const std::ffi::c_void, ws: *const std::ffi::c_void,
            out: *mut f32, m: i32, n: i32, st: *mut std::ffi::c_void,
        ) -> i32;
    }
    assert_eq!(unsafe {
        glm53_markov_fp4_gemv_cuda(x.data_ptr(), wq.data_ptr(), ws.data_ptr(), out.data_ptr().cast(), m as i32, n as i32, rs_current_stream())
    }, 0, "markov_fp4_gemv");
    out
}

/// Fused Markov head MXFP4 GEMV (K = 256) + logits add + Gumbel argmax (L2: drafter only).
#[allow(clippy::too_many_arguments)]
pub fn markov_fp4_argmax(
    emb: &Tensor, wq: &Tensor, ws: &Tensor, logits: &Tensor, blk: i64, step_j: i64, start: i64,
    temps: &Tensor, keys: &Tensor, packet: &Tensor, world: i64, rank: i64,
) -> bool {
    if !markov_fused_on() { return false; }
    let (m, k) = (emb.size()[0], emb.size()[1]);
    let n = wq.size()[0];
    if !(1..=8).contains(&m) || k != 256 || n % 16 != 0 { return false; }
    if logits.kind() != Kind::Float || !logits.is_contiguous() || logits.size() != [m * blk, n] { return false; }
    let x = emb.to_kind(Kind::BFloat16).contiguous();
    const NB: i64 = 192;
    let part_v = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let part_i = Tensor::empty([m * NB], (Kind::Int, x.device()));
    extern "C" {
        fn glm53_markov_fp4_argmax_cuda(
            x: *const std::ffi::c_void, wq: *const std::ffi::c_void, ws: *const std::ffi::c_void,
            logits: *const f32, blk: i32, step_j: i32, m: i32, n: i32, start: i64,
            temps: *const f32, keys: *const u64, part_v: *mut f32, part_i: *mut i32,
            packet: *mut f32, world: i32, rank: i32, nb: i32, pdl: i32, st: *mut std::ffi::c_void,
        ) -> i32;
        fn ds41_pdl_enabled() -> i32;
    }
    assert_eq!(unsafe { glm53_markov_fp4_argmax_cuda(
        x.data_ptr(), wq.data_ptr(), ws.data_ptr(), logits.data_ptr() as *const f32,
        blk as i32, step_j as i32, m as i32, n as i32, start,
        temps.data_ptr().cast(), keys.data_ptr().cast(), part_v.data_ptr().cast(), part_i.data_ptr().cast(),
        packet.data_ptr().cast(), world as i32, rank as i32, NB as i32, ds41_pdl_enabled(), rs_current_stream(),
    ) }, 0, "markov_fp4_argmax");
    true
}

/// DS41_VERIFY_HEAD_COARSE (L0, default on; 0 off): certified exact Per-64 INT6 coarse verify lm_head +
/// exact C12 candidate rescore + fused Gumbel-max argmax (100% bitwise equal to full C12 head + sample_rows).
pub fn verify_head_coarse_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_VERIFY_HEAD_COARSE").map_or(true, |v| v != "0"))
}

pub struct HeadC6 {
    pub lo4: Tensor,
    pub _hi2: Tensor,
    pub sc: Tensor,
    pub bnd: Tensor,
    pub v: i64,
    pub k: i64,
}

impl HeadC6 {
    pub fn bytes(&self) -> i64 {
        (self.lo4.numel() + self.sc.numel() * 4 + self.bnd.numel() * 4) as i64
    }
}

pub struct HeadCoarseWs {
    pub ub: Tensor,
    pub cand: Tensor,
    pub cnt: Tensor,
    pub xn: Tensor,
    pub lb: Tensor,
    pub glb: Tensor,
    pub lb_all: Tensor,
    pub top1_row: Tensor,
    pub top1_key: Tensor,
    pub overflow: Tensor,
    pub part_v: Tensor,
    pub part_i: Tensor,
    pub temps: Tensor,
    pub keys: Tensor,
    pub packet: Tensor,
    pub x_f16: Tensor,
}

impl HeadCoarseWs {
    pub fn new(v: i64, k: i64, world: i64, dev: crate::rtorch::Device) -> Self {
        const MAX_M: i64 = 32;
        const CMAX: i64 = 4096;
        const MAX_NB: i64 = 64;
        Self {
            ub: Tensor::empty([MAX_M, v], (Kind::Float, dev)),
            cand: Tensor::empty([MAX_M, CMAX], (Kind::Int, dev)),
            cnt: Tensor::empty([MAX_M], (Kind::Int, dev)),
            xn: Tensor::empty([MAX_M, 2], (Kind::Float, dev)),
            lb: Tensor::empty([MAX_M], (Kind::Float, dev)),
            glb: Tensor::empty([MAX_M], (Kind::Float, dev)),
            lb_all: Tensor::empty([world * MAX_M], (Kind::Float, dev)),
            top1_row: Tensor::empty([MAX_M], (Kind::Int, dev)),
            top1_key: Tensor::empty([MAX_M], (Kind::Int64, dev)),
            overflow: Tensor::empty([1], (Kind::Int, dev)),
            part_v: Tensor::empty([MAX_M * MAX_NB], (Kind::Float, dev)),
            part_i: Tensor::empty([MAX_M * MAX_NB], (Kind::Int, dev)),
            temps: Tensor::empty([MAX_M], (Kind::Float, dev)),
            keys: Tensor::empty([MAX_M], (Kind::Int64, dev)),
            packet: Tensor::empty([world * MAX_M * 2], (Kind::Float, dev)),
            x_f16: Tensor::empty([MAX_M, k], (Kind::Half, dev)),
        }
    }
}

pub fn head_c6_encode(w: &Tensor) -> Option<HeadC6> {
    if !verify_head_coarse_on() || !c12_on() || !w.device().is_cuda() || w.kind() != Kind::BFloat16 || w.dim() != 2 || !w.is_contiguous() {
        return None;
    }
    let (v, k) = (w.size()[0], w.size()[1]);
    if v % 16 != 0 || k % 256 != 0 { return None; }
    let dev = w.device();
    let use_int6 = std::env::var("DS41_VERIFY_HEAD_INT6").is_ok_and(|x| x == "1");
    let lo4 = Tensor::empty([v, if use_int6 { k / 2 } else { k }], (Kind::Uint8, dev));
    let hi2 = Tensor::empty(if use_int6 { [v, k / 4] } else { [1, 1] }, (Kind::Uint8, dev));
    let sc = Tensor::empty([v], (Kind::Float, dev));
    let bnd = Tensor::empty([v, 2], (Kind::Float, dev));
    extern "C" {
        fn glm53_c6_head_encode_cuda(
            w: *const std::ffi::c_void, v: i32, k: i32,
            lo4: *mut std::ffi::c_void, hi2: *mut std::ffi::c_void, sc: *mut std::ffi::c_void, bnd: *mut f32,
            st: *mut std::ffi::c_void,
        ) -> i32;
    }
    let hi2_ptr = if use_int6 { hi2.data_ptr() } else { std::ptr::null_mut() };
    assert_eq!(unsafe {
        glm53_c6_head_encode_cuda(w.data_ptr(), v as i32, k as i32, lo4.data_ptr(), hi2_ptr, sc.data_ptr(), bnd.data_ptr().cast(), rs_current_stream())
    }, 0, "c6_head_encode");
    Some(HeadC6 { lo4, _hi2: hi2, sc, bnd, v, k })
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn c12_head_coarse_argmax_c12(
    x: &Tensor, cw: &C12Weight, c6: &HeadC6, ws: &HeadCoarseWs,
    col_offset: i64, temps: &[f32], keys: &[u64], world: i64, rank: i64,
) -> Option<Tensor> {
    c12_head_coarse_argmax_parts(x, cw.shallow_parts(), c6, ws, col_offset, temps, keys, world, rank)
}
pub fn c12_head_coarse_argmax(
    x: &Tensor, w: &Tensor, c6: &HeadC6, ws: &HeadCoarseWs,
    col_offset: i64, temps: &[f32], keys: &[u64], world: i64, rank: i64,
) -> Option<Tensor> {
    let c = c12_lookup(w)?;
    c12_head_coarse_argmax_parts(x, c, c6, ws, col_offset, temps, keys, world, rank)
}
#[allow(clippy::too_many_arguments)]
fn c12_head_coarse_argmax_parts(
    x: &Tensor, c: C12Parts, c6: &HeadC6, ws: &HeadCoarseWs,
    col_offset: i64, temps: &[f32], keys: &[u64], world: i64, rank: i64,
) -> Option<Tensor> {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let (m, k) = (x.size()[0], x.size()[1]);
    if !(1..=32).contains(&m) || k != c6.k { return None; }
    assert_eq!(temps.len(), m as usize);
    assert_eq!(keys.len(), m as usize);
    upload_into(&ws.temps.narrow(0, 0, m), temps);
    let keys_i64: Vec<i64> = keys.iter().map(|&k| k as i64).collect();
    upload_into(&ws.keys.narrow(0, 0, m), &keys_i64);
    let lb_all = ws.lb_all.narrow(0, 0, world * m);
    let pkt = ws.packet.narrow(0, 0, world * m * 2).view([world, m, 2]);
    extern "C" {
        fn glm53_c12_head_coarse_part1_cuda(
            x: *const std::ffi::c_void, x_f16: *mut std::ffi::c_void, m: i32, v: i32, k: i32,
            q: *const std::ffi::c_void, hi2: *const std::ffi::c_void, sc: *const std::ffi::c_void, bnd: *const f32,
            m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
            ptr: *const i32, col: *const i32, val: *const std::ffi::c_void,
            col_offset: i64, temps: *const f32, keys: *const u64,
            world: i32, rank: i32,
            ub: *mut f32, cnt: *mut i32, xn: *mut f32, lb_local: *mut f32, top1_row: *mut i32,
            top1_key: *mut u64, overflow: *mut i32,
            lb_all: *mut f32, packet: *mut f32, pdl: i32, st: *mut std::ffi::c_void,
        ) -> i32;
        fn glm53_c12_head_coarse_part2_cuda(
            x: *const std::ffi::c_void, m: i32, v: i32, k: i32,
            m8: *const std::ffi::c_void, e4: *const std::ffi::c_void, eb: *const std::ffi::c_void,
            ptr: *const i32, col: *const i32, val: *const std::ffi::c_void,
            col_offset: i64, temps: *const f32, keys: *const u64,
            world: i32, rank: i32,
            ub: *const f32, lb_all: *const f32, glb: *mut f32, lb_local: *const f32, top1_row: *const i32,
            cand: *mut i32, cnt: *mut i32, overflow: *mut i32,
            part_v: *mut f32, part_i: *mut i32, packet: *mut f32, st: *mut std::ffi::c_void,
        ) -> i32;
        fn ds41_pdl_enabled() -> i32;
    }
    assert_eq!(unsafe {
        glm53_c12_head_coarse_part1_cuda(
            x.data_ptr(), ws.x_f16.data_ptr(), m as i32, c6.v as i32, c6.k as i32,
            c6.lo4.data_ptr(), if c6._hi2.numel() > 1 { c6._hi2.data_ptr() } else { std::ptr::null() }, c6.sc.data_ptr(), c6.bnd.data_ptr().cast(),
            c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(), c[5].data_ptr(),
            col_offset, ws.temps.data_ptr().cast(), ws.keys.data_ptr().cast(),
            world as i32, rank as i32,
            ws.ub.data_ptr().cast(), ws.cnt.data_ptr().cast(),
            ws.xn.data_ptr().cast(), ws.lb.data_ptr().cast(), ws.top1_row.data_ptr().cast(),
            ws.top1_key.data_ptr().cast(), ws.overflow.data_ptr().cast(),
            lb_all.data_ptr().cast(), pkt.data_ptr().cast(),
            ds41_pdl_enabled(), rs_current_stream(),
        )
    }, 0, "c12_head_coarse_part1");
    if world > 1 { crate::tp::allreduce(&lb_all); }
    assert_eq!(unsafe {
        glm53_c12_head_coarse_part2_cuda(
            x.data_ptr(), m as i32, c6.v as i32, c6.k as i32,
            c[0].data_ptr(), c[1].data_ptr(), c[2].data_ptr(), c[3].data_ptr().cast(), c[4].data_ptr().cast(), c[5].data_ptr(),
            col_offset, ws.temps.data_ptr().cast(), ws.keys.data_ptr().cast(),
            world as i32, rank as i32,
            ws.ub.data_ptr().cast(), lb_all.data_ptr().cast(), ws.glb.data_ptr().cast(),
            ws.lb.data_ptr().cast(), ws.top1_row.data_ptr().cast(),
            ws.cand.data_ptr().cast(), ws.cnt.data_ptr().cast(), ws.overflow.data_ptr().cast(),
            ws.part_v.data_ptr().cast(), ws.part_i.data_ptr().cast(), pkt.data_ptr().cast(),
            rs_current_stream(),
        )
    }, 0, "c12_head_coarse_part2");
    Some(pkt)
}

/// Fused Markov head MXFP4 GEMV (K = 256) + logits add + Gumbel top-2 argmax (L2: drafter only).
#[allow(clippy::too_many_arguments)]
pub fn markov_fp4_top2(
    emb: &Tensor, wq: &Tensor, ws: &Tensor, logits: &Tensor, blk: i64, step_j: i64, b_mod: i64, start: i64,
    temps: &Tensor, keys: &Tensor, packet2: &Tensor, world: i64, rank: i64,
) -> bool {
    if !markov_fused_on() { return false; }
    let (m, k) = (emb.size()[0], emb.size()[1]);
    let n = wq.size()[0];
    if !(1..=8).contains(&m) || b_mod < 1 || b_mod > m || k != 256 || n % 16 != 0 { return false; }
    if logits.kind() != Kind::Float || !logits.is_contiguous() || logits.size() != [b_mod * blk, n] { return false; }
    let x = emb.to_kind(Kind::BFloat16).contiguous();
    const NB: i64 = 192;
    let pv1 = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let pi1 = Tensor::empty([m * NB], (Kind::Int, x.device()));
    let pv2 = Tensor::empty([m * NB], (Kind::Float, x.device()));
    let pi2 = Tensor::empty([m * NB], (Kind::Int, x.device()));
    extern "C" {
        fn glm53_markov_fp4_top2_cuda(
            x: *const std::ffi::c_void, wq: *const std::ffi::c_void, ws: *const std::ffi::c_void,
            logits: *const f32, blk: i32, step_j: i32, b_mod: i32, m: i32, n: i32, start: i64,
            temps: *const f32, keys: *const u64, pv1: *mut f32, pi1: *mut i32, pv2: *mut f32, pi2: *mut i32,
            packet2: *mut f32, world: i32, rank: i32, nb: i32, pdl: i32, st: *mut std::ffi::c_void,
        ) -> i32;
        fn ds41_pdl_enabled() -> i32;
    }
    assert_eq!(unsafe { glm53_markov_fp4_top2_cuda(
        x.data_ptr(), wq.data_ptr(), ws.data_ptr(), logits.data_ptr() as *const f32,
        blk as i32, step_j as i32, b_mod as i32, m as i32, n as i32, start,
        temps.data_ptr().cast(), keys.data_ptr().cast(), pv1.data_ptr().cast(), pi1.data_ptr().cast(),
        pv2.data_ptr().cast(), pi2.data_ptr().cast(), packet2.data_ptr().cast(),
        world as i32, rank as i32, NB as i32, ds41_pdl_enabled(), rs_current_stream(),
    ) }, 0, "markov_fp4_top2");
    true
}

/// Cross-rank top-2 selection on device from allreduced `packet2 [world, m, 4]` -> `(tok1 [m] Int64, tok2 [m] Int64, margin [m] Float)`.
pub fn choose_top2(packet2: &Tensor) -> (Tensor, Tensor, Tensor) {
    let (world, rows) = (packet2.size()[0], packet2.size()[1]);
    let dev = packet2.device();
    let tok1 = Tensor::empty([rows], (Kind::Int64, dev));
    let tok2 = Tensor::empty([rows], (Kind::Int64, dev));
    let margin = Tensor::empty([rows], (Kind::Float, dev));
    extern "C" {
        fn glm53_choose_top2_cuda(packet2: *const f32, world: i32, rows: i32, tok1: *mut i64, tok2: *mut i64, margin: *mut f32, st: *mut std::ffi::c_void) -> i32;
    }
    assert_eq!(unsafe { glm53_choose_top2_cuda(packet2.data_ptr().cast(), world as i32, rows as i32, tok1.data_ptr().cast(), tok2.data_ptr().cast(), margin.data_ptr().cast(), rs_current_stream()) }, 0, "choose_top2");
    (tok1, tok2, margin)
}

/// DS41_GEMV_BX=0: wo_a on the CUDA-core FP8 GEMV (cost linear in the rows) instead of the BF16-MMA one.
pub fn gemv_bx_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_GEMV_BX").map_or(true, |v| v != "0")) }
/// DS41_WOA_BX32=0: cap wo_a's grouped FP8 GEMV at 16 rows instead of 32 (two m16 tiles, one weight read; bitwise L0).
pub fn woa_bx32_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_WOA_BX32").map_or(true, |v| v != "0")) }
/// Largest row count of fp8_gemv_grouped.
pub fn grouped_max_rows() -> i64 { if gemv_bx_on() { if woa_bx32_on() { 32 } else { 16 } } else { 8 } }
/// DS41_WOA_DIRECT_Q8=1: emit direct MXFP8 (oq, os) from sparse_attn/rope_act_quant into native SM121 mma_mx wo_a (0 extra launches).
pub fn woa_direct_q8_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_WOA_DIRECT_Q8").map_or(false, |v| v != "0")) }
pub fn fp8_gemv_mx_grouped_from_q8(aq: &Tensor, as_: &Tensor, w: &Tensor, ws: &Tensor, rpg: i64) -> Option<(Tensor, Tensor)> {
    let (m, xs) = (aq.size()[0], aq.size()[1]);
    let (n, k) = (w.size()[0], w.size()[1]);
    if m < 1 || m > 64 || (k & 63) != 0 || (n & 7) != 0 || rpg <= 0 || (rpg & 7) != 0 || (xs & 31) != 0 || xs != (n / rpg) * k {
        return None;
    }
    let y = Tensor::empty([m, n], (Kind::Float, aq.device()));
    let mut r = 0;
    while r < m {
        let c = 32.min(m - r);
        let (aqr, asr, yr) = (aq.narrow(0, r, c), as_.narrow(0, r, c), y.narrow(0, r, c));
        let rc = unsafe {
            ds41_fp8_gemv_mx_grouped_f32(
                aqr.data_ptr(), asr.data_ptr(), w.data_ptr(), ws.data_ptr(),
                yr.data_ptr() as *mut f32,
                c as i32, n as i32, k as i32, xs as i32, rpg as i32, rs_current_stream(),
            )
        };
        if rc != 0 { return None; }
        r += c;
    }
    f32_to_act_quant_fp8(&y)
}

/// Grouped (block-diagonal) FP8 GEMV: W [G * rpg, k] whose row group g reads the input's g-th k elements; x [m, G * k]
/// (m <= grouped_max_rows()) -> FP32 [m, G * rpg] (wo_a's groups in one launch).
/// Grouped block-scaled MXFP8 GEMV for `wo_a` with fused `f32 -> bf16 -> act_quant_fp8` epilogue.
/// Takes `x` [m, gl * k] (already act_quant'd BF16), pre-quantizes into (aq, as_), and emits (yq, ys) directly for `wo_b`.
pub fn fp8_gemv_mx_grouped_q8(x: &Tensor, w: &Tensor, ws: &Tensor, rpg: i64) -> Option<(Tensor, Tensor)> {
    static MODE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    // 0: off (fp8_gemv_bx), 1: S=8 MXFP8 grouped -> f32_to_act_quant_fp8 (default), 2: S=2 fused q8
    let mode = *MODE.get_or_init(|| std::env::var("DS41_WOA_MX_Q8").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if mode == 0 {
        return None;
    }
    let (m, xs) = (x.size()[0], x.size()[1]);
    let (n, k) = (w.size()[0], w.size()[1]);
    if m < 1 || m > 32 || (k & 127) != 0 || (n & 31) != 0 || rpg <= 0 || (rpg & 31) != 0 || (xs & 31) != 0 || xs != (n / rpg) * k {
        return None;
    }
    let (aq, as_) = act_quant_fp8(x);
    let dev = x.device();
    if mode == 2 {
        let yq = Tensor::empty([m, n], (Kind::Uint8, dev));
        let ys = Tensor::empty([m, n / 32], (Kind::Uint8, dev));
        let rc = unsafe {
            ds41_fp8_gemv_mx_grouped_q8(
                aq.data_ptr(), as_.data_ptr(), w.data_ptr(), ws.data_ptr(),
                yq.data_ptr(), ys.data_ptr(),
                m as i32, n as i32, k as i32, xs as i32, rpg as i32, rs_current_stream(),
            )
        };
        return (rc == 0).then_some((yq, ys));
    }
    let y = Tensor::empty([m, n], (Kind::Float, dev));
    let rc = unsafe {
        ds41_fp8_gemv_mx_grouped_f32(
            aq.data_ptr(), as_.data_ptr(), w.data_ptr(), ws.data_ptr(),
            y.data_ptr() as *mut f32,
            m as i32, n as i32, k as i32, xs as i32, rpg as i32, rs_current_stream(),
        )
    };
    if rc != 0 { return None; }
    f32_to_act_quant_fp8(&y)
}
pub fn fp8_gemv_grouped(x: &Tensor, w: &Tensor, ws: &Tensor, rpg: i64) -> Tensor {
    let (m, gk) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let k = w.size()[1];
    assert_eq!(gk, (n / rpg) * k, "fp8_gemv_grouped shapes");
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    if gemv_bx_on() && k % 64 == 0 {
        assert_eq!(unsafe { ds41_fp8_gemv_bx(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, gk as i32, rpg as i32, rs_current_stream()) }, 0, "ds41_fp8_gemv_bx");
        return y;
    }
    assert_eq!(unsafe { ds41_fp8_gemv_ex(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, gk as i32, rpg as i32, rs_current_stream()) }, 0, "ds41_fp8_gemv_ex");
    y
}

/// MoE routing (sqrtsoftplus, biased top-k, normalized weights * scale) from FP32 logits [T, E]: (experts [T, k] Int64,
/// weights [T, k] FP32).
pub fn route(logits: &Tensor, bias: &Tensor, k: i64, scale: f64) -> (Tensor, Tensor) {
    let (t, e) = (logits.size()[0], logits.size()[1]);
    let l = logits.to_kind(Kind::Float).contiguous();
    let b = bias.to_kind(Kind::Float).contiguous();
    let idx = Tensor::empty([t, k], (Kind::Int64, l.device()));
    let w = Tensor::empty([t, k], (Kind::Float, l.device()));
    assert_eq!(unsafe { ds41_route(l.data_ptr() as *const f32, b.data_ptr() as *const f32, idx.data_ptr() as *mut i64, w.data_ptr() as *mut f32,
        t as i32, e as i32, k as i32, scale as f32, rs_current_stream()) }, 0, "ds41_route");
    (idx, w)
}
/// Router logits FP32 [m, n] of x [m, k] (BF16 or FP32) and gate_f32 [n, k] with the bits these rows get in the FP32
/// matmul of a `full`-row call (lt.cpp rs_lt_rows_*: the cublasLt configuration that reproduces at::matmul's for that
/// shape, found and checked once per shape, run on the m rows only). None: no such configuration (the caller does the
/// full-shape call). DS41_ROUTER_ROWS=0: always None.
/// Native BF16 x BF16 -> FP32 Tensor Core GEMM via cublasLt (DS41_BF16_TC_GEMM=1, default on; 0 off -> exact L0).
/// Zero input/weight truncation with FP32 accumulation (same products as FP32 matmul on BF16 inputs).
pub fn warm_mxfp8_prefill(n: i64, k: i64, bf16out: bool) {
    if std::env::var("DS41_PF_LT_MX").is_ok_and(|v| v == "0") { return; }
    let _ = unsafe { rs_lt_mxfp8_warm(n as i32, k as i32, bf16out as i32) };
}
pub fn warm_mxfp8_grouped_q8(g: i64, n: i64, k: i64) {
    if std::env::var("DS41_PF_LT_MX").is_ok_and(|v| v == "0") || std::env::var("DS41_PF_LT_WOA").is_ok_and(|v| v == "0") { return; }
    let _ = unsafe { rs_lt_mxfp8_grouped_q8_warm(g as i32, n as i32, k as i32) };
}
pub fn warm_bf16_gemm_f32(n: i64, k: i64) {
    if std::env::var("DS41_BF16_TC_GEMM").is_ok_and(|v| v == "0") { return; }
    let _ = unsafe { rs_lt_bf16_f32_warm(n as i32, k as i32) };
}
pub fn bf16_gemm_f32(x: &Tensor, w: &Tensor) -> Option<Tensor> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_BF16_TC_GEMM").map_or(true, |v| v != "0")) { return None; }
    if x.kind() != Kind::BFloat16 || w.kind() != Kind::BFloat16 || !x.device().is_cuda() || crate::tp::graph::capturing() { return None; }
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    if m < 1 || n < 1 || k < 1 || w.size()[1] != k { return None; }
    let xc = x.contiguous();
    let wc = w.contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, xc.device()));
    let rc = unsafe { rs_lt_bf16_f32_safe(xc.data_ptr(), wc.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32) };
    if rc == 0 { return Some(y); }
    // If the pre-warmed algo rejects an unaligned odd M, zero-pad M up to a multiple of 16 and reuse the
    // EXACT SAME pre-warmed algo (zero cuKernelSetAttribute() while async RDMA kernels are in flight).
    let m_pad = (m + 15) & !15;
    if m_pad != m {
        let xp = Tensor::zeros([m_pad, k], (Kind::BFloat16, xc.device()));
        let _ = xp.narrow(0, 0, m).copy_(&xc);
        let yp = Tensor::empty([m_pad, n], (Kind::Float, xc.device()));
        let rc2 = unsafe { rs_lt_bf16_f32_safe(xp.data_ptr(), wc.data_ptr(), yp.data_ptr() as *mut f32, m_pad as i32, n as i32, k as i32) };
        if rc2 == 0 { return Some(yp.narrow(0, 0, m).contiguous()); }
    }
    // Last-resort safe fallback: custom CUDA BF16 GEMV (zero cuBLAS / zero cuKernelSetAttribute).
    if k % 16 == 0 {
        let parts: Vec<Tensor> = (0..m).step_by(8).map(|r| bf16_gemv(&xc.narrow(0, r, 8.min(m - r)), &wc)).collect();
        return Some(if parts.len() == 1 { parts.into_iter().next().unwrap() } else { Tensor::cat(&parts, 0) });
    }
    None
}
pub fn router_rows(x: &Tensor, gate_f32: &Tensor, full: i64) -> Option<Tensor> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_ROUTER_ROWS").map_or(true, |v| v != "0")) { return None; }
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = gate_f32.size()[0];
    assert!(gate_f32.kind() == Kind::Float && gate_f32.is_contiguous() && gate_f32.size()[1] == k, "router_rows: gate");
    let verbose = std::env::var("DS41_ROUTER_ROWS_LOG").is_ok_and(|v| v == "1") as i32;
    if unsafe { rs_lt_rows_find(gate_f32.data_ptr() as *const f32, full as i32, n as i32, k as i32, verbose) } != 0 { return None; }
    let xf = x.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    let rc = unsafe { rs_lt_rows_mm(xf.data_ptr() as *const f32, gate_f32.data_ptr() as *const f32, y.data_ptr() as *mut f32, full as i32, m as i32, n as i32, k as i32) };
    (rc == 0).then_some(y)
}
/// Shared-expert SwiGLU + act_quant from the stacked gate/up FP32 sums gu [T, 2 I] -> BF16 [T, I] (w2's input).
/// Engram gate: h [T, hc, D] BF16, kv [T, (hc + 1) D] BF16 (keys of every stream, then the value), qk FP32 [hc, D]
/// or [D] -> bf16(h + gate * value) [T, hc, D] (model.rs Model::engram), one CTA per (row, stream).
pub fn engram_gate(h: &Tensor, kv: &Tensor, qk: &Tensor, eps: f64) -> Tensor {
    let (t, hc, d) = (h.size()[0], h.size()[1], h.size()[2]);
    let h = h.to_kind(Kind::BFloat16).contiguous();
    let kv = kv.to_kind(Kind::BFloat16).contiguous();
    let qk = qk.to_kind(Kind::Float).contiguous();
    let stride = if qk.dim() == 1 { 0 } else { d as i32 };
    let out = Tensor::empty_like(&h);
    assert_eq!(unsafe { ds41_engram_gate(h.data_ptr(), kv.data_ptr(), qk.data_ptr() as *const f32, stride, out.data_ptr(), t as i32, hc as i32, d as i32, eps as f32, rs_current_stream()) }, 0, "ds41_engram_gate");
    out
}
/// Window commit: ring [w, d] BF16 row pos[i] % w = kv[i] for the last min(t, w) of the t rows (one kernel instead of
/// remainder + index_copy).
pub fn win_commit(ring: &Tensor, kv: &Tensor, pos: &Tensor) {
    let (w, d) = (ring.size()[0], ring.size()[1]);
    let t = kv.size()[0];
    let kv = kv.to_kind(Kind::BFloat16).contiguous();
    let pos = pos.to_kind(Kind::Int64).contiguous();
    assert!(ring.is_contiguous() && ring.kind() == Kind::BFloat16 && kv.size()[1] == d);
    assert_eq!(unsafe { ds41_win_commit(ring.data_ptr(), kv.data_ptr(), pos.data_ptr() as *const i64, t as i32, w as i32, d as i32, rs_current_stream()) }, 0, "ds41_win_commit");
}
/// Physically packed FP4 KV row sizes: ckv = 512/2 nibbles + 512/16 E4M3 scales = 288 B (16B aligned);
/// ikv = 128/2 nibbles + 128/32 UE8M0 scales + 12 B pad = 80 B (16B aligned for cp.async).
pub const CKV_PACKED_BYTES: i64 = 288;
pub const IKV_PACKED_BYTES: i64 = 80;

/// FP4 E2M1 fake quantization of BF16 x per `block` (ops::fp4_quant) in one kernel.
pub fn fp4_quant(x: &Tensor, block: i64, e4m3_scale: bool) -> Tensor {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty_like(&x);
    assert_eq!(unsafe { ds41_fp4_quant(x.data_ptr(), y.data_ptr(), x.numel() as i64, block as i32, e4m3_scale as i32, rs_current_stream()) }, 0, "ds41_fp4_quant");
    y
}
/// Physically pack BF16 rows `[rows, d]` into FP4 E2M1 + scale Uint8 `[rows, row_bytes]` (exact inverse of `fp4_unpack`).
pub fn fp4_pack(x: &Tensor, block: i64, e4m3_scale: bool, row_bytes: i64) -> Tensor {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let sz = x.size();
    assert_eq!(sz.len(), 2, "fp4_pack: expected 2D tensor");
    let (rows, d) = (sz[0], sz[1]);
    let y = Tensor::empty([rows, row_bytes], (Kind::Uint8, x.device()));
    assert_eq!(unsafe { ds41_fp4_pack(x.data_ptr(), y.data_ptr(), rows, d as i32, block as i32, e4m3_scale as i32, row_bytes as i32, rs_current_stream()) }, 0, "ds41_fp4_pack");
    y
}
/// Unpack packed FP4 KV rows `[rows, row_bytes]` Uint8 back to `[rows, d]` BF16 (bitwise identical to `fp4_quant`).
pub fn fp4_unpack(x: &Tensor, d: i64, block: i64, e4m3_scale: bool) -> Tensor {
    let x = x.contiguous();
    assert_eq!(x.kind(), Kind::Uint8, "fp4_unpack: expected Uint8");
    let (rows, row_bytes) = (x.size()[0], x.size()[1]);
    let y = Tensor::empty([rows, d], (Kind::BFloat16, x.device()));
    assert_eq!(unsafe { ds41_fp4_unpack(x.data_ptr(), y.data_ptr(), rows, d as i32, block as i32, e4m3_scale as i32, row_bytes as i32, rs_current_stream()) }, 0, "ds41_fp4_unpack");
    y
}
pub fn swiglu_quant(gu: &Tensor, lim: f64) -> Tensor {
    let (t, i2) = (gu.size()[0], gu.size()[1]);
    let g = gu.to_kind(Kind::Float).contiguous();
    let out = Tensor::empty([t, i2 / 2], (Kind::BFloat16, g.device()));
    assert_eq!(unsafe { ds41_swiglu_quant(g.data_ptr() as *const f32, out.data_ptr(), t as i32, (i2 / 2) as i32, lim as f32, rs_current_stream()) }, 0, "ds41_swiglu_quant");
    out
}
/// Fused SwiGLU + direct MXFP8 `(q E4M3 [t, i], s UE8M0 [t, i/32])` (bitwise identical to `act_quant_fp8(swiglu_quant(gu, lim))`).
pub fn embed_slice_b16(emb: &Tensor, ids: &Tensor, v0: i64, vlen: i64) -> Tensor {
    let ids = ids.to_kind(Kind::Int64).contiguous();
    let (t, d) = (ids.size()[0], emb.size()[1]);
    let out = Tensor::empty([t, d], (Kind::BFloat16, emb.device()));
    assert_eq!(unsafe { ds41_embed_slice_b16(emb.data_ptr(), ids.data_ptr() as *const i64, out.data_ptr(), t as i32, d as i32, v0, vlen, rs_current_stream()) }, 0, "ds41_embed_slice_b16");
    out
}
pub fn embed_slice_f32(emb: &Tensor, ids: &Tensor, v0: i64, vlen: i64) -> Tensor {
    let ids = ids.to_kind(Kind::Int64).contiguous();
    let (t, d) = (ids.size()[0], emb.size()[1]);
    let out = Tensor::empty([t, d], (Kind::Float, emb.device()));
    assert_eq!(unsafe { ds41_embed_slice_f32(emb.data_ptr(), ids.data_ptr() as *const i64, out.data_ptr() as *mut f32, t as i32, d as i32, v0, vlen, rs_current_stream()) }, 0, "ds41_embed_slice_f32");
    out
}
pub fn swiglu_quant_fp8(gu: &Tensor, lim: f64) -> (Tensor, Tensor) {
    let (t, i2) = (gu.size()[0], gu.size()[1]);
    let i = i2 / 2;
    let g = gu.to_kind(Kind::Float).contiguous();
    let q = Tensor::empty([t, i], (Kind::Uint8, g.device()));
    let sc = Tensor::empty([t, i / 32], (Kind::Uint8, g.device()));
    assert_eq!(unsafe { ds41_swiglu_quant_fp8(g.data_ptr() as *const f32, q.data_ptr(), sc.data_ptr(), t as i32, i as i32, lim as f32, rs_current_stream()) }, 0, "ds41_swiglu_quant_fp8");
    (q, sc)
}
pub fn swiglu_quant_fp8_b16(gu: &Tensor, lim: f64) -> (Tensor, Tensor) {
    let (t, i2) = (gu.size()[0], gu.size()[1]);
    let i = i2 / 2;
    let g = gu.to_kind(Kind::BFloat16).contiguous();
    let q = Tensor::empty([t, i], (Kind::Uint8, g.device()));
    let sc = Tensor::empty([t, i / 32], (Kind::Uint8, g.device()));
    assert_eq!(unsafe { ds41_swiglu_quant_fp8_b16(g.data_ptr(), q.data_ptr(), sc.data_ptr(), t as i32, i as i32, lim as f32, rs_current_stream()) }, 0, "ds41_swiglu_quant_fp8_b16");
    (q, sc)
}

/// `bf16_gemv` for 1..16 rows on the BF16 MMA. Not used: unlike the FP8 one, the CUDA-core BF16 GEMV stays memory-bound
/// up to 8 rows (head [43136 x 5120]: 1.86 ms at m = 1, 1.89 ms at m = 8; this one 2.07 ms).
pub fn bf16_gemv_rows(x: &Tensor, w: &Tensor) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    if m == 1 || n % 8 != 0 || k % 32 != 0 || m > 16 { return bf16_gemv(x, w); }
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    assert_eq!(unsafe { ds41_bf16_gemv_mx(x.data_ptr(), w.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_bf16_gemv_mx");
    y
}

/// Grouped `fp8_mm` rounded to BF16 (wo_a): x BF16 [m, groups k], W [groups n, k] -> BF16 [m, groups n], group g's
/// columns x[:, g k .. +k] . W[g n .. +n]^T: the bits of `bf16(fp8_mm(x[:, g].contiguous(), W[g]))` per group, cat
/// (no input copies, FP32 partials or cat; one launch).
pub fn fp8_mm_grouped_bf16(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, groups: i64) -> Tensor {
    let m = x.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let k = x.size()[1] / groups;
    assert!(x.size()[1] == groups * k && w.size() == [groups * n, k], "fp8_mm_grouped_bf16");
    let y = Tensor::empty([m, groups * n], (Kind::BFloat16, x.device()));
    assert_eq!(unsafe { ds41_fp8_mm_grouped_bf16(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, groups as i32, (groups * k) as i32, rs_current_stream()) }, 0, "ds41_fp8_mm_grouped_bf16");
    y
}
/// `fp8_mm_grouped_bf16` with fused MXFP8 `(yq E4M3 [m, groups*n], ysc UE8M0 [m, groups*n/32])` epilogue (L0 bit-identical to act_quant_fp8(fp8_mm_grouped_bf16)).
pub fn fp8_mm_grouped_q8(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, groups: i64) -> (Tensor, Tensor) {
    let m = x.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let k = x.size()[1] / groups;
    let gn = groups * n;
    assert!(x.size()[1] == groups * k && w.size() == [gn, k], "fp8_mm_grouped_q8");
    let yq = Tensor::empty([m, gn], (Kind::Uint8, x.device()));
    let ysc = Tensor::empty([m, gn / 32], (Kind::Uint8, x.device()));
    assert_eq!(unsafe { ds41_fp8_mm_grouped_q8(x.data_ptr(), w.data_ptr(), ws.data_ptr(), yq.data_ptr(), ysc.data_ptr(), m as i32, n as i32, k as i32, groups as i32, (groups * k) as i32, rs_current_stream()) }, 0, "ds41_fp8_mm_grouped_q8");
    (yq, ysc)
}
/// `fp8_mm_grouped_q8` writing directly into `[pad_rows, pad_cols]` (stride `pad_cols`, zero-padded tail rows `[m..pad_rows)`).
pub fn fp8_mm_grouped_q8_pad(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, groups: i64, pad_rows: i64, pad_cols: i64) -> (Tensor, Tensor) {
    let m = x.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let k = x.size()[1] / groups;
    let gn = groups * n;
    assert!(x.size()[1] == groups * k && w.size() == [gn, k] && pad_rows >= m && pad_cols >= gn && pad_cols % 32 == 0, "fp8_mm_grouped_q8_pad");
    let yq = Tensor::empty([pad_rows, pad_cols], (Kind::Uint8, x.device()));
    let ysc = Tensor::empty([pad_rows, pad_cols / 32], (Kind::Uint8, x.device()));
    assert_eq!(unsafe { ds41_fp8_mm_grouped_q8_strided(x.data_ptr(), w.data_ptr(), ws.data_ptr(), yq.data_ptr(), ysc.data_ptr(), m as i32, n as i32, k as i32, groups as i32, (groups * k) as i32, pad_cols as i32, rs_current_stream()) }, 0, "ds41_fp8_mm_grouped_q8_strided");
    if pad_rows > m {
        let _ = yq.narrow(0, m, pad_rows - m).zero_();
        let _ = ysc.narrow(0, m, pad_rows - m).zero_();
    }
    (yq, ysc)
}
/// wo_a of the prefill on the block-scaled FP8 MMA (DS41_PF_WOA_MX, L1): `(xq, xs)` the act_quant operands of the attention
/// output, the result written as MXFP8 in the layout of `fp8_mm_grouped_q8_pad`. The products are the same exact values;
/// only their FP32 summation order differs. None: shape not supported (nothing ran).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_mx_grouped_q8_pad(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor, n: i64, groups: i64, pad_rows: i64, pad_cols: i64) -> Option<(Tensor, Tensor)> {
    let m = xq.size()[0];
    let k = xq.size()[1] / groups;
    let gn = groups * n;
    if !xq.is_contiguous() || !xs.is_contiguous() || xq.size()[1] != groups * k || w.size() != [gn, k] || pad_rows < m || pad_cols < gn || pad_cols % 32 != 0 { return None; }
    let yq = Tensor::empty([pad_rows, pad_cols], (Kind::Uint8, xq.device()));
    let ysc = Tensor::empty([pad_rows, pad_cols / 32], (Kind::Uint8, xq.device()));
    if pad_cols > gn { let _ = yq.narrow(1, gn, pad_cols - gn).zero_(); let _ = ysc.narrow(1, gn / 32, (pad_cols - gn) / 32).zero_(); }
    let rc = unsafe { ds41_fp8_gemm_mx_grouped_q8(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), yq.data_ptr(), ysc.data_ptr(), m as i32, n as i32, k as i32, groups as i32, pad_cols as i32, rs_current_stream()) };
    if rc == 1 || rc == 3 { return None; }
    assert_eq!(rc, 0, "ds41_fp8_gemm_mx_grouped_q8");
    if pad_rows > m {
        let _ = yq.narrow(0, m, pad_rows - m).zero_();
        let _ = ysc.narrow(0, m, pad_rows - m).zero_();
    }
    Some((yq, ysc))
}
/// Same contract as `fp8_gemv` for any m (BF16 MMA tiles; used for m > 8).
pub fn fp8_mm(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    assert_eq!(unsafe { ds41_fp8_mm(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_fp8_mm");
    y
}

/// y [m, n] FP32 = x [m, k] (BF16, act-quantized) . W^T for MXFP4 W [n, k/2] (Uint8) with E8M0 [n, k/32].
pub fn mxfp4_gemv(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([m, n], (Kind::Float, x.device()));
    assert_eq!(unsafe { ds41_mxfp4_gemv(x.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_mxfp4_gemv");
    y
}

/// mHC mixes (shim/ds41_hc.cu): h [T, 4, D] BF16 -> (pre [T, 4], post [T, 4], comb [T, 4, 4]) FP32.
pub fn hc_mix(h: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor, norm_eps: f64, eps: f64, iters: i64) -> (Tensor, Tensor, Tensor) {
    let (t, d) = (h.size()[0], h.size()[2]);
    let h = h.to_kind(Kind::BFloat16).contiguous();
    let o = (Kind::Float, h.device());
    let (pre, post, comb) = (Tensor::empty([t, 4], o), Tensor::empty([t, 4], o), Tensor::empty([t, 4, 4], o));
    let part = Tensor::empty([unsafe { ds41_hc_slices(t as i32, d as i32) } as i64 * t * 25], o);
    let rc = unsafe { ds41_hc_mix(h.data_ptr(), f.data_ptr() as *const f32, scale.data_ptr() as *const f32, base.data_ptr() as *const f32,
        pre.data_ptr() as *mut f32, post.data_ptr() as *mut f32, comb.data_ptr() as *mut f32, part.data_ptr() as *mut f32,
        t as i32, d as i32, norm_eps as f32, eps as f32, iters as i32, rs_current_stream()) };
    assert_eq!(rc, 0, "ds41_hc_mix");
    (pre, post, comb)
}
/// `hc_mix` of these rows as a call over `rows` rows computes them (sequence-parallel prefill: a rank's share of a
/// chunk); None when `rows` does not take the register-blocked path.
pub fn hc_mix_as(h: &Tensor, rows: i64, f: &Tensor, scale: &Tensor, base: &Tensor, norm_eps: f64, eps: f64, iters: i64) -> Option<(Tensor, Tensor, Tensor)> {
    let (t, d) = (h.size()[0], h.size()[2]);
    let h = h.to_kind(Kind::BFloat16).contiguous();
    let o = (Kind::Float, h.device());
    let (pre, post, comb) = (Tensor::empty([t, 4], o), Tensor::empty([t, 4], o), Tensor::empty([t, 4, 4], o));
    let part = Tensor::empty([unsafe { ds41_hc_slices(rows as i32, d as i32) } as i64 * t * 25], o);
    let rc = unsafe { ds41_hc_mix_as(h.data_ptr(), f.data_ptr() as *const f32, scale.data_ptr() as *const f32, base.data_ptr() as *const f32,
        pre.data_ptr() as *mut f32, post.data_ptr() as *mut f32, comb.data_ptr() as *mut f32, part.data_ptr() as *mut f32,
        t as i32, rows as i32, d as i32, norm_eps as f32, eps as f32, iters as i32, rs_current_stream()) };
    (rc == 0).then_some((pre, post, comb))
}
/// sum_j pre[t][j] h[t][j] -> BF16 [T, D]
pub fn hc_pre(h: &Tensor, pre: &Tensor) -> Tensor {
    let (t, d) = (h.size()[0], h.size()[2]);
    let h = h.to_kind(Kind::BFloat16).contiguous();
    let out = Tensor::empty([t, d], (Kind::BFloat16, h.device()));
    assert_eq!(unsafe { ds41_hc_pre(h.data_ptr(), pre.contiguous().data_ptr() as *const f32, out.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_pre");
    out
}
/// y[t][k] = post[t][k] x[t] + sum_j comb[t][j][k] res[t][j] -> BF16 [T, 4, D]
pub fn hc_post(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor) -> Tensor {
    let (t, d) = (x.size()[0], x.size()[1]);
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let res = res.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([t, 4, d], (Kind::BFloat16, x.device()));
    assert_eq!(unsafe { ds41_hc_post(x.data_ptr(), res.data_ptr(), post.contiguous().data_ptr() as *const f32, comb.contiguous().data_ptr() as *const f32,
        y.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_post");
    y
}
/// Fused `hc_post` + `hc_pre`: returns `(y [T, 4, D], pre_out [T, D])` in one pass (L0 bit-identical).
pub fn hc_post_pre(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor) -> (Tensor, Tensor) {
    let (t, d) = (x.size()[0], x.size()[1]);
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let res = res.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([t, 4, d], (Kind::BFloat16, x.device()));
    let pre_out = Tensor::empty([t, d], (Kind::BFloat16, x.device()));
    assert_eq!(unsafe { ds41_hc_post_pre(x.data_ptr(), res.data_ptr(), post.contiguous().data_ptr() as *const f32, comb.contiguous().data_ptr() as *const f32,
        pre.contiguous().data_ptr() as *const f32, y.data_ptr(), pre_out.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_post_pre");
    (y, pre_out)
}
/// In-place `hc_post` writing directly into pre-allocated `y_dst` [T, 4, D] BF16 (L0 bit-identical).
pub fn hc_post_into(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, y_dst: &Tensor) {
    let (t, d) = (x.size()[0], x.size()[1]);
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let res = res.to_kind(Kind::BFloat16).contiguous();
    assert_eq!(unsafe { ds41_hc_post(x.data_ptr(), res.data_ptr(), post.contiguous().data_ptr() as *const f32, comb.contiguous().data_ptr() as *const f32,
        y_dst.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_post");
}
/// In-place fused `hc_post` + `hc_pre` writing directly into `y_dst` [T, 4, D] and `pre_dst` [T, D] (L0 bit-identical).
pub fn hc_post_pre_into(x: &Tensor, res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor, y_dst: &Tensor, pre_dst: &Tensor) {
    let (t, d) = (x.size()[0], x.size()[1]);
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let res = res.to_kind(Kind::BFloat16).contiguous();
    assert_eq!(unsafe { ds41_hc_post_pre(x.data_ptr(), res.data_ptr(), post.contiguous().data_ptr() as *const f32, comb.contiguous().data_ptr() as *const f32,
        pre.contiguous().data_ptr() as *const f32, y_dst.data_ptr(), pre_dst.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_post_pre");
}
/// Fused rank-order BF16 sum (x0 + x1 + x2 -> BF16) + `hc_post` + `hc_pre` (L0 bit-identical to arn_rows_finish_bf16r + hc_post_pre).
#[allow(clippy::too_many_arguments)]
pub fn hc_post_pre_sum(xs: &[&Tensor], res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor) -> (Tensor, Tensor) {
    assert!(xs.len() == 2 || xs.len() == 3, "hc_post_pre_sum supports world 2 or 3");
    let (t, d) = (xs[0].size()[0], xs[0].size()[1]);
    let x0 = xs[0].to_kind(Kind::BFloat16).contiguous();
    let x1 = xs[1].to_kind(Kind::BFloat16).contiguous();
    let x2 = (xs.len() == 3).then(|| xs[2].to_kind(Kind::BFloat16).contiguous());
    let res = res.to_kind(Kind::BFloat16).contiguous();
    let y = Tensor::empty([t, 4, d], (Kind::BFloat16, x0.device()));
    let pre_out = Tensor::empty([t, d], (Kind::BFloat16, x0.device()));
    let x2p = x2.as_ref().map_or(std::ptr::null(), |t| t.data_ptr());
    assert_eq!(unsafe { ds41_hc_post_pre_sum(x0.data_ptr(), x1.data_ptr(), x2p, res.data_ptr(),
        post.contiguous().data_ptr() as *const f32, comb.contiguous().data_ptr() as *const f32, pre.contiguous().data_ptr() as *const f32,
        y.data_ptr(), pre_out.data_ptr(), t as i32, d as i32, rs_current_stream()) }, 0, "ds41_hc_post_pre_sum");
    (y, pre_out)
}

/// One hyper-connection boundary in one pass over the streams (DS41_PF_HC_FUSE): `hc_post_pre_sum` (xs: the 1..3 ranks' BF16
/// partial sums, or the finished sum alone) followed by `hc_mix_as` of the new streams over `rows` rows with the next
/// hyper-connection's projection. Bitwise the separate kernels with DS41_PF_HC_S8. None: not for this call (nothing ran).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn hc_boundary(xs: &[&Tensor], rows: i64, res: &Tensor, post: &Tensor, comb: &Tensor, pre: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor,
                   norm_eps: f64, eps: f64, iters: i64) -> Option<(Tensor, Tensor, (Tensor, Tensor, Tensor))> {
    let bf = |x: &Tensor| x.kind() == Kind::BFloat16 && x.is_contiguous();
    if xs.is_empty() || xs.len() > 3 || xs.iter().any(|x| !bf(x)) || !bf(res) { return None; }
    let (t, d) = (xs[0].size()[0], xs[0].size()[1]);
    let o = (Kind::Float, res.device());
    let y = Tensor::empty([t, 4, d], (Kind::BFloat16, res.device()));
    let pre_out = Tensor::empty([t, d], (Kind::BFloat16, res.device()));
    let (npre, npost, ncomb) = (Tensor::empty([t, 4], o), Tensor::empty([t, 4], o), Tensor::empty([t, 4, 4], o));
    let part = Tensor::empty([8 * t * 25], o);
    let xp = |i: usize| xs.get(i).map_or(std::ptr::null(), |x| x.data_ptr() as *const std::ffi::c_void);
    let (post, comb, pre) = (post.contiguous(), comb.contiguous(), pre.contiguous());
    let rc = unsafe { ds41_hc_boundary(xp(0), xp(1), xp(2), res.data_ptr(), post.data_ptr() as *const f32, comb.data_ptr() as *const f32, pre.data_ptr() as *const f32,
        y.data_ptr(), pre_out.data_ptr(), f.data_ptr() as *const f32, scale.data_ptr() as *const f32, base.data_ptr() as *const f32,
        npre.data_ptr() as *mut f32, npost.data_ptr() as *mut f32, ncomb.data_ptr() as *mut f32, part.data_ptr() as *mut f32,
        t as i32, rows as i32, d as i32, norm_eps as f32, eps as f32, iters as i32, rs_current_stream()) };
    if rc == 1 || rc == 2 { return None; }
    assert_eq!(rc, 0, "ds41_hc_boundary");
    Some((y, pre_out, (npre, npost, ncomb)))
}

/// Sparse attention (shim/ds41_attn.cu), same contract as ops::sparse_attn for H <= 32 heads (BF16 output); `kv2`
/// (optional) is a second pool addressed by indices >= kv rows (read in place, no concatenation). None when the kernel
/// cannot run (more heads, or the device refused the shared memory).
pub fn sparse_attn(q: &Tensor, kv: &Tensor, kv2: Option<&Tensor>, idx: &Tensor, sink: &Tensor, scale: f64) -> Option<Tensor> {
    sparse_attn_pools(q, [Some(kv), None, kv2], None, idx, sink, scale)
}

/// The general form: pools [a, b, c] read in place (index ranges in that order), and `window` = (W, start, pos): the
/// first W indices of every query are its sliding window (ring a of W slots by position % W, chunk keys b from
/// position `start`), computed by the kernel; `idx` [T, K - W] holds the rest.
pub fn sparse_attn_pools(q: &Tensor, pools: [Option<&Tensor>; 3], window: Option<(i64, i64, &Tensor)>, idx: &Tensor, sink: &Tensor, scale: f64) -> Option<Tensor> {
    sparse_attn_into(q, pools, window, 0, idx, sink, scale, None)
}
/// `sparse_attn_pools` writing into `into` (contiguous BF16 [T, H, 512]) when given; window keys before position `lo`
/// are not attended (SWA bounded replay; 0 = none).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_into(q: &Tensor, pools: [Option<&Tensor>; 3], window: Option<(i64, i64, &Tensor)>, lo: i64, idx: &Tensor, sink: &Tensor, scale: f64, into: Option<&Tensor>) -> Option<Tensor> {
    sparse_attn_into_raq(q, pools, window, lo, idx, sink, scale, into, None)
}
/// `sparse_attn_into` with optional fused inverse RoPE (rd=64) + act_quant32 epilogue (`raq = Some((pos, freqs))`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_into_raq(q: &Tensor, pools: [Option<&Tensor>; 3], window: Option<(i64, i64, &Tensor)>, lo: i64, idx: &Tensor, sink: &Tensor, scale: f64, into: Option<&Tensor>, raq: Option<(&Tensor, &Tensor)>) -> Option<Tensor> {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let w = window.map_or(0, |x| x.0);
    let k = w + idx.size()[1];
    if h > 64 || d != 512 || k == 0 { return None; }
    let q = q.to_kind(Kind::BFloat16).contiguous();
    let c_packed = pools[2].is_some_and(|x| x.kind() == Kind::Uint8);
    let p: Vec<Option<Tensor>> = pools.iter().enumerate().map(|(i, p)| p.map(|x| {
        if i == 2 && x.kind() == Kind::Uint8 {
            assert_eq!(x.size()[1], CKV_PACKED_BYTES, "sparse_attn: packed ckv width");
            x.contiguous()
        } else {
            x.to_kind(Kind::BFloat16).contiguous()
        }
    })).collect();
    let rows = |i: usize| p[i].as_ref().map_or(0, |x| x.size()[0] as i32);
    let ptr = |i: usize| p[i].as_ref().map_or(std::ptr::null(), |x| x.data_ptr() as *const std::ffi::c_void);
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let pos = window.map(|x| x.2.to_kind(Kind::Int64).contiguous()).or_else(|| raq.map(|x| x.0.to_kind(Kind::Int64).contiguous()));
    let freqs = raq.map(|x| x.1.to_kind(Kind::Float).contiguous());
    let sink = sink.to_kind(Kind::Float).contiguous();
    let out = match into {
        Some(o) if o.is_contiguous() && o.kind() == Kind::BFloat16 && o.size() == [t, h, d] => o.shallow_clone(),
        _ => Tensor::empty([t, h, d], (Kind::BFloat16, q.device())),
    };
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = (wsb > 0).then(|| eager_attn_ws(wsb, q.device()));
    let rc = if let Some(fr) = freqs.as_ref() {
        unsafe { ds41_sparse_attn_raq(q.data_ptr(), ptr(0), rows(0), ptr(1), rows(1), ptr(2), i32::from(c_packed), w as i32, window.map_or(0, |x| x.1), lo,
            pos.as_ref().map_or(std::ptr::null(), |x| x.data_ptr() as *const i64), idx.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            fr.data_ptr() as *const f32, out.data_ptr(), t as i32, h as i32, k as i32, scale as f32,
            ws.as_ref().map_or(std::ptr::null_mut(), |w| w.data_ptr()), rs_current_stream()) }
    } else {
        unsafe { ds41_sparse_attn(q.data_ptr(), ptr(0), rows(0), ptr(1), rows(1), ptr(2), i32::from(c_packed), w as i32, window.map_or(0, |x| x.1), lo,
            pos.as_ref().map_or(std::ptr::null(), |x| x.data_ptr() as *const i64), idx.data_ptr() as *const i64, sink.data_ptr() as *const f32, out.data_ptr(),
            t as i32, h as i32, k as i32, scale as f32, ws.as_ref().map_or(std::ptr::null_mut(), |w| w.data_ptr()), rs_current_stream()) }
    };
    if rc == 2 { return None; }
    assert_eq!(rc, 0, "ds41_sparse_attn");
    Some(out)
}

/// Reusable thread-local scratch workspace for eager `sparse_attn*` calls (non-capturing only; graphs allocate fresh
/// private buffers in `GRAPH_POOL` so captured pointers stay immutable). Eliminates per-layer allocator churn.
fn eager_attn_ws(wsb: i64, dev: crate::rtorch::Device) -> Tensor {
    if crate::tp::graph::capturing() {
        return Tensor::empty([wsb], (Kind::Uint8, dev));
    }
    thread_local! {
        static ATTN_WS: std::cell::RefCell<Option<Tensor>> = const { std::cell::RefCell::new(None) };
    }
    ATTN_WS.with(|cell| {
        let mut opt = cell.borrow_mut();
        let reuse = opt.as_ref().is_some_and(|t| t.device() == dev && t.numel() as i64 >= wsb);
        if !reuse {
            *opt = Some(Tensor::empty([wsb], (Kind::Uint8, dev)));
        }
        opt.as_ref().unwrap().shallow_clone()
    })
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_into_raq_q8(q: &Tensor, pools: [Option<&Tensor>; 3], window: Option<(i64, i64, &Tensor)>, lo: i64, idx: &Tensor, sink: &Tensor, scale: f64, oq: &Tensor, os: &Tensor, pos_raq: &Tensor, freqs: &Tensor) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let w = window.map_or(0, |x| x.0);
    let k = w + idx.size()[1];
    if h > 64 || d != 512 || k == 0 || !oq.is_contiguous() || !os.is_contiguous() || oq.kind() != Kind::Uint8 || os.kind() != Kind::Uint8 || oq.size() != [t, h * d] || os.size() != [t, h * d / 32] {
        return false;
    }
    let q = q.to_kind(Kind::BFloat16).contiguous();
    let c_packed = pools[2].is_some_and(|x| x.kind() == Kind::Uint8);
    let p: Vec<Option<Tensor>> = pools.iter().enumerate().map(|(i, p)| p.map(|x| {
        if i == 2 && x.kind() == Kind::Uint8 {
            assert_eq!(x.size()[1], CKV_PACKED_BYTES, "sparse_attn_q8: packed ckv width");
            x.contiguous()
        } else {
            x.to_kind(Kind::BFloat16).contiguous()
        }
    })).collect();
    let rows = |i: usize| p[i].as_ref().map_or(0, |x| x.size()[0] as i32);
    let ptr = |i: usize| p[i].as_ref().map_or(std::ptr::null(), |x| x.data_ptr() as *const std::ffi::c_void);
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let pos = window.map(|x| x.2.to_kind(Kind::Int64).contiguous()).unwrap_or_else(|| pos_raq.to_kind(Kind::Int64).contiguous());
    let freqs = freqs.to_kind(Kind::Float).contiguous();
    let sink = sink.to_kind(Kind::Float).contiguous();
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = (wsb > 0).then(|| eager_attn_ws(wsb, q.device()));
    let wp = ws.as_ref().map_or(std::ptr::null_mut(), |x| x.data_ptr());
    let rc = unsafe {
        ds41_sparse_attn_raq_q8(q.data_ptr(), ptr(0), rows(0), ptr(1), rows(1), ptr(2), i32::from(c_packed), w as i32, window.map_or(0, |x| x.1), lo,
            pos.data_ptr() as *const i64, idx.data_ptr() as *const i64, sink.data_ptr() as *const f32, freqs.data_ptr() as *const f32,
            oq.data_ptr(), os.data_ptr(), t as i32, h as i32, k as i32, scale as f32, wp, rs_current_stream())
    };
    rc == 0
}
/// One sequence of sparse_attn_multi (shim Ds41AttnSeq).
#[repr(C)]
pub struct AttnSeq { a: *const std::ffi::c_void, b: *const std::ffi::c_void, c: *const std::ffi::c_void, idx: *const i64, start: i64, lo: i64, na: i32, n: i32, k: i32, c_packed: i32, anc: *const u8 }

/// The sparse attention of several sequences' rows in one launch (decode / verify batches; same bits as one call per
/// sequence): q [T, H, 512] and out [T, H, 512] BF16 of all rows, pos [T]; per sequence, in row order, (ring, chunk keys
/// [n, 512] (n = its rows), compressed pool, indices [n, K - W], start, lo). false: not supported for this batch
/// (nothing ran; the caller goes sequence by sequence).
#[allow(clippy::type_complexity)]
pub fn sparse_attn_multi(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor) -> bool {
    sparse_attn_multi_raq(q, seqs, w, pos, sink, scale, out, None)
}
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn sparse_attn_multi_raq(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor, freqs: Option<&Tensor>) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let bf = |x: &Tensor| x.kind() == Kind::BFloat16 && x.is_contiguous();
    let c_ok = |x: &Tensor| x.is_contiguous() && (x.kind() == Kind::BFloat16 || (x.kind() == Kind::Uint8 && x.size()[1] == CKV_PACKED_BYTES));
    if d != 512 || h > 32 || t > 16 || !bf(q) || !bf(out) || out.size() != q.size() || pos.kind() != Kind::Int64 || !pos.is_contiguous() { return false; }
    if seqs.iter().any(|(a, b, c, i, _, _)| !bf(a) || !bf(b) || c.is_some_and(|c| !c_ok(c)) || i.kind() != Kind::Int64 || !i.is_contiguous()) { return false; }
    if seqs.iter().map(|s| s.1.size()[0]).sum::<i64>() != t { return false; }
    let desc = attn_descs(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.map(|f| f.to_kind(Kind::Float).contiguous());
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = eager_attn_ws(wsb, q.device());
    let rc = if let Some(fr) = freqs.as_ref() {
        unsafe { ds41_sparse_attn_multi_raq(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            fr.data_ptr() as *const f32, out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream()) }
    } else {
        unsafe { ds41_sparse_attn_multi(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream()) }
    };
    if rc == 2 { return false; }
    assert_eq!(rc, 0, "ds41_sparse_attn_multi");
    true
}

fn attn_descs(seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64) -> Vec<AttnSeq> {
    seqs.iter().map(|(a, b, c, i, start, lo)| AttnSeq {
        a: a.data_ptr(), b: b.data_ptr(), c: c.map_or(std::ptr::null(), |c| c.data_ptr() as *const std::ffi::c_void), idx: i.data_ptr() as *const i64,
        start: *start, lo: *lo, na: a.size()[0] as i32, n: b.size()[0] as i32, k: (w + i.size()[1]) as i32,
        c_packed: i32::from(c.is_some_and(|x| x.kind() == Kind::Uint8)), anc: std::ptr::null() }).collect()
}
/// Tree-aware `sparse_attn_multi`: single-launch window+compressed sparse attention for 1..=16 rows using per-row
/// ancestor tables `[n][16]` (no host widx/arange/cat/where).
#[allow(clippy::type_complexity)]
pub fn sparse_attn_multi_tree(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64, Option<&[[u8; 16]]>)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor) -> bool {
    sparse_attn_multi_tree_raq(q, seqs, w, pos, sink, scale, out, None)
}
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn sparse_attn_multi_tree_raq(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64, Option<&[[u8; 16]]>)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor, freqs: Option<&Tensor>) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let bf = |x: &Tensor| x.kind() == Kind::BFloat16 && x.is_contiguous();
    let c_ok = |x: &Tensor| x.is_contiguous() && (x.kind() == Kind::BFloat16 || (x.kind() == Kind::Uint8 && x.size()[1] == CKV_PACKED_BYTES));
    if d != 512 || h > 32 || t > 16 || !bf(q) || !bf(out) || out.size() != q.size() || pos.kind() != Kind::Int64 || !pos.is_contiguous() { return false; }
    if seqs.iter().any(|(a, b, c, i, _, _, _)| !bf(a) || !bf(b) || c.is_some_and(|c| !c_ok(c)) || i.kind() != Kind::Int64 || !i.is_contiguous()) { return false; }
    if seqs.iter().map(|s| s.1.size()[0]).sum::<i64>() != t { return false; }
    let desc = attn_descs_tree(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.map(|f| f.to_kind(Kind::Float).contiguous());
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = eager_attn_ws(wsb, q.device());
    let rc = if let Some(fr) = freqs.as_ref() {
        unsafe { ds41_sparse_attn_multi_raq(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            fr.data_ptr() as *const f32, out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream()) }
    } else {
        unsafe { ds41_sparse_attn_multi(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream()) }
    };
    if rc == 2 { return false; }
    assert_eq!(rc, 0, "ds41_sparse_attn_multi (tree)");
    true
}

#[allow(clippy::type_complexity)]
fn attn_descs_tree(seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64, Option<&[[u8; 16]]>)], w: i64) -> Vec<AttnSeq> {
    seqs.iter().map(|(a, b, c, i, start, lo, anc)| AttnSeq {
        a: a.data_ptr(), b: b.data_ptr(), c: c.map_or(std::ptr::null(), |c| c.data_ptr() as *const std::ffi::c_void), idx: i.data_ptr() as *const i64,
        start: *start, lo: *lo, na: a.size()[0] as i32, n: b.size()[0] as i32, k: (w + i.size()[1]) as i32,
        c_packed: i32::from(c.is_some_and(|x| x.kind() == Kind::Uint8)),
        anc: anc.map_or(std::ptr::null(), |t| t.as_ptr().cast()) }).collect()
}
extern "C" {
    fn ds41_sparse_attn_multi_dev(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, out: *mut std::ffi::c_void,
                                  h: i32, scale: f32, ws: *mut std::ffi::c_void, md: *const std::ffi::c_void, fused: *mut i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_multi_dev_raq(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, freqs: *const f32, out: *mut std::ffi::c_void,
                                      h: i32, scale: f32, ws: *mut std::ffi::c_void, md: *const std::ffi::c_void, fused: *mut i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_sparse_attn_multi_dev_raq_q8(q: *const std::ffi::c_void, seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, sink: *const f32, freqs: *const f32, oq: *mut std::ffi::c_void, os: *mut std::ffi::c_void,
                                         h: i32, scale: f32, ws: *mut std::ffi::c_void, md: *const std::ffi::c_void, fused: *mut i32, st: *mut std::ffi::c_void) -> i32;
    fn ds41_attn_multi_build(seqs: *const AttnSeq, nseq: i32, w: i32, pos: *const i64, h: i32, out: *mut std::ffi::c_void) -> i32;
    fn ds41_attn_multi_bytes() -> usize;
    fn ds41_mtp_mid_desc_bytes() -> usize;
    fn ds41_mtp_mid_desc_fill(wins: *const *const std::ffi::c_void, nwins: *const i32, bsz: i32, host_out: *mut std::ffi::c_void) -> i32;
    fn ds41_mtp_window_attn_ws_bytes(bsz: i32, blk: i32, h: i32, w: i32) -> usize;
    fn ds41_mtp_window_attn_causal(q: *const std::ffi::c_void, kv: *const std::ffi::c_void, desc_dev: *const std::ffi::c_void, sink: *const f32,
                                   out: *mut std::ffi::c_void, bsz: i32, blk: i32, h: i32, w: i32, scale: f32, ws: *mut std::ffi::c_void, prefix: i32, st: *mut std::ffi::c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds41_mtp_window_attn_raq_q8(q: *const std::ffi::c_void, kv: *const std::ffi::c_void, desc_dev: *const std::ffi::c_void, pos: *const i64, sink: *const f32,
                                   freqs: *const f32, oq: *mut std::ffi::c_void, os: *mut std::ffi::c_void, bsz: i32, blk: i32, h: i32, w: i32, scale: f32,
                                   ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_h2d(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, n: usize, st: *mut std::ffi::c_void) -> i32;
    fn ds41_event_new() -> *mut std::ffi::c_void;
    fn ds41_event_record(e: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn ds41_event_sync(e: *mut std::ffi::c_void) -> i32;
    fn ds41_event_free(e: *mut std::ffi::c_void) -> i32;
    fn ds41_host_alloc(n: usize) -> *mut std::ffi::c_void;
    fn ds41_host_free(p: *mut std::ffi::c_void) -> i32;
    fn ds41_win_commit_rows(rings: *const std::ffi::c_void, kv: *const std::ffi::c_void, pos: *const i64, t: i32, w: i32, d: i32, st: *mut std::ffi::c_void) -> i32;
}
/// DS41_MID_GRAPH: bytes of the device descriptor (shim Multi) of one captured sparse_attn_multi_dev launch.
pub fn attn_multi_bytes() -> usize { unsafe { ds41_attn_multi_bytes() } }
/// DS41_MTP_SINGLE_GRAPH: bytes of one MTP layer's device descriptor (MtpMidDesc).
pub fn mtp_mid_desc_bytes() -> usize { unsafe { ds41_mtp_mid_desc_bytes() } }
/// Fill one MTP layer's host descriptor bytes for `wins` (each sequence's mtp_win[i]) and `nwins` (min(pos, W)).
pub fn mtp_mid_desc_fill(wins: &[&Tensor], nwins: &[i32], out: &mut [u8]) {
    assert_eq!(wins.len(), nwins.len());
    assert!(out.len() >= mtp_mid_desc_bytes());
    let ptrs: Vec<*const std::ffi::c_void> = wins.iter().map(|t| { assert!(t.is_contiguous() && t.kind() == Kind::BFloat16); t.data_ptr() as *const std::ffi::c_void }).collect();
    assert_eq!(unsafe { ds41_mtp_mid_desc_fill(ptrs.as_ptr(), nwins.as_ptr(), ptrs.len() as i32, out.as_mut_ptr().cast()) }, 0, "ds41_mtp_mid_desc_fill");
}
/// Workspace bytes for `mtp_window_attn_dev` (MODE 3 split-K when resident on SMs).
pub fn mtp_window_attn_ws_bytes(bsz: i64, blk: i64, h: i64, w: i64) -> i64 {
    unsafe { ds41_mtp_window_attn_ws_bytes(bsz as i32, blk as i32, h as i32, w as i32) as i64 }
}
/// Single-launch MTP window attention reading per-sequence (win_ptr, nwin) from device descriptor `desc_dev`.
/// `prefix`: 0 = full bidirectional within `blk`; > 0 = causal on `[0..prefix)`, full on `[prefix..blk)`;
/// < 0 = block-causal on `[0..-prefix)`, full on `[-prefix..blk)`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_window_attn_causal_dev(q: &Tensor, kv: &Tensor, desc_dev: *const std::ffi::c_void, sink: &Tensor, out: &Tensor, bsz: i64, blk: i64, w: i64, scale: f64, ws: Option<&Tensor>, prefix: i32) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    if t != bsz * blk || d != 512 || h > 32 || !q.is_contiguous() || q.kind() != Kind::BFloat16 || !kv.is_contiguous() || kv.kind() != Kind::BFloat16 || !out.is_contiguous() || out.kind() != Kind::BFloat16 {
        return false;
    }
    let sink = sink.to_kind(Kind::Float).contiguous();
    let wsp = ws.map_or(std::ptr::null_mut(), |w| w.data_ptr());
    let rc = unsafe { ds41_mtp_window_attn_causal(q.data_ptr(), kv.data_ptr(), desc_dev, sink.data_ptr() as *const f32, out.data_ptr(), bsz as i32, blk as i32, h as i32, w as i32, scale as f32, wsp, prefix, rs_current_stream()) };
    if rc == 2 { return false; }
    assert_eq!(rc, 0, "ds41_mtp_window_attn_causal");
    true
}
#[allow(clippy::too_many_arguments)]
pub fn mtp_window_attn_dev(q: &Tensor, kv: &Tensor, desc_dev: *const std::ffi::c_void, sink: &Tensor, out: &Tensor, bsz: i64, blk: i64, w: i64, scale: f64, ws: Option<&Tensor>) -> bool {
    mtp_window_attn_causal_dev(q, kv, desc_dev, sink, out, bsz, blk, w, scale, ws, 0)
}
#[allow(clippy::too_many_arguments)]
pub fn mtp_window_attn_raq_q8_dev(q: &Tensor, kv: &Tensor, desc_dev: *const std::ffi::c_void, pos: &Tensor, sink: &Tensor, freqs: &Tensor,
                                  oq: &Tensor, os: &Tensor, bsz: i64, blk: i64, w: i64, scale: f64, ws: Option<&Tensor>) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    if t != bsz * blk || d != 512 || h > 32 || !q.is_contiguous() || q.kind() != Kind::BFloat16 || !kv.is_contiguous() || kv.kind() != Kind::BFloat16 {
        return false;
    }
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.to_kind(Kind::Float).contiguous();
    let wsp = ws.map_or(std::ptr::null_mut(), |w| w.data_ptr());
    let rc = unsafe {
        ds41_mtp_window_attn_raq_q8(q.data_ptr(), kv.data_ptr(), desc_dev, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
                                    freqs.data_ptr() as *const f32, oq.data_ptr(), os.data_ptr(), bsz as i32, blk as i32, h as i32, w as i32,
                                    scale as f32, wsp, rs_current_stream())
    };
    if rc == 2 { return false; }
    assert_eq!(rc, 0, "ds41_mtp_window_attn_raq_q8");
    true
}
#[allow(clippy::too_many_arguments)]
pub fn markov_step_fin(packet: &Tensor, world: i64, b: i64, emb: &Tensor, conf_m: &Tensor, cf_x: &Tensor, blk: i64, j: i64, next_out: &Tensor, out_j: &Tensor) {
    let packet = packet.to_kind(Kind::Float).contiguous();
    let emb = emb.to_kind(Kind::BFloat16).contiguous();
    let conf_m = conf_m.to_kind(Kind::Float).contiguous();
    let cf_x = cf_x.to_kind(Kind::Float).contiguous();
    let rank_dim = emb.size()[1];
    assert_eq!(unsafe {
        ds41_markov_step_fin(packet.data_ptr() as *const f32, world as i32, b as i32, emb.data_ptr(), conf_m.data_ptr() as *const f32,
                             rank_dim as i32, cf_x.data_ptr() as *const f32, blk as i32, j as i32,
                             next_out.data_ptr() as *mut i64, out_j.data_ptr() as *mut f32, rs_current_stream())
    }, 0, "ds41_markov_step_fin");
}
/// The descriptor sparse_attn_multi would pass for these sequences, written into `out` (host bytes for the device copy
/// a captured sparse_attn_multi_dev reads). None: not supported (as sparse_attn_multi); Some(false): written, but a
/// fused launch does not take these rows (too many tiles per split).
pub fn attn_multi_build(seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, h: i64, out: &mut [u8]) -> Option<bool> {
    assert!(out.len() >= attn_multi_bytes());
    let desc = attn_descs(seqs, w);
    match unsafe { ds41_attn_multi_build(desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, h as i32, out.as_mut_ptr().cast()) } {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    }
}
/// Tree-aware `attn_multi_build`: each sequence optionally provides per-row ancestor tables `[n][16]`.
#[allow(clippy::type_complexity)]
pub fn attn_multi_build_tree(seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64, Option<&[[u8; 16]]>)], w: i64, pos: &Tensor, h: i64, out: &mut [u8]) -> Option<bool> {
    assert!(out.len() >= attn_multi_bytes());
    let desc = attn_descs_tree(seqs, w);
    match unsafe { ds41_attn_multi_build(desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, h as i32, out.as_mut_ptr().cast()) } {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    }
}
/// sparse_attn_multi reading the rows' pools, indices, K and splits from the device descriptor `md` (graph capture;
/// the sequences here only fix the row count and the launch kind, which a replay keeps). Returns whether the fused
/// launch was captured (a replay needs attn_multi_build's Some(true) then).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_multi_dev(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor, md: *const std::ffi::c_void) -> bool {
    sparse_attn_multi_dev_raq(q, seqs, w, pos, sink, scale, out, md, None)
}
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_multi_dev_raq(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, out: &Tensor, md: *const std::ffi::c_void, freqs: Option<&Tensor>) -> bool {
    let (t, h) = (q.size()[0], q.size()[1]);
    assert!(q.is_contiguous() && out.is_contiguous() && out.size() == q.size() && t <= 16 && pos.is_contiguous());
    let desc = attn_descs(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.map(|f| f.to_kind(Kind::Float).contiguous());
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = Tensor::empty([wsb], (Kind::Uint8, q.device()));
    let mut fused = 0i32;
    if let Some(fr) = freqs.as_ref() {
        assert_eq!(unsafe { ds41_sparse_attn_multi_dev_raq(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            fr.data_ptr() as *const f32, out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), md, &mut fused, rs_current_stream()) }, 0, "ds41_sparse_attn_multi_dev_raq");
    } else {
        assert_eq!(unsafe { ds41_sparse_attn_multi_dev(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            out.data_ptr(), h as i32, scale as f32, ws.data_ptr(), md, &mut fused, rs_current_stream()) }, 0, "ds41_sparse_attn_multi_dev");
    }
    fused != 0
}
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn sparse_attn_multi_raq_q8(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, oq: &Tensor, os: &Tensor, freqs: &Tensor) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let bf = |x: &Tensor| x.kind() == Kind::BFloat16 && x.is_contiguous();
    let c_ok = |x: &Tensor| x.is_contiguous() && (x.kind() == Kind::BFloat16 || (x.kind() == Kind::Uint8 && x.size()[1] == CKV_PACKED_BYTES));
    if d != 512 || h > 32 || t > 16 || !bf(q) || !oq.is_contiguous() || !os.is_contiguous() || oq.kind() != Kind::Uint8 || os.kind() != Kind::Uint8 || oq.size() != [t, h * d] || os.size() != [t, h * d / 32] || pos.kind() != Kind::Int64 || !pos.is_contiguous() { return false; }
    if seqs.iter().any(|(a, b, c, i, _, _)| !bf(a) || !bf(b) || c.is_some_and(|c| !c_ok(c)) || i.kind() != Kind::Int64 || !i.is_contiguous()) { return false; }
    if seqs.iter().map(|s| s.1.size()[0]).sum::<i64>() != t { return false; }
    let desc = attn_descs(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.to_kind(Kind::Float).contiguous();
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = eager_attn_ws(wsb, q.device());
    let rc = unsafe {
        ds41_sparse_attn_multi_raq_q8(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            freqs.data_ptr() as *const f32, oq.data_ptr(), os.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream())
    };
    rc == 0
}
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn sparse_attn_multi_tree_raq_q8(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64, Option<&[[u8; 16]]>)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, oq: &Tensor, os: &Tensor, freqs: &Tensor) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    let bf = |x: &Tensor| x.kind() == Kind::BFloat16 && x.is_contiguous();
    let c_ok = |x: &Tensor| x.is_contiguous() && (x.kind() == Kind::BFloat16 || (x.kind() == Kind::Uint8 && x.size()[1] == CKV_PACKED_BYTES));
    if d != 512 || h > 32 || t > 16 || !bf(q) || !oq.is_contiguous() || !os.is_contiguous() || oq.kind() != Kind::Uint8 || os.kind() != Kind::Uint8 || oq.size() != [t, h * d] || os.size() != [t, h * d / 32] || pos.kind() != Kind::Int64 || !pos.is_contiguous() { return false; }
    if seqs.iter().any(|(a, b, c, i, _, _, _)| !bf(a) || !bf(b) || c.is_some_and(|c| !c_ok(c)) || i.kind() != Kind::Int64 || !i.is_contiguous()) { return false; }
    if seqs.iter().map(|s| s.1.size()[0]).sum::<i64>() != t { return false; }
    let desc = attn_descs_tree(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.to_kind(Kind::Float).contiguous();
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = eager_attn_ws(wsb, q.device());
    let rc = unsafe {
        ds41_sparse_attn_multi_raq_q8(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            freqs.data_ptr() as *const f32, oq.data_ptr(), os.data_ptr(), h as i32, scale as f32, ws.data_ptr(), rs_current_stream())
    };
    rc == 0
}
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_multi_dev_raq_q8(q: &Tensor, seqs: &[(&Tensor, &Tensor, Option<&Tensor>, &Tensor, i64, i64)], w: i64, pos: &Tensor, sink: &Tensor, scale: f64, oq: &Tensor, os: &Tensor, md: *const std::ffi::c_void, freqs: &Tensor) -> bool {
    let (t, h, d) = (q.size()[0], q.size()[1], q.size()[2]);
    assert!(q.is_contiguous() && oq.is_contiguous() && os.is_contiguous() && oq.size() == [t, h * d] && os.size() == [t, h * d / 32] && t <= 16 && pos.is_contiguous());
    let desc = attn_descs(seqs, w);
    let sink = sink.to_kind(Kind::Float).contiguous();
    let freqs = freqs.to_kind(Kind::Float).contiguous();
    let wsb = unsafe { ds41_sparse_attn_ws_bytes(t as i32, h as i32) } as i64;
    let ws = Tensor::empty([wsb], (Kind::Uint8, q.device()));
    let mut fused = 0i32;
    assert_eq!(unsafe {
        ds41_sparse_attn_multi_dev_raq_q8(q.data_ptr(), desc.as_ptr(), desc.len() as i32, w as i32, pos.data_ptr() as *const i64, sink.data_ptr() as *const f32,
            freqs.data_ptr() as *const f32, oq.data_ptr(), os.data_ptr(), h as i32, scale as f32, ws.data_ptr(), md, &mut fused, rs_current_stream())
    }, 0, "ds41_sparse_attn_multi_dev_raq_q8");
    fused != 0
}
// win_commit of every row into its own sequence's ring: rings = device array of t ring pointers (rewritten per replay).
extern "C" {
    fn ds41_ring_save(rings: *const *mut std::ffi::c_void, l: i32, out: *mut std::ffi::c_void, pos0: i64, n: i32, w: i32, row_bytes: i64, st: *mut std::ffi::c_void) -> i32;
    fn ds41_ring_restore(rings: *const *mut std::ffi::c_void, l: i32, saved: *const std::ffi::c_void, pos0: i64, n: i32, j0: i32, w: i32, row_bytes: i64, st: *mut std::ffi::c_void) -> i32;
}
/// The rows of positions pos0 .. pos0 + n of every window ring (each [w, row], contiguous, the same shape and dtype),
/// slot = position % w, in one launch: [L, n, row].
pub fn ring_save(rings: &[Tensor], pos0: i64, n: i64) -> Tensor {
    let (w, row) = (rings[0].size()[0], rings[0].size()[1]);
    let ptrs: Vec<*mut std::ffi::c_void> = rings.iter().map(|r| { assert!(r.is_contiguous() && r.size() == rings[0].size() && r.kind() == rings[0].kind()); r.data_ptr() }).collect();
    let out = Tensor::empty([rings.len() as i64, n, row], (rings[0].kind(), rings[0].device()));
    assert_eq!(unsafe { ds41_ring_save(ptrs.as_ptr(), ptrs.len() as i32, out.data_ptr(), pos0, n as i32, w as i32, row * rings[0].kind().elt_size_in_bytes() as i64, rs_current_stream()) }, 0, "ds41_ring_save");
    out
}
/// ring_save's rows j0 .. n written back to their slots of every ring, in one launch.
pub fn ring_restore(rings: &[Tensor], saved: &Tensor, pos0: i64, j0: i64) {
    let (w, row, n) = (rings[0].size()[0], rings[0].size()[1], saved.size()[1]);
    assert!(saved.is_contiguous() && saved.size() == [rings.len() as i64, n, row]);
    let ptrs: Vec<*mut std::ffi::c_void> = rings.iter().map(|r| { assert!(r.is_contiguous() && r.size() == rings[0].size()); r.data_ptr() }).collect();
    assert_eq!(unsafe { ds41_ring_restore(ptrs.as_ptr(), ptrs.len() as i32, saved.data_ptr(), pos0, n as i32, j0 as i32, w as i32, row * rings[0].kind().elt_size_in_bytes() as i64, rs_current_stream()) }, 0, "ds41_ring_restore");
}
pub fn win_commit_rows(rings: *const std::ffi::c_void, kv: &Tensor, pos: &Tensor, w: i64) {
    let (t, d) = (kv.size()[0], kv.size()[1]);
    assert!(kv.is_contiguous() && kv.kind() == Kind::BFloat16 && pos.is_contiguous());
    assert_eq!(unsafe { ds41_win_commit_rows(rings, kv.data_ptr(), pos.data_ptr() as *const i64, t as i32, w as i32, d as i32, rs_current_stream()) }, 0, "ds41_win_commit_rows");
}
/// Batched `win_commit` across multiple sequences in ONE launch via a thread-local pinned+device ring buffer.
pub fn win_commit_batch(ring_ptrs: &[u64], kv: &Tensor, pos: &Tensor, w: i64) {
    let t = ring_ptrs.len();
    if t == 0 { return; }
    let bytes = t * 8;
    thread_local! {
        static WIN_PTR_RING: std::cell::RefCell<(usize, Vec<(HostBuf, Tensor, Event)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
    }
    WIN_PTR_RING.with(|cell| {
        let mut r = cell.borrow_mut();
        let idx = r.0;
        r.0 = (idx + 1) % 64;
        let cap = bytes.max(512);
        while r.1.len() <= idx {
            r.1.push((HostBuf::new(cap), Tensor::empty([cap as i64], (Kind::Uint8, kv.device())), Event::new()));
        }
        let (hbuf, dbuf, ev) = &mut r.1[idx];
        ev.sync();
        if hbuf.len() < bytes {
            let nc = bytes.next_power_of_two();
            *hbuf = HostBuf::new(nc);
            *dbuf = Tensor::empty([nc as i64], (Kind::Uint8, kv.device()));
        }
        let src = unsafe { std::slice::from_raw_parts(ring_ptrs.as_ptr() as *const u8, bytes) };
        hbuf.as_mut()[..bytes].copy_from_slice(src);
        h2d(dbuf.data_ptr(), &hbuf.bytes()[..bytes]);
        win_commit_rows(dbuf.data_ptr(), kv, pos, w);
        ev.record();
    });
}

thread_local! {
    static WIN_TBL_RING: std::cell::RefCell<(usize, Vec<(HostBuf, Tensor, Event)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}
/// Pre-uploaded `[n_layers * total]` window-ring pointer table for a whole eager-middle forward pass: replaces
/// 40 per-layer host Vec allocs + H2Ds + events with ONE async H2D before the layer loop; dropping the guard
/// records the slot's fence event after all `win_commit_rows` launches complete.
pub struct WinCommitTable {
    dev_base: *const u8,
    slot_idx: usize,
}
impl WinCommitTable {
    pub fn upload(flat_ptrs: &[u64], dev: crate::rtorch::Device) -> WinCommitTable {
        let bytes = flat_ptrs.len() * 8;
        let (dev_base, slot_idx) = WIN_TBL_RING.with(|cell| {
            let mut r = cell.borrow_mut();
            let idx = r.0;
            r.0 = (idx + 1) % 16;
            let cap = bytes.max(4096);
            while r.1.len() <= idx {
                r.1.push((HostBuf::new(cap), Tensor::empty([cap as i64], (Kind::Uint8, dev)), Event::new()));
            }
            let (hbuf, dbuf, ev) = &mut r.1[idx];
            ev.sync();
            if hbuf.len() < bytes || dbuf.device() != dev {
                let nc = bytes.max(4096).next_power_of_two();
                *hbuf = HostBuf::new(nc);
                *dbuf = Tensor::empty([nc as i64], (Kind::Uint8, dev));
            }
            if bytes > 0 {
                let src = unsafe { std::slice::from_raw_parts(flat_ptrs.as_ptr() as *const u8, bytes) };
                hbuf.as_mut()[..bytes].copy_from_slice(src);
                h2d(dbuf.data_ptr(), &hbuf.bytes()[..bytes]);
            }
            (dbuf.data_ptr() as *const u8, idx)
        });
        WinCommitTable { dev_base, slot_idx }
    }
    #[inline]
    pub fn layer_ptr(&self, layer_idx: usize, total: usize) -> *const std::ffi::c_void {
        unsafe { self.dev_base.add(layer_idx * total * 8).cast() }
    }
}
impl Drop for WinCommitTable {
    fn drop(&mut self) {
        WIN_TBL_RING.with(|cell| {
            let r = cell.borrow();
            if let Some((_, _, ev)) = r.1.get(self.slot_idx) {
                ev.record();
            }
        });
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompR2Item {
    pub kv0: *const f32,
    pub sc0: *const f32,
    pub kv1: *const f32,
    pub sc1: *const f32,
    pub ks_dst: *mut f32,
    pub ss_dst: *mut f32,
    pub kv_rem: *const f32,
    pub sc_rem: *const f32,
    pub ks_bak: *mut f32,
    pub ss_bak: *mut f32,
    pub out_row: i32,
    pub _pad: i32,
}

/// Fused ratio=2 KV-compressor softmax + weighted sum + BF16 cast + RMSNorm (`head_dim = 512`) + race-free cstate update.
pub fn compress_r2_rmsn(items: &[CompR2Item], w: &Tensor, eps: f64, out_rows: i64, dev: crate::rtorch::Device) -> Tensor {
    let y = Tensor::empty([out_rows, 512], (Kind::BFloat16, dev));
    if items.is_empty() { return y; }
    debug_assert!(w.is_contiguous() && w.kind() == Kind::BFloat16 && w.numel() == 512);
    let y_ptr = if out_rows > 0 { y.data_ptr() } else { std::ptr::null_mut() };
    assert_eq!(unsafe { ds41_compress_r2_rmsn(items.as_ptr(), items.len() as i32, w.data_ptr(), y_ptr, eps as f32, rs_current_stream()) }, 0, "ds41_compress_r2_rmsn");
    y
}
/// The current CUDA stream (raw handle).
pub fn current_stream() -> *mut std::ffi::c_void { unsafe { rs_current_stream() } }
/// A CUDA event (fences a decode graph's descriptor staging buffers).
pub struct Event(*mut std::ffi::c_void);
impl Drop for Event { fn drop(&mut self) { unsafe { ds41_event_free(self.0); } } }
impl Event {
    pub fn new() -> Event { let e = unsafe { ds41_event_new() }; assert!(!e.is_null(), "cudaEventCreate"); Event(e) }
    /// Records the current stream's work so far.
    pub fn record(&self) { assert_eq!(unsafe { ds41_event_record(self.0, rs_current_stream()) }, 0, "cudaEventRecord"); }
    /// Records the given stream's work so far.
    pub fn record_on(&self, stream: *mut std::ffi::c_void) { assert_eq!(unsafe { ds41_event_record(self.0, stream) }, 0, "cudaEventRecord"); }
    /// Waits (host) until the recorded work has run.
    pub fn sync(&self) { assert_eq!(unsafe { ds41_event_sync(self.0) }, 0, "cudaEventSynchronize"); }
}
// (the handles are plain CUDA objects, usable from any thread)
unsafe impl Send for Event {}
/// Pinned host memory (cudaHostAlloc).
pub struct HostBuf { p: *mut u8, n: usize }
unsafe impl Send for HostBuf {}
impl HostBuf {
    pub fn new(n: usize) -> HostBuf { let p = unsafe { ds41_host_alloc(n.max(1)) } as *mut u8; assert!(!p.is_null(), "cudaHostAlloc {n} B"); HostBuf { p, n } }
    pub fn len(&self) -> usize { self.n }
    pub fn as_mut(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
    /// The bytes through a shared reference (the caller orders writes against the copies reading them).
    #[allow(clippy::mut_from_ref)]
    pub fn bytes(&self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
}
impl Drop for HostBuf { fn drop(&mut self) { unsafe { ds41_host_free(self.p.cast()); } } }
thread_local! {
    /// staged_upload's pinned slots, used in turn, each with the event of its last copy.
    static STAGED: std::cell::RefCell<(usize, Vec<(HostBuf, Event)>)> = std::cell::RefCell::new((0, Vec::new()));
}
/// Small host bytes -> a new device Uint8 tensor without blocking the host: copied into the next of 64 pinned slots
/// (waiting only for that slot's previous copy), then uploaded on the current stream. A blocking copy from pageable
/// memory waits for all queued work first.
pub fn staged_upload(src: &[u8], dev: crate::rtorch::Device) -> Tensor {
    let dst = Tensor::empty([src.len() as i64], (Kind::Uint8, dev));
    if src.is_empty() { return dst; }
    STAGED.with(|s| {
        let mut s = s.borrow_mut();
        let i = s.0;
        s.0 = (i + 1) % 64;
        while s.1.len() <= i { s.1.push((HostBuf::new(1 << 16), Event::new())); }
        let (buf, ev) = &mut s.1[i];
        ev.sync();
        if buf.len() < src.len() { *buf = HostBuf::new(src.len().next_power_of_two()); }
        buf.as_mut()[..src.len()].copy_from_slice(src);
        h2d(dst.data_ptr(), &buf.as_mut()[..src.len()]);
        ev.record();
    });
    dst
}
/// i64 values -> a device Int64 tensor through `staged_upload` (no host-blocking pageable copy; DS41_STAGED_SMALL=0:
/// the blocking copy). Decode / verify / draft rounds upload their token ids and positions this way.
pub fn upload_i64(v: &[i64], dev: crate::rtorch::Device) -> Tensor {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_STAGED_SMALL").map_or(true, |v| v != "0")) || !dev.is_cuda() || crate::tp::graph::capturing() || v.len() * 8 > (1 << 20) {
        return Tensor::from_slice(v).to_device(dev);
    }
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
    staged_upload(b, dev).view_dtype(Kind::Int64)
}
/// Host values into an existing contiguous device tensor (graph input buffers) through a staged pinned slot, without
/// blocking the host (DS41_STAGED_SMALL=0: the blocking copy_).
pub fn upload_into<T: crate::rtorch::kind::Element>(dst: &Tensor, v: &[T]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let bytes = std::mem::size_of_val(v);
    assert!(dst.is_contiguous() && dst.numel() == v.len() && dst.kind().elt_size_in_bytes() == std::mem::size_of::<T>(), "upload_into");
    if !*ON.get_or_init(|| std::env::var("DS41_STAGED_SMALL").map_or(true, |v| v != "0")) || !dst.device().is_cuda() || crate::tp::graph::capturing() || bytes > (1 << 20) {
        let _ = dst.shallow_clone().copy_(&Tensor::from_slice(v));
        return;
    }
    let src = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, bytes) };
    STAGED.with(|s| {
        let mut s = s.borrow_mut();
        let i = s.0;
        s.0 = (i + 1) % 64;
        while s.1.len() <= i { s.1.push((HostBuf::new(1 << 16), Event::new())); }
        let (buf, ev) = &mut s.1[i];
        ev.sync();
        if buf.len() < bytes { *buf = HostBuf::new(bytes.next_power_of_two()); }
        buf.as_mut()[..bytes].copy_from_slice(src);
        h2d(dst.data_ptr(), &buf.as_mut()[..bytes]);
        ev.record();
    });
}
/// `staged_upload` for prefill-sized bytes (engram rows, ~17 MB a layer): two pinned slots of their own (each reused
/// after its previous copy ran), so the upload neither blocks the host until the queue drains (a pageable copy does:
/// the GPU then idles while the host queues the next work) nor pins 8 large slots. DS41_STAGED_BIG=0: pageable.
pub fn staged_upload_big(src: &[u8], dev: crate::rtorch::Device) -> Tensor {
    thread_local! { static BIG: std::cell::RefCell<(usize, Vec<(HostBuf, Event)>)> = const { std::cell::RefCell::new((0, Vec::new())) }; }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_STAGED_BIG").map_or(true, |v| v != "0")) || crate::tp::graph::capturing() {
        return unsafe { Tensor::from_blob(src.as_ptr(), &[src.len() as i64], &[], Kind::Uint8, crate::rtorch::Device::Cpu) }.to_device(dev);
    }
    let dst = Tensor::empty([src.len() as i64], (Kind::Uint8, dev));
    if src.is_empty() { return dst; }
    BIG.with(|s| {
        let mut s = s.borrow_mut();
        let i = s.0;
        s.0 = (i + 1) % 2;
        while s.1.len() <= i { s.1.push((HostBuf::new(1 << 20), Event::new())); }
        let (buf, ev) = &mut s.1[i];
        ev.sync();
        if buf.len() < src.len() { *buf = HostBuf::new(src.len().next_power_of_two()); }
        buf.as_mut()[..src.len()].copy_from_slice(src);
        h2d(dst.data_ptr(), &buf.as_mut()[..src.len()]);
        ev.record();
    });
    dst
}
/// Host bytes -> device memory on the current stream (async: a pinned source must stay put until the copy has run).
pub fn h2d(dst: *mut std::ffi::c_void, src: &[u8]) {
    assert_eq!(unsafe { ds41_h2d(dst, src.as_ptr().cast(), src.len(), rs_current_stream()) }, 0, "ds41_h2d");
}
/// Device memory -> host bytes on the current stream (async: a pinned destination must stay put until synced).
pub fn d2h(dst: &mut [u8], src: *const std::ffi::c_void) {
    assert_eq!(unsafe { ds41_d2h(dst.as_mut_ptr().cast(), src, dst.len(), rs_current_stream()) }, 0, "ds41_d2h");
}

/// The indexer's selection: the k largest of each score row [T, Tc] BF16 (ties to the lower index) in ascending index
/// order, + offset, -1 where the index >= (pos + 1) / ratio -> [T, k] Int64.
pub fn topk_idx(score: &Tensor, pos: &Tensor, ratio: i64, k: i64, offset: i64) -> Tensor {
    let (t, tc) = (score.size()[0], score.size()[1]);
    let score = score.to_kind(Kind::BFloat16).contiguous();
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let out = Tensor::empty([t, k], (Kind::Int64, score.device()));
    assert_eq!(unsafe { ds41_topk_idx(score.data_ptr(), pos.data_ptr() as *const i64, ratio as i32, t as i32, tc as i32, k as i32, offset, out.data_ptr() as *mut i64, rs_current_stream()) }, 0, "ds41_topk_idx");
    out
}

/// True iff both the compiled kernel binary and the active CUDA device support SM120+ `mma.kind::mxf4`.
pub fn mxf4_indexer_supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| unsafe { ds41_mxf4_indexer_supported() != 0 })
}

/// Indexer scores [T, Tc] BF16 (q [T, 32, 128] BF16 or [T, 32, 80] packed FP4 Uint8, k [Tc, 128] BF16 or [Tc, 80] packed FP4 Uint8, w [T, 32] BF16).
pub fn index_score(q: &Tensor, k: &Tensor, w: &Tensor, pos: &Tensor, ratio: i64) -> Tensor {
    let (t, tc) = (q.size()[0], k.size()[0]);
    let q_packed = q.kind() == Kind::Uint8;
    let k_packed = k.kind() == Kind::Uint8;
    if q_packed {
        assert!(k_packed, "index_score: packed q requires packed k");
        assert_eq!((q.size()[1], q.size()[2], k.size()[1]), (32, IKV_PACKED_BYTES, IKV_PACKED_BYTES), "index_score_mxf4: shapes");
        let q = q.contiguous();
        let k = k.contiguous();
        let w = w.to_kind(Kind::BFloat16).contiguous();
        let pos = pos.to_kind(Kind::Int64).contiguous();
        let out = Tensor::empty([t, tc], (Kind::BFloat16, q.device()));
        assert_eq!(unsafe { ds41_index_score_mxf4(q.data_ptr(), k.data_ptr(), w.data_ptr(), pos.data_ptr() as *const i64, ratio as i32, out.data_ptr(), t as i32, tc as i32, rs_current_stream()) }, 0, "ds41_index_score_mxf4");
        return out;
    }
    assert_eq!((q.size()[1], q.size()[2], k.size()[1]), (32, 128, if k_packed { IKV_PACKED_BYTES } else { 128 }), "index_score: shapes");
    let q = q.to_kind(Kind::BFloat16).contiguous();
    let k = if k_packed { k.contiguous() } else { k.to_kind(Kind::BFloat16).contiguous() };
    let w = w.to_kind(Kind::BFloat16).contiguous();
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let out = Tensor::empty([t, tc], (Kind::BFloat16, q.device()));
    assert_eq!(unsafe { ds41_index_score(q.data_ptr(), k.data_ptr(), i32::from(k_packed), w.data_ptr(), pos.data_ptr() as *const i64, ratio as i32, out.data_ptr(), t as i32, tc as i32, rs_current_stream()) }, 0, "ds41_index_score");
    out
}

/// Fused BF16 block-max over `blk`-wide blocks -> [T, ceil(Tc / blk)] BF16 (zero FP32 cast/pad).
pub fn block_max_bf16(score: &Tensor, blk: i64) -> Tensor {
    let (t, tc) = (score.size()[0], score.size()[1]);
    let nb = (tc + blk - 1) / blk;
    let score = score.to_kind(Kind::BFloat16).contiguous();
    let out = Tensor::empty([t, nb], (Kind::BFloat16, score.device()));
    assert_eq!(unsafe { ds41_block_max_bf16(score.data_ptr(), t as i32, tc as i32, blk as i32, out.data_ptr(), rs_current_stream()) }, 0, "ds41_block_max_bf16");
    out
}

/// Select top `topk_blocks` candidate block IDs per row in strictly ascending order -> [T, M] Int32 (-1 = invalid).
pub fn select_cand_blocks(bs: &Tensor, lens: &Tensor, topk_blocks: i64, blk: i64) -> Tensor {
    let (t, nb) = (bs.size()[0], bs.size()[1]);
    let m = topk_blocks.min(nb);
    let bs_w = bs.to_kind(Kind::BFloat16).copy();
    let lens = lens.to_kind(Kind::Int64).contiguous();
    assert_eq!(unsafe { ds41_mark_last_block_bf16(bs_w.data_ptr(), lens.data_ptr() as *const i64, t as i32, nb as i32, blk as i32, rs_current_stream()) }, 0, "ds41_mark_last_block_bf16");
    let pos_blk = (lens + (blk - 1)).floor_divide_scalar(blk) - 1;
    topk_idx(&bs_w, &pos_blk, 1, m, 0).to_kind(Kind::Int)
}

/// Compact candidate scoring + Top-K selection for packed MXFP4 Q/K and Int32 `cand_blocks [T, M]` -> [T, k_top] Int64.
#[allow(clippy::too_many_arguments)]
pub fn index_cand_compact_topk(q_pack: &Tensor, k_pack: &Tensor, w: &Tensor, pos: &Tensor, ratio: i64, cand_blocks: &Tensor, blk_sz: i64, k_top: i64, offset: i64) -> Tensor {
    let (t, tc) = (q_pack.size()[0], k_pack.size()[0]);
    let m = cand_blocks.size()[1];
    let nc = m * blk_sz;
    assert!(k_top <= nc, "index_cand_compact_topk: k_top ({k_top}) > compact width ({nc})");
    let q_pack = q_pack.contiguous();
    let k_pack = k_pack.contiguous();
    let w = w.to_kind(Kind::BFloat16).contiguous();
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let cand_blocks = cand_blocks.to_kind(Kind::Int).contiguous();
    let score_c = Tensor::empty([t, nc], (Kind::BFloat16, q_pack.device()));
    assert_eq!(unsafe { ds41_index_score_cand_blocks_mxf4(q_pack.data_ptr(), k_pack.data_ptr(), w.data_ptr(), pos.data_ptr() as *const i64, ratio as i32, cand_blocks.data_ptr() as *const i32, m as i32, blk_sz as i32, score_c.data_ptr(), t as i32, tc as i32, rs_current_stream()) }, 0, "ds41_index_score_cand_blocks_mxf4");
    let pos_all = Tensor::full([t], nc - 1, (Kind::Int64, q_pack.device()));
    let sel = topk_idx(&score_c, &pos_all, 1, k_top, 0);
    let out = Tensor::empty([t, k_top], (Kind::Int64, q_pack.device()));
    assert_eq!(unsafe { ds41_cand_map_idx(sel.data_ptr() as *const i64, cand_blocks.data_ptr() as *const i32, pos.data_ptr() as *const i64, ratio as i32, t as i32, m as i32, blk_sz as i32, tc as i32, k_top as i32, offset, out.data_ptr() as *mut i64, rs_current_stream()) }, 0, "ds41_cand_map_idx");
    out
}

/// Key-split indexer steps (model.rs index_key_split): pack this rank's top k (local indices `loc` [T, k] into the
/// scores s [T, n] of keys k0..) as (score bits, key index) Int32 pairs [T, k, 2].
pub fn ks_pack(s: &Tensor, loc: &Tensor, k0: i64) -> Tensor {
    extern "C" { fn ds41_ks_pack(s: *const std::ffi::c_void, n: i32, loc: *const i64, k: i32, k0: i32, out: *mut std::ffi::c_void, t: i32, st: *mut std::ffi::c_void) -> i32; }
    let (t, n, k) = (s.size()[0], s.size()[1], loc.size()[1]);
    let (s, loc) = (s.contiguous(), loc.contiguous());
    let out = Tensor::empty([t, k, 2], (Kind::Int, s.device()));
    assert_eq!(unsafe { ds41_ks_pack(s.data_ptr(), n as i32, loc.data_ptr() as *const i64, k as i32, k0 as i32, out.data_ptr(), t as i32, rs_current_stream()) }, 0, "ds41_ks_pack");
    out
}
/// The gathered pairs [W, T, k, 2] -> (scores [T, W k] BF16, key indices [T, W k] Int32), rank order.
pub fn ks_unpack(all: &Tensor) -> (Tensor, Tensor) {
    extern "C" { fn ds41_ks_unpack(all: *const std::ffi::c_void, w: i32, t: i32, k: i32, vals: *mut std::ffi::c_void, idx: *mut i32, st: *mut std::ffi::c_void) -> i32; }
    let (w, t, k) = (all.size()[0], all.size()[1], all.size()[2]);
    let vals = Tensor::empty([t, w * k], (Kind::BFloat16, all.device()));
    let idx = Tensor::empty([t, w * k], (Kind::Int, all.device()));
    assert_eq!(unsafe { ds41_ks_unpack(all.data_ptr(), w as i32, t as i32, k as i32, vals.data_ptr(), idx.data_ptr() as *mut i32, rs_current_stream()) }, 0, "ds41_ks_unpack");
    (vals, idx)
}
/// The selected positions sel [T, k] of the merged lists -> pool indices idx[sel] + offset (-1 stays).
pub fn ks_final(sel: &Tensor, idx: &Tensor, offset: i64) -> Tensor {
    extern "C" { fn ds41_ks_final(sel: *const i64, idx: *const i32, wk: i32, k: i32, offset: i64, out: *mut i64, t: i32, st: *mut std::ffi::c_void) -> i32; }
    let (t, k, wk) = (sel.size()[0], sel.size()[1], idx.size()[1]);
    let sel = sel.contiguous();
    let out = Tensor::empty([t, k], (Kind::Int64, sel.device()));
    assert_eq!(unsafe { ds41_ks_final(sel.data_ptr() as *const i64, idx.data_ptr() as *const i32, wk as i32, k as i32, offset, out.data_ptr() as *mut i64, t as i32, rs_current_stream()) }, 0, "ds41_ks_final");
    out
}

/// `index_score` with the non-candidate keys -inf (cand Bool [T, Tc]: score.masked_fill(!cand, -inf) bit for bit; tiles
/// with no candidate are not scored). None: the kernel takes no candidates for these rows (the caller masks).
pub fn index_score_cand(q: &Tensor, k: &Tensor, w: &Tensor, pos: &Tensor, ratio: i64, cand: &Tensor) -> Option<Tensor> {
    if q.kind() == Kind::Uint8 { return None; }
    let (t, tc) = (q.size()[0], k.size()[0]);
    let k_packed = k.kind() == Kind::Uint8;
    assert_eq!((q.size()[1], q.size()[2], k.size()[1]), (32, 128, if k_packed { IKV_PACKED_BYTES } else { 128 }), "index_score: shapes");
    let q = q.to_kind(Kind::BFloat16).contiguous();
    let k = if k_packed { k.contiguous() } else { k.to_kind(Kind::BFloat16).contiguous() };
    let w = w.to_kind(Kind::BFloat16).contiguous();
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let cand = cand.to_kind(Kind::Bool).contiguous();
    assert_eq!(cand.size(), [t, tc], "index_score_cand: cand");
    let out = Tensor::empty([t, tc], (Kind::BFloat16, q.device()));
    match unsafe { ds41_index_score_cand(q.data_ptr(), k.data_ptr(), i32::from(k_packed), w.data_ptr(), pos.data_ptr() as *const i64, ratio as i32, cand.data_ptr() as *const bool, out.data_ptr(), t as i32, tc as i32, rs_current_stream()) } {
        0 => Some(out), 2 => None, rc => panic!("ds41_index_score_cand {rc}"),
    }
}
/// RMSNorm of BF16 rows (last dim) with a BF16 weight -> BF16 (ops::rms_norm semantics).
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Tensor {
    let n = *x.size().last().unwrap();
    let x = x.contiguous();
    let y = Tensor::empty_like(&x);
    assert_eq!(unsafe { ds41_rms_norm(x.data_ptr(), w.data_ptr(), y.data_ptr(), (x.numel() as i64 / n) as i32, n as i32, eps as f32, rs_current_stream()) }, 0, "ds41_rms_norm");
    y
}
/// rms_norm with the conditional-clamp epilogue fused into the vec kernel (docs/abliteration.md §3, GLM FUSE=2 style):
/// the site's z is clamped on its fp32 register values before the BF16 store -- no fp32 round-trip, no extra kernel.
/// `a`'s count pointer may already be offset to the caller's row base (encoder two-micro-batch). None when the shape
/// has no fused path (non-BF16, n not vec-eligible, or the kernel declined) -- the caller falls back to the row kernel.
pub fn rms_norm_cl(x: &Tensor, w: &Tensor, eps: f64, a: &crate::ablate::ClampArgs) -> Option<Tensor> {
    let n = *x.size().last().unwrap();
    if x.kind() != Kind::BFloat16 || w.kind() != Kind::BFloat16 || n % 8 != 0 || n > 8 * 2 * 512 { return None; }
    let x = x.contiguous();
    let y = Tensor::empty_like(&x);
    let rc = unsafe { ds41_rms_norm_cl(x.data_ptr(), w.data_ptr(), y.data_ptr(), (x.numel() as i64 / n) as i32, n as i32, eps as f32, a as *const _ as *const std::ffi::c_void, rs_current_stream()) };
    if rc != 0 { return None; }
    Some(y)
}
pub fn rms_norm_cl_q8(x: &Tensor, w: &Tensor, eps: f64, a: Option<&crate::ablate::ClampArgs>, pad_rows: i64, want_y: bool) -> Option<(Option<Tensor>, Tensor, Tensor)> {
    let sz = x.size();
    let n = *sz.last().unwrap();
    let rows = x.numel() as i64 / n;
    if x.kind() != Kind::BFloat16 || w.kind() != Kind::BFloat16 || n % 32 != 0 || n > 8 * 2 * 512 || pad_rows < rows { return None; }
    let (x, x_ld) = if x.dim() == 2 && x.stride()[1] == 1 && (x.stride()[0] % 8 == 0) && ((x.data_ptr() as usize) & 15) == 0 {
        (x.shallow_clone(), x.stride()[0])
    } else {
        (x.contiguous(), n)
    };
    let dev = x.device();
    let y = want_y.then(|| Tensor::empty([pad_rows, n], (Kind::BFloat16, dev)));
    let yq = Tensor::empty([pad_rows, n], (Kind::Uint8, dev));
    let ys = Tensor::empty([pad_rows, n / 32], (Kind::Uint8, dev));
    let y_ptr = y.as_ref().map_or(std::ptr::null_mut(), |t| t.data_ptr());
    let cl_ptr = a.map_or(std::ptr::null(), |c| c as *const _ as *const std::ffi::c_void);
    let rc = unsafe { ds41_rms_norm_cl_q8(x.data_ptr(), w.data_ptr(), y_ptr, yq.data_ptr(), ys.data_ptr(), rows as i32, pad_rows as i32, n as i32, x_ld as i32, eps as f32, cl_ptr, rs_current_stream()) };
    if rc != 0 { return None; }
    Some((y, yq, ys))
}
pub fn f32_to_act_quant_fp8(x: &Tensor) -> Option<(Tensor, Tensor)> {
    if x.kind() != Kind::Float || x.dim() != 2 || !x.is_contiguous() { return None; }
    let (rows, n) = (x.size()[0], x.size()[1]);
    if n % 32 != 0 { return None; }
    let dev = x.device();
    let q = Tensor::empty([rows, n], (Kind::Uint8, dev));
    let s = Tensor::empty([rows, n / 32], (Kind::Uint8, dev));
    let rc = unsafe { ds41_f32_to_act_quant_fp8(x.data_ptr() as *const f32, q.data_ptr(), s.data_ptr(), rows as i32, n as i32, rs_current_stream()) };
    if rc != 0 { return None; }
    Some((q, s))
}
pub fn rmsn_rope_act_quant_strided(x: &Tensor, w: &Tensor, eps: f64, pos: &Tensor, freqs: &Tensor, rd: i64, inverse: bool) -> Option<Tensor> {
    if x.kind() != Kind::BFloat16 || w.kind() != Kind::BFloat16 || x.dim() != 2 { return None; }
    let (rows, d) = (x.size()[0], x.size()[1]);
    if d < 32 || d > 1024 || d % 32 != 0 || rd % 2 != 0 || rd > d { return None; }
    let (x, x_ld) = if x.stride()[1] == 1 { (x.shallow_clone(), x.stride()[0]) } else { (x.contiguous(), d) };
    let pos = pos.to_kind(Kind::Int64).contiguous();
    let out = Tensor::empty([rows, d], (Kind::BFloat16, x.device()));
    let rc = unsafe { ds41_rmsn_rope_act_quant_strided(x.data_ptr(), x_ld as i32, w.data_ptr(), pos.data_ptr() as *const i64, freqs.data_ptr() as *const f32, out.data_ptr(), rows as i32, d as i32, rd as i32, eps as f32, inverse as i32, rs_current_stream()) };
    if rc != 0 { return None; }
    Some(out)
}
pub fn mtp_seed_kv_commit(kv_all: &Tensor, ws: &[&Tensor], freqs: &[&Tensor], wins: &[&Tensor], d: i64, rd: i64, pos0: i64, window: i64, eps: f64) -> bool {
    let n_mtp = ws.len();
    if n_mtp == 0 || n_mtp > 4 || kv_all.kind() != Kind::BFloat16 || kv_all.dim() != 2 || !kv_all.is_contiguous() { return false; }
    let rows = kv_all.size()[0];
    if kv_all.size()[1] != n_mtp as i64 * d || d < 32 || d > 1024 || d % 32 != 0 || rd % 2 != 0 || rd > d { return false; }
    let mut w_ptrs = [std::ptr::null::<std::ffi::c_void>(); 4];
    let mut f_ptrs = [std::ptr::null::<f32>(); 4];
    let mut win_ptrs = [std::ptr::null_mut::<std::ffi::c_void>(); 4];
    for i in 0..n_mtp {
        if ws[i].kind() != Kind::BFloat16 || wins[i].kind() != Kind::BFloat16 || !wins[i].is_contiguous() { return false; }
        w_ptrs[i] = ws[i].data_ptr();
        f_ptrs[i] = freqs[i].data_ptr() as *const f32;
        win_ptrs[i] = wins[i].data_ptr();
    }
    unsafe {
        ds41_mtp_seed_kv_commit(kv_all.data_ptr(), w_ptrs.as_ptr(), f_ptrs.as_ptr(), win_ptrs.as_ptr(),
                                rows as i32, n_mtp as i32, d as i32, rd as i32, pos0, window, eps as f32, rs_current_stream()) == 0
    }
}
/// Rotary embedding of BF16 x [n, (H,) d] at positions pos [n] (Int64) with the given frequencies (ops::rope semantics).
pub fn rope(x: &Tensor, pos: &Tensor, freqs: &Tensor, rd: i64, inverse: bool) -> Tensor {
    let sz = x.size();
    let (n, d) = (sz[0], *sz.last().unwrap());
    let h = x.numel() as i64 / n / d;
    let x = x.contiguous();
    let y = Tensor::empty_like(&x);
    let pos = pos.to_kind(Kind::Int64).contiguous();
    assert_eq!(unsafe { ds41_rope(x.data_ptr(), pos.data_ptr() as *const i64, freqs.data_ptr() as *const f32, y.data_ptr(), n as i32, h as i32, d as i32, rd as i32, inverse as i32, rs_current_stream()) }, 0, "ds41_rope");
    y
}

/// `rope` in place on a contiguous BF16 tensor this caller owns (only the rotary dims are read and written).
/// act_quant(rope(x)) in one pass (BF16 [n, .., d]): bitwise `act_quant(&rope(x, ..))`.
pub fn rope_act_quant(x: &Tensor, pos: &Tensor, freqs: &Tensor, rd: i64, inverse: bool) -> Tensor {
    let sz = x.size();
    let (n, d) = (sz[0], *sz.last().unwrap());
    let h = x.numel() as i64 / n / d;
    let x = x.contiguous();
    let y = Tensor::empty_like(&x);
    let pos = pos.to_kind(Kind::Int64).contiguous();
    assert_eq!(unsafe { ds41_rope_act_quant(x.data_ptr(), pos.data_ptr() as *const i64, freqs.data_ptr() as *const f32, y.data_ptr(), n as i32, h as i32, d as i32, rd as i32, inverse as i32, rs_current_stream()) }, 0, "ds41_rope_act_quant");
    y
}
pub fn rope_act_quant_q8(x: &Tensor, pos: &Tensor, freqs: &Tensor, rd: i64, inverse: bool) -> (Tensor, Tensor) {
    let sz = x.size();
    let (n, d) = (sz[0], *sz.last().unwrap());
    let h = x.numel() as i64 / n / d;
    let x = x.contiguous();
    let oq = Tensor::empty([n, h * d], (Kind::Uint8, x.device()));
    let os = Tensor::empty([n, h * d / 32], (Kind::Uint8, x.device()));
    let pos = pos.to_kind(Kind::Int64).contiguous();
    assert_eq!(unsafe { ds41_rope_act_quant_q8(x.data_ptr(), pos.data_ptr() as *const i64, freqs.data_ptr() as *const f32, oq.data_ptr(), os.data_ptr(), n as i32, h as i32, d as i32, rd as i32, inverse as i32, rs_current_stream()) }, 0, "ds41_rope_act_quant_q8");
    (oq, os)
}
pub fn bias_silu_bf16(x: &Tensor, b: &Tensor) -> Tensor {
    let (rows, cols) = (x.size()[0], x.size()[1]);
    let out = Tensor::empty([rows, cols], (Kind::BFloat16, x.device()));
    assert_eq!(unsafe { ds41_bias_silu_bf16(x.data_ptr() as *const f32, b.data_ptr() as *const f32, out.data_ptr(), rows as i32, cols as i32, rs_current_stream()) }, 0, "ds41_bias_silu_bf16");
    out
}
pub fn axpy_bias(base: &Tensor, delta: &Tensor, b: &Tensor, alpha: f32) -> Tensor {
    let (rows, cols) = (base.size()[0], base.size()[1]);
    let out = Tensor::empty([rows, cols], (Kind::Float, base.device()));
    assert_eq!(unsafe { ds41_axpy_bias(base.data_ptr() as *const f32, delta.data_ptr() as *const f32, b.data_ptr() as *const f32, out.data_ptr() as *mut f32, alpha, rows as i32, cols as i32, rs_current_stream()) }, 0, "ds41_axpy_bias");
    out
}

pub fn rope_inplace(x: &Tensor, pos: &Tensor, freqs: &Tensor, rd: i64, inverse: bool) {
    let sz = x.size();
    let (n, d) = (sz[0], *sz.last().unwrap());
    let h = x.numel() as i64 / n / d;
    assert!(x.is_contiguous() && x.kind() == Kind::BFloat16);
    let pos = pos.to_kind(Kind::Int64).contiguous();
    assert_eq!(unsafe { ds41_rope(x.data_ptr(), pos.data_ptr() as *const i64, freqs.data_ptr() as *const f32, x.data_ptr(), n as i32, h as i32, d as i32, rd as i32, inverse as i32, rs_current_stream()) }, 0, "ds41_rope");
}

/// Packs stacked expert weights [E, rows, K/2] / scales [E, rows, K/32] into the tile layout of shim/ds41_moe.cu:
/// [E * rows / 8][K / 128][8][4][16] bytes and [E * rows / 8][K / 128][8][4] scales.
pub fn moe_pack(w: &Tensor, s: &Tensor) -> (Tensor, Tensor) {
    let (e, rows, kb) = (w.size()[0], w.size()[1], w.size()[2]);
    let steps = kb / 64;
    let wp = w.view([e * rows / 8, 8, steps, 4, 16]).permute([0, 2, 1, 3, 4]).contiguous();
    let sp = s.view([e * rows / 8, 8, steps, 4]).permute([0, 2, 1, 3]).contiguous();
    (wp.view([e, rows, kb]), sp.view([e, rows, kb / 16]))
}

/// The tile-packed expert weights (moe_pack) in the "mx" layout of shim/ds41_mx.cu: inside every tile's 128-wide K step
/// the lane-major 16-byte chunks become word-interleaved (lane q gets word q of each 32-block); scales are unchanged.
pub fn moe_pack_mx(wp: &Tensor) -> Tensor {
    let (e, rows, kb) = (wp.size()[0], wp.size()[1], wp.size()[2]);
    let steps = kb / 64;
    wp.view([e * rows / 8, steps, 8, 4, 4, 4]).permute([0, 1, 2, 4, 3, 5]).contiguous().view([e, rows, kb])
}
/// DS41_MX_S2 (default on with the MX experts): the routed-expert scales stay in memory as the 2-bit coding of
/// shim/ds41_mx.cu (`moe_scales_s2`); the first call tells the expert kernels so (one format per process).
pub fn moe_s2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| { let on = std::env::var("DS41_MX_S2").map_or(true, |v| v != "0"); unsafe { ds41_moe_mx_set_s2(on as i32) }; on })
}
/// (ds41-kernel-test: switch the kernels' scale format; the scales passed must match)
pub fn moe_s2_set(on: bool) { unsafe { ds41_moe_mx_set_s2(on as i32) } }
/// The 2-bit coding of tile-packed expert scales (moe_pack: [E, rows, K/32] = [tiles][K/128][8][4] bytes) as one Uint8
/// blob: desc [tiles][16] (row bases, raw index int32 / -1), codes [tiles][K/128][8], raw words of the tiles that have a
/// row spanning more than 3 (layout in shim/ds41_mx.cu). Lossless: decoded on the device here and compared byte for
/// byte with the source (panics otherwise). Returns (blob, raw tiles, tiles).
pub fn moe_scales_s2(s: &Tensor) -> (Tensor, i64, i64) {
    let (e, rows, nb) = (s.size()[0], s.size()[1], s.size()[2]);
    assert!(rows % 8 == 0 && nb % 4 == 0 && s.kind() == Kind::Uint8 && s.is_contiguous(), "moe_scales_s2 {:?}", s.size());
    let (tiles, steps) = (e * rows / 8, nb / 4);
    let dev = s.device();
    let v = s.view([tiles, steps, 8, 4]).to_kind(Kind::Int16);
    let mn = v.amin(&[1i64, 3][..], false);   // [tiles, 8]
    let raw = (v.amax(&[1i64, 3][..], false) - &mn).gt(3).any_dim(1, false);   // [tiles]
    let code = (&v - mn.view([tiles, 1, 8, 1])).clamp(0, 3);
    let wts = Tensor::from_slice(&[1i16, 4, 16, 64]).to_device(dev).view([1, 1, 1, 4]);
    let cb = (&code * wts).sum_dim_intlist(&[3i64][..], false, Kind::Int16).to_kind(Kind::Uint8).contiguous();   // [tiles, steps, 8]
    let ri = raw.to_kind(Kind::Int).cumsum(0, Kind::Int) - 1;
    let ri = ri.where_self(&raw, &Tensor::full([tiles], -1, (Kind::Int, dev))).contiguous();
    let nraw = i64::try_from(raw.sum(Kind::Int64)).unwrap();
    let raw_idx = raw.nonzero().view([-1]);
    let rawt = s.view([tiles, steps * 32]).index_select(0, &raw_idx);
    let desc = Tensor::cat(&[mn.to_kind(Kind::Uint8), ri.view_dtype(Kind::Uint8).view([tiles, 4]), Tensor::zeros([tiles, 4], (Kind::Uint8, dev))], 1);
    let blob = Tensor::cat(&[desc.view([-1]), cb.view([-1]), rawt.contiguous().view([-1])], 0);
    // decode check: coded tiles give base + code, raw tiles their copy
    let dec = (mn.view([tiles, 1, 8, 1]) + &code).to_kind(Kind::Uint8);
    let coded_ok = dec.eq_tensor(&s.view([tiles, steps, 8, 4])).logical_or(&raw.view([tiles, 1, 1, 1])).all();
    assert!(bool::try_from(coded_ok).unwrap(), "moe_scales_s2: coded tiles do not decode to the source");
    assert!(rawt.equal(&s.view([tiles, steps * 32]).index_select(0, &raw_idx)), "moe_scales_s2: raw tiles");
    (blob, nraw, tiles)
}
/// act_quant into E4M3 bytes + UE8M0 bytes per 32: x BF16 [R, K] -> (q Uint8 [R, K], s Uint8 [R, K / 32]).
pub fn act_quant_fp8(x: &Tensor) -> (Tensor, Tensor) {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let (r, k) = (x.size()[0], x.size()[1]);
    let q = Tensor::empty([r, k], (Kind::Uint8, x.device()));
    let s = Tensor::empty([r, k / 32], (Kind::Uint8, x.device()));
    assert_eq!(unsafe { ds41_act_quant_fp8(x.data_ptr(), q.data_ptr(), s.data_ptr(), x.numel() as i64, rs_current_stream()) }, 0, "ds41_act_quant_fp8");
    (q, s)
}
/// act_quant of rows stored as E4M3 + E8M0 per 32 (wq Uint8 [R, K], ws Uint8 [R, K / 32]): the bytes act_quant_fp8 gives
/// their BF16 dequantization (E4M3 x 2^(s - 127), ops::e8m0), without materializing it.
pub fn requant_fp8(wq: &Tensor, ws: &Tensor) -> (Tensor, Tensor) {
    let (wq, ws) = (wq.contiguous(), ws.contiguous());
    assert_eq!(wq.numel(), ws.numel() * 32);
    let q = Tensor::empty_like(&wq);
    let s = Tensor::empty_like(&ws);
    assert_eq!(unsafe { ds41_requant_fp8(wq.data_ptr(), ws.data_ptr(), q.data_ptr(), s.data_ptr(), wq.numel() as i64, rs_current_stream()) }, 0, "ds41_requant_fp8");
    (q, s)
}
/// FP8 GEMV for 1..16 rows on the block-scaled MMA: x BF16 [m, k] (act-quantized inside the kernel) . W^T -> FP32 [m, n].
pub fn fp8_gemv_mx(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor { gemv_mx(x, w, ws, false) }
/// Kernel attributes the MX GEMV needs, set before any graph capture (Model::load).
pub fn gemv_mx_init() { assert_eq!(unsafe { ds41_fp8_gemv_mx_init() }, 0, "ds41_fp8_gemv_mx_init"); }
/// `fp8_gemv_mx` with the sums rounded to BF16 in the kernel (the same bits as converting the FP32 result).
pub fn fp8_gemv_mx_bf16(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor { gemv_mx(x, w, ws, true) }
/// An mHC mix job for the next MX GEMVs (shim/ds41_hc_job.cuh; the C struct HcJob).
#[repr(C)]
#[derive(Clone, Copy)]
struct HcJobC { kind: i32, ctas: i32, h: *const std::ffi::c_void, fn_: *const f32, part: *mut f32, t: i32, d: i32, scale: *const f32, base: *const f32,
                pre: *mut f32, post: *mut f32, comb: *mut f32, norm_eps: f32, eps: f32, iters: i32 }
extern "C" {
    fn ds41_fp8_gemv_mx_job(x: *const std::ffi::c_void, aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void,
                            y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, ob16: i32, job: *const HcJobC, st: *mut std::ffi::c_void) -> i32;
    fn ds41_mxfp4_gemv_mx_job(x: *const std::ffi::c_void, aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void,
                              y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, ob16: i32, job: *const HcJobC, st: *mut std::ffi::c_void) -> i32;
}
/// DS41_DRAFT_HEAD_FP4 (L2, default on; 0 off): quantize DSpark's draft head to MXFP4 (117 MB vs 221 MB FP8).
pub fn draft_head_fp4_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_DRAFT_HEAD_FP4").map_or(true, |v| v != "0"))
}
/// DS41_MARKOV_FP4=1 (L2, default off until validated): quantize DSpark's markov_head [v, 256] to MXFP4 (5.9 MB vs 16.6 MB C12).
pub fn markov_fp4_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_MARKOV_FP4").is_ok_and(|v| v == "1"))
}
/// DS41_MTP_MAIN_PROJ_FP4=1 (L2, default off until validated): quantize this rank's split of mtp.0.main_proj to MXFP4.
pub fn mtp_main_proj_fp4_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_MTP_MAIN_PROJ_FP4").is_ok_and(|v| v == "1"))
}
/// DS41_MTP_DENSE_FP4 (L2, default 0): 0/off, "ffn" (shared+wo_b), "safe" (+wq_b, skips qakv_mine), or 1/"all" (+qakv_mine).
pub fn mtp_dense_fp4_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_MTP_DENSE_FP4").as_deref() {
        Ok("ffn") => 1,
        Ok("safe") => 2,
        Ok("1") | Ok("all") => 3,
        _ => 0,
    })
}
pub fn quant_mxfp4_dense_bf16(w: &Tensor) -> (Tensor, Tensor) {
    let w = w.to_kind(Kind::BFloat16).contiguous();
    let (n, k) = (w.size()[0], w.size()[1]);
    assert!(n % 8 == 0 && k % 128 == 0, "quant_mxfp4_dense_bf16 [{n} x {k}]");
    let wp = Tensor::empty([n * (k / 2)], (Kind::Uint8, w.device()));
    let sp = Tensor::empty([n * (k / 32)], (Kind::Uint8, w.device()));
    assert_eq!(unsafe { ds41_quant_mxfp4_dense_bf16(w.data_ptr(), wp.data_ptr(), sp.data_ptr(), n as i32, k as i32, rs_current_stream()) }, 0, "ds41_quant_mxfp4_dense_bf16");
    (wp, sp)
}
pub fn quant_mxfp4_dense_fp8(w: &Tensor, s: &Tensor) -> (Tensor, Tensor) {
    let (w, s) = (w.contiguous(), s.contiguous());
    let (n, k) = (w.size()[0], w.size()[1]);
    assert!(n % 8 == 0 && k % 128 == 0, "quant_mxfp4_dense_fp8 [{n} x {k}]");
    let wp = Tensor::empty([n * (k / 2)], (Kind::Uint8, w.device()));
    let sp = Tensor::empty([n * (k / 32)], (Kind::Uint8, w.device()));
    assert_eq!(unsafe { ds41_quant_mxfp4_dense_fp8(w.data_ptr(), s.data_ptr(), wp.data_ptr(), sp.data_ptr(), n as i32, k as i32, rs_current_stream()) }, 0, "ds41_quant_mxfp4_dense_fp8");
    (wp, sp)
}
pub fn mxfp4_gemv_mx(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, k: i64) -> Tensor { gemv_mx4(x, w, ws, n, k, false) }
pub fn mxfp4_gemv_mx_bf16(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, k: i64) -> Tensor { gemv_mx4(x, w, ws, n, k, true) }
/// MXFP4 GEMV taking pre-quantized MXFP8 activations `(xq, xs)` directly (e.g. `wo_b.mm_bf16_q` under `DS41_WOA_DIRECT_Q8=1`).
pub fn mxfp4_gemv_mx_q(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor, n: i64, k: i64, ob16: bool) -> Tensor {
    let xq = xq.contiguous();
    let xs = xs.contiguous();
    let m = xq.size()[0];
    assert_eq!(xq.size()[1], k, "mxfp4_gemv_mx_q k mismatch");
    let y = Tensor::empty([m, n], (if ob16 { Kind::BFloat16 } else { Kind::Float }, xq.device()));
    let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
    match &job {
        Some((j, _)) => assert_eq!(unsafe { ds41_mxfp4_gemv_mx_job(std::ptr::null(), xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) }, 0, "ds41_mxfp4_gemv_mx_q_job"),
        None => assert_eq!(unsafe { ds41_mxfp4_gemv_mx_q(std::ptr::null(), xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) }, 0, "ds41_mxfp4_gemv_mx_q"),
    }
    if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
    y
}
fn gemv_mx4(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, k: i64, ob16: bool) -> Tensor {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let m = x.size()[0];
    assert_eq!(x.size()[1], k, "mxfp4_gemv_mx k mismatch");
    let y = Tensor::empty([m, n], (if ob16 { Kind::BFloat16 } else { Kind::Float }, x.device()));
    if m > 32 {
        let (q, s) = act_quant_fp8(&x);
        let mut r = 0;
        while r < m {
            let c = 32.min(m - r);
            let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
            let (xr, qr, sr, yr) = (x.narrow(0, r, c), q.narrow(0, r, c), s.narrow(0, r, c), y.narrow(0, r, c));
            let rc = match job.as_ref().map(|(j, _)| j) {
                Some(j) => unsafe { ds41_mxfp4_gemv_mx_job(xr.data_ptr(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) },
                None => unsafe { ds41_mxfp4_gemv_mx_q(xr.data_ptr(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) },
            };
            assert_eq!(rc, 0, "ds41_mxfp4_gemv_mx (chunk)");
            if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
            r += c;
        }
        return y;
    }
    let fits = (m * k + m * k / 32) as usize <= unsafe { ds41_fp8_gemv_mx_smem_max() } && m < gemv_preq_rows() && !(m == 1 && k >= 4096 && gemv_preq_k1());
    let q = (!fits).then(|| act_quant_fp8(&x));
    let (aq, asc) = q.as_ref().map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| (a.data_ptr(), b.data_ptr()));
    let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
    match &job {
        Some((j, _)) => assert_eq!(unsafe { ds41_mxfp4_gemv_mx_job(x.data_ptr(), aq, asc, w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) }, 0, "ds41_mxfp4_gemv_mx_job"),
        None => assert_eq!(unsafe { ds41_mxfp4_gemv_mx_q(x.data_ptr(), aq, asc, w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) }, 0, "ds41_mxfp4_gemv_mx"),
    }
    if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
    y
}
thread_local! {
    /// Jobs the next MX GEMVs take, in order (with the tensors they use, kept until the job is launched).
    static GEMV_JOBS: std::cell::RefCell<std::collections::VecDeque<(HcJobC, Vec<Tensor>)>> = std::cell::RefCell::new(Default::default());
    /// Inside moe_mx_par's parallel branch: the tensors of the jobs launched there, kept until the branch is joined.
    /// They come from the main stream's allocations; dropped at launch, the main stream's next allocations (the routed
    /// experts, running beside the branch) could take their blocks while the branch's GEMVs still use them.
    static SIDE_HOLD: std::cell::RefCell<Option<Vec<Tensor>>> = const { std::cell::RefCell::new(None) };
}
/// DS41_GEMV32=1 (default off): inside a decode / verify forward (Model::rows_graph, `WideScope`), 17..32 rows keep the
/// <= 16-row kernels instead of the prefill-sized paths: the MX GEMV (two m16 tiles, one weight pass), the C12 GEMV
/// (head / router chunks of 32 rows), the mHC mix jobs (with DS41_HC32) and the shared expert's parallel branch. Every
/// row's result is the one it gets in a <= 16-row call (ds41-kernel-test DS41_KT_ONLY=w32).
pub fn gemv32_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| batch_inv_on() || std::env::var("DS41_GEMV32").is_ok_and(|v| v == "1")) }
/// DS41_BATCH_INVARIANT=1 (default off): every row of a decode / verify call (Model::rows_graph, any split of up to 32
/// rows over the sequences) gets the bits it gets when its sequence runs alone with its own rows (the c=1 path): the
/// row-count-dependent paths keep their <= 8 / <= 16-row kernels -- DS41_GEMV32 + DS41_HC32, and the three below.
pub fn batch_inv_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_BATCH_INVARIANT").is_ok_and(|v| v == "1")) }
/// DS41_INV_MOE16=1 (diagnostic; implied by DS41_BATCH_INVARIANT): routed experts of 9..32 rows in 16-row items with the
/// K-split gate/up kernel, as for <= 8 rows (shim/ds41_mx.cu gr_of), inside a WideScope.
pub fn inv_moe_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| batch_inv_on() || std::env::var("DS41_INV_MOE16").is_ok_and(|v| v == "1")) }
/// DS41_INV_PROJ8=1 (diagnostic; implied by DS41_BATCH_INVARIANT): the compressor / indexer-weight projections of more
/// than 8 rows as <= 8-row BF16 GEMV chunks (else cuBLAS), inside a WideScope.
pub fn inv_proj_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| batch_inv_on() || std::env::var("DS41_INV_PROJ8").is_ok_and(|v| v == "1")) }
/// DS41_INV_WOA=1 (diagnostic; implied by DS41_BATCH_INVARIANT): wo_a of 17..32 rows as grouped-GEMV chunks of
/// grouped_max_rows() rows (else fp8_mm_grouped), inside a WideScope.
pub fn inv_woa_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| batch_inv_on() || std::env::var("DS41_INV_WOA").is_ok_and(|v| v == "1")) }
/// DS41_INV_CNT (default on; 0: the previous behaviour, for A/B): the CED closing replay continues each replayed
/// position's own clamp count-gate count (Model::ced_finish), not the counter rows the last GPU pass left (another
/// sequence's chunk or decode step, a previous request). Independent of DS41_BATCH_INVARIANT.
pub fn inv_cnt_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_INV_CNT").map_or(true, |v| v != "0"))
}
/// Inside a decode / verify forward (WideScope).
pub fn wide() -> bool { WIDE.with(|w| w.get()) }
/// DS41_HC32=1 (default off): mHC mixes of 17..32 rows on the 160-slice path (shim/ds41_hc.cu hc_narrow), as jobs of
/// the next MX GEMVs when those take 17..32 rows too (DS41_GEMV32), else as their own kernels.
pub fn hc32_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| batch_inv_on() || std::env::var("DS41_HC32").is_ok_and(|v| v == "1")) }
thread_local! { static WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
/// Marks a decode / verify forward for DS41_GEMV32 while alive.
pub struct WideScope(bool);
extern "C" { fn ds41_hc_narrow_max(v: i32); fn ds41_moe_gr16_max(v: i32); }
impl WideScope {
    pub fn new() -> WideScope {
        if hc32_on() { unsafe { ds41_hc_narrow_max(inv_rows() as i32) }; }
        if inv_moe_on() { unsafe { ds41_moe_gr16_max(inv_rows() as i32) }; }
        WideScope(WIDE.with(|w| w.replace(true)))
    }
}
impl Drop for WideScope {
    fn drop(&mut self) {
        WIDE.with(|w| w.set(self.0));
        if hc32_on() && !self.0 { unsafe { ds41_hc_narrow_max(16) }; }
        if inv_moe_on() && !self.0 { unsafe { ds41_moe_gr16_max(8) }; }
    }
}
/// Rows the few-row GEMVs take in one call here: 32 inside a WideScope with DS41_GEMV32, else 16.
/// (Not with DS41_GEMV_PREQ_ROWS above 17, a diagnostic setting: 17..32 rows need the pre-quantized input, the kernel
/// entry refuses them otherwise.)
pub fn few_rows() -> i64 { if gemv32_on() && gemv_preq_rows() <= 17 && WIDE.with(|w| w.get()) { 32 } else { 16 } }
/// DS41_INV_ROWS (with DS41_BATCH_INVARIANT=1; 32 default, or 64): rows of one decode / verify call the batch-invariant
/// paths cover -- the one limit for serve.rs's verify row cap and the scoped kernel limits (WideScope: the mHC 160-slice
/// path, the routed experts' 16-row items; wide_rows: the MX GEMV, the shared expert's parallel branch; wo_a's chunks).
/// 33..64 rows take the <= 32-row invariant paths in pieces (MX GEMV calls of <= 32 rows, the mHC mix as its own
/// kernels: one CTA per (token, slice) and per token, so the same per row at any count up to the limit), so every row
/// still gets its c=1 bits (ds41-kernel-test DS41_KT_ONLY=w64). Without the switch: 32 (the diagnostic DS41_GEMV32 /
/// DS41_HC32 / DS41_INV_* keep their 32-row behaviour).
pub fn inv_rows() -> i64 {
    static E: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *E.get_or_init(|| match std::env::var("DS41_INV_ROWS").ok().as_deref() {
        None | Some("") | Some("32") => 32,
        Some("64") if batch_inv_on() => 64,
        Some("64") => 32,
        Some(v) => { eprintln!("[ds41] DS41_INV_ROWS={v} not supported (32 or 64): 32"); 32 }
    })
}
/// Rows the few-row decode paths take inside a WideScope: inv_rows() when the 32-row paths are open (few_rows() 32),
/// above 32 in calls of <= 32 rows; else few_rows().
pub fn wide_rows() -> i64 { let f = few_rows(); if f == 32 { inv_rows() } else { f } }
/// `hc_mix` of a few rows (1..16, the 160-slice path) as side jobs of the next two MX GEMVs on this stream: the partial
/// sums in the first one's grid, the finalize in the second's (shim/ds41_hc_job.cuh; the same operations as hc_mix's
/// kernels, so the same bits). The caller makes sure those two GEMVs come next and that nothing reads the results
/// before the second. None (nothing queued) when the shape does not take that path.
pub fn hc_mix_jobs(h: &Tensor, f: &Tensor, scale: &Tensor, base: &Tensor, norm_eps: f64, eps: f64, iters: i64) -> Option<(Tensor, Tensor, Tensor)> {
    let (t, d) = (h.size()[0], h.size()[2]);
    // 33..64 rows (DS41_INV_ROWS=64) take no jobs: None, the caller runs hc_mix (the 160-slice kernels up to 64 tokens
    // inside a WideScope). Split job pairs for the two calls of each chunked GEMV were bitwise the same but not faster
    // (per 33..64-row verify call 207.7 - 209.4 ms vs 205.6 standalone, 2026-11-11, logs/perf-20261110/inv64).
    let lim = if hc32_on() { few_rows() } else { 16 };
    if t < 1 || t > lim || unsafe { ds41_hc_slices(t as i32, d as i32) } != 160 { return None; }
    let h = h.to_kind(Kind::BFloat16).contiguous();
    let o = (Kind::Float, h.device());
    let (pre, post, comb) = (Tensor::empty([t, 4], o), Tensor::empty([t, 4], o), Tensor::empty([t, 4, 4], o));
    let part = Tensor::empty([160 * t * 25], o);
    let j = HcJobC { kind: 1, ctas: 0, h: h.data_ptr(), fn_: f.data_ptr() as *const f32, part: part.data_ptr() as *mut f32, t: t as i32, d: d as i32,
                     scale: scale.data_ptr() as *const f32, base: base.data_ptr() as *const f32, pre: pre.data_ptr() as *mut f32,
                     post: post.data_ptr() as *mut f32, comb: comb.data_ptr() as *mut f32, norm_eps: norm_eps as f32, eps: eps as f32, iters: iters as i32 };
    GEMV_JOBS.with(|q| {
        let mut q = q.borrow_mut();
        q.push_back((j, vec![h.shallow_clone(), part.shallow_clone(), f.shallow_clone()]));
        q.push_back((HcJobC { kind: 2, ..j }, vec![h, part, scale.shallow_clone(), base.shallow_clone(), pre.shallow_clone(), post.shallow_clone(), comb.shallow_clone()]));
    });
    Some((pre, post, comb))
}
/// No mix job left queued (the GEMVs meant to take them ran).
pub fn hc_jobs_done() -> bool { GEMV_JOBS.with(|q| q.borrow().is_empty()) }
static GEMV_PREQ: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
pub fn gemv_preq_rows() -> i64 {
    let v = GEMV_PREQ.load(std::sync::atomic::Ordering::Relaxed);
    if v >= 0 { return v; }
    let e = std::env::var("DS41_GEMV_PREQ_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    GEMV_PREQ.store(e, std::sync::atomic::Ordering::Relaxed);
    e
}
/// DS41_GEMV_PREQ_K1 (default on; 0 off): single rows with k >= 4096 also take the one-kernel quantization (qakv share,
/// shared w13: -2 us each; the k = 1280 GEMVs are faster quantizing in the CTA).
fn gemv_preq_k1() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_GEMV_PREQ_K1").map_or(true, |v| v != "0")) }
pub fn set_gemv_preq_rows(v: i64) { GEMV_PREQ.store(v, std::sync::atomic::Ordering::Relaxed); }
fn gemv_mx(x: &Tensor, w: &Tensor, ws: &Tensor, ob16: bool) -> Tensor {
    let x = x.to_kind(Kind::BFloat16).contiguous();
    let (m, k) = (x.size()[0], x.size()[1]);
    let n = w.size()[0];
    let y = Tensor::empty([m, n], (if ob16 { Kind::BFloat16 } else { Kind::Float }, x.device()));
    if m > 32 {
        // DS41_INV_ROWS=64 (wide_rows): 33..64 rows as calls of 32 + the rest (the kernel takes <= 32; every row's bits
        // are its <= 16-row call's in either) into row ranges of y, the input quantized once for all rows (act_quant
        // is per row: the bytes each call would make). A queued mix job goes to the calls in order, as to separate
        // GEMVs (hc_mix_jobs queues none above 32 rows; a <= 32-row pair goes to the first two calls).
        let (q, s) = act_quant_fp8(&x);
        let mut r = 0;
        while r < m {
            let c = 32.min(m - r);
            let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
            let (xr, qr, sr, yr) = (x.narrow(0, r, c), q.narrow(0, r, c), s.narrow(0, r, c), y.narrow(0, r, c));
            let jp = job.as_ref().map(|(j, _)| j);
            let rc = match jp {
                Some(j) => unsafe { ds41_fp8_gemv_mx_job(xr.data_ptr(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) },
                None => unsafe { ds41_fp8_gemv_mx_q(xr.data_ptr(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) },
            };
            assert_eq!(rc, 0, "ds41_fp8_gemv_mx (chunk)");
            if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
            r += c;
        }
        return y;
    }
    // the input is act-quantized by every CTA in shared memory when it fits, else by a kernel first; from
    // DS41_GEMV_PREQ_ROWS rows (default 2; 99 off) always by one act_quant_fp8 kernel: the same bytes, so the same result,
    // and each CTA no longer quantizes all m x k inputs itself (wo_b at 8 rows 102 -> 69 us)
    let fits = (m * k + m * k / 32) as usize <= unsafe { ds41_fp8_gemv_mx_smem_max() } && m < gemv_preq_rows() && !(m == 1 && k >= 4096 && gemv_preq_k1());
    let q = (!fits).then(|| act_quant_fp8(&x));
    let (aq, asc) = q.as_ref().map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| (a.data_ptr(), b.data_ptr()));
    let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
    match &job {
        Some((j, _)) => assert_eq!(unsafe { ds41_fp8_gemv_mx_job(x.data_ptr(), aq, asc, w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) }, 0, "ds41_fp8_gemv_mx_job"),
        None => assert_eq!(unsafe { ds41_fp8_gemv_mx_q(x.data_ptr(), aq, asc, w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) }, 0, "ds41_fp8_gemv_mx"),
    }
    if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
    y
}
/// `gemv_mx` on pre-quantized MXFP8 input `(xq [m, k] Uint8, xs [m, k/32] Uint8)` (skips act_quant_fp8 in decode!).
pub fn fp8_gemv_mx_q(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor, ob16: bool) -> Tensor {
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let n = w.size()[0];
    let y = Tensor::empty([m, n], (if ob16 { Kind::BFloat16 } else { Kind::Float }, xq.device()));
    let mut r = 0;
    while r < m {
        let c = 32.min(m - r);
        let job = GEMV_JOBS.with(|q| q.borrow_mut().pop_front());
        let (qr, sr, yr) = (xq.narrow(0, r, c), xs.narrow(0, r, c), y.narrow(0, r, c));
        let rc = match &job {
            Some((j, _)) => unsafe { ds41_fp8_gemv_mx_job(std::ptr::null(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, j, rs_current_stream()) },
            None => unsafe { ds41_fp8_gemv_mx_q(std::ptr::null(), qr.data_ptr(), sr.data_ptr(), w.data_ptr(), ws.data_ptr(), yr.data_ptr(), c as i32, n as i32, k as i32, ob16 as i32, rs_current_stream()) },
        };
        assert_eq!(rc, 0, "ds41_fp8_gemv_mx_q");
        if let Some((_, ts)) = job { SIDE_HOLD.with(|h| if let Some(v) = h.borrow_mut().as_mut() { v.extend(ts) }); }
        r += c;
    }
    y
}

/// FP8 linear on the block-scaled tensor-core MMA (prefill): x BF16 [M, K] (act-quantized inside) . W^T, W E4M3 [N, K]
/// with E8M0 per 32x32 -> FP32 [M, N].
pub fn fp8_gemm_mx(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (xq, xs) = act_quant_fp8(x);
    fp8_gemm_mx_q(&xq, &xs, w, ws)
}
/// `fp8_gemm_mx` of an already quantized input (xq E4M3 bytes [M, K], xs UE8M0 bytes [M, K / 32], as act_quant_fp8).
pub fn fp8_gemm_mx_q(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let n = w.size()[0];
    let y = Tensor::empty([m, n], (Kind::Float, xq.device()));
    assert_eq!(unsafe { ds41_fp8_gemm_mx(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx");
    y
}

/// `fp8_gemm_mx` into `out` (FP32 [M, N], contiguous: e.g. a row range of a larger output).
pub fn fp8_gemm_mx_into(x: &Tensor, w: &Tensor, ws: &Tensor, out: &Tensor) {
    let (xq, xs) = act_quant_fp8(x);
    fp8_gemm_mx_q_into(&xq, &xs, w, ws, out);
}
pub fn fp8_gemm_mx_q_into(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor, out: &Tensor) {
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let n = w.size()[0];
    assert!(out.is_contiguous() && out.kind() == Kind::Float && out.size() == [m, n], "fp8_gemm_mx_q_into");
    assert_eq!(unsafe { ds41_fp8_gemm_mx(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), out.data_ptr() as *mut f32, m as i32, n as i32, k as i32, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx");
}
pub fn fp8_gemm_mx_q_bf16_into(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor, out: &Tensor) {
    extern "C" { fn ds41_fp8_gemm_mx_ex(aq: *const std::ffi::c_void, as_: *const std::ffi::c_void, w: *const std::ffi::c_void, ws: *const std::ffi::c_void, y: *mut std::ffi::c_void, m: i32, n: i32, k: i32, bf16out: i32, st: *mut std::ffi::c_void) -> i32; }
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let n = w.size()[0];
    assert!(out.is_contiguous() && out.kind() == Kind::BFloat16 && out.size() == [m, n], "fp8_gemm_mx_q_bf16_into");
    assert_eq!(unsafe { ds41_fp8_gemm_mx_ex(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), out.data_ptr(), m as i32, n as i32, k as i32, 1, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx_ex_b16");
}
pub fn pf_attn_stg_enabled() -> bool {
    extern "C" { fn ds41_pf_attn_stg_enabled() -> i32; }
    unsafe { ds41_pf_attn_stg_enabled() != 0 }
}
pub fn pf_attn_hwdq_enabled() -> bool {
    extern "C" { fn ds41_pf_attn_hwdq_enabled() -> i32; }
    unsafe { ds41_pf_attn_hwdq_enabled() != 0 }
}
/// `fp8_gemm_mx` with the output rounded to BF16 inside (the same bits as converting the FP32 result).
pub fn fp8_gemm_mx_bf16(x: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (xq, xs) = act_quant_fp8(x);
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let n = w.size()[0];
    let y = Tensor::empty([m, n], (Kind::BFloat16, xq.device()));
    assert_eq!(unsafe { ds41_fp8_gemm_mx_ex(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, 1, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx");
    y
}

/// `fp8_gemm_mx_q` rounded to BF16 in the epilogue (bitwise its FP32 output rounded).
pub fn fp8_gemm_mx_q_bf16(xq: &Tensor, xs: &Tensor, w: &Tensor, ws: &Tensor) -> Tensor {
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let (m, k) = (xq.size()[0], xq.size()[1]);
    let y = Tensor::empty([m, w.size()[0]], (Kind::BFloat16, xq.device()));
    assert_eq!(unsafe { ds41_fp8_gemm_mx_ex(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, w.size()[0] as i32, k as i32, 1, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx");
    y
}
/// `groups` block-scaled MMA GEMMs rounded to BF16 (wo_a): x BF16 [m, groups k] quantized once, W [groups n, k] ->
/// [m, groups n], group g's columns = fp8_gemm_mx_bf16(x[:, g k .. +k], W[g n .. +n]) bit for bit (no input copies or cat)
pub fn fp8_gemm_mx_grouped_bf16(x: &Tensor, w: &Tensor, ws: &Tensor, n: i64, groups: i64) -> Tensor {
    let (xq, xs) = act_quant_fp8(&x.to_kind(Kind::BFloat16).contiguous());
    let (m, k) = (xq.size()[0], xq.size()[1] / groups);
    assert!(w.size() == [groups * n, k] && n % 32 == 0, "fp8_gemm_mx_grouped_bf16");
    let y = Tensor::empty([m, groups * n], (Kind::BFloat16, xq.device()));
    assert_eq!(unsafe { ds41_fp8_gemm_mx_grouped(xq.data_ptr(), xs.data_ptr(), w.data_ptr(), ws.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, groups as i32, 1, rs_current_stream()) }, 0, "ds41_fp8_gemm_mx_grouped");
    y
}

/// DS41_MOE_STATS=1 (diagnostics, default off): eager routed-expert calls count their rows and distinct experts (a
/// device sync each); `take_moe_stats` reports and resets them (serve's DS41_PROFILE line).
static MOE_STATS: std::sync::Mutex<(u64, u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0, 0));   // calls, rows, distinct experts, their weight bytes
fn moe_stat(idx: &Tensor, w: &[&Tensor; 6]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_MOE_STATS").is_ok_and(|v| v == "1")) || crate::tp::graph::capturing() { return; }
    let e = w[0].size()[0].max(1);
    let per: i64 = w.iter().map(|t| (t.numel() * t.kind().elt_size_in_bytes()) as i64).sum::<i64>() / e;
    let d = idx.flatten(0, -1).unique_dim(0, true, false, false).0.size()[0];
    let mut s = MOE_STATS.lock().unwrap();
    s.0 += 1; s.1 += idx.size()[0] as u64; s.2 += d as u64; s.3 += (d * per) as u64;
}
pub fn take_moe_stats() -> Option<String> {
    let mut s = MOE_STATS.lock().unwrap();
    if s.0 == 0 { return None; }
    let r = format!("routed-expert calls {}, rows {}, distinct experts {} (mean {:.1} per call), their weights {:.2} GB", s.0, s.1, s.2, s.2 as f64 / s.0 as f64, s.3 as f64 / 1e9);
    *s = (0, 0, 0, 0);
    Some(r)
}

/// Routed experts on the block-scaled tensor-core MMA (shim/ds41_mx.cu): x BF16 [R, 5120] (quantized inside, like the
/// official act_quant), weights in the mx layout; otherwise the contract of `moe`.
pub fn moe_mx(x: &Tensor, idx: &Tensor, rw: &Tensor, w: [&Tensor; 6], add: Option<&Tensor>) -> Tensor {
    let (xq, xs) = act_quant_fp8(x);
    moe_mx_q(&xq, &xs, idx, rw, w, add)
}
/// `moe_mx` of the act_quant operands of x (E4M3 bytes [R, 5120], UE8M0 bytes [R, 160]: what moe_mx quantizes x into).
pub fn moe_mx_q(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, w: [&Tensor; 6], add: Option<&Tensor>) -> Tensor {
    let r = xq.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    moe_stat(idx, &w);
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let add = add.map(|a| a.to_kind(Kind::Float).contiguous());
    let y = Tensor::empty([r, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let rc = unsafe {
        ds41_moe_mx(xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                    w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32,
                    add.as_ref().map_or(std::ptr::null(), |a| a.data_ptr() as *const f32), y.data_ptr() as *mut f32, ws.data_ptr(),
                    topk as i32, e as i32, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe_mx");
    y
}
#[derive(Clone, Copy)]
pub enum CachePoolPtrs {
    Raw([*const std::ffi::c_void; 6]),
    S2 {
        w1: *const std::ffi::c_void, d1: *const std::ffi::c_void, c1: *const std::ffi::c_void, r1: *const std::ffi::c_void,
        w3: *const std::ffi::c_void, d3: *const std::ffi::c_void, c3: *const std::ffi::c_void, r3: *const std::ffi::c_void,
        w2: *const std::ffi::c_void, d2: *const std::ffi::c_void, c2: *const std::ffi::c_void, r2: *const std::ffi::c_void,
    },
}

/// `moe_mx_q` reading experts from a global GPU expert cache pool indexed by `slot_of_e [E]` Int32 (Raw or S2 scales).
#[allow(clippy::too_many_arguments)]
pub fn moe_mx_q_slot(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: CachePoolPtrs, slot_of_e: &Tensor, i: i64, e: i64, add: Option<&Tensor>) -> Tensor {
    let r = xq.size()[0];
    let topk = idx.size()[1];
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let add = add.map(|a| a.to_kind(Kind::Float).contiguous());
    let y = Tensor::empty([r, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let add_p = add.as_ref().map_or(std::ptr::null(), |a| a.data_ptr() as *const f32);
    let rc = unsafe {
        match pool {
            CachePoolPtrs::Raw(p) => ds41_moe_mx_slot(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                p[0], p[1], p[2], p[3], p[4], p[5], slot_of_e.data_ptr() as *const i32, i as i32,
                add_p, y.data_ptr() as *mut f32, ws.data_ptr(), topk as i32, e as i32, 0, rs_current_stream(),
            ),
            CachePoolPtrs::S2 { w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2 } => ds41_moe_mx_slot_s2(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2, slot_of_e.data_ptr() as *const i32, i as i32,
                add_p, y.data_ptr() as *mut f32, ws.data_ptr(), topk as i32, e as i32, 0, rs_current_stream(),
            ),
        }
    };
    assert_eq!(rc, 0, "ds41_moe_mx_slot");
    y
}
/// `moe_mx_q_rows` reading experts from a global GPU expert cache pool indexed by `slot_of_e [E]` Int32 (Raw or S2 scales).
#[allow(clippy::too_many_arguments)]
pub fn moe_mx_q_rows_slot(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: CachePoolPtrs, slot_of_e: &Tensor, i: i64, e: i64, want_y: bool) -> Option<MoeRows> {
    let r = xq.size()[0];
    let topk = idx.size()[1];
    if unsafe { ds41_moe_mx_col_passes(r as i32, topk as i32, e as i32) } != 1 { return None; }
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([if want_y { r } else { 0 }, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    slot_rows_pass(&xq, &xs, &idx, &rw, pool, slot_of_e, i, e, &ws, false);
    Some(MoeRows { ws, y, r, i, topk, e })
}

#[allow(clippy::too_many_arguments)]
fn slot_rows_pass(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: CachePoolPtrs, slot_of_e: &Tensor, i: i64, e: i64, ws: &Tensor, append: bool) {
    let (r, topk) = (xq.size()[0], idx.size()[1]);
    let mode = if append { 2 } else { 1 };
    let rc = unsafe {
        match pool {
            CachePoolPtrs::Raw(p) => ds41_moe_mx_slot(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                p[0], p[1], p[2], p[3], p[4], p[5], slot_of_e.data_ptr() as *const i32, i as i32,
                std::ptr::null(), std::ptr::null_mut(), ws.data_ptr(), topk as i32, e as i32, mode, rs_current_stream(),
            ),
            CachePoolPtrs::S2 { w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2 } => ds41_moe_mx_slot_s2(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2, slot_of_e.data_ptr() as *const i32, i as i32,
                std::ptr::null(), std::ptr::null_mut(), ws.data_ptr(), topk as i32, e as i32, mode, rs_current_stream(),
            ),
        }
    };
    assert_eq!(rc, 0, "ds41_moe_mx_slot (rows)");
}

/// `moe_mx_slot` variant for captured CUDA graph `s3b`: takes pre-quantized `(xq, xs)`, pre-routed `(idx, rw)`,
/// pre-computed shared expert `ys`, and fixed-address `slot_of_e`, returning `y [R, 5120]` FP32.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn moe_mx_slot_graph(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, ys: &Tensor, pool: CachePoolPtrs, slot_of_e: &Tensor, i: i64, e: i64) -> Tensor {
    moe_mx_q_slot(xq, xs, idx, rw, pool, slot_of_e, i, e, Some(ys))
}

/// `moe_mx_q_slot` emitting BF16 directly via `combine_kernel_b16` so TP2 cold-expert cache decode/verify
/// uses BF16-on-wire `ar_b16_wire` (2x less RDMA traffic, matching TP3 `moe_mx_par_q_b16`).
/// Returns `None` if `col_passes > 1` (large prefill chunks fall back to FP32 `moe_mx_q_slot`).
#[allow(clippy::too_many_arguments)]
pub fn moe_mx_q_slot_b16(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: CachePoolPtrs, slot_of_e: &Tensor, i: i64, e: i64, add: Option<&Tensor>) -> Option<Tensor> {
    let r = xq.size()[0];
    let topk = idx.size()[1];
    if unsafe { ds41_moe_mx_col_passes(r as i32, topk as i32, e as i32) } != 1 { return None; }
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let add = add.map(|a| a.to_kind(Kind::Float).contiguous());
    let y = Tensor::empty([r, 5120], (Kind::BFloat16, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let add_p = add.as_ref().map_or(std::ptr::null(), |a| a.data_ptr() as *const f32);
    let rc = unsafe {
        match pool {
            CachePoolPtrs::Raw(p) => ds41_moe_mx_slot(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                p[0], p[1], p[2], p[3], p[4], p[5], slot_of_e.data_ptr() as *const i32, i as i32,
                std::ptr::null(), std::ptr::null_mut(), ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream(),
            ),
            CachePoolPtrs::S2 { w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2 } => ds41_moe_mx_slot_s2(
                xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32,
                w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2, slot_of_e.data_ptr() as *const i32, i as i32,
                std::ptr::null(), std::ptr::null_mut(), ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream(),
            ),
        }
    };
    assert_eq!(rc, 0, "ds41_moe_mx_slot_b16");
    assert_eq!(unsafe { ds41_moe_mx_combine_b16(ws.data_ptr(), r as i32, i as i32, topk as i32, e as i32, add_p, y.data_ptr(), rs_current_stream()) }, 0, "ds41_moe_mx_combine_b16 (slot)");
    Some(y)
}

/// `moe_mx_q` with the combine left for later, by row ranges (MoeRows::combine): None when the call's down / combine
/// run in column passes (then the caller takes moe_mx_q). The rows combined in parts are bitwise the whole call's.
pub struct MoeRows { ws: Tensor, pub y: Tensor, r: i64, i: i64, topk: i64, e: i64 }   // (y: [0] unless want_y)
pub fn moe_mx_q_rows(xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, w: [&Tensor; 6], want_y: bool) -> Option<MoeRows> {
    let r = xq.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    if unsafe { ds41_moe_mx_col_passes(r as i32, topk as i32, e as i32) } != 1 { return None; }
    moe_stat(idx, &w);
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([if want_y { r } else { 0 }, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    // (skip_combine: y is not written)
    let rc = unsafe {
        ds41_moe_mx_ex(xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                       w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32, std::ptr::null(), y.data_ptr() as *mut f32,
                       ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe_mx_ex (rows)");
    Some(MoeRows { ws, y, r, i, topk, e })
}
impl MoeRows {
    // The slot tables must partition the same idx tensor. Reuse the original
    // workspace and complete pairmap on the initial producer stream.
    pub(super) fn append_cold(&mut self, xq: &Tensor, xs: &Tensor, idx: &Tensor, rw: &Tensor, pool: CachePoolPtrs, cold: &Tensor) {
        assert_eq!(idx.size(), [self.r, self.topk]);
        assert_eq!(xq.size()[0], self.r);
        let (q, s) = (xq.contiguous(), xs.contiguous());
        let idx = idx.to_kind(Kind::Int64).contiguous();
        let rw = rw.to_kind(Kind::Float).contiguous();
        slot_rows_pass(&q, &s, &idx, &rw, pool, cold, self.i, self.e, &self.ws, true);
    }

    pub(super) fn combine_all(self, shared: &Tensor, b16: bool) -> Tensor {
        let shared = shared.to_kind(Kind::Float).contiguous();
        assert_eq!(shared.size(), [self.r, 5120]);
        let y = Tensor::empty([self.r, 5120], (if b16 { Kind::BFloat16 } else { Kind::Float }, shared.device()));
        let (r, i, k, e) = (self.r as i32, self.i as i32, self.topk as i32, self.e as i32);
        let rc = unsafe {
            if b16 {
                ds41_moe_mx_combine_b16(self.ws.data_ptr(), r, i, k, e, shared.data_ptr().cast(), y.data_ptr(), rs_current_stream())
            } else {
                ds41_moe_mx_combine(self.ws.data_ptr(), r, i, k, e, shared.data_ptr().cast(), y.data_ptr().cast(), rs_current_stream())
            }
        };
        assert_eq!(rc, 0, "combine split slots");
        y
    }

    /// (out [P, 5120] of the down passes, FP32 or BF16 (the last field: DS41_MOE_PAIR_BF16), pairmap [P], topk) inside the workspace
    pub fn ptrs(&self) -> (*const std::ffi::c_void, *const i32, i64, bool) {
        let (mut o, mut p) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(unsafe { ds41_moe_mx_ws_ptrs(self.ws.data_ptr(), self.r as i32, self.i as i32, self.topk as i32, self.e as i32, &mut o, &mut p) }, 0);
        let b16 = unsafe { ds41_moe_mx_pair_b16(self.r as i32, self.topk as i32, self.e as i32) } != 0;
        (o as *const std::ffi::c_void, p as *const i32, self.topk, b16)
    }
    /// the workspace (kept by whoever reads it later)
    pub fn ws(&self) -> Tensor { self.ws.shallow_clone() }
    /// rows [r0, r0 + nr) of y = the routed sum + add (FP32 [R, 5120], the whole call's add)
    pub fn combine(&self, add: &Tensor, r0: i64, nr: i64) {
        assert!(self.y.size()[0] == self.r, "MoeRows::combine without want_y");
        assert!(add.kind() == Kind::Float && add.is_contiguous() && add.size() == [self.r, 5120], "MoeRows::combine add");
        assert_eq!(unsafe { ds41_moe_mx_combine_rows(self.ws.data_ptr(), self.r as i32, self.i as i32, self.topk as i32, self.e as i32, add.data_ptr() as *const f32,
                                                    self.y.data_ptr() as *mut f32, r0 as i32, nr as i32, rs_current_stream()) }, 0, "ds41_moe_mx_combine_rows");
    }
}
/// `moe_mx` with the shared expert `shared(x)` computed on a parallel stream while the router, grouping and routed
/// experts run (decode / verify: both are small and memory-bound, so each fills the other's kernel ramps and tails),
/// joined before the combine, which adds it exactly as `moe_mx(.., Some(shared))` does. `route(x)` -> (idx, rw).
pub fn moe_mx_par(x: &Tensor, route: impl FnOnce() -> (Tensor, Tensor), w: [&Tensor; 6], shared: impl FnOnce() -> Tensor) -> Tensor {
    assert_eq!(unsafe { rs_stream_fork(1) }, 0, "rs_stream_fork");
    assert_eq!(unsafe { rs_stream_set(0) }, 0, "rs_stream_set");
    SIDE_HOLD.with(|h| *h.borrow_mut() = Some(Vec::new()));
    let ys = shared().to_kind(Kind::Float).contiguous();
    let hold = SIDE_HOLD.with(|h| h.borrow_mut().take());
    assert_eq!(unsafe { rs_stream_set(-1) }, 0, "rs_stream_set");
    let (idx, rw) = route();
    let r = x.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    let (xq, xs) = act_quant_fp8(x);
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([r, 5120], (Kind::Float, x.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, x.device()));
    let rc = unsafe {
        ds41_moe_mx_ex(xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                       w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32, std::ptr::null(), y.data_ptr() as *mut f32,
                       ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe_mx_ex");
    assert_eq!(unsafe { rs_stream_join(1) }, 0, "rs_stream_join");
    drop(hold);
    assert_eq!(unsafe { ds41_moe_mx_combine(ws.data_ptr(), r as i32, i as i32, topk as i32, e as i32, ys.data_ptr() as *const f32, y.data_ptr() as *mut f32, rs_current_stream()) }, 0, "ds41_moe_mx_combine");
    extern "C" { fn rs_tensor_record_stream(t: *const std::ffi::c_void) -> i32; }
    assert_eq!(unsafe { rs_tensor_record_stream(ys.as_ptr().cast()) }, 0, "rs_tensor_record_stream");
    y
}
/// `moe_mx_par` on pre-quantized `(xq, xs)` (emitted by fused `rms_norm_cl2_q8` in decode, eliminating act_quant_fp8!).
pub fn moe_mx_par_q<R, S>(xq: &Tensor, xs: &Tensor, route: R, w: [&Tensor; 6], shared: S) -> Tensor
where R: FnOnce() -> (Tensor, Tensor), S: FnOnce() -> Tensor {
    extern "C" { fn rs_stream_fork(n: i32) -> i32; fn rs_stream_set(i: i32) -> i32; fn rs_stream_join(n: i32) -> i32; }
    assert_eq!(unsafe { rs_stream_fork(1) }, 0, "rs_stream_fork");
    assert_eq!(unsafe { rs_stream_set(0) }, 0, "rs_stream_set");
    SIDE_HOLD.with(|h| *h.borrow_mut() = Some(Vec::new()));
    let ys = shared().to_kind(Kind::Float).contiguous();
    let hold = SIDE_HOLD.with(|h| h.borrow_mut().take());
    assert_eq!(unsafe { rs_stream_set(-1) }, 0, "rs_stream_set");
    let (idx, rw) = route();
    let r = xq.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([r, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let rc = unsafe {
        ds41_moe_mx_ex(xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                       w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32, std::ptr::null(), y.data_ptr() as *mut f32,
                       ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe_mx_ex");
    assert_eq!(unsafe { rs_stream_join(1) }, 0, "rs_stream_join");
    drop(hold);
    assert_eq!(unsafe { ds41_moe_mx_combine(ws.data_ptr(), r as i32, i as i32, topk as i32, e as i32, ys.data_ptr() as *const f32, y.data_ptr() as *mut f32, rs_current_stream()) }, 0, "ds41_moe_mx_combine");
    extern "C" { fn rs_tensor_record_stream(t: *const std::ffi::c_void) -> i32; }
    assert_eq!(unsafe { rs_tensor_record_stream(ys.as_ptr().cast()) }, 0, "rs_tensor_record_stream");
    y
}
/// `moe_mx_par_q` emitting BF16 directly from `combine_kernel_b16` so decode/verify MoE uses BF16-on-wire `ar_b16_wire` (2x less RDMA traffic).
pub fn moe_mx_par_q_b16<R, S>(xq: &Tensor, xs: &Tensor, route: R, w: [&Tensor; 6], shared: S) -> Tensor
where R: FnOnce() -> (Tensor, Tensor), S: FnOnce() -> Tensor {
    extern "C" { fn rs_stream_fork(n: i32) -> i32; fn rs_stream_set(i: i32) -> i32; fn rs_stream_join(n: i32) -> i32; }
    assert_eq!(unsafe { rs_stream_fork(1) }, 0, "rs_stream_fork");
    assert_eq!(unsafe { rs_stream_set(0) }, 0, "rs_stream_set");
    SIDE_HOLD.with(|h| *h.borrow_mut() = Some(Vec::new()));
    let ys = shared().to_kind(Kind::Float).contiguous();
    let hold = SIDE_HOLD.with(|h| h.borrow_mut().take());
    assert_eq!(unsafe { rs_stream_set(-1) }, 0, "rs_stream_set");
    let (idx, rw) = route();
    let r = xq.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    let (xq, xs) = (xq.contiguous(), xs.contiguous());
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let y = Tensor::empty([r, 5120], (Kind::BFloat16, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_mx_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let rc = unsafe {
        ds41_moe_mx_ex(xq.data_ptr(), xs.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                       w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32, std::ptr::null(), std::ptr::null_mut(),
                       ws.data_ptr(), topk as i32, e as i32, 1, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe_mx_ex");
    assert_eq!(unsafe { rs_stream_join(1) }, 0, "rs_stream_join");
    drop(hold);
    assert_eq!(unsafe { ds41_moe_mx_combine_b16(ws.data_ptr(), r as i32, i as i32, topk as i32, e as i32, ys.data_ptr() as *const f32, y.data_ptr(), rs_current_stream()) }, 0, "ds41_moe_mx_combine_b16");
    extern "C" { fn rs_tensor_record_stream(t: *const std::ffi::c_void) -> i32; }
    assert_eq!(unsafe { rs_tensor_record_stream(ys.as_ptr().cast()) }, 0, "rs_tensor_record_stream");
    y
}

/// Routed experts of one layer (shim/ds41_moe.cu): xq [R, 5120] act-quantized BF16, idx [R, topk] Int64, rw [R, topk] FP32
/// route weights (incl. route_scale), stacked MXFP4 weights `w` = [w1, w1s, w3, w3s, w2, w2s] of this rank's intermediate
/// slice; `add` [R, 5120] FP32 is added (shared expert). Returns the FP32 partial [R, 5120].
pub fn moe(xq: &Tensor, idx: &Tensor, rw: &Tensor, w: [&Tensor; 6], add: Option<&Tensor>) -> Tensor {
    let r = xq.size()[0];
    let (topk, e) = (idx.size()[1], w[0].size()[0]);
    let i = w[0].size()[1];
    let xq = xq.to_kind(Kind::BFloat16).contiguous();
    let idx = idx.to_kind(Kind::Int64).contiguous();
    let rw = rw.to_kind(Kind::Float).contiguous();
    let add = add.map(|a| a.to_kind(Kind::Float).contiguous());
    let y = Tensor::empty([r, 5120], (Kind::Float, xq.device()));
    let ws = Tensor::empty([unsafe { ds41_moe_ws_bytes(r as i32, i as i32, topk as i32, e as i32) } as i64], (Kind::Uint8, xq.device()));
    let rc = unsafe {
        ds41_moe(xq.data_ptr(), r as i32, idx.data_ptr() as *const i64, rw.data_ptr() as *const f32, w[0].data_ptr(), w[1].data_ptr(),
                 w[2].data_ptr(), w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr(), i as i32,
                 add.as_ref().map_or(std::ptr::null(), |a| a.data_ptr() as *const f32), y.data_ptr() as *mut f32, ws.data_ptr(), topk as i32, e as i32, rs_current_stream())
    };
    assert_eq!(rc, 0, "ds41_moe");
    y
}

/// Reference for `moe`: per expert, dequantize (FP32) and multiply, same roundings (gate/up BF16, SwiGLU product BF16,
/// act_quant), FP32 outputs summed per row in slot order.
pub fn moe_ref(xq: &Tensor, idx: &Tensor, rw: &Tensor, w: [&Tensor; 6], table: &Tensor) -> Tensor {
    use super::load::dequant_mxfp4;
    let bf = |t: Tensor| t.to_kind(Kind::BFloat16).to_kind(Kind::Float);
    let (r, k) = (idx.size()[0], idx.size()[1]);
    let iv: Vec<i64> = Vec::<i64>::try_from(idx.to_device(crate::rtorch::Device::Cpu).view(-1)).unwrap();
    let mut outs = Vec::new();
    for (p, &e) in iv.iter().enumerate() {
        let x = xq.get(p as i64 / k).unsqueeze(0).to_kind(Kind::Float);
        let g = bf(x.matmul(&dequant_mxfp4(&w[0].get(e), &w[1].get(e), table, Kind::Float).tr())).clamp_max(10.0);
        let u = bf(x.matmul(&dequant_mxfp4(&w[2].get(e), &w[3].get(e), table, Kind::Float).tr())).clamp(-10.0, 10.0);
        let hm = act_quant(&(g.silu() * u * rw.view(-1).get(p as i64)).to_kind(Kind::BFloat16)).to_kind(Kind::Float);
        outs.push(hm.matmul(&dequant_mxfp4(&w[4].get(e), &w[5].get(e), table, Kind::Float).tr()));
    }
    let o = Tensor::cat(&outs, 0).view([r, k, -1]);
    let mut y = o.select(1, 0);
    for j in 1..k { y = y + o.select(1, j); }
    y
}

/// `ds41-kernel-test <ckpt>`: the decode kernels on real weights against ops.rs (dequantize + FP32 matmul), m = 1..8:
/// act_quant bitwise; GEMVs within FP32 summation-order differences (max relative error reported); and the time per call.
/// `ds41-gemv-bench`: the decode GEMVs at this engine's per-rank TP3 shapes (random bytes: the speed does not depend on
/// the values), time and bandwidth per call, so the kernels can be tuned shape by shape.
/// `ds41-attn-bench`: the prefill sparse attention on the TP3 rank shape of a 4k CED encoder part (24 local heads, 2048
/// query rows at positions 2048.., window 128 over ring + chunk, 512 compressed indices of the 1024 the positions see,
/// sorted, -1 past them) and the decoder replay's 128 rows; random BF16 values. Time per call and, for each value of
/// DS41_ATTN_V in DS41_ATTN_VERSIONS (default "0"), whether the outputs are bitwise equal to the first.
pub fn attn_bench() {
    let _g = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    extern "C" { fn ds41_attn_version(v: i32) -> i32; }
    let versions: Vec<i32> = std::env::var("DS41_ATTN_VERSIONS").map_or(vec![0], |v| v.split(',').map(|x| x.parse().unwrap()).collect());
    let (h, w) = (24i64, 128i64);
    for (t, start) in [(2048i64, 2048i64), (128, 3968)] {
        let q = (Tensor::randn([t, h, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let ring = Tensor::randn([w, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let kv = Tensor::randn([t, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let clen = (start + t) / 4;
        let ckv = Tensor::randn([clen, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        // per row: the compressed entries its position sees (p / 4), 512 of them at random in ascending order, -1 past
        let mut iv = vec![-1i64; (t * 512) as usize];
        let mut rng = 0x9e3779b97f4a7c15u64;
        for r in 0..t {
            let n = ((start + r) / 4).min(clen);
            let mut sel: Vec<i64> = if n <= 512 { (0..n).collect() } else {
                let mut all: Vec<i64> = (0..n).collect();
                for i in 0..512usize { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; let j = i + (rng % (n as u64 - i as u64)) as usize; all.swap(i, j); }
                all.truncate(512); all };
            sel.sort();
            for (j, &c) in sel.iter().enumerate() { iv[(r * 512) as usize + j] = w + t + c; }
        }
        let idx = Tensor::from_slice(&iv).to_device(dev).view([t, 512]);
        let sink = Tensor::zeros([h], (Kind::Float, dev));
        let mut outs = Vec::new();
        let mut line = String::new();
        for &v in &versions {
            assert_eq!(unsafe { ds41_attn_version(v) }, 0);
            let f = || sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv)], Some((w, start, &pos)), 0, &idx, &sink, 1.0 / (512f64).sqrt(), None).expect("sparse_attn");
            outs.push(f());
            for _ in 0..3 { let _ = f(); }
            crate::rtorch::Cuda::synchronize(0);
            let t0 = std::time::Instant::now();
            for _ in 0..20 { let _ = f(); }
            crate::rtorch::Cuda::synchronize(0);
            line += &format!("  v{v} {:8.1} us", t0.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
        let same = outs.windows(2).all(|p| p[0].view_dtype(Kind::Int16).equal(&p[1].view_dtype(Kind::Int16)));
        eprintln!("[ds41-attn-bench] rows {t} at {start}:{line}  {}", if versions.len() > 1 { if same { "bitwise equal" } else { "DIFFERENT" } } else { "" });
    }
    unsafe { ds41_attn_version(0) };
}

/// `ds41-gemm-bench`: prefill FP8 GEMM (fp8_gemm_mx, BF16 out) on the TP3 rank shapes of a 4k CED prefill: time
/// per call (weights rotated past L2) of each kernel version in DS41_GEMM_VERSIONS (default 2,3: the previous and the
/// default) and whether their outputs are bitwise equal.
pub fn gemm_bench() {
    let _g = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    extern "C" { fn ds41_gemm_version(v: i32) -> i32; }
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..5 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..40 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 40.0 };
    // (name, m, n, k, calls per 4096-token CED prefill on a rank: DS41_GEMM_SHAPES=1 of an offline 4k round; m = 683 a
    // part's local rows, 2048 a part's gathered rows, 4096 both parts' rows, 128 the decoder replay)
    let shapes: [(&str, i64, i64, i64, f64); 13] = [
        ("wo_b", 2048, 5120, 3072, 40.0), ("wq_b", 2048, 12288, 1280, 40.0), ("shared w13", 4096, 1536, 5120, 20.0),
        ("shared w2", 4096, 5120, 768, 20.0), ("qakv local", 683, 1792, 5120, 34.0), ("engram full", 683, 25600, 6144, 4.0),
        ("x qakv", 2048, 1792, 5120, 6.0), ("idx 682", 682, 4096, 1280, 6.0), ("r shared w13", 128, 1536, 5120, 20.0),
        ("r qakv", 128, 1792, 5120, 20.0), ("r shared w2", 128, 5120, 768, 20.0), ("r wo_b", 128, 5120, 3072, 20.0),
        ("r wq_b", 128, 12288, 1280, 20.0)];
    let versions: Vec<i32> = std::env::var("DS41_GEMM_VERSIONS").map_or(vec![2, 3], |v| v.split(',').map(|x| x.parse().unwrap()).collect());
    let mut tot = vec![0.0f64; versions.len()];
    for (name, m, n, k, calls) in shapes {
        let copies = ((96 << 20) / (n * k) + 1) as usize;
        let ws: Vec<Tensor> = (0..copies).map(|_| Tensor::randint(120, [n, k], (Kind::Uint8, dev))).collect();
        let s = Tensor::randint_low(110, 130, [(n + 31) / 32, k / 32], (Kind::Uint8, dev));
        {
            let x = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let it = std::cell::Cell::new(0usize);
            let w = || { it.set(it.get() + 1); &ws[it.get() % copies] };
            let mut line = String::new();
            let mut outs = Vec::new();
            for (vi, &v) in versions.iter().enumerate() {
                assert_eq!(unsafe { ds41_gemm_version(v) }, 0, "ds41_gemm_version {v}");
                outs.push(fp8_gemm_mx_bf16(&x, &ws[0], &s));
                let aq = act_quant_fp8(&x);
                let us = time(&|| { let (q, sc) = (&aq.0, &aq.1); let y = Tensor::empty([m, n], (Kind::BFloat16, dev));
                    let wt = w();
                    assert_eq!(unsafe { ds41_fp8_gemm_mx_ex(q.data_ptr(), sc.data_ptr(), wt.data_ptr(), s.data_ptr(), y.data_ptr(), m as i32, n as i32, k as i32, 1, rs_current_stream()) }, 0); y });
                tot[vi] += us * calls;
                line += &format!("  v{v} {us:7.1} us {:5.1} TF", (2 * m * n * k) as f64 / us / 1e6);
            }
            let same = outs.windows(2).all(|p| p[0].view_dtype(Kind::Int16).equal(&p[1].view_dtype(Kind::Int16)));
            eprintln!("[ds41-gemm-bench] {name:12} m={m:4} [{n:5}x{k:5}] x{calls:2}:{line}  {}", if versions.len() > 1 { if same { "bitwise equal" } else { "DIFFERENT" } } else { "" });
        }
    }
    let t: Vec<String> = versions.iter().zip(&tot).map(|(v, t)| format!("v{v} {:.1} ms", t / 1e3)).collect();
    eprintln!("[ds41-gemm-bench] per 4k prefill (calls weighted): {}", t.join(", "));
    unsafe { ds41_gemm_version(0) };
    // the router's FP32 matmul (cuBLAS): are a row's logits the same whatever the row count (sequence-parallel routing)?
    {
        let gate = Tensor::randn([384, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let x = Tensor::randn([4100, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let full = x.to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr());
        for (r0, m) in [(0i64, 683i64), (683, 683), (1366, 682), (0, 1366), (1366, 1366), (2732, 1366), (0, 2048), (2048, 2048), (100, 171), (0, 65), (5, 300), (0, 4096)] {
            let part = x.narrow(0, r0, m).to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr());
            let d = (&part - full.narrow(0, r0, m)).abs().max().double_value(&[]);
            eprintln!("[ds41-gemm-bench] router rows [{r0}, +{m}) vs 4100-row call: max |diff| {d:e}");
        }
        for t in [4096i64, 2048, 8192] {
            let xf = Tensor::randn([t, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let f = xf.to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr());
            let w = 3i64; let l = (t + w - 1) / w;
            let mut worst = 0f64;
            for r in 0..w { let n = l.min(t - r * l); let p = xf.narrow(0, r * l, n).to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr()); worst = worst.max((&p - f.narrow(0, r * l, n)).abs().max().double_value(&[])); }
            for (a, n) in [(0, t / 2), (t / 2, t - t / 2)] { let l2 = (n + w - 1) / w; for r in 0..w { let k = l2.min(n - r * l2); let p = xf.narrow(0, a + r * l2, k).to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr()); worst = worst.max((&p - f.narrow(0, a + r * l2, k)).abs().max().double_value(&[])); } }
            eprintln!("[ds41-gemm-bench] router T={t}: SP shares vs whole chunk max |diff| {worst:e}");
            // the same call shape (T rows) with every row but a rank's share zeroed: are the share's logits the whole
            // chunk's bits? (then a rank can route its own rows before the FFN gather)
            let mut worst_z = 0f64;
            for (a, n) in [(0, t / 2), (t / 2, t - t / 2)] { let l2 = (n + w - 1) / w; for r in 0..w { let k = l2.min(n - r * l2);
                let z = Tensor::zeros([t, 5120], (Kind::BFloat16, dev)); let _ = z.narrow(0, a + r * l2, k).copy_(&xf.narrow(0, a + r * l2, k));
                let p = z.to_kind(Kind::Float).matmul(&gate.to_kind(Kind::Float).tr());
                worst_z = worst_z.max((p.narrow(0, a + r * l2, k) - f.narrow(0, a + r * l2, k)).abs().max().double_value(&[])); } }
            eprintln!("[ds41-gemm-bench] router T={t}: zero-padded same-shape shares vs whole chunk max |diff| {worst_z:e}");
        }
        // wo_a (prefill): one grouped BF16-output fp8_mm against per-group contiguous copies + fp8_mm + bf16 + cat
        for (m, gl) in [(2048i64, 3i64), (683, 3), (4096, 3), (100, 3), (1366, 2)] {
            let (n, k) = (1024i64, 4096i64);
            let w = Tensor::randint(120, [gl * n, k], (Kind::Uint8, dev));
            let s = Tensor::randint_low(110, 130, [gl * n / 32, k / 32], (Kind::Uint8, dev));
            let x = act_quant(&Tensor::randn([m, gl * k], (Kind::Float, dev)).to_kind(Kind::BFloat16));
            let per = || { let o3 = x.view([m, gl, k]);
                let p: Vec<Tensor> = (0..gl).map(|g| fp8_mm(&o3.select(1, g).contiguous(), &w.narrow(0, g * n, n), &s.narrow(0, g * n / 32, n / 32)).to_kind(Kind::BFloat16)).collect();
                Tensor::cat(&p, 1) };
            let a = per();
            let b = fp8_mm_grouped_bf16(&x, &w, &s, n, gl);
            let same = a.view_dtype(Kind::Int16).equal(&b.view_dtype(Kind::Int16));
            let (u0, u1) = (time(&per), time(&|| fp8_mm_grouped_bf16(&x, &w, &s, n, gl)));
            eprintln!("[ds41-gemm-bench] wo_a m={m} groups {gl}: {}; per group + cat {u0:.0} us, grouped {u1:.0} us", if same { "bitwise equal" } else { "DIFFERENT" });
        }
        // the row-subset GEMM with the whole call's bits (lt.cpp rs_lt_rows_*): found configuration, bits and time of a
        // rank's share against the zero-padded full call
        let gf = gate.to_kind(Kind::Float).contiguous();
        for t in [4096i64, 2048, 8192, 4083, 1366] {
            let t0 = std::time::Instant::now();
            let rc = unsafe { rs_lt_rows_find(gf.data_ptr() as *const f32, t as i32, 384, 5120, 1) };
            let find_ms = t0.elapsed().as_secs_f64() * 1e3;
            if rc != 0 { eprintln!("[ds41-gemm-bench] router rows T={t}: no configuration ({find_ms:.0} ms)"); continue; }
            let xf = Tensor::randn([t, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16).to_kind(Kind::Float);
            let f = xf.matmul(&gf.tr());
            let l = (t + 2) / 3;
            let mut same = true;
            for (o, m) in [(0, l), (l, l), (2 * l, t - 2 * l), (5, 1), (t / 2, t / 2)] {
                let y = Tensor::empty([m, 384], (Kind::Float, dev));
                assert_eq!(unsafe { rs_lt_rows_mm((xf.data_ptr() as *const f32).add((o * 5120) as usize), gf.data_ptr() as *const f32, y.data_ptr() as *mut f32, t as i32, m as i32, 384, 5120) }, 0);
                same &= y.equal(&f.narrow(0, o, m));
            }
            let us_full = time(&|| xf.matmul(&gf.tr()));
            let xs = xf.narrow(0, 0, l).contiguous();
            let us_rows = time(&|| { let y = Tensor::empty([l, 384], (Kind::Float, dev));
                assert_eq!(unsafe { rs_lt_rows_mm(xs.data_ptr() as *const f32, gf.data_ptr() as *const f32, y.data_ptr() as *mut f32, t as i32, l as i32, 384, 5120) }, 0); y });
            eprintln!("[ds41-gemm-bench] router rows T={t}: found in {find_ms:.0} ms; shares {}; full call {us_full:.0} us, a rank's {l} rows {us_rows:.0} us",
                      if same { "bitwise equal" } else { "DIFFERENT" });
        }
    }
    // routed experts (moe_mx) on the TP3 rank shapes (384 experts, I = 768, top-6 uniform random routing): time per call
    // against the weight-read floor, and the MMA rate
    let (e, i, topk) = (384i64, 768i64, 6i64);
    let w1 = Tensor::randint(256, [e, i, 2560], (Kind::Uint8, dev));
    let w3 = Tensor::randint(256, [e, i, 2560], (Kind::Uint8, dev));
    let w2 = Tensor::randint(256, [e, 5120, 384], (Kind::Uint8, dev));
    let (s1, s3, s2) = (Tensor::randint_low(118, 124, [e, i, 160], (Kind::Uint8, dev)), Tensor::randint_low(118, 124, [e, i, 160], (Kind::Uint8, dev)),
                        Tensor::randint_low(118, 124, [e, 5120, 24], (Kind::Uint8, dev)));
    let (w1, w3, w2) = (moe_pack_mx(&w1), moe_pack_mx(&w3), moe_pack_mx(&w2));
    let bytes = (w1.numel() + w3.numel() + w2.numel() + s1.numel() + s3.numel() + s2.numel()) as f64;
    for r in [128i64, 2048, 4096, 8192] {
        let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let idx = Tensor::rand([r, e], (Kind::Float, dev)).argsort(-1, false).narrow(1, 0, topk).contiguous();
        let rw = Tensor::rand([r, topk], (Kind::Float, dev));
        let us = time(&|| moe_mx(&x, &idx, &rw, [&w1, &s1, &w3, &s3, &w2, &s2], None));
        let fl = 2.0 * (r * topk) as f64 * (3 * i * 5120) as f64;
        eprintln!("[ds41-gemm-bench] moe_mx R={r:5}: {us:8.1} us, {:.1} TFLOPS, weight floor {:.0} us at 273 GB/s", fl / us / 1e6, bytes / 273e3);
    }
}

/// Operands of the prefill kernel tests / bench: act-quantized attention rows and wo_a-like FP8 weights.
fn pf_woa_case(m: i64, gl: i64, dev: crate::rtorch::Device) -> (Tensor, Tensor, Tensor) {
    let x = act_quant(&(Tensor::randn([m, gl * 4096], (Kind::Float, dev)) * (Tensor::randn([m, gl * 128, 1], (Kind::Float, dev)) * 2.0).exp().expand([m, gl * 128, 32], false).reshape([m, gl * 4096])).to_kind(Kind::BFloat16));
    // random E4M3 bytes without NaN (0x7f / 0xff), both signs
    let w = (Tensor::randint(127, [gl * 1024, 4096], (Kind::Int64, dev)) + Tensor::randint(2, [gl * 1024, 4096], (Kind::Int64, dev)) * 128).to_kind(Kind::Uint8);
    let s = Tensor::randint_low(110, 122, [gl * 32, 128], (Kind::Uint8, dev));
    (x, w, s)
}
/// Operands of one hyper-connection boundary: nw inputs, residual streams, the closing mixes and the next projection.
struct HcCase { xs: Vec<Tensor>, res: Tensor, post: Tensor, comb: Tensor, pre: Tensor, f: Tensor, scale: Tensor, base: Tensor }
fn pf_hc_case(t: i64, nw: usize, dev: crate::rtorch::Device) -> HcCase {
    let o = (Kind::Float, dev);
    HcCase { xs: (0..nw).map(|_| Tensor::randn([t, 5120], o).to_kind(Kind::BFloat16)).collect(), res: Tensor::randn([t, 4, 5120], o).to_kind(Kind::BFloat16),
             post: Tensor::rand([t, 4], o) * 2.0, comb: Tensor::rand([t, 4, 4], o) * 0.5, pre: Tensor::rand([t, 4], o),
             f: Tensor::randn([24, 4 * 5120], o) * 0.01, scale: Tensor::from_slice(&[0.9f32, 1.1, 0.8]).to_device(dev), base: Tensor::randn([24], o) }
}
impl HcCase {
    fn refs(&self) -> Vec<&Tensor> { self.xs.iter().collect() }
    fn split(&self, rows: i64) -> (Tensor, Tensor, (Tensor, Tensor, Tensor)) {
        let (y, p) = if self.xs.len() == 1 { hc_post_pre(&self.xs[0], &self.res, &self.post, &self.comb, &self.pre) }
                     else { hc_post_pre_sum(&self.refs(), &self.res, &self.post, &self.comb, &self.pre) };
        let m = hc_mix_as(&y, rows, &self.f, &self.scale, &self.base, 1e-6, 1e-6, 5).expect("hc_mix_as");
        (y, p, m)
    }
    fn fused(&self, rows: i64) -> Option<(Tensor, Tensor, (Tensor, Tensor, Tensor))> {
        hc_boundary(&self.refs(), rows, &self.res, &self.post, &self.comb, &self.pre, &self.f, &self.scale, &self.base, 1e-6, 1e-6, 5)
    }
}

/// `ds41-pf-l1-bench`: the prefill candidates DS41_PF_WOA_MX / DS41_PF_HC_FUSE against today's kernels at the TP3 / TP2
/// shapes, old and new interleaved in one process, operands rotated past L2. Median us per call (device-synchronized batches).
pub fn pf_l1_bench() {
    let _g = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    extern "C" { fn ds41_hc_test(s8: i32, shape: i32); fn ds41_pdl_prefill(on: i32) -> i32; }
    let pdl = unsafe { ds41_pdl_prefill(1) };   // prefill launches without PDL
    // median over rounds of interleaved arms, 12 calls a batch
    let race = |arms: &[&dyn Fn(usize)]| -> Vec<f64> {
        let mut v = vec![Vec::new(); arms.len()];
        for r in 0..14 { for k in 0..arms.len() { let a = (k + r) % arms.len();
            crate::rtorch::Cuda::synchronize(0);
            let t = std::time::Instant::now();
            for i in 0..12 { arms[a](r * 12 + i); }
            crate::rtorch::Cuda::synchronize(0);
            if r >= 2 { v[a].push(t.elapsed().as_secs_f64() * 1e6 / 12.0); }
        } }
        v.iter_mut().map(|x| { x.sort_by(|a, b| a.partial_cmp(b).unwrap()); x[x.len() / 2] }).collect()
    };
    for (m, gl) in [(128i64, 3i64), (683, 3), (1024, 4), (2048, 2), (2048, 3), (2048, 4)] {
        let nc = ((64 << 20) / (m * gl * 4096 * 2) + 2) as usize;
        let cs: Vec<_> = (0..nc).map(|_| pf_woa_case(m, gl, dev)).collect();
        let q: Vec<_> = cs.iter().map(|c| act_quant_fp8(&c.0)).collect();
        let pad = gl * 1024;
        let us = race(&[&|i| { let c = &cs[i % nc]; let _ = fp8_mm_grouped_q8_pad(&c.0, &c.1, &c.2, 1024, gl, m, pad); },
                        &|i| { let (c, q) = (&cs[i % nc], &q[i % nc]); let _ = fp8_gemm_mx_grouped_q8_pad(&q.0, &q.1, &c.1, &c.2, 1024, gl, m, pad).unwrap(); }]);
        eprintln!("[ds41-pf-l1-bench] wo_a m={m} groups {gl}: BF16 MMA {:.1} us, FP8 MMA {:.1} us ({:+.1}%)", us[0], us[1], (us[1] / us[0] - 1.0) * 100.0);
    }
    // attention epilogue + wo_a: the whole producer / consumer pair (packed KV, window 128 + 512 compressed)
    for h in [16i64, 24, 32] {
        let (t, w, start) = (2048i64, 128i64, 8192i64);
        let o = (Kind::Float, dev);
        let gl = h / 8;
        let clen = (start + t) / 4;
        let n = 3usize;
        let qs: Vec<Tensor> = (0..n).map(|_| (Tensor::randn([t, h, 512], o) * 0.5).to_kind(Kind::BFloat16)).collect();
        let ring = Tensor::randn([w, 512], o).to_kind(Kind::BFloat16);
        let kv = Tensor::randn([t, 512], o).to_kind(Kind::BFloat16);
        let ckv = fp4_pack(&Tensor::randn([clen, 512], o).to_kind(Kind::BFloat16), 16, true, CKV_PACKED_BYTES);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        let idx = Tensor::rand([t, start / 4], o).topk(512, -1, true, false).1.sort(-1, false).0 + (w + t);
        let sink = Tensor::zeros([h], o);
        let freqs = Tensor::rand([32], o);
        let ws: Vec<_> = (0..n).map(|_| { let c = pf_woa_case(64, gl, dev); (c.1, c.2) }).collect();
        let sc = 1.0 / (512f64).sqrt();
        let pools = [Some(&ring), Some(&kv), Some(&ckv)];
        let a16 = |i: usize| sparse_attn_into_raq(&qs[i % n], pools, Some((w, start, &pos)), 0, &idx, &sink, sc, None, Some((&pos, &freqs))).unwrap();
        let aq8 = |i: usize| { let q = Tensor::empty([t, h * 512], (Kind::Uint8, dev)); let s = Tensor::empty([t, h * 16], (Kind::Uint8, dev));
            assert!(sparse_attn_into_raq_q8(&qs[i % n], pools, Some((w, start, &pos)), 0, &idx, &sink, sc, &q, &s, &pos, &freqs)); (q, s) };
        let us = race(&[&|i| { let x = a16(i); let c = &ws[i % n]; let _ = fp8_mm_grouped_q8_pad(&x.view([t, -1]), &c.0, &c.1, 1024, gl, t, gl * 1024); },
                        &|i| { let (q, s) = aq8(i); let c = &ws[i % n]; let _ = fp8_gemm_mx_grouped_q8_pad(&q, &s, &c.0, &c.1, 1024, gl, t, gl * 1024).unwrap(); },
                        &|i| { let _ = a16(i); }, &|i| { let _ = aq8(i); }]);
        eprintln!("[ds41-pf-l1-bench] attention + wo_a heads {h}: {:.1} us -> {:.1} us ({:+.1}%); attention alone BF16 {:.1}, FP8 {:.1}", us[0], us[1], (us[1] / us[0] - 1.0) * 100.0, us[2], us[3]);
    }
    for (t, rows, nw) in [(683i64, 2048i64, 1usize), (683, 2048, 3), (1024, 2048, 1), (1024, 2048, 2), (342, 1024, 1)] {
        let cs: Vec<_> = (0..3).map(|_| pf_hc_case(t, nw, dev)).collect();
        let f = |i: usize, shape: i32| { unsafe { ds41_hc_test(1, shape) }; let _ = cs[i % 3].fused(rows).unwrap(); };
        let us = race(&[&|i| { unsafe { ds41_hc_test(0, -1) }; let _ = cs[i % 3].split(rows); }, &|i| { unsafe { ds41_hc_test(1, -1) }; let _ = cs[i % 3].split(rows); },
                        &|i| f(i, 0), &|i| f(i, 1), &|i| f(i, 2), &|i| f(i, 3),
                        &|i| { let c = &cs[i % 3]; let _ = if nw == 1 { hc_post_pre(&c.xs[0], &c.res, &c.post, &c.comb, &c.pre) } else { hc_post_pre_sum(&c.refs(), &c.res, &c.post, &c.comb, &c.pre) }; }]);
        let p = |x: f64| (x / us[0] - 1.0) * 100.0;
        eprintln!("[ds41-pf-l1-bench] hc boundary T={t} (of {rows}) inputs {nw}: split {:.1} us, split S8 {:.1} ({:+.1}%), fused 16x64x2 {:.1} ({:+.1}%), 32x32x2 {:.1} ({:+.1}%), 16x32x2 {:.1} ({:+.1}%), 16x32x3 {:.1} ({:+.1}%); post+pre alone {:.1}",
            us[0], us[1], p(us[1]), us[2], p(us[2]), us[3], p(us[3]), us[4], p(us[4]), us[5], p(us[5]), us[6]);
    }
    // Item 3: packed-KV sparse attention (H=24 TP3 & H=32 TP2, T=2048, RAQ+Q8) with STG and HWDQ
    extern "C" { fn ds41_pf_attn_opts(stg: i32, hwdq: i32); }
    for h in [24i64, 32i64] {
        let (t, w_win, start) = (2048i64, 128i64, 8192i64);
        let q = (Tensor::randn([t, h, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let ring = Tensor::randn([w_win, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let kv = Tensor::randn([t, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let clen = (start + t) / 4;
        let ckv_p = fp4_pack(&(Tensor::randn([clen, 512], (Kind::Float, dev)) * 1.5).to_kind(Kind::BFloat16), 16, true, CKV_PACKED_BYTES);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        let mut iv = vec![-1i64; (t * 512) as usize];
        for r in 0..t as usize {
            let max_c = ((start as usize + r + 1) / 4).min(clen as usize);
            let step = (max_c / 512).max(1);
            for j in 0..512 { let c = (j * step + (r % step)) % max_c; iv[r * 512 + j] = (w_win + t) + c as i64; }
        }
        let idx = Tensor::from_slice(&iv).view([t, 512]).to_device(dev);
        let sink = Tensor::randn([h], (Kind::Float, dev));
        let freqs = Tensor::randn([t, 512], (Kind::Float, dev));
        let scale = (512.0f64).powf(-0.5);
        let oq = Tensor::empty([t, h * 512], (Kind::Uint8, dev));
        let os = Tensor::empty([t, h * 16], (Kind::Uint8, dev));
        let run_attn = |stg: i32, hwdq: i32| -> f64 {
            unsafe { ds41_pf_attn_opts(stg, hwdq) };
            for _ in 0..2 { assert!(sparse_attn_into_raq_q8(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, &oq, &os, &pos, &freqs)); }
            crate::rtorch::Cuda::synchronize(0);
            let t0 = std::time::Instant::now();
            for _ in 0..10 { assert!(sparse_attn_into_raq_q8(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, &oq, &os, &pos, &freqs)); }
            crate::rtorch::Cuda::synchronize(0);
            t0.elapsed().as_secs_f64() * 1e6 / 10.0
        };
        let b0 = run_attn(0, 0);
        let b_hw = run_attn(0, 1);
        let b_stg = run_attn(1, 0);
        let b_both = run_attn(1, 1);
        let p = |x: f64| (x / b0 - 1.0) * 100.0;
        eprintln!("[ds41-pf-l1-bench] attn packed H={h} T={t}: base {b0:.1} us, hwdq {b_hw:.1} ({:+.1}%), stg {b_stg:.1} ({:+.1}%), stg+hwdq {b_both:.1} ({:+.1}%)",
            p(b_hw), p(b_stg), p(b_both));
    }
    unsafe { ds41_pf_attn_opts(-1, -1) };
    // Item 4B: shared expert swiglu_quant + fp8_gemm_mx_into vs swiglu_quant_fp8 + fp8_gemm_mx_q_into
    for (m, inter) in [(2048i64, 768i64), (2048, 1152)] {
        let gu = Tensor::randn([m, inter * 2], (Kind::Float, dev));
        let w2 = Tensor::randint(120, [5120, inter], (Kind::Uint8, dev));
        let s2 = Tensor::full([5120 / 32, inter / 32], 120, (Kind::Uint8, dev));
        let out = Tensor::empty([m, 5120], (Kind::Float, dev));
        let tm = |f: &dyn Fn()| -> f64 {
            for _ in 0..3 { f(); } crate::rtorch::Cuda::synchronize(0);
            let t0 = std::time::Instant::now(); for _ in 0..20 { f(); } crate::rtorch::Cuda::synchronize(0);
            t0.elapsed().as_secs_f64() * 1e6 / 20.0
        };
        let t_old = tm(&|| fp8_gemm_mx_into(&swiglu_quant(&gu, 10.0), &w2, &s2, &out));
        let t_new = tm(&|| { let (hq, hs) = swiglu_quant_fp8(&gu, 10.0); fp8_gemm_mx_q_into(&hq, &hs, &w2, &s2, &out); });
        eprintln!("[ds41-pf-l1-bench] shared_w2 m={m} I={inter}: old {t_old:.1} us, sh_q8 {t_new:.1} us ({:+.1}%)", (t_new / t_old - 1.0) * 100.0);
    }
    unsafe { ds41_hc_test(-1, -1); ds41_pdl_prefill(pdl); }
}


pub fn gemv_bench() {
    let _g = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    gemv_mx_init();
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..5 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..50 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 50.0 };
    let shapes: [(&str, i64, i64, i64); 10] = [("wq_a", 1280, 5120, 40), ("wq_b", 12288, 1280, 40), ("wkv", 512, 5120, 40), ("wo_a(group)", 1024, 4096, 120),
        ("wo_b", 5120, 3072, 40), ("shared w1/w3", 768, 5120, 80), ("shared w2", 5120, 768, 40), ("indexer wq_b", 4096, 1280, 8),
        ("engram wkv", 25600, 6144, 2), ("mtp main_proj", 5120, 15360, 0)];
    let mut total = 0.0;
    for (name, n, k, per_token) in shapes {
        // enough copies of the weight (>= 256 MB) that every call reads it from memory, not L2 (as in decode)
        let copies = ((256 << 20) / (n * k) + 1) as usize;
        let ws: Vec<Tensor> = (0..copies).map(|_| Tensor::randint(120, [n, k], (Kind::Uint8, dev))).collect();
        let s = Tensor::full([(n + 31) / 32, k / 32], 120, (Kind::Uint8, dev));
        let x = Tensor::randn([1, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let it = std::cell::Cell::new(0usize);
        let w = || { it.set(it.get() + 1); &ws[it.get() % copies] };
        let us = time(&|| fp8_gemv(&x, w(), &s));
        total += us * per_token as f64;
        let mut by_m = String::new();
        for m in [1i64, 2, 3, 4, 6] {
            let xm = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            if m > 1 { by_m += &format!(" m{m} {:.1}", time(&|| fp8_gemv(&xm, w(), &s))); }
            by_m += &format!(" mx{m} {:.1}", time(&|| fp8_gemv_mx(&xm, w(), &s)));
        }
        eprintln!("[ds41-gemv-bench] fp8 {name:14} [{n:5}x{k:5}] {:6.1} MB: {us:7.1} us, {:5.0} GB/s, x{per_token} per token;{by_m} us", (n * k) as f64 / 1e6, (n * k) as f64 / us / 1e3);
    }
    eprintln!("[ds41-gemv-bench] fp8 total per token {:.2} ms", total / 1e3);
    {
        // index_score: the tiled kernel (T >= 8) against the per-row one (T = 1 per call), bit for bit; prefill timing
        let (t, tc, ratio) = (64i64, 5000i64, 2i64);
        let q = (Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let k = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let w = Tensor::randn([t, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let pos = Tensor::arange_start(tc * ratio - t, tc * ratio, (Kind::Int64, dev));
        let tiled = index_score(&q, &k, &w, &pos, ratio);
        let rows: Vec<Tensor> = (0..t).map(|i| index_score(&q.narrow(0, i, 1), &k, &w.narrow(0, i, 1), &pos.narrow(0, i, 1), ratio)).collect();
        let same = tiled.view_dtype(Kind::Int16).equal(&Tensor::cat(&rows, 0).view_dtype(Kind::Int16));
        let (tb, tcb) = (4096i64, 320_000i64);
        let qb = (Tensor::randn([tb, 32, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let kbig = (Tensor::randn([tcb, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let wb = Tensor::randn([tb, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let pb = Tensor::arange_start(tcb * ratio - tb, tcb * ratio, (Kind::Int64, dev));
        let tm = |f: &dyn Fn() -> Tensor| { let _ = f(); crate::rtorch::Cuda::synchronize(0); let s = std::time::Instant::now(); for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); s.elapsed().as_secs_f64() * 1e3 / 3.0 };
        let ms = tm(&|| index_score(&qb, &kbig, &wb, &pb, ratio));
        let ms1 = tm(&|| { let p: Vec<Tensor> = (0..tb).step_by(512).map(|r| index_score(&qb.narrow(0, r, 1), &kbig, &wb.narrow(0, r, 1), &pb.narrow(0, r, 1), ratio)).collect(); p[0].shallow_clone() }) * 512.0;
        eprintln!("[ds41-gemv-bench] index_score tiled vs per-row [{t} x {tc}]: {}; [{tb} x {tcb}] tiled {ms:.1} ms ({:.1} TFLOPS), per-row kernel ~{ms1:.0} ms (extrapolated)",
            if same { "bitwise equal" } else { "DIFFERENT" }, 2.0 * (tb * tcb * 32 * 128) as f64 / ms / 1e9);
    }
    for (tc, coarse) in [(4096i64, false), (16000, false), (16000, true)] {
        // topk_idx against libtorch topk + sort: the selected scores as a multiset (ties may pick other indices),
        // ascending order, and -1 past (pos + 1) / ratio; coarse: few distinct values (many ties)
        let (t, k, ratio, offset) = (4i64, 512i64, 4i64, 200i64);
        let mut sc = Tensor::randn([t, tc], (Kind::Float, dev));
        if coarse { sc = (sc * 4.0).round(); }
        let sc = sc.to_kind(Kind::BFloat16);
        let pos = Tensor::from_slice(&[tc * ratio - 1, tc * ratio - 9, 3000, 5]).to_device(dev);
        let lens = (&pos + 1).floor_divide_scalar(ratio);
        let cpos = Tensor::arange(tc, (Kind::Int64, dev));
        let sc = sc.masked_fill(&cpos.unsqueeze(0).ge_tensor(&lens.unsqueeze(-1)), f64::NEG_INFINITY);
        let ours = topk_idx(&sc, &pos, ratio, k, offset);
        let (vals, _) = sc.topk(k, -1, true, true);
        let raw = &ours - offset;
        let valid = ours.ge(0);
        let picked = sc.gather(1, &raw.clamp_min(0), false).masked_fill(&valid.logical_not(), f64::NEG_INFINITY);
        let (picked, _) = picked.sort(-1, true);
        let same_vals = picked.to_kind(Kind::Float).eq_tensor(&vals.to_kind(Kind::Float)).all().int64_value(&[]) == 1;
        let d = raw.narrow(1, 1, k - 1) - raw.narrow(1, 0, k - 1);
        let ascending = d.masked_select(&valid.narrow(1, 1, k - 1).logical_and(&valid.narrow(1, 0, k - 1))).gt(0).all().int64_value(&[]) == 1;
        let masked_ok = ours.ge(0).logical_and(&raw.ge_tensor(&lens.unsqueeze(-1))).any().int64_value(&[]) == 0;
        let us_ours = time(&|| topk_idx(&sc, &pos, ratio, k, offset));
        let us_torch = time(&|| { let (_, i) = sc.topk(k, -1, true, false); let (i, _) = i.sort(-1, false); (&i + offset).masked_fill(&i.ge_tensor(&lens.unsqueeze(-1)), -1) });
        eprintln!("[ds41-gemv-bench] topk_idx [{t}x{tc}] k {k}{}: values {} ascending {} masked {}; {us_ours:.1} us (libtorch {us_torch:.1} us)",
            if coarse { " (many ties)" } else { "" }, if same_vals { "ok" } else { "MISMATCH" }, if ascending { "ok" } else { "NO" }, if masked_ok { "ok" } else { "NO" });
    }
    {
        // wo_a of one rank in one launch: 3 groups of 1024 rows, each reading its 4096 input elements; the CUDA-core
        // GEMV (ds41_fp8_gemv_ex) against the BF16-MMA one (ds41_fp8_gemv_bx)
        let (n, k, rpg) = (3072i64, 4096i64, 1024i64);
        let copies = ((256 << 20) / (n * k) + 1) as usize;
        let ws: Vec<Tensor> = (0..copies).map(|_| Tensor::randint(120, [n, k], (Kind::Uint8, dev))).collect();
        let s = Tensor::randint_low(110, 130, [n / 32, k / 32], (Kind::Uint8, dev));
        let it = std::cell::Cell::new(0usize);
        let w = || { it.set(it.get() + 1); &ws[it.get() % copies] };
        let run = |bx: bool, x: &Tensor, w: &Tensor| {
            let m = x.size()[0];
            let y = Tensor::empty([m, n], (Kind::Float, dev));
            let f = if bx { ds41_fp8_gemv_bx } else { ds41_fp8_gemv_ex };
            assert_eq!(unsafe { f(x.data_ptr(), w.data_ptr(), s.data_ptr(), y.data_ptr() as *mut f32, m as i32, n as i32, k as i32, (3 * k) as i32, rpg as i32, rs_current_stream()) }, 0);
            y
        };
        let mut line = String::new();
        for m in [1i64, 2, 4, 8] {
            let x = Tensor::randn([m, 3 * k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let (a, b) = (run(false, &x, &ws[0]), run(true, &x, &ws[0]));
            let rel = f64::try_from((&a - &b).abs().max()).unwrap() / f64::try_from(a.abs().max()).unwrap();
            line += &format!(" m{m}: {:.1} -> {:.1} us (rel diff {rel:.1e});", time(&|| run(false, &x, w())), time(&|| run(true, &x, w())));
        }
        eprintln!("[ds41-gemv-bench] wo_a grouped [{n}x{k}]{line}");
    }
    for (name, n, k) in [("head", 43136i64, 5120i64), ("router", 384, 5120)] {
        let w = Tensor::randn([n, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let x = Tensor::randn([1, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let us = time(&|| bf16_gemv(&x, &w));
        eprintln!("[ds41-gemv-bench] bf16 {name:14} [{n:5}x{k:5}] {us:7.1} us, {:5.0} GB/s", (n * k * 2) as f64 / us / 1e3);
    }
    // routed experts at R = 1 (6 distinct experts of 384, packed layout, intermediate slice 768)
    let ws = [Tensor::randint(255, [384, 768, 2560], (Kind::Uint8, dev)), Tensor::full([384, 768, 160], 120, (Kind::Uint8, dev)),
              Tensor::randint(255, [384, 768, 2560], (Kind::Uint8, dev)), Tensor::full([384, 768, 160], 120, (Kind::Uint8, dev)),
              Tensor::randint(255, [384, 5120, 384], (Kind::Uint8, dev)), Tensor::full([384, 5120, 24], 120, (Kind::Uint8, dev))];
    let w = [&ws[0], &ws[1], &ws[2], &ws[3], &ws[4], &ws[5]];
    let xq = act_quant(&Tensor::randn([1, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16));
    let idx = Tensor::from_slice(&[3i64, 77, 150, 201, 299, 380]).view([1, 6]).to_device(dev);
    let rw = Tensor::full([1, 6], 0.2, (Kind::Float, dev));
    let wx: Vec<Tensor> = ws.iter().enumerate().map(|(i, t)| if i % 2 == 0 { moe_pack_mx(t) } else { t.shallow_clone() }).collect();
    let x1 = Tensor::randn([1, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
    // fresh experts every call (as in decode), and DS41_BENCH_LAYERS copies of the layer's experts in turn (the
    // model's ~40 layers spread the expert reads over ~90 GB: TLB reach)
    let layers = std::env::var("DS41_BENCH_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
    let lw: Vec<Vec<Tensor>> = (0..layers).map(|l| if l == 0 { wx.iter().map(|t| t.shallow_clone()).collect() } else { wx.iter().map(|t| t.copy()).collect() }).collect();
    for r in [1i64, 2, 3, 4, 6] {
        let xr = Tensor::randn([r, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let ids: Vec<Tensor> = (0..64).map(|_| Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true).1).collect();
        let rwr = Tensor::full([r, 6], 0.2, (Kind::Float, dev));
        let it = std::cell::Cell::new(0usize);
        let us = time(&|| { let i = it.get(); it.set(i + 1); let l = &lw[i % layers]; moe_mx(&xr, &ids[i % 64], &rwr, [&l[0], &l[1], &l[2], &l[3], &l[4], &l[5]], None) });
        let bytes = (6 * r).min(384) as f64 * 5.9e6;
        eprintln!("[ds41-gemv-bench] moe_mx R={r} ({layers} layer copies): {us:7.1} us ({:.0} GB/s of expert bytes, if distinct)", bytes / us / 1e3);
    }
    let _ = (&x1, &xq, &idx, &rw, w);
}

/// ds41-kernel-test: every decode MX GEMV shape of a TP3 rank, cold, per row count with the in-CTA quantization and with
/// one act_quant_fp8 kernel first (DS41_GEMV_PREQ_ROWS), and whether the two agree bitwise.
fn mx_table(dev: crate::rtorch::Device) {
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 20.0 };
    // every decode MX GEMV shape of a TP3 rank, cold (copies rotating over >= 96 MB), GB/s of weight + scale bytes
    for (name, n, k) in [("qakv", 1792i64, 5120i64), ("qakv/3", 608, 5120), ("wq_b 24h", 12288, 1280), ("wq_b 16h", 8192, 1280), ("wo_b", 5120, 3072),
                         ("wo_b 2g", 5120, 2048), ("sh w13", 1536, 5120), ("sh w2", 5120, 768), ("idx wq_b", 4096, 1280)] {
        let q = (Tensor::randn([n, k], (Kind::Float, dev)) * 0.05).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8);
        let s = Tensor::randint_low(118, 126, [n / 32, k / 32], (Kind::Uint8, dev));
        let bytes = n * k + n * k / 1024;
        let copies = ((96 << 20) / bytes + 1) as usize;
        let set: Vec<(Tensor, Tensor)> = (0..copies).map(|_| (q.copy(), s.copy())).collect();
        let mut line = format!("[ds41-kernel-test] MX GEMV {name} [{n}x{k}] ({copies} copies):");
        for m in [1i64, 2, 4, 8, 16] {
            let x = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let i = std::cell::Cell::new(0usize);
            set_gemv_preq_rows(99);
            let us = time(&|| { let j = i.get(); i.set(j + 1); fp8_gemv_mx_bf16(&x, &set[j % copies].0, &set[j % copies].1) });
            let a = fp8_gemv_mx(&x, &set[0].0, &set[0].1);
            set_gemv_preq_rows(1);
            let up = time(&|| { let j = i.get(); i.set(j + 1); fp8_gemv_mx_bf16(&x, &set[j % copies].0, &set[j % copies].1) });
            let same = fp8_gemv_mx(&x, &set[0].0, &set[0].1).equal(&a);
            line += &format!(" m={m} {us:.1} / pre-q {up:.1} us{};", if same { "" } else { " DIFFERENT" });
        }
        set_gemv_preq_rows(-1);
        eprintln!("{line}");
    }
}

/// ds41-kernel-test (DS41_KT_ONLY=w32; run with DS41_GEMV32=1 DS41_HC32=1): rows of a 17..32-row call on the paths
/// those switches open are bitwise the same rows computed by the <= 16-row path: MX GEMV (every decode shape, FP32 and
/// BF16 out) against 16-row chunks and against single rows, the C12 GEMV (head slice, router) against 16-row chunks, the
/// 160-slice mHC mix (standalone and as GEMV jobs) against 16-row chunks; plus times.
fn w32_test(ck: &super::load::Checkpoint, dev: crate::rtorch::Device) {
    assert!(gemv32_on() && hc32_on(), "w32 test: set DS41_GEMV32=1 DS41_HC32=1");
    let _w = WideScope::new();
    assert_eq!(few_rows(), 32);
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 20.0 };
    let chunks = |x: &Tensor, f: &dyn Fn(&Tensor) -> Tensor| -> Tensor {
        let m = x.size()[0];
        Tensor::cat(&(0..m).step_by(16).map(|r| f(&x.narrow(0, r, 16.min(m - r)))).collect::<Vec<_>>(), 0)
    };
    let mut bad = 0;
    for (name, n, k) in [("qakv/3", 608i64, 5120i64), ("wq_b", 12288, 1280), ("wo_b", 5120, 3072), ("sh w13", 1536, 5120), ("sh w2", 5120, 768), ("idx wq_b", 4096, 1280)] {
        let q = (Tensor::randn([n, k], (Kind::Float, dev)) * 0.05).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8);
        let sc = Tensor::randint_low(118, 126, [n / 32, k / 32], (Kind::Uint8, dev));
        let mut line = format!("[ds41-kernel-test] w32 MX GEMV {name} [{n}x{k}]:");
        for m in [17i64, 20, 24, 28, 32] {
            let x = (Tensor::randn([m, k], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let (a32, b32) = (fp8_gemv_mx(&x, &q, &sc), fp8_gemv_mx_bf16(&x, &q, &sc));
            let (a16, b16) = (chunks(&x, &|t| fp8_gemv_mx(t, &q, &sc)), chunks(&x, &|t| fp8_gemv_mx_bf16(t, &q, &sc)));
            let a1 = Tensor::cat(&(0..m).map(|r| fp8_gemv_mx(&x.narrow(0, r, 1), &q, &sc)).collect::<Vec<_>>(), 0);
            let same = a32.equal(&a16) && b32.equal(&b16) && a32.equal(&a1);
            if !same { bad += 1; }
            let (u32_, u16_) = (time(&|| fp8_gemv_mx_bf16(&x, &q, &sc)), time(&|| chunks(&x, &|t| fp8_gemv_mx_bf16(t, &q, &sc))));
            line += &format!(" m={m} one call {u32_:.1} us / 16-row chunks {u16_:.1} us{};", if same { " bitwise" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    let wr = ck.get("layers.10.ffn.gate.weight", Kind::BFloat16).contiguous();
    for (name, ww) in [("head", ck.get("head.weight", Kind::BFloat16).narrow(0, 0, 43136).contiguous()), ("router", wr)] {
        assert!(c12_register(&ww) > 0, "c12_register {name}");
        let mut line = format!("[ds41-kernel-test] w32 C12 GEMV {name}:");
        for m in [17i64, 20, 24, 28, 32] {
            let x = (Tensor::randn([m, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let one = bf16_gemv(&x, &ww);
            let two = chunks(&x, &|t| bf16_gemv(t, &ww));
            let same = one.equal(&two);
            if !same { bad += 1; }
            let (u1, u2) = (time(&|| bf16_gemv(&x, &ww)), time(&|| chunks(&x, &|t| bf16_gemv(t, &ww))));
            line += &format!(" m={m} {u1:.1} / {u2:.1} us{};", if same { " bitwise" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    {
        let (k, n) = (5120i64, 1792i64);
        let w = (Tensor::randint(0x7e, [n, k], (Kind::Int64, dev)) + Tensor::randint(2, [n, k], (Kind::Int64, dev)) * 128).to_kind(Kind::Uint8);
        let ws = (Tensor::randint(6, [n / 32, k / 32], (Kind::Int64, dev)) + 124).to_kind(Kind::Uint8);
        let mut line = "[ds41-kernel-test] w32 mHC mix:".to_string();
        for t in [17i64, 20, 24, 28, 32] {
            let h = (Tensor::randn([t, 4, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let f = Tensor::randn([24, 4 * 5120], (Kind::Float, dev)) * 0.01;
            let (scl, bs) = (Tensor::randn([3], (Kind::Float, dev)), Tensor::randn([24], (Kind::Float, dev)));
            let x = Tensor::randn([t, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            // reference: the 16-row path (160 slices; the jobs path is bitwise it for 1..16 rows) on row chunks
            let parts: Vec<_> = (0..t).step_by(16).map(|r| hc_mix(&h.narrow(0, r, 16.min(t - r)), &f, &scl, &bs, 1e-6, 1e-6, 20)).collect();
            let cat = |i: usize| Tensor::cat(&parts.iter().map(|p| match i { 0 => p.0.shallow_clone(), 1 => p.1.shallow_clone(), _ => p.2.shallow_clone() }).collect::<Vec<_>>(), 0);
            let r = (cat(0), cat(1), cat(2));
            let a = hc_mix(&h, &f, &scl, &bs, 1e-6, 1e-6, 20);
            let (y1, y2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
            let j = hc_mix_jobs(&h, &f, &scl, &bs, 1e-6, 1e-6, 20).expect("hc_mix_jobs path at 17..32 rows");
            let (z1, z2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
            assert!(hc_jobs_done());
            let same = r.0.equal(&a.0) && r.1.equal(&a.1) && r.2.equal(&a.2) && r.0.equal(&j.0) && r.1.equal(&j.1) && r.2.equal(&j.2) && y1.equal(&z1) && y2.equal(&z2);
            if !same { bad += 1; }
            let us = time(&|| hc_mix(&h, &f, &scl, &bs, 1e-6, 1e-6, 20).0);
            line += &format!(" t={t} standalone {us:.1} us{};", if same { " bitwise (standalone, jobs, GEMVs)" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    eprintln!("[ds41-kernel-test] w32: {bad} mismatching cases");
    assert_eq!(bad, 0, "w32: a 17..32-row path differs from the <= 16-row path");
}

/// ds41-kernel-test (DS41_KT_ONLY=w64; run with DS41_BATCH_INVARIANT=1 DS41_INV_ROWS=64): rows of 33 / 40 / 48 / 56 / 64-row
/// calls on the paths kern::inv_rows() = 64 opens are bitwise the same rows from the single-stream sized calls: the MX
/// GEMV (every decode shape, FP32 and BF16 out; chunked) against 16-row chunks and single rows; the router's C12 GEMV in
/// few_rows() chunks (as Model::moe_route) against 16- and 8-row chunks; the 160-slice mHC mix (standalone; no jobs
/// above 32 rows; a 16-row job pair taken by one chunked GEMV) against 16-row chunks; the
/// routed experts (real layer weights, 2-bit scales, 16-row items up to 64) against 8-row calls and single rows, and
/// the shared-expert parallel branch against the plain call; wo_a's grouped-GEMV chunks (as Model DS41_INV_WOA) against 8-row chunks and single
/// rows; plus times.
fn w64_test(ck: &super::load::Checkpoint, dev: crate::rtorch::Device) {
    assert!(batch_inv_on() && inv_rows() == 64, "w64 test: set DS41_BATCH_INVARIANT=1 DS41_INV_ROWS=64");
    let _w = WideScope::new();
    assert_eq!((few_rows(), wide_rows()), (32, 64));
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 20.0 };
    let chunks = |x: &Tensor, c: i64, f: &dyn Fn(&Tensor) -> Tensor| -> Tensor {
        let m = x.size()[0];
        Tensor::cat(&(0..m).step_by(c as usize).map(|r| f(&x.narrow(0, r, c.min(m - r)))).collect::<Vec<_>>(), 0)
    };
    let ms = [33i64, 40, 48, 56, 64];
    let mut bad = 0;
    // MX GEMV
    for (name, n, k) in [("qakv/3", 608i64, 5120i64), ("wq_b", 12288, 1280), ("wo_b", 5120, 3072), ("sh w13", 1536, 5120), ("sh w2", 5120, 768), ("idx wq_b", 4096, 1280)] {
        let q = (Tensor::randn([n, k], (Kind::Float, dev)) * 0.05).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8);
        let sc = Tensor::randint_low(118, 126, [n / 32, k / 32], (Kind::Uint8, dev));
        let mut line = format!("[ds41-kernel-test] w64 MX GEMV {name} [{n}x{k}]:");
        for m in ms {
            let x = (Tensor::randn([m, k], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let (a, b) = (fp8_gemv_mx(&x, &q, &sc), fp8_gemv_mx_bf16(&x, &q, &sc));
            let (a16, b16) = (chunks(&x, 16, &|t| fp8_gemv_mx(t, &q, &sc)), chunks(&x, 16, &|t| fp8_gemv_mx_bf16(t, &q, &sc)));
            let a1 = chunks(&x, 1, &|t| fp8_gemv_mx(t, &q, &sc));
            let same = a.equal(&a16) && b.equal(&b16) && a.equal(&a1);
            if !same { bad += 1; }
            let half = (m + 1) / 2;
            let (u, u16_, uh) = (time(&|| fp8_gemv_mx_bf16(&x, &q, &sc)), time(&|| chunks(&x, 16, &|t| fp8_gemv_mx_bf16(t, &q, &sc))),
                                 time(&|| chunks(&x, half, &|t| fp8_gemv_mx_bf16(t, &q, &sc))));
            line += &format!(" m={m} 32+rest {u:.1} / halves {uh:.1} / 16-row {u16_:.1} us{};", if same { " bitwise" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    // router (C12) in few_rows() chunks, as Model::moe_route
    let wr = ck.get("layers.10.ffn.gate.weight", Kind::BFloat16).contiguous();
    assert!(c12_register(&wr) > 0, "c12_register router");
    {
        let mut line = "[ds41-kernel-test] w64 C12 router (few_rows() chunks):".to_string();
        for m in ms {
            let x = (Tensor::randn([m, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let one = chunks(&x, few_rows(), &|t| bf16_gemv(t, &wr));
            let same = one.equal(&chunks(&x, 16, &|t| bf16_gemv(t, &wr))) && one.equal(&chunks(&x, 8, &|t| bf16_gemv(t, &wr)));
            if !same { bad += 1; }
            line += &format!(" m={m}{};", if same { " bitwise" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    // mHC mix
    {
        let (k, n) = (5120i64, 1792i64);
        let w = (Tensor::randint(0x7e, [n, k], (Kind::Int64, dev)) + Tensor::randint(2, [n, k], (Kind::Int64, dev)) * 128).to_kind(Kind::Uint8);
        let ws = (Tensor::randint(6, [n / 32, k / 32], (Kind::Int64, dev)) + 124).to_kind(Kind::Uint8);
        let f = Tensor::randn([24, 4 * 5120], (Kind::Float, dev)) * 0.01;
        let (scl, bs) = (Tensor::randn([3], (Kind::Float, dev)), Tensor::randn([24], (Kind::Float, dev)));
        let mut line = "[ds41-kernel-test] w64 mHC mix:".to_string();
        for t in ms {
            let h = (Tensor::randn([t, 4, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let parts: Vec<_> = (0..t).step_by(16).map(|r| hc_mix(&h.narrow(0, r, 16.min(t - r)), &f, &scl, &bs, 1e-6, 1e-6, 20)).collect();
            let cat = |i: usize| Tensor::cat(&parts.iter().map(|p| match i { 0 => p.0.shallow_clone(), 1 => p.1.shallow_clone(), _ => p.2.shallow_clone() }).collect::<Vec<_>>(), 0);
            let a = hc_mix(&h, &f, &scl, &bs, 1e-6, 1e-6, 20);
            // above 32 rows hc_mix_jobs queues nothing
            let x = Tensor::randn([t, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let (y1, y2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
            let jobs = match hc_mix_jobs(&h, &f, &scl, &bs, 1e-6, 1e-6, 20) {
                Some(j) => {
                    let (z1, z2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
                    hc_jobs_done() && y1.equal(&z1) && y2.equal(&z2) && cat(0).equal(&j.0) && cat(1).equal(&j.1) && cat(2).equal(&j.2)
                }
                None => hc_jobs_done(),
            };
            let same = cat(0).equal(&a.0) && cat(1).equal(&a.1) && cat(2).equal(&a.2) && jobs;
            if !same { bad += 1; }
            let us = time(&|| hc_mix(&h, &f, &scl, &bs, 1e-6, 1e-6, 20).0);
            let (g0, gj) = (time(&|| fp8_gemv_mx_bf16(&x, &w, &ws)),
                            time(&|| { let _j = hc_mix_jobs(&h, &f, &scl, &bs, 1e-6, 1e-6, 20); let _ = fp8_gemv_mx(&x, &w, &ws); fp8_gemv_mx_bf16(&x, &w, &ws) }));
            line += &format!(" t={t} standalone {us:.1} us, two GEMVs {:.1} / with the jobs {gj:.1} us{};", 2.0 * g0, if same { " bitwise (standalone, jobs, GEMVs)" } else { " DIFFERENT" });
        }
        // a 16-row job pair taken by the two calls of one chunked 48-row GEMV: the mix and the GEMV unchanged
        let h = (Tensor::randn([16, 4, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
        let x = Tensor::randn([48, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let r = hc_mix(&h, &f, &scl, &bs, 1e-6, 1e-6, 20);
        let y = fp8_gemv_mx(&x, &w, &ws);
        let j = hc_mix_jobs(&h, &f, &scl, &bs, 1e-6, 1e-6, 20).expect("hc_mix_jobs at 16 rows");
        let z = fp8_gemv_mx(&x, &w, &ws);
        let same = hc_jobs_done() && y.equal(&z) && r.0.equal(&j.0) && r.1.equal(&j.1) && r.2.equal(&j.2);
        if !same { bad += 1; }
        line += &format!(" 16-row jobs in a chunked 48-row GEMV{}", if same { " bitwise" } else { " DIFFERENT" });
        eprintln!("{line}");
    }
    // routed experts (layer DS41_KT_LAYER, TP3 rank 0 slice, 2-bit coded scales as served)
    {
        let layer = std::env::var("DS41_KT_LAYER").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(3);
        let il = 768i64;
        let f = format!("layers.{layer}.ffn.experts");
        let mut st: Vec<Vec<Tensor>> = (0..6).map(|_| Vec::new()).collect();
        for e in 0..384 {
            st[0].push(ck.rows(&format!("{f}.{e}.w1.weight"), 0, il, Kind::Uint8));
            st[1].push(ck.rows(&format!("{f}.{e}.w1.scale"), 0, il, Kind::Uint8));
            st[2].push(ck.rows(&format!("{f}.{e}.w3.weight"), 0, il, Kind::Uint8));
            st[3].push(ck.rows(&format!("{f}.{e}.w3.scale"), 0, il, Kind::Uint8));
            st[4].push(ck.cols(&format!("{f}.{e}.w2.weight"), 0, il / 2, Kind::Uint8));
            st[5].push(ck.cols(&format!("{f}.{e}.w2.scale"), 0, il / 32, Kind::Uint8));
        }
        let st: Vec<Tensor> = st.iter().map(|v| Tensor::stack(v, 0)).collect();
        let (p1, q1) = moe_pack(&st[0], &st[1]);
        let (p3, q3) = moe_pack(&st[2], &st[3]);
        let (p2, q2) = moe_pack(&st[4], &st[5]);
        let (p1, p3, p2) = (moe_pack_mx(&p1), moe_pack_mx(&p3), moe_pack_mx(&p2));
        let s2 = moe_s2_on();
        let (c1, c3, c2) = if s2 { (moe_scales_s2(&q1).0, moe_scales_s2(&q3).0, moe_scales_s2(&q2).0) } else { (q1, q3, q2) };
        let w = [&p1, &c1, &p3, &c3, &p2, &c2];
        let mut line = format!("[ds41-kernel-test] w64 routed experts (layer {layer}, s2 {s2}):");
        for r in ms {
            let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
            // few distinct experts (verify rows of a few sequences share many) and uniform ones
            let (_, idx) = Tensor::rand([r, if r % 16 == 0 { 48 } else { 384 }], (Kind::Float, dev)).topk(6, -1, true, true);
            let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
            let add = Tensor::randn([r, 5120], (Kind::Float, dev));
            let a = moe_mx(&x, &idx, &rw, w, Some(&add));
            let c8 = Tensor::cat(&(0..r).step_by(8).map(|o| { let n = 8.min(r - o); moe_mx(&x.narrow(0, o, n), &idx.narrow(0, o, n), &rw.narrow(0, o, n), w, Some(&add.narrow(0, o, n))) }).collect::<Vec<_>>(), 0);
            let c1 = Tensor::cat(&(0..r).map(|o| moe_mx(&x.narrow(0, o, 1), &idx.narrow(0, o, 1), &rw.narrow(0, o, 1), w, Some(&add.narrow(0, o, 1)))).collect::<Vec<_>>(), 0);
            let par = moe_mx_par(&x, || (idx.shallow_clone(), rw.shallow_clone()), w, || add.shallow_clone());
            let bits = |t: &Tensor| t.view_dtype(Kind::Int);
            let same = bits(&a).equal(&bits(&c8)) && bits(&a).equal(&bits(&c1)) && bits(&a).equal(&bits(&par));
            if !same { bad += 1; }
            let us = time(&|| moe_mx(&x, &idx, &rw, w, Some(&add)));
            line += &format!(" R={r} {us:.1} us{};", if same { " bitwise (8-row, 1-row, parallel branch)" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    // wo_a: grouped-GEMV chunks of grouped_max_rows() (Model DS41_INV_WOA)
    {
        let (g, rpg, k) = (3i64, 1024i64, 4096i64);
        let q = (Tensor::randn([g * rpg, k], (Kind::Float, dev)) * 0.05).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8);
        let sc = Tensor::randint_low(118, 126, [g * rpg / 32, k / 32], (Kind::Uint8, dev));
        let gm = grouped_max_rows();
        let mut line = format!("[ds41-kernel-test] w64 wo_a grouped GEMV [{}x{k}] x {g} groups:", g * rpg);
        for m in ms {
            let x = (Tensor::randn([m, g * k], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let a = chunks(&x, gm, &|t| fp8_gemv_grouped(t, &q, &sc, rpg));
            let same = a.equal(&chunks(&x, 8, &|t| fp8_gemv_grouped(t, &q, &sc, rpg))) && a.equal(&chunks(&x, 1, &|t| fp8_gemv_grouped(t, &q, &sc, rpg)));
            if !same { bad += 1; }
            line += &format!(" m={m}{};", if same { " bitwise" } else { " DIFFERENT" });
        }
        eprintln!("{line}");
    }
    eprintln!("[ds41-kernel-test] w64: {bad} mismatching cases");
    assert_eq!(bad, 0, "w64: a 33..64-row path differs from the single-stream sized calls");
}

/// ds41-kernel-test (DS41_KT_ONLY=s2): the routed experts with 2-bit coded scales (DS41_MX_S2) against the raw scales,
/// real weights (layer `DS41_KT_LAYER`, default 3, TP3 rank 0 slice), every kernel path by row count: bitwise; then the
/// same with a few tiles forced raw (scales spanning > 3); then cold timing of both formats at decode row counts.
fn s2_test(ck: &super::load::Checkpoint, dev: crate::rtorch::Device) {
    let layer = std::env::var("DS41_KT_LAYER").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(3);
    let (i0, il) = (0i64, 768i64);
    let f = format!("layers.{layer}.ffn.experts");
    let mut st: Vec<Vec<Tensor>> = (0..6).map(|_| Vec::new()).collect();
    for e in 0..384 {
        st[0].push(ck.rows(&format!("{f}.{e}.w1.weight"), i0, il, Kind::Uint8));
        st[1].push(ck.rows(&format!("{f}.{e}.w1.scale"), i0, il, Kind::Uint8));
        st[2].push(ck.rows(&format!("{f}.{e}.w3.weight"), i0, il, Kind::Uint8));
        st[3].push(ck.rows(&format!("{f}.{e}.w3.scale"), i0, il, Kind::Uint8));
        st[4].push(ck.cols(&format!("{f}.{e}.w2.weight"), i0 / 2, il / 2, Kind::Uint8));
        st[5].push(ck.cols(&format!("{f}.{e}.w2.scale"), i0 / 32, il / 32, Kind::Uint8));
    }
    let st: Vec<Tensor> = st.iter().map(|v| Tensor::stack(v, 0)).collect();
    let (p1, q1) = moe_pack(&st[0], &st[1]);
    let (p3, q3) = moe_pack(&st[2], &st[3]);
    let (p2, q2) = moe_pack(&st[4], &st[5]);
    let (p1, p3, p2) = (moe_pack_mx(&p1), moe_pack_mx(&p3), moe_pack_mx(&p2));
    let run = |qs: [&Tensor; 3], cs: [&Tensor; 3], tag: &str| {
        let mut bad = 0;
        for r in [1i64, 2, 3, 4, 6, 8, 16, 40, 64, 65, 300, 2048, 4096, 8192] {
            let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
            let (_, idx) = Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true);
            let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
            moe_s2_set(false);
            let a = moe_mx(&x, &idx, &rw, [&p1, qs[0], &p3, qs[1], &p2, qs[2]], None);
            moe_s2_set(true);
            let b = moe_mx(&x, &idx, &rw, [&p1, cs[0], &p3, cs[1], &p2, cs[2]], None);
            moe_s2_set(false);
            let same = a.view_dtype(Kind::Int).equal(&b.view_dtype(Kind::Int));
            if !same { bad += 1; }
            eprintln!("[ds41-kernel-test] s2 {tag} R={r}: {}", if same { "bitwise equal" } else { "DIFFERENT" });
        }
        bad
    };
    let (c1, n1, t1) = moe_scales_s2(&q1);
    let (c3, n3, t3) = moe_scales_s2(&q3);
    let (c2, n2, t2) = moe_scales_s2(&q2);
    eprintln!("[ds41-kernel-test] s2 layer {layer}: scales {:.1} -> {:.1} MB; raw tiles w1 {n1}/{t1} w3 {n3}/{t3} w2 {n2}/{t2}",
              (q1.numel() + q3.numel() + q2.numel()) as f64 / 1e6, (c1.numel() + c3.numel() + c2.numel()) as f64 / 1e6);
    let mut bad = run([&q1, &q3, &q2], [&c1, &c3, &c2], "real");
    // force raw tiles: every 7th tile of w1 / every 5th of w2 gets one scale +5 (still a valid E8M0 near the others)
    let bump = |q: &Tensor, every: i64| {
        let (e, rows, nb) = (q.size()[0], q.size()[1], q.size()[2]);
        let v = q.view([e * rows / 8, nb / 4, 8, 4]).copy();
        let _ = v.slice(0, 0, e * rows / 8, every).select(1, 0).select(1, 3).select(1, 2).g_add_scalar_(5);
        v.view([e, rows, nb])
    };
    let (b1, b2) = (bump(&q1, 7), bump(&q2, 5));
    let (d1, m1, _) = moe_scales_s2(&b1);
    let (d2, m2, _) = moe_scales_s2(&b2);
    eprintln!("[ds41-kernel-test] s2 forced raw tiles: w1 {m1}, w2 {m2}");
    bad += run([&b1, &q3, &b2], [&d1, &c3, &d2], "forced-raw");
    assert_eq!(bad, 0, "2-bit expert scales differ from the raw scales");
    // cold timing (random experts of 384 per call, 64 index sets), interleaved
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..5 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..200 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 200.0 };
    for r in [1i64, 2, 4, 8, 16] {
        let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let ids: Vec<Tensor> = (0..64).map(|_| Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true).1).collect();
        let rw = Tensor::full([r, 6], 0.2, (Kind::Float, dev));
        let mut tr = Vec::new(); let mut tc = Vec::new();
        for _ in 0..3 {
            let it = std::cell::Cell::new(0usize);
            moe_s2_set(false);
            tr.push(time(&|| { let i = it.get(); it.set(i + 1); moe_mx(&x, &ids[i % 64], &rw, [&p1, &q1, &p3, &q3, &p2, &q2], None) }));
            moe_s2_set(true);
            tc.push(time(&|| { let i = it.get(); it.set(i + 1); moe_mx(&x, &ids[i % 64], &rw, [&p1, &c1, &p3, &c3, &p2, &c2], None) }));
            moe_s2_set(false);
        }
        tr.sort_by(|a, b| a.partial_cmp(b).unwrap()); tc.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("[ds41-kernel-test] s2 timing R={r}: raw {:.1} us, 2-bit {:.1} us (medians of 3 x 200 calls)", tr[1], tc[1]);
    }
}

/// ds41-kernel-test (DS41_KT_ONLY=rs): rejection-sampling verification (spec::rs_tokens) on a small vocabulary: target
/// and draft logits fixed, for N trials (seeds) the draft samples its chain from q (Markov-free here: q per row fixed)
/// with the draft keys, the verdict decides; the first emitted token must be distributed as p0 = softmax(lg0 / T), the
/// second (given the first was an accepted draft) as p1, and the acceptance rate of draft 1 must be sum min(p, q).
/// Chi-square against p with the bins' counts; DS41_RS_N trials (100000).
fn rs_test(dev: crate::rtorch::Device) {
    let n_tr = std::env::var("DS41_RS_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(100000);
    let v = 48i64;
    for &(temp, spread) in &[(1.0f32, 2.0f64), (0.7, 1.0), (1.0, 4.0)] {
        crate::rtorch::manual_seed(11);
        let lg = (Tensor::randn([3, v], (Kind::Float, dev)) * spread).to_kind(Kind::Float);       // target rows 0, 1 (+ bonus 2)
        let q = (&lg.narrow(0, 0, 2) + Tensor::randn([2, v], (Kind::Float, dev)) * spread * 0.8).to_kind(Kind::Float);   // drafts' logits
        let p = (&lg / temp as f64).softmax(-1, Kind::Double);
        let qd = (&q / temp as f64).softmax(-1, Kind::Double);
        let ph: Vec<f64> = Vec::<f64>::try_from(p.to_device(crate::rtorch::Device::Cpu).view(-1)).unwrap();
        let tv_acc: f64 = f64::try_from((p.narrow(0, 0, 1).minimum(&qd.narrow(0, 0, 1))).sum(Kind::Double)).unwrap();
        let mut c0 = vec![0usize; v as usize];
        let mut c1 = vec![0usize; v as usize];
        let (mut acc1, mut n1) = (0usize, 0usize);
        let p0 = 1000i64;
        for t in 0..n_tr {
            let seed = 0x5eed_0000 + t as u64;
            let ds = super::spec::rs_draft_seed(seed, temp, p0);
            let d1 = super::serve::sample(&q.narrow(0, 0, 1), temp, ds, p0 + 1);
            let d2 = super::serve::sample(&q.narrow(0, 1, 1), temp, ds, p0 + 2);
            let ys = super::spec::rs_tokens(&lg, &q, &[d1, d2], temp, seed, p0);
            c0[ys[0] as usize] += 1;
            if ys[0] == d1 { acc1 += 1; c1[ys[1] as usize] += 1; n1 += 1; }
        }
        // chi-square with the bins of expected count < 5 pooled into one: (statistic, degrees of freedom)
        let chi = |c: &[usize], row: usize, n: usize| -> (f64, usize) {
            let (mut x, mut bins, mut pe, mut pc) = (0.0, 0usize, 0.0, 0usize);
            for i in 0..v as usize {
                let e = ph[row * v as usize + i] * n as f64;
                if e < 5.0 { pe += e; pc += c[i]; continue; }
                x += (c[i] as f64 - e).powi(2) / e; bins += 1;
            }
            if pe > 0.0 { x += (pc as f64 - pe).powi(2) / pe; bins += 1; }
            (x, bins - 1)
        };
        let ((x0, f0), (x1, f1)) = (chi(&c0, 0, n_tr), chi(&c1, 1, n1));
        // limit: dof + 5 sd (sd = sqrt(2 dof)), p ~ 1e-5
        let lim = |f: usize| f as f64 + 5.0 * (2.0 * f as f64).sqrt();
        eprintln!("[ds41-kernel-test] rs T={temp} spread {spread}: {n_tr} trials, first token chi2 {x0:.1} ({f0} dof), second (after an accepted first, n={n1}) chi2 {x1:.1} ({f1} dof); acceptance {:.4} vs sum min(p, q) {tv_acc:.4}",
                  acc1 as f64 / n_tr as f64);
        assert!(x0 < lim(f0) && x1 < lim(f1), "rejection sampling: emitted tokens not distributed as p");
    }
}

pub fn test(ckpt: &std::path::Path) {
    use super::load::{dequant_fp8, dequant_mxfp4, fp4_table, Checkpoint};
    let _g = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    let ck = Checkpoint::open(ckpt, dev);
    gemv_mx_init();
    crate::rtorch::manual_seed(7);
    // the clamped sublayer norm variants against the original row kernel (DS41_KT_ONLY=clp: only this)
    {
        extern "C" { fn ds41_rms_clp_selftest(rows: i32, n: i32, k: i32, minc: i32, out: *mut i64) -> i32; }
        for (rows, k, minc) in [(1, 3, 1), (2, 3, 1), (3, 3, 2), (4, 3, 2), (8, 3, 1), (16, 4, 2), (5, 2, 1)] {
            let mut o = [0i64; 5];
            assert_eq!(unsafe { ds41_rms_clp_selftest(rows, 5120, k, minc, o.as_mut_ptr()) }, 0);
            eprintln!("[ds41-kernel-test] clamp norm rows={rows} k={k} min={minc}: mismatches clp1 {} clp2 {} cl2 {} counts {} (triggers {})", o[0], o[1], o[2], o[3], o[4]);
        }
        if std::env::var("DS41_KT_ONLY").as_deref() == Ok("clp") { return; }
        if std::env::var("DS41_KT_ONLY").as_deref() == Ok("mx") { mx_table(dev); return; }
    }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("s2") { s2_test(&ck, dev); return; }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("rs") { rs_test(dev); return; }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("mx4") {
        gemv_mx_init();
        let lut: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        // 1. Accuracy vs exact dequantized E2M1 + act_quant FP32 reference, plus row-invariance across m=1..32
        let (n, k) = (256i64, 512i64);
        let w_bf16 = (Tensor::randn([n, k], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let (wp, sp) = quant_mxfp4_dense_bf16(&w_bf16);
        // Unpack packed MXFP4 on CPU to verify exact MMA math
        let wph: Vec<u8> = Vec::<u8>::try_from(wp.to_device(crate::rtorch::Device::Cpu)).unwrap();
        let sph: Vec<u8> = Vec::<u8>::try_from(sp.to_device(crate::rtorch::Device::Cpu)).unwrap();
        let ns = (k / 128) as usize;
        let mut wf = vec![0f32; (n * k) as usize];
        for tile in 0..(n / 8) as usize {
            for s in 0..ns {
                let bi = tile * ns + s;
                for g in 0..8 {
                    let r = tile * 8 + g;
                    for b in 0..4 {
                        let sb = sph[bi * 32 + g * 4 + b];
                        let sc = if sb == 0 { 0.0 } else { f32::from_bits((sb as u32) << 23) };
                        for q in 0..4 {
                            let off = bi * 512 + (g * 4 + q) * 16 + b * 4;
                            for t in 0..4 {
                                let byte = wph[off + t];
                                let k_idx = s * 128 + b * 32 + q * 8 + 2 * t;
                                wf[r * k as usize + k_idx] = lut[(byte & 0xF) as usize] * sc;
                                wf[r * k as usize + k_idx + 1] = lut[(byte >> 4) as usize] * sc;
                            }
                        }
                    }
                }
            }
        }
        let w_ref = Tensor::from_slice(&wf).view([n, k]).to_device(dev);
        let x32 = (Tensor::randn([32, k], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let x_aq = act_quant(&x32).to_kind(Kind::Float);
        let y_ref = x_aq.matmul(&w_ref.tr());
        let y1_row0 = mxfp4_gemv_mx(&x32.narrow(0, 0, 1), &wp, &sp, n, k);
        let mut inv_bad = 0;
        for &m in &[1i64, 5, 16, 20, 32] {
            let y = mxfp4_gemv_mx(&x32.narrow(0, 0, m), &wp, &sp, n, k);
            let err = (&y - y_ref.narrow(0, 0, m)).abs().max().double_value(&[]);
            let inv = (y.narrow(0, 0, 1) - &y1_row0).abs().max().double_value(&[]);
            if inv != 0.0 { inv_bad += 1; }
            eprintln!("[ds41-kernel-test] mx4 [{n}x{k}] m={m:2}: max_err={err:.2e} row0_inv={inv:.2e}");
            assert!(err < 1e-3, "mx4 accuracy failed: {err}");
        }
        assert_eq!(inv_bad, 0, "mx4 row-invariance failed");
        // 2. Speed vs fp8_gemv_mx on draft_head shape [52096, 5376], m=5
        let (hn, hk) = (52096i64, 5376i64);
        let hw = Tensor::randn([hn, hk], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let (hwp, hsp) = quant_mxfp4_dense_bf16(&hw);
        let h8 = super::model::quant_fp8_blocks(&hw);
        let hx = Tensor::randn([5, hk], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let bench = |f: &dyn Fn() -> Tensor| {
            for _ in 0..3 { let _ = f(); }
            crate::rtorch::Cuda::synchronize(0);
            let t0 = std::time::Instant::now();
            for _ in 0..20 { let _ = f(); }
            crate::rtorch::Cuda::synchronize(0);
            t0.elapsed().as_secs_f64() * 1e6 / 20.0
        };
        let us8 = bench(&|| fp8_gemv_mx(&hx, &h8.w, &h8.s));
        let us4 = bench(&|| mxfp4_gemv_mx(&hx, &hwp, &hsp, hn, hk));
        let y8 = fp8_gemv_mx(&hx, &h8.w, &h8.s);
        let y4 = mxfp4_gemv_mx(&hx, &hwp, &hsp, hn, hk);
        let agree = y8.argmax(-1, false).eq_tensor(&y4.argmax(-1, false)).sum(Kind::Int64).int64_value(&[]);
        eprintln!("[ds41-kernel-test] mx4 draft_head [{hn}x{hk}] m=5: fp8={us8:.1} us vs mxfp4={us4:.1} us ({:.2}x, saved {:.1} us), random_top1={agree}/5", us8 / us4, us8 - us4);
        // 3. Markov MXFP4 [43136, 256]: exactness vs dequantized reference + speed vs C12
        let mn = 43136i64;
        let mw = (Tensor::randn([mn, 256], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let (mwq, mws) = markov_fp4_quant(&mw);
        let wqh: Vec<u8> = Vec::<u8>::try_from(mwq.view([-1]).to_device(crate::rtorch::Device::Cpu)).unwrap();
        let wsh: Vec<u8> = Vec::<u8>::try_from(mws.view([-1]).to_device(crate::rtorch::Device::Cpu)).unwrap();
        let mut mwf = vec![0f32; (mn * 256) as usize];
        for r in 0..mn as usize {
            for g in 0..8 {
                let se = wsh[r * 8 + g];
                let sc = if se == 0 { 0.0 } else { f32::from_bits((se as u32) << 23) };
                for j in 0..16 {
                    let b = wqh[r * 128 + g * 16 + j];
                    mwf[r * 256 + g * 32 + 2 * j] = lut[(b & 0xf) as usize] * sc;
                    mwf[r * 256 + g * 32 + 2 * j + 1] = lut[(b >> 4) as usize] * sc;
                }
            }
        }
        let mw_ref = Tensor::from_slice(&mwf).view([mn, 256]).to_device(dev);
        let mx = (Tensor::randn([3, 256], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let mlog = Tensor::randn([5, mn], (Kind::Float, dev));
        let temps = Tensor::zeros([3], (Kind::Float, dev));
        let keys = Tensor::zeros([3], (Kind::Int64, dev));
        let pkt = Tensor::empty([1, 1, 2], (Kind::Float, dev));
        assert!(markov_fp4_argmax(&mx.narrow(0, 0, 1), &mwq, &mws, &mlog, 5, 2, 0, &temps.narrow(0, 0, 1), &keys.narrow(0, 0, 1), &pkt, 1, 0));
        let ref_scores = mlog.narrow(0, 2, 1) + mx.narrow(0, 0, 1).to_kind(Kind::Float).matmul(&mw_ref.tr());
        let ref_id = ref_scores.argmax(-1, false).int64_value(&[0]);
        let got_id = pkt.double_value(&[0, 0, 1]) as i64;
        assert_eq!(got_id, ref_id, "markov_fp4_argmax mismatch: got {got_id} vs ref {ref_id}");
        let pkt2 = Tensor::empty([1, 3, 4], (Kind::Float, dev));
        assert!(markov_fp4_top2(&mx, &mwq, &mws, &mlog, 5, 2, 1, 0, &temps, &keys, &pkt2, 1, 0));
        let (t1, t2, _) = choose_top2(&pkt2);
        for rr in 0..3i64 {
            let sc = mlog.narrow(0, 2, 1) + mx.narrow(0, rr, 1).to_kind(Kind::Float).matmul(&mw_ref.tr());
            let (_, top2) = sc.topk(2, -1, true, true);
            assert_eq!(t1.int64_value(&[rr]), top2.int64_value(&[0, 0]), "markov_fp4_top2 r={rr} top1");
            assert_eq!(t2.int64_value(&[rr]), top2.int64_value(&[0, 1]), "markov_fp4_top2 r={rr} top2");
        }
        let _ = c12_register(&mw);
        let us_c12 = bench(&|| { let _ = c12_markov_argmax(&mx.narrow(0, 0, 1), &mw, &mlog, 5, 2, 0, &temps.narrow(0, 0, 1), &keys.narrow(0, 0, 1), &pkt, 1, 0); pkt.shallow_clone() });
        let us_fp4 = bench(&|| { let _ = markov_fp4_argmax(&mx.narrow(0, 0, 1), &mwq, &mws, &mlog, 5, 2, 0, &temps.narrow(0, 0, 1), &keys.narrow(0, 0, 1), &pkt, 1, 0); pkt.shallow_clone() });
        eprintln!("[ds41-kernel-test] mk4 markov_head [{mn}x256] m=1: c12={us_c12:.1} us vs mxfp4={us_fp4:.1} us ({:.2}x, saved {:.1} us/step, {:.1} us/5-step round)", us_c12 / us_fp4, us_c12 - us_fp4, 5.0 * (us_c12 - us_fp4));
        return;
    }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("topk") {
        // topk_idx: the multi-CTA path for few long rows (tkw) against the one-CTA-per-row kernel, bitwise: heavy ties
        // (scores on a coarse grid), -inf runs (candidate layers), rows with lens < Tc, odd widths
        extern "C" { fn ds41_topk_wide_force(v: i32); }
        let mut bad = 0;
        for &tc in &[32768i64, 49152, 65536, 98304, 262147, 1048576] {
            for &t in &[1i64, 6] {
                for &(k, grid) in &[(512i64, 4.0f64), (2048, 16.0), (512, 1024.0)] {
                    let mut sc = (Tensor::randn([t, tc], (Kind::Float, dev)) * grid).round() / grid;
                    if grid > 100.0 { sc = sc.masked_fill(&Tensor::rand([t, tc], (Kind::Float, dev)).gt(16384.0 / tc as f64), f64::NEG_INFINITY); }
                    let sc = sc.to_kind(Kind::BFloat16);
                    let pos = Tensor::randint_low(tc / 2, tc, [t], (Kind::Int64, dev));
                    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
                        let t0 = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t0.elapsed().as_secs_f64() * 1e6 / 20.0 };
                    unsafe { ds41_topk_wide_force(0) };
                    let a = topk_idx(&sc, &pos, 1, k, 7);
                    let ta = time(&|| topk_idx(&sc, &pos, 1, k, 7));
                    unsafe { ds41_topk_wide_force(1) };
                    let b = topk_idx(&sc, &pos, 1, k, 7);
                    let tb = time(&|| topk_idx(&sc, &pos, 1, k, 7));
                    let same = a.equal(&b);
                    if !same { bad += 1; }
                    eprintln!("[ds41-kernel-test] topk_idx Tc={tc} T={t} k={k} grid={grid}: row {ta:.1}us wide {tb:.1}us{}", if same { "" } else { " DIFF" });
                }
            }
        }
        unsafe { ds41_topk_wide_force(-1) };
        // the tiled indexer score kernel from 2 rows (DS41_INDEX_TILED_MIN) against the per-row kernel
        extern "C" { fn ds41_index_tiled_min_force(v: i32); }
        for &tc in &[8192i64, 16384, 32768, 65536, 131072, 524288] {
            for &t in &[1i64, 2, 3, 5, 7] {
                let q = (Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
                let kk = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
                let w = Tensor::randn([t, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let pos = Tensor::randint_low(tc / 2, tc, [t], (Kind::Int64, dev));
                let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
                    let t0 = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t0.elapsed().as_secs_f64() * 1e6 / 20.0 };
                unsafe { ds41_index_tiled_min_force(99) };
                let a = index_score(&q, &kk, &w, &pos, 1);
                let ta = time(&|| index_score(&q, &kk, &w, &pos, 1));
                unsafe { ds41_index_tiled_min_force(1) };
                let b = index_score(&q, &kk, &w, &pos, 1);
                let tb = time(&|| index_score(&q, &kk, &w, &pos, 1));
                let same = a.equal(&b);
                if !same { bad += 1; }
                eprintln!("[ds41-kernel-test] index_score Tc={tc} T={t}: per-row {ta:.1}us tiled {tb:.1}us{}", if same { "" } else { " DIFF" });
            }
        }
        unsafe { ds41_index_tiled_min_force(0) };
        eprintln!("[ds41-kernel-test] topk / tiled: {}", if bad == 0 { "ALL IDENTICAL".to_string() } else { format!("{bad} DIFF") });
        return;
    }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("idx") {
        // the per-row indexer score kernel: key groups per CTA (DS41_INDEX_KT read once per process: here the launches
        // through ds41_index_score_kt_force) and candidate tiles, bitwise against KT = 1 + mask, at real long-context shapes
        extern "C" { fn ds41_index_score_kt_force(kt: i32); }
        for &tc in &[8192i64, 32768, 131072] {
            for &t in &[1i64, 4] {
                let q = (Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
                let k = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
                let w = Tensor::randn([t, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let pos = Tensor::full([t], tc * 4 - 1, (Kind::Int64, dev));
                let cand = Tensor::rand([t, tc / 8], (Kind::Float, dev)).lt((16384.0 / tc as f64).min(1.0)).repeat_interleave_self_int(8, 1, None);
                let time = |f: &dyn Fn() -> Tensor| { for _ in 0..5 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
                    let t0 = std::time::Instant::now(); for _ in 0..50 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t0.elapsed().as_secs_f64() * 1e6 / 50.0 };
                unsafe { ds41_index_score_kt_force(1) };
                let base = index_score(&q, &k, &w, &pos, 4);
                let masked = base.masked_fill(&cand.logical_not(), f64::NEG_INFINITY);
                let mut line = format!("Tc={tc} T={t}:");
                for kt in [1, 2, 4, 8] {
                    unsafe { ds41_index_score_kt_force(kt) };
                    let same = index_score(&q, &k, &w, &pos, 4).equal(&base);
                    line += &format!(" kt{kt} {:.1}us{}", time(&|| index_score(&q, &k, &w, &pos, 4)), if same { "" } else { " DIFF" });
                }
                for kt in [2, 4] {
                    unsafe { ds41_index_score_kt_force(kt) };
                    let same = index_score_cand(&q, &k, &w, &pos, 4, &cand).unwrap().equal(&masked);
                    line += &format!(" cand-kt{kt} {:.1}us{}", time(&|| index_score_cand(&q, &k, &w, &pos, 4, &cand).unwrap()), if same { "" } else { " DIFF" });
                }
                eprintln!("[ds41-kernel-test] index_score {line}");
            }
        }
        return;
    }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("w32") { w32_test(&ck, dev); return; }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("w64") { w64_test(&ck, dev); return; }
    if std::env::var("DS41_KT_ONLY").as_deref() == Ok("c12") {
        // the C12 coding: 9..16 rows in one call are bitwise the 8-row calls (head slice and a router-sized weight)
        {
            let wr = ck.get("layers.10.ffn.gate.weight", Kind::BFloat16).contiguous();
            for (name, ww) in [("head", ck.get("head.weight", Kind::BFloat16).narrow(0, 0, 43136).contiguous()), ("router", wr)] {
                assert!(c12_register(&ww) > 0, "c12_register {name}");
                for m in 9i64..=16 {
                    let x = (Tensor::randn([m, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
                    let one = bf16_gemv(&x, &ww);
                    let two = Tensor::cat(&[bf16_gemv(&x.narrow(0, 0, 8), &ww), bf16_gemv(&x.narrow(0, 8, m - 8), &ww)], 0);
                    let same = one.equal(&two);
                    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..5 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
                        let t0 = std::time::Instant::now(); for _ in 0..50 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t0.elapsed().as_secs_f64() * 1e6 / 50.0 };
                    let (u1, u2) = (time(&|| bf16_gemv(&x, &ww)), time(&|| { let _ = bf16_gemv(&x.narrow(0, 0, 8), &ww); bf16_gemv(&x.narrow(0, 8, m - 8), &ww) }));
                    eprintln!("[ds41-kernel-test] c12 {name} m={m}: one call {u1:.1} us, 8 + {} rows {u2:.1} us (bitwise: {same})", m - 8);
                    assert!(same, "c12 16-row GEMV differs from the 8-row calls");
                }
            }
        }
        return;
    }
    // act_quant
    let x = Tensor::randn([8, 5120], (Kind::Float, dev)) * 3.0;
    let a = act_quant(&x.to_kind(Kind::BFloat16));
    let b = super::ops::act_quant(&x.to_kind(Kind::BFloat16), 32);
    assert!(a.equal(&b), "act_quant differs from ops::act_quant");
    eprintln!("[ds41-kernel-test] act_quant bitwise == ops::act_quant");
    // requant_fp8 == act_quant_fp8 of engram::dequant (the BF16 rows the prefill GEMM used to quantize): random E4M3 bytes
    // (no NaN) under every scale byte 0..=254, then real engram table rows when the checkpoint has them
    {
        let check = |name: &str, wq: &Tensor, ws: &Tensor| {
            let (q1, s1) = requant_fp8(wq, ws);
            let (q2, s2) = act_quant_fp8(&super::engram::dequant(wq, ws));
            let (dq, ds) = (q1.ne_tensor(&q2).sum(Kind::Int64).int64_value(&[]), s1.ne_tensor(&s2).sum(Kind::Int64).int64_value(&[]));
            eprintln!("[ds41-kernel-test] requant_fp8 {name}: {dq} byte / {ds} scale mismatches of {} / {}", q1.numel(), s1.numel());
            assert!(dq == 0 && ds == 0, "requant_fp8 differs ({name})");
        };
        let r = 255 * 8;
        let wq = Tensor::randint(0x7f, [r, 256], (Kind::Int64, dev));
        let wq = (&wq + Tensor::randint(2, [r, 256], (Kind::Int64, dev)) * 128).to_kind(Kind::Uint8);   // sign bit
        let ws = (Tensor::arange(r * 8, (Kind::Int64, dev)).remainder(255)).to_kind(Kind::Uint8).view([r, 8]);
        check("random, scales 0..=254", &wq, &ws);
        if ck.has("layers.1.engram.embed.weight") {
            let (wb, sb) = (ck.bytes("layers.1.engram.embed.weight"), ck.bytes("layers.1.engram.embed.scale"));
            let rows: Vec<i64> = (0..65536i64).map(|i| (i * 5_860_103) % (wb.len() as i64 / 256)).collect();
            let (w, s) = super::engram::gather(wb, sb, &rows, 256);
            let up = |b: &Vec<u8>| Tensor::from_slice(b).to_device(dev);
            check("engram layer 1, 65536 rows", &up(&w).view([65536, 256]), &up(&s).view([65536, 8]));
        }
    }
    // hc_mix as GEMV side jobs (hc_mix_jobs) == hc_mix, and the GEMVs' own results unchanged, for 1..=16 rows
    {
        let (k, n) = (5120i64, 1792i64);
        let w = (Tensor::randint(0x7e, [n, k], (Kind::Int64, dev)) + Tensor::randint(2, [n, k], (Kind::Int64, dev)) * 128).to_kind(Kind::Uint8);
        let ws = (Tensor::randint(6, [n / 32, k / 32], (Kind::Int64, dev)) + 124).to_kind(Kind::Uint8);
        for t in 1..=16i64 {
            let h = (Tensor::randn([t, 4, 5120], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
            let f = Tensor::randn([24, 4 * 5120], (Kind::Float, dev)) * 0.01;
            let (sc, bs) = (Tensor::randn([3], (Kind::Float, dev)), Tensor::randn([24], (Kind::Float, dev)));
            let x = Tensor::randn([t, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let r = hc_mix(&h, &f, &sc, &bs, 1e-6, 1e-6, 20);
            let (y1, y2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
            let j = hc_mix_jobs(&h, &f, &sc, &bs, 1e-6, 1e-6, 20).expect("hc_mix_jobs path");
            let (z1, z2) = (fp8_gemv_mx(&x, &w, &ws), fp8_gemv_mx_bf16(&x, &w, &ws));
            assert!(hc_jobs_done());
            let same = r.0.equal(&j.0) && r.1.equal(&j.1) && r.2.equal(&j.2) && y1.equal(&z1) && y2.equal(&z2);
            assert!(same, "hc_mix_jobs differs from hc_mix at {t} rows");
        }
        eprintln!("[ds41-kernel-test] hc_mix_jobs (GEMV side jobs) bitwise == hc_mix, GEMV results unchanged, rows 1..=16");
    }
    let report = |name: &str, fast: &Tensor, refv: &Tensor| {
        let rel = ((fast - refv).abs().max().double_value(&[])) / refv.abs().max().double_value(&[]).max(1e-30);
        eprintln!("[ds41-kernel-test] {name}: max |diff| / max |ref| = {rel:.2e}");
        assert!(rel < 1e-5, "{name} differs");
    };
    let time = |f: &dyn Fn() -> Tensor| { for _ in 0..3 { let _ = f(); } crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now(); for _ in 0..20 { let _ = f(); } crate::rtorch::Cuda::synchronize(0); t.elapsed().as_secs_f64() * 1e6 / 20.0 };
    // FP8: attention wq_b [32768, 1280] and wo_b [5120, 8192]
    for name in ["layers.3.attn.wq_b", "layers.3.attn.wo_b", "layers.3.ffn.shared_experts.w1"] {
        let w = ck.get(&format!("{name}.weight"), Kind::Uint8);
        let s = ck.get(&format!("{name}.scale"), Kind::Uint8);
        let wd = dequant_fp8(&w.view_dtype(Kind::Float8e4m3fn), &s).to_kind(Kind::Float);
        let (n, k) = (w.size()[0], w.size()[1]);
        for m in [1i64, 2, 3, 4, 8] {
            let xq = super::ops::act_quant(&(Tensor::randn([m, k], (Kind::Float, dev))).to_kind(Kind::BFloat16), 32);
            let fast = fp8_gemv(&xq, &w, &s);
            let refv = xq.to_kind(Kind::Float).matmul(&wd.tr());
            report(&format!("fp8 {name} m={m}"), &fast, &refv);
        }
        let xq = super::ops::act_quant(&Tensor::randn([1, k], (Kind::Float, dev)).to_kind(Kind::BFloat16), 32);
        let us = time(&|| fp8_gemv(&xq, &w, &s));
        eprintln!("[ds41-kernel-test] fp8 {name} [{n}x{k}] m=1: {us:.1} us, {:.0} GB/s", (n * k) as f64 / us / 1e3);
        if name.ends_with("wq_b") {
            // every (n, k) the ranks use: a row's result must not depend on the other rows
            for n2 in [512i64, 1024, 1536, 1792, 2048, 3072, 4096, 5120, 8192, 8536, 12288, 25600] {
                for k2 in [512i64, 768, 1024, 1280, 2048, 3072, 4096, 5120, 6144, 15360] {
                    let w2 = Tensor::randint(120, [n2, k2], (Kind::Uint8, dev));
                    let s2 = Tensor::randint_low(100, 130, [(n2 + 31) / 32, k2 / 32], (Kind::Uint8, dev));
                    let x1 = Tensor::randn([1, k2], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                    let r1 = fp8_gemv_mx(&x1, &w2, &s2);
                    for m in [2i64, 5] {
                        let xm = x1.expand([m, k2], false).contiguous();
                        let d = (fp8_gemv_mx(&xm, &w2, &s2).narrow(0, 0, 1) - &r1).abs().max().double_value(&[]);
                        if d != 0.0 { eprintln!("[ds41-kernel-test] fp8_gemv_mx [{n2} x {k2}] m={m}: row 0 differs from m=1 by {d:.2e}"); }
                    }
                }
            }
        }
        let x16 = Tensor::randn([16, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let row0 = fp8_gemv_mx(&x16.narrow(0, 0, 1), &w, &s);
        for m in [2i64, 3, 16] {
            let d = (fp8_gemv_mx(&x16.narrow(0, 0, m), &w, &s).narrow(0, 0, 1) - &row0).abs().max().double_value(&[]);
            eprintln!("[ds41-kernel-test] fp8_gemv_mx {name}: row 0 at m={m} vs m=1 max |diff| {d:.2e}");
            assert!(d == 0.0, "fp8_gemv_mx: a row's result depends on m");
        }
        for m in [1i64, 3, 16] {
            let x = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let xq = super::ops::act_quant(&x, 32);
            report(&format!("fp8_gemv_mx {name} m={m}"), &fp8_gemv_mx(&x, &w, &s), &xq.to_kind(Kind::Float).matmul(&wd.tr()));
        }
        for m in [9i64, 100, 2048, 8192] {
            let x = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let xq = super::ops::act_quant(&x, 32);
            let fx = fp8_gemm_mx(&x, &w, &s);
            report(&format!("fp8_gemm_mx {name} m={m}"), &fx, &xq.to_kind(Kind::Float).matmul(&wd.tr()));
            let ux = time(&|| fp8_gemm_mx(&x, &w, &s));
            eprintln!("[ds41-kernel-test] fp8_gemm_mx {name} m={m}: {ux:.1} us ({:.1} TFLOPS)", (2 * m * n * k) as f64 / ux / 1e6);
            let fast = fp8_mm(&xq, &w, &s);
            let refv = xq.to_kind(Kind::Float).matmul(&wd.tr());
            report(&format!("fp8_mm {name} m={m}"), &fast, &refv);
            let us = time(&|| fp8_mm(&xq, &w, &s));
            let us0 = time(&|| xq.matmul(&dequant_fp8(&w.view_dtype(Kind::Float8e4m3fn), &s).tr()));
            eprintln!("[ds41-kernel-test] fp8_mm {name} m={m}: {us:.1} us ({:.1} TFLOPS); v0 dequant + cuBLAS {us0:.1} us", (2 * m * n * k) as f64 / us / 1e6);
        }
    }
    // MXFP4 expert
    let table = fp4_table(dev);
    for (name, _) in [("layers.3.ffn.experts.17.w1", 0), ("layers.3.ffn.experts.17.w2", 0)] {
        let w = ck.get(&format!("{name}.weight"), Kind::Uint8);
        let s = ck.get(&format!("{name}.scale"), Kind::Uint8);
        let wd = dequant_mxfp4(&w, &s, &table, Kind::Float);
        let (n, k) = (w.size()[0], w.size()[1] * 2);
        for m in [1i64, 2, 4, 8] {
            let xq = super::ops::act_quant(&Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16), 32);
            let fast = mxfp4_gemv(&xq, &w, &s);
            let refv = xq.to_kind(Kind::Float).matmul(&wd.tr());
            report(&format!("mxfp4 {name} m={m}"), &fast, &refv);
        }
        let xq = super::ops::act_quant(&Tensor::randn([1, k], (Kind::Float, dev)).to_kind(Kind::BFloat16), 32);
        let us = time(&|| mxfp4_gemv(&xq, &w, &s));
        eprintln!("[ds41-kernel-test] mxfp4 {name} [{n}x{k}] m=1: {us:.1} us, {:.0} GB/s", (n * k / 2) as f64 / us / 1e3);
    }
    // rms_norm / rope against ops.rs
    for (rows, n) in [(1i64, 5120i64), (7, 1280), (300, 512)] {
        let x = (Tensor::randn([rows, n], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
        let w = (Tensor::randn([n], (Kind::Float, dev))).to_kind(Kind::BFloat16);
        let (a, b) = (rms_norm(&x, &w, 1e-20), super::ops::rms_norm(&x, &w, 1e-20));
        let d = (a.to_kind(Kind::Float) - b.to_kind(Kind::Float)).abs().max().double_value(&[]) / b.to_kind(Kind::Float).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] rms_norm [{rows}x{n}]: rel max diff {d:.2e}");
        assert!(d < 1e-2);
    }
    for (rows, h, inverse) in [(1i64, 24i64, false), (5, 24, true), (300, 1, false)] {
        let r = super::ops::Rope::new(64, 65536, 160000.0, 16.0, 32.0, 1.0).to(dev);
        let pos = Tensor::randint(60000, [rows], (Kind::Int64, dev));
        let x = (Tensor::randn([rows, h, 512], (Kind::Float, dev))).to_kind(Kind::BFloat16);
        let a = rope(&x, &pos, r.freqs(), 64, inverse);
        let b = super::ops::rope(&x, &r.at(&pos), 64, inverse);
        let d = (a.to_kind(Kind::Float) - b.to_kind(Kind::Float)).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] rope rows={rows} H={h} inverse={inverse}: max |diff| {d:.2e}");
        assert!(d < 2e-2);
    }
    // routing and shared SwiGLU against the libtorch expressions
    for (t, e, k) in [(1i64, 384i64, 6i64), (7, 384, 6), (5, 128, 3), (300, 384, 6)] {
        let logits = Tensor::randn([t, e], (Kind::Float, dev)) * 2.0;
        let bias = Tensor::randn([e], (Kind::Float, dev)) * 0.1;
        let (i1, w1) = route(&logits, &bias, k, 1.5);
        let scores = logits.softplus().sqrt();
        let (_, i0) = (&scores + bias.unsqueeze(0)).topk(k, -1, true, true);
        let w0 = scores.gather(1, &i0, false);
        let w0 = if k > 1 { &w0 / (w0.sum_dim_intlist([-1].as_slice(), true, Kind::Float) + 1e-20) } else { w0 } * 1.5;
        let same = i1.eq_tensor(&i0).all().int64_value(&[]) == 1;
        let d = (&w1 - &w0).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] route T={t} E={e} k={k}: experts equal {same}, max |weight diff| {d:.2e}");
        assert!(same && d < 1e-5);
    }
    {
        let (hc, d) = (4i64, 5120i64);
        let qk = Tensor::randn([hc, d], (Kind::Float, dev)) * 0.05;
        let h = Tensor::randn([3, hc, d], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let kv = (Tensor::randn([3, (hc + 1) * d], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let a = engram_gate(&h, &kv, &qk, 1e-20);
        let key = kv.narrow(1, 0, hc * d).to_kind(Kind::Float).view([3, hc, d]);
        let value = kv.narrow(1, hc * d, d);
        let hf = h.to_kind(Kind::Float);
        let rstd = (hf.square().mean_dim([-1].as_slice(), false, Kind::Float) + 1e-20).rsqrt() * (key.square().mean_dim([-1].as_slice(), false, Kind::Float) + 1e-20).rsqrt();
        let dot = (&hf * qk.unsqueeze(0) * &key).sum_dim_intlist([-1].as_slice(), false, Kind::Float) * rstd * (d as f64).powf(-0.5);
        let gate = dot.abs().clamp_min(1e-6).sqrt().copysign(&dot).sigmoid();
        let b = (hf + gate.unsqueeze(-1) * value.to_kind(Kind::Float).unsqueeze(1)).to_kind(Kind::BFloat16);
        let diff = (a.to_kind(Kind::Float) - b.to_kind(Kind::Float)).abs().max().double_value(&[]);
        let r0 = engram_gate(&h.narrow(0, 0, 1), &kv.narrow(0, 0, 1), &qk, 1e-20);
        let dr = (a.narrow(0, 0, 1).to_kind(Kind::Float) - r0.to_kind(Kind::Float)).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] engram_gate: max |diff| vs libtorch {diff:.2e}, row 0 at T=3 vs T=1 {dr:.2e}");
        assert!(diff < 0.1 && dr == 0.0);
    }
    for (block, e4) in [(32i64, false), (16, true)] {
        for scale in [1e-3, 1.0, 40.0] {
            let x = (Tensor::randn([37, 4, 512], (Kind::Float, dev)) * scale).to_kind(Kind::BFloat16);
            let a = fp4_quant(&x, block, e4);
            let b = super::ops::fp4_quant(&x, block, e4);
            let d = (a.to_kind(Kind::Float) - b.to_kind(Kind::Float)).abs().max().double_value(&[]);
            eprintln!("[ds41-kernel-test] fp4_quant block {block} e4m3 {e4} scale {scale}: max |diff| {d:.2e}");
            assert!(d == 0.0);
        }
    }
    for t in [1i64, 9, 300] {
        let gu = Tensor::randn([t, 1536], (Kind::Float, dev)) * 3.0;
        let a = swiglu_quant(&gu, 10.0);
        let bfr = |x: Tensor| x.to_kind(Kind::BFloat16).to_kind(Kind::Float);
        let (g, u) = (bfr(gu.narrow(1, 0, 768)).clamp_max(10.0), bfr(gu.narrow(1, 768, 768)).clamp(-10.0, 10.0));
        let b = act_quant(&(g.silu() * u).to_kind(Kind::BFloat16));
        let d = (a.to_kind(Kind::Float) - b.to_kind(Kind::Float)).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] swiglu_quant T={t}: max |diff| {d:.2e}");
        assert!(d <= b.to_kind(Kind::Float).abs().max().double_value(&[]) * 0.1);
    }
    // head GEMV (BF16 weight, FP32 math)
    {
        let w = ck.get("head.weight", Kind::BFloat16).narrow(0, 0, 43136).contiguous();
        let wf = w.to_kind(Kind::Float);
        for m in [1i64, 3, 8] {
            let x = (Tensor::randn([m, 5120], (Kind::Float, dev))).to_kind(Kind::BFloat16);
            report(&format!("bf16_gemv head m={m}"), &bf16_gemv(&x, &w), &x.to_kind(Kind::Float).matmul(&wf.tr()));
            report(&format!("bf16_gemv_rows head m={m}"), &bf16_gemv_rows(&x, &w), &x.to_kind(Kind::Float).matmul(&wf.tr()));
            let us = time(&|| bf16_gemv(&x, &w));
            let usr = time(&|| bf16_gemv_rows(&x, &w));
            eprintln!("[ds41-kernel-test] head m={m}: CUDA-core {us:.1} us, MMA {usr:.1} us");
        }
        let x = (Tensor::randn([1, 5120], (Kind::Float, dev))).to_kind(Kind::BFloat16);
        let us = time(&|| bf16_gemv(&x, &w));
        let us0 = time(&|| x.to_kind(Kind::Float).matmul(&w.to_kind(Kind::Float).tr()));
        eprintln!("[ds41-kernel-test] bf16_gemv head [43136x5120] m=1: {us:.1} us ({:.0} GB/s; v0 {us0:.1} us)", (43136 * 5120 * 2) as f64 / us / 1e3);
        // the joint q / kv projection (qakv [1792, 5120] FP8) whole vs a third of its rows (608: 19 of 56 row blocks),
        // 6 copies rotating (cold); the rows of the third equal the whole's rows
        {
            let q = (Tensor::randn([1792, 5120], (Kind::Float, dev)) * 0.05).to_kind(Kind::Float8e4m3fn).view_dtype(Kind::Uint8);
            let s = Tensor::randint_low(118, 126, [56, 160], (Kind::Uint8, dev));
            let full: Vec<(Tensor, Tensor)> = (0..6).map(|_| (q.copy(), s.copy())).collect();
            let third: Vec<(Tensor, Tensor)> = (0..6).map(|_| (q.narrow(0, 608, 608).copy(), s.narrow(0, 19, 19).copy())).collect();
            for m in [1i64, 2, 4, 8] {
                let x = Tensor::randn([m, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let same = fp8_gemv_mx_bf16(&x, &third[0].0, &third[0].1).equal(&fp8_gemv_mx_bf16(&x, &full[0].0, &full[0].1).narrow(1, 608, 608));
                let i = std::cell::Cell::new(0usize);
                let uf = time(&|| { let k = i.get(); i.set(k + 1); fp8_gemv_mx_bf16(&x, &full[k % 6].0, &full[k % 6].1) });
                let ut = time(&|| { let k = i.get(); i.set(k + 1); fp8_gemv_mx_bf16(&x, &third[k % 6].0, &third[k % 6].1) });
                eprintln!("[ds41-kernel-test] qakv m={m}: 1792 rows {uf:.1} us, 608 rows {ut:.1} us (rows bitwise: {same})");
            }
        }
        mx_table(dev);
        // DS41_C12: the coded GEMV must equal the BF16 one bit for bit (head, a router, the Markov head shape), every m;
        // timing on a rotating set of 4 head copies (1.8 GB > L2) for both
        if c12_on() {
            let mtp_head = ck.get("mtp.2.markov_head.head.weight", Kind::BFloat16).narrow(0, 0, 43136).contiguous();
            let gate = ck.get("layers.20.ffn.gate.weight", Kind::BFloat16);
            for (name, w) in [("head", &w), ("gate", &gate), ("markov", &mtp_head)] {
                let wc = w.copy();   // a fresh pointer: registered; the original stays on the BF16 kernel
                let bytes = c12_register(&wc);
                let mut same = bytes > 0;
                for m in 1..=8i64 {
                    let x = Tensor::randn([m, w.size()[1]], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                    let (want, got) = (bf16_gemv(&x, w), bf16_gemv(&x, &wc));
                    if !got.equal(&want) { same = false; eprintln!("[ds41-kernel-test] C12 {name} m={m}: DIFFERENT"); }
                }
                eprintln!("[ds41-kernel-test] C12 {name} [{}x{}] ({:.1} MB coded / {:.1} MB): 1..8 rows {}", w.size()[0], w.size()[1],
                    bytes as f64 / 1e6, (w.numel() * 2) as f64 / 1e6, if same { "IDENTICAL" } else { "DIFFERENT" });
            }
            {
                let gs: Vec<Tensor> = (0..32).map(|_| gate.copy()).collect();
                let gc: Vec<Tensor> = (0..32).map(|_| gate.copy()).collect();
                for t in &gc { c12_register(t); }
                for m in [1i64, 4] {
                    let x = Tensor::randn([m, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                    let i = std::cell::Cell::new(0usize);
                    let ub = time(&|| { let k = i.get(); i.set(k + 1); bf16_gemv(&x, &gs[k % 32]) });
                    let uc = time(&|| { let k = i.get(); i.set(k + 1); bf16_gemv(&x, &gc[k % 32]) });
                    eprintln!("[ds41-kernel-test] gate [384x5120] m={m} rotating: BF16 {ub:.1} us, C12 {uc:.1} us");
                }
            }
            let ws: Vec<Tensor> = (0..4).map(|_| w.copy()).collect();
            let wc: Vec<Tensor> = (0..4).map(|_| w.copy()).collect();
            for t in &wc { c12_register(t); }
            for m in [1i64, 2, 4, 8] {
                let x = Tensor::randn([m, 5120], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let i = std::cell::Cell::new(0usize);
                let ub = time(&|| { let k = i.get(); i.set(k + 1); bf16_gemv(&x, &ws[k % 4]) });
                let uc = time(&|| { let k = i.get(); i.set(k + 1); bf16_gemv(&x, &wc[k % 4]) });
                eprintln!("[ds41-kernel-test] head m={m} rotating: BF16 {ub:.1} us ({:.0} GB/s), C12 {uc:.1} us ({:.0} GB/s of BF16-equivalent)",
                    (43136 * 5120 * 2) as f64 / ub / 1e3, (43136 * 5120 * 2) as f64 / uc / 1e3);
            }
        }
    }
    // sparse attention against ops.rs: 24 and 16 heads, pool of 3000 rows, 640 indices with invalid ones
    for (t, h, k) in [(1i64, 24i64, 640i64), (2, 24, 640), (5, 16, 128), (8, 16, 640), (300, 24, 640), (2048, 24, 640)] {
        let q = (Tensor::randn([t, h, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let kv = (Tensor::randn([3000, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let idx = Tensor::randint(3000, [t, k], (Kind::Int64, dev));
        let drop = Tensor::rand([t, k], (Kind::Float, dev)).lt(0.2);
        let idx = idx.masked_fill(&drop, -1);
        if t > 1 { let _ = idx.get(0).fill_(-1); }   // a row without any position
        let sink = Tensor::randn([h], (Kind::Float, dev));
        let scale = 512f64.powf(-0.5);
        let fast = sparse_attn(&q, &kv.narrow(0, 0, 1000), Some(&kv.narrow(0, 1000, 2000)), &idx, &sink, scale).expect("sparse_attn kernel unavailable");
        let refv = super::ops::sparse_attn(&q, &kv, &idx, &sink, scale, 256);
        let d = (fast.to_kind(Kind::Float) - refv.to_kind(Kind::Float)).abs().max().double_value(&[]);
        let m = refv.to_kind(Kind::Float).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] sparse_attn T={t} H={h} K={k}: max |diff| {d:.2e} (max |ref| {m:.2e})");
        assert!(d <= m * 1e-2, "sparse_attn differs");
        let us = time(&|| sparse_attn(&q, &kv, None, &idx, &sink, scale).unwrap());
        let us0 = time(&|| super::ops::sparse_attn(&q, &kv, &idx, &sink, scale, 256));
        eprintln!("[ds41-kernel-test] sparse_attn T={t} H={h} K={k}: {us:.1} us (v0 {us0:.1} us)");
    }
    // sparse attention with kernel-side window indices (ring + chunk + compressed pools) against explicit indices
    for (t, start) in [(1i64, 700i64), (3, 50), (200, 0), (200, 1000)] {
        let (w, h) = (128i64, 24i64);
        let q = (Tensor::randn([t, h, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let ring = (Tensor::randn([w, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let chunk = (Tensor::randn([t, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let comp = (Tensor::randn([900, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        let ci = (Tensor::randint(900, [t, 256], (Kind::Int64, dev)) + w + t).masked_fill(&Tensor::rand([t, 256], (Kind::Float, dev)).lt(0.1), -1);
        let off = Tensor::arange(w, (Kind::Int64, dev));
        let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);
        let widx = (&kpos - start + w).where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(0), -1);
        let idx = Tensor::cat(&[widx, ci.shallow_clone()], 1);
        let full = Tensor::cat(&[ring.shallow_clone(), chunk.shallow_clone(), comp.shallow_clone()], 0);
        let sink = Tensor::randn([h], (Kind::Float, dev));
        let scale = 512f64.powf(-0.5);
        let fast = sparse_attn_pools(&q, [Some(&ring), Some(&chunk), Some(&comp)], Some((w, start, &pos)), &ci, &sink, scale).unwrap();
        let refv = sparse_attn(&q, &full, None, &idx, &sink, scale).unwrap();
        let d = (fast.to_kind(Kind::Float) - refv.to_kind(Kind::Float)).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] sparse_attn window pools T={t} start={start}: max |diff| vs explicit {d:.2e}");
        assert!(d == 0.0, "window indices differ");
    }
    // packed-FP4 sparse attention (exercises DS41_PF_ATTN_V2=1 directly against unpacked reference)
    for (t, h, start, lo, kf) in [(200i64, 24i64, 0i64, 0i64, 512i64), (200, 24, 1000, 500, 512), (200, 24, 1000, 0, 300), (200, 64, 1000, 0, 512)] {
        let w = 128i64;
        let q = (Tensor::randn([t, h, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let ring = (Tensor::randn([w, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let chunk = (Tensor::randn([t, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let comp_raw = (Tensor::randn([900, 512], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let comp_p = fp4_pack(&comp_raw, 16, true, CKV_PACKED_BYTES);
        let comp_u = fp4_unpack(&comp_p, 512, 16, true);
        let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
        let ci = (Tensor::randint(900, [t, kf], (Kind::Int64, dev)) + w + t).masked_fill(&Tensor::rand([t, kf], (Kind::Float, dev)).lt(0.1), -1);
        let off = Tensor::arange(w, (Kind::Int64, dev));
        let kpos = pos.unsqueeze(-1) - (w - 1) + off.unsqueeze(0);
        let widx = (&kpos - start + w).where_self(&kpos.ge(start), &kpos.remainder(w)).masked_fill(&kpos.lt(lo.max(0)), -1);
        let idx = Tensor::cat(&[widx, ci.shallow_clone()], 1);
        let full = Tensor::cat(&[ring.shallow_clone(), chunk.shallow_clone(), comp_u.shallow_clone()], 0);
        let sink = Tensor::randn([h], (Kind::Float, dev));
        let scale = 512f64.powf(-0.5);
        let fast = sparse_attn_into_raq(&q, [Some(&ring), Some(&chunk), Some(&comp_p)], Some((w, start, &pos)), lo, &ci, &sink, scale, None, None).unwrap();
        let refv = super::ops::sparse_attn(&q, &full, &idx, &sink, scale, 256);
        let d = (fast.to_kind(Kind::Float) - refv.to_kind(Kind::Float)).abs().max().double_value(&[]);
        let m = refv.to_kind(Kind::Float).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] sparse_attn packed-fp4 T={t} H={h} start={start} lo={lo} Kf={kf}: max |diff| {d:.2e} (max |ref| {m:.2e})");
        assert!(d <= m * 2e-2, "packed-fp4 sparse_attn differs: {d} vs {m}");
    }
    // indexer scores against the libtorch expression
    for (t, tc, ratio) in [(1i64, 3000i64, 1i64), (4, 700, 2), (300, 1500, 2)] {
        let q = (Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let k = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let w = (Tensor::randn([t, 32], (Kind::Float, dev)) * 0.1).to_kind(Kind::BFloat16);
        let pos = Tensor::randint(tc * ratio, [t], (Kind::Int64, dev));
        let fast = index_score(&q, &k, &w, &pos, ratio);
        let s = q.matmul(&k.tr().unsqueeze(0)).relu();
        let refv = (s * w.unsqueeze(-1)).sum_dim_intlist([1].as_slice(), false, Kind::BFloat16);
        let lens = (&pos + 1).floor_divide_scalar(ratio);
        let refv = refv.masked_fill(&Tensor::arange(tc, (Kind::Int64, dev)).unsqueeze(0).ge_tensor(&lens.unsqueeze(-1)), f64::NEG_INFINITY);
        let fin = refv.isfinite();
        let same_inf = fast.isfinite().eq_tensor(&fin).all().int64_value(&[]) == 1;
        let d = (fast.to_kind(Kind::Float) - refv.to_kind(Kind::Float)).masked_fill(&fin.logical_not(), 0.0).abs().max().double_value(&[]);
        let m = refv.to_kind(Kind::Float).masked_fill(&fin.logical_not(), 0.0).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] index_score T={t} Tc={tc}: max |diff| {d:.2e} (max |ref| {m:.2e}), masks equal {same_inf}");
        assert!(same_inf && d <= m * 2e-2);
        let us = time(&|| index_score(&q, &k, &w, &pos, ratio));
        let us0 = time(&|| (q.matmul(&k.tr().unsqueeze(0)).relu() * w.unsqueeze(-1)).sum_dim_intlist([1].as_slice(), false, Kind::BFloat16));
        eprintln!("[ds41-kernel-test] index_score T={t} Tc={tc}: {us:.1} us (v0 {us0:.1} us)");
    }
    // mHC against ops.rs (layer 3 weights)
    for t in [1i64, 7, 300, 2048] {
        let f = ck.get("layers.3.hc_attn_fn", Kind::Float);
        let (sc, b) = (ck.get("layers.3.hc_attn_scale", Kind::Float), ck.get("layers.3.hc_attn_base", Kind::Float));
        let h = (Tensor::randn([t, 4, 5120], (Kind::Float, dev)) * 0.3).to_kind(Kind::BFloat16);
        let (p, q, c) = hc_mix(&h, &f, &sc, &b, 1e-20, 1e-6, 20);
        let x = h.reshape([t, -1]).to_kind(Kind::Float);
        let rs = (x.square().mean_dim([-1].as_slice(), true, Kind::Float) + 1e-20).rsqrt();
        let (p0, q0, c0) = super::ops::hc_split_sinkhorn(&(x.matmul(&f.tr()) * &rs), &sc, &b, 4, 20, 1e-6);
        let d = |a: &Tensor, b: &Tensor| (a - b).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] hc_mix T={t}: max |diff| pre {:.2e} post {:.2e} comb {:.2e}", d(&p, &p0), d(&q, &q0), d(&c, &c0));
        assert!(d(&p, &p0) < 1e-4 && d(&q, &q0) < 1e-4 && d(&c, &c0) < 1e-4, "hc_mix differs");
        let pre0 = (p0.unsqueeze(-1) * h.to_kind(Kind::Float)).sum_dim_intlist([1].as_slice(), false, Kind::Float).to_kind(Kind::BFloat16);
        let xin = (Tensor::randn([t, 5120], (Kind::Float, dev))).to_kind(Kind::BFloat16);
        let post0 = (q0.unsqueeze(-1) * xin.to_kind(Kind::Float).unsqueeze(1)
            + (c0.unsqueeze(-1) * h.to_kind(Kind::Float).unsqueeze(2)).sum_dim_intlist([1].as_slice(), false, Kind::Float)).to_kind(Kind::BFloat16);
        let (a, b2) = (hc_pre(&h, &p0), hc_post(&xin, &h, &q0, &c0));
        let rel = |a: &Tensor, b: &Tensor| d(&a.to_kind(Kind::Float), &b.to_kind(Kind::Float)) / b.to_kind(Kind::Float).abs().max().double_value(&[]);
        eprintln!("[ds41-kernel-test] hc_pre / hc_post T={t}: rel max diff {:.2e} / {:.2e}", rel(&a, &pre0), rel(&b2, &post0));
        assert!(rel(&a, &pre0) < 1e-2 && rel(&b2, &post0) < 1e-2);
        let us = time(&|| hc_mix(&h, &f, &sc, &b, 1e-20, 1e-6, 20).0);
        let us0 = time(&|| super::ops::hc_split_sinkhorn(&(x.matmul(&f.tr()) * &rs), &sc, &b, 4, 20, 1e-6).0);
        eprintln!("[ds41-kernel-test] hc_mix T={t}: {us:.1} us (v0 {us0:.1} us)");
    }
    // fused routed experts, layer 3, intermediate slice of rank 0 under TP3 (I = 768)
    let (i0, il) = (0i64, 768i64);
    let f = "layers.3.ffn.experts";
    let mut st: Vec<Vec<Tensor>> = (0..6).map(|_| Vec::new()).collect();
    for e in 0..384 {
        st[0].push(ck.rows(&format!("{f}.{e}.w1.weight"), i0, il, Kind::Uint8));
        st[1].push(ck.rows(&format!("{f}.{e}.w1.scale"), i0, il, Kind::Uint8));
        st[2].push(ck.rows(&format!("{f}.{e}.w3.weight"), i0, il, Kind::Uint8));
        st[3].push(ck.rows(&format!("{f}.{e}.w3.scale"), i0, il, Kind::Uint8));
        st[4].push(ck.cols(&format!("{f}.{e}.w2.weight"), i0 / 2, il / 2, Kind::Uint8));
        st[5].push(ck.cols(&format!("{f}.{e}.w2.scale"), i0 / 32, il / 32, Kind::Uint8));
    }
    let st: Vec<Tensor> = st.iter().map(|v| Tensor::stack(v, 0)).collect();
    let w = [&st[0], &st[1], &st[2], &st[3], &st[4], &st[5]];
    let (p1, q1) = moe_pack(&st[0], &st[1]);
    let (p3, q3) = moe_pack(&st[2], &st[3]);
    let (p2, q2) = moe_pack(&st[4], &st[5]);
    let wp = [&p1, &q1, &p3, &q3, &p2, &q2];
    let wx = [&p1, &q1, &moe_pack_mx(&p3), &q3, &moe_pack_mx(&p2), &q2];
    let p1x = moe_pack_mx(&p1);
    let wx = [&p1x, wx[1], wx[2], wx[3], wx[4], wx[5]];
    for r in [1i64, 3, 8, 40, 300, 2000] {
        let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let (_, idx) = Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true);
        let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
        let fast = moe_mx(&x, &idx, &rw, wx, None);
        let refv = moe_ref(&super::ops::act_quant(&x, 32), &idx, &rw, w, &table);
        let l2 = ((&fast - &refv).square().sum(Kind::Float) / refv.square().sum(Kind::Float)).sqrt().double_value(&[]);
        eprintln!("[ds41-kernel-test] moe_mx R={r}: rel L2 vs reference {l2:.2e}");
        assert!(l2 < 1e-3, "moe_mx differs");
    }
    for r in [1i64, 2, 4, 8, 512, 2048, 4096, 8192] {
        let x = (Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        let (_, idx) = Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true);
        let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
        let us = time(&|| moe_mx(&x, &idx, &rw, wx, None));
        let us0 = time(&|| moe(&super::ops::act_quant(&x, 32), &idx, &rw, wp, None));
        eprintln!("[ds41-kernel-test] moe_mx R={r}: {us:.1} us (LUT kernels {us0:.1} us)");
    }
    for r in [1i64, 3, 8, 40] {
        let xq = super::ops::act_quant(&(Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16), 32);
        let (_, idx) = Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true);
        let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
        let fast = moe(&xq, &idx, &rw, wp, None);
        let refv = moe_ref(&xq, &idx, &rw, w, &table);
        let rel = ((&fast - &refv).abs().max().double_value(&[])) / refv.abs().max().double_value(&[]).max(1e-30);
        let l2 = ((&fast - &refv).square().sum(Kind::Float) / refv.square().sum(Kind::Float)).sqrt().double_value(&[]);
        eprintln!("[ds41-kernel-test] moe R={r}: max |diff| / max |ref| = {rel:.2e}, rel L2 {l2:.2e}");
        assert!(l2 < 1e-3, "moe differs");
    }
    for r in [1i64, 2, 4, 8, 64, 512, 2048] {
        let xq = super::ops::act_quant(&(Tensor::randn([r, 5120], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16), 32);
        let (_, idx) = Tensor::rand([r, 384], (Kind::Float, dev)).topk(6, -1, true, true);
        let rw = Tensor::rand([r, 6], (Kind::Float, dev)) * 0.5;
        let us = time(&|| moe(&xq, &idx, &rw, wp, None));
        let experts = r.min(384) as f64 * 6.0;
        let bytes = experts.min(384.0) * 3.0 * (il * 5120 / 2) as f64;
        eprintln!("[ds41-kernel-test] moe R={r}: {us:.1} us (distinct-expert weight bytes {:.0} MB, {:.0} GB/s)", bytes / 1e6, bytes / us / 1e3);
    }
}

#[cfg(test)]
mod packed_kv_tests {
    use super::*;
    use crate::rtorch::Device;

    #[test]
    fn packed_kv_bitwise_exact() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        crate::rtorch::manual_seed(42);
        // 1. fp4_unpack(fp4_pack(x)) == fp4_quant(x) bitwise (including exact -0.0 and zero rows!)
        for (rows, d, blk, e4, rb) in [(17i64, 512i64, 16i64, true, CKV_PACKED_BYTES), (33, 128, 32, false, IKV_PACKED_BYTES)] {
            let x = (Tensor::randn([rows, d], (Kind::Float, dev)) * 3.0).to_kind(Kind::BFloat16);
            let _ = x.get(0).zero_(); // all-zero row
            let qref = fp4_quant(&x, blk, e4);
            let packed = fp4_pack(&x, blk, e4, rb);
            let unp = fp4_unpack(&packed, d, blk, e4);
            assert!(qref.equal(&unp), "fp4 pack/unpack mismatch for d={d} blk={blk} e4={e4}");
            // Also check all-zero packed bytes (freshly zero-initialized KV pool) unpack to exact 0.0
            let zpacked = Tensor::zeros([4, rb], (Kind::Uint8, dev));
            let zunp = fp4_unpack(&zpacked, d, blk, e4);
            assert!(zunp.equal(&Tensor::zeros([4, d], (Kind::BFloat16, dev))), "zero packed row mismatch");
        }
        // 2. index_score (per-row kt=1, kt=4, tiled, and cand) packed ikv vs BF16 ikv: bitwise equal!
        let tc = 256i64;
        let k_raw = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16);
        let k_bf16 = fp4_quant(&k_raw, 32, false);
        let k_pack = fp4_pack(&k_raw, 32, false, IKV_PACKED_BYTES);
        for t in [1i64, 4, 16] {
            let q = fp4_quant(&(Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16), 32, false);
            let w = Tensor::rand([t, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let pos = Tensor::full([t], tc * 2 - 1, (Kind::Int64, dev));
            let s_ref = index_score(&q, &k_bf16, &w, &pos, 2);
            let s_pak = index_score(&q, &k_pack, &w, &pos, 2);
            assert!(s_ref.equal(&s_pak), "index_score packed != bf16 for T={t}");
            if t <= 4 {
                let cand = Tensor::rand([t, tc], (Kind::Float, dev)).gt(0.5);
                let c_ref = index_score_cand(&q, &k_bf16, &w, &pos, 2, &cand);
                let c_pak = index_score_cand(&q, &k_pack, &w, &pos, 2, &cand);
                assert_eq!(c_ref.is_some(), c_pak.is_some());
                if let (Some(a), Some(b)) = (c_ref, c_pak) {
                    assert!(a.equal(&b), "index_score_cand packed != bf16 for T={t}");
                }
            }
        }
        // 3. sparse_attn (decode MODE 3, prefill online/MODE 0, multi) packed ckv vs BF16 ckv: bitwise equal!
        let (w_win, clen, k_idx, h) = (64i64, 160i64, 128i64, 16i64);
        let ring = Tensor::randn([w_win, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let ckv_raw = Tensor::randn([clen, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let ckv_bf16 = fp4_quant(&ckv_raw, 16, true);
        let ckv_pack = fp4_pack(&ckv_raw, 16, true, CKV_PACKED_BYTES);
        let sink = Tensor::randn([h], (Kind::Float, dev));
        let scale = (512.0f64).powf(-0.5);
        for t in [1i64, 4, 32] {
            let q = Tensor::randn([t, h, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let kv = Tensor::randn([t, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let pos = Tensor::arange_start(300, 300 + t, (Kind::Int64, dev));
            let idx = Tensor::randint(clen, [t, k_idx], (Kind::Int64, dev)) + (w_win + t);
            let o_ref = sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv_bf16)], Some((w_win, 300, &pos)), 0, &idx, &sink, scale, None).unwrap();
            let o_pak = sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv_pack)], Some((w_win, 300, &pos)), 0, &idx, &sink, scale, None).unwrap();
            assert!(o_ref.equal(&o_pak), "sparse_attn packed != bf16 for T={t}");
            if t <= 4 {
                let om_ref = Tensor::empty([t, h, 512], (Kind::BFloat16, dev));
                let om_pak = Tensor::empty([t, h, 512], (Kind::BFloat16, dev));
                assert!(sparse_attn_multi(&q, &[(&ring, &kv, Some(&ckv_bf16), &idx, 300, 0)], w_win, &pos, &sink, scale, &om_ref));
                assert!(sparse_attn_multi(&q, &[(&ring, &kv, Some(&ckv_pack), &idx, 300, 0)], w_win, &pos, &sink, scale, &om_pak));
                assert!(om_ref.equal(&om_pak), "sparse_attn_multi packed != bf16 for T={t}");
            }
        }
    }

    #[test]
    fn mxf4_indexer_and_compact_cand_bitwise_exact() {
        if !crate::rtorch::Cuda::is_available() || !mxf4_indexer_supported() { return; }
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        crate::rtorch::manual_seed(123);
        for (tc, ratio, topk_blk, k_top) in [(259i64, 1i64, 16i64, 32i64), (4096, 2, 64, 128)] {
            let k_raw = (Tensor::randn([tc, 128], (Kind::Float, dev)) * 1.5).to_kind(Kind::BFloat16);
            let k_bf16 = fp4_quant(&k_raw, 32, false);
            let k_pack = fp4_pack(&k_raw, 32, false, IKV_PACKED_BYTES);
            for t in [1i64, 2, 4, 6, 16] {
                let q_raw = (Tensor::randn([t, 32, 128], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
                let q_bf16 = fp4_quant(&q_raw, 32, false);
                let q_pack = fp4_pack(&q_raw.view([t * 32, 128]), 32, false, IKV_PACKED_BYTES).view([t, 32, IKV_PACKED_BYTES]);
                let w = Tensor::rand([t, 32], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let pos = Tensor::arange_start(tc * ratio - t, tc * ratio, (Kind::Int64, dev));
                let s_ref = index_score(&q_bf16, &k_bf16, &w, &pos, ratio);
                let s_mxf4 = index_score(&q_pack, &k_pack, &w, &pos, ratio);
                assert!(s_ref.equal(&s_mxf4), "mxf4 index_score != bf16 for T={t} Tc={tc}");

                // Compact candidate selection & scoring vs reference Bool mask + full topk
                let blk = 8i64;
                let lens = (&pos + 1).floor_divide_scalar(ratio);
                let bs = block_max_bf16(&s_mxf4, blk);
                let cand_ids = select_cand_blocks(&bs, &lens, topk_blk, blk);
                let ids_compact = index_cand_compact_topk(&q_pack, &k_pack, &w, &pos, ratio, &cand_ids, blk, k_top, 100);

                // Reference Bool candidate mask
                let nb = (tc + blk - 1) / blk;
                let pad = nb * blk - tc;
                let sf = s_ref.to_kind(Kind::Float);
                let sf = if pad > 0 { Tensor::cat(&[sf, Tensor::full([t, pad], f64::NEG_INFINITY, (Kind::Float, dev))], 1) } else { sf };
                let bm_ref = sf.view([t, nb, blk]).amax([-1].as_slice(), false);
                let last = (&lens - 1).floor_divide_scalar(blk);
                let blks = Tensor::arange(nb, (Kind::Int64, dev));
                let bm_ref = bm_ref.masked_fill(&blks.unsqueeze(0).eq_tensor(&last.unsqueeze(-1)), f64::INFINITY);
                let (vals, ids) = bm_ref.topk(topk_blk.min(nb), -1, true, false);
                let keep = Tensor::zeros([t, nb], (Kind::Bool, dev)).scatter(1, &ids, &vals.gt(f64::NEG_INFINITY));
                let cand_bool = keep.repeat_interleave_self_int(blk, 1, None).narrow(1, 0, tc);
                let s_masked = s_ref.masked_fill(&cand_bool.logical_not(), f64::NEG_INFINITY);
                let ids_ref = topk_idx(&s_masked, &pos, ratio, k_top, 100);
                assert!(ids_compact.equal(&ids_ref), "compact cand topk != bool ref for T={t} Tc={tc}");
            }
        }
    }

    #[test]
    fn markov_fp4_fallback_matches_fused_and_bf16() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let dev = Device::Cuda(0);
        let _g = crate::rtorch::no_grad_guard();
        crate::rtorch::manual_seed(42);
        let (n, k, m) = (1024i64, 256i64, 3i64);
        let w = (Tensor::randn([n, k], (Kind::Float, dev)) * 0.5).to_kind(Kind::BFloat16);
        // Include all-zero rows (UE8M0 scale == 0) and extreme-magnitude rows
        let _ = w.narrow(0, 0, 16).zero_();
        let big = &w.narrow(0, 16, 16) * 100.0;
        let _ = w.narrow(0, 16, 16).copy_(&big);
        let emb = Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let (wq, ws) = markov_fp4_quant(&w);
        let y_fp4 = markov_fp4_gemv(&emb, &wq, &ws);
        let y_ref = emb.to_kind(Kind::Float).matmul(&w.to_kind(Kind::Float).tr());
        assert_eq!(f64::try_from(y_fp4.narrow(1, 0, 16).abs().max()).unwrap(), 0.0, "all-zero rows must produce exact 0");
        let cos = f64::try_from((&y_fp4 * &y_ref).sum(Kind::Double) / (y_fp4.norm() * y_ref.norm()).to_kind(Kind::Double)).unwrap();
        assert!(cos > 0.985, "markov_fp4_gemv cosine vs bf16 too low: {cos}");
        // Verify fused kernel `markov_fp4_argmax` picks the exact same argmax as native CUDA `markov_fp4_gemv`
        let logits = Tensor::randn([m, n], (Kind::Float, dev)) * 0.1;
        let temps = Tensor::zeros([m], (Kind::Float, dev));
        let keys = Tensor::zeros([64], (Kind::Int64, dev));
        let packet = Tensor::empty([1, m, 2], (Kind::Float, dev));
        assert!(markov_fp4_argmax(&emb, &wq, &ws, &logits, 1, 0, 0, &temps, &keys, &packet, 1, 0));
        let fused_ids: Vec<i64> = Vec::try_from(packet.select(2, 1).get(0).to_kind(Kind::Int64).to_device(Device::Cpu)).unwrap();
        let fb_ids: Vec<i64> = Vec::try_from((&logits + &y_fp4).argmax(-1, false).to_device(Device::Cpu)).unwrap();
        assert_eq!(fused_ids, fb_ids, "markov_fp4_argmax != markov_fp4_gemv argmax");
        // Verify CUDA Graph capture & multi-input replay safety (zero host upload inside capture)
        let mut emb_g = emb.copy();
        let mut out_g = Tensor::empty([m, n], (Kind::Float, dev));
        crate::rtorch::Cuda::synchronize(0);
        crate::tp::graph::begin().unwrap();
        let y_cap = markov_fp4_gemv(&emb_g, &wq, &ws);
        let _ = out_g.copy_(&y_cap);
        crate::tp::graph::end().unwrap();
        let g = crate::tp::graph::Owned::take();
        for step in 0..3 {
            let new_x = if step == 0 {
                emb.copy()
            } else {
                (Tensor::randn([m, k], (Kind::Float, dev)) * (step as f64 * 2.5 - 1.5)).to_kind(Kind::BFloat16)
            };
            let _ = emb_g.copy_(&new_x);
            let _ = out_g.zero_();
            g.replay();
            crate::rtorch::Cuda::synchronize(0);
            let eager = markov_fp4_gemv(&new_x, &wq, &ws);
            assert!(out_g.equal(&eager), "CUDA graph replay step {step} of markov_fp4_gemv must match eager bit-for-bit");
        }
    }
}

#[cfg(test)]
mod pf_l1_tests {
    use super::*;
    use crate::rtorch::Device;
    fn bits(a: &Tensor, b: &Tensor) -> bool {
        let k = if a.kind() == Kind::Float { Kind::Int } else if a.kind() == Kind::BFloat16 { Kind::Int16 } else { a.kind() };
        a.size() == b.size() && a.kind() == b.kind() && a.view_dtype(k).equal(&b.view_dtype(k))
    }

    /// DS41_PF_HC_FUSE: streams, next input and the three mixes bitwise those of the separate kernels with 8 K slices, for
    /// every shape of the fused kernel; DS41_PF_HC_S8 itself changes nothing up to 1728 rows.
    #[test]
    fn hc_boundary_bitwise_exact() {
        if !crate::rtorch::Cuda::is_available() { return; }
        extern "C" { fn ds41_hc_test(s8: i32, shape: i32); }
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        crate::rtorch::manual_seed(7);
        for (t, rows) in [(65i64, 65i64), (128, 128), (341, 1023), (683, 683), (683, 2048), (1024, 1024), (1024, 2048), (2048, 2048), (1, 2048)] {
            for nw in 1..=3usize {
                let c = pf_hc_case(t, nw, dev);
                if t > 2 { let _ = c.res.get(1).zero_(); for x in &c.xs { let _ = x.get(1).zero_(); } }   // a padding row
                unsafe { ds41_hc_test(0, -1) };
                assert!(c.fused(rows).is_none(), "fused without the 8 slices");
                let (y0, p0, m0) = c.split(rows);
                unsafe { ds41_hc_test(1, -1) };
                let (y, p, m) = c.split(rows);
                assert!(bits(&y, &y0) && bits(&p, &p0));
                let rel = (&m.2 - &m0.2).abs().max().double_value(&[]) / m0.2.abs().max().double_value(&[]);
                if rows <= 1728 { assert!(bits(&m.0, &m0.0) && bits(&m.1, &m0.1) && bits(&m.2, &m0.2), "S8 changed rows={rows}"); } else { assert!(rel < 1e-5, "S8 rel {rel:e}"); }
                for shape in 0..4 {
                    unsafe { ds41_hc_test(1, shape) };
                    let (fy, fp, fm) = c.fused(rows).expect("hc_boundary");
                    assert!(bits(&fy, &y), "y T={t} rows={rows} nw={nw} shape={shape}");
                    assert!(bits(&fp, &p), "pre_out T={t} rows={rows} nw={nw} shape={shape}");
                    assert!(bits(&fm.0, &m.0) && bits(&fm.1, &m.1) && bits(&fm.2, &m.2), "mixes T={t} rows={rows} nw={nw} shape={shape}");
                }
            }
        }
        unsafe { ds41_hc_test(-1, -1) };
    }

    /// DS41_PF_WOA_MX (+ DS41_PF_LT_WOA): native path (m < 256 or LT off) matches act_quant_fp8(bf16) bit for bit;
    /// cuBLASLt direct MXFP8 epilogue (m >= 256) matches dequantized reference & FP64 accuracy, keeps zero padding,
    /// and preserves group independence.
    #[test]
    fn woa_mx_q8_exact_and_accurate() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        crate::rtorch::manual_seed(11);
        let deq_mx = |q: &Tensor, sc: &Tensor| -> Tensor {
            let s = sc.to_kind(Kind::Double) - 127.0;
            q.view_dtype(Kind::Float8e4m3fn).to_kind(Kind::Double)
                * Tensor::full([1], 2.0, (Kind::Double, dev)).pow(&s).repeat_interleave_self_int(32, 1, None)
        };
        let lt_on = std::env::var("DS41_PF_LT_WOA").map(|v| v != "0").unwrap_or(true);
        let min_m: i64 = std::env::var("DS41_PF_LT_MIN_M").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        for m in [65i64, 128, 256, 257, 683, 1024, 2048] {
            for gl in [2i64, 3, 4] {
                let (x, w, s) = pf_woa_case(m, gl, dev);
                let (xq, xs) = act_quant_fp8(&x);
                let (pr, pc) = (m + 2, 4096);
                let (q, sc) = fp8_gemm_mx_grouped_q8_pad(&xq, &xs, &w, &s, 1024, gl, pr, pc).expect("not run");
                let b = fp8_gemm_mx_grouped_bf16(&x, &w, &s, 1024, gl);
                let (bq, bs) = act_quant_fp8(&b);
                let qv = q.narrow(0, 0, m).narrow(1, 0, gl * 1024).contiguous();
                let scv = sc.narrow(0, 0, m).narrow(1, 0, gl * 32).contiguous();
                if !lt_on || m < min_m {
                    assert!(bits(&qv, &bq) && bits(&scv, &bs), "q8 m={m} gl={gl}");
                } else {
                    let dq = deq_mx(&qv, &scv);
                    let db = deq_mx(&bq, &bs);
                    let rel = (&dq - &db).square().sum(Kind::Double).sqrt().double_value(&[])
                        / db.square().sum(Kind::Double).sqrt().double_value(&[]);
                    assert!(rel < 3e-2, "lt q8 vs native m={m} gl={gl}: rel L2 {rel:e}");
                }
                assert!(q.narrow(0, m, 2).count_nonzero(0).sum(Kind::Int64).int64_value(&[]) == 0 && sc.narrow(0, m, 2).count_nonzero(0).sum(Kind::Int64).int64_value(&[]) == 0, "padding rows");
                if gl < 4 { assert!(q.narrow(1, gl * 1024, pc - gl * 1024).sum(Kind::Int64).int64_value(&[]) == 0, "padding columns"); }
                for g in 0..gl {
                    let one = fp8_gemm_mx_grouped_q8_pad(&xq.narrow(1, g * 4096, 4096).contiguous(), &xs.narrow(1, g * 128, 128).contiguous(), &w.narrow(0, g * 1024, 1024), &s.narrow(0, g * 32, 32), 1024, 1, m, 1024).unwrap();
                    let qg = q.narrow(0, 0, m).narrow(1, g * 1024, 1024).contiguous();
                    let sg = sc.narrow(0, 0, m).narrow(1, g * 32, 32).contiguous();
                    if !lt_on || m < min_m {
                        assert!(bits(&one.0, &qg), "group {g}");
                    } else {
                        let d1 = deq_mx(&one.0, &one.1);
                        let dg = deq_mx(&qg, &sg);
                        let rel = (&d1 - &dg).square().sum(Kind::Double).sqrt().double_value(&[])
                            / dg.square().sum(Kind::Double).sqrt().double_value(&[]);
                        assert!(rel < 3e-2, "lt group {g} m={m} gl={gl}: rel L2 {rel:e}");
                    }
                }
                if m <= 257 {
                    // weights as FP64: a unit-scale product through the engine's own dequantization
                    let ws = s.to_kind(Kind::Double) - 127.0;
                    let wd = w.view_dtype(Kind::Float8e4m3fn).to_kind(Kind::Double) * Tensor::full([1], 2.0, (Kind::Double, dev)).pow(&ws).repeat_interleave_self_int(32, 0, None).repeat_interleave_self_int(32, 1, None);
                    let old = fp8_mm_grouped_bf16(&x, &w, &s, 1024, gl);
                    let dq_all = deq_mx(&qv, &scv);
                    let db_all = deq_mx(&bq, &bs);
                    for g in 0..gl {
                        let r = x.narrow(1, g * 4096, 4096).to_kind(Kind::Double).matmul(&wd.narrow(0, g * 1024, 1024).tr());
                        let e = |y: &Tensor| ((y.narrow(1, g * 1024, 1024).to_kind(Kind::Double) - &r).square().sum(Kind::Double) / r.square().sum(Kind::Double)).sqrt().double_value(&[]);
                        let (en, eo, eq, ebq) = (e(&b), e(&old), e(&dq_all), e(&db_all));
                        assert!(en < 5e-3 && en <= 1.5 * eo, "m={m} g={g}: FP8 MMA rel L2 {en:e}, BF16 MMA {eo:e}");
                        assert!(eq < 4e-2 && eq <= 1.25 * ebq, "m={m} g={g}: Q8 MXFP8 rel L2 vs FP64 {eq:e}, native Q8 {ebq:e}");
                    }
                }
            }
        }
    }

    /// Item 3 (DS41_PF_ATTN_HWDQ & DS41_PF_ATTN_STG) + Item 4B (DS41_PF_SH_Q8): strictly L0 bitwise exact!
    #[test]
    fn pf_attn_stg_hwdq_and_sh_q8_bitwise_exact() {
        if !crate::rtorch::Cuda::is_available() { return; }
        extern "C" {
            fn ds41_pf_attn_opts(stg: i32, hwdq: i32);
            fn ds41_test_unpack_ckv_hw(rows: *const std::ffi::c_void, out_sw: *mut std::ffi::c_void, out_hw: *mut std::ffi::c_void, nrows: i32, st: *mut std::ffi::c_void) -> i32;
        }
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        // 1. Exhaustive 256 byte patterns x 254 finite E4M3 scales (excluding 0x7F/0xFF NaN) for unpack_ckv8_hw == unpack_ckv8!
        let mut buf = vec![0u8; 254 * CKV_PACKED_BYTES as usize];
        for (idx_s, sc) in (0u8..=255u8).filter(|&b| b != 0x7F && b != 0xFF).enumerate() {
            let row = &mut buf[idx_s * CKV_PACKED_BYTES as usize..(idx_s + 1) * CKV_PACKED_BYTES as usize];
            for j in 0..256 { row[j] = j as u8; }
            for j in 0..32 { row[256 + j] = sc; }
        }
        let rows_t = Tensor::from_slice(&buf).view([254, CKV_PACKED_BYTES]).to_device(dev);
        let out_sw = Tensor::empty([254, 512], (Kind::Int16, dev));
        let out_hw = Tensor::empty([254, 512], (Kind::Int16, dev));
        assert_eq!(unsafe { ds41_test_unpack_ckv_hw(rows_t.data_ptr(), out_sw.data_ptr(), out_hw.data_ptr(), 254, rs_current_stream()) }, 0);
        assert!(out_sw.equal(&out_hw), "unpack_ckv8_hw != unpack_ckv8 on exhaustive 256x254 E2M1xE4M3 table!");
        // 2. sparse_attn_online_kernel H=16, 24, 32 across T=17, 128 with -1 rows, BF16 / RAQ / RAQ_Q8 outputs!
        crate::rtorch::manual_seed(19);
        let (w_win, clen, k_idx) = (128i64, 640i64, 512i64);
        let ring = Tensor::randn([w_win, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let ckv_p = fp4_pack(&(Tensor::randn([clen, 512], (Kind::Float, dev)) * 2.0).to_kind(Kind::BFloat16), 16, true, CKV_PACKED_BYTES);
        let scale = (512.0f64).powf(-0.5);
        for h in [16i64, 24, 32] {
            let sink = Tensor::randn([h], (Kind::Float, dev));
            for (t, start, all_neg) in [(17i64, 64i64, false), (128, 300, false), (32, 300, true)] {
                let q = Tensor::randn([t, h, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let kv = Tensor::randn([t, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let pos = Tensor::arange_start(start, start + t, (Kind::Int64, dev));
                let mut idx = Tensor::randint(clen, [t, k_idx], (Kind::Int64, dev)) + (w_win + t);
                if all_neg { let _ = idx.fill_(-1); } else { let _ = idx.narrow(1, 0, 17).fill_(-1); let _ = idx.narrow(1, 490, 22).fill_(-1); }
                let freqs = Tensor::randn([t, 512], (Kind::Float, dev));
                let rq0 = Tensor::empty([t, h * 512], (Kind::Uint8, dev));
                let rs0 = Tensor::empty([t, h * 16], (Kind::Uint8, dev));
                unsafe { ds41_pf_attn_opts(0, 0) };
                let r_b = sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, None).unwrap();
                assert!(sparse_attn_into_raq_q8(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, &rq0, &rs0, &pos, &freqs));
                for (stg, hw) in [(0, 1), (1, 0), (1, 1)] {
                    let oq = Tensor::empty([t, h * 512], (Kind::Uint8, dev));
                    let os = Tensor::empty([t, h * 16], (Kind::Uint8, dev));
                    unsafe { ds41_pf_attn_opts(stg, hw) };
                    let o_b = sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, None).unwrap();
                    assert!(sparse_attn_into_raq_q8(&q, [Some(&ring), Some(&kv), Some(&ckv_p)], Some((w_win, start, &pos)), 0, &idx, &sink, scale, &oq, &os, &pos, &freqs));
                    assert!(bits(&r_b, &o_b), "attn bf16 mismatch H={h} T={t} all_neg={all_neg} stg={stg} hw={hw}");
                    assert!(bits(&rq0, &oq) && bits(&rs0, &os), "attn q8 mismatch H={h} T={t} all_neg={all_neg} stg={stg} hw={hw}");
                }
            }
        }
        unsafe { ds41_pf_attn_opts(-1, -1) };
        // 3. Item 4B: swiglu_quant_fp8 + fp8_gemm_mx_q_into == swiglu_quant + fp8_gemm_mx_into bitwise!
        for (m, inter) in [(65i64, 768i64), (683, 1152)] {
            let gu = Tensor::randn([m, inter * 2], (Kind::Float, dev));
            let w2 = Tensor::randint(120, [5120, inter], (Kind::Uint8, dev));
            let s2 = Tensor::full([5120 / 32, inter / 32], 120, (Kind::Uint8, dev));
            let y0 = Tensor::empty([m, 5120], (Kind::Float, dev));
            let y1 = Tensor::empty([m, 5120], (Kind::Float, dev));
            fp8_gemm_mx_into(&swiglu_quant(&gu, 10.0), &w2, &s2, &y0);
            let (hq, hs) = swiglu_quant_fp8(&gu, 10.0);
            fp8_gemm_mx_q_into(&hq, &hs, &w2, &s2, &y1);
            assert!(bits(&y0, &y1), "sh_q8 mismatch m={m} inter={inter}");
        }
    }

    #[test]
    fn compress_r2_win_commit_table_and_eager_ws_0ulp() {
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        crate::rtorch::manual_seed(43);
        let bits = |a: &Tensor, b: &Tensor| a.contiguous().view_dtype(Kind::Uint8).equal(&b.contiguous().view_dtype(Kind::Uint8));

        // 1. Single & batched compress_r2_rmsn across all (pre, t) edge cases + >32 items multi-chunk launch
        let w = Tensor::randn([512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let eps = 1e-6f64;
        let cases: &[(i64, i64)] = &[
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
            (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
            (0, 5), (1, 6), (0, 6), (1, 5),
        ];
        let mut projs = Vec::new();
        let mut ks_ref = Vec::new();
        let mut ss_ref = Vec::new();
        let mut ks_got = Vec::new();
        let mut ss_got = Vec::new();
        let mut ks_orig = Vec::new();
        let mut ss_orig = Vec::new();
        let mut ref_lats = Vec::new();
        let mut items = Vec::new();
        let mut bak_cnt = 0i64;
        for &(pre, t) in cases {
            let ng = (pre + t) / 2;
            let rem = pre + t - ng * 2;
            if pre == 1 && rem == 1 { bak_cnt += 1; }
        }
        let bak_buf = Tensor::empty([bak_cnt, 2, 512], (Kind::Float, dev));
        let mut bak_slots: Vec<Option<i64>> = Vec::new();
        let mut bak_i = 0i64;
        let mut tot_ng = 0i64;
        for (ci, &(pre, t)) in cases.iter().enumerate() {
            let proj = Tensor::randn([t, 1024], (Kind::Float, dev));
            let k0 = Tensor::randn([2, 512], (Kind::Float, dev));
            let s0 = Tensor::randn([2, 512], (Kind::Float, dev));
            ks_orig.push(k0.copy());
            ss_orig.push(s0.copy());
            ks_ref.push(k0.copy());
            ss_ref.push(s0.copy());
            ks_got.push(k0.copy());
            ss_got.push(s0.copy());

            let (kv, sc) = (proj.narrow(1, 0, 512), proj.narrow(1, 512, 512));
            let kv_all = Tensor::cat(&[ks_ref[ci].narrow(0, 0, pre), kv], 0);
            let sc_all = Tensor::cat(&[ss_ref[ci].narrow(0, 0, pre), sc], 0);
            let ng = (pre + t) / 2;
            let rem = pre + t - ng * 2;
            if rem > 0 {
                let _ = ks_ref[ci].narrow(0, 0, rem).copy_(&kv_all.narrow(0, ng * 2, rem));
                let _ = ss_ref[ci].narrow(0, 0, rem).copy_(&sc_all.narrow(0, ng * 2, rem));
            }
            if ng > 0 {
                let kvg = kv_all.narrow(0, 0, ng * 2).view([ng, 2, 512]);
                let scg = sc_all.narrow(0, 0, ng * 2).view([ng, 2, 512]).softmax(1, Kind::Float);
                let lat = (kvg * scg).sum_dim_intlist([1].as_slice(), false, Kind::Float);
                ref_lats.push(rms_norm(&lat.to_kind(Kind::BFloat16), &w, eps));
            }

            let p_base = proj.data_ptr() as *const f32;
            let ks_p = ks_got[ci].data_ptr() as *mut f32;
            let ss_p = ss_got[ci].data_ptr() as *mut f32;
            let (ks_bak, ss_bak) = if pre == 1 && rem == 1 {
                let idx = bak_i;
                bak_i += 1;
                bak_slots.push(Some(idx));
                (bak_buf.get(idx).narrow(0, 0, 1).data_ptr() as *mut f32, bak_buf.get(idx).narrow(0, 1, 1).data_ptr() as *mut f32)
            } else {
                bak_slots.push(None);
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            let rem_kv = unsafe { p_base.add(((t - 1) * 1024) as usize) };
            let rem_sc = unsafe { p_base.add(((t - 1) * 1024 + 512) as usize) };
            if ng == 0 {
                if rem == 1 {
                    items.push(CompR2Item {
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
                    items.push(CompR2Item {
                        kv0, sc0, kv1, sc1,
                        ks_dst: if do_rem { ks_p } else { std::ptr::null_mut() },
                        ss_dst: if do_rem { ss_p } else { std::ptr::null_mut() },
                        kv_rem: if do_rem { rem_kv } else { std::ptr::null() },
                        sc_rem: if do_rem { rem_sc } else { std::ptr::null() },
                        ks_bak: if do_rem { ks_bak } else { std::ptr::null_mut() },
                        ss_bak: if do_rem { ss_bak } else { std::ptr::null_mut() },
                        out_row: (tot_ng + g) as i32, _pad: 0,
                    });
                }
                tot_ng += ng;
            }
            projs.push(proj);
        }
        assert!(items.len() > 32, "expected >32 items to exercise multi-chunk launch");
        let got_all = compress_r2_rmsn(&items, &w, eps, tot_ng, dev);
        let ref_all = Tensor::cat(&ref_lats, 0);
        assert!(bits(&got_all, &ref_all), "compress_r2_rmsn latent 0-ULP mismatch");
        for (ci, &(pre, t)) in cases.iter().enumerate() {
            assert!(bits(&ks_got[ci].narrow(0, 0, 1), &ks_ref[ci].narrow(0, 0, 1)), "cstate ks[0] mismatch case {ci} (pre={pre}, t={t})");
            assert!(bits(&ss_got[ci].narrow(0, 0, 1), &ss_ref[ci].narrow(0, 0, 1)), "cstate ss[0] mismatch case {ci} (pre={pre}, t={t})");
            if let Some(idx) = bak_slots[ci] {
                assert!(bits(&bak_buf.get(idx).narrow(0, 0, 1), &ks_orig[ci].narrow(0, 0, 1)), "ks_bak mismatch case {ci}");
                assert!(bits(&bak_buf.get(idx).narrow(0, 1, 1), &ss_orig[ci].narrow(0, 0, 1)), "ss_bak mismatch case {ci}");
            }
        }
        // Tail-only (out_rows == 0)
        let proj1 = Tensor::randn([1, 1024], (Kind::Float, dev));
        let ks1 = Tensor::zeros([2, 512], (Kind::Float, dev));
        let ss1 = Tensor::zeros([2, 512], (Kind::Float, dev));
        let p1 = proj1.data_ptr() as *const f32;
        let tail_item = [CompR2Item {
            kv0: std::ptr::null(), sc0: std::ptr::null(), kv1: std::ptr::null(), sc1: std::ptr::null(),
            ks_dst: ks1.data_ptr() as *mut f32, ss_dst: ss1.data_ptr() as *mut f32,
            kv_rem: p1, sc_rem: unsafe { p1.add(512) },
            ks_bak: std::ptr::null_mut(), ss_bak: std::ptr::null_mut(), out_row: -1, _pad: 0,
        }];
        let empty_y = compress_r2_rmsn(&tail_item, &w, eps, 0, dev);
        assert_eq!(empty_y.size(), [0, 512]);
        assert!(bits(&ks1.narrow(0, 0, 1), &proj1.narrow(1, 0, 512)));
        assert!(bits(&ss1.narrow(0, 0, 1), &proj1.narrow(1, 512, 512)));

        // 2. WinCommitTable across 4 layers x 8 seqs (total = 24) 0-ULP vs per-seq win_commit
        let (nl, nseq, w_c) = (4usize, 8usize, 64i64);
        let key = [1usize, 3, 5, 2, 4, 1, 6, 2];
        let total: i64 = key.iter().sum::<usize>() as i64;
        let rings_tbl: Vec<Vec<Tensor>> = (0..nl).map(|_| (0..nseq).map(|_| Tensor::zeros([w_c, 512], (Kind::BFloat16, dev))).collect()).collect();
        let rings_ref: Vec<Vec<Tensor>> = (0..nl).map(|_| (0..nseq).map(|_| Tensor::zeros([w_c, 512], (Kind::BFloat16, dev))).collect()).collect();
        let mut flat_ptrs = Vec::with_capacity(nl * total as usize);
        for l in 0..nl {
            for b in 0..nseq {
                let p = rings_tbl[l][b].data_ptr() as u64;
                for _ in 0..key[b] { flat_ptrs.push(p); }
            }
        }
        let pos_v: Vec<i64> = (0..nseq).flat_map(|b| (100 + b as i64 * 17)..(100 + b as i64 * 17 + key[b] as i64)).collect();
        let pos_t = upload_i64(&pos_v, dev);
        let kvs: Vec<Tensor> = (0..nl).map(|_| Tensor::randn([total, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16)).collect();
        {
            let wt = WinCommitTable::upload(&flat_ptrs, dev);
            for l in 0..nl {
                win_commit_rows(wt.layer_ptr(l, total as usize), &kvs[l], &pos_t, w_c);
            }
        }
        for l in 0..nl {
            let mut off = 0i64;
            for b in 0..nseq {
                let k = key[b] as i64;
                win_commit(&rings_ref[l][b], &kvs[l].narrow(0, off, k), &pos_t.narrow(0, off, k));
                assert!(bits(&rings_tbl[l][b], &rings_ref[l][b]), "WinCommitTable 0-ULP mismatch layer={l} seq={b}");
                off += k;
            }
        }

        // 3. eager_attn_ws reuse across growing & shrinking (T, H)
        let ring = Tensor::randn([128, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
        let ckv = fp4_pack(&Tensor::randn([256, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16), 16, true, CKV_PACKED_BYTES);
        let freqs = Tensor::randn([32], (Kind::Float, dev));
        let scale = (512.0f64).powf(-0.5);
        for &(t, h) in &[(1i64, 16i64), (24, 24), (6, 24), (16, 16), (1, 24)] {
            let q = Tensor::randn([t, h, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let kv = Tensor::randn([t, 512], (Kind::Float, dev)).to_kind(Kind::BFloat16);
            let pos = Tensor::arange_start(300, 300 + t, (Kind::Int64, dev));
            let idx = Tensor::randint(256, [t, 128], (Kind::Int64, dev)) + (128 + t);
            let sink = Tensor::randn([h], (Kind::Float, dev));
            let oq = Tensor::empty([t, h * 512], (Kind::Uint8, dev));
            let os = Tensor::empty([t, h * 16], (Kind::Uint8, dev));
            assert!(sparse_attn_into_raq_q8(&q, [Some(&ring), Some(&kv), Some(&ckv)], Some((128, 300, &pos)), 0, &idx, &sink, scale, &oq, &os, &pos, &freqs));
            let o_bf = sparse_attn_into(&q, [Some(&ring), Some(&kv), Some(&ckv)], Some((128, 300, &pos)), 0, &idx, &sink, scale, None).unwrap();
            let (rq, rs) = rope_act_quant_q8(&o_bf, &pos, &freqs, 64, true);
            assert!(bits(&oq, &rq) && bits(&os, &rs), "eager_attn_ws reuse 0-ULP mismatch T={t} H={h}");
        }
    }
}
