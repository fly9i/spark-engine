// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Reuse only the position-independent start of layer zero. The same
//! token always has four identical streams and the [1,0,0,0] input mix.
//! For the projection keep the original M, row order and padding, since
//! even two positions inside one MX GEMM can select different sums.
use super::super::kern;
use super::{embed_pages::Pages, gate_cnt, ops_fused, prof, Fp8W, Kind, Layer, Model, SpPart, Tensor};
use std::sync::{Once, OnceLock};

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_EMBED_FIRST").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        Ok("2") => 3,
        Ok("check2") => 4,
        _ => 0,
    })
}
pub(super) fn checking() -> bool {
    matches!(mode(), 2 | 4)
}

pub(super) struct Embeddings {
    pub residuals: Vec<super::super::kern::HcStreams>,
    pub dict: Option<(Pages, Tensor)>,
}

pub(super) struct First {
    p: Pages,
    map: Tensor,
    pre: Tensor,
    post: Tensor,
    comb: Tensor,
    x: Tensor,
    scale: Tensor,
    count: Option<Tensor>,
    dense: Option<Tensor>,
    queries: Option<Queries>,
}

pub(super) struct Values {
    pub pre: Tensor,
    pub post: Tensor,
    pub comb: Tensor,
    pub qakv: Tensor,
}
fn same(a: &Tensor, b: &Tensor, what: &str, batch: usize) {
    assert_eq!(a.size(), b.size());
    assert_eq!(a.kind(), b.kind());
    assert!(
        a.contiguous()
            .view_dtype(Kind::Uint8)
            .equal(&b.contiguous().view_dtype(Kind::Uint8)),
        "first layer {what} mismatch on piece {batch}"
    );
}

impl First {
    pub(super) fn new(
        m: &Model,
        layer: &Layer,
        parts: &[SpPart],
        (p, table): (Pages, Tensor),
    ) -> Option<Self> {
        if layer.id != 0
            || layer.engram.is_some()
            || !ops_fused()
            || (m.c.hc, m.c.dim) != (4, 5120)
            || (table.size()[0] < p.live || table.kind() != Kind::BFloat16)
        {
            return None;
        }
        let dev = m.dev;
        let c = &m.c;
        let dense = || {
            // A single inactive slot for padded lanes. Keep the wide
            // two-row kernel even for one repeated token.
            let h = Tensor::zeros([p.live + 1, 5120], (Kind::BFloat16, dev));
            h.narrow(0, 0, p.live).copy_(&table.narrow(0, 0, p.live));
            let h = h.unsqueeze(1).repeat([1, 4, 1]);
            let pm = Tensor::zeros([p.live + 1, 4], (Kind::Float, dev));
            let _ = pm.narrow(0, 0, p.live).narrow(1, 0, 1).fill_(1.);
            let (pre, post, comb) = kern::hc_mix_as(
                &h,
                parts[0].1,
                &layer.hc.attn_fn,
                &layer.hc.attn_scale,
                &layer.hc.attn_base,
                c.norm_eps,
                c.hc_eps,
                c.hc_iters,
            )?;
            let hp = Model::hc_pre(&h, &pm);
            Some((pre, post, comb, hp))
        };
        let indexed = kern::indexed_hc();
        let reuse = if indexed >= 2 && super::hc_fused() {
            kern::hc_seed(
                &table, p.live, parts[0].1, &layer.hc.attn_fn, &layer.hc.attn_scale, &layer.hc.attn_base,
                c.norm_eps, c.hc_eps, c.hc_iters,
            )
        } else {
            None
        };
        let (pre, post, comb, hp) = if let Some(v) = reuse {
            if indexed == 2 {
                let (a, b, d, e) = dense().expect("first layer seed reference");
                same(&a, &v.0, "seed pre", 0);
                same(&b, &v.1, "seed post", 0);
                same(&d, &v.2, "seed comb", 0);
                same(&e, &v.3, "seed activations", 0);
            }
            static NOTE: Once = Once::new();
            NOTE.call_once(|| {
                eprintln!("[ds41-embed-first] shared sum of squares live={} check={}", p.live, indexed == 2);
            });
            v
        } else {
            dense()?
        };
        let (args, count) = if let Some(cl) = crate::ablate::clamp() {
            let (args, count) = cl.first_scratch(&layer.attn_norm, p.live)?;
            (Some(args), count)
        } else {
            (None, None)
        };
        let (_, x, scale) = kern::rms_norm_cl_q8(
            &hp.narrow(0, 0, p.live),
            &layer.attn_norm,
            c.norm_eps,
            args.as_ref(),
            (p.live + 1).max(66),
            false,
        )?;
        let map = kern::upload_i64(&p.pos, dev);
        static NOTE: Once = Once::new();
        NOTE.call_once(|| {
            eprintln!(
                "[ds41-embed-first] rank{} mode={} parts={} real={} padded={} unique={} count={}",
                m.sp.rank,
                mode(),
                p.parts,
                p.real,
                p.padded,
                p.live,
                count.is_some()
            )
        });
        Some(Self {
            p,
            map,
            pre,
            post,
            comb,
            x,
            scale,
            count,
            dense: None,
            queries: None,
        })
    }

    pub(super) fn verify_input(&self, b: usize, x: &Tensor, s: &Tensor) {
        if b >= self.p.parts {
            return;
        }
        let l = self.p.padded;
        let map = self.map.narrow(0, b as i64 * l, l);
        same(&self.x.index_select(0, &map), x, "activation", b);
        same(&self.scale.index_select(0, &map), s, "scale", b);
    }

    pub(super) fn piece(&self, b: usize, part: SpPart, w: &Fp8W) -> Option<Values> {
        if b >= self.p.parts {
            return None;
        }
        let (a, _, l, lo, nr) = part;
        let index = self.map.narrow(0, b as i64 * l, l);
        let select = |x: &Tensor| x.index_select(0, &index);
        let qakv = if let Some(qa) = &self.dense {
            qa.narrow(0, b as i64 * l, l)
        } else {
            prof("attn.qkv", || w.mm_bf16_q(&select(&self.x), &select(&self.scale)))?
        };
        if let Some(scratch) = &self.count {
            let mut out = gate_cnt().expect("first count").narrow(0, a + lo, nr);
            let wanted = scratch.index_select(0, &index.narrow(0, 0, nr));
            if checking() {
                same(&out, &wanted, "gate", b);
            } else {
                out.copy_(&wanted);
            }
        }
        Some(Values {
            pre: select(&self.pre),
            post: select(&self.post),
            comb: select(&self.comb),
            qakv,
        })
    }
}
impl Values {
    pub(super) fn verify(&self, b: usize, pre: &Tensor, post: &Tensor, comb: &Tensor, qakv: &Tensor) {
        same(&self.pre, pre, "pre", b);
        same(&self.post, post, "post", b);
        same(&self.comb, comb, "comb", b);
        same(&self.qakv, qakv, "QAKV", b);
        eprintln!("[ds41-embed-first] checked part={b} rows={}", pre.size()[0]);
    }
}

// WQ_B is ten times wider than the first Q slice. Project just the
// verified rows, in whole original-sized blocks. Attention reads the
// resulting table in place and still rotates at the original positions.
struct Queries {
    table: Tensor,
    ord: Tensor,
}
impl First {
    pub(super) fn prepare_queries(&mut self, m: &Model, layer: &Layer, w: &Fp8W, qb: &Fp8W) {
        use super::{mx_gemv_ok, toa};
        let c = &m.c;
        let p = &self.p;
        let l = p.padded;
        let n = p.real;
        let total = p.parts as i64 * l;
        if mode() < 3
            || total > 32768
            || p.live > 4 * n
            || (p.live + n - 1) / n >= p.parts as i64
            || (c.q_lora, c.head_dim, c.n_heads, c.rope_dim, c.window) != (1280, 512, 64, 64, 128)
            || w.w.size() != [1792, 5120]
            || w.c7.is_some()
            || w.fp4.is_some()
            || qb.w.size() != [32768, 1280]
            || qb.c7.is_some()
            || qb.fp4.is_some()
            || mx_gemv_ok(n, 1280, 32768)
            || toa::rope_mode() == toa::Mode::Full
            || !super::decode_norm_q8_on()
            || !toa::compact_query_on()
            || std::env::var("DS41_ATTN_WINDOW").as_deref() != Ok("1")
            || std::env::var("DS41_ATTN_DIRECT_Q8").as_deref() != Ok("1")
            || std::env::var("DS41_ATTN_WINDOW_REDUCE").as_deref() == Ok("1")
        {
            return;
        }
        let dev = m.dev;
        let qa = Tensor::empty([total, 1792], (Kind::BFloat16, dev));
        for b in 0..p.parts as i64 {
            let rows = self.map.narrow(0, b * l, l);
            let x = self.x.index_select(0, &rows);
            let scales = self.scale.index_select(0, &rows);
            kern::fp8_gemm_mx_q_bf16_into(&x, &scales, &w.w, &w.s, &qa.narrow(0, b * l, l));
        }
        self.dense = Some(qa.shallow_clone());
        self.queries = self.plan_queries(m, layer, &qa, qb);
    }
    fn plan_queries(&self, m: &Model, layer: &Layer, qa: &Tensor, qb: &Fp8W) -> Option<Queries> {
        use super::toa;
        use std::ffi::c_void;
        extern "C" {
            fn ds41_first_query_map(
                qa: *const c_void,
                index: *const c_void,
                first: *const c_void,
                flags: *mut c_void,
                ord: *mut c_void,
                source: *mut c_void,
                count: *mut c_void,
                m: i32,
                padded: i32,
                real: i32,
                live: i32,
                st: *mut c_void,
            ) -> i32;
            fn ds41_first_query_gemm(
                x: *const c_void,
                s: *const c_void,
                w: *const c_void,
                ws: *const c_void,
                y: *mut c_void,
                m: i32,
                st: *mut c_void,
            ) -> i32;
        }
        let p = &self.p;
        let n = p.real;
        let total = qa.size()[0];
        let dev = m.dev;
        let mut refs = vec![-1i64; p.live as usize];
        for (i, &slot) in p.pos.iter().enumerate() {
            if i % (p.padded as usize) < n as usize {
                let r = &mut refs[slot as usize];
                if *r < 0 {
                    *r = i as i64;
                }
            }
        }
        assert!(refs.iter().all(|&r| r >= 0));
        let first = kern::upload_i64(&refs, dev);
        let flags = Tensor::empty([total], (Kind::Int, dev));
        let source = Tensor::empty([total], (Kind::Int64, dev));
        let ord = source.empty_like();
        let count = Tensor::empty([1], (Kind::Int, dev));
        let rc = unsafe {
            ds41_first_query_map(
                qa.data_ptr(),
                self.map.data_ptr(),
                first.data_ptr(),
                flags.data_ptr(),
                ord.data_ptr(),
                source.data_ptr(),
                count.data_ptr(),
                total as i32,
                p.padded as i32,
                n as i32,
                p.live as i32,
                kern::rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "first Q map");
        // One small read before any deferred gather starts. Bound the
        // dictionary, and keep all original projections on rejection.
        let rows = count.int64_value(&[0]);
        assert!(
            (p.live..=p.parts as i64 * n).contains(&rows),
            "bad Q dictionary size {rows}"
        );
        let tiles = (rows + n - 1) / n;
        if tiles >= p.parts as i64 || tiles > 4 {
            return None;
        }
        let q = Tensor::empty([tiles * n, 32768], (Kind::BFloat16, dev));
        for i in 0..tiles {
            let qkv = qa.index_select(0, &source.narrow(0, i * n, n));
            let qin = qkv.narrow(1, 0, 1280);
            let qry = toa::Query::new(&qin, &layer.attn.q_norm, m.c.norm_eps, qb, None);
            let toa::Query::Quantized {
                bytes,
                scales,
                reference,
            } = &qry
            else {
                return None;
            };
            let dest = q.narrow(0, i * n, n);
            let rc = unsafe {
                ds41_first_query_gemm(
                    bytes.data_ptr(),
                    scales.data_ptr(),
                    qb.w.data_ptr(),
                    qb.s.data_ptr(),
                    dest.data_ptr(),
                    n as i32,
                    kern::rs_current_stream(),
                )
            };
            if rc == 1 {
                return None;
            }
            assert_eq!(rc, 0, "first Q projection");
            if let Some(qr) = reference {
                same(&dest, &qb.mm(qr), "compact Q", i as usize);
            }
        }
        static NOTE: Once = Once::new();
        let note = || {
            eprintln!(
                "[ds41-embed-query] rank{} parts={} nr={} tokens={} exceptions={} tiles={}",
                m.sp.rank,
                p.parts,
                n,
                p.live,
                rows - p.live,
                tiles
            )
        };
        if checking() {
            note();
        } else {
            NOTE.call_once(note);
        }
        Some(Queries {
            table: q.view([tiles * n, 64, 512]),
            ord,
        })
    }

    pub(super) fn query(&self, b: usize) -> Option<(Tensor, Tensor)> {
        if b >= self.p.parts {
            return None;
        }
        let q = self.queries.as_ref()?;
        Some((
            q.table.shallow_clone(),
            q.ord.narrow(0, b as i64 * self.p.padded, self.p.real),
        ))
    }
}

pub(super) fn check_q(b: usize, q: &Tensor, table: &Tensor, index: &Tensor) {
    same(q, &table.index_select(0, index), "unrotated Q", b);
}
