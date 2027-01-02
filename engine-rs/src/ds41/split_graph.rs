//! Optional second route through the TP2 layer graph on cold misses.
//! Routing, eviction, NVMe and scatter remain outside capture. The hot
//! snapshot and the full slot map reuse one address on the main stream.
//! A graph reads the table at execution, never frozen host decisions.
use super::super::{expert_cache, kern, mem};
use super::{
    ar_b16_wire, ar_bf16, moe_ar_b16_on, moe_slot_ar, ordered_moe, prof, CacheGraph, Model, DEFER_AR,
};
use crate::rtorch::{Kind, Tensor};
use crate::tp::graph::{begin_pool, end, Owned};

pub(super) struct PairGraphs {
    // Drop the graphs before their retained device addresses.
    layers: Vec<(Owned, Owned, Option<Owned>)>,
    early: bool,
    _scratch: kern::MoeRows,
    diag: Option<[Tensor; 2]>,
}

impl Model {
    pub(super) fn capture_pairs(
        &self,
        v: &[[Tensor; 9]],
        pre: &[Option<(Tensor, Tensor)>],
        rows: i64,
    ) -> Option<PairGraphs> {
        let cache = self.expert_cache.as_ref()?;
        if self.sp.world != 2
            || !expert_cache::split_verify_on()
            || !expert_cache::union_map()
            || !moe_ar_b16_on()
            || DEFER_AR.with(|b| b.get())
            || !(1..=32).contains(&rows)
            || v.is_empty()
            || super::debug_rows()
        {
            return None;
        }
        let (check, early) = match std::env::var("DS41_EXPERT_SPLIT_GRAPH").as_deref() {
            Ok("1") => (false, false),
            Ok("check") => (true, false),
            Ok("early") => (false, true),
            Ok("audit") => (true, true),
            _ => return None,
        };
        if early && !cache.may_issue_hot(rows) {
            return None;
        }
        let il = self.sp.i1 - self.sp.i0;
        let e = self.c.n_experts;
        let pool = cache.pool_ptrs();
        let scratch = kern::MoeRows::split_scratch(rows, il, self.c.n_active, e, self.dev)?;
        let diag: Option<[Tensor; 2]> =
            check.then(|| std::array::from_fn(|_| Tensor::empty([rows, 5120], (Kind::BFloat16, self.dev))));
        let mut layers = Vec::with_capacity(v.len());
        assert_eq!(v.len(), self.layers.len());
        for (i, t) in v.iter().enumerate() {
            let slots = cache.slot_dev(self.layers[i].id);
            begin_pool(mem::GRAPH_POOL).expect("capture hot");
            let mut out = scratch.capture_split_hot(t, pool, slots);
            end().expect("end hot");
            let hot = Owned::take();
            begin_pool(mem::GRAPH_POOL).expect("capture cold");
            out.append_cold(&t[0], &t[1], &t[2], &t[3], pool, slots);
            let finish = |out: kern::MoeRows| {
                let y = out.combine_all(&t[4], true);
                if let Some([actual, reference]) = &diag {
                    // Compare the local contribution without another collective:
                    // the two ranks need not have completed prefetch together.
                    let full =
                        kern::moe_mx_q_slot_b16(&t[0], &t[1], &t[2], &t[3], pool, slots, il, e, Some(&t[4]))
                            .unwrap();
                    let _ = actual.shallow_clone().copy_(&y);
                    let _ = reference.shallow_clone().copy_(&full);
                }
                let reduced = ar_b16_wire(&y).unwrap_or_else(|| ar_bf16(y.to_kind(Kind::Float).contiguous()));
                CacheGraph::write_output(&reduced, t, &pre[i]);
            };
            finish(out);
            end().expect("end cold");
            let cold = Owned::take();
            let ready = early.then(|| {
                begin_pool(mem::GRAPH_POOL).expect("capture hot-only combine");
                finish(scratch.readout());
                end().expect("end hot-only combine");
                Owned::take()
            });
            layers.push((hot, cold, ready));
        }
        eprintln!(
            "[ds41-cache] captured {} split pairs for {rows} rows, check={check} early={early}",
            layers.len()
        );
        Some(PairGraphs {
            layers,
            early,
            _scratch: scratch,
            diag,
        })
    }

    // The routing graph has already produced the true expert indices on
    // the GPU. Don't wait for its host copy to start computing hits.
    // Refresh only maps that lost entries since their last upload.
    pub(super) fn issue_hot(&self, cg: &CacheGraph, i: usize) -> bool {
        let Some(g) = &cg.pairs else { return false };
        if !g.early {
            return false;
        }
        self.expert_cache.as_ref().unwrap().prepare_hot(self.layers[i].id);
        prof("graph.hot_early", || g.layers[i].0.replay());
        true
    }

    pub(super) fn finish_pairs(cg: &CacheGraph, i: usize, append: bool) {
        let g = cg.pairs.as_ref().expect("captured hot phase");
        let (_, c, ready) = &g.layers[i];
        if append {
            prof("graph.pair_cold", || c.replay());
        } else {
            prof("graph.pair_ready", || {
                ready.as_ref().expect("hot-only graph").replay()
            });
        }
        if let Some([actual, reference]) = &g.diag {
            let n = actual.numel() * 2;
            let mut a = vec![0; n];
            let mut b = vec![0xff; n];
            actual.copy_data_u8(&mut a, n);
            reference.copy_data_u8(&mut b, n);
            let bad = a.iter().zip(&b).filter(|(l, r)| l != r).count();
            assert_eq!(bad, 0, "split graph reference mismatch, layer {i}");
            eprintln!(
                "[ds41-cache] verified split graph layer={i} append={append} rows={} bytes={n}",
                cg.total_rows
            );
        }
    }

    pub(super) fn run_pairs<'a>(
        &self,
        cg: &CacheGraph,
        i: usize,
        hot: &Tensor,
        wave: Option<expert_cache::VerifyWave>,
        finish: impl FnOnce(Option<(expert_cache::VerifyWave, &mut dyn FnMut(&Tensor, kern::WaveStep))>) -> &'a Tensor,
    ) -> Option<Tensor> {
        let cache = self.expert_cache.as_ref().unwrap();
        let full = cache.slot_dev(self.layers[i].id);
        if let Some(g) = &cg.pairs {
            let h = &g.layers[i].0;
            assert_eq!(hot.data_ptr(), full.data_ptr());
            if !g.early {
                prof("graph.pair_hot", || h.replay());
            }
            let cold = prof("moe.excache", || finish(None));
            assert_eq!(cold.data_ptr(), full.data_ptr());
            Self::finish_pairs(cg, i, true);
            return None;
        }
        let v = &cg.vsplit_t[i];
        let il = self.sp.i1 - self.sp.i0;
        let e = self.c.n_experts;
        let pool = cache.pool_ptrs();
        // Captured pairs above own their scratch until replay. Only an
        // eager ordered split can submit an arrival-dependent number of
        // local kernels. Both paths combine once, then issue the same AR.
        let wave = wave.filter(|_| {
            super::ordered_split()
                && self.sp.world == 2
                && self.c.n_active == 6
                && e == 384
                && il == 1152
        });
        let m = if let Some(target) = wave {
            let rows = kern::wave_parts(&v[0], &v[1], &v[2], &v[3], pool, hot, il, |submit| {
                prof("moe.excache", || finish(Some((target, submit))));
            });
            super::ordered_combine(rows, &v[4], Some(self.sp.world), cg.total_rows)
        } else if super::ordered_split() {
            ordered_moe(
                &v[0],
                &v[1],
                &v[2],
                &v[3],
                pool,
                hot,
                full,
                il,
                e,
                &v[4],
                Some(self.sp.world),
                || finish(None),
            )
        } else {
            let y = prof("moe.verify_hot", || {
                kern::moe_mx_q_slot(&v[0], &v[1], &v[2], &v[3], pool, hot, il, e, Some(&v[4]))
            });
            let cold = prof("moe.excache", || finish(None));
            prof("moe.verify_cold", || {
                moe_slot_ar(
                    &self.sp.world,
                    &v[0],
                    &v[1],
                    &v[2],
                    &v[3],
                    pool,
                    cold,
                    il,
                    e,
                    Some(&y),
                )
            })
        };
        CacheGraph::write_output(&m, v, &cg.vsplit_pre[i]);
        Some(m)
    }
}
impl CacheGraph {
    fn write_output(m: &Tensor, t: &[Tensor; 9], pre: &Option<(Tensor, Tensor)>) {
        if let Some((fp, hp)) = pre {
            Model::hc_post_pre_into(m, &t[5], &t[6], &t[7], fp, &t[8], hp);
        } else {
            Model::hc_post_into(m, &t[5], &t[6], &t[7], &t[8]);
        }
    }
}