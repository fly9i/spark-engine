// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Each selected owner row travels directly from the final residual,
//! pre-mix and gate into its final position. There is one RDMA sequence
//! for all three objects. No rank-local pack or gathered padding tensor.
use super::{
    ced_gather, ced_runs, gate_cnt, prof, sp_end_sparse, HcStreams, Kind, Model, Seq, SpPart,
    Tensor,
};
use std::ffi::c_void;
use std::ptr::null;
use std::sync::Once;

#[repr(C)]
struct Run {
    h: *const c_void,
    pm: *const c_void,
    cnt: *const c_void,
    rank: i32,
    len: i32,
}

pub(super) struct Side {
    pub pm: Tensor,
    pub cnt: Option<Tensor>,
}

pub(super) fn plan(
    m: &Model,
    seq: &Seq,
    parts: &[SpPart],
    groups: &[(i64, i64)],
) -> Option<ced_runs::Plan> {
    let world = m.sp.world;
    // Legacy gate semantics depend on rows outside the live windows.
    if ced_gather::mode() < 3
        || !sp_end_sparse()
        || !matches!(world, 2 | 3)
        || (m.c.hc, m.c.dim) != (4, 5120)
        || !super::super::kern::inv_cnt_on()
    {
        return None;
    }
    let p = ced_runs::plan(world, seq.pos, parts, groups, &seq.ck_req, m.c.window);
    (p.runs.len() <= 128 && p.rows.len() <= 1 << 20).then_some(p)
}

pub(super) fn gather(
    m: &Model,
    plan: ced_runs::Plan,
    parts: &[SpPart],
    hs: &[HcStreams],
    pms: &[Tensor],
) -> ((Tensor, Vec<i64>), Side) {
    extern "C" {
        fn rs_ds41_ced_stream(
            runs: *const Run,
            nr: i32,
            world: i32,
            rows: i32,
            h: *mut c_void,
            pm: *mut c_void,
            cnt: *mut c_void,
        ) -> i32;
    }
    let gate = gate_cnt();
    let at = |x: &Tensor, i: i64, len: i64, k: Kind, stride: i64| {
        assert!(x.kind() == k && x.is_contiguous() && x.stride()[0] == stride);
        x.narrow(0, i, len).data_ptr().cast_const()
    };
    let runs: Vec<Run> = plan
        .runs
        .iter()
        .map(|r| {
            let mut desc = Run {
                h: null(),
                pm: null(),
                cnt: null(),
                rank: r.rank as i32,
                len: r.len as i32,
            };
            if r.rank == m.sp.rank {
                let (a, _, _, lo, nr) = parts[r.part];
                assert!(r.local >= 0 && r.len > 0 && r.local + r.len <= nr);
                desc.h = at(hs[r.part].dense(), r.local, r.len, Kind::BFloat16, 4 * 5120);
                desc.pm = at(&pms[r.part], r.local, r.len, Kind::Float, 4);
                if let Some(cnt) = &gate {
                    desc.cnt = at(cnt, a + lo + r.local, r.len, Kind::Int, 1);
                }
            }
            desc
        })
        .collect();
    let n = plan.rows.len() as i64;
    let h = Tensor::empty([n, 4, 5120], (Kind::BFloat16, m.dev));
    let pm = Tensor::empty([n, 4], (Kind::Float, m.dev));
    let cnt = gate
        .as_ref()
        .map(|_| Tensor::empty([n], (Kind::Int, m.dev)));
    static NOTE: Once = Once::new();
    NOTE.call_once(|| {
        eprintln!(
            "[ds41-ced-stream] rank{} mode={} counts={:?} runs={} gate={}",
            m.sp.rank,
            ced_gather::mode(),
            plan.counts,
            runs.len(),
            gate.is_some()
        )
    });
    // The source tensors remain alive until on_comm joins the current
    // stream. Host descriptors are copied into launch parameters.
    let rc = prof("allreduce", || unsafe {
        rs_ds41_ced_stream(
            runs.as_ptr(),
            runs.len() as i32,
            m.sp.world as i32,
            n as i32,
            h.data_ptr(),
            pm.data_ptr(),
            cnt.as_ref().map_or(std::ptr::null_mut(), |t| t.data_ptr()),
        )
    });
    assert_eq!(rc, 0, "streamed CED gather");
    ((h, plan.rows), Side { pm, cnt })
}

pub(super) fn check(side: &Side, rows: &[i64], base: i64, pm: &Tensor) {
    let offsets: Vec<_> = rows.iter().map(|&r| r - base).collect();
    let idx = super::super::kern::upload_i64(&offsets, pm.device());
    let expected = pm.index_select(0, &idx);
    assert!(
        expected
            .view_dtype(Kind::Uint8)
            .equal(&side.pm.view_dtype(Kind::Uint8)),
        "CED pre-mix mismatch"
    );
    match (gate_cnt(), &side.cnt) {
        (Some(c), Some(got)) => assert!(c.index_select(0, &idx).equal(got), "CED counts mismatch"),
        (None, None) => {}
        _ => panic!("inconsistent CED count gate"),
    }
    eprintln!(
        "[ds41-ced-stream] checked {} mixes and {} counts",
        rows.len(),
        side.cnt.as_ref().map_or(0, Tensor::numel)
    );
}
