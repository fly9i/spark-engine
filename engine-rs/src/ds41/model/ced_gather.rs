// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! CED handoff without equal-sized padding per part or rank.
use super::{ced_runs, prof, Device, HcStreams, Kind, SpPart, Tensor};
use std::sync::{Once, OnceLock};

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_CED_GATHER").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        Ok("2") => 3,
        Ok("check2") => 4,
        _ => 0,
    })
}
pub(super) struct Work {
    send: Option<Tensor>,
    plan: ced_runs::Plan,
    bytes: [i64; 3],
    dims: [i64; 3],
    world: usize,
    dev: Device,
    perm: Option<Tensor>,
}
pub(super) fn prepare(
    m: &super::Model,
    seq: &super::Seq,
    hs: &[HcStreams],
    parts: &[SpPart],
    groups: &[(i64, i64)],
) -> Option<Work> {
    let world = m.sp.world;
    if !matches!(mode(), 1 | 2) || !matches!(world, 2 | 3) {
        return None;
    }
    let plan = ced_runs::plan(world, seq.pos, parts, groups, &seq.ck_req, m.c.window);
    // A pathological checkpoint stride can produce thousands of short
    // runs. Keep the ordinary indexed gather in that case, on all ranks.
    if plan.runs.len() > 128 {
        return None;
    }
    let width = m.c.hc * m.c.dim * 2;
    if width % 128 != 0 {
        return None;
    }
    let bytes = plan.counts.map(|v| v * width);
    let dims = [plan.rows.len() as i64, m.c.hc, m.c.dim];
    let local: Vec<_> = plan
        .runs
        .iter()
        .filter(|r| r.rank == m.sp.rank)
        .map(|r| hs[r.part].dense().narrow(0, r.local, r.len))
        .collect();
    let send = match local.len() {
        0 => None,
        1 => Some(local[0].contiguous()),
        _ => Some(Tensor::cat(&local, 0)),
    };
    if let Some(v) = &send {
        assert!(v.is_contiguous() && v.kind() == Kind::BFloat16);
        assert_eq!(v.numel() as i64 * 2, bytes[m.sp.rank]);
    } else {
        assert_eq!(bytes[m.sp.rank], 0);
    }
    let perm = (!plan.order.is_empty()).then(|| super::super::kern::upload_i64(&plan.order, m.dev));
    static NOTE: Once = Once::new();
    NOTE.call_once(|| {
        eprintln!(
            "[ds41-ced-gather] rank{} mode={} counts={:?} runs={}",
            m.sp.rank,
            mode(),
            plan.counts,
            plan.runs.len()
        )
    });
    Some(Work {
        send,
        plan,
        bytes,
        dims,
        world,
        dev: m.dev,
        perm,
    })
}

impl Work {
    pub(super) fn finish(self) -> (Tensor, Vec<i64>) {
        extern "C" {
            fn rs_ds41_ced_gather(
                input: *const std::ffi::c_void,
                output: *mut std::ffi::c_void,
                bytes: *const i64,
                world: i32,
            ) -> i32;
        }
        let x = self
            .send
            .as_ref()
            .map_or(std::ptr::null(), |v| v.data_ptr().cast_const());
        let sorted = Tensor::empty(self.dims, (Kind::BFloat16, self.dev));
        let rc = prof("allreduce", || unsafe {
            rs_ds41_ced_gather(x, sorted.data_ptr(), self.bytes.as_ptr(), self.world as i32)
        });
        assert_eq!(rc, 0, "variable CED gather");
        let h = if let Some(perm) = self.perm {
            sorted.index_select(0, &perm)
        } else {
            sorted
        };
        (h, self.plan.rows)
    }
}

pub(super) fn check(old: (Tensor, Vec<i64>), new: &(Tensor, Vec<i64>)) {
    let (dense, rows) = old;
    let (compact, live) = new;
    let lookup: Vec<_> = live
        .iter()
        .map(|p| rows.binary_search(p).unwrap() as i64)
        .collect();
    let idx = super::super::kern::upload_i64(&lookup, dense.device());
    let want = dense.index_select(0, &idx);
    assert_eq!(want.size(), compact.size());
    assert!(
        want.view_dtype(Kind::Uint8)
            .equal(&compact.view_dtype(Kind::Uint8)),
        "CED sparse row handoff mismatch"
    );
    eprintln!(
        "[ds41-ced-gather] checked rows={} of {} bytes={}",
        live.len(),
        rows.len(),
        compact.numel() * 2
    );
}
