// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Contiguous token-parallel attention. Each rank owns an interval of
//! queries. For a window of W, only W-1 keys from the preceding rank can
//! be read. Every rank must also commit the last W keys of the whole part.
//! A gather of each rank's last W rows suffices for both consumers.
//! The compressor projection is independent of this sliding-window pool.
use super::{sp_ag, Device, Kind, Layer, Model, Seq, SpPart, SpPending, Tensor};
use std::sync::{Once, OnceLock};

#[path = "halo.rs"]
mod halo;

fn include_checkpoints() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS41_TOA_HALO").as_deref(), Ok("2" | "check2")))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Full,
    Compact,
    Check,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_TOA_HALO").as_deref() {
        Ok("1" | "2") => Mode::Compact,
        Ok("check" | "check2") => Mode::Check,
        _ => Mode::Full,
    })
}

/// Include the effective partition and collective order in the same
/// 128-byte exchange. Keep local storage, I/O and debug paths out of it.
fn protocol(world: i64, toa: bool, wire: i32) -> [i64; 16] {
    use super::*;
    let sp = sp_on() && hc_fused() && ops_fused() && gemv_on();
    let woa = wo_a_grouped()
        && wo_a_q8_on()
        && !wo_a_mma()
        && moe_mx_on()
        && attn_fused()
        && ops_fused()
        && attn_raq_flag();
    let exchange = !toa && sp_woa_exch_on(world as usize);
    let pipeline = sp_defer() && sp_sched() && sp_front_pipe();
    [
        mode() as i64 | ((include_checkpoints() as i64) << 2),
        pair_mode() as i64 | ((include_edges() as i64) << 2),
        wire as i64,
        toa as i64,
        exchange as i64,
        sp as i64,
        sp_rows(),
        overlap_rows(),
        ced_on() as i64,
        ced_sub() as i64,
        ced_group() as i64,
        if pipeline { pf_slice() as i64 } else { 0 },
        (sp_sched() as i64) | ((sp_defer() as i64) << 1) | ((pipeline as i64) << 2),
        (sp_rs_b16() as i64) | ((moe_rs_comb() as i64) << 1) | ((sp_end_sparse() as i64) << 2)
            | ((ced_gather::mode() as i64) << 3)
            | ((gate_cnt().is_some() as i64) << 6)
            | ((super::super::kern::inv_cnt_on() as i64) << 7)
            | ((ced_send() as i64) << 8)
            | ((ag_fields_mode() as i64) << 12),
        (Model::sp_embed_rs_on() as i64) | ((pf_pipe_opt() as i64) << 1) | ((pf_idx_async_on() as i64) << 2)
            | ((embed_unique::mode() as i64) << 3)
            | ((super::embed_first::mode() as i64) << 5),
        ((toa && woa && pf_woa_mx()) || (exchange && woa && sp_rs_b16())) as i64,
    ]
}

/// The decision changes both order and sizes of collectives. Compute
/// eligibility from the smallest *real* shard, never the local count.
/// Example: 193 rows on three ranks have 65, 65, 63 real rows.
pub(super) fn all_wide(parts: &[SpPart], world: i64) -> bool {
    matches!(world, 2 | 3)
        && !parts.is_empty()
        && parts.iter().all(|&(_, n, l, _, _)| {
            l > 64 && l == (n + world - 1) / world && n - (world - 1) * l > 64
        })
}

/// The payload size is part of the wire protocol. Check at model load,
/// including non-service probes, before any variable-length collectives.
pub(super) fn agree(world: i64, dev: Device, toa: bool) {
    extern "C" {
        fn ds41_arn_wire_mode() -> i32;
    }
    let wire = unsafe { ds41_arn_wire_mode() };
    let x = Tensor::from_slice(&protocol(world, toa, wire))
        .to_device(dev)
        .view([1, 16]);
    let gathered = sp_ag(&x, world);
    for rank in 1..world {
        if !gathered.get(0).equal(&gathered.get(rank)) {
            const FIELDS: [&str; 16] = [
                "DS41_TOA_HALO", "DS41_TOA_PAIR", "DS41_ARN_WIRE", "DS41_PF_TOA",
                "DS41_SP_WOA_EXCH", "SP eligibility", "DS41_SP_ROWS", "DS41_OVERLAP_ROWS",
                "DS41_CED", "DS41_CED_SUB", "DS41_CED_GROUP", "DS41_PF_SLICE",
                "SP schedule", "SP reduce-scatter", "SP embed/order", "SP attention",
            ];
            let i = (0..16)
                .find(|&i| gathered.int64_value(&[0, i]) != gathered.int64_value(&[rank, i]))
                .expect("SP partition mismatch");
            let field = if i == 13 && gathered.int64_value(&[0, i]) >> 12 != gathered.int64_value(&[rank, i]) >> 12 {
                "DS41_ARN_GATHER"
            } else { FIELDS[i as usize] };
            panic!("{} differs across ranks 0 and {rank}", field);
        }
    }
}

pub(super) fn can_trim(n: i64, l: i64, w: i64, world: i64, start: i64, ck: &[i64]) -> bool {
    w > 0
        && matches!(world, 2 | 3)
        && l > w
        && n > 0
        && l == (n + world - 1) / world
        && n - (world - 1) * l >= w
        && !ck.iter().any(|&p| p > start && p < start + n)
}

pub(super) fn layout(n: i64, l: i64, w: i64, world: i64, start: i64, ck: &[i64]) -> Option<halo::Layout> {
    if !include_checkpoints() && !can_trim(n, l, w, world, start, ck) { return None; }
    halo::layout(n, l, w, world, start, ck)
}

pub(super) struct Pending {
    gather: SpPending,
    width: i64,
    captures: Vec<(i64, i64)>,
    local: Option<Tensor>,
    reference: Option<Tensor>,
}

/// start is the original global position of the first row in keys.
/// Pooled compressed indices must start exactly W + keys.size()[0]
/// on every layer sharing indices (including layers reusing top-k).
pub(super) struct Window {
    pub(super) keys: Tensor,
    pub(super) start: i64,
    last: Option<Tensor>,
    captures: Vec<(i64, Tensor)>,
    pub(super) reference: Option<Tensor>,
}

fn padded(kv: &Tensor, l: i64) -> Tensor {
    let nr = kv.size()[0];
    if nr == l {
        return kv.shallow_clone();
    }
    let out = Tensor::zeros([l, kv.size()[1]], (kv.kind(), kv.device()));
    let _ = out.narrow(0, 0, nr).copy_(kv);
    out
}

impl Pending {
    pub(super) fn begin(kv: Tensor, part: SpPart, w: i64, world: i64, plan: Option<&halo::Layout>) -> Self {
        let (_, n, l, lo, nr) = part;
        let Some(plan) = plan else {
            if mode() != Mode::Full {
                static FALLBACK: Once = Once::new();
                FALLBACK.call_once(|| eprintln!("[ds41-toa] full KV fallback n={n} rows={l} window={w}"));
            }
            return Self {
                gather: SpPending::ag(padded(&kv, l), n),
                local: None,
                reference: None,
                width: 0,
                captures: vec![],
            };
        };
        static NOTE: Once = Once::new();
        NOTE.call_once(|| {
            eprintln!(
                "[ds41-toa] KV tail {:?} n={n} rows={l} window={w} world={world}",
                mode()
            )
        });
        let reference = (mode() == Mode::Check).then(|| sp_ag(&padded(&kv, l), n));
        let tail = if plan.ranges.is_empty() {
            kv.narrow(0, nr - w, w)
        } else {
            static CK: Once = Once::new();
            CK.call_once(|| eprintln!(
                "[ds41-toa] checkpoint windows {:?} n={n} rows={l} sent={} cuts={}",
                mode(), plan.width, plan.captures.len()
            ));
            let ranges = &plan.ranges[(lo / l) as usize];
            if ranges.len() == 1 {
                kv.narrow(0, ranges[0].0, ranges[0].1)
            } else {
                Tensor::cat(&ranges.iter().map(|&(a, k)| kv.narrow(0, a, k)).collect::<Vec<_>>(), 0)
            }
        };
        assert_eq!(tail.size()[0], plan.width);
        Self {
            gather: SpPending::ag(tail, plan.width * world),
            width: plan.width,
            captures: plan.captures.clone(),
            local: Some(kv),
            reference,
        }
    }

    pub(super) fn finish(self, part: SpPart, start: i64, w: i64) -> Window {
        let gathered = self.gather.finish();
        let Some(local) = self.local else {
            return Window {
                keys: gathered,
                start,
                last: None,
                reference: None,
                captures: vec![],
            };
        };
        let (_, n, l, lo, nr) = part;
        let rank = lo / l;
        let offset = if rank == 0 { 0 } else { lo - w };
        let keys = if rank == 0 {
            local
        } else {
            // The earliest window key on these ranks is at lo-W+1. The
            // old ring remains untouched until the normal commit below.
            Tensor::cat(&[gathered.narrow(0, rank * self.width - w, w), local], 0)
        };
        let last = gathered.narrow(0, gathered.size()[0] - w, w);
        let captures = self.captures.iter().map(|&(end, sent)| {
            let k = end.min(w);
            (end, gathered.narrow(0, sent - k, k))
        }).collect::<Vec<_>>();
        if let Some(full) = &self.reference {
            let check = |x: &Tensor, i: i64| {
                let y = full.narrow(0, i, x.size()[0]);
                assert!(
                    x.view_dtype(Kind::Uint8).equal(&y.view_dtype(Kind::Uint8)),
                    "TOA KV differs at window {i}"
                );
            };
            check(&keys, offset);
            check(&last, n - w);
            for (end, kv) in &captures { check(kv, end - kv.size()[0]); }
            assert_eq!(offset + keys.size()[0], lo + nr);
        }
        Window {
            keys,
            start: start + offset,
            last: Some(last),
            captures,
            reference: self.reference,
        }
    }
}

impl Window {
    pub(super) fn commit(&self, m: &Model, layer: &Layer, seq: &mut Seq, pos: &Tensor, start: i64) {
        if let Some(last) = &self.last {
            let off = pos.size()[0] - last.size()[0];
            let last_pos = pos.narrow(0, off, last.size()[0]);
            if self.captures.is_empty() || !super::ops_fused() || !seq.win[layer.id].is_contiguous() {
                m.attn_commit(layer, seq, last, &last_pos, start + off);
            } else {
                // Build every checkpoint from the ring at entry. A cut
                // in the first W rows needs earlier rows from that ring.
                // A cut near the end must not be overwritten by the live
                // commit of only the last W rows.
                let id = layer.id;
                let n = pos.size()[0];
                for (end, kv) in self.captures.iter().map(|(e, v)| (*e, v))
                    .chain(seq.ck_req.contains(&(start + n)).then_some((n, last)))
                {
                    let ring = seq.win[id].copy();
                    let k = kv.size()[0];
                    super::super::kern::win_commit(&ring, kv, &pos.narrow(0, end - k, k));
                    if let Some(full) = &self.reference {
                        let want = seq.win[id].copy();
                        super::super::kern::win_commit(&want, &full.narrow(0, 0, end), &pos.narrow(0, 0, end));
                        assert!(want.view_dtype(Kind::Uint8).equal(&ring.view_dtype(Kind::Uint8)),
                                "TOA checkpoint ring differs at {end}");
                    }
                    seq.ck_cap.entry(start + end).or_default().win.insert(id, ring);
                }
                super::super::kern::win_commit(&seq.win[id], last, &last_pos);
            }
            if let Some(full) = &self.reference {
                let ring = &seq.win[layer.id];
                let want = Tensor::zeros_like(ring);
                super::super::kern::win_commit(&want, full, pos);
                assert!(
                    want.view_dtype(Kind::Uint8).equal(&ring.view_dtype(Kind::Uint8)),
                    "TOA ring differs"
                );
            }
        } else {
            m.attn_commit(layer, seq, &self.keys, pos, start);
        }
    }
}

// A full local pair is collapsed by its owner; an open or
// boundary pair may need the exact FP32 projection after the gather.
pub(super) fn pair_mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_TOA_PAIR").as_deref() {
        Ok("1" | "2") => Mode::Compact,
        Ok("check" | "check2") => Mode::Check,
        _ => Mode::Full,
    })
}

pub(super) fn aligned(n: i64, l: i64, world: i64, start: i64, ck: &[i64]) -> bool {
    matches!(world, 2 | 3)
        && l > 0
        && l <= i64::from(i32::MAX)
        && n > 0
        && start >= 0
        && l == (n + world - 1) / world
        && n > (world - 1) * l
        && ((start | l | n) & 1) == 0
        && !ck.iter().any(|&p| p > start && p < start + n)
}

// All ranks make the same choice from global part geometry, including
// the positions at which the uncommitted half of a pair is required.
fn include_edges() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS41_TOA_PAIR").as_deref(), Ok("2" | "check2")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pair {
    Full,
    Local,
    Edges(Packet),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Packet {
    n: i32,
    l: i32,
    world: i32,
    phase: i32,
    count: i32,
    cuts: [i32; 8],
}

pub(super) fn pair_plan(n: i64, l: i64, world: i64, start: i64, ck: &[i64]) -> Pair {
    if aligned(n, l, world, start, ck) {
        Pair::Local
    } else if include_edges() {
        packet(n, l, world, start, ck)
    } else {
        Pair::Full
    }
}

fn packet(n: i64, l: i64, world: i64, start: i64, ck: &[i64]) -> Pair {
    if !matches!(world, 2 | 3)
        || !(1..=1 << 20).contains(&n)
        || l <= 64
        || l != (n + world - 1) / world
        || start < 0
        || start.checked_add(n).is_none()
    {
        return Pair::Full;
    }
    let mut plan = Packet {
        n: n as i32,
        l: l as i32,
        world: world as i32,
        phase: (start & 1) as i32,
        count: 0,
        cuts: [-1; 8],
    };
    for &p in ck {
        if p > start && p < start + n && p & 1 != 0 {
            let row = (p - start - 1) as i32;
            if plan.cuts.contains(&row) {
                continue;
            }
            let Some(dst) = plan.cuts.get_mut(plan.count as usize) else {
                return Pair::Full;
            };
            *dst = row;
            plan.count += 1;
        }
    }
    if plan.count == 0 && (start | l | n) & 1 == 0 {
        Pair::Local
    } else {
        Pair::Edges(plan)
    }
}

impl Packet {
    fn width(self) -> i64 {
        i64::from(self.l / 2 + 4 * (2 + self.count))
    }

    fn send(self, c: &Tensor, rank: i64) -> SpPending {
        static EDGE: Once = Once::new();
        EDGE.call_once(|| {
            eprintln!(
                "[ds41-toa] pair boundaries {:?} n={} rows={} sent={} odd_cuts={}",
                pair_mode(),
                self.n,
                self.l,
                self.width(),
                self.count
            )
        });
        extern "C" {
            fn ds41_toa_pack_edges(
                x: *const f32,
                dst: *mut std::ffi::c_void,
                plan: *const Packet,
                rank: i32,
                st: *mut std::ffi::c_void,
            ) -> i32;
        }
        let wire = Tensor::empty([self.width(), 512], (Kind::BFloat16, c.device()));
        let rc = unsafe {
            ds41_toa_pack_edges(
                c.data_ptr().cast(),
                wire.data_ptr(),
                &self,
                rank as i32,
                super::super::kern::rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "ds41_toa_pack_edges");
        SpPending::ag(wire, self.width() * i64::from(self.world))
    }

    fn finish(self, wire: &Tensor, ks: &Tensor, ss: &Tensor) -> Tensor {
        extern "C" {
            fn ds41_toa_unpack_edges(
                x: *const std::ffi::c_void,
                k: *const f32,
                s: *const f32,
                dst: *mut std::ffi::c_void,
                plan: *const Packet,
                st: *mut std::ffi::c_void,
            ) -> i32;
        }
        assert!(
            ks.kind() == Kind::Float && ss.kind() == Kind::Float && ks.is_contiguous() && ss.is_contiguous()
        );
        assert_eq!(ks.size(), [2, 512]);
        assert_eq!(ss.size(), [2, 512]);
        let out = Tensor::empty(
            [i64::from((self.n + self.phase) / 2), 512],
            (Kind::BFloat16, wire.device()),
        );
        let rc = unsafe {
            ds41_toa_unpack_edges(
                wire.data_ptr(),
                ks.data_ptr().cast(),
                ss.data_ptr().cast(),
                out.data_ptr(),
                &self,
                super::super::kern::rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "ds41_toa_unpack_edges");
        out
    }

    // Recover the FP32 projection preceding this odd absolute cut.
    fn raw(self, wire: &Tensor, end: i64) -> Tensor {
        let row = (end - 1) as i32;
        let owner = row / self.l;
        let escape = if end == i64::from(self.n) {
            1
        } else {
            2 + self.cuts[..self.count as usize]
                .iter()
                .position(|&v| v == row)
                .expect("interior pair escape") as i64
        };
        let off = i64::from(owner) * self.width() + i64::from(self.l / 2) + 4 * escape;
        wire.narrow(0, off, 4).view_dtype(Kind::Float).view([2, 512])
    }
}

#[cfg(test)]
mod edge_tests {
    use super::{packet, Pair};
    #[test]
    fn cross_rank_and_checkpoint_plans() {
        assert_eq!(packet(4096, 1366, 3, 0, &[0, 2048, 4096]), Pair::Local);
        assert_eq!(
            packet(1024, 512, 2, 0, &[1, 3, 5, 7, 9, 11, 13, 15, 17]),
            Pair::Full
        );
        assert_eq!(packet(65, 33, 2, 0, &[]), Pair::Full);
        for world in [2, 3] {
            for n in 256..=512 {
                for start in 0..=1 {
                    let l = (n + world - 1) / world;
                    let ck = [
                        start + 1,
                        start + l + 1,
                        start + l,
                        start + n - 1,
                        start + n,
                        start + 1,
                    ];
                    let Pair::Edges(p) = packet(n, l, world, start, &ck) else {
                        panic!()
                    };
                    assert!(p.width() < l * 4);
                    for end in ck {
                        if end & 1 == 1 && end < start + n {
                            assert!(p.cuts.contains(&((end - 1 - start) as i32)));
                        }
                    }
                    for g in 0..((start + n) / 2) {
                        let i = 2 * g - start;
                        if i < 0 || (i + 1) % l == 0 {
                            continue;
                        }
                        let local = i % l;
                        assert_eq!(i / l, (i + 1) / l);
                        assert_eq!(local, ((start + (i / l) * l) & 1) + 2 * (local / 2));
                        assert!(local / 2 < l / 2);
                    }
                }
            }
        }
    }
}
pub(super) struct Projection {
    gather: SpPending,
    paired: Pair,
    reference: Option<Tensor>,
}

impl Projection {
    pub(super) fn begin(cloc: Tensor, n: i64, l: i64, paired: Pair, rank: i64) -> Self {
        if paired == Pair::Full {
            return Self {
                gather: SpPending::ag(cloc, n),
                paired,
                reference: None,
            };
        }
        static NOTE: Once = Once::new();
        NOTE.call_once(|| {
            eprintln!(
                "[ds41-toa] local compressor pairs {:?} n={n} rows={l}",
                pair_mode()
            )
        });
        assert_eq!(cloc.size(), [l, 1024]);
        assert_eq!(cloc.kind(), Kind::Float);
        let c = cloc.contiguous();
        let reference = (pair_mode() == Mode::Check).then(|| sp_ag(&c, n));
        if let Pair::Edges(plan) = paired {
            return Self {
                gather: plan.send(&c, rank),
                paired,
                reference,
            };
        }
        let pairs = Tensor::empty([l / 2, 512], (Kind::BFloat16, c.device()));
        extern "C" {
            fn ds41_toa_pair(
                x: *const f32,
                out: *mut std::ffi::c_void,
                rows: i32,
                stream: *mut std::ffi::c_void,
            ) -> i32;
        }
        let rc = unsafe {
            ds41_toa_pair(
                c.data_ptr().cast(),
                pairs.data_ptr(),
                l as i32,
                super::super::kern::rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "ds41_toa_pair");
        Self {
            gather: SpPending::ag(pairs, n / 2),
            paired,
            reference,
        }
    }

    pub(super) fn finish(self, m: &Model, layer: &Layer, seq: &mut Seq, start: i64, n: i64) {
        let wire = self.gather.finish();
        let id = layer.id;
        if self.paired == Pair::Full {
            m.compress_projected(layer, wire, seq, start, n);
            return;
        }
        let (ks, ss) = &seq.cstate[&id];
        let pre = start & 1;
        let ng = (pre + n) / 2;
        let v = match self.paired {
            Pair::Edges(plan) => plan.finish(&wire, ks, ss),
            Pair::Local => wire.shallow_clone(),
            Pair::Full => unreachable!(),
        };
        if let Some(full) = &self.reference {
            let rows = |prefix: &Tensor, col| {
                Tensor::cat(&[prefix.narrow(0, 0, pre), full.narrow(1, col, 512)], 0)
                    .narrow(0, 0, ng * 2)
                    .view([ng, 2, 512])
            };
            let kv = rows(ks, 0);
            let sc = rows(ss, 512).softmax(1, Kind::Float);
            let want = super::bf16((kv * sc).sum_dim_intlist([1].as_slice(), false, Kind::Float));
            assert!(
                v.view_dtype(Kind::Uint8).equal(&want.view_dtype(Kind::Uint8)),
                "TOA paired values differ in layer {id}"
            );
        }
        let save = |end: i64, k: &Tensor, s: &Tensor| {
            if (start + end) & 1 != 0 {
                let Pair::Edges(plan) = self.paired else {
                    unreachable!()
                };
                let row = plan.raw(&wire, end);
                if let Some(full) = &self.reference {
                    assert!(
                        row.view_dtype(Kind::Uint8)
                            .equal(&full.get(end - 1).view([2, 512]).view_dtype(Kind::Uint8)),
                        "TOA partial pair differs in layer {id} at {end}"
                    );
                }
                k.get(0).copy_(&row.get(0));
                s.get(0).copy_(&row.get(1));
            }
        };
        // Each cut starts from the same incoming open pair. Commit the
        // final remainder only after every checkpoint has been copied.
        for &p in &seq.ck_req {
            if p > start && p <= start + n {
                let (k, s) = (ks.copy(), ss.copy());
                save(p - start, &k, &s);
                seq.ck_cap.entry(p).or_default().cs.insert(id, (k, s));
            }
        }
        save(n, ks, ss);
        // Scratch for spec_rollback is written by forward_rows during
        // speculative verification. A committed TOA prefill never uses it.
        seq.comp_log.remove(&id);
        let cm = layer.attn.comp.as_ref().unwrap();
        let latent = super::rmsn(&v, &cm.norm, m.c.norm_eps);
        m.write_compressed(layer, seq, start / 2, latent);
    }
}

/// Keep one local Q projection in the byte representation consumed by
/// both GEMMs. A strided QAKV slice uses the same one-row reduction and
/// the same BF16 rounding as rmsn + act_quant_fp8, including N = 1280.
pub(super) enum Query {
    Dense(Tensor),
    Quantized {
        bytes: Tensor,
        scales: Tensor,
        reference: Option<Tensor>,
    },
}

pub(super) fn rope_mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_TOA_ROPE").as_deref() {
        Ok("1") => Mode::Compact,
        Ok("check") => Mode::Check,
        _ => Mode::Full,
    })
}

fn q8_mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_TOA_Q8").as_deref() {
        Ok("1") => Mode::Compact,
        Ok("check") => Mode::Check,
        _ => Mode::Full,
    })
}

pub(super) fn compact_query_on() -> bool {
    q8_mode() != Mode::Full
}

fn q8_layout(rows: i64, k: i64, stride: [i64; 2]) -> bool {
    rows > 64
        && k > 0
        && k <= 8192
        && k % 64 == 0
        && stride[1] == 1
        && stride[0] > k
        && stride[0] % 8 == 0
        && stride[0] <= i32::MAX as i64
}

impl Query {
    pub(super) fn new(
        x: &Tensor,
        norm: &Tensor,
        eps: f64,
        main: &super::Fp8W,
        index: Option<&super::Fp8W>,
    ) -> Self {
        let fallback = || Self::Dense(super::rmsn(x, norm, eps));
        let mode = q8_mode();
        if mode == Mode::Full
            || !super::ops_fused()
            || !super::decode_norm_q8_on()
            || !super::gemv_on()
            || !super::moe_mx_on()
            || main.fp4.is_some()
            || index.is_some_and(|w| w.fp4.is_some())
        {
            return fallback();
        }
        let rows = x.size()[0];
        if !q8_layout(rows, x.size()[1], x.stride().try_into().unwrap()) || x.data_ptr() as usize & 15 != 0 {
            return fallback();
        }
        let Some((_, bytes, scales)) = super::super::kern::rms_norm_cl_q8(x, norm, eps, None, rows, false)
        else {
            return fallback();
        };
        let reference = (mode == Mode::Check).then(|| {
            let qr = super::rmsn(x, norm, eps);
            let (q, s) = super::super::kern::act_quant_fp8(&qr);
            assert!(q.equal(&bytes) && s.equal(&scales), "TOA strided Q8 mismatch");
            qr
        });
        static FIRST: [Once; 2] = [Once::new(), Once::new()];
        FIRST[usize::from(index.is_some())].call_once(|| {
            eprintln!("[ds41] TOA strided Q8 {mode:?}, index={}", index.is_some());
        });
        Self::Quantized {
            bytes,
            scales,
            reference,
        }
    }

    pub(super) fn mm(&self, w: &super::Fp8W) -> Tensor {
        match self {
            Self::Dense(qr) => w.mm(qr),
            Self::Quantized {
                bytes,
                scales,
                reference,
            } => {
                let y = w.mm_bf16_q(bytes, scales).expect("TOA Q8 projection");
                if let Some(qr) = reference {
                    let yr = w.mm(qr);
                    assert!(
                        y.view_dtype(Kind::Int16).equal(&yr.view_dtype(Kind::Int16)),
                        "TOA Q8 projected values mismatch"
                    );
                }
                y
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{aligned, can_trim};
    #[test]
    fn minimum_real_shard_controls_every_rank() {
        for world in [2, 3] {
            for n in 1..=4096 {
                let part = |n: i64, rank: i64| {
                    let l = (n + world - 1) / world;
                    let off = rank * l;
                    (0, n, l, off, (n - off).clamp(0, l))
                };
                let wide = (0..world).all(|r| part(n, r).4 > 64);
                for rank in 0..world {
                    let (a, b) = (part(n, rank), part(2048, rank));
                    assert_eq!(super::all_wide(&[a, b], world), wide);
                    assert_eq!(super::all_wide(&[b, a], world), wide);
                }
            }
        }
        assert!(!super::all_wide(&[(0, 193, 65, 0, 65)], 3));
        assert!(!super::all_wide(&[(0, 196, 66, 0, 66)], 3));
        assert!(super::all_wide(&[(0, 195, 65, 130, 65)], 3));
        assert!(!super::all_wide(&[(0, 129, 65, 0, 65)], 2));
    }

    #[test]
    fn q8_only_for_strided_one_row_mma() {
        for n in [65, 683, 1024, 1366, 2048] {
            assert!(super::q8_layout(n, 1280, [1792, 1]));
        }
        for (rows, width, stride) in [
            (64, 1280, [1792, 1]),
            (128, 1280, [1280, 1]),
            (128, 1280, [1791, 1]),
            (128, 1280, [1792, 2]),
            (128, 1280, [1272, 1]),
            (128, 1248, [1792, 1]),
            (128, 8256, [8704, 1]),
        ] {
            assert!(!super::q8_layout(rows, width, stride));
        }
    }

    #[test]
    fn only_whole_local_pairs_may_be_merged() {
        for world in [2, 3] {
            for n in 1..=8192 {
                let l = (n + world - 1) / world;
                for start in [0, 1, 512, 8193] {
                    let mut complete = true;
                    for rank in 0..world {
                        let lo = rank * l;
                        let hi = (lo + l).min(n);
                        complete &= hi > lo && (start + lo) % 2 == 0 && (start + hi) % 2 == 0;
                    }
                    assert_eq!(aligned(n, l, world, start, &[start, start + n]), complete);
                    assert!(!aligned(n, l, world, start, &[start + 1]));
                }
            }
        }
    }
    #[test]
    fn all_ranks_need_only_predecessor_and_last_tails() {
        for w in [1, 4, 128] {
            for world in [2, 3] {
                for n in (1..=3 * w + 15).chain(4080..=4109).chain(0x7ff0..=0x8003) {
                    let l = (n + world - 1) / world;
                    let last = n - (world - 1) * l;
                    for start in [0, 1, 31, 127, 128, 511, 50113] {
                        assert!(!can_trim(n, l, w, world, start, &[start + 1]));
                        let ck = [start - 1, start, start + n, start + n + 1];
                        assert_eq!(can_trim(n, l, w, world, start, &ck), last >= w && l > w);
                        if !can_trim(n, l, w, world, start, &ck) {
                            continue;
                        }
                        assert!(!can_trim(n, l, w, world, start, &[start + n - 1]));
                        for rank in 0..world {
                            let lo = rank * l;
                            let nr = (n - lo).min(l);
                            let off = if rank > 0 { lo - w } else { 0 };
                            let len = lo + nr - off;
                            assert_eq!(len, nr + if rank > 0 { w } else { 0 });
                            for p in [lo, lo + nr / 2, lo + nr - 1] {
                                for k in p - w + 1..=p {
                                    if k < off {
                                        assert!(k < 0 && rank == 0)
                                    } else {
                                        assert!((0..len).contains(&(k - off)))
                                    }
                                }
                            }
                            for x in [0, 1, 127, 512, 4096] {
                                let full = w + n + x;
                                let compact = w + len + x;
                                assert_eq!(compact + (n - len), full);
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn halo_respects_interior_checkpoints() {
        for world in [2, 3] {
            for n in [513, 514, 4096] {
                let l = (n + world - 1) / world;
                let s = 857;
                for cp in s - 1..=s + n + 1 {
                    assert_eq!(
                        can_trim(n, l, 128, world, s, &[s + n, cp]),
                        cp <= s || cp >= s + n
                    );
                }
                assert!(!can_trim(n, l + 1, 128, world, s, &[]));
                assert!(!can_trim(n, l, 0, world, s, &[]));
            }
        }
    }
}

// TOA needs one full K dimension. Decode needs just its own
// contiguous K range. The full weight and the local C7 weight used
// to own the same columns twice. Retain independent coded shards,
// sharing one by reference, and have all of them expand directly
// into one dense tensor once per layer outside the microbatch loop.
pub(super) enum Output {
    Dense(super::Fp8W),
    Shards {
        columns: Vec<super::super::kern::C7Weight>,
        scales: Tensor,
        shape: (i64, i64),
    },
}

impl Output {
    pub(super) fn shape(&self) -> (i64, i64) {
        match self {
            Self::Dense(w) => (w.n(), w.k()),
            Self::Shards { shape, .. } => *shape,
        }
    }

    pub(super) fn share(
        &mut self,
        local: &super::Fp8W,
        c: &super::Cfg,
        split: &super::Split,
        interleave: bool,
    ) -> Option<i64> {
        use super::super::kern::C7Weight;
        let Self::Dense(w) = self else { return None };
        let native = local.c7.as_ref()?;
        let shape = (w.n(), w.k());
        if !(2..=3).contains(&split.world)
            || w.w.numel() == 0
            || w.fp4.is_some()
            || w.c7.is_some()
            || shape != (c.dim, c.o_groups * c.o_lora)
            || native.n != shape.0
            || native.k != (split.g1 - split.g0) * c.o_lora
            || native.k < 2048
        {
            return None;
        }
        let mut saved = shape.0 * shape.1;
        let mut columns = Vec::with_capacity(split.world);
        for rank in 0..split.world {
            let other = super::Split::new(c, rank, split.world);
            let k = (other.g1 - other.g0) * c.o_lora;
            if k < 2048 || k % 128 != 0 {
                return None;
            }
            let code = if rank == split.rank {
                native.rows(0, native.n)
            } else {
                let raw = w.w.narrow(1, other.g0 * c.o_lora, k).contiguous();
                let code = C7Weight::encode_n4(&raw, interleave)?;
                saved -= code.bytes();
                code
            };
            columns.push(code);
        }
        let joined = Self::Shards {
            columns,
            scales: w.s.shallow_clone(),
            shape,
        };
        // Validate the view, rank order, pitches and last row together
        // before releasing the original. A partial encode never mutates w.
        assert!(joined.weight().w.equal(&w.w), "TOA output C7 shard mismatch");
        *self = joined;
        Some(saved)
    }

    pub(super) fn weight(&self) -> super::Fp8W {
        let (w, s) = match self {
            Self::Dense(w) => (w.w.shallow_clone(), w.s.shallow_clone()),
            Self::Shards {
                columns,
                scales,
                shape: (n, k),
            } => {
                let w = Tensor::empty([*n, *k], (Kind::Uint8, scales.device()));
                let mut start = 0;
                for part in columns {
                    part.expand_columns(&w, start);
                    start += part.k;
                }
                assert_eq!(start, *k);
                (w, scales.shallow_clone())
            }
        };
        super::Fp8W {
            w,
            s,
            fp4: None,
            c7: None,
        }
    }
}

// Retain the public two-call path for cold plans, graph capture and other
// layouts. Checking mode repeats both calls and compares the BF16 bit patterns.
pub(super) fn project_pair(
    x: &Tensor,
    xs: &Tensor,
    wa: &Tensor,
    sa: &Tensor,
    wb: &super::Fp8W,
    rows: i64,
    groups: i64,
    width: i64,
) -> Option<Tensor> {
    static MODE: OnceLock<Mode> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        // Skip both temporary output allocations when native WO_A is required.
        if std::env::var("DS41_PF_LT_WOA").is_ok_and(|v| v == "0") {
            return Mode::Full;
        }
        match std::env::var("DS41_MX_SF").as_deref() {
            Ok("2") => Mode::Compact,
            Ok("check2") => Mode::Check,
            _ => Mode::Full,
        }
    });
    if mode == Mode::Full
        || (groups, width) != (8, 1024)
        || wb.fp4.is_some()
        || wb.c7.is_some()
        || !super::gemv_on()
        || !super::moe_mx_on()
        || super::mx_gemv_ok(rows, 8192, 5120)
    {
        return None;
    }
    let out = super::super::kern::toa_pair(x, xs, wa, sa, &wb.w, &wb.s, rows)?;
    if mode == Mode::Check {
        let (q, s) = super::super::kern::fp8_gemm_mx_grouped_q8_pad(
            x, xs, wa, sa, width, groups, rows, groups * width,
        )
        .expect("TOA relay reference A");
        let reference = wb.mm_bf16_q(&q, &s).expect("TOA relay reference B");
        assert!(
            reference.view_dtype(Kind::Int16).equal(&out.view_dtype(Kind::Int16)),
            "TOA scale relay mismatch for {}/{} rows",
            x.size()[0],
            rows
        );
    }
    Some(out)
}
