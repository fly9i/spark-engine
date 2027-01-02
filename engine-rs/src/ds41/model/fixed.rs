// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! One allocation per sequence for BF16 rings, then FP32 compressor
//! values, then scores. Observers keep the original layer-local views.
//! No part of this allocation is shared between live sequences.
use super::{Device, HashMap, Kind, Seq, Tensor};
use std::sync::{Once, OnceLock};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Layout {
    layers: i64,
    mtp: i64,
    window: i64,
    dim: i64,
    // Source id, row offset and group size.
    groups: Vec<(usize, i64, i64)>,
    rows: i64,
}

impl Layout {
    fn new(layers: usize, mtp: usize, window: i64, dim: i64, sources: &[(usize, i64)]) -> Self {
        let mut rows = 0;
        let mut groups = vec![];
        for &(id, r) in sources {
            if r > 1 {
                groups.push((id, rows, r));
                rows += r;
            }
        }
        Self {
            layers: layers as i64,
            mtp: mtp as i64,
            window,
            dim,
            groups,
            rows,
        }
    }
    fn ring(&self) -> i64 {
        self.window * self.dim * 2
    }
    fn keys(&self) -> i64 {
        self.rows * self.dim * 4
    }
    fn scores(&self) -> i64 {
        (self.layers + self.mtp) * self.ring() + self.keys()
    }
    fn bytes(&self) -> i64 {
        self.scores() + self.keys()
    }
}

pub(super) struct Arena {
    raw: Tensor,
    shape: Layout,
}

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_SEQ_ARENA").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

type Groups = HashMap<usize, (Tensor, Tensor)>;
type Views = (Vec<Tensor>, Vec<Tensor>, Groups);

impl Arena {
    pub(super) fn new(
        layers: usize,
        mtp: usize,
        window: i64,
        dim: i64,
        sources: &[(usize, i64)],
        dev: Device,
    ) -> Option<Self> {
        if mode() == 0 || layers == 0 || window <= 0 || dim <= 0 || dim % 128 != 0 {
            return None;
        }
        let shape = Layout::new(layers, mtp, window, dim, sources);
        let raw = Tensor::f_empty([shape.bytes()], (Kind::Uint8, dev)).ok()?;
        static LOG: Once = Once::new();
        LOG.call_once(|| {
            eprintln!(
                "[ds41-seq] fixed arena bytes={} rings={} groups={} check={}",
                shape.bytes(),
                layers + mtp,
                shape.groups.len(),
                mode() == 2
            )
        });
        let mut arena = Self { raw, shape };
        arena.reset();
        Some(arena)
    }

    pub(super) fn reset(&mut self) {
        let l = &self.shape;
        let _ = self.raw.narrow(0, 0, l.scores()).zero_();
        if l.rows > 0 {
            let _ = self
                .raw
                .narrow(0, l.scores(), l.keys())
                .view_dtype(Kind::Float)
                .fill_(f64::NEG_INFINITY);
        }
    }

    fn rings(&self, start: i64, count: i64) -> Tensor {
        let l = &self.shape;
        self.raw
            .narrow(0, start * l.ring(), count * l.ring())
            .view_dtype(Kind::BFloat16)
            .view([count, l.window, l.dim])
    }

    fn groups(l: &Layout, data: &Tensor) -> Groups {
        let mut ret = HashMap::with_capacity(l.groups.len());
        if l.rows > 0 {
            let both = data.view_dtype(Kind::Float).view([2, l.rows, l.dim]);
            let (k, v) = (both.get(0), both.get(1));
            for &(i, off, n) in &l.groups {
                ret.insert(i, (k.narrow(0, off, n), v.narrow(0, off, n)));
            }
        }
        ret
    }

    pub(super) fn views(&self) -> Views {
        let l = &self.shape;
        let rings = self.rings(0, l.layers + l.mtp);
        let v = (0..l.layers).map(|i| rings.get(i)).collect();
        let m = (0..l.mtp).map(|i| rings.get(l.layers + i)).collect();
        let keys = self.raw.narrow(0, l.scores() - l.keys(), 2 * l.keys());
        (v, m, Self::groups(l, &keys))
    }

    // A disk writer owns a snapshot. It must never borrow the live views.
    // Keep the on-disk names, types, shapes, and order. If the decoder
    // tail is dead, copy neither its rings nor padding for them.
    pub(super) fn capture(&self, seq: &Seq, n: i64, encoder: bool) -> (Tensor, Groups, Option<Tensor>) {
        let p = self.snapshot(n, encoder);
        if mode() == 2 {
            self.verify(seq);
            let check = |a: &Tensor, b: &Tensor| {
                assert_ne!(a.data_ptr(), b.data_ptr());
                assert!(a.view_dtype(Kind::Uint8).equal(&b.view_dtype(Kind::Uint8)));
            };
            check(&p.0, &Tensor::stack(&seq.win[..n as usize], 0));
            if let Some(x) = &p.2 {
                check(x, &Tensor::stack(&seq.mtp_win, 0));
            }
            for (id, (k, v)) in &p.1 {
                check(k, &seq.cstate[id].0);
                check(v, &seq.cstate[id].1);
            }
        }
        p
    }

    fn snapshot(&self, n: i64, encoder: bool) -> (Tensor, Groups, Option<Tensor>) {
        let l = &self.shape;
        let main = n * l.ring();
        let skip = l.layers * l.ring();
        // Encoder checkpoints do not own decoder or draft rings.
        if encoder {
            let win = self.raw.narrow(0, 0, main).copy().view_dtype(Kind::BFloat16)
                .view([n, l.window, l.dim]);
            let data = self.raw.narrow(0, l.scores() - l.keys(), 2 * l.keys()).copy();
            return (win, Self::groups(l, &data), None);
        }
        let rem = l.bytes() - skip;
        let (win, aux) = if main == skip {
            let copy = self.raw.copy();
            (copy.narrow(0, 0, main), copy.narrow(0, skip, rem))
        } else {
            (
                self.raw.narrow(0, 0, main).copy(),
                self.raw.narrow(0, skip, rem).copy(),
            )
        };
        let win = win.view_dtype(Kind::BFloat16).view([n, l.window, l.dim]);
        let mtp = (l.mtp > 0).then(|| {
            aux.narrow(0, 0, l.mtp * l.ring())
                .view_dtype(Kind::BFloat16)
                .view([l.mtp, l.window, l.dim])
        });
        let groups = Self::groups(l, &aux.narrow(0, l.mtp * l.ring(), 2 * l.keys()));
        (win, groups, mtp)
    }

    pub(super) fn install(&mut self, src: &Tensor, mtp: bool) -> Result<(), String> {
        let l = &self.shape;
        if src.dim() != 3 {
            return Err("invalid checkpoint rank".into());
        }
        let n = if mtp { l.mtp } else { src.size()[0] };
        if (!mtp && n > l.layers) || src.size() != [n, l.window, l.dim] || src.kind() != Kind::BFloat16 {
            return Err("invalid checkpoint rings".into());
        }
        self.rings(if mtp { l.layers } else { 0 }, n).copy_(src);
        Ok(())
    }

    fn verify(&self, s: &Seq) {
        let (rings, mtp, g) = self.views();
        for (a, b) in [(&rings, &s.win), (&mtp, &s.mtp_win)] {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!(x.is_set_to(y));
            }
        }
        assert_eq!(g.len(), s.cstate.len());
        for (id, (k, v)) in g {
            let (x, y) = &s.cstate[&id];
            assert!(k.is_set_to(x) && v.is_set_to(y));
        }
    }
}

impl Seq {
    pub(crate) fn copy_fixed_arena(&self, dst: &mut Seq) -> bool {
        if mode() == 2 {
            if let Some(x) = &self.fixed {
                x.verify(self);
            }
            if let Some(y) = &dst.fixed {
                y.verify(dst);
            }
        }
        if let (Some(x), Some(y)) = (&self.fixed, &mut dst.fixed) {
            if x.shape == y.shape {
                y.raw.copy_(&x.raw);
                return true;
            }
        }
        false
    }
}

fn check_views(shape: Layout, dev: Device) {
    let make = || Arena {
        raw: Tensor::empty([shape.bytes()], (Kind::Uint8, dev)),
        shape: shape.clone(),
    };
    let mut src = make();
    let mut dst = make();
    let (v, m, g) = src.views();
    let (v1, m1, g1) = dst.views();
    let check = |a: &Tensor, b: &Tensor| assert!(a.view_dtype(Kind::Uint8).equal(&b.view_dtype(Kind::Uint8)));
    let fill = |x: &Tensor, i: i64| {
        let _ = x.shallow_clone().fill_(i as f64);
    };
    let expected = |x: &Tensor, i: f64| check(x, &Tensor::full(x.size(), i, (x.kind(), dev)));
    for i in 0..4 {
        let mut seq = 1 + i;
        for x in v.iter().chain(&m) {
            fill(x, seq);
            seq += 1;
        }
        for &(l, _, _) in &shape.groups {
            let (a, b) = &g[&l];
            fill(a, seq);
            fill(b, -seq);
            seq += 1;
        }
        dst.raw.copy_(&src.raw);
        let n = if i % 2 == 0 {
            shape.layers
        } else {
            (shape.layers / 2).max(1)
        };
        let encoder = i == 3;
        let (mut rings, groups, mw) = src.snapshot(n, encoder);
        assert_eq!(mw.is_some(), !encoder && shape.mtp > 0);
        src.reset();
        for x in v.iter().chain(&m) {
            expected(x, 0.);
        }
        for (a, b) in g.values() {
            expected(a, 0.);
            expected(b, f64::NEG_INFINITY);
        }
        seq = 1 + i;
        for x in v1.iter().chain(&m1) {
            expected(x, seq as f64);
            seq += 1;
        }
        for &(l, _, _) in &shape.groups {
            let (x, y) = &g1[&l];
            expected(x, seq as f64);
            expected(y, -(seq as f64));
            seq += 1;
            check(x, &groups[&l].0);
            check(y, &groups[&l].1);
        }
        src.install(&rings, false).unwrap();
        if let Some(x) = mw {
            src.install(&x, true).unwrap();
        }
        let _ = rings.zero_();
        for (j, (x, y)) in v.iter().zip(&v1).enumerate() {
            if (j as i64) < n {
                check(x, y);
            } else {
                expected(x, 0.);
            }
        }
        for (x, y) in m.iter().zip(&m1) {
            if encoder { expected(x, 0.); } else { check(x, y); }
        }
        assert!(src.install(&rings.narrow(2, 0, 1), false).is_err());
    }
}

#[test]
fn encoder_checkpoint_preserves_only_live_regions_on_cpu() {
    // Exercise the real byte offsets with nonuniform groups and nonzero
    // draft rings. Destroy the source before reinstalling the snapshot.
    check_views(Layout::new(8, 2, 13, 128, &[(0, 1), (1, 4), (2, 7)]), Device::Cpu);
}

pub(crate) fn test() {
    let dev = Device::Cuda(0);
    check_views(Layout::new(1, 0, 1, 128, &[]), dev);
    check_views(Layout::new(7, 1, 13, 256, &[(0, 1), (2, 3), (4, 7), (6, 5)]), dev);
    let l = Layout::new(40, 3, 128, 512, &[(2, 2), (8, 2), (14, 2), (20, 1)]);
    check_views(l.clone(), dev);
    eprintln!("[ds41-seq] layout, independent views, reset, full and partial snapshots OK");
    if std::env::var("DS41_ARENA_BENCH").as_deref() != Ok("1") {
        return;
    }
    // Rotate enough independent sequences to exceed L2.
    let mut pairs: Vec<_> = (0..16)
        .map(|_| {
            let mut a = Arena {
                raw: Tensor::empty([l.bytes()], (Kind::Uint8, dev)),
                shape: l.clone(),
            };
            let mut b = Arena {
                raw: a.raw.empty_like(),
                shape: l.clone(),
            };
            a.reset();
            b.reset();
            let mut p = vec![];
            for z in [&a, &b] {
                let (v, m, g) = z.views();
                let mut flat = v;
                flat.extend(m);
                for &(j, _, _) in &l.groups {
                    flat.extend([g[&j].0.shallow_clone(), g[&j].1.shallow_clone()]);
                }
                p.push(flat);
            }
            (a, b, p)
        })
        .collect();
    for turn in 0..20 {
        for arm in [0, 1, 1, 0] {
            crate::rtorch::Cuda::synchronize(0);
            let t = std::time::Instant::now();
            for (a, b, p) in &mut pairs {
                if arm == 1 {
                    b.raw.copy_(&a.raw);
                } else {
                    let (s, d) = p.split_at_mut(1);
                    for (x, y) in s[0].iter().zip(&mut d[0]) {
                        y.copy_(x);
                    }
                }
            }
            crate::rtorch::Cuda::synchronize(0);
            eprintln!(
                "[ds41-seq] turn={turn} arm={arm} us={:.3}",
                t.elapsed().as_secs_f64() * 1e6 / 16.
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_bytes_and_independent_lifetimes() {
        check_views(Layout::new(7, 2, 4, 128, &[(0, 1), (2, 2), (3, 5)]), Device::Cpu);
        check_views(Layout::new(2, 0, 4, 128, &[]), Device::Cpu);
    }
}
