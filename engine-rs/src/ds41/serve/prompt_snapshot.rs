//! Replay an exact, completed text or image prefill in its own idle KV lease.
//!
//! Each rank holds up to four frames. A seal binds fixed state to
//! immutable prompt rows in one KV lease. Reset, load, eviction and
//! incoming copies unseal it. Growth preserves it. The leader assigns
//! slots. An active lease may donate prompt rows but never live decoder
//! state. Only full matches sample saved logits. A text extension may
//! rewind its idle owner to the sealed encoder boundary, never to a
//! generated token or a different request's decoder state.
use super::prefill_share::{check_bytes, copy_rings, copy_rows, private_target};
use super::prompt_image::Picture;
use super::{pcache_core, Model, Seq, Store, Tensor};
use crate::ds41::probe::committed_state;
use std::collections::BTreeMap;

pub(super) fn mode(stable: bool) -> u8 {
    let m = match std::env::var("DS41_PROMPT_SNAPSHOT").as_deref() {
        Ok("fit4") => 1,
        Ok("checkfit4") => 2,
        _ => return 0,
    };
    if !stable || !crate::ds41::kern::inv_cnt_on() || !crate::ds41::kern::inv_attn_split_on() {
        eprintln!(
            "[ds41-prompt-snapshot] disabled: needs stable prefill, invariant counters and split attention"
        );
        return 0;
    }
    m
}

fn same(n: usize, history: &[i64], query: &[i64], valid: bool) -> bool {
    valid && n != 0 && query.len() == n && history.get(..n) == Some(query)
}

// Prefer a zero-copy rewind. A busy owner is a read-only fallback
// and must never be passed to the idle-lease planner as a target.
fn preferred(
    matches: impl Iterator<Item = usize>,
    mut busy: impl FnMut(usize) -> bool,
) -> Option<usize> {
    let mut source = None;
    for i in matches {
        if !busy(i) {
            return Some(i);
        }
        if source.is_none() {
            source = Some(i);
        }
    }
    source
}

struct Frame {
    fixed: Seq,
    owner: Option<usize>,
    hist_len: usize,
    logits: Option<Tensor>,
    check: bool,
    before: BTreeMap<String, (usize, String)>,
}

// ced_window materializes an owned suffix. Later forwards replace it,
// so retaining one reference per text frame needs no extra device copy.
fn retain_tail(d: &mut Seq, s: &Seq, encoder: bool) {
    d.ced_tail = s
        .ced_tail
        .as_ref()
        .filter(|_| encoder)
        .map(|(h, pm, end)| (h.shallow_clone(), pm.shallow_clone(), *end));
    d.ced_cnt = s
        .ced_cnt
        .as_ref()
        .filter(|_| encoder)
        .map(|(c, end)| (c.shallow_clone(), *end));
}

impl Frame {
    fn new(m: &Model, check: bool) -> Self {
        Self {
            // Reserve the extra rings before sizing the KV pool.
            fixed: m.new_seq_fixed(),
            owner: None,
            hist_len: 0,
            logits: None,
            check,
            before: BTreeMap::new(),
        }
    }
    fn find(&self, stores: &[Store], query: &[i64]) -> Option<usize> {
        let i = self.owner?;
        let st = &stores[i];
        let n = self.fixed.pos;
        (st.seq.pos >= n && st.seq.cap >= n && same(n as usize, &st.history, query, st.sealed))
            .then_some(i)
    }

    // Only rank 0 retains first-token logits. They are copied immediately,
    // since a graph replay may refill its output before the next admission.
    fn save(
        &mut self,
        m: &Model,
        stores: &mut [Store],
        i: usize,
        n: usize,
        lg: Option<&Tensor>,
        encoder: bool,
    ) {
        if let Some(old) = self.owner.take() {
            stores[old].unseal();
        }
        let st = &mut stores[i];
        let s = &st.seq;
        assert_eq!(s.pos, n as i64);
        assert_eq!(s.dec_pos, s.pos);
        assert_eq!(st.history.len(), n);
        assert!(s.vis.is_none() && s.ck_req.is_empty());
        let d = &mut self.fixed;
        retain_tail(d, s, encoder);
        copy_rings(s, d, self.check);
        d.pos = s.pos;
        d.dec_pos = s.dec_pos;
        self.hist_len = s.hist.len();
        self.logits = lg.map(|x| {
            let y = if let Some(mut dst) = self.logits.take().filter(|t| {
                t.size() == x.size() && t.kind() == x.kind() && t.device() == x.device()
            }) {
                dst.copy_(x);
                dst
            } else {
                x.copy()
            };
            if self.check {
                check_bytes(x, &y);
            }
            y
        });
        if self.check {
            self.before = committed_state(m, s);
        }
        st.sealed = true;
        self.owner = Some(i);
    }

    fn rewind(
        &self,
        m: &Model,
        pc: &mut Option<pcache_core::Cache>,
        stores: &mut [Store],
        i: usize,
        n: usize,
    ) {
        assert_eq!(self.owner, Some(i));
        let s = &self.fixed;
        assert_eq!(s.pos, n as i64);
        let st = &mut stores[i];
        assert!(st.sealed && st.seq.pos >= s.pos && st.seq.cap >= s.pos);
        assert!(st.history.len() >= n && st.seq.hist.len() >= self.hist_len);
        // A pending disk write owns references to this store's rows.
        // Rewind is the only destructive operation preserving this seal.
        if let Some(p) = pc.as_mut() {
            p.fence(i as u64);
        }
        st.relay.retain(|r| r.fits(n));
        let d = &mut st.seq;
        let mut hist = std::mem::take(&mut d.hist);
        hist.truncate(self.hist_len);
        m.reset_replacing_fixed(d, s.pos);
        d.vis = None;
        assert!(d.ced_tail.is_none() && d.ced_cnt.is_none());
        copy_rings(s, d, self.check);
        d.pos = s.pos;
        d.dec_pos = s.dec_pos;
        d.hw = s.pos;
        d.hist = hist;
        st.lookup_idx.rewind_prompt(&mut st.history, n);
        if self.check {
            assert_eq!(
                committed_state(m, d),
                self.before,
                "prompt state after rewind"
            );
        }
        eprintln!(
            "[ds41-prompt-snapshot] rank{} hit={n} store={i} check={}",
            m.sp.rank, self.check
        );
    }
}

// A frame that lost its lease still has an owner tag. Reassign that
// exact frame when this store comes back. Otherwise a stale frame
// could later clear the new owner's seal. Use empty and invalidated
// frames before displacing a live prompt, and prefer idle victims.
fn select_slot(
    owner: usize,
    frames: impl Iterator<Item = Option<usize>>,
    metadata: impl Fn(usize) -> (bool, bool, u64),
) -> usize {
    frames
        .enumerate()
        .min_by_key(|&(slot, entry)| {
            let (rank, tick) = match entry {
                Some(i) if i == owner => (0, 0),
                None => (1, 0),
                Some(i) => match metadata(i) {
                    (false, _, _) => (2, 0),
                    (true, busy, t) => (3 + u8::from(busy), t),
                },
            };
            (rank, tick, slot)
        })
        .expect("snapshot requires a frame")
        .0
}

pub(super) struct Bank {
    frames: Vec<Frame>,
}

impl Bank {
    pub(super) fn new(m: &Model, mode: u8, stores: usize) -> Self {
        let count = if mode == 0 { 0 } else { stores.min(4) };
        Self {
            frames: (0..count).map(|_| Frame::new(m, mode == 2)).collect(),
        }
    }
    // With stable prefill, only the prompt portion of a live seal is a
    // candidate. No part of subsequent decode has an encoder snapshot.
    pub(super) fn prefix(
        &self,
        st: &Store,
        i: usize,
        ids: &[i64],
        r: super::super::stable_prefill::Rules,
    ) -> usize {
        if !r.encoder {
            return r.ram(&st.history, ids);
        }
        if !st.sealed || st.sealed_picture.is_some() || st.busy {
            return 0;
        }
        let Some(f) = self.frames.iter().find(|f| f.owner == Some(i)) else {
            return 0;
        };
        let n = f.fixed.pos;
        if n <= 0 || n > st.seq.pos || n > st.seq.cap || f.fixed.ced_tail.is_none() {
            return 0;
        }
        st.history.get(..n as usize).map_or(0, |h| r.ram(h, ids))
    }

    // A private continuation is worthwhile only while there is room to
    // seal both prompts. Never reclaim a frame or a disk-backed lease to do it.
    pub(super) fn spare(&self, stores: &[Store], i: usize) -> bool {
        self.frames
            .iter()
            .any(|f| f.owner.is_none_or(|j| !stores[j].sealed))
            && !stores[i].busy
            && !stores[i].sealed
            && stores[i].segs.is_empty()
    }

    // Called before committing the admission plan. Pixels and geometry must match even if
    // every salted token matches. Prefer the complete prompt for extensions.
    pub(super) fn visual_parent(
        &self,
        stores: &[Store],
        ids: &[i64],
        pic: &Picture,
    ) -> Option<(usize, bool, usize)> {
        self.frames
            .iter()
            .filter_map(|f| {
                let i = f.owner?;
                let st = &stores[i];
                if !st.sealed || st.busy || st.sealed_picture.as_ref() != Some(pic) {
                    return None;
                }
                let full = f.fixed.pos as usize;
                let matches = |n: usize| n < ids.len() && st.history.get(..n) == Some(&ids[..n]);
                if full >= pic.end() && matches(full) && f.fixed.ced_tail.is_some() {
                    return Some((full, true, i));
                }
                (st.picture_cut.is_some() && matches(pic.end())).then_some((pic.end(), false, i))
            })
            .max()
    }

    pub(super) fn resume(
        &self,
        m: &Model,
        pc: &mut Option<pcache_core::Cache>,
        stores: &mut [Store],
        i: usize,
        to: usize,
        ids: &[i64],
        image: bool,
    ) -> bool {
        let n = ids.len();
        let st = &stores[i];
        let frame = self.frames.iter().find(|f| f.owner == Some(i));
        let ok = frame.is_some_and(|f| {
            st.sealed
                && (m.sp.rank != 0 || st.sealed_picture.is_some() == image)
                && st.seq.pos >= n as i64
                && st.seq.cap >= n as i64
                && st.history.get(..n) == Some(ids)
                && f.hist_len == n
                && st
                    .seq
                    .hist
                    .get(..n)
                    .is_some_and(|hist| m.valid_encoder(&f.fixed, ids, hist, image))
        });
        // Never let one rank resume while another one cold-starts.
        if !pcache_core::agree(ok, m.dev) {
            stores[i].unseal();
            return false;
        }
        let f = frame.unwrap();
        let cut = stores[i].picture_cut.clone();
        if to == i {
            f.rewind(m, pc, stores, i, n);
        } else {
            self.fork(m, pc, stores, i, to, n);
        }
        let st = &mut stores[to];
        let d = &mut st.seq;
        retain_tail(d, &f.fixed, true);
        d.dec_pos = 0;
        for w in d
            .win
            .iter_mut()
            .skip(m.c.n_layers / 2)
            .chain(d.mtp_win.iter_mut())
        {
            let _ = w.zero_();
        }
        // The next prefill replaces the frame. A cancellation in between
        // must not leave a second reader authorized by an obsolete seal.
        st.unseal();
        if image {
            st.picture_cut = cut;
        }
        true
    }

    pub(super) fn select(&self, stores: &[Store], i: usize) -> usize {
        select_slot(i, self.frames.iter().map(|f| f.owner), |j| {
            let st = &stores[j];
            (st.sealed, st.busy, st.used)
        })
    }
    fn slot(&self, i: usize) -> usize {
        self.frames
            .iter()
            .position(|f| f.owner == Some(i))
            .expect("missing snapshot")
    }
    pub(super) fn eligible(&self, n: usize, skip: bool) -> bool {
        // Nine rows is the first prompt to enter eager CED.
        !self.frames.is_empty() && !skip && n >= 9
    }
    pub(super) fn find(
        &self,
        stores: &[Store],
        query: &[i64],
        image: bool,
        read: impl FnOnce() -> Option<Picture>,
    ) -> (Option<usize>, Option<Picture>) {
        if !self.eligible(query.len(), false) {
            return (None, None);
        }
        let mut matches = self
            .frames
            .iter()
            .filter_map(|f| {
                let i = f.find(stores, query)?;
                (stores[i].sealed_picture.is_some() == image).then_some(i)
            })
            .peekable();
        if matches.peek().is_none() {
            return (None, None);
        }
        // Do not open a canvas until every id matches. Return the same
        // bytes on a miss so the encoder can consume them directly.
        let candidate = if image {
            let Some(pic) = read() else {
                return (None, None);
            };
            Some(pic)
        } else {
            None
        };
        let found = preferred(
            matches.filter(|&i| stores[i].sealed_picture == candidate),
            |i| stores[i].busy,
        );
        (found, if found.is_none() { candidate } else { None })
    }
    pub(super) fn save(
        &mut self,
        m: &Model,
        stores: &mut [Store],
        i: usize,
        n: usize,
        slot: usize,
        lg: Option<&Tensor>,
        encoder: bool,
    ) {
        assert!(self.eligible(n, false));
        assert!(slot < self.frames.len());
        assert!(self
            .frames
            .iter()
            .enumerate()
            .all(|(j, f)| j == slot || f.owner != Some(i)));
        let cut = stores[i].picture_cut.take();
        self.frames[slot].save(m, stores, i, n, lg, encoder);
        stores[i].picture_cut = cut;
    }
    pub(super) fn rewind(
        &self,
        m: &Model,
        pc: &mut Option<pcache_core::Cache>,
        stores: &mut [Store],
        i: usize,
        n: usize,
    ) {
        self.frames[self.slot(i)].rewind(m, pc, stores, i, n);
    }
    // Called only at admission on the main stream, between decode
    // steps. Keep both the original frame and the source lease intact
    // for the next reader. The destination gets no new seal.
    pub(super) fn fork(
        &self,
        m: &Model,
        pc: &mut Option<pcache_core::Cache>,
        stores: &mut [Store],
        from: usize,
        to: usize,
        n: usize,
    ) {
        assert!(from != to && self.eligible(n, false));
        let f = &self.frames[self.slot(from)];
        assert_eq!(f.owner, Some(from));
        let end = f.fixed.pos;
        assert_eq!(n as i64, end);
        let (src, dst) = private_target(pc, stores, from, to);
        assert!(src.sealed && src.history.len() >= n);
        let (s, d) = (&src.seq, &mut dst.seq);
        assert!(s.hist.len() >= f.hist_len && s.dec_pos >= end);
        m.reset_replacing_fixed(d, end);
        d.vis = None;
        copy_rows(m, s, d, 0, end, f.check);
        copy_rings(&f.fixed, d, f.check);
        d.pos = end;
        d.dec_pos = end;
        d.hw = end;
        d.hist.extend_from_slice(&s.hist[..f.hist_len]);
        dst.lookup_idx.clear();
        dst.history.clear();
        dst.history.extend_from_slice(&src.history[..n]);
        // No disk segment lineage is inherited from the live decoder.
        if f.check {
            assert_eq!(committed_state(m, d), f.before, "prompt state after fork");
        }
        eprintln!(
            "[ds41-prompt-fork] rank{} hit={n} from={from} to={to} check={}",
            m.sp.rank, f.check
        );
    }

    pub(super) fn logits(&self, i: usize) -> &Tensor {
        let frame = &self.frames[self.slot(i)];
        assert_eq!(frame.owner, Some(i));
        frame.logits.as_ref().expect("only the leader samples")
    }
}

#[cfg(test)]
mod tests {
    use super::same;
    #[test]
    fn collisions_reselect_only_the_old_slot() {
        use super::select_slot;
        let keys = [Some(0), Some(4), Some(8), Some(12)];
        for valid in 0..16 {
            for busy in 0..16 {
                let meta = |id| {
                    let bit = 1usize << (id / 4);
                    (valid & bit != 0, busy & bit != 0, 100u64 - id as u64)
                };
                for j in 0..4 {
                    assert_eq!(select_slot(4 * j, keys.into_iter(), meta), j);
                }
                let k = select_slot(16, keys.into_iter(), meta);
                let idle = valid & !busy;
                let want = if valid != 15 {
                    (0..4).find(|&j| valid & (1 << j) == 0).unwrap()
                } else if idle != 0 {
                    (0..4).rev().find(|&j| idle & (1 << j) != 0).unwrap()
                } else {
                    3
                };
                assert_eq!(k, want);
                assert_eq!(
                    select_slot(16, [Some(0), None, Some(8), None].into_iter(), meta),
                    1
                );
            }
        }
    }

    #[test]
    fn bounded_directory_across_repeated_eviction_and_reentry() {
        use super::select_slot;
        for n in 1..=4 {
            let mut slots = [None; 4];
            let mut stores = [(false, false, 0u64); 16];
            for t in 0..4096 {
                let i = (t * 7 + (t / 12) * 3) % stores.len();
                stores[(i + 1) % 16].0 = false;
                let slot = select_slot(i, slots[..n].iter().copied(), |j| stores[j]);
                assert!(slot < n);
                if let Some(old) = slots[slot] {
                    stores[old].0 = false;
                }
                slots[slot] = Some(i);
                stores[i] = (true, t % 3 == 1, t as u64);
                for (j, &(valid, _, _)) in stores.iter().enumerate() {
                    let count = slots.iter().filter(|&&v| v == Some(j)).count();
                    assert!(count <= 1 && (!valid || count == 1));
                }
            }
        }
    }
    #[test]
    fn never_target_an_active_owner() {
        use super::preferred;
        for mask in 0..16 {
            for present in 0..16 {
                let busy = |i: usize| mask & (1 << i) != 0;
                let found = || (0usize..4).filter(|&i| present & (1 << i) != 0);
                let idle = found().find(|&i| !busy(i));
                assert_eq!(preferred(found(), busy), idle.or_else(|| found().next()));
            }
        }
    }
    #[test]
    fn exact_lease_and_full_prompt_are_required() {
        for n in 1..=128 {
            let p: Vec<i64> = (1..=n as i64).collect();
            let mut h = p.clone();
            h.extend([57, 88, 129]);
            assert!(same(n, &h, &p, true));
            assert!(!same(n, &h, &p, false));
            assert!(!same(n, &h, &h, true));
            assert!(!same(n, &h[..n - 1], &p, true));
            for j in 0..n {
                let mut q = p.clone();
                q[j] += 1;
                assert!(!same(n, &h, &q, true));
                assert!(!same(n, &h, &p[..j], true));
            }
        }
        assert!(!same(0, &[], &[], true));
    }
}
