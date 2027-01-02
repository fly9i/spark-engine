//! Run an already scheduled text prefill once for identical pieces in the
//! ready set. No waiting, cross-request hashing or writable KV aliasing.
//! Only the leader chooses work. The control channel orders the same
//! copies on every rank, including the handoff from a background writer.
use super::super::stable_prefill::Rules;
use super::{pc_fence, pcache_core, sample, Active, Ctrl, Model, Store, Tensor};
use serde_json::{json, Value};
use std::time::Instant;

pub(super) fn mode() -> u8 {
    let requested = match std::env::var("DS41_PREFILL_SHARE").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => return 0,
    };
    // Simultaneously reaching decode can change the verify batch.
    if !super::super::kern::inv_attn_split_on() {
        eprintln!("[ds41-prefill-share] disabled: enable batch invariant and split attention first");
        return 0;
    }
    requested
}

// Request IDs come from unrelated clients. mm_uid is a local admission
// number for *every* request. Only a completed device copy issues a stamp.
// A solo step, re-admission, cancellation or restore cannot forge one.
pub(super) type Stamp = Option<(u64, usize)>;

#[derive(Clone, Copy)]
struct Step<'a> {
    ids: &'a [i64],
    from: usize,
    end: usize,
    stamp: Stamp,
    save: bool,
    caps: bool,
}
impl Step<'_> {
    fn same(&self, b: &Step<'_>) -> bool {
        let p = self.from;
        p == b.from
            && self.end > p
            && self.end == b.end
            && (p == 0 || (self.stamp == b.stamp && self.stamp.is_some_and(|(_, end)| end == p)))
            && self.save == b.save
            && self.caps == b.caps
            && (self.end == self.ids.len()) == (b.end == b.ids.len())
            && self.ids[p..self.end] == b.ids[p..b.end]
    }
}
fn step(a: &Active, r: Rules, pc: bool, width: usize) -> Option<Step<'_>> {
    if a.mm.is_some()
        || a.vis_gate.is_some()
        || a.restore.is_some()
        || a.cancelled
        || !a.out.is_empty()
        || a.done_prompt >= a.prompt.len()
    {
        return None;
    }
    let r = r.for_request(a.encoder);
    let n = a.prompt.len();
    let save = r.save_at(n);
    let p = a.done_prompt;
    let e = p + r.piece(p, n, width, a.fork_at, save);
    // A follower cannot skip its own private in-piece checkpoint.
    if r.observed_fork(p, e, a.fork_at).is_some() { return None; }
    Some(Step {
        ids: &a.prompt,
        from: p,
        end: e,
        stamp: a.shared,
        save: pc && r.should_save(e, n, a.fork_at),
        caps: pc && save != usize::MAX && e < n,
    })
}

pub(super) fn plan(
    active: &[Active],
    ready: &[usize],
    mut lead: usize,
    r: Rules,
    pc: bool,
    width: usize,
) -> (usize, Vec<usize>) {
    let Some(a) = step(&active[lead], r, pc, width) else {
        return (lead, vec![]);
    };
    // The ready set already excludes KV-blocked, restoring and cancelled
    // requests. End and last must match the *unmodified* scheduler.
    let mut others: Vec<_> = ready
        .iter()
        .copied()
        .filter(|&j| j != lead && step(&active[j], r, pc, width).is_some_and(|b| a.same(&b)))
        .collect();
    // Within the same operation keep the existing producer if possible.
    // Reversing the copy after n-1 would otherwise make the last token
    // look like an entire prompt hit for the original producer.
    if let Some((owner, _)) = a.stamp {
        if let Some(j) = others.iter_mut().find(|i| active[**i].mm_uid == owner) {
            std::mem::swap(&mut lead, j);
        }
    }
    (lead, others)
}

pub(super) fn check_bytes(a: &Tensor, b: &Tensor) {
    assert_eq!(a.size(), b.size());
    assert_eq!(a.kind(), b.kind());
    let n = a.numel() * a.kind().elt_size_in_bytes();
    if n == 0 {
        return;
    }
    assert_ne!(a.data_ptr(), b.data_ptr(), "shared writable state");
    let (mut x, mut y) = (vec![0; n], vec![0; n]);
    a.contiguous().copy_data_u8(&mut x, n);
    b.contiguous().copy_data_u8(&mut y, n);
    assert!(x == y, "prefill copy mismatch in {n} bytes");
}

/// Rings and compressor groups, independent of the encoder-only CED
/// continuation. Prompt frames retain an immutable tail separately.
/// General prefill copies also need the CED tail below.
pub(super) fn copy_rings(s: &super::Seq, d: &mut super::Seq, check: bool) {
    let bulk = s.copy_fixed_arena(d);
    if !bulk || check {
        let move_fixed = |a: &Tensor, b: &mut Tensor| {
            if !bulk {
                b.copy_(a);
            }
            if check {
                check_bytes(a, b);
            }
        };
        for (v, w) in [(&s.win, &mut d.win), (&s.mtp_win, &mut d.mtp_win)] {
            assert_eq!(v.len(), w.len());
            for (a, b) in v.iter().zip(w) {
                move_fixed(a, b);
            }
        }
        for (&l, (a, b)) in &s.cstate {
            let (x, y) = d.cstate.get_mut(&l).unwrap();
            move_fixed(a, x);
            move_fixed(b, y);
        }
    }
}

fn copy_fixed(s: &super::Seq, d: &mut super::Seq, check: bool) {
    copy_rings(s, d, check);
    let owned = |x: &Tensor| {
        let y = x.copy();
        if check {
            check_bytes(x, &y);
        }
        y
    };
    d.ced_tail = s.ced_tail.as_ref().map(|(h, p, e)| (owned(h), owned(p), *e));
    d.ced_cnt = s.ced_cnt.as_ref().map(|(c, e)| (owned(c), *e));
}

// Append-only rows are valid up to the last *complete* compression
// group in end. A donor may be decoding well past that boundary.
pub(super) fn copy_rows(m: &Model, s: &super::Seq, d: &mut super::Seq, keep: usize, end: i64, check: bool) {
    assert!(keep as i64 <= end && end <= s.pos && end <= s.cap && end <= d.cap);
    for (&l, from) in &s.ckv {
        let div = m.c.compress[l];
        let k = keep as i64 / div;
        let stop = end / div;
        for (a, b) in [(from, &d.ckv[&l]), (&s.ikv[&l], &d.ikv[&l])] {
            if stop > k {
                b.narrow(0, k, stop - k).copy_(&a.narrow(0, k, stop - k));
            }
            if check && stop > 0 {
                check_bytes(&a.narrow(0, 0, stop), &b.narrow(0, 0, stop));
            }
        }
    }
}

fn copy(m: &Model, src: &Store, dst: &mut Store, keep: usize, pos: usize, check: bool) {
    let (s, d) = (&src.seq, &mut dst.seq);
    assert_eq!(s.pos, pos as i64);
    assert_eq!(src.history.len(), pos);
    assert!(pos as i64 <= d.cap && keep < pos);
    // Only full compressor rows are append-only. The previous open row
    // can have closed and therefore belongs to the delta. No stale rows
    // from a longer request may be visible after reset.
    if keep == 0 {
        m.reset_replacing_fixed(d, s.pos);
        dst.history.clear();
        dst.lookup_idx.clear();
    } else {
        assert_eq!(d.pos, keep as i64);
        assert_eq!(dst.history.len(), keep);
        if check {
            assert!(src.history[..keep] == dst.history[..]);
        }
        d.comp_log.clear();
        d.ck_cap.clear();
        d.ck_req.clear();
    }
    d.vis = None;
    copy_rows(m, s, d, keep, s.pos, check);
    copy_fixed(s, d, check);
    if d.hist.len() == keep && keep <= s.hist.len() {
        if check {
            assert!(d.hist == s.hist[..keep]);
        }
        d.hist.extend_from_slice(&s.hist[keep..]);
    } else {
        d.hist.clone_from(&s.hist);
    }
    d.pos = s.pos;
    d.dec_pos = s.dec_pos;
    d.hw = s.pos;
    dst.history.extend_from_slice(&src.history[keep..]);
    // Provenance only: identities of immutable pcache segments.
    dst.segs.clone_from(&src.segs);
}

/// Fence the destination before touching either lease. The source
/// remains immutable, including when a decoder still owns it.
pub(super) fn private_target<'a>(
    pc: &mut Option<pcache_core::Cache>,
    stores: &'a mut [Store],
    from: usize,
    to: usize,
) -> (&'a Store, &'a mut Store) {
    assert_ne!(from, to);
    pc_fence(pc, stores, to);
    if from < to {
        let (a, b) = stores.split_at_mut(to);
        (&a[from], &mut b[0])
    } else {
        let (a, b) = stores.split_at_mut(from);
        (&b[0], &mut a[to])
    }
}

pub(super) fn apply(
    m: &Model,
    pc: &mut Option<pcache_core::Cache>,
    stores: &mut [Store],
    cmd: &Value,
    mode: u8,
) {
    assert_ne!(mode, 0);
    let get = |k: &str| cmd[k].as_u64().unwrap() as usize;
    let (from, keep, end) = (get("from"), get("keep"), get("end"));
    let targets = cmd["to"].as_array().unwrap();
    for t in targets {
        let to = t.as_u64().unwrap() as usize;
        let (src, dst) = private_target(pc, stores, from, to);
        copy(m, src, dst, keep, end, mode == 2);
    }
    eprintln!(
        "[ds41-prefill-share] rank{} mode={mode} keep={keep} end={end} copies={}",
        m.sp.rank,
        targets.len()
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish(
    m: &Model,
    pc: &mut Option<pcache_core::Cache>,
    stores: &mut [Store],
    ctrl: &mut Ctrl,
    active: &mut [Active],
    lead: usize,
    followers: &[usize],
    rows: usize,
    lg: &Tensor,
    mode: u8,
) {
    let a = &mut active[lead];
    a.shared = None;
    if followers.is_empty() {
        return;
    }
    let now = Instant::now();
    let end = a.done_prompt;
    let keep = end - rows;
    let from = a.store;
    let stamp = Some((a.mm_uid, end));
    a.shared = stamp;
    let to: Vec<usize> = followers.iter().map(|&i| active[i].store).collect();
    let cmd = json!({"op":"prefill_copy","from":from,"keep":keep,"end":end,"to":to});
    ctrl.send(&cmd);
    apply(m, pc, stores, &cmd, mode);
    for &i in followers {
        let b = &mut active[i];
        assert_eq!(b.done_prompt, keep);
        b.done_prompt = end;
        // Prefix-hit metrics count contiguous shared input only, even
        // when the previous producer left or branched at this point.
        if b.hit == keep {
            b.src = "shared";
            b.hit = end;
        }
        b.shared = stamp;
        if end == b.prompt.len() {
            // First-token logits are read-only. Each request still uses
            // its own seed, temperature, EOS / stop policy and budget.
            b.out.push(sample(lg, b.temp, b.seed, end as i64));
            b.t_first = Some(Instant::now());
        }
        b.prefill_ms += now.elapsed().as_secs_f64() * 1e3;
    }
}

#[cfg(test)]
mod tests {
    use super::Step;
    #[test]
    fn share_requires_same_geometry_and_origin() {
        let a = [1, 2, 3, 4, 5];
        let b = [1, 2, 3, 4, 7];
        let u = Step {
            ids: &a,
            from: 0,
            end: 4,
            stamp: None,
            save: true,
            caps: true,
        };
        assert!(u.same(&Step { ids: &b, ..u }));
        for v in [
            Step {
                ids: &[1, 2, 3, 4],
                ..u
            },
            Step {
                ids: &[0, 2, 3, 4, 5],
                ..u
            },
            Step { from: 1, ..u },
            Step { end: 3, ..u },
            Step { save: false, ..u },
            Step { caps: false, ..u },
        ] {
            assert!(!u.same(&v));
        }
        let u = Step { from: 4, end: 5, ..u };
        assert!(!u.same(&u));
        let t = Step {
            stamp: Some((8, 4)),
            ..u
        };
        assert!(t.same(&t));
        assert!(!t.same(&Step { ids: &b, ..t }));
        assert!(!t.same(&Step {
            stamp: Some((9, 4)),
            ..t
        }));
        let bad = Step {
            stamp: Some((8, 3)),
            ..u
        };
        assert!(!bad.same(&bad));
    }
}
