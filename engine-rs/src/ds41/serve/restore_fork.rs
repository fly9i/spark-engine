//! One admission pass after an all-rank prefix restore. Only the leader
//! holds this ticket. It owns no tensor, token buffer, or reference to a
//! disk segment. A lease is always acquired before writing a destination.
//! No new request waits to form a group and a longer disk hit still wins.
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ready {
    pub(super) uid: u64,
    pub(super) store: usize,
    entry: u64,
    end: usize,
}

pub(super) fn mode(stable: bool, split: bool) -> u8 {
    match (stable, split, std::env::var("DS41_RESTORE_FORK").as_deref()) {
        (true, true, Ok("1")) => 1,
        (true, true, Ok("check")) => 2,
        _ => 0,
    }
}

// Copying a restored prefix to waiting leases delays the owner's
// first token. Only admit the single-row tail for which an independent
// restore would otherwise queue behind it. TP2 has less headroom.
pub(super) fn eligible(world: usize, restored: usize, prompt: usize) -> bool {
    let limit = match world {
        2 => crate::ds41::stable_prefill::DEFAULT_MIN,
        3 => 16 * 1024,
        _ => return false,
    };
    restored > 0 && restored <= limit && prompt == restored + 1
}

impl Ready {
    pub(super) fn new(uid: u64, store: usize, entry: u64, end: usize) -> Self {
        assert!(uid > 0 && end > 0);
        Self {
            uid,
            store,
            entry,
            end,
        }
    }

    // Cheap hint for one extra admission pass. Full comparison after the
    // ordinary stable cache lookup is mandatory even on a hint match.
    pub(super) fn may_match(self, history: &[i64], prompt: &[i64], image: bool) -> bool {
        !image
            && self.end == history.len()
            && self.end < prompt.len()
            && history[0] == prompt[0]
            && history[self.end - 1] == prompt[self.end - 1]
    }

    pub(super) fn matches(
        self,
        disk: (u64, usize),
        history: &[i64],
        prompt: &[i64],
        image: bool,
    ) -> bool {
        disk == (self.entry, self.end)
            && self.may_match(history, prompt, image)
            && prompt.starts_with(history)
    }

    pub(super) fn owner(self, store: usize, uid: u64, done: usize, live: bool) -> bool {
        live && self.store == store && self.uid == uid && self.end == done
    }
}

pub(super) fn final_stamp(
    source: &str,
    stamp: Option<(u64, usize)>,
    done: usize,
    len: usize,
) -> Option<(u64, usize)> {
    if !matches!(source, "disk" | "disk_fork") || done >= len || len - done != 1 {
        return None;
    }
    stamp.filter(|&(_, end)| end == done)
}

// A single restore can make several one-row prefills runnable together.
// Advancing round robin before each removal can leave the oldest one last.
// Only reorder that exact cohort. A mixed queue or another chunk of work
// still needs the regular turn policy. The caller filters blocked/cancelled
// requests, and the admission number breaks ties on a coarse host clock.
pub(super) fn first_in_restore(
    ready: &[usize],
    mut member: impl FnMut(usize) -> Option<((u64, usize), Instant, u64)>,
) -> Option<usize> {
    let (&first, rest) = ready.split_first()?;
    let (stamp, time, uid) = member(first)?;
    let mut best = (time, uid, first);
    for &i in rest {
        let (other, time, uid) = member(i)?;
        if other != stamp {
            return None;
        }
        best = best.min((time, uid, i));
    }
    Some(best.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_row_of_one_restore_respects_queue_time_and_cancellation() {
        let now = Instant::now();
        for n in 2..=8 {
            for skip in 0..=n {
                let mut ready: Vec<_> = (0..n).filter(|&i| i != skip).collect();
                for turn in 0..ready.len() {
                    ready.rotate_left(turn);
                    let expected = ready.iter().max().copied();
                    let pick = first_in_restore(&ready, |i| {
                        Some(((42, 1024), now + std::time::Duration::from_micros((n - i) as u64), i as u64))
                    });
                    assert_eq!(pick, expected);
                    assert_eq!(
                        first_in_restore(&ready, |i| Some(((42, 1024), now, i as u64))),
                        ready.iter().min().copied()
                    );
                }
            }
        }
    }

    #[test]
    fn require_fresh_restore_and_just_one_row() {
        let stamp = Some((88, 1024));
        for src in ["disk", "disk_fork", "cold", "restoring", "snapshot", "shared"] {
            for done in [0, 1023, 1024, 1025] {
                for len in [1023, 1024, 1025, 1026, 9999] {
                    let eligible = (src == "disk" || src == "disk_fork") && done == 1024 && len == 1025;
                    assert_eq!(final_stamp(src, stamp, done, len), if eligible { stamp } else { None });
                    assert_eq!(final_stamp(src, None, done, len), None);
                }
            }
        }
    }

    #[test]
    fn mixed_ready_queues_keep_round_robin() {
        let now = Instant::now();
        assert_eq!(first_in_restore(&[], |_| panic!()), None);
        for at in 0..4 {
            for unlike in [None, Some((2, 1024)), Some((1, 2048))] {
                let pick = first_in_restore(&[0, 1, 2, 3], |i| {
                    let stamp = if i == at { unlike? } else { (1, 1024) };
                    Some((stamp, now, i as u64))
                });
                assert_eq!(pick, None);
            }
        }
    }

    #[test]
    fn restore_limits_keep_only_a_proven_final_row() {
        for world in 1..=4 {
            for n in [0, 1, 1023, 1024, 1025, 16383, 16384, 16385] {
                let admitted = n != 0 && ((world == 2 && n <= 1024) || (world == 3 && n <= 16384));
                for extra in 0..=2 {
                    assert_eq!(eligible(world, n, n + extra), admitted && extra == 1);
                }
            }
            assert!(!eligible(world, usize::MAX, 0));
        }
    }

    #[test]
    fn no_prefix_shortcuts() {
        let r = Ready::new(7, 2, 81, 5);
        let q = [1, 2, 3, 4, 5, 6];
        let p = &q[..5];
        assert!(r.matches((81, 5), p, &q, false));
        assert!(r.matches((81, 5), p, &[1, 2, 3, 4, 5, 9, 6], false));
        for i in 0..5 {
            let mut v = q;
            v[i] += 9;
            assert_eq!(r.may_match(p, &v, false), (1..4).contains(&i));
            assert!(!r.matches((81, 5), p, &v, false));
        }
        assert!(!r.matches((81, 5), p, &q, true));
        for n in 0..=5 {
            assert!(!r.matches((81, 5), p, &q[..n], false));
        }
    }

    #[test]
    fn preserve_disk_order_and_require_the_same_restore() {
        let r = Ready::new(7, 2, 81, 3);
        let q = [1, 2, 3, 4, 5];
        for entry in [80, 81, 82] {
            for same in 0..=q.len() {
                for held in 0..=q.len() {
                    assert_eq!(
                        r.matches((entry, same), &q[..held], &q, false),
                        entry == 81 && same == 3 && held == 3
                    );
                }
            }
        }
    }

    #[test]
    fn owner_may_cancel_or_be_replaced() {
        let r = Ready::new(11, 2, 81, 4096);
        for slot in 0..8 {
            for uid in [10, 11, 12] {
                for done in [0, 4095, 4096, 4097] {
                    for live in [false, true] {
                        assert_eq!(
                            r.owner(slot, uid, done, live),
                            slot == 2 && uid == 11 && done == 4096 && live
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_and_single_pass() {
        let history = vec![9; 65535];
        let mut prompt = history.clone();
        prompt.push(41);
        for epoch in 1..=256 {
            let mut pending = Some(Ready::new(epoch, 0, epoch, history.len()));
            let ready = pending.take().unwrap();
            assert!(ready.matches((epoch, history.len()), &history, &prompt, false));
            assert!(pending.take().is_none());
        }
        assert!(std::mem::size_of::<Option<Ready>>() <= 48);
    }
}
