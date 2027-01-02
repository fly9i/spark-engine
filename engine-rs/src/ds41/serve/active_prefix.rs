//! Hand an already computed text prefix to a later arrival on admission.
//! Never wait for a follower. Look at live leases only, between prefill
//! steps and before the other request can have a generated token. The disk
//! writer may still own reads on those rows. The consumer has its own KV.
use super::super::stable_prefill::Rules;
use super::{prefill_share::Stamp, Active, Store};

pub(super) fn requested() -> bool {
    std::env::var("DS41_SHARE_ACTIVE").as_deref() == Ok("1")
}

fn available(
    progress: usize,
    previous_hit: usize,
    prompt_len: usize,
    query_len: usize,
    minimum: usize,
) -> bool {
    // Exclude a fresh restore, re-admission, pure copy or a request
    // already decoding. Its own completed operation must have advanced
    // beyond the admission prefix. Never trade away a longer disk hit.
    previous_hit < progress && progress < prompt_len.min(query_len) && progress >= minimum
}

fn cut(r: Rules, q: &[i64], p: usize) -> bool {
    p != 0 && p < q.len() && (p == r.save_at(q.len()) || r.boundary(p, q.len()))
}

fn compatible(r: Rules, history: &[i64], query: &[i64], p: usize) -> bool {
    // The ready set proves the source is a live, non-media prefill.
    // A different final length makes a prompt-end cut non-transferable
    // unless it is also an independent boundary in the receiving plan.
    p == history.len()
        && p < query.len()
        && p != 0
        && history[p - 1] == query[p - 1]
        && cut(r, query, p)
        && query.starts_with(history)
}

fn stamp(uid: u64, end: usize, previous: Stamp) -> (u64, usize) {
    previous.filter(|&(_, n)| n == end).unwrap_or((uid, end))
}

pub(super) fn select(
    active: &[Active],
    stores: &[Store],
    rules: Rules,
    query: &[i64],
    minimum: usize,
) -> Option<(usize, (u64, usize))> {
    let mut best = None;
    let mut floor = minimum;
    for (i, a) in active.iter().enumerate() {
        let n = a.done_prompt;
        if a.cancelled
            || a.mm.is_some()
            || a.restore.is_some()
            || a.vis_gate.is_some()
            || !a.out.is_empty()
            || !available(n, a.hit, a.prompt.len(), query.len(), floor)
        {
            continue;
        }
        let s = &stores[a.store];
        if s.busy
            && s.seq.pos == n as i64
            && s.seq.cap >= s.seq.pos
            && cut(rules, &a.prompt, n)
            && compatible(rules, &s.history, query, n)
        {
            best = Some((i, stamp(a.mm_uid, n, a.shared)));
            floor = n + 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard() -> Rules {
        Rules::new(true, 32768, 1024, true)
    }

    #[test]
    fn live_steps_only_and_do_not_discard_a_longer_disk_hit() {
        assert!(available(8192, 0, 8193, 8193, 8192));
        assert!(available(8192, 4000, 8193, 8193, 0));
        for (n, h, p, q, m) in [
            (0, 0, 8193, 8193, 0),
            (8192, 8192, 8193, 8193, 0),
            (8192, 0, 8192, 8193, 0),
            (8192, 0, 8193, 8192, 0),
            (8192, 0, 8193, 8193, 8193),
        ] {
            assert!(!available(n, h, p, q, m));
        }
    }

    #[test]
    fn end_cut_requires_equal_length_and_matching_prefix() {
        let r = standard();
        let h = vec![2; 8192];
        let mut q = vec![2; 8193];
        q[8192] = 13;
        assert!(compatible(r, &h, &q, 8192));
        for i in 0..8192 {
            q[i] = 4;
            assert!(!compatible(r, &h, &q, 8192));
            q[i] = 2;
        }
        q.push(2);
        assert!(!compatible(r, &h, &q, 8192));
        assert!(!compatible(r, &h, &q, 8191));
    }

    #[test]
    fn only_full_grid_and_identical_end_are_reusable() {
        let r = standard();
        let mut q = vec![9; 55001];
        assert!(compatible(r, &q[..32768], &q, 32768));
        assert!(!compatible(r, &q[..16384], &q, 16384));
        q[5400] = 11;
        assert!(!compatible(r, &q[..5401], &q, 5401));
        assert!(!compatible(r, &q[..49152], &q, 49152));
        assert!(compatible(r, &q[..55000], &q, 55000));
    }

    #[test]
    fn copy_provenance_extends_only_current_operation() {
        assert_eq!(stamp(9, 77, None), (9, 77));
        assert_eq!(stamp(9, 77, Some((13, 77))), (13, 77));
        assert_eq!(stamp(9, 77, Some((13, 31))), (9, 77));
    }

    #[test]
    fn reusable_cuts_follow_the_cold_schedule() {
        let q = vec![7; 70000];
        for width in [8192, 16384, 32768] {
            let r = Rules::new(true, width, 1024, true);
            for n in [12, 1024, 1025, 8192, 8193, 32768, 32769, 47003, 65537] {
                let ids = &q[..n];
                let mut ends = vec![];
                let mut p = 0;
                while p < n {
                    p += r.piece(p, ids.len(), width, usize::MAX, r.save_at(n));
                    if p < n {
                        ends.push(p);
                    }
                }
                let allowed: Vec<_> = (0..=n + 1).filter(|&p| cut(r, ids, p)).collect();
                assert_eq!(allowed, ends);
            }
        }
    }
}
