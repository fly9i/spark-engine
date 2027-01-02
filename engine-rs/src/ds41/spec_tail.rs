//! A stop token is an output of its parent. accept_tree_path stops
//! before moving onto the matching node. No KV from that node or later
//! on the chain can be committed, even when the proposal was correct.
use super::tree::VerifyTree;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DS41_SPEC_TAIL").as_deref() == Ok("1")
            && super::kern::batch_inv_on()
            && !super::spec::rs_on()
            && !super::spec::stats_on()
            && !super::spec::ranks_on()
            && std::env::var_os("DS41_SPEC_MIN_P").is_none()
    })
}

// Use a single limit for the whole batch. Do not change the MTP batch
// shape if a mixture of long and short sequences can still use a block.
pub(super) fn short_limit(rooms: &[usize], block: usize) -> Option<usize> {
    rooms.iter().copied().max().filter(|&m| block != 0 && m <= block)
}

pub(super) fn eligible(trees: &[VerifyTree], exact_rows: usize) -> bool {
    !trees.is_empty()
        && trees.iter().map(VerifyTree::len).sum::<usize>() <= exact_rows
        && trees.iter().all(VerifyTree::is_chain)
}

pub(super) fn trim(t: &mut VerifyTree, eos: &[i64], custom: &[i64]) -> usize {
    debug_assert!(t.is_chain());
    if let Some(i) = t.ids[1..]
        .iter()
        .position(|x| eos.contains(x) || custom.contains(x))
    {
        let keep = i + 1;
        let removed = t.len() - keep;
        t.ids.truncate(keep);
        t.parents.truncate(keep);
        t.depths.truncate(keep);
        removed
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::super::tree::accept_tree_path;
    use super::*;

    #[test]
    fn never_split_a_mixed_batch() {
        assert_eq!(short_limit(&[], 5), None);
        assert_eq!(short_limit(&[0], 0), None);
        assert_eq!(short_limit(&[0, 0], 5), Some(0));
        for i in 0..=11 {
            let expect = if i <= 5 { Some(i) } else { None };
            assert_eq!(short_limit(&[i], 5), expect);
            assert_eq!(short_limit(&[0, i, 0, 0], 5), expect);
        }
        let small = VerifyTree::chain(vec![1, 2, 3]);
        let mut fork = small.clone();
        fork.parents[2] = 0;
        fork.depths[2] = 1;
        assert!(!eligible(&[small.clone(), fork], 16));
        assert!(!eligible(&[small.clone(), small.clone()], 5));
        assert!(eligible(&[small.clone(), small], 6));
    }
    #[test]
    fn terminal_is_emitted_by_parent() {
        for n in [1, 2, 3, 5, 6, 7, 11, 16, 17, 31, 32, 33, 63, 64] {
            let t = VerifyTree::chain((0..n).map(|i| i as i64).collect());
            for end in 0..=n {
                let stop = end as i64;
                let mut z = t.clone();
                let a = trim(&mut z, &[-1, 0], &[stop, -2]);
                assert_eq!(a, if end > 0 && end < n { n - end } else { 0 });
                assert_eq!(z, VerifyTree::chain(t.ids[..z.len()].to_vec()));
                let mut tmp = z.clone();
                assert_eq!(trim(&mut tmp, &[stop], &[]), 0);
                for j in 0..=n {
                    for y in [stop, -2, 98] {
                        let mut ys: Vec<_> = (1..=n).map(|i| i as i64).collect();
                        if j < n {
                            ys[j] = y;
                        }
                        let s = [stop, 0, -1, -2];
                        assert_eq!(
                            accept_tree_path(&t, &ys, &s),
                            accept_tree_path(&z, &ys[..z.len()], &s)
                        );
                    }
                }
            }
        }
    }
}
