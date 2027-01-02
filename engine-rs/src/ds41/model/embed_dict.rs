// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Compact the vocabulary reduction, not the position-dependent encoder.
//! Keep one dictionary per *destination* across all its owned subranges.
//! Every source derives exactly the same padded set of reduction operands.
use super::SpPart;

pub(super) struct Plan {
    pub entries: Vec<i64>,
    pub lookup: Vec<i64>,
    pub width: i64,
}

pub(super) fn plan(
    ids: &[i64],
    parts: &[SpPart],
    vocab: i64,
    rank: usize,
    world: usize,
) -> Option<Plan> {
    if !matches!(world, 2 | 3)
        || rank >= world
        || !(1..=1 << 20).contains(&vocab)
        || !(128..=1 << 20).contains(&ids.len())
        || parts.is_empty()
    {
        return None;
    }
    let local: usize = parts.iter().map(|p| p.2 as usize).sum();
    let mut lookup = Vec::with_capacity(local);
    let mut dicts: [Vec<i64>; 3] = Default::default();
    // Each id is visited once in each destination. The high byte marks
    // the current destination, avoiding a table clear between owners.
    let mut seen = vec![0u32; vocab as usize];
    let mut width = 0;
    for (r, dict) in dicts.iter_mut().enumerate().take(world) {
        let mark = ((r + 1) as u32) << 24;
        for &(a, n, l, _, _) in parts {
            let lo = l * r as i64;
            let real = (n - lo).clamp(0, l);
            let begin = (a + lo.min(n)) as usize;
            for &id in &ids[begin..begin + real as usize] {
                let slot = seen.get_mut(id as usize)?;
                if (*slot & 0xff000000) != mark {
                    *slot = mark | dict.len() as u32;
                    dict.push(id);
                }
                if r == rank {
                    lookup.push((*slot & 0xffffff) as i64);
                }
            }
            if r == rank {
                // Old RS contributes +0 from every source for padded rows.
                lookup.resize(lookup.len() + (l - real) as usize, -1);
            }
        }
        width = width.max(dict.len());
    }
    if width == 0 || 8 * width > 7 * local {
        return None;
    }
    let mut entries = Vec::with_capacity(world * width);
    for (r, dict) in dicts.iter().enumerate().take(world) {
        entries.extend_from_slice(dict);
        entries.resize((r + 1) * width, 0);
    }
    assert_eq!(lookup.len(), local);
    Some(Plan {
        entries,
        lookup,
        width: width as i64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_ids_have_a_destination_local_slot() {
        let parts = [(0, 65, 22, 44, 21), (65, 64, 22, 44, 20)];
        let mut ids = vec![0; 129];
        ids[128] = 289;
        ids[48] = 289;
        let p = plan(&ids, &parts, 290, 2, 3).unwrap();
        assert_eq!(p.width, 2);
        assert_eq!(p.entries, [0, 0, 0, 0, 0, 289]);
        assert_eq!(p.lookup[4], 1);
        assert_eq!(p.lookup[21], -1);
        assert_eq!(p.lookup[41], 1);
        assert_eq!(&p.lookup[42..], &[-1, -1]);
        for v in [-1, 290, i64::MAX] {
            ids[43] = v;
            assert!((0..3).all(|r| plan(&ids, &parts, 290, r, 3).is_none()));
        }
    }
    #[test]
    fn unique_or_unusual_prompts_stay_dense() {
        let ids = (0..129).collect::<Vec<_>>();
        let parts = [(0, 65, 33, 33, 32), (65, 64, 32, 32, 32)];
        assert!(plan(&ids, &parts, 129, 1, 2).is_none());
        assert!(plan(&ids, &parts, 129, 0, 4).is_none());
    }
}
