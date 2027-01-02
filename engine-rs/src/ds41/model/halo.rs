// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Window all-gather for chunks that save interior prefix checkpoints.
//! All ranks build the same union from absolute positions. Keep each
//! rank's tail, and the last W keys at every interior checkpoint.
//! Equalize the message lengths with *real rows* in increasing order.
//! A retained window is now a contiguous slice of the gathered packet,
//! even if it crosses a rank boundary. No gather of checkpoint metadata.

#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) width: i64,
    pub(crate) ranges: Vec<Vec<(i64, i64)>>,
    // (exclusive end in the original part, exclusive end in the packet)
    pub(crate) captures: Vec<(i64, i64)>,
}

// n and l describe the whole part. Never branch on rank-local rows.
pub(crate) fn layout(n: i64, l: i64, w: i64, world: i64, start: i64, ck: &[i64]) -> Option<Layout> {
    if !matches!(world, 2 | 3)
        || n <= 0
        || n > 1 << 20
        || w <= 0
        || start < 0
        || l != (n + world - 1) / world
        || l <= w
        || n - (world - 1) * l < w
    {
        return None;
    }
    let end = start.checked_add(n)?;
    let mut cuts: Vec<_> = ck
        .iter()
        .copied()
        .filter(|&p| p > start && p < end)
        .map(|p| p - start)
        .collect();
    if cuts.is_empty() {
        return Some(Layout {
            width: w,
            ranges: vec![],
            captures: vec![],
        });
    }
    if cuts.len() > 256 {
        return None;
    }
    cuts.sort_unstable();
    cuts.dedup();
    let (total, rows, window) = (n as usize, l as usize, w as usize);
    let mut keep = vec![0u8; total];
    for &cut in &cuts {
        let p = cut as usize;
        keep[p.saturating_sub(window)..p].fill(1);
    }
    let mut width = window;
    for rank in keep.chunks_mut(rows) {
        let from = rank.len() - window;
        rank[from..].fill(1);
        width = width.max(rank.iter().map(|&z| z as usize).sum());
    }
    if width >= rows || width > total - (world as usize - 1) * rows {
        return None;
    }
    let mut ranges = Vec::with_capacity(world as usize);
    let mut captures = Vec::with_capacity(cuts.len());
    let mut next = cuts.iter().copied().peekable();
    let mut sent = 0i64;
    for (r, rank) in keep.chunks_mut(rows).enumerate() {
        let mut pad = width - rank.iter().map(|&z| z as usize).sum::<usize>();
        for bit in rank.iter_mut().rev() {
            if pad == 0 {
                break;
            }
            if *bit == 0 {
                *bit = 1;
                pad -= 1;
            }
        }
        let mut schedule = Vec::new();
        let mut first = 0;
        for (i, &bit) in rank.iter().enumerate() {
            if bit == 0 {
                continue;
            }
            if i == 0 || rank[i - 1] == 0 {
                first = i;
            }
            if i + 1 == rank.len() || rank[i + 1] == 0 {
                schedule.push((first as i64, (i + 1 - first) as i64));
            }
            sent += 1;
            let end = (r * rows + i + 1) as i64;
            if next.peek() == Some(&end) {
                captures.push((end, sent));
                next.next();
            }
        }
        assert_eq!(sent, (r + 1) as i64 * width as i64);
        ranges.push(schedule);
    }
    assert_eq!(captures.len(), cuts.len());
    Some(Layout {
        width: width as i64,
        ranges,
        captures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(n: i64, world: i64, w: i64, start: i64, ck: &[i64]) -> bool {
        let l = (n + world - 1) / world;
        let Some(plan) = layout(n, l, w, world, start, ck) else {
            return false;
        };
        let mut packet = Vec::new();
        for rank in 0..world {
            let off = l * rank;
            let end = n.min(off + l);
            if plan.ranges.is_empty() {
                packet.extend(end - w..end);
            } else {
                for &(a, len) in &plan.ranges[rank as usize] {
                    assert!(a >= 0 && len > 0 && off + a + len <= end);
                    packet.extend(off + a..off + a + len);
                }
            }
            assert_eq!(packet.len() as i64, (rank + 1) * plan.width);
            assert!(packet[packet.len() - w as usize..]
                .iter()
                .copied()
                .eq(end - w..end));
        }
        assert!(packet.windows(2).all(|v| v[1] > v[0]));
        for &cp in ck {
            if cp <= start || cp >= start + n {
                continue;
            }
            let p = cp - start;
            let &(_, sent) = plan.captures.iter().find(|p0| p0.0 == p).unwrap();
            assert!(packet[(sent - p.min(w)) as usize..sent as usize]
                .iter()
                .copied()
                .eq((p - w).max(0)..p));
        }
        true
    }
    #[test]
    fn ranks_padding_and_all_short_cuts() {
        for world in [2, 3] {
            for n in 2..129 {
                let l = (n + world - 1) / world;
                for w in [1, 2, 5, 9, 11] {
                    for p in 1..n {
                        check(
                            n,
                            world,
                            w,
                            17,
                            &[17 + p, 18, 17 + p, 16 + n, 17 + n, 17, 18 + l, 16 + l],
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn service_geometry_and_fallbacks() {
        for world in [2, 3] {
            for n in [4058, 4059, 4060, 4095, 4096, 4097, 8192, 16384] {
                let l = (n + world - 1) / world;
                for p in [1, 127, 128, 129, l - 1, l, l + 1, n - 129, n - 1] {
                    assert!(check(n, world, 128, 0, &[p, 2048, 4096, n]));
                }
                assert!(check(n, world, 128, 0, &[]));
                assert!(check(
                    n,
                    world,
                    128,
                    14,
                    &(1..=32).map(|k| k * 512).collect::<Vec<_>>()
                ));
            }
        }
        assert!(layout(384, 128, 128, 3, 0, &[]).is_none());
        assert!(layout(
            4096,
            1366,
            128,
            3,
            0,
            &(1..32).map(|i| i * 128).collect::<Vec<_>>()
        )
        .is_none());
        assert!(layout(4096, 1366, 128, 3, i64::MAX, &[]).is_none());
        assert!(layout(4096, 1365, 128, 3, 0, &[]).is_none());
        assert_eq!(layout(4096, 1366, 128, 3, 0, &[2048, 4096]).unwrap().width, 256);
    }
}
