// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Restrict the first-layer replay to a prefix of equal local shapes.
//! Other pieces retain their exact position in the original schedule.
use super::SpPart;

pub(super) struct Pages {
    pub parts: usize,
    pub real: i64,
    pub padded: i64,
    pub live: i64,
    pub pos: Vec<i64>,
}

pub(super) fn pages(parts: &[SpPart], lookup: &[i64]) -> Option<Pages> {
    let &(_, n, l, lo, nr) = parts.first()?;
    if !matches!((n, l, nr), (2048, 1024, 1024) | (4096, 1366, 1366 | 1364)) {
        return None;
    }
    let prefix = parts
        .iter()
        .take_while(|p| (p.1, p.2, p.3, p.4) == (n, l, lo, nr))
        .count();
    if prefix < 2 {
        return None;
    }
    let selected = lookup.get(..prefix * l as usize)?;
    let live = selected.iter().max().copied()? + 1;
    if live < 1 || live * 4 > prefix as i64 * nr * 3 {
        return None;
    }
    // Reserve one zero stream and the original norm kernel's padding
    // output. Real rows are numbered by first occurrence on this rank.
    let pos = selected.iter().map(|&j| if j < 0 { live } else { j }).collect();
    Some(Pages {
        parts: prefix,
        real: nr,
        padded: l,
        live,
        pos,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_does_not_address_a_valid_token() {
        let a = (0, 4096, 1366, 2732, 1364);
        let parts = [
            a,
            (4096, 4096, 1366, 2732, 1364),
            (8192, 4096, 1366, 2732, 1364),
            (12288, 4095, 1365, 2730, 1365),
        ];
        let lookup: Vec<_> = (0..1366 * 3)
            .map(|i| {
                if i % 1366 >= 1364 {
                    -1
                } else {
                    (i / 1366 * 1364 + i % 1366) % 1701
                }
            })
            .collect();
        let p = pages(&parts, &lookup).unwrap();
        assert_eq!((p.parts, p.live, p.real, p.padded), (3, 1701, 1364, 1366));
        assert_eq!(&p.pos[1363..1369], &[1363, 1701, 1701, 1364, 1365, 1366]);
        assert_eq!(p.pos[1366 + 337], 0);
        assert!(pages(&parts[..1], &lookup).is_none());
        assert!(pages(&parts, &lookup[..20]).is_none());
    }
    #[test]
    fn tiny_dictionary_and_fallback() {
        let a = (0, 2048, 1024, 1024, 1024);
        let parts = [a, (2048, 2048, 1024, 1024, 1024)];
        assert_eq!(pages(&parts, &vec![0; 2048]).unwrap().live, 1);
        assert!(pages(&parts, &(0..2048).collect::<Vec<_>>()).is_none());
        assert_eq!(
            pages(&parts, &(0..2048).map(|i| i % 1536).collect::<Vec<_>>())
                .unwrap()
                .live,
            1536
        );
        assert!(pages(&parts, &(0..2048).map(|i| i % 1537).collect::<Vec<_>>()).is_none());
    }
}
