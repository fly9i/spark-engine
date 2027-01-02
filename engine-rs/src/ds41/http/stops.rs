//! Incremental UTF-8 stop matching for both completion endpoints.
//! Match the completed tokens in order, independent of transport batch
//! boundaries. Only a suffix that can still become a stop is held back.
#[derive(Clone)]
struct Marker {
    bytes: Box<[u8]>,
    fail: Vec<usize>,
    matched: usize,
}
#[derive(Clone)]
pub(super) struct Stops {
    markers: Vec<Marker>,
    pending: usize,
}

impl Stops {
    pub(super) fn new(stops: &[String]) -> Self {
        let mut markers = Vec::with_capacity(stops.len());
        for bytes in stops.iter().filter(|s| !s.is_empty()).map(String::as_bytes) {
            let mut fail = vec![0; bytes.len()];
            let mut k = 0;
            for i in 1..bytes.len() {
                while k != 0 && bytes[k] != bytes[i] {
                    k = fail[k - 1];
                }
                k += usize::from(bytes[k] == bytes[i]);
                fail[i] = k;
            }
            markers.push(Marker {
                bytes: bytes.into(),
                fail,
                matched: 0,
            });
        }
        Self { markers, pending: 0 }
    }

    /// The longest proper prefix of any stop at the end of the
    /// decoded content. Since both strings are well-formed UTF-8,
    /// removing this many bytes leaves a valid string.
    pub(super) fn pending(&self) -> usize {
        self.pending
    }

    /// Consume one decoded token. Return the byte index to truncate
    /// the whole content at. If multiple stops complete within this
    /// token, keep the earliest start among them. A match is terminal.
    pub(super) fn push(&mut self, offset: usize, piece: &str) -> Option<usize> {
        if self.markers.is_empty() || piece.is_empty() {
            return None;
        }
        self.pending = 0;
        let mut cut = usize::MAX;
        for m in &mut self.markers {
            let mut k = m.matched;
            for (j, &c) in piece.as_bytes().iter().enumerate() {
                while k != 0 && c != m.bytes[k] {
                    k = m.fail[k - 1];
                }
                k += usize::from(c == m.bytes[k]);
                if k == m.bytes.len() {
                    cut = cut.min(offset + j + 1 - k);
                    k = m.fail[k - 1];
                    break;
                }
            }
            m.matched = k;
            self.pending = self.pending.max(k);
        }
        (cut != usize::MAX).then_some(cut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(input: &[&str], stops: &[String], width: usize) -> (usize, String) {
        let mut sm = Stops::new(stops);
        let mut written = String::new();
        let mut all = String::new();
        let mut n = 0;
        for group in input.chunks(width) {
            for t in group {
                n += 1;
                let off = all.len();
                all.push_str(t);
                if let Some(cut) = sm.push(off, t) {
                    assert!(cut >= written.len(), "stop leaked before match");
                    written.push_str(&all[written.len()..cut]);
                    return (n, written);
                }
                let held = sm.pending();
                let expected = (1..=all.len())
                    .rev()
                    .find(|j| {
                        all.is_char_boundary(all.len() - j)
                            && stops.iter().any(|s| s.starts_with(&all[all.len() - j..]))
                    })
                    .unwrap_or(0);
                assert_eq!(held, expected);
            }
            written.push_str(&all[written.len()..all.len() - sm.pending()]);
        }
        written.push_str(&all[written.len()..]);
        (n, written)
    }
    #[test]
    fn all_groupings_stop_at_trigger_token() {
        for (pieces, markers, n, prefix) in [
            (vec!["1", "\n", "2", "\n", "3", "\n", "4"], vec!["\n3"], 5, "1\n2"),
            (
                vec!["甲开", "", "始咚", "结", "束乙", "漏"],
                vec!["结束", "终"],
                5,
                "甲开始咚",
            ),
            (
                vec!["a", "b", "a", "b", "a", "b", "a", "c", "d"],
                vec!["ababac"],
                8,
                "ab",
            ),
            (vec!["123", "456", "789"], vec!["23456", "345"], 2, "1"),
            (vec!["z", "a", "Z", "x"], vec!["aZx", "Z"], 3, "za"),
            (vec!["", "xx"], vec!["", "x"], 2, ""),
            (vec!["数字", "a", "bc"], vec!["abcde", "abcd"], 3, "数字abc"),
            (vec!["abc"], vec![], 1, "abc"),
        ] {
            let ss = markers.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            for width in 1..=pieces.len() {
                assert_eq!(
                    run(&pieces, &ss, width),
                    (n, prefix.to_string()),
                    "{pieces:?}/{width}"
                );
            }
        }
    }
    #[test]
    fn incremental_matches_ref_for_repeated_prefixes() {
        let alphabet = ["a", "b", "你", "a", "b", "b", "c", "a", "a"];
        for i in 0..alphabet.len() {
            for j in i + 1..=alphabet.len() {
                let ss = vec![alphabet[i..j].concat(), String::from("b你z")];
                let mut upto = String::new();
                for (m, t) in alphabet.iter().enumerate() {
                    upto.push_str(t);
                    if let Some(k) = ss.iter().filter_map(|s| upto.find(s)).min() {
                        for width in [1, 2, 8, 32] {
                            assert_eq!(run(&alphabet, &ss, width), (m + 1, upto[..k].to_owned()));
                        }
                        break;
                    }
                }
            }
        }
    }
}
