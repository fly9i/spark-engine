//! The 1214 CED replay has up to 128 real rows. Collect the *current*
//! exact presence set and *next* advisory scores with one host transfer.
//! Keep the two parts disjoint. Neither the ranking nor IO completion order
//! can introduce a key into the demand set.
use crate::rtorch::{Kind, Tensor};
use std::sync::OnceLock;
const E: usize = 384;
const SET: usize = E / 32;
pub(crate) fn config() -> Option<(usize, u16)> {
    static FLAGS: OnceLock<Option<(usize, u16)>> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let cap = std::env::var("DS41_EXPERT_WINDOW").ok()?.parse::<usize>().ok()?;
        let gap = std::env::var("DS41_EXPERT_WINDOW_GAP")
            .unwrap_or_else(|_| "16".into())
            .parse::<u16>()
            .ok()?;
        ((1..=24).contains(&cap) && (1..=500).contains(&gap)).then_some((cap, gap))
    })
}
// The CED replay has only 128 rows. Even a few late reads can block a
// whole layer. Require the ordered pair buffer: readiness may change the
// hot/cold partition on each rank, never the accumulation or the routes.
pub(super) fn split_threshold() -> Option<usize> {
    static MIN: OnceLock<Option<usize>> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("DS41_EXPERT_WINDOW_SPLIT")
            .ok()?
            .parse()
            .ok()
            .filter(|v| (1..16).contains(v))
    })
}

pub(super) fn split_tail(layer: usize, lookups: usize, hot: usize, missing: usize, min: usize) -> bool {
    (20..39).contains(&layer)
        && lookups == 128 * 6
        && hot >= 16
        && (1..16).contains(&min)
        && (min..16).contains(&missing)
}

/// Count only new reads against the optional window budget. This
/// changes neither expert membership nor the stale-IO checks on submit.
pub(super) fn refill() -> bool {
    static REFILL: OnceLock<bool> = OnceLock::new();
    *REFILL.get_or_init(|| std::env::var("DS41_EXPERT_WINDOW_REFILL").as_deref() == Ok("1"))
}
/// Overlap only the end of the last demand batch with the next layer.
/// No request is issued from a layer whose slot choices are not final.
pub(super) fn early_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("DS41_EXPERT_WINDOW_EARLY")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=16).contains(n))
            .unwrap_or(0)
    })
}

pub(super) fn eligible(next: usize, remaining: usize, pending: usize, limit: usize) -> bool {
    (21..=39).contains(&next) && remaining == 0 && pending > 0 && pending <= limit
}

pub(crate) struct Packet {
    pub(crate) present: Vec<usize>,
    margin: [f32; E],
    pub(super) issued: bool,
}

extern "C" {
    fn ds41_route_window(
        top: *const i64,
        logits: *const f32,
        bias: *const f32,
        out: *mut u32,
        rows: i32,
        last: i32,
        st: *mut std::ffi::c_void,
    ) -> i32;
}

impl Packet {
    fn decode(buf: &[i32]) -> Option<Self> {
        if buf.len() != SET + E {
            return None;
        }
        let mut present = Vec::with_capacity(E);
        for (j, &word) in buf[..SET].iter().enumerate() {
            let mut v = word as u32;
            while v != 0 {
                present.push(j * 32 + v.trailing_zeros() as usize);
                v &= v - 1;
            }
        }
        let margin = std::array::from_fn(|i| f32::from_bits(buf[SET + i] as u32));
        Some(Self { present, margin, issued: false })
    }
    pub(crate) fn collect(top: &Tensor, logits: &Tensor, bias: &Tensor, last: bool) -> Option<Self> {
        let rows = logits.size()[0];
        if !(65..=128).contains(&rows)
            || top.size() != [rows, 6]
            || logits.size() != [rows, E as i64]
            || bias.numel() as usize != E
            || top.kind() != Kind::Int64
            || logits.kind() != Kind::Float
            || !top.is_contiguous()
            || !logits.is_contiguous()
            || !top.device().is_cuda()
            || top.device() != bias.device()
            || top.device() != logits.device()
            || crate::tp::graph::capturing()
        {
            return None;
        }
        let b = bias.to_kind(Kind::Float).contiguous();
        let out = Tensor::zeros([(E + SET) as i64], (Kind::Int, top.device()));
        // SAFETY: 12+384 words on this stream. The bitmap and the score
        // region use separate atomics. Synchronize via the one CPU read.
        assert_eq!(
            unsafe {
                ds41_route_window(
                    top.data_ptr().cast(),
                    logits.data_ptr().cast(),
                    b.data_ptr().cast(),
                    out.data_ptr().cast(),
                    rows as i32,
                    last as i32,
                    super::kern::rs_current_stream(),
                )
            },
            0,
            "window route"
        );
        let bits = Vec::<i32>::try_from(&out).expect("window packet");
        let result = Self::decode(&bits)?;
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            eprintln!(
                "[ds41-window] {} rows, {} host bytes, budget={:?}",
                rows,
                4 * bits.len(),
                config()
            )
        });
        Some(result)
    }
    pub(crate) fn cold(&self, slots: &[i32], layer: usize, limit: usize, gap: u16) -> Vec<usize> {
        let mut keys = Vec::with_capacity(E);
        if limit == 0 || gap == 0 || layer >= slots.len() / E {
            return keys;
        }
        let first = layer * E;
        for (i, &m) in self.margin.iter().enumerate() {
            if m.is_finite() && m >= gap as f32 * 0.001 && slots[first + i] < 0 {
                keys.push(i)
            }
        }
        keys.sort_unstable_by(|&i, &j| self.margin[j].total_cmp(&self.margin[i]).then(i.cmp(&j)));
        keys.truncate(limit);
        for k in &mut keys {
            *k += first
        }
        keys
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_replay_requires_a_real_tail() {
        for layer in [0, 19, 20, 21, 38, 39] {
            for rows in [1, 64, 65, 127, 128, 129, 1024] {
                for hot in [15, 16, 80] {
                    for missing in 0..=17 {
                        for min in [0, 1, 3, 15, 16] {
                            let expected = matches!(layer, 20 | 21 | 38)
                                && rows == 128 && hot >= 16 && min > 0
                                && missing >= min && missing < 16;
                            assert_eq!(split_tail(layer, rows * 6, hot, missing, min), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn early_only_at_demand_tail() {
        for layer in 0..=40 {
            for limit in 0..=16 {
                for pending in 0..=64 {
                    for left in [0, 1, 384] {
                        let expected = layer > 20 && layer < 40 && left == 0 && (1..=limit).contains(&pending);
                        assert_eq!(eligible(layer, left, pending, limit), expected);
                    }
                }
            }
        }
        let p = Packet::decode(&[0; SET + E]).unwrap();
        assert!(!p.issued);
    }

    #[test]
    fn packed_set_cannot_be_influenced_by_predictions() {
        let mut buf = [0i32; SET + E];
        assert!(Packet::decode(&buf[1..]).is_none());
        for n in 0..=E {
            if n > 0 {
                buf[(n - 1) >> 5] |= 1 << ((n - 1) & 31);
            }
            for i in 0..E {
                buf[SET + i] = [0, f32::NAN.to_bits() as i32, -1, (i as f32).to_bits() as i32][(n + i) % 4];
            }
            let p = Packet::decode(&buf).unwrap();
            assert!(p.present.iter().copied().eq(0..n));
        }
    }
    #[test]
    fn cold_only_nonfinite_ties_and_budget() {
        let mut v = Packet::decode(&[0; SET + E]).unwrap();
        let mut slots = [-1; 2 * E];
        v.margin[..9].copy_from_slice(&[0.6, 0.6, 0.5, 0.00001, f32::NAN, 1., 0., f32::INFINITY, -0.1]);
        slots[E + 5] = 17;
        assert_eq!(v.cold(&slots, 1, 24, 1), [E, E + 1, E + 2]);
        assert_eq!(v.cold(&slots, 1, 1, 1), [E]);
        assert!(v.cold(&slots, 1, 0, 1).is_empty());
        assert!(v.cold(&slots, 2, 8, 1).is_empty());
        assert!(v.cold(&slots, 0, 1, 0).is_empty());
    }
}
