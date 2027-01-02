//! Optional ranking for predicted reads one layer ahead. The model's
//! expert decisions and the cache admission rules are independent of it.
//! Learn from the next true routing bitmap, including guesses that were
//! filtered out or cancelled, never from the timing of an IO completion.
//! Only per-key counters are retained. No cross-request token storage.
const MAX_E: usize = 384;
const K: usize = 6;
#[derive(Clone, Copy, Default)]
struct Key {
    prior: f32,
    bad: u8,
    last: u64,
}
#[derive(Clone, Copy, Default)]
struct Vote {
    count: u16,
    rank: u8,
    margin: f32,
}
pub(super) struct Forecast {
    keys: Box<[Key]>,
    pending: [u64; 6],
    target: Option<usize>,
    layers: usize,
    ne: usize,
    now: u64,
    threshold: f32,
}
impl Forecast {
    pub(super) fn open(layers: usize, ne: usize) -> Option<Self> {
        let p = std::env::var("DS41_EXPERT_FORECAST").ok()?.parse::<u32>().ok()?;
        if !(1..1000).contains(&p) || layers < 2 || ne == 0 || ne > MAX_E {
            return None;
        }
        eprintln!("[ds41-excache] one-layer forecast enabled, threshold {p}/1000");
        Some(Self::new(layers, ne, p))
    }
    fn new(layers: usize, ne: usize, p: u32) -> Self {
        Self {
            layers,
            ne,
            now: 0,
            keys: vec![Key::default(); layers * ne].into_boxed_slice(),
            pending: [0; 6],
            target: None,
            threshold: (p as f32 / (1000 - p) as f32).ln(),
        }
    }
    pub(super) fn seed(&mut self, hits: &[u32]) {
        assert_eq!(hits.len(), self.keys.len());
        let denom = (hits.iter().map(|&h| h as u64).sum::<u64>() as f32 / (2 * hits.len()) as f32).max(1.);
        for (k, &h) in self.keys.iter_mut().zip(hits) {
            k.prior = 0.5 * (h as f32 / denom).ln_1p();
        }
    }
    pub(super) fn reset(&mut self) {
        self.target = None;
        self.pending.fill(0);
    }
    pub(super) fn observe(&mut self, layer: usize, counts: &[u32; MAX_E]) {
        self.now += 1;
        if self.target == Some(layer) {
            for (j, &mask) in self.pending.iter().enumerate() {
                let mut bits = mask;
                while bits != 0 {
                    let e = j * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let k = &mut self.keys[layer * self.ne + e];
                    k.bad = if counts[e] > 0 {
                        0
                    } else if self.now - k.last > 128 * self.layers as u64 {
                        1
                    } else {
                        (k.bad + 1).min(15)
                    };
                    k.last = self.now;
                }
            }
        }
        self.reset();
    }
    // Rounded log-odds coefficients on synthetic decoder traces. Threshold
    // on the raw score so no exp is needed. The margin is relative to the
    // weakest expert on the same row. Rows that agree
    // count as corroboration. A bad streak expires after 128 model passes.
    fn score(&self, k: usize, v: Vote) -> f32 {
        let hist = &self.keys[k];
        let bad = if self.now - hist.last <= 128 * self.layers as u64 {
            hist.bad as f32
        } else {
            0.
        };
        let discount = 3.125 * bad / (bad + 1.);
        let copies = if v.count == 1 {
            0.
        } else {
            0.75 * (v.count as f32).ln()
        };
        copies - 0.2 * v.rank as f32 + 14. * v.margin + hist.prior - discount
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(
        &mut self,
        layer: usize,
        slots: &[i32],
        pred: &[i64],
        wts: &[f32],
        rows: usize,
        lim: usize,
        rank: usize,
        min_w: f32,
    ) -> Option<Vec<usize>> {
        self.reset();
        if rows == 0
            || rows > MAX_E
            || pred.len() != K * rows
            || wts.len() != pred.len()
            || layer >= self.layers
            || slots.len() != self.keys.len()
        {
            return None;
        }
        let mut votes = [Vote::default(); MAX_E];
        let base = layer * self.ne;
        // Keep a deduplicated bitset for feedback. Store at most one vote
        // per predicted position, even if the exposure is below the gate.
        let mut pending = [0u64; MAX_E / 64];
        for (ids, ws) in pred.chunks_exact(K).zip(wts.chunks_exact(K)) {
            let floor = ws.iter().copied().fold(f32::INFINITY, f32::min);
            for (j, (&id, &w)) in ids.iter().zip(ws).enumerate() {
                let e = id as usize;
                if e >= self.ne || slots[base + e] >= 0 || !w.is_finite() || w < 0. {
                    continue;
                }
                pending[e / 64] |= 1u64 << (e % 64);
                if j >= rank || w < min_w {
                    continue;
                }
                let v = &mut votes[e];
                if v.count == 0 || j < v.rank as usize {
                    v.rank = j as u8;
                }
                v.count += 1;
                v.margin = v.margin.max((w - floor.max(0.)).min(1.));
            }
        }
        self.target = Some(layer);
        self.pending = pending;
        let shift = if layer >= self.layers / 2 { 1.125 } else { 0. };
        let cut = self.threshold + 1. - shift + 0.125 * (rows as f32).ln();
        let mut chosen = Vec::new();
        for (j, &mask) in pending.iter().enumerate() {
            let mut bits = mask;
            while bits != 0 {
                let e = j * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if votes[e].count == 0 {
                    continue;
                }
                let score = self.score(base + e, votes[e]);
                if score >= cut {
                    chosen.push((base + e, score));
                }
            }
        }
        chosen.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some(chosen.into_iter().take(lim).map(|(k, _)| k).collect())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learns_from_true_routes_not_from_what_was_submitted() {
        let mut f = Forecast::new(4, 384, 235);
        let slots = vec![-1; 4 * 384];
        let ids = [4, 5, 63, 64, 380, 383];
        let w = [0.25; 6];
        let first = f.select(2, &slots, &ids, &w, 1, 1, 6, 0.12).unwrap();
        assert_eq!(first, vec![772]);
        let mut cnt = [0; 384];
        cnt[383] = 3;
        f.observe(2, &cnt);
        assert_eq!(f.keys[772].bad, 1);
        assert_eq!(f.keys[768 + 383].bad, 0);
        assert_eq!(
            f.select(2, &slots, &ids, &w, 1, 4, 6, 0.).unwrap(),
            vec![768 + 383]
        );
        f.observe(1, &cnt);
        assert_eq!(f.keys[772].bad, 1);
        assert!(f.pending.iter().all(|&a| a == 0));
        for _ in 0..=(128 * 4 + 500) {
            f.observe(3, &cnt);
        }
        assert_eq!(first, f.select(2, &slots, &ids, &w, 1, 1, 4, 0.).unwrap());
    }
    #[test]
    fn cold_only_and_limits() {
        let mut f = Forecast::new(2, 8, 1);
        let mut slots = [-1; 16];
        slots[8] = 2;
        f.seed(&[0; 16]);
        let ids = [0, 1, 2, 3, 4, 5, 0, 2, 6, -1, 32, 5];
        let w = [0.5; 12];
        assert_eq!(
            f.select(1, &slots, &ids, &w, 2, 4, 3, 0.12).unwrap(),
            vec![10, 9, 14]
        );
        assert!(f.select(1, &slots, &ids, &w, 2, 4, 6, 0.51).unwrap().is_empty());
        assert!(f.select(1, &slots, &ids, &w[..2], 2, 4, 6, 0.).is_none());
        assert!(f.select(1, &slots, &ids, &w, usize::MAX, 4, 6, 0.).is_none());
        assert!(f.select(2, &slots, &ids, &w, 2, 4, 6, 0.).is_none());
        assert!(f
            .select(1, &slots, &ids, &[f32::NAN; 12], 2, 4, 6, 0.)
            .unwrap()
            .is_empty());
    }
    #[test]
    fn sustained_wrong_predictions_saturate_and_recover() {
        let mut f = Forecast::new(2, 8, 100);
        let ids = [0, 1, 2, 3, 4, 5];
        let mut visits = [0; MAX_E];
        for _ in 0..1000 {
            let _ = f.select(1, &[-1; 16], &ids, &[0.2; 6], 1, 3, 6, 0.);
            f.observe(1, &visits);
        }
        assert_eq!(f.keys[8].bad, 15);
        assert!(f
            .select(1, &[-1; 16], &ids, &[0.2; 6], 1, 3, 6, 0.)
            .unwrap()
            .is_empty());
        visits[0] = 1;
        f.observe(1, &visits);
        assert_eq!(f.keys[8].bad, 0);
        assert_eq!(
            f.select(1, &[-1; 16], &ids, &[0.2; 6], 1, 3, 6, 0.).unwrap(),
            vec![8]
        );
    }
}
