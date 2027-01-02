//! Read-ahead across the prefix-save boundary. Only the 1214 TP2
//! sequence-parallel text path can arm this hint. Nothing here creates
//! actual demand, edits an expert mapping or feeds a model activation.
use super::{expert_cache, kern};
use crate::rtorch::{Kind, Tensor};
use std::cell::Cell;

const E: usize = 384;
const H: i64 = 5120;
const FIRST: usize = 20;
const N: usize = 8;
pub(super) const LONG: usize = 12;
const _: () = assert!(E % 64 == 0 && FIRST + LONG < 40);
const ROWS: i64 = 127;
#[cfg(test)]
const WIDTH: usize = N * E;

extern "C" {
    fn ds41_route_bridge(
        logits: *const f32,
        bias: *const f32,
        packet: *mut u32,
        rows: i32,
        layers: i32,
        st: *mut std::ffi::c_void,
    ) -> i32;
}

pub(super) struct Bridge {
    weights: Tensor,
    scales: Tensor,
    bias: Tensor,
    armed_rows: Cell<i64>,
    base_budget: usize,
}

fn budget(rows: i64, base: usize, limit: usize, slots: usize) -> usize {
    if rows < 4096 || !(1..=128).contains(&base) {
        return 0;
    }
    // Bound speculative consumption independently of the prefetch worker
    // count. Keep room for demand and the next layer's regular hints.
    let scaled = base * rows.clamp(8192, 24576) as usize / 8192;
    scaled.min(limit).min(slots.saturating_sub(40)).min(120)
}

// The right operand of fp8_gemm_mx_q has one scale per 32x32
// block, unlike the 1x32 scales of the left (activation) operand.
// Quantize one gate at a time so the FP32 scratch stays layer-sized.
fn pack_gates(gates: &[(&Tensor, &Tensor)]) -> (Tensor, Tensor) {
    let mut weights = Vec::with_capacity(gates.len());
    let mut scales = Vec::with_capacity(gates.len());
    for (w, _) in gates {
        let block = super::model::quant_fp8_blocks(w);
        assert_eq!(block.w.size(), [E as i64, H]);
        assert_eq!(block.s.size(), [(E / 32) as i64, H / 32]);
        weights.push(block.w);
        scales.push(block.s);
    }
    (Tensor::cat(&weights, 0).contiguous(), Tensor::cat(&scales, 0).contiguous())
}

impl Bridge {
    pub(super) fn open(gates: &[(&Tensor, &Tensor)]) -> Option<Self> {
        let base_budget = std::env::var("DS41_EXPERT_BRIDGE").ok()?.parse().ok()?;
        let depth = match std::env::var("DS41_EXPERT_BRIDGE_LAYERS").as_deref() {
            Ok("12") => LONG,
            _ => N,
        };
        let gates = gates.get(..depth)?;
        if !(1..=128).contains(&base_budget)
            || !expert_cache::prefetch_on()
            || !expert_cache::scan_pf()
            || !expert_cache::split_prefill_on()
            || !super::model::ordered_split()
            || gates.iter().any(|(w, b)| {
                w.size() != [E as i64, H]
                    || b.size() != [E as i64]
                    || w.kind() != Kind::BFloat16
                    || b.kind() != Kind::Float
                    || !w.device().is_cuda()
                    || w.device() != b.device()
                    || w.device() != gates[0].0.device()
            })
        {
            return None;
        }
        // One load-time packing from the model's existing gates. No external
        // file and no activation re-quantization along the prompt path.
        let (weights, scales) = pack_gates(gates);
        let bias = Tensor::cat(
            &gates.iter().map(|(_, b)| b.shallow_clone()).collect::<Vec<_>>(),
            0,
        )
        .contiguous();
        Some(Self {
            weights,
            scales,
            bias,
            armed_rows: Cell::new(0),
            base_budget,
        })
    }

    pub(super) fn arm(&self, rows: usize) {
        self.armed_rows.set(i64::try_from(rows).unwrap_or(0));
    }

    pub(super) fn predict(&self, q: &Tensor, scales: &Tensor, t: i64, next: usize) -> Option<Forecast> {
        if self.armed_rows.replace(0) != t
            || t < 4096
            || next != 0
            || crate::tp::graph::capturing()
            || q.size() != [t, H]
            || scales.size() != [t, H / 32]
            || q.kind() != Kind::Uint8
            || scales.kind() != Kind::Uint8
            || !q.is_contiguous()
            || !scales.is_contiguous()
            || q.device() != self.weights.device()
            || scales.device() != q.device()
        {
            return None;
        }
        let x = q.narrow(0, t - ROWS, ROWS);
        let s = scales.narrow(0, t - ROWS, ROWS);
        let logits = kern::fp8_gemm_mx_q(&x, &s, &self.weights, &self.scales);
        let width = self.weights.size()[0];
        let depth = width / E as i64;
        let out = Tensor::zeros([width * 2], (Kind::Int, q.device()));
        // SAFETY: rows by (depth * 384) contiguous logits and matching biases.
        // Each CTA consumes one pair. The two reduction planes hold only
        // advice. The following host read synchronizes this stream.
        assert_eq!(
            unsafe {
                ds41_route_bridge(
                    logits.data_ptr().cast(),
                    self.bias.data_ptr().cast(),
                    out.data_ptr().cast(),
                    ROWS as i32,
                    depth as i32,
                    kern::rs_current_stream(),
                )
            },
            0,
            "expert bridge"
        );
        let scores = Vec::<i32>::try_from(&out).expect("expert bridge scores");
        Some(Forecast {
            scores,
            rows: t,
            base: self.base_budget,
        })
    }
}

// A rolling join between gate suggestions and *completed* CED windows.
// No keys, scores or token data are persisted. The masks are used only
// for ordering advisory reads, never for admission or for routing.
const WORDS: usize = LONG * E / 64;
type Mask = [u64; WORDS];

struct Window {
    prediction: Mask,
    demand: Mask,
}

pub(super) struct Patterns {
    completed: std::collections::VecDeque<Window>,
    pending: Option<Window>,
    next: usize,
}

fn consecutive(next: usize, step: Option<(usize, usize)>, end: usize) -> bool {
    step.is_some_and(|(layer, n)| {
        layer == next && layer < end && n == if layer < FIRST { 6 } else { 128 * 6 }
    })
}

impl Patterns {
    const HISTORY: usize = 7;

    fn new() -> Self {
        Self {
            completed: std::collections::VecDeque::with_capacity(Self::HISTORY),
            pending: None,
            next: 0,
        }
    }

    pub(super) fn open(world: usize, layers: usize, experts: usize) -> Option<Box<Self>> {
        (world == 2 && layers == 40 && experts == E
            && std::env::var("DS41_EXPERT_BRIDGE_MATCH").as_deref() == Ok("1")
            && std::env::var("DS41_EXPERT_BRIDGE_LAYERS").as_deref() == Ok("12"))
            .then(|| Box::new(Self::new()))
    }

    // A zero result still enables distance-aware ranking, without the
    // historical vote. A malformed packet takes the old, validated path.
    pub(super) fn start(&mut self, f: &Forecast) -> Option<Mask> {
        self.pending = None;
        if f.scores.len() != 2 * LONG * E {
            return None;
        }
        let (maxima, sums) = f.scores.split_at(LONG * E);
        let mut prediction: Mask = [0; WORDS];
        for (i, (&m, &s)) in maxima.iter().zip(sums).enumerate() {
            if !(0..=65535).contains(&m) || s < m || s > ROWS as i32 * m {
                return None;
            }
            if m > 0 {
                prediction[i / 64] |= 1 << (i % 64);
            }
        }
        let mut vote = [0; WORDS];
        let size: u32 = prediction.iter().map(|x| x.count_ones()).sum();
        if size < 128 {
            return None;
        }
        // Dice coefficient >= 3/4. Integer comparisons, newest on a tie.
        let (mut best_num, mut best_den) = (0, 1);
        for old in self.completed.iter().rev() {
            let mut same = 0;
            let mut total = size;
            for (a, b) in old.prediction.iter().zip(&prediction) {
                same += (a & b).count_ones();
                total += a.count_ones();
            }
            if same * 8 >= 3 * total && same * best_den > best_num * total {
                best_num = same;
                best_den = total;
                vote = old.demand;
            }
        }
        self.next = 0;
        self.pending = Some(Window { prediction, demand: [0; WORDS] });
        Some(vote)
    }

    pub(super) fn observe(&mut self, layer: usize, lookups: usize, ids: &[usize]) {
        let Some(w) = self.pending.as_mut() else { return };
        if !consecutive(self.next, Some((layer, lookups)), FIRST + LONG)
            || ids.is_empty() || ids.iter().any(|&e| e >= E)
        {
            self.pending = None;
            return;
        }
        if layer >= FIRST {
            for &e in ids {
                let i = (layer - FIRST) * E + e;
                w.demand[i / 64] |= 1 << (i % 64);
            }
        }
        self.next += 1;
        if self.next == FIRST + LONG {
            if self.completed.len() == Self::HISTORY {
                self.completed.pop_front();
            }
            self.completed.push_back(self.pending.take().unwrap());
        }
    }
}

pub(super) struct Forecast {
    scores: Vec<i32>,
    pub(super) rows: i64,
    base: usize,
}
impl Forecast {
    pub(super) fn depth(&self) -> usize {
        self.scores.len() / (2 * E)
    }
    #[cfg(test)]
    pub(super) fn keys(
        &self,
        slots: &[i32],
        limit: usize,
        free: usize,
        staged: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        self.ranked_keys(slots, limit, free, None, staged)
    }

    pub(super) fn ranked_keys(
        &self,
        slots: &[i32],
        limit: usize,
        free: usize,
        vote: Option<&Mask>,
        mut staged: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let cap = budget(self.rows, self.base, limit, free);
        let depth = self.depth();
        if cap == 0 || !matches!(depth, N | LONG) || slots.len() < (FIRST + depth) * E
            || self.scores.len() != 2 * depth * E {
            return vec![];
        }
        let (maxima, sums) = self.scores.split_at(depth * E);
        let mut ranked = Vec::with_capacity(depth * E);
        for (i, (&m, &s)) in maxima.iter().zip(sums).enumerate() {
            let key = FIRST * E + i;
            if m < 0 || s < m || m > 65535 || s > ROWS as i32 * 65535 || slots[key] >= 0 {
                continue;
            }
            let score = if let Some(bits) = vote.filter(|_| depth == LONG) {
                // Near layers have higher predictive precision. A strong
                // match may nominate an earlier actual demand even when
                // this gate did not select it. Never admit invalid scores.
                if s > ROWS as i32 * m {
                    continue;
                }
                let j = (i / E) as i64;
                let scale = if j == 0 { 15 } else { 10 };
                let bonus = if (bits[i / 64] >> (i % 64)) & 1 != 0 { 128000 } else { 0 };
                (3 * m + s) as i64 * scale * 256 / (10 + j) + 256 * bonus
            } else {
                if m == 0 {
                    continue;
                }
                (5 * m + s) as i64
            };
            if score > 0 && !staged(key) {
                ranked.push((std::cmp::Reverse(score), key));
            }
        }
        // Only the top cap keys can be submitted. The key is the unique
        // final tie breaker, so the prefix has exactly the full sort order.
        if ranked.len() > cap {
            ranked.select_nth_unstable(cap);
            ranked.truncate(cap);
        }
        ranked.sort_unstable();
        ranked.into_iter().map(|(_, key)| key).collect()
    }
}

/// Short-lived read-ahead across a prefix save. Only pread requests
/// named by this forecast are eligible. No completed buffer is pinned.
/// Completed reads go straight back to the normal tagged free queue.
pub(super) struct Handoff {
    bits: Box<[u64]>,
    next: usize,
    selected: usize,
    pub(super) retain: bool,
    pub(super) displaced: usize,
    pub(super) rotated: usize,
    useful: usize,
    ready: usize,
}

pub(super) fn carry() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_EXPERT_BRIDGE_CARRY").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

impl Handoff {
    #[cfg(test)]
    pub(super) fn new(keys: &[usize]) -> Option<Self> {
        Self::with_depth(keys, N)
    }
    pub(super) fn with_depth(keys: &[usize], depth: usize) -> Option<Self> {
        if !matches!(depth, N | LONG) || keys.is_empty() || keys.len() > 120 {
            return None;
        }
        let mut h = Self {
            bits: vec![0; depth * E / 64].into_boxed_slice(), next: 0, selected: 0,
            retain: std::env::var("DS41_EXPERT_BRIDGE_SLOTS").as_deref() == Ok("1"),
            displaced: 0, rotated: 0, useful: 0, ready: 0,
        };
        for &k in keys {
            let i = k.checked_sub(FIRST * E)?;
            *h.bits.get_mut(i / 64)? |= 1u64 << (i % 64);
        }
        h.selected = h.bits.iter().map(|x| x.count_ones() as usize).sum();
        Some(h)
    }

    #[inline]
    pub(super) fn contains(&self, key: usize) -> bool {
        let i = key.wrapping_sub(FIRST * E);
        i / 64 < self.bits.len() && (self.bits[i / 64] & (1u64 << (i % 64))) != 0
    }

    /// A six-expert single row has to be followed by the normal CED
    /// window. A discontinuity terminates the hint. Only the single
    /// row keeps pending reads; the window uses the regular scheduler.
    pub(super) fn enter(slot: &mut Option<Self>, step: Option<(usize, usize)>) {
        let Some(h) = slot.as_mut() else { return };
        let valid = consecutive(h.next, step, h.end());
        if valid { h.next += 1; } else { *slot = None; }
    }

    fn end(&self) -> usize {
        FIRST + self.bits.len() / (E / 64)
    }

    pub(super) fn pending(&self, k: usize) -> bool {
        self.next <= FIRST && self.contains(k)
    }

    pub(super) fn future(&self, k: usize) -> bool {
        k / E >= self.next && self.contains(k)
    }

    pub(super) fn sample(&mut self, outstanding: usize, needed: &[usize], ready: &[(usize, usize)]) {
        if self.next == 1 || self.next == FIRST {
            eprintln!(
                "[ds41-bridge] layer={} selected={} outstanding={outstanding}",
                self.next - 1, self.selected
            );
        }
        if self.next > FIRST {
            self.useful += needed.iter().filter(|&&k| self.contains(k)).count();
            self.ready += ready.iter().filter(|&&(k, _)| self.contains(k)).count();
        }
        if self.next == self.end() {
            eprintln!(
                "[ds41-bridge] selected={} needed={} ready={} evicted_early={} rotations={} retain={}",
                self.selected, self.useful, self.ready, self.displaced, self.rotated, self.retain
            );
        }
    }
}

/// Analytic oracle for both gate packing and its real GEMM consumer.
/// Row exponents deliberately differ within every 32x32 block.
pub(super) fn packing_test() {
    let rank = crate::tp::init_from_env().rank;
    for depth in [N, LONG] {
        packing_case(depth,rank);
    }
}
fn packing_case(depth: usize, rank: usize) {
    let _guard = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    let n = (depth * E) as i64;
    let power = |a: i64, b: i64| ((a * 11 + b * 3) % 13) - 9;
    let sign = |i: i64, j: i64| if (i ^ j) & 1 != 0 { 128u8 } else { 0u8 };
    let entry = |i: i64, j: i64| {
        let exp = power(i / 32, j / 32) - (i & 3);
        f32::from_bits(((exp + 127) as u32) << 23 | ((sign(i, j) as u32) << 24))
    };
    let raw: Vec<_> = (0..n * H).map(|k| entry(k / H, k % H)).collect();
    let w = Tensor::from_slice(&raw).view([n, H]).to_device(dev).to_kind(Kind::BFloat16);
    drop(raw);
    let bias = Tensor::zeros([E as i64], (Kind::Float, dev));
    let layers: Vec<_> = (0..depth).map(|j| w.narrow(0, (j * E) as i64, E as i64)).collect();
    let gates: Vec<_> = layers.iter().map(|g| (g, &bias)).collect();
    let (q, s) = pack_gates(&gates);
    let codes: Vec<_> = (0..n * H).map(|k| {
        let (i, j) = (k / H, k % H);
        sign(i, j) | (0x78 - 8 * (i as u8 & 3))
    }).collect();
    let exp: Vec<_> = (0..n * H / 1024).map(|k| {
        (119 + power(k / (H / 32), k % (H / 32))) as u8
    }).collect();
    assert!(q.equal(&Tensor::from_slice(&codes).view([n, H]).to_device(dev)));
    assert!(s.equal(&Tensor::from_slice(&exp).view([n / 32, H / 32]).to_device(dev)));
    let col = |j: i64| (j * 413 + H - 1) % H;
    let mut x = vec![0f32; (ROWS * H) as usize];
    for j in 0..ROWS {
        x[(j * H + col(j)) as usize] = 1.;
    }
    let x = Tensor::from_slice(&x).view([ROWS, H]).to_device(dev).to_kind(Kind::BFloat16);
    let (a, b) = kern::act_quant_fp8(&x);
    let expected: Vec<_> = (0..ROWS * n).map(|k| entry(k % n, col(k / n))).collect();
    let reference = Tensor::from_slice(&expected).view([ROWS, n]).to_device(dev).view_dtype(Kind::Int);
    let out = kern::fp8_gemm_mx_q(&a, &b, &q, &s);
    assert!(reference.equal(&out.view_dtype(Kind::Int)));
    // Deliberately rotate six tied winners independently across rows
    // and layers. sqrt(36) and sqrt(25) produce an exact 0.5 margin.
    let packet = Tensor::zeros([2*n], (Kind::Int, dev));
    let zero_bias = Tensor::zeros([n], (Kind::Float, dev));
    let mut logits = vec![25.0f32; (ROWS*n) as usize];
    let mut oracle = vec![0i32; (2*n) as usize];
    for row in 0..ROWS as usize {
        for layer in 0..depth {
            for t in 0..6 {
                let at = layer*E + (row*37 + layer*29 + t)%E;
                logits[row * n as usize + at] = 36.0;
                oracle[at] = 2048;
                oracle[n as usize+at] += 2048;
            }
        }
    }
    let logits = Tensor::from_slice(&logits).view([ROWS,n]).to_device(dev);
    // SAFETY: two independent planes, contiguous rows and one bias per
    // layer/expert. Reading the packet synchronizes before operands drop.
    assert_eq!(unsafe {
        ds41_route_bridge(logits.data_ptr().cast(),zero_bias.data_ptr().cast(),packet.data_ptr().cast(),
                          ROWS as i32,depth as i32,kern::rs_current_stream())
    },0);
    assert_eq!(Vec::<i32>::try_from(&packet).unwrap(),oracle);
    // Reproduce the old, valid-address but semantically wrong prefix.
    let (bad, row) = kern::act_quant_fp8(&w);
    let old = kern::fp8_gemm_mx_q(&a, &b, &bad, &row.narrow(0, 0, n / 32));
    let old = Vec::<f32>::try_from(&old.view([-1])).expect("old scale oracle");
    let wrong = old.iter().zip(&expected).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(wrong > 0);
    eprintln!(
        "[bridge-pack] rank{} weights={} scales={} values={} old_differences={wrong} bitwise OK",
        rank, codes.len(), exp.len(), expected.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    fn prediction(first: usize, n: usize) -> Forecast {
        let mut f = Forecast { scores: vec![0; 2 * LONG * E], rows: 8192, base: 72 };
        for i in first..first + n {
            f.scores[i] = 100;
            f.scores[LONG * E + i] = 220;
        }
        f
    }

    fn finish(p: &mut Patterns, id: usize) {
        for l in 0..FIRST + LONG {
            p.observe(l, if l < FIRST { 6 } else { 128 * 6 }, &[id, 383]);
        }
    }

    #[test]
    fn history_bounds_match_and_order() {
        let mut p = Patterns::new();
        let f = prediction(0, 256);
        assert_eq!(p.start(&f), Some([0; WORDS]));
        finish(&mut p, 277);
        assert_eq!(p.completed.len(), 1);
        assert_eq!(p.start(&prediction(65, 256)), Some([0; WORDS]));
        let matched = p.start(&prediction(64, 256)).unwrap();
        assert_eq!(matched[4], 1 << 21);
        assert_eq!(matched[WORDS-1], 1u64 << 63);
        assert_eq!(p.completed.len(), 1);
        let slots = vec![-1; 40 * E];
        let chosen = f.ranked_keys(&slots, 120, 160, Some(&matched), |_| false);
        assert_eq!(chosen.len(), 72);
        assert_eq!(chosen[0], FIRST * E + 277);
        assert_eq!(chosen[1], FIRST * E + 383);
        assert_eq!(*chosen.last().unwrap(), FIRST * E + 47);
        let mut blocked = slots;
        blocked[FIRST * E + 277] = 1;
        let keys = f.ranked_keys(&blocked, 1, 160, Some(&matched), |k| k == FIRST * E + 383);
        assert_eq!(keys, [(FIRST + 1) * E + 277]);
        for i in 1..=10 {
            let _ = p.start(&f);
            finish(&mut p, i);
        }
        assert_eq!(p.completed.len(), 7);
        assert_eq!(p.start(&f).unwrap()[0], 1 << 10);
        assert_eq!(p.completed[0].demand[0], 1 << 4);
    }

    #[test]
    fn history_discard_gaps_and_synthetic_shapes() {
        let mut p = Patterns::new();
        let f = prediction(0, 128);
        for (l, n, i) in [(0, 12, 7), (1, 6, 1), (0, 6, 384), (19, 768, 0)] {
            assert!(p.start(&f).is_some());
            p.observe(l, n, &[i]);
            assert!(p.pending.is_none());
        }
        let _ = p.start(&f);
        for l in 0..FIRST {
            p.observe(l, 6, &[2]);
        }
        p.observe(FIRST, 127 * 6, &[1, 3]);
        assert!(p.pending.is_none());
        assert!(p.completed.is_empty());
        assert!(p.start(&prediction(0, 127)).is_none());
        for (m, s) in [(0, 1), (1, 128), (-1, 0), (9, 8), (65536, 65536)] {
            let mut g = prediction(0, 128);
            g.scores[0] = m;
            g.scores[LONG * E] = s;
            assert!(p.start(&g).is_none());
        }
        let mut bad = prediction(0, 128);
        bad.scores.pop();
        assert!(p.start(&bad).is_none());
        assert!(p.pending.is_none());
    }

    #[test]
    fn handoff_exact_scope_and_termination() {
        let lo = FIRST * E;
        let hi = lo + WIDTH;
        assert!(Handoff::new(&[]).is_none());
        assert!(Handoff::new(&[lo-1]).is_none());
        assert!(Handoff::new(&[hi]).is_none());
        assert!(Handoff::new(&[usize::MAX]).is_none());
        assert!(Handoff::new(&[lo; 121]).is_none());
        let mut state = None;
        let mut max_ns = 0;
        // The staging limit is 192. Traverse the entire candidate
        // space twice plus 500 requests, including reuse and wrap.
        for i in 0..(WIDTH * 2 + 500) {
            let keys: [usize; 120] = std::array::from_fn(|j| lo + (i + j * 13) % WIDTH);
            let t = std::time::Instant::now();
            Handoff::enter(&mut state, None);
            assert!(state.is_none());
            state = Handoff::new(&keys);
            let h = state.as_ref().unwrap();
            assert_eq!(h.selected, keys.len());
            assert!(keys.iter().all(|&v| h.contains(v)));
            for k in [0, lo - 1, hi, usize::MAX, lo + (i + 1) % WIDTH] {
                assert!(!h.contains(k));
            }
            for l in 0..FIRST {
                Handoff::enter(&mut state, Some((l, 6)));
                assert!(state.is_some());
            }
            Handoff::enter(&mut state, Some((FIRST, 6)));
            assert!(state.is_none());
            max_ns = max_ns.max(t.elapsed().as_nanos());
        }
        assert!(max_ns < 100_000_000);
        assert!(std::mem::size_of::<Handoff>() <= 448);
        for wrong in [None, Some((1, 6)), Some((0, 0)), Some((0, 12)), Some((0, 768))] {
            state = Handoff::new(&[lo, hi - 1, lo]);
            assert_eq!(state.as_ref().unwrap().selected, 2);
            Handoff::enter(&mut state, wrong);
            assert!(state.is_none());
        }
        state = Handoff::new(&[hi - 1]);
        Handoff::enter(&mut state, Some((0, 6)));
        Handoff::enter(&mut state, Some((0, 6)));
        assert!(state.is_none());
    }

    #[test]
    fn full_order_and_handoff_endpoint() {
        let base = FIRST * E;
        for depth in [N, LONG] {
            let width = depth * E;
            let mut s = vec![0; 2*width];
            let mut slots = vec![-1; 40*E];
            let mut order = Vec::new();
            for i in 0..width {
                let m = (1 + i % 113) as i32;
                let sum = m * (1 + (i / 2 % 7) as i32);
                s[i] = m;
                s[i+width] = sum;
                if i%11 == 0 { slots[base+i] = 1; }
                if i%11 != 0 && i%13 != 0 {
                    order.push((std::cmp::Reverse(5*m+sum), base+i));
                }
            }
            order.sort_unstable();
            for cap in 1..=120 {
                let f = Forecast{scores: s.clone(), rows:8192, base:cap};
                let keys = f.keys(&slots,cap,160,|k| (k-base)%13 == 0);
                assert!(keys.iter().copied().eq(order.iter().take(cap).map(|p|p.1)));
            }
            let end = FIRST + depth;
            let mut h = Handoff::with_depth(&[base, base+width-1], depth);
            assert!(h.as_ref().unwrap().contains(base+width-1));
            assert!(Handoff::with_depth(&[base+width],depth).is_none());
            for l in 0..end {
                Handoff::enter(&mut h,Some((l,if l<FIRST {6} else {128*6})));
                assert!(h.is_some());
            }
            Handoff::enter(&mut h,Some((end,128*6)));
            assert!(h.is_none());
        }
        assert!(Handoff::with_depth(&[base], LONG+1).is_none());
    }

    #[test]
    fn reserved_buffers_and_min_length() {
        for (r, base, lim, free, expected) in [
            (4095, 48, 300, 160, 0),
            (4096, 48, 300, 160, 48),
            (8192, 48, 40, 160, 40),
            (32768, 48, 300, 160, 120),
            (12000, 48, 130, 39, 0),
            (12000, 48, 130, 41, 1),
            (16384, 48, 130, 160, 96),
            (4096, 129, 300, 160, 0),
            (i64::MAX, 5, 256, 200, 15),
        ] {
            assert_eq!(budget(r, base, lim, free), expected);
        }
    }
    #[test]
    fn only_cold_valid_distinct_unstaged_scores() {
        let mut f = Forecast {
            scores: vec![0; 2 * WIDTH],
            base: 4,
            rows: 8192,
        };
        let mut slots = vec![-1; 40 * E];
        let k = FIRST * E;
        slots[k + E + 1] = 33;
        for (i, m, s) in [
            (0, 9, 13),
            (E, 9, 13),
            (E + 1, 100, 800),
            (8, 50, 50),
            (17, 1, 23),
            (9, 600, 1),
            (10, 2, i32::MAX),
            (WIDTH - 1, 8, 32),
            (11, 2, -1),
            (24, 65536, 66536),
            (26, 1, 2),
        ] {
            f.scores[i] = m;
            f.scores[WIDTH + i] = s;
        }
        assert_eq!(
            f.keys(&slots, 9, 160, |i| i == k + 8),
            [k + WIDTH - 1, k, k + E, k + 17]
        );
        assert_eq!(f.keys(&slots, 1, 160, |_| false), [k + 8]);
        assert!(f.keys(&slots[..k + 1], 1, 100, |_| false).is_empty());
        f.scores.pop();
        assert!(f.keys(&slots, 1, 100, |_| false).is_empty());
    }
}
