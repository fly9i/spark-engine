//! Optional TP2 cache admission. Keep scores by logical expert key, including
//! after eviction. Decay advances on demand, independently of IO completion.
//! Scan hits stay separate from demand history. Only a second broad prompt
//! before two rounds of decode gives a short lease to the scan working set.
//! For CED there is a second policy. It tilts warmup toward the full
//! encoder and prices only the part of a scan that has yet to execute.
//! Consume a weak lease for an isolated scan, a strong one on a burst.
//! The initial histogram is only a prior. No additional GPU or IO buffers.
//! The third policy scatters each fixed-size sample across the prewarmed
//! disk order and tracks synthetic activity independently of requests.
//! All storage is fixed at open. Reservations last until this layer's scatter.
const WINDOW: usize = 127;
const STEPS: usize = 8192;
const MAX_E: usize = 384;
const EMPTY: usize = usize::MAX;

// A window of 127 consecutive slots initially covers less than a layer.
// Choose a stride near one full turn per window, with a full-period walk
// even if the slot count is not a power of two or nearly all slots are pinned.
fn spread_stride(n: usize) -> usize {
    if n <= WINDOW {
        return 1;
    }
    let mut d = n.div_ceil(WINDOW);
    loop {
        let (mut a, mut b) = (n, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        if a == 1 {
            return d;
        }
        d += 1;
    }
}

#[derive(Default, Clone, Copy)]
struct Touch {
    short: u64,
    demand: u64,
}

struct Warm {
    priming: Option<Box<[u64]>>,
    // Only synthetic calls reach this state. No generated-token counter
    // or graph count is needed to identify the end of the short repeats.
    keep_seed: bool,
    swept: bool,
    graph: bool,
    keys: Box<[Touch]>,
    batch: u64,
    demand: u64,
    wide: bool,
}

impl Warm {
    #[inline]
    fn marked(bits: &[u64], k: usize) -> bool {
        (bits[k >> 6] >> (k & 63)) & 1 != 0
    }

    fn observe(&mut self, layer: usize, ne: usize, ids: &[usize], demand: bool, lookups: usize) {
        self.graph = demand;
        if demand {
            self.demand += 1;
            for &e in ids {
                self.keys[layer * ne + e].demand = self.demand;
            }
        } else {
            if layer == 0 {
                self.wide = lookups > 768 * 6;
                self.swept |= self.wide;
                if !self.wide {
                    self.batch += 1;
                }
            }
            if !self.wide {
                for &e in ids {
                    self.keys[layer * ne + e].short = self.batch;
                }
            }
        }
    }

    // Expect repeats for the short seed used to prime private stores.
    // A full sweep is a one-off. Its late window has no such lease.
    fn score(&self, k: usize, ne: usize, layers: u64, prior: f32) -> f32 {
        let t = self.keys[k];
        let mut s = prior;
        if t.demand > 0 && self.demand - t.demand < 2 * layers {
            s += 0.75;
        }
        if t.short > 0 && self.batch - t.short <= 1 {
            if !self.keep_seed {
                s += 0.25;
            } else if !self.graph || !self.swept {
                // Private stores start with the same seed. Keep it for
                // their replay around the full prefill. Once row graphs
                // resume, only the actual graph uses have a lease.
                s += 1.0;
            }
        }
        if k < self.keys.len() / 2 {
            s += 0.25;
        }
        if k < ne {
            s += 0.25;
        }
        s
    }
}

struct Heat {
    at: u64,
    recent: f32,
    prior: f32,
    scan: u64, // high bits: epoch, low bit: short replay
}

// One bit per key per scan for both halves. Rotate once at a real encoder
// boundary, including the elapsed inactive scans. No counter on each key.
struct ScanCost {
    bits: Box<[u8]>,
    narrow: u8,
    epoch: u64,
}
impl ScanCost {
    fn new() -> Self {
        Self {
            bits: vec![0; 40 * MAX_E].into_boxed_slice(),
            narrow: 0,
            epoch: 0,
        }
    }
    fn advance(&mut self, epoch: u64, narrow: bool) {
        let d = epoch - self.epoch;
        if d >= 8 {
            self.bits.fill(0);
            self.narrow = 0;
        } else if d != 0 {
            for v in self.bits.iter_mut() {
                *v >>= d;
            }
            self.narrow >>= d;
        }
        self.epoch = epoch;
        if narrow {
            self.narrow |= 128;
        }
    }
    fn record(&mut self, layer: usize, ids: &[usize]) {
        let row = &mut self.bits[layer * MAX_E..(layer + 1) * MAX_E];
        for &e in ids {
            row[e] |= 128;
        }
    }
    // Similar prompts by first-layer fan-out are stronger evidence of
    // reuse. Even the opposite class contributes to the general prior.
    fn replay(&self, k: usize, ahead: bool, narrow: bool) -> f32 {
        let h = self.bits[k];
        let prev = h & 127;
        let same = prev & if narrow { self.narrow } else { !self.narrow };
        let other = prev ^ same;
        let prob = 0.01 * (50 * same.count_ones() + 20 * other.count_ones()) as f32 + 0.002 * h as f32;
        prob + if ahead { 0.75 } else { 0. }
    }
}

// Timing hints for the 40-layer, 384-expert CED model only. Let the
// GPU hide bounded cold reads in encoder layers, rather than charging
// the same miss cost to a 32k projection and a 128-token replay.
struct Slack {
    // The normal CED workload supplies a dense encoder signal and a
    // much smaller decoder replay. The latter is expensive to miss.
    cost: Option<ScanCost>,
    history: bool,
    narrow: bool,
    long_run: u8,
    seeded: bool,
    active: bool,
    live: [i32; 40],
    hints: [i32; 20],
    // Upper 56 bits: scan epoch. Low 8: hit in each recent scan,
    // most recent in bit 7. Decoder only. Never trained by warmup.
    hits: Box<[u64]>,
}
impl Slack {
    fn new() -> Self {
        Self {
            cost: None,
            history: false,
            narrow: false,
            long_run: 0,
            seeded: false,
            active: false,
            live: [0; 40],
            hints: [0; 20],
            hits: vec![0; 20 * MAX_E].into_boxed_slice(),
        }
    }

    fn recent(entry: u64, epoch: u64) -> u64 {
        (entry & 255) >> (epoch - (entry >> 8)).min(8)
    }

    fn visit(&mut self, epoch: u64, layer: usize, ids: &[usize], lookups: usize) {
        if layer == 0 {
            self.active = lookups >= 6144 * 6;
            if self.history && self.active {
                // An unusually narrow first layer is a poor forecast of the
                // next normal prompt. Hold the last normal width in that case.
                self.narrow = ids.len() < 330;
                if let Some(cost) = &mut self.cost {
                    cost.advance(epoch, self.narrow);
                }
                if !self.narrow {
                    self.long_run = if lookups > 16384 * 6 {
                        (self.long_run + 1).min(3)
                    } else {
                        0
                    };
                }
            }
        }
        if !self.active {
            return;
        }
        if let Some(cost) = &mut self.cost {
            if layer >= 20 || !self.narrow {
                cost.record(layer, ids);
            }
        }
        if layer < 20 {
            if !self.narrow {
                self.hints[layer] = ids.len() as i32;
            }
        } else if self.cost.is_none() {
            for &e in ids {
                let v = &mut self.hits[(layer - 20) * MAX_E + e];
                *v = (epoch << 8) | 128 | Self::recent(*v, epoch);
            }
        }
    }

    fn score(&self, a: &Admission, k: usize, mut s: f32) -> f32 {
        let i = k / MAX_E;
        let v = &a.keys[k];
        let ahead = i > a.scan_layer;
        let ep = v.scan >> 1;
        let used = ep == a.epoch;
        let prev = v.scan != 0 && ep + 1 == a.epoch;
        if self.history {
            if i == 0 {
                // No preceding projection can hide the first layer's reads.
                return s + 2.0;
            }
            if i < 20 {
                if !ahead && !used && !self.narrow {
                    let votes = self.cost.as_ref().map_or(0, |m| m.bits[k].count_ones());
                    return -3.0 + 0.02 * v.prior + (votes as f32) * 0.001;
                }
                // Trade a bounded number of encoder reads (covered by
                // computation) for residency in the latency-bound replay.
                let spare = if self.cost.is_some() {
                    if a.long {
                        match self.long_run {
                            0 | 1 => 48,
                            2 => 72,
                            _ => 88,
                        }
                    } else {
                        16
                    }
                } else if a.long {
                    match self.long_run {
                        0 | 1 => 44,
                        2 => 64,
                        _ => 88,
                    }
                } else {
                    28
                };
                let h = self.hints[i];
                let expected = if h < 300 {
                    if a.long {
                        376
                    } else {
                        363
                    }
                } else {
                    h
                };
                let goal = (expected + if a.long { 371 } else { 354 }) / 2 - spare;
                if let Some(cost) = &self.cost {
                    // Only past scans enter the coverage estimate. The
                    // head cannot hide IO, the dense middle can hide some.
                    let deficit = (goal - self.live[i]).clamp(-48, 48);
                    let shown = (cost.bits[k] & 127).count_ones() as i32;
                    return s
                        + 0.001 * (40 * deficit + 125 * shown) as f32
                        + if ahead { 1.0 } else { 0.0 }
                        + if used || prev { 0.1 } else { 0.0 };
                }
                let goal = goal - if ahead { 6 } else { 0 };
                let deficit = (goal - self.live[i]).clamp(-48, 48);
                return s
                    + 0.05 * deficit as f32
                    + if ahead { 0.95 } else { 0.0 }
                    + if used || prev { 0.1 } else { 0.0 };
            }
            // Only the last row may be needed at the terminal projection.
            if i == 39 {
                s -= 1.0;
            }
            let bonus = if used || (prev && ahead) {
                0.5
            } else if !ahead {
                -0.25
            } else {
                0.0
            };
            if let Some(cost) = &self.cost {
                return s + bonus + cost.replay(k, ahead, self.narrow);
            }
            let h = Self::recent(self.hits[k - 20 * MAX_E], a.epoch);
            let earlier = (h & 127).count_ones() as f32;
            return s + bonus + 0.002 * h as f32 + 0.15 * earlier;
        }
        if i < 20 {
            let goal = if i == 0 {
                MAX_E as i32
            } else {
                // Use only the most recent observed width. Reserve less
                // capacity if the projection is long enough to hide IO.
                let h = self.hints[i];
                let target = match (a.long, h) {
                    (true, 0) => 377,
                    (false, 0) => 352,
                    (true, _) => h.clamp(364, 384),
                    (false, _) => h.clamp(300, 373),
                };
                target - if a.long { 36 } else { 12 } + if ahead { 4 } else { 0 }
            };
            if !ahead && !used {
                s = -2.0 + 0.02 * v.prior;
            } else {
                s += 0.04 * (goal - self.live[i]).clamp(-32, 32) as f32;
                if ahead {
                    s += 0.5;
                }
                if used || prev {
                    s += 0.1;
                }
            }
            if i == 0 {
                s += 1.0;
            }
        } else {
            if used || (prev && ahead) {
                s += 1.0;
            } else if !ahead {
                s -= 0.25;
            }
            s += Self::recent(self.hits[k - 20 * MAX_E], a.epoch) as f32 * 0.002;
        }
        s
    }
}

// An expert used throughout one short burst should not retain hundreds of
// votes after the burst ends. Keep one slow vote per separated episode and
// a short-term age bonus. Only demand advances the activation threshold.
// Score and history are per logical key and survive slot recycling.
// A prefill is an explicit boundary in the short-prompt workload. A
// large verification batch can have the same width and must never mark
// one. Per logical expert, track distinct spans and first-pass use with
// the same slow decay as the gap votes. No reserved slot or IO event
// changes this history.
struct PromptHistory {
    start: Option<u64>,
    opening: bool,
    mass: Box<[[f32; 2]]>,
}
impl PromptHistory {
    const ROUND: u64 = 40;
    const HORIZON: u64 = 128 * Self::ROUND;
    fn begin(&mut self, now: u64, rows: usize, last: bool) {
        self.start = (last && (9..=64).contains(&rows)).then_some(now);
        self.opening = self.start.is_some();
    }
    fn observe(&mut self, k: usize, now: u64, last: u64, decay: f32) {
        let [spans, opens] = &mut self.mass[k];
        *spans *= decay;
        *opens *= decay;
        if let Some(start) = self.start {
            if last <= start {
                *spans += 1.;
            }
            if self.opening && now - start <= Self::ROUND {
                *opens += 1.;
            }
        }
    }
    #[inline]
    fn price(&self, k: usize, v: &Heat, now: u64, votes: f32, w: [f32; 2]) -> Option<f32> {
        let start = self.start?;
        let elapsed = now - start;
        if elapsed > Self::HORIZON {
            return None;
        }
        let [spans, opens] = self.mass[k];
        // A shared opening often repeats at the next prompt but has
        // less value during generation. Clamp its contribution by
        // the actual episode count, including back-to-back prompts.
        let percent = if self.opening && elapsed <= Self::ROUND { 250. } else { -35. };
        let freq = votes + (spans - votes) * 0.25 + opens.min(votes) * percent * 0.01;
        let mut s = 9. * v.prior + freq.max(0.) * w[0];
        if v.at != 0 {
            let current = v.at > start;
            s += 18. * (if current { 1. } else { 0.2 }) * w[1];
            if current && now - v.at < Episodes::GAP {
                s += 20.;
            }
        }
        Some(s)
    }
}

struct Episodes {
    prompts: Option<PromptHistory>,
    calls: u64,
    votes: Box<[f32]>,
    weights: Box<[[f32; 2]]>,
    tail: [f32; 8],
}
impl Episodes {
    const START: u64 = 320 * 40;
    const GAP: u64 = 24 * 40;
    fn new(n: usize) -> Self {
        let mut tail = [0.; 8];
        for (i, v) in tail.iter_mut().enumerate() {
            *v = (-((i * STEPS) as f32) / 5120.).exp();
        }
        let weights = (0..STEPS)
            .map(|i| {
                let age = i as f32 * 0.2;
                [(-age / 1024.).exp(), 64. / (64. + age)]
            })
            .collect();
        Self {
            calls: 0,
            prompts: None,
            votes: vec![0.; n].into_boxed_slice(),
            weights,
            tail,
        }
    }
    #[inline]
    fn decay(&self, age: u64) -> [f32; 2] {
        let ticks = age >> 3;
        let w = self.weights[ticks as usize & (STEPS - 1)];
        if ticks < STEPS as u64 {
            return w;
        }
        // A constant last weight would pin very old experts indefinitely.
        // Decompose long ages into whole pages and one partial page.
        let pages = ticks / (STEPS as u64);
        let slow = if pages < 8 {
            self.tail[pages as usize] * w[0]
        } else {
            0.
        };
        [slow, 64. / (64. + ticks as f32 * 0.2)]
    }
    fn observe(&mut self, k: usize, now: u64, last: u64) {
        let age = now - last;
        let w = self.decay(age);
        if let Some(p) = &mut self.prompts {
            p.observe(k, now, last, w[0]);
        }
        let v = &mut self.votes[k];
        *v = *v * w[0] + if last == 0 || age >= Self::GAP { 1. } else { 0. };
    }
    #[inline]
    fn score(&self, k: usize, v: &Heat, now: u64) -> f32 {
        let age = now - v.at;
        let w = self.decay(age);
        let a = self.votes[k];
        if let Some(s) = self.prompts.as_ref().and_then(|p| p.price(k, v, now, a, w)) {
            return if k < MAX_E { s * 1.2 } else { s };
        }
        let mut s = 6. * v.prior + a * w[0];
        if v.at != 0 {
            s += 6. * w[1];
            if age < 24 * 40 {
                s += 20.;
            }
        }
        // Layer zero has no previous router to start a speculative read.
        if k < MAX_E {
            s *= 1.2;
        }
        s
    }
}

// An encoder scan can absorb more IO than an equally wide set of
// experts used by the 128-row replay. Price the next eviction, not all
// slots in a layer equally. Only the layer price changes on each pop.
// One vector per layer, never more than the fixed 40 * 384 candidates.
// No IO completions, local wall time, or future requests enter the order.
struct ScanOrder {
    queues: [Vec<(f32, usize)>; 40],
    price: [f32; 40],
    target: [i32; 20],
    last: Option<(u64, usize)>,
    dirty: u64,
    active: bool,
}
impl ScanOrder {
    const ALL: u64 = (1 << 40) - 1;
    fn new() -> Self {
        Self {
            queues: std::array::from_fn(|_| Vec::with_capacity(MAX_E)),
            price: [f32::INFINITY; 40],
            target: [0; 20],
            last: None,
            dirty: Self::ALL,
            active: false,
        }
    }
    fn observe(&mut self, point: Option<(u64, usize)>) {
        self.active = false;
        // A gap may have moved several layers from ahead to past.
        // A real decode can change all scores. Invalidate once, even if
        // there are many intervening one-row steps. Never sort on decode.
        self.dirty |= match (self.last, point) {
            (Some((old, i)), Some((epoch, j))) if epoch == old && j > i => {
                ((1u64 << (j + 1)) - 1) & !((1u64 << i) - 1)
            }
            _ => Self::ALL,
        };
        self.last = point;
    }
    fn priority(a: &Admission, m: &Slack, h: &ScanCost, k: usize) -> f32 {
        let i = k / MAX_E;
        if i == 0 {
            return 200.;
        }
        let v = &a.keys[k];
        let used = h.bits[k] & 128 != 0;
        let old = h.bits[k] & 127;
        let seen = old.count_ones() as f32;
        let recent = a.recent(k, a.now)
            + if v.at > 0 && a.now - v.at < 32 * a.layers {
                20.
            } else {
                0.
            };
        if i < 20 {
            if i <= a.scan_layer && !used && !m.narrow {
                return -40. + 0.01 * seen + v.prior;
            }
            return recent + 0.01 * (12. * v.prior + 12. * seen);
        }
        let same = (old & if m.narrow { h.narrow } else { !h.narrow }).count_ones();
        recent + 0.12 * v.prior + (seen * 15. + same as f32 * 45.) * 0.01 + if used { 0.6 } else { 0. }
            - if i == 39 { 1. } else { 0. }
    }
    fn prepare(&mut self, a: &Admission, slots: &[i32]) {
        let m = a.slack.as_ref().unwrap();
        let h = m.cost.as_ref().unwrap();
        while self.dirty != 0 {
            let layer = self.dirty.trailing_zeros() as usize;
            self.dirty &= self.dirty - 1;
            let q = &mut self.queues[layer];
            q.clear();
            let base = layer * MAX_E;
            for (e, &s) in slots[base..base + MAX_E].iter().enumerate() {
                if s >= 0 {
                    q.push((Self::priority(a, m, h, base + e), s as usize));
                }
            }
            // Keep low-cost entries at the back, breaking ties by slot.
            q.sort_unstable_by(|(x, i), (y, j)| y.total_cmp(x).then(j.cmp(i)));
        }
        // Soft targets for TP2. Extra slots can stay in later layers. The second
        // consecutive large scan gives up more encoder residency.
        for i in 0..40 {
            if i < 20 {
                let target = if !a.long {
                    335
                } else if m.long_run < 2 {
                    332
                } else {
                    272
                };
                let prev = m.hints[i];
                let bias = if prev > 290 {
                    (prev - if a.long { 373 } else { 358 }) / 2
                } else {
                    0
                };
                self.target[i] = target + bias;
            }
            self.update(i, m.live[i], i > a.scan_layer);
        }
        self.active = true;
    }
    fn update(&mut self, i: usize, live: i32, ahead: bool) {
        self.price[i] = match self.queues[i].last() {
            None => f32::INFINITY,
            Some(&(v, _)) => {
                if i < 20 {
                    v + ((self.target[i] - live).clamp(-48, 48) * 64) as f32 * 0.001
                        + if ahead { 1.25 } else { 0. }
                } else {
                    v + if ahead { 1.40 } else { 0. }
                }
            }
        };
    }
    fn pop(&mut self, live: &[i32; 40], owners: &[i32], pins: &[u64], pin: u64) -> usize {
        let current = self.last.unwrap().1;
        loop {
            let mut best = 0;
            for j in 1..40 {
                if self.price[j] < self.price[best] {
                    best = j;
                }
            }
            let (_, s) = self.queues[best].pop().expect("all expert cache slots pinned");
            let available = pins[s] != pin;
            self.update(best, live[best] - i32::from(available), best > current);
            // Pinned candidates are all from this layer. Its entries
            // will be rebuilt from actual ownership at the next visit.
            if available {
                assert!(owners[s] >= 0 && owners[s] as usize / MAX_E == best);
                return s;
            }
        }
    }
}

impl Admission {
    pub(super) fn with_scan_order(mut self, enabled: bool) -> Self {
        if enabled
            && self.slack.as_ref().is_some_and(|m| m.cost.is_some())
            && (9984..=10240).contains(&self.device)
        {
            self.order = Some(Box::new(ScanOrder::new()));
        }
        self
    }
    pub(super) fn prepare_scan(&mut self, slots: &[i32], occupied: usize) {
        if !self.order.as_ref().is_some_and(|q| q.last.is_some())
            || occupied != self.device
            || slots.len() != 40 * MAX_E
        {
            return;
        }
        // A caller can enter a real scan directly after prewarm.
        let m = self.slack.as_mut().unwrap();
        if !m.seeded {
            for (k, &s) in slots.iter().enumerate() {
                if s >= 0 {
                    m.live[k / MAX_E] += 1;
                }
            }
            m.seeded = true;
        }
        let mut q = self.order.take().unwrap();
        q.prepare(self, slots);
        self.order = Some(q);
    }
}

// An optional startup mask can save reads of experts that would be
// evicted unused. Keep a *private* copy of the eager placement only
// while there are holes. Neither GPU tables nor the prefetch/hit path
// can see this copy. Even an all-ones mask must be correct.
struct Cluster {
    physical: Box<[u16]>,
    pins: Box<[u64]>,
    calls: usize,
}

pub(super) struct Deferred {
    cluster: Option<Cluster>,
    slots: Box<[i32]>,
    owners: Box<[i32]>,
    remaining: usize,
    repaired: usize,
}

impl Deferred {
    /// Before an idle graph is captured, several stores see identical
    /// seed text. A hint may already contain that whole working set.
    /// Execute hits there while independently replaying the eager clock.
    /// This never supplies new routing decisions or model values.
    pub(super) fn cluster(
        keys: &mut Vec<usize>,
        free: &mut Vec<i32>,
        capacity: usize,
        physical: Box<[u16]>,
    ) -> Option<Box<Self>> {
        if capacity != free.len() || capacity != keys.len() || physical.len() != 40 * MAX_E {
            return None;
        }
        let (slots, owners) = Self::layout(keys, free);
        keys.clear();
        keys.extend(physical.iter().enumerate().filter_map(|(k, &s)| (s != u16::MAX).then_some(k)));
        free.clear();
        Some(Box::new(Self {
            slots, owners, remaining: 0, repaired: 0,
            cluster: Some(Cluster { physical, pins: vec![0; capacity].into_boxed_slice(), calls: 0 }),
        }))
    }

    pub(super) fn clustered(&self) -> bool {
        self.cluster.is_some()
    }

    pub(super) fn covered(
        &self, layer: usize, ids: &[usize], live: &[i32], synthetic_scan: bool,
    ) -> bool {
        self.cluster.as_ref().is_some_and(|c| {
            synthetic_scan && c.calls < 4 * 40 && layer == c.calls % 40
                && ids.iter().all(|&e| live[layer * MAX_E + e] >= 0)
        })
    }

    pub(super) fn replay(&mut self, a: &mut Admission, layer: usize, ids: &[usize], pin: u64) {
        let c = self.cluster.as_mut().unwrap();
        assert!(a.synthetic && pin > 0);
        c.calls += 1;
        let base = layer * MAX_E;
        for &e in ids {
            let s = self.slots[base + e];
            if s >= 0 {
                c.pins[s as usize] = pin;
            }
        }
        // The scan order is inactive during synthetic calls. Consume
        // virtual reservations immediately; all real weights are hot.
        for &e in ids {
            let k = base + e;
            if self.slots[k] < 0 {
                let s = a.reserve(k, &mut Vec::new(), &self.owners, &mut c.pins, pin);
                assert_eq!(a.consume(k), s);
                self.slots[self.owners[s] as usize] = -1;
                self.slots[k] = s as i32;
                self.owners[s] = k as i32;
            }
        }
    }

    /// Keep only the intersection, including slot number. A stale hint
    /// may cost extra reads. It cannot authorize a single stale hit.
    pub(super) fn reconcile(
        &mut self, live: &mut [i32], physical: &mut [i32], mut invalidate: impl FnMut(usize),
    ) -> (usize, usize) {
        let calls = self.cluster.take().unwrap().calls;
        for (&want, actual) in self.owners.iter().zip(physical) {
            if *actual == want {
                continue;
            }
            self.remaining += 1;
            if *actual >= 0 {
                let k = *actual as usize;
                live[k] = -1;
                invalidate(k);
                *actual = -1;
            }
        }
        (calls, self.remaining)
    }

    fn layout(keys: &[usize], free: &[i32]) -> (Box<[i32]>, Box<[i32]>) {
        let mut slots = vec![-1; 40 * MAX_E].into_boxed_slice();
        let mut owners = vec![-1; free.len()].into_boxed_slice();
        // Prewarm consumes free slots in this order, after sorting
        // each completed batch. Keep each original slot number.
        for (&k, &s) in keys.iter().zip(free.iter().rev()) {
            slots[k] = s;
            owners[s as usize] = k as i32;
        }
        (slots, owners)
    }


    pub(super) fn start(
        keys: &mut Vec<usize>,
        free: &mut Vec<i32>,
        hint: Option<(usize, Box<[u64]>)>,
    ) -> Option<Box<Self>> {
        let (size, bits) = hint?;
        if size != free.len() || size != keys.len() || bits.len() * 64 != 40 * MAX_E {
            return None;
        }
        let (slots, owners) = Self::layout(keys, free);
        keys.retain(|&k| bits[k >> 6] >> (k & 63) & 1 == 0);
        let remaining = size - keys.len();
        if remaining == 0 {
            return None;
        }
        free.clear();
        Some(Box::new(Self { slots, owners, remaining, repaired: 0, cluster: None }))
    }

    pub(super) fn slot(&self, key: usize) -> usize {
        if let Some(c) = &self.cluster {
            let s = c.physical[key];
            assert_ne!(s, u16::MAX);
            return s as usize;
        }
        usize::try_from(self.slots[key]).expect("missing startup placement")
    }

    pub(super) fn prepare(
        &self, a: &mut Admission, misses: &[usize], pins: &mut [u64], pin: u64,
    ) {
        // Pin *all* virtual hits before choosing the first victim, even
        // when a lower numbered key will miss in this same layer.
        let mut replacing = false;
        for &k in misses {
            let s = self.slots[k];
            if s >= 0 {
                pins[s as usize] = pin;
            } else {
                replacing = true;
            }
        }
        if replacing {
            a.prepare_scan(&self.slots, self.owners.len());
        }
    }

    pub(super) fn reserve(
        &mut self, a: &mut Admission, key: usize, physical: &[i32], pins: &mut [u64], pin: u64,
    ) -> usize {
        let s = self.slots[key];
        if s >= 0 {
            // A wrong prediction: demand IO will materialize this
            // virtual hit in its own slot. No hand advance or repricing.
            let s = s as usize;
            assert_eq!(physical[s], -1);
            assert_eq!(pins[s], pin);
            assert_eq!(self.owners[s], key as i32);
            self.remaining -= 1;
            if self.repaired == 0 {
                eprintln!("[ds41-retention] repairing a deferred startup read");
            }
            self.repaired += 1;
            return a.book(key, s);
        }
        let s = a.reserve(key, &mut Vec::new(), &self.owners, pins, pin);
        let old = self.owners[s];
        if physical[s] < 0 {
            self.remaining -= 1;
        } else {
            assert_eq!(physical[s], old);
        }
        self.slots[old as usize] = -1;
        self.owners[s] = key as i32;
        self.slots[key] = s as i32;
        s
    }

    pub(super) fn finished(&self) -> Option<usize> {
        (self.remaining == 0 && !self.clustered()).then_some(self.repaired)
    }
}

pub(super) struct Admission {
    order: Option<Box<ScanOrder>>,
    episodes: Option<Box<Episodes>>,
    retention: Option<Box<[u8]>>,
    slack: Option<Box<Slack>>,
    keys: Box<[Heat]>,
    decay: Box<[f32]>,
    cursor: usize,
    stride: usize,
    warm: Option<Warm>,
    synthetic: bool,
    device: usize,
    reserved: [(usize, usize); MAX_E],
    pending: usize,
    ne: usize,
    layers: u64,
    now: u64,
    epoch: u64,
    broad: Option<u64>,
    burst: bool,
    sweep: bool,
    scan_layer: usize,
    long: bool,
}

impl Admission {
    pub(super) fn new(layers: usize, ne: usize) -> Self {
        assert!(layers > 0 && (1..=MAX_E).contains(&ne));
        // Decay in units of eight layer visits. Floor at the prior after
        // more than twelve time constants for the 40-layer model.
        let tau = layers as f32 * 128.0;
        let decay = (0..STEPS).map(|i| (-(i as f32) * 8.0 / tau).exp()).collect();
        Self {
            keys: (0..layers * ne)
                .map(|_| Heat {
                    at: 0,
                    recent: 0.0,
                    prior: 0.0,
                    scan: 0,
                })
                .collect(),
            decay,
            order: None,
            cursor: 0,
            stride: 1,
            slack: None,
            episodes: None,
            retention: None,
            warm: None,
            synthetic: false,
            device: usize::MAX,
            reserved: [(EMPTY, EMPTY); MAX_E],
            pending: 0,
            ne,
            layers: layers as u64,
            now: 0,
            epoch: 0,
            broad: None,
            burst: false,
            sweep: false,
            scan_layer: 0,
            long: false,
        }
    }

    pub(super) fn with_sweeps(mut self, enable: bool) -> Self {
        self.sweep = enable && self.layers >= 2 && self.layers % 2 == 0;
        self
    }

    pub(super) fn spread(mut self, slots: usize, mapped: usize) -> Self {
        if self.sweep {
            self.stride = spread_stride(slots);
            self.warm = Some(Warm {
                priming: None,
                keep_seed: false,
                swept: false,
                graph: false,
                keys: vec![Touch::default(); self.keys.len()].into_boxed_slice(),
                batch: 0,
                demand: 0,
                wide: false,
            });
            // At most half the logical keys are encoder keys. The startup
            // order is sorted, so any slots after this cut hold decoder keys.
            // If there is less room than that, allow the normal mixed pool.
            if slots >= self.keys.len() / 2 && slots - mapped.min(slots) >= self.keys.len() / 2 {
                self.device = slots - mapped;
            }
        }
        self
    }
    pub(super) fn with_warm_keep(mut self, enabled: bool) -> Self {
        if let Some(warm) = &mut self.warm {
            warm.keep_seed = enabled;
        }
        self
    }

    pub(super) fn with_slack(mut self, enable: bool) -> Self {
        if enable && self.isolated() && self.layers == 40 && self.ne == MAX_E {
            self.slack = Some(Box::new(Slack::new()));
        }
        self
    }

    pub(super) fn with_scan_history(mut self, enabled: bool) -> Self {
        if let Some(m) = self.slack.as_mut() {
            m.history = enabled;
        }
        self
    }

    pub(super) fn with_scan_cost(mut self, enabled: bool) -> Self {
        if let Some(m) = &mut self.slack {
            if enabled && m.history {
                m.cost = Some(ScanCost::new());
                m.hits = Box::default();
            }
        }
        self
    }

    pub(super) fn with_episodes(mut self, enabled: bool) -> Self {
        self.episodes = (enabled && self.isolated() && self.layers == 40 && self.ne == MAX_E)
            .then(|| Box::new(Episodes::new(self.keys.len())));
        self
    }

    pub(super) fn with_prompt_history(mut self, enable: bool) -> Self {
        if let Some(m) = &mut self.episodes {
            m.prompts = enable.then(|| PromptHistory {
                start: None,
                opening: false,
                mass: vec![[0.; 2]; self.keys.len()].into_boxed_slice(),
            });
        }
        self
    }
    pub(super) fn begin_prompt(&mut self, rows: usize, last: bool) {
        if let Some(p) = self.episodes.as_mut().and_then(|m| m.prompts.as_mut()) {
            p.begin(self.now, rows, last);
        }
    }

    pub(super) fn with_retention(mut self, costs: Option<Box<[u8]>>) -> Self {
        if let Some(v) = costs {
            assert_eq!(v.len(), self.keys.len());
            assert!(self.episodes.is_some());
            self.retention = Some(v);
        }
        self
    }

    pub(super) fn with_priming(mut self, bits: Option<Box<[u64]>>) -> Self {
        if let Some(hints) = bits {
            // The table format and the initial TP agreement cover the
            // entire marker bitset. No data-dependent IO order enters it.
            assert_eq!(hints.len() * 64, self.keys.len());
            assert!(self.retention.is_some());
            self.warm.as_mut().unwrap().priming = Some(hints);
        }
        self
    }

    pub(super) fn isolated(&self) -> bool {
        self.warm.is_some()
    }

    pub(super) fn set_synthetic(&mut self, yes: bool) {
        self.synthetic = yes && self.isolated();
    }

    // Use the same immutable histogram as the base prewarm (agreed
    // across ranks). Under CED the encoder sees the whole prompt while
    // decoder replay covers one window. A mean count is one prior vote.
    pub(super) fn order_warm(&self, order: &mut [usize], hits: &[u32]) {
        assert_eq!(order.len(), self.keys.len());
        assert_eq!(hits.len(), self.keys.len());
        let cut = self.keys.len() / 2;
        let bonus = if self.sweep {
            hits.iter().map(|&n| n as u64).sum::<u64>() / hits.len() as u64
        } else {
            0
        };
        if let Some(bits) = self.warm.as_ref().and_then(|w| w.priming.as_deref()) {
            // Once at load, bias the initial set toward both the synthetic
            // working set and encoder keys exposed in the first full scan.
            // Use four mean counts for priming (in Q6 cost units),
            // three for the encoder. The rank term tapers to zero
            // after 7/8 of an encoder layer, then penalizes the tail.
            // Preserve hits for all subsequent demand and prefetch decisions.
            let costs = self.retention.as_deref().unwrap();
            let mut score: Vec<i64> = hits.iter().enumerate().map(|(k, &h)| {
                let encoder = if k < cut { bonus * 3 } else { 0 };
                let prime = if Warm::marked(bits, k) { bonus * 256 } else { 0 };
                ((h as u64 + encoder) * u64::from(costs[k]) + prime) as i64
            }).collect();
            // A uniform increase for encoder layers can leave the tail of
            // one layer blocking while the next has idle prefetch capacity.
            // Favor earlier ranks within each layer without changing ties.
            for layer in order[..cut].chunks_exact_mut(self.ne) {
                layer.sort_unstable_by_key(|&k| (std::cmp::Reverse(score[k]), k));
                for (rank, &k) in layer.iter().enumerate() {
                    score[k] += bonus as i64 * ((7 * self.ne / 8) as i64 - rank as i64) * 3;
                }
            }
            order.sort_unstable_by_key(|&k| (std::cmp::Reverse(score[k]), k));
            return;
        }
        order.sort_unstable_by_key(|&k| {
            let v = hits[k] as u64 + if k < cut { bonus } else { 0 };
            (std::cmp::Reverse(v), k)
        });
    }

    pub(super) fn seed(&mut self, hits: &[u32]) {
        assert_eq!(hits.len(), self.keys.len());
        let mean = hits.iter().map(|&v| v as u64).sum::<u64>() as f32 / hits.len() as f32;
        for (v, &n) in self.keys.iter_mut().zip(hits) {
            v.prior = (n as f32 / (mean / 8.0).max(1.0)).ln_1p() * 0.125;
        }
    }

    #[inline]
    fn recent(&self, k: usize, clock: u64) -> f32 {
        let v = &self.keys[k];
        let age = (clock - v.at) >> 3;
        if age >= STEPS as u64 {
            0.0
        } else {
            v.recent * self.decay[age as usize]
        }
    }

    pub(super) fn observe(
        &mut self,
        layer: usize,
        unique: &[usize],
        counts: Option<&[u32; MAX_E]>,
        lookups: usize,
    ) {
        assert_eq!(self.pending, 0, "unconsumed expert reservations");
        if let Some(order) = &mut self.order {
            let scan = !self.synthetic && counts.is_none() && if layer == 0 {
                lookups >= 6144 * 6
            } else {
                self.slack.as_ref().is_some_and(|m| m.active)
                    && self.broad.is_some_and(|at| self.now - at <= self.layers)
            };
            order.observe(scan.then_some((self.epoch + u64::from(layer == 0), layer)));
        }
        if self.synthetic {
            self.warm
                .as_mut()
                .unwrap()
                .observe(layer, self.ne, unique, counts.is_some(), lookups);
            return;
        }
        self.scan_layer = layer;
        let Some(cnt) = counts else {
            // Scans do not advance the demand clock. The first target
            // round after an all-scan prefill is already generation.
            if let Some(p) = self.episodes.as_mut().and_then(|m| m.prompts.as_mut()) {
                p.opening = false;
            }
            let wide = lookups > 768 * 6;
            if layer == 0 {
                self.epoch += 1;
                self.long = lookups > 16384 * 6;
                self.burst = wide && self.broad.is_some_and(|at| self.now - at <= 2 * self.layers);
                // Discount old decode demand only if the workload really
                // changed. One long prompt retains the normal demand set.
                if self.burst {
                    self.now += 256 * self.layers;
                }
                self.broad = wide.then_some(self.now);
            }
            if let Some(m) = &mut self.slack {
                m.visit(self.epoch, layer, unique, lookups);
            }
            let scan = if lookups < 100 * 6 {
                0
            } else {
                self.epoch * 2 + u64::from(!wide)
            };
            for &e in unique {
                self.keys[layer * self.ne + e].scan = scan;
            }
            return;
        };
        self.now += 1;
        if let Some(m) = &mut self.episodes {
            m.calls += 1;
            for &e in unique {
                let k = layer * self.ne + e;
                m.observe(k, self.now, self.keys[k].at);
            }
        }
        for &e in unique {
            let k = layer * self.ne + e;
            let add = 1.0 + cnt[e].saturating_sub(1).min(8) as f32 * 0.125;
            let next = (self.recent(k, self.now) + add).min(32.0);
            self.keys[k].at = self.now;
            self.keys[k].recent = next;
        }
    }

    #[inline]
    fn score(&self, k: usize, lease: bool) -> f32 {
        let v = &self.keys[k];
        // If a deferred warm-up runs after a real request, keep using
        // real scores without ageing or training them on any fake token.
        if self.synthetic && self.now == 0 && self.epoch == 0 {
            return self
                .warm
                .as_ref()
                .unwrap()
                .score(k, self.ne, self.layers, v.prior);
        }
        if !lease && !self.synthetic {
            if let Some(m) = &self.episodes {
                if m.calls >= Episodes::START {
                    return m.score(k, v, self.now);
                }
            }
        }
        let mut s = self.recent(k, self.now) + v.prior;
        if v.at > 0 && self.now - v.at < 32 * self.layers {
            s += 20.0;
        }
        if lease && !self.synthetic {
            if let Some(m) = &self.slack {
                if m.active {
                    return m.score(self, k, s);
                }
            }
        }
        // The tail is a smaller, latency-sensitive set. Keep at most the
        // current and previous scans, and stop as soon as decode resumes.
        if lease && self.sweep {
            let epoch = v.scan >> 1;
            let enc = k < self.keys.len() / 2;
            let ahead = k >= (self.scan_layer + 1) * self.ne;
            if epoch == self.epoch {
                // Encoder coverage saturates on very long scans. For the
                // first such scan keep room for a cold decoder window.
                s += if !enc {
                    1.5
                } else if self.burst {
                    1.0
                } else if self.long {
                    0.0
                } else {
                    0.125
                };
            } else if ahead {
                if self.burst {
                    if v.scan > 0 && epoch + 1 == self.epoch {
                        s += if enc { 1.5 } else { 2.25 };
                    }
                } else {
                    s += if enc { 0.5 } else { 0.125 };
                }
            } else if !enc || !self.burst {
                // This layer has passed and did not touch the key. Do not
                // displace a pending window row just to keep it resident.
                s = 0.0;
            }
        } else if lease && v.scan > 0 && (v.scan >> 1) + 1 >= self.epoch {
            s += if v.scan & 1 == 1 { 1.5 } else { 1.0 };
        }
        // The first layer has no preceding layer to cover an IO miss.
        if k < self.ne {
            s += 0.25;
        }
        s
    }

    // Allocate in ascending key order before splitting the miss list by
    // IO readiness. The hot map will omit *all* unmaterialized weights.
    // Check the current pin on every candidate. Even when only one slot
    // can be evicted this takes at most one turn of the hand.
    pub(super) fn reserve(
        &mut self,
        key: usize,
        free: &mut Vec<i32>,
        owners: &[i32],
        stamps: &mut [u64],
        pin: u64,
    ) -> usize {
        if let Some(m) = &mut self.slack {
            // Prewarm assigns physical slots directly before serving.
            if !m.seeded {
                for &k in owners {
                    if k >= 0 {
                        m.live[k as usize / MAX_E] += 1;
                    }
                }
                m.seeded = true;
            }
        }
        let slot = if let Some(s) = free.pop() {
            let j = s as usize;
            assert_eq!(owners[j], -1);
            j
        } else if let Some(order) = self.order.as_mut().filter(|m| m.active) {
            order.pop(&self.slack.as_ref().unwrap().live, owners, stamps, pin)
        } else {
            if let Some(q) = &mut self.order { q.dirty = ScanOrder::ALL; }
            let n = owners.len();
            let lease =
                (self.sweep || self.burst) && self.broad.is_some_and(|at| self.now - at <= self.layers);
            let mut best = EMPTY;
            let mut low = f32::INFINITY;
            // One immutable byte per logical key. Do not train on warmup
            // or reprice a full prompt scan. The denominator (64) is
            // common to this entire search and cancels in the comparison.
            let costs = if lease || self.synthetic { None } else { self.retention.as_deref() };
            let end = if key < self.keys.len() / 2 { self.device } else { n };
            for checked in 1..=n {
                let s = self.cursor;
                let next = s + self.stride;
                self.cursor = if next >= n { next - n } else { next };
                if s < end && stamps[s] != pin {
                    let k = owners[s] as usize;
                    let score = self.score(k, lease);
                    let score = costs.map_or(score, |v| score * f32::from(v[k]));
                    if score < low {
                        low = score;
                        best = s;
                    }
                }
                if checked >= WINDOW && best != EMPTY {
                    break;
                }
            }
            assert_ne!(best, EMPTY, "all expert cache slots pinned");
            best
        };
        if let Some(m) = &mut self.slack {
            // Account at reservation time on all ranks, independent of IO completion.
            if owners[slot] >= 0 {
                m.live[owners[slot] as usize / MAX_E] -= 1;
            }
            m.live[key / MAX_E] += 1;
        }
        stamps[slot] = pin;
        self.book(key, slot)
    }

    fn book(&mut self, key: usize, slot: usize) -> usize {
        let i = key % self.ne;
        assert_eq!(self.reserved[i].0, EMPTY);
        self.reserved[i] = (key, slot);
        self.pending += 1;
        slot
    }

    pub(super) fn consume(&mut self, key: usize) -> usize {
        let p = &mut self.reserved[key % self.ne];
        assert_eq!(p.0, key, "missing or stale expert reservation");
        self.pending -= 1;
        std::mem::replace(p, (EMPTY, EMPTY)).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_scans_retain_eager_order_after_interruptions() {
        const K: usize = MAX_E * 40;
        for (size, stop) in [(9984, 0), (9984, 21), (10240, 39), (10240, 160)] {
            let build = || Admission::new(40, MAX_E).with_sweeps(true).spread(size, 0)
                .with_slack(true).with_scan_history(true).with_scan_cost(true)
                .with_scan_order(true).with_episodes(true);
            let mut eager = build();
            let mut grouped = build();
            // Artificially put a quarter of every layer in noncanonical slots.
            let mut keys: Vec<_> = (0..size).collect();
            let mut free: Vec<_> = (0..size as i32).rev().collect();
            let mut layout = vec![u16::MAX; K];
            let mut live = vec![-1; K];
            let mut physical = vec![-1; size];
            let mut canonical: Vec<_> = (0..size as i32).collect();
            let mut map = vec![-1; K];
            map[..size].copy_from_slice(&canonical);
            let mut stamps = vec![0; size];
            let ids: Vec<_> = (0..MAX_E).step_by(4).collect();
            for (s, k) in (0..K).step_by(4).enumerate() {
                let j = size - 1 - s;
                layout[k] = j as u16;
                live[k] = j as i32;
                physical[j] = k as i32;
            }
            let mut d = Deferred::cluster(&mut keys, &mut free, size, layout.into_boxed_slice()).unwrap();
            assert!(free.is_empty() && d.clustered() && d.finished().is_none());
            assert_eq!(keys.len(), K / 4);
            for k in keys { assert_eq!(physical[d.slot(k)], k as i32); }
            assert!(!d.covered(0, &[1], &live, true));
            assert!(!d.covered(1, &ids, &live, true));
            for j in 0..stop {
                let layer = j % 40;
                assert!(d.covered(layer, &ids, &live, true));
                let base = layer * MAX_E;
                let pin = j as u64 + 1;
                for a in [&mut eager, &mut grouped] {
                    a.set_synthetic(true);
                    a.observe(layer, &ids, None, 384);
                }
                d.replay(&mut grouped, layer, &ids, pin);
                for &e in &ids {
                    let s = map[base + e];
                    if s >= 0 { stamps[s as usize] = pin; }
                }
                for &e in &ids {
                    let k = base + e;
                    if map[k] < 0 {
                        let s = eager.reserve(k, &mut free, &canonical, &mut stamps, pin);
                        assert_eq!(eager.consume(k), s);
                        map[canonical[s] as usize] = -1;
                        map[k] = s as i32;
                        canonical[s] = k as i32;
                    }
                }
                assert_eq!(&*d.owners, canonical);
                assert_eq!(&*d.slots, map);
                assert_eq!(grouped.cursor, eager.cursor);
            }
            assert!(!d.covered(stop % 40, &ids, &live, false));
            if stop == 160 {
                assert!(!d.covered(0, &ids, &live, true));
            }
            let mut removed = 0;
            let info = d.reconcile(&mut live, &mut physical, |_| removed += 1);
            assert_eq!(info, (stop, size - K / 4 + removed));
            assert!(!d.clustered());
            assert_eq!(live.iter().filter(|&&v| v >= 0).count(), K / 4 - removed);
            let mut pins = vec![0u64; size];
            let cursor = grouped.cursor;
            // Force a repair of every hole, in reverse consumption order.
            for layer in 0..40 {
                let pin = (stop + layer + 1) as u64;
                let keys: Vec<_> = (layer * MAX_E..(layer + 1) * MAX_E)
                    .filter(|&k| map[k] >= 0 && live[k] < 0).collect();
                grouped.set_synthetic(false);
                grouped.observe(layer, &[], None, 0);
                d.prepare(&mut grouped, &keys, &mut pins, pin);
                for &k in &keys {
                    let s = d.reserve(&mut grouped, k, &physical, &mut pins, pin);
                    assert_eq!(map[k], s as i32);
                }
                for &k in keys.iter().rev() {
                    let s = grouped.consume(k);
                    physical[s] = k as i32;
                    live[k] = s as i32;
                }
            }
            assert_eq!(d.finished(), Some(info.1));
            assert_eq!(cursor, grouped.cursor);
            assert_eq!(live, map);
            assert_eq!(physical, canonical);
        }
    }


    #[test]
    fn deferral_rejects_other_capacity_empty_hints_and_key_shortfall() {
        for (size, bit, count) in [(10239, 1, 10240), (10240, 0, 10240), (10240, 1, 10239)] {
            let mut keys: Vec<_> = (0..count).collect();
            let mut free: Vec<_> = (0..10240).rev().collect();
            let before = (keys.clone(), free.clone());
            let mask = Some((size, vec![bit; 240].into_boxed_slice()));
            assert!(Deferred::start(&mut keys, &mut free, mask).is_none());
            assert_eq!((keys, free), before);
        }
    }

    #[test]
    fn deferral_matches_eager_even_with_wrong_masks_and_reversed_io() {
        const K: usize = MAX_E * 40;
        for (size, use_scan, bits, warm) in [
            (9984, false, u64::MAX, true), (10240, true, u64::MAX, false),
            (9984, true, 0x8000_0000_0000_0001, true), (10240, true, 0x9999, true),
        ] {
            let hits: Vec<_> = (0..K).map(|k| (k * 79 % 1003) as u32).collect();
            let build = || {
                let mut a = Admission::new(40, MAX_E).with_sweeps(true).spread(size, 0)
                    .with_slack(true).with_scan_history(true).with_scan_cost(true)
                    .with_scan_order(use_scan).with_episodes(true).with_prompt_history(true)
                    .with_retention(Some(vec![63; K].into_boxed_slice()));
                a.seed(&hits);
                a
            };
            let (mut eager, mut lazy) = (build(), build());
            let mut keys: Vec<_> = (0..K).collect();
            eager.order_warm(&mut keys, &hits);
            keys.truncate(size);
            keys.sort_unstable();
            let mut original: Vec<_> = keys.iter().map(|&k| k as i32).collect();
            let mut map = vec![-1; K];
            for (s, &k) in keys.iter().enumerate() {
                map[k] = s as i32;
            }
            let mut free: Vec<_> = (0..size as i32).rev().collect();
            let mut plan = Deferred::start(&mut keys, &mut free,
                Some((size, vec![bits; K / 64].into_boxed_slice()))).unwrap();
            let skipped = size - keys.len();
            assert!(free.is_empty() && skipped > 0);
            let mut phys = vec![-1; size];
            let mut live = vec![-1; K];
            for k in keys {
                let s = plan.slot(k);
                live[k] = s as i32;
                phys[s] = k as i32;
            }
            let mut a = vec![0; size];
            let mut b = a.clone();
            let mut repairs = 0;
            for round in 0..160 {
                let l = round % 40;
                let pin = round as u64 + 1;
                let synth = warm && round < 40;
                let wide = round >= 40 || !warm;
                let ids: Vec<_> = (0..MAX_E).filter(|&k| wide || k % 4 == 1).collect();
                let rows = if wide { 8192 } else { 16 };
                let cnt = [1; MAX_E];
                for p in [&mut eager, &mut lazy] {
                    p.set_synthetic(synth);
                    p.observe(l, &ids, (!wide).then_some(&cnt), rows * 6);
                }
                let mut misses = Vec::new();
                for &e in &ids {
                    let k = MAX_E * l + e;
                    if map[k] >= 0 {
                        a[map[k] as usize] = pin;
                    }
                    if live[k] >= 0 {
                        b[live[k] as usize] = pin;
                    } else {
                        misses.push(k);
                    }
                }
                if misses.iter().any(|&k| map[k] < 0) {
                    eager.prepare_scan(&map, size);
                }
                plan.prepare(&mut lazy, &misses, &mut b, pin);
                assert_eq!(a, b);
                let mut queue = vec![];
                for &k in &misses {
                    let s = plan.reserve(&mut lazy, k, &phys, &mut b, pin);
                    if map[k] < 0 {
                        let slot = eager.reserve(k, &mut free, &original, &mut a, pin);
                        assert_eq!(slot, s);
                        map[original[s] as usize] = -1;
                        original[s] = -1;
                        assert_eq!(eager.consume(k), s);
                        original[s] = k as i32;
                        map[k] = s as i32;
                    } else {
                        repairs += 1;
                        assert_eq!(map[k], s as i32);
                    }
                    if phys[s] >= 0 {
                        live[phys[s] as usize] = -1;
                        phys[s] = -1;
                    }
                    assert!(live[k] < 0);
                    queue.push((k, s));
                }
                for (k, s) in queue.into_iter().rev() {
                    assert_eq!(lazy.consume(k), s);
                    live[k] = s as i32;
                    phys[s] = k as i32;
                }
                assert_eq!(&*plan.slots, map);
                assert_eq!(&*plan.owners, original);
                assert_eq!(eager.cursor, lazy.cursor);
                assert_eq!(plan.remaining, phys.iter().filter(|&&v| v < 0).count());
                for &e in &ids {
                    let k = MAX_E * l + e;
                    assert_eq!(live[k], map[k]);
                    assert_eq!(phys[live[k] as usize], k as i32);
                }
                if plan.finished().is_some() { break; }
            }
            assert!(repairs > 0 && repairs <= skipped);
            assert_eq!(plan.finished(), Some(repairs));
            assert_eq!(original, phys);
            assert_eq!(map, live);
        }
    }


    #[test]
    fn retention_limits_only_real_demand_and_never_changes_a_pin() {
        const N: usize = 127;
        let owners: Vec<_> = (0..N as i32).map(|i| i + MAX_E as i32).collect();
        let mut costs = vec![64; 40 * MAX_E];
        costs[MAX_E + 3] = 32;
        let victim = |active: bool, warm: bool, scan: bool, pin: bool| {
            let mut cfg = Admission::new(40, MAX_E).with_sweeps(true).spread(N, 0)
                .with_episodes(true).with_retention(active.then(|| costs.clone().into_boxed_slice()));
            cfg.seed(&vec![1; 40 * MAX_E]);
            cfg.set_synthetic(warm);
            let mut stamps = [0; N];
            if pin { stamps[3] = 7; }
            let mut cnt = [0; MAX_E];
            cnt[2] = 1;
            cfg.observe(0, &[2], (!scan).then_some(&cnt), if scan { 8192 * 6 } else { 6 });
            let v = cfg.reserve(2, &mut Vec::new(), &owners, &mut stamps, 7);
            assert_eq!(cfg.consume(2), v);
            v
        };
        assert_eq!(victim(true, false, false, false), 3);
        assert_ne!(victim(true, false, false, true), 3);
        assert_ne!(victim(false, false, false, false), 3);
        for (warm, scan) in [(true, false), (false, true), (true, true)] {
            assert_eq!(victim(true, warm, scan, false), victim(false, warm, scan, false));
        }
    }

    #[test]
    fn scan_order_matches_rebuild_across_mixed_turns() {
        scan_rebuild::<9984>();
        scan_rebuild::<10112>();
        scan_rebuild::<10240>();
    }
    fn scan_rebuild<const N: usize>() {
        const K: usize = MAX_E * 40;
        fn make(n: usize, mapped: usize) -> Admission {
            Admission::new(40, MAX_E)
                .with_sweeps(true)
                .spread(n, mapped)
                .with_slack(true)
                .with_scan_history(true)
                .with_scan_cost(true)
                .with_scan_order(true)
        }
        assert!(make(9983, 0).order.is_none());
        assert!(make(9984, 13).order.is_none());
        assert!(make(10241, 0).order.is_none());
        let mut a = make(N, 0);
        let addresses = a.order.as_ref().unwrap().queues.each_ref().map(|v| v.as_ptr());
        let hits = (0..K).map(|i| ((i * 7 + 3) % 57) as u32).collect::<Vec<_>>();
        a.seed(&hits);
        let mut owners = (0..N as i32).collect::<Vec<_>>();
        let mut slots = (0..K)
            .map(|i| if i < N { i as i32 } else { -1 })
            .collect::<Vec<_>>();
        let mut pins = vec![0; N];
        let mut free = vec![];
        let mut pending = vec![];
        let mut moves = 0;
        let mut checked = 0;
        let mut touch = [0u32; MAX_E];
        for turn in 0..20 {
            for l in 0..40 {
                let pin = (turn * 40 + l + 1) as u64;
                let n = if l >= 20 {
                    128
                } else if turn % 4 == 0 {
                    8192
                } else {
                    32768
                };
                let synth = turn == 3;
                let decode = turn == 7 || l == 13 && turn % 3 == 1;
                let want = if decode {
                    6
                } else if l < 20 {
                    370 - (turn % 3) * 67
                } else {
                    145
                };
                let ids = (0..MAX_E)
                    .filter(|e| (e * 53 + turn * 67 + l * 57) % MAX_E < want)
                    .collect::<Vec<_>>();
                touch.fill(0);
                for &e in &ids {
                    touch[e] = 1;
                    let s = slots[l * MAX_E + e];
                    if s >= 0 {
                        pins[s as usize] = pin;
                    }
                }
                a.set_synthetic(synth);
                a.observe(l, &ids, decode.then_some(&touch), if decode { 6 } else { n * 6 });
                if ids.iter().all(|&e| slots[l * MAX_E + e] >= 0) {
                    continue;
                }
                a.prepare_scan(&slots, N);
                if synth || decode {
                    assert!(!a.order.as_ref().unwrap().active);
                }
                if a.order.as_ref().unwrap().active {
                    let mut full = ScanOrder::new();
                    full.last = a.order.as_ref().unwrap().last;
                    full.prepare(&a, &slots);
                    let incremental = a.order.as_ref().unwrap();
                    assert_eq!(full.price, incremental.price);
                    for i in 0..40 {
                        assert_eq!(
                            full.queues[i], incremental.queues[i],
                            "turn {turn} layer {l} victim queue {i}"
                        );
                    }
                    checked += 1;
                }
                for &e in &ids {
                    let key = l * MAX_E + e;
                    if slots[key] >= 0 {
                        continue;
                    }
                    let s = a.reserve(key, &mut free, &owners, &mut pins, pin);
                    let prev = owners[s] as usize;
                    assert_eq!(slots[prev], s as i32);
                    assert!(prev / MAX_E != l || touch[prev % MAX_E] == 0);
                    slots[prev] = -1;
                    owners[s] = -1;
                    pending.push((key, s));
                    moves += 1;
                }
                for (k, s) in pending.drain(..).rev() {
                    assert_eq!(a.consume(k), s);
                    slots[k] = s as i32;
                    owners[s] = k as i32;
                }
                assert!(ids.iter().all(|&e| slots[l * MAX_E + e] >= 0));
            }
            let mut live = [0; 40];
            for (s, &k) in owners.iter().enumerate() {
                assert_eq!(slots[k as usize], s as i32);
                live[k as usize / MAX_E] += 1;
            }
            assert_eq!(live, a.slack.as_ref().unwrap().live);
            assert_eq!(
                addresses,
                a.order.as_ref().unwrap().queues.each_ref().map(|v| v.as_ptr())
            );
        }
        assert!(checked > 150 && moves > 2 * N, "{checked} {moves}");
    }

    #[test]
    fn slack_is_bounded_and_uses_only_past_scans() {
        let mut a = Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true);
        a.set_synthetic(true);
        a.observe(0, &[0], None, 32768 * 6);
        a.observe(20, &[9], None, 128 * 6);
        assert!(!a.slack.as_ref().unwrap().active);
        assert_eq!(a.slack.as_ref().unwrap().hits[9], 0);
        a.set_synthetic(false);
        a.observe(0, &[0], None, 6143 * 6);
        assert!(!a.slack.as_ref().unwrap().active);
        a.observe(0, &[3], None, 6144 * 6);
        let mut q = vec![0; 383];
        for (i, k) in q.iter_mut().enumerate() {
            *k = i
        }
        a.observe(1, &q, None, 6144 * 6);
        assert_eq!(a.slack.as_ref().unwrap().hints[1], 383);
        assert_eq!(a.slack.as_ref().unwrap().hints[2], 0);
        a.observe(20, &[9], None, 128 * 6);
        a.observe(20, &[9], None, 128 * 6);
        let h = a.slack.as_ref().unwrap().hits[9];
        assert_eq!(Slack::recent(h, a.epoch), 128);
        assert_eq!(Slack::recent(h, a.epoch + 8), 0);
        a.observe(0, &[4], None, 32768 * 6);
        a.observe(20, &[9], None, 128 * 6);
        assert_eq!(Slack::recent(a.slack.as_ref().unwrap().hits[9], a.epoch), 192);
        a.observe(0, &[9], None, 63 * 6);
        assert!(!a.slack.as_ref().unwrap().active);
        assert!(Admission::new(40, MAX_E).with_slack(true).slack.is_none());
        assert!(Admission::new(4, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true)
            .slack
            .is_none());
    }
    #[test]
    fn scan_history_is_bounded_and_ignores_narrow_widths() {
        let mut a = Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true)
            .with_scan_history(true);
        let e: Vec<_> = (0..367).collect();
        a.set_synthetic(true);
        a.observe(0, &e, None, 32768 * 6);
        a.set_synthetic(false);
        a.observe(0, &e, None, 512 * 6);
        assert_eq!(a.slack.as_ref().unwrap().long_run, 0);
        for run in 1..=305 {
            a.observe(0, &e, None, 32768 * 6);
            a.observe(1, &e, None, 32768 * 6);
            let m = a.slack.as_ref().unwrap();
            assert_eq!(m.long_run, run.min(3) as u8);
            assert!(!m.narrow);
            assert_eq!(m.hints[1], 367);
        }
        a.observe(0, &e[..329], None, 8192 * 6);
        a.observe(1, &e[..118], None, 8192 * 6);
        let m = a.slack.as_ref().unwrap();
        assert!(m.narrow);
        assert_eq!((m.long_run, m.hints[1]), (3, 367));
        a.observe(0, &e[..330], None, 16384 * 6);
        a.observe(1, &e[..310], None, 16384 * 6);
        let m = a.slack.as_ref().unwrap();
        assert!(!m.narrow);
        assert_eq!((m.long_run, m.hints[1]), (0, 310));
        assert!(Admission::new(40, MAX_E).with_scan_history(true).slack.is_none());
    }

    #[test]
    fn scan_cost_ages_both_halves_and_never_learns_from_warmup() {
        let mut a = Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true)
            .with_scan_history(true)
            .with_scan_cost(true);
        let get = |a: &Admission| {
            let st = a.slack.as_ref().unwrap().cost.as_ref().unwrap();
            (st.bits[MAX_E + 2], st.bits[20 * MAX_E + 9], st.narrow, st.epoch)
        };
        a.set_synthetic(true);
        a.observe(0, &[1], None, 8192 * 6);
        a.observe(1, &[2], None, 8192 * 6);
        a.observe(20, &[9], None, 128 * 6);
        a.set_synthetic(false);
        assert_eq!(get(&a), (0, 0, 0, 0));
        let full = (0..340).collect::<Vec<_>>();
        a.observe(0, &full, None, 8192 * 6);
        a.observe(1, &[2], None, 8192 * 6);
        a.observe(1, &[2], None, 8192 * 6);
        a.observe(20, &[9], None, 128 * 6);
        assert_eq!(get(&a), (128, 128, 0, 1));
        a.observe(0, &[1], None, 8192 * 6);
        a.observe(1, &[2], None, 8192 * 6);
        a.observe(20, &[9], None, 128 * 6);
        assert_eq!(get(&a), (64, 192, 128, 2));
        let m = a.slack.as_ref().unwrap().cost.as_ref().unwrap();
        let key = 20 * MAX_E + 9;
        assert!(m.replay(key, true, false) > m.replay(key, true, true));
        for _ in 0..6 {
            a.observe(0, &[2], None, 128 * 6);
        }
        a.observe(0, &full, None, 6144 * 6);
        assert_eq!(get(&a), (0, 1, 1, 9));
        a.observe(0, &full, None, 6144 * 6);
        assert_eq!(get(&a), (0, 0, 0, 10));
        for jump in [8, 9] {
            a.observe(1, &[2], None, 8192 * 6);
            for _ in 1..jump {
                a.observe(0, &full, None, 6143 * 6);
            }
            a.observe(0, &full, None, 6144 * 6);
            assert_eq!(get(&a).0, 0);
        }
        assert!(Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true)
            .with_scan_cost(true)
            .slack
            .unwrap()
            .cost
            .is_none());
    }

    #[test]
    fn slack_meter_includes_prewarm_and_inflight_on_two_full_turns() {
        for (history, cost) in [(false, false), (true, false), (true, true)] {
            check_slack_meter(history, cost);
        }
    }

    fn check_slack_meter(history: bool, cost: bool) {
        const N: usize = 9984;
        let mut a = Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(N, 0)
            .with_slack(true)
            .with_scan_history(history)
            .with_scan_cost(cost);
        let alloc = a.slack.as_ref().unwrap().cost.as_ref().map(|m| m.bits.as_ptr());
        let mut owner: Vec<i32> = (0..N as i32).collect();
        let mut pos: Vec<_> = (0..40 * MAX_E).map(|k| if k < N { k } else { EMPTY }).collect();
        let mut stamps = vec![0; N];
        let mut free = Vec::new();
        let init = a.slack.as_ref().unwrap().hits.as_ptr();
        let mut max = std::time::Duration::ZERO;
        let mut misses = 0;
        for step in 0..2 * N + 500 {
            let start = std::time::Instant::now();
            let pin = step as u64 + 1;
            let layer = step % 40;
            let mut ids = [(step / 40 * 13 + 1) % MAX_E, (step / 40 * 13 + 2) % MAX_E];
            ids.sort_unstable();
            a.set_synthetic(step < 80);
            a.observe(layer, &ids, None, if layer < 20 { 8192 * 6 } else { 128 * 6 });
            for id in ids {
                let s = pos[layer * MAX_E + id];
                if s != EMPTY {
                    stamps[s] = pin;
                }
            }
            let mut req = [EMPTY; 2];
            for (i, id) in ids.into_iter().enumerate() {
                let k = layer * MAX_E + id;
                if pos[k] != EMPTY {
                    continue;
                }
                let u = a.reserve(k, &mut free, &owner, &mut stamps, pin);
                assert!(owner[u] >= 0 && !ids.iter().any(|&e| layer * MAX_E + e == owner[u] as usize));
                pos[owner[u] as usize] = EMPTY;
                owner[u] = -1;
                req[i] = k;
                misses += 1;
            }
            if a.slack.as_ref().unwrap().seeded {
                assert_eq!(a.slack.as_ref().unwrap().live.iter().sum::<i32>(), N as i32);
            }
            for k in req.into_iter().rev().filter(|&k| k != EMPTY) {
                let s = a.consume(k);
                owner[s] = k as i32;
                pos[k] = s;
            }
            max = max.max(start.elapsed());
            if [N, N + 500, 2 * N, 2 * N + 500].contains(&(step + 1)) {
                let st = a.slack.as_ref().unwrap();
                let mut tally = [0; 40];
                for (j, &k) in owner.iter().enumerate() {
                    tally[k as usize / MAX_E] += 1;
                    assert_eq!(pos[k as usize], j);
                }
                assert_eq!(st.live, tally);
                assert_eq!(init, st.hits.as_ptr());
                assert_eq!(alloc, st.cost.as_ref().map(|m| m.bits.as_ptr()));
                if cost {
                    assert!(st.hits.is_empty());
                    assert_eq!(st.cost.as_ref().unwrap().bits.len(), 40 * MAX_E);
                }
                assert_eq!(a.pending, 0);
                assert!(std::mem::size_of::<Slack>() + st.hits.len() * 8 < 64 * 1024);
            }
        }
        assert!(max < std::time::Duration::from_millis(100));
        assert!(misses > 1000);
    }

    #[test]
    fn full_turn_covers_pinned_and_partitions() {
        for n in [1, 2, 7, 126, 127, 128, 255, 384, 1024, 7801, 9984, 10240, 15000] {
            let h = spread_stride(n);
            let mut s = 0;
            let mut v = vec![false; n];
            for _ in 0..n {
                assert!(!v[s]);
                v[s] = true;
                s = (s + h) % n;
            }
            assert_eq!(s, 0);
        }
        // All but one device slot pinned. A lower-scoring mapped slot is
        // ineligible for this encoder miss. All pins are mandatory.
        let mut a = Admission::new(40, 8).with_sweeps(true).spread(244, 48);
        let keys: Vec<_> = (0..244).collect();
        let mut pins = vec![4; 244];
        pins[195] = 0;
        pins[196..].fill(0);
        assert_eq!(a.reserve(7, &mut Vec::new(), &keys, &mut pins, 4), 195);
        assert_eq!(a.consume(7), 195);
        assert!(a.reserve(260, &mut Vec::new(), &keys, &mut pins, 4) >= 196);
        a.consume(260);
    }

    #[test]
    fn warm_seed_lease_ends_on_row_graphs_after_sweep() {
        let mut a = Admission::new(40, 8)
            .with_sweeps(true)
            .spread(244, 0)
            .with_warm_keep(true);
        let c = [1; MAX_E];
        a.set_synthetic(true);
        a.observe(0, &[0], Some(&c), 6);
        a.observe(0, &[7], None, 384);
        a.observe(1, &[4], Some(&c), 6);
        assert_eq!(a.score(7, false), 1.5);
        assert_eq!(a.score(12, false), 1.0);
        a.observe(0, &[4], None, 32768 * 6);
        a.observe(20, &[7], None, 128 * 6);
        assert_eq!(a.score(7, false), 1.5);
        assert_eq!(a.score(167, false), 0.);
        a.observe(0, &[7], None, 384);
        assert_eq!(a.score(7, false), 1.5);
        a.observe(0, &[0], Some(&c), 6);
        assert_eq!(a.score(7, false), 0.5);
        a.set_synthetic(false);
        assert_eq!(a.score(7, false), 0.25);
        a.observe(0, &[6], Some(&c), 6);
        let real = a.score(6, false);
        a.set_synthetic(true);
        a.observe(0, &[7], None, 384);
        assert_eq!(a.score(6, false), real);
        assert_eq!(a.score(7, false), 0.25);
        assert_eq!((a.now, a.epoch), (1, 0));
    }

    #[test]
    fn warm_and_live_never_share_history() {
        let mut a = Admission::new(40, 8).with_sweeps(true).spread(244, 0);
        let c = [1; MAX_E];
        a.set_synthetic(true);
        a.observe(0, &[7], None, 384);
        a.observe(1, &[4], Some(&c), 6);
        assert_eq!(a.score(7, false), 0.75);
        assert_eq!(a.score(12, false), 1.0);
        a.observe(0, &[4], None, 32768 * 6);
        a.observe(20, &[7], None, 128 * 6);
        assert_eq!(a.score(167, false), 0.);
        a.set_synthetic(false);
        assert_eq!(a.now, 0);
        assert_eq!(a.epoch, 0);
        assert_eq!(a.score(12, false), 0.);
        a.observe(0, &[6], None, 8192 * 6);
        a.observe(17, &[4], Some(&c), 6);
        let before = a.score(140, true);
        let state = (a.epoch, a.scan_layer, a.broad, a.now);
        a.set_synthetic(true);
        a.observe(0, &[0], None, 8192 * 6);
        a.observe(17, &[4], Some(&c), 6);
        a.set_synthetic(false);
        assert_eq!(before, a.score(140, true));
        assert_eq!(state, (a.epoch, a.scan_layer, a.broad, a.now));
        assert!(!a.burst);
    }

    #[test]
    fn sweep_order_and_expiry() {
        let mut a = Admission::new(4, 2).with_sweeps(true);
        let mut ids = [7, 0, 2, 6, 3, 1, 5, 4];
        let hits = [0, 0, 3, u32::MAX, 3, 1, u32::MAX, 0];
        a.order_warm(&mut ids, &hits);
        assert_eq!(ids, [3, 6, 2, 0, 1, 4, 5, 7]);
        a.observe(0, &[0], None, 8192 * 6);
        assert_eq!(a.score(0, true), 0.125 + 0.25);
        assert_eq!(a.score(2, true), 0.5);
        assert_eq!(a.score(5, true), 0.125);
        a.observe(1, &[0], None, 8192 * 6);
        a.observe(2, &[1], None, 128 * 6);
        assert_eq!(a.score(4, true), 0.0);
        assert_eq!(a.score(5, true), 1.5);
        a.observe(0, &[0], None, 8192 * 6);
        assert_eq!(a.score(2, true), 1.5);
        assert_eq!(a.score(5, true), 2.25);
        a.observe(2, &[0], None, 128 * 6);
        assert_eq!(a.score(4, true), 1.5);
        assert_eq!(a.score(5, true), 0.0);
        let b = Admission::new(4, 2);
        b.order_warm(&mut ids, &hits);
        assert_eq!(ids, [3, 6, 2, 4, 5, 0, 1, 7]);
    }

    #[test]
    fn cold_full_rotation_and_reverse_completion() {
        const N: usize = 9984;
        const K: usize = 40 * MAX_E;
        let mut a = Admission::new(40, MAX_E);
        let mut b = Admission::new(40, MAX_E);
        let hot: Vec<_> = (0..K).map(|k| (k % 109) as u32).collect();
        a.seed(&hot);
        b.seed(&hot);
        let mut oa = vec![-1; N];
        let mut ob = oa.clone();
        let mut fa: Vec<i32> = (0..N as i32).rev().collect();
        let mut fb = fa.clone();
        let mut sa = vec![0; N];
        let mut sb = sa.clone();
        let mut pos = vec![EMPTY; K];
        let counts = [1u32; MAX_E];
        let init = (a.keys.as_ptr(), a.decay.as_ptr(), fa.capacity());
        let mut max_step = std::time::Duration::ZERO;
        let mut old = 0;
        let mut npin = 0;
        for step in 0..2 * N + 500 {
            let t = std::time::Instant::now();
            let pin = (step + 1) as u64;
            let key = step % K;
            let layer = key / MAX_E;
            let e = key % MAX_E;
            let other = (e + 1) % MAX_E;
            let hits = if step % 19 == 0 { None } else { Some(&counts) };
            // Start with a pure fill. Then reserve pairs in increasing
            // key order, consuming them in opposite completion orders.
            let mut uniq = [e, other];
            uniq.sort_unstable();
            let list = if step < N || step % 5 != 0 {
                std::slice::from_ref(&e)
            } else {
                &uniq[..]
            };
            a.observe(layer, list, hits, 6);
            b.observe(layer, list, hits, 6);
            for &id in list {
                let k = layer * MAX_E + id;
                if pos[k] != EMPTY {
                    sa[pos[k]] = pin;
                    sb[pos[k]] = pin;
                    npin += 1;
                }
            }
            let mut req = [EMPTY; 2];
            let mut n = 0;
            for &id in list {
                let k = layer * MAX_E + id;
                if pos[k] != EMPTY {
                    continue;
                }
                let u = a.reserve(k, &mut fa, &oa, &mut sa, pin);
                let v = b.reserve(k, &mut fb, &ob, &mut sb, pin);
                assert_eq!(u, v);
                if oa[u] >= 0 {
                    pos[oa[u] as usize] = EMPTY;
                    old += 1;
                }
                oa[u] = -1;
                ob[v] = -1;
                req[n] = k;
                n += 1;
            }
            for &k in &req[..n] {
                let s = a.consume(k);
                oa[s] = k as i32;
                pos[k] = s;
            }
            for &k in req[..n].iter().rev() {
                let s = b.consume(k);
                ob[s] = k as i32;
                assert_eq!(s, pos[k]);
            }
            for &id in list {
                let k = layer * MAX_E + id;
                assert_eq!(oa[pos[k]], k as i32);
            }
            max_step = max_step.max(t.elapsed());
            if [N, N + 500, 2 * N, 2 * N + 500].contains(&(step + 1)) {
                assert_eq!(oa, ob);
                assert_eq!(a.pending, 0);
                assert_eq!(init, (a.keys.as_ptr(), a.decay.as_ptr(), fa.capacity()));
                assert!(fa.is_empty() && fb.is_empty());
                assert_eq!(a.keys.len(), K);
                assert_eq!(a.decay.len(), STEPS);
                for (s, &k) in oa.iter().enumerate() {
                    assert_eq!(pos[k as usize], s);
                }
            }
        }
        assert!(old > 0 && npin > 0);
        assert!(max_step < std::time::Duration::from_millis(100));
        assert!(K * std::mem::size_of::<Heat>() + STEPS * 4 + std::mem::size_of::<Admission>() < 432 * 1024);
    }
    #[test]
    fn no_victim_in_first_window() {
        let mut a = Admission::new(1, MAX_E);
        let mut free = Vec::new();
        let mut pins = vec![1; MAX_E - 1];
        pins[MAX_E - 2] = 0;
        let owners: Vec<_> = (0..MAX_E as i32 - 1).collect();
        assert_eq!(a.reserve(MAX_E - 1, &mut free, &owners, &mut pins, 1), MAX_E - 2);
        assert_eq!(a.consume(MAX_E - 1), MAX_E - 2);
    }

    #[test]
    fn scans_are_not_decode_hits() {
        let mut a = Admission::new(40, MAX_E);
        let c = [1u32; MAX_E];
        let e = 31;
        let late = 20 * MAX_E + e;
        a.observe(0, &[e], None, 8192 * 6);
        a.observe(20, &[e], None, 128 * 6);
        assert!(!a.burst);
        assert_eq!(a.score(late, false), 0.);
        a.observe(0, &[e], None, 32768 * 6);
        assert!(a.burst);
        assert_eq!(a.score(late, true), 1.5);
        assert_eq!(a.recent(late, a.now), 0.);
        a.observe(20, &[e], Some(&c), 6);
        assert_eq!(a.score(late, false), 21.);
        for _ in 0..81 {
            a.observe(1, &[2], Some(&c), 6);
        }
        a.observe(0, &[e], None, 8192 * 6);
        assert!(!a.burst);
        assert_eq!(a.recent(late, 1 << 20), 0.);
        a.observe(0, &[e], None, 64 * 6);
        a.observe(0, &[e], None, 8192 * 6);
        assert!(!a.burst);
    }
}

#[cfg(test)]
mod episode_tests {
    use super::*;
    fn make() -> Admission {
        Admission::new(40, MAX_E)
            .with_sweeps(true)
            .spread(9984, 0)
            .with_slack(true)
            .with_episodes(true)
    }
    #[test]
    fn prompt_history_separates_calls_and_ignores_priming() {
        let mut a = make().with_prompt_history(true);
        let mut cnt = [0; MAX_E];
        cnt[3] = 3;
        a.set_synthetic(true);
        a.observe(0, &[3], Some(&cnt), 96);
        a.set_synthetic(false);
        a.begin_prompt(12, true);
        for l in 0..40 {
            a.observe(l, &[3], Some(&cnt), 72);
        }
        let get = |a: &Admission, k| a.episodes.as_ref().unwrap().prompts.as_ref().unwrap().mass[k];
        assert_eq!(get(&a, 3), [1., 1.]);
        assert_eq!(get(&a, 39 * MAX_E + 3), [1., 1.]);
        // A wide verification batch alone cannot start a new span.
        a.observe(0, &[3], Some(&cnt), 192);
        let w = a.episodes.as_ref().unwrap().decay(40)[0];
        assert_eq!(get(&a, 3), [w, w]);
        a.begin_prompt(9, true);
        a.observe(0, &[3], Some(&cnt), 54);
        assert_eq!(get(&a, 3), [w + 1., w + 1.]);
        a.begin_prompt(33, true);
        a.observe(0, &[3], None, 198);
        a.observe(0, &[3], Some(&cnt), 18);
        assert_eq!(get(&a, 3), [w + 2., w + 1.]);
        assert_eq!(get(&a, 4), [0., 0.]);
        assert_eq!(a.now, 43);
    }
    #[test]
    fn prompt_history_expires_and_has_no_effect_without_a_boundary() {
        let mut a = make().with_prompt_history(true);
        let mut b = make();
        let mut cnt = [0; MAX_E];
        cnt[1] = 2;
        for l in 0..Episodes::START {
            for q in [&mut a, &mut b] {
                q.observe(l as usize % 40, &[1], Some(&cnt), 18);
            }
        }
        let k = 39 * MAX_E + 1;
        assert_eq!(a.score(k, false), b.score(k, false));
        for (n, last) in [(0, true), (8, true), (65, true), (10, false), (32768, false)] {
            a.begin_prompt(9, true);
            assert_ne!(a.score(k, false), b.score(k, false));
            a.begin_prompt(n, last);
            assert_eq!(a.score(k, false), b.score(k, false));
        }
        a.begin_prompt(64, true);
        a.now += PromptHistory::HORIZON;
        b.now = a.now;
        assert_ne!(a.score(k, false), b.score(k, false));
        a.now += 1;
        b.now = a.now;
        assert_eq!(a.score(k, false), b.score(k, false));
        a.now += 1 << 34;
        b.now = a.now;
        assert_eq!(a.score(k, false), b.score(k, false));
        assert!(a.score(k, false).is_finite());
    }
    #[test]
    fn episodes_never_count_warmup_scans_or_io() {
        let mut a = make();
        let mut cnt = [0; MAX_E];
        cnt[7] = 4;
        a.set_synthetic(true);
        for _ in 0..400 {
            a.observe(0, &[7], Some(&cnt), 24);
        }
        a.set_synthetic(false);
        for _ in 0..5 {
            a.observe(0, &[7], None, 32768 * 6);
        }
        let e = a.episodes.as_ref().unwrap();
        assert_eq!(e.calls, 0);
        assert_eq!(e.votes[7], 0.);
        a.observe(0, &[7], Some(&cnt), 24);
        a.observe(0, &[7], Some(&cnt), 24);
        let e = a.episodes.as_ref().unwrap();
        assert_eq!(e.calls, 2);
        assert_eq!(e.votes[7], 1.);

        assert!(Admission::new(4, MAX_E).with_episodes(true).episodes.is_none());
    }
    #[test]
    fn episodes_gap_and_long_idle() {
        let mut e = Episodes::new(1);
        e.observe(0, 1, 0);
        e.observe(0, 960, 1);
        assert!(e.votes[0] <= 1.);
        e.observe(0, 1920, 960);
        assert!(e.votes[0] > 1.9);
        let mut prev = 1.;
        for t in (0..STEPS * 9).map(|t| 8 * t as u64).chain([u64::MAX]) {
            let w = e.decay(t);
            assert!(w[0] <= prev && w.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
            prev = w[0];
        }
        assert_eq!(prev, 0.);
    }
    #[test]
    fn episodes_only_activate_after_enough_real_calls() {
        let mut a = make();
        let mut b = make().with_episodes(false);
        let mut cnt = [0; MAX_E];
        cnt[0] = 1;
        for j in 0..Episodes::START {
            for q in [&mut a, &mut b] {
                q.observe((j % 40) as usize, &[0], Some(&cnt), 6);
            }
            if j + 1 < Episodes::START {
                assert_eq!(a.score(0, false), b.score(0, false));
            }
        }
        assert_ne!(a.score(0, false), b.score(0, false));
        for j in [0, MAX_E, 20 * MAX_E] {
            assert_eq!(a.score(j, true), b.score(j, true));
        }
        a.set_synthetic(true);
        b.set_synthetic(true);
        assert_eq!(a.score(0, false), b.score(0, false));
    }
}

#[cfg(test)]
mod initial_set_tests {
    use super::*;

    #[test]
    fn priming_changes_order_only_before_real_use() {
        let size = 40 * 384;
        let policy = |bits| {
            Admission::new(40, 384).with_sweeps(true).spread(10240, 0)
                .with_slack(true).with_scan_history(true).with_scan_cost(true)
                .with_scan_order(true).with_episodes(true)
                .with_prompt_history(true).with_retention(Some(vec![64; size].into_boxed_slice()))
                .with_priming(bits)
        };
        let mut unmarked = policy(None);
        let mut bits = vec![0; size / 64];
        bits[size / 64 - 1] = 1u64 << 63;
        let mut marked = policy(Some(bits.into_boxed_slice()));
        let hits = vec![100u32; size];
        let mut x: Vec<_> = (0..size).collect();
        let mut y = x.clone();
        unmarked.order_warm(&mut x, &hits);
        marked.order_warm(&mut y, &hits);
        assert_ne!(x, y);
        assert_eq!(x.last(), Some(&(size - 1)));
        assert!(y.iter().position(|&k| k == size - 1).unwrap() < 10240);
        y.sort_unstable();
        assert_eq!(y, (0..size).collect::<Vec<_>>());
        for p in [&mut unmarked, &mut marked] {
            p.seed(&hits);
            p.set_synthetic(false);
            let mut counts = [0; MAX_E];
            counts[0] = 1;
            p.observe(0, &[0], Some(&counts), 1);
        }
        for synthetic in [false, true] {
            unmarked.set_synthetic(synthetic);
            marked.set_synthetic(synthetic);
            for k in 0..size {
                assert_eq!(unmarked.score(k, false).to_bits(), marked.score(k, false).to_bits());
            }
        }
    }
}
