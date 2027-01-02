//! A bounded first-layer replica for local, indexed O_DIRECT gathers.
//! The layer-14 worker has much more encoder work to hide its reads.
//! Indices have checkpoint lifetime, so keys are exact row numbers.
//! Slots hold only the 256-byte weights. Scales still use the index.
use super::W;
const WAYS: usize = 8;
#[derive(Clone, Copy)]
struct Tag {
    id: u32,
    price: u32,
}
const EMPTY: Tag = Tag {
    id: u32::MAX,
    price: 0,
};
#[derive(Clone)]
#[repr(align(64))]
struct Set([Tag; WAYS]);

pub(super) struct Hot {
    tags: Vec<Set>,
    data: Vec<[u8; W]>,
    epoch: u32,
}
pub(super) struct Misses {
    pub tags: Vec<u64>,
    pub unique: usize,
    pub cold: usize,
}

fn groups(sorted: &[u64]) -> impl Iterator<Item = &[u64]> {
    sorted.chunk_by(|x, y| x >> 32 == y >> 32)
}

impl Hot {
    fn allocate(bytes: usize) -> Option<Self> {
        let count = bytes / (std::mem::size_of::<Set>() + WAYS * W);
        if count == 0 || count > u32::MAX as usize {
            return None;
        }
        let mut tags = Vec::new();
        let mut data = Vec::new();
        tags.try_reserve_exact(count).ok()?;
        data.try_reserve_exact(count * WAYS).ok()?;
        tags.resize(count, Set([EMPTY; WAYS]));
        data.resize(count * WAYS, [0; W]);
        Some(Self { tags, data, epoch: 0 })
    }
    pub(super) fn new(mib: usize) -> Option<Self> {
        if !(1..=512).contains(&mib) {
            return None;
        }
        Self::allocate(mib << 20)
    }
    pub(super) fn bytes(&self) -> usize {
        self.tags.capacity() * std::mem::size_of::<Set>() + self.data.capacity() * W
    }
    #[inline]
    fn set(&self, id: u32) -> usize {
        ((id.wrapping_mul(0x9e37_79b1) as u64 * self.tags.len() as u64) >> 32) as usize
    }
    // Repeated keys in this request get two extra sweeps per doubling.
    // A real cross-request hit gets a lease against one-off scans.
    fn price(&self, n: usize, hit: bool) -> u32 {
        self.epoch.saturating_add(n.ilog2() * 2 + if hit { 8 } else { 0 })
    }
    pub(super) fn probe(&mut self, sorted: &[u64], dst: &mut [u8]) -> Misses {
        self.epoch = self.epoch.saturating_add(1);
        let mut m = Misses {
            tags: Vec::with_capacity(sorted.len()),
            unique: 0,
            cold: 0,
        };
        for g in groups(sorted) {
            let id = (g[0] >> 32) as u32;
            let base = self.set(id);
            m.unique += 1;
            let stamp = self.price(g.len(), true);
            let set = &mut self.tags[base].0;
            if let Some(j) = set.iter().position(|t| t.id == id) {
                set[j].price = stamp;
                let w = &self.data[base * WAYS + j];
                for &z in g {
                    let p = z as u32 as usize * W;
                    dst[p..p + W].copy_from_slice(w);
                }
            } else {
                m.cold += 1;
                m.tags.extend_from_slice(g);
            }
        }
        m
    }
    // Called only after the matching weight reads have finished successfully.
    // A row enters the cache at most once per batch, even on duplicate input.
    pub(super) fn insert(&mut self, m: &Misses, src: &[u8]) {
        let scan = m.unique * 100 > 77 * (src.len() / W);
        for g in groups(&m.tags) {
            if scan && g.len() == 1 {
                continue;
            }
            let id = (g[0] >> 32) as u32;
            let base = self.set(id);
            let price = self.price(g.len(), false);
            let set = &mut self.tags[base].0;
            let mut j = 0;
            for i in 1..WAYS {
                if set[i].price < set[j].price {
                    j = i;
                }
            }
            if set[j].price > price {
                continue;
            }
            let p = g[0] as u32 as usize * W;
            self.data[base * WAYS + j].copy_from_slice(&src[p..p + W]);
            set[j] = Tag { id, price };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fill(id: u32) -> [u8; W] {
        std::array::from_fn(|i| id.to_le_bytes()[i % 4].wrapping_add(i as u8))
    }
    fn round(h: &mut Hot, ids: &[u32]) -> usize {
        let mut sorted: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| ((id as u64) << 32) | i as u64)
            .collect();
        sorted.sort_unstable();
        let mut dst = vec![0; ids.len() * W];
        let m = h.probe(&sorted, &mut dst);
        for &z in &m.tags {
            let p = z as u32 as usize * W;
            dst[p..p + W].copy_from_slice(&fill((z >> 32) as u32));
        }
        let n = m.cold;
        h.insert(&m, &dst);
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(dst[i * W..i * W + W], fill(id));
        }
        n
    }
    #[test]
    fn repeated_unordered_scan_and_collisions() {
        assert!(Hot::new(0).is_none() && Hot::new(513).is_none());
        let mut h = Hot::allocate(WAYS * (W + 8)).unwrap();
        let rows = [u32::MAX - 1, 0, 4, 2, 7, 0, 7, 0];
        assert_eq!(round(&mut h, &rows), 5);
        assert_eq!(round(&mut h, &rows), 0);
        assert_eq!(round(&mut h, &[33, 34, 35]), 3);
        assert_eq!(round(&mut h, &[33, 34, 35]), 3);
        for i in 0..50 {
            round(&mut h, &[111 + i, 0, 111 + i, 111 + i, 7, 0]);
        }
        assert_eq!(round(&mut h, &[0, 7]), 0);
        h.epoch = u32::MAX - 1;
        round(&mut h, &[1, 1, 2, 2, 7, 7]);
        assert_eq!(round(&mut h, &[1, 2, 7]), 0);
    }
    #[test]
    fn rolling_cold_to_capacity_and_two_turns() {
        const CAP: usize = 1024;
        let mut h = Hot::allocate(CAP * (W + 8)).unwrap();
        let tags = h.tags.as_ptr();
        let data = h.data.as_ptr();
        let mut next = vec![0usize; h.tags.len()];
        let mut v = vec![Vec::new(); h.tags.len()];
        for id in 0..20000 {
            let b = h.set(id);
            v[b].push(id);
        }
        let mut high = std::time::Duration::ZERO;
        for i in 0..2 * CAP + 500 {
            let b = i % h.tags.len();
            let r = v[b][next[b]];
            next[b] += 1;
            let t = std::time::Instant::now();
            assert_eq!(round(&mut h, &[r, r]), 1);
            assert_eq!(round(&mut h, &[r]), 0);
            high = high.max(t.elapsed());
            if [CAP, CAP + 500, 2 * CAP, 2 * CAP + 500].contains(&(i + 1)) {
                assert_eq!(h.tags.as_ptr(), tags);
                assert_eq!(h.data.as_ptr(), data);
                assert!(h.bytes() <= CAP * (W + 8));
                assert!(h.tags.iter().flat_map(|s| s.0.iter()).all(|t| t.id != EMPTY.id));
            }
        }
        assert!(high < std::time::Duration::from_millis(25), "{high:?}");
    }
}