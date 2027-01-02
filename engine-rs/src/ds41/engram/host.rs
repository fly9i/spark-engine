//! Host owners for Engram prefill. Packed replies stay in peer order until the
//! final quantization kernel on hardware-coherent devices. No pointers here are
//! captured by graphs. CPU expansion is the fallback and the test oracle.
use super::super::kern;
use crate::rtorch::{Device, Kind, Tensor};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    mem::ManuallyDrop,
    sync::{Mutex, OnceLock},
};
pub type Pair = (Vec<u8>, Vec<u8>);
pub enum Rows {
    Flat(Pair),
    Shards(Vec<Pair>, Vec<u32>),
}
const WB: usize = 256;
const SB: usize = 8;
pub fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_ENGRAM_HOST_Q").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}
pub fn reuse() -> bool {
    static R: OnceLock<bool> = OnceLock::new();
    *R.get_or_init(|| std::env::var("DS41_ENGRAM_REUSE").as_deref() == Ok("1"))
}
// Only fully overwritten replies can use this pool. Never expose an old row
// on an error, even on partial RPC reads. This is separate from zeroed IO buffers.
const MIN: usize = 96 << 10;
const MAX: usize = 48 << 20;
const LIMIT: usize = 112 << 20;
const SLOTS: usize = 32;
#[derive(Default)]
struct Pool {
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}
impl Pool {
    fn take(&mut self, n: usize) -> Vec<u8> {
        let idx = self
            .bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() <= n * 2 && b.capacity() >= n / 2)
            .min_by_key(|(_, b)| (b.capacity() < n, b.capacity().abs_diff(n)))
            .map(|(i, _)| i);
        match idx {
            Some(i) => {
                let v = self.bufs.swap_remove(i);
                self.bytes -= v.capacity();
                v
            }
            None => Vec::new(),
        }
    }
    fn put(&mut self, v: Vec<u8>) -> Option<Vec<u8>> {
        let n = v.capacity();
        if !(MIN..=MAX).contains(&n) || self.bufs.len() >= SLOTS || self.bytes + n > LIMIT {
            return Some(v);
        }
        self.bytes += n;
        self.bufs.push(v);
        None
    }
}
static POOL: Mutex<Pool> = Mutex::new(Pool {
    bufs: Vec::new(),
    bytes: 0,
});
fn resize(mut b: Vec<u8>, n: usize) -> Vec<u8> {
    if b.capacity() < n {
        b.reserve_exact(n - b.len());
    }
    b.resize(n, 0);
    b
}
pub fn scratch(n: usize) -> Vec<u8> {
    if !(MIN..=MAX).contains(&n) || !reuse() {
        return vec![0; n];
    }
    let b = POOL.lock().unwrap().take(n);
    resize(b, n)
}
fn give(v: Vec<u8>) {
    if (MIN..=MAX).contains(&v.capacity()) && reuse() {
        let extra = POOL.lock().unwrap().put(v);
        drop(extra);
    }
}
pub fn recycle((w, s): Pair) {
    give(w);
    give(s)
}
impl Rows {
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Flat((w, _)) => w.len(),
            Self::Shards(_, m) => m.len() * WB,
        }
    }
    pub fn expand(self) -> Pair {
        let (shards, m) = match self {
            Self::Flat(p) => return p,
            Self::Shards(shards, m) => (shards, m),
        };
        let n = m.len();
        let mut w = super::buf(n * WB);
        let mut s = super::buf(n * SB);
        let per = n.div_ceil(16).max(512);
        m.par_chunks(per)
            .zip(w.par_chunks_mut(per * WB))
            .zip(s.par_chunks_mut(per * SB))
            .for_each(|((rm, wc), sc)| {
                for (i, &packed) in rm.iter().enumerate() {
                    let u = (packed & 0x0fff_ffff) as usize;
                    let (sw, ss) = &shards[(packed >> 28) as usize];
                    wc[i * WB..(i + 1) * WB].copy_from_slice(&sw[u * WB..(u + 1) * WB]);
                    sc[i * SB..(i + 1) * SB].copy_from_slice(&ss[u * SB..(u + 1) * SB]);
                }
            });
        for pair in shards {
            recycle(pair)
        }
        (w, s)
    }
    fn release(self) {
        match self {
            Self::Flat((w, s)) => {
                super::give(w);
                super::give(s)
            }
            Self::Shards(shards, _) => {
                for p in shards {
                    recycle(p)
                }
            }
        }
    }
    pub fn upload(self, dev: Device) -> (Tensor, Tensor) {
        if mode() != 0
            && (1 << 20..=128 << 20).contains(&self.nbytes())
            && dev == Device::Cuda(0)
            && !crate::tp::graph::capturing()
            && supported()
        {
            return self.direct(dev);
        }
        let (w, s) = self.expand();
        let wd = kern::staged_upload_big(&w, dev);
        let sd = kern::staged_upload_big(&s, dev);
        super::give(w);
        super::give(s);
        kern::requant_fp8(&wd, &sd)
    }
    fn direct(self, dev: Device) -> (Tensor, Tensor) {
        let n = self.nbytes();
        static LOG: OnceLock<bool> = OnceLock::new();
        if *LOG.get_or_init(|| std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1")) {
            let shards = match &self { Self::Flat(_) => 0, Self::Shards(p, _) => p.len() };
            eprintln!("[ds41-engram] coherent requant {n} bytes, {shards} shards");
        }
        assert_eq!(n % 32, 0);
        let q = Tensor::empty([n as i64], (Kind::Uint8, dev));
        let s = Tensor::empty([(n / 32) as i64], (Kind::Uint8, dev));
        let event = kern::Event::new();
        let desc = match &self {
            Self::Flat((w, sc)) => {
                assert_eq!(w.len(), sc.len() * 32);
                None
            }
            Self::Shards(shards, m) => Some(Descriptor::new(shards, m)),
        };
        // From here until the event has completed, even an unwinding error
        // (launch or record) must never free/reuse memory visible to the stream.
        let owned = ManuallyDrop::new(self);
        let status = unsafe {
            let stream = kern::rs_current_stream();
            match &*owned {
                Self::Flat((w, sc)) => kern::ds41_requant_fp8(
                    w.as_ptr().cast(),
                    sc.as_ptr().cast(),
                    q.data_ptr(),
                    s.data_ptr(),
                    n as i64,
                    stream,
                ),
                Self::Shards(_, m) => ds41_requant_shards(
                    desc.unwrap(),
                    m.as_ptr(),
                    q.data_ptr(),
                    s.data_ptr(),
                    m.len() as i64,
                    stream,
                ),
            }
        };
        assert_eq!(status, 0, "engram coherent host requantization");
        event.record();
        let old = LAST.with(|slot| slot.replace(Some(Flight { owned, event })));
        drop(old);
        (q, s)
    }
}
type Ptr = *mut std::ffi::c_void;
#[repr(C)]
struct Descriptor {
    w: [*const u8; 3],
    s: [*const u8; 3],
}
impl Descriptor {
    fn new(shards: &[Pair], m: &[u32]) -> Self {
        assert!((1..=3).contains(&shards.len()));
        let mut desc = Self {
            w: [std::ptr::null(); 3],
            s: [std::ptr::null(); 3],
        };
        let mut counts = [0usize; 16];
        for (i, (w, s)) in shards.iter().enumerate() {
            assert_eq!(w.len() % WB, 0);
            counts[i] = w.len() / WB;
            assert_eq!(s.len(), counts[i] * SB);
            desc.w[i] = w.as_ptr();
            desc.s[i] = s.as_ptr();
        }
        assert!(
            m.iter()
                .all(|&r| ((r & 0x0fff_ffff) as usize) < counts[(r >> 28) as usize]),
            "invalid shard or row"
        );
        desc
    }
}
extern "C" {
    fn ds41_coherent_host_zero() -> i32;
    fn ds41_requant_shards(d: Descriptor, rows: *const u32, q: Ptr, s: Ptr, n: i64, stream: Ptr) -> i32;
}
fn supported() -> bool {
    unsafe { ds41_coherent_host_zero() == 1 }
}
struct Flight {
    owned: ManuallyDrop<Rows>,
    event: kern::Event,
}
impl Drop for Flight {
    fn drop(&mut self) {
        if self.event.try_sync() {
            // SAFETY: the only reference retained by the stream ended at this event.
            unsafe { ManuallyDrop::take(&mut self.owned) }.release();
        } else if !std::thread::panicking() {
            // Explicitly leak owners when synchronization fails.
            eprintln!("[ds41-engram] host DMA completion failed; keeping referenced memory allocated");
        }
    }
}
thread_local! {static LAST:RefCell<Option<Flight>>=const{RefCell::new(None)};}
pub fn test() {
    let tp = crate::tp::init_from_env();
    let _guard = crate::rtorch::no_grad_guard();
    let dev = Device::Cuda(0);
    assert!(supported());
    let host = |t: Tensor| Vec::<u8>::try_from(t.view([-1]).to_device(Device::Cpu)).unwrap();
    let mut pending = Vec::new();
    for (case, (world, n)) in [
        (1, 4096usize),
        (2, 4097),
        (3, 65536),
        (3, 1089),
        (2, 8191),
        (1, 17),
        (3, 65539),
        (3, 4111),
    ]
    .into_iter()
    .enumerate()
    {
        let mut shards = Vec::new();
        let mut map = Vec::with_capacity(n);
        for i in 0..world {
            let k = if i == 2 && case == 2 {
                0
            } else {
                (n + 7 + 13 * i) / (world + 1)
            };
            let mut w = scratch(k * WB);
            let mut s = scratch(k * SB);
            for (j, x) in w.iter_mut().enumerate() {
                *x = ((j * 73 + case * 5 + 17 * i + j / 43) % 255) as u8;
                if *x == 127 {
                    *x = 0
                }
            }
            for (j, x) in s.iter_mut().enumerate() {
                *x = if j % 227 == 0 {
                    0
                } else {
                    (j * 17 % 81 + 84 + i) as u8
                }
            }
            shards.push((w, s));
        }
        for j in 0..n {
            let i = (j * 7 + case) % (if case == 2 { 2 } else { world });
            let u = (j * 197 + case * 259) % (shards[i].0.len() / WB);
            map.push((i as u32) << 28 | u as u32);
        }
        let (w, s) = Rows::Shards(shards.clone(), map.clone()).expand();
        let standard = kern::requant_fp8(
            &Tensor::from_slice(&w).to_device(dev),
            &Tensor::from_slice(&s).to_device(dev),
        );
        let flat = Rows::Flat((w, s)).direct(dev);
        let packed = Rows::Shards(shards, map).direct(dev);
        pending.push((case, n, standard, flat, packed));
    }
    LAST.with(|slot| drop(slot.take()));
    for (case, n, (q, s), flat, packed) in pending {
        let (w, sc) = (host(q), host(s));
        for (a, b) in [flat, packed] {
            assert!(w == host(a));
            assert!(sc == host(b));
        }
        eprintln!("[engram-host] rank{} case={case} n={n} bytes OK", tp.rank);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_pool_reuses_storage_without_overflow() {
        use std::time::{Duration, Instant};
        let mut pool = Pool::default();
        let mut slow = Duration::ZERO;
        let mut rejected = Vec::with_capacity(MIN);
        for step in 0..2 * SLOTS + 500 {
            if step < SLOTS {
                assert!(pool.put(Vec::with_capacity(MIN)).is_none());
            }
            let start = Instant::now();
            if step + 1 >= SLOTS {
                rejected = pool.put(rejected).unwrap();
                let v = pool.take(MIN);
                assert_eq!(v.capacity(), MIN);
                assert!(pool.put(v).is_none());
                assert_eq!(pool.bufs.len(), SLOTS);
            }
            slow = slow.max(start.elapsed());
            assert_eq!(pool.bufs.iter().map(|v| v.capacity()).sum::<usize>(), pool.bytes);
            assert!(pool.bytes <= LIMIT);
        }
        assert!(slow < Duration::from_millis(25), "{slow:?}");
        let mut pool = Pool::default();
        for n in [MAX, MAX, LIMIT - 2 * MAX] {
            assert!(pool.put(Vec::with_capacity(n)).is_none());
        }
        assert_eq!(pool.bytes, LIMIT);
        assert!(pool.put(rejected).is_some());
        assert_eq!(pool.bytes, LIMIT);
    }

    #[test]
    fn bounded_initialized_reply_buffers() {
        let mut p = Pool::default();
        for _ in 0..SLOTS + 500 {
            let _ = p.put(vec![39; MIN]);
        }
        assert_eq!(p.bufs.len(), SLOTS);
        assert_eq!(p.bytes, MIN * SLOTS);
        let v = resize(p.take(MIN + 3), MIN + 3);
        assert_eq!(&v[MIN - 1..], &[39, 0, 0, 0]);
        assert_eq!(p.bytes, MIN * (SLOTS - 1));
        assert_eq!(p.take(MAX).capacity(), 0);
        let mut p = Pool::default();
        for _ in 0..6 {
            let _ = p.put(Vec::with_capacity(MAX));
        }
        assert!(p.bytes <= LIMIT);
        assert_eq!(p.bytes, MAX * 2);
        let v = p.take(MAX);
        assert_eq!(v.capacity(), MAX);
        assert_eq!(p.bytes, MAX);
    }
    #[test]
    #[should_panic(expected = "invalid shard or row")]
    fn reject_bad_remap() {
        Descriptor::new(&[(vec![0; 256], vec![0; 8])], &[0, 1]);
    }
    #[test]
    #[should_panic(expected = "invalid shard or row")]
    fn reject_bad_owner() {
        Descriptor::new(&[(vec![0; 256], vec![0; 8])], &[0xf0000000]);
    }
    #[test]
    fn empty_shard_duplicate_and_tail() {
        let (w, s) = Rows::Shards(
            vec![
                (vec![], vec![]),
                (vec![7; WB], vec![55; SB]),
                (vec![9; WB], vec![99; SB]),
            ],
            vec![1 << 28, 2 << 28, 1 << 28],
        )
        .expand();
        assert_eq!(w, [vec![7; WB], vec![9; WB], vec![7; WB]].concat());
        assert_eq!(s, [vec![55; SB], vec![99; SB], vec![55; SB]].concat());
    }
}
