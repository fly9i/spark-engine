//! Engram n-gram memory of DeepSeek-V4.1-Flash: the hash ids of every position (official `engram.py`
//! NgramHashState, constants exported by reference/ds41/export_engram.py) and the table rows, read from the
//! checkpoint (the 2 x 98 GB tables never enter GPU memory): prefill-sized gathers by explicit page reads (`io`),
//! decode's few rows through the mmap (MADV_RANDOM).
use super::load::Checkpoint;
use serde_json::Value;
use std::path::Path;
use crate::rtorch::{Kind, Tensor};

pub(super) mod host;
mod pages;
mod scales;
mod fixed;
pub(super) mod spans;

// ES09 commits to the local checkpoint inode and timestamps in the
// header, and to the header in each page CRC. Verify those fields here
// before comparing the common content digest with other ranks.
pub(super) fn stage_index(
    path: &Path, source: &Path, map: &Value,
) -> std::io::Result<sha2::digest::Output<sha2::Sha256>> {
    use pages::{Check, Source, PAGE};
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::{BufReader, Error, ErrorKind, Read};

    let invalid = || Error::new(ErrorKind::InvalidData, "invalid 1214 Engram index");
    let mut reader = BufReader::with_capacity(256 * 1024, File::open(path)?);
    let mut buf = [0u8; PAGE];
    reader.read_exact(&mut buf)?;
    let word = |offset| u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap()) as usize;
    let src = Source { layer: word(8), n: word(16), w0: word(24), s0: word(32) };
    let layer = src.layer;
    let name = |suffix: &str| map["weight_map"][format!("layers.{layer}.engram.embed.{suffix}")].as_str();
    let file = name("scale").ok_or_else(invalid)?;
    if name("weight") != Some(file) || path.file_name() != Some(scales::name(layer).as_ref()) {
        return Err(invalid());
    }
    let original = File::open(source.join(file))?;
    if scales::mapped_header(src, &original, true)? != buf
        || reader.get_ref().metadata()?.len() != scales::bytes(src.n)
    {
        return Err(invalid());
    }
    let check = Check::new(&buf);
    let mut digest = Sha256::new();
    digest.update(&buf[..40]);
    for page in 0..src.n.div_ceil(scales::COUNT) {
        reader.read_exact(&mut buf)?;
        if !scales::valid(check, page as u32, &buf) { return Err(invalid()); }
        digest.update(&buf[..PAGE - 4]);
    }
    Ok(digest.finalize())
}

#[test]
fn stage_index_preserves_content_across_local_generations() {
    use pages::{Check, Source, PAGE};
    use std::fs::{self, File};
    let root = std::env::temp_dir().join(format!("ds41-stage-scale-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let slot = root.join(scales::name(1));
    let info = serde_json::json!({"weight_map": {
        "layers.1.engram.embed.weight": "table", "layers.1.engram.embed.scale": "table"
    }});
    let make = |name: &str| {
        let dir = root.join(name);
        fs::create_dir(&dir).unwrap();
        let file = dir.join("table");
        fs::write(&file, [120; 264]).unwrap();
        let source = Source { layer: 1, n: 1, w0: 0, s0: 256 };
        let header = scales::mapped_header(source, &File::open(file).unwrap(), true).unwrap();
        let mut page = [0; PAGE];
        assert_eq!(scales::encode(Check::new(&header), 0, &[120; 8], &mut page), 0);
        (dir, [header, page].concat())
    };
    let (a, raw) = make("a");
    let (b, mut other) = make("b");
    assert_ne!(raw, other);
    fs::write(&slot, &raw).unwrap();
    let expected = stage_index(&slot, &a, &info).unwrap();
    assert!(stage_index(&slot, &b, &info).is_err());
    for pos in [0, 8, 16, 40, PAGE, PAGE * 2 - 8, PAGE * 2 - 1] {
        let mut bad = raw.clone();
        bad[pos] ^= 1;
        fs::write(&slot, bad).unwrap();
        assert!(stage_index(&slot, &a, &info).is_err());
    }
    fs::write(&slot, &other).unwrap();
    assert_eq!(stage_index(&slot, &b, &info).unwrap(), expected);
    let (header, page) = other.split_at_mut(PAGE);
    scales::encode(Check::new((&*header).try_into().unwrap()), 0, &[119; 8], page);
    fs::write(&slot, &other).unwrap();
    assert_ne!(stage_index(&slot, &b, &info).unwrap(), expected);
    fs::remove_dir_all(root).unwrap();
}

pub struct Hash {
    pub layer_ids: Vec<usize>,
    max_ngram: usize,
    n_heads: usize,
    pad: i64,
    primes: Vec<Vec<Vec<i64>>>,     // [layer][ngram-1][head]
    offsets: Vec<Vec<i64>>,         // [layer][col]
    multipliers: Vec<Vec<i64>>,     // [layer][shift]
    token_map: Vec<i64>,
    fixed: Option<fixed::Fixed>,
    pub head_dim: i64,
}

/// A token that takes no part in an n-gram (image spans).
pub const DEAD: i64 = -1;

impl Hash {
    pub fn load(path: &Path) -> Hash {
        let v: Value = serde_json::from_reader(std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap();
        let ints = |x: &Value| x.as_array().unwrap().iter().map(|y| y.as_i64().unwrap()).collect::<Vec<_>>();
        let mut h = Hash {
            fixed: None,
            layer_ids: ints(&v["layer_ids"]).into_iter().map(|x| x as usize).collect(),
            max_ngram: v["max_ngram_size"].as_u64().unwrap() as usize,
            n_heads: v["n_heads"].as_u64().unwrap() as usize,
            pad: v["pad_id"].as_i64().unwrap(),
            primes: v["primes"].as_array().unwrap().iter().map(|l| l.as_array().unwrap().iter().map(ints).collect()).collect(),
            offsets: v["offsets"].as_array().unwrap().iter().map(ints).collect(),
            multipliers: v["multipliers"].as_array().unwrap().iter().map(ints).collect(),
            token_map: ints(&v["token_map"]),
            head_dim: v["head_dim"].as_i64().unwrap(),
        };
        if let Ok(mode) = std::env::var("DS41_ENGRAM_FIXED") {
            if matches!(mode.as_str(), "1" | "check") {
                h.fixed = fixed::Fixed::new(&h, mode == "check");
                eprintln!("[ds41-engram] fixed index mode={mode} active={}", h.fixed.is_some());
            }
        }
        h
    }
    pub fn cols(&self) -> usize { (self.max_ngram - 1) * self.n_heads }
    pub fn max_ngram(&self) -> usize { self.max_ngram }
    /// Compressed id of a token; DEAD for DEAD and for ids outside the vocabulary (salted image placeholders,
    /// crate::mm_canvas: image positions take no part in an n-gram).
    pub fn compress(&self, id: i64) -> i64 { if id < 0 || id as usize >= self.token_map.len() { DEAD } else { self.token_map[id as usize] } }
    /// Hash ids [n_layers][cols] of the position whose compressed history ends with `hist` (oldest first, the
    /// position's own token last; fewer than max_ngram entries at the start of the sequence).
    pub fn at(&self, hist: &[i64]) -> Vec<Vec<i64>> {
        let mut out = vec![Vec::with_capacity(self.cols()); self.layer_ids.len()];
        self.at_into(hist, &mut out);
        out
    }
    /// `at`, appended to `out[layer]` (prefill: a chunk's hash ids without allocations per position).
    pub fn at_into(&self, hist: &[i64], out: &mut [Vec<i64>]) {
        let n = self.max_ngram;
        let mut buf = [self.pad; 4];
        let mut heap;
        let toks = if n <= buf.len() { &mut buf[..n] } else { heap = vec![self.pad; n]; &mut heap[..] };
        let mut blocked = false;
        for (shift, t) in toks.iter_mut().enumerate() {
            let src = if shift < hist.len() { hist[hist.len() - 1 - shift] } else { DEAD };
            blocked = blocked || shift >= hist.len() || src == DEAD;
            *t = if blocked { self.pad } else { src };
        }
        if let Some(f) = &self.fixed {
            f.append(toks.try_into().expect("four-token index"), out);
            if !f.check { return; }
        }
        for (li, out) in out.iter_mut().enumerate().take(self.layer_ids.len()) {
            let m = &self.multipliers[li];
            let mut rolling = toks[0].wrapping_mul(m[0]);
            let mut c = 0;
            for i in 1..n {
                rolling ^= toks[i].wrapping_mul(m[i]);
                for h in 0..self.n_heads { out.push(rolling.rem_euclid(self.primes[li][i - 1][h]) + self.offsets[li][c]); c += 1; }
            }
            if self.fixed.is_some() {
                let b = out.len() - 2 * c;
                assert_eq!(out[b..b+c], out[b+c..], "engram index mismatch at layer {li}");
                out.truncate(b + c);
            }
        }
    }
}

/// Host buffers of the prefill gathers, recycled: a 4096-token chunk's rows are 24 MiB (weights) + 0.75 MiB (scales) per
/// engram layer, allocated and freed every chunk on changing threads (10-19: with glibc's dynamic mmap threshold these
/// stayed in the malloc arenas, host RSS +0.6 GiB per 54k-token cold prefill). Buffers of at least POOL_MIN bytes go
/// back here after the upload (at most POOL_MAX of them, ~100 MiB: both layers' weights and scales for this chunk
/// and the next); smaller ones (decode) are plain allocations.
const POOL_MIN: usize = 1 << 20;
const POOL_MAX: usize = 8;
static POOL: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());
/// A zeroed buffer of `n` bytes (from the pool when large).
pub(crate) fn buf(n: usize) -> Vec<u8> {
    if n < POOL_MIN { return vec![0u8; n]; }
    let mut v = {
        let mut p = POOL.lock().unwrap();
        // the smallest that fits, else the largest (grown below)
        let i = p.iter().enumerate().filter(|(_, b)| b.capacity() >= n).min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i)
            .or_else(|| p.iter().enumerate().max_by_key(|(_, b)| b.capacity()).map(|(i, _)| i));
        i.map(|i| p.swap_remove(i)).unwrap_or_default()
    };
    v.clear();
    v.resize(n, 0);
    v
}
/// Returns a buffer from `buf` to the pool.
pub(crate) fn give(v: Vec<u8>) {
    if v.capacity() < POOL_MIN { return; }
    let mut p = POOL.lock().unwrap();
    p.push(v);
    if p.len() > POOL_MAX {
        let i = p.iter().enumerate().min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i).unwrap();
        p.swap_remove(i);
    }
}

// Table rows of one engram layer, dequantized like ParallelEngramEmbedding: [n, head_dim] BF16 for row ids `rows`.
extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
const MADV_WILLNEED: i32 = 3;

/// DS41_ENGRAM_STATS=1: every 200 calls, the mean host time of a gather and its row count.
fn stats(rows: usize, t: std::time::Instant) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_ENGRAM_STATS").is_ok_and(|v| v == "1")) { return; }
    static ACC: std::sync::Mutex<(usize, usize, f64)> = std::sync::Mutex::new((0, 0, 0.0));
    if rows > 4096 { eprintln!("[ds41-engram] gather of {rows} rows: {:.1} ms", t.elapsed().as_secs_f64() * 1e3); return; }
    let mut a = ACC.lock().unwrap();
    a.0 += 1; a.1 += rows; a.2 += t.elapsed().as_secs_f64() * 1e3;
    if a.0 == 200 { eprintln!("[ds41-engram] {} gathers: mean {:.1} rows, {:.3} ms", a.0, a.1 as f64 / 200.0, a.2 / 200.0); *a = (0, 0, 0.0); }
}

/// Use the requested explicit backend on cold bulk misses, including probes
/// which do not run the serving scheduler's look-ahead.
fn bulk(n: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_ENGRAM_BULK").map_or_else(
        |_| ["DS41_ENGRAM_PAGES", "DS41_ENGRAM_SCALES"].iter()
            .any(|k| std::env::var_os(k).is_some_and(|s| !s.is_empty())), |v| v == "1"))
        && io::explicit() && n >= io::min_rows()
}

fn local(ck: &Checkpoint, layer: usize, rows: &[i64], head_dim: i64) -> (Vec<u8>, Vec<u8>) {
    if bulk(rows.len()) {
        if let Some(t) = io::table(ck, layer) { return t.gather(rows, head_dim); }
    }
    let (w, s) = tables(ck, layer);
    gather(w, s, rows, head_dim)
}

pub fn rows(ck: &Checkpoint, layer: usize, rows: &[i64], head_dim: i64) -> Tensor {
    // rows a background read already has (the next chunk's, read while this one ran); otherwise distributed compact
    // RAM cache (when active) or the mmap
    let (wbuf, sbuf) = match io::take(ck, layer, rows) {
        Some(h) => h.join().expect("engram prefetch thread").expand(),
        None => super::engram_dist::gather(layer, rows, head_dim)
            .unwrap_or_else(|| local(ck, layer, rows, head_dim)),
    };
    upload(wbuf, sbuf, rows.len() as i64, head_dim, ck.dev)
}

/// The weight and scale tables of an engram layer (mapped for the life of the process).
pub(crate) fn tables_pub(ck: &Checkpoint, layer: usize) -> (&'static [u8], &'static [u8]) { tables(ck, layer) }
fn tables(ck: &Checkpoint, layer: usize) -> (&'static [u8], &'static [u8]) {
    let (wn, sn) = (format!("layers.{layer}.engram.embed.weight"), format!("layers.{layer}.engram.embed.scale"));
    // SAFETY: the checkpoint (and its maps) lives as long as the model, i.e. the process
    unsafe { (std::mem::transmute::<&[u8], &'static [u8]>(ck.bytes(&wn)), std::mem::transmute::<&[u8], &'static [u8]>(ck.bytes(&sn))) }
}

/// DS41_ENGRAM_EARLY: the pages of these rows read into the page cache on a single persistent background worker
/// (no per-round thread spawn; drops stale bursts if backed up); holds `Arc<Vec<Mmap>>` keepalive so mmaps cannot
/// be unmapped while queued.
pub fn warm(ck: &Checkpoint, layer: usize, rows: Vec<i64>, head_dim: i64) {
    if rows.is_empty() { return; }
    let keep = ck.maps_keepalive();
    let (w, s) = tables(ck, layer);
    type WarmMsg = (std::sync::Arc<Vec<memmap2::Mmap>>, usize, &'static [u8], &'static [u8], Vec<i64>, i64);
    static TX: std::sync::OnceLock<std::sync::mpsc::SyncSender<WarmMsg>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<WarmMsg>(8);
        std::thread::Builder::new().name("ds41-engram-warm".into()).spawn(move || {
            while let Ok((_keep, l, w, s, rows, hd)) = rx.recv() {
                if !super::engram_dist::warm_local_shard(l, &rows) {
                    let _ = gather(w, s, &rows, hd);
                }
            }
        }).expect("spawn ds41-engram-warm");
        tx
    });
    let _ = tx.try_send((keep, layer, w, s, rows, head_dim));
}

/// Handle for a background host gather (either a resident prefill queue ticket or a zero-spawn persistent-worker reply).
pub enum AsyncGather {
    Prefetched(Vec<i64>, io::Gathered),
    Chan(std::sync::mpsc::Receiver<(Vec<i64>, host::Rows)>),
}
impl AsyncGather {
    /// Layer and byte count alone do not identify a gather. Carry the row
    /// vector back from its worker without a copy, including on graph refresh.
    pub(super) fn join(self) -> Result<(Vec<i64>, host::Rows), &'static str> {
        match self {
            AsyncGather::Prefetched(ids, h) => h.join().map(|v| (ids, v)).map_err(|_| "engram gather thread panicked"),
            AsyncGather::Chan(rx) => rx.recv().map_err(|_| "engram worker channel closed"),
        }
    }
}

/// Optional DS41_ENGRAM_DEC_URING=1: route small decode gathers through the persistent O_DIRECT io_uring pool.
fn dec_uring_on() -> bool {
    static U: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *U.get_or_init(|| std::env::var("DS41_ENGRAM_DEC_URING").is_ok_and(|v| v == "1"))
}

/// The host gather of a later engram layer's rows started on a persistent background worker (zero OS thread spawns per
/// decode step; the encoder/decoder layers before it run meanwhile); `upload` the result when the layer is reached.
pub fn rows_async(ck: &Checkpoint, layer: usize, rows: Vec<i64>, head_dim: i64) -> AsyncGather {
    if let Some(h) = io::take(ck, layer, &rows) { return AsyncGather::Prefetched(rows, h); }
    let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<(Vec<i64>, host::Rows)>(1);
    let uring_tbl = if bulk(rows.len()) || (dec_uring_on() && io::explicit()) { io::table(ck, layer) } else { None };
    let keep = ck.maps_keepalive();
    let (w, s) = tables(ck, layer);
    type Job = (
        std::sync::Arc<Vec<memmap2::Mmap>>,
        usize,
        Option<std::sync::Arc<io::Table>>,
        &'static [u8],
        &'static [u8],
        Vec<i64>,
        i64,
        std::sync::mpsc::SyncSender<(Vec<i64>, host::Rows)>,
    );
    static WORKERS: std::sync::OnceLock<Vec<std::sync::mpsc::Sender<Job>>> = std::sync::OnceLock::new();
    static RR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let pool = WORKERS.get_or_init(|| {
        (0..2).map(|idx| {
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            std::thread::Builder::new().name(format!("ds41-engram-w{idx}")).spawn(move || {
                while let Ok((_keep, l, tbl, w, s, rows, hd, reply)) = rx.recv() {
                    let out = super::engram_dist::gather_host(l, &rows, hd, host::mode() == 2).unwrap_or_else(|| host::Rows::Flat(match tbl {
                        Some(t) => t.gather(&rows, hd),
                        None => gather(w, s, &rows, hd),
                    }));
                    let _ = reply.send((rows, out));
                }
            }).expect("spawn ds41-engram worker");
            tx
        }).collect()
    });
    let slot = RR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % pool.len();
    let _ = pool[slot].send((keep, layer, uring_tbl, w, s, rows, head_dim, res_tx));
    AsyncGather::Chan(res_rx)
}

/// `rows` as the act_quant operands of their BF16 values (E4M3 bytes [n, head_dim], UE8M0 bytes [n, head_dim / 32]).
pub fn rows_q(ck: &Checkpoint, layer: usize, rows: &[i64], head_dim: i64) -> (Tensor, Tensor) {
    let host = match io::take(ck, layer, rows) {
        Some(h) => h.join().expect("engram prefetch thread"),
        None => super::engram_dist::gather_host(layer, rows, head_dim, host::mode() == 2)
            .unwrap_or_else(|| host::Rows::Flat(local(ck, layer, rows, head_dim))),
    };
    host.upload(ck.dev)
}

/// Requantize into fixed CUDA Graph inputs. The staged slots have their own
/// completion events and the pooled host vectors can be released immediately.
pub fn upload_q_into(wbuf: Vec<u8>, sbuf: Vec<u8>, q: &Tensor, s: &Tensor) {
    let dev = q.device();
    let (wd, sd) = if wbuf.len() + sbuf.len() + 16 <= (1 << 20) && dev.is_cuda() && !crate::tp::graph::capturing() {
        super::kern::staged_upload_pair(&wbuf, &sbuf, dev)
    } else {
        (super::kern::staged_upload(&wbuf, dev), super::kern::staged_upload(&sbuf, dev))
    };
    give(wbuf);
    give(sbuf);
    super::kern::requant_fp8_into(&wd, &sd, q, s);
}

/// BF16 values of E4M3 bytes + E8M0 bytes per 32 ([.., K] and [.., K / 32]).
pub fn dequant(q: &Tensor, s: &Tensor) -> Tensor {
    let (r, k) = (q.size()[0], q.size()[1]);
    let wt = q.contiguous().view_dtype(Kind::Float8e4m3fn).to_kind(Kind::Float).view([r, k / 32, 32]);
    (wt * super::ops::e8m0(&s.contiguous()).view([r, k / 32, 1])).view([r, k]).to_kind(Kind::BFloat16)
}

/// Rows as BF16 [n, head_dim] on `dev` from the gathered FP8 bytes and E8M0 scales; the buffers go back to the pool.
pub fn upload(wbuf: Vec<u8>, sbuf: Vec<u8>, n: i64, head_dim: i64, dev: crate::rtorch::Device) -> Tensor {
    // large (prefill): straight from the buffers, a blocking copy from pageable memory, so the buffers are free again
    // when it returns. Small (decode): pack (wbuf, sbuf) into ONE pinned staged slot and ONE async h2d.
    let (wd, sd) = if wbuf.len() + sbuf.len() + 16 <= (1 << 20) && dev.is_cuda() && !crate::tp::graph::capturing() {
        super::kern::staged_upload_pair(&wbuf, &sbuf, dev)
    } else {
        let dev_bytes = |b: &Vec<u8>| {
            if b.len() <= 1 << 20 && dev.is_cuda() { return super::kern::staged_upload(b, dev); }
            unsafe { Tensor::from_blob(b.as_ptr(), &[b.len() as i64], &[], Kind::Uint8, crate::rtorch::Device::Cpu) }.to_device(dev)
        };
        (dev_bytes(&wbuf), dev_bytes(&sbuf))
    };
    give(wbuf);
    give(sbuf);
    let wt = wd.view_dtype(Kind::Float8e4m3fn).to_kind(Kind::Float).view([n, head_dim / 32, 32]);
    let st = super::ops::e8m0(&sd).view([n, head_dim / 32, 1]);
    (wt * st).view([n, head_dim]).to_kind(Kind::BFloat16)
}

/// Host gather of table rows: FP8 bytes [n * head_dim] and scale bytes [n * head_dim / 32].
pub fn gather(w: &[u8], s: &[u8], rows: &[i64], head_dim: i64) -> (Vec<u8>, Vec<u8>) {
    let t0 = std::time::Instant::now();
    let (wb, sb) = (head_dim as usize, head_dim as usize / 32);
    let mut wbuf = buf(rows.len() * wb);
    let mut sbuf = buf(rows.len() * sb);
    // the tables live on NVMe (page cache only partly; a serving node has ~5 GB of it): rows not cached fault one by
    // one, so gather from many threads (DS41_ENGRAM_THREADS, default 256) to keep the device queue deep: 98k new rows
    // (4096 prompt tokens, one layer) 750 ms with 32 threads, 530 ms with 256 (~370k page reads/s)
    let threads = std::env::var("DS41_ENGRAM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).max(1);
    // many rows (prefill): one syscall per row cost more than the reads (0.8 s per 8k tokens), the copy threads fault
    // in parallel
    let page = 4096usize;
    // few rows (decode): start every row's read at once (async readahead of the pages), then copy.
    // DS41_ENGRAM_WILLNEED=0 (test): no hints -- with warm pages the gather halves (0.27 vs 0.4-1.4 ms), but cold rows
    // then fault one at a time. DS41_ENGRAM_DEC_PER: rows per copy thread for gathers of at most 1024 rows (default
    // 64: one chunk is copied on the calling thread).
    static WN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let willneed = *WN.get_or_init(|| std::env::var("DS41_ENGRAM_WILLNEED").map_or(true, |v| v != "0"));
    static DP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let dec_per = *DP.get_or_init(|| std::env::var("DS41_ENGRAM_DEC_PER").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).max(1));
    if rows.len() <= 1024 && willneed && !rows.is_empty() {
        // Deduplicate page ranges before issuing madvise(MADV_WILLNEED) so repeated n-grams don't repeat syscalls.
        let mut pages: Vec<(usize, usize)> = Vec::with_capacity(rows.len() * 2);
        for &r in rows {
            let r = r as usize;
            for (buf, b) in [(w, wb), (s, sb)] {
                let a = buf.as_ptr() as usize + r * b;
                let p0 = a & !(page - 1);
                let p1 = (a + b + page - 1) & !(page - 1);
                pages.push((p0, p1 - p0));
            }
        }
        pages.sort_unstable();
        let mut prev_end = 0usize;
        for (p0, len) in pages {
            let p1 = p0 + len;
            if p1 <= prev_end { continue; }
            let start = p0.max(prev_end);
            unsafe { madvise(start as *mut std::ffi::c_void, p1 - start, MADV_WILLNEED); }
            prev_end = p1;
        }
    }
    let per = if rows.len() <= 1024 { dec_per } else { rows.len().div_ceil(threads).max(64) };
    if rows.len() <= per {
        // one chunk: copied on this thread (no thread start)
        for (i, &r) in rows.iter().enumerate() {
            let r = r as usize;
            wbuf[i * wb..(i + 1) * wb].copy_from_slice(&w[r * wb..(r + 1) * wb]);
            sbuf[i * sb..(i + 1) * sb].copy_from_slice(&s[r * sb..(r + 1) * sb]);
        }
        stats(rows.len(), t0);
        return (wbuf, sbuf);
    }
    if rows.len() <= 1024 {
        rayon::scope(|sc| {
            for ((rs, wo), so) in rows.chunks(per).zip(wbuf.chunks_mut(per * wb)).zip(sbuf.chunks_mut(per * sb)) {
                sc.spawn(move |_| {
                    for (i, &r) in rs.iter().enumerate() {
                        let r = r as usize;
                        wo[i * wb..(i + 1) * wb].copy_from_slice(&w[r * wb..(r + 1) * wb]);
                        so[i * sb..(i + 1) * sb].copy_from_slice(&s[r * sb..(r + 1) * sb]);
                    }
                });
            }
        });
    } else {
        std::thread::scope(|sc| {
            for ((rs, wo), so) in rows.chunks(per).zip(wbuf.chunks_mut(per * wb)).zip(sbuf.chunks_mut(per * sb)) {
                sc.spawn(move || {
                    for (i, &r) in rs.iter().enumerate() {
                        let r = r as usize;
                        wo[i * wb..(i + 1) * wb].copy_from_slice(&w[r * wb..(r + 1) * wb]);
                        so[i * sb..(i + 1) * sb].copy_from_slice(&s[r * sb..(r + 1) * sb]);
                    }
                });
            }
        });
    }
    stats(rows.len(), t0);
    (wbuf, sbuf)
}

/// Reads the table rows of `rows` (per engram layer) into the page cache from a background thread pool, so a later
/// `rows` call finds them there (prefill: the next chunk's rows load while the current chunk computes).
pub fn prefetch(ck: &Checkpoint, rows: Vec<(usize, Vec<i64>)>, head_dim: i64) {
    match io::mode() {
        io::Mode::Mmap => {}
        // the next chunk's pages: asynchronous kernel readahead into the page cache (no faults, no copies)
        io::Mode::Fadvise => {
            let ts: Vec<(std::sync::Arc<io::Table>, Vec<i64>)> = rows.into_iter().filter_map(|(l, r)| io::table(ck, l).map(|t| (t, r))).collect();
            std::thread::spawn(move || for (t, r) in ts { t.readahead(&r, head_dim) });
            return;
        }
        // the rows themselves, read in the background and kept until the chunk's gather asks for exactly them
        io::Mode::Pread | io::Mode::Direct => { for (l, r) in rows { io::prefetch_rows(ck, l, r, head_dim); } return; }
    }
    let mut addrs: Vec<(usize, usize)> = Vec::new();   // (address, bytes) of every row of both tables
    for (layer, rs) in &rows {
        let (w, s) = (ck.bytes(&format!("layers.{layer}.engram.embed.weight")), ck.bytes(&format!("layers.{layer}.engram.embed.scale")));
        let (wb, sb) = (head_dim as usize, head_dim as usize / 32);
        for &r in rs {
            addrs.push((w.as_ptr() as usize + r as usize * wb, wb));
            addrs.push((s.as_ptr() as usize + r as usize * sb, sb));
        }
    }
    if addrs.is_empty() { return; }
    let keep = ck.maps_keepalive();
    std::thread::spawn(move || {
        let _keep = keep;
        let threads = 16usize;
        let per = addrs.len().div_ceil(threads);
        std::thread::scope(|sc| {
            for part in addrs.chunks(per) {
                sc.spawn(move || {
                    let mut sum = 0u8;
                    for &(a, n) in part {
                        let mut p = a;
                        while p < a + n { sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(p as *const u8) }); p = (p & !4095) + 4096; }
                    }
                    std::hint::black_box(sum);
                });
            }
        });
    });
}

/// Explicit reads of the engram tables for prefill-sized gathers (DS41_ENGRAM_IO). The mmap path faults every missing
/// page separately (~100k pages/s on a cold rank0 with the CPU at 60%; a 4096-token chunk touches ~390k), and every
/// path through the page cache competes with the engine for memory: rank0 has ~5.7 GB of it, a 30k-token cold prompt
/// reads ~5 GB, and once it is full reclaim slowed rank0's later chunks by 0.7-0.9 s each. `direct` (default): the
/// next chunk's rows are read in the background while this one computes (`prefetch_rows`): sorted by address, grouped
/// into page runs, read with O_DIRECT by a thread pool into small per-thread buffers and copied out (no page cache),
/// and handed over when the chunk asks for exactly those rows (`take`). Gathers nothing prefetched (a request's first
/// chunk) go through the mapping: warm pages are a plain copy there (a 98k-row O_DIRECT read is ~450 ms whether the
/// rows were read before or not). `pread`: the background reads through the page cache. `fadvise`: the next chunk's
/// pages read ahead by the kernel into the page cache. `mmap`: the original path. All return the same bytes.
pub mod io {
    mod joined;
    mod scale_read;
    use super::Checkpoint;
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::{atomic::{AtomicUsize, Ordering}, Arc, Mutex, OnceLock};
    mod fifo;

    const PAGE: usize = 4096;
    /// Pages per read at most.
    const RUN: usize = 64;

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub enum Mode { Mmap, Fadvise, Pread, Direct }
    pub fn mode() -> Mode {
        static M: OnceLock<Mode> = OnceLock::new();
        *M.get_or_init(|| match std::env::var("DS41_ENGRAM_IO").as_deref() {
            Ok("mmap") => Mode::Mmap, Ok("fadvise") => Mode::Fadvise, Ok("pread") => Mode::Pread, Ok("direct") | Err(_) => Mode::Direct,
            Ok(v) => panic!("DS41_ENGRAM_IO must be direct, pread, fadvise or mmap (got {v})"),
        })
    }
    /// Background reads of the next chunk's rows (pread / direct) rather than page-cache readahead.
    pub fn explicit() -> bool { matches!(mode(), Mode::Pread | Mode::Direct) }
    /// Gathers of at least this many rows are prefetched (DS41_ENGRAM_IO_MIN, 4096); decode's few rows keep the mmap
    /// path (page-cache hits, no thread pool round).
    pub fn min_rows() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| std::env::var("DS41_ENGRAM_IO_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
    }
    fn threads() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| std::env::var("DS41_ENGRAM_IO_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).max(1))
    }

    /// One engram layer's weight [rows, head_dim] FP8 and scale [rows, head_dim / 32] tables in their file.
    pub struct Table { file: File, w0: usize, s0: usize, joined: Option<joined::Joined>, index: Option<scale_read::Index> }

    fn key(ck: &Checkpoint, layer: usize) -> (u64, usize) { (ck.id, layer) }

    fn table_map() -> &'static Mutex<HashMap<(u64, usize), Arc<Table>>> {
        static T: OnceLock<Mutex<HashMap<(u64, usize), Arc<Table>>>> = OnceLock::new();
        T.get_or_init(Default::default)
    }

    /// Evict cached tables and pending background gathers for a dropped `Checkpoint`.
    pub fn evict_checkpoint(ck_id: u64) {
        table_map().lock().unwrap_or_else(|e| e.into_inner()).retain(|&(id, _), _| id != ck_id);
        pending().lock().unwrap_or_else(|e| e.into_inner()).retain(|&(id, _), _| id != ck_id);
    }

    /// The layer's tables (opened once per checkpoint instance); None in the mmap mode or when the tables are missing.
    pub fn table(ck: &Checkpoint, layer: usize) -> Option<Arc<Table>> {
        if mode() == Mode::Mmap { return None; }
        let mut m = table_map().lock().unwrap();
        if let Some(t) = m.get(&key(ck, layer)) { return Some(t.clone()); }
        let (wn, sn) = (format!("layers.{layer}.engram.embed.weight"), format!("layers.{layer}.engram.embed.scale"));
        if !ck.has(&wn) || !ck.has(&sn) { return None; }
        let ((wp, w0), (sp, s0)) = (ck.file_of(&wn), ck.file_of(&sn));
        assert_eq!(wp, sp, "engram weight and scale tables in different files");
        let mut o = std::fs::OpenOptions::new();
        o.read(true);
        if mode() == Mode::Direct { o.custom_flags(super::super::load::O_DIRECT); }
        let file = o.open(wp).unwrap_or_else(|e| panic!("open {}: {e}", wp.display()));
        let joined = joined::Joined::open(ck, layer, &file, w0, s0);
        let index = if joined.is_none() { scale_read::Index::open(ck, layer, &file, w0, s0) } else { None };
        let t = Arc::new(Table { file, w0, s0, joined, index });
        m.insert(key(ck, layer), t.clone());
        Some(t)
    }

    pub type Gathered = fifo::Ticket<super::host::Rows>;

    #[derive(Clone)]
    struct Window {
        data: Arc<Vec<i64>>,
        span: std::ops::Range<usize>,
    }
    impl Window {
        fn rows(&self) -> &[i64] { &self.data[self.span.clone()] }
        fn same(&self, b: &Self) -> bool {
            (Arc::ptr_eq(&self.data, &b.data) && self.span == b.span) || self.rows() == b.rows()
        }
        fn partial(&self) -> bool { self.span.len() < self.data.len() }
    }

    type Pending = HashMap<(u64, usize), Vec<(Window, Gathered)>>;
    /// The newest tickets come last. A split shares the full ID vector.
    fn pending() -> &'static Mutex<Pending> {
        static P: OnceLock<Mutex<Pending>> = OnceLock::new();
        P.get_or_init(Default::default)
    }
    /// Starts reading `rows` of the layer in the background (explicit modes, prefill-sized gathers only). The
    /// background gathers run one at a time in the order asked (one resident FIFO): a prompt's first chunk
    /// asks for layer 1's rows, then layer 14's, then the next chunk's, and layer 1 is needed first (after layer 0,
    /// ~50 ms at 4096 tokens). The device's random reads scale with the queue depth up to ~256 (`threads`: ~1.15M 4 KiB
    /// reads/s on every node, 64 gave ~0.4M); two gathers at once split it, so layer 1's rows came at the time both
    /// were done (~80 ms each at 256 threads, a 60-90 ms stall in layer 1 of every 4k request), alone at ~56 ms.
    pub fn prefetch_rows(ck: &Checkpoint, layer: usize, rows: Vec<i64>, head_dim: i64) {
        prefetch_shared(ck, layer, Arc::new(rows), head_dim, false);
    }

    /// The worker, pending identity and SP consumer share one immutable vector.
    /// A speculative entry is only reusable when all its table indices agree.
    pub(crate) fn prefetch_shared(ck: &Checkpoint, layer: usize, rows: Arc<Vec<i64>>, head_dim: i64, ensure: bool) {
        let n = rows.len();
        prefetch_range(ck, layer, rows, 0..n, head_dim, ensure)
    }

    pub(crate) fn prefetch_range(ck: &Checkpoint, layer: usize, data: Arc<Vec<i64>>,
                                span: std::ops::Range<usize>, head_dim: i64, ensure: bool) {
        if !explicit() || span.len() < min_rows() { return; }
        assert!(span.start <= span.end && span.end <= data.len());
        let rows = Window { data, span };
        let Some(t) = table(ck, layer) else { return };
        let mut p = pending().lock().unwrap();
        let v = p.entry(key(ck, layer)).or_default();
        if ensure && v.iter().any(|(r, _)| r.same(&rows)) { return; }
        // Bound the saved request vector in addition to the number of tickets.
        if rows.data.capacity() > (16 << 20) / std::mem::size_of::<i64>() { return; }
        let r = rows.clone();
        let Some(h) = fifo::submit(move || {
            super::super::engram_dist::gather_host(layer, r.rows(), head_dim, super::host::mode() == 2)
                .unwrap_or_else(|| t.gather_lookahead(r.rows(), head_dim))
        }) else { return; };
        v.push((rows, h));
        // Up to two prefetched pieces, each with two partial tickets.
        // A fourth ticket must share its backing vector with another.
        while v.len() > 3 {
            if v.len() == 4 && v.iter().all(|(a,_)| a.partial())
                && v.windows(2).any(|w| Arc::ptr_eq(&w[0].0.data, &w[1].0.data)) { break; }
            v.remove(0); // cancel if queued, release after use if running
        }
    }
    #[test]
    fn prefetch_identity_includes_the_selected_range() {
        let data = Arc::new(vec![3, 4, 5, 6, 3, 4]);
        let head = Window { data: data.clone(), span: 0..2 };
        let tail = Window { data: data.clone(), span: 2..4 };
        let equal = Window { data: data.clone(), span: 4..6 };
        let other = Window { data: Arc::new(vec![3,4]), span: 0..2 };
        assert!(!head.same(&tail));
        assert!(head.same(&equal) && other.same(&head));
        assert!(head.partial() && !other.partial());
        assert_eq!(tail.rows(), &[5,6]);
    }
    /// The background gather of exactly these rows, if one was started.
    pub fn take(ck: &Checkpoint, layer: usize, rows: &[i64]) -> Option<Gathered> {
        let mut p = pending().lock().unwrap();
        let hit = p.get_mut(&key(ck, layer)).and_then(|v| v.iter().position(|(r, _)| r.rows() == rows).map(|i| v.remove(i).1));
        if rows.len() >= min_rows() && std::env::var("DS41_ENGRAM_STATS").is_ok_and(|v| v == "1") {
            eprintln!("[ds41-engram] layer {layer} gather of {} rows: {}", rows.len(), if hit.is_some() { "prefetched" } else { "not prefetched" });
        }
        hit
    }

    /// A page-aligned buffer (O_DIRECT needs aligned memory).
    struct Buf { p: *mut u8, n: usize }
    impl Buf {
        fn new(n: usize) -> Buf {
            let p = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n, PAGE).unwrap()) };
            assert!(!p.is_null(), "engram read buffer");
            Buf { p, n }
        }
        fn slice(&mut self, n: usize) -> &mut [u8] { assert!(n <= self.n); unsafe { std::slice::from_raw_parts_mut(self.p, n) } }
    }
    impl Drop for Buf { fn drop(&mut self) { unsafe { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, PAGE).unwrap()) } } }
    /// The output rows, written by the pool's threads at disjoint offsets.
    #[derive(Clone, Copy)]
    struct Out(*mut u8);
    unsafe impl Send for Out {}
    unsafe impl Sync for Out {}
    impl Out { fn ptr(self) -> *mut u8 { self.0 } }

    fn uring_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS41_ENGRAM_URING").map_or(true, |v| v != "0"))
    }
    fn uring_threads() -> i32 {
        static N: OnceLock<i32> = OnceLock::new();
        *N.get_or_init(|| std::env::var("DS41_ENGRAM_URING_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4i32).clamp(1, 16))
    }
    fn uring_qd() -> i32 {
        static N: OnceLock<i32> = OnceLock::new();
        *N.get_or_init(|| std::env::var("DS41_ENGRAM_URING_QD").ok().and_then(|v| v.parse().ok()).unwrap_or(128i32).clamp(16, 256))
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ItemC { addr: u64, dst: u64, len: u32, scale: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RunC { p0: u64, np: u32, lo: u32, hi: u32 }

    extern "C" {
        fn ds41_uring_engram_gather(
            fd: i32,
            runs: *const RunC, n_runs: usize,
            items: *const ItemC,
            wbuf: *mut u8, sbuf: *mut u8,
            n_workers: i32, qd_per_worker: i32,
        ) -> i32;
    }

    /// A row piece: file address, length, destination (true: scale buffer) and its offset there.
    #[derive(Clone, Copy)]
    struct Item { addr: usize, len: u32, scale: bool, dst: usize }

    impl Table {
        /// The rows' weight and scale pieces sorted by file address, and the reads covering them: (first page, pages,
        /// items lo..hi), each item inside one read, consecutive pages merged up to RUN pages.
        fn plan(&self, rows: &[i64], head_dim: i64) -> (Vec<Item>, Vec<(usize, usize, usize, usize)>) {
            let (wb, sb) = (head_dim as usize, head_dim as usize / 32);
            let mut items = Vec::with_capacity(rows.len() * 2);
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                items.push(Item { addr: self.w0 + r * wb, len: wb as u32, scale: false, dst: i * wb });
                items.push(Item { addr: self.s0 + r * sb, len: sb as u32, scale: true, dst: i * sb });
            }
            items.sort_unstable_by_key(|x| x.addr);
            let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
            for (k, it) in items.iter().enumerate() {
                let (p0, p1) = (it.addr / PAGE, (it.addr + it.len as usize - 1) / PAGE + 1);
                if let Some(r) = runs.last_mut() {
                    let end = r.0 + r.1;
                    if p0 <= end && p1.max(end) - r.0 <= RUN { r.1 = p1.max(end) - r.0; r.3 = k + 1; continue; }
                }
                runs.push((p0, p1 - p0, k, k + 1));
            }
            (items, runs)
        }

        /// Production Rust `pread` fallback path (used when `DS41_ENGRAM_URING=0` or `io_uring` returns an error).
        fn gather_pread(&self, items: &[Item], runs: &[(usize, usize, usize, usize)], rows_len: usize, head_dim: i64) -> (Vec<u8>, Vec<u8>) {
            let (wb, sb) = (head_dim as usize, head_dim as usize / 32);
            let mut wbuf = super::buf(rows_len * wb);
            let mut sbuf = super::buf(rows_len * sb);
            let (wo, so) = (Out(wbuf.as_mut_ptr()), Out(sbuf.as_mut_ptr()));
            let next = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..threads().min(runs.len()) {
                    let next = &next;
                    sc.spawn(move || {
                        let mut buf = Buf::new(RUN * PAGE);
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(p0, n, lo, hi)) = runs.get(k) else { break };
                            let b = buf.slice(n * PAGE);
                            let mut got = 0usize;
                            while got < b.len() {
                                let m = self.file.read_at(&mut b[got..], (p0 * PAGE + got) as u64).expect("engram table read");
                                if m == 0 { break; }   // the file's end (its last page is partial)
                                got += m;
                                // Under O_DIRECT, a short read not aligned to PAGE can only happen at EOF; do not issue an unaligned retry.
                                if (got & (PAGE - 1)) != 0 { break; }
                            }
                            for it in &items[lo..hi] {
                                let a = it.addr - p0 * PAGE;
                                assert!(a + it.len as usize <= got, "engram table short read: need {}, got {}", a + it.len as usize, got);
                                let dst = if it.scale { so.ptr() } else { wo.ptr() };
                                // SAFETY: every item has its own destination range inside the output buffers
                                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(a), dst.add(it.dst), it.len as usize) };
                            }
                        }
                    });
                }
            });
            (wbuf, sbuf)
        }

        fn gather_lookahead(&self, rows: &[i64], head_dim: i64) -> super::host::Rows {
            static MAP: OnceLock<u8> = OnceLock::new();
            let mode = *MAP.get_or_init(|| match std::env::var("DS41_ENGRAM_LOCAL_MAP").as_deref() {
                Ok("1") => 1,
                Ok("check") => 2,
                _ => 0,
            });
            if mode != 0 && head_dim == 256 && (4096..=524288).contains(&rows.len())
                && uring_on() && super::host::mode() == 2 {
                let t0 = std::time::Instant::now();
                if let Some(v) = self.index.as_ref().and_then(|s| s.mapped(self, rows, mode==2)) {
                    super::stats(rows.len(), t0);
                    return v;
                }
            }
            super::host::Rows::Flat(self.gather(rows, head_dim))
        }

        /// Fill only the missing, disjoint slots in an existing response.
        /// Failure means that the caller must overwrite all requested slots.
        pub(crate) fn scatter(&self, ids:&[u32], pos:&[usize], w:&mut[u8], s:&mut[u8]) -> bool {
            uring_on() && self.index.as_ref().is_some_and(|idx| idx.scatter(&self.file, ids, pos, w, s))
        }

        /// The rows' weight bytes [n * head_dim] and scale bytes [n * head_dim / 32], as `super::gather`.
        pub fn gather(&self, rows: &[i64], head_dim: i64) -> (Vec<u8>, Vec<u8>) {
            let t0 = std::time::Instant::now();
            if head_dim == super::pages::W as i64 && uring_on() {
                if let Some(pair) = self.joined.as_ref().and_then(|p| p.gather(rows))
                    .or_else(|| self.index.as_ref().and_then(|idx| idx.gather(self, rows))) {
                    super::stats(rows.len(), t0);
                    return pair;
                }
            }
            let (items, runs) = self.plan(rows, head_dim);
            let (wb, sb) = (head_dim as usize, head_dim as usize / 32);
            if uring_on() && !runs.is_empty() {
                let mut wbuf = super::buf(rows.len() * wb);
                let mut sbuf = super::buf(rows.len() * sb);
                use std::os::unix::io::AsRawFd;
                let items_c: Vec<ItemC> = items.iter().map(|it| ItemC {
                    addr: it.addr as u64, dst: it.dst as u64, len: it.len, scale: u32::from(it.scale),
                }).collect();
                let runs_c: Vec<RunC> = runs.iter().map(|&(p0, np, lo, hi)| RunC {
                    p0: p0 as u64, np: np as u32, lo: lo as u32, hi: hi as u32,
                }).collect();
                let rc = unsafe {
                    ds41_uring_engram_gather(
                        self.file.as_raw_fd(),
                        runs_c.as_ptr(), runs_c.len(),
                        items_c.as_ptr(),
                        wbuf.as_mut_ptr(), sbuf.as_mut_ptr(),
                        uring_threads(), uring_qd(),
                    )
                };
                if rc == 0 {
                    super::stats(rows.len(), t0);
                    return (wbuf, sbuf);
                }
            }
            let (wbuf, sbuf) = self.gather_pread(&items, &runs, rows.len(), head_dim);
            super::stats(rows.len(), t0);
            (wbuf, sbuf)
        }

        /// Asynchronous readahead of the rows' pages into the page cache (posix_fadvise WILLNEED per read).
        pub fn readahead(&self, rows: &[i64], head_dim: i64) {
            extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
            const POSIX_FADV_WILLNEED: i32 = 3;
            use std::os::unix::io::AsRawFd;
            for (p0, n, _, _) in self.plan(rows, head_dim).1 {
                unsafe { posix_fadvise(self.file.as_raw_fd(), (p0 * PAGE) as i64, (n * PAGE) as i64, POSIX_FADV_WILLNEED); }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        #[test]
        fn engram_uring_matches_pread_bitwise() {
            let path = std::env::temp_dir().join(format!("ds41_engram_uring_test_{}.bin", std::process::id()));
            // 128 KiB + 777 bytes (intentionally non-page-aligned EOF!)
            let n_rows = 256usize;
            let head_dim = 384i64;
            let wb = head_dim as usize;
            let sb = wb / 32;
            let w0 = 4096usize;
            let s0 = w0 + n_rows * wb + 1234;
            let total = s0 + n_rows * sb + 777;
            let data: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8).collect();
            {
                let mut f = File::create(&path).unwrap();
                f.write_all(&data).unwrap();
                f.sync_all().unwrap();
            }
            let file = File::open(&path).unwrap();
            let tbl = Table { file, w0, s0, joined: None, index: None };
            // Mix single-page random rows, contiguous >4-page run (0..64), duplicate rows, and last EOF row (255).
            let mut rows: Vec<i64> = (0..64).collect();
            rows.extend([255, 190, 128, 255, 7, 200, 190, 254, 129, 255]);
            let (items, runs) = tbl.plan(&rows, head_dim);
            let mut w_uring = vec![0u8; rows.len() * wb];
            let mut s_uring = vec![0u8; rows.len() * sb];
            let items_c: Vec<ItemC> = items.iter().map(|it| ItemC {
                addr: it.addr as u64, dst: it.dst as u64, len: it.len, scale: u32::from(it.scale),
            }).collect();
            let runs_c: Vec<RunC> = runs.iter().map(|&(p0, np, lo, hi)| RunC {
                p0: p0 as u64, np: np as u32, lo: lo as u32, hi: hi as u32,
            }).collect();
            let rc = unsafe {
                ds41_uring_engram_gather(
                    tbl.file.as_raw_fd(),
                    runs_c.as_ptr(), runs_c.len(),
                    items_c.as_ptr(),
                    w_uring.as_mut_ptr(), s_uring.as_mut_ptr(),
                    4, 64,
                )
            };
            let _ = std::fs::remove_file(&path);
            assert_eq!(rc, 0, "ds41_uring_engram_gather failed");
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert_eq!(&w_uring[i * wb..(i + 1) * wb], &data[w0 + r * wb..w0 + (r + 1) * wb], "weight mismatch at row {i} (r={r})");
                assert_eq!(&s_uring[i * sb..(i + 1) * sb], &data[s0 + r * sb..s0 + (r + 1) * sb], "scale mismatch at row {i} (r={r})");
            }
        }

        #[test]
        fn engram_uring_odirect_and_error_handling() {
            use std::os::unix::fs::OpenOptionsExt;
            let base_dir = std::env::current_dir().unwrap_or_else(|_| std::env::temp_dir());
            let path = base_dir.join(format!(".ds41_engram_odirect_test_{}.bin", std::process::id()));
            let n_rows = 128usize;
            let head_dim = 384i64;
            let wb = head_dim as usize;
            let sb = wb / 32;
            let w0 = 4096usize;
            let s0 = w0 + n_rows * wb + 512;
            let total = s0 + n_rows * sb + 333; // intentionally non-4K-aligned EOF
            let data: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(173) ^ (i >> 5)) & 0xff) as u8).collect();
            {
                let mut f = File::create(&path).unwrap();
                f.write_all(&data).unwrap();
                f.sync_all().unwrap();
            }
            // Open with real O_DIRECT (falls back to buffered only if filesystem rejects O_DIRECT)
            let file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(crate::ds41::load::O_DIRECT)
                .open(&path)
                .unwrap_or_else(|_| File::open(&path).unwrap());
            let tbl = Table { file, w0, s0, joined: None, index: None };
            let mut rows: Vec<i64> = (0..48).collect();
            rows.extend([127, 64, 127, 3, 126]);
            let (items, runs) = tbl.plan(&rows, head_dim);
            let items_c: Vec<ItemC> = items.iter().map(|it| ItemC {
                addr: it.addr as u64, dst: it.dst as u64, len: it.len, scale: u32::from(it.scale),
            }).collect();
            let runs_c: Vec<RunC> = runs.iter().map(|&(p0, np, lo, hi)| RunC {
                p0: p0 as u64, np: np as u32, lo: lo as u32, hi: hi as u32,
            }).collect();
            let mut w_out = vec![0u8; rows.len() * wb];
            let mut s_out = vec![0u8; rows.len() * sb];
            let rc = unsafe {
                ds41_uring_engram_gather(
                    tbl.file.as_raw_fd(), runs_c.as_ptr(), runs_c.len(),
                    items_c.as_ptr(), w_out.as_mut_ptr(), s_out.as_mut_ptr(), 4, 64,
                )
            };
            assert_eq!(rc, 0, "O_DIRECT gather failed");
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert_eq!(&w_out[i * wb..(i + 1) * wb], &data[w0 + r * wb..w0 + (r + 1) * wb]);
                assert_eq!(&s_out[i * sb..(i + 1) * sb], &data[s0 + r * sb..s0 + (r + 1) * sb]);
            }

            // Error injection 1: bad fd must return non-zero without hanging
            let rc_bad = unsafe {
                ds41_uring_engram_gather(
                    -1, runs_c.as_ptr(), runs_c.len(),
                    items_c.as_ptr(), w_out.as_mut_ptr(), s_out.as_mut_ptr(), 4, 64,
                )
            };
            assert_ne!(rc_bad, 0, "bad fd must fail cleanly");

            // Error injection 2: truncated file where requested item lies past EOF must return non-zero
            let trunc_path = base_dir.join(format!(".ds41_engram_trunc_test_{}.bin", std::process::id()));
            {
                let mut f = File::create(&trunc_path).unwrap();
                f.write_all(&data[..s0 + 10]).unwrap();
                f.sync_all().unwrap();
            }
            let tf = File::open(&trunc_path).unwrap();
            let rc_trunc = unsafe {
                ds41_uring_engram_gather(
                    tf.as_raw_fd(), runs_c.as_ptr(), runs_c.len(),
                    items_c.as_ptr(), w_out.as_mut_ptr(), s_out.as_mut_ptr(), 4, 64,
                )
            };
            let _ = std::fs::remove_file(&trunc_path);
            assert_ne!(rc_trunc, 0, "truncated file must fail cleanly instead of silent corruption");

            // Recovery: subsequent valid O_DIRECT gather after errors must still succeed bit-for-bit
            w_out.fill(0);
            s_out.fill(0);
            let rc_after = unsafe {
                ds41_uring_engram_gather(
                    tbl.file.as_raw_fd(), runs_c.as_ptr(), runs_c.len(),
                    items_c.as_ptr(), w_out.as_mut_ptr(), s_out.as_mut_ptr(), 4, 64,
                )
            };
            assert_eq!(rc_after, 0, "valid gather after error calls must succeed");
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert_eq!(&w_out[i * wb..(i + 1) * wb], &data[w0 + r * wb..w0 + (r + 1) * wb]);
                assert_eq!(&s_out[i * sb..(i + 1) * sb], &data[s0 + r * sb..s0 + (r + 1) * sb]);
            }

            // Exercise the real production Rust O_DIRECT pread fallback (`Table::gather_pread`) directly on the non-4K EOF file
            let (w_fb, s_fb) = tbl.gather_pread(&items, &runs, rows.len(), head_dim);
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert_eq!(&w_fb[i * wb..(i + 1) * wb], &data[w0 + r * wb..w0 + (r + 1) * wb], "rust fallback weight mismatch");
                assert_eq!(&s_fb[i * sb..(i + 1) * sb], &data[s0 + r * sb..s0 + (r + 1) * sb], "rust fallback scale mismatch");
            }
            let _ = std::fs::remove_file(&path);
        }
    }
}
