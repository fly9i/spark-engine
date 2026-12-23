//! Sampling parameters of a `qwen-serve` request beyond temperature / seed (M4b): top_k, top_p, min_p and the presence /
//! frequency / repetition penalties, applied on the device by shim/sampling.cu in the order penalties -> temperature ->
//! top-k -> top-p -> min-p -> Gumbel-max sample (vLLM v0 / transformers semantics; see the kernel file for the details).
//!
//! Exactness with speculative decoding: every sampled row is the argmax of (transformed logits) + T * G(seed, position, id)
//! over the rows' keep-set, the same noise the full-distribution path adds, so the output at a position does not depend on
//! drafts or verify widths (drafter-invariant). A verify row j counts the penalties over the request's committed output plus
//! its own earlier drafts d1..dj (`Row::drafts`): exactly the output the row extends when those drafts are accepted. The
//! count vector (`Pen`, one int32 per vocabulary id, bit 31 = in the prompt) stays on the device and only accepted tokens
//! advance it, so a rejected draft needs no rollback.
//! Requests that set none of the new fields (`SampParams::plain`) never reach this module: their rows take the old paths.
use serde_json::Value;
use crate::rtorch::{Device, Kind, Tensor};

/// Request fields the engine applies (the stats reply's "sampling" list).
pub const APPLIED: [&str; 8] = ["temperature", "seed", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampParams { pub temp: f32, pub seed: u64, pub top_k: i32, pub top_p: f32, pub min_p: f32, pub pres: f32, pub freq: f32, pub rep: f32 }

impl SampParams {
    /// From a request: missing (or null) fields are neutral; out-of-range values are an error. top_k < 0 (vLLM's -1) is off.
    pub fn parse(v: &Value) -> Result<Self, String> {
        let num = |k: &str, d: f64, lo: f64, hi: f64, lo_open: bool| -> Result<f64, String> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(d),
                Some(x) => {
                    let f = x.as_f64().filter(|f| f.is_finite()).ok_or_else(|| format!("{k} must be a finite number"))?;
                    if f < lo || f > hi || (lo_open && f == lo) { return Err(format!("{k} must be in {}{lo}, {hi}]", if lo_open { "(" } else { "[" })); }
                    Ok(f)
                }
            }
        };
        let top_k = num("top_k", 0.0, -1.0, (1u64 << 31) as f64 - 1.0, false)?;
        if top_k.fract() != 0.0 { return Err("top_k must be an integer".into()); }
        Ok(SampParams {
            temp: v["temperature"].as_f64().unwrap_or(0.0) as f32,
            seed: v["seed"].as_u64().unwrap_or(0),
            top_k: top_k.max(0.0) as i32,
            top_p: num("top_p", 1.0, 0.0, 1.0, true)? as f32,
            min_p: num("min_p", 0.0, 0.0, 1.0, false)? as f32,
            pres: num("presence_penalty", 0.0, -2.0, 2.0, false)? as f32,
            freq: num("frequency_penalty", 0.0, -2.0, 2.0, false)? as f32,
            rep: num("repetition_penalty", 1.0, 0.0, 2.0, true)? as f32,
        })
    }
    pub fn penalized(&self) -> bool { self.pres != 0.0 || self.freq != 0.0 || self.rep != 1.0 }
    /// A sampled request whose keep-set may be smaller than the vocabulary (top-k / top-p / min-p only act when T > 0).
    pub fn truncated(&self) -> bool { self.temp > 0.0 && (self.top_k > 0 || self.top_p < 1.0 || self.min_p > 0.0) }
    /// Samples like before M4b (temperature / seed only): the unchanged paths (greedy argmax, full-vocabulary Gumbel).
    pub fn plain(&self) -> bool { !self.penalized() && !self.truncated() }
    /// Greedy and plain: the all-greedy round (verify, accept, commit and catch-up on the device) applies.
    pub fn plain_greedy(&self) -> bool { self.temp <= 0.0 && !self.penalized() }
}

extern "C" {
    fn spark_samp_penalty_cuda(lg: *mut f32, stride: i64, rows: i32, v: i32, p: *const SampRow, s: *mut std::ffi::c_void) -> i32;
    fn spark_samp_pick_cuda(lg: *const f32, stride: i64, rows: i32, v: i32, p: *const SampRow, out: *mut i64, s: *mut std::ffi::c_void) -> i32;
    fn spark_samp_count_cuda(cnt: *mut i32, v: i32, ids: *const i64, n: i32, prompt: i32, s: *mut std::ffi::c_void) -> i32;
    fn spark_samp_count_small_cuda(cnt: *mut i32, v: i32, ids: *const i64, n: i32, s: *mut std::ffi::c_void) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
    fn rs_stream_sync() -> i32;
    fn cudaHostAlloc(p: *mut *mut std::ffi::c_void, size: usize, flags: u32) -> i32;
    fn cudaHostGetDevicePointer(d: *mut *mut std::ffi::c_void, h: *mut std::ffi::c_void, flags: u32) -> i32;
    fn cudaFreeHost(p: *mut std::ffi::c_void) -> i32;
}

/// Penalty counts of one request on the device: [vocab] int32, bits 0..30 = the request's output count, bit 31 = in the
/// prompt (set only for a repetition penalty).
pub struct Pen { cnt: Tensor, vocab: i64 }
impl Pen {
    pub fn new(vocab: i64, prompt: &[i64], rep: bool) -> Pen {
        let cnt = Tensor::zeros([vocab], (Kind::Int, Device::Cuda(0)));
        if rep && !prompt.is_empty() {
            let ids = Tensor::from_slice(&prompt.iter().map(|&t| super::vision::vocab_id(t)).collect::<Vec<_>>()).to_device(Device::Cuda(0));
            assert_eq!(unsafe { spark_samp_count_cuda(cnt.data_ptr().cast(), vocab as i32, ids.data_ptr().cast(), ids.size()[0] as i32, 1, rs_current_stream()) }, 0, "penalty prompt");
        }
        Pen { cnt, vocab }
    }
    /// Accepted output tokens (stream-ordered: rows sampled later see them).
    pub fn add(&self, toks: &[i64]) {
        for c in toks.chunks(64) {
            assert_eq!(unsafe { spark_samp_count_small_cuda(self.cnt.data_ptr().cast(), self.vocab as i32, c.as_ptr(), c.len() as i32, rs_current_stream()) }, 0, "penalty count");
        }
    }
    /// Device address of the count vector.
    pub fn ptr(&self) -> *mut i32 { self.cnt.data_ptr().cast() }
}

/// One row to sample: logits row `row`, the request's parameters, the key position (the output position the row samples),
/// its counts, and the drafts of this verify that come before the row (counted on top of the committed output).
pub struct Row<'a> { pub row: i64, pub sp: &'a SampParams, pub pos: i64, pub pen: Option<&'a Pen>, pub drafts: &'a [i64] }

/// shim/sampling.cu SampRow
#[repr(C)]
#[derive(Clone, Copy)]
struct SampRow { temp: f32, top_p: f32, min_p: f32, pres: f32, freq: f32, rep: f32, top_k: i32, nd: i32, key: u64, row: i64, cnt: *mut i32, drafts: *const i64 }

const MAX_ROWS: usize = 1024;
const MAX_DRAFTS: usize = 64;

/// The row parameters, drafts and sampled tokens live in mapped pinned memory (GB10: the same DRAM): the host writes the
/// inputs and reads the tokens in place. One call at a time; every call synchronizes the stream before it returns.
pub struct Sampler { host: *mut u8, dev: *mut u8 }
const OFF_DRAFTS: usize = MAX_ROWS * 64;
const OFF_OUT: usize = OFF_DRAFTS + MAX_ROWS * MAX_DRAFTS * 8;
const BYTES: usize = OFF_OUT + MAX_ROWS * 8;
impl Default for Sampler { fn default() -> Self { Self::new() } }
impl Sampler {
    pub fn new() -> Self {
        let (mut h, mut d) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(unsafe { cudaHostAlloc(&mut h, BYTES, 3 /* portable | mapped */) }, 0, "cudaHostAlloc");
        assert_eq!(unsafe { cudaHostGetDevicePointer(&mut d, h, 0) }, 0, "cudaHostGetDevicePointer");
        Sampler { host: h.cast(), dev: d.cast() }
    }

    /// Sample `rows` of `lg` [R, vocab]; the penalized rows are rewritten in place. Returns one token per row.
    pub fn sample(&self, lg: &Tensor, rows: &[Row]) -> Vec<i64> {
        if rows.is_empty() { return vec![]; }
        assert!(rows.len() <= MAX_ROWS, "sampler: {} rows", rows.len());
        let l = if lg.kind() == Kind::Float && lg.stride()[1] == 1 { lg.shallow_clone() } else { lg.to_kind(Kind::Float).contiguous() };
        let v = l.size()[1];
        let mut ps = Vec::with_capacity(rows.len());
        let mut pen = false;
        for (i, r) in rows.iter().enumerate() {
            assert!(r.row >= 0 && r.row < l.size()[0]);
            let nd = r.drafts.len().min(MAX_DRAFTS);
            let doff = OFF_DRAFTS + i * MAX_DRAFTS * 8;
            unsafe { std::ptr::copy_nonoverlapping(r.drafts.as_ptr(), self.host.add(doff) as *mut i64, nd) };
            let cnt = r.pen.filter(|_| r.sp.penalized()).map_or(std::ptr::null_mut(), |p| p.ptr());
            pen |= !cnt.is_null();
            ps.push(SampRow { temp: r.sp.temp, top_p: r.sp.top_p, min_p: r.sp.min_p, pres: r.sp.pres, freq: r.sp.freq, rep: r.sp.rep,
                              top_k: r.sp.top_k, nd: nd as i32, key: crate::sampling::key(r.sp.seed, r.pos as u64), row: r.row, cnt,
                              drafts: unsafe { self.dev.add(doff) } as *const i64 });
        }
        unsafe { std::ptr::copy_nonoverlapping(ps.as_ptr(), self.host as *mut SampRow, ps.len()) };
        let (p, out) = (self.dev as *const SampRow, unsafe { self.dev.add(OFF_OUT) } as *mut i64);
        let st = unsafe { rs_current_stream() };
        if pen {
            assert_eq!(unsafe { spark_samp_penalty_cuda(l.data_ptr().cast(), l.stride()[0], ps.len() as i32, v as i32, p, st) }, 0, "sampling penalties");
        }
        assert_eq!(unsafe { spark_samp_pick_cuda(l.data_ptr().cast(), l.stride()[0], ps.len() as i32, v as i32, p, out, st) }, 0, "sampling pick");
        assert_eq!(unsafe { rs_stream_sync() }, 0, "stream sync");
        let mut r = vec![0i64; ps.len()];
        unsafe { std::ptr::copy_nonoverlapping(self.host.add(OFF_OUT) as *const i64, r.as_mut_ptr(), ps.len()) };
        r
    }

    /// The rows of one request's verify: logits rows r0.. of [next, d1..dk] at positions pos0.. (row j counts d1..dj).
    pub fn verify_rows<'a>(r0: i64, n: usize, sp: &'a SampParams, pos0: i64, pen: Option<&'a Pen>, drafts: &'a [i64]) -> Vec<Row<'a>> {
        (0..n).map(|j| Row { row: r0 + j as i64, sp, pos: pos0 + j as i64, pen, drafts: &drafts[..j.min(drafts.len())] }).collect()
    }
}
impl Drop for Sampler { fn drop(&mut self) { unsafe { cudaFreeHost(self.host.cast()) }; } }

/// The `config` object of the stats reply (what the front end prints and checks at start-up).
pub fn config_json(m: &super::model::Model, dir: &std::path::Path, graphs: bool, pol: &super::graph::Policy) -> Value {
    let c = super::cfg::get();
    let kv = match super::model::kv_kind() { Kind::Uint8 => "fp8", Kind::BFloat16 => "bf16", Kind::Half => "f16", Kind::Float => "f32", _ => "?" };
    let vocab_file = super::draft_vocab::resolve(dir, &std::env::var("QWEN_DRAFT_VOCAB").unwrap_or_else(|_| "65536".into()));
    let draft = m.draft_head.as_ref().map(|h| serde_json::json!({"tokens": h.keep.len(), "vocab_file": vocab_file,
        "format": if std::env::var("QWEN_DRAFT_Q4").as_deref() == Ok("0") { "q8" } else { "q4" }}));
    let env = |k: &str| std::env::var(k).ok();
    serde_json::json!({
        "model_type": c.model_type, "arch": format!("{:?}", c.arch), "vocab": m.vocab, "layers": c.layers,
        "projections": format!("{:?}", c.linear), "routed_experts": if super::model::exl3_experts() > 0 { "Exl3 (M12: layers' experts; MTP layer Fp8B128)".to_string() } else { format!("{:?}", c.experts_fmt) },
        "fp8_activations": if c.experts_fmt == super::cfg::ExpertFormat::Fp8B128 { Some(env("QWEN_FP8_ACT").unwrap_or_else(|| "a16".into())) } else { None },
        "kv_cache": kv,
        "mtp": m.mtp.is_some(), "draft_head": draft,
        "speculative": m.mtp.is_some(),
        "spec_policy": { "k": pol.k, "kmax": pol.kmax, "cumconf": pol.theta, "rate_rule": env("QWEN_SPEC_RATE").unwrap_or_else(|| "t".into()),
                         "draft_coupled": super::graph::coupled_on(), "draft_temp": super::serve::draft_temp_scale(),
                         "draft_transform": draft_xform_on() },
        "decode_graphs": graphs, "vision": m.vision.is_some(), "vision_tower": m.vision.as_ref().map(|v| v.describe()),
        "coarse_head": m.coarse_head() && serve_head_on(),
        "ple_nvme": m.ple_nvme(), "ple_nvme_io": m.ple_nvme_io(),
        "backbone": m.backbone_json(),
        "build": env!("SPARK_BUILD_COMMIT"),
    })
}

/// Draft-side transform of one sequence (shim/sampling.cu DraftX): its penalty counts (null: none) and parameters, top-k.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DraftX { cnt: *mut i32, pres: f32, freq: f32, rep: f32, top_k: i32, top_p: f32, min_p: f32, pad: i32 }
pub const DRAFTX_BYTES: usize = 40;
impl DraftX {
    pub fn none() -> DraftX { DraftX { cnt: std::ptr::null_mut(), pres: 0.0, freq: 0.0, rep: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, pad: 0 } }
    /// The transform of a request (none for a plain one).
    pub fn of(sp: &SampParams, pen: Option<&Pen>) -> DraftX {
        if sp.plain() { return DraftX::none(); }
        DraftX { cnt: pen.filter(|_| sp.penalized()).map_or(std::ptr::null_mut(), |p| p.ptr()), pres: sp.pres, freq: sp.freq, rep: sp.rep,
                 top_k: if sp.temp > 0.0 { sp.top_k } else { 0 }, top_p: if sp.temp > 0.0 { sp.top_p } else { 1.0 },
                 min_p: if sp.temp > 0.0 { sp.min_p } else { 0.0 }, pad: 0 }
    }
    /// It changes the draft pick (a penalty, or top-k).
    pub fn active(&self) -> bool { !self.cnt.is_null() || self.top_k > 0 || self.top_p < 1.0 || self.min_p > 0.0 }
}

/// QWEN_DRAFT_XFORM (default on; 0: off; read at graph capture): the coupled draft picks of a request with penalties / top-k apply
/// them to the draft head's logits too (acceptance only; outputs unchanged).
pub fn draft_xform_on() -> bool { std::env::var("QWEN_DRAFT_XFORM").as_deref() != Ok("0") }

// ---- M4c: the coarse output head (M5a `model::with_head_topk`) for the verify / decode rows of qwen-serve.
impl SampParams {
    /// The top-k this request's rows read from a row's logits when the coarse head may serve them: greedy 1, sampling with
    /// 1 <= top_k <= HEAD_CERT_TOP its top_k; None = the whole row is needed (no top-k, top-k > 20, or a penalty that can raise a
    /// logit: negative presence / frequency, repetition < 1). Non-negative penalties only lower logits: the penalty-aware certificate
    /// (shim/sampling.cu samp_head_cert) covers them.
    pub fn head_need(&self) -> Option<usize> {
        if self.pres < 0.0 || self.freq < 0.0 || self.rep < 1.0 { return None; }
        if self.temp <= 0.0 { return Some(1); }
        (self.top_k >= 1 && self.top_k as usize <= super::model::HEAD_CERT_TOP).then_some(self.top_k as usize)
    }
}

/// QWEN_SERVE_HEAD_TOPK (default on; "0": off, read per round): rounds whose sequences all have a `head_need` verify / decode with
/// the coarse + exact-rescoring head (Qwen4, QWEN4_HEAD=coarse); outputs are unchanged (certified rows are exact on the consumer's
/// top-k, the others fall back to the exact head).
pub fn serve_head_on() -> bool { std::env::var("QWEN_SERVE_HEAD_TOPK").as_deref() != Ok("0") }

/// One sequence of a coarse-head round: its top-k need and penalties (the certificate's inputs).
#[derive(Clone, Copy)]
pub struct HeadSeq { pub k: usize, pub pres: f32, pub freq: f32, pub rep: f32, pub cnt: *mut i32 }
impl HeadSeq {
    pub fn of(sp: &SampParams, pen: Option<&Pen>) -> Option<HeadSeq> {
        let k = sp.head_need()?;
        Some(HeadSeq { k, pres: sp.pres, freq: sp.freq, rep: sp.rep, cnt: pen.filter(|_| sp.penalized()).map_or(std::ptr::null_mut(), |p| p.ptr()) })
    }
    /// The certificate row (shim/sampling.cu SampRow) of verify row j: drafts = the j tokens before it (device pointer).
    pub fn row_bytes(&self, drafts: *const i64, j: usize) -> [u8; 64] {
        let r = SampRow { temp: 0.0, top_p: 1.0, min_p: 0.0, pres: self.pres, freq: self.freq, rep: self.rep, top_k: self.k as i32, nd: j as i32,
                          key: 0, row: 0, cnt: self.cnt, drafts };
        unsafe { std::mem::transmute::<SampRow, [u8; 64]>(r) }
    }
}

thread_local! {
    /// device SampRow [rows] of the head call being captured (`with_head_rows`)
    static HEAD_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Run `f` (a forward being captured) with the coarse head's certificate rows at device address `rows` (SampRow per logits row).
pub fn with_head_rows<T>(rows: *const u8, f: impl FnOnce() -> T) -> T {
    let old = HEAD_ROWS.with(|c| c.replace(rows as usize));
    let r = f();
    HEAD_ROWS.with(|c| c.set(old));
    r
}
pub fn head_rows() -> Option<*const u8> { HEAD_ROWS.with(|c| { let v = c.get(); (v != 0).then_some(v as *const u8) }) }

/// `ffi::head_coarse` with the penalty-aware certificate rows (`head_rows`).
#[allow(clippy::too_many_arguments)]
pub fn head_coarse_pen(x: &Tensor, m: i64, q: &Tensor, sc: &Tensor, b: &Tensor, c: i64, top: i64, exact: &super::ffi::GemvJob, out: &Tensor,
                       guard: &Tensor, cert: &Tensor, rows: *const u8) {
    extern "C" {
        fn spark_head_coarse_ws_bytes(m: i32, v: i32, c: i32) -> usize;
        fn spark_head_coarse_pen(x: *const std::ffi::c_void, ldx: i64, m: i32, q: *const std::ffi::c_void, sc: *const std::ffi::c_void, b: *const std::ffi::c_void,
                                 v: i32, k: i32, c: i32, top: i32, exact: *const super::ffi::GemvJob, out: *mut std::ffi::c_void, ldo: i64,
                                 ws: *mut std::ffi::c_void, guard: *mut std::ffi::c_void, cert: *mut std::ffi::c_void, rows: *const u8,
                                 st: *mut std::ffi::c_void) -> i32;
    }
    let (v, k) = (q.size()[0], q.size()[1]);
    let ws = Tensor::empty([unsafe { spark_head_coarse_ws_bytes(m as i32, v as i32, c as i32) } as i64], (Kind::Uint8, Device::Cuda(0)));
    assert_eq!(unsafe { spark_head_coarse_pen(x.data_ptr(), x.stride()[0], m as i32, q.data_ptr(), sc.data_ptr(), b.data_ptr(), v as i32, k as i32, c as i32,
                                              top as i32, exact, out.data_ptr(), out.stride()[0], ws.data_ptr(), guard.data_ptr(), cert.data_ptr(), rows,
                                              rs_current_stream()) }, 0, "head_coarse_pen");
}

/// Coarse-head certificate counters (rounds, rows, certified rows, rounds that fell back to the exact head).
pub static HEAD_STATS: std::sync::Mutex<[u64; 4]> = std::sync::Mutex::new([0; 4]);
pub fn head_stats_json() -> Value {
    let s = *HEAD_STATS.lock().unwrap();
    serde_json::json!({"rounds": s[0], "rows": s[1], "certified_rows": s[2], "fallback_rounds": s[3]})
}

/// The eager form of the coupled draft pick with a request's transform (the first chain after a prefill, QWEN_SERVE_GRAPH=0):
/// one row, draft temperature `td` (0: argmax), noise key `key`, chain drafts `prev` (the j before this one).
pub fn draft_pick_x_eager(m: &super::model::Model, lg: &Tensor, td: f32, key: u64, j: usize, prev: &[i64], x: &DraftX) -> Tensor {
    let d = Device::Cuda(0);
    let temps = Tensor::from_slice(&[td]).to_device(d);
    let keys = Tensor::from_slice(&(0..=j).map(|i| if i == j { key as i64 } else { 0 }).collect::<Vec<i64>>()).to_device(d);
    let jc = Tensor::from_slice(&[j as i64]).to_device(d);
    let xb: [u8; DRAFTX_BYTES] = unsafe { std::mem::transmute(*x) };
    let xs = Tensor::from_slice(&xb).to_device(d);
    let chain = (!prev.is_empty()).then(|| Tensor::from_slice(&prev.iter().flat_map(|&t| [t as f64, 0.0]).collect::<Vec<f64>>()).to_device(d));
    m.draft_pick_coupled_x_dev(lg, &temps, &keys, Some(&jc), &xs, chain.as_ref()).0
}
