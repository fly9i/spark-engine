//! `qwen-serve <model_dir> <socket>`: single-GPU serving loop for Qwen3.8 (same newline-JSON protocol as the
//! GLM serve loop, so serve/qwen_server.py reuses the OpenAI front end).
//!   request  {"id","prompt_ids","max_new","stop_token_ids","temperature","seed"[,"top_k","top_p","min_p","presence_penalty",
//!            "frequency_penalty","repetition_penalty"]} | {"cancel":id} | {"id","stats":true}
//!   (sampling fields beyond temperature / seed: sampler.rs; a request without them takes the pre-M4b paths unchanged)
//!   replies  {"id","queued":true} | {"id","delta":[ids]} (each round) | {"id","done":true,"token_ids",...timings}
//! Up to QWEN_SERVE_MAX_SEQS (default 8) sequences are active. Each turn runs one prefill chunk (prefilling sequences in turn)
//! and one speculative round of all decoding sequences together: graph::BatchG per set of stores (singletons captured
//! at start-up, larger sets on first use) runs the batched verify, commit and MTP draft chain; the host syncs once
//! for the verify tokens and once for the next drafts. QWEN_SERVE_GRAPH=0: eager, one sequence at a time.
//! Without an MTP head (QWEN_MTP=0, or none in the checkpoint) every round is a plain batched decode step (verify width 1, no drafts).
//! Stores (QWEN_SERVE_STORES, capacity QWEN_SERVE_CAP tokens) keep their committed history; a prompt that extends a
//! store's history only prefills the suffix (the recurrent GDN state cannot rewind, so only exact prefixes reuse).
use super::graph::{BatchG, Policy};
use std::collections::HashMap;
use super::model::{prefill_macro, Ckpt, Model, Seq};
use super::spec::EOS;
use super::sampler::{Pen, SampParams, Sampler};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;
use crate::rtorch::{Device, Kind, Tensor};

fn env_i64(k: &str, d: i64) -> i64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// A sequence store: its range [base, base + len) of the KV pool (len 0: none), the committed history for prefix reuse.
/// `ckpt`: the prompt checkpoint of its last request (see `prefill_step`), valid while `ckpt.ids` is not empty.
struct Store { seq: Option<Seq>, history: Vec<i64>, pend_h: Option<Tensor>, busy: bool, used: u64, base: i64, len: i64, ckpt: Option<Ckpt> }
impl Store {
    fn seq(&self) -> &Seq { self.seq.as_ref().expect("store without a KV range") }
    fn seq_mut(&mut self) -> &mut Seq { self.seq.as_mut().expect("store without a KV range") }
    fn drop_ckpt(&mut self) { if let Some(c) = self.ckpt.as_mut() { c.ids.clear(); } }
    /// Give up the KV range (and with it the history and the checkpoint).
    fn release(&mut self) { self.seq = None; self.history.clear(); self.pend_h = None; self.len = 0; self.ckpt = None; }
}

/// Positions reserved for the output when a request is admitted: min(max_new, QWEN_SERVE_RESERVE, default 32768). A longer
/// output grows the range while it decodes (`grow`), so a client's max_tokens near the context limit does not take the
/// whole pool (and turn YaRN on) for every request.
fn reserve(max_new: usize) -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    max_new.min(*R.get_or_init(|| env_i64("QWEN_SERVE_RESERVE", 32768).max(256) as usize))
}

/// Prompt checkpoints (QWEN_SERVE_CKPT=0: off) for prompts of at least QWEN_SERVE_CKPT_MIN (default 1024) tokens before the
/// boundary.
fn ckpt_min() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| if std::env::var("QWEN_SERVE_CKPT").as_deref() == Ok("0") { usize::MAX } else { env_i64("QWEN_SERVE_CKPT_MIN", 1024) as usize })
}
const IM_START: i64 = 248045;

/// Give store `s` a range of `need` positions keeping its contents: in place when the positions after its range are free or
/// held by idle stores (which give theirs up), else moved to a free gap (idle stores give theirs up, least recently used
/// first; its rows are copied). The RoPE mode cannot change (the cached keys carry it). False when neither fits beside the
/// busy stores.
#[allow(clippy::too_many_arguments)]
fn grow(m: &Model, pool: &super::model::KvPool, stores: &mut [Store], s: usize, need: i64, total: i64,
        graphs: &mut HashMap<Vec<usize>, BatchG>, graph_use: &mut HashMap<Vec<usize>, u64>) -> bool {
    let (base, len) = (stores[s].base, stores[s].len);
    if len >= need { return true; }
    if len == 0 || super::model::yarn_for(need - 16) != super::model::yarn_for(len - 16) { return false; }
    let overlaps = |st: &Store, b: i64, l: i64| st.len > 0 && st.base < b + l && st.base + st.len > b;
    let blockers: Vec<usize> = (0..stores.len()).filter(|&j| j != s && overlaps(&stores[j], base, need)).collect();
    let (nb, give, copy) = if base + need <= total && blockers.iter().all(|&j| !stores[j].busy) {
        (base, blockers, false)
    } else {
        // moved: a gap beside every other range, its own included (the copy must not overlap)
        let mut idle: Vec<usize> = (0..stores.len()).filter(|&j| j != s && !stores[j].busy && stores[j].len > 0).collect();
        idle.sort_by_key(|&j| stores[j].used);
        let mut give: Vec<usize> = Vec::new();
        let mut gap = find_gap(stores, usize::MAX, total, need);
        while gap.is_none() && !idle.is_empty() {
            give.push(idle.remove(0));
            let saved: Vec<i64> = give.iter().map(|&j| std::mem::replace(&mut stores[j].len, 0)).collect();
            gap = find_gap(stores, usize::MAX, total, need);
            for (&j, l) in give.iter().zip(saved) { stores[j].len = l; }
        }
        let Some(nb) = gap else { return false };
        (nb, give, true)
    };
    crate::rtorch::Cuda::synchronize(0);
    for &j in give.iter().chain([&s]) {
        graphs.retain(|k, _| !k.contains(&j));
        graph_use.retain(|k, _| !k.contains(&j));
    }
    for &j in &give { stores[j].release(); }
    m.reseat(stores[s].seq_mut(), pool, nb, need, copy);
    stores[s].base = nb;
    stores[s].len = need;
    eprintln!("[qwen-serve] store {s} grows to [{nb}, {}) ({need} tokens{}){}", nb + need, if copy { ", moved" } else { "" },
              if give.is_empty() { String::new() } else { format!("; stores {give:?} gave theirs up") });
    true
}

/// KV ranges are handed out in multiples of this many positions.
const GRANULE: i64 = 16384;
/// Pool range a request of `prompt + max_new` tokens needs (16 positions for the MTP draft steps past the end, 16 to spare).
fn range_for(tokens: usize) -> i64 { ((tokens as i64 + 32) + GRANULE - 1) / GRANULE * GRANULE }

/// First gap of `len` positions in the pool beside the ranges of the other stores.
fn find_gap(stores: &[Store], skip: usize, total: i64, len: i64) -> Option<i64> {
    let mut used: Vec<(i64, i64)> = stores.iter().enumerate().filter(|(i, s)| *i != skip && s.len > 0).map(|(_, s)| (s.base, s.len)).collect();
    used.sort_unstable();
    let mut at = 0;
    for (b, l) in used {
        if b - at >= len { return Some(at); }
        at = at.max(b + l);
    }
    (total - at >= len).then_some(at)
}

enum Phase {
    Prefill { done: usize, mtp_pend: Option<(Tensor, i64)>, last: Option<Tensor>, ple_pre: Option<super::model::PlePrefetch> },
    Decode { next: i64, drafts: Vec<i64>, confs: Vec<f64> },
}

struct Active {
    id: Value, store: usize, prompt: Vec<i64>, max_new: usize, stop_ids: Vec<i64>, temp: f32, seed: u64,
    /// all sampling parameters (temp / seed repeated); `pen`: the penalty counts of a request with a penalty
    sp: SampParams, pen: Option<Pen>,
    phase: Phase, out: Vec<i64>, sent: usize, t_queue: Instant, t_start: Instant, prefill_ms: f64, queue_ms: f64,
    hit: usize, rounds: usize, drafted: usize, accepted: usize, cancelled: bool,
    look: super::lookup::Lookup, look_used: bool, look_prop: Option<Vec<i64>>,
    mm: Option<super::vision::MmState>,
    /// the rate rule's online acceptance calibration (graph::Cal)
    cal: super::graph::Cal,
    /// the client connection the request came from (replies go there)
    conn: u64,
}


/// QWEN_DRAFT_COUPLED (default on; 0: off): drafts of a sampled request (temperature T > 0) take the argmax of their
/// logits plus the Gumbel noise the verify adds at the same position, scaled by QWEN_DRAFT_TEMP x T (default 1.0), instead
/// of the plain argmax (eager rounds, and the batch graphs: a second draft-step / catch-up graph replayed in rounds with
/// a sampled sequence, greedy rounds replay the plain ones). The verify and its samples are unchanged (output identical
/// per seed); only which drafts are proposed changes. 2026-10-28, fixed-seed service ABBA: T=1 c1 accepted drafts per
/// round 0.839 -> 0.900, tok/s +0.9..+5.6% (c4 +0.6..+4.7%), T=0 unchanged; QWEN_DRAFT_TEMP=0.7 accepted fewer (0.882).
/// M11 (Qwen4): default scale 0.7 (DS41's draft temperature 0.7 x T): fixed-seed service ABBA x2 (speed.sh, T=0.7, thinking
/// on) C1 prose / structured / code +1.8 / +1.1 / +1.1% (every 0.7 arm above every 1.0 arm), C4 +0.6 / +2.6 / +0.5%;
/// Qwen3.8 keeps 1.0 (its 10-29 reading was -2.2%). Output unchanged per seed either way.
fn coupled_draft_temp(temp: f32) -> Option<f32> {
    if temp <= 0.0 || std::env::var("QWEN_DRAFT_COUPLED").as_deref() == Ok("0") { return None; }
    Some(temp * draft_temp_scale())
}
/// QWEN_DRAFT_TEMP (default 0.7 for Qwen4, 1.0 for Qwen3.8; stats config.spec_policy.draft_temp)
pub fn draft_temp_scale() -> f32 {
    std::env::var("QWEN_DRAFT_TEMP").ok().and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(if super::cfg::get().arch == super::cfg::Arch::Qwen4 { 0.7 } else { 1.0 })
}

fn sample_rows(lg: &Tensor, temp: f32, seed: u64, pos0: i64) -> Vec<i64> {
    if temp <= 0.0 { return Vec::<i64>::try_from(lg.argmax(-1, false).to_device(Device::Cpu)).unwrap(); }
    extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
    let l = lg.to_kind(Kind::Float).contiguous();
    let r = l.size()[0];
    let noise = Tensor::empty_like(&l);
    let temps = vec![temp; r as usize];
    let keys: Vec<u64> = (0..r).map(|i| crate::sampling::key(seed, (pos0 + i) as u64)).collect();
    assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), noise.stride()[0], r as i32, l.size()[1] as i32, 0, temps.as_ptr(), keys.as_ptr()) }, 0);
    Vec::<i64>::try_from((l + noise).argmax(-1, false).to_device(Device::Cpu)).unwrap()
}

pub fn serve(dir: &Path, socket: &Path) {
    let _guard = crate::rtorch::no_grad_guard();
    let max_seqs = env_i64("QWEN_SERVE_MAX_SEQS", 8).clamp(1, 8) as usize;
    let n_stores = env_i64("QWEN_SERVE_STORES", 8).max(max_seqs as i64) as usize;
    // KV pool (QWEN_KV_TOKENS, default 1048576 = the former 8 stores x 131072, the same memory): every store gets an equal
    // share at start-up; a request that needs more takes a larger range (idle stores give theirs up), up to the whole pool
    let total = (env_i64("QWEN_KV_TOKENS", 1 << 20) / GRANULE).max(n_stores as i64) * GRANULE;
    let share = total / GRANULE / n_stores as i64 * GRANULE;
    let cap = total - 32;   // longest request (prompt + new tokens)
    let t0 = Instant::now();
    let m = Model::load(dir);
    let t_pool = Instant::now();
    let pol = Policy::for_model();   // the model's draft-policy defaults (M4c: Qwen4 k 2, kmax 3)
    let k = pol.k;
    // speculative rounds need the MTP head; without it (QWEN_MTP=0 or no head in the checkpoint) plain batched decode
    let spec = m.mtp.is_some();
    let pool = m.new_kv_pool(total);
    let samp = Sampler::new();
    if super::pcache::requested() { super::pcache::init(dir); }
    eprintln!("[qwen-serve] loaded in {:.1}s; KV pool {} tokens ({} stores of {} at start), {} concurrent, drafts {:?}", t0.elapsed().as_secs_f64(),
              total, n_stores, share, max_seqs, pol);
    eprintln!("[qwen-serve] KV pool and sampler set up in {:.2}s", t_pool.elapsed().as_secs_f64());
    eprintln!("[qwen-serve] KV cache {:?}; speculative decoding {} (MTP head {}); draft vocabulary {}", super::model::kv_kind(),
              if spec { "on" } else { "off: plain batched decode" }, if spec { "loaded" } else { "absent (QWEN_MTP=0 or not in the checkpoint)" },
              if m.draft_head.is_some() { super::draft_vocab::resolve(dir, &std::env::var("QWEN_DRAFT_VOCAB").unwrap_or_else(|_| "65536".into())) }
              else { "none (full output head)".into() });
    let mut stores: Vec<Store> = (0..n_stores).map(|i| Store { seq: Some(m.new_seq_in(&pool, i as i64 * share, share)), history: vec![], pend_h: None,
                                                               busy: false, used: 0, base: i as i64 * share, len: share, ckpt: None }).collect();
    // warm-up: one short generation (cuBLAS handles, allocator pools)
    let t_warm = Instant::now();
    {
        let mut st = super::spec::Stats::default();
        let warm = [248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198];
        if spec { let _ = super::spec::generate(&m, stores[0].seq_mut(), &warm, 8, k, &mut st); }
        else { let _ = super::spec::generate_plain(&m, stores[0].seq_mut(), &warm, 8); }
        m.reset(stores[0].seq_mut());
    }
    let (al, rs) = super::graph::cuda_mem();
    eprintln!("[qwen-serve] before graphs: CUDA allocated {:.1} GiB, reserved {:.1} GiB (warm-up {:.2}s)", al as f64 / (1u64 << 30) as f64, rs as f64 / (1u64 << 30) as f64,
              t_warm.elapsed().as_secs_f64());
    let graphs_on = std::env::var("QWEN_SERVE_GRAPH").map_or(true, |v| v != "0");
    let mut batch_graphs: HashMap<Vec<usize>, BatchG> = HashMap::new();
    let mut graph_use: HashMap<Vec<usize>, u64> = HashMap::new();
    if graphs_on {
        let t = Instant::now();
        for (i, st) in stores.iter().enumerate() {
            let p1 = pol.for_batch(1);
            let mut bg = BatchG::capture(&m, &[st.seq()], if spec { p1.cap() } else { 0 });
            if spec { for kk in 1..p1.cap() { bg.prepare(&m, &[st.seq()], kk + 1); } }   // every verify width of a single sequence
            batch_graphs.insert(vec![i], bg);
        }
        let (al, rs) = super::graph::cuda_mem();
        eprintln!("[qwen-serve] captured decode graphs for {} stores in {:.1}s (CUDA allocated {:.1} GiB, reserved {:.1} GiB)",
                  n_stores, t.elapsed().as_secs_f64(), al as f64 / (1u64 << 30) as f64, rs as f64 / (1u64 << 30) as f64);
    }
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind socket");
    eprintln!("[qwen-serve] ready on {}", socket.display());
    // clients: replies go back to the connection each request came from (crate::serve_conns, M10)
    let (conns, rx) = crate::serve_conns::listen(listener);
    let mut queue: VecDeque<(Value, Vec<i64>, usize, Vec<i64>, SampParams, Instant, Vec<super::vision::MmItem>, u64)> = VecDeque::new();
    let mut active: Vec<Active> = Vec::new();
    let mut tick: u64 = 0;
    let mut turn = 0usize;
    loop {
        super::pcache::poll();
        // ---- requests
        loop {
            let (cid, line) = if active.is_empty() && queue.is_empty() {
                match rx.recv() { Ok(l) => l, Err(_) => return }
            } else { match rx.try_recv() { Ok(l) => l, Err(mpsc::TryRecvError::Empty) => break, Err(_) => return } };
            let Some(line) = line else {
                // a client closed: its queued requests go, its running ones are cancelled (stores released at retirement)
                let n_act = active.iter_mut().filter(|a| a.conn == cid && !a.cancelled).map(|a| a.cancelled = true).count();
                let n_q = queue.len();
                queue.retain(|q| q.7 != cid);
                conns.remove(cid);
                if n_act + n_q - queue.len() > 0 { eprintln!("[qwen-serve] client {cid} closed: cancelled {n_act} active, {} queued", n_q - queue.len()); }
                continue;
            };
            let v: Value = match serde_json::from_str(line.trim()) { Ok(v) => v, Err(e) => { conns.send(cid, &json!({"done": true, "error": format!("bad json: {e}")})); continue; } };
            if v.get("shutdown").is_some() { super::pcache::shutdown(10); return; }
            if let Some(c) = v.get("cancel") {
                for a in active.iter_mut() { if &a.id == c { a.cancelled = true; } }
                queue.retain(|q| { if &q.0 == c { conns.send(q.7, &json!({"id": c, "done": true, "cancelled": true, "token_ids": []})); false } else { true } });
                continue;
            }
            if v.get("stats").is_some() {
                // the fields of the front end's /metrics (as GLM's engine reports them); KV in tokens of store ranges
                let held = |busy_only: bool| -> i64 { stores.iter().filter(|s| s.busy || !busy_only).map(|s| s.len).sum() };
                let decoding = active.iter().filter(|a| matches!(a.phase, Phase::Decode { .. })).count();
                conns.send(cid, &json!({"id": v["id"], "stats": {"active": active.len(), "queued": queue.len(), "running": active.len(),
                    "waiting": queue.len(), "decoding": decoding, "max_seqs": max_seqs, "stores": stores.iter().filter(|s| s.len > 0).count(),
                    "max_stores": n_stores, "capacity": cap, "kv_pool_tokens": total, "kv_budget_tokens": total,
                    "kv_allocated_tokens": held(false), "kv_active_tokens": held(true), "batch": graphs_on, "pcache": super::pcache::stats(),
                    "sampling": super::sampler::APPLIED, "config": super::sampler::config_json(&m, dir, graphs_on, &pol),
                    "coarse_head": super::sampler::head_stats_json(),
                    "ple_nvme": m.ple_nvme_stats().map(|(g, r, pg, ns)| json!({"gathers": g, "rows": r, "pages": pg, "io_ms": (ns as f64 / 1e6 * 10.0).round() / 10.0})),
                    "clients": conns.count()}}));
                continue;
            }
            let ids: Vec<i64> = v["prompt_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            let max_new = v["max_new"].as_u64().unwrap_or(256) as usize;
            if ids.is_empty() || max_new == 0 || ids.len().checked_add(reserve(max_new)).map_or(true, |tot| range_for(tot) > total) {
                conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid request: {} prompt tokens + {} new must fit {} tokens", ids.len(), max_new, cap)}));
                continue;
            }
            // images / videos: canvas files and the placeholder runs of the (salted) prompt ids
            let items = match v.get("mm") {
                None => Vec::new(),
                Some(mm) if m.vision.is_none() => { let _ = mm; conns.send(cid, &json!({"id": v["id"], "done": true, "error": "image/video input needs QWEN_VISION=1"})); continue; }
                Some(mm) => match super::vision::parse_items(mm).and_then(|it| super::vision::validate(&ids, m.vocab, &it).map(|_| it)) {
                    Ok(it) => it,
                    Err(e) => { conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid mm request: {e}")})); continue; }
                },
            };
            if items.is_empty() && ids.iter().any(|&t| t >= super::vision::MM_BASE) {
                conns.send(cid, &json!({"id": v["id"], "done": true, "error": "placeholder ids without mm items"}));
                continue;
            }
            let stops: Vec<i64> = v["stop_token_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            let sp = match SampParams::parse(&v) {
                Ok(sp) => sp,
                Err(e) => { conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid request: {e}")})); continue; }
            };
            conns.send(cid, &json!({"id": v["id"], "queued": true}));
            queue.push_back((v["id"].clone(), ids, max_new, stops, sp, Instant::now(), items, cid));
        }
        // ---- admission: longest exact-prefix store whose range fits, else a free store whose range fits and has the same RoPE
        // mode, else a new range for the least recently used free store (other idle stores give up theirs, least recently used
        // first, until a gap fits); a request that does not fit beside the busy stores waits
        super::graph::side_join();   // a retired store's last commit may still run on the side stream
        while active.len() < max_seqs && !queue.is_empty() {
            let need = range_for(queue[0].1.len() + reserve(queue[0].2));
            let mode = super::model::yarn_for(need - 16);
            let free: Vec<usize> = (0..n_stores).filter(|&i| !stores[i].busy).collect();
            // the longest prefix a free store holds: its committed history, or its prompt checkpoint (`via` 1 / 2); a store
            // that holds it but is too small grows when that fits beside the busy stores
            let mut best: Option<(usize, usize, u8)> = None;
            {
                let q = &queue[0].1;
                let pre = |h: &[i64]| !h.is_empty() && h.len() < q.len() && q[..h.len()] == h[..];
                for &i in &free {
                    let st = &stores[i];
                    if st.len == 0 { continue; }
                    if pre(&st.history) && best.map_or(true, |b| st.history.len() > b.1) { best = Some((i, st.history.len(), 1)); }
                    if let Some(c) = &st.ckpt { if pre(&c.ids) && best.map_or(true, |b| c.ids.len() > b.1) { best = Some((i, c.ids.len(), 2)); } }
                }
            }
            if let Some((i, _, _)) = best {
                if !grow(&m, &pool, &mut stores, i, need, total, &mut batch_graphs, &mut graph_use) { best = None; }
            }
            let free: Vec<usize> = (0..n_stores).filter(|&i| !stores[i].busy).collect();
            let pick = best.map(|b| b.0).or_else(|| {
                // with no history to extend, prefer a store whose set with the busy ones has graphs already (each new
                // set of stores needs its own captures), then the least recently used
                let busy: Vec<usize> = (0..n_stores).filter(|&i| stores[i].busy).collect();
                let captured = |i: usize| { let mut k = busy.clone(); k.push(i); k.sort_unstable(); batch_graphs.contains_key(&k) };
                free.iter().copied().filter(|&i| stores[i].len >= need && super::model::yarn_for(stores[i].len - 16) == mode)
                    .min_by_key(|&i| (!captured(i), stores[i].used))
            });
            // no in-memory prefix: the longest cached checkpoint on disk that extends into this prompt (QWEN_PCACHE)
            let disk = (best.is_none() && super::pcache::enabled()).then(|| super::pcache::lookup(&queue[0].1, 0, ckpt_min(), mode, false)).flatten();
            let via = best.map_or(if disk.is_some() { 3 } else { 0 }, |b| b.2);
            let si = match pick {
                Some(i) => i,
                None => {
                    let Some(s) = free.iter().copied().min_by_key(|&i| stores[i].used) else { break };
                    let mut gap = find_gap(&stores, s, total, need);
                    let mut idle: Vec<usize> = free.iter().copied().filter(|&i| i != s && stores[i].len > 0).collect();
                    idle.sort_by_key(|&i| stores[i].used);
                    let mut give: Vec<usize> = Vec::new();
                    while gap.is_none() && !idle.is_empty() {
                        give.push(idle.remove(0));
                        let saved: Vec<i64> = give.iter().map(|&j| std::mem::replace(&mut stores[j].len, 0)).collect();
                        gap = find_gap(&stores, s, total, need);
                        for (&j, l) in give.iter().zip(saved) { stores[j].len = l; }
                    }
                    let Some(base) = gap else { break };
                    crate::rtorch::Cuda::synchronize(0);
                    for &j in give.iter().chain([&s]) { super::pcache::fence(j as u64); }
                    for &j in give.iter().chain([&s]) {
                        batch_graphs.retain(|k, _| !k.contains(&j));
                        graph_use.retain(|k, _| !k.contains(&j));
                        stores[j].release();
                    }
                    let st = &mut stores[s];
                    st.seq = Some(m.new_seq_in(&pool, base, need));
                    st.base = base; st.len = need;
                    eprintln!("[qwen-serve] store {} takes KV range [{}, {}) ({} tokens, {}){}", s, base, base + need, need,
                              if mode == 1 { "YaRN" } else { "native RoPE" },
                              if give.is_empty() { String::new() } else { format!("; stores {:?} gave theirs up", give) });
                    s
                }
            };
            let (id, prompt, max_new, stop_ids, sp, tq, items, conn) = queue.pop_front().unwrap();
            let (temp, seed) = (sp.temp, sp.seed);
            let st = &mut stores[si];
            st.busy = true; tick += 1; st.used = tick;
            let mut hit = 0;
            let mut mtp_pend = None;
            if via == 2 {
                // back to the prompt checkpoint: positions from there on are rewritten
                let c = st.ckpt.take().unwrap();
                let h = m.ckpt_restore(st.seq_mut(), &c);
                hit = c.ids.len();
                mtp_pend = Some((h, hit as i64 - 1));
                st.history = c.ids.clone();
                st.pend_h = None;
                st.ckpt = Some(c);
            } else if via == 1 && !st.history.is_empty() && st.history.len() < prompt.len() && prompt[..st.history.len()] == st.history[..] {
                hit = st.history.len();
                mtp_pend = st.pend_h.take().map(|h| (h, st.history.len() as i64 - 1));
            } else if via == 3 {
                // make sure no pending write is still reading this store's old checkpoint before we overwrite its state
                super::pcache::fence(si as u64);
                match disk.and_then(|(idx, _)| super::pcache::restore(idx, &prompt, Device::Cuda(0))) {
                    Some((ids, t, qsa)) if m.pcache_qsa_restore(st.seq_mut(), ids.len() as i64, &qsa) => {
                        let c = Ckpt::from_parts(ids, t);
                        let h = m.ckpt_restore(st.seq_mut(), &c);
                        hit = c.ids.len();
                        mtp_pend = Some((h, hit as i64 - 1));
                        st.history = c.ids.clone();
                        st.pend_h = None;
                        st.ckpt = Some(c);
                    }
                    _ => { m.reset(st.seq_mut()); st.history.clear(); st.pend_h = None; st.drop_ckpt(); }
                }
            } else {
                m.reset(st.seq_mut());
                st.history.clear();
                st.pend_h = None;
                st.drop_ckpt();
            }
            // mRoPE positions of the whole prompt (text only: none, the position is the token index)
            let (rp, delta) = if items.is_empty() { (Vec::new(), 0) } else { super::vision::rope_positions(prompt.len(), &items) };
            m.set_mrope(st.seq(), &rp, delta);
            let mm = (!items.is_empty()).then(|| super::vision::MmState::new(items));
            let pen = sp.penalized().then(|| Pen::new(m.vocab, &prompt, sp.rep != 1.0));
            active.push(Active { id, store: si, prompt, max_new, stop_ids, temp, seed, sp, pen, phase: Phase::Prefill { done: hit, mtp_pend, last: None, ple_pre: None },
                                 out: vec![], sent: 0, t_queue: tq, t_start: Instant::now(), prefill_ms: 0.0, queue_ms: tq.elapsed().as_secs_f64() * 1e3,
                                 hit, rounds: 0, drafted: 0, accepted: 0, cancelled: false, look: Default::default(), look_used: false, look_prop: None, mm,
                                 cal: super::graph::Cal::new(temp > 0.0), conn });
        }
        if active.is_empty() { continue; }
        // ---- one prefill chunk (prefilling sequences in turn)
        let pre: Vec<usize> = (0..active.len()).filter(|&i| matches!(active[i].phase, Phase::Prefill { .. }) && !active[i].cancelled).collect();
        if !pre.is_empty() {
            turn = (turn + 1) % pre.len();
            let a = &mut active[pre[turn]];
            super::graph::side_join();
            prefill_step(&m, &pol, &samp, a, &mut stores[a.store]);
            if a.out.len() > a.sent {   // first token out before the next decode round
                conns.send(a.conn, &json!({"id": a.id, "delta": &a.out[a.sent..]}));
                a.sent = a.out.len();
            }
        }
        // ---- a decoding sequence about to pass its range grows it; one that cannot ends here (finish "length")
        for i in 0..active.len() {
            if !matches!(active[i].phase, Phase::Decode { .. }) || active[i].cancelled { continue; }
            let si = active[i].store;
            if stores[si].seq().pos + 64 <= stores[si].seq().cap { continue; }
            let want = stores[si].len + GRANULE;
            if !grow(&m, &pool, &mut stores, si, want, total, &mut batch_graphs, &mut graph_use) {
                eprintln!("[qwen-serve] store {si} cannot grow past {} positions: output ends at {} tokens", stores[si].len, active[i].out.len());
                active[i].max_new = active[i].out.len();
            }
        }
        // ---- one speculative round of every decoding sequence
        let dec: Vec<usize> = (0..active.len()).filter(|&i| matches!(active[i].phase, Phase::Decode { .. }) && !active[i].cancelled
                                                              && active[i].out.len() < active[i].max_new).collect();
        if !dec.is_empty() {
            if graphs_on {
                tick += 1;
                let mut key: Vec<usize> = dec.iter().map(|&i| active[i].store).collect();
                key.sort_unstable();
                graph_use.insert(key.clone(), tick);
                decode_batch(&m, &pol, &samp, &mut active, &dec, &mut stores, &mut batch_graphs);
                evict_graphs(&mut batch_graphs, &graph_use, &key);
            }
            else { for &i in &dec { let a = &mut active[i]; decode_one(&m, &pol, &samp, a, &mut stores[a.store]); } }
        }
        // ---- deltas, stop conditions, retirement
        let mut i = 0;
        while i < active.len() {
            let a = &mut active[i];
            let mut finished = a.cancelled;
            if let Some(e) = a.out.iter().position(|t| EOS.contains(t) || a.stop_ids.contains(t)) { a.out.truncate(e + 1); finished = true; }
            if a.out.len() >= a.max_new { a.out.truncate(a.max_new); finished = true; }
            if a.out.len() > a.sent {
                conns.send(a.conn, &json!({"id": a.id, "delta": &a.out[a.sent..]}));
                a.sent = a.out.len();
            }
            if !finished { i += 1; continue; }
            let a = active.remove(i);
            let st = &mut stores[a.store];
            st.busy = false;
            m.gdn_flush(st.seq());   // a fused commit's last rows into the GDN states (the store's history may be reused)
            // committed history = prompt + generated tokens except the last (not yet run through the target)
            let committed = st.seq().pos as usize;
            let mut hist = a.prompt.clone();
            hist.extend_from_slice(&a.out);
            hist.truncate(committed);
            st.history = if a.cancelled || matches!(a.phase, Phase::Prefill { .. }) || hist.len() != committed { vec![] } else { hist };
            if st.history.is_empty() { st.pend_h = None; }
            let total = a.t_queue.elapsed().as_secs_f64() * 1e3;
            conns.send(a.conn, &json!({"id": a.id, "done": true, "token_ids": a.out, "cancelled": a.cancelled,
                "queue_ms": a.queue_ms, "prefill_ms": a.prefill_ms, "decode_ms": total - a.queue_ms - a.prefill_ms, "total_ms": total,
                "prefix_hit_tokens": a.hit, "rounds": a.rounds, "accepted_drafts": a.accepted, "drafted_tokens": a.drafted,
                "mm_encode_ms": a.mm.as_ref().map(|x| x.encode_ms), "mm_encoded_tokens": a.mm.as_ref().map(|x| x.encoded_tokens)}));
        }
    }
}

/// One prefill chunk of `a` (target + MTP catch-up); the last chunk samples the first token and the first drafts.
fn prefill_step(m: &Model, pol: &Policy, samp: &Sampler, a: &mut Active, st: &mut Store) {
    let Phase::Prefill { done, mtp_pend, last, ple_pre } = &mut a.phase else { return };
    let mc = prefill_macro() as usize;
    let mut end = (*done + mc).min(a.prompt.len());
    // Prompt checkpoint at the start of the last message header (the final <|im_start|>): the next turn of a conversation
    // repeats everything before it, while what follows (this reply as the template renders it back: thinking dropped or
    // re-spaced, tool calls re-serialized) rarely matches the generated tokens, and the recurrent state cannot rewind.
    let b = a.prompt.iter().rposition(|&t| t == IM_START).unwrap_or(0);
    let at_ckpt = b >= ckpt_min() && *done < b && b <= end;
    if at_ckpt { end = b; }
    // prefetch next macro-chunk's PLE NVMe rows in the background while GPU executes this chunk.
    let cur_pre = ple_pre.take();
    if end < a.prompt.len() && m.ple_nvme() {
        let mut nend = (end + mc).min(a.prompt.len());
        if b >= ckpt_min() && end < b && b <= nend { nend = b; }
        *ple_pre = m.ple_prefetch(&a.prompt, end, nend - end);
    }
    let c = a.prompt[*done..end].to_vec();
    let p0 = st.seq().pos;
    let n = c.len() as i64;
    let vrows = match (&mut a.mm, &m.vision) { (Some(mm), Some(v)) => mm.chunk_rows(v, *done, end), _ => None };
    let (lg, x) = m.prefill_lm_mm_pre(st.seq_mut(), &c, vrows, cur_pre);
    // MTP catch-up for this chunk (the pending row from the previous chunk / store gets c[0])
    let mut hs = Vec::new();
    let mut ids = Vec::new();
    let mut start = p0;
    if let Some((h, pos)) = mtp_pend.take() { hs.push(h); ids.push(c[0]); start = pos; }
    if n > 1 { hs.push(x.narrow(0, 0, n - 1)); ids.extend_from_slice(&c[1..]); }
    let cut = a.hit as i64 + m.mtp_tail_from(a.prompt.len() - a.hit);
    if m.mtp.is_some() { super::spec::mtp_catch_up(m, st.seq_mut(), hs, ids, start, cut); }
    *mtp_pend = Some((x.narrow(0, n - 1, 1).contiguous(), p0 + n - 1));
    *last = Some(lg);
    *done = end;
    if at_ckpt {
        if super::pcache::enabled() { super::pcache::fence(a.store as u64); }
        let mut c = st.ckpt.take(); m.ckpt_save(st.seq(), &mtp_pend.as_ref().unwrap().0, &mut c);
        if let Some(cp) = &c {
            if super::pcache::enabled() {
                let qsa = m.pcache_qsa_slices(st.seq(), cp.ids.len() as i64);
                super::pcache::save(&cp.ids, cp.tensors(), &qsa, super::model::Model::yarn_mode(st.seq()), a.store as u64);
            }
        }
        st.ckpt = c;
    }
    if end == a.prompt.len() {
        let next = if a.sp.plain() { sample_rows(last.as_ref().unwrap(), a.temp, a.seed, st.seq().pos)[0] }
                   else { samp.sample(last.as_ref().unwrap(), &[super::sampler::Row { row: 0, sp: &a.sp, pos: st.seq().pos, pen: a.pen.as_ref(), drafts: &[] }])[0] };
        if let Some(p) = &a.pen { p.add(&[next]); }
        let (drafts, confs) = if m.mtp.is_some() {
            let (h, pos) = mtp_pend.take().unwrap();
            let (lg_d, mul) = m.mtp_run(st.seq_mut(), &h, &[next], pos, true);
            draft_chain(m, st.seq_mut(), &lg_d, &mul, &pol.first(), a.temp, a.seed, super::sampler::DraftX::of(&a.sp, a.pen.as_ref()))
        } else { *mtp_pend = None; (vec![], vec![]) };
        a.prefill_ms = a.t_start.elapsed().as_secs_f64() * 1e3;
        a.out.push(next);
        a.phase = Phase::Decode { next, drafts, confs };
    }
}

/// Eager drafts d1..: d1 from the catch-up logits `lg`, then MTP steps from its last stack at seq.pos.. while the
/// policy asks for more; returns (drafts, confidences).
fn draft_chain(m: &Model, seq: &mut Seq, lg: &Tensor, mul: &Tensor, pol: &Policy, temp: f32, seed: u64, x: super::sampler::DraftX) -> (Vec<i64>, Vec<f64>) {
    let p = seq.pos;
    // M4c: a request with sampling fields drafts with its transform too (as the coupled graphs do; QWEN_DRAFT_XFORM)
    let xf = x.active() && super::sampler::draft_xform_on() && super::graph::coupled_on();
    // draft j guesses the token the verify samples with key (seed, p + 1 + j)
    let pick_at = |lg: &Tensor, j: usize, prev: &[i64]| {
        let (t, c) = m.draft_pick(lg);
        let key = crate::sampling::key(seed, (p + 1 + j as i64) as u64);
        let t = if xf { super::sampler::draft_pick_x_eager(m, lg, coupled_draft_temp(temp).unwrap_or(0.0), key, j, prev, &x) }
                else { match coupled_draft_temp(temp) { Some(td) => m.draft_pick_coupled(lg, td, key), None => t } };
        (t.int64_value(&[0]), super::graph::Policy::cal(c.double_value(&[0])))
    };
    let (t, c) = pick_at(lg, 0, &[]);
    let (mut d, mut cf) = (vec![t], vec![c]);
    let mut multi = mul.narrow(0, mul.size()[0] - 1, 1).contiguous();
    while pol.more(&[cf.clone()]) {
        let j = d.len();
        let (l2, m2) = m.mtp_run(seq, &multi, &[d[j - 1]], p + j as i64 - 1, true);
        let (t, c) = pick_at(&l2, j, &d);
        d.push(t); cf.push(c);
        multi = m2;
    }
    (d, cf)
}

/// After the verify: accept against the target tokens g (at most kk drafts), extend the output; returns the
/// accepted draft count.
fn accept(a: &mut Active, d: &[i64], kk: usize, g: &[i64]) -> usize {
    let mut acc = 0;
    while acc < kk && g[acc] == d[acc] { acc += 1; }
    let bonus = g[acc];
    spec_trace(a, d, kk, g, acc);
    a.rounds += 1; a.drafted += kk; a.accepted += acc;
    let n0 = a.out.len();
    a.out.extend_from_slice(&d[..acc]);
    a.out.push(bonus);
    // the penalty counts follow the output (stream-ordered before the next rows are sampled)
    if let Some(p) = &a.pen { p.add(&a.out[n0..]); }
    if let Phase::Decode { next, .. } = &mut a.phase { *next = bonus; }
    acc
}

/// QWEN_SPEC_TRACE=<file> (diagnostic, read once; M7): one JSON line per verified round and sequence (request id, output length
/// before the round, the verified drafts, the target tokens of the rows, accepted count) for comparisons with the reference.
fn spec_trace(a: &Active, d: &[i64], kk: usize, g: &[i64], acc: usize) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(f) = F.get_or_init(|| std::env::var("QWEN_SPEC_TRACE").ok().filter(|v| !v.is_empty())
        .map(|p| std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(p).expect("QWEN_SPEC_TRACE")))) else { return };
    use std::io::Write;
    let line = serde_json::json!({"id": a.id, "t": a.temp, "n": a.out.len(), "d": &d[..kk], "g": &g[..(kk + 1).min(g.len())], "acc": acc});
    let _ = writeln!(f.lock().unwrap(), "{line}");
}

/// Drafts that may still be accepted (the output must not pass max_new); none without drafts.
fn kk_of(k: usize, a: &Active) -> usize { if k == 0 { 0 } else { k.min(a.max_new.saturating_sub(a.out.len())).max(1) } }

/// One eager speculative round of one sequence.
fn decode_one(m: &Model, pol: &Policy, samp: &Sampler, a: &mut Active, st: &mut Store) {
    let p = st.seq().pos;
    let Phase::Decode { next, drafts, confs } = &a.phase else { unreachable!() };
    let d = drafts[..pol.verify_len(confs).min(drafts.len())].to_vec();
    let kk = kk_of(d.len(), a);
    let mut rows = vec![*next];
    rows.extend_from_slice(&d);
    let (lg, x) = m.run(st.seq_mut(), &rows, false, false);
    let g = if a.sp.plain() { sample_rows(&lg, a.temp, a.seed, p + 1) }
            else { samp.sample(&lg, &Sampler::verify_rows(0, rows.len(), &a.sp, p + 1, a.pen.as_ref(), &d)) };
    let cf = confs.clone();
    let acc = accept(a, &d, kk, &g);
    if !a.look_used { a.cal.observe(&cf, kk, acc); }
    m.commit(st.seq_mut(), acc as i64 + 1);
    let mut ids = d[..acc].to_vec();
    ids.push(g[acc]);
    let (nd, nc) = if m.mtp.is_some() {
        let (l3, m3) = m.mtp_run(st.seq_mut(), &x.narrow(0, 0, acc as i64 + 1).contiguous(), &ids, p, true);
        draft_chain(m, st.seq_mut(), &l3, &m3, pol, a.temp, a.seed, super::sampler::DraftX::of(&a.sp, a.pen.as_ref()))
    } else { (vec![], vec![]) };
    if let Phase::Decode { drafts, confs, .. } = &mut a.phase { *drafts = nd; *confs = nc; }
    st.pend_h = Some(x.narrow(0, acc as i64, 1).copy());
}

/// One speculative round of the decoding sequences: batched verify (width = the longest verify length of the
/// policy among them, plus the next token), accept, commit and MTP chain (graphs). All-greedy rounds accept on the
/// device and synchronize once before the draft steps; rounds with a sampling sequence accept on the host.
fn decode_batch(m: &Model, pol: &Policy, samp: &Sampler, active: &mut [Active], dec: &[usize], stores: &mut [Store], graphs: &mut HashMap<Vec<usize>, BatchG>) {
    let mut clk = Clock::new();
    let t_round = Instant::now();
    let mut pol = pol.for_batch(dec.len());
    let sampled = !dec.iter().all(|&i| active[i].temp <= 0.0);
    // the static round-time model of this round's kind (the online model's prior)
    let prior = { let mut p = pol; if !sampled { p.greedy_cost(dec.len()); } p.rate };
    if !sampled { if Policy::rate_sampled_only() { pol.rate = None; } else { pol.greedy_cost(dec.len()); } }
    let online = super::graph::cost_online_on();
    if online && pol.rate.is_some() {
        if let Some(c) = super::graph::cost_get(dec.len(), sampled) { pol.rate = Some(c); }
    }
    let pol = &pol;
    let mut order = dec.to_vec();
    order.sort_by_key(|&i| active[i].store);
    let key: Vec<usize> = order.iter().map(|&i| active[i].store).collect();
    // (sequences that just joined bring chains of other lengths: the width stays within the shortest)
    let dr = |i: usize| { let Phase::Decode { drafts, confs, .. } = &active[i].phase else { unreachable!() }; (drafts.len(), confs) };
    let chain = order.iter().map(|&i| dr(i).0).min().unwrap();
    // per-sequence widths (QWEN_SPEC_RAGGED): the batch verifies the widest, the others' extra rows are padding
    let ws: Option<Vec<usize>> = (pol.ragged && chain > 0).then(|| {
        let accs: Vec<Vec<f64>> = order.iter().map(|&i| if pol.rate.is_some() { active[i].cal.ests(dr(i).1) } else { dr(i).1.clone() }).collect();
        pol.ragged_widths(&accs.iter().map(|e| e.as_slice()).collect::<Vec<_>>()).into_iter().map(|w| w.min(chain).max(1)).collect()
    });
    // (no drafts without the MTP head: verify width 1, a plain decode step)
    let kv = if chain == 0 { 0 }
             else if let Some(ws) = &ws { *ws.iter().max().unwrap() }
             else if pol.rate.is_some() {
                 let ests: Vec<Vec<f64>> = order.iter().map(|&i| active[i].cal.ests(dr(i).1)).collect();
                 pol.rate_width(&ests.iter().map(|e| e.as_slice()).collect::<Vec<_>>())
             }
             else { pol.width(&order.iter().map(|&i| kk_of(pol.verify_len(dr(i).1), &active[i])).collect::<Vec<_>>()) }
        .min(chain);
    let r1 = kv + 1;
    let rows: Vec<Vec<i64>> = order.iter().map(|&i| {
        let Phase::Decode { next, drafts, .. } = &active[i].phase else { unreachable!() };
        let mut r = vec![*next];
        r.extend_from_slice(&drafts[..kv]);
        r
    }).collect();
    let kks: Vec<usize> = order.iter().enumerate().map(|(g, &i)| kk_of(ws.as_ref().map_or(kv, |w| w[g]), &active[i])).collect();
    let ps: Vec<i64> = key.iter().map(|&s| stores[s].seq().pos).collect();
    let fresh = !graphs.contains_key(&key);
    if fresh {
        let t = Instant::now();
        let seqs: Vec<&Seq> = key.iter().map(|&s| stores[s].seq()).collect();
        graphs.insert(key.clone(), BatchG::capture(m, &seqs, if m.mtp.is_some() { pol.cap() } else { 0 }));
        eprintln!("[qwen-serve] captured batch graph for stores {:?} in {:.0} ms", key, t.elapsed().as_secs_f64() * 1e3);
    }
    let bg = graphs.get_mut(&key).unwrap();
    // M4c: every sequence a top-k consumer (greedy, or top_k <= 20 with logit-lowering penalties): the coarse output head
    let head = (super::sampler::serve_head_on() && m.coarse_head()).then(|| order.iter()
        .map(|&i| super::sampler::HeadSeq::of(&active[i].sp, active[i].pen.as_ref())).collect::<Option<Vec<_>>>()).flatten();
    bg.set_head(head);
    let held0 = bg.rows_held();
    // all-greedy rounds of requests without new sampling fields: the device-side round (unchanged); a greedy request with a
    // penalty takes the host path below like a sampled one
    let greedy = order.iter().all(|&i| active[i].sp.plain_greedy());
    // coupled draft steps: a greedy round drafts by plain argmax (zero temperatures); a sampled one gets its keys below
    if greedy && bg.coupled() { bg.set_draft_keys(&vec![0.0; order.len()], &[]); }
    let (gs, x) = {
        let seqs: Vec<&Seq> = key.iter().map(|&s| stores[s].seq()).collect();
        if greedy { bg.round_greedy(m, &seqs, &rows, &kks) } else {
            let (lg, x) = bg.verify(m, &seqs, &rows, &kks);
            // the target argmax only when a plain greedy request is in the round (a device sync otherwise saved)
            let am = if order.iter().any(|&i| active[i].sp.plain_greedy()) { Vec::<i64>::try_from(lg.argmax(-1, false).to_device(Device::Cpu)).unwrap() }
                     else { vec![] };
            let mut gs: Vec<Vec<i64>> = order.iter().enumerate().map(|(g, &i)| {
                let a = &active[i];
                if !a.sp.plain() { vec![] }
                else if a.temp <= 0.0 { am[g * r1..(g + 1) * r1].to_vec() }
                else { sample_rows(&lg.narrow(0, (g * r1) as i64, r1 as i64), a.temp, a.seed, ps[g] + 1) }
            }).collect();
            // the requests with sampling fields: all their rows in one sampler call (row j counts the drafts before it)
            let ext: Vec<usize> = (0..order.len()).filter(|&g| !active[order[g]].sp.plain()).collect();
            if !ext.is_empty() {
                let reqs: Vec<super::sampler::Row> = ext.iter().flat_map(|&g| {
                    let a = &active[order[g]];
                    Sampler::verify_rows((g * r1) as i64, r1, &a.sp, ps[g] + 1, a.pen.as_ref(), &rows[g][1..])
                }).collect();
                let t = samp.sample(&lg, &reqs);
                for (n, &g) in ext.iter().enumerate() { gs[g] = t[n * r1..(n + 1) * r1].to_vec(); }
            }
            (gs, x)
        }
    };
    if bg.head_on() { head_stats(m, order.len() * r1); }
    let mut ns = Vec::new();
    let mut cids = Vec::new();
    for (g, &i) in order.iter().enumerate() {
        let Phase::Decode { confs: cf, .. } = &active[i].phase else { unreachable!() };
        let cf = cf.clone();
        let acc = accept(&mut active[i], &rows[g][1..], kks[g], &gs[g]);
        if !active[i].look_used { active[i].cal.observe(&cf, kks[g], acc); }
        let lu = active[i].look_used;
        active[i].look.record(lu, acc + 1);
        if let Some(p) = active[i].look_prop.take() {
            let truth: Vec<i64> = rows[g][1..=acc].iter().copied().chain([gs[g][acc]]).collect();
            active[i].look.observe_shadow(&p, &truth);
        }
        ns.push(acc + 1);
        // catch-up tokens: row i reads the token at position p + i + 1 (accepted drafts, then the bonus)
        cids.push((0..r1).map(|i| if i < acc { rows[g][i + 1] } else if i == acc { gs[g][acc] } else { rows[g][(i + 1).min(kv)] }).collect::<Vec<_>>());
    }
    clk.lap(1, dec.len());
    if !greedy {
        if bg.coupled() {
            // draft j of sequence g guesses the token sampled with key (seed, p' + 1 + j), p' its position after the commit
            let temps: Vec<f32> = order.iter().map(|&i| coupled_draft_temp(active[i].temp).unwrap_or(0.0)).collect();
            let keys: Vec<Vec<u64>> = order.iter().enumerate().map(|(g, &i)| (0..pol.cap())
                .map(|j| crate::sampling::key(active[i].seed, (ps[g] + ns[g] as i64 + 1 + j as i64) as u64)).collect()).collect();
            bg.set_draft_keys(&temps, &keys);
            // M4b: the draft picks see the requests' penalties / top-k too
            bg.set_draft_x(&order.iter().map(|&i| super::sampler::DraftX::of(&active[i].sp, active[i].pen.as_ref())).collect::<Vec<_>>());
        }
        bg.commit_host(r1, &cids, &ps, &ns);
    }
    clk.lap(2, dec.len());
    for (g, &s) in key.iter().enumerate() {
        let st = &mut stores[s];
        st.seq_mut().ids.extend_from_slice(&rows[g][..ns[g]]);
        st.seq_mut().pos += ns[g] as i64;
        // the verify buffers are reused by the next round: keep an owned copy of the history's last stack
        st.pend_h = Some(x.narrow(0, (g * r1 + ns[g] - 1) as i64, 1).copy());
    }
    // prompt-lookup proposals continuing after each sequence's new next token
    let looks: Vec<Option<(Vec<i64>, f64)>> = order.iter().enumerate().map(|(g, &i)| {
        if !super::lookup::enabled() { return None; }
        let a = &mut active[i];
        let Phase::Decode { next, .. } = &a.phase else { unreachable!() };
        let p = a.look.propose(&stores[key[g]].seq().ids, *next, pol.cap());
        a.look_prop = p.as_ref().map(|(v, _)| v.clone());
        p.filter(|_| a.look.usable())
    }).collect();
    let cals: Vec<super::graph::Cal> = order.iter().map(|&i| active[i].cal).collect();
    let (next, used) = if m.mtp.is_some() { bg.drafts(pol, &looks, &cals) } else { (vec![(vec![], vec![]); order.len()], vec![false; order.len()]) };
    for (g, &i) in order.iter().enumerate() {
        if let Phase::Decode { drafts, confs, .. } = &mut active[i].phase { (*drafts, *confs) = next[g].clone(); }
        active[i].look_used = used[g];
    }
    clk.lap(3, dec.len());
    // the measured round (verify .. drafts; synchronized by the last draft step) into the online round-time model
    if online && m.mtp.is_some() && dec.len() > 1 && !fresh && held0 == bg_rows_after(graphs, &key) {
        if let Some(prior) = prior {
            let steps = next.iter().zip(&used).filter(|(_, u)| !**u).map(|(d, _)| d.0.len()).max().unwrap_or(1).saturating_sub(1);
            super::graph::cost_observe(dec.len(), sampled, prior, kv, steps, t_round.elapsed().as_secs_f64() * 1e3);
        }
    }
}

/// Coarse-head certificates of the last verify (`rows` rows): counters, printed every 1000 coarse rounds (QWEN_HEAD_LOG=0: never).
fn head_stats(m: &Model, rows: usize) {
    let Some(c) = m.head_cert() else { return };
    let ok: i64 = c.narrow(0, 0, rows as i64).sum(Kind::Int64).int64_value(&[]);
    let mut s = super::sampler::HEAD_STATS.lock().unwrap();
    s[0] += 1; s[1] += rows as u64; s[2] += ok as u64; s[3] += (ok < rows as i64) as u64;
    if s[0] % 1000 == 0 && std::env::var("QWEN_HEAD_LOG").as_deref() != Ok("0") {
        eprintln!("[qwen-serve] coarse head: {} rounds, {} rows, certified {:.4}, fallback rounds {}", s[0], s[1], s[2] as f64 / s[1].max(1) as f64, s[3]);
    }
}

/// Rows held by the batch graphs of `key` (a change during a round means a capture happened in it).
fn bg_rows_after(graphs: &HashMap<Vec<usize>, BatchG>, key: &[usize]) -> i64 { graphs.get(key).map_or(-1, |g| g.rows_held()) }

/// Keep the graphs of several stores within QWEN_SERVE_GRAPH_MB (default 3000; ~5 MB per captured verify row):
/// drop the least recently used sets (single stores are kept).
fn evict_graphs(graphs: &mut HashMap<Vec<usize>, BatchG>, used: &HashMap<Vec<usize>, u64>, current: &[usize]) {
    let budget = env_i64("QWEN_SERVE_GRAPH_MB", 3000) * 1_000_000;
    let held = |g: &HashMap<Vec<usize>, BatchG>| g.iter().filter(|(k, _)| k.len() > 1).map(|(_, b)| b.rows_held() * 5_000_000).sum::<i64>();
    while held(graphs) > budget {
        let Some(k) = graphs.keys().filter(|k| k.len() > 1 && k.as_slice() != current).min_by_key(|k| used.get(*k).copied().unwrap_or(0)).cloned() else { break };
        crate::rtorch::Cuda::synchronize(0);
        graphs.remove(&k);
        eprintln!("[qwen-serve] dropped batch graphs of stores {:?}", k);
    }
}

/// QWEN_SERVE_TIMING=1: synchronized phase times of batched rounds (drafts, verify, commit, catch-up) per batch size,
/// printed every 100 rounds of a size.
struct Clock { on: bool, t: Instant }
thread_local! { static ACC: std::cell::RefCell<[[f64; 5]; 9]> = const { std::cell::RefCell::new([[0.0; 5]; 9]) }; }
impl Clock {
    fn new() -> Self {
        let on = std::env::var("QWEN_SERVE_TIMING").is_ok();
        if on { crate::rtorch::Cuda::synchronize(0); }
        Clock { on, t: Instant::now() }
    }
    fn lap(&mut self, phase: usize, n: usize) {
        if !self.on { return; }
        crate::rtorch::Cuda::synchronize(0);
        let ms = self.t.elapsed().as_secs_f64() * 1e3;
        self.t = Instant::now();
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            a[n][phase] += ms;
            if phase == 3 {
                a[n][4] += 1.0;
                if a[n][4] >= 100.0 {
                    let r = a[n][4];
                    eprintln!("[qwen-serve] batch {} per round ms: verify (greedy: + accept, commit, catch-up) {:.2} host commit {:.2} draft steps {:.2}",
                              n, a[n][1] / r, a[n][2] / r, a[n][3] / r);
                    a[n] = [0.0; 5];
                }
            }
        });
    }
}
