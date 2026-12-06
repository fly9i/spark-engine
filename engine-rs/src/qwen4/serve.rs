//! `qwen4-serve <model_dir> <socket>`: single-GPU serving loop for Qwen4-35B-A3B (the newline-JSON protocol of the GLM
//! serve loop, so serve/qwen4_server.py reuses the OpenAI front end).
//!   request  {"id","prompt_ids","max_new","stop_token_ids","temperature","top_p","top_k","seed"} | {"cancel":id} | {"id","stats":true}
//!   replies  {"id","queued":true} | {"id","delta":[ids]} (each round) | {"id","done":true,"token_ids",...timings} | {"id","done":true,"error"}
//! One sequence at a time: requests queue and run in arrival order, each decoding with the CUDA-graph DFlash2 speculative
//! round (QWEN4_DFLASH_K drafts) and exact temperature / top_k / top_p sampling (spec.rs). The prompt is prefilled in
//! pieces of PIECE_TOKENS with the request lines drained in between, so cancel / stats / shutdown are answered within about
//! two seconds of a long prefill.
//! Stores (QWEN4_SERVE_STORES, 1..4, QWEN4_KV_TOKENS / stores positions each) keep their committed history and a prompt
//! checkpoint at the prompt's last <|im_start|> (QWEN4_SERVE_CKPT=0: off; prompts with at least QWEN4_SERVE_CKPT_MIN,
//! default 256, tokens before it), so the next turn of a multi-turn agent only prefills what is new (the recurrent GDN
//! state cannot rewind, so only exact prefixes reuse). A prompt no store holds a prefix of takes the least recently used.
use super::dflash::{DFlash, DfState, DF_WIN};
use super::graph::Q4Decoder;
use super::model::{prefill_macro, LayerState, Model, Seq, EOS, IM_END, IM_START, WARM_PROMPT};
use super::spec::{self, SampleParams};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use tch::{Device, Tensor};

/// Prompt tokens prefilled between two drains of the request lines (rounded to whole QWEN4_PREFILL_MACRO chunks, so a
/// pieced prefill runs the same chunks as one call): ~2 s at ~4500 tok/s.
const PIECE_TOKENS: i64 = 8192;

fn env_i64(k: &str, d: i64) -> i64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Snapshot of recurrent / non-KV states at a prompt boundary (`<|im_start|>`) for O(1) prefix reuse.
struct Ckpt {
    ids: Vec<i64>,
    gdn_s: Vec<Tensor>,
    gdn_conv: Vec<Tensor>,
    qsa_ring: Vec<Tensor>,
    ple_win: Tensor,
    df_st: Option<DfState>,
}

impl Ckpt {
    fn capture(seq: &Seq, df_st: Option<&DfState>) -> Self {
        let mut gdn_s = Vec::new();
        let mut gdn_conv = Vec::new();
        let mut qsa_ring = Vec::new();
        for st in &seq.states {
            match st {
                LayerState::Gdn { s, conv } => { gdn_s.push(s.copy()); gdn_conv.push(conv.copy()); }
                LayerState::Qsa { ring, .. } => { qsa_ring.push(ring.copy()); }
            }
        }
        let df_copy = df_st.map(|d| { let c = DfState::new(); c.copy_from(d); c });
        Ckpt { ids: seq.tokens.clone(), gdn_s, gdn_conv, qsa_ring, ple_win: seq.ple_win.copy(), df_st: df_copy }
    }

    fn restore(&self, seq: &mut Seq, df_st: Option<&DfState>) {
        let (mut gi, mut qi) = (0usize, 0usize);
        for st in &mut seq.states {
            match st {
                LayerState::Gdn { s, conv } => {
                    s.copy_(&self.gdn_s[gi]);
                    conv.copy_(&self.gdn_conv[gi]);
                    gi += 1;
                }
                LayerState::Qsa { ring, .. } => {
                    ring.copy_(&self.qsa_ring[qi]);
                    qi += 1;
                }
            }
        }
        seq.ple_win.copy_(&self.ple_win);
        seq.pos = self.ids.len() as i64;
        seq.tokens = self.ids.clone();
        if let (Some(dst), Some(src)) = (df_st, &self.df_st) {
            dst.copy_from(src);
        }
    }
}

struct Store {
    seq: Seq,
    df_st: Option<DfState>,
    dec: Q4Decoder,
    ckpt: Option<Ckpt>,
    used: u64,
}

struct Req {
    id: Value,
    prompt: Vec<i64>,
    max_new: usize,
    stop_ids: Vec<i64>,
    params: SampleParams,
    t_queue: Instant,
}

/// The front end's connection. A new connection replaces it (a front-end restart keeps the engine and its stores); the
/// requests of a replaced or closed connection are dropped.
struct Conn(Arc<Mutex<Option<UnixStream>>>);
impl Conn {
    fn send(&self, v: &Value) {
        if let Some(s) = self.0.lock().unwrap().as_mut() {
            let _ = s.write_all(format!("{v}\n").as_bytes());
        }
    }
}

/// A request line, checked before it is queued: integer prompt ids inside the vocabulary (an id outside it would trip a
/// device assert in the embedding gather and take the engine down), max_new >= 1, and prompt + max_new inside a store
/// (`limit` = store capacity - 16: the draft block and the verify rows past the last token).
fn parse_req(v: &Value, limit: i64, vocab: i64) -> Result<Req, String> {
    let ints = |k: &str| -> Result<Vec<i64>, String> {
        match &v[k] {
            Value::Null => Ok(Vec::new()),
            Value::Array(a) => a.iter().map(|x| x.as_i64().ok_or_else(|| format!("{k}: {x} is not an integer"))).collect(),
            x => Err(format!("{k} must be a list of integers, got {x}")),
        }
    };
    let prompt = ints("prompt_ids")?;
    let max_new = match &v["max_new"] { Value::Null => 1024, x => x.as_u64().ok_or_else(|| format!("max_new must be a positive integer, got {x}"))? as usize };
    if let Some(t) = prompt.iter().find(|&&t| t < 0 || t >= vocab) {
        return Err(format!("prompt token id {t} is outside the vocabulary [0, {vocab})"));
    }
    if prompt.is_empty() || max_new == 0 || (prompt.len() + max_new) as i64 >= limit {
        return Err(format!("invalid request: {} prompt tokens + {max_new} new must be >= 1 each and fit {limit} tokens", prompt.len()));
    }
    let mut stop_ids = ints("stop_token_ids")?;
    for t in [EOS, IM_END] { if !stop_ids.contains(&t) { stop_ids.push(t); } }
    let params = SampleParams {
        temperature: v["temperature"].as_f64().unwrap_or(1.0) as f32,
        top_p: v["top_p"].as_f64().unwrap_or(0.95) as f32,
        top_k: v["top_k"].as_i64().unwrap_or(20),
        seed: v["seed"].as_u64().unwrap_or(0),
    };
    Ok(Req { id: v["id"].clone(), prompt, max_new, stop_ids, params, t_queue: Instant::now() })
}

/// What a request line means for the running request.
enum Ctl { Go, Cancel, Shutdown }

/// The request side of the loop: the connection, the queue, and what the stats reply reports.
struct Intake { conn: Conn, conn_gen: Arc<AtomicUsize>, queue: VecDeque<Req>, limit: i64, vocab: i64, total_kv: i64, n_stores: usize, eff_k: usize }

impl Intake {
    /// Handle one line from the front end, idle or while a request runs (`active`: its id and the positions its store
    /// holds; `decoding`: past its prefill; `held`: the positions all stores hold).
    fn handle(&mut self, line: &str, active: Option<(&Value, i64)>, decoding: bool, held: i64) -> Ctl {
        // An unparsable line has no id to answer to (the reply has none, as in the other serve loops). The front end writes
        // every line with json.dumps, so no request of it waits on such a line; its reader drops replies without a known
        // id, so the error is logged here too.
        let v: Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[qwen4-serve] bad request line ({e}): {:.200}", line.trim());
                self.conn.send(&json!({"done": true, "error": format!("bad json: {e}")}));
                return Ctl::Go;
            }
        };
        if v.get("shutdown").is_some() { return Ctl::Shutdown; }
        // a new front end (or the current one gone): the queued and running requests have no client any more. A stale
        // `disconnected` (the reader thread of a replaced connection) must not touch the new connection's requests.
        let gone = v.get("connected").is_some()
            || v.get("disconnected").and_then(|g| g.as_u64()) == Some(self.conn_gen.load(Ordering::SeqCst) as u64);
        if gone {
            if !self.queue.is_empty() || active.is_some() {
                eprintln!("[qwen4-serve] front end reconnected/closed: dropped {} active, {} queued", active.is_some() as usize, self.queue.len());
            }
            self.queue.clear();
            return if active.is_some() { Ctl::Cancel } else { Ctl::Go };
        }
        if v.get("disconnected").is_some() { return Ctl::Go; }
        if let Some(c) = v.get("cancel") {
            if active.is_some_and(|(id, _)| id == c) { return Ctl::Cancel; }
            let conn = &self.conn;
            self.queue.retain(|q| {
                if &q.id != c { return true; }
                conn.send(&json!({"id": c, "done": true, "cancelled": true, "token_ids": []}));
                false
            });
            return Ctl::Go;
        }
        if v.get("stats").is_some() {
            // the fields of the front end's /metrics (as GLM's engine reports them); KV in positions held
            let n = active.is_some() as usize;
            self.conn.send(&json!({"id": v["id"], "stats": {"running": n, "waiting": self.queue.len(), "decoding": (n == 1 && decoding) as usize,
                "max_seqs": 1, "stores": self.n_stores, "max_stores": self.n_stores, "capacity": self.limit, "kv_pool_tokens": self.total_kv,
                "kv_budget_tokens": self.total_kv, "kv_allocated_tokens": held, "kv_used_tokens": held,
                "kv_active_tokens": active.map_or(0, |a| a.1), "batch": false, "dflash_k": self.eff_k}}));
            return Ctl::Go;
        }
        match parse_req(&v, self.limit, self.vocab) {
            Ok(r) => { self.conn.send(&json!({"id": r.id, "queued": true})); self.queue.push_back(r); }
            Err(e) => self.conn.send(&json!({"id": v["id"], "done": true, "error": e})),
        }
        Ctl::Go
    }

    /// Handle the lines that arrived without waiting; `Go` unless one of them cancels the running request or shuts down.
    fn drain(&mut self, rx: &mpsc::Receiver<String>, active: (&Value, i64), decoding: bool, held: i64) -> Ctl {
        let mut out = Ctl::Go;
        while let Ok(line) = rx.try_recv() {
            match self.handle(&line, Some(active), decoding, held) {
                Ctl::Go => {}
                Ctl::Cancel => out = Ctl::Cancel,
                Ctl::Shutdown => return Ctl::Shutdown,
            }
        }
        out
    }
}

/// Prefill `ids` on `seq` in pieces of whole prefill macro chunks (the chunks, and so the numerics, of one call), draining
/// the request lines in between. Returns the last logits and the DFlash2 taps of the last `taps` tokens as one tensor (as
/// one call returns them), or the `Ctl` that stopped it (the running request cancelled, or shutdown).
#[allow(clippy::too_many_arguments)]
fn prefill_pieces(m: &Model, seq: &mut Seq, ids: &[i64], taps: usize, intake: &mut Intake, rx: &mpsc::Receiver<String>,
                  id: &Value, others: i64) -> Result<(Tensor, Option<Tensor>), Ctl> {
    let mac = prefill_macro().max(1);
    let piece = (mac * (PIECE_TOKENS / mac).max(1)) as usize;
    let tap0 = ids.len() - taps.min(ids.len());
    let mut parts: Vec<Tensor> = Vec::new();
    let mut a = 0usize;
    loop {
        let e = (a + piece).min(ids.len());
        let (logits, t) = m.prefill(seq, &ids[a..e], e.saturating_sub(tap0.max(a)));
        parts.extend(t);
        if e == ids.len() {
            let t = if parts.len() > 1 { Some(Tensor::cat(&parts, 1)) } else { parts.pop() };
            return Ok((logits, t));
        }
        a = e;
        match intake.drain(rx, (id, seq.pos), false, others + seq.pos) {
            Ctl::Go => {}
            c => return Err(c),
        }
    }
}

/// Where to checkpoint a prompt: the position of its last `<|im_start|>` when more than `min_len` tokens precede it. With
/// a generation prompt that is the token opening the assistant turn (`...<|im_end|>\n<|im_start|>assistant\n<think>`),
/// so the checkpoint holds everything before the turn being generated: the next request of a multi-turn chat repeats
/// exactly that, while its re-rendered copy of this assistant turn need not match the generated tokens (and so the live
/// history after them).
fn find_ckpt_boundary(prompt: &[i64], min_len: usize) -> Option<usize> {
    if prompt.len() < min_len + 8 { return None; }
    let mut pos = prompt.len().saturating_sub(1);
    while pos > min_len {
        if prompt[pos] == IM_START {
            return Some(pos);
        }
        pos -= 1;
    }
    None
}

pub fn serve(dir: &Path, socket: &Path) {
    let _guard = tch::no_grad_guard();
    let k = env_i64("QWEN4_DFLASH_K", 3).clamp(0, 7) as usize;
    let dflash_dir = std::env::var("QWEN4_DFLASH_MODEL").ok().filter(|s| !s.is_empty() && s != "none");
    let n_stores = env_i64("QWEN4_SERVE_STORES", 1).clamp(1, 4) as usize;
    let total_kv = (env_i64("QWEN4_KV_TOKENS", 262144) / 4).max(1024) * 4;
    let store_cap = (total_kv / n_stores as i64 / 4) * 4;
    let ckpt_min = (std::env::var("QWEN4_SERVE_CKPT").as_deref() != Ok("0")).then(|| env_i64("QWEN4_SERVE_CKPT_MIN", 256).max(0) as usize);

    let t0 = Instant::now();
    let m = Model::load(dir);
    let df = if k > 0 {
        dflash_dir.as_deref().map(|p| DFlash::load(Path::new(p), dir))
    } else {
        None
    };
    let eff_k = df.as_ref().map_or(0, |d| k.min(d.block_size - 1));
    let pool = m.new_kv_pool(total_kv);

    // Build stores and capture CUDA graphs
    let mut stores: Vec<Store> = Vec::with_capacity(n_stores);
    for i in 0..n_stores {
        let mut seq = m.new_seq_in(&pool, i as i64 * store_cap, store_cap);
        let df_st = df.as_ref().map(|_| DfState::new());
        if i == 0 {
            // Warm up both decode (<=16) and BF16+TC prefill (>32) paths before graph capture
            // so cuBLAS / allocator initialization does not land on the first request
            let wl = WARM_PROMPT.len();
            let warm_pf: Vec<i64> = (0..40).map(|j| WARM_PROMPT[j % wl]).collect();
            let _ = m.prefill(&mut seq, &warm_pf, 0);
            m.reset(&mut seq);
            let (_, taps) = m.prefill(&mut seq, &WARM_PROMPT, if df.is_some() { wl } else { 0 });
            if let (Some(d), Some(st), Some(tp)) = (&df, &df_st, taps) {
                let p0 = Tensor::from_slice(&[0i32]).to_device(Device::Cuda(0));
                d.absorb_dev(st, &tp, &p0, tp.size()[1]);
                let mut b = vec![d.mask_id; eff_k + 1];
                b[0] = WARM_PROMPT[wl - 1];
                let blk = Tensor::from_slice(&b).to_device(Device::Cuda(0));
                let anc = Tensor::from_slice(&[WARM_PROMPT[wl - 1]]).to_device(Device::Cuda(0));
                let p1 = Tensor::from_slice(&[wl as i32]).to_device(Device::Cuda(0));
                let _ = d.propose_dev(&m, st, &blk, &anc, &p1, eff_k);
                st.reset();
            }
            m.reset(&mut seq);
        }
        let dec = Q4Decoder::capture(&m, &mut seq, df.as_ref().zip(df_st.as_ref()), eff_k);
        stores.push(Store { seq, df_st, dec, ckpt: None, used: 0 });
    }
    tch::Cuda::synchronize(0);

    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind socket");
    // start-qwen4.sh waits for this line and passes max_len (prompt + output of one request) to the front end
    eprintln!("[qwen4-serve] ready on {} in {:.1}s (KV={total_kv} tokens, {n_stores} store(s) x {store_cap}, DFlash2 k={eff_k}, max_len {})",
              socket.display(), t0.elapsed().as_secs_f64(), store_cap - 17);
    let (tx, rx) = mpsc::channel::<String>();
    let shared = Arc::new(Mutex::new(None::<UnixStream>));
    let conn_gen = Arc::new(AtomicUsize::new(0));
    {
        let (shared, gen) = (shared.clone(), conn_gen.clone());
        std::thread::spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let Ok(rd) = s.try_clone() else { continue };
                let g = gen.fetch_add(1, Ordering::SeqCst) + 1;
                *shared.lock().unwrap() = Some(s);
                if g > 1 { let _ = tx.send(format!("{{\"connected\":{g}}}")); }
                let tx = tx.clone();
                std::thread::spawn(move || {
                    for line in BufReader::new(rd).lines() {
                        match line { Ok(l) => { if tx.send(l).is_err() { return; } } Err(_) => break }
                    }
                    let _ = tx.send(format!("{{\"disconnected\":{g}}}"));
                });
            }
        });
    }

    let vocab = m.embed.size()[0];
    let mut intake = Intake { conn: Conn(shared), conn_gen, queue: VecDeque::new(), limit: store_cap - 16, vocab, total_kv, n_stores, eff_k };
    let mut tick: u64 = 0;

    loop {
        // idle: block for the next line; with requests queued: take what has arrived and run the first
        loop {
            let line = if intake.queue.is_empty() {
                match rx.recv() { Ok(l) => l, Err(_) => return }
            } else {
                match rx.try_recv() { Ok(l) => l, Err(mpsc::TryRecvError::Empty) => break, Err(_) => return }
            };
            let held = stores.iter().map(|s| s.seq.pos).sum::<i64>();
            if let Ctl::Shutdown = intake.handle(&line, None, false, held) { return; }
        }

        let Some(req) = intake.queue.pop_front() else { continue };
        tick += 1;
        let t_start = Instant::now();
        let queue_ms = (t_start - req.t_queue).as_secs_f64() * 1000.0;

        // Pick best store by longest reusable prefix (exact full history OR saved prompt checkpoint), else LRU
        let mut best_si = 0usize;
        let mut best_hit = 0usize;
        let mut use_ckpt = false;
        let mut best_lru = u64::MAX;
        for (si, st) in stores.iter().enumerate() {
            // Exact extension of live history (must leave >= 1 token to prefill so we get logits)
            if !st.seq.tokens.is_empty() && st.seq.tokens.len() < req.prompt.len() && req.prompt.starts_with(&st.seq.tokens)
                && st.seq.tokens.len() > best_hit {
                best_hit = st.seq.tokens.len();
                best_si = si;
                use_ckpt = false;
            }
            if let Some(ck) = &st.ckpt {
                if !ck.ids.is_empty() && ck.ids.len() < req.prompt.len() && req.prompt.starts_with(&ck.ids) && ck.ids.len() > best_hit {
                    best_hit = ck.ids.len();
                    best_si = si;
                    use_ckpt = true;
                }
            }
            if best_hit == 0 && st.used < best_lru {
                best_lru = st.used;
                best_si = si;
            }
        }

        let others = stores.iter().enumerate().filter(|&(i, _)| i != best_si).map(|(_, s)| s.seq.pos).sum::<i64>();
        let st = &mut stores[best_si];
        st.used = tick;
        if best_hit == 0 {
            if st.seq.pos > 0 || !st.seq.tokens.is_empty() {
                m.reset(&mut st.seq);
            }
            if let Some(d) = &st.df_st { d.reset(); }
            st.ckpt = None;
        } else if use_ckpt {
            let ck = st.ckpt.as_ref().unwrap();
            m.gdn_discard(&st.seq);
            ck.restore(&mut st.seq, st.df_st.as_ref());
        }   // else: an exact extension of the live history (Model::prefill flushes its pending GDN rows first)

        // Prefill the uncached suffix; if there is a <|im_start|> boundary ahead, pause there to save a Ckpt
        let t_pf = Instant::now();
        let tap_win = if df.is_some() { DF_WIN as usize } else { 0 };
        let mut cur_off = best_hit;
        let ckpt_at = ckpt_min.and_then(|mn| find_ckpt_boundary(&req.prompt, mn)).filter(|&b| b > cur_off && b < req.prompt.len());
        let mut pf = None;
        if let Some(b) = ckpt_at {
            match prefill_pieces(&m, &mut st.seq, &req.prompt[cur_off..b], tap_win, &mut intake, &rx, &req.id, others) {
                Ok((_, taps1)) => {
                    if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps1) {
                        let n = tp.size()[1];
                        let p0 = Tensor::from_slice(&[(b as i64 - n) as i32]).to_device(Device::Cuda(0));
                        d.absorb_dev(dfs, &tp, &p0, n);
                    }
                    st.ckpt = Some(Ckpt::capture(&st.seq, st.df_st.as_ref()));
                    cur_off = b;
                }
                Err(c) => pf = Some(Err(c)),
            }
        }
        let pf = pf.unwrap_or_else(|| prefill_pieces(&m, &mut st.seq, &req.prompt[cur_off..], tap_win, &mut intake, &rx, &req.id, others));
        let (logits, taps2) = match pf {
            Ok(r) => r,
            Err(Ctl::Shutdown) => return,
            Err(_) => {
                // cancelled mid-prompt: the live history is a partial prompt without its DFlash2 context; drop it (the
                // store's checkpoint stays valid)
                m.reset(&mut st.seq);
                if let Some(d) = &st.df_st { d.reset(); }
                intake.conn.send(&json!({"id": req.id, "done": true, "cancelled": true, "finish_reason": "abort", "token_ids": [],
                                         "queue_ms": queue_ms, "prefill_ms": t_pf.elapsed().as_secs_f64() * 1000.0, "prefix_hit_tokens": best_hit}));
                continue;
            }
        };
        let first = spec::sample_one(&logits, req.params, st.seq.pos as u64);
        tch::Cuda::synchronize(0);
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(req.max_new.min(4096));
        let mut finish_reason = "length";
        let mut cancelled = false;
        let mut rounds = 0usize;
        let mut drafted = 0usize;
        let mut accepted = 0usize;

        let t_dec = Instant::now();
        let mut anchor = first;
        out.push(first);
        intake.conn.send(&json!({"id": req.id, "delta": [first]}));

        // absorb the DFlash2 prompt taps after the first token is streamed (off the TTFT path)
        if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps2) {
            let n = tp.size()[1];
            let p0 = Tensor::from_slice(&[(req.prompt.len() as i64 - n) as i32]).to_device(Device::Cuda(0));
            d.absorb_dev(dfs, &tp, &p0, n);
        }

        if req.stop_ids.contains(&first) {
            finish_reason = "stop";
        } else {
            if out.len() < req.max_new {
                let mut drafts = if eff_k > 0 { st.dec.propose(anchor, st.seq.pos) } else { vec![] };
                while out.len() < req.max_new {
                    // cancel / stats / new requests, without blocking
                    match intake.drain(&rx, (&req.id, st.seq.pos), true, others + st.seq.pos) {
                        Ctl::Go => {}
                        Ctl::Cancel => cancelled = true,
                        Ctl::Shutdown => return,
                    }
                    if cancelled { break; }
                    if st.seq.pos + eff_k as i64 + 2 >= store_cap { finish_reason = "length"; break; }

                    let emitted = if eff_k == 0 {
                        let nxt = st.dec.step_nospec(&m, &mut st.seq, anchor, req.params);
                        rounds += 1;
                        vec![nxt]
                    } else {
                        let (acc, em, next_d) = st.dec.spec_round(&m, &mut st.seq, anchor, &drafts, req.params);
                        rounds += 1;
                        drafted += eff_k;
                        accepted += acc;
                        drafts = next_d;
                        em
                    };

                    let mut delta = Vec::with_capacity(emitted.len());
                    let mut stopped = false;
                    for &tok in &emitted {
                        if out.len() >= req.max_new { break; }
                        out.push(tok);
                        delta.push(tok);
                        anchor = tok;
                        if req.stop_ids.contains(&tok) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                    }
                    if !delta.is_empty() {
                        intake.conn.send(&json!({"id": req.id, "delta": delta}));
                    }
                    if stopped { break; }
                }
            }
        }
        m.gdn_flush(&st.seq);
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        intake.conn.send(&json!({
            "id": req.id,
            "done": true,
            "token_ids": out,
            "finish_reason": if cancelled { "abort" } else { finish_reason },
            "cancelled": cancelled,
            "queue_ms": queue_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "prefix_hit_tokens": best_hit,
            "rounds": rounds,
            "drafted_tokens": drafted,
            "accepted_drafts": accepted,
            "kv_used_tokens": st.seq.pos,
            "kv_active_tokens": st.seq.pos,
            "kv_budget_tokens": total_kv,
        }));
    }
}
