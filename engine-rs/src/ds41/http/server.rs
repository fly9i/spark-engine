//! Zero-dependency multi-threaded HTTP/1.1 + SSE OpenAI server (`spark-engine ds41-http`)
//! talking directly to `ds41-serve` over its newline-JSON Unix domain socket.

use super::bpe::BpeTokenizer;
use super::encoding::{encode_chat_request, parse_thinking_and_effort, OutputSplitter, SpecialIds};
use super::metrics::{unwrap_stats, Metrics, RequestSummary};
use super::mm::{self, MediaLoader, MediaOpts, MediaPolicy};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct EngineConn {
    writer: UnixStream,
}

struct EngineClient {
    sock_path: PathBuf,
    conn: Mutex<Option<EngineConn>>,
    waiters: Arc<Mutex<HashMap<u64, mpsc::Sender<Value>>>>,
    next_id: AtomicU64,
}

impl EngineClient {
    fn new(sock_path: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            sock_path,
            conn: Mutex::new(None),
            waiters: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
        })
    }

    fn ensure_connected(&self) -> Result<(), String> {
        let mut guard = self.conn.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        let stream = UnixStream::connect(&self.sock_path)
            .map_err(|e| format!("connect {}: {e}", self.sock_path.display()))?;
        let reader_stream = stream.try_clone().map_err(|e| format!("clone unix stream: {e}"))?;
        let waiters = self.waiters.clone();
        std::thread::Builder::new()
            .name("ds41-http-sock".into())
            .spawn(move || {
                let mut r = BufReader::new(reader_stream);
                let mut line = String::new();
                loop {
                    line.clear();
                    match r.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                                if let Some(id) = v.get("id").and_then(|x| x.as_u64()) {
                                    let done = v.get("done").and_then(|x| x.as_bool()).unwrap_or(false)
                                        || v.get("stats").is_some()
                                        || v.get("error").is_some();
                                    let tx_opt = {
                                        let mut w = waiters.lock().unwrap();
                                        if done { w.remove(&id) } else { w.get(&id).cloned() }
                                    };
                                    if let Some(tx) = tx_opt {
                                        let _ = tx.send(v);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut w = waiters.lock().unwrap();
                for (_, tx) in w.drain() {
                    let _ = tx.send(json!({"done": true, "error": "engine connection lost"}));
                }
            })
            .map_err(|e| format!("spawn reader: {e}"))?;
        *guard = Some(EngineConn { writer: stream });
        Ok(())
    }

    fn send_json(&self, obj: &Value) -> Result<(), String> {
        self.ensure_connected()?;
        let mut payload = serde_json::to_string(obj).map_err(|e| e.to_string())?;
        payload.push('\n');
        let mut guard = self.conn.lock().unwrap();
        if let Some(c) = guard.as_mut() {
            if let Err(e) = c.writer.write_all(payload.as_bytes()) {
                *guard = None;
                return Err(format!("unix write failed: {e}"));
            }
            Ok(())
        } else {
            Err("not connected".into())
        }
    }

    fn start_request(&self, mut obj: Value) -> Result<(u64, mpsc::Receiver<Value>), String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        obj["id"] = json!(id);
        let (tx, rx) = mpsc::channel();
        self.waiters.lock().unwrap().insert(id, tx);
        if let Err(e) = self.send_json(&obj) {
            self.waiters.lock().unwrap().remove(&id);
            return Err(e);
        }
        Ok((id, rx))
    }

    fn cancel(&self, id: u64) {
        self.waiters.lock().unwrap().remove(&id);
        let _ = self.send_json(&json!({"cancel": id}));
    }

    fn stats(&self) -> Result<Value, String> {
        let (id, rx) = self.start_request(json!({"stats": true}))?;
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(v) => Ok(unwrap_stats(&v).clone()),
            Err(e) => {
                self.waiters.lock().unwrap().remove(&id);
                Err(format!("stats timeout: {e}"))
            }
        }
    }
}

struct AppState {
    decoder_sig: String,
    tk: BpeTokenizer,
    sp: SpecialIds,
    eng: Arc<EngineClient>,
    media: Option<MediaLoader>,
    metrics: Metrics,
    model_name: String,
    max_model_len: AtomicU64,
}

fn unix_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn gen_req_id(prefix: &str) -> String {
    static CTR: AtomicU64 = AtomicU64::new(1);
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    format!("{prefix}-{t:016x}{n:08x}")
}

fn write_http_response(stream: &mut TcpStream, status: u16, reason: &str, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_json(stream: &mut TcpStream, status: u16, v: &Value) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let bytes = serde_json::to_vec(v).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(stream, status, reason, "application/json", &bytes);
}

fn write_err(stream: &mut TcpStream, status: u16, msg: &str) {
    write_json(stream, status, &json!({"error": {"message": msg, "type": "invalid_request_error", "code": status}}));
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
    )?;
    stream.flush()
}

fn write_sse_event(stream: &mut TcpStream, v: &Value) -> std::io::Result<()> {
    let s = serde_json::to_string(v).unwrap_or_default();
    stream.write_all(b"data: ")?;
    stream.write_all(s.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

const SSE_LIVENESS_INTERVAL: Duration = Duration::from_secs(1);
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

fn tcp_fd_alive(fd: i32) -> bool {
    const POLLIN: i16 = 0x0001;
    const POLLERR: i16 = 0x0008;
    const POLLHUP: i16 = 0x0010;
    const POLLNVAL: i16 = 0x0020;
    const MSG_PEEK: i32 = 0x02;
    const MSG_DONTWAIT: i32 = 0x40;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    let mut pfd = PollFd { fd, events: POLLIN, revents: 0 };
    let rc = unsafe { poll(&mut pfd, 1, 0) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        return err.kind() == std::io::ErrorKind::Interrupted;
    }
    if rc == 0 {
        return true;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 {
        return false;
    }
    if (pfd.revents & POLLIN) != 0 {
        let mut byte = 0u8;
        let n = unsafe { recv(fd, &mut byte, 1, MSG_PEEK | MSG_DONTWAIT) };
        if n == 0 {
            return false;
        }
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return matches!(
                err.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            );
        }
    }
    true
}

fn tcp_peer_alive(stream: &TcpStream) -> bool {
    tcp_fd_alive(stream.as_raw_fd())
}

fn write_sse_ping(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b": ping\n\n")?;
    stream.flush()
}

struct KeepaliveState {
    is_stream: bool,
    check_interval: Duration,
    ping_interval: Duration,
    last_check: Instant,
    last_write: Instant,
}

impl KeepaliveState {
    fn new(is_stream: bool, now: Instant) -> Self {
        Self::with_intervals(is_stream, now, SSE_LIVENESS_INTERVAL, SSE_KEEPALIVE_INTERVAL)
    }

    fn with_intervals(
        is_stream: bool,
        now: Instant,
        check_interval: Duration,
        ping_interval: Duration,
    ) -> Self {
        Self { is_stream, check_interval, ping_interval, last_check: now, last_write: now }
    }

    fn note_write(&mut self, now: Instant) {
        self.last_write = now;
    }

    fn next_wait(&self, now: Instant) -> Duration {
        let until_check = self
            .check_interval
            .saturating_sub(now.saturating_duration_since(self.last_check));
        let wait = if self.is_stream {
            let until_ping = self
                .ping_interval
                .saturating_sub(now.saturating_duration_since(self.last_write));
            until_check.min(until_ping)
        } else {
            until_check
        };
        wait.max(Duration::from_millis(1))
    }

    fn check_if_due<FAlive, FPing>(
        &mut self,
        now: Instant,
        force: bool,
        is_alive: FAlive,
        send_ping: FPing,
    ) -> bool
    where
        FAlive: FnOnce() -> bool,
        FPing: FnOnce() -> std::io::Result<()>,
    {
        let check_due = force || now.saturating_duration_since(self.last_check) >= self.check_interval;
        let ping_due = self.is_stream && now.saturating_duration_since(self.last_write) >= self.ping_interval;
        if !check_due && !ping_due {
            return true;
        }
        self.last_check = now;
        if !is_alive() {
            return false;
        }
        if ping_due {
            if send_ping().is_err() {
                return false;
            }
            self.last_write = now;
        }
        true
    }

    fn check_tcp(&mut self, stream: &mut TcpStream, now: Instant, force: bool) -> bool {
        let fd = stream.as_raw_fd();
        self.check_if_due(now, force, || tcp_fd_alive(fd), || write_sse_ping(stream))
    }
}

const MAX_HTTP_BODY_BYTES: usize = 256 << 20;

fn parse_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), (Option<u16>, String)> {
    let mut r = BufReader::new(stream.try_clone().map_err(|e| (None, e.to_string()))?);
    let mut req_line = String::new();
    if r.read_line(&mut req_line).map_err(|e| (None, e.to_string()))? == 0 {
        return Err((None, "eof".into()));
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");
    let is_http_10 = version.eq_ignore_ascii_case("HTTP/1.0");

    let mut content_len: usize = 0;
    let mut chunked = false;
    let mut expect_continue = false;
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| (None, e.to_string()))? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v
                    .trim()
                    .parse()
                    .map_err(|_| (Some(400), "invalid Content-Length".into()))?;
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if k.eq_ignore_ascii_case("expect") && v.to_ascii_lowercase().contains("100-continue") {
                expect_continue = true;
            }
        }
    }

    if !chunked && content_len > MAX_HTTP_BODY_BYTES {
        return Err((Some(413), "payload too large".into()));
    }
    // RFC 9110 §10.1.1: reply 100 Continue for HTTP/1.1+ requests with a pending body
    // only after size validation passes and when body bytes are not already buffered.
    if expect_continue && !is_http_10 && (chunked || content_len > 0) && r.buffer().is_empty() {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|_| stream.flush())
            .map_err(|e| (None, e.to_string()))?;
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            line.clear();
            if r.read_line(&mut line).map_err(|e| (None, e.to_string()))? == 0 {
                break;
            }
            let sz_str = line.trim().split(';').next().unwrap_or("0").trim();
            let sz = usize::from_str_radix(sz_str, 16)
                .map_err(|_| (Some(400), "invalid chunk size".into()))?;
            if sz == 0 {
                break;
            }
            if body.len().saturating_add(sz) > MAX_HTTP_BODY_BYTES {
                return Err((Some(413), "payload too large".into()));
            }
            let prev = body.len();
            body.resize(prev + sz, 0);
            r.read_exact(&mut body[prev..]).map_err(|e| (None, e.to_string()))?;
            line.clear();
            let _ = r.read_line(&mut line); // trailing CRLF
        }
    } else if content_len > 0 {
        body.resize(content_len, 0);
        r.read_exact(&mut body).map_err(|e| (None, e.to_string()))?;
    }
    Ok((method, path, body))
}

// A stop match ends delivery without waiting for done. Use the hit from
// the first delta until a final count is available. Older engines only
// provide the latter. Never derive a hit from the prompt length itself.
fn reported_hits(msg: &Value, prompt_len: usize, previous: u64) -> u64 {
    msg.get("prefix_hit_tokens")
        .and_then(Value::as_u64)
        .filter(|&n| n <= prompt_len as u64)
        .unwrap_or(previous)
}

fn parse_stops(body: &Value) -> Vec<String> {
    match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn find_earliest_stop_from(text: &str, stops: &[String], from_byte: usize) -> Option<usize> {
    if stops.is_empty() {
        return None;
    }
    let mut start = from_byte.min(text.len());
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    stops
        .iter()
        .filter_map(|st| text[start..].find(st.as_str()).map(|p| start + p))
        .min()
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    find_earliest_stop_from(text, stops, 0)
}

fn parse_temperature(body: &Value, thinking: bool) -> Result<f64, (u16, String)> {
    let temp = match body.get("temperature").filter(|v| !v.is_null()) {
        Some(v) => v.as_f64().ok_or_else(|| (400u16, "temperature must be numeric".to_string()))?,
        None => 1.0,
    };
    if !temp.is_finite() || temp < 0.0 {
        return Err((400, format!("invalid temperature: {temp}")));
    }
    if thinking {
        if let Ok(ov) = std::env::var("DS41_THINKING_TEMPERATURE") {
            if ov.is_empty() {
                return Ok(temp);
            }
            if let Ok(t) = ov.parse::<f64>() {
                return Ok(t);
            }
        }
        return Ok(1.0);
    }
    Ok(temp)
}

fn handle_metrics(st: &AppState, stream: &mut TcpStream) {
    let stats_opt = st.eng.stats().ok();
    if let Some(s) = stats_opt.as_ref() {
        if let Some(cap) = s.get("max_context").and_then(|v| v.as_u64()) {
            st.max_model_len.store(cap, Ordering::Relaxed);
        }
    }
    let out = st.metrics.render(stats_opt.as_ref());
    write_http_response(stream, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", out.as_bytes());
}

fn handle_chat(st: &AppState, body: &Value, stream: &mut TcpStream) {
    let cfg = match parse_thinking_and_effort(body) {
        Ok(c) => c,
        Err((code, msg)) => { st.metrics.inc_error(); return write_err(stream, code, &msg); }
    };
    let temp = match parse_temperature(body, cfg.thinking) {
        Ok(t) => t,
        Err((code, msg)) => { st.metrics.inc_error(); return write_err(stream, code, &msg); }
    };
    let encoded = match encode_chat_request(&st.tk, &st.sp, body, &cfg, st.media.as_ref()) {
        Ok(ep) => ep,
        Err((code, msg)) => { st.metrics.inc_error(); return write_err(stream, code, &msg); }
    };
    let prompt_ids = encoded.ids;
    let _canvas_guard = if !encoded.mm_positions.is_empty() {
        let items: Vec<_> = encoded.mm_positions.iter().map(|(it, _)| it.clone()).collect();
        match st.media.as_ref().unwrap().store.acquire(items) {
            Ok(g) => Some(g),
            Err(e) => { st.metrics.inc_error(); return write_err(stream, e.status, &e.message); }
        }
    } else {
        None
    };
    let max_ctx = st.max_model_len.load(Ordering::Relaxed) as usize;
    let room = max_ctx.saturating_sub(prompt_ids.len());
    let req_max = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(cfg.default_max_tokens);
    let max_new = req_max.min(room).max(1);
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let inc_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stops = parse_stops(body);
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or_else(|| {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
    });

    let mut stop_ids = vec![st.sp.eos];
    if let Some(arr) = body.get("stop_token_ids").and_then(|v| v.as_array()) {
        for v in arr {
            if let Some(id) = v.as_i64() {
                stop_ids.push(id);
            }
        }
    }

    let mut req_obj = json!({
        "prompt_ids": prompt_ids,
        "max_new": max_new,
        "stop_token_ids": stop_ids,
        "temperature": temp,
        "seed": seed,
    });
    if !cfg.require_tool {
        super::stop_hint::attach(&mut req_obj, &stops, &st.decoder_sig, true, cfg.thinking);
    }
    if !encoded.mm_positions.is_empty() {
        req_obj["mm"] = Value::Array(mm::build_engine_mm_json(&encoded.mm_positions));
    }
    let (eng_id, rx) = match st.eng.start_request(req_obj) {
        Ok(pair) => pair,
        Err(e) => { st.metrics.inc_error(); return write_err(stream, 503, &e); }
    };
    let _inflight = st.metrics.track_inflight();
    let t_req = Instant::now();
    let mut last_tok_at: Option<Instant> = None;

    let prefilled_dsml = if cfg.require_tool {
        let mut s = format!("<{} calls>\n", super::encoding::DSML_TOK);
        if let Some(name) = &cfg.forced_tool_name {
            s.push_str(&format!("<{} invoke name=\"{name}\">\n", super::encoding::DSML_TOK));
        }
        s
    } else {
        String::new()
    };
    let mut splitter = OutputSplitter::new(cfg.thinking, &st.sp, &prefilled_dsml);
    let cmpl_id = gen_req_id("chatcmpl");
    let created = unix_ts();
    let prompt_len = prompt_ids.len();
    let mut completion_tokens: usize = 0;
    let mut finish_reason = "stop".to_string();
    let mut cached_tokens = 0u64;
    let mut last_done = Value::Null;
    let mut stop_hit = false;
    let mut emitted_content_len = 0usize;
    let mut matcher = super::stops::Stops::new(&stops);

    let mut keepalive = KeepaliveState::new(is_stream, Instant::now());
    let mut cancelled = false;
    let mut cancel_once = || {
        if !cancelled {
            cancelled = true;
            st.eng.cancel(eng_id);
        }
    };

    if is_stream && write_sse_headers(stream).is_err() {
        cancel_once();
        st.metrics.record_request(&RequestSummary {
            prompt_tokens: prompt_len as u64, generation_tokens: 0, cached_tokens: 0,
            rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
            queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
            e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
        });
        return;
    }
    if is_stream {
        keepalive.note_write(Instant::now());
    }

    loop {
        let msg = match rx.recv_timeout(keepalive.next_wait(Instant::now())) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if !keepalive.check_tcp(stream, Instant::now(), true) {
                    cancel_once();
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_len as u64, generation_tokens: completion_tokens as u64, cached_tokens,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if let Some(err) = msg.get("error").and_then(|v| v.as_str()) {
            st.metrics.inc_error();
            if !is_stream {
                write_err(stream, 500, err);
            }
            return;
        }
        if let Some(dids) = msg.get("delta").and_then(|v| v.as_array()) {
            if completion_tokens == 0 {
                cached_tokens = reported_hits(&msg, prompt_len, cached_tokens);
            }
            let ids: Vec<i64> = dids.iter().filter_map(|x| x.as_i64()).collect();
            let now = Instant::now();
            let was_in_dsml = splitter.in_dsml;
            let (rd, used, cut) = splitter.push_until(&st.tk, &ids, &mut matcher);
            if used > 0 {
                if let Some(prev) = last_tok_at {
                    st.metrics.observe_itl(now.duration_since(prev).as_secs_f64() / used as f64, used as u64);
                } else {
                    st.metrics.observe_ttft(now.duration_since(t_req).as_secs_f64());
                }
                last_tok_at = Some(now);
            }
            completion_tokens += used;
            let mut safe_cd = "";
            if !was_in_dsml {
                let target = if let Some(cut) = cut {
                    splitter.content_full.truncate(cut);
                    stop_hit = true;
                    finish_reason = "stop".into();
                    cancel_once();
                    cut
                } else {
                    let hold = if splitter.in_dsml { 0 } else { matcher.pending() };
                    splitter.safe_content_len().min(splitter.content_full.len().saturating_sub(hold))
                };
                if target > emitted_content_len {
                    safe_cd = &splitter.content_full[emitted_content_len..target];
                    emitted_content_len = target;
                }
            }
            if is_stream && (!rd.is_empty() || !safe_cd.is_empty()) {
                let mut delta = serde_json::Map::new();
                if !rd.is_empty() {
                    delta.insert("reasoning_content".into(), json!(rd));
                    delta.insert("reasoning".into(), json!(rd));
                }
                if !safe_cd.is_empty() {
                    delta.insert("content".into(), json!(safe_cd));
                }
                let chunk = json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": st.model_name,
                    "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}],
                });
                if write_sse_event(stream, &chunk).is_err() {
                    cancel_once();
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_len as u64, generation_tokens: completion_tokens as u64, cached_tokens,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
                keepalive.note_write(Instant::now());
            }
            if stop_hit {
                break;
            }
            if !keepalive.check_tcp(stream, Instant::now(), false) {
                cancel_once();
                st.metrics.record_request(&RequestSummary {
                    prompt_tokens: prompt_len as u64, generation_tokens: completion_tokens as u64, cached_tokens,
                    rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                    queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                    e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                });
                return;
            }
        }
        if msg.get("done").and_then(|v| v.as_bool()).unwrap_or(false) {
            if let Some(tids) = msg.get("token_ids").and_then(|v| v.as_array()) {
                completion_tokens = tids.len();
            }
            if completion_tokens >= max_new && !stop_hit {
                finish_reason = "length".into();
            }
            last_done = msg;
            break;
        }
    }

    let (reasoning_full, mut content_full, tool_calls) = splitter.finalize();
    if let Some(cut) = find_earliest_stop(&content_full, &stops) {
        content_full.truncate(cut);
        finish_reason = "stop".into();
    }
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".into();
    }

    let cached_tokens = reported_hits(&last_done, prompt_len, cached_tokens);
    let rounds = last_done.get("rounds").and_then(|v| v.as_u64()).unwrap_or(0);
    let drafted_tokens = last_done.get("drafted_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
    let accepted_drafts = last_done.get("accepted_drafts").and_then(|v| v.as_u64()).unwrap_or(0);
    let queue_ms = last_done.get("queue_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let prefill_ms = last_done.get("prefill_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let decode_ms = last_done.get("decode_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let metric_reason = if last_done.get("cancelled").and_then(|v| v.as_bool()).unwrap_or(false) && !stop_hit {
        "abort"
    } else {
        finish_reason.as_str()
    };
    st.metrics.record_request(&RequestSummary {
        prompt_tokens: prompt_len as u64,
        generation_tokens: completion_tokens as u64,
        cached_tokens,
        rounds,
        drafted_tokens,
        accepted_drafts,
        queue_ms,
        prefill_ms,
        decode_ms,
        e2e_secs: t_req.elapsed().as_secs_f64(),
        tool_calls: tool_calls.len() as u64,
        finish_reason: metric_reason,
    });
    let usage = json!({
        "prompt_tokens": prompt_len,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_len + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    });
    let mut timing_map = serde_json::Map::new();
    timing_map.insert("prefill_ms".into(), last_done.get("prefill_ms").cloned().unwrap_or(Value::Null));
    timing_map.insert("decode_ms".into(), last_done.get("decode_ms").cloned().unwrap_or(Value::Null));
    timing_map.insert("total_ms".into(), last_done.get("total_ms").cloned().unwrap_or(Value::Null));
    timing_map.insert("prefix_hit_tokens".into(), json!(cached_tokens));
    timing_map.insert("rounds".into(), last_done.get("rounds").cloned().unwrap_or(Value::Null));
    if !encoded.mm_positions.is_empty() {
        timing_map.insert("mm_prep_ms".into(), json!(encoded.mm_prep_ms));
    }
    if let Some(v) = last_done.get("mm_encode_ms").filter(|x| !x.is_null()) {
        timing_map.insert("mm_encode_ms".into(), v.clone());
    }
    if let Some(v) = last_done.get("mm_encoded_tokens").filter(|x| !x.is_null()) {
        timing_map.insert("mm_encoded_tokens".into(), v.clone());
    }
    let timing = Value::Object(timing_map);

    if is_stream {
        // Flush any remaining held-back content bytes
        if !stop_hit && tool_calls.is_empty() && content_full.len() > emitted_content_len {
            let tail = &content_full[emitted_content_len..];
            let chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": st.model_name,
                "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": Value::Null}],
            });
            let _ = write_sse_event(stream, &chunk);
        }
        if !tool_calls.is_empty() {
            let tcs_json: Vec<Value> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| {
                    json!({
                        "index": i,
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    })
                })
                .collect();
            let chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": st.model_name,
                "choices": [{"index": 0, "delta": {"tool_calls": tcs_json}, "finish_reason": Value::Null}],
            });
            let _ = write_sse_event(stream, &chunk);
        }
        let fin = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": st.model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "glm53_timing": timing,
        });
        let _ = write_sse_event(stream, &fin);
        if inc_usage {
            let uch = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": st.model_name,
                "choices": [],
                "usage": usage,
                "glm53_timing": timing,
            });
            let _ = write_sse_event(stream, &uch);
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
    } else {
        let tcs_json: Vec<Value> = tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                })
            })
            .collect();
        let mut msg_obj = serde_json::Map::new();
        msg_obj.insert("role".into(), json!("assistant"));
        msg_obj.insert("content".into(), json!(content_full));
        msg_obj.insert("tool_calls".into(), Value::Array(tcs_json));
        if !reasoning_full.is_empty() {
            msg_obj.insert("reasoning_content".into(), json!(reasoning_full));
            msg_obj.insert("reasoning".into(), json!(reasoning_full));
        }
        let resp = json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": st.model_name,
            "choices": [{"index": 0, "message": Value::Object(msg_obj), "logprobs": Value::Null, "finish_reason": finish_reason}],
            "usage": usage,
            "glm53_timing": timing,
        });
        write_json(stream, 200, &resp);
    }
}

fn handle_completions(st: &AppState, body: &Value, stream: &mut TcpStream) {
    let prompt_ids: Vec<i64> = match body.get("prompt") {
        Some(Value::String(s)) => {
            let mut ids = vec![st.sp.bos];
            st.tk.encode_literal(s, &mut ids);
            ids
        }
        Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_i64()).collect(),
        _ => { st.metrics.inc_error(); return write_err(stream, 400, "prompt string or token id array required"); }
    };
    let temp = match parse_temperature(body, false) {
        Ok(t) => t,
        Err((code, msg)) => { st.metrics.inc_error(); return write_err(stream, code, &msg); }
    };
    let max_new = body.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let inc_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or(1);
    let stops = parse_stops(body);
    let mut req_obj = json!({
        "prompt_ids": prompt_ids,
        "max_new": max_new,
        "stop_token_ids": [st.sp.eos],
        "temperature": temp,
        "seed": seed,
    });
    super::stop_hint::attach(&mut req_obj, &stops, &st.decoder_sig, false, false);
    let (eng_id, rx) = match st.eng.start_request(req_obj) {
        Ok(p) => p,
        Err(e) => { st.metrics.inc_error(); return write_err(stream, 503, &e); }
    };
    let _inflight = st.metrics.track_inflight();
    let t_req = Instant::now();
    let mut last_tok_at: Option<Instant> = None;
    let cmpl_id = gen_req_id("cmpl");
    let created = unix_ts();
    let mut dec = super::bpe::StreamDecoder::default();
    let mut text = String::new();
    let mut ctoks = 0usize;
    let mut matcher = super::stops::Stops::new(&stops);
    let mut emitted = 0usize;
    let mut stop_hit = false;
    let mut cached_tokens = 0u64;
    let mut last_done = Value::Null;
    let mut keepalive = KeepaliveState::new(is_stream, Instant::now());
    let mut cancelled = false;
    let mut cancel_once = || {
        if !cancelled {
            cancelled = true;
            st.eng.cancel(eng_id);
        }
    };
    if is_stream && write_sse_headers(stream).is_err() {
        cancel_once();
        st.metrics.record_request(&RequestSummary {
            prompt_tokens: prompt_ids.len() as u64, generation_tokens: 0, cached_tokens: 0,
            rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
            queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
            e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
        });
        return;
    }
    if is_stream {
        keepalive.note_write(Instant::now());
    }
    loop {
        let msg = match rx.recv_timeout(keepalive.next_wait(Instant::now())) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if !keepalive.check_tcp(stream, Instant::now(), true) {
                    cancel_once();
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_ids.len() as u64, generation_tokens: ctoks as u64, cached_tokens,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if let Some(err) = msg.get("error").and_then(|v| v.as_str()) {
            st.metrics.inc_error();
            if !is_stream {
                write_err(stream, 500, err);
            }
            return;
        }
        if let Some(dids) = msg.get("delta").and_then(|v| v.as_array()) {
            if ctoks == 0 {
                cached_tokens = reported_hits(&msg, prompt_ids.len(), cached_tokens);
            }
            let now = Instant::now();
            let mut used = 0;
            for id in dids.iter().filter_map(|v| v.as_i64()) {
                used += 1;
                let decoded = dec.push(st.tk.decode_bytes(id, true));
                let offset = text.len();
                text.push_str(&decoded);
                if let Some(cut) = matcher.push(offset, &decoded) {
                    text.truncate(cut);
                    stop_hit = true;
                    cancel_once();
                    break;
                }
            }
            if used > 0 {
                if let Some(prev) = last_tok_at {
                    st.metrics.observe_itl(now.duration_since(prev).as_secs_f64() / used as f64, used as u64);
                } else {
                    st.metrics.observe_ttft(now.duration_since(t_req).as_secs_f64());
                }
                last_tok_at = Some(now);
            }
            ctoks += used;
            let target = if stop_hit { text.len() } else { text.len() - matcher.pending() };
            let piece = &text[emitted..target];
            emitted = target;
            if is_stream && !piece.is_empty() {
                let chunk = json!({
                    "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}],
                });
                if write_sse_event(stream, &chunk).is_err() {
                    cancel_once();
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_ids.len() as u64, generation_tokens: ctoks as u64, cached_tokens,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
                keepalive.note_write(Instant::now());
            }
            if stop_hit { break; }
            if !keepalive.check_tcp(stream, Instant::now(), false) {
                cancel_once();
                st.metrics.record_request(&RequestSummary {
                    prompt_tokens: prompt_ids.len() as u64, generation_tokens: ctoks as u64, cached_tokens,
                    rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                    queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                    e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                });
                return;
            }
        }
        if msg.get("done").and_then(|v| v.as_bool()).unwrap_or(false) {
            if let Some(tids) = msg.get("token_ids").and_then(|v| v.as_array()) {
                ctoks = tids.len();
            }
            last_done = msg;
            break;
        }
    }
    if !stop_hit {
        let rest = dec.flush();
        let offset = text.len();
        text.push_str(&rest);
        if let Some(cut) = matcher.push(offset, &rest) {
            text.truncate(cut);
            stop_hit = true;
        }
    }
    let tail = &text[emitted..];
    let finish_reason = if stop_hit {
        "stop"
    } else if last_done.get("cancelled").and_then(|v| v.as_bool()).unwrap_or(false) {
        "abort"
    } else if ctoks >= max_new {
        "length"
    } else {
        "stop"
    };
    let cached_tokens = reported_hits(&last_done, prompt_ids.len(), cached_tokens);
    st.metrics.record_request(&RequestSummary {
        prompt_tokens: prompt_ids.len() as u64,
        generation_tokens: ctoks as u64,
        cached_tokens,
        rounds: last_done.get("rounds").and_then(|v| v.as_u64()).unwrap_or(0),
        drafted_tokens: last_done.get("drafted_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
        accepted_drafts: last_done.get("accepted_drafts").and_then(|v| v.as_u64()).unwrap_or(0),
        queue_ms: last_done.get("queue_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        prefill_ms: last_done.get("prefill_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        decode_ms: last_done.get("decode_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        e2e_secs: t_req.elapsed().as_secs_f64(),
        tool_calls: 0,
        finish_reason,
    });
    let usage = json!({
        "prompt_tokens": prompt_ids.len(),
        "completion_tokens": ctoks,
        "total_tokens": prompt_ids.len() + ctoks,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    });
    if is_stream {
        if !tail.is_empty() {
            let chunk = json!({
                "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                "choices": [{"index": 0, "text": tail, "finish_reason": Value::Null}],
            });
            let _ = write_sse_event(stream, &chunk);
        }
        let fin = json!({
            "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
        });
        let _ = write_sse_event(stream, &fin);
        if inc_usage {
            let uch = json!({
                "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                "choices": [],
                "usage": usage,
            });
            let _ = write_sse_event(stream, &uch);
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
    } else {
        write_json(
            stream,
            200,
            &json!({
                "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                "usage": usage,
            }),
        );
    }
}

fn tokenize_request_body(
    tk: &BpeTokenizer,
    sp: &SpecialIds,
    media: Option<&MediaLoader>,
    max_model_len: u64,
    body: &Value,
) -> Result<Value, (u16, String)> {
    let add_special = body
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let return_strs = body
        .get("return_token_strs")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let ids: Vec<i64> = if body.get("messages").is_some_and(|v| !v.is_null()) {
        let cfg = parse_thinking_and_effort(body)?;
        encode_chat_request(tk, sp, body, &cfg, media)?.ids
    } else if let Some(s) = body
        .get("prompt")
        .or_else(|| body.get("text"))
        .and_then(|v| v.as_str())
    {
        let mut v = Vec::new();
        if add_special {
            v.push(sp.bos);
        }
        tk.encode_literal(s, &mut v);
        v
    } else {
        return Err((400, "prompt, text, or messages field required".into()));
    };
    let mut resp = json!({
        "count": ids.len(),
        "tokens": ids,
        "max_model_len": max_model_len,
    });
    if return_strs {
        let strs: Vec<String> = ids
            .iter()
            .map(|&id| String::from_utf8_lossy(tk.decode_bytes(id, false)).into_owned())
            .collect();
        resp["token_strs"] = json!(strs);
    }
    Ok(resp)
}

fn handle_tokenize(st: &AppState, body: &Value, stream: &mut TcpStream) {
    let cap = st.max_model_len.load(Ordering::Relaxed);
    match tokenize_request_body(&st.tk, &st.sp, st.media.as_ref(), cap, body) {
        Ok(resp) => write_json(stream, 200, &resp),
        Err((code, msg)) => {
            st.metrics.inc_error();
            write_err(stream, code, &msg);
        }
    }
}

fn handle_client(st: Arc<AppState>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let (method, path, body_bytes) = match parse_http_request(&mut stream) {
        Ok(r) => r,
        Err((Some(code), msg)) => {
            st.metrics.inc_error();
            write_err(&mut stream, code, &msg);
            return;
        }
        Err((None, _)) => return,
    };
    let _ = stream.set_read_timeout(None);

    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => {
            let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        }
        ("GET", "/health") => write_http_response(&mut stream, 200, "OK", "text/plain", b"ok"),
        ("GET", "/v1/models") => {
            let cap = st.max_model_len.load(Ordering::Relaxed);
            write_json(
                &mut stream,
                200,
                &json!({
                    "object": "list",
                    "data": [{
                        "id": st.model_name,
                        "object": "model",
                        "created": unix_ts(),
                        "owned_by": "spark-engine",
                        "max_model_len": cap,
                    }]
                }),
            );
        }
        ("GET", "/metrics") => handle_metrics(&st, &mut stream),
        ("POST", "/v1/chat/completions") => match serde_json::from_slice::<Value>(&body_bytes) {
            Ok(v) => handle_chat(&st, &v, &mut stream),
            Err(e) => { st.metrics.inc_error(); write_err(&mut stream, 400, &format!("invalid json: {e}")); }
        },
        ("POST", "/v1/completions") => match serde_json::from_slice::<Value>(&body_bytes) {
            Ok(v) => handle_completions(&st, &v, &mut stream),
            Err(e) => { st.metrics.inc_error(); write_err(&mut stream, 400, &format!("invalid json: {e}")); }
        },
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => match serde_json::from_slice::<Value>(&body_bytes) {
            Ok(v) => handle_tokenize(&st, &v, &mut stream),
            Err(e) => { st.metrics.inc_error(); write_err(&mut stream, 400, &format!("invalid json: {e}")); }
        },
        _ => write_err(&mut stream, 404, &format!("unknown endpoint: {method} {path}")),
    }
}

fn should_print_help(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

fn ds41_http_usage() -> &'static str {
    "Usage: spark-engine ds41-http [OPTIONS]\n\n\
     Options:\n  \
       --socket <path>                   ds41-serve Unix domain socket (default: /tmp/ds41-serve.sock)\n  \
       --model-dir <dir>                 Model directory containing tokenizer.json\n  \
       --host <addr>                     HTTP bind address (default: 0.0.0.0)\n  \
       --port <port>                     HTTP listen port (default: 8888)\n  \
       --model-name <name>               Served model name (default: DeepSeek-V4.1-Flash-1214)\n  \
       --ready-file <path>               Wait for engine ready file before listening\n  \
       --vision <on|off>                 Enable multimodal image input (default: on)\n  \
       --canvas-dir <dir>                Canvas staging directory (default: /dev/shm/ds41-mm)\n  \
       --canvas-cache-mb <mb>            Decoded canvas LRU budget in MiB (default: 2048)\n  \
       --allowed-local-media-path <dir>  Allow local media files below directory\n  \
       --media-deny-private              Reject private-network remote media URLs\n  \
       --allowed-media-domains <csv>     Comma-separated allowed remote media domains\n  \
       --media-timeout <secs>            Remote media fetch timeout in seconds (default: 30)\n  \
       --image-max-bytes <bytes>         Max image payload size in bytes (default: 67108864)\n  \
       --max-image-tokens <n>            Max image tokens per image\n  \
       -h, --help                        Print this help message and exit\n"
}

pub fn run_cli(args: &[String]) {
    if should_print_help(args) {
        print!("{}", ds41_http_usage());
        return;
    }
    let mut socket = String::from("/tmp/ds41-serve.sock");
    let mut model_dir = String::from("/models/DeepSeek-V4.1-Flash-1214");
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8888;
    let mut model_name = String::from("DeepSeek-V4.1-Flash-1214");
    let mut ready_file: Option<String> = None;
    let mut vision = true;
    let mut canvas_dir = String::from("/dev/shm/ds41-mm");
    let mut canvas_cache_mb: usize = 2048;
    let mut pol = MediaPolicy::default();
    let mut opts = MediaOpts::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" if i + 1 < args.len() => { socket = args[i + 1].clone(); i += 2; }
            "--model-dir" if i + 1 < args.len() => { model_dir = args[i + 1].clone(); i += 2; }
            "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().expect("port"); i += 2; }
            "--model-name" if i + 1 < args.len() => { model_name = args[i + 1].clone(); i += 2; }
            "--ready-file" if i + 1 < args.len() => { ready_file = Some(args[i + 1].clone()); i += 2; }
            "--vision" if i + 1 < args.len() => { vision = args[i + 1] != "off"; i += 2; }
            "--canvas-dir" if i + 1 < args.len() => { canvas_dir = args[i + 1].clone(); i += 2; }
            "--canvas-cache-mb" if i + 1 < args.len() => { canvas_cache_mb = args[i + 1].parse().unwrap_or(2048); i += 2; }
            "--allowed-local-media-path" if i + 1 < args.len() => {
                if !args[i + 1].is_empty() { pol.local_root = Some(PathBuf::from(&args[i + 1])); }
                i += 2;
            }
            "--media-deny-private" => { pol.deny_private = true; i += 1; }
            "--allowed-media-domains" if i + 1 < args.len() => {
                pol.allowed_domains = args[i + 1].split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
                i += 2;
            }
            "--media-timeout" if i + 1 < args.len() => { pol.timeout_secs = args[i + 1].parse().unwrap_or(30); i += 2; }
            "--image-max-bytes" if i + 1 < args.len() => { pol.image_max_bytes = args[i + 1].parse().unwrap_or(64 << 20); i += 2; }
            "--max-image-tokens" if i + 1 < args.len() => { opts.max_image_tokens = args[i + 1].parse().unwrap_or(mm::MAX_TOKENS); i += 2; }
            _ => { i += 1; }
        }
    }

    let t0 = Instant::now();
    let tok_path = Path::new(&model_dir).join("tokenizer.json");
    let tk = BpeTokenizer::from_file(&tok_path).expect("load tokenizer.json");
    let sp = SpecialIds::resolve(&tk).expect("resolve DS41 special tokens");
    eprintln!(
        "[ds41-http] pure-Rust OpenAI frontend loaded tokenizer {} in {:.0} ms",
        tok_path.display(),
        t0.elapsed().as_secs_f64() * 1e3
    );

    let mut max_ctx: u64 = 1_048_576;
    if let Some(rf) = &ready_file {
        while !Path::new(rf).exists() {
            std::thread::sleep(Duration::from_millis(50));
        }
        if let Ok(s) = std::fs::read_to_string(rf) {
            if let Ok(v) = s.trim().parse::<u64>() {
                max_ctx = v;
            }
        }
    }

    let listener = TcpListener::bind((host.as_str(), port)).expect("bind http port");
    let eng = EngineClient::new(PathBuf::from(&socket));
    let _ = eng.ensure_connected();
    let media = vision.then(|| MediaLoader::new(PathBuf::from(&canvas_dir), canvas_cache_mb, pol, opts));
    let state = Arc::new(AppState {
        decoder_sig: super::stop_hint::signature(&tk, &sp),
        tk,
        sp,
        eng,
        media,
        metrics: Metrics::new(&model_name),
        model_name: model_name.clone(),
        max_model_len: AtomicU64::new(max_ctx),
    });

    eprintln!(
        "[ds41-http] listening on http://{host}:{port}/v1 (model={model_name}, max_context={max_ctx}, vision={}, ZERO Python)",
        if vision { "on" } else { "off" }
    );
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let st = state.clone();
            std::thread::spawn(move || handle_client(st, stream));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keepalive_pings_during_long_buffered_tool_call() {
        let base = Instant::now();
        let mut ka = KeepaliveState::new(true, base);
        let mut alive_checks = 0usize;
        let mut ping_times_ms = Vec::new();
        // Simulate 160 deltas at 100 ms each (16.0 s) while DSML tool arguments are buffered (0 content writes).
        for step in 1..=160u64 {
            let now = base + Duration::from_millis(step * 100);
            let ok = ka.check_if_due(
                now,
                false,
                || {
                    alive_checks += 1;
                    true
                },
                || {
                    ping_times_ms.push(step * 100);
                    Ok(())
                },
            );
            assert!(ok);
        }
        assert_eq!(alive_checks, 16);
        assert_eq!(ping_times_ms, vec![5_000, 10_000, 15_000]);
    }

    #[test]
    fn keepalive_cancels_once_on_disconnect_during_busy_deltas() {
        let base = Instant::now();
        let mut ka = KeepaliveState::new(true, base);
        let mut cancels = 0usize;
        let mut cancelled = false;
        let mut pings = 0usize;
        for step in 1..=100u64 {
            let now = base + Duration::from_millis(step * 100);
            if !cancelled {
                let peer_open = step < 35; // client drops at 3.5 s
                let ok = ka.check_if_due(
                    now,
                    false,
                    || peer_open,
                    || {
                        pings += 1;
                        Ok(())
                    },
                );
                if !ok {
                    cancelled = true;
                    cancels += 1;
                }
            }
        }
        assert!(cancelled);
        assert_eq!(cancels, 1);
        assert_eq!(pings, 0);
    }

    #[test]
    fn keepalive_quiet_prefill_pings_and_disconnect() {
        let base = Instant::now();
        let mut ka = KeepaliveState::new(true, base);
        let mut pings = Vec::new();
        for sec in 1..=11u64 {
            let now = base + Duration::from_secs(sec);
            let peer_open = sec < 11;
            let ok = ka.check_if_due(
                now,
                true,
                || peer_open,
                || {
                    pings.push(sec);
                    Ok(())
                },
            );
            if sec < 11 {
                assert!(ok);
            } else {
                assert!(!ok);
            }
        }
        assert_eq!(pings, vec![5, 10]);
    }

    #[test]
    fn keepalive_ordinary_text_streaming_skips_pings() {
        let base = Instant::now();
        let mut ka = KeepaliveState::new(true, base);
        let mut alive_checks = 0usize;
        let mut pings = 0usize;
        for step in 1..=120u64 {
            let now = base + Duration::from_millis(step * 100);
            ka.note_write(now);
            let ok = ka.check_if_due(
                now,
                false,
                || {
                    alive_checks += 1;
                    true
                },
                || {
                    pings += 1;
                    Ok(())
                },
            );
            assert!(ok);
        }
        assert_eq!(alive_checks, 12);
        assert_eq!(pings, 0);
    }

    #[test]
    fn prefix_count_survives_stop_and_final_count_wins() {
        let first = json!({"id": 9, "delta": [2], "prefix_hit_tokens": 482});
        let cached = reported_hits(&first, 482, 0);
        assert_eq!(cached, 482);
        assert_eq!(reported_hits(&Value::Null, 482, cached), 482);
        assert_eq!(reported_hits(&json!({"done":true,"prefix_hit_tokens":0}), 482, cached), 0);
        let old = reported_hits(&json!({"delta":[1]}), 482, 0);
        assert_eq!(old, 0);
        assert_eq!(reported_hits(&json!({"done":true,"prefix_hit_tokens":40}), 482, old), 40);
        for bad in [json!(-1), json!(483), Value::Null, json!("41")] {
            assert_eq!(reported_hits(&json!({"prefix_hit_tokens":bad}), 482, 8), 8);
        }
    }

    #[test]
    fn keepalive_non_stream_never_pings_but_detects_disconnect() {
        let base = Instant::now();
        let mut ka = KeepaliveState::new(false, base);
        let mut pings = 0usize;
        for sec in 1..=7u64 {
            let now = base + Duration::from_secs(sec);
            let ok = ka.check_if_due(
                now,
                true,
                || sec < 7,
                || {
                    pings += 1;
                    Ok(())
                },
            );
            assert_eq!(ok, sec < 7);
        }
        assert_eq!(pings, 0);
    }

    #[test]
    fn tcp_peer_alive_and_sse_ping_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).expect("connect loopback");
        let (mut server, _) = listener.accept().expect("accept loopback");
        assert!(tcp_peer_alive(&server));
        write_sse_ping(&mut server).expect("write sse ping");
        let mut buf = [0u8; 8];
        client.read_exact(&mut buf).expect("read sse ping");
        assert_eq!(&buf, b": ping\n\n");
        drop(client);
        // Wait briefly for kernel FIN delivery on loopback.
        let mut dead = false;
        for _ in 0..50 {
            if !tcp_peer_alive(&server) {
                dead = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(dead, "expected tcp_peer_alive to return false after peer close");
    }

    #[test]
    fn cli_help_exits_early_without_connecting_or_binding() {
        assert!(should_print_help(&["--help".to_string()]));
        assert!(should_print_help(&["--port".to_string(), "18888".to_string(), "-h".to_string()]));
        assert!(!should_print_help(&["--port".to_string(), "18888".to_string()]));
        let usage = ds41_http_usage();
        assert!(usage.contains("--socket"));
        assert!(usage.contains("--host"));
        assert!(usage.contains("--port"));
        assert!(usage.contains("--help"));
        // Calling run_cli with --help must return cleanly without reading tokenizer or binding a port.
        run_cli(&["--help".to_string()]);
    }

    #[test]
    fn http_expect_100_continue_and_size_guards() {
        // 1) Normal HTTP/1.1 Expect: 100-continue receives immediate 100 Continue before sending body.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let body = b"{\"prompt\":\"hello\"}";
        let th = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let hdr = format!(
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            c.write_all(hdr.as_bytes()).unwrap();
            c.flush().unwrap();
            let mut resp = [0u8; 25];
            c.read_exact(&mut resp).expect("must receive 100 Continue");
            assert_eq!(&resp, b"HTTP/1.1 100 Continue\r\n\r\n");
            c.write_all(body).unwrap();
            c.flush().unwrap();
        });
        let (mut srv, _) = listener.accept().expect("accept");
        let (method, path, got_body) = parse_http_request(&mut srv).expect("parse request");
        th.join().unwrap();
        assert_eq!(method, "POST");
        assert_eq!(path, "/tokenize");
        assert_eq!(got_body, body);

        // 2) Oversized Content-Length with Expect: 100-continue returns 413 WITHOUT emitting 100 Continue.
        let th2 = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            let hdr = format!(
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
                MAX_HTTP_BODY_BYTES + 1
            );
            c.write_all(hdr.as_bytes()).unwrap();
            c.flush().unwrap();
            let mut buf = Vec::new();
            let _ = c.read_to_end(&mut buf);
            buf
        });
        let (mut srv2, _) = listener.accept().expect("accept");
        let err = parse_http_request(&mut srv2).unwrap_err();
        assert_eq!(err.0, Some(413));
        drop(srv2);
        let wire = th2.join().unwrap();
        assert!(wire.is_empty(), "must not emit 100 Continue when Content-Length exceeds cap");

        // 3) Oversized Transfer-Encoding: chunked rejects with 413 before allocating chunk buffer.
        let th3 = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            let req = format!(
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
                MAX_HTTP_BODY_BYTES + 1
            );
            c.write_all(req.as_bytes()).unwrap();
            c.flush().unwrap();
        });
        let (mut srv3, _) = listener.accept().expect("accept");
        let err3 = parse_http_request(&mut srv3).unwrap_err();
        th3.join().unwrap();
        assert_eq!(err3.0, Some(413));

        // 4) Pipelined body bytes with Expect: 100-continue skip 100 Continue per RFC 9110 §10.1.1.
        let th4 = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            let req = format!(
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                std::str::from_utf8(body).unwrap()
            );
            c.write_all(req.as_bytes()).unwrap();
            c.flush().unwrap();
            let _ = c.shutdown(std::net::Shutdown::Write);
            let mut resp = Vec::new();
            let _ = c.read_to_end(&mut resp);
            resp
        });
        let (mut srv4, _) = listener.accept().expect("accept");
        let (_, _, got4) = parse_http_request(&mut srv4).expect("pipelined request");
        drop(srv4);
        let resp4 = th4.join().unwrap();
        assert_eq!(got4, body);
        assert!(resp4.is_empty(), "pipelined body should omit redundant 100 Continue");
    }

    #[test]
    fn incremental_stop_scan_matches_full_scan_and_utf8_boundaries() {
        let stops = vec!["<STOP>".to_string(), "结束".to_string(), "END".to_string()];
        let s = "你好世界 abcdef <STOP> tail END";
        let expected = find_earliest_stop(s, &stops);
        assert!(expected.is_some());
        // Test every byte offset (including mid-UTF-8 multibyte character offsets!) up to expected.
        for from in 0..=expected.unwrap() {
            assert_eq!(find_earliest_stop_from(s, &stops, from), expected);
        }
        // Multi-byte UTF-8 stop sequence crossing scan start boundary.
        let s2 = "前缀文本结束后缀";
        let exp2 = find_earliest_stop(s2, &stops);
        assert!(exp2.is_some());
        for from in 0..=exp2.unwrap() {
            assert_eq!(find_earliest_stop_from(s2, &stops, from), exp2);
        }
    }

    #[test]
    fn tokenize_endpoint_prompt_and_messages_parity() {
        let env_p = std::env::var("DS41_CKPT").ok().map(|d| PathBuf::from(d).join("tokenizer.json"));
        let p = env_p
            .into_iter()
            .chain([PathBuf::from("/models/DeepSeek-V4.1-Flash-1214/tokenizer.json")])
            .find(|p| p.exists());
        let Some(p) = p else { return; };
        let tk = BpeTokenizer::from_file(&p).expect("load tokenizer");
        let sp = SpecialIds::resolve(&tk).expect("resolve special ids");

        // 1) prompt with default add_special_tokens=true matches /v1/completions BOS + encode_literal
        let r1 = tokenize_request_body(&tk, &sp, None, 1_048_576, &json!({"prompt": "Hello world!"})).unwrap();
        let mut expected = vec![sp.bos];
        tk.encode_literal("Hello world!", &mut expected);
        assert_eq!(r1["count"], json!(expected.len()));
        assert_eq!(r1["tokens"], json!(expected));
        assert_eq!(r1["max_model_len"], json!(1_048_576));
        assert!(r1.get("token_strs").is_none());

        // 2) add_special_tokens=false + return_token_strs=true + messages:null fallback
        let r2 = tokenize_request_body(
            &tk,
            &sp,
            None,
            1_048_576,
            &json!({"messages": null, "prompt": "Hello", "add_special_tokens": false, "return_token_strs": true}),
        )
        .unwrap();
        let toks2 = r2["tokens"].as_array().unwrap();
        let strs2 = r2["token_strs"].as_array().unwrap();
        assert_eq!(toks2.len(), strs2.len());
        assert_ne!(toks2[0].as_i64().unwrap(), sp.bos);

        // 3) messages matches encode_chat_request bit-for-bit
        let chat_body = json!({
            "messages": [{"role": "user", "content": "1+1=?"}],
            "reasoning_effort": "none"
        });
        let r3 = tokenize_request_body(&tk, &sp, None, 1_048_576, &chat_body).unwrap();
        let cfg = parse_thinking_and_effort(&chat_body).unwrap();
        let ep = encode_chat_request(&tk, &sp, &chat_body, &cfg, None).unwrap();
        assert_eq!(r3["count"], json!(ep.ids.len()));
        assert_eq!(r3["tokens"], json!(ep.ids));

        // 4) missing prompt/text/messages returns 400
        let err = tokenize_request_body(&tk, &sp, None, 1_048_576, &json!({})).unwrap_err();
        assert_eq!(err.0, 400);
    }
}
