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
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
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

fn parse_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut r = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    if r.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Err("eof".into());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();

    let mut content_len: usize = 0;
    let mut chunked = false;
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            line.clear();
            if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let sz = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if sz == 0 {
                break;
            }
            let mut buf = vec![0u8; sz];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            body.extend_from_slice(&buf);
            line.clear();
            let _ = r.read_line(&mut line); // trailing CRLF
        }
    } else if content_len > 0 {
        if content_len > (256 << 20) {
            return Err("payload too large".into());
        }
        body.resize(content_len, 0);
        r.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, body))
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

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|st| text.find(st.as_str())).min()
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
    let mut last_done = Value::Null;
    let mut stop_hit = false;
    let mut emitted_content_len = 0usize;
    let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);

    if is_stream && write_sse_headers(stream).is_err() {
        st.eng.cancel(eng_id);
        st.metrics.record_request(&RequestSummary {
            prompt_tokens: prompt_len as u64, generation_tokens: 0, cached_tokens: 0,
            rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
            queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
            e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
        });
        return;
    }

    while let Ok(msg) = rx.recv() {
        if let Some(err) = msg.get("error").and_then(|v| v.as_str()) {
            st.metrics.inc_error();
            if !is_stream {
                write_err(stream, 500, err);
            }
            return;
        }
        if let Some(dids) = msg.get("delta").and_then(|v| v.as_array()) {
            let ids: Vec<i64> = dids.iter().filter_map(|x| x.as_i64()).collect();
            if !ids.is_empty() {
                let now = Instant::now();
                if let Some(prev) = last_tok_at {
                    st.metrics.observe_itl(now.duration_since(prev).as_secs_f64() / ids.len() as f64, ids.len() as u64);
                } else {
                    st.metrics.observe_ttft(now.duration_since(t_req).as_secs_f64());
                }
                last_tok_at = Some(now);
            }
            completion_tokens += ids.len();
            let was_in_dsml = splitter.in_dsml;
            let (rd, _cd) = splitter.push(&st.tk, &ids);
            let mut safe_cd = String::new();
            if !was_in_dsml {
                if let Some(cut) = find_earliest_stop(&splitter.content_full, &stops) {
                    splitter.content_full.truncate(cut);
                    if cut > emitted_content_len {
                        safe_cd.push_str(&splitter.content_full[emitted_content_len..cut]);
                        emitted_content_len = cut;
                    }
                    stop_hit = true;
                    finish_reason = "stop".into();
                    st.eng.cancel(eng_id);
                } else {
                    let stop_hold = if !splitter.in_dsml && max_stop_len > 1 { max_stop_len - 1 } else { 0 };
                    let dsml_safe = splitter.safe_content_len();
                    let stop_safe = splitter.content_full.len().saturating_sub(stop_hold);
                    let mut target = dsml_safe.min(stop_safe);
                    while target > emitted_content_len && !splitter.content_full.is_char_boundary(target) {
                        target -= 1;
                    }
                    if target > emitted_content_len {
                        safe_cd.push_str(&splitter.content_full[emitted_content_len..target]);
                        emitted_content_len = target;
                    }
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
                    st.eng.cancel(eng_id);
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_len as u64, generation_tokens: completion_tokens as u64, cached_tokens: 0,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
            }
            if stop_hit {
                break;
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

    let cached_tokens = last_done.get("prefix_hit_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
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
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or(1);
    let req_obj = json!({
        "prompt_ids": prompt_ids,
        "max_new": max_new,
        "stop_token_ids": [st.sp.eos],
        "temperature": temp,
        "seed": seed,
    });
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
    let mut last_done = Value::Null;
    if is_stream && write_sse_headers(stream).is_err() {
        st.eng.cancel(eng_id);
        st.metrics.record_request(&RequestSummary {
            prompt_tokens: prompt_ids.len() as u64, generation_tokens: 0, cached_tokens: 0,
            rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
            queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
            e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
        });
        return;
    }
    while let Ok(msg) = rx.recv() {
        if let Some(err) = msg.get("error").and_then(|v| v.as_str()) {
            st.metrics.inc_error();
            if !is_stream {
                write_err(stream, 500, err);
            }
            return;
        }
        if let Some(dids) = msg.get("delta").and_then(|v| v.as_array()) {
            let ids: Vec<i64> = dids.iter().filter_map(|x| x.as_i64()).collect();
            if !ids.is_empty() {
                let now = Instant::now();
                if let Some(prev) = last_tok_at {
                    st.metrics.observe_itl(now.duration_since(prev).as_secs_f64() / ids.len() as f64, ids.len() as u64);
                } else {
                    st.metrics.observe_ttft(now.duration_since(t_req).as_secs_f64());
                }
                last_tok_at = Some(now);
            }
            ctoks += ids.len();
            let mut piece = String::new();
            for &id in &ids {
                piece.push_str(&dec.push(st.tk.decode_bytes(id, true)));
            }
            text.push_str(&piece);
            if is_stream && !piece.is_empty() {
                let chunk = json!({
                    "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}],
                });
                if write_sse_event(stream, &chunk).is_err() {
                    st.eng.cancel(eng_id);
                    st.metrics.record_request(&RequestSummary {
                        prompt_tokens: prompt_ids.len() as u64, generation_tokens: ctoks as u64, cached_tokens: 0,
                        rounds: 0, drafted_tokens: 0, accepted_drafts: 0,
                        queue_ms: 0.0, prefill_ms: 0.0, decode_ms: 0.0,
                        e2e_secs: t_req.elapsed().as_secs_f64(), tool_calls: 0, finish_reason: "abort",
                    });
                    return;
                }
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
    text.push_str(&dec.flush());
    let finish_reason = if last_done.get("cancelled").and_then(|v| v.as_bool()).unwrap_or(false) {
        "abort"
    } else if ctoks >= max_new {
        "length"
    } else {
        "stop"
    };
    st.metrics.record_request(&RequestSummary {
        prompt_tokens: prompt_ids.len() as u64,
        generation_tokens: ctoks as u64,
        cached_tokens: last_done.get("prefix_hit_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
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
    if is_stream {
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
    } else {
        write_json(
            stream,
            200,
            &json!({
                "id": cmpl_id, "object": "text_completion", "created": created, "model": st.model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": ctoks, "total_tokens": prompt_ids.len() + ctoks},
            }),
        );
    }
}

fn handle_client(st: Arc<AppState>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let (method, path, body_bytes) = match parse_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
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
        _ => write_err(&mut stream, 404, &format!("unknown endpoint: {method} {path}")),
    }
}

pub fn run_cli(args: &[String]) {
    let mut socket = String::from("/tmp/ds41-serve.sock");
    let mut model_dir = String::from("/models/DeepSeek-V4.1-Flash-1214");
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

    let eng = EngineClient::new(PathBuf::from(&socket));
    let _ = eng.ensure_connected();
    let media = vision.then(|| MediaLoader::new(PathBuf::from(&canvas_dir), canvas_cache_mb, pol, opts));
    let state = Arc::new(AppState {
        tk,
        sp,
        eng,
        media,
        metrics: Metrics::new(&model_name),
        model_name: model_name.clone(),
        max_model_len: AtomicU64::new(max_ctx),
    });

    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind http port");
    eprintln!(
        "[ds41-http] listening on http://0.0.0.0:{port}/v1 (model={model_name}, max_context={max_ctx}, vision={}, ZERO Python)",
        if vision { "on" } else { "off" }
    );
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let st = state.clone();
            std::thread::spawn(move || handle_client(st, stream));
        }
    }
}
