//! Prometheus text exposition (`/metrics`) for `ds41-http`.
//!
//! Exports `vllm:*` counters/gauges/histograms (matching vLLM v1 and the legacy Python frontend
//! so Prometheus, Grafana, and sparkDash work unchanged) alongside `glm53_*` engine gauges.

use serde_json::Value;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
const ITL_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0,
    40.0, 80.0,
];
const LAT_BUCKETS: &[f64] = &[
    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0,
    480.0, 960.0, 1920.0, 7680.0,
];
const TOK_BUCKETS: &[f64] = &[
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
    50000.0, 100000.0, 200000.0, 500000.0, 1000000.0,
];

#[derive(Clone)]
struct Histogram {
    bounds: &'static [f64],
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Self { bounds, counts: vec![0; bounds.len()], sum: 0.0, n: 0 }
    }

    fn observe(&mut self, v: f64, times: u64) {
        if !v.is_finite() || times == 0 {
            return;
        }
        let v = v.max(0.0);
        for (i, &ub) in self.bounds.iter().enumerate() {
            if v <= ub {
                self.counts[i] = self.counts[i].saturating_add(times);
                break;
            }
        }
        self.sum += v * (times as f64);
        self.n = self.n.saturating_add(times);
    }

    fn render(&self, out: &mut String, name: &str, help: &str, lab: &str, int_le: bool) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut acc = 0u64;
        for (&ub, &c) in self.bounds.iter().zip(&self.counts) {
            acc = acc.saturating_add(c);
            if int_le {
                let _ = writeln!(out, "{name}_bucket{{{lab},le=\"{}\"}} {acc}", ub as u64);
            } else {
                let _ = writeln!(out, "{name}_bucket{{{lab},le=\"{ub}\"}} {acc}");
            }
        }
        let _ = writeln!(out, "{name}_bucket{{{lab},le=\"+Inf\"}} {}", self.n);
        let _ = writeln!(out, "{name}_sum{{{lab}}} {}", self.sum);
        let _ = writeln!(out, "{name}_count{{{lab}}} {}", self.n);
    }
}

#[derive(Default)]
struct Counters {
    prompt_tokens: u64,
    generation_tokens: u64,
    prefix_cache_queries: u64,
    prefix_cache_hits: u64,
    prompt_tokens_cached: u64,
    spec_drafts: u64,
    spec_draft_tokens: u64,
    spec_accepted_tokens: u64,
    requests: u64,
    errors: u64,
    prefill_seconds: f64,
    decode_seconds: f64,
    tool_calls: u64,
    finish_stop: u64,
    finish_length: u64,
    finish_abort: u64,
    finish_tool_calls: u64,
}

struct HistSet {
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    queue: Histogram,
    prefill: Histogram,
    decode: Histogram,
    prompt_tokens: Histogram,
    generation_tokens: Histogram,
}

impl HistSet {
    fn new() -> Self {
        Self {
            ttft: Histogram::new(TTFT_BUCKETS),
            itl: Histogram::new(ITL_BUCKETS),
            e2e: Histogram::new(LAT_BUCKETS),
            queue: Histogram::new(LAT_BUCKETS),
            prefill: Histogram::new(LAT_BUCKETS),
            decode: Histogram::new(LAT_BUCKETS),
            prompt_tokens: Histogram::new(TOK_BUCKETS),
            generation_tokens: Histogram::new(TOK_BUCKETS),
        }
    }
}

struct Inner {
    c: Counters,
    h: HistSet,
}

pub struct Metrics {
    lab: String,
    inner: Mutex<Inner>,
    inflight: AtomicU64,
    last_max_seqs: AtomicU64,
}

pub struct InflightGuard<'a>(&'a Metrics);

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct RequestSummary<'a> {
    pub prompt_tokens: u64,
    pub generation_tokens: u64,
    pub cached_tokens: u64,
    pub rounds: u64,
    pub drafted_tokens: u64,
    pub accepted_drafts: u64,
    pub queue_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub e2e_secs: f64,
    pub tool_calls: u64,
    pub finish_reason: &'a str,
}

fn escape_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Unwrap `{"id": ..., "stats": { ... }}` from `ds41-serve` (or accept a flat stats object).
pub fn unwrap_stats(v: &Value) -> &Value {
    v.get("stats").filter(|x| x.is_object()).unwrap_or(v)
}

impl Metrics {
    pub fn new(model_name: &str) -> Self {
        let escaped = escape_label(model_name);
        Self {
            lab: format!("model_name=\"{escaped}\",engine=\"0\""),
            inner: Mutex::new(Inner { c: Counters::default(), h: HistSet::new() }),
            inflight: AtomicU64::new(0),
            last_max_seqs: AtomicU64::new(8),
        }
    }

    pub fn track_inflight(&self) -> InflightGuard<'_> {
        self.inflight.fetch_add(1, Ordering::Relaxed);
        InflightGuard(self)
    }

    pub fn inc_error(&self) {
        let mut g = self.inner.lock().unwrap();
        g.c.errors = g.c.errors.saturating_add(1);
    }

    pub fn observe_ttft(&self, secs: f64) {
        let mut g = self.inner.lock().unwrap();
        g.h.ttft.observe(secs, 1);
    }

    pub fn observe_itl(&self, per_tok_secs: f64, n_tokens: u64) {
        if n_tokens == 0 {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        g.h.itl.observe(per_tok_secs, n_tokens);
    }

    pub fn record_request(&self, s: &RequestSummary<'_>) {
        let mut g = self.inner.lock().unwrap();
        g.c.prompt_tokens = g.c.prompt_tokens.saturating_add(s.prompt_tokens);
        g.c.generation_tokens = g.c.generation_tokens.saturating_add(s.generation_tokens);
        g.c.prefix_cache_queries = g.c.prefix_cache_queries.saturating_add(s.prompt_tokens);
        g.c.prefix_cache_hits = g.c.prefix_cache_hits.saturating_add(s.cached_tokens);
        g.c.prompt_tokens_cached = g.c.prompt_tokens_cached.saturating_add(s.cached_tokens);
        g.c.spec_drafts = g.c.spec_drafts.saturating_add(s.rounds);
        g.c.spec_draft_tokens = g.c.spec_draft_tokens.saturating_add(s.drafted_tokens);
        g.c.spec_accepted_tokens = g.c.spec_accepted_tokens.saturating_add(s.accepted_drafts);
        g.c.requests = g.c.requests.saturating_add(1);
        g.c.tool_calls = g.c.tool_calls.saturating_add(s.tool_calls);
        if s.prefill_ms.is_finite() && s.prefill_ms > 0.0 {
            g.c.prefill_seconds += s.prefill_ms / 1000.0;
        }
        if s.decode_ms.is_finite() && s.decode_ms > 0.0 {
            g.c.decode_seconds += s.decode_ms / 1000.0;
        }
        match s.finish_reason {
            "length" => g.c.finish_length = g.c.finish_length.saturating_add(1),
            "abort" => g.c.finish_abort = g.c.finish_abort.saturating_add(1),
            "tool_calls" => g.c.finish_tool_calls = g.c.finish_tool_calls.saturating_add(1),
            _ => g.c.finish_stop = g.c.finish_stop.saturating_add(1),
        }
        g.h.e2e.observe(s.e2e_secs, 1);
        g.h.queue.observe(s.queue_ms / 1000.0, 1);
        g.h.prefill.observe(s.prefill_ms / 1000.0, 1);
        g.h.decode.observe(s.decode_ms / 1000.0, 1);
        g.h.prompt_tokens.observe(s.prompt_tokens as f64, 1);
        g.h.generation_tokens.observe(s.generation_tokens as f64, 1);
    }

    pub fn render(&self, stats_raw: Option<&Value>) -> String {
        let lab = &self.lab;
        let stats = stats_raw.map(unwrap_stats);
        let up = stats.is_some();

        let (running, waiting, kv_perc) = if let Some(s) = stats {
            let max_seqs = s.get("max_seqs").and_then(|v| v.as_u64()).unwrap_or(0);
            if max_seqs > 0 {
                self.last_max_seqs.store(max_seqs, Ordering::Relaxed);
            }
            let running = s.get("running").and_then(|v| v.as_u64()).unwrap_or(0);
            let waiting = s.get("waiting").and_then(|v| v.as_u64()).unwrap_or(0);
            let kv_active = s.get("kv_active_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let kv_budget = s.get("kv_budget_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let kv_perc = kv_active as f64 / kv_budget.max(1) as f64;
            (running, waiting, kv_perc)
        } else {
            let inflight = self.inflight.load(Ordering::Relaxed);
            let max_seqs = self.last_max_seqs.load(Ordering::Relaxed).max(1);
            (inflight.min(max_seqs), inflight.saturating_sub(max_seqs), 0.0)
        };

        let mut out = String::with_capacity(8192);
        let push_u64 = |out: &mut String, name: &str, help: &str, typ: &str, val: u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {typ}");
            let _ = writeln!(out, "{name}{{{lab}}} {val}");
        };
        let push_f64 = |out: &mut String, name: &str, help: &str, typ: &str, val: f64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {typ}");
            let _ = writeln!(out, "{name}{{{lab}}} {val}");
        };

        push_u64(&mut out, "vllm:num_requests_running", "Number of requests in model execution batches (admitted sequences).", "gauge", running);
        push_u64(&mut out, "vllm:num_requests_waiting", "Number of requests waiting to be processed.", "gauge", waiting);
        push_f64(&mut out, "vllm:kv_cache_usage_perc", "KV-cache usage: tokens held by active sequence stores / KV budget (0..1).", "gauge", kv_perc);

        let kv_preemptions = stats
            .and_then(|s| s.get("kv_preemptions").and_then(|v| v.as_u64()))
            .unwrap_or(0);

        {
            let g = self.inner.lock().unwrap();
            let c = &g.c;
            push_u64(&mut out, "vllm:prompt_tokens_total", "Number of prefill tokens processed.", "counter", c.prompt_tokens);
            push_u64(&mut out, "vllm:generation_tokens_total", "Number of generation tokens processed.", "counter", c.generation_tokens);
            push_u64(&mut out, "vllm:prefix_cache_queries_total", "Prefix cache queries, in terms of number of queried tokens.", "counter", c.prefix_cache_queries);
            push_u64(&mut out, "vllm:prefix_cache_hits_total", "Prefix cache hits, in terms of number of cached tokens.", "counter", c.prefix_cache_hits);
            push_u64(&mut out, "vllm:prompt_tokens_cached_total", "Number of cached prompt tokens (reused from a sequence store).", "counter", c.prompt_tokens_cached);
            push_u64(&mut out, "vllm:num_preemptions_total", "Cumulative number of preemptions (prefilling requests returned to the queue under KV pressure).", "counter", kv_preemptions);
            push_u64(&mut out, "vllm:spec_decode_num_drafts_total", "Number of speculative verification rounds.", "counter", c.spec_drafts);
            push_u64(&mut out, "vllm:spec_decode_num_draft_tokens_total", "Number of draft tokens proposed for verification.", "counter", c.spec_draft_tokens);
            push_u64(&mut out, "vllm:spec_decode_num_accepted_tokens_total", "Number of accepted draft tokens.", "counter", c.spec_accepted_tokens);
            push_u64(&mut out, "glm53_requests_total", "Finished generations (all endpoints).", "counter", c.requests);
            push_u64(&mut out, "glm53_errors_total", "Requests answered with an error.", "counter", c.errors);
            push_f64(&mut out, "glm53_prefill_seconds_total", "Engine prefill wall time summed over requests.", "counter", c.prefill_seconds);
            push_f64(&mut out, "glm53_decode_seconds_total", "Engine decode wall time summed over requests.", "counter", c.decode_seconds);
            push_u64(&mut out, "glm53_tool_calls_total", "Tool calls parsed from model output.", "counter", c.tool_calls);

            let _ = writeln!(out, "# HELP vllm:request_success_total Count of successfully processed requests.");
            let _ = writeln!(out, "# TYPE vllm:request_success_total counter");
            let _ = writeln!(out, "vllm:request_success_total{{{lab},finished_reason=\"stop\"}} {}", c.finish_stop);
            let _ = writeln!(out, "vllm:request_success_total{{{lab},finished_reason=\"length\"}} {}", c.finish_length);
            let _ = writeln!(out, "vllm:request_success_total{{{lab},finished_reason=\"abort\"}} {}", c.finish_abort);
            let _ = writeln!(out, "vllm:request_success_total{{{lab},finished_reason=\"tool_calls\"}} {}", c.finish_tool_calls);

            g.h.ttft.render(&mut out, "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.", lab, false);
            g.h.itl.render(&mut out, "vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds.", lab, false);
            g.h.e2e.render(&mut out, "vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.", lab, false);
            g.h.queue.render(&mut out, "vllm:request_queue_time_seconds", "Histogram of time spent waiting for a sequence slot.", lab, false);
            g.h.prefill.render(&mut out, "vllm:request_prefill_time_seconds", "Histogram of time spent in prefill.", lab, false);
            g.h.decode.render(&mut out, "vllm:request_decode_time_seconds", "Histogram of time spent in decode.", lab, false);
            g.h.prompt_tokens.render(&mut out, "vllm:request_prompt_tokens", "Number of prefill tokens processed.", lab, true);
            g.h.generation_tokens.render(&mut out, "vllm:request_generation_tokens", "Number of generation tokens processed.", lab, true);
        }

        push_u64(&mut out, "glm53_engine_stats_up", "1 if the engine answered the stats request for this scrape.", "gauge", u64::from(up));
        if let Some(s) = stats {
            let u = |k: &str| s.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
            let b = |k: &str| u64::from(s.get(k).and_then(|v| v.as_bool()).unwrap_or(false));
            push_u64(&mut out, "glm53_decoding_sequences", "Admitted sequences currently decoding (others are prefilling).", "gauge", u("decoding"));
            push_u64(&mut out, "glm53_max_sequences", "Configured concurrent sequence limit.", "gauge", u("max_seqs"));
            push_u64(&mut out, "glm53_sequence_stores", "Live sequence stores (active + cached prefixes).", "gauge", u("stores"));
            push_u64(&mut out, "glm53_max_sequence_stores", "Configured store limit.", "gauge", u("max_stores"));
            push_u64(&mut out, "glm53_kv_allocated_tokens", "KV tokens allocated to all live stores (incl. idle cached prefixes).", "gauge", u("kv_allocated_tokens"));
            push_u64(&mut out, "glm53_kv_active_tokens", "KV tokens allocated to stores of admitted sequences.", "gauge", u("kv_active_tokens"));
            push_u64(&mut out, "glm53_kv_budget_tokens", "KV budget in tokens.", "gauge", u("kv_budget_tokens"));
            push_u64(&mut out, "glm53_batched_verify", "1 if multi-sequence batched verification is enabled.", "gauge", b("batch"));
            push_u64(&mut out, "glm53_kv_pressure", "1 while active sequences are under KV growth pressure (admission paused).", "gauge", b("kv_pressure"));
            push_u64(&mut out, "glm53_kv_pressure_events_total", "Cumulative KV pressure episodes entered under concurrent load.", "counter", u("kv_pressure_events"));
            push_u64(&mut out, "glm53_kv_preemptions_total", "Cumulative prefilling requests preempted back to the queue under KV pressure.", "counter", u("kv_preemptions"));
            push_u64(&mut out, "glm53_kv_aborts_total", "Cumulative sequences aborted to break an all-blocked KV pool deadlock.", "counter", u("kv_aborts"));

            let f = |k: &str| s.get(k).and_then(|v| v.as_f64()).filter(|x| x.is_finite()).unwrap_or(0.0);
            push_u64(&mut out, "spark_decode_rounds_total", "Total speculative decode verification rounds executed by the engine.", "counter", u("decode_rounds"));
            push_f64(&mut out, "spark_decode_round_seconds_total", "Cumulative wall-clock seconds spent in decode verification rounds.", "counter", f("decode_round_seconds_total"));
            push_f64(&mut out, "spark_decode_round_ewma_ms", "Exponentially weighted moving average decode round latency in milliseconds.", "gauge", f("decode_round_ewma_ms"));
            push_f64(&mut out, "spark_decode_plan_host_seconds_total", "Cumulative host CPU seconds spent in plan_verify_trees (lookup + spec tree planning).", "counter", f("decode_plan_host_seconds_total"));
            push_f64(&mut out, "spark_decode_plan_host_ewma_ms", "EWMA host CPU time of plan_verify_trees in milliseconds (healthy < 0.5 ms).", "gauge", f("decode_plan_host_ewma_ms"));
            push_f64(&mut out, "spark_decode_plan_host_max_ms", "Peak observed host CPU time of plan_verify_trees in milliseconds.", "gauge", f("decode_plan_host_max_ms"));

            if let Some(ed) = s.get("engram_dist").and_then(|v| v.as_object()) {
                let eu = |k: &str| ed.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
                push_u64(&mut out, "spark_engram_dist_zero_rpc_calls_total", "Decode/verify Engram gathers completed locally without any peer RPC.", "counter", eu("zero_rpc_calls"));
                push_u64(&mut out, "spark_engram_dist_hot_decode_hits_total", "Engram rows served from the per-node 64 MiB hot-decode replica.", "counter", eu("hot_decode_hits"));
                push_u64(&mut out, "spark_engram_dist_mincore_hits_total", "Engram rows served via mincore-guarded local OS page-cache bypass.", "counter", eu("mincore_hits"));
                push_u64(&mut out, "spark_engram_dist_remote_rows_total", "Engram rows fetched over peer TCP RPC.", "counter", eu("remote_rows"));
                push_u64(&mut out, "spark_engram_dist_remote_fallbacks_total", "Engram rows fallen back to local NVMe due to peer RPC errors.", "counter", eu("remote_fallbacks"));
            }
            if let Some(cp) = s.get("ckv_paged").and_then(|v| v.as_object()) {
                let cu = |k: &str| cp.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
                let cb = |k: &str| u64::from(cp.get(k).and_then(|v| v.as_bool()).unwrap_or(false));
                push_u64(&mut out, "spark_ckv_paged_cache_mb", "Shared GPU LRU ckv page cache size in MiB.", "gauge", cu("cache_mb"));
                push_u64(&mut out, "spark_ckv_paged_io_uring", "1 if Linux io_uring O_DIRECT backend is active for Paged-CKV.", "gauge", cb("using_uring"));
                push_u64(&mut out, "spark_ckv_paged_fast_hit_calls_total", "Index-source remap calls resolved with zero NVMe reads.", "counter", cu("fast_hit_calls"));
                push_u64(&mut out, "spark_ckv_paged_miss_calls_total", "Index-source remap calls that triggered synchronous NVMe miss reads.", "counter", cu("miss_calls"));
                push_u64(&mut out, "spark_ckv_paged_pages_read_total", "8-row ckv pages read synchronously from NVMe on cache miss.", "counter", cu("pages_read"));
                push_u64(&mut out, "spark_ckv_paged_pages_written_total", "Dirty 8-row ckv pages flushed to NVMe swap.", "counter", cu("pages_written"));
                push_u64(&mut out, "spark_ckv_paged_evictions_total", "Total ckv GPU LRU page evictions.", "counter", cu("evictions"));
                push_u64(&mut out, "spark_ckv_paged_ssd_read_bytes_total", "Total NVMe bytes read by Paged-CKV.", "counter", cu("ssd_read_bytes"));
                push_u64(&mut out, "spark_ckv_paged_ssd_write_bytes_total", "Total NVMe bytes written by Paged-CKV.", "counter", cu("ssd_write_bytes"));
                push_u64(&mut out, "spark_ckv_paged_l2_mb", "Per-rank Striped Peer L2 host-RAM cache size in MiB.", "gauge", cu("l2_mb"));
                push_u64(&mut out, "spark_ckv_paged_l2_hits_total", "L1 miss ckv pages resolved from Striped Peer L2 RAM (local + remote).", "counter", cu("l2_hits"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_vllm_and_engine_metrics_from_wrapped_serve_stats() {
        let m = Metrics::new("DeepSeek-V4.1-Flash-1214");
        m.observe_ttft(0.18);
        m.observe_itl(0.015, 4);
        m.record_request(&RequestSummary {
            prompt_tokens: 1200,
            generation_tokens: 64,
            cached_tokens: 900,
            rounds: 16,
            drafted_tokens: 80,
            accepted_drafts: 48,
            queue_ms: 5.0,
            prefill_ms: 150.0,
            decode_ms: 600.0,
            e2e_secs: 0.78,
            tool_calls: 2,
            finish_reason: "tool_calls",
        });
        m.inc_error();

        let wrapped = json!({
            "id": 7,
            "stats": {
                "running": 2,
                "waiting": 1,
                "decoding": 1,
                "max_seqs": 8,
                "stores": 8,
                "max_stores": 8,
                "kv_allocated_tokens": 60000,
                "kv_active_tokens": 50000,
                "kv_budget_tokens": 200000,
                "kv_pressure": true,
                "kv_pressure_events": 3,
                "kv_preemptions": 4,
                "kv_aborts": 1,
                "batch": false,
                "decode_rounds": 120,
                "decode_round_seconds_total": 4.86,
                "decode_round_ewma_ms": 40.5,
                "decode_plan_host_seconds_total": 0.018,
                "decode_plan_host_ewma_ms": 0.15,
                "decode_plan_host_max_ms": 0.42,
                "engram_dist": {
                    "zero_rpc_calls": 200,
                    "hot_decode_hits": 1500,
                    "mincore_hits": 80,
                    "remote_rows": 12,
                    "remote_fallbacks": 0
                },
                "max_context": 1048576
            }
        });
        let text = m.render(Some(&wrapped));
        let lab = r#"model_name="DeepSeek-V4.1-Flash-1214",engine="0""#;
        assert!(text.contains(&format!("spark_decode_rounds_total{{{lab}}} 120\n")));
        assert!(text.contains(&format!("spark_decode_round_ewma_ms{{{lab}}} 40.5\n")));
        assert!(text.contains(&format!("spark_decode_plan_host_ewma_ms{{{lab}}} 0.15\n")));
        assert!(text.contains(&format!("spark_decode_plan_host_max_ms{{{lab}}} 0.42\n")));
        assert!(text.contains(&format!("spark_engram_dist_zero_rpc_calls_total{{{lab}}} 200\n")));
        assert!(text.contains(&format!("spark_engram_dist_remote_rows_total{{{lab}}} 12\n")));
        assert!(text.contains(&format!("vllm:num_requests_running{{{lab}}} 2\n")));
        assert!(text.contains(&format!("vllm:num_requests_waiting{{{lab}}} 1\n")));
        assert!(text.contains(&format!("vllm:kv_cache_usage_perc{{{lab}}} 0.25\n")));
        assert!(text.contains(&format!("vllm:prompt_tokens_total{{{lab}}} 1200\n")));
        assert!(text.contains(&format!("vllm:generation_tokens_total{{{lab}}} 64\n")));
        assert!(text.contains(&format!("vllm:prefix_cache_queries_total{{{lab}}} 1200\n")));
        assert!(text.contains(&format!("vllm:prefix_cache_hits_total{{{lab}}} 900\n")));
        assert!(text.contains(&format!("vllm:prompt_tokens_cached_total{{{lab}}} 900\n")));
        assert!(text.contains(&format!("vllm:num_preemptions_total{{{lab}}} 4\n")));
        assert!(text.contains(&format!("vllm:spec_decode_num_drafts_total{{{lab}}} 16\n")));
        assert!(text.contains(&format!("vllm:spec_decode_num_draft_tokens_total{{{lab}}} 80\n")));
        assert!(text.contains(&format!("vllm:spec_decode_num_accepted_tokens_total{{{lab}}} 48\n")));
        assert!(text.contains(&format!("vllm:request_success_total{{{lab},finished_reason=\"tool_calls\"}} 1\n")));
        assert!(text.contains(&format!("glm53_engine_stats_up{{{lab}}} 1\n")));
        assert!(text.contains(&format!("glm53_decoding_sequences{{{lab}}} 1\n")));
        assert!(text.contains(&format!("glm53_kv_active_tokens{{{lab}}} 50000\n")));
        assert!(text.contains(&format!("glm53_kv_pressure{{{lab}}} 1\n")));
        assert!(text.contains(&format!("glm53_errors_total{{{lab}}} 1\n")));
        assert!(text.contains(&format!("glm53_tool_calls_total{{{lab}}} 2\n")));
        assert!(text.contains(&format!("vllm:time_to_first_token_seconds_count{{{lab}}} 1\n")));
        assert!(text.contains(&format!("vllm:inter_token_latency_seconds_count{{{lab}}} 4\n")));
        assert!(text.contains(&format!("vllm:request_prompt_tokens_bucket{{{lab},le=\"2000\"}} 1\n")));
        assert!(text.contains(&format!("vllm:request_prompt_tokens_bucket{{{lab},le=\"1000\"}} 0\n")));
    }

    #[test]
    fn offline_engine_falls_back_to_inflight_estimate() {
        let m = Metrics::new("test-model");
        let _g1 = m.track_inflight();
        let _g2 = m.track_inflight();
        let text = m.render(None);
        let lab = r#"model_name="test-model",engine="0""#;
        assert!(text.contains(&format!("glm53_engine_stats_up{{{lab}}} 0\n")));
        assert!(text.contains(&format!("vllm:num_requests_running{{{lab}}} 2\n")));
        assert!(text.contains(&format!("vllm:num_requests_waiting{{{lab}}} 0\n")));
    }
}
