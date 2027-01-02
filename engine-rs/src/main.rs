// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! spark-engine: unified Rust + CUDA inference engine for DeepSeek-V4.1-Flash (TP3 / TP2)
//! and Qwen4-35B-A3B (single-GPU) on NVIDIA DGX Spark (GB10 / SM_121).
#![allow(dead_code)]

mod ablate;
mod c12;
mod ds41;
mod host_memory;
mod kv_pool;
mod mm_canvas;
mod pcache_core;
mod pcache_golden;
mod qwen;
mod readahead;
mod rtorch;
mod sampling;
mod serve_conns;
mod tp;

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(cmd) = args.get(1).filter(|c| c.starts_with("qwen-") && *c != "qwen-clamp-test") {
        let needed = match cmd.as_str() {
            "qwen-check" | "qwen-pcache-selftest" => 3,
            "qwen-serve" | "qwen-gen" | "qwen-spec" | "qwen-batch" | "qwen-feed" => 4,
            "qwen-refusal-dir" | "qwen-mm-tail" | "qwen-step" | "qwen-step-batch" => 6,
            "qwen-vision-probe" => 8,
            _ => {
                eprintln!("unknown Qwen4 command {cmd}");
                std::process::exit(2);
            }
        };
        if args.len() < needed || (cmd == "qwen-check" && args.len() != needed) {
            eprintln!("usage: spark-engine {cmd} <Qwen4 checkpoint> ...");
            std::process::exit(2);
        }
        let dir = &args[2];
        if matches!(cmd.as_str(), "qwen-check" | "qwen-serve") {
            if let Err(err) = qwen::cfg::check_serving_precision() {
                eprintln!("[qwen4] {err}");
                std::process::exit(2);
            }
        }
        if let Err(err) = qwen::cfg::init(Path::new(dir)) {
            eprintln!("[qwen4] {dir}: {err}");
            std::process::exit(2);
        }
        if cmd == "qwen-check" {
            println!("[qwen4] {} configuration accepted", qwen::cfg::get().model_type);
            return;
        }
    }
    // Keep non-serving DS model runs on the service rounding policy.
    // The isolated operator benchmark can still reproduce historical Lt results.
    if matches!(args.get(1).map(String::as_str), Some(
        "ds41-bench" | "ds41-golden" | "ds41-dspark-golden" | "ds41-prefill-kl"
        | "ds41-spec" | "ds41-ckpt-test" | "ds41-refusal-dir" | "ds41-feed"
    )) {
        ds41::profile::require_woa_bf16();
    }
    tp::set_fp32_accum(); // enforce FP32 accumulation on FP16/BF16 cuBLAS GEMMs
    match args.get(1).map(String::as_str) {
        // ---- DeepSeek-V4.1-Flash (TP3 / TP2) ----
        Some("ds41-serve") => ds41::serve::serve(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4])),
        Some("ds41-http") => ds41::http::serve_http(&args[2..]),
        Some("ds41-bench") => ds41::probe::bench(
            Path::new(&args[2]), &args[3],
            args[4].parse().expect("prompt_len"),
            args[5].parse().expect("decode_n"),
            args.get(6).map_or(2048, |v| v.parse().expect("chunk")),
        ),
        Some("ds41-golden") => ds41::probe::golden(
            Path::new(&args[2]), Path::new(&args[3]), &args[4], Path::new(&args[5]),
            args.get(6).map_or(4, |v| v.parse().expect("decode_tail")),
        ),
        Some("ds41-dspark-golden") => ds41::probe::dspark_golden(Path::new(&args[2]), &args[3], Path::new(&args[4])),
        Some("ds41-prefill-kl") => ds41::probe::prefill_kl(
            Path::new(&args[2]), &args[3], &args[4], Path::new(&args[5]),
            args.get(6).map_or(16384, |v| v.parse().expect("chunk")),
        ),
        Some("ds41-spec") => ds41::probe::spec(
            Path::new(&args[2]), &args[3], Path::new(&args[4]),
            args[5].parse().expect("n_new"),
            args.get(6).map_or(0.0, |v| v.parse().expect("temperature")),
        ),
        Some("ds41-ckpt-test") => ds41::probe::ckpt_test(
            Path::new(&args[2]), &args[3],
            args[4].parse().expect("p"),
            args.get(5).map_or(4096, |v| v.parse().expect("len")),
        ),
        Some("ds41-shard") => ds41::shard::shard(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().unwrap(), args[5].parse().unwrap()),
        Some("ds41-shard-mtp") => ds41::shard::shard_mtp(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().expect("rank"), args[5].parse().expect("world")),
        Some("ds41-shard-pack") => ds41::shard::shard_pack(Path::new(&args[2])),
        Some("ds41-shard-experts-mx") => ds41::shard::shard_experts_mx(Path::new(&args[2])),
        Some("ds41-kernel-test") => ds41::kern::test(Path::new(&args[2])),
        Some("ds41-gemv-bench") => ds41::kern::gemv_bench(),
        Some("ds41-gemm-bench") => ds41::kern::gemm_bench(),
        Some("ds41-pf-l1-bench") => ds41::kern::pf_l1_bench(),
        Some("ds41-attn-bench") => ds41::kern::attn_bench(),
        Some("ds41-ar-bench") => ds41::probe::ar_bench(),
        Some("ds41-vision-probe") => ds41::vision::probe(&args),
        Some("ds41-hash-check") => ds41::probe::hash_check(Path::new(&args[2])),
        Some("ds41-refusal-dir") => ds41::probe::refusal_dir(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4]), Path::new(&args[5]), Path::new(&args[6])),
        Some("ds41-clamp-test") => ds41::probe::clamp_norm_test(),
        Some("ds41-feed") => ds41::probe::feed(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4])),

        // ---- Qwen4-35B-A3B ----
        Some("qwen-serve") => qwen::serve::serve(Path::new(&args[2]), Path::new(&args[3])),
        Some("qwen-vision-probe") => qwen::vision::probe(
            Path::new(&args[2]), &args[3],
            args[4].parse().unwrap(), args[5].parse().unwrap(), args[6].parse().unwrap(), &args[7],
        ),
        Some("qwen-mm-tail") => qwen::vision::mm_tail(Path::new(&args[2]), &args[3], args[4].parse().unwrap(), &args[5]),
        Some("qwen-spec") => qwen::probe::spec(
            Path::new(&args[2]), Path::new(&args[3]),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(128),
            args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3),
        ),
        Some("qwen-pcache-selftest") => qwen::probe::pcache_selftest(Path::new(&args[2])),
        Some("qwen-refusal-dir") => qwen::probe::refusal_dir(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4]), Path::new(&args[5])),
        Some("qwen-feed") => qwen::probe::feed(Path::new(&args[2]), Path::new(&args[3])),
        Some("qwen-clamp-test") => qwen::probe::clamp_test(),
        Some("qwen-batch") => qwen::probe::batch(
            Path::new(&args[2]), &args[3],
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(60),
            args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3),
        ),
        Some("qwen-step-batch") => qwen::probe::step_batch(Path::new(&args[2]), &args[3], args[4].parse().expect("tail"), &args[5]),
        Some("qwen-step") => qwen::probe::step_bench(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().expect("tail"), &args[5]),
        Some("qwen-gen") => qwen::probe::gen(
            Path::new(&args[2]), Path::new(&args[3]),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32),
            args.get(5).map(Path::new),
        ),

        // ---- Shared infrastructure probes ----
        Some("pcache-golden") => pcache_golden::run(Path::new(&args[2])),
        Some("sampling-probe") => sampling::probe(),
        Some("gumbel-fused-probe") => sampling::fused_probe(),
        Some("clamp-test") => ablate::clamp_test(),
        Some("owned-graph-probe") => tp::graph::owned_probe(),
        Some("graph-workspace-probe") => tp::graph::workspace_probe(),
        Some("graph-churn-probe") => tp::graph::churn_probe(),
        Some("tp-arn-probe") => tp::arn_probe(Path::new(&args[2]), args.get(3).map_or(5120, |v| v.parse().expect("dim"))),
        Some("tp-rsag-probe") => tp::rsag_probe(Path::new(&args[2]), args.get(3).map_or(4096, |v| v.parse().unwrap()), args.get(4).map_or(4096, |v| v.parse().unwrap())),
        Some("tp-network-probe") => tp::network_probe(Path::new(&args[2])),

        _ => {
            eprintln!("usage: spark-engine <ds41-serve|ds41-bench|ds41-golden|ds41-kernel-test|qwen-check|qwen-serve|qwen-gen|pcache-golden|...> ...");
            std::process::exit(2);
        }
    }
    tp::shutdown();
}
