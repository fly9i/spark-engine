// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Build script for spark-engine (pure-Rust + CUDA 13.5, zero LibTorch/Python dependencies).
use std::env;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::process::Command;

fn cache_dir() -> String {
    let d = format!("{}/target/obj-cache", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn headers_hash(extra: &str) -> u64 {
    let mut names: Vec<_> = std::fs::read_dir("shim")
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("cuh") | Some("h") | Some("hpp")))
        .collect();
    names.sort();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for n in &names {
        println!("cargo:rerun-if-changed={}", n.display());
        std::fs::read(n).unwrap().hash(&mut h);
    }
    extra.hash(&mut h);
    h.finish()
}

fn cached_object(source: &str, flags: &[String], hh: u64) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::read(source).unwrap().hash(&mut h);
    flags.hash(&mut h);
    hh.hash(&mut h);
    let stem = Path::new(source).file_stem().unwrap().to_str().unwrap();
    format!("{}/{}-{:016x}.o", cache_dir(), stem, h.finish())
}

fn compile_all(jobs: &[(String, Vec<String>, String, String)]) {
    let par: usize = env::var("BUILD_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let todo: Vec<_> = jobs.iter().filter(|j| !Path::new(&j.3).exists()).collect();
    for batch in todo.chunks(par) {
        let children: Vec<_> = batch
            .iter()
            .map(|(prog, flags, src, obj)| {
                let tmp = format!("{obj}.{}.tmp", std::process::id());
                let child = Command::new(prog)
                    .args(flags)
                    .args(["-c", src.as_str(), "-o", tmp.as_str()])
                    .spawn()
                    .expect("compiler");
                (child, tmp, obj.clone(), src.clone())
            })
            .collect();
        for (mut c, tmp, obj, src) in children {
            assert!(c.wait().unwrap().success(), "compilation of {src} failed");
            std::fs::rename(&tmp, &obj).unwrap();
        }
    }
}

fn main() {
    let out = env::var("OUT_DIR").unwrap();
    let nccl_in = "../third_party/nccl/nccl.h.in";
    let header = std::fs::read_to_string(nccl_in)
        .expect("missing ../third_party/nccl/nccl.h.in — run scripts/fetch-deps.sh first")
        .replace("${nccl:Major}", "2")
        .replace("${nccl:Minor}", "29")
        .replace("${nccl:Patch}", "7")
        .replace("${nccl:Suffix}", "")
        .replace("${nccl:Version}", "22907");
    std::fs::write(format!("{out}/nccl.h"), &header).expect("generate NCCL header");
    println!("cargo:rerun-if-changed={nccl_in}");
    println!("cargo:rerun-if-env-changed=SPARK_CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=SPARK_CUDA_ARCH");

    let cuda_root = env::var("SPARK_CUDA_ROOT")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| env::var("CUDA_HOME").ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| {
            if Path::new("/usr/local/cuda-13.5/bin/nvcc").exists() {
                "/usr/local/cuda-13.5".into()
            } else if Path::new("/usr/local/cuda-13.0/bin/nvcc").exists() {
                "/usr/local/cuda-13.0".into()
            } else {
                "/usr/local/cuda".into()
            }
        });
    let arch = env::var("SPARK_CUDA_ARCH").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "121".into());
    let nvcc = format!("{cuda_root}/bin/nvcc");
    let nvcc_ver = Command::new(&nvcc)
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let hh = headers_hash(&format!("{header}\n{cuda_root}\n{arch}\n{nvcc_ver}"));

    let cxx: Vec<String> = ["-O2", "-std=c++17", "-fPIC"]
        .iter()
        .map(|s| s.to_string())
        .chain([format!("-I{out}"), format!("-I{cuda_root}/include")])
        .collect();
    let nv: Vec<String> = ["-O3", "-std=c++17", "-Xcompiler", "-fPIC", "--fmad=false"]
        .iter()
        .map(|s| s.to_string())
        .chain([format!("-gencode=arch=compute_{arch},code=sm_{arch}")])
        .collect();
    let nv_a: Vec<String> = nv
        .iter()
        .map(|f| {
            if f.starts_with("-gencode") {
                format!("-gencode=arch=compute_{arch}a,code=sm_{arch}a")
            } else {
                f.clone()
            }
        })
        .collect();

    let cpp_srcs = ["shim/shim.cpp", "shim/lt.cpp", "shim/vmm.cpp", "shim/ds41_uring.cpp", "shim/host_pin.cpp"];
    let kernels = [
        "rtorch_ops",
        "rdma_arn", "c12", "draft_q4", "ablate", "sampling", "vit_attn",
        "bf16_gemv", "fp8_b128", "bf16_gemm",
        "ds41", "ds41_moe", "ds41_hc", "ds41_attn", "ds41_mx", "ds41_ops",
        "qwen_exl3", "qwen_gdn", "qwen_qsa", "qwen_moe", "qwen_hc", "qwen_hcx", "qwen_ple", "qwen_f16", "qwen_q8",
    ];
    let mut jobs: Vec<(String, Vec<String>, String, String)> = Vec::new();
    for src in cpp_srcs {
        jobs.push(("c++".into(), cxx.clone(), src.into(), cached_object(src, &cxx, hh)));
        println!("cargo:rerun-if-changed={src}");
    }
    for k in kernels {
        let src = format!("shim/{k}.cu");
        let flags = if k.starts_with("ds41_mx") || k == "ds41_attn" { &nv_a } else { &nv };
        let obj = cached_object(&src, flags, hh);
        jobs.push((nvcc.clone(), flags.clone(), src, obj));
    }
    compile_all(&jobs);

    let mut shim_build = cc::Build::new();
    for i in 0..cpp_srcs.len() {
        shim_build.object(&jobs[i].3);
    }
    shim_build.compile("exl3shim");
    for (i, k) in kernels.iter().enumerate() {
        cc::Build::new().object(&jobs[cpp_srcs.len() + i].3).compile(&format!("{k}cuda"));
        println!("cargo:rerun-if-changed=shim/{k}.cu");
    }

    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib:{cuda_root}/lib64");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-search=native={cuda_root}/lib64");
    // libcuda stub lets headless CI runners without a GPU driver link cleanly; real driver libcuda.so.1 is used at runtime.
    println!("cargo:rustc-link-search=native={cuda_root}/lib64/stubs");
    for l in ["cudart", "cuda", "cublas", "cublasLt", "ibverbs"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");

    let git = |a: &[&str]| {
        Command::new("git")
            .args(a)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let commit = git(&["rev-parse", "--short=7", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    println!("cargo:rustc-env=SPARK_BUILD_COMMIT={commit}{}", if dirty { "+dirty" } else { "" });
    if let Some(d) = git(&["rev-parse", "--absolute-git-dir"]) {
        println!("cargo:rerun-if-changed={d}/HEAD");
        println!("cargo:rerun-if-changed={d}/logs/HEAD");
    }
}
