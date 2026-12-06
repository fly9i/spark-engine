//! Checkpoint access for Qwen4-35B-A3B (ModelOpt NVFP4 / compressed-tensors NVFP4 safetensors + 128-shard FP8 PLE + DFlash2).
//! Derived from qwen/load.rs; it differs where these checkpoints do: a single model.safetensors without an index (the
//! DFlash2 drafter), F8_E4M3 tensors (expert scales, PLE table), every tensor copied out of the mmap before the H2D copy
//! (a direct mmap -> CUDA copy hits the GB10 page-fault cliff), and the PLE table kept mmap'd for host-side row gathers.
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use tch::{Device, Kind, Tensor};

pub struct TensorRef {
    pub file: usize,
    pub offset: usize,
    pub len: usize,
    pub dtype: String,
    pub shape: Vec<i64>,
}

pub struct Checkpoint {
    pub dir: PathBuf,
    pub cfg: Value,
    maps: Vec<Mmap>,
    names: Vec<String>,
    pub tensors: HashMap<String, TensorRef>,
    pub dev: Device,
}

fn header(path: &Path) -> (usize, serde_json::Map<String, Value>) {
    use std::io::Read;
    let mut f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b8).unwrap();
    let n = u64::from_le_bytes(b8) as usize;
    let mut h = vec![0u8; n];
    f.read_exact(&mut h).unwrap();
    let v: Value = serde_json::from_slice(&h).expect("safetensors header");
    (8 + n, v.as_object().unwrap().clone())
}

pub fn kind_of(dtype: &str) -> Kind {
    match dtype {
        "F32" => Kind::Float,
        "F16" => Kind::Half,
        "BF16" => Kind::BFloat16,
        "I16" => Kind::Int16,
        "I32" => Kind::Int,
        "I64" => Kind::Int64,
        "U8" | "F8_E4M3" => Kind::Uint8,
        "I8" => Kind::Int8,
        d => panic!("unsupported dtype {d}"),
    }
}

impl Checkpoint {
    pub fn open(dir: &Path, dev: Device) -> Self {
        let cfg: Value = serde_json::from_reader(File::open(dir.join("config.json")).expect("config.json")).unwrap();
        let idx_path = dir.join("model.safetensors.index.json");
        let files: Vec<String> = if idx_path.exists() {
            let idx: Value = serde_json::from_reader(File::open(&idx_path).expect("index")).unwrap();
            let mut fs: Vec<String> = idx["weight_map"].as_object().unwrap().values()
                .map(|v| v.as_str().unwrap().to_string()).collect();
            fs.sort();
            fs.dedup();
            fs
        } else {
            vec!["model.safetensors".to_string()]
        };
        let mut ck = Checkpoint {
            dir: dir.into(), cfg, maps: vec![], names: vec![], tensors: HashMap::new(), dev,
        };
        for (fi, name) in files.iter().enumerate() {
            let path = dir.join(name);
            let (base, h) = header(&path);
            let f = File::open(&path).unwrap();
            let map = unsafe { Mmap::map(&f) }.expect("mmap shard");
            for (k, v) in h {
                if k == "__metadata__" { continue; }
                let off = v["data_offsets"].as_array().unwrap();
                let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
                let shape = v["shape"].as_array().unwrap().iter().map(|d| d.as_i64().unwrap()).collect();
                ck.tensors.insert(k, TensorRef {
                    file: fi, offset: base + a, len: b - a,
                    dtype: v["dtype"].as_str().unwrap().into(), shape,
                });
            }
            ck.maps.push(map);
            ck.names.push(name.clone());
        }
        ck
    }

    pub fn text_cfg(&self) -> &Value { &self.cfg["text_config"] }
    pub fn has(&self, k: &str) -> bool { self.tensors.contains_key(k) }

    pub fn bytes(&self, k: &str) -> &[u8] {
        let t = self.tensors.get(k).unwrap_or_else(|| panic!("missing tensor {k}"));
        &self.maps[t.file][t.offset..t.offset + t.len]
    }

    pub fn get_f32_scalar(&self, k: &str) -> f32 {
        let b = self.bytes(k);
        assert_eq!(b.len(), 4, "{k}: expected 4-byte f32 scalar, got {}", b.len());
        f32::from_le_bytes(b.try_into().unwrap())
    }

    pub fn get_on(&self, k: &str, dev: Device) -> Tensor {
        let t = self.tensors.get(k).unwrap_or_else(|| panic!("missing tensor {k}"));
        let b = self.bytes(k);
        let kind = kind_of(&t.dtype);
        let mut strides = vec![1i64; t.shape.len()];
        for i in (0..t.shape.len().saturating_sub(1)).rev() { strides[i] = strides[i + 1] * t.shape[i + 1]; }
        let view = unsafe { Tensor::from_blob(b.as_ptr(), &t.shape, &strides, kind, Device::Cpu) };
        // Always copy out of file-backed mmap into anonymous host memory before H2D (avoids GB10 mmap->CUDA fault cliff).
        let cpu = view.copy();
        if dev == Device::Cpu { cpu } else { cpu.to_device(dev) }
    }

    pub fn get(&self, k: &str) -> Tensor { self.get_on(k, self.dev) }

    /// Multi-shard FP8 PLE table (`<pre>shard_0.weight` .. `<pre>shard_{N-1}.weight`), kept mmap'd with MADV_RANDOM.
    /// Returns (shards: Vec<(ptr, rows, cols)>, file_indices_kept).
    pub fn ple_shards(&self, pre: &str) -> (Vec<(*const u8, i64, i64)>, HashSet<usize>) {
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let mut out = Vec::new();
        let mut keep_files = HashSet::new();
        let mut idx = 0usize;
        while let Some(t) = self.tensors.get(&format!("{pre}shard_{idx}.weight")) {
            let ptr = self.maps[t.file][t.offset..t.offset + t.len].as_ptr();
            let a = (ptr as usize) & !4095usize;
            unsafe { madvise(a as *mut _, t.len + (ptr as usize - a), 1 /* MADV_RANDOM */); }
            out.push((ptr, t.shape[0], t.shape[1]));
            keep_files.insert(t.file);
            idx += 1;
        }
        assert!(!out.is_empty(), "missing PLE shards {pre}shard_0.weight");
        (out, keep_files)
    }

    /// Drop page cache for every loaded weight shard file except `keep_files` (PLE shards).
    pub fn release_shards(&self, keep_files: &HashSet<usize>) {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        let mut bytes = 0usize;
        for (fi, (map, name)) in self.maps.iter().zip(&self.names).enumerate() {
            if keep_files.contains(&fi) { continue; }
            unsafe { madvise(map.as_ptr() as *mut _, map.len(), 4 /* MADV_DONTNEED */); }
            if let Ok(f) = File::open(self.dir.join(name)) {
                unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4 /* POSIX_FADV_DONTNEED */); }
            }
            bytes += map.len();
        }
        eprintln!("[qwen4] released page cache of {:.1} GB of loaded shards", bytes as f64 / 1e9);
    }
}
