// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust safetensors reader and writer (zero libtorch dependency).

use super::{Device, Kind, TchError, Tensor};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

fn parse_dtype(s: &str) -> Result<Kind, TchError> {
    match s {
        "U8" => Ok(Kind::Uint8),
        "I8" => Ok(Kind::Int8),
        "I16" => Ok(Kind::Int16),
        "I32" => Ok(Kind::Int),
        "I64" => Ok(Kind::Int64),
        "F16" => Ok(Kind::Half),
        "BF16" => Ok(Kind::BFloat16),
        "F32" => Ok(Kind::Float),
        "F64" => Ok(Kind::Double),
        "BOOL" => Ok(Kind::Bool),
        "F8_E4M3" => Ok(Kind::Float8e4m3fn),
        _ => Err(TchError(format!("unsupported safetensors dtype: {s}"))),
    }
}

fn dtype_str(k: Kind) -> &'static str {
    match k {
        Kind::Uint8 => "U8",
        Kind::Int8 => "I8",
        Kind::Int16 => "I16",
        Kind::Int => "I32",
        Kind::Int64 => "I64",
        Kind::Half => "F16",
        Kind::BFloat16 => "BF16",
        Kind::Float => "F32",
        Kind::Double => "F64",
        Kind::Bool => "BOOL",
        Kind::Float8e4m3fn => "F8_E4M3",
    }
}

pub fn read_safetensors<P: AsRef<Path>>(path: P) -> Result<Vec<(String, Tensor)>, TchError> {
    let f = File::open(path.as_ref()).map_err(|e| TchError(format!("open safetensors: {e}")))?;
    let mmap = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| TchError(format!("mmap safetensors: {e}")))?;
    let mut entries = super::layout::parse(&mmap).map_err(|e| TchError(format!("safetensors: {e}")))?;
    // Preserve the order originally returned by serde_json's default BTreeMap.
    entries.sort_unstable_by(|a,b| a.name.cmp(&b.name));
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        let kind = parse_dtype(&e.dtype)?;
        let t = Tensor::empty(&e.shape, (kind, Device::Cpu));
        let expected = t.numel().checked_mul(kind.elt_size_in_bytes());
        if expected != Some(e.len) {
            return Err(TchError(format!("bad tensor size for {}", e.name)));
        }
        if e.len != 0 {
            let src = &mmap[e.offset..e.offset + e.len];
            // The checked source span exactly covers the allocated CPU tensor.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), t.data_ptr() as *mut u8, src.len()); }
        }
        out.push((e.name, t));
    }
    Ok(out)
}

pub fn write_safetensors<S: AsRef<str>, T: std::borrow::Borrow<Tensor>, P: AsRef<Path>>(
    tensors: &[(S, T)],
    path: P,
) -> Result<(), TchError> {
    let mut cpu_bufs: Vec<(String, Kind, Vec<i64>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    let mut names = std::collections::BTreeSet::new();
    for (name, t) in tensors {
        if name.as_ref() == "__metadata__" || !names.insert(name.as_ref()) {
            return Err(TchError(format!("reserved or duplicate tensor {}",name.as_ref())));
        }
        let tc = t.borrow().to_device(Device::Cpu).contiguous();
        let nbytes = tc.numel().checked_mul(tc.kind().elt_size_in_bytes())
            .ok_or_else(|| TchError("tensor size overflow".into()))?;
        let mut bytes = vec![0u8; nbytes];
        if nbytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(tc.data_ptr() as *const u8, bytes.as_mut_ptr(), nbytes);
            }
        }
        cpu_bufs.push((name.as_ref().to_string(), tc.kind(), tc.size(), bytes));
    }
    let mut header: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut off = 0usize;
    for (name, kind, shape, bytes) in &cpu_bufs {
        let end = off.checked_add(bytes.len()).ok_or_else(|| TchError("safetensors size overflow".into()))?;
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype_str(*kind),
                "shape": shape,
                "data_offsets": [off, end],
            }),
        );
        off = end;
    }
    let mut hbytes = serde_json::to_vec(&header).map_err(|e| TchError(format!("serialize header: {e}")))?;
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut f = File::create(path.as_ref()).map_err(|e| TchError(format!("create safetensors: {e}")))?;
    f.write_all(&(hbytes.len() as u64).to_le_bytes())
        .map_err(|e| TchError(format!("write hdr len: {e}")))?;
    f.write_all(&hbytes).map_err(|e| TchError(format!("write hdr: {e}")))?;
    for (_, _, _, bytes) in &cpu_bufs {
        f.write_all(bytes).map_err(|e| TchError(format!("write data: {e}")))?;
    }
    Ok(())
}
