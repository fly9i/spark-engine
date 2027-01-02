// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! File contract shared by the serving preflight and the native expert loader.
//! The S2 v2 index omits TP rank. Check native layout witnesses against
//! this rank's independent packed checkpoint as well as the file lengths.
//! Witness tiles detect misassigned shards, they are not whole-file hashes.
use super::cfg::Split;
use crate::rtorch::layout;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::os::unix::fs::FileExt;
use std::path::Path;

fn bad(s: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, s)
}
fn size(v: &Value, k: &str) -> io::Result<u64> {
    v[k].as_u64()
        .filter(|&n| n <= u32::MAX as u64)
        .ok_or_else(|| bad(&format!("invalid expert field {k}")))
}
fn check(v: &Value, k: &str, n: u64) -> io::Result<()> {
    if v[k] != n {
        return Err(bad(&format!("expert field {k} differs from checkpoint")));
    }
    Ok(())
}

#[derive(Debug)]
struct Store {
    layers: u64,
    count: u64,
    rows: u64,
    cols: u64,
    bytes: u64,
    stride: u64,
    inter: u64,
    side: u64,
}

fn contract(cfg: &Value, sp: &Split, v: &Value, s2: bool) -> io::Result<Store> {
    let layers = size(cfg, "n_layers")?;
    let count = size(cfg, "n_routed_experts")?;
    let rows = u64::try_from(sp.i1 - sp.i0).map_err(|_| bad("invalid rank slice"))?;
    let cols = size(cfg, "dim")?;
    if layers == 0
        || count == 0
        || rows == 0
        || cols == 0
        || rows % 128 != 0
        || cols % 128 != 0
        || layers * count > i32::MAX as u64
        || rows.checked_mul(cols).is_none_or(|n| n > u32::MAX as u64)
    {
        return Err(bad("unsupported expert dimensions"));
    }
    check(v, "n_layers", layers)?;
    check(v, "n_experts", count)?;
    check(v, "inter", rows)?;
    check(v, "dim", cols)?;
    if !s2 || v.get("world").is_some() || v.get("rank").is_some() {
        check(v, "rank", sp.rank as u64)?;
        check(v, "world", sp.world as u64)?;
    }
    let bytes = rows * cols / 2;
    let scale = rows * cols / 32;
    check(v, "bw", bytes)?;
    let (inter, expert, side) = if s2 {
        check(v, "version", 2)?;
        if v["format"] != "mx_s2" {
            return Err(bad("expert S2 format"));
        }
        check(v, "d1", 2 * rows)?;
        check(v, "d2", 2 * cols)?;
        check(v, "c1", scale / 4)?;
        check(v, "c2", scale / 4)?;
        let mut side = 0u64;
        for (which, k) in [(1, cols), (3, cols), (2, rows)] {
            let raw = size(v, &format!("nraw{which}"))?;
            let n = raw * (k / 4);
            if raw > i32::MAX as u64
                || raw > layers * count * ((if which == 2 { cols } else { rows }) / 8)
            {
                return Err(bad("invalid S2 raw capacity"));
            }
            check(v, &format!("raw{which}_bytes"), n)?;
            side = side.checked_add(n).ok_or_else(|| bad("S2 size overflow"))?;
        }
        let up = bytes + 2 * rows + scale / 4;
        (up, 2 * up + bytes + 2 * cols + scale / 4, side)
    } else {
        if v["format"] != "mx_raw_e8m0_v1" {
            return Err(bad("expert MX format"));
        }
        check(v, "bs", scale)?;
        (bytes + scale, 3 * (bytes + scale), 0)
    };
    let stride = expert.div_ceil(4096) * 4096;
    check(v, "expert_bytes", expert)?;
    check(v, "stride_bytes", stride)?;
    if stride
        .checked_mul(layers * count)
        .is_none_or(|n| n > i64::MAX as u64)
    {
        return Err(bad("expert store size overflow"));
    }
    Ok(Store {
        layers,
        count,
        rows,
        cols,
        bytes,
        stride,
        inter,
        side,
    })
}

fn tile(src: &[u8], mx: &[u8]) -> io::Result<()> {
    // Each group of four 16-byte operands holds a transposed 4x4
    // matrix of four-byte words on disk. No FP conversions.
    if src.len() != 512 || mx.len() != 512 {
        return Err(bad("expert witness length"));
    }
    for i in 0..128 {
        let j = (i & !15) + 4 * (i % 4) + (i % 16) / 4;
        if src[4 * i..4 * i + 4] != mx[4 * j..4 * j + 4] {
            return Err(bad("expert tile does not match local TP shard"));
        }
    }
    Ok(())
}

pub(super) fn verify(dir: &Path, cfg: &Value, idx: &Value, sp: &Split, s2: bool) -> io::Result<()> {
    use memmap2::Mmap;
    let name = if s2 { "experts_mx_s2" } else { "experts_mx" };
    let meta = layout::json(&fs::read(dir.join(format!("{name}.json")))?)?;
    let x = contract(cfg, sp, &meta, s2)?;
    let data = File::open(dir.join(format!("{name}.bin")))?;
    if data.metadata()?.len() != x.layers * x.count * x.stride
        || (s2 && fs::metadata(dir.join("experts_mx_s2_raw.bin"))?.len() != x.side)
    {
        return Err(bad("expert store file size"));
    }
    for (l, e) in [(0, 0), (x.layers - 1, x.count - 1)] {
        let prefix = format!("layers.{l}.ffn.experts.packed");
        let mut last = String::new();
        let mut mapping = None;
        for (matrix, w, m, k) in [
            (1, 0, x.rows, x.cols),
            (3, x.inter, x.rows, x.cols),
            (2, 2 * x.inter, x.cols, x.rows),
        ] {
            let key = format!("{prefix}.w{matrix}");
            let part = idx["weight_map"][&key]
                .as_str()
                .ok_or_else(|| bad("missing packed expert"))?;
            if part != last {
                let f = File::open(dir.join(part))?;
                let mmap = unsafe { Mmap::map(&f) }?;
                let entries = layout::parse(&mmap)?;
                mapping = Some((mmap, entries));
                last = part.to_owned();
            }
            let (mmap, entries) = mapping.as_ref().ok_or_else(|| bad("missing expert map"))?;
            let a = entries
                .iter()
                .find(|a| a.name == key)
                .ok_or_else(|| bad("missing expert tensor"))?;
            if a.dtype != "U8" || a.shape != [x.count as i64, m as i64, k as i64 / 2] {
                return Err(bad("packed expert storage layout"));
            }
            let start = a.offset + (e * x.bytes) as usize;
            let pos = (l * x.count + e) * x.stride + w;
            for delta in [0, x.bytes - 512] {
                let off = start + delta as usize;
                let mut buf = [0; 512];
                data.read_exact_at(&mut buf, pos + delta)?;
                tile(&mmap[off..off + 512], &buf)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn reject_wrong_geometry_before_slot_install() {
        let cfg = json!({"dim":5120,"n_layers":40,"n_routed_experts":384});
        let sp = Split {
            world: 2,
            rank: 1,
            g0: 4,
            g1: 8,
            i0: 1152,
            i1: 2304,
            v0: 64640,
            v1: 129280,
        };
        let raw = json!({"rank":1,"world":2,"n_layers":40,"n_experts":384,"inter":1152,"dim":5120,
           "format":"mx_raw_e8m0_v1","bw":2949120,"bs":184320,"expert_bytes":9400320,"stride_bytes":9400320});
        let s = json!({"version":2,"format":"mx_s2","n_layers":40,"n_experts":384,"inter":1152,"dim":5120,
           "bw":2949120,"d1":2304,"c1":46080,"d2":10240,"c2":46080,"nraw1":476,"nraw3":480,"nraw2":3708,
           "raw1_bytes":609280,"raw3_bytes":614400,"raw2_bytes":1067904,"expert_bytes":9000448,"stride_bytes":9003008});
        for (x, mode) in [(&raw, false), (&s, true)] {
            let t = contract(&cfg, &sp, x, mode).unwrap();
            assert_eq!(t.side, if mode { 2291584 } else { 0 });
            for k in x.as_object().unwrap().keys() {
                let mut wrong = x.clone();
                wrong[k] = json!(-1);
                assert!(contract(&cfg, &sp, &wrong, mode).is_err(), "{k}");
            }
            let mut other = x.clone();
            other["rank"] = json!(0);
            other["world"] = json!(2);
            assert!(contract(&cfg, &sp, &other, mode).is_err());
        }
    }
    #[test]
    fn captured_tile_order_and_changed_word() {
        let mut src = [0u8; 512];
        let mut dst = [0u8; 512];
        for i in 0..128 {
            src[4 * i] = i as u8;
        }
        for row in 0..8 {
            for lane in 0..4 {
                for block in 0..4 {
                    dst[64 * row + 16 * lane + 4 * block] = (16 * row + 4 * block + lane) as u8;
                }
            }
        }
        tile(&src, &dst).unwrap();
        dst[511] ^= 1;
        assert!(tile(&src, &dst).is_err());
    }
}
