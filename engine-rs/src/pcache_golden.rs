// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! `pcache-golden <out_dir>`: model-independent NVMe prefix cache regression test directly over `pcache_core`.
use crate::pcache_core::{self as core, Config, Link, Part, Rows, Snapshot};
use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use crate::rtorch::{Device, Kind, Tensor};

fn pattern(n: i64, seed: i64, kind: Kind, dev: Device) -> Tensor {
    ((Tensor::arange(n, (Kind::Int64, dev)) * 7919 + seed * 104729).remainder(2003).to_kind(Kind::Float) / 97.0 - 10.0).to_kind(kind)
}

struct State {
    kv: Vec<Tensor>,
    pools: Vec<Tensor>,
    fixed: Vec<(String, Tensor)>,
}

fn state(dev: Device, cap: i64) -> State {
    let (layers, width, dim) = (3i64, 96i64, 32i64);
    let kv = (0..layers).map(|l| pattern(cap * width, 10 + l, Kind::BFloat16, dev).view([cap, width])).collect();
    let pools = (0..layers).map(|l| pattern(cap / 4 * dim, 20 + l, Kind::Float, dev).view([cap / 4, dim])).collect();
    let fixed = vec![
        ("last".into(), pattern(128, 99, Kind::Float, dev).view([1, 128])),
        ("tail".into(), pattern(4 * dim, 50, Kind::Float, dev).view([4, dim])),
    ];
    State { kv, pools, fixed }
}

fn rows_of(kv: &[Tensor], pools: &[Tensor]) -> Vec<Rows> {
    kv.iter().enumerate()
        .map(|(l, t)| Rows { name: format!("kv.{l}"), t: t.shallow_clone(), div: 1, ceil: false, row_offset: 0 })
        .chain(pools.iter().enumerate().map(|(l, t)| Rows { name: format!("pool.{l}"), t: t.shallow_clone(), div: 4, ceil: true, row_offset: 0 }))
        .collect()
}

fn snap<'a>(ids: &'a [i64], which: usize, s: &State) -> Snapshot<'a> {
    let fixed = s.fixed.iter().map(|(k, t)| (k.clone(), Part::Dev(t.shallow_clone()))).collect();
    let mut meta = serde_json::Map::new();
    meta.insert("tag".into(), serde_json::json!("golden-core"));
    Snapshot { ids, which, rows: rows_of(&s.kv, &s.pools), fixed, meta }
}

fn make_cfg(root: PathBuf) -> Config {
    Config {
        root, seg: 64, cap: 1u64 << 30, min: 16, free_margin: 0,
        stage_mb: 32, readers: 2, log: false, tag: "[pcache-golden]", test_delay_ms: None,
    }
}

fn make_link<'a>(rank: usize, s: &'a mut TcpStream) -> Link<'a> {
    if rank == 0 { Link::Lead(vec![s]) } else { Link::Follow(s) }
}

fn rank_main(rank: usize, mut link: TcpStream, root: PathBuf, model: PathBuf) -> Result<(), String> {
    let dev = Device::Cuda(0);
    let _g = crate::rtorch::no_grad_guard();
    let binary = core::binary_sha256();
    let ident = format!("pcache-golden-v2-{}", model.display());
    let mut cache = core::open(rank, make_cfg(root.clone()), ident.clone(), binary.clone(), make_link(rank, &mut link))
        .ok_or("cache not enabled after open")?;
    let cap = 512i64;
    let st = state(dev, cap);
    let ids_b: Vec<i64> = (0..300).map(|i| 1000 + (i * 37) % 5000).collect();
    let ids_a = &ids_b[..200];
    let mut segs = Vec::new();
    let a = cache.save(snap(ids_a, 1, &st), 0, &mut segs);
    let b = cache.save(snap(&ids_b, 0, &st), 0, &mut segs);
    let dup = cache.save(snap(ids_a, 1, &st), 0, &mut segs.clone());
    cache.touch(ids_a, 1);
    cache.shutdown(60);
    cache.poll();
    let (Some(_a), Some(b), None) = (a, b, dup) else {
        return Err(format!("saves: a {a:?} b {b:?} dup {dup:?}"));
    };
    let kv_z: Vec<Tensor> = st.kv.iter().map(|t| t.zeros_like()).collect();
    let pools_z: Vec<Tensor> = st.pools.iter().map(|t| t.zeros_like()).collect();
    let mut prompt = ids_b.clone();
    prompt.push(7);
    let empty_into = HashMap::new();
    let loading = cache.start(b, &rows_of(&kv_z, &pools_z), &empty_into, &[], dev, true);
    let loaded = loading.finish(&prompt, &mut cache, Ok).ok_or("restore failed")?;
    for l in 0..st.kv.len() {
        if !kv_z[l].narrow(0, 0, 300).equal(&st.kv[l].narrow(0, 0, 300)) { return Err(format!("kv {l} differs")); }
        if !pools_z[l].narrow(0, 0, 75).equal(&st.pools[l].narrow(0, 0, 75)) { return Err(format!("pool {l} differs")); }
    }
    for (k, want) in &st.fixed {
        let got = loaded.owned.get(k).ok_or_else(|| format!("missing fixed {k}"))?;
        if !got.equal(want) { return Err(format!("fixed {k} differs")); }
    }
    if loaded.ids != ids_b || loaded.which != 0 { return Err("restored checkpoint differs".into()); }
    if rank == 0 {
        let hit = cache.lookup(&prompt, 0, 16, |_| true);
        if hit != Some((b, 300)) { return Err(format!("lookup: {hit:?}")); }
    }
    eprintln!("[pcache-golden] rank{rank}: ok; stats {}", cache.stats());
    drop(cache);
    {
        use std::io::{Read, Write};
        if rank == 0 { link.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?; }
        else {
            let mut n = [0u8; 8];
            link.read_exact(&mut n).map_err(|e| e.to_string())?;
            let dir = std::fs::read_dir(&root).unwrap().flatten().find(|e| e.path().is_dir()).unwrap().path().join("rank1");
            let mut sfiles: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "seg")).collect();
            sfiles.sort();
            std::fs::remove_file(sfiles.last().unwrap()).map_err(|e| e.to_string())?;
        }
    }
    let mut cache2 = core::open(rank, make_cfg(root), ident, binary, make_link(rank, &mut link))
        .ok_or("cache2 open failed")?;
    let (hit, n) = cache2.lookup(&prompt, 0, 16, |_| true).ok_or("lookup after restart: none")?;
    if n != 200 { return Err(format!("lookup after restart: {n} tokens")); }
    let kv_z2: Vec<Tensor> = st.kv.iter().map(|t| t.zeros_like()).collect();
    let pools_z2: Vec<Tensor> = st.pools.iter().map(|t| t.zeros_like()).collect();
    let loading2 = cache2.start(hit, &rows_of(&kv_z2, &pools_z2), &empty_into, &[], dev, true);
    let r2 = loading2.finish(&prompt, &mut cache2, Ok).ok_or("restore after restart failed")?;
    for l in 0..st.kv.len() {
        if !kv_z2[l].narrow(0, 0, 200).equal(&st.kv[l].narrow(0, 0, 200)) || !pools_z2[l].narrow(0, 0, 50).equal(&st.pools[l].narrow(0, 0, 50)) {
            return Err(format!("layer {l} differs after restart"));
        }
    }
    if r2.ids[..] != ids_b[..200] || r2.which != 1 { return Err("restored A differs after restart".into()); }
    eprintln!("[pcache-golden] rank{rank}: restart ok; stats {}", cache2.stats());
    Ok(())
}

pub fn run(out: &Path) {
    let root = out.join("cache");
    let _ = std::fs::remove_dir_all(&root);
    let model = out.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let (r1_root, m1) = (root.clone(), model.clone());
    let h = std::thread::spawn(move || rank_main(1, TcpStream::connect(addr).unwrap(), r1_root, m1));
    let (s0, _) = l.accept().unwrap();
    let r0 = rank_main(0, s0, root, model);
    let r1 = h.join().unwrap();
    println!("rank0 {r0:?}\nrank1 {r1:?}");
    if r0.is_err() || r1.is_err() { std::process::exit(1); }
}
