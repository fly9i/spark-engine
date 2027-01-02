//! Validate local TP ownership before any model collective. Bind a persistent
//! cache generation to every rank's actual files, even on in-place upgrades.
//!
//! Checkpoints are immutable while running. Small configuration files are
//! hashed. Large tensors use Unix file generations (including ctime, never
//! atime), not a claim of full content verification.
use super::cfg::{share, Split};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

fn invalid(msg: &'static str) -> io::Error { io::Error::new(ErrorKind::InvalidData, msg) }

pub(super) fn check_split(index: &Value, sp: &Split) -> io::Result<()> {
    let Some(m) = index["metadata"].get("ds41_shard") else { return Ok(()); };
    // Shape equality is insufficient: TP2's halves and TP3's first two
    // shards have identical sizes and different logical offsets.
    if m["rank"] != sp.rank || m["world"] != sp.world
        || m["groups"] != json!([sp.g0, sp.g1])
        || m["inter"] != json!([sp.i0, sp.i1])
        || m["vocab"] != json!([sp.v0, sp.v1])
        || !m["source"].as_str().is_some_and(|s| !s.is_empty())
    {
        return Err(invalid("DS41 shard rank, world, source or logical intervals do not match"));
    }
    Ok(())
}

fn split(cfg: &Value, rank: usize, world: usize) -> io::Result<Split> {
    let dim = |k: &str| cfg[k].as_i64().filter(|x| *x > 0 && *x <= i32::MAX as i64)
        .ok_or_else(|| invalid("DS41 invalid TP dimensions"));
    let (g, i, v) = (dim("o_groups")?, dim("moe_inter_dim")?, dim("vocab_size")?);
    if rank >= world || world > g as usize || i % (128 * world as i64) != 0 {
        return Err(invalid("DS41 incompatible world"));
    }
    let (g0, g1) = share(g, world, rank);
    let (i0, i1) = share(i, world, rank);
    let (b0, b1) = share((v + 127) / 128, world, rank);
    Ok(Split { rank, world, g0, g1, i0, i1, v0: b0 * 128, v1: v.min(b1 * 128) })
}

fn absorb(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn stamp(path: &Path) -> io::Result<[u64; 7]> {
    let m = fs::metadata(path)?;
    if !m.is_file() { return Err(invalid("DS41 non-regular model input")); }
    Ok([m.dev(), m.ino(), m.len(), m.ctime() as u64, m.ctime_nsec() as u64,
        m.mtime() as u64, m.mtime_nsec() as u64])
}

#[derive(Default)]
pub(super) struct Binding {
    files: Vec<(PathBuf, [u64; 7])>,
    local: Sha256,
    shared: Sha256,
}

impl Binding {
    fn file(&mut self, path: &Path) -> io::Result<()> {
        let s = stamp(path)?;
        absorb(&mut self.local, path.as_os_str().as_bytes());
        for x in s { self.local.update(x.to_le_bytes()); }
        self.files.push((path.to_owned(), s));
        Ok(())
    }

    // Stage inputs are small tables or memory-mapped scale indices. A wrong
    // index must never be treated as an ordinary cache miss. Stream bounded
    // chunks and retain the file generation for the post-load recheck.
    fn verified_table(&mut self, path: &Path, expected: &str, source: Option<(&Path, &Value)>) -> io::Result<()> {
        self.file(path)?;
        let digest = if path.extension().is_some_and(|s| s == "es8") {
            let (base, index) = source.ok_or_else(|| invalid("missing 1214 Engram source"))?;
            super::engram::stage_index(path, base, index)?
        } else {
            let mut input = io::BufReader::with_capacity(256 * 1024, fs::File::open(path)?);
            let mut h = Sha256::new();
            io::copy(&mut input, &mut h)?;
            h.finalize()
        };
        if format!("{digest:x}") != expected {
            return Err(invalid("1214 stage input hash mismatch"));
        }
        absorb(&mut self.shared, &digest);
        Ok(())
    }

    fn small(&mut self, path: &Path, common: bool) -> io::Result<Vec<u8>> {
        self.file(path)?;
        let b = fs::read(path)?;
        absorb(if common { &mut self.shared } else { &mut self.local }, &b);
        Ok(b)
    }

    fn index(&mut self, dir: &Path, common: bool) -> io::Result<Value> {
        let key = dir.join("model.safetensors.index.json");
        let meta: Value = crate::rtorch::layout::json(&self.small(&key, common)?)?;
        let files = meta["weight_map"].as_object().filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("DS41 missing weight map"))?;
        let mut paths = BTreeSet::new();
        for v in files.values() {
            paths.insert(v.as_str().ok_or_else(|| invalid("DS41 invalid shard name"))?);
        }
        for name in paths { self.file(&dir.join(name))?; }
        Ok(meta)
    }

    pub(super) fn read(
        dir: &Path, hash: &Path, rank: usize, world: usize, cache: bool, s2: bool,
    ) -> io::Result<Self> {
        let mut me = Self::default();
        let cfg: Value = crate::rtorch::layout::json(&me.small(&dir.join("inference/config.json"), true)?)?;
        let sp = split(&cfg, rank, world)?;
        let idx = me.index(dir, false)?;
        check_split(&idx, &sp)?;
        me.small(hash, true)?;
        for k in ["SPARK_ABLATE", "SPARK_ABLATE_CLAMP"] {
            absorb(&mut me.shared, k.as_bytes());
            if let Some(p) = std::env::var_os(k).filter(|s| !s.is_empty()) {
                me.small(Path::new(&p), true)?;
            } else {
                absorb(&mut me.shared, &[]);
            }
        }
        // The unsplit model supplies the Engram tables and vision.
        let source = idx["metadata"]["ds41_shard"]["source"].as_str().map(Path::new);
        let original = source.map(|dir| me.index(dir, true)).transpose()?;
        for (path, expected) in super::profile::stage::inputs(world)? {
            me.verified_table(&path, expected, source.zip(original.as_ref()))
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        }
        if cache {
            let use_s2 = s2 && dir.join("experts_mx_s2.json").try_exists()?;
            if use_s2 {
                me.small(&dir.join("experts_mx_s2.json"), false)?;
                me.file(&dir.join("experts_mx_s2.bin"))?;
                me.file(&dir.join("experts_mx_s2_raw.bin"))?;
            } else {
                me.small(&dir.join("experts_mx.json"), false)?;
                me.file(&dir.join("experts_mx.bin"))?;
            }
        }
        Ok(me)
    }

    pub(super) fn preflight(
        dir: &Path, hash: &Path, rank: usize, world: usize, cache: bool, s2: bool,
    ) -> io::Result<Self> {
        let generation = Self::read(dir, hash, rank, world, cache, s2)?;
        if cache { verify_experts(dir, rank, world, s2)?; }
        Ok(generation)
    }

    fn unchanged(&self) -> bool {
        self.files.iter().all(|(path, s)| stamp(path).is_ok_and(|new| new == *s))
    }

    pub(super) fn message(result: &io::Result<Self>, rank: usize, after: bool) -> Value {
        match result {
            Err(e) => json!({"rank":rank,"error":e.to_string()}),
            Ok(b) if after && !b.unchanged() => json!({"rank":rank,"error":"weights changed during load"}),
            Ok(b) => json!({"rank":rank,
                "common":format!("{:x}",b.shared.clone().finalize()),
                "generation":format!("{:x}",b.local.clone().finalize())}),
        }
    }

    // All ranks see the same complete vector, then either all reject or
    // all use the same key. Per-rank files are intentionally different.
    pub(super) fn agree(items: &[Value], world: usize) -> Result<String, String> {
        if world == 0 || items.len() != world { return Err("incomplete membership".into()); }
        let mut h = Sha256::new();
        for (r, m) in items.iter().enumerate() {
            if let Some(e) = m.get("error") { return Err(format!("rank {r}: {e}")); }
            if m["rank"] != r || m["common"] != items[0]["common"] {
                return Err(format!("rank {r}: inconsistent membership or shared model inputs"));
            }
            for k in ["common", "generation"] {
                let s = m[k].as_str().filter(|x| x.len() == 64 && x.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or_else(|| format!("rank {r}: missing {k}"))?;
                absorb(&mut h, s.as_bytes());
            }
        }
        Ok(format!("{:x}", h.finalize()))
    }
}

pub(super) fn verify_experts(dir: &Path, rank: usize, world: usize, s2: bool) -> io::Result<()> {
    let cfg = crate::rtorch::layout::json(&fs::read(dir.join("inference/config.json"))?)?;
    let sp = split(&cfg, rank, world)?;
    let (idx, _) = crate::rtorch::layout::index(dir)?;
    check_split(&idx, &sp)?;
    let packed = s2 && dir.join("experts_mx_s2.json").try_exists()?;
    super::expert_format::verify(dir, &cfg, &idx, &sp, packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn values() -> Value {
        json!({"o_groups":8,"moe_inter_dim":2304,"vocab_size":129280})
    }
    fn shard(source: &Path) -> Value {
        json!({"weight_map":{"x":"local.bin"},
               "metadata":{"ds41_shard":{"rank":0,"world":2,"groups":[0,4],"inter":[0,1152],
                                        "vocab":[0,64640],"source":source}}})
    }

    #[test]
    fn logical_owners_and_uneven_last_shard() {
        let cfg = values();
        for (r, g0, g1, i0, i1, v0, v1) in [(0,0,3,0,768,0,43136),
                (1,3,6,768,1536,43136,86272),(2,6,8,1536,2304,86272,129280)] {
            let sp = split(&cfg, r, 3).unwrap();
            let mut idx = shard(Path::new("source"));
            let m = &mut idx["metadata"]["ds41_shard"];
            m["rank"] = json!(r);
            m["world"] = json!(3);
            m["groups"] = json!([g0,g1]);
            m["inter"] = json!([i0,i1]);
            m["vocab"] = json!([v0,v1]);
            check_split(&idx, &sp).unwrap();
            assert!(check_split(&idx, &split(&cfg, (r+1)%3, 3).unwrap()).is_err());
        }
        let sp = split(&cfg, 0, 2).unwrap();
        let idx = shard(Path::new("source"));
        check_split(&idx, &sp).unwrap();
        check_split(&json!({"weight_map":{"x":"a"}}), &sp).unwrap();
        assert!(check_split(&idx, &split(&cfg, 1, 2).unwrap()).is_err());
        for key in ["rank","world","groups","inter","vocab","source"] {
            let mut wrong = idx.clone();
            wrong["metadata"]["ds41_shard"][key] = Value::Null;
            assert!(check_split(&wrong, &sp).is_err(), "{key}");
        }
        assert!(split(&cfg, 0, 0).is_err());
        assert!(split(&cfg, 3, 3).is_err());
    }

    #[test]
    fn complete_ordered_membership() {
        let ok = Ok(Binding::default());
        let a = Binding::message(&ok, 0, true);
        let b = Binding::message(&ok, 1, true);
        let set = [a.clone(), b.clone()];
        let key = Binding::agree(&set, 2).unwrap();
        assert!(Binding::agree(&set[..1], 2).is_err());
        assert!(Binding::agree(&[a.clone(), a.clone()], 2).is_err());
        assert!(Binding::agree(&[b.clone(), a.clone()], 2).is_err());
        let mut diff = b.clone();
        diff["generation"] = json!("1".repeat(64));
        assert_ne!(Binding::agree(&[a.clone(), diff], 2).unwrap(), key);
        let mut mismatch = b;
        mismatch["common"] = json!("2".repeat(64));
        assert!(Binding::agree(&[a.clone(), mismatch], 2).is_err());
        let bad = Binding::message(&Err(invalid("wrong shard")), 1, false);
        assert!(Binding::agree(&[a, bad], 2).unwrap_err().contains("wrong shard"));
    }

    #[test]
    fn stage1214_rejects_missing_and_modified_inputs() {
        let t = Temp::new();
        let path = t.0.join("stage-table");
        let sha = format!("{:x}", Sha256::digest(b"orig"));
        assert!(Binding::default().verified_table(&path, &sha, None).is_err());
        fs::write(&path, b"orig").unwrap();
        let mut b = Binding::default();
        b.verified_table(&path, &sha, None).unwrap();
        assert!(b.unchanged());
        fs::write(&path, b"Orig").unwrap();
        assert!(Binding::default().verified_table(&path, &sha, None).is_err());
        assert!(!b.unchanged());
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static ID: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!("ds41-binding-{}-{}",std::process::id(),ID.fetch_add(1,Ordering::Relaxed)));
            fs::create_dir(&dir).unwrap();
            let src = dir.join("source");
            fs::create_dir(&src).unwrap();
            fs::create_dir(dir.join("inference")).unwrap();
            fs::write(dir.join("inference/config.json"),values().to_string()).unwrap();
            fs::write(dir.join("model.safetensors.index.json"),shard(&src).to_string()).unwrap();
            fs::write(src.join("model.safetensors.index.json"),json!({"weight_map":{"k":"rows.bin"}}).to_string()).unwrap();
            for k in ["hash","local.bin","source/rows.bin","experts_mx_s2.json","experts_mx_s2.bin","experts_mx_s2_raw.bin"] {
                fs::write(dir.join(k), b"orig").unwrap();
            }
            Self(dir)
        }
        fn read(&self) -> io::Result<Binding> {
            Binding::read(&self.0, &self.0.join("hash"), 0, 2, true, true)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn same_path_replacement_never_reuses_generation() {
        let t = Temp::new();
        let mut before = t.read();
        assert!(before.is_ok());
        for k in ["local.bin","source/rows.bin","hash","experts_mx_s2.bin","experts_mx_s2_raw.bin"] {
            let original = Binding::message(&before,0,false);
            let _ = fs::read(t.0.join(k)).unwrap();
            assert_eq!(Binding::message(&t.read(),0,true), original);
            fs::write(t.0.join("new"), b"next").unwrap();
            fs::rename(t.0.join("new"),t.0.join(k)).unwrap();
            assert!(Binding::message(&before,0,true)["error"].is_string());
            before = t.read();
            assert!(before.is_ok());
            assert_ne!(Binding::message(&before,0,true)["generation"],original["generation"]);
        }
        fs::remove_file(t.0.join("source/rows.bin")).unwrap();
        assert!(t.read().is_err());
    }
}
