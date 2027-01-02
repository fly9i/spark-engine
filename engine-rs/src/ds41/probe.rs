//! `ds41-golden <ckpt> <golden.safetensors> <engram_hash.json|-> <out.json> [decode_tail]`: runs the golden ids
//! (bench/ds41/ref/ref_stream.py) through the engine, TP over the ranks of GLM53_TP_WORLD, and compares the logits:
//!   A. one chunk at position 0 (prefill) vs the golden logits of every position;
//!   B. prefill of all but the last `decode_tail` (default 4) tokens, then one token per step (decode path: rings,
//!      compressor state, cached keys) vs the golden logits of those positions.
//! Reports per mode: greedy (top-1) agreement, KL(golden || engine) mean / max, max |logit diff|.
//! `ds41-hash-check <engram_hash.json>`: the engine's n-gram hash ids against the official ones stored in the file.
use super::engram::Hash;
use super::model::{Model, Seq};
use serde_json::json;
use std::path::Path;
use crate::rtorch::{Device, Kind, Tensor};

fn compare(name: &str, golden: &Tensor, ours: &Tensor) -> serde_json::Value {
    let g = golden.to_kind(Kind::Float);
    let o = ours.to_kind(Kind::Float).to_device(g.device());
    let lg = g.log_softmax(-1, Kind::Float);
    let lo = o.log_softmax(-1, Kind::Float);
    let kl = (lg.exp() * (&lg - &lo)).sum_dim_intlist([-1].as_slice(), false, Kind::Float);   // per row
    let agree = g.argmax(-1, false).eq_tensor(&o.argmax(-1, false)).to_kind(Kind::Float);
    let maxdiff = (&g - &o).abs().max().double_value(&[]);
    let r = json!({"mode": name, "rows": g.size()[0], "top1_agree": agree.mean(Kind::Float).double_value(&[]),
        "kl_mean": kl.mean(Kind::Float).double_value(&[]), "kl_max": kl.max().double_value(&[]), "max_abs_logit_diff": maxdiff});
    eprintln!("[ds41-golden] {r}");
    r
}

pub fn golden(ckpt: &Path, golden: &Path, hash: &str, out: &Path, decode_tail: i64) {
    super::expert_cache::suppress_hot_save();
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let dev = Device::Cuda(0);
    let gold: std::collections::HashMap<String, Tensor> = Tensor::read_safetensors(golden).expect("golden").into_iter().collect();
    let ids: Vec<i64> = Vec::<i64>::try_from(&gold["ids"]).unwrap();
    let logits = gold.get("logits").expect("golden without full logits (T > 1024)");
    let n_layers = std::env::var("DS41_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let m = Model::load(ckpt, tp.rank, tp.world, n_layers, (hash != "-").then(|| Path::new(hash)), dev);
    let t = ids.len() as i64;
    let cap = (t + 255) / 256 * 256;
    let mut results = Vec::new();
    // A. whole sequence in one chunk
    let mut seq = m.new_seq(cap);
    let t0 = std::time::Instant::now();
    let x = m.forward(&mut seq, &ids, None);
    let la = m.logits(&x);
    crate::rtorch::Cuda::synchronize(0);
    let ta = t0.elapsed().as_secs_f64();
    // per-layer residual vs the golden hidden states (DS41_DUMP_LAYERS)
    let dumps = super::model::DUMP.with(|d| std::mem::take(&mut *d.borrow_mut()));
    for (l, h) in dumps {
        if l >= 1000 { Tensor::write_safetensors(&[("h", &h)], format!("/tmp/ds41_dump_{l}.safetensors")).unwrap(); continue; }
        if let Some(g) = gold.get(&format!("hidden.{l}")) {
            let g = g.to_kind(Kind::Float);
            let rel = ((&h - &g).square().sum(Kind::Float) / g.square().sum(Kind::Float)).sqrt().double_value(&[]);
            let maxd = (&h - &g).abs().max().double_value(&[]);
            eprintln!("[ds41-golden] layer {l} residual: rel L2 {rel:.3e}, max |diff| {maxd:.3e}");
            results.push(json!({"mode": "hidden", "layer": l, "rel_l2": rel, "max_abs": maxd}));
        }
    }
    results.push(compare("prefill", logits, &la));
    // A2. CED prefill (encoder over all, decoder replaying the last window, chunks of 512): the last position's
    // logits against the reference and against the exact engine prefill, then decode of the reference tail
    {
        let tail = decode_tail.min(t - 1).max(1);
        let head = (t - tail) as usize;
        let mut seq = m.new_seq(cap);
        let gc = std::env::var("DS41_GOLDEN_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512);
        let chunks: Vec<&[i64]> = ids[..head].chunks(gc).collect();
        let mut x = None;
        for (i, c) in chunks.iter().enumerate() { if let Some(v) = m.prefill_ced(&mut seq, c, i + 1 == chunks.len()) { x = Some(v); } }
        let lc = m.logits(&x.unwrap());
        results.push(compare("ced_last_vs_ref", &logits.narrow(0, head as i64 - 1, 1), &lc));
        results.push(compare("ced_last_vs_exact", &la.narrow(0, head as i64 - 1, 1), &lc));
        let mut rows = Vec::new();
        for i in head..t as usize { rows.push(m.step_logits(&mut seq, &ids[i..i + 1])); }
        results.push(compare("ced_decode_vs_ref", &logits.narrow(0, head as i64, tail), &Tensor::cat(&rows, 0)));
    }
    // B. prefill then single-token decode of the tail
    let tail = decode_tail.min(t - 1).max(1);
    let mut seq = m.new_seq(cap);
    let head = (t - tail) as usize;
    let _ = m.forward(&mut seq, &ids[..head], Some(&[head as i64 - 1]));
    let mut rows = Vec::new();
    for i in head..t as usize { rows.push(m.step_logits(&mut seq, &ids[i..i + 1])); }
    let lb = Tensor::cat(&rows, 0);
    results.push(compare("decode", &logits.narrow(0, head as i64, tail), &lb));
    // engine vs engine: decode rows against the same rows of the one-chunk run (state carried correctly)
    results.push(compare("decode_vs_prefill", &la.narrow(0, head as i64, tail), &lb));
    // the single decode again on a fresh sequence: must reproduce itself exactly (no races)
    {
        let mut seq = m.new_seq(cap);
        let _ = m.forward(&mut seq, &ids[..head], Some(&[head as i64 - 1]));
        let mut rows = Vec::new();
        for i in head..t as usize { rows.push(m.step_logits(&mut seq, &ids[i..i + 1])); }
        let d = (Tensor::cat(&rows, 0) - &lb).abs().max().double_value(&[]);
        eprintln!("[ds41-golden] single decode repeated: max |logit diff| {d:.3e}");
    }
    // batched decode: two copies of the sequence decoded together must reproduce the single decode exactly
    let mut pair: Vec<Seq> = (0..2).map(|_| m.new_seq(cap)).collect();
    for sq in pair.iter_mut() { let _ = m.forward(sq, &ids[..head], Some(&[head as i64 - 1])); }
    let mut brows: Vec<Tensor> = Vec::new();
    // DS41_DEBUG_ROWS=1: the first place the batched step's row 0 differs from the single step (same token)
    let dbg_single = if std::env::var("DS41_DEBUG_ROWS").is_ok_and(|v| v == "1") {
        let mut seq = m.new_seq(cap);
        let _ = m.forward(&mut seq, &ids[..head], Some(&[head as i64 - 1]));
        let _ = super::model::take_rows_debug();
        Some((head..t as usize).map(|i| { let _ = m.step_logits(&mut seq, &ids[i..i + 1]); super::model::take_rows_debug() }).collect::<Vec<_>>())
    } else { None };
    for i in head..t as usize {
        let mut refs: Vec<&mut Seq> = pair.iter_mut().collect();
        brows.push(m.decode_logits(&mut refs, &[ids[i], ids[i]]));
        if let Some(a) = dbg_single.as_ref() {
            let b = super::model::take_rows_debug();
            let single = &a[i - head];
            let first = if single.len() != b.len() || b.is_empty() {
                Some(format!("missing records, single {} vs batched {}", single.len(), b.len()))
            } else {
                single.iter().zip(&b).find_map(|((na, ta), (nb, tb))| {
                    if na != nb || ta.size() != tb.size() || ta.kind() != tb.kind() {
                        return Some(format!("incompatible records {na} vs {nb}"));
                    }
                    let mut bad = Vec::new();
                    let (d, _) = row_errors(tb, ta, 0, &mut bad);
                    (!bad.is_empty()).then(|| format!("{na} max |diff| {d:.3e}"))
                })
            };
            eprintln!("[ds41-golden] rows debug step {}: {} records, first difference {}", i - head, b.len(), first.unwrap_or("none".into()));
        }
    }
    let bl = Tensor::stack(&brows, 0);                                  // [tail, 2, vocab]
    let d0 = (bl.select(1, 0) - &lb).abs().max().double_value(&[]);
    let d1 = (bl.select(1, 1) - &lb).abs().max().double_value(&[]);
    eprintln!("[ds41-golden] batched decode (B=2) vs single: max |logit diff| row0 {d0:.3e} row1 {d1:.3e}");
    results.push(json!({"mode": "batched_vs_single", "max_abs_logit_diff": [d0, d1]}));
    if tp.rank == 0 {
        std::fs::write(out, serde_json::to_string_pretty(&json!({"T": t, "world": tp.world, "prefill_s": ta, "results": results})).unwrap()).unwrap();
    }
}

/// `ds41-prefill-kl <ckpt> <hash> <specs> <out.f32> [chunk]`: teacher-forced logits after long CED prefills, to compare two
/// prefill settings offline (KL, top-1) at the production micro-batch (the 1300-token golden never has > 650 rows).
/// DS41_BENCH_IDS: the token file. specs: comma-separated "offset:len[:tail]" (tail default 128): each prefills ids
/// [offset, +len) in `chunk`s on a fresh sequence, then feeds the next `tail` ids one at a time. Rank 0 writes the FP32
/// logits [tail, vocab] of every spec in order (row i predicts id offset + len + i) and <out>.json (specs, vocab, next ids, ms).
pub fn prefill_kl(ckpt: &Path, hash: &str, specs: &str, out: &Path, chunk: usize) {
    use std::io::Write;
    super::expert_cache::suppress_hot_save();
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, (hash != "-").then(|| Path::new(hash)), Device::Cuda(0));
    let all: Vec<i64> = std::fs::read_to_string(std::env::var("DS41_BENCH_IDS").expect("DS41_BENCH_IDS")).expect("DS41_BENCH_IDS")
        .split_whitespace().map(|x| x.parse().expect("token id")).collect();
    let mut f = (tp.rank == 0).then(|| std::io::BufWriter::new(std::fs::File::create(out).expect("out")));
    let (mut meta, mut vocab) = (Vec::new(), 0);
    for s in specs.split(',') {
        let v: Vec<usize> = s.split(':').map(|x| x.parse().expect("offset:len[:tail]")).collect();
        let (o, n, tail) = (v[0], v[1], v.get(2).copied().unwrap_or(128));
        assert!(n > 0 && tail > 0 && o + n + tail < all.len(), "ds41-prefill-kl: {s} past the {} ids", all.len());
        let ids = &all[o..o + n];
        let mut seq = m.new_seq(((n + tail) as i64 + 255) / 256 * 256);
        let t0 = std::time::Instant::now();
        // Optional parity test for the server's prefix-save boundary. No
        // persistent cache is opened or updated by this diagnostic.
        let cut = n > 1 && std::env::var("DS41_KL_CUT_LAST").is_ok_and(|v| v == "1");
        let mut chunks: Vec<&[i64]> = ids[..n - usize::from(cut)].chunks(chunk).collect();
        if cut { chunks.push(&ids[n-1..]); }
        let mut x = None;
        for (i, c) in chunks.iter().enumerate() {
            if let Some(nx) = chunks.get(i + 1) { m.engram_prefetch(c, nx); }
            if let Some(b) = &m.bridge { b.arm(if cut && i + 2 == chunks.len() { c.len() } else { 0 }); }
            if let Some(v) = m.prefill_ced(&mut seq, c, i + 1 == chunks.len()) { x = Some(v); }
            if let Some(b) = &m.bridge { b.arm(0); }
        }
        let mut rows = vec![m.logits(&x.unwrap()).to_kind(Kind::Float)];
        crate::rtorch::Cuda::synchronize(0);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for i in 0..tail - 1 { rows.push(m.step_logits(&mut seq, &all[o + n + i..o + n + i + 1]).to_kind(Kind::Float).copy()); }
        let lg = Tensor::cat(&rows, 0).to_device(Device::Cpu).contiguous();
        vocab = lg.size()[1];
        if let Some(f) = f.as_mut() {
            assert_eq!(lg.size()[0], tail as i64);
            // SAFETY: a contiguous FP32 host tensor of tail x vocab elements, alive through the write
            f.write_all(unsafe { std::slice::from_raw_parts(lg.data_ptr() as *const u8, lg.numel() * 4) }).expect("write logits");
            eprintln!("[ds41-prefill-kl] {s}: prefill {ms:.0} ms");
        }
        let mut spec = json!({"offset": o, "len": n, "tail": tail, "prefill_ms": ms, "next": &all[o + n..o + n + tail]});
        if cut { spec["cut_last"] = json!(true); }
        meta.push(spec);
    }
    if let Some(mut f) = f {
        f.flush().unwrap();
        std::fs::write(format!("{}.json", out.display()), json!({"vocab": vocab, "chunk": chunk, "specs": meta}).to_string()).unwrap();
    }
}

pub fn hash_check(path: &Path) {
    let h = Hash::load(path);
    let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
    let ids: Vec<i64> = v["check"]["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let want = &v["check"]["hashes"];   // [L][n_layers][cols]
    let mut hist = Vec::new();
    let mut bad = 0;
    for (p, &id) in ids.iter().enumerate() {
        hist.push(h.compress(id));
        let got = h.at(&hist[hist.len().saturating_sub(4)..]);
        for (li, row) in got.iter().enumerate() {
            let w: Vec<i64> = want[p][li].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            if *row != w { bad += 1; if bad < 4 { eprintln!("pos {p} layer {li}: {row:?} != {w:?}"); } }
        }
    }
    eprintln!("[ds41-hash-check] {} positions, {} mismatching rows", ids.len(), bad);
    assert_eq!(bad, 0);
}

/// `ds41-bench <ckpt> <engram_hash.json|-> <prompt_len> <decode_n> [chunk]`: prefill a pseudo-random prompt in chunks,
/// then greedy-decode `decode_n` tokens; reports prefill tok/s and decode ms/token (rank 0). DS41_PROFILE=1 adds the
/// per-section breakdown (synchronizing around every section, so the totals are slower than the plain run).
pub fn bench(ckpt: &Path, hash: &str, prompt_len: usize, decode_n: usize, chunk: usize) {
    use super::model::{profiling, take_prof};
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let dev = Device::Cuda(0);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, (hash != "-").then(|| Path::new(hash)), dev);
    if let Ok(plan) = std::env::var("DS41_VPROBE") {
        let out = std::env::var("DS41_VPROBE_OUT").expect("DS41_VPROBE_OUT");
        vprobe(&m, Path::new(&plan), Path::new(&out), tp.rank);
        return;
    }
    let mut rng = 0x9E3779B97F4A7C15u64;
    // DS41_BENCH_IDS=<file>: the prompt's token ids from a file (whitespace-separated, repeated to prompt_len; real text
    // routes unevenly, unlike the random ids)
    let ids: Vec<i64> = match std::env::var("DS41_BENCH_IDS") {
        Ok(f) => {
            let v: Vec<i64> = std::fs::read_to_string(&f).expect("DS41_BENCH_IDS").split_whitespace().map(|x| x.parse().expect("token id")).collect();
            assert!(!v.is_empty(), "DS41_BENCH_IDS: no ids");
            v.iter().cycle().take(prompt_len).copied().collect()
        }
        Err(_) => (0..prompt_len).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % 120000) as i64 + 1000 }).collect(),
    };
    let cap = ((prompt_len + decode_n) as i64 + 255) / 256 * 256;
    let report = |what: &str, total_ms: f64| {
        if tp.rank != 0 { let _ = take_prof(); return; }
        let mut p = take_prof();
        if !profiling() { return; }
        p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let sum: f64 = p.iter().map(|e| e.1).sum();
        let line: Vec<String> = p.iter().map(|(n, ms)| format!("{n} {ms:.1}")).collect();
        eprintln!("[ds41-bench] {what} profile (ms; sections {sum:.1} of {total_ms:.1}): {}", line.join(", "));
    };
    for round in 0..2 {
        let mut seq = m.new_seq(cap);
        let t0 = std::time::Instant::now();
        let mut x = None;
        let chunks: Vec<&[i64]> = ids.chunks(chunk).collect();
        for (i, c) in chunks.iter().enumerate() {
            let n = c.len() as i64;
            if let Some(nx) = chunks.get(i + 1) { m.engram_prefetch(c, nx); }
            if super::model::ced_on() { if let Some(v) = m.prefill_ced(&mut seq, c, i + 1 == chunks.len()) { x = Some(v); } }
            else { x = Some(m.forward(&mut seq, c, Some(&[n - 1]))); }
        }
        let lg = m.logits(&x.unwrap());
        crate::rtorch::Cuda::synchronize(0);
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("prefill", pre_ms);
        let mut tok = lg.argmax(-1, false).int64_value(&[0]);
        let mut steps = Vec::new();
        let mut toks = vec![tok];
        for _ in 0..decode_n {
            let t = std::time::Instant::now();
            tok = m.step_logits(&mut seq, &[tok]).argmax(-1, false).int64_value(&[0]);
            steps.push(t.elapsed().as_secs_f64() * 1e3);
            toks.push(tok);
        }
        // DS41_BENCH_DUMP=<file> (rank 0, round 1): the prompt's last logits (FP32 bytes) and the greedy tokens after it,
        // to compare prefill paths bit for bit
        if let (0, 0, Ok(f)) = (round, tp.rank, std::env::var("DS41_BENCH_DUMP")) {
            let v: Vec<f32> = Vec::<f32>::try_from(lg.to_kind(Kind::Float).to_device(Device::Cpu).view(-1)).unwrap();
            let mut b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            b.extend(toks.iter().flat_map(|x| x.to_le_bytes()));
            std::fs::write(&f, b).expect("DS41_BENCH_DUMP");
            eprintln!("[ds41-bench] dumped to {f}: tokens {toks:?}");
        }
        report("decode", steps.iter().sum());
        steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if steps.is_empty() { 0.0 } else { steps[steps.len() / 2] };
        // batched decode: B sequences sharing the prompt state (copies of the prefilled sequence)
        // (rows start from different tokens, so they route to different experts as independent requests do;
        // DS41_BENCH_BATCH=2,4 the batch sizes, 0 none)
        let batches: Vec<usize> = match std::env::var("DS41_BENCH_BATCH") {
            Ok(v) if v == "0" => vec![],
            Ok(v) => v.split(',').map(|b| b.trim().parse().expect("DS41_BENCH_BATCH")).collect(),
            Err(_) => vec![2, 4],
        };
        for b in batches {
            let mut seqs: Vec<Seq> = (0..b).map(|_| m.new_seq(cap)).collect();
            for sq in seqs.iter_mut() { for c in ids.chunks(chunk) { let n = c.len() as i64; let _ = m.forward(sq, c, Some(&[n - 1])); } }
            let mut toks: Vec<i64> = (0..b as i64).map(|i| if i == 0 { tok } else { 1000 + (tok + 7919 * i) % 120000 }).collect();
            let mut st = Vec::new();
            for _ in 0..decode_n.min(32) {
                let t = std::time::Instant::now();
                let mut refs: Vec<&mut Seq> = seqs.iter_mut().collect();
                let lg = m.decode_logits(&mut refs, &toks);
                let am: Vec<i64> = Vec::<i64>::try_from(lg.argmax(-1, false).to_device(Device::Cpu)).unwrap();
                toks = am;
                st.push(t.elapsed().as_secs_f64() * 1e3);
            }
            st.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = st.get(st.len() / 2).copied().unwrap_or(0.0);
            if tp.rank == 0 { eprintln!("[ds41-bench] round {round}: batched decode B={b}: median {med:.2} ms/step = {:.1} tok/s total", b as f64 * 1e3 / med.max(1e-9)); }
        }
        if tp.rank == 0 {
            eprintln!("[ds41-bench] round {round}: prefill {prompt_len} tokens (chunk {chunk}) {pre_ms:.0} ms = {:.0} tok/s; decode {decode_n}: median {med:.2} ms/token = {:.1} tok/s",
                prompt_len as f64 / pre_ms * 1e3, 1e3 / med.max(1e-9));
        }
    }
}

/// Order offline row traces by layer and then by producer.
fn dbg_key(name: &str) -> (i64, i64, String) {
    let l = name[1..].split('.').next().and_then(|v| v.parse().ok()).unwrap_or(999);
    let what = name.splitn(2, '.').nth(1).unwrap_or("").trim_end_matches('*').to_string();
    let order = ["x", "qr", "q", "kv", "o", "y_local", "y", "h2", "x2", "moe", "h"];
    let k = order.iter().position(|o| *o == what).unwrap_or(order.len()) as i64;
    (l, k, what)
}
/// Row equality uses the original storage bits. Wider arithmetic is for
/// error magnitudes only. Nonfinite operands always require investigation.
fn row_errors(a: &Tensor, b: &Tensor, first: i64, bad: &mut Vec<i64>) -> (f64, f64) {
    assert_eq!(a.kind(), b.kind());
    assert_eq!(a.size(), b.size());
    let cols = a.numel() / a.size()[0] as usize;
    let bytes = cols * a.kind().elt_size_in_bytes();
    let collect = |t: &Tensor| {
        let mut raw = vec![0; t.numel() * t.kind().elt_size_in_bytes()];
        let mut values = vec![0f64; t.numel()];
        t.copy_data_u8(&mut raw, t.numel() * t.kind().elt_size_in_bytes());
        t.copy_data(&mut values, t.numel());
        (raw, values)
    };
    let (raw, values) = collect(a);
    let (reference, truth) = collect(b);
    let (mut md, mut mr) = (0f64, 0f64);
    for (j, (x, y)) in values.chunks_exact(cols).zip(truth.chunks_exact(cols)).enumerate() {
        let span = j * bytes..(j + 1) * bytes;
        let mut unequal = raw[span.clone()] != reference[span];
        for (&u, &v) in x.iter().zip(y) {
            if !u.is_finite() || !v.is_finite() {
                unequal = true;
                md = f64::INFINITY;
            }
            md = md.max((u - v).abs());
            mr = mr.max(v.abs());
        }
        if unequal {
            bad.push(first + j as i64);
        }
    }
    (md, mr)
}

type Trace = Vec<(String, Tensor)>;

/// Report gaps separately. In particular a pre-reduction local projection
/// cannot replace the global attention output in a cross-shape comparison.
fn dbg_diffs(wide: &Trace, refs: &[Trace], split: &[usize]) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    use std::collections::BTreeMap;
    fn index(items: &Trace) -> BTreeMap<&str, &Tensor> {
        let mut map = BTreeMap::new();
        for (k, t) in items.iter().filter(|(k, _)| k.ends_with('*')) {
            assert!(map.insert(k.as_str(), t).is_none(), "ambiguous row trace {k}");
        }
        map
    }
    assert_eq!(refs.len(), split.len());
    let batched = index(wide);
    let singles: Vec<_> = refs.iter().map(index).collect();
    let (mut out, mut gaps) = (Vec::new(), Vec::new());
    let total = split.iter().sum::<usize>() as i64;
    if batched.is_empty() {
        gaps.push(json!(["*", "missing batched trace"]));
    }
    for (&name, &w) in &batched {
        let mut rows_bad = Vec::new();
        let (mut md, mut mr) = (0f64, 0f64);
        let mut off = 0;
        for (s, rd) in singles.iter().enumerate() {
            let n = split[s] as i64;
            let start = off;
            off += n;
            let Some(&r) = rd.get(name) else {
                gaps.push(json!([name, s, "missing reference"]));
                continue;
            };
            let (a, b) = (w.size(), r.size());
            if n == 0 || a.first() != Some(&total) || b.first() != Some(&n)
                || a[1..] != b[1..] || r.kind() != w.kind() || r.numel() == 0
            {
                gaps.push(json!([name, s, "incompatible", a, b, format!("{:?}", w.kind()), format!("{:?}", r.kind())]));
                continue;
            }
            let (delta, peak) = row_errors(&w.narrow(0, start, n), r, start, &mut rows_bad);
            md = md.max(delta);
            mr = mr.max(peak);
        }
        if !rows_bad.is_empty() {
            out.push((dbg_key(name), json!([name, rows_bad, md, mr])));
        }
    }
    for (s, rd) in singles.iter().enumerate() {
        for &name in rd.keys().filter(|k| !batched.contains_key(**k)) {
            gaps.push(json!([name, s, "missing batched"]));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    (out.into_iter().map(|x| x.1).collect(), gaps)
}

#[cfg(test)]
mod trace_tests {
    use super::*;

    fn row(name: &str, x: &[f32]) -> Trace {
        vec![(name.to_owned(), Tensor::from_slice(x).reshape([-1, 1]))]
    }

    #[test]
    fn compares_storage_bits_and_rejects_nonfinite_values() {
        let a = row("L3.moe*", &[1., -0., 2., f32::NAN]);
        let b = [row("L3.moe*", &[1., 0.]), row("L3.moe*", &[3., f32::NAN])];
        let (diff, missing) = dbg_diffs(&a, &b, &[2, 2]);
        assert!(missing.is_empty());
        assert_eq!(diff[0][1], json!([1, 2, 3]));
    }

    #[test]
    fn missing_or_different_stages_are_not_equality() {
        let a = row("L3.y*", &[0., 0.]);
        let b = [row("L3.y*", &[0.]), row("L3.y_local*", &[0.])];
        let (diff, gaps) = dbg_diffs(&a, &b, &[1, 1]);
        assert!(diff.is_empty());
        assert_eq!(gaps.len(), 2);
        let (_, gaps) = dbg_diffs(&a, &[row("L3.y*", &[0.])], &[2]);
        assert_eq!(gaps.len(), 1);
        let (diff, gaps) = dbg_diffs(&a, &[row("L3.y*", &[0., 0.])], &[2]);
        assert!(diff.is_empty() && gaps.is_empty());
    }
}

#[path = "vprobe_state.rs"]
mod vprobe_state;

/// Check-only consumers. Include all committed KV rows, not unused capacity.
pub(super) fn committed_state(m: &Model, s: &Seq) -> std::collections::BTreeMap<String, (usize, String)> {
    vprobe_state::capture(m, s)
}

// Values that compare equal can still differ in their sign bit at zero.
// Conversely identical NaN payloads must match in a bitwise diagnostic.
pub(super) fn exact_logit_rows(a: &Tensor, b: &Tensor) -> i64 {
    assert!(a.dim() == 2 && a.size() == b.size() && a.kind() == b.kind());
    let raw = |v: &Tensor| v.contiguous().view_dtype(Kind::Uint8);
    raw(a).eq_tensor(&raw(b)).all_dim(1, false).to_kind(Kind::Float)
        .sum(Kind::Float).double_value(&[]) as i64
}

/// DS41_VPROBE=<plan.json> DS41_VPROBE_OUT=<dir> (`ds41-bench <ckpt> <hash> 0 0`, every TP3 rank; rank 0 writes):
/// teacher-forced verify rows. The plan: groups {ctx: [ids per sequence], cont: [ids per sequence], rounds: [[rows per
/// sequence]]}. Per group every context is prefilled (CED, 2048-token chunks); per round each sequence's next rows of
/// its continuation are (1) verified for all sequences in one row-graph call (the >16-row path under test), then rolled
/// back completely, and (2) run one sequence at a time (<= 8 rows each: the c=1 path), which commits them. Writes the
/// full FP32 logits of (1) to wide.f32 and of (2) to ref.f32 (rows in the same order), the head inputs recovered from
/// rank 0's logits slice (least squares over the head rows, rounded to BF16; exact when the head reproduces the slice
/// bit for bit, counted per row in meta.json) to wide_x.f32 / ref_x.f32. DS41_VPROBE_NOWIDE=1: only (2).
/// DS41_VPROBE_DIRECT=1 dumps the actual input to the head (also without BF16 head storage).
/// DS41_VPROBE_STATE=1 reads hidden state directly and checks partial commit, rollback and resume on all ranks.
fn vprobe(m: &Model, plan: &Path, out: &Path, rank: usize) {
    use std::io::Write;
    let _g = crate::rtorch::no_grad_guard();
    let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(plan).expect("plan")).expect("plan json");
    let ids = |x: &serde_json::Value| -> Vec<Vec<i64>> {
        x.as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|t| t.as_i64().unwrap()).collect()).collect()
    };
    let state = std::env::var("DS41_VPROBE_STATE").is_ok_and(|v| v == "1");
    let direct = !state && std::env::var("DS41_VPROBE_DIRECT").is_ok_and(|v| v == "1");
    let nowide = std::env::var("DS41_VPROBE_NOWIDE").is_ok_and(|v| v == "1");
    let reps: usize = std::env::var("DS41_VPROBE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // DS41_VPROBE_NODUMP=1: no logits / head-input files (timing runs)
    let nodump = std::env::var("DS41_VPROBE_NODUMP").is_ok_and(|v| v == "1");
    let w0 = rank == 0;
    if w0 { std::fs::create_dir_all(out).unwrap(); }
    let file = |n: &str| std::io::BufWriter::new(std::fs::File::create(out.join(n)).unwrap());
    let mut f = (w0 && !state && !nodump).then(|| [file("wide.f32"), file("ref.f32"), file("wide_x.f32"), file("ref_x.f32")]);
    let put = |w: &mut std::io::BufWriter<std::fs::File>, t: &Tensor| {
        let v: Vec<f32> = Vec::<f32>::try_from(t.to_kind(Kind::Float).to_device(Device::Cpu).contiguous().view(-1)).unwrap();
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_all(&b).unwrap();
    };
    // x = (H^T H)^-1 H^T l over rank 0's head rows (FP64), rounded to BF16; exact rows: the head gives l back bit for bit
    assert!(state || direct || nodump || !w0 || m.head.size()[0] > 0, "ds41-vprobe requires DS41_KEEP_BF16_HEAD=1");
    let h64 = (f.is_some() && !direct).then(|| m.head.to_kind(Kind::Double));
    let chol = h64.as_ref().map(|h| h.tr().matmul(h).linalg_cholesky(false));
    // A least-squares inverse of rounded logits can miss individual BF16
    // values near zero. Obtain the input from the very same forward pass.
    let evaluate = |seqs: &mut [&mut Seq], ids: &[Vec<i64>]| {
        if direct {
            let (x, _) = m.with_skip_head(|| m.forward_rows_local(seqs, ids));
            (m.logits_local(&x), Some(x))
        } else {
            (m.forward_rows_local(seqs, ids).0, None)
        }
    };
    let recover = |loc: &Tensor, actual: Option<Tensor>| -> (Tensor, i64) {
        let x = actual.unwrap_or_else(|| {
            let (h, c) = (h64.as_ref().unwrap(), chol.as_ref().unwrap());
            let rhs = h.tr().matmul(&loc.to_kind(Kind::Double).tr());
            rhs.cholesky_solve(c, false).tr().to_kind(Kind::BFloat16).contiguous()
        });
        let back = m.logits_local(&x);
        let ok = exact_logit_rows(&back, loc);
        (x, ok)
    };
    let mut meta = Vec::new();
    let t0 = std::time::Instant::now();
    for (gi, g) in v.as_array().unwrap().iter().enumerate() {
        let ctx = ids(&g["ctx"]);
        let cont = ids(&g["cont"]);
        let rounds: Vec<Vec<usize>> = g["rounds"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect()).collect();
        let b = ctx.len();
        let mut seqs: Vec<Seq> = (0..b).map(|s| {
            let need: usize = rounds.iter().map(|r| r[s]).sum();
            assert!(need <= cont[s].len(), "group {gi} sequence {s}: continuation too short");
            m.new_seq(((ctx[s].len() + need + 64) as i64 + 255) / 256 * 256)
        }).collect();
        for s in 0..b {
            let n = ctx[s].len();
            for (i, c) in ctx[s].chunks(2048).enumerate() { let _ = m.prefill_ced(&mut seqs[s], c, (i + 1) * 2048 >= n); }
            let _ = m.last_hidden.borrow_mut().take();
        }
        let mut cur = vec![0usize; b];
        for (ri, r) in rounds.iter().enumerate() {
            let rows: Vec<Vec<i64>> = (0..b).map(|s| cont[s][cur[s]..cur[s] + r[s]].to_vec()).collect();
            if state {
                assert!(r.iter().all(|&x| x > 0 && x <= m.c.window as usize));
                vprobe_state::check(m,&mut seqs,&rows,rank,gi,ri);
                for s in 0..b { cur[s] += r[s]; }
                continue;
            }
            let mut rec = json!({"group": gi, "round": ri, "split": r, "total": r.iter().sum::<usize>(), "pos": seqs.iter().map(|s| s.pos).collect::<Vec<_>>()});
            if !nowide {
                // DS41_VPROBE_REPS=k: first k timed batched calls (synchronized, rank 0's wall ms), each rolled back
                if reps > 0 {
                    let mut ms = Vec::new();
                    for _ in 0..reps {
                        let rbs: Vec<_> = (0..b).map(|s| m.spec_checkpoint(&seqs[s], r[s] as i64)).collect();
                        crate::rtorch::Cuda::synchronize(0);
                        let t = std::time::Instant::now();
                        let _ = { let mut v: Vec<&mut Seq> = seqs.iter_mut().collect(); m.forward_rows_local(&mut v, &rows) };
                        crate::rtorch::Cuda::synchronize(0);
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                        for (s, rb) in rbs.into_iter().enumerate() { m.spec_rollback(&mut seqs[s], rb, 0); }
                    }
                    rec["ms"] = json!(ms);
                }
                let rbs: Vec<_> = (0..b).map(|s| m.spec_checkpoint(&seqs[s], r[s] as i64)).collect();
                let (loc, actual) = { let mut v: Vec<&mut Seq> = seqs.iter_mut().collect(); evaluate(&mut v, &rows) };
                let full = m.logits_full(&loc);
                for (s, rb) in rbs.into_iter().enumerate() { m.spec_rollback(&mut seqs[s], rb, 0); }
                if let Some(f) = f.as_mut() {
                    put(&mut f[0], &full);
                    let (x, ok) = recover(&loc, actual);
                    put(&mut f[2], &x);
                    rec["x_exact_wide"] = json!(ok);
                }
            }
            let wdbg = super::model::take_rows_debug();
            let mut rdbg = Vec::new();
            let mut ok_ref = 0;
            for s in 0..b {
                let (loc, actual) = evaluate(&mut [&mut seqs[s]], std::slice::from_ref(&rows[s]));
                rdbg.push(super::model::take_rows_debug());
                let full = m.logits_full(&loc);
                if let Some(f) = f.as_mut() {
                    put(&mut f[1], &full);
                    let (x, ok) = recover(&loc, actual);
                    put(&mut f[3], &x);
                    ok_ref += ok;
                }
            }
            rec["x_exact_ref"] = json!(ok_ref);
            // DS41_DEBUG_ROWS=2: per recorded tensor (layer order), the rows of the batched call that differ from the c=1
            // reference: the first differing (layer, tensor) and every differing one with its max |diff| / max |ref|
            if w0 && !nowide && super::model::debug_rows_all() {
                let (diffs, gaps) = dbg_diffs(&wdbg, &rdbg, r);
                rec["diffs"] = json!(diffs);
                rec["unmatched"] = json!(gaps);
            }
            for s in 0..b { cur[s] += r[s]; }
            if w0 && ri % 10 == 0 { eprintln!("[ds41-vprobe] group {gi} round {ri} ({:.0} s): {rec}", t0.elapsed().as_secs_f64()); }
            meta.push(rec);
        }
    }
    if let Some(f) = f.as_mut() { for w in f.iter_mut() { w.flush().unwrap(); } }
    if w0 && !state {
        let j = json!({"vocab": m.c.vocab, "v0": m.sp.v0, "v1": m.sp.v1, "dim": m.c.dim, "nowide": nowide, "direct": direct, "rounds": meta});
        std::fs::write(out.join("meta.json"), serde_json::to_string(&j).unwrap()).unwrap();
        eprintln!("[ds41-vprobe] done: {} rounds in {:.0} s", j["rounds"].as_array().unwrap().len(), t0.elapsed().as_secs_f64());
    }
}

/// `ds41-spec <ckpt> <engram_hash.json> <golden.safetensors> <n_new> [temperature]` (DS41_MTP=1): the golden ids as the
/// prompt, then n_new tokens by plain decoding and by DSpark speculative decoding (same sampling keys); reports how
/// many tokens agree (exact for the method up to the verify chunk's own summation order), the accepted drafts per
/// round and the speed of both.
pub fn spec(ckpt: &Path, hash: &str, golden: &Path, n_new: usize, temp: f32) {
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let dev = Device::Cuda(0);
    let gold: std::collections::HashMap<String, Tensor> = Tensor::read_safetensors(golden).expect("golden").into_iter().collect();
    let mut ids: Vec<i64> = Vec::<i64>::try_from(&gold["ids"]).unwrap();
    if let Some(n) = std::env::var("DS41_SPEC_PROMPT").ok().and_then(|v| v.parse::<usize>().ok()) { ids.truncate(n); }
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, (hash != "-").then(|| Path::new(hash)), dev);
    assert!(m.mtp.is_some(), "DS41_MTP=1 required");
    let cap = ((ids.len() + n_new + 64) as i64 + 255) / 256 * 256;
    let seed = 1234u64;
    let prefill = |seq: &mut Seq| -> Tensor {
        let mut lg = None;
        for c in ids.chunks(2048) {
            let n = c.len() as i64;
            let x = m.forward(seq, c, Some(&[n - 1]));
            if let Some(h) = m.last_hidden.borrow_mut().take() { let p0 = seq.pos - h.size()[0]; m.mtp_seed(seq, &h, p0); }
            lg = Some(m.logits(&x));
        }
        lg.unwrap()
    };
    // DS41_SPEC_SWEEP=p1,p2,..: one round per DS41_SPEC_MIN_P value (after a warm-up round with the first)
    let sweep: Vec<String> = std::env::var("DS41_SPEC_SWEEP").map(|v| v.split(',').map(|x| x.to_string()).collect()).unwrap_or_default();
    let n_rounds = if sweep.is_empty() { 2 } else { sweep.len() + 1 };
    for round in 0..n_rounds {
        if !sweep.is_empty() {
            let v = &sweep[round.saturating_sub(1)];
            std::env::set_var("DS41_SPEC_MIN_P", v);
            if tp.rank == 0 { eprintln!("[ds41-spec] round {round}: DS41_SPEC_MIN_P={v}"); }
        }
        // plain
        let mut seq = m.new_seq(cap);
        let lg = prefill(&mut seq);
        let mut tok = super::serve::sample(&lg, temp, seed, seq.pos);
        let mut plain = vec![tok];
        crate::rtorch::Cuda::synchronize(0);
        let t0 = std::time::Instant::now();
        while plain.len() < n_new {
            let p = seq.pos + 1;
            tok = super::serve::sample(&m.step_logits(&mut seq, &[tok]), temp, seed, p);
            plain.push(tok);
        }
        crate::rtorch::Cuda::synchronize(0);
        let t_plain = t0.elapsed().as_secs_f64();
        // speculative
        let mut seq = m.new_seq(cap);
        let lg = prefill(&mut seq);
        let mut tok = super::serve::sample(&lg, temp, seed, seq.pos);
        let mut spec = vec![tok];
        let mut hist = vec![0usize; 8];
        let mut rounds = 0;
        let mut drafted = 0;
        crate::rtorch::Cuda::synchronize(0);
        let t0 = std::time::Instant::now();
        while spec.len() < n_new {
            let (out, nd) = m.spec_round(&mut seq, tok, temp, seed);
            drafted += nd;
            hist[(out.len() - 1).min(7)] += 1;
            rounds += 1;
            tok = *out.last().unwrap();
            spec.extend(out);
        }
        crate::rtorch::Cuda::synchronize(0);
        let t_spec = t0.elapsed().as_secs_f64();
        let pr = super::model::take_prof();
        if tp.rank == 0 && super::model::profiling() { eprintln!("[ds41-spec] round {round} profile (ms over {rounds} rounds): {pr:?}"); }
        spec.truncate(n_new);
        let lead = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
        let same = plain.iter().zip(&spec).filter(|(a, b)| a == b).count();
        // teacher-forced plain decoding along the speculative output: where its greedy token differs, the logit gap
        // between its choice and the speculative token (near ties = summation-order noise of the verify chunks)
        let mut seq = m.new_seq(cap);
        let _ = prefill(&mut seq);
        let mut gaps = Vec::new();
        for i in 0..spec.len() - 1 {
            let lg = m.step_logits(&mut seq, &[spec[i]]);
            let am = lg.argmax(-1, false).int64_value(&[0]);
            if am != spec[i + 1] && temp == 0.0 {
                gaps.push((i + 1, lg.double_value(&[0, am]) - lg.double_value(&[0, spec[i + 1]])));
            }
        }
        if tp.rank == 0 { eprintln!("[ds41-spec] round {round}: teacher-forced plain disagrees at {} of {} positions: (position, logit gap) {:?}", gaps.len(), spec.len() - 1, gaps); }
        if tp.rank == 0 {
            eprintln!("[ds41-spec] round {round} temp {temp}: plain {:.1} tok/s, spec {:.1} tok/s ({rounds} rounds, {:.2} tokens/round, {:.2} drafts verified/round, accepted-drafts histogram {:?})",
                n_new as f64 / t_plain, n_new as f64 / t_spec, n_new as f64 / rounds as f64, drafted as f64 / rounds as f64, &hist[..7]);
            eprintln!("[ds41-spec] round {round}: identical leading tokens {lead}/{n_new}, positionwise equal {same}/{n_new}");
        }
    }
}

/// `ds41-dspark-golden <ckpt> <engram_hash.json> <dspark.safetensors>` (DS41_MTP=1): the draft of bench/ds41/ref/
/// ref_dspark.py (official DSparkBlock) against the engine's: prefill the prompt, seed the stages, draft from the
/// golden's token; reports draft ids, confidences and the per-step draft logits (top-1 agreement, KL).
pub fn dspark_golden(ckpt: &Path, hash: &str, golden: &Path) {
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let dev = Device::Cuda(0);
    let gold: std::collections::HashMap<String, Tensor> = Tensor::read_safetensors(golden).expect("golden").into_iter().collect();
    let ids: Vec<i64> = Vec::<i64>::try_from(&gold["ids"]).unwrap();
    let t = gold["t"].int64_value(&[0]);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, (hash != "-").then(|| Path::new(hash)), dev);
    let cap = ((ids.len() + 64) as i64 + 255) / 256 * 256;
    let mut seq = m.new_seq(cap);
    let mut lg = None;
    for c in ids.chunks(2048) {
        let n = c.len() as i64;
        let x = m.forward(&mut seq, c, Some(&[n - 1]));
        if let Some(h) = m.last_hidden.borrow_mut().take() { let p0 = seq.pos - h.size()[0]; m.mtp_seed(&mut seq, &h, p0); }
        lg = Some(m.logits(&x));
    }
    let main_t = lg.unwrap().argmax(-1, false).int64_value(&[0]);
    *m.draft_debug.borrow_mut() = Some(Vec::new());
    let (d, cf) = m.mtp_draft(&[&mut seq], &[t], &[0.0], &[0]);
    let rows = m.draft_debug.borrow_mut().take().unwrap();
    let ours = Tensor::cat(&rows, 0);
    let refl = gold["draft_logits"].to_device(dev);
    let r = compare("draft_logits", &refl, &ours);
    if tp.rank == 0 {
        eprintln!("[ds41-dspark-golden] main greedy token {main_t} (golden {t}); drafts {:?} (golden {:?})", d[0], Vec::<i64>::try_from(&gold["draft_ids"]).unwrap());
        eprintln!("[ds41-dspark-golden] confidence {:?} (golden {:?})", cf[0], Vec::<f32>::try_from(&gold["confidence"]).unwrap());
        eprintln!("[ds41-dspark-golden] {r}");
    }
}

/// `ds41-ar-bench`: the TP allreduce at prefill sizes (FP32 [rows, 5120]), time per call and effective rate, plus a
/// bitwise check against the rank-ordered sum computed locally from every rank's known input.
pub fn ar_bench() {
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    let dev = Device::Cuda(0);
    // decode-size latency: 100 back-to-back all-reduces of 1..4 rows inside one CUDA graph (as in the decode graphs)
    for (i, n) in [4i64, 1024, 5120, 20480].into_iter().enumerate() {
        use crate::tp::graph::{begin_pool, end, Owned};
        let x = Tensor::ones([100, n], (Kind::Float, dev));
        let inputs: Vec<_> = (0..100).map(|j| x.select(0, j)).collect();
        crate::tp::allreduce(&Tensor::ones([1, n], (Kind::Float, dev)));
        crate::rtorch::Cuda::synchronize(0);
        begin_pool(0xa11 + i as i64).expect("capture begin");
        for input in &inputs { crate::tp::allreduce(input); }
        end().expect("capture end");
        let g = Owned::take();
        g.replay();
        crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now();
        for _ in 0..10 { g.replay(); }
        crate::rtorch::Cuda::synchronize(0);
        let us = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
        crate::tp::check_probe_replays(&x, 1 + 10);
        if tp.rank == 0 { eprintln!("[ds41-ar-bench] graph: {n} floats ({:.1} KB): {us:.1} us per all-reduce", n as f64 * 4.0 / 1024.0); }
    }
    // decode-size row all-gather (rdma_arn rows, ag): each rank's [T, 608] BF16 block (a third of the joint q / kv
    // projection's columns), 100 back-to-back inside one graph
    for (i, t) in [1i64, 2, 4, 8].into_iter().enumerate() {
        use crate::tp::graph::{begin_pool, end, Owned};
        extern "C" { fn rs_sp_all_gather(i: *const std::ffi::c_void, o: *mut std::ffi::c_void, bytes: i64, async_: i32) -> i32; }
        let x = (Tensor::arange(t * 608, (Kind::Float, dev)) + 1000.0 * tp.rank as f64).to_kind(Kind::BFloat16);
        let out = Tensor::zeros([tp.world as i64 * t * 608], (Kind::BFloat16, dev));
        let ag = || assert_eq!(unsafe { rs_sp_all_gather(x.data_ptr(), out.data_ptr(), t * 608 * 2, 0) }, 0, "rs_sp_all_gather");
        ag();
        crate::rtorch::Cuda::synchronize(0);
        let want = Tensor::cat(&(0..tp.world).map(|r| (Tensor::arange(t * 608, (Kind::Float, dev)) + 1000.0 * r as f64).to_kind(Kind::BFloat16)).collect::<Vec<_>>(), 0);
        let direct = crate::tp::probe_equal(&out, &want);
        begin_pool(0xa21 + i as i64).expect("capture begin");
        for _ in 0..100 { ag(); }
        end().expect("capture end");
        let g = Owned::take();
        g.replay();
        crate::rtorch::Cuda::synchronize(0);
        let _ = out.shallow_clone().zero_();
        crate::rtorch::Cuda::synchronize(0);
        let t0 = std::time::Instant::now();
        for _ in 0..10 { g.replay(); }
        crate::rtorch::Cuda::synchronize(0);
        let us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
        let same = direct && crate::tp::probe_equal(&out, &want);
        assert!(same, "all-gather differs at {t} rows");
        if tp.rank == 0 { eprintln!("[ds41-ar-bench] graph: all-gather [{t} x 608] BF16 per rank: {us:.1} us, correct: {same}"); }
    }
    for rows in [1i64, 64, 512, 2048, 4096] {
        let n = rows * 5120;
        let mk = |r: usize| Tensor::arange(n, (Kind::Float, dev)).sin() * (r as f64 + 1.0) + 0.1 * r as f64;
        let want = (1..tp.world).fold(mk(0), |sum, r| sum + mk(r));
        let x = mk(tp.rank);
        crate::tp::allreduce(&x);
        let same = crate::tp::probe_equal(&x, &want);
        assert!(same, "rank-ordered sum differs at {rows} rows");
        let iters = if rows >= 2048 { 10 } else { 50 };
        crate::rtorch::Cuda::synchronize(0);
        let t = std::time::Instant::now();
        for _ in 0..iters { let y = mk(tp.rank); crate::tp::allreduce(&y); }
        crate::rtorch::Cuda::synchronize(0);
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        if tp.rank == 0 {
            eprintln!("[ds41-ar-bench] rows {rows:5} ({:6.1} MB): {us:9.1} us/call (incl. input), {:5.1} GB/s of buffer, bitwise rank-ordered: {same}",
                      n as f64 * 4.0 / 1e6, n as f64 * 4.0 / us / 1e3);
        }
    }
}

/// `ds41-ckpt-test <ckpt> <engram_hash> <p> [len]` (every rank; DS41 prefix cache): the state captured at position p inside
/// one prefill chunk of `len` (4096) tokens against the state of a prefill cut at p (window rings, compressor open
/// groups, CED tail, compressed rows, n-gram history), then both continued with the same 300 tokens: last-row logits.
pub fn ckpt_test(ckpt: &Path, hash: &str, p: i64, len: i64) {
    assert!(p > 0 && p < len && len.checked_add(300).is_some(), "checkpoint must be inside the chunk");
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let dev = Device::Cuda(0);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, (hash != "-").then(|| Path::new(hash)), dev);
    let mut rng = 0x2545F4914F6CDD1Du64;
    let ids: Vec<i64> = (0..len + 300).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % 120000) as i64 + 1000 }).collect();
    let cap = len.max(p + 300).max(8192);
    let mut a = m.new_seq(cap);
    a.ck_req = vec![p];
    let _ = m.prefill_ced(&mut a, &ids[..len as usize], false);
    let capt = a.ck_cap.remove(&p).expect("no capture");
    let mut b = m.new_seq(cap);
    let _ = m.prefill_ced(&mut b, &ids[..p as usize], false);
    let mut report = Vec::new();
    let mut cmp = |name: String, x: &Tensor, y: &Tensor| {
        let d = (x.to_kind(Kind::Float) - y.to_kind(Kind::Float)).abs().max().double_value(&[]);
        if d != 0.0 || name.starts_with("win.0") { report.push(format!("{name} {d:.3e}")); }
        d
    };
    let mut worst = 0f64;
    for (l, w) in &capt.win { worst = worst.max(cmp(format!("win.{l}"), w, &b.win[*l])); }
    for (s, (k, sc)) in &capt.cs {
        let r = p % m.c.compress[*s];
        if r > 0 { worst = worst.max(cmp(format!("csk.{s}"), &k.narrow(0, 0, r), &b.cstate[s].0.narrow(0, 0, r))); worst = worst.max(cmp(format!("css.{s}"), &sc.narrow(0, 0, r), &b.cstate[s].1.narrow(0, 0, r))); }
    }
    let (ch, cp) = capt.ced.as_ref().expect("no ced capture");
    let (bh, bp, be) = b.ced_tail.as_ref().unwrap();
    assert_eq!(*be, p);
    worst = worst.max(cmp("ced_h".into(), ch, bh));
    worst = worst.max(cmp("ced_pm".into(), cp, bp));
    for (s, t) in &b.ckv { let r = m.c.compress[*s]; worst = worst.max(cmp(format!("ckv.{s}"), &a.ckv[s].narrow(0, 0, p / r), &t.narrow(0, 0, p / r))); worst = worst.max(cmp(format!("ikv.{s}"), &a.ikv[s].narrow(0, 0, p / r), &b.ikv[s].narrow(0, 0, p / r))); }
    let hist_same = a.hist[..p as usize] == b.hist[..];
    // continue: a fresh sequence from the capture (as a restore would build it) vs b, the same 300 tokens
    let mut c2 = m.new_seq(cap);
    for (l, w) in c2.win.iter_mut().enumerate() { let _ = w.copy_(capt.win.get(&l).unwrap_or(&a.win[l])); }
    for (s, (k, sc)) in c2.cstate.iter_mut() { let (ck, cs) = &capt.cs[s]; let _ = k.copy_(ck); let _ = sc.copy_(cs); }
    for (s, t) in c2.ckv.iter_mut() { let r = m.c.compress[*s]; let _ = t.narrow(0, 0, p / r).copy_(&a.ckv[s].narrow(0, 0, p / r)); let _ = c2.ikv.get_mut(s).unwrap().narrow(0, 0, p / r).copy_(&a.ikv[s].narrow(0, 0, p / r)); }
    for (i, w) in c2.mtp_win.iter_mut().enumerate() { let _ = w.copy_(&a.mtp_win[i]); }
    c2.hist = a.hist[..p as usize].to_vec();
    c2.pos = p; c2.hw = p; c2.dec_pos = a.dec_pos;
    c2.ced_tail = Some((ch.shallow_clone(), cp.shallow_clone(), p));
    c2.ced_cnt = capt.cnt.as_ref().map(|c| (c.shallow_clone(), p));
    let rest = &ids[p as usize..(p + 300) as usize];
    // a checkpoint with dec_pos + window <= p stores no decoder rings (Model::pcache_win): a restore leaves them as they
    // were reset; filled with NaN instead, the continuation must give the same logits (never read)
    let enc = (m.c.n_layers / 2) as usize;
    let canary = (a.dec_pos + m.c.window <= p).then(|| {
        let mut c3 = m.new_seq(cap);
        for (l, w) in c3.win.iter_mut().enumerate() {
            if l < enc { let _ = w.copy_(capt.win.get(&l).unwrap_or(&a.win[l])); } else { let _ = w.fill_(f64::NAN); }
        }
        for (s, (k, sc)) in c3.cstate.iter_mut() { let (ck, cs) = &capt.cs[s]; let _ = k.copy_(ck); let _ = sc.copy_(cs); }
        for (s, t) in c3.ckv.iter_mut() { let r = m.c.compress[*s]; let _ = t.narrow(0, 0, p / r).copy_(&a.ckv[s].narrow(0, 0, p / r)); let _ = c3.ikv.get_mut(s).unwrap().narrow(0, 0, p / r).copy_(&a.ikv[s].narrow(0, 0, p / r)); }
        for (i, w) in c3.mtp_win.iter_mut().enumerate() { let _ = w.copy_(&a.mtp_win[i]); }
        c3.hist = a.hist[..p as usize].to_vec();
        c3.pos = p; c3.hw = p; c3.dec_pos = a.dec_pos;
        c3.ced_tail = Some((ch.shallow_clone(), cp.shallow_clone(), p));
        c3.ced_cnt = capt.cnt.as_ref().map(|c| (c.shallow_clone(), p));
        let l3 = m.logits(&m.prefill_ced(&mut c3, rest, true).unwrap());
        let bad = c3.win.iter().map(|w| w.isnan().sum(Kind::Int64).int64_value(&[])).sum::<i64>();
        (l3, bad)
    });
    let la = m.logits(&m.prefill_ced(&mut c2, rest, true).unwrap());
    if let Some((l3, bad)) = &canary {
        let d = (&la - l3).abs().max().double_value(&[]);
        if tp.rank == 0 { eprintln!("[ds41-ckpt-test] NaN decoder rings (dec_pos {} <= p {p} - window): continued logits max |diff| {d:.3e}, NaN left in rings {bad}", a.dec_pos); }
        assert!(d == 0.0 && *bad == 0, "decoder rings of a checkpoint without them were read");
    }
    let lb = m.logits(&m.prefill_ced(&mut b, rest, true).unwrap());
    let ld = (&la - &lb).abs().max().double_value(&[]);
    // chunking noise: the same tokens in one chunk of p + 300
    let mut f = m.new_seq(cap);
    let lf = m.logits(&m.prefill_ced(&mut f, &ids[..(p + 300) as usize], true).unwrap());
    // A capture and an independently cut prefill need not have used
    // the same arithmetic shapes. Also check a fixed-size prompt whose
    // suffix alone changes, without moving any original forward.
    let state = vprobe_state::checkpoint(&m, &a, &capt, p);
    let mut other = ids[..len as usize].to_vec();
    for x in &mut other[p as usize..] { *x = (*x - 1000 + 49783) % 120000 + 1000; }
    let mut alt = m.new_seq(cap);
    alt.ck_req = vec![p];
    let _ = m.prefill_ced(&mut alt, &other, false);
    let changed = vprobe_state::checkpoint(&m, &alt, &alt.ck_cap[&p], p);
    vprobe_state::checkpoint_report(&state, &changed, [&la, &lb, &lf], tp.rank);
    // Map iteration order varies by process. Keep the log byte-stable.
    report.sort_unstable();
    let kl = |x: &Tensor, y: &Tensor| { let (px, py) = (x.log_softmax(-1, Kind::Float), y.log_softmax(-1, Kind::Float)); (px.exp() * (&px - &py)).sum(Kind::Float).double_value(&[]) };
    if tp.rank == 0 {
        eprintln!("[ds41-ckpt-test] KL: capture-continued vs cut-at-p {:.4}, one-chunk vs cut-at-p {:.4} (chunking noise), capture vs one-chunk {:.4}", kl(&lb, &la), kl(&lb, &lf), kl(&lf, &la));
        eprintln!("[ds41-ckpt-test] p {p} inside a {len}-token chunk: worst state |diff| {worst:.3e}, history {}; {}", if hist_same { "same" } else { "DIFFERENT" }, report.join(", "));
        eprintln!("[ds41-ckpt-test] continued 300 tokens: last-row logits max |diff| {ld:.3e} (top-1 {} vs {})", la.argmax(-1, false).int64_value(&[0]), lb.argmax(-1, false).int64_value(&[0]));
    }
}

/// Prefill one prompt into a fresh sequence, chunked at DS41_PREFILL_CHUNK (default 2048), nothing generated: the
/// shared body of the calibration / extraction feeds below.
fn prefill_prompt(m: &Model, ids: &[i64]) {
    let cap = ((ids.len() as i64 + 255) / 256) * 256;
    let mut seq = m.new_seq(cap);
    let chunk = std::env::var("DS41_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048);
    let n = ids.len();
    for (i, c) in ids.chunks(chunk).enumerate() {
        let _ = m.prefill_ced(&mut seq, c, (i + 1) * chunk >= n);
    }
    crate::rtorch::Cuda::synchronize(0);
}

/// `ds41-refusal-dir <ckpt> <harmful_ids.json> <harmless_ids.json> <engram_hash.json> <out.safetensors>` (all TP3
/// ranks, rank 0 writes): the GLM `glm-refusal-dir` flow for DS41 (docs/abliteration.md §2 / §3). Every prompt is prefilled
/// (CED, eager) with the ablate capture on; per layer the raw attention-input z's last SPARK_ABLATE_POSITIONS rows
/// (default 8, the assistant turn's opening tokens) are recorded, and mean(harmful) - mean(harmless) per layer and
/// position gives `directions_pos` / `directions` / `scores` / `direction`. Run with SPARK_ABLATE_CLAMP unset and
/// DS41_OVERLAP_ROWS=0 (the two-micro-batch path bypasses layer_forward, where the capture hook sits).
pub fn refusal_dir(ckpt: &Path, harmful: &Path, harmless: &Path, hash: &Path, out: &Path) {
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, Some(hash), Device::Cuda(0));
    let load = |p: &Path| -> Vec<Vec<i64>> { serde_json::from_reader(std::fs::File::open(p).unwrap_or_else(|e| panic!("{p:?}: {e}"))).unwrap() };
    let run = |set: &[Vec<i64>], name: &str| -> Vec<Vec<Tensor>> {
        let t0 = std::time::Instant::now();
        let r: Vec<Vec<Tensor>> = set.iter().map(|ids| {
            crate::ablate::capture_start();
            prefill_prompt(&m, ids);
            crate::ablate::capture_take()
        }).collect();
        eprintln!("[ds41-refusal-dir] rank{} {name}: {} prompts in {:.1}s", tp.rank, set.len(), t0.elapsed().as_secs_f64());
        r
    };
    let h = run(&load(harmful), "harmful");
    let n = run(&load(harmless), "harmless");
    if tp.rank == 0 { crate::ablate::save_directions(&h, &n, out); }
}

/// `ds41-feed <ckpt> <engram_hash.json> <ids.json>` (all TP3 ranks): teacher-forced prefill of every prompt, no
/// generation -- the calibration feed for SPARK_ABLATE_CLAMP_STATS (docs/abliteration.md §3): the clamp STATS mode itself
/// appends every site's projections to <dir>/L<layer>-<site>.f32 and the row counts to <dir>/calls.txt (rank 0). Use a
/// +-inf threshold skeleton file so nothing is edited while recording, and keep the feed order (normal corpus first,
/// then the 256 harmless prompts) that clamp_fit.py expects.
pub fn feed(ckpt: &Path, hash: &Path, ids_json: &Path) {
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    let m = Model::load(ckpt, tp.rank, tp.world, usize::MAX, Some(hash), Device::Cuda(0));
    let set: Vec<Vec<i64>> = serde_json::from_reader(std::fs::File::open(ids_json).unwrap_or_else(|e| panic!("{ids_json:?}: {e}"))).unwrap();
    let t0 = std::time::Instant::now();
    for (i, ids) in set.iter().enumerate() {
        prefill_prompt(&m, ids);
        if i % 32 == 0 || i + 1 == set.len() { eprintln!("[ds41-feed] rank{} {}/{} ({:.1}s)", tp.rank, i + 1, set.len(), t0.elapsed().as_secs_f64()); }
    }
    eprintln!("[ds41-feed] rank{} {} prompts, {} tokens, in {:.1}s", tp.rank, set.len(), set.iter().map(|v| v.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
}

/// `ds41-clamp-test` (single GPU, SPARK_ABLATE_CLAMP=<file> [SPARK_ABLATE_CLAMP_MIN=m]): the fused rms_norm vec
/// epilogue (shim/ds41_ops.cu, docs/abliteration.md §3) against the ATen reference -- fp32 z = w * x * rstd from the same
/// BF16 inputs, per-site clamp with the count gate and the reset at site (0, 0), two chained sites like one layer.
pub fn clamp_norm_test() {
    let _g = crate::rtorch::no_grad_guard();
    let c = crate::ablate::clamp().expect("SPARK_ABLATE_CLAMP");
    let dev = Device::Cuda(0);
    crate::rtorch::manual_seed(42);
    let (rows, n) = (512i64, 5120i64);
    let (w0, w1) = (Tensor::randn([n], (Kind::BFloat16, dev)) * 0.5, Tensor::randn([n], (Kind::BFloat16, dev)) * 0.5);
    c.register(&w0, 0, 0);
    c.register(&w1, 0, 1);
    let mut z = Tensor::randn([rows, n], (Kind::BFloat16, dev)) * 2.0;
    let mut count = vec![0i32; rows as usize];
    let mut worst = 0f64;
    for site in [0usize, 1usize] {
        let w = if site == 0 { &w0 } else { &w1 };
        let y = super::kern::rms_norm_cl(&z, w, 1e-5, &c.norm_args(w, rows).expect("site args")).expect("fused path");
        let xf = z.to_kind(Kind::Float);
        let rstd = (xf.square().mean_dim([-1].as_slice(), true, Kind::Float) + 1e-5).rsqrt();
        let z32 = &xf * w.to_kind(Kind::Float) * &rstd;
        let (tau, lo, tg) = c.site_thresholds(0, site);
        let cc = z32.matmul(&c.dirs().tr());                                   // [rows, k]
        let trig = cc.gt_tensor(&tau).logical_or(&cc.lt_tensor(&lo));
        let e = match &tg {
            Some(t) => (&cc - t) * trig.to_kind(Kind::Float),
            None => (&cc - &tau).relu() - (&lo - &cc).relu(),
        };
        let trig_n: Vec<i64> = Vec::try_from(trig.to_kind(Kind::Int64).sum_dim_intlist([1].as_slice(), false, Kind::Int64).to_device(Device::Cpu).reshape([-1])).unwrap();
        let mut ev: Vec<Tensor> = Vec::new();
        for r in 0..rows as usize {
            let t = (trig_n[r] > 0) as i32;
            let base = if site == 0 { 0 } else { count[r] };                    // reset at layer-0 attention input
            let nnow = base + t;
            count[r] = nnow;
            ev.push(if nnow >= c.min_m() { e.narrow(0, r as i64, 1) } else { Tensor::zeros([1, cc.size()[1]], (Kind::Float, dev)) });
        }
        let zref = &z32 - &Tensor::cat(&ev, 0).matmul(c.dirs());
        // the kernel stores BF16: compare against the rounded reference (the fp32 clamp orders differ slightly, so a
        // few elements may sit on the other side of a rounding boundary -- one ulp at most)
        let zb = zref.to_kind(Kind::BFloat16);
        let mism = y.ne_tensor(&zb).to_kind(Kind::Float).mean(Kind::Float).double_value(&[]);
        let d = (y.to_kind(Kind::Float) - &zref).square().sum(Kind::Float).double_value(&[]).sqrt()
            / zref.square().sum(Kind::Float).double_value(&[]).sqrt();
        eprintln!("[ds41-clamp-test] site {site}: rel-vs-fp32 {d:.2e}, bf16 mismatched {mism:.2e} (min {}, k {})", c.min_m(), c.dirs().size()[0]);
        worst = worst.max(mism);
        z = y;
    }
    eprintln!("[ds41-clamp-test] worst bf16 mismatch rate {worst:.2e} ({})", if worst < 2e-3 { "PASS" } else { "FAIL" });
    assert!(worst < 2e-3, "ds41-clamp-test");
}
