//! `qwen-gen <model_dir> <ids.json> <n_new> [logits_out.f32]`: prefill the prompt in chains of 16 rows,
//! then greedy-decode n_new tokens one row at a time; optionally dump the prompt logits (f32, [T, vocab]).
use super::model::Model;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use crate::rtorch::{Device, Kind, Tensor};

pub fn gen(dir: &Path, ids_path: &Path, n_new: usize, dump: Option<&Path>) {
    let _guard = crate::rtorch::no_grad_guard();
    let t0 = Instant::now();
    // QWEN_TAIL_ARMS="A;B;.." (each a comma list of VAR=value) with QWEN_TAIL=n: in one process, for every arm and every prompt
    // of the comma list `ids_path`, prefill all but the last n tokens and run those n (QWEN_TAIL_STEP rows at a time),
    // dumping their logits to <dump>_<arm index>_<prompt index>.f32
    if let (Ok(arms), Some(d)) = (std::env::var("QWEN_TAIL_ARMS"), dump) {
        let m = Model::load(dir);
        eprintln!("[qwen] load {:.1}s", t0.elapsed().as_secs_f64());
        let tail: usize = std::env::var("QWEN_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let step: usize = std::env::var("QWEN_TAIL_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(tail);
        let prompts: Vec<Vec<i64>> = ids_path.to_str().unwrap().split(',').map(|f| serde_json::from_reader(std::fs::File::open(f).expect("ids json")).expect("ids")).collect();
        for (ai, arm) in arms.split(';').enumerate() {
            let saved: Vec<(String, Option<String>)> = arm.split(',').filter(|kv| kv.contains('=')).map(|kv| {
                let (a, b) = kv.split_once('=').unwrap();
                let old = std::env::var(a).ok();
                std::env::set_var(a, b);
                (a.to_string(), old)
            }).collect();
            // QWEN_TAIL_LIST=n0,n1,.. (M9): per-prompt tails instead of QWEN_TAIL (teacher-forced answer rows of different lengths)
            let tails: Option<Vec<usize>> = std::env::var("QWEN_TAIL_LIST").ok().map(|v| v.split(',').map(|x| x.parse().expect("QWEN_TAIL_LIST")).collect());
            for (pi, ids) in prompts.iter().enumerate() {
                let tail = tails.as_ref().map_or(tail, |t| t[pi]);
                let mut seq = m.new_seq(ids.len() as i64 + 64);
                // QWEN_TAIL_PREFILL=1 (read per arm): the whole prompt through the prefill path, its own logits of the tail rows
                if std::env::var("QWEN_TAIL_PREFILL").as_deref() == Ok("1") {
                    let lg = m.prefill_tail(&mut seq, ids, tail);
                    // QWEN_TAIL_NLL=1 (M12, perplexity): instead of the logits, the next-token NLL of the tail rows that have a next
                    // token (fp64 log-softmax over the full vocabulary) -> <dump>_<arm>_<prompt>.nll.f32 [tail - 1]
                    if std::env::var("QWEN_TAIL_NLL").as_deref() == Ok("1") {
                        let n = tail as i64 - 1;
                        let tgt = Tensor::from_slice(&ids[ids.len() - n as usize..]).to_device(Device::Cuda(0));
                        let (mut nll, mut top) = (Vec::new(), 0i64);
                        for c in (0..n).step_by(256) {
                            let k = (n - c).min(256);
                            let x = lg.narrow(0, c, k).to_kind(Kind::Double).log_softmax(-1, Kind::Double);
                            let t = tgt.narrow(0, c, k);
                            nll.push(-x.gather(1, &t.unsqueeze(1), false).squeeze_dim(1));
                            top += x.argmax(-1, false).eq_tensor(&t).sum(Kind::Int64).int64_value(&[]);
                        }
                        let v: Vec<f32> = Vec::try_from(Tensor::cat(&nll, 0).to_kind(Kind::Float).to_device(Device::Cpu)).unwrap();
                        let path = format!("{}_{}_{}.nll.f32", d.display(), ai, pi);
                        std::fs::write(&path, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                        let s: f64 = v.iter().map(|&a| a as f64).sum();
                        eprintln!("[qwen] arm {} prompt {}: {} scored rows, mean NLL {:.5}, top-1 {} -> {}", ai, pi, n, s / n as f64, top, path);
                        continue;
                    }
                    let v: Vec<f32> = Vec::try_from(lg.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1)).unwrap();
                    let path = format!("{}_{}_{}.f32", d.display(), ai, pi);
                    std::fs::write(&path, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                    eprintln!("[qwen] arm {} '{}' prompt {}: {} tail rows (prefill path) -> {}", ai, arm, pi, tail, path);
                    continue;
                }
                let _ = m.prefill(&mut seq, &ids[..ids.len() - tail]);
                // QWEN_STATE_DUMP=dir: the sequence state after the prefill, one file per layer and tensor
                if let Ok(dir) = std::env::var("QWEN_STATE_DUMP") { m.dump_state(&seq, &format!("{dir}/st_{ai}_{pi}")); }
                let mut lg = Vec::new();
                // QWEN_GEN_GRAPH=1 (read per arm): the tail steps as graph replays (graph::StepGraphs)
                let mut sg = (std::env::var("QWEN_GEN_GRAPH").as_deref() == Ok("1")).then(super::graph::StepGraphs::new);
                // QWEN_TAIL_MIXED=1 (read per arm, eager steps): also the head inputs (final HC mix) of the tail rows to
                // <dump>_<arm>_<prompt>.mixed.f32 [n, hidden] (offline output-head studies)
                // (=2: the head inputs only, no logits kept or written: long tails)
                let mixed_on = matches!(std::env::var("QWEN_TAIL_MIXED").as_deref(), Ok("1") | Ok("2"));
                let mixed_only = std::env::var("QWEN_TAIL_MIXED").as_deref() == Ok("2");
                let mut mx = Vec::new();
                for c in ids[ids.len() - tail..].chunks(step.max(1)) {
                    lg.push(match sg.as_mut() { Some(g) => g.run(&m, &mut seq, c, true).copy(), None => {
                        let (l, x) = m.run(&mut seq, c, true, false);
                        if mixed_on { mx.push(m.head_input(&x)); }
                        if mixed_only { Tensor::zeros([0], (Kind::Float, Device::Cuda(0))) } else { l }
                    } });
                }
                drop(sg);
                if mixed_only {
                    let v: Vec<f32> = Vec::try_from(Tensor::cat(&mx, 0).to_device(Device::Cpu).flatten(0, -1)).unwrap();
                    std::fs::write(format!("{}_{}_{}.mixed.f32", d.display(), ai, pi), unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                    eprintln!("[qwen] arm {} prompt {}: head inputs of {} tail rows", ai, pi, tail);
                    continue;
                }
                if !mx.is_empty() {
                    let v: Vec<f32> = Vec::try_from(Tensor::cat(&mx, 0).to_device(Device::Cpu).flatten(0, -1)).unwrap();
                    std::fs::write(format!("{}_{}_{}.mixed.f32", d.display(), ai, pi), unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                }
                let v: Vec<f32> = Vec::try_from(Tensor::cat(&lg, 0).to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1)).unwrap();
                let path = format!("{}_{}_{}.f32", d.display(), ai, pi);
                std::fs::write(&path, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                eprintln!("[qwen] arm {} '{}' prompt {}: {} tail rows -> {}", ai, arm, pi, tail, path);
            }
            for (a, old) in saved { match old { Some(v) => std::env::set_var(&a, v), None => std::env::remove_var(&a) } }
        }
        super::ldump::flush();
        return;
    }
    let ids: Vec<i64> = serde_json::from_reader(std::fs::File::open(ids_path).expect("ids json")).expect("ids");
    let m = Model::load(dir);
    eprintln!("[qwen] load {:.1}s", t0.elapsed().as_secs_f64());
    let cap: i64 = std::env::var("QWEN_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let mut seq = m.new_seq(cap.max(ids.len() as i64 + n_new as i64 + 16));
    let mut logits = Vec::new();
    let chunked = std::env::var("QWEN_PREFILL_STEP").is_ok();
    // QWEN_TAIL=n: prefill all but the last n tokens, then run those n as one chunk with all their logits
    let tail: usize = std::env::var("QWEN_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(ids.len().saturating_sub(1));
    // QWEN_PREFILL_REPS=n: n - 1 timed warm-up prefills first (page cache of the n-gram table, allocator pools)
    // QWEN_PREFILL_AB=VAR: the warm-up reps alternate VAR=1 / unset (same-process A/B of a per-launch switch)
    let ab = std::env::var("QWEN_PREFILL_AB").ok();
    // (VAR may be a comma list: all set to 1 / unset together; VAR=value items are set to value / unset)
    let set_ab = |on: bool| if let Some(v) = &ab {
        for item in v.split(',') {
            let (k, val) = item.split_once('=').unwrap_or((item, "1"));
            if on { std::env::set_var(k, val); } else { std::env::remove_var(k); }
        }
    };
    for i in 1..std::env::var("QWEN_PREFILL_REPS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1) {
        set_ab(i % 2 == 1);
        let mut s = m.new_seq(seq.cap);
        let t = Instant::now();
        let _ = m.prefill(&mut s, &ids);
        crate::rtorch::Cuda::synchronize(0);
        eprintln!("[qwen] warm-up prefill {} {:.2}s{}", i, t.elapsed().as_secs_f64(),
                  ab.as_ref().map_or(String::new(), |v| format!(" ({v}={})", if i % 2 == 1 { "1" } else { "unset" })));
    }
    set_ab(false);
    let t1 = Instant::now();
    if chunked { for chunk in ids.chunks(16) { logits.push(m.step(&mut seq, chunk, true)); } }
    // QWEN_TAIL_PREFILL=1: the whole prompt through the prefill path and its logits of the last QWEN_TAIL rows (0: all rows)
    else if std::env::var("QWEN_TAIL_PREFILL").as_deref() == Ok("1") {
        logits.push(m.prefill_tail(&mut seq, &ids, if tail > 0 { tail } else { ids.len() }));
    }
    else if tail > 0 {
        let _ = m.prefill(&mut seq, &ids[..ids.len() - tail]);
        // QWEN_TAIL_STEP=n: the tail in chains of n rows (the decode / verify kernels, as speculative rounds of n - 1 drafts)
        let step: usize = std::env::var("QWEN_TAIL_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(tail);
        for c in ids[ids.len() - tail..].chunks(step.max(1)) { logits.push(m.run(&mut seq, c, true, false).0); }
    }
    else { logits.push(m.prefill(&mut seq, &ids)); }
    crate::rtorch::Cuda::synchronize(0);
    let pf = t1.elapsed().as_secs_f64();
    eprintln!("[qwen] prefill {} tokens {:.2}s ({:.0} tok/s)", ids.len(), pf, ids.len() as f64 / pf);
    if let Some([h, c, t, ns]) = m.ngram_stats() {
        let n = (h + c + t).max(1) as f64;
        eprintln!("[qwen] n-gram rows (all prefills): hot {:.1}%  cache {:.1}%  table {:.1}%  pack {:.0} ms total",
                  100.0 * h as f64 / n, 100.0 * c as f64 / n, 100.0 * t as f64 / n, ns as f64 / 1e6);
    }
    let all = Tensor::cat(&logits, 0);
    if let Some(p) = dump {
        let keep: i64 = std::env::var("QWEN_DUMP_LAST").ok().and_then(|v| v.parse().ok()).unwrap_or(all.size()[0]);
        let rows = all.size()[0];
        let sel = all.narrow(0, rows - keep.min(rows), keep.min(rows));
        let v: Vec<f32> = Vec::try_from(sel.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1)).unwrap();
        let mut f = std::fs::File::create(p).unwrap();
        f.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
    }
    let mut next = all.get(all.size()[0] - 1).argmax(0, false).int64_value(&[]);
    let mut out = vec![next];
    // QWEN_GEN_GRAPH=1: the decode steps as graph replays (graph::StepGraphs, one 1-row graph)
    let graphs = std::env::var("QWEN_GEN_GRAPH").as_deref() == Ok("1");
    let mut sg = super::graph::StepGraphs::new();
    let t2 = Instant::now();
    for _ in 1..n_new {
        if next == 248046 || next == 248044 { break; }
        // QWEN_GEN_TOPK (default 1: greedy reads the argmax only; 0: full logits): the logits consumer declared to the head
        let tk: usize = std::env::var("QWEN_GEN_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let lg = super::model::with_head_topk(tk, || if graphs { sg.run(&m, &mut seq, &[next], true) } else { m.step(&mut seq, &[next], true) });
        next = lg.get(0).argmax(0, false).int64_value(&[]);
        out.push(next);
    }
    let dt = t2.elapsed().as_secs_f64();
    eprintln!("[qwen] decode {} tokens {:.2}s ({:.1} tok/s, {}, no spec)", out.len() - 1, dt, (out.len() - 1) as f64 / dt,
              if graphs { "1-row graph" } else { "eager" });
    println!("OUT_IDS {}", serde_json::to_string(&out).unwrap());
    super::ldump::flush();
}

/// `qwen-spec <model_dir> <ids.json> <n_new> <k>`: plain greedy vs MTP speculative greedy on the same prompt;
/// prints both outputs' agreement, acceptance and decode speed.
pub fn spec(dir: &Path, ids_path: &Path, n_new: usize, k: usize) {
    use super::spec::{generate, generate_graph, generate_plain, Stats};
    let _guard = crate::rtorch::no_grad_guard();
    let ids: Vec<i64> = serde_json::from_reader(std::fs::File::open(ids_path).expect("ids json")).expect("ids");
    let m = Model::load(dir);
    let cap = ids.len() as i64 + n_new as i64 + 64;
    let t = Instant::now();
    let plain = if std::env::var("QWEN_SKIP_PLAIN").is_ok() { vec![] } else { let mut s = m.new_seq(cap); generate_plain(&m, &mut s, &ids, n_new) };
    crate::rtorch::Cuda::synchronize(0);
    let tp = t.elapsed().as_secs_f64();
    let mut st = Stats::default();
    let t = Instant::now();
    let graphs = std::env::var("QWEN_GRAPH").map_or(true, |v| v != "0");
    let fast = { let mut s = m.new_seq(cap); if graphs { generate_graph(&m, &mut s, &ids, n_new, k, &mut st) } else { generate(&m, &mut s, &ids, n_new, k, &mut st) } };
    crate::rtorch::Cuda::synchronize(0);
    let ts = t.elapsed().as_secs_f64();
    let same = plain.iter().zip(fast.iter()).take_while(|(a, b)| a == b).count();
    eprintln!("[qwen-spec] plain {} tok {:.2}s | spec {} tok {:.2}s | identical prefix {}/{} | rounds {} accepted {}/{} ({:.2} tok/round)",
              plain.len(), tp, fast.len(), ts, same, plain.len().min(fast.len()), st.rounds, st.accepted, st.drafted,
              fast.len() as f64 / st.rounds.max(1) as f64);
    if st.ms[1] > 0.0 {
        let r = st.rounds.max(1) as f64;
        eprintln!("[qwen-spec] per round ms: draft {:.2} verify {:.2} commit {:.2} catch-up {:.2}", st.ms[0] / r, st.ms[1] / r, st.ms[2] / r, st.ms[3] / r);
    }
    println!("PLAIN {}", serde_json::to_string(&plain).unwrap());
    println!("SPEC {}", serde_json::to_string(&fast).unwrap());
}

/// `qwen-batch <model_dir> <ids.json,ids.json,..> <rounds> <k>`: one sequence per prompt (1..4), decoded together
/// with the serving round (graph::BatchG: batched verify, commit, MTP draft chain; greedy); synchronized phase times.
/// The draft policy comes from QWEN_SPEC_* (k from the argument unless QWEN_SPEC_K is set).
/// QWEN_BATCH_ARMS="A;B;.." (each a comma list of VAR=value): one run per arm in the same process (fresh sequences).
/// QWEN_BATCH_LOG=file: one JSON line per sequence and round {"conf":[..],"acc":a,"w":verified drafts}.
pub fn batch(dir: &Path, files: &str, rounds: usize, k: usize) {
    let _guard = crate::rtorch::no_grad_guard();
    // prompt groups separated by '|' run one after the other (each group is one batch)
    let groups: Vec<Vec<Vec<i64>>> = files.split('|').map(|grp| grp.split(',')
        .map(|f| serde_json::from_reader(std::fs::File::open(f).expect("ids json")).expect("ids")).collect()).collect();
    let m = Model::load(dir);
    if std::env::var("QWEN_SPEC_K").is_err() { std::env::set_var("QWEN_SPEC_K", k.to_string()); }
    let arms = std::env::var("QWEN_BATCH_ARMS").unwrap_or_default();
    let arms: Vec<&str> = if arms.is_empty() { vec![""] } else { arms.split(';').collect() };
    let mut log = std::env::var("QWEN_BATCH_LOG").ok().map(|p| std::fs::File::create(p).unwrap());
    for arm in arms {
        let saved: Vec<(String, Option<String>)> = arm.split(',').filter(|kv| kv.contains('=')).map(|kv| {
            let (a, b) = kv.split_once('=').unwrap();
            let old = std::env::var(a).ok();
            std::env::set_var(a, b);
            (a.to_string(), old)
        }).collect();
        for prompts in &groups { batch_arm(&m, prompts, rounds, arm, log.as_mut()); }
        for (a, old) in saved { match old { Some(v) => std::env::set_var(&a, v), None => std::env::remove_var(&a) } }
    }
}

fn batch_arm(m: &Model, prompts: &[Vec<i64>], rounds: usize, arm: &str, mut log: Option<&mut std::fs::File>) {
    use super::graph::{BatchG, Policy};
    use super::model::Seq;
    let mut pol = Policy::from_env().for_batch(prompts.len());
    // greedy rounds (QWEN_BATCH_COST=sampled: the sampled-round costs)
    if std::env::var("QWEN_BATCH_COST").as_deref() != Ok("sampled") { pol.greedy_cost(prompts.len()); }
    let cap = prompts.iter().map(|p| p.len()).max().unwrap() as i64 + (rounds as i64 + 2) * (pol.cap() as i64 + 1) + 64;
    let mut seqs: Vec<Seq> = prompts.iter().map(|_| m.new_seq(cap)).collect();
    let mut state = Vec::new();   // (next, drafts, confs)
    // the rate rule's acceptance calibrations (greedy rounds)
    let cal0 = super::graph::Cal::new(false);
    let mut cals = vec![cal0; prompts.len()];
    for (s, p) in seqs.iter_mut().zip(prompts) {
        let t_pf = Instant::now();
        let (next, h) = super::spec::prefill(m, s, p);
        crate::rtorch::Cuda::synchronize(0);
        eprintln!("[qwen-batch] prefill {} tokens (+ MTP catch-up) {:.2}s", p.len(), t_pf.elapsed().as_secs_f64());
        let (lg, mut multi) = m.mtp_run(s, &h, &[next], s.pos - 1, true);
        let pick = |lg: &Tensor| { let (t, c) = m.draft_pick(lg); (t.int64_value(&[0]), super::graph::Policy::cal(c.double_value(&[0]))) };
        let (t, c) = pick(&lg);
        let (mut d, mut cf) = (vec![t], vec![c]);
        while pol.first().more(&[if pol.rate.is_some() { cal0.ests(&cf) } else { cf.clone() }]) {
            let j = d.len();
            let (l2, x2) = m.mtp_run(s, &multi, &[d[j - 1]], s.pos + j as i64 - 1, true);
            let (t, c) = pick(&l2);
            d.push(t); cf.push(c);
            multi = x2;
        }
        state.push((next, d, cf));
    }
    let t_cap = Instant::now();
    let mut bg = BatchG::capture(m, &seqs.iter().collect::<Vec<_>>(), pol.cap());
    // every verify width the policy can pick, captured before the timed rounds (the rate rule uses up to eight)
    for w in 1..=pol.cap() { if pol.rate.is_none() && !pol.ragged && w != pol.k.min(pol.cap()) && w != pol.cap() { continue; } bg.prepare(m, &seqs.iter().collect::<Vec<_>>(), w + 1); }
    let mut ms = [0.0f64; 3];
    let mut toks = 0usize;
    let mut rows_v = 0usize;
    let mut hist = vec![0usize; pol.cap() + 2];
    let mut ended = vec![false; prompts.len()];
    let mut looks: Vec<super::lookup::Lookup> = prompts.iter().map(|_| Default::default()).collect();
    let mut look_used = vec![false; prompts.len()];
    let mut look_rounds = 0usize;
    let mut props: Vec<Option<(Vec<i64>, f64)>> = vec![None; prompts.len()];
    let sync = || crate::rtorch::Cuda::synchronize(0);
    sync();
    eprintln!("[qwen-batch] arm '{}' {:?}: capture {:.0} ms", arm, pol, t_cap.elapsed().as_secs_f64() * 1e3);
    let t_all = Instant::now();
    let ng0 = m.ngram_stats().unwrap_or_default();
    // second-best draft tokens of the chain being verified (QWEN_DRAFT_TOP2), logged with the round
    let mut round_alts: Option<Vec<Vec<i64>>> = None;
    let mut done_rounds = 0;
    let lapping = std::env::var("QWEN_BATCH_NOLAP").is_err();   // QWEN_BATCH_NOLAP=1: no phase syncs (nsys)
    for _ in 0..rounds {
        if ended.iter().all(|&e| e) { break; }   // every sequence reached EOS
        done_rounds += 1;
        let mut t = Instant::now();
        let mut lap = |i: usize, t: &mut Instant| { if lapping { sync(); ms[i] += t.elapsed().as_secs_f64() * 1e3; *t = Instant::now(); } };
        let ests: Vec<Vec<f64>> = state.iter().zip(&cals).map(|((_, _, c), k)| k.ests(c)).collect();
        let kv = if pol.rate.is_some() { pol.rate_width(&ests.iter().map(|e| e.as_slice()).collect::<Vec<_>>()) }
                 else { pol.width(&state.iter().map(|(_, _, c)| pol.verify_len(c)).collect::<Vec<_>>()) }.min(state.iter().map(|s| s.1.len()).min().unwrap());
        let chain = state.iter().map(|s| s.1.len()).min().unwrap();
        // per-sequence widths (QWEN_SPEC_RAGGED): verify the widest, the others' extra rows are padding
        let ws: Vec<usize> = if pol.ragged {
            let accs: Vec<Vec<f64>> = state.iter().zip(&ests).map(|((_, _, c), e)| if pol.rate.is_some() { e.clone() } else { c.clone() }).collect();
            pol.ragged_widths(&accs.iter().map(|e| e.as_slice()).collect::<Vec<_>>()).into_iter().map(|w| w.min(chain).max(1)).collect()
        } else { vec![kv; state.len()] };
        let kv = *ws.iter().max().unwrap();
        let r1 = kv + 1;
        hist[kv] += 1;
        let rows: Vec<Vec<i64>> = state.iter().map(|(n, d, _)| { let mut r = vec![*n]; r.extend_from_slice(&d[..kv]); r }).collect();
        // QWEN_HOST_ACCEPT=1 (A/B): the host-path accept (verify, argmax copy, host-written commit / catch-up inputs)
        let host_acc = std::env::var("QWEN_HOST_ACCEPT").is_ok();
        let gt: Vec<Vec<i64>> = if host_acc {
            let (lg, _) = bg.verify(m, &seqs.iter().collect::<Vec<_>>(), &rows, &ws);
            Vec::<i64>::try_from(lg.argmax(-1, false).to_device(Device::Cpu)).unwrap().chunks(r1).map(|c| c.to_vec()).collect()
        } else { bg.round_greedy(m, &seqs.iter().collect::<Vec<_>>(), &rows, &ws).0 };
        lap(0, &mut t);
        let mut ns = Vec::new();
        let mut cids = Vec::new();
        for g in 0..seqs.len() {
            let mut a = 0;
            while a < ws[g] && gt[g][a] == rows[g][a + 1] { a += 1; }
            if look_used[g] { look_rounds += 1; } else { cals[g].observe(&state[g].2, ws[g], a); }
            looks[g].record(look_used[g], a + 1);
            if let Some((p, _)) = &props[g] {
                let truth: Vec<i64> = rows[g][1..=a].iter().copied().chain([gt[g][a]]).collect();
                looks[g].observe_shadow(p, &truth);
            }
            ns.push(a + 1);
            rows_v += r1;
            if let (Some(f), false) = (log.as_mut(), ended[g]) {
                let _ = writeln!(f, "{}", serde_json::json!({"conf": state[g].2, "acc": a, "w": kv, "y": gt[g][a],
                                                             "alt": round_alts.as_ref().map(|v| v[g].clone())}));
            }
            ended[g] |= rows[g][1..=a].iter().chain([&gt[g][a]]).any(|t| super::spec::EOS.contains(t));
            cids.push((0..r1).map(|i| if i < a { rows[g][i + 1] } else if i == a { gt[g][a] } else { rows[g][(i + 1).min(kv)] }).collect::<Vec<_>>());
        }
        if host_acc { bg.commit_host(r1, &cids, &seqs.iter().map(|s| s.pos).collect::<Vec<_>>(), &ns); }
        lap(1, &mut t);
        for (g, s) in seqs.iter_mut().enumerate() {
            s.ids.extend_from_slice(&rows[g][..ns[g]]);
            s.pos += ns[g] as i64;
            toks += ns[g];
        }
        props = (0..seqs.len()).map(|g| {
            if !super::lookup::enabled() { return None; }
            looks[g].propose(&seqs[g].ids, cids[g][ns[g] - 1], pol.cap())
        }).collect();
        let usable: Vec<Option<(Vec<i64>, f64)>> = (0..seqs.len()).map(|g| props[g].clone().filter(|_| looks[g].usable())).collect();
        let (next, used) = bg.drafts(&pol, &usable, &cals);
        round_alts = bg.alts(next.iter().map(|d| d.0.len()).max().unwrap_or(0));
        look_used = used;
        for g in 0..seqs.len() { state[g] = (cids[g][ns[g] - 1], next[g].0.clone(), next[g].1.clone()); }
        lap(2, &mut t);
    }
    let dt = t_all.elapsed().as_secs_f64();
    let r = done_rounds as f64;
    eprintln!("[qwen-batch] arm '{}': {} seqs, {} rounds: {:.2} tok/round, {:.1} tok/s aggregate, {:.2} verify rows/seq/round, widths {:?}",
              arm, seqs.len(), done_rounds, toks as f64 / r, toks as f64 / dt, rows_v as f64 / r / seqs.len() as f64, &hist[1..]);
    if let Some(ng) = m.ngram_stats() {
        let rows = (ng[0] + ng[1] + ng[2]) - (ng0[0] + ng0[1] + ng0[2]);
        eprintln!("[qwen-batch] arm '{}' n-gram pack: {:.3} ms per round, {:.0} rows per round ({:.0}% from the table)", arm,
                  (ng[3] - ng0[3]) as f64 / 1e6 / r, rows as f64 / r, 100.0 * (ng[2] - ng0[2]) as f64 / rows.max(1) as f64);
    }
    eprintln!("[qwen-batch] arm '{}' per round ms: verify + accept + commit + catch-up {:.2} host {:.2} draft steps {:.2}; lookup drafts in {} sequence-rounds",
              arm, ms[0] / r, ms[1] / r, ms[2] / r, look_rounds);
    let outs: Vec<&[i64]> = seqs.iter().zip(prompts).map(|(s, p)| &s.ids[p.len()..]).collect();
    println!("BATCH_OUT {} {}", arm, serde_json::to_string(&outs).unwrap());
}


/// `qwen-refusal-dir <model_dir> <harmful.json> <harmless.json> <out.safetensors>`: refusal directions for SPARK_ABLATE
/// (docs/abliteration.md). Each JSON file is a list of prompts as token ids (chat template applied, generation prompt
/// included; scripts/refusal_prompts.py). Every prompt is prefilled alone; each layer's mixed block input at the last
/// row is recorded. Per layer: d = mean(harmful) - mean(harmless), normalized. Writes `directions` [layers, hidden],
/// `scores` [layers] (|mean difference| / mean activation norm) and `direction` (the best-scoring layer in the middle
/// half of the stack, or SPARK_ABLATE_FROM_LAYER).
pub fn refusal_dir(dir: &Path, harmful: &Path, harmless: &Path, out: &Path) {
    let _guard = crate::rtorch::no_grad_guard();
    let m = Model::load(dir);
    let load = |p: &Path| -> Vec<Vec<i64>> { serde_json::from_reader(std::fs::File::open(p).expect("prompt ids json")).expect("prompt ids") };
    let run = |set: Vec<Vec<i64>>, name: &str| -> Vec<Vec<Tensor>> {
        let t0 = Instant::now();
        let n = set.len();
        let r = set.iter().map(|ids| {
            let mut seq = m.new_seq(ids.len() as i64 + 64);
            crate::ablate::capture_start();
            let _ = m.prefill(&mut seq, ids);
            crate::rtorch::Cuda::synchronize(0);
            crate::ablate::capture_take()
        }).collect();
        eprintln!("[refusal-dir] {name}: {n} prompts in {:.1}s", t0.elapsed().as_secs_f64());
        r
    };
    let (h, n) = (run(load(harmful), "harmful"), run(load(harmless), "harmless"));
    crate::ablate::save_directions(&h, &n, out);
}

/// `qwen-feed <model_dir> <ids.json>`: teacher-forced prefill of every prompt, no generation -- the calibration feed
/// for SPARK_ABLATE_CLAMP_STATS (docs/abliteration.md §3). Run with a +-inf threshold skeleton so nothing is edited while
/// recording, preserving prompt order in the recorded projection files.
pub fn feed(dir: &Path, ids_json: &Path) {
    let _guard = crate::rtorch::no_grad_guard();
    let m = Model::load(dir);
    let set: Vec<Vec<i64>> = serde_json::from_reader(std::fs::File::open(ids_json).unwrap_or_else(|e| panic!("{ids_json:?}: {e}"))).unwrap();
    let t0 = Instant::now();
    for (i, ids) in set.iter().enumerate() {
        let cap = ((ids.len() as i64 + 255) / 256) * 256;
        let mut seq = m.new_seq(cap.max(256));
        let _ = m.prefill(&mut seq, ids);
        crate::rtorch::Cuda::synchronize(0);
        if i % 32 == 0 || i + 1 == set.len() {
            eprintln!("[qwen-feed] {}/{} ({:.1}s)", i + 1, set.len(), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("[qwen-feed] {} prompts, {} tokens, in {:.1}s", set.len(), set.iter().map(|v| v.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
}

/// `qwen-clamp-test` (single GPU, SPARK_ABLATE_CLAMP=<file> [SPARK_ABLATE_CLAMP_MIN=m]): verify the row-kernel clamp
/// (including count gate, layer-0 site-0 reset, and `set_row_base` prefill sub-chunking) against the ATen reference.
pub fn clamp_test() {
    let _g = crate::rtorch::no_grad_guard();
    let c = crate::ablate::clamp().expect("SPARK_ABLATE_CLAMP");
    let dev = Device::Cuda(0);
    crate::rtorch::manual_seed(42);
    let (rows, dim) = (512i64, c.dirs().size()[1]);
    let w: Vec<Tensor> = (0..4).map(|_| Tensor::randn([dim], (Kind::Float, dev))).collect();
    c.register(&w[0], 0, 0); c.register(&w[1], 0, 1);
    c.register(&w[2], 1, 0); c.register(&w[3], 1, 1);
    let x0 = Tensor::randn([rows, dim], (Kind::Float, dev)) * 2.0;
    let z_full = x0.copy();
    let z_sub = x0.copy();
    let mut z_ref = x0.copy();
    let mut count = vec![0i32; rows as usize];
    let mut worst = 0f64;
    let rel = |a: &Tensor, b: &Tensor| (a - b).abs().max().double_value(&[]) / b.abs().max().double_value(&[]).max(1e-30);
    let sites = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)];
    for (idx, &(l, s)) in sites.iter().enumerate() {
        c.apply_input(&w[idx], &z_full);
        let (tau, lo, tg) = c.site_thresholds(l, s);
        let cc = z_ref.matmul(&c.dirs().tr());
        let trig = cc.gt_tensor(&tau).logical_or(&cc.lt_tensor(&lo));
        let e = match &tg {
            Some(t) => (&cc - t) * trig.to_kind(Kind::Float),
            None => (&cc - &tau).relu() - (&lo - &cc).relu(),
        };
        let trig_n: Vec<i64> = Vec::try_from(trig.to_kind(Kind::Int64).sum_dim_intlist([1].as_slice(), false, Kind::Int64).to_device(Device::Cpu).reshape([-1])).unwrap();
        let mut ev = Vec::with_capacity(rows as usize);
        for r in 0..rows as usize {
            let t = (trig_n[r] > 0) as i32;
            let nnow = (if (l, s) == (0, 0) { 0 } else { count[r] }) + t;
            count[r] = nnow;
            ev.push(if nnow >= c.min_m() { e.narrow(0, r as i64, 1) } else { Tensor::zeros([1, cc.size()[1]], (Kind::Float, dev)) });
        }
        z_ref = &z_ref - &Tensor::cat(&ev, 0).matmul(c.dirs());
        let d1 = rel(&z_full, &z_ref);
        eprintln!("[qwen-clamp-test] L{l}-s{s}: full-vs-ref {d1:.2e} (min {}, k {})", c.min_m(), c.dirs().size()[0]);
        worst = worst.max(d1);
    }
    if let Some(gc) = c.gate_counts() {
        let got: Vec<i32> = Vec::try_from(gc.narrow(0, 0, rows).to_device(Device::Cpu)).unwrap();
        assert_eq!(got, count, "qwen-clamp-test: full device gate counts != reference");
    }
    let sub = 128i64;
    for (idx, _) in sites.iter().enumerate() {
        for a in (0..rows).step_by(sub as usize) {
            let n = sub.min(rows - a);
            crate::ablate::set_row_base(a);
            c.apply_input(&w[idx], &z_sub.narrow(0, a, n));
            crate::ablate::set_row_base(0);
        }
    }
    let d2 = rel(&z_sub, &z_full);
    eprintln!("[qwen-clamp-test] subchunk-vs-full {d2:.2e}");
    worst = worst.max(d2);
    if let Some(gc) = c.gate_counts() {
        let got: Vec<i32> = Vec::try_from(gc.narrow(0, 0, rows).to_device(Device::Cpu)).unwrap();
        assert_eq!(got, count, "qwen-clamp-test: subchunk device gate counts != reference");
    }
    assert!(worst < 1e-5, "qwen-clamp-test: worst rel diff {worst:.2e} >= 1e-5");
    eprintln!("[qwen-clamp-test] PASS (worst rel diff {worst:.2e})");
}


/// `qwen-pcache-selftest <model_dir>`: prove the SSD prefix cache round-trips a checkpoint losslessly, with no network.
/// Prefill a prefix, take an in-memory checkpoint, write it to disk, read it back, and compare the token ids and every
/// state tensor (including the pending hidden row, which ckpt_save stores) bit for bit. Identical tensors mean the disk
/// checkpoint restores to exactly the in-memory one, so decoding from either is identical by construction. Uses a
/// private QWEN_PCACHE_DIR, so it never touches a serving cache.
pub fn pcache_selftest(dir: &Path) {
    use super::model::Ckpt;
    let _guard = crate::rtorch::no_grad_guard();
    std::env::set_var("QWEN_PCACHE", "1");
    let tmp = std::env::var("QWEN_PCACHE_SELFTEST_DIR").unwrap_or_else(|_| format!("/tmp/qpc-selftest-{}", std::process::id()));
    std::env::set_var("QWEN_PCACHE_DIR", &tmp);
    std::env::set_var("QWEN_PCACHE_MIN", "16");
    let m = Model::load(dir);
    super::pcache::init(dir);
    let prefix: Vec<i64> = (0..2048i64).map(|i| (i.wrapping_mul(2654435761) & 0x7fff) % 150000 + 10).collect();
    let n = prefix.len() as i64;
    let mut seq = m.new_seq(n + 64);
    let (_lg, x) = m.prefill_lm(&mut seq, &prefix);
    let pend = x.narrow(0, n - 1, 1).contiguous();
    let mut slot: Option<Ckpt> = None;
    m.ckpt_save(&seq, &pend, &mut slot);
    let c_mem = slot.unwrap();
    let qsa_mem = m.pcache_qsa_slices(&seq, n);
    let yarn = Model::yarn_mode(&seq);
    super::pcache::save(&c_mem.ids, c_mem.tensors(), &qsa_mem, yarn, 0);
    super::pcache::fence(0);
    let (idx, len) = super::pcache::lookup(&prefix, 0, 16, yarn, true).expect("selftest: entry not found on disk");
    assert_eq!(len, prefix.len(), "selftest: cached length");
    let (ids, t, qsa) = super::pcache::restore(idx, &prefix, Device::Cuda(0)).expect("selftest: restore failed");
    assert_eq!(ids, c_mem.ids, "selftest: ids differ");
    let mem = c_mem.tensors();
    assert_eq!(mem.len(), t.len(), "selftest: tensor count {} vs {}", mem.len(), t.len());
    assert_eq!(qsa_mem.len(), qsa.len(), "selftest: QSA KV tensor count {} vs {}", qsa_mem.len(), qsa.len());
    let mut bad = 0;
    for (i, (a, b)) in mem.iter().chain(&qsa_mem).zip(t.iter().chain(&qsa)).enumerate() {
        assert_eq!(a.size(), b.size(), "selftest: tensor {i} shape {:?} vs {:?}", a.size(), b.size());
        if !a.equal(b) { bad += 1;
            let d = (a.to_kind(crate::rtorch::Kind::Float) - b.to_kind(crate::rtorch::Kind::Float)).abs().max().double_value(&[]);
            eprintln!("[selftest] tensor {i} {:?} DIFFERS (max abs {d})", a.size()); }
    }
    assert_eq!(bad, 0, "selftest: {bad} of {} state tensors differ", mem.len() + qsa_mem.len());
    let _ = std::fs::remove_dir_all(&tmp);
    println!("PCACHE-SELFTEST OK: {} tokens, ids + {} ckpt + {} QSA KV tensors bitwise identical disk<->memory", prefix.len(), mem.len(), qsa_mem.len());
}

/// `qwen-step <model_dir> <ids.json> <tail> <rows,rows,..>` (M5a): decode-step cost and bitwise probe. Per row count R and per
/// arm (QWEN_STEP_ARMS="A;B;.." each a comma list of VAR=value, set while that arm captures and runs; default one arm ""): a fresh
/// sequence prefilled with all but the last `tail` tokens, then the tail teacher-forced in steps of R rows (committed: the
/// decode / verify-commit shape), each step a device-fed replay of the arm's R-row graph (graph::StepGraphs; QWEN_STEP_EAGER=1
/// in an arm: `run_dev` eagerly), its inputs precomputed on the device (no host synchronization inside the timed loop). The
/// arms advance through the same tokens interleaved in blocks of QWEN_STEP_BLOCK steps (default 8) in A B B A order; block 0
/// (graph captures, first touches) is not timed. Prints per arm the mean ms per step over the timed blocks and the block
/// spread; QWEN_STEP_DUMP=prefix: every arm's logits of all steps to <prefix>_<R>_<arm>.f32 and the count of bitwise
/// mismatching logits against arm 0.
pub fn step_bench(dir: &Path, ids_path: &Path, tail: usize, rows: &str) {
    use super::graph::StepGraphs;
    let _guard = crate::rtorch::no_grad_guard();
    let ids: Vec<i64> = serde_json::from_reader(std::fs::File::open(ids_path).expect("ids json")).expect("ids");
    assert!(tail < ids.len());
    let m = Model::load(dir);
    let arms_s = std::env::var("QWEN_STEP_ARMS").unwrap_or_default();
    let arms: Vec<Vec<(String, String)>> = arms_s.split(';').map(|a| a.split(',').filter(|kv| kv.contains('='))
        .map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.to_string(), v.to_string()) }).collect()).collect();
    let set = |a: &[(String, String)]| -> Vec<(String, Option<String>)> {
        a.iter().map(|(k, v)| { let old = std::env::var(k).ok(); std::env::set_var(k, v); (k.clone(), old) }).collect()
    };
    let restore = |s: Vec<(String, Option<String>)>| for (k, o) in s { match o { Some(v) => std::env::set_var(&k, v), None => std::env::remove_var(&k) } };
    let block: usize = std::env::var("QWEN_STEP_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let dump = std::env::var("QWEN_STEP_DUMP").ok();
    let p = ids.len() - tail;
    let dev = Device::Cuda(0);
    for r in rows.split(',').map(|v| v.parse::<usize>().expect("rows")) {
        let steps = tail / r;
        let n = steps * r;
        let mut seqs: Vec<_> = arms.iter().map(|a| {
            let s0 = set(a);
            let mut s = m.new_seq(ids.len() as i64 + 64);
            let _ = m.prefill(&mut s, &ids[..p]);
            restore(s0);
            s
        }).collect();
        let tok = &ids[p..p + n];
        let idt = Tensor::from_slice(&tok.iter().map(|&t| super::vision::vocab_id(t)).collect::<Vec<_>>()).to_device(dev);
        let packed = m.ple_pack(&seqs[0], tok).map(|h| Tensor::from_slice(&h).to_device(dev));
        let rb = m.ple_row_bytes().unwrap_or(0);
        let pos_all = Tensor::arange_start_step(p as i64, (p + n) as i64, r as i64, (Kind::Int, dev));
        let mut sgs: Vec<StepGraphs> = arms.iter().map(|_| StepGraphs::new()).collect();
        let lgs: Vec<Option<Tensor>> = arms.iter().map(|_| dump.as_ref().map(|_| Tensor::zeros([n as i64, m.vocab], (Kind::Float, dev)))).collect();
        let mut ms: Vec<Vec<f64>> = vec![vec![]; arms.len()];
        // rows certified by the coarse output head (QWEN_STEP_TOPK > 0)
        let mut certs: Vec<Tensor> = arms.iter().map(|_| Tensor::zeros([1], (Kind::Int64, dev))).collect();
        let nb = steps.div_ceil(block);
        crate::rtorch::Cuda::synchronize(0);
        for b in 0..nb {
            let order: Vec<usize> = if b % 2 == 0 { (0..arms.len()).collect() } else { (0..arms.len()).rev().collect() };
            for a in order {
                let s0 = set(&arms[a]);
                let eager = std::env::var("QWEN_STEP_EAGER").as_deref() == Ok("1");
                // QWEN_STEP_TOPK (default 0: full logits): the logits consumer's top-k declared to the output head
                let tk: usize = std::env::var("QWEN_STEP_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let t = Instant::now();
                let (i0, i1) = (b * block, ((b + 1) * block).min(steps));
                for i in i0..i1 {
                    let (o, ri) = ((i * r) as i64, r as i64);
                    let idr = idt.narrow(0, o, ri);
                    let pk = packed.as_ref().map(|pk| pk.narrow(0, o * rb, ri * rb));
                    let pos = pos_all.narrow(0, i as i64, 1);
                    let seq = &mut seqs[a];
                    let lg = super::model::with_head_topk(tk, || if eager { m.run_dev(seq, &idr, &pos, pk.as_ref(), ri, true, false).0 }
                             else { sgs[a].replay_dev(&m, seq, &idr, Some(&pos), pk.as_ref(), true).logits.shallow_clone() });
                    m.advance(seq, &tok[i * r..(i + 1) * r], true);
                    if let Some(buf) = &lgs[a] { buf.narrow(0, o, ri).shallow_clone().copy_(&lg); }
                    if let (true, Some(c)) = (tk > 0 && std::env::var("QWEN4_HEAD").as_deref().unwrap_or("coarse") == "coarse", m.head_cert()) {
                        let _ = certs[a].g_add_(&c.narrow(0, 0, ri).sum(Kind::Int64));
                    }
                }
                crate::rtorch::Cuda::synchronize(0);
                if b > 0 { ms[a].push(t.elapsed().as_secs_f64() * 1e3 / (i1 - i0) as f64); }
                restore(s0);
            }
        }
        for (a, v) in ms.iter().enumerate() {
            let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let (lo, hi) = v.iter().fold((f64::MAX, 0f64), |(l, h), &x| (l.min(x), h.max(x)));
            eprintln!("[qwen-step] R={r} arm {a} '{}': {:.3} ms/step ({:.2} tok/s per row-step), blocks {} min {:.3} max {:.3}; coarse-head certified rows {}/{n}",
                      arms_s.split(';').nth(a).unwrap_or(""), mean, r as f64 * 1e3 / mean, v.len(), lo, hi, certs[a].int64_value(&[0]));
        }
        if let Some(pre) = &dump {
            let l0 = lgs[0].as_ref().unwrap();
            for (a, l) in lgs.iter().enumerate() {
                let l = l.as_ref().unwrap();
                let bad = l.ne_tensor(l0).sum(Kind::Int64).int64_value(&[]);
                let (t0, t1) = (l0.topk(20, 1, true, true), l.topk(20, 1, true, true));
                let bad20 = t0.0.ne_tensor(&t1.0).sum(Kind::Int64).int64_value(&[]) + t0.1.ne_tensor(&t1.1).sum(Kind::Int64).int64_value(&[]);
                eprintln!("[qwen-step] R={r} arm {a}: top-20 ids / values mismatches vs arm 0: {bad20}");
                let v: Vec<f32> = Vec::try_from(l.to_device(Device::Cpu).flatten(0, -1)).unwrap();
                let path = format!("{pre}_{r}_{a}.f32");
                std::fs::write(&path, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
                eprintln!("[qwen-step] R={r} arm {a}: logits [{n}, {}] -> {path}; bitwise mismatches vs arm 0: {bad}", m.vocab);
            }
        }
        drop(sgs);
    }
}

/// `qwen-step-batch <model_dir> <ids.json,ids.json,..> <tail> <rows,rows,..>` (M5a): `qwen-step` for several sequences decoded together
/// (one per prompt: the multi-sequence verify / decode shape), R rows of each per step, one graph per arm (`run_batch_dev` captured
/// into the shared pool), inputs fed on the device. QWEN_STEP_ARMS / QWEN_STEP_BLOCK / QWEN_STEP_TOPK as in qwen-step.
pub fn step_batch(dir: &Path, files: &str, tail: usize, rows: &str) {
    let _guard = crate::rtorch::no_grad_guard();
    let prompts: Vec<Vec<i64>> = files.split(',').map(|f| serde_json::from_reader(std::fs::File::open(f).expect("ids json")).expect("ids")).collect();
    assert!(prompts.iter().all(|p| p.len() > tail));
    let m = Model::load(dir);
    let arms_s = std::env::var("QWEN_STEP_ARMS").unwrap_or_default();
    let arms: Vec<Vec<(String, String)>> = arms_s.split(';').map(|a| a.split(',').filter(|kv| kv.contains('='))
        .map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.to_string(), v.to_string()) }).collect()).collect();
    let set = |a: &[(String, String)]| -> Vec<(String, Option<String>)> {
        a.iter().map(|(k, v)| { let old = std::env::var(k).ok(); std::env::set_var(k, v); (k.clone(), old) }).collect()
    };
    let restore = |s: Vec<(String, Option<String>)>| for (k, o) in s { match o { Some(v) => std::env::set_var(&k, v), None => std::env::remove_var(&k) } };
    let block: usize = std::env::var("QWEN_STEP_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let dev = Device::Cuda(0);
    let ns = prompts.len() as i64;
    let rb = m.ple_row_bytes().unwrap_or(0);
    for r in rows.split(',').map(|v| v.parse::<usize>().expect("rows")) {
        let steps = tail / r;
        let n = steps * r;
        let ri = r as i64;
        struct Arm { seqs: Vec<super::model::Seq>, g: Option<(crate::tp::graph::Owned, Tensor, Tensor, Option<Tensor>)> }
        let mut st: Vec<Arm> = arms.iter().map(|a| {
            let s0 = set(a);
            let seqs = prompts.iter().map(|p| { let mut s = m.new_seq(p.len() as i64 + 64); let _ = m.prefill(&mut s, &p[..p.len() - tail]); s }).collect();
            restore(s0);
            Arm { seqs, g: None }
        }).collect();
        let toks: Vec<&[i64]> = prompts.iter().map(|p| &p[p.len() - tail..p.len() - tail + n]).collect();
        // per step: ids [S * r], positions [S], packed [S * r * rb]
        let ids_all: Vec<Tensor> = (0..steps).map(|i| Tensor::from_slice(&toks.iter().flat_map(|t| t[i * r..(i + 1) * r].iter().map(|&x| super::vision::vocab_id(x))).collect::<Vec<_>>()).to_device(dev)).collect();
        let pos_all: Vec<Tensor> = (0..steps).map(|i| Tensor::from_slice(&prompts.iter().map(|p| (p.len() - tail + i * r) as i32).collect::<Vec<_>>()).to_device(dev)).collect();
        let pk_seq: Vec<Option<Tensor>> = st[0].seqs.iter().zip(&toks).map(|(s, t)| m.ple_pack(s, t).map(|h| Tensor::from_slice(&h).to_device(dev))).collect();
        let pk_all: Vec<Option<Tensor>> = (0..steps).map(|i| {
            if pk_seq[0].is_none() { return None; }
            Some(Tensor::cat(&pk_seq.iter().map(|p| p.as_ref().unwrap().narrow(0, (i * r) as i64 * rb, ri * rb)).collect::<Vec<_>>(), 0))
        }).collect();
        let segs: Vec<(i64, i64)> = (0..ns).map(|g| (g * ri, ri)).collect();
        let mut ms: Vec<Vec<f64>> = vec![vec![]; arms.len()];
        let mut certs: Vec<Tensor> = arms.iter().map(|_| Tensor::zeros([1], (Kind::Int64, dev))).collect();
        for b in 0..steps.div_ceil(block) {
            let order: Vec<usize> = if b % 2 == 0 { (0..arms.len()).collect() } else { (0..arms.len()).rev().collect() };
            for a in order {
                let s0 = set(&arms[a]);
                let tk: usize = std::env::var("QWEN_STEP_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let arm = &mut st[a];
                if arm.g.is_none() {
                    let idb = Tensor::zeros([ns * ri], (Kind::Int64, dev));
                    let posb = Tensor::zeros([ns], (Kind::Int, dev));
                    let pkb = pk_all[0].as_ref().map(|p| p.zeros_like());
                    let refs: Vec<&super::model::Seq> = arm.seqs.iter().collect();
                    let (g, lg) = super::model::with_head_topk(tk, || super::graph::capture_shared(|| m.run_batch_dev(&refs, &idb, &posb, pkb.as_ref(), &segs, true, false).0));
                    drop(lg);
                    arm.g = Some((g, idb, posb, pkb));
                }
                let t = Instant::now();
                let (i0, i1) = (b * block, ((b + 1) * block).min(steps));
                for i in i0..i1 {
                    let (g, idb, posb, pkb) = arm.g.as_ref().unwrap();
                    let _ = idb.shallow_clone().copy_(&ids_all[i]);
                    let _ = posb.shallow_clone().copy_(&pos_all[i]);
                    if let (Some(d), Some(s)) = (pkb, &pk_all[i]) { let _ = d.shallow_clone().copy_(s); }
                    g.replay();
                    for (si, s) in arm.seqs.iter_mut().enumerate() { m.advance(s, &toks[si][i * r..(i + 1) * r], true); }
                    if let (true, Some(c)) = (tk > 0, m.head_cert()) { let _ = certs[a].g_add_(&c.narrow(0, 0, ns * ri).sum(Kind::Int64)); }
                }
                crate::rtorch::Cuda::synchronize(0);
                if b > 0 { ms[a].push(t.elapsed().as_secs_f64() * 1e3 / (i1 - i0) as f64); }
                restore(s0);
            }
        }
        for (a, v) in ms.iter().enumerate() {
            let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let (lo, hi) = v.iter().fold((f64::MAX, 0f64), |(l, h), &x| (l.min(x), h.max(x)));
            eprintln!("[qwen-step-batch] {ns} seqs x R={r} arm {a} '{}': {:.3} ms/step ({:.1} row-tok/s), blocks {} min {:.3} max {:.3}; certified rows {}",
                      arms_s.split(';').nth(a).unwrap_or(""), mean, (ns * ri) as f64 * 1e3 / mean, v.len(), lo, hi, certs[a].int64_value(&[0]));
        }
    }
}
