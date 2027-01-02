//! Exact state probes for ds41-bench and ds41-ckpt-test.
//! No changes to the timed forward. ds41-bench requires DS41_VPROBE_STATE=1.
use super::{Model, Seq, Tensor};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(super) type Snapshot = BTreeMap<String, (usize, String)>;

fn bytes(t: &Tensor) -> Vec<u8> {
    let n = t.numel() * t.kind().elt_size_in_bytes();
    let mut b = vec![0u8; n];
    if n != 0 {
        t.contiguous().copy_data_u8(&mut b, n);
    }
    b
}

fn stamp(t: &Tensor) -> (usize, String) {
    let b = bytes(t);
    (b.len(), format!("{:x}", Sha256::digest(&b)))
}

// Only bytes a later step can read. hw is a clearing high-water mark.
// comp_log, rows beyond pos and the unused suffix of an open group are
// scratch. Completed CED prefill leaves no open encoder-only interval.
pub(super) fn capture(m: &Model, s: &Seq) -> Snapshot {
    assert_eq!(s.pos, s.dec_pos);
    let mut v = Snapshot::new();
    let mut pos = Vec::new();
    for i in [s.pos, s.dec_pos].iter().chain(s.hist.iter()) {
        pos.extend_from_slice(&i.to_le_bytes());
    }
    v.insert(
        "history".into(),
        (pos.len(), format!("{:x}", Sha256::digest(&pos))),
    );
    let stack = Tensor::stack(&s.win, 0);
    v.insert("rings".into(), stamp(&stack));
    if !s.mtp_win.is_empty() {
        v.insert("draft_rings".into(), stamp(&Tensor::stack(&s.mtp_win, 0)));
    }
    for a in m.pcache_rows(s) {
        assert!(!a.ceil);
        v.insert(a.name, stamp(&a.t.narrow(0, 0, s.pos / a.div)));
    }
    for (&src, (k, sc)) in &s.cstate {
        let rem = s.pos % m.c.compress[src];
        v.insert(format!("csk.{src}"), stamp(&k.narrow(0, 0, rem)));
        v.insert(format!("css.{src}"), stamp(&sc.narrow(0, 0, rem)));
    }
    v
}

// A fresh branch never consumed the rejected suffix, even speculatively.
// Copy only completed rows and open-group entries into zero-filled storage.
// The probe is for complete text prefixes without pending CED or vision work.
fn branch(m: &Model, s: &Seq, n: i64) -> Seq {
    assert_eq!(s.pos, s.dec_pos);
    assert!(s.vis.is_none() && s.ck_req.is_empty());
    let mut c = m.new_seq(s.pos + n);
    let src = m.pcache_rows(s);
    let dst = m.pcache_rows(&c);
    assert_eq!(src.len(), dst.len());
    for (a, b) in src.iter().zip(dst) {
        assert!(a.name == b.name && a.div == b.div && !a.ceil && !b.ceil);
        let valid = s.pos / a.div;
        if valid > 0 {
            let _ = b.t.narrow(0, 0, valid).copy_(&a.t.narrow(0, 0, valid));
        }
    }
    for (&k, (kv, sc)) in &s.cstate {
        let open = s.pos % m.c.compress[k];
        if open == 0 {
            continue;
        }
        let (x, y) = c.cstate.get_mut(&k).unwrap();
        let _ = x.narrow(0, 0, open).copy_(&kv.narrow(0, 0, open));
        let _ = y.narrow(0, 0, open).copy_(&sc.narrow(0, 0, open));
    }
    for (a, b) in c.win.iter_mut().zip(&s.win) {
        let _ = a.copy_(b);
    }
    for (a, b) in c.mtp_win.iter_mut().zip(&s.mtp_win) {
        let _ = a.copy_(b);
    }
    c.pos = s.pos;
    c.dec_pos = s.dec_pos;
    c.hw = s.pos;
    c.hist = s.hist.clone();
    c
}

fn changed(a: &Snapshot, b: &Snapshot) -> Vec<String> {
    assert!(a.keys().eq(b.keys()));
    a.iter()
        .filter(|(k, v)| b.get(*k) != Some(*v))
        .map(|(k, _)| k.clone())
        .collect()
}

pub(super) fn check(m: &Model, seqs: &mut [Seq], rows: &[Vec<i64>], rank: usize, gi: usize, ri: usize) {
    let mut pre = Vec::new();
    let mut originals = Vec::new();
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (s, r) in seqs.iter().zip(rows) {
        pre.push(capture(m, s));
        let c = branch(m, s, r.len() as i64);
        assert_eq!(&capture(m, &c), pre.last().unwrap());
        originals.push(c);
        first.push(m.spec_checkpoint(s, r.len() as i64));
        second.push(m.spec_checkpoint(s, r.len() as i64));
    }
    let (wide, wide_h) = m.with_skip_head(|| {
        let mut group: Vec<_> = seqs.iter_mut().collect();
        m.forward_rows_local(&mut group, rows)
    });
    let full = m.logits(&wide);
    let mut offset = 0;
    for (i, ((seq, r), (one, two))) in seqs
        .iter_mut()
        .zip(rows)
        .zip(first.into_iter().zip(second))
        .enumerate()
    {
        let n = r.len() as i64;
        let keep = if n <= 1 {
            0
        } else {
            1 + ((ri + i) as i64 % (n - 1))
        };
        let committed = capture(m, seq);
        // Both snapshots were made before the same forward. A prefix rollback
        // reads the log but never replaces it. Test both prefix and zero.
        m.spec_rollback(seq, one, keep);
        let partial = capture(m, seq);
        m.spec_rollback(seq, two, 0);
        let restored = capture(m, seq);
        let rb = m.spec_checkpoint(seq, n);
        let (serial, serial_h) =
            m.with_skip_head(|| m.forward_rows_local(&mut [seq], std::slice::from_ref(r)));
        let logits = m.logits(&serial);
        let serial_end = capture(m, seq);
        let h = wide_h.as_ref().map(|t| stamp(&t.narrow(0, offset, n)));
        let hs = serial_h.as_ref().map(stamp);
        let x = stamp(&wide.narrow(0, offset, n));
        let xs = stamp(&serial);
        let lg = stamp(&full.narrow(0, offset, n));
        let ls = stamp(&logits);
        m.spec_rollback(seq, rb, keep);
        let serial_kept = capture(m, seq);
        // Submit the rejected suffix as fresh input. Its last row must also
        // agree after a partial commit across a compression / ring boundary.
        let (suffix, suffix_h) =
            m.with_skip_head(|| m.forward_rows_local(&mut [seq], &[r[keep as usize..].to_vec()]));
        let after = capture(m, seq);
        let same_suffix = stamp(&suffix) == stamp(&serial.narrow(0, keep, n - keep));
        let clean = &mut originals[i];
        let prefix = if keep > 0 {
            let (x, h) =
                m.with_skip_head(|| m.forward_rows_local(&mut [clean], &[r[..keep as usize].to_vec()]));
            stamp(&x) == stamp(&serial.narrow(0, 0, keep))
                && h.as_ref().map(stamp) == serial_h.as_ref().map(|v| stamp(&v.narrow(0, 0, keep)))
        } else {
            true
        };
        let prefix_state = changed(&partial, &capture(m, clean));
        let (fresh, fresh_h) =
            m.with_skip_head(|| m.forward_rows_local(&mut [clean], &[r[keep as usize..].to_vec()]));
        let direct = m.logits(&fresh);
        let observed = logits.narrow(0, keep, n - keep);
        let next =
            |t: &Tensor| Vec::<i64>::try_from(t.argmax(-1, false).to_device(super::Device::Cpu)).unwrap();
        let drift = next(&direct)
            .iter()
            .zip(next(&observed))
            .filter(|(a, b)| **a != *b)
            .count();
        assert_eq!(direct.kind(), crate::rtorch::Kind::Float);
        let a = bytes(&direct);
        let b = bytes(&observed);
        assert_eq!(a.len(), b.len());
        let words = a
            .chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(x, y)| x != y)
            .count();
        let clean_state = changed(&capture(m, clean), &after);
        let clean_x = stamp(&suffix) == stamp(&fresh);
        let hh = serial_h.as_ref().map(|x| stamp(&x.narrow(0, keep, n - keep)));
        let suffix_h = suffix_h.as_ref().map(stamp);
        let sig = |v: &Snapshot| format!("{:x}", Sha256::digest(serde_json::to_vec(v).unwrap()));
        let summary = json!({"rank":rank,"group":gi,"round":ri,"seq":i,"n":n,"keep":keep,"end":seq.pos,
            "restored":changed(&pre[i],&restored),"partial":changed(&partial,&serial_kept),
            "committed":changed(&committed,&serial_end),"resumed":changed(&serial_end,&after),
            "split_prefix":prefix,"split_prefix_state":prefix_state,"split_state":clean_state,
            "split_suffix":clean_x,"split_h":fresh_h.as_ref().map(stamp)==suffix_h,"suffix_h":suffix_h==hh,
            "split_top1":drift,"split_f32":words,"suffix_x":same_suffix,"same_x":x==xs,"same_h":h==hs,"same_logits":lg==ls,
            "x":x,"h":h,"logits":lg,"before":sig(&pre[i]),"kept":sig(&serial_kept),"final":sig(&after),
            "regions":after.len(),"bytes":after.values().map(|a|a.0).sum::<usize>()});
        eprintln!("[vprobe-state] {summary}");
        offset += n;
    }
}
// Hash the active part of an encoder-only checkpoint, including its
// pending replay window. Open-group slack and later compressed rows are
// excluded, just as for a complete sequence. No host pointer identities.
pub(super) fn checkpoint(
    m: &Model,
    s: &Seq,
    c: &super::super::model::Capture,
    p: i64,
) -> Snapshot {
    let mut v = Snapshot::new();
    let mut history = Vec::new();
    for x in [p, s.dec_pos].iter().chain(&s.hist[..p as usize]) {
        history.extend_from_slice(&x.to_le_bytes());
    }
    v.insert("history".into(), (history.len(), format!("{:x}", Sha256::digest(&history))));
    for (&i, w) in &c.win {
        v.insert(format!("win.{i}"), stamp(w));
    }
    for row in m.pcache_rows(s) {
        assert!(!row.ceil);
        v.insert(row.name, stamp(&row.t.narrow(0, 0, p / row.div)));
    }
    for (&i, (k, sc)) in &c.cs {
        let n = p % m.c.compress[i];
        v.insert(format!("csk.{i}"), stamp(&k.narrow(0, 0, n)));
        v.insert(format!("css.{i}"), stamp(&sc.narrow(0, 0, n)));
    }
    let (h, pm) = c.ced.as_ref().expect("missing replay tail");
    v.insert("ced_h".into(), stamp(h));
    v.insert("ced_pm".into(), stamp(pm));
    if let Some(cnt) = &c.cnt {
        v.insert("ced_cnt".into(), stamp(cnt));
    }
    for (i, w) in s.mtp_win.iter().enumerate() {
        v.insert(format!("mtp_win.{i}"), stamp(w));
    }
    v
}

pub(super) fn checkpoint_report(
    a: &Snapshot,
    b: &Snapshot,
    logits: [&Tensor; 3],
    rank: usize,
) {
    let delta = changed(a, b);
    let digest = Sha256::digest(serde_json::to_vec(a).unwrap());
    let words = logits.map(|t| stamp(t).1);
    eprintln!(
        "[ds41-ckpt-state] rank={rank} fields={} state={digest:x} suffix_changed={delta:?} capture={} cut={} full={}",
        a.len(), words[0], words[1], words[2]
    );
}
