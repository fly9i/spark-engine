//! Reduce control-plane traffic for prefill and disk restore. The usual
//! newline-delimited header can be followed by a bounded binary body,
//! just as with image segments. A prefetched text span can be consumed
//! once on the same ordered connection. No lookup by client-supplied id.
use super::{json, Ctrl, Value};
use std::borrow::Cow;

const MIN: usize = 128;
const MAX_SPAN: usize = 32768;
const MAX_BODY: usize = 1 << 20;

pub(super) fn mode() -> u8 {
    match std::env::var("DS41_CTRL_IDS").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    }
}

// Eight little-endian low words and one byte of high bits. Send the
// original JSON for negative, salted, or larger values. Never truncate.
fn bytes(n: usize) -> usize {
    2 * n + (n + 7) / 8
}
fn append(buf: &mut Vec<u8>, ids: &[i64]) -> bool {
    let start = buf.len();
    buf.reserve(bytes(ids.len()));
    let mut used = 0u64;
    for chunk in ids.chunks(8) {
        let mut high = 0u8;
        for (j, &x) in chunk.iter().enumerate() {
            used |= x as u64;
            buf.extend_from_slice(&(x as u16).to_le_bytes());
            high |= (((x as u64 >> 16) & 1) as u8) << j;
        }
        buf.push(high);
    }
    if used >= 1 << 17 {
        buf.truncate(start);
        return false;
    }
    true
}
fn unpack(buf: &[u8], n: usize) -> Vec<i64> {
    assert_eq!(buf.len(), bytes(n));
    let mut out = Vec::with_capacity(n);
    for chunk in buf.chunks(17) {
        let (&high, lo) = chunk.split_last().unwrap();
        assert_eq!(u16::from(high) >> (lo.len() / 2), 0, "control padding");
        for (j, pair) in lo.chunks_exact(2).enumerate() {
            let low = u16::from_le_bytes([pair[0], pair[1]]);
            out.push(i64::from(low) | (i64::from((high >> j) & 1) << 16));
        }
    }
    assert_eq!(out.len(), n);
    out
}

// A nonzero serial is assigned on each admission, including after
// preemption. While admitted, the prompt and each token's absolute
// offset are immutable. An image and a restore never get a reference.
type Key = [u64; 3]; // admission serial, first position, count
type Entry = (Key, Vec<i64>);
pub(super) struct Pipe {
    mode: u8,
    recent: [Option<Entry>; 2], // first prefetched piece and one lookahead
}
impl Pipe {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            mode,
            recent: [None, None],
        }
    }
    fn remember(&mut self, key: Key, ids: Vec<i64>) -> &[i64] {
        self.take(key);
        if self.recent[0].is_some() {
            self.recent[1] = self.recent[0].take();
        }
        &self.recent[0].insert((key, ids)).1
    }
    fn take(&mut self, key: Key) -> Option<Vec<i64>> {
        let slot = self
            .recent
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|x| x.0 == key))?;
        slot.take().map(|x| x.1)
    }
    fn field(v: &Value) -> &'static str {
        match v["op"].as_str() {
            Some("pf") => "next",
            Some("fwd" | "restore_begin" | "resume_prompt" | "handoff") => "ids",
            _ => panic!("wrong control operation"),
        }
    }
    fn plain(v: &Value, k: &str) -> Vec<i64> {
        v[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    }
    pub(super) fn send(&mut self, ctrl: &mut Ctrl, mut v: Value, ids: &[i64], serial: u64, at: usize) {
        let field = Self::field(&v);
        let n = ids.len();
        if self.mode == 0 || !(MIN..=MAX_BODY).contains(&n) || at > MAX_BODY - n {
            v[field] = json!(ids);
            ctrl.send(&v);
            return;
        }
        let cacheable = serial != 0 && n <= MAX_SPAN && v["op"] != "restore_begin";
        let key = [if cacheable { serial } else { 0 }, at as u64, n as u64];
        let replay = cacheable && v["op"] == "fwd" && self.take(key).is_some();
        v["span"] = json!(key);
        if replay {
            v["reuse"] = Value::Bool(true);
        }
        if self.mode == 2 {
            v[field] = json!(ids);
        }
        let mut frame = serde_json::to_vec(&v).expect("control header");
        frame.push(b'\n');
        if !replay && !append(&mut frame, ids) {
            let obj = v.as_object_mut().unwrap();
            obj.remove("span");
            v[field] = json!(ids);
            ctrl.send(&v);
            return;
        }
        if cacheable && v["op"] == "pf" {
            self.remember(key, Vec::new());
        }
        ctrl.send_frame(&frame);
    }

    pub(super) fn recv(&mut self, ctrl: &mut Ctrl, v: &Value) -> Cow<'_, [i64]> {
        let field = Self::field(v);
        let Some(span) = v.get("span") else {
            return Cow::Owned(Self::plain(v, field));
        };
        assert_ne!(self.mode, 0);
        let a = span.as_array().unwrap();
        assert_eq!(a.len(), 3);
        let key: Key = std::array::from_fn(|i| a[i].as_u64().unwrap());
        let [serial, at, len] = key;
        assert!((MIN as u64..=MAX_BODY as u64).contains(&len) && at <= MAX_BODY as u64 - len);
        let n = len as usize;
        let retain = serial != 0;
        assert!(!retain || (n <= MAX_SPAN && v["op"] != "restore_begin"));
        let reuse = v.get("reuse") == Some(&Value::Bool(true));
        let ids = if reuse {
            assert!(retain && v["op"] == "fwd");
            self.take(key).expect("prefetch reference missing")
        } else {
            unpack(&ctrl.recv_raw(bytes(n)), n)
        };
        assert_eq!(ids.len(), n);
        if self.mode == 2 {
            assert!(ids == Self::plain(v, field), "control token mismatch");
            eprintln!(
                "[ds41-control-ids] checked op={} rows={n} reuse={reuse}",
                v["op"].as_str().unwrap()
            );
        }
        if retain && v["op"] == "pf" {
            Cow::Borrowed(self.remember(key, ids))
        } else {
            Cow::Owned(ids)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_transmits_the_actual_raw_prefix() {
        for op in ["resume_prompt", "handoff"] {
            let msg = serde_json::json!({"op":op,"ids":[19,47,128000]});
            assert_eq!(Pipe::plain(&msg, Pipe::field(&msg)), [19,47,128000]);
        }
    }

    #[test]
    fn all_codes_offsets_and_tails() {
        let mut b = vec![9, 10];
        for j in 0..8 {
            b.truncate(2);
            let ids: Vec<i64> = (0..(1 << 17) + j).map(|x| (x + j) % (1 << 17)).collect();
            assert!(append(&mut b, &ids));
            assert_eq!(b.len(), 2 + bytes(ids.len()));
            assert!(unpack(&b[2..], ids.len()) == ids);
        }
        for x in [i64::MIN, -1, 1 << 17, 1 << 30, i64::MAX] {
            b.truncate(2);
            assert!(!append(&mut b, &[1, x, 2]));
            assert_eq!(b, [9, 10]);
        }
    }
    #[test]
    fn address_uses_the_entire_span_and_expires() {
        let mut p = Pipe::new(1);
        p.remember([1, 0, 128], vec![1; 128]);
        p.remember([1, 128, 256], vec![2; 256]);
        assert!(p.take([2, 0, 128]).is_none());
        assert!(p.take([1, 1, 128]).is_none());
        assert!(p.take([1, 0, 129]).is_none());
        assert!(p.take([1, 0, 128]).unwrap() == vec![1; 128]);
        assert!(p.take([1, 0, 128]).is_none());
        for i in 2..=1003 {
            p.remember([i, 0, 512], vec![i as i64; 512]);
            assert_eq!(p.recent.iter().flatten().count(), 2);
            assert!(p.recent.iter().flatten().map(|v| v.1.len()).sum::<usize>() <= 1024);
        }
        assert!(p.take([1, 128, 256]).is_none());
        assert_eq!(p.take([1003, 0, 512]).unwrap().len(), 512);
    }
}
