//! Optional leader-side stop recognition. The HTTP frontend remains the
//! authority on text and usage. Only use the same decoder vocabulary, special
//! ids, stream decoder and incremental matcher. Never parse file paths from
//! requests. A missing or different table leaves ordinary cancellation intact.
use super::bpe::{BpeTokenizer, StreamDecoder};
use super::encoding::SpecialIds;
use super::stops::Stops;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const MAX_MARKERS: usize = 32;
const MAX_BYTES: usize = 4096;
fn allowed(stops: &[String]) -> bool {
    !stops.is_empty()
        && stops.len() <= MAX_MARKERS
        && stops.iter().any(|x| !x.is_empty())
        && stops.iter().map(String::len).sum::<usize>() <= MAX_BYTES
}
pub(super) fn signature(tk: &BpeTokenizer, sp: &SpecialIds) -> String {
    let mut hash = Sha256::new();
    hash.update(b"ds41-stop-v1");
    for id in [sp.eos, sp.think_end, sp.dsml] {
        hash.update(id.to_le_bytes());
    }
    for i in 0..tk.decoder_len() {
        let bytes = tk.decode_bytes(i as i64, true);
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    format!("{:x}", hash.finalize())
}
pub(super) fn attach(req: &mut Value, stops: &[String], sig: &str, chat: bool, thinking: bool) {
    if allowed(stops) {
        req["stop_text_v1"] = json!({"sig":sig,"chat":chat,"thinking":thinking,"strings":stops});
    }
}
pub(crate) struct Table {
    sig: String,
    end: i64,
    dsml: i64,
    eos: i64,
    bytes: Vec<u8>,
    ends: Vec<usize>,
}
impl Table {
    pub(crate) fn open() -> Option<Self> {
        if std::env::var("DS41_STOP_LOCAL").as_deref() != Ok("1") {
            return None;
        }
        let path = PathBuf::from(std::env::var_os("DS41_TOKENIZER")?);
        let tk = BpeTokenizer::from_file(&path).ok()?;
        let sp = SpecialIds::resolve(&tk).ok()?;
        let sig = signature(&tk, &sp);
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(tk.decoder_len() + 1);
        ends.push(0);
        for id in 0..tk.decoder_len() {
            bytes.extend_from_slice(tk.decode_bytes(id as i64, true));
            ends.push(bytes.len());
        }
        eprintln!("[ds41-stop] ready for {} tokens", tk.decoder_len());
        Some(Self {
            sig,
            end: sp.think_end,
            dsml: sp.dsml,
            eos: sp.eos,
            bytes,
            ends,
        })
    }
    fn token(&self, id: i64) -> &[u8] {
        let i = id as usize;
        if i >= self.ends.len() - 1 {
            return &[];
        }
        &self.bytes[self.ends[i]..self.ends[i + 1]]
    }
    pub(crate) fn cursor(&self, v: &Value) -> Option<Box<Cursor>> {
        let cfg = v.get("stop_text_v1")?;
        if cfg.get("sig")?.as_str()? != self.sig {
            return None;
        }
        let chat = cfg.get("chat")?.as_bool()?;
        let thinking = cfg.get("thinking")?.as_bool()?;
        if !chat && thinking {
            return None;
        }
        let values = cfg.get("strings")?.as_array()?;
        if values.len() > MAX_MARKERS {
            return None;
        }
        let mut remaining = MAX_BYTES;
        let mut stops = Vec::with_capacity(values.len());
        for x in values {
            let s = x.as_str()?;
            remaining = remaining.checked_sub(s.len())?;
            stops.push(s.to_owned());
        }
        if !allowed(&stops) {
            return None;
        }
        Some(Box::new(Cursor {
            matcher: Stops::new(&stops),
            chat,
            thinking,
            dsml: false,
            decoder: StreamDecoder::default(),
            offset: 0,
        }))
    }
}
#[derive(Clone)]
pub(crate) struct Cursor {
    matcher: Stops,
    chat: bool,
    thinking: bool,
    dsml: bool,
    decoder: StreamDecoder,
    offset: usize,
}
impl Cursor {
    // Scan a private copy when sizing an unverified proposal. The real cursor
    // is advanced exclusively by committed output, never by rejected tokens.
    pub(crate) fn bound(&self, table: &Table, d: &mut Vec<i64>, c: &mut Vec<f32>) -> Option<usize> {
        if let Some(k) = self.clone().advance(table, d) {
            // A single proposal lane must remain even when the first id hits.
            // When every earlier id is accepted, the target's ordinary
            // bonus supplies the token at k, including a non-match.
            let n = k.saturating_sub(1).max(1);
            d.truncate(n);
            c.truncate(n);
            return Some(k);
        }
        None
    }
    pub(crate) fn advance(&mut self, t: &Table, ids: &[i64]) -> Option<usize> {
        for (i, &id) in ids.iter().enumerate() {
            if self.chat {
                if id == t.eos {
                    continue;
                }
                if self.thinking {
                    if id == t.end {
                        self.thinking = false
                    }
                    continue;
                }
                if id == t.dsml {
                    self.dsml = true
                }
                if self.dsml {
                    continue;
                }
            }
            let part = self.decoder.push(t.token(id));
            if self.matcher.push(self.offset, &part).is_some() {
                return Some(i + 1);
            }
            self.offset += part.len();
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn table() -> Table {
        let mut ends = vec![0];
        let mut bytes = Vec::new();
        for part in [
            b"en".as_slice(),
            b"d",
            b"!",
            b"\xe7",
            b"\xbb\x93",
            b"\xe6\x9d\x9f",
            b"input",
            b"f",
            b"",
        ] {
            bytes.extend_from_slice(part);
            ends.push(bytes.len());
        }
        Table {
            sig: "B".into(),
            end: 10,
            dsml: 11,
            eos: 12,
            bytes,
            ends,
        }
    }
    fn json_cfg(chat: bool, thinking: bool) -> Value {
        let mut v = json!({});
        attach(&mut v, &["end".into(), "结束".into()], "B", chat, thinking);
        v
    }
    #[test]
    fn streaming_stop_and_greedy_bound_advance_separately() {
        let t = table();
        for chat in [false, true] {
            let mut m = t.cursor(&json_cfg(chat, false)).unwrap();
            let mut proposed = vec![2, 0, 1, 2];
            let mut scores = vec![0.; 4];
            assert_eq!(m.bound(&t, &mut proposed, &mut scores), Some(3));
            assert_eq!(proposed, [2, 0]);
            assert_eq!(scores.len(), proposed.len());
            assert_eq!(m.advance(&t, &[2, 0]), None);
            let mut ids = vec![1, 6, 0, 1];
            let mut c = vec![0.; 4];
            assert_eq!(m.bound(&t, &mut ids, &mut c), Some(1));
            assert_eq!(ids, [1]);
            assert_eq!(c.len(), 1);
            // Rejection of 1 must clear the pending 'en', not end this request.
            assert_eq!(m.advance(&t, &[7, 1, 3]), None);
            assert_eq!(m.advance(&t, &[4, 5, 6]), Some(2));
        }
    }
    #[test]
    fn thinking_and_tools_are_not_content() {
        let t = table();
        let mut m = t.cursor(&json_cfg(true, true)).unwrap();
        assert_eq!(m.advance(&t, &[0, 1, 10, 2, 0, 11, 1, 0, 1]), None);
        let mut m = t.cursor(&json_cfg(true, true)).unwrap();
        assert_eq!(m.advance(&t, &[0, 1, 10, 0, 1]), Some(5));
        let mut m = t.cursor(&json_cfg(false, false)).unwrap();
        assert_eq!(m.advance(&t, &[11, 0, 1]), Some(3));
    }
    #[test]
    fn invalid_and_oversized_stop_hints_fall_back() {
        let t = table();
        let mut v = json_cfg(false, false);
        for x in [
            json!([1]),
            json!([]),
            json!([""]),
            json!(vec!["a"; MAX_MARKERS + 1]),
            json!(["b".repeat(MAX_BYTES + 1)]),
        ] {
            v["stop_text_v1"]["strings"] = x;
            assert!(t.cursor(&v).is_none());
        }
        let mut v = json_cfg(false, false);
        v["stop_text_v1"]["sig"] = json!("stale");
        assert!(t.cursor(&v).is_none());
        assert!(t.cursor(&json_cfg(false, true)).is_none());
    }
}
