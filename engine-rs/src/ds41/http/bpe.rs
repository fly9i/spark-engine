//! Zero-dependency pure-Rust ByteLevel BPE tokenizer loader for HuggingFace `tokenizer.json`
//! (DeepSeek-V4.1-Flash 3-stage pre-tokenizer: `\p{N}{1,3}`, CJK runs, punct/word/ws).
//!
//! Guarantees injection safety: `encode_literal()` NEVER matches special tokens (identical to
//! `SafeEncoder` in `serve/ds41_server.py`); only `encode_special()` emits control token IDs.

use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    special_to_id: HashMap<String, u32>,
    id_is_special: Vec<bool>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (left, right) -> (rank, merged_id)
    byte_to_tok: [u32; 256],
    byte_to_char: [char; 256],
}

fn build_byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xa1u8..=0xacu8);
    bs.extend(0xaeu8..=0xffu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

#[inline]
fn is_ascii_punct(c: char) -> bool {
    c.is_ascii_punctuation()
}

#[inline]
fn is_punct_or_sym(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c as u32,
            0x00A1..=0x00BF
                | 0x2000..=0x206F
                | 0x2190..=0x27BF
                | 0x2E00..=0x2E7F
                | 0x3000..=0x303F
                | 0xFE10..=0xFE6F
                | 0xFF01..=0xFF0F
                | 0xFF1A..=0xFF20
                | 0xFF3B..=0xFF40
                | 0xFF5B..=0xFF65
                | 0xFFE0..=0xFFEF
        )
}

/// DeepSeek-V4.1 3-stage pre-tokenizer:
///   1) Split Isolated `\p{N}{1,3}`
///   2) Split Isolated `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
///   3) Split Isolated `[ascii_punct][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    // Stage 1 + 2: split out 1..3 digit runs and CJK runs first, then apply stage 3 to remaining slices.
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch.is_numeric() {
            if i > seg_start {
                stage3(&text[seg_start..i], out);
            }
            let d_start = i;
            let mut cnt = 0;
            while i < bytes.len() && cnt < 3 {
                let c2 = text[i..].chars().next().unwrap();
                if !c2.is_numeric() {
                    break;
                }
                i += c2.len_utf8();
                cnt += 1;
            }
            out.push(&text[d_start..i]);
            seg_start = i;
        } else if is_cjk(ch) {
            if i > seg_start {
                stage3(&text[seg_start..i], out);
            }
            let c_start = i;
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if !is_cjk(c2) {
                    break;
                }
                i += c2.len_utf8();
            }
            out.push(&text[c_start..i]);
            seg_start = i;
        } else {
            i += clen;
        }
    }
    if seg_start < bytes.len() {
        stage3(&text[seg_start..], out);
    }
}

fn stage3<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let byte_end = |idx: usize| -> usize { if idx < n { chars[idx].0 } else { s.len() } };
    let mut i = 0usize;
    while i < n {
        let c = chars[i].1;
        // 1) [ascii_punct][A-Za-z]+
        if is_ascii_punct(c) && i + 1 < n && chars[i + 1].1.is_ascii_alphabetic() {
            let mut j = i + 2;
            while j < n && chars[j].1.is_ascii_alphabetic() {
                j += 1;
            }
            out.push(&s[chars[i].0..byte_end(j)]);
            i = j;
            continue;
        }
        // 2) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        let is_letter_prefix = c != '\r' && c != '\n' && !c.is_alphabetic() && !is_punct_or_sym(c);
        if c.is_alphabetic() || (is_letter_prefix && i + 1 < n && chars[i + 1].1.is_alphabetic()) {
            let mut j = if c.is_alphabetic() { i + 1 } else { i + 2 };
            while j < n && chars[j].1.is_alphabetic() {
                j += 1;
            }
            out.push(&s[chars[i].0..byte_end(j)]);
            i = j;
            continue;
        }
        // 3) " "?[\p{P}\p{S}]+[\r\n]*
        if is_punct_or_sym(c) || (c == ' ' && i + 1 < n && is_punct_or_sym(chars[i + 1].1)) {
            let mut j = if is_punct_or_sym(c) { i + 1 } else { i + 2 };
            while j < n && is_punct_or_sym(chars[j].1) {
                j += 1;
            }
            while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') {
                j += 1;
            }
            out.push(&s[chars[i].0..byte_end(j)]);
            i = j;
            continue;
        }
        // 4) \s*[\r\n]+ or \s+(?!\S) or \s+
        if c.is_whitespace() {
            let mut j = i;
            let mut last_nl = None;
            while j < n && chars[j].1.is_whitespace() {
                if chars[j].1 == '\r' || chars[j].1 == '\n' {
                    last_nl = Some(j + 1);
                }
                j += 1;
            }
            if let Some(nl_end) = last_nl {
                out.push(&s[chars[i].0..byte_end(nl_end)]);
                i = nl_end;
            } else if j < n && j - i > 1 {
                // \s+(?!\S): leave the last space attached to the following token!
                out.push(&s[chars[i].0..byte_end(j - 1)]);
                i = j - 1;
            } else {
                out.push(&s[chars[i].0..byte_end(j)]);
                i = j;
            }
            continue;
        }
        // Fallback single char
        out.push(&s[chars[i].0..byte_end(i + 1)]);
        i += 1;
    }
}

impl BpeTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let j: Value = serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let (byte_to_char, char_to_byte) = build_byte_unicode();

        let vocab_obj = j["model"]["vocab"].as_object().ok_or("missing model.vocab")?;
        let mut max_id = 0usize;
        for (_, v) in vocab_obj {
            max_id = max_id.max(v.as_u64().unwrap_or(0) as usize);
        }
        if let Some(arr) = j["added_tokens"].as_array() {
            for t in arr {
                max_id = max_id.max(t["id"].as_u64().unwrap_or(0) as usize);
            }
        }
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_bytes = vec![Vec::new(); max_id + 1];
        let mut id_is_special = vec![false; max_id + 1];

        for (tok, idv) in vocab_obj {
            let id = idv.as_u64().unwrap() as u32;
            vocab.insert(tok.clone(), id);
            let mut bs = Vec::with_capacity(tok.len());
            let mut ok = true;
            for ch in tok.chars() {
                if let Some(&b) = char_to_byte.get(&ch) {
                    bs.push(b);
                } else {
                    ok = false;
                    break;
                }
            }
            id_to_bytes[id as usize] = if ok { bs } else { tok.as_bytes().to_vec() };
        }

        let mut special_to_id = HashMap::new();
        if let Some(arr) = j["added_tokens"].as_array() {
            for t in arr {
                let id = t["id"].as_u64().unwrap() as u32;
                let content = t["content"].as_str().unwrap_or("").to_string();
                let special = t["special"].as_bool().unwrap_or(false);
                special_to_id.insert(content.clone(), id);
                id_is_special[id as usize] = special || content.starts_with("<｜") || content == "<think>" || content == "</think>" || content == "｜DSML｜";
                if special || id_to_bytes[id as usize].is_empty() || id_is_special[id as usize] {
                    id_to_bytes[id as usize] = content.into_bytes();
                }
            }
        }

        let mut byte_to_tok = [0u32; 256];
        for b in 0..256usize {
            let mut s = String::with_capacity(4);
            s.push(byte_to_char[b]);
            byte_to_tok[b] = *vocab.get(&s).ok_or_else(|| format!("missing byte token {b}"))?;
        }

        let merges_arr = j["model"]["merges"].as_array().ok_or("missing model.merges")?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, mv) in merges_arr.iter().enumerate() {
            let (a, b) = if let Some(s) = mv.as_str() {
                let mut sp = s.splitn(2, ' ');
                (sp.next().unwrap_or(""), sp.next().unwrap_or(""))
            } else if let Some(arr) = mv.as_array() {
                (arr[0].as_str().unwrap_or(""), arr[1].as_str().unwrap_or(""))
            } else {
                continue;
            };
            if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(a);
                merged.push_str(b);
                if let Some(&im) = vocab.get(&merged) {
                    merges.insert((ia, ib), (rank as u32, im));
                }
            }
        }

        Ok(Self { vocab, id_to_bytes, special_to_id, id_is_special, merges, byte_to_tok, byte_to_char })
    }

    pub fn special_id(&self, tok: &str) -> Option<i64> {
        self.special_to_id.get(tok).or_else(|| self.vocab.get(tok)).map(|&id| id as i64)
    }

    pub fn is_special(&self, id: i64) -> bool {
        (id as usize) < self.id_is_special.len() && self.id_is_special[id as usize]
    }

    /// Encode plain text literally (never interprets special tokens).
    pub fn encode_literal(&self, text: &str, out: &mut Vec<i64>) {
        if text.is_empty() {
            return;
        }
        let mut pieces: Vec<&str> = Vec::with_capacity(text.len() / 4 + 8);
        pretokenize(text, &mut pieces);
        let mut syms: Vec<u32> = Vec::with_capacity(64);
        let mut key_buf = String::with_capacity(64);
        for piece in pieces {
            // Fast path: whole piece already in vocab (hits >85% of words!)
            key_buf.clear();
            for &b in piece.as_bytes() {
                key_buf.push(self.byte_to_char[b as usize]);
            }
            if let Some(&id) = self.vocab.get(&key_buf) {
                out.push(id as i64);
                continue;
            }
            syms.clear();
            for &b in piece.as_bytes() {
                syms.push(self.byte_to_tok[b as usize]);
            }
            while syms.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                let mut best_id = 0u32;
                for k in 0..syms.len() - 1 {
                    if let Some(&(rank, mid)) = self.merges.get(&(syms[k], syms[k + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = k;
                            best_id = mid;
                        }
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                syms[best_pos] = best_id;
                syms.remove(best_pos + 1);
            }
            for &id in &syms {
                out.push(id as i64);
            }
        }
    }

    pub fn decode_bytes(&self, id: i64, skip_special: bool) -> &[u8] {
        let u = id as usize;
        if u >= self.id_to_bytes.len() {
            return &[];
        }
        if skip_special && self.id_is_special[u] {
            return &[];
        }
        &self.id_to_bytes[u]
    }

    pub fn decode(&self, ids: &[i64], skip_special: bool) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.decode_bytes(id, skip_special));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

/// Incremental UTF-8 streaming decoder (never emits U+FFFD replacement chars on split multi-byte UTF-8).
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let up_to = e.valid_up_to();
                    if up_to > 0 {
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..up_to]) });
                        self.pending.drain(..up_to);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        break; // incomplete trailing UTF-8 sequence: wait for next token
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
