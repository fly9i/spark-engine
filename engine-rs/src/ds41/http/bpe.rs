//! Zero-dependency pure-Rust ByteLevel BPE tokenizer loader for HuggingFace `tokenizer.json`
//! (DeepSeek-V4.1-Flash 3-stage pre-tokenizer: `\p{N}{1,3}`, CJK runs, punct/word/ws).
//!
//! Guarantees injection safety: `encode_literal()` NEVER matches special tokens (identical to
//! `SafeEncoder` in `serve/ds41_server.py`); only `encode_special()` emits control token IDs.
//!
//! Fast path (100% token-for-token identical to the scalar reference):
//! - Direct raw-byte open-addressing vocab table (avoids `byte_to_char` String conversion per piece)
//! - Flat open-addressing multiplicative-hash BPE merge table (replaces SipHash `HashMap`)
//! - Zero-allocation ASCII LUT fast path for `stage3` + AArch64 NEON non-digit ASCII run scan
//! - Provably context-free boundary parallel chunking via `rayon` for long prompts (`>= 32 KiB`)
//!   with a small direct-mapped per-worker cache for repeated multi-token pieces.

use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

#[inline(always)]
fn fx_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let v = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        h = (h ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 8;
    }
    while i < bytes.len() {
        h = (h ^ bytes[i] as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 1;
    }
    h ^ (h >> 32)
}

#[derive(Clone, Copy)]
struct RawVocabSlot {
    hash: u64,
    off: u32,
    len: u16,
    id: u32, // u32::MAX means empty
}

struct RawVocabTable {
    slots: Vec<RawVocabSlot>,
    mask: usize,
    arena: Vec<u8>,
}

impl RawVocabTable {
    fn build(entries: &[(&[u8], u32)]) -> Self {
        let cap = (entries.len() * 2 + 16).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![
            RawVocabSlot { hash: 0, off: 0, len: 0, id: u32::MAX };
            cap
        ];
        let total_bytes: usize = entries.iter().map(|(b, _)| b.len()).sum();
        let mut arena = Vec::with_capacity(total_bytes);
        for &(bs, id) in entries {
            if bs.len() > u16::MAX as usize {
                continue;
            }
            let h = fx_hash_bytes(bs);
            let mut idx = (h as usize) & mask;
            loop {
                if slots[idx].id == u32::MAX {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(bs);
                    slots[idx] = RawVocabSlot { hash: h, off, len: bs.len() as u16, id };
                    break;
                }
                if slots[idx].hash == h
                    && slots[idx].len as usize == bs.len()
                    && &arena[slots[idx].off as usize..slots[idx].off as usize + bs.len()] == bs
                {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, mask, arena }
    }

    #[inline(always)]
    fn get_hashed(&self, bs: &[u8], h: u64) -> Option<u32> {
        let len = bs.len();
        if len > u16::MAX as usize {
            return None;
        }
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(idx) };
            if s.id == u32::MAX {
                return None;
            }
            if s.hash == h && s.len as usize == len {
                let off = s.off as usize;
                if unsafe { self.arena.get_unchecked(off..off + len) } == bs {
                    return Some(s.id);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

struct FlatMergeTable {
    keys: Vec<u64>, // 0 = empty, else ((left << 32) | right) + 1
    vals: Vec<u64>, // (rank << 32) | merged_id
    mask: usize,
}

impl FlatMergeTable {
    fn build(pairs: &[(u32, u32, u32, u32)]) -> Self {
        let cap = (pairs.len() * 2 + 16).next_power_of_two();
        let mask = cap - 1;
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0u64; cap];
        for &(a, b, rank, mid) in pairs {
            let k = (((a as u64) << 32) | (b as u64)).wrapping_add(1);
            let v = ((rank as u64) << 32) | (mid as u64);
            let mut idx = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as usize & mask;
            loop {
                let cur = keys[idx];
                if cur == 0 {
                    keys[idx] = k;
                    vals[idx] = v;
                    break;
                }
                if cur == k {
                    if (v >> 32) < (vals[idx] >> 32) {
                        vals[idx] = v;
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { keys, vals, mask }
    }

    #[inline(always)]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let k = (((a as u64) << 32) | (b as u64)).wrapping_add(1);
        let mut idx = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as usize & self.mask;
        loop {
            let cur = unsafe { *self.keys.get_unchecked(idx) };
            if cur == k {
                let v = unsafe { *self.vals.get_unchecked(idx) };
                return Some(((v >> 32) as u32, v as u32));
            }
            if cur == 0 {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

pub struct BpeTokenizer {
    raw_vocab: RawVocabTable,
    id_to_bytes: Vec<Vec<u8>>,
    special_to_id: HashMap<String, u32>,
    id_is_special: Vec<bool>,
    merges_flat: FlatMergeTable,
    byte_to_tok: [u32; 256],
    #[cfg(test)]
    vocab: HashMap<String, u32>,
    #[cfg(test)]
    merges: HashMap<(u32, u32), (u32, u32)>,
    #[cfg(test)]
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

// ASCII byte classification matching Rust `char::is_alphabetic`, `is_ascii_punctuation`,
// and `char::is_whitespace` (note: includes 0x0B vertical tab & 0x0C form feed).
const CLS_ALPHA: u8 = 1 << 0;
const CLS_PUNCT: u8 = 1 << 1;
const CLS_WS: u8 = 1 << 2;
const CLS_NL: u8 = 1 << 3;

const fn make_ascii_class() -> [u8; 128] {
    let mut t = [0u8; 128];
    let mut b = 0usize;
    while b < 128 {
        let ch = b as u8;
        let mut c = 0u8;
        if (ch >= b'A' && ch <= b'Z') || (ch >= b'a' && ch <= b'z') {
            c |= CLS_ALPHA;
        }
        if (ch >= 0x21 && ch <= 0x2F)
            || (ch >= 0x3A && ch <= 0x40)
            || (ch >= 0x5B && ch <= 0x60)
            || (ch >= 0x7B && ch <= 0x7E)
        {
            c |= CLS_PUNCT;
        }
        if ch == b' ' || (ch >= 0x09 && ch <= 0x0D) {
            c |= CLS_WS;
        }
        if ch == b'\r' || ch == b'\n' {
            c |= CLS_NL;
        }
        t[b] = c;
        b += 1;
    }
    t
}

static ASCII_CLS: [u8; 128] = make_ascii_class();

/// Scan forward from `i` through ASCII bytes that are NOT ASCII digits `'0'..='9'`.
/// Uses AArch64 NEON 16-byte SIMD when available (GB10 Grace CPU & Apple Silicon).
#[inline]
fn scan_non_digit_ascii(bytes: &[u8], mut i: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let v_hi = vdupq_n_u8(0x80);
        let v_zero = vdupq_n_u8(b'0');
        let v_ten = vdupq_n_u8(10);
        while i + 16 <= bytes.len() {
            let v = vld1q_u8(bytes.as_ptr().add(i));
            let non_ascii = vcgeq_u8(v, v_hi);
            let is_digit = vcltq_u8(vsubq_u8(v, v_zero), v_ten);
            let stop = vorrq_u8(non_ascii, is_digit);
            if vmaxvq_u8(stop) != 0 {
                break;
            }
            i += 16;
        }
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x80 || b.is_ascii_digit() {
            break;
        }
        i += 1;
    }
    i
}

/// Zero-allocation byte-level `stage3` for pure-ASCII slices (100% identical to `stage3_utf8`).
#[inline]
fn stage3_ascii<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        let c = b[i];
        let cls = ASCII_CLS[c as usize];
        // 1) [ascii_punct][A-Za-z]+
        if (cls & CLS_PUNCT) != 0 && i + 1 < n && (ASCII_CLS[b[i + 1] as usize] & CLS_ALPHA) != 0 {
            let mut j = i + 2;
            while j < n && (ASCII_CLS[b[j] as usize] & CLS_ALPHA) != 0 {
                j += 1;
            }
            out.push(unsafe { s.get_unchecked(i..j) });
            i = j;
            continue;
        }
        // 2) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        let is_letter_prefix = (cls & (CLS_NL | CLS_ALPHA | CLS_PUNCT)) == 0;
        if (cls & CLS_ALPHA) != 0
            || (is_letter_prefix && i + 1 < n && (ASCII_CLS[b[i + 1] as usize] & CLS_ALPHA) != 0)
        {
            let mut j = if (cls & CLS_ALPHA) != 0 { i + 1 } else { i + 2 };
            while j < n && (ASCII_CLS[b[j] as usize] & CLS_ALPHA) != 0 {
                j += 1;
            }
            out.push(unsafe { s.get_unchecked(i..j) });
            i = j;
            continue;
        }
        // 3) " "?[\p{P}\p{S}]+[\r\n]*
        if (cls & CLS_PUNCT) != 0
            || (c == b' ' && i + 1 < n && (ASCII_CLS[b[i + 1] as usize] & CLS_PUNCT) != 0)
        {
            let mut j = if (cls & CLS_PUNCT) != 0 { i + 1 } else { i + 2 };
            while j < n && (ASCII_CLS[b[j] as usize] & CLS_PUNCT) != 0 {
                j += 1;
            }
            while j < n && (ASCII_CLS[b[j] as usize] & CLS_NL) != 0 {
                j += 1;
            }
            out.push(unsafe { s.get_unchecked(i..j) });
            i = j;
            continue;
        }
        // 4) \s*[\r\n]+ or \s+(?!\S) or \s+
        if (cls & CLS_WS) != 0 {
            let mut j = i;
            let mut last_nl = None;
            while j < n && (ASCII_CLS[b[j] as usize] & CLS_WS) != 0 {
                if (ASCII_CLS[b[j] as usize] & CLS_NL) != 0 {
                    last_nl = Some(j + 1);
                }
                j += 1;
            }
            if let Some(nl_end) = last_nl {
                out.push(unsafe { s.get_unchecked(i..nl_end) });
                i = nl_end;
            } else if j < n && j - i > 1 {
                out.push(unsafe { s.get_unchecked(i..j - 1) });
                i = j - 1;
            } else {
                out.push(unsafe { s.get_unchecked(i..j) });
                i = j;
            }
            continue;
        }
        // Fallback single byte
        out.push(unsafe { s.get_unchecked(i..i + 1) });
        i += 1;
    }
}

/// DeepSeek-V4.1 3-stage pre-tokenizer:
///   1) Split Isolated `\p{N}{1,3}`
///   2) Split Isolated `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
///   3) Split Isolated `[ascii_punct][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    let mut seg_ascii = true;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            if b0.is_ascii_digit() {
                if i > seg_start {
                    if seg_ascii {
                        stage3_ascii(&text[seg_start..i], out);
                    } else {
                        stage3_utf8(&text[seg_start..i], out);
                    }
                }
                let d_start = i;
                let mut cnt = 0;
                while i < bytes.len() && cnt < 3 {
                    if bytes[i] < 0x80 {
                        if !bytes[i].is_ascii_digit() {
                            break;
                        }
                        i += 1;
                        cnt += 1;
                    } else {
                        let c2 = text[i..].chars().next().unwrap();
                        if !c2.is_numeric() {
                            break;
                        }
                        i += c2.len_utf8();
                        cnt += 1;
                    }
                }
                out.push(&text[d_start..i]);
                seg_start = i;
                seg_ascii = true;
            } else {
                i = scan_non_digit_ascii(bytes, i + 1);
            }
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch.is_numeric() {
            if i > seg_start {
                if seg_ascii {
                    stage3_ascii(&text[seg_start..i], out);
                } else {
                    stage3_utf8(&text[seg_start..i], out);
                }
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
            seg_ascii = true;
        } else if is_cjk(ch) {
            if i > seg_start {
                if seg_ascii {
                    stage3_ascii(&text[seg_start..i], out);
                } else {
                    stage3_utf8(&text[seg_start..i], out);
                }
            }
            let c_start = i;
            while i < bytes.len() {
                if bytes[i] < 0x80 {
                    break;
                }
                let c2 = text[i..].chars().next().unwrap();
                if !is_cjk(c2) {
                    break;
                }
                i += c2.len_utf8();
            }
            out.push(&text[c_start..i]);
            seg_start = i;
            seg_ascii = true;
        } else {
            seg_ascii = false;
            i += clen;
        }
    }
    if seg_start < bytes.len() {
        if seg_ascii {
            stage3_ascii(&text[seg_start..], out);
        } else {
            stage3_utf8(&text[seg_start..], out);
        }
    }
}

fn stage3_utf8<'a>(s: &'a str, out: &mut Vec<&'a str>) {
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

/// Find a provably context-free split boundary in `target..limit` where NO pre-tokenizer rule
/// in Stages 1–3 can ever cross the boundary:
/// 1) Immediately after `\n` when followed by a printable non-space ASCII byte (`0x21..=0x7E`), or
/// 2) Immediately after an ASCII digit run (`b[i]` is `'0'..='9'` and `b[i+1]` is non-digit ASCII),
///    since Stage 1 completely isolates every digit run before Stage 3 runs (enables parallel
///    chunking on single-line minified JSON as well as newline-delimited code/prose).
fn find_safe_split(text: &str, target: usize, limit: usize) -> Option<usize> {
    let b = text.as_bytes();
    let end = limit.min(b.len().saturating_sub(1));
    let mut digit_fallback = None;
    let mut i = target;
    while i < end {
        let cur = b[i];
        let nxt = b[i + 1];
        if cur == b'\n' && (0x21..=0x7E).contains(&nxt) {
            return Some(i + 1);
        }
        if digit_fallback.is_none() && cur.is_ascii_digit() && nxt < 0x80 && !nxt.is_ascii_digit() {
            digit_fallback = Some(i + 1);
        }
        i += 1;
    }
    digit_fallback
}

/// Small direct-mapped per-worker cache for multi-token BPE pieces (e.g. long identifiers,
/// repeated punctuation/indent patterns) that miss `raw_vocab`.
const MISS_CACHE_SLOTS: usize = 512;
const MISS_CACHE_MASK: usize = MISS_CACHE_SLOTS - 1;

struct PieceMissCache<'a> {
    keys: [&'a [u8]; MISS_CACHE_SLOTS],
    hashes: [u64; MISS_CACHE_SLOTS],
    lens: [u8; MISS_CACHE_SLOTS], // 0 = empty, 1..=8 = cached inline token count
    toks: [[u32; 8]; MISS_CACHE_SLOTS],
}

impl<'a> PieceMissCache<'a> {
    fn new() -> Self {
        Self {
            keys: [&[]; MISS_CACHE_SLOTS],
            hashes: [0; MISS_CACHE_SLOTS],
            lens: [0; MISS_CACHE_SLOTS],
            toks: [[0; 8]; MISS_CACHE_SLOTS],
        }
    }

    #[inline(always)]
    fn get(&self, bs: &[u8], h: u64) -> Option<&[u32]> {
        let slot = (h as usize) & MISS_CACHE_MASK;
        let len = self.lens[slot] as usize;
        if len != 0 && self.hashes[slot] == h && self.keys[slot] == bs {
            Some(&self.toks[slot][..len])
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert(&mut self, bs: &'a [u8], h: u64, syms: &[u32]) {
        if syms.is_empty() || syms.len() > 8 {
            return;
        }
        let slot = (h as usize) & MISS_CACHE_MASK;
        self.keys[slot] = bs;
        self.hashes[slot] = h;
        self.lens[slot] = syms.len() as u8;
        self.toks[slot][..syms.len()].copy_from_slice(syms);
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
        let mut special_to_id = HashMap::new();
        let mut raw_entries_storage: Vec<(Vec<u8>, u32)> = Vec::with_capacity(vocab_obj.len());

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
            if ok {
                raw_entries_storage.push((bs.clone(), id));
                id_to_bytes[id as usize] = bs;
            } else {
                // Non-ByteLevel tokens inside model.vocab (e.g. inline special markers) stay resolvable via special_id().
                special_to_id.insert(tok.clone(), id);
                id_to_bytes[id as usize] = tok.as_bytes().to_vec();
            }
        }
        let raw_refs: Vec<(&[u8], u32)> = raw_entries_storage
            .iter()
            .map(|(b, id)| (b.as_slice(), *id))
            .collect();
        let raw_vocab = RawVocabTable::build(&raw_refs);

        if let Some(arr) = j["added_tokens"].as_array() {
            for t in arr {
                let id = t["id"].as_u64().unwrap() as u32;
                let content = t["content"].as_str().unwrap_or("").to_string();
                let special = t["special"].as_bool().unwrap_or(false);
                special_to_id.insert(content.clone(), id);
                id_is_special[id as usize] = special
                    || content.starts_with("<｜")
                    || content == "<think>"
                    || content == "</think>"
                    || content == "｜DSML｜";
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
        let mut merge_pairs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(merges_arr.len());
        #[cfg(test)]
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
                    merge_pairs.push((ia, ib, rank as u32, im));
                    #[cfg(test)]
                    merges.insert((ia, ib), (rank as u32, im));
                }
            }
        }
        let merges_flat = FlatMergeTable::build(&merge_pairs);

        Ok(Self {
            raw_vocab,
            id_to_bytes,
            special_to_id,
            id_is_special,
            merges_flat,
            byte_to_tok,
            #[cfg(test)]
            vocab,
            #[cfg(test)]
            merges,
            #[cfg(test)]
            byte_to_char,
        })
    }

    pub fn special_id(&self, tok: &str) -> Option<i64> {
        self.special_to_id
            .get(tok)
            .copied()
            .or_else(|| {
                let bs = tok.as_bytes();
                self.raw_vocab.get_hashed(bs, fx_hash_bytes(bs))
            })
            .map(|id| id as i64)
    }

    pub fn is_special(&self, id: i64) -> bool {
        (id as usize) < self.id_is_special.len() && self.id_is_special[id as usize]
    }

    fn encode_chunk_serial(&self, text: &str, out: &mut Vec<i64>) {
        let mut pieces: Vec<&str> = Vec::with_capacity(text.len() / 4 + 8);
        pretokenize(text, &mut pieces);
        let mut syms: Vec<u32> = Vec::with_capacity(64);
        let mut miss_cache = PieceMissCache::new();
        for piece in pieces {
            let bs = piece.as_bytes();
            let h = fx_hash_bytes(bs);
            // Fast path 1: whole piece directly in raw-byte vocab (>85% of pieces)
            if let Some(id) = self.raw_vocab.get_hashed(bs, h) {
                out.push(id as i64);
                continue;
            }
            // Fast path 2: repeated multi-token piece in per-worker miss cache
            if let Some(cached) = miss_cache.get(bs, h) {
                for &id in cached {
                    out.push(id as i64);
                }
                continue;
            }
            syms.clear();
            for &b in bs {
                syms.push(self.byte_to_tok[b as usize]);
            }
            while syms.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                let mut best_id = 0u32;
                for k in 0..syms.len() - 1 {
                    if let Some((rank, mid)) = self.merges_flat.get(syms[k], syms[k + 1]) {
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
            miss_cache.insert(bs, h, &syms);
            for &id in &syms {
                out.push(id as i64);
            }
        }
    }

    /// Encode plain text literally (never interprets special tokens).
    /// Automatically splits long prompts (`>= 32 KiB`) at provably context-free boundaries
    /// and encodes chunks in parallel across host cores via `rayon`.
    pub fn encode_literal(&self, text: &str, out: &mut Vec<i64>) {
        if text.is_empty() {
            return;
        }
        const PAR_MIN_BYTES: usize = 32 * 1024;
        if text.len() >= PAR_MIN_BYTES {
            // Cap parallel chunks at 8 so concurrent HTTP tokenizations do not saturate all cores
            // shared with co-located `ds41-serve` RDMA/engram threads.
            let n_threads = rayon::current_num_threads().clamp(1, 8);
            if n_threads > 1 {
                let target_chunk = (text.len() / n_threads).max(16 * 1024);
                let mut chunks: Vec<&str> = Vec::with_capacity(n_threads + 1);
                let mut start = 0usize;
                while start + target_chunk < text.len() {
                    let want = start + target_chunk;
                    let limit = (want + target_chunk / 2).min(text.len());
                    if let Some(split) = find_safe_split(text, want, limit) {
                        chunks.push(&text[start..split]);
                        start = split;
                    } else {
                        break;
                    }
                }
                if !chunks.is_empty() {
                    chunks.push(&text[start..]);
                    let encoded: Vec<Vec<i64>> = chunks
                        .par_iter()
                        .map(|&ch| {
                            let mut local = Vec::with_capacity(ch.len() / 3 + 16);
                            self.encode_chunk_serial(ch, &mut local);
                            local
                        })
                        .collect();
                    let total: usize = encoded.iter().map(|v| v.len()).sum();
                    out.reserve(total);
                    for v in encoded {
                        out.extend_from_slice(&v);
                    }
                    return;
                }
            }
        }
        self.encode_chunk_serial(text, out);
    }

    /// Scalar reference encoder retained under `#[cfg(test)]` for exact parity verification.
    #[cfg(test)]
    pub(crate) fn encode_literal_ref(&self, text: &str, out: &mut Vec<i64>) {
        if text.is_empty() {
            return;
        }
        let mut pieces: Vec<&str> = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut seg_start = 0usize;
        while i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch.is_numeric() {
                if i > seg_start {
                    stage3_utf8(&text[seg_start..i], &mut pieces);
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
                pieces.push(&text[d_start..i]);
                seg_start = i;
            } else if is_cjk(ch) {
                if i > seg_start {
                    stage3_utf8(&text[seg_start..i], &mut pieces);
                }
                let c_start = i;
                while i < bytes.len() {
                    let c2 = text[i..].chars().next().unwrap();
                    if !is_cjk(c2) {
                        break;
                    }
                    i += c2.len_utf8();
                }
                pieces.push(&text[c_start..i]);
                seg_start = i;
            } else {
                i += clen;
            }
        }
        if seg_start < bytes.len() {
            stage3_utf8(&text[seg_start..], &mut pieces);
        }
        let mut syms: Vec<u32> = Vec::with_capacity(64);
        let mut key_buf = String::with_capacity(64);
        for piece in pieces {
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

    pub(super) fn decoder_len(&self) -> usize { self.id_to_bytes.len() }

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
#[derive(Clone, Default)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn stage3_ascii_matches_utf8_on_all_ascii_edge_cases() {
        let mut all_ascii = String::new();
        for b in 0u8..=127u8 {
            if !b.is_ascii_digit() {
                all_ascii.push(b as char);
            }
        }
        let cases = [
            all_ascii.as_str(),
            "   hello   world\n   \n\r\nfoo.bar!baz  ,  x\x0by\x0cz\t\t\nend",
            "fn main() { let x = a + b; println!(\"hi\"); }\n\n   // comment\n   if a < b {}\n",
            "    ",
            "\n\n   \n   foo",
            "a,b.c:d;e!f?g\r\nh",
        ];
        for s in cases {
            let mut a = Vec::new();
            let mut u = Vec::new();
            stage3_ascii(s, &mut a);
            stage3_utf8(s, &mut u);
            assert_eq!(a, u, "stage3_ascii diverged on {:?}", s);
        }
    }

    #[test]
    fn fast_bpe_parallel_and_minified_json_exact_parity_with_scalar_ref() {
        let env_p = std::env::var("DS41_CKPT").ok().map(|d| PathBuf::from(d).join("tokenizer.json"));
        let p = env_p
            .into_iter()
            .chain([PathBuf::from("/models/DeepSeek-V4.1-Flash-1214/tokenizer.json")])
            .find(|p| p.exists());
        let Some(p) = p else { return; };
        let t_load = std::time::Instant::now();
        let tk = BpeTokenizer::from_file(&p).expect("load tokenizer");
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // 1) Mixed code + CJK + digits + punctuation (>350 KiB -> parallel newline chunking)
        let code_unit = "fn solve(n: usize) -> Vec<u64> {\n    // 中文注释：测试 2026年12月25日 1234567890 与标点\n    \n    let s = \"hello   world\\t\\n   \\n!@#$%^&*()_+-=[]{}|;':\\\",.<>?/`~\";\n    vec![n as u64, 42, 99999]\n}\n";
        let code_big = code_unit.repeat(2000);
        // 2) Single-line minified JSON (>350 KiB with ZERO newlines -> exercises digit-boundary parallel split)
        let json_unit = "{\"id\":1234567,\"role\":\"assistant\",\"content\":\"hello world 42\",\"scores\":[0.123,987654,1],\"zh\":\"中文内容测试\"},";
        let json_big = json_unit.repeat(3200);
        // 3) Mixed Unicode (Cyrillic, Greek, accented Latin, Emoji, Arabic-Indic digits)
        let uni_unit = "Café naïve résumé Ελληνικά Кириллица 🚀✨ ١٢٣٤٥ 12345日本語テスト\n";
        let uni_big = uni_unit.repeat(1000);
        // 4) Non-repetitive real repo source + Chinese docs (when run inside engine-rs/)
        let mut real_corpus = String::new();
        for rel in ["src/ds41/model.rs", "src/ds41/serve.rs", "../docs/ds41.zh-CN.md", "../docs/ds41.md"] {
            if let Ok(s) = std::fs::read_to_string(rel) {
                real_corpus.push_str(&s);
                real_corpus.push('\n');
            }
        }
        let real_serial: String = real_corpus.chars().take(12_000).collect();

        let mut cases: Vec<(&str, &str)> = vec![
            ("code+cjk", &code_big),
            ("minified-json", &json_big),
            ("unicode", &uni_big),
        ];
        if !real_serial.is_empty() {
            cases.push(("real-serial-12K", &real_serial));
            cases.push(("real-repo-corpus", &real_corpus));
        }

        eprintln!("[bpe-bench] from_file={load_ms:.1}ms");
        for (label, text) in cases {
            let mut fast = Vec::new();
            let mut orig = Vec::new();
            let t0 = std::time::Instant::now();
            tk.encode_literal(text, &mut fast);
            let dt_fast = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            tk.encode_literal_ref(text, &mut orig);
            let dt_orig = t1.elapsed().as_secs_f64();
            assert_eq!(fast, orig, "fast BPE diverged from scalar ref on {label}");
            let mb = text.len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[bpe-bench] {label} ({:.2} MiB, {} toks): ref={:.1}ms ({:.1} MB/s) -> fast={:.1}ms ({:.1} MB/s, {:.1}x)",
                mb,
                fast.len(),
                dt_orig * 1e3,
                mb / dt_orig,
                dt_fast * 1e3,
                mb / dt_fast,
                dt_orig / dt_fast.max(1e-9),
            );
        }
    }
}
