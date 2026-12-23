//! Pure-Rust DeepSeek-V4.1 multimodal image frontend (mirrors `serve/mm.py` + `serve/mm_ds41.py`).
//!
//! Decodes images in-process (PNG/JPEG/WebP/GIF/BMP/TIFF/ICO/QOI via `image`), plans the exact
//! DeepSeek-V4.1 ViT grid (patch 14, 3x3 downsample, max 1024 tokens, min 295,936 px), bicubic
//! resizes + centers onto a gray (127, 127, 127) RGB8 canvas stored in `/dev/shm`, and expands
//! `<｜deepseek_image｜>` placeholders into deterministic splitmix64 salted IDs in `[MM_BASE, MM_TOP)`.
//!
//! Strict error contract: unsupported media (video, audio, unknown part types) or corrupt/oversized
//! images return explicit HTTP 4xx errors so the caller/agent can handle or transcode them cleanly.

use crate::mm_canvas::{MM_BASE, MM_TOP};
use image::imageops::FilterType;
use image::{ImageReader, Limits};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PATCH: usize = 14;
pub const RATIO: usize = 3;
pub const MAX_TOKENS: usize = 1024;
pub const MIN_PIXELS: usize = 295_936;
pub const MAX_IMAGE_PIXELS: u64 = 256_000_000;
const CANVAS_VERSION: &[u8] = b"ds41-mm-canvas-v1";

#[derive(Clone, Debug)]
pub struct MediaError {
    pub status: u16,
    pub message: String,
}

impl MediaError {
    pub fn new(status: u16, msg: impl Into<String>) -> Self {
        Self { status, message: msg.into() }
    }
    pub fn into_pair(self) -> (u16, String) {
        (self.status, self.message)
    }
}

#[derive(Clone, Debug)]
pub struct MediaPolicy {
    pub timeout_secs: u64,
    pub image_max_bytes: usize,
    pub local_root: Option<PathBuf>,
    pub deny_private: bool,
    pub allowed_domains: Vec<String>,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        Self {
            timeout_secs: 30,
            image_max_bytes: 64 << 20,
            local_root: None,
            deny_private: false,
            allowed_domains: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MediaOpts {
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    pub detail_low_tokens: usize,
}

impl Default for MediaOpts {
    fn default() -> Self {
        Self {
            min_image_tokens: 16,
            max_image_tokens: MAX_TOKENS,
            detail_low_tokens: MAX_TOKENS,
        }
    }
}

// ----------------------------------------------------------------------------- DS4.1 geometry

#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
pub fn llm_grid(best_height: usize, best_width: usize) -> (usize, usize) {
    ((best_height / PATCH).div_ceil(RATIO), (best_width / PATCH).div_ceil(RATIO))
}

pub fn solve_resize_ratio(height: usize, width: usize, max_n_token: usize) -> (usize, usize) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token.saturating_sub(2)) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = PATCH * RATIO;
    if max_w_float < 1.0 {
        return (((max_n_token.saturating_sub(2)) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, max_n_token.saturating_sub(3).max(1) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let bh = (((height as f64) * beta / (PATCH as f64)).floor() as usize).max(1) * PATCH;
    let bw = (((width as f64) * beta / (PATCH as f64)).floor() as usize).max(1) * PATCH;
    (bh, bw)
}

/// Exact port of `mm_ds41.py:plan_image_grid`: returns `(n_llm_h, n_llm_w, best_height, best_width)`.
pub fn plan_image_grid(width: usize, height: usize, max_n_token: usize) -> (usize, usize, usize, usize) {
    let (mut w, mut h) = (width.max(1), height.max(1));
    if w.saturating_mul(h) < MIN_PIXELS {
        let ratio = ((MIN_PIXELS as f64) / ((w * h) as f64)).sqrt();
        w = ((w as f64) * ratio).floor().max(1.0) as usize;
        h = ((h as f64) * ratio).floor().max(1.0) as usize;
    }
    let mut best_w = w.div_ceil(PATCH) * PATCH;
    let mut best_h = h.div_ceil(PATCH) * PATCH;
    let (mut gh, mut gw) = llm_grid(best_h, best_w);
    if num_image_tokens(gh, gw) > max_n_token {
        let (nh, nw) = solve_resize_ratio(h, w, max_n_token);
        best_h = nh;
        best_w = nw;
        let g = llm_grid(best_h, best_w);
        gh = g.0;
        gw = g.1;
    }
    (gh, gw, best_h, best_w)
}

pub fn canvas_digest(h: usize, w: usize, rgb_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(CANVAS_VERSION);
    hasher.update(b"image");
    for d in [1i64, h as i64, w as i64, 3i64] {
        hasher.update(d.to_le_bytes());
    }
    hasher.update(rgb_bytes);
    hasher.finalize().into()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Exact port of `mm.py:salted`: splitmix64 over `(digest[0..8], 1..=n)` into `[MM_BASE, MM_TOP)`.
pub fn salted_ids(dig: &[u8; 32], n: usize) -> Vec<i64> {
    let seed = u64::from_le_bytes(dig[0..8].try_into().unwrap());
    let span = (MM_TOP - MM_BASE) as u64;
    let mut out = Vec::with_capacity(n);
    for k in 1..=(n as u64) {
        let mut x = seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x = x ^ (x >> 31);
        out.push(MM_BASE + (x % span) as i64);
    }
    out
}

// ----------------------------------------------------------------------------- sniffing & decoding

fn sniff_kind(b: &[u8]) -> &'static str {
    let h = &b[..b.len().min(64)];
    let is_raster = h.starts_with(b"\x89PNG\r\n\x1a\n")
        || h.starts_with(b"\xff\xd8\xff")
        || h.starts_with(b"GIF87a")
        || h.starts_with(b"GIF89a")
        || h.starts_with(b"II*\x00")
        || h.starts_with(b"MM\x00*")
        || h.starts_with(b"\x00\x00\x01\x00")
        || h.starts_with(b"\x00\x00\x02\x00")
        || h.starts_with(b"8BPS")
        || h.starts_with(b"qoif")
        || (h.len() >= 12 && h.starts_with(b"RIFF") && &h[8..12] == b"WEBP")
        || (h.starts_with(b"BM") && b.len() >= 14 && &b[6..10] == b"\x00\x00\x00\x00");
    if is_raster {
        return "image";
    }
    if h.len() >= 12 && &h[4..8] == b"ftyp" {
        let brand = &h[8..12];
        if matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1" | b"avif" | b"avis") {
            return "image";
        }
        if matches!(brand, b"M4A " | b"M4B ") {
            return "audio";
        }
        return "video";
    }
    if h.starts_with(b"%PDF") {
        return "pdf";
    }
    let ts = b.len() > 376 && b[0] == 0x47 && b[188] == 0x47 && b[376] == 0x47;
    if h.starts_with(b"\x1aE\xdf\xa3")
        || h.starts_with(b"FLV")
        || (h.len() >= 12 && h.starts_with(b"RIFF") && &h[8..12] == b"AVI ")
        || h.starts_with(b"\x00\x00\x01\xba")
        || h.starts_with(b"\x00\x00\x01\xb3")
        || ts
    {
        return "video";
    }
    if h.starts_with(b"ID3")
        || h.starts_with(b"fLaC")
        || h.starts_with(b"OggS")
        || (h.len() >= 12 && h.starts_with(b"RIFF") && &h[8..12] == b"WAVE")
    {
        return "audio";
    }
    let head = &b[..b.len().min(512)];
    let mut start = 0;
    if head.starts_with(b"\xef\xbb\xbf") {
        start = 3;
    }
    while start < head.len() && matches!(head[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let trimmed = &head[start..];
    if !trimmed.is_empty() && !trimmed[..trimmed.len().min(64)].contains(&0) {
        let low = String::from_utf8_lossy(&b[start..b.len().min(start + 2048)]).to_ascii_lowercase();
        if low.starts_with("<svg")
            || low.starts_with("<!doctype svg")
            || (low.starts_with("<?xml") && low.contains("<svg"))
            || (low.starts_with('<') && low.contains("<svg"))
        {
            return "svg";
        }
    }
    "image"
}

/// Decode raster image bytes -> RGB8, plan DS4.1 grid, bicubic resize, and center-pad with RGB(127,127,127).
/// PR #10 decode-first contract: attempt raster decoding before classifying errors via `sniff_kind`, so
/// raster images carrying C2PA/XMP `<svg>` metadata chunks decode cleanly while SVG/PDF/audio/video fail with 415.
fn decode_and_pad_ds41(raw: &[u8], max_tokens: usize) -> Result<(usize, usize, usize, Vec<u8>), MediaError> {
    let classify_err = |fallback: String| -> MediaError {
        let kind = sniff_kind(raw);
        if matches!(kind, "svg" | "pdf" | "audio" | "video") {
            MediaError::new(415, format!("unsupported image type ({kind})"))
        } else {
            MediaError::new(415, fallback)
        }
    };
    let mut reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| classify_err(format!("cannot probe image: {e}")))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(32_768);
    limits.max_image_height = Some(32_768);
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    let (iw, ih) = reader
        .into_dimensions()
        .map_err(|e| classify_err(format!("cannot decode image header: {e}")))?;
    if iw == 0 || ih == 0 || (iw as u64).saturating_mul(ih as u64) > MAX_IMAGE_PIXELS {
        return Err(MediaError::new(415, format!("invalid or oversized image dimensions: {iw}x{ih}")));
    }

    let mut reader2 = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| classify_err(format!("cannot decode image: {e}")))?;
    reader2.limits(Limits::default());
    let dyn_img = reader2
        .decode()
        .map_err(|e| classify_err(format!("cannot decode image: {e}")))?;
    let rgb = dyn_img.to_rgb8();
    let (src_w, src_h) = (rgb.width() as usize, rgb.height() as usize);

    let (gh, gw, target_h, target_w) = plan_image_grid(src_w, src_h, max_tokens.clamp(16, MAX_TOKENS));
    let n_tokens = num_image_tokens(gh, gw);

    // Exact equivalent of PIL.ImageOps.pad(img, (target_w, target_h), color=(127, 127, 127)):
    // scale to fit inside (target_w, target_h) preserving aspect ratio, then center on RGB(127,127,127).
    let scale = (target_w as f64 / src_w as f64).min(target_h as f64 / src_h as f64);
    let new_w = ((src_w as f64 * scale).round() as usize).clamp(1, target_w);
    let new_h = ((src_h as f64 * scale).round() as usize).clamp(1, target_h);

    let resized = if new_w == src_w && new_h == src_h {
        rgb
    } else {
        image::imageops::resize(&rgb, new_w as u32, new_h as u32, FilterType::CatmullRom)
    };

    if new_w == target_w && new_h == target_h {
        return Ok((target_h, target_w, n_tokens, resized.into_raw()));
    }

    let mut canvas = vec![127u8; target_h * target_w * 3];
    let pad_x = (target_w - new_w) / 2;
    let pad_y = (target_h - new_h) / 2;
    let src_raw = resized.as_raw();
    let row_bytes = new_w * 3;
    let dst_stride = target_w * 3;
    for y in 0..new_h {
        let src_off = y * row_bytes;
        let dst_off = (pad_y + y) * dst_stride + pad_x * 3;
        canvas[dst_off..dst_off + row_bytes].copy_from_slice(&src_raw[src_off..src_off + row_bytes]);
    }
    Ok((target_h, target_w, n_tokens, canvas))
}

// ----------------------------------------------------------------------------- base64 & URL fetch

fn base64_decode(input: &str) -> Result<Vec<u8>, MediaError> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            buf[n] = 0;
            n += 1;
        } else {
            if pad > 0 {
                return Err(MediaError::new(400, "invalid base64 padding"));
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return Err(MediaError::new(400, "invalid base64 character")),
            };
            buf[n] = val;
            n += 1;
        }
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            n = 0;
            if pad > 0 {
                break;
            }
        }
    }
    if n == 2 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
    } else if n == 3 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
        out.push((buf[1] << 4) | (buf[2] >> 2));
    } else if n == 1 {
        return Err(MediaError::new(400, "truncated base64 payload"));
    }
    Ok(out)
}

fn percent_decode(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn is_refused_ip(ip: IpAddr, deny_private: bool) -> bool {
    match ip {
        IpAddr::V4(v4) => is_refused_v4(v4, deny_private),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_refused_v4(v4, deny_private);
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
                || (deny_private && (seg[0] & 0xfe00) == 0xfc00) // ULA fc00::/7
        }
    }
}

fn is_refused_v4(v4: Ipv4Addr, deny_private: bool) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_link_local()
        || v4.is_multicast()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || o[0] >= 240 // reserved 240.0.0.0/4
        || (deny_private && (v4.is_private() || (o[0] == 100 && (o[1] & 0xc0) == 64)))
}

struct ParsedUrl {
    scheme: String,
    host: String,
    port: u16,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, MediaError> {
    let (scheme, rest) = if let Some(r) = url.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = url.strip_prefix("http://") {
        ("http", r)
    } else {
        return Err(MediaError::new(400, "unsupported media URL scheme"));
    };
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or("");
    let hostport = authority.rsplit('@').next().unwrap_or("");
    if hostport.is_empty() {
        return Err(MediaError::new(400, "media URL has no host"));
    }
    let def_port = if scheme == "https" { 443 } else { 80 };
    let (host, port) = if hostport.starts_with('[') {
        let end = hostport.find(']').ok_or_else(|| MediaError::new(400, "invalid IPv6 host"))?;
        let h = &hostport[1..end];
        let p = hostport[end + 1..]
            .strip_prefix(':')
            .map(|ps| ps.parse::<u16>().map_err(|_| MediaError::new(400, "invalid port")))
            .transpose()?
            .unwrap_or(def_port);
        (h.to_string(), p)
    } else if let Some((h, ps)) = hostport.rsplit_once(':') {
        let p = ps.parse::<u16>().map_err(|_| MediaError::new(400, "invalid port"))?;
        (h.to_string(), p)
    } else {
        (hostport.to_string(), def_port)
    };
    Ok(ParsedUrl { scheme: scheme.into(), host: host.to_ascii_lowercase(), port })
}

fn validate_and_resolve_host(host: &str, port: u16, pol: &MediaPolicy) -> Result<IpAddr, MediaError> {
    if !pol.allowed_domains.is_empty() {
        let ok = pol
            .allowed_domains
            .iter()
            .any(|d| host == d.as_str() || host.ends_with(&format!(".{d}")));
        if !ok {
            return Err(MediaError::new(403, format!("media host '{host}' is not in the allowed domains")));
        }
    }
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| MediaError::new(400, format!("cannot resolve media host '{host}': {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(MediaError::new(400, format!("cannot resolve media host '{host}'")));
    }
    for a in &addrs {
        if is_refused_ip(a.ip(), pol.deny_private) {
            return Err(MediaError::new(
                403,
                format!("media host '{host}' resolves to a refused address {}", a.ip()),
            ));
        }
    }
    Ok(addrs[0].ip())
}

fn fetch_http_bytes(url: &str, pol: &MediaPolicy, max_bytes: usize) -> Result<Vec<u8>, MediaError> {
    let mut cur_url = url.to_string();
    for _hop in 0..5 {
        let parsed = parse_http_url(&cur_url)?;
        let resolved_ip = validate_and_resolve_host(&parsed.host, parsed.port, pol)?;
        let resolve_arg = match resolved_ip {
            IpAddr::V4(v4) => format!("{}:{}:{v4}", parsed.host, parsed.port),
            IpAddr::V6(v6) => format!("{}:{}:[{v6}]", parsed.host, parsed.port),
        };
        // Fetch via curl with pinned DNS resolution (--resolve) and zero auto-redirects so every hop is SSRF-checked.
        let out = Command::new("curl")
            .args([
                "-sS",
                "--max-redirs",
                "0",
                "--proto",
                "=http,https",
                "--max-time",
                &pol.timeout_secs.to_string(),
                "--max-filesize",
                &max_bytes.to_string(),
                "--resolve",
                &resolve_arg,
                "-A",
                "spark-engine/1.0",
                "-D",
                "-",
                "--",
                &cur_url,
            ])
            .output()
            .map_err(|e| MediaError::new(503, format!("failed to spawn curl for media fetch: {e}")))?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("Maximum file size exceeded") {
                return Err(MediaError::new(413, format!("media larger than {max_bytes} bytes")));
            }
            return Err(MediaError::new(
                400,
                format!("cannot fetch media {}: {}", &cur_url[..cur_url.len().min(200)], stderr.trim()),
            ));
        }
        // Split headers and body (\r\n\r\n or \n\n)
        let raw = out.stdout;
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| (p, p + 4))
            .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|p| (p, p + 2)));
        let (hdr_bytes, body_start) = match split {
            Some((hp, bs)) => (&raw[..hp], bs),
            None => return Err(MediaError::new(400, "malformed HTTP response while fetching media")),
        };
        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        let status_code = hdr_str
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            let loc = hdr_str
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("location").then(|| v.trim().to_string())
                })
                .ok_or_else(|| MediaError::new(400, "media redirect without Location header"))?;
            cur_url = if loc.starts_with("http://") || loc.starts_with("https://") {
                loc
            } else if loc.starts_with('/') {
                format!("{}://{}:{}{}", parsed.scheme, parsed.host, parsed.port, loc)
            } else {
                return Err(MediaError::new(400, format!("unsupported media redirect: {loc}")));
            };
            continue;
        }
        if !(200..300).contains(&status_code) {
            return Err(MediaError::new(400, format!("media fetch returned HTTP {status_code}")));
        }
        let body = raw[body_start..].to_vec();
        if body.len() > max_bytes {
            return Err(MediaError::new(413, format!("media larger than {max_bytes} bytes")));
        }
        return Ok(body);
    }
    Err(MediaError::new(400, "too many redirects while fetching media"))
}

pub fn fetch_media_bytes(src: &str, pol: &MediaPolicy, max_bytes: usize) -> Result<Vec<u8>, MediaError> {
    let s = src.trim();
    if s.is_empty() {
        return Err(MediaError::new(400, "media source must be a non-empty string"));
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let (head, data) = rest
            .split_once(',')
            .ok_or_else(|| MediaError::new(400, "bad data URL: missing comma"))?;
        let bytes = if head.contains(";base64") {
            base64_decode(data)?
        } else {
            percent_decode(data)
        };
        if bytes.len() > max_bytes {
            return Err(MediaError::new(413, format!("media larger than {max_bytes} bytes")));
        }
        return Ok(bytes);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return fetch_http_bytes(s, pol, max_bytes);
    }
    let is_file_uri = s.starts_with("file://");
    let is_local_path = is_file_uri
        || (!s.contains("://") && s.starts_with('/') && s.len() < 4096 && pol.local_root.is_some() && Path::new(s).is_file());
    if is_local_path {
        let root = pol
            .local_root
            .as_ref()
            .ok_or_else(|| MediaError::new(403, "local media paths are disabled (--allowed-local-media-path)"))?;
        let path_str = if let Some(p) = s.strip_prefix("file://") {
            let dec = percent_decode(p);
            String::from_utf8(dec).map_err(|_| MediaError::new(400, "invalid UTF-8 in file:// path"))?
        } else {
            s.to_string()
        };
        let real = std::fs::canonicalize(&path_str)
            .map_err(|e| MediaError::new(400, format!("cannot access media path '{path_str}': {e}")))?;
        let real_root = std::fs::canonicalize(root)
            .map_err(|e| MediaError::new(503, format!("invalid allowed-local-media-path: {e}")))?;
        if !real.starts_with(&real_root) {
            return Err(MediaError::new(403, format!("media path '{path_str}' is outside --allowed-local-media-path")));
        }
        let meta = std::fs::metadata(&real)
            .map_err(|e| MediaError::new(400, format!("cannot stat media path: {e}")))?;
        if !meta.is_file() {
            return Err(MediaError::new(400, format!("media path '{path_str}' is not a regular file")));
        }
        if meta.len() as usize > max_bytes {
            return Err(MediaError::new(413, format!("media larger than {max_bytes} bytes")));
        }
        return std::fs::read(&real).map_err(|e| MediaError::new(400, format!("cannot read media path: {e}")));
    }
    if let Some((scheme, _)) = s.split_once("://") {
        if !scheme.is_empty() {
            return Err(MediaError::new(400, format!("unsupported media URL scheme '{scheme}'")));
        }
    }
    // Bare base64
    let bytes = base64_decode(s)?;
    if bytes.is_empty() {
        return Err(MediaError::new(400, "empty media"));
    }
    if bytes.len() > max_bytes {
        return Err(MediaError::new(413, format!("media larger than {max_bytes} bytes")));
    }
    Ok(bytes)
}

// ----------------------------------------------------------------------------- /dev/shm canvas store

#[derive(Clone, Debug)]
pub struct CanvasItem {
    pub path: PathBuf,
    pub height: usize,
    pub width: usize,
    pub n_tokens: usize,
    pub digest: [u8; 32],
    pub hex: String,
}

struct StoredFile {
    item: Arc<CanvasItem>,
    nbytes: usize,
    refs: usize,
    last_used: Instant,
    released: bool,
}

struct StoreInner {
    by_key: HashMap<String, String>,
    files: HashMap<String, StoredFile>,
}

pub struct CanvasStore {
    dir: PathBuf,
    cap_bytes: usize,
    inner: Mutex<StoreInner>,
}

impl CanvasStore {
    pub fn new(dir: PathBuf, cap_bytes: usize) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let _ = std::fs::remove_file(ent.path());
            }
        }
        Self {
            dir,
            cap_bytes,
            inner: Mutex::new(StoreInner {
                by_key: HashMap::new(),
                files: HashMap::new(),
            }),
        }
    }

    pub fn lookup(&self, key: &str) -> Option<Arc<CanvasItem>> {
        let mut g = self.inner.lock().unwrap();
        let hx = g.by_key.get(key)?.clone();
        let f = g.files.get_mut(&hx)?;
        f.last_used = Instant::now();
        Some(f.item.clone())
    }

    pub fn put(&self, key: String, h: usize, w: usize, n_tokens: usize, canvas_bytes: &[u8]) -> Result<Arc<CanvasItem>, MediaError> {
        let dig = canvas_digest(h, w, canvas_bytes);
        let hx = hex_encode(&dig);
        {
            let mut g = self.inner.lock().unwrap();
            if let Some(f) = g.files.get_mut(&hx) {
                f.last_used = Instant::now();
                let item = f.item.clone();
                g.by_key.insert(key, hx);
                return Ok(item);
            }
        }
        let path = self.dir.join(format!("{hx}.u8"));
        let tid = format!("{:?}", std::thread::current().id())
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect::<String>();
        let tmp = self.dir.join(format!("{hx}.u8.{tid}.tmp"));
        if let Err(e) = std::fs::write(&tmp, canvas_bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(MediaError::new(503, format!("cannot store media canvas: {e}")));
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(MediaError::new(503, format!("cannot commit media canvas: {e}")));
        }
        let item = Arc::new(CanvasItem {
            path,
            height: h,
            width: w,
            n_tokens,
            digest: dig,
            hex: hx.clone(),
        });
        let mut g = self.inner.lock().unwrap();
        if let Some(f) = g.files.get_mut(&hx) {
            f.last_used = Instant::now();
            let existing = f.item.clone();
            g.by_key.insert(key, hx);
            return Ok(existing);
        }
        g.files.insert(
            hx.clone(),
            StoredFile {
                item: item.clone(),
                nbytes: canvas_bytes.len(),
                refs: 0,
                last_used: Instant::now(),
                released: false,
            },
        );
        g.by_key.insert(key, hx);
        self.evict_locked(&mut g);
        Ok(item)
    }

    pub fn acquire(self: &Arc<Self>, items: Vec<Arc<CanvasItem>>) -> Result<CanvasGuard, MediaError> {
        let mut g = self.inner.lock().unwrap();
        for it in &items {
            if !g.files.contains_key(&it.hex) {
                return Err(MediaError::new(503, "media canvas evicted before execution; please retry"));
            }
        }
        for it in &items {
            if let Some(f) = g.files.get_mut(&it.hex) {
                f.refs += 1;
                f.last_used = Instant::now();
            }
        }
        Ok(CanvasGuard { store: self.clone(), items })
    }

    fn release(&self, items: &[Arc<CanvasItem>]) {
        let mut g = self.inner.lock().unwrap();
        let now = Instant::now();
        for it in items {
            if let Some(f) = g.files.get_mut(&it.hex) {
                f.refs = f.refs.saturating_sub(1);
                f.last_used = now;
                f.released = true;
            }
        }
        self.evict_locked(&mut g);
    }

    fn evict_locked(&self, g: &mut StoreInner) {
        let mut total: usize = g.files.values().map(|f| f.nbytes).sum();
        if total <= self.cap_bytes {
            return;
        }
        let now = Instant::now();
        let grace = Duration::from_secs(300);
        let hard_cap = (self.cap_bytes * 2).max(self.cap_bytes + (64 << 20));

        let mut order: Vec<(String, Instant)> = g.files.iter().map(|(k, v)| (k.clone(), v.last_used)).collect();
        order.sort_by_key(|(_, t)| *t);

        for (hx, _) in &order {
            if total <= self.cap_bytes {
                return;
            }
            let can_drop = g.files.get(hx).is_some_and(|f| {
                f.refs == 0 && (f.released || now.saturating_duration_since(f.last_used) >= grace)
            });
            if can_drop {
                if let Some(f) = g.files.remove(hx) {
                    let _ = std::fs::remove_file(&f.item.path);
                    total = total.saturating_sub(f.nbytes);
                    g.by_key.retain(|_, v| v != hx);
                }
            }
        }
        if total > hard_cap {
            for (hx, _) in &order {
                if total <= hard_cap {
                    break;
                }
                let can_drop = g.files.get(hx).is_some_and(|f| f.refs == 0);
                if can_drop {
                    if let Some(f) = g.files.remove(hx) {
                        let _ = std::fs::remove_file(&f.item.path);
                        total = total.saturating_sub(f.nbytes);
                        g.by_key.retain(|_, v| v != hx);
                    }
                }
            }
        }
    }
}

pub struct CanvasGuard {
    store: Arc<CanvasStore>,
    items: Vec<Arc<CanvasItem>>,
}

impl Drop for CanvasGuard {
    fn drop(&mut self) {
        if !self.items.is_empty() {
            self.store.release(&self.items);
        }
    }
}

// ----------------------------------------------------------------------------- request helpers

pub struct MediaLoader {
    pub store: Arc<CanvasStore>,
    pub policy: MediaPolicy,
    pub opts: MediaOpts,
}

impl MediaLoader {
    pub fn new(canvas_dir: PathBuf, cap_mb: usize, policy: MediaPolicy, opts: MediaOpts) -> Self {
        Self {
            store: Arc::new(CanvasStore::new(canvas_dir, cap_mb << 20)),
            policy,
            opts,
        }
    }

    pub fn load_image_part(&self, part: &Value, req_mm_kwargs: Option<&Value>) -> Result<Arc<CanvasItem>, MediaError> {
        let src = extract_image_source(part)?;
        let detail = part
            .get("image_url")
            .and_then(|v| v.as_object())
            .and_then(|o| o.get("detail"))
            .or_else(|| part.get("detail"))
            .and_then(|v| v.as_str());

        let def_max = if detail == Some("low") {
            self.opts.detail_low_tokens
        } else {
            self.opts.max_image_tokens
        };
        let mx = parse_tok_opt(part, req_mm_kwargs, "max_image_tokens", "max_pixels", def_max)?
            .min(self.opts.max_image_tokens)
            .max(16);
        let mn = parse_tok_opt(part, req_mm_kwargs, "min_image_tokens", "min_pixels", self.opts.min_image_tokens)?
            .clamp(1, mx);

        let raw = fetch_media_bytes(&src, &self.policy, self.policy.image_max_bytes)?;
        let raw_hash = hex_encode(&Sha256::digest(&raw));
        let key = format!("{raw_hash}:i:{mn}:{mx}");
        if let Some(cached) = self.store.lookup(&key) {
            return Ok(cached);
        }
        let (h, w, n_tokens, canvas) = decode_and_pad_ds41(&raw, mx)?;
        self.store.put(key, h, w, n_tokens, &canvas)
    }

    pub fn load_images(&self, parts: &[Value], req_mm_kwargs: Option<&Value>) -> Result<(Vec<Arc<CanvasItem>>, f64), MediaError> {
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(parts.len());
        for p in parts {
            out.push(self.load_image_part(p, req_mm_kwargs)?);
        }
        Ok((out, t0.elapsed().as_secs_f64() * 1e3))
    }
}

pub fn part_kind(part: &Value) -> Option<&'static str> {
    match part.get("type").and_then(|v| v.as_str())? {
        "image_url" | "image" | "input_image" => Some("image"),
        "video_url" | "video" | "input_video" => Some("video"),
        "audio" | "audio_url" | "input_audio" => Some("audio"),
        _ => None,
    }
}

fn extract_image_source(part: &Value) -> Result<String, MediaError> {
    let t = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    for k in [t, "image_url", "image", "input_image"] {
        if let Some(v) = part.get(k) {
            if let Some(s) = v.as_str() {
                if !s.is_empty() {
                    return Ok(s.to_string());
                }
            } else if let Some(obj) = v.as_object() {
                for sk in ["url", "data", "image"] {
                    if let Some(s) = obj.get(sk).and_then(|x| x.as_str()) {
                        if !s.is_empty() {
                            return Ok(s.to_string());
                        }
                    }
                }
            }
        }
    }
    if let Some(src) = part.get("source").and_then(|v| v.as_object()) {
        if src.get("type").and_then(|v| v.as_str()) == Some("base64") {
            if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                let mt = src.get("media_type").and_then(|v| v.as_str()).unwrap_or("application/octet-stream");
                return Ok(format!("data:{mt};base64,{data}"));
            }
        }
        if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
            if !u.is_empty() {
                return Ok(u.to_string());
            }
        }
    }
    for k in ["url", "data"] {
        if let Some(s) = part.get(k).and_then(|v| v.as_str()) {
            if !s.is_empty() {
                return Ok(s.to_string());
            }
        }
    }
    Err(MediaError::new(400, format!("content part of type '{t}' has no image source")))
}

fn parse_tok_opt(
    part: &Value,
    req_kw: Option<&Value>,
    tok_key: &str,
    px_key: &str,
    default: usize,
) -> Result<usize, MediaError> {
    for src in [Some(part), req_kw] {
        let Some(obj) = src else { continue };
        if let Some(v) = obj.get(tok_key).filter(|x| !x.is_null()) {
            let n = v
                .as_u64()
                .ok_or_else(|| MediaError::new(400, format!("invalid numeric media option for {tok_key}")))?;
            return Ok(n as usize);
        }
        if let Some(v) = obj.get(px_key).filter(|x| !x.is_null()) {
            let n = v
                .as_u64()
                .ok_or_else(|| MediaError::new(400, format!("invalid numeric media option for {px_key}")))?;
            return Ok(((n as usize) / (28 * 28)).max(1));
        }
    }
    Ok(default)
}

/// Build the `"mm"` JSON array expected by `ds41-serve` (`crate::mm_canvas::parse_items`).
pub fn build_engine_mm_json(items: &[(Arc<CanvasItem>, usize)]) -> Vec<Value> {
    items
        .iter()
        .map(|(it, pos)| {
            json!({
                "path": it.path.to_string_lossy(),
                "frames": 1,
                "height": it.height,
                "width": it.width,
                "segments": [[*pos, it.n_tokens, 0]],
            })
        })
        .collect()
}
