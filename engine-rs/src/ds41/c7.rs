//! Lossless local coding for DS41 FP8 GEMVs and window replays. No global pointer
//! registration. The model owns both tensors for the lifetime of captured graphs.
use super::{rs_current_stream, HcJobC, GEMV_JOBS, SIDE_HOLD};
use crate::rtorch::{Kind, Tensor};
use std::ffi::c_void;

extern "C" {
    fn ds41_c7_bytes(n: i32, k: i32, warp: i32) -> i32;
    fn ds41_c7_pack(
        w: *const c_void,
        data: *mut c_void,
        tmp: *mut c_void,
        spill: *mut c_void,
        status: *mut c_void,
        n: i32,
        k: i32,
        warp: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ds41_c7_expand(
        data: *const c_void,
        spill: *const c_void,
        dst: *mut c_void,
        n: i32,
        k: i32,
        warp: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ds41_c7_replay_eligible(m: i32, n: i32, k: i32, layout: i32) -> i32;
    fn ds41_c7_replay(
        q: *const c_void,
        s: *const c_void,
        data: *const c_void,
        spill: *const c_void,
        ws: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        layout: i32,
        b16: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ds41_c7_replay_grouped(
        x: *const c_void,
        data: *const c_void,
        spill: *const c_void,
        ws: *const c_void,
        q: *mut c_void,
        s: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        layout: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ds41_c7_gemv(
        q: *const c_void,
        s: *const c_void,
        data: *const c_void,
        spill: *const c_void,
        ws: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        xs: i32,
        rpg: i32,
        b16: i32,
        job: *const HcJobC,
        warp: i32,
        neighbor: i32,
        stream: *mut c_void,
    ) -> i32;
}

// The Q/KV projection uses local 32-channel blocks. For the output
// projection use adjacent CTAs only when it would take two launches.
// Keep the original path for grouped, short and non-interleaved calls.
fn neighbor_geometry(m: i64, n: i64, k: i64, rpg: i64, layout: i32) -> bool {
    if layout != 5 || rpg != 0 || !(17..=64).contains(&m) {
        return false;
    }
    match (n, k) {
        // At 608 outputs a single 32-row tile beats two 16-row tiles.
        (896, 5120) => true,
        (608, 5120) => m > 32,
        (5120, 2048 | 3072 | 4096) => m > 32,
        _ => false,
    }
}

pub struct C7Weight {
    data: Tensor,
    spill: Tensor,
    layout: i32,
    pub n: i64,
    pub k: i64,
}
// Matches C7Plan::pairs on the shapes accepted by ds41_c7_bytes.
fn quad_tiles(k: i64) -> i64 {
    match k {
        768 => 4,
        0..=2047 => 8,
        _ => k / 128,
    }
}

impl C7Weight {
    // 0 = lane, 1 = warp, 2 = warp plus compressed 192-column slices.
    // Layout 3 stores four high fields per symbol, also for 192-wide tiles.
    pub fn encode(w: &Tensor, warp: bool, triple: bool, quads: bool) -> Option<Self> {
        let layout = if quads && triple {
            3
        } else if triple {
            2
        } else {
            i32::from(warp)
        };
        Self::encode_layout(w, layout)
    }
    // Layout 4 uses variable-length four-bit prefixes for the high
    // fields. Keep FP8 weights lossless, including exceptional bytes.
    // Layout 5 is the same code, interleaved by K slice on wide strips.
    // The stored layout travels with every view, never inferred at read time.
    pub fn encode_n4(w: &Tensor, interleave: bool) -> Option<Self> {
        let wide = matches!(w.size().as_slice(), [_, k] if *k >= 2048);
        Self::encode_layout(w, if interleave && wide { 5 } else { 4 })
    }
    // Layout 6 keeps the wide interleave but stores only the exact
    // suffix words per tile. The encoder itself rejects other widths.
    pub fn encode_stream(w: &Tensor) -> Option<Self> {
        Self::encode_layout(w, 6)
    }
    fn encode_layout(w: &Tensor, layout: i32) -> Option<Self> {
        if w.dim() != 2 || w.kind() != Kind::Uint8 || !w.is_contiguous() || !w.device().is_cuda() {
            return None;
        }
        let (n, k) = (w.size()[0], w.size()[1]);
        if n <= 0 || k <= 0 || n > i32::MAX as i64 || k > i32::MAX as i64 {
            return None;
        }
        let bytes = unsafe { ds41_c7_bytes(n as i32, k as i32, layout) };
        if bytes <= 0 {
            return None;
        }
        let dev = w.device();
        let data = Tensor::empty([bytes as i64], (Kind::Uint8, dev));
        // A small operand has one tile for each contiguous K slice.
        // Room for all literals, one ballot and one prefix word per tile.
        // N4 can need 36 or 24 extra nibbles per lane (192 or 128 columns).
        let (words, tiles) = if layout >= 3 {
            let words = match (layout, k < 2048) {
                (4, true) => 146,
                (4..=6, false) => 98,
                (_, true) => 98,
                (_, false) => 66,
            };
            (words, (n / 8) * quad_tiles(k))
        } else {
            (34, n * k / 1024)
        };
        let tmp = Tensor::empty([words * tiles], (Kind::Int, dev));
        // Triple tags reserve 14 bits for a pair of full correction masks.
        // Small valid k has 4 or 8 slices and is always below 2048.
        let cap = if layout == 2 && k < 2048 {
            32768_i64
        } else if layout != 0 {
            1_i64 << 20
        } else {
            32767
        };
        let masks = Tensor::empty([cap], (Kind::Int, dev));
        let status = Tensor::zeros([2], (Kind::Int, dev));
        assert_eq!(
            unsafe {
                ds41_c7_pack(
                    w.data_ptr(),
                    data.data_ptr(),
                    tmp.data_ptr(),
                    masks.data_ptr(),
                    status.data_ptr(),
                    n as i32,
                    k as i32,
                    layout,
                    rs_current_stream(),
                )
            },
            0,
            "DS41 C7 pack"
        );
        let st = Vec::<i32>::try_from(&status).unwrap();
        let count = st[0] as i64;
        // No truncation: if the exact exception stream is too large, retain
        // the original operand and skip this matrix entirely.
        if !(0..=cap).contains(&count) || bytes as i64 + 4 * count >= n * k {
            if std::env::var("DS41_C7_AUDIT").as_deref() == Ok("1") {
                eprintln!(
                    "[ds41-c7] fallback {n}x{k} layout={layout} words={count} cap={cap} bytes={bytes}"
                );
            }
            return None;
        }
        assert_eq!(
            st[1], 0,
            "DS41 C7 round trip differs from {n}x{k} FP8 source"
        );
        let mut spill = Tensor::zeros([count.max(1)], (Kind::Int, dev));
        if count > 0 {
            let _ = spill.copy_(&masks.narrow(0, 0, count));
        }
        Some(Self {
            data,
            spill,
            layout,
            n,
            k,
        })
    }
    pub fn bytes(&self) -> i64 {
        (self.data.numel() + 4 * self.spill.numel()) as i64
    }
    // Each 8-row strip is independent, with a fixed pitch. Quad offsets
    // are relative to their own headers. Older layouts index the pool
    // absolutely and therefore keep its original base.
    pub fn rows(&self, start: i64, n: i64) -> Self {
        assert!(start >= 0 && n > 0 && start + n <= self.n && start % 32 == 0 && n % 32 == 0);
        assert_eq!(self.data.numel() as i64 % (self.n / 8), 0);
        let pitch = self.data.numel() as i64 / (self.n / 8);
        Self {
            data: self.data.narrow(0, start / 8 * pitch, n / 8 * pitch),
            spill: if self.layout >= 3 {
                let offset = start / 8 * quad_tiles(self.k);
                self.spill
                    .narrow(0, offset, self.spill.numel() as i64 - offset)
            } else {
                self.spill.shallow_clone()
            },
            layout: self.layout,
            n,
            k: self.k,
        }
    }
    /// Decode an entire N4 matrix into consecutive columns of one larger
    /// FP8 matrix. Callers on this stream fill every column exactly once.
    pub fn expand_columns(&self, dst: &Tensor, start: i64) {
        extern "C" {
            fn ds41_c7_expand_columns(
                data: *const c_void,
                spill: *const c_void,
                dst: *mut c_void,
                n: i32,
                k: i32,
                layout: i32,
                start: i32,
                stride: i32,
                stream: *mut c_void,
            ) -> i32;
        }
        let size = dst.size();
        assert!(
            self.k >= 2048
                && matches!(self.layout, 4..=6)
                && dst.kind() == Kind::Uint8
                && dst.device() == self.data.device()
                && dst.is_contiguous()
                && size.len() == 2
                && size[0] == self.n
                && start >= 0
                && start % 128 == 0
                && start <= size[1] - self.k
                && dst.numel() <= i32::MAX as usize
        );
        assert_eq!(
            unsafe {
                ds41_c7_expand_columns(
                    self.data.data_ptr(),
                    self.spill.data_ptr(),
                    dst.data_ptr(),
                    self.n as i32,
                    self.k as i32,
                    self.layout,
                    start as i32,
                    size[1] as i32,
                    rs_current_stream(),
                )
            },
            0,
            "DS41 C7 column expansion"
        );
    }
    pub fn expand(&self) -> Tensor {
        let w = Tensor::empty([self.n, self.k], (Kind::Uint8, self.data.device()));
        assert_eq!(
            unsafe {
                ds41_c7_expand(
                    self.data.data_ptr(),
                    self.spill.data_ptr(),
                    w.data_ptr(),
                    self.n as i32,
                    self.k as i32,
                    self.layout,
                    rs_current_stream(),
                )
            },
            0,
            "DS41 C7 expand"
        );
        w
    }
    // Only callers that would otherwise expand into a full-K MX GEMM.
    // Never replace the split-K GEMV or the BF16 grouped projection.
    fn replay_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("DS41_C7_REPLAY").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        })
    }
    pub fn replay_ok(&self, m: i64) -> bool {
        (65..=128).contains(&m)
            && Self::replay_mode() != 0
            && unsafe {
                ds41_c7_replay_eligible(m as i32, self.n as i32, self.k as i32, self.layout) == 1
            }
    }
    // A contiguous view can still start at an unaligned address.
    fn aligned(a: &Tensor, align: usize) -> Tensor {
        let t = a.contiguous();
        if t.data_ptr() as usize % align == 0 {
            t
        } else {
            t.copy()
        }
    }
    pub fn replay(&self, q: &Tensor, s: &Tensor, ws: &Tensor, b16: bool) -> Tensor {
        let m = q.size()[0];
        assert_eq!(q.size(), [m, self.k]);
        assert_eq!(s.numel() as i64, m * self.k / 32);
        assert_eq!(ws.numel() as i64, self.n * self.k / 1024);
        let operand = |a: &Tensor, align: usize| {
            assert_eq!(a.kind(), Kind::Uint8);
            assert_eq!(a.device(), self.data.device());
            Self::aligned(a, align)
        };
        let (q, s, ws) = (operand(q, 16), operand(s, 4), operand(ws, 4));
        let ty = if b16 { Kind::BFloat16 } else { Kind::Float };
        let y = Tensor::empty([m, self.n], (ty, q.device()));
        let rc = unsafe {
            ds41_c7_replay(
                q.data_ptr(),
                s.data_ptr(),
                self.data.data_ptr(),
                self.spill.data_ptr(),
                ws.data_ptr(),
                y.data_ptr(),
                m as i32,
                self.n as i32,
                self.k as i32,
                self.layout,
                b16 as i32,
                rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "DS41 C7 replay");
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| eprintln!("[ds41] C7 direct full-K replay"));
        if Self::replay_mode() == 2 && !crate::tp::graph::capturing() {
            let w = self.expand();
            let plain = if b16 {
                super::fp8_gemm_mx_q_bf16(&q, &s, &w, &ws)
            } else {
                super::fp8_gemm_mx_q(&q, &s, &w, &ws)
            };
            let bits = if b16 { Kind::Int16 } else { Kind::Int };
            assert!(
                y.view_dtype(bits).equal(&plain.view_dtype(bits)),
                "C7 replay mismatch"
            );
            eprintln!(
                "[ds41-c7-replay] {m}x{}x{} b16={b16} bytes OK",
                self.n, self.k
            );
        }
        y
    }
    // Only the non-padded fp8_mm_v2<true> branch, never the MX
    // projection or the single-row decoder.
    fn grouped_replay_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("DS41_C7_WOA_REPLAY").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        })
    }
    pub fn replay_grouped(
        &self,
        x: &Tensor,
        ws: &Tensor,
        cols: i64,
        groups: i64,
    ) -> Option<(Tensor, Tensor)> {
        let m = x.size()[0];
        if self.layout < 3
            || self.k != 4096
            || cols != 1024
            || !(2..=4).contains(&groups)
            || self.n != cols * groups
            || !(65..=128).contains(&m)
            || Self::grouped_replay_mode() == 0
        {
            return None;
        }
        let dev = self.data.device();
        assert_eq!(x.size(), [m, groups * self.k]);
        assert_eq!(x.device(), dev);
        assert_eq!(ws.device(), dev);
        assert_eq!(ws.kind(), Kind::Uint8);
        assert_eq!(ws.numel() as i64, self.n * self.k / 1024);
        let x = Self::aligned(&x.to_kind(Kind::BFloat16), 16);
        let ws = Self::aligned(ws, 4);
        let q = Tensor::empty([m, self.n], (Kind::Uint8, dev));
        let s = Tensor::empty([m, self.n / 32], (Kind::Uint8, dev));
        let rc = unsafe {
            ds41_c7_replay_grouped(
                x.data_ptr(),
                self.data.data_ptr(),
                self.spill.data_ptr(),
                ws.data_ptr(),
                q.data_ptr(),
                s.data_ptr(),
                m as i32,
                self.n as i32,
                self.k as i32,
                self.layout,
                rs_current_stream(),
            )
        };
        assert_eq!(rc, 0, "DS41 C7 grouped replay");
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| eprintln!("[ds41] C7 direct grouped BF16 replay"));
        if Self::grouped_replay_mode() == 2 && !crate::tp::graph::capturing() {
            let (a, b) = super::fp8_mm_grouped_q8(&x, &self.expand(), &ws, cols, groups);
            assert!(
                q.equal(&a) && s.equal(&b),
                "DS41 C7 grouped replay mismatch"
            );
            eprintln!("[ds41-c7-woa] {m}x{}x{} bytes OK", self.n, self.k);
        }
        Some((q, s))
    }
    pub fn mm_q(&self, q: &Tensor, s: &Tensor, ws: &Tensor, b16: bool, rpg: i64) -> Tensor {
        self.mm_q_to(q, s, ws, b16, rpg, None)
    }
    pub(in crate::ds41) fn mm_q_to(&self, q: &Tensor, s: &Tensor, ws: &Tensor, b16: bool, rpg: i64, dst: Option<&Tensor>) -> Tensor {
        let (q, s) = (q.contiguous(), s.contiguous());
        let (m, xs) = (q.size()[0], q.size()[1]);
        assert!(m > 0 && xs % 64 == 0 && s.numel() as i64 == m * xs / 32);
        assert_eq!(ws.numel() as i64, self.n * self.k / 1024);
        let kind = if b16 { Kind::BFloat16 } else { Kind::Float };
        let y = if let Some(out) = dst {
            assert!(rpg == 0 && b16 && out.kind() == kind && out.device() == q.device() && out.is_contiguous());
            assert_eq!(out.numel() as i64, m * self.n);
            out.view([m, self.n])
        } else {
            Tensor::empty([m, self.n], (kind, q.device()))
        };
        // Preserve the exact order of existing side jobs and grouped WoA.
        // Only change tile order when the entire projection has an empty queue.
        let neighbor = xs == self.k
            && neighbor_geometry(m, self.n, self.k, rpg, self.layout)
            && GEMV_JOBS.with(|queue| queue.borrow().is_empty())
            && {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("DS41_C7_NEIGHBOR").as_deref() == Ok("1"))
            };
        let mut off = 0;
        while off < m {
            let len = if neighbor { m } else { 32.min(m - off) };
            // wo_a is a grouped projection. Only normal linear projections
            // consume queued mix jobs, in the same order as fp8_gemv_mx_q.
            let job = if rpg == 0 {
                GEMV_JOBS.with(|queue| queue.borrow_mut().pop_front())
            } else {
                None
            };
            let jp = job
                .as_ref()
                .map_or(std::ptr::null(), |(j, _)| j as *const HcJobC);
            let rc = unsafe {
                ds41_c7_gemv(
                    q.narrow(0, off, len).data_ptr(),
                    s.narrow(0, off, len).data_ptr(),
                    self.data.data_ptr(),
                    self.spill.data_ptr(),
                    ws.data_ptr(),
                    y.narrow(0, off, len).data_ptr(),
                    len as i32,
                    self.n as i32,
                    self.k as i32,
                    xs as i32,
                    rpg as i32,
                    b16 as i32,
                    jp,
                    self.layout,
                    neighbor as i32,
                    rs_current_stream(),
                )
            };
            assert_eq!(rc, 0, "DS41 C7 GEMV");
            if let Some((_, ts)) = job {
                SIDE_HOLD.with(|h| {
                    if let Some(v) = h.borrow_mut().as_mut() {
                        v.extend(ts)
                    }
                });
            }
            off += len;
        }
        y
    }
}

// This diagnostic needs no checkpoint tensors. Cover every byte value
// (including signed zeros and FP8 NaNs) only in the coding test. Use finite
// operands for the GEMV reference, including >3 exceptions per lane.
pub(super) fn test() {
    use crate::rtorch::{Cuda, Device};
    let tp = crate::tp::init_from_env();
    let dev = Device::Cuda(0);
    let _guard = crate::rtorch::no_grad_guard();
    crate::rtorch::manual_seed(2912);
    let opts = (Kind::Uint8, dev);
    let n = 96i64;
    for (warp, triple, quads, n4, interleave, stream) in [
        (false, false, false, false, false, false),
        (true, false, false, false, false, false),
        (true, true, false, false, false, false),
        (true, true, true, false, false, false),
        (true, true, true, true, false, false),
        (true, true, true, true, true, false),
        (true, true, true, true, true, true),
    ] {
        if stream && std::env::var("DS41_C7_STREAM").as_deref() != Ok("1") {
            continue;
        }
        let encode = |input: &Tensor| {
            if stream && input.size()[1] == 5120 {
                C7Weight::encode_stream(input)
            } else if n4 {
                C7Weight::encode_n4(input, interleave)
            } else {
                C7Weight::encode(input, warp, triple, quads)
            }
        };
        if triple && !quads {
            // k=768 is four ternary slices, 16 lane records per matrix
            // row on average. Exercise *all* 18,473 masks of weight <=3,
            // including repeated positions, empty tags and signed bytes.
            let mut samples = vec![0x53u8; 1184 * 768];
            let mut idx = 0;
            let mut emit = |pos: &[usize]| {
                let tile = idx / 32;
                let lane = idx % 32;
                let start = (tile / 4 * 8 + lane / 4) * 768 + tile % 4 * 192 + (lane % 4) * 8;
                for &p in pos {
                    samples[start + p / 8 * 32 + p % 8] = (p as u8) | ((p & 1) as u8 * 128);
                }
                idx += 1;
            };
            emit(&[]);
            for i in 0..48 {
                emit(&[i]);
                for j in i + 1..48 {
                    emit(&[i, j]);
                    for h in j + 1..48 {
                        emit(&[i, j, h]);
                    }
                }
            }
            assert_eq!(idx, 18473);
            let w = Tensor::from_slice(&samples)
                .view([1184, 768])
                .to_device(dev);
            let c = C7Weight::encode(&w, true, true, false).unwrap();
            assert_eq!(c.spill.numel(), 1);
            assert!(c.expand().equal(&w));
            // Test exactly 16,384 side records, then one more. The latter
            // must keep the raw operand instead of truncating a tag.
            let mut boundary = vec![0xc1u8; 2080 * 768];
            boundary[..1024 * 768].fill(0);
            let encode = |a: &[u8]| {
                let w = Tensor::from_slice(a).view([2080, 768]).to_device(dev);
                let c = C7Weight::encode(&w, true, true, false)?;
                assert!(c.expand().equal(&w));
                Some(c.spill.numel())
            };
            assert_eq!(encode(&boundary), Some(32768));
            boundary[1024 * 768..1024 * 768 + 4].fill(0);
            assert_eq!(encode(&boundary), None);
        }

        let finite = |k| {
            (0..n * k)
                .map(|j| {
                    let rare = if warp {
                        (j / k < 8 && j % k < 128)
                            || (j / k >= 32 && j / k < 40 && j % k < 128)
                            || j % 83 == 0
                    } else {
                        j % 1001 < 21 || j % 23 == 0
                    };
                    let v = if rare {
                        (j * 97 + 39) % 127
                    } else {
                        if quads {
                            91 + ((j * 57 + j / 81) % 16)
                        } else if triple {
                            64 + ((j * 57 + j / 81) % 63)
                        } else {
                            58 + ((j * 57 + j / 81) % 64)
                        }
                    };
                    (v + 128 * ((j / 3) & 1)) as u8
                })
                .collect::<Vec<_>>()
        };
        let mut v = finite(4096);
        for i in 0..256 {
            v[i] = i as u8;
        }
        let w = Tensor::from_slice(&v).view([n, 4096]).to_device(dev);
        let a = encode(&w).unwrap();
        let b = encode(&w).unwrap();
        assert!(a.data.equal(&b.data) && a.spill.equal(&b.spill) && w.equal(&a.expand()));
        assert!(a.spill.numel() > 1);
        if quads {
            // Include every extension class and all eight positions. Test
            // all 4096 high tuples and an all-escaped last tile.
            let k = 4096usize;
            let mut bytes = vec![96u8; n as usize * k];
            for h in 0..4096usize {
                let lane = h / 8 % 32;
                let j = h % 8;
                let p = (h / 256) * 128 + lane / 4 * k + lane % 4 * 8 + j / 2 * 32;
                for t in 0..4 {
                    let mag =
                        (if n4 { 4 } else { 11 } + 16 * ((h >> (3 * t)) & 7) + (t + h) % 16) & 127;
                    bytes[p + j % 2 + 2 * t] = (mag + 128 * ((h + t) & 1)) as u8;
                }
            }
            for row in bytes.chunks_exact_mut(k).rev().take(8) {
                row[k - 128..].fill(0);
            }
            let w = Tensor::from_slice(&bytes)
                .view([n, k as i64])
                .to_device(dev);
            let c = encode(&w).unwrap();
            assert_eq!(
                c.layout,
                if interleave && k >= 2048 {
                    5
                } else if n4 {
                    4
                } else {
                    3
                }
            );
            assert_eq!(c.data.numel(), n as usize * k / 1024 * 896);
            assert!(c.expand().equal(&w));
            assert!(c
                .rows(32, 64)
                .rows(32, 32)
                .expand()
                .equal(&w.narrow(0, 64, 32)));
            let common = Tensor::from_slice(&vec![100u8; n as usize * k])
                .view([n, k as i64])
                .to_device(dev);
            let primary = encode(&common).unwrap();
            assert_eq!(primary.spill.numel(), n as usize * k / 1024 + 4);
            assert!(primary.expand().equal(&common));
        } else if warp {
            // Cross every modulo-8 carry, then the tile and lane limits.
            // A 32-correction tile has four legitimate wraps. The next
            // correction must spill, as must eight corrections in one lane.
            let mut input = vec![78u8; 32 * 4096];
            for tile in 0..36usize {
                let offset = (tile / 32) * 8 * 4096 + (tile % 32) * 128;
                let entries = if tile < 34 { tile } else { tile - 27 };
                for j in 0..entries {
                    let lane = if tile < 34 { j & 31 } else { 31 };
                    let i = offset + lane / 4 * 4096 + lane % 4 * 8;
                    input[i + if tile < 34 { j / 32 } else { j }] = 0;
                }
            }
            let w = Tensor::from_slice(&input).view([32, 4096]).to_device(dev);
            let x = C7Weight::encode(&w, true, triple, false).unwrap();
            assert_eq!(x.spill.numel(), 2 * 32);
            assert!(x.expand().equal(&w));
        }
        // Check both bounded exception tables and the row-alignment fallback.
        let n_over = if warp { 8224 } else { 256 };
        assert!(encode(&Tensor::zeros([n_over, 4096], opts)).is_none());
        assert!(encode(&Tensor::zeros([17, 1280], opts)).is_none());
        let check = |x: &Tensor, y: &Tensor| {
            let k = if x.kind() == Kind::Float {
                Kind::Int
            } else {
                Kind::Int16
            };
            assert!(
                x.size() == y.size()
                    && x.kind() == y.kind()
                    && x.view_dtype(k).equal(&y.view_dtype(k))
            );
        };
        if stream {
            assert!(C7Weight::encode_stream(&w).is_none());
            assert!(encode(&Tensor::zeros([2304, 5120], opts)).is_none());
            // One full-literal tile, a large patch of common tuples,
            // and all 4096 high-field combinations (all signs and lows).
            let k = 5120usize;
            let mut raw = vec![100u8; n as usize * k];
            for h in 0..4096usize {
                let lane = h / 8 % 32;
                let j = h % 8;
                let at = h / 256 * 128 + lane / 4 * k + lane % 4 * 8 + j / 2 * 32;
                for t in 0..4 {
                    let base = [8, 24, 40, 56, 72, 216, 96, 120][(h >> (3 * t)) & 7];
                    let low = (h + t) % 16;
                    let mag = ((base + low) | ((base >> 3) & 16)) & 127;
                    raw[at + j % 2 + 2 * t] = (mag | (((h + t) & 1) << 7)) as u8;
                }
            }
            for row in raw.chunks_exact_mut(k).rev().take(8) {
                row[k - 128..].fill(0);
            }
            let input = Tensor::from_slice(&raw).view([n, 5120]).to_device(dev);
            let c = encode(&input).unwrap();
            let d = encode(&input).unwrap();
            assert!(c.data.equal(&d.data) && c.spill.equal(&d.spill) && c.expand().equal(&input));
            let base = Tensor::zeros([n, 5376], opts);
            c.expand_columns(&base, 128);
            assert!(base.narrow(1, 128, 5120).equal(&input));
            for at in [0, 5248] {
                assert!(base.narrow(1, at, 128).equal(&Tensor::zeros([n, 128], opts)));
            }
            let common = Tensor::from_slice(&vec![100u8; n as usize * k])
                .view([n, 5120])
                .to_device(dev);
            let e = encode(&common).unwrap();
            assert_eq!(e.spill.numel(), n as usize * k / 1024 + 32);
            assert!(e.expand().equal(&common));
            eprintln!("[c7-stream] rank{} exact, bounded and columns OK", tp.rank);
        }
        for k in [768i64, 1152, 1280, 2048, 3072, 4096, 5120, 6144] {
            if stream && k != 5120 {
                continue;
            }
            let w = Tensor::from_slice(&finite(k)).view([n, k]).to_device(dev);
            let ws = Tensor::from_slice(
                &(0..n * k / 1024)
                    .map(|j| 116 + (j % 7) as u8)
                    .collect::<Vec<_>>(),
            )
            .view([n / 32, k / 32])
            .to_device(dev);
            let c = encode(&w).expect("C7 lossless");
            assert!(c.expand().equal(&w));
            if quads {
                assert_eq!(
                    c.layout,
                    if stream {
                        6
                    } else if interleave && k >= 2048 {
                        5
                    } else if n4 {
                        4
                    } else {
                        3
                    }
                );
                let bits = if stream { 6 } else { 7 };
                assert_eq!(c.data.numel() as i64, n * k * bits / 8);
                if k < 2048 {
                    // Fill the last 192 columns with extension codes in
                    // every lane and test a view whose headers are offset.
                    let mut v = vec![100u8; (n * k) as usize];
                    for row in v.chunks_exact_mut(k as usize).rev().take(8) {
                        row[k as usize - 192..].fill(0);
                    }
                    let z = Tensor::from_slice(&v).view([n, k]).to_device(dev);
                    let a = encode(&z).unwrap();
                    let b = encode(&z).unwrap();
                    assert_eq!(
                        a.spill.numel() as i64,
                        (n / 8) * quad_tiles(k) + if n4 { 96 + 8 } else { 96 + 4 }
                    );
                    assert!(a.data.equal(&b.data) && a.spill.equal(&b.spill));
                    assert!(a.expand().equal(&z));
                    assert!(a.rows(64, 32).expand().equal(&z.narrow(0, 64, 32)));
                    assert!(encode(&Tensor::zeros([n, k], opts)).is_none());
                }
                assert!(c
                    .rows(32, 64)
                    .rows(32, 32)
                    .expand()
                    .equal(&w.narrow(0, 64, 32)));
            }
            if quads && C7Weight::replay_mode() != 0 {
                // Offset the extension headers. Include incomplete row and
                // column tiles, all four block shapes and both epilogues.
                let cols = match k {
                    5120 => 2304,
                    6144 => 1568,
                    2048 => 2080,
                    _ => 4128,
                };
                let r = (cols + 32 + n - 1) / n;
                let large = w.repeat([r, 1]);
                let sc = ws.repeat([r, 1]).narrow(0, 1, cols / 32);
                let coded = encode(&large).unwrap().rows(32, cols);
                let raw = large.narrow(0, 32, cols);
                assert!(coded.expand().equal(&raw));
                if k == 5120 {
                    let view = coded.rows(32, 1536);
                    assert!(view.replay_ok(96));
                    assert!(!view.replay_ok(97));
                }
                for m in [64, 65, 79, 96, 97, 111, 127, 128, 129] {
                    let eligible = (65..=128).contains(&m);
                    assert_eq!(coded.replay_ok(m), eligible);
                    if !eligible {
                        continue;
                    }
                    let input =
                        || Tensor::randn([m, k], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                    let (mut q, mut s) = super::act_quant_fp8(&input());
                    for b16 in [false, true] {
                        let reference = |q: &Tensor, s: &Tensor| {
                            if b16 {
                                super::fp8_gemm_mx_q_bf16(q, s, &raw, &sc)
                            } else {
                                super::fp8_gemm_mx_q(q, s, &raw, &sc)
                            }
                        };
                        let mut out = coded.replay(&q, &s, &sc, b16);
                        check(&reference(&q, &s), &out);
                        if m == 79 {
                            let shifted = |x: &Tensor| {
                                let len = x.numel() as i64;
                                let mut v = Tensor::empty([len + 1], opts)
                                    .narrow(0, 1, len)
                                    .view(x.size().as_slice());
                                let _ = v.copy_(x);
                                v
                            };
                            let z = coded.replay(&shifted(&q), &shifted(&s), &shifted(&sc), b16);
                            check(&out, &z);
                        }
                        if m == 65 || m == 128 {
                            Cuda::synchronize(0);
                            crate::tp::graph::begin().unwrap();
                            let y = coded.replay(&q, &s, &sc, b16);
                            let _ = out.copy_(&y);
                            crate::tp::graph::end().unwrap();
                            let graph = crate::tp::graph::Owned::take();
                            for _ in 0..3 {
                                let (q1, s1) = super::act_quant_fp8(&input());
                                let _ = q.copy_(&q1);
                                let _ = s.copy_(&s1);
                                let _ = out.zero_();
                                graph.replay();
                                Cuda::synchronize(0);
                                check(&reference(&q, &s), &out);
                            }
                        }
                    }
                }
                eprintln!(
                    "[c7-panel] rank{} n={cols} k={k} n4={n4} interleave={interleave} bits and graphs OK",
                    tp.rank
                );
            }
            if quads && k == 4096 && C7Weight::grouped_replay_mode() != 0 {
                // Model-parallel groups have uneven widths. Use a nested
                // encoded view and an unaligned input starting at BF16 #1.
                let r = (4096 + 64 + n - 1) / n;
                let large = w.repeat([r, 1]);
                let scales = ws.repeat([r, 1]);
                let full = encode(&large).unwrap().rows(32, 4128);
                for groups in [2, 3, 4] {
                    let cols = groups * 1024;
                    let coded = full.rows(32, cols);
                    let raw = large.narrow(0, 64, cols);
                    let sc = scales.narrow(0, 2, cols / 32);
                    for m in [64, 65, 97, 127, 128, 129] {
                        let input = || {
                            Tensor::randn([m * groups * k + 1], (Kind::Float, dev))
                                .to_kind(Kind::BFloat16)
                                .narrow(0, 1, m * groups * k)
                                .view([m, groups * k])
                        };
                        let mut x = input();
                        let run = |a: &Tensor| coded.replay_grouped(a, &sc, 1024, groups);
                        let refq = |a: &Tensor| {
                            super::fp8_mm_grouped_q8(&a.copy(), &raw, &sc, 1024, groups)
                        };
                        let result = run(&x);
                        assert_eq!(result.is_some(), (65..=128).contains(&m));
                        let Some((mut q, mut s)) = result else {
                            continue;
                        };
                        let (a, b) = refq(&x);
                        assert!(a.equal(&q) && b.equal(&s));
                        if m == 65 || m == 128 {
                            Cuda::synchronize(0);
                            crate::tp::graph::begin().unwrap();
                            let (oq, os) = run(&x).unwrap();
                            let _ = q.copy_(&oq);
                            let _ = s.copy_(&os);
                            crate::tp::graph::end().unwrap();
                            let graph = crate::tp::graph::Owned::take();
                            for _ in 0..3 {
                                let _ = x.copy_(&input());
                                let _ = q.zero_();
                                let _ = s.zero_();
                                graph.replay();
                                Cuda::synchronize(0);
                                let (a, b) = refq(&x);
                                assert!(a.equal(&q) && b.equal(&s));
                            }
                        }
                    }
                    eprintln!(
                        "[c7-group] rank{} groups={groups} n4={n4} interleave={interleave} bytes and graphs OK",
                        tp.rank
                    );
                }
            }
            let view = c.rows(32, 32);
            assert!(view.expand().equal(&w.narrow(0, 32, 32)));
            for m in [1i64, 7, 8, 9, 16, 17, 31, 32, 33, 64] {
                let input =
                    |cols| Tensor::randn([m, cols], (Kind::Float, dev)).to_kind(Kind::BFloat16);
                let x = input(k);
                let (mut q, mut s) = super::act_quant_fp8(&x);
                for b in [false, true] {
                    let y = super::fp8_gemv_mx_q(&q, &s, &w, &ws, b);
                    check(&y, &c.mm_q(&q, &s, &ws, b, 0));
                    check(
                        &y.narrow(1, 32, 32).contiguous(),
                        &view.mm_q(&q, &s, &ws.narrow(0, 1, 1), b, 0),
                    );
                    let from_bf16 = if b {
                        super::fp8_gemv_mx_bf16(&x, &w, &ws)
                    } else {
                        super::fp8_gemv_mx(&x, &w, &ws)
                    };
                    check(&y, &from_bf16);
                }
                if k == 4096 {
                    let (gq, gs) = super::act_quant_fp8(&input(3 * k));
                    let (a, b) = super::fp8_gemv_mx_grouped_from_q8(&gq, &gs, &w, &ws, 32).unwrap();
                    let gy = c.mm_q(&gq, &gs, &ws, false, 32);
                    let (x, y) = super::f32_to_act_quant_fp8(&gy).unwrap();
                    assert!(a.equal(&x) && b.equal(&y));
                }
                if m == 17 || (stream && matches!(m, 1 | 8 | 9)) {
                    let mut out = Tensor::empty([m, n], (Kind::Float, dev));
                    Cuda::synchronize(0);
                    crate::tp::graph::begin().unwrap();
                    let y = c.mm_q(&q, &s, &ws, false, 0);
                    let _ = out.copy_(&y);
                    crate::tp::graph::end().unwrap();
                    let graph = crate::tp::graph::Owned::take();
                    for _ in 0..3 {
                        let (qq, ss) = super::act_quant_fp8(&input(k));
                        let _ = q.copy_(&qq);
                        let _ = s.copy_(&ss);
                        let _ = out.zero_();
                        graph.replay();
                        Cuda::synchronize(0);
                        check(&super::fp8_gemv_mx_q(&q, &s, &w, &ws, false), &out);
                    }
                }
            }
            eprintln!(
                "[c7] rank{} k={k} warp={warp} triple={triple} quads={quads} n4={n4} interleave={interleave} round trip, GEMV and graph bytes OK",
                tp.rank
            );
        }
    }
}

#[cfg(test)]
mod neighbor_tests {
    use super::neighbor_geometry;

    #[test]
    fn keep_grouped_and_unvalidated_calls_on_the_original_path() {
        for m in 1..=65 {
            for (n, k) in [(608, 5120), (896, 5120), (5120, 2048),
                           (5120, 3072), (5120, 4096)] {
                let lo = if n == 896 { 17 } else { 33 };
                assert_eq!(neighbor_geometry(m, n, k, 0, 5), (lo..=64).contains(&m));
                for layout in [0, 1, 2, 3, 4, 6] {
                    assert!(!neighbor_geometry(m, n, k, 0, layout));
                }
                assert!(!neighbor_geometry(m, n, k, 32, 5));
                assert!(!neighbor_geometry(m, n + 32, k, 0, 5));
                assert!(!neighbor_geometry(m, 1792, 5120, 0, 5));
            }
        }
    }
}
