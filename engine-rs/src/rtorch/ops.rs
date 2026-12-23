// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Tensor math, indexing, reduction, GEMM, softmax, topk, layer_norm, SDPA & operator overloads.

use super::tensor::numel_of;
use super::{next_rng_seed, Device, Kind, Tensor};
use std::borrow::Borrow;
use std::ffi::c_void;
use std::ops::{Add, Div, Mul, Neg, Sub};

extern "C" {
    fn rtorch_fill(dst: *mut c_void, kind: i32, fv: f64, iv: i64, is_int: i32, n: i64) -> i32;
    fn rtorch_arange(dst: *mut c_void, kind: i32, start: f64, step: f64, start_i: i64, step_i: i64, is_int: i32, n: i64) -> i32;
    fn rtorch_rng(dst: *mut c_void, kind: i32, mode: i32, seed: u64, lo: i64, hi: i64, n: i64) -> i32;
    fn rtorch_unary(src: *const c_void, dst: *mut c_void, sk: i32, dk: i32, op: i32, p0: f64, p1: f64, n: i64) -> i32;
    fn rtorch_binary(
        a: *const c_void, b: *const c_void, out: *mut c_void,
        dims: *const i64, a_str: *const i64, b_str: *const i64, ndim: i32,
        ak: i32, bk: i32, ok: i32, op: i32, n: i64,
    ) -> i32;
    fn rtorch_binary_scalar(a: *const c_void, out: *mut c_void, ak: i32, ok: i32, op: i32, sf: f64, si: i64, n: i64) -> i32;
    fn rtorch_where(
        cond: *const c_void, a: *const c_void, b: *const c_void, out: *mut c_void,
        dims: *const i64, c_str: *const i64, a_str: *const i64, b_str: *const i64, ndim: i32,
        ck: i32, ak: i32, bk: i32, ok: i32, n: i64,
    ) -> i32;
    fn rtorch_masked_fill_scalar(
        src: *const c_void, mask: *const c_void, out: *mut c_void,
        dims: *const i64, s_str: *const i64, m_str: *const i64, ndim: i32,
        kind: i32, mk: i32, fv: f64, iv: i64, is_int: i32, n: i64,
    ) -> i32;
    fn rtorch_index_select(
        src: *const c_void, idx: *const c_void, dst: *mut c_void,
        idx_kind: i32, outer: i64, src_dim: i64, idx_len: i64, inner_bytes: i64,
    ) -> i32;
    pub(crate) fn rtorch_index_copy(
        dst: *mut c_void, idx: *const c_void, src: *const c_void,
        idx_kind: i32, outer: i64, dst_dim: i64, idx_len: i64, inner_bytes: i64,
    ) -> i32;
    pub(crate) fn rtorch_index_add(
        dst: *mut c_void, idx: *const c_void, src: *const c_void,
        kind: i32, idx_kind: i32, outer: i64, dst_dim: i64, idx_len: i64, inner: i64,
    ) -> i32;
    fn rtorch_nonzero_scatter(
        flags: *const i64, pos: *const i64, out: *mut i64, dims: *const i64, ndim: i32, n: i64,
    ) -> i32;
    fn rtorch_gather(
        src: *const c_void, idx: *const c_void, dst: *mut c_void,
        kind: i32, idx_kind: i32, outer: i64, src_dim: i64, idx_dim: i64, inner: i64,
    ) -> i32;
    fn rtorch_scatter(
        dst: *mut c_void, idx: *const c_void, src: *const c_void,
        kind: i32, idx_kind: i32, outer: i64, dst_dim: i64, idx_dim: i64, inner: i64,
        is_scalar: i32, sf: f64, si: i64,
    ) -> i32;
    fn rtorch_reduce_dim(
        src: *const c_void, out_val: *mut c_void, out_idx: *mut i64,
        sk: i32, ok: i32, op: i32, outer: i64, dim_sz: i64, inner: i64,
    ) -> i32;
    fn rtorch_reduce_all(
        src: *const c_void, out_val: *mut c_void, out_idx: *mut i64,
        ws_v: *mut c_void, ws_i: *mut i64,
        sk: i32, ok: i32, op: i32, n: i64, nparts: i32,
    ) -> i32;
    fn rtorch_softmax(
        src: *const c_void, dst: *mut c_void, sk: i32, dk: i32,
        outer: i64, dim_sz: i64, inner: i64, log_mode: i32,
    ) -> i32;
    fn rtorch_layer_norm(
        x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void,
        kind: i32, outer: i64, norm_sz: i64, eps: f64,
    ) -> i32;
    fn rtorch_cumsum_blocks(src: *const c_void, dst: *mut c_void, block_sums: *mut c_void, sk: i32, dk: i32, n: i64) -> i32;
    fn rtorch_cumsum_add_offsets(dst: *mut c_void, scanned_sums: *const c_void, dk: i32, n: i64) -> i32;
    fn rtorch_cumsum_dim(src: *const c_void, dst: *mut c_void, sk: i32, dk: i32, outer: i64, dim_sz: i64, inner: i64) -> i32;
    fn rtorch_cumprod_dim(src: *const c_void, dst: *mut c_void, sk: i32, dk: i32, outer: i64, dim_sz: i64, inner: i64) -> i32;
    fn rtorch_topk_last_smallk(
        src: *const c_void, out_v: *mut c_void, out_i: *mut i64,
        kind: i32, outer: i64, dim_sz: i64, k: i64, largest: i32,
    ) -> i32;
    fn rtorch_topk_last_radix(
        src: *const c_void, out_v: *mut c_void, out_i: *mut i64,
        kind: i32, outer: i64, dim_sz: i64, k: i64, largest: i32,
    ) -> i32;
    fn rtorch_gemm_batched(
        a: *const c_void, trans_a: i32, lda: i64, stride_a: i64,
        b: *const c_void, trans_b: i32, ldb: i64, stride_b: i64,
        c: *mut c_void, ldc: i64, stride_c: i64,
        m: i64, n: i64, k: i64, batch: i64, kind: i32,
    ) -> i32;
}

#[derive(Debug, Copy, Clone)]
pub struct Scalar {
    pub f: f64,
    pub i: i64,
    pub is_int: bool,
}

impl From<f64> for Scalar { fn from(v: f64) -> Self { Self { f: v, i: v as i64, is_int: false } } }
impl From<f32> for Scalar { fn from(v: f32) -> Self { Self { f: v as f64, i: v as i64, is_int: false } } }
impl From<i64> for Scalar { fn from(v: i64) -> Self { Self { f: v as f64, i: v, is_int: true } } }
impl From<i32> for Scalar { fn from(v: i32) -> Self { Self { f: v as f64, i: v as i64, is_int: true } } }
impl From<usize> for Scalar { fn from(v: usize) -> Self { Self { f: v as f64, i: v as i64, is_int: true } } }
impl From<bool> for Scalar { fn from(v: bool) -> Self { Self { f: if v { 1.0 } else { 0.0 }, i: i64::from(v), is_int: true } } }

#[derive(Debug, Copy, Clone)]
pub struct OptScalar(pub Option<Scalar>);
impl From<Option<Scalar>> for OptScalar { fn from(v: Option<Scalar>) -> Self { Self(v) } }
impl From<Option<f64>> for OptScalar { fn from(v: Option<f64>) -> Self { Self(v.map(Scalar::from)) } }
impl From<Option<f32>> for OptScalar { fn from(v: Option<f32>) -> Self { Self(v.map(Scalar::from)) } }
impl From<Option<i64>> for OptScalar { fn from(v: Option<i64>) -> Self { Self(v.map(Scalar::from)) } }
impl From<Option<i32>> for OptScalar { fn from(v: Option<i32>) -> Self { Self(v.map(Scalar::from)) } }
impl From<f64> for OptScalar { fn from(v: f64) -> Self { Self(Some(Scalar::from(v))) } }
impl From<f32> for OptScalar { fn from(v: f32) -> Self { Self(Some(Scalar::from(v))) } }
impl From<i64> for OptScalar { fn from(v: i64) -> Self { Self(Some(Scalar::from(v))) } }
impl From<i32> for OptScalar { fn from(v: i32) -> Self { Self(Some(Scalar::from(v))) } }
impl From<Scalar> for OptScalar { fn from(v: Scalar) -> Self { Self(Some(v)) } }

pub trait IntList {
    fn to_dims(&self) -> Vec<i64>;
}
impl IntList for i64 { fn to_dims(&self) -> Vec<i64> { vec![*self] } }
impl IntList for i32 { fn to_dims(&self) -> Vec<i64> { vec![*self as i64] } }
impl IntList for &[i64] { fn to_dims(&self) -> Vec<i64> { self.to_vec() } }
impl IntList for Vec<i64> { fn to_dims(&self) -> Vec<i64> { self.clone() } }
impl IntList for &Vec<i64> { fn to_dims(&self) -> Vec<i64> { (*self).clone() } }
impl<const N: usize> IntList for [i64; N] { fn to_dims(&self) -> Vec<i64> { self.to_vec() } }
impl<const N: usize> IntList for &[i64; N] { fn to_dims(&self) -> Vec<i64> { self.to_vec() } }
impl IntList for Option<i64> { fn to_dims(&self) -> Vec<i64> { self.into_iter().copied().collect() } }
impl IntList for Option<&[i64]> { fn to_dims(&self) -> Vec<i64> { self.map_or_else(Vec::new, |s| s.to_vec()) } }

pub(crate) fn promote_kind(a: Kind, b: Kind) -> Kind {
    if a == b { return a; }
    use Kind::*;
    match (a, b) {
        (Double, _) | (_, Double) => Double,
        (Float, _) | (_, Float) => Float,
        (BFloat16, Half) | (Half, BFloat16) => Float,
        (BFloat16, _) | (_, BFloat16) => BFloat16,
        (Half, _) | (_, Half) => Half,
        (Int64, _) | (_, Int64) => Int64,
        (Int, _) | (_, Int) => Int,
        (Int16, _) | (_, Int16) => Int16,
        (Int8, Uint8) | (Uint8, Int8) => Int16,
        (Int8, _) | (_, Int8) => Int8,
        (Uint8, _) | (_, Uint8) => Uint8,
        _ => Float,
    }
}

fn broadcast_shapes(a: &[i64], b: &[i64]) -> Vec<i64> {
    let nd = a.len().max(b.len());
    let mut out = vec![1i64; nd];
    for i in 0..nd {
        let da = if i + a.len() >= nd { a[i + a.len() - nd] } else { 1 };
        let db = if i + b.len() >= nd { b[i + b.len() - nd] } else { 1 };
        if da == db { out[i] = da; }
        else if da == 1 { out[i] = db; }
        else if db == 1 { out[i] = da; }
        else { panic!("cannot broadcast shapes {:?} and {:?}", a, b); }
    }
    out
}

fn broadcast_strides(shape: &[i64], stride: &[i64], target: &[i64]) -> Vec<i64> {
    let pad = target.len() - shape.len();
    let mut out = vec![0i64; target.len()];
    for i in 0..shape.len() {
        out[pad + i] = if shape[i] == 1 && target[pad + i] != 1 { 0 } else { stride[i] };
    }
    out
}

fn flat_to_off(mut flat: i64, dims: &[i64], strides: &[i64]) -> i64 {
    let mut off = 0i64;
    for d in (0..dims.len()).rev() {
        let c = flat % dims[d];
        flat /= dims[d];
        off += c * strides[d];
    }
    off
}

pub(crate) unsafe fn cpu_load_f64(ptr: *const c_void, idx: i64, kind: Kind) -> f64 {
    match kind {
        Kind::Uint8 => *(ptr as *const u8).offset(idx as isize) as f64,
        Kind::Int8 => *(ptr as *const i8).offset(idx as isize) as f64,
        Kind::Int16 => *(ptr as *const i16).offset(idx as isize) as f64,
        Kind::Int => *(ptr as *const i32).offset(idx as isize) as f64,
        Kind::Int64 => *(ptr as *const i64).offset(idx as isize) as f64,
        Kind::Half => (*(ptr as *const half::f16).offset(idx as isize)).to_f64(),
        Kind::BFloat16 => (*(ptr as *const half::bf16).offset(idx as isize)).to_f64(),
        Kind::Float => *(ptr as *const f32).offset(idx as isize) as f64,
        Kind::Double => *(ptr as *const f64).offset(idx as isize),
        Kind::Bool => if *(ptr as *const u8).offset(idx as isize) != 0 { 1.0 } else { 0.0 },
        Kind::Float8e4m3fn => *(ptr as *const u8).offset(idx as isize) as f64,
    }
}

pub(crate) unsafe fn cpu_load_i64(ptr: *const c_void, idx: i64, kind: Kind) -> i64 {
    match kind {
        Kind::Uint8 => *(ptr as *const u8).offset(idx as isize) as i64,
        Kind::Int8 => *(ptr as *const i8).offset(idx as isize) as i64,
        Kind::Int16 => *(ptr as *const i16).offset(idx as isize) as i64,
        Kind::Int => *(ptr as *const i32).offset(idx as isize) as i64,
        Kind::Int64 => *(ptr as *const i64).offset(idx as isize),
        Kind::Bool => i64::from(*(ptr as *const u8).offset(idx as isize) != 0),
        _ => cpu_load_f64(ptr, idx, kind) as i64,
    }
}

pub(crate) unsafe fn cpu_store_f64(ptr: *mut c_void, idx: i64, kind: Kind, v: f64) {
    match kind {
        Kind::Uint8 => *(ptr as *mut u8).offset(idx as isize) = v as u8,
        Kind::Int8 => *(ptr as *mut i8).offset(idx as isize) = v as i8,
        Kind::Int16 => *(ptr as *mut i16).offset(idx as isize) = v as i16,
        Kind::Int => *(ptr as *mut i32).offset(idx as isize) = v as i32,
        Kind::Int64 => *(ptr as *mut i64).offset(idx as isize) = v as i64,
        Kind::Half => *(ptr as *mut half::f16).offset(idx as isize) = half::f16::from_f32(v as f32),
        Kind::BFloat16 => *(ptr as *mut half::bf16).offset(idx as isize) = half::bf16::from_f32(v as f32),
        Kind::Float => *(ptr as *mut f32).offset(idx as isize) = v as f32,
        Kind::Double => *(ptr as *mut f64).offset(idx as isize) = v,
        Kind::Bool => *(ptr as *mut u8).offset(idx as isize) = u8::from(v != 0.0),
        Kind::Float8e4m3fn => *(ptr as *mut u8).offset(idx as isize) = v as u8,
    }
}

pub(crate) unsafe fn cpu_store_i64(ptr: *mut c_void, idx: i64, kind: Kind, v: i64) {
    match kind {
        Kind::Uint8 => *(ptr as *mut u8).offset(idx as isize) = v as u8,
        Kind::Int8 => *(ptr as *mut i8).offset(idx as isize) = v as i8,
        Kind::Int16 => *(ptr as *mut i16).offset(idx as isize) = v as i16,
        Kind::Int => *(ptr as *mut i32).offset(idx as isize) = v as i32,
        Kind::Int64 => *(ptr as *mut i64).offset(idx as isize) = v,
        Kind::Bool => *(ptr as *mut u8).offset(idx as isize) = u8::from(v != 0),
        _ => cpu_store_f64(ptr, idx, kind, v as f64),
    }
}

pub(crate) fn cpu_strided_copy(src: &Tensor, dst: &Tensor) {
    let n = src.numel() as i64;
    let sp = src.data_ptr();
    let dp = dst.data_ptr();
    let int_both = !src.kind.is_float() && !dst.kind.is_float();
    for i in 0..n {
        let so = flat_to_off(i, &src.shape, &src.stride);
        let doff = flat_to_off(i, &dst.shape, &dst.stride);
        unsafe {
            if int_both {
                cpu_store_i64(dp, doff, dst.kind, cpu_load_i64(sp, so, src.kind));
            } else {
                cpu_store_f64(dp, doff, dst.kind, cpu_load_f64(sp, so, src.kind));
            }
        }
    }
}

fn sm64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Tensor {
    // ---- Creation ops ----

    pub fn arange(end: impl Into<Scalar>, options: (Kind, Device)) -> Self {
        Self::arange_start_step(0, end, 1, options)
    }

    pub fn arange_start(start: impl Into<Scalar>, end: impl Into<Scalar>, options: (Kind, Device)) -> Self {
        Self::arange_start_step(start, end, 1, options)
    }

    pub fn arange_start_step(
        start: impl Into<Scalar>,
        end: impl Into<Scalar>,
        step: impl Into<Scalar>,
        options: (Kind, Device),
    ) -> Self {
        let s = start.into();
        let e = end.into();
        let st = step.into();
        let (kind, dev) = options;
        let is_int_args = s.is_int && e.is_int && st.is_int;
        let n = if is_int_args {
            if st.i == 0 || (st.i > 0 && s.i >= e.i) || (st.i < 0 && s.i <= e.i) {
                0
            } else if st.i > 0 {
                (e.i - s.i + st.i - 1) / st.i
            } else {
                (s.i - e.i - st.i - 1) / (-st.i)
            }
        } else if st.f == 0.0 || (st.f > 0.0 && s.f >= e.f) || (st.f < 0.0 && s.f <= e.f) {
            0
        } else {
            ((e.f - s.f) / st.f).ceil().max(0.0) as i64
        };
        let out = Self::empty([n], (kind, dev));
        if n == 0 { return out; }
        if dev.is_cuda() {
            let rc = unsafe { rtorch_arange(out.data_ptr(), kind as i32, s.f, st.f, s.i, st.i, i32::from(is_int_args), n) };
            assert_eq!(rc, 0, "rtorch_arange failed: {rc}");
        } else {
            let dp = out.data_ptr();
            for i in 0..n {
                unsafe {
                    if kind.is_float() { cpu_store_f64(dp, i, kind, s.f + (i as f64) * st.f); }
                    else { cpu_store_i64(dp, i, kind, s.i + i * st.i); }
                }
            }
        }
        out
    }

    pub fn eye(n: i64, options: (Kind, Device)) -> Self {
        let t = Self::zeros([n, n], (options.0, Device::Cpu));
        let dp = t.data_ptr();
        for i in 0..n {
            unsafe { cpu_store_f64(dp, i * n + i, options.0, 1.0); }
        }
        t.to_device(options.1)
    }

    fn rng_impl(shape: &[i64], options: (Kind, Device), mode: i32, lo: i64, hi: i64) -> Self {
        let (kind, dev) = options;
        let out = Self::empty(shape, (kind, dev));
        let n = out.numel() as i64;
        if n == 0 { return out; }
        let seed = next_rng_seed();
        if dev.is_cuda() {
            let rc = unsafe { rtorch_rng(out.data_ptr(), kind as i32, mode, seed, lo, hi, n) };
            assert_eq!(rc, 0, "rtorch_rng failed: {rc}");
        } else {
            let dp = out.data_ptr();
            for i in 0..n {
                let r0 = sm64(seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                unsafe {
                    if mode == 2 {
                        let span = (hi - lo).max(1) as u64;
                        cpu_store_i64(dp, i, kind, lo + (r0 % span) as i64);
                    } else if mode == 0 {
                        let u = ((r0 >> 11) as f64) * (1.0 / 9007199254740992.0);
                        cpu_store_f64(dp, i, kind, u);
                    } else {
                        let r1 = sm64(r0 ^ 0xd1b5_4a32_d192_ed03);
                        let u1 = (((r0 >> 11) as f64) + 0.5) * (1.0 / 9007199254740992.0);
                        let u2 = ((r1 >> 11) as f64) * (1.0 / 9007199254740992.0);
                        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                        cpu_store_f64(dp, i, kind, z);
                    }
                }
            }
        }
        out
    }

    pub fn rand(shape: impl AsRef<[i64]>, options: (Kind, Device)) -> Self {
        Self::rng_impl(shape.as_ref(), options, 0, 0, 1)
    }
    pub fn randn(shape: impl AsRef<[i64]>, options: (Kind, Device)) -> Self {
        Self::rng_impl(shape.as_ref(), options, 1, 0, 1)
    }
    pub fn randint(high: i64, shape: impl AsRef<[i64]>, options: (Kind, Device)) -> Self {
        Self::rng_impl(shape.as_ref(), options, 2, 0, high)
    }
    pub fn randint_low(low: i64, high: i64, shape: impl AsRef<[i64]>, options: (Kind, Device)) -> Self {
        Self::rng_impl(shape.as_ref(), options, 2, low, high)
    }

    pub fn fill_(&mut self, val: impl Into<Scalar>) -> Self {
        let s = val.into();
        let n = self.numel() as i64;
        if n == 0 { return self.shallow_clone(); }
        if !self.is_contiguous() {
            let tmp = Self::full(&self.shape, s, (self.kind, self.device));
            self.copy_(&tmp);
            return self.shallow_clone();
        }
        if self.device.is_cuda() {
            let rc = unsafe { rtorch_fill(self.data_ptr(), self.kind as i32, s.f, s.i, i32::from(s.is_int), n) };
            assert_eq!(rc, 0, "rtorch_fill failed: {rc}");
        } else {
            let dp = self.data_ptr();
            for i in 0..n {
                unsafe {
                    if s.is_int { cpu_store_i64(dp, i, self.kind, s.i); }
                    else { cpu_store_f64(dp, i, self.kind, s.f); }
                }
            }
        }
        self.shallow_clone()
    }

    // ---- Cat / Stack / Repeat ----

    pub fn cat<T: Borrow<Tensor>>(tensors: &[T], dim: i64) -> Self {
        assert!(!tensors.is_empty(), "Tensor::cat empty slice");
        let first = tensors[0].borrow();
        let d = first.norm_dim(dim);
        let mut shape = first.shape.clone();
        shape[d] = tensors.iter().map(|t| t.borrow().shape[d]).sum();
        let out = Self::empty(&shape, (first.kind, first.device));
        let mut off = 0i64;
        for t in tensors {
            let tb = t.borrow();
            let len = tb.shape[d];
            if len > 0 {
                let dst_slice = out.narrow(d as i64, off, len);
                tb.copy_into(&dst_slice);
                off += len;
            }
        }
        out
    }

    pub fn stack<T: Borrow<Tensor>>(tensors: &[T], dim: i64) -> Self {
        let unsqueezed: Vec<Tensor> = tensors.iter().map(|t| t.borrow().unsqueeze(dim)).collect();
        Self::cat(&unsqueezed, dim)
    }

    pub fn repeat(&self, repeats: impl AsRef<[i64]>) -> Self {
        let reps = repeats.as_ref();
        assert!(reps.len() >= self.shape.len());
        let mut cur = self.shallow_clone();
        while cur.shape.len() < reps.len() {
            cur = cur.unsqueeze(0);
        }
        // Fast path: when every dim with repeat > 1 currently has size 1 (e.g. `.unsqueeze(1).repeat([1, hc, 1])`),
        // a single expand().contiguous() copies the entire tensor in 1 GPU kernel launch instead of R separate copies!
        let all_unit_rep = cur.shape.iter().zip(reps.iter()).all(|(&d, &r)| r == 1 || d == 1);
        if all_unit_rep {
            let target: Vec<i64> = cur.shape.iter().zip(reps.iter()).map(|(&d, &r)| d * r).collect();
            return cur.expand(&target, false).contiguous();
        }
        for (d, &r) in reps.iter().enumerate() {
            if r == 1 { continue; }
            if cur.shape[d] == 1 {
                let mut target = cur.shape.clone();
                target[d] = r;
                cur = cur.expand(&target, false).contiguous();
            } else {
                let copies: Vec<Tensor> = (0..r).map(|_| cur.shallow_clone()).collect();
                cur = Self::cat(&copies, d as i64);
            }
        }
        cur.contiguous()
    }

    // ---- Unary ops ----

    pub(crate) fn unary_op_pub(&self, op: i32, out_kind: Kind, p0: f64, p1: f64) -> Self {
        self.unary_op(op, out_kind, p0, p1)
    }

    fn unary_op(&self, op: i32, out_kind: Kind, p0: f64, p1: f64) -> Self {
        let src = self.contiguous();
        let out = Self::empty(&src.shape, (out_kind, src.device));
        let n = src.numel() as i64;
        if n == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe { rtorch_unary(src.data_ptr(), out.data_ptr(), src.kind as i32, out_kind as i32, op, p0, p1, n) };
            assert_eq!(rc, 0, "rtorch_unary({op}) failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let dp = out.data_ptr();
            for i in 0..n {
                unsafe {
                    if op == 17 {
                        cpu_store_i64(dp, i, Kind::Bool, i64::from(cpu_load_i64(sp, i, src.kind) == 0));
                        continue;
                    }
                    let x = cpu_load_f64(sp, i, src.kind);
                    if op == 14 {
                        cpu_store_i64(dp, i, Kind::Bool, i64::from(x.is_nan()));
                        continue;
                    }
                    if op == 18 {
                        cpu_store_i64(dp, i, Kind::Bool, i64::from(x.is_finite()));
                        continue;
                    }
                    let y = match op {
                        0 => -x,
                        1 => x.abs(),
                        2 => x.exp(),
                        3 => x.ln(),
                        4 => x.sqrt(),
                        5 => 1.0 / x.sqrt(),
                        6 => x.sin(),
                        7 => x.cos(),
                        8 => x.max(0.0),
                        9 => x / (1.0 + (-x).exp()),
                        10 => 1.0 / (1.0 + (-x).exp()),
                        11 => x.tanh(),
                        12 => 0.5 * x * (1.0 + libm_erf(x * std::f64::consts::FRAC_1_SQRT_2)),
                        13 => 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()),
                        15 => {
                            let mut v = x;
                            if !p0.is_nan() && v < p0 { v = p0; }
                            if !p1.is_nan() && v > p1 { v = p1; }
                            v
                        }
                        16 => x.powf(p0),
                        19 => x.round_ties_even(),
                        20 => if x > 20.0 { x } else { x.exp().ln_1p() },
                        21 => 1.0 / x,
                        22 => x.log2(),
                        23 => x.floor(),
                        24 => x.exp2(),
                        _ => x,
                    };
                    cpu_store_f64(dp, i, out_kind, y);
                }
            }
        }
        out
    }

    pub fn neg(&self) -> Self { self.unary_op(0, self.kind, 0.0, 0.0) }
    pub fn abs(&self) -> Self { self.unary_op(1, self.kind, 0.0, 0.0) }
    pub fn exp(&self) -> Self { self.unary_op(2, self.kind, 0.0, 0.0) }
    pub fn log(&self) -> Self { self.unary_op(3, self.kind, 0.0, 0.0) }
    pub fn sqrt(&self) -> Self { self.unary_op(4, self.kind, 0.0, 0.0) }
    pub fn rsqrt(&self) -> Self { self.unary_op(5, self.kind, 0.0, 0.0) }
    pub fn sin(&self) -> Self { self.unary_op(6, self.kind, 0.0, 0.0) }
    pub fn cos(&self) -> Self { self.unary_op(7, self.kind, 0.0, 0.0) }
    pub fn relu(&self) -> Self { self.unary_op(8, self.kind, 0.0, 0.0) }
    pub fn silu(&self) -> Self { self.unary_op(9, self.kind, 0.0, 0.0) }
    pub fn sigmoid(&self) -> Self { self.unary_op(10, self.kind, 0.0, 0.0) }
    pub fn tanh(&self) -> Self { self.unary_op(11, self.kind, 0.0, 0.0) }
    pub fn gelu(&self, approximate: &str) -> Self {
        let op = if approximate == "tanh" { 13 } else { 12 };
        self.unary_op(op, self.kind, 0.0, 0.0)
    }
    pub fn isnan(&self) -> Self { self.unary_op(14, Kind::Bool, 0.0, 0.0) }
    pub fn logical_not(&self) -> Self { self.unary_op(17, Kind::Bool, 0.0, 0.0) }
    pub fn pow_tensor_scalar(&self, exp: impl Into<Scalar>) -> Self {
        self.unary_op(16, self.kind, exp.into().f, 0.0)
    }
    pub fn clamp(&self, min: impl Into<OptScalar>, max: impl Into<OptScalar>) -> Self {
        let lo = min.into().0.map_or(f64::NAN, |s| s.f);
        let hi = max.into().0.map_or(f64::NAN, |s| s.f);
        self.unary_op(15, self.kind, lo, hi)
    }
    pub fn clamp_min(&self, min: impl Into<Scalar>) -> Self {
        self.unary_op(15, self.kind, min.into().f, f64::NAN)
    }
    pub fn clamp_max(&self, max: impl Into<Scalar>) -> Self {
        self.unary_op(15, self.kind, f64::NAN, max.into().f)
    }
    pub fn clamp_(&mut self, min: impl Into<OptScalar>, max: impl Into<OptScalar>) -> Self {
        let lo = min.into().0.map_or(f64::NAN, |s| s.f);
        let hi = max.into().0.map_or(f64::NAN, |s| s.f);
        if self.is_contiguous() && self.device.is_cuda() {
            let n = self.numel() as i64;
            if n > 0 {
                let rc = unsafe { rtorch_unary(self.data_ptr(), self.data_ptr(), self.kind as i32, self.kind as i32, 15, lo, hi, n) };
                assert_eq!(rc, 0, "rtorch_unary(clamp_) failed: {rc}");
            }
            return self.shallow_clone();
        }
        let r = self.unary_op(15, self.kind, lo, hi);
        self.copy_(&r);
        self.shallow_clone()
    }
    pub fn square(&self) -> Self { self.g_mul(self) }

    // ---- Binary ops ----

    pub(crate) fn binary_tensor_op_pub(&self, other: &Tensor, op: i32, out_kind: Kind) -> Self {
        self.binary_tensor_op(other, op, out_kind)
    }
    pub(crate) fn binary_scalar_op_pub(&self, s: Scalar, op: i32, out_kind: Kind) -> Self {
        self.binary_scalar_op(s, op, out_kind)
    }

    fn binary_tensor_op(&self, other: &Tensor, op: i32, out_kind: Kind) -> Self {
        let b_dev = if other.device == self.device { other.shallow_clone() } else { other.to_device(self.device) };
        let dims = broadcast_shapes(&self.shape, &b_dev.shape);
        let sa = broadcast_strides(&self.shape, &self.stride, &dims);
        let sb = broadcast_strides(&b_dev.shape, &b_dev.stride, &dims);
        let out = Self::empty(&dims, (out_kind, self.device));
        let n = out.numel() as i64;
        if n == 0 { return out; }
        if self.device.is_cuda() {
            assert!(dims.len() <= 8, "binary op rank > 8");
            let rc = unsafe {
                rtorch_binary(
                    self.data_ptr(), b_dev.data_ptr(), out.data_ptr(),
                    dims.as_ptr(), sa.as_ptr(), sb.as_ptr(), dims.len() as i32,
                    self.kind as i32, b_dev.kind as i32, out_kind as i32, op, n,
                )
            };
            assert_eq!(rc, 0, "rtorch_binary({op}) failed: {rc}");
        } else {
            let ap = self.data_ptr();
            let bp = b_dev.data_ptr();
            let op_ptr = out.data_ptr();
            let int_mode = matches!(op, 13 | 14 | 15 | 16 | 19 | 21) || (!self.kind.is_float() && !b_dev.kind.is_float() && !out_kind.is_float() && !matches!(op, 3 | 4 | 20));
            for i in 0..n {
                let oa = flat_to_off(i, &dims, &sa);
                let ob = flat_to_off(i, &dims, &sb);
                unsafe {
                    if int_mode {
                        let x = cpu_load_i64(ap, oa, self.kind);
                        let y = cpu_load_i64(bp, ob, b_dev.kind);
                        let r = match op {
                            0 => x + y, 1 => x - y, 2 => x * y, 5 => x.max(y), 6 => x.min(y),
                            7 => i64::from(x == y), 8 => i64::from(x != y), 9 => i64::from(x > y),
                            10 => i64::from(x >= y), 11 => i64::from(x < y), 12 => i64::from(x <= y),
                            13 => x & y, 14 => x | y, 15 => i64::from(x != 0 && y != 0), 16 => i64::from(x != 0 || y != 0),
                            17 => x.rem_euclid(y), 18 => x.div_euclid(y), 19 => x >> y, 21 => x << y,
                            _ => 0,
                        };
                        cpu_store_i64(op_ptr, i, out_kind, r);
                    } else {
                        let x = cpu_load_f64(ap, oa, self.kind);
                        let y = cpu_load_f64(bp, ob, b_dev.kind);
                        let r = match op {
                            0 => x + y, 1 => x - y, 2 => x * y, 3 => x / y, 4 => x.powf(y),
                            5 => x.max(y), 6 => x.min(y),
                            7 => f64::from(u8::from(x == y)), 8 => f64::from(u8::from(x != y)),
                            9 => f64::from(u8::from(x > y)), 10 => f64::from(u8::from(x >= y)),
                            11 => f64::from(u8::from(x < y)), 12 => f64::from(u8::from(x <= y)),
                            17 => x - (x / y).floor() * y, 18 => (x / y).floor(), 20 => x.copysign(y),
                            _ => 0.0,
                        };
                        cpu_store_f64(op_ptr, i, out_kind, r);
                    }
                }
            }
        }
        out
    }

    fn binary_scalar_op(&self, s: Scalar, op: i32, out_kind: Kind) -> Self {
        let src = self.contiguous();
        let out = Self::empty(&src.shape, (out_kind, src.device));
        let n = src.numel() as i64;
        if n == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe { rtorch_binary_scalar(src.data_ptr(), out.data_ptr(), src.kind as i32, out_kind as i32, op, s.f, s.i, n) };
            assert_eq!(rc, 0, "rtorch_binary_scalar({op}) failed: {rc}");
        } else {
            let ap = src.data_ptr();
            let op_ptr = out.data_ptr();
            let int_mode = matches!(op, 13 | 14 | 15 | 16 | 19 | 21) || (!src.kind.is_float() && !out_kind.is_float() && !matches!(op, 3 | 4 | 20));
            for i in 0..n {
                unsafe {
                    if int_mode {
                        let x = cpu_load_i64(ap, i, src.kind);
                        let r = match op {
                            0 => x + s.i, 1 => x - s.i, 2 => x * s.i, 5 => x.max(s.i), 6 => x.min(s.i),
                            7 => i64::from(x == s.i), 8 => i64::from(x != s.i), 9 => i64::from(x > s.i),
                            10 => i64::from(x >= s.i), 11 => i64::from(x < s.i), 12 => i64::from(x <= s.i),
                            13 => x & s.i, 14 => x | s.i, 15 => i64::from(x != 0 && s.i != 0), 16 => i64::from(x != 0 || s.i != 0),
                            17 => x.rem_euclid(s.i), 18 => x.div_euclid(s.i), 19 => x >> s.i, 21 => x << s.i,
                            _ => 0,
                        };
                        cpu_store_i64(op_ptr, i, out_kind, r);
                    } else {
                        let x = cpu_load_f64(ap, i, src.kind);
                        let r = match op {
                            0 => x + s.f, 1 => x - s.f, 2 => x * s.f, 3 => x / s.f, 4 => x.powf(s.f),
                            5 => x.max(s.f), 6 => x.min(s.f),
                            7 => f64::from(u8::from(x == s.f)), 8 => f64::from(u8::from(x != s.f)),
                            9 => f64::from(u8::from(x > s.f)), 10 => f64::from(u8::from(x >= s.f)),
                            11 => f64::from(u8::from(x < s.f)), 12 => f64::from(u8::from(x <= s.f)),
                            17 => x - (x / s.f).floor() * s.f, 18 => (x / s.f).floor(), 20 => x.copysign(s.f),
                            _ => 0.0,
                        };
                        cpu_store_f64(op_ptr, i, out_kind, r);
                    }
                }
            }
        }
        out
    }

    pub fn g_add(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 0, promote_kind(self.kind, other.kind)) }
    pub fn g_sub(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 1, promote_kind(self.kind, other.kind)) }
    pub fn g_mul(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 2, promote_kind(self.kind, other.kind)) }
    pub fn g_div(&self, other: &Tensor) -> Self {
        let k = promote_kind(self.kind, other.kind);
        let ok = if k.is_float() { k } else { Kind::Float };
        self.binary_tensor_op(other, 3, ok)
    }

    pub fn g_add_scalar(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 0, self.kind) }
    pub fn g_sub_scalar(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 1, self.kind) }
    pub fn g_mul_scalar(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 2, self.kind) }
    pub fn g_div_scalar(&self, s: impl Into<Scalar>) -> Self {
        let ok = if self.kind.is_float() { self.kind } else { Kind::Float };
        self.binary_scalar_op(s.into(), 3, ok)
    }

    fn binary_tensor_inplace(&mut self, other: &Tensor, op: i32) -> Self {
        if self.is_contiguous() && self.device.is_cuda() && self.shape.len() <= 8 {
            let b_dev = if other.device == self.device { other.shallow_clone() } else { other.to_device(self.device) };
            let dims = broadcast_shapes(&self.shape, &b_dev.shape);
            if dims == self.shape {
                let no_alias_hazard = !std::sync::Arc::ptr_eq(&self.storage, &b_dev.storage)
                    || (b_dev.is_contiguous() && b_dev.shape == self.shape && b_dev.offset_el == self.offset_el);
                if no_alias_hazard {
                    let n = self.numel() as i64;
                    if n > 0 {
                        let sa = broadcast_strides(&self.shape, &self.stride, &dims);
                        let sb = broadcast_strides(&b_dev.shape, &b_dev.stride, &dims);
                        let rc = unsafe {
                            rtorch_binary(
                                self.data_ptr(), b_dev.data_ptr(), self.data_ptr(),
                                dims.as_ptr(), sa.as_ptr(), sb.as_ptr(), dims.len() as i32,
                                self.kind as i32, b_dev.kind as i32, self.kind as i32, op, n,
                            )
                        };
                        assert_eq!(rc, 0, "rtorch_binary_inplace({op}) failed: {rc}");
                    }
                    return self.shallow_clone();
                }
            }
        }
        let r = match op {
            0 => self.g_add(other),
            1 => self.g_sub(other),
            2 => self.g_mul(other),
            _ => self.g_div(other),
        };
        self.copy_(&r.to_kind(self.kind));
        self.shallow_clone()
    }

    fn binary_scalar_inplace(&mut self, s: Scalar, op: i32) -> Self {
        if self.is_contiguous() && self.device.is_cuda() {
            let n = self.numel() as i64;
            if n > 0 {
                let rc = unsafe {
                    rtorch_binary_scalar(self.data_ptr(), self.data_ptr(), self.kind as i32, self.kind as i32, op, s.f, s.i, n)
                };
                assert_eq!(rc, 0, "rtorch_binary_scalar_inplace({op}) failed: {rc}");
            }
            return self.shallow_clone();
        }
        let r = self.binary_scalar_op(s, op, if op == 3 && !self.kind.is_float() { Kind::Float } else { self.kind });
        self.copy_(&r.to_kind(self.kind));
        self.shallow_clone()
    }

    pub fn add_(&mut self, other: &Tensor) -> Self { self.binary_tensor_inplace(other, 0) }
    pub fn sub_(&mut self, other: &Tensor) -> Self { self.binary_tensor_inplace(other, 1) }
    pub fn mul_(&mut self, other: &Tensor) -> Self { self.binary_tensor_inplace(other, 2) }
    pub fn div_(&mut self, other: &Tensor) -> Self { self.binary_tensor_inplace(other, 3) }
    pub fn g_add_scalar_(&mut self, s: impl Into<Scalar>) -> Self { self.binary_scalar_inplace(s.into(), 0) }
    pub fn g_mul_scalar_(&mut self, s: impl Into<Scalar>) -> Self { self.binary_scalar_inplace(s.into(), 2) }
    pub fn g_div_scalar_(&mut self, s: impl Into<Scalar>) -> Self { self.binary_scalar_inplace(s.into(), 3) }

    pub fn eq(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 7, Kind::Bool) }
    pub fn ne(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 8, Kind::Bool) }
    pub fn gt(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 9, Kind::Bool) }
    pub fn ge(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 10, Kind::Bool) }
    pub fn lt(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 11, Kind::Bool) }
    pub fn le(&self, s: impl Into<Scalar>) -> Self { self.binary_scalar_op(s.into(), 12, Kind::Bool) }

    pub fn eq_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 7, Kind::Bool) }
    pub fn ne_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 8, Kind::Bool) }
    pub fn gt_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 9, Kind::Bool) }
    pub fn ge_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 10, Kind::Bool) }
    pub fn lt_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 11, Kind::Bool) }
    pub fn le_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 12, Kind::Bool) }

    pub fn maximum(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 5, promote_kind(self.kind, other.kind)) }
    pub fn minimum(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 6, promote_kind(self.kind, other.kind)) }
    pub fn bitwise_and_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 13, self.kind) }
    pub fn bitwise_or_tensor(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 14, self.kind) }
    pub fn logical_and(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 15, Kind::Bool) }
    pub fn logical_or(&self, other: &Tensor) -> Self { self.binary_tensor_op(other, 16, Kind::Bool) }

    // ---- Where / MaskedFill / Indexing ----

    pub fn where_self(&self, cond: &Tensor, other: &Tensor) -> Self {
        let c_dev = if cond.device == self.device { cond.shallow_clone() } else { cond.to_device(self.device) };
        let b_dev = if other.device == self.device { other.shallow_clone() } else { other.to_device(self.device) };
        let ab = broadcast_shapes(&self.shape, &b_dev.shape);
        let dims = broadcast_shapes(&c_dev.shape, &ab);
        let sc = broadcast_strides(&c_dev.shape, &c_dev.stride, &dims);
        let sa = broadcast_strides(&self.shape, &self.stride, &dims);
        let sb = broadcast_strides(&b_dev.shape, &b_dev.stride, &dims);
        let ok = promote_kind(self.kind, b_dev.kind);
        let out = Self::empty(&dims, (ok, self.device));
        let n = out.numel() as i64;
        if n == 0 { return out; }
        if self.device.is_cuda() {
            let rc = unsafe {
                rtorch_where(
                    c_dev.data_ptr(), self.data_ptr(), b_dev.data_ptr(), out.data_ptr(),
                    dims.as_ptr(), sc.as_ptr(), sa.as_ptr(), sb.as_ptr(), dims.len() as i32,
                    c_dev.kind as i32, self.kind as i32, b_dev.kind as i32, ok as i32, n,
                )
            };
            assert_eq!(rc, 0, "rtorch_where failed: {rc}");
        } else {
            let cp = c_dev.data_ptr();
            let ap = self.data_ptr();
            let bp = b_dev.data_ptr();
            let dp = out.data_ptr();
            for i in 0..n {
                let oc = flat_to_off(i, &dims, &sc);
                let oa = flat_to_off(i, &dims, &sa);
                let ob = flat_to_off(i, &dims, &sb);
                unsafe {
                    let take_a = cpu_load_i64(cp, oc, c_dev.kind) != 0;
                    if ok.is_float() {
                        let v = if take_a { cpu_load_f64(ap, oa, self.kind) } else { cpu_load_f64(bp, ob, b_dev.kind) };
                        cpu_store_f64(dp, i, ok, v);
                    } else {
                        let v = if take_a { cpu_load_i64(ap, oa, self.kind) } else { cpu_load_i64(bp, ob, b_dev.kind) };
                        cpu_store_i64(dp, i, ok, v);
                    }
                }
            }
        }
        out
    }

    pub fn masked_fill(&self, mask: &Tensor, val: impl Into<Scalar>) -> Self {
        let s = val.into();
        let m_dev = if mask.device == self.device { mask.shallow_clone() } else { mask.to_device(self.device) };
        let dims = broadcast_shapes(&self.shape, &m_dev.shape);
        if self.device.is_cuda() && dims.len() <= 8 {
            let out = Self::empty(&dims, (self.kind, self.device));
            let n = out.numel() as i64;
            if n == 0 { return out; }
            let ss = broadcast_strides(&self.shape, &self.stride, &dims);
            let sm = broadcast_strides(&m_dev.shape, &m_dev.stride, &dims);
            let rc = unsafe {
                rtorch_masked_fill_scalar(
                    self.data_ptr(), m_dev.data_ptr(), out.data_ptr(),
                    dims.as_ptr(), ss.as_ptr(), sm.as_ptr(), dims.len() as i32,
                    self.kind as i32, m_dev.kind as i32, s.f, s.i, i32::from(s.is_int), n,
                )
            };
            assert_eq!(rc, 0, "rtorch_masked_fill_scalar failed: {rc}");
            return out;
        }
        let fv = Self::full([1], s, (self.kind, self.device));
        fv.where_self(&m_dev, self)
    }

    pub fn masked_fill_(&mut self, mask: &Tensor, val: impl Into<Scalar>) -> Self {
        let s = val.into();
        let m_dev = if mask.device == self.device { mask.shallow_clone() } else { mask.to_device(self.device) };
        let dims = broadcast_shapes(&self.shape, &m_dev.shape);
        if self.is_contiguous()
            && self.device.is_cuda()
            && dims == self.shape
            && dims.len() <= 8
            && !std::sync::Arc::ptr_eq(&self.storage, &m_dev.storage)
        {
            let n = self.numel() as i64;
            if n > 0 {
                let ss = broadcast_strides(&self.shape, &self.stride, &dims);
                let sm = broadcast_strides(&m_dev.shape, &m_dev.stride, &dims);
                let rc = unsafe {
                    rtorch_masked_fill_scalar(
                        self.data_ptr(), m_dev.data_ptr(), self.data_ptr(),
                        dims.as_ptr(), ss.as_ptr(), sm.as_ptr(), dims.len() as i32,
                        self.kind as i32, m_dev.kind as i32, s.f, s.i, i32::from(s.is_int), n,
                    )
                };
                assert_eq!(rc, 0, "rtorch_masked_fill_scalar(inplace) failed: {rc}");
            }
            return self.shallow_clone();
        }
        let r = self.masked_fill(&m_dev, s);
        self.copy_(&r);
        self.shallow_clone()
    }

    pub fn index_select(&self, dim: i64, index: &Tensor) -> Self {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let idx = index.to_device(src.device).contiguous();
        let idx_len = idx.numel() as i64;
        let outer: i64 = src.shape[..d].iter().product();
        let src_dim = src.shape[d];
        let inner: i64 = src.shape[d + 1..].iter().product();
        let inner_bytes = inner * src.kind.elt_size_in_bytes() as i64;
        let mut out_sh = src.shape.clone();
        out_sh[d] = idx_len;
        let out = Self::empty(&out_sh, (src.kind, src.device));
        if out.numel() == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe {
                rtorch_index_select(src.data_ptr(), idx.data_ptr(), out.data_ptr(), idx.kind as i32, outer, src_dim, idx_len, inner_bytes)
            };
            assert_eq!(rc, 0, "rtorch_index_select failed: {rc}");
        } else {
            let sp = src.data_ptr() as *const u8;
            let dp = out.data_ptr() as *mut u8;
            let ip = idx.data_ptr();
            let ib = inner_bytes as usize;
            for o in 0..outer {
                for j in 0..idx_len {
                    let mut k = unsafe { cpu_load_i64(ip, j, idx.kind) };
                    if k < 0 { k += src_dim; }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            sp.add(((o * src_dim + k) * inner_bytes) as usize),
                            dp.add(((o * idx_len + j) * inner_bytes) as usize),
                            ib,
                        );
                    }
                }
            }
        }
        out
    }

    pub fn gather(&self, dim: i64, index: &Tensor, _sparse_grad: bool) -> Self {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let idx = index.to_device(src.device).contiguous();
        assert_eq!(src.shape.len(), idx.shape.len());
        let outer: i64 = idx.shape[..d].iter().product();
        let src_dim = src.shape[d];
        let idx_dim = idx.shape[d];
        let inner: i64 = idx.shape[d + 1..].iter().product();
        let out = Self::empty(&idx.shape, (src.kind, src.device));
        if out.numel() == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe {
                rtorch_gather(src.data_ptr(), idx.data_ptr(), out.data_ptr(), src.kind as i32, idx.kind as i32, outer, src_dim, idx_dim, inner)
            };
            assert_eq!(rc, 0, "rtorch_gather failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let ip = idx.data_ptr();
            let dp = out.data_ptr();
            let total = out.numel() as i64;
            for i in 0..total {
                let inn = i % inner;
                let t = i / inner;
                let o = t / idx_dim;
                let mut k = unsafe { cpu_load_i64(ip, i, idx.kind) };
                if k < 0 { k += src_dim; }
                let so = (o * src_dim + k) * inner + inn;
                unsafe {
                    if src.kind.is_float() { cpu_store_f64(dp, i, src.kind, cpu_load_f64(sp, so, src.kind)); }
                    else { cpu_store_i64(dp, i, src.kind, cpu_load_i64(sp, so, src.kind)); }
                }
            }
        }
        out
    }

    pub fn scatter(&self, dim: i64, index: &Tensor, src: &Tensor) -> Self {
        let mut out = self.copy();
        out.scatter_(dim, index, src);
        out
    }

    pub fn scatter_(&mut self, dim: i64, index: &Tensor, src: &Tensor) -> Self {
        let d = self.norm_dim(dim);
        assert!(self.is_contiguous(), "scatter_ requires contiguous dst");
        let idx = index.to_device(self.device).contiguous();
        let s = src.to_device(self.device).to_kind(self.kind).contiguous();
        let outer: i64 = idx.shape[..d].iter().product();
        let dst_dim = self.shape[d];
        let idx_dim = idx.shape[d];
        let inner: i64 = idx.shape[d + 1..].iter().product();
        if self.device.is_cuda() {
            let rc = unsafe {
                rtorch_scatter(self.data_ptr(), idx.data_ptr(), s.data_ptr(), self.kind as i32, idx.kind as i32, outer, dst_dim, idx_dim, inner, 0, 0.0, 0)
            };
            assert_eq!(rc, 0, "rtorch_scatter failed: {rc}");
        } else {
            let dp = self.data_ptr();
            let ip = idx.data_ptr();
            let sp = s.data_ptr();
            for i in 0..idx.numel() as i64 {
                let inn = i % inner;
                let o = (i / inner) / idx_dim;
                let mut k = unsafe { cpu_load_i64(ip, i, idx.kind) };
                if k < 0 { k += dst_dim; }
                let doff = (o * dst_dim + k) * inner + inn;
                unsafe {
                    if self.kind.is_float() { cpu_store_f64(dp, doff, self.kind, cpu_load_f64(sp, i, self.kind)); }
                    else { cpu_store_i64(dp, doff, self.kind, cpu_load_i64(sp, i, self.kind)); }
                }
            }
        }
        self.shallow_clone()
    }

    pub fn scatter_value_(&mut self, dim: i64, index: &Tensor, val: impl Into<Scalar>) -> Self {
        let d = self.norm_dim(dim);
        let sc = val.into();
        let idx = index.to_device(self.device).contiguous();
        let outer: i64 = idx.shape[..d].iter().product();
        let dst_dim = self.shape[d];
        let idx_dim = idx.shape[d];
        let inner: i64 = idx.shape[d + 1..].iter().product();
        if self.device.is_cuda() {
            let rc = unsafe {
                rtorch_scatter(self.data_ptr(), idx.data_ptr(), std::ptr::null(), self.kind as i32, idx.kind as i32, outer, dst_dim, idx_dim, inner, 1, sc.f, sc.i)
            };
            assert_eq!(rc, 0, "rtorch_scatter scalar failed: {rc}");
        } else {
            let dp = self.data_ptr();
            let ip = idx.data_ptr();
            for i in 0..idx.numel() as i64 {
                let inn = i % inner;
                let o = (i / inner) / idx_dim;
                let mut k = unsafe { cpu_load_i64(ip, i, idx.kind) };
                if k < 0 { k += dst_dim; }
                let doff = (o * dst_dim + k) * inner + inn;
                unsafe {
                    if self.kind.is_float() { cpu_store_f64(dp, doff, self.kind, sc.f); }
                    else { cpu_store_i64(dp, doff, self.kind, sc.i); }
                }
            }
        }
        self.shallow_clone()
    }

    pub fn nonzero(&self) -> Self {
        let nd = self.shape.len();
        if self.device.is_cuda() && nd > 0 && nd <= 8 {
            let n = self.numel() as i64;
            if n == 0 {
                return Self::empty([0, nd as i64], (Kind::Int64, self.device));
            }
            // 2-pass GPU nonzero: flags -> exclusive/inclusive cumsum -> 8B D2H count -> parallel scatter.
            let flat = self.contiguous().view([n]);
            let flags = flat.ne(0).to_kind(Kind::Int64);
            let pos = flags.cumsum(0, Kind::Int64);
            let count = pos.int64_value(&[n - 1]);
            let out = Self::empty([count, nd as i64], (Kind::Int64, self.device));
            if count > 0 {
                let rc = unsafe {
                    rtorch_nonzero_scatter(
                        flags.data_ptr() as *const i64,
                        pos.data_ptr() as *const i64,
                        out.data_ptr() as *mut i64,
                        self.shape.as_ptr(),
                        nd as i32,
                        n,
                    )
                };
                assert_eq!(rc, 0, "rtorch_nonzero_scatter failed: {rc}");
            }
            return out;
        }
        let c = self.to_device(Device::Cpu).contiguous();
        let mut coords: Vec<i64> = Vec::new();
        let p = c.data_ptr();
        for flat in 0..c.numel() as i64 {
            let nz = unsafe {
                if c.kind.is_float() { cpu_load_f64(p, flat, c.kind) != 0.0 }
                else { cpu_load_i64(p, flat, c.kind) != 0 }
            };
            if nz {
                let mut tmp = flat;
                let base = coords.len();
                coords.resize(base + nd, 0);
                for d in (0..nd).rev() {
                    coords[base + d] = tmp % c.shape[d];
                    tmp /= c.shape[d];
                }
            }
        }
        let rows = (coords.len() / nd.max(1)) as i64;
        Self::from_slice(&coords).view([rows, nd as i64]).to_device(self.device)
    }

    // ---- Reductions ----

    fn reduce_dim_impl(&self, dim: i64, keepdim: bool, op: i32, out_kind: Kind, want_idx: bool) -> (Self, Option<Self>) {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let outer: i64 = src.shape[..d].iter().product();
        let dim_sz = src.shape[d];
        let inner: i64 = src.shape[d + 1..].iter().product();
        let mut out_sh = src.shape.clone();
        if keepdim { out_sh[d] = 1; } else { out_sh.remove(d); }
        let out_v = Self::empty(&out_sh, (out_kind, src.device));
        let out_i = want_idx.then(|| Self::empty(&out_sh, (Kind::Int64, src.device)));
        if out_v.numel() == 0 { return (out_v, out_i); }
        if src.device.is_cuda() {
            let vp = if op == 4 || op == 5 { std::ptr::null_mut() } else { out_v.data_ptr() };
            let ip = out_i.as_ref().map_or(std::ptr::null_mut(), |t| t.data_ptr() as *mut i64);
            if outer == 1 && inner == 1 && dim_sz > 4096 {
                let nparts = ((dim_sz + 1023) / 1024).clamp(1, 256) as i32;
                let ws_kind = if matches!(src.kind, Kind::Double | Kind::Int64)
                    || matches!(out_kind, Kind::Double | Kind::Int64)
                {
                    Kind::Double
                } else {
                    Kind::Float
                };
                let ws_v = Self::empty([nparts as i64], (ws_kind, src.device));
                let ws_i = (want_idx || op == 4 || op == 5)
                    .then(|| Self::empty([nparts as i64], (Kind::Int64, src.device)));
                let ws_ip = ws_i.as_ref().map_or(std::ptr::null_mut(), |t| t.data_ptr() as *mut i64);
                let rc = unsafe {
                    rtorch_reduce_all(
                        src.data_ptr(), vp, ip, ws_v.data_ptr(), ws_ip,
                        src.kind as i32, out_kind as i32, op, dim_sz, nparts,
                    )
                };
                assert_eq!(rc, 0, "rtorch_reduce_all({op}) failed: {rc}");
            } else {
                let rc = unsafe { rtorch_reduce_dim(src.data_ptr(), vp, ip, src.kind as i32, out_kind as i32, op, outer, dim_sz, inner) };
                assert_eq!(rc, 0, "rtorch_reduce_dim({op}) failed: {rc}");
            }
        } else {
            let sp = src.data_ptr();
            let vp = out_v.data_ptr();
            let ip = out_i.as_ref().map(|t| t.data_ptr() as *mut i64);
            for o in 0..outer {
                for inn in 0..inner {
                    let oi = o * inner + inn;
                    let base = o * dim_sz * inner + inn;
                    let mut acc = match op { 0 | 1 | 6 => 0.0, 7 => 1.0, 2 | 4 => f64::NEG_INFINITY, _ => f64::INFINITY };
                    let mut best = -1i64;
                    for k in 0..dim_sz {
                        let v = unsafe { cpu_load_f64(sp, base + k * inner, src.kind) };
                        match op {
                            0 | 1 => acc += v,
                            2 | 4 => {
                                let take = best < 0 || if v.is_nan() { !acc.is_nan() } else { !acc.is_nan() && v > acc };
                                if take { acc = v; best = k; }
                            }
                            3 | 5 => {
                                let take = best < 0 || if v.is_nan() { !acc.is_nan() } else { !acc.is_nan() && v < acc };
                                if take { acc = v; best = k; }
                            }
                            6 => if v != 0.0 { acc = 1.0; },
                            7 => if v == 0.0 { acc = 0.0; },
                            _ => {}
                        }
                    }
                    if op == 1 && dim_sz > 0 { acc /= dim_sz as f64; }
                    unsafe {
                        if op != 4 && op != 5 { cpu_store_f64(vp, oi, out_kind, acc); }
                        if let Some(ip) = ip { *ip.offset(oi as isize) = best.max(0); }
                    }
                }
            }
        }
        (out_v, out_i)
    }

    pub fn sum(&self, dtype: impl Into<Option<Kind>>) -> Self {
        let k = dtype.into().unwrap_or(self.kind);
        self.flatten(0, -1).reduce_dim_impl(0, false, 0, k, false).0
    }
    pub fn sum_dim_intlist(&self, dims: impl IntList, keepdim: bool, dtype: impl Into<Option<Kind>>) -> Self {
        let k = dtype.into().unwrap_or(self.kind);
        let mut ds: Vec<usize> = dims.to_dims().iter().map(|&d| self.norm_dim(d)).collect();
        ds.sort_unstable(); ds.dedup();
        let mut cur = self.shallow_clone();
        for &d in ds.iter().rev() {
            cur = cur.reduce_dim_impl(d as i64, keepdim, 0, k, false).0;
        }
        cur
    }
    pub fn mean(&self, dtype: impl Into<Option<Kind>>) -> Self {
        let k = dtype.into().unwrap_or(self.kind);
        self.flatten(0, -1).reduce_dim_impl(0, false, 1, k, false).0
    }
    pub fn mean_dim(&self, dims: impl IntList, keepdim: bool, dtype: impl Into<Option<Kind>>) -> Self {
        let k = dtype.into().unwrap_or(self.kind);
        let mut ds: Vec<usize> = dims.to_dims().iter().map(|&d| self.norm_dim(d)).collect();
        ds.sort_unstable(); ds.dedup();
        let mut cur = self.shallow_clone();
        for &d in ds.iter().rev() {
            cur = cur.reduce_dim_impl(d as i64, keepdim, 1, k, false).0;
        }
        cur
    }
    pub fn max(&self) -> Self { self.flatten(0, -1).reduce_dim_impl(0, false, 2, self.kind, false).0 }
    pub fn min(&self) -> Self { self.flatten(0, -1).reduce_dim_impl(0, false, 3, self.kind, false).0 }
    pub fn max_dim(&self, dim: i64, keepdim: bool) -> (Self, Self) {
        let (v, i) = self.reduce_dim_impl(dim, keepdim, 2, self.kind, true);
        (v, i.unwrap())
    }
    pub fn min_dim(&self, dim: i64, keepdim: bool) -> (Self, Self) {
        let (v, i) = self.reduce_dim_impl(dim, keepdim, 3, self.kind, true);
        (v, i.unwrap())
    }
    pub fn argmax(&self, dim: impl Into<Option<i64>>, keepdim: bool) -> Self {
        match dim.into() {
            Some(d) => self.reduce_dim_impl(d, keepdim, 4, Kind::Int64, true).1.unwrap(),
            None => self.flatten(0, -1).reduce_dim_impl(0, false, 4, Kind::Int64, true).1.unwrap(),
        }
    }
    pub fn argmin(&self, dim: impl Into<Option<i64>>, keepdim: bool) -> Self {
        match dim.into() {
            Some(d) => self.reduce_dim_impl(d, keepdim, 5, Kind::Int64, true).1.unwrap(),
            None => self.flatten(0, -1).reduce_dim_impl(0, false, 5, Kind::Int64, true).1.unwrap(),
        }
    }
    pub fn any(&self) -> Self { self.flatten(0, -1).reduce_dim_impl(0, false, 6, Kind::Bool, false).0 }
    pub fn all(&self) -> Self { self.flatten(0, -1).reduce_dim_impl(0, false, 7, Kind::Bool, false).0 }
    pub fn any_dim(&self, dim: i64, keepdim: bool) -> Self { self.reduce_dim_impl(dim, keepdim, 6, Kind::Bool, false).0 }
    pub fn all_dim(&self, dim: i64, keepdim: bool) -> Self { self.reduce_dim_impl(dim, keepdim, 7, Kind::Bool, false).0 }

    // ---- Softmax / LogSoftmax / Cumsum / TopK / Sort / LayerNorm ----

    fn softmax_impl(&self, dim: i64, dtype: Kind, log_mode: bool) -> Self {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let outer: i64 = src.shape[..d].iter().product();
        let dim_sz = src.shape[d];
        let inner: i64 = src.shape[d + 1..].iter().product();
        let out = Self::empty(&src.shape, (dtype, src.device));
        if out.numel() == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe { rtorch_softmax(src.data_ptr(), out.data_ptr(), src.kind as i32, dtype as i32, outer, dim_sz, inner, i32::from(log_mode)) };
            assert_eq!(rc, 0, "rtorch_softmax failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let dp = out.data_ptr();
            for o in 0..outer {
                for inn in 0..inner {
                    let base = o * dim_sz * inner + inn;
                    let mut mx = f64::NEG_INFINITY;
                    for k in 0..dim_sz { mx = mx.max(unsafe { cpu_load_f64(sp, base + k * inner, src.kind) }); }
                    let mut s = 0.0;
                    for k in 0..dim_sz { s += (unsafe { cpu_load_f64(sp, base + k * inner, src.kind) } - mx).exp(); }
                    let ls = s.ln();
                    for k in 0..dim_sz {
                        let v = unsafe { cpu_load_f64(sp, base + k * inner, src.kind) };
                        let r = if log_mode { v - mx - ls } else { (v - mx).exp() / s };
                        unsafe { cpu_store_f64(dp, base + k * inner, dtype, r); }
                    }
                }
            }
        }
        out
    }

    pub fn softmax(&self, dim: i64, dtype: Kind) -> Self { self.softmax_impl(dim, dtype, false) }
    pub fn log_softmax(&self, dim: i64, dtype: Kind) -> Self { self.softmax_impl(dim, dtype, true) }

    pub fn cumsum(&self, dim: i64, dtype: Kind) -> Self {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let out = Self::empty(&src.shape, (dtype, src.device));
        if src.numel() == 0 { return out; }
        if src.shape.len() == 1 {
            if src.device.is_cuda() {
                let n = src.numel() as i64;
                let n_blocks = (n + 255) / 256;
                if n_blocks <= 1 {
                    let rc = unsafe { rtorch_cumsum_blocks(src.data_ptr(), out.data_ptr(), std::ptr::null_mut(), src.kind as i32, dtype as i32, n) };
                    assert_eq!(rc, 0, "rtorch_cumsum_blocks failed: {rc}");
                } else {
                    let bsums = Self::empty([n_blocks], (dtype, src.device));
                    let rc = unsafe { rtorch_cumsum_blocks(src.data_ptr(), out.data_ptr(), bsums.data_ptr(), src.kind as i32, dtype as i32, n) };
                    assert_eq!(rc, 0, "rtorch_cumsum_blocks failed: {rc}");
                    let scanned = bsums.cumsum(0, dtype);
                    let rc2 = unsafe { rtorch_cumsum_add_offsets(out.data_ptr(), scanned.data_ptr(), dtype as i32, n) };
                    assert_eq!(rc2, 0, "rtorch_cumsum_add_offsets failed: {rc2}");
                }
            } else {
                let mut acc_i = 0i64;
                let mut acc_f = 0.0f64;
                for i in 0..src.numel() as i64 {
                    unsafe {
                        if dtype.is_float() { acc_f += cpu_load_f64(src.data_ptr(), i, src.kind); cpu_store_f64(out.data_ptr(), i, dtype, acc_f); }
                        else { acc_i += cpu_load_i64(src.data_ptr(), i, src.kind); cpu_store_i64(out.data_ptr(), i, dtype, acc_i); }
                    }
                }
            }
            return out;
        }
        let outer: i64 = src.shape[..d].iter().product();
        let dim_sz = src.shape[d];
        let inner: i64 = src.shape[d + 1..].iter().product();
        if src.device.is_cuda() {
            let rc = unsafe { rtorch_cumsum_dim(src.data_ptr(), out.data_ptr(), src.kind as i32, dtype as i32, outer, dim_sz, inner) };
            assert_eq!(rc, 0, "rtorch_cumsum_dim failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let dp = out.data_ptr();
            for o in 0..outer {
                for inn in 0..inner {
                    let base = o * dim_sz * inner + inn;
                    let mut acc_i = 0i64;
                    let mut acc_f = 0.0f64;
                    for k in 0..dim_sz {
                        unsafe {
                            if dtype.is_float() {
                                acc_f += cpu_load_f64(sp, base + k * inner, src.kind);
                                cpu_store_f64(dp, base + k * inner, dtype, acc_f);
                            } else {
                                acc_i += cpu_load_i64(sp, base + k * inner, src.kind);
                                cpu_store_i64(dp, base + k * inner, dtype, acc_i);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn cumprod(&self, dim: i64, dtype: Kind) -> Self {
        let d = self.norm_dim(dim);
        let src = self.contiguous();
        let outer: i64 = src.shape[..d].iter().product();
        let dim_sz = src.shape[d];
        let inner: i64 = src.shape[d + 1..].iter().product();
        let out = Self::empty(&src.shape, (dtype, src.device));
        if src.numel() == 0 { return out; }
        if src.device.is_cuda() {
            let rc = unsafe { rtorch_cumprod_dim(src.data_ptr(), out.data_ptr(), src.kind as i32, dtype as i32, outer, dim_sz, inner) };
            assert_eq!(rc, 0, "rtorch_cumprod_dim failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let dp = out.data_ptr();
            for o in 0..outer {
                for inn in 0..inner {
                    let base = o * dim_sz * inner + inn;
                    let mut acc_i = 1i64;
                    let mut acc_f = 1.0f64;
                    for k in 0..dim_sz {
                        unsafe {
                            if dtype.is_float() {
                                acc_f *= cpu_load_f64(sp, base + k * inner, src.kind);
                                cpu_store_f64(dp, base + k * inner, dtype, acc_f);
                            } else {
                                acc_i *= cpu_load_i64(sp, base + k * inner, src.kind);
                                cpu_store_i64(dp, base + k * inner, dtype, acc_i);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn topk(&self, k: i64, dim: i64, largest: bool, sorted: bool) -> (Self, Self) {
        let d = self.norm_dim(dim);
        if d == self.shape.len() - 1 && self.device.is_cuda() && k <= 64 {
            let src = self.contiguous();
            let dim_sz = src.shape[d];
            let outer = (src.numel() as i64) / dim_sz.max(1);
            let mut out_sh = src.shape.clone();
            out_sh[d] = k;
            let ov = Self::empty(&out_sh, (src.kind, src.device));
            let oi = Self::empty(&out_sh, (Kind::Int64, src.device));
            let rc = unsafe {
                rtorch_topk_last_smallk(src.data_ptr(), ov.data_ptr(), oi.data_ptr() as *mut i64, src.kind as i32, outer, dim_sz, k, i32::from(largest))
            };
            assert_eq!(rc, 0, "rtorch_topk_last_smallk failed: {rc}");
            return (ov, oi);
        }
        if d == self.shape.len() - 1
            && self.device.is_cuda()
            && !sorted
            && matches!(self.kind, Kind::Float | Kind::Half | Kind::BFloat16)
        {
            let src = self.contiguous();
            let dim_sz = src.shape[d];
            let outer = (src.numel() as i64) / dim_sz.max(1);
            let mut out_sh = src.shape.clone();
            out_sh[d] = k;
            let ov = Self::empty(&out_sh, (src.kind, src.device));
            let oi = Self::empty(&out_sh, (Kind::Int64, src.device));
            let rc = unsafe {
                rtorch_topk_last_radix(src.data_ptr(), ov.data_ptr(), oi.data_ptr() as *mut i64, src.kind as i32, outer, dim_sz, k, i32::from(largest))
            };
            assert_eq!(rc, 0, "rtorch_topk_last_radix failed: {rc}");
            return (ov, oi);
        }
        // General CPU fallback (for arbitrary dim or large k / sort)
        let dev = self.device;
        let last = self.shape.len() - 1;
        let transposed = if d != last { self.transpose(d as i64, last as i64) } else { self.shallow_clone() };
        let c = transposed.to_device(Device::Cpu).contiguous();
        let dim_sz = c.shape[last] as usize;
        let outer = (c.numel() as usize) / dim_sz.max(1);
        let ku = k as usize;
        let mut out_sh = c.shape.clone();
        out_sh[last] = k;
        let ov = Self::empty(&out_sh, (c.kind, Device::Cpu));
        let oi = Self::empty(&out_sh, (Kind::Int64, Device::Cpu));
        let sp = c.data_ptr();
        let vp = ov.data_ptr();
        let ip = oi.data_ptr() as *mut i64;
        let mut buf: Vec<(f64, i64)> = Vec::with_capacity(dim_sz);
        for r in 0..outer {
            buf.clear();
            let base = (r * dim_sz) as i64;
            for j in 0..dim_sz {
                buf.push((unsafe { cpu_load_f64(sp, base + j as i64, c.kind) }, j as i64));
            }
            buf.sort_by(|a, b| {
                let ord = if largest { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) };
                ord.then_with(|| a.1.cmp(&b.1))
            });
            for j in 0..ku {
                let (v, ix) = buf[j];
                unsafe {
                    cpu_store_f64(vp, (r * ku + j) as i64, c.kind, v);
                    *ip.add(r * ku + j) = ix;
                }
            }
        }
        let ov = ov.to_device(dev);
        let oi = oi.to_device(dev);
        if d != last { (ov.transpose(d as i64, last as i64), oi.transpose(d as i64, last as i64)) } else { (ov, oi) }
    }

    pub fn sort(&self, dim: i64, descending: bool) -> (Self, Self) {
        let d = self.norm_dim(dim);
        self.topk(self.shape[d], dim, descending, true)
    }

    pub fn layer_norm(
        &self,
        normalized_shape: impl AsRef<[i64]>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f64,
        _cudnn_enable: bool,
    ) -> Self {
        let norm_sz: i64 = normalized_shape.as_ref().iter().product();
        let src = self.contiguous();
        let outer = (src.numel() as i64) / norm_sz.max(1);
        let out = Self::empty(&src.shape, (src.kind, src.device));
        if out.numel() == 0 { return out; }
        let wc = weight.map(|w| w.to_device(src.device).to_kind(src.kind).contiguous());
        let bc = bias.map(|b| b.to_device(src.device).to_kind(src.kind).contiguous());
        if src.device.is_cuda() {
            let wp = wc.as_ref().map_or(std::ptr::null(), |t| t.data_ptr());
            let bp = bc.as_ref().map_or(std::ptr::null(), |t| t.data_ptr());
            let rc = unsafe { rtorch_layer_norm(src.data_ptr(), wp, bp, out.data_ptr(), src.kind as i32, outer, norm_sz, eps) };
            assert_eq!(rc, 0, "rtorch_layer_norm failed: {rc}");
        } else {
            let sp = src.data_ptr();
            let dp = out.data_ptr();
            let wp = wc.as_ref().map(|t| t.data_ptr());
            let bp = bc.as_ref().map(|t| t.data_ptr());
            for r in 0..outer {
                let base = r * norm_sz;
                let mut mean = 0.0;
                for j in 0..norm_sz { mean += unsafe { cpu_load_f64(sp, base + j, src.kind) }; }
                mean /= norm_sz as f64;
                let mut var = 0.0;
                for j in 0..norm_sz { let d = unsafe { cpu_load_f64(sp, base + j, src.kind) } - mean; var += d * d; }
                let inv = 1.0 / (var / norm_sz as f64 + eps).sqrt();
                for j in 0..norm_sz {
                    let mut v = (unsafe { cpu_load_f64(sp, base + j, src.kind) } - mean) * inv;
                    if let Some(p) = wp { v *= unsafe { cpu_load_f64(p, j, src.kind) }; }
                    if let Some(p) = bp { v += unsafe { cpu_load_f64(p, j, src.kind) }; }
                    unsafe { cpu_store_f64(dp, base + j, src.kind, v); }
                }
            }
        }
        out
    }

    // ---- GEMM / Matmul / BMM / Linear / SDPA ----

    fn gemm_3d(a: &Tensor, b: &Tensor) -> Self {
        assert_eq!(a.shape.len(), 3);
        assert_eq!(b.shape.len(), 3);
        assert_eq!(a.shape[0], b.shape[0]);
        assert_eq!(a.shape[2], b.shape[1]);
        let batch = a.shape[0];
        let m = a.shape[1];
        let k = a.shape[2];
        let n = b.shape[2];
        let kind = promote_kind(a.kind, b.kind);
        let a_k = a.to_kind(kind);
        let b_k = b.to_device(a.device).to_kind(kind);
        let out = Self::empty([batch, m, n], (kind, a.device));
        if out.numel() == 0 { return out; }

        if a.device.is_cuda() {
            // Detect zero-copy transposed 2D/3D layout to avoid extra .contiguous() copy on W.tr()!
            let (a_mat, ta, lda, sa) = if a_k.is_contiguous() {
                (a_k, 0, k, m * k)
            } else if a_k.stride[1] == 1 && a_k.stride[2] >= m && (batch == 1 || a_k.stride[0] == k * a_k.stride[2]) {
                let s2 = a_k.stride[2];
                let s0 = a_k.stride[0];
                (a_k, 1, s2, s0)
            } else {
                let ac = a_k.contiguous();
                (ac, 0, k, m * k)
            };
            let (b_mat, tb, ldb, sb) = if b_k.is_contiguous() {
                (b_k, 0, n, k * n)
            } else if b_k.stride[1] == 1 && b_k.stride[2] >= k && (batch == 1 || b_k.stride[0] == n * b_k.stride[2]) {
                let s2 = b_k.stride[2];
                let s0 = b_k.stride[0];
                (b_k, 1, s2, s0)
            } else {
                let bc = b_k.contiguous();
                (bc, 0, n, k * n)
            };
            let rc = unsafe {
                rtorch_gemm_batched(
                    a_mat.data_ptr(), ta, lda, sa,
                    b_mat.data_ptr(), tb, ldb, sb,
                    out.data_ptr(), n, m * n,
                    m, n, k, batch, kind as i32,
                )
            };
            assert_eq!(rc, 0, "rtorch_gemm_batched failed: rc={rc} (B={batch} M={m} N={n} K={k} kind={kind:?})");
            return out;
        }
        // CPU matmul fallback
        let ac = a_k.contiguous();
        let bc = b_k.contiguous();
        let ap = ac.data_ptr();
        let bp = bc.data_ptr();
        let cp = out.data_ptr();
        for bi in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0.0f64;
                    for kk in 0..k {
                        unsafe {
                            s += cpu_load_f64(ap, (bi * m + i) * k + kk, kind)
                               * cpu_load_f64(bp, (bi * k + kk) * n + j, kind);
                        }
                    }
                    unsafe { cpu_store_f64(cp, (bi * m + i) * n + j, kind, s); }
                }
            }
        }
        out
    }

    pub fn mm(&self, other: &Tensor) -> Self {
        assert_eq!(self.shape.len(), 2, "mm expects 2D lhs, got {:?}", self.shape);
        assert_eq!(other.shape.len(), 2, "mm expects 2D rhs, got {:?}", other.shape);
        Self::gemm_3d(&self.unsqueeze(0), &other.unsqueeze(0)).squeeze_dim(0)
    }

    pub fn bmm(&self, other: &Tensor) -> Self {
        Self::gemm_3d(self, other)
    }

    pub fn matmul(&self, other: &Tensor) -> Self {
        match (self.shape.len(), other.shape.len()) {
            (2, 2) => self.mm(other),
            (1, 1) => self.g_mul(other).sum(self.kind),
            (2, 1) => self.mm(&other.unsqueeze(1)).squeeze_dim(1),
            (1, 2) => self.unsqueeze(0).mm(other).squeeze_dim(0),
            (na, nb) => {
                // General batched matmul with broadcasting on leading dims
                let a = if na == 1 { self.unsqueeze(0) } else { self.shallow_clone() };
                let b = if nb == 1 { other.unsqueeze(1) } else { other.shallow_clone() };
                let a_lead = &a.shape[..a.shape.len() - 2];
                let b_lead = &b.shape[..b.shape.len() - 2];
                let lead = broadcast_shapes(a_lead, b_lead);
                let m = a.shape[a.shape.len() - 2];
                let k = a.shape[a.shape.len() - 1];
                let n = b.shape[b.shape.len() - 1];
                let batch = numel_of(&lead);
                let mut a_exp = lead.clone(); a_exp.extend_from_slice(&[m, k]);
                let mut b_exp = lead.clone(); b_exp.extend_from_slice(&[k, n]);
                let a3 = if b_lead.is_empty() && a.is_contiguous() {
                    // Fast path: [..., M, K] @ [K, N] -> single 2D GEMM!
                    let y2 = a.view([batch * m, k]).mm(&b);
                    let mut out_sh = lead;
                    if na > 1 { out_sh.push(m); }
                    if nb > 1 { out_sh.push(n); }
                    return y2.view(out_sh);
                } else {
                    a.expand(&a_exp, false).reshape([batch, m, k])
                };
                let b3 = b.expand(&b_exp, false).reshape([batch, k, n]);
                let y3 = Self::gemm_3d(&a3, &b3);
                let mut out_sh = lead;
                if na > 1 { out_sh.push(m); }
                if nb > 1 { out_sh.push(n); }
                y3.view(out_sh)
            }
        }
    }

    pub fn linear<T: Borrow<Tensor>>(&self, weight: &Tensor, bias: Option<T>) -> Self {
        let y = self.matmul(&weight.tr());
        match bias {
            Some(b) => y.g_add(b.borrow()),
            None => y,
        }
    }

    pub fn scaled_dot_product_attention<T: Borrow<Tensor>>(
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attn_mask: Option<T>,
        _dropout_p: f64,
        is_causal: bool,
        scale: impl Into<Option<f64>>,
        enable_gqa: bool,
    ) -> Self {
        let nd = query.shape.len();
        assert!(nd >= 2);
        let (key_eff, val_eff) = if enable_gqa && nd >= 3 && query.shape[nd - 3] != key.shape[nd - 3] {
            let h_dim = nd - 3;
            let qh = query.shape[h_dim];
            let kh = key.shape[h_dim];
            assert!(kh > 0 && qh % kh == 0, "SDPA enable_gqa: q_heads={qh} not divisible by kv_heads={kh}");
            let rep = qh / kh;
            let expand_kv = |t: &Tensor| -> Tensor {
                let mut exp_sh = Vec::with_capacity(t.shape.len() + 1);
                exp_sh.extend_from_slice(&t.shape[..=h_dim]);
                exp_sh.push(rep);
                exp_sh.extend_from_slice(&t.shape[h_dim + 1..]);
                let mut out_sh = t.shape.clone();
                out_sh[h_dim] = qh;
                t.unsqueeze((h_dim + 1) as i64).expand(&exp_sh, false).contiguous().view(out_sh)
            };
            (expand_kv(key), expand_kv(value))
        } else {
            (key.shallow_clone(), value.shallow_clone())
        };
        let d = query.shape[nd - 1] as f64;
        let sc = scale.into().unwrap_or(1.0 / d.sqrt());
        let lq = query.shape[nd - 2];
        let lk = key_eff.shape[nd - 2];
        let bh: i64 = query.shape[..nd - 2].iter().product::<i64>().max(1);
        let kt = key_eff.to_kind(Kind::Float).transpose(-2, -1);
        let vf = val_eff.to_kind(Kind::Float);
        let qf = query.to_kind(Kind::Float);
        let mask_ref = attn_mask.as_ref().map(|m| m.borrow());

        // Cap intermediate score matrix to <= 64 MiB via query-axis tiling (O(N) memory for ViT 8649x8649!)
        let elem_bytes = bh * lk * 4;
        let full_bytes = elem_bytes.saturating_mul(lq);
        let max_tile_bytes: i64 = 64 << 20;
        let q_tile = if full_bytes <= max_tile_bytes {
            lq
        } else {
            (max_tile_bytes / elem_bytes.max(1)).clamp(16, 512).min(lq)
        };

        let run_tile = |q_sub: &Tensor, q0: i64, qn: i64| -> Tensor {
            let mut scores = q_sub.matmul(&kt).g_mul_scalar(sc);
            if is_causal {
                let r = Self::arange_start(q0, q0 + qn, (Kind::Int64, query.device)).unsqueeze(1);
                let c = Self::arange(lk, (Kind::Int64, query.device)).unsqueeze(0);
                let mask = c.gt_tensor(&r);
                scores = scores.masked_fill(&mask, f64::NEG_INFINITY);
            }
            if let Some(mb) = mask_ref {
                let m_sub = if mb.shape.len() >= 2 && mb.shape[mb.shape.len() - 2] == lq {
                    mb.narrow((mb.shape.len() - 2) as i64, q0, qn)
                } else {
                    mb.shallow_clone()
                };
                if m_sub.kind == Kind::Bool {
                    scores = scores.masked_fill(&m_sub.logical_not(), f64::NEG_INFINITY);
                } else {
                    scores = scores.g_add(&m_sub);
                }
            }
            let probs = scores.softmax(-1, Kind::Float);
            probs.matmul(&vf).to_kind(query.kind)
        };

        if q_tile >= lq {
            return run_tile(&qf, 0, lq);
        }
        let mut out_sh = query.shape.clone();
        out_sh[nd - 1] = value.shape[value.shape.len() - 1];
        let out = Self::empty(&out_sh, (query.kind, query.device));
        let mut q0 = 0i64;
        while q0 < lq {
            let qn = q_tile.min(lq - q0);
            let tile_out = run_tile(&qf.narrow((nd - 2) as i64, q0, qn), q0, qn);
            let mut dst = out.narrow((nd - 2) as i64, q0, qn);
            dst.copy_(&tile_out);
            q0 += qn;
        }
        out
    }

    pub fn embedding(weight: &Tensor, indices: &Tensor, _padding_idx: i64, _scale_grad: bool, _sparse: bool) -> Self {
        let flat = indices.flatten(0, -1);
        let gathered = weight.index_select(0, &flat);
        let mut out_sh = indices.shape.clone();
        out_sh.push(weight.shape[1]);
        gathered.view(out_sh)
    }
}

// Accurate Abramowitz-Stegun erf for CPU gelu fallback
fn libm_erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    sign * y
}

// ---- Standard Rust operator overloads (matching tch ergonomics) ----

macro_rules! impl_bin_ops {
    ($trait:ident, $fn_name:ident, $method:ident, $smethod:ident) => {
        impl $trait<&Tensor> for &Tensor { type Output = Tensor; fn $fn_name(self, rhs: &Tensor) -> Tensor { self.$method(rhs) } }
        impl $trait<Tensor> for &Tensor { type Output = Tensor; fn $fn_name(self, rhs: Tensor) -> Tensor { self.$method(&rhs) } }
        impl $trait<&Tensor> for Tensor { type Output = Tensor; fn $fn_name(self, rhs: &Tensor) -> Tensor { self.$method(rhs) } }
        impl $trait<Tensor> for Tensor { type Output = Tensor; fn $fn_name(self, rhs: Tensor) -> Tensor { self.$method(&rhs) } }
        impl $trait<f64> for &Tensor { type Output = Tensor; fn $fn_name(self, rhs: f64) -> Tensor { self.$smethod(rhs) } }
        impl $trait<f64> for Tensor { type Output = Tensor; fn $fn_name(self, rhs: f64) -> Tensor { self.$smethod(rhs) } }
        impl $trait<i64> for &Tensor { type Output = Tensor; fn $fn_name(self, rhs: i64) -> Tensor { self.$smethod(rhs) } }
        impl $trait<i64> for Tensor { type Output = Tensor; fn $fn_name(self, rhs: i64) -> Tensor { self.$smethod(rhs) } }
    };
}

impl_bin_ops!(Add, add, g_add, g_add_scalar);
impl_bin_ops!(Sub, sub, g_sub, g_sub_scalar);
impl_bin_ops!(Mul, mul, g_mul, g_mul_scalar);
impl_bin_ops!(Div, div, g_div, g_div_scalar);

impl Neg for &Tensor { type Output = Tensor; fn neg(self) -> Tensor { Tensor::neg(self) } }
impl Neg for Tensor { type Output = Tensor; fn neg(self) -> Tensor { Tensor::neg(&self) } }

// Scalar on LHS (e.g. `1.0 - &t`, `2.0 * &t`) — f64 only to keep unsuffixed float literals unambiguous
impl Sub<&Tensor> for f64 { type Output = Tensor; fn sub(self, rhs: &Tensor) -> Tensor { Tensor::full([1], self, (rhs.kind, rhs.device)).g_sub(rhs) } }
impl Sub<Tensor> for f64 { type Output = Tensor; fn sub(self, rhs: Tensor) -> Tensor { Tensor::full([1], self, (rhs.kind, rhs.device)).g_sub(&rhs) } }

#[cfg(test)]
mod topk_radix_tests {
    use super::*;

    #[test]
    fn gpu_radix_topk_matches_cpu_with_ties_infs_nans() {
        let dev = Device::Cuda(0);
        let rows = 6usize;
        let cols = 2560usize;
        let mut data = vec![0.0f32; rows * cols];
        let mut s = 0x12345678u32;
        for r in 0..rows {
            for c in 0..cols {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                data[r * cols + c] = if r == 0 {
                    // Heavy ties
                    ((s % 17) as i32 - 8) as f32 * 0.5
                } else if r == 1 {
                    // Mixed -inf, +inf, -0.0, +0.0, NaN
                    match c % 11 {
                        0 => f32::NEG_INFINITY,
                        1 => f32::INFINITY,
                        2 => -0.0f32,
                        3 => 0.0f32,
                        4 if c < 30 => f32::NAN,
                        _ => ((s as i32) as f32) * 1e-7,
                    }
                } else {
                    ((s as i32) as f32) * 1e-6
                };
            }
        }
        let cpu = Tensor::from_slice(&data).view([rows as i64, cols as i64]);
        let gpu = cpu.to_device(dev);
        for &(k, largest) in &[(128i64, true), (512, true), (2048, true), (2560, true), (512, false)] {
            let (gv, gi) = gpu.topk(k, -1, largest, false);
            let (cv, ci) = cpu.topk(k, -1, largest, true);
            let gvv = Vec::<f32>::try_from(gv.to_device(Device::Cpu)).unwrap();
            let gii = Vec::<i64>::try_from(gi.to_device(Device::Cpu)).unwrap();
            let cvv = Vec::<f32>::try_from(&cv).unwrap();
            let cii = Vec::<i64>::try_from(&ci).unwrap();
            let ku = k as usize;
            for r in 0..rows {
                let mut g_idx = gii[r * ku..(r + 1) * ku].to_vec();
                let mut c_idx = cii[r * ku..(r + 1) * ku].to_vec();
                g_idx.sort_unstable();
                c_idx.sort_unstable();
                assert_eq!(g_idx, c_idx, "index set mismatch row={r} k={k} largest={largest}");
                // Every returned (val, idx) must match input
                for j in 0..ku {
                    let ix = gii[r * ku + j] as usize;
                    let a = gvv[r * ku + j];
                    let b = data[r * cols + ix];
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                            "value mismatch row={r} j={j} got={a} expected={b}");
                }
                let _ = &cvv;
            }
        }
    }

    #[test]
    fn gpu_index_copy_and_index_add_match_cpu() {
        let dev = Device::Cuda(0);
        // 1) index_copy_: aligned 16B inner (BF16 [128, 512] — exact DS41 window shape) & unaligned inner (u8 [16, 7])
        let dst_cpu = Tensor::zeros([128, 512], (Kind::BFloat16, Device::Cpu));
        let src_vals: Vec<f32> = (0..12 * 512).map(|i| ((i % 97) as f32 - 48.0) * 0.25).collect();
        let src_cpu = Tensor::from_slice(&src_vals).view([12, 512]).to_kind(Kind::BFloat16);
        let idx_cpu = Tensor::from_slice(&[5i64, 0, 127, 42, 17, 100, 3, 88, 64, 19, 77, 11]);
        let mut dst_g = dst_cpu.to_device(dev);
        dst_g.index_copy_(0, &idx_cpu.to_device(dev), &src_cpu.to_device(dev));
        let mut dst_c = dst_cpu.copy();
        dst_c.index_copy_(0, &idx_cpu, &src_cpu);
        assert!(dst_g.to_device(Device::Cpu).equal(&dst_c), "index_copy_ BF16 [128, 512] mismatch");

        let dst_u8 = Tensor::zeros([16, 7], (Kind::Uint8, Device::Cpu));
        let src_u8 = Tensor::arange(28i64, (Kind::Uint8, Device::Cpu)).view([4, 7]);
        let idx_u8 = Tensor::from_slice(&[15i64, 2, 9, 0]);
        let mut g_u8 = dst_u8.to_device(dev);
        g_u8.index_copy_(0, &idx_u8.to_device(dev), &src_u8.to_device(dev));
        let mut c_u8 = dst_u8.copy();
        c_u8.index_copy_(0, &idx_u8, &src_u8);
        assert!(g_u8.to_device(Device::Cpu).equal(&c_u8), "index_copy_ u8 [16, 7] mismatch");

        // 2) index_add with duplicate indices (atomic accumulation) on F32 & BF16
        let base = Tensor::ones([6, 8], (Kind::Float, Device::Cpu));
        let add_src = Tensor::arange(40i64, (Kind::Float, Device::Cpu)).view([5, 8]).g_mul_scalar(0.5);
        let dup_idx = Tensor::from_slice(&[1i64, 3, 1, 5, 1]);
        let c_res = base.index_add(0, &dup_idx, &add_src);
        let g_res = base.to_device(dev).index_add(0, &dup_idx.to_device(dev), &add_src.to_device(dev)).to_device(Device::Cpu);
        let diff = f64::try_from((&c_res - &g_res).abs().max()).unwrap();
        assert!(diff < 1e-5, "index_add F32 diff={diff}");
    }

    #[test]
    fn gpu_nonzero_reduce_all_inplace_cumsum_and_gqa() {
        let dev = Device::Cuda(0);
        // 1) 2-pass GPU nonzero (1D large, 2D, and all-zero)
        let n = 20000i64;
        let flags_vec: Vec<i64> = (0..n).map(|i| if i % 13 == 0 || i == n - 1 { 1 } else { 0 }).collect();
        let t1_c = Tensor::from_slice(&flags_vec).ne(0);
        let nz1_c = t1_c.nonzero();
        let nz1_g = t1_c.to_device(dev).nonzero().to_device(Device::Cpu);
        assert!(nz1_g.equal(&nz1_c), "nonzero 1D mismatch");

        let t2_c = Tensor::from_slice(&[0i64, 1, 0, 2, 0, 0, 3, 4, 0, 0, 5, 0]).view([3, 4]);
        let nz2_c = t2_c.nonzero();
        let nz2_g = t2_c.to_device(dev).nonzero().to_device(Device::Cpu);
        assert!(nz2_g.equal(&nz2_c), "nonzero 2D mismatch");

        let z_g = Tensor::zeros([1024], (Kind::Bool, dev)).nonzero();
        assert_eq!(z_g.size(), vec![0, 1]);

        // 2) Multi-block reduce_all (dim_sz > 4096): sum, mean, max, min, argmax, any, all
        let big_vals: Vec<f32> = (0..12345).map(|i| ((i * 37) % 1009) as f32 * 0.01 - 5.0).collect();
        let big_c = Tensor::from_slice(&big_vals);
        let big_g = big_c.to_device(dev);
        assert!((f64::try_from(big_g.sum(Kind::Float)).unwrap() - f64::try_from(big_c.sum(Kind::Float)).unwrap()).abs() < 1e-2);
        assert!((f64::try_from(big_g.mean(Kind::Float)).unwrap() - f64::try_from(big_c.mean(Kind::Float)).unwrap()).abs() < 1e-4);
        assert_eq!(f64::try_from(big_g.max()).unwrap(), f64::try_from(big_c.max()).unwrap());
        assert_eq!(f64::try_from(big_g.min()).unwrap(), f64::try_from(big_c.min()).unwrap());
        assert_eq!(i64::try_from(big_g.argmax(None, false)).unwrap(), i64::try_from(big_c.argmax(None, false)).unwrap());
        assert_eq!(i64::try_from(t1_c.to_device(dev).sum(Kind::Int64)).unwrap(), i64::try_from(t1_c.sum(Kind::Int64)).unwrap());
        assert!(bool::try_from(t1_c.to_device(dev).any()).unwrap());
        assert!(!bool::try_from(t1_c.to_device(dev).all()).unwrap());

        // 3) True in-place ops & masked_fill / masked_fill_ & broadcast copy_
        let mut x = Tensor::arange(16i64, (Kind::Float, dev)).view([4, 4]);
        let ptr0 = x.data_ptr();
        x.g_add_scalar_(1.0);
        x.g_mul_scalar_(2.0);
        x.clamp_(Some(4.0f64), Some(20.0f64));
        let bias = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).to_device(dev).view([1, 4]);
        x.add_(&bias);
        let mask = x.gt(15.0);
        x.masked_fill_(&mask, -1.0);
        assert_eq!(x.data_ptr(), ptr0, "in-place ops must preserve storage pointer");
        let got = Vec::<f32>::try_from(x.to_device(Device::Cpu).view([-1])).unwrap();
        let exp: Vec<f32> = (0..16).map(|i| {
            let v = (((i as f32) + 1.0) * 2.0).clamp(4.0, 20.0) + ((i % 4) as f32 + 1.0);
            if v > 15.0 { -1.0 } else { v }
        }).collect();
        assert_eq!(got, exp, "in-place op sequence mismatch");

        let mut bc = Tensor::zeros([3, 4], (Kind::Float, dev));
        bc.copy_(&Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0]).to_device(dev).view([1, 4]));
        let bc_v = Vec::<f32>::try_from(bc.to_device(Device::Cpu).view([-1])).unwrap();
        assert_eq!(bc_v, vec![10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0]);

        // 4) N-D cumsum along dim=0 and dim=1
        let m_c = Tensor::arange(12i64, (Kind::Int64, Device::Cpu)).view([3, 4]);
        let m_g = m_c.to_device(dev);
        assert!(m_g.cumsum(0, Kind::Int64).to_device(Device::Cpu).equal(&m_c.cumsum(0, Kind::Int64)));
        assert!(m_g.cumsum(1, Kind::Int64).to_device(Device::Cpu).equal(&m_c.cumsum(1, Kind::Int64)));

        // 5) SDPA with enable_gqa = true (4 Q heads, 2 KV heads)
        let q = Tensor::randn([1, 4, 6, 8], (Kind::Float, dev));
        let k = Tensor::randn([1, 2, 6, 8], (Kind::Float, dev));
        let v = Tensor::randn([1, 2, 6, 8], (Kind::Float, dev));
        let out_gqa = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, true, None, true);
        let k_rep = Tensor::cat(&[k.narrow(1, 0, 1), k.narrow(1, 0, 1), k.narrow(1, 1, 1), k.narrow(1, 1, 1)], 1);
        let v_rep = Tensor::cat(&[v.narrow(1, 0, 1), v.narrow(1, 0, 1), v.narrow(1, 1, 1), v.narrow(1, 1, 1)], 1);
        let out_ref = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k_rep, &v_rep, None, 0.0, true, None, false);
        let gqa_diff = f64::try_from((&out_gqa - &out_ref).abs().max()).unwrap();
        assert!(gqa_diff < 1e-5, "SDPA enable_gqa diff={gqa_diff}");

        // 6) Exact IEEE division in CUDA softmax (exp(v - mx) / sum, NOT exp(v - mx) * (1 / sum)):
        // regression guard for ratio-2 KV compressor 1-ULP boundary drift (prose c1 bit-exactness).
        // Compare GPU softmax against GPU exp(x - mx) / sum(exp(x - mx)) so expf is identical and any 1/sum multiply fails!
        let sm_vals: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.371 - 2.1).sin() * 1.9).collect();
        let sm_in = Tensor::from_slice(&sm_vals).view([2, 2, 256]).to_device(dev);
        let sm_got = Vec::<f32>::try_from(sm_in.softmax(1, Kind::Float).to_device(Device::Cpu).view([-1])).unwrap();
        let sm_mx = sm_in.max_dim(1, true).0;
        let sm_ex = (&sm_in - &sm_mx).exp();
        let sm_ref = Vec::<f32>::try_from((&sm_ex / sm_ex.sum_dim_intlist([1].as_slice(), true, Kind::Float)).to_device(Device::Cpu).view([-1])).unwrap();
        assert_eq!(
            sm_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sm_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "k_softmax_small must match exact IEEE exp(x-mx)/sum bitwise"
        );
        // Also test k_softmax (n > 64) exact IEEE division
        let big_raw: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.137 - 4.2).sin() * 2.3).collect();
        let big_in = Tensor::from_slice(&big_raw).view([1, 128]).to_device(dev);
        let big_got = Vec::<f32>::try_from(big_in.softmax(1, Kind::Float).to_device(Device::Cpu).view([-1])).unwrap();
        let big_ex = (&big_in - big_in.max_dim(1, true).0).exp();
        let big_ref = Vec::<f32>::try_from((&big_ex / big_ex.sum_dim_intlist([1].as_slice(), true, Kind::Float)).to_device(Device::Cpu).view([-1])).unwrap();
        for (i, (&g, &r)) in big_got.iter().zip(big_ref.iter()).enumerate() {
            let ulp = (g.to_bits() as i64 - r.to_bits() as i64).abs();
            assert!(ulp <= 1, "k_softmax idx={i}: got={g} ref={r} ulp={ulp}");
        }
    }
}
impl Add<&Tensor> for f64 { type Output = Tensor; fn add(self, rhs: &Tensor) -> Tensor { rhs.g_add_scalar(self) } }
impl Add<Tensor> for f64 { type Output = Tensor; fn add(self, rhs: Tensor) -> Tensor { rhs.g_add_scalar(self) } }
impl Mul<&Tensor> for f64 { type Output = Tensor; fn mul(self, rhs: &Tensor) -> Tensor { rhs.g_mul_scalar(self) } }
impl Mul<Tensor> for f64 { type Output = Tensor; fn mul(self, rhs: Tensor) -> Tensor { rhs.g_mul_scalar(self) } }
impl Div<&Tensor> for f64 { type Output = Tensor; fn div(self, rhs: &Tensor) -> Tensor { Tensor::full([1], self, (rhs.kind, rhs.device)).g_div(rhs) } }
impl Div<Tensor> for f64 { type Output = Tensor; fn div(self, rhs: Tensor) -> Tensor { Tensor::full([1], self, (rhs.kind, rhs.device)).g_div(&rhs) } }
