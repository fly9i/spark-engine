// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust GPU/CPU Tensor container, zero-copy views, strides, host/device transfers, and conversions.

use super::alloc;
use super::kind::Element;
use super::safetensors;
use super::{Device, Kind, TchError};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

extern "C" {
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: i32, stream: *mut c_void) -> i32;
    fn cudaMemsetAsync(dst: *mut c_void, value: i32, count: usize, stream: *mut c_void) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    fn rs_current_stream() -> *mut c_void;
    fn rtorch_strided_copy(
        src: *const c_void, dst: *mut c_void,
        dims: *const i64, s_str: *const i64, d_str: *const i64,
        ndim: i32, src_kind: i32, dst_kind: i32, n: i64,
    ) -> i32;
    fn rtorch_cast_contig(src: *const c_void, dst: *mut c_void, src_kind: i32, dst_kind: i32, n: i64) -> i32;
}

const MEMCPY_H2D: i32 = 1;
const MEMCPY_D2H: i32 = 2;
const MEMCPY_D2D: i32 = 3;

#[derive(Debug)]
pub(crate) enum StorageKind {
    CpuVec(Vec<u8>),
    CpuPinned { ptr: *mut c_void, bytes: usize },
    CudaOwned { ptr: *mut c_void, bytes: usize },
    Borrowed { ptr: *mut c_void, bytes: usize, device: Device },
}

unsafe impl Send for StorageKind {}
unsafe impl Sync for StorageKind {}

#[derive(Debug)]
pub(crate) struct Storage {
    pub(crate) inner: StorageKind,
}

impl Storage {
    pub(crate) fn ptr(&self) -> *mut c_void {
        match &self.inner {
            StorageKind::CpuVec(v) => v.as_ptr() as *mut c_void,
            StorageKind::CpuPinned { ptr, .. } => *ptr,
            StorageKind::CudaOwned { ptr, .. } => *ptr,
            StorageKind::Borrowed { ptr, .. } => *ptr,
        }
    }
    pub(crate) fn device(&self) -> Device {
        match &self.inner {
            StorageKind::CpuVec(_) | StorageKind::CpuPinned { .. } => Device::Cpu,
            StorageKind::CudaOwned { .. } => Device::Cuda(0),
            StorageKind::Borrowed { device, .. } => *device,
        }
    }
    pub(crate) fn is_pinned(&self) -> bool {
        matches!(self.inner, StorageKind::CpuPinned { .. })
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        match self.inner {
            StorageKind::CpuPinned { ptr, .. } => alloc::pinned_free(ptr),
            StorageKind::CudaOwned { ptr, .. } => alloc::cuda_free(ptr),
            StorageKind::CpuVec(_) | StorageKind::Borrowed { .. } => {}
        }
    }
}

pub(crate) fn contig_strides(shape: &[i64]) -> Vec<i64> {
    let mut s = vec![1i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1].max(1);
    }
    s
}

pub(crate) fn numel_of(shape: &[i64]) -> i64 {
    shape.iter().product::<i64>()
}

pub struct Tensor {
    pub(crate) storage: Arc<Storage>,
    pub(crate) shape: Vec<i64>,
    pub(crate) stride: Vec<i64>,
    pub(crate) offset_el: i64,
    pub(crate) kind: Kind,
    pub(crate) device: Device,
}

unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor(shape={:?}, kind={:?}, device={:?})", self.shape, self.kind, self.device)
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        self.shallow_clone()
    }
}

impl Tensor {
    pub fn new() -> Self {
        Self::empty([0], (Kind::Float, Device::Cpu))
    }

    pub fn shallow_clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            shape: self.shape.clone(),
            stride: self.stride.clone(),
            offset_el: self.offset_el,
            kind: self.kind,
            device: self.device,
        }
    }

    pub fn f_empty(shape: impl super::ops::IntList, options: (Kind, Device)) -> Result<Self, TchError> {
        let shape = shape.to_dims();
        let (kind, device) = options;
        let n = numel_of(&shape);
        let bytes = (n.max(0) as usize) * kind.elt_size_in_bytes();
        let inner = match device {
            Device::Cpu => StorageKind::CpuVec(vec![0u8; bytes]),
            Device::Cuda(_) => {
                let (ptr, cap) = alloc::cuda_alloc(bytes)?;
                StorageKind::CudaOwned { ptr, bytes: cap }
            }
        };
        let stride = contig_strides(&shape);
        Ok(Self {
            storage: Arc::new(Storage { inner }),
            shape,
            stride,
            offset_el: 0,
            kind,
            device,
        })
    }

    pub fn empty(shape: impl super::ops::IntList, options: (Kind, Device)) -> Self {
        Self::f_empty(shape, options).expect("Tensor::empty failed")
    }

    pub fn empty_like(&self) -> Self {
        Self::empty(self.shape.as_slice(), (self.kind, self.device))
    }

    pub fn zeros(shape: impl super::ops::IntList, options: (Kind, Device)) -> Self {
        let mut t = Self::empty(shape, options);
        let _ = t.zero_();
        t
    }

    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape.as_slice(), (self.kind, self.device))
    }

    pub fn ones(shape: impl super::ops::IntList, options: (Kind, Device)) -> Self {
        let mut t = Self::empty(shape, options);
        let _ = t.fill_(1.0);
        t
    }

    pub fn full(shape: impl super::ops::IntList, val: impl Into<super::ops::Scalar>, options: (Kind, Device)) -> Self {
        let mut t = Self::empty(shape, options);
        let _ = t.fill_(val);
        t
    }

    pub unsafe fn from_blob(
        data: *const u8,
        shape: &[i64],
        strides: &[i64],
        kind: Kind,
        device: Device,
    ) -> Self {
        let sh = shape.to_vec();
        let st = if strides.is_empty() { contig_strides(&sh) } else { strides.to_vec() };
        let bytes = (numel_of(&sh).max(0) as usize) * kind.elt_size_in_bytes();
        Self {
            storage: Arc::new(Storage {
                inner: StorageKind::Borrowed { ptr: data as *mut c_void, bytes, device },
            }),
            shape: sh,
            stride: st,
            offset_el: 0,
            kind,
            device,
        }
    }

    pub fn from_slice<T: Element>(data: &[T]) -> Self {
        let t = Self::empty([data.len() as i64], (T::KIND, Device::Cpu));
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    t.data_ptr() as *mut u8,
                    std::mem::size_of_val(data),
                );
            }
        }
        t
    }

    pub fn from_slice2<T: Element, S: AsRef<[T]>>(rows: &[S]) -> Self {
        let r = rows.len() as i64;
        let c = rows.first().map_or(0, |x| x.as_ref().len()) as i64;
        let mut flat = Vec::with_capacity((r * c) as usize);
        for row in rows {
            flat.extend_from_slice(row.as_ref());
        }
        Self::from_slice(&flat).view([r, c])
    }

    pub fn read_safetensors<P: AsRef<Path>>(path: P) -> Result<Vec<(String, Tensor)>, TchError> {
        safetensors::read_safetensors(path)
    }

    pub fn write_safetensors<S: AsRef<str>, T: std::borrow::Borrow<Tensor>, P: AsRef<Path>>(
        tensors: &[(S, T)],
        path: P,
    ) -> Result<(), TchError> {
        safetensors::write_safetensors(tensors, path)
    }

    // ---- Metadata & raw pointers ----

    pub fn size(&self) -> Vec<i64> {
        self.shape.clone()
    }
    pub fn stride(&self) -> Vec<i64> {
        self.stride.clone()
    }
    pub fn dim(&self) -> usize {
        self.shape.len()
    }
    pub fn numel(&self) -> usize {
        numel_of(&self.shape).max(0) as usize
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn device(&self) -> Device {
        self.device
    }

    pub fn data_ptr(&self) -> *mut c_void {
        let base = self.storage.ptr() as *mut u8;
        let byte_off = (self.offset_el as isize) * (self.kind.elt_size_in_bytes() as isize);
        unsafe { base.offset(byte_off) as *mut c_void }
    }

    /// Storage base pointer (matches AllocState key for rs_tensor_record_stream / spark_tensor_record_current_stream).
    pub fn as_ptr(&self) -> *mut c_void {
        self.storage.ptr()
    }

    pub fn is_contiguous(&self) -> bool {
        if self.numel() <= 1 {
            return true;
        }
        let mut expected = 1i64;
        for i in (0..self.shape.len()).rev() {
            let d = self.shape[i];
            if d == 1 {
                continue;
            }
            if self.stride[i] != expected {
                return false;
            }
            expected *= d;
        }
        true
    }

    // ---- Zero-copy view & shape operations ----

    pub(crate) fn norm_dim(&self, dim: i64) -> usize {
        let nd = self.shape.len() as i64;
        let d = if dim < 0 { dim + nd } else { dim };
        assert!(d >= 0 && d < nd, "dim {dim} out of range for shape {:?}", self.shape);
        d as usize
    }

    pub fn narrow(&self, dim: i64, start: i64, length: i64) -> Self {
        let d = self.norm_dim(dim);
        let s = if start < 0 { start + self.shape[d] } else { start };
        assert!(s >= 0 && length >= 0 && s + length <= self.shape[d],
            "narrow(dim={dim}, start={start}, len={length}) out of bounds for {:?}", self.shape);
        let mut shape = self.shape.clone();
        shape[d] = length;
        Self {
            storage: Arc::clone(&self.storage),
            shape,
            stride: self.stride.clone(),
            offset_el: self.offset_el + s * self.stride[d],
            kind: self.kind,
            device: self.device,
        }
    }

    pub fn slice(&self, dim: i64, start: impl Into<Option<i64>>, end: impl Into<Option<i64>>, step: i64) -> Self {
        assert!(step > 0, "slice step must be > 0");
        let d = self.norm_dim(dim);
        let dim_sz = self.shape[d];
        let mut s = start.into().unwrap_or(0);
        let mut e = end.into().unwrap_or(dim_sz);
        if s < 0 { s += dim_sz; }
        if e < 0 { e += dim_sz; }
        s = s.clamp(0, dim_sz);
        e = e.clamp(s, dim_sz);
        let len = if e <= s { 0 } else { (e - s + step - 1) / step };
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        shape[d] = len;
        stride[d] *= step;
        Self {
            storage: Arc::clone(&self.storage),
            shape,
            stride,
            offset_el: self.offset_el + s * self.stride[d],
            kind: self.kind,
            device: self.device,
        }
    }

    pub fn select(&self, dim: i64, index: i64) -> Self {
        let d = self.norm_dim(dim);
        let idx = if index < 0 { index + self.shape[d] } else { index };
        assert!(idx >= 0 && idx < self.shape[d], "select({dim}, {index}) out of bounds for {:?}", self.shape);
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        let off = self.offset_el + idx * stride[d];
        shape.remove(d);
        stride.remove(d);
        Self {
            storage: Arc::clone(&self.storage),
            shape,
            stride,
            offset_el: off,
            kind: self.kind,
            device: self.device,
        }
    }

    pub fn get(&self, index: i64) -> Self {
        self.select(0, index)
    }

    pub fn unsqueeze(&self, dim: i64) -> Self {
        let nd = (self.shape.len() + 1) as i64;
        let d = if dim < 0 { dim + nd } else { dim };
        assert!(d >= 0 && d < nd, "unsqueeze({dim}) out of range for {:?}", self.shape);
        let d = d as usize;
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        let st = if d < self.shape.len() { self.stride[d] * self.shape[d].max(1) } else { 1 };
        shape.insert(d, 1);
        stride.insert(d, st);
        Self {
            storage: Arc::clone(&self.storage),
            shape,
            stride,
            offset_el: self.offset_el,
            kind: self.kind,
            device: self.device,
        }
    }

    pub fn squeeze(&self) -> Self {
        let mut shape = Vec::new();
        let mut stride = Vec::new();
        for (&d, &s) in self.shape.iter().zip(&self.stride) {
            if d != 1 { shape.push(d); stride.push(s); }
        }
        Self { storage: Arc::clone(&self.storage), shape, stride, offset_el: self.offset_el, kind: self.kind, device: self.device }
    }

    pub fn squeeze_dim(&self, dim: i64) -> Self {
        let d = self.norm_dim(dim);
        if self.shape[d] != 1 { return self.shallow_clone(); }
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        shape.remove(d);
        stride.remove(d);
        Self { storage: Arc::clone(&self.storage), shape, stride, offset_el: self.offset_el, kind: self.kind, device: self.device }
    }

    pub fn transpose(&self, dim0: i64, dim1: i64) -> Self {
        let d0 = self.norm_dim(dim0);
        let d1 = self.norm_dim(dim1);
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        shape.swap(d0, d1);
        stride.swap(d0, d1);
        Self { storage: Arc::clone(&self.storage), shape, stride, offset_el: self.offset_el, kind: self.kind, device: self.device }
    }

    pub fn tr(&self) -> Self {
        assert_eq!(self.shape.len(), 2, "tr() expects 2D tensor, got {:?}", self.shape);
        self.transpose(0, 1)
    }

    pub fn permute(&self, dims: impl AsRef<[i64]>) -> Self {
        let dims = dims.as_ref();
        assert_eq!(dims.len(), self.shape.len(), "permute rank mismatch");
        let mut shape = Vec::with_capacity(dims.len());
        let mut stride = Vec::with_capacity(dims.len());
        for &d in dims {
            let u = self.norm_dim(d);
            shape.push(self.shape[u]);
            stride.push(self.stride[u]);
        }
        Self { storage: Arc::clone(&self.storage), shape, stride, offset_el: self.offset_el, kind: self.kind, device: self.device }
    }

    pub fn expand(&self, size: impl AsRef<[i64]>, _implicit: bool) -> Self {
        let target = size.as_ref();
        assert!(target.len() >= self.shape.len(), "expand target rank < tensor rank");
        let pad = target.len() - self.shape.len();
        let mut shape = Vec::with_capacity(target.len());
        let mut stride = Vec::with_capacity(target.len());
        for i in 0..target.len() {
            let td = target[i];
            if i < pad {
                assert!(td >= 0, "expand new dim must be >= 0");
                shape.push(td);
                stride.push(0);
            } else {
                let sd = self.shape[i - pad];
                let ss = self.stride[i - pad];
                let d = if td == -1 { sd } else { td };
                if d == sd {
                    shape.push(d);
                    stride.push(ss);
                } else {
                    assert_eq!(sd, 1, "cannot expand dim {sd} to {d}");
                    shape.push(d);
                    stride.push(0);
                }
            }
        }
        Self { storage: Arc::clone(&self.storage), shape, stride, offset_el: self.offset_el, kind: self.kind, device: self.device }
    }

    pub fn expand_as(&self, other: &Tensor) -> Self {
        self.expand(&other.shape, false)
    }

    fn resolve_shape(total: i64, spec: &[i64]) -> Vec<i64> {
        let mut out = spec.to_vec();
        let mut neg = None;
        let mut prod = 1i64;
        for (i, &d) in out.iter().enumerate() {
            if d == -1 {
                assert!(neg.is_none(), "multiple -1 in view/reshape");
                neg = Some(i);
            } else {
                prod *= d;
            }
        }
        if let Some(i) = neg {
            out[i] = if prod == 0 { 0 } else { total / prod };
        }
        assert_eq!(numel_of(&out), total, "view/reshape numel mismatch: {total} vs {:?}", out);
        out
    }

    pub fn view(&self, shape: impl super::ops::IntList) -> Self {
        let new_shape = Self::resolve_shape(self.numel() as i64, &shape.to_dims());
        if self.is_contiguous() {
            let stride = contig_strides(&new_shape);
            return Self {
                storage: Arc::clone(&self.storage),
                shape: new_shape,
                stride,
                offset_el: self.offset_el,
                kind: self.kind,
                device: self.device,
            };
        }
        // Fallback for slightly non-contiguous shapes that libtorch view allows (singleton dims / trailing merges)
        let c = self.contiguous();
        let stride = contig_strides(&new_shape);
        Self { storage: c.storage, shape: new_shape, stride, offset_el: c.offset_el, kind: c.kind, device: c.device }
    }

    pub fn reshape(&self, shape: impl super::ops::IntList) -> Self {
        let new_shape = Self::resolve_shape(self.numel() as i64, &shape.to_dims());
        if self.is_contiguous() {
            let stride = contig_strides(&new_shape);
            return Self {
                storage: Arc::clone(&self.storage),
                shape: new_shape,
                stride,
                offset_el: self.offset_el,
                kind: self.kind,
                device: self.device,
            };
        }
        let c = self.contiguous();
        let stride = contig_strides(&new_shape);
        Self { storage: c.storage, shape: new_shape, stride, offset_el: c.offset_el, kind: c.kind, device: c.device }
    }

    pub fn flatten(&self, start_dim: i64, end_dim: i64) -> Self {
        if self.shape.is_empty() { return self.view([1]); }
        let s = self.norm_dim(start_dim);
        let e = self.norm_dim(end_dim);
        assert!(s <= e);
        let mut sh = Vec::new();
        sh.extend_from_slice(&self.shape[..s]);
        sh.push(self.shape[s..=e].iter().product());
        sh.extend_from_slice(&self.shape[e + 1..]);
        self.reshape(sh)
    }

    pub fn split(&self, split_size: i64, dim: i64) -> Vec<Self> {
        let d = self.norm_dim(dim);
        let total = self.shape[d];
        let mut out = Vec::new();
        let mut off = 0;
        while off < total {
            let len = split_size.min(total - off);
            out.push(self.narrow(d as i64, off, len));
            off += len;
        }
        out
    }

    pub fn split_with_sizes(&self, sizes: &[i64], dim: i64) -> Vec<Self> {
        let d = self.norm_dim(dim);
        let mut out = Vec::with_capacity(sizes.len());
        let mut off = 0;
        for &sz in sizes {
            out.push(self.narrow(d as i64, off, sz));
            off += sz;
        }
        out
    }

    pub fn chunk(&self, chunks: i64, dim: i64) -> Vec<Self> {
        let d = self.norm_dim(dim);
        let sz = (self.shape[d] + chunks - 1) / chunks;
        if sz == 0 { return vec![]; }
        self.split(sz, dim)
    }

    // ---- Contiguous, Copy, Device, Kind, Pinned ----

    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.shallow_clone();
        }
        let out = Self::empty(&self.shape, (self.kind, self.device));
        self.copy_into(&out);
        out
    }

    pub fn copy(&self) -> Self {
        let out = Self::empty(&self.shape, (self.kind, self.device));
        self.copy_into(&out);
        out
    }

    pub fn copy_(&mut self, src: &Tensor) {
        if src.shape == self.shape {
            src.copy_into(self);
            return;
        }
        // Check PyTorch broadcastability first (e.g. [T, N].copy_(&[1]) or [T, 1])
        let can_bcast = src.shape.len() <= self.shape.len() && {
            let pad = self.shape.len() - src.shape.len();
            src.shape.iter().enumerate().all(|(i, &sd)| sd == self.shape[pad + i] || sd == 1)
        };
        if can_bcast {
            src.expand(&self.shape, false).copy_into(self);
        } else {
            assert_eq!(self.numel(), src.numel(), "copy_ shape mismatch: {:?} vs {:?}", self.shape, src.shape);
            src.reshape(&self.shape).copy_into(self);
        }
    }

    pub(crate) fn copy_into(&self, dst: &Tensor) {
        self.copy_into_opt(dst, false);
    }

    pub(crate) fn copy_into_opt(&self, dst: &Tensor, non_blocking: bool) {
        let n = self.numel();
        if n == 0 { return; }
        let st = unsafe { rs_current_stream() };
        // Fast path: same dtype, both contiguous
        if self.kind == dst.kind && self.is_contiguous() && dst.is_contiguous() {
            let bytes = (n as usize) * self.kind.elt_size_in_bytes();
            match (self.device, dst.device) {
                (Device::Cpu, Device::Cpu) => unsafe {
                    std::ptr::copy_nonoverlapping(self.data_ptr() as *const u8, dst.data_ptr() as *mut u8, bytes);
                },
                (Device::Cpu, Device::Cuda(_)) => {
                    let rc = unsafe { cudaMemcpyAsync(dst.data_ptr(), self.data_ptr(), bytes, MEMCPY_H2D, st) };
                    assert_eq!(rc, 0, "H2D copy failed: {rc}");
                    if !(non_blocking && self.storage.is_pinned()) {
                        unsafe { let _ = cudaStreamSynchronize(st); }
                    }
                }
                (Device::Cuda(_), Device::Cpu) => {
                    let rc = unsafe { cudaMemcpyAsync(dst.data_ptr(), self.data_ptr(), bytes, MEMCPY_D2H, st) };
                    assert_eq!(rc, 0, "D2H copy failed: {rc}");
                    unsafe { let _ = cudaStreamSynchronize(st); }
                }
                (Device::Cuda(_), Device::Cuda(_)) => {
                    let rc = unsafe { cudaMemcpyAsync(dst.data_ptr(), self.data_ptr(), bytes, MEMCPY_D2D, st) };
                    assert_eq!(rc, 0, "D2D copy failed: {rc}");
                }
            }
            return;
        }
        // Device-to-device strided or cast copy
        if self.device.is_cuda() && dst.device.is_cuda() {
            if self.is_contiguous() && dst.is_contiguous() && self.kind != dst.kind {
                let rc = unsafe { rtorch_cast_contig(self.data_ptr(), dst.data_ptr(), self.kind as i32, dst.kind as i32, n as i64) };
                assert_eq!(rc, 0, "rtorch_cast_contig failed: {rc}");
            } else {
                // The CUDA copy descriptor has eight axes. Slice a shortest
                // axis of higher-rank views on both sides, keeping strides
                // (including broadcast zeros), offsets and stream order.
                // Still images usually have a singleton temporal group.
                if self.shape.len() > 8 {
                    assert_eq!(self.shape, dst.shape, "strided copy shape mismatch");
                    let (axis, &len) = self.shape.iter().enumerate().min_by_key(|&(_, n)| *n).unwrap();
                    for i in 0..len {
                        self.select(axis as i64, i)
                            .copy_into_opt(&dst.select(axis as i64, i), non_blocking);
                    }
                    return;
                }
                let rc = unsafe {
                    rtorch_strided_copy(
                        self.data_ptr(), dst.data_ptr(),
                        self.shape.as_ptr(), self.stride.as_ptr(), dst.stride.as_ptr(),
                        self.shape.len() as i32, self.kind as i32, dst.kind as i32, n as i64,
                    )
                };
                assert_eq!(rc, 0, "rtorch_strided_copy failed: {rc}");
            }
            return;
        }
        // Cross-device with cast or non-contiguous: normalize on source device first
        if self.device != dst.device {
            let tmp = self.to_kind(dst.kind).contiguous().to_device(dst.device);
            tmp.copy_into(dst);
            return;
        }
        // CPU strided / cast copy
        super::ops::cpu_strided_copy(self, dst);
    }

    pub fn to_device(&self, dev: Device) -> Self {
        if self.device == dev {
            return self.shallow_clone();
        }
        let src = self.contiguous();
        let dst = Self::empty(&src.shape, (src.kind, dev));
        src.copy_into(&dst);
        dst
    }

    pub fn to_kind(&self, kind: Kind) -> Self {
        if self.kind == kind {
            return self.shallow_clone();
        }
        let dst = Self::empty(&self.shape, (kind, self.device));
        self.copy_into(&dst);
        dst
    }

    pub fn to_device_kind(&self, dev: Device, kind: Kind) -> Self {
        if self.device.is_cuda() && dev.is_cpu() && kind.elt_size_in_bytes() < self.kind.elt_size_in_bytes() {
            self.to_kind(kind).to_device(dev)
        } else {
            self.to_device(dev).to_kind(kind)
        }
    }

    pub fn to_device_(&self, dev: Device, kind: Kind, non_blocking: bool, copy: bool) -> Self {
        if !copy && self.device == dev && self.kind == kind {
            return self.shallow_clone();
        }
        let src = if self.kind == kind { self.contiguous() } else { self.to_kind(kind).contiguous() };
        let dst = Self::empty(&src.shape, (kind, dev));
        src.copy_into_opt(&dst, non_blocking);
        dst
    }

    pub fn detach(&self) -> Self {
        self.shallow_clone()
    }

    pub fn pin_memory(&self, _dev: Device) -> Self {
        assert!(self.device.is_cpu(), "pin_memory expects CPU tensor");
        if self.storage.is_pinned() && self.is_contiguous() {
            return self.shallow_clone();
        }
        let src = self.contiguous();
        let bytes = src.numel() * src.kind.elt_size_in_bytes();
        let ptr = alloc::pinned_alloc(bytes).expect("pin_memory cudaHostAlloc failed");
        if bytes > 0 {
            unsafe { std::ptr::copy_nonoverlapping(src.data_ptr() as *const u8, ptr as *mut u8, bytes); }
        }
        Self {
            storage: Arc::new(Storage { inner: StorageKind::CpuPinned { ptr, bytes } }),
            shape: src.shape,
            stride: src.stride,
            offset_el: 0,
            kind: src.kind,
            device: Device::Cpu,
        }
    }

    pub fn zero_(&mut self) -> Self {
        let n = self.numel();
        if n == 0 { return self.shallow_clone(); }
        if self.is_contiguous() {
            let bytes = (n as usize) * self.kind.elt_size_in_bytes();
            if self.device.is_cuda() {
                let rc = unsafe { cudaMemsetAsync(self.data_ptr(), 0, bytes, rs_current_stream()) };
                assert_eq!(rc, 0, "cudaMemsetAsync failed: {rc}");
            } else {
                unsafe { std::ptr::write_bytes(self.data_ptr() as *mut u8, 0, bytes); }
            }
            return self.shallow_clone();
        }
        self.fill_(0.0)
    }

    pub fn copy_data_u8(&self, dst: &mut [u8], num_bytes: usize) {
        let c = self.to_device(Device::Cpu).contiguous();
        assert!(num_bytes <= (c.numel() as usize) * c.kind.elt_size_in_bytes());
        unsafe { std::ptr::copy_nonoverlapping(c.data_ptr() as *const u8, dst.as_mut_ptr(), num_bytes); }
    }

    pub fn copy_data<T: Element>(&self, dst: &mut [T], numel: usize) {
        let c = self.to_kind(T::KIND).to_device(Device::Cpu).contiguous();
        assert!(numel <= c.numel() as usize);
        unsafe { std::ptr::copy_nonoverlapping(c.data_ptr() as *const T, dst.as_mut_ptr(), numel); }
    }

    pub fn double_value(&self, idx: &[i64]) -> f64 {
        let mut t = self.shallow_clone();
        for &i in idx { t = t.get(i); }
        assert_eq!(t.numel(), 1, "double_value expects 1 element, got {:?}", t.shape);
        let c = t.to_device(Device::Cpu).contiguous();
        unsafe { super::ops::cpu_load_f64(c.data_ptr(), 0, c.kind) }
    }

    pub fn int64_value(&self, idx: &[i64]) -> i64 {
        let mut t = self.shallow_clone();
        for &i in idx { t = t.get(i); }
        assert_eq!(t.numel(), 1, "int64_value expects 1 element, got {:?}", t.shape);
        let c = t.to_device(Device::Cpu).contiguous();
        unsafe { super::ops::cpu_load_i64(c.data_ptr(), 0, c.kind) }
    }
}

impl Default for Tensor {
    fn default() -> Self {
        Self::new()
    }
}

impl From<f32> for Tensor {
    fn from(v: f32) -> Self { Self::from_slice(&[v]).view([]) }
}
impl From<f64> for Tensor {
    fn from(v: f64) -> Self { Self::from_slice(&[v]).view([]) }
}
impl From<i64> for Tensor {
    fn from(v: i64) -> Self { Self::from_slice(&[v]).view([]) }
}
impl From<i32> for Tensor {
    fn from(v: i32) -> Self { Self::from_slice(&[v]).view([]) }
}
impl<T: Element> From<&[T]> for Tensor {
    fn from(s: &[T]) -> Self { Self::from_slice(s) }
}

macro_rules! impl_try_from_tensor_vec {
    ($($ty:ty),+) => {
        $(
            impl TryFrom<Tensor> for Vec<$ty> {
                type Error = TchError;
                fn try_from(t: Tensor) -> Result<Self, Self::Error> {
                    Vec::<$ty>::try_from(&t)
                }
            }
            impl TryFrom<&Tensor> for Vec<$ty> {
                type Error = TchError;
                fn try_from(t: &Tensor) -> Result<Self, Self::Error> {
                    let c = t.to_kind(<$ty as Element>::KIND).to_device(Device::Cpu).contiguous();
                    let n = c.numel() as usize;
                    let mut out = vec![unsafe { std::mem::zeroed::<$ty>() }; n];
                    if n > 0 {
                        unsafe { std::ptr::copy_nonoverlapping(c.data_ptr() as *const $ty, out.as_mut_ptr(), n); }
                    }
                    Ok(out)
                }
            }
            impl TryFrom<Tensor> for $ty {
                type Error = TchError;
                fn try_from(t: Tensor) -> Result<Self, Self::Error> {
                    let v = Vec::<$ty>::try_from(&t)?;
                    if v.len() != 1 { return Err(TchError(format!("expected 1 element, got {}", v.len()))); }
                    Ok(v[0])
                }
            }
            impl TryFrom<&Tensor> for $ty {
                type Error = TchError;
                fn try_from(t: &Tensor) -> Result<Self, Self::Error> {
                    let v = Vec::<$ty>::try_from(t)?;
                    if v.len() != 1 { return Err(TchError(format!("expected 1 element, got {}", v.len()))); }
                    Ok(v[0])
                }
            }
        )+
    };
}

impl_try_from_tensor_vec!(u8, i8, i16, i32, i64, f32, f64, bool, half::f16, half::bf16);

#[cfg(test)]
mod copy_tests {
    use super::*;

    #[test]
    fn gpu_strided_copy_over_eight_axes() {
        let gpu = Device::Cuda(0);
        let v: Vec<_> = (0..1024i32).collect();
        let x = Tensor::from_slice(&v).to_device(gpu).view([2; 10]);
        let reversed = x.permute([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
        let storage = Tensor::zeros([1026], (Kind::Float, gpu));
        let mut dst = storage.narrow(0, 1, 1024).view([2; 10]).transpose(1, 6);
        dst.copy_(&reversed);
        let data = Vec::<f32>::try_from(storage.to_device(Device::Cpu)).unwrap();
        assert_eq!((data[0], data[1025]), (0., 0.));
        for i in 0..1024u32 {
            let change = ((i >> 8) ^ (i >> 3)) & 1;
            let source = (i ^ (change << 8) ^ (change << 3)).reverse_bits() >> 22;
            assert_eq!(data[i as usize + 1], source as f32);
        }

        // Singleton time dimension broadcast twice, as in a still canvas.
        let image = x.select(0, 1).select(0, 0).unsqueeze(0).expand([2; 9], false);
        let pixels = Vec::<i32>::try_from(image.contiguous().view([-1]).to_device(Device::Cpu)).unwrap();
        assert_eq!(pixels, v[512..768].repeat(2));
    }
}
