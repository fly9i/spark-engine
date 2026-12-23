// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Additional tensor ops (norm, amax/amin, view_dtype, equal, index_copy_, index_add,
//! repeat_interleave, constant_pad_nd, unique_dim, argsort, masked_select, svd, cholesky).

use super::ops::{cpu_load_f64, cpu_load_i64, cpu_store_f64, cpu_store_i64, IntList, OptScalar, Scalar};
use super::tensor::contig_strides;
use super::{Device, Kind, Tensor};
use std::ops::{AddAssign, MulAssign, SubAssign};
use std::sync::Arc;

impl Tensor {
    pub fn ones_like(&self) -> Self {
        Self::ones(&self.shape, (self.kind, self.device))
    }

    pub fn view_as(&self, other: &Tensor) -> Self {
        self.view(other.shape.as_slice())
    }

    pub fn is_set_to(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
            && self.offset_el == other.offset_el
            && self.shape == other.shape
            && self.stride == other.stride
            && self.kind == other.kind
    }

    pub fn view_dtype(&self, kind: Kind) -> Self {
        let old_b = self.kind.elt_size_in_bytes() as i64;
        let new_b = kind.elt_size_in_bytes() as i64;
        if old_b == new_b {
            return Self {
                storage: Arc::clone(&self.storage),
                shape: self.shape.clone(),
                stride: self.stride.clone(),
                offset_el: self.offset_el,
                kind,
                device: self.device,
            };
        }
        assert!(self.is_contiguous(), "view_dtype with size change requires contiguous tensor");
        let mut sh = self.shape.clone();
        let last = sh.last_mut().expect("view_dtype on scalar");
        assert!((*last * old_b) % new_b == 0, "view_dtype incompatible last dim");
        *last = (*last * old_b) / new_b;
        let stride = contig_strides(&sh);
        let byte_off = self.offset_el * old_b;
        assert!(byte_off % new_b == 0);
        Self {
            storage: Arc::clone(&self.storage),
            shape: sh,
            stride,
            offset_el: byte_off / new_b,
            kind,
            device: self.device,
        }
    }

    pub fn equal(&self, other: &Tensor) -> bool {
        if self.shape != other.shape || self.kind != other.kind {
            return false;
        }
        if self.numel() == 0 {
            return true;
        }
        if self.device.is_cuda() && other.device.is_cuda() {
            return self.eq_tensor(other).all().int64_value(&[]) != 0;
        }
        let a = self.to_device(Device::Cpu).contiguous();
        let b = other.to_device(Device::Cpu).contiguous();
        let nbytes = a.numel() * a.kind.elt_size_in_bytes();
        let sa = unsafe { std::slice::from_raw_parts(a.data_ptr() as *const u8, nbytes) };
        let sb = unsafe { std::slice::from_raw_parts(b.data_ptr() as *const u8, nbytes) };
        if a.kind.is_float() {
            // NaN != NaN per IEEE / PyTorch equal()
            for i in 0..a.numel() as i64 {
                let va = unsafe { cpu_load_f64(a.data_ptr(), i, a.kind) };
                let vb = unsafe { cpu_load_f64(b.data_ptr(), i, b.kind) };
                if va != vb { return false; }
            }
            true
        } else {
            sa == sb
        }
    }

    // ---- Extra unary & binary ops ----
    pub fn isfinite(&self) -> Self { self.unary_op_pub(18, Kind::Bool, 0.0, 0.0) }
    pub fn round(&self) -> Self { self.unary_op_pub(19, self.kind, 0.0, 0.0) }
    pub fn softplus(&self) -> Self { self.unary_op_pub(20, self.kind, 0.0, 0.0) }
    pub fn reciprocal(&self) -> Self { self.unary_op_pub(21, self.kind, 0.0, 0.0) }
    pub fn log2(&self) -> Self { self.unary_op_pub(22, self.kind, 0.0, 0.0) }
    pub fn floor(&self) -> Self { self.unary_op_pub(23, self.kind, 0.0, 0.0) }
    pub fn exp2(&self) -> Self { self.unary_op_pub(24, self.kind, 0.0, 0.0) }

    pub fn logsumexp(&self, dims: impl IntList, keepdim: bool) -> Self {
        let ds = dims.to_dims();
        let mx = self.amax(ds.as_slice(), true);
        let safe_mx = mx.where_self(&mx.isfinite(), &Self::zeros_like(&mx));
        let sum = (self - &safe_mx).exp().sum_dim_intlist(ds.as_slice(), keepdim, None);
        let base = if keepdim { safe_mx } else { self.amax(ds.as_slice(), false) };
        base + sum.log()
    }

    pub fn pow(&self, other: &Tensor) -> Self {
        self.binary_tensor_op_pub(other, 4, super::ops::promote_kind(self.kind, other.kind))
    }
    pub fn copysign(&self, other: &Tensor) -> Self {
        self.binary_tensor_op_pub(other, 20, super::ops::promote_kind(self.kind, other.kind))
    }
    pub fn remainder(&self, s: impl Into<Scalar>) -> Self {
        self.binary_scalar_op_pub(s.into(), 17, self.kind)
    }
    pub fn floor_divide_scalar(&self, s: impl Into<Scalar>) -> Self {
        self.binary_scalar_op_pub(s.into(), 18, self.kind)
    }
    pub fn bitwise_and(&self, s: impl Into<Scalar>) -> Self {
        self.binary_scalar_op_pub(s.into(), 13, self.kind)
    }
    pub fn bitwise_right_shift_tensor_scalar(&self, s: impl Into<Scalar>) -> Self {
        self.binary_scalar_op_pub(s.into(), 19, self.kind)
    }
    pub fn bitwise_left_shift_tensor_scalar(&self, s: impl Into<Scalar>) -> Self {
        self.binary_scalar_op_pub(s.into(), 21, self.kind)
    }

    pub fn g_add_(&mut self, other: &Tensor) -> Self { self.add_(other) }
    pub fn g_sub_(&mut self, other: &Tensor) -> Self { self.sub_(other) }

    // ---- Norms & amax / amin / count_nonzero ----
    pub fn norm(&self) -> Self {
        self.to_kind(Kind::Float).square().sum(Kind::Float).sqrt().to_kind(self.kind)
    }

    pub fn norm_scalaropt_dim(&self, p: impl Into<OptScalar>, dims: impl IntList, keepdim: bool) -> Self {
        let pv = p.into().0.map_or(2.0, |s| s.f);
        let ds = dims.to_dims();
        let f = self.to_kind(Kind::Float);
        let r = if (pv - 2.0).abs() < 1e-9 {
            f.square().sum_dim_intlist(ds.as_slice(), keepdim, Kind::Float).sqrt()
        } else if (pv - 1.0).abs() < 1e-9 {
            f.abs().sum_dim_intlist(ds.as_slice(), keepdim, Kind::Float)
        } else {
            f.abs().pow_tensor_scalar(pv).sum_dim_intlist(ds.as_slice(), keepdim, Kind::Float).pow_tensor_scalar(1.0 / pv)
        };
        r.to_kind(self.kind)
    }

    pub fn amax(&self, dims: impl IntList, keepdim: bool) -> Self {
        let mut ds: Vec<usize> = dims.to_dims().iter().map(|&d| self.norm_dim(d)).collect();
        ds.sort_unstable(); ds.dedup();
        let mut cur = self.shallow_clone();
        for &d in ds.iter().rev() {
            cur = cur.max_dim(d as i64, keepdim).0;
        }
        cur
    }

    pub fn amin(&self, dims: impl IntList, keepdim: bool) -> Self {
        let mut ds: Vec<usize> = dims.to_dims().iter().map(|&d| self.norm_dim(d)).collect();
        ds.sort_unstable(); ds.dedup();
        let mut cur = self.shallow_clone();
        for &d in ds.iter().rev() {
            cur = cur.min_dim(d as i64, keepdim).0;
        }
        cur
    }

    pub fn count_nonzero(&self, dim: impl Into<Option<i64>>) -> Self {
        let nz = self.ne(0).to_kind(Kind::Int64);
        match dim.into() {
            Some(d) => nz.sum_dim_intlist(d, false, Kind::Int64),
            None => nz.sum(Kind::Int64),
        }
    }

    // ---- Repeat interleave & Constant pad ----
    pub fn repeat_interleave_self_int(&self, repeats: i64, dim: impl Into<Option<i64>>, _output_size: Option<i64>) -> Self {
        let (base, d) = match dim.into() {
            Some(dm) => (self.shallow_clone(), self.norm_dim(dm)),
            None => (self.flatten(0, -1), 0usize),
        };
        let mut exp_sh = base.shape.clone();
        exp_sh.insert(d + 1, repeats);
        let mut out_sh = base.shape.clone();
        out_sh[d] *= repeats;
        base.unsqueeze((d + 1) as i64).expand(&exp_sh, false).contiguous().view(out_sh)
    }

    pub fn constant_pad_nd(&self, pad: impl IntList) -> Self {
        let pv = pad.to_dims();
        assert!(pv.len() % 2 == 0);
        let n_pairs = pv.len() / 2;
        assert!(n_pairs <= self.shape.len());
        let mut out_sh = self.shape.clone();
        let nd = self.shape.len();
        for i in 0..n_pairs {
            let d = nd - 1 - i;
            out_sh[d] += pv[2 * i] + pv[2 * i + 1];
        }
        let out = Self::zeros(&out_sh, (self.kind, self.device));
        let mut dst = out.shallow_clone();
        for i in 0..n_pairs {
            let d = nd - 1 - i;
            let lo = pv[2 * i];
            dst = dst.narrow(d as i64, lo, self.shape[d]);
        }
        self.copy_into(&dst);
        out
    }

    // ---- Indexing: index_copy_, index_add, masked_select, argsort, unique_dim ----
    pub fn index_copy_(&mut self, dim: i64, index: &Tensor, source: &Tensor) -> Self {
        let d = self.norm_dim(dim);
        let idx_len = index.numel() as i64;
        if idx_len == 0 || self.numel() == 0 {
            return self.shallow_clone();
        }
        if self.device.is_cuda() && self.is_contiguous() {
            let idx = index.to_device(self.device).contiguous();
            let src = source.to_device(self.device).to_kind(self.kind).contiguous();
            let outer: i64 = self.shape[..d].iter().product();
            let dst_dim = self.shape[d];
            let inner: i64 = self.shape[d + 1..].iter().product();
            let inner_bytes = inner * self.kind.elt_size_in_bytes() as i64;
            let rc = unsafe {
                super::ops::rtorch_index_copy(
                    self.data_ptr(), idx.data_ptr(), src.data_ptr(),
                    idx.kind as i32, outer, dst_dim, idx_len, inner_bytes,
                )
            };
            assert_eq!(rc, 0, "rtorch_index_copy failed: {rc}");
            return self.shallow_clone();
        }
        let idx_v = Vec::<i64>::try_from(index).unwrap();
        let src = source.to_device(self.device).to_kind(self.kind);
        for (j, &pos) in idx_v.iter().enumerate() {
            let mut dst_sl = self.select(d as i64, pos);
            let src_sl = src.select(d as i64, j as i64);
            dst_sl.copy_(&src_sl);
        }
        self.shallow_clone()
    }

    pub fn index_add(&self, dim: i64, index: &Tensor, source: &Tensor) -> Self {
        let d = self.norm_dim(dim);
        let out = self.copy();
        let idx_len = index.numel() as i64;
        if idx_len == 0 || out.numel() == 0 {
            return out;
        }
        if out.device.is_cuda()
            && matches!(out.kind, Kind::Float | Kind::Double | Kind::BFloat16 | Kind::Half | Kind::Int | Kind::Int64)
        {
            let idx = index.to_device(out.device).contiguous();
            let src = source.to_device(out.device).to_kind(out.kind).contiguous();
            let outer: i64 = out.shape[..d].iter().product();
            let dst_dim = out.shape[d];
            let inner: i64 = out.shape[d + 1..].iter().product();
            let rc = unsafe {
                super::ops::rtorch_index_add(
                    out.data_ptr(), idx.data_ptr(), src.data_ptr(),
                    out.kind as i32, idx.kind as i32, outer, dst_dim, idx_len, inner,
                )
            };
            assert_eq!(rc, 0, "rtorch_index_add failed: {rc}");
            return out;
        }
        let idx_v = Vec::<i64>::try_from(index).unwrap();
        let src = source.to_device(self.device).to_kind(self.kind);
        for (j, &pos) in idx_v.iter().enumerate() {
            let mut dst_sl = out.select(d as i64, pos);
            let src_sl = src.select(d as i64, j as i64);
            dst_sl.add_(&src_sl);
        }
        out
    }

    pub fn masked_select(&self, mask: &Tensor) -> Self {
        let dev = self.device;
        let a = self.to_device(Device::Cpu).contiguous();
        let m = mask.to_device(Device::Cpu).expand(&a.shape, false).contiguous();
        let mut keep = Vec::new();
        for i in 0..a.numel() as i64 {
            if unsafe { cpu_load_i64(m.data_ptr(), i, m.kind) } != 0 {
                keep.push(i);
            }
        }
        let out = Self::empty([keep.len() as i64], (a.kind, Device::Cpu));
        for (dst_i, &src_i) in keep.iter().enumerate() {
            unsafe {
                if a.kind.is_float() {
                    cpu_store_f64(out.data_ptr(), dst_i as i64, a.kind, cpu_load_f64(a.data_ptr(), src_i, a.kind));
                } else {
                    cpu_store_i64(out.data_ptr(), dst_i as i64, a.kind, cpu_load_i64(a.data_ptr(), src_i, a.kind));
                }
            }
        }
        out.to_device(dev)
    }

    pub fn argsort(&self, dim: i64, descending: bool) -> Self {
        self.sort(dim, descending).1
    }

    pub fn unique_dim(&self, dim: i64, sorted: bool, _ret_inv: bool, _ret_counts: bool) -> (Self, Self, Self) {
        assert_eq!(self.shape.len(), 1, "unique_dim currently supports 1D");
        let _ = (dim, sorted);
        let dev = self.device;
        let mut vals = Vec::<i64>::try_from(self).unwrap();
        vals.sort_unstable();
        vals.dedup();
        let u = Self::from_slice(&vals).to_kind(self.kind).to_device(dev);
        let empty = Self::empty([0], (Kind::Int64, dev));
        (u, empty.shallow_clone(), empty)
    }

    // ---- Linear algebra (CPU FP64 Jacobi SVD & Cholesky, used only by cold probes / ablate) ----
    pub fn svd(&self, some: bool, _compute_uv: bool) -> (Self, Self, Self) {
        let _ = some;
        let dev = self.device;
        let a = self.to_kind(Kind::Double).to_device(Device::Cpu).contiguous();
        assert_eq!(a.shape.len(), 2, "svd expects 2D matrix");
        let m = a.shape[0] as usize;
        let n = a.shape[1] as usize;
        let a_data = Vec::<f64>::try_from(&a).unwrap();
        // Compute right singular vectors V via Jacobi eigendecomposition of A^T A (or A A^T when m < n)
        let k = m.min(n);
        if m <= n {
            // Compute G = A A^T [m, m], eigendecompose G = U diag(s^2) U^T, then V = A^T U diag(1/s) [n, m]
            let mut g = vec![0.0f64; m * m];
            for i in 0..m {
                for j in i..m {
                    let mut s = 0.0;
                    for c in 0..n { s += a_data[i * n + c] * a_data[j * n + c]; }
                    g[i * m + j] = s;
                    g[j * m + i] = s;
                }
            }
            let (evals, evecs) = jacobi_sym_eigen(&mut g, m);
            let mut s_vec = vec![0.0f64; k];
            let mut u_vec = vec![0.0f64; m * k];
            let mut v_vec = vec![0.0f64; n * k];
            for col in 0..k {
                let sv = evals[col].max(0.0).sqrt();
                s_vec[col] = sv;
                for r in 0..m { u_vec[r * k + col] = evecs[r * m + col]; }
                if sv > 1e-12 {
                    for c in 0..n {
                        let mut acc = 0.0;
                        for r in 0..m { acc += a_data[r * n + c] * u_vec[r * k + col]; }
                        v_vec[c * k + col] = acc / sv;
                    }
                }
            }
            let ut = Self::from_slice(&u_vec).view([m as i64, k as i64]).to_kind(self.kind).to_device(dev);
            let st = Self::from_slice(&s_vec).view([k as i64]).to_kind(self.kind).to_device(dev);
            let vt = Self::from_slice(&v_vec).view([n as i64, k as i64]).to_kind(self.kind).to_device(dev);
            (ut, st, vt)
        } else {
            // m > n: G = A^T A [n, n]
            let mut g = vec![0.0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let mut s = 0.0;
                    for r in 0..m { s += a_data[r * n + i] * a_data[r * n + j]; }
                    g[i * n + j] = s;
                    g[j * n + i] = s;
                }
            }
            let (evals, evecs) = jacobi_sym_eigen(&mut g, n);
            let mut s_vec = vec![0.0f64; k];
            let mut v_vec = vec![0.0f64; n * k];
            let mut u_vec = vec![0.0f64; m * k];
            for col in 0..k {
                let sv = evals[col].max(0.0).sqrt();
                s_vec[col] = sv;
                for c in 0..n { v_vec[c * k + col] = evecs[c * n + col]; }
                if sv > 1e-12 {
                    for r in 0..m {
                        let mut acc = 0.0;
                        for c in 0..n { acc += a_data[r * n + c] * v_vec[c * k + col]; }
                        u_vec[r * k + col] = acc / sv;
                    }
                }
            }
            let ut = Self::from_slice(&u_vec).view([m as i64, k as i64]).to_kind(self.kind).to_device(dev);
            let st = Self::from_slice(&s_vec).view([k as i64]).to_kind(self.kind).to_device(dev);
            let vt = Self::from_slice(&v_vec).view([n as i64, k as i64]).to_kind(self.kind).to_device(dev);
            (ut, st, vt)
        }
    }

    pub fn linalg_cholesky(&self, upper: bool) -> Self {
        let dev = self.device;
        let a = self.to_kind(Kind::Double).to_device(Device::Cpu).contiguous();
        assert_eq!(a.shape.len(), 2);
        let n = a.shape[0] as usize;
        let ad = Vec::<f64>::try_from(&a).unwrap();
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = ad[i * n + j];
                for k in 0..j { sum -= l[i * n + k] * l[j * n + k]; }
                l[i * n + j] = if i == j { sum.max(1e-30).sqrt() } else { sum / l[j * n + j] };
            }
        }
        let t = Self::from_slice(&l).view([n as i64, n as i64]).to_kind(self.kind).to_device(dev);
        if upper { t.tr().contiguous() } else { t }
    }

    pub fn cholesky_solve(&self, u_or_l: &Tensor, upper: bool) -> Self {
        let dev = self.device;
        let b = self.to_kind(Kind::Double).to_device(Device::Cpu).contiguous();
        let l_t = if upper { u_or_l.tr() } else { u_or_l.shallow_clone() };
        let l = l_t.to_kind(Kind::Double).to_device(Device::Cpu).contiguous();
        let n = b.shape[0] as usize;
        let nrhs = b.shape[1] as usize;
        let ld = Vec::<f64>::try_from(&l).unwrap();
        let mut x = Vec::<f64>::try_from(&b).unwrap();
        // Forward substitution L y = b
        for i in 0..n {
            let d = ld[i * n + i];
            for r in 0..nrhs {
                let mut s = x[i * nrhs + r];
                for k in 0..i { s -= ld[i * n + k] * x[k * nrhs + r]; }
                x[i * nrhs + r] = s / d;
            }
        }
        // Backward substitution L^T x = y
        for i in (0..n).rev() {
            let d = ld[i * n + i];
            for r in 0..nrhs {
                let mut s = x[i * nrhs + r];
                for k in (i + 1)..n { s -= ld[k * n + i] * x[k * nrhs + r]; }
                x[i * nrhs + r] = s / d;
            }
        }
        Self::from_slice(&x).view([n as i64, nrhs as i64]).to_kind(self.kind).to_device(dev)
    }
}

fn jacobi_sym_eigen(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _ in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() < 1e-15 { continue; }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..n {
                    if i != p && i != q {
                        let aip = a[i * n + p];
                        let aiq = a[i * n + q];
                        a[i * n + p] = c * aip - s * aiq;
                        a[p * n + i] = a[i * n + p];
                        a[i * n + q] = s * aip + c * aiq;
                        a[q * n + i] = a[i * n + q];
                    }
                }
                a[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for i in 0..n {
                    let vip = v[i * n + p];
                    let viq = v[i * n + q];
                    v[i * n + p] = c * vip - s * viq;
                    v[i * n + q] = s * vip + c * viq;
                }
            }
        }
        if max_off < 1e-13 { break; }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n { evecs[r * n + new_c] = v[r * n + old_c]; }
    }
    (evals, evecs)
}

impl AddAssign<&Tensor> for Tensor { fn add_assign(&mut self, rhs: &Tensor) { let _ = self.add_(rhs); } }
impl AddAssign<Tensor> for Tensor { fn add_assign(&mut self, rhs: Tensor) { let _ = self.add_(&rhs); } }
impl SubAssign<&Tensor> for Tensor { fn sub_assign(&mut self, rhs: &Tensor) { let _ = self.sub_(rhs); } }
impl SubAssign<Tensor> for Tensor { fn sub_assign(&mut self, rhs: Tensor) { let _ = self.sub_(&rhs); } }
impl MulAssign<&Tensor> for Tensor { fn mul_assign(&mut self, rhs: &Tensor) { let _ = self.mul_(rhs); } }
impl MulAssign<Tensor> for Tensor { fn mul_assign(&mut self, rhs: Tensor) { let _ = self.mul_(&rhs); } }
