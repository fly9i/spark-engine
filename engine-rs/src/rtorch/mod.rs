// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust zero-libtorch tensor runtime for spark-engine (CUDA + CPU).
#![allow(dead_code, clippy::too_many_arguments)]

pub mod alloc;
pub mod extra_ops;
pub mod ops;
pub(crate) mod layout;
pub mod safetensors;
pub mod tensor;

pub use tensor::Tensor;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone)]
pub struct TchError(pub String);

impl fmt::Display for TchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TchError {}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

impl Device {
    pub fn is_cuda(self) -> bool {
        matches!(self, Device::Cuda(_))
    }
    pub fn is_cpu(self) -> bool {
        matches!(self, Device::Cpu)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Kind {
    Uint8 = 0,
    Int8 = 1,
    Int16 = 2,
    Int = 3,
    Int64 = 4,
    Half = 5,
    Float = 6,
    Double = 7,
    Bool = 8,
    BFloat16 = 9,
    Float8e4m3fn = 10,
}

impl Kind {
    pub fn elt_size_in_bytes(self) -> usize {
        match self {
            Kind::Uint8 | Kind::Int8 | Kind::Bool | Kind::Float8e4m3fn => 1,
            Kind::Int16 | Kind::Half | Kind::BFloat16 => 2,
            Kind::Int | Kind::Float => 4,
            Kind::Int64 | Kind::Double => 8,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double)
    }
}

pub mod kind {
    use super::Kind;
    pub trait Element: Copy + 'static {
        const KIND: Kind;
    }
    impl Element for u8 { const KIND: Kind = Kind::Uint8; }
    impl Element for i8 { const KIND: Kind = Kind::Int8; }
    impl Element for i16 { const KIND: Kind = Kind::Int16; }
    impl Element for i32 { const KIND: Kind = Kind::Int; }
    impl Element for i64 { const KIND: Kind = Kind::Int64; }
    impl Element for f32 { const KIND: Kind = Kind::Float; }
    impl Element for f64 { const KIND: Kind = Kind::Double; }
    impl Element for bool { const KIND: Kind = Kind::Bool; }
    impl Element for half::f16 { const KIND: Kind = Kind::Half; }
    impl Element for half::bf16 { const KIND: Kind = Kind::BFloat16; }
}

pub struct Cuda;

extern "C" {
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
}

impl Cuda {
    pub fn synchronize(_device_index: i64) {
        let rc = unsafe { cudaDeviceSynchronize() };
        assert_eq!(rc, 0, "cudaDeviceSynchronize failed: rc={rc}");
    }
    pub fn is_available() -> bool {
        let mut n: i32 = 0;
        unsafe { cudaGetDeviceCount(&mut n) == 0 && n > 0 }
    }
}

pub struct NoGradGuard;
pub fn no_grad_guard() -> NoGradGuard {
    NoGradGuard
}

static RNG_SEED: AtomicU64 = AtomicU64::new(0x5eed_1234_5678_9abc);

pub fn manual_seed(seed: i64) {
    RNG_SEED.store(seed as u64, Ordering::SeqCst);
}

pub(crate) fn next_rng_seed() -> u64 {
    let prev = RNG_SEED.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::SeqCst);
    let mut z = prev.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn set_num_threads(_n: i32) {}
