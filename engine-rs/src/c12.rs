// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Lossless 12-bit weight coding (`shim/c12.cuh`) shared by DeepSeek-V4.1-Flash and Qwen.
use crate::rtorch::{Kind, Tensor};

/// Encode a contiguous Half or BF16 [N, K] tensor into C12 parts `[m8, e4, eb, ptr, col, val]`,
/// verified at load time so every decoded weight matches the Half RN of its BF16 source value.
pub(crate) fn encode_parts(src: &Tensor) -> [Tensor; 6] {
    assert!(!crate::tp::graph::capturing(), "C12 encode during graph capture");
    let (n, k) = (src.size()[0], src.size()[1]);
    let dev = src.device();
    let b = src.to_kind(Kind::BFloat16).contiguous();
    let back = b.to_kind(src.kind());
    assert!(back.equal(src), "C12: resident weight is not BF16-representable");
    drop(back);
    let eb = Tensor::empty([n], (Kind::Uint8, dev));
    let cnt = Tensor::empty([n], (Kind::Int, dev));
    extern "C" {
        fn rs_c12_stats(w: *const std::ffi::c_void, n: i32, k: i32, eb: *mut u8, cnt: *mut i32) -> i32;
        fn rs_c12_pack(w: *const std::ffi::c_void, n: i32, k: i32, eb: *const u8, ptr: *const i32,
                       m8: *mut u8, e4: *mut u8, col: *mut i32, val: *mut u16) -> i32;
        fn rs_c12_verify(w: *const std::ffi::c_void, m8: *const u8, e4: *const u8, eb: *const u8,
                         ptr: *const i32, col: *const i32, val: *const u16, n: i32, k: i32, bad: *mut u64) -> i32;
    }
    assert_eq!(unsafe { rs_c12_stats(b.data_ptr(), n as i32, k as i32, eb.data_ptr().cast(), cnt.data_ptr().cast()) }, 0);
    let ptr = Tensor::cat(&[Tensor::zeros([1], (Kind::Int64, dev)), cnt.cumsum(0, Kind::Int64)], 0);
    let total = ptr.int64_value(&[n]);
    assert!(total < i32::MAX as i64);
    let ptr = ptr.to_kind(Kind::Int);
    let m8 = Tensor::empty([n, k], (Kind::Uint8, dev));
    let e4 = Tensor::empty([n, k / 2], (Kind::Uint8, dev));
    let col = Tensor::empty([total.max(1)], (Kind::Int, dev));
    let val = Tensor::empty([total.max(1)], (Kind::Int16, dev));
    assert_eq!(unsafe {
        rs_c12_pack(b.data_ptr(), n as i32, k as i32, eb.data_ptr().cast(), ptr.data_ptr().cast(),
                    m8.data_ptr().cast(), e4.data_ptr().cast(), col.data_ptr().cast(), val.data_ptr().cast())
    }, 0);
    let bad = Tensor::zeros([1], (Kind::Int64, dev));
    assert_eq!(unsafe {
        rs_c12_verify(b.data_ptr(), m8.data_ptr().cast(), e4.data_ptr().cast(), eb.data_ptr().cast(),
                      ptr.data_ptr().cast(), col.data_ptr().cast(), val.data_ptr().cast(),
                      n as i32, k as i32, bad.data_ptr().cast())
    }, 0);
    let mismatches = bad.int64_value(&[0]);
    assert_eq!(mismatches, 0, "C12: {mismatches} of {} decoded weights differ from the source [{n},{k}]", n * k);
    [m8, e4, eb, ptr, col, val]
}
