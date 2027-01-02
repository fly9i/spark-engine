//! Load-time only. The packed projection is private to the screening
//! pass. Never materialize a second screening matrix on success.
use super::*;

pub(super) fn pack(w: &Tensor) -> Option<HeadC6> {
    let (v, k) = (w.size()[0], w.size()[1]);
    if std::env::var("DS41_HEAD_PACK6").as_deref() != Ok("1")
        || k != 5120
        || v < 128
        || v % 128 != 0
        || v > 131072
    {
        return None;
    }
    if let Some(p) = super::head5::pack(w) {
        return Some(p);
    }
    let dev = w.device();
    let packed = Tensor::empty([v, k * 3 / 4], (Kind::Uint8, dev));
    let sc = Tensor::empty([v], (Kind::Float, dev));
    let bnd = Tensor::empty([v, 2], (Kind::Float, dev));
    let bad = Tensor::zeros([1], (Kind::Int, dev));
    extern "C" {
        fn ds41_head6_encode(
            w: *const std::ffi::c_void,
            v: i32,
            k: i32,
            packed: *mut std::ffi::c_void,
            sc: *mut std::ffi::c_void,
            bnd: *mut std::ffi::c_void,
            bad: *mut std::ffi::c_void,
            st: *mut std::ffi::c_void,
        ) -> i32;
    }
    assert_eq!(
        unsafe {
            ds41_head6_encode(
                w.data_ptr(),
                v as i32,
                k as i32,
                packed.data_ptr(),
                sc.data_ptr(),
                bnd.data_ptr(),
                bad.data_ptr(),
                rs_current_stream(),
            )
        },
        0,
        "pack6 head encode"
    );
    let error = bad.int64_value(&[0]);
    assert_eq!(error & !1, 0, "invalid PACK6 code");
    if error != 0 {
        eprintln!("[ds41] PACK6 weights out of range, using original coarse format");
        return None;
    }
    Some(HeadC6 {
        lo4: packed,
        _hi2: Tensor::empty([0, 0], (Kind::Uint8, dev)),
        sc,
        bnd,
        v,
        k,
        packed: PackedHead::Six,
    })
}