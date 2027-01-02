//! Optional, model-owned layout for small C12 projections. The immutable
//! BF16 operand remains live for large prefills and for the escape groups.
//! No pointer registry lookup, and no redundant C12 copy of this weight.
use super::{bf16_gemv, c12_on, rs_current_stream, Kind, Tensor};
use std::ffi::c_void;
use std::sync::OnceLock;

extern "C" {
    fn ds41_g12_pack(
        src: *const u16,
        data: *mut u32,
        mask: *mut u32,
        bad: *mut u32,
        n: i32,
        st: *mut c_void,
    ) -> i32;
    fn ds41_g12_gemv(
        x: *const u16,
        src: *const u16,
        data: *const u32,
        mask: *const u32,
        y: *mut f32,
        m: i32,
        n: i32,
        st: *mut c_void,
    ) -> i32;
}

pub(crate) struct Projection {
    data: Tensor,
    mask: Tensor,
}

fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        if !c12_on() || std::env::var("DS41_C12_KS").is_ok_and(|s| s.starts_with('1')) {
            return 0;
        }
        match std::env::var("DS41_G12").as_deref() {
            Ok("1") => 1,
            Ok("all") => 2,
            _ => 0,
        }
    })
}

impl Projection {
    pub(crate) fn build(w: &Tensor, gate: bool) -> Option<Self> {
        if mode() < (if gate { 1 } else { 2 })
            || w.kind() != Kind::BFloat16
            || w.dim() != 2
            || w.size()[1] != 5120
            || !w.is_contiguous()
            || !w.device().is_cuda()
            || w.data_ptr() as usize % 16 != 0
        {
            return None;
        }
        let n = w.size()[0];
        if !matches!(n, 32 | 128 | 384 | 512 | 1024) {
            return None;
        }
        let data = Tensor::empty([n, 1920], (Kind::Int, w.device()));
        let mask = Tensor::empty([n, 32], (Kind::Int, w.device()));
        let bad = Tensor::zeros([1], (Kind::Int, w.device()));
        assert_eq!(
            unsafe {
                ds41_g12_pack(
                    w.data_ptr().cast(),
                    data.data_ptr().cast(),
                    mask.data_ptr().cast(),
                    bad.data_ptr().cast(),
                    n as i32,
                    rs_current_stream(),
                )
            },
            0,
            "ds41_g12_pack"
        );
        assert_eq!(bad.int64_value(&[0]), 0, "G12 verification [n={n}]");
        Some(Self { data, mask })
    }
    pub(crate) fn bytes(&self) -> i64 {
        ((self.data.numel() + self.mask.numel()) * 4) as i64
    }
    fn run(&self, x: &Tensor, w: &Tensor) -> Tensor {
        let x = x.to_kind(Kind::BFloat16).contiguous();
        let (m, n) = (x.size()[0], w.size()[0]);
        assert_eq!(x.size()[1], 5120);
        assert_eq!(n, self.data.size()[0]);
        let x = if x.data_ptr() as usize % 16 != 0 { x.copy() } else { x };
        let y = Tensor::empty([m, n], (Kind::Float, x.device()));
        for off in (0..m).step_by(64) {
            unsafe {
                let xp = x.data_ptr().cast::<u16>().add((off * 5120) as usize);
                let yp = y.data_ptr().cast::<f32>().add((off * n) as usize);
                assert_eq!(
                    ds41_g12_gemv(
                        xp,
                        w.data_ptr().cast(),
                        self.data.data_ptr().cast(),
                        self.mask.data_ptr().cast(),
                        yp,
                        (m - off).min(64) as i32,
                        n as i32,
                        rs_current_stream()
                    ),
                    0,
                    "ds41_g12_gemv"
                );
            }
        }
        y
    }
}

pub(crate) fn project(x: &Tensor, w: &Tensor, p: Option<&Projection>) -> Tensor {
    match p {
        Some(z) => z.run(x, w),
        None => bf16_gemv(x, w),
    }
}
