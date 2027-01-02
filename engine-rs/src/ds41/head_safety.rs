//! Coarse head safety regression. Synthetic matrices cover partial CTAs,
//! exact ties, the candidate cap, row 31 and FP16 conversion overflow.
//! Run once per coarse format with DS41_KT_ONLY=head-safety.
use super::*;
pub(super) fn test() {
    let tp = crate::tp::init_from_env();
    let _guard = crate::rtorch::no_grad_guard();
    let dev = crate::rtorch::Device::Cuda(0);
    let pairs = [
        (0x00000000u32, 0x80000000u32, 0),
        (0x3f800000, 0x3f800001, 0),
        (0x7fc00001, 0x7fc00001, 1),
        (0x7fc00001, 0x7fc00002, 0),
        (0x80000000, 0x80000000, 1),
    ];
    for (a, b, expected) in pairs {
        let row = |u| Tensor::from_slice(&[1.0f32, f32::from_bits(u)]).view([1, 2]).to_device(dev);
        assert_eq!(super::super::probe::exact_logit_rows(&row(a), &row(b)), expected);
    }
    eprintln!("[head-safety] logit bits rank{} 5/5", tp.rank);
    let mut checked = 0usize;
    let mut shapes = vec![
        (16usize, 256usize),
        (48, 256),
        (80, 256),
        (112, 256),
        (128, 256),
        (144, 5120),
        (4096, 256),
        (4112, 256),
        (128, 5120),
        (4224, 5120),
    ];
    // Exercise the largest representable candidate and the first
    // larger aligned partition through the public format selection.
    if super::head5::refine(65536)
        && (super::head5::read_directions().is_some() || super::head5::read_tail().is_some())
        && std::env::var("DS41_HEAD_PACK6").as_deref() == Ok("1")
    {
        shapes.extend([(65536, 5120), (65664, 5120)]);
    }
    for (v, k) in shapes {
        // Two equally good rows. Other rows are sufficiently far from
        // the winner to be excluded for the nonzero inputs.
        let mut raw = vec![1.0f32; v * k];
        raw[(v - 2) * k..].fill(2.);
        let w = Tensor::from_slice(&raw)
            .view([v as i64, k as i64])
            .to_device(dev)
            .to_kind(Kind::BFloat16);
        let (fine, _) = c12_encode_owned(&w).unwrap();
        let coarse = head_c6_encode(&w).unwrap();
        let ws = HeadCoarseWs::new(&coarse, 1, dev);
        let pack = std::env::var("DS41_HEAD_PACK6").as_deref() == Ok("1") && v % 128 == 0 && k == 5120;
        let five = pack && super::head5::read_directions().is_some();
        let wide = pack && super::head5::refine(v as i64) && super::head5::read_tail().is_some();
        let four = wide || (five && super::head5::refine(v as i64));
        assert_eq!(coarse.format() == "PACK5", five && !four);
        assert_eq!(coarse.format() == "PACK4+1", four && !wide);
        assert_eq!(coarse.format() == "PACK4+1/P16", wide);
        assert_eq!(coarse.format() == "PACK6", pack && !five && !wide);
        let bytes = if wide {
            v*k*5/8 + v*52 + k*16*4
        } else if four {
            v*k*5/8 + v*36 + k*4*4
        } else if five {
            v*k*5/8 + v*28 + k*4*4
        } else if pack || coarse.format() == "INT6-row" {
            v*k*3/4 + v*12
        } else {
            v*k + 1 + v*12
        };
        assert_eq!(coarse.bytes() as usize, bytes);
        for m in [1usize, 3, 8, 9, 16, 17, 31, 32] {
            for test in [0, 1, 2, 3] {
                let mut q = vec![0f32; m * k];
                let mut want = Vec::new();
                let mut mask = 0u32;
                for row in 0..m {
                    let big = test == 1 && row == m - 1 || test == 2 && row % 3 == 1;
                    let zero = test == 2 && row % 3 == 0;
                    let z = if big {
                        65536.
                    } else if zero {
                        0.
                    } else {
                        1.
                    };
                    q[row * k] = z;
                    if big || zero && v > 4096 && !four {
                        mask |= 1u32 << row;
                    }
                    want.push(2. * z);
                    want.push((if zero { 0 } else { v - 2 }) as f32);
                }
                let x = Tensor::from_slice(&q)
                    .view([m as i64, k as i64])
                    .to_device(dev)
                    .to_kind(Kind::BFloat16);
                // world=1 deliberately exercises the exact rank-local packet.
                let pkt =
                    c12_head_coarse_argmax_c12(&x, &fine, &coarse, &ws, 0, &vec![0.; m], &vec![0; m], 1, 0)
                        .unwrap();
                let got = Vec::<f32>::try_from(pkt.view([-1]).to_device(crate::rtorch::Device::Cpu)).unwrap();
                let observed = ws.overflow.int64_value(&[0]) as u32;
                assert_eq!(got, want, "packet v={v} m={m} test={test}");
                assert_eq!(observed, mask, "fallback mask v={v} m={m} test={test}");
                let cnt = Vec::<i32>::try_from(
                    ws.cnt
                        .narrow(0, 0, m as i64)
                        .to_device(crate::rtorch::Device::Cpu),
                )
                .unwrap();
                for (i, &count) in cnt.iter().enumerate() {
                    if q[i * k] == 0. {
                        assert_eq!(count, v as i32);
                    }
                    if q[i * k] == 1. {
                        assert!(count >= 2 && count < v as i32);
                    }
                }
                checked += m;
            }
        }
        eprintln!(
            "[head-safety] rank{} {} v={v} k={k} cumulative_rows={checked} exact",
            tp.rank,
            coarse.format()
        );
    }
}