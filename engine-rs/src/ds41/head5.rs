//! Optional fixed calibration directions used only at load time and in
//! screening. No capture of serving requests, training or online updates.
use super::{HeadC6, PackedHead};
use crate::rtorch::{Kind, Tensor};
use std::io::Read;

const WIDTH: usize = 5120;
const COLS: usize = 4;
const TAIL: usize = 16;

const fn bytes(cols: usize) -> usize {
    16 + WIDTH * cols * 4
}

fn decode_projection(raw: &[u8], cols: usize) -> Option<Vec<f32>> {
    if !matches!(cols, COLS | TAIL)
        || raw.len() != bytes(cols)
        || &raw[..8] != b"DS41P5V1"
        || raw[8..12] != (WIDTH as u32).to_le_bytes()
        || raw[12..16] != (cols as u32).to_le_bytes()
    {
        return None;
    }
    let v: Vec<_> = raw[16..]
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
        .collect();
    // The roundoff allowance assumes each column has norm <= 1.01.
    // Reject degenerate / corrupted projections before allocating on-device.
    for j in 0..cols {
        for k in 0..=j {
            let dot: f64 = v
                .chunks_exact(cols)
                .map(|row| f64::from(row[j]) * f64::from(row[k]))
                .sum();
            let expected = if j == k { 1.0 } else { 0.0 };
            if !dot.is_finite() || (dot - expected).abs() > 1e-4 {
                return None;
            }
        }
    }
    Some(v)
}

fn directions(key: &str, cols: usize) -> Option<Vec<f32>> {
    let path = std::env::var_os(key)?;
    let mut raw = Vec::new();
    let f = super::super::ahead::open_table(&path, bytes(cols)).ok()?;
    f.take((bytes(cols) + 1) as u64).read_to_end(&mut raw).ok()?;
    decode_projection(&raw, cols)
}

pub(super) fn read_directions() -> Option<Vec<f32>> {
    directions("DS41_HEAD_PACK5_FILE", COLS)
}

pub(super) fn read_tail() -> Option<Vec<f32>> {
    directions("DS41_HEAD_TAIL16_FILE", TAIL)
}

pub(super) fn refine(v: i64) -> bool {
    v <= 65536 && std::env::var("DS41_HEAD_REFINE").as_deref() == Ok("1")
}

// Called only after PACK6's CUDA, dtype, row-count and K checks.
pub(super) fn pack(w: &Tensor) -> Option<HeadC6> {
    let dev = w.device();
    let (v, k) = (w.size()[0], w.size()[1]);
    let four = refine(v);
    let tail = if four && std::env::var_os("DS41_HEAD_TAIL16_FILE").is_some() {
        let tail = read_tail();
        if tail.is_none() {
            eprintln!("[ds41] invalid P16 directions, retaining normal screening");
        }
        tail
    } else {
        None
    };
    // The file is row-major for both widths. P16 reads each column
    // contiguously during fit and evaluation. Transpose it only once.
    let wide = tail.is_some();
    let dirs = if let Some(cols) = tail {
        Tensor::from_slice(&cols)
            .view([k, TAIL as i64])
            .to_device(dev)
            .tr()
            .contiguous()
    } else {
        std::env::var_os("DS41_HEAD_PACK5_FILE")?;
        let Some(cols) = read_directions() else {
            eprintln!("[ds41] absent or invalid PACK5 directions, retaining PACK6");
            return None;
        };
        Tensor::from_slice(&cols).view([k, COLS as i64]).to_device(dev)
    };
    let packed = Tensor::empty([v, k * 5 / 8], (Kind::Uint8, dev));
    let sc = Tensor::empty([v], (Kind::Float, dev));
    let bnd = Tensor::empty(
        [
            if wide {
                6
            } else if four {
                4
            } else {
                3
            },
            v,
            2,
        ],
        (Kind::Float, dev),
    );
    let bad = Tensor::zeros([1], (Kind::Int, dev));
    extern "C" {
        fn ds41_head_projected_encode(
            four: i32,
            w: *const std::ffi::c_void,
            v: i32,
            k: i32,
            dir: *const f32,
            packed: *mut std::ffi::c_void,
            sc: *mut std::ffi::c_void,
            bnd: *mut std::ffi::c_void,
            bad: *mut std::ffi::c_void,
            st: *mut std::ffi::c_void,
        ) -> i32;
    }
    let status = unsafe {
        ds41_head_projected_encode(
            if wide { 2 } else { four as i32 },
            w.data_ptr(),
            v as i32,
            k as i32,
            dirs.data_ptr().cast(),
            packed.data_ptr(),
            sc.data_ptr(),
            bnd.data_ptr(),
            bad.data_ptr(),
            super::rs_current_stream(),
        )
    };
    assert_eq!(status, 0, "projected head encode");
    let error = bad.int64_value(&[0]);
    assert_eq!(error & !1, 0, "invalid projected code");
    if error != 0 {
        eprintln!("[ds41] projected weights out of range, retaining PACK6");
        return None;
    }
    Some(HeadC6 {
        packed: if wide {
            PackedHead::Tail16(dirs)
        } else if four {
            PackedHead::Four(dirs)
        } else {
            PackedHead::Five(dirs)
        },
        lo4: packed,
        _hi2: Tensor::empty([0, 0], (Kind::Uint8, dev)),
        sc,
        bnd,
        v,
        k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const BYTES: usize = bytes(COLS);
    fn decode(raw: &[u8]) -> Option<Vec<f32>> {
        decode_projection(raw, COLS)
    }
    fn basis_cols(cols: usize) -> Vec<u8> {
        let mut raw = Vec::from(*b"DS41P5V1");
        raw.extend((WIDTH as u32).to_le_bytes());
        raw.extend((cols as u32).to_le_bytes());
        for row in 0..WIDTH {
            for col in 0..cols {
                let x = if row == col { 1.0_f32 } else { 0.0_f32 };
                raw.extend(x.to_le_bytes());
            }
        }
        raw
    }
    fn basis() -> Vec<u8> {
        basis_cols(COLS)
    }

    #[test]
    fn tail_directions_and_fallback() {
        let mut raw = basis_cols(TAIL);
        assert_eq!(decode_projection(&raw, TAIL).unwrap().len(), WIDTH * TAIL);
        assert!(decode(&raw).is_none());
        assert!(decode_projection(&basis(), TAIL).is_none());
        assert!(decode_projection(&raw[1..], TAIL).is_none());
        assert!(decode_projection(&raw, usize::MAX).is_none());
        let z = raw.len() - 4;
        for v in [f32::NAN, f32::INFINITY, 2., 1.] {
            raw[z..].copy_from_slice(&v.to_le_bytes());
            assert!(decode_projection(&raw, TAIL).is_none());
        }
    }

    #[test]
    fn fixed_format_and_dimensions() {
        let mut raw = basis();
        assert_eq!(decode(&raw).unwrap().len(), WIDTH * COLS);
        for n in [0, 8, 16, BYTES - 4, BYTES - 1] {
            assert!(decode(&raw[..n]).is_none());
        }
        for i in [0, 7, 8, 12] {
            raw[i] ^= 1;
            assert!(decode(&raw).is_none());
            raw[i] ^= 1;
        }
        raw.push(0);
        assert!(decode(&raw).is_none());
    }
    #[test]
    fn reject_unusable_directions() {
        let mut raw = basis();
        for val in [0.0_f32, f32::NAN, f32::INFINITY, 0.99, 1.1] {
            raw[16..20].copy_from_slice(&val.to_le_bytes());
            assert!(decode(&raw).is_none());
        }
        // Two identical unit columns.
        raw[16..20].copy_from_slice(&1_f32.to_le_bytes());
        raw[20..24].copy_from_slice(&1_f32.to_le_bytes());
        raw[36..40].copy_from_slice(&0_f32.to_le_bytes());
        assert!(decode(&raw).is_none());
    }
}
