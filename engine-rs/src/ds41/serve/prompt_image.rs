//! Single-image prompts. Cache only complete image spans. A long prompt
//! may retain an interior encoder state without splitting the forward.
//!
//! Compare exactly the RGB bytes used by the encoder, not paths, salts or
//! fingerprints. Only the leader needs this check. Retain <= 1302² RGB bytes per
//! fitted frame (four), plus one buffer per currently prefilling request.
//! Never retain pixels in the admission queue or write them to disk.
use crate::mm_canvas::{MmItem, MmState};
use std::io::Read;
use std::rc::Rc;

pub(super) fn requested() -> bool {
    std::env::var("DS41_IMAGE_SNAPSHOT").as_deref() == Ok("1")
}

pub(super) const MAX_BYTES: usize = 1302 * 1302 * 3;
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
struct Geometry {
    h: i64,
    w: i64,
    start: usize,
    rows: usize,
    bytes: usize,
}
impl Geometry {
    fn parse(items: &[MmItem], n: usize) -> Option<Self> {
        let [it] = items else { return None };
        let [(start, rows, 0)] = it.segments.as_slice() else {
            return None;
        };
        if !(9..=8192).contains(&n)
            || it.frames != 1
            || it.height <= 0
            || it.width <= 0
            || *rows == 0
            || start.checked_add(*rows)? > n
        {
            return None;
        }
        let bytes = usize::try_from(it.height.checked_mul(it.width)?.checked_mul(3)?).ok()?;
        (bytes <= MAX_BYTES).then_some(Self {
            h: it.height,
            w: it.width,
            start: *start,
            rows: *rows,
            bytes,
        })
    }
}

#[cfg_attr(test, derive(Debug))]
#[derive(PartialEq, Eq)]
pub(super) struct Picture {
    shape: Geometry,
    pixels: Rc<Vec<u8>>,
}
impl Picture {
    // The path can have changed since the frontend staged the image.
    // Never associate a second read of that file with a finished prompt.
    fn read(items: &[MmItem], n: usize) -> Option<Self> {
        let shape = Geometry::parse(items, n)?;
        let mut f = std::fs::File::open(&items[0].path).ok()?;
        let meta = f.metadata().ok()?;
        if !meta.is_file() || meta.len() != shape.bytes as u64 {
            return None;
        }
        let mut pixels = vec![0; shape.bytes];
        f.read_exact(&mut pixels).ok()?;
        Some(Self {
            shape,
            pixels: Rc::new(pixels),
        })
    }
    pub(super) fn load(mm: &MmState, n: usize) -> Option<Self> {
        // A resumed/partly encoded request may still hold a tensor that
        // was produced with an earlier canvas. Keep the ordinary path.
        if mm.encoded_tokens != 0 || mm.encode_ms != 0. {
            return None;
        }
        let mut stale = false;
        mm.for_each_done(|_| stale = true);
        if stale {
            return None;
        }
        Self::read(&mm.items, n)
    }
    pub(super) fn end(&self) -> usize {
        self.shape.start + self.shape.rows
    }
    pub(super) fn share(&self) -> Rc<Vec<u8>> {
        Rc::clone(&self.pixels)
    }
    pub(super) fn bytes(&self) -> &[u8] {
        &self.pixels
    }
}

// A capture needs one complete attention window and must be interior.
pub(super) fn cut(end: usize, rows: usize, window: i64) -> Option<i64> {
    (end >= window as usize && end < rows).then_some(end as i64)
}

pub(super) fn disk_allowed(source: &str) -> bool {
    source != "image_ram"
}

pub(super) fn protect(
    from: usize, target: &mut usize, victims: &mut Vec<usize>,
    fit: impl FnOnce(usize) -> Option<Vec<usize>>,
) -> bool {
    if !victims.contains(&from) { return true; }
    let Some(other) = fit(from) else { return false };
    debug_assert!(!other.contains(&from));
    *target = from;
    *victims = other;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    #[test]
    fn image_plan_survives_lease_pressure() {
        let (mut dst, mut victims) = (2, vec![0, 1]);
        assert!(!protect(1, &mut dst, &mut victims, |_| None));
        assert_eq!((dst, &victims), (2, &vec![0, 1]));
        assert!(protect(1, &mut dst, &mut victims, |s| {
            assert_eq!(s, 1);
            Some(vec![2])
        }));
        assert_eq!((dst, &victims), (1, &vec![2]));
        assert!(protect(0, &mut dst, &mut victims, |_| panic!()));
        assert_eq!((dst, victims), (1, vec![2]));
    }

    #[test]
    fn interior_image_cut_and_disk_policy() {
        assert_eq!(cut(127, 500, 128), None);
        assert_eq!(cut(128, 500, 128), Some(128));
        assert_eq!(cut(400, 500, 128), Some(400));
        assert_eq!(cut(400, 500, 512), None);
        assert_eq!(cut(500, 500, 128), None);
        assert_eq!(cut(1024, 1025, 128), Some(1024));
        assert!(!disk_allowed("image_ram"));
        assert!(disk_allowed("cold"));
    }

    fn item() -> MmItem {
        MmItem {
            path: PathBuf::new(),
            height: 2,
            width: 3,
            frames: 1,
            segments: vec![(11, 12, 0)],
        }
    }
    #[test]
    fn bounded_single_span() {
        let a = item();
        let eligible = |n| Geometry::parse(std::slice::from_ref(&a), n).is_some();
        assert!(
            eligible(23)
                && eligible(1023)
                && eligible(1024)
                && eligible(8192)
                && !eligible(8193)
                && !eligible(22)
        );
        assert!(Geometry::parse(&[], 300).is_none());
        assert!(Geometry::parse(&[a.clone(), a], 300).is_none());
        for segs in [
            vec![],
            vec![(0, 0, 0)],
            vec![(0, 1, 1)],
            vec![(usize::MAX, 2, 0)],
            vec![(0, 1, 0), (5, 1, 0)],
        ] {
            assert!(Geometry::parse(
                &[MmItem {
                    segments: segs,
                    ..item()
                }],
                300
            )
            .is_none());
        }
    }
    #[test]
    fn checked_geometry_and_capacity() {
        let mut a = item();
        for (h, w, f) in [
            (2, 3, 2),
            (0, 3, 1),
            (2, -3, 1),
            (i64::MAX, 2, 1),
            (1, i64::MAX, 1),
            (1303, 1302, 1),
        ] {
            a.height = h;
            a.width = w;
            a.frames = f;
            assert!(Geometry::parse(std::slice::from_ref(&a), 80).is_none());
        }
        (a.height, a.width) = (1302, 1302);
        assert_eq!(
            Geometry::parse(std::slice::from_ref(&a), 994)
                .unwrap()
                .bytes,
            5_085_612
        );
        a.height = 1024;
        a.width = 1024;
        assert_eq!(Geometry::parse(&[a], 80).unwrap().bytes, 3 << 20);
    }
    #[test]
    fn check_every_short_prompt_boundary() {
        let mut a = item();
        a.segments = vec![(0, 9, 0)];
        for n in 0..=1050 {
            let ok = Geometry::parse(std::slice::from_ref(&a), n).is_some();
            assert_eq!(ok, (9..=8192).contains(&n));
        }
    }
    #[test]
    fn pixels_match_across_paths_but_never_by_salt_alone() {
        use std::fs;
        let tmp = std::env::temp_dir().join(format!("ds41-visual-{}", std::process::id()));
        fs::create_dir(&tmp).unwrap();
        let a = MmItem {
            path: tmp.join("a"),
            ..item()
        };
        let mut b = MmItem {
            path: tmp.join("b"),
            ..item()
        };
        let p = [31; 18];
        let read = |v: &MmItem| Picture::read(std::slice::from_ref(v), 100);
        assert!(read(&a).is_none());
        fs::write(&a.path, p).unwrap();
        let key = read(&a).unwrap();
        let mut mm = MmState::new(vec![a.clone()]);
        assert_eq!(Picture::load(&mm, 100).as_ref(), Some(&key));
        mm.encoded_tokens = 12;
        assert!(Picture::load(&mm, 100).is_none());
        mm.encoded_tokens = 0;
        mm.encode_ms = 0.01;
        assert!(Picture::load(&mm, 100).is_none());
        assert_eq!(key.bytes(), p.as_slice());
        let shared = key.share();
        assert_eq!(shared.as_ptr(), key.bytes().as_ptr());
        assert_eq!(Rc::strong_count(&shared), 2);
        drop(shared);
        fs::write(&b.path, p).unwrap();
        assert_eq!(read(&b).as_ref(), Some(&key));
        for i in 0..18 {
            let mut q = p;
            q[i] ^= 1;
            fs::write(&b.path, q).unwrap();
            assert_ne!(read(&b).as_ref(), Some(&key));
        }
        for len in [0, 17, 19] {
            fs::write(&b.path, vec![31; len]).unwrap();
            assert!(read(&b).is_none());
        }
        fs::write(&b.path, p).unwrap();
        b.segments[0].0 += 1;
        assert_ne!(read(&b).as_ref(), Some(&key));
        b.segments[0].0 -= 1;
        (b.width, b.height) = (b.height, b.width);
        assert_ne!(read(&b).as_ref(), Some(&key));
        fs::remove_file(&b.path).unwrap();
        fs::remove_file(&a.path).unwrap();
        fs::remove_dir(tmp).unwrap();
    }
}
