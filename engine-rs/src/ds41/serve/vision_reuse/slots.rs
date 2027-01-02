//! Cache index owned by the sender. Slot numbers never shift.
use super::super::prompt_image::MAX_BYTES;
use std::rc::Rc;

const SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Geometry {
    pub(super) h: i64,
    pub(super) w: i64,
    pub(super) rows: usize,
}

impl Geometry {
    pub(super) fn bytes(self) -> Option<usize> {
        let b = self.h.checked_mul(self.w)?.checked_mul(3)?;
        (self.h > 0 && self.w > 0).then_some(usize::try_from(b).ok()?)
    }

    fn eligible(self) -> bool {
        (1..=1024).contains(&self.rows) && self.bytes().is_some_and(|b| b <= MAX_BYTES)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Handle {
    pub(super) slot: usize,
    pub(super) version: u64,
    pub(super) shape: Geometry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Pass,
    Write(Handle),
    Read(Handle),
}

impl Action {
    pub(super) fn hit(self) -> bool {
        matches!(self, Self::Read(_))
    }
    pub(super) fn handle(self) -> Option<Handle> {
        match self {
            Self::Pass => None,
            Self::Read(h) | Self::Write(h) => Some(h),
        }
    }
}

struct Entry {
    key: Handle,
    canvas: Rc<Vec<u8>>,
    used: u64,
}
#[derive(Default)]
pub(super) struct Table {
    entries: [Option<Entry>; SLOTS],
    tick: u64,
    version: u64,
}

impl Table {
    pub(super) fn route(
        &mut self,
        enabled: bool,
        shape: Geometry,
        pixels: impl Into<Rc<Vec<u8>>>,
        send: impl FnOnce(Action, &[u8]),
    ) -> Action {
        let pixels = pixels.into();
        assert_eq!(shape.bytes(), Some(pixels.len()));
        if !enabled || !shape.eligible() {
            send(Action::Pass, &pixels);
            return Action::Pass;
        }
        self.tick = self.tick.checked_add(1).expect("vision clock exhausted");
        // At most four contiguous comparisons. The sender checks every
        // byte before suppressing a payload, including different paths
        // with the same dimensions or the same path after a modification.
        if let Some(item) = self
            .entries
            .iter_mut()
            .flatten()
            .find(|e| e.key.shape == shape && e.canvas == pixels)
        {
            item.used = self.tick;
            let action = Action::Read(item.key);
            send(action, &pixels);
            return action;
        }
        let slot = (0..SLOTS)
            .min_by_key(|&i| self.entries[i].as_ref().map(|e| e.used))
            .unwrap();
        self.version = self
            .version
            .checked_add(1)
            .expect("vision versions exhausted");
        let key = Handle {
            slot,
            version: self.version,
            shape,
        };
        let action = Action::Write(key);
        send(action, &pixels);
        self.entries[slot] = Some(Entry {
            key,
            canvas: pixels,
            used: self.tick,
        });
        action
    }
}

pub(super) struct Mirror<T> {
    slots: [Option<(Handle, T)>; SLOTS],
    version: u64,
}
impl<T> Default for Mirror<T> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            version: 0,
        }
    }
}
impl<T> Mirror<T> {
    pub(super) fn get(&self, key: Handle) -> &T {
        let (found, value) = self.slots[key.slot].as_ref().expect("vision slot missing");
        assert_eq!(key, *found, "stale vision slot");
        value
    }
    pub(super) fn put(&mut self, key: Handle, value: T) {
        assert!(key.shape.eligible());
        assert_eq!(
            self.version.checked_add(1),
            Some(key.version),
            "out of order vision slot"
        );
        self.slots[key.slot] = Some((key, value));
        self.version = key.version;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Geometry = Geometry {
        h: 2,
        w: 4,
        rows: 6,
    };
    fn trial(table: &mut Table, shape: Geometry, byte: u8) -> Action {
        table.route(true, shape, vec![byte; shape.bytes().unwrap()], |_, _| {})
    }

    #[test]
    fn off_and_oversized_do_not_pollute() {
        let mut dir = Table::default();
        assert_eq!(
            dir.route(false, A, vec![0; 24], |act, p| {
                assert_eq!(act, Action::Pass);
                assert_eq!(p.len(), 24);
            }),
            Action::Pass
        );
        assert_eq!(
            trial(&mut dir, Geometry { rows: 1025, ..A }, 0),
            Action::Pass
        );
        assert_eq!(
            trial(
                &mut dir,
                Geometry {
                    h: 1303,
                    w: 1302,
                    ..A
                },
                0
            ),
            Action::Pass
        );
        assert_eq!(dir.tick, 0);
        let k = trial(&mut dir, A, 0).handle().unwrap();
        assert_eq!((k.slot, k.version), (0, 1));
    }

    #[test]
    fn compare_shape_rows_and_final_pixel() {
        let mut d = Table::default();
        let key = trial(&mut d, A, 4).handle().unwrap();
        assert_eq!(trial(&mut d, A, 4), Action::Read(key));
        assert!(!trial(&mut d, Geometry { h: 4, w: 2, ..A }, 4).hit());
        assert!(!trial(&mut d, Geometry { rows: 7, ..A }, 4).hit());
        let mut buf = vec![4; 24];
        buf[23] = 9;
        assert!(!d.route(true, A, buf, |_, _| {}).hit());
        assert_eq!(trial(&mut d, A, 4), Action::Read(key));
    }

    #[test]
    fn fill_evict_refill_and_inflight() {
        let mut d = Table::default();
        let mut bank = Mirror::<Rc<u8>>::default();
        let mut old = None;
        for (i, x) in [1, 2, 3, 4, 1, 5, 1, 2, 2, 6, 7, 8, 9, 1]
            .into_iter()
            .enumerate()
        {
            let action = trial(&mut d, A, x);
            let key = action.handle().unwrap();
            assert_eq!(action.hit(), matches!(i, 4 | 6 | 8));
            if !action.hit() {
                bank.put(key, Rc::new(x));
            }
            assert_eq!(**bank.get(key), x);
            if i == 1 {
                old = Some(Rc::clone(bank.get(key)));
            }
            if i == 5 {
                assert_eq!(key.slot, 1);
            }
            if i == 7 {
                assert!(!Rc::ptr_eq(old.as_ref().unwrap(), bank.get(key)));
            }
        }
        assert_eq!(**old.as_ref().unwrap(), 2);
    }

    #[test]
    fn sustained_references_with_separate_oracle() {
        let mut d = Table::default();
        let mut m = Mirror::default();
        let mut order = Vec::new();
        let mut r = 1u32;
        for _ in 0..8192 {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = ((r >> 16) % 7) as u8;
            let prev = order.iter().position(|&v| v == x);
            if let Some(j) = prev {
                order.remove(j);
            }
            order.insert(0, x);
            order.truncate(SLOTS);
            let act = trial(&mut d, A, x);
            assert_eq!(act.hit(), prev.is_some());
            let k = act.handle().unwrap();
            if !act.hit() {
                m.put(k, x);
            }
            assert_eq!(*m.get(k), x);
        }
    }

    #[test]
    #[should_panic(expected = "stale vision slot")]
    fn stale_reference_rejected() {
        let mut bank = Mirror::default();
        let key = Handle {
            slot: 2,
            version: 1,
            shape: A,
        };
        bank.put(key, 1);
        bank.put(Handle { version: 2, ..key }, 2);
        bank.get(key);
    }

    #[test]
    #[should_panic(expected = "out of order vision slot")]
    fn out_of_order_fill_rejected() {
        Mirror::default().put(
            Handle {
                slot: 0,
                version: 2,
                shape: A,
            },
            0,
        );
    }

    #[test]
    fn full_canvas_shares_storage_until_last_owner() {
        let shape = Geometry {
            h: 1302,
            w: 1302,
            rows: 994,
        };
        let pixels = Rc::new(vec![17; MAX_BYTES]);
        let weak = Rc::downgrade(&pixels);
        let mut dir = Table::default();
        let first = dir.route(true, shape, Rc::clone(&pixels), |_, b| {
            assert_eq!(pixels.as_ptr(), b.as_ptr());
        });
        assert!(matches!(first, Action::Write(_)));
        drop(pixels);
        assert!(trial(&mut dir, shape, 17).hit());
        let mut changed = vec![17; MAX_BYTES];
        changed[MAX_BYTES - 1] ^= 1;
        assert!(!dir.route(true, shape, changed, |_, _| {}).hit());
        assert!(weak.upgrade().is_some());
        for i in 1..SLOTS {
            trial(&mut dir, A, i as u8);
        }
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn checked_geometry() {
        for h in [0, -1, i64::MAX] {
            assert_eq!(Geometry { h, ..A }.bytes(), None);
        }
        assert!(Geometry {
            h: 1,
            w: 1,
            rows: 1024
        }
        .eligible());
        assert!(!Geometry {
            h: 1,
            w: 1,
            rows: 0
        }
        .eligible());
    }
}
#[cfg(test)]
mod capacity_tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn rotating_canvases_have_bounded_storage_and_work() {
        let mut dir = Table::default();
        let mut bank = Mirror::default();
        let shape = Geometry {
            h: 500,
            w: 900,
            rows: 278,
        };
        let n = shape.bytes().unwrap();
        let mut high = Duration::ZERO;
        let start = dir.entries.as_ptr();
        let mut probes = [0usize; 4];
        let mut resident = 0usize;
        for i in 0..2 * SLOTS + 500 {
            // Adversarial comparison: everything but the very last byte
            // matches. Exercise an insert and a subsequent direct reuse.
            let mut p = vec![1; n];
            p[n - 1] = (i % (SLOTS + 1)) as u8;
            let q = p.clone();
            let storage = p.as_ptr();
            let now = Instant::now();
            let write = dir.route(true, shape, p, |a, b| {
                assert!(matches!(a, Action::Write(_)));
                assert_eq!(storage, b.as_ptr());
            });
            let key = write.handle().unwrap();
            bank.put(key, i);
            assert_eq!(
                dir.entries[key.slot].as_ref().unwrap().canvas.as_ptr(),
                storage
            );
            assert_eq!(
                dir.route(true, shape, q, |a, _| assert!(a.hit())),
                Action::Read(key)
            );
            assert_eq!(*bank.get(key), i);
            high = high.max(now.elapsed());
            resident = dir
                .entries
                .iter()
                .flatten()
                .map(|e| e.canvas.capacity())
                .sum();
            assert!(resident <= SLOTS * n);
            assert!(resident <= SLOTS * MAX_BYTES);
            for (j, at) in [SLOTS, 2 * SLOTS, SLOTS + 500, 2 * SLOTS + 500]
                .into_iter()
                .enumerate()
            {
                if i + 1 == at {
                    assert_eq!(start, dir.entries.as_ptr());
                    assert_eq!(dir.entries.iter().flatten().count(), SLOTS);
                    assert_eq!(bank.slots.iter().flatten().count(), SLOTS);
                    assert_eq!(resident, SLOTS * n);
                    probes[j] += 1;
                }
            }
        }
        assert_eq!(probes, [1; 4]);
        assert!(high < Duration::from_millis(100), "{high:?}");
        eprintln!("vision directory insert + hit, worst={high:?}, canvas bytes={resident}");
    }
}
