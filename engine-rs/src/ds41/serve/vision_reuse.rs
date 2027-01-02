//! Opt-in process-local reuse for the remote DeepSeek vision encoder.
//!
//! Rank zero retains up to four exact RGB canvases in memory (<20 MiB
//! total). The vision worker keeps the corresponding read-only spans
//! (<=40 MiB for 5120 bf16). No paths, token ids or user request ids as
//! keys. There is no persistence. Enable only within a shared cache domain.
//!
//! Each fill and reference takes the same ordered control socket. A new
//! reference takes its own tensor handle and a reference to the ORIGINAL
//! producer event. Eviction only drops the bank's handles. In-flight
//! readers still go through wait_main + record_stream in the fwd path.
//! Neither the prefill plan nor any mutable sequence state is shared.
use super::{
    cudaEventRecord, spark_side_stream_enter, spark_side_stream_leave, Ctrl, Tensor, VisGate,
};
use crate::ds41::vision::Vision;
use crate::mm_canvas::MmItem;
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom};
use std::rc::Rc;
mod slots;
use slots::{Geometry, Handle, Mirror, Table};

pub(super) fn mode() -> u8 {
    match std::env::var("DS41_VISION_REUSE").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    }
}

pub(super) type Pending = (Tensor, Option<Rc<VisGate>>);
type Ready = (Tensor, Rc<VisGate>);

#[derive(Default)]
pub(super) struct Sender {
    table: Table,
    mode: u8,
    debug: bool,
}

impl Sender {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            table: Table::default(),
            mode,
            debug: std::env::var("DS41_DEBUG_PREFILL_DIGEST").as_deref() == Ok("1"),
        }
    }

    /// Count only rows actually submitted to the encoder. Even in
    /// check mode a hit consumes the memoized span, but it also encodes.
    pub(super) fn send(
        &mut self,
        ctrl: &mut Ctrl,
        rank: usize,
        req: u64,
        it: &MmItem,
        ii: usize,
        si: usize,
    ) -> usize {
        self.send_input(ctrl, rank, req, it, ii, si, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_input(
        &mut self,
        ctrl: &mut Ctrl,
        rank: usize,
        req: u64,
        it: &MmItem,
        ii: usize,
        si: usize,
        picture: Option<&super::prompt_image::Picture>,
    ) -> usize {
        let (_, rows, frame) = it.segments[si];
        let shape = Geometry {
            h: it.height,
            w: it.width,
            rows,
        };
        let len = shape.bytes().expect("validated canvas");
        let pixels = if let Some(image) = picture {
            assert_eq!((ii, si, frame), (0, 0, 0));
            let bytes = image.bytes();
            assert_eq!(bytes.len(), len);
            if self.mode == 0 {
                ctrl.send_to(
                    rank,
                    &json!({"op":"vis_seg","req":req,"ii":ii,"si":si,
                        "h":shape.h,"w":shape.w,"bytes":len}),
                    bytes,
                );
                return rows;
            }
            image.share()
        } else {
            let mut f = std::fs::File::open(&it.path)
                .unwrap_or_else(|e| panic!("mm canvas {}: {e}", it.path.display()));
            let mut pixels = vec![0_u8; len];
            f.seek(SeekFrom::Start(
                (frame as u64).checked_mul(len as u64).unwrap(),
            ))
            .unwrap();
            f.read_exact(&mut pixels)
                .unwrap_or_else(|e| panic!("mm canvas {}: {e}", it.path.display()));
            Rc::new(pixels)
        };
        let action = self
            .table
            .route(self.mode != 0, shape, pixels, |action, rgb| {
                let raw = if action.hit() && self.mode == 1 {
                    &[][..]
                } else {
                    rgb
                };
                let mut header = json!({"op": "vis_seg", "req": req, "ii": ii, "si": si,
                                    "h": shape.h, "w": shape.w, "bytes": raw.len()});
                if let Some(id) = action.handle() {
                    header["memo"] = json!([id.slot, id.version, shape.rows, action.hit()]);
                }
                ctrl.send_to(rank, &header, raw);
            });
        let used = if action.hit() && self.mode == 1 {
            0
        } else {
            len
        };
        if self.mode != 0 && self.debug {
            eprintln!(
                "[ds41-vis-send] mode={} hit={} rows={rows} bytes={used} canvas={len}",
                self.mode,
                u8::from(action.hit())
            );
        }
        if used == 0 {
            0
        } else {
            rows
        }
    }
}

fn encode(v: &Vision, h: i64, w: i64, buf: &[u8]) -> Ready {
    let stream = unsafe { spark_side_stream_enter() };
    let span = v.span_from_bytes(h, w, buf);
    let gate = Rc::new(VisGate::new());
    assert_eq!(
        unsafe { cudaEventRecord(gate.ev, stream) },
        0,
        "remote vision event record"
    );
    unsafe { spark_side_stream_leave() };
    (span, gate)
}

#[derive(Default)]
pub(super) struct Receiver(Mirror<Ready>);

impl Receiver {
    pub(super) fn receive(&mut self, mode: u8, enc: &Vision, msg: &Value, buf: &[u8]) -> Pending {
        let h = msg["h"].as_i64().unwrap();
        let w = msg["w"].as_i64().unwrap();
        let Some(a) = msg["memo"].as_array() else {
            let (span, done) = encode(enc, h, w, buf);
            return (span, Some(done));
        };
        assert!(mode != 0 && a.len() == 4);
        let shape = Geometry {
            h,
            w,
            rows: a[2].as_u64().unwrap() as usize,
        };
        let id = Handle {
            slot: a[0].as_u64().unwrap() as usize,
            version: a[1].as_u64().unwrap(),
            shape,
        };
        let hit = a[3].as_bool().unwrap();
        let need = if hit && mode == 1 {
            0
        } else {
            shape.bytes().unwrap()
        };
        assert_eq!(buf.len(), need, "invalid vision transfer size");
        if hit {
            let (span, done) = self.0.get(id);
            if mode == 2 {
                let (reference, ready) = encode(enc, h, w, buf);
                ready.sync();
                done.sync();
                super::prefill_share::check_bytes(span, &reference);
                eprintln!(
                    "[ds41-vis-check] verified rows={} bytes={}",
                    shape.rows,
                    span.numel() * span.kind().elt_size_in_bytes()
                );
            }
            (span.shallow_clone(), Some(Rc::clone(done)))
        } else {
            let (span, done) = encode(enc, h, w, buf);
            assert_eq!(span.size()[0], shape.rows as i64);
            assert!(span.numel() * span.kind().elt_size_in_bytes() <= 10 << 20);
            self.0.put(id, (span.shallow_clone(), Rc::clone(&done)));
            (span, Some(done))
        }
    }
}
