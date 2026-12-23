//! Per-layer intermediates for comparisons against the reference (diagnostic; off by default, no cost on the hot path
//! beyond one thread-local check per site). QWEN_LAYER_DUMP=<dir> (read when a forward starts): every forward appends its
//! rows of each named tensor (in call order, so chunked prompts concatenate to the whole sequence) and `flush` writes
//! <dir>/<name>.bin (raw little-endian, rows concatenated) plus <dir>/manifest.json {name: [dtype, shape]}.
//! Names (LNN.attn_in, LNN.route, ..., mixed, logits).
//! While it is on, run_batch_dev applies each layer's MoE update right away (bitwise equal to the fused form) so that the
//! layer outputs exist as tensors.
use std::cell::RefCell;
use std::collections::BTreeMap;
use crate::rtorch::{Device, Kind, Tensor};

thread_local! {
    static D: RefCell<Option<BTreeMap<String, Vec<Tensor>>>> = const { RefCell::new(None) };
}

/// Turn the dump on for this thread if QWEN_LAYER_DUMP is set (keeps what was collected so far).
pub fn start() {
    if std::env::var("QWEN_LAYER_DUMP").map_or(true, |v| v.is_empty()) { return; }
    D.with(|d| { let mut d = d.borrow_mut(); if d.is_none() { *d = Some(BTreeMap::new()); } });
}
#[inline] pub fn on() -> bool { D.with(|d| d.borrow().is_some()) }

/// Append rows of `t` under `name` (copied to the host now).
pub fn put(name: &str, t: &Tensor) {
    if !on() { return; }
    let c = t.detach().to_device(Device::Cpu).contiguous();
    D.with(|d| d.borrow_mut().as_mut().unwrap().entry(name.to_string()).or_default().push(c));
}

/// Layer-scoped name "LNN.<what>".
pub fn lname(layer: usize, what: &str) -> String { format!("L{layer:02}.{what}") }

/// Write everything collected and turn the dump off.
pub fn flush() {
    let Some(map) = D.with(|d| d.borrow_mut().take()) else { return };
    let dir = std::env::var("QWEN_LAYER_DUMP").unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let mut man = serde_json::Map::new();
    for (name, parts) in map {
        let t = Tensor::cat(&parts, 0);
        let (dt, t) = match t.kind() {
            Kind::Int | Kind::Int64 | Kind::Int16 => ("i64", t.to_kind(Kind::Int64)),
            _ => ("f32", t.to_kind(Kind::Float)),
        };
        let n = t.numel();
        let mut bytes = vec![0u8; n * 4 * if dt == "i64" { 2 } else { 1 }];
        t.copy_data_u8(&mut bytes, n);
        std::fs::write(format!("{dir}/{name}.bin"), &bytes).unwrap();
        man.insert(name, serde_json::json!([dt, t.size()]));
    }
    std::fs::write(format!("{dir}/manifest.json"), serde_json::Value::Object(man).to_string()).unwrap();
    eprintln!("[qwen] layer dump written to {dir}");
}
