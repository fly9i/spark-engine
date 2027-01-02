// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Shared checkpoint validation. Build offsets from the same mapping that
//! callers retain. No tensor allocation, DMA or prefetch precedes validation.
use serde_json::Value;
use std::io::{self, ErrorKind};
use std::path::Path;

fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, s.into())
}

/// serde_json checks JSON syntax, but a Value keeps the last occurrence
/// of a duplicate key. In valid JSON each ':' outside strings belongs to
/// exactly one object field. A lost field always reduces the count, even
/// when the key's two spellings differ by a Unicode escape.
pub(crate) fn json(input: &[u8]) -> io::Result<Value> {
    fn fields(v: &Value) -> usize {
        match v {
            Value::Object(o) => o.len() + o.values().map(fields).sum::<usize>(),
            Value::Array(a) => a.iter().map(fields).sum(),
            _ => 0,
        }
    }
    let v: Value = serde_json::from_slice(input)?;
    let mut inside = false;
    let mut escaped = false;
    let mut count = 0;
    for &b in input {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if inside => escaped = true,
            b'"' => inside = !inside,
            b':' if !inside => count += 1,
            _ => (),
        }
    }
    if count != fields(&v) {
        return Err(bad("repeated checkpoint JSON key"));
    }
    Ok(v)
}

pub(crate) fn index(dir: &Path) -> io::Result<(Value, Vec<String>)> {
    let idx = json(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let map = idx["weight_map"]
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| bad("missing weight_map"))?;
    let mut files = std::collections::BTreeSet::new();
    for name in map.values() {
        files.insert(
            name.as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| bad("invalid shard filename"))?,
        );
    }
    let files = files.into_iter().map(str::to_owned).collect();
    Ok((idx, files))
}

/// An explicit sidecar may add unindexed names. It cannot replace an
/// existing tensor or shadow a missing entry in the primary index.
pub(crate) fn claim(idx: &Value, file: &str, key: &str, sidecar: bool) -> io::Result<()> {
    match idx["weight_map"].get(key) {
        None if sidecar => Ok(()),
        Some(v) if v.as_str() == Some(file) => Ok(()),
        _ => Err(bad(format!("{key} is not indexed in {file}"))),
    }
}

#[derive(Debug)]
pub(crate) struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    pub offset: usize,
    pub len: usize,
}

fn extent(dtype: &str, shape: &[i64]) -> Option<usize> {
    let bytes = match dtype {
        "F64" | "I64" | "U64" => 8usize,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        _ => return None,
    };
    // A zero dimension still needs representable strides.
    let bound = shape.iter().try_fold(bytes, |n, &d| {
        n.checked_mul(usize::try_from(d).ok()?.max(1))
    })?;
    if bound > isize::MAX as usize {
        return None;
    }
    Some(if shape.contains(&0) { 0 } else { bound })
}

pub(crate) fn parse(file: &[u8]) -> io::Result<Vec<Entry>> {
    let prefix = file
        .get(..8)
        .ok_or_else(|| bad("missing safetensors length"))?;
    let end = usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap()))
        .ok()
        .and_then(|n| n.checked_add(8))
        .filter(|&n| n <= file.len())
        .ok_or_else(|| bad("invalid header length"))?;
    let Value::Object(header) = json(&file[8..end])? else {
        return Err(bad("expected header object"));
    };
    let data = file.len() - end;
    let mut entries = Vec::with_capacity(header.len());
    for (name, v) in header {
        if name == "__metadata__" {
            if !v
                .as_object()
                .is_some_and(|m| m.values().all(Value::is_string))
            {
                return Err(bad("invalid metadata"));
            }
            continue;
        }
        let fail = || bad(format!("bad shape, type or byte extent for {name}"));
        let dtype = v["dtype"].as_str().ok_or_else(fail)?;
        let arr = v["shape"].as_array().ok_or_else(fail)?;
        let shape: Vec<_> = arr
            .iter()
            .map(|x| x.as_i64().ok_or_else(fail))
            .collect::<io::Result<_>>()?;
        let len = extent(dtype, &shape).ok_or_else(fail)?;
        let offsets = v["data_offsets"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(fail)?;
        let at = |x: &Value| {
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(fail)
        };
        let (a, b) = (at(&offsets[0])?, at(&offsets[1])?);
        if b > data || b.checked_sub(a) != Some(len) {
            return Err(fail());
        }
        entries.push(Entry {
            name,
            dtype: dtype.to_owned(),
            shape,
            offset: end + a,
            len,
        });
    }
    // No aliasing, omitted ranges or trailing bytes. Empty tensors sort
    // before nonempty ones on the same boundary.
    entries.sort_unstable_by_key(|e| (e.offset, e.len));
    let mut next = end;
    for t in &entries {
        if t.offset != next {
            return Err(bad(format!("non-contiguous tensor {}", t.name)));
        }
        next += t.len;
    }
    if next != file.len() {
        return Err(bad("unclaimed tensor data"));
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn frame(header: &str, len: usize) -> Vec<u8> {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.resize(b.len() + len, 0);
        b
    }
    fn one() -> Value {
        json!({"z":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})
    }
    #[test]
    fn scalar_empty_tensor_metadata_and_order() {
        let v = json!({"last":{"dtype":"U8","shape":[2,2],"data_offsets":[4,8]},
          "zero":{"dtype":"F16","shape":[0,32],"data_offsets":[4,4]},
          "z":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
          "__metadata__":{"test":"colons:and \\\"escaped\\\":quotes"}});
        let x = parse(&frame(&v.to_string(), 8)).unwrap();
        assert_eq!(
            x.iter().map(|p| (&*p.name, p.len)).collect::<Vec<_>>(),
            [("z", 4), ("zero", 0), ("last", 4)]
        );
    }
    #[test]
    fn sizes_and_bounds_before_storage() {
        assert!(parse(&frame(&one().to_string(), 4)).is_ok());
        assert!(parse(&[0; 7]).is_err());
        assert!(parse(&u64::MAX.to_le_bytes()).is_err());
        for (k, bad) in [
            ("shape", json!([-1])),
            ("shape", json!([2])),
            ("shape", json!(["1"])),
            ("shape", json!([0, i64::MAX, 9])),
            ("shape", json!([i64::MAX, 8])),
            ("dtype", json!("U8")),
            ("dtype", json!("invalid")),
            ("data_offsets", json!([0])),
            ("data_offsets", json!([0, 4, 4])),
            ("data_offsets", json!([4, 0])),
            ("data_offsets", json!([1, 5])),
        ] {
            let mut v = one();
            v["z"][k] = bad;
            assert!(parse(&frame(&v.to_string(), 4)).is_err(), "{v}");
        }
        for n in [3, 5] {
            assert!(parse(&frame(&one().to_string(), n)).is_err());
        }
    }
    #[test]
    fn duplicate_keys_escaped_names_and_overlaps() {
        assert!(json(br#"{"a:b":{"x":"y:z","x":2}}"#).is_err());
        assert!(json(br#"{"a":1,"\u0061":2}"#).is_err());
        assert!(json(br#"{"a:b":["\\",{"x":"escaped\":field"}]}"#).is_ok());
        let mut v = one();
        v["a"] = v["z"].clone();
        assert!(parse(&frame(&v.to_string(), 8)).is_err());
        v["a"]["data_offsets"] = json!([5, 9]);
        assert!(parse(&frame(&v.to_string(), 9)).is_err());
    }
    #[test]
    fn manifest_and_auxiliary_shards() {
        let idx = json!({"weight_map":{"x":"a","y":"b"}});
        assert!(claim(&idx, "a", "x", false).is_ok());
        assert!(claim(&idx, "a", "y", false).is_err());
        assert!(claim(&idx, "a", "z", false).is_err());
        assert!(claim(&idx, "extra", "z", true).is_ok());
        assert!(claim(&idx, "extra", "x", true).is_err());
    }
}
