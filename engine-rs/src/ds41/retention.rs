//! A cost prior for deterministic expert replacement. The table has no
//! model parameters. Rows are indexed by logical (layer, expert), never by
//! physical slot, the current hint order or local IO completion time.
use sha2::{Digest, Sha256};
use std::io::Read;

const HEADER: usize = 24;
const KEYS: usize = 40 * 384;
const SIZE: usize = HEADER + KEYS + 32;
const EXTENDED: usize = SIZE + 2 * KEYS;

pub(super) struct Table {
    pub(super) costs: Box<[u8]>,
    pub(super) priming: Option<Box<[u64]>>,
    pub(super) defer: Option<(usize, Box<[u64]>)>,
    pub(super) placement: Option<(usize, Box<[u16]>)>,
    pub(super) digest: [u8; 32],
}

fn parse(input: &[u8]) -> Result<Table, &'static str> {
    let extended = input.starts_with(b"DS4KEEP4");
    if input.len() != if extended { EXTENDED } else { SIZE } {
        return Err("invalid size or version");
    }
    let version = match &input[..8] {
        b"DS4KEEP1" => 0,
        b"DS4KEEP2" => 1,
        b"DS4KEEP3" | b"DS4KEEP4" => {
            let slots = u32::from_le_bytes(input[20..24].try_into().unwrap());
            if !(9984..=10240).contains(&slots) {
                return Err("invalid deferred capacity");
            }
            slots
        }
        _ => return Err("invalid size or version"),
    };
    for (word, value) in input[8..HEADER].chunks_exact(4).zip([40_u32, 384, 64, version]) {
        if word != value.to_le_bytes() {
            return Err("incompatible dimensions or units");
        }
    }
    let (body, tag) = input.split_at(input.len() - 32);
    let digest: [u8; 32] = Sha256::digest(body).into();
    if digest != tag {
        return Err("checksum mismatch");
    }
    // V1 uses the original Q6 price. V2 biases 32..128 down to
    // 0..96 so the high bit can identify useful synthetic priming
    // experts. V3 uses the same high bit for a capacity-specific
    // deferral hint, without modifying placement or replacement.
    // V4 appends one slot per key to the unmodified V1 prices.
    // The optional layout is physical, with u16::MAX meaning omitted.
    let placement = if extended {
        let mut taken = vec![false; version as usize];
        let mut slots = Vec::with_capacity(KEYS);
        for pair in body[HEADER + KEYS..].chunks_exact(2) {
            let s = u16::from_le_bytes(pair.try_into().unwrap());
            if s != u16::MAX {
                let valid = taken.get_mut(s as usize).ok_or("invalid startup slot")?;
                if std::mem::replace(valid, true) {
                    return Err("duplicate startup slot");
                }
            }
            slots.push(s);
        }
        if !taken.iter().any(|&v| v) {
            return Err("empty startup layout");
        }
        Some((version as usize, slots.into_boxed_slice()))
    } else {
        None
    };

    let mut costs = Box::<[u8]>::from(&body[HEADER..HEADER + KEYS]);
    let mut marker = if !extended && version != 0 {
        let mut bits = vec![0u64; KEYS / 64];
        for (k, v) in costs.iter_mut().enumerate() {
            bits[k >> 6] |= u64::from(*v >> 7) << (k & 63);
            *v = (*v & 127) + 32;
        }
        Some(bits.into_boxed_slice())
    } else {
        None
    };
    if !costs.iter().all(|x| (32..=128).contains(x)) {
        return Err("cost outside [0.5, 2]");
    }
    Ok(Table {
        costs,
        priming: if version == 1 { marker.take() } else { None },
        placement,
        defer: marker.map(|m| (version as usize, m)),
        digest,
    })
}

fn read(path: &std::ffi::OsStr) -> Result<Table, String> {
    let size = match std::fs::metadata(path).map_err(|e| e.to_string())?.len() {
        n if n == EXTENDED as u64 => EXTENDED,
        _ => SIZE,
    };
    let file = super::super::ahead::open_table(path, size)?;
    let mut buf = Vec::with_capacity(size);
    file.take(size as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|err| err.to_string())?;
    parse(&buf).map_err(str::to_owned)
}

pub(super) fn open() -> Option<Table> {
    let path = std::env::var_os("DS41_EXPERT_RETENTION_FILE")?;
    if path.is_empty() {
        return None;
    }
    match read(&path) {
        Ok(table) => Some(table),
        Err(err) => {
            // Both ranks still reach the same placement collective. A
            // one-sided error must not allow different eviction orders.
            eprintln!("[ds41-retention] ignoring invalid table: {err}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal(data: &mut [u8]) {
        let (body, tag) = data.split_at_mut(data.len() - 32);
        tag.copy_from_slice(&Sha256::digest(body));
    }

    fn valid() -> Vec<u8> {
        let mut data = b"DS4KEEP1".to_vec();
        for word in [40_u32, 384, 64, 0] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.resize(SIZE, 64);
        data[HEADER] = 32;
        data[HEADER + KEYS - 1] = 128;
        seal(&mut data);
        data
    }

    #[test]
    fn retention_format_extent_and_units() {
        let v = valid();
        let t = parse(&v).unwrap();
        assert_eq!(&*t.costs, &v[HEADER..SIZE - 32]);
        assert_eq!(t.digest, &v[SIZE - 32..]);
        for i in [0, 1, 7, 8, HEADER, HEADER + KEYS - 1, SIZE - 1] {
            assert!(parse(&v[..i]).is_err());
        }
        let mut extra = v.clone();
        extra.push(0);
        assert!(parse(&extra).is_err());
        for i in [0, 7, 8, 12, 16, 20, 23] {
            let mut d = v.clone();
            d[i] ^= 1;
            seal(&mut d);
            assert!(parse(&d).is_err());
        }
        for i in [HEADER, HEADER + KEYS - 1, SIZE - 32, SIZE - 1] {
            let mut d = v.clone();
            d[i] ^= 1;
            assert!(matches!(parse(&d), Err("checksum mismatch")));
        }
        for invalid in [0, 31, 129, 255] {
            let mut d = v.clone();
            d[HEADER + KEYS - 1] = invalid;
            seal(&mut d);
            assert!(matches!(parse(&d), Err("cost outside [0.5, 2]")));
        }
    }

    #[test]
    fn priming_marker_roundtrips_all_prices_and_boundaries() {
        let mut data = valid();
        assert!(parse(&data).unwrap().priming.is_none());
        data[7] = b'2';
        seal(&mut data);
        assert!(parse(&data).is_err());
        data[20] = 1;
        for (i, byte) in data[HEADER..HEADER + KEYS].iter_mut().enumerate() {
            *byte = (i % 97) as u8 | if (i / 97) % 2 == 0 { 0 } else { 128 };
        }
        seal(&mut data);
        let table = parse(&data).unwrap();
        let bits = table.priming.unwrap();
        for i in 0..KEYS {
            assert_eq!(table.costs[i], 32 + (i % 97) as u8);
            assert_eq!(bits[i / 64] >> (i % 64) & 1, (i / 97) as u64 & 1);
        }
        data[HEADER] ^= 128;
        assert!(parse(&data).is_err());
        for bad in [97, 127, 225, 255] {
            data[HEADER + KEYS - 1] = bad;
            seal(&mut data);
            assert!(parse(&data).is_err());
        }
    }

    #[test]
    fn deferral_is_distinct_from_priming_and_covers_capacity() {
        let mut d = valid();
        assert!(parse(&d).unwrap().defer.is_none());
        d[7] = b'3';
        d[HEADER] = 128;
        d[HEADER + KEYS - 1] = 224;
        for n in [0u32, 1, 9983, 9984, 10001, 10240, 10241, u32::MAX] {
            d[20..24].copy_from_slice(&n.to_le_bytes());
            seal(&mut d);
            let parsed = parse(&d);
            assert_eq!(parsed.is_ok(), (9984..=10240).contains(&n));
            if let Ok(t) = parsed {
                let (size, bits) = t.defer.unwrap();
                assert!(t.priming.is_none());
                assert_eq!(size, n as usize);
                assert_eq!((bits[0], bits[KEYS / 64 - 1]), (1, 1 << 63));
                assert_eq!((t.costs[0], t.costs[KEYS - 1]), (32, 128));
                d[20] ^= 1;
                assert!(parse(&d).is_err());
                d[20] ^= 1;
            }
        }
    }

    #[test]
    fn physical_layout_validates_digest_extent_and_injective_slots() {
        let mut d = valid();
        d[7] = b'4';
        d[20..24].copy_from_slice(&10240_u32.to_le_bytes());
        seal(&mut d);
        assert!(parse(&d).is_err());
        d.truncate(HEADER + KEYS);
        d.resize(EXTENDED, 255);
        seal(&mut d);
        assert!(matches!(parse(&d), Err("empty startup layout")));
        let base = HEADER + KEYS;
        let end = EXTENDED - 32;
        d[base..base + 2].fill(0);
        d[end - 2..end].copy_from_slice(&10239_u16.to_le_bytes());
        seal(&mut d);
        let t = parse(&d).unwrap();
        assert_eq!((t.costs[0], t.costs[KEYS - 1]), (32, 128));
        assert!(t.priming.is_none() && t.defer.is_none());
        let (cap, p) = t.placement.unwrap();
        assert_eq!((cap, p[0], p[1], p[KEYS - 1]), (10240, 0, u16::MAX, 10239));
        for i in [7, 20, HEADER, base, end - 1, end] {
            d[i] ^= 1;
            assert!(parse(&d).is_err());
            d[i] ^= 1;
        }
        for v in [0u16, 10239, 10240, 65534] {
            d[base + 2..base + 4].copy_from_slice(&v.to_le_bytes());
            seal(&mut d);
            assert!(parse(&d).is_err());
        }
        d[7] = b'3';
        seal(&mut d);
        assert!(parse(&d).is_err());
    }

    #[test]
    fn retention_regular_file_only() {
        let p = std::env::temp_dir().join(format!("ds41-retention-{}", std::process::id()));
        std::fs::create_dir(&p).unwrap();
        let f = p.join("weights");
        assert!(read(p.as_os_str()).is_err());
        assert!(read(f.as_os_str()).is_err());
        let v = valid();
        std::fs::write(&f, &v).unwrap();
        assert_eq!(read(f.as_os_str()).unwrap().digest, &v[SIZE - 32..]);
        std::fs::write(&f, &v[..SIZE - 1]).unwrap();
        assert!(read(f.as_os_str()).is_err());
        std::fs::remove_file(f).unwrap();
        std::fs::remove_dir(p).unwrap();
    }
}
