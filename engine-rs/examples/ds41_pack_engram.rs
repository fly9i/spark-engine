//! Offline, local only. cargo build --release --example ds41_pack_engram
//! ds41_pack_engram FILE.safetensors LAYER OUTPUT_DIRECTORY [--scales|--striped] [--verify]
//! Never modifies a checkpoint or replaces a published derivative.
//! --verify is a separate full read-back against the original two tensors.
#[path = "../src/ds41/engram/pages.rs"]
mod pages;
#[path = "../src/ds41/engram/scales.rs"]
mod scales;
use pages::*;
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[cfg(target_arch = "aarch64")]
const DIRECT: i32 = 0o200000;
#[cfg(not(target_arch = "aarch64"))]
const DIRECT: i32 = 0o40000;

const BATCH: usize = 4096;
#[repr(C, align(4096))]
#[derive(Clone)]
struct Aligned([u8; PAGE]);
fn bytes(b: &mut [Aligned]) -> &mut [u8] {
    // SAFETY: sole field starts at offset zero and spans the full type.
    const _: () = assert!(std::mem::size_of::<Aligned>() == PAGE);
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), std::mem::size_of_val(b)) }
}
fn read_at<'a>(f: &File, start: usize, len: usize, buf: &'a mut [Aligned]) -> io::Result<&'a [u8]> {
    let off = start % PAGE;
    let need = (off + len).div_ceil(PAGE);
    let b = bytes(&mut buf[..need]);
    let mut got = 0;
    while got < off + len {
        let n = f.read_at(&mut b[got..], (start - off + got) as u64)?;
        if n == 0 || (n % PAGE != 0 && got + n < off + len) {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short direct read"));
        }
        got += n;
    }
    Ok(&b[off..off + len])
}

fn tensor_spans(input: &Path, layer: usize) -> Result<(Source, File), Box<dyn std::error::Error>> {
    let mut f = File::open(input)?;
    let mut l = [0; 8];
    f.read_exact(&mut l)?;
    let n = usize::try_from(u64::from_le_bytes(l))?;
    if n > 64 * 1024 * 1024 {
        return Err("unreasonable safetensors header".into());
    }
    let mut h = vec![0; n];
    f.read_exact(&mut h)?;
    let doc: serde_json::Value = serde_json::from_slice(&h)?;
    let r = |s: &str, ty: &str, width: usize| -> Option<(usize, usize)> {
        let v = doc.get(format!("layers.{layer}.engram.embed.{s}"))?;
        let shape = v.get("shape")?.as_array()?;
        let off = v.get("data_offsets")?.as_array()?;
        if v["dtype"] != ty || shape.len() != 2 || off.len() != 2 || shape[1] != width {
            return None;
        }
        let count: usize = shape[0].as_u64()?.try_into().ok()?;
        let rel = usize::try_from(off[0].as_u64()?).ok()?;
        if rel.checked_add(count.checked_mul(width)?)? as u64 != off[1].as_u64()? {
            return None;
        }
        Some((count, rel.checked_add(8 + n)?))
    };
    let (nw, w0) = r("weight", "F8_E4M3", W).ok_or("bad Engram weight descriptor")?;
    let (ns, s0) = r("scale", "F8_E8M0", S).ok_or("bad Engram scale descriptor")?;
    if nw != ns || nw == 0 || nw > u32::MAX as usize || !(w0 + nw * W <= s0 || s0 + ns * S <= w0) {
        return Err("invalid table span".into());
    }
    // Reopen with direct IO and check identity before consuming any payload.
    let direct = OpenOptions::new().read(true).custom_flags(DIRECT).open(input)?;
    let src = Source { layer, n: nw, w0, s0 };
    if src.header(&direct)? != src.header(&f)? {
        return Err("checkpoint changed at open".into());
    }
    Ok((src, direct))
}
fn process(input: &File, src: Source, out: &File, verify: bool) -> Result<(), Box<dyn std::error::Error>> {
    let hdr = src.header(input)?;
    let check = Check::new(&hdr);
    let mut buf = vec![Aligned([0u8; PAGE]); BATCH];
    if verify {
        if out.metadata()?.len() != src.bytes() || read_at(out, 0, PAGE, &mut buf)? != hdr {
            return Err("bad size or stale header".into());
        }
    } else {
        buf[0].0 = hdr;
        out.write_all_at(bytes(&mut buf[..1]), 0)?;
    }
    let mut wbuf = vec![Aligned([0u8; PAGE]); (BATCH * ROWS * W).div_ceil(PAGE) + 1];
    let mut sbuf = vec![Aligned([0u8; PAGE]); (BATCH * ROWS * S).div_ceil(PAGE) + 1];
    let begin = std::time::Instant::now();
    for off in (0..src.n).step_by(BATCH * ROWS) {
        let n = (src.n - off).min(BATCH * ROWS);
        let np = n.div_ceil(ROWS);
        let w = read_at(input, src.w0 + off * W, n * W, &mut wbuf)?;
        let s = read_at(input, src.s0 + off * S, n * S, &mut sbuf)?;
        let dst = (1 + off / ROWS) * PAGE;
        if verify {
            read_at(out, dst, np * PAGE, &mut buf)?;
        }
        let valid = buf[..np].par_iter_mut().enumerate().all(|(i, p)| {
            let page = &mut p.0;
            let count = (n - i * ROWS).min(ROWS);
            if !verify && count < ROWS {
                page.fill(0);
            }
            for j in 0..count {
                let u = i * ROWS + j;
                let row = (off + u) as u32;
                let weight = &w[u * W..(u + 1) * W];
                let scale = &s[u * S..(u + 1) * S];
                let at = META + j * TRAILER;
                if verify {
                    let m = &page[at..at + TRAILER];
                    if weight != &page[j * W..(j + 1) * W] || scale != &m[..S] || !check.valid(row, weight, m)
                    {
                        return false;
                    }
                } else {
                    page[j * W..(j + 1) * W].copy_from_slice(weight);
                    page[at..at + TRAILER].copy_from_slice(&check.trailer(row, weight, scale));
                }
            }
            true
        });
        if !valid {
            return Err(format!("mismatch within rows {off}..{}", off + n).into());
        }
        if !verify {
            out.write_all_at(bytes(&mut buf[..np]), dst as u64)?;
        }
        if off % (BATCH * ROWS * 1024) == 0 || off + n == src.n {
            eprintln!(
                "L{} verify={verify} {}/{} rows {:.3} s",
                src.layer,
                off + n,
                src.n,
                begin.elapsed().as_secs_f64()
            );
        }
    }
    if !verify {
        out.sync_all()?;
    }
    if out.metadata()?.len() != src.bytes() || src.header(input)? != hdr {
        return Err("input changed or bad output length".into());
    }
    Ok(())
}

fn process_scales<const STRIPED: bool>(
    input: &File,
    src: Source,
    out: &File,
    verify: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use scales::COUNT;
    const STEP: usize = 512;
    let h = scales::mapped_header(src, input, STRIPED)?;
    let check = Check::new(&h);
    let mut pages = vec![Aligned([0; PAGE]); STEP];
    let mut sb = vec![Aligned([0; PAGE]); (STEP * COUNT * S).div_ceil(PAGE) + 1];
    if verify {
        if out.metadata()?.len() != scales::bytes(src.n) || read_at(out, 0, PAGE, &mut pages)? != h {
            return Err("invalid scale index length or source".into());
        }
    } else {
        pages[0].0 = h;
        out.write_all_at(bytes(&mut pages[..1]), 0)?;
    }
    // Never mmap or rewrite the original. Use three sequential reads
    // for a batch, then transpose 8 KiB runs into the page layout.
    let mut scratch = vec![120u8; if STRIPED { STEP * COUNT * S } else { 0 }];
    let mut missing = 0usize;
    for start in (0..src.n).step_by(STEP * COUNT) {
        let n = (src.n - start).min(STEP * COUNT);
        let np = n.div_ceil(COUNT);
        let scales = if STRIPED {
            use scales::STRIPE;
            let page_count = src.n.div_ceil(COUNT);
            let buf = &mut scratch[..np * COUNT * S];
            // Padding is an ordinary, primary-only code and never
            // addressable. It cannot take any exception capacity.
            buf.fill(120);
            for part in 0..3 {
                let first = (part * page_count + start / COUNT) * STRIPE;
                let rows = src.n.saturating_sub(first).min(np * STRIPE);
                if rows == 0 {
                    continue;
                }
                let raw = read_at(input, src.s0 + first * S, rows * S, &mut sb)?;
                for (p, chunk) in raw.chunks(STRIPE * S).enumerate() {
                    let pos = (p * COUNT + part * STRIPE) * S;
                    if verify {
                        let (actual, slot) = scales::address(page_count, first + p * STRIPE);
                        if actual != start / COUNT + p || slot != part * STRIPE {
                            return Err("stripe mapping mismatch".into());
                        }
                    }
                    buf[pos..pos + chunk.len()].copy_from_slice(chunk);
                }
            }
            &buf[..]
        } else {
            read_at(input, src.s0 + start * S, n * S, &mut sb)?
        };
        let dst = (1 + start / COUNT) * PAGE;
        if verify {
            read_at(out, dst, np * PAGE, &mut pages)?;
        }
        let sum: Option<usize> = pages[..np]
            .par_iter_mut()
            .zip(scales.par_chunks(COUNT * S))
            .enumerate()
            .map(|(i, (b, raw))| {
                let num = (start / COUNT + i) as u32;
                let p = &mut b.0;
                if verify {
                    if !scales::valid(check, num, p) {
                        return None;
                    }
                    // A second reader decodes every row. Validate even fallback marks
                    // by requiring canonical bytes for this exact source.
                    let mut count = 0;
                    for (j, orig) in raw.chunks_exact(S).enumerate() {
                        match scales::get(p, j) {
                            Some(s) if s == orig => {}
                            Some(_) => return None,
                            None => count += 1,
                        }
                    }
                    let mut canonical = [0; PAGE];
                    let m = scales::encode(check, num, raw, &mut canonical);
                    (m == count && *p == canonical).then_some(count)
                } else {
                    Some(scales::encode(check, num, raw, p))
                }
            })
            .sum();
        missing += sum.ok_or("scale index verification failed")?;
        if !verify {
            out.write_all_at(bytes(&mut pages[..np]), dst as u64)?;
        }
    }
    if !verify {
        out.sync_all()?
    }
    if out.metadata()?.len() != scales::bytes(src.n) || scales::mapped_header(src, input, STRIPED)? != h {
        return Err("scale source changed or output short".into());
    }
    println!(
        "{} scale rows {}, original reads needed {}, {} bytes",
        if verify { "verified" } else { "encoded" },
        src.n,
        missing,
        scales::bytes(src.n)
    );
    Ok(())
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().collect();
    let striped = a.get(4).is_some_and(|x| x == "--striped");
    let scale_only = striped || a.get(4).is_some_and(|x| x == "--scales");
    let flags = 4 + usize::from(scale_only);
    let verify = a.len() == flags + 1 && a[flags] == "--verify";
    if !verify && a.len() != flags {
        return Err(
            "usage: ds41_pack_engram FILE.safetensors LAYER OUTPUT_DIRECTORY [--scales|--striped] [--verify]"
                .into(),
        );
    }
    let layer = a[2].to_str().ok_or("invalid layer")?.parse()?;
    let (src, f) = tensor_spans(a[1].as_ref(), layer)?;
    let dir = Path::new(&a[3]);
    if !dir.is_dir() {
        return Err("expected an existing private directory".into());
    }
    let name = dir.join(if scale_only {
        scales::name(layer)
    } else {
        filename(layer)
    });
    let run = if striped {
        process_scales::<true>
    } else if scale_only {
        process_scales::<false>
    } else {
        process
    };
    let len = if scale_only {
        scales::bytes(src.n)
    } else {
        src.bytes()
    };
    if verify {
        let result = OpenOptions::new().read(true).custom_flags(DIRECT).open(&name)?;
        return run(&f, src, &result, true);
    }
    if name.try_exists()? {
        return Err("output already exists".into());
    }
    let tmp = dir.join(format!(".engram-{}-{}.partial", layer, std::process::id()));
    let out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(DIRECT)
        .open(&tmp)?;
    let cleanup = Temp(tmp);
    run(&f, src, &out, false)?;
    // Publish only a complete, durable file. hard_link fails if another
    // writer already won. The private temporary name is always removed.
    std::fs::hard_link(&cleanup.0, &name)?;
    drop(cleanup);
    File::open(dir)?.sync_all()?;
    println!("published {} rows, {} bytes", src.n, len);
    Ok(())
}
