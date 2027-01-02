// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Compute the reference masked reductions on one compact dictionary,
//! then expand into four streams or supply the dictionary to mHC.
use super::super::kern;
use super::{embed_dict, prof, sp_rs, Kind, Model, SpPart, Tensor};
use super::{embed_first, embed_pages};
use std::sync::{Once, OnceLock};

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_EMBED_UNIQUE").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}
pub(super) fn expand(m: &Model, ids: &[i64], parts: &[SpPart]) -> Option<embed_first::Embeddings> {
    if mode() == 0 || (m.c.hc, m.c.dim) != (4, 5120) {
        return None;
    }
    let plan = embed_dict::plan(ids, parts, m.c.vocab, m.sp.rank, m.sp.world)?;
    let n = plan.width;
    let index = kern::upload_i64(&plan.lookup, m.dev);
    let entries = kern::upload_i64(&plan.entries, m.dev);
    // Reuse the precise clamped index, multiply-by-mask and rank ordered
    // reduction, including their sign of zero at vocabulary boundaries.
    let reduced = prof("embed", || sp_rs(&m.sp_embed_partial(&entries), n));
    assert!(reduced.kind() == Kind::BFloat16 && reduced.is_contiguous());
    let mut off = 0;
    let result: Vec<_> = parts
        .iter()
        .map(|&(_, _, l, _, _)| {
            let out = kern::HcStreams::embedding(&reduced, index.narrow(0, off, l));
            off += l;
            out
        })
        .collect();
    static NOTE: Once = Once::new();
    NOTE.call_once(|| {
        eprintln!(
            "[ds41-embed-unique] rank{} mode={} parts={} rows={} width={}",
            m.sp.rank,
            mode(),
            parts.len(),
            off,
            n
        )
    });
    let dict = if embed_first::mode() != 0 {
        embed_pages::pages(parts, &plan.lookup).map(|p| (p, reduced))
    } else {
        None
    };
    Some(embed_first::Embeddings {
        residuals: result,
        dict,
    })
}
pub(super) fn check(out: &[kern::HcStreams], reference: &[Tensor]) {
    assert_eq!(out.len(), reference.len());
    let mut bytes = 0;
    for (i, (g, w)) in out.iter().zip(reference).enumerate() {
        let g = g.dense();
        assert_eq!(g.size(), w.size());
        assert!(
            g.view_dtype(Kind::Uint8).equal(&w.view_dtype(Kind::Uint8)),
            "unexpected embedding bits on part {i}"
        );
        bytes += g.numel() * 2;
    }
    eprintln!("[ds41-embed-unique] checked parts={} bytes={}", out.len(), bytes);
}
