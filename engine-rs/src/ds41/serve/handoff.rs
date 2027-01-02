//! A bounded set of immutable encoder states, shared with the asynchronous
//! writer. KV rows stay in their original lease. No disk reads, publication
//! delays or duplicate disk writes for a private hit. In-place reuse fences
//! the donor before overwriting it. A private branch fences only its target.
use super::super::stable_prefill::Rules;
use super::{pcache_core, prefill_share, Model, Store, Tensor};
use serde_json::Value;
use std::collections::HashMap;

// At most eight fixed-state handles per rank, independent of prompt length.
// Eviction drops handles only. The writer retains its own references until
// its stream completes. Duplicate saves can reuse an older disk ID.
const MAX_FRAMES: usize = 8;

pub(super) struct Relay {
    id: u64,
    serial: u64,
    local_only: bool,
    len: usize,
    kind: usize,
    fixed: HashMap<String, Tensor>,
    meta: Value,
}

impl Relay {
    pub(super) fn retain(
        len: usize,
        kind: usize,
        fixed: &[(String, pcache_core::Part)],
        meta: &serde_json::Map<String, Value>,
    ) -> Self {
        // The donor already owns both raw and Engram histories. Do not
        // duplicate either of them on the normal save path.
        let fixed = fixed
            .iter()
            .filter_map(|(key, part)| match part {
                pcache_core::Part::Dev(t) => Some((key.clone(), t.shallow_clone())),
                pcache_core::Part::Host { .. } => None,
            })
            .collect();
        Self {
            id: 0,
            serial: 0,
            local_only: false,
            len,
            kind,
            fixed,
            meta: Value::Object(meta.clone()),
        }
    }

    pub(super) fn fits(&self, pos: usize) -> bool {
        self.len <= pos
    }

    pub(super) fn publish(
        mut self,
        saved: Option<u64>,
        pc: &pcache_core::Cache,
        stores: &mut [Store],
        from: usize,
    ) {
        // A deduplicated save owns the new local rows and fixed state only.
        // Same token IDs need not imply identical arithmetic in native mode.
        self.local_only = saved.is_none();
        let Some(id) =
            saved.or_else(|| pc.checkpoint_id(&stores[from].history[..self.len], self.kind))
        else {
            return;
        };
        self.id = id;
        stores[from].relay.retain(|r| r.id != id);
        self.serial = stores
            .iter()
            .filter_map(|s| s.relay.last().map(|r| r.serial))
            .max()
            .unwrap_or(0)
            + 1;
        let count = stores.iter().map(|s| s.relay.len()).sum::<usize>();
        if count >= MAX_FRAMES {
            let oldest = stores
                .iter()
                .enumerate()
                .filter_map(|(i, s)| Some((s.relay.first()?.serial, i)))
                .min()
                .unwrap();
            stores[oldest.1].relay.remove(0);
        }
        stores[from].relay.push(self);
    }

    fn load(&self, s: &Store, pc: &pcache_core::Cache, ids: &[i64]) -> Option<pcache_core::Loaded> {
        let disk = pc.entry_segs(self.id)?;
        let segs = if self.local_only { &[][..] } else { disk };
        self.from_lease(s, ids, segs)
    }

    fn from_lease(&self, s: &Store, ids: &[i64], segs: &[u64]) -> Option<pcache_core::Loaded> {
        let n = ids.len();
        if self.len != n
            || !s.segs.starts_with(segs)
            || s.history.get(..n) != Some(ids)
            || s.seq.pos < n as i64
            || s.seq.cap < n as i64
        {
            return None;
        }
        let mut owned: HashMap<_, _> = self
            .fixed
            .iter()
            .map(|(k, t)| {
                let v = if k.starts_with("ced_") {
                    t.copy()
                } else {
                    t.shallow_clone()
                };
                (k.clone(), v)
            })
            .collect();
        owned.insert("hist".into(), Tensor::from_slice(s.seq.hist.get(..n)?));
        Some(pcache_core::Loaded {
            which: self.kind,
            ids: ids.to_vec(),
            owned,
            meta: self.meta.clone(),
            segs: segs.to_vec(),
        })
    }
}

pub(super) fn select(
    stores: &[Store],
    pc: &pcache_core::Cache,
    rules: Rules,
    prompt: &[i64],
    sealed: usize,
    disk: Option<(u64, usize)>,
) -> Option<(usize, usize, u64)> {
    let valid = rules.encoder_filter(prompt);
    let mut best = None;
    for (i, s) in stores.iter().enumerate() {
        if s.busy {
            continue;
        }
        for r in &s.relay {
            // A full RAM frame wins ties. Prefer the very same in-memory
            // checkpoint to its file, whether or not rename has finished.
            if r.len <= sealed
                || disk.is_some_and(|(id, n)| n > r.len || (n == r.len && id != r.id))
                || !valid(r.len, r.kind)
                || s.history.get(..r.len) != prompt.get(..r.len)
                || !pc
                    .entry_segs(r.id)
                    .is_some_and(|ss| r.local_only || s.segs.starts_with(ss))
            {
                continue;
            }
            best = best.max(Some((r.len, r.serial, r.id, i)));
        }
    }
    best.map(|(n, _, id, i)| (i, n, id))
}

pub(super) fn install(
    m: &Model,
    pc: &mut Option<pcache_core::Cache>,
    stores: &mut [Store],
    from: usize,
    to: usize,
    id: Option<u64>,
    ids: &[i64],
) -> bool {
    let n = ids.len();
    let s = &stores[from];
    // A RAM-only image boundary has no disk identity or segment ancestry.
    let cut = s.picture_cut.clone();
    let candidate = match id {
        Some(id) => s
            .relay
            .iter()
            .find(|r| r.id == id)
            .and_then(|r| r.load(s, pc.as_ref()?, ids)),
        None if s.sealed => cut.as_ref().and_then(|r| r.from_lease(s, ids, &[])),
        None => None,
    };
    let d = if from == to {
        super::pc_fence(pc, stores, to);
        let d = &mut stores[to];
        m.reset_seq_keeping_prefix(&mut d.seq, n as i64);
        d
    } else {
        let (s, d) = prefill_share::private_target(pc, stores, from, to);
        m.reset_seq_keeping_prefix(&mut d.seq, n as i64);
        if candidate.is_some() && d.seq.cap > n as i64 {
            prefill_share::copy_rows(m, &s.seq, &mut d.seq, 0, n as i64, false);
        }
        d
    };
    d.history.clear();
    d.lookup_idx.clear();
    // On failure clear any copied rows too, even if installation rejected
    // the header before setting seq.pos.
    d.seq.hw = n as i64;
    let local = candidate.and_then(|mut l| {
        let segs = std::mem::take(&mut l.segs);
        let kind = l.which;
        m.install_checkpoint(&mut d.seq, l, id.is_none()).ok()?;
        Some((segs, kind))
    });
    if !pcache_core::agree(local.is_some(), m.dev) {
        m.reset_seq(&mut d.seq);
        return false;
    }
    d.history.extend_from_slice(ids);
    let (segs, kind) = local.unwrap();
    d.segs = segs;
    // Advance identical LRU clocks on every rank only after global success.
    if let Some(id) = id {
        pc.as_mut().unwrap().touch(ids, kind);
        eprintln!("[ds41-handoff] from={from} to={to} len={n} id={id}");
    } else {
        d.picture_cut = cut;
    }
    true
}
