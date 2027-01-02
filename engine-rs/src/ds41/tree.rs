//! DSpark confidence-guided tree verification for DS41 speculative decoding (DS41_SPEC_TREE, default on).
//!
//! Each sequence's verify input is a small rooted tree (`VerifyTree`) with node 0 as the pending token at `seq.pos`,
//! stored in topological order (`parents[0] = -1`, `parents[u] < u`). When a sequence has no alternate branches,
//! `is_chain()` is true and verification takes the existing linear path with zero overhead.

pub(super) mod joint;
pub(super) mod margin;
pub(super) mod sample;
pub(super) mod batch_value;
mod value;
pub(super) use value::try_leaf;

// This policy reuses the main chain's top-two packet and deliberately
// keeps the expensive alternate Markov chains disabled.
pub(super) fn leaf_requested() -> bool {
    static LEAF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEAF.get_or_init(|| std::env::var("DS41_SPEC_TREE").as_deref() == Ok("leaf"))
}
pub(super) fn value_mode() -> u8 { value::mode() }

/// DS41_SPEC_TREE (default on, 0 off, leaf for one margin sibling in serve): allow low-confidence draft steps to add top-2 alternate branches
/// (plus alt0's Markov continuation chain) into a verified tree when the cost model predicts higher tok/ms.
pub fn spec_tree_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_SPEC_TREE").map_or(true, |v| v != "0" && v != "leaf"))
}

/// Maximum batch size for tree branching (DS41_TREE_MAX_BATCH, default 1: c1 has the most GPU headroom for extra
/// branch rows; at c2+ two sequences' main chains already saturate MoE expert reads).
pub fn tree_max_batch() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_TREE_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 2))
}

/// Conservative multiplier on the estimated top-2 branch acceptance probability (DS41_TREE_SCALE, default 0.75).
pub fn tree_scale() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS41_TREE_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.75))
}

/// Primary-token probability ceiling above which a step is considered confident enough not to hedge with an alternate
/// branch (DS41_TREE_MAX_P1, default 0.62; 1.0 disables the gate). Prevents moderate-confidence prose steps from
/// inflating verify rows while preserving full tree gains on uncertain zh_prose / story steps.
pub fn tree_max_p1() -> f64 {
    static P: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DS41_TREE_MAX_P1").ok().and_then(|v| v.parse().ok()).unwrap_or(0.62))
}

/// Maximum total nodes (including root) in one sequence's verify tree (DS41_TREE_MAX_NODES, default 12).
pub fn tree_max_nodes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_TREE_MAX_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(12).clamp(2, 16))
}

/// DS41_ALT1_CHAIN (default off; 1 on): also capture alt_toks[1]'s Markov continuation chain in the same C12 weight pass.
pub fn alt1_chain_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_ALT1_CHAIN").is_ok_and(|v| v == "1"))
}

/// Top-2 draft branch candidates captured for one sequence alongside DSpark's primary chain.
#[derive(Clone, Debug)]
pub struct DraftBranch {
    pub raw_margin: bool, // unmodified greedy head, valid for the margin model
    /// 2nd-best token at each primary step `j = 0..blk` (parent is primary step `j - 1`, or root for `j == 0`).
    pub alt_toks: Vec<i64>,
    /// Score margin `val1 - val2` at each primary step `j = 0..blk` (`>= 0`; large/inf means negligible alt).
    pub alt_margins: Vec<f32>,
    /// Markov continuation tokens `[alt0_1, alt0_2, ...]` following `alt_toks[0]` at steps `1..blk`.
    pub alt0_chain: Vec<i64>,
    /// Confidence logits for `alt0_chain`.
    pub alt0_confs: Vec<f32>,
    /// Markov continuation tokens `[alt1_2, alt1_3, ...]` following `alt_toks[1]` at steps `2..blk`.
    pub alt1_chain: Vec<i64>,
    /// Confidence logits for `alt1_chain`.
    pub alt1_confs: Vec<f32>,
    /// Optional parallel branch injected from n-gram prompt/global lookup: `(depth, tokens, conf_logits)`.
    pub lookup_branch: Option<(usize, Vec<i64>, Vec<f32>)>,
}

/// Verification tree for one sequence: node 0 is the pending token (`depth = 0`, `parent = -1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyTree {
    pub ids: Vec<i64>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
}

impl VerifyTree {
    pub fn chain(ids: Vec<i64>) -> Self {
        let n = ids.len();
        assert!(n >= 1, "empty VerifyTree");
        let parents: Vec<i32> = (0..n).map(|u| u as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|u| u as i32).collect();
        VerifyTree { ids, parents, depths }
    }

    pub fn len(&self) -> usize { self.ids.len() }

    pub fn is_chain(&self) -> bool {
        self.parents.iter().enumerate().all(|(u, &p)| p == u as i32 - 1)
    }

    pub fn max_depth(&self) -> usize {
        self.depths.iter().copied().max().unwrap_or(0) as usize
    }

    /// Ancestor node indices from root (depth 0) to `u` (depth `depths[u]`), inclusive.
    pub fn ancestors(&self, u: usize) -> Vec<usize> {
        let mut path = Vec::with_capacity(self.depths[u] as usize + 1);
        let mut cur = u as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = self.parents[cur as usize];
        }
        path.reverse();
        path
    }

    /// Per-node ancestor table `[u][d]` = chunk row index of `u`'s ancestor at depth `d` (`0 <= d <= depths[u]`).
    pub fn anc_table(&self) -> Vec<[u8; 16]> {
        let mut tab = vec![[0u8; 16]; self.len()];
        for u in 0..self.len() {
            let anc = self.ancestors(u);
            assert!(anc.len() <= 16, "VerifyTree depth {} exceeds 15", anc.len() - 1);
            for (d, &a) in anc.iter().enumerate() {
                tab[u][d] = a as u8;
            }
        }
        tab
    }

    /// Primary chain membership: root 0 and the first child of each primary-chain node (unique depth per primary node).
    pub fn main_chain_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.len()];
        mask[0] = true;
        let mut cur = 0i32;
        for u in 1..self.len() {
            if self.parents[u] == cur {
                mask[u] = true;
                cur = u as i32;
            }
        }
        mask
    }

    /// Length of the primary chain (`main_chain_mask().iter().filter(|&&b| b).count()`).
    pub fn main_chain_len(&self) -> usize {
        self.main_chain_mask().iter().filter(|&&b| b).count()
    }
}

#[derive(Clone)]
struct Cand {
    parent_key: usize, // index into per-seq candidate list (0 = root)
    tok: i64,
    depth: usize,
    prob: f64,
    is_branch: bool,
}

/// Cost-model greedy tree builder across a batch of sequences (generalizes linear `choose_drafts`).
///
/// Guarantees:
/// - When `spec_tree_on()` is false or all `branches` are `None` or no branch beats the cost model, returns pure
///   linear chains identical to `choose_drafts`.
/// - Total rows across the batch never exceed `max_rows`.
/// - If any sequence gets a branch, total batch rows stay `<= max_rows.min(16)` (so `MidGraph` runs all 32
///   non-source layers inside captured CUDA graphs).
/// Stateless deterministic submodular MoE verify cost model (`DS41_SPEC_PHYS`):
/// - `Coupon`: `t0,c_seq,c_exp,c_lin,c_ctx[,rho]` — Coupon-Collector expert union `1 - (1 - rho)^R` (ideal for TP2 NVMe cold-expert cache).
/// - `Depth`: `depth:t0,c_seq,row_b1_lo,row_b1_hi,row_batch,alpha,c_ctx` — per-sequence depth `R/B` concavity for `B >= 2`
///   (captures intra-sequence expert reuse so `(B=4, R=28)` has lower marginal cost than `(B=8, R=28)`) combined with exact
///   `B = 1` Block-1 (`R <= 6`) vs Block-2/chain2 (`R > 6`) piecewise slope.
/// Zero cross-request history state -> 100% deterministic and identical across all users and traffic orderings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhysCost {
    Coupon {
        t0: f64,
        c_seq: f64,
        c_exp: f64,
        c_lin: f64,
        c_ctx: f64,
        rho: f64,
    },
    Depth {
        t0: f64,
        c_seq: f64,
        row_b1_lo: f64,
        row_b1_hi: f64,
        row_batch: f64,
        alpha: f64,
        c_ctx: f64,
    },
}

impl PhysCost {
    /// Compare the coefficients that actually drive each rank's local
    /// row allocation. JSON number conversion must not round a boundary.
    pub(super) fn config_bits(self) -> Vec<u64> {
        match self {
            Self::Coupon { t0, c_seq, c_exp, c_lin, c_ctx, rho } =>
                [t0, c_seq, c_exp, c_lin, c_ctx, rho].map(f64::to_bits).to_vec(),
            Self::Depth { t0, c_seq, row_b1_lo, row_b1_hi, row_batch, alpha, c_ctx } =>
                [t0, c_seq, row_b1_lo, row_b1_hi, row_batch, alpha, c_ctx].map(f64::to_bits).to_vec(),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("off") {
            return None;
        }
        if let Some(rest) = t.strip_prefix("depth:").or_else(|| t.strip_prefix("DEPTH:")) {
            let v: Vec<f64> = rest.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
            if v.len() < 7 || !v.iter().all(|x| x.is_finite()) {
                return None;
            }
            let alpha = v[5].clamp(0.50, 1.00);
            return Some(Self::Depth {
                t0: v[0],
                c_seq: v[1],
                row_b1_lo: v[2],
                row_b1_hi: v[3],
                row_batch: v[4],
                alpha,
                c_ctx: v[6],
            });
        }
        let v: Vec<f64> = t.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
        if v.len() < 5 || !v.iter().all(|x| x.is_finite()) {
            return None;
        }
        let rho = if v.len() >= 6 && v[5] > 0.0 && v[5] < 1.0 { v[5] } else { 8.0 / 128.0 };
        Some(Self::Coupon { t0: v[0], c_seq: v[1], c_exp: v[2], c_lin: v[3], c_ctx: v[4], rho })
    }

    fn ordered_cost(self, b: usize, max_ctx: i64, fast: bool) -> impl FnMut(usize) -> f64 {
        let mut prev = b;
        let mut sum = 0.0;
        move |r| {
            if let Self::Depth { t0, c_seq, row_batch, alpha, c_ctx, .. } = self {
                if b > 1 {
                    debug_assert!(r >= prev);
                    let bf = b as f64;
                    if prev == b { sum = row_batch * bf; }
                    for k in prev+1..=r { sum += row_batch * (k as f64 / bf).powf(alpha - 1.0); }
                    prev = r;
                    let t0 = if fast { (t0 - 2.8).max(8.0) } else { t0 };
                    let l = max_ctx.max(0) as f64;
                    let ctx = if c_ctx > 0.0 && l > 0.0 { c_ctx * (l / (l + 16384.0)) } else { 0.0 };
                    return t0 + c_seq * bf + sum + ctx;
                }
            }
            self.eval(b, r, max_ctx, fast)
        }
    }

    pub fn eval(&self, b: usize, r: usize, max_ctx: i64, is_fastpath: bool) -> f64 {
        let l = max_ctx.max(0) as f64;
        match *self {
            Self::Coupon { t0, c_seq, c_exp, c_lin, c_ctx, rho } => {
                // Lookup fast-path skips the 3-layer MTP draft step (~2.8 ms on TP3).
                let t0 = if is_fastpath { (t0 - 2.8).max(8.0) } else { t0 };
                let u = 1.0 - (1.0 - rho).powi(r as i32);
                let ctx = if c_ctx > 0.0 && l > 0.0 { c_ctx * (l / (l + 16384.0)) } else { 0.0 };
                t0 + c_seq * b as f64 + c_exp * u + c_lin * r as f64 + ctx
            }
            Self::Depth { t0, c_seq, row_b1_lo, row_b1_hi, row_batch, alpha, c_ctx } => {
                let t0 = if is_fastpath { (t0 - 2.8).max(8.0) } else { t0 };
                let ctx = if c_ctx > 0.0 && l > 0.0 { c_ctx * (l / (l + 16384.0)) } else { 0.0 };
                if b <= 1 {
                    let lo = r.min(6) as f64;
                    let hi = r.saturating_sub(6) as f64;
                    t0 + c_seq * b as f64 + row_b1_lo * lo + row_b1_hi * hi + ctx
                } else {
                    let base_rows = r.min(b) as f64;
                    let mut row_ms = row_batch * base_rows;
                    let bf = b as f64;
                    let exp = alpha - 1.0;
                    for k in (b + 1)..=r {
                        row_ms += row_batch * (k as f64 / bf).powf(exp);
                    }
                    t0 + c_seq * bf + row_ms + ctx
                }
            }
        }
    }
}

/// Parse `DS41_SPEC_PHYS` (`"t0,c_seq,c_exp,c_lin,c_ctx[,rho]"` or `"depth:t0,c_seq,row_b1_lo,row_b1_hi,row_batch,alpha,c_ctx"`;
/// `"0"` or `"off"` disables and falls back to linear `DS41_SPEC_COST`).
pub fn spec_phys() -> Option<PhysCost> {
    static P: std::sync::OnceLock<Option<PhysCost>> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DS41_SPEC_PHYS").ok().and_then(|s| PhysCost::parse(&s)))
}

/// Submodular concavity exponent for batched (`B >= 2`) verify row cost (`DS41_SPEC_ALPHA`, default 0.75; 1.0 = linear;
/// < 1.0 models MoE expert-union overlap across verify rows: marginal cost at row `r >= B` scales by `(r / B)^(alpha - 1)`).
pub fn spec_alpha() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| {
        std::env::var("DS41_SPEC_ALPHA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.50 && *v <= 1.00)
            .unwrap_or(0.75)
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_trees(
    toks: &[i64],
    drafts: &[Vec<i64>],
    confs: &[Vec<f32>],
    branches: &[Option<DraftBranch>],
    rooms: &[usize],
    temps: &[f32],
    max_rows: usize,
    cost_cfg: (f64, f64, f64),
    step_cfg: (usize, f64),
    extra_steps: &[(usize, f64)],
    calib: impl Fn(f32) -> (f64, f64),
) -> Vec<VerifyTree> {
    build_trees_ex(toks, drafts, confs, branches, rooms, temps, max_rows, cost_cfg, None, step_cfg, extra_steps, calib)
}

/// Extended tree builder supporting the stateless submodular physics cost model (`phys_cfg = Some((PhysCost, max_ctx, is_fastpath))`)
/// with an Exchange-Argument global exact `argmax_R (gain / cost)` search across all feasible total row counts `R in [B, row_lim]`,
/// avoiding greedy early-stop suboptimality on concave MoE costs and hardware step thresholds.
#[allow(clippy::too_many_arguments)]
pub fn build_trees_ex(
    toks: &[i64],
    drafts: &[Vec<i64>],
    confs: &[Vec<f32>],
    branches: &[Option<DraftBranch>],
    rooms: &[usize],
    temps: &[f32],
    max_rows: usize,
    cost_cfg: (f64, f64, f64),
    phys_cfg: Option<(PhysCost, i64, bool)>,
    step_cfg: (usize, f64),
    extra_steps: &[(usize, f64)],
    calib: impl Fn(f32) -> (f64, f64),
) -> Vec<VerifyTree> {
    let b = toks.len();
    let (base, seq_c, row_c) = cost_cfg;
    let tree_ok = spec_tree_on() && b <= tree_max_batch();
    let scale = tree_scale();
    let max_nodes = tree_max_nodes();
    let head = if b == 1 && phys_cfg.is_some_and(|(_,_,fast)| !fast) {
        branches[0].as_ref().filter(|br| margin::eligible(temps[0], &confs[0], br))
    } else { None };

    // Pure paths can be priced without constructing and dropping a tree pool.
    let (step_at, step_ms) = step_cfg;
    let mut steps: Vec<(usize, f64)> = Vec::new();
    if step_ms > 0.0 && step_at < max_rows {
        steps.push((step_at, step_ms));
    }
    for &(th, ms) in extra_steps {
        if ms > 0.0 && th < max_rows {
            if let Some(ex) = steps.iter_mut().find(|(t, _)| *t == th) {
                ex.1 += ms;
            } else {
                steps.push((th, ms));
            }
        }
    }
    steps.sort_by_key(|&(th, _)| th);

    if let Some((phys, _, is_fastpath)) = phys_cfg {
        if !is_fastpath && !spec_tree_on() && b == 1 && sample::in_range(temps[0])
            && sample::mode() != 0 {
            if let Some(br) = &branches[0] {
                let cap = max_rows.min(rooms[0].saturating_add(1));
                if let Some(t) = sample::select(toks[0], &drafts[0], &confs[0], br, temps[0], calib(temps[0]), phys, cap, &steps) {
                    return t;
                }
            }
        }
        if !is_fastpath && !spec_tree_on() && (2..=4).contains(&b) {
            let sampling = temps.iter().any(|&t| t > 0.);
            let mode = if sampling { batch_value::sample_mode() } else { batch_value::mode() };
            if mode != 0 {
                let tail: Option<&dyn Fn(f32) -> (f64, f64)> = if sampling { Some(&calib) } else { None };
                if let Some(t) = batch_value::select(toks, drafts, confs, branches, rooms, temps, max_rows, phys, &steps, tail) {
                    if sampling {
                        static NOTE: std::sync::Once = std::sync::Once::new();
                        NOTE.call_once(|| eprintln!("[ds41-sample-batch] keyed margins and joint prefix selection"));
                    }
                    if mode == 2 {
                        let kind = if sampling { "sample-batch" } else { "batch-value" };
                        eprintln!("[ds41-{kind}] b={b} rows={}", t.iter().map(VerifyTree::len).sum::<usize>());
                    }
                    return t;
                }
            }
        }
        if let Some(br) = head.filter(|_| !tree_ok && value::mode() != 0) {
            let cap = max_rows.min(rooms[0].saturating_add(1));
            if let Some(t) = value::select(toks[0], &drafts[0], &confs[0], br, phys, cap, &steps) {
                return t;
            }
        }
    }

    // Per-sequence pool of potential nodes; entry 0 is always the already-selected root.
    let mut pools: Vec<Vec<Cand>> = Vec::with_capacity(b);
    let mut chosen_node_id: Vec<Vec<Option<usize>>> = Vec::with_capacity(b);
    let mut trees: Vec<VerifyTree> = Vec::with_capacity(b);

    for s in 0..b {
        let (a, bb) = calib(temps[s]);
        let room = rooms[s];
        let m = drafts[s].len().min(room);
        let mut pool = vec![Cand { parent_key: 0, tok: toks[s], depth: 0, prob: 1.0, is_branch: false }];
        let mut main_keys = Vec::with_capacity(m);
        let mut p_main = Vec::with_capacity(m);
        let mut acc = 1.0f64;
        for j in 0..m {
            let p_step = match head {
                Some(br) => margin::main(confs[s][j], j, br),
                None => 1.0 / (1.0 + (-(a * confs[s][j] as f64 + bb)).exp()),
            };
            acc *= p_step;
            let parent_key = if j == 0 { 0 } else { main_keys[j - 1] };
            let key = pool.len();
            pool.push(Cand { parent_key, tok: drafts[s][j], depth: j + 1, prob: acc, is_branch: false });
            main_keys.push(key);
            p_main.push((p_step, acc));
        }

        if tree_ok {
            if let Some(br) = &branches[s] {
                let nb = br.alt_toks.len().min(m);
                let tscale = if temps[s] > 0.0 { 0.5 * scale } else { scale };
                for j in 0..nb {
                    let alt = br.alt_toks[j];
                    let margin = br.alt_margins[j];
                    if alt < 0 || alt == drafts[s][j] || !margin.is_finite() || margin < 0.0 || if head.is_some() { margin >= 8.0 } else { margin > 4.0 } {
                        continue;
                    }
                    let p_parent = if j == 0 { 1.0 } else { p_main[j - 1].1 };
                    let p1 = p_main[j].0;
                    if head.is_none() && p1 > tree_max_p1() {
                        continue;
                    }
                    let denom = if temps[s] > 0.0 { temps[s].max(0.25) as f64 } else { 1.0 };
                    let ratio = (-(margin as f64) / denom).exp().min(1.0);
                    let p_alt = if head.is_some() {
                        p_parent * (1.0 - p1) * margin::rescue(confs[s][j], margin)
                    } else { p_parent * (1.0 - p1).min(p1 * ratio) * tscale };
                    if p_alt <= 0.01 {
                        continue;
                    }
                    let parent_key = if j == 0 { 0 } else { main_keys[j - 1] };
                    let alt_key = pool.len();
                    pool.push(Cand { parent_key, tok: alt, depth: j + 1, prob: p_alt, is_branch: true });

                    // For j == 0 or j == 1, attach the pre-computed Markov continuation chain (zero extra draft weight reads).
                    let cont: Option<(&[i64], &[f32], usize)> = if j == 0 && !br.alt0_chain.is_empty() {
                        Some((&br.alt0_chain, &br.alt0_confs, 2))
                    } else if j == 1 && !br.alt1_chain.is_empty() {
                        Some((&br.alt1_chain, &br.alt1_confs, 3))
                    } else {
                        None
                    };
                    if let Some((ctoks, cconfs, base_d)) = cont {
                        let mut c_acc = p_alt;
                        let mut pkey = alt_key;
                        for (ci, (&ctok, &cconf)) in ctoks.iter().zip(cconfs).enumerate() {
                            let d = ci + base_d;
                            if d > room || ctok < 0 {
                                break;
                            }
                            let ps = 1.0 / (1.0 + (-(a * cconf as f64 + bb)).exp());
                            c_acc *= ps;
                            if c_acc <= 0.01 {
                                break;
                            }
                            let ck = pool.len();
                            pool.push(Cand { parent_key: pkey, tok: ctok, depth: d, prob: c_acc, is_branch: true });
                            pkey = ck;
                        }
                    }
                }
                // Optional lookup branch at depth 0 (when lookup disagreed with DSpark's main chain at moderate confidence).
                if let Some((0, ltoks, lconfs)) = &br.lookup_branch {
                    if let Some(&first_t) = ltoks.first() {
                        let dup = pool.iter().any(|c| c.parent_key == 0 && c.tok == first_t);
                        if !dup {
                            let mut c_acc = 1.0f64;
                            let mut pkey = 0usize;
                            for (ci, (&ctok, &cconf)) in ltoks.iter().zip(lconfs).enumerate() {
                                let d = ci + 1;
                                if d > room || ctok < 0 {
                                    break;
                                }
                                let ps = 1.0 / (1.0 + (-(a * cconf as f64 + bb)).exp());
                                c_acc *= ps;
                                if c_acc <= 0.01 {
                                    break;
                                }
                                let ck = pool.len();
                                pool.push(Cand { parent_key: pkey, tok: ctok, depth: d, prob: c_acc, is_branch: true });
                                pkey = ck;
                            }
                        }
                    }
                }
            }
        }

        let mut cid = vec![None; pool.len()];
        cid[0] = Some(0);
        pools.push(pool);
        chosen_node_id.push(cid);
        trees.push(VerifyTree { ids: vec![toks[s]], parents: vec![-1], depths: vec![0] });
    }

    let mut total_rows = b;
    let mut has_any_branch = false;
    if let Some((phys, max_ctx, is_fastpath)) = phys_cfg {
        let phys = if head.is_some() { margin::price(phys) } else { phys };
        // A high-scoring alternate can put a greedy search under a
        // smaller row cap, excluding an otherwise better wide path.
        if tree_ok && temps.iter().all(|&t| t == 0.0) && joint::enabled() {
            if let Some(t) = joint::select(&pools, max_rows, max_nodes, phys, max_ctx, is_fastpath, &steps) {
                return t;
            }
        }
        // Greedy on the available frontier. With no branches and
        // monotone path masses this maximizes gain for every row count.
        // Search visits each R in increasing order. Reuse the exact ordered
        // prefix of the depth sum instead of recomputing R-B powers per trial.
        let mut depth_cost = phys.ordered_cost(b, max_ctx, is_fastpath);
        let mut eval_cost = |r: usize, branched: bool| -> f64 {
            let base_ms = depth_cost(r);
            let pen: f64 = if branched { 0.0 } else { steps.iter().filter(|&&(th, _)| r > th).map(|&(_, ms)| ms).sum() };
            base_ms + pen
        };
        let mut gain = b as f64;
        let mut best_rate = gain / eval_cost(total_rows, false);
        let mut best_len = vec![1usize; b];

        loop {
            let row_lim = if has_any_branch { max_rows.min(16) } else { max_rows };
            if total_rows >= row_lim {
                break;
            }
            let mut best: Option<(usize, usize, f64)> = None;
            for s in 0..b {
                for k in 1..pools[s].len() {
                    if chosen_node_id[s][k].is_some() {
                        continue;
                    }
                    let c = &pools[s][k];
                    if chosen_node_id[s][c.parent_key].is_none() {
                        continue;
                    }
                    if c.is_branch && (total_rows + 1 > max_rows.min(16) || trees[s].len() >= max_nodes) {
                        continue;
                    }
                    if !c.is_branch && has_any_branch && trees[s].len() >= max_nodes {
                        continue;
                    }
                    if best.is_none_or(|(_, _, bp)| c.prob.total_cmp(&bp).is_gt()) {
                        best = Some((s, k, c.prob));
                    }
                }
            }
            let Some((s, k, g)) = best else { break };
            if g <= 1e-4 {
                break;
            }
            let c = &pools[s][k];
            let pid = chosen_node_id[s][c.parent_key].unwrap() as i32;
            let nid = trees[s].ids.len();
            trees[s].ids.push(c.tok);
            trees[s].parents.push(pid);
            trees[s].depths.push(c.depth as i32);
            chosen_node_id[s][k] = Some(nid);
            if c.is_branch {
                has_any_branch = true;
            }
            total_rows += 1;
            gain += g;
            let cur_rate = gain / eval_cost(total_rows, has_any_branch);
            if cur_rate > best_rate {
                best_rate = cur_rate;
                for (n, tree) in best_len.iter_mut().zip(&trees) { *n = tree.len(); }
            }
        }
        // Only appends occur during search, so prefixes are immutable.
        for (tree, n) in trees.iter_mut().zip(best_len) {
            tree.ids.truncate(n);
            tree.parents.truncate(n);
            tree.depths.truncate(n);
        }
    } else {
        let (mut gain, mut cost) = (b as f64, base + (seq_c + row_c) * b as f64);
        let mut crossed = vec![false; steps.len()];
        let mut best_snap: Option<(Vec<VerifyTree>, f64)> = None;

        loop {
            let row_lim = if has_any_branch { max_rows.min(16) } else { max_rows };
            if total_rows >= row_lim {
                break;
            }
            let mut best: Option<(usize, usize, f64)> = None;
            for s in 0..b {
                for k in 1..pools[s].len() {
                    if chosen_node_id[s][k].is_some() {
                        continue;
                    }
                    let c = &pools[s][k];
                    if chosen_node_id[s][c.parent_key].is_none() {
                        continue;
                    }
                    // Respect MidGraph <= 16 row cap and per-sequence tree cap for branches.
                    if c.is_branch && (total_rows + 1 > max_rows.min(16) || trees[s].len() >= max_nodes) {
                        continue;
                    }
                    if !c.is_branch && has_any_branch && trees[s].len() >= max_nodes {
                        continue;
                    }
                    if best.is_none_or(|(_, _, bp)| c.prob.total_cmp(&bp).is_gt()) {
                        best = Some((s, k, c.prob));
                    }
                }
            }
            let Some((s, k, g)) = best else { break };
            let alpha = spec_alpha();
            let row_mc = if b >= 2 && (alpha - 1.0).abs() > 1e-6 {
                row_c * (total_rows as f64 / b as f64).powf(alpha - 1.0)
            } else {
                row_c
            };
            if !has_any_branch {
                if let Some(si) = steps.iter().position(|&(th, _)| th == total_rows) {
                    if !crossed[si] {
                        // Snapshot the best pre-threshold plan if its rate beats any earlier snapshot, pay the one-off
                        // extra_ms cost once, and allow subsequent high-confidence drafts to amortize it.
                        let cur_rate = gain / cost;
                        if best_snap.as_ref().is_none_or(|(_, r)| cur_rate > *r) {
                            best_snap = Some((trees.clone(), cur_rate));
                        }
                        crossed[si] = true;
                        cost += steps[si].1;
                    } else if (gain + g) / (cost + row_mc) <= gain / cost {
                        break;
                    }
                } else if (gain + g) / (cost + row_mc) <= gain / cost {
                    break;
                }
            } else if (gain + g) / (cost + row_mc) <= gain / cost {
                break;
            }
            let c = &pools[s][k];
            let pid = chosen_node_id[s][c.parent_key].unwrap() as i32;
            let nid = trees[s].ids.len();
            trees[s].ids.push(c.tok);
            trees[s].parents.push(pid);
            trees[s].depths.push(c.depth as i32);
            chosen_node_id[s][k] = Some(nid);
            if c.is_branch {
                has_any_branch = true;
            }
            total_rows += 1;
            gain += g;
            cost += row_mc;
        }
        if let Some((snap_trees, snap_rate)) = best_snap {
            if gain / cost <= snap_rate {
                trees = snap_trees;
            }
        }
    }

    // Reorder nodes within each tree so primary chain precedes branches while preserving topological order
    // (`parents[u] < u`), ensuring `main_chain_mask()` marks the exact primary prefix.
    for t in &mut trees {
        if t.is_chain() {
            continue;
        }
        // Build order: walk primary chain (first child at each depth from root), then all remaining nodes in old order.
        let mut order = Vec::with_capacity(t.len());
        let mut in_main = vec![false; t.len()];
        let mut cur = 0i32;
        order.push(0usize);
        in_main[0] = true;
        for u in 1..t.len() {
            if t.parents[u] == cur {
                order.push(u);
                in_main[u] = true;
                cur = u as i32;
            }
        }
        for u in 1..t.len() {
            if !in_main[u] {
                order.push(u);
            }
        }
        let mut inv = vec![0usize; t.len()];
        for (new_u, &old_u) in order.iter().enumerate() {
            inv[old_u] = new_u;
        }
        let new_ids: Vec<i64> = order.iter().map(|&u| t.ids[u]).collect();
        let new_parents: Vec<i32> = order.iter().map(|&u| if t.parents[u] < 0 { -1 } else { inv[t.parents[u] as usize] as i32 }).collect();
        let new_depths: Vec<i32> = order.iter().map(|&u| t.depths[u]).collect();
        t.ids = new_ids;
        t.parents = new_parents;
        t.depths = new_depths;
    }

    trees
}

/// Walk `tree` against target sampled tokens `ys` (`ys[u]` follows node `u`), stopping on mismatch or stop token.
/// Returns `(accepted_node_indices, emitted_tokens)`:
/// - `accepted_node_indices` starts with `0` and has length `k + 1` (`k` accepted draft tokens).
/// - `emitted_tokens` has length `k + 1` (`k` accepted drafts followed by the next pending token `ys[last]`).
pub fn accept_tree_path(tree: &VerifyTree, ys: &[i64], stops: &[i64]) -> (Vec<usize>, Vec<i64>) {
    let mut path = vec![0usize];
    let mut emit = Vec::new();
    let mut cur = 0usize;
    loop {
        let y = ys[cur];
        emit.push(y);
        if stops.contains(&y) {
            break;
        }
        let next = (cur + 1..tree.len()).find(|&c| tree.parents[c] == cur as i32 && tree.ids[c] == y);
        match next {
            Some(c) => {
                cur = c;
                path.push(cur);
            }
            None => break,
        }
    }
    (path, emit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_confidence_stays_pure_chain() {
        let br = DraftBranch {
            raw_margin: false,
            alt_toks: vec![90, 91, 92, 93, 94],
            alt_margins: vec![5.0, 5.0, 5.0, 5.0, 5.0],
            alt0_chain: vec![95, 96],
            alt0_confs: vec![2.0, 2.0],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        };
        let trees = build_trees(
            &[10],
            &[vec![11, 12, 13, 14, 15]],
            &[vec![3.5, 3.5, 3.5, 3.5, 3.5]],
            &[Some(br)],
            &[10],
            &[0.0],
            32,
            (22.0, 0.5, 2.5),
            (usize::MAX, 0.0),
            &[],
            |_| (1.0, 0.0),
        );
        assert!(trees[0].is_chain());
        assert_eq!(trees[0].ids, vec![10, 11, 12, 13, 14, 15]);
    }

    #[test]
    fn uncertain_step_branches_and_accepts_alt_chain() {
        // Step 0 has conf=0.0 (p1=0.5) and tiny margin=0.1 -> alt0 + alt0_chain should be included.
        let br = DraftBranch {
            raw_margin: false,
            alt_toks: vec![20, 21, 22],
            alt_margins: vec![0.1, 3.0, 3.0],
            alt0_chain: vec![201, 202],
            alt0_confs: vec![3.0, 3.0],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        };
        let trees = build_trees(
            &[10],
            &[vec![11, 12, 13]],
            &[vec![0.0, 2.0, 2.0]],
            &[Some(br)],
            &[10],
            &[0.0],
            32,
            (22.0, 0.5, 2.5),
            (usize::MAX, 0.0),
            &[],
            |_| (1.0, 0.0),
        );
        let t = &trees[0];
        assert!(!t.is_chain());
        // Topological order: parents[u] < u for all u > 0
        for u in 1..t.len() {
            assert!(t.parents[u] >= 0 && (t.parents[u] as usize) < u);
            assert_eq!(t.depths[u], t.depths[t.parents[u] as usize] + 1);
        }
        // Verify alt0 and alt0_chain are present
        let alt0 = t.ids.iter().position(|&id| id == 20).expect("alt0 present");
        let alt1 = t.ids.iter().position(|&id| id == 201).expect("alt0_1 present");
        assert_eq!(t.parents[alt0], 0);
        assert_eq!(t.parents[alt1], alt0 as i32);
        // Simulate target picking alt0 -> alt0_1 -> 999
        let mut ys = vec![777; t.len()];
        ys[0] = 20;
        ys[alt0] = 201;
        ys[alt1] = 999;
        let (path, emit) = accept_tree_path(t, &ys, &[1]);
        assert_eq!(path, vec![0, alt0, alt1]);
        assert_eq!(emit, vec![20, 201, 999]);
    }

    #[test]
    fn stop_token_cuts_tree_acceptance() {
        let t = VerifyTree {
            ids: vec![10, 11, 12, 20, 21],
            parents: vec![-1, 0, 1, 0, 3],
            depths: vec![0, 1, 2, 1, 2],
        };
        // Target emits 20 (branch) then 1 (EOS) at node 3
        let ys = vec![20, 0, 0, 1, 99];
        let (path, emit) = accept_tree_path(&t, &ys, &[1]);
        assert_eq!(path, vec![0, 3]);
        assert_eq!(emit, vec![20, 1]);
    }

    #[test]
    fn build_trees_step_cost_holds_c6_at_32_and_lets_c8_cross_to_48() {
        let calib = |_t: f32| (1.04, 0.11);
        let cost = (28.0, 1.0, 2.8);
        // c6 with 5 high-confidence drafts per seq (max 36 rows): 4 extra rows cannot amortize 12 ms step -> stays at 32.
        let toks6 = vec![10i64; 6];
        let drafts6 = vec![vec![1, 2, 3, 4, 5]; 6];
        let confs6 = vec![vec![6.0f32; 5]; 6];
        let br6 = vec![None; 6];
        let rooms6 = vec![5usize; 6];
        let temps6 = vec![0.0f32; 6];
        let t6 = build_trees(&toks6, &drafts6, &confs6, &br6, &rooms6, &temps6, 64, cost, (32, 12.0), &[], calib);
        let rows6: usize = t6.iter().map(|t| t.len()).sum();
        assert_eq!(rows6, 32, "c6 must stay at 32 rows with 12 ms step, got {rows6}");

        // c8 with 5 high-confidence drafts per seq (max 48 rows): 16 extra rows amortize 12 ms step -> crosses to 48.
        let toks8 = vec![10i64; 8];
        let drafts8 = vec![vec![1, 2, 3, 4, 5]; 8];
        let confs8 = vec![vec![6.0f32; 5]; 8];
        let br8 = vec![None; 8];
        let rooms8 = vec![5usize; 8];
        let temps8 = vec![0.0f32; 8];
        let t8 = build_trees(&toks8, &drafts8, &confs8, &br8, &rooms8, &temps8, 64, cost, (32, 12.0), &[], calib);
        let rows8: usize = t8.iter().map(|t| t.len()).sum();
        assert_eq!(rows8, 48, "c8 high-confidence must cross to 48 rows with 12 ms step, got {rows8}");
    }

    #[test]
    fn test_build_trees_extra_steps() {
        let calib = |_t: f32| (1.0, 0.0);
        let cost = (39.0, 1.5, 4.0);
        let toks = vec![10i64];
        let drafts = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let br = vec![None];
        let rooms = vec![8usize];
        let temps = vec![0.0f32];
        let extra = [(5usize, 1.5f64)];

        // Low-confidence tail after row 5 cannot amortize the 1.5 ms step -> rolls back to 5 rows.
        let confs_lo = vec![vec![5.0f32, 5.0, 5.0, 5.0, -0.5, -2.0, -2.0, -2.0]];
        let t_lo = build_trees(&toks, &drafts, &confs_lo, &br, &rooms, &temps, 10, cost, (usize::MAX, 0.0), &extra, calib);
        assert_eq!(t_lo[0].len(), 5, "low-confidence tail must roll back to 5 rows");

        // High-confidence tail amortizes the 1.5 ms step -> crosses to all 9 rows.
        let confs_hi = vec![vec![5.0f32; 8]];
        let t_hi = build_trees(&toks, &drafts, &confs_hi, &br, &rooms, &temps, 10, cost, (usize::MAX, 0.0), &extra, calib);
        assert_eq!(t_hi[0].len(), 9, "high-confidence tail must cross step and take 9 rows");
    }

    #[test]
    fn batched_concave_row_cost_decays_marginal_cost_only_for_b_ge_2() {
        // Verify normalized submodular decay formula: B=1 unchanged, B>=2 decays smoothly from 1.0 at R=B.
        let alpha = 0.75f64;
        let row_c = 2.8f64;
        let mc = |b: usize, r: usize| if b >= 2 { row_c * (r as f64 / b as f64).powf(alpha - 1.0) } else { row_c };
        assert!((mc(1, 1) - row_c).abs() < 1e-9);
        assert!((mc(1, 8) - row_c).abs() < 1e-9);
        assert!((mc(4, 4) - row_c).abs() < 1e-9);
        assert!(mc(4, 16) < mc(4, 8) && mc(4, 8) < mc(4, 4));
    }

    #[test]
    fn phys_cost_handshake_uses_effective_coefficients() {
        let bits = |s| PhysCost::parse(s).map(PhysCost::config_bits);
        assert_eq!(bits("off"), bits("0"));
        assert_eq!(bits("1,2,3,4,5"), bits("1.0, 2,3,4,5,0.0625"));
        assert_ne!(bits("1,2,3,4,5"), bits("1.0000000000000002,2,3,4,5"));
        assert_eq!(bits("depth:1,2,3,4,5,1,7"), bits("DEPTH:1,2,3,4,5,2,7"));
        assert_ne!(bits("depth:1,2,3,4,5,0.5,7"), bits("1,2,3,4,5,0.5"));
    }

    #[test]
    fn phys_cost_submodular_global_exact_argmax_and_ctx_monotonicity() {
        let phys = PhysCost::Coupon { t0: 18.52, c_seq: 4.86, c_exp: 60.25, c_lin: 0.46, c_ctx: 2.8, rho: 8.0 / 128.0 };
        // Strict diminishing marginal row cost (MoE coupon-collector submodularity)
        let mc = |r: usize| phys.eval(1, r, 0, false) - phys.eval(1, r - 1, 0, false);
        assert!(mc(2) > mc(4) && mc(4) > mc(8) && mc(8) > mc(16), "marginal row cost must be strictly concave");
        // Context-length overhead is strictly non-decreasing and bounded
        assert!(phys.eval(1, 4, 0, false) < phys.eval(1, 4, 32768, false));
        assert!(phys.eval(1, 4, 32768, false) < phys.eval(1, 4, 131072, false));

        // Per-sequence depth model: parses cleanly, splits B=1 Block-1 vs chain2 slope, and differentiates B=4 vs B=8 at same R
        let depth = PhysCost::parse("depth:24.0,3.6,2.95,3.70,2.90,0.72,2.8").expect("parse depth phys");
        let mc_d = |b: usize, r: usize| depth.eval(b, r, 0, false) - depth.eval(b, r - 1, 0, false);
        assert!((mc_d(1, 4) - 2.95).abs() < 1e-9);
        assert!((mc_d(1, 8) - 3.70).abs() < 1e-9);
        assert!(mc_d(8, 28) > mc_d(4, 28), "at same R=28, B=8 (R/B=3.5) must have higher marginal cost than B=4 (R/B=7.0)");
        assert!(depth.eval(4, 16, 0, false) < depth.eval(4, 16, 65536, false));

        // Exact global argmax across step penalty: high-confidence drafts after row 5 amortize a 2.5 ms step
        let calib = |_: f32| (1.16, -0.055);
        let toks = vec![10i64];
        let drafts = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let br = vec![None];
        let rooms = vec![8usize];
        let temps = vec![0.0f32];
        let extra = [(5usize, 2.5f64)];
        let confs_hi = vec![vec![4.0f32; 8]];
        let t_hi = build_trees_ex(&toks, &drafts, &confs_hi, &br, &rooms, &temps, 10, (28.0, 1.0, 2.8), Some((phys, 0, false)), (usize::MAX, 0.0), &extra, calib);
        assert_eq!(t_hi[0].len(), 9, "global argmax must cross step penalty when tail amortizes it");

        // Stateless determinism: identical inputs always produce identical verify trees
        let confs_mid = vec![vec![2.0f32, 1.5, 0.8, 0.2, -0.4, -1.0, -1.5, -2.0]];
        let a = build_trees_ex(&toks, &drafts, &confs_mid, &br, &rooms, &temps, 10, (28.0, 1.0, 2.8), Some((phys, 0, false)), (usize::MAX, 0.0), &[], calib);
        let b = build_trees_ex(&toks, &drafts, &confs_mid, &br, &rooms, &temps, 10, (28.0, 1.0, 2.8), Some((phys, 0, false)), (usize::MAX, 0.0), &[], calib);
        assert_eq!(a[0].ids, b[0].ids);
        // Longer context raises base cost, so optimal draft count is monotonically >= short context
        let c_long = build_trees_ex(&toks, &drafts, &confs_mid, &br, &rooms, &temps, 10, (28.0, 1.0, 2.8), Some((phys, 131072, false)), (usize::MAX, 0.0), &[], calib);
        assert!(c_long[0].len() >= a[0].len(), "longer context must never shorten optimal draft length");
    }
}

#[test]
fn ordered_depth_cost_preserves_every_bit() {
    let p = PhysCost::Depth { t0: 25., c_seq: 3.6, row_b1_lo: 2.75, row_b1_hi: 3.65, row_batch: 3.15, alpha: 0.78, c_ctx: 2.8 };
    for b in 1..=8 {
        for ctx in [0, 17, 65536, 1048576] {
            for fast in [false, true] {
                let mut cost = p.ordered_cost(b, ctx, fast);
                for r in b..=64 { assert_eq!(cost(r).to_bits(), p.eval(b, r, ctx, fast).to_bits()); }
            }
        }
    }
}
