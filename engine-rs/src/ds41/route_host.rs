//! CacheGraph route handoff. Each rank consumes the indices and actual
//! FP32 bits at the existing route event. Never read a slot before sync.
//! Mode 1 uses a single copy CTA. Mode 2 mirrors a small router result in
//! the producing warp, falling back to the copy CTA for unsupported cases.
//! With no mapping both paths use the existing asynchronous D2H transfers.
use super::{rs_current_stream, HostBuf, Kind, Tensor};
use std::ffi::c_void;
use std::sync::OnceLock;

extern "C" {
    fn ds41_route_alias(p: *mut u8) -> *mut u8;
    fn ds41_route_mirror(
        logits: *const f32,
        bias: *const f32,
        idx: *mut i64,
        w: *mut f32,
        t: i32,
        e: i32,
        k: i32,
        scale: f32,
        ih: *mut i64,
        wh: *mut f32,
        history: *mut f32,
        st: *mut c_void,
    ) -> i32;
    fn ds41_route_ahead(
        logits: *const f32,
        bias: *const f32,
        ih: *mut i64,
        wh: *mut f32,
        t: i32,
        history: *mut f32,
        st: *mut c_void,
    ) -> i32;
    fn ds41_route_prior(
        logits: *const f32,
        bias: *const f32,
        ih: *mut i64,
        wh: *mut f32,
        t: i32,
        history: *mut f32,
        top: *const i64,
        weights: *const f32,
        prior: *const u8,
        st: *mut c_void,
    ) -> i32;
    fn ds41_route_transfer(
        idx: *const i64,
        w: *const f32,
        ih: *mut i64,
        wh: *mut f32,
        n: i32,
        st: *mut c_void,
    ) -> i32;
}

fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_ROUTE_HOST").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("copy_check") => 3,
        Ok("check") => 4,
        _ => 0,
    })
}

/// Aliases are obtained before graph capture, with the same lifetime as
/// the graph's pinned output buffers. Graph fields are dropped first.
pub(crate) struct RouteHost {
    buf: HostBuf,
    device: *mut u8,
    len: usize,
    margins: std::cell::Cell<bool>,
    feedback: Option<Tensor>,
}
unsafe impl Send for RouteHost {}

impl RouteHost {
    pub(crate) fn new(len: usize) -> Self {
        let buf = HostBuf::new(if mode() >= 3 { 3 * len } else { len });
        let device = if mode() == 0 {
            std::ptr::null_mut()
        } else {
            // SAFETY: cudaHostAlloc allocation on the active graph device.
            unsafe { ds41_route_alias(buf.p) }
        };
        if mode() >= 3 {
            assert!(!device.is_null(), "check needs mapped pinned memory");
        }
        Self {
            buf,
            device,
            len,
            margins: std::cell::Cell::new(false),
            feedback: None,
        }
    }
    pub(crate) fn prediction(len: usize, dev: crate::rtorch::Device) -> Self {
        let mut v = Self::new(len);
        // Owned by this graph, allocated outside capture and never visible
        // to prefill, eager fallback, an alternate shape or a sibling graph.
        if mode() == 2 && len <= 32 * 6 * 8 && super::super::ahead::feedback() {
            v.feedback = Some(Tensor::zeros([2, 384], (Kind::Float, dev)));
        }
        v
    }
    pub(crate) fn ranking<'a>(&self, weights: &'a [f32]) -> super::super::ahead::Ranking<'a> {
        use super::super::ahead::Ranking;
        if self.margins.get() {
            Ranking::Margins(weights)
        } else {
            Ranking::Weights(weights)
        }
    }
    pub(crate) fn correction(&self) -> Option<&Tensor> {
        if self.margins.get() {
            self.feedback.as_ref()
        } else {
            None
        }
    }
    pub(crate) fn predict(
        &self,
        w: &Self,
        logits: &Tensor,
        bias: &Tensor,
        prior: Option<(&Tensor, &Tensor, &Tensor)>,
    ) {
        let t = logits.size()[0];
        assert!(mode() == 2 && self.can_mirror(w, t) && logits.size() == [t, 384]);
        assert!((t * 6) as usize * 8 == self.len && bias.numel() as usize == 384);
        let x = logits.to_kind(Kind::Float).contiguous();
        let b = bias.to_kind(Kind::Float).contiguous();
        let ptr = self
            .feedback
            .as_ref()
            .map_or(std::ptr::null_mut(), |v| v.data_ptr().cast());
        let rc = if let Some((top, weights, table)) = prior {
            assert!(top.size() == [t, 6] && top.kind() == Kind::Int64 && top.is_contiguous());
            assert!(weights.size() == [t, 6] && weights.kind() == Kind::Float && weights.is_contiguous());
            assert!(table.numel() == 384 * 384 * 2 && table.kind() == Kind::Uint8 && table.is_contiguous());
            assert_eq!(table.data_ptr() as usize % 2, 0);
            // SAFETY: six actual outputs per row remain live for the MoE.
            // Guide owns the aligned LE BF16 table for every graph replay.
            // Only advice and the mapped graph's optional history are written.
            unsafe {
                ds41_route_prior(
                    x.data_ptr().cast(),
                    b.data_ptr().cast(),
                    self.device.cast(),
                    w.device.cast(),
                    t as i32,
                    ptr,
                    top.data_ptr().cast(),
                    weights.data_ptr().cast(),
                    table.data_ptr().cast(),
                    rs_current_stream(),
                )
            }
        } else {
            // SAFETY: both mapped arrays and the optional history belong
            // to the graph up to its final replay. Six slots per row.
            unsafe {
                ds41_route_ahead(
                    x.data_ptr().cast(),
                    b.data_ptr().cast(),
                    self.device.cast(),
                    w.device.cast(),
                    t as i32,
                    ptr,
                    rs_current_stream(),
                )
            }
        };
        assert_eq!(rc, 0, "ahead route");
        if prior.is_some() {
            static PRIOR: std::sync::Once = std::sync::Once::new();
            PRIOR.call_once(|| eprintln!("[ds41-ahead] six-term advisory correction"));
        }
        self.margins.set(true);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("[ds41-ahead] graph margins enabled feedback={}", !ptr.is_null()));
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: this is called only after ev_route (or ev_s1) completes.
        let b = unsafe { std::slice::from_raw_parts(self.buf.p, self.buf.len()) };
        let out = &b[..self.len];
        if mode() >= 3 {
            assert_eq!(out, &b[self.len..2 * self.len], "mapped route vs device");
            assert_eq!(out, &b[2 * self.len..], "mapped route vs independent reference");
        }
        out
    }
    fn copy(&self, t: &Tensor, part: usize) {
        assert!(part < self.buf.len() / self.len);
        // SAFETY: source is a contiguous tensor matching len. Copy commands
        // in check mode target disjoint parts of the pinned buffer.
        assert_eq!(
            unsafe {
                super::ds41_d2h(
                    self.buf.p.add(part * self.len).cast(),
                    t.data_ptr(),
                    self.len,
                    rs_current_stream(),
                )
            },
            0,
            "route D2H"
        );
    }
    fn available(&self, w: &Self) -> bool {
        !self.device.is_null()
            && !w.device.is_null()
            && self.len == 2 * w.len
            && w.len >= 4
            && w.len <= 4 * 512
    }
    pub(crate) fn can_mirror(&self, w: &Self, t: i64) -> bool {
        matches!(mode(), 2 | 4)
            && self.available(w)
            && (1..=32).contains(&t)
            && !std::env::var("DS41_ROUTE_FAST").is_ok_and(|s| s.starts_with('0'))
    }
    fn check(&self, w: &Self, idx: &Tensor, weights: &Tensor, reference: Option<(Tensor, Tensor)>) {
        if mode() < 3 {
            return;
        }
        self.copy(idx, 1);
        w.copy(weights, 1);
        if let Some((ri, rw)) = reference {
            self.copy(&ri, 2);
            w.copy(&rw, 2);
        } else {
            self.copy(idx, 2);
            w.copy(weights, 2);
        }
    }
    pub(crate) fn transfer(&self, w: &Self, idx: &Tensor, weights: &Tensor) {
        let n = idx.numel() as usize;
        assert!(
            idx.kind() == Kind::Int64
                && weights.kind() == Kind::Float
                && idx.is_contiguous()
                && weights.is_contiguous()
        );
        assert!(n == weights.numel() as usize && n * 8 == self.len && n * 4 == w.len);
        if self.available(w) {
            // SAFETY: one writer per id and weight, the host consumes at the
            // original event, and the pinned buffers are held in CacheGraph.
            assert_eq!(
                unsafe {
                    ds41_route_transfer(
                        idx.data_ptr().cast(),
                        weights.data_ptr().cast(),
                        self.device.cast(),
                        w.device.cast(),
                        n as i32,
                        rs_current_stream(),
                    )
                },
                0,
                "route transfer"
            );
            static INIT: std::sync::Once = std::sync::Once::new();
            INIT.call_once(|| eprintln!("[ds41-route-host] copy mode={} n={n}", mode()));
        } else {
            self.copy(idx, 0);
            w.copy(weights, 0);
        }
        self.check(w, idx, weights, None);
    }
    pub(crate) fn mirror(
        &self,
        w: &Self,
        logits: &Tensor,
        bias: &Tensor,
        k: i64,
        scale: f64,
        observe: Option<&Tensor>,
    ) -> (Tensor, Tensor) {
        let (t, e) = (logits.size()[0], logits.size()[1]);
        assert!(self.can_mirror(w, t) && (1..=384).contains(&e) && (1..=8).contains(&k) && k <= e);
        assert!(bias.numel() as i64 >= e && (t * k) as usize * 8 == self.len);
        let l = logits.to_kind(Kind::Float).contiguous();
        let b = bias.to_kind(Kind::Float).contiguous();
        let history = observe.map_or(std::ptr::null_mut(), |v| {
            assert!(
                v.size() == [2, 384]
                    && v.kind() == Kind::Float
                    && e == 384
                    && k == 6
                    && v.device() == l.device()
            );
            v.data_ptr().cast()
        });
        let idx = Tensor::empty([t, k], (Kind::Int64, l.device()));
        let weights = Tensor::empty([t, k], (Kind::Float, l.device()));
        // SAFETY: device and mapped outputs are distinct and of size T*K.
        assert_eq!(
            unsafe {
                ds41_route_mirror(
                    l.data_ptr().cast(),
                    b.data_ptr().cast(),
                    idx.data_ptr().cast(),
                    weights.data_ptr().cast(),
                    t as i32,
                    e as i32,
                    k as i32,
                    scale as f32,
                    self.device.cast(),
                    w.device.cast(),
                    history,
                    rs_current_stream(),
                )
            },
            0,
            "mirror route"
        );
        let gold = (mode() >= 3).then(|| super::route(&l, &b, k, scale));
        self.check(w, &idx, &weights, gold);
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| eprintln!("[ds41-route-host] mirror mode={} t={t}", mode()));
        (idx, weights)
    }
}

pub(super) fn test() {
    use crate::rtorch::Device;
    let dev = Device::Cuda(0);
    assert!(mode() >= 3);
    let mut count = 0;
    let ev = super::Event::new();
    for t in [1, 2, 7, 16, 17, 31, 32, 33, 64] {
        for (e, k) in [(384, 6), (384, 8), (127, 1), (33, 4)] {
            let n = (t * k) as usize;
            let ih = RouteHost::new(n * 8);
            let wh = RouteHost::new(n * 4);
            for z in [0, 1, 2, 3] {
                let value = |j: i64| match z {
                    0 => 0.0,
                    1 => (j % 9) as f32 - 4.0,
                    2 => ((j * 47 + 31) % 1021) as f32 / 3.0 - 100.0,
                    _ => -(((j * 89 + 3) % 4093) as f32) / 15.0,
                };
                let l = Tensor::from_slice(&(0..t * e).map(value).collect::<Vec<_>>())
                    .view([t, e])
                    .to_device(dev);
                let b = Tensor::from_slice(
                    &(0..e)
                        .map(|j| if z == 0 { 0.0 } else { value(j) / 57.0 })
                        .collect::<Vec<_>>(),
                )
                .to_device(dev);
                let (idx, w) = if ih.can_mirror(&wh, t) {
                    ih.mirror(&wh, &l, &b, k, 2.5, None)
                } else {
                    let pair = super::route(&l, &b, k, 2.5);
                    ih.transfer(&wh, &pair.0, &pair.1);
                    pair
                };
                ev.record();
                ev.sync();
                let _ = (ih.bytes(), wh.bytes());
                let (mut a, mut b) = (vec![0u8; n * 8], vec![0u8; n * 4]);
                idx.to_device(Device::Cpu).copy_data_u8(&mut a, n * 8);
                w.to_device(Device::Cpu).copy_data_u8(&mut b, n * 4);
                assert_eq!(ih.bytes(), a);
                assert_eq!(wh.bytes(), b);
                count += 1;
            }
        }
    }
    eprintln!("[ds41-route-host] {count} exact pairs mode={}", mode());
}
