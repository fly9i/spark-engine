// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! TP2(M1.5):c10d/NCCL 进程组包装。env:GLM53_TP_RANK/GLM53_TP_WORLD/
//! GLM53_MASTER_ADDR/GLM53_MASTER_PORT;NCCL_* 由启动脚本注入(见 env-tp2.sh)。

use std::sync::OnceLock;
use std::ffi::CString;

use crate::rtorch::Tensor;

extern "C" {
    fn rs_pg_init(rank: i32, world: i32, master_addr: *const u8, port: i32) -> i32;
    fn rs_allreduce(p: *mut u8, numel: i64, dtype: i32) -> i32;
    fn rs_runtime_shutdown() -> i32;
    fn rs_set_fp32_accum() -> i32;
    fn rs_graph_begin() -> i32;
    fn rs_graph_end() -> i32;
    fn rs_graph_replay() -> i32;
}

/// CUDA Graph 捕获/回放(全步图,M1②)。
pub mod graph {
    /// Exclusive owner; no Clone, and captures remain serialized on one thread.
    pub struct Owned {id:i64,_thread:std::marker::PhantomData<std::rc::Rc<()>>}
    impl Owned {
        pub fn take()->Self {
            extern "C" {fn rs_graph_take()->i64;}
            let id=unsafe{rs_graph_take()};assert!(id>0,"no completed capture to own");Self{id,_thread:std::marker::PhantomData}
        }
        pub fn replay(&self) {
            extern "C" {fn rs_graph_replay_owned(id:i64)->i32;}
            assert_eq!(unsafe{rs_graph_replay_owned(self.id)},0,"owned graph replay");
        }
    }
    impl Drop for Owned {fn drop(&mut self){
        extern "C" {fn rs_graph_drop_owned(id:i64)->i32;}
        assert_eq!(unsafe{rs_graph_drop_owned(self.id)},0,"owned graph drop");
    }}

    pub fn owned_probe() {
        use crate::rtorch::{Tensor,Kind,Device};
        let mut inputs=Vec::new();let mut outputs=Vec::new();let mut graphs=Vec::new();
        for i in 0..4 {
            let input=Tensor::ones([1024],(Kind::Float,Device::Cuda(0)));crate::rtorch::Cuda::synchronize(0);
            begin().unwrap();let output=&input*(i+1) as f64;end().unwrap();
            graphs.push(Owned::take());inputs.push(input);outputs.push(output);
        }
        for turn in 0..12 {for i in [3usize,0,2,1] {
            let value=turn as f64-4.;let _=inputs[i].fill_(value);graphs[i].replay();
            assert_eq!(outputs[i].min().double_value(&[]),value*(i+1) as f64);
            assert_eq!(outputs[i].max().double_value(&[]),value*(i+1) as f64);
        }}
        graphs.remove(1);let _=inputs.remove(1);let _=outputs.remove(1);
        begin().unwrap();let legacy=&inputs[0]+1.;end().unwrap();replay().unwrap();
        assert_eq!(legacy.min().double_value(&[]),8.);destroy();
        graphs[2].replay();assert_eq!(outputs[2].min().double_value(&[]),28.);
        eprintln!("[owned-graphs] PASS independent 4 captures/48 replays, one eviction, legacy coexistence");
    }
    /// `graph-workspace-probe`: regression for the pooled-capture-stream cuBLAS workspace bug.
    /// 33 graphs each hold a TF32 split-K GEMM (M=8,N=32,K=4096, the DSA `mixing` shape). With
    /// pooled capture streams (GLM53_GRAPH_OWN_STREAM=0) graph 32 shares graph 0's stream and thus
    /// its workspace; dropping graph 0 clears that workspace and the next begin()'s emptyCache
    /// returns it to the driver, so replaying graph 32 must fault. With per-capture streams every
    /// replay must match its eager reference.
    pub fn workspace_probe() {
        use crate::rtorch::{Tensor,Kind,Device};
        let _g=crate::rtorch::no_grad_guard();let dev=Device::Cuda(0);crate::tp::set_tf32(true);crate::rtorch::manual_seed(7);
        let w=Tensor::randn([32,4096],(Kind::Float,dev));
        let (mut inputs,mut outputs,mut graphs,mut refs)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
        for i in 0..33 {
            let x=Tensor::randn([8,4096],(Kind::Float,dev))*(1.+i as f64*0.01);
            let r=x.matmul(&w.transpose(0,1));crate::rtorch::Cuda::synchronize(0);
            begin().unwrap();let y=x.matmul(&w.transpose(0,1));end().unwrap();
            graphs.push(Some(Owned::take()));inputs.push(x);outputs.push(y);refs.push(r);
        }
        for g in graphs.iter().flatten() {g.replay();}crate::rtorch::Cuda::synchronize(0);
        graphs[0]=None;                                   // drop graph 0 (reset clears its stream's workspace)
        begin().unwrap();let _t=&inputs[1]+1.;end().unwrap();destroy();   // begin() runs emptyCache
        let big:Vec<Tensor>=(0..8).map(|_|Tensor::full([64<<20],7.,(Kind::Float,dev))).collect();  // reuse freed memory
        for round in 0..3 {for i in 1..33 {
            graphs[i].as_ref().unwrap().replay();crate::rtorch::Cuda::synchronize(0);
            let d=(&outputs[i]-&refs[i]).abs().max().double_value(&[]);
            assert!(d<1e-2,"graph {i} round {round}: replay differs from eager by {d}");
        }}
        drop(big);
        eprintln!("[graph-workspace] PASS 33 TF32 split-K graphs, drop graph 0 + emptyCache, 96 replays (own stream={})",
            super::spark_env("GRAPH_OWN_STREAM").as_deref()!=Some("0"));
    }
    /// True while the current stream is capturing (see rs_is_capturing).
    pub fn capturing()->bool {extern "C"{fn rs_is_capturing()->i32;}let r=unsafe{rs_is_capturing()};assert!(r>=0,"cudaStreamIsCapturing");r==1}
    pub fn memory()->(i64,i64) {
        extern "C" {fn rs_cuda_memory(allocated:*mut i64,reserved:*mut i64);}
        let (mut allocated,mut reserved)=(0,0);
        unsafe{rs_cuda_memory(&mut allocated,&mut reserved);}(allocated,reserved)
    }
    /// Repeated captures must reclaim retired pools without invalidating live
    /// graph inputs. This exercises the native shim, not Python's graph helper.
    pub fn churn_probe() {
        use crate::rtorch::{Tensor,Kind,Device};
        let dev=Device::Cuda(0);let mut input=Tensor::ones([1],(Kind::Float,dev));
        let mut reserved=Vec::new();
        for round in 0..24 {
            crate::rtorch::Cuda::synchronize(0);begin().unwrap();
            let output=Tensor::ones([64,1024,1024],(Kind::Float,dev))*&input;
            end().unwrap();
            for value in [0.,3.,-0.25] {
                let _=input.fill_(value);replay().unwrap();
                assert_eq!(output.min().double_value(&[]),value);
                assert_eq!(output.max().double_value(&[]),value);
            }
            crate::rtorch::Cuda::synchronize(0);destroy();drop(output);
            let (a,r)=memory();reserved.push(r);
            eprintln!("[graph-churn] round={round} allocated={a} reserved={r}");
        }
        assert!(reserved.iter().max().unwrap()-reserved.iter().min().unwrap()<128*1024*1024,
            "retired graph pools accumulate: {reserved:?}");
        eprintln!("[graph-churn] PASS 24 captures / 72 changed-input replays");
    }
    pub fn destroy() {
        extern "C" { fn rs_graph_destroy() -> i32; }
        assert_eq!(unsafe { rs_graph_destroy() }, 0);
    }
    pub fn begin() -> Result<(), String> {
        let rc = unsafe { super::rs_graph_begin() };
        if rc == 0 { Ok(()) } else { Err("graph_begin 失败".into()) }
    }
    /// Capture into the memory pool shared by every graph begun with `key` (they must replay on one stream; tensors
    /// read across graphs stay alive on the caller side; keep at least one graph of the pool alive).
    pub fn begin_pool(key: i64) -> Result<(), String> {
        extern "C" { fn rs_graph_begin_pool(key: i64) -> i32; }
        let rc = unsafe { rs_graph_begin_pool(key) };
        if rc == 0 { Ok(()) } else { Err("graph_begin_pool 失败".into()) }
    }
    #[track_caller]
    pub fn end() -> Result<(), String> {
        let rc = unsafe { super::rs_graph_end() };
        if rc != 0 { return Err("graph_end 失败".into()); }
        audit_pool(std::panic::Location::caller());
        Ok(())
    }
    /// GLM53_GRAPH_POOL_AUDIT=1: report every capture site that leaves live tensors in its graph's memory pool (bytes
    /// still allocated right after the capture): the graph outputs/state that must move to buffers allocated before
    /// capture before graph pools can be shared. Printed once per site and size.
    fn audit_pool(site:&std::panic::Location) {
        if super::spark_env("GRAPH_POOL_AUDIT").as_deref()!=Some("1") {return;}
        extern "C" { fn rs_graph_pool_live_bytes() -> i64; }
        let live=unsafe{rs_graph_pool_live_bytes()};
        use std::sync::Mutex;
        static SEEN:Mutex<Vec<(String,i64)>>=Mutex::new(Vec::new());
        let key=(format!("{}:{}",site.file(),site.line()),live);
        let mut seen=SEEN.lock().unwrap();
        if !seen.contains(&key) {eprintln!("[graph-pool-audit] {} live {} bytes",key.0,live);seen.push(key);}
    }
    pub fn replay() -> Result<(), String> {
        let rc = unsafe { super::rs_graph_replay() };
        if rc == 0 { Ok(()) } else { Err("graph_replay 失败".into()) }
    }
}

/// A rank's contiguous share of `units` equal units (heads, rotation blocks, 128-wide blocks, vocabulary blocks), in rank
/// order: `start`, `n` units of `units`. TP3 (docs/06-TP3.md): the `units % world` extra units go to ranks rot, rot + 1, ...
/// (mod world), so a per-layer `rot` spreads them; world 2 with even units is the TP2 half, whatever `rot`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Part { pub start: i64, pub n: i64, pub units: i64 }
impl Part {
    pub fn full(units: i64) -> Part { Part { start: 0, n: units, units } }
    pub fn of(units: i64, rank: usize, world: usize, rot: usize) -> Part {
        assert!(units > 0 && rank < world, "Part: {units} units, rank {rank} of {world}");
        let (base, rem) = (units / world as i64, (units % world as i64) as usize);
        let extra = |r: usize| i64::from((r + world - rot % world) % world < rem);
        let start = (0..rank).map(|r| base + extra(r)).sum();
        Part { start, n: base + extra(rank), units }
    }
    /// Element range (start, len) of this share in a dimension of `size` (a whole number of units).
    pub fn range(&self, size: i64) -> (i64, i64) {
        assert_eq!(size % self.units, 0, "Part: size {size} is not {} units", self.units);
        let u = size / self.units;
        (self.start * u, self.n * u)
    }
    pub fn is_full(&self) -> bool { self.start == 0 && self.n == self.units }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Tp {
    pub rank: usize,
    pub world: usize,
}

static TP: OnceLock<Tp> = OnceLock::new();

pub fn world() -> Tp {
    TP.get().copied().unwrap_or(Tp { rank: 0, world: 1 })
}

pub fn is_tp() -> bool {
    world().world > 1
}

/// This process's rank and world from the environment, without initializing anything (init_from_env
/// reads the same variables): lets rank-sliced disk reads start before the process group is up.
/// Read `SPARK_<suffix>` first, falling back to legacy `GLM53_<suffix>` for backward compatibility.
pub fn spark_env(suffix: &str) -> Option<String> {
    std::env::var(format!("SPARK_{suffix}"))
        .or_else(|_| std::env::var(format!("GLM53_{suffix}")))
        .ok()
}

pub fn env_tp() -> Tp {
    let world: usize = spark_env("TP_WORLD").and_then(|s| s.parse().ok()).unwrap_or(1);
    let rank: usize = spark_env("TP_RANK").and_then(|s| s.parse().ok()).unwrap_or(0);
    if world == 1 { Tp { rank: 0, world: 1 } } else { Tp { rank, world } }
}

/// 从环境初始化(幂等)。world=1 时不碰 NCCL。
pub fn init_from_env() -> Tp {
    *TP.get_or_init(|| {
        let world: usize = std::env::var("SPARK_TP_WORLD").or_else(|_| std::env::var("GLM53_TP_WORLD"))
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let rank: usize = std::env::var("SPARK_TP_RANK").or_else(|_| std::env::var("GLM53_TP_RANK"))
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        assert!((1..=4).contains(&world), "TP world must be 1..=4");
        assert!(rank < world, "rank 必须小于 world");
        if world == 1 {
            return Tp { rank: 0, world: 1 };
        }
        let addr = std::env::var("SPARK_MASTER_ADDR").or_else(|_| std::env::var("GLM53_MASTER_ADDR")).unwrap_or_else(|_| "127.0.0.1".into());
        let port: i32 = std::env::var("SPARK_MASTER_PORT").or_else(|_| std::env::var("GLM53_MASTER_PORT"))
            .ok().and_then(|s| s.parse().ok()).unwrap_or(29631);
        let addr = CString::new(addr).expect("MASTER_ADDR 含 NUL");
        assert!((1..=65535).contains(&port), "master port 超出范围");
        let rc = unsafe { rs_pg_init(rank as i32, world as i32, addr.as_ptr().cast(), port) };
        assert!(rc == 0, "pg_init 失败 rc={rc}");
        eprintln!("[tp] rank {rank}/{world} NCCL 就绪");
        Tp { rank, world }
    })
}

/// fp16 GEMM fp32 累加(引擎启动时调用一次)。
pub fn set_tf32(enabled:bool){extern "C"{fn rs_set_tf32(enabled:i32)->i32;}assert_eq!(unsafe{rs_set_tf32(i32::from(enabled))},0);}
pub fn set_fp32_accum() {
    set_tf32(std::env::var("SPARK_TF32").or_else(|_| std::env::var("GLM53_TF32")).as_deref()==Ok("1"));
    unsafe {
        rs_set_fp32_accum();
    }
}


/// In-place allreduce (SUM) for Float / Half / BFloat16; non-blocking on host (stream-ordered).
pub fn allreduce(t: &Tensor) {
    if !is_tp() { return; }
    assert!(t.is_contiguous(), "allreduce requires contiguous tensor");
    let dtype = match t.kind() {
        crate::rtorch::Kind::Half => 0,
        crate::rtorch::Kind::BFloat16 => 1,
        crate::rtorch::Kind::Float => 2,
        k => panic!("allreduce does not support {k:?}"),
    };
    let rc = unsafe { rs_allreduce(t.data_ptr() as *mut u8, t.numel() as i64, dtype) };
    assert!(rc == 0, "allreduce failed rc={rc}");
}

pub fn reduce_scatter_rows(t: &Tensor) -> Tensor {
    let w = world().world as i64;
    if w == 1 { return t.shallow_clone(); }
    assert!(t.is_contiguous() && t.size()[0] % w == 0, "reduce_scatter_rows shape {:?}", t.size());
    let mut shape = t.size();
    shape[0] /= w;
    let out = Tensor::empty(&shape, (t.kind(), t.device()));
    let dtype = match t.kind() { crate::rtorch::Kind::Half => 0, crate::rtorch::Kind::BFloat16 => 1, crate::rtorch::Kind::Float => 2, k => panic!("reduce_scatter {k:?}") };
    extern "C" { fn rs_reduce_scatter(in_: *mut u8, out: *mut u8, numel_out: i64, dtype: i32) -> i32; }
    assert_eq!(unsafe { rs_reduce_scatter(t.data_ptr() as *mut u8, out.data_ptr() as *mut u8, out.numel() as i64 as i64, dtype) }, 0, "reduce_scatter failed");
    out
}

pub fn all_gather_rows(t: &Tensor) -> Tensor {
    let w = world().world as i64;
    if w == 1 { return t.shallow_clone(); }
    assert!(t.is_contiguous(), "all_gather_rows contiguous");
    let mut shape = t.size();
    shape[0] *= w;
    let out = Tensor::empty(&shape, (t.kind(), t.device()));
    let dtype = match t.kind() { crate::rtorch::Kind::Half => 0, crate::rtorch::Kind::BFloat16 => 1, crate::rtorch::Kind::Float => 2, crate::rtorch::Kind::Int64 => 3, k => panic!("all_gather {k:?}") };
    extern "C" { fn rs_all_gather(in_: *mut u8, out: *mut u8, numel_in: i64, dtype: i32) -> i32; }
    assert_eq!(unsafe { rs_all_gather(t.data_ptr() as *mut u8, out.data_ptr() as *mut u8, t.numel() as i64, dtype) }, 0, "all_gather failed");
    out
}

pub fn shutdown() {
    assert_eq!(unsafe { rs_runtime_shutdown() }, 0, "runtime shutdown failed");
}

/// Exercise both communicators in one CUDA graph, including threshold edges,
/// changing inputs and returning to the small communicator after a large SUM.
pub fn network_probe(out:&std::path::Path) {
    let tp = init_from_env(); assert_eq!(tp.world, 2);
    use crate::rtorch::{Device,Kind,Tensor};use serde_json::json;
    crate::rtorch::set_num_threads(4);let _guard=crate::rtorch::no_grad_guard();
    let dev=Device::Cuda(0);std::fs::create_dir_all(out).unwrap();let mut cases=Vec::new();
    for (kind,small_n,large_n) in [(Kind::Float,1,65537),(Kind::Float,4096,262144),
        (Kind::Float,65536,65537),(Kind::Half,131072,131073)] {
        let make=|n:i64|Tensor::arange(n,(Kind::Float,dev)).remainder(65)-32.;
        let s=make(small_n);let l=make(large_n);
        let mut si=(&s+tp.rank as f64).to_kind(kind);let mut li=(&l+tp.rank as f64).to_kind(kind);
        let mut rounds=Vec::new();
        for active in [false,true,true,false] {
            std::env::set_var("SPARK_TP_SMALL_COMM_ACTIVE",if active{"1"}else{"0"});
            let op=|s:&Tensor,l:&Tensor| {
                let a=s.copy();let b=l.copy();allreduce(&a);allreduce(&b);allreduce(&a);(a,b)
            };
            for _ in 0..3{let _=op(&si,&li);}crate::rtorch::Cuda::synchronize(0);
            graph::begin().unwrap();let (a,b)=op(&si,&li);graph::end().unwrap();
            for scale in [1.,-1.,0.25,0.] {
                si.copy_(&((&s+tp.rank as f64)*scale).to_kind(kind));
                li.copy_(&((&l+tp.rank as f64)*scale).to_kind(kind));
                graph::replay().unwrap();
                let expected_a=((&s*2.+1.)*(scale*2.)).to_kind(kind);
                let expected_b=((&l*2.+1.)*scale).to_kind(kind);
                assert!(a.equal(&expected_a) && b.equal(&expected_b),"mixed communicator graph SUM differs");
                assert!(a.isfinite().all().int64_value(&[])!=0 && b.isfinite().all().int64_value(&[])!=0);
            }
            si.copy_(&(&s+tp.rank as f64).to_kind(kind));li.copy_(&(&l+tp.rank as f64).to_kind(kind));
            crate::rtorch::Cuda::synchronize(0);allreduce(&Tensor::zeros([1],(Kind::Float,dev)));crate::rtorch::Cuda::synchronize(0);
            let start=std::time::Instant::now();for _ in 0..256{graph::replay().unwrap();}crate::rtorch::Cuda::synchronize(0);
            rounds.push(json!({"small_comm":active,"graph_us":start.elapsed().as_secs_f64()*1e6/256.}));
            graph::destroy();
        }
        cases.push(json!({"dtype":format!("{kind:?}"),"small_elements":small_n,"large_elements":large_n,"exact":true,"rounds":rounds}));
        std::fs::write(out.join(format!("network-rank{}.json",tp.rank)),serde_json::to_string_pretty(&json!({"rank":tp.rank,"cases":cases})).unwrap()).unwrap();
        eprintln!("[tp-network-probe] rank{} {kind:?} {small_n}/{large_n} mixed graphs exact PASS",tp.rank);
    }
}

/// C1: pure TP2 allreduce latency inside a CUDA graph (both ranks aligned by a barrier
/// allreduce before timing). Sizes match verifier payloads: rows x 4096 FP32, and 2x packed.

pub fn rsag_probe(out:&std::path::Path,rows:i64,dim:i64) {
    use crate::rtorch::{Device,Kind,Tensor};use serde_json::json;
    let _guard=crate::rtorch::no_grad_guard();let tp=init_from_env();assert!(tp.world>=2);
    let dev=Device::Cuda(0);std::fs::create_dir_all(out).unwrap();let w=tp.world as i64;
    let rows=(rows+w-1)/w*w;   // whole shares (the padding of reduce_scatter_rows is the prefill's business)
    let input=|r:usize,k:i64,kind:Kind|{crate::rtorch::manual_seed(77+10*k+r as i64);(Tensor::randn([rows,dim],(Kind::Float,dev))*((r+1) as f64)).to_kind(kind)};
    let mut cases=Vec::new();
    for kind in [Kind::Float,Kind::Half] {
        let x=input(tp.rank,0,kind);let y=reduce_scatter_rows(&x);crate::rtorch::Cuda::synchronize(0);
        let mut acc=input(0,0,kind).to_kind(Kind::Float);for r in 1..tp.world{acc=&acc+input(r,0,kind).to_kind(Kind::Float);}
        let rr=rows/w;let want=acc.narrow(0,tp.rank as i64*rr,rr).to_kind(kind);
        let rs_err=(y.to_kind(Kind::Float)-want.to_kind(Kind::Float)).abs().max().double_value(&[]);
        let own=input(tp.rank,1,kind).narrow(0,0,rows/w).contiguous();let g=all_gather_rows(&own);crate::rtorch::Cuda::synchronize(0);
        let wantg=Tensor::cat(&(0..tp.world).map(|r|input(r,1,kind).narrow(0,0,rows/w)).collect::<Vec<_>>(),0);
        let ag_ok=g.equal(&wantg);
        let time=|f:&dyn Fn()|{for _ in 0..3{f();}crate::rtorch::Cuda::synchronize(0);let t=std::time::Instant::now();for _ in 0..10{f();}crate::rtorch::Cuda::synchronize(0);t.elapsed().as_secs_f64()*1e3/10.};
        let rs_ms=time(&||{let _=reduce_scatter_rows(&x);});
        let ag_ms=time(&||{let _=all_gather_rows(&own);});
        let ar_ms=if kind==Kind::Float {time(&||{let z=x.copy();allreduce(&z);})} else {0.};
        eprintln!("[tp-rsag-probe] rank{} {kind:?} [{rows},{dim}]: reduce-scatter max |err| {rs_err:.3e} ({rs_ms:.2} ms), all-gather exact {ag_ok} ({ag_ms:.2} ms), allreduce {ar_ms:.2} ms",tp.rank);
        cases.push(json!({"kind":format!("{kind:?}"),"rows":rows,"dim":dim,"rs_max_err":rs_err,"rs_ms":rs_ms,"ag_exact":ag_ok,"ag_ms":ag_ms,"allreduce_ms":ar_ms}));
    }
    std::fs::write(out.join(format!("rsag-rank{}.json",tp.rank)),serde_json::to_string_pretty(&json!({"rank":tp.rank,"world":tp.world,"cases":cases})).unwrap()).unwrap();
}

// Check actual bytes (including the sign of zero). These probes use
// contiguous tensors, so no data copy is needed to make a byte view.
pub(crate) fn probe_equal(a: &Tensor, b: &Tensor) -> bool {
    use crate::rtorch::Kind;
    a.kind() == b.kind() && a.size() == b.size()
        && a.view_dtype(Kind::Uint8).equal(&b.view_dtype(Kind::Uint8))
}

// A graph which reduces the same positive input in-place 64 or 100
// times overflows within a few replays. Keep one independent row per
// node and check the result after the timed region.
pub(crate) fn check_probe_replays(x: &Tensor, passes: i32) {
    let value = (world().world as f64).powi(passes);
    let expected = Tensor::full(x.size(), value, (x.kind(), x.device()));
    assert!(value.is_finite() && probe_equal(x, &expected), "allreduce replay count differs after {passes} passes");
}

/// TP3 P2 (docs/06-TP3.md §11): N-way lean RDMA allreduce (GLM53_RDMA_ARN_INIT=1, GLM53_RDMA_AR=1) against the
/// rank-ordered FP32 sum x0+x1+... formed locally (every rank regenerates every rank's input from fixed seeds), eager and
/// inside a replayed CUDA graph with changing inputs; then latency per size inside a graph (rows x `dim` FP32).
pub fn arn_probe(out:&std::path::Path,dim:i64) {
    use crate::rtorch::{Device,Kind,Tensor};use serde_json::json;
    let _guard=crate::rtorch::no_grad_guard();let tp=init_from_env();assert!(tp.world>=2);
    assert_eq!(spark_env("RDMA_ARN_INIT").as_deref(),Some("1"),"set SPARK_RDMA_ARN_INIT=1");
    std::env::set_var("SPARK_RDMA_AR","1");
    let dev=Device::Cuda(0);std::fs::create_dir_all(out).unwrap();let mut cases=Vec::new();
    let input=|rows:i64,r:usize,k:i64|{crate::rtorch::manual_seed(1000*rows+10*k+r as i64);Tensor::randn([rows,dim],(Kind::Float,dev))*((r+1) as f64)};
    let expected=|rows:i64,k:i64|{let mut acc=input(rows,0,k);for r in 1..tp.world{acc=&acc+input(rows,r,k);}acc};
    for rows in [1i64,2,3,5,8,16,32,51] {
        let x=input(rows,tp.rank,0);allreduce(&x);crate::rtorch::Cuda::synchronize(0);
        assert!(probe_equal(&x, &expected(rows,0)),"rank-ordered sum differs rows={rows}");
        let g=input(rows,tp.rank,0);graph::begin().unwrap();allreduce(&g);graph::end().unwrap();
        for k in 1..4 {let _=g.shallow_clone().copy_(&input(rows,tp.rank,k));graph::replay().unwrap();crate::rtorch::Cuda::synchronize(0);
            assert!(probe_equal(&g, &expected(rows,k)),"graph replay differs rows={rows} k={k}");}
        graph::destroy();
    }
    eprintln!("[arn-probe] rank{}/{} rank-ordered sum bitwise (eager + graph replay) PASS",tp.rank,tp.world);
    for rows in [1i64,2,3,4,8,16,32] {
        let x = Tensor::ones([64, rows, dim], (Kind::Float, dev));
        let inputs: Vec<_> = (0..64).map(|i| x.select(0, i)).collect();
        let op = || { for t in &inputs { allreduce(t); } };
        op();crate::rtorch::Cuda::synchronize(0);graph::begin().unwrap();op();graph::end().unwrap();
        for _ in 0..3{graph::replay().unwrap();}crate::rtorch::Cuda::synchronize(0);
        let mut v=Vec::new();
        for _ in 0..9 {allreduce(&Tensor::zeros([1],(Kind::Float,dev)));crate::rtorch::Cuda::synchronize(0);
            let t=std::time::Instant::now();graph::replay().unwrap();crate::rtorch::Cuda::synchronize(0);v.push(t.elapsed().as_secs_f64()*1e6/64.);}
        graph::destroy();
        check_probe_replays(&x, 1 + 3 + 9);
        v.sort_by(|a,b|a.partial_cmp(b).unwrap());
        cases.push(json!({"rows":rows,"bytes":rows*dim*4,"us_median":v[4],"us_min":v[0]}));
        eprintln!("[arn-probe] rank{} rows={rows} {} KiB: {:.1} us (min {:.1})",tp.rank,rows*dim*4/1024,v[4],v[0]);
    }
    std::fs::write(out.join(format!("arn-probe-rank{}.json",tp.rank)),serde_json::to_string_pretty(&json!({"world":tp.world,"dim":dim,"cases":cases})).unwrap()).unwrap();
}

/// Stream-ordered upload of a small host slice into device tensor `dst` (same numel and dtype) without the
/// stream drain of a blocking pageable copy (ATen copy_ from pageable memory ends in cudaStreamSynchronize,
/// so the GPU idles while the host enqueues the next graph). The source is pinned; PyTorch's caching host
/// allocator records the copy's event and keeps the block alive until it completes. Outside capture only;
/// Opt-in (GLM53_ASYNC_UPLOAD=1): serve ABBA showed no gain (bench/w1), default keeps the blocking copy. Same bytes either way (L0).
pub fn upload<T:crate::rtorch::kind::Element>(dst:&Tensor,v:&[T]) {
    let blocking=spark_env("ASYNC_UPLOAD").as_deref()!=Some("1") || !dst.device().is_cuda() || graph::capturing();
    let src=Tensor::from_slice(v);
    assert_eq!(src.numel(),dst.numel(),"upload size");assert_eq!(src.kind(),dst.kind(),"upload dtype");assert!(dst.is_contiguous());
    if blocking {dst.shallow_clone().copy_(&src.view(dst.size().as_slice()));return;}
    let pinned=src.pin_memory(dst.device()).view(dst.size().as_slice());
    // Pinned -> device with non_blocking (no stream drain), then an ordinary device copy into `dst`.
    let staged=pinned.to_device_(dst.device(),dst.kind(),true,false);
    dst.shallow_clone().copy_(&staged);
}

#[cfg(test)]
mod spark_env_tests {
    use super::spark_env;
    #[test]
    fn spark_env_prefers_spark_and_falls_back_to_glm53() {
        let suf = "UNIT_TEST_COMPAT_KEY_99";
        let new_k = format!("SPARK_{suf}");
        let old_k = format!("GLM53_{suf}");
        std::env::remove_var(&new_k);
        std::env::remove_var(&old_k);
        assert_eq!(spark_env(suf), None);
        std::env::set_var(&old_k, "legacy_val");
        assert_eq!(spark_env(suf).as_deref(), Some("legacy_val"));
        std::env::set_var(&new_k, "new_val");
        assert_eq!(spark_env(suf).as_deref(), Some("new_val"));
        std::env::remove_var(&new_k);
        std::env::remove_var(&old_k);
    }
}
