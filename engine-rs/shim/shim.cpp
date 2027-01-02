// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! engine-rs pure-CUDA C++ runtime shim (ZERO libtorch / ATen / c10 / c10d dependencies):
//! - Thread-local CUDA stream management, side stream & multi-stream fork/join
//! - Pure CUDA Graph capture & replay backed by Rust allocator graph memory pools
//! - Shared cuBLAS handle + single persistent 32 MiB workspace (zero per-graph workspace bloat)
//! - Pure POSIX TCP KV store for RDMA-ARN & optional dlopen("libnccl.so.2") collectives
//! - Thin C wrappers for C12 / Q8 / Gumbel CUDA kernels + header-only NVTX3

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nvtx3/nvToolsExt.h>
#include "nccl.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static const char* env2(const char* a, const char* b) {
    if (const char* v = std::getenv(a)) return v;
    return std::getenv(b);
}

// ---- Rust CUDA Allocator graph-pool hooks (implemented in src/rtorch/alloc.rs) ----
extern "C" {
void rtorch_alloc_graph_begin(int64_t pool_id);
void rtorch_alloc_graph_end(int64_t pool_id);
void rtorch_alloc_graph_release(int64_t pool_id);
int64_t rtorch_alloc_graph_live_bytes(int64_t pool_id);
void rs_empty_cache();
}

// ---- Thread-local current CUDA stream ----
static thread_local cudaStream_t g_tls_stream = nullptr;

extern "C" void* rs_current_stream() { return (void*)g_tls_stream; }
extern "C" void rs_set_current_stream(void* s) { g_tls_stream = (cudaStream_t)s; }

static inline cudaStream_t cur_stream() { return g_tls_stream; }

extern "C" int rs_is_capturing() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cur_stream(), &st) != cudaSuccess) return -1;
    return st == cudaStreamCaptureStatusNone ? 0 : 1;
}

extern "C" void* ds41_readback_event() {
    cudaEvent_t e = nullptr;
    return cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming) == cudaSuccess
        ? e : nullptr;
}

extern "C" int rs_stream_sync() {
    return cudaStreamSynchronize(cur_stream()) == cudaSuccess ? 0 : 1;
}

// ---- cuBLAS handle + single persistent 32 MiB workspace + TF32/FP32-accum flags ----
static std::atomic<bool> g_allow_tf32{false};
static std::atomic<bool> g_fp32_accum{true};
static constexpr size_t kCublasWsBytes = 32ull * 1024ull * 1024ull;

struct CublasState {
    cublasHandle_t handle = nullptr;
    void* workspace = nullptr;
    CublasState() {
        cudaFree(0); // ensure primary context exists
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[shim] cublasCreate failed\n");
            std::abort();
        }
        if (cudaMalloc(&workspace, kCublasWsBytes) != cudaSuccess) {
            fprintf(stderr, "[shim] cublas workspace cudaMalloc failed\n");
            std::abort();
        }
        cublasSetWorkspace(handle, workspace, kCublasWsBytes);
    }
};

static CublasState& cublas_state() {
    static auto* s = new CublasState();
    return *s;
}

extern "C" void* rs_cublas_handle() {
    auto& st = cublas_state();
    cublasSetStream(st.handle, cur_stream());
    cublasSetMathMode(st.handle, g_allow_tf32.load(std::memory_order_relaxed)
                                     ? CUBLAS_TF32_TENSOR_OP_MATH
                                     : CUBLAS_DEFAULT_MATH);
    return (void*)st.handle;
}

extern "C" int64_t rs_cublas_workspace_bytes() { return (int64_t)kCublasWsBytes; }
extern "C" int rs_disable_tf32() { g_allow_tf32.store(false, std::memory_order_relaxed); return 0; }
extern "C" int rs_set_tf32(int enabled) { g_allow_tf32.store(enabled != 0, std::memory_order_relaxed); return 0; }
extern "C" int rs_set_fp32_accum() { g_fp32_accum.store(true, std::memory_order_relaxed); return 0; }
extern "C" int rs_tf32_enabled() { return g_allow_tf32.load(std::memory_order_relaxed) ? 1 : 0; }
extern "C" int rs_fp32_accum_enabled() { return g_fp32_accum.load(std::memory_order_relaxed) ? 1 : 0; }

// ---- Shared C12 / Q8 / Gumbel wrappers ----
extern "C" int glm53_c12_stats_cuda(const void*, int, int, void*, int*, cudaStream_t);
extern "C" int rs_c12_stats(const void* w, int n, int k, void* eb, int* cnt) {
    return glm53_c12_stats_cuda(w, n, k, eb, cnt, cur_stream());
}
extern "C" int glm53_c12_pack_cuda(const void*, int, int, const void*, const int*, void*, void*, int*, void*, cudaStream_t);
extern "C" int rs_c12_pack(const void* w, int n, int k, const void* eb, const int* ptr, void* m8, void* e4, int* col, void* val) {
    return glm53_c12_pack_cuda(w, n, k, eb, ptr, m8, e4, col, val, cur_stream());
}
extern "C" int glm53_c12_verify_cuda(const void*, const void*, const void*, const void*, const int*, const int*, const void*, int, int, unsigned long long*, cudaStream_t);
extern "C" int rs_c12_verify(const void* w, const void* m8, const void* e4, const void* eb, const int* ptr, const int* col, const void* val, int n, int k, unsigned long long* bad) {
    return glm53_c12_verify_cuda(w, m8, e4, eb, ptr, col, val, n, k, bad, cur_stream());
}
extern "C" int glm53_q8_encode_cuda(const void*, int, int, int, float*, void*, double*, cudaStream_t);
extern "C" int rs_q8_encode(const void* w, int n, int k, int mse, float* s, void* q, double* err) {
    return glm53_q8_encode_cuda(w, n, k, mse, s, q, err, cur_stream());
}
extern "C" int glm53_q8_gemm_cuda(const float*, const void*, const float*, int, int, void*, int, int, int, cudaStream_t);
extern "C" int rs_q8_gemm(const float* x, const void* q, const float* s, int n, int k, void* y, int m, int out, int ks) {
    return glm53_q8_gemm_cuda(x, q, s, n, k, y, m, out, ks, cur_stream());
}

extern "C" int glm53_gumbel_candidates_cuda(const long long*, const float*, const long long*, float*, int, cudaStream_t);
extern "C" int rs_gumbel_candidates(const int64_t* ids, const float* temps, const int64_t* keys, float* out, int positions) {
    return glm53_gumbel_candidates_cuda((const long long*)ids, temps, (const long long*)keys, out, positions, cur_stream());
}
extern "C" int glm53_gumbel_noise_cuda(float*, long long, int, int, long long, const float*, const unsigned long long*, cudaStream_t);
extern "C" int rs_gumbel_noise(float* out, int64_t stride, int rows, int cols, int64_t col_offset, const float* temps, const uint64_t* keys) {
    return glm53_gumbel_noise_cuda(out, stride, rows, cols, col_offset, temps, reinterpret_cast<const unsigned long long*>(keys), cur_stream());
}
extern "C" int glm53_gumbel_params_cuda(float*, unsigned long long*, int, const float*, const unsigned long long*, cudaStream_t);
extern "C" int rs_gumbel_params(float* temps, uint64_t* keys, int rows, const float* t, const uint64_t* k) {
    return glm53_gumbel_params_cuda(temps, reinterpret_cast<unsigned long long*>(keys), rows, t, reinterpret_cast<const unsigned long long*>(k), cur_stream());
}
extern "C" int glm53_gumbel_argmax_packet_cuda(const float*, int, int, long long, const float*, const unsigned long long*, float*, int*, float*, int, int, cudaStream_t);
extern "C" int rs_gumbel_argmax_packet(const float* values, int rows, int width, int64_t start, const float* temps, const uint64_t* keys, float* part_v, int* part_i, float* packet, int world, int rank) {
    return glm53_gumbel_argmax_packet_cuda(values, rows, width, start, temps, reinterpret_cast<const unsigned long long*>(keys), part_v, part_i, packet, world, rank, cur_stream());
}

extern "C" void rs_nvtx_push(const char* name) { nvtxRangePushA(name); }
extern "C" void rs_nvtx_pop() { nvtxRangePop(); }

// ---- Side stream (Qwen GDN/conv/PLE overlap & DS41 async Vision) ----
static cudaStream_t g_side = nullptr;
static cudaEvent_t g_side_fork = nullptr, g_side_done = nullptr;
static thread_local bool g_side_active = false;
static thread_local cudaStream_t g_side_prev = nullptr;

extern "C" int rs_side_begin() {
    if (!g_side) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&mode);
        cudaError_t rc = cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking);
        if (rc == cudaSuccess) {
            cudaEventCreateWithFlags(&g_side_fork, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&g_side_done, cudaEventDisableTiming);
        }
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (rc != cudaSuccess) return 1;
    }
    cudaStream_t cur = cur_stream();
    if (cudaEventRecord(g_side_fork, cur) != cudaSuccess) return 2;
    if (cudaStreamWaitEvent(g_side, g_side_fork, 0) != cudaSuccess) return 3;
    g_side_prev = cur;
    g_side_active = true;
    g_tls_stream = g_side;
    return 0;
}
extern "C" int rs_side_end() {
    if (!g_side_active) return 1;
    if (cudaEventRecord(g_side_done, g_side) != cudaSuccess) return 2;
    g_tls_stream = g_side_prev;
    g_side_active = false;
    return 0;
}
extern "C" int rs_side_join() {
    if (!g_side_done) return 0;
    return cudaStreamWaitEvent(cur_stream(), g_side_done, 0) == cudaSuccess ? 0 : 1;
}

static cudaStream_t g_vis_side = nullptr;
static thread_local bool g_vis_active = false;
static thread_local cudaStream_t g_vis_prev = nullptr;

extern "C" void* spark_side_stream_enter() {
    if (!g_vis_side) cudaStreamCreateWithFlags(&g_vis_side, cudaStreamNonBlocking);
    g_vis_prev = cur_stream();
    g_vis_active = true;
    g_tls_stream = g_vis_side;
    return (void*)g_vis_side;
}
extern "C" void spark_side_stream_leave() {
    if (g_vis_active) {
        g_tls_stream = g_vis_prev;
        g_vis_active = false;
    }
}

// ---- Parallel worker stream fork/set/join (DS41 shared-expert parallel stream) ----
static std::vector<cudaStream_t> g_fork_pool;
static cudaEvent_t g_fork_ev = nullptr;
static std::vector<cudaEvent_t> g_join_evs;
static thread_local bool g_fork_active = false;
static thread_local cudaStream_t g_fork_main = nullptr;

extern "C" int rs_stream_fork(int n) {
    if (n < 1 || n > 8) return (int)cudaErrorInvalidValue;
    cudaStream_t main = cur_stream();
    g_fork_main = main;
    g_fork_active = true;
    static const bool hi = !(std::getenv("DS41_SIDE_PRIO") && std::getenv("DS41_SIDE_PRIO")[0] == '0');
    int lo_p = 0, hi_p = 0;
    if (hi) cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
    if (!g_fork_ev || (int)g_fork_pool.size() < n) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (!g_fork_ev) cudaEventCreateWithFlags(&g_fork_ev, cudaEventDisableTiming);
        while ((int)g_fork_pool.size() < n) {
            cudaStream_t s = nullptr;
            cudaError_t rc = hi ? cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, hi_p)
                                : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
            if (rc != cudaSuccess) {
                cudaThreadExchangeStreamCaptureMode(&mode);
                return (int)rc;
            }
            g_fork_pool.push_back(s);
            cudaEvent_t jev = nullptr;
            cudaEventCreateWithFlags(&jev, cudaEventDisableTiming);
            g_join_evs.push_back(jev);
        }
        cudaThreadExchangeStreamCaptureMode(&mode);
    }
    cudaEventRecord(g_fork_ev, main);
    for (int i = 0; i < n; ++i) cudaStreamWaitEvent(g_fork_pool[i], g_fork_ev, 0);
    return (int)cudaGetLastError();
}
extern "C" int rs_stream_set(int i) {
    if (!g_fork_active) return -1;
    if (i >= 0 && i >= (int)g_fork_pool.size()) return -1;
    g_tls_stream = (i < 0) ? g_fork_main : g_fork_pool[i];
    return 0;
}
extern "C" int rs_stream_join(int n) {
    if (!g_fork_active || n < 0 || n > (int)g_fork_pool.size()) return -1;
    for (int i = 0; i < n; ++i) {
        cudaEventRecord(g_join_evs[i], g_fork_pool[i]);
        cudaStreamWaitEvent(g_fork_main, g_join_evs[i], 0);
    }
    g_tls_stream = g_fork_main;
    g_fork_active = false;
    return (int)cudaGetLastError();
}

// ---- Pure CUDA Graph capture & replay backed by Rust allocator pools ----
struct NativeGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int64_t pool_id = 0;
    bool owns_pool = false;
    ~NativeGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (owns_pool && pool_id != 0) rtorch_alloc_graph_release(pool_id);
    }
};

static std::unique_ptr<NativeGraph> g_graph;
static std::unordered_map<int64_t, std::unique_ptr<NativeGraph>> g_owned_graphs;
static int64_t g_next_graph_id = 1;
static int64_t g_next_priv_pool = 0x100000000ll;
static cudaStream_t g_cap_stream = nullptr;
static thread_local cudaStream_t g_cap_prev_stream = nullptr;
static thread_local bool g_cap_in_progress = false;
static thread_local int64_t g_cap_pool_id = 0;
static thread_local bool g_cap_owns_pool = false;
static bool g_dead_pools = false;
static bool g_shutdown = false;

static int graph_begin_in(int64_t pool_id, bool owns_pool) {
    if (g_graph) { g_graph.reset(); g_dead_pools = true; }
    {
        const char* e = env2("SPARK_GRAPH_EMPTY_CACHE", "GLM53_GRAPH_EMPTY_CACHE");
        const bool never = e && std::strcmp(e, "0") == 0;
        const bool always = e && std::strcmp(e, "always") == 0;
        if (!never && (always || g_dead_pools)) {
            rs_empty_cache();
            g_dead_pools = false;
        }
    }
    // Ensure cuBLAS handle + shared 32 MiB workspace exist before entering capture.
    (void)cublas_state();
    if (!g_cap_stream) {
        if (cudaStreamCreateWithFlags(&g_cap_stream, cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "[shim] capture stream create failed\n");
            return 1;
        }
    }
    // Make capture stream wait on the caller's stream so any prior inputs are visible.
    cudaStream_t prev = cur_stream();
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
        cudaEventRecord(ev, prev);
        cudaStreamWaitEvent(g_cap_stream, ev, 0);
        cudaEventDestroy(ev);
    }
    g_cap_prev_stream = prev;
    g_cap_pool_id = pool_id;
    g_cap_owns_pool = owns_pool;
    g_cap_in_progress = true;
    g_tls_stream = g_cap_stream;
    rtorch_alloc_graph_begin(pool_id);
    cudaError_t rc = cudaStreamBeginCapture(g_cap_stream, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) {
        fprintf(stderr, "[shim] cudaStreamBeginCapture failed: %s\n", cudaGetErrorString(rc));
        rtorch_alloc_graph_end(pool_id);
        g_tls_stream = prev;
        g_cap_in_progress = false;
        return 1;
    }
    return 0;
}

extern "C" int rs_graph_begin() {
    int64_t pid = g_next_priv_pool++;
    return graph_begin_in(pid, true);
}
extern "C" int rs_graph_begin_pool(int64_t key) {
    // Keyed pool (e.g. GRAPH_POOL = 0xd541): shared across graphs, never released on single-graph drop.
    int64_t pid = key == 0 ? g_next_priv_pool++ : key;
    return graph_begin_in(pid, key == 0);
}
extern "C" int rs_graph_end() {
    if (!g_cap_in_progress) return 1;
    cudaGraph_t gr = nullptr;
    cudaError_t rc = cudaStreamEndCapture(g_cap_stream, &gr);
    rtorch_alloc_graph_end(g_cap_pool_id);
    g_tls_stream = g_cap_prev_stream;
    g_cap_in_progress = false;
    if (rc != cudaSuccess || !gr) {
        fprintf(stderr, "[shim] cudaStreamEndCapture failed: %s\n", cudaGetErrorString(rc));
        if (g_cap_owns_pool) rtorch_alloc_graph_release(g_cap_pool_id);
        return 1;
    }
    cudaGraphExec_t ex = nullptr;
    rc = cudaGraphInstantiate(&ex, gr, 0);
    if (rc != cudaSuccess || !ex) {
        fprintf(stderr, "[shim] cudaGraphInstantiate failed: %s\n", cudaGetErrorString(rc));
        cudaGraphDestroy(gr);
        if (g_cap_owns_pool) rtorch_alloc_graph_release(g_cap_pool_id);
        return 1;
    }
    auto ng = std::make_unique<NativeGraph>();
    ng->graph = gr;
    ng->exec = ex;
    ng->pool_id = g_cap_pool_id;
    ng->owns_pool = g_cap_owns_pool;
    g_graph = std::move(ng);
    return 0;
}
extern "C" int rs_graph_replay() {
    if (!g_graph || !g_graph->exec) return 1;
    cudaError_t rc = cudaGraphLaunch(g_graph->exec, cur_stream());
    if (rc != cudaSuccess) {
        fprintf(stderr, "[shim] graph_replay failed: %s\n", cudaGetErrorString(rc));
        return 1;
    }
    return 0;
}
extern "C" int64_t rs_graph_take() {
    if (!g_graph || g_cap_in_progress) return 0;
    int64_t id = g_next_graph_id++;
    g_owned_graphs.emplace(id, std::move(g_graph));
    return id;
}
extern "C" int rs_graph_replay_owned(int64_t id) {
    auto it = g_owned_graphs.find(id);
    if (it == g_owned_graphs.end() || !it->second->exec) return 1;
    cudaError_t rc = cudaGraphLaunch(it->second->exec, cur_stream());
    if (rc != cudaSuccess) {
        fprintf(stderr, "[shim] owned graph replay %lld failed: %s\n", (long long)id, cudaGetErrorString(rc));
        return 1;
    }
    return 0;
}
extern "C" int rs_graph_drop_owned(int64_t id) {
    if (g_shutdown) return 0;
    const int rc = g_owned_graphs.erase(id) == 1 ? 0 : 1;
    if (rc == 0) g_dead_pools = true;
    return rc;
}
extern "C" int rs_graph_destroy() {
    if (g_graph) { g_graph.reset(); g_dead_pools = true; }
    return 0;
}
extern "C" int64_t rs_graph_pool_live_bytes() {
    if (!g_graph) return -1;
    return rtorch_alloc_graph_live_bytes(g_graph->pool_id);
}
extern "C" int64_t rs_graph_count() {
    return (int64_t)g_owned_graphs.size() + (g_graph ? 1 : 0);
}

// ---- Pure POSIX TCP KV Store (replaces c10d::TCPStore for RDMA-ARN & optional NCCL) ----
namespace {
bool read_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) return false;
        p += r; n -= (size_t)r;
    }
    return true;
}
bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w; n -= (size_t)w;
    }
    return true;
}
struct TcpKvStore {
    bool is_server = false;
    std::string host;
    int port = 0;
    int listen_fd = -1;
    std::atomic<bool> stop{false};
    std::thread srv_thr;
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::vector<uint8_t>> kv;

    ~TcpKvStore() {
        stop.store(true);
        if (listen_fd >= 0) { ::shutdown(listen_fd, SHUT_RDWR); ::close(listen_fd); listen_fd = -1; }
        if (srv_thr.joinable()) srv_thr.detach();
    }

    void handle_client(int cfd) {
        int one = 1; setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        uint8_t op = 0;
        if (!read_all(cfd, &op, 1)) { ::close(cfd); return; }
        uint32_t klen = 0;
        if (!read_all(cfd, &klen, 4) || klen > 65536) { ::close(cfd); return; }
        std::string key(klen, '\0');
        if (!read_all(cfd, key.data(), klen)) { ::close(cfd); return; }
        if (op == 'S') {
            uint32_t vlen = 0;
            if (!read_all(cfd, &vlen, 4) || vlen > 16u * 1024u * 1024u) { ::close(cfd); return; }
            std::vector<uint8_t> val(vlen);
            if (vlen > 0 && !read_all(cfd, val.data(), vlen)) { ::close(cfd); return; }
            {
                std::lock_guard<std::mutex> lk(mu);
                kv[key] = std::move(val);
            }
            cv.notify_all();
            uint8_t ok = 'O';
            write_all(cfd, &ok, 1);
        } else if (op == 'G') {
            std::vector<uint8_t> val;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop.load() || kv.count(key) > 0; });
                if (stop.load()) { ::close(cfd); return; }
                val = kv[key];
            }
            uint32_t vlen = (uint32_t)val.size();
            write_all(cfd, &vlen, 4);
            if (vlen > 0) write_all(cfd, val.data(), vlen);
        }
        ::close(cfd);
    }

    bool start_server(int p) {
        is_server = true; port = p;
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) return false;
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons((uint16_t)p);
        if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
            perror("[shim] tcp store bind");
            ::close(listen_fd); listen_fd = -1;
            return false;
        }
        if (::listen(listen_fd, 64) != 0) {
            perror("[shim] tcp store listen");
            ::close(listen_fd); listen_fd = -1;
            return false;
        }
        srv_thr = std::thread([this]() {
            while (!stop.load()) {
                int cfd = ::accept(listen_fd, nullptr, nullptr);
                if (cfd < 0) {
                    if (stop.load()) break;
                    continue;
                }
                std::thread(&TcpKvStore::handle_client, this, cfd).detach();
            }
        });
        return true;
    }

    int connect_master() const {
        for (int attempt = 0; attempt < 300; ++attempt) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)port);
            if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
                struct addrinfo hints{};
                hints.ai_family = AF_INET;
                hints.ai_socktype = SOCK_STREAM;
                struct addrinfo* res = nullptr;
                if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
                    ::close(fd);
                    return -1;
                }
                std::memcpy(&addr.sin_addr, &reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr, sizeof(addr.sin_addr));
                freeaddrinfo(res);
            }
            if (::connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0) return fd;
            ::close(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return -1;
    }

    int set(const char* k, const void* v, size_t n) {
        if (is_server) {
            {
                std::lock_guard<std::mutex> lk(mu);
                kv[k] = std::vector<uint8_t>((const uint8_t*)v, (const uint8_t*)v + n);
            }
            cv.notify_all();
            return 0;
        }
        int fd = connect_master();
        if (fd < 0) return 1;
        uint8_t op = 'S';
        uint32_t klen = (uint32_t)std::strlen(k), vlen = (uint32_t)n;
        bool ok = write_all(fd, &op, 1) && write_all(fd, &klen, 4) && write_all(fd, k, klen) &&
                  write_all(fd, &vlen, 4) && (vlen == 0 || write_all(fd, v, vlen));
        uint8_t ack = 0;
        ok = ok && read_all(fd, &ack, 1) && ack == 'O';
        ::close(fd);
        return ok ? 0 : 1;
    }

    int get(const char* k, void* v, size_t n) {
        if (is_server) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop.load() || kv.count(k) > 0; });
            if (stop.load()) return 1;
            const auto& b = kv[k];
            std::memcpy(v, b.data(), std::min(n, b.size()));
            return 0;
        }
        int fd = connect_master();
        if (fd < 0) return 1;
        uint8_t op = 'G';
        uint32_t klen = (uint32_t)std::strlen(k);
        bool ok = write_all(fd, &op, 1) && write_all(fd, &klen, 4) && write_all(fd, k, klen);
        uint32_t vlen = 0;
        ok = ok && read_all(fd, &vlen, 4);
        if (ok && vlen > 0) {
            std::vector<uint8_t> tmp(vlen);
            ok = read_all(fd, tmp.data(), vlen);
            if (ok) std::memcpy(v, tmp.data(), std::min(n, (size_t)vlen));
        }
        ::close(fd);
        return ok ? 0 : 1;
    }
};
} // namespace

// ---- Optional dynamic NCCL fallback (loaded ONLY when TP_NCCL != 0) ----
struct NcclDyn {
    void* lib = nullptr;
    ncclComm_t comm = nullptr;
    ncclResult_t (*pGetUniqueId)(ncclUniqueId*) = nullptr;
    ncclResult_t (*pCommInitRank)(ncclComm_t*, int, ncclUniqueId, int) = nullptr;
    ncclResult_t (*pCommDestroy)(ncclComm_t) = nullptr;
    ncclResult_t (*pAllReduce)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t) = nullptr;
    ncclResult_t (*pReduceScatter)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t) = nullptr;
    ncclResult_t (*pAllGather)(const void*, void*, size_t, ncclDataType_t, ncclComm_t, cudaStream_t) = nullptr;

    bool load() {
        if (lib) return true;
        lib = dlopen("libnccl.so.2", RTLD_LAZY);
        if (!lib) lib = dlopen("libnccl.so", RTLD_LAZY);
        if (!lib) return false;
        pGetUniqueId   = (decltype(pGetUniqueId))dlsym(lib, "ncclGetUniqueId");
        pCommInitRank  = (decltype(pCommInitRank))dlsym(lib, "ncclCommInitRank");
        pCommDestroy   = (decltype(pCommDestroy))dlsym(lib, "ncclCommDestroy");
        pAllReduce     = (decltype(pAllReduce))dlsym(lib, "ncclAllReduce");
        pReduceScatter = (decltype(pReduceScatter))dlsym(lib, "ncclReduceScatter");
        pAllGather     = (decltype(pAllGather))dlsym(lib, "ncclAllGather");
        return pGetUniqueId && pCommInitRank && pAllReduce && pReduceScatter && pAllGather;
    }
};

static NcclDyn g_nccl;
static std::unique_ptr<TcpKvStore> g_store;
static bool g_rdma_arn_ready = false;
static int g_world = 1;

static ncclDataType_t to_nccl_dtype(int dtype) {
    switch (dtype) {
        case 0: return ncclFloat16;
        case 1: return ncclBfloat16;
        case 3: return ncclInt64;
        default: return ncclFloat32;
    }
}

extern "C" {
int glm53_rdma_arn_init(int, int, int(*)(const char*, const void*, size_t), int(*)(const char*, void*, size_t));
size_t glm53_rdma_arn_max_bytes();
int glm53_rdma_arn_cuda(float*, long long, cudaStream_t);
int glm53_rdma_arn_big_cuda(float*, long long, cudaStream_t);
int glm53_rdma_arn_big_bf16_cuda(float*, long long, cudaStream_t);
int glm53_rdma_arn_send_cuda(float*, long long, cudaStream_t);
int glm53_rdma_arn_materialize_cuda(float*, long long, int, cudaStream_t);
int glm53_rdma_arn_rows_cuda(const void*, void*, long long, int, cudaStream_t);
int ds41_arn_ced_stream_cuda(const void*, int, int, int, void*, void*, void*, cudaStream_t);
int ds41_arn_fields_cuda(const void*, void*, long long, const void*, void*, long long, int, cudaStream_t);
int ds41_arn_ced_cuda(const void*, void*, const long long*, int, cudaStream_t);
int glm53_rdma_arn_rows_bf16r_cuda(const float*, void*, long long, long long, cudaStream_t);
int glm53_rdma_arn_rows_bf16r_b16_cuda(const void*, void*, long long, long long, cudaStream_t);
int glm53_rdma_arn_rows_bf16r_comb_cuda(const void*, int, const int*, const float*, int, int, void*, long long, long long, cudaStream_t);
int glm53_rdma_arn_b16_cuda(const void*, void*, long long, cudaStream_t);
}

static int store_set(const char* k, const void* v, size_t n) { return g_store ? g_store->set(k, v, n) : 1; }
static int store_get(const char* k, void* v, size_t n) { return g_store ? g_store->get(k, v, n) : 1; }

static bool rdma_arn_on() {
    const char* on = env2("SPARK_RDMA_AR", "GLM53_RDMA_AR");
    return g_rdma_arn_ready && on && std::strcmp(on, "1") == 0;
}
extern "C" int rs_rdma_arn_on() { return rdma_arn_on() ? 1 : 0; }

extern "C" int rs_pg_init(int rank, int world, const char* master_addr, int port) {
    try {
        g_store = std::make_unique<TcpKvStore>();
        g_store->host = master_addr ? master_addr : "127.0.0.1";
        g_store->port = port;
        if (rank == 0) {
            if (!g_store->start_server(port)) return 1;
        }
        // Simple barrier across all ranks so workers confirm server is reachable before init.
        char rk[32]; std::snprintf(rk, sizeof(rk), "ready_%d", rank);
        uint8_t one = 1;
        if (g_store->set(rk, &one, 1) != 0) return 1;
        for (int r = 0; r < world; ++r) {
            std::snprintf(rk, sizeof(rk), "ready_%d", r);
            uint8_t v = 0;
            if (g_store->get(rk, &v, 1) != 0) return 1;
        }
        g_world = world;
        const char* nccl_env = env2("SPARK_TP_NCCL", "GLM53_TP_NCCL");
        const bool use_nccl = !(nccl_env && std::strcmp(nccl_env, "0") == 0);
        const char* arn_init = env2("SPARK_RDMA_ARN_INIT", "GLM53_RDMA_ARN_INIT");
        const char* ar_on = env2("SPARK_RDMA_AR", "GLM53_RDMA_AR");
        if (!use_nccl) {
            if (!(arn_init && std::strcmp(arn_init, "1") == 0 && ar_on && std::strcmp(ar_on, "1") == 0)) {
                fprintf(stderr, "[shim] TP_NCCL=0 needs RDMA_ARN_INIT=1 and RDMA_AR=1\n");
                return 1;
            }
            fprintf(stderr, "[shim] rank%d: no NCCL group (TP_NCCL=0); collectives over rdma_arn only\n", rank);
        } else {
            if (!g_nccl.load()) {
                fprintf(stderr, "[shim] TP_NCCL=1 requested but libnccl.so.2 could not be loaded\n");
                return 1;
            }
            ncclUniqueId uid{};
            if (rank == 0) {
                if (g_nccl.pGetUniqueId(&uid) != ncclSuccess) return 1;
                if (store_set("nccl_uid", &uid, sizeof(uid)) != 0) return 1;
            } else {
                if (store_get("nccl_uid", &uid, sizeof(uid)) != 0) return 1;
            }
            if (g_nccl.pCommInitRank(&g_nccl.comm, world, uid, rank) != ncclSuccess) return 1;
            float* dtmp = nullptr;
            cudaMalloc(&dtmp, 32);
            cudaMemset(dtmp, 0, 32);
            g_nccl.pAllReduce(dtmp, dtmp, 8, ncclFloat32, ncclSum, g_nccl.comm, cur_stream());
            cudaDeviceSynchronize();
            cudaFree(dtmp);
        }
        if (arn_init && std::strcmp(arn_init, "1") == 0) {
            const int rc = glm53_rdma_arn_init(rank, world, store_set, store_get);
            if (rc != 0) {
                fprintf(stderr, "[shim] N-way RDMA allreduce init failed rc=%d\n", rc);
                return 1;
            }
            g_rdma_arn_ready = true;
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[shim] pg_init exception: %s\n", e.what());
        return 1;
    }
}

extern "C" int rs_runtime_shutdown() {
    g_shutdown = true;
    if (g_graph || !g_owned_graphs.empty() || g_nccl.comm) cudaDeviceSynchronize();
    g_owned_graphs.clear();
    g_graph.reset();
    if (g_nccl.comm && g_nccl.pCommDestroy) { g_nccl.pCommDestroy(g_nccl.comm); g_nccl.comm = nullptr; }
    return 0;
}

// ---- Comm stream & RDMA-ARN / NCCL collective dispatch ----
static cudaStream_t g_comm = nullptr;
static bool g_comm_mode = false;
static constexpr int COMM_EV_N = 512;
static cudaEvent_t g_comm_ev[COMM_EV_N];
static int g_comm_next = 0;

static int comm_init() {
    if (g_comm) return 0;
    const char* pr = env2("SPARK_COMM_STREAM_PRIO", "GLM53_COMM_STREAM_PRIO");
    if (pr && pr[0] == '1') {
        int lo = 0, hi = 0; cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&g_comm, cudaStreamNonBlocking, hi) != cudaSuccess) return 1;
    } else if (cudaStreamCreateWithFlags(&g_comm, cudaStreamNonBlocking) != cudaSuccess) return 1;
    for (auto& e : g_comm_ev) if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return 1;
    return 0;
}
static int comm_fork(cudaStream_t cur) {
    cudaEvent_t e = g_comm_ev[g_comm_next]; g_comm_next = (g_comm_next + 1) % COMM_EV_N;
    if (cudaEventRecord(e, cur) != cudaSuccess) return 1;
    return cudaStreamWaitEvent(g_comm, e, 0) == cudaSuccess ? 0 : 1;
}
static int comm_done() {
    const int h = g_comm_next; g_comm_next = (g_comm_next + 1) % COMM_EV_N;
    return cudaEventRecord(g_comm_ev[h], g_comm) == cudaSuccess ? h : -1;
}

template <class F>
static inline int on_comm(F f, bool join) {
    cudaStream_t cur = cur_stream();
    if (comm_fork(cur)) return -2;
    const int rc = f(g_comm);
    if (rc) return -3;
    const int h = comm_done(); if (h < 0) return -4;
    if (join) return cudaStreamWaitEvent(cur, g_comm_ev[h], 0) == cudaSuccess ? 0 : -5;
    return h;
}

extern "C" {
int rs_comm_mode(int on) {
    if (on && comm_init()) return 1;
    if (!on && g_comm_mode) {
        const int h = comm_done(); if (h < 0) return 1;
        if (cudaStreamWaitEvent(cur_stream(), g_comm_ev[h], 0) != cudaSuccess) return 1;
    }
    g_comm_mode = on != 0;
    return 0;
}
int rs_ar_wait(int h) {
    if (h < 0 || h >= COMM_EV_N) return 1;
    return cudaStreamWaitEvent(cur_stream(), g_comm_ev[h], 0) == cudaSuccess ? 0 : 1;
}
int rs_allreduce_bf16t(void* p, int64_t numel) {
    if (!rdma_arn_on()) return 1;
    if (g_comm_mode) { const int r = on_comm([&](cudaStream_t s) { return glm53_rdma_arn_big_bf16_cuda(static_cast<float*>(p), numel, s); }, true); return r == 0 ? 0 : 2; }
    return glm53_rdma_arn_big_bf16_cuda(static_cast<float*>(p), numel, cur_stream());
}
int rs_allreduce_bf16t_async(void* p, int64_t numel) {
    if (!rdma_arn_on() || !g_comm_mode) return -1;
    return on_comm([&](cudaStream_t s) { return glm53_rdma_arn_big_bf16_cuda(static_cast<float*>(p), numel, s); }, false);
}
static int sp_rs(const void* in, void* out, int64_t blk_f, int64_t n_valid, int async, bool b16) {
    if (!rdma_arn_on()) return -1;
    auto f = [&](cudaStream_t s) { return b16 ? glm53_rdma_arn_rows_bf16r_b16_cuda(in, out, blk_f, n_valid, s)
                                              : glm53_rdma_arn_rows_bf16r_cuda(static_cast<const float*>(in), out, blk_f, n_valid, s); };
    if (g_comm_mode) { const int r = on_comm(f, !async); return async ? r : (r == 0 ? 0 : -2); }
    if (async) return -1;
    return f(cur_stream()) == 0 ? 0 : -2;
}
int rs_sp_reduce_scatter(const void* in, void* out, int64_t blk_f, int64_t n_valid, int async) { return sp_rs(in, out, blk_f, n_valid, async, false); }
int rs_sp_reduce_scatter_b16(const void* in, void* out, int64_t blk_f, int64_t n_valid, int async) { return sp_rs(in, out, blk_f, n_valid, async, true); }
int rs_sp_reduce_scatter_comb(const void* pout, int pair_b16, const int* pairmap, const float* add, int topk, int hcols, void* out, int64_t blk_f, int64_t n_valid, int async) {
    if (!rdma_arn_on()) return -1;
    auto f = [&](cudaStream_t s) { return glm53_rdma_arn_rows_bf16r_comb_cuda(pout, pair_b16, pairmap, add, topk, hcols, out, blk_f, n_valid, s); };
    if (g_comm_mode) { const int r = on_comm(f, !async); return async ? r : (r == 0 ? 0 : -2); }
    if (async) return -1;
    return f(cur_stream()) == 0 ? 0 : -2;
}
int rs_reduce_scatter_comm_async(void* in, void* out, int64_t numel_out) {
    if (!rdma_arn_on() || !g_comm_mode || (numel_out * 4) % 16) return -1;
    return on_comm([&](cudaStream_t s) { return glm53_rdma_arn_rows_cuda(in, out, numel_out * 4, 0, s); }, false);
}
int rs_ds41_ag_fields(const void* x, void* out, int64_t m, const void* s, void* scales, int64_t n, int group) {
    if (!rdma_arn_on() || !g_comm_mode) return -1;
    return on_comm([&](cudaStream_t stream) {
        return ds41_arn_fields_cuda(x, out, m, s, scales, n, group, stream);
    }, false);
}
int rs_sp_all_gather(const void* in, void* out, int64_t bytes, int async) {
    if (!rdma_arn_on() || bytes % 16) return -1;
    auto f = [&](cudaStream_t s) { return glm53_rdma_arn_rows_cuda(in, out, bytes, 1, s); };
    if (g_comm_mode) { const int r = on_comm(f, !async); return async ? r : (r == 0 ? 0 : -2); }
    if (async) return -1;
    return f(cur_stream()) == 0 ? 0 : -2;
}
// Synchronous at the stream boundary, like rs_sp_all_gather(..., 0).
// The launch wrapper consumes the CPU lengths before returning.
int rs_ds41_ced_stream(const void* runs, int nr, int world, int rows, void* h, void* mix, void* cnt) {
    if (!rdma_arn_on()) return -1;
    auto f = [&](cudaStream_t s) { return ds41_arn_ced_stream_cuda(runs, nr, world, rows, h, mix, cnt, s); };
    if (g_comm_mode) return on_comm(f, true);
    return f(cur_stream()) == 0 ? 0 : -2;
}
int rs_ds41_ced_gather(const void* in, void* out, const long long* bytes, int world) {
    if (!rdma_arn_on()) return -1;
    auto f = [&](cudaStream_t s) { return ds41_arn_ced_cuda(in, out, bytes, world, s); };
    if (g_comm_mode) return on_comm(f, true);
    return f(cur_stream()) == 0 ? 0 : -2;
}
int rs_sp_alltoall(const void* in, void* out, int64_t bytes, int async) {
    if (!rdma_arn_on() || bytes % 16) return -1;
    auto f = [&](cudaStream_t s) { return glm53_rdma_arn_rows_cuda(in, out, bytes, 2, s); };
    if (g_comm_mode) { const int r = on_comm(f, !async); return async ? r : (r == 0 ? 0 : -2); }
    if (async) return -1;
    return f(cur_stream()) == 0 ? 0 : -2;
}
int rs_allreduce_b16(const void* in, void* out, int64_t numel) {
    if (!rdma_arn_on()) return 1;
    if (g_comm_mode) { const int r = on_comm([&](cudaStream_t s) { return glm53_rdma_arn_b16_cuda(in, out, numel, s); }, true); return r == 0 ? 0 : 1; }
    return glm53_rdma_arn_b16_cuda(in, out, numel, cur_stream()) == 0 ? 0 : 1;
}
int rs_allreduce(void* p, int64_t numel, int dtype) {
    if (rdma_arn_on() && dtype == 2) {
        const int64_t maxn = (int64_t)(glm53_rdma_arn_max_bytes() / 4);
        if (g_comm_mode) {
            const int r = on_comm([&](cudaStream_t s) {
                return numel > maxn ? glm53_rdma_arn_big_cuda(static_cast<float*>(p), numel, s)
                                    : glm53_rdma_arn_cuda(static_cast<float*>(p), numel, s);
            }, true);
            return r == 0 ? 0 : 2;
        }
        if (numel > maxn) return glm53_rdma_arn_big_cuda(static_cast<float*>(p), numel, cur_stream());
        return glm53_rdma_arn_cuda(static_cast<float*>(p), numel, cur_stream());
    }
    if (!g_nccl.comm) { fprintf(stderr, "[shim] allreduce needs NCCL (off)\n"); return 1; }
    return g_nccl.pAllReduce(p, p, (size_t)numel, to_nccl_dtype(dtype), ncclSum, g_nccl.comm, cur_stream()) == ncclSuccess ? 0 : 1;
}
int rs_ar_materialize(float* p, int64_t numel, int round_half) {
    if (!g_rdma_arn_ready) return 1;
    if (g_comm_mode) return on_comm([&](cudaStream_t s) { return glm53_rdma_arn_materialize_cuda(p, numel, round_half, s); }, true) == 0 ? 0 : 2;
    return glm53_rdma_arn_materialize_cuda(p, numel, round_half, cur_stream());
}
int rs_allreduce_send(void* p, int64_t numel) {
    if (g_comm_mode || !rdma_arn_on()) return 1;
    if ((size_t)numel * 4 > glm53_rdma_arn_max_bytes()) return 1;
    return glm53_rdma_arn_send_cuda(static_cast<float*>(p), numel, cur_stream()) == 0 ? 0 : 2;
}
int rs_reduce_scatter(void* in, void* out, int64_t numel_out, int dtype) {
    if (rdma_arn_on() && dtype == 2 && (numel_out * 4) % 16 == 0) {
        if (g_comm_mode) return on_comm([&](cudaStream_t s) { return glm53_rdma_arn_rows_cuda(in, out, numel_out * 4, 0, s); }, true) == 0 ? 0 : 1;
        return glm53_rdma_arn_rows_cuda(in, out, numel_out * 4, 0, cur_stream());
    }
    if (!g_nccl.comm) { fprintf(stderr, "[shim] reduce_scatter needs NCCL (off)\n"); return 1; }
    return g_nccl.pReduceScatter(in, out, (size_t)numel_out, to_nccl_dtype(dtype), ncclSum, g_nccl.comm, cur_stream()) == ncclSuccess ? 0 : 1;
}
int rs_reduce_scatter_async(void* in, void* out, int64_t numel_out, int dtype) {
    if (!g_nccl.comm) return -1;
    if (comm_init()) return -1;
    return on_comm([&](cudaStream_t s) {
        return g_nccl.pReduceScatter(in, out, (size_t)numel_out, to_nccl_dtype(dtype), ncclSum, g_nccl.comm, s) == ncclSuccess ? 0 : 1;
    }, false);
}
int rs_all_gather_async(void* in, void* out, int64_t numel_in, int dtype) {
    if (!g_nccl.comm) return -1;
    if (comm_init()) return -1;
    return on_comm([&](cudaStream_t s) {
        return g_nccl.pAllGather(in, out, (size_t)numel_in, to_nccl_dtype(dtype), g_nccl.comm, s) == ncclSuccess ? 0 : 1;
    }, false);
}
int rs_work_wait(int h) { return rs_ar_wait(h); }
int rs_all_gather(void* in, void* out, int64_t numel_in, int dtype) {
    const int64_t esize = dtype == 2 ? 4 : (dtype == 3 ? 8 : 2);
    if (rdma_arn_on() && (numel_in * esize) % 16 == 0) {
        if (g_comm_mode) return on_comm([&](cudaStream_t s) { return glm53_rdma_arn_rows_cuda(in, out, numel_in * esize, 1, s); }, true) == 0 ? 0 : 1;
        return glm53_rdma_arn_rows_cuda(in, out, numel_in * esize, 1, cur_stream());
    }
    if (!g_nccl.comm) { fprintf(stderr, "[shim] all_gather needs NCCL (off)\n"); return 1; }
    return g_nccl.pAllGather(in, out, (size_t)numel_in, to_nccl_dtype(dtype), g_nccl.comm, cur_stream()) == ncclSuccess ? 0 : 1;
}
} // extern "C"
