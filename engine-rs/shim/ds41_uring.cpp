// Zero-dependency Linux io_uring O_DIRECT backend for DS4.1 cold-expert streaming.
// Uses raw io_uring syscalls + fixed file registration to submit/reap multi-piece NVMe reads
// with minimal syscalls and zero worker-thread condvar wake-up latency.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif
#ifndef IORING_SETUP_COOP_TASKRUN
#define IORING_SETUP_COOP_TASKRUN (1U << 8)
#endif

namespace {

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    int r = -1;
    for (int tries = 0; tries < 128; ++tries) {
        r = (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
        if (r >= 0 || errno != EINTR) break;
    }
    return r;
}
static inline int sys_io_uring_register(int fd, unsigned opcode, void* arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static constexpr uint64_t CANCEL_UD_BIT = (1ULL << 63);

struct TagTrack {
    uint64_t key = 0;
    uint8_t* buf = nullptr;
    int remaining = 0;
    bool canceled = false;
    uint32_t done_mask = 0;
};

struct Ds41Uring {
    int fd = -1;
    int rfd = -1;
    bool fixed_file = false;
    bool fixed_bufs = false;
    bool defer_taskrun = false;
    int fixed_buf_count = 0;
    size_t stride = 0;
    size_t piece = 0;
    int n_pieces = 0;

    void* sq_ptr = nullptr;
    size_t sq_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_arr = nullptr;
    uint32_t sq_entries = 0;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    uint32_t pending_sq = 0;
    int in_flight_sqes = 0;
    uint32_t max_tag_seen = 0;
    std::vector<TagTrack> tags;

    int flush_sq() {
        if (pending_sq == 0) return 0;
        int r = sys_io_uring_enter(rfd, pending_sq, 0, 0);
        if (r < 0) return -errno;
        pending_sq -= (uint32_t)r;
        return r;
    }

    struct io_uring_sqe* acquire_sqe() {
        while (true) {
            uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            uint32_t tail = *sq_tail;
            if ((tail - head) < sq_entries) {
                uint32_t idx = tail & *sq_mask;
                return &sqes[idx];
            }
            flush_sq();
        }
    }

    void commit_sqe() {
        uint32_t tail = *sq_tail;
        uint32_t idx = tail & *sq_mask;
        sq_arr[idx] = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        pending_sq++;
        in_flight_sqes++;
    }

    int min_active_remaining() const {
        int best = 0;
        uint32_t lim = max_tag_seen < tags.size() ? max_tag_seen : (uint32_t)tags.size();
        for (uint32_t i = 0; i < lim; ++i) {
            int rem = tags[i].remaining;
            if (rem > 0 && (best == 0 || rem < best)) {
                best = rem;
                if (best == 1) break;
            }
        }
        return best > 0 ? best : 1;
    }

    int drain_cq(uint32_t* out_tags, int max_out) {
        int out_n = 0;
        uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
        uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        uint32_t mask = *cq_mask;
        while (h != t && out_n < max_out) {
            struct io_uring_cqe* cqe = &cqes[h & mask];
            uint64_t ud = cqe->user_data;
            int res = cqe->res;
            h++;
            in_flight_sqes--;
            if (ud & CANCEL_UD_BIT) {
                continue;
            }
            uint32_t tag = (uint32_t)(ud >> 16);
            int pc = (int)(ud & 0xFFFFu);
            if (tag < tags.size()) {
                TagTrack& tr = tags[tag];
                if (pc >= 0 && pc < 32) {
                    tr.done_mask |= (1u << pc);
                }
                if (!tr.canceled) {
                    size_t off = (size_t)pc * piece;
                    size_t expect = (stride - off < piece) ? (stride - off) : piece;
                    if (res != (int)expect) {
                        // Fallback synchronous pread for any partial/retry read so data is always 100% intact
                        size_t done = (res > 0) ? (size_t)res : 0;
                        uint64_t foff = tr.key * (uint64_t)stride + (uint64_t)off;
                        while (done < expect) {
                            ssize_t n = pread(fd, tr.buf + off + done, expect - done, (off_t)(foff + done));
                            if (n <= 0) {
                                fprintf(stderr, "[ds41-uring] fatal pread fallback key=%llu pc=%d err=%d\n",
                                        (unsigned long long)tr.key, pc, errno);
                                abort();
                            }
                            done += (size_t)n;
                        }
                    }
                }
                tr.remaining--;
                if (tr.remaining == 0) {
                    out_tags[out_n++] = tag;
                }
            }
        }
        __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        return out_n;
    }

    int submit_expert(uint64_t key, void* buf, uint32_t tag) {
        if (tag >= tags.size()) tags.resize((size_t)tag + 16);
        if (tag + 1 > max_tag_seen) max_tag_seen = tag + 1;
        tags[tag] = TagTrack{key, (uint8_t*)buf, n_pieces, false, 0};
        for (int pc = 0; pc < n_pieces; ++pc) {
            struct io_uring_sqe* sqe = acquire_sqe();
            size_t off = (size_t)pc * piece;
            size_t len = (stride - off < piece) ? (stride - off) : piece;
            memset(sqe, 0, sizeof(*sqe));
            if (fixed_bufs && (int)tag < fixed_buf_count) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = (uint16_t)tag;
            } else {
                sqe->opcode = IORING_OP_READ;
            }
            sqe->fd = fixed_file ? 0 : fd;
            sqe->flags = fixed_file ? IOSQE_FIXED_FILE : 0;
            sqe->off = key * (uint64_t)stride + (uint64_t)off;
            sqe->addr = (uint64_t)((uint8_t*)buf + off);
            sqe->len = (uint32_t)len;
            sqe->user_data = ((uint64_t)tag << 16) | (uint64_t)pc;
            commit_sqe();
        }
        return 0;
    }

    int cancel_tag(uint32_t tag) {
        if (tag >= tags.size()) return 0;
        TagTrack& tr = tags[tag];
        if (tr.remaining <= 0 || tr.canceled) return 0;
        tr.canceled = true;
        int sent = 0;
        for (int pc = 0; pc < n_pieces; ++pc) {
            if (pc < 32 && (tr.done_mask & (1u << pc))) continue;
            struct io_uring_sqe* sqe = acquire_sqe();
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_ASYNC_CANCEL;
            sqe->addr = ((uint64_t)tag << 16) | (uint64_t)pc;
            sqe->user_data = CANCEL_UD_BIT;
            commit_sqe();
            sent++;
        }
        return sent;
    }
};

} // namespace

extern "C" {

void* ds41_uring_open(const char* path, size_t stride_bytes, size_t piece_bytes, int sq_entries) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return nullptr;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    p.flags = IORING_SETUP_CQSIZE | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    p.cq_entries = (uint32_t)(sq_entries * 2);
    int rfd = sys_io_uring_setup((unsigned)sq_entries, &p);
    if (rfd < 0) {
        memset(&p, 0, sizeof(p));
        p.flags = IORING_SETUP_CQSIZE | IORING_SETUP_COOP_TASKRUN;
        p.cq_entries = (uint32_t)(sq_entries * 2);
        rfd = sys_io_uring_setup((unsigned)sq_entries, &p);
    }
    if (rfd < 0) {
        memset(&p, 0, sizeof(p));
        p.flags = IORING_SETUP_CQSIZE;
        p.cq_entries = (uint32_t)(sq_entries * 2);
        rfd = sys_io_uring_setup((unsigned)sq_entries, &p);
    }
    if (rfd < 0) {
        memset(&p, 0, sizeof(p));
        rfd = sys_io_uring_setup((unsigned)sq_entries, &p);
    }
    if (rfd < 0) {
        close(fd);
        return nullptr;
    }
    int files[1] = { fd };
    bool fixed = (sys_io_uring_register(rfd, IORING_REGISTER_FILES, files, 1) == 0);

    size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    void* sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    void* cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
    void* sqes = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
    if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) {
        if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
        if (sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        close(rfd);
        close(fd);
        return nullptr;
    }
    auto* u = new Ds41Uring();
    u->fd = fd;
    u->rfd = rfd;
    u->fixed_file = fixed;
    u->defer_taskrun = (p.flags & IORING_SETUP_DEFER_TASKRUN) != 0;
    u->stride = stride_bytes;
    u->piece = piece_bytes;
    u->n_pieces = (int)((stride_bytes + piece_bytes - 1) / piece_bytes);
    u->sq_ptr = sq_ptr;
    u->sq_sz = sq_sz;
    u->cq_ptr = cq_ptr;
    u->cq_sz = cq_sz;
    u->sqes = (struct io_uring_sqe*)sqes;
    u->sqes_sz = sqes_sz;
    u->sq_head = (uint32_t*)((char*)sq_ptr + p.sq_off.head);
    u->sq_tail = (uint32_t*)((char*)sq_ptr + p.sq_off.tail);
    u->sq_mask = (uint32_t*)((char*)sq_ptr + p.sq_off.ring_mask);
    u->sq_arr = (uint32_t*)((char*)sq_ptr + p.sq_off.array);
    u->sq_entries = p.sq_entries;
    u->cq_head = (uint32_t*)((char*)cq_ptr + p.cq_off.head);
    u->cq_tail = (uint32_t*)((char*)cq_ptr + p.cq_off.tail);
    u->cq_mask = (uint32_t*)((char*)cq_ptr + p.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe*)((char*)cq_ptr + p.cq_off.cqes);
    u->tags.resize(256);
    return (void*)u;
}

int ds41_uring_register_bufs(void* ctx, void* const* ptrs, int n, size_t len) {
    if (!ctx || !ptrs || n <= 0 || len == 0) return -1;
    auto* u = static_cast<Ds41Uring*>(ctx);
    if (std::getenv("DS41_EXPERT_URING_FIXED") && std::getenv("DS41_EXPERT_URING_FIXED")[0] == '0') return 0;
    std::vector<struct iovec> iovs((size_t)n);
    for (int i = 0; i < n; ++i) {
        iovs[(size_t)i].iov_base = ptrs[i];
        iovs[(size_t)i].iov_len = len;
    }
    int r = sys_io_uring_register(u->rfd, IORING_REGISTER_BUFFERS, iovs.data(), (unsigned)n);
    if (r == 0) {
        u->fixed_bufs = true;
        u->fixed_buf_count = n;
        return 1;
    }
    return 0;
}

int ds41_uring_submit_expert(void* ctx, uint64_t key, void* buf, uint32_t tag) {
    return static_cast<Ds41Uring*>(ctx)->submit_expert(key, buf, tag);
}

int ds41_uring_cancel_tag(void* ctx, uint32_t tag) {
    if (!ctx) return 0;
    return static_cast<Ds41Uring*>(ctx)->cancel_tag(tag);
}

int ds41_uring_flush(void* ctx) {
    return static_cast<Ds41Uring*>(ctx)->flush_sq();
}

int ds41_uring_poll(void* ctx, uint32_t* out_tags, int max_out, int wait_min_cqe) {
    auto* u = static_cast<Ds41Uring*>(ctx);
    if (u->defer_taskrun && wait_min_cqe <= 0 && (u->in_flight_sqes > 0 || u->pending_sq > 0)) {
        uint32_t to_sub = u->pending_sq;
        int r = sys_io_uring_enter(u->rfd, to_sub, 0, IORING_ENTER_GETEVENTS);
        if (r > 0 && to_sub > 0) {
            u->pending_sq = (uint32_t)r >= u->pending_sq ? 0 : (u->pending_sq - (uint32_t)r);
        }
    }
    int n = u->drain_cq(out_tags, max_out);
    if (n > 0 || wait_min_cqe <= 0 || u->in_flight_sqes <= 0) {
        if (u->pending_sq > 0) u->flush_sq();
        return n;
    }
    // Sleep until at least one complete expert finishes (avoiding waking on every single 1 MiB piece CQE).
    while (n == 0 && u->in_flight_sqes > 0) {
        int want = u->min_active_remaining();
        if (wait_min_cqe > want) want = wait_min_cqe;
        int mw = want < u->in_flight_sqes ? want : u->in_flight_sqes;
        uint32_t to_sub = u->pending_sq;
        int r = sys_io_uring_enter(u->rfd, to_sub, (unsigned)mw, IORING_ENTER_GETEVENTS);
        if (r > 0 && to_sub > 0) {
            u->pending_sq = (uint32_t)r >= u->pending_sq ? 0 : (u->pending_sq - (uint32_t)r);
        }
        n = u->drain_cq(out_tags, max_out);
        if (r < 0 && n == 0) break;
    }
    return n;
}

int ds41_uring_in_flight(void* ctx) {
    return static_cast<Ds41Uring*>(ctx)->in_flight_sqes;
}

void ds41_uring_close(void* ctx) {
    if (!ctx) return;
    auto* u = static_cast<Ds41Uring*>(ctx);
    // Drain any in-flight reads cleanly before freeing buffers
    uint32_t tmp[64];
    while (u->in_flight_sqes > 0) {
        ds41_uring_poll(ctx, tmp, 64, 1);
    }
    if (u->sq_ptr) munmap(u->sq_ptr, u->sq_sz);
    if (u->cq_ptr) munmap(u->cq_ptr, u->cq_sz);
    if (u->sqes) munmap(u->sqes, u->sqes_sz);
    if (u->rfd >= 0) close(u->rfd);
    if (u->fd >= 0) close(u->fd);
    delete u;
}

// ============================================================================
// Persistent multi-worker io_uring O_DIRECT batch gather for Engram tables.
// Replaces spawning 256 OS threads + 64 MiB aligned alloc/free per prefill layer
// with 4 persistent workers (total ~9 MiB fixed buffers, QD=512, zero spawns).
// ============================================================================
struct EngramItemC {
    uint64_t addr;
    uint64_t dst;
    uint32_t len;
    uint32_t scale;
};

struct EngramRunC {
    uint64_t p0;
    uint32_t np;
    uint32_t lo;
    uint32_t hi;
};

namespace {

constexpr size_t ENG_PAGE = 4096;
constexpr size_t ENG_SLOT_PAGES = 4;                  // 16 KiB covers >99.5% of random n-gram runs
constexpr size_t ENG_SLOT_BYTES = ENG_SLOT_PAGES * ENG_PAGE;
constexpr size_t ENG_FALLBACK_BYTES = 64 * ENG_PAGE;  // 256 KiB fallback for rare long merged runs

struct EngramJob {
    int fd = -1;
    const EngramRunC* runs = nullptr;
    size_t n_runs = 0;
    const EngramItemC* items = nullptr;
    uint8_t* wbuf = nullptr;
    uint8_t* sbuf = nullptr;
    std::atomic<size_t> next_run{0};
    std::atomic<int> err{0};
};

struct EngramWorker {
    int qd = 128;
    int rfd = -1;
    bool fixed_bufs = false;
    bool defer_taskrun = false;
    bool broken = false;
    void* sq_ptr = nullptr; size_t sq_sz = 0;
    void* cq_ptr = nullptr; size_t cq_sz = 0;
    struct io_uring_sqe* sqes = nullptr; size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr; uint32_t* sq_tail = nullptr; uint32_t* sq_mask = nullptr; uint32_t* sq_arr = nullptr;
    uint32_t sq_entries = 0;
    uint32_t* cq_head = nullptr; uint32_t* cq_tail = nullptr; uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    uint8_t* slab = nullptr;
    uint8_t* big_buf = nullptr;
    std::vector<uint32_t> free_slots;
    std::vector<size_t> slot_run;

    void cleanup() {
        if (sq_ptr && sq_ptr != MAP_FAILED) { munmap(sq_ptr, sq_sz); sq_ptr = nullptr; }
        if (cq_ptr && cq_ptr != MAP_FAILED) { munmap(cq_ptr, cq_sz); cq_ptr = nullptr; }
        if (sqes && sqes != MAP_FAILED) { munmap(sqes, sqes_sz); sqes = nullptr; }
        if (rfd >= 0) { close(rfd); rfd = -1; }
        if (slab) { free(slab); slab = nullptr; }
        if (big_buf) { free(big_buf); big_buf = nullptr; }
        fixed_bufs = false;
    }

    ~EngramWorker() {
        // Never unmap/free user buffers if the ring broke with unconfirmed in-flight kernel DMA.
        if (!broken) cleanup();
    }

    bool init_on_thread(int qd_req) {
        qd = qd_req < 16 ? 16 : (qd_req > 256 ? 256 : qd_req);
        // Round up to power of 2
        int sqe_n = 16;
        while (sqe_n < qd) sqe_n <<= 1;
        qd = sqe_n;
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        p.flags = IORING_SETUP_CQSIZE | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        p.cq_entries = (uint32_t)(sqe_n * 2);
        rfd = sys_io_uring_setup((unsigned)sqe_n, &p);
        if (rfd < 0) {
            memset(&p, 0, sizeof(p));
            p.flags = IORING_SETUP_CQSIZE | IORING_SETUP_COOP_TASKRUN;
            p.cq_entries = (uint32_t)(sqe_n * 2);
            rfd = sys_io_uring_setup((unsigned)sqe_n, &p);
        }
        if (rfd < 0) {
            memset(&p, 0, sizeof(p));
            rfd = sys_io_uring_setup((unsigned)sqe_n, &p);
        }
        if (rfd < 0) return false;
        defer_taskrun = (p.flags & IORING_SETUP_DEFER_TASKRUN) != 0;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
        cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        sqes = (struct io_uring_sqe*)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
        if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) return false;
        sq_head = (uint32_t*)((char*)sq_ptr + p.sq_off.head);
        sq_tail = (uint32_t*)((char*)sq_ptr + p.sq_off.tail);
        sq_mask = (uint32_t*)((char*)sq_ptr + p.sq_off.ring_mask);
        sq_arr = (uint32_t*)((char*)sq_ptr + p.sq_off.array);
        sq_entries = p.sq_entries;
        cq_head = (uint32_t*)((char*)cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t*)((char*)cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t*)((char*)cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*)((char*)cq_ptr + p.cq_off.cqes);

        if (posix_memalign((void**)&slab, ENG_PAGE, (size_t)qd * ENG_SLOT_BYTES) != 0) return false;
        if (posix_memalign((void**)&big_buf, ENG_PAGE, ENG_FALLBACK_BYTES) != 0) return false;
        memset(slab, 0, (size_t)qd * ENG_SLOT_BYTES);
        std::vector<struct iovec> iovs((size_t)qd);
        for (int i = 0; i < qd; ++i) {
            iovs[(size_t)i].iov_base = slab + (size_t)i * ENG_SLOT_BYTES;
            iovs[(size_t)i].iov_len = ENG_SLOT_BYTES;
        }
        fixed_bufs = (sys_io_uring_register(rfd, IORING_REGISTER_BUFFERS, iovs.data(), (unsigned)qd) == 0);
        free_slots.resize((size_t)qd);
        slot_run.assign((size_t)qd, 0);
        for (int i = 0; i < qd; ++i) free_slots[(size_t)i] = (uint32_t)(qd - 1 - i);
        return true;
    }

    static inline bool run_items_covered(const EngramJob& job, const EngramRunC& run, size_t got) {
        const uint64_t base = run.p0 * ENG_PAGE;
        for (uint32_t j = run.lo; j < run.hi; ++j) {
            const EngramItemC& it = job.items[j];
            if (it.addr < base) return false;
            const uint64_t end = (it.addr - base) + (uint64_t)it.len;
            if (end > (uint64_t)got) return false;
        }
        return true;
    }

    static inline void copy_run_items(const EngramJob& job, const EngramRunC& run, const uint8_t* src) {
        const uint64_t base = run.p0 * ENG_PAGE;
        for (uint32_t j = run.lo; j < run.hi; ++j) {
            const EngramItemC& it = job.items[j];
            const size_t a = (size_t)(it.addr - base);
            uint8_t* dst = (it.scale ? job.sbuf : job.wbuf) + it.dst;
            memcpy(dst, src + a, (size_t)it.len);
        }
    }

    static inline ssize_t pread_full(int fd, uint8_t* dst, size_t expect, uint64_t foff) {
        size_t got = 0;
        int eintr_tries = 0;
        while (got < expect) {
            ssize_t m = pread(fd, dst + got, expect - got, (off_t)(foff + got));
            if (m < 0 && errno == EINTR) {
                if (++eintr_tries > 128) return -1;
                continue;
            }
            if (m < 0) return -1;
            if (m == 0) break;  // genuine EOF on partial tail page
            got += (size_t)m;
            // Under O_DIRECT, a short read that isn't 4K-aligned can only happen at EOF; do not issue an unaligned retry.
            if ((got & (ENG_PAGE - 1)) != 0) break;
        }
        return (ssize_t)got;
    }

    void run_job(EngramJob& job, std::atomic<bool>& pool_disabled) {
        if (broken || pool_disabled.load(std::memory_order_acquire)) {
            job.err.store(-EIO, std::memory_order_relaxed);
            return;
        }
        uint32_t pending_sq = 0;
        int in_flight = 0;
        bool done_claiming = false;
        int zero_prog = 0;

        auto drain_cq = [&]() -> int {
            uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            uint32_t mask = *cq_mask;
            int reaped = 0;
            while (h != t) {
                struct io_uring_cqe* cqe = &cqes[h & mask];
                uint32_t slot = (uint32_t)cqe->user_data;
                int res = cqe->res;
                h++;
                in_flight--;
                reaped++;
                size_t k = slot_run[slot];
                const EngramRunC& run = job.runs[k];
                uint8_t* buf = slab + (size_t)slot * ENG_SLOT_BYTES;
                size_t expect = (size_t)run.np * ENG_PAGE;
                bool ok = true;
                if (res != (int)expect) {
                    // Valid non-4K-aligned EOF tail page: if CQE already covered every requested item, no retry needed.
                    if (res > 0 && run_items_covered(job, run, (size_t)res)) {
                        ok = true;
                    } else {
                        // Retry from 4K-aligned offset 0 so O_DIRECT alignment requirements always hold.
                        ssize_t got = pread_full(job.fd, buf, expect, run.p0 * ENG_PAGE);
                        if (got < 0 || !run_items_covered(job, run, (size_t)got)) {
                            job.err.store(res < 0 ? res : -EIO, std::memory_order_relaxed);
                            ok = false;
                        }
                    }
                }
                if (ok) {
                    copy_run_items(job, run, buf);
                }
                free_slots.push_back(slot);
            }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
            return reaped;
        };

        auto reap = [&](int min_wait) -> bool {
            int retries = 0;
            while (pending_sq > 0 || (defer_taskrun && in_flight > 0) || min_wait > 0) {
                unsigned flags = (min_wait > 0 || defer_taskrun) ? IORING_ENTER_GETEVENTS : 0;
                int mw = min_wait > in_flight ? in_flight : min_wait;
                int r = sys_io_uring_enter(rfd, pending_sq, (unsigned)mw, flags);
                if (r >= 0) {
                    if (r > 0 && pending_sq > 0) {
                        pending_sq = (uint32_t)r >= pending_sq ? 0 : (pending_sq - (uint32_t)r);
                    }
                    break;
                }
                int e = errno;
                if ((e == EAGAIN || e == EBUSY) && ++retries <= 64) {
                    drain_cq();
                    std::this_thread::yield();
                    continue;
                }
                broken = true;
                pool_disabled.store(true, std::memory_order_release);
                job.err.store(-(e > 0 ? e : EIO), std::memory_order_relaxed);
                // Only release ring/buffers immediately when zero kernel I/O is in flight; otherwise quarantine until process exit.
                if (in_flight == 0) cleanup();
                return false;
            }
            int reaped = drain_cq();
            if (min_wait > 0 && reaped == 0) {
                if (++zero_prog > 1024) {
                    broken = true;
                    pool_disabled.store(true, std::memory_order_release);
                    job.err.store(-EIO, std::memory_order_relaxed);
                    if (in_flight == 0) cleanup();
                    return false;
                }
            } else {
                zero_prog = 0;
            }
            return true;
        };

        while (!done_claiming || in_flight > 0) {
            if (job.err.load(std::memory_order_relaxed) != 0) {
                done_claiming = true;
            }
            while (!done_claiming && !free_slots.empty() && pending_sq < sq_entries) {
                if (job.err.load(std::memory_order_relaxed) != 0) {
                    done_claiming = true;
                    break;
                }
                size_t k = job.next_run.fetch_add(1, std::memory_order_relaxed);
                if (k >= job.n_runs) {
                    done_claiming = true;
                    break;
                }
                const EngramRunC& run = job.runs[k];
                size_t bytes = (size_t)run.np * ENG_PAGE;
                if (run.np > ENG_SLOT_PAGES || bytes > ENG_SLOT_BYTES) {
                    if (bytes <= ENG_FALLBACK_BYTES) {
                        ssize_t got = pread_full(job.fd, big_buf, bytes, run.p0 * ENG_PAGE);
                        if (got < 0 || !run_items_covered(job, run, (size_t)got)) {
                            job.err.store(-EIO, std::memory_order_relaxed);
                        } else {
                            copy_run_items(job, run, big_buf);
                        }
                    } else {
                        uint8_t* tmp = nullptr;
                        if (posix_memalign((void**)&tmp, ENG_PAGE, bytes) == 0) {
                            ssize_t got = pread_full(job.fd, tmp, bytes, run.p0 * ENG_PAGE);
                            if (got < 0 || !run_items_covered(job, run, (size_t)got)) {
                                job.err.store(-EIO, std::memory_order_relaxed);
                            } else {
                                copy_run_items(job, run, tmp);
                            }
                            free(tmp);
                        } else {
                            job.err.store(-ENOMEM, std::memory_order_relaxed);
                        }
                    }
                    continue;
                }
                uint32_t slot = free_slots.back();
                free_slots.pop_back();
                slot_run[slot] = k;
                uint32_t tail = *sq_tail;
                uint32_t idx = tail & *sq_mask;
                struct io_uring_sqe* sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                if (fixed_bufs) {
                    sqe->opcode = IORING_OP_READ_FIXED;
                    sqe->buf_index = (uint16_t)slot;
                } else {
                    sqe->opcode = IORING_OP_READ;
                }
                sqe->fd = job.fd;
                sqe->off = run.p0 * ENG_PAGE;
                sqe->addr = (uint64_t)(slab + (size_t)slot * ENG_SLOT_BYTES);
                sqe->len = (uint32_t)bytes;
                sqe->user_data = (uint64_t)slot;
                sq_arr[idx] = idx;
                __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
                pending_sq++;
                in_flight++;
                if (pending_sq >= 32) {
                    if (!reap(0)) return;
                }
            }
            if (in_flight > 0) {
                int mw = (done_claiming || free_slots.empty()) ? (in_flight >= 16 ? 8 : 1) : 0;
                if (!reap(mw)) return;
            }
        }
    }
};

struct EngramUringPool {
    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    EngramJob* cur_job = nullptr;
    uint64_t epoch = 0;
    int active_workers = 0;
    int n_workers = 0;
    bool ok = false;
    std::atomic<bool> disabled{false};

    bool init(int nw, int qd) {
        n_workers = nw < 1 ? 1 : (nw > 16 ? 16 : nw);
        std::atomic<int> ready{0};
        std::atomic<int> failed{0};
        threads.reserve((size_t)n_workers);
        for (int i = 0; i < n_workers; ++i) {
            threads.emplace_back([this, qd, &ready, &failed]() {
                EngramWorker w;
                if (!w.init_on_thread(qd)) {
                    failed.fetch_add(1, std::memory_order_relaxed);
                    ready.fetch_add(1, std::memory_order_release);
                    return;
                }
                ready.fetch_add(1, std::memory_order_release);
                uint64_t seen = 0;
                while (true) {
                    EngramJob* job = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return epoch != seen; });
                        seen = epoch;
                        job = cur_job;
                    }
                    if (!job) break;
                    w.run_job(*job, disabled);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        active_workers--;
                        if (active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < n_workers) {
            usleep(100);
        }
        ok = (failed.load(std::memory_order_relaxed) == 0);
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_job = nullptr;
                epoch++;
            }
            cv_work.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
            threads.clear();
        }
        return ok;
    }

    int run(int fd, const EngramRunC* runs, size_t n_runs, const EngramItemC* items, uint8_t* wbuf, uint8_t* sbuf) {
        if (!ok || disabled.load(std::memory_order_acquire)) return -1;
        if (fd < 0) return -EBADF;
        std::lock_guard<std::mutex> call_lk(call_mu);
        EngramJob job;
        job.fd = fd;
        job.runs = runs;
        job.n_runs = n_runs;
        job.items = items;
        job.wbuf = wbuf;
        job.sbuf = sbuf;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_job = &job;
            active_workers = n_workers;
            epoch++;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
            cur_job = nullptr;
        }
        return job.err.load(std::memory_order_relaxed);
    }
};

EngramUringPool* get_engram_pool(int n_workers, int qd) {
    static std::mutex init_mu;
    static EngramUringPool* pool = nullptr;
    static bool tried = false;
    std::lock_guard<std::mutex> lk(init_mu);
    if (!tried) {
        tried = true;
        auto* p = new EngramUringPool();
        if (p->init(n_workers, qd)) {
            pool = p;
        } else {
            delete p;
        }
    }
    return pool;
}

} // namespace

int ds41_uring_engram_gather(
    int fd,
    const EngramRunC* runs, size_t n_runs,
    const EngramItemC* items,
    uint8_t* wbuf, uint8_t* sbuf,
    int n_workers, int qd_per_worker) {
    if (n_runs == 0) return 0;
    EngramUringPool* p = get_engram_pool(n_workers, qd_per_worker);
    if (!p) return -1;
    return p->run(fd, runs, n_runs, items, wbuf, sbuf);
}

} // extern "C"

// ============================================================================
// Single-issuer O_DIRECT io_uring 4 KiB / 8 KiB batch & 128 KiB contiguous
// pager for DS4.1 Paged-CKV (DS41_KV_PAGED=1), with pread/pwrite fallback.
// ============================================================================
extern "C" {
struct KvIoReq {
    int32_t  fd;        // < 0 => backing_fd; >= 0 => external O_DIRECT fd
    uint32_t io_len;    // 4096 or 8192 (4K-aligned, <= KV_SLOT_BYTES)
    uint64_t file_off;  // 4K-aligned file offset
    uint32_t slice_off; // byte offset inside io_len slot
    uint32_t copy_len;  // bytes to copy between slot+slice_off and buf
    uint8_t* buf;       // caller buffer (dst on read, src on write)
};
} // extern "C"

namespace {

constexpr size_t KV_PAGE = 4096;

struct Ds41KvUring {
    int backing_fd = -1, rfd = -1, qd = 256;
    size_t slot_bytes = 8192;
    bool ring_ok = false, fixed_bufs = false, defer_taskrun = false, broken = false;

    void *sq_ptr = nullptr, *cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_arr = nullptr, sq_entries = 0;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    uint8_t* slab = nullptr;
    std::vector<uint32_t> free_slots;
    std::vector<size_t> slot_req;

    void cleanup_ring() {
        if (sq_ptr && sq_ptr != MAP_FAILED) { munmap(sq_ptr, sq_sz); sq_ptr = nullptr; }
        if (cq_ptr && cq_ptr != MAP_FAILED) { munmap(cq_ptr, cq_sz); cq_ptr = nullptr; }
        if (sqes && sqes != MAP_FAILED) { munmap(sqes, sqes_sz); sqes = nullptr; }
        if (rfd >= 0) { close(rfd); rfd = -1; }
        ring_ok = fixed_bufs = false;
    }

    ~Ds41KvUring() {
        if (!broken) { cleanup_ring(); free(slab); }
        if (backing_fd >= 0) close(backing_fd);
    }

    bool init_ring(int qd_req, size_t slot_sz) {
        int q = qd_req < 16 ? 16 : (qd_req > 512 ? 512 : qd_req), sqe_n = 16;
        while (sqe_n < q) sqe_n <<= 1;
        qd = sqe_n;
        slot_bytes = (slot_sz < KV_PAGE ? KV_PAGE : ((slot_sz + KV_PAGE - 1) & ~(KV_PAGE - 1)));
        if (posix_memalign((void**)&slab, KV_PAGE, (size_t)qd * slot_bytes) != 0) return false;
        memset(slab, 0, (size_t)qd * slot_bytes);
        free_slots.resize((size_t)qd);
        slot_req.assign((size_t)qd, 0);
        for (int i = 0; i < qd; ++i) free_slots[(size_t)i] = (uint32_t)(qd - 1 - i);

        const uint32_t flag_tiers[4] = {
            IORING_SETUP_CQSIZE | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
            IORING_SETUP_CQSIZE | IORING_SETUP_COOP_TASKRUN,
            IORING_SETUP_CQSIZE,
            0,
        };
        struct io_uring_params p{};
        for (uint32_t fl : flag_tiers) {
            memset(&p, 0, sizeof(p));
            p.flags = fl;
            if (fl & IORING_SETUP_CQSIZE) p.cq_entries = (uint32_t)(sqe_n * 2);
            rfd = sys_io_uring_setup((unsigned)sqe_n, &p);
            if (rfd >= 0) break;
        }
        if (rfd < 0) return true; // Graceful pread/pwrite fallback using slab[0]

        defer_taskrun = (p.flags & IORING_SETUP_DEFER_TASKRUN) != 0;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
        cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        sqes = (struct io_uring_sqe*)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
        if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) { cleanup_ring(); return true; }
        sq_head = (uint32_t*)((char*)sq_ptr + p.sq_off.head);
        sq_tail = (uint32_t*)((char*)sq_ptr + p.sq_off.tail);
        sq_mask = (uint32_t*)((char*)sq_ptr + p.sq_off.ring_mask);
        sq_arr = (uint32_t*)((char*)sq_ptr + p.sq_off.array);
        sq_entries = p.sq_entries;
        cq_head = (uint32_t*)((char*)cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t*)((char*)cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t*)((char*)cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*)((char*)cq_ptr + p.cq_off.cqes);

        std::vector<struct iovec> iovs((size_t)qd);
        for (int i = 0; i < qd; ++i) iovs[(size_t)i] = { slab + (size_t)i * slot_bytes, slot_bytes };
        fixed_bufs = (sys_io_uring_register(rfd, IORING_REGISTER_BUFFERS, iovs.data(), (unsigned)qd) == 0);
        ring_ok = true;
        return true;
    }

    static inline ssize_t pread_exact(int fd, uint8_t* dst, size_t expect, uint64_t foff) {
        size_t got = 0;
        for (int tries = 0; got < expect; ) {
            ssize_t m = pread(fd, dst + got, expect - got, (off_t)(foff + got));
            if (m < 0 && errno == EINTR) { if (++tries > 128) return -1; continue; }
            if (m <= 0) return m < 0 ? -1 : (ssize_t)got;
            got += (size_t)m;
            if ((got & (KV_PAGE - 1)) != 0) break;
        }
        return (ssize_t)got;
    }

    static inline ssize_t pwrite_exact(int fd, const uint8_t* src, size_t expect, uint64_t foff) {
        size_t put = 0;
        for (int tries = 0; put < expect; ) {
            ssize_t m = pwrite(fd, src + put, expect - put, (off_t)(foff + put));
            if (m < 0 && errno == EINTR) { if (++tries > 128) return -1; continue; }
            if (m <= 0) return -1;
            put += (size_t)m;
        }
        return (ssize_t)put;
    }

    static inline void pack_write_buf(uint8_t* buf, const KvIoReq& r) {
        if (r.slice_off > 0) memset(buf, 0, r.slice_off);
        memcpy(buf + r.slice_off, r.buf, r.copy_len);
        size_t end = (size_t)r.slice_off + (size_t)r.copy_len;
        if (end < r.io_len) memset(buf + end, 0, r.io_len - end);
    }

    inline bool valid_req(const KvIoReq& r) const {
        int fd = r.fd < 0 ? backing_fd : r.fd;
        return fd >= 0 && r.io_len > 0 && r.io_len <= slot_bytes && (r.io_len & (KV_PAGE - 1)) == 0
            && (r.file_off & (KV_PAGE - 1)) == 0 && (size_t)r.slice_off + (size_t)r.copy_len <= (size_t)r.io_len;
    }

    int fallback_io(const KvIoReq* reqs, size_t n, bool is_write) {
        uint8_t* buf = slab;
        for (size_t i = 0; i < n; ++i) {
            const KvIoReq& r = reqs[i];
            if (!valid_req(r)) return -EINVAL;
            int fd = r.fd < 0 ? backing_fd : r.fd;
            if (is_write) {
                pack_write_buf(buf, r);
                if (pwrite_exact(fd, buf, r.io_len, r.file_off) != (ssize_t)r.io_len) return -(errno > 0 ? errno : EIO);
            } else {
                ssize_t got = pread_exact(fd, buf, r.io_len, r.file_off);
                if (got < 0 || (size_t)got < (size_t)r.slice_off + (size_t)r.copy_len) return -(errno > 0 ? errno : EIO);
                memcpy(r.buf, buf + r.slice_off, r.copy_len);
            }
        }
        return 0;
    }

    int run_batch(const KvIoReq* reqs, size_t n, bool is_write) {
        if (n == 0) return 0;
        if (!ring_ok || broken) return fallback_io(reqs, n, is_write);
        for (size_t i = 0; i < n; ++i) { if (!valid_req(reqs[i])) return -EINVAL; }

        size_t next = 0;
        uint32_t pending_sq = 0;
        int in_flight = 0, err = 0;
        const uint8_t op = fixed_bufs ? (is_write ? IORING_OP_WRITE_FIXED : IORING_OP_READ_FIXED)
                                      : (is_write ? IORING_OP_WRITE : IORING_OP_READ);
        auto drain_cq = [&]() {
            uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE), mask = *cq_mask;
            while (h != t) {
                struct io_uring_cqe* cqe = &cqes[h++ & mask];
                uint32_t sl = (uint32_t)cqe->user_data;
                int res = cqe->res;
                in_flight--;
                const KvIoReq& r = reqs[slot_req[sl]];
                uint8_t* buf = slab + (size_t)sl * slot_bytes;
                int fd = r.fd < 0 ? backing_fd : r.fd;
                if (is_write) {
                    if (res != (int)r.io_len && pwrite_exact(fd, buf, r.io_len, r.file_off) != (ssize_t)r.io_len && err == 0)
                        err = res < 0 ? res : -EIO;
                } else {
                    size_t need = (size_t)r.slice_off + (size_t)r.copy_len;
                    bool ok = (res == (int)r.io_len) || (res > 0 && (size_t)res >= need);
                    if (!ok) {
                        ssize_t got = pread_exact(fd, buf, r.io_len, r.file_off);
                        ok = (got >= 0 && (size_t)got >= need);
                        if (!ok && err == 0) err = res < 0 ? res : -EIO;
                    }
                    if (ok) memcpy(r.buf, buf + r.slice_off, r.copy_len);
                }
                free_slots.push_back(sl);
            }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        };

        while (next < n || in_flight > 0) {
            while (next < n && !free_slots.empty() && pending_sq < sq_entries) {
                uint32_t sl = free_slots.back(); free_slots.pop_back();
                slot_req[sl] = next;
                const KvIoReq& r = reqs[next++];
                uint8_t* buf = slab + (size_t)sl * slot_bytes;
                if (is_write) pack_write_buf(buf, r);
                uint32_t tail = *sq_tail, idx = tail & *sq_mask;
                struct io_uring_sqe* sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = op;
                sqe->buf_index = fixed_bufs ? (uint16_t)sl : 0;
                sqe->fd = r.fd < 0 ? backing_fd : r.fd;
                sqe->off = r.file_off;
                sqe->addr = (uint64_t)buf;
                sqe->len = r.io_len;
                sqe->user_data = (uint64_t)sl;
                sq_arr[idx] = idx;
                __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
                pending_sq++; in_flight++;
            }
            if (in_flight > 0) {
                int mw = (next >= n) ? in_flight : (free_slots.empty() ? (in_flight >= 16 ? 8 : 1) : 0);
                for (int retries = 0; pending_sq > 0 || (defer_taskrun && in_flight > 0) || mw > 0; ) {
                    unsigned flags = (mw > 0 || defer_taskrun) ? IORING_ENTER_GETEVENTS : 0;
                    int r = sys_io_uring_enter(rfd, pending_sq, (unsigned)(mw > in_flight ? in_flight : mw), flags);
                    if (r >= 0) {
                        if (r > 0 && pending_sq > 0) pending_sq = (uint32_t)r >= pending_sq ? 0 : (pending_sq - (uint32_t)r);
                        break;
                    }
                    int e = errno;
                    if ((e == EAGAIN || e == EBUSY) && ++retries <= 64) { drain_cq(); std::this_thread::yield(); continue; }
                    broken = true;
                    if (in_flight == 0) cleanup_ring();
                    if (err == 0) err = -(e > 0 ? e : EIO);
                    if (next < n) { int fb = fallback_io(reqs + next, n - next, is_write); if (err == 0) err = fb; }
                    return err;
                }
                drain_cq();
            }
        }
        return err;
    }
};

} // namespace

extern "C" {

void* ds41_kv_uring_open(const char* backing_path, int unlink_on_open, int qd, size_t slot_bytes) {
    int fd = -1;
    if (backing_path && backing_path[0] != '\0') {
        fd = open(backing_path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600);
        if (fd < 0 && errno == EINVAL) fd = open(backing_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return nullptr;
        if (unlink_on_open) unlink(backing_path);
    }
    auto* u = new Ds41KvUring();
    u->backing_fd = fd;
    if (!u->init_ring(qd, slot_bytes)) { delete u; return nullptr; }
    return (void*)u;
}

void* ds41_kv_uring_open_fd(int existing_fd, int qd, size_t slot_bytes) {
    int fd = existing_fd >= 0 ? dup(existing_fd) : -1;
    if (existing_fd >= 0 && fd < 0) return nullptr;
    auto* u = new Ds41KvUring();
    u->backing_fd = fd;
    if (!u->init_ring(qd, slot_bytes)) { delete u; return nullptr; }
    return (void*)u;
}

int ds41_kv_uring_backing_fd(void* ctx) { return ctx ? static_cast<Ds41KvUring*>(ctx)->backing_fd : -1; }
int ds41_kv_uring_using_uring(void* ctx) {
    if (!ctx) return 0;
    auto* u = static_cast<Ds41KvUring*>(ctx);
    return (u->ring_ok && !u->broken) ? 1 : 0;
}
int ds41_kv_uring_read_batch(void* ctx, const KvIoReq* reqs, size_t n) {
    return ctx ? static_cast<Ds41KvUring*>(ctx)->run_batch(reqs, n, false) : -EINVAL;
}
int ds41_kv_uring_write_batch(void* ctx, const KvIoReq* reqs, size_t n) {
    return ctx ? static_cast<Ds41KvUring*>(ctx)->run_batch(reqs, n, true) : -EINVAL;
}
void ds41_kv_uring_close(void* ctx) { delete static_cast<Ds41KvUring*>(ctx); }

} // extern "C"
