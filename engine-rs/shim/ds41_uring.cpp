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
#include <sys/stat.h>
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

// Every expert piece begins and ends on a 4 KiB boundary. Re-read
// a partial final page from its aligned start, never from a short tail.
// A permanently truncated file must fail instead of looping or publishing
// an incomplete slot. The worker pool and CQ fallback use the same reader.
static int read_expert_piece(int fd, uint8_t* dst, uint64_t offset, size_t len) {
    constexpr size_t align = 4096;
    size_t done = 0;
    unsigned interrupted = 0, stalled = 0;
    while (done < len) {
        const size_t left = len - done;
        const ssize_t n = pread(fd, dst + done, left, (off_t)(offset + done));
        if (n == (ssize_t)left) return 0;
        if (n < 0) {
            if (errno == EINTR && ++interrupted <= 128) continue;
            return -errno;
        }
        if (n == 0 || (size_t)n > left) return -EIO;
        const size_t advance = (size_t)n & ~(align - 1);
        if (!advance && ++stalled > 2) return -EIO;
        if (advance) stalled = 0;
        done += advance;
    }
    return 0;
}

struct TagTrack {
    uint64_t key = 0;
    uint8_t* buf = nullptr;
    int remaining = 0;
    bool canceled = false;
    uint64_t done_mask = 0;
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

    // io_uring_enter may accept a positive prefix of the SQ. Keep
    // submitting while progress is possible. A transient backpressure
    // result leaves the rest in pending_sq for the next poll.
    int flush_sq() {
        int submitted = 0;
        while (pending_sq) {
            const int r = sys_io_uring_enter(rfd, pending_sq, 0, 0);
            if (r == 0 || (r < 0 && (errno == EAGAIN || errno == EBUSY))) break;
            if (r < 0 || (uint32_t)r > pending_sq) {
                fprintf(stderr, "[ds41-uring] submit failed count=%d pending=%u err=%d\n",
                        r, pending_sq, r < 0 ? errno : EIO);
                abort();
            }
            submitted += r;
            pending_sq -= (uint32_t)r;
        }
        return submitted;
    }

    struct io_uring_sqe* acquire_sqe() {
        unsigned stalled = 0;
        while (true) {
            uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            uint32_t tail = *sq_tail;
            if ((tail - head) < sq_entries) {
                uint32_t idx = tail & *sq_mask;
                return &sqes[idx];
            }
            if (flush_sq() == 0) {
                if (++stalled > 128) {
                    fprintf(stderr, "[ds41-uring] no free SQ entry after retries\n");
                    abort();
                }
                // The bounded wait is only reached on an already full SQ.
                usleep(1000);
            } else {
                stalled = 0;
            }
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
            const bool cancel = (ud & CANCEL_UD_BIT) != 0;
            const uint32_t tag = (uint32_t)((ud & ~CANCEL_UD_BIT) >> 16);
            const int pc = (int)(ud & 0xFFFFu);
            if (tag >= tags.size() || pc >= n_pieces || tags[tag].remaining <= 0) {
                fprintf(stderr, "[ds41-uring] invalid completion tag=%u piece=%d\n", tag, pc);
                abort();
            }
            TagTrack& tr = tags[tag];
            if (!cancel && pc < 64) tr.done_mask |= (1ULL << pc);
            if (!cancel && !tr.canceled) {
                const size_t off = (size_t)pc * piece;
                const size_t expect = (stride - off < piece) ? (stride - off) : piece;
                if (res != (int)expect) {
                    // The original DMA has completed. Retry this whole
                    // piece, including any unaligned tail, at its origin.
                    const int rc = read_expert_piece(fd, tr.buf + off, tr.key * stride + off, expect);
                    if (rc != 0) {
                        fprintf(stderr, "[ds41-uring] fatal pread fallback key=%llu pc=%d err=%d\n",
                                (unsigned long long)tr.key, pc, -rc);
                        abort();
                    }
                }
            }
            // A tag may be reassigned only after both reads and cancel
            // commands using the old identity have retired, in either order.
            if (--tr.remaining == 0) out_tags[out_n++] = tag;
        }
        __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        return out_n;
    }

    int submit_expert(uint64_t key, void* buf, uint32_t tag, uint32_t fixed_index) {
        if (tag >= tags.size()) tags.resize((size_t)tag + 16);
        if (tag + 1 > max_tag_seen) max_tag_seen = tag + 1;
        if (tags[tag].remaining != 0) {
            fprintf(stderr, "[ds41-uring] resubmitted busy tag=%u\n", tag);
            abort();
        }
        tags[tag] = TagTrack{key, (uint8_t*)buf, n_pieces, false, 0};
        for (int pc = 0; pc < n_pieces; ++pc) {
            struct io_uring_sqe* sqe = acquire_sqe();
            size_t off = (size_t)pc * piece;
            size_t len = (stride - off < piece) ? (stride - off) : piece;
            memset(sqe, 0, sizeof(*sqe));
            if (fixed_bufs && fixed_index < (uint32_t)fixed_buf_count) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = (uint16_t)fixed_index;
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
            if (pc < 64 && (tr.done_mask & (1ULL << pc))) continue;
            struct io_uring_sqe* sqe = acquire_sqe();
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_ASYNC_CANCEL;
            sqe->addr = ((uint64_t)tag << 16) | (uint64_t)pc;
            sqe->user_data = CANCEL_UD_BIT | sqe->addr;
            tr.remaining++;
            commit_sqe();
            sent++;
        }
        return sent;
    }
};

} // namespace

extern "C" {

int ds41_read_expert_piece(int fd, void* dst, uint64_t offset, size_t len) {
    return read_expert_piece(fd, static_cast<uint8_t*>(dst), offset, len);
}

void* ds41_uring_open(const char* path, size_t stride_bytes, size_t piece_bytes, int sq_entries) {
    if (!piece_bytes || !stride_bytes || (stride_bytes - 1) / piece_bytes > 0xFFFFu) return nullptr;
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
    u->n_pieces = 1 + (int)((stride_bytes - 1) / piece_bytes);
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
    return static_cast<Ds41Uring*>(ctx)->submit_expert(key, buf, tag, tag);
}

// Keep CQ identity independent of buffer placement. Completion,
// cancellation and wait-min scans still operate over the small tag range.
int ds41_uring_submit_page(void* ctx, uint64_t key, void* buf, uint32_t tag, uint32_t fixed_index) {
    return static_cast<Ds41Uring*>(ctx)->submit_expert(key, buf, tag, fixed_index);
}

int ds41_uring_cancel_tag(void* ctx, uint32_t tag) {
    if (!ctx) return 0;
    return static_cast<Ds41Uring*>(ctx)->cancel_tag(tag);
}

int ds41_uring_flush(void* ctx) {
    return static_cast<Ds41Uring*>(ctx)->flush_sq();
}

// A caller may overlap the consumer of a byte prefix with the last few
// reads. A partial tag stays in flight, owned by this ring, until the
// ordinary completion is returned. Never report a canceled or recycled
// tag. drain_cq has finished all synchronous short-read repairs before
// any prefix is observable. The ring and its tag vector have one owner.
static int poll_experts(void* ctx, uint32_t* out_tags, int max_out, int wait_min_cqe,
                        const TagTrack* prefix = nullptr, uint64_t mask = 0, int* early = nullptr) {
    auto* u = static_cast<Ds41Uring*>(ctx);
    auto enter = [&](unsigned minimum) {
        const unsigned pending = u->pending_sq;
        int n = sys_io_uring_enter(u->rfd, pending, minimum, IORING_ENTER_GETEVENTS);
        if (n >= 0 && (unsigned)n <= pending) {
            u->pending_sq -= (unsigned)n;
            return n;
        }
        if (n < 0 && (errno == EAGAIN || errno == EBUSY)) return -1;
        fprintf(stderr, "[ds41-uring] poll failed count=%d pending=%u err=%d\n",
                n, pending, n < 0 ? errno : EIO);
        abort();
    };
    if (u->defer_taskrun && wait_min_cqe <= 0 && u->in_flight_sqes > 0) enter(0);
    int n = u->drain_cq(out_tags, max_out);
    auto prefix_done = [&] {
        if (!prefix || prefix->remaining <= 0 || prefix->canceled || (prefix->done_mask & mask) != mask)
            return false;
        *early = 1;
        return true;
    };
    if (prefix_done() || n > 0 || wait_min_cqe <= 0 || u->in_flight_sqes <= 0) {
        if (u->pending_sq > 0) u->flush_sq();
        return n;
    }
    // Sleep until at least one complete expert finishes (avoiding waking on every single 1 MiB piece CQE).
    int stalled = 0;
    while (n == 0 && u->in_flight_sqes > 0) {
        int want = u->min_active_remaining();
        if (prefix) {
            const int missing = __builtin_popcountll(mask & ~prefix->done_mask);
            if (missing && want > missing) want = missing;
        }
        if (wait_min_cqe > want) want = wait_min_cqe;
        int mw = want < u->in_flight_sqes ? want : u->in_flight_sqes;
        const int before = u->in_flight_sqes;
        int r = enter((unsigned)mw);
        n = u->drain_cq(out_tags, max_out);
        if (prefix_done()) break;
        if (r <= 0 && u->in_flight_sqes == before) {
            if (++stalled > 128) {
                fprintf(stderr, "[ds41-uring] no completions after repeated waits\n");
                abort();
            }
            usleep(1000);
        } else {
            stalled = 0;
        }
    }
    return n;
}

int ds41_uring_poll(void* ctx, uint32_t* out_tags, int max_out, int wait_min_cqe) {
    return poll_experts(ctx, out_tags, max_out, wait_min_cqe);
}

// A negative return means that this request cannot be observed early.
// It does not drain completions. The owner continues with ordinary poll.
int ds41_uring_poll_prefix(void* ctx, uint32_t* out_tags, int max_out,
                           uint32_t tag, uint64_t key, const void* buf, size_t bytes, int* early) {
    if (!early) return -1;
    *early = 0;
    auto* u = static_cast<Ds41Uring*>(ctx);
    if (!u || !out_tags || max_out <= 0 || tag >= u->tags.size() ||
        !bytes || !u->piece || bytes >= u->stride || u->n_pieces > 64) return -1;
    const TagTrack& t = u->tags[tag];
    if (t.key != key || t.buf != buf || !buf || t.canceled || t.remaining <= 0) return -1;
    const size_t count = (bytes - 1) / u->piece + 1;
    if (count >= (size_t)u->n_pieces || count >= 64) return -1;
    const uint64_t mask = (uint64_t(1) << count) - 1;
    return poll_experts(ctx, out_tags, max_out, 1, &t, mask, early);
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
    // p0 and np are expressed in the same unit for the entire job.
    // Registered buffers keep their original 4 KiB alignment and size.
    size_t unit = ENG_PAGE;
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
        const uint64_t base = run.p0 * job.unit;
        for (uint32_t j = run.lo; j < run.hi; ++j) {
            const EngramItemC& it = job.items[j];
            if (it.addr < base) return false;
            const uint64_t end = (it.addr - base) + (uint64_t)it.len;
            if (end > (uint64_t)got) return false;
        }
        return true;
    }

    static inline void copy_run_items(const EngramJob& job, const EngramRunC& run, const uint8_t* src) {
        const uint64_t base = run.p0 * job.unit;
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
                size_t expect = (size_t)run.np * job.unit;
                bool ok = true;
                if (res != (int)expect) {
                    // Valid non-4K-aligned EOF tail page: if CQE already covered every requested item, no retry needed.
                    if (res > 0 && run_items_covered(job, run, (size_t)res)) {
                        ok = true;
                    } else {
                        // Retry from 4K-aligned offset 0 so O_DIRECT alignment requirements always hold.
                        ssize_t got = pread_full(job.fd, buf, expect, run.p0 * job.unit);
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
                size_t bytes = (size_t)run.np * job.unit;
                if (bytes > ENG_SLOT_BYTES) {
                    if (bytes <= ENG_FALLBACK_BYTES) {
                        ssize_t got = pread_full(job.fd, big_buf, bytes, run.p0 * job.unit);
                        if (got < 0 || !run_items_covered(job, run, (size_t)got)) {
                            job.err.store(-EIO, std::memory_order_relaxed);
                        } else {
                            copy_run_items(job, run, big_buf);
                        }
                    } else {
                        uint8_t* tmp = nullptr;
                        if (posix_memalign((void**)&tmp, ENG_PAGE, bytes) == 0) {
                            ssize_t got = pread_full(job.fd, tmp, bytes, run.p0 * job.unit);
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
                sqe->off = run.p0 * job.unit;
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

    int run(int fd, const EngramRunC* runs, size_t n_runs, const EngramItemC* items, uint8_t* wbuf, uint8_t* sbuf, size_t unit = ENG_PAGE) {
        if (!ok || disabled.load(std::memory_order_acquire)) return -1;
        if (fd < 0) return -EBADF;
        std::lock_guard<std::mutex> call_lk(call_mu);
        EngramJob job;
        job.unit = unit;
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

// Only use the more compact plan when this particular direct IO file
// reports support. Failures and unsupported filesystems use full pages.
int ds41_uring_engram_unit(int fd, int requested) {
#if defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
    if (requested != 512 && requested != 1024 && requested != 2048) return ENG_PAGE;
    struct statx st{};
    if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &st) == 0 &&
        (st.stx_mask & STATX_DIOALIGN) && st.stx_dio_mem_align && st.stx_dio_offset_align &&
        ENG_PAGE % st.stx_dio_mem_align == 0 && requested % st.stx_dio_offset_align == 0) {
        return requested;
    }
#endif
    return ENG_PAGE;
}

int ds41_uring_engram_sectors(
    int fd, const EngramRunC* runs, size_t n_runs,
    const EngramItemC* items, uint8_t* wbuf, uint8_t* sbuf,
    int n_workers, int qd_per_worker, int unit) {
    if (!n_runs) return 0;
    if (unit != 512 && unit != 1024 && unit != 2048 && unit != 4096) return -EINVAL;
    EngramUringPool* p = get_engram_pool(n_workers, qd_per_worker);
    if (!p) return -1;
    return p->run(fd, runs, n_runs, items, wbuf, sbuf, (size_t)unit);
}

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
