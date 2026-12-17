// Zero-dependency Linux io_uring O_DIRECT backend for DS4.1 cold-expert streaming.
// Uses raw io_uring syscalls + fixed file registration to submit/reap multi-piece NVMe reads
// with minimal syscalls and zero worker-thread condvar wake-up latency.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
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
    int r;
    do {
        r = (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
    } while (r < 0 && errno == EINTR);
    return r;
}
static inline int sys_io_uring_register(int fd, unsigned opcode, void* arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

struct TagTrack {
    uint64_t key = 0;
    uint8_t* buf = nullptr;
    int remaining = 0;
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
    std::vector<TagTrack> tags;

    int flush_sq() {
        if (pending_sq == 0) return 0;
        int r = sys_io_uring_enter(rfd, pending_sq, 0, 0);
        if (r < 0) return -errno;
        pending_sq -= (uint32_t)r;
        return r;
    }

    int drain_cq(uint32_t* out_tags, int max_out) {
        int out_n = 0;
        uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
        uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        uint32_t mask = *cq_mask;
        while (h != t && out_n < max_out) {
            struct io_uring_cqe* cqe = &cqes[h & mask];
            uint64_t ud = cqe->user_data;
            uint32_t tag = (uint32_t)(ud >> 16);
            int pc = (int)(ud & 0xFFFFu);
            int res = cqe->res;
            h++;
            in_flight_sqes--;
            if (tag < tags.size()) {
                TagTrack& tr = tags[tag];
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
        tags[tag] = TagTrack{key, (uint8_t*)buf, n_pieces};
        for (int pc = 0; pc < n_pieces; ++pc) {
            // Ensure room in SQ ring
            while (true) {
                uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                uint32_t tail = *sq_tail;
                if ((tail - head) < sq_entries) break;
                flush_sq();
            }
            size_t off = (size_t)pc * piece;
            size_t len = (stride - off < piece) ? (stride - off) : piece;
            uint32_t tail = *sq_tail;
            uint32_t idx = tail & *sq_mask;
            struct io_uring_sqe* sqe = &sqes[idx];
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
            sq_arr[idx] = idx;
            __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
            pending_sq++;
            in_flight_sqes++;
        }
        return 0;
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
    int mw = wait_min_cqe < u->in_flight_sqes ? wait_min_cqe : u->in_flight_sqes;
    uint32_t to_sub = u->pending_sq;
    int r = sys_io_uring_enter(u->rfd, to_sub, (unsigned)mw, IORING_ENTER_GETEVENTS);
    if (r > 0 && to_sub > 0) {
        u->pending_sq = (uint32_t)r >= u->pending_sq ? 0 : (u->pending_sq - (uint32_t)r);
    }
    return u->drain_cq(out_tags, max_out);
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

} // extern "C"
