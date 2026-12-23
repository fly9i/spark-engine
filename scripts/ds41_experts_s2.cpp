// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Convert a DeepSeek-V4.1-Flash TP2 expert store (`experts_mx.bin`, produced by `spark-engine ds41-shard-experts-mx`)
// into a lossless 2-bit S2 scale-compressed store (`experts_mx_s2.{bin,json}` + `experts_mx_s2_raw.bin`).
// Build & run: g++ -O3 -pthread scripts/ds41_experts_s2.cpp -o /tmp/ds41_experts_s2 && /tmp/ds41_experts_s2 <shard_rank_dir>
#define _GNU_SOURCE
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>

static void encode_scale_s2(
    const uint8_t* src, int tiles, int steps,
    uint8_t* desc_out, uint8_t* code_out,
    std::vector<uint8_t>& raw_local, std::vector<int32_t>& raw_tile_indices)
{
    raw_local.clear();
    raw_tile_indices.clear();
    const int tile_raw_bytes = steps * 32;
    for (int t = 0; t < tiles; ++t) {
        const uint8_t* ts = src + (size_t)t * tile_raw_bytes;
        uint8_t mn[8], mx[8];
        for (int r = 0; r < 8; ++r) { mn[r] = 255; mx[r] = 0; }
        for (int st = 0; st < steps; ++st) {
            const uint8_t* ss = ts + st * 32;
            for (int r = 0; r < 8; ++r) {
                for (int b = 0; b < 4; ++b) {
                    uint8_t v = ss[r * 4 + b];
                    if (v < mn[r]) mn[r] = v;
                    if (v > mx[r]) mx[r] = v;
                }
            }
        }
        bool is_raw = false;
        for (int r = 0; r < 8; ++r) if (mx[r] - mn[r] > 3) { is_raw = true; break; }
        uint8_t* d = desc_out + (size_t)t * 16;
        memcpy(d, mn, 8);
        int32_t ri = -1;
        if (is_raw) {
            ri = (int32_t)raw_tile_indices.size();
            raw_tile_indices.push_back(t);
            size_t old = raw_local.size();
            raw_local.resize(old + tile_raw_bytes);
            memcpy(raw_local.data() + old, ts, tile_raw_bytes);
        } else {
            for (int st = 0; st < steps; ++st) {
                const uint8_t* ss = ts + st * 32;
                uint8_t* cs = code_out + ((size_t)t * steps + st) * 8;
                for (int r = 0; r < 8; ++r) {
                    uint8_t c0 = ss[r * 4 + 0] - mn[r];
                    uint8_t c1 = ss[r * 4 + 1] - mn[r];
                    uint8_t c2 = ss[r * 4 + 2] - mn[r];
                    uint8_t c3 = ss[r * 4 + 3] - mn[r];
                    uint8_t byte = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                    cs[r] = byte;
                    for (int b = 0; b < 4; ++b) {
                        uint8_t dec = (uint8_t)(mn[r] + ((byte >> (2 * b)) & 3u));
                        if (dec != ss[r * 4 + b]) { fprintf(stderr, "S2 decode mismatch!\n"); exit(2); }
                    }
                }
            }
        }
        memcpy(d + 8, &ri, 4);
        uint32_t z = 0;
        memcpy(d + 12, &z, 4);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: ds41_experts_s2 <rank_dir>\n"); return 1; }
    std::string dir = argv[1];
    const int n_layers = 40, n_experts = 384, total = n_layers * n_experts;
    const int inter = 1152, dim = 5120;
    const size_t bw = 2949120, bs_raw = 184320, in_stride = 9400320;
    const int t1 = inter / 8, st1 = dim / 128; // 144, 40
    const int t2 = dim / 8, st2 = inter / 128; // 640, 9
    const size_t d1_b = t1 * 16, c1_b = t1 * st1 * 8;
    const size_t d2_b = t2 * 16, c2_b = t2 * st2 * 8;
    const size_t out_exp = bw + d1_b + c1_b + bw + d1_b + c1_b + bw + d2_b + c2_b;
    const size_t out_stride = (out_exp + 4095) & ~size_t(4095);

    auto t0 = std::chrono::steady_clock::now();
    int f_in = open((dir + "/experts_mx.bin").c_str(), O_RDONLY);
    if (f_in < 0) { perror("open experts_mx.bin"); return 1; }
    int f_out = open((dir + "/experts_mx_s2.bin").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (f_out < 0) { perror("open experts_mx_s2.bin"); return 1; }
    if (ftruncate(f_out, (off_t)total * (off_t)out_stride) != 0) { perror("ftruncate"); return 1; }

    std::vector<uint8_t> raw_all[3];
    int32_t nraw_all[3] = {0, 0, 0};

    const int CHUNK = 64, NTH = 16;
    std::vector<uint8_t> in_chunk((size_t)CHUNK * in_stride);
    std::vector<uint8_t> out_chunk((size_t)CHUNK * out_stride);
    std::vector<uint8_t> r_loc[CHUNK][3];
    std::vector<int32_t> r_idx[CHUNK][3];

    for (int base = 0; base < total; base += CHUNK) {
        int n = std::min(CHUNK, total - base);
        size_t need = (size_t)n * in_stride;
        size_t got = 0;
        while (got < need) {
            ssize_t r = pread(f_in, in_chunk.data() + got, need - got, (off_t)base * (off_t)in_stride + (off_t)got);
            if (r <= 0) { perror("pread"); return 1; }
            got += (size_t)r;
        }
        memset(out_chunk.data(), 0, (size_t)n * out_stride);
        std::atomic<int> cur{0};
        std::vector<std::thread> ths;
        for (int tid = 0; tid < NTH; ++tid) {
            ths.emplace_back([&]() {
                while (true) {
                    int i = cur.fetch_add(1);
                    if (i >= n) break;
                    const uint8_t* src = in_chunk.data() + (size_t)i * in_stride;
                    uint8_t* dst = out_chunk.data() + (size_t)i * out_stride;
                    const uint8_t* w1 = src;
                    const uint8_t* s1 = w1 + bw;
                    const uint8_t* w3 = s1 + bs_raw;
                    const uint8_t* s3 = w3 + bw;
                    const uint8_t* w2 = s3 + bs_raw;
                    const uint8_t* s2 = w2 + bw;
                    uint8_t* p = dst;
                    memcpy(p, w1, bw); p += bw;
                    encode_scale_s2(s1, t1, st1, p, p + d1_b, r_loc[i][0], r_idx[i][0]); p += d1_b + c1_b;
                    memcpy(p, w3, bw); p += bw;
                    encode_scale_s2(s3, t1, st1, p, p + d1_b, r_loc[i][1], r_idx[i][1]); p += d1_b + c1_b;
                    memcpy(p, w2, bw); p += bw;
                    encode_scale_s2(s2, t2, st2, p, p + d2_b, r_loc[i][2], r_idx[i][2]);
                }
            });
        }
        for (auto& th : ths) th.join();

        const size_t d_offs[3] = { bw, bw + d1_b + c1_b + bw, bw + d1_b + c1_b + bw + d1_b + c1_b + bw };
        for (int i = 0; i < n; ++i) {
            uint8_t* dst = out_chunk.data() + (size_t)i * out_stride;
            for (int k = 0; k < 3; ++k) {
                if (!r_idx[i][k].empty()) {
                    int32_t gbase = nraw_all[k];
                    for (size_t j = 0; j < r_idx[i][k].size(); ++j) {
                        int32_t t = r_idx[i][k][j];
                        int32_t gri = gbase + (int32_t)j;
                        memcpy(dst + d_offs[k] + (size_t)t * 16 + 8, &gri, 4);
                    }
                    nraw_all[k] += (int32_t)r_idx[i][k].size();
                    raw_all[k].insert(raw_all[k].end(), r_loc[i][k].begin(), r_loc[i][k].end());
                }
            }
        }
        size_t wneed = (size_t)n * out_stride;
        size_t wdone = 0;
        while (wdone < wneed) {
            ssize_t w = pwrite(f_out, out_chunk.data() + wdone, wneed - wdone, (off_t)base * (off_t)out_stride + (off_t)wdone);
            if (w <= 0) { perror("pwrite"); return 1; }
            wdone += (size_t)w;
        }
    }
    close(f_in);
    close(f_out);

    FILE* fr = fopen((dir + "/experts_mx_s2_raw.bin").c_str(), "wb");
    for (int k = 0; k < 3; ++k) if (!raw_all[k].empty()) fwrite(raw_all[k].data(), 1, raw_all[k].size(), fr);
    fclose(fr);

    FILE* fj = fopen((dir + "/experts_mx_s2.json").c_str(), "w");
    fprintf(fj,
        "{\"version\":2,\"format\":\"mx_s2\",\"n_layers\":%d,\"n_experts\":%d,\"inter\":%d,\"dim\":%d,"
        "\"bw\":%zu,\"d1\":%zu,\"c1\":%zu,\"d2\":%zu,\"c2\":%zu,"
        "\"nraw1\":%d,\"nraw3\":%d,\"nraw2\":%d,"
        "\"raw1_bytes\":%zu,\"raw3_bytes\":%zu,\"raw2_bytes\":%zu,"
        "\"expert_bytes\":%zu,\"stride_bytes\":%zu}\n",
        n_layers, n_experts, inter, dim, bw, d1_b, c1_b, d2_b, c2_b,
        nraw_all[0], nraw_all[1], nraw_all[2],
        raw_all[0].size(), raw_all[1].size(), raw_all[2].size(),
        out_exp, out_stride);
    fclose(fj);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[%s] S2 converted %d experts in %.1fs -> stride=%zu B (%.2f GiB), raw tiles=[%d, %d, %d] (%.2f MiB total)\n",
           dir.c_str(), total, dt, out_stride, (double)total * out_stride / (1024.0*1024.0*1024.0),
           nraw_all[0], nraw_all[1], nraw_all[2],
           (double)(raw_all[0].size() + raw_all[1].size() + raw_all[2].size()) / (1024.0*1024.0));
    return 0;
}
