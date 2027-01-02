// Standalone. nvcc -std=c++17 -O3 -arch=sm_121 --fmad=false tests/sampling_ties.cu -o sampling_ties
#include "../shim/sampling.cu"
#include "../shim/bf16_gemv.cu"
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#define CHECK(call) do { int e = int(call); if (e) { fprintf(stderr,"CUDA line %d error %d\n",__LINE__,e); exit(2); } } while (0)
template<class T> T* alloc_test(size_t n) {
  T* p;
  CHECK(cudaMallocManaged(&p, sizeof(T) * n));
  return p;
}

int main(int argc, char**) {
  constexpr int R = 64, V = 248320;
  const int rows = argc > 1 ? 8 : R;
  SampRow* p = alloc_test<SampRow>(rows);
  float* l = alloc_test<float>(V);
  long long* out = alloc_test<long long>(rows);
  long long ref[R];
  int mismatches = 0, trials = 0, positives = 0;
  for (int n : {2, 33, 1024, 2048, 2049, V}) {
    if (argc > 1 && n != 33 && n != 2049) continue;
    std::fill_n(l, n, -10000.f);
    for (int j = 0; j < rows; ++j) {
      p[j] = {};
      p[j].key = (j + 1) * 0x9e3779b97f4a7c15ull;
      p[j].rep = 1.f;
    }
    // The two zeroes are tied maxima. All other tokens have zero exponential weight.
    // Retaining all ties gives the same draw for every filter, including greedy.
    for (int greedy = 0; greedy <= 1; ++greedy) {
      for (int cfg = 0; cfg < 8; ++cfg) {
        for (int j = 0; j < rows; ++j) {
          p[j].temp = greedy ? 0.f : 1.f;
          p[j].top_k = (cfg == 1 || cfg == 5) ? 1 : (cfg == 6 || cfg == 7) ? 2 : 0;
          p[j].top_p = (cfg == 2 || cfg == 5 || cfg == 6) ? .25f : (cfg == 3 || cfg == 7) ? .5f : 1.f;
          p[j].min_p = cfg == 4 ? 1.f : 0.f;
        }
        for (int mask = 0; mask < 4; ++mask) {
          l[0] = mask & 1 ? -0.f : 0.f;
          l[n-1] = mask & 2 ? -0.f : 0.f;
          CHECK(spark_samp_pick_cuda(l, n, rows, n, p, out, nullptr));
          CHECK(cudaDeviceSynchronize());
          for (int j = 0; j < rows; ++j) {
            if (!cfg && !mask) {
              if (out[j] != 0 && (greedy || out[j] != n-1)) return 3;
              ref[j] = out[j];
              positives += out[j] != 0;
            }
            ++trials;
            if (out[j] != ref[j]) {
              if (!mismatches) printf("first mismatch V=%d cfg=%d signs=%d row=%d want=%lld got=%lld\n",n,cfg,mask,j,ref[j],out[j]);
              ++mismatches;
            }
          }
        }
      }
    }
  }
  if (!positives) return 4;
  constexpr int C = 4, M = 6;
  int *cand = alloc_test<int>(M*C), *cnt = alloc_test<int>(M), *cert = alloc_test<int>(M);
  int *counts = alloc_test<int>(C+1), *guard = alloc_test<int>(1);
  float *thr = alloc_test<float>(M), *val = alloc_test<float>(M*C);
  std::fill_n(counts, C+1, 1);
  int err[3] = {}, checks = 0;
  // Token zero was excluded by the coarse pass. A tied exact score could make it win.
  // Check both signs of zero, a one-ULP gap, too few candidates, and active penalties.
  for (int kind = 0; kind < 3; ++kind) for (int k = 1; k <= C; ++k) {
    *guard = 0;
    for (int m = 0; m < M; ++m) {
      cnt[m] = m == 5 ? k-1 : k;
      p[m] = {};
      p[m].top_k = k;
      p[m].rep = 1.f;
      if (kind == 2) { p[m].cnt = counts; p[m].pres = 1.f; }
      thr[m] = m == 0 ? -0.f : m == 1 ? +0.f : m == 2 ? 1.f : m == 3 ? 0x1.fffffep-1f : m == 4 ? 0x1.000002p0f : -2.f;
      for (int j = 0; j < C; ++j) {
        cand[m*C+j] = j+1;
        float x = j+1 < k ? 10.f : m == 0 ? 0.f : m == 1 ? -0.f : 1.f;
        val[m*C+j] = kind == 2 ? x+1.f : x;
      }
    }
    if (!kind) sbf16::head_cert_kernel<<<M,256>>>(val, C, cnt, thr, k, guard, cert);
    else CHECK(spark_samp_head_cert_cuda(val,cand,C,cnt,thr,p,C,guard,cert,M,nullptr));
    CHECK(cudaDeviceSynchronize());
    for (int m = 0; m < M; ++m) err[kind] += cert[m] != (m == 3);
    err[kind] += *guard != M-1;
    checks += M+1;
  }
  printf("draws=%d mismatches=%d guard_checks=%d errors=%d/%d/%d\n",trials,mismatches,checks,err[0],err[1],err[2]);
  CHECK(cudaFree(l)); CHECK(cudaFree(out)); CHECK(cudaFree(p)); CHECK(cudaFree(cand));
  CHECK(cudaFree(cnt)); CHECK(cudaFree(cert)); CHECK(cudaFree(counts)); CHECK(cudaFree(guard));
  CHECK(cudaFree(thr)); CHECK(cudaFree(val));
  return mismatches || err[0] || err[1] || err[2];
}
