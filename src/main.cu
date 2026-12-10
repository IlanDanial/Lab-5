// Asteroid mineral fitting on the GPU
// Usage: ./asteroid A K L E SEED [--method catmip|brute] [--reps N] [--skip-ref] [--bug] [--out file.csv]
//          [--input dir] [--info] [--copy-test] [--exp-test]
//   catmip (default, K unused): [--cversion V, default all] [--nm 2000] [--nsteps 10]
//   brute: [--version 0-3, default 3]
// Built with USE_MPI (make mpi): mpirun -np X ./asteroid_mpi ..., one GPU per rank, catmip version 4 path only
//   make nccl: asteroid_nccl, same with the exchange on the GPUs; [--bug-comm] leaves the exchange out
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "catmip_host.h"
#include "gpu_util.h"
#include "hapke.h"
#include "problem.h"
#ifdef USE_MPI
#include <mpi.h>
#endif

int catmip_main(const Problem& pb, const Params& p, const CatOpts& o, const CatPar& par, int cversion, int reps,
                bool skip_ref, bool bug, const std::string& out_csv);

#ifndef RA
#define RA 4  // asteroids per thread (version 3)
#endif
#ifndef RC
#define RC 4  // candidates per thread (version 3)
#endif
constexpr double TOL = 1e-3;  // relative L2 error allowed on the best-fit scores

HD unsigned float_bits(float f) {
  unsigned u; memcpy(&u, &f, 4); return u;
}

struct Dev {
  float *n, *k, *rho, *lambda;   // minerals
  float *obs;                    // [A*L] asteroid-major, or [L*Ap] band-major
  float *model;                  // [K*L] candidate-major, or [L*Kp] band-major
  float *score;                  // [A*K] full score table (versions 0 to 2)
  float *best; int *best_c;      // [A]
  u64 *key;                      // [A] packed (score bits, candidate), version 3
};

// Version 0: one thread per (asteroid, candidate), everything recomputed
__global__ void score_naive(const float* n, const float* k, const float* rho, const float* lambda,
                            const float* obs, float* score, int A, int K, int L, int E, int lref, u64 seed, int lend) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * K) return;
  int a = (int)(idx / K), c = (int)(idx % K);
  float abund[MAX_E], grain[MAX_E];
  make_candidate<float>(seed, c, E, abund, grain);
  float ref = mixture_reflectance<float>(E, n + (size_t)lref * E, k + (size_t)lref * E, rho, abund, grain, lambda[lref]);
  float s = 0.0f;
  for (int l = 0; l < lend; l++) {
    float m = mixture_reflectance<float>(E, n + (size_t)l * E, k + (size_t)l * E, rho, abund, grain, lambda[l]);
    float d = m / ref - obs[(size_t)a * L + l];
    s += d * d;
  }
  score[idx] = s;
}

// One thread per asteroid scans its row of the score table
__global__ void min_scan(const float* score, float* best, int* best_c, int A, int K) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= A) return;
  float b = 3.0e38f; int bc = -1;
  for (int c = 0; c < K; c++) {
    float v = score[(size_t)a * K + c];
    if (v < b) { b = v; bc = c; }
  }
  best[a] = b; best_c[a] = bc;
}

// Version 1: model spectrum computed once per candidate
// Writes model[c * stride_c + l * stride_l], normalized at lref
__global__ void model_spectra(const float* n, const float* k, const float* rho, const float* lambda, float* model,
                              int K, int L, int E, int lref, u64 seed, size_t stride_c, size_t stride_l) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= K) return;
  float abund[MAX_E], grain[MAX_E];
  make_candidate<float>(seed, c, E, abund, grain);
  float ref = mixture_reflectance<float>(E, n + (size_t)lref * E, k + (size_t)lref * E, rho, abund, grain, lambda[lref]);
  for (int l = 0; l < L; l++)
    model[c * stride_c + l * stride_l] =
        mixture_reflectance<float>(E, n + (size_t)l * E, k + (size_t)l * E, rho, abund, grain, lambda[l]) / ref;
}

__global__ void score_rows(const float* model, const float* obs, float* score, int A, int K, int L, int lend) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * K) return;
  int a = (int)(idx / K), c = (int)(idx % K);
  float s = 0.0f;
  for (int l = 0; l < lend; l++) {
    float d = model[(size_t)c * L + l] - obs[(size_t)a * L + l];
    s += d * d;
  }
  score[idx] = s;
}

// Version 2: band-major arrays, so a warp reads neighboring candidates
__global__ void score_bands(const float* model, const float* obs, float* score, int A, int K, int Kp, int Ap, int lend) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * K) return;
  int a = (int)(idx / K), c = (int)(idx % K);
  float s = 0.0f;
  for (int l = 0; l < lend; l++) {
    float d = model[(size_t)l * Kp + c] - obs[(size_t)l * Ap + a];
    s += d * d;
  }
  score[idx] = s;
}

// Version 3: RA x RC pairs per thread, best fit kept in the kernel
__global__ void score_tile(const float* model, const float* obs, u64* key, int A, int K, int Kp, int Ap, int lend) {
  int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * RC;
  int a0 = (blockIdx.y * blockDim.y + threadIdx.y) * RA;
  if (c0 >= K || a0 >= A) return;
  float acc[RA][RC];
  for (int i = 0; i < RA; i++) for (int j = 0; j < RC; j++) acc[i][j] = 0.0f;
  for (int l = 0; l < lend; l++) {
    const float* mp = model + (size_t)l * Kp + c0;
    const float* op = obs + (size_t)l * Ap + a0;
    float m[RC], o[RA];
    for (int j = 0; j < RC; j++) m[j] = mp[j];
    for (int i = 0; i < RA; i++) o[i] = op[i];
    for (int i = 0; i < RA; i++)
      for (int j = 0; j < RC; j++) { float d = m[j] - o[i]; acc[i][j] += d * d; }
  }
  for (int i = 0; i < RA && a0 + i < A; i++) {
    float b = 3.0e38f; int bc = 0;
    for (int j = 0; j < RC && c0 + j < K; j++)
      if (acc[i][j] < b) { b = acc[i][j]; bc = c0 + j; }
    // Scores are >= 0, so their bit patterns sort like the floats; ties go to the lower candidate
    u64 mine = ((u64)float_bits(b) << 32) | (unsigned)bc;
    if (mine < key[a0 + i]) atomicMin(&key[a0 + i], mine);
  }
}

static int round_up(int x, int m) { return (x + m - 1) / m * m; }

static void run_kernels(int v, const Dev& d, const Params& p, int lref, int Kp, int Ap, bool bug) {
  const int A = p.A, K = p.K, L = p.L, E = p.E;
  const int lend = bug ? L - 1 : L;  // --bug: drop the last wavelength
  const size_t pairs = (size_t)A * K;
  dim3 b1(256), g_pairs((unsigned)((pairs + 255) / 256)), g_c((K + 255) / 256), g_a((A + 255) / 256);
  if (v == 0) {
    LAUNCH(score_naive, g_pairs, b1, d.n, d.k, d.rho, d.lambda, d.obs, d.score, A, K, L, E, lref, p.seed, lend);
    LAUNCH(min_scan, g_a, b1, d.score, d.best, d.best_c, A, K);
  } else if (v == 1) {
    LAUNCH(model_spectra, g_c, b1, d.n, d.k, d.rho, d.lambda, d.model, K, L, E, lref, p.seed, (size_t)L, (size_t)1);
    LAUNCH(score_rows, g_pairs, b1, d.model, d.obs, d.score, A, K, L, lend);
    LAUNCH(min_scan, g_a, b1, d.score, d.best, d.best_c, A, K);
  } else if (v == 2) {
    LAUNCH(model_spectra, g_c, b1, d.n, d.k, d.rho, d.lambda, d.model, K, L, E, lref, p.seed, (size_t)1, (size_t)Kp);
    LAUNCH(score_bands, g_pairs, b1, d.model, d.obs, d.score, A, K, Kp, Ap, lend);
    LAUNCH(min_scan, g_a, b1, d.score, d.best, d.best_c, A, K);
  } else {
    CUDA_CHECK(cudaMemset(d.key, 0xFF, (size_t)A * sizeof(u64)));
    LAUNCH(model_spectra, g_c, b1, d.n, d.k, d.rho, d.lambda, d.model, K, L, E, lref, p.seed, (size_t)1, (size_t)Kp);
    dim3 b2(32, 8), g2((Kp / RC + 31) / 32, (Ap / RA + 7) / 8);
    LAUNCH(score_tile, g2, b2, d.model, d.obs, d.key, A, K, Kp, Ap, lend);
  }
}

template <typename T>
static T* upload(const std::vector<float>& h) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  return p;
}

// Whole GPU path: copy in, warm-up + reps timed kernel passes, copy out
static void gpu_fit(int v, const Problem& pb, const Params& p, int reps, bool warmup, bool bug, Fit& out,
                    std::vector<double>& times_ms) {
  const int A = p.A, K = p.K, L = p.L, E = p.E;
  const bool bands = v >= 2;
  const int Kp = round_up(K, RC), Ap = round_up(A, RA);
  std::vector<float> hn(pb.n.begin(), pb.n.end()), hk(pb.k.begin(), pb.k.end()), hrho(pb.rho.begin(), pb.rho.end()),
      hl(pb.lambda.begin(), pb.lambda.end()), hobs;
  if (bands) {  // obs[l * Ap + a], padded with zeros
    hobs.assign((size_t)L * Ap, 0.0f);
    for (int a = 0; a < A; a++) for (int l = 0; l < L; l++) hobs[(size_t)l * Ap + a] = (float)pb.obs[(size_t)a * L + l];
  } else {
    hobs.assign(pb.obs.begin(), pb.obs.end());
  }
  Dev d = {};
  d.n = upload<float>(hn); d.k = upload<float>(hk); d.rho = upload<float>(hrho); d.lambda = upload<float>(hl);
  d.obs = upload<float>(hobs);
  if (v >= 1) {
    size_t bytes = (bands ? (size_t)L * Kp : (size_t)K * L) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d.model, bytes));
    CUDA_CHECK(cudaMemset(d.model, 0, bytes));
  }
  if (v <= 2) {
    CUDA_CHECK(cudaMalloc(&d.score, (size_t)A * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.best, A * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.best_c, A * sizeof(int)));
  } else {
    CUDA_CHECK(cudaMalloc(&d.key, A * sizeof(u64)));
  }

  if (warmup) { run_kernels(v, d, p, pb.lref, Kp, Ap, bug); CUDA_CHECK(cudaDeviceSynchronize()); }
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  times_ms.clear();
  for (int r = 0; r < reps; r++) {
    CUDA_CHECK(cudaEventRecord(e0));
    run_kernels(v, d, p, pb.lref, Kp, Ap, bug);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    times_ms.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));

  out.best_sse.assign(A, 0.0); out.best_cand.assign(A, -1);
  if (v <= 2) {
    std::vector<float> hb(A); std::vector<int> hc(A);
    CUDA_CHECK(cudaMemcpy(hb.data(), d.best, A * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hc.data(), d.best_c, A * sizeof(int), cudaMemcpyDeviceToHost));
    for (int a = 0; a < A; a++) { out.best_sse[a] = hb[a]; out.best_cand[a] = hc[a]; }
  } else {
    std::vector<u64> hkey(A);
    CUDA_CHECK(cudaMemcpy(hkey.data(), d.key, A * sizeof(u64), cudaMemcpyDeviceToHost));
    for (int a = 0; a < A; a++) {
      unsigned bits = (unsigned)(hkey[a] >> 32); float f; memcpy(&f, &bits, 4);
      out.best_sse[a] = f; out.best_cand[a] = (int)(hkey[a] & 0xFFFFFFFFu);
    }
  }
  cudaFree(d.n); cudaFree(d.k); cudaFree(d.rho); cudaFree(d.lambda); cudaFree(d.obs);
  cudaFree(d.model); cudaFree(d.score); cudaFree(d.best); cudaFree(d.best_c); cudaFree(d.key);
}

#ifndef CPU_EMU
static void print_info() {
  cudaDeviceProp q;
  CUDA_CHECK(cudaGetDeviceProperties(&q, 0));
  printf("INFO device=\"%s\" cc=%d.%d sms=%d regs_per_sm=%d max_threads_per_sm=%d max_blocks_per_sm=%d "
         "shared_per_sm_kb=%zu shared_per_block_kb=%zu l2_kb=%d\n",
         q.name, q.major, q.minor, q.multiProcessorCount, q.regsPerMultiprocessor, q.maxThreadsPerMultiProcessor,
         q.maxBlocksPerMultiProcessor, q.sharedMemPerMultiprocessor / 1024, q.sharedMemPerBlock / 1024, q.l2CacheSize / 1024);
}

// Device-to-device copy of 1 GiB: bytes read plus bytes written per second
static void copy_test() {
  const size_t bytes = (size_t)1 << 30;
  char *src, *dst;
  CUDA_CHECK(cudaMalloc(&src, bytes)); CUDA_CHECK(cudaMalloc(&dst, bytes));
  CUDA_CHECK(cudaMemset(src, 1, bytes)); CUDA_CHECK(cudaMemset(dst, 0, bytes));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<double> t;
  for (int r = 0; r < 11; r++) {
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (r > 0) t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  double med = t[t.size() / 2];
  printf("COPY bytes=%zu median_ms=%.3f read_plus_write_gb_per_s=%.1f\n", bytes, med, 2.0 * bytes / 1e9 / (med / 1e3));
  cudaFree(src); cudaFree(dst);
}
#endif

// Largest difference between the exp table of version 8 and std::exp(-x) over [0, 45]
static void exp_test() {
  const std::vector<double> tab = cat_exp_table();
  const double xmax = (double)EXP_N / EXP_PER_UNIT;
  double rel = 0.0, abs_ = 0.0, xrel = 0.0, xabs = 0.0;
  long n = 0;
  auto probe = [&](double x) {
    if (x < 0.0) return;
    double d = std::fabs(cat_exp_neg<double>(tab.data(), x) - std::exp(-x));
    if (d > abs_) { abs_ = d; xabs = x; }
    if (x < xmax && d / std::exp(-x) > rel) { rel = d / std::exp(-x); xrel = x; }  // relative only where the table is used
    ++n;
  };
  for (long j = 0; j <= 4500000; j++) probe(j * 1.0e-5);
  for (int i = 0; i <= 45 * EXP_PER_UNIT; i++) {  // grid points and their neighbours
    double x = (double)i / EXP_PER_UNIT;
    probe(x); probe(std::nextafter(x, 0.0)); probe(std::nextafter(x, 100.0));
  }
  printf("EXPTABLE h=1/%d xmax=%.0f entries=%d samples=%ld max_rel_diff=%.3e at x=%.6f (x < xmax) max_abs_diff=%.3e at x=%.6f\n",
         EXP_PER_UNIT, xmax, EXP_N + 1, n, rel, xrel, abs_, xabs);
}

static int run_main(int argc, char** argv, const CatPar& par) {
  Params p;
  int version = 3, reps = 10;
  bool skip_ref = false, bug = false, info = false, copy = false, exptest = false;
  std::string input = "input", out_csv, method = "catmip";
  int cversion = -1;
  CatOpts copts;
  int pos = 0;
  for (int i = 1; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--version" && i + 1 < argc) version = atoi(argv[++i]);
    else if (s == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
    else if (s == "--method" && i + 1 < argc) method = argv[++i];
    else if (s == "--cversion" && i + 1 < argc) cversion = atoi(argv[++i]);
    else if (s == "--nm" && i + 1 < argc) copts.nm = atoi(argv[++i]);
    else if (s == "--nsteps" && i + 1 < argc) copts.nsteps = atoi(argv[++i]);
    else if (s == "--input" && i + 1 < argc) input = argv[++i];
    else if (s == "--out" && i + 1 < argc) out_csv = argv[++i];
    else if (s == "--skip-ref") skip_ref = true;
    else if (s == "--host-book") copts.host_book = true;
    else if (s == "--bug-comm") copts.bug_comm = true;
    else if (s == "--bug") bug = true;
    else if (s == "--info") info = true;
    else if (s == "--copy-test") copy = true;
    else if (s == "--exp-test") exptest = true;
    else if (s[0] != '-' && pos < 5) {
      if (pos == 0) p.A = atoi(argv[i]); else if (pos == 1) p.K = atoi(argv[i]); else if (pos == 2) p.L = atoi(argv[i]);
      else if (pos == 3) p.E = atoi(argv[i]); else p.seed = strtoull(argv[i], nullptr, 10);
      ++pos;
    } else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  if (version < 0 || version > 3 || reps < 1) { fprintf(stderr, "need 0 <= version <= 3 and reps >= 1\n"); return 2; }
  if (exptest) { if (par.rank == 0) exp_test(); return 0; }
#ifndef CPU_EMU
  if (info && par.rank == 0) print_info();
  if (copy) { if (par.rank == 0) copy_test(); return 0; }
#endif
  if (par.size > 1) {  // more than one rank: only the version 4 path splits its bands
    if (cversion < 0) cversion = 4;
    if (method != "catmip" || cversion != 4 || copts.host_book) {
      if (par.rank == 0) fprintf(stderr, "with more than one rank only catmip --cversion 4 without --host-book runs\n");
      return 2;
    }
  }
  Problem pb;
  if (!load_problem(input, p, pb)) return 2;
  if (method == "catmip") {
    if (cversion >= CAT_NVERSIONS || copts.nm < 2 || copts.nsteps < 2 || copts.nsteps > 16) { fprintf(stderr, "bad --cversion, --nm or --nsteps (2 <= nsteps <= 16)\n"); return 2; }
    return catmip_main(pb, p, copts, par, cversion, reps, skip_ref, bug, out_csv);
  }
  if (method != "brute") { fprintf(stderr, "unknown method %s\n", method.c_str()); return 2; }
  if (!pb.normalize) { fprintf(stderr, "the brute-force search needs normalized spectra\n"); return 2; }
  printf("PROBLEM A=%d K=%d L=%d E=%d seed=%llu version=%d reps=%d RA=%d RC=%d%s\n", p.A, p.K, p.L, p.E,
         (unsigned long long)p.seed, version, reps, RA, RC, bug ? " BUG_INJECTED" : "");

  Fit ref, gpu, tmp;
  double cpu_ms = 0.0;
  if (!skip_ref) {
    auto t0 = std::chrono::steady_clock::now();
    reference_fit(pb, p, ref);
    cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  std::vector<double> t, t1;
  gpu_fit(version, pb, p, reps, true, bug, gpu, t);
  // End to end: allocation, copies in, one kernel pass, copy out
  auto t0 = std::chrono::steady_clock::now();
  gpu_fit(version, pb, p, 1, false, bug, tmp, t1);
  double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::sort(t.begin(), t.end());
  double med = (t.size() % 2) ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
  printf("TIMING version=%d kernel_median_ms=%.4f min_ms=%.4f max_ms=%.4f reps=%d\n", version, med, t.front(), t.back(), reps);

  int rc = 0;
  if (!skip_ref) {
    double num = 0.0, den = 0.0; int same = 0;
    for (int a = 0; a < p.A; a++) {
      double e = gpu.best_sse[a] - ref.best_sse[a];
      num += e * e; den += ref.best_sse[a] * ref.best_sse[a];
      same += gpu.best_cand[a] == ref.best_cand[a];
    }
    double rel = std::sqrt(num / den);
    bool pass = rel <= TOL;
    printf("VERIFY version=%d rel_l2=%.3e tol=%.0e same_candidate=%d/%d %s\n", version, rel, TOL, same, p.A, pass ? "PASS" : "FAIL");
    printf("E2E version=%d gpu_end_to_end_ms=%.3f cpu_ref_ms=%.3f speedup=%.1f\n", version, e2e_ms, cpu_ms, cpu_ms / e2e_ms);
    if (!pass) rc = 1;
  } else {
    printf("E2E version=%d gpu_end_to_end_ms=%.3f\n", version, e2e_ms);
  }

  if (!out_csv.empty()) {
    FILE* f = fopen(out_csv.c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_csv.c_str()); return 2; }
    fprintf(f, "asteroid,class,rms_residual");
    for (int e = 0; e < p.E; e++) fprintf(f, ",%s_frac", pb.mineral[e].c_str());
    for (int e = 0; e < p.E; e++) fprintf(f, ",%s_grain_um", pb.mineral[e].c_str());
    fprintf(f, "\n");
    double abund[MAX_E], grain[MAX_E];
    for (int a = 0; a < p.A; a++) {
      make_candidate<double>(p.seed, gpu.best_cand[a], p.E, abund, grain);
      fprintf(f, "%s,%s,%.5f", pb.asteroid[a].c_str(), pb.cls[a].c_str(), std::sqrt(gpu.best_sse[a] / p.L));
      for (int e = 0; e < p.E; e++) fprintf(f, ",%.4f", abund[e]);
      for (int e = 0; e < p.E; e++) fprintf(f, ",%.1f", grain[e]);
      fprintf(f, "\n");
    }
    fclose(f);
  }
  return rc;
}

int main(int argc, char** argv) {
  CatPar par;
#ifdef USE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &par.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &par.size);
  // one GPU per rank, chosen by the rank's position on its node
  MPI_Comm node;
  int local = 0;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local);
  MPI_Comm_free(&node);
  CUDA_CHECK(cudaGetDeviceCount(&par.ngpu));
  par.gpu = local % par.ngpu;
  CUDA_CHECK(cudaSetDevice(par.gpu));
#endif
#ifdef USE_NCCL
  // every kernel and every exchange goes into one stream; MPI only hands out the NCCL id
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  launch_stream = stream;
  ncclComm_t comm = nullptr;
  if (par.size > 1) {
    ncclUniqueId id;
    memset(&id, 0, sizeof(id));
    if (par.rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    NCCL_CHECK(ncclCommInitRank(&comm, par.size, id, par.rank));
    par.nccl = comm;
  }
#endif
  int rc = run_main(argc, argv, par);
#ifdef USE_NCCL
  if (comm) ncclCommDestroy(comm);
#endif
#ifdef USE_MPI
  MPI_Finalize();
#endif
  return par.rank == 0 ? rc : 0;
}
