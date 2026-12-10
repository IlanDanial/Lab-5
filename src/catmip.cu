// CATMIP on the GPU, double precision
// Version 0: one thread per sample runs its whole chain
// Version 1: data parallel, each Metropolis step is a sweep over the samples x bands grid
// Version 2: version 1's kernels, the experiment is the SPT x BPT build setting
// Version 3: the grid kernel reuses sample terms and band terms inside a thread
// Version 4: sample terms and band terms computed once per block, in shared memory
// Version 5: version 4 with the per-thread arrays sized for 6 minerals (MAX_E), not 16
// Version 6: version 5 with the stage bookkeeping in kernels (versions 0 to 3 keep it on the host)
// Version 7: version 6 on X GPUs, one MPI rank each; the bands are split across the ranks (build with USE_MPI)
// Version 8: version 7 with the band terms and an exp table kept in global memory (EXP_TABLE=0: exact exp)
//   USE_NCCL: the row sums of the ranks are added on the GPUs, in the same stream as the kernels
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "catmip.h"
#include "catmip_host.h"
#include "gpu_util.h"
#ifdef USE_MPI
#include <mpi.h>
#endif

cudaStream_t launch_stream = 0;

#if defined(USE_NCCL)
constexpr bool IN_STREAM = true;  // the exchange is an NCCL operation queued behind the kernels
static const char* const EXCHANGE = "nccl";
#elif defined(USE_MPI)
constexpr bool IN_STREAM = false;  // the host waits for the kernels, copies, calls MPI, copies back
static const char* const EXCHANGE = "mpi";
#else
constexpr bool IN_STREAM = false;
#endif

constexpr double MODEL_TOL = 1e-9;   // relative L2 error of the kernel's log likelihoods
constexpr double ABUND_TOL = 0.06;   // mean abundance vs the reference, absolute-reflectance input only
constexpr double REPLAY_TOL = 0.01;  // share of samples allowed to differ after one replayed stage
constexpr double BOOK_TOL = 1e-9;    // stage 1 beta and Cholesky factor, kernels vs host code

#ifndef SPT
#define SPT 1  // samples per thread (versions 1 to 4)
#endif
#ifndef BPT
#define BPT 1  // bands per thread (versions 1 to 4)
#endif

// Version 4 tile: one block of 32 x 8 threads covers 32*SPT samples x 8*BPT bands
constexpr int TILE_SAMPLES = 32 * SPT, TILE_BANDS = 8 * BPT;
constexpr int TILE_SW = 2 * MAX_E + 1;  // doubles per sample: f, g, normalizer
constexpr int TILE_BYTES = TILE_SAMPLES * (TILE_SW * 8 + 4);  // version 8: sample terms only
constexpr bool TILE_FITS = TILE_BYTES <= 48 * 1024;  // default shared memory per block
constexpr int TILE_NS = TILE_FITS ? TILE_SAMPLES : 1;

template <typename T>
__global__ void cat_init_kernel(CatTab<T> tb, const T* obs, T* grain, T* abund, T* llk, int A, int nm, u64 seed, int nb) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  T g[MAX_E], ab[MAX_E];
  cat_init_sample<T>(seed, a, s, tb.E, g, ab);
  for (int e = 0; e < tb.E; e++) { grain[idx * tb.E + e] = g[e]; abund[idx * tb.E + e] = ab[e]; }
  llk[idx] = cat_loglik(tb, obs + (size_t)a * tb.L, g, ab, nb);
}

// Log likelihood of given samples, for the correctness check
template <typename T>
__global__ void cat_llk_kernel(CatTab<T> tb, const T* obs, const T* grain, const T* abund, T* llk, int A, int nm, int nb) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm);
  T g[MAX_E], ab[MAX_E];
  for (int e = 0; e < tb.E; e++) { g[e] = grain[idx * tb.E + e]; ab[e] = abund[idx * tb.E + e]; }
  llk[idx] = cat_loglik(tb, obs + (size_t)a * tb.L, g, ab, nb);
}

template <typename T>
__global__ void cat_stage_kernel(CatTab<T> tb, const T* obs, T* grain, T* abund, T* llk, unsigned char* acc, const T* beta,
                                 const T* chol, const int* active, int A, int nm, int nsteps, int stage, u64 seed, int nb) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  if (!active[a]) return;
  T g[MAX_E], ab[MAX_E];
  for (int e = 0; e < tb.E; e++) { g[e] = grain[idx * tb.E + e]; ab[e] = abund[idx * tb.E + e]; }
  T l = llk[idx];
  int n = cat_chain<T>(seed, a, stage, s, nsteps, tb, obs + (size_t)a * tb.L, beta[a], chol + 3 * a, g, ab, &l, nb);
  for (int e = 0; e < tb.E; e++) { grain[idx * tb.E + e] = g[e]; abund[idx * tb.E + e] = ab[e]; }
  llk[idx] = l;
  acc[idx] = (unsigned char)n;
}

// Version 1. Marks every sample for evaluation and stores its normalizer; init = 1 also draws it from the prior
template <typename T>
__global__ void cat_setup_kernel(CatTab<T> tb, T* grain, T* abund, T* ref, unsigned char* flag, int A, int nm, u64 seed,
                                 int init) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  T g[MAX_E], ab[MAX_E];
  if (init) {
    cat_init_sample<T>(seed, a, s, tb.E, g, ab);
    for (int e = 0; e < tb.E; e++) { grain[idx * tb.E + e] = g[e]; abund[idx * tb.E + e] = ab[e]; }
  } else {
    for (int e = 0; e < tb.E; e++) { g[e] = grain[idx * tb.E + e]; ab[e] = abund[idx * tb.E + e]; }
  }
  ref[idx] = (tb.lref >= 0) ? cat_model_band(tb, tb.lref, g, ab) : (T)1;
  flag[idx] = 1;
}

// One thread per sample: proposal of step t, whether it needs the model, and its normalizer
template <typename T>
__global__ void cat_propose_kernel(CatTab<T> tb, const T* grain, T* yg, T* ya, T* ref, unsigned char* flag, const T* chol,
                                   const int* active, int A, int nm, int stage, int t, u64 seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  flag[idx] = 0;
  if (!active[a]) return;
  T g[MAX_E], pg[MAX_E], pa[MAX_E];
  for (int e = 0; e < tb.E; e++) g[e] = grain[idx * tb.E + e];
  if (!cat_propose<T>(seed, a, stage, s, t, tb.E, chol + 3 * a, g, pg, pa)) return;
  for (int e = 0; e < tb.E; e++) { yg[idx * tb.E + e] = pg[e]; ya[idx * tb.E + e] = pa[e]; }
  ref[idx] = (tb.lref >= 0) ? cat_model_band(tb, tb.lref, pg, pa) : (T)1;
  flag[idx] = 1;
}

// One thread per SPT samples x BPT bands: squared residual of each element, sq[sample][band], bands lb to nb - 1
template <typename T>
__global__ void cat_grid_kernel(CatTab<T> tb, const T* obs, const T* grain, const T* abund, const T* ref,
                                const unsigned char* flag, T* sq, int A, int nm, int lb, int nb) {
  size_t s0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * SPT;
  int l0 = lb + (blockIdx.y * blockDim.y + threadIdx.y) * BPT;
  const size_t ns = (size_t)A * nm;
  for (int i = 0; i < SPT; i++) {
    size_t idx = s0 + i;
    if (idx >= ns) return;
    if (!flag[idx]) continue;
    int a = (int)(idx / nm);
    T g[MAX_E], ab[MAX_E];
    for (int e = 0; e < tb.E; e++) { g[e] = grain[idx * tb.E + e]; ab[e] = abund[idx * tb.E + e]; }
    for (int j = 0; j < BPT; j++) {
      int l = l0 + j;
      if (l >= nb) break;
      T d = obs[(size_t)a * tb.L + l] - cat_model_band(tb, l, g, ab) / ref[idx];
      sq[idx * tb.L + l] = d * d;
    }
  }
}

// Version 3. Same tile, but sample terms and band terms are computed once per thread and reused
template <typename T>
__global__ void cat_grid_reuse_kernel(CatTab<T> tb, const T* obs, const T* grain, const T* abund, const T* ref,
                                      const unsigned char* flag, T* sq, int A, int nm, int lb, int nb) {
  size_t s0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * SPT;
  int l0 = lb + (blockIdx.y * blockDim.y + threadIdx.y) * BPT;
  const size_t ns = (size_t)A * nm;
  const int E = tb.E;
  T f[SPT][MAX_E], g[SPT][MAX_E], rf[SPT];
  int row[SPT];  // asteroid of each sample, -1 = skip
  for (int i = 0; i < SPT; i++) {
    size_t idx = s0 + i;
    row[i] = -1;
    rf[i] = 1;
    if (idx >= ns || !flag[idx]) continue;
    row[i] = (int)(idx / nm);
    T sum = 0;
    for (int e = 0; e < E; e++) {
      g[i][e] = grain[idx * E + e];
      f[i][e] = abund[idx * E + e] / (tb.rho[e] * g[i][e]);  // wtperctof.m
      sum += f[i][e];
    }
    for (int e = 0; e < E; e++) f[i][e] /= sum;
    rf[i] = ref[idx];
  }
  for (int j = 0; j < BPT; j++) {
    int l = l0 + j;
    if (l >= nb) break;
    T se[MAX_E], si[MAX_E], c[MAX_E], a[MAX_E];
    for (int e = 0; e < E; e++)
      cat_band_terms(tb.n[(size_t)l * E + e], tb.k[(size_t)l * E + e], tb.lambda[l], &se[e], &si[e], &c[e], &a[e]);
    for (int i = 0; i < SPT; i++) {
      if (row[i] < 0) continue;
      T w = 0;
      for (int e = 0; e < E; e++) {
        T th = std::exp(-a[e] * g[i][e]);
        w += f[i][e] * (se[e] + c[e] * th / (1 - si[e] * th));
      }
      T d = obs[(size_t)row[i] * tb.L + l] - hapke_reflectance(w) / rf[i];
      sq[(s0 + i) * tb.L + l] = d * d;
    }
  }
}

// Version 8. Band-only terms of every (band, mineral), computed once per run: se, si, c, a at bt[(l*E + e)*4]
template <typename T>
__global__ void cat_bandterm_kernel(CatTab<T> tb, T* bt) {
  int it = blockIdx.x * blockDim.x + threadIdx.x;
  if (it >= tb.L * tb.E) return;
  T* b = bt + (size_t)it * 4;
  cat_band_terms(tb.n[it], tb.k[it], tb.lambda[it / tb.E], b, b + 1, b + 2, b + 3);
}

// Version 4. Same elements as version 3, sample terms filled once per block into shared memory.
// Version 8: band terms read from global memory (bt), exp from the table et
template <typename T>
__global__ void cat_grid_tile_kernel(CatTab<T> tb, const T* bt, const T* et, const T* obs, const T* grain, const T* abund,
                                     const T* ref, const unsigned char* flag, T* sq, int A, int nm, int lb, int nb) {
  SHARED T shs[TILE_NS * TILE_SW];
  SHARED int shrow[TILE_NS];  // asteroid of each sample, -1 = skip
  if (!TILE_FITS) return;  // never launched in that case, see catmip_main
  (void)et;                // not read when EXP_TABLE=0
  const size_t ns = (size_t)A * nm, s0 = (size_t)blockIdx.x * TILE_SAMPLES;
  const int l0 = lb + blockIdx.y * TILE_BANDS, E = tb.E;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
#ifdef CPU_EMU
  const int nth = 1;  // threads run one after another: thread 0 fills the whole tile
  if (tid == 0) {
#else
  const int nth = blockDim.x * blockDim.y;
  {
#endif
    for (int it = tid; it < TILE_SAMPLES; it += nth) {
      size_t idx = s0 + it;
      T* f = shs + it * TILE_SW;
      T* g = f + MAX_E;
      shrow[it] = -1;
      if (idx >= ns || !flag[idx]) continue;
      shrow[it] = (int)(idx / nm);
      T sum = 0;
      for (int e = 0; e < E; e++) {
        g[e] = grain[idx * E + e];
        f[e] = abund[idx * E + e] / (tb.rho[e] * g[e]);  // wtperctof.m
        sum += f[e];
      }
      for (int e = 0; e < E; e++) f[e] /= sum;
      f[2 * MAX_E] = ref[idx];
    }
  }
#ifndef CPU_EMU
  __syncthreads();
#endif
  for (int j = 0; j < BPT; j++) {
    int l = l0 + threadIdx.y * BPT + j;
    if (l >= nb) break;
    const T* b = bt + (size_t)l * E * 4;
    for (int i = 0; i < SPT; i++) {
      int is = threadIdx.x * SPT + i;
      if (shrow[is] < 0) continue;
      const T* f = shs + is * TILE_SW;
      const T* g = f + MAX_E;
      T w = 0;
      for (int e = 0; e < E; e++) {
#if EXP_TABLE
        T th = cat_exp_neg(et, b[e * 4 + 3] * g[e]);
#else
        T th = std::exp(-b[e * 4 + 3] * g[e]);
#endif
        w += f[e] * (b[e * 4] + b[e * 4 + 2] * th / (1 - b[e * 4 + 1] * th));
      }
      T d = obs[(size_t)shrow[is] * tb.L + l] - hapke_reflectance(w) / f[2 * MAX_E];
      sq[(s0 + is) * tb.L + l] = d * d;
    }
  }
}

// Row sums of sq over bands lb to nb - 1 in band order, as log likelihoods
template <typename T>
__global__ void cat_rowsum_kernel(const T* sq, T* llk, int A, int nm, int L, int lb, int nb) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  T sum = 0;
  for (int l = lb; l < nb; l++) sum += sq[idx * L + l];
  llk[idx] = (T)(-0.5 / CAT_VAR) * sum;
}

// One thread per sample: row sum (taken from rs if given), Metropolis test, update
template <typename T>
__global__ void cat_accept_kernel(const T* sq, const T* rs, const T* yg, const T* ya, const unsigned char* flag, T* grain, T* abund,
                                  T* llk, unsigned char* acc, const T* beta, int A, int nm, int E, int L, int nb, int stage,
                                  int t, u64 seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm || !flag[idx]) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  T ly;
  if (rs) {
    ly = rs[idx];
  } else {
    T sum = 0;
    for (int l = 0; l < nb; l++) sum += sq[idx * L + l];
    ly = (T)(-0.5 / CAT_VAR) * sum;
  }
  T u = cat_uniform<T>(seed, a, stage, s, SLOT_STEP + 64 * t + 48);
  int n = 16;  // one model evaluation, see cat_chain
  if (u <= std::exp(beta[a] * (ly - llk[idx]))) {
    for (int e = 0; e < E; e++) { grain[idx * E + e] = yg[idx * E + e]; abund[idx * E + e] = ya[idx * E + e]; }
    llk[idx] = ly;
    n++;
  }
  acc[idx] = (unsigned char)(acc[idx] + n);
}

constexpr int BOOK_NT = 256;  // threads per block in the one-block-per-asteroid kernels

// Sampler state of every asteroid, on the device
template <typename T>
struct CatBook {
  T *beta, *dbeta, *cm2, *chol;  // [A], [A], [A], [3A]
  int *active, *evals;           // [A]
};

// Version 6. Stage bookkeeping of cat_prepare_stage, one block per asteroid, thread v owns a chunk of the samples.
// cum, pick, src are [A*nm] scratch; src[i] = old sample that becomes new sample i
template <typename T>
__global__ void cat_book_kernel(CatBook<T> bk, const T* llk, const T* grain, T* cum, int* pick, int* src, int nm, int E,
                                int stage, u64 seed) {
  SHARED T p0[BOOK_NT], p1[BOOK_NT], p2[BOOK_NT], p3[BOOK_NT], p4[BOOK_NT], p5[BOOK_NT];
  SHARED T sh[5];  // two middle values, maximum, dbeta under test, sum of weights
  SHARED int phase;
  const int a = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
  BLOCK_BEGIN(tid);
  if (!bk.active[a]) return;
  const int C = (nm + nth - 1) / nth;
  const T* x = llk + (size_t)a * nm;
  const T* g = grain + (size_t)a * nm * E;
  T* cm = cum + (size_t)a * nm;
  int* pk = pick + (size_t)a * nm;
  int* sr = src + (size_t)a * nm;

  // median and maximum by counting ranks
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    for (int i = v * C; i < i1; i++) {
      int r = 0;
      for (int k = 0; k < nm; k++) r += (x[k] < x[i]) || (x[k] == x[i] && k < i);
      if (r == (nm - 1) / 2) sh[0] = x[i];
      if (r == nm / 2) sh[1] = x[i];
      if (r == nm - 1) sh[2] = x[i];
    }
  }
  if (tid == 0) { sh[3] = 1 - bk.beta[a]; phase = 0; }
  BLOCK_SYNC();
  const T med = (T)0.5 * (sh[0] + sh[1]), xmax = sh[2] - med;

  // catmip_calc_beta.m: every pass is one sum over the samples, thread 0 picks the next dbeta to test
  T x2 = 0, lo = 0, hi = 0;
  int it = 0;
  for (;;) {
    const T db = sh[3];
    BLOCK_FOR(v, tid, nth) {
      const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
      T s = 0, s2 = 0;
      for (int i = v * C; i < i1; i++) {
        T w = std::exp(((x[i] - med) - xmax) * db);
        s += w; s2 += w * w;
      }
      p0[v] = s; p1[v] = s2;
    }
    BLOCK_SYNC();
    if (tid == 0) {
      T s = 0, s2 = 0;
      for (int v = 0; v < nth; v++) { s += p0[v]; s2 += p1[v]; }
      T mean = s / nm, var = (s2 - nm * mean * mean) / (nm - 1);
      T cov = std::sqrt(var > 0 ? var : 0) / mean;
      if (phase == 0) {         // whole remaining step
        if (cov > 1) { x2 = bk.dbeta[a]; sh[3] = x2; phase = 1; } else phase = 4;
      } else if (phase == 1) {  // doubling from the last dbeta
        if (cov < 1) { x2 *= 2; sh[3] = x2; }
        else { T cap = 1 - bk.dbeta[a]; x2 = x2 < cap ? x2 : cap; sh[3] = x2; phase = 2; }
      } else if (phase == 2) {
        if (cov <= 1) phase = 4;
        else { lo = std::log((T)2.2250738585072014e-308); hi = std::log(x2); sh[3] = std::exp((T)0.5 * (lo + hi)); phase = 3; }
      } else {                  // bisection in log space, 64 steps
        T mid = (T)0.5 * (lo + hi);
        if (cov < 1) lo = mid; else hi = mid;
        sh[3] = std::exp((T)0.5 * (lo + hi));
        if (++it == 64) phase = 4;
      }
    }
    BLOCK_SYNC();
    if (phase == 4) break;
  }
  const T dbeta = sh[3];

  // weights, their running sum inside each chunk, weighted moments of the first two grain sizes
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    T c = 0, m0 = 0, m1 = 0, s00 = 0, s01 = 0, s11 = 0;
    for (int i = v * C; i < i1; i++) {
      T w = std::exp(((x[i] - med) - xmax) * dbeta);
      T g0 = g[(size_t)i * E], g1 = g[(size_t)i * E + 1];
      c += w; cm[i] = c;
      m0 += w * g0; m1 += w * g1;
      s00 += w * g0 * g0; s01 += w * g0 * g1; s11 += w * g1 * g1;
    }
    p0[v] = c; p1[v] = m0; p2[v] = m1; p3[v] = s00; p4[v] = s01; p5[v] = s11;
  }
  BLOCK_SYNC();
  if (tid == 0) {
    T tot = 0, m0 = 0, m1 = 0, s00 = 0, s01 = 0, s11 = 0;
    for (int v = 0; v < nth; v++) {
      T c = p0[v];
      p0[v] = tot;  // offset of chunk v
      tot += c;
      m0 += p1[v]; m1 += p2[v]; s00 += p3[v]; s01 += p4[v]; s11 += p5[v];
    }
    m0 /= tot; m1 /= tot; s00 /= tot; s01 /= tot; s11 /= tot;
    // catmip_calc_Sm.m, top-left 2x2 block only
    const T cm2 = bk.cm2[a];
    s00 = cm2 * (s00 - m0 * m0); s01 = cm2 * (s01 - m0 * m1); s11 = cm2 * (s11 - m1 * m1);
    T l11 = std::sqrt(s00 > (T)1e-300 ? s00 : (T)1e-300), l21 = s01 / l11, d = s11 - l21 * l21;
    bk.chol[3 * a] = l11; bk.chol[3 * a + 1] = l21; bk.chol[3 * a + 2] = std::sqrt(d > 0 ? d : 0);
    bk.beta[a] += dbeta; bk.dbeta[a] = dbeta;
    sh[4] = tot;
  }
  BLOCK_SYNC();
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    for (int i = v * C; i < i1; i++) cm[i] += p0[v];
  }
  BLOCK_SYNC();

  // multinomial resampling: sample i draws the first old sample whose cumulative weight is above u
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    for (int i = v * C; i < i1; i++) {
      T u = cat_uniform<T>(seed, a, stage, i, SLOT_RESAMPLE) * sh[4];
      int b0 = 0, b1 = nm;
      while (b0 < b1) {
        int mid = (b0 + b1) / 2;
        if (cm[mid] > u) b1 = mid; else b0 = mid + 1;
      }
      pk[i] = b0 < nm ? b0 : nm - 1;
    }
  }
  BLOCK_SYNC();
  // sorted order by rank: new sample r is the r-th smallest draw
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    for (int i = v * C; i < i1; i++) {
      int r = 0;
      for (int k = 0; k < nm; k++) r += (pk[k] < pk[i]) || (pk[k] == pk[i] && k < i);
      sr[r] = pk[i];
    }
  }
}

// One thread per sample: catmip_repopulate_theta.m into the second buffers
template <typename T>
__global__ void cat_gather_kernel(const T* grain, const T* abund, const T* llk, T* g2, T* a2, T* l2, const int* src,
                                  const int* active, int A, int nm, int E) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  int a = (int)(idx / nm);
  size_t from = active[a] ? (size_t)a * nm + src[idx] : idx;  // finished: keep its samples
  for (int e = 0; e < E; e++) { g2[idx * E + e] = grain[from * E + e]; a2[idx * E + e] = abund[from * E + e]; }
  l2[idx] = llk[from];
}

// One block per asteroid: accept and evaluation counts, cat_finish_stage
template <typename T>
__global__ void cat_finish_kernel(CatBook<T> bk, const unsigned char* acc, int nm, int nsteps) {
  SHARED int pa[BOOK_NT], pe[BOOK_NT];
  const int a = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
  BLOCK_BEGIN(tid);
  if (!bk.active[a]) {
    if (tid == 0) bk.evals[a] = 0;
    return;
  }
  const int C = (nm + nth - 1) / nth;
  BLOCK_FOR(v, tid, nth) {
    const int i1 = (v + 1) * C < nm ? (v + 1) * C : nm;
    int na = 0, ne = 0;
    for (int i = v * C; i < i1; i++) { na += acc[(size_t)a * nm + i] & 15; ne += acc[(size_t)a * nm + i] >> 4; }
    pa[v] = na; pe[v] = ne;
  }
  BLOCK_SYNC();
  if (tid == 0) {
    int na = 0, ne = 0;
    for (int v = 0; v < nth; v++) { na += pa[v]; ne += pe[v]; }
    double kc = (8.0 * na / ((double)nm * (nsteps - 1)) + 1.0) / 9.0;
    kc = kc > 1.0 ? 1.0 : kc < 0.1 ? 0.1 : kc;
    bk.cm2[a] = (T)(kc * kc);
    bk.evals[a] = ne;
    if (1 - bk.beta[a] < (T)CAT_BTOL) bk.active[a] = 0;
  }
}

template <typename T>
static T* dev_alloc(size_t count) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  return p;
}
template <typename T>
static T* dev_upload(const std::vector<T>& h) {
  T* p = dev_alloc<T>(h.size());
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template <typename T>
static void launch_grid(int cv, dim3 grid, dim3 block, CatTab<T> tb, const T* obs, const T* grain, const T* abund,
                        const T* ref, const unsigned char* flag, T* sq, int A, int nm, int lb, int nb, const T* bt,
                        const T* et) {
  if (grid.y == 0) return;  // no bands on this rank
  if (cv == 4) {
    LAUNCH(cat_grid_tile_kernel<T>, grid, block, tb, bt, et, obs, grain, abund, ref, flag, sq, A, nm, lb, nb);
  } else if (cv == 3) {
    LAUNCH(cat_grid_reuse_kernel<T>, grid, block, tb, obs, grain, abund, ref, flag, sq, A, nm, lb, nb);
  } else {
    LAUNCH(cat_grid_kernel<T>, grid, block, tb, obs, grain, abund, ref, flag, sq, A, nm, lb, nb);
  }
}

struct CatCheck {
  double model_rel = 0.0;   // kernel vs CPU log likelihoods on the reference samples
  double replay_bad = 0.0;  // share of samples that differ from a CPU replay of stage 1
  bool book = false;        // stage 1 bookkeeping kernels compared with cat_prepare_stage
  double book_beta = 0.0, book_chol = 0.0, book_map = 0.0;  // relative differences, share of the resampling map that differs
  int book_n = 0;
};

struct CatRun {
  double kernel_ms = 0.0, book_ms = 0.0, evals = 0.0;  // book_ms: bookkeeping kernels, counted in kernel_ms
  double h2d = 0.0, d2h = 0.0;                         // bytes over the bus inside the stage loop
  double comm_ms = 0.0;                                // version 7: host time in the exchange (copies, MPI)
  double d2d = 0.0;                                    // bytes of row sums added GPU to GPU in the stage loop (NCCL)
};

// One full run; check may be null
template <typename T>
static void gpu_catmip(int cv, const Problem& pb, const Params& p, const CatOpts& o, const CatPar& par, bool bug,
                       std::vector<CatResult>& out,
                       CatRun* run, const std::vector<double>* ref_grain, const std::vector<double>* ref_abund,
                       const std::vector<double>* ref_llk, CatCheck* check) {
  const int A = p.A, L = p.L, E = p.E, nm = o.nm;
  const int nb = bug ? L - std::max(1, L / 8) : L;  // --bug: the kernels ignore the last eighth of the bands
  const size_t ns = (size_t)A * nm;
  const bool gbook = cv == 4 && !o.host_book;       // version 6: stage bookkeeping in kernels
  // Version 7: rank r of X owns a contiguous range of bands, the first L % X ranks one more
  const bool split = par.size > 1, root = par.rank == 0;
  const int b0 = par.rank * (L / par.size) + std::min(par.rank, L % par.size);
  const int b1 = b0 + L / par.size + (par.rank < L % par.size);
  const int lb = std::min(b0, nb), le = std::min(b1, nb);

  std::vector<T> hn(pb.n.begin(), pb.n.end()), hk(pb.k.begin(), pb.k.end()), hrho(pb.rho.begin(), pb.rho.end()),
      hl(pb.lambda.begin(), pb.lambda.end()), hobs(pb.obs.begin(), pb.obs.end());

  T *dn = dev_upload(hn), *dk = dev_upload(hk), *drho = dev_upload(hrho), *dl = dev_upload(hl), *dobs = dev_upload(hobs);
  CatTab<T> tb = {dn, dk, drho, dl, E, L, pb.normalize ? pb.lref : -1};
  CatTab<T> htb = tb;  // same tables on the host, for the replay check
  htb.n = hn.data(); htb.k = hk.data(); htb.rho = hrho.data(); htb.lambda = hl.data();

  T *dgrain = dev_alloc<T>(ns * E), *dabund = dev_alloc<T>(ns * E), *dllk = dev_alloc<T>(ns), *dbeta = dev_alloc<T>(A),
    *dchol = dev_alloc<T>(3 * (size_t)A);
  unsigned char* dacc = dev_alloc<unsigned char>(ns);
  int* dactive = dev_alloc<int>(A);
  std::vector<T> hgrain(ns * E), habund(ns * E), hllk(ns), g2(ns * E), a2(ns * E), l2(ns), hbeta(A, 0), hchol(3 * (size_t)A, 0);
  std::vector<unsigned char> hacc(ns);
  std::vector<int> hactive(A, 1), src, hev(A, 0);
  std::vector<CatState> st(A);
  std::vector<double> dg((size_t)nm * E);

  dim3 block(256), grid((unsigned)((ns + 255) / 256));
  // Versions 1 to 4: proposals, normalizers, evaluate flags, squared residuals [sample][band]
  T *dyg = nullptr, *dya = nullptr, *dref = nullptr, *dsq = nullptr;
  unsigned char* dflag = nullptr;
  if (cv >= 1) {
    dyg = dev_alloc<T>(ns * E); dya = dev_alloc<T>(ns * E); dref = dev_alloc<T>(ns); dsq = dev_alloc<T>(ns * L);
    dflag = dev_alloc<unsigned char>(ns);
  }
  // Version 8: band terms [L*E*4] and the exp table, built once per run, in global memory
  T *dbt = nullptr, *dexp = nullptr;
  if (cv == 4) {
    dbt = dev_alloc<T>((size_t)L * E * 4);
    const std::vector<double> et = cat_exp_table();
    dexp = dev_upload(std::vector<T>(et.begin(), et.end()));
  }
  T* dpart = nullptr;  // row sums over this rank's bands, then over all bands
  double *hpart = nullptr, *hsum = nullptr;  // pinned
  if (split) {
    dpart = dev_alloc<T>(ns);
    if (!IN_STREAM) {
      CUDA_CHECK(cudaMallocHost(&hpart, ns * sizeof(double))); CUDA_CHECK(cudaMallocHost(&hsum, ns * sizeof(double)));
    }
    CUDA_CHECK(cudaMemset(dsq, 0, ns * L * sizeof(T)));
  }
  // Version 6: second sample buffers, scratch and per-asteroid state
  T *dg2 = nullptr, *da2 = nullptr, *dl2 = nullptr, *dcum = nullptr, *ddb = nullptr, *dcm2 = nullptr;
  int *dpick = nullptr, *dsrc = nullptr, *dev = nullptr;
  CatBook<T> bk = {};
  if (gbook) {
    dg2 = dev_alloc<T>(ns * E); da2 = dev_alloc<T>(ns * E); dl2 = dev_alloc<T>(ns); dcum = dev_alloc<T>(ns);
    dpick = dev_alloc<int>(ns); dsrc = dev_alloc<int>(ns); dev = dev_alloc<int>(A);
    const CatState s0;
    ddb = dev_upload(std::vector<T>(A, (T)s0.dbeta)); dcm2 = dev_upload(std::vector<T>(A, (T)s0.cm2));
    CUDA_CHECK(cudaMemcpy(dbeta, hbeta.data(), A * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dactive, hactive.data(), A * sizeof(int), cudaMemcpyHostToDevice));
    bk = {dbeta, ddb, dcm2, dchol, dactive, dev};
  }
  // x over sample groups (grid.y is limited to 65535), y over band groups
  dim3 block2(32, 8), grid2((unsigned)(((ns + SPT - 1) / SPT + 31) / 32), (unsigned)(((le - lb + BPT - 1) / BPT + 7) / 8));
  dim3 blockb(BOOK_NT), gridb((unsigned)A);
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  double kms = 0.0, bms = 0.0, nev = (double)ns;  // one model evaluation per sample in the init kernel
  double h2d = 0.0, d2h = 0.0, d2d = 0.0, cms = 0.0;
  float ms = 0.0f;
  int stage = 0;
  auto kbeg = [&] { CUDA_CHECK(cudaEventRecord(e0, launch_stream)); };
  auto kend = [&] {
    CUDA_CHECK(cudaEventRecord(e1, launch_stream)); CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    kms += ms;
    return (double)ms;
  };
  // copies inside the stage loop, counted
  auto up = [&](void* d, const void* s, size_t bytes) { CUDA_CHECK(cudaMemcpy(d, s, bytes, cudaMemcpyHostToDevice)); h2d += (double)bytes; };
  auto down = [&](void* d, const void* s, size_t bytes) { CUDA_CHECK(cudaMemcpy(d, s, bytes, cudaMemcpyDeviceToHost)); d2h += (double)bytes; };
  // Sum of every rank's partial row sums, in place, same bits on every rank
  auto combine = [&](T* d) {
    if (!split || o.bug_comm) return;  // --bug-comm: every rank keeps its own part
#if defined(USE_NCCL)
    // queued behind the kernels: no host wait, no copy
    NCCL_CHECK(ncclAllReduce(d, d, ns, ncclDouble, ncclSum, (ncclComm_t)par.nccl, launch_stream));
    if (stage > 0) d2d += (double)(ns * sizeof(T));
#elif defined(USE_MPI)
    // host buffers, reduce on rank 0, broadcast
    static_assert(sizeof(T) == sizeof(double), "MPI_DOUBLE");
    auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(hpart, d, ns * sizeof(T), cudaMemcpyDeviceToHost));
    MPI_Reduce(hpart, hsum, (int)ns, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Bcast(hsum, (int)ns, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    CUDA_CHECK(cudaMemcpy(d, hsum, ns * sizeof(T), cudaMemcpyHostToDevice));
    cms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stage > 0) { h2d += (double)(ns * sizeof(T)); d2h += (double)(ns * sizeof(T)); }
#else
    (void)d;
#endif
  };

  kbeg();
  if (cv == 0) {
    LAUNCH(cat_init_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, p.seed, nb);
  } else {
    if (cv == 4) {
      LAUNCH(cat_bandterm_kernel<T>, dim3((unsigned)((L * E + 255) / 256)), block, tb, dbt);
    }
    LAUNCH(cat_setup_kernel<T>, grid, block, tb, dgrain, dabund, dref, dflag, A, nm, p.seed, 1);
    launch_grid<T>(cv, grid2, block2, tb, dobs, dgrain, dabund, dref, dflag, dsq, A, nm, lb, le, dbt, dexp);
    LAUNCH(cat_rowsum_kernel<T>, grid, block, dsq, dllk, A, nm, L, lb, le);
  }
  if (IN_STREAM) combine(dllk);
  kend();
  if (!IN_STREAM) combine(dllk);

  int nactive = A;
  while (nactive > 0) {
    ++stage;
    if (gbook) {
      if (check && root && stage == 1) {  // input of the bookkeeping, for the host comparison (not counted, check only)
        CUDA_CHECK(cudaMemcpy(hgrain.data(), dgrain, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
      }
      kbeg();
      LAUNCH(cat_book_kernel<T>, gridb, blockb, bk, dllk, dgrain, dcum, dpick, dsrc, nm, E, stage, p.seed);
      LAUNCH(cat_gather_kernel<T>, grid, block, dgrain, dabund, dllk, dg2, da2, dl2, dsrc, dactive, A, nm, E);
      bms += kend();
      std::swap(dgrain, dg2); std::swap(dabund, da2); std::swap(dllk, dl2);
      CUDA_CHECK(cudaMemset(dacc, 0, ns));
      if (check && root && stage == 1) {
        std::vector<int> hsrc(ns);
        CUDA_CHECK(cudaMemcpy(hsrc.data(), dsrc, ns * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hbeta.data(), dbeta, A * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hchol.data(), dchol, 3 * (size_t)A * sizeof(T), cudaMemcpyDeviceToHost));
        const int na = std::min(A, 4);
        long bad = 0;
        for (int a = 0; a < na; a++) {
          const size_t o0 = (size_t)a * nm;
          CatState s;
          s.llk.assign(hllk.begin() + o0, hllk.begin() + o0 + nm);
          for (size_t i = 0; i < (size_t)nm * E; i++) dg[i] = hgrain[o0 * E + i];
          double chol[3];
          cat_prepare_stage(s, dg.data(), nm, E, p.seed, a, chol, src);
          check->book_beta = std::max(check->book_beta, std::fabs((double)hbeta[a] - s.beta) / s.beta);
          for (int j = 0; j < 3; j++)
            check->book_chol = std::max(check->book_chol, std::fabs((double)hchol[3 * (size_t)a + j] - chol[j]) /
                                                              std::max(std::fabs(chol[j]), 1e-300));
          for (int i = 0; i < nm; i++) bad += hsrc[o0 + i] != src[i];
        }
        check->book = true; check->book_n = na;
        check->book_map = (double)bad / ((double)na * nm);
        // resampled state, for the replay below
        CUDA_CHECK(cudaMemcpy(g2.data(), dgrain, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a2.data(), dabund, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(l2.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
      }
    } else {
      down(hgrain.data(), dgrain, ns * E * sizeof(T));
      down(habund.data(), dabund, ns * E * sizeof(T));
      down(hllk.data(), dllk, ns * sizeof(T));
      for (int a = 0; a < A; a++) {
        const size_t o0 = (size_t)a * nm;
        if (!hactive[a]) {  // finished: keep its samples
          std::copy_n(&hgrain[o0 * E], (size_t)nm * E, &g2[o0 * E]);
          std::copy_n(&habund[o0 * E], (size_t)nm * E, &a2[o0 * E]);
          std::copy_n(&hllk[o0], nm, &l2[o0]);
          continue;
        }
        st[a].llk.assign(hllk.begin() + o0, hllk.begin() + o0 + nm);
        for (size_t i = 0; i < (size_t)nm * E; i++) dg[i] = hgrain[o0 * E + i];
        double chol[3];
        cat_prepare_stage(st[a], dg.data(), nm, E, p.seed, a, chol, src);
        for (int s = 0; s < nm; s++) {
          std::copy_n(&hgrain[(o0 + src[s]) * E], E, &g2[(o0 + s) * E]);
          std::copy_n(&habund[(o0 + src[s]) * E], E, &a2[(o0 + s) * E]);
          l2[o0 + s] = hllk[o0 + src[s]];
        }
        hbeta[a] = (T)st[a].beta;
        for (int j = 0; j < 3; j++) hchol[3 * (size_t)a + j] = (T)chol[j];
      }
      up(dgrain, g2.data(), ns * E * sizeof(T));
      up(dabund, a2.data(), ns * E * sizeof(T));
      up(dllk, l2.data(), ns * sizeof(T));
      up(dbeta, hbeta.data(), A * sizeof(T));
      up(dchol, hchol.data(), 3 * (size_t)A * sizeof(T));
      up(dactive, hactive.data(), A * sizeof(int));
      CUDA_CHECK(cudaMemset(dacc, 0, ns));
    }

    kbeg();
    if (cv == 0) {
      LAUNCH(cat_stage_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, dacc, dbeta, dchol, dactive, A, nm, o.nsteps,
             stage, p.seed, nb);
    } else {
      for (int t = 0; t < o.nsteps - 1; t++) {
        LAUNCH(cat_propose_kernel<T>, grid, block, tb, dgrain, dyg, dya, dref, dflag, dchol, dactive, A, nm, stage, t, p.seed);
        launch_grid<T>(cv, grid2, block2, tb, dobs, dyg, dya, dref, dflag, dsq, A, nm, lb, le, dbt, dexp);
        if (split) {  // this rank's part of every row sum, then the sum over the ranks
          LAUNCH(cat_rowsum_kernel<T>, grid, block, dsq, dpart, A, nm, L, lb, le);
          if (!IN_STREAM) kend();
          combine(dpart);
          if (!IN_STREAM) kbeg();
        }
        LAUNCH(cat_accept_kernel<T>, grid, block, dsq, dpart, dyg, dya, dflag, dgrain, dabund, dllk, dacc, dbeta, A, nm, E, L, nb,
               stage, t, p.seed);
      }
    }
    kend();

    if (check && root && stage == 1) {  // replay stage 1 on the CPU in the same precision
      CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
      const int na = std::min(A, 4);
      long bad = 0;
      for (int a = 0; a < na; a++)
        for (int s = 0; s < nm; s++) {
          const size_t i = (size_t)a * nm + s;
          T g[MAX_E], ab[MAX_E], l = l2[i];
          std::copy_n(&g2[i * E], E, g); std::copy_n(&a2[i * E], E, ab);
          cat_chain<T>(p.seed, a, 1, s, o.nsteps, htb, &hobs[(size_t)a * L], hbeta[a], &hchol[3 * (size_t)a], g, ab, &l, L);
          if (std::fabs((double)l - (double)hllk[i]) > 1e-3 * std::fabs((double)l) + 1e-6) ++bad;
        }
      check->replay_bad = (double)bad / ((double)na * nm);
    }

    if (gbook) {  // only the active flags and evaluation counts come back
      kbeg();
      LAUNCH(cat_finish_kernel<T>, gridb, blockb, bk, dacc, nm, o.nsteps);
      bms += kend();
      const std::vector<int> was(hactive);
      down(hactive.data(), dactive, A * sizeof(int));
      down(hev.data(), dev, A * sizeof(int));
      double sev = 0.0;
      for (int a = 0; a < A; a++) {
        if (!was[a]) continue;
        sev += hev[a];
        st[a].stage = stage;
        if (!hactive[a]) --nactive;
      }
      nev += sev;
#ifdef USE_MPI
      if (split && !o.bug_comm) {  // every rank must have made the same decisions
        auto t0 = std::chrono::steady_clock::now();
        double mine[2] = {(double)nactive, sev}, all[2];
        MPI_Allreduce(mine, all, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        cms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (all[0] != par.size * mine[0] || all[1] != par.size * mine[1]) {
          fprintf(stderr, "rank %d: the ranks disagree after stage %d\n", par.rank, stage);
          MPI_Abort(MPI_COMM_WORLD, 3);
        }
      }
#endif
    } else {
      down(hacc.data(), dacc, ns);
      for (int a = 0; a < A; a++) {
        if (!hactive[a]) continue;
        long acc = 0;
        for (int s = 0; s < nm; s++) { acc += hacc[(size_t)a * nm + s] & 15; nev += hacc[(size_t)a * nm + s] >> 4; }
        cat_finish_stage(st[a], acc, (long)nm * (o.nsteps - 1) - acc);
        if (st[a].done) { hactive[a] = 0; --nactive; }
      }
    }
  }

  CUDA_CHECK(cudaMemcpy(hgrain.data(), dgrain, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(habund.data(), dabund, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
  if (gbook) {
    CUDA_CHECK(cudaMemcpy(hbeta.data(), dbeta, A * sizeof(T), cudaMemcpyDeviceToHost));
    for (int a = 0; a < A; a++) st[a].beta = (double)hbeta[a];
  }
#ifdef USE_MPI
  if (split && !o.bug_comm) {  // every rank must end with rank 0's samples, bit for bit
    double mine = 0.0, first;
    for (size_t i = 0; i < ns; i++) mine += (double)hllk[i];
    first = mine;
    MPI_Bcast(&first, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (first != mine) {
      fprintf(stderr, "rank %d: final samples differ from rank 0\n", par.rank);
      MPI_Abort(MPI_COMM_WORLD, 3);
    }
  }
#endif
  out.assign(A, CatResult());
  std::vector<double> da((size_t)nm * E), dll(nm);
  for (int a = 0; a < A; a++) {
    const size_t o0 = (size_t)a * nm;
    for (size_t i = 0; i < (size_t)nm * E; i++) { dg[i] = hgrain[o0 * E + i]; da[i] = habund[o0 * E + i]; }
    for (int s = 0; s < nm; s++) dll[s] = hllk[o0 + s];
    cat_summarize(dg.data(), da.data(), dll.data(), nm, E, st[a], out[a]);
  }
  run->kernel_ms = kms; run->book_ms = bms; run->evals = nev; run->h2d = h2d; run->d2h = d2h; run->d2d = d2d;

  if (check) {  // the kernel's model on the reference's final samples
    std::vector<T> rg(ns * E), ra(ns * E);
    if (root) { std::copy(ref_grain->begin(), ref_grain->end(), rg.begin()); std::copy(ref_abund->begin(), ref_abund->end(), ra.begin()); }
#ifdef USE_MPI
    if (split) {
      MPI_Bcast(rg.data(), (int)(ns * E), MPI_DOUBLE, 0, MPI_COMM_WORLD);
      MPI_Bcast(ra.data(), (int)(ns * E), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
#endif
    const double cms0 = cms;
    CUDA_CHECK(cudaMemcpy(dgrain, rg.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dabund, ra.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    if (cv == 0) {
      LAUNCH(cat_llk_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, nb);
    } else {
      LAUNCH(cat_setup_kernel<T>, grid, block, tb, dgrain, dabund, dref, dflag, A, nm, p.seed, 0);
      launch_grid<T>(cv, grid2, block2, tb, dobs, dgrain, dabund, dref, dflag, dsq, A, nm, lb, le, dbt, dexp);
      LAUNCH(cat_rowsum_kernel<T>, grid, block, dsq, dllk, A, nm, L, lb, le);
      combine(dllk);
    }
    cms = cms0;
    CUDA_CHECK(cudaStreamSynchronize(launch_stream));
    if (root) {
      CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < ns; i++) {
        double d = (double)hllk[i] - (*ref_llk)[i];
        num += d * d; den += (*ref_llk)[i] * (*ref_llk)[i];
      }
      check->model_rel = std::sqrt(num / den);
    }
  }
  run->comm_ms = cms;

  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  cudaFree(dn); cudaFree(dk); cudaFree(drho); cudaFree(dl); cudaFree(dobs);
  cudaFree(dgrain); cudaFree(dabund); cudaFree(dllk); cudaFree(dbeta); cudaFree(dchol); cudaFree(dacc); cudaFree(dactive);
  cudaFree(dyg); cudaFree(dya); cudaFree(dref); cudaFree(dsq); cudaFree(dflag);
  cudaFree(dg2); cudaFree(da2); cudaFree(dl2); cudaFree(dcum); cudaFree(ddb); cudaFree(dcm2);
  cudaFree(dpick); cudaFree(dsrc); cudaFree(dev); cudaFree(dpart); cudaFree(dbt); cudaFree(dexp);
  if (hpart) { cudaFreeHost(hpart); cudaFreeHost(hsum); }
}

static void run_one(int cv, const Problem& pb, const Params& p, const CatOpts& o, const CatPar& par, bool bug,
                    std::vector<CatResult>& out,
                    CatRun* run, const std::vector<double>* rg, const std::vector<double>* ra,
                    const std::vector<double>* rl, CatCheck* check) {
  gpu_catmip<double>(cv, pb, p, o, par, bug, out, run, rg, ra, rl, check);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// cversion < 0 runs every version against one reference run; with MPI every rank runs this, rank 0 prints and checks
int catmip_main(const Problem& pb, const Params& p, const CatOpts& o, const CatPar& par, int cversion, int reps,
                bool skip_ref, bool bug, const std::string& out_csv) {
  if (p.E < 2) { fprintf(stderr, "catmip needs E >= 2\n"); return 2; }
  const bool root = par.rank == 0;
#ifdef USE_MPI
  {
    const int b0 = par.rank * (p.L / par.size) + std::min(par.rank, p.L % par.size);
    printf("RANK rank=%d of %d gpu=%d of %d bands=%d..%d\n", par.rank, par.size, par.gpu, par.ngpu, b0,
           b0 + p.L / par.size + (par.rank < p.L % par.size) - 1);
  }
#endif
  if (root)
    printf("PROBLEM method=catmip A=%d L=%d E=%d seed=%llu nm=%d nsteps=%d reps=%d%s\n", p.A, p.L, p.E,
         (unsigned long long)p.seed, o.nm, o.nsteps, reps, bug ? " BUG_INJECTED" : o.bug_comm ? " COMM_BUG_INJECTED" : "");
  std::vector<CatResult> ref, gpu;
  std::vector<double> rg, ra, rl;
  double cpu_ms = 0.0;
  if (!skip_ref && root) {
    auto t0 = std::chrono::steady_clock::now();
    reference_catmip(pb, p, o, ref, &rg, &ra, &rl);
    cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double stages = 0.0;
    for (const CatResult& r : ref) stages += r.stages;
    printf("REFERENCE method=catmip cpu_ms=%.1f mean_stages=%.1f\n", cpu_ms, stages / p.A);
  }

  int rc = 0;
  for (int cv = (cversion < 0 ? 0 : cversion); cv <= (cversion < 0 ? CAT_NVERSIONS - 1 : cversion); cv++) {
    if (cv == 4 && !TILE_FITS) {
      if (root) printf("SKIP method=catmip cversion=4 does not fit in shared memory: SPT=%d BPT=%d MAX_E=%d needs %d of %d bytes\n",
             SPT, BPT, MAX_E, TILE_BYTES, 48 * 1024);
      rc = 1;
      continue;
    }
    CatCheck check;
    std::vector<double> kms, ems, bks, cms;
    CatRun run;
    run_one(cv, pb, p, o, par, bug, gpu, &run, &rg, &ra, &rl, skip_ref ? nullptr : &check);  // warm-up, also does the checks
    for (int r = 0; r < reps; r++) {
      auto t0 = std::chrono::steady_clock::now();
      run_one(cv, pb, p, o, par, bug, gpu, &run, nullptr, nullptr, nullptr, nullptr);
      ems.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      kms.push_back(run.kernel_ms); bks.push_back(run.book_ms); cms.push_back(run.comm_ms);
    }
    if (!root) continue;
    double stages = 0.0;
    for (const CatResult& r : gpu) stages += r.stages;
    printf("TIMING method=catmip cversion=%d kernel_median_ms=%.4f min_ms=%.4f max_ms=%.4f reps=%d mean_stages=%.1f "
           "evals=%.0f ns_per_eval=%.2f\n", cv,
           median(kms), *std::min_element(kms.begin(), kms.end()), *std::max_element(kms.begin(), kms.end()), reps,
           stages / p.A, run.evals, median(kms) * 1e6 / run.evals);
    printf("BUS method=catmip cversion=%d bookkeeping=%s stage_loop_h2d_bytes=%.0f stage_loop_d2h_bytes=%.0f "
           "book_kernel_ms=%.4f\n", cv, (cv == 4 && !o.host_book) ? "gpu" : "host", run.h2d, run.d2h, median(bks));
#ifdef USE_MPI
    {
      // nccl: the exchange is inside kernel_ms, comm_ms is the host's per-stage agreement test only
      const double km = median(kms), cm = median(cms), nsd = (double)p.A * o.nm * 8.0;
      printf("SCALING method=catmip cversion=%d exchange=%s ranks=%d kernel_ms=%.4f comm_ms=%.4f comm_share=%.4f total_ms=%.4f "
             "ranks_identical=%s\n", cv, par.size > 1 ? EXCHANGE : "none", par.size, km, cm, cm / (km + cm), km + cm,
             o.bug_comm ? "not_checked" : "yes");
      if (par.size > 1)
        printf("EXCHANGE method=catmip cversion=%d exchange=%s ranks=%d bytes_per_sweep=%.0f bytes_per_stage=%.0f "
               "host_staged_bytes=%.0f device_to_device_bytes=%.0f (per rank, each direction)\n", cv, EXCHANGE, par.size, nsd,
               nsd * (o.nsteps - 1), IN_STREAM ? 0.0 : run.d2h, run.d2d);
    }
#endif
    if (!skip_ref) {
      // Identical chains expected in double, sampling noise in single
      double dmax = 0.0, lsum = 0.0, lref = 0.0;
      int same_stages = 0;
      for (int a = 0; a < p.A; a++) {
        same_stages += gpu[a].stages == ref[a].stages;
        lsum += gpu[a].mean_llk; lref += ref[a].mean_llk;
        for (int e = 0; e < p.E; e++) dmax = std::max(dmax, std::fabs(gpu[a].mean_abund[e] - ref[a].mean_abund[e]));
      }
      const double tol = MODEL_TOL;
      // statistical check only where the answer is known (the paper's example)
      const bool book_ok = !check.book ||
                           (check.book_beta <= BOOK_TOL && check.book_chol <= BOOK_TOL && check.book_map <= REPLAY_TOL);
      const bool pass = check.model_rel <= tol && check.replay_bad <= REPLAY_TOL && book_ok &&
                        (pb.normalize || dmax <= ABUND_TOL);
      printf("VERIFY method=catmip cversion=%d model_rel_l2=%.3e tol=%.0e replay_diff_share=%.4f tol=%.2f %s\n", cv,
             check.model_rel, tol, check.replay_bad, REPLAY_TOL, pass ? "PASS" : "FAIL");
      if (check.book)
        printf("BOOKKEEPING method=catmip cversion=%d stage=1 asteroids=%d beta_rel_diff=%.3e chol_rel_diff=%.3e "
               "resample_map_diff_share=%.4f %s\n", cv, check.book_n, check.book_beta, check.book_chol, check.book_map,
               book_ok ? "PASS" : "FAIL");
      printf("POSTERIOR method=catmip cversion=%d max_abund_mean_diff=%.3e mean_llk_rel_diff=%.3e same_stage_count=%d/%d\n", cv,
             dmax, std::fabs(lsum - lref) / std::fabs(lref), same_stages, p.A);
      printf("E2E method=catmip cversion=%d gpu_end_to_end_ms=%.3f cpu_ref_ms=%.3f speedup=%.1f\n", cv, median(ems), cpu_ms,
             cpu_ms / median(ems));
      if (!pass) rc = 1;
    } else {
      printf("E2E method=catmip cversion=%d gpu_end_to_end_ms=%.3f\n", cv, median(ems));
    }
  }

  if (!out_csv.empty() && root) {
    FILE* f = fopen(out_csv.c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_csv.c_str()); return 2; }
    fprintf(f, "asteroid,class,stages,map_llk");
    for (const char* col : {"frac_mean", "frac_sd", "frac_map", "grain_um_mean", "grain_um_sd", "grain_um_map"})
      for (int e = 0; e < p.E; e++) fprintf(f, ",%s_%s", pb.mineral[e].c_str(), col);
    fprintf(f, "\n");
    for (int a = 0; a < p.A; a++) {
      const CatResult& r = gpu[a];
      fprintf(f, "%s,%s,%d,%.4f", pb.asteroid[a].c_str(), pb.cls[a].c_str(), r.stages, r.map_llk);
      for (const std::vector<double>* v : {&r.mean_abund, &r.sd_abund, &r.map_abund})
        for (int e = 0; e < p.E; e++) fprintf(f, ",%.4f", (*v)[e]);
      for (const std::vector<double>* v : {&r.mean_grain, &r.sd_grain, &r.map_grain})
        for (int e = 0; e < p.E; e++) fprintf(f, ",%.1f", (*v)[e]);
      fprintf(f, "\n");
    }
    fclose(f);
  }
  return rc;
}
