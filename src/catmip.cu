// CATMIP on the GPU, double precision, stage bookkeeping stays on the host
// Version 0: one thread per sample runs its whole chain
// Version 1: data parallel, each Metropolis step is a sweep over the samples x bands grid
// Version 2: version 1's kernels, the experiment is the SPT x BPT build setting
// Version 3: the grid kernel reuses sample terms and band terms inside a thread
// Version 4: sample terms and band terms computed once per block, in shared memory
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "catmip.h"
#include "catmip_host.h"
#include "gpu_util.h"

constexpr double MODEL_TOL = 1e-9;   // relative L2 error of the kernel's log likelihoods
constexpr double ABUND_TOL = 0.06;   // mean abundance vs the reference, absolute-reflectance input only
constexpr double REPLAY_TOL = 0.01;  // share of samples allowed to differ after one replayed stage

#ifndef SPT
#define SPT 1  // samples per thread (versions 1 to 4)
#endif
#ifndef BPT
#define BPT 1  // bands per thread (versions 1 to 4)
#endif
#ifndef TILE_E
#define TILE_E 6  // minerals in the shared-memory layout of version 4
#endif

// Version 4 tile: one block of 32 x 8 threads covers 32*SPT samples x 8*BPT bands
constexpr int TILE_SAMPLES = 32 * SPT, TILE_BANDS = 8 * BPT;
constexpr int TILE_SW = 2 * TILE_E + 1;  // doubles per sample: f, g, normalizer
constexpr int TILE_BYTES = TILE_BANDS * TILE_E * 4 * 8 + TILE_SAMPLES * (TILE_SW * 8 + 4);
constexpr bool TILE_FITS = TILE_BYTES <= 48 * 1024;  // default shared memory per block
constexpr int TILE_NS = TILE_FITS ? TILE_SAMPLES : 1, TILE_NB = TILE_FITS ? TILE_BANDS : 1;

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

// One thread per SPT samples x BPT bands: squared residual of each element, sq[sample][band]
template <typename T>
__global__ void cat_grid_kernel(CatTab<T> tb, const T* obs, const T* grain, const T* abund, const T* ref,
                                const unsigned char* flag, T* sq, int A, int nm, int nb) {
  size_t s0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * SPT;
  int l0 = (blockIdx.y * blockDim.y + threadIdx.y) * BPT;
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
                                      const unsigned char* flag, T* sq, int A, int nm, int nb) {
  size_t s0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * SPT;
  int l0 = (blockIdx.y * blockDim.y + threadIdx.y) * BPT;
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

// Version 4. Same elements as version 3, terms filled once per block into shared memory
template <typename T>
__global__ void cat_grid_tile_kernel(CatTab<T> tb, const T* obs, const T* grain, const T* abund, const T* ref,
                                     const unsigned char* flag, T* sq, int A, int nm, int nb) {
#ifdef CPU_EMU
  static T shb[TILE_NB * TILE_E * 4], shs[TILE_NS * TILE_SW];
  static int shrow[TILE_NS];
#else
  __shared__ T shb[TILE_NB * TILE_E * 4], shs[TILE_NS * TILE_SW];
  __shared__ int shrow[TILE_NS];  // asteroid of each sample, -1 = skip
#endif
  if (!TILE_FITS) return;  // never launched in that case, see catmip_main
  const size_t ns = (size_t)A * nm, s0 = (size_t)blockIdx.x * TILE_SAMPLES;
  const int l0 = blockIdx.y * TILE_BANDS, E = tb.E;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
#ifdef CPU_EMU
  const int nth = 1;  // threads run one after another: thread 0 fills the whole tile
  if (tid == 0) {
#else
  const int nth = blockDim.x * blockDim.y;
  {
#endif
    for (int it = tid; it < TILE_BANDS * E; it += nth) {
      int jb = it / E, e = it % E, l = l0 + jb;
      if (l >= nb) continue;
      T* b = shb + (jb * TILE_E + e) * 4;  // se, si, c, a
      cat_band_terms(tb.n[(size_t)l * E + e], tb.k[(size_t)l * E + e], tb.lambda[l], b, b + 1, b + 2, b + 3);
    }
    for (int it = tid; it < TILE_SAMPLES; it += nth) {
      size_t idx = s0 + it;
      T* f = shs + it * TILE_SW;
      T* g = f + TILE_E;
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
      f[2 * TILE_E] = ref[idx];
    }
  }
#ifndef CPU_EMU
  __syncthreads();
#endif
  for (int j = 0; j < BPT; j++) {
    int jb = threadIdx.y * BPT + j, l = l0 + jb;
    if (l >= nb) break;
    const T* b = shb + jb * TILE_E * 4;
    for (int i = 0; i < SPT; i++) {
      int is = threadIdx.x * SPT + i;
      if (shrow[is] < 0) continue;
      const T* f = shs + is * TILE_SW;
      const T* g = f + TILE_E;
      T w = 0;
      for (int e = 0; e < E; e++) {
        T th = std::exp(-b[e * 4 + 3] * g[e]);
        w += f[e] * (b[e * 4] + b[e * 4 + 2] * th / (1 - b[e * 4 + 1] * th));
      }
      T d = obs[(size_t)shrow[is] * tb.L + l] - hapke_reflectance(w) / f[2 * TILE_E];
      sq[(s0 + is) * tb.L + l] = d * d;
    }
  }
}

// Row sums of sq in band order, as log likelihoods
template <typename T>
__global__ void cat_rowsum_kernel(const T* sq, T* llk, int A, int nm, int L, int nb) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm) return;
  T sum = 0;
  for (int l = 0; l < nb; l++) sum += sq[idx * L + l];
  llk[idx] = (T)(-0.5 / CAT_VAR) * sum;
}

// One thread per sample: row sum, Metropolis test, update
template <typename T>
__global__ void cat_accept_kernel(const T* sq, const T* yg, const T* ya, const unsigned char* flag, T* grain, T* abund,
                                  T* llk, unsigned char* acc, const T* beta, int A, int nm, int E, int L, int nb, int stage,
                                  int t, u64 seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)A * nm || !flag[idx]) return;
  int a = (int)(idx / nm), s = (int)(idx % nm);
  T sum = 0;
  for (int l = 0; l < nb; l++) sum += sq[idx * L + l];
  T ly = (T)(-0.5 / CAT_VAR) * sum;
  T u = cat_uniform<T>(seed, a, stage, s, SLOT_STEP + 64 * t + 48);
  int n = 16;  // one model evaluation, see cat_chain
  if (u <= std::exp(beta[a] * (ly - llk[idx]))) {
    for (int e = 0; e < E; e++) { grain[idx * E + e] = yg[idx * E + e]; abund[idx * E + e] = ya[idx * E + e]; }
    llk[idx] = ly;
    n++;
  }
  acc[idx] = (unsigned char)(acc[idx] + n);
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
                        const T* ref, const unsigned char* flag, T* sq, int A, int nm, int nb) {
  if (cv == 4) {
    LAUNCH(cat_grid_tile_kernel<T>, grid, block, tb, obs, grain, abund, ref, flag, sq, A, nm, nb);
  } else if (cv == 3) {
    LAUNCH(cat_grid_reuse_kernel<T>, grid, block, tb, obs, grain, abund, ref, flag, sq, A, nm, nb);
  } else {
    LAUNCH(cat_grid_kernel<T>, grid, block, tb, obs, grain, abund, ref, flag, sq, A, nm, nb);
  }
}

struct CatCheck {
  double model_rel = 0.0;   // kernel vs CPU log likelihoods on the reference samples
  double replay_bad = 0.0;  // share of samples that differ from a CPU replay of stage 1
};

// One full run; kernel_ms = time inside the init and stage kernels, check may be null
template <typename T>
static void gpu_catmip(int cv, const Problem& pb, const Params& p, const CatOpts& o, bool bug, std::vector<CatResult>& out,
                       double* kernel_ms, double* evals, const std::vector<double>* ref_grain, const std::vector<double>* ref_abund,
                       const std::vector<double>* ref_llk, CatCheck* check) {
  const int A = p.A, L = p.L, E = p.E, nm = o.nm;
  const int nb = bug ? L - std::max(1, L / 8) : L;  // --bug: the kernels ignore the last eighth of the bands
  const size_t ns = (size_t)A * nm;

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
  std::vector<int> hactive(A, 1), src;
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
  // x over sample groups (grid.y is limited to 65535), y over band groups
  dim3 block2(32, 8), grid2((unsigned)(((ns + SPT - 1) / SPT + 31) / 32), (unsigned)(((nb + BPT - 1) / BPT + 7) / 8));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  double kms = 0.0, nev = (double)ns;  // one model evaluation per sample in the init kernel
  float ms = 0.0f;

  CUDA_CHECK(cudaEventRecord(e0));
  if (cv == 0) {
    LAUNCH(cat_init_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, p.seed, nb);
  } else {
    LAUNCH(cat_setup_kernel<T>, grid, block, tb, dgrain, dabund, dref, dflag, A, nm, p.seed, 1);
    launch_grid<T>(cv, grid2, block2, tb, dobs, dgrain, dabund, dref, dflag, dsq, A, nm, nb);
    LAUNCH(cat_rowsum_kernel<T>, grid, block, dsq, dllk, A, nm, L, nb);
  }
  CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  kms += ms;

  int nactive = A, stage = 0;
  while (nactive > 0) {
    ++stage;
    CUDA_CHECK(cudaMemcpy(hgrain.data(), dgrain, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(habund.data(), dabund, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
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
    CUDA_CHECK(cudaMemcpy(dgrain, g2.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dabund, a2.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dllk, l2.data(), ns * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbeta, hbeta.data(), A * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dchol, hchol.data(), 3 * (size_t)A * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dactive, hactive.data(), A * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dacc, 0, ns));

    CUDA_CHECK(cudaEventRecord(e0));
    if (cv == 0) {
      LAUNCH(cat_stage_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, dacc, dbeta, dchol, dactive, A, nm, o.nsteps,
             stage, p.seed, nb);
    } else {
      for (int t = 0; t < o.nsteps - 1; t++) {
        LAUNCH(cat_propose_kernel<T>, grid, block, tb, dgrain, dyg, dya, dref, dflag, dchol, dactive, A, nm, stage, t, p.seed);
        launch_grid<T>(cv, grid2, block2, tb, dobs, dyg, dya, dref, dflag, dsq, A, nm, nb);
        LAUNCH(cat_accept_kernel<T>, grid, block, dsq, dyg, dya, dflag, dgrain, dabund, dllk, dacc, dbeta, A, nm, E, L, nb,
               stage, t, p.seed);
      }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    kms += ms;

    if (check && stage == 1) {  // replay stage 1 on the CPU in the same precision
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

    CUDA_CHECK(cudaMemcpy(hacc.data(), dacc, ns, cudaMemcpyDeviceToHost));
    for (int a = 0; a < A; a++) {
      if (!hactive[a]) continue;
      long acc = 0;
      for (int s = 0; s < nm; s++) { acc += hacc[(size_t)a * nm + s] & 15; nev += hacc[(size_t)a * nm + s] >> 4; }
      cat_finish_stage(st[a], acc, (long)nm * (o.nsteps - 1) - acc);
      if (st[a].done) { hactive[a] = 0; --nactive; }
    }
  }

  CUDA_CHECK(cudaMemcpy(hgrain.data(), dgrain, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(habund.data(), dabund, ns * E * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
  out.assign(A, CatResult());
  std::vector<double> da((size_t)nm * E), dll(nm);
  for (int a = 0; a < A; a++) {
    const size_t o0 = (size_t)a * nm;
    for (size_t i = 0; i < (size_t)nm * E; i++) { dg[i] = hgrain[o0 * E + i]; da[i] = habund[o0 * E + i]; }
    for (int s = 0; s < nm; s++) dll[s] = hllk[o0 + s];
    cat_summarize(dg.data(), da.data(), dll.data(), nm, E, st[a], out[a]);
  }
  *kernel_ms = kms;
  *evals = nev;

  if (check && ref_llk) {  // the kernel's model on the reference's final samples
    std::vector<T> rg(ref_grain->begin(), ref_grain->end()), ra(ref_abund->begin(), ref_abund->end());
    CUDA_CHECK(cudaMemcpy(dgrain, rg.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dabund, ra.data(), ns * E * sizeof(T), cudaMemcpyHostToDevice));
    if (cv == 0) {
      LAUNCH(cat_llk_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, nb);
    } else {
      LAUNCH(cat_setup_kernel<T>, grid, block, tb, dgrain, dabund, dref, dflag, A, nm, p.seed, 0);
      launch_grid<T>(cv, grid2, block2, tb, dobs, dgrain, dabund, dref, dflag, dsq, A, nm, nb);
      LAUNCH(cat_rowsum_kernel<T>, grid, block, dsq, dllk, A, nm, L, nb);
    }
    CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ns; i++) {
      double d = (double)hllk[i] - (*ref_llk)[i];
      num += d * d; den += (*ref_llk)[i] * (*ref_llk)[i];
    }
    check->model_rel = std::sqrt(num / den);
  }

  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  cudaFree(dn); cudaFree(dk); cudaFree(drho); cudaFree(dl); cudaFree(dobs);
  cudaFree(dgrain); cudaFree(dabund); cudaFree(dllk); cudaFree(dbeta); cudaFree(dchol); cudaFree(dacc); cudaFree(dactive);
  cudaFree(dyg); cudaFree(dya); cudaFree(dref); cudaFree(dsq); cudaFree(dflag);
}

static void run_one(int cv, const Problem& pb, const Params& p, const CatOpts& o, bool bug, std::vector<CatResult>& out,
                    double* kernel_ms, double* evals, const std::vector<double>* rg, const std::vector<double>* ra,
                    const std::vector<double>* rl, CatCheck* check) {
  gpu_catmip<double>(cv, pb, p, o, bug, out, kernel_ms, evals, rg, ra, rl, check);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// cversion < 0 runs every version against one reference run
int catmip_main(const Problem& pb, const Params& p, const CatOpts& o, int cversion, int reps, bool skip_ref, bool bug,
                const std::string& out_csv) {
  if (p.E < 2) { fprintf(stderr, "catmip needs E >= 2\n"); return 2; }
  printf("PROBLEM method=catmip A=%d L=%d E=%d seed=%llu nm=%d nsteps=%d reps=%d%s\n", p.A, p.L, p.E,
         (unsigned long long)p.seed, o.nm, o.nsteps, reps, bug ? " BUG_INJECTED" : "");
  std::vector<CatResult> ref, gpu;
  std::vector<double> rg, ra, rl;
  double cpu_ms = 0.0;
  if (!skip_ref) {
    auto t0 = std::chrono::steady_clock::now();
    reference_catmip(pb, p, o, ref, &rg, &ra, &rl);
    cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double stages = 0.0;
    for (const CatResult& r : ref) stages += r.stages;
    printf("REFERENCE method=catmip cpu_ms=%.1f mean_stages=%.1f\n", cpu_ms, stages / p.A);
  }

  int rc = 0;
  for (int cv = (cversion < 0 ? 0 : cversion); cv <= (cversion < 0 ? CAT_NVERSIONS - 1 : cversion); cv++) {
    if (cv == 4 && (!TILE_FITS || p.E > TILE_E)) {
      printf("SKIP method=catmip cversion=4 does not fit in shared memory: SPT=%d BPT=%d E=%d TILE_E=%d needs %d of %d bytes\n",
             SPT, BPT, p.E, TILE_E, TILE_BYTES, 48 * 1024);
      rc = 1;
      continue;
    }
    CatCheck check;
    std::vector<double> kms, ems;
    double ev = 0.0;
    double k = 0.0;
    run_one(cv, pb, p, o, bug, gpu, &k, &ev, &rg, &ra, &rl, skip_ref ? nullptr : &check);  // warm-up, also does the checks
    for (int r = 0; r < reps; r++) {
      auto t0 = std::chrono::steady_clock::now();
      run_one(cv, pb, p, o, bug, gpu, &k, &ev, nullptr, nullptr, nullptr, nullptr);
      ems.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      kms.push_back(k);
    }
    double stages = 0.0;
    for (const CatResult& r : gpu) stages += r.stages;
    printf("TIMING method=catmip cversion=%d kernel_median_ms=%.4f min_ms=%.4f max_ms=%.4f reps=%d mean_stages=%.1f "
           "evals=%.0f ns_per_eval=%.2f\n", cv,
           median(kms), *std::min_element(kms.begin(), kms.end()), *std::max_element(kms.begin(), kms.end()), reps,
           stages / p.A, ev, median(kms) * 1e6 / ev);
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
      const bool pass = check.model_rel <= tol && check.replay_bad <= REPLAY_TOL && (pb.normalize || dmax <= ABUND_TOL);
      printf("VERIFY method=catmip cversion=%d model_rel_l2=%.3e tol=%.0e replay_diff_share=%.4f tol=%.2f %s\n", cv,
             check.model_rel, tol, check.replay_bad, REPLAY_TOL, pass ? "PASS" : "FAIL");
      printf("POSTERIOR method=catmip cversion=%d max_abund_mean_diff=%.3e mean_llk_rel_diff=%.3e same_stage_count=%d/%d\n", cv,
             dmax, std::fabs(lsum - lref) / std::fabs(lref), same_stages, p.A);
      printf("E2E method=catmip cversion=%d gpu_end_to_end_ms=%.3f cpu_ref_ms=%.3f speedup=%.1f\n", cv, median(ems), cpu_ms,
             cpu_ms / median(ems));
      if (!pass) rc = 1;
    } else {
      printf("E2E method=catmip cversion=%d gpu_end_to_end_ms=%.3f\n", cv, median(ems));
    }
  }

  if (!out_csv.empty()) {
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
