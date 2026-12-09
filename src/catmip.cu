// CATMIP on the GPU: one kernel per stage runs every chain, stage bookkeeping stays on the host
// cversion: 0 double, 1 single, 2 precomputed per-band terms, 3 tables in shared memory
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "catmip.h"
#include "catmip_host.h"
#include "gpu_util.h"

constexpr int SH_FLOATS = 12000;      // 48 KB of shared memory for the tables of version 3
constexpr double MODEL_TOL_F = 1e-3;  // relative L2 error of the kernel's log likelihoods, single precision
constexpr double MODEL_TOL_D = 1e-9;  // same, double precision
constexpr double REPLAY_TOL = 0.01;   // share of samples allowed to differ after one replayed stage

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
                                 const T* chol, const int* active, int A, int nm, int nsteps, int stage, u64 seed, int nb,
                                 int use_shared) {
#ifdef CPU_EMU
  static T sh[SH_FLOATS * 4 / sizeof(T)];
#else
  __shared__ T sh[SH_FLOATS * 4 / sizeof(T)];
#endif
  if (use_shared) {  // tables are 4 arrays of L*E back to back: se, si, c, a
    const int count = 4 * tb.L * tb.E;
#ifdef CPU_EMU
    for (int i = 0; i < count; i++) sh[i] = tb.se[i];
#else
    for (int i = threadIdx.x; i < count; i += blockDim.x) sh[i] = tb.se[i];
    __syncthreads();
#endif
    tb.se = sh; tb.si = sh + tb.L * tb.E; tb.c = sh + 2 * tb.L * tb.E; tb.a = sh + 3 * tb.L * tb.E;
  }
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
  const int use_shared = (cv == 3 && 4 * (size_t)L * E <= SH_FLOATS * 4 / sizeof(T)) ? 1 : 0;

  std::vector<T> hn(pb.n.begin(), pb.n.end()), hk(pb.k.begin(), pb.k.end()), hrho(pb.rho.begin(), pb.rho.end()),
      hl(pb.lambda.begin(), pb.lambda.end()), hobs(pb.obs.begin(), pb.obs.end());
  std::vector<T> hfast((size_t)4 * L * E), hinv(E);
  for (int l = 0; l < L; l++)
    for (int e = 0; e < E; e++) {
      size_t i = (size_t)l * E + e, LE = (size_t)L * E;
      cat_fast_terms<T>(hn[i], hk[i], hl[l], &hfast[i], &hfast[LE + i], &hfast[2 * LE + i], &hfast[3 * LE + i]);
    }
  for (int e = 0; e < E; e++) hinv[e] = 1 / hrho[e];

  T *dn = dev_upload(hn), *dk = dev_upload(hk), *drho = dev_upload(hrho), *dl = dev_upload(hl), *dobs = dev_upload(hobs);
  T *dfast = dev_upload(hfast), *dinv = dev_upload(hinv);
  const size_t LE = (size_t)L * E;
  CatTab<T> tb = {dn, dk, drho, dl, dfast, dfast + LE, dfast + 2 * LE, dfast + 3 * LE, dinv, E, L, pb.normalize ? pb.lref : -1,
                  cv >= 2 ? 1 : 0};
  CatTab<T> htb = tb;  // same tables on the host, for the replay check
  htb.n = hn.data(); htb.k = hk.data(); htb.rho = hrho.data(); htb.lambda = hl.data();
  htb.se = hfast.data(); htb.si = hfast.data() + LE; htb.c = hfast.data() + 2 * LE; htb.a = hfast.data() + 3 * LE;
  htb.invrho = hinv.data();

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
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  double kms = 0.0, nev = (double)ns;  // one model evaluation per sample in the init kernel
  float ms = 0.0f;

  CUDA_CHECK(cudaEventRecord(e0));
  LAUNCH(cat_init_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, p.seed, nb);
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
    LAUNCH(cat_stage_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, dacc, dbeta, dchol, dactive, A, nm, o.nsteps,
           stage, p.seed, nb, use_shared);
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
    LAUNCH(cat_llk_kernel<T>, grid, block, tb, dobs, dgrain, dabund, dllk, A, nm, nb);
    CUDA_CHECK(cudaMemcpy(hllk.data(), dllk, ns * sizeof(T), cudaMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ns; i++) {
      double d = (double)hllk[i] - (*ref_llk)[i];
      num += d * d; den += (*ref_llk)[i] * (*ref_llk)[i];
    }
    check->model_rel = std::sqrt(num / den);
  }

  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  cudaFree(dn); cudaFree(dk); cudaFree(drho); cudaFree(dl); cudaFree(dobs); cudaFree(dfast); cudaFree(dinv);
  cudaFree(dgrain); cudaFree(dabund); cudaFree(dllk); cudaFree(dbeta); cudaFree(dchol); cudaFree(dacc); cudaFree(dactive);
}

static void run_one(int cv, const Problem& pb, const Params& p, const CatOpts& o, bool bug, std::vector<CatResult>& out,
                    double* kernel_ms, double* evals, const std::vector<double>* rg, const std::vector<double>* ra,
                    const std::vector<double>* rl, CatCheck* check) {
  if (cv == 0) gpu_catmip<double>(cv, pb, p, o, bug, out, kernel_ms, evals, rg, ra, rl, check);
  else gpu_catmip<float>(cv, pb, p, o, bug, out, kernel_ms, evals, rg, ra, rl, check);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// cversion < 0 runs versions 0 to 3 against one reference run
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
  for (int cv = (cversion < 0 ? 0 : cversion); cv <= (cversion < 0 ? 3 : cversion); cv++) {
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
      const double tol = (cv == 0) ? MODEL_TOL_D : MODEL_TOL_F;
      const bool pass = check.model_rel <= tol && check.replay_bad <= REPLAY_TOL;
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
