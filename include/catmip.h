// CATMIP sampler shared by the CPU reference (double) and the GPU kernels
// Follows the MATLAB code of Lapotre, Ehlmann & Minson 2017 (MCMC_unmixing_routines)
// Differences from their code are listed in the README
#pragma once
#include "hapke.h"

constexpr double CAT_VAR = 5.0e-4;   // Cov in load_data.m
constexpr double CAT_GLO = 10.0;     // grain size prior, uniform, microns
constexpr double CAT_GHI = 800.0;
constexpr double CAT_BTOL = 0.005;   // stop when 1 - beta < btol
constexpr double CAT_TWO_PI = 6.283185307179586;

// Version 8: exp(-x), x >= 0, from a table of exp(-i/256) and a short series in the remainder
#ifndef EXP_TABLE
#define EXP_TABLE 1  // 0: exact exp in the version 4 tile kernel
#endif
constexpr int EXP_PER_UNIT = 256;      // table step h = 1/256
constexpr int EXP_N = 40 * 256;        // x >= 40 gives 0 (exp(-40) = 4e-18)

// tab[i] = exp(-i h), i = 0 .. EXP_N; truncation error of the series h^5/120 = 8e-15 relative
template <typename T>
HD T cat_exp_neg(const T* tab, T x) {
  unsigned i = (unsigned)(int)(x * (T)EXP_PER_UNIT);
  if (i >= (unsigned)EXP_N) return 0;
  T d = x - (T)i * (T)(1.0 / EXP_PER_UNIT);  // exact, 0 <= d < h
  return tab[i] * (1 + d * (-1 + d * ((T)0.5 + d * ((T)(-1.0 / 6.0) + d * (T)(1.0 / 24.0)))));
}

// Counter slots within one (asteroid, stage, sample)
constexpr int SLOT_INIT_GRAIN = 0;   // + e
constexpr int SLOT_INIT_ABUND = 16;  // + e
constexpr int SLOT_RESAMPLE = 40;
constexpr int SLOT_STEP = 64;        // + 64 * step: normals at 2e and 2e+1, Dirichlet at 32+e, accept at 48

template <typename T>
HD T cat_uniform(uint64_t seed, int a, int stage, int s, int slot) {
  uint64_t key = ((uint64_t)a << 44) ^ ((uint64_t)stage << 24) ^ (uint64_t)s;  // sample < 2^24, stage < 2^20
  return uniform01<T>(seed, key, (uint64_t)slot);
}

template <typename T>
HD T cat_normal(uint64_t seed, int a, int stage, int s, int slot) {
  T u1 = cat_uniform<T>(seed, a, stage, s, slot) + (T)(1.0 / 33554432.0);  // never 0
  T u2 = cat_uniform<T>(seed, a, stage, s, slot + 1);
  return std::sqrt((T)-2 * std::log(u1)) * std::cos((T)CAT_TWO_PI * u2);
}

// Dirichlet(1): normalized exponentials (gamrnd(1,1) in dirichletrnd_exc.m)
template <typename T>
HD void cat_dirichlet(uint64_t seed, int a, int stage, int s, int slot0, int E, T* x) {
  T sum = 0;
  for (int e = 0; e < E; e++) { x[e] = -std::log(1 - cat_uniform<T>(seed, a, stage, s, slot0 + e)); sum += x[e]; }
  for (int e = 0; e < E; e++) x[e] /= sum;
}

// Mineral tables
template <typename T>
struct CatTab {
  const T *n, *k, *rho, *lambda;  // [L*E], [L*E], [E], [L]
  int E, L, lref;                 // lref < 0: no normalization
};

// Band-only part of hapke_ssa: c = (1 - se)(1 - si), theta = exp(-a * grain)
template <typename T>
HD void cat_band_terms(T n, T k, T lambda_um, T* se, T* si, T* c, T* a) {
  *se = ((n - 1) * (n - 1) + k * k) / ((n + 1) * (n + 1) + k * k) + (T)0.05;
  *si = (T)1.014 - (T)4 / (n * (n + 1) * (n + 1));
  *c = (1 - *se) * (1 - *si);
  T n2m1 = n * n - 1;
  *a = (T)(4.0 * 3.14159265358979323846) * k / lambda_um * ((T)(2.0 / 3.0) * (n * n - n2m1 * std::sqrt(n2m1) / n));
}

template <typename T>
HD T cat_model_band(const CatTab<T>& tb, int l, const T* grain, const T* abund) {
  const int E = tb.E;
  return mixture_reflectance<T>(E, tb.n + (size_t)l * E, tb.k + (size_t)l * E, tb.rho, abund, grain, tb.lambda[l]);
}

// likelihood.m: -0.5 * sum(res^2) / Cov over the first nb bands
template <typename T>
HD T cat_loglik(const CatTab<T>& tb, const T* obs, const T* grain, const T* abund, int nb) {
  T ref = 1;
  if (tb.lref >= 0) ref = cat_model_band(tb, tb.lref, grain, abund);
  T s = 0;
  for (int l = 0; l < nb; l++) {
    T d = obs[l] - cat_model_band(tb, l, grain, abund) / ref;
    s += d * d;
  }
  return (T)(-0.5 / CAT_VAR) * s;
}

// Sample from the prior (MAIN.m)
template <typename T>
HD void cat_init_sample(uint64_t seed, int a, int s, int E, T* grain, T* abund) {
  for (int e = 0; e < E; e++)
    grain[e] = (T)CAT_GLO + (T)(CAT_GHI - CAT_GLO) * cat_uniform<T>(seed, a, 0, s, SLOT_INIT_GRAIN + e);
  cat_dirichlet<T>(seed, a, 0, s, SLOT_INIT_ABUND, E, abund);
}

// Proposal of step t; chol = l11, l21, l22 of the 2x2 block; false if outside the prior
template <typename T>
HD bool cat_propose(uint64_t seed, int a, int stage, int s, int t, int E, const T* chol, const T* grain, T* yg, T* ya) {
  const int slot = SLOT_STEP + 64 * t;
  bool inside = true;
  T g0 = 0;
  for (int e = 0; e < E; e++) {
    T g = cat_normal<T>(seed, a, stage, s, slot + 2 * e);
    T z = (e == 0) ? chol[0] * g : (e == 1) ? chol[1] * g0 + chol[2] * g : g;
    if (e == 0) g0 = g;
    yg[e] = grain[e] + z;
    if (yg[e] < (T)CAT_GLO || yg[e] > (T)CAT_GHI) inside = false;
  }
  cat_dirichlet<T>(seed, a, stage, s, slot + 32, E, ya);
  return inside;
}

// catmip_metro_sample_dirichlet.m; returns the accept count
template <typename T>
HD int cat_chain(uint64_t seed, int a, int stage, int s, int nsteps, const CatTab<T>& tb, const T* obs, T beta,
                 const T* chol, T* grain, T* abund, T* llk, int nb) {
  const int E = tb.E;
  int acc = 0, evals = 0;
  for (int t = 0; t < nsteps - 1; t++) {
    T yg[MAX_E], ya[MAX_E];
    bool inside = cat_propose<T>(seed, a, stage, s, t, E, chol, grain, yg, ya);
    T u = cat_uniform<T>(seed, a, stage, s, SLOT_STEP + 64 * t + 48);
    if (!inside) continue;  // outside the prior
    evals++;
    T ly = cat_loglik(tb, obs, yg, ya, nb);
    if (u <= std::exp(beta * (ly - *llk))) {
      for (int e = 0; e < E; e++) { grain[e] = yg[e]; abund[e] = ya[e]; }
      *llk = ly;
      ++acc;
    }
  }
  return acc + 16 * evals;  // accepts in the low 4 bits, model evaluations above (nsteps <= 16)
}
