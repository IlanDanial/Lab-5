// Hapke mixing model, the form used by Lapotre et al. 2017. Templated on the float type so the CPU reference (double)
// and the GPU kernels (float) share one definition.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

#define MAX_E 16
// RELAB geometry: incidence 30 deg, emission 0 deg
#define MU0 0.8660254037844386
#define MU 1.0
#define LN_MU0 0.7676517525907618   // ln((1 + MU0) / MU0)
#define LN_MU 0.6931471805599453    // ln 2
#define GRAIN_MIN_UM 10.0     // grain size prior, log-uniform 10 to 1000 um
#define GRAIN_DECADES 2.0

// splitmix64 on a counter: same stream on CPU and GPU, no state
HD uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// uniform in [0,1) with 24 bits, exact in float and double
template <typename T>
HD T uniform01(uint64_t seed, uint64_t a, uint64_t b) {
  uint64_t h = mix64(mix64(seed ^ (a * 0xD1B54A32D192ED03ull)) + b);
  return (T)(h >> 40) * (T)(1.0 / 16777216.0);
}

// Single-scattering albedo of one grain (Hapke slab model, no internal scattering).
// n, k: optical constants. d_um: grain diameter, lambda_um: wavelength, both in microns.
template <typename T>
HD T hapke_ssa(T n, T k, T d_um, T lambda_um) {
  T se = ((n - 1) * (n - 1) + k * k) / ((n + 1) * (n + 1) + k * k) + (T)0.05;
  T si = (T)1.014 - (T)4 / (n * (n + 1) * (n + 1));
  T n2m1 = n * n - 1;
  T path = (T)(2.0 / 3.0) * (n * n - n2m1 * std::sqrt(n2m1) / n) * d_um;
  T alpha = (T)(4.0 * 3.14159265358979323846) * k / lambda_um;
  T theta = std::exp(-alpha * path);
  return se + (1 - se) * (1 - si) * theta / (1 - si * theta);
}

// Chandrasekhar H function, Hapke 2002 approximation. lnx = ln((1 + x) / x).
template <typename T>
HD T chandrasekhar_h(T w, T r0, T x, T lnx) {
  return 1 / (1 - w * x * (r0 + (1 - 2 * r0 * x) * (T)0.5 * lnx));
}

// Reflectance of a surface with single-scattering albedo w (isotropic grains, no opposition surge),
// as in Lapotre et al. 2017 eq. 1 and 2
template <typename T>
HD T hapke_reflectance(T w) {
  T gamma = std::sqrt(1 - w);
  T r0 = (1 - gamma) / (1 + gamma);
  return w / (T)(4.0 * (MU0 + MU)) * chandrasekhar_h(w, r0, (T)MU0, (T)LN_MU0) * chandrasekhar_h(w, r0, (T)MU, (T)LN_MU);
}

// Candidate c: abundances (mass fractions, sum to 1) and grain sizes, from the seed alone
template <typename T>
HD void make_candidate(uint64_t seed, uint64_t c, int E, T* abund, T* grain_um) {
  T sum = 0;
  for (int e = 0; e < E; ++e) {
    abund[e] = -std::log(1 - uniform01<T>(seed, c, 2 * e));   // exponentials, normalized: uniform on the simplex
    sum += abund[e];
    grain_um[e] = (T)GRAIN_MIN_UM * std::pow((T)10, (T)GRAIN_DECADES * uniform01<T>(seed, c, 2 * e + 1));
  }
  for (int e = 0; e < E; ++e) abund[e] /= sum;
}

// Model reflectance of a mixture at one wavelength.
// n, k: this wavelength's constants per endmember. rho: densities.
template <typename T>
HD T mixture_reflectance(int E, const T* n, const T* k, const T* rho, const T* abund, const T* grain_um, T lambda_um) {
  T num = 0, den = 0;
  for (int e = 0; e < E; ++e) {
    T area = abund[e] / (rho[e] * grain_um[e]);   // cross-section weight
    num += area * hapke_ssa(n[e], k[e], grain_um[e], lambda_um);
    den += area;
  }
  return hapke_reflectance(num / den);
}
