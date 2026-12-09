// Runs the CPU reference alone and prints what the GPU versions will be checked against.
// Usage: ./ref A K L E SEED
#include <chrono>
#include <cmath>
#include <cstdio>
#include "hapke.h"
#include "problem.h"

int main(int argc, char** argv) {
  Params p;
  if (!parse_params(argc, argv, p)) return 1;
  Problem pb = make_problem(p);
  Fit fit;
  auto t0 = std::chrono::steady_clock::now();
  reference_fit(pb, p, fit);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  // how well the fit recovers the mixture the spectrum was built from
  double chi_sum = 0, err_best = 0, err_mean = 0;
  double abund[MAX_E], grain[MAX_E];
  for (int a = 0; a < p.A; ++a) {
    chi_sum += fit.best_chi2[a];
    make_candidate<double>(p.seed, fit.best_cand[a], p.E, abund, grain);
    for (int e = 0; e < p.E; ++e) {
      double t = pb.true_abund[(size_t)a * p.E + e];
      err_best += std::fabs(abund[e] - t);
      err_mean += std::fabs(fit.mean_abund[(size_t)a * p.E + e] - t);
    }
  }
  double evals = (double)p.A * p.K * p.L * p.E;
  printf("PROBLEM A=%d K=%d L=%d E=%d seed=%llu\n", p.A, p.K, p.L, p.E, (unsigned long long)p.seed);
  printf("RESULT mean_best_chi2_per_band=%.10e abund_err_best=%.4f abund_err_mean=%.4f\n",
         chi_sum / p.A / p.L, err_best / p.A / p.E, err_mean / p.A / p.E);
  printf("TIMING cpu_ref_ms=%.3f grain_evals=%.3e ns_per_grain_eval=%.2f\n", ms, evals, ms * 1e6 / evals);
  return 0;
}
