// CPU reference, double precision, one thread.
// For every asteroid: score K candidate mixtures, keep the best and the likelihood-weighted mean.
#include <cmath>
#include "hapke.h"
#include "problem.h"

void reference_fit(const Problem& pb, const Params& p, Fit& out) {
  const int A = p.A, K = p.K, L = p.L, E = p.E;
  out.best_chi2.assign(A, 0.0); out.best_cand.assign(A, -1); out.mean_abund.assign((size_t)A * E, 0.0);
  std::vector<double> model(L), chi2(K);
  double abund[MAX_E], grain[MAX_E];

  for (int a = 0; a < A; ++a) {
    const double* o = &pb.obs[(size_t)a * L];
    double inv_var = 1.0 / (pb.sigma[a] * pb.sigma[a]);
    double best = 1e300; int best_c = -1;
    for (int c = 0; c < K; ++c) {
      make_candidate<double>(p.seed, c, E, abund, grain);
      for (int l = 0; l < L; ++l)
        model[l] = mixture_reflectance<double>(E, &pb.n[(size_t)l * E], &pb.k[(size_t)l * E], pb.rho.data(), abund, grain, pb.lambda[l]);
      double ref = model[pb.lref], s = 0.0;
      for (int l = 0; l < L; ++l) { double d = model[l] / ref - o[l]; s += d * d; }
      chi2[c] = s * inv_var;
      if (chi2[c] < best) { best = chi2[c]; best_c = c; }
    }
    out.best_chi2[a] = best; out.best_cand[a] = best_c;
    // weights relative to the best fit so exp() cannot underflow to all zeros
    double wsum = 0.0;
    double* m = &out.mean_abund[(size_t)a * E];
    for (int c = 0; c < K; ++c) {
      double w = std::exp(-0.5 * (chi2[c] - best));
      make_candidate<double>(p.seed, c, E, abund, grain);
      for (int e = 0; e < E; ++e) m[e] += w * abund[e];
      wsum += w;
    }
    for (int e = 0; e < E; ++e) m[e] /= wsum;
  }
}
