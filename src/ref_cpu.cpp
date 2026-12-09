// CPU reference, double precision, one thread.
// For every asteroid: model each of the K candidate mixtures and keep the best fit.
#include "hapke.h"
#include "problem.h"

void reference_fit(const Problem& pb, const Params& p, Fit& out) {
  const int A = p.A, K = p.K, L = p.L, E = p.E;
  out.best_sse.assign(A, 0.0); out.best_cand.assign(A, -1);
  std::vector<double> model(L);
  double abund[MAX_E], grain[MAX_E];

  for (int a = 0; a < A; ++a) {
    const double* o = &pb.obs[(size_t)a * L];
    double best = 1e300; int best_c = -1;
    for (int c = 0; c < K; ++c) {
      make_candidate<double>(p.seed, c, E, abund, grain);
      for (int l = 0; l < L; ++l)
        model[l] = mixture_reflectance<double>(E, &pb.n[(size_t)l * E], &pb.k[(size_t)l * E], pb.rho.data(), abund, grain, pb.lambda[l]);
      double ref = model[pb.lref], s = 0.0;
      for (int l = 0; l < L; ++l) { double d = model[l] / ref - o[l]; s += d * d; }
      if (s < best) { best = s; best_c = c; }
    }
    out.best_sse[a] = best; out.best_cand[a] = best_c;
  }
}
