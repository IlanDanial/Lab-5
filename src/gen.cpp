// Synthetic problem from a seed: mineral optical constants with absorption bands,
// and asteroid spectra built from known mixtures plus noise.
#include <cmath>
#include "hapke.h"
#include "problem.h"

static const uint64_t S_MINERAL = 101, S_TRUTH = 202, S_NOISE = 303;

Problem make_problem(const Params& p) {
  Problem pb;
  const int A = p.A, L = p.L, E = p.E;
  pb.lambda.resize(L);
  for (int l = 0; l < L; ++l) pb.lambda[l] = 0.45 + 2.0 * l / (L - 1);   // 0.45 to 2.45 um
  double best = 1e9;
  for (int l = 0; l < L; ++l) {
    double d = std::fabs(pb.lambda[l] - 0.55);
    if (d < best) { best = d; pb.lref = l; }
  }

  // k(lambda) = floor + two Gaussian bands. n constant per mineral.
  pb.n.resize((size_t)L * E); pb.k.resize((size_t)L * E); pb.rho.resize(E);
  for (int e = 0; e < E; ++e) {
    auto u = [&](int j) { return uniform01<double>(p.seed ^ S_MINERAL, e, j); };
    double n = 1.55 + 0.30 * u(0);
    double floor_k = std::pow(10.0, -4.5 + 1.5 * u(1));
    double c1 = 0.85 + 0.35 * u(2), w1 = 0.08 + 0.12 * u(3), d1 = std::pow(10.0, -3.6 + 1.2 * u(4));
    double c2 = 1.70 + 0.50 * u(5), w2 = 0.15 + 0.20 * u(6), d2 = std::pow(10.0, -3.8 + 1.2 * u(7)) * (u(8) < 0.5);
    pb.rho[e] = 2.7 + 1.8 * u(9);
    for (int l = 0; l < L; ++l) {
      double x1 = (pb.lambda[l] - c1) / w1, x2 = (pb.lambda[l] - c2) / w2;
      pb.n[(size_t)l * E + e] = n;
      pb.k[(size_t)l * E + e] = floor_k + d1 * std::exp(-0.5 * x1 * x1) + d2 * std::exp(-0.5 * x2 * x2);
    }
  }

  pb.obs.resize((size_t)A * L); pb.sigma.resize(A);
  pb.true_abund.resize((size_t)A * E); pb.true_grain.resize((size_t)A * E);
  for (int a = 0; a < A; ++a) {
    double* ab = &pb.true_abund[(size_t)a * E];
    double* gr = &pb.true_grain[(size_t)a * E];
    make_candidate<double>(p.seed ^ S_TRUTH, a, E, ab, gr);
    pb.sigma[a] = 0.005 + 0.015 * uniform01<double>(p.seed ^ S_NOISE, a, 1u << 20);
    double* o = &pb.obs[(size_t)a * L];
    for (int l = 0; l < L; ++l)
      o[l] = mixture_reflectance<double>(E, &pb.n[(size_t)l * E], &pb.k[(size_t)l * E], pb.rho.data(), ab, gr, pb.lambda[l]);
    double ref = o[pb.lref];
    for (int l = 0; l < L; ++l) {
      // Box-Muller noise
      double u1 = uniform01<double>(p.seed ^ S_NOISE, a, 2 * l) + 1.0 / 33554432.0;
      double u2 = uniform01<double>(p.seed ^ S_NOISE, a, 2 * l + 1);
      double g = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
      o[l] = o[l] / ref + pb.sigma[a] * g;
    }
  }
  return pb;
}
