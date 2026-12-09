// CATMIP on the CPU in double precision, one thread: the reference for the GPU versions
// catmip_dirichlet.m, catmip_calc_beta.m, catmip_calc_Sm.m
#include <algorithm>
#include <cmath>
#include "catmip.h"
#include "catmip_host.h"

// catmip_calc_COV_w.m; std normalized by N - 1
static double weight_cov(const std::vector<double>& x, double xmax, double db) {
  const size_t N = x.size();
  double sum = 0.0, sum2 = 0.0;
  for (size_t i = 0; i < N; i++) {
    double w = std::exp((x[i] - xmax) * db);  // shifted by the max: same ratio, no overflow
    sum += w; sum2 += w * w;
  }
  double mean = sum / N;
  double var = (sum2 - N * mean * mean) / (N - 1);
  return std::sqrt(var > 0.0 ? var : 0.0) / mean;
}

void cat_prepare_stage(CatState& st, const double* grain, int nm, int E, uint64_t seed, int a, double chol[3],
                       std::vector<int>& src) {
  ++st.stage;
  // catmip_calc_beta.m
  std::vector<double> x(st.llk), sorted(st.llk);
  std::sort(sorted.begin(), sorted.end());
  double med = (nm % 2) ? sorted[nm / 2] : 0.5 * (sorted[nm / 2 - 1] + sorted[nm / 2]);
  double xmax = sorted.back() - med;
  for (double& v : x) v -= med;
  double dbeta = 1.0 - st.beta;
  if (weight_cov(x, xmax, dbeta) > 1.0) {
    double x2 = st.dbeta;
    while (weight_cov(x, xmax, x2) < 1.0) x2 *= 2.0;
    x2 = std::min(x2, 1.0 - st.dbeta);
    if (weight_cov(x, xmax, x2) <= 1.0) {
      dbeta = x2;
    } else {  // root of cov(dbeta) = 1 on (0, x2], in log space
      double lo = std::log(2.2250738585072014e-308), hi = std::log(x2);
      for (int it = 0; it < 64; it++) {
        double mid = 0.5 * (lo + hi);
        if (weight_cov(x, xmax, std::exp(mid)) < 1.0) lo = mid; else hi = mid;
      }
      dbeta = std::exp(0.5 * (lo + hi));
    }
  }
  std::vector<double> w(nm);
  double wsum = 0.0;
  for (int i = 0; i < nm; i++) { w[i] = std::exp((x[i] - xmax) * dbeta); wsum += w[i]; }
  for (double& v : w) v /= wsum;
  st.beta += dbeta;
  st.dbeta = dbeta;

  // catmip_calc_Sm.m, top-left 2x2 block only
  double m0 = 0, m1 = 0, s00 = 0, s01 = 0, s11 = 0;
  for (int i = 0; i < nm; i++) {
    double g0 = grain[(size_t)i * E], g1 = (E > 1) ? grain[(size_t)i * E + 1] : 0.0;
    m0 += w[i] * g0; m1 += w[i] * g1;
    s00 += w[i] * g0 * g0; s01 += w[i] * g0 * g1; s11 += w[i] * g1 * g1;
  }
  s00 = st.cm2 * (s00 - m0 * m0); s01 = st.cm2 * (s01 - m0 * m1); s11 = st.cm2 * (s11 - m1 * m1);
  chol[0] = std::sqrt(std::max(s00, 1e-300));
  chol[1] = s01 / chol[0];
  chol[2] = (E > 1) ? std::sqrt(std::max(s11 - chol[1] * chol[1], 0.0)) : 1.0;

  // Multinomial resampling: count = histc(rand(1, N), [0 cumsum(w)])
  std::vector<double> cum(nm);
  double c = 0.0;
  for (int i = 0; i < nm; i++) { c += w[i]; cum[i] = c; }
  std::vector<int> count(nm, 0);
  for (int i = 0; i < nm; i++) {
    double u = cat_uniform<double>(seed, a, st.stage, i, SLOT_RESAMPLE);
    int j = (int)(std::upper_bound(cum.begin(), cum.end(), u) - cum.begin());
    ++count[std::min(j, nm - 1)];
  }
  src.clear();
  for (int i = 0; i < nm; i++) src.insert(src.end(), count[i], i);
}

void cat_finish_stage(CatState& st, long acc, long rej) {
  double kc = (8.0 * acc / (double)(acc + rej) + 1.0) / 9.0;
  kc = std::min(1.0, std::max(0.1, kc));
  st.cm2 = kc * kc;
  st.done = (1.0 - st.beta) < CAT_BTOL;
}

void cat_summarize(const double* grain, const double* abund, const double* llk, int nm, int E, const CatState& st,
                   CatResult& r) {
  r.stages = st.stage; r.beta = st.beta;
  r.mean_abund.assign(E, 0.0); r.sd_abund.assign(E, 0.0); r.mean_grain.assign(E, 0.0); r.sd_grain.assign(E, 0.0);
  int best = 0;
  double sum = 0.0;
  for (int i = 0; i < nm; i++) {
    sum += llk[i];
    if (llk[i] > llk[best]) best = i;  // MAP: first maximum (MAIN.m)
    for (int e = 0; e < E; e++) { r.mean_abund[e] += abund[(size_t)i * E + e]; r.mean_grain[e] += grain[(size_t)i * E + e]; }
  }
  r.mean_llk = sum / nm; r.map_llk = llk[best];
  for (int e = 0; e < E; e++) { r.mean_abund[e] /= nm; r.mean_grain[e] /= nm; }
  for (int i = 0; i < nm; i++)
    for (int e = 0; e < E; e++) {
      double da = abund[(size_t)i * E + e] - r.mean_abund[e], dg = grain[(size_t)i * E + e] - r.mean_grain[e];
      r.sd_abund[e] += da * da; r.sd_grain[e] += dg * dg;
    }
  for (int e = 0; e < E; e++) { r.sd_abund[e] = std::sqrt(r.sd_abund[e] / nm); r.sd_grain[e] = std::sqrt(r.sd_grain[e] / nm); }
  r.map_abund.assign(abund + (size_t)best * E, abund + (size_t)best * E + E);
  r.map_grain.assign(grain + (size_t)best * E, grain + (size_t)best * E + E);
}

void reference_catmip(const Problem& pb, const Params& p, const CatOpts& o, std::vector<CatResult>& out,
                      std::vector<double>* final_grain, std::vector<double>* final_abund, std::vector<double>* final_llk) {
  const int A = p.A, L = p.L, E = p.E, nm = o.nm;
  CatTab<double> tb = {pb.n.data(), pb.k.data(), pb.rho.data(), pb.lambda.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                       E, L, pb.normalize ? pb.lref : -1, 0};
  out.assign(A, CatResult());
  if (final_grain) { final_grain->resize((size_t)A * nm * E); final_abund->resize((size_t)A * nm * E); final_llk->resize((size_t)A * nm); }
  std::vector<double> grain((size_t)nm * E), abund((size_t)nm * E), g2((size_t)nm * E), a2((size_t)nm * E), l2(nm);
  std::vector<int> src;

  for (int a = 0; a < A; a++) {
    const double* obs = &pb.obs[(size_t)a * L];
    CatState st;
    st.llk.resize(nm);
    for (int s = 0; s < nm; s++) {
      cat_init_sample<double>(p.seed, a, s, E, &grain[(size_t)s * E], &abund[(size_t)s * E]);
      st.llk[s] = cat_loglik(tb, obs, &grain[(size_t)s * E], &abund[(size_t)s * E], L);
    }
    while (!st.done) {
      double chol[3];
      cat_prepare_stage(st, grain.data(), nm, E, p.seed, a, chol, src);
      for (int s = 0; s < nm; s++) {  // catmip_repopulate_theta.m
        std::copy_n(&grain[(size_t)src[s] * E], E, &g2[(size_t)s * E]);
        std::copy_n(&abund[(size_t)src[s] * E], E, &a2[(size_t)s * E]);
        l2[s] = st.llk[src[s]];
      }
      grain.swap(g2); abund.swap(a2); st.llk.swap(l2);
      long acc = 0;
      for (int s = 0; s < nm; s++)
        acc += 15 & cat_chain<double>(p.seed, a, st.stage, s, o.nsteps, tb, obs, st.beta, chol, &grain[(size_t)s * E],
                                 &abund[(size_t)s * E], &st.llk[s], L);
      cat_finish_stage(st, acc, (long)nm * (o.nsteps - 1) - acc);
    }
    cat_summarize(grain.data(), abund.data(), st.llk.data(), nm, E, st, out[a]);
    if (final_grain) {
      std::copy(grain.begin(), grain.end(), final_grain->begin() + (size_t)a * nm * E);
      std::copy(abund.begin(), abund.end(), final_abund->begin() + (size_t)a * nm * E);
      std::copy(st.llk.begin(), st.llk.end(), final_llk->begin() + (size_t)a * nm);
    }
  }
}
