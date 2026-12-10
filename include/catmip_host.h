// Host side of CATMIP: per-stage bookkeeping shared by the CPU reference and the GPU path
#pragma once
#include <cmath>
#include <vector>
#include "catmip.h"
#include "problem.h"

constexpr int CAT_NVERSIONS = 5;  // GPU versions selectable with --cversion

struct CatOpts {
  int nm = 2000;    // samples per asteroid (Nm in load_data.m)
  int nsteps = 10;  // Nsteps
  bool bug_comm = false;   // --bug-comm: the ranks do not add their row sums (2 or more ranks)
  bool host_book = false;  // --host-book: version 4 with the stage bookkeeping on the host
};

// MPI layout (version 7): this rank, the number of ranks, its GPU; one rank without MPI
struct CatPar {
  int rank = 0, size = 1, gpu = 0, ngpu = 1;
  void* nccl = nullptr;  // ncclComm_t in the NCCL build
};

// One asteroid's sampler state between stages
struct CatState {
  std::vector<double> llk;  // [nm]
  double beta = 0.0, dbeta = 5.0e-5, cm2 = 0.01;
  int stage = 0;
  bool done = false;
};

struct CatResult {
  int stages = 0;
  double beta = 0.0, mean_llk = 0.0, map_llk = 0.0;
  std::vector<double> mean_abund, sd_abund, mean_grain, sd_grain, map_abund, map_grain;  // [E]
};

// Advances beta; chol = l11, l21, l22; src[i] = old sample that becomes new sample i
void cat_prepare_stage(CatState& st, const double* grain, int nm, int E, uint64_t seed, int a, double chol[3],
                       std::vector<int>& src);
// New proposal scale from the acceptance rate, and the stop test
void cat_finish_stage(CatState& st, long acc, long rej);
void cat_summarize(const double* grain, const double* abund, const double* llk, int nm, int E, const CatState& st,
                   CatResult& r);

void reference_catmip(const Problem& pb, const Params& p, const CatOpts& o, std::vector<CatResult>& out,
                      std::vector<double>* final_grain = nullptr, std::vector<double>* final_abund = nullptr,
                      std::vector<double>* final_llk = nullptr);

// Table for cat_exp_neg
inline std::vector<double> cat_exp_table() {
  std::vector<double> t(EXP_N + 1);
  for (int i = 0; i <= EXP_N; i++) t[i] = std::exp(-(double)i / EXP_PER_UNIT);
  return t;
}
