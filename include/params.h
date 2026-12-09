// Problem sizes and seed, read at runtime.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct Params {
  int A = 64;        // asteroid spectra
  int K = 4096;      // candidate mixtures scored per asteroid
  int L = 200;       // wavelengths
  int E = 4;         // endmember minerals
  uint64_t seed = 1;
};

static inline bool parse_params(int argc, char** argv, Params& p) {
  if (argc > 1) p.A = atoi(argv[1]);
  if (argc > 2) p.K = atoi(argv[2]);
  if (argc > 3) p.L = atoi(argv[3]);
  if (argc > 4) p.E = atoi(argv[4]);
  if (argc > 5) p.seed = strtoull(argv[5], nullptr, 10);
  if (p.A < 1 || p.K < 1 || p.L < 2 || p.E < 1 || p.E > 16) {
    fprintf(stderr, "usage: %s A K L E SEED   (A,K >= 1, L >= 2, 1 <= E <= 16)\n", argv[0]);
    return false;
  }
  return true;
}
