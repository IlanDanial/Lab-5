// Problem sizes and seed, read at runtime.
#pragma once
#include <cstdint>

struct Params {
  int A = 64;        // asteroid spectra (first A of the input set)
  int K = 4096;      // candidate mixtures scored per asteroid
  int L = 401;       // wavelengths (evenly spaced subset of the input grid)
  int E = 5;         // minerals (first E of the input set)
  uint64_t seed = 1; // picks the candidate mixtures
};
