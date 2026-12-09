// Mineral tables and observed asteroid spectra, read from input/
#pragma once
#include <string>
#include <vector>
#include "params.h"

struct Problem {
  std::vector<double> lambda;   // [L] microns
  std::vector<double> n, k;     // [L*E], wavelength-major: index l*E + e
  std::vector<double> rho;      // [E] g/cm^3
  std::vector<double> obs;      // [A*L] reflectance, normalized at lref
  std::vector<std::string> mineral, asteroid, cls;
  int lref = 0;                 // index of the wavelength nearest 0.55 um
  bool normalize = true;        // false: input is absolute reflectance, fitted as is
};

struct Fit {
  std::vector<double> best_sse;   // [A] sum of squared residuals of the best candidate
  std::vector<int> best_cand;     // [A]
};

// Returns false if p asks for more than the input has
bool load_problem(const std::string& dir, const Params& p, Problem& pb);
void reference_fit(const Problem& pb, const Params& p, Fit& out);
