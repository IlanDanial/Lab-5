// One problem instance: mineral tables, observed spectra, and the truth they were built from.
#pragma once
#include <vector>
#include "params.h"

struct Problem {
  std::vector<double> lambda;   // [L] microns
  std::vector<double> n, k;     // [L*E], wavelength-major: index l*E + e
  std::vector<double> rho;      // [E] g/cm^3
  std::vector<double> obs;      // [A*L] reflectance normalized at lref
  std::vector<double> sigma;    // [A] noise of each spectrum
  std::vector<double> true_abund, true_grain;   // [A*E]
  int lref = 0;                 // index of the wavelength nearest 0.55 um
};

// Output of a fit, one entry per asteroid
struct Fit {
  std::vector<double> best_chi2;      // [A]
  std::vector<int> best_cand;         // [A]
  std::vector<double> mean_abund;     // [A*E] likelihood-weighted mean over candidates
};

Problem make_problem(const Params& p);
void reference_fit(const Problem& pb, const Params& p, Fit& out);
