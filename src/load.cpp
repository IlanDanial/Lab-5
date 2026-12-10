// Reads input/: meta.txt, spectra.f32 [A][L], minerals.f32 [E][2][L], asteroids.csv
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include "hapke.h"
#include "problem.h"

static bool read_floats(const std::string& path, std::vector<float>& v, size_t count) {
  v.resize(count);
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
  size_t got = fread(v.data(), sizeof(float), count, f);
  fclose(f);
  if (got != count) { fprintf(stderr, "%s: expected %zu floats, got %zu\n", path.c_str(), count, got); return false; }
  return true;
}

bool load_problem(const std::string& dir, const Params& p, Problem& pb) {
  std::ifstream meta(dir + "/meta.txt");
  int At, Lt, Et; double l0, dl;
  if (!(meta >> At >> Lt >> Et >> l0 >> dl)) { fprintf(stderr, "cannot read %s/meta.txt\n", dir.c_str()); return false; }
  std::vector<std::string> names(Et); std::vector<double> rho(Et);
  for (int e = 0; e < Et; e++) meta >> names[e] >> rho[e];
  std::string flag;
  pb.normalize = !(meta >> flag && flag == "absolute");
  if (p.A < 1 || p.A > At || p.L < 2 || p.L > Lt || p.E < 1 || p.E > Et || p.K < 1) {
    fprintf(stderr, "sizes out of range: need 1 <= A <= %d, 2 <= L <= %d, 1 <= E <= %d, K >= 1\n", At, Lt, Et);
    return false;
  }
  if (p.E > MAX_E) {
    fprintf(stderr, "E = %d is above the built capacity of %d minerals: rebuild with EXTRA=-DMAX_E=%d\n", p.E, MAX_E, p.E);
    return false;
  }
  std::vector<float> spec, nk;
  if (!read_floats(dir + "/spectra.f32", spec, (size_t)At * Lt)) return false;
  if (!read_floats(dir + "/minerals.f32", nk, (size_t)Et * 2 * Lt)) return false;

  const int A = p.A, L = p.L, E = p.E;
  // L evenly spaced samples of the input grid, ends included
  std::vector<int> pick(L);
  for (int l = 0; l < L; l++) pick[l] = (int)std::llround((double)l * (Lt - 1) / (L - 1));
  pb.lambda.resize(L);
  double best = 1e9;
  for (int l = 0; l < L; l++) {
    pb.lambda[l] = l0 + dl * pick[l];
    double d = std::fabs(pb.lambda[l] - 0.55);
    if (d < best) { best = d; pb.lref = l; }
  }
  pb.n.resize((size_t)L * E); pb.k.resize((size_t)L * E);
  pb.rho.assign(rho.begin(), rho.begin() + E);
  pb.mineral.assign(names.begin(), names.begin() + E);
  for (int e = 0; e < E; e++)
    for (int l = 0; l < L; l++) {
      pb.n[(size_t)l * E + e] = nk[((size_t)e * 2 + 0) * Lt + pick[l]];
      pb.k[(size_t)l * E + e] = nk[((size_t)e * 2 + 1) * Lt + pick[l]];
    }
  pb.obs.resize((size_t)A * L);
  for (int a = 0; a < A; a++) {
    double ref = pb.normalize ? spec[(size_t)a * Lt + pick[pb.lref]] : 1.0;
    for (int l = 0; l < L; l++) pb.obs[(size_t)a * L + l] = spec[(size_t)a * Lt + pick[l]] / ref;
  }
  pb.asteroid.assign(A, "?"); pb.cls.assign(A, "?");
  std::ifstream ids(dir + "/asteroids.csv");
  std::string line;
  std::getline(ids, line);
  for (int a = 0; a < A && std::getline(ids, line); a++) {
    size_t c = line.find(',');
    pb.asteroid[a] = line.substr(0, c);
    if (c != std::string::npos) pb.cls[a] = line.substr(c + 1);
  }
  return true;
}
