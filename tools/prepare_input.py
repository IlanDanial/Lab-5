"""Build the small input files the program reads, from the downloads in data/.
Usage (from lab5/): python tools/prepare_input.py      (needs numpy; run tools/fetch_spectra.py first)
Writes input/spectra.f32, input/minerals.f32, input/meta.txt, input/asteroids.csv"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
OC = os.path.join(D, "optical_constants")
OUT = os.path.join(ROOT, "input")
os.makedirs(OUT, exist_ok=True)


def table(path, skip=0, delim=None):
    return np.loadtxt(os.path.join(OC, path), skiprows=skip, delimiter=delim)


def on_grid(wl_um, n, k, grid):
    o = np.argsort(wl_um)
    return np.interp(grid, wl_um[o], n[o]), np.interp(grid, wl_um[o], k[o])


# Asteroid spectra: Korda & Kohout 2023 set, 450 to 2450 nm in 5 nm steps, normalized at 550 nm
z = np.load(os.path.join(D, "korda", "v3.0", "datasets", "asteroid-spectra_denoised_norm.npz"), allow_pickle=True)
spectra = z["spectra"].astype(np.float32)
grid = z["wavelengths"].astype(np.float64) / 1000.0   # microns
assert np.allclose(np.diff(grid), 0.005) and abs(grid[0] - 0.45) < 1e-9

# Minerals: (name, density g/cm^3, wavelength um, n, k)
minerals = []
ol = [table(f"jena/olivineSC_{ax}.txt") for ax in "xyz"]   # columns: um, n, k; one file per crystal axis
n = np.mean([on_grid(t[:, 0], t[:, 1], t[:, 2], grid)[0] for t in ol], axis=0)
k = np.mean([on_grid(t[:, 0], t[:, 1], t[:, 2], grid)[1] for t in ol], axis=0)
minerals.append(("olivine", 3.32, n, k))

R = "rucks_opx/VisNIR_data/VisNIR_data/"
for name, d, rho in (("enstatite", "En1/En", 3.20), ("fe_pyroxene", "Fen1/Fen", 3.50)):
    kk = table(R + d + "_k4_all.txt", skip=1)   # last column is the average over phase angles
    nn = table(R + d + "_n4_all.txt", skip=1)
    minerals.append((name, rho, *on_grid(nn[:, 0], nn[:, -1], kk[:, -1], grid)))

fe = table("cahill_fe_ni/Fe_optical_constants.txt", skip=5)   # nm, n, k
minerals.append(("iron", 7.87, *on_grid(fe[:, 0] / 1000.0, fe[:, 1], fe[:, 2], grid)))

tr = [table(f"jena/troilite_FeS_300K_{ax}.txt", skip=1) for ax in ("ex", "ez")]
n = np.mean([on_grid(t[:, 0], t[:, 1], t[:, 2], grid)[0] for t in tr], axis=0)
k = np.mean([on_grid(t[:, 0], t[:, 1], t[:, 2], grid)[1] for t in tr], axis=0)
minerals.append(("troilite", 4.61, n, k))

c = table("jena/cel800.txt")   # um, n, k
minerals.append(("carbon", 1.80, *on_grid(c[:, 0], c[:, 1], c[:, 2], grid)))

# order: the first E are used when the program is run with E minerals
order = ["olivine", "enstatite", "iron", "troilite", "carbon", "fe_pyroxene"]
minerals.sort(key=lambda m: order.index(m[0]))

spectra.tofile(os.path.join(OUT, "spectra.f32"))                       # [A][L]
nk = np.stack([np.stack([m[2], m[3]]) for m in minerals]).astype(np.float32)
nk.tofile(os.path.join(OUT, "minerals.f32"))                           # [E][2][L]: n then k
with open(os.path.join(OUT, "meta.txt"), "w", newline="\n") as f:
    f.write(f"{spectra.shape[0]} {spectra.shape[1]} {len(minerals)}\n")
    f.write(f"{grid[0]:.6f} {grid[1] - grid[0]:.6f}\n")
    for m in minerals:
        f.write(f"{m[0]} {m[1]:.2f}\n")
with open(os.path.join(OUT, "asteroids.csv"), "w", newline="\n") as f:
    f.write("number,class\n")
    for row, lab in zip(z["metadata"], z["labels"].ravel()):
        f.write(f"{row[0]},{lab}\n")

print(f"asteroids {spectra.shape[0]}, wavelengths {spectra.shape[1]} ({grid[0]:.2f} to {grid[-1]:.2f} um)")
for m in minerals:
    print(f"  {m[0]:<12} rho {m[1]:.2f}  n {m[2].min():.3f}..{m[2].max():.3f}  k {m[3].min():.2e}..{m[3].max():.2e}")


# The example that ships with the Lapotre et al. 2017 code: lab mixture of one third each
# olivine, enstatite, anorthite, absolute reflectance, fitted over 0.8 to 2.5 um.
LAP = os.path.join(D, "browser", "lapotre2017_matlab_mcmc", "MCMC_unmixing_routines")
if os.path.isdir(LAP):
    out2 = os.path.join(ROOT, "input_lapotre")
    os.makedirs(out2, exist_ok=True)
    spec = np.loadtxt(os.path.join(LAP, "O33E33A33.txt"))          # wavelength in m, reflectance
    wl = spec[:, 0] * 1e6
    keep = (wl >= 0.8 - 1e-9) & (wl <= 2.5 + 1e-9)                  # min_lam, max_lam in load_data.m
    g = wl[keep]
    nk2 = []
    for name in ("olivine", "enstatite", "anorthite"):
        t = np.loadtxt(os.path.join(LAP, name + ".txt"))            # m, n, k
        nk2.append(np.stack([np.interp(g, t[:, 0] * 1e6, t[:, 1]), np.interp(g, t[:, 0] * 1e6, t[:, 2])]))
    spec[keep, 1].astype(np.float32)[None, :].tofile(os.path.join(out2, "spectra.f32"))
    np.stack(nk2).astype(np.float32).tofile(os.path.join(out2, "minerals.f32"))
    with open(os.path.join(out2, "meta.txt"), "w", newline="\n") as f:
        f.write(f"1 {len(g)} 3\n{g[0]:.6f} {g[1] - g[0]:.6f}\n")
        for name, rho in (("olivine", 3.32), ("enstatite", 3.20), ("anorthite", 2.73)):   # rho in load_data.m
            f.write(f"{name} {rho:.2f}\n")
        f.write("absolute\n")
    with open(os.path.join(out2, "asteroids.csv"), "w", newline="\n") as f:
        f.write("number,class\nO33E33A33,lab\n")
    print(f"paper example: 1 spectrum, {len(g)} wavelengths ({g[0]:.2f} to {g[-1]:.2f} um) -> input_lapotre/")
