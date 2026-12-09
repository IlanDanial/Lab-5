import Mathlib

/-!
The sequential form of one CATMIP stage and its data-parallel form give the same result.
Exact (real) arithmetic. Floating-point reordering is covered by the 1e-9 check in the program.

S = samples, B = wavelength bands, M = minerals.
-/

open Finset

namespace Catmip

variable {S B M T : Type*} [Fintype S] [Fintype B] [Fintype M] [Fintype T]

/-- Single-scattering albedo of the mixture at band `b`: sum over minerals. -/
def mixAlbedo (f : M → ℝ) (w : M → B → ℝ) (b : B) : ℝ := ∑ m, f m * w m b

/-- Misfit of one sample: sum over bands of the squared residual.
`r` turns the mixture albedo into reflectance. -/
def misfit (r : ℝ → ℝ) (obs : B → ℝ) (f : M → ℝ) (w : M → B → ℝ) : ℝ :=
  ∑ b, (obs b - r (mixAlbedo f w b)) ^ 2

/-- The bands can be visited in any order. -/
theorem misfit_any_order (r : ℝ → ℝ) (obs : B → ℝ) (f : M → ℝ) (w : M → B → ℝ) (σ : B ≃ B) :
    ∑ b, (obs (σ b) - r (mixAlbedo f w (σ b))) ^ 2 = misfit r obs f w :=
  Equiv.sum_comp σ fun b => (obs b - r (mixAlbedo f w b)) ^ 2

/-- The bands can be split into tiles, each tile summed on its own, then the tiles added. -/
theorem misfit_by_tiles [DecidableEq T] (r : ℝ → ℝ) (obs : B → ℝ) (f : M → ℝ) (w : M → B → ℝ)
    (tile : B → T) :
    ∑ t, ∑ b ∈ univ.filter (fun b => tile b = t), (obs b - r (mixAlbedo f w b)) ^ 2
      = misfit r obs f w :=
  Finset.sum_fiberwise univ tile fun b => (obs b - r (mixAlbedo f w b)) ^ 2

/-- One element per (sample, band): the grid a data-parallel kernel runs over.
Summing the grid by rows gives every sample's misfit. -/
theorem grid_sum_rows (g : S → B → ℝ) :
    ∑ p : S × B, g p.1 p.2 = ∑ s, ∑ b, g s b :=
  Fintype.sum_prod_type fun p : S × B => g p.1 p.2

/-- Rows and columns of the grid can be swapped. -/
theorem grid_sum_swap (g : S → B → ℝ) :
    ∑ s, ∑ b, g s b = ∑ b, ∑ s, g s b :=
  Finset.sum_comm

/-- Mineral terms can be accumulated band by band or mineral by mineral. -/
theorem minerals_bands_swap (f : M → ℝ) (w : M → B → ℝ) :
    ∑ b, mixAlbedo f w b = ∑ m, f m * ∑ b, w m b := by
  unfold mixAlbedo
  rw [Finset.sum_comm]
  simp [Finset.mul_sum]

omit [Fintype S] in
/-- Samples do not interact inside a stage. Advancing every sample by one step, for each step in
turn (data parallel), equals running each sample's whole chain on its own (task parallel).
`steps` is the list of Metropolis steps; step `k` of sample `s` is `steps[k] s`. -/
theorem sweep_eq_chains {α : S → Type*} (steps : List (∀ s, α s → α s)) (x : ∀ s, α s) :
    steps.foldl (fun y st => fun s => st s (y s)) x
      = fun s => steps.foldl (fun a st => st s a) (x s) := by
  induction steps generalizing x with
  | nil => rfl
  | cons st rest ih => simp only [List.foldl_cons]; exact ih _

/-- A stage statistic that is a sum over samples (accept count, weighted moments) does not depend
on the order the samples finish in. -/
theorem stage_sum_any_order (h : S → ℝ) (σ : S ≃ S) : ∑ s, h (σ s) = ∑ s, h s :=
  Equiv.sum_comp σ h

end Catmip
