#!/bin/bash -l
#SBATCH --job-name=gpu_lab5_multi
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=2
#SBATCH --mem=24gb
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:3
#SBATCH --time=01:00:00
#SBATCH --account=eel4930
#SBATCH --qos=eel4930

# Lab 5 on 1, 2 and 3 GPUs: one MPI rank per GPU, the bands are split across the ranks.
# Usage (from lab5/): sbatch run_multi.slurm [label]   env: REPS=5
# Output: logs/<label>_<jobid>/

LABEL=${1:-multi}
LABEL=${LABEL//[^A-Za-z0-9_.-]/_}
REPS=${REPS:-5}
NM=${NM:-2000}                          # samples per asteroid, as in the paper
BENCH=${BENCH:-"32 1 401 5 1"}          # timing size
CHECK_NM=${CHECK_NM:-500}
TUNE=${TUNE:-"-DSPT=8 -DBPT=4"}         # samples and bands per thread
RANKS="1 2 3"

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
if [[ ! -f Makefile || ! -f src/catmip.cu || ! -f input/meta.txt ]]; then
  echo "ERROR: submit from lab5 (need Makefile, src/catmip.cu, input/)" >&2
  exit 1
fi

LOGDIR="logs/${LABEL}_${SLURM_JOB_ID:-local}"
mkdir -p "$LOGDIR/src_snapshot"
cp src/* include/* Makefile run_multi.slurm "$LOGDIR/src_snapshot/"

FAILS=0
section() { echo; echo "=== $* ==="; }
# run <log> <cmd...>: tee to log, return the command's exit code
run() {
  local log=$1; shift
  echo "\$ $*" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  echo >> "$log"
  return "$rc"
}

module purge
module load cuda/13.2.1 gcc/14.2.0 openmpi/5.0.10

section "Environment"
{
  echo "Job ID:  ${SLURM_JOB_ID:-n/a}"
  echo "Label:   $LABEL"
  echo "Host:    $(hostname)"
  echo "Date:    $(date)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  nvcc --version | tail -2
  gcc --version | head -1
  mpirun --version | head -1
  module list 2>&1 | grep -v '^$'
} 2>&1 | tee "$LOGDIR/env.txt"

section "Build: asteroid (no MPI) and asteroid_mpi, $TUNE"
make clean > /dev/null
if ! run "$LOGDIR/build.log" make EXTRA="$TUNE"; then echo "BUILD FAILED, see $LOGDIR/build.log"; exit 1; fi
if ! run "$LOGDIR/build.log" make mpi EXTRA="$TUNE"; then echo "MPI BUILD FAILED, see $LOGDIR/build.log"; exit 1; fi

PASSED=0; TOTAL=0
check_case() {   # check_case <cmd...>: every VERIFY and BOOKKEEPING line in the output must say PASS
  TOTAL=$((TOTAL + 1))
  if run "$LOGDIR/correctness.log" "$@" --reps 1 --cversion 4; then PASSED=$((PASSED + 1)); else
    FAILS=$((FAILS + 1)); echo ">>> FAIL: $*" | tee -a "$LOGDIR/correctness.log"
  fi
}
section "Correctness: 2 ragged sizes and the paper example, no MPI and 1, 2, 3 ranks"
i=0
for size in "3 1 97 3 1 --nm $CHECK_NM" "2 1 50 4 2 --nm $CHECK_NM" "1 1 171 3 1 --input input_lapotre --nm $NM"; do
  i=$((i + 1))
  check_case ./asteroid $size --out "$LOGDIR/case${i}_single.csv"
  for x in $RANKS; do check_case mpirun -np $x ./asteroid_mpi $size --out "$LOGDIR/case${i}_ranks$x.csv"; done
  # one rank must give the same samples as the build without MPI
  TOTAL=$((TOTAL + 1))
  if cmp -s "$LOGDIR/case${i}_single.csv" "$LOGDIR/case${i}_ranks1.csv"; then
    PASSED=$((PASSED + 1)); echo "case $i: 1 rank matches asteroid" | tee -a "$LOGDIR/correctness.log"
  else
    FAILS=$((FAILS + 1)); echo ">>> FAIL: case $i, 1 rank differs from asteroid" | tee -a "$LOGDIR/correctness.log"
  fi
done

section "Injected bug at 3 ranks: the check must fail"
if run "$LOGDIR/bug.log" mpirun -np 3 ./asteroid_mpi 3 1 97 3 1 --nm "$CHECK_NM" --reps 1 --cversion 4 --bug; then
  BUG="NOT CAUGHT"; FAILS=$((FAILS + 1))
else
  BUG="caught (check failed as expected)"
fi

section "Timing: $BENCH, nm $NM, $REPS repeats after 1 warm-up"
# CPU reference once, at 1 rank
run "$LOGDIR/timing_ranks1.log" mpirun -np 1 ./asteroid_mpi $BENCH --nm "$NM" --reps "$REPS" --cversion 4 || FAILS=$((FAILS + 1))
for x in 2 3; do
  run "$LOGDIR/timing_ranks$x.log" mpirun -np $x ./asteroid_mpi $BENCH --nm "$NM" --reps "$REPS" --cversion 4 --skip-ref \
    || FAILS=$((FAILS + 1))
done
run "$LOGDIR/timing_single.log" ./asteroid $BENCH --nm "$NM" --reps "$REPS" --cversion 4 --skip-ref || FAILS=$((FAILS + 1))

section "Summary"
{
  echo "Label:        $LABEL"
  echo "GPUs:         $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | sed 's/^ *//') on $(hostname)"
  echo "Build:        $TUNE"
  echo "Correctness:  $PASSED/$TOTAL pass"
  echo "Bug check:    $BUG"
  echo "Timing at $BENCH, nm $NM (T = kernel + communication, median of $REPS):"
  grep -h '^RANK' "$LOGDIR"/timing_ranks3.log | sort -u | sed 's/^/  /'
  grep -h -E '^(REFERENCE|VERIFY|BOOKKEEPING|POSTERIOR)' "$LOGDIR/timing_ranks1.log" | sed 's/^/  /'
  echo "  no MPI: $(grep -h '^TIMING' "$LOGDIR/timing_single.log")"
  T1=$(grep -h '^SCALING' "$LOGDIR/timing_ranks1.log" | sed -E 's/.*total_ms=([0-9.]+).*/\1/')
  printf "  %-6s %-12s %-10s %-11s %-10s %-8s %s\n" ranks kernel_ms comm_ms comm_share total_ms speedup efficiency
  for x in $RANKS; do
    grep -h '^SCALING' "$LOGDIR/timing_ranks$x.log" | sed -E 's/[a-z_]+=//g' | awk -v t1="$T1" -v x="$x" \
      '{ printf "  %-6s %-12s %-10s %-11s %-10s %-8.2f %.2f\n", $4, $5, $6, $7, $8, t1 / $8, t1 / (x * $8) }'
  done
  echo "Logs:         $LOGDIR/"
  if (( FAILS > 0 )); then echo "STATUS:       $FAILS FAILURE(S), check the logs above"; else echo "STATUS:       all checks passed"; fi
} | tee "$LOGDIR/summary.txt"

exit $(( FAILS > 0 ? 1 : 0 ))
