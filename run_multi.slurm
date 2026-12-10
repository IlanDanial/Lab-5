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
# Two exchanges of the row sums: MPI through host buffers, and NCCL in the kernels' stream (optional).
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
module load nccl/20.11   # NCCL exchange only, loaded last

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

section "Build: asteroid (no MPI), asteroid_mpi, asteroid_nccl, $TUNE"
make clean > /dev/null
if ! run "$LOGDIR/build.log" make EXTRA="$TUNE"; then echo "BUILD FAILED, see $LOGDIR/build.log"; exit 1; fi
if ! run "$LOGDIR/build.log" make mpi EXTRA="$TUNE"; then echo "MPI BUILD FAILED, see $LOGDIR/build.log"; exit 1; fi
# The NCCL exchange is optional: if it does not build, the rest still runs.
EXCH="mpi"
if run "$LOGDIR/build.log" make nccl EXTRA="$TUNE"; then
  EXCH="mpi nccl"
elif [[ -n "$HPC_NCCL_DIR" ]] && run "$LOGDIR/build.log" make nccl EXTRA="$TUNE" NCCL_HOME="$HPC_NCCL_DIR"; then
  export LD_LIBRARY_PATH="$HPC_NCCL_DIR/lib:$LD_LIBRARY_PATH"
  EXCH="mpi nccl"
else
  echo "NCCL build failed, skipping that exchange (see $LOGDIR/build.log)"
fi

PASSED=0; TOTAL=0
check_case() {   # check_case <cmd...>: every VERIFY and BOOKKEEPING line in the output must say PASS
  TOTAL=$((TOTAL + 1))
  if run "$LOGDIR/correctness.log" "$@" --reps 1 --cversion 4; then PASSED=$((PASSED + 1)); else
    FAILS=$((FAILS + 1)); echo ">>> FAIL: $*" | tee -a "$LOGDIR/correctness.log"
  fi
}
section "Correctness: no MPI and 1, 2, 3 ranks, exchanges: $EXCH"
echo "Uneven band splits: 97 bands leave a remainder at 2 and at 3 ranks, 50 at 3, 171 at 2."
i=0
for size in "3 1 97 3 1 --nm $CHECK_NM" "2 1 50 4 2 --nm $CHECK_NM" "1 1 171 3 1 --input input_lapotre --nm $NM"; do
  i=$((i + 1))
  check_case ./asteroid $size --out "$LOGDIR/case${i}_single.csv"
  for ex in $EXCH; do
    for x in $RANKS; do check_case mpirun -np $x ./asteroid_$ex $size --out "$LOGDIR/case${i}_${ex}_ranks$x.csv"; done
    # one rank must give the same samples as the build without MPI
    TOTAL=$((TOTAL + 1))
    if cmp -s "$LOGDIR/case${i}_single.csv" "$LOGDIR/case${i}_${ex}_ranks1.csv"; then
      PASSED=$((PASSED + 1)); echo "case $i: asteroid_$ex at 1 rank matches asteroid" | tee -a "$LOGDIR/correctness.log"
    else
      FAILS=$((FAILS + 1)); echo ">>> FAIL: case $i, asteroid_$ex at 1 rank differs from asteroid" | tee -a "$LOGDIR/correctness.log"
    fi
  done
done

section "Injected bugs: the check must fail"
BUG="caught (check failed as expected)"; BUGCOMM="caught (check failed as expected)"
for ex in $EXCH; do
  # the kernels ignore the last eighth of the bands
  if run "$LOGDIR/bug.log" mpirun -np 3 ./asteroid_$ex 3 1 97 3 1 --nm "$CHECK_NM" --reps 1 --cversion 4 --bug; then
    BUG="NOT CAUGHT ($ex)"; FAILS=$((FAILS + 1))
  fi
  # the ranks do not add their row sums
  for x in 2 3; do
    if run "$LOGDIR/bug_comm.log" mpirun -np $x ./asteroid_$ex 3 1 97 3 1 --nm "$CHECK_NM" --reps 1 --cversion 4 --bug-comm; then
      BUGCOMM="NOT CAUGHT ($ex, $x ranks)"; FAILS=$((FAILS + 1))
    fi
  done
done

section "Timing: $BENCH, nm $NM, $REPS repeats after 1 warm-up"
# CPU reference once, at 1 rank
run "$LOGDIR/timing_ranks1.log" mpirun -np 1 ./asteroid_mpi $BENCH --nm "$NM" --reps "$REPS" --cversion 4 || FAILS=$((FAILS + 1))
for ex in $EXCH; do
  for x in 2 3; do
    run "$LOGDIR/timing_${ex}_ranks$x.log" mpirun -np $x ./asteroid_$ex $BENCH --nm "$NM" --reps "$REPS" --cversion 4 --skip-ref \
      || FAILS=$((FAILS + 1))
  done
done
run "$LOGDIR/timing_single.log" ./asteroid $BENCH --nm "$NM" --reps "$REPS" --cversion 4 --skip-ref || FAILS=$((FAILS + 1))

total() { grep -h '^SCALING' "$1" 2> /dev/null | sed -E 's/.*total_ms=([0-9.]+).*/\1/'; }
section "Summary"
{
  echo "Label:        $LABEL"
  echo "GPUs:         $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | sed 's/^ *//') on $(hostname)"
  echo "Build:        $TUNE, exchanges: $EXCH"
  echo "Correctness:  $PASSED/$TOTAL pass"
  echo "Bug check:    $BUG"
  echo "Exchange left out (--bug-comm): $BUGCOMM"
  echo "Timing at $BENCH, nm $NM (T = kernel + host communication, median of $REPS):"
  grep -h '^RANK' "$LOGDIR"/timing_mpi_ranks3.log | sort -u | sed 's/^/  /'
  grep -h -E '^(REFERENCE|VERIFY|BOOKKEEPING|POSTERIOR)' "$LOGDIR/timing_ranks1.log" | sed 's/^/  /'
  echo "  no MPI: $(grep -h '^TIMING' "$LOGDIR/timing_single.log")"
  T1=$(total "$LOGDIR/timing_ranks1.log")
  printf "  %-9s %-6s %-12s %-10s %-11s %-10s %-8s %-11s %s\n" exchange ranks kernel_ms comm_ms comm_share total_ms speedup efficiency identical
  grep -h '^SCALING' "$LOGDIR/timing_ranks1.log" | sed -E 's/[a-z_]+=//g' | awk \
    '{ printf "  %-9s %-6s %-12s %-10s %-11s %-10s %-8.2f %-11.2f %s\n", $4, $5, $6, $7, $8, $9, 1, 1, $10 }'
  for ex in $EXCH; do
    for x in 2 3; do
      grep -h '^SCALING' "$LOGDIR/timing_${ex}_ranks$x.log" | sed -E 's/[a-z_]+=//g' | awk -v t1="$T1" -v x="$x" \
        '{ printf "  %-9s %-6s %-12s %-10s %-11s %-10s %-8.2f %-11.2f %s\n", $4, $5, $6, $7, $8, $9, t1 / $9, t1 / (x * $9), $10 }'
    done
  done
  echo "  nccl: the exchange runs in the stream and is inside kernel_ms; comm_ms is the per-stage agreement test"
  if [[ "$EXCH" == *nccl* ]]; then
    for x in 2 3; do
      TM=$(total "$LOGDIR/timing_mpi_ranks$x.log"); TN=$(total "$LOGDIR/timing_nccl_ranks$x.log")
      awk -v m="$TM" -v n="$TN" -v x="$x" 'BEGIN { if (n > 0) printf "  MPI / NCCL time at %d ranks: %.2f\n", x, m / n }'
    done
  fi
  echo "Bytes exchanged:"
  grep -h '^EXCHANGE' "$LOGDIR"/timing_*_ranks[23].log | sed 's/^/  /'
  echo "Logs:         $LOGDIR/"
  if (( FAILS > 0 )); then echo "STATUS:       $FAILS FAILURE(S), check the logs above"; else echo "STATUS:       all checks passed"; fi
} | tee "$LOGDIR/summary.txt"

exit $(( FAILS > 0 ? 1 : 0 ))
