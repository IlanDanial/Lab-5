#!/bin/bash -l
#SBATCH --job-name=gpu_lab5
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --time=01:00:00
#SBATCH --account=eel4930
#SBATCH --qos=eel4930

# Lab 5: build, correctness, sanitizer, bug check, paper example, timing of every version, ncu.
# Usage (from lab5/): sbatch run.slurm [label]   env: REPS=10
# Output: logs/<label>_<jobid>/

LABEL=${1:-run}
LABEL=${LABEL//[^A-Za-z0-9_.-]/_}
REPS=${REPS:-10}
NM=${NM:-2000}                          # samples per asteroid, as in the paper
BENCH=${BENCH:-"32 1 401 5 1"}          # timing size, CPU reference included
ALL=${ALL:-"591 1 401 5 1"}             # every asteroid, GPU only
RAGGED=${RAGGED:-"2 1 50 4 2"}          # for the sanitizer
CHECK_NM=${CHECK_NM:-500}
NCU_SIZE=${NCU_SIZE:-"8 1 401 5 1"}

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
if [[ ! -f Makefile || ! -f src/catmip.cu || ! -f input/meta.txt ]]; then
  echo "ERROR: submit from lab5 (need Makefile, src/catmip.cu, input/)" >&2
  exit 1
fi

LOGDIR="logs/${LABEL}_${SLURM_JOB_ID:-local}"
mkdir -p "$LOGDIR/src_snapshot"
cp src/* include/* Makefile "$LOGDIR/src_snapshot/"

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
module load cuda/13.2.1 gcc/14.2.0

section "Environment"
{
  echo "Job ID:  ${SLURM_JOB_ID:-n/a}"
  echo "Label:   $LABEL"
  echo "Host:    $(hostname)"
  echo "Date:    $(date)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvcc --version | tail -2
  gcc --version | head -1
  module list 2>&1 | grep -v '^$'
} 2>&1 | tee "$LOGDIR/env.txt"

section "Build"
make clean > /dev/null
if ! run "$LOGDIR/build.log" make; then echo "BUILD FAILED, see $LOGDIR/build.log"; exit 1; fi
run "$LOGDIR/build.log" make OUT=asteroid_fastmath EXTRA="-use_fast_math" || FAILS=$((FAILS + 1))
./asteroid --info --copy-test | tee "$LOGDIR/device.txt"
cuobjdump -res-usage asteroid 2> /dev/null | grep -A1 'Function' | grep -v '^--' > "$LOGDIR/resources.txt"

PASSED=0; TOTAL=0
check_case() {   # check_case <binary> <args...>: every VERIFY line in the output must say PASS
  TOTAL=$((TOTAL + 1))
  if run "$LOGDIR/correctness.log" "$@" --reps 1; then PASSED=$((PASSED + 1)); else
    FAILS=$((FAILS + 1)); echo ">>> FAIL: $*" | tee -a "$LOGDIR/correctness.log"
  fi
}
section "Correctness: 3 sizes x 2 seeds, all 4 versions each"
for size in "3 1 97 3" "2 1 50 4" "5 1 401 5"; do
  for seed in 1 2; do check_case ./asteroid $size $seed --nm "$CHECK_NM"; done
done
section "Correctness: fast-math build"
check_case ./asteroid_fastmath 3 1 97 3 1 --nm "$CHECK_NM"
section "Correctness: brute-force search (not used in the report)"
for v in 0 1 2 3; do check_case ./asteroid 13 1001 97 4 2 --method brute --version $v; done

section "Compute Sanitizer (ragged size $RAGGED)"
if run "$LOGDIR/sanitizer.log" compute-sanitizer --tool memcheck --error-exitcode 1 ./asteroid $RAGGED --nm 64 --reps 1; then
  SAN="PASS (all 4 versions)"
else
  SAN="FAIL"; FAILS=$((FAILS + 1))
fi

section "Injected bug: the check must fail"
if run "$LOGDIR/bug.log" ./asteroid 3 1 97 3 1 --nm "$CHECK_NM" --reps 1 --bug; then
  BUG="NOT CAUGHT"; FAILS=$((FAILS + 1))
else
  BUG="caught (check failed as expected)"
fi

section "Paper example: one third each olivine, enstatite, anorthite"
run "$LOGDIR/paper_example.log" ./asteroid 1 1 171 3 1 --input input_lapotre --nm "$NM" --reps "$REPS" \
  --out "$LOGDIR/paper_example.csv" || FAILS=$((FAILS + 1))
for seed in 2 3; do
  run "$LOGDIR/paper_example.log" ./asteroid 1 1 171 3 $seed --input input_lapotre --nm "$NM" --reps 1 --cversion 2 \
    --out "$LOGDIR/paper_example_seed$seed.csv" || FAILS=$((FAILS + 1))
done

section "Timing: $BENCH, nm $NM, $REPS repeats after 1 warm-up, CPU reference included"
run "$LOGDIR/timing.log" ./asteroid $BENCH --nm "$NM" --reps "$REPS" || FAILS=$((FAILS + 1))
section "Timing: fast-math build, same size (GPU only)"
run "$LOGDIR/timing_fastmath.log" ./asteroid_fastmath $BENCH --nm "$NM" --reps "$REPS" --skip-ref || FAILS=$((FAILS + 1))

section "All asteroids: $ALL (GPU only, version 2)"
run "$LOGDIR/timing_all.log" ./asteroid $ALL --nm "$NM" --reps 1 --skip-ref --cversion 2 --out "$LOGDIR/asteroid_fits.csv" \
  || FAILS=$((FAILS + 1))

# After timing: ncu replays the kernels. 3 stage launches per version are enough.
section "Nsight Compute"
NCU_STATUS="ncu not found on PATH"
if command -v ncu > /dev/null; then
  NCU_STATUS="see ncu_v*.txt"
  for v in 0 1 2 3; do
    ncu --launch-skip 2 --launch-count 3 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
        --section ComputeWorkloadAnalysis --section SchedulerStats --section WarpStateStats \
        ./asteroid $NCU_SIZE --nm 500 --reps 1 --skip-ref --cversion $v > "$LOGDIR/ncu_v$v.txt" 2>&1
    grep -q "ERR_NVGPUCTRPERM" "$LOGDIR/ncu_v$v.txt" && NCU_STATUS="BLOCKED: no permission to read GPU performance counters"
    grep -E 'cat_[a-z_]+|Duration|Memory Throughput|Compute \(SM\) Throughput|Achieved Occupancy|Theoretical Occupancy|Registers Per Thread|L1/TEX Hit|L2 Hit|DRAM Throughput|Issue Slot' \
      "$LOGDIR/ncu_v$v.txt" | sed "s/^/v$v: /" >> "$LOGDIR/ncu_summary.txt"
  done
  cat "$LOGDIR/ncu_summary.txt" 2> /dev/null
fi

section "Summary"
{
  echo "Label:        $LABEL"
  echo "GPU:          $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) on $(hostname)"
  echo "Correctness:  $PASSED/$TOTAL runs pass"
  echo "Sanitizer:    $SAN"
  echo "Bug check:    $BUG"
  grep '^COPY' "$LOGDIR/device.txt"
  echo "Paper example (true mixture 1/3 each):"
  cat "$LOGDIR/paper_example.csv" 2> /dev/null | cut -d, -f1-13
  echo "Timing at $BENCH, nm $NM:"
  grep -E '^(REFERENCE|TIMING|VERIFY|E2E)' "$LOGDIR/timing.log" | sed 's/^/  /'
  echo "Fast-math build, same size:"
  grep -E '^(TIMING|E2E)' "$LOGDIR/timing_fastmath.log" | sed 's/^/  /'
  echo "All asteroids, $ALL:"
  grep -E '^(TIMING|E2E)' "$LOGDIR/timing_all.log" | sed 's/^/  /'
  echo "ncu:          $NCU_STATUS"
  echo "Logs:         $LOGDIR/"
  if (( FAILS > 0 )); then echo "STATUS:       $FAILS FAILURE(S), check the logs above"; else echo "STATUS:       all checks passed"; fi
} | tee "$LOGDIR/summary.txt"

exit $(( FAILS > 0 ? 1 : 0 ))
