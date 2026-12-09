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
#SBATCH --time=00:45:00
#SBATCH --account=eel4930
#SBATCH --qos=eel4930

# Lab 5: build, correctness, sanitizer, bug check, timing of every version, tuning builds, ncu.
# Usage (from lab5/): sbatch run.slurm [label]   env: REPS=10
# Output: logs/<label>_<jobid>/

LABEL=${1:-run}
LABEL=${LABEL//[^A-Za-z0-9_.-]/_}
REPS=${REPS:-10}
BENCH=${BENCH:-"591 8192 401 5 1"}      # timing size, CPU reference included
BIG=${BIG:-"591 262144 401 5 1"}        # larger size, GPU only
RAGGED=${RAGGED:-"13 1001 97 4 2"}      # sizes that are not multiples of any block or tile

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
if [[ ! -f Makefile || ! -f src/main.cu || ! -f input/meta.txt ]]; then
  echo "ERROR: submit from lab5 (need Makefile, src/main.cu, input/)" >&2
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
field() { sed -nE "s/.*$1=([^ ]+).*/\1/p" | tail -1; }   # field <name>: value of name=... on stdin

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
run "$LOGDIR/build.log" make OUT=asteroid_r8x8 EXTRA="-DRA=8 -DRC=8" || FAILS=$((FAILS + 1))
run "$LOGDIR/build.log" make OUT=asteroid_r2x8 EXTRA="-DRA=2 -DRC=8" || FAILS=$((FAILS + 1))
run "$LOGDIR/build.log" make OUT=asteroid_fastmath EXTRA="-use_fast_math" || FAILS=$((FAILS + 1))
./asteroid 1 1 2 1 1 --info --reps 1 | grep '^INFO' | tee -a "$LOGDIR/env.txt"
cuobjdump -res-usage asteroid 2> /dev/null | grep -A1 'Function' | grep -v '^--' > "$LOGDIR/resources.txt"

section "Copy ceiling"
run "$LOGDIR/copy.log" ./asteroid --copy-test

PASSED=0; TOTAL=0
check_case() {   # check_case <binary> <args...>
  TOTAL=$((TOTAL + 1))
  if run "$LOGDIR/correctness.log" "$@" --reps 1; then PASSED=$((PASSED + 1)); else
    FAILS=$((FAILS + 1)); echo ">>> FAIL: $*" | tee -a "$LOGDIR/correctness.log"
  fi
}
section "Correctness: 4 sizes x 2 seeds x 4 versions"
for size in "7 300 401 5" "13 1001 97 4" "64 4099 401 5" "591 2000 200 6"; do
  for seed in 1 2; do
    for v in 0 1 2 3; do check_case ./asteroid $size $seed --version $v; done
  done
done
section "Correctness: tuning builds"
for b in asteroid_r8x8 asteroid_r2x8 asteroid_fastmath; do
  check_case ./$b 13 1001 97 4 2 --version 3
  check_case ./$b 64 4099 401 5 1 --version 3
done
check_case ./asteroid_fastmath 64 4099 401 5 1 --version 0

section "Compute Sanitizer (ragged size $RAGGED)"
SAN=""
for v in 0 1 2 3; do
  if run "$LOGDIR/sanitizer.log" compute-sanitizer --tool memcheck --error-exitcode 1 ./asteroid $RAGGED --version $v --reps 1; then
    SAN="$SAN v$v=PASS"
  else
    SAN="$SAN v$v=FAIL"; FAILS=$((FAILS + 1))
  fi
done

section "Injected bug: the check must fail"
if run "$LOGDIR/bug.log" ./asteroid $RAGGED --version 3 --reps 1 --bug; then
  BUG="NOT CAUGHT"; FAILS=$((FAILS + 1))
else
  BUG="caught (check failed as expected)"
fi

section "Timing: $BENCH, $REPS repeats after 1 warm-up, CPU reference included"
for v in 0 1 2 3; do
  run "$LOGDIR/timing.log" ./asteroid $BENCH --version $v --reps "$REPS" || FAILS=$((FAILS + 1))
done
section "Timing: tuning builds at $BENCH (GPU only)"
for b in asteroid_r8x8 asteroid_r2x8 asteroid_fastmath; do
  run "$LOGDIR/timing_tuning.log" ./$b $BENCH --version 3 --reps "$REPS" --skip-ref || FAILS=$((FAILS + 1))
done
run "$LOGDIR/timing_tuning.log" ./asteroid_fastmath $BENCH --version 0 --reps "$REPS" --skip-ref || FAILS=$((FAILS + 1))

section "Timing: $BIG (GPU only, versions 1 to 3)"
for v in 1 2 3; do
  run "$LOGDIR/timing_big.log" ./asteroid $BIG --version $v --reps "$REPS" --skip-ref || FAILS=$((FAILS + 1))
done
run "$LOGDIR/timing_big.log" ./asteroid $BIG --version 3 --reps 1 --skip-ref --out "$LOGDIR/best_fits.csv" || FAILS=$((FAILS + 1))

# After timing: ncu replays the kernels
section "Nsight Compute"
NCU_STATUS="ncu not found on PATH"
if command -v ncu > /dev/null; then
  NCU_STATUS="see ncu_v*.txt"
  for v in 0 1 2 3; do
    ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
        --section ComputeWorkloadAnalysis --section SchedulerStats --section WarpStateStats \
        ./asteroid $BENCH --version $v --reps 1 --skip-ref > "$LOGDIR/ncu_v$v.txt" 2>&1
    grep -q "ERR_NVGPUCTRPERM" "$LOGDIR/ncu_v$v.txt" && NCU_STATUS="BLOCKED: no permission to read GPU performance counters"
    grep -E '^  [a-z_]+\(|Duration|Memory Throughput|Compute \(SM\) Throughput|Achieved Occupancy|Theoretical Occupancy|Registers Per Thread|L1/TEX Hit|L2 Hit|DRAM Throughput' \
      "$LOGDIR/ncu_v$v.txt" | sed "s/^/v$v: /" >> "$LOGDIR/ncu_summary.txt"
  done
  cat "$LOGDIR/ncu_summary.txt" 2> /dev/null
fi

section "Summary"
med() { grep "^TIMING version=$2 " "$1" | field kernel_median_ms; }
CPU_MS=$(grep '^E2E version=0' "$LOGDIR/timing.log" | field cpu_ref_ms)
BASE=$(med "$LOGDIR/timing.log" 0)
{
  echo "Label:        $LABEL"
  echo "GPU:          $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) on $(hostname)"
  echo "Correctness:  $PASSED/$TOTAL cases pass"
  echo "Sanitizer:   $SAN"
  echo "Bug check:    $BUG"
  echo "Copy ceiling: $(grep '^COPY' "$LOGDIR/copy.log" | field read_plus_write_gb_per_s) GB/s (read + write)"
  echo "Timing at $BENCH, median of $REPS kernel times (ms), CPU reference $CPU_MS ms:"
  for v in 0 1 2 3; do
    M=$(med "$LOGDIR/timing.log" $v)
    E=$(grep "^E2E version=$v" "$LOGDIR/timing.log" | field gpu_end_to_end_ms)
    echo "  version $v: kernel $M  speedup over v0 $(awk -v b="$BASE" -v m="$M" 'BEGIN { if (m > 0) printf "%.2fx", b / m; else print "n/a" }')  end to end $E  vs CPU $(awk -v c="$CPU_MS" -v e="$E" 'BEGIN { if (e > 0) printf "%.1fx", c / e; else print "n/a" }')"
  done
  echo "Tuning builds at the same size (version 3 unless noted):"
  grep -E '^\$|^TIMING' "$LOGDIR/timing_tuning.log" | paste - - | sed -E 's/^\$ \.\/([a-z0-9_]+) .*--version ([0-9]).*kernel_median_ms=([0-9.]+).*/  \1 v\2: kernel \3/'
  echo "Timing at $BIG (GPU only):"
  for v in 1 2 3; do echo "  version $v: kernel $(med "$LOGDIR/timing_big.log" $v)"; done
  echo "ncu:          $NCU_STATUS"
  echo "Logs:         $LOGDIR/"
  if (( FAILS > 0 )); then echo "STATUS:       $FAILS FAILURE(S), check the logs above"; else echo "STATUS:       all checks passed"; fi
} | tee "$LOGDIR/summary.txt"

exit $(( FAILS > 0 ? 1 : 0 ))
