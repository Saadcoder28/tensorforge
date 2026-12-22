#!/usr/bin/env bash
# One session on a rented GPU: build, correctness, timings, hardware counters.
#
# usage: tools/gpu_session.sh [--minutes N] [--out DIR] [--rehearse]
#
#   --minutes N   Start nothing that could run longer than this many minutes from now. Default 100
#   --out DIR     Default results/<time>-<GPU>. Name an earlier one to continue it: steps that
#                 passed are skipped
#   --rehearse    Test this script on a machine without a GPU, with a tiny model on the CPU
#
# Every step writes its files as it goes and a line to steps.tsv, so an interrupted session keeps
# what it has. If the kernels turn out to be wrong, the session ends there: timings of wrong
# results are worthless, and the machine costs money. The script never stops or deletes a machine.
set -uo pipefail

minutes=100
out=
rehearse=0
while [ $# -gt 0 ]; do
  case $1 in
    --minutes) minutes=${2:?--minutes needs a number}; shift 2 ;;
    --out) out=${2:?--out needs a directory}; shift 2 ;;
    --rehearse) rehearse=1; shift ;;
    *) sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//p;}' "$0"; [ "$1" = --help ]; exit ;;
  esac
done
[[ $minutes =~ ^[1-9][0-9]*$ ]] || { echo "error: --minutes: not a number: $minutes" >&2; exit 1; }

cd "$(dirname "$0")/.." || exit 1
deadline=$((SECONDS + 60 * minutes))
# The CUDA packages for Ubuntu install here, and do not touch PATH.
[ -d /usr/local/cuda/bin ] && PATH=$PATH:/usr/local/cuda/bin

fail() { echo "error: $*" >&2; exit 1; }
for tool in cmake ninja nvcc g++ curl; do
  command -v "$tool" >/dev/null || fail "$tool is not installed, see docs/gpu.md"
done

if [ $rehearse = 1 ]; then
  device=cpu gpu=rehearsal architecture=89
else
  device=cuda
  command -v nvidia-smi >/dev/null || fail "no NVIDIA driver here. --rehearse runs without a GPU"
  gpu=$(nvidia-smi --id=0 --query-gpu=name --format=csv,noheader) || fail "nvidia-smi: $gpu"
  # The compute capability 8.9 is the architecture 89.
  architecture=$(nvidia-smi --id=0 --query-gpu=compute_cap --format=csv,noheader | tr -d '. ')
  [[ $architecture =~ ^[0-9]+$ ]] || fail "nvidia-smi: no compute capability: $architecture"
fi

out=${out:-results/$(date -u +%Y%m%d-%H%M%S)-$(tr -cs 'A-Za-z0-9\n' - <<<"$gpu")}
mkdir -p "$out" || exit 1
out=$(cd "$out" && pwd)
model=$PWD/models/SmolLM2-135M-Instruct
[ $rehearse = 1 ] && model=$PWD/tests/fixtures/tiny_llama
build=build/cuda
failed=0

# shellcheck disable=SC2329  # The functions below are called through step or trap.
# step NAME LIMIT_MINUTES COMMAND... : runs a step and records how it went. The log is NAME.log.
step() {
  local name=$1 limit=$((60 * $2)) start=$SECONDS status
  shift 2
  if [ -e "$out/$name.done" ]; then
    echo "== $name: done earlier"
    return 0
  fi
  if [ $((SECONDS + limit)) -gt "$deadline" ]; then
    echo "== $name: skipped, it may take $((limit / 60)) minutes and the time is nearly up"
    printf '%s\tno time\t0\n' "$name" >>"$out/steps.tsv"
    failed=1
    return 1
  fi
  echo "== $name (at most $((limit / 60)) min)"
  # timeout cannot start a shell function, so functions run in a new shell that knows them.
  timeout --kill-after=10 "$limit" bash -o pipefail -c '"$@"' _ "$@" >"$out/$name.log" 2>&1
  status=$?
  if [ $status = 0 ]; then
    touch "$out/$name.done"
    printf '%s\tpassed\t%d\n' "$name" $((SECONDS - start)) >>"$out/steps.tsv"
    echo "   passed after $((SECONDS - start)) s"
    return 0
  fi
  failed=1
  [ $status = 124 ] && status="timed out" || status="failed ($status)"
  printf '%s\t%s\t%d\n' "$name" "$status" $((SECONDS - start)) >>"$out/steps.tsv"
  echo "   $status after $((SECONDS - start)) s, the end of $out/$name.log:"
  tail -n 25 "$out/$name.log" | sed 's/^/   | /'
  return 1
}

environment() {
  date -u
  git log -1 --format='commit %H'
  git status --short
  uname -a
  lscpu
  nvcc --version
  g++ --version
  [ "$rehearse" = 1 ] || nvidia-smi -q
}

build() {
  cmake --preset cuda -G Ninja -DCMAKE_CUDA_ARCHITECTURES="$architecture" -DTENSORFORGE_NATIVE=ON &&
    cmake --build --preset cuda
}

# Runs GPU tests. A skipped test proves nothing, yet GoogleTest and CTest both count it as a success.
gpu_tests() {
  "$build/tests/tensorforge_tests" --gtest_filter="$1" --gtest_output="xml:$out/$2.xml" |
    tee "$out/$2.txt" || return 1
  grep -q '\[  PASSED  \] [1-9]' "$out/$2.txt" || [ "$rehearse" = 1 ] || return 1
  if grep -q '\[  SKIPPED \]' "$out/$2.txt" && [ "$rehearse" = 0 ]; then
    echo "error: tests were skipped"
    return 1
  fi
}

# profile FILE OPTIONS... : the CSV keeps its name only once it is complete.
profile() {
  local file=$1
  shift
  "$build/tensorforge-profile" --device "$device" "$@" >"$out/$file.part" &&
    mv "$out/$file.part" "$out/$file"
}

# The matrix shapes of Llama 3.2 1B. Timing a kernel needs only the dimensions of a model.
large_model() {
  mkdir -p "$out/llama-1b-shape"
  cat >"$out/llama-1b-shape/config.json" <<'JSON'
{"model_type": "llama", "hidden_act": "silu", "vocab_size": 128256, "hidden_size": 2048,
 "intermediate_size": 8192, "num_hidden_layers": 16, "num_attention_heads": 32,
 "num_key_value_heads": 8, "head_dim": 64, "max_position_embeddings": 8192, "rms_norm_eps": 1e-5}
JSON
}

throughput() {
  "$build/tensorforge-bench" --model "$model" --device "$device" "$@" | tee "$out/throughput.csv"
}

operations() {
  "$build/tensorforge-generate" --model "$model" --device "$device" --profile --ignore-eos \
    --max-new-tokens "$2" --prompt "$(printf 'The history of computing is a history of memory. %.0s' $(seq "$1"))"
}

# Hardware counters of a few launches of every kernel. Each launch is replayed many times.
counters() {
  command -v ncu >/dev/null || { echo "error: ncu (Nsight Compute) is not installed"; return 1; }
  local name=$1
  shift
  # Reading counters needs root, unless the driver was told otherwise.
  local root=()
  [ "$(id -u)" = 0 ] || root=(sudo -n)
  "${root[@]}" "$(command -v ncu)" --set full --force-overwrite --export "$out/$name" \
    "$build/tensorforge-profile" --device cuda --rounds 1 "$@" || return 1
  # ncu can exit with 0 although it was not allowed to read any counter.
  ncu --import "$out/$name.ncu-rep" --csv --page raw >"$out/$name.csv" &&
    [ "$(wc -l <"$out/$name.csv")" -gt 2 ]
}

export rehearse device architecture out model build
export -f environment build gpu_tests profile large_model throughput operations counters

rounds=15 rows=2048

finish() {
  [ -n "${monitor:-}" ] && kill "$monitor" 2>/dev/null
  echo "== results in $out"
  cat "$out/steps.tsv"
}
trap finish EXIT
if [ $rehearse = 0 ]; then
  nvidia-smi --id=0 --loop=1 --format=csv \
    --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    >>"$out/gpu.csv" 2>&1 &
  monitor=$!
fi

# Without any of these, nothing that follows means anything.
step environment 1 environment
step build 15 build || exit 1
[ $rehearse = 1 ] || step model 5 tools/fetch_model.sh || exit 1
step kernels-correct 10 gpu_tests '*Cuda*-*PretrainedModel' kernels || exit 1
export TENSORFORGE_MODEL_DIR=$model
step model-correct 10 gpu_tests 'CudaBackendTest.PretrainedModel' model || exit 1

if [ $rehearse = 1 ]; then
  step linear 1 profile linear.csv --model "$model" --rounds 1 --max-rows 64
  step attention 1 profile attention.csv --model "$model" --op attention --rounds 1 --rows 1,64
  step large-model 1 large_model
  step linear-large 1 profile linear-large.csv --model "$out/llama-1b-shape" --rounds 1 --rows 1,2 \
    --kernels tiled
  step throughput 1 throughput --prompt-tokens 20 --new-tokens 5 --max-concurrency 2
  step operations 1 operations 1 5
  exit $failed
fi

# The latency tables that decide the research question come first, in case the time runs out.
step linear 8 profile linear.csv --model "$model" --rounds 15
step attention 8 profile attention.csv --model "$model" --op attention --rounds 15
step large-model 1 large_model
# Without the naive kernel, which would take most of the time.
step linear-large 12 profile linear-large.csv --model "$out/llama-1b-shape" --rounds 7 \
  --kernels "tiled_64,tiled_32,tiled_128,dot,cublas"
step throughput 8 throughput --prompt-tokens 512 --new-tokens 128 --token-budget 1024 \
  --max-concurrency 64
step operations 3 operations 50 64
step counters-linear 10 counters counters-linear --model "$model" --rows 1,65,512
step counters-attention 10 counters counters-attention --model "$model" --op attention \
  --rows 1,64,512
exit $failed
