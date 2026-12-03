#!/usr/bin/env bash
# Eval 3 experiment runner. Run from the asrbench repo root, in the background:
#   GPU=0 nohup bash megakernel/run_eval3.sh smoke  > logs/eval3/smoke.log  2>&1 &
# Phases (in the recommended order): smoke vendor energy serve int4 m600 | all     (L40S / RTX 6000 Ada: cluster)
# Optional env: GPU (index, PCI order), OUT (results dir), WER_N (utterances, 0 = all), ARCH (sm_86 / sm_89)
set -u
PHASE=${1:-all}
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # CUDA index == NVML index (energy is read through NVML)
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-$PWD/.hf} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=${NVCC:-$(command -v nvcc || echo /usr/bin/nvcc)}
ARCH=${ARCH:-sm_86}
export MK_ARCH=${MK_ARCH:-"-gencode=arch=compute_${ARCH#sm_},code=${ARCH}"}
OUT=${OUT:-results_eval3}
WER_N=${WER_N:-0}
mkdir -p "$OUT" logs/eval3
# TensorRT libraries for ONNX Runtime's TensorRT execution provider
TRT_LIBS=$(python -c "import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))" 2>/dev/null || true)
[ -n "$TRT_LIBS" ] && export LD_LIBRARY_PATH="$TRT_LIBS:${LD_LIBRARY_PATH:-}"
M600=nemotron600m
say() { echo; echo "=================== $(date '+%H:%M:%S') $*"; }
run() { say "$*"; "$@" || echo "!!!! FAILED (exit $?): $*"; }

smoke() {   # ~10 min (first call compiles the kernel library: several minutes)
  run python megakernel/mk_test.py
  run python megakernel/mk_test.py --batch 2
  run python megakernel/mk_test.py --batch 4
  run python megakernel/mk_test.py --batch 4 --independent
  run python megakernel/mk_test.py --int8
  run python megakernel/mk_test.py --int4
  run python megakernel/mk_test.py --batch 4 --int4
  run python megakernel/mk_bench.py --iters 300 --out "$OUT"     # v9 B=1 latency must match v8 (~0.93 ms layers)
}
vendor() {  # ~20-40 min (TensorRT engine builds)
  run python megakernel/mk_vendor.py --out "$OUT"
}
energy() {  # ~15 min
  run python megakernel/mk_energy.py --out "$OUT"
  run python megakernel/mk_energy.py --int8 --polls 1000 20000 --no-step --out "$OUT"
}
serve() {   # ~20 min
  run python megakernel/mk_serve.py --out "$OUT"
  run python megakernel/mk_serve.py --independent --no-nemo --streams 4 16 64 --batches 4 --out "$OUT"
  run python megakernel/mk_serve.py --int8 --no-nemo --streams 1 4 16 64 --batches 1 4 --out "$OUT"
}
int4() {    # ~30-60 min (WER on all of test-clean)
  run python megakernel/mk_bench.py --int4 --stages --no-baseline --out "$OUT"
  run python megakernel/mk_bench.py --int8 --stages --no-baseline --out "$OUT"
  run python megakernel/mk_bench.py --stages --out "$OUT"
  run python megakernel/mk_wer.py --int4 --n "$WER_N" --out "$OUT"
  run python megakernel/mk_wer.py --int4 --n "$WER_N" --data data/LibriSpeech/test-other --out "$OUT"
}
m600() {    # ~1-2 h
  run python megakernel/mk_test.py --model $M600
  run python megakernel/mk_test.py --model $M600 --int8
  run python megakernel/mk_test.py --model $M600 --int4
  run python megakernel/mk_test.py --model $M600 --batch 2
  for q in "" --int8 --int4; do
    run python megakernel/mk_bench.py --model $M600 $q --stages --paced --out "$OUT"
  done
  run python megakernel/mk_vendor.py --model $M600 --variants nemo-graph mk-fp16 mk-int8 mk-int4 ort-cuda-fp16 trt-fp16 trt-fp16-graph --out "$OUT"
  run python megakernel/mk_serve.py --model $M600 --batches 1 2 --streams 1 2 4 8 16 32 --out "$OUT"
  run python megakernel/mk_energy.py --model $M600 --polls 1000 20000 --out "$OUT"
  for q in "" --int8 --int4; do
    run python megakernel/mk_wer.py --model $M600 $q --n "${WER_N_600:-500}" --out "$OUT"
  done
}

cluster() { # L40S / RTX 6000 Ada (ARCH=sm_89): the L2-fit question + headline comparisons, ~1.5 h
  run python megakernel/mk_test.py
  run python megakernel/mk_test.py --int4
  run python megakernel/mk_test.py --model $M600
  for m in eou120m $M600; do
    for q in "" --int8 --int4; do
      run python megakernel/mk_bench.py --model $m $q --stages --paced --out "$OUT"
    done
  done
  run python megakernel/mk_vendor.py --variants nemo-graph mk-fp16 mk-int8 mk-int4 ort-cuda-fp16 trt-fp16 trt-fp16-graph --out "$OUT"
  run python megakernel/mk_serve.py --streams 1 4 16 64 --batches 1 4 --out "$OUT"
  run python megakernel/mk_energy.py --polls 1000 20000 --out "$OUT"
}

say "phase $PHASE on GPU $CUDA_VISIBLE_DEVICES: $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader -i $CUDA_VISIBLE_DEVICES)"
case $PHASE in
  all) smoke; vendor; energy; serve; int4; m600 ;;
  *) $PHASE ;;
esac
say "phase $PHASE done"
