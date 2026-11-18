#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-0}
python megakernel/mk_test.py --fp32 > logs/mk/a6000_v41_test.txt 2>&1;             echo "test done $(date +%T)"
python megakernel/mk_bench.py --stages --flags 2 > logs/mk/a6000_v41_f2.txt 2>&1;  echo "f2 done $(date +%T)"
python megakernel/mk_bench.py --stages --flags 6 > logs/mk/a6000_v41_f6.txt 2>&1;  echo "f6 done $(date +%T)"
nvcc -O3 -std=c++17 -arch=sm_86 micro/persistent_microbench.cu -o micro/pmb && ./micro/pmb 2000 > logs/mk/a6000_pmb.txt 2>&1; echo "pmb done $(date +%T)"
python scripts/01_micro.py --out results_a6000 > logs/mk/a6000_micro.txt 2>&1;     echo "ALL DONE $(date +%T)"
