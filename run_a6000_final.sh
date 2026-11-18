#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-1}
python scripts/02_latency.py --models eou120m --precisions fp16 --impls eager cudagraph compile-reduce-overhead \
  --patches none B --batches 1 --iters 300 --paced-iters 150 --paced-impls eager cudagraph compile-reduce-overhead \
  --parity-steps 0 --out results_a6000_final > logs/mk/final_baselines.txt 2>&1;         echo "baselines done $(date +%T)"
python megakernel/mk_bench.py --paced        > logs/mk/final_mk_fp16.txt 2>&1;          echo "mk fp16 done $(date +%T)"
python megakernel/mk_bench.py --paced --int8 > logs/mk/final_mk_int8.txt 2>&1;          echo "mk int8 done $(date +%T)"
timeout 900 python megakernel/mk_persist.py        > logs/mk/final_persist_fp16.txt 2>&1; echo "persist fp16 done $(date +%T)"
timeout 900 python megakernel/mk_persist.py --int8 > logs/mk/final_persist_int8.txt 2>&1; echo "ALL DONE $(date +%T)"
