#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-3}
echo "start $(date +%T)"
python megakernel/mk_bench.py --stages --paced --ablation > logs/mk/a6000_bench.txt 2>&1; echo "bench done $(date +%T)"
python scripts/02_latency.py --models eou120m --precisions fp16 --impls cudagraph --patches none B \
  --iters 300 --paced-iters 0 --parity-steps 0 --out results_a6000 > logs/mk/a6000_B.txt 2>&1; echo "B done $(date +%T)"
echo "ALL DONE $(date +%T)"
