#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-0}
python megakernel/mk_test.py --fp32            > logs/mk/a6000_v61_fp32.txt 2>&1;     echo "test f2 done $(date +%T)"
python megakernel/mk_test.py --fp32 --flags 10 > logs/mk/a6000_v61_fp32_f10.txt 2>&1; echo "test f10 done $(date +%T)"
python megakernel/mk_bench.py --stages --paced --ablation > logs/mk/a6000_v61_bench.txt 2>&1; echo "f2 bench done $(date +%T)"
python megakernel/mk_bench.py --stages --flags 10 > logs/mk/a6000_v61_bench_f10.txt 2>&1; echo "ALL DONE $(date +%T)"
