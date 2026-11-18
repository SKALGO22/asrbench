#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-1}
python megakernel/mk_test.py --fp32        > logs/mk/a6000_v8_fp32.txt 2>&1;  echo "fp16 test done $(date +%T)"
python megakernel/mk_test.py --fp32 --int8 > logs/mk/a6000_v8_int8.txt 2>&1;  echo "int8 test done $(date +%T)"
python megakernel/mk_bench.py --stages        > logs/mk/a6000_v8_bench_fp16.txt 2>&1; echo "fp16 bench done $(date +%T)"
python megakernel/mk_bench.py --stages --int8 > logs/mk/a6000_v8_bench_int8.txt 2>&1; echo "int8 bench done $(date +%T)"
python megakernel/mk_wer.py --data data/LibriSpeech/test-clean --n 200 --int8 > logs/mk/a6000_v8_wer200_int8.txt 2>&1; echo "ALL DONE $(date +%T)"
