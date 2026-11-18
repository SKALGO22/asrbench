#!/usr/bin/env bash
cd ~/skimo2022/asr/asrbench && source .venv/bin/activate
export HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export NVCC=/usr/bin/nvcc MK_ARCH="-gencode=arch=compute_86,code=sm_86" CUDA_VISIBLE_DEVICES=${GPU:-0}
python megakernel/mk_test.py --fp32 > logs/mk/a6000_v72_fp32.txt 2>&1;                                  echo "test done $(date +%T)"
python megakernel/mk_wer.py --data data/LibriSpeech/test-clean --n 200 > logs/mk/a6000_v72_wer200.txt 2>&1; echo "wer200 done $(date +%T)"
python megakernel/mk_wer.py --data data/LibriSpeech/test-clean --n 0   > logs/mk/a6000_v72_werall.txt 2>&1; echo "ALL DONE $(date +%T)"
