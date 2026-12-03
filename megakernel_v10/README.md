# megakernel/ — the 17 Conformer layers of a streaming step in one GPU launch

## Status log

| Version | Change | RTX 6000 Ada result |
| --- | --- | --- |
| v1 | one cooperative launch, 10 grid barriers per layer | correct (FP32 rel.err 6.6e-4, FP16 3.5e-3); layers 2.49 ms, step 2.61 ms vs NeMo CUDA Graph 1.82 ms. Per-stage: attention 95.7 µs/layer = 65% of the time (16 warps, uncoalesced per-lane dot products); other stages 3.3–6.9 µs, matrix stages 260–330 GB/s |
| v2 | attention: one block per (head, query), lanes along head dims (coalesced), warps over keys; single-pass LayerNorm statistics | correct (same errors); layers 1.13 ms, step 1.24 ms vs NeMo CUDA Graph 1.82 ms (1.47×). Attention 95.7 → 14.3 µs/layer. A weight-free stage (S10) still costs 3.6 µs: fixed per-stage cost ≈ half of all time; matrix stages 250–315 GB/s |
| v3 | flags: bit0 = L2 prefetch of the next layer's 12.6 MB at each layer start; bit1 = LN_out fused into the next layer's S1 (9 barriers/layer); attention 4 keys per warp per round, float4 | correct. Ablation (layers): none 1.124 ms, +L2 prefetch 1.202 (worse: issuing ~100k prefetches costs ~9 µs per layer in S1 and the matrix stages did not speed up, so they are not DRAM-bound), +fused LN_out 1.097 (best), both 1.176. Attention 14.3 → 10.2 µs. Approach B on the same GPU: 1.565 ms; NeMo CUDA Graph 1.828 ms |
| v4 | bit2 = register prefetch: before every barrier each warp loads the weight rows it needs in the NEXT stage into registers | RTX A6000 (84 SMs): correct; layers flags0 1.507 ms, +L2pf 1.559, +fused 1.488 (best), +regpf 1.730 (worse), fused+regpf 1.717. Best step ≈1.64 ms vs NeMo CUDA Graph 2.30 ms (1.40x) and B 1.99 ms (1.21x). Default flags back to 2 |
| v4.1 | per-stage phase timers (block 0): input load / compute / barrier | A6000, flags 2, per layer ≈ load 30 µs, compute 50 µs, barrier 9 µs (~1 µs each; grid.sync alone 0.64 µs). Loading 4–16 KB of activations took 3–7 µs and a 4 KB-row GEMV 5 µs: both are serialized round trips (one load in flight at a time), not bandwidth. Register prefetch (flag 4) shortened compute but grew the barrier phase, so the fence in grid.sync waits for the prefetch loads |
| v5 | activation loads: 16-byte, all issued before use; GEMV: up to 4 rows (K=512) or 1 row (K=2048) per warp with every weight load issued before the first FMA; register prefetch retired; 256 threads, 250 registers | A6000: correct (3.3e-4 / 2.8e-3) but layers 1.651 ms vs v4.1's 1.485 (+11%); stage table crashed (fixed in v5.1). Hypothesis to test: the unrolled code is too large for the instruction cache, or fewer independent warps per SM hide less latency |
| v5.1 | kernel instantiated per T (1–4): compile-time loops, fewer registers (T=2: 217), smaller code per kernel | A6000: correct; step 1.332 ms (layers ≈1.18) vs NeMo CUDA Graph 2.297 (1.72x) and B 1.99 (1.50x); paced 1.620 vs 2.576. Per layer 85 → 69 µs vs v4.1: S2/S9 9.2 → 5.1, S7 7.2 → 5.1, S3 9.2 → 7.2; so v5's idea works and its regression came from unrolling for T=4. Attention (13.3 µs) is now the largest stage |
| v6 | split-K attention over up to 4 blocks per (head, query), partials merged in S5's load | A6000: correct; attention 13.3 → 6.1 µs but S5 3.1 → 7.2 µs (merge load 5 µs: serialized L2 reads); net layers 1.187 ms, unchanged |
| v6.1 | merge loads all partials before any math; flag 8 = adjacent rows per warp | A6000: correct (both mappings). Ablation (layers): flags 0 1.134 ms (best), fused LN_out 1.218, adjacent rows 1.237, both 1.294. Fused LN_out now hurts (its second LayerNorm is the unvectorised path) and adjacent rows hurt (strided rows spread the DRAM traffic and keep all 672 warps busy). S5 merge 7.2 → 6.1 µs. Best step ≈ 1.28 ms = 1.79x vs NeMo CUDA Graph. Default flags 0 |
| v6.2 | every load a stage needs is issued up front (epilogue operands, gamma/beta, masks in shared memory); 512-row stages 1 row per warp | A6000: correct; layers 0.953 ms (flags 0) / 0.925 ms (flags 2, best); step ≈1.07 ms = 2.15x vs NeMo CUDA Graph (2.30), 1.86x vs B (1.99); paced 1.36 vs 2.59 ms. Most stages within ~1 µs of the latency-bandwidth model; remaining gaps: attention+merge (~5 µs/layer), S1 (~2 µs). Default flags 2 |
| v7 | persistent mode (flag 16): resident kernel, mailbox in zero-copy host memory; masks synthesised in-kernel from cache_len | A6000: outputs identical to launch mode (max diff 0) but 2.1x slower (b2b 1949 vs 929 µs): after each barrier all 21.5k threads read the mailbox over PCIe. Idle: 107 W (no kernel) vs 122 W (resident). Launch per chunk, zero-copy: b2b 929 µs, paced p50 1065 / p99 1155 µs, SM clock min 1800 MHz. cudnn.benchmark: no effect on pre-encode (146 µs) |
| v7.1 | only thread 0 of block 0 reads the mailbox; it relays {seq, cmd, cache_len} through device memory | A6000 (layers, zero-copy host in/out): launch b2b 937 / paced p50 1088, p99 1160, max 1200 µs; persistent b2b 909 / paced p50 983, p99 1018, max 1018 µs. Paced penalty halves (+16%/+24% → +8%/+12%), p99 -12%, max -15%. Cost: power while waiting 102 W → 142 W. Outputs identical |
| v7.2 | kernel also writes NeMo's attention-input cache (LN_att rows) into a ring, so the state converts back to NeMo exactly; `mk_wer.py`: end-to-end streaming WER, megakernel for all steady chunks, NeMo for the first and a short last chunk (exact hand-over both ways) | A6000, first 200 test-clean utterances (4,634 words): NeMo FP32 streaming WER 4.34%, megakernel 4.34%, 0 transcripts differ; 11,171 of 11,466 chunks ran in the megakernel; encoder output median rel.err 1.6e-4 vs FP32 NeMo |
| v8 | weight-only INT8 (flag 32): per-output-row symmetric scales, 16 weights per 16-byte load, scale applied after the warp reduction; FP16 and INT8 kernels instantiated side by side (T=2: 225 / 236 registers, no spills). Library builds are now atomic (safe while another run uses it) | CPU reference: INT8 vs FP32 NeMo rel.err ≈ 2–3% per chunk (FP16: 1.5e-4); WER decides |
| v9 (Eval 3) | **batch**: B streams per launch (rows = B x 2 frames, up to 8 rows for d=512), each stream with its own K/V ring, conv cache and NeMo input ring; optional per-stream ring phase + cache length (`--independent`: streams that started at different times). **INT4** (flag 256): symmetric group-128 scales with MSE-optimal clipping, 16 weights per 8-byte load. **Low-power persistent wait** (flag 64): every block polls with `__nanosleep(poll_ns)` instead of spinning in grid.sync. **Model dimensions are compile-time macros** (`MK_D`, `MK_DFF`, `MK_NH`, `MK_KS`, `MK_CACHE`, `MK_TMAX`), read from the model, one library per dimension set: runs the 600M `nemotron-speech-streaming-en-0.6b` (d=1024, 24 layers, head dim 128). BatchNorm conv-module norm folded to scale/shift (flag 128) | CPU reference vs NeMo FP32: B=3 batched 2e-6, B=3 independent streams (cache lengths 6/20/20, ring phases 5/16/27) 2e-6, INT4 1.2e-1 (INT8 1.8e-2; group size 32/64/128 makes no difference, clipping 0.15 → 0.12). 600M: FP32 reference 5e-7 vs NeMo (24 layers, head dim 128, no biases), INT8 2.6e-2, **INT4 4.0e-1** (plain round-to-nearest INT4 is likely too lossy for the 600M model; WER decides). NVRTC sm_86 compile: all kernels, d=512 and d=1024, `__launch_bounds__(256, 1)` (no spills for B=1 kernels) |
| v10 | **pre-encode inside the kernel** (`--pre-kernel`): NeMo's causal dw_striding subsampling (conv 1→256 3x3 s2 + ReLU, depthwise + pointwise ×2, Linear 4352→d) runs as 5 extra grid stages before layer 0, reading the raw mel chunk (25 frames × 128) from `x_in`, so the WHOLE encoder step is one launch and the persistent kernel can take mel straight from the host. Separate `_p` kernels (plain kernels keep their registers: T=2 FP16 239 regs, no spills) | CPU replica of the exact stage/index math vs NeMo FP32: 1.5e-5 (B=1), 2.7e-5 (B=2); synthetic streaming transcripts identical (2/2); NVRTC sm_86 compile, all kernels |

v1 (this folder) runs all 17 layers of `parakeet_realtime_eou_120m` for one 160 ms chunk in **one cooperative
launch**: 142 thread blocks (one per SM on an L40S) stay alive for the whole chunk and hand work to each other through
grid-wide barriers instead of kernel boundaries. Pre-encode (subsampling) stays in NeMo, captured in a CUDA Graph.

## Eval 3 experiments (v9)

| Script | Question it answers |
| --- | --- |
| `mk_vendor.py` | TensorRT (native, and ONNX Runtime's TRT EP) and ONNX Runtime CUDA EP vs NeMo CUDA Graph vs megakernel: same GPU, same streaming step, parity vs FP32 |
| `mk_energy.py` | energy per chunk (NVML board counter) and idle power: launch-per-chunk vs persistent (spin) vs persistent low-power wait at several poll intervals; paced (160 ms) and back-to-back |
| `mk_serve.py` | N concurrent streams (1…64): NeMo batched CUDA Graph vs megakernel with B streams per launch; tick latency, per-stream cost, mJ per stream-chunk, real-time capacity |
| `mk_bench.py --int4` / `mk_wer.py --int4` | INT4 vs INT8 vs FP16: latency, per-stage bandwidth, WER |
| `--model nemotron600m` (all scripts) | does it generalise to the 600M model (4.6x the weights: bandwidth-bound instead of latency-bound)? |
| `--pre-kernel` (mk_test, mk_bench, mk_persist, mk_energy, mk_wer; `mk-*-pre` in mk_vendor) | v10: is the step faster with pre-encode in the kernel, and does a fully persistent step work? |
| `run_eval3.sh <phase>` | runs everything in order: `smoke vendor energy serve int4 m600 pre` (L40S / RTX 6000 Ada: `cluster`) |

## What is verified

* `reference_layers()` (the exact stage algorithm of `csrc/mk.cu`, written in PyTorch) matches NeMo's own streaming
  step to **rel. err 3e-7** in FP32 over 30+ chunks, also from an almost empty cache (masks per cache length), and the
  caches match too. This validates weight packing, the projected-K/V ring, the relative-position index table taken
  from NeMo's `rel_shift`, the masks, the conv cache, and the pre-encode path.
* With FP16 weights (what the kernel streams) the same algorithm is within **rel. err ~1.5e-4** of FP32 NeMo.
* `csrc/mk.cu` device code compiles for sm_86 and sm_89 (NVRTC). **The kernel has not run on a GPU yet**: run
  `mk_test.py` first.

## Files

| File | Purpose |
| --- | --- |
| `csrc/mk.cu` | the megakernel + a tiny C API (`mk_launch`, occupancy query) used through ctypes |
| `mk_runtime.py` | build (nvcc), weight packing, constants captured from NeMo, device state, PyTorch reference, `MegakernelEncoder` |
| `mk_test.py` | parity vs NeMo (whole encoder, or the first N layers for debugging) |
| `mk_bench.py` | latency (layers only, full step, NeMo CUDA Graph baseline), per-stage breakdown, grid sweep, paced mode |
| `mk_persist.py` | persistent vs launch-per-chunk latency and power |
| `mk_wer.py` | end-to-end streaming WER on LibriSpeech, NeMo vs megakernel |
| `mk_vendor.py`, `mk_energy.py`, `mk_serve.py`, `run_eval3.sh` | Eval 3 (see above) |

## Commands (on a GPU node, from the repo root)

```bash
source venv/bin/activate
export PATH=~/cuda126/bin:$PATH            # the nvcc you installed with micromamba
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1
python megakernel/mk_test.py --reference     # sanity: PyTorch reference on GPU, no kernel
python megakernel/mk_test.py --fp32          # kernel vs FP32 NeMo, tolerance 1e-3 (expect ~1e-4)
python megakernel/mk_test.py                 # kernel vs FP16 NeMo, tolerance 2e-2 (expect ~7e-3, NeMo's own FP16 error)
python megakernel/mk_test.py --fp32 --layers 1   # if the full run fails: find the first diverging layer
python megakernel/mk_bench.py --stages --paced   # latency, per-stage breakdown, real-time mode
python megakernel/mk_bench.py --sweep            # threads x blocks-per-SM
python megakernel/mk_bench.py --ablation         # flag combinations
python megakernel/mk_persist.py                  # persistent vs launch-per-chunk: latency, paced, power, clocks
python megakernel/mk_bench.py --cudnn-bench      # pre-encode / NeMo baseline with cudnn.benchmark
python megakernel/mk_wer.py --data data/LibriSpeech/test-clean --n 200   # streaming WER: NeMo vs megakernel
python megakernel/mk_test.py --fp32 --int8 ; python megakernel/mk_bench.py --stages --int8 ; python megakernel/mk_wer.py --int8 --n 200
```

The library is rebuilt automatically when `csrc/mk.cu` changes (`build/libmk.so`). Override the target with
`MK_ARCH="-gencode=arch=compute_89,code=sm_89"` and the compiler with `NVCC=...`.

## Design (v1)

Per layer, 10 stages separated by `grid.sync()` (170 per chunk):

| Stage | Work | Weights |
| --- | --- | --- |
| S1 | LayerNorm + FFN1 up (512→2048) + SiLU | 2 MB |
| S2 | FFN1 down (2048→512), residual += ½·out | 2 MB |
| S3 | LayerNorm + fused Q·K·V (512→1536) | 1.5 MB |
| S4 | attention: one warp per (head, query) over 70 cached + 2 new keys, rel-pos term from a precomputed table | – |
| S5 | output projection, residual += out, commit new K/V into the ring | 0.5 MB |
| S6 | LayerNorm + PW1 rows c, c+512 + GLU + causal depthwise conv (warp owns channel c and its cache) | 1 MB |
| S7 | LayerNorm + SiLU + PW2, residual += out | 0.5 MB |
| S8–S9 | FFN2 like S1–S2 | 4 MB |
| S10 | final LayerNorm → next layer's residual (ping-pong buffer) | – |

* Every block recomputes LayerNorm statistics itself (cheap) so no extra barrier is needed.
* Matrix rows are spread over all warps of the grid; each warp streams its rows with 16-byte loads and reuses each
  weight for all T = 2 frames; FP32 accumulation.
* Attention caches **projected** K/V (experiment A, exact) in a ring of 70 slots; `linear_pos(pos_emb)` is precomputed
  per layer; NeMo's `rel_shift` is reproduced with an index table built by running NeMo's own function.
* State (K/V ring, conv cache, ring head) lives on the GPU; the host only launches.

## Roadmap and the experiments that go with each step

| Step | Change | Experiment / question |
| --- | --- | --- |
| v1 | one launch, `grid.sync` per stage | parity; per-stage time and GB/s (done: attention dominated) |
| v2 | block-parallel attention, single-pass LayerNorm | done: fixed per-stage cost and sub-peak bandwidth dominate |
| v3 | L2 prefetch of next layer + fused LN_out + faster attention | done: stages are latency-chain bound, not bandwidth bound |
| v4 | register prefetch of the next stage's rows | done: no (fence waits for it) |
| v5 | one-round-trip loads inside each stage | done: correct but slower (layers 1.651 vs 1.485 ms) |
| v5.1 | one kernel per T (compile-time loops) | done: 1.72x vs NeMo CUDA Graph on A6000 |
| v6 | split-K attention merged into S5's load | done: attention fixed, merge too slow |
| v6.1 | one-round-trip merge + adjacent-row option | done: flags 0 best; adjacent rows and fused LN_out refuted on A6000 |
| v6.2 | all loads of a stage issued up front | done: layers 0.925 ms, 2.15x vs NeMo CUDA Graph |
| v7 | persistent kernel + zero-copy mailbox | done: correct, but PCIe mailbox reads by every thread made it 2x slower |
| v7.1 | single-thread mailbox relay | done: paced p99 -12%, +40 W while waiting |
| v7.2 | exact hand-back to NeMo + end-to-end WER | done: identical WER on 200 utterances |
| v8 | weight-only INT8 (this folder) | latency with half the bytes; WER cost |
| v2 | fewer barriers: fuse S10 into the next S1, S5's commit into S6, LN stats reuse | latency vs number of barriers (170 → ~120) |
| v3 | counters instead of `grid.sync`: a warp waits only for the rows it needs (e.g. S2 rows wait for S1) | barrier cost vs dependency-wait cost |
| v4 | prefetch next stage's weights into shared memory with `cp.async` during the barrier | achieved bandwidth per stage |
| v5 | persistent: stay resident between chunks, mailbox in pinned memory | paced p99, host CPU time, idle power |
| v6 | INT8 / INT4 weights pinned in L2 (`cudaAccessPolicyWindow`) | latency vs bytes; WER |
| — | grid size sweep (blocks per SM, threads per block) | occupancy vs per-warp memory parallelism |

## Known limits of v1

* d_model 512, d_ff 2048, 8 heads, conv kernel 9, attention cache 70, T ≤ 4 frames per chunk (the 120M model).
* Steady-shape chunks only (all chunks after the first). Masks are captured for every cache length that steady
  chunks produce; the first chunk of an utterance and a short last chunk should run through NeMo eager (planned for
  the WER integration, like `05_wer.py`'s CUDA-Graph runner).
* Batch 1.
