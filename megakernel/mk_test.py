"""Parity: megakernel (or the PyTorch reference of the same algorithm) vs NeMo's own cache-aware streaming step.

Procedure: run NeMo for --warm chunks (fills caches), hand the caches over to the megakernel state, then feed the
next --steps chunks to both and compare encoder outputs chunk by chunk (and caches at the end).

  GPU, kernel:      python megakernel/mk_test.py
  GPU, reference:   python megakernel/mk_test.py --reference
  CPU, reference:   python megakernel/mk_test.py --device cpu --reference --fp32
  first L layers:   python megakernel/mk_test.py --layers 1        (debug: compares after layer L via a hook)
  batch of streams: python megakernel/mk_test.py --batch 4          (B streams in one launch vs NeMo batched step)
  INT4 weights:     python megakernel/mk_test.py --int4
  600M model:       python megakernel/mk_test.py --model nemotron600m
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mk_runtime as mkr  # noqa: E402
from mk_runtime import (MegakernelEncoder, capture_constants, nemo_initial, nemo_step,  # noqa: E402
                        random_chunks)

MODELS = {"eou120m": "nvidia/parakeet_realtime_eou_120m-v1",
          "nemotron600m": "nvidia/nemotron-speech-streaming-en-0.6b"}


def load(name, device, fp32):
    import logging
    import nemo.collections.asr as nemo_asr
    from nemo.utils import logging as nl
    nl.setLevel(logging.ERROR)
    full = MODELS.get(name, name)
    m = nemo_asr.models.ASRModel.from_pretrained(full, map_location=device)
    m.eval()
    if not fp32:
        m.encoder.half()
    try:
        m.encoder.set_default_att_context_size([70, 1])
    except Exception as e:                                   # noqa: BLE001
        print(f"[mk] WARNING: set_default_att_context_size([70, 1]) failed: {e}")
    print(f"[mk] model {full}: {len(m.encoder.layers)} layers, d_model {m.encoder.d_model}, "
          f"att_context {getattr(m.encoder, 'att_context_size', '?')}, conv norm {m.encoder.layers[0].conv.norm_type}")
    return m


def rel(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return ((a - b).norm() / (b.norm() + 1e-12)).item(), (a - b).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eou120m")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true", help="FP32 NeMo model (kernel still streams FP16 weights)")
    ap.add_argument("--reference", action="store_true", help="run the PyTorch reference instead of the CUDA kernel")
    ap.add_argument("--warm", type=int, default=40)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--layers", type=int, default=0, help="only the first N layers (debug); 0 = all")
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--flags", type=int, default=2, help="bit0 L2 prefetch, bit1 fused LN_out, bit3 adjacent rows (default 2)")
    ap.add_argument("--int8", action="store_true", help="weight-only INT8 (per-row scales)")
    ap.add_argument("--int4", action="store_true", help="weight-only INT4 (group-128 scales)")
    ap.add_argument("--batch", type=int, default=1, help="B synchronized streams in one launch")
    ap.add_argument("--pre-kernel", action="store_true", help="v10: pre-encode (subsampling) inside the megakernel")
    ap.add_argument("--independent", action="store_true",
                    help="with --batch: streams at different points (own ring phase + cache length), each checked "
                         "against its own NeMo B=1 run")
    ap.add_argument("--tol", type=float, default=0.0, help="max allowed relative error (default: 2e-2 FP16, 1e-3 FP32)")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = args.device
    quant = "int4" if args.int4 else ("int8" if args.int8 else "fp16")
    B = args.batch
    model = load(args.model, dev, args.fp32)
    t0 = time.time()
    consts = capture_constants(model)
    print(f"[mk] constants: T={consts['T']} NK={consts['NK']} npos={consts['npos']} "
          f"masks for cache lengths {sorted(consts['masks'])[:3]}...{sorted(consts['masks'])[-2:]} ({time.time()-t0:.1f}s)")
    mk = MegakernelEncoder(model, consts, threads=args.threads, blocks=args.blocks or None,
                           use_kernel=not args.reference, device=dev, flags=args.flags,
                           quant=quant, B=args.batch, pre_kernel=args.pre_kernel)
    if args.layers:
        mk.nl = args.layers
        mk.layers = mk.layers[:args.layers]
        if mk.use_kernel:
            mk.params = mk.params[:args.layers * len(mk.layers[0])].contiguous()
    print(f"[mk] mode: {'reference (PyTorch)' if args.reference else f'CUDA kernel, grid {mk.blocks} x {mk.threads}'}"
          f", layers {mk.nl}, flags {args.flags}, weights {quant.upper()}, streams B={B} (rows {mk.TT})"
          f", pre-encode {'IN KERNEL' if args.pre_kernel else 'NeMo'}")

    if args.independent:
        return independent_test(args, model, mk, dev, B)
    xs, xlen, drop = random_chunks(model, args.warm + args.steps, dev, seed=7, batch=B)
    c, t, cl = nemo_initial(model, dev, batch_size=B)
    for x in xs[:args.warm]:
        _, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
    mk.state.load_from_nemo(model, c, t, cl)
    # quantized kernel: the pass/fail check is kernel vs the PyTorch reference with the SAME quantized weights
    # (validates the kernel); the error vs NeMo is the quantization error itself (reported, judged by WER)
    mref = None
    if quant != "fp16" and not args.reference and not args.layers:
        mref = MegakernelEncoder(model, consts, use_kernel=False, device=dev, quant=quant, B=B, pre_kernel=args.pre_kernel)
        mref.state.load_from_nemo(model, c, t, cl)
    worst_k = 0.0

    # debug: capture NeMo's output after layer N
    cap = {}
    hook = None
    if args.layers:
        def fwd_hook(mod, inp, out):
            cap["x"] = (out[0] if isinstance(out, tuple) else out).detach()
        hook = model.encoder.layers[args.layers - 1].register_forward_hook(fwd_hook)

    worst = 0.0
    for i, x in enumerate(xs[args.warm:]):
        ref, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
        if args.layers:
            xin = mk.pre_encode(x, xlen, drop)
            out = mk.layers_step(xin).clone()
            r, mx = rel(out, cap["x"].reshape(-1, cap["x"].shape[-1]))
        else:
            out = mk.step(x, xlen, drop)
            if dev == "cuda":
                torch.cuda.synchronize()
            r, mx = rel(out, ref)
            if B > 1:                                                     # also the worst single stream
                r = max(rel(out[b], ref[b])[0] for b in range(B))
            if mref is not None:
                rk = rel(out, mref.step(x, xlen, drop))[0]
                worst_k = max(worst_k, rk)
        worst = max(worst, r)
        if i < 3 or i == args.steps - 1:
            extra = f"  | kernel vs same-weights reference {rk:.2e}" if mref is not None else ""
            print(f"  chunk {i:2d}: rel.err {r:.2e}  max.abs {mx:.2e}{extra}")
    if hook:
        hook.remove()
    # caches after the run: compare conv cache directly, attention cache via projected K
    if not args.layers:
      with torch.inference_mode():
        bl = B - 1                                                         # check the last stream's caches
        conv_r = rel(mk.state.conv_all[bl], t[:, bl].float())[0]
        head = int(mk.state.head[0].item())
        order = [(head + j) % mkr.CACHE for j in range(mkr.CACHE)]
        a0 = model.encoder.layers[0].self_attn
        k_ref = a0.linear_k(c[0, bl]).float()
        k_r = rel(mk.state.kv_all[bl, 0, 0][order], k_ref)[0]
      print(f"  caches after {args.steps} chunks: conv rel.err {conv_r:.2e}, layer-0 K rel.err {k_r:.2e}")
    if mref is not None:
        tol = args.tol or 2e-2
        ok = worst_k <= tol
        print(f"[mk] {quant.upper()}: error vs NeMo (quantization) {worst:.2e}; kernel vs same-weights reference "
              f"{worst_k:.2e} (tolerance {tol:.0e}) -> {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    tol = args.tol or {"int4": 1.5e-1, "int8": 5e-2}.get(quant, 1e-3 if args.fp32 else 2e-2)
    ok = worst <= tol
    print(f"[mk] worst rel.err {worst:.2e} (tolerance {tol:.0e}) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def independent_test(args, model, mk, dev, B):
    """Stream b is warmed for a different number of chunks (so cache lengths differ while short) and stored at a
    different ring phase; one launch advances all of them; each is compared with its own NeMo B=1 run."""
    mk.state.make_independent()
    warms = [(3 + 7 * b * b) % (args.warm + 1) for b in range(B)]            # e.g. 3, 10, 31, ...
    streams = []
    for b in range(B):
        xs, xlen, drop = random_chunks(model, warms[b] + args.steps, dev, seed=100 + b)
        c, t, cl = nemo_initial(model, dev)
        for x in xs[:warms[b]]:
            _, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
        mk.state.load_from_nemo(model, c, t, cl, b=b, rotate=11 * b + 5)
        streams.append({"xs": xs[warms[b]:], "c": c, "t": t, "cl": cl})
    print(f"[mk] independent streams: warm chunks {warms}, cache lengths "
          f"{mk.state.cache_lens.tolist()}, ring heads {mk.state.heads.tolist()}")
    worst = 0.0
    for i in range(args.steps):
        mel = torch.cat([st["xs"][i] for st in streams], 0)
        out = mk.step(mel, xlen.expand(B).contiguous(), drop)
        if dev == "cuda":
            torch.cuda.synchronize()
        errs = []
        for b, st in enumerate(streams):
            ref, st["c"], st["t"], st["cl"] = nemo_step(model, st["xs"][i], xlen, st["c"], st["t"], st["cl"], drop)
            errs.append(rel(out[b], ref[0])[0])
        worst = max(worst, max(errs))
        if i < 3 or i == args.steps - 1:
            print(f"  chunk {i:2d}: per-stream rel.err " + " ".join(f"{e:.1e}" for e in errs))
    tol = args.tol or {"int4": 1.5e-1, "int8": 5e-2}.get(mk.quant, 1e-3 if args.fp32 else 2e-2)
    ok = worst <= tol
    print(f"[mk] independent streams: worst rel.err {worst:.2e} (tolerance {tol:.0e}) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
