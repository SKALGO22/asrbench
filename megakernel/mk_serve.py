"""Serving workloads: batch > 1 and many concurrent streams (results -> results/<gpu>/megakernel_serve.jsonl).

Every 160 ms each of N live streams delivers one chunk; a "tick" is the GPU work that turns all N chunks into encoder
outputs, so the tick time is the latency the LAST stream sees (and N / tick is throughput). Measured per N:

  nemo-graph-bN      NeMo's full encoder step for N streams, batched, captured in one CUDA Graph (the usual way
                     to serve many streams: one batched launch per tick)
  mk-bB              megakernel, B streams per launch (B rows x 2 frames), ceil(N / B) launches per tick, each launch
                     = pre-encode CUDA Graph (B streams) + one cooperative megakernel launch; every group of B
                     streams has its OWN state (K/V ring, conv cache), so memory traffic is the real one

Also: energy per stream-chunk (NVML counter) at back-to-back ticks, and the real-time capacity (largest N whose p99
tick fits the 160 ms chunk period, and a tighter 20 ms latency budget).

Streams are independent: with --independent every stream also keeps its own ring phase and cache length
(continuous batching of streams that started at different times); otherwise groups share one phase (same work).

  python megakernel/mk_serve.py                               # N = 1 2 4 8 16 32 64, B = 1 2 4
  python megakernel/mk_serve.py --streams 1 4 16 64 128 --batches 1 4 --int8
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mk_runtime as mkr  # noqa: E402
from mk_bench import NemoGraph, PreEncodeGraph  # noqa: E402
from mk_energy import Energy  # noqa: E402
from mk_runtime import (MKState, MegakernelEncoder, capture_constants, nemo_initial, nemo_step,  # noqa: E402
                        random_chunks, stream_geometry)
from mk_test import load  # noqa: E402


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round((len(s) - 1) * q)))]


def summ(v):
    return {"p50": pct(v, 0.5), "p99": pct(v, 0.99), "mean": statistics.fmean(v), "min": min(v)}


def time_ticks(tick, n, en):
    """Wall time per tick (incl. sync), GPU-event time, and board energy over all n ticks."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    wall = []
    torch.cuda.synchronize()
    e0, t0all = (en.mj() if en else 0), time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        starts[i].record()
        tick()
        ends[i].record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1e6)
    dt = time.perf_counter() - t0all
    J = ((en.mj() - e0) / 1e3) if en else float("nan")
    gpu = [starts[i].elapsed_time(ends[i]) * 1e3 for i in range(n)]
    return {"wall_us": summ(wall), "gpu_us": summ(gpu), "joules": J, "seconds": dt, "watts": J / dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eou120m")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4], help="megakernel streams per launch")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--int4", action="store_true")
    ap.add_argument("--independent", action="store_true", help="per-stream ring phase + cache length")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--no-nemo", action="store_true")
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    quant = "int4" if args.int4 else ("int8" if args.int8 else "fp16")
    model = load(args.model, "cuda", args.fp32)
    consts = capture_constants(model)
    geo = stream_geometry(model)
    xs, xlen, drop = random_chunks(model, 41, "cuda", seed=3)
    c0, t0, cl0 = nemo_initial(model, "cuda")
    for x in xs[:40]:
        _, c0, t0, cl0 = nemo_step(model, x, xlen, c0, t0, cl0, drop)
    gpu = torch.cuda.get_device_name(0)
    slug = "".join(ch for ch in gpu.lower().replace("nvidia", "").replace("geforce", "") if ch.isalnum())
    outd = Path(args.out) / slug; outd.mkdir(parents=True, exist_ok=True)
    resf = open(outd / "megakernel_serve.jsonl", "a")
    en = None if args.no_energy else Energy()

    def record(rec):
        rec.update(gpu=gpu, model=args.model, weights=quant, independent=args.independent,
                   ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
        resf.write(json.dumps(rec) + "\n"); resf.flush()

    def report(name, N, r, launches):
        per = 1e3 * r["joules"] / (args.iters * N) if en else float("nan")
        print(f"[srv] N={N:4d} {name:16s} tick p50 {r['wall_us']['p50']:9.0f} us  p99 {r['wall_us']['p99']:9.0f}"
              f"  gpu p50 {r['gpu_us']['p50']:9.0f}  per-stream {r['wall_us']['p50'] / N:7.1f} us"
              f"  {r['watts']:5.0f} W  {per:6.2f} mJ/stream-chunk  ({launches} launches)", flush=True)
        record({"kind": "serve", "impl": name, "N": N, "launches": launches, "mj_per_stream_chunk": per, **r})

    # ------------------------------------------------------------------ NeMo batched CUDA Graph
    if not args.no_nemo:
        for N in args.streams:
            try:
                mel = xs[0].expand(N, -1, -1).contiguous()
                nb = NemoGraph(model, mel, xlen, drop)
                for _ in range(20):
                    nb()
                r = time_ticks(nb, args.iters, en)
                report(f"nemo-graph-b{N}", N, r, 1)
                del nb
            except torch.cuda.OutOfMemoryError:
                print(f"[srv] N={N}: NeMo graph OOM"); break
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ megakernel, B streams per launch
    for B in args.batches:
        try:
            mk = MegakernelEncoder(model, consts, quant=quant, B=B)
        except (RuntimeError, AssertionError) as e:
            print(f"[srv] B={B}: not available ({e})"); continue
        pe = PreEncodeGraph(mk, xlen, drop, geo["feat"], geo["T_in"])
        for N in args.streams:
            G = math.ceil(N / B)
            states = []
            for g in range(G):                                  # every group of B streams has its own state
                st = MKState(mk.nl, "cuda", B=B)
                if args.independent:
                    st.make_independent()
                for b in range(B):
                    st.load_from_nemo(model, c0, t0, cl0, b=b, rotate=(7 * (g * B + b)) % mkr.CACHE)
                st.cache_len = mkr.CACHE
                states.append(st)

            def tick():
                for st in states:
                    mk.state = st
                    pe()
                    mk.layers_step()
            for _ in range(10):
                tick()
            r = time_ticks(tick, args.iters, en)
            report(f"mk-b{B}", N, r, G)
            del states
            torch.cuda.empty_cache()
        del pe, mk
        torch.cuda.empty_cache()
    print("[srv] tick = all N streams' chunks processed (latency of the last stream); real time needs tick < 160 ms")
    resf.close()


if __name__ == "__main__":
    main()
