"""Energy per chunk and the residency / power / latency trade-off (results -> results/<gpu>/megakernel_energy.jsonl).

Energy comes from the NVML total-energy counter (mJ, whole board), read at the start and end of each window, so it
includes everything the GPU spends: compute, waiting, and idle between chunks. Every mode is measured
  idle     : nothing being processed for --idle-s seconds (kernel resident or not)        -> watts
  paced    : one chunk every 160 ms (real time), --paced chunks                             -> latency, watts, mJ/chunk
  b2b      : chunks back to back, --iters chunks                                            -> latency, watts, mJ/chunk
"mJ/chunk above idle" subtracts the no-kernel idle power: the energy that processing (or residency) itself costs.

Modes (layers only, zero-copy host input/output, the same as mk_persist.py):
  launch            one cooperative launch + stream sync per chunk (non-persistent)
  persist-spin      resident kernel; waiting blocks spin in grid.sync (lowest wake-up latency)
  persist-sleep-N   resident kernel; every block polls with __nanosleep(N ns) between polls (flag bit6)
Full encoder step (pre-encode included), for context:
  nemo-graph        NeMo's whole step in one CUDA Graph (baseline)
  mk-step           pre-encode CUDA Graph + megakernel launch

  python megakernel/mk_energy.py                         # FP16, default poll sweep
  python megakernel/mk_energy.py --int8 --polls 0 2000   # fewer modes
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mk_runtime as mkr  # noqa: E402
from mk_bench import NemoGraph, PreEncodeGraph  # noqa: E402
from mk_persist import NvmlSampler, summ  # noqa: E402
from mk_runtime import (HostBuffer, MegakernelEncoder, capture_constants, check, lib, make_stream,  # noqa: E402
                        nemo_initial, nemo_step, random_chunks, stream_geometry)
from mk_test import load  # noqa: E402


class Energy:
    """NVML board energy counter (mJ)."""

    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(int(vis) if vis.isdigit() else 0)

    def mj(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)


def paced_loop(step, X, n, paced_ms):
    lat = []
    nxt = time.perf_counter()
    for i in range(n):
        if paced_ms:
            now = time.perf_counter()
            if nxt > now:
                time.sleep(nxt - now)
            nxt += paced_ms / 1e3
        t0 = time.perf_counter()
        step(X[i % len(X)])
        lat.append((time.perf_counter() - t0) * 1e6)
    return lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eou120m")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--flags", type=int, default=2)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--pre-kernel", action="store_true", help="v10: pre-encode in the kernel (host sends the mel chunk)")
    ap.add_argument("--int4", action="store_true")
    ap.add_argument("--polls", type=int, nargs="+", default=[200, 1000, 5000, 20000, 100000],
                    help="nanosleep values (ns) for the low-power persistent wait")
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--paced", type=int, default=120, help="chunks at one per 160 ms (~19 s)")
    ap.add_argument("--iters", type=int, default=3000, help="back-to-back chunks")
    ap.add_argument("--no-step", action="store_true", help="skip the full-step NeMo/megakernel comparison")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    quant = "int4" if args.int4 else ("int8" if args.int8 else "fp16")
    model = load(args.model, "cuda", args.fp32)
    consts = capture_constants(model)
    mels, xlen, drop = random_chunks(model, 70, "cuda", seed=5)
    mk = MegakernelEncoder(model, consts, flags=args.flags, quant=quant, pre_kernel=args.pre_kernel)
    c, t, cl = nemo_initial(model, "cuda")
    for x in mels[:40]:
        _, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
    mk.state.load_from_nemo(model, c, t, cl)
    if args.pre_kernel:      # the host input is the raw mel chunk; the kernel does the subsampling itself
        X = [mk.mel_input(x).cpu().numpy().astype(np.float32).copy() for x in mels[40:70]]
    else:
        X = [mk.pre_encode(x, xlen, drop).cpu().numpy().astype(np.float32).copy() for x in mels[40:70]]
    torch.cuda.synchronize()

    L = lib()
    L.mk_post.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.mk_wait.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
    n = mk.x_in.numel()                                  # host input floats (pre-encoded rows, or the mel chunk)
    hy_n = mk.TT * mk.D
    hx, hy, mb = HostBuffer(n), HostBuffer(hy_n), HostBuffer(4, ctypes.c_int)
    stream = make_stream()
    gpu = torch.cuda.get_device_name(0)
    slug = "".join(ch for ch in gpu.lower().replace("nvidia", "").replace("geforce", "") if ch.isalnum())
    outd = Path(args.out) / slug; outd.mkdir(parents=True, exist_ok=True)
    resf = open(outd / "megakernel_energy.jsonl", "a")
    en, nvs = Energy(), NvmlSampler()

    def record(rec):
        rec.update(gpu=gpu, model=args.model, weights=quant, flags=args.flags, pre_kernel=args.pre_kernel, ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
        resf.write(json.dumps(rec) + "\n"); resf.flush()

    def launch_step(x):
        np.copyto(hx.arr, x.ravel())
        mk.launch_raw(hx.dptr, hy.dptr, stream, flags=args.flags, cache_len=mkr.CACHE)
        check(L.mk_stream_sync(stream), "stream sync")

    seq = [0]

    def persist_step(x):
        seq[0] += 1
        L.mk_post(hx.hptr, x.ctypes.data, n, mb.hptr, seq[0], mkr.CACHE, 1)
        if L.mk_wait(mb.hptr, seq[0], 20_000_000_000) != 0:
            raise TimeoutError("persistent kernel did not answer")

    def persist_start(poll_ns):
        mb.arr[:] = 0; seq[0] = 0
        fl = args.flags | mkr.FLAG_PERSIST | (mkr.FLAG_SLEEPY if poll_ns > 0 else 0)
        mk.launch_raw(hx.dptr, hy.dptr, stream, flags=fl, mbox_ptr=mb.dptr, poll_ns=poll_ns)
        persist_step(X[0])                                   # first command proves it is alive

    def persist_stop():
        seq[0] += 1
        L.mk_post(hx.hptr, None, 0, mb.hptr, seq[0], mkr.CACHE, 2)
        check(L.mk_stream_sync(stream), "persistent exit")

    def window(fn):
        """Run fn() and return (result, seconds, joules, sampler stats)."""
        torch.cuda.current_stream().synchronize()
        e0, t0 = en.mj(), time.perf_counter()
        with nvs:
            r = fn()
        torch.cuda.current_stream().synchronize()
        dt, e1 = time.perf_counter() - t0, en.mj()
        return r, dt, (e1 - e0) / 1e3, nvs.stats()

    # ---------------------------------------------------------------- idle: nothing resident
    _, dt, J, st = window(lambda: time.sleep(args.idle_s))
    p_idle = J / dt
    print(f"[en] idle, no kernel            {p_idle:6.1f} W   SM {st.get('sm_clock_mhz_mean', 0):5.0f} MHz")
    record({"kind": "idle", "mode": "no-kernel", "watts": p_idle, "nvml": st})

    def measure(mode, step, start=None, stop=None):
        if start:
            start()
        # idle while resident (only meaningful for persistent modes)
        if start:
            _, dt, J, st = window(lambda: time.sleep(args.idle_s))
            w_idle = J / dt
            print(f"[en] idle, {mode:20s} {w_idle:6.1f} W   SM {st.get('sm_clock_mhz_mean', 0):5.0f} MHz  "
                  f"(+{w_idle - p_idle:.1f} W over no kernel)")
            record({"kind": "idle", "mode": mode, "watts": w_idle, "over_idle_w": w_idle - p_idle, "nvml": st})
        for x in X[:10]:
            step(x)
        lat, dt, J, st = window(lambda: paced_loop(step, X, args.paced, 160))
        s = summ(lat)
        rec_p = {"latency_us": s, "seconds": dt, "joules": J, "watts": J / dt, "mj_per_chunk": 1e3 * J / args.paced,
                 "mj_per_chunk_over_idle": 1e3 * (J - p_idle * dt) / args.paced, "nvml": st}
        print(f"[en] paced {mode:20s} p50 {s['p50']:7.0f} us  p99 {s['p99']:7.0f}  {J / dt:6.1f} W  "
              f"{rec_p['mj_per_chunk']:8.1f} mJ/chunk  ({rec_p['mj_per_chunk_over_idle']:7.1f} over idle)  "
              f"SM {st.get('sm_clock_mhz_mean', 0):5.0f} MHz")
        record({"kind": "paced", "mode": mode, **rec_p})
        lat, dt, J, st = window(lambda: paced_loop(step, X, args.iters, 0))
        s = summ(lat)
        rec_b = {"latency_us": s, "seconds": dt, "joules": J, "watts": J / dt, "mj_per_chunk": 1e3 * J / args.iters,
                 "chunks_per_s": args.iters / dt, "nvml": st}
        print(f"[en] b2b   {mode:20s} p50 {s['p50']:7.0f} us  p99 {s['p99']:7.0f}  {J / dt:6.1f} W  "
              f"{rec_b['mj_per_chunk']:8.2f} mJ/chunk  SM {st.get('sm_clock_mhz_mean', 0):5.0f} MHz")
        record({"kind": "b2b", "mode": mode, **rec_b})
        if stop:
            stop()

    measure("launch", launch_step)
    measure("persist-spin", persist_step, lambda: persist_start(0), persist_stop)
    for p in args.polls:
        if p > 0:
            measure(f"persist-sleep-{p}", persist_step, lambda p=p: persist_start(p), persist_stop)

    # ---------------------------------------------------------------- full step, end to end (pre-encode included)
    if not args.no_step:
        geo = stream_geometry(model)
        nb = NemoGraph(model, mels[0], xlen, drop)
        if args.pre_kernel:                              # one launch reads the mel chunk from x_in
            mk.x_in.copy_(torch.from_numpy(X[0]).to(mk.x_in.device))
            pe = lambda: None  # noqa: E731
        else:
            pe = PreEncodeGraph(mk, xlen, drop, geo["feat"], geo["T_in"])

        def nemo_step_fn(x):
            nb()
            torch.cuda.synchronize()

        def mk_step_fn(x):
            pe()
            mk.layers_step()
            torch.cuda.synchronize()
        Xs = list(range(30))
        for name, fn in (("nemo-graph (step)", nemo_step_fn), ("mk-step (launch)" if not args.pre_kernel else "mk-step (pre in kernel)", mk_step_fn)):
            for i in range(20):
                fn(i)
            lat, dt, J, st = window(lambda: paced_loop(fn, Xs, args.paced, 160))
            s = summ(lat)
            print(f"[en] paced {name:20s} p50 {s['p50']:7.0f} us  p99 {s['p99']:7.0f}  {J / dt:6.1f} W  "
                  f"{1e3 * J / args.paced:8.1f} mJ/chunk  ({1e3 * (J - p_idle * dt) / args.paced:7.1f} over idle)")
            record({"kind": "paced", "mode": name, "latency_us": s, "seconds": dt, "joules": J, "watts": J / dt,
                    "mj_per_chunk": 1e3 * J / args.paced, "mj_per_chunk_over_idle": 1e3 * (J - p_idle * dt) / args.paced,
                    "nvml": st})
            lat, dt, J, st = window(lambda: paced_loop(fn, Xs, args.iters, 0))
            s = summ(lat)
            print(f"[en] b2b   {name:20s} p50 {s['p50']:7.0f} us  p99 {s['p99']:7.0f}  {J / dt:6.1f} W  "
                  f"{1e3 * J / args.iters:8.2f} mJ/chunk")
            record({"kind": "b2b", "mode": name, "latency_us": s, "seconds": dt, "joules": J, "watts": J / dt,
                    "mj_per_chunk": 1e3 * J / args.iters, "chunks_per_s": args.iters / dt, "nvml": st})
    print("[en] modes launch/persist-*: layers only, host input -> host output. Energy = NVML board counter.")
    resf.close()


if __name__ == "__main__":
    main()
