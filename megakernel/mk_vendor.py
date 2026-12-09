"""Vendor stacks vs the megakernel, same GPU, same streaming step (results -> results/<gpu>/vendor.jsonl).

One steady-state cache-aware encoder step (pre-encode + all layers + cache update, batch 1, 160 ms chunk) through:
  ort-cuda-fp32 / ort-cuda-fp16        ONNX Runtime, CUDA execution provider (IOBinding, inputs stay on the GPU)
  ort-cuda-fp16-graph                  ... with ORT's CUDA Graph capture
  ort-trt-fp16 / ort-trt-fp16-graph    ONNX Runtime's TensorRT execution provider (FP16 kernels)
  trt-fp32 / trt-fp16                  TensorRT directly (Python API, engine built from the FP32 ONNX graph;
                                       fp16 = FP16 kernels allowed, TF32 off)
  trt-fp16-graph                       ... enqueue captured in a CUDA Graph
  nemo-graph                           NeMo eager step captured in one CUDA Graph (FP16) - the Eval 2 baseline
  mk-fp16 / mk-int8 / mk-int4          pre-encode CUDA Graph + megakernel (one cooperative launch)
  mk-fp16-pre / mk-int4-pre            v10: pre-encode inside the megakernel (the whole step is ONE launch)
Every variant runs in its own subprocess (a crashing EP cannot take the sweep down). Timing per step includes the
device-to-device copy of the new caches into the inputs for the vendor stacks (the megakernel updates in place).
Parity: encoder output vs NeMo FP32 eager, 20 consecutive chunks from the same warmed caches.

  python megakernel/mk_vendor.py                          # all variants
  python megakernel/mk_vendor.py --variants trt-fp16 mk-fp16
  python megakernel/mk_vendor.py --check-export --device cpu   # export + ONNX Runtime CPU parity (no GPU needed)

Needs: pip install onnx onnxruntime-gpu==1.22.0 tensorrt-cu12==10.9.0.34   (+ libnvinfer on LD_LIBRARY_PATH for the
ORT TensorRT EP; run_eval3.sh sets it).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mk_runtime as mkr  # noqa: E402
from mk_runtime import capture_constants, nemo_initial, nemo_step, random_chunks, stream_geometry  # noqa: E402
from mk_test import load  # noqa: E402

IN_NAMES = ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"]
OUT_NAMES = ["encoded", "encoded_len", "cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"]
NP = {torch.float32: np.float32, torch.float16: np.float16, torch.int64: np.int64, torch.int32: np.int32}
ALL = ["nemo-graph", "mk-fp16", "mk-int8", "mk-int4", "mk-fp16-pre", "mk-int4-pre", "ort-cuda-fp32", "ort-cuda-fp16", "ort-cuda-fp16-graph", "ort-trt-fp16",
       "ort-trt-fp16-graph", "trt-fp32", "trt-fp16", "trt-fp16-graph"]


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round((len(s) - 1) * q)))]


def summ(v):
    return {"p50": pct(v, 0.5), "p99": pct(v, 0.99), "mean": statistics.fmean(v), "min": min(v)}


def time_fn(fn, n):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    wall = []
    for i in range(n):
        t0 = time.perf_counter()
        starts[i].record()
        fn()
        ends[i].record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1e6)
    return {"wall_us": summ(wall), "gpu_us": summ([starts[i].elapsed_time(ends[i]) * 1e3 for i in range(n)])}


class StepModule(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x, xlen, c, t, cl):
        rets = self.enc.forward_internal(x, xlen, cache_last_channel=c, cache_last_time=t, cache_last_channel_len=cl)
        return self.enc.streaming_post_process(rets, keep_all_outputs=False)


def export_onnx(model, x, xlen, c, t, cl, path: Path):
    enc = model.encoder
    geo = stream_geometry(model)
    enc.update_max_seq_length(seq_length=geo["T_in"] + mkr.CACHE + 16, device=x.device)
    m = StepModule(enc).eval()
    with torch.inference_mode(False), torch.no_grad():
        kw = dict(input_names=IN_NAMES, output_names=OUT_NAMES, opset_version=17, do_constant_folding=True)
        try:
            torch.onnx.export(m, (x, xlen, c, t, cl), str(path), dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(m, (x, xlen, c, t, cl), str(path), **kw)
    return path


class State:
    """Steady-state streaming inputs (warmed caches) for batch 1, in the model's precision."""

    def __init__(self, model, device, warm=40, seed=11):
        dt = next(model.encoder.parameters()).dtype
        xs, xlen, drop = random_chunks(model, warm + 1, device, seed=seed)
        c, t, cl = nemo_initial(model, device)
        for x in xs[:warm]:
            _, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
        # clone OUTSIDE inference mode: NeMo returns inference tensors, which cannot be updated in place later
        self.x = xs[warm].to(dt).clone()
        self.xlen = xlen.clone()
        self.c, self.t, self.cl = c.clone(), t.clone(), cl.clone()
        self.drop = drop

    def snapshot(self):
        return self.c.clone(), self.t.clone(), self.cl.clone()


def reference_outputs(name, device, n=20):
    """NeMo FP32 eager: warmed state (seed 11) then n chunks (seed 99) -> list of encoded outputs (CPU float)."""
    m = load(name, device, fp32=True)
    st = State(m, device)
    xs, xlen, drop = random_chunks(m, n, device, seed=99)
    c, t, cl = st.c, st.t, st.cl
    outs = []
    for x in xs:
        o, c, t, cl = nemo_step(m, x, xlen, c, t, cl, drop)
        outs.append(o.float().cpu())
    del m
    return outs, [x.cpu() for x in xs]


# ====================================================================================== runners
def preload_tensorrt():
    """Load TensorRT's libraries (pip package tensorrt-cu12-libs) globally so ONNX Runtime's TensorRT EP finds them
    without relying on LD_LIBRARY_PATH."""
    import ctypes
    try:
        import tensorrt_libs
    except ImportError:
        return "tensorrt_libs not installed"
    d = os.path.dirname(tensorrt_libs.__file__)
    loaded = []
    for name in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            loaded.append(name)
    return f"{d}: {loaded}"


class OrtRunner:
    def __init__(self, path, st: State, variant, cache_dir):
        import onnxruntime as ort
        if "trt" in variant:
            print(f"[vendor] TensorRT libs: {preload_tensorrt()}", flush=True)
            ort.set_default_logger_severity(1)                 # show why an EP fails to load
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001
                pass
        stream = str(torch.cuda.current_stream().cuda_stream)
        cuda = {"device_id": 0, "user_compute_stream": stream, "has_user_compute_stream": "1"}
        if variant.startswith("ort-cuda"):
            o = dict(cuda)
            if "fp16" in variant:
                # ORT 1.22's cuDNN-frontend path rejects the FP16 depthwise Conv1d; use the legacy cuDNN conv API
                o["use_ep_level_unified_stream"] = "0"
                o["cudnn_conv_algo_search"] = "DEFAULT"
                o["fuse_conv_bias"] = "0"
            if variant.endswith("graph"):
                o["enable_cuda_graph"] = "1"
            providers = [("CUDAExecutionProvider", o)]
        else:
            t = {"device_id": 0, "user_compute_stream": stream, "has_user_compute_stream": "1",
                 "trt_engine_cache_enable": "True", "trt_engine_cache_path": str(cache_dir),
                 "trt_fp16_enable": "True", "trt_builder_optimization_level": "5"}
            if variant.endswith("graph"):
                t["trt_cuda_graph_enable"] = "True"
            providers = [("TensorrtExecutionProvider", t), ("CUDAExecutionProvider", cuda)]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        self.active = self.sess.get_providers()
        if "trt" in variant and "TensorrtExecutionProvider" not in self.active:
            raise RuntimeError(f"TensorRT EP not available (active: {self.active})")
        self.st = st
        with torch.inference_mode():
            r = StepModule_ref(st)
        self.outs = [torch.empty_like(o) for o in r]
        self.io = self.sess.io_binding()
        for n_, tsr in zip(IN_NAMES, [st.x, st.xlen, st.c, st.t, st.cl]):
            self.io.bind_input(n_, "cuda", 0, NP[tsr.dtype], list(tsr.shape), tsr.data_ptr())
        for n_, tsr in zip(OUT_NAMES, self.outs):
            self.io.bind_output(n_, "cuda", 0, NP[tsr.dtype], list(tsr.shape), tsr.data_ptr())

    def __call__(self):
        self.sess.run_with_iobinding(self.io)
        o = self.outs
        self.st.c.copy_(o[2]); self.st.t.copy_(o[3]); self.st.cl.copy_(o[4])
        return o[0]


_REF_MODEL = {}


def StepModule_ref(st):
    return StepModule(_REF_MODEL["m"].encoder)(st.x, st.xlen, st.c, st.t, st.cl)


class TrtRunner:
    """TensorRT Python API: engine from the FP32 ONNX graph, I/O bound to torch tensors, enqueue on torch's stream."""

    def __init__(self, path, st: State, variant, cache_dir):
        import tensorrt as trt
        self.trt = trt
        fp16 = "fp16" in variant
        eng_path = Path(cache_dir) / (Path(path).stem + ("_fp16" if fp16 else "_fp32") + f"_trt{trt.__version__}.engine")
        logger = trt.Logger(trt.Logger.WARNING)
        if eng_path.exists():
            ser = eng_path.read_bytes()
        else:
            builder = trt.Builder(logger)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(path)):
                raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
            config.clear_flag(trt.BuilderFlag.TF32)
            if fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            config.builder_optimization_level = 5
            t0 = time.perf_counter()
            ser = builder.build_serialized_network(network, config)
            if ser is None:
                raise RuntimeError("TensorRT engine build failed")
            self.build_s = time.perf_counter() - t0
            eng_path.write_bytes(bytes(ser))
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(ser)
        self.ctx = self.engine.create_execution_context()
        tmap = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT64: torch.int64,
                trt.DataType.INT32: torch.int32}
        self.st = st
        ins = dict(zip(IN_NAMES, [st.x, st.xlen, st.c, st.t, st.cl]))
        self.outs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dt = tmap[self.engine.get_tensor_dtype(name)]
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if ins[name].dtype != dt:                     # e.g. lengths as int32 inside the engine
                    ins[name] = ins[name].to(dt)
                    setattr(st, {"length": "xlen", "cache_last_channel_len": "cl"}.get(name, name), ins[name])
                self.ctx.set_tensor_address(name, ins[name].data_ptr())
            else:
                shape = tuple(self.ctx.get_tensor_shape(name))
                self.outs[name] = torch.empty(shape, dtype=dt, device="cuda")
                self.ctx.set_tensor_address(name, self.outs[name].data_ptr())
        self.graph = None
        if variant.endswith("graph"):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run(s)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self._run(s)

    def _run(self, stream=None):
        s = stream or torch.cuda.current_stream()
        self.ctx.execute_async_v3(s.cuda_stream)
        o = self.outs
        self.st.c.copy_(o["cache_last_channel_next"]); self.st.t.copy_(o["cache_last_time_next"])
        self.st.cl.copy_(o["cache_last_channel_next_len"].to(self.st.cl.dtype))

    def __call__(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run()
        return self.outs["encoded"]


# ====================================================================================== one variant
def run_variant(args, variant):
    dev = "cuda"
    od = Path(args.out) / slug(); od.mkdir(parents=True, exist_ok=True)
    rec = {"variant": variant, "model": args.model, "gpu": torch.cuda.get_device_name(0),
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    ref_outs, ref_xs = reference_outputs(args.model, dev)
    try:
        if variant.startswith("mk-") or variant == "nemo-graph":
            fp32 = False
            model = load(args.model, dev, fp32)
            st = State(model, dev)
            consts = capture_constants(model)
            from mk_bench import NemoGraph, PreEncodeGraph
            from mk_runtime import MegakernelEncoder
            if variant == "nemo-graph":
                nb = NemoGraph(model, st.x, st.xlen, st.drop)
                c, t, cl = st.snapshot()
                with torch.inference_mode():                   # the graph's buffers are inference tensors
                    nb.c.copy_(c); nb.t.copy_(t); nb.cl.copy_(cl)

                def step():
                    nb()
                # parity through the eager step (the graph replays the same ops)
                outs = []
                cc, tt, ll = st.snapshot()
                for x in ref_xs:
                    o, cc, tt, ll = nemo_step(model, x.to(dev), st.xlen, cc, tt, ll, st.drop)
                    outs.append(o.float().cpu())
            else:
                quant = variant.split("-")[1]
                pre_k = variant.endswith("-pre")               # v10: pre-encode inside the kernel
                mk = MegakernelEncoder(model, consts, quant=quant, pre_kernel=pre_k)
                c, t, cl = st.snapshot()
                mk.state.load_from_nemo(model, c, t, cl)
                snap = (mk.state.kv_all.clone(), mk.state.conv_all.clone(), mk.state.head.clone(), mk.state.cache_len)
                outs = []
                for x in ref_xs:
                    outs.append(mk.step(x.to(dev), st.xlen, st.drop).float().cpu())
                mk.state.kv_all.copy_(snap[0]); mk.state.conv_all.copy_(snap[1]); mk.state.head.copy_(snap[2])
                mk.state.cache_len = mkr.CACHE
                if pre_k:
                    mk.x_in.copy_(mk.mel_input(st.x))

                    def step():
                        mk.layers_step()
                else:
                    geo = stream_geometry(model)
                    pe = PreEncodeGraph(mk, st.xlen, st.drop, geo["feat"], geo["T_in"])
                    pe.mel.copy_(st.x)

                    def step():
                        pe()
                        mk.layers_step()
                rec["weight_bytes"] = mk.weight_bytes()
        else:
            # vendor stacks: ONNX graph from the FP32 model (ORT CUDA fp16 from an FP16 model)
            fp16_graph = variant.startswith("ort-cuda-fp16")
            model = load(args.model, dev, fp32=not fp16_graph)
            _REF_MODEL["m"] = model
            st = State(model, dev)
            onnx_dir = od / "onnx"; onnx_dir.mkdir(exist_ok=True)
            path = onnx_dir / f"{args.model}_step_{'fp16' if fp16_graph else 'fp32'}.onnx"
            if not path.exists():
                t0 = time.perf_counter()
                export_onnx(model, st.x, st.xlen, st.c, st.t, st.cl, path)
                rec["export_s"] = time.perf_counter() - t0
            cache_dir = od / "trt_cache"; cache_dir.mkdir(exist_ok=True)
            t0 = time.perf_counter()
            runner = (TrtRunner if variant.startswith("trt") else OrtRunner)(path, st, variant, cache_dir)
            rec["providers"] = getattr(runner, "active", ["TensorRT " + __import__("tensorrt").__version__])
            # parity: same warmed caches, same chunks
            outs = []
            snap = st.snapshot()
            for x in ref_xs:
                st.x.copy_(x.to(dev).to(st.x.dtype))
                outs.append(runner().float().cpu().clone())
            torch.cuda.synchronize()
            st.c.copy_(snap[0]); st.t.copy_(snap[1]); st.cl.copy_(snap[2].to(st.cl.dtype))
            for _ in range(20):
                runner()
            torch.cuda.synchronize()
            rec["setup_s"] = time.perf_counter() - t0

            def step():
                runner()
        errs = [((o - r).norm() / r.norm()).item() for o, r in zip(outs, ref_outs)]
        rec["parity_rel_err_max"] = max(errs)
        for _ in range(30):
            step()
        torch.cuda.synchronize()
        r = time_fn(step, args.iters)
        rec.update(ok=True, **r)
        print(f"[vendor] {variant:20s} wall p50 {r['wall_us']['p50']:7.0f} us  p99 {r['wall_us']['p99']:7.0f}  "
              f"gpu p50 {r['gpu_us']['p50']:7.0f}  rel.err vs FP32 {rec['parity_rel_err_max']:.1e}", flush=True)
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:1500], traceback=traceback.format_exc()[-3000:])
        print(f"[vendor] {variant:20s} FAILED: {rec['error'][:300]}", flush=True)
    with open(od / "vendor.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def slug():
    gpu = torch.cuda.get_device_name(0)
    return "".join(ch for ch in gpu.lower().replace("nvidia", "").replace("geforce", "") if ch.isalnum())


def check_export(args):
    import onnxruntime as ort
    model = load(args.model, args.device, fp32=True)
    st = State(model, args.device, warm=5)
    p = Path(args.out) / f"{args.model}_check.onnx"
    p.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, st.x, st.xlen, st.c, st.t, st.cl, p)
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    o = sess.run(None, dict(zip(IN_NAMES, [v.cpu().numpy() for v in (st.x, st.xlen, st.c, st.t, st.cl)])))
    with torch.inference_mode():
        r = StepModule(model.encoder)(st.x, st.xlen, st.c, st.t, st.cl)
    for name, a, b in zip(OUT_NAMES, o, r):
        b = b.detach().cpu().numpy()
        print(f"  {name:28s} shape {tuple(a.shape)} {a.dtype}  max abs diff {np.abs(a.astype(np.float64) - b).max():.2e}")
    print(f"[vendor] exported {p} ({p.stat().st_size / 2**20:.0f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eou120m")
    ap.add_argument("--variants", nargs="+", default=ALL)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-export", action="store_true")
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.check_export:
        return check_export(args)
    if args._one:
        torch.backends.cuda.matmul.allow_tf32 = False
        return run_variant(args, args._one)
    for v in args.variants:                     # each variant isolated in a subprocess
        cmd = [sys.executable, __file__, "--model", args.model, "--iters", str(args.iters), "--out", args.out, "--_one", v]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[vendor] {v}: subprocess exited with {r.returncode} (crash recorded as missing row)", flush=True)
            od = Path(args.out)
            with open(od / "vendor_crashes.txt", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {args.model} {v} exit {r.returncode}\n")


if __name__ == "__main__":
    main()
