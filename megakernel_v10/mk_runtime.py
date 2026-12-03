"""Megakernel runtime: builds libmk.so, packs NeMo weights, captures streaming constants, runs the encoder step.

Pieces
  configure_dims(model)       read d_model / heads / FFN / kernel / cache sizes from the model (120M and 600M)
  build_lib()                 nvcc -> build/libmk_<dims>.so (plain shared library, driven through ctypes)
  capture_constants(model)    attention masks per cache length, pos_emb, rel_shift index table (taken from NeMo itself)
  pack_layers(model, ...)     per-layer weights in the exact order of struct LayerParams (FP16 matrices, FP32 vectors)
  MKState                     device streaming state: projected K/V ring, conv cache, ring head
  reference_layers(...)       the SAME stage algorithm in plain PyTorch (validates packing/semantics without a GPU)
  MegakernelEncoder           pre-encode (NeMo) + megakernel for all 17 layers, one launch per chunk
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# Model dimensions: defaults are the 120M EOU model; configure_dims(model) rebinds them (e.g. d_model 1024 for the
# 600M model) and lib() then builds/loads a library compiled for those dimensions.
D, DFF, NH, DK, KC, KS, CACHE, TMAX, NSTAGE = 512, 2048, 8, 64, 8, 9, 70, 8, 10
PE_K = 4352                   # pre-encode Linear input width (subsampling channels x features/8); set by configure_dims
QG = int(os.environ.get("MK_QG", "128"))   # INT4 group size along K (compiled into the kernel as MK_QG)
STAGE_NAMES = ["S1 LN+FFN1 up", "S2 FFN1 down", "S3 LN+QKV", "S4 attention", "S5 out-proj+KV commit",
               "S6 LN+PW1+GLU+DWconv", "S7 LN+SiLU+PW2", "S8 LN+FFN2 up", "S9 FFN2 down", "S10 LN out"]
# FP16 weight bytes streamed per stage (one layer, d=512): used for per-stage achieved bandwidth
def stage_weight_bytes(bytes_per_weight=2.0):
    return [int(x * bytes_per_weight) for x in [DFF * D, D * DFF, 3 * D * D, 0, D * D, 2 * D * D, D * D, DFF * D, D * DFF, 0]]


STAGE_WEIGHT_BYTES = stage_weight_bytes()


def configure_dims(model):
    """Read the layer dimensions from a NeMo FastConformer encoder and rebind the module constants."""
    global D, DFF, NH, DK, KC, KS, CACHE, TMAX, STAGE_WEIGHT_BYTES, PE_K
    enc = model.encoder
    L0 = enc.layers[0]
    D = int(enc.d_model)
    DFF = int(L0.feed_forward1.linear1.out_features)
    NH = int(L0.self_attn.h)
    DK = int(L0.self_attn.d_k)
    KS = int(L0.conv.depthwise_conv.kernel_size[0] if isinstance(L0.conv.depthwise_conv.kernel_size, (tuple, list))
             else L0.conv.depthwise_conv.kernel_size)
    KC = KS - 1
    CACHE = int(enc.streaming_cfg.last_channel_cache_size)
    TMAX = 8 if 8 * DFF * 4 <= 72 * 1024 else 4        # activation rows per launch that fit in shared memory
    STAGE_WEIGHT_BYTES = stage_weight_bytes()
    out = getattr(enc.pre_encode, "out", None)
    PE_K = int(out.in_features) if out is not None and out.in_features % 256 == 0 else 4352
    assert D == NH * DK and DK % 64 == 0, (D, NH, DK)
    return {"D": D, "DFF": DFF, "NH": NH, "DK": DK, "KS": KS, "CACHE": CACHE, "TMAX": TMAX}

LAYER_FIELDS = ["ln_ff1_g", "ln_ff1_b", "w_ff1_1", "b_ff1_1", "w_ff1_2", "b_ff1_2", "ln_att_g", "ln_att_b",
                "w_qkv", "b_qkv", "w_o", "b_o", "pos_u", "pos_v", "p", "ln_conv_g", "ln_conv_b", "w_pw1",
                "b_pw1", "w_dw", "b_dw", "ln_cn_g", "ln_cn_b", "w_pw2", "b_pw2", "ln_ff2_g", "ln_ff2_b",
                "w_ff2_1", "b_ff2_1", "w_ff2_2", "b_ff2_2", "ln_out_g", "ln_out_b",
                "s_ff1_1", "s_ff1_2", "s_qkv", "s_o", "s_pw1", "s_pw2", "s_ff2_1", "s_ff2_2"]
MATRIX_FIELDS = {"w_ff1_1", "w_ff1_2", "w_qkv", "w_o", "w_pw1", "w_pw2", "w_ff2_1", "w_ff2_2"}
SCALE_OF = {"w_ff1_1": "s_ff1_1", "w_ff1_2": "s_ff1_2", "w_qkv": "s_qkv", "w_o": "s_o", "w_pw1": "s_pw1",
            "w_pw2": "s_pw2", "w_ff2_1": "s_ff2_1", "w_ff2_2": "s_ff2_2"}


def quantize_rows_int8(w: torch.Tensor):
    """Symmetric per-output-row INT8: w ~= q * scale[:, None], q in [-127, 127]."""
    w = w.float()
    scale = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scale.contiguous()


def quantize_groups_int4(w: torch.Tensor, group: int = None, clip_search: bool = None):
    """Symmetric INT4 with one FP32 scale per (row, group of `group` columns): w ~= q * scale, q in [-7, 7].
    clip_search: per group, pick the clipping ratio (1.0 ... 0.6 of max|w|) with the lowest squared error
    (round-to-nearest with MSE-optimal clipping; no calibration data needed).
    Packed 2 per byte as nibble = q + 8, even column in the low nibble -> uint8 [N, K/2]; scales [N, K/group]."""
    group = group or QG
    if clip_search is None:
        clip_search = os.environ.get("MK_INT4_CLIP", "1") != "0"
    w = w.float()
    N, K = w.shape
    assert K % group == 0
    g = w.view(N, K // group, group)
    amax = g.abs().amax(dim=2).clamp(min=1e-12)
    best_s, best_e = amax / 7.0, None
    for r in ([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6] if clip_search else [1.0]):
        sc = amax * r / 7.0
        e = ((torch.round(g / sc[..., None]).clamp(-7, 7) * sc[..., None] - g) ** 2).sum(-1)
        if best_e is None:
            best_e = e
        else:
            better = e < best_e
            best_s, best_e = torch.where(better, sc, best_s), torch.where(better, e, best_e)
    scale = best_s
    q = torch.round(g / scale[..., None]).clamp(-7, 7).to(torch.int16).view(N, K) + 8
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()
    return packed, scale.contiguous()


def dequantize(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Inverse of the packers above (FP16/FP32 matrices pass through)."""
    if w.dtype == torch.int8:
        return w.float() * s[:, None]
    if w.dtype == torch.uint8:
        lo = (w & 0xF).to(torch.int16) - 8
        hi = (w >> 4).to(torch.int16) - 8
        q = torch.stack([lo, hi], dim=2).view(w.shape[0], -1).float()
        return (q.view(q.shape[0], s.shape[1], -1) * s[..., None]).view(q.shape)
    return w.float()


# ============================================================================== build + ctypes
def lib_tag():
    return f"d{D}_f{DFF}_h{NH}_k{KS}_c{CACHE}_t{TMAX}_g{QG}_p{PE_K}"


def build_lib(force: bool = False) -> Path:
    src = HERE / "csrc" / "mk.cu"
    out = HERE / "build" / f"libmk_{lib_tag()}.so"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and not force and out.stat().st_mtime > src.stat().st_mtime:
        return out
    arch = os.environ.get("MK_ARCH", "-gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_86,code=sm_86")
    nvcc = os.environ.get("NVCC", "nvcc")
    tmp = out.with_suffix(f".tmp{os.getpid()}.so")
    cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", "-lineinfo",
           f"-DMK_D={D}", f"-DMK_DFF={DFF}", f"-DMK_NH={NH}", f"-DMK_KS={KS}", f"-DMK_CACHE={CACHE}", f"-DMK_TMAX={TMAX}", f"-DMK_QG={QG}", f"-DMK_PE_K={PE_K}",
           *arch.split(), str(src), "-o", str(tmp)]
    print("[mk] building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)            # atomic: a process that already loaded the old library keeps running
    return out


class MKArgs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in
                ["layers", "x_in", "x_out", "kv", "conv_cache", "ring_head", "mask", "pidx", "resid0", "resid1",
                 "hbuf", "qkv", "att", "ybuf", "timers", "ptimers", "mbox", "xring"]] + \
               [("n_layers", ctypes.c_int), ("T", ctypes.c_int), ("npos", ctypes.c_int), ("flags", ctypes.c_int),
                ("cache_len", ctypes.c_int), ("poll_ns", ctypes.c_int),
                ("eps", ctypes.c_float), ("fc_factor", ctypes.c_float), ("att_scale", ctypes.c_float),
                ("B", ctypes.c_int), ("pad_", ctypes.c_int),
                ("stream_heads", ctypes.c_void_p), ("stream_cache_len", ctypes.c_void_p), ("pre", ctypes.c_void_p)]


class PreParams(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in
                ["w0", "b0", "w1", "b1", "p1", "pb1", "w2", "b2", "p2", "pb2", "w_out", "b_out",
                 "mel", "a0", "a1", "a2", "a3", "a4"]] + \
               [(n, ctypes.c_int) for n in ["C", "Tin", "F", "T1", "F1", "T2", "F2", "T3", "F3", "drop"]] + \
               [("xscale", ctypes.c_float), ("pad_", ctypes.c_int)]


FLAG_L2PF, FLAG_FUSE_LN, FLAG_ADJ, FLAG_PERSIST, FLAG_INT8, FLAG_SLEEPY, FLAG_BN, FLAG_INT4 = 1, 2, 8, 16, 32, 64, 128, 256
QUANT_FLAG = {"fp16": 0, "int8": FLAG_INT8, "int4": FLAG_INT4}
_LIBS = {}


def lib():
    tag = lib_tag()
    if tag not in _LIBS:
        torch.cuda.init()                       # loads PyTorch's libcudart first, so libmk reuses it
        L = ctypes.CDLL(str(build_lib()))
        L.mk_error_string.restype = ctypes.c_char_p
        L.mk_host_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        assert L.mk_args_size() == ctypes.sizeof(MKArgs), "MKArgs layout mismatch between C and Python"
        assert L.mk_layer_params_size() == 8 * len(LAYER_FIELDS), "LayerParams layout mismatch"
        dims = (ctypes.c_int * 8)()
        L.mk_dims(dims)
        assert list(dims) == [D, DFF, NH, KS, CACHE, TMAX, QG, PE_K], (list(dims), tag)
        assert L.mk_pre_params_size() == ctypes.sizeof(PreParams), "PreParams layout mismatch"
        _LIBS[tag] = L
    return _LIBS[tag]


def check(err: int, what: str):
    if err != 0:
        raise RuntimeError(f"{what}: CUDA error {err}: {lib().mk_error_string(err).decode()}")


class HostBuffer:
    """Pinned + mapped (zero-copy) host memory: the CPU writes/reads `arr`, the GPU uses `dptr` directly."""

    def __init__(self, n, ctype=ctypes.c_float):
        import numpy as np
        self.hptr, self.dptr = ctypes.c_void_p(), ctypes.c_void_p()
        check(lib().mk_host_alloc(n * ctypes.sizeof(ctype), ctypes.byref(self.hptr), ctypes.byref(self.dptr)),
              "mk_host_alloc")
        self.raw = (ctype * n).from_address(self.hptr.value)
        self.arr = np.ctypeslib.as_array(self.raw)

    def free(self):
        lib().mk_host_free(self.hptr)


def make_stream():
    s = ctypes.c_void_p()
    check(lib().mk_stream_create(ctypes.byref(s)), "mk_stream_create")
    return s


# ============================================================================== NeMo streaming helpers
def stream_geometry(model):
    cfg = model.encoder.streaming_cfg
    pick = lambda v: v[1] if isinstance(v, (list, tuple)) else v  # noqa: E731
    assert getattr(cfg, "cache_drop_size", 0) in (0, None), "kernel assumes cache_drop_size == 0"
    return {"T_in": pick(cfg.chunk_size) + pick(cfg.pre_encode_cache_size), "drop": cfg.drop_extra_pre_encoded,
            "feat": model.encoder._feat_in, "valid_out_len": cfg.valid_out_len}


def model_dtype(model):
    return next(model.encoder.parameters()).dtype


@torch.inference_mode()
def nemo_initial(model, device, batch_size=1):
    return model.encoder.get_initial_cache_state(batch_size=batch_size, dtype=model_dtype(model), device=device)


@torch.inference_mode()
def nemo_step(model, mel, mel_len, c, t, cl, drop):
    """One NeMo cache-aware streaming step. Returns (encoded (1,D,T), c_next, t_next, cl_next)."""
    o = model.encoder.cache_aware_stream_step(
        processed_signal=mel.to(model_dtype(model)), processed_signal_length=mel_len,
        cache_last_channel=c, cache_last_time=t, cache_last_channel_len=cl,
        keep_all_outputs=False, drop_extra_pre_encoded=drop)
    return o[0], o[2], o[3], o[4]


def random_chunks(model, n, device, seed=0, batch=1):
    g = stream_geometry(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    xs = [torch.randn(batch, g["feat"], g["T_in"], generator=gen).to(device) for _ in range(n)]
    xlen = torch.full((batch,), g["T_in"], dtype=torch.int64, device=device)
    return xs, xlen, g["drop"]


@torch.inference_mode()
def capture_constants(model, n_steps: int = 40, device=None) -> Dict:
    """Run NeMo's own streaming step and record, for layer 0, the attention mask (per valid cache length) and pos_emb.

    The rel_shift index table is obtained by running NeMo's rel_shift on an index tensor, so our attention reproduces
    NeMo's relative-position term exactly (including its zero padding).
    """
    enc = model.encoder
    device = device or next(model.parameters()).device
    att0 = enc.layers[0].self_attn
    seen = {}

    def pre_hook(mod, args, kwargs):
        seen["mask"] = kwargs.get("mask")
        seen["pos_emb"] = kwargs.get("pos_emb")

    h = att0.register_forward_pre_hook(pre_hook, with_kwargs=True)
    xs, xlen, drop = random_chunks(model, n_steps, device, seed=1234)
    c, t, cl = nemo_initial(model, device)
    masks, pos_emb, T_seen = {}, None, None
    try:
        for x in xs:
            clv = int(cl[0].item())
            _, c, t, cl = nemo_step(model, x, xlen, c, t, cl, drop)
            m = seen["mask"]
            if m is not None:
                masks[clv] = m[0].to(torch.uint8).cpu().contiguous()       # (T, NK), 1 = masked
                T_seen = m.shape[1]
            pos_emb = seen["pos_emb"]
    finally:
        h.remove()
    T = T_seen
    NK = masks[max(masks)].shape[1]
    npos = pos_emb.shape[1]
    idx = torch.arange(1, npos + 1, dtype=torch.float32, device=pos_emb.device).view(1, 1, 1, npos)
    idx = idx.expand(1, 1, T, npos).contiguous()
    shifted = att0.rel_shift(idx)[..., :NK]
    pidx = (shifted[0, 0].round().long() - 1).to(torch.int32).cpu().contiguous()  # -1 = rel_shift padding (zero)
    return {"masks": masks, "pos_emb": pos_emb.detach().clone(), "pidx": pidx, "T": T, "NK": NK, "npos": npos}


# ============================================================================== weight packing
def _vec(t, n, device):
    if t is None:
        return torch.zeros(n, dtype=torch.float32, device=device)
    return t.detach().reshape(-1).to(device=device, dtype=torch.float32).contiguous()


@torch.inference_mode()
def pack_layers(model, consts, device="cuda", wdtype=torch.float16, quant="fp16") -> List[Dict[str, torch.Tensor]]:
    """Per-layer tensors keyed by LAYER_FIELDS. Matrices in `wdtype` (FP16 for the kernel), or quant="int8" (per-row
    INT8, FP32 scales [N] in the s_* fields) or quant="int4" (group-128 INT4 packed 2/byte, scales [N, K/128]);
    vectors FP32. A BatchNorm conv-module norm is folded into a per-channel scale/shift (kernel flag bit7)."""
    layers = []
    ones = torch.ones(max(3 * D, DFF), dtype=torch.float32, device=device)
    pos_emb = consts["pos_emb"]
    for L in model.encoder.layers:
        a, c = L.self_attn, L.conv
        assert c.norm_type in ("layer_norm", "batch_norm"), f"conv norm {c.norm_type} not implemented"
        assert type(a).__name__ == "RelPositionMultiHeadAttention", f"attention {type(a).__name__} not implemented"
        assert c.pointwise_activation == "glu_", "kernel implements GLU"
        mat = lambda w: w.detach().reshape(w.shape[0], -1).to(device=device, dtype=wdtype).contiguous()  # noqa: E731
        p = a.linear_pos(pos_emb.to(a.linear_pos.weight.dtype))                 # (1, npos, D)
        p = p.view(-1, NH, DK).transpose(0, 1).to(device=device, dtype=torch.float32).contiguous()  # (NH, npos, DK)
        wq, wk, wv = a.linear_q.weight, a.linear_k.weight, a.linear_v.weight
        bq = _vec(a.linear_q.bias, D, device); bk = _vec(a.linear_k.bias, D, device); bv = _vec(a.linear_v.bias, D, device)
        d = {
            "ln_ff1_g": _vec(L.norm_feed_forward1.weight, D, device), "ln_ff1_b": _vec(L.norm_feed_forward1.bias, D, device),
            "w_ff1_1": mat(L.feed_forward1.linear1.weight), "b_ff1_1": _vec(L.feed_forward1.linear1.bias, DFF, device),
            "w_ff1_2": mat(L.feed_forward1.linear2.weight), "b_ff1_2": _vec(L.feed_forward1.linear2.bias, D, device),
            "ln_att_g": _vec(L.norm_self_att.weight, D, device), "ln_att_b": _vec(L.norm_self_att.bias, D, device),
            "w_qkv": torch.cat([mat(wq), mat(wk), mat(wv)], 0).contiguous(), "b_qkv": torch.cat([bq, bk, bv]).contiguous(),
            "w_o": mat(a.linear_out.weight), "b_o": _vec(a.linear_out.bias, D, device),
            "pos_u": _vec(a.pos_bias_u, NH * DK, device), "pos_v": _vec(a.pos_bias_v, NH * DK, device),
            "p": p,
            "ln_conv_g": _vec(L.norm_conv.weight, D, device), "ln_conv_b": _vec(L.norm_conv.bias, D, device),
            "w_pw1": mat(c.pointwise_conv1.weight), "b_pw1": _vec(c.pointwise_conv1.bias, 2 * D, device),
            "w_dw": c.depthwise_conv.weight.detach().reshape(D, KS).to(device=device, dtype=torch.float32).contiguous(),
            "b_dw": _vec(c.depthwise_conv.bias, D, device),
            "ln_cn_g": _vec(c.batch_norm.weight, D, device), "ln_cn_b": _vec(c.batch_norm.bias, D, device),
            **(_fold_bn(c.batch_norm, device) if c.norm_type == "batch_norm" else {}),
            "w_pw2": mat(c.pointwise_conv2.weight), "b_pw2": _vec(c.pointwise_conv2.bias, D, device),
            "ln_ff2_g": _vec(L.norm_feed_forward2.weight, D, device), "ln_ff2_b": _vec(L.norm_feed_forward2.bias, D, device),
            "w_ff2_1": mat(L.feed_forward2.linear1.weight), "b_ff2_1": _vec(L.feed_forward2.linear1.bias, DFF, device),
            "w_ff2_2": mat(L.feed_forward2.linear2.weight), "b_ff2_2": _vec(L.feed_forward2.linear2.bias, D, device),
            "ln_out_g": _vec(L.norm_out.weight, D, device), "ln_out_b": _vec(L.norm_out.bias, D, device),
        }
        for wf, sf in SCALE_OF.items():
            if quant == "int8":
                d[wf], d[sf] = quantize_rows_int8(d[wf])
            elif quant == "int4":
                d[wf], d[sf] = quantize_groups_int4(d[wf])
            else:
                d[sf] = ones                                    # unused by the FP16 kernel
        assert set(d) == set(LAYER_FIELDS)
        layers.append(d)
    return layers


def _fold_bn(bn, device):
    """Eval-mode BatchNorm1d y = (x - mean) / sqrt(var + eps) * w + b  ->  y = x * g + b'."""
    g = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    b = bn.bias.detach().float() - bn.running_mean.detach().float() * g
    return {"ln_cn_g": g.to(device).contiguous(), "ln_cn_b": b.to(device).contiguous()}


def conv_norm_is_bn(model):
    return model.encoder.layers[0].conv.norm_type == "batch_norm"


def model_scalars(model):
    L0 = model.encoder.layers[0]
    eps = {L0.norm_feed_forward1.eps, L0.norm_self_att.eps, L0.norm_conv.eps, L0.norm_out.eps}
    if not conv_norm_is_bn(model):
        eps.add(L0.conv.batch_norm.eps)
    assert len(eps) == 1, f"kernel assumes one LayerNorm eps, got {eps}"
    return {"eps": float(eps.pop()), "fc_factor": float(L0.fc_factor), "att_scale": 1.0 / math.sqrt(DK)}


# ============================================================================== pre-encode in the kernel (v10)
def _causal_out(n):
    return (n + 3 - 3) // 2 + 1                     # CausalConv2D k=3, s=2: pad 2 before + 1 after


PRE_FIELDS = ["w0", "b0", "w1", "b1", "p1", "pb1", "w2", "b2", "p2", "pb2", "w_out", "b_out"]
PRE_SCRATCH = ["mel", "a0", "a1", "a2", "a3", "a4"]


@torch.inference_mode()
def pack_preencode(model, B, device):
    """NeMo dw_striding ConvSubsampling -> tensors + geometry for the in-kernel pre-encode (struct PreParams)."""
    enc = model.encoder
    pe = enc.pre_encode
    assert type(pe).__name__ == "ConvSubsampling" and pe.conv2d_subsampling, type(pe).__name__
    assert (pe._sampling_num, pe._stride, pe._kernel_size, pe._left_padding, pe._right_padding) == (3, 2, 3, 2, 1), \
        "in-kernel pre-encode implements causal dw_striding x8 (k3 s2)"
    seq = list(pe.conv)
    kinds = [type(m).__name__ for m in seq]
    assert kinds == ["CausalConv2D", "ReLU", "CausalConv2D", "Conv2d", "ReLU", "CausalConv2D", "Conv2d", "ReLU"], kinds
    c0, dw1, pw1, dw2, pw2 = seq[0], seq[2], seq[3], seq[5], seq[6]
    C = c0.out_channels
    assert dw1.groups == C and dw2.groups == C and 4 * C <= 1024, C
    g = stream_geometry(model)
    Tin, F, drop = g["T_in"], g["feat"], g["drop"]
    T1, F1 = _causal_out(Tin), _causal_out(F)
    T2, F2 = _causal_out(T1), _causal_out(F1)
    T3, F3 = _causal_out(T2), _causal_out(F2)
    TK = T3 - drop
    assert C * F3 == pe.out.in_features == PE_K, (C, F3, pe.out.in_features, PE_K)
    f32 = lambda t, n: (torch.zeros(n) if t is None else t.detach().float().reshape(-1)).to(device).contiguous()  # noqa: E731
    t = {"w0": f32(c0.weight, C * 9), "b0": f32(c0.bias, C), "w1": f32(dw1.weight, C * 9), "b1": f32(dw1.bias, C),
         "p1": f32(pw1.weight, C * C), "pb1": f32(pw1.bias, C), "w2": f32(dw2.weight, C * 9), "b2": f32(dw2.bias, C),
         "p2": f32(pw2.weight, C * C), "pb2": f32(pw2.bias, C),
         "w_out": pe.out.weight.detach().to(device=device, dtype=torch.float16).contiguous(), "b_out": f32(pe.out.bias, D)}
    z = lambda n: torch.zeros(n, dtype=torch.float32, device=device)  # noqa: E731
    t.update(mel=z(B * Tin * F), a0=z(B * C * T1 * F1), a1=z(B * C * T2 * F2), a2=z(B * C * T2 * F2),
             a3=z(B * C * TK * F3), a4=z(B * TK * C * F3))
    xs = getattr(enc.pos_enc, "xscale", None)
    geo = dict(C=C, Tin=Tin, F=F, T1=T1, F1=F1, T2=T2, F2=F2, T3=T3, F3=F3, drop=drop, TK=TK, B=B,
               xscale=float(xs) if xs else 1.0)
    return t, geo


def pre_params_struct(t, geo):
    pp = PreParams()
    for k in PRE_FIELDS + PRE_SCRATCH:
        setattr(pp, k, t[k].data_ptr())
    for k in ["C", "Tin", "F", "T1", "F1", "T2", "F2", "T3", "F3", "drop"]:
        setattr(pp, k, geo[k])
    pp.xscale = geo["xscale"]
    return pp


def _cconv3_ref(inp, w9, H, W, To, Fo, t_off=0):
    """Same index math as cconv3() in mk.cu: out[c, t, f] = sum_ij w[c, i, j] * in[c, 2(t + t_off) + i - 2, 2f + j - 2].
    inp: (C, H, W) (or (1, H, W) broadcast), w9: (C, 9)."""
    Cc = w9.shape[0]
    out = torch.zeros(Cc, To, Fo, dtype=torch.float32, device=w9.device)
    tt = torch.arange(To, device=w9.device) + t_off
    ff = torch.arange(Fo, device=w9.device)
    for i in range(3):
        r = 2 * tt + i - 2
        rv = (r >= 0) & (r < H)
        for j in range(3):
            c = 2 * ff + j - 2
            cv = (c >= 0) & (c < W)
            vals = inp[:, r.clamp(0, H - 1)][:, :, c.clamp(0, W - 1)] * (rv[:, None] & cv[None, :])
            out += w9[:, i * 3 + j, None, None] * vals
    return out


@torch.inference_mode()
def reference_preencode(t, geo, mel_btf):
    """PyTorch replica of pre_encode_stages() (same stage order, index math and layouts). mel_btf: (B, Tin, F).
    Returns (B*TK, D)."""
    g = geo
    C, B = g["C"], mel_btf.shape[0]
    outs = []
    for b in range(B):
        a0 = torch.relu(t["b0"][:, None, None] + _cconv3_ref(mel_btf[b][None].float(), t["w0"].view(C, 9), g["Tin"], g["F"], g["T1"], g["F1"]))
        a1 = t["b1"][:, None, None] + _cconv3_ref(a0, t["w1"].view(C, 9), g["T1"], g["F1"], g["T2"], g["F2"])
        a2 = torch.relu(t["pb1"][:, None] + t["p1"].view(C, C) @ a1.reshape(C, -1)).view(C, g["T2"], g["F2"])
        a3 = t["b2"][:, None, None] + _cconv3_ref(a2, t["w2"].view(C, 9), g["T2"], g["F2"], g["TK"], g["F3"], t_off=g["drop"])
        a4 = torch.relu(t["pb2"][:, None] + t["p2"].view(C, C) @ a3.reshape(C, -1)).view(C, g["TK"], g["F3"])
        x = a4.permute(1, 0, 2).reshape(g["TK"], C * g["F3"])          # [frame][c * F3 + f]
        outs.append((F.linear(x, t["w_out"].float(), t["b_out"]) * g["xscale"]))
    return torch.cat(outs, 0)


# ============================================================================== streaming state
class MKState:
    """Device-side streaming state for B synchronized streams: per stream a projected K/V ring, conv cache and
    NeMo-format input ring; one shared ring head / cache length (the streams advance together).
    kv / conv / xin are stream 0's views (same storage), kv_all / conv_all / xin_all have the leading B dim."""

    def __init__(self, n_layers, device="cuda", B=1):
        self.B = B
        self.kv_all = torch.zeros(B, n_layers, 2, CACHE, D, dtype=torch.float32, device=device)
        self.conv_all = torch.zeros(B, n_layers, D, KC, dtype=torch.float32, device=device)
        self.xin_all = torch.zeros(B, n_layers, CACHE, D, dtype=torch.float32, device=device)
        self.kv, self.conv, self.xin = self.kv_all[0], self.conv_all[0], self.xin_all[0]
        self.head = torch.zeros(4, dtype=torch.int32, device=device)   # [0] ring head, [1..3] persistent relay
        self.cache_len = 0
        self.heads = None          # independent streams: per-stream ring heads [B] (kernel advances them)
        self.cache_lens = None     # independent streams: per-stream valid cache lengths [B]

    def make_independent(self):
        """Give every stream its own ring phase and cache length (continuous batching of unaligned streams)."""
        dev = self.head.device
        self.heads = torch.zeros(self.B, dtype=torch.int32, device=dev)
        self.cache_lens = torch.zeros(self.B, dtype=torch.int32, device=dev)

    @torch.inference_mode()
    def load_from_nemo(self, model, c, t, cl, b=None, rotate=0):
        """Convert NeMo caches (attention INPUTS, conv inputs) into projected K/V ring + conv cache.
        c: [L, Bn, CACHE, D], t: [L, Bn, D, KC]. b=None loads NeMo batch entry i into stream i (Bn == B);
        b=k loads NeMo batch entry 0 into stream k; with independent streams, `rotate` stores that stream's ring at
        phase `rotate` (slot (rotate + j) % CACHE holds the j-th oldest entry) and sets its own head / cache length."""
        targets = [(i, i) for i in range(self.B)] if b is None else [(b, 0)]
        for l, L in enumerate(model.encoder.layers):
            a = L.self_attn
            for sb, nb in targets:
                x = c[l, nb].to(a.linear_k.weight.dtype)             # (CACHE, D): stored normalized inputs
                r = rotate if self.heads is not None else 0
                self.kv_all[sb, l, 0] = a.linear_k(x).float().roll(r, 0)
                self.kv_all[sb, l, 1] = a.linear_v(x).float().roll(r, 0)
                self.conv_all[sb, l] = t[l, nb].float()
                self.xin_all[sb, l] = c[l, nb].float().roll(r, 0)
        if self.heads is not None:
            for sb, nb in targets:
                self.heads[sb] = rotate % CACHE
                self.cache_lens[sb] = int(cl[nb].item())
            return
        self.head.zero_()
        self.cache_len = int(cl[0].item())

    @torch.inference_mode()
    def export_to_nemo(self, dtype, b=0):
        """Rebuild NeMo's caches for stream b (cache_last_channel [L,1,CACHE,D], cache_last_time [L,1,D,KC], length [1])."""
        head = int((self.heads[b] if self.heads is not None else self.head[0]).item())
        order = torch.tensor([(head + j) % CACHE for j in range(CACHE)], device=self.xin.device)
        c = self.xin_all[b][:, order].unsqueeze(1).to(dtype).contiguous()
        t = self.conv_all[b].unsqueeze(1).to(dtype).contiguous()
        n = int(self.cache_lens[b].item()) if self.cache_lens is not None else self.cache_len
        cl = torch.tensor([min(n, CACHE)], dtype=torch.int64, device=self.xin.device)
        return c, t, cl


# ============================================================================== reference (same algorithm, PyTorch)
def _ln(x, g, b, eps):
    return F.layer_norm(x, (x.shape[-1],), g, b, eps)


@torch.inference_mode()
def reference_layers_batch(layers, x, state, head, mask, pidx, sc, bn=False) -> torch.Tensor:
    """B streams (x: [B*T, D]); each stream runs reference_layers on its own state."""
    B = state.B
    T = x.shape[0] // B
    outs = []
    for b in range(B):
        hb, mb = head, mask
        if state.heads is not None:                      # independent streams: own phase and cache length
            hb = int(state.heads[b].item())
            mb = torch.zeros_like(mask)
            mb[:, :CACHE - min(int(state.cache_lens[b].item()), CACHE)] = 1
        outs.append(reference_layers(layers, x[b * T:(b + 1) * T], state.kv_all[b], state.conv_all[b], hb, mb, pidx,
                                     sc, xin=state.xin_all[b], bn=bn))
    if state.heads is not None:
        state.heads.add_(T).remainder_(CACHE)
    return torch.cat(outs, 0)


@torch.inference_mode()
def reference_layers(layers, x, kv, conv, head, mask, pidx, sc, xin=None, bn=False) -> torch.Tensor:
    """Exactly the stage algorithm of mk.cu, in PyTorch. Mutates kv/conv in place, returns the layer-stack output."""
    T = x.shape[0]
    NK = CACHE + T
    order = [(head + j) % CACHE for j in range(CACHE)]
    m = mask.bool().to(x.device)
    pi = pidx.long().to(x.device)
    for l, P in enumerate(layers):
        W = {}
        for k, v in P.items():
            if k in MATRIX_FIELDS:
                W[k] = dequantize(v, P[SCALE_OF[k]])
            else:
                W[k] = v
        h = F.silu(F.linear(_ln(x, W["ln_ff1_g"], W["ln_ff1_b"], sc["eps"]), W["w_ff1_1"], W["b_ff1_1"]))
        x = x + sc["fc_factor"] * F.linear(h, W["w_ff1_2"], W["b_ff1_2"])
        xa = _ln(x, W["ln_att_g"], W["ln_att_b"], sc["eps"])
        if xin is not None:
            for t in range(T):
                xin[l, (head + t) % CACHE] = xa[t]
        qkv = F.linear(xa, W["w_qkv"], W["b_qkv"])
        q, kn, vn = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        K = torch.cat([kv[l, 0][order], kn], 0)
        V = torch.cat([kv[l, 1][order], vn], 0)
        att = torch.zeros(T, D, device=x.device)
        for hh in range(NH):
            s_ = slice(hh * DK, (hh + 1) * DK)
            qh = q[:, s_]
            ac = (qh + W["pos_u"][s_]) @ K[:, s_].T                                    # (T, NK)
            raw = (qh + W["pos_v"][s_]) @ W["p"][hh].T                                 # (T, npos)
            bd = torch.where(pi >= 0, torch.gather(raw, 1, pi.clamp(min=0)), torch.zeros_like(ac))
            s = (ac + bd) * sc["att_scale"]
            s = s.masked_fill(m, float("-inf"))
            allm = m.all(dim=1, keepdim=True)
            w = torch.softmax(s.masked_fill(allm, 0.0), dim=1).masked_fill(m | allm, 0.0)
            att[:, s_] = w @ V[:, s_]
        x = x + F.linear(att, W["w_o"], W["b_o"])
        for t in range(T):                                                             # commit into oldest slots
            slot = (head + t) % CACHE
            kv[l, 0, slot] = kn[t]
            kv[l, 1, slot] = vn[t]
        z = F.linear(_ln(x, W["ln_conv_g"], W["ln_conv_b"], sc["eps"]), W["w_pw1"], W["b_pw1"])
        g = z[:, :D] * torch.sigmoid(z[:, D:])                                         # (T, D)
        hist = torch.cat([conv[l], g.T], 1)                                            # (D, KC + T)
        y = torch.stack([W["b_dw"] + (W["w_dw"] * hist[:, t:t + KS]).sum(1) for t in range(T)], 0)  # (T, D)
        conv[l] = hist[:, T:T + KC]
        yn = y * W["ln_cn_g"] + W["ln_cn_b"] if bn else _ln(y, W["ln_cn_g"], W["ln_cn_b"], sc["eps"])
        x = x + F.linear(F.silu(yn), W["w_pw2"], W["b_pw2"])
        h = F.silu(F.linear(_ln(x, W["ln_ff2_g"], W["ln_ff2_b"], sc["eps"]), W["w_ff2_1"], W["b_ff2_1"]))
        x = x + sc["fc_factor"] * F.linear(h, W["w_ff2_2"], W["b_ff2_2"])
        x = _ln(x, W["ln_out_g"], W["ln_out_b"], sc["eps"])
    return x


# ============================================================================== pre-encode (NeMo) + megakernel
class MegakernelEncoder:
    """One streaming encoder step = NeMo pre-encode (subsampling + pos-enc scaling) + the megakernel for all layers.
    B > 1 runs B synchronized streams in one launch (activation rows = B * T)."""

    def __init__(self, model, consts, threads: int = 256, blocks: Optional[int] = None, timers: bool = False,
                 use_kernel: bool = True, device="cuda", wdtype=None, flags: int = 2, quant: str = "fp16", B: int = 1,
                 pre_kernel: bool = False):
        self.dims = configure_dims(model)
        self.D, self.CACHE = D, CACHE
        self.model, self.enc, self.consts = model, model.encoder, consts
        self.device = device
        self.T = consts["T"]
        self.B = B
        self.TT = B * self.T
        assert self.TT <= TMAX, f"B*T = {self.TT} rows > TMAX {TMAX}"
        self.NK = consts["NK"]
        self.npos = consts["npos"]
        self.sc = model_scalars(model)
        self.bn = conv_norm_is_bn(model)
        if wdtype is None:   # the kernel needs FP16 matrices; the reference can use the model's own precision
            wdtype = torch.float16 if use_kernel else model_dtype(model)
        self.quant = quant
        self.layers = pack_layers(model, consts, device=device, wdtype=wdtype, quant=quant)
        self.nl = len(self.layers)
        self.state = MKState(self.nl, device, B=B)
        self.pidx = consts["pidx"].to(device)
        self.mask_by_len = {k: v.to(device) for k, v in consts["masks"].items()}
        self.use_kernel = use_kernel
        # bit0 L2 prefetch, bit1 fused LN_out, bit3 adjacent rows, bit5 int8, bit7 BN conv norm, bit8 int4
        self.flags = flags | QUANT_FLAG[quant] | (FLAG_BN if self.bn else 0)
        TT = self.TT
        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=device)  # noqa: E731
        self.x_in, self.x_out = z(TT, D), z(TT, D)
        # v10: pre-encode inside the kernel; x_in then holds the mel chunk (B, Tin, F)
        self.pre_kernel = pre_kernel
        self.pre_dev = None
        if pre_kernel:
            assert TT <= 4, "in-kernel pre-encode supports up to 4 activation rows per launch"
            self.pre_t, self.pre_geo = pack_preencode(model, B, device)
            assert self.pre_geo["TK"] == self.T, (self.pre_geo, self.T)
            self.x_in = z(B * self.pre_geo["Tin"] * self.pre_geo["F"])
            if use_kernel:
                pp = pre_params_struct(self.pre_t, self.pre_geo)
                raw = bytes(memoryview(pp))
                self.pre_dev = torch.tensor(list(raw), dtype=torch.uint8, device=device)
        self.bufs = {"resid0": z(TT, D), "resid1": z(TT, D), "hbuf": z(TT, DFF), "qkv": z(TT, 3 * D), "att": z(TT, D),
                     "ybuf": z(TT, D)}
        self.timers = torch.zeros(self.nl * NSTAGE + 3, dtype=torch.int64, device=device) if timers else None
        self.ptimers = torch.zeros(self.nl * NSTAGE * 2, dtype=torch.int64, device=device) if timers else None
        if use_kernel:
            assert threads == 256, "kernel is compiled for 256 threads per block (__launch_bounds__(256))"
            L = lib()
            qw = {"fp16": 0, "int8": 1, "int4": 2}[quant]
            if L.mk_has_kernel(TT, self.T, qw + (8 if pre_kernel else 0)) != 0:
                raise RuntimeError(f"no kernel instantiated for rows={TT} frames={self.T} quant={quant} "
                                   f"(dims {lib_tag()}); see MKK(...) list in mk.cu")
            check(L.mk_prepare(threads), "mk_prepare")
            per_sm = ctypes.c_int(0)
            check(L.mk_max_blocks_per_sm(threads, TT, self.T, qw + (8 if pre_kernel else 0), ctypes.byref(per_sm)), "occupancy")
            n_sm = torch.cuda.get_device_properties(0).multi_processor_count
            self.max_blocks = per_sm.value * n_sm
            self.blocks = blocks or n_sm
            assert self.blocks <= self.max_blocks, f"grid {self.blocks} > co-resident limit {self.max_blocks}"
            self.threads = threads
            ptrs = []
            for P in self.layers:
                ptrs += [P[f].data_ptr() for f in LAYER_FIELDS]
            self.params = torch.tensor(ptrs, dtype=torch.int64, device=device)

    def weight_bytes(self):
        return sum(v.numel() * v.element_size() for P in self.layers for k, v in P.items() if k in MATRIX_FIELDS)

    def _mask(self):
        """NeMo's chunked-limited mask for the current cache length: the oldest (CACHE - cache_len) cached keys are
        masked, everything else visible (verified equal to NeMo's own masks for every cache length)."""
        cl = min(self.state.cache_len, CACHE)
        m = torch.zeros(self.T, self.NK, dtype=torch.uint8, device=self.device)
        m[:, :CACHE - cl] = 1
        return m

    def _args(self, x_in_ptr, x_out_ptr, flags, cache_len, mbox_ptr=None, poll_ns=0, timers=True):
        a = MKArgs()
        a.layers = self.params.data_ptr(); a.x_in = x_in_ptr; a.x_out = x_out_ptr
        a.kv = self.state.kv_all.data_ptr(); a.conv_cache = self.state.conv_all.data_ptr()
        a.ring_head = self.state.head.data_ptr()
        a.mask = None; a.pidx = self.pidx.data_ptr()        # mask synthesised in-kernel from cache_len
        a.xring = self.state.xin_all.data_ptr()
        for k, v in self.bufs.items():
            setattr(a, k, v.data_ptr())
        a.timers = self.timers.data_ptr() if (timers and self.timers is not None) else None
        a.ptimers = self.ptimers.data_ptr() if (timers and self.ptimers is not None) else None
        a.mbox = mbox_ptr
        a.n_layers, a.T, a.npos, a.B = self.nl, self.T, self.npos, self.B
        a.flags = flags | QUANT_FLAG[self.quant] | (FLAG_BN if self.bn else 0)
        a.cache_len = cache_len
        a.poll_ns = poll_ns
        a.eps, a.fc_factor, a.att_scale = self.sc["eps"], self.sc["fc_factor"], self.sc["att_scale"]
        st = self.state
        a.stream_heads = st.heads.data_ptr() if st.heads is not None else None
        a.stream_cache_len = st.cache_lens.data_ptr() if st.cache_lens is not None else None
        a.pre = self.pre_dev.data_ptr() if self.pre_dev is not None else None
        return a

    def layers_step(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B*T, D) float32 on device (already pre-encoded; row = stream * T + frame), or None if self.x_in was
        already filled (e.g. by a captured pre-encode graph). Returns (B*T, D) float32 view of the output buffer."""
        if x is None:
            x = self.x_in
        if self.pre_kernel and not self.use_kernel:        # reference: same pre-encode algorithm, then layers
            mel = x.view(self.B, self.pre_geo["Tin"], self.pre_geo["F"])
            x = reference_preencode(self.pre_t, self.pre_geo, mel)
        if not self.use_kernel:
            mask = self._mask()
            head = int(self.state.head[0].item())
            out = reference_layers_batch(self.layers, x, self.state, head, mask, self.pidx, self.sc, bn=self.bn)
            self.state.head[0] = (head + self.T) % CACHE
            self.state.cache_len += self.T
            if self.state.cache_lens is not None:
                self.state.cache_lens.add_(self.T).clamp_(max=CACHE)
            self.x_out.copy_(out)
            return self.x_out
        if x.data_ptr() != self.x_in.data_ptr():
            self.x_in.copy_(x)
        a = self._args(self.x_in.data_ptr(), self.x_out.data_ptr(), self.flags, min(self.state.cache_len, CACHE))
        stream = torch.cuda.current_stream().cuda_stream
        check(lib().mk_launch(ctypes.byref(a), self.blocks, self.threads, ctypes.c_void_p(stream)), "mk_launch")
        self.state.cache_len += self.T
        if self.state.cache_lens is not None:
            self.state.cache_lens.add_(self.T).clamp_(max=CACHE)      # heads are advanced by the kernel
        return self.x_out

    def launch_raw(self, x_in_ptr, x_out_ptr, stream, flags=None, mbox_ptr=None, cache_len=None, poll_ns=0):
        """Launch with caller-supplied input/output pointers (e.g. zero-copy host buffers) on `stream`.
        flags | 16 starts the resident persistent kernel (returns immediately; drive it through the mailbox);
        flags | 64 additionally selects the low-power wait (nanosleep(poll_ns) between polls).
        The attention mask is synthesised in-kernel from cache_len (mask = nullptr)."""
        flags = self.flags if flags is None else flags
        if flags & FLAG_PERSIST:
            self.state.head[1:].zero_()                 # command relay starts at seq 0
            torch.cuda.synchronize()
        a = self._args(x_in_ptr, x_out_ptr, flags, CACHE if cache_len is None else cache_len, mbox_ptr, poll_ns,
                       timers=False)
        check(lib().mk_launch(ctypes.byref(a), self.blocks, self.threads, stream), "mk_launch")

    @torch.inference_mode()
    def pre_encode(self, mel: torch.Tensor, mel_len: torch.Tensor, drop: int) -> torch.Tensor:
        """NeMo's own subsampling + positional-encoding input scaling for one chunk of B streams (mel: (B, F, T_mel)).
        Returns (B*T, D) float32, row = stream * T + frame."""
        enc = self.enc
        x = mel.to(model_dtype(self.model)).transpose(1, 2)                  # (B, T_mel, F)
        if mel_len.shape[0] != x.shape[0]:
            mel_len = mel_len.expand(x.shape[0])
        x, _ = enc.pre_encode(x=x, lengths=mel_len)
        if drop:
            x = x[:, drop:, :]
        x, _ = enc.pos_enc(x=x, cache_len=CACHE)
        return x.reshape(-1, x.shape[-1]).float()

    def mel_input(self, mel: torch.Tensor) -> torch.Tensor:
        """(B, F, Tin) mel chunk -> the flat (B, Tin, F) float32 layout the in-kernel pre-encode reads."""
        return mel.float().transpose(1, 2).contiguous().view(-1)

    @torch.inference_mode()
    def step(self, mel: torch.Tensor, mel_len: torch.Tensor, drop: int) -> torch.Tensor:
        """Full encoder step. Returns encoded (B, D, T) like NeMo's cache_aware_stream_step."""
        if self.pre_kernel:
            self.x_in.copy_(self.mel_input(mel))
            y = self.layers_step(self.x_in)
        else:
            x = self.pre_encode(mel, mel_len, drop)
            y = self.layers_step(x)
        out = y.view(self.B, self.T, -1)
        if getattr(self.enc, "out_proj", None) is not None:
            out = self.enc.out_proj(out.to(self.enc.out_proj.weight.dtype)).float()
        return out.transpose(1, 2)

    def stage_times_us(self) -> Optional[List[float]]:
        if self.timers is None:
            return None
        t = self.timers.cpu().double()
        return ((t[1:] - t[:-1]) / 1e3).tolist()

    def stage_phases_us(self):
        """Per (layer, stage): (input load, compute, barrier+prefetch) in µs as seen by block 0 (S10 excluded)."""
        if self.ptimers is None:
            return None
        t = self.timers.cpu().double().tolist()
        p = self.ptimers.cpu().double().view(self.nl, NSTAGE, 2).tolist()
        out = []
        for l in range(self.nl):
            row = []
            for s in range(NSTAGE - 1):
                start = t[1 + l * NSTAGE + s]           # end of the previous stage (or of the input copy)
                end = t[2 + l * NSTAGE + s]
                a0, a1 = p[l][s][0], p[l][s][1]
                row.append(((a0 - start) / 1e3, (a1 - a0) / 1e3, (end - a1) / 1e3))
            out.append(row)
        return out
