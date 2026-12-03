// Megakernel v9: all Conformer layers of one cache-aware streaming step in ONE cooperative launch.
//   v9 adds: B synchronized streams per launch (batch), INT4 group-quantized weights, a low-power persistent wait
//   (nanosleep polling), compile-time model dimensions (d_model 512 or 1024 builds), BatchNorm-folded conv norm.
//
// Stages per layer (each separated by a grid-wide barrier):
//   S1  LN_ff1(resid) -> FFN1 up (D->DFF) + SiLU                   -> h
//   S2  FFN1 down (DFF->D); resid += fc * out
//   S3  LN_att(resid) -> fused Q|K|V projection (D->3D)             -> qkv
//   S4  split-K attention per (head, row, key-split): projected-K/V ring + new frames, rel-pos term
//   S5  merge partials + output projection; resid += out; commit new K/V into the ring
//   S6  LN_conv(resid) -> PW1 rows c, c+D -> GLU -> causal depthwise conv (+ conv cache)  -> y
//   S7  norm(y) + SiLU -> PW2 (D->D); resid += out
//   S8  LN_ff2(resid) -> FFN2 up + SiLU                              -> h
//   S9  FFN2 down; resid += fc * out
//   S10 LN_out(resid) -> next layer's residual (or fused into the next layer's S1, flag bit1)
//
// Activations are TT = B * Tq rows (row = stream * Tq + frame). All B streams advance together (same ring head and
// cache length), each with its own K/V ring, conv cache and NeMo-format input ring. With stream_heads /
// stream_cache_len set, every stream keeps its own ring phase and cache length instead (streams that started at
// different times, i.e. continuous batching).
// Weights FP16 (QW=0), INT8 per-row scales (QW=1) or INT4 per-128-group scales (QW=2); math FP32.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <string.h>

namespace cg = cooperative_groups;

#ifndef MK_D
#define MK_D 512
#endif
#ifndef MK_DFF
#define MK_DFF 2048
#endif
#ifndef MK_NH
#define MK_NH 8
#endif
#ifndef MK_KS
#define MK_KS 9
#endif
#ifndef MK_CACHE
#define MK_CACHE 70
#endif
#ifndef MK_TMAX
#define MK_TMAX 8
#endif
#define D MK_D
#define DFF MK_DFF
#define NH MK_NH
#define DK (MK_D / MK_NH)
#define KS MK_KS
#define KC (MK_KS - 1)
#define CACHE MK_CACHE
#define TMAX MK_TMAX          // max activation rows (B * Tq) per launch
#define TQMAX 4               // max frames per stream per chunk
#ifndef MK_QG
#define MK_QG 128
#endif
#define QG MK_QG              // INT4 group size along K (multiple of 16)
#define NKEY_PAD 80           // >= CACHE + TQMAX
#define NSTAGE 10
#define RUP ((MK_D >= 1024) ? 2 : 4)   // rows in flight per warp for the D-wide GEMVs (keeps registers bounded)
#define NEG_INF (__int_as_float(0xff800000))
#define MASKED (-1000000)

static_assert(DK % 64 == 0, "attention assumes head dim multiple of 64");
static_assert(CACHE + TQMAX <= NKEY_PAD, "NKEY_PAD too small");

struct LayerParams {          // ALL fields are pointers: the host packs an int64 array in exactly this order
  const float *ln_ff1_g, *ln_ff1_b;
  const void *w_ff1_1;  const float *b_ff1_1;   // [DFF, D]
  const void *w_ff1_2;  const float *b_ff1_2;   // [D, DFF]
  const float *ln_att_g, *ln_att_b;
  const void *w_qkv;    const float *b_qkv;     // [3D, D]  rows: q | k | v
  const void *w_o;      const float *b_o;       // [D, D]
  const float *pos_u, *pos_v;                   // [NH, DK]
  const float *p;                               // [NH, npos, DK]  linear_pos(pos_emb), precomputed
  const float *ln_conv_g, *ln_conv_b;
  const void *w_pw1;    const float *b_pw1;     // [2D, D]
  const float *w_dw, *b_dw;                     // [D, KS], [D]
  const float *ln_cn_g, *ln_cn_b;               // conv-module norm (LayerNorm, or folded BatchNorm scale/shift)
  const void *w_pw2;    const float *b_pw2;     // [D, D]
  const float *ln_ff2_g, *ln_ff2_b;
  const void *w_ff2_1;  const float *b_ff2_1;
  const void *w_ff2_2;  const float *b_ff2_2;
  const float *ln_out_g, *ln_out_b;
  // INT8: per-row scales [N]; INT4: per-group scales [N, K/QG]
  const float *s_ff1_1, *s_ff1_2, *s_qkv, *s_o, *s_pw1, *s_pw2, *s_ff2_1, *s_ff2_2;
};

#ifndef MK_PE_K
#define MK_PE_K 4352          // pre-encode output Linear input width = subsampling channels x (features / 8)
#endif
#define PE_K MK_PE_K
static_assert(PE_K % 256 == 0, "pre-encode Linear width must be a multiple of 256");
// activation tile floats in shared memory: room for the pre-encode Linear input when rows <= 4
#define XS_FLOATS(TT) ((TT) * (((TT) <= 4 && PE_K > DFF) ? PE_K : DFF))

// NeMo dw_striding ConvSubsampling (causal, three stride-2 stages) + output Linear, run inside the kernel (v10):
//   mel [Tin, F] -> conv3x3 s2 (1->C) + ReLU -> a0 [C,T1,F1] -> depthwise 3x3 s2 -> a1 [C,T2,F2]
//   -> pointwise CxC + ReLU -> a2 -> depthwise 3x3 s2 (kept frames only) -> a3 [C,TK,F3]
//   -> pointwise CxC + ReLU -> a4 [TK, C*F3] -> Linear (C*F3 -> D) (x xscale) -> layer input
// Causal padding: 2 before, 1 after, on both time and frequency (CausalConv2D).
struct PreParams {
  const float *w0, *b0;       // [C, 9], [C]
  const float *w1, *b1;       // [C, 9], [C]  depthwise
  const float *p1, *pb1;      // [C, C], [C]  pointwise
  const float *w2, *b2;
  const float *p2, *pb2;
  const void *w_out;          // [D, C*F3] FP16
  const float *b_out;         // [D]
  float *mel, *a0, *a1, *a2, *a3, *a4;   // device scratch (x B streams)
  int C, Tin, F, T1, F1, T2, F2, T3, F3, drop;
  float xscale;
  int pad_;
};

struct MKArgs {
  const LayerParams* layers;
  const float* x_in;          // [B*Tq, D]
  float* x_out;               // [B*Tq, D]
  float* kv;                  // [B, L, 2, CACHE, D] projected K/V ring
  float* conv_cache;          // [B, L, D, KC]
  int* ring_head;             // [4]: ring head, then the persistent command relay {seq, cmd, cache_len}
  const uint8_t* mask;        // [Tq, CACHE+Tq] 1 = masked, or nullptr (synthesised from cache_len)
  const int* pidx;            // [Tq, CACHE+Tq] index into p, -1 = zero (rel_shift padding)
  float* resid0;              // [TT, D]
  float* resid1;              // [TT, D]
  float* hbuf;                // [TT, DFF]
  float* qkv;                 // [TT, 3D]
  float* att;                 // [TT, D]
  float* ybuf;                // [TT, D]
  unsigned long long* timers; // [n_layers*NSTAGE + 3] or nullptr (block 0 records %globaltimer)
  unsigned long long* ptimers;// [n_layers*NSTAGE*2] or nullptr
  int* mbox;                  // persistent mode: mapped host memory {seq, cmd, done, cache_len}
  float* xring;               // [B, L, CACHE, D] or nullptr: NeMo-format attention-input cache
  int n_layers;
  int T;                      // frames per stream per chunk (Tq)
  int npos;
  int flags;                  // bit0 L2 prefetch, bit1 fused LN_out, bit3 adjacent rows, bit4 persistent,
                              // bit5 int8, bit6 low-power persistent wait, bit7 conv norm is affine (folded BN),
                              // bit8 int4
  int cache_len;
  int poll_ns;                // low-power wait: nanosleep between polls
  float eps;
  float fc_factor;
  float att_scale;
  int B;                      // streams per launch
  int pad_;
  int* stream_heads;          // [B] per-stream ring heads, or nullptr: every stream uses ring_head[0]
  const int* stream_cache_len;// [B] per-stream valid cache lengths, or nullptr: every stream uses cache_len
  const PreParams* pre;       // non-null: x_in is the mel chunk [B, Tin, F] and pre-encode runs in the kernel
};

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// Reduce n (<= 2*TMAX) per-thread values across the block in ONE round of barriers. red: >= 2*TMAX*32 floats.
__device__ void block_reduce_arr(float* v, int n, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int i = 0; i < n; ++i) v[i] = warp_sum(v[i]);
  __syncthreads();
  if (lane == 0)
    for (int i = 0; i < n; ++i) red[i * 32 + warp] = v[i];
  __syncthreads();
  for (int i = 0; i < n; ++i) {
    float s = 0.f;
    for (int w = 0; w < nw; ++w) s += red[i * 32 + w];
    v[i] = s;
  }
}

// Copy src[TT][K] into shared memory with 16-byte loads, all issued before any is used; then optionally
// mode 1: LayerNorm each row with (g, b); mode 2: affine y = x*g + b (folded BatchNorm). act == 1 applies SiLU.
template <int K, int TT>
__device__ void block_load_k(const float* __restrict__ src, const float* g, const float* b, float eps, int act,
                             float* xs, float* red, int mode = 1) {
  constexpr int K4 = K / 4;
  constexpr int PER = (K4 + 255) / 256;          // float4 per thread per row (blockDim == 256)
  constexpr int PK = (K == D) ? K / 256 : 1;     // normalization only ever runs on D-wide rows
  float v[2 * TT];
  float4 buf[TT][PER];
  float gv[PK], bv[PK];
#pragma unroll
  for (int i = 0; i < 2 * TT; ++i) v[i] = 0.f;
  if (g != nullptr) {
#pragma unroll
    for (int j = 0; j < PK; ++j) { gv[j] = g[threadIdx.x + j * 256]; bv[j] = b[threadIdx.x + j * 256]; }
  }
  const float4* s4 = reinterpret_cast<const float4*>(src);
  float4* x4 = reinterpret_cast<float4*>(xs);
#pragma unroll
  for (int t = 0; t < TT; ++t)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = threadIdx.x + j * blockDim.x;
      if (i < K4) buf[t][j] = s4[t * K4 + i];
    }
#pragma unroll
  for (int t = 0; t < TT; ++t)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = threadIdx.x + j * blockDim.x;
      if (i < K4) {
        const float4 q = buf[t][j];
        x4[t * K4 + i] = q;
        v[2 * t] += q.x + q.y + q.z + q.w;
        v[2 * t + 1] += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
      }
    }
  if (g == nullptr) { __syncthreads(); return; }
  if (mode == 2) {                               // affine only: each thread rescales the elements it loaded
    __syncthreads();
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      float* row = xs + t * K;
#pragma unroll
      for (int j = 0; j < PK; ++j) {
        const int k = threadIdx.x + j * 256;
        float y = row[k] * gv[j] + bv[j];
        if (act == 1) y = silu(y);
        row[k] = y;
      }
    }
    __syncthreads();
    return;
  }
  block_reduce_arr(v, 2 * TT, red);
#pragma unroll
  for (int t = 0; t < TT; ++t) {
    const float mean = v[2 * t] / K;
    const float rstd = rsqrtf(fmaxf(v[2 * t + 1] / K - mean * mean, 0.f) + eps);
    float* row = xs + t * K;
#pragma unroll
    for (int j = 0; j < PK; ++j) {
      const int k = threadIdx.x + j * 256;
      float y = (row[k] - mean) * rstd * gv[j] + bv[j];
      if (act == 1) y = silu(y);
      row[k] = y;
    }
  }
  __syncthreads();
}

// LayerNorm rows of xs (already in shared memory) in place.
__device__ void block_ln_inplace(float* xs, int T, int K, const float* g, const float* b, float eps, int act, float* red) {
  float v[2 * TMAX];
#pragma unroll
  for (int i = 0; i < 2 * TMAX; ++i) v[i] = 0.f;
  for (int t = 0; t < T; ++t)
    for (int k = threadIdx.x; k < K; k += blockDim.x) { const float x = xs[t * K + k]; v[2 * t] += x; v[2 * t + 1] += x * x; }
  block_reduce_arr(v, 2 * T, red);
  for (int t = 0; t < T; ++t) {
    const float mean = v[2 * t] / K;
    const float rstd = rsqrtf(fmaxf(v[2 * t + 1] / K - mean * mean, 0.f) + eps);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
      float y = (xs[t * K + k] - mean) * rstd * g[k] + b[k];
      if (act == 1) y = silu(y);
      xs[t * K + k] = y;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

template <int QW>
__device__ void prefetch_layer(const LayerParams& P, int gtid, int nthreads) {
  const void* mats[8] = {P.w_ff1_1, P.w_ff1_2, P.w_qkv, P.w_o, P.w_pw1, P.w_pw2, P.w_ff2_1, P.w_ff2_2};
  const int nel[8] = {DFF * D, D * DFF, 3 * D * D, D * D, 2 * D * D, D * D, DFF * D, D * DFF};
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const char* base = reinterpret_cast<const char*>(mats[m]);
    const int bytes = QW == 0 ? nel[m] * 2 : (QW == 1 ? nel[m] : nel[m] / 2);
    for (int i = gtid; i < bytes / 128; i += nthreads) prefetch_l2(base + (size_t)i * 128);
  }
}

__device__ __forceinline__ int ring_slot(int head_ring, int j) { int s = head_ring + j; return s >= CACHE ? s - CACHE : s; }

// Split-K attention (flash-decoding style). Item (h, t, s): keys [s*per, (s+1)*per) of activation row t
// (stream b = t / Tq, frame tq = t % Tq), head h. Writes an UNNORMALISED partial: max m, l = sum exp(score - m),
// o[d] = sum exp(score - m) * v[d]. S5 merges the S partials while loading its input (no extra barrier).
template <int TT>
__device__ void attention_split(const MKArgs& a, const LayerParams& P, const float* kvK, const float* kvV,
                                int head_ring, int h, int t, int s, int S, float* scratch, const int* mp) {
  const int Tq = a.T, NK = CACHE + Tq;
  const int b = t / Tq;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
  const int per = (NK + S - 1) / S;
  const int j0 = s * per;
  const int nkeys = max(0, min(NK, j0 + per) - j0);
  const int item = (h * TT + t) * S + s;
  float* qu = scratch;
  float* qv = scratch + DK;
  float* sc = scratch + 2 * DK;
  float* part = sc + NKEY_PAD;
  float* bc = part + blockDim.x;                      // broadcast m, l
  const float* newrow = a.qkv + (size_t)(b * Tq) * 3 * D;   // this stream's new frames
  if (threadIdx.x < DK) {
    const float qd = a.qkv[t * 3 * D + h * DK + threadIdx.x];
    qu[threadIdx.x] = qd + P.pos_u[h * DK + threadIdx.x];
    qv[threadIdx.x] = qd + P.pos_v[h * DK + threadIdx.x];
  }
  __syncthreads();
  {
    const int kq = lane >> 3, sub = lane & 7;          // 4 keys per warp per round, 8 lanes per key
    for (int base = warp * 4; base < nkeys; base += wpb * 4) {
      const int jj = base + kq, j = j0 + jj;
      const int code = (jj < nkeys) ? mp[t * NK + j] : MASKED;      // shared memory: no global round trip
      const bool valid = code != MASKED;
      float v = 0.f;
      if (valid) {
        const float* krow = ((j < CACHE) ? kvK + ring_slot(head_ring, j) * D : newrow + (j - CACHE) * 3 * D + D) + h * DK;
        const float* prow = (code >= 0) ? P.p + ((size_t)h * a.npos + code) * DK : nullptr;
#pragma unroll
        for (int c = 0; c < DK / 64; ++c) {
          const int o = c * 64 + sub * 8;
          const float4 qu0 = *reinterpret_cast<const float4*>(qu + o), qu1 = *reinterpret_cast<const float4*>(qu + o + 4);
          const float4 k0 = *reinterpret_cast<const float4*>(krow + o), k1 = *reinterpret_cast<const float4*>(krow + o + 4);
          v += qu0.x * k0.x + qu0.y * k0.y + qu0.z * k0.z + qu0.w * k0.w + qu1.x * k1.x + qu1.y * k1.y + qu1.z * k1.z + qu1.w * k1.w;
          if (prow) {
            const float4 qv0 = *reinterpret_cast<const float4*>(qv + o), qv1 = *reinterpret_cast<const float4*>(qv + o + 4);
            const float4 p0 = *reinterpret_cast<const float4*>(prow + o), p1 = *reinterpret_cast<const float4*>(prow + o + 4);
            v += qv0.x * p0.x + qv0.y * p0.y + qv0.z * p0.z + qv0.w * p0.w + qv1.x * p1.x + qv1.y * p1.y + qv1.z * p1.z + qv1.w * p1.w;
          }
        }
      }
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (sub == 0 && jj < nkeys) sc[jj] = valid ? v * a.att_scale : NEG_INF;
    }
  }
  __syncthreads();
  if (warp == 0) {
    float m = NEG_INF;
    for (int jj = lane; jj < nkeys; jj += 32) m = fmaxf(m, sc[jj]);
    m = warp_max(m);
    float l = 0.f;
    for (int jj = lane; jj < nkeys; jj += 32) {
      const float e = (m == NEG_INF || sc[jj] == NEG_INF) ? 0.f : __expf(sc[jj] - m);
      sc[jj] = e;
      l += e;
    }
    l = warp_sum(l);
    if (lane == 0) { bc[0] = m; bc[1] = l; }
  }
  __syncthreads();
  const int d = threadIdx.x % DK, g = threadIdx.x / DK, G = blockDim.x / DK;
  float o = 0.f;
#pragma unroll 4
  for (int jj = g; jj < nkeys; jj += G) {
    const int j = j0 + jj;
    const float* vrow = ((j < CACHE) ? kvV + ring_slot(head_ring, j) * D : newrow + (j - CACHE) * 3 * D + 2 * D) + h * DK;
    o += sc[jj] * vrow[d];
  }
  part[g * DK + d] = o;
  __syncthreads();
  if (threadIdx.x < DK) {
    float acc = 0.f;
    for (int gg = 0; gg < G; ++gg) acc += part[gg * DK + threadIdx.x];
    a.hbuf[(size_t)item * DK + threadIdx.x] = acc;  // partial o   (hbuf is free between S3 and S6)
  }
  if (threadIdx.x == 0) { a.att[2 * item] = bc[0]; a.att[2 * item + 1] = bc[1]; }   // partial m, l
  __syncthreads();
}

// Merge the S attention partials into xs[TT][D] (normalised), every block redundantly; replaces S5's input load.
// Outputs are handled 4 per thread at a time with all their partial loads issued before any arithmetic.
template <int TT>
__device__ void attn_combine(const MKArgs& a, int S, float* xs) {
  constexpr int PER = (TT * D + 255) / 256;          // outputs per thread (blockDim = 256)
  constexpr int CH = PER < 4 ? PER : 4;
#pragma unroll 1
  for (int p0 = 0; p0 < PER; p0 += CH) {
    float mv[CH][4], lv[CH][4], ov[CH][4];
#pragma unroll
    for (int p = 0; p < CH; ++p) {
      const int idx = threadIdx.x + (p0 + p) * 256;
      const int t = idx / D, hd = idx % D, h = hd / DK, d = hd % DK;
      const int item0 = (h * TT + t) * S;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (idx < TT * D && s < S) {
          mv[p][s] = a.att[2 * (item0 + s)];
          lv[p][s] = a.att[2 * (item0 + s) + 1];
          ov[p][s] = a.hbuf[(size_t)(item0 + s) * DK + d];
        } else {
          mv[p][s] = NEG_INF; lv[p][s] = 0.f; ov[p][s] = 0.f;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < CH; ++p) {
      const int idx = threadIdx.x + (p0 + p) * 256;
      if (idx < TT * D) {
        float M = NEG_INF;
#pragma unroll
        for (int s = 0; s < 4; ++s) M = fmaxf(M, mv[p][s]);
        float L = 0.f, o = 0.f;
        if (M != NEG_INF) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float w = (mv[p][s] == NEG_INF) ? 0.f : __expf(mv[p][s] - M);
            L += w * lv[p][s];
            o += w * ov[p][s];
          }
        }
        xs[idx] = (L > 0.f) ? o / L : 0.f;          // all keys masked -> zeros (NeMo semantics)
      }
    }
  }
  __syncthreads();
}

#define STAMP(idx) do { if (a.timers && blockIdx.x == 0 && threadIdx.x == 0) a.timers[(idx)] = gtimer(); } while (0)
#define PSTAMP(stage, k) do { if (a.ptimers && blockIdx.x == 0 && threadIdx.x == 0) a.ptimers[((l) * NSTAGE + (stage)) * 2 + (k)] = gtimer(); } while (0)

// ------------------------------------------------------------------------------------------- multi-row GEMV
// A warp computes R rows at once with every weight load (and the rows' epilogue operands, via pre(r)) issued before
// the first FMA, so a stage pays ~one DRAM round trip. PAIR: work item = channel c needing rows c and c+D.
//   QW=0  FP16: 8 weights per 16-byte load
//   QW=1  INT8: 16 weights per 16-byte load, per-row scale applied after the warp reduction
//   QW=2  INT4: 16 weights per 8-byte load (nibble = q + 8), per-(row, 128-group) scale applied per lane
template <int N_> struct Ops { float v[N_]; };

template <int K, int R, int PAIR, int TT, int QW, typename Pre, typename Epi>
__device__ __forceinline__ void gemv_rows(const void* __restrict__ Wv, const float* __restrict__ Sc, int N, const float* xs,
                                          int gwarp, int nwarps, int lane, bool contig, Pre pre, Epi epi) {
  constexpr int EPL = QW == 0 ? 8 : 16;            // weights per lane per load
  constexpr int IT = K / (32 * EPL);
  constexpr int NQ = PAIR ? 2 : 1;
  constexpr int NG = K / QG;                       // INT4 groups per row
  static_assert(IT >= 1, "row too short for this precision");
  const char* W = reinterpret_cast<const char*>(Wv);
  const int di = contig ? 1 : nwarps;
  for (int base = contig ? gwarp * R : gwarp; base < N; base += R * nwarps) {
    uint4 w[R][NQ][IT];
    float scl[R][NQ][QW == 2 ? IT : 1];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int r = base + i * di;
      if (r < N) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          const size_t row = (size_t)(r + q * D);
#pragma unroll
          for (int it = 0; it < IT; ++it) {
            const int k = lane * EPL + it * 32 * EPL;
            if constexpr (QW == 2) {
              const uint2 u = __ldg(reinterpret_cast<const uint2*>(W + (row * K + k) / 2));
              w[i][q][it] = make_uint4(u.x, u.y, 0u, 0u);
              scl[i][q][it] = __ldg(Sc + row * NG + k / QG);
            } else {
              w[i][q][it] = __ldg(reinterpret_cast<const uint4*>(W + (row * K + k) * (QW == 1 ? 1 : 2)));
            }
          }
          if constexpr (QW == 1) scl[i][q][0] = __ldg(Sc + row);
          if constexpr (QW == 0) scl[i][q][0] = 1.f;
        }
      }
    }
    decltype(pre(0)) ops[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int r = base + i * di;
      if (r < N) ops[i] = pre(r);
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int r = base + i * di;
      if (r < N) {                                   // warp-uniform condition
        float acc[NQ][TT];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
          for (int t = 0; t < TT; ++t) acc[q][t] = 0.f;
#pragma unroll
          for (int it = 0; it < IT; ++it) {
            float wf[EPL];
            if constexpr (QW == 2) {
              const uint32_t wd[2] = {w[i][q][it].x, w[i][q][it].y};
#pragma unroll
              for (int e = 0; e < 16; ++e) wf[e] = (float)((int)((wd[e >> 3] >> (4 * (e & 7))) & 0xFu) - 8);
            } else if constexpr (QW == 1) {
              const signed char* qb = reinterpret_cast<const signed char*>(&w[i][q][it]);
#pragma unroll
              for (int e = 0; e < EPL; ++e) wf[e] = (float)qb[e];
            } else {
              const half2* w2 = reinterpret_cast<const half2*>(&w[i][q][it]);
#pragma unroll
              for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(w2[e]); wf[2 * e] = f.x; wf[2 * e + 1] = f.y; }
            }
            const int k = lane * EPL + it * 32 * EPL;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
              const float4* xr = reinterpret_cast<const float4*>(xs + t * K + k);
              float part = 0.f;
#pragma unroll
              for (int e4 = 0; e4 < EPL / 4; ++e4) {
                const float4 xv = xr[e4];
                part += wf[4 * e4] * xv.x + wf[4 * e4 + 1] * xv.y + wf[4 * e4 + 2] * xv.z + wf[4 * e4 + 3] * xv.w;
              }
              if constexpr (QW == 2) acc[q][t] += part * scl[i][q][it];
              else acc[q][t] += part;
            }
          }
#pragma unroll
          for (int t = 0; t < TT; ++t) {
            acc[q][t] = warp_sum(acc[q][t]);
            if constexpr (QW != 2) acc[q][t] *= scl[i][q][0];
          }
        }
        epi(r, acc[0], acc[NQ - 1], ops[i]);
      }
    }
  }
}

// causal 3x3 stride-2 convolution of one input plane [H][W] at output (t, f)
__device__ __forceinline__ float cconv3(const float* in, int H, int W, const float* w9, int t, int f) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int r = 2 * t + i - 2;
    if (r < 0 || r >= H) continue;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int c = 2 * f + j - 2;
      if (c >= 0 && c < W) acc += w9[i * 3 + j] * in[r * W + c];
    }
  }
  return acc;
}

// pointwise CxC conv + bias + ReLU over P positions per stream. Work item = (stream, 4 output channels); the 4
// weight rows go to shared memory (wsh, 4*C floats), threads run over positions. stage_in: copy the stream's input
// [C][P] to shared memory first (xsh). out_tr: write [b][pos / F3][co * F3 + pos % F3] (the Linear's input layout)
// instead of [b][co][pos].
__device__ void pe_pointwise(const float* in, const float* W, const float* bias, float* out, int C, int P, int B,
                             bool stage_in, int out_tr_F3, float* wsh, float* xsh) {
  const int groups = C / 4;
  for (int it = blockIdx.x; it < B * groups; it += gridDim.x) {
    const int b = it / groups, co0 = (it - b * groups) * 4;
    const float* src = in + (size_t)b * C * P;
    __syncthreads();
    for (int k = threadIdx.x; k < 4 * C; k += blockDim.x) wsh[k] = W[(size_t)(co0 + k / C) * C + (k % C)];
    if (stage_in)
      for (int k = threadIdx.x; k < C * P; k += blockDim.x) xsh[k] = src[k];
    __syncthreads();
    const float* x = stage_in ? xsh : src;
    for (int pos = threadIdx.x; pos < P; pos += blockDim.x) {
      float acc0 = bias[co0], acc1 = bias[co0 + 1], acc2 = bias[co0 + 2], acc3 = bias[co0 + 3];
#pragma unroll 8
      for (int ci = 0; ci < C; ++ci) {
        const float v = x[(size_t)ci * P + pos];
        acc0 += wsh[ci] * v; acc1 += wsh[C + ci] * v; acc2 += wsh[2 * C + ci] * v; acc3 += wsh[3 * C + ci] * v;
      }
      const float r[4] = {fmaxf(acc0, 0.f), fmaxf(acc1, 0.f), fmaxf(acc2, 0.f), fmaxf(acc3, 0.f)};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int co = co0 + k;
        if (out_tr_F3) {
          const int tk = pos / out_tr_F3, f = pos - tk * out_tr_F3;
          out[((size_t)b * (P / out_tr_F3) + tk) * C * out_tr_F3 + co * out_tr_F3 + f] = r[k];
        } else {
          out[((size_t)b * C + co) * P + pos] = r[k];
        }
      }
    }
  }
}

// Pre-encode for all B streams; ends with the layer input in a.resid0 (rows b * TQ + frame). 5 grid barriers.
template <int TT, int TQ>
__device__ void pre_encode_stages(const MKArgs& a, float* xs, float* red, float* wsh, int gtid, int nthreads,
                                  int gwarp, int nwarps, int lane) {
  cg::grid_group grid = cg::this_grid();
  const PreParams& p = *a.pre;
  constexpr int B = TT / TQ;
  const int C = p.C;
  {                                                   // P1: conv 1 -> C + ReLU
    const int plane = p.T1 * p.F1, total = B * C * plane;
    for (int i = gtid; i < total; i += nthreads) {
      const int b = i / (C * plane), r = i - b * C * plane, c = r / plane, q = r - c * plane, t = q / p.F1, f = q - t * p.F1;
      const float v = p.b0[c] + cconv3(p.mel + (size_t)b * p.Tin * p.F, p.Tin, p.F, p.w0 + c * 9, t, f);
      p.a0[i] = fmaxf(v, 0.f);
    }
  }
  grid.sync();
  {                                                   // P2: depthwise 3x3 s2
    const int plane = p.T2 * p.F2, total = B * C * plane, in_plane = p.T1 * p.F1;
    for (int i = gtid; i < total; i += nthreads) {
      const int bc = i / plane, q = i - bc * plane, t = q / p.F2, f = q - t * p.F2, c = bc % C;
      p.a1[i] = p.b1[c] + cconv3(p.a0 + (size_t)bc * in_plane, p.T1, p.F1, p.w1 + c * 9, t, f);
    }
  }
  grid.sync();
  pe_pointwise(p.a1, p.p1, p.pb1, p.a2, C, p.T2 * p.F2, B, false, 0, wsh, xs);   // P3: pointwise + ReLU
  grid.sync();
  {                                                   // P4: depthwise 3x3 s2, only the frames that are kept
    const int TK = p.T3 - p.drop, plane = TK * p.F3, total = B * C * plane, in_plane = p.T2 * p.F2;
    for (int i = gtid; i < total; i += nthreads) {
      const int bc = i / plane, q = i - bc * plane, tk = q / p.F3, f = q - tk * p.F3, c = bc % C;
      p.a3[i] = p.b2[c] + cconv3(p.a2 + (size_t)bc * in_plane, p.T2, p.F2, p.w2 + c * 9, p.drop + tk, f);
    }
  }
  grid.sync();
  {                                                   // P5: pointwise + ReLU -> [b][frame][c * F3 + f]
    const int P = (p.T3 - p.drop) * p.F3;
    pe_pointwise(p.a3, p.p2, p.pb2, p.a4, C, P, B, C * P <= XS_FLOATS(TT), p.F3, wsh, xs);
  }
  grid.sync();
  // P6: output Linear (C*F3 -> D) for every kept frame of every stream, FP16 weights, x xscale
  block_load_k<PE_K, TT>(p.a4, nullptr, nullptr, 0.f, 0, xs, red);
  gemv_rows<PE_K, 1, 0, TT, 0>(p.w_out, nullptr, D, xs, gwarp, nwarps, lane, false,
    [&](int r) { Ops<1> o; o.v[0] = p.b_out[r]; return o; },
    [&](int r, float* acc, float*, const Ops<1>& o) {
      if (lane == 0) for (int t = 0; t < TT; ++t) a.resid0[t * D + r] = (acc[t] + o.v[0]) * p.xscale;
    });
}

template <int TT, int TQ, int QW, bool PRE>
__device__ __forceinline__ void mk_body(const MKArgs& a, const int cache_len) {
  cg::grid_group grid = cg::this_grid();
  extern __shared__ float smem[];
  float* xs = smem;                           // XS_FLOATS(TT) floats
  float* red = xs + XS_FLOATS(TT);            // 2*TT*32 floats
  float* attw = red + 2 * TT * 32;            // 1024 floats attention scratch
  int* mp = reinterpret_cast<int*>(attw + 1024);   // [TT][CACHE+TQ]: pidx, or MASKED for masked keys
  constexpr int B = TT / TQ;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
  const int gwarp = blockIdx.x * wpb + warp, nwarps = gridDim.x * wpb;
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x, nthreads = gridDim.x * blockDim.x;
  constexpr int T = TT;
  const int L = a.n_layers;
  const int S_att = max(1, min(4, (int)gridDim.x / (NH * TT)));   // attention key splits
  const int head_ring = *a.ring_head;
  // ring head of stream b (shared, or per stream for continuous batching)
  auto head_of = [&](int b) -> int { return a.stream_heads ? a.stream_heads[b] : head_ring; };
  const bool do_l2pf = (a.flags & 1) != 0, fuse_ln = (a.flags & 2) != 0;
  const bool contig = (a.flags & 8) != 0;
  const int cn_mode = (a.flags & 128) ? 2 : 1;
  const size_t kv_sstride = (size_t)L * 2 * CACHE * D, cc_sstride = (size_t)L * D * KC, xr_sstride = (size_t)L * CACHE * D;

  STAMP(0);
  {
    const int NK = CACHE + TQ;
    for (int i = threadIdx.x; i < TT * NK; i += blockDim.x) {
      const int t = i / NK, jj = i - t * NK, b = t / TQ, tq = t - b * TQ;
      const int cl = a.stream_cache_len ? a.stream_cache_len[b] : cache_len;
      const int invalid = CACHE - min(cl, CACHE);                             // oldest slots not yet filled
      const bool masked = a.mask ? (a.mask[tq * NK + jj] != 0) : (jj < invalid);
      mp[i] = masked ? MASKED : a.pidx[tq * NK + jj];
    }
  }
  if (do_l2pf) prefetch_layer<QW>(a.layers[0], gtid, nthreads);
  if constexpr (PRE && TT <= 4) {                  // x_in = mel chunk (possibly zero-copy host memory)
    const int n = B * a.pre->Tin * a.pre->F;
    for (int i = gtid; i < n; i += nthreads) a.pre->mel[i] = a.x_in[i];
    grid.sync();
    pre_encode_stages<TT, TQ>(a, xs, red, attw, gtid, nthreads, gwarp, nwarps, lane);
  } else {
    for (int i = gtid; i < T * D; i += nthreads) a.resid0[i] = a.x_in[i];
  }
  grid.sync(); STAMP(1);
  float* resid = a.resid0;
  float* resid_next = a.resid1;

  for (int l = 0; l < L; ++l) {
    const LayerParams& P = a.layers[l];
    float* kvK0 = a.kv + (size_t)l * 2 * CACHE * D;     // stream 0; stream b adds b * kv_sstride
    float* cc0 = a.conv_cache + (size_t)l * D * KC;
    const int ts = 2 + l * NSTAGE;
    if (do_l2pf && l + 1 < L) prefetch_layer<QW>(a.layers[l + 1], gtid, nthreads);

    // S1: [LN_out of the previous layer, if fused] + LN_ff1 + FFN1 up + SiLU
    if (fuse_ln && l > 0) {
      block_load_k<D, TT>(resid, a.layers[l - 1].ln_out_g, a.layers[l - 1].ln_out_b, a.eps, 0, xs, red);
      for (int i = gtid; i < T * D; i += nthreads) resid_next[i] = xs[i];
      block_ln_inplace(xs, T, D, P.ln_ff1_g, P.ln_ff1_b, a.eps, 0, red);
      float* tmp = resid; resid = resid_next; resid_next = tmp;
    } else {
      block_load_k<D, TT>(resid, P.ln_ff1_g, P.ln_ff1_b, a.eps, 0, xs, red);
    }
    PSTAMP(0, 0);
    gemv_rows<D, RUP, 0, TT, QW>(P.w_ff1_1, P.s_ff1_1, DFF, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1> o; o.v[0] = P.b_ff1_1[r]; return o; },
      [&](int r, float* acc, float*, const Ops<1>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) a.hbuf[t * DFF + r] = silu(acc[t] + o.v[0]);
      });
    PSTAMP(0, 1);
    grid.sync(); STAMP(ts + 0);

    // S2: FFN1 down; resid += fc * out
    block_load_k<DFF, TT>(a.hbuf, nullptr, nullptr, a.eps, 0, xs, red);
    PSTAMP(1, 0);
    gemv_rows<DFF, 1, 0, TT, QW>(P.w_ff1_2, P.s_ff1_2, D, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1 + TT> o; o.v[0] = P.b_ff1_2[r]; for (int t = 0; t < TT; ++t) o.v[1 + t] = resid[t * D + r]; return o; },
      [&](int r, float* acc, float*, const Ops<1 + TT>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) resid[t * D + r] = o.v[1 + t] + a.fc_factor * (acc[t] + o.v[0]);
      });
    PSTAMP(1, 1);
    grid.sync(); STAMP(ts + 1);

    // S3: LN_att + Q|K|V
    block_load_k<D, TT>(resid, P.ln_att_g, P.ln_att_b, a.eps, 0, xs, red);
    if (a.xring) {                                  // keep NeMo's cache format alongside (slots of the oldest frames)
      float* xr0 = a.xring + (size_t)l * CACHE * D;
      for (int i = gtid; i < T * D; i += nthreads) {
        const int t = i / D, b = t / TQ, tq = t - b * TQ;
        xr0[b * xr_sstride + ((head_of(b) + tq) % CACHE) * D + (i % D)] = xs[i];
      }
    }
    PSTAMP(2, 0);
    gemv_rows<D, RUP, 0, TT, QW>(P.w_qkv, P.s_qkv, 3 * D, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1> o; o.v[0] = P.b_qkv[r]; return o; },
      [&](int r, float* acc, float*, const Ops<1>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) a.qkv[t * 3 * D + r] = acc[t] + o.v[0];
      });
    PSTAMP(2, 1);
    grid.sync(); STAMP(ts + 2);

    // S4: attention core
    PSTAMP(3, 0);
    for (int it = blockIdx.x; it < NH * T * S_att; it += gridDim.x) {
      const int s_ = it % S_att, ht = it / S_att, t = ht % T;
      const float* kvK = kvK0 + (size_t)(t / TQ) * kv_sstride;
      attention_split<TT>(a, P, kvK, kvK + (size_t)CACHE * D, head_of(t / TQ), ht / T, t, s_, S_att, attw, mp);
    }
    PSTAMP(3, 1);
    grid.sync(); STAMP(ts + 3);

    // S5: output projection; resid += out; commit new K/V into the oldest ring slots
    attn_combine<TT>(a, S_att, xs);
    PSTAMP(4, 0);
    gemv_rows<D, 1, 0, TT, QW>(P.w_o, P.s_o, D, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1 + TT> o; o.v[0] = P.b_o[r]; for (int t = 0; t < TT; ++t) o.v[1 + t] = resid[t * D + r]; return o; },
      [&](int r, float* acc, float*, const Ops<1 + TT>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) resid[t * D + r] = o.v[1 + t] + acc[t] + o.v[0];
      });
    for (int i = gtid; i < T * D; i += nthreads) {
      const int t = i / D, d = i % D, b = t / TQ, tq = t - b * TQ, slot = (head_of(b) + tq) % CACHE;
      float* kvK = kvK0 + (size_t)b * kv_sstride;
      kvK[slot * D + d] = a.qkv[t * 3 * D + D + d];
      kvK[(size_t)CACHE * D + slot * D + d] = a.qkv[t * 3 * D + 2 * D + d];
    }
    PSTAMP(4, 1);
    grid.sync(); STAMP(ts + 4);

    // S6: conv module part 1 (per-channel, owned by one warp): PW1 rows c and c+D, GLU, causal DW conv per stream
    block_load_k<D, TT>(resid, P.ln_conv_g, P.ln_conv_b, a.eps, 0, xs, red);
    PSTAMP(5, 0);
    gemv_rows<D, 1, 1, TT, QW>(P.w_pw1, P.s_pw1, D, xs, gwarp, nwarps, lane, contig,
      [&](int c) {                                    // b_pw1 (a, gate), b_dw, w_dw[KS], conv cache[B][KC]
        Ops<3 + KS + B * KC> o;
        o.v[0] = P.b_pw1[c]; o.v[1] = P.b_pw1[c + D]; o.v[2] = P.b_dw[c];
#pragma unroll
        for (int j = 0; j < KS; ++j) o.v[3 + j] = P.w_dw[c * KS + j];
#pragma unroll
        for (int b = 0; b < B; ++b)
#pragma unroll
          for (int j = 0; j < KC; ++j) o.v[3 + KS + b * KC + j] = cc0[b * cc_sstride + c * KC + j];
        return o;
      },
      [&](int c, float* ga, float* gb, const Ops<3 + KS + B * KC>& o) {
        if (lane == 0) {
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float hist[KC + TQ];
#pragma unroll
            for (int j = 0; j < KC; ++j) hist[j] = o.v[3 + KS + b * KC + j];
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) {
              const int t = b * TQ + tq;
              hist[KC + tq] = (ga[t] + o.v[0]) / (1.f + __expf(-(gb[t] + o.v[1])));   // GLU
            }
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) {
              float acc = o.v[2];
#pragma unroll
              for (int j = 0; j < KS; ++j) acc += o.v[3 + j] * hist[tq + j];
              a.ybuf[(b * TQ + tq) * D + c] = acc;
            }
#pragma unroll
            for (int j = 0; j < KC; ++j) cc0[b * cc_sstride + c * KC + j] = hist[TQ + j];   // last KC of [cache | new]
          }
        }
      });
    PSTAMP(5, 1);
    grid.sync(); STAMP(ts + 5);

    // S7: conv module part 2: norm(y) + SiLU -> PW2; resid += out
    block_load_k<D, TT>(a.ybuf, P.ln_cn_g, P.ln_cn_b, a.eps, 1, xs, red, cn_mode);
    PSTAMP(6, 0);
    gemv_rows<D, 1, 0, TT, QW>(P.w_pw2, P.s_pw2, D, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1 + TT> o; o.v[0] = P.b_pw2[r]; for (int t = 0; t < TT; ++t) o.v[1 + t] = resid[t * D + r]; return o; },
      [&](int r, float* acc, float*, const Ops<1 + TT>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) resid[t * D + r] = o.v[1 + t] + acc[t] + o.v[0];
      });
    PSTAMP(6, 1);
    grid.sync(); STAMP(ts + 6);

    // S8: LN_ff2 + FFN2 up + SiLU
    block_load_k<D, TT>(resid, P.ln_ff2_g, P.ln_ff2_b, a.eps, 0, xs, red);
    PSTAMP(7, 0);
    gemv_rows<D, RUP, 0, TT, QW>(P.w_ff2_1, P.s_ff2_1, DFF, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1> o; o.v[0] = P.b_ff2_1[r]; return o; },
      [&](int r, float* acc, float*, const Ops<1>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) a.hbuf[t * DFF + r] = silu(acc[t] + o.v[0]);
      });
    PSTAMP(7, 1);
    grid.sync(); STAMP(ts + 7);

    // S9: FFN2 down; resid += fc * out
    block_load_k<DFF, TT>(a.hbuf, nullptr, nullptr, a.eps, 0, xs, red);
    PSTAMP(8, 0);
    gemv_rows<DFF, 1, 0, TT, QW>(P.w_ff2_2, P.s_ff2_2, D, xs, gwarp, nwarps, lane, contig,
      [&](int r) { Ops<1 + TT> o; o.v[0] = P.b_ff2_2[r]; for (int t = 0; t < TT; ++t) o.v[1 + t] = resid[t * D + r]; return o; },
      [&](int r, float* acc, float*, const Ops<1 + TT>& o) {
        if (lane == 0) for (int t = 0; t < T; ++t) resid[t * D + r] = o.v[1 + t] + a.fc_factor * (acc[t] + o.v[0]);
      });
    PSTAMP(8, 1);
    grid.sync(); STAMP(ts + 8);

    // S10: LN_out -> next residual (ping-pong). When fused, the next layer's S1 applies it; the last layer still runs it.
    if (!fuse_ln || l + 1 == L) {
      block_load_k<D, TT>(resid, P.ln_out_g, P.ln_out_b, a.eps, 0, xs, red);
      float* dst = (fuse_ln) ? a.x_out : resid_next;
      for (int i = gtid; i < T * D; i += nthreads) dst[i] = xs[i];
      grid.sync();
      if (!fuse_ln) { float* tmp = resid; resid = resid_next; resid_next = tmp; }
    }
    STAMP(ts + 9);
  }

  if (!fuse_ln)
    for (int i = gtid; i < T * D; i += nthreads) a.x_out[i] = resid[i];
  if (gtid == 0) *a.ring_head = (head_ring + TQ) % CACHE;
  if (a.stream_heads && gtid > 0 && gtid <= B) a.stream_heads[gtid - 1] = (a.stream_heads[gtid - 1] + TQ) % CACHE;
  STAMP(2 + L * NSTAGE);
}

// Persistent mode (flag bit4): launched once, stays resident. Thread 0 of block 0 polls a mailbox in mapped
// (zero-copy) host memory and relays the command into device memory (ring_head[1..3]).
//   spin wait (default): every other block waits in grid.sync() -> SMs stay busy, lowest wake-up latency
//   low-power wait (flag bit6): every block's thread 0 polls the relayed word with __nanosleep(poll_ns) between
//   polls (block 0 also sleeps between PCIe polls) -> SMs mostly idle while waiting, slower wake-up
// Host protocol: write x_in, cache_len, cmd, then seq += 1; the kernel runs the step and sets done = seq.
template <int TT, int TQ, int QW, bool PRE>
__device__ void mk_persistent(const MKArgs& a) {
  cg::grid_group grid = cg::this_grid();
  volatile int* mb = a.mbox;                        // host memory: {seq, cmd, done, cache_len}
  volatile int* cmdv = a.ring_head + 1;             // device memory: {seq, cmd, cache_len}
  const bool sleepy = (a.flags & 64) != 0;
  const unsigned ns = (unsigned)max(a.poll_ns, 0);
  __shared__ int s_cmd[3];
  int last = 0;
  while (true) {
    if (threadIdx.x == 0) {
      if (blockIdx.x == 0) {
        int sq;
        while ((sq = mb[0]) == last) { if (sleepy && ns) __nanosleep(ns); }
        __threadfence_system();
        cmdv[1] = mb[1]; cmdv[2] = mb[3];
        __threadfence();
        cmdv[0] = sq;
        __threadfence();
      } else if (sleepy) {
        while (cmdv[0] == last) { if (ns) __nanosleep(ns); }
        __threadfence();
      }
    }
    if (sleepy) __syncthreads(); else grid.sync();
    if (threadIdx.x == 0) { s_cmd[0] = cmdv[0]; s_cmd[1] = cmdv[1]; s_cmd[2] = cmdv[2]; }
    __syncthreads();
    const int seq = s_cmd[0], cmd = s_cmd[1], cl = s_cmd[2];
    if (cmd == 2) break;
    last = seq;
    mk_body<TT, TQ, QW, PRE>(a, cl);
    grid.sync();                                    // all output and state writes done
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      __threadfence_system();
      mb[2] = seq;
    }
  }
}

template <int TT, int TQ, int QW, bool PRE>
__device__ __forceinline__ void mk_entry(const MKArgs& a) {
  if (a.flags & 16) mk_persistent<TT, TQ, QW, PRE>(a);
  else mk_body<TT, TQ, QW, PRE>(a, a.cache_len);
}

// Kernel instantiations: (rows TT, frames per stream TQ, weight format QW); the _p variants also run the pre-encode
// (separate kernels, so the plain ones keep their register allocation)
#define MKK(TT, TQ, QW) \
  extern "C" __global__ void __launch_bounds__(256, 1) mk_kernel_##TT##_##TQ##_##QW(MKArgs a) { mk_entry<TT, TQ, QW, false>(a); }
#define MKKP(TT, TQ, QW) \
  extern "C" __global__ void __launch_bounds__(256, 1) mk_kernel_##TT##_##TQ##_##QW##p(MKArgs a) { mk_entry<TT, TQ, QW, true>(a); }
MKK(1, 1, 0)
MKK(2, 2, 0) MKK(2, 2, 1) MKK(2, 2, 2)
MKK(4, 2, 0) MKK(4, 2, 1) MKK(4, 2, 2)
MKK(4, 4, 0)
MKKP(2, 2, 0) MKKP(2, 2, 1) MKKP(2, 2, 2) MKKP(4, 2, 0)
#if MK_TMAX >= 8
MKK(8, 2, 0) MKK(8, 2, 1) MKK(8, 2, 2)
#endif

struct KEntry { int TT, TQ, code; const void* fn; };     // code = QW + 8 * pre-encode
static const KEntry KTAB[] = {
  {1, 1, 0, (const void*)mk_kernel_1_1_0},
  {2, 2, 0, (const void*)mk_kernel_2_2_0}, {2, 2, 1, (const void*)mk_kernel_2_2_1}, {2, 2, 2, (const void*)mk_kernel_2_2_2},
  {4, 2, 0, (const void*)mk_kernel_4_2_0}, {4, 2, 1, (const void*)mk_kernel_4_2_1}, {4, 2, 2, (const void*)mk_kernel_4_2_2},
  {4, 4, 0, (const void*)mk_kernel_4_4_0},
  {2, 2, 8, (const void*)mk_kernel_2_2_0p}, {2, 2, 9, (const void*)mk_kernel_2_2_1p}, {2, 2, 10, (const void*)mk_kernel_2_2_2p},
  {4, 2, 8, (const void*)mk_kernel_4_2_0p},
#if MK_TMAX >= 8
  {8, 2, 0, (const void*)mk_kernel_8_2_0}, {8, 2, 1, (const void*)mk_kernel_8_2_1}, {8, 2, 2, (const void*)mk_kernel_8_2_2},
#endif
};

static const void* kernel_for(int TT, int TQ, int code) {
  for (const KEntry& e : KTAB)
    if (e.TT == TT && e.TQ == TQ && e.code == code) return e.fn;
  return nullptr;
}

static int qw_of(int flags) { return (flags & 256) ? 2 : ((flags & 32) ? 1 : 0); }

// ------------------------------------------------------------------------------------------- host API (ctypes)
extern "C" int mk_smem_bytes_tt(int TT) { return (XS_FLOATS(TT) + 2 * TT * 32 + 1024 + TT * NKEY_PAD) * (int)sizeof(float); }
extern "C" int mk_pre_params_size() { return (int)sizeof(PreParams); }
extern "C" int mk_smem_bytes(int threads) { (void)threads; return mk_smem_bytes_tt(TMAX); }
extern "C" int mk_dims(int* out) { out[0] = D; out[1] = DFF; out[2] = NH; out[3] = KS; out[4] = CACHE; out[5] = TMAX; out[6] = QG; out[7] = PE_K; return 0; }

// 0 if (TT, TQ, code = QW + 8 * pre-encode) is compiled in this library, else -1
extern "C" int mk_has_kernel(int TT, int TQ, int code) { return kernel_for(TT, TQ, code) ? 0 : -1; }

extern "C" int mk_prepare(int threads) {
  (void)threads;
  for (const KEntry& k : KTAB) {
    const int e = (int)cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, mk_smem_bytes_tt(k.TT));
    if (e) return e;
  }
  return 0;
}

extern "C" int mk_max_blocks_per_sm(int threads, int TT, int TQ, int QW, int* out) {
  const void* k = kernel_for(TT, TQ, QW);
  if (!k) return (int)cudaErrorInvalidDeviceFunction;
  return (int)cudaOccupancyMaxActiveBlocksPerMultiprocessor(out, k, threads, mk_smem_bytes_tt(TT));
}

extern "C" int mk_launch(const MKArgs* args, int blocks, int threads, void* stream) {
  MKArgs local = *args;
  const int TT = local.B * local.T;
  const void* k = kernel_for(TT, local.T, qw_of(local.flags) + (local.pre ? 8 : 0));
  if (!k) return (int)cudaErrorInvalidDeviceFunction;
  void* kargs[] = {(void*)&local};
  return (int)cudaLaunchCooperativeKernel(k, dim3(blocks), dim3(threads), kargs, (size_t)mk_smem_bytes_tt(TT),
                                          (cudaStream_t)stream);
}

extern "C" const char* mk_error_string(int e) { return cudaGetErrorString((cudaError_t)e); }

// Zero-copy host buffers (pinned + mapped) for inputs, outputs and the persistent-mode mailbox.
extern "C" int mk_host_alloc(size_t bytes, void** hptr, void** dptr) {
  cudaError_t e = cudaHostAlloc(hptr, bytes, cudaHostAllocMapped);
  if (e != cudaSuccess) return (int)e;
  memset(*hptr, 0, bytes);
  return (int)cudaHostGetDevicePointer(dptr, *hptr, 0);
}
extern "C" int mk_host_free(void* hptr) { return (int)cudaFreeHost(hptr); }
extern "C" int mk_stream_create(void** s) { return (int)cudaStreamCreateWithFlags((cudaStream_t*)s, cudaStreamNonBlocking); }
extern "C" int mk_stream_sync(void* s) { return (int)cudaStreamSynchronize((cudaStream_t)s); }
extern "C" int mk_stream_query(void* s) { return (int)cudaStreamQuery((cudaStream_t)s); }

// Persistent-mode mailbox helpers (host side, C so the stores are ordered and the spin is cheap).
extern "C" void mk_post(float* dst, const float* src, int n, int* mb, int seq, int cache_len, int cmd) {
  if (n > 0) memcpy(dst, src, (size_t)n * sizeof(float));
  mb[3] = cache_len;
  mb[1] = cmd;
  __sync_synchronize();                             // input + fields visible before seq
  ((volatile int*)mb)[0] = seq;
}
extern "C" int mk_wait(int* mb, int seq, long long spin_limit) {
  volatile int* v = mb;
  long long i = 0;
  while (v[2] != seq) { if (++i > spin_limit) return -1; }
  __sync_synchronize();
  return 0;
}

extern "C" int mk_args_size() { return (int)sizeof(MKArgs); }
extern "C" int mk_layer_params_size() { return (int)sizeof(LayerParams); }
