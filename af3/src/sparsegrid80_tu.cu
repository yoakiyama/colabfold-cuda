// sparsegrid80_tu.cu - Separate translation unit for evolved O(N^2 K) block-sparse triangle attention.
// Guarded strictly by #if LF_SPARSE_GRID80 (empty TU when 0) and device bodies guarded by __CUDA_ARCH__ >= 800
// so multi-arch builds including sm_75 compile cleanly with zero warnings.
//
// Embedded Tensor Core kernel `bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8` is emitted verbatim from
// `af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean` via bean-lang==0.5.3 (128 regs, 0 B spills, 8192 B smem on sm_86).
#include "sparsegrid80.h"
#if LF_SPARSE_GRID80
#include <cmath>
#include <cstdint>

#ifndef LF_SPARSE_GRID80_FAST_SELECTOR
#define LF_SPARSE_GRID80_FAST_SELECTOR 1
#endif

#ifndef LF_SPARSE_GRID80_TRANSPOSE
#define LF_SPARSE_GRID80_TRANSPOSE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define SPARSEGRID80_DEV 1
#else
#define SPARSEGRID80_DEV 0
#endif

// ---------------------------------------------------------------- the recall diagnostic
// What the block-sparse path drops: for a sampled (row, query), the exact softmax over EVERY key,
// against the keys the selector kept. Compiled out at 0, which is the default.
//
//   =1  measure a real fold
//   =2  KITE's control instead of the real logits: QK zero, stored bias +1 on the selected keys and
//       0 elsewhere, V = 1 on the last key block alone. At N = 1000 and 1001 that must give 128 and
//       121 live selected keys, omitted mass 872/1128 and 880/1122, and a normalised sparse output
//       of 1/16 and 1/121. If those do not come back exactly, nothing this prints can be trusted.
//
// The logit is in LOG2, as the gathered bias is: Bean reads that bias and multiplies by ln 2
// (PairBias * 0.69314718f) to work in natural log, so the dot term here must be scaled by log2(e)
// to match it. Adding a natural-log dot term to a log2 bias silently flattens the distribution.
#ifndef LF_SPARSE_GRID80_RECALL
#define LF_SPARSE_GRID80_RECALL 0
#endif
#if LF_SPARSE_GRID80_RECALL
#include <atomic>
#include <cstdio>
#endif

namespace sparsegrid80 {
namespace {

#if SPARSEGRID80_DEV
constexpr float INV_LOG2E = 0.6931471805599453f;
constexpr float W_BM = 0.35f;
constexpr float W_LSE = 1.0f;
#if (!LF_SPARSE_GRID80_ANISO && !LF_SPARSE_GRID80_QB16) || (LF_SPARSE_GRID80_WIDE_SM80 && (__CUDA_ARCH__ < 890))
constexpr float C_ENV = 0.45f;
constexpr float W_PM = 3.0f;
constexpr float INV_T_PM = 1.0f / 1.25f;

// K is written once and read by every query block. Group four channels
// together across keys so adjacent selector lanes read consecutive float4s.
__device__ __forceinline__ size_t k_mean_offset(int gh, int nb, int blk, int d) {
  return (((size_t)gh * (D_HEAD / 4) + d / 4) * nb + blk) * 4 + d % 4;
}
#endif
#endif
}  // namespace

#if !LF_SPARSE_GRID80_ANISO && !LF_SPARSE_GRID80_QB16
namespace {

// ---------------------------------------------------------------------------
// Kernel 1: Direct-QKVg Warp-Per-Block Pooler (1 warp = 32 threads = D=32)
//   - Q_blk: mean Q over (sampled rows in group g) x (QB tokens) + mean L2 radius
//   - K_blk: norm-weighted mean K + mean L2 radius
// Reads gridIn128's QKVg[B, N, 16, 32] directly (zero unpack).
// ---------------------------------------------------------------------------
template <int BLK, bool NORM_WEIGHTED>
__global__ void pool_direct_qkvg_k(
    const half* __restrict__ qkvg,  // [B, N, 16, 32]
    float* __restrict__ mean_out,   // [G,H,NB,32] or transposed K [G,H,8,NB,4]
    float* __restrict__ rad_out,    // [G, H, NB]
    int B, int N, int G, int NB, int slot_offset) {
#if SPARSEGRID80_DEV
  (void)G;
  const int warp_id = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp_id;
  if (blk >= NB) return;

  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int fh = slot_offset + h;  // 0..3 for Q, 4..7 for K

  const int b0 = g * RB;
  const int b1 = min(B, b0 + RB);
  const int t0 = blk * BLK;
  const int t1 = min(N, t0 + BLK);
  const int b_step = (RB >= 8) ? 2 : 1;

  float acc = 0.0f;
  float wsum = 0.0f;
  int count = 0;

  // On complete blocks the sample count is a constant. Keep K in registers
  // between the weighted mean and radius passes. Re-read the larger Q tile.
  if (LF_SPARSE_GRID80_FAST_SELECTOR && RB == 8 && b1 - b0 == RB && t1 - t0 == BLK) {
    constexpr int samples = RB / 2 * BLK;
    float cached[NORM_WEIGHTED ? samples : 1];
    const half* start = qkvg + (((size_t)b0 * N + t0) * 16 + fh) * 32 + d;
    auto read = [&](int j) { return __half2float(start[((size_t)(j / BLK) * 2 * N + j % BLK) * (16 * D_HEAD)]); };
#pragma unroll
    for (int j = 0; j < samples; ++j) {
      const float x = read(j);
      if constexpr (NORM_WEIGHTED) {
        cached[j] = x;
        float n2 = x * x;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) n2 += __shfl_xor_sync(~0u, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        acc += x * w;
        wsum += w;
      } else acc += x;
    }
    const float m = NORM_WEIGHTED ? (wsum > 1e-8f ? acc / wsum : 0.f) : acc / (float)samples;
    const size_t pos = (size_t)gh * NB + blk;
    if constexpr (LF_SPARSE_GRID80_TRANSPOSE && NORM_WEIGHTED)
      mean_out[k_mean_offset(gh, NB, blk, d)] = m;
    else
      mean_out[pos * 32 + d] = m;
    float rad = 0.f;
#pragma unroll
    for (int j = 0; j < samples; ++j) {
      float x;
      if constexpr (NORM_WEIGHTED) x = cached[j]; else x = read(j);
      const float diff = x - m;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask; mask >>= 1) d2 += __shfl_xor_sync(~0u, d2, mask);
      rad += sqrtf(d2 + 1e-12f);
    }
    if (!d) rad_out[pos] = rad / (float)samples;
    return;
  }
  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float v = __half2float(qkvg[off]);
      if constexpr (NORM_WEIGHTED) {
        float n2 = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        acc += v * w;
        wsum += w;
      } else {
        acc += v;
      }
      ++count;
    }
  }

  float m;
  if constexpr (NORM_WEIGHTED) {
    m = (wsum > 1e-8f) ? (acc / wsum) : 0.0f;
  } else {
    m = (count > 0) ? (acc / (float)count) : 0.0f;
  }
  if constexpr (LF_SPARSE_GRID80_TRANSPOSE && NORM_WEIGHTED)
    mean_out[k_mean_offset(gh, NB, blk, d)] = m;
  else
    mean_out[(((size_t)g * HEADS + h) * NB + blk) * 32 + d] = m;

  float rad_sum = 0.0f;
  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float diff = __half2float(qkvg[off]) - m;
      float d2 = diff * diff;
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      rad_sum += sqrtf(d2 + 1e-12f);
    }
  }
  if (d == 0) {
    rad_out[((size_t)g * HEADS + h) * NB + blk] = (count > 0) ? (rad_sum / (float)count) : 0.0f;
  }
#else
  (void)qkvg; (void)mean_out; (void)rad_out; (void)B; (void)N; (void)G; (void)NB; (void)slot_offset;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Evolved PairBias Block Aggregator (L2-resident)
// Computes per (h, qb, kb):
//   - b_lse[h, qb, kb]   = log-mean-exp over (QB x BK) in natural units
//   - b_mean[h, qb, kb]  = mean over (QB x BK) in natural units
//   - b_pmass[h, qb, kb] = softmax(b_lse / T=1.25) across kb
// One block (128 threads) per (h, qb). Supports NK_BLK <= 512.
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void agg_bias_evolved_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * BK_T;
    const int k1 = min(N, k0 + BK_T);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        if (v > mx) mx = v;
        sum += v;
        ++cnt;
      }
    }
    float esum = 0.0f;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        esum += __expf(v - mx);
      }
    }
    const float lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
    const float mean = sum / (float)max(cnt, 1);

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * INV_T_PM;
    s_lse_t[kb] = lt;
    if (lt > local_max_t) local_max_t = lt;
  }

  for (int off = 16; off > 0; off >>= 1) local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float e = __expf(s_lse_t[kb] - gmax);
    s_lse_t[kb] = e;
    local_esum += e;
  }
  for (int off = 16; off > 0; off >>= 1) local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_pmass_out[o] = s_lse_t[kb] / gsum;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused Evolved Score + Exact Top-K + Ascending Sort + PairBias Gather
// One block (128 threads) per (g, h, qb).
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void evolved_topk_gather_bias_k(
    const float* __restrict__ Q_blk,     // [G, H, NQ_BLK, 32]
    const float* __restrict__ q_rad,     // [G, H, NQ_BLK]
    const float* __restrict__ K_blk,     // [G,H,NK_BLK,32] or [G,H,8,NK_BLK,4]
    const float* __restrict__ k_rad,     // [G, H, NK_BLK]
    const float* __restrict__ b_lse,     // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_mean,    // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_pmass,   // [H, NQ_BLK, NK_BLK]
    const half* __restrict__ bias_log2,  // [H, N, stride]
    int32_t* __restrict__ BlkIdx,        // [G, H, NQ_BLK, NK_KEEP]
    half* __restrict__ PairBias_sel,     // [G, H, N, K_KEEP]
    int N, int stride, int NQ_BLK, int NK_BLK, float scale) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int tid = threadIdx.x;

  __shared__ float s_scores[MAX_NK_BLK];
  __shared__ int s_sel[128];
  __shared__ float s_q[32];
  __shared__ float s_val[4];
  __shared__ int s_idx[4];

  const float* q_ptr = Q_blk + (((size_t)g * HEADS + h) * NQ_BLK + qb) * 32;
  if (tid < 32) s_q[tid] = q_ptr[tid];
  const float qr = q_rad[((size_t)g * HEADS + h) * NQ_BLK + qb];
  __syncthreads();

  const float* k_base = K_blk + (((size_t)g * HEADS + h) * NK_BLK) * 32;
  const float* kr_base = k_rad + ((size_t)g * HEADS + h) * NK_BLK;
  const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    float dot = 0.0f;
#if LF_SPARSE_GRID80_TRANSPOSE
    const float4* kp = reinterpret_cast<const float4*>(k_base) + kb;
#pragma unroll
    for (int d = 0; d < D_HEAD; d += 4) {
      const float4 k = kp[(d / 4) * NK_BLK];
      dot += s_q[d] * k.x;
      dot += s_q[d + 1] * k.y;
      dot += s_q[d + 2] * k.z;
      dot += s_q[d + 3] * k.w;
    }
#else
    const float* kp = k_base + (size_t)kb * 32;
#pragma unroll
    for (int d = 0; d < 32; ++d) dot += s_q[d] * kp[d];
#endif
    const float bm = b_mean[b_off + kb];
    s_scores[kb] = (dot + C_ENV * qr * kr_base[kb]) * scale
                 + W_LSE * b_lse[b_off + kb]
                 + W_PM * b_pmass[b_off + kb]
                 + W_BM * (bm > 0.0f ? bm : 0.0f);
  }
  __syncthreads();

  // Up to two keys per thread. Count strictly larger scores in parallel.
  // Compact in key order, the order Bean consumes. A tie across the cutoff
  // gives too many winners, so keep the original tie break in that case.
  bool compacted = false;
  if (LF_SPARSE_GRID80_FAST_SELECTOR && NK_KEEP == 16 && NK_BLK <= 256) {
    const float a = tid < NK_BLK ? s_scores[tid] : -1.e30f;
    const float b = tid + 128 < NK_BLK ? s_scores[tid + 128] : -1.e30f;
    int ra = 0, rb = 0;
#pragma unroll 8
    for (int j = 0; j < NK_BLK; ++j) {
      const float v = s_scores[j];
      ra += v > a;
      rb += v > b;
    }
    const unsigned lo = __ballot_sync(~0u, a > -1.e30f && ra < NK_KEEP);
    const unsigned hi = __ballot_sync(~0u, b > -1.e30f && rb < NK_KEEP);
    __shared__ unsigned wins[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (!lane) { wins[warp] = lo; wins[warp + 4] = hi; }
    __syncthreads();
    int count = 0, beforeLo = 0, beforeHi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (warp == i) beforeLo = count;
      if (warp + 4 == i) beforeHi = count;
      count += __popc(wins[i]);
    }
    compacted = count == NK_KEEP;
    if (compacted) {
      const unsigned bit = 1u << lane;
      if (lo & bit) s_sel[beforeLo + __popc(lo & (bit - 1))] = tid;
      if (hi & bit) s_sel[beforeHi + __popc(hi & (bit - 1))] = tid + 128;
    }
  }
  if (!compacted) {
    for (int r = 0; r < NK_KEEP; ++r) {
      float best_v = -1e30f;
      int best_i = 0;
      for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
        const float v = s_scores[kb];
        if (v > best_v) { best_v = v; best_i = kb; }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
      }
      if ((tid & 31) == 0) { s_val[tid >> 5] = best_v; s_idx[tid >> 5] = best_i; }
      __syncthreads();
      if (tid == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 4; ++w) {
          if (s_val[w] > fv) { fv = s_val[w]; fi = s_idx[w]; }
        }
        s_sel[r] = fi;
        s_scores[fi] = -1e30f;
      }
      __syncthreads();
    }

    if (tid == 0) {
      for (int i = 1; i < NK_KEEP; ++i) {
        const int key = s_sel[i];
        int j = i - 1;
        while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
        s_sel[j + 1] = key;
      }
    }
  }
  __syncthreads();

  int32_t* out_idx = BlkIdx + (((size_t)g * HEADS + h) * NQ_BLK + qb) * NK_KEEP;
  for (int r = tid; r < NK_KEEP; r += blockDim.x) out_idx[r] = s_sel[r];

  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const int nq_local = q1 - q0;
  const half* bHead = bias_log2 + (size_t)h * N * stride;
  half* dst_base = PairBias_sel + (((size_t)g * HEADS + h) * N) * K_KEEP;
  const half neg_inf = __float2half(-65504.f);          // (the least half: a padding key repeats the last one)

  const int total_blks = nq_local * NK_KEEP;
  for (int u = tid; u < total_blks; u += blockDim.x) {
    const int rq = u / NK_KEEP;
    const int r = u % NK_KEEP;
    const int q = q0 + rq;
    const int phys_k0 = s_sel[r] * BK_T;
    half* dst = dst_base + (size_t)q * K_KEEP + r * BK_T;
    const half* src = bHead + (size_t)q * stride + phys_k0;
    if (phys_k0 + BK_T <= N) {
      if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      } else {
#pragma unroll
        for (int j = 0; j < BK_T; ++j) dst[j] = src[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < BK_T; ++j) {
        dst[j] = (phys_k0 + j < N) ? src[j] : neg_inf;
      }
    }
  }
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad; (void)b_lse; (void)b_mean; (void)b_pmass;
  (void)bias_log2; (void)BlkIdx; (void)PairBias_sel; (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 4: Bean v0.5.3 Zero-Spill Direct-QKVg Tensor Core Sparse Attention
// Emitted from af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean (sha256: 070b1d8ab1917179)
// ---------------------------------------------------------------------------
#pragma nv_diag_suppress 177
namespace bean_emitted {
// Auto-generated by Bean Generic KernelIR->CUDA Backend (zero-header NVRTC)
// Program: pf_tri_dqkvg_cbias_rb8_bk8 | KernelIR fingerprint: 48c5fb1496082d17
typedef unsigned long long u64;

__device__ __forceinline__ void bean_lse_combine(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * expf(m1 - mn) + l2 * expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ void bean_lse_combine_fast(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * __expf(m1 - mn) + l2 * __expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ int bean_clamp_idx(int i, int bound) {
  if (bound <= 0) return 0;
  return (i < 0) ? 0 : ((i < bound) ? i : (bound - 1));
}
__device__ __forceinline__ int bean_wrap_idx(int i, int bound) {
  if (bound <= 0) return 0;
  int r = i % bound;
  return (r < 0) ? (r + bound) : r;
}
__device__ __forceinline__ float bean_qnan_f32() {
  return __uint_as_float(0x7FC00000u);
}
__device__ __forceinline__ float bean_fault_or(float val, const bool &fault) {
  return fault ? bean_qnan_f32() : val;
}
__device__ __forceinline__ float bean_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
  float e = expf(x); return e / (1.0f + e);
}
__device__ __forceinline__ float bean_softplus(float x) {
  return (x >= 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}
__device__ __forceinline__ float bean_logsigmoid(float x) {
  return (x >= 0.0f) ? (-log1pf(expf(-x))) : (x - log1pf(expf(x)));
}
__device__ __forceinline__ float bean_quant_i8(float x, float s) {
  if (!(s > 0.0f) || !isfinite(s) || !isfinite(x)) return __uint_as_float(0x7FC00000u);
  float q = roundf(x / s);
  q = (q < -127.0f) ? -127.0f : ((q > 127.0f) ? 127.0f : q);
  return q * s;
}
__device__ __forceinline__ void bean_welford_combine(float &c1, float &m1, float &q1, float c2, float m2, float q2) {
  if (c2 == 0.0f) return;
  if (c1 == 0.0f) { c1 = c2; m1 = m2; q1 = q2; return; }
  float c = c1 + c2; float d = m2 - m1;
  m1 = m1 + d * (c2 / c);
  q1 = q1 + q2 + d * d * (c1 * c2 / c);
  c1 = c;
}
__device__ __forceinline__ void bean_argmin_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 < v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_argmax_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_entropy_combine(float &m1, float &l1, float &s1, float m2, float l2, float s2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; s1 = s2; return; }
  float mn = fmaxf(m1, m2);
  float a1 = expf(m1 - mn), a2 = expf(m2 - mn);
  l1 = l1 * a1 + l2 * a2; s1 = s1 * a1 + s2 * a2; m1 = mn;
}
__device__ __forceinline__ int bean_floordiv(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}
__device__ __forceinline__ int bean_mod(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}
__device__ __forceinline__ float bean_bf16_to_f32(unsigned short h) {
  return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ unsigned short bean_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned short h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
#else
  unsigned int u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}
__device__ __forceinline__ float bean_f16_to_f32(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ unsigned short bean_f32_to_f16(float x) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
}
__device__ __forceinline__ unsigned int bean_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_bf16(a) | (((unsigned int)bean_f32_to_bf16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_bf16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_bf16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d), bean_pack_bf16x2(e, f), bean_pack_bf16x2(g, h));
}
__device__ __forceinline__ float bean_exp2_approx_ftz(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}
__device__ __forceinline__ unsigned int bean_pack_f16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_f16(a) | (((unsigned int)bean_f32_to_f16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_f16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_f16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d), bean_pack_f16x2(e, f), bean_pack_f16x2(g, h));
}
__device__ __forceinline__ void bean_atomic_add_bf16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_bf16(bean_bf16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_bf16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_bf16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}
__device__ __forceinline__ void bean_atomic_add_f16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_f16(bean_f16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_f16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_f16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}

__device__ __forceinline__ int bean_popc_u32(unsigned int x) { return (int)__popc(x); }
__device__ __forceinline__ unsigned int bean_bfe_u32(unsigned int x, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_bfi_u32(unsigned int dst, unsigned int src, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(src), "r"(dst), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_fshl_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_l(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ unsigned int bean_fshr_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_r(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ float bean_warp_lut_f32(float val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  float __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}
__device__ __forceinline__ unsigned int bean_warp_lut_u32(unsigned int val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  unsigned int __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned int bean_smem_u32_ptr(const void* p) {
  unsigned int addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }" : "=r"(addr) : "l"(p));
  return addr;
}
__device__ __forceinline__ void bean_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void bean_cp_async_cg_16_unpred(void* smem_dst, const void* gmem_src) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}
__device__ __forceinline__ void bean_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}
template <int N> __device__ __forceinline__ void bean_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void bean_ldmatrix_x4(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x4_trans(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2_trans(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x1(unsigned int &d0, const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
      : "=r"(d0) : "r"(addr));
}
#endif

__global__ void __launch_bounds__(64)
pf_tri_dqkvg_cbias_rb8_bk8(
    const unsigned short* __restrict__ QKVg,
    const unsigned short* __restrict__ PairBias,
    const int* __restrict__ BlkIdx,
    float eff_scale,
    unsigned short* __restrict__ O,
    int B,
    int N,
    int FH,
    int D,
    int G,
    int H,
    int KB,
    int NQ_BLK,
    int NK_BLK)
{
#if SPARSEGRID80_DEV
  extern __shared__ __align__(16) unsigned char __bean_dyn_smem_raw[];
  int _flat_by = blockIdx.y;
  int _total_by = ((H) * (B));
  if (((_flat_by) >= (_total_by))) return;
  int _rem_by = _flat_by;
  int b = ((_rem_by) % (B));
  _rem_by = ((_rem_by) / (B));
  int h = _rem_by;
  int tid = threadIdx.x;
  int wid = ((tid) >> (5));
  int lane = ((tid) & (31));
  int mg = ((lane) >> (2));
  int mt = ((lane) & (3));
  int g = bean_clamp_idx((int)(((b) / (8.0f))), (int)(G));
  int hq = bean_clamp_idx((int)(h), (int)(FH));
  int hk = bean_clamp_idx((int)(((4) + (h))), (int)(FH));
  int hv = bean_clamp_idx((int)(((8) + (h))), (int)(FH));
  int hg = bean_clamp_idx((int)(((12) + (h))), (int)(FH));
  unsigned short* sK_c0 = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 0);
  unsigned short* sV = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 4096);
  bool al_q = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_k = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_v = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  float _neg_inf = __uint_as_float(0xFF800000u);
  float _s_mult = 1.0f;
  __shared__ int sBlk_k[64];
  const unsigned short* __restrict__ _Qh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(hq)) * (u64)(D)) + 0ULL);
  int _q_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Kh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((4) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _k_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Vh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((8) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _v_rstride = ((FH) * (D));
  int q_base = ((blockIdx.x) * (32));
  if (((q_base) >= (N))) return;
  int qblk = bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK));
  unsigned int _q_frag[2][4];
  {
    int _qr0 = ((q_base) + (((((wid) * (16))) + (mg))));
    int _qr1 = ((_qr0) + (8));
    int _q_off0 = ((_qr0) * (_q_rstride));
    int _q_off1 = ((_qr1) * (_q_rstride));
    if (al_q) {
      _q_frag[0][0] = ((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][1] = ((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][2] = ((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[0][3] = ((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][0] = ((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][1] = ((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][2] = ((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][3] = ((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
    } else {
      _q_frag[0][0] = ((((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][1] = ((((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][2] = ((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][3] = ((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][0] = ((((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][1] = ((((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][2] = ((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][3] = ((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
    }
  }
  for (int d0 = 0; d0 < D; d0 += 32) {
    float O_acc[1][4][4];
    #pragma unroll
    for (int __i = 0; __i < 1; ++__i)
      #pragma unroll
      for (int __j = 0; __j < 4; ++__j)
        #pragma unroll
        for (int __k = 0; __k < 4; ++__k) O_acc[__i][__j][__k] = 0.0f;
    float m_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) m_acc[__i] = _neg_inf;
    float l_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) l_acc[__i] = 0.0f;
    if (((0) < (KB))) {
      int _k_slot = 0;
      for (int c0 = 0; c0 < KB; c0 += 64) {
        float S_acc_c0[1][8][4];
        int c_len = ((((((c0) + (64))) < (KB))) ? (64) : (((KB) - (c0))));
        for (int _g_ri_bk = tid; _g_ri_bk < 64; _g_ri_bk += 64) {
          int _g_rm_bk = ((c0) + (_g_ri_bk));
          int _g_bk_bk = ((((((_g_rm_bk) >> (3))) < (0))) ? (0) : (((((((_g_rm_bk) >> (3))) >= (NK_BLK))) ? (((NK_BLK) - (1))) : (((_g_rm_bk) >> (3))))));
          int _g_raw_bk = ((((_g_rm_bk) < (KB))) ? (BlkIdx[(((((((u64)(bean_clamp_idx((int)(((b) / (8.0f))), (int)(G))) * (u64)(H)) + (u64)(h)) * (u64)(NQ_BLK)) + (u64)(bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK)))) * (u64)(NK_BLK)) + (u64)(_g_bk_bk))]) : (0));
          int _g_pr_bk = ((((_g_raw_bk) * (8))) + (((_g_rm_bk) & (7))));
          int _g_cl_bk = ((((_g_pr_bk) < (0))) ? (0) : (((((_g_pr_bk) >= (N))) ? (((N) - (1))) : (_g_pr_bk))));
          sBlk_k[_g_ri_bk] = _g_cl_bk;
        }
        __syncthreads();
        if (((al_k) && (((((((c0) + (64))) <= (KB))) && (((((0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #else
            *reinterpret_cast<uint4*>(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = ((c0) + (c_i));
            int _pkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_k) && ((_gk) + 8 <= (D))) {
              bean_cp_async_cg_16(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))), (((_gkv) < (KB))));
            } else {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        if (((al_v) && (((((((c0) + (64))) <= (KB))) && (((((d0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #else
            *reinterpret_cast<uint4*>(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = ((c0) + (_vj));
            int _pvkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_v) && ((_vd) + 8 <= (D))) {
              bean_cp_async_cg_16(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))), (((_vkv) < (KB))));
            } else {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_commit();
        #endif
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_wait<0>();
        #endif
        __syncthreads();
        S_acc_c0[0][0][0] = 0.0f;
        S_acc_c0[0][0][1] = 0.0f;
        S_acc_c0[0][0][2] = 0.0f;
        S_acc_c0[0][0][3] = 0.0f;
        S_acc_c0[0][1][0] = 0.0f;
        S_acc_c0[0][1][1] = 0.0f;
        S_acc_c0[0][1][2] = 0.0f;
        S_acc_c0[0][1][3] = 0.0f;
        S_acc_c0[0][2][0] = 0.0f;
        S_acc_c0[0][2][1] = 0.0f;
        S_acc_c0[0][2][2] = 0.0f;
        S_acc_c0[0][2][3] = 0.0f;
        S_acc_c0[0][3][0] = 0.0f;
        S_acc_c0[0][3][1] = 0.0f;
        S_acc_c0[0][3][2] = 0.0f;
        S_acc_c0[0][3][3] = 0.0f;
        S_acc_c0[0][4][0] = 0.0f;
        S_acc_c0[0][4][1] = 0.0f;
        S_acc_c0[0][4][2] = 0.0f;
        S_acc_c0[0][4][3] = 0.0f;
        S_acc_c0[0][5][0] = 0.0f;
        S_acc_c0[0][5][1] = 0.0f;
        S_acc_c0[0][5][2] = 0.0f;
        S_acc_c0[0][5][3] = 0.0f;
        S_acc_c0[0][6][0] = 0.0f;
        S_acc_c0[0][6][1] = 0.0f;
        S_acc_c0[0][6][2] = 0.0f;
        S_acc_c0[0][6][3] = 0.0f;
        S_acc_c0[0][7][0] = 0.0f;
        S_acc_c0[0][7][1] = 0.0f;
        S_acc_c0[0][7][2] = 0.0f;
        S_acc_c0[0][7][3] = 0.0f;
        #pragma unroll 2
        for (int __ks = 0; __ks < 32; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = _q_frag[__kt][0];
          __fA[0][1] = _q_frag[__kt][1];
          __fA[0][2] = _q_frag[__kt][2];
          __fA[0][3] = _q_frag[__kt][3];
          unsigned int __kv[2][4];
          {
            int __rB = __no + (0) * 16 + ((lane >> 4) * 8) + (lane & 7);
            int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
            bean_ldmatrix_x4(__kv[0], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 4; ++__tp) {
            if (__tp + 1 < 4) {
              {
                int __rB = __no + (__tp + 1) * 16 + ((lane >> 4) * 8) + (lane & 7);
                int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
                bean_ldmatrix_x4(__kv[(__tp + 1) & 1], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp][0]), "+f"(S_acc_c0[0][2 * __tp][1]), "+f"(S_acc_c0[0][2 * __tp][2]), "+f"(S_acc_c0[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp + 1][0]), "+f"(S_acc_c0[0][2 * __tp + 1][1]), "+f"(S_acc_c0[0][2 * __tp + 1][2]), "+f"(S_acc_c0[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[8], __vb1[8];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][0] : _q_frag[__kt][2]), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][1] : _q_frag[__kt][3]), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 8; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c0) * 32 + ((((__k_cur) >> 3) ^ ((__c0) & 3)) << 3) + ((__k_cur) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c1) * 32 + ((((__k_cur) >> 3) ^ ((__c1) & 3)) << 3) + ((__k_cur) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 8; ++__tn) {
                S_acc_c0[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][0]);
                S_acc_c0[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][1]);
                S_acc_c0[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][2]);
                S_acc_c0[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        if (((D) > (32))) {
          int _xqr0 = ((q_base) + (((((wid) * (16))) + (mg))));
          int _xqr1 = ((((q_base) + (((((wid) * (16))) + (mg))))) + (8));
          bool _xq0_ok = ((_xqr0) < (N));
          bool _xq1_ok = ((_xqr1) < (N));
          int _xq0_b = ((_xqr0) * (_q_rstride));
          int _xq1_b = ((_xqr1) * (_q_rstride));
          int _xk_c0 = ((((((c0) + (((mt) * (2))))) * (_k_rstride))) + (0));
          #pragma unroll 1
          for (int _kb = 32; _kb < D; _kb += 1) {
            float _xq0 = ((_xq0_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq0_b) + (_kb)))])) : (0.0f));
            float _xq1 = ((_xq1_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq1_b) + (_kb)))])) : (0.0f));
            float _xk0 = 0.0f;
            float _xk1 = 0.0f;
            _xk0 = ((((((0) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((0) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((0) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((0) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][0][0] = fmaf(_xq0, _xk0, S_acc_c0[0][0][0]);
            S_acc_c0[0][0][1] = fmaf(_xq0, _xk1, S_acc_c0[0][0][1]);
            S_acc_c0[0][0][2] = fmaf(_xq1, _xk0, S_acc_c0[0][0][2]);
            S_acc_c0[0][0][3] = fmaf(_xq1, _xk1, S_acc_c0[0][0][3]);
            _xk0 = ((((((8) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((8) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((8) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((8) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][1][0] = fmaf(_xq0, _xk0, S_acc_c0[0][1][0]);
            S_acc_c0[0][1][1] = fmaf(_xq0, _xk1, S_acc_c0[0][1][1]);
            S_acc_c0[0][1][2] = fmaf(_xq1, _xk0, S_acc_c0[0][1][2]);
            S_acc_c0[0][1][3] = fmaf(_xq1, _xk1, S_acc_c0[0][1][3]);
            _xk0 = ((((((16) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((16) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((16) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((16) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][2][0] = fmaf(_xq0, _xk0, S_acc_c0[0][2][0]);
            S_acc_c0[0][2][1] = fmaf(_xq0, _xk1, S_acc_c0[0][2][1]);
            S_acc_c0[0][2][2] = fmaf(_xq1, _xk0, S_acc_c0[0][2][2]);
            S_acc_c0[0][2][3] = fmaf(_xq1, _xk1, S_acc_c0[0][2][3]);
            _xk0 = ((((((24) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((24) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((24) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((24) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][3][0] = fmaf(_xq0, _xk0, S_acc_c0[0][3][0]);
            S_acc_c0[0][3][1] = fmaf(_xq0, _xk1, S_acc_c0[0][3][1]);
            S_acc_c0[0][3][2] = fmaf(_xq1, _xk0, S_acc_c0[0][3][2]);
            S_acc_c0[0][3][3] = fmaf(_xq1, _xk1, S_acc_c0[0][3][3]);
            _xk0 = ((((((32) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((32) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((32) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((32) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][4][0] = fmaf(_xq0, _xk0, S_acc_c0[0][4][0]);
            S_acc_c0[0][4][1] = fmaf(_xq0, _xk1, S_acc_c0[0][4][1]);
            S_acc_c0[0][4][2] = fmaf(_xq1, _xk0, S_acc_c0[0][4][2]);
            S_acc_c0[0][4][3] = fmaf(_xq1, _xk1, S_acc_c0[0][4][3]);
            _xk0 = ((((((40) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((40) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((40) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((40) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][5][0] = fmaf(_xq0, _xk0, S_acc_c0[0][5][0]);
            S_acc_c0[0][5][1] = fmaf(_xq0, _xk1, S_acc_c0[0][5][1]);
            S_acc_c0[0][5][2] = fmaf(_xq1, _xk0, S_acc_c0[0][5][2]);
            S_acc_c0[0][5][3] = fmaf(_xq1, _xk1, S_acc_c0[0][5][3]);
            _xk0 = ((((((48) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((48) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((48) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((48) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][6][0] = fmaf(_xq0, _xk0, S_acc_c0[0][6][0]);
            S_acc_c0[0][6][1] = fmaf(_xq0, _xk1, S_acc_c0[0][6][1]);
            S_acc_c0[0][6][2] = fmaf(_xq1, _xk0, S_acc_c0[0][6][2]);
            S_acc_c0[0][6][3] = fmaf(_xq1, _xk1, S_acc_c0[0][6][3]);
            _xk0 = ((((((56) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((56) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((56) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((56) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][7][0] = fmaf(_xq0, _xk0, S_acc_c0[0][7][0]);
            S_acc_c0[0][7][1] = fmaf(_xq0, _xk1, S_acc_c0[0][7][1]);
            S_acc_c0[0][7][2] = fmaf(_xq1, _xk0, S_acc_c0[0][7][2]);
            S_acc_c0[0][7][3] = fmaf(_xq1, _xk1, S_acc_c0[0][7][3]);
          }
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][0] = sc;
          } else {
            S_acc_c0[0][0][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][1] = sc;
          } else {
            S_acc_c0[0][0][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][0] = sc;
          } else {
            S_acc_c0[0][1][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][1] = sc;
          } else {
            S_acc_c0[0][1][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][0] = sc;
          } else {
            S_acc_c0[0][2][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][1] = sc;
          } else {
            S_acc_c0[0][2][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][0] = sc;
          } else {
            S_acc_c0[0][3][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][1] = sc;
          } else {
            S_acc_c0[0][3][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][0] = sc;
          } else {
            S_acc_c0[0][4][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][1] = sc;
          } else {
            S_acc_c0[0][4][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][0] = sc;
          } else {
            S_acc_c0[0][5][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][1] = sc;
          } else {
            S_acc_c0[0][5][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][0] = sc;
          } else {
            S_acc_c0[0][6][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][1] = sc;
          } else {
            S_acc_c0[0][6][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][0] = sc;
          } else {
            S_acc_c0[0][7][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][1] = sc;
          } else {
            S_acc_c0[0][7][1] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][0];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][1]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[0];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[0];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[0] = ((_l_old) * (_alpha));
              O_acc[0][0][0] = ((O_acc[0][0][0]) * (_alpha));
              O_acc[0][0][1] = ((O_acc[0][0][1]) * (_alpha));
              O_acc[0][1][0] = ((O_acc[0][1][0]) * (_alpha));
              O_acc[0][1][1] = ((O_acc[0][1][1]) * (_alpha));
              O_acc[0][2][0] = ((O_acc[0][2][0]) * (_alpha));
              O_acc[0][2][1] = ((O_acc[0][2][1]) * (_alpha));
              O_acc[0][3][0] = ((O_acc[0][3][0]) * (_alpha));
              O_acc[0][3][1] = ((O_acc[0][3][1]) * (_alpha));
            }
            m_acc[0] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[0] = ((l_acc[0]) + (_l_blk));
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][2] = sc;
          } else {
            S_acc_c0[0][0][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][3] = sc;
          } else {
            S_acc_c0[0][0][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][2] = sc;
          } else {
            S_acc_c0[0][1][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][3] = sc;
          } else {
            S_acc_c0[0][1][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][2] = sc;
          } else {
            S_acc_c0[0][2][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][3] = sc;
          } else {
            S_acc_c0[0][2][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][2] = sc;
          } else {
            S_acc_c0[0][3][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][3] = sc;
          } else {
            S_acc_c0[0][3][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][2] = sc;
          } else {
            S_acc_c0[0][4][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][3] = sc;
          } else {
            S_acc_c0[0][4][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][2] = sc;
          } else {
            S_acc_c0[0][5][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][3] = sc;
          } else {
            S_acc_c0[0][5][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][2] = sc;
          } else {
            S_acc_c0[0][6][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][3] = sc;
          } else {
            S_acc_c0[0][6][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][2] = sc;
          } else {
            S_acc_c0[0][7][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][3] = sc;
          } else {
            S_acc_c0[0][7][3] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][2];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][3]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[1];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[1];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[1] = ((_l_old) * (_alpha));
              O_acc[0][0][2] = ((O_acc[0][0][2]) * (_alpha));
              O_acc[0][0][3] = ((O_acc[0][0][3]) * (_alpha));
              O_acc[0][1][2] = ((O_acc[0][1][2]) * (_alpha));
              O_acc[0][1][3] = ((O_acc[0][1][3]) * (_alpha));
              O_acc[0][2][2] = ((O_acc[0][2][2]) * (_alpha));
              O_acc[0][2][3] = ((O_acc[0][2][3]) * (_alpha));
              O_acc[0][3][2] = ((O_acc[0][3][2]) * (_alpha));
              O_acc[0][3][3] = ((O_acc[0][3][3]) * (_alpha));
            }
            m_acc[1] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[1] = ((l_acc[1]) + (_l_blk));
        }
        #pragma unroll 4
        for (int __ks = 0; __ks < 64; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = __float_as_uint(S_acc_c0[0][2 * __kt][0]);
          __fA[0][1] = __float_as_uint(S_acc_c0[0][2 * __kt][2]);
          __fA[0][2] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][0]);
          __fA[0][3] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][2]);
          unsigned int __kv[2][4];
          {
            int __rB = __ks + (lane & 15);
            int __n8B = (__no >> 3) + (0) * 2 + ((lane >> 4) & 1);
            bean_ldmatrix_x4_trans(__kv[0], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 2; ++__tp) {
            if (__tp + 1 < 2) {
              {
                int __rB = __ks + (lane & 15);
                int __n8B = (__no >> 3) + (__tp + 1) * 2 + ((lane >> 4) & 1);
                bean_ldmatrix_x4_trans(__kv[(__tp + 1) & 1], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp][0]), "+f"(O_acc[0][2 * __tp][1]), "+f"(O_acc[0][2 * __tp][2]), "+f"(O_acc[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp + 1][0]), "+f"(O_acc[0][2 * __tp + 1][1]), "+f"(O_acc[0][2 * __tp + 1][2]), "+f"(O_acc[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[4], __vb1[4];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][0]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][0])), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][2]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][2])), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 4; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c0) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c0) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c1) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c1) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 4; ++__tn) {
                O_acc[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], O_acc[__tm][__tn][0]);
                O_acc[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], O_acc[__tm][__tn][1]);
                O_acc[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], O_acc[__tm][__tn][2]);
                O_acc[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], O_acc[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        __syncthreads();
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
      }
    }
  }
#else
  (void)QKVg; (void)PairBias; (void)BlkIdx; (void)eff_scale; (void)O;
  (void)B; (void)N; (void)FH; (void)D; (void)G; (void)H; (void)KB; (void)NQ_BLK; (void)NK_BLK;
#endif
}
}  // namespace bean_emitted
#pragma nv_diag_default 177

#ifndef LF_SPARSE_GRID80_FIXED
#define LF_SPARSE_GRID80_FIXED 0
#endif
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
namespace {
thread_local bool fixed80 = false;

#if SPARSEGRID80_DEV
__device__ __forceinline__ void sparseMma(float* x, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Two warps compute the two halves of one 32-query block. The same 64-key
// slabs, FP32 reductions and half probability fragments as the emitted kernel.
__global__ void __launch_bounds__(64, 8)
sparseFixed128K(const half* __restrict__ qkvg, const half* __restrict__ selected,
                const int* __restrict__ indices, half* __restrict__ out, int n, float scale) {
#if SPARSEGRID80_DEV
  using namespace bean_emitted;
  static_assert(HEADS == 4 && D_HEAD == 32 && QB == 32 && BK == 8 && RB == 8);
  const int b = blockIdx.y >> 2, h = blockIdx.y & 3;
  const int gh = (b >> 3) * 4 + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = blockIdx.x * 32 + warp * 16 + (lane >> 2);
  const int pair = (lane & 3) * 2;
  const half* base = qkvg + (size_t)b * n * 512 + h * 32;
  const int* ids = indices + ((size_t)gh * gridDim.x + blockIdx.x) * 16;
  extern __shared__ __align__(16) half sm[];
  // Each warp fetches a single block index per 8x32 strip. Stage both
  // slabs before the first wait, with K and V sharing the gather address.
#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int row = 16 * i + (tid >> 2);
      int phys = min(ids[8 * s + 2 * i + warp] * 8 + (row & 7), n - 1);
      const half* k = base + phys * 512 + 128 + (tid & 3) * 8;
      half* dst = sm + s * 4096 + row * 32 + (((tid & 3) ^ (row & 3)) * 8);
      bean_cp_async_cg_16_unpred(dst, k);
      bean_cp_async_cg_16_unpred(dst + 2048, k + 128);
    }
    bean_cp_async_commit();
  }

  unsigned q[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    // Padded queries use a live row for the shared MMA and never store.
    int pos = min(q0 + 8 * j, n - 1);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k >> 1][2 * (k & 1) + j] = *reinterpret_cast<const unsigned*>(base + pos * 512 + k * 8 + pair);
  }
  float acc[4][4] = {}, mx[2] = {-INFINITY, -INFINITY}, denom[2] = {};
  // Keep just one slab of scores and bias live at a time.
#pragma unroll 1
  for (int s = 0; s < 2; ++s) {
    const half* k = sm + s * 4096;
    const half* v = k + 2048;
    half2 bias[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int pos = min(q0 + j * 8, n - 1);
      const half* ptr = selected + ((size_t)gh * n + pos) * 128 + s * 64 + pair;
#pragma unroll
      for (int t = 0; t < 8; ++t) bias[j][t] = *reinterpret_cast<const half2*>(ptr + t * 8);
    }
    if (s == 0) bean_cp_async_wait<1>();
    else bean_cp_async_wait<0>();
    __syncthreads();
    float score[8][4] = {};
#pragma unroll
    for (int d = 0; d < 2; ++d) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        unsigned frag[4];
        int r = t * 16 + (lane >> 4) * 8 + (lane & 7);
        int c = 2 * d + ((lane >> 3) & 1);
        bean_ldmatrix_x4(frag, k + r * 32 + (c ^ (r & 3)) * 8);
        sparseMma(score[2 * t], q[d], frag);
        sparseMma(score[2 * t + 1], q[d], frag + 2);
      }
    }

    unsigned prob[8][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float peak = -INFINITY;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float2 y = __half22float2(bias[j][t]);
        float* x = &score[t][2 * j];
        x[0] = fmaf(x[0], scale, y.x * 0.69314718f);
        x[1] = fmaf(x[1], scale, y.y * 0.69314718f);
        peak = fmaxf(fmaxf(peak, x[0]), x[1]);
      }
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      float next = fmaxf(mx[j], peak);
      float ref = next > -1e38f ? next : 0.f;
      if (s && next > mx[j] && denom[j] > 0.f) {
        float rescale = expf(mx[j] - ref);
        denom[j] *= rescale;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          acc[d][2 * j] *= rescale;
          acc[d][2 * j + 1] *= rescale;
        }
      }
      mx[j] = next;
      float sum = 0.f;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float p0 = expf(score[t][2 * j] - ref);
        float p1 = expf(score[t][2 * j + 1] - ref);
        sum += p0 + p1;
        prob[t][j] = bean_pack_f16x2(p0, p1);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      denom[j] += sum;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      unsigned p[4] = {prob[2*t][0], prob[2*t][1], prob[2*t+1][0], prob[2*t+1][1]};
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        unsigned frag[4];
        int r = t * 16 + (lane & 15), c = 2 * d + (lane >> 4);
        bean_ldmatrix_x4_trans(frag, v + r * 32 + (c ^ (r & 3)) * 8);
        sparseMma(acc[2 * d], p, frag);
        sparseMma(acc[2 * d + 1], p, frag + 2);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = q0 + j * 8;
    if (pos >= n) continue;
    const half* gate = base + pos * 512 + 384 + pair;
    half* dst = out + ((size_t)b * n + pos) * 128 + h * 32 + pair;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gate + 8*d));
      float x = 1.f / (1.f + expf(-gv.x)), y = 1.f / (1.f + expf(-gv.y));
      *reinterpret_cast<half2*>(dst + 8*d) = __floats2half2_rn(
          denom[j] > 0.f ? (acc[d][2*j] / denom[j]) * x : 0.f,
          denom[j] > 0.f ? (acc[d][2*j+1] / denom[j]) * y : 0.f);
    }
  }
#else
  (void)qkvg; (void)selected; (void)indices; (void)out; (void)n; (void)scale;
#endif
}
}  // namespace
#endif
#endif  // !LF_SPARSE_GRID80_ANISO && !LF_SPARSE_GRID80_QB16

#if LF_SPARSE_GRID80_ANISO && !LF_SPARSE_GRID80_QB16
namespace aniso {

static_assert((K_KEEP % 32) == 0 && K_KEEP >= 32 && NK_KEEP <= 32,
              "LF_SPARSE_GRID80_ANISO requires K_KEEP multiple of 32 in [32, 256]");
static_assert(LF_SPARSE_GRID80_ANISO_STRIDE == 1 || LF_SPARSE_GRID80_ANISO_STRIDE == 2 ||
              LF_SPARSE_GRID80_ANISO_STRIDE == 4 || LF_SPARSE_GRID80_ANISO_STRIDE == 8,
              "LF_SPARSE_GRID80_ANISO_STRIDE must divide RB=8");

constexpr float LOG2E = 1.4426950408889634f;
constexpr int ANISO_STRIDE = LF_SPARSE_GRID80_ANISO_STRIDE;

#if SPARSEGRID80_DEV
constexpr float ALPHA = 1.5f;  // evolved weight of the channels' std product, applied in FP32 (a std times sqrt(1.5) can pass 65504: KITE)
constexpr int ANISO_SLABS = K_KEEP / 32;

__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  uint32_t a = smem_ptr(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void ldmx4(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void ldmx4t(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float c[4], const unsigned a[4], const unsigned b[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned pack_h2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}
#endif

// Kernel 1 (Aniso): Single-Pass Per-Channel (mean, std) Envelope Pooler.
//   ZERO second pass over QKVg, ZERO warp shuffles inside loop, ZERO sqrtf inside loop, ZERO SMEM, 0 B spills!
//   Warps 0..3 pool Q[h=0..3], warps 4..7 pool K[h=0..3] (4 BK=8 sub-blocks) reading contiguous 512B/token.
template <int ROW_STRIDE>
__global__ void __launch_bounds__(256)
pool_aniso64_k(
    const half* __restrict__ qkvg,
    half* __restrict__ q64,  // [G*4, nqBlk, 64]
    half* __restrict__ k64,  // [G*4, nkBlk, 64]
    int B, int N, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int g   = (int)blockIdx.y;
  const int wid = (int)threadIdx.x >> 5;
  const int d   = (int)threadIdx.x & 31;
  const int isK = wid >> 2;
  const int h   = wid & 3;
  const int gh  = g * HEADS + h;
  const int b0  = g * RB;
  const int b1  = min(B, b0 + RB);

  if (!isK) {
    const int t0 = qb * QB;
    const int t1 = min(N, t0 + QB);
    const int tcnt = t1 - t0;
    float s1 = 0.f, s2 = 0.f;
    int cnt = 0;
    for (int b = b0; b < b1; b += ROW_STRIDE) {
      const half* row = qkvg + ((size_t)b * N + t0) * 512 + h * 32 + d;
      for (int t = 0; t < tcnt; ++t) {
        float x = __half2float(row[(size_t)t * 512]);
        s1 += x;
        s2 = fmaf(x, x, s2);
        ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float mu  = s1 * inv;
    const float var = fmaxf(s2 * inv - mu * mu, 0.f);
    half* dst = q64 + ((size_t)gh * nqBlk + qb) * 64;
    dst[d]      = __float2half(mu);
    dst[d + 32] = __float2half(sqrtf(var));
  } else {
    const int kb0 = qb * 4;
    for (int sub = 0; sub < 4; ++sub) {
      const int kb = kb0 + sub;
      if (kb >= nkBlk) break;
      const int kt0 = kb * BK;
      const int kt1 = min(N, kt0 + BK);
      const int kcnt = kt1 - kt0;
      float s1 = 0.f, s2 = 0.f;
      int cnt = 0;
      for (int b = b0; b < b1; b += ROW_STRIDE) {
        const half* row = qkvg + ((size_t)b * N + kt0) * 512 + (4 + h) * 32 + d;
        for (int t = 0; t < kcnt; ++t) {
          float x = __half2float(row[(size_t)t * 512]);
          s1 += x;
          s2 = fmaf(x, x, s2);
          ++cnt;
        }
      }
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      const float mu  = s1 * inv;
      const float var = fmaxf(s2 * inv - mu * mu, 0.f);
      half* dst = k64 + ((size_t)gh * nkBlk + kb) * 64;
      dst[d]      = __float2half(mu);
      dst[d + 32] = __float2half(sqrtf(var));
    }
  }
#else
  (void)qkvg; (void)q64; (void)k64; (void)B; (void)N; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 2 (Aniso): Fast Bias Aggregator (b_pm softmax eliminated -> b_lse + b_mean only, NaN-safe, 0 B spills).
__global__ void __launch_bounds__(128)
agg_bias_aniso_k(
    const half* __restrict__ bias,
    float* __restrict__ b_lse,
    float* __restrict__ b_mean,
    int N, int stride, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int h   = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0  = qb * QB;
  const int q1  = min(N, q0 + QB);
  const int qcnt = q1 - q0;
  const half* biasH = bias + (size_t)h * N * stride;
  const size_t outBase = ((size_t)h * nqBlk + qb) * nkBlk;

  for (int kb = tid; kb < nkBlk; kb += 128) {
    const int k0 = kb * BK;
    const int k1 = min(N, k0 + BK);
    const int kcnt = k1 - k0;
    float mx = -1e30f, bsum = 0.f;
    bool has_nan = false;
    for (int q = q0; q < q1; ++q) {
      const half* row = biasH + (size_t)q * stride + k0;
      for (int k = 0; k < kcnt; ++k) {
        float v = __half2float(row[k]) * INV_LOG2E;
        if (!isfinite(v)) has_nan = true;
        else { mx = fmaxf(mx, v); bsum += v; }
      }
    }
    float esum = 0.f;
    if (!has_nan) {
      for (int q = q0; q < q1; ++q) {
        const half* row = biasH + (size_t)q * stride + k0;
        for (int k = 0; k < kcnt; ++k) {
          float v = __half2float(row[k]) * INV_LOG2E;
          esum += __expf(v - mx);
        }
      }
    }
    const float cnt = (float)max(qcnt * kcnt, 1);
    b_lse[outBase + kb]  = has_nan ? -1e30f : (mx + logf(fmaxf(esum, 1e-30f)) - logf(cnt));
    b_mean[outBase + kb] = has_nan ? 0.f : (bsum / cnt);
  }
#else
  (void)bias; (void)b_lse; (void)b_mean; (void)N; (void)stride; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 3 (Aniso): Zero-Gather 4-QB-Per-CTA FP16-Packed 64-dim Anisotropic Dot + Warp Top-K + Bitonic Sort.
template <int NK_SEL>
__global__ void __launch_bounds__(128, 2)
select_topk_aniso_k(
    const half* __restrict__ q64,    // [G*4, nqBlk, 64]
    const half* __restrict__ k64,    // [G*4, nkBlk, 64]
    const float* __restrict__ b_lse,
    const float* __restrict__ b_mean,
    int32_t* __restrict__ blkIdx,
    int nqBlk, int nkBlk, float scale) {
#if SPARSEGRID80_DEV
  const int qb0  = (int)blockIdx.x * 4;
  const int gh   = (int)blockIdx.y;
  const int h    = gh & 3;
  const int tid  = (int)threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ half2 sm_q[4][32];  // 4 query blocks x 64 halves = 512 B!
  __shared__ float sm_sc[4][MAX_NK_BLK];

  if ((qb0 + wid) < nqBlk) {
    const half2* qp = reinterpret_cast<const half2*>(q64 + ((size_t)gh * nqBlk + (qb0 + wid)) * 64);
    sm_q[wid][lane] = qp[lane];
  }
  __syncthreads();

  const half* kBase = k64 + (size_t)gh * nkBlk * 64;
  const int nqValid = min(4, nqBlk - qb0);

  for (int kb = tid; kb < nkBlk; kb += 128) {
    const uint4* kp = reinterpret_cast<const uint4*>(kBase + (size_t)kb * 64);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int u = 0; u < 8; ++u) {
      uint4 kv = kp[u];
      const half2* kh = reinterpret_cast<const half2*>(&kv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 kf = __half22float2(kh[p]);
        int idx = u * 4 + p;
        if (idx >= 16) { kf.x *= ALPHA; kf.y *= ALPHA; }  // (halves 32..63: the stds)
        float2 q0f = __half22float2(sm_q[0][idx]);
        d0 = fmaf(q0f.x, kf.x, fmaf(q0f.y, kf.y, d0));
        if (nqValid > 1) { float2 q1f = __half22float2(sm_q[1][idx]); d1 = fmaf(q1f.x, kf.x, fmaf(q1f.y, kf.y, d1)); }
        if (nqValid > 2) { float2 q2f = __half22float2(sm_q[2][idx]); d2 = fmaf(q2f.x, kf.x, fmaf(q2f.y, kf.y, d2)); }
        if (nqValid > 3) { float2 q3f = __half22float2(sm_q[3][idx]); d3 = fmaf(q3f.x, kf.x, fmaf(q3f.y, kf.y, d3)); }
      }
    }
    const float dots[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q < nqValid) {
        size_t bo = ((size_t)h * nqBlk + (qb0 + q)) * nkBlk + kb;
        float sc = dots[q] * scale + W_LSE * b_lse[bo] + W_BM * fmaxf(b_mean[bo], 0.f);
        sm_sc[q][kb] = isfinite(sc) ? sc : -1e30f;
      }
    }
  }
  __syncthreads();

  if (wid >= nqValid) return;
  const int qb = qb0 + wid;
  float* my_sc = sm_sc[wid];

  int sel_i = 0x7fffffff;
  for (int k = 0; k < NK_SEL; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int kb = lane; kb < nkBlk; kb += 32) {
      float v = my_sc[kb];
      if (v > bv || (v == bv && kb < bi)) { bv = v; bi = kb; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == k) sel_i = bi;
    if (bi < nkBlk && (bi & 31) == lane) my_sc[bi] = -INFINITY;  // (by the lane that reads it: CODEX)
    __syncwarp();
  }
  for (int sz = 2; sz <= 32; sz <<= 1) {
    bool asc = ((lane & sz) == 0);
    for (int st = sz >> 1; st > 0; st >>= 1) {
      int peer = __shfl_xor_sync(0xffffffffu, sel_i, st);
      bool up = ((lane & st) == 0);
      if ((up == asc) ? (sel_i > peer) : (sel_i < peer)) sel_i = peer;
    }
  }
  if (lane < NK_SEL) {
    blkIdx[((size_t)gh * nqBlk + qb) * NK_SEL + lane] = sel_i;
  }
#else
  (void)q64; (void)k64; (void)b_lse; (void)b_mean; (void)blkIdx; (void)nqBlk; (void)nkBlk; (void)scale;
#endif
}

// Kernel 4 (Aniso): Zero-Gather Direct-Bias Tensor Core Attention (70 regs, 8 KB SMEM, 0 B spills, exp2f, exact tail).
__global__ void __launch_bounds__(64)
direct_bias_exp2_aniso_k(
    const half* __restrict__ qkvg,
    const half* __restrict__ pairBias,
    const int32_t* __restrict__ blkIdx,
    half* __restrict__ out,
    int B, int N, int stride, int NQ, float scaleLog2) {
#if SPARSEGRID80_DEV
  extern __shared__ half sm[];
  const int qb = (int)blockIdx.x;
  const int by = (int)blockIdx.y;
  const int b  = by >> 2;
  const int h  = by & 3;
  const int g  = b / RB;
  const int gh = g * HEADS + h;

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mg   = lane >> 2;
  const int mt   = lane & 3;
  const int pair = mt * 2;
  const int q0   = qb * QB + warp * 16 + mg;

  const int32_t* bIdx = blkIdx + ((size_t)gh * NQ + qb) * NK_KEEP;
  const half* base    = qkvg + (size_t)b * N * 512 + h * 32;
  const half* biasH   = pairBias + (size_t)h * N * stride;

  auto load_slab = [&](int slab, int stage) {
    half* ks = sm + stage * 2048;
    half* vs = ks + 1024;
    #pragma unroll
    for (int idx = tid; idx < 128; idx += 64) {
      int r = idx >> 2, c8 = idx & 3;
      int bk_id = bIdx[slab * 4 + (r >> 3)];
      int kpos = min(bk_id * 8 + (r & 7), N - 1);
      int sc = c8 ^ (r & 3);
      cp16(ks + r * 32 + sc * 8, base + (size_t)kpos * 512 + 128 + c8 * 8);
      cp16(vs + r * 32 + sc * 8, base + (size_t)kpos * 512 + 256 + c8 * 8);
    }
    cp_commit();
  };

  load_slab(0, 0);

  unsigned q[2][4];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = min(q0 + 8 * j, N - 1);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k >> 1][2 * (k & 1) + j] = *reinterpret_cast<const unsigned*>(base + (size_t)pos * 512 + k * 8 + pair);
  }

  float acc[4][4] = {};
  float mx[2] = {-1e30f, -1e30f};
  float denom[2] = {0.f, 0.f};

  #pragma unroll 1
  for (int s = 0; s < ANISO_SLABS; ++s) {
    if (s + 1 < ANISO_SLABS) load_slab(s + 1, (s + 1) & 1);
    int b0 = bIdx[s * 4 + 0] * 8, b1 = bIdx[s * 4 + 1] * 8;
    int b2 = bIdx[s * 4 + 2] * 8, b3 = bIdx[s * 4 + 3] * 8;
    half2 bias[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int pos = min(q0 + 8 * j, N - 1);
      const half* br = biasH + (size_t)pos * stride;
      bias[j][0] = *reinterpret_cast<const half2*>(br + min(b0 + pair, stride - 2));
      bias[j][1] = *reinterpret_cast<const half2*>(br + min(b1 + pair, stride - 2));
      bias[j][2] = *reinterpret_cast<const half2*>(br + min(b2 + pair, stride - 2));
      bias[j][3] = *reinterpret_cast<const half2*>(br + min(b3 + pair, stride - 2));
    }
    if (s + 1 < ANISO_SLABS) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();

    const half* ks = sm + (s & 1) * 2048;
    const half* vs = ks + 1024;
    float score[4][4] = {};
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        unsigned frag[4];
        int r = t * 16 + (lane >> 4) * 8 + (lane & 7);
        int c = 2 * d + ((lane >> 3) & 1);
        ldmx4(frag, ks + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(score[2 * t],     q[d], frag);
        mma16816(score[2 * t + 1], q[d], frag + 2);
      }
    }

    int bk_base[4] = {b0, b1, b2, b3};
    unsigned prob[4][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      float peak = -1e30f;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        float2 y = __half22float2(bias[j][t]);
        float* x = &score[t][2 * j];
        int k0 = bk_base[t] + pair;
        x[0] = (k0 < N)     ? fmaf(x[0], scaleLog2, y.x) : -1e30f;
        x[1] = (k0 + 1 < N) ? fmaf(x[1], scaleLog2, y.y) : -1e30f;
        peak = fmaxf(fmaxf(peak, x[0]), x[1]);
      }
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      float next = fmaxf(mx[j], peak);
      float ref = next > -1e29f ? next : 0.f;
      if (s > 0 && next > mx[j] && denom[j] > 0.f) {
        float rescale = exp2f(mx[j] - ref);
        denom[j] *= rescale;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          acc[d][2 * j]     *= rescale;
          acc[d][2 * j + 1] *= rescale;
        }
      }
      mx[j] = next;
      float sum = 0.f;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        // (the sum takes the weights as the product does, rounded to half, so an average of V stays within V's range: CODEX)
        const half2 ph = __floats2half2_rn(exp2f(score[t][2 * j] - ref), exp2f(score[t][2 * j + 1] - ref));
        const float2 pf = __half22float2(ph);
        sum += pf.x + pf.y;
        prob[t][j] = *reinterpret_cast<const unsigned*>(&ph);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      denom[j] += sum;
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
      unsigned p[4] = {prob[2 * t][0], prob[2 * t][1], prob[2 * t + 1][0], prob[2 * t + 1][1]};
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        unsigned frag[4];
        int r = t * 16 + (lane & 15), c = 2 * d + (lane >> 4);
        ldmx4t(frag, vs + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(acc[2 * d],     p, frag);
        mma16816(acc[2 * d + 1], p, frag + 2);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = q0 + 8 * j;
    if (pos >= N) continue;
    const half* gate = base + (size_t)pos * 512 + 384 + pair;
    half* dst = out + ((size_t)b * N + pos) * 128 + h * 32 + pair;
    float invd = (denom[j] == 0.f) ? 0.f : (1.f / denom[j]);
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gate + 8 * d));
      float sx = 1.f / (1.f + __expf(-gv.x));
      float sy = 1.f / (1.f + __expf(-gv.y));
      *reinterpret_cast<half2*>(dst + 8 * d) = __floats2half2_rn(
          acc[d][2 * j] * invd * sx, acc[d][2 * j + 1] * invd * sy);
    }
  }
#else
  (void)qkvg; (void)pairBias; (void)blkIdx; (void)out;
  (void)B; (void)N; (void)stride; (void)NQ; (void)scaleLog2;
#endif
}

}  // namespace aniso
#endif

#if LF_SPARSE_GRID80_QB16
namespace qb16 {

static_assert((K_KEEP % 8) == 0 && K_KEEP >= 32 && K_KEEP <= 256 && NK_KEEP <= 32,
              "LF_SPARSE_GRID80_QB16_K must be a multiple of 8 in [32, 256]");
static_assert(RB == 1 || RB == 2 || RB == 4 || RB == 8,
              "LF_SPARSE_GRID80_QB16_RB must be 1, 2, 4, or 8");

#if SPARSEGRID80_DEV
constexpr float C_RAD = 0.35f;  // 1-pass RMS radius weight (outperformed 2-pass r_max across all 5 unseen dumps)
constexpr int QB16_SLABS = (K_KEEP + 31) / 32;

__device__ __forceinline__ float nanMaxf(float a, float b) {
  return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}
__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  uint32_t a = smem_ptr(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldmx4(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldmx4t(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float c[4], const unsigned a[4], const unsigned b[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Kernel 1 (QB16): Single-Pass Direct-QKVg Mean + RMS L2 Radius Pooler (QB=16, BK=8, RB in {1,2,4,8}, 0 B spills).
//   ZERO second pass over QKVg, ZERO inner-loop shuffles! Warps 0..3 pool Q[h=0..3]; warps 4..7 pool 2 BK=8 K-tiles.
__global__ void __launch_bounds__(256)
pool_qb16_k(
    const half* __restrict__ qkvg,
    half* __restrict__ q32,
    float* __restrict__ qRad,
    half* __restrict__ k32,
    float* __restrict__ kRad,
    int B, int N, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int g   = (int)blockIdx.y;
  const int wid = (int)threadIdx.x >> 5;
  const int d   = (int)threadIdx.x & 31;
  const int isK = wid >> 2;
  const int h   = wid & 3;
  const int gh  = g * HEADS + h;
  const int b0  = g * RB;
  const int b1  = min(B, b0 + RB);

  if (!isK) {
    const int t0 = qb * QB;
    const int t1 = min(N, t0 + QB);
    const int tcnt = t1 - t0;
    float s1 = 0.f, s2 = 0.f;
    int cnt = 0;
    for (int b = b0; b < b1; ++b) {
      const half* row = qkvg + ((size_t)b * N + t0) * 512 + h * 32 + d;
      for (int t = 0; t < tcnt; ++t) {
        const float x = __half2float(row[(size_t)t * 512]);
        s1 += x;
        s2 = fmaf(x, x, s2);
        ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float mu  = s1 * inv;
    q32[((size_t)gh * nqBlk + qb) * 32 + d] = __float2half(mu);
    float var = (mu != mu || s2 != s2) ? (mu + s2) : fmaxf(s2 * inv - mu * mu, 0.f);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) var += __shfl_xor_sync(0xffffffffu, var, m);
    if (d == 0) qRad[(size_t)gh * nqBlk + qb] = sqrtf(var);
  } else {
    const int kb0 = qb * 2;
    for (int sub = 0; sub < 2; ++sub) {
      const int kb = kb0 + sub;
      if (kb >= nkBlk) break;
      const int kt0 = kb * BK;
      const int kt1 = min(N, kt0 + BK);
      const int kcnt = kt1 - kt0;
      float s1 = 0.f, s2 = 0.f;
      int cnt = 0;
      bool badV = false;
      for (int b = b0; b < b1; ++b) {
        const half* row = qkvg + ((size_t)b * N + kt0) * 512 + (4 + h) * 32 + d;
        for (int t = 0; t < kcnt; ++t) {
          const float x = __half2float(row[(size_t)t * 512]);
          // Unselected blocks never reach the value product. Surface nonfinite values here too.
          badV |= !isfinite(__half2float(row[(size_t)t * 512 + 128]));
          s1 += x;
          s2 = fmaf(x, x, s2);
          ++cnt;
        }
      }
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      const float mu  = s1 * inv;
      k32[((size_t)gh * nkBlk + kb) * 32 + d] = __float2half(mu);
      float var = (mu != mu || s2 != s2) ? (mu + s2) : fmaxf(s2 * inv - mu * mu, 0.f);
      if (badV) var = NAN;
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) var += __shfl_xor_sync(0xffffffffu, var, m);
      if (d == 0) kRad[(size_t)gh * nkBlk + kb] = sqrtf(var);
    }
  }
#else
  (void)qkvg; (void)q32; (void)qRad; (void)k32; (void)kRad; (void)B; (void)N; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 2 (QB16): Bias log-mean-exp for a 16x8 tile. Pass NaN and positive infinity through to the selector.
__global__ void __launch_bounds__(128)
agg_bias_lse_qb16_k(
    const half* __restrict__ bias,
    float* __restrict__ b_lse,
    int N, int stride, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int h   = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0  = qb * QB;
  const int q1  = min(N, q0 + QB);
  const int qcnt = q1 - q0;
  const half* biasH = bias + (size_t)h * N * stride;
  const size_t outBase = ((size_t)h * nqBlk + qb) * nkBlk;

  for (int kb = tid; kb < nkBlk; kb += 128) {
    const int k0 = kb * BK;
    const int k1 = min(N, k0 + BK);
    const int kcnt = k1 - k0;
    float mx = -INFINITY;
    bool has_nan = false;
    for (int q = q0; q < q1; ++q) {
      const half* row = biasH + (size_t)q * stride + k0;
      for (int k = 0; k < kcnt; ++k) {
        float v = __half2float(row[k]) * INV_LOG2E;
        if (v != v) has_nan = true;
        else mx = fmaxf(mx, v);
      }
    }
    float esum = 0.f;
    if (!has_nan && isfinite(mx)) {
      for (int q = q0; q < q1; ++q) {
        const half* row = biasH + (size_t)q * stride + k0;
        for (int k = 0; k < kcnt; ++k) {
          float v = __half2float(row[k]) * INV_LOG2E;
          esum += __expf(v - mx);
        }
      }
    }
    const float cnt = (float)max(qcnt * kcnt, 1);
    if (has_nan || mx == INFINITY) b_lse[outBase + kb] = NAN;
    else b_lse[outBase + kb] = mx == -INFINITY ? -1e30f : mx + logf(fmaxf(esum, 1e-30f)) - logf(cnt);
  }
#else
  (void)bias; (void)b_lse; (void)N; (void)stride; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 3 (QB16): Zero-Gather 4-QB-Per-CTA Evolved Selector (dot(Q,K) + 0.35*qr*kr)*scale + b_lse -> bitonic Top-K.
template <int NK_SEL>
__global__ void __launch_bounds__(128, 2)
select_topk_qb16_k(
    const half* __restrict__ q32,
    const float* __restrict__ qRad,
    const half* __restrict__ k32,
    const float* __restrict__ kRad,
    const float* __restrict__ b_lse,
    int32_t* __restrict__ blkIdx,
    int nqBlk, int nkBlk, float scale, unsigned* pvOvf) {
#if SPARSEGRID80_DEV
  const int qb0  = (int)blockIdx.x * 4;
  const int gh   = (int)blockIdx.y;
  const int h    = gh & 3;
  const int tid  = (int)threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ half2 sm_q[4][16];  // 4 query blocks x 32 halves = 256 B!
  __shared__ float sm_qr[4];
  __shared__ float sm_sc[4][MAX_NK_BLK];

  if ((qb0 + wid) < nqBlk) {
    if (lane < 16) {
      const half2* qp = reinterpret_cast<const half2*>(q32 + ((size_t)gh * nqBlk + (qb0 + wid)) * 32);
      sm_q[wid][lane] = qp[lane];
    }
    if (lane == 0) sm_qr[wid] = qRad[(size_t)gh * nqBlk + (qb0 + wid)];
  }
  __syncthreads();

  const half* kBase = k32 + (size_t)gh * nkBlk * 32;
  const float* krBase = kRad + (size_t)gh * nkBlk;
  const int nqValid = min(4, nqBlk - qb0);

  bool bad = false;
  for (int kb = tid; kb < nkBlk; kb += 128) {
    const uint4* kp = reinterpret_cast<const uint4*>(kBase + (size_t)kb * 32);
    half2 a0 = __float2half2_rn(0.f), a1 = __float2half2_rn(0.f);
    half2 a2 = __float2half2_rn(0.f), a3 = __float2half2_rn(0.f);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint4 kv = kp[u];
      const half2* kh = reinterpret_cast<const half2*>(&kv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 k2 = kh[p];
        const int idx = u * 4 + p;
        a0 = __hfma2(sm_q[0][idx], k2, a0);
        if (nqValid > 1) a1 = __hfma2(sm_q[1][idx], k2, a1);
        if (nqValid > 2) a2 = __hfma2(sm_q[2][idx], k2, a2);
        if (nqValid > 3) a3 = __hfma2(sm_q[3][idx], k2, a3);
      }
    }
    const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
    const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
    const float kr = krBase[kb];
    const float dots[4] = {f0.x + f0.y, f1.x + f1.y, f2.x + f2.y, f3.x + f3.y};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q < nqValid) {
        const size_t bo = ((size_t)h * nqBlk + (qb0 + q)) * nkBlk + kb;
        const float sc = (dots[q] + C_RAD * sm_qr[q] * kr) * scale + b_lse[bo];
        bad |= !isfinite(sc);
        sm_sc[q][kb] = isfinite(sc) ? sc : 1e30f;
      }
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
  __syncthreads();

  if (wid >= nqValid) return;
  const int qb = qb0 + wid;
  float* my_sc = sm_sc[wid];

  int sel_i = 0x7fffffff;
  for (int k = 0; k < NK_SEL; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int kb = lane; kb < nkBlk; kb += 32) {
      float v = my_sc[kb];
      if (v > bv || (v == bv && kb < bi)) { bv = v; bi = kb; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == k) sel_i = bi;
    // Mark selected tile as NAN so even all-(-INFINITY) masked rows never pick duplicates!
    if (bi < nkBlk && (bi & 31) == lane) my_sc[bi] = NAN;
    __syncwarp();
  }
  for (int sz = 2; sz <= 32; sz <<= 1) {
    bool asc = ((lane & sz) == 0);
    for (int st = sz >> 1; st > 0; st >>= 1) {
      int peer = __shfl_xor_sync(0xffffffffu, sel_i, st);
      bool up = ((lane & st) == 0);
      if ((up == asc) ? (sel_i > peer) : (sel_i < peer)) sel_i = peer;
    }
  }
  if (lane < NK_SEL) {
    blkIdx[((size_t)gh * nqBlk + qb) * NK_SEL + lane] = sel_i;
  }
#else
  (void)q32; (void)qRad; (void)k32; (void)kRad; (void)b_lse; (void)blkIdx; (void)nqBlk; (void)nkBlk; (void)scale; (void)pvOvf;
#endif
}

// Kernel 4 (QB16): Single-Warp (32t) Zero-CTA-Barrier Direct-Bias Tensor Core Attention!
//   16 queries (1 native mma.m16n8k16 M-tile) x K_KEEP keys (2 slabs for K=64!), 8 KB SMEM,
//   ZERO __syncthreads(), KITE-safe -INFINITY exact tail masking, NaN-propagating, 0 B spills!
__global__ void __launch_bounds__(32)
direct_bias_exp2_qb16_k(
    const half* __restrict__ qkvg,
    const half* __restrict__ pairBias,
    const int32_t* __restrict__ blkIdx,
    half* __restrict__ out,
    int B, int N, int stride, int NQ, float scaleLog2, unsigned* pvOvf) {
#if SPARSEGRID80_DEV
  extern __shared__ __align__(16) half sm[];
  const int qb   = (int)blockIdx.x;
  const int by   = (int)blockIdx.y;
  const int b    = by >> 2;
  const int h    = by & 3;
  const int g    = b / RB;
  const int gh   = g * HEADS + h;
  const int lane = (int)threadIdx.x;
  const int mg   = lane >> 2;
  const int mt   = lane & 3;
  const int pair = mt * 2;
  const int q0   = qb * QB + mg;

  const int32_t* bIdx = blkIdx + ((size_t)gh * NQ + qb) * NK_KEEP;
  const half* base    = qkvg + (size_t)b * N * 512 + h * 32;
  const half* biasH   = pairBias + (size_t)h * N * stride;

  auto load_slab = [&](int slab, int stage) {
    half* ks = sm + stage * 2048;
    half* vs = ks + 1024;
    #pragma unroll
    for (int idx = lane; idx < 128; idx += 32) {
      const int r = idx >> 2, c8 = idx & 3;
      const int ti = slab * 4 + (r >> 3);
      const int bk_id = (ti < NK_KEEP) ? bIdx[ti] : 0;
      const int kpos = min(bk_id * 8 + (r & 7), N - 1);
      const int sc = c8 ^ (r & 3);
      cp16(ks + r * 32 + sc * 8, base + (size_t)kpos * 512 + 128 + c8 * 8);
      cp16(vs + r * 32 + sc * 8, base + (size_t)kpos * 512 + 256 + c8 * 8);
    }
    cp_commit();
  };

  load_slab(0, 0);

  unsigned q[2][4];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int pos = min(q0 + 8 * j, N - 1);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k >> 1][2 * (k & 1) + j] = *reinterpret_cast<const unsigned*>(base + (size_t)pos * 512 + k * 8 + pair);
  }

  float acc[4][4] = {};
  float mx[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};

  #pragma unroll 1
  for (int s = 0; s < QB16_SLABS; ++s) {
    if (s + 1 < QB16_SLABS) load_slab(s + 1, (s + 1) & 1);
    const int tBase = s * 4;
    const int b0 = (tBase + 0 < NK_KEEP) ? (bIdx[tBase + 0] * 8) : stride;
    const int b1 = (tBase + 1 < NK_KEEP) ? (bIdx[tBase + 1] * 8) : stride;
    const int b2 = (tBase + 2 < NK_KEEP) ? (bIdx[tBase + 2] * 8) : stride;
    const int b3 = (tBase + 3 < NK_KEEP) ? (bIdx[tBase + 3] * 8) : stride;
    half2 bias[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pos = min(q0 + 8 * j, N - 1);
      const half* br = biasH + (size_t)pos * stride;
      bias[j][0] = *reinterpret_cast<const half2*>(br + min(b0 + pair, stride - 2));
      bias[j][1] = *reinterpret_cast<const half2*>(br + min(b1 + pair, stride - 2));
      bias[j][2] = *reinterpret_cast<const half2*>(br + min(b2 + pair, stride - 2));
      bias[j][3] = *reinterpret_cast<const half2*>(br + min(b3 + pair, stride - 2));
    }
    if (s + 1 < QB16_SLABS) cp_wait<1>(); else cp_wait<0>();
    __syncwarp();

    const half* ks = sm + (s & 1) * 2048;
    const half* vs = ks + 1024;
    float score[4][4] = {};
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        unsigned frag[4];
        const int r = t * 16 + (lane >> 4) * 8 + (lane & 7);
        const int c = 2 * d + ((lane >> 3) & 1);
        ldmx4(frag, ks + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(score[2 * t],     q[d], frag);
        mma16816(score[2 * t + 1], q[d], frag + 2);
      }
    }

    const int bk_base[4] = {b0, b1, b2, b3};
    unsigned prob[4][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      float peak = -INFINITY;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        float2 y = __half22float2(bias[j][t]);
        float* x = &score[t][2 * j];
        const int k0 = bk_base[t] + pair;
        x[0] = (k0 < N)     ? fmaf(x[0], scaleLog2, y.x) : -INFINITY;
        x[1] = (k0 + 1 < N) ? fmaf(x[1], scaleLog2, y.y) : -INFINITY;
        peak = nanMaxf(nanMaxf(peak, x[0]), x[1]);
      }
      peak = nanMaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      peak = nanMaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      const float next = nanMaxf(mx[j], peak);
      const float ref = (next == -INFINITY) ? 0.f : next;
      if (s > 0 && next > mx[j] && denom[j] > 0.f) {
        const float rescale = exp2f(mx[j] - ref);
        denom[j] *= rescale;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          acc[d][2 * j]     *= rescale;
          acc[d][2 * j + 1] *= rescale;
        }
      }
      mx[j] = next;
      float sum = 0.f;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float p0 = (score[t][2 * j] == -INFINITY)     ? 0.f : exp2f(score[t][2 * j] - ref);
        const float p1 = (score[t][2 * j + 1] == -INFINITY) ? 0.f : exp2f(score[t][2 * j + 1] - ref);
        const half2 ph = __floats2half2_rn(p0, p1);
        const float2 pf = __half22float2(ph);
        sum += pf.x + pf.y;
        prob[t][j] = *reinterpret_cast<const unsigned*>(&ph);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      denom[j] += sum;
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
      unsigned p[4] = {prob[2 * t][0], prob[2 * t][1], prob[2 * t + 1][0], prob[2 * t + 1][1]};
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        unsigned frag[4];
        const int r = t * 16 + (lane & 15), c = 2 * d + (lane >> 4);
        ldmx4t(frag, vs + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(acc[2 * d],     p, frag);
        mma16816(acc[2 * d + 1], p, frag + 2);
      }
    }
    __syncwarp();
  }

  bool bad = false;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int pos = q0 + 8 * j;
    if (pos >= N) continue;
    const half* gate = base + (size_t)pos * 512 + 384 + pair;
    half* dst = out + ((size_t)b * N + pos) * 128 + h * 32 + pair;
    const float invd = (denom[j] != denom[j]) ? denom[j] : ((denom[j] > 0.f) ? (1.f / denom[j]) : 0.f);
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gate + 8 * d));
      const float sx = 1.f / (1.f + __expf(-gv.x));
      const float sy = 1.f / (1.f + __expf(-gv.y));
      const half2 y = __floats2half2_rn(
          acc[d][2 * j] * invd * sx, acc[d][2 * j + 1] * invd * sy);
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(&y);
      bad |= (bits & 0x7c00u) == 0x7c00u || (bits & 0x7c000000u) == 0x7c000000u;
      *reinterpret_cast<half2*>(dst + 8 * d) = y;
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)pairBias; (void)blkIdx; (void)out;
  (void)B; (void)N; (void)stride; (void)NQ; (void)scaleLog2; (void)pvOvf;
#endif
}

}  // namespace qb16
#endif

#if LF_SPARSE_GRID80_WIDE_SM80
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 890)
#define SPARSEGRID80_WIDE_DEV 1
#else
#define SPARSEGRID80_WIDE_DEV 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
#define SPARSE_WIDE_MIN_BLOCKS 4
#else
#define SPARSE_WIDE_MIN_BLOCKS 2
#endif

#if SPARSEGRID80_WIDE_DEV
__device__ __forceinline__ __half2 sgAsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t sgAsU32(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }

__device__ __forceinline__ int sgKvSwizzle(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ void sgCp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void sgStZero16(uint32_t dst) {
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(dst) : "memory");
}

__device__ __forceinline__ void sgCp16z(uint32_t dst, const void* src, bool ok) {
  if (ok) sgCp16(dst, src, true);
  else sgStZero16(dst);
}

__device__ __forceinline__ void sgCpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void sgCpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void sgLdsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgLdsm4t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgMma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sgMmaPairAccLsum(
    uint32_t* o2, uint32_t* o3, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t vb0, uint32_t vb1, uint32_t vb2, uint32_t vb3) {
  asm volatile(
    "{\n\t"
    ".reg .b32 t0, t1;\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%6,%7,%8,%9}, {%10,%11}, {%0,%1};\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3}, {%6,%7,%8,%9}, {%12,%13}, {%2,%3};\n\t"
    "add.f16x2 t0, %6, %8;\n\t"
    "add.f16x2 t1, %7, %9;\n\t"
    "add.f16x2 %4, %4, t0;\n\t"
    "add.f16x2 %5, %5, t1;\n\t"
    "}"
    : "+r"(o2[0]), "+r"(o2[1]), "+r"(o3[0]), "+r"(o3[1]),
      "+r"(ls0), "+r"(ls1)
    : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
      "r"(vb0), "r"(vb1), "r"(vb2), "r"(vb3));
}

__device__ __forceinline__ uint32_t sgEx2h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

// NaN-preserving FP16 exp2(d - 8) on HFMA2 pipe (--approx ONLY, matching flash80_64k).
__device__ __forceinline__ uint32_t sgEx2FmaM8(uint32_t d) {
  const __half2 u = __hmax2_nan(sgAsH2(d), sgAsH2(0xCB80CB80u));
  const __half2 magic = sgAsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(sgAsH2(0x13B013B0u), f, sgAsH2(0x198C198Cu));
  p = __hfma2(p, f, sgAsH2(0x1C001C00u));
  const uint32_t exp2n = (sgAsU32(t) & 0x001F001Fu) << 10;
  return sgAsU32(__hmul2(p, sgAsH2(exp2n)));
}

__device__ __forceinline__ float sgSigmH(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  return __frcp_rn(1.0f + e);
}
#endif

// ---------------------------------------------------------------------------
// Wide Kernel 1: Single-Pass Fused Q & K Direct-QKVg Pooler
//   - 1 CTA (128 threads = 4 warps) per (g, h, qb): 1 Q-block (32 tok) + 4 K-blocks (4x8 tok).
//   - Reads Q and K in a single HBM pass; all pooled outputs stored in FP32 (zero FP16 overflow).
//   - Writes K_blk transposed [G, H, 8, NK_BLK, 4] for coalesced float4 loads in top-K.
//   - Supports arbitrary heads in [4..16].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_pool_qk_k(
    const half* __restrict__ qkvg,   // [B, N, 4 * heads, 32]
    float* __restrict__ q_mean_out,  // [G, H, NQ_BLK, 32]
    float* __restrict__ q_rad_out,   // [G, H, NQ_BLK]
    float* __restrict__ k_mean_out,  // [G, H, 8, NK_BLK, 4] (transposed)
    float* __restrict__ k_rad_out,   // [G, H, NK_BLK]
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SPARSEGRID80_WIDE_DEV
  const int warp = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int qb = blockIdx.x;
  const int gh = blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * WIDE_RB;
  const int b1 = min(B, b0 + WIDE_RB);
  const int kb = qb * 4 + warp;
  const int k0 = kb * BK;
  const int k1 = min(N, k0 + BK);
  const int nTok = (k0 < N) ? (k1 - k0) : 0;
  const int nRows = (b1 - b0 + 1) >> 1;
  const int nSamples = nRows * nTok;

  const size_t Wd = (size_t)heads * D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ half sQ[4][32][32];
  __shared__ half sK[4][32][32];
  __shared__ float sQsum[4][32];
  __shared__ float sQrad[4];
  __shared__ int sQcnt[4];

  float qAcc = 0.0f;
  float kAcc = 0.0f;
  float kWsum = 0.0f;

  if (nRows == 4 && nTok == BK) {
    const half* qBase = qkvg + (size_t)b0 * rowStride + (size_t)k0 * posStride + (size_t)h * D_HEAD + d;
    int sIdx = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const half* rowQ = qBase + (size_t)(r * 2) * rowStride;
#pragma unroll
      for (int t = 0; t < BK; ++t) {
        const half qh = rowQ[(size_t)t * posStride];
        const half kh = rowQ[(size_t)t * posStride + Wd];
        sQ[warp][sIdx][d] = qh;
        sK[warp][sIdx][d] = kh;
        qAcc += __half2float(qh);
        const float kv = __half2float(kh);
        float n2 = kv * kv;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        kAcc += kv * w;
        kWsum += w;
        ++sIdx;
      }
    }
    const float mk = !(kWsum <= 1e-8f) ? (kAcc / kWsum) : 0.0f;
    k_mean_out[k_mean_offset(gh, NK_BLK, kb, d)] = mk;
    float kRad = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float diff = __half2float(sK[warp][j][d]) - mk;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      kRad += sqrtf(d2 + 1e-12f);
    }
    if (d == 0) k_rad_out[(size_t)gh * NK_BLK + kb] = kRad * (1.0f / 32.0f);
  } else if (nSamples > 0) {
    int sIdx = 0;
    for (int b = b0; b < b1; b += 2) {
      const half* rowQ = qkvg + (size_t)b * rowStride + (size_t)k0 * posStride + (size_t)h * D_HEAD + d;
      for (int t = 0; t < nTok; ++t) {
        const half qh = rowQ[(size_t)t * posStride];
        const half kh = rowQ[(size_t)t * posStride + Wd];
        sQ[warp][sIdx][d] = qh;
        sK[warp][sIdx][d] = kh;
        qAcc += __half2float(qh);
        const float kv = __half2float(kh);
        float n2 = kv * kv;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        kAcc += kv * w;
        kWsum += w;
        ++sIdx;
      }
    }
    const float mk = !(kWsum <= 1e-8f) ? (kAcc / kWsum) : 0.0f;
    k_mean_out[k_mean_offset(gh, NK_BLK, kb, d)] = mk;
    float kRad = 0.0f;
    for (int j = 0; j < nSamples; ++j) {
      const float diff = __half2float(sK[warp][j][d]) - mk;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      kRad += sqrtf(d2 + 1e-12f);
    }
    if (d == 0) k_rad_out[(size_t)gh * NK_BLK + kb] = kRad / (float)nSamples;
  }

  sQsum[warp][d] = qAcc;
  if (d == 0) sQcnt[warp] = nSamples;
  __syncthreads();

  const int totalCnt = sQcnt[0] + sQcnt[1] + sQcnt[2] + sQcnt[3];
  const float mq = (totalCnt > 0)
      ? ((sQsum[0][d] + sQsum[1][d] + sQsum[2][d] + sQsum[3][d]) / (float)totalCnt)
      : 0.0f;
  if (warp == 0) {
    q_mean_out[((size_t)gh * NQ_BLK + qb) * D_HEAD + d] = mq;
  }

  float qRad = 0.0f;
  if (nSamples == 32) {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float diff = __half2float(sQ[warp][j][d]) - mq;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      qRad += sqrtf(d2 + 1e-12f);
    }
  } else {
    for (int j = 0; j < nSamples; ++j) {
      const float diff = __half2float(sQ[warp][j][d]) - mq;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      qRad += sqrtf(d2 + 1e-12f);
    }
  }
  if (d == 0) sQrad[warp] = qRad;
  __syncthreads();
  if (threadIdx.x == 0) {
    q_rad_out[(size_t)gh * NQ_BLK + qb] = (totalCnt > 0)
        ? ((sQrad[0] + sQrad[1] + sQrad[2] + sQrad[3]) / (float)totalCnt)
        : 0.0f;
  }
#else
  (void)qkvg; (void)q_mean_out; (void)q_rad_out; (void)k_mean_out; (void)k_rad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Wide Kernel 2: Vectorized uint4 PairBias Block Aggregator
//   - Reads 8 contiguous halfs (16 B) per load for full BK=8 blocks (L2-hot).
//   - Supports arbitrary heads in [4..16], NK_BLK <= 512.
//   - Preserves per-block NaN/+Inf without poisoning gsum across finite blocks,
//     so wide_topk_k is guaranteed to select any non-finite bias block.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_agg_bias_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SPARSEGRID80_WIDE_DEV
  const int qb = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int q0 = qb * WIDE_QB;
  const int q1 = min(N, q0 + WIDE_QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * BK;
    const int k1 = min(N, k0 + BK);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    if (k0 + BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0);
        const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          const float v0 = f.x * INV_LOG2E, v1 = f.y * INV_LOG2E;
          mx = fmaxf(mx, fmaxf(v0, v1));
          sum += v0 + v1;
        }
      }
      cnt = (q1 - q0) * BK;
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          const float v = __half2float(row[k]) * INV_LOG2E;
          mx = fmaxf(mx, v);
          sum += v;
          ++cnt;
        }
      }
    }
    float esum = 0.0f;
    if (k0 + BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0);
        const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          esum += __expf(f.x * INV_LOG2E - mx) + __expf(f.y * INV_LOG2E - mx);
        }
      }
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          esum += __expf(__half2float(row[k]) * INV_LOG2E - mx);
        }
      }
    }
    const float lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
    const float mean = sum / (float)max(cnt, 1);

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * INV_T_PM;
    s_lse_t[kb] = lt;
    if (isfinite(lt)) local_max_t = fmaxf(local_max_t, lt);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float lt = s_lse_t[kb];
    const bool fin = isfinite(lt);
    const float e = fin ? __expf(lt - gmax) : 0.0f;
    s_lse_t[kb] = fin ? e : lt;
    local_esum += e;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_pmass_out[o] = s_lse_t[kb] / gsum;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Wide Kernel 3: Selector-Only Top-K Kernel (ZERO PairBias_sel HBM Materialization!)
//   - Reads transposed K_blk via float4, scores all NK_BLK <= 512 blocks,
//     selects top NK_KEEP_T blocks in ascending order via parallel rank ballot
//     (with NaN->+Inf priority and tie-safe distinct-index fallback), and writes
//     ONLY BlkIdx[G, H, NQ_BLK, NK_KEEP_T].
// ---------------------------------------------------------------------------
template <int NK_KEEP_T>
__global__ void __launch_bounds__(128, 4)
wide_topk_k(
    const float* __restrict__ Q_blk,     // [G, H, NQ_BLK, 32]
    const float* __restrict__ q_rad,     // [G, H, NQ_BLK]
    const float* __restrict__ K_blk,     // [G, H, 8, NK_BLK, 4] (transposed)
    const float* __restrict__ k_rad,     // [G, H, NK_BLK]
    const float* __restrict__ b_lse,     // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_mean,    // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_pmass,   // [H, NQ_BLK, NK_BLK]
    int32_t* __restrict__ BlkIdx,        // [G, H, NQ_BLK, NK_KEEP_T]
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if SPARSEGRID80_WIDE_DEV
  const int qb = blockIdx.x;
  const int gh = blockIdx.y;
  const int h = gh % heads;
  const int tid = threadIdx.x;

  __shared__ float s_scores[MAX_NK_BLK];
  __shared__ int s_sel[64];
  __shared__ float s_q[32];
  __shared__ float s_val[4];
  __shared__ int s_idx[4];
  __shared__ unsigned s_wins[16];

  const float* q_ptr = Q_blk + ((size_t)gh * NQ_BLK + qb) * 32;
  if (tid < 32) s_q[tid] = q_ptr[tid];
  const float qr = q_rad[(size_t)gh * NQ_BLK + qb];
  __syncthreads();

  const float4* k_base4 = reinterpret_cast<const float4*>(K_blk + (size_t)gh * NK_BLK * 32);
  const float* kr_base = k_rad + (size_t)gh * NK_BLK;
  const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float4* kp = k_base4 + kb;
    float dot = 0.0f;
#pragma unroll
    for (int d = 0; d < D_HEAD; d += 4) {
      const float4 k = kp[(size_t)(d >> 2) * NK_BLK];
      dot += s_q[d] * k.x + s_q[d + 1] * k.y + s_q[d + 2] * k.z + s_q[d + 3] * k.w;
    }
    const float bm = b_mean[b_off + kb];
    float sc = (dot + C_ENV * qr * kr_base[kb]) * scale
             + W_LSE * b_lse[b_off + kb]
             + W_PM * b_pmass[b_off + kb]
             + W_BM * (bm > 0.0f ? bm : 0.0f);
    // Prioritize non-finite key/bias blocks so sparseFlash80K always visits them and flags pvOvf.
    if (!(sc == sc)) sc = __int_as_float(0x7f800000);
    s_scores[kb] = sc;
  }
  __syncthreads();

  bool compacted = false;
  const int lane = tid & 31, warp = tid >> 5;
  if (NK_BLK <= 256) {
    const float a = (tid < NK_BLK) ? s_scores[tid] : -1e30f;
    const float b = (tid + 128 < NK_BLK) ? s_scores[tid + 128] : -1e30f;
    int ra = 0, rb = 0;
#pragma unroll 8
    for (int j = 0; j < NK_BLK; ++j) {
      const float v = s_scores[j];
      ra += (v > a);
      rb += (v > b);
    }
    const unsigned lo = __ballot_sync(0xffffffffu, (tid < NK_BLK) && (a == a) && (a > -1e30f) && (ra < NK_KEEP_T));
    const unsigned hi = __ballot_sync(0xffffffffu, (tid + 128 < NK_BLK) && (b == b) && (b > -1e30f) && (rb < NK_KEEP_T));
    if (!lane) { s_wins[warp] = lo; s_wins[warp + 4] = hi; }
    __syncthreads();
    int count = 0, beforeLo = 0, beforeHi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (warp == i) beforeLo = count;
      if (warp + 4 == i) beforeHi = count;
      count += __popc(s_wins[i]);
    }
    compacted = (count == NK_KEEP_T);
    if (compacted) {
      const unsigned bit = 1u << lane;
      if (lo & bit) s_sel[beforeLo + __popc(lo & (bit - 1u))] = tid;
      if (hi & bit) s_sel[beforeHi + __popc(hi & (bit - 1u))] = tid + 128;
    }
  } else if (NK_BLK <= 512) {
    const float a = (tid < NK_BLK) ? s_scores[tid] : -1e30f;
    const float b = (tid + 128 < NK_BLK) ? s_scores[tid + 128] : -1e30f;
    const float c = (tid + 256 < NK_BLK) ? s_scores[tid + 256] : -1e30f;
    const float e = (tid + 384 < NK_BLK) ? s_scores[tid + 384] : -1e30f;
    int ra = 0, rb = 0, rc = 0, re = 0;
#pragma unroll 8
    for (int j = 0; j < NK_BLK; ++j) {
      const float v = s_scores[j];
      ra += (v > a); rb += (v > b); rc += (v > c); re += (v > e);
    }
    const unsigned w0 = __ballot_sync(0xffffffffu, (tid < NK_BLK) && (a == a) && (a > -1e30f) && (ra < NK_KEEP_T));
    const unsigned w1 = __ballot_sync(0xffffffffu, (tid + 128 < NK_BLK) && (b == b) && (b > -1e30f) && (rb < NK_KEEP_T));
    const unsigned w2 = __ballot_sync(0xffffffffu, (tid + 256 < NK_BLK) && (c == c) && (c > -1e30f) && (rc < NK_KEEP_T));
    const unsigned w3 = __ballot_sync(0xffffffffu, (tid + 384 < NK_BLK) && (e == e) && (e > -1e30f) && (re < NK_KEEP_T));
    if (!lane) { s_wins[warp] = w0; s_wins[warp + 4] = w1; s_wins[warp + 8] = w2; s_wins[warp + 12] = w3; }
    __syncthreads();
    int count = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (warp == i) b0 = count;
      if (warp + 4 == i) b1 = count;
      if (warp + 8 == i) b2 = count;
      if (warp + 12 == i) b3 = count;
      count += __popc(s_wins[i]);
    }
    compacted = (count == NK_KEEP_T);
    if (compacted) {
      const unsigned bit = 1u << lane;
      if (w0 & bit) s_sel[b0 + __popc(w0 & (bit - 1u))] = tid;
      if (w1 & bit) s_sel[b1 + __popc(w1 & (bit - 1u))] = tid + 128;
      if (w2 & bit) s_sel[b2 + __popc(w2 & (bit - 1u))] = tid + 256;
      if (w3 & bit) s_sel[b3 + __popc(w3 & (bit - 1u))] = tid + 384;
    }
  }

  if (!compacted) {
    for (int r = 0; r < NK_KEEP_T; ++r) {
      float best_v = __int_as_float(0xff800000);
      int best_i = -1;
      for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
        const float v = s_scores[kb];
        if (v == v && (best_i < 0 || v > best_v)) { best_v = v; best_i = kb; }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
      }
      if (!lane) { s_val[warp] = best_v; s_idx[warp] = best_i; }
      __syncthreads();
      if (tid == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 4; ++w) {
          if (s_idx[w] >= 0 && (fi < 0 || s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi))) {
            fv = s_val[w]; fi = s_idx[w];
          }
        }
        if (fi < 0) fi = (r < NK_BLK) ? r : 0;
        s_sel[r] = fi;
        s_scores[fi] = __int_as_float(0x7fc00000);
      }
      __syncthreads();
    }
    if (tid == 0) {
      for (int i = 1; i < NK_KEEP_T; ++i) {
        const int key = s_sel[i];
        int j = i - 1;
        while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
        s_sel[j + 1] = key;
      }
    }
  }
  __syncthreads();

  int32_t* out_idx = BlkIdx + ((size_t)gh * NQ_BLK + qb) * NK_KEEP_T;
  if (tid < NK_KEEP_T) out_idx[tid] = s_sel[tid];
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad; (void)b_lse; (void)b_mean; (void)b_pmass;
  (void)BlkIdx; (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

// ---------------------------------------------------------------------------
// Wide Kernel 4: Pure-16-bit Tensor Core Indirect-Gather Sparse Flash Attention
//   - BQ=32, RR=2 (shared BlkIdx + 2x Bias amortization), BK_SLAB=64, 128 threads (4 warps, MT=1).
//   - 40 KB 2-stage double-buffered SMEM -> 4 CTAs/SM = 16 warps/SM on 164 KB sm_80 (A100/A30),
//     2 CTAs/SM = 8 warps/SM on 100 KB sm_86.
//   - Direct on-the-fly cp.async gather from original L2-resident bias[H, N, stride] (0 B PairBias_sel!).
//   - HMMA.16816.F16 QK^T & PV + (score - mx) - 8 m8 scaling + HFMA2 minimax exp2 offload (--approx).
//   - Softmax denominator sums the exact FP16-rounded pa weights fed into PV (hadd2).
//   - Bitwise FP16/BF16 non-finite guard -> pvOvf sticky fallback; supports OT=half & OT=__nv_bfloat16,
//     both row (trOut=false) and direct-transposed col (trOut=true) coalesced uint4 stores.
// ---------------------------------------------------------------------------
template <class OT, int NK_KEEP_T, int HYB_EXP>
__global__ void __launch_bounds__(128, SPARSE_WIDE_MIN_BLOCKS)
sparseFlash80K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if SPARSEGRID80_WIDE_DEV
  static_assert((NK_KEEP_T % 8) == 0 && NK_KEEP_T >= 8 && NK_KEEP_T <= 32, "NK_KEEP_T must be 8, 16, 24, or 32");
  constexpr int D = 32, RR = 2, BQ = WIDE_QB, BK_SLAB = 64, SLABS = NK_KEEP_T / 8;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK_SLAB * D * 2;  // 16,384 B
  constexpr size_t B_BYTES  = (size_t)BQ * BK_SLAB * 2;          //  4,096 B
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;                // 20,480 B
  static_assert(2 * STAGE == WIDE_SMEM_BYTES, "exact 40 KB (4 CTAs/SM on 164 KB sm_80)");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q/Gate staging fits in idle stage");
  static_assert((size_t)4 * 16 * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");

  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int sBlk[NK_KEEP_T];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6;         // 0 or 1 (row in RR=2 pair)
  const int tr = tid & 63;         // 0..63
  const int warp = tr >> 5;        // 0 or 1 (query half: 0..15 or 16..31)
  const int lane = tid & 31;
  const int g_mma = lane >> 2;     // 0..7
  const int tig = lane & 3;        // 0..3

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  const int h = (int)(blockIdx.y / perHead);
  const uint32_t bRow = (uint32_t)(blockIdx.y % perHead) * (uint32_t)RR;
  const int qb = (int)blockIdx.x;
  const int q0 = qb * BQ;
  if (q0 >= n) return;

  const int g = (int)(bRow / WIDE_RB);  // both rows of the pair use the same list
  const int nqBlk = (int)gridDim.x;
  if (tid < NK_KEEP_T) {
    sBlk[tid] = BlkIdx[(((size_t)g * heads + h) * nqBlk + qb) * NK_KEEP_T + tid];
  }
  __syncthreads();

  uint32_t rl = bRow + (uint32_t)rg;
  if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const half* bHead = bias + (size_t)h * n * biasStride;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const int kvRow0 = tr >> 2;        // 0..15
  const int kvCol0 = (tr & 3) * 8;   // 0, 8, 16, 24
  const int bQi0 = tid >> 3;         // 0..15
  const int bKb = tid & 7;           // 0..7
  const bool bOk0 = (q0 + bQi0) < n;
  const bool bOk1 = (q0 + bQi0 + 16) < n;
  const bool warpLive = (q0 + warp * 16) < n;

  auto issueSlab = [&](int slab, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvBase = smBase + stOff + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = kvRow0 + k * 16;
      const int phys = sBlk[slab * 8 + (row >> 3)] * 8 + (row & 7);
      const bool ok = phys < n;
      const half* p = base + (size_t)(ok ? phys : 0) * posStride + Wd + kvCol0;
      const uint32_t dstK = kvBase + (uint32_t)(sgKvSwizzle(row, kvCol0) * 2);
      sgCp16z(dstK, p, ok);
      sgCp16z(dstK + (uint32_t)(BK_SLAB * D * 2), p + Wd, ok);
    }
    const int physK0 = sBlk[slab * 8 + bKb] * 8;
    const uint32_t bSm0 = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + ((bKb ^ (bQi0 & 7)) << 3)) * 2);
    sgCp16z(bSm0, bHead + (size_t)(bOk0 ? (q0 + bQi0) : 0) * biasStride + physK0, bOk0);
    sgCp16z(bSm0 + (uint32_t)(16 * 64 * 2), bHead + (size_t)(bOk1 ? (q0 + bQi0 + 16) : 0) * biasStride + physK0, bOk1);
    sgCpCommit();
  };

  // Prologue: issue Slab 0 async into Stage 0 while loading Q into idle Stage 1.
  issueSlab(0, 0);

  uint32_t qa[2][4];
  {
    half* Qs = reinterpret_cast<half*>(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const int i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qs + sgKvSwizzle(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * 1.4426950408889634f);
    const int qr = warp * 16 + (lane & 15);
    sgLdsm4(qa[0], (uint32_t)__cvta_generic_to_shared(Qs + sgKvSwizzle(qr, (lane >> 4) * 8)));
    sgLdsm4(qa[1], (uint32_t)__cvta_generic_to_shared(Qs + sgKvSwizzle(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = sgAsU32(__hmul2(sgAsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[4][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = sgAsH2(0xFBFFFBFFu);
  const __half2 h8 = __float2half2_rn(8.0f);

  auto computeSlab = [&](int slab, int st, bool isFirst) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
    const uint32_t V = K + (uint32_t)(BK_SLAB * D * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;

    uint32_t sh[8][2];
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t r4[4];
      sgLdsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    const uint32_t kLaneOff = (uint32_t)(sgKvSwizzle(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    sgLdsm4(kb[0], K + kLaneOff);

    if ((n & 7) != 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int phys0 = sBlk[slab * 8 + nt] * 8 + tig * 2;
        if (phys0 >= n) {
          sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
        } else if (phys0 + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) sgLdsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
      sgMma16816h(sh[nt], qa[0], kb[cur][0], kb[cur][1]);
      sgMma16816h(sh[nt], qa[1], kb[cur][2], kb[cur][3]);
    }

    __half2 x0 = sgAsH2(sh[0][0]), x1 = sgAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
      x0 = __hmax2_nan(x0, sgAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, sgAsH2(sh[nt][1]));
    }
    uint32_t m = sgAsU32(__hmax2_nan(sgAsH2(__byte_perm(sgAsU32(x0), sgAsU32(x1), 0x5410u)),
                                     sgAsH2(__byte_perm(sgAsU32(x0), sgAsU32(x1), 0x7632u))));
    m = sgAsU32(__hmax2_nan(sgAsH2(m), sgAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = sgAsU32(__hmax2_nan(sgAsH2(m), sgAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    sgLdsm4t(vb[0], V + (uint32_t)(sgKvSwizzle(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = isFirst ? sgAsH2(m) : __hmax2_nan(mxh, sgAsH2(m));
    if (!isFirst && __any_sync(0xffffffffu, sgAsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = sgEx2h2(sgAsU32(__hsub2(mxh, nm)));
      const __half2 hc0 = sgAsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = sgAsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[et][0] = sgAsU32(__hmul2(sgAsH2(o[et][0]), hc0));
        o[et][1] = sgAsU32(__hmul2(sgAsH2(o[et][1]), hc1));
      }
      lsH0 = sgAsU32(__hmul2(sgAsH2(lsH0), hc0));
      lsH1 = sgAsU32(__hmul2(sgAsH2(lsH1), hc1));
    }
    mxh = nm;

    const uint32_t nmU = sgAsU32(mxh);
    const __half2 hm0 = sgAsH2(__byte_perm(nmU, nmU, 0x1010u));
    const __half2 hm1 = sgAsH2(__byte_perm(nmU, nmU, 0x3232u));

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      // Subtract mx first, then 8 (avoids half(mx + 8) rounding loss at large finite biases).
      pa[0] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t][0]),     hm0), h8)));
      pa[1] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t][1]),     hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = sgEx2FmaM8(sgAsU32(__hsub2(sgAsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = sgEx2FmaM8(sgAsU32(__hsub2(sgAsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
      sgLdsm4t(vb[1], V + (uint32_t)(sgKvSwizzle(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
      sgMma16816h(o[0], pa, vb[0][0], vb[0][1]);
      sgMma16816h(o[1], pa, vb[0][2], vb[0][3]);
      if (t + 1 < 4) {
        sgLdsm4t(vb[0], V + (uint32_t)(sgKvSwizzle((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      }
      sgMmaPairAccLsum(o[2], o[3], lsH0, lsH1, pa, vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
    }
  };

#pragma unroll
  for (int slab = 0; slab < SLABS - 1; ++slab) {
    const int st = slab & 1;
    sgCpWait<0>(); __syncthreads();
    issueSlab(slab + 1, st ^ 1);
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  {
    const int last = SLABS - 1;
    const int st = last & 1;
    sgCpWait<0>(); __syncthreads();
    // Overlap Gate cp.async into idle stage (st ^ 1) with final slab compute.
    const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const bool ok = (q0 + qr) < n;
      sgCp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2),
              base + (size_t)(ok ? (q0 + qr) : 0) * posStride + 3 * Wd + kvCol0, ok);
    }
    sgCpCommit();
    if (warpLive) computeSlab(last, st, last == 0);
  }
  sgCpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(SLABS & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((SLABS - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(sgAsH2(lsH0));
  const float2 f1 = __half22float2(sgAsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(sgAsH2(o[et][0]));
    const float2 o1 = __half22float2(sgAsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * sgSigmH(a.x), y01 = o0.y * inv0 * sgSigmH(a.y);
    const float y10 = o1.x * inv1 * sgSigmH(b2.x), y11 = o1.y * inv1 * sgSigmH(b2.y);
    if constexpr (std::is_same_v<OT, half>) {
      *reinterpret_cast<half2*>(Ys + g_mma * (D + 8) + e)       = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(Ys + g_mma * (D + 8) + e)       = __floats2bfloat162_rn(y00, y01);
      *reinterpret_cast<__nv_bfloat162*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
    }
  }
  __syncwarp();

  uint32_t bad = 0u;
#pragma unroll
  for (int rowOff = 0; rowOff < 16; rowOff += 8) {
    const int r = rowOff + (lane >> 2);
    const int c = (lane & 3) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      if constexpr (std::is_same_v<OT, half>) {
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
               ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
               ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
      } else {
        bad |= ((v.x & 0x7F80u) == 0x7F80u) | ((v.x & 0x7F800000u) == 0x7F800000u) |
               ((v.y & 0x7F80u) == 0x7F80u) | ((v.y & 0x7F800000u) == 0x7F800000u) |
               ((v.z & 0x7F80u) == 0x7F80u) | ((v.z & 0x7F800000u) == 0x7F800000u) |
               ((v.w & 0x7F80u) == 0x7F80u) | ((v.w & 0x7F800000u) == 0x7F800000u);
      }
      *reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c) = v;
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && pvOvf) {
    atomicExch(pvOvf, 1u);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)BlkIdx; (void)out;
  (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

template <class OT, int NK_KEEP_T>
inline bool launchWideForK(const half* qkvg, const half* bias, int stride, OT* out,
                           int n, int heads, size_t rows, float scale, bool trOut,
                           void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  if (!bias || !metaBuf || heads < 4 || heads > 16 || rows == 0 || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  const int nqBlk = (n + WIDE_QB - 1) / WIDE_QB;
  const int nkBlk = (n + BK - 1) / BK;
  if (stride < nkBlk * BK || nkBlk > MAX_NK_BLK || NK_KEEP_T >= nkBlk) return false;

  const size_t Wd = (size_t)heads * D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outRowStride = trOut ? Wd : (size_t)n * Wd;
  const size_t outPosStride = trOut ? rows * Wd : Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) return false;

  const int B = (int)rows;
  const int G = (B + WIDE_RB - 1) / WIDE_RB;
  const MetaLayout m = layoutWideFor(n, rows, heads, NK_KEEP_T);
  char* base = static_cast<char*>(metaBuf);
  float* Q_blk = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad = reinterpret_cast<float*>(base + m.offKrad);
  float* b_lse = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  float* b_pm = reinterpret_cast<float*>(base + m.offBpm);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

  wide_pool_qk_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, K_blk, k_rad, B, n, heads, nqBlk, nkBlk);
  wide_agg_bias_k<<<dim3((unsigned)nqBlk, (unsigned)heads), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
  wide_topk_k<NK_KEEP_T><<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, BlkIdx, heads, nqBlk, nkBlk, scale);

  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(WIDE_RB - 1);
  if (per == 0) per = WIDE_RB;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const size_t gOff = (at / WIDE_RB) * (size_t)heads * nqBlk * NK_KEEP_T;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    if constexpr (std::is_same_v<OT, half>) {
      sparseFlash80K<half, NK_KEEP_T, LF_SPARSE_GRID80_WIDE_HYB_EXP><<<grid, 128, WIDE_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOff, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    } else {
      sparseFlash80K<__nv_bfloat16, NK_KEEP_T, LF_SPARSE_GRID80_WIDE_HYB_EXP><<<grid, 128, WIDE_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOff, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  }
  return true;
}

template <class OT>
inline bool launchWideImpl(const half* qkvg, const half* bias, int stride, OT* out,
                           int n, int heads, size_t rows, float scale, bool trOut,
                           void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
    if (n >= WIDE_LONG_MIN_N) {
      return launchWideForK<OT, WIDE_NK_LONG>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
    }
  }
  return launchWideForK<OT, WIDE_NK_KEEP>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
}

}  // namespace
#endif  // LF_SPARSE_GRID80_WIDE_SM80

bool wideReady() {
#if LF_SPARSE_GRID80_WIDE_SM80
  static thread_local int state = -1;
  if (state >= 0) return state != 0;
  int dev = -1, major = -1, minor = -1, maxSmemOptIn = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  const int cc = major * 10 + minor;
  const bool ccOk = LF_SPARSE_GRID80_WIDE_SM86 ? (cc == 80 || cc == 86) : (cc == 80);
  if (!ccOk || (size_t)maxSmemOptIn < WIDE_SMEM_BYTES || (size_t)perSm < 2 * WIDE_SMEM_BYTES) {
    state = 0;
    return false;
  }
  cudaFuncAttributes aH{}, aB{}, aP{}, aA{}, aT{};
  bool ok =
      cudaFuncGetAttributes(&aH, sparseFlash80K<half, WIDE_NK_KEEP, LF_SPARSE_GRID80_WIDE_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aB, sparseFlash80K<__nv_bfloat16, WIDE_NK_KEEP, LF_SPARSE_GRID80_WIDE_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aP, wide_pool_qk_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aA, wide_agg_bias_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aT, wide_topk_k<WIDE_NK_KEEP>) == cudaSuccess &&
      aH.ptxVersion >= 80 && aH.ptxVersion < 89 &&
      aB.ptxVersion >= 80 && aB.ptxVersion < 89 &&
      aP.ptxVersion >= 80 && aP.ptxVersion < 89 &&
      aA.ptxVersion >= 80 && aA.ptxVersion < 89 &&
      aT.ptxVersion >= 80 && aT.ptxVersion < 89;
  if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
    cudaFuncAttributes aHL{}, aBL{}, aTL{};
    ok = ok &&
        cudaFuncGetAttributes(&aHL, sparseFlash80K<half, WIDE_NK_LONG, LF_SPARSE_GRID80_WIDE_HYB_EXP>) == cudaSuccess &&
        cudaFuncGetAttributes(&aBL, sparseFlash80K<__nv_bfloat16, WIDE_NK_LONG, LF_SPARSE_GRID80_WIDE_HYB_EXP>) == cudaSuccess &&
        cudaFuncGetAttributes(&aTL, wide_topk_k<WIDE_NK_LONG>) == cudaSuccess &&
        aHL.ptxVersion >= 80 && aHL.ptxVersion < 89 &&
        aBL.ptxVersion >= 80 && aBL.ptxVersion < 89 &&
        aTL.ptxVersion >= 80 && aTL.ptxVersion < 89;
  }
  if (!ok) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  bool setOk =
      cudaFuncSetAttribute(sparseFlash80K<half, WIDE_NK_KEEP, LF_SPARSE_GRID80_WIDE_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM_BYTES) == cudaSuccess &&
      cudaFuncSetAttribute(sparseFlash80K<__nv_bfloat16, WIDE_NK_KEEP, LF_SPARSE_GRID80_WIDE_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM_BYTES) == cudaSuccess;
  if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
    setOk = setOk &&
        cudaFuncSetAttribute(sparseFlash80K<half, WIDE_NK_LONG, LF_SPARSE_GRID80_WIDE_HYB_EXP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM_BYTES) == cudaSuccess &&
        cudaFuncSetAttribute(sparseFlash80K<__nv_bfloat16, WIDE_NK_LONG, LF_SPARSE_GRID80_WIDE_HYB_EXP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM_BYTES) == cudaSuccess;
  }
  if (!setOk) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  state = 1;
  return true;
#else
  return false;
#endif
}

bool launchWideF16(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, bool trOut,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
#if LF_SPARSE_GRID80_WIDE_SM80
  return launchWideImpl<half>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
#else
  (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows;
  (void)scale; (void)trOut; (void)metaBuf; (void)pvOvf; (void)stream;
  return false;
#endif
}

bool launchWideBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                    int n, int heads, size_t rows, float scale, bool trOut,
                    void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
#if LF_SPARSE_GRID80_WIDE_SM80
  return launchWideImpl<__nv_bfloat16>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
#else
  (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows;
  (void)scale; (void)trOut; (void)metaBuf; (void)pvOvf; (void)stream;
  return false;
#endif
}

bool ready() {
  cudaFuncAttributes a{};
#if LF_SPARSE_GRID80_QB16
  if (cudaFuncGetAttributes(&a, qb16::direct_bias_exp2_qb16_k) != cudaSuccess ||
      a.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#elif LF_SPARSE_GRID80_ANISO
  if (cudaFuncGetAttributes(&a, aniso::direct_bias_exp2_aniso_k) != cudaSuccess ||
      (a.ptxVersion < 80 && a.binaryVersion < 80)) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  if (cudaFuncGetAttributes(&a, bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8) != cudaSuccess || a.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
  // A later Ampere device can load an SM80 cubin. Only select this tile
  // on the device family it was measured on. ready() runs before capture.
  int dev = -1, major = -1, minor = -1;
  fixed80 = a.binaryVersion == 80 && a.ptxVersion == 80 &&
            cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            major == 8 && minor == 0;
#endif
  return true;
#endif
}

#if LF_SPARSE_GRID80_RECALL
namespace recall {

constexpr int HIST = 1024;                 // omitted-mass fraction, for the percentile
__device__ double d_acc[6];                // 0 omitted, 1 samples, 2 over 1%, 3 relErr, 4 cosine, 5 retained
__device__ double d_head[8][2];            // per head: summed omitted, count
__device__ double d_dir[2][2];             // per direction (the caller alternates), the same
// Per call index, so depth can be split into thirds at report time against the observed maximum.
// Binning as (call % 3) would be cyclic, not positional: with 404 calls a fold the three bins
// interleave across every depth and the row says nothing.
constexpr int CALLB = 256;
__device__ double d_call[CALLB][2];
__device__ double d_tail[2][2];            // 0 the 96-call cycle, 1 the last ten pairs
// The gate decides whether a dropped mass reaches the model at all: the head's output is
// sigmoid(gate) * (sum w V / sum w), gate at slot 12+h as Q is at h, K at 4+h, V at 8+h.
// [bin][0] sum of the gated difference squared, [1] sum of the gated dense squared,
// [2] sum of the mean gate, [3] count. bin 1 is the tail, omitted > 0.9.
__device__ double d_gate[2][4];
// The residual ratio WARP and KITE asked for. The gated delta is per head and PRE-projection (32
// channels); the residual it lands in is POST-projection (C channels), so the delta has to go
// through the output projection before the two can be divided - a pooled pair RMS cannot normalise
// it. Projection is linear, so each head projects its own 32 channels through rows [h*32, h*32+32)
// of Wout and the four are summed AT THE POSITION before squaring, which is why every head of a
// query block now samples the same query.
constexpr int MAXQB = 1024;
__device__ float d_proj[MAXQB * 128];     // over the four heads: the projected gated delta
__device__ float d_sprs[MAXQB * 128];     // over the four heads: the projected gated sparse output
__device__ float d_before[MAXQB * 128];   // the destination as it stands before this attention adds
__device__ int d_pos[MAXQB][2];           // each query block's sampled (row, query)
__device__ double d_resid[3];             // 0 projected delta^2, 1 pre-add destination^2, 2 samples
__device__ double d_check[4];
__device__ int d_gsel[3];              // 0 min group, 1 max group, 2 the G in force             // the end-to-end check: 0 error^2, 1 actual^2, 2 samples
__device__ unsigned long long d_hist[HIST];

// One block per (head, query block); one sampled row and query each. Exact softmax over every key.
__global__ void recall_k(const half* __restrict__ qkvg, const half* __restrict__ bias_log2,
                         const int32_t* __restrict__ BlkIdx, int gSel, int B, int N, int stride,
                         int nqBlk, int nkBlk, float scaleLog2, int dir, int callBin, int tail,
                         const half* __restrict__ Wout, int projOn) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int b = min(B - 1, gSel * RB + (qb & (RB - 1)));
  // Head-independent on purpose. The four heads of a query block have to sample the SAME query or
  // their projected deltas cannot be summed at a position before squaring (KITE: "once per shared
  // four-head query"; WARP: "compare like positions only"). The spread h used to give is kept by
  // varying with qb instead. Every statistic below is re-measured under this sampling.
  const int q = min(N - 1, qb * QB + ((qb * 7) & (QB - 1)));
  const int lastBlk = (N - 1) / BK;

  extern __shared__ float sh[];
  float* s_w = sh;                           // [N]      each key's weight, unnormalised
  float* s_q = s_w + N;                      // [32]     the query vector
  int* s_sel = (int*)(s_q + 32);             // [nkBlk]  1 where the selector kept the block
  __shared__ float s_mx[4];
  __shared__ float s_od[32], s_os[32], s_g[32];

  for (int kb = tid; kb < nkBlk; kb += blockDim.x) s_sel[kb] = 0;
  if (tid < 32) { s_od[tid] = 0.f; s_os[tid] = 0.f; s_g[tid] = 0.f; }
  if (tid < 32) s_q[tid] = __half2float(qkvg[(((size_t)b * N + q) * 16 + h) * 32 + tid]);
  __syncthreads();

#if LF_SPARSE_GRID80_RECALL == 2
  // KITE's control names its own blocks - 0 to 14 and the last - rather than taking the selector's,
  // so the expected counts hold whatever the selector would have chosen.
  for (int i = tid; i < 15; i += blockDim.x) if (i < nkBlk) s_sel[i] = 1;
  if (tid == 0) s_sel[lastBlk] = 1;
#else
  const int32_t* sel = BlkIdx + (((size_t)gSel * HEADS + h) * nqBlk + qb) * NK_KEEP;
  for (int i = tid; i < NK_KEEP; i += blockDim.x) {
    const int kb = sel[i];
    if (kb >= 0 && kb < nkBlk) s_sel[kb] = 1;
  }
#endif
  __syncthreads();

  const half* bq = bias_log2 + (size_t)h * N * stride + (size_t)q * stride;
  float mx = -1e30f;
  for (int k = tid; k < N; k += blockDim.x) {
#if LF_SPARSE_GRID80_RECALL == 2
    // KITE's control: no QK at all, the bias +1 (log2) on a selected key and 0 elsewhere
    const float l = s_sel[k / BK] ? 1.f : 0.f;
#else
    const half* krow = qkvg + (((size_t)b * N + k) * 16 + (4 + h)) * 32;
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) dot += s_q[d] * __half2float(krow[d]);
    const float l = fmaf(dot, scaleLog2, __half2float(bq[k]));   // log2 throughout
#endif
    s_w[k] = l;
    mx = fmaxf(mx, l);
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, m));
  if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
  __syncthreads();
  if (!tid) { float a = s_mx[0]; for (int i = 1; i < 4; ++i) a = fmaxf(a, s_mx[i]); s_mx[0] = a; }
  __syncthreads();
  mx = s_mx[0];
  for (int k = tid; k < N; k += blockDim.x) s_w[k] = exp2f(s_w[k] - mx);
  __syncthreads();

  // the two outputs, a channel a thread: dense over every key, sparse over the kept blocks alone,
  // each normalised by ITS OWN weight sum, which is what the shipped kernel does
  if (tid < 32) {
    float od = 0.f, os = 0.f, zd = 0.f, zs = 0.f;
    for (int k = 0; k < N; ++k) {
      const float w = s_w[k];
#if LF_SPARSE_GRID80_RECALL == 2
      const float v = (k / BK == lastBlk) ? 1.f : 0.f;           // V = 1 on the last block alone
#else
      const float v = __half2float(qkvg[(((size_t)b * N + k) * 16 + (8 + h)) * 32 + tid]);
#endif
      od += w * v; zd += w;
      if (s_sel[k / BK]) { os += w * v; zs += w; }
    }
    s_od[tid] = zd > 0.f ? od / zd : 0.f;
    s_os[tid] = zs > 0.f ? os / zs : 0.f;
    const float gr = __half2float(qkvg[(((size_t)b * N + q) * 16 + (12 + h)) * 32 + tid]);
    s_g[tid] = 1.f / (1.f + __expf(-gr));           // the head's own sigmoid gate, per channel
  }
  __syncthreads();

  // Through the output projection, into a per-position accumulator the four heads share.
  if (projOn && qb < MAXQB && Wout) {
    for (int c = tid; c < 128; c += blockDim.x) {
      float dacc = 0.f, sacc = 0.f;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const float w = __half2float(Wout[(size_t)(h * 32 + d) * 128 + c]);
        const float gv = s_g[d];
        dacc = fmaf(gv * (s_os[d] - s_od[d]), w, dacc);
        sacc = fmaf(gv * s_os[d], w, sacc);
      }
      atomicAdd(&d_proj[(size_t)qb * 128 + c], dacc);
      atomicAdd(&d_sprs[(size_t)qb * 128 + c], sacc);
    }
    if (tid == 0 && h == 0) { d_pos[qb][0] = b; d_pos[qb][1] = q; }
  }

  if (!tid) {
    double total = 0.0, got = 0.0;
    int live = 0;
    for (int k = 0; k < N; ++k) {
      total += s_w[k];
      if (s_sel[k / BK]) { got += s_w[k]; ++live; }
    }
    const double omitted = total > 0.0 ? (total - got) / total : 0.0;
    double dd = 0.0, ds = 0.0, dot = 0.0;
    for (int d = 0; d < 32; ++d) {
      const double a = s_od[d], c = s_os[d];
      dd += a * a; ds += c * c; dot += a * c;
    }
    const double rel = dd > 0.0 ? sqrt(fmax(0.0, dd + ds - 2.0 * dot) / dd) : 0.0;
    const double cosS = (dd > 0.0 && ds > 0.0) ? dot / sqrt(dd * ds) : 1.0;

    atomicAdd(&d_acc[0], omitted);
    atomicAdd(&d_acc[1], 1.0);
    atomicAdd(&d_acc[2], omitted > 0.01 ? 1.0 : 0.0);
    atomicAdd(&d_acc[3], rel);
    atomicAdd(&d_acc[4], cosS);
    atomicAdd(&d_acc[5], 1.0 - omitted);
    int bin = (int)(omitted * (HIST - 1) + 0.5);
    bin = bin < 0 ? 0 : (bin >= HIST ? HIST - 1 : bin);
    atomicAdd(&d_hist[bin], 1ull);
    if (h < 8) { atomicAdd(&d_head[h][0], omitted); atomicAdd(&d_head[h][1], 1.0); }
    atomicAdd(&d_dir[dir & 1][0], omitted); atomicAdd(&d_dir[dir & 1][1], 1.0);
    atomicAdd(&d_call[callBin][0], omitted); atomicAdd(&d_call[callBin][1], 1.0);
    atomicAdd(&d_tail[tail][0], omitted); atomicAdd(&d_tail[tail][1], 1.0);
    {
      double gd2 = 0.0, gdiff2 = 0.0, gsum = 0.0;
      for (int d = 0; d < 32; ++d) {
        const double gv = s_g[d], a = gv * s_od[d], c = gv * s_os[d];
        gd2 += a * a; gdiff2 += (c - a) * (c - a); gsum += gv;
      }
      const int gb = omitted > 0.9 ? 1 : 0;
      atomicAdd(&d_gate[gb][0], gdiff2);
      atomicAdd(&d_gate[gb][1], gd2);
      atomicAdd(&d_gate[gb][2], gsum / 32.0);
      atomicAdd(&d_gate[gb][3], 1.0);
    }
#if LF_SPARSE_GRID80_RECALL == 2
    if (qb == 0 && h == 0)
      printf("control: N=%d  live selected keys %d  omitted mass %.0f/%.0f  sparse output 1/%.0f\n",
             N, live, total - got, total, s_os[0] > 0.f ? 1.0 / s_os[0] : 0.0);
#else
    (void)live;
#endif
  }
#else
  (void)qkvg; (void)bias_log2; (void)BlkIdx; (void)gSel; (void)B; (void)N; (void)stride;
  (void)nqBlk; (void)nkBlk; (void)scaleLog2; (void)dir; (void)callBin; (void)tail;
  (void)Wout; (void)projOn;
#endif
}

// The end-to-end check is skipped on fused output paths, so clear the per-call accumulators here
// rather than relying on recall_check_k to reset them after an unfused projection.
__global__ void recall_clear_k(int nqBlk) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nqBlk * 128) {
    d_proj[i] = 0.f;
    d_sprs[i] = 0.f;
  }
}

// Runs after recall_k in the same stream, so d_proj already holds all four heads. It reads the
// destination BEFORE the output projection writes to it - the pre-add residual WARP named - and
// keeps a copy so recall_check_k can see what the projection actually added.
__global__ void recall_resid_k(const float* __restrict__ dest, int pair16, int n, int C,
                               int r0, int tr, int nqBlk) {
  const int qb = blockIdx.x;
  if (qb >= nqBlk || qb >= MAXQB) return;
  const int b = d_pos[qb][0], q = d_pos[qb][1];
  const size_t r = (size_t)(r0 + b);
  const size_t pe = tr ? (size_t)q * (size_t)n + r : r * (size_t)n + (size_t)q;
  double num = 0.0, den = 0.0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float p = d_proj[(size_t)qb * C + c];
    const float dv = pair16
        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dest)[pe * (size_t)C + c])
        : dest[pe * (size_t)C + c];
    d_before[(size_t)qb * C + c] = dv;
    num += (double)p * (double)p;
    den += (double)dv * (double)dv;
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) {
    num += __shfl_xor_sync(~0u, num, m);
    den += __shfl_xor_sync(~0u, den, m);
  }
  if ((threadIdx.x & 31) == 0) { atomicAdd(&d_resid[0], num); atomicAdd(&d_resid[1], den); }
  if (threadIdx.x == 0) atomicAdd(&d_resid[2], 1.0);
}

// The end-to-end check, run after the projection has written: what the shipped projection ACTUALLY
// added at this position against what the diagnostic predicts it added. One number that tests the
// weight layout, the pair index, the gate and the sparse recomputation together - the whole chain
// the ratio rests on. Without it the ratio would be inferred rather than verified.
__global__ void recall_check_k(const float* __restrict__ dest, int pair16, int n, int C,
                               int r0, int tr, int nqBlk, const float* __restrict__ outBias) {
  const int qb = blockIdx.x;
  if (qb >= nqBlk || qb >= MAXQB) return;
  const int b = d_pos[qb][0], q = d_pos[qb][1];
  const size_t r = (size_t)(r0 + b);
  const size_t pe = tr ? (size_t)q * (size_t)n + r : r * (size_t)n + (size_t)q;
  double e2 = 0.0, a2 = 0.0, p2 = 0.0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float after = pair16
        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dest)[pe * (size_t)C + c])
        : dest[pe * (size_t)C + c];
    const double actual = (double)after - (double)d_before[(size_t)qb * C + c];
    const double pred = (double)d_sprs[(size_t)qb * C + c] + (outBias ? (double)outBias[c] : 0.0);
    e2 += (actual - pred) * (actual - pred);
    a2 += actual * actual;
    p2 += pred * pred;
    d_proj[(size_t)qb * C + c] = 0.f;      // ready for the next call
    d_sprs[(size_t)qb * C + c] = 0.f;
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) {
    e2 += __shfl_xor_sync(~0u, e2, m);
    a2 += __shfl_xor_sync(~0u, a2, m);
    p2 += __shfl_xor_sync(~0u, p2, m);
  }
  if ((threadIdx.x & 31) == 0) { atomicAdd(&d_check[0], e2); atomicAdd(&d_check[1], a2); atomicAdd(&d_check[3], p2); }
  if (threadIdx.x == 0) atomicAdd(&d_check[2], 1.0);
}

__global__ void note_group_k(int g, int G) {
  atomicMin(&d_gsel[0], g);
  atomicMax(&d_gsel[1], g);
  d_gsel[2] = G;
}
inline void noteGroup(int g, int G, cudaStream_t s) {
  static std::atomic<bool> init{false};
  bool e = false;
  if (init.compare_exchange_strong(e, true)) {
    const int seed[3] = {1 << 30, -1, 0};
    cudaMemcpyToSymbolAsync(d_gsel, seed, sizeof(seed), 0, cudaMemcpyHostToDevice, s);
  }
  note_group_k<<<1, 1, 0, s>>>(g, G);
}

inline void report() {
  static std::atomic<bool> done{false};
  bool e = false;
  if (!done.compare_exchange_strong(e, true)) return;
  double a[6] = {0, 0, 0, 0, 0, 0}, hd[8][2] = {}, dr[2][2] = {}, cb[CALLB][2] = {};
  unsigned long long hist[HIST] = {0};
  if (cudaMemcpyFromSymbol(a, d_acc, sizeof(a)) != cudaSuccess) return;
  if (a[1] <= 0) return;
  cudaMemcpyFromSymbol(hd, d_head, sizeof(hd));
  cudaMemcpyFromSymbol(dr, d_dir, sizeof(dr));
  cudaMemcpyFromSymbol(cb, d_call, sizeof(cb));
  cudaMemcpyFromSymbol(hist, d_hist, sizeof(hist));
  const double n = a[1];
  unsigned long long seen = 0, want = (unsigned long long)(0.99 * n);
  double p99 = 1.0;
  for (int i = 0; i < HIST; ++i) { seen += hist[i]; if (seen >= want) { p99 = (double)i / (HIST - 1); break; } }
  fprintf(stderr,
          "sparse-grid omitted mass: %.0f samples | mean %.4f | p99 %.4f | %.1f%% of rows over 1%%\n",
          n, a[0] / n, p99, 100.0 * a[2] / n);
  fprintf(stderr, "sparse-grid output: mean relative change %.4f | cosine %.6f | retained %.4f\n",
          a[3] / n, a[4] / n, a[5] / n);
  fprintf(stderr, "  by head:  ");
  for (int i = 0; i < 8; ++i) if (hd[i][1] > 0) fprintf(stderr, "h%d %.4f  ", i, hd[i][0] / hd[i][1]);
  fprintf(stderr, "\n  by direction:  ");
  for (int i = 0; i < 2; ++i) if (dr[i][1] > 0) fprintf(stderr, "d%d %.4f  ", i, dr[i][0] / dr[i][1]);
  // pass 0 (buckets 0-47) against the thrice-replayed body (48-95), paired at matching offsets,
  // with the last ten pairs kept apart. The bucket is a host launch index, so graph replay reuses
  // captured values and these are NOT chronological thirds.
  double p0o = 0, p0c = 0, pro = 0, prc = 0, paired = 0;
  int offsets = 0;
  for (int i = 0; i < 48 && i + 48 < CALLB; ++i) {
    if (cb[i][1] <= 0 || cb[i + 48][1] <= 0) continue;
    const double a0 = cb[i][0] / cb[i][1], a1 = cb[i + 48][0] / cb[i + 48][1];
    p0o += cb[i][0]; p0c += cb[i][1];
    pro += cb[i + 48][0]; prc += cb[i + 48][1];
    paired += a1 - a0; ++offsets;
  }
  double tl[2][2] = {};
  cudaMemcpyFromSymbol(tl, d_tail, sizeof(tl));
  fprintf(stderr, "\n  pass 0 (buckets 0-47) %.4f | replayed body (48-95) %.4f | paired mean change %+.4f over %d offsets",
          p0c > 0 ? p0o / p0c : 0.0, prc > 0 ? pro / prc : 0.0,
          offsets ? paired / offsets : 0.0, offsets);
  if (tl[1][1] > 0)
    fprintf(stderr, "\n  the last ten pairs, kept apart: %.4f over %.0f samples", tl[1][0] / tl[1][1], tl[1][1]);
  double gt[2][4] = {};
  cudaMemcpyFromSymbol(gt, d_gate, sizeof(gt));
  fprintf(stderr, "\n  gated change over this layer's own gated output, and how open the gate is:");
  for (int i = 0; i < 2; ++i) {
    if (gt[i][3] <= 0) continue;
    fprintf(stderr, "\n    %-18s rel %.4f | gate %.4f | %.0f samples",
            i ? "tail (omit > 0.9)" : "the rest",
            gt[i][1] > 0 ? sqrt(gt[i][0] / gt[i][1]) : 0.0, gt[i][2] / gt[i][3], gt[i][3]);
  }
  {
    const double n2 = gt[0][3] + gt[1][3];
    if (n2 > 0)
      fprintf(stderr, "\n    %-18s rel %.4f | gate %.4f | absolute gated-change RMS %.6g",
              "all rows", (gt[0][1] + gt[1][1]) > 0 ? sqrt((gt[0][0] + gt[1][0]) / (gt[0][1] + gt[1][1])) : 0.0,
              (gt[0][2] + gt[1][2]) / n2, sqrt((gt[0][0] + gt[1][0]) / (32.0 * n2)));
  }
  {
    double rs[3] = {}, ck[4] = {};
    int gs[3] = {};
    cudaMemcpyFromSymbol(gs, d_gsel, sizeof(gs));
    if (gs[1] >= 0)
      fprintf(stderr, "\n  sampled row groups %d-%d of %d (rows %d-%d)",
              gs[0], gs[1], gs[2] - 1, gs[0] * RB, (gs[1] + 1) * RB - 1);
    cudaMemcpyFromSymbol(rs, d_resid, sizeof(rs));
    cudaMemcpyFromSymbol(ck, d_check, sizeof(ck));
    if (rs[2] > 0) {
      const double cells = rs[2] * 128.0;
      fprintf(stderr,
              "\n  magnitudes (RMS a channel): destination %.6g | projected delta %.6g"
              " | ratio of the two %.1f",
              sqrt(rs[1] / cells), sqrt(rs[0] / cells),
              rs[0] > 0 ? sqrt(rs[1] / rs[0]) : 0.0);
      if (ck[2] > 0)
        fprintf(stderr, "\n  the projection actually added %.6g | predicted %.6g",
                sqrt(ck[1] / cells), sqrt(ck[3] / cells));
    }
    if (rs[2] > 0 && rs[1] > 0)
      fprintf(stderr,
              "\n  projected gated delta over the pre-add destination: %.4f  (%.0f positions)",
              sqrt(rs[0] / rs[1]), rs[2]);
    if (ck[2] > 0 && ck[1] > 0) {
      // The destination is bf16 (8 mantissa bits), so "after - before" rounds twice and the
      // difference carries a floor of sqrt(2) * destRMS * 2^-8 / sqrt(12). When the residual
      // dwarfs what this attention adds, that floor is percent-level and the check cannot see
      // below it - a smaller threshold would only be measuring bf16, not the projection.
      const double cells = rs[2] * 128.0;
      const double got = sqrt(ck[0] / ck[1]);
      const double floorRel =
          sqrt(2.0) * (sqrt(rs[1] / cells) * (1.0 / 256.0) / sqrt(12.0)) / sqrt(ck[1] / cells);
      fprintf(stderr,
              "\n  end-to-end check: predicted vs what the projection added, %.4f relative"
              " against a bf16 floor of %.4f (%.2fx) - %s  (%.0f positions)",
              got, floorRel, floorRel > 0 ? got / floorRel : 0.0,
              got <= 2.0 * floorRel ? "at the floor, the projection agrees"
                                    : "ABOVE the floor, the projection does NOT agree",
              ck[2]);
    }
  }
  fprintf(stderr, "\n");
}

inline void arm() {
  static std::atomic<bool> once{false};
  bool e = false;
  if (once.compare_exchange_strong(e, true)) std::atexit(report);
}

}  // namespace recall

void recallCheck(float* dest, bool pair16, int n, int C, int r0, bool tr, int nqBlk,
                 const float* outBias, cudaStream_t stream) {
  if (!dest || nqBlk <= 0 || C != 128) return;
  recall::recall_check_k<<<(unsigned)nqBlk, 128, 0, stream>>>(
      dest, pair16 ? 1 : 0, n, C, r0, tr ? 1 : 0, nqBlk, outBias);
}
#endif

void launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t rows, float scale, void* metaBuf, half* biasSelBuf, unsigned* pvOvf, cudaStream_t stream) {
  (void)pvOvf;
  const int B = (int)rows;
  const int G = (B + RB - 1) / RB;
  const int nqBlk = (n + QB - 1) / QB;
  const int nkBlk = (n + BK - 1) / BK;

  const MetaLayout m = layout(n, rows);
  char* base = static_cast<char*>(metaBuf);
  float* b_lse = reinterpret_cast<float*>(base + m.offBlse);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

#if LF_SPARSE_GRID80_QB16
  (void)biasSelBuf;
  half* Q32 = reinterpret_cast<half*>(base + m.offQblk);
  float* Qrad = reinterpret_cast<float*>(base + m.offQrad);
  half* K32 = reinterpret_cast<half*>(base + m.offKblk);
  float* Krad = reinterpret_cast<float*>(base + m.offKrad);
  qb16::pool_qb16_k<<<dim3((unsigned)nqBlk, (unsigned)G), 256, 0, stream>>>(
      qkvg, Q32, Qrad, K32, Krad, B, n, nqBlk, nkBlk);
  qb16::agg_bias_lse_qb16_k<<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, n, stride, nqBlk, nkBlk);
  qb16::select_topk_qb16_k<NK_KEEP><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q32, Qrad, K32, Krad, b_lse, BlkIdx, nqBlk, nkBlk, scale, pvOvf);
  const dim3 attGrid((unsigned)nqBlk, (unsigned)(HEADS * B), 1u);
  qb16::direct_bias_exp2_qb16_k<<<attGrid, 32, SMEM_BYTES, stream>>>(
      qkvg, bias, BlkIdx, out, B, n, stride, nqBlk, scale * 1.4426950408889634f, pvOvf);
#elif LF_SPARSE_GRID80_ANISO
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  (void)biasSelBuf;
  half* Q64 = reinterpret_cast<half*>(base + m.offQblk);
  half* K64 = reinterpret_cast<half*>(base + m.offKblk);
  aniso::pool_aniso64_k<aniso::ANISO_STRIDE><<<dim3((unsigned)nqBlk, (unsigned)G), 256, 0, stream>>>(
      qkvg, Q64, K64, B, n, nqBlk, nkBlk);
  aniso::agg_bias_aniso_k<<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, b_mean, n, stride, nqBlk, nkBlk);
  aniso::select_topk_aniso_k<NK_KEEP><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q64, K64, b_lse, b_mean, BlkIdx, nqBlk, nkBlk, scale);
  const dim3 attGrid((unsigned)nqBlk, (unsigned)(HEADS * B), 1u);
  aniso::direct_bias_exp2_aniso_k<<<attGrid, 64, SMEM_BYTES, stream>>>(
      qkvg, bias, BlkIdx, out, B, n, stride, nqBlk, scale * aniso::LOG2E);
#else
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  float* Q_blk = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad = reinterpret_cast<float*>(base + m.offKrad);
  float* b_pm = reinterpret_cast<float*>(base + m.offBpm);

  pool_direct_qkvg_k<QB, false><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, B, n, G, nqBlk, 0);
  pool_direct_qkvg_k<BK, true><<<dim3((unsigned)((nkBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, K_blk, k_rad, B, n, G, nkBlk, 4);
  agg_bias_evolved_k<BK><<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
  evolved_topk_gather_bias_k<BK><<<dim3((unsigned)nqBlk, (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, bias, BlkIdx, biasSelBuf,
      n, stride, nqBlk, nkBlk, scale);

#if LF_SPARSE_GRID80_RECALL
  {
    // measurement only, one row group a call, so it stays off the critical path. The caller runs
    // the two triangle directions as consecutive calls, so their parity stands in for direction,
    // and the call's own index for depth through the fold.
    static std::atomic<unsigned> calls{0};
    const unsigned c = calls.fetch_add(1u);
    // The sampled row group must not drift between a bucket and its partner, or buckets 0-47 and
    // 48-95 compare different rows and the pairing is lost: those are host calls 96 apart, and
    // c % G shifts the group by 96 % G - 21, 96, 96 at 600, 1000, 1400 tokens, which matches 0 of
    // 96 offsets (KITE). Sampling on (c % 96) % G instead holds the row fixed across the pair.
    // (c % 96) % G held the row fixed across a pair but only ever named groups 0-95, so with G =
    // 125 at 1,000 tokens and 175 at 1,400 every row from 768 up went unsampled - the whole last
    // quarter at 1,400 (WARP). This walks the 96 buckets across the full row range and keeps the
    // pairing: 96/96 matching call pairs, 75/96/96 distinct groups spanning 0-74, 0-124 and 0-174,
    // and 5 of the 20 tail calls in the last quarter, checked on CPU before adopting it.
    const unsigned i96 = (37u * (c % 96u)) % 96u;
    const int gSel = (int)(((2u * i96 + 1u) * (unsigned)G) / 192u);
    const int callBin = (int)((c / 2u) < (unsigned)recall::CALLB ? (c / 2u) : (unsigned)(recall::CALLB - 1));
    const int tail = c >= 192u ? 1 : 0;     // the last ten pairs sit outside the 96-call cycle
    const size_t shm = ((size_t)n + 32) * sizeof(float) + (size_t)nkBlk * sizeof(int);
    // The residual ratio only runs where the caller handed us a real destination and the shape the
    // projection assumes. Under the control (RECALL == 2) the outputs are synthetic, so it stays off.
    const bool projOn = RECALL_DEST.on && RECALL_DEST.C == 128 && RECALL_DEST.pair &&
                        RECALL_DEST.Wout && LF_SPARSE_GRID80_RECALL != 2;
    if (projOn) {
      const int clearQb = nqBlk < recall::MAXQB ? nqBlk : recall::MAXQB;
      recall::recall_clear_k<<<(clearQb * 128 + 255) / 256, 256, 0, stream>>>(clearQb);
    }
    recall::noteGroup(gSel, G, stream);
    recall::recall_k<<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, shm, stream>>>(
        qkvg, bias, BlkIdx, gSel, B, n, stride, nqBlk, nkBlk,
        scale * 1.4426950408889634f, (int)(c & 1u), callBin, tail,
        projOn ? RECALL_DEST.Wout : nullptr, projOn ? 1 : 0);
    if (projOn)
      recall::recall_resid_k<<<(unsigned)nqBlk, 128, 0, stream>>>(
          RECALL_DEST.pair, RECALL_DEST.pair16 ? 1 : 0, RECALL_DEST.n, RECALL_DEST.C,
          RECALL_DEST.r0, RECALL_DEST.tr ? 1 : 0, nqBlk);
    recall::arm();
  }
#endif

  const dim3 beanGrid((unsigned)((n + 31) / 32), (unsigned)(HEADS * B), 1u);
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
  if (fixed80 && !(((uintptr_t)qkvg | (uintptr_t)out | (uintptr_t)biasSelBuf) & 15)) {
    sparseFixed128K<<<beanGrid, 64, 16384, stream>>>(qkvg, biasSelBuf, BlkIdx, out, n, scale);
    return;
  }
#endif
  bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8<<<beanGrid, 64, SMEM_BYTES, stream>>>(
      reinterpret_cast<const unsigned short*>(qkvg),
      reinterpret_cast<const unsigned short*>(biasSelBuf),
      BlkIdx,
      scale,
      reinterpret_cast<unsigned short*>(out),
      B, n, 16, D_HEAD, G, HEADS, K_KEEP, nqBlk, NK_KEEP);
#endif
}

}  // namespace sparsegrid80
#endif
