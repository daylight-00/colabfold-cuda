// kern_dev.cuh - the small device helpers and constants every kernel file may use: PDL, weight rounding, layer-norm rows, landmarks.
// No kernel, no host state, no __device__ variable, so any number of translation units can include it.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include "zstream.cuh"     // (the pair stream's element, zs::T: AF3_Z_F16 is each unit's first line)

#ifndef AF3_LNTRIM16_T
#define AF3_LNTRIM16_T 5
#endif

#ifndef AF3_LNTRIM16_KV
#define AF3_LNTRIM16_KV 1
#endif

#ifndef AF3_LNTRIM16_FXE
#define AF3_LNTRIM16_FXE 6
#endif

// (fable, after GENIE's PR #1664 (@gelnesr): st90 at every token count) The f16 single-attention logit plane keeps its rows at a pitch of
// n rounded up to 8 halves when n is not a multiple of 8. singleAttn90K's TMA map needs 16-byte strides, so it ran at multiples of 8 only
// and seven lengths in eight took singleAttnFusedK (a call at 1,387 tokens: 114-123 us against 39-41). No copy, no extra launch.
// ONE predicate for every writer and reader: a pitched plane's head stride is n * pitch, a flat plane's is roundup8(n * n); the two are
// never equal when n % 8 != 0 and n >= 64 (n * (pitch - n) >= n > 7), so the stride each kernel already gets names the layout.
// The layout alone is exact: a pitched plane read by the old kernel (AF3_ST90=0) gives the flat plane's bytes, both precisions (also on
// the H100 SXM, Gemini). With st90 on it the bytes change as between a multiple of 8 and its neighbours before. Level 2 only; multiples
// of 8 (every benchmark length) are untouched. Fold, R10 S5 T200: GH200 18 of 18 off-grid cells (329..1,259 tokens) trunk -0.5..-1.4%
// 8-bit, -0.1..-1.0% 16-bit; H100 SXM (Gemini, real proteins of 797 / 1,180 / 1,247 residues) fold -0.66..-0.71% 8-bit, -0.40..-0.53%
// 16-bit, 24 of 24 pairs. Where st90 declines (under 320 tokens, 16-bit 961..1,024) singleAttnFusedK reads the pitched plane with its
// 16-byte fill (ChatGPT) - same bytes as the flat plane. AF3_ST_PITCH8=0: the flat plane at every length.
__host__ __device__ __forceinline__ int stPlPitch(long long headStride, int n) {
  const int P = (n + 7) & ~7;
  return ((n & 7) != 0 && n >= 64 && headStride == (long long)n * P) ? P : n;
}

// 16-bit weights rounded to 10 - t mantissa bits (level 2, 16-bit runs only: the diffusion's at t = 5 (5 mantissa bits kept),
// the trunk's at t = 3 (7 bits, bf16's precision in f16's range)). A weight is the B operand of every tile GEMM that reads it, and the tensor
// cores' switching energy falls with the B operand's bit activity (toys: f16 B with 7 mantissa bits -4% time at the cap); the
// 16-bit diffusion is power-capped at every length, so that energy is time (GH200, 16-bit diffusion R1 S5 200: -1.85% at 600, -2.5%
// at 1,000; H100 SXM R10: -0.4..-1.8% at each of the seven benchmark lengths). Round to nearest even on the f16 bits; zeros, infinities and NaNs kept; a magnitude that would round past
// the largest finite half keeps its value. The rounded copies are separate cache entries (the callers key on t).
__device__ __forceinline__ half wRoundH(half h, int rnd) {
  // rnd = t | amax << 4 | (eref + 8) << 6: t base bits; amax > 0 (#431, ChatGPT): a weight of exponent e drops
  // t + clamp(eref - e, 0, amax) bits (small weights rounded coarser, in absolute terms no worse than the large ones)
  int t = rnd & 15;
  if (t <= 0) return h;
  const unsigned u = __half_as_ushort(h);
  if ((u & 0x7c00u) == 0x7c00u) return h;
  if (const int amax = (rnd >> 4) & 3) {
    const int e = (int)((u >> 10) & 31u) - 15, eref = ((rnd >> 6) & 15) - 8;
    t += min(max(eref - e, 0), amax);
  }
  const unsigned r = (u + ((1u << (t - 1)) - 1u) + ((u >> t) & 1u)) & ~((1u << t) - 1u) & 0xffffu;
  return ((r & 0x7c00u) == 0x7c00u || ((r & 0x7fffu) == 0 && (u & 0x7fffu) != 0)) ? h : __ushort_as_half((unsigned short)r);   // (no new zeros)
}

// (#1152/#1152b: 8a2 E4M3 weight low-bit trimming under 700W cap; direct-midpoint RNE, all default 0 = bit-exact off)
__device__ __host__ __forceinline__ uint8_t e4m3TrimBits(float x, int trim) {
  const __nv_fp8_e4m3 e(x);
  const uint8_t u = *reinterpret_cast<const uint8_t*>(&e);
  if (trim <= 0) return u;
  const uint8_t sgn = u & 0x80u;
  const uint8_t mag = u & 0x7Fu;
  if (mag == 0x7Fu) return u;
  const uint8_t step = (uint8_t)(1u << trim);
  const uint8_t half = (uint8_t)(step >> 1);
  const uint8_t maxFin = (uint8_t)(0x7Eu & ~(step - 1u));
  const uint8_t rem = mag & (step - 1u);
  uint8_t q = mag & ~(step - 1u);
  bool up = rem > half;
  if (rem == half) {
    const float ax = fabsf(x), ae = fabsf((float)e);
    up = (ax > ae) ? true : (ax < ae) ? false : ((q & step) != 0);
  }
  if (up) q = (uint8_t)(q + step);
  if (q > maxFin) q = maxFin;
  return (uint8_t)(sgn | q);
}

// (#1181) packed f16x2 constant C = 1.5 * 2^E from the ptrimBits byte, 0 = off
__device__ __forceinline__ uint32_t pTrim16FxC(uint8_t bits) {
  const uint32_t c = (uint32_t)bits >> 3;
  return c ? ((((c + 14u) << 10) | 0x200u) * 0x10001u) : 0u;
}

// (#1175, fable; arithmetic checked by ChatGPT) FXQ: the unit-variance LN rows of LNTRIM16 take a UNIFORM step instead of a mantissa
// mask. The row offset carries C = 1.5 * 2^E, the f32 -> f16 conversion rounds the shifted f32 value to nearest-even at C's binade
// (step 2^(E - 10) while v + C stays in that binade: |v| < 2^(E - 1); a layer-norm value is <= sqrt(127) with exact moments), and
// one packed f16 subtract takes C off exactly. Small values keep few bits and |v| < step / 2 is an exact zero: fewer one-bits than a
// mask at equal error (N(0,1): E 6 = 1.22 mantissa one-bits at rms .018, mask T5 = 2.33 at .007, T7 = 1.35 at .028). Unbiased, so
// no scale to fold; NaN / Inf pass through; nothing finite can become nonfinite (|v + C| << 65504). SwiGLU rows keep the mask
// (no fixed scale). AF3_LNTRIM16_FXE = E (compile time; 0 = the mask form on the LN rows too).
// (#1175 part 2) the same on the LN rows of toutGin90K / goutgGin90K, under their existing KVRND instances (AF3_KVRND16=0 turns it off
// with the Q / K / V rounding). Compile time; 0 = those rows untouched.
template <bool ON>
__device__ __forceinline__ uint32_t lnTr16(uint32_t w) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return w;
  else { constexpr uint32_t m = (0xffffu << AF3_LNTRIM16_T) & 0xffffu; return w & (m | (m << 16)); }
}
template <bool ON>
__device__ __forceinline__ float lnS(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return v;
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}

template <bool ON>
__device__ __forceinline__ float lnR(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0 || AF3_LNTRIM16_FXE > 0) return v;
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}

template <bool ON>
__device__ __forceinline__ float lnM(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return v;
  else if constexpr (AF3_LNTRIM16_FXE > 0) { return v + 1.5f * (float)(1u << AF3_LNTRIM16_FXE); }
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}

template <bool ON>
__device__ __forceinline__ uint32_t lnQ16(uint32_t w) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return w;
  else if constexpr (AF3_LNTRIM16_FXE > 0) {
    constexpr uint32_t c = (uint32_t)((AF3_LNTRIM16_FXE + 15) << 10) | 0x200u;   // 1.5 * 2^E as f16
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(w), "r"(c | (c << 16)));
#else
    const uint32_t cc = c | (c << 16);
    const __half2 d = __hsub2(*reinterpret_cast<const __half2*>(&w), *reinterpret_cast<const __half2*>(&cc));
    r = *reinterpret_cast<const uint32_t*>(&d);
#endif
    return r;
  } else { constexpr uint32_t m = (0xffffu << AF3_LNTRIM16_T) & 0xffffu; return w & (m | (m << 16)); }
}

template <int T>
__device__ __forceinline__ uint32_t kvRndConst(uint32_t w) {
  if constexpr (T <= 0) return w;
  constexpr uint32_t h = (1u << (T - 1)) - 1u, m = (0xffffu << T) & 0xffffu;
  constexpr uint32_t a = h | (h << 16), mk = m | (m << 16);
  // (ChatGPT #1162 3,145,728-case host proof: 0x7be0 for T<=6, strict 0x7c00-(1<<(T-1)) for T>=7 prevents Inf/carry)
  constexpr unsigned short lim = (T <= 6) ? (unsigned short)0x7be0u : (unsigned short)(0x7c00u - (1u << (T - 1)));
  const uint32_t x = (w + a + ((w >> T) & 0x00010001u)) & mk;
  return __hblt2(__habs2(*reinterpret_cast<const __half2*>(&w)), __half2half2(__ushort_as_half(lim))) ? x : w;
}

// (#1179) 16a2 diffusion FXQ (codes 8..15 -> E = code - 5 in 3..10, C = 1.5*2^E; add+sub f16x2 propagates 0x7fff NaN & Inf,
// fixing #1131's 0x7fff -> -0, and snaps sparse small channels to exact 0.0; v256 shifts C by 1/256 for V cols 1536..2303)
// + legacy bit-mask rollback (codes 1..7, FXQ=0).
struct DTrim16 {
  uint32_t add, mask, c;
  __device__ __forceinline__ explicit DTrim16(uint32_t t, bool v256 = false) {
    if (t >= 8u) {
      const uint32_t e = t - 5u;
      const uint32_t ch = ((e + 15u) << 10) | 0x200u;
      c = (ch | (ch << 16)) - (v256 ? 0x20002000u : 0u);
      const uint32_t inc = v256 ? 0u : (((3u << (e - 1u)) + 16u) >> 5);
      add = inc * 0x00010001u;
      mask = 0xffffffffu;
    } else {
      c = 0u;
      add = t ? (0x00010001u << (t - 1u)) : 0u;
      mask = ((0xffffu << t) & 0xffffu) * 0x00010001u;
    }
  }
  __device__ __forceinline__ uint32_t operator()(uint32_t w) const {
    if (c) {
      uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      asm("add.rn.f16x2 %0, %1, %2;\n sub.rn.f16x2 %0, %0, %2;\n" : "=r"(r) : "r"(w), "r"(c));
#else
      const __half2 cc = *reinterpret_cast<const __half2*>(&c);
      const __half2 d = __hsub2(__hadd2(*reinterpret_cast<const __half2*>(&w), cc), cc);
      r = *reinterpret_cast<const uint32_t*>(&d);
#endif
      return r;
    }
    return (w + add) & mask;
  }
};

// programmatic dependent launch, the kernel's side (pdlLaunch, the host's: common.cuh)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif

__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// mask[r * n + j] (rows) or mask[j * n + r] (columns): the KEY's mask, the pair mask
// transposed for the column direction; -1e9 where it is zero. MASKED false: every key is real
// (a protein with no padding - the mask is all ones), so no mask is loaded or added and only the
// last tile masks the keys past n (3-7% of this kernel).
// (two exponentials in f16 - ONE PTX instruction, TWO SFU ones on sm_80: MUFU.EX2.F16 on each half)
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750                     // (Volta: no f16 ex2 - two f32 ones)
  float2 v = __half22float2(*reinterpret_cast<__half2*>(&x));
  __half2 h = __floats2half2_rn(exp2f(v.x), exp2f(v.y));
  return *reinterpret_cast<uint32_t*>(&h);
#else
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
#endif
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

constexpr float LOG2E = 1.4426950408889634f;

namespace fl90 {
// Fused Blk32K (16a2 FP16 K/V) 32-token sub-tile landmark emitter from warpgroup SMEM Ys [4h][64 keys][32 half SW64]
// -> linear unswizzled global lmBlkDst [L4][8 (4 rows x K/V)][64 sub-tiles][32 half] (TMA SWIZZLE_64B re-swizzles on load).
__device__ __forceinline__ void lm64EmitBlk32K(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmBlkDst,
    int row, int t, int L, int T, int isV, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h      = tw >> 5;
  const int lane   = tw & 31;
  const int dPair  = lane & 15;
  const int halfK  = (lane >> 4) & 1;
  const int cChunk = dPair >> 2;
  const int cIn    = (dPair & 3) << 2;
  const int s      = (t << 1) | halfK;
  const int kStart = s * 32;
  const int cnt    = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
  uint8_t* dstSlab = lmBlkDst + (size_t)((row & ~3) + h) * 32768u + (size_t)(2 * (row & 3) + isV) * 4096u;
  if (cnt <= 0) {
    *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = 0u;
  } else {
    const uint8_t* srcH = Ys + (size_t)h * 4096u;
    float a0 = 0.f, a1 = 0.f;
    const int k0 = halfK << 5;
    for (int k = 0; k < cnt; ++k) {
      const int ks = k0 + k;
      const uint32_t srcOff = (uint32_t)ks * 64u + (((uint32_t)cChunk ^ (((uint32_t)ks >> 1) & 3u)) << 4) + (uint32_t)cIn;
      const uint32_t w = *reinterpret_cast<const uint32_t*>(srcH + srcOff);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
      a0 += f.x; a1 += f.y;
    }
    const float inv = 1.f / (float)cnt;
    const __half2 outH = __floats2half2_rn(a0 * inv, a1 * inv);
    *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = *reinterpret_cast<const uint32_t*>(&outH);
  }
  if (t == T - 1 && halfK == 0) {
    for (int sp = 2 * T; sp < 64; ++sp) {
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)sp * 64u + (size_t)dPair * 4u) = 0u;
    }
  }
#else
  (void)Ys; (void)lmBlkDst; (void)row; (void)t; (void)L; (void)T; (void)isV; (void)tw;
#endif
}

// Fused K8 32-token sub-tile landmark emitter from warpgroup SMEM Ys [4h][64 keys][32B SW32] -> lmKvDst [4h][rg4][16KB].
// Runs overlapped with TMA store of Ys; zero extra HBM3 reads, zero atomics, zero SMEM.
__device__ __forceinline__ void lm64EmitK8(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h     = tw >> 5;
  const int lane  = tw & 31;
  const int dQuad = lane & 7;
  const int d4    = dQuad << 2;
  const int halfK = (lane >> 3) & 1;
  const int split = (lane >> 4) & 1;
  const int s     = (t << 1) | halfK;
  const int kStart = s * 32;
  const int cnt   = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (cnt > 0) {
    const uint8_t* srcH = Ys + (size_t)h * 2048u;
    const int kLo = (halfK << 5) + (split << 4);
    const int kLim = (halfK << 5) + cnt;
    const int kHi = (kLo + 16 < kLim) ? (kLo + 16) : kLim;
    for (int ks = kLo; ks < kHi; ++ks) {
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(srcH + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4)));
      uint32_t h01, h23;
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
          : "=r"(h01), "=r"(h23) : "r"(e4));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
    }
  }
  a0 += __shfl_xor_sync(0xffffffffu, a0, 16);
  a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
  a2 += __shfl_xor_sync(0xffffffffu, a2, 16);
  a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
  if (split == 0) {
    uint8_t* dstRow = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u + (size_t)(row & 3) * 2048u;
    const int dstKOff = s * 32 + (d4 ^ (((s >> 2) & 1) << 4));
    if (cnt <= 0) {
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = 0u;
    } else {
      const float inv = 1.f / (float)cnt;
      uint16_t o01, o23;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(a0 * inv), "f"(a1 * inv));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(a2 * inv), "f"(a3 * inv));
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
    }
    if (t == T - 1 && halfK == 0) {
      for (int sp = 2 * T; sp < 64; ++sp) {
        *reinterpret_cast<uint32_t*>(dstRow + sp * 32 + (d4 ^ (((sp >> 2) & 1) << 4))) = 0u;
      }
    }
  }
#else
  (void)Ys; (void)lmKvDst; (void)row; (void)t; (void)L; (void)rg4; (void)T; (void)tw;
#endif
}

// Fused V8T 32-token sub-tile landmark emitter from warpgroup SMEM Ys [128 ch][64B SW64] -> lmKvDst [4h][rg4][16KB].
__device__ __forceinline__ void lm64EmitV8T(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h = tw >> 5;
  const int d = tw & 31;
  const int sw = (d >> 1) & 3;
  const uint8_t* srcV = Ys + (size_t)tw * 64u;
  uint8_t* dstV = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u
                  + 8192u + (size_t)(d >> 3) * 2048u + (size_t)(row & 3) * 512u + (size_t)(d & 7) * 64u;
  auto sumU32E4 = [](uint32_t w) __attribute__((always_inline)) -> float {
    uint32_t h01, h23;
    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
        : "=r"(h01), "=r"(h23) : "r"(w));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return (f01.x + f01.y) + (f23.x + f23.y);
  };
#pragma unroll
  for (int halfK = 0; halfK < 2; ++halfK) {
    const int s = (t << 1) | halfK;
    const int dstCol = (((s >> 4) ^ sw) << 4) | (((s & 7) << 1) | ((s >> 3) & 1));
    const int kStart = s * 32;
    const int cnt = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
    if (cnt <= 0) {
      dstV[dstCol] = 0u;
    } else if (cnt == 32) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 0) ^ sw) << 4));
      const uint4 v1 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 1) ^ sw) << 4));
      const float sum = ((sumU32E4(v0.x) + sumU32E4(v0.y)) + (sumU32E4(v0.z) + sumU32E4(v0.w))) +
                        ((sumU32E4(v1.x) + sumU32E4(v1.y)) + (sumU32E4(v1.z) + sumU32E4(v1.w)));
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum * 0.03125f));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    } else {
      float sum = 0.f;
      const int k0 = halfK << 5;
      for (int k = 0; k < cnt; ++k) {
        const int ks = k0 + k;
        const int colS = (((ks >> 4) ^ sw) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)srcV[colS]));
        sum += __low2float(*reinterpret_cast<const __half2*>(&h2));
      }
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum / (float)cnt));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    }
  }
  if (t == T - 1) {
    for (int sp = 2 * T; sp < 64; ++sp) {
      const int dstCol = (((sp >> 4) ^ sw) << 4) | (((sp & 7) << 1) | ((sp >> 3) & 1));
      dstV[dstCol] = 0u;
    }
  }
#else
  (void)Ys; (void)lmKvDst; (void)row; (void)t; (void)L; (void)rg4; (void)T; (void)tw;
#endif
}
}

// ---------------------------------------------------------------- precision: an activation's storage type to float and back
template <class T> __device__ __forceinline__ float toF(T v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(v);
  else if constexpr (std::is_same_v<T, zs::T>) return zs::toF(v);
  else return __half2float(v);
}
template <class T> __device__ __forceinline__ T fromF(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16(v);
  else if constexpr (std::is_same_v<T, zs::T>) return zs::fromF(v);
  else return __float2half(v);
}
// two adjacent elements of a 16-bit tensor as floats, bf16 or f16
template <class T> __device__ __forceinline__ float2 ld2f(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  else if constexpr (std::is_same_v<T, zs::T>) return zs::up2(*reinterpret_cast<const zs::T2*>(p));
  else return __half22float2(*reinterpret_cast<const half2*>(p));
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// the sigmoid on one MUFU op (tanh.approx: |error| of the sigmoid <= ~2.5e-4) where exp and a reciprocal
// were two - only where that is below the noise already there: a result rounded to f16 straight after
// (its own step ~4.9e-4 relative), or the triangle output's gate, whose update comes off a bf16 product
// (~4e-3 relative). The transition, triangle-input and triangle-output kernels' sigmoids (ncu: 11-18% of
// their stall samples); a 5CAJ fold moves 0.006 A rms
__device__ __forceinline__ float sigmH(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750                     // (Volta: no tanh.approx)
  return 1.f / (1.f + __expf(-x));
#else
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
#endif
}
