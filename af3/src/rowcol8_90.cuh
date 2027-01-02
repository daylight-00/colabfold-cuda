// rowcol8_90.cuh — 8a2 Same-Copy Parallel Row + Col TriAttn (AF3_ROWCOL8=1, default ON; f32 moments GENIE=false)
// K1-col: ginColOnly90K8     - 4-WG (512 thr, 181.4 KiB SMEM, 0 CTA syncthreads in loop),
//                              reads Z_2 once in native col-major (j, i0..i0+63) order via double-buffered
//                              sP[4][2] (reused as sY), resident int8 Q/K/V/Bias weights (50 KiB),
//                              100% coalesced TMA Q8 + KV8P K8/V8T + coalesced biasT + optional LM64.
// K2a: goutTrans3K8Both      - 3-CWG + 1-PWG (512 thr), +0 B extra SMEM (LayT3W2: colO+rowO in 16 KiB XY_O,
//                              Wg_row/Wout_row prepended to 32 KiB WR_O ring), single zero-sum folded LN(Z_2),
//                              Z_3 = Z_2 + dZ_row + dZ_col -> LN_trans + W1 + resident W2 -> Z_4.
// K2b: goutTrans3TinE8KBoth  - Same +0 B extra SMEM on LayT3W2Tin with FUSE_TIN8 100% preserved
//                              (7-step WR_O ring: [Wg_row,Wout_row] -> 4x W1 -> 2x W_tin + inline LNH).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "zstream.cuh"

#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#ifndef CK
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::abort(); } } while (0)
#endif

#ifndef AF3_GT3_GSC
#define AF3_GT3_GSC 0.03125f
#endif
#ifndef AF3_GT3_TSC
#define AF3_GT3_TSC 0.03125f
#endif

namespace rowcol8_90 {

constexpr int C = 128;
constexpr int KS = 8;

struct ParamsGC8 {
  CUtensorMap mp;       // pair Z_2 bf16/f16 [n][n][128]: box {64, 1, 64}, SWIZZLE_128B
  CUtensorMap mwqkv;    // int8 [384][128] (Q, K, V): box {128, 128, 1}, SWIZZLE_128B
  CUtensorMap mo8;      // col Q8: qPk ? map4 {32,64,1,4} SW32 : map3 {128,64,1} SW128
  CUtensorMap mk8t;     // col KV8P K: map3 uint32 {128, 32*RT, 4} box {128, 4, 4} SW_NONE
  CUtensorMap mv8t;     // col KV8P V^T: map3 uint32 {512, 8*RT, 4} box {128, 4, 4} SW_NONE
  const int8_t* wbKm;   // [4][128] int8 bias weights (permuted)
  const float* dSc;     // [16] float group scales (0..3 Q, 4..7 K, 8..11 V, 12..15 Bias)
  half* bias;           // [4][n][stride] half
  uint8_t* lmKvDst;     // optional SPARSE_PASS landmark KV buffer [4][lmRg4][16384]
  unsigned* pvOvf;      // overflow flag pointer
  uint64_t qkvProp;     // L2 cache hint property for Q8 store
  int n, T, tiles, stride, lmRg4;
  float q8s;            // 0.25f * qs
  uint8_t kvrnd8;       // #1163 analytic truncation mode
  bool qPk, swap;       // qPk: packed 4D Q8; swap: true => [h][i][j], false (biasT) => [h][j][i] coalesced
  // One bit per 64-key tile for each (four-row group, head). Null means dense.
  const unsigned* orbitLive = nullptr;
  CUtensorMap orbitK, orbitV;   // single-head views of mk8t and mv8t
  // Non-null when AF3_GIN_DIRECT_QK=1: 8B-aligned direct uint2 Q8/K8 global store bases.
  uint8_t* qDirect = nullptr;
  uint8_t* kDirect = nullptr;
};
static_assert(sizeof(ParamsGC8) <= 4096, "producer argument size");

struct ParamsGT3B8 {
  CUtensorMap mx, mp, mw, mwg, m1p, m2e;
  CUtensorMap m2, mwRow, mwgRow;
  CUtensorMap mxEdge, mpEdge, m2Edge;
  const float *gmT, *btT;
  unsigned *pvOvf;
  uint64_t xProp, pOutProp;
  int n, a0, tilesRow, tiles, pairs, narrow;
  int bodyTiles, er, esub;
  float eps, inv1, inv2;
  float e8hgCol, e8ioCol, e8hgRow, e8ioRow;
  float pOutFrac;
  bool prePair;
  bool nat;        // (ChatGPT 01-01, AF3_RC8_GT_NAT: HalfW2 walks pair[a][b] - pair and row output contiguous, column output strided; full square only)
};

// goutTrans3K8HalfW2 is the kernel that will run and the switch is on
inline bool gtNatOn() {
  static const bool v = getenv("AF3_RC8_GT_NAT") && atoi(getenv("AF3_RC8_GT_NAT")) > 0 &&
                        !(getenv("AF3_RC8_GT_OPT") && atoi(getenv("AF3_RC8_GT_OPT")) == 0) && !(getenv("AF3_RC8_GT_PRIV") && atoi(getenv("AF3_RC8_GT_PRIV")) == 0);
  return v;
}

struct ParamsGT3TinB8 {
  CUtensorMap mx, mp, mw, mwg, m1p, m2e;
  CUtensorMap m2, mwRow, mwgRow;
  CUtensorMap mwtin, ma, mb;
  CUtensorMap mxEdge, mpEdge, m2Edge, maEdge, mbEdge;
  const float *gmT, *btT;
  const float *mask, *multSqrt, *i8A, *i8B;
  const uint4 *lnhW;
  float *lnhOut;
  unsigned *pvOvf;
  long long lnhStride;
  uint64_t xProp, pOutProp;
  int n, a0, tilesRow, tiles, pairs, narrow;
  int bodyTiles, er, esub;
  int lnhHalf, Lp, i8t;
  float eps, inv1, inv2;
  float e8hgCol, e8ioCol, e8hgRow, e8ioRow;
  bool prePair;
};

namespace detail {

struct LayGC8 {
  static constexpr int RW = 4, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WQKV_O = 0;                       // 49,152 B (Q, K, V int8 128B swizzle)
  static constexpr int WB_O   = WQKV_O + 49152;          //  1,024 B (8x128 int8 128B swizzle)
  static constexpr int P_O    = WB_O + 1024;             // 50,176 B (49 KiB, 1024B-aligned)
  static constexpr int SC_O   = P_O + RW * 2 * HTILE;    // 181,248 B (4 * 2 * 16 KiB = 131,072 B)
  static constexpr int BAR_O  = SC_O + 64;               // 181,312 B
  static constexpr int SMEM   = BAR_O + (RW * 2 + 1) * 8 + 56; // 181,440 B <= 232,448 B
  static_assert((P_O & 1023) == 0 && SMEM <= 232448, "LayGC8 SMEM");
};

struct LayGC8_Opt {
  static constexpr int RW = 4, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WQKV_O = 0;
  static constexpr int WB_O   = WQKV_O + 49152;
  static constexpr int P_O    = WB_O + 1024;
  static constexpr int SC_O   = P_O + RW * 2 * HTILE;
  static constexpr int MK_O   = SC_O + 64;
  static constexpr int BAR_O  = MK_O + 16;
  static constexpr int V_O    = (BAR_O + (RW * 2 + 1) * 8 + 1023) & ~1023;
  static constexpr int SMEM   = V_O + RW * 8192;
  static_assert((P_O & 1023) == 0 && (V_O & 1023) == 0 && SMEM <= 232448, "LayGC8_Opt SMEM");
};

struct LayGT3B8 {
  static constexpr int NCWG = 3, NTHR = 512, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "LayGT3B8 SMEM");
};

struct LayGT3HalfW2 {
  static constexpr int NCWG = 3, NTHR = 512, HTILE = 16384;
  static constexpr int P_O     = 0;                       // 32,768 (2 P slots)
  static constexpr int XY_O    = P_O     + 2 * HTILE;     // 49,152 (3 XY slots)
  static constexpr int WOUT_O  = XY_O    + NCWG * HTILE;  // 16,384 (sWout col)
  static constexpr int WG_O    = WOUT_O  + 16384;         // 16,384 (sWg col)
  static constexpr int WOUTR_O = WG_O    + 16384;         // 16,384 (sWoutRow)
  static constexpr int WGR_O   = WOUTR_O + 16384;         // 16,384 (sWgRow)
  static constexpr int WR_O    = WGR_O   + 16384;         // 32,768 (2 W1 ring)
  static constexpr int W2_O    = WR_O    + 32768;         // 49,152 (W2_dyn + W2[1] res + W2[3] res)
  static constexpr int F_O     = W2_O    + 49152;         //  2,048 (sGmT, sBtT)
  static constexpr int BAR_O   = F_O     + 4 * C * 4;     // 26 mbarriers = 208 B
  static constexpr int NBARS   = 26;
  static constexpr int SMEM    = BAR_O   + NBARS * 8 + 16;
  static_assert(SMEM <= 232448, "LayGT3HalfW2 SMEM");
};

struct LayGT3TinB8 {
  static constexpr int NCWG = 3, NTHR = 512, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536;
  static constexpr int I8_O = F_O + 4 * C * 4;
  static constexpr int BAR_O = I8_O + C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "LayGT3TinB8 SMEM");
};

#if defined(LF_ROWCOL8_TU_SPLIT) && !defined(AF3_ROWCOL8_COMPILE_TU)
template <bool OPT = false, bool LM = false, bool SEL = false, bool DIRECT_QK = false>
__global__ void __launch_bounds__(512, 1) ginColOnly90K8(const __grid_constant__ ParamsGC8 p);
template <bool EDGE, bool GENIE, int PK = 0>
__global__ void __launch_bounds__(512, 1) goutTrans3K8HalfW2(const __grid_constant__ ParamsGT3B8 p);
template <bool EDGE, bool GENIE, bool OPT = false>
__global__ void __launch_bounds__(512, 1) goutTrans3K8Both(const __grid_constant__ ParamsGT3B8 p);
template <bool I8, bool EDGE, bool GENIE, bool KDA_OPT = false, int PK = 0>
__global__ void __launch_bounds__(512, 1) goutTrans3TinE8KBoth(const __grid_constant__ ParamsGT3TinB8 p);
template <bool I8, bool EDGE, bool GENIE>
__global__ void __launch_bounds__(512, 1) goutTrans3TinE8KBothOpt(const __grid_constant__ ParamsGT3TinB8 p);
#else
#include "rowcol8_90_kernels.cuh"
#endif

#ifndef AF3_ROWCOL8_COMPILE_TU
template <typename F>
inline void ensureSmemAttr(uint64_t& attrMask, F fn, size_t smemBytes) {
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 64) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes));
    return;
  }
  const uint64_t bit = 1ull << dev;
  if (!(attrMask & bit)) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes));
    attrMask |= bit;
  }
}

template <typename F, typename P>
inline void launchPdl(F fn, unsigned grid, unsigned block, size_t smemBytes, const P& p, cudaStream_t stream, bool pdl) {
  if (!pdl) {
    fn<<<dim3(grid), dim3(block), smemBytes, stream>>>(p);
    CK(cudaGetLastError());
    return;
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, fn, p));
}

} // namespace detail

inline void launch_ginColOnly90K8(const ParamsGC8& p, bool useLm, int sms, cudaStream_t stream, bool pdl) {
  static const bool gcOpt = !(getenv("AF3_RC8_GC_OPT") && atoi(getenv("AF3_RC8_GC_OPT")) == 0);
  (void)useLm;
  auto go = [&](auto optTag, auto lmTag, auto selTag, auto dqkTag) {
    constexpr bool O = decltype(optTag)::value, L = decltype(lmTag)::value, S = decltype(selTag)::value, D = decltype(dqkTag)::value;
    constexpr int RW = O ? detail::LayGC8_Opt::RW : detail::LayGC8::RW;
    constexpr size_t SM = (size_t)(O ? detail::LayGC8_Opt::SMEM : detail::LayGC8::SMEM);
    const int need = (p.tiles + RW - 1) / RW;
    const unsigned grid = (unsigned)(need < sms ? need : sms);
    static LF_TLS uint64_t attrMask = 0;
    detail::ensureSmemAttr(attrMask, detail::ginColOnly90K8<O, L, S, D>, SM);
    detail::launchPdl(detail::ginColOnly90K8<O, L, S, D>, grid, 512u, SM, p, stream, pdl);
  };
  if (gcOpt) {
    if (p.lmKvDst != nullptr) {
      go(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    } else {
      const bool dqk = (p.qDirect != nullptr && p.kDirect != nullptr);
      if (p.orbitLive != nullptr) {
        if (dqk) go(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else     go(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        if (dqk) go(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        else     go(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
      }
    }
  } else {
    go(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  }
}

inline void launch_goutTrans3K8Both(const ParamsGT3B8& p, bool edge, int sms, cudaStream_t stream, bool pdl, int layout = 0) {
  static const bool gtOpt = !(getenv("AF3_RC8_GT_OPT") && atoi(getenv("AF3_RC8_GT_OPT")) == 0);
  static const bool gtPriv = !(getenv("AF3_RC8_GT_PRIV") && atoi(getenv("AF3_RC8_GT_PRIV")) == 0);
  const unsigned grid = (unsigned)(p.pairs < sms ? p.pairs : sms);
  if (grid == 0) return;
  if (layout) {
    if (!gtOpt || !gtPriv || !p.nat || (layout != 1 && layout != 11)) std::abort();
    constexpr size_t SM = (size_t)detail::LayGT3HalfW2::SMEM;
    auto goPacked = [&](auto eTag, auto kTag) {
      constexpr bool E = decltype(eTag)::value;
      constexpr int K = decltype(kTag)::value;
      static LF_TLS uint64_t attrMask = 0;
      detail::ensureSmemAttr(attrMask, detail::goutTrans3K8HalfW2<E, false, K>, SM);
      detail::launchPdl(detail::goutTrans3K8HalfW2<E, false, K>, grid, 512u, SM, p, stream, pdl);
    };
    if (edge) {
      if (layout == 11) goPacked(std::true_type{}, std::integral_constant<int, 11>{});
      else              goPacked(std::true_type{}, std::integral_constant<int, 1>{});
    } else {
      if (layout == 11) goPacked(std::false_type{}, std::integral_constant<int, 11>{});
      else              goPacked(std::false_type{}, std::integral_constant<int, 1>{});
    }
    return;
  }
  if (gtOpt && gtPriv) {
    constexpr size_t SM = (size_t)detail::LayGT3HalfW2::SMEM;
    auto goPriv = [&](auto eTag) {
      constexpr bool E = decltype(eTag)::value;
      static LF_TLS uint64_t attrMask = 0;
      detail::ensureSmemAttr(attrMask, detail::goutTrans3K8HalfW2<E, false>, SM);
      detail::launchPdl(detail::goutTrans3K8HalfW2<E, false>, grid, 512u, SM, p, stream, pdl);
    };
    if (edge) goPriv(std::true_type{});
    else      goPriv(std::false_type{});
    return;
  }
  constexpr size_t SM = (size_t)detail::LayGT3B8::SMEM;
  auto go = [&](auto eTag, auto optTag) {
    constexpr bool E = decltype(eTag)::value, O = decltype(optTag)::value;
    static LF_TLS uint64_t attrMask = 0;
    detail::ensureSmemAttr(attrMask, detail::goutTrans3K8Both<E, false, O>, SM);
    detail::launchPdl(detail::goutTrans3K8Both<E, false, O>, grid, 512u, SM, p, stream, pdl);
  };
  if (gtOpt) {
    if (edge) go(std::true_type{}, std::true_type{});
    else      go(std::false_type{}, std::true_type{});
  } else {
    if (edge) go(std::true_type{}, std::false_type{});
    else      go(std::false_type{}, std::false_type{});
  }
}

inline void launch_goutTrans3TinE8KBoth(const ParamsGT3TinB8& p, bool useI8, bool edge, int sms, cudaStream_t stream, bool pdl, int layout) {
  // AF3_RC8_GTT_OPT: 1 (default) = #1817 KDA 4-group pipeline for p.n >= 640, 2 = #1817 all lengths, 3 = #1763 Opt, 0 = stock.
  static const int gttOpt = getenv("AF3_RC8_GTT_OPT") ? atoi(getenv("AF3_RC8_GTT_OPT")) : 1;
  const int mode = p.multSqrt ? 0 : ((gttOpt == 3) ? 1 : (((gttOpt == 2) || (gttOpt == 1 && p.n >= 640)) ? 2 : 0));
  const unsigned grid = (unsigned)(p.pairs < sms ? p.pairs : sms);
  constexpr size_t SM = (size_t)detail::LayGT3TinB8::SMEM;
  if (layout) {
    if (mode != 2 || (layout != 1 && layout != 11)) std::abort();
    auto packed = [&](auto tag, auto eTag, auto iTag) {
      constexpr int K = decltype(tag)::value;
      constexpr bool E = decltype(eTag)::value, I = decltype(iTag)::value;
      static LF_TLS uint64_t attrMask = 0;
      detail::ensureSmemAttr(attrMask, detail::goutTrans3TinE8KBoth<I, E, false, true, K>, SM);
      detail::launchPdl(detail::goutTrans3TinE8KBoth<I, E, false, true, K>, grid, 512u, SM, p, stream, pdl);
    };
    auto pickE = [&](auto tag, auto eTag) { if (useI8) packed(tag, eTag, std::true_type{}); else packed(tag, eTag, std::false_type{}); };
    auto pick = [&](auto tag) { if (edge) pickE(tag, std::true_type{}); else pickE(tag, std::false_type{}); };
    if (layout == 11) return pick(std::integral_constant<int, 11>{});
    return pick(std::integral_constant<int, 1>{});
  }
  auto go = [&](auto iTag, auto eTag, auto mTag) {
    constexpr bool I = decltype(iTag)::value, E = decltype(eTag)::value;
    constexpr int M = decltype(mTag)::value;
    static LF_TLS uint64_t attrMask = 0;
    if constexpr (M == 1) {
      detail::ensureSmemAttr(attrMask, detail::goutTrans3TinE8KBothOpt<I, E, false>, SM);
      detail::launchPdl(detail::goutTrans3TinE8KBothOpt<I, E, false>, grid, 512u, SM, p, stream, pdl);
    } else if constexpr (M == 2) {
      detail::ensureSmemAttr(attrMask, detail::goutTrans3TinE8KBoth<I, E, false, true>, SM);
      detail::launchPdl(detail::goutTrans3TinE8KBoth<I, E, false, true>, grid, 512u, SM, p, stream, pdl);
    } else {
      detail::ensureSmemAttr(attrMask, detail::goutTrans3TinE8KBoth<I, E, false, false>, SM);
      detail::launchPdl(detail::goutTrans3TinE8KBoth<I, E, false, false>, grid, 512u, SM, p, stream, pdl);
    }
  };
  auto dispatch = [&](auto mTag) {
    if (useI8) { if (edge) go(std::true_type{}, std::true_type{}, mTag);  else go(std::true_type{}, std::false_type{}, mTag); }
    else       { if (edge) go(std::false_type{}, std::true_type{}, mTag); else go(std::false_type{}, std::false_type{}, mTag); }
  };
  if (mode == 2)      dispatch(std::integral_constant<int, 2>{});
  else if (mode == 1) dispatch(std::integral_constant<int, 1>{});
  else                dispatch(std::integral_constant<int, 0>{});
}

#else
} // namespace detail
#endif

} // namespace rowcol8_90
