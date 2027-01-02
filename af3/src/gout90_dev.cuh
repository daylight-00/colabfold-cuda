// gout90_dev.cuh - gout90's types and device helpers, for every file that compiles kernels. No kernel, no host state.
// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.
#pragma once
#include <cuda/annotated_ptr>
#include "gin90_dev.cuh"

namespace gout90 {
#ifndef AF3_GT3_GSC
#define AF3_GT3_GSC 0.03125f
#endif
#ifndef AF3_GT3_TSC
#define AF3_GT3_TSC 0.03125f
#endif
#if LF_GIN90
TR90_DEVI uint64_t goutL2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
TR90_DEVI uint64_t goutPairOutPol(uint64_t prop, float frac) {
  uint64_t pol = goutL2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
TR90_DEVI void tma3LoadHint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
// (#2148: a head-plane tile - 4 positions of one head a 128-byte line, lines [head][position / 4])
TR90_DEVI void tmaHeadPlanes(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int q, int row, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %3}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(0), "r"(q >> 2), "r"(row), "l"(pol) : "memory");
}
TR90_DEVI void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif
constexpr int C = 128, R = 3, NTHR = R * 128, TILE = 32768;           // a stage: the gathered tile (2 slabs of 8 KB), the pair tile likewise
constexpr int W_O = R * 2 * TILE, OB_O = W_O + 32768, BAR_O = OB_O + C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "gout90 shared memory");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1} (rows) or {64, 1, 64} (columns), 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
};

// The gated form (fl90::GATE_OUT): `gathered` comes UNGATED and the gate is made here, gate = sigmoid(LN(pair) Wg + qb) at the very
// positions of the pair tile this kernel loads for the residual - LayerNormed in registers (a thread's two rows are a quad's: sums by
// two shuffles) into the A fragments of a product with the gate's weight (resident beside Wout), the gathered tile then gated in
// place in shared memory ahead of the output product. gin90 writes a quarter less and flash90 reads a quarter less for it.
// RG warpgroups share ONE ring of NS stages: the block's tiles in turn, tile j in stage j % NS and warpgroup j % RG's - so the tiles in
// flight are what the shared memory holds beside the two weights (five), not a whole number a warpgroup.
template <int RG, int NS> struct LayG {
  static constexpr int W_O = NS * TILE, WG_O = W_O + 32768, F_O = WG_O + 32768, BAR_O = F_O + 4 * C * 4;
  static constexpr int ISS_O = BAR_O + (NS + 1) * 8, SMEM = ISS_O + NS * 4, NTHR = RG * 128;      // (no slack: the kernel's only shared memory, aligned by its declaration)
};
struct ParamsG {
  CUtensorMap mx, mp, mw;    // as Params
  CUtensorMap mwg;           // the attention's input weight K-major f16 [512 (n)][C (k)]: the gate's 128 columns from row 384
  const float* ob; const float* qb; const float* gamma; const float* beta;
  int n, a0, tilesRow, tiles; bool tr;
};

// ---------------------------------------------------------------- fused column goutg90K + pairTransition (goutTrans90K)
// Eliminates the full bf16 pair write + read between column triangle attention and pair transition (128 ch, hidden 512):
//   Phase 1: ping-pong 2*sP (64 KB), sX gathered (32 KB), resident Wout (32 KB) + Wg (32 KB); register-gated mmaRS -> updates sP
//   Phase 2: quad-lane LN2 straight from updated pair registers into af[8][4] -> mmaRS64 against 4-slot W1/W2 ring (64 KB) -> TMA store sP.
//   0 spills, 168 regs, SMEM 231,560 <= 232,448. RELU=false: AF3 SwiGLU; RELU=true: AF2 ReLU + biases.
// (GT_ALU=1: goutTrans90K's tensor-idle phases on fewer instructions - one-pass LayerNorm statistics, the normalise as two
// FMAs, E8's x16 in the affine, the gate in f16x2; -DGT_ALU=0 for the earlier forms)
#ifndef GT_XE
#define GT_XE 1
#endif
#ifndef GT_ALU
#define GT_ALU 1
#endif
#ifndef GT_HALF
#define GT_HALF 1
#endif
// (opus GT_PP: the E8 transition's two consumer warpgroups take turns issuing each half-step's W1 chains - named barriers 3/4,
// astra e80f5dee's schedule - so one group's tanh and e4m3 packing run under the other's tensor work. Same products, same order.
// GH200, 3 rounds ABBA, trunk ms: 522 8b 898.5 -> 892.8, 261 8b 221.0 -> 220.0; the kernel 228.7 -> 217.9 us a call at 522;
// byte-identical at 261/522 x 8b/16b. -DGT_PP=0 for the old schedule)
#ifndef GT_PP
#define GT_PP 1
#endif
// (GT_PP16: the same for the 16-bit SwiGLU transition's a and b chains, a step at a time. GH200, 3 rounds ABBA, trunk ms: 522 16b
// 1068.7 -> 1057.2, 261 16b 263.6 -> 261.7; the kernel 311.5 -> 287.8 us a call at 522; byte-identical. -DGT_PP16=0 for the old)
#ifndef GT_PP16
#define GT_PP16 1
#endif
struct FuseTrans {
  bool want = false, active = false, relu = false;
  size_t doneRows = 0;
  const float *gmT = nullptr, *btT = nullptr, *b1 = nullptr, *b2 = nullptr;
  const half *W1 = nullptr, *W2 = nullptr;
  bool useEdge = false;
};
// (fable #1237 K2, AF3_ROWCOL1=1, 16-bit level 2, default off: the row and the column attention read ONE copy of the pair. The row attention's
//  gated output is not applied by a kernel of its own: goutTrans3F16K<BOTH> adds it together with the column attention's, both gates from its
//  one LN(z), then runs the transition. want: armed by the block before the row attention; have: the row attention left its ungated e4m3
//  output in rowO. Every product of the two updates still runs; what changes is the copy of the pair the column update reads.)
struct RowCol {
  bool want = false, have = false;
  const void* rowO = nullptr;
  const half* Wq = nullptr; const float *gamma = nullptr, *beta = nullptr;
  const half* Wout = nullptr;
};

struct LayT {
  static constexpr int NCWG = 2, NTHR = (1 + NCWG) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int X_O = 0, P_O = NCWG * HTILE, WOUT_O = P_O + 2 * NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (2 + 4 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans90K shared memory");
};
struct ParamsT {
  CUtensorMap mx, mp, mw, mwg, m1, m2;
  const float *ob, *qb, *gmG, *btG, *gmT, *btT, *b1, *b2;
  int n, a0, tilesRow, tiles, pairs;
  int narrow = 0;          // (fable, goutTrans3K: the last partial round dealt to every block as a narrower item - see the kernel)
  float eps;
  bool tr;
  CUtensorMap m1e, m2e;      // (E8: W1 and W2 as e4m3, their k axes in the register fragment's order - packE8K)
  CUtensorMap m1p;           // (goutTrans3K AB: W1 again with each 64-row block 32 gate rows then the same 32 hidden's up rows)
  float inv1 = 0.f, inv2 = 0.f;
  bool pk = false;           // (packed f16x2 silu(a)*b in 16-bit SwiGLU path, AF3_TR_PK=0 off)
  bool hacc = false;         // (AF3_GT_HACC, default on - =0 off: the 16-bit widening's two chains with f16 accumulators - the SwiGLU reads them
                             // as f16x2 pairs, no packs; W2 stays f32. Not byte-identical: 261 CA 0.05-0.16 A raw / 0.005-0.018 superposed, pLDDT -0.01;
                             // 522 per-chain superposed 0.03-0.74 A; hidden absmax < 64)
  bool prePair = false;      // (preload sP + sW ring + Phase 1a before PDL_WAIT(), AF3_PRE_PAIR=0 off)
  uint64_t xProp = 0, pOutProp = 0;
  float pOutFrac = 0.f;
  float e8hg = 0.5f, e8io = 1.f; // (AF3_GOUT_E8: 0.5/(4*swg) for gate tanh, 1/(2*swo) for Wout residual)
  int bfStats = 0;           // (#433, ChatGPT: goutTrans3K's LayerNorm row moments as packed bf16x2 chains - 8-bit level 2; AF3_GT3_BFSTATS=0 off)
  int x8 = 0;                // (#438B: gathered input is e4m3 [rows][n][128], 8 KiB SW128 TMA, 16B private LDSM order)
  unsigned* pvOvf = nullptr; // canonical &fl90::LF_FL_PVOVF for non-RDC split TUs
};
struct ParamsTE : ParamsT {
  CUtensorMap mxEdge, mpEdge;
  int bodyTiles;
  int er = 4;                 // (claude, AF3_GT_E32: edge rows a tile - 4 x 16 columns, or 2 x 32 for 17..32-column tails)
  int esub = 1;               // (claude + ChatGPT #172, AF3_GT_E48: 3 for 33..48-column tails - each 4 rows as three 4 x 16 subtiles)
};
struct ParamsTTin8 : ParamsT {
  CUtensorMap mwtin, ma, mb;
  const float *mask = nullptr, *multSqrt = nullptr, *i8A = nullptr, *i8B = nullptr;
  const uint4* lnhW = nullptr;
  float* lnhOut = nullptr;
  long long lnhStride = 0;
  int lnhHalf = 0, Lp = 0;
};
struct ParamsTTin8E : ParamsTTin8 {
  CUtensorMap mxEdge, mpEdge, maEdge, mbEdge;
  int bodyTiles = 0, er = 4, esub = 1;
};
struct ParamsTTin16 : ParamsT {
  CUtensorMap mwtin, ma, mb;
  const float* mask = nullptr;
  const uint4* lnhW = nullptr;
  float* lnhOut = nullptr;
  long long lnhStride = 0;
  int lnhHalf = 0, Lp = 0;
  uint8_t ptrimBits = 0;
  uint8_t _pad16[3] = {};
};
// edge tile e: its first row (relative to a0) and first column. esub 3: e = 3 x (4-row group) + subtile, columns 16 x subtile on.
template <class P>
__device__ __forceinline__ void edgeAt(const P& p, int e, int& ar, int& b0) {
  if constexpr (std::is_same_v<P, ParamsTE> || std::is_same_v<P, ParamsTTin8E>) {
    if (p.esub == 3) { const int g = e / 3; ar = g * 4; b0 = p.tilesRow * 64 + 16 * (e - 3 * g); return; }
    ar = e * p.er; b0 = p.tilesRow * 64;
  } else { ar = 0; b0 = 0; }
}

#if LF_GIN90
template <int OFFB>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
// Start fused W2 from slice 0 via predicate scale-d, skipping acc zeroing (H100A fe1ae67 + E8 form).
template <int OFF>
TR90_DEVI void downFirst(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void downFirstE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFFB>
TR90_DEVI void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64_0<0>(acc, af[0], blo, bhi);       mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
// (AF3_GT_HACC: the 16-bit transition's widening with f16 accumulators - the f16x2 pairs the SwiGLU reads: an f16 accumulator across eight k16 steps)
template <int OFFB, int SD>
TR90_DEVI void mmaRS64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
TR90_DEVI void chainRS64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64h<0, 0>(acc, af[0], blo, bhi);       mmaRS64h<32, 1>(acc, af[1], blo, bhi);
  mmaRS64h<64, 1>(acc, af[2], blo, bhi);      mmaRS64h<96, 1>(acc, af[3], blo, bhi);
  mmaRS64h<8192, 1>(acc, af[4], blo, bhi);    mmaRS64h<8192 + 32, 1>(acc, af[5], blo, bhi);
  mmaRS64h<8192 + 64, 1>(acc, af[6], blo, bhi); mmaRS64h<8192 + 96, 1>(acc, af[7], blo, bhi);
}
TR90_DEVI void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
TR90_DEVI void fenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int OFF>
TR90_DEVI void downFirstH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %39, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, keep, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void mmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS128h0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif
#if defined(KB_ABL) && KB_ABL == 8
__device__ __forceinline__ int gtCeil(uint32_t u) { int c = 0; for (int k = 0; k < 4; ++k) c += ((u >> (8 * k)) & 0x7Fu) == 0x7Eu; return c; }
#endif
#if defined(KB_ABL) && KB_ABL == 9
#define GT_CLK_DECL unsigned long long gt_t = 0
#define GT_CLK_START gt_t = clock64()
#define GT_CLK_MARK(i) do { const unsigned long long gt_n = clock64(); if (elect && cw == 0) atomicAdd(&GT_CLK[i], gt_n - gt_t); gt_t = gt_n; } while (0)
#else
#define GT_CLK_DECL
#define GT_CLK_START
#define GT_CLK_MARK(i)
#endif
// ---- E8 (the default where the card's 8-bit forms are on; AF3_GT_E8=0): the pair transition's three products on e4m3 operands - the LayerNormed pair at x16
// and the gated activation at x4 in registers, W1 and W2 e4m3 at one scale a tensor - where the f16 form runs at 46% of the
// f16 tensor rate (dev/af3.md, 2026-12-13). An e4m3 register fragment holds four k a register: this thread's channels
// 8 nb + 2 q (+1) land at hardware k = 32 s + 16 h + 4 q + j <- channel 32 s + 16 h + 8 (j >> 1) + 2 q + (j & 1), so the
// weights' k axis is packed in that order (a dot product does not care).
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma64e8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8z(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8hz(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma128e8hz(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
      "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma128e8h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
      "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI uint32_t e8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r; }
TR90_DEVI uint32_t e8x2h(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r; }
TR90_DEVI void chainRS128e8(float (&acc)[64], const uint32_t (&af8)[4][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mma128e8<0, 0>(acc, af8[0], lo, hi); mma128e8<32, 1>(acc, af8[1], lo, hi);
  mma128e8<64, 1>(acc, af8[2], lo, hi); mma128e8<96, 1>(acc, af8[3], lo, hi);
}
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void ldTile128E8Raw(uint32_t (&e0)[8], uint32_t (&e1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ch = (uint32_t)(2 * k) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(e0[2 * k]), "=r"(e1[2 * k]), "=r"(e0[2 * k + 1]), "=r"(e1[2 * k + 1])
                 : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void ldHeadPlanesE8Raw(uint32_t (&e0)[8], uint32_t (&e1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15)), group = row >> 2;
  const uint32_t sub = (row & 3u) * 2u + (uint32_t)(lane >> 4), rb = base + group * 128u + ((sub ^ (group & 7u)) << 4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(e0[2 * k]), "=r"(e1[2 * k]), "=r"(e0[2 * k + 1]), "=r"(e1[2 * k + 1])
                 : "r"(rb + (uint32_t)k * 2048u) : "memory");
  }
}
TR90_DEVI uint32_t cvtE8Pair(uint32_t w, int hi) {
  uint32_t r;
  if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(r) : "r"(w));
  else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
#endif
// ---- goutTrans3K (claude, AF3_GT3=1): goutTrans90K's E8 + OPT + GT_ALU form on THREE consumer warpgroups. One weight pass
// serves 192 positions (261 tokens: 3 passes of the transition's weights instead of 5). Each consumer owns two 16 KB slabs: P (its
// pair tile, read for LayerNorm 1 and again for the residual, then released to the next tile's load, which runs under the whole
// transition) and XY (the gathered tile X, then the residual y through the transition, then the stored output). W1 runs in
// quarters (m64n32k32, 16 + 16 accumulators) with one W2 k32 step each, so no product phase holds the pair in registers and the
// consumers fit setmaxnreg 160 (512 threads, a producer warpgroup at 24). The products in goutTrans90K's order (byte-identical).
struct LayT3 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, W2_O = WR_O, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K shared memory");
};
// (#287, ChatGPT/Gemini: when GO_E8 && AB, Wout (16K) + Wg (16K) leave 32K unused in LayT3; pack Wout(16K)+Wg(16K)+
//  2-slot W1 ring(32K)+full 64K resident W2(64K) inside the same 231,528 B SMEM. Warp 3 loads W2 once into readyW2 so
//  the first X prefetch is not delayed; warp 2 streams only W1 (8 vs 12 TMAs/triple, -33% weight TMA & barriers).)
struct LayT3W2 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K W2RES shared memory");
};
// (#976 Step 2: LayT3W2 + 512 B sHs[128] for ParamsI8 scales; W_tin streams strictly through dead 32 KiB WR_O ring, protecting Wout/Wg/W2)
struct LayT3W2Tin {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536;
  static constexpr int I8_O = F_O + 4 * gout90::C * 4;
  static constexpr int BAR_O = I8_O + gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3TinE8K shared memory");
};
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma32e8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma32e8z(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif
// (shared reads the compiler may not hoist out of the tile loop or above a wait)
TR90_DEVI uint32_t lds32(const uint32_t* p) {
  uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v;
}
TR90_DEVI float2 ldsF2(const float* p) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
  return v;
}
// (AB: W1 from m1p, a quarter's gate and up in ONE m64n64k32 chain - half the n32 instructions, whose floor is 13.5 ns
// against 18 for n64 - at the same 32 registers; the tanh no longer overlaps the up product)
// #433 (ChatGPT): a row's moments over a lane's 16 packed bf16 pairs as two packed bf16x2 chains (even / odd nb: HADD2 for the
// sum, HFMA2 for the sum of squares, 8 terms a chain), widened to f32 and combined; the shuffles, mean, variance and rsqrt stay
// f32. 8-bit level 2 only (goutTrans3K: GH200 R2 trunk -0.45% at 1,000 and 1,400; bf16 RN unit roundoff 2^-8, accumulated over 8
// terms; HADD2 lowers to a BF16 HFMA2). The uncentred variance fails when a row's |mean| is large against its sd (Fable's simulation:
// rstd error 0.4% rms at |mean| / sd = 2, 9% at 10): the kernel recomputes a warp's moments in f32 when any of its rows has
// mean^2 > 2 var. Retries and held frames (PV_HACC_OFF / HOLD) take the f32 moments.
__device__ __forceinline__ void bfMoments16(const uint32_t (&x)[16], float& s, float& q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800   // (no bf16 pair arithmetic below sm_80: f32 moments, the packed chains are not parsed)
  constexpr bool F32 = true;
#else
  constexpr bool F32 = zs::F16;
#endif
  if constexpr (F32) {   // (#875: the packed chains square in the storage format; half overflows there, so f32 moments)
    float ss = 0.f, qq = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) { const float a = zs::lo(x[nb]), b = zs::hi(x[nb]); ss += a + b; qq = fmaf(a, a, fmaf(b, b, qq)); }
    s = ss; q = qq;
    return;
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  __nv_bfloat162 sa = __float2bfloat162_rn(0.f), sb = sa, qa = sa, qb = sa;
#pragma unroll
  for (int nb = 0; nb < 16; nb += 2) {
    const __nv_bfloat162 u = *reinterpret_cast<const __nv_bfloat162*>(&x[nb]), w = *reinterpret_cast<const __nv_bfloat162*>(&x[nb + 1]);
    sa = __hadd2(sa, u); qa = __hfma2(u, u, qa); sb = __hadd2(sb, w); qb = __hfma2(w, w, qb);
  }
  const float2 s1 = __bfloat1622float2(sa), s2 = __bfloat1622float2(sb), q1 = __bfloat1622float2(qa), q2 = __bfloat1622float2(qb);
  s = (s1.x + s1.y) + (s2.x + s2.y); q = (q1.x + q1.y) + (q2.x + q2.y);
#endif
}
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
// (#899: one LayerNorm row pair normalized, scaled and shifted as packed f16 and packed to e4m3 from f16. The shift comes from the ROUNDED
//  reciprocal, so a mean that is large against the spread still cancels; the moments, the mean and the reciprocal stay f32. gm / bt: f16 pairs)
__device__ __forceinline__ void pnorm16(uint32_t (&o)[4][4], const uint32_t (&x0)[16], const uint32_t (&x1)[16], float m0, float m1, float i0, float i1,
                                        const float* gmS, const float* btS, int q, float& nMax) {
  using namespace tr90;
  const uint32_t i0h = packH(i0, i0), i1h = packH(i1, i1);
  const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&i0h)), r1 = __half22float2(*reinterpret_cast<const __half2*>(&i1h));
  const float n0f = -m0 * r0.x, n1f = -m1 * r1.x;
  const uint32_t n0h = packH(n0f, n0f), n1h = packH(n1f, n1f);
  nMax = fmaxf(nMax, fmaxf(fabsf(n0f), fabsf(n1f)));
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    const uint32_t gm = lds32(reinterpret_cast<const uint32_t*>(gmS) + 4 * nb + q), bt = lds32(reinterpret_cast<const uint32_t*>(btS) + 4 * nb + q);
    uint32_t a, c;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(x0[nb]), "r"(i0h), "r"(n0h)); asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(a), "r"(gm), "r"(bt));
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(x1[nb]), "r"(i1h), "r"(n1h)); asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(c), "r"(gm), "r"(bt));
    const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
    o[st][2 * hh] |= e8x2h(a) << sh;
    o[st][2 * hh + 1] |= e8x2h(c) << sh;
  }
}
#endif
struct TransW8 { uint8_t* w1 = nullptr; uint8_t* w2 = nullptr, *w2q = nullptr; uint8_t* w1p = nullptr; float s1 = 1.f, s2 = 1.f; };
}  // namespace gout90
