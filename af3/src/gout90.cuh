// gout90.cuh - kernels and launchers; types and device helpers: gout90_dev.cuh
#pragma once
#include "gin90.cuh"
#include "rowcol8_90.cuh"
#include "gout90_dev.cuh"
// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.

namespace gout90 {
// ---- (fable #1176: the LN rows of the HACC_ALL transition kernels in e4m3's SUBNORMAL range) ----
// e4m3 keeps three mantissa bits on a value of .01 as on a value of 3; below 2^-6 its codes are subnormal: a uniform grid of step
// 2^-9 with a zero exponent field. With the rows scaled DOWN by a power of two the conversion itself rounds the small channels to a
// uniform step (at 1/32: a 1/16 grid for |v| < 1, the zero code for |v| < 1/32; larger values keep their normal three bits) - fewer
// one-bits on the tensor operand at ZERO instructions: the scale sits in the gain / offset tables the rows already use, and is undone in
// the two constants that already multiplied the accumulators (16 e8hg -> (4 / GSC) e8hg, 8 inv1 -> (16 / TSC) inv1). The f16
// accumulators get more headroom. Compile time; the old forms are AF3_GT3_GSC 0.25f (gate rows) and AF3_GT3_TSC 2.f (W1 rows).
// The values must be powers of two. HACC_ALL instances only (goutTrans3K HACC_ALL, goutTrans3TinE8K).
inline int goutL2Mask() {
  static const int m = getenv("AF3_GOUT_L2") ? atoi(getenv("AF3_GOUT_L2")) : 3;
  return m;
}
inline uint64_t goutL2Prop(int mode) {
  using A = cuda::access_property;
  if (mode == 1) return static_cast<uint64_t>(A{A::streaming{}});
  if (mode == 2) return static_cast<uint64_t>(A{A::persisting{}});
  return static_cast<uint64_t>(A{});
}
inline float goutPairOutFrac() {
  const int f = (goutL2Mask() >> 1) & 3;
  return f == 1 ? 1.f : (f == 2 ? 0.5f : (f == 3 ? 0.25f : 0.f));
}

__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sOb = reinterpret_cast<float*>(smem + OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);       // [warpgroup][stage]
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < gout90::C; i += NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  // this warpgroup's tiles: (blockIdx.x R + wg), + gridDim.x R, ...; tile t is grid row a0 + t / tilesRow, positions 64 (t % tilesRow) ..
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    float acc[64];
    barWait(full + s, (k >> 1) & 1);
    wgFence();
    {
      const uint64_t dx = desc(st);
      const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
      gin90::mmaSS<0, 0, 0>(acc, alo, ahi, blo, bhi); gin90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192, 16384>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    // the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    uint8_t* sP = smem + s * TILE + 16384;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = zs::pk(zs::lo(x0) + (acc[4 * nb] + b.x), zs::hi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = zs::pk(zs::lo(x1) + (acc[4 * nb + 2] + b.x), zs::hi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + 2 < nIter) {                 // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + 2);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
template <int RG, int NS>
__global__ void __launch_bounds__(RG * 128, 1) goutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayG<RG, NS>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sOb = reinterpret_cast<float*>(smem + L::F_O);
  float* sQb = sOb + gout90::C; float* sGm = sQb + gout90::C; float* sBt = sGm + gout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);       // [stage]
  uint64_t* wBar = full + NS;
  volatile int* issued = reinterpret_cast<volatile int*>(smem + L::ISS_O);     // [stage]: the tile whose loads are in it (see the wait)
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < NS) issued[tid] = -1;
  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sOb[i] = p.ob ? p.ob[i] : 0.f; sQb[i] = p.qb ? p.qb[384 + i] : 0.f; sGm[i] = p.gamma[i]; sBt[i] = p.beta[i];
  }
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 384);
  }
  __syncthreads();
  // the block's tiles: blockIdx.x, + gridDim.x, ...; tile j of them in stage j % NS, worked by warpgroup j % RG
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    issued[s] = k;
  };
  if (tid == 0) { for (int k = 0; k < NS && k < nIter; ++k) issue(k); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW)), dwg = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  for (int k = wg; k < nIter; k += RG) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    uint8_t* sX = smem + s * TILE;
    uint8_t* sP = sX + 16384;
    // 🔴 a stage's phases belong to DIFFERENT warpgroups here, and an mbarrier wait knows a phase by its parity alone: a warpgroup
    // that arrives before the tile one phase back has even landed would read that phase's parity as 'done'. So it first waits
    // until its own tile's loads have been issued into the stage - from then the parity is this phase's.
    while (issued[s] != k) {}
    barWait(full + s, (k / NS) & 1);
    // ---- LN of this thread's two pair rows (rl and rl + 8: columns 8 nb + 2 q and one more), into the gate product's A fragments
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += zs::lo(x0[nb]) + zs::hi(x0[nb]); s1 += zs::lo(x1[nb]) + zs::hi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(x0[nb]) - m0, b = zs::hi(x0[nb]) - m0, c = zs::lo(x1[nb]) - m1, d = zs::hi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + 1e-5f), i1 = rsqrtf(v1 * (1.f / gout90::C) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGm + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBt + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((zs::lo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((zs::lo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    // ---- the gathered tile gated directly into af[8][4] registers (no sX write-back, fence or barSync), then mmaRS with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = *reinterpret_cast<const float2*>(sQb + 8 * nb + 2 * q);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sX + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = zs::pk(zs::lo(x0) + (acc[4 * nb] + b.x), zs::hi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = zs::pk(zs::lo(x1) + (acc[4 * nb + 2] + b.x), zs::hi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NS < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NS);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
template <int RG, int NS>
inline void runGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  using L = LayG<RG, NS>;
  static_assert(L::SMEM <= 232448, "gout90 (gated) shared memory");
  const fl90::GateOut& go = fl90::GATE_OUT;
  ParamsG p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gamma = go.gamma; p.beta = go.beta;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((goutg90K<RG, NS>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  goutg90K<RG, NS><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, STREAM>>>(p);
}
inline LF_TLS FuseTrans FUSE_TRANS;
inline LF_TLS RowCol ROWCOL;
inline bool rowColEnv() { static const bool on = !(getenv("AF3_ROWCOL1") && !atoi(getenv("AF3_ROWCOL1"))); return on && lfmath::allowApprox2(); }
inline bool rowCol8Env() { static const bool on = !(getenv("AF3_ROWCOL8") && !atoi(getenv("AF3_ROWCOL8"))); return on && lfmath::allowApprox2(); }
// (#976 Step 2, AF3_GT_TIN=1: fuse PairTransition(block k) -> TriIn_Outgoing(block k+1) + inline LNH(block k))
struct FuseTin8 {
  bool want = false, done = false;
  const float* mask = nullptr;
  const uint8_t* win8 = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int L = 0, Lp = 0;
  const float *i8A = nullptr, *i8B = nullptr;
  bool i8Ran = false, i8Able = false;
  const uint4* lnhW = nullptr;
  float* lnhOut = nullptr;
  long long lnhStride = 0;
  int lnhHalf = 0;
  bool lnhDone = false;
  std::function<void()> beforeLaunch;
  // Track G2 (AF3_GT_TIN16=1): 16-bit outgoing tin90 fusion fields (shares armLnh & lifecycle with FUSE_TIN8)
  const half* win16 = nullptr;
  __nv_bfloat16 *a16 = nullptr, *b16 = nullptr;
  bool is16 = false;
};
inline LF_TLS FuseTin8 FUSE_TIN8;
// (fable #556: the caller holds the transition off its e4m3 form for the updates it launches meanwhile - the template stack's
// blocks of a job with templates; asked by willGath8Trans too, so the attention before it hands over the matching form)
inline LF_TLS bool E8_HOLD = false;

// (dev/kbench, KB_ABL == 9: the kernel's own clock a phase - thread 0 of the first consumer warpgroup's... the block's thread
// that is `elect` in warpgroup cw == 0 - summed over its tiles)
// (dev/kbench, KB_ABL == 8: the E8 transition's two register operands' bytes at e4m3's ceiling - they are never in memory,
// so LF_E8_SAT's scan cannot see them: [0] LayerNorm bytes, [1] of them at the ceiling, [2] gated-activation bytes, [3] at the ceiling)
#if defined(KB_ABL) && KB_ABL == 8
__device__ unsigned long long GT_SAT[4];
__global__ void gtSatReadK(unsigned long long* out) { for (int i = 0; i < 4; ++i) { out[i] = GT_SAT[i]; GT_SAT[i] = 0; } }
#endif
#if defined(KB_ABL) && KB_ABL == 9
__device__ unsigned long long GT_CLK[8];
__global__ void gtClkReadK(unsigned long long* out) { for (int i = 0; i < 8; ++i) { out[i] = GT_CLK[i]; GT_CLK[i] = 0; } }
#define GT_CLK_DECL unsigned long long gt_t = 0
#define GT_CLK_START gt_t = clock64()
#define GT_CLK_MARK(i) do { const unsigned long long gt_n = clock64(); if (elect && cw == 0) atomicAdd(&GT_CLK[i], gt_n - gt_t); gt_t = gt_n; } while (0)
#else
#define GT_CLK_DECL
#define GT_CLK_START
#define GT_CLK_MARK(i)
#endif
// Prepack F16 SwiGLU W1 [128][1024] + W2 [512][128] into one contiguous half[24][128][64] in ring order
__global__ void packF16RingK(const half* __restrict__ w1, const half* __restrict__ w2, half* __restrict__ dst) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 24 * 128 * 64) return;
  const int slot = idx >> 13, rem = idx & 8191, r = rem >> 6, c = rem & 63;
  const int j = slot / 3, h = slot - 3 * j;
  if (h < 2) {
    dst[idx] = w1[(size_t)(64 * (r >> 6) + c) * 1024 + (size_t)(h * 512 + 64 * j + (r & 63))];
  } else {
    dst[idx] = w2[(size_t)(64 * j + c) * 128 + (size_t)r];
  }
}
// Direct zero-sum shifted-LN (c = 0.25) pack for F16 SwiGLU ring: folds gmT/btT into W1 with zero extra allocation.
// Launch <<<1536, 128>>>: blocks 0..1023 fold W1 column n across k=0..127; blocks 1024..1535 copy W2 unchanged.
__global__ void packF16RingFoldK(const half* __restrict__ w1, const half* __restrict__ w2,
                                 const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (n >> 9)) * 8192 + (size_t)((k >> 6) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(a + delta);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}
// AB128 folded F16 ring: slot 3*j+0 holds k=0..63 [0.5*gate | up], slot 3*j+1 holds k=64..127 [0.5*gate | up], slot 3*j+2 holds W2.
__global__ void packF16RingFoldAbK(const half* __restrict__ w1, const half* __restrict__ w2,
                                   const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    const float val = (a + delta) * ((n < 512) ? 0.5f : 1.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (k >> 6)) * 8192 + (size_t)((n >> 9) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(val);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}
// w [N][K] f16 (kMajor) -> out [rows of rowBytes]: row (n0 + n) holds K e4m3 bytes of w[n][k0 + perm(k)] x scale, zero-padded
__global__ void packE8K(const half* w, uint8_t* out, float scale, int N, int K, int ldK, int k0, int rowBytes, int trim = 0) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * rowBytes) return;
  const int n = i / rowBytes, k = i % rowBytes;
  uint8_t v = 0;
  if (k < K) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    v = e4m3TrimBits(__half2float(w[(size_t)n * ldK + k0 + ch]) * scale, trim);
  }
  out[i] = v;
}
__global__ void absMaxBitsK(const half* w, size_t n, int* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float a = fabsf(__half2float(w[i])); atomicMax(out, __float_as_int(a)); }
}
__global__ void goutAbsMaxFinK(const half* w, int n, unsigned* out) {
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = fabsf(__half2float(w[i]));
    m = v <= 65504.f ? fmaxf(m, v) : __int_as_float(0x7f800000);
  }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
inline bool goutE8On() {
  static const bool on = !(getenv("AF3_GOUT_E8") && !atoi(getenv("AF3_GOUT_E8")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
}
inline bool goutTrans3W1hOn() {
  static const bool on = !(getenv("AF3_GT3_W1H") && !atoi(getenv("AF3_GT3_W1H")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool goutTrans3HaccAllOn() {
  static const bool on = !(getenv("AF3_GT3_HACC_ALL") && !atoi(getenv("AF3_GT3_HACC_ALL")));
  return on && zs::F16 && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool goutTrans3F16AbOn() {
  static const bool on = !(getenv("AF3_GT3F16_AB128") && !atoi(getenv("AF3_GT3F16_AB128")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
// Pack a [128][128] K-major f16 weight into [128][128] e4m3 (packE8K K order) at power-of-two sw <= 448/max|w|.
// Returns {nullptr, 0.f} on capture cache miss or if any element is non-finite (caller falls back to f16).
inline std::pair<uint8_t*, float> packGoE8(const half* wKm) {
  if (!wKm) return { nullptr, 0.f };
  const int tr = w8TrimE8(2);
  static LF_TLS std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : cache) if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM)); cache.clear(); });
    hooked = true;
  }
  const auto key = std::make_pair(wKm, tr);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return { nullptr, 0.f };
  static LF_TLS unsigned* dMx = nullptr;
  if (!dMx) CK(cudaMalloc(&dMx, 4));
  CK(cudaMemsetAsync(dMx, 0, 4, STREAM));
  goutAbsMaxFinK<<<1, 256, 0, STREAM>>>(wKm, 128 * 128, dMx);
  unsigned bits = 0u;
  CK(cudaMemcpyAsync(&bits, dMx, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx = 0.f; memcpy(&mx, &bits, 4);
  if (!std::isfinite(mx)) return cache[key] = { nullptr, 0.f };
  const float sw = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
  uint8_t* dst = nullptr;
  CK(cudaMalloc(&dst, 128 * 128));
  packMark();
  packE8K<<<64, 256, 0, STREAM>>>(wKm, dst, sw, 128, 128, 128, 0, 128, tr);
  return cache[key] = { dst, sw };
}
// (fable) goutTrans3K / goutTrans3F16K: the narrow last round. Taken where the card is not on its power cap (a narrow item still
// takes a whole pass of W1: more passes in all, which is joules on a capped card - the 600+ tail-wave tests of 12-20 were flat or
// worse) and where the longest block loses at least one warpgroup pass (last items of 1 or 2 tiles; with 3-tile last items the
// rounds are the stock ones and only passes are added). AF3_GT3_NARROW=0: off, =2: at every size, =3: without the second rule
inline bool gt3Narrow(int tiles, int sms) {
  static const int env = getenv("AF3_GT3_NARROW") ? atoi(getenv("AF3_GT3_NARROW")) : 1;
  if (env == 0 || tiles <= 0) return false;
  if (env == 2) return true;
  const int grid = std::min((tiles + 2) / 3, sms);
  const int rem = tiles % (3 * grid), maxLast = (rem + grid - 1) / grid;
  return tiles < 3000 && (env == 3 || (rem > 0 && maxLast <= 2));
}
inline bool gt3Pnorm(int n) {   // (#899: on by default at 1..768 tokens incl. L=200 SXM -0.37ms 7/8; AF3_GT3_PNORM=0 off, 1 everywhere)
  static const int v = getenv("AF3_GT3_PNORM") ? atoi(getenv("AF3_GT3_PNORM")) : -1;
  return v != 0 && (v > 0 || (n >= 1 && n <= 768)) && lfmath::allowApprox2();
}
// (#1230: may goutTrans3TinE8K run with TF's literals? AF3_GT3_TF=0 off, AF3_GT3_SHOW=1 prints the fields once a launch)
template <class PT> inline int gt3Tf(const PT& p) {
  static const bool on = !(getenv("AF3_GT3_TF") && !atoi(getenv("AF3_GT3_TF"))), show = getenv("AF3_GT3_SHOW") != nullptr;
  if (show) fprintf(stderr, "GT3SHOW n=%d x8=%d prePair=%d lnhW=%d lnhHalf=%d mask=%d narrow=%d\n", (int)p.n, (int)p.x8, (int)p.prePair,
                    p.lnhW != nullptr, (int)p.lnhHalf, p.mask != nullptr, (int)p.narrow);
  return on && p.x8 && p.prePair && p.lnhW && p.lnhHalf && !p.mask;
}
inline bool gt3TinPnorm() {     // (#1137: packed f16x2 normalize in 8a2 goutTrans3TinE8K; AF3_GT3_PNORM=0 off)
  static const int v = getenv("AF3_GT3_PNORM") ? atoi(getenv("AF3_GT3_PNORM")) : -1;
  return v != 0 && lfmath::allowApprox2();
}
#if defined(LF_GOUT90_TU_SPLIT) && !defined(KB_ABL)
template <bool RELU, typename PT = ParamsT, bool E8 = false, bool OPT = false, bool WPACK = false, bool FOLD = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ PT p);
template <typename PT, bool AB = false, bool GO_E8 = false, bool W1H = false, bool W2RES = false, bool HACC_ALL = false, bool PN = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3K(const __grid_constant__ PT p);
template <bool I8_OUT = false, bool P4OV = false, typename PT = ParamsTTin8, bool PN = false, int I8T = 0, int TF = 0>
__global__ void __launch_bounds__(LayT3W2Tin::NTHR, 1) goutTrans3TinE8K(const __grid_constant__ PT p);
template <typename PT, bool HACC_W2 = false, bool PP3 = false, bool AB_N32 = false, bool AB128 = false, bool GFOLD = false, bool LNTR = false, bool GATH8 = false, bool BOTH = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3F16K(const __grid_constant__ PT p);
template <bool LNTR = false, bool GATH8 = false, bool BOTH = false, int PK = 0>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3Tin16K(const __grid_constant__ ParamsTTin16 p);
#else
#include "gout90_8_kernels.cuh"
#include "gout90_16_kernels.cuh"
#endif
// #951: the folded gate of goutTrans3F16K (its GFOLD form).
inline const half* gtGateFold(const half* Wq, const float* g, const float* b, bool capMissNull = false);
// Default from 513 tokens (trunk, GH200/H100 SXM, 16-bit level 2: 513..576 -0.05..-0.49%, 600 / 1,000 / 1,400 -0.2 / -0.3 / -0.2%, level at 200..448); AF3_GT3_GF=0 off, 1 every length.
inline bool gt3GateFold(int n) { static const int v = getenv("AF3_GT3_GF") ? atoi(getenv("AF3_GT3_GF")) : -1; return v != 0 && (v > 0 || n >= 513) && lfmath::allowApprox2(); }
// goutTrans3K or goutTrans90K: a 3-warpgroup pass costs ~1.40-1.43x a 2-warpgroup one with W1's gate and up paired in n64 (AB;
// 1.58x in n32 quarters), so the 3-warpgroup form runs where 143 * w3 < 100 * w2 and w3 >= 3 (enables 600..1400 on 132 SMs
// where 3*w3 == 2*w2 (+0..1): -4/-10/-17/-37/-76 ms SXM 8b, -82 ms at 1400 8b GH200, byte-identical; keeps 200/261/400/522
// unchanged). AF3_GT3=0 / 1 forces it, AF3_GT3_AB=0 the n32 quarters.
inline bool gt3Ab() { static const bool on = !(getenv("AF3_GT3_AB") && !atoi(getenv("AF3_GT3_AB"))); return on; }
// (#915, claude, from Fable's route census) Level 2 on 132 SMs, 8- and 16-bit: the three-warpgroup forms wherever two warpgroups
// need three waves or more (then three always need fewer). The counts below were written before the narrow last round (gt3Narrow)
// and left goutTrans90K at 209..384 tokens and in rounding holes above (480, 576), where it lost at every length timed; with one or
// two waves (96..176 tokens) the three-warpgroup form loses up to 6 % at 16-bit and is mixed at 8-bit. Other SM counts and levels 0 / 1 keep the counts.
// AF3_GT3_ALWAYS=0: the counts everywhere, =1: level 2 on any card
inline bool gt3Always(int sms) {
  static const int env = getenv("AF3_GT3_ALWAYS") ? atoi(getenv("AF3_GT3_ALWAYS")) : -1;
  return env != 0 && (sms == 132 || env > 0) && lfmath::allowApprox2();
}
inline int gt3AlwaysMin(int sms) { return 4 * sms + 1; }   // tiles; two warpgroups take two a block and wave
inline bool gt3Use(int tiles, int sms, bool edge = false, bool edge16 = false) {
  static const int env = getenv("AF3_GT3") ? atoi(getenv("AF3_GT3")) : -1;
  if (env >= 0) return env != 0;
  if (gt3Always(sms) && tiles >= gt3AlwaysMin(sms)) return true;
  const int p2 = (tiles + 1) / 2, p3 = (tiles + 2) / 3;
  const int w2 = (p2 + sms - 1) / sms, w3 = (p3 + sms - 1) / sms;
  // (Gemini SXM R10 8a2 400 AF3_GT3=1: -7.9 ms trunk; ChatGPT replay: edge tiles on 132 SMs at 10 w3 <= 7 w2 = exactly 385..406)
  if (edge && sms == 132 && w3 >= 3 && 10 * w3 <= 7 * w2) return true;
  // (claude q240 GH200 R10 8a2 200, AF3_GT3=1, 3 ABBA rounds: trunk 120.3 -> 118.1 ms, total -1.9 (Fable SXM -2.45); bytes differ
  // from the 2-WG form, as at 1000+. ChatGPT's replay: 16-wide edges on 132 SMs at w2 = 3, w3 = 2 are 199-208 tokens.
  // AF3_GT3_E200=0: off)
  static const bool e200 = !(getenv("AF3_GT3_E200") && !atoi(getenv("AF3_GT3_E200")));
  if (e200 && edge16 && sms == 132 && w2 == 3 && w3 == 2) return true;
  return w3 >= 3 && 143 * w3 < 100 * w2;
}
// (#819, claude) Where the wave count sent the 2-D form to the unfused path and no edge form exists (177..183, 225, 289..290,
// 317..318, 353..367 tokens on 132 SMs) the 2-D form runs: the count leaves out the second kernel and its pair round trip.
// Level 2 only. AF3_GT_NOSPLIT=0: the count alone
inline bool gtNeverSplit() { static const bool on = !(getenv("AF3_GT_NOSPLIT") && !atoi(getenv("AF3_GT_NOSPLIT"))); return on && lfmath::allowApprox2(); }
// 33..48-column edge tiles (3 x 4x16 subtiles): auto n >= 512, plus n >= 480 when the edge form strictly saves
// a wave in both 3-WG and 2-WG schedules (e.g. n = 496 on 132 SMs: 11->10 3-WG waves, 16->15 2-WG waves).
inline bool gtE48Auto(int n, int sms) {
  const int rem = n & 63;
  if (rem <= 32 || rem > 48) return false;
  if (n >= 512) return true;
  if (n < 480) return false;
  const int ft = n * ((n + 63) / 64);
  const int et = n * (n / 64) + 3 * ((n + 3) / 4);
  const int w2f = ((ft + 1) / 2 + sms - 1) / sms, w2e = ((et + 1) / 2 + sms - 1) / sms;
  const int w3f = ((ft + 2) / 3 + sms - 1) / sms, w3e = ((et + 2) / 3 + sms - 1) / sms;
  return w3e < w3f && w2e < w2f && gt3Use(ft, sms) == gt3Use(et, sms, true, false);
}
inline bool gtTinEdgeOn(int n) {
  static const int env = getenv("AF3_GT_TIN_EDGE") ? atoi(getenv("AF3_GT_TIN_EDGE")) : -1;
  if (env == 0) return false;
  if (env > 0) return true;
  // Auto: er==2 (17..32-col tail, 32-byte TMA boxes) at n >= 769 (L=800 -2.74+-0.44 ms SE, 4/4, bit-exact);
  // avoids 16-byte esub=3 overhead at 1000/1200 and low-L overhead at 400/600.
  const int rem = n & 63;
  return n >= 769 && rem > 16 && rem <= 32;
}
// The fused goutTrans + tin join by length (AF3_GT_TIN unset): n >= 960 with non-edge wave overhead <= 1, and (fable 01-02) every
// length from 641 to 959. Rule: the join computes the next block's tin from the pair tile goutTrans still holds, which removes tin's
// own launch and its read of the pair plane; that saving grows with the plane, the fused kernel's heavier launch does not. From 11
// query tiles (641 tokens) the saving is the larger one at every tail class; below it loses (GH200 500 +2.0, 576 +1.7, 632 +0.9 pct
// trunk, SXM 640 +0.4), so 640 and shorter are left alone, and from 960 the wave rule below still decides. Before, the join was
// taken below 960 only at 832..959 where no edge form applied.
// GH200 8-bit dense warm trunk against AF3_GT_TIN_LOW=0 in one binary (4 mirrored runs an arm): 641 -0.5 pct, 648 -0.6, 656 +0.1,
// 671 -1.0, 672 -0.8, 680 -1.3, 681 -1.4, 703 -1.4, 704 -1.1, 712 -0.7, 713 -0.5, 840 -1.5, 872 -2.3, 873 -2.2, 904 -0.7, 936 -1.5;
// 800 (already the 17..32 edge join) equal bytes and time. Predicted, not measured: 750 gains about 1 pct; 630 is untouched.
// Not byte-identical at the lengths that change route; levels 0 / 1 and --no-fp8 never reach this. AF3_GT_TIN_LOW: 3 = this rule
// (default), 2 = 641..831 only, 1 = 641..959 only where no edge form applies, 0 = the rule before (C434 bytes). Evaluated dense
// only; the 8-bit pair chain is shared, so --spatt / --toma outputs move at the same lengths and were not re-scored.
inline bool gtTinAuto(int L, int sms) {
  if (gtTinEdgeOn(L)) return true;
  static const int low = getenv("AF3_GT_TIN_LOW") ? atoi(getenv("AF3_GT_TIN_LOW")) : 3;
  if (L < (low > 0 ? 641 : 832)) return false;
  const int rem = L & 63;
  const int tilesT = L * ((L + 63) / 64);
  const int wT = (tilesT + 3 * sms - 1) / (3 * sms);
  int tilesE = tilesT;
  if (rem > 0 && rem <= 16) tilesE = L * (L / 64) + (L + 3) / 4;
  else if (rem > 16 && rem <= 32) tilesE = L * (L / 64) + (L + 1) / 2;
  else if (rem > 32 && rem <= 48 && gtE48Auto(L, sms)) tilesE = L * (L / 64) + 3 * ((L + 3) / 4);
  const int wE = (tilesE + 3 * sms - 1) / (3 * sms);
  return L >= 960 ? (wT - wE) <= 1 : ((low >= 2 && L < 832) || (low >= 3) || tilesT == tilesE);
}
inline bool canFuseTin8(int n) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
  const FuseTrans& ft = FUSE_TRANS;
  if (!enabled || !e8On || E8_HOLD || !gtOptEnv || !pkOn || !gt3Ab() || !goutE8On()) return false;
  if (!goutTrans3W1hOn() || !w2Res || !goutTrans3HaccAllOn()) return false;
  if (!lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (hasW("trunk.embedder.helicoContact") || ft.relu || ft.b1 || ft.b2) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  if (gtTinEdgeOn(n)) {
    const int rem = n & 63, bodyTilesRow = n / 64;
    static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));
    static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
    const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
    const int er = (rem <= 16 || e48) ? 4 : 2;
    const bool edgeShape = rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
    if (edgeShape) {
      const int eTiles = n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + er - 1) / er);
      if (gt3Use(eTiles, sms, true, er == 4 && !e48)) return true;
    }
  }
  if (fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
  return gt3Use(n * tilesRow, sms);
}
inline bool gtTin16EnvOn(int n) {
  static const int on = getenv("AF3_GT_TIN16") ? atoi(getenv("AF3_GT_TIN16")) : 1;
  static const int minN = getenv("AF3_GT_TIN16_MINN") ? atoi(getenv("AF3_GT_TIN16_MINN")) : 960;
  return on > 0 && n >= minN;
}
inline bool canFuseTin16(int n) {
  if (!gtTin16EnvOn(n) || fp8TriHopper()) return false;
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool gtWpackEnv = !(getenv("AF3_GT_WPACK") && !atoi(getenv("AF3_GT_WPACK")));
  static const bool gtFoldEnv = !(getenv("AF3_GT_FOLD") && !atoi(getenv("AF3_GT_FOLD")));
  static const bool haccOnF16 = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));
  static const int gt3F16EnvAll = getenv("AF3_GT3_F16") ? atoi(getenv("AF3_GT3_F16")) : -1;
  const FuseTrans& ft = FUSE_TRANS;
  if (!enabled || !gtOptEnv || !pkOn || !gtWpackEnv || !gtFoldEnv || !GT_ALU ||
      !haccOnF16 || !goutTrans3F16AbOn() || gt3F16EnvAll == 0) return false;
  if (!gt3GateFold(n) || !lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (ft.relu || ft.b1 || ft.b2 || fl90::GATE_OUT.qb) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  if (fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
  const int gt3F16Min = gt3Always(sms) ? gt3AlwaysMin(sms) : (sms > 114) ? (lfmath::allowApprox2() ? 2400 : 3000) : 4500;
  return (gt3F16EnvAll > 0) || (n * tilesRow >= gt3F16Min);
}
inline bool willGath8Trans(int n, const half* Wout) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  const FuseTrans& ft = FUSE_TRANS;
  if (!enabled || !e8On || E8_HOLD || !gtOptEnv || !pkOn || !gt3Ab() || !goutE8On()) return false;
  if (hasW("trunk.embedder.helicoContact") || ft.relu || ft.b1 || ft.b2 || fl90::GATE_OUT.qb) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));
  const int erQ = rem <= 16 ? 4 : 2;
  static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
  const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
  const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
  const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
  static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
  const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
  const bool wantTin = FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.L == n && canFuseTin8(n);
  const bool useEdge = (!wantTin || gtTinEdgeOn(n)) && edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                     (edgeOverUnfused && fWaves * 100 > tWaves * 110));
  if (!useEdge && fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
  bool use3 = false;
  if (useEdge) {
    const int er = (rem <= 16 || e48) ? 4 : 2;
    const int tiles = n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + er - 1) / er);
    use3 = gt3Use(tiles, sms, true, er == 4 && !e48);
  } else {
    use3 = gt3Use(n * tilesRow, sms);
  }
  if (!use3) return false;
  auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
  auto wg8 = packGoE8(ptc::kMajor(fl90::GATE_OUT.Wq, C, gin90::NQ) + (size_t)384 * C);
  return wo8.first != nullptr && wg8.first != nullptr;
}
inline TransW8 getTransW8(const half* trW1, const half* trW2) {
  static LF_TLS std::map<std::pair<const half*, int>, TransW8> w8made;
  static LF_TLS bool w8hook = false;
  if (!w8hook) { FORGET_HOOKS.push_back([] { for (auto& kv : w8made) { CK(cudaFreeAsync(kv.second.w1, STREAM)); CK(cudaFreeAsync(kv.second.w2, STREAM)); CK(cudaFreeAsync(kv.second.w2q, STREAM)); if (kv.second.w1p) CK(cudaFreeAsync(kv.second.w1p, STREAM)); } w8made.clear(); }); w8hook = true; }
  if (!trW1 || !trW2) return {};
  const int trT = covTrim("tr1.", COV_BLOCK, C, w8TrimE8(1));
  const int trT2 = covTrim("tr2.", COV_BLOCK, tr90::I, w8TrimE8(1));
  const int cvKey = (covHas("tr1.", COV_BLOCK, C) ? 16 : 0) + (covHas("tr2.", COV_BLOCK, tr90::I) ? 32 : 0);
  auto key = std::make_pair(trW1, trT + 4 * trT2 + cvKey);
  auto it = w8made.find(key);
  if (it != w8made.end() && it->second.w1) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return {};
  TransW8& m = w8made[key];
  if (!m.w1) {
    const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
    const half* k1 = ptc::kMajor(trW1, C, n1); const half* k2 = ptc::kMajor(trW2, tr90::I, C);
    auto scaleOf = [&](const half* w, size_t cnt) {
      static LF_TLS int* mx = nullptr; if (!mx) CK(cudaMalloc(&mx, 4));
      CK(cudaMemsetAsync(mx, 0, 4, STREAM));
      absMaxBitsK<<<(unsigned)((cnt + 255) / 256), 256, 0, STREAM>>>(w, cnt, mx);
      int bits = 0; CK(cudaMemcpyAsync(&bits, mx, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
      float v; memcpy(&v, &bits, 4);
      return v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;
    };
    m.s1 = scaleOf(k1, (size_t)n1 * C); m.s2 = scaleOf(k2, (size_t)C * tr90::I);
    CK(cudaMalloc(&m.w1, (size_t)n1 * C)); CK(cudaMalloc(&m.w2, (size_t)(NH / 2) * C * 128));
    CovTmp cv1, cv2;
    k1 = covRound(cv1, "tr1.", COV_BLOCK, k1, 1, C, C, n1, m.s1, trT, STREAM);
    k2 = covRound(cv2, "tr2.", COV_BLOCK, k2, 1, tr90::I, tr90::I, C, m.s2, trT2, STREAM);
    packMark();
    packE8K<<<(unsigned)(((size_t)n1 * C + 255) / 256), 256, 0, STREAM>>>(k1, m.w1, m.s1, n1, C, C, 0, C, trT);
    CK(cudaMalloc(&m.w1p, (size_t)n1 * C));
    for (int b = 0; b < tr90::I / 32; ++b)
      for (int u = 0; u < 2; ++u)
        packE8K<<<(unsigned)((32 * C + 255) / 256), 256, 0, STREAM>>>(k1 + ((size_t)u * tr90::I + 32 * b) * C, m.w1p + ((size_t)64 * b + 32 * u) * C, m.s1, 32, C, C, 0, C, trT);
    for (int j = 0; j < NH / 2; ++j)
      packE8K<<<(unsigned)(((size_t)C * 128 + 255) / 256), 256, 0, STREAM>>>(k2, m.w2 + (size_t)j * C * 128, m.s2, C, 128, tr90::I, 128 * j, 128, trT2);
    CK(cudaMalloc(&m.w2q, (size_t)(NH / 2) * C * 128));
    for (int j = 0; j < NH / 2; ++j)
      packE8K<<<(unsigned)(((size_t)C * 128 + 255) / 256), 256, 0, STREAM>>>(k2, m.w2q + (size_t)j * C * 128, 0.25f * m.s2, C, 128, tr90::I, 128 * j, 128, trT2);
  }
  return m;
}
inline bool willRowCol8K2(int n, const half* woutRow, const half* wqRow, const float* gRow, const float* bRow,
                          const half* woutCol, const half* wqCol, const float* gCol, const float* bCol,
                          const half* trW1, const half* trW2) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
  static const bool gath8On = !(getenv("AF3_GATH8") && !atoi(getenv("AF3_GATH8")));
  if (!rowCol8Env() || !enabled || !e8On || E8_HOLD || !gtOptEnv || !pkOn || !gt3Ab() || !goutE8On() || !gath8On) return false;
  if (!goutTrans3W1hOn() || !w2Res || !goutTrans3HaccAllOn() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (hasW("trunk.embedder.helicoContact") || n < 64) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));
  const int erQ = rem <= 16 ? 4 : 2;
  static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
  const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
  const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
  const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
  static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
  const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
  const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                     (edgeOverUnfused && fWaves * 100 > tWaves * 110));
  if (!useEdge && fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
  bool use3 = false;
  if (useEdge) {
    const int er = (rem <= 16 || e48) ? 4 : 2;
    const int tiles = n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + er - 1) / er);
    use3 = gt3Use(tiles, sms, true, er == 4 && !e48);
  } else {
    use3 = gt3Use(n * tilesRow, sms);
  }
  if (!use3) return false;
  const TransW8 w8 = getTransW8(trW1, trW2);
  if (!w8.w1) return false;
  const float inv1 = 1.f / (16.f * w8.s1), inv2 = 1.f / (4.f * w8.s2);
  if (!(inv1 >= 1.f / (16.f * 512.f) && inv2 >= 1.f / 512.f && (8.f / AF3_GT3_TSC) * inv1 <= 16384.f)) return false;
  // Trunk pass 0 warms both caches eagerly before pass-1 capture; capMissNull=true prevents cudaMalloc on any cold-gate capture miss.
  auto okPair = [&](const half* wo, const half* wq, const float* g, const float* b) -> bool {
    auto wo8 = packGoE8(ptc::kMajor(wo, C, C));
    auto wg8 = packGoE8(gtGateFold(wq, g, b, /*capMissNull=*/true));
    if (!wo8.first || !wg8.first) return false;
    const float e8hg = 0.5f / (4.f * wg8.second), e8io = 1.f / (2.f * wo8.second);
    return e8hg >= 1.f / 2048.f && e8io >= 1.f / 512.f && (4.f / AF3_GT3_GSC) * e8hg <= 16384.f;
  };
  return okPair(woutRow, wqRow, gRow, bRow) && okPair(woutCol, wqCol, gCol, bCol);
}
inline bool willGath8Trans16(int n) {
  static const bool colO8On = !(getenv("AF3_COL_O8") && !atoi(getenv("AF3_COL_O8")));
  static const bool o8On = !(getenv("AF3_O8_E4M3") && !atoi(getenv("AF3_O8_E4M3")));
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool gtWpackEnv = !(getenv("AF3_GT_WPACK") && !atoi(getenv("AF3_GT_WPACK")));
  static const bool gtFoldEnv = !(getenv("AF3_GT_FOLD") && !atoi(getenv("AF3_GT_FOLD")));
  static const bool haccOnF16 = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));
  static const int gt3F16EnvAll = getenv("AF3_GT3_F16") ? atoi(getenv("AF3_GT3_F16")) : -1;
  const FuseTrans& ft = FUSE_TRANS;
  if (!colO8On || !o8On || fp8TriHopper() || !enabled || !gtOptEnv || !pkOn || !gtWpackEnv || !gtFoldEnv || !GT_ALU ||
      !haccOnF16 || !goutTrans3F16AbOn() || gt3F16EnvAll == 0) return false;
  if (ft.relu || ft.b1 || ft.b2 || fl90::GATE_OUT.qb) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));
  const int erQ = rem <= 16 ? 4 : 2;
  static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
  const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
  const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
  const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
  static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
  const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
  const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                     (edgeOverUnfused && fWaves * 100 > tWaves * 110));
  if (!useEdge && fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
  const int gt3F16Min = gt3Always(sms) ? gt3AlwaysMin(sms) : (sms > 114) ? (lfmath::allowApprox2() ? 2400 : 3000) : 4500;
  const bool gt3F16ShortEdge = (sms > 114) && (n <= 250) && lfmath::allowApprox2();
  if (useEdge) {
    const int er = (rem <= 16 || e48) ? 4 : 2;
    const int tiles = n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + er - 1) / er);
    return (gt3F16EnvAll > 0) || (tiles >= gt3F16Min) || gt3F16ShortEdge;
  }
  return (gt3F16EnvAll > 0) || (n * tilesRow >= gt3F16Min);
}
// (K2's weight ring: 28 chunks of [128 rows][64]. Chunks 0 / 1 = the column gate's folded weight, k halves; 2 / 3 = the column output projection,
//  k halves; then the transition's 24 chunks as getF16Ring(2) packs them.)
__global__ void packBothRingK(const half* wgC, const half* woC, const half* ring24, half* d) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)28 * 128 * 64) return;
  const int c = (int)(i / (128 * 64)), r = (int)(i / 64 % 128), k = (int)(i % 64);
  d[i] = c < 2 ? wgC[r * 128 + c * 64 + k] : c < 4 ? woC[r * 128 + (c - 2) * 64 + k] : ring24[i - (size_t)4 * 128 * 64];
}
inline bool runGateTrans(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  if (!enabled) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rowCount = (int)(rows / n), rem = n & 63, bodyTilesRow = n / 64;
  const int tilesRow = (n + 63) / 64;
  if (q0 == 0) {
    const size_t chunkR = rows / n, remR = (size_t)n % chunkR;
    if (remR != 0 && (remR < 64 || remR * (size_t)n < (size_t)h90Min() * h90Min())) return false;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));   // (claude: 2 x 32 edge tiles for 17..32-column tails)
    const int erQ = rem <= 16 ? 4 : 2;
    static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;   // (claude + ChatGPT #172: 33..48-column tails as 3 x (4 x 16); auto n >= 512 or 3-WG+2-WG wave-saving n >= 480)
    const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
    const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
    const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
    // (on a tie in waves at n >= 256 the edge form still wins: fewer tiles a block - 1110 against 1305 at 261 - so fewer weight
    // passes, fewer blocks in the last wave, and split W2; at smaller n such as 196 the tie regresses +0.8 ms on both SXM & GH200)
    // (claude, after Fable's 257 hole and ChatGPT's count: where the waves count sends the 2-D form to the unfused path - 129,
    // 257-259, 385-389 tokens - the edge form is taken instead: the unfused path is two kernels and a pair round trip, which
    // its waves do not count; 257-259 8-bit trunk 214.3 -> 197.4 ms on a GH200. AF3_GT_EDGE_UNF=0: the count alone)
    static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
    const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
    const bool noEdgeOk = (fWaves * 100 <= tWaves * 110) || gtNeverSplit();
    const bool wantTin = FUSE_TIN8.want && !FUSE_TIN8.done && tr && rows == (size_t)n * n && FUSE_TIN8.L == n && !fl90::GATE_OUT.qb && !ob &&
                         (FUSE_TIN8.is16 ? (canFuseTin16(n) && noEdgeOk) : canFuseTin8(n));
    const bool useEdge = (!wantTin || (!FUSE_TIN8.is16 && gtTinEdgeOn(n))) && edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
    if (!useEdge && fWaves * 100 > tWaves * 110 && !gtNeverSplit()) return false;
    FUSE_TRANS.active = true;
    FUSE_TRANS.useEdge = useEdge;
  } else if (!FUSE_TRANS.active) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  const FuseTrans& ft = FUSE_TRANS;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  const bool e8Model = !hasW("trunk.embedder.helicoContact");      // (Helico carries its contact table; asked each call - a server may change models)
  // (E8_HOLD holds the transition's operands only: the gate and output projection's e4m3 form - goutE8On - is not held)
  bool e8 = e8On && !E8_HOLD && e8Model && !ft.relu && !ft.b1 && !ft.b2;
  // Finalize e8 before gtWpack/gtFold so a capture-miss fallback to f16 builds matching f16 ring descriptors.
  TransW8 w8 = e8 ? getTransW8(ft.W1, ft.W2) : TransW8{};
  if (e8 && !w8.w1) e8 = false;
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool gtWpackEnv = !(getenv("AF3_GT_WPACK") && !atoi(getenv("AF3_GT_WPACK")));
  static const bool gtFoldEnv = !(getenv("AF3_GT_FOLD") && !atoi(getenv("AF3_GT_FOLD")));
  const bool gtOpt = gtOptEnv && !ft.relu && !go.qb && !ob && pkOn;
  const bool gtWpack = gtOpt && !e8 && gtWpackEnv;
  const bool gtFold = GT_ALU && gtWpack && gtFoldEnv;
  static LF_TLS std::map<std::tuple<const half*, const half*, const float*, const float*, int, int>, half*> f16RingMade;
  static LF_TLS bool f16RingHook = false;
  static LF_TLS cudaStream_t f16RingSide = nullptr;
  if (!f16RingHook) { FORGET_HOOKS.push_back([] { for (auto& kv : f16RingMade) CK(cudaFreeAsync(kv.second, STREAM)); f16RingMade.clear(); }); f16RingHook = true; }
  auto getF16Ring = [&](int mode) -> half* {
    const int rnd = wRound16(16);   // (in the key)
    auto key = std::make_tuple(ft.W1, ft.W2, mode > 0 ? ft.gmT : nullptr, mode > 0 ? ft.btT : nullptr, mode, rnd);
    half*& d = f16RingMade[key];
    if (!d) {
      CK(cudaMalloc(&d, (size_t)24 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      auto launchPack = [&](cudaStream_t st) {
        if (mode == 2)      packF16RingFoldAbK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d);
        else if (mode == 1) packF16RingFoldK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d);
        else                packF16RingK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(ft.W1, ft.W2, d);
        if (rnd) wRoundInPlaceK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(d, (size_t)24 * 128 * 64, rnd);
      };
      if (cap == cudaStreamCaptureStatusNone) {
        packMark();
        launchPack(STREAM);
      } else {
        if (!f16RingSide) CK(cudaStreamCreate(&f16RingSide));
        launchPack(f16RingSide);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    return d;
  };
  static LF_TLS std::map<std::tuple<const half*, const half*, const half*>, half*> bothRingMade;
  static LF_TLS bool bothRingHook = false;
  if (!bothRingHook) { FORGET_HOOKS.push_back([] { for (auto& kv : bothRingMade) CK(cudaFreeAsync(kv.second, STREAM)); bothRingMade.clear(); }); bothRingHook = true; }
  auto getBothRing = [&](const half* wgC, const half* woC, const half* ring24) -> half* {
    half*& d = bothRingMade[std::make_tuple(wgC, woC, ring24)];
    if (!d) {
      CK(cudaMalloc(&d, (size_t)28 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      if (cap == cudaStreamCaptureStatusNone) {
        packMark();
        packBothRingK<<<(28 * 128 * 64 + 255) / 256, 256, 0, STREAM>>>(wgC, woC, ring24, d);
      } else {
        if (!f16RingSide) CK(cudaStreamCreate(&f16RingSide));
        packBothRingK<<<(28 * 128 * 64 + 255) / 256, 256, 0, f16RingSide>>>(wgC, woC, ring24, d);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    return d;
  };
  static const bool haccOnF16 = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));
  static const int gt3F16EnvAll = getenv("AF3_GT3_F16") ? atoi(getenv("AF3_GT3_F16")) : -1;
  const int gt3F16Min = gt3Always(sms) ? gt3AlwaysMin(sms) : (sms > 114) ? (lfmath::allowApprox2() ? 2400 : 3000) : 4500;
  const bool gt3F16ShortEdge = (sms > 114) && (n <= 250) && lfmath::allowApprox2();
  auto fillBase = [&](ParamsT& p, int tRow, int nTiles, bool edgePath = false) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                       { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (gtWpack) {
      const bool abMode = gtFold && haccOnF16 && goutTrans3F16AbOn()
          && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && ((nTiles >= gt3F16Min) || (edgePath && gt3F16ShortEdge))));
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(abMode ? 2 : (gtFold ? 1 : 0)), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (!e8) {
      const int n1 = ft.relu ? tr90::I : 2 * tr90::I;
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W1, C, n1, wRound16(16)), { (uint64_t)C, (uint64_t)n1, 1 },
                        { (uint64_t)C * 2, (uint64_t)n1 * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W2, tr90::I, C, wRound16(16)), { (uint64_t)tr90::I, (uint64_t)C, 1 },
                        { (uint64_t)tr90::I * 2, (uint64_t)C * tr90::I * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.ob = ob; p.qb = go.qb; p.gmG = go.gamma; p.btG = go.beta;
    p.gmT = ft.gmT; p.btT = ft.btT; p.b1 = ft.b1; p.b2 = ft.b2;
    p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = tRow; p.tiles = nTiles; p.pairs = (nTiles + 1) / 2; p.eps = 1e-5f; p.tr = tr; { static const bool bfs = !(getenv("AF3_GT3_BFSTATS") && !atoi(getenv("AF3_GT3_BFSTATS"))); p.bfStats = bfs && fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD ? 1 : 0; }   // (#433: read by goutTrans3K only)
    p.pk = pkOn;
    static const bool haccOn = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));   // (default on: minor approximations are fine on the fast path; --exact is the f32 one)
    p.hacc = haccOn;
    static const bool prePairOn = !(getenv("AF3_PRE_PAIR") && !atoi(getenv("AF3_PRE_PAIR")));
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.pOutFrac = goutPairOutFrac();
    p.pvOvf = fl90::pvOvfPtr();
  };
  // The SwiGLU transition's products on e4m3 (goutTrans90K's E8) wherever the card's 8-bit forms are on; AF3_GT_E8=0 for
  // the f16 products, --no-fp8 as ever. 278 -> 221 us a call at 522 tokens; whole fold -1.1 to -2.7% on Boltz-2, AlphaFold 3,
  // OpenBind-0 and RoseTTAFold3; seed-spread against main passes at 261 / 522 (/ 783) tokens, ligand bonds level
  // (dev/af3.md, 2026-12-13)
  // (not Helico: its structures stay inside the spread but its mean pLDDT falls 2.5 on every
  // seed, 87.91 -> 85.40 over twelve on 6MRR without an alignment, where AlphaFold 3 loses 0.29)
  auto fillE8 = [&](ParamsT& p) {
    if (!e8) return;
    const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
    p.m1e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m1p = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1p, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2, { 128, (uint64_t)(NH / 2) * C, 1 }, { 128, (uint64_t)(NH / 2) * C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv1 = 1.f / (16.f * w8.s1); p.inv2 = 1.f / (4.f * w8.s2);
  };
  if (ft.useEdge) {
    ParamsTE p{};
    static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
    const bool e48 = (e48Env > 0 || (e48Env < 0 && gtE48Auto(n, sms))) && rem > 32 && rem <= 48;
    const int er = (rem <= 16 || e48) ? 4 : 2, ew = 64 / er;
    const int bodyTiles = rowCount * bodyTilesRow, edgeTiles = e48 ? 3 * ((rowCount + 3) / 4) : (rowCount + er - 1) / er;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles, true);
    fillE8(p);
    p.bodyTiles = bodyTiles;
    p.er = er;
    p.esub = e48 ? 3 : 1;
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          tr ? std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)(p.a0 + rowCount), (uint64_t)n }
                             : std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)n, (uint64_t)(p.a0 + rowCount) },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          tr ? std::array<uint32_t, 3>{ 64, 1, (uint32_t)ew } : std::array<uint32_t, 3>{ 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    auto launchE = [&](auto kern, bool& attr) {
      if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K<edge>"); attr = true; }
      trunkPdlLaunchMask<5>(trunkPdlMask(e8, n), kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
    };
    static LF_TLS bool attrSE = false, attrRE = false, attrE8E = false, attrE8EO = false, attrSEO = false, attrSEW = false, attrSEWF = false;
    if (e8 && gtOpt && gt3Use(p.tiles, sms, true, er == 4 && !e48)) {
      static LF_TLS bool attr3E = false;
      if (!attr3E) {
        smemAttrNamed(goutTrans3K<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>");
        smemAttrNamed((goutTrans3K<ParamsTE, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB_E8");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, false, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W2R");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H_W2R");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H_W2R_HA");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H_W2R_HA_PN");
        attr3E = true;
      }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      bool goE8 = false;
      std::pair<const uint8_t*, float> wg8{ nullptr, 1.f };
      if (gt3Ab() && goutE8On()) {
        auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
        wg8 = packGoE8(ROWCOL.have ? gtGateFold(go.Wq, go.gamma, go.beta) : (ptc::kMajor(go.Wq, C, gin90::NQ) + (size_t)384 * C));
        if (wo8.first && wg8.first) {
          p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / (4.f * wg8.second);
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
          if (go.out8) {
            p.x8 = 1;
            p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                                  { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                                  { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
            fl90::GATE_OUT.out8 = false;
          }
        }
      }
      static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
      if (goE8 && goutTrans3W1hOn() && p.inv1 >= 1.f / (16.f * 512.f)) {
        fl90::PV_HACC_USED = true;
        if (w2Res) {
          p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
          if (goutTrans3HaccAllOn() && p.e8hg >= 1.f / 2048.f && p.e8io >= 1.f / 512.f && p.inv2 >= 1.f / 512.f
              && (4.f / AF3_GT3_GSC) * p.e8hg <= 16384.f && (8.f / AF3_GT3_TSC) * p.inv1 <= 16384.f)   // (#1176: the two enlarged f16 constants stay finite)
            {
            // (W2 at a quarter of its scale, the hidden values 4x larger: they stay above e4m3's subnormals and under its 448)
            auto q = p; q.inv2 = 4.f * p.inv2;
            q.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2q, { 128, (uint64_t)(tr90::I / tr90::BH / 2) * gout90::C, 1 }, { 128, (uint64_t)(tr90::I / tr90::BH / 2) * gout90::C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            if (ROWCOL.have) {
              if (!q.x8 || !tr || q0 != 0 || rows != (size_t)n * n) { fprintf(stderr, "goutTrans3: 8a2 row+col cannot launch here (edge n=%d x8=%d)\n", n, (int)q.x8); lfExit(1); }
              auto woR8 = packGoE8(ptc::kMajor(ROWCOL.Wout, C, C));
              auto wgR8 = packGoE8(gtGateFold(ROWCOL.Wq, ROWCOL.gamma, ROWCOL.beta));
              const auto wgC8 = wg8;
              if (!woR8.first || !wgR8.first || !wgC8.first) { fprintf(stderr, "goutTrans3: 8a2 row+col packGoE8 failed (edge n=%d)\n", n); lfExit(1); }
              const float e8hgC = q.e8hg;
              const float e8hgR = 0.5f / (4.f * wgR8.second), e8ioR = 1.f / (2.f * woR8.second);
              const CUtensorMap mwgColF = q.mwg;
              const CUtensorMap mwRowF  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, woR8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              const CUtensorMap mwgRowF = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wgR8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              const bool pdl = (trunkPdlMask(true, n) & (1 << 5)) && pdlNow();
              if (gtTinEdgeOn(n) && FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8 &&
                  lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
                if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
                rowcol8_90::ParamsGT3TinB8 pt{};
                pt.mw = q.mw; pt.mwg = mwgColF; pt.m1p = q.m1p; pt.m2e = q.m2e;
                pt.mwRow = mwRowF; pt.mwgRow = mwgRowF;
                pt.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mx     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.m2     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.m2Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
                const int Lp = FUSE_TIN8.Lp;
                const uint64_t plane = (uint64_t)Lp * Lp;
                pt.mwtin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 }, { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.ma     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
                pt.mb     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
                pt.maEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C }, { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
                pt.mbEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C }, { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
                pt.gmT = q.gmT; pt.btT = q.btT; pt.mask = FUSE_TIN8.mask; pt.multSqrt = TOMA_MULT_SQRT; pt.i8A = FUSE_TIN8.i8A; pt.i8B = FUSE_TIN8.i8B;
                pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhStride = FUSE_TIN8.lnhStride; pt.lnhHalf = FUSE_TIN8.lnhHalf;
                pt.pvOvf = fl90::pvOvfPtr(); pt.xProp = q.xProp; pt.pOutProp = goutL2Prop(1);
                pt.n = q.n; pt.a0 = q.a0; pt.tilesRow = q.tilesRow; pt.tiles = q.tiles; pt.pairs = q.pairs; pt.narrow = q.narrow;
                pt.bodyTiles = q.bodyTiles; pt.er = q.er; pt.esub = q.esub; pt.Lp = Lp; pt.i8t = i8TrimMode();
                pt.eps = q.eps; pt.inv1 = q.inv1; pt.inv2 = q.inv2;
                pt.e8hgCol = e8hgC; pt.e8ioCol = q.e8io; pt.e8hgRow = e8hgR; pt.e8ioRow = e8ioR; pt.prePair = q.prePair != 0;
                const bool useI8 = pt.i8A != nullptr && pt.i8B != nullptr;
                const int layout = fl90::orbitJoin(n);
                if (layout) {
                  if (pt.a0 != 0 || pt.multSqrt || n % 4 || ew % 4 || er * ew != 64) std::abort();
                  auto wide = [&, N = (uint64_t)n](const void* ptr, uint32_t pos4, uint32_t rowsBox) {
                    return tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, {128,N/4,N,4},
                                      {128,32*N,32*N*N}, {128,pos4,rowsBox,4}, CU_TENSOR_MAP_SWIZZLE_128B);
                  };
                  pt.m2 = wide(ROWCOL.rowO, 16, 1);
                  pt.m2Edge = wide(ROWCOL.rowO, (uint32_t)ew / 4, (uint32_t)er);
                  if (layout == 11) { pt.mx = wide(gathered, 16, 1); pt.mxEdge = wide(gathered, (uint32_t)ew / 4, (uint32_t)er); }
                }
                rowcol8_90::launch_goutTrans3TinE8KBoth(pt, useI8, true, sms, STREAM, pdl, layout);
                FUSE_TIN8.done = true; FUSE_TIN8.i8Ran = useI8; FUSE_TIN8.i8Able = true; FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
              } else {
                rowcol8_90::ParamsGT3B8 pb{};
                pb.mx = q.mx; pb.mp = q.mp; pb.mw = q.mw; pb.mwg = mwgColF; pb.m1p = q.m1p; pb.m2e = q.m2e;
                pb.mwRow = mwRowF; pb.mwgRow = mwgRowF; pb.mxEdge = q.mxEdge; pb.mpEdge = q.mpEdge;
                pb.m2     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pb.m2Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
                pb.gmT = q.gmT; pb.btT = q.btT; pb.pvOvf = fl90::pvOvfPtr();
                pb.xProp = q.xProp; pb.pOutProp = q.pOutProp; pb.pOutFrac = q.pOutFrac;
                pb.n = q.n; pb.a0 = q.a0; pb.tilesRow = q.tilesRow; pb.tiles = q.tiles; pb.pairs = q.pairs; pb.narrow = q.narrow;
                pb.bodyTiles = q.bodyTiles; pb.er = q.er; pb.esub = q.esub;
                pb.eps = q.eps; pb.inv1 = q.inv1; pb.inv2 = q.inv2;
                pb.e8hgCol = e8hgC; pb.e8ioCol = q.e8io; pb.e8hgRow = e8hgR; pb.e8ioRow = e8ioR; pb.prePair = q.prePair != 0;
                const int layout = fl90::orbitJoin(n);
                if ((layout || rowcol8_90::gtNatOn()) && tr && q0 == 0 && rows == (size_t)n * n) {
                  pb.nat = true;
                  pb.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.m2Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
                }
                if (layout) {
                  if (!pb.nat || pb.a0 != 0 || (n % 4) != 0 || (ew % 4) != 0 || er * ew != 64) std::abort();
                  auto wide = [N = (uint64_t)n](const void* ptr, uint32_t bx1, uint32_t bx2) {
                    return tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, {128, N / 4, N, 4},
                                      {128, 32 * N, 32 * N * N}, {128, bx1, bx2, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
                  };
                  pb.m2     = wide(ROWCOL.rowO, 16u, 1u);
                  pb.m2Edge = wide(ROWCOL.rowO, (uint32_t)(ew / 4), (uint32_t)er);
                  if (layout == 11) {
                    pb.mx     = wide(gathered, 16u, 1u);
                    pb.mxEdge = wide(gathered, (uint32_t)(ew / 4), (uint32_t)er);
                  }
                }
                rowcol8_90::launch_goutTrans3K8Both(pb, true, sms, STREAM, pdl, layout);
              }
              ROWCOL = {};
            } else if (gtTinEdgeOn(n) && FUSE_TIN8.want && !FUSE_TIN8.done && tr && q0 == 0 && rows == (size_t)n * n &&
                FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8 &&
                lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
              static LF_TLS bool attrTinE = false;
              if (!attrTinE) {
                smemAttrNamed((goutTrans3TinE8K<false, true, ParamsTTin8E>),       (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8,P4OV,edge>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8E>),       (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,edge>");
                smemAttrNamed((goutTrans3TinE8K<false, true, ParamsTTin8E, true>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8,P4OV,edge,PN>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8E, true>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,edge,PN>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8E, true, 2>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,edge,PN,T2>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8E, true, 3>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,edge,PN,T3>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8E, true, 4>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,edge,PN,T4>");
                attrTinE = true;
              }
              if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
              ParamsTTin8E pt{};
              static_cast<ParamsT&>(pt) = static_cast<const ParamsT&>(q);
              pt.bodyTiles = q.bodyTiles; pt.er = q.er; pt.esub = q.esub;
              pt.pOutProp = goutL2Prop(1);
              pt.tr = false;
              pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                 { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              pt.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                     { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
              if (pt.x8) {
                pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                   { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                       { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
              } else {
                pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                   { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                       { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
              }
              const int Lp = FUSE_TIN8.Lp;
              const uint64_t plane = (uint64_t)Lp * Lp;
              pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                                    { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
              pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
              pt.maEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                                     { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              pt.mbEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                                     { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              pt.mask = FUSE_TIN8.mask; pt.multSqrt = TOMA_MULT_SQRT; pt.i8A = FUSE_TIN8.i8A; pt.i8B = FUSE_TIN8.i8B;
              pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhStride = FUSE_TIN8.lnhStride; pt.lnhHalf = FUSE_TIN8.lnhHalf;
              pt.Lp = Lp;
              pt.pvOvf = fl90::pvOvfPtr();
              const bool useI8 = pt.i8A != nullptr && pt.i8B != nullptr;
              if (gt3TinPnorm()) {
                pt.bfStats = 0;
                if (useI8) {
                  const int i8t = i8TrimMode();
                  if      (i8t == 4) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8E, true, 4>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                  else if (i8t == 3) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8E, true, 3>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                  else if (i8t == 2) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8E, true, 2>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                  else               trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8E, true>),    dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                }
                else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, true, ParamsTTin8E, true>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
              } else {
                if (useI8) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true,  true, ParamsTTin8E>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, true, ParamsTTin8E>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
              }
              FUSE_TIN8.done = true;
              FUSE_TIN8.i8Ran = useI8;
              FUSE_TIN8.i8Able = true;
              FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
            } else {
              if (gt3Pnorm(n)) { q.bfStats = 0; trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, q); }   // (PNORM: f32 row moments)
              else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, q);
            }
          }
          else
            trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
        }
        else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      } else if (goE8) {
        if (w2Res) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
        else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      }
      else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), gt3Ab() ? goutTrans3K<ParamsTE, true> : goutTrans3K<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else if (e8) {
      if (gtOpt) launchE(goutTrans90K<false, ParamsTE, true, true, false>, attrE8EO);
      else       launchE(goutTrans90K<false, ParamsTE, true, false, false>, attrE8E);
    } else if (ft.relu) {
      launchE(goutTrans90K<true, ParamsTE>, attrRE);
    } else if (gtFold) {
      const bool useGt3F16 = p.hacc && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && ((p.tiles >= gt3F16Min) || gt3F16ShortEdge)));
      if (useGt3F16) {
        static LF_TLS bool attr3FE = false, attr3FEAb = false;
        p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
        if (goutTrans3F16AbOn()) {
          p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(2), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::PV_HACC_USED = true;
          p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
          const bool x8On = go.out8;
          if (x8On) {
            p.x8 = 1;
            p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                                  { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                                  { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
            fl90::GATE_OUT.out8 = false;
          }
          if (ROWCOL.have) {
            // (fable #1237 K2: the row attention's output joins the column's here; row weights resident, column weights in the ring)
            if (!x8On || !gt3GateFold(n) || !tr || q0 != 0 || rows != (size_t)n * n) { fprintf(stderr, "goutTrans3: the row + column form cannot launch here (n=%d)\n", n); lfExit(1); }
            const half* wgCol = gtGateFold(go.Wq, go.gamma, go.beta);
            const half* woCol = ptc::kMajor(Wout, C, C, wRound16(16));
            p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getBothRing(wgCol, woCol, getF16Ring(2)), { 64, 3584, 1 }, { 128, 458752 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gtGateFold(ROWCOL.Wq, ROWCOL.gamma, ROWCOL.beta), { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ROWCOL.Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.m1e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
            static LF_TLS bool attrBoth = false;
            if (!attrBoth) {
              smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF,LNTR,O8,BOTH>");
              smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, false, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF,O8,BOTH>");
              attrBoth = true;
            }
            if (lnTrim16On(n)) trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            else trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, false, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            ROWCOL = {};
          } else if (gt3GateFold(n)) {
            p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gtGateFold(go.Wq, go.gamma, go.beta), { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            if (lnTrim16On(n)) {
              if (x8On) {
                static LF_TLS bool attrGfLO8 = false;
                if (!attrGfLO8) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF,LNTR,O8>"); attrGfLO8 = true; }
                trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
              } else {
                static LF_TLS bool attrGfL = false;
                if (!attrGfL) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF,LNTR>"); attrGfL = true; }
                trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
              }
            } else {
              if (x8On) {
                static LF_TLS bool attrGfO8 = false;
                if (!attrGfO8) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF,O8>"); attrGfO8 = true; }
                trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
              } else {
                static LF_TLS bool attrGf = false;
                if (!attrGf) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsTE,GF>"); attrGf = true; }
                trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
              }
            }
          } else {
            if (x8On) {
              static LF_TLS bool attr3FEAbO8 = false;
              if (!attr3FEAbO8) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, false, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128,O8>"); attr3FEAbO8 = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, false, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            } else {
              if (!attr3FEAb) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128>"); attr3FEAb = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsTE, true, true, false, true>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            }
          }
        } else {
          if (!attr3FE) { smemAttrNamed((goutTrans3F16K<ParamsTE, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,F32,PP>"); attr3FE = true; }
          trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsTE, false, true, false, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
        }
      } else {
        launchE(goutTrans90K<false, ParamsTE, false, true, true, true>, attrSEWF);
      }
    } else if (gtWpack) {
      launchE(goutTrans90K<false, ParamsTE, false, true, true>, attrSEW);
    } else if (gtOpt) {
      launchE(goutTrans90K<false, ParamsTE, false, true, false>, attrSEO);
    } else {
      launchE(goutTrans90K<false, ParamsTE>, attrSE);
    }
    FUSE_TRANS.doneRows += rows;
    return true;
  }
  ParamsT p{};
  fillBase(p, tilesRow, rowCount * tilesRow);
  fillE8(p);
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K"); attr = true; }
    trunkPdlLaunchMask<5>(trunkPdlMask(e8, n), kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
  };
  static LF_TLS bool attrS = false, attrR = false, attrE8 = false, attrE8O = false, attrSO = false, attrSW = false, attrSWF = false;
  if (e8 && gtOpt && gt3Use(p.tiles, sms)) {
    static LF_TLS bool attr3 = false;
    if (!attr3) {
      smemAttrNamed(goutTrans3K<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3K");
      smemAttrNamed((goutTrans3K<ParamsT, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB");
      smemAttrNamed((goutTrans3K<ParamsT, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB_E8");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB_E8_W1H");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, false, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W2R");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W1H_W2R");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W1H_W2R_HA");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true, true, true, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W1H_W2R_HA_PN");
      attr3 = true;
    }
    p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    bool goE8 = false;
    std::pair<const uint8_t*, float> wg8{ nullptr, 1.f };
    if (gt3Ab() && goutE8On()) {
      auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
      wg8 = packGoE8(ROWCOL.have ? gtGateFold(go.Wq, go.gamma, go.beta) : (ptc::kMajor(go.Wq, C, gin90::NQ) + (size_t)384 * C));
      if (wo8.first && wg8.first) {
        p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.e8hg = 0.5f / (4.f * wg8.second);
        p.e8io = 1.f / (2.f * wo8.second);
        goE8 = true;
        if (go.out8) {
          p.x8 = 1;
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::GATE_OUT.out8 = false;
        }
      }
    }
    static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
    if (goE8 && goutTrans3W1hOn() && p.inv1 >= 1.f / (16.f * 512.f)) {
      fl90::PV_HACC_USED = true;
      if (w2Res) {
        p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
        if (goutTrans3HaccAllOn() && p.e8hg >= 1.f / 2048.f && p.e8io >= 1.f / 512.f && p.inv2 >= 1.f / 512.f
              && (4.f / AF3_GT3_GSC) * p.e8hg <= 16384.f && (8.f / AF3_GT3_TSC) * p.inv1 <= 16384.f)   // (#1176: the two enlarged f16 constants stay finite)
          {
            // (W2 at a quarter of its scale, the hidden values 4x larger: they stay above e4m3's subnormals and under its 448)
            auto q = p; q.inv2 = 4.f * p.inv2;
            q.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2q, { 128, (uint64_t)(tr90::I / tr90::BH / 2) * gout90::C, 1 }, { 128, (uint64_t)(tr90::I / tr90::BH / 2) * gout90::C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            if (ROWCOL.have) {
              if (!q.x8 || !tr || q0 != 0 || rows != (size_t)n * n) { fprintf(stderr, "goutTrans3: 8a2 row+col cannot launch here (n=%d x8=%d)\n", n, (int)q.x8); lfExit(1); }
              auto woR8 = packGoE8(ptc::kMajor(ROWCOL.Wout, C, C));
              auto wgR8 = packGoE8(gtGateFold(ROWCOL.Wq, ROWCOL.gamma, ROWCOL.beta));
              const auto wgC8 = wg8;
              if (!woR8.first || !wgR8.first || !wgC8.first) { fprintf(stderr, "goutTrans3: 8a2 row+col packGoE8 failed (n=%d)\n", n); lfExit(1); }
              const float e8hgC = q.e8hg;
              const float e8hgR = 0.5f / (4.f * wgR8.second), e8ioR = 1.f / (2.f * woR8.second);
              const CUtensorMap mwgColF = q.mwg;
              const CUtensorMap mwRowF  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, woR8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              const CUtensorMap mwgRowF = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wgR8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              const bool pdl = (trunkPdlMask(true, n) & (1 << 5)) && pdlNow();
              if (FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8 &&
                  lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
                if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
                rowcol8_90::ParamsGT3TinB8 pt{};
                pt.mw = q.mw; pt.mwg = mwgColF; pt.m1p = q.m1p; pt.m2e = q.m2e;
                pt.mwRow = mwRowF; pt.mwgRow = mwgRowF;
                pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                const int Lp = FUSE_TIN8.Lp;
                const uint64_t plane = (uint64_t)Lp * Lp;
                pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 }, { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pt.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
                pt.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
                pt.gmT = q.gmT; pt.btT = q.btT; pt.mask = FUSE_TIN8.mask; pt.multSqrt = TOMA_MULT_SQRT; pt.i8A = FUSE_TIN8.i8A; pt.i8B = FUSE_TIN8.i8B;
                pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhStride = FUSE_TIN8.lnhStride; pt.lnhHalf = FUSE_TIN8.lnhHalf;
                pt.pvOvf = fl90::pvOvfPtr(); pt.xProp = q.xProp; pt.pOutProp = goutL2Prop(1);
                pt.n = q.n; pt.a0 = q.a0; pt.tilesRow = q.tilesRow; pt.tiles = q.tiles; pt.pairs = q.pairs; pt.narrow = q.narrow;
                pt.Lp = Lp; pt.i8t = i8TrimMode();
                pt.eps = q.eps; pt.inv1 = q.inv1; pt.inv2 = q.inv2;
                pt.e8hgCol = e8hgC; pt.e8ioCol = q.e8io; pt.e8hgRow = e8hgR; pt.e8ioRow = e8ioR; pt.prePair = q.prePair != 0;
                const bool useI8 = pt.i8A != nullptr && pt.i8B != nullptr;
                const int layout = fl90::orbitJoin(n);
                if (layout) {
                  if (pt.a0 != 0 || pt.multSqrt) std::abort();
                  auto wide = [N = (uint64_t)n](const void* ptr) {
                    return tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, {128,N/4,N,4},
                                      {128,32*N,32*N*N}, {128,16,1,4}, CU_TENSOR_MAP_SWIZZLE_128B);
                  };
                  pt.m2 = wide(ROWCOL.rowO);
                  if (layout == 11) pt.mx = wide(gathered);
                }
                rowcol8_90::launch_goutTrans3TinE8KBoth(pt, useI8, false, sms, STREAM, pdl, layout);
                FUSE_TIN8.done = true; FUSE_TIN8.i8Ran = useI8; FUSE_TIN8.i8Able = true; FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
              } else {
                rowcol8_90::ParamsGT3B8 pb{};
                pb.mx = q.mx; pb.mp = q.mp; pb.mw = q.mw; pb.mwg = mwgColF; pb.m1p = q.m1p; pb.m2e = q.m2e;
                pb.mwRow = mwRowF; pb.mwgRow = mwgRowF;
                pb.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                pb.gmT = q.gmT; pb.btT = q.btT; pb.pvOvf = fl90::pvOvfPtr();
                pb.xProp = q.xProp; pb.pOutProp = q.pOutProp; pb.pOutFrac = q.pOutFrac;
                pb.n = q.n; pb.a0 = q.a0; pb.tilesRow = q.tilesRow; pb.tiles = q.tiles; pb.pairs = q.pairs; pb.narrow = q.narrow;
                pb.eps = q.eps; pb.inv1 = q.inv1; pb.inv2 = q.inv2;
                pb.e8hgCol = e8hgC; pb.e8ioCol = q.e8io; pb.e8hgRow = e8hgR; pb.e8ioRow = e8ioR; pb.prePair = q.prePair != 0;
                const int layout = fl90::orbitJoin(n);
                if ((layout || rowcol8_90::gtNatOn()) && tr && q0 == 0 && rows == (size_t)n * n) {
                  pb.nat = true;
                  pb.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
                  pb.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
                }
                if (layout) {
                  if (!pb.nat || pb.a0 != 0 || (n % 4) != 0) std::abort();
                  auto wide = [N = (uint64_t)n](const void* ptr) {
                    return tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, {128, N / 4, N, 4},
                                      {128, 32 * N, 32 * N * N}, {128, 16, 1, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
                  };
                  pb.m2 = wide(ROWCOL.rowO);
                  if (layout == 11) pb.mx = wide(gathered);
                }
                rowcol8_90::launch_goutTrans3K8Both(pb, false, sms, STREAM, pdl, layout);
              }
              ROWCOL = {};
            } else if (FUSE_TIN8.want && !FUSE_TIN8.done && tr && q0 == 0 && rows == (size_t)n * n &&
                FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8 &&
                lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
              static LF_TLS bool attrTin = false;
              if (!attrTin) {
                smemAttrNamed((goutTrans3TinE8K<false, false>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8>");
                smemAttrNamed((goutTrans3TinE8K<true,  false>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8>");
                smemAttrNamed((goutTrans3TinE8K<false, true>),  (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8,P4OV>");
                smemAttrNamed((goutTrans3TinE8K<true,  true>),  (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV>");
                smemAttrNamed((goutTrans3TinE8K<false, true, ParamsTTin8, true>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8,P4OV,PN>");
                smemAttrNamed((goutTrans3TinE8K<false, true, ParamsTTin8, true, 0, 1>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<E8,P4OV,PN,TF>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8, true>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN>");
                smemAttrNamed((goutTrans3TinE8K<true, true, ParamsTTin8, true, 0, 1>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,TF>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8, true, 2>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T2>");
                smemAttrNamed((goutTrans3TinE8K<true, true, ParamsTTin8, true, 2, 1>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T2,TF>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8, true, 3>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T3>");
                smemAttrNamed((goutTrans3TinE8K<true, true, ParamsTTin8, true, 3, 1>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T3,TF>");
                smemAttrNamed((goutTrans3TinE8K<true,  true, ParamsTTin8, true, 4>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T4>");
                smemAttrNamed((goutTrans3TinE8K<true, true, ParamsTTin8, true, 4, 1>), (size_t)LayT3W2Tin::SMEM, "gout90::goutTrans3TinE8K<I8,P4OV,PN,T4,TF>");
                attrTin = true;
              }
              if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
              ParamsTTin8 pt{};
              static_cast<ParamsT&>(pt) = q;
              pt.pOutProp = goutL2Prop(1);
              pt.tr = false;
              pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                 { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              if (pt.x8) {
                pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                   { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
              } else {
                pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                   { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
              }
              const int Lp = FUSE_TIN8.Lp;
              const uint64_t plane = (uint64_t)Lp * Lp;
              pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                                    { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
              pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
              pt.mask = FUSE_TIN8.mask; pt.multSqrt = TOMA_MULT_SQRT; pt.i8A = FUSE_TIN8.i8A; pt.i8B = FUSE_TIN8.i8B;
              pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhStride = FUSE_TIN8.lnhStride; pt.lnhHalf = FUSE_TIN8.lnhHalf;
              pt.Lp = Lp;
              pt.pvOvf = fl90::pvOvfPtr();
              const bool useI8 = pt.i8A != nullptr && pt.i8B != nullptr;
              static const bool p4ov = !(getenv("AF3_GT_TIN_P4OV") && !atoi(getenv("AF3_GT_TIN_P4OV")));
              if (p4ov) {
                if (gt3TinPnorm()) {
                  pt.bfStats = 0;
                  if (useI8) {
                    const int i8t = i8TrimMode();
                    if      (i8t == 4) { if (gt3Tf(pt)) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 4, 1>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 4>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); }
                    else if (i8t == 3) { if (gt3Tf(pt)) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 3, 1>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 3>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); }
                    else if (i8t == 2) { if (gt3Tf(pt)) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 2, 1>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 2>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); }
                    else               { if (gt3Tf(pt)) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true, 0, 1>),    dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true, true, ParamsTTin8, true>),    dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); }
                  }
                  else       { if (gt3Tf(pt)) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, true, ParamsTTin8, true, 0, 1>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, true, ParamsTTin8, true>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt); }
                } else {
                  if (useI8) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true,  true>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                  else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, true>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                }
              } else {
                if (useI8) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<true,  false>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
                else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3TinE8K<false, false>), dim3((unsigned)std::min(pt.pairs, sms)), dim3(LayT3W2Tin::NTHR), (size_t)LayT3W2Tin::SMEM, pt);
              }
              FUSE_TIN8.done = true;
              FUSE_TIN8.i8Ran = useI8;
              FUSE_TIN8.i8Able = true;
              FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
            } else {
              if (gt3Pnorm(n)) { q.bfStats = 0; trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, q); }   // (PNORM: f32 row moments)
              else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, q);
            }
          }
        else
          trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
      }
      else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else if (goE8) {
      if (w2Res) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
      else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    }
    else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), gt3Ab() ? goutTrans3K<ParamsT, true> : goutTrans3K<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
  } else if (e8) {
    if (gtOpt) launch(goutTrans90K<false, ParamsT, true, true, false>, attrE8O);
    else       launch(goutTrans90K<false, ParamsT, true, false, false>, attrE8);
  } else if (ft.relu) {
    launch(goutTrans90K<true, ParamsT>, attrR);
  } else if (gtFold) {
    const bool useGt3F16 = p.hacc && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && (p.tiles >= gt3F16Min)));
    if (useGt3F16) {
      static LF_TLS bool attr3F = false, attr3FAb = false;
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      if (goutTrans3F16AbOn()) {
        p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(2), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::PV_HACC_USED = true;
        p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
        const bool x8On = go.out8;
        if (x8On) {
          p.x8 = 1;
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::GATE_OUT.out8 = false;
        }
        const bool gtTin16Ready = FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.is16 && !TOMA_MULT_SQRT && tr && q0 == 0 && rows == (size_t)n * n &&
            FUSE_TIN8.L == n && FUSE_TIN8.win16 && FUSE_TIN8.a16 && FUSE_TIN8.b16 &&
            lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        auto launchTin16 = [&](bool isBoth) {
          static LF_TLS bool attrTin16 = false;
          if (!attrTin16) {
            smemAttrNamed((goutTrans3Tin16K<true,  true,  true>),  (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<LNTR,O8,BOTH>");
            smemAttrNamed((goutTrans3Tin16K<false, true,  true>),  (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<O8,BOTH>");
            smemAttrNamed((goutTrans3Tin16K<true,  true,  false>), (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<LNTR,O8>");
            smemAttrNamed((goutTrans3Tin16K<true,  false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<LNTR>");
            smemAttrNamed((goutTrans3Tin16K<false, true,  false>), (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<O8>");
            smemAttrNamed((goutTrans3Tin16K<false, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<>");
            attrTin16 = true;
          }
          if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
          ParamsTTin16 pt{};
          static_cast<ParamsT&>(pt) = p;
          pt.pOutProp = goutL2Prop(1);
          pt.tr = false;
          pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          if (x8On) {
            pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          } else {
            pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          }
          if (isBoth) {
            // Row-dealt (tr=false): ROWCOL.rowO is [row=i][col=j][C], contiguous along dim1 (j) -> box {128, 64, 1}.
            pt.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          }
          const int Lp = FUSE_TIN8.Lp;
          const uint64_t plane = (uint64_t)Lp * Lp;
          pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN8.win16, { (uint64_t)C, 512, 1 },
                                { (uint64_t)C * 2, (uint64_t)512 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN8.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN8.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.mask = FUSE_TIN8.mask;
          pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhStride = FUSE_TIN8.lnhStride; pt.lnhHalf = FUSE_TIN8.lnhHalf;
          pt.Lp = Lp;
          pt.ptrimBits = pTrim16Bits(n);
          const dim3 g16((unsigned)std::min(pt.pairs, sms));
          const int layout = isBoth ? fl90::orbitJoin(n) : 0;
          if (layout) {
            if (!x8On || pt.a0 != 0 || n % 4) { fprintf(stderr, "goutTrans3Tin16K: head planes cannot be read here (n=%d)\n", n); lfExit(1); }
            auto wide = [N = (uint64_t)n](const void* ptr) {
              return tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, { 128, N / 4, N, 4 }, { 128, 32 * N, 32 * N * N }, { 128, 16, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
            };
            pt.m2 = wide(ROWCOL.rowO);
            if (layout == 11) pt.mx = wide(gathered);
            auto packed = [&](auto lnTag, auto pkTag) {
              constexpr bool LN = decltype(lnTag)::value; constexpr int K = decltype(pkTag)::value;
              static LF_TLS bool attr = false;
              if (!attr) { smemAttrNamed((goutTrans3Tin16K<LN, true, true, K>), (size_t)LayT3::SMEM, "gout90::goutTrans3Tin16K<O8,BOTH,PK>"); attr = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<LN, true, true, K>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
            };
            auto pick = [&](auto lnTag) { if (layout == 11) packed(lnTag, std::integral_constant<int, 11>{}); else packed(lnTag, std::integral_constant<int, 1>{}); };
            if (lnTrim16On(n)) pick(std::true_type{}); else pick(std::false_type{});
          } else if (isBoth) {
            if (lnTrim16On(n)) trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<true,  true, true>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
            else               trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<false, true, true>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
          } else if (lnTrim16On(n)) {
            if (x8On) trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<true,  true,  false>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
            else      trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<true,  false, false>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
          } else {
            if (x8On) trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<false, true,  false>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
            else      trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3Tin16K<false, false, false>), g16, dim3(LayT3::NTHR), (size_t)LayT3::SMEM, pt);
          }
          FUSE_TIN8.done = true;
          FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
        };
        if (ROWCOL.have) {
          // (fable #1237 K2: the row attention's output joins the column's here; row weights resident, column weights in the ring)
          if (!x8On || !gt3GateFold(n) || !tr || q0 != 0 || rows != (size_t)n * n) { fprintf(stderr, "goutTrans3: the row + column form cannot launch here (n=%d)\n", n); lfExit(1); }
          const half* wgCol = gtGateFold(go.Wq, go.gamma, go.beta);
          const half* woCol = ptc::kMajor(Wout, C, C, wRound16(16));
          p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getBothRing(wgCol, woCol, getF16Ring(2)), { 64, 3584, 1 }, { 128, 458752 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gtGateFold(ROWCOL.Wq, ROWCOL.gamma, ROWCOL.beta), { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ROWCOL.Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          if (gtTin16Ready) {
            launchTin16(true);
          } else {
            p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL.rowO, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
            static LF_TLS bool attrBoth = false;
            if (!attrBoth) {
              smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF,LNTR,O8,BOTH>");
              smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, false, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF,O8,BOTH>");
              attrBoth = true;
            }
            if (lnTrim16On(n)) trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            else trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, false, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          }
          ROWCOL = {};
        } else if (gt3GateFold(n)) {
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gtGateFold(go.Wq, go.gamma, go.beta), { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          if (gtTin16Ready) {
            launchTin16(false);
          } else if (lnTrim16On(n)) {
            if (x8On) {
              static LF_TLS bool attrGfLO8 = false;
              if (!attrGfLO8) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF,LNTR,O8>"); attrGfLO8 = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            } else {
              static LF_TLS bool attrGfL = false;
              if (!attrGfL) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF,LNTR>"); attrGfL = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            }
          } else {
            if (x8On) {
              static LF_TLS bool attrGfO8 = false;
              if (!attrGfO8) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF,O8>"); attrGfO8 = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            } else {
              static LF_TLS bool attrGf = false;
              if (!attrGf) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<ParamsT,GF>"); attrGf = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            }
          }
        } else {
          if (x8On) {
            static LF_TLS bool attr3FAbO8 = false;
            if (!attr3FAbO8) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, false, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128,O8>"); attr3FAbO8 = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, false, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          } else {
            if (!attr3FAb) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128>"); attr3FAb = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsT, true, true, false, true>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          }
        }
      } else {
        if (!attr3F) { smemAttrNamed((goutTrans3F16K<ParamsT, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<F32,PP>"); attr3F = true; }
        trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsT, false, true, false, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      }
    } else {
      launch(goutTrans90K<false, ParamsT, false, true, true, true>, attrSWF);
    }
  } else if (gtWpack) {
    launch(goutTrans90K<false, ParamsT, false, true, true>, attrSW);
  } else if (gtOpt) {
    launch(goutTrans90K<false, ParamsT, false, true, false>, attrSO);
  } else {
    launch(goutTrans90K<false, ParamsT>, attrS);
  }
  FUSE_TRANS.doneRows += rows;
  return true;
}

#include "goutggin90.cuh"

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, whole grid rows of at least 64 positions, enough of
// them to fill the persistent blocks. (A tile's positions past the row's end are the next row's in `gathered` and outside the pair's
// map: computed, never stored.)
inline bool run(bool pair16, const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || n < 64 || q0 % n || rows % n || rows < (size_t)h90Min() * h90Min()) return false;
  if (fl90::GATE_OUT.att) {            // (the gathered rows came ungated: the gate is made here)
    if (FUSE_TRANS.want && runGateTrans(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    if (FUSE_GIN.want && runGateGin(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    runGate<3, 5>(gathered, Wout, ob, pair, n, q0, rows, tr);
    fl90::GATE_OUT.out = true;
    return true;
  }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gout90K, (size_t)SMEM, "gout90::gout90K"); attr = true; }
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace gout90
