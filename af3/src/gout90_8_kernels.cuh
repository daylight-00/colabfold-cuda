// gout90_8_kernels.cuh - goutTrans90K, goutTrans3K, goutTrans3TinE8K bodies. Included inside namespace gout90.
#pragma once
template <bool RELU, typename PT = ParamsT, bool E8 = false, bool OPT = false, bool WPACK = false, bool FOLD = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = RELU ? 2 : 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  if (tid < gout90::C) {
    // (GT_ALU: E8's x16 into the transition LayerNorm's affine - exact)
    const float t16 = (GT_ALU && E8) ? 16.f : 1.f;
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    if constexpr (!FOLD) { sGmT[tid] = t16 * p.gmT[tid]; sBtT[tid] = t16 * p.btT[tid]; }
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
          bool isEdge = false;
          int ar = 0, b0 = 0;
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); }
            else { ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64; }
          } else {
            ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
          }
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if (lane == 0) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) {
              int ar, b0; edgeAt(p, t - p.bodyTiles, ar, b0);
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(dst + sl * 8192, &p.mxEdge, xFull, 64 * sl, b0, ar, xPol);
              continue;
            }
          }
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          tma3LoadHint(dst, &p.mx, xFull, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0, 0, xPol);
        }
      }
      }
    } else if (warp == 2 && lane == 0) {
      constexpr int NHW = E8 ? NHC / 2 : NHC;              // (E8: two hidden slices a step - 128 wide)
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHW, h = w % PER;
        const uint32_t dst = su(sW) + s * 16384;
        if constexpr (E8) {
          barExpect(wFull + s, 16384);
          if (h < PER - 1) tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
          continue;
        }
        if constexpr (WPACK) {
          barExpect(wFull + s, 16384);
          tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
          continue;
        }
        barExpect(wFull + s, 16384);
        if (h < PER - 1) {
          tma3(dst, &p.m1, wFull + s, 0, h * tr90::I + tr90::BH * j);
          tma3(dst + 8192, &p.m1, wFull + s, 64, h * tr90::I + tr90::BH * j);
        } else {
          tma3(dst, &p.m2, wFull + s, tr90::BH * j, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
  barWait(wRes, 0);
  uint32_t w = 0;
  GT_CLK_DECL;
  for (int it = 0; it < nIter; ++it) {
    GT_CLK_START;
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    bool isEdge = false;
    int ar = 0, b0 = 0;
    if constexpr (EDGE) {
      if (tUse >= p.bodyTiles) { isEdge = true; edgeAt(p, tUse - p.bodyTiles, ar, b0); }
      else { ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64; }
    } else {
      ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64;
    }
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    GT_CLK_MARK(0);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) -> gate = LN(pair) @ Wg
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];
    uint32_t y0[16], y1[16];
    if constexpr (GT_ALU) {
      // (one pass: the sums and the squares together, the normalise as two FMAs)
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT) {
        ldTile128(x0, x1, su(sPw), wiw, lane);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
          const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(zs::lo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(zs::hi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(zs::lo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(zs::hi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    } else {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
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
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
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
#if GT_XE
    // (astra e32a628: the gathered tile read while the gate product runs, and released before the wait - the next tile's TMA
    // starts under the sigmoids)
    barWait(xFull, it & 1);
    uint32_t px[16], py[16];
    if constexpr (OPT) {
      ldTile128(px, py, su(sXw), wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        px[nb] = r0[0]; py[nb] = r0[8 * 128 / 4];
      }
    }
    if constexpr (!OPT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (X was read by plain loads, the slot is refilled by TMA)
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(1);
    // ---- Phase 1b: gate sX into af[8][4], release xEmpty immediately, mmaRS with Wout
#if !GT_XE
    barWait(xFull, it & 1);
#endif
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (GT_ALU) {
      // (the gate in f16x2: a * sigmoid(v) = h + h * tanh(v / 2), h = a / 2)
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t v0, v1;
        if constexpr (OPT && !RELU) {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        } else {
          float2 qh = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          qh.x *= 0.5f; qh.y *= 0.5f;
          v0 = packH(fmaf(0.5f, acc[4 * nb], qh.x), fmaf(0.5f, acc[4 * nb + 1], qh.y));
          v1 = packH(fmaf(0.5f, acc[4 * nb + 2], qh.x), fmaf(0.5f, acc[4 * nb + 3], qh.y));
        }
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 hh = __float2half2_rn(0.5f);
#if GT_XE
        (void)r0;
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&px[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&py[nb]), hh);
#else
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(r0), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4), hh);
#endif
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    } else {
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
#if GT_XE
      (void)r0;
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&px[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&py[nb]));
#else
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
#endif
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
    }
#if !GT_XE
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (X was read by plain loads, the slot is refilled by TMA)
    __syncwarp();
    if (lane == 0) barArrive(xEmpty);
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
#if GT_XE
    if constexpr (OPT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (X was read by plain loads, the slot is refilled by TMA)
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(2);
    // ---- Fused residual into sP + quad-lane LN2 straight into af[8][4] registers (zero sX writes, zero barSync!)
    uint32_t af8[4][4] = {};
    {
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
          q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
          q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
        }
      } else if constexpr (OPT && !E8 && !RELU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
            q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
          }
        }
        stTile128(su(sPw), y0, y1, wiw, lane);
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 b = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          uint32_t* r1 = r0 + 8 * 128 / 4;
          const uint32_t rx0 = *r0, rx1 = *r1;
          const uint32_t v0 = zs::pk(zs::lo(rx0) + (acc[4 * nb] + b.x), zs::hi(rx0) + (acc[4 * nb + 1] + b.y));
          const uint32_t v1 = zs::pk(zs::lo(rx1) + (acc[4 * nb + 2] + b.x), zs::hi(rx1) + (acc[4 * nb + 3] + b.y));
          *r0 = v0; *r1 = v1;
          y0[nb] = v0; y1[nb] = v1;
          s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
            q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
          }
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      if constexpr (GT_ALU) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), n1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          float a0, a1, c0, c1;
          if constexpr (FOLD) {
            a0 = fmaf(zs::lo(y0[nb]), i0, n0); a1 = fmaf(zs::hi(y0[nb]), i0, n0);
            c0 = fmaf(zs::lo(y1[nb]), i1, n1); c1 = fmaf(zs::hi(y1[nb]), i1, n1);
          } else {
            const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
            a0 = fmaf(fmaf(zs::lo(y0[nb]), i0, n0), gm.x, bt.x); a1 = fmaf(fmaf(zs::hi(y0[nb]), i0, n0), gm.y, bt.y);
            c0 = fmaf(fmaf(zs::lo(y1[nb]), i1, n1), gm.x, bt.x); c1 = fmaf(fmaf(zs::hi(y1[nb]), i1, n1), gm.y, bt.y);
          }
          if constexpr (E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            af8[st][2 * hh] |= e8x2(a0, a1) << sh;
            af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
            af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
          }
        }
      } else {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(y0[nb]) - m0, b = zs::hi(y0[nb]) - m0, c = zs::lo(y1[nb]) - m1, d = zs::hi(y1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
        if constexpr (E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          af8[st][2 * hh] |= e8x2(16.f * fmaf((zs::lo(y0[nb]) - m0) * i0, gm.x, bt.x), 16.f * fmaf((zs::hi(y0[nb]) - m0) * i0, gm.y, bt.y)) << sh;
          af8[st][2 * hh + 1] |= e8x2(16.f * fmaf((zs::lo(y1[nb]) - m1) * i1, gm.x, bt.x), 16.f * fmaf((zs::hi(y1[nb]) - m1) * i1, gm.y, bt.y)) << sh;
        } else {
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((zs::lo(y0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(y0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((zs::lo(y1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(y1[nb]) - m1) * i1, gm.y, bt.y));
        }
      }
      }
    }

    GT_CLK_MARK(3);
    // ---- Phase 2: pairTransition off register A (af[8][4])
    float a[32], b[32];
    fenceF(acc);
    if constexpr (!E8) {                // (E8 never reads af again: fenced here and after the transition it held 32 dead
#pragma unroll                          // registers live through it - ptxas C7512, the wgmma chains serialised)
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    if constexpr (E8) {
      static_assert(!RELU, "the e4m3 transition is the SwiGLU form's");
      // Two hidden slices a step (128 wide): W1's halves are m64n128k32 chains off the LayerNormed pair's e4m3 registers,
      // the gated activation goes back to e4m3 registers at x4, W2 is one m64n128k32 chain over 128 hidden - four steps a
      // tile where the f16 form takes eight, every weight stage a full 16 KB
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
#if defined(KB_ABL) && KB_ABL == 8
      if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(af8[e][k]); atomicAdd(&GT_SAT[0], 64ull); atomicAdd(&GT_SAT[1], (unsigned long long)c); }
#endif
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      constexpr bool SPLIT_W2 = GT_HALF && EDGE;
      uint32_t hf8[SPLIT_W2 ? 2 : 4][4];
#pragma unroll 1
      for (int j = 0; GT_HALF && j < NHC / 2; ++j, w += 3) {
        // (GT_HALF: each 128-wide hidden step as two 64-wide halves, m64n64k32 - a2/b2 at 32 registers each, so the step's
        // live set fits under setmaxnreg's 240; on the EDGE specialization, split W2 overlaps W2_lo behind half(1)'s W1 + tanh)
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384), d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        auto half = [&](auto HF) {
          constexpr int H = decltype(HF)::value, O = H * 8192;
          float a2[32], b2[32];
          if constexpr (GT_PP) {          // (group 0 opens each tile's first half unasked; every other turn waits for the other group)
            if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
          }
          wgFence();
          mma64e8z<O>(a2, af8[0], lo1, hi1); mma64e8<O + 32>(a2, af8[1], lo1, hi1); mma64e8<O + 64>(a2, af8[2], lo1, hi1); mma64e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma64e8z<O>(b2, af8[0], lo2, hi2); mma64e8<O + 32>(b2, af8[1], lo2, hi2); mma64e8<O + 64>(b2, af8[2], lo2, hi2); mma64e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          if constexpr (GT_PP) {          // (group 1's last turn of the tile hands nothing on: both barriers empty for the next tile)
            if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
          }
          wgWait1();
          fenceF(a2);
          if constexpr (SPLIT_W2) {
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
          }
          if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          if constexpr (OPT && H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
#pragma unroll
          for (int e = 0; e < 32; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (H == 1) { __syncwarp(); if (lane == 0) { if constexpr (!OPT) barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            constexpr int dstSl = SPLIT_W2 ? 0 : (2 * H);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
              hf8[dstSl + sl][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                                        (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
              hf8[dstSl + sl][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                            (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
            }
          }
          if constexpr (SPLIT_W2) {
            fenceR4(hf8[0]); fenceR4(hf8[1]);
            if constexpr (H == 0) {
              barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
              wgFence();
              downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            } else {
              wgFence();
              mma128e8<64, 1>(acc, hf8[0], lo3, hi3); mma128e8<96, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            }
          }
        };
        half(std::integral_constant<int, 0>{});
        half(std::integral_constant<int, 1>{});
        if constexpr (!SPLIT_W2) {
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          wgFence();
          downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
          mma128e8<64, 1>(acc, hf8[2], lo3, hi3); mma128e8<96, 1>(acc, hf8[3], lo3, hi3);
          wgCommit();
#pragma unroll
          for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
        }
      }
#pragma unroll 1
      for (int j = 0; !GT_HALF && j < NHC / 2; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        float a2[64], b2[64];
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d1 = desc(sWu + s1 * 16384); const uint32_t lo = (uint32_t)d1, hi = (uint32_t)(d1 >> 32);
          mma128e8<0, 0>(a2, af8[0], lo, hi); mma128e8<32, 1>(a2, af8[1], lo, hi); mma128e8<64, 1>(a2, af8[2], lo, hi); mma128e8<96, 1>(a2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();                      // (the last step's down chain retired: its hf8 registers free before b2's 64 land)
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d2 = desc(sWu + s2 * 16384); const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
          mma128e8<0, 0>(b2, af8[0], lo, hi); mma128e8<32, 1>(b2, af8[1], lo, hi); mma128e8<64, 1>(b2, af8[2], lo, hi); mma128e8<96, 1>(b2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();
        fenceF(a2);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
        for (int e = 0; e < 64; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
        wgWait0();
        fenceF(b2);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf8[4][4];                                  // (the gated activation at x4, e4m3, in the fragment's order)
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 4 * st + 2 * hh, c1 = c0 + 1;
            hf8[st][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                              (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[st][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                  (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
        }
#if defined(KB_ABL) && KB_ABL == 8
        if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(hf8[e][k]); atomicAdd(&GT_SAT[2], 64ull); atomicAdd(&GT_SAT[3], (unsigned long long)c); }
#endif
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d3 = desc(sWu + s3 * 16384); const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirstE8<0>(acc, hf8[0], lo, hi, j); mma128e8<32, 1>(acc, hf8[1], lo, hi); mma128e8<64, 1>(acc, hf8[2], lo, hi); mma128e8<96, 1>(acc, hf8[3], lo, hi); }
        wgCommit();
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
      }
      wgWait0();
      fenceF(acc);
      if constexpr (SPLIT_W2) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        wgWait0();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
          hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
          hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
          hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
      const bool hacc = OPT && p.hacc;                // (the folds' arm only: the !OPT forms keep their f32 chains)
#pragma unroll 1
      for (int j = 0; hacc && j < NHC; ++j, w += 3) {
        uint32_t ah[16], bh[16];
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {   // (group 0 opens each tile unasked; group 1's last step hands nothing on)
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64h(ah, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(bh, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceR16(ah);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        uint32_t sh[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h, t;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
        wgWait0();
        fenceR16(bh);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
#pragma unroll 1
      for (int j = 0; !hacc && j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {   // (group 0 opens each tile unasked; group 1's last step hands nothing on)
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        float sl[32];
        uint32_t sh[16];
        if (OPT || p.pk) {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h = packH(0.5f * a[2 * e], 0.5f * a[2 * e + 1]), t;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
        } else {
#pragma unroll
          for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
        }
        wgWait0();
        fenceF(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
        if (OPT || p.pk) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(packH(b[2 * e2], b[2 * e2 + 1])));
            }
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int c0 = 2 * s, c1 = 2 * s + 1;
            hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    wgWait0();
    fenceF(acc);
    if constexpr (!E8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    GT_CLK_MARK(4);
    if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        y0[nb] = zs::pk(zs::lo(y0[nb]) + acc[4 * nb],     zs::hi(y0[nb]) + acc[4 * nb + 1]);
        y1[nb] = zs::pk(zs::lo(y1[nb]) + acc[4 * nb + 2], zs::hi(y1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), y0, y1, wiw, lane);
    } else if constexpr (OPT && !E8 && !RELU) {
      uint32_t res0[16], res1[16];
      ldTile128(res0, res1, su(sPw), wiw, lane);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        res0[nb] = zs::pk(zs::lo(res0[nb]) + acc[4 * nb],     zs::hi(res0[nb]) + acc[4 * nb + 1]);
        res1[nb] = zs::pk(zs::lo(res1[nb]) + acc[4 * nb + 2], zs::hi(res1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), res0, res1, wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t rx0 = *r0, rx1 = *r1;
        float2 b2 = make_float2(0.f, 0.f);
        if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
        *r0 = zs::pk(zs::lo(rx0) + (acc[4 * nb] + b2.x), zs::hi(rx0) + (acc[4 * nb + 1] + b2.y));
        *r1 = zs::pk(zs::lo(rx1) + (acc[4 * nb + 2] + b2.x), zs::hi(rx1) + (acc[4 * nb + 3] + b2.y));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    GT_CLK_MARK(5);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}


template <typename PT, bool AB = false, bool GO_E8 = false, bool W1H = false, bool W2RES = false, bool HACC_ALL = false, bool PN = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3K(const __grid_constant__ PT p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  static_assert(!W2RES || (GO_E8 && AB), "goutTrans3K W2RES requires GO_E8 && AB");
  static_assert(!HACC_ALL || (GO_E8 && AB && W1H && W2RES), "goutTrans3K HACC_ALL requires GO_E8 && AB && W1H && W2RES");
  using L = std::conditional_t<W2RES, LayT3W2, LayT3>;
  constexpr bool PNORM = PN && zs::F16 && HACC_ALL;  // (#899, AF3_GT3_PNORM: both LayerNorms normalized as packed f16, see pnorm16)
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2, PER = 3;     // (four 128-wide hidden steps a tile: W1 gate, W1 up, W2)
  static_assert(!W2RES || (NHW & 1) == 0, "goutTrans3K W2RES phase assumes even NHW");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // (fable, idle-SM census 12-20: with the triples dealt bid, bid + grid, ... the last, partial round runs on SOME blocks at full
  //  width while the others are done - 200 tokens: 650 tiles = 217 triples on 132 blocks, 85 blocks two triples, 47 one, and the
  //  kernel waits for the 85. p.narrow: the tiles left after the rounds every block can fill go to ALL blocks as one narrower
  //  last item (base or base + 1 tiles, 0..3; 200: 122 blocks two tiles, 10 one; 400: 124 blocks one tile), whose idle warpgroups
  //  keep the barrier protocol and skip the loads, products and store. The same tiles, each computed once by the same code: the
  //  same bytes. A pass with one tile costs ~0.58 of a full one, with two ~0.83. Only this instance's barrier walk is mirrored.)
  constexpr bool NARROW_OK = GO_E8 && AB && W1H && W2RES;
  const bool nar = NARROW_OK && p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;                          // (rounds of full triples on every block)
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);                            // (tiles of this block's last item)
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);     // (p.pairs: triples of tiles here)
  // (the tile of item it, warpgroup c; valid = false: no tile - the last item of a block only)
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };

  if (tid < gout90::C) {
    const float gSc = HACC_ALL ? AF3_GT3_GSC : (GO_E8 ? 4.f : 1.f);
    const float tSc = W1H ? (HACC_ALL ? AF3_GT3_TSC : 2.f) : 16.f;
    if constexpr (PNORM) {
      reinterpret_cast<__half*>(sGmG)[tid] = __float2half_rn(gSc * p.gmG[tid]); reinterpret_cast<__half*>(sBtG)[tid] = __float2half_rn(gSc * p.btG[tid]);
      reinterpret_cast<__half*>(sGmT)[tid] = __float2half_rn(tSc * p.gmT[tid]); reinterpret_cast<__half*>(sBtT)[tid] = __float2half_rn(tSc * p.btT[tid]);
    } else {
    sGmG[tid] = gSc * p.gmG[tid]; sBtG[tid] = gSc * p.btG[tid];
    sGmT[tid] = tSc * p.gmT[tid]; sBtT[tid] = tSc * p.btT[tid];       // (GT_ALU: E8's x16, or x2 for W1H f16-accum headroom)
    }
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    if constexpr (W2RES) barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wRes, 32768);
      tma3(su(sWout), &p.mw, wRes, 0, 0);
      tma3(su(sWg), &p.mwg, wRes, 0, 0);
    } else {
      barExpect(wRes, 65536);
      tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
      tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
    }
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {                       // the pair tiles: three a pass, once the previous three are read
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);               // (narrow: a warpgroup without a tile has no pair slab to fill)
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {                // the transition's weights: W1 gate, W1 up, (and W2 when !W2RES)
      if constexpr (W2RES) {
        const uint32_t totalJ = (uint32_t)nIter * NHW;
        const uint32_t wr0 = su(smem + L::WR_O);
        for (uint32_t u = 0; u < totalJ; ++u) {
          const int j = (int)(u % NHW);
          const uint32_t phE = (u - 1u) & 1u;
          if (u > 0) barWait(wEmpty + 0, phE);
          barExpect(wFull + 0, 16384);
          tma3(wr0, &p.m1p, wFull + 0, 0, 256 * j);
          if (u > 0) barWait(wEmpty + 1, phE);
          barExpect(wFull + 1, 16384);
          tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * j + 128);
        }
      } else {
        const uint32_t total = (uint32_t)nIter * NHW * PER;
        for (uint32_t w = 0; w < total; ++w) {
          const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
          if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
          const int j = (w / PER) % NHW, h = w % PER;
          const uint32_t dst = su(smem + L::WR_O) + s * 16384;
          barExpect(wFull + s, 16384);
          if (h < PER - 1) {
            if constexpr (AB) tma3(dst, &p.m1p, wFull + s, 0, 256 * j + 128 * h);
            else tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          } else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
        }
      }
    } else if constexpr (W2RES) {
      if (warp == 3 && lane == 0 && nIter > 0) {
        barExpect(readyW2, 65536);
        const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
        for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();                  // (this thread loads the gathered tile, the previous kernel's output)
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (a warpgroup without a tile in the block's last item: every wait and every arrival of the item below, in its order, and
        //  nothing else - no X load (xFull + cw is not used again: this is the block's last item), no products, no store)
        barWait(pFull, it & 1);
        __syncwarp();
        if (lane == 0) barArrive(pEmpty);
#pragma unroll 1
        for (int j = 0; j < NHW; ++j) {
          barWait(wFull + 0, (uint32_t)(j & 1));
          if (it == 0 && j == 0) barWait(readyW2, 0);
          barWait(wFull + 1, (uint32_t)(j & 1));
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        }
        barSync(1 + cw);
        continue;
      }
    }
    // (everything a lane derives from its coordinates is recomputed a tile, not held live through it)
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {                                       // the gathered tile into XY, once the last tile's store has read it
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (GO_E8 && p.x8) {
        barExpect(xFull + cw, 8192);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            tma3LoadHint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
            done = true;
          }
        }
        if (!done) tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
      } else {
        barExpect(xFull + cw, L::HTILE);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
        }
      }
    }
    // ---- Phase 1a: LayerNorm 1 of the pair, the gate product
    barWait(pFull, it & 1);
    constexpr bool KEEP_P8 = false;
    uint32_t af[8][4];
    uint32_t go8[4][4] = {};
    float nMax = 0.f;                                  // (PNORM: the largest |mean| / sd of this lane's rows, both LayerNorms)
    uint32_t y0[KEEP_P8 ? 16 : 1], y1[KEEP_P8 ? 16 : 1];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      if constexpr (KEEP_P8) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { y0[nb] = x0[nb]; y1[nb] = x1[nb]; }
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if (p.bfStats) { bfMoments16(x0, s0, q0); bfMoments16(x1, s1, q1); } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      if (p.bfStats) {   // (#433 guard: a row whose mean is large against its spread loses the uncentred bf16 variance - recompute the warp in f32)
        const float a0 = s0 * (1.f / gout90::C), a1 = s1 * (1.f / gout90::C);
        const float v0 = fmaf(q0, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q1, 1.f / gout90::C, -a1 * a1);
        if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
          s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
            s0 += a + b; s1 += c + d;
            q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
          }
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
          q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
          q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        }
      }
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      if constexpr (PNORM) { pnorm16(go8, x0, x1, m0, m1, i0, i1, sGmG, sBtG, q, nMax); } else {
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
        const float a0 = fmaf(fmaf(zs::lo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(zs::hi(x0[nb]), i0, n0), gm.y, bt.y);
        const float c0 = fmaf(fmaf(zs::lo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(zs::hi(x1[nb]), i1, n1), gm.y, bt.y);
        if constexpr (GO_E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh] |= e8x2(a0, a1) << sh;
          go8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
        } else {
          af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
        }
      }
      }
    }
    float acc[HACC_ALL ? 1 : 64];
    uint32_t accH[HACC_ALL ? 32 : 1];
    __half2 mxAll0 = __float2half2_rn(0.f), mxAll1 = __float2half2_rn(0.f);
    auto absH2g = [](uint32_t u) __attribute__((always_inline)) { return __habs2(*reinterpret_cast<const __half2*>(&u)); };
    auto chainRS128e8h = [](uint32_t (&d)[32], const uint32_t (&a)[4][4], uint64_t dw) __attribute__((always_inline)) {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mma128e8hz<0>(d, a[0], lo, hi); mma128e8h<32>(d, a[1], lo, hi);
      mma128e8h<64>(d, a[2], lo, hi); mma128e8h<96>(d, a[3], lo, hi);
    };
    auto downFirstE8h0 = [](uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) __attribute__((always_inline)) {
      asm volatile(
        "{\n.reg .pred keep;\nsetp.ne.s32 keep, %38, 0;\n.reg .b64 ds;\nmov.b64 ds, {%36, %37};\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, keep, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(j));
    };
    if constexpr (HACC_ALL) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8h(accH, go8, desc(su(sWg)));
      wgCommit();
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(acc, go8, desc(su(sWg)));
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    // ---- Phase 1b: gate the gathered tile (read from XY via ldTile128 / ldTile128E8Raw), Wout
    if constexpr (GO_E8) {
      // Pack + tanh 64 gate accumulators -> 32 f16x2 BEFORE barWait(xFull).
      uint32_t th0[16], th1[16];
      if constexpr (HACC_ALL) {
        const __half2 e8hgH2 = __float2half2_rn((4.f / AF3_GT3_GSC) * p.e8hg);
        const uint32_t e8hgU = *reinterpret_cast<const uint32_t*>(&e8hgH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
          mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
          uint32_t v0, v1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]),     "r"(e8hgU));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(e8hgU));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th0[nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th1[nb]) : "r"(v1));
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packH(p.e8hg * acc[4 * nb],     p.e8hg * acc[4 * nb + 1]);
          const uint32_t v1 = packH(p.e8hg * acc[4 * nb + 2], p.e8hg * acc[4 * nb + 3]);
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th0[nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th1[nb]) : "r"(v1));
        }
      }
      barWait(xFull + cw, it & 1);
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
      if (p.x8) {
        uint32_t e0[8], e1[8];
        ldTile128E8Raw(e0, e1, uXw, wiw, ln);
        const float woutSc = fminf(0.25f, 32.f * p.e8io);
        const __half2 qH2 = __float2half2_rn(woutSc);
        const uint32_t qU = *reinterpret_cast<const uint32_t*>(&qH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1);
          uint32_t x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          if constexpr (HACC_ALL) {
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(x0w) : "r"(x0w), "r"(qU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(x1w) : "r"(x1w), "r"(qU));
          }
          uint32_t g0, g1;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(x0w), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(x1w), "r"(th1[nb]));
          const int st = nb >> 2, hhi = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hhi]     |= e8x2h(g0) << sh;
          go8[st][2 * hhi + 1] |= e8x2h(g1) << sh;
        }
      } else {
        uint32_t xa[16], xb[16];
        ldTile128(xa, xb, uXw, wiw, ln);
        const float woutSc = fminf(0.25f, 32.f * p.e8io);
        const __half2 qH2 = __float2half2_rn(woutSc);
        const uint32_t qU = *reinterpret_cast<const uint32_t*>(&qH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t a0 = xa[nb], b0 = xb[nb];
          if constexpr (HACC_ALL) {
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a0) : "r"(a0), "r"(qU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(b0) : "r"(b0), "r"(qU));
          }
          uint32_t g0, g1;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(a0), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(b0), "r"(th1[nb]));
          const int st = nb >> 2, hhi = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hhi]     |= e8x2h(g0) << sh;
          go8[st][2 * hhi + 1] |= e8x2h(g1) << sh;
        }
      }
    } else {
      barWait(xFull + cw, it & 1);
      uint32_t xa[16], xb[16];
      ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
        const uint32_t v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), __float2half2_rn(0.5f));
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), __float2half2_rn(0.5f));
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    }
    if constexpr (HACC_ALL) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8h(accH, go8, desc(su(sWout)));
      wgCommit();
    } else if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(acc, go8, desc(su(sWout)));
      wgCommit();                                      // (waited for below: the pair is read again beside it)
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    // ---- the residual: the pair again from its slab (or kept in y0/y1), y into XY (or y0/y1), LayerNorm 2 into e4m3 at x16
    uint32_t af8[4][4] = {};
    {
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (generic reads before the next tile's TMA overwrite)
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      if constexpr (HACC_ALL) {
        wgWait0(); fenceR32(accH);
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      } else if constexpr (GO_E8) {
        wgWait0(); fenceF(acc);
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (HACC_ALL) {
        const float woutSc = fminf(0.25f, 32.f * p.e8io);
        const float e8ioEff = p.e8io / woutSc;
        const __half2 e8ioH2 = __float2half2_rn(e8ioEff);
        const uint32_t e8ioU = *reinterpret_cast<const uint32_t*>(&e8ioH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
          mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
          uint32_t v0, v1;
          if constexpr (zs::F16) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(v0) : "r"(accH[2 * nb]),     "r"(e8ioU), "r"(x0[nb]));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(e8ioU), "r"(x1[nb]));
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            v0 = zs::pk(fmaf(f0.x, e8ioEff, zs::lo(x0[nb])), fmaf(f0.y, e8ioEff, zs::hi(x0[nb])));
            v1 = zs::pk(fmaf(f1.x, e8ioEff, zs::lo(x1[nb])), fmaf(f1.y, e8ioEff, zs::hi(x1[nb])));
          }
          x0[nb] = v0; x1[nb] = v1;
          const float a = zs::lo(v0), b = zs::hi(v0), c = zs::lo(v1), d = zs::hi(v1);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, fmaf(b, b, q0));
          q1 = fmaf(c, c, fmaf(d, d, q1));
        }
      } else if (p.bfStats) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = GO_E8 ? zs::pk(fmaf(acc[4 * nb], p.e8io, zs::lo(x0[nb])),     fmaf(acc[4 * nb + 1], p.e8io, zs::hi(x0[nb])))
                                  : zs::pk(zs::lo(x0[nb]) + acc[4 * nb],                  zs::hi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = GO_E8 ? zs::pk(fmaf(acc[4 * nb + 2], p.e8io, zs::lo(x1[nb])), fmaf(acc[4 * nb + 3], p.e8io, zs::hi(x1[nb])))
                                  : zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2],              zs::hi(x1[nb]) + acc[4 * nb + 3]);
        x0[nb] = v0; x1[nb] = v1;
      }
      bfMoments16(x0, s0, q0); bfMoments16(x1, s1, q1);
      } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = GO_E8 ? zs::pk(fmaf(acc[4 * nb], p.e8io, zs::lo(x0[nb])),     fmaf(acc[4 * nb + 1], p.e8io, zs::hi(x0[nb])))
                                  : zs::pk(zs::lo(x0[nb]) + acc[4 * nb],                  zs::hi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = GO_E8 ? zs::pk(fmaf(acc[4 * nb + 2], p.e8io, zs::lo(x1[nb])), fmaf(acc[4 * nb + 3], p.e8io, zs::hi(x1[nb])))
                                  : zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2],              zs::hi(x1[nb]) + acc[4 * nb + 3]);
        x0[nb] = v0; x1[nb] = v1;
        s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
        q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
        q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
      }
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);                 // (over X: this warp's own rows, read above by this warp)
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      if (p.bfStats) {   // (#433 guard: a row whose mean is large against its spread loses the uncentred bf16 variance - recompute the warp in f32)
        const float a0 = s0 * (1.f / gout90::C), a1 = s1 * (1.f / gout90::C);
        const float v0 = fmaf(q0, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q1, 1.f / gout90::C, -a1 * a1);
        if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
          s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
            s0 += a + b; s1 += c + d;
            q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
          }
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
          q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
          q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        }
      }
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      if constexpr (PNORM) { pnorm16(af8, x0, x1, m0, m1, i0, i1, sGmT, sBtT, q, nMax); } else {
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
        const float a0 = fmaf(fmaf(zs::lo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(zs::hi(x0[nb]), i0, n0), gm.y, bt.y);
        const float c0 = fmaf(fmaf(zs::lo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(zs::hi(x1[nb]), i1, n1), gm.y, bt.y);
        const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
        af8[st][2 * hh] |= e8x2(a0, a1) << sh;
        af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
      }
      }
    }
    // ---- Phase 2: the transition, W1 in 32-wide quarters, one W2 k32 step a quarter
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
    if constexpr (W1H) {
      // AF3_GT3_W1H: m64n64k32.f16.e4m3.e4m3 (2x16 half accum regs) with q0..q3 single-hf8 overlap,
      // split-power packed tanh.approx.f16x2 SwiGLU, and ChatGPT's pv-only HMNMX2.NAN(|pv|) nonfinite guard.
      const float inv1Eff = (HACC_ALL ? 16.f / AF3_GT3_TSC : 8.f) * p.inv1;
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const __half2 hinv1H2 = __float2half2_rn(0.5f * inv1Eff);
      const __half2 inv14H2 = __float2half2_rn((HACC_ALL ? w2Sc : 4.f) * inv1Eff);
      const uint32_t hinv1U = *reinterpret_cast<const uint32_t*>(&hinv1H2);
      const uint32_t inv14U = *reinterpret_cast<const uint32_t*>(&inv14H2);
      uint32_t hf8[4] = {0u, 0u, 0u, 0u};
      uint32_t ab0[16], ab1[16];
      // (#899: a shift errs by |mean| / sd / 2048 of an sd; a row past 8 raises the overflow flag as an Inf product does)
      if constexpr (PNORM) { if (!(nMax <= 8.f)) mxAll0 = __float2half2_rn(__int_as_float(0x7f800000)); }
      __half2 mxPv0 = mxAll0, mxPv1 = mxAll1;
      auto runW1 = [&](uint32_t (&ab)[16], uint32_t lo, uint32_t hi, auto offTag) __attribute__((always_inline)) {
        constexpr int O = decltype(offTag)::value;
        wgFence();
        mma64e8hz<O>(ab, af8[0], lo, hi); mma64e8h<O + 32>(ab, af8[1], lo, hi);
        mma64e8h<O + 64>(ab, af8[2], lo, hi); mma64e8h<O + 96>(ab, af8[3], lo, hi);
        wgCommit();
      };
      auto actPack = [&](const uint32_t (&ab)[16]) __attribute__((always_inline)) {
        uint32_t pr[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          uint32_t qv, uv, th, rv, pv;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(ab[e]), "r"(hinv1U));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(ab[8 + e]), "r"(inv14U));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
          pr[e] = pv;
        }
        auto absH2 = [](uint32_t u) { return __habs2(*reinterpret_cast<const __half2*>(&u)); };
        mxPv0 = __hmax2_nan(mxPv0, __hmax2_nan(__hmax2_nan(absH2(pr[0]), absH2(pr[1])), __hmax2_nan(absH2(pr[2]), absH2(pr[3]))));
        mxPv1 = __hmax2_nan(mxPv1, __hmax2_nan(__hmax2_nan(absH2(pr[4]), absH2(pr[5])), __hmax2_nan(absH2(pr[6]), absH2(pr[7]))));
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int c0 = 2 * hh, c1 = c0 + 1;
          hf8[2 * hh]     = e8x2h(pr[2 * c0])     | (e8x2h(pr[2 * c1])     << 16);
          hf8[2 * hh + 1] = e8x2h(pr[2 * c0 + 1]) | (e8x2h(pr[2 * c1 + 1]) << 16);
        }
      };
      if constexpr (W2RES) {
        // (BIO-RAT: W1 as two 128-wide products a step - a weight slot's two gate | up column pairs at once - instead of four 64-wide
        //  ones; the W2 products of one half stay in flight while the next half's W1 is issued. Same operands, same order into acc.)
        uint32_t wide[32], hfA[4] = {0u, 0u, 0u, 0u}, hfB[4] = {0u, 0u, 0u, 0u};
        const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
        auto act4 = [&](const uint32_t* ab, uint32_t (&out)[4]) __attribute__((always_inline)) {   // (pack each pair of results at once)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
              uint32_t r = 0u;
#pragma unroll
              for (int c = 0; c < 2; ++c) {
                const int e = 4 * hh + 2 * c + side;
                uint32_t qv, uv, th, rv, pv;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(ab[e]), "r"(hinv1U));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(ab[8 + e]), "r"(inv14U));
                asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
                asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
                const __half2 av = __habs2(*reinterpret_cast<const __half2*>(&pv));
                if (hh == 0) mxPv0 = __hmax2_nan(mxPv0, av); else mxPv1 = __hmax2_nan(mxPv1, av);
                r |= e8x2h(pv) << (16 * c);
              }
              out[2 * hh + side] = r;
            }
          }
        };
#pragma unroll 1
        for (int j = 0; j < NHW; ++j) {
          const uint32_t ph = (uint32_t)(j & 1);
          const uint64_t d3 = desc(sW2 + (uint32_t)j * 16384u);
          const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll
          for (int H = 0; H < 2; ++H) {
            barWait(wFull + H, ph);
            const uint64_t dw = desc(sW1 + (uint32_t)H * 16384u);
            const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
            wgFence();
            mma128e8hz<0>(wide, af8[0], lo, hi); mma128e8h<32>(wide, af8[1], lo, hi);
            mma128e8h<64>(wide, af8[2], lo, hi); mma128e8h<96>(wide, af8[3], lo, hi);
            wgCommit();
            wgWait0(); fenceR32(wide); fenceR4(hfA); fenceR4(hfB);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + H);
            act4(wide, hfA);
            fenceR4(hfA);
            if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
            wgFence();
            if constexpr (HACC_ALL) {
              if (H == 0) downFirstE8h0(accH, hfA, lo3, hi3, j);
              else        mma128e8h<64>(accH, hfA, lo3, hi3);
            } else {
              if (H == 0) downFirstE8<0>(acc, hfA, lo3, hi3, j);
              else        mma128e8<64, 1>(acc, hfA, lo3, hi3);
            }
            wgCommit();
            act4(wide + 16, hfB);
            fenceR4(hfB);
            wgFence();
            if constexpr (HACC_ALL) {
              if (H == 0) mma128e8h<32>(accH, hfB, lo3, hi3);
              else        mma128e8h<96>(accH, hfB, lo3, hi3);
            } else {
              if (H == 0) mma128e8<32, 1>(acc, hfB, lo3, hi3);
              else        mma128e8<96, 1>(acc, hfB, lo3, hi3);
            }
            wgCommit();
          }
        }
        wgWait0(); if constexpr (HACC_ALL) fenceR32(accH); fenceR4(hfA); fenceR4(hfB);
      } else {
      constexpr auto O0 = std::integral_constant<int, 0>{};
      constexpr auto O1 = std::integral_constant<int, 8192>{};
#pragma unroll 1
      for (int j = 0; j < NHW; ++j, w += (W2RES ? 0 : 3)) {
        const int s1 = W2RES ? 0 : (w % L::NSLOT);
        const int s2 = W2RES ? 1 : ((w + 1) % L::NSLOT);
        const int s3 = W2RES ? 0 : ((w + 2) % L::NSLOT);
        const uint32_t ph1 = W2RES ? (uint32_t)(j & 1) : ((w / L::NSLOT) & 1u);
        const uint32_t ph2 = W2RES ? (uint32_t)(j & 1) : (((w + 1) / L::NSLOT) & 1u);
        barWait(wFull + s1, ph1);
        if constexpr (!W2RES) barWait(wFull + s2, ph2);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384);
        const uint64_t d3 = W2RES ? desc(su(smem + L::W2_O) + (uint32_t)j * 16384u) : desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        runW1(ab0, lo1, hi1, O0);
        runW1(ab1, lo1, hi1, O1);
        wgWait1(); fenceR16(ab0); fenceR4(hf8);
        if constexpr (!W2RES) { if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        actPack(ab0); fenceR4(hf8);
        if constexpr (W2RES) { if (it == 0 && j == 0) barWait(readyW2, 0); }
        else barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence(); downFirstE8<0>(acc, hf8, lo3, hi3, j); wgCommit();

        if constexpr (W2RES) barWait(wFull + s2, ph2);
        runW1(ab0, lo2, hi2, O0);
        wgWait1(); fenceR16(ab1); fenceR4(hf8);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + s1);
        actPack(ab1); fenceR4(hf8);
        wgFence(); mma128e8<32, 1>(acc, hf8, lo3, hi3); wgCommit();

        runW1(ab1, lo2, hi2, O1);
        wgWait1(); fenceR16(ab0); fenceR4(hf8);
        actPack(ab0); fenceR4(hf8);
        wgFence(); mma128e8<64, 1>(acc, hf8, lo3, hi3); wgCommit();

        wgWait0(); fenceR16(ab1); fenceR4(hf8);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + s2);
        actPack(ab1); fenceR4(hf8);
        wgFence(); mma128e8<96, 1>(acc, hf8, lo3, hi3); wgCommit();
      }
      }
      if constexpr (HACC_ALL) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxPv0 = __hmax2_nan(mxPv0, absH2g(accH[2 * nb]));
          mxPv1 = __hmax2_nan(mxPv1, absH2g(accH[2 * nb + 1]));
        }
      }
      const __half2 finPv = __hmax2_nan(mxPv0, mxPv1);
      if (fl90::expCarry2(*reinterpret_cast<const uint32_t*>(&finPv)) & 0x80008000u) atomicExch(p.pvOvf, 1u);
      if constexpr (!HACC_ALL) {
        wgWait0();
        fenceF(acc);
        fenceR4(hf8);
      }
    } else {
      uint32_t hf8[4] = {0u, 0u, 0u, 0u};              // (outside the quarters: read by the W2 step in flight until the next wait)
#pragma unroll 1
      for (int j = 0; j < NHW; ++j, w += (W2RES ? 0 : 3)) {
        const int s1 = W2RES ? 0 : (w % L::NSLOT);
        const int s2 = W2RES ? 1 : ((w + 1) % L::NSLOT);
        const int s3 = W2RES ? 0 : ((w + 2) % L::NSLOT);
        const uint32_t ph1 = W2RES ? (uint32_t)(j & 1) : ((w / L::NSLOT) & 1u);
        const uint32_t ph2 = W2RES ? (uint32_t)(j & 1) : (((w + 1) / L::NSLOT) & 1u);
        barWait(wFull + s1, ph1);
        if constexpr (!W2RES) barWait(wFull + s2, ph2);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384);
        const uint64_t d3 = W2RES ? desc(su(smem + L::W2_O) + (uint32_t)j * 16384u) : desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        auto quarter = [&](auto QC) {
          constexpr int Q = decltype(QC)::value;
          if constexpr (AB) {
            if constexpr (W2RES && Q == 2) barWait(wFull + s2, ph2);
            constexpr int O = (Q & 1) * 8192;
            const uint32_t lo = Q < 2 ? lo1 : lo2, hi = Q < 2 ? hi1 : hi2;
            float ab[32];                              // (ab[0, 16): the quarter's gate, ab[16, 32): its up)
            wgFence();
            mma64e8z<O>(ab, af8[0], lo, hi); mma64e8<O + 32>(ab, af8[1], lo, hi); mma64e8<O + 64>(ab, af8[2], lo, hi); mma64e8<O + 96>(ab, af8[3], lo, hi);
            wgCommit();
            wgWait0();                                   // (the quarter landed; the previous quarter's W2 step retired)
            fenceF(ab);
            fenceR4(hf8);
            if constexpr (!W2RES && Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            if constexpr (Q == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
            if constexpr (Q == 3) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
#pragma unroll
            for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(ab[e] * hinv1)); ab[e] = ab[e] * fmaf(hsi1, th, hsi1); }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 2 * hh, c1 = c0 + 1;
              hf8[2 * hh] = e8x2(ab[4 * c0 + 0] * ab[16 + 4 * c0 + 0], ab[4 * c0 + 1] * ab[16 + 4 * c0 + 1]) |
                            (e8x2(ab[4 * c1 + 0] * ab[16 + 4 * c1 + 0], ab[4 * c1 + 1] * ab[16 + 4 * c1 + 1]) << 16);
              hf8[2 * hh + 1] = e8x2(ab[4 * c0 + 2] * ab[16 + 4 * c0 + 2], ab[4 * c0 + 3] * ab[16 + 4 * c0 + 3]) |
                                (e8x2(ab[4 * c1 + 2] * ab[16 + 4 * c1 + 2], ab[4 * c1 + 3] * ab[16 + 4 * c1 + 3]) << 16);
            }
          } else {
          constexpr int O = Q * 4096;
          float a2[16], b2[16];
          wgFence();
          mma32e8z<O>(a2, af8[0], lo1, hi1); mma32e8<O + 32>(a2, af8[1], lo1, hi1); mma32e8<O + 64>(a2, af8[2], lo1, hi1); mma32e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma32e8z<O>(b2, af8[0], lo2, hi2); mma32e8<O + 32>(b2, af8[1], lo2, hi2); mma32e8<O + 64>(b2, af8[2], lo2, hi2); mma32e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          wgWait1();                                   // (a2 landed; the previous quarter's W2 step retired)
          fenceF(a2);
          fenceR4(hf8);
          if constexpr (Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
          for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (Q == 3) { __syncwarp(); if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 2 * hh, c1 = c0 + 1;
            hf8[2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                          (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                              (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
          }
          fenceR4(hf8);
          if constexpr (Q == 0) {
            if constexpr (W2RES) { if (it == 0 && j == 0) barWait(readyW2, 0); }
            else barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          }
          wgFence();
          if constexpr (Q == 0) downFirstE8<0>(acc, hf8, lo3, hi3, j);
          else mma128e8<32 * Q, 1>(acc, hf8, lo3, hi3);
          wgCommit();
        };
        quarter(std::integral_constant<int, 0>{});
        quarter(std::integral_constant<int, 1>{});
        quarter(std::integral_constant<int, 2>{});
        quarter(std::integral_constant<int, 3>{});
      }
      wgWait0();
      fenceF(acc);
      fenceR4(hf8);
    }
    }
    if constexpr (!W2RES) {
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    }
    if constexpr (!W1H) {
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    }
    // ---- the transition's residual onto y, stored from XY
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      if constexpr (HACC_ALL) {
        const float w2Sc = fminf(0.125f, 8.f * p.inv2);
        const float inv2Eff = (4.f * p.inv2) / w2Sc;
        const __half2 inv2H2 = __float2half2_rn(inv2Eff);
        const uint32_t inv2U = *reinterpret_cast<const uint32_t*>(&inv2H2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          if constexpr (zs::F16) {
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb]) : "r"(accH[2 * nb]),     "r"(inv2U));
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb]) : "r"(accH[2 * nb + 1]), "r"(inv2U));
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            x0[nb] = zs::pk(fmaf(f0.x, inv2Eff, zs::lo(x0[nb])), fmaf(f0.y, inv2Eff, zs::hi(x0[nb])));
            x1[nb] = zs::pk(fmaf(f1.x, inv2Eff, zs::lo(x1[nb])), fmaf(f1.y, inv2Eff, zs::hi(x1[nb])));
          }
        }
      } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (W1H) {
          x0[nb] = zs::pk(fmaf(acc[4 * nb], p.inv2, zs::lo(x0[nb])),     fmaf(acc[4 * nb + 1], p.inv2, zs::hi(x0[nb])));
          x1[nb] = zs::pk(fmaf(acc[4 * nb + 2], p.inv2, zs::lo(x1[nb])), fmaf(acc[4 * nb + 3], p.inv2, zs::hi(x1[nb])));
        } else {
          x0[nb] = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uXw + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, uXw + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- (AF3_GT_TIN) goutTrans3TinE8K: row-dealt HACC_ALL goutTrans3K fused with next block's outgoing tin90K
//      (E8/I8) + inline LNH (overlapped behind W_tin). Streams 64 KiB W_tin strictly through WR_O (6 even pairs/triple),
//      keeping Wout/Wg/W2 100% resident. Prefetches next tile's strided pt.mx into uXw[0..8K] at the start of Phase 4
//      while staging both blk=0/1 into uXw[8K..16K], releases pEmpty early in Phase 1a, and uses L2::evict_first on pair_4.
// (#1230) TF = 1: x8, prePair, lnhW + lnhHalf set and no mask as literals - what every full block of a level-2 fold launches (gt3Tf tests it);
// 0: read from p. Same arithmetic, same bytes
template <bool I8, bool P4OV = false, class PT = ParamsTTin8, bool PN = false, int I8T = 0, int TF = 0>
__global__ void __launch_bounds__(LayT3W2Tin::NTHR, 1) goutTrans3TinE8K(const __grid_constant__ PT p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3W2Tin;
  constexpr bool PNORM = PN && zs::F16;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTTin8E>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2;   // 4 W1 steps + 2 W_tin steps = 6 (even) WR_O pairs per triple
  constexpr int TIN_STEP = NHW + 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  float* sGmG    = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG    = sGmG + gout90::C;
  float* sGmT    = sBtG + gout90::C;
  float* sBtT    = sGmT + gout90::C;
  [[maybe_unused]] uint32_t* sHs = reinterpret_cast<uint32_t*>(smem + L::I8_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const bool nar = p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (tid < gout90::C) {
    if constexpr (PNORM) {
      reinterpret_cast<__half*>(sGmG)[tid] = __float2half_rn(AF3_GT3_GSC * p.gmG[tid]);
      reinterpret_cast<__half*>(sBtG)[tid] = __float2half_rn(AF3_GT3_GSC * p.btG[tid]);
      reinterpret_cast<__half*>(sGmT)[tid] = __float2half_rn(AF3_GT3_TSC * p.gmT[tid]);
      reinterpret_cast<__half*>(sBtT)[tid] = __float2half_rn(AF3_GT3_TSC * p.btT[tid]);
    } else {
      sGmG[tid] = AF3_GT3_GSC * p.gmG[tid]; sBtG[tid] = AF3_GT3_GSC * p.btG[tid];   // HACC_ALL gSc
      sGmT[tid] = AF3_GT3_TSC * p.gmT[tid];   sBtT[tid] = AF3_GT3_TSC * p.btT[tid];
    }
    if constexpr (I8) sHs[tid] = packH((0.5f / 252.875f) * p.i8A[tid], (0.5f / 252.875f) * p.i8B[tid]);
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1); barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 32768);
    tma3(su(sWout), &p.mw, wRes, 0, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 0);
  }
  __syncthreads();
  if (!(TF ? true : p.prePair != 0)) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          const CUtensorMap* mpUse = &p.mp;
          if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(mpUse), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if ((TF ? true : p.prePair != 0)) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t totalU = (uint32_t)nIter * TIN_STEP;
      const uint32_t wr0 = su(smem + L::WR_O);
      for (uint32_t u = 0; u < totalU; ++u) {
        const int st = (int)(u % TIN_STEP);
        const uint32_t phE = (u - 1u) & 1u;
        if (u > 0) barWait(wEmpty + 0, phE);
        barExpect(wFull + 0, 16384);
        if (st < NHW) tma3(wr0, &p.m1p, wFull + 0, 0, 256 * st);
        else          tma3(wr0, &p.mwtin, wFull + 0, 0, 256 * (st - NHW));
        if (u > 0) barWait(wEmpty + 1, phE);
        barExpect(wFull + 1, 16384);
        if (st < NHW) tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * st + 128);
        else          tma3(wr0 + 16384u, &p.mwtin, wFull + 1, 0, 256 * (st - NHW) + 128);
      }
    } else if (warp == 3 && lane == 0 && nIter > 0) {
      barExpect(readyW2, 65536);
      const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
      for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  if (elect && (TF ? true : p.prePair != 0)) PDL_WAIT();
  barWait(wRes, 0);

  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) __attribute__((always_inline)) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto absH2g = [](uint32_t u) __attribute__((always_inline)) { return __habs2(*reinterpret_cast<const __half2*>(&u)); };
  auto chainRS128e8h = [](uint32_t (&d)[32], const uint32_t (&a)[4][4], uint64_t dw) __attribute__((always_inline)) {
    const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
    mma128e8hz<0>(d, a[0], lo, hi); mma128e8h<32>(d, a[1], lo, hi);
    mma128e8h<64>(d, a[2], lo, hi); mma128e8h<96>(d, a[3], lo, hi);
  };
  auto downFirstE8h0 = [](uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) __attribute__((always_inline)) {
    asm volatile(
      "{\n.reg .pred keep;\nsetp.ne.s32 keep, %38, 0;\n.reg .b64 ds;\nmov.b64 ds, {%36, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, keep, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(j));
  };

  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp();
      if (lane == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        barWait(wFull + 0, (uint32_t)(j & 1));
        if (it == 0 && j == 0) barWait(readyW2, 0);
        barWait(wFull + 1, (uint32_t)(j & 1));
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      }
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        barWait(wFull + 0, (uint32_t)tp);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        barWait(wFull + 1, (uint32_t)tp);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    auto loadX = [&](int tLoad) __attribute__((always_inline)) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      bool ie; int arL = 0, b0L = 0;
      tileOf(tLoad, ie, arL, b0L);
      if ((TF ? true : p.x8 != 0)) {
        barExpect(xFull + cw, 8192);
        if constexpr (EDGE) {
          if (ie) {
            const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
              tma3LoadHint(uXw + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 0, arL + r, b0L, xPol);
            }
            return;
          }
        }
        tma3LoadHint(uXw, &p.mx, xFull + cw, 0, arL, b0L, xPol);
      } else {
        barExpect(xFull + cw, L::HTILE);
        if constexpr (EDGE) {
          if (ie) {
            const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(uXw + (uint32_t)sl * 8192u + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 64 * sl, arL + r, b0L, xPol);
            }
            return;
          }
        }
        tma3LoadHint(uXw,        &p.mx, xFull + cw, 0,  arL, b0L, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, arL, b0L, xPol);
      }
    };
    if (elect) {
      if ((TF ? true : p.x8 != 0)) {
        // it > 0 already prefetched pt.mx into uXw[0..8K] at the start of it-1's Phase 4 (+4,500 cyc lookahead)!
        if (it == 0) loadX(tIdx);
      } else {
        if (it > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        loadX(tIdx);
      }
    }

    // ---- Phase 1a: LayerNorm 1 of pair -> Wg (HACC_ALL; keep x0/x1 through Phase 1c for early pEmpty)
    barWait(pFull, it & 1);
    uint32_t go8[4][4] = {};
    uint32_t af8[4][4] = {};
    uint32_t accH[32];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(pEmpty);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if (!PNORM && p.bfStats) { bfMoments16(x0, s0, q0); bfMoments16(x1, s1, q1); } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      if constexpr (!PNORM) {
        if (p.bfStats) {
          const float a0 = s0 * (1.f / gout90::C), a1 = s1 * (1.f / gout90::C);
          const float v0 = fmaf(q0, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q1, 1.f / gout90::C, -a1 * a1);
          if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
            s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
              s0 += a + b; s1 += c + d;
              q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
            q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
          }
        }
      }
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      if constexpr (PNORM) {
        float nMax1 = 0.f;
        pnorm16(go8, x0, x1, m0, m1, i0, i1, sGmG, sBtG, q, nMax1);
        if (!(nMax1 <= 8.f)) atomicExch(p.pvOvf, 1u);
      } else {
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
          const float a0 = fmaf(fmaf(zs::lo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(zs::hi(x0[nb]), i0, n0), gm.y, bt.y);
          const float c0 = fmaf(fmaf(zs::lo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(zs::hi(x1[nb]), i1, n1), gm.y, bt.y);
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2(a0, a1) << sh;
          go8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
        }
      }
      __half2 mxAll0 = __float2half2_rn(0.f), mxAll1 = __float2half2_rn(0.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8h(accH, go8, desc(su(sWg)));
      wgCommit();
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);

      // ---- Phase 1b: gate gathered tile -> Wout (HACC_ALL; tanh in-place in accH to avoid register spills)
      {
        const __half2 e8hgH2 = __float2half2_rn((4.f / AF3_GT3_GSC) * p.e8hg);
        const uint32_t e8hgU = *reinterpret_cast<const uint32_t*>(&e8hgH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
          mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
          uint32_t v0, v1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]),     "r"(e8hgU));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(e8hgU));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb])     : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb + 1]) : "r"(v1));
        }
        const __half2 finWg = __hmax2_nan(mxAll0, mxAll1);
        if (fl90::expCarry2(*reinterpret_cast<const uint32_t*>(&finWg)) & 0x80008000u) atomicExch(p.pvOvf, 1u);
        barWait(xFull + cw, it & 1);
#pragma unroll
        for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
        const float woutSc = fminf(0.25f, 32.f * p.e8io);
        const __half2 qH2 = __float2half2_rn(woutSc);
        const uint32_t qU = *reinterpret_cast<const uint32_t*>(&qH2);
        if ((TF ? true : p.x8 != 0)) {
          uint32_t e0[8], e1[8];
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1);
            uint32_t x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(x0w) : "r"(x0w), "r"(qU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(x1w) : "r"(x1w), "r"(qU));
            uint32_t g0, g1;
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(x0w), "r"(accH[2 * nb]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(x1w), "r"(accH[2 * nb + 1]));
            const int st = nb >> 2, hhi = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hhi]     |= e8x2h(g0) << sh;
            go8[st][2 * hhi + 1] |= e8x2h(g1) << sh;
          }
        } else {
          uint32_t xa[16], xb[16];
          ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t a0 = xa[nb], b0 = xb[nb];
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a0) : "r"(a0), "r"(qU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(b0) : "r"(b0), "r"(qU));
            uint32_t g0, g1;
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(a0), "r"(accH[2 * nb]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(b0), "r"(accH[2 * nb + 1]));
            const int st = nb >> 2, hhi = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hhi]     |= e8x2h(g0) << sh;
            go8[st][2 * hhi + 1] |= e8x2h(g1) << sh;
          }
        }
      }
      mxAll0 = __float2half2_rn(0.f); mxAll1 = __float2half2_rn(0.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8h(accH, go8, desc(su(sWout)));
      wgCommit();

      // ---- Phase 1c: residual onto in-reg pair -> store y into uXw (x0/x1 die BEFORE Phase 2 = 0 spills!), LN2 -> af8
      if ((TF ? true : p.x8 != 0) && it > 0) {
        // Confirm previous tile's blk=1 TMA store (uXw[8K..16K]) drained before stTile128 writes full 16K y!
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      wgWait0(); fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      float s20 = 0.f, s21 = 0.f, q20 = 0.f, q21 = 0.f;
      const float woutSc = fminf(0.25f, 32.f * p.e8io);
      const float e8ioEff = p.e8io / woutSc;
      const __half2 e8ioH2 = __float2half2_rn(e8ioEff);
      const uint32_t e8ioU = *reinterpret_cast<const uint32_t*>(&e8ioH2);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
        mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
        uint32_t v0, v1;
        if constexpr (zs::F16) {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(v0) : "r"(accH[2 * nb]),     "r"(e8ioU), "r"(x0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(e8ioU), "r"(x1[nb]));
        } else {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          v0 = zs::pk(fmaf(f0.x, e8ioEff, zs::lo(x0[nb])), fmaf(f0.y, e8ioEff, zs::hi(x0[nb])));
          v1 = zs::pk(fmaf(f1.x, e8ioEff, zs::lo(x1[nb])), fmaf(f1.y, e8ioEff, zs::hi(x1[nb])));
        }
        x0[nb] = v0; x1[nb] = v1;
        const float a = zs::lo(v0), b = zs::hi(v0), c = zs::lo(v1), d = zs::hi(v1);
        s20 += a + b; s21 += c + d;
        q20 = fmaf(a, a, fmaf(b, b, q20));
        q21 = fmaf(c, c, fmaf(d, d, q21));
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      s20 += __shfl_xor_sync(0xffffffffu, s20, 1); s20 += __shfl_xor_sync(0xffffffffu, s20, 2);
      s21 += __shfl_xor_sync(0xffffffffu, s21, 1); s21 += __shfl_xor_sync(0xffffffffu, s21, 2);
      q20 += __shfl_xor_sync(0xffffffffu, q20, 1); q20 += __shfl_xor_sync(0xffffffffu, q20, 2);
      q21 += __shfl_xor_sync(0xffffffffu, q21, 1); q21 += __shfl_xor_sync(0xffffffffu, q21, 2);
      if constexpr (!PNORM) {
        if (p.bfStats) {
          const float a0 = s20 * (1.f / gout90::C), a1 = s21 * (1.f / gout90::C);
          const float v0 = fmaf(q20, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q21, 1.f / gout90::C, -a1 * a1);
          if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
            s20 = s21 = q20 = q21 = 0.f;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
              s20 += a + b; s21 += c + d;
              q20 = fmaf(a, a, q20); q20 = fmaf(b, b, q20); q21 = fmaf(c, c, q21); q21 = fmaf(d, d, q21);
            }
            s20 += __shfl_xor_sync(0xffffffffu, s20, 1); s20 += __shfl_xor_sync(0xffffffffu, s20, 2);
            s21 += __shfl_xor_sync(0xffffffffu, s21, 1); s21 += __shfl_xor_sync(0xffffffffu, s21, 2);
            q20 += __shfl_xor_sync(0xffffffffu, q20, 1); q20 += __shfl_xor_sync(0xffffffffu, q20, 2);
            q21 += __shfl_xor_sync(0xffffffffu, q21, 1); q21 += __shfl_xor_sync(0xffffffffu, q21, 2);
          }
        }
      }
      const float m20 = s20 * (1.f / gout90::C), m21 = s21 * (1.f / gout90::C);
      const float i20 = rsqrtf(fmaxf(fmaf(q20, 1.f / gout90::C, -m20 * m20), 0.f) + p.eps);
      const float i21 = rsqrtf(fmaxf(fmaf(q21, 1.f / gout90::C, -m21 * m21), 0.f) + p.eps);
      if constexpr (PNORM) {
        float nMax2 = 0.f;
        pnorm16(af8, x0, x1, m20, m21, i20, i21, sGmT, sBtT, q, nMax2);
        if (!(nMax2 <= 8.f)) atomicExch(p.pvOvf, 1u);
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(af8[st]);
      } else {
        const float n20 = -m20 * i20, n21 = -m21 * i21;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int nb = 4 * st + k;
            const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
            const float a0 = fmaf(fmaf(zs::lo(x0[nb]), i20, n20), gm.x, bt.x), a1 = fmaf(fmaf(zs::hi(x0[nb]), i20, n20), gm.y, bt.y);
            const float c0 = fmaf(fmaf(zs::lo(x1[nb]), i21, n21), gm.x, bt.x), c1 = fmaf(fmaf(zs::hi(x1[nb]), i21, n21), gm.y, bt.y);
            const int hh = (k >> 1) & 1, sh = 16 * (k & 1);
            af8[st][2 * hh]     |= e8x2(a0, a1) << sh;
            af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
          }
          fenceR4(af8[st]);
        }
      }
      const __half2 finAll = __hmax2_nan(mxAll0, mxAll1);
      if (fl90::expCarry2(*reinterpret_cast<const uint32_t*>(&finAll)) & 0x80008000u) atomicExch(p.pvOvf, 1u);
    }

    // ---- Phase 2: PairTransition (HACC_ALL: W1 2x m64n128k32.f16 + resident W2 -> accH[32])
    {
      const float inv1Eff = (16.f / AF3_GT3_TSC) * p.inv1;
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const __half2 hinv1H2 = __float2half2_rn(0.5f * inv1Eff);
      const __half2 inv14H2 = __float2half2_rn(w2Sc * inv1Eff);
      const uint32_t hinv1U = *reinterpret_cast<const uint32_t*>(&hinv1H2);
      const uint32_t inv14U = *reinterpret_cast<const uint32_t*>(&inv14H2);
      __half2 mxPv0 = __float2half2_rn(0.f), mxPv1 = __float2half2_rn(0.f);
      uint32_t wide[32], hfA[4] = {0u, 0u, 0u, 0u}, hfB[4] = {0u, 0u, 0u, 0u};
      const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
      auto act4 = [&](const uint32_t* ab, uint32_t (&out)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            uint32_t r = 0u;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int e = 4 * hh + 2 * c + side;
              uint32_t qv, uv, th, rv, pv;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(ab[e]), "r"(hinv1U));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(ab[8 + e]), "r"(inv14U));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
              const __half2 av = __habs2(*reinterpret_cast<const __half2*>(&pv));
              if (hh == 0) mxPv0 = __hmax2_nan(mxPv0, av); else mxPv1 = __hmax2_nan(mxPv1, av);
              r |= e8x2h(pv) << (16 * c);
            }
            out[2 * hh + side] = r;
          }
        }
      };
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t ph = (uint32_t)(j & 1);
        const uint64_t d3 = desc(sW2 + (uint32_t)j * 16384u);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll
        for (int H = 0; H < 2; ++H) {
          barWait(wFull + H, ph);
          const uint64_t dw = desc(sW1 + (uint32_t)H * 16384u);
          const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
          wgFence();
          mma128e8hz<0>(wide, af8[0], lo, hi); mma128e8h<32>(wide, af8[1], lo, hi);
          mma128e8h<64>(wide, af8[2], lo, hi); mma128e8h<96>(wide, af8[3], lo, hi);
          wgCommit();
          wgWait0(); fenceR32(wide); fenceR4(hfA); fenceR4(hfB);
          __syncwarp(); if (lane == 0) barArrive(wEmpty + H);
          act4(wide, hfA);
          fenceR4(hfA);
          if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
          wgFence();
          if (H == 0) downFirstE8h0(accH, hfA, lo3, hi3, j);
          else        mma128e8h<64>(accH, hfA, lo3, hi3);
          wgCommit();
          act4(wide + 16, hfB);
          fenceR4(hfB);
          wgFence();
          if (H == 0) mma128e8h<32>(accH, hfB, lo3, hi3);
          else        mma128e8h<96>(accH, hfB, lo3, hi3);
          wgCommit();
        }
      }
      wgWait0(); fenceR32(accH); fenceR4(hfA); fenceR4(hfB);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        mxPv0 = __hmax2_nan(mxPv0, absH2g(accH[2 * nb]));
        mxPv1 = __hmax2_nan(mxPv1, absH2g(accH[2 * nb + 1]));
      }
      const __half2 finPv = __hmax2_nan(mxPv0, mxPv1);
      if (fl90::expCarry2(*reinterpret_cast<const uint32_t*>(&finPv)) & 0x80008000u) atomicExch(p.pvOvf, 1u);
    }

    // ---- Phase 3: HACC_ALL residual onto y -> pair_4 TMA store (L2::evict_first) + LN_tin + LNH -> fa8
    int wiwE = warp & 3, lnE = lane;
    asm volatile("" : "+r"(wiwE), "+r"(lnE));
    const int gE = lnE >> 2, qE = lnE & 3;
    bool isEdge; int ar = 0, b0 = 0;
    tileOf(tIdx, isEdge, ar, b0);
    const int rowI0 = p.a0 + ar;
    int rowI = rowI0, jA = b0 + 16 * wiwE + gE;
    if constexpr (EDGE) {
      if (isEdge) {
        rowI = rowI0 + (p.er == 2 ? (wiwE >> 1) : wiwE);
        jA   = b0 + (p.er == 2 ? 16 * (wiwE & 1) : 0) + gE;
      }
    }
    const int jB = jA + 8;
    uint32_t fa8[4][4];
    float la[2][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const float inv2Eff = (4.f * p.inv2) / w2Sc;
      const __half2 inv2H2 = __float2half2_rn(inv2Eff);
      const uint32_t inv2U = *reinterpret_cast<const uint32_t*>(&inv2H2);
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int nb0 = 2 * ks, nb1 = 2 * ks + 1;
        if constexpr (zs::F16) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb0]) : "r"(accH[2 * nb0]),     "r"(inv2U));
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb0]) : "r"(accH[2 * nb0 + 1]), "r"(inv2U));
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb1]) : "r"(accH[2 * nb1]),     "r"(inv2U));
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb1]) : "r"(accH[2 * nb1 + 1]), "r"(inv2U));
        } else {
          const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb0]));
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb0 + 1]));
          const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb1]));
          const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb1 + 1]));
          x0[nb0] = zs::pk(fmaf(f00.x, inv2Eff, zs::lo(x0[nb0])), fmaf(f00.y, inv2Eff, zs::hi(x0[nb0])));
          x1[nb0] = zs::pk(fmaf(f01.x, inv2Eff, zs::lo(x1[nb0])), fmaf(f01.y, inv2Eff, zs::hi(x1[nb0])));
          x0[nb1] = zs::pk(fmaf(f10.x, inv2Eff, zs::lo(x0[nb1])), fmaf(f10.y, inv2Eff, zs::hi(x0[nb1])));
          x1[nb1] = zs::pk(fmaf(f11.x, inv2Eff, zs::lo(x1[nb1])), fmaf(f11.y, inv2Eff, zs::hi(x1[nb1])));
        }
        const float a0 = zs::lo(x0[nb0]), a1 = zs::hi(x0[nb0]), a2 = zs::lo(x0[nb1]), a3 = zs::hi(x0[nb1]);
        const float b0v = zs::lo(x1[nb0]), b1v = zs::hi(x1[nb0]), b2v = zs::lo(x1[nb1]), b3v = zs::hi(x1[nb1]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0v + b1v) + (b2v + b3v);
        vb = fmaf(b0v, b0v, fmaf(b1v, b1v, fmaf(b2v, b2v, fmaf(b3v, b3v, vb))));
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        const uint64_t pOutPol = goutL2Pol(p.pOutProp);
        const CUtensorMap* mpStore = &p.mp;
        if constexpr (EDGE) { if (isEdge) mpStore = &p.mpEdge; }
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(mpStore, uXw + sl * 8192, 64 * sl, b0, rowI0, pOutPol);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }

      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float meanA = sa * (1.f / gout90::C), meanB = sb * (1.f / gout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / gout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / gout90::C)), 0.f) + 1e-5f);
      uint32_t fa[8][4];
      if constexpr (PNORM) {
        const uint32_t rAh = packH(rA, rA), rBh = packH(rB, rB);
        const float2 rAf = __half22float2(*reinterpret_cast<const __half2*>(&rAh));
        const float2 rBf = __half22float2(*reinterpret_cast<const __half2*>(&rBh));
        const float shA = -meanA * rAf.x, shB = -meanB * rBf.x;
        if (!(fmaxf(fabsf(shA), fabsf(shB)) <= 8.f)) atomicExch(p.pvOvf, 1u);
        const uint32_t mArAh = packH(shA + 0.25f, shA + 0.25f), mBrBh = packH(shB + 0.25f, shB + 0.25f);
        if (!(TF ? true : p.lnhW != nullptr)) {
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0, b0, a1, b1;
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a0) : "r"(x0[2 * ks]),     "r"(rAh), "r"(mArAh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(b0) : "r"(x1[2 * ks]),     "r"(rBh), "r"(mBrBh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a1) : "r"(x0[2 * ks + 1]), "r"(rAh), "r"(mArAh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(b1) : "r"(x1[2 * ks + 1]), "r"(rBh), "r"(mBrBh));
            fa[ks][0] = e8x2h(a0); fa[ks][1] = e8x2h(b0); fa[ks][2] = e8x2h(a1); fa[ks][3] = e8x2h(b1);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][0]) : "r"(x0[2 * ks]),     "r"(rAh), "r"(mArAh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][1]) : "r"(x1[2 * ks]),     "r"(rBh), "r"(mBrBh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][2]) : "r"(x0[2 * ks + 1]), "r"(rAh), "r"(mArAh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][3]) : "r"(x1[2 * ks + 1]), "r"(rBh), "r"(mBrBh));
          }
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            uint32_t w[16];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 v = __ldg(p.lnhW + (nb * 4 + u) * 32 + (gE * 4 + qE));
              w[4 * u + 0] = v.x; w[4 * u + 1] = v.y; w[4 * u + 2] = v.z; w[4 * u + 3] = v.w;
            }
            la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                           : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                           : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
          }
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) fa[ks][r] = e8x2h(fa[ks][r]);
        }
      } else {
        const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
        if (!(TF ? true : p.lnhW != nullptr)) {
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            fa[ks][0] = e8x2(fmaf(zs::lo(x0[2 * ks]),     rA, mArA), fmaf(zs::hi(x0[2 * ks]),     rA, mArA));
            fa[ks][1] = e8x2(fmaf(zs::lo(x1[2 * ks]),     rB, mBrB), fmaf(zs::hi(x1[2 * ks]),     rB, mBrB));
            fa[ks][2] = e8x2(fmaf(zs::lo(x0[2 * ks + 1]), rA, mArA), fmaf(zs::hi(x0[2 * ks + 1]), rA, mArA));
            fa[ks][3] = e8x2(fmaf(zs::lo(x1[2 * ks + 1]), rB, mBrB), fmaf(zs::hi(x1[2 * ks + 1]), rB, mBrB));
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            fa[ks][0] = packH(fmaf(zs::lo(x0[2 * ks]),     rA, mArA), fmaf(zs::hi(x0[2 * ks]),     rA, mArA));
            fa[ks][1] = packH(fmaf(zs::lo(x1[2 * ks]),     rB, mBrB), fmaf(zs::hi(x1[2 * ks]),     rB, mBrB));
            fa[ks][2] = packH(fmaf(zs::lo(x0[2 * ks + 1]), rA, mArA), fmaf(zs::hi(x0[2 * ks + 1]), rA, mArA));
            fa[ks][3] = packH(fmaf(zs::lo(x1[2 * ks + 1]), rB, mBrB), fmaf(zs::hi(x1[2 * ks + 1]), rB, mBrB));
          }
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            uint32_t w[16];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 v = __ldg(p.lnhW + (nb * 4 + u) * 32 + (gE * 4 + qE));
              w[4 * u + 0] = v.x; w[4 * u + 1] = v.y; w[4 * u + 2] = v.z; w[4 * u + 3] = v.w;
            }
            la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                           : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                           : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
          }
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) fa[ks][r] = e8x2h(fa[ks][r]);
        }
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = fa[2 * jj][0]     | (fa[2 * jj][2]     << 16);
        fa8[jj][1] = fa[2 * jj][1]     | (fa[2 * jj][3]     << 16);
        fa8[jj][2] = fa[2 * jj + 1][0] | (fa[2 * jj + 1][2] << 16);
        fa8[jj][3] = fa[2 * jj + 1][1] | (fa[2 * jj + 1][3] << 16);
      }
    }

    // ---- Phase 4: Next-block outgoing tin90 (4x m64n128k32.f16 via WR_O 2-pass ring) + overlapped LNH STGs
    float mA = 0.f, mB = 0.f;
    if (TF ? true : !p.mask) {
      mA = (rowI < p.n && jA < p.n) ? 1.f : 0.f;
      mB = (rowI < p.n && jB < p.n) ? 1.f : 0.f;
    } else if (rowI < p.n) {
      if (jA < p.n) mA = p.mask[(size_t)rowI * p.n + jA];
      if (jB < p.n) mB = p.mask[(size_t)rowI * p.n + jB];
    }
    if (p.multSqrt) {
      if (jA < p.n) mA *= __ldg(p.multSqrt + jA);
      if (jB < p.n) mB *= __ldg(p.multSqrt + jB);
    }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
    uint32_t dK[4] = {0u, 0u, 0u, 0u};
    if constexpr (I8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = mA > 0.f ? fa8[jj][0] : 0u; fa8[jj][2] = mA > 0.f ? fa8[jj][2] : 0u;
        fa8[jj][1] = mB > 0.f ? fa8[jj][1] : 0u; fa8[jj][3] = mB > 0.f ? fa8[jj][3] : 0u;
      }
      uint32_t dS = ((uint32_t)rowI * 0x9E3779B1u) ^ ((uint32_t)jA * 0x85EBCA77u) ^ ((uint32_t)lnE * 0xC2B2AE3Du);
      dS ^= (fa8[0][0] ^ fa8[2][1]) * 0x27D4EB2Fu;
      dS ^= dS >> 15; dS *= 0x2C1B3C6Du; dS ^= dS >> 12; dS *= 0x297A2D39u; dS ^= dS >> 15;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if constexpr (I8T > 0) {
          constexpr uint32_t kNM = I8T == 2 ? 0x00030003u : (I8T == 3 ? 0x00070007u : 0x000f000fu);
          constexpr uint32_t kBS = I8T == 2 ? 0x65846584u : (I8T == 3 ? 0x65886588u : 0x65906590u);
          dK[m] = ((dS >> (4 * m)) & kNM) | kBS;
        } else {
          const uint32_t u = ((dS * (0x9E3779B1u + 0x3C6EF372u * (uint32_t)m)) & 0x03ff03ffu) | 0x64006400u;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(dK[m]) : "r"(u), "r"(0x142b142bu), "r"(0xd800d800u));
        }
      }
    }

    auto planes64H = [&](auto pcTag, const uint32_t* hacc, uint32_t uDst) __attribute__((always_inline)) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      const uint32_t mrow = lnE & 7, mch = mrow >> 1;
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
      auto gateI8H = [](uint32_t p2, uint32_t g2, uint32_t hs, uint32_t dc) -> uint32_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hs));
        asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(tv), "r"(0x38003800u));
        if constexpr (I8T > 0) {
          constexpr uint32_t kSL = I8T == 2 ? 0x5bc05bc0u : (I8T == 3 ? 0x5b805b80u : 0x5b005b00u);
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(kSL), "r"(dc));
        } else {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(0x5be75be7u), "r"(dc));
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(0x66006600u));
        }
        return r;
      };
      if constexpr (I8) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t hs = sHs[16 * pc + 4 * m + qE];
          const uint32_t rA = gateI8H(hacc[2 * m],     hacc[2 * (m + 4)],     hs, dK[m]);
          const uint32_t rB = gateI8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hs, dK[m ^ 1]);
          wAB[m] = (I8T > 0) ? (__byte_perm(rA, rB, 0x6420u) & (I8T == 2 ? 0xfcfcfcfcu : (I8T == 3 ? 0xf8f8f8f8u : 0xf0f0f0f0u))) : __byte_perm(rA, rB, 0x6420u);
        }
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint16_t eA = gateE8H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA);
          const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
          wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
        }
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lnE >> 3) + mch) ^ (4u * (mrow & 1));
      uint32_t col16 = (uint32_t)wiwE ^ ((ch >> 1) & 3u);
      if constexpr (EDGE) { if (isEdge) col16 = (uint32_t)wiwE; }
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * col16 + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uDst + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (elect && valid) {
          const CUtensorMap *maUse = &p.ma, *mbUse = &p.mb;
          if constexpr (EDGE) { if (isEdge) { maUse = &p.maEdge; mbUse = &p.mbEdge; } }
          store3(maUse, uDst,         b0, rowI0, 64 * blk);
          store3(mbUse, uDst + 4096u, b0, rowI0, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    const uint64_t dw0 = desc(su(smem + L::WR_O)), dw1 = desc(su(smem + L::WR_O) + 16384u);
    const uint32_t lo0 = (uint32_t)dw0, hi0 = (uint32_t)(dw0 >> 32);
    const uint32_t lo1 = (uint32_t)dw1, hi1 = (uint32_t)(dw1 >> 32);
    uint32_t accBH[32];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    auto prod128 = [&](uint32_t (&d)[32], uint32_t lo, uint32_t hi) __attribute__((always_inline)) {
      wgFence();
      mma128e8hz<0>(d, fa8[0], lo, hi); mma128e8h<32>(d, fa8[1], lo, hi);
      mma128e8h<64>(d, fa8[2], lo, hi); mma128e8h<96>(d, fa8[3], lo, hi);
      wgCommit();
    };
    // Pass tp=0 (blk=0, channels 0..63 -> uXw + 8192; frees uXw[0..8K] immediately for it+1's strided pt.mx prefetch!)
    barWait(wFull + 0, 0);
    prod128(accH, lo0, hi0);
    barWait(wFull + 1, 0);
    prod128(accBH, lo1, hi1);
    // Overlap LNH global stores behind tp=0 W_tin WGMMAs!
    if ((TF ? true : p.lnhW != nullptr) && valid && rowI < p.n) {
      const size_t lnhP = (size_t)stPlPitch(p.lnhStride, p.n);     // (fable: the plane's row pitch, see stPlPitch)
      const size_t posA = (size_t)rowI * lnhP + jA;
      const size_t posB = (size_t)rowI * lnhP + jB;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        if ((TF ? true : p.lnhHalf != 0)) {
          half* o = reinterpret_cast<half*>(p.lnhOut) + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
          if (jA < p.n) { o[posA] = __float2half_rn(la[nb][0]); o[(size_t)p.lnhStride + posA] = __float2half_rn(la[nb][1]); }
          if (jB < p.n) { o[posB] = __float2half_rn(la[nb][2]); o[(size_t)p.lnhStride + posB] = __float2half_rn(la[nb][3]); }
        } else {
          float* o = p.lnhOut + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
          if (jA < p.n) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
          if (jB < p.n) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
        }
      }
    }
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    if (elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if ((TF ? true : p.x8 != 0) && it + 1 < nIter) {
        bool nextValid;
        const int nextT = tileAt(it + 1, cw, nextValid);
        if (!nar || nextValid) loadX(nextT);
      }
    }
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 0>{}, accH, uXw + 8192u);
    planes64H(std::integral_constant<int, 1>{}, accH + 16, uXw + 8192u);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
    if constexpr (P4OV) {
      // Overlap tp=1 first W_tin WGMMA (accH is dead after planes64H(1)) with blk=0 planes64H(2,3) + TMA store.
      barWait(wFull + 0, 1);
      prod128(accH, lo0, hi0);
      planes64H(std::integral_constant<int, 2>{}, accBH, uXw + 8192u);
      planes64H(std::integral_constant<int, 3>{}, accBH + 16, uXw + 8192u);
      barWait(wFull + 1, 1);
      prod128(accBH, lo1, hi1);
    } else {
      // Run blk=0 pc=2,3 + TMA store BEFORE waiting wFull+0(1) so warp 2 gets ~800 cycles to prefetch tp=1!
      planes64H(std::integral_constant<int, 2>{}, accBH, uXw + 8192u);
      planes64H(std::integral_constant<int, 3>{}, accBH + 16, uXw + 8192u);
      // Pass tp=1 (blk=1, channels 64..127 -> uXw + 8192)
      barWait(wFull + 0, 1);
      prod128(accH, lo0, hi0);
      barWait(wFull + 1, 1);
      prod128(accBH, lo1, hi1);
    }
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    // Drain blk=0's bulk_group TMA store (mbarrier TMA load into uXw+0 is unaffected!) before staging blk=1 into uXw+8192.
    if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 4>{}, accH, uXw + 8192u);
    planes64H(std::integral_constant<int, 5>{}, accH + 16, uXw + 8192u);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 6>{}, accBH, uXw + 8192u);
    planes64H(std::integral_constant<int, 7>{}, accBH + 16, uXw + 8192u);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
