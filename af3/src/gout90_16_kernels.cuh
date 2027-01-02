// gout90_16_kernels.cuh - goutTrans3F16K, goutTrans3Tin16K bodies. Included inside namespace gout90.
#pragma once
// ---- goutTrans3F16K (NEON): pure-16-bit WPACK+FOLD on THREE consumer warpgroups (192 rows/CTA, -33% weight reads & waves).
// Uses chainRS64h (m64n64k16.f16, 16 regs) or AB128 (m64n128k16.f16, 8 wgmmas, 0.5*gate|up) for W1 and either f32 or f16 (HACC_W2) for W2.
// GFOLD (ChatGPT's idea, claude #951, level 2): the gate's LayerNorm scale and offset folded into Wg (foldZeroSumRows, 0.25 on every
// normalised value, as goutgGin90K reads the same gate) - no scale / offset loads and one fma a value fewer. p.mwg: 128 rows from row 0.
template <typename PT, bool HACC_W2 = false, bool PP3 = false, bool KEEP_Y = false, bool AB128 = false, bool GFOLD = false, bool LNTR = false, bool GATH8 = false, bool BOTH = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3F16K(const __grid_constant__ PT p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = 3;
  // (BOTH, fable #1237 K2: z + row attention + column attention from ONE copy of the pair, then the transition. Both gates come from this
  //  kernel's LN(z); the column Wg and Wout are four more 16 KB chunks in front of every tile round's W1 / W2 chunks in the weight ring.)
  constexpr int PRE = BOTH ? 4 : 0, NCH = NHC * PER + PRE;
  static_assert(!BOTH || (GATH8 && GFOLD && HACC_W2 && AB128 && PP3), "BOTH: the 16a2 packed form only");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // (fable: goutTrans3K's narrow last round - see there. Only the instance whose barrier walk is mirrored below may narrow.)
  constexpr bool NARROW_OK = PP3 && AB128 && HACC_W2;
  const bool nar = NARROW_OK && p.narrow != 0;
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

  if (!GFOLD && tid < gout90::C) { sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid]; }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, GFOLD ? 0 : 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, GFOLD ? 0 : 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); return; }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t q = ut / d;
    ar = (int)q; b0 = (int)(ut - q * d) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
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
                  for (int sl = 0; sl < 2; ++sl) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                  }
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
                }
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
          }
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NCH;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w % L::NSLOT); const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        tma3(dst, &p.m1, wFull + s, 0, (int)(w % (uint32_t)NCH) * 128);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (a warpgroup without a tile in the block's last item: every wait, turn and arrival of the item below, in its order,
        //  and nothing else - no X load (xFull + cw is not used again), no products, no store)
        barWait(pFull, it & 1);
        __syncwarp();
        if (lane == 0) barArrive(pEmpty);
        const int nextCwI = (cw == 2) ? 0 : (cw + 1);
        if constexpr (BOTH) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            barWait(wFull + (int)(w % L::NSLOT), (w / L::NSLOT) & 1);
            barWait(wFull + (int)((w + 1) % L::NSLOT), ((w + 1) / L::NSLOT) & 1);
            __syncwarp();
            if (lane == 0) { barArrive(wEmpty + (int)(w % L::NSLOT)); barArrive(wEmpty + (int)((w + 1) % L::NSLOT)); }
            w += 2;
          }
        }
#pragma unroll 1
        for (int j = 0; j < NHC; ++j) {
          const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
          barWait(wFull + s1, (w / L::NSLOT) & 1);
          if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
          __syncwarp();
          if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          w += 3;
        }
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
        barSync(1 + cw);
        continue;
      }
    }
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (GATH8) {
        barExpect(xFull + cw, BOTH ? 16384 : 8192);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            tma3LoadHint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
            if constexpr (BOTH) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (r >= p.er) break;
                tma3LoadHint(uXw + 8192u + (uint32_t)(r * (p.er == 2 ? 4096 : 2048)), &p.m1e, xFull + cw, 0, p.a0 + ar + r, b0, xPol);
              }
            }
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          if constexpr (BOTH) tma3LoadHint(uXw + 8192u, &p.m2, xFull + cw, 0, p.a0 + ar, b0, xPol);
        }
      } else {
        barExpect(xFull + cw, L::HTILE);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol); }
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
        }
      }
    }
    barWait(pFull, it & 1);
    constexpr bool KEEP_P16 = KEEP_Y || (HACC_W2 && AB128);
    uint32_t af[8][4];
    uint32_t y0[KEEP_P16 ? 16 : 1], y1[KEEP_P16 ? 16 : 1];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      if constexpr (KEEP_P16) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { y0[nb] = x0[nb]; y1[nb] = x1[nb]; }
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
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
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (GFOLD) {
          af[nb >> 1][(nb & 1) * 2]     = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0 + 0.25f)), fmaf(zs::hi(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0 + 0.25f))));
          af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1 + 0.25f)), fmaf(zs::hi(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1 + 0.25f))));
        } else {
        const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(zs::lo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(zs::hi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(zs::lo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(zs::hi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    }
    float acc[64];
    uint32_t accH[32];
    uint32_t accC[BOTH ? 32 : 1];
    uint32_t af2[BOTH ? 8 : 1][4];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (BOTH) barWait(wFull + (int)(w % L::NSLOT), (w / L::NSLOT) & 1);
    wgFence();
    {
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    if constexpr (BOTH) {
      // (the column gate: the same LN(z) fragments against the column Wg, K halves in ring chunks 0 and 1 of this round)
      const uint32_t sWr = su(smem + L::WR_O);
      const int c1 = (int)(w % L::NSLOT), c2 = (int)((w + 1) % L::NSLOT);
      const uint64_t d1 = desc(sWr + c1 * 16384);
      const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
      mmaRS128h0<0>(accC, af[0], l1, h1); mmaRS128h<32>(accC, af[1], l1, h1); mmaRS128h<64>(accC, af[2], l1, h1); mmaRS128h<96>(accC, af[3], l1, h1);
      wgCommit();
      barWait(wFull + c2, ((w + 1) / L::NSLOT) & 1);
      const uint64_t d2 = desc(sWr + c2 * 16384);
      const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
      wgFence();
      mmaRS128h<0>(accC, af[4], l2, h2); mmaRS128h<32>(accC, af[5], l2, h2); mmaRS128h<64>(accC, af[6], l2, h2); mmaRS128h<96>(accC, af[7], l2, h2);
    }
    wgCommit();
    wgWait0();
    if constexpr (HACC_W2) fenceR32(accH);
    else fenceF(acc);
    if constexpr (BOTH) {
      fenceR32(accC);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + (int)(w % L::NSLOT)); barArrive(wEmpty + (int)((w + 1) % L::NSLOT)); }
      w += 2;
      barWait(wFull + (int)(w % L::NSLOT), (w / L::NSLOT) & 1);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      if constexpr (BOTH) {
        // (column output at uXw gated by accC -> af2; row output at uXw + 8192 gated by accH -> af; e4m3 storage, decoded to f16 first)
        barWait(xFull + cw, it & 1);
        const __half2 hh = __float2half2_rn(lnS<LNTR>(0.5f));
        uint32_t e0[8], e1[8];
        ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t v0, v1, t0, t1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accC[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accC[2 * nb + 1]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
          const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
          af2[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
          af2[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
        }
        ldTile128E8Raw(e0, e1, uXw + 8192u, wiw, ln);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t v0, v1, t0, t1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
          const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
          af[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
          af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
        }
      } else if constexpr (HACC_W2 && !EDGE) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t v0, v1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb + 1]) : "r"(v1));
        }
        barWait(xFull + cw, it & 1);
        const __half2 hh = __float2half2_rn(lnS<LNTR>(0.5f));
        if constexpr (GATH8) {
          uint32_t e0[8], e1[8];
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[2 * nb]), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]), h1);
            af[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        } else {
          uint32_t xa[16], xb[16];
          ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[2 * nb]), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]), h1);
            af[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        }
      } else {
        barWait(xFull + cw, it & 1);
        const __half2 hh = __float2half2_rn(lnS<LNTR>(0.5f));
        if constexpr (GATH8) {
          uint32_t e0[8], e1[8];
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t v0, v1, t0, t1;
            if constexpr (HACC_W2) {
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
            } else {
              v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
              v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
            }
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
            af[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        } else {
          uint32_t xa[16], xb[16];
          ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t v0, v1, t0, t1;
            if constexpr (HACC_W2) {
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
            } else {
              v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
              v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
            }
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
            af[nb >> 1][(nb & 1) * 2] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    if constexpr (BOTH) {
      const uint32_t sWr = su(smem + L::WR_O);
      const int c3 = (int)(w % L::NSLOT), c4 = (int)((w + 1) % L::NSLOT);
      const uint64_t d3 = desc(sWr + c3 * 16384);
      const uint32_t l3 = (uint32_t)d3, h3 = (uint32_t)(d3 >> 32);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af2[e]);
      mmaRS128h<0>(accH, af2[0], l3, h3); mmaRS128h<32>(accH, af2[1], l3, h3); mmaRS128h<64>(accH, af2[2], l3, h3); mmaRS128h<96>(accH, af2[3], l3, h3);
      wgCommit();
      barWait(wFull + c4, ((w + 1) / L::NSLOT) & 1);
      const uint64_t d4 = desc(sWr + c4 * 16384);
      const uint32_t l4 = (uint32_t)d4, h4 = (uint32_t)(d4 >> 32);
      wgFence();
      mmaRS128h<0>(accH, af2[4], l4, h4); mmaRS128h<32>(accH, af2[5], l4, h4); mmaRS128h<64>(accH, af2[6], l4, h4); mmaRS128h<96>(accH, af2[7], l4, h4);
    }
    wgCommit();
    wgWait0();
    if constexpr (HACC_W2) fenceR32(accH);
    else fenceF(acc);
    if constexpr (BOTH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af2[e]);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + (int)(w % L::NSLOT)); barArrive(wEmpty + (int)((w + 1) % L::NSLOT)); }
      w += 2;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P16) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (HACC_W2) {
          if constexpr (zs::F16) {
            const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            v0 = *reinterpret_cast<const uint32_t*>(&h0);
            v1 = *reinterpret_cast<const uint32_t*>(&h1);
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            v0 = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
            v1 = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
          }
        } else {
          v0 = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          v1 = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
        }
        x0[nb] = v0; x1[nb] = v1;
        if constexpr (KEEP_P16) { y0[nb] = v0; y1[nb] = v1; }
        s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
        q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
        q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
      }
      if constexpr (!KEEP_P16) {
        __syncwarp();
        stTile128(uXw, x0, x1, wiw, ln);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0)), fmaf(zs::hi(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0))));
        af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1)), fmaf(zs::hi(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1))));
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      const uint32_t sWu = su(smem + L::WR_O);
      const int nextCw = (cw == 2) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
        uint32_t hf[4][4];
        if constexpr (AB128) {
          uint32_t ab[32];
          barWait(wFull + s1, (w / L::NSLOT) & 1);
          if constexpr (PP3) {
            if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          }
          const uint64_t d1 = desc(sWu + s1 * 16384);
          const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
          wgFence();
          mmaRS128h0<0>(ab, af[0], l1, h1); mmaRS128h<32>(ab, af[1], l1, h1);
          mmaRS128h<64>(ab, af[2], l1, h1);  mmaRS128h<96>(ab, af[3], l1, h1);
          wgCommit();
          if constexpr (!IS_FIRST) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          const uint64_t d2 = desc(sWu + s2 * 16384);
          const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
          wgFence();
          mmaRS128h<0>(ab, af[4], l2, h2);  mmaRS128h<32>(ab, af[5], l2, h2);
          mmaRS128h<64>(ab, af[6], l2, h2); mmaRS128h<96>(ab, af[7], l2, h2);
          wgCommit();
          if constexpr (PP3) {
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          }
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s1);
          wgWait0();
          fenceR32(ab);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              uint32_t h = ab[e2], t, sh;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh) : "r"(h), "r"(t));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh), "r"(ab[16 + e2]));
            }
          }
        } else {
          uint32_t ah[16], bh[16];
          barWait(wFull + s1, (w / L::NSLOT) & 1);
          if constexpr (PP3) {
            if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          }
          wgFence();
          chainRS64h(ah, af, desc(sWu + s1 * 16384));
          wgCommit();
          if constexpr (!IS_FIRST) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          wgFence();
          chainRS64h(bh, af, desc(sWu + s2 * 16384));
          wgCommit();
          if constexpr (PP3) {
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          }
          wgWait1();
          fenceR16(ah);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s1);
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
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
            }
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (HACC_W2) {
            if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
            else { mmaRS128h<0>(accH, hf[0], lo, hi); }
            mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
          } else {
            downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
          }
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        w += 3;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
      wgWait0();
      if constexpr (HACC_W2) fenceR32(accH);
      else fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P16) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uXw, wiwE, lnE);
        __syncwarp();
      }
      uint32_t ovf = 0u;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (HACC_W2) {
          if constexpr (zs::F16) {
            const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            x0[nb] = *reinterpret_cast<const uint32_t*>(&h0);
            x1[nb] = *reinterpret_cast<const uint32_t*>(&h1);
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            x0[nb] = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
            x1[nb] = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
          }
          ovf |= zs::nonfinite2(x0[nb]) | zs::nonfinite2(x1[nb]);
        } else {
          x0[nb] = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      if constexpr (HACC_W2) { if (valid && (ovf & 0x80008000u)) atomicExch(p.pvOvf, 1u); }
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
              for (int sl = 0; sl < 2; ++sl) {
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3StoreHint(&p.mpEdge, uXw + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol); }
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3StoreHint(&p.mp, uXw + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- Track G2 (AF3_GT_TIN16=1): goutTrans3Tin16K<LNTR, GATH8, BOTH> — 100% FP16 HGMMA (0 QGMMA!) row-dealt
//      goutTrans3F16K (HACC_W2 + PP3 + AB128 + GFOLD, supporting C354 BOTH=true AF3_ROWCOL1=1 and BOTH=false)
//      fused with inline LNH (single-track pair logits) + next block's outgoing 16-bit tin90 (BF16 a16/b16
//      planes with HALF_G + optional PTRIM16 + LNTR).
//      Fits inside LayT3's exact 231,552 B SMEM (0 extra bytes): Warp 2 streams PRE (=4 if BOTH else 0) col
//      Wg/Wout slabs + 24 W1/W2 slabs from p.m1 (getBothRing=28 or getF16Ring(2)=24) + 8 W_tin slabs from
//      p.mwtin (tin90::packed4iFolded64<true>) = 36 (BOTH) or 32 (!BOTH) slabs/triple (both % NSLOT == 0)
//      through the existing 4-slot 64 KiB WR_O ring.
template <bool LNTR = false, bool GATH8 = false, bool BOTH = false, int PK = 0>   // (PK, #2148: 1 = row output in head planes, 11 = row and column)
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3Tin16K(const __grid_constant__ ParamsTTin16 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  static_assert(PK == 0 || ((PK == 1 || PK == 11) && GATH8 && BOTH));
  constexpr int NHC = tr90::I / tr90::BH;         // 8 hidden chunks of 64
  constexpr int PRE = BOTH ? 4 : 0;               // 4 col Wg/Wout slabs when BOTH=true (C354 #1237 K2)
  constexpr int SLABS_M1 = PRE + NHC * 3;         // 28 (BOTH, getBothRing) or 24 (!BOTH, getF16Ring(2))
  constexpr int SLABS_IT = SLABS_M1 + 8;          // 36 (BOTH) or 32 (!BOTH) slabs/triple (both % NSLOT == 0)
  static_assert(SLABS_IT % L::NSLOT == 0, "goutTrans3Tin16K slabs per iter must be multiple of NSLOT");
  static_assert(L::SMEM <= 232448, "goutTrans3Tin16K shared memory");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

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
  auto tileOf = [&](int t, int& ar, int& b0) __attribute__((always_inline)) {
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t q = ut / d;
    ar = (int)q; b0 = (int)(ut - q * d) * 64;
  };

  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 0);  tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 0);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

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
          int ar = 0, b0 = 0;
          tileOf(pt[c], ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
          }
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * SLABS_IT;
      const uint32_t wr0 = su(smem + L::WR_O);
      int loc = 0;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w & 3u);
        const uint32_t u = w >> 2;
        if (u > 0) barWait(wEmpty + s, (u - 1u) & 1u);
        const uint32_t dst = wr0 + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        if (loc < SLABS_M1) {
          tma3(dst, &p.m1, wFull + s, 0, loc * 128);
        } else {
          const int t = loc - SLABS_M1;
          tma3(dst, &p.mwtin, wFull + s, (t & 1) * 64, (t >> 1) * 128);
        }
        if (++loc == SLABS_IT) loc = 0;
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);

  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) __attribute__((always_inline)) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto packBf2 = [](float lo, float hi) __attribute__((always_inline)) -> uint32_t {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
  };

  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp();
      if (lane == 0) barArrive(pEmpty);
      const int nextCwI = (cw == 2) ? 0 : (cw + 1);
      if constexpr (BOTH) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int s0 = (int)(w & 3u), s1 = (int)((w + 1u) & 3u);
          barWait(wFull + s0, (w >> 2) & 1u);
          barWait(wFull + s1, ((w + 1u) >> 2) & 1u);
          __syncwarp();
          if (lane == 0) { barArrive(wEmpty + s0); barArrive(wEmpty + s1); }
          w += 2u;
        }
      }
#pragma unroll 1
      for (int j = 0; j < NHC; ++j) {
        const int s1 = (int)(w & 3u), s2 = (int)((w + 1u) & 3u), s3 = (int)((w + 2u) & 3u);
        barWait(wFull + s1, (w >> 2) & 1u);
        if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
        if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + ((w - 1u) & 3u)); }
        barWait(wFull + s2, ((w + 1u) >> 2) & 1u);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
        barWait(wFull + s3, ((w + 2u) >> 2) & 1u);
        w += 3u;
      }
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + ((w - 1u) & 3u));
#pragma unroll
      for (int k = 0; k < 8; ++k, ++w) {
        const int sk = (int)(w & 3u);
        barWait(wFull + sk, (w >> 2) & 1u);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + sk);
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {
      int arL = 0, b0L = 0;
      tileOf(tIdx, arL, b0L);
      if (it > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (GATH8) {
        barExpect(xFull + cw, BOTH ? 16384 : 8192);
        if constexpr (PK == 11) tmaHeadPlanes(uXw, &p.mx, xFull + cw, b0L, arL, xPol);
        else tma3LoadHint(uXw, &p.mx, xFull + cw, 0, arL, b0L, xPol);
        if constexpr (PK != 0) tmaHeadPlanes(uXw + 8192u, &p.m2, xFull + cw, b0L, p.a0 + arL, xPol);
        else if constexpr (BOTH) tma3LoadHint(uXw + 8192u, &p.m2, xFull + cw, 0, b0L, p.a0 + arL, xPol);
      } else {
        barExpect(xFull + cw, L::HTILE);
        tma3LoadHint(uXw,        &p.mx, xFull + cw, 0,  arL, b0L, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, arL, b0L, xPol);
      }
    }

    // ---- Phase 1a: Load pair tile from sP (kept until Phase 2 for 0-spill 160-reg budget), LN1 (GFOLD) -> Wg
    barWait(pFull, it & 1);
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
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
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0 + 0.25f)), fmaf(zs::hi(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0 + 0.25f))));
        af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1 + 0.25f)), fmaf(zs::hi(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1 + 0.25f))));
      }
    }
    const uint32_t sWu = su(smem + L::WR_O);
    uint32_t accH[32];
    uint32_t accC[BOTH ? 32 : 1];
    uint32_t af2[BOTH ? 8 : 1][4];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (BOTH) {
      // (C354 #1237 K2: row gate + column gate from same LN(z); K0 half in group 1 releases c1 & af[0..3] early)
      const int c1 = (int)(w & 3u), c2 = (int)((w + 1u) & 3u);
      barWait(wFull + c1, (w >> 2) & 1u);
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      const uint64_t d1 = desc(sWu + (uint32_t)c1 * 16384u);
      const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
      wgFence();
      mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h0<0>(accC, af[0], l1, h1); mmaRS128h<32>(accC, af[1], l1, h1); mmaRS128h<64>(accC, af[2], l1, h1); mmaRS128h<96>(accC, af[3], l1, h1);
      wgCommit();
      barWait(wFull + c2, ((w + 1u) >> 2) & 1u);
      const uint64_t d2 = desc(sWu + (uint32_t)c2 * 16384u);
      const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
      wgFence();
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      mmaRS128h<0>(accC, af[4], l2, h2);     mmaRS128h<32>(accC, af[5], l2, h2);         mmaRS128h<64>(accC, af[6], l2, h2);         mmaRS128h<96>(accC, af[7], l2, h2);
      wgCommit();
      wgWait1();
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af[e]);
      __syncwarp();
      if (ln == 0) barArrive(wEmpty + c1);
      wgWait0();
      fenceR32(accH);
      fenceR32(accC);
#pragma unroll
      for (int e = 4; e < 8; ++e) fenceR4(af[e]);
      __syncwarp();
      if (ln == 0) barArrive(wEmpty + c2);
      w += 2u;
      barWait(wFull + (int)(w & 3u), (w >> 2) & 1u);
    } else {
      wgFence();
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      wgCommit();
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Phase 1b: Gate gathered tile(s) -> Wout
    {
      if constexpr (BOTH) {
        // (column output at uXw gated by accC -> af2; row output gated by accH -> af)
        const __half2 hh = __float2half2_rn(lnS<LNTR>(0.5f));
        if constexpr (GATH8) {
          barWait(xFull + cw, it & 1);
          uint32_t e0[8], e1[8];
          if constexpr (PK == 11) ldHeadPlanesE8Raw(e0, e1, uXw, wiw, ln); else
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t v0, v1, t0, t1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accC[2 * nb]), "r"(0x38003800u));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accC[2 * nb + 1]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
            af2[nb >> 1][(nb & 1) * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af2[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
          if constexpr (PK != 0) ldHeadPlanesE8Raw(e0, e1, uXw + 8192u, wiw, ln); else
          ldTile128E8Raw(e0, e1, uXw + 8192u, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t v0, v1, t0, t1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
            af[nb >> 1][(nb & 1) * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        } else {
          barWait(xFull + cw, 0);
          const uint32_t row = (uint32_t)(16 * wiw + (ln & 15));
          const uint32_t rsw = row & 7u, hi16 = (uint32_t)(ln >> 4), rb = uXw + row * 128u;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
            uint32_t x0a, x1a, x0b, x1b;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(x0a), "=r"(x1a), "=r"(x0b), "=r"(x1b)
                         : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
            const uint32_t xa2[2] = { x0a, x0b }, xb2[2] = { x1a, x1b };
#pragma unroll
            for (int p2 = 0; p2 < 2; ++p2) {
              const int nb = 2 * k + p2;
              uint32_t v0, v1, t0, t1;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accC[2 * nb]), "r"(0x38003800u));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accC[2 * nb + 1]), "r"(0x38003800u));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
              const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa2[p2]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb2[p2]), hh);
              const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
              af2[k][p2 * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
              af2[k][p2 * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (elect) {
            int arR = 0, b0R = 0;
            tileOf(tIdx, arR, b0R);
            barExpect(xFull + cw, 8192);
            tma3LoadHint(uXw, &p.m2, xFull + cw, 0, b0R, p.a0 + arR, xPol);
          }
          barWait(xFull + cw, 1);
          uint32_t e0[8], e1[8];
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t v0, v1, t0, t1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
            af[nb >> 1][(nb & 1) * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t v0, v1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb + 1]) : "r"(v1));
        }
        barWait(xFull + cw, it & 1);
        const __half2 hh = __float2half2_rn(lnS<LNTR>(0.5f));
        if constexpr (GATH8) {
          uint32_t e0[8], e1[8];
          ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1), x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[2 * nb]), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]), h1);
            af[nb >> 1][(nb & 1) * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        } else {
          uint32_t xa[16], xb[16];
          ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), hh);
            const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[2 * nb]), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]), h1);
            af[nb >> 1][(nb & 1) * 2]     = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g0));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnTr16<LNTR>(*reinterpret_cast<const uint32_t*>(&g1));
          }
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (BOTH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af2[e]);
    }
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
    }
    if constexpr (BOTH) {
      const int c3 = (int)(w & 3u), c4 = (int)((w + 1u) & 3u);
      const uint64_t d3 = desc(sWu + (uint32_t)c3 * 16384u);
      const uint32_t l3 = (uint32_t)d3, h3 = (uint32_t)(d3 >> 32);
      mmaRS128h<0>(accH, af2[0], l3, h3); mmaRS128h<32>(accH, af2[1], l3, h3); mmaRS128h<64>(accH, af2[2], l3, h3); mmaRS128h<96>(accH, af2[3], l3, h3);
      wgCommit();
      barWait(wFull + c4, ((w + 1u) >> 2) & 1u);
      const uint64_t d4 = desc(sWu + (uint32_t)c4 * 16384u);
      const uint32_t l4 = (uint32_t)d4, h4 = (uint32_t)(d4 >> 32);
      wgFence();
      mmaRS128h<0>(accH, af2[4], l4, h4); mmaRS128h<32>(accH, af2[5], l4, h4); mmaRS128h<64>(accH, af2[6], l4, h4); mmaRS128h<96>(accH, af2[7], l4, h4);
    }
    wgCommit();
    wgWait0();
    fenceR32(accH);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (BOTH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af2[e]);
      __syncwarp();
      if (ln == 0) { barArrive(wEmpty + (int)(w & 3u)); barArrive(wEmpty + (int)((w + 1u) & 3u)); }
      w += 2u;
    }

    // ---- Phase 2: Reload pair from sP, release pEmpty, residual -> stage into uXw (sX[cw]), LN2 -> af
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(pEmpty);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (zs::F16) {
          const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          v0 = *reinterpret_cast<const uint32_t*>(&h0);
          v1 = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          v0 = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
          v1 = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
        }
        x0[nb] = v0; x1[nb] = v1;
        s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
        q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
        q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0)), fmaf(zs::hi(x0[nb]), lnR<LNTR>(i0), lnM<LNTR>(n0))));
        af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1)), fmaf(zs::hi(x1[nb]), lnR<LNTR>(i1), lnM<LNTR>(n1))));
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Phase 3: PairTransition (8 chunks x 3 slabs = 24 slabs, PP3 + AB128 + HACC_W2)
    {
      const int nextCw = (cw == 2) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        const int s1 = (int)(w & 3u), s2 = (int)((w + 1u) & 3u), s3 = (int)((w + 2u) & 3u);
        uint32_t hf[4][4];
        uint32_t ab[32];
        barWait(wFull + s1, (w >> 2) & 1u);
        if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        const uint64_t d1 = desc(sWu + s1 * 16384u);
        const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
        wgFence();
        mmaRS128h0<0>(ab, af[0], l1, h1); mmaRS128h<32>(ab, af[1], l1, h1);
        mmaRS128h<64>(ab, af[2], l1, h1); mmaRS128h<96>(ab, af[3], l1, h1);
        wgCommit();
        if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
        if constexpr (!IS_FIRST) {
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + ((w - 1u) & 3u));
        }
        barWait(wFull + s2, ((w + 1u) >> 2) & 1u);
        const uint64_t d2 = desc(sWu + s2 * 16384u);
        const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
        wgFence();
        mmaRS128h<0>(ab, af[4], l2, h2);  mmaRS128h<32>(ab, af[5], l2, h2);
        mmaRS128h<64>(ab, af[6], l2, h2); mmaRS128h<96>(ab, af[7], l2, h2);
        wgCommit();
        wgWait1();
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s1);
        wgWait0();
        fenceR32(ab);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            uint32_t h = ab[e2], t, sh;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh) : "r"(h), "r"(t));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh), "r"(ab[16 + e2]));
          }
        }
        barWait(wFull + s3, ((w + 2u) >> 2) & 1u);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384u);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
          else { mmaRS128h<0>(accH, hf[0], lo, hi); }
          mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        w += 3u;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + ((w - 1u) & 3u));

    // ---- Phase 3 Epilogue + LN3 + inline LNH: residual add -> z_new TMA store (L2::evict_first) + LN3 -> af
    int wiwE = warp & 3, lnE = lane;
    asm volatile("" : "+r"(wiwE), "+r"(lnE));
    const int gE = lnE >> 2, qE = lnE & 3;
    int ar = 0, b0 = 0;
    tileOf(tIdx, ar, b0);
    const int rowI0 = p.a0 + ar;
    const int jA = b0 + 16 * wiwE + gE, jB = jA + 8;
    float la[2][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      uint32_t ovf = 0u;
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (zs::F16) {
          const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = *reinterpret_cast<const uint32_t*>(&h0);
          x1[nb] = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
          x1[nb] = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
        }
        ovf |= zs::nonfinite2(x0[nb]) | zs::nonfinite2(x1[nb]);
        const float a0 = zs::lo(x0[nb]), a1 = zs::hi(x0[nb]), b0v = zs::lo(x1[nb]), b1v = zs::hi(x1[nb]);
        sa += a0 + a1; va = fmaf(a0, a0, fmaf(a1, a1, va));
        sb += b0v + b1v; vb = fmaf(b0v, b0v, fmaf(b1v, b1v, vb));
      }
      if (valid && (ovf & 0x80008000u)) atomicExch(p.pvOvf, 1u);
      __syncwarp();
      stTile128(uXw, x0, x1, wiwE, lnE);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        const uint64_t pOutPol = goutL2Pol(p.pOutProp);
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3StoreHint(&p.mp, uXw + sl * 8192u, 64 * sl, b0, rowI0, pOutPol);
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      sa += __shfl_xor_sync(0xffffffffu, sa, 1); sa += __shfl_xor_sync(0xffffffffu, sa, 2);
      sb += __shfl_xor_sync(0xffffffffu, sb, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
      va += __shfl_xor_sync(0xffffffffu, va, 1); va += __shfl_xor_sync(0xffffffffu, va, 2);
      vb += __shfl_xor_sync(0xffffffffu, vb, 1); vb += __shfl_xor_sync(0xffffffffu, vb, 2);
      const float meanA = sa * (1.f / gout90::C), meanB = sb * (1.f / gout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / gout90::C)), 0.f) + p.eps);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / gout90::C)), 0.f) + p.eps);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        af[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[2 * ks]),     lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(x0[2 * ks]),     lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        af[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[2 * ks]),     lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(x1[2 * ks]),     lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        af[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(x0[2 * ks + 1]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(x0[2 * ks + 1]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        af[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(x1[2 * ks + 1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(x1[2 * ks + 1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
      }
      if (p.lnhW != nullptr) {
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t lw[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = __ldg(p.lnhW + (nb * 4 + u) * 32 + (gE * 4 + qE));
            lw[4 * u + 0] = v.x; lw[4 * u + 1] = v.y; lw[4 * u + 2] = v.z; lw[4 * u + 3] = v.w;
          }
          la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                         : "r"(af[ks][0]), "r"(af[ks][1]), "r"(af[ks][2]), "r"(af[ks][3]), "r"(lw[2 * ks]), "r"(lw[2 * ks + 1]));
        }
      }
    }

    // ---- Phase 4: Next-block outgoing 16-bit tin90 (4x m64n128k16.f16 via WR_O 8 slabs) + overlapped LNH stores
    auto issueK0 = [&](uint32_t (&d)[32], uint32_t slot) __attribute__((always_inline)) {
      const uint64_t dd = desc(sWu + slot * 16384u);
      const uint32_t lo = (uint32_t)dd, hi = (uint32_t)(dd >> 32);
      wgFence();
      mmaRS128h0<0>(d, af[0], lo, hi); mmaRS128h<32>(d, af[1], lo, hi);
      mmaRS128h<64>(d, af[2], lo, hi); mmaRS128h<96>(d, af[3], lo, hi);
      wgCommit();
    };
    auto issueK1 = [&](uint32_t (&d)[32], uint32_t slot) __attribute__((always_inline)) {
      const uint64_t dd = desc(sWu + slot * 16384u);
      const uint32_t lo = (uint32_t)dd, hi = (uint32_t)(dd >> 32);
      wgFence();
      mmaRS128h<0>(d, af[4], lo, hi);  mmaRS128h<32>(d, af[5], lo, hi);
      mmaRS128h<64>(d, af[6], lo, hi); mmaRS128h<96>(d, af[7], lo, hi);
      wgCommit();
    };

#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    uint32_t accBH[32];
    // Phase parity: w % 4 == 0 here (SLABS_M1 is 28 or 24; SLABS_IT is 36 or 32).
    // With BOTH=true, SLABS_IT/4 = 9 (odd!), so ph0 alternates per iteration: (w >> 2) & 1.
    const uint32_t ph0 = (w >> 2) & 1u, ph1 = ph0 ^ 1u;

    // ---- blk = 0 (channels 0..63): tp=0 (slots 0,1 phase ph0) + tp=1 (slots 2,3 phase ph0)
    barWait(wFull + 0, ph0);
    issueK0(accH, 0u);
    barWait(wFull + 1, ph0);
    issueK1(accH, 1u);
    if (p.lnhW != nullptr && valid && rowI0 < p.n) {
      const size_t lnhP = (size_t)stPlPitch(p.lnhStride, p.n);     // (the plane's row pitch, see stPlPitch: n only where n is a multiple of 8)
      const size_t posA = (size_t)rowI0 * lnhP + jA;
      const size_t posB = (size_t)rowI0 * lnhP + jB;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        if (p.lnhHalf != 0) {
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
    wgWait1();
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    barWait(wFull + 2, ph0);
    issueK0(accBH, 2u);
    // Compute mask/PTRIM16 constants after LNH stores complete so la[2][4] and hmA/hmB/ptFx/ptMask never overlap live.
    float mA = 0.f, mB = 0.f;
    if (!p.mask) {
      mA = (rowI0 < p.n && jA < p.n) ? 1.f : 0.f;
      mB = (rowI0 < p.n && jB < p.n) ? 1.f : 0.f;
    } else if (rowI0 < p.n) {
      if (jA < p.n) mA = p.mask[(size_t)rowI0 * p.n + jA];
      if (jB < p.n) mB = p.mask[(size_t)rowI0 * p.n + jB];
    }
    const uint8_t ptB = (uint8_t)(p.ptrimBits & 7u);
    const uint32_t ptFx = ptB ? pTrim16FxC(p.ptrimBits) : 0u;
    const float ptSc = (ptB == 6u) ? 1.1815f : (ptB == 5u) ? 1.0904f : (ptB == 4u) ? 1.045f : (ptB == 3u) ? 1.022f : 1.f;
    const uint32_t ptMask = (ptB == 6u) ? 0xffc0ffc0u : (ptB == 5u) ? 0xffe0ffe0u : (ptB == 4u) ? 0xfff0fff0u : (ptB == 3u) ? 0xfff8fff8u : 0xffffffffu;
    const uint32_t hmA = packH(0.5f * ptSc * mA, 0.5f * ptSc * mA), hmB = packH(0.5f * ptSc * mB, 0.5f * ptSc * mB);

    auto planes64H = [&](auto pcTag, const uint32_t* hacc, uint32_t uDst) __attribute__((always_inline)) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4;
      const uint32_t mrow = lnE & 7, mch = mrow >> 1;
      uint32_t pA[4], pB[4];
      auto gate2H = [&](uint32_t p2, uint32_t g2, uint32_t hm) __attribute__((always_inline)) -> uint32_t {
        uint32_t t, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
        if (ptFx) {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(t), "r"(ptFx));
          asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(ptFx));
        } else {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
        }
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
        return packBf2(f.x, f.y);
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        pA[m] = gate2H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA) & ptMask;
        pB[m] = gate2H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB) & ptMask;
      }
#pragma unroll
      for (int m = 0; m < 4; m += 2) {
        const uint32_t a0 = pA[m], a1 = pA[m + 1], b0v = pB[m], b1v = pB[m + 1];
        pA[m] = __byte_perm(a0, a1, 0x7610u);   pA[m + 1] = __byte_perm(a1, a0, 0x7610u);
        pB[m] = __byte_perm(b0v, b1v, 0x7610u); pB[m + 1] = __byte_perm(b1v, b0v, 0x7610u);
      }
      const uint32_t ch = (4u * (uint32_t)(8 * (Gp & 1) + n4 + (lnE >> 3)) + mch) ^ (4u * (mrow & 1));
      const uint32_t sw = ch & 7u;
      const uint32_t at = uDst + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * (uint32_t)wiwE) ^ sw) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at),        "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        constexpr int blk = pc >> 2;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (elect && valid) {
          store3(&p.ma, uDst,         b0, rowI0, 64 * blk);
          store3(&p.mb, uDst + 8192u, b0, rowI0, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
    if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 0>{}, accH,      uXw);
    planes64H(std::integral_constant<int, 1>{}, accH + 16, uXw);
    barWait(wFull + 3, ph0);
    issueK1(accBH, 3u);
    wgWait1();
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 2);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 3);
    planes64H(std::integral_constant<int, 2>{}, accBH,      uXw);
    planes64H(std::integral_constant<int, 3>{}, accBH + 16, uXw);

    // ---- blk = 1 (channels 64..127): tp=2 (slots 0,1 phase ph1) + tp=3 (slots 2,3 phase ph1)
    barWait(wFull + 0, ph1);
    issueK0(accH, 0u);
    barWait(wFull + 1, ph1);
    issueK1(accH, 1u);
    wgWait1();
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    barWait(wFull + 2, ph1);
    issueK0(accBH, 2u);
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
    if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 4>{}, accH,      uXw);
    planes64H(std::integral_constant<int, 5>{}, accH + 16, uXw);
    barWait(wFull + 3, ph1);
    issueK1(accBH, 3u);
    wgWait1();
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 2);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 3);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    planes64H(std::integral_constant<int, 6>{}, accBH,      uXw);
    planes64H(std::integral_constant<int, 7>{}, accBH + 16, uXw);
    w += 8u;
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
