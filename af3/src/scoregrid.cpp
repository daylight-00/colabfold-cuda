// CPU clash and DSSP kernels from sokrypton/colabfold-cpp c241c1ff, 23c06395 and d68bd4dd.
// Build with the host compiler for runtime AVX2 dispatch. The pinned CPP still owns
// atom mapping, family-specific ranking and file output.
#include "../../cpp/structure.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__)
#undef LF_SCORES_X86_AVX2
#define LF_SCORES_X86_AVX2 0
#elif !defined(LF_SCORES_X86_AVX2)
#if defined(__x86_64__) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_SCORES_X86_AVX2 1
#else
#define LF_SCORES_X86_AVX2 0
#endif
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace scoregrid {
// Sander & Rost's maximum accessible areas (AF3's table; anything else counts as alanine)
inline float maxAccessible(char aa) {
  switch (aa) {
    case 'A': return 106.f; case 'R': return 248.f; case 'N': return 157.f; case 'D': return 163.f;
    case 'C': return 135.f; case 'Q': return 198.f; case 'E': return 194.f; case 'G': return 84.f;
    case 'H': return 184.f; case 'I': return 169.f; case 'L': return 164.f; case 'K': return 205.f;
    case 'M': return 188.f; case 'F': return 197.f; case 'P': return 136.f; case 'S': return 130.f;
    case 'T': return 142.f; case 'W': return 227.f; case 'Y': return 222.f; case 'V': return 142.f;
    default: return 106.f;
  }
}

namespace scores_detail {

// Join every started thread before propagating a launch or range failure.
template<class Work>
inline void dsspRanges(int n, int nt, const Work& work) {
  if (nt <= 1 || n < 4) { work(0, n); return; }
  std::vector<std::exception_ptr> errors(nt);
  auto run = [&](int k) {
    try { work((int)((int64_t)n * k / nt), (int)((int64_t)n * (k + 1) / nt)); }
    catch (...) { errors[k] = std::current_exception(); }
  };
  {
    struct Joined {
      std::vector<std::thread> threads;
      ~Joined() { for (auto& t : threads) t.join(); }
    } workers;
    workers.threads.reserve(nt - 1);
    for (int k = 1; k < nt; ++k) workers.threads.emplace_back(run, k);
    run(0);
  }
  for (const auto& e : errors) if (e) std::rethrow_exception(e);
}

inline int ctz32(uint32_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(m);
#else
  int c = 0;
  while ((m & 1u) == 0u) { m >>= 1; ++c; }
  return c;
#endif
}

inline int ctz64(uint64_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(m);
#else
  int c = 0;
  while ((m & 1ULL) == 0ULL) { m >>= 1; ++c; }
  return c;
#endif
}

inline int popcnt32(uint32_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(m);
#else
  int c = 0;
  while (m) { m &= m - 1u; ++c; }
  return c;
#endif
}

inline bool inGridRange(float x, float y, float z) noexcept {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
         x >= -1e12f && x <= 1e12f && y >= -1e12f && y <= 1e12f && z >= -1e12f && z <= 1e12f;
}

inline bool denseBboxFits(int64_t minX, int64_t maxX, int64_t minY, int64_t maxY, int64_t minZ, int64_t maxZ,
                          size_t maxCells, int& nx, int& ny, int& nz) noexcept {
  if (minX > maxX || minY > maxY || minZ > maxZ) return false;
  const uint64_t dx = (uint64_t)maxX - (uint64_t)minX;
  const uint64_t dy = (uint64_t)maxY - (uint64_t)minY;
  const uint64_t dz = (uint64_t)maxZ - (uint64_t)minZ;
  if (dx >= maxCells || dy >= maxCells || dz >= maxCells) return false;
  const uint64_t ux = dx + 1, uy = dy + 1, uz = dz + 1;
  if (ux > maxCells / uy) return false;
  const uint64_t uxy = ux * uy;
  if (uz > maxCells / uxy) return false;
  nx = (int)ux; ny = (int)uy; nz = (int)uz;
  return true;
}

struct CellKey {
  int64_t x = std::numeric_limits<int64_t>::min();
  int64_t y = 0;
  int64_t z = 0;
};

inline uint32_t hashCell(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ULL;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ULL;
  h ^= (uint64_t)z * 0x94d049bb133111ebULL;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return (uint32_t)h;
}

// Precomputed spatially-clustered DSSP dot tables (50 x 8-dot patches + 1 tail dot = 401 golden-spiral dots)
// pre-scaled for each of DSSP's 5 atom radii, plus exact `s += weight` prefix sums.
struct DsspTables {
  static constexpr int kNumDots = 401;
  static constexpr int kNumPatches = 50;
  static constexpr int kPadPatches = 56;
  static constexpr float kWater = 1.4f;
  static constexpr float kRadii[5] = { 1.65f, 1.87f, 1.76f, 1.4f, 1.8f };

  alignas(32) float px[5][408]{};
  alignas(32) float py[5][408]{};
  alignas(32) float pz[5][408]{};
  alignas(32) float patchCx[5][kPadPatches]{};
  alignas(32) float patchCy[5][kPadPatches]{};
  alignas(32) float patchCz[5][kPadPatches]{};
  alignas(32) float patchRad[5][kPadPatches]{};
  float sumWeight[kNumDots + 1]{};

  DsspTables() {
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    std::array<float, kNumDots> ux{}, uy{}, uz{};
    for (int i = -N; i <= N; ++i) {
      const int idx = i + N;
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      ux[idx] = std::sin(lon) * std::cos(lat);
      uy[idx] = std::cos(lon) * std::cos(lat);
      uz[idx] = std::sin(lat);
    }
    std::array<uint8_t, kNumDots> used{};
    std::array<int, kNumDots> order{};
    int outIdx = 0;
    for (int g = 0; g < kNumPatches; ++g) {
      int seed = -1;
      float minZ = 1e9f;
      for (int i = 0; i < kNumDots; ++i) {
        if (!used[i] && uz[i] < minZ) { minZ = uz[i]; seed = i; }
      }
      used[seed] = 1;
      order[outIdx++] = seed;
      const float sx = ux[seed], sy = uy[seed], sz = uz[seed];
      for (int k = 1; k < 8; ++k) {
        int best = -1;
        float bestD2 = 1e9f;
        for (int i = 0; i < kNumDots; ++i) {
          if (used[i]) continue;
          const float dx = ux[i] - sx, dy = uy[i] - sy, dz = uz[i] - sz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) { bestD2 = d2; best = i; }
        }
        used[best] = 1;
        order[outIdx++] = best;
      }
    }
    for (int i = 0; i < kNumDots; ++i) if (!used[i]) order[outIdx++] = i;

    for (int r = 0; r < 5; ++r) {
      const float radius = kRadii[r] + kWater;
      for (int i = 0; i < kNumDots; ++i) {
        const int orig = order[i];
        px[r][i] = ux[orig] * radius;
        py[r][i] = uy[orig] * radius;
        pz[r][i] = uz[orig] * radius;
      }
      for (int g = 0; g < kNumPatches; ++g) {
        float mx = 0.f, my = 0.f, mz = 0.f;
        for (int k = 0; k < 8; ++k) { mx += px[r][g * 8 + k]; my += py[r][g * 8 + k]; mz += pz[r][g * 8 + k]; }
        mx *= 0.125f; my *= 0.125f; mz *= 0.125f;
        float maxD2 = 0.f;
        for (int k = 0; k < 8; ++k) {
          const float dx = px[r][g * 8 + k] - mx, dy = py[r][g * 8 + k] - my, dz = pz[r][g * 8 + k] - mz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > maxD2) maxD2 = d2;
        }
        patchCx[r][g] = mx; patchCy[r][g] = my; patchCz[r][g] = mz;
        // Conservative safety margin (>1000x float32 rounding error) guarantees 0-ULP exact culling.
        patchRad[r][g] = std::sqrt(maxD2) + 1e-3f;
      }
      for (int g = kNumPatches; g < kPadPatches; ++g) {
        patchCx[r][g] = 0.f; patchCy[r][g] = 0.f; patchCz[r][g] = 0.f; patchRad[r][g] = 0.f;
      }
    }
    const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
    float s = 0.f;
    sumWeight[0] = 0.f;
    for (int i = 1; i <= kNumDots; ++i) { s += weight; sumWeight[i] = s; }
  }
};

inline const DsspTables& dsspTables() {
  static const DsspTables tbl;
  return tbl;
}

struct DsspCand { float x, y, z, r, r2, d2; };

inline void gatherDsspSliceScalar(const float* ox, const float* oy, const float* oz,
                                  const float* orw, const float* orw2,
                                  int bBeg, int bEnd, float ax, float ay, float az, float arw,
                                  std::vector<DsspCand>& nearC, std::vector<DsspCand>& farC) {
  for (int j = bBeg; j < bEnd; ++j) {
    const float ex = ox[j] - ax, ey = oy[j] - ay, ez = oz[j] - az;
    const float d2 = ex * ex + ey * ey + ez * ez;
    const float test = arw + orw[j];
    if (d2 < test * test && d2 > 0.0001f)
      (d2 < 16.0f ? nearC : farC).push_back({ ex, ey, ez, orw[j], orw2[j], d2 });
  }
}

inline int countFreeDotsScalar(int radIdx, const DsspCand* cands, int nCands) noexcept {
  const DsspTables& T = dsspTables();
  if (nCands == 0) return DsspTables::kNumDots;
  const float* dx = T.px[radIdx];
  const float* dy = T.py[radIdx];
  const float* dz = T.pz[radIdx];
  const float* pcx = T.patchCx[radIdx];
  const float* pcy = T.patchCy[radIdx];
  const float* pcz = T.patchCz[radIdx];
  const float* prad = T.patchRad[radIdx];

  uint8_t alive[DsspTables::kNumPatches];
  std::memset(alive, 0xFF, sizeof alive);
  uint64_t active = (1ULL << DsspTables::kNumPatches) - 1ULL;
  bool tailFree = true;
  const float tx = dx[400], ty = dy[400], tz = dz[400];

  for (int ci = 0; ci < nCands && (active != 0ULL || tailFree); ++ci) {
    const DsspCand& c = cands[ci];
    const float cx = c.x, cy = c.y, cz = c.z, cr = c.r, cr2 = c.r2;
    if (tailFree) {
      const float ex = tx - cx, ey = ty - cy, ez = tz - cz;
      tailFree = cr2 < ex * ex + ey * ey + ez * ez;
    }
    uint64_t rem = active;
    while (rem) {
      const int g = ctz64(rem);
      rem &= rem - 1ULL;
      const float exm = pcx[g] - cx, eym = pcy[g] - cy, ezm = pcz[g] - cz;
      const float dm2 = exm * exm + eym * eym + ezm * ezm;
      const float delta = prad[g];
      const float farR = cr + delta;
      if (dm2 > farR * farR) continue;
      const float nearR = cr - delta;
      if (nearR > 0.f && dm2 < nearR * nearR) {
        alive[g] = 0;
        active &= ~(1ULL << g);
        continue;
      }
      uint32_t m = alive[g];
      uint32_t nextM = m;
      const int base = g * 8;
      while (m) {
        const int bit = ctz32(m);
        m &= m - 1u;
        const int idx = base + bit;
        const float ex = dx[idx] - cx, ey = dy[idx] - cy, ez = dz[idx] - cz;
        if (!(cr2 < ex * ex + ey * ey + ez * ez)) nextM &= ~(1u << bit);
      }
      alive[g] = (uint8_t)nextM;
      if (nextM == 0u) active &= ~(1ULL << g);
    }
  }
  int freeCount = tailFree ? 1 : 0;
  uint64_t rem = active;
  while (rem) {
    const int g = ctz64(rem);
    rem &= rem - 1ULL;
    freeCount += popcnt32((uint32_t)alive[g]);
  }
  return freeCount;
}

#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
inline bool scoresHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline void gatherDsspSliceAvx2(const float* ox, const float* oy, const float* oz,
                                const float* orw, const float* orw2,
                                int bBeg, int bEnd, float ax, float ay, float az, float arw,
                                std::vector<DsspCand>& nearC, std::vector<DsspCand>& farC) {
  const __m256 vax = _mm256_set1_ps(ax), vay = _mm256_set1_ps(ay), vaz = _mm256_set1_ps(az);
  const __m256 varw = _mm256_set1_ps(arw), vMin = _mm256_set1_ps(0.0001f);
  int j = bBeg;
  for (; j + 8 <= bEnd; j += 8) {
    const __m256 ex = _mm256_sub_ps(_mm256_loadu_ps(ox + j), vax);
    const __m256 ey = _mm256_sub_ps(_mm256_loadu_ps(oy + j), vay);
    const __m256 ez = _mm256_sub_ps(_mm256_loadu_ps(oz + j), vaz);
    const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
    const __m256 test = _mm256_add_ps(varw, _mm256_loadu_ps(orw + j));
    const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(test, test), _CMP_LT_OQ),
                                    _mm256_cmp_ps(d2, vMin, _CMP_GT_OQ));
    uint32_t m = (uint32_t)_mm256_movemask_ps(ok);
    while (m) {
      const int lane = ctz32(m);
      m &= m - 1u;
      const int k = j + lane;
      const float dx = ox[k] - ax, dy = oy[k] - ay, dz = oz[k] - az;
      const float dd = dx * dx + dy * dy + dz * dz;
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[k], orw2[k], dd });
    }
  }
  for (; j < bEnd; ++j) {
    const float dx = ox[j] - ax, dy = oy[j] - ay, dz = oz[j] - az;
    const float dd = dx * dx + dy * dy + dz * dz;
    const float test = arw + orw[j];
    if (dd < test * test && dd > 0.0001f)
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[j], orw2[j], dd });
  }
}

// target("avx2") without FMA ensures mulps + addps matches scalar IEEE-754 rounding bit-for-bit.
__attribute__((target("avx2")))
inline int countFreeDotsAvx2(int radIdx, const DsspCand* cands, int nCands) noexcept {
  const DsspTables& T = dsspTables();
  if (nCands == 0) return DsspTables::kNumDots;
  const float* dx = T.px[radIdx];
  const float* dy = T.py[radIdx];
  const float* dz = T.pz[radIdx];
  const float* pcx = T.patchCx[radIdx];
  const float* pcy = T.patchCy[radIdx];
  const float* pcz = T.patchCz[radIdx];
  const float* prad = T.patchRad[radIdx];

  alignas(32) uint32_t aliveMask[DsspTables::kNumPatches * 8];
  std::memset(aliveMask, 0xFF, sizeof aliveMask);
  uint64_t active = (1ULL << DsspTables::kNumPatches) - 1ULL;
  bool tailFree = true;
  const float tx = dx[400], ty = dy[400], tz = dz[400];
  const __m256 vZero = _mm256_setzero_ps();

  for (int ci = 0; ci < nCands && (active != 0ULL || tailFree); ++ci) {
    const DsspCand& c = cands[ci];
    const float cx = c.x, cy = c.y, cz = c.z, cr = c.r, cr2 = c.r2;
    if (tailFree) {
      const float ex = tx - cx, ey = ty - cy, ez = tz - cz;
      tailFree = cr2 < ex * ex + ey * ey + ez * ez;
    }
    if (active == 0ULL) continue;
    const __m256 vcx = _mm256_set1_ps(cx), vcy = _mm256_set1_ps(cy), vcz = _mm256_set1_ps(cz);
    const __m256 vcr = _mm256_set1_ps(cr), vcr2 = _mm256_set1_ps(cr2);
    uint64_t killBits = 0ULL, hitBits = 0ULL;
    for (int blk = 0; blk < 7; ++blk) {
      const uint32_t blkAct = (uint32_t)((active >> (blk * 8)) & 0xFFu);
      if (blkAct == 0u) continue;
      const int g0 = blk * 8;
      const __m256 ex = _mm256_sub_ps(_mm256_load_ps(pcx + g0), vcx);
      const __m256 ey = _mm256_sub_ps(_mm256_load_ps(pcy + g0), vcy);
      const __m256 ez = _mm256_sub_ps(_mm256_load_ps(pcz + g0), vcz);
      const __m256 dm2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      const __m256 pr = _mm256_load_ps(prad + g0);
      const __m256 farR = _mm256_add_ps(vcr, pr);
      const uint32_t hit = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(dm2, _mm256_mul_ps(farR, farR), _CMP_LE_OQ)) & blkAct;
      if (hit == 0u) continue;
      const __m256 nearR = _mm256_max_ps(_mm256_sub_ps(vcr, pr), vZero);
      const uint32_t kill = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(dm2, _mm256_mul_ps(nearR, nearR), _CMP_LT_OQ)) & hit;
      killBits |= (uint64_t)kill << (blk * 8);
      hitBits |= (uint64_t)(hit & ~kill) << (blk * 8);
    }
    active &= ~killBits;
    while (hitBits) {
      const int g = ctz64(hitBits);
      hitBits &= hitBits - 1ULL;
      const int base = g * 8;
      const __m256 ex = _mm256_sub_ps(_mm256_load_ps(dx + base), vcx);
      const __m256 ey = _mm256_sub_ps(_mm256_load_ps(dy + base), vcy);
      const __m256 ez = _mm256_sub_ps(_mm256_load_ps(dz + base), vcz);
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      const __m256 next = _mm256_and_ps(_mm256_load_ps((const float*)(aliveMask + base)), _mm256_cmp_ps(vcr2, d2, _CMP_LT_OQ));
      if (_mm256_testz_ps(next, next)) active &= ~(1ULL << g);
      else _mm256_store_ps((float*)(aliveMask + base), next);
    }
  }
  int freeCount = tailFree ? 1 : 0;
  uint64_t rem = active;
  while (rem) {
    const int g = ctz64(rem);
    rem &= rem - 1ULL;
    freeCount += popcnt32((uint32_t)_mm256_movemask_ps(_mm256_load_ps((const float*)(aliveMask + g * 8))));
  }
  return freeCount;
}
#endif

inline int evalDsspCands(uint8_t radIdx, std::vector<DsspCand>& nearC, const std::vector<DsspCand>& farC, bool useAvx2) noexcept {
  // nearest first, as DSSP (partitioned at d2 < 16 so nearest occluders kill buried patches first)
  if (nearC.size() > 1) {
    for (size_t a = 1; a < nearC.size(); ++a) {
      const DsspCand key = nearC[a];
      size_t b = a;
      while (b > 0 && nearC[b - 1].d2 > key.d2) { nearC[b] = nearC[b - 1]; --b; }
      nearC[b] = key;
    }
  }
  nearC.insert(nearC.end(), farC.begin(), farC.end());
  if (nearC.empty()) return DsspTables::kNumDots;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) return countFreeDotsAvx2(radIdx, nearC.data(), (int)nearC.size());
#else
  (void)useAvx2;
#endif
  return countFreeDotsScalar(radIdx, nearC.data(), (int)nearC.size());
}

}  // namespace scores_detail

// coordinates as the PDB carries them (three decimals), which is what AF3 scores
inline float pdbRound(float v) {
  // Exact equivalent of snprintf("%.3f") + strtof for |v| <= 1e6 away from half-way ties:
  // for 0 <= n <= 1e9, n/1000 is either an exact dyadic rational (125 | n) or >= 1/(125*2^25) > 2^-32
  // away from every float32 midpoint, so casting (double)n / 1000.0 to float cannot double-round.
  const double dv = (double)v;
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 1000.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const double n = frac > 0.5 ? fl + 1.0 : fl;
      const float r = (float)(n / 1000.0);
      return std::signbit(dv) ? -r : r;
    }
  }
  char b[64];
  std::snprintf(b, sizeof b, "%.3f", dv);
  return std::strtof(b, nullptr);
}

inline bool hasClash(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  std::vector<size_t> chainTotal(chains.size(), 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    size_t cnt = 0;
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        const size_t sl = a.slot * 3;
        pts.push_back({ pdbRound(x[sl]), pdbRound(x[sl + 1]), pdbRound(x[sl + 2]), (int)c, a.seq });
        ++cnt;
      }
    }
    chainTotal[c] = cnt;
  }
  const int n = (int)pts.size();
  if (n == 0) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  const double cellW = 2.2;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  std::vector<uint8_t> inGrid(n, 0);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    if (!scores_detail::inGridRange(pts[i].x, pts[i].y, pts[i].z)) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)pts[i].x / cellW);
    const int64_t y0 = (int64_t)std::floor((double)pts[i].y / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pts[i].z / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    minX = std::min(minX, x0); maxX = std::max(maxX, x0);
    minY = std::min(minY, y0); maxY = std::max(maxY, y0);
    minZ = std::min(minZ, z0); maxZ = std::max(maxZ, z0);
  }
  std::vector<size_t> chainClash(chains.size(), 0);      // chain -> (atoms, clashing)
  auto recordClash = [&](int c) -> bool {
    const size_t cnt = ++chainClash[(size_t)c];
    return cnt > 100 || (double)cnt / (double)chainTotal[(size_t)c] > 0.5;
  };
  if (nGrid > 0) {
    int nx = 0, ny = 0, nz = 0;
    if (scores_detail::denseBboxFits(minX, maxX, minY, maxY, minZ, maxZ, 131072, nx, ny, nz)) {
      const int nCells = nx * ny * nz;
      std::vector<int> off(nCells + 1, 0);
      std::vector<int> cellOf(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int c = ((int)(cx[i] - minX) * ny + (int)(cy[i] - minY)) * nz + (int)(cz[i] - minZ);
        cellOf[i] = c;
        ++off[c + 1];
      }
      for (int c = 0; c < nCells; ++c) off[c + 1] += off[c];
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid);
      std::vector<int> och(nGrid), osq(nGrid);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        och[p] = pts[i].chain; osq[p] = pts[i].seq;
      }
      for (int ix = 0; ix < nx; ++ix) {
        const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
        for (int iy = 0; iy < ny; ++iy) {
          const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
          const int rowBase = (ix * ny + iy) * nz;
          if (off[rowBase] == off[rowBase + nz]) continue;
          for (int iz = 0; iz < nz; ++iz) {
            const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
            if (aBeg == aEnd) continue;
            const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
            for (int i = aBeg; i < aEnd; ++i) {
              const float ax = ox[i], ay = oy[i], az = oz[i];
              const int ach = och[i], asq = osq[i];
              bool cl = false;
              for (int jx = x0; jx <= x1 && !cl; ++jx) {
                for (int jy = y0; jy <= y1 && !cl; ++jy) {
                  const int bBase = (jx * ny + jy) * nz;
                  const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
                  for (int j = bBeg; j < bEnd; ++j) {
                    if (ach == och[j] && std::abs((int64_t)asq - (int64_t)osq[j]) <= 1) continue;
                    const double ex = (double)ax - ox[j], ey = (double)ay - oy[j], ez = (double)az - oz[j];
                    if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }    // query_ball_point: distance <= r
                  }
                }
              }
              if (cl && recordClash(ach)) return true;
            }
          }
        }
      }
    } else {
      size_t hSize = 16;
      while (hSize < (size_t)nGrid * 2) hSize <<= 1;
      const uint32_t hMask = (uint32_t)(hSize - 1);
      const int64_t kEmptyX = std::numeric_limits<int64_t>::min();
      std::vector<scores_detail::CellKey> keys(hSize);
      std::vector<int> head(hSize, -1), next(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        uint32_t h = scores_detail::hashCell(cx[i], cy[i], cz[i]) & hMask;
        while (keys[h].x != kEmptyX && (keys[h].x != cx[i] || keys[h].y != cy[i] || keys[h].z != cz[i])) h = (h + 1) & hMask;
        if (keys[h].x == kEmptyX) keys[h] = { cx[i], cy[i], cz[i] };
        next[i] = head[h]; head[h] = i;
      }
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const P& pi = pts[i];
        bool cl = false;
        for (int64_t dx = -1; dx <= 1 && !cl; ++dx)
          for (int64_t dy = -1; dy <= 1 && !cl; ++dy)
            for (int64_t dz = -1; dz <= 1 && !cl; ++dz) {
              const int64_t qx = cx[i] + dx, qy = cy[i] + dy, qz = cz[i] + dz;
              uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
              while (keys[h].x != kEmptyX && (keys[h].x != qx || keys[h].y != qy || keys[h].z != qz)) h = (h + 1) & hMask;
              if (keys[h].x == kEmptyX) continue;
              for (int j = head[h]; j != -1; j = next[j]) {
                const P& pj = pts[j];
                if (pi.chain == pj.chain && std::abs((int64_t)pi.seq - (int64_t)pj.seq) <= 1) continue;
                const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
                if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }    // query_ball_point: distance <= r
              }
            }
        if (cl && recordClash(pi.chain)) return true;
      }
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  for (int i : outliers) {
    const P& pi = pts[i];
    bool cl = false;
    for (int j = 0; j < n; ++j) {
      const P& pj = pts[j];
      if (pi.chain == pj.chain && std::abs((int64_t)pi.seq - (int64_t)pj.seq) <= 1) continue;
      const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
      if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }
    }
    if (cl && recordClash(pi.chain)) return true;
  }
  return false;
}

// DSSP's accessibility of every residue of one chain (the chain alone), rounded as DSSP prints it
inline std::vector<int> dsspAccessibility(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const scores_detail::DsspTables& T = scores_detail::dsspTables();
  constexpr float kWater = scores_detail::DsspTables::kWater;
  // DSSP's MSurfaceDots(200): 401 points on the unit sphere (built once, thread-safely: samples score in parallel)
  struct A { float x, y, z, rw, rw2; int res; uint8_t radIdx; uint8_t inGrid; uint8_t finite; };
  std::vector<A> pts;
  pts.reserve(chain.residues.size() * 8);
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      uint8_t radIdx = 4;
      if (a.name.size() == 1) {
        if (a.name[0] == 'N') radIdx = 0;
        else if (a.name[0] == 'C') radIdx = 2;
        else if (a.name[0] == 'O') radIdx = 3;
      } else if (a.name == "CA") {
        radIdx = 1;
      }
      const float rw = scores_detail::DsspTables::kRadii[radIdx] + kWater;
      const size_t sl = a.slot * 3;
      const float px = pdbRound(x[sl]), py = pdbRound(x[sl + 1]), pz = pdbRound(x[sl + 2]);
      const uint8_t fin = (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) ? 1 : 0;
      const uint8_t ig = (fin && scores_detail::inGridRange(px, py, pz)) ? 1 : 0;
      pts.push_back({ px, py, pz, rw, rw * rw, (int)ri, radIdx, ig, fin });
    }
  const int n = (int)pts.size();
  std::vector<int> out(chain.residues.size(), 0);
  if (n == 0) return out;
  std::vector<float> acc(chain.residues.size(), 0.f);
  // neighbours through a grid of cells as wide as the largest interaction distance
  const double cellW = 2.0 * (double)(1.87f + kWater);
  std::vector<int64_t> cxArr(n), cyArr(n), czArr(n);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
  std::vector<float> surface(n, 0.f);
  for (int i = 0; i < n; ++i) {
    if (!pts[i].finite) {
      surface[i] = T.sumWeight[scores_detail::DsspTables::kNumDots] * pts[i].rw * pts[i].rw;
      continue;
    }
    if (!pts[i].inGrid) { outliers.push_back(i); continue; }
    const int64_t cx = (int64_t)std::floor((double)pts[i].x / cellW);
    const int64_t cy = (int64_t)std::floor((double)pts[i].y / cellW);
    const int64_t cz = (int64_t)std::floor((double)pts[i].z / cellW);
    cxArr[i] = cx; cyArr[i] = cy; czArr[i] = cz; ++nGrid;
    minX = std::min(minX, cx); maxX = std::max(maxX, cx);
    minY = std::min(minY, cy); maxY = std::max(maxY, cy);
    minZ = std::min(minZ, cz); maxZ = std::max(maxZ, cz);
  }
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = scores_detail::scoresHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  if (nGrid > 0) {
    int nx = 0, ny = 0, nz = 0;
    if (scores_detail::denseBboxFits(minX, maxX, minY, maxY, minZ, maxZ, 131072, nx, ny, nz)) {
      const int nCells = nx * ny * nz;
      std::vector<int> off(nCells + 1, 0);
      std::vector<int> cellOf(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int c = ((int)(cxArr[i] - minX) * ny + (int)(cyArr[i] - minY)) * nz + (int)(czArr[i] - minZ);
        cellOf[i] = c;
        ++off[c + 1];
      }
      for (int c = 0; c < nCells; ++c) off[c + 1] += off[c];
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid), orw(nGrid), orw2(nGrid);
      std::vector<int> origIdx(nGrid);
      std::vector<uint8_t> orad(nGrid);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        orw[p] = pts[i].rw; orw2[p] = pts[i].rw2;
        origIdx[p] = i; orad[p] = pts[i].radIdx;
      }
      std::vector<int> occCells;
      occCells.reserve((size_t)std::min(nCells, nGrid));
      for (int c = 0; c < nCells; ++c) if (off[c] < off[c + 1]) occCells.push_back(c);

      auto workCells = [&](int cLo, int cHi) {
        std::vector<scores_detail::DsspCand> nearC, farC;
        nearC.reserve(32); farC.reserve(96);
        const float* oxp = ox.data(); const float* oyp = oy.data(); const float* ozp = oz.data();
        const float* orwp = orw.data(); const float* orw2p = orw2.data();
        const int* offp = off.data();
        int slices[9][2];
        for (int ci = cLo; ci < cHi; ++ci) {
          const int c = occCells[(size_t)ci];
          const int iz = c % nz;
          const int tmp = c / nz;
          const int iy = tmp % ny;
          const int ix = tmp / ny;
          const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
          const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
          const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
          int nSlices = 0;
          for (int jx = x0; jx <= x1; ++jx) {
            for (int jy = y0; jy <= y1; ++jy) {
              const int bBase = (jx * ny + jy) * nz;
              const int bBeg = offp[bBase + z0], bEnd = offp[bBase + z1 + 1];
              if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
            }
          }
          const int aBeg = offp[c], aEnd = offp[c + 1];
          for (int p = aBeg; p < aEnd; ++p) {
            nearC.clear(); farC.clear();
            const float ax = oxp[p], ay = oyp[p], az = ozp[p], arw = orwp[p];
            for (int s = 0; s < nSlices; ++s) {
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
              if (useAvx2) scores_detail::gatherDsspSliceAvx2(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
                scores_detail::gatherDsspSliceScalar(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
            }
            const int freeCount = scores_detail::evalDsspCands(orad[p], nearC, farC, useAvx2);
            surface[(size_t)origIdx[p]] = T.sumWeight[freeCount] * arw * arw;
          }
        }
      };
      // (128 atoms a thread: 5CAJ's 2,106 took 5 threads at 512, and each atom is independent - summed in order
      // below, so the count cannot change the answer; 512 again with the patches took twice as long: DAYLIT)
      const int nOcc = (int)occCells.size();
      const int nt = nGrid < 128 ? 1 : std::max(1, std::min((int)std::thread::hardware_concurrency(), nGrid / 128 + 1));
      scores_detail::dsspRanges(nOcc, nt, workCells);
    } else {
      // Sparse CSR flat hash table fallback for huge/scattered coordinate spans
      size_t hSize = 16;
      while (hSize < (size_t)nGrid * 2) hSize <<= 1;
      const uint32_t hMask = (uint32_t)(hSize - 1);
      const int64_t kEmptyX = std::numeric_limits<int64_t>::min();
      struct CellSlot { scores_detail::CellKey key; int beg = 0, end = 0; };
      std::vector<CellSlot> table(hSize);
      std::vector<uint32_t> atomSlot(n, 0);
      std::vector<uint32_t> usedSlots;
      usedSlots.reserve(std::min<size_t>((size_t)nGrid, hSize));
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        uint32_t h = scores_detail::hashCell(cxArr[i], cyArr[i], czArr[i]) & hMask;
        while (table[h].key.x != kEmptyX &&
               (table[h].key.x != cxArr[i] || table[h].key.y != cyArr[i] || table[h].key.z != czArr[i]))
          h = (h + 1) & hMask;
        if (table[h].key.x == kEmptyX) { table[h].key = { cxArr[i], cyArr[i], czArr[i] }; usedSlots.push_back(h); }
        ++table[h].end;
        atomSlot[i] = h;
      }
      int posAcc = 0;
      for (uint32_t h : usedSlots) {
        table[h].beg = posAcc;
        posAcc += table[h].end;
        table[h].end = table[h].beg;
      }
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid), orw(nGrid), orw2(nGrid);
      std::vector<int> origIdx(nGrid);
      std::vector<uint8_t> orad(nGrid);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int p = table[atomSlot[i]].end++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        orw[p] = pts[i].rw; orw2[p] = pts[i].rw2;
        origIdx[p] = i; orad[p] = pts[i].radIdx;
      }
      auto workSparse = [&](int sLo, int sHi) {
        std::vector<scores_detail::DsspCand> nearC, farC;
        nearC.reserve(32); farC.reserve(96);
        const float* oxp = ox.data(); const float* oyp = oy.data(); const float* ozp = oz.data();
        const float* orwp = orw.data(); const float* orw2p = orw2.data();
        const CellSlot* tbl = table.data();
        int slices[27][2];
        for (int si = sLo; si < sHi; ++si) {
          const CellSlot& slot = tbl[usedSlots[(size_t)si]];
          const int64_t cx = slot.key.x, cy = slot.key.y, cz = slot.key.z;
          int nSlices = 0;
          for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
              for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
                while (tbl[h].key.x != kEmptyX && (tbl[h].key.x != qx || tbl[h].key.y != qy || tbl[h].key.z != qz))
                  h = (h + 1) & hMask;
                if (tbl[h].key.x != kEmptyX && tbl[h].beg < tbl[h].end) {
                  slices[nSlices][0] = tbl[h].beg; slices[nSlices][1] = tbl[h].end; ++nSlices;
                }
              }
          for (int p = slot.beg; p < slot.end; ++p) {
            nearC.clear(); farC.clear();
            const float ax = oxp[p], ay = oyp[p], az = ozp[p], arw = orwp[p];
            for (int s = 0; s < nSlices; ++s) {
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
              if (useAvx2) scores_detail::gatherDsspSliceAvx2(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
                scores_detail::gatherDsspSliceScalar(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
            }
            const int freeCount = scores_detail::evalDsspCands(orad[p], nearC, farC, useAvx2);
            surface[(size_t)origIdx[p]] = T.sumWeight[freeCount] * arw * arw;
          }
        }
      };
      const int nUsed = (int)usedSlots.size();
      const int nt = nGrid < 128 ? 1 : std::max(1, std::min((int)std::thread::hardware_concurrency(), nGrid / 128 + 1));
      scores_detail::dsspRanges(nUsed, nt, workSparse);
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  if (!outliers.empty()) {
    std::vector<scores_detail::DsspCand> nearC, farC;
    for (int i : outliers) {
      nearC.clear(); farC.clear();
      const A& a = pts[i];
      for (int j = 0; j < n; ++j) {
        if (!pts[j].finite) continue;
        const float ex = pts[j].x - a.x, ey = pts[j].y - a.y, ez = pts[j].z - a.z;
        const float d2 = ex * ex + ey * ey + ez * ez;
        const float test = a.rw + pts[j].rw;
        if (d2 < test * test && d2 > 0.0001f)
          (d2 < 16.0f ? nearC : farC).push_back({ ex, ey, ez, pts[j].rw, pts[j].rw2, d2 });
      }
      const int freeCount = scores_detail::evalDsspCands(a.radIdx, nearC, farC, useAvx2);
      surface[i] = T.sumWeight[freeCount] * a.rw * a.rw;
    }
  }
  for (int i = 0; i < n; ++i) acc[(size_t)pts[i].res] += surface[i];
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

// AF3's windowed rASA of one chain: DSSP accessibility over the residue's maximum (capped at 1),
// then the mean over a 25-residue window, the ends padded by reflection (numpy's 'reflect')
inline std::vector<double> windowedRasa(const std::vector<int>& acc, const ScoreChain& chain) {
  size_t L = acc.size();
  std::vector<double> rasa(L), out(L);
  for (size_t r = 0; r < L; ++r) rasa[r] = std::min(1.0, (double)acc[r] / maxAccessible(chain.residues[r].aa));
  const int window = 25, hw = (window - 1) / 2;
  auto at = [&](long i) -> double {
    if (L == 1) return rasa[0];
    long period = 2 * ((long)L - 1);
    long j = ((i % period) + period) % period;
    return rasa[j < (long)L ? j : period - j];
  };
  for (size_t r = 0; r < L; ++r) {
    double s = 0;
    for (long k = -hw; k <= hw; ++k) s += at((long)r + k);
    out[r] = s / window;
  }
  return out;
}

inline double fractionDisordered(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;    // identical chains share it, as in AF3
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq; for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end()) {
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibility(atoms, c, x), c)).first;
    }
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0; for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}

void evaluate(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
              const float* x, bool& clash, double& disordered) {
  clash = hasClash(atoms, chains, x);
  disordered = fractionDisordered(atoms, chains, x);
}
}  // namespace scoregrid
