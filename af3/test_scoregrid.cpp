// Ported from colabfold-cpp d68bd4dd. Also run with -DLF_SCORES_X86_AVX2=0.
// g++ -O2 -ffp-contract=off -std=c++17 -pthread af3/test_scoregrid.cpp -o /tmp/scoregrid && /tmp/scoregrid
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "src/scoregrid.cpp"
using namespace scoregrid;
namespace {
static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// Reference baseline implementations (exact original algorithm with 64-bit grid keys to avoid LLP64 shift UB).
namespace ref {

inline float pdbRoundRef(float v) {
  char b[64];
  std::snprintf(b, sizeof b, "%.3f", (double)v);
  return std::strtof(b, nullptr);
}

inline float maxAccessibleRef(char aa) {
  static const std::map<char, float> m = {
    {'A', 106}, {'R', 248}, {'N', 157}, {'D', 163}, {'C', 135}, {'Q', 198}, {'E', 194}, {'G', 84}, {'H', 184},
    {'I', 169}, {'L', 164}, {'K', 205}, {'M', 188}, {'F', 197}, {'P', 136}, {'S', 130}, {'T', 142}, {'W', 227},
    {'Y', 222}, {'V', 142}};
  auto it = m.find(aa);
  return it == m.end() ? 106.f : it->second;
}

// Exact O(N^2) clash reference (handles arbitrary/extreme coordinates without grid wrap-around).
inline bool hasClashExact(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), (int)c, a.seq });
      }
    }
  }
  if (pts.empty()) return false;
  const double R2 = (double)1.1f * 1.1f;
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (size_t i = 0; i < pts.size(); ++i) {
    auto& v = perChain[pts[i].chain];
    ++v.first;
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    for (size_t j = 0; j < pts.size(); ++j) {
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      if (pts[i].chain == pts[j].chain && std::abs((int64_t)pts[i].seq - (int64_t)pts[j].seq) <= 1) continue;
      const double ex = (double)pts[i].x - pts[j].x, ey = (double)pts[i].y - pts[j].y, ez = (double)pts[i].z - pts[j].z;
      if (ex * ex + ey * ey + ez * ez <= R2) { ++v.second; break; }
    }
  }
  for (const auto& kv : perChain)
    if (kv.second.second > 100 || (double)kv.second.second / (double)kv.second.first > 0.5) return true;
  return false;
}

inline std::vector<int> dsspExact(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const float kWater = 1.4f;
  static const std::vector<float> dots = [] {
    std::vector<float> d;
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      d.insert(d.end(), { std::sin(lon) * std::cos(lat), std::cos(lon) * std::cos(lat), std::sin(lat) });
    }
    return d;
  }();
  const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
  struct A { float x, y, z, r; int res; };
  std::vector<A> pts;
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), r, (int)ri });
    }
  std::vector<float> acc(chain.residues.size(), 0.f);
  struct Cand { float x, y, z, r2, d; };
  std::vector<Cand> cands;
  for (size_t i = 0; i < pts.size(); ++i) {
    const A& a = pts[i];
    cands.clear();
    if (std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z)) {
      for (size_t j = 0; j < pts.size(); ++j) {
        const A& b = pts[j];
        if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z)) continue;
        float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z, d2 = ex * ex + ey * ey + ez * ez;
        float test = (a.r + kWater) + (b.r + kWater);
        test *= test;
        if (d2 < test && d2 > 0.0001f) cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) { return p.d < q.d; });
    }
    float radius = a.r + kWater, s = 0;
    for (size_t k = 0; k < dots.size(); k += 3) {
      float px = dots[k] * radius, py = dots[k + 1] * radius, pz = dots[k + 2] * radius;
      bool free = true;
      for (size_t c = 0; free && c < cands.size(); ++c) {
        float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
        free = cands[c].r2 < ex * ex + ey * ey + ez * ez;
      }
      if (free) s += weight;
    }
    acc[(size_t)a.res] += s * radius * radius;
  }
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

}  // namespace ref

void makeStructure(int nChains, int resPerChain, int seed, float volPerRes, bool addHAndLig,
                   std::vector<ScoreAtom>& atoms, std::vector<float>& coords) {
  static const char* AA3[] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","UNK"};
  static const char* ANAME[] = {"N","CA","C","O","CB","CG","CD","CE","H","D"};
  static const char* AELEM[] = {"N","C","C","O","C","C","C","C","H","D"};
  atoms.clear();
  coords.clear();
  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<float> jitter(-0.35f, 0.35f);
  const float R = std::cbrt((float)std::max(1, nChains * resPerChain) * volPerRes / (4.0f / 3.0f * 3.14159f));
  for (int c = 0; c < nChains; ++c) {
    std::string ch(1, (char)('A' + (c % 26)));
    for (int r = 1; r <= resPerChain; ++r) {
      const int idx = c * resPerChain + (r - 1);
      const float frac = (float)(idx + 0.5f) / (float)std::max(1, nChains * resPerChain);
      const float rad = R * std::cbrt(frac);
      const float theta = 2.3999632f * idx;
      const float z = rad * (1.0f - 2.0f * std::fmod(frac * 13.7f, 1.0f));
      const float xy = std::sqrt(std::max(0.0f, rad * rad - z * z));
      const float rx = xy * std::cos(theta), ry = xy * std::sin(theta), rz = z;
      const char* res = AA3[(r + c * 7 + seed) % 21];
      const int na = addHAndLig ? 10 : 8;
      for (int a = 0; a < na; ++a) {
        ScoreAtom sa;
        sa.slot = atoms.size();
        sa.chain = ch; sa.res = res; sa.comp = res;
        sa.name = ANAME[a]; sa.element = AELEM[a];
        sa.seq = r; sa.icode = ' '; sa.het = false; sa.molecule = 1;
        atoms.push_back(std::move(sa));
        coords.push_back(rx + 1.55f * (a % 3) + jitter(rng));
        coords.push_back(ry + 1.55f * ((a / 3) % 3) + jitter(rng));
        coords.push_back(rz + 1.55f * (a / 6) + jitter(rng));
      }
    }
  }
  if (addHAndLig) {
    for (int k = 0; k < 4; ++k) {
      ScoreAtom lig;
      lig.slot = atoms.size();
      lig.chain = "Z"; lig.res = "ATP"; lig.comp = "ATP";
      lig.name = "C" + std::to_string(k + 1); lig.element = "C";
      lig.seq = 1; lig.icode = ' '; lig.het = true; lig.molecule = 4;
      atoms.push_back(std::move(lig));
      coords.push_back(0.5f * k); coords.push_back(0.2f * k); coords.push_back(-0.3f * k);
    }
  }
}

void testDsspRanges() {
  for (int fail : {-1, 0, 1, 2, 3}) {
    std::array<int, 4> done{};
    int caught = -1;
    try {
      scores_detail::dsspRanges(40, 4, [&](int lo, int hi) {
        const int k = lo / 10;
        if (k == fail) throw k;
        done[k] = hi - lo;
      });
    } catch (int k) { caught = k; }
    require(caught == fail, "DSSP range exception");
    for (int k = 0; k < 4; ++k)
      require(done[k] == (k == fail ? 0 : 10), "DSSP sibling range completion");
  }
}

void testPdbRoundAndMaxAccessible() {
  for (int c = -128; c <= 127; ++c) {
    require(maxAccessible((char)c) == ref::maxAccessibleRef((char)c), "maxAccessible mismatch");
  }
  int diffs = 0;
  auto checkFloat = [&](float v) {
    const float r = ref::pdbRoundRef(v);
    const float g = pdbRound(v);
    if (std::isnan(r) && std::isnan(g)) return;
    uint32_t rb = 0, gb = 0;
    std::memcpy(&rb, &r, 4);
    std::memcpy(&gb, &g, 4);
    if (rb != gb) {
      if (diffs < 10)
        std::fprintf(stderr, "pdbRound DIFF for %.9g: ref=%.9g (0x%08x) got=%.9g (0x%08x)\n", v, r, rb, g, gb);
      ++diffs;
    }
  };
  const float specials[] = {
    0.f, -0.f, 1e-40f, -1e-40f, 1e-7f, -1e-7f, 0.0004999f, -0.0004999f, 0.0005f, -0.0005f,
    0.0005001f, -0.0005001f, 0.0015f, -0.0015f, 0.0025f, -0.0025f, 12.3455f, -12.3455f,
    999999.999f, -999999.999f, 999999.9995f, -999999.9995f, 1e6f, -1e6f, 1000000.5f, -1000000.5f,
    1e7f, -1e7f, 1e12f, -1e12f, 1e20f, -1e20f,
    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN()
  };
  for (float v : specials) checkFloat(v);
  for (int k = -100000; k <= 100000; ++k) {
    const float base = (float)k * 0.0005f;
    checkFloat(base);
    checkFloat(std::nextafter(base, 1e9f));
    checkFloat(std::nextafter(base, -1e9f));
  }
  std::mt19937 rng(20261228u);
  std::uniform_real_distribution<float> d1(-5000.f, 5000.f);
  std::uniform_real_distribution<float> d2(-1e6f, 1e6f);
  for (int i = 0; i < 400000; ++i) checkFloat(d1(rng));
  for (int i = 0; i < 100000; ++i) checkFloat(d2(rng));
  require(diffs == 0, "pdbRound bit-exact parity failed");
}

void verifyCase(const std::vector<ScoreAtom>& atoms, const std::vector<float>& coords, const char* label) {
  const auto chains = scoreChains(atoms);
  const bool cRef = ref::hasClashExact(atoms, chains, coords.data());
  const bool cGot = hasClash(atoms, chains, coords.data());
  if (cRef != cGot) {
    std::fprintf(stderr, "FAIL [%s]: hasClash ref=%d got=%d\n", label, (int)cRef, (int)cGot);
    std::exit(1);
  }

  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].protein) continue;
    const auto dRef = ref::dsspExact(atoms, chains[c], coords.data());
    const auto dGot = dsspAccessibility(atoms, chains[c], coords.data());
    if (dRef != dGot) {
      std::fprintf(stderr, "FAIL [%s]: dsspAccessibility chain %zu mismatch (size %zu vs %zu)\n",
                   label, c, dRef.size(), dGot.size());
      for (size_t r = 0; r < std::min(dRef.size(), dGot.size()); ++r) {
        if (dRef[r] != dGot[r]) {
          std::fprintf(stderr, "  first diff at res %zu: ref=%d got=%d\n", r, dRef[r], dGot[r]);
          break;
        }
      }
      std::exit(1);
    }
  }
  // Also verify fractionDisordered determinism (two back-to-back runs identical bits)
  const double fd1 = fractionDisordered(atoms, chains, coords.data());
  bool clash;
  double fd2;
  scoregrid::evaluate(atoms, chains, coords.data(), clash, fd2);
  require(clash == cRef, "scoregrid clash mismatch");
  uint64_t b1 = 0, b2 = 0;
  std::memcpy(&b1, &fd1, 8); std::memcpy(&b2, &fd2, 8);
  require(b1 == b2, "fractionDisordered non-deterministic");
}

void testAdversarialAndFuzz() {
  // 1. Empty & ligand-only & 1-atom
  verifyCase({}, {}, "empty");
  {
    ScoreAtom lig{0, "L", "GOL", "C1", "C", "GOL", 1, ' ', true, 4};
    verifyCase({lig}, {1.f, 2.f, 3.f}, "ligand-only");
    ScoreAtom one{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
    verifyCase({one}, {0.f, 0.f, 0.f}, "single-atom");
  }

  // 2. Exact 1.1 A boundary: hasClash uses <= 1.1.
  for (float dist : {1.099f, 1.100f, 1.101f}) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    atoms.push_back({0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1});
    coords.insert(coords.end(), {0.f, 0.f, 0.f});
    atoms.push_back({1, "B", "ALA", "CA", "C", "ALA", 1, ' ', false, 1});
    coords.insert(coords.end(), {dist, 0.f, 0.f});
    verifyCase(atoms, coords, "exact-1.1A-boundary");
  }

  // 3. Sparse hash fallback (huge bbox > 131072 cells) + exact clash + DSSP across scattered clusters
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 18, 77, 150.f, true, atoms, coords);
    // Move one atom 50,000 A away so denseBboxFits returns false and sparse hash table runs!
    coords[0] = 50000.f; coords[1] = -40000.f; coords[2] = 30000.f;
    verifyCase(atoms, coords, "sparse-hash-fallback");
  }

  // 4. Extreme finite outlier coordinates (|coord| > 1e12) + non-finite NaN/Inf + INT_MIN/INT_MAX seq
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 12, 99, 180.f, false, atoms, coords);
    atoms[0].seq = INT_MIN;
    atoms[8].seq = INT_MAX;
    coords[0] = 1e13f; coords[1] = 1e13f; coords[2] = 1e13f;
    coords[3] = 1e13f; coords[4] = 1e13f; coords[5] = 1e13f;
    coords[6] = std::numeric_limits<float>::quiet_NaN();
    coords[9] = std::numeric_limits<float>::infinity();
    coords[12] = -std::numeric_limits<float>::infinity();
    verifyCase(atoms, coords, "outliers-nan-inf-intmin");
  }

  // 5. Duplicate/overlapping atoms (d2 == 0 and d2 == 0.000121 > 0.0001) + homomer cache
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 20, 55, 160.f, false, atoms, coords);
    // Make chain B identical sequence to chain A (tests fractionDisordered bySequence cache)
    for (size_t i = 0; i < 20 * 8; ++i) {
      atoms[20 * 8 + i].res = atoms[i].res;
      atoms[20 * 8 + i].comp = atoms[i].comp;
    }
    // Exact duplicate coord & 0.011 A offset
    coords[3] = coords[0]; coords[4] = coords[1]; coords[5] = coords[2];
    coords[6] = coords[0] + 0.011f; coords[7] = coords[1]; coords[8] = coords[2];
    verifyCase(atoms, coords, "duplicates-and-homomer");
  }

  // 6. Randomized diff-fuzz across 20 varied protein/complex shapes (monomer..4 chains, compact/medium/sparse)
  for (int tc = 0; tc < 20; ++tc) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    const int nc = (tc % 4) + 1;
    const int res = 15 + (tc * 7) % 65;
    const float vol = (tc % 3 == 0) ? 120.f : (tc % 3 == 1) ? 200.f : 450.f;
    makeStructure(nc, res, 1000 + tc * 17, vol, (tc % 2) == 0, atoms, coords);
    verifyCase(atoms, coords, "random-fuzz");
  }
}

}

int main() {
  testDsspRanges();
  testPdbRoundAndMaxAccessible();
  testAdversarialAndFuzz();
  std::puts("scoregrid parity checks passed");
}
