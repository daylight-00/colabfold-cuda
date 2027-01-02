#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mfold {

// Bitwise IEEE-754 finiteness test so host -ffast-math / -ffinite-math-only
// cannot fold away NaN/Inf detection.
inline bool isFiniteFloat(float v) {
  static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559,
                "IEEE-754 32-bit float required");
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04X", (unsigned)ch);
          out += buf;
        } else {
          out += (char)ch;
        }
    }
  }
  return out;
}

namespace contacts_detail {

// Order-preserving bitwise IEEE-754 key:
//   +FLT_MAX -> 0x00000000u, ..., +0.0f / -0.0f -> 0x7f7fffffu,
//   -subnorm -> 0x80000001u, ..., -FLT_MAX -> 0xff7fffffu,
//   all NaN / +/-Inf -> 0xffffffffu.
// Pure integer bit manipulation so host -ffast-math / -ffinite-math-only / FTZ
// cannot alter NaN, Inf, signed-zero, or subnormal ordering.
inline std::uint32_t contactScoreSortKey(float v) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) return 0xffffffffu;
  if (bits == 0x80000000u) bits = 0u;  // canonicalize -0.0f to +0.0f
  if ((bits & 0x80000000u) == 0u) return 0x7f7fffffu - bits;
  return bits;
}

struct RankedEntry {
  std::uint32_t key;
  int i;
  int j;
};

inline bool rankedEntryBefore(const RankedEntry& a, const RankedEntry& b) noexcept {
  if (a.key != b.key) return a.key < b.key;
  if (a.i != b.i) return a.i < b.i;
  return a.j < b.j;
}

inline void appendUInt(std::string& out, std::uint64_t v) {
  char buf[24];
  char* end = buf + sizeof(buf);
  char* p = end;
  do {
    *--p = (char)('0' + (v % 10ULL));
    v /= 10ULL;
  } while (v != 0ULL);
  out.append(p, (std::size_t)(end - p));
}

}  // namespace contacts_detail

// Strict weak ordering for MarinFold contact scores: finite scores descending,
// followed by non-finite (NaN/Inf) scores in stable original pair order.
inline bool contactScoreBefore(float a, float b) {
  return contacts_detail::contactScoreSortKey(a) < contacts_detail::contactScoreSortKey(b);
}

inline std::vector<std::pair<int, int>> rankContactPairs(const std::vector<float>& score, int L, int minSep, int top) {
  std::vector<std::pair<int, int>> pairs;
  if (L <= 0 || minSep < 1 || minSep >= L) return pairs;
  const std::size_t nRes = (std::size_t)L;
  if (nRes > std::numeric_limits<std::size_t>::max() / nRes || score.size() < nRes * nRes) return pairs;
  const std::size_t span = (std::size_t)(L - minSep);
  const std::size_t total = span * (span + 1) / 2;
  // For a full ranking, use the return vector as temporary (key, row-major pair).
  // Both indices fit in 15 bits at the program's 2,000-residue limit.
  if (L <= 32768 && (top <= 0 || (std::size_t)top >= total)) {
    pairs.reserve(total);
    for (int i = 0; i < L - minSep; ++i) {
      const float* row = score.data() + (std::size_t)i * nRes;
      for (int j = i + minSep; j < L; ++j) {
        const auto key = contacts_detail::contactScoreSortKey(row[j]);
        pairs.emplace_back((int)((std::int64_t)key - 2147483648LL), (i << 15) | j);
      }
    }
    std::sort(pairs.begin(), pairs.end());
    for (auto& p : pairs) p = {p.second >> 15, p.second & 32767};
    return pairs;
  }
  std::vector<contacts_detail::RankedEntry> entries;
  entries.reserve(total);
  for (int i = 0; i < L - minSep; ++i) {
    const float* row = score.data() + (std::size_t)i * nRes;
    for (int j = i + minSep; j < L; ++j) {
      entries.push_back({contacts_detail::contactScoreSortKey(row[j]), i, j});
    }
  }
  std::size_t outCount = entries.size();
  if (top > 0 && (std::size_t)top < entries.size()) {
    outCount = (std::size_t)top;
    std::nth_element(entries.begin(), entries.begin() + (std::ptrdiff_t)outCount, entries.end(),
                     contacts_detail::rankedEntryBefore);
    std::sort(entries.begin(), entries.begin() + (std::ptrdiff_t)outCount,
              contacts_detail::rankedEntryBefore);
  } else {
    std::sort(entries.begin(), entries.end(), contacts_detail::rankedEntryBefore);
  }
  pairs.reserve(outCount);
  for (std::size_t k = 0; k < outCount; ++k) {
    pairs.push_back({entries[k].i, entries[k].j});
  }
  return pairs;
}

// Returns false immediately on any stream write failure (leaving ferror(f) set).
inline bool writeContactsJson(FILE* f, const std::string& entryId, int L, int minSep, int ensemble,
                              const std::vector<std::pair<int, int>>& pairs, const std::vector<float>& score) {
  if (!f) throw std::invalid_argument("writeContactsJson: null FILE*");
  if (L < 0) throw std::invalid_argument("writeContactsJson: negative L");
  const std::size_t nRes = (std::size_t)L;
  if (!pairs.empty() && nRes > 0 && nRes > std::numeric_limits<std::size_t>::max() / nRes)
    throw std::out_of_range("writeContactsJson: L*L overflows size_t");
  for (const auto& p : pairs) {
    if (p.first < 0 || p.second < 0 || p.first >= L || p.second >= L ||
        (std::size_t)p.first * nRes + (std::size_t)p.second >= score.size())
      throw std::out_of_range("writeContactsJson: pair index out of bounds for L/score");
  }
  const std::string escaped = jsonEscape(entryId);
  constexpr std::size_t kFlushBytes = 65536;
  std::string buf;
  buf.reserve(std::min<std::size_t>(kFlushBytes + 1024, escaped.size() + 128 + pairs.size() * 24));
  auto flushBuf = [&]() -> bool {
    if (buf.empty()) return true;
    const std::size_t n = std::fwrite(buf.data(), 1, buf.size(), f);
    const bool ok = (n == buf.size());
    buf.clear();
    return ok;
  };

  {
    char hdr[160];
    buf += "{\"entry_id\": \"";
    buf += escaped;
    const int n = std::snprintf(hdr, sizeof hdr,
                                "\", \"n_residues\": %d, \"min_seq_separation\": %d, \"method\": \"pairwise\",\n"
                                " \"n_ensemble\": %d, \"pairs\": [",
                                L, minSep, ensemble);
    if (n < 0 || (std::size_t)n >= sizeof(hdr)) return false;
    buf.append(hdr, (std::size_t)n);
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  for (std::size_t k = 0; k < pairs.size(); ++k) {
    if (k) buf.append(", ", 2);
    buf.push_back('[');
    contacts_detail::appendUInt(buf, (std::uint64_t)pairs[k].first + 1ULL);
    buf.append(", ", 2);
    contacts_detail::appendUInt(buf, (std::uint64_t)pairs[k].second + 1ULL);
    buf.push_back(']');
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  buf.append("],\n \"score\": [", 14);
  if (buf.size() >= kFlushBytes && !flushBuf()) return false;

  for (std::size_t k = 0; k < pairs.size(); ++k) {
    if (k) buf.append(", ", 2);
    const float v = score[(std::size_t)pairs[k].first * nRes + (std::size_t)pairs[k].second];
    if (isFiniteFloat(v)) {
      char num[32];
      const int n = std::snprintf(num, sizeof num, "%.6g", (double)v);
      if (n < 0 || (std::size_t)n >= sizeof(num)) return false;
      buf.append(num, (std::size_t)n);
    } else {
      buf.append("null", 4);
    }
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  buf.append("]}\n", 3);
  if (!flushBuf()) return false;
  return std::ferror(f) == 0;
}

}  // namespace mfold
