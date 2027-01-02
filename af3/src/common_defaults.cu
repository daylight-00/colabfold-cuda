// Host-only policy decisions for fl90's dispatch predicates (split out of common.cuh, following tok90_defaults.cu).
//
// No device code, no CUDA headers, and no TLS/mutable pass state live here: common.cuh reads the single live
// source of truth (lfmath::allowApprox{,2}, approxManaged, spattRequested, tomaRequested, SPARSE_PASS,
// PV_HACC_OFF, PV_HACC_HOLD, CONF_LAST_BLOCK, AF3_BS16) and passes plain POD flags into these pure functions.
// Editing a threshold, tail rule, or length range here rebuilds only this tiny TU + relink (~5 s) instead of
// recompiling the ~8-minute af3.cu driver TU.
//
// Environment override precedence and first-call static getenv() caching match common.cuh verbatim.
#if !defined(AF3_ONE_UNIT) || defined(AF3_COMMON_DEFAULTS_INLINE)
#include <algorithm>
#include <cstddef>
#include <cstdlib>

#ifdef AF3_COMMON_DEFAULTS_INLINE
#define FL90_POL_FN inline
#else
#define FL90_POL_FN
#endif

namespace fl90 {
namespace fl90_pol {

FL90_POL_FN int q8LongMax(bool approx2, bool padPass, bool spatt, bool toma) {
  static const int v = getenv("AF3_Q8_LONG_MAX") ? std::max(1408, std::min(2048, atoi(getenv("AF3_Q8_LONG_MAX")))) : 2048;
  return approx2 && padPass && !spatt && !toma ? v : 1408;
}

FL90_POL_FN int qPackedMin(bool approx2, bool spatt, bool toma) {
  static const int v = getenv("AF3_Q_PACKED_MIN") ? std::max(321, atoi(getenv("AF3_Q_PACKED_MIN"))) : 321;
  return approx2 && !spatt && !toma ? std::min(961, v) : 961;
}

FL90_POL_FN int flTail8(int n, bool approx2, bool padPass, bool spatt, bool toma) {
  static const int v = getenv("AF3_TAIL48_8") ? atoi(getenv("AF3_TAIL48_8")) : 13;
  const int last = (n - 1) % 64 + 1, q = (n + 63) / 64;
  return ((v >> (q % 4)) & 1) && (q % 4) != 1 && n >= 961 && n <= q8LongMax(approx2, padPass, spatt, toma) &&
         last > 16 && last <= 32 && approx2 && padPass ? 48 : last;
}

FL90_POL_FN bool qPackedOn(int n, bool approx2, bool padPass, bool spatt, bool toma) {
  static const int lo = getenv("AF3_Q_PACKED") ? atoi(getenv("AF3_Q_PACKED")) : 321;
  static const bool padOff = getenv("AF3_Q_PACKED_PAD") && atoi(getenv("AF3_Q_PACKED_PAD")) == 0;
  const bool rows8 = (n & 7) == 0 || (!padOff && approx2 && padPass);
  return lo > 0 && n >= lo && n >= qPackedMin(approx2, spatt, toma) &&
         n <= q8LongMax(approx2, padPass, spatt, toma) && rows8 &&
         ((n + 63) / 64) % 4 != 1 && flTail8(n, approx2, padPass, spatt, toma) > 32;
}

FL90_POL_FN bool headPairOn(int n) {
  static const int v = getenv("AF3_H_PAIR") ? atoi(getenv("AF3_H_PAIR")) : -1;
  return v >= 0 ? v != 0 : (n >= 1153 && n <= 1280);
}

FL90_POL_FN int blk32kEnv() {
  static const int v = getenv("AF3_BLK32K") ? atoi(getenv("AF3_BLK32K")) : 1;
  return v;
}

FL90_POL_FN int flFastMax(bool k8, bool approx1) {
  static const int e8 = getenv("AF3_FL_FAST_MAX8") ? std::max(1400, atoi(getenv("AF3_FL_FAST_MAX8"))) : -1;
  static const int e16 = getenv("AF3_FL_FAST_MAX16") ? std::max(1400, atoi(getenv("AF3_FL_FAST_MAX16"))) : -1;
  const int e = k8 ? e8 : e16;
  return e > 0 ? e : (approx1 ? 2048 : 1408);
}

FL90_POL_FN int fl195Max8(bool approx1) {
  static const char* raw = getenv("AF3_FL_195_MAX8");
  static const int env = raw ? atoi(raw) : 0;
  return raw ? env : flFastMax(true, approx1);
}

FL90_POL_FN bool p6_16On(bool approx2) {
  static const bool off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                          (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  return approx2 && !off;
}

FL90_POL_FN bool tail48On(bool approx2) {
  static const bool v = !(getenv("AF3_TAIL48") && !atoi(getenv("AF3_TAIL48")));
  return v && p6_16On(approx2);
}

FL90_POL_FN int tail48Min(int q, bool densePass) {
  static const int env = getenv("AF3_TAIL48_MIN") ? std::max(1, atoi(getenv("AF3_TAIL48_MIN"))) : 0;
  if (!densePass) return 17;
  return env ? env : (q == 18 ? 17 : 1);
}

FL90_POL_FN bool tail48Q16(bool densePass) {
  static const bool v = !(getenv("AF3_TAIL48_Q16") && !atoi(getenv("AF3_TAIL48_Q16")));
  return v && densePass;
}

FL90_POL_FN bool tail48Long(bool densePass) {
  static const bool v = !(getenv("AF3_TAIL48_LONG") && !atoi(getenv("AF3_TAIL48_LONG")));
  return v && densePass;
}

FL90_POL_FN int flTail16(int n, bool approx2, bool densePass, bool pvOff, bool pvHold) {
  const int q = (n + 63) / 64, last = (n - 1) % 64 + 1;
  const bool q16 = q == 16 && last >= std::max(17, tail48Min(q, densePass)) && tail48Q16(densePass);
  const bool ql = q > 20 && q <= 32 && (q % 4 == 3 || q % 4 == 0) && tail48Long(densePass);
  return tail48On(approx2) && !pvOff && !pvHold &&
         ((q >= 18 && (q <= 20 || ql) && last >= tail48Min(q, densePass)) || q16) && last <= 32 ? 48 : last;
}

FL90_POL_FN bool p6Tail64On(bool densePass) {
  static const bool v = !(getenv("AF3_P6_TAIL64") && !atoi(getenv("AF3_P6_TAIL64")));
  return v && densePass;
}

FL90_POL_FN bool p6Pad16On(bool densePass) {
  static const bool v = !(getenv("AF3_P6_PAD16") && !atoi(getenv("AF3_P6_PAD16")));
  return v && densePass;
}

FL90_POL_FN bool blk32kP6Win(int n, bool approx2, bool densePass, bool pvOff, bool pvHold) {
  const int q = (n + 63) / 64, last = flTail16(n, approx2, densePass, pvOff, pvHold);
  const bool rh = last > 32 && last <= 48;
  return p6_16On(approx2) &&
         ((q == 16 && rh && ((n & 7) == 0 || p6Pad16On(densePass))) ||
          (q >= 18 && q <= 20 && (rh || last == 64 || (last > 48 && p6Tail64On(densePass)))));
}

FL90_POL_FN bool fl4x3B32On(int n, bool bs16, bool approx2) {
  if (!bs16) return false;
  static const int env = getenv("AF3_4X3_B32") ? atoi(getenv("AF3_4X3_B32")) : 1;
  return env > 0 && p6_16On(approx2) && n >= 785 && n <= 800 && (n & 7) == 0;
}

FL90_POL_FN int blk32kPadEnv() {
  static const int v = getenv("AF3_BLK32K_PAD") ? atoi(getenv("AF3_BLK32K_PAD")) : 3;
  return v;
}

FL90_POL_FN int blk32kPadDenseMax(bool spatt, bool toma) {
  static const char* raw = getenv("AF3_BLK32K_PAD_DENSE_MAX");
  static const int v = raw ? atoi(raw) : 0;
  return raw ? v : (spatt || toma ? 1408 : 2048);
}

FL90_POL_FN bool blk32kPadOneRule(bool approx2) {
  static const bool v = !(getenv("AF3_BLK32K_PAD_ONE") && !atoi(getenv("AF3_BLK32K_PAD_ONE")));
  return v && tail48On(approx2) && blk32kEnv() == 1;
}

FL90_POL_FN bool blk32kPadOn(int n, bool approx2, bool densePass, bool padPass,
                             bool spatt, bool toma, bool pvOff, bool pvHold, bool confLast) {
  if (blk32kPadEnv() <= 0 || (n & 3) == 0 || n < 256 || !approx2) return false;
  static const bool denseShort16Ok =
      !(getenv("AF3_FL_SHORT16_4X3") && !atoi(getenv("AF3_FL_SHORT16_4X3"))) &&
      !(getenv("AF3_FL_S16_RH") && !atoi(getenv("AF3_FL_S16_RH"))) &&
      !(getenv("AF3_FL_4X4") && atoi(getenv("AF3_FL_4X4")) != 0) &&
      !(getenv("AF3_FL_4X3") && !atoi(getenv("AF3_FL_4X3"))) &&
      !getenv("AF3_FL_S16_EF") &&
      !getenv("AF3_FL_PV_HACC") &&
      !(getenv("AF3_FL_192S") && !atoi(getenv("AF3_FL_192S")));
  if (blk32kPadOneRule(approx2)) {
    const bool denseAll = blk32kPadEnv() >= 3 && denseShort16Ok && n <= blk32kPadDenseMax(spatt, toma) &&
                          !pvOff && !pvHold && !confLast;
    if (!padPass && !denseAll) return false;
  } else {
    const bool denseShort16 = (blk32kPadEnv() >= 3) && denseShort16Ok && n >= 1300 && n <= 1408 &&
                              (((n - 1) % 64) + 1) <= 16 && (((n + 63) / 64) % 4) == 2 &&
                              !pvOff && !pvHold && !confLast;
    const int qP = (n + 63) / 64, lP = flTail16(n, approx2, densePass, pvOff, pvHold);
    const bool dense48 = blk32kPadEnv() >= 3 && denseShort16Ok && tail48On(approx2) && qP >= 18 && qP <= 20 &&
                         lP > 32 && lP <= 48 && !pvOff && !pvHold && !confLast;
    if (!padPass && !denseShort16 && !dense48) return false;
  }
  const size_t T = (size_t)(n + 63) / 64;
  return (size_t)256 * n * n + (size_t)32768 * ((n + 3) & ~3) * T <= (size_t)1024 * n * n;
}

FL90_POL_FN bool blk32kOn(int n, bool smOk, bool approx1, bool approx2, bool bs16,
                          bool densePass, bool padPass, bool spatt, bool toma,
                          bool pvOff, bool pvHold, bool confLast) {
  const int v = blk32kEnv();
  const int minN = (v >= 2) ? 769 : (approx1 ? 1300 : 1200);
  return v > 0 && smOk &&
         ((n & 3) == 0 || blk32kPadOn(n, approx2, densePass, padPass, spatt, toma, pvOff, pvHold, confLast)) &&
         (n >= minN || blk32kP6Win(n, approx2, densePass, pvOff, pvHold) || fl4x3B32On(n, bs16, approx2)) &&
         n <= flFastMax(false, approx1);
}

FL90_POL_FN int q16PackedMaxEnv() {
  static const int v = getenv("AF3_Q16_PACKED_MAX") ? atoi(getenv("AF3_Q16_PACKED_MAX")) : 2048;
  return v;
}

FL90_POL_FN bool q16Packed4k1(int n, bool approx2) {
  static const bool on = !(getenv("AF3_Q16_PK_4K1") && !atoi(getenv("AF3_Q16_PK_4K1")));
  return on && (n - 1) % 64 >= 48 && approx2;
}

FL90_POL_FN bool p8Tail16(bool approx2, bool densePass) {
  static const bool v = !(getenv("AF3_P8_TAIL16") && !atoi(getenv("AF3_P8_TAIL16"))) &&
                        !(getenv("AF3_FL_P8") && !atoi(getenv("AF3_FL_P8")));
  return v && approx2 && densePass;
}

FL90_POL_FN bool q16PackedOn(int n, bool approx1, bool approx2, bool approxManaged, bool bs16,
                             bool densePass, bool pvOff, bool pvHold) {
  static const char* raw = getenv("AF3_Q16_PACKED");
  static const int lo = raw ? atoi(raw) : 1281;
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_4X3", "AF3_FL_4X4", "AF3_FL_PER", "AF3_FL_S16_4X2", "AF3_FL_LB", "AF3_FL_PV_HACC",
                           "AF3_FL_S16_EF", "AF3_FL_192S", "AF3_FL_195", "AF3_FL_246", "AF3_FL_EX2", "AF3_FL_S16_RH",
                           "AF3_BLK32K_RH" })
      if (getenv(e)) return false;
    return true;
  }();
  const int qt1 = (n + 63) / 64;
  if ((qt1 % 4) == 2 && (n - 1) % 64 < 16 && !p8Tail16(approx2, densePass)) return false;
  const bool rhP6 = !raw && (blk32kP6Win(n, approx2, densePass, pvOff, pvHold) || fl4x3B32On(n, bs16, approx2));
  return ok && approxManaged && !pvOff && !pvHold &&
         ((lo > 0 && n >= lo && n >= 1089 && qt1 != 16) || rhP6) &&
         n <= q16PackedMaxEnv() && n <= flFastMax(false, approx1) &&
         ((n & 7) == 0 || blk32kPadEnv() >= 2) &&
         ((qt1 % 4) != 1 || fl4x3B32On(n, bs16, approx2) || q16Packed4k1(n, approx2));
}

}  // namespace fl90_pol
}  // namespace fl90

#undef FL90_POL_FN
#endif

