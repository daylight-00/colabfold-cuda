// rowcol8_90_tu.cu - compiles rowcol8_90's kernels, alone:
// an edit in rowcol8_90_kernels.cuh rebuilds this file and the link, not af3.cu.
// Host launchers stay in rowcol8_90.cuh (in af3.cu) so common.cuh's LF_TLS and CK -> lfExit(1) are preserved.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "kern_dev.cuh"
#define AF3_ROWCOL8_COMPILE_TU 1
#include "rowcol8_90.cuh"
namespace rowcol8_90 {
namespace detail {
template __global__ void ginColOnly90K8<false, false, false, false>(const __grid_constant__ ParamsGC8 p);
template __global__ void ginColOnly90K8<true, false, false, false>(const __grid_constant__ ParamsGC8 p);
template __global__ void ginColOnly90K8<true, false, false, true>(const __grid_constant__ ParamsGC8 p);
template __global__ void ginColOnly90K8<true, false, true, false>(const __grid_constant__ ParamsGC8 p);
template __global__ void ginColOnly90K8<true, false, true, true>(const __grid_constant__ ParamsGC8 p);
template __global__ void ginColOnly90K8<true, true, false, false>(const __grid_constant__ ParamsGC8 p);
template __global__ void goutTrans3K8Both<false, false, false>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8Both<false, false, true>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8Both<true, false, false>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8Both<true, false, true>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<false, false, 0>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<false, false, 11>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<false, false, 1>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<true, false, 0>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<true, false, 11>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3K8HalfW2<true, false, 1>(const __grid_constant__ ParamsGT3B8 p);
template __global__ void goutTrans3TinE8KBoth<false, false, false, false, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, false, false, true, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, false, false, true, 11>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, false, false, true, 1>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, true, false, false, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, true, false, true, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, true, false, true, 11>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<false, true, false, true, 1>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, false, false, false, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, false, false, true, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, false, false, true, 11>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, false, false, true, 1>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, true, false, false, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, true, false, true, 0>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, true, false, true, 11>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBoth<true, true, false, true, 1>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBothOpt<false, false, false>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBothOpt<false, true, false>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBothOpt<true, false, false>(const __grid_constant__ ParamsGT3TinB8 p);
template __global__ void goutTrans3TinE8KBothOpt<true, true, false>(const __grid_constant__ ParamsGT3TinB8 p);
} // namespace detail
} // namespace rowcol8_90
#endif  // AF3_ONE_UNIT
