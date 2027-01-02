// gout90_8_tu.cu - compiles goutTrans90K, goutTrans3K, goutTrans3TinE8K, alone:
// an edit in gout90_8_kernels.cuh rebuilds this file and the link, not af3.cu.
#if !defined(AF3_ONE_UNIT) && !defined(KB_ABL)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "kern_dev.cuh"
#include "trans90_dev.cuh"
#include "flash_tc5_dev.cuh"
#include "flash90_dev.cuh"
#include "gout90_dev.cuh"
namespace gout90 {
#include "gout90_8_kernels.cuh"
template __global__ void goutTrans3K<gout90::ParamsT, false, false, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, false, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, false, true, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, true, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, true, true, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, true, true, true, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsT, true, true, true, true, true, true>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3K<gout90::ParamsTE, false, false, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, false, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, false, true, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, true, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, true, true, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, true, true, true, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3K<gout90::ParamsTE, true, true, true, true, true, true>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3TinE8K<false, false, gout90::ParamsTTin8, false, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<false, true, gout90::ParamsTTin8, false, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<false, true, gout90::ParamsTTin8, true, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<false, true, gout90::ParamsTTin8, true, 0, 1>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<false, true, gout90::ParamsTTin8E, false, 0, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<false, true, gout90::ParamsTTin8E, true, 0, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<true, false, gout90::ParamsTTin8, false, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, false, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 0, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 0, 1>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 2, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 2, 1>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 3, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 3, 1>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 4, 0>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8, true, 4, 1>(const __grid_constant__ ParamsTTin8 p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8E, false, 0, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8E, true, 0, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8E, true, 2, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8E, true, 3, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans3TinE8K<true, true, gout90::ParamsTTin8E, true, 4, 0>(const __grid_constant__ ParamsTTin8E p);
template __global__ void goutTrans90K<false, gout90::ParamsT, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsT, false, true, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsT, false, true, true, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsT, false, true, true, true>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsT, true, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsT, true, true, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, false, true, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, false, true, true, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, false, true, true, true>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, true, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<false, gout90::ParamsTE, true, true, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans90K<true, gout90::ParamsT, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans90K<true, gout90::ParamsTE, false, false, false, false>(const __grid_constant__ ParamsTE p);
}
#endif  // !AF3_ONE_UNIT && !KB_ABL
