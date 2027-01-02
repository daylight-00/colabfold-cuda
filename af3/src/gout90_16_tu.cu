// gout90_16_tu.cu - compiles goutTrans3F16K, goutTrans3Tin16K, alone:
// an edit in gout90_16_kernels.cuh rebuilds this file and the link, not af3.cu.
#if !defined(AF3_ONE_UNIT) && !defined(KB_ABL)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "kern_dev.cuh"
#include "trans90_dev.cuh"
#include "flash_tc5_dev.cuh"
#include "gout90_dev.cuh"
namespace gout90 {
#include "gout90_16_kernels.cuh"
template __global__ void goutTrans3F16K<gout90::ParamsT, false, true, false, false, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, false, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, false, false, true, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, false, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, false, true, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, false, true, true>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, true, false, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, true, true, false>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsT, true, true, false, true, true, true, true, true>(const __grid_constant__ ParamsT p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, false, true, false, false, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, false, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, false, false, true, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, false, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, false, true, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, false, true, true>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, true, false, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, true, true, false>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3F16K<gout90::ParamsTE, true, true, false, true, true, true, true, true>(const __grid_constant__ ParamsTE p);
template __global__ void goutTrans3Tin16K<false, false, false, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<false, true, false, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<false, true, true, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<false, true, true, 11>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<false, true, true, 1>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<true, false, false, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<true, true, false, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<true, true, true, 0>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<true, true, true, 11>(const __grid_constant__ ParamsTTin16 p);
template __global__ void goutTrans3Tin16K<true, true, true, 1>(const __grid_constant__ ParamsTTin16 p);
}
#endif  // !AF3_ONE_UNIT && !KB_ABL
