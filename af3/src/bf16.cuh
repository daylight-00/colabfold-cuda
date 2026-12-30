// Contiguous FP32 -> BF16 conversion shared by the bundle and safetensors loaders.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void toBf16WK(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)in & 15) == 0) && (((uintptr_t)out & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + t);
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(out)[t] = u;
    }
    return;
  }
  if (t < n) out[t] = __float2bfloat16(in[t]);
}

inline void packBf16(const float* in, __nv_bfloat16* out, size_t n, cudaStream_t stream) {
  size_t threads = !(n & 3) && !((uintptr_t)in & 15) && !((uintptr_t)out & 7) ? n / 4 : n;
  toBf16WK<<<(threads + 255) / 256, 256, 0, stream>>>(in, out, n);
}
