// nvcc -std=c++17 -O2 -arch=sm_89 af3/test_bias_layout.cu -lcublas -lcublasLt -lcuda -lz -o /tmp/test_bias_layout
#include "src/trunk.cuh"
#include <cassert>

template <class T, bool HeadMajor>
void checkLayout(int n, int stride, int heads, bool swap) {
  const size_t count = (size_t)n * stride * heads;
  float* raw;
  T* bias;
  CK(cudaMallocManaged(&raw, count * sizeof(float)));
  CK(cudaMallocManaged(&bias, count * sizeof(T)));
  for (size_t t = 0; t < count; ++t) raw[t] = float(int(t % 997) - 498);
  CK(cudaMemset(bias, 0xff, count * sizeof(T)));
  layoutBias<HeadMajor>(raw, bias, n, stride, heads, swap, 0.5f);
  CK(cudaStreamSynchronize(STREAM));
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < stride; ++j) {
        int p = swap ? j * n + i : i * n + j;
        float want = j < n ? 0.5f * raw[HeadMajor ? h * n * n + p : p * heads + h] : 0.f;
        assert(float(bias[(h * n + i) * stride + j]) == want);
      }
  CK(cudaFree(raw));
  CK(cudaFree(bias));
}

int main() {
  for (int n : {1, 31, 32, 33, 65, 99, 126, 257})
    for (int align : {8, 64})
      for (bool swap : {false, true}) {
        int stride = (n + align - 1) / align * align;
        checkLayout<half, true>(n, stride, 4, swap);
        checkLayout<half, false>(n, stride, 4, swap);
        checkLayout<float, true>(n, stride, 3, swap);
        checkLayout<float, false>(n, stride, 3, swap);
      }
}
