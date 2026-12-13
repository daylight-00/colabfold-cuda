// Exercise every ESM2 head width without requiring the full 3B and 15B checkpoints.
#include "esm2.cuh"
int main() {
  constexpr int rows = 71;
  for (int width : {16, 24, 32, 64, 128}) {
    auto* table = esm2::rotaryTable(rows, width, true);
    std::vector<float2> data(rows*width/2);
    CK(cudaMemcpyAsync(data.data(), table, data.size()*sizeof(float2), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    for (int i=0; i<rows; ++i) for (int j=0; j<width/2; ++j) {
      double theta = i*pow(10000., -2.*j/width);
      float2 cs = data[i*width/2+j];
      if (!(fabs(cs.x-cos(theta))<1e-5 && fabs(cs.y-sin(theta))<1e-5)) return 1;
    }
    printf("ESM2 RoPE width %d OK\n",width);
  }
  releaseScratch();
}
