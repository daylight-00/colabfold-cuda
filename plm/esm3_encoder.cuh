#pragma once
#include "esm3.cuh"

namespace esm3forward {
// The structure codebook consumes neighborhoods of at most 16 residues. Keep
// one chunk in device memory and select the query row after the second block.
__global__ void relativePosition(const Row* rows, const float* table, float* x, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = table[rows[i / 1024].seq * 1024 + i % 1024];
}

__global__ void gatherQueries(const Row* rows, const float* states, float* selected, int k, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int row = (i / 1024) * k;
  selected[i] = rows[row].valid ? states[row*1024 + i%1024] : 0.f;
}

__global__ void nearestCode(const float* z, const float* book, int* ids) {
  __shared__ float errors[256];
  __shared__ int best[256];
  int tx = threadIdx.x;
  float err = INFINITY;
  int id = 0;
  // Each thread compares complete vectors. One block owns one query.
  for (int i = tx; i < 4096; i += blockDim.x) {
    float sum = 0;
    for (int d = 0; d < 128; ++d) {
      float diff = z[blockIdx.x*128 + d] - book[i*128 + d];
      sum += diff*diff;
    }
    if (sum < err) { err = sum; id = i; }
  }
  errors[tx] = err;
  best[tx] = id;
  __syncthreads();
  for (int offset = 128; offset; offset /= 2) {
    if (tx < offset) {
      int other = tx + offset;
      if (errors[other] < errors[tx] || (errors[other] == errors[tx] && best[other] < best[tx])) {
        errors[tx] = errors[other];
        best[tx] = best[other];
      }
    }
    __syncthreads();
  }
  if (!tx) ids[blockIdx.x] = best[0];
}

inline void encodeNeighborhoods(const Row* rows, int queries, int k, int* ids) {
  int n = queries*k;
  constexpr int D = 1024;
  float* x = scratch<float>("vq.x", n*D);
  float* norm = scratch<float>("vq.norm", n*D);
  float* proj = scratch<float>("vq.proj", n*1920);
  auto* vec = scratch<float3>("vq.vec", n*640);
  float* ctx = scratch<float>("vq.ctx", n*384);
  float* ffn = scratch<float>("vq.ffn", n*8192);
  float* gated = scratch<float>("vq.gated", n*4096);
  auto linear = [&](const float* in, const std::string& key, float* out, int count,
                    int width, int channels, float beta=0.f) {
    towerGemm(in,key+"/weight",out,count,width,channels,beta);
    addBias<<<blocks(count*channels),256,0,STREAM>>>(out,Cw(key+"/bias"),count*channels,channels,false);
  };
  relativePosition<<<blocks(n*D),256,0,STREAM>>>(rows,Cw("vq/relative_positional_embedding/embedding/weight"),x,n*D);
  for (int i=0; i<2; ++i) {
    std::string p="vq/transformer/blocks/"+std::to_string(i)+"/";
    std::string g=p+"geom_attn/";
    layerNorm(x,norm,n,D,Cw(g+"s_norm/weight"),Cw(g+"s_norm/bias"));
    linear(norm,g+"proj",proj,n,D,1920);
    project<128><<<blocks(n*640),256,0,STREAM>>>(rows,proj,vec,n);
    geometry<128><<<blocks(n*128*32),256,0,STREAM>>>(rows,vec,ctx,n,k,
        Cw(g+"rotation_scale_per_head"),Cw(g+"distance_scale_per_head"));
    linear(ctx,g+"out_proj",x,n,384,D,1.f);
    layerNorm(x,norm,n,D,Cw(p+"ffn/0/weight"),Cw(p+"ffn/0/bias"));
    linear(norm,p+"ffn/1",ffn,n,D,8192);
    swigluK<float><<<blocks(n*1024),256,0,STREAM>>>(ffn,gated,n,4096);
    linear(gated,p+"ffn/3",x,n,4096,D,1.f);
  }
  gatherQueries<<<blocks(queries*D),256,0,STREAM>>>(rows,x,norm,k,queries*D);
  linear(norm,"vq/pre_vq_proj",proj,queries,D,128);
  nearestCode<<<queries,256,0,STREAM>>>(proj,Cw("vq/codebook/embeddings"),ids);
}

}  // namespace esm3forward
