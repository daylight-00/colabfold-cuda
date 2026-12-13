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

inline int structureEncoder(const std::string& bundle, const std::string& path, const std::string& out) {
  std::ifstream file(path,std::ios::binary|std::ios::ate);
  auto size=file.tellg();
  if (size<4) throw std::runtime_error("missing neighborhood data");
  file.seekg(0);
  int n=0;
  file.read((char*)&n,4);
  if (n<1 || n>65534) throw std::runtime_error("invalid number of neighborhoods");
  int k=std::min(n,16);
  if (size != std::streamoff(4+n*k*sizeof(Row))) throw std::runtime_error("invalid neighborhood size");
  M.loadBundle(bundle,"c");
  if (!M.has("c/vq/codebook/embeddings") || lenW("c/vq/codebook/embeddings")!=4096*128)
    throw std::runtime_error("expected a structure encoder bundle");
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  std::vector<int> result(n);
  constexpr int chunk=256;
  int* ids=scratch<int>("vq.codes",chunk);
  Row* rows=scratch<Row>("vq.rows",chunk*k);
  for (int start=0; start<n; start+=chunk) {
    int count=std::min(n-start,chunk);
    std::vector<Row> host(count*k);
    if (!file.read((char*)host.data(),host.size()*sizeof(Row))) throw std::runtime_error("short read");
    for (const auto& row:host)
      if (row.seq<1 || row.seq>65) throw std::runtime_error("invalid relative position");
    CK(cudaMemcpyAsync(rows,host.data(),host.size()*sizeof(Row),cudaMemcpyHostToDevice,STREAM));
    encodeNeighborhoods(rows,count,k,ids);
    CK(cudaMemcpyAsync(result.data()+start,ids,count*sizeof(int),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
  }
  std::ofstream stream(out,std::ios::binary);
  stream.exceptions(std::ios::failbit|std::ios::badbit);
  stream.write((char*)result.data(),n*sizeof(int));
  stream.close();
  releaseScratch();
  CB(cublasDestroy(H));
  return 0;
}
}  // namespace esm3forward
