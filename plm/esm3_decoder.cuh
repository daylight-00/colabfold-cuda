#pragma once
#include "esm3.cuh"

namespace esm3forward {
// Pairwise prediction head uses the product and difference of two projections.
// Tile the pair dimension to avoid retaining all hidden channels for long chains.
__global__ void pairFeatures(const float* x, float* out, size_t start, int count, int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count*64) return;
  int d=i%64, local=i/64;
  size_t pair=start+local;
  float q=x[(pair%n)*128+d], k=x[(pair/n)*128+64+d];
  out[local*128+d]=q*k;
  out[local*128+64+d]=q-k;
}

__global__ void alignedError(const float* logits, const int* ids, float* pae, float* tm,
                             size_t start, int count, int n, float d0) {
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row>=count) return;
  size_t pair=start+row;
  if (ids[pair/n]>=4096 || ids[pair%n]>=4096) {
    pae[pair]=16.f;
    tm[pair]=0.f;
    return;
  }
  const float* x=logits+row*64;
  float m=x[0];
  for (int i=1; i<64; ++i) m=fmaxf(m,x[i]);
  float sum=0, e=0, t=0;
  for (int i=0; i<64; ++i) {
    float p=expf(x[i]-m), center=.5f*i+.25f, r=center/d0;
    e+=p*center;
    t+=p/(1+r*r);
    sum+=p;
  }
  pae[pair]=e/sum;
  tm[pair]=t/sum;
}

inline void decodePair(const float* state, const int* ids, int n, int residues, const std::string& dir) {
  const std::string p="decode/pairwise_classification_head/";
  float* down=scratch<float>("decode.down", n*128);
  towerGemm(state,p+"downproject/weight",down,n,1280,128);
  size_t pairs=(size_t)n*n;
  const size_t tile=std::min<size_t>(pairs,16384);
  float* hidden=scratch<float>("decode.pair.h",tile*128);
  float* act=scratch<float>("decode.pair.a",tile*128);
  float* pae=scratch<float>("decode.pae",pairs);
  float* tm=scratch<float>("decode.tm",pairs);
  float d0=1.24f*cbrtf((float)std::max(19,residues)-15.f)-1.8f;
  for (size_t start=0; start<pairs; start+=tile) {
    int count=(int)std::min(tile,pairs-start);
    pairFeatures<<<blocks(count*64),256,0,STREAM>>>(down,act,start,count,n);
    towerGemm(act,p+"linear1/weight",hidden,count,128,128);
    addBias<<<blocks(count*128),256,0,STREAM>>>(hidden,nullptr,count*128,128,true);
    layerNorm(hidden,act,count,128,Cw(p+"norm/weight"),Cw(p+"norm/bias"));
    towerGemm(act,p+"linear2/weight",hidden,count,128,64);
    alignedError<<<blocks(count),256,0,STREAM>>>(hidden,ids,pae,tm,start,count,n,d0);
  }
  writeNpy(dir+"/pae.npy",download(pae,pairs),{1,(size_t)n,(size_t)n});
  auto scores=download(tm,pairs);
  double best=0;
  for (int i=0; i<n; ++i) {
    double sum=0;
    for (int j=0; j<n; ++j) sum+=scores[(size_t)i*n+j];
    best=std::max(best,sum);
  }
  writeNpy(dir+"/ptm.npy",{(float)(best/std::max(1,residues))},{1});
}

inline int structureDecoder(const std::string& bundle, const std::string& path, const std::string& dir) {
  std::ifstream file(path,std::ios::binary|std::ios::ate);
  auto size=file.tellg();
  if (size<12 || size>65536*4 || size%4) throw std::runtime_error("invalid token length");
  int n=(int)(size/4);
  file.seekg(0);
  std::vector<int> host(n);
  if (!file.read((char*)host.data(),size) || host.front()!=4098 || host.back()!=4097)
    throw std::runtime_error("expected BOS and EOS in structure tokens");
  int residues=0;
  for (int v:host) {
    if (v<0 || v>4100) throw std::runtime_error("invalid structure token");
    if (v<4096) ++residues;
  }
  M.loadBundle(bundle,"c");
  if (!M.has("c/decode/plddt_head/output/bias") || lenW("c/embed/weights")!=4101*1280)
    throw std::runtime_error("expected a structure decoder bundle");
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  std::filesystem::create_directories(dir);
  int* ids=scratch<int>("decode.ids",n);
  int* chain=scratch<int>("decode.chain",n);
  CK(cudaMemcpyAsync(ids,host.data(),size,cudaMemcpyHostToDevice,STREAM));
  CK(cudaMemsetAsync(chain,0,size,STREAM));
  Esmc e{n,1280,20,3584,30,0,1.f};
  esmcTower(e,ids,chain,[&](int layer,const float* state) {
    if (layer!=e.layers) return;
    float* hidden=scratch<float>("decode.h",n*1280);
    float* act=scratch<float>("decode.a",n*1280);
    auto predict=[&](const std::string& name,const std::string& first,const std::string& last,
                     int width,const std::string& filename) {
      std::string p="decode/"+name+"/";
      towerGemm(state,p+first+"/weight",hidden,n,1280,1280);
      addBias<<<blocks(n*1280),256,0,STREAM>>>(hidden,Cw(p+first+"/bias"),n*1280,1280,true);
      layerNorm(hidden,act,n,1280,Cw(p+"norm/weight"),Cw(p+"norm/bias"));
      towerGemm(act,p+last+"/weight",hidden,n,1280,width);
      addBias<<<blocks(n*width),256,0,STREAM>>>(hidden,Cw(p+last+"/bias"),n*width,width,false);
      writeNpy(dir+"/"+filename,download(hidden,n*width),{(size_t)n,(size_t)width});
    };
    predict("affine_output_projection","ffn1","proj",23,"affine.npy");
    predict("plddt_head","dense","output",50,"confidence.npy");
    decodePair(state,ids,n,residues,dir);
  });
  releaseScratch();
  CB(cublasDestroy(H));
  return 0;
}
} // namespace esm3forward
