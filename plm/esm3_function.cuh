#pragma once
#include "esm2.cuh"
#include "esm3.cuh"

namespace esm3forward {
__global__ void meanBits(const float* hidden, float* pooled) {
  int d=blockIdx.x*blockDim.x+threadIdx.x;
  float sum=0;
  for (int bit=0; bit<64; ++bit) sum+=hidden[bit*1024+d];
  pooled[d]=sum/64.f;
}

// Decode each 8-token vector independently, then batch the three wide output
// projections. Output ordering matches the SDK's numeric decoder forward.
inline int functionDecoder(const std::string& bundle, const std::string& path, const std::string& dir) {
  std::ifstream file(path,std::ios::binary|std::ios::ate);
  auto bytes=file.tellg();
  if (bytes<=0 || bytes%32 || bytes>65536*32) throw std::runtime_error("expected [N,8] function ids");
  int n=bytes/32;
  std::vector<int> tokens(n*8), bits(n*64);
  file.seekg(0);
  if (!file.read((char*)tokens.data(),bytes)) throw std::runtime_error("short function input");
  for (int i=0; i<n; ++i) {
    bool special=false;
    for (int j=0; j<8; ++j) {
      int id=tokens[i*8+j];
      if (id<0 || id>=260) throw std::runtime_error("function id outside vocabulary");
      special |= id<4;
    }
    if (!special) for (int b=0; b<64; ++b)
      bits[i*64+b]=2*b+(((tokens[i*8+b%8]-4)>>(b/8))&1);
  }
  M.loadBundle(bundle,"e");
  if (!M.has("e/heads/interpro_logits/3/bias") || lenW("e/esm2/embed/weights")!=128*1024)
    throw std::runtime_error("expected a function decoder bundle");
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  std::filesystem::create_directories(dir);
  int* ids=scratch<int>("func.ids",n*64);
  CK(cudaMemcpyAsync(ids,bits.data(),bits.size()*sizeof(int),cudaMemcpyHostToDevice,STREAM));
  float* hidden=scratch<float>("func.hidden",64*1024);
  float* pooled=scratch<float>("func.pooled",n*1024);
  for (int i=0; i<n; ++i) {
    esm2::embedChain({3,1024,8,4096,1.f},ids+i*64,64,hidden,true,false);
    meanBits<<<4,256,0,STREAM>>>(hidden,pooled+i*1024);
  }
  // Bound temporary device memory independently of sequence length.
  int chunk=std::min(n,256);
  float* h=scratch<float>("func.h",chunk*4096);
  float* a=scratch<float>("func.a",chunk*4096);
  float* logits=scratch<float>("func.logits",chunk*58641);
  for (std::string head : {"interpro_logits","keyword_logits","keyword_tfidf"}) {
    int width = head=="interpro_logits" ? 29026 : 58641;
    std::string p="e/heads/"+head+"/";
    std::ofstream stream(dir+"/"+head+".f32",std::ios::binary);
    stream.exceptions(std::ios::failbit|std::ios::badbit);
    for (int start=0; start<n; start+=chunk) {
      int count=std::min(chunk,n-start);
      gemm(pooled+start*1024,W(p+"0/weight"),h,count,1024,4096);
      addBias<<<blocks(count*4096),256,0,STREAM>>>(h,W(p+"0/bias"),count*4096,4096,true);
      layerNorm(h,a,count,4096,W(p+"2/weight"),W(p+"2/bias"));
      gemm(a,W(p+"3/weight"),logits,count,4096,width);
      addBias<<<blocks(count*width),256,0,STREAM>>>(logits,W(p+"3/bias"),count*width,width,false);
      auto values=download(logits,count*width);
      stream.write((char*)values.data(),values.size()*sizeof(float));
    }
    stream.close();
  }
  releaseScratch();
  CB(cublasDestroy(H));
  return 0;
}
}  // namespace esm3forward
