#pragma once
#include "esmc.cuh"
#include <filesystem>
#include <fstream>

// ESM3 Small Open, one unbatched sample with special tokens already present.
namespace esm3forward {
constexpr int C = 1536, Heads = 256;
struct Row {
  int seq, structure, ss8, sasa, function[8], residue[16], confidence, valid;
  float rotation[9], origin[3];
};
static_assert(sizeof(Row) == 42 * 4);

__global__ void encode(const Row* rows, float* x, int n, const float* seq, const float* avg,
                       const float* conf, const float* structure, const float* ss8, const float* sasa,
                       const float* function, const float* residue) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n*C) return;
  const Row& r = rows[i/C];
  int d = i%C;
  float a = seq[r.seq*C+d] + avg[C+d] + conf[r.confidence*C+d] + structure[r.structure*C+d]
          + ss8[r.ss8*C+d] + sasa[r.sasa*C+d] + function[((d/192)*260 + r.function[d/192])*192+d%192];
  float sum = 0;
  for (int j : r.residue) if (j) sum += residue[j*C+d];
  x[i] = a + sum;
}

// Project five 3-vectors per head to a common frame. Distance queries and keys
// include translation. The head-major layout keeps keys contiguous within a warp.
template<int H>
__global__ void project(const Row* rows, const float* in, float3* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n*H*5) return;
  int r = i/(5*H), v = i%(5*H);
  const Row& row = rows[r];
  const float* x = in + i*3;
  float3 y;
  float* p = &y.x;
  for (int d = 0; d < 3; d++) {
    const float* a = row.rotation + 3*d;
    p[d] = a[0]*x[0]+a[1]*x[1]+a[2]*x[2]+(v >= H*3 ? row.origin[d] : 0.f);
  }
  out[v*n+r] = y;
}

__device__ inline float reduce(float x) {
  for (int i=16; i; i>>=1) x += __shfl_down_sync(0xffffffff, x, i);
  return x;
}

// One warp per query and head, online softmax with no quadratic score allocation.
template<int H>
__global__ void geometry(const Row* rows, const float3* vectors, float* out, int n, int window,
                         const float* rotationScale, const float* distanceScale) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x)/32;
  int h = warp%H, r = warp/H, lane = threadIdx.x%32;
  if (r >= n) return;
  float* dst = out + 3*warp;
  if (!rows[r].valid) {
    if (!lane) dst[0] = dst[1] = dst[2] = 0;
    return;
  }
  const float3* base = vectors+h*n;
  int stride = H*n;
  float3 q = base[r], u = base[3*stride+r];
  float rs = log1pf(expf(rotationScale[h]))/sqrtf(3.f);
  float ds = log1pf(expf(distanceScale[h]))/sqrtf(3.f);
  float m = -INFINITY, z = 0, x = 0, y = 0, b = 0;
  int start = (r/window)*window;
  for (int k=start+lane; k<start+window; k+=32) {
    if (!rows[k].valid) continue;
    float3 a = base[stride+k], v = base[2*stride+k], t = base[4*stride+k];
    float dx=u.x-t.x, dy=u.y-t.y, dz=u.z-t.z;
    float s = rs*(q.x*a.x+q.y*a.y+q.z*a.z)-ds*sqrtf(dx*dx+dy*dy+dz*dz);
    float next=fmaxf(m,s), old=expf(m-next), w=expf(s-next);
    x=x*old+w*v.x; y=y*old+w*v.y; b=b*old+w*v.z; z=z*old+w; m=next;
  }
  float top=m;
  for (int i=16; i; i>>=1) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,i));
  float f=expf(m-top);
  z=reduce(z*f); x=reduce(x*f); y=reduce(y*f); b=reduce(b*f);
  if (!lane) for (int d=0; d<3; ++d) {
    const float* a = rows[r].rotation+d;
    dst[d]=(a[0]*x+a[3]*y+a[6]*b)/z;
  }
}

__global__ void addBias(float* x, const float* bias, int count, int width, bool gelu) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  float a=x[i]+(bias ? bias[i%width] : 0.f);
  x[i]=gelu ? 0.5f*a*(1.f+erff(a*0.7071067811865475f)) : a;
}

inline void geometricBlock(float* x, const Row* rows, const Esmc& e, TowerPrecision precision) {
  int n=e.rows;
  float* norm=scratch<float>("geom.norm", n*C);
  float* proj=scratch<float>("geom.proj", n*3840);
  auto* vec=scratch<float3>("geom.vectors", n*1280);
  float* ctx=scratch<float>("geom.ctx", n*768);
  layerNorm(x,norm,n,C,Cw("geom/s_norm"),nullptr);
  towerGemm(norm,"geom/proj",proj,n,C,3840,0.f,1.f,precision);
  project<Heads><<<blocks(n*1280),256,0,STREAM>>>(rows,proj,vec,n);
  geometry<Heads><<<blocks(n*Heads*32),256,0,STREAM>>>(rows,vec,ctx,n,n,Cw("geom/rotation_scale_per_head"),
                                               Cw("geom/distance_scale_per_head"));
  towerGemm(ctx,"geom/out_proj",x,n,768,C,1.f,1.f/e.residualScale,precision);
}

inline void heads(const float* state, size_t n, const std::string& dir) {
  float* norm=scratch<float>("heads.norm",n*C);
  float* hidden=scratch<float>("heads.hidden",n*C);
  float* act=scratch<float>("heads.act",n*C);
  float* logits=scratch<float>("heads.logits",n*4096);
  layerNorm(state,norm,n,C,Cw("final_norm/scale"),nullptr);
  for (auto [name,width] : std::vector<std::pair<std::string,int>>{
          {"sequence",64},{"structure",4096},{"ss8",11},{"sasa",19},{"function",2080},{"residue",1478}}) {
    std::string p="heads/"+name+"_head/";
    towerGemm(norm,p+"0/weight",hidden,n,C,C);
    addBias<<<blocks(n*C),256,0,STREAM>>>(hidden,Cw(p+"0/bias"),n*C,C,true);
    layerNorm(hidden,act,n,C,Cw(p+"2/weight"),Cw(p+"2/bias"));
    towerGemm(act,p+"3/weight",logits,n,C,width);
    addBias<<<blocks(n*width),256,0,STREAM>>>(logits,Cw(p+"3/bias"),n*width,width,false);
    std::vector<size_t> shape{1,n,(size_t)width};
    if (name=="function") shape={1,n,8,260};
    if (name=="ss8") name="secondary_structure";
    writeNpy(dir+"/"+name+"_logits.npy",download(logits,n*width),shape);
  }
}

inline const float* backbone(const std::vector<Row>& host, const std::string& dir = {}, bool attentions = false,
                             TowerPrecision precision = TowerPrecision::FP32) {
  int n = (int)host.size();
  bool framed=false;
  auto check=[](int id,int limit) {
    if (id<0 || id>=limit) throw std::runtime_error("invalid ESM3 track id");
  };
  for (const Row& r:host) {
    check(r.seq,64); check(r.structure,4101); check(r.ss8,11); check(r.sasa,19);
    check(r.confidence,2); check(r.valid,2);
    for (int v:r.function) check(v,260);
    for (int v:r.residue) check(v,1478);
    framed |= r.valid;
  }
  auto* rows=scratch<Row>("tracks.rows",n);
  CK(cudaMemcpyAsync(rows,host.data(),host.size()*sizeof(Row),cudaMemcpyHostToDevice,STREAM));
  float* x=scratch<float>("tracks.x",n*C);
  encode<<<blocks(n*C),256,0,STREAM>>>(rows,x,n,Cw("embed/weights"),Cw("tracks/plddt"),
      Cw("tracks/structure_per_res_plddt"),Cw("tracks/structure_tokens"),Cw("tracks/ss8"),
      Cw("tracks/sasa"),Cw("tracks/function"),Cw("tracks/residue"));
  Esmc e{n,C,24,4096,48,0,float(sqrt(48./36.))};
  auto* rope=scratch<float2>("tracks.rope",n*32);
  esmcRopeTableK<<<blocks(n*32),256,0,STREAM>>>(rope,n);
  int* chain=scratch<int>("tracks.chain",n);
  CK(cudaMemsetAsync(chain,0,n*sizeof(int),STREAM));
  ESMC_ONE_CHAIN=true;
  std::ofstream stream;
  std::function<void(const float*, size_t)> capture;
  if (attentions) {
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(dir+"/attention.f32",std::ios::binary);
    capture = [&](const float* scores,size_t count) {
      auto hostScores=download(scores,count);
      stream.write(reinterpret_cast<const char*>(hostScores.data()), count*sizeof(float));
    };
  }
  for (int l=0; l<e.layers; ++l)
    esmcBlock(e,x,chain,l,rope,false,[&](float* state) {
      if (!l && framed) geometricBlock(state,rows,e,precision);
    },capture,precision);
  if (attentions) stream.close();
  return x;
}

inline int run(const std::string& bundle, const std::string& precision, const std::string& path,
               const std::string& dir, bool attentions) {
  std::ifstream file(path,std::ios::binary|std::ios::ate);
  auto size=file.tellg();
  if (size<=0 || size%sizeof(Row) || size/sizeof(Row)>65536) throw std::runtime_error("invalid ESM3 row file");
  int n=size/sizeof(Row);
  std::vector<Row> host(n);
  file.seekg(0);
  if (!file.read((char*)host.data(),size)) throw std::runtime_error("short ESM3 input");
  if (precision!="fp32" && precision!="tf32") throw std::runtime_error("expected fp32 or tf32");
  M.loadBundle(bundle,"c");
  if (!M.has("c/geom/proj") || lenW("c/geom/proj")!=3840*C)
    throw std::runtime_error("use the full esm3/convert.py bundle");
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  if (precision=="tf32") CB(cublasSetMathMode(H,CUBLAS_TF32_TENSOR_OP_MATH));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  if (!M.has("c/heads/sequence_head/0/weight")) throw std::runtime_error("expected full ESM3 forward bundle");
  std::filesystem::create_directories(dir);
  const float* x = backbone(host, dir, attentions);
  writeNpy(dir+"/embeddings.npy",download(x,n*C),{1,(size_t)n,C});
  heads(x,n,dir);
  releaseScratch();
  CB(cublasDestroy(H));
  return 0;
}
}  // namespace esm3forward
