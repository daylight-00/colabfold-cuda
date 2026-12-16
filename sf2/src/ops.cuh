// SimpleFold2 structure layers. Adapted from Apple SimpleFold2, see LICENSE.apple.
// Single structure, unpadded. Optional BF16 GEMM operands, FP32 accumulation and states.
#pragma once
#include "io.cuh"
#include "attention.cuh"
#include "tune.cuh"

namespace sf2 {
__device__ float warpSum(float v) {
    for (int d=16; d>0; d/=2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}
__device__ float blockSum(float v) {
    __shared__ float s[8];
    int i=threadIdx.x;
    v = warpSum(v);
    __syncthreads();
    if (i%32==0) s[i/32]=v;
    __syncthreads();
    return warpSum(i%32<8 ? s[i%32] : 0.f);
}
__global__ void normK(const float* x, float* y, int d, float eps,
                      const float* weight, const float* bias, const float* mod,
                      __nv_bfloat16* packed=nullptr, float* residual=nullptr,
                      const float* delta=nullptr, const float* gate=nullptr, const float* projBias=nullptr) {
    int r=blockIdx.x;
    x+=r*d;
    float s=0;
    for (int j=threadIdx.x; j<d; j+=256) {
        float v=x[j];
        if (delta) {
            float u=delta[r*d+j];
            if (projBias) u+=projBias[j];
            v+=u*(gate ? gate[j] : 1.f);
            residual[r*d+j]=v;
        }
        s+=v;
    }
    float mean=blockSum(s)/d;
    s=0;
    for (int j=threadIdx.x; j<d; j+=256) {
        float v=x[j]-mean;
        s+=v*v;
    }
    float inv=rsqrtf(blockSum(s)/d+eps);
    for (int j=threadIdx.x; j<d; j+=256) {
        float v=(x[j]-mean)*inv;
        if (weight) v=v*weight[j]+bias[j];
        if (mod) v=v*(1.f+mod[d+j])+mod[j];
        if (packed) packed[r*d+j]=__float2bfloat16_rn(v);
        else y[r*d+j]=v;
    }
}
__global__ void addK(float* x, const float* y, const float* gate, int count, int width, const float* bias=nullptr) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) {
        float v=y[i];
        if (bias) v+=bias[i%width];
        x[i]+=v*(gate ? gate[i%width] : 1.f);
    }
}
void add(Matrix& x, const Matrix& y, const float* gate=nullptr) {
    y.shape(x.rows, x.cols);
    addK<<<blocks(x.size()),256>>>(x.p(),y.p(),gate,x.size(),x.cols);
}
__global__ void biasK(float* x, const float* b, int n, int d) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) x[i]+=b[i%d];
}
__global__ void siluK(float* out, const float* x, const float* up, int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) out[i]=x[i]/(1.f+expf(-x[i]))*(up ? up[i] : 1.f);
}
Matrix silu(const Matrix& x, const Matrix& up={}) {
    if (up.p()) up.shape(x.rows,x.cols);
    Matrix y(x.rows,x.cols);
    siluK<<<blocks(x.size()),256>>>(y.p(),x.p(),up.p(),x.size());
    return y;
}

// Each warp rotates a 64-wide head in adjacent real/imaginary pairs,
// then applies the checkpoint's RMS normalization (epsilon outside sqrt).
__global__ void rotateK(float* qkv, const float* rope, const float* qw, const float* kw, int heads) {
    int lane=threadIdx.x, h=blockIdx.x%heads, r=blockIdx.x/heads, k=blockIdx.y;
    float* x=qkv+((3*r+k)*heads+h)*64+2*lane;
    float a=x[0], b=x[1], c=rope[64*r+2*lane], s=rope[64*r+2*lane+1];
    float re=a*c-b*s, im=a*s+b*c;
    float rms=sqrtf(warpSum(re*re+im*im))*0.125f+1.e-8f;
    auto w=(k ? kw : qw)+2*lane;
    x[0]=re/rms*w[0]; x[1]=im/rms*w[1];
}

// One CTA per query/head. Keep just its valid scores, never a square atom mask.
// Atom query blocks of 32 see a 128-key window clipped at either end.
__global__ void attentionK(const float* qkv, float* out, int n, int d, bool local, const float* pair=nullptr) {
    qkv+=size_t(blockIdx.z)*n*3*d;
    out+=size_t(blockIdx.z)*n*d;
    extern __shared__ float prob[];
    __shared__ float maxima[8];
    int i=threadIdx.x, lane=i%32, warp=i/32, r=blockIdx.x, h=blockIdx.y*64;
    int base=(r/32)*32, lo=local ? max(0,base-48) : 0, hi=local ? min(n,base+80) : n;
    const float* q=qkv+r*3*d+h;
    float a=q[lane], b=q[lane+32], peak=-INFINITY;
    for (int j=lo+warp; j<hi; j+=8) {
        auto k=qkv+j*3*d+d+h;
        float p=warpSum(a*k[lane]+b*k[lane+32])*0.125f;
        if (pair) p+=pair[(r*n+j)*(d/64)+blockIdx.y];
        if (!lane) prob[j-lo]=p;
        peak=fmaxf(peak,p);
    }
    if (!lane) maxima[warp]=peak;
    __syncthreads();
    for (int j=0; j<8; ++j) peak=fmaxf(peak,maxima[j]);
    float partial=0;
    for (int j=i; j<hi-lo; j+=256) {
        prob[j]=expf(prob[j]-peak);
        partial+=prob[j];
    }
    float total=blockSum(partial);
    if (i<64) {
        float y=0;
        for (int j=lo; j<hi; ++j) y+=prob[j-lo]*qkv[j*3*d+2*d+h+i];
        out[r*d+h+i]=y/total;
    }
}

// Pad the input dimension of the atom and residue projections for Tensor Cores.
// Only the GEMM inputs are reduced. Bias, LayerNorm, residuals and the sampler
// stay in FP32. The original safetensors are never modified.
__global__ void packK(__nv_bfloat16* dst, const float* src, int n, int d, int pitch) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    if (d==pitch) {
        dst[i]=__float2bfloat16_rn(src[i]);
        return;
    }
    int j=i%pitch;
    dst[i]=__float2bfloat16_rn(j<d ? src[(i/pitch)*d+j] : 0.f);
}
struct Packed {
    int pitch;
    std::shared_ptr<__nv_bfloat16> data;
    Packed(int rows, int cols) : pitch((cols+7)/8*8) {
        check(int64_t(rows)*pitch<=INT_MAX-256,"Oversized BF16 matrix");
        int n=rows*pitch;
        __nv_bfloat16* p;
        gpu(cudaMallocAsync(&p,n*sizeof(*p),cudaStreamPerThread));
        data.reset(p,[](__nv_bfloat16* q){ cudaFreeAsync(q,cudaStreamPerThread); });
    }
    explicit Packed(const Matrix& m) : Packed(m.rows,m.cols) {
        int n=m.rows*pitch;
        packK<<<blocks(n),256>>>(data.get(),m.p(),n,m.cols,pitch);
    }
};

// Gate and value are adjacent halves of each row. Round once at the
// input to w2, after the FP32 SiLU and multiply.
__global__ void swiPackK(__nv_bfloat16* dst, const float* pair, int n, int h,
                         const float* b1, const float* b3) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int j=i%h, k=2*i-j;
    float a=pair[k], b=pair[k+h];
    if (b1) a+=b1[j];
    if (b3) b+=b3[j];
    dst[i]=__float2bfloat16_rn(a/(1.f+expf(-a))*b);
}

// A step selects one row before graph replay. All poses use the same time
// and length. Captured kernels only reference the fixed current row.
struct Conditions {
    Matrix all, current;
    std::map<string,int> offsets;
    const float* at(const string& key) const { return current.p()+offsets.at(key); }
    void select(int step) const {
        gpu(cudaMemcpyAsync(current.p(),all.p()+size_t(step)*all.cols,current.bytes(),
                            cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    }
};

struct Net : Tensors {
    bool fast=false;
    mutable GemmPlans plans;
    bool tensorAttention=false;
    std::map<string,Packed> packed;
    void loadBf16(const fs::path& dir) {
        cudaDeviceProp prop;
        gpu(cudaGetDeviceProperties(&prop,0));
        check(prop.major>=8,"--bf16 requires compute capability 8.0 or later");
        if (tensorAttention) {
            cudaFuncAttributes attr;
            gpu(cudaFuncGetAttributes(&attr,attentionBF));
            check(attr.ptxVersion>=80,"BF16 attention needs a build targeting sm_80 or later");
        }
        // Stream each projection directly into its final precision. A 3B
        // checkpoint would otherwise need the full 13 GB FP32 allocation.
        weights(dir,[&](const string& name,Matrix& w) {
            if (w.rows==1 || w.cols==1 || name=="velocity_module.linear.weight") return;
            if (name.size()<7 || name.substr(name.size()-7)!=".weight") return;
            packed.emplace(name,Packed(w));
            w.data.reset();  // retain dimensions for shape validation
        });
        if (fast) {
            for (const auto& [name,w] : items) {
                const string tail=".mlp.w1.weight";
                if (name.size()<tail.size() || name.substr(name.size()-tail.size())!=tail) continue;
                string other=name.substr(0,name.size()-tail.size())+".mlp.w3.weight";
                get(other).shape(w.rows,w.cols);
                check(w.rows%8==0 && w.rows<=INT_MAX/2,"Invalid SwiGLU width");
                Packed pair(2*w.rows,w.cols);
                size_t half=size_t(w.rows)*pair.pitch;
                auto copy=[&](const string& key, size_t offset) {
                    gpu(cudaMemcpyAsync(pair.data.get()+offset,packed.at(key).data.get(),
                                        half*sizeof(__nv_bfloat16),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
                    packed.erase(key);
                };
                copy(name,0);
                copy(other,half);
                packed.emplace(name,std::move(pair));
            }
        }
    }
    cublasHandle_t handle;
    explicit Net(bool tf32) {
        blas(cublasCreate(&handle));
        blas(cublasSetStream(handle,cudaStreamPerThread));
        if (tf32) blas(cublasSetMathMode(handle,CUBLAS_TF32_TENSOR_OP_MATH));
    }
    ~Net() { cublasDestroy(handle); }
    // The published structure configurations share head width and window sizes.
    // Never silently accept a truncated stack or a confidence checkpoint.
    void validate() const {
        struct Spec { int width, tensors, encoder, flow, decoder; };
        const Spec specs[]={{768,239,8,8,2},{1024,325,12,12,3},
                            {1280,411,16,16,4},{2048,591,20,28,6}};
        for (auto spec : specs) {
            if (get("residue_input_proj.proj.weight").rows!=spec.width) continue;
            check(items.size()==size_t(spec.tensors),"Unexpected structure tensor count");
            auto stack=[&](string name, int depth) {
                for (int i=0; i<depth; ++i)
                    get(name+".blocks."+std::to_string(i)+".attn.qkv.weight");
            };
            stack("atom_encoder",2);
            stack("encoding_trunk",spec.encoder);
            stack("flow_trunk",spec.flow);
            stack("atom_decoder",spec.decoder);
            return;
        }
        throw std::runtime_error("Unknown SimpleFold2 structure network");
    }
    const float* bias(const string& key,int d) const {
        return has(key+".bias") ? ptr(key+".bias",d) : nullptr;
    }
    void gemm(const Packed& a, const string& key, Matrix& y) const {
        auto& w=packed.at(key+".weight");
        check(w.pitch==a.pitch,"Invalid packed input");
        plans.multiply(handle,w.data.get(),a.data.get(),y.p(),y.cols,y.rows,w.pitch);
    }
    Matrix linear(const Matrix& x, const string& key, bool withBias=true) const {
        const auto& w=get(key+".weight");
        check(w.cols==x.cols, "Input dimension mismatch at "+key);
        Matrix y(x.rows,w.rows);
        float one=1, zero=0;
        if (w.p()) {
            blas(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,w.rows,x.rows,x.cols,
                             &one,w.p(),x.cols,x.p(),x.cols,&zero,y.p(),w.rows));
        } else {
            gemm(Packed(x),key,y);
        }
        if (withBias && has(key+".bias"))
            biasK<<<blocks(y.size()),256>>>(y.p(),ptr(key+".bias",y.cols),y.size(),y.cols);
        return y;
    }
    Matrix norm(const Matrix& x, const string& key="", const float* mod=nullptr) const {
        Matrix y(x.rows,x.cols);
        auto w=key.empty() ? nullptr : ptr(key+".weight",x.cols);
        auto b=key.empty() ? nullptr : ptr(key+".bias",x.cols);
        normK<<<x.rows,256>>>(x.p(),y.p(),x.cols,w ? 1e-5f : 1e-6f,w,b,mod);
        return y;
    }
    Matrix project(const Matrix& x, const string& key) const {
        return norm(linear(x,key+".proj"),key+".norm");
    }
    Matrix attention(const Matrix& x, const string& key, const Matrix& rope, bool local,
                     int batch, const float* mod, const float* pair=nullptr) const {
        int n=x.rows/batch, d=x.cols;
        check(d%64==0 && (local || n<=8192), "Unsupported attention dimensions");
        rope.shape(x.rows,64);
        Matrix qkv;
        if (fast) {
            get(key+".qkv.weight").shape(3*d,d);
            Packed normed(x.rows,d);
            normK<<<x.rows,256>>>(x.p(),nullptr,d,1e-6f,nullptr,nullptr,mod,normed.data.get());
            qkv=Matrix(x.rows,3*d);
            gemm(normed,key+".qkv",qkv);
            if (auto b=bias(key+".qkv",3*d))
                biasK<<<blocks(qkv.size()),256>>>(qkv.p(),b,qkv.size(),qkv.cols);
        } else {
            qkv=linear(norm(x,"",mod),key+".qkv");
        }
        qkv.shape(x.rows,3*d);
        Matrix out(x.rows,d);
        rotateK<<<dim3(x.rows*(d/64),2),32>>>(qkv.p(),rope.p(),ptr(key+".q_norm.scale",64),
                                          ptr(key+".k_norm.scale",64),d/64);
        if (tensorAttention && !pair) {
            attentionBF<<<dim3((n+31)/32,d/64,batch),64>>>(qkv.p(),out.p(),n,d,local);
        } else {
            attentionK<<<dim3(n,d/64,batch),256,(local ? 128 : n)*sizeof(float)>>>(qkv.p(),out.p(),n,d,local,pair);
        }
        return linear(out,key+".proj",!fast);
    }
    void fastMlp(Matrix& x, const Matrix& attn, const string& k, const float* m) const {
        int d=x.cols, rows=x.rows;
        attn.shape(rows,d);
        auto mlp=k+"mlp.";
        int h=get(mlp+"w1.weight").rows;
        get(mlp+"w1.weight").shape(h,d);
        get(mlp+"w2.weight").shape(d,h);
        Packed normed(rows,d);
        normK<<<rows,256>>>(x.p(),nullptr,d,1e-6f,nullptr,nullptr,m ? m+3*d : nullptr,
                            normed.data.get(),x.p(),attn.p(),m ? m+2*d : nullptr,bias(k+"attn.proj",d));
        Matrix pair(rows,2*h);
        gemm(normed,mlp+"w1",pair);
        Packed hidden(rows,h);
        swiPackK<<<blocks(rows*h),256>>>(hidden.data.get(),pair.p(),rows*h,h,
                                         bias(mlp+"w1",h),bias(mlp+"w3",h));
        Matrix delta(rows,d);
        gemm(hidden,mlp+"w2",delta);
        addK<<<blocks(x.size()),256>>>(x.p(),delta.p(),m ? m+5*d : nullptr,x.size(),d,bias(mlp+"w2",d));
    }
    Matrix trunk(Matrix x, const string& name, const Matrix& rope, const Matrix& cond={},
                 int batch=1, const Conditions* cache=nullptr) const {
        int d=x.cols;
        bool local=name=="atom_encoder" || name=="atom_decoder";
        Matrix c;
        if (cond.p()) c=silu(cond);
        for (int i=0; ; ++i) {
            string k=name+".blocks."+std::to_string(i)+".";
            if (i && !has(k+"attn.qkv.weight")) break;
            Matrix ada;
            if (c.p()) {
                ada=linear(c,k+"adaLN_modulation.adaLN_modulation.1");
                ada.shape(1,6*d);
            }
            const float* m=cache ? cache->at(k) : ada.p();
            auto a=attention(x,k+"attn",rope,local,batch,m);
            if (fast) {
                fastMlp(x,a,k,m);
                continue;
            }
            add(x,a,m ? m+2*d : nullptr);
            auto u=norm(x,"",m ? m+3*d : nullptr);
            auto f=silu(linear(u,k+"mlp.w1"),linear(u,k+"mlp.w3"));
            add(x,linear(f,k+"mlp.w2"),m ? m+5*d : nullptr);
        }
        return x;
    }
};
}  // namespace sf2
