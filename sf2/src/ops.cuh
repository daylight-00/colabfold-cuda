// SimpleFold2 structure layers. Adapted from Apple SimpleFold2, see LICENSE.apple.
// Single structure, unpadded. Optional BF16 GEMM operands, FP32 accumulation and states.
#pragma once
#include "io.cuh"
#include "attention.cuh"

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
                      const float* weight, const float* bias, const float* mod) {
    int r=blockIdx.x;
    x+=r*d; y+=r*d;
    float s=0;
    for (int j=threadIdx.x; j<d; j+=256) s+=x[j];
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
        y[j]=v;
    }
}
__global__ void addK(float* x, const float* y, const float* gate, int count, int width) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) x[i]+=y[i]*(gate ? gate[i%width] : 1.f);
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
__global__ void attentionK(const float* qkv, float* out, int n, int d, bool local) {
    extern __shared__ float prob[];
    __shared__ float maxima[8];
    int i=threadIdx.x, lane=i%32, warp=i/32, r=blockIdx.x, h=blockIdx.y*64;
    int base=(r/32)*32, lo=local ? max(0,base-48) : 0, hi=local ? min(n,base+80) : n;
    const float* q=qkv+r*3*d+h;
    float a=q[lane], b=q[lane+32], peak=-INFINITY;
    for (int j=lo+warp; j<hi; j+=8) {
        auto k=qkv+j*3*d+d+h;
        float p=warpSum(a*k[lane]+b*k[lane+32])*0.125f;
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
    explicit Packed(const Matrix& m) : pitch((m.cols+7)/8*8) {
        check(int64_t(m.rows)*pitch<=INT_MAX-256,"Oversized BF16 matrix");
        int n=m.rows*pitch;
        __nv_bfloat16* p;
        gpu(cudaMallocAsync(&p,n*sizeof(*p),cudaStreamPerThread));
        data.reset(p,[](__nv_bfloat16* q){ cudaFreeAsync(q,cudaStreamPerThread); });
        packK<<<blocks(n),256>>>(p,m.p(),n,m.cols,pitch);
    }
};

struct Net : Tensors {
    bool tensorAttention=false;
    std::map<string,Packed> packed;
    void prepareBf16() {
        cudaDeviceProp prop;
        gpu(cudaGetDeviceProperties(&prop,0));
        check(prop.major>=8,"--bf16 requires compute capability 8.0 or later");
        if (tensorAttention) {
            cudaFuncAttributes attr;
            gpu(cudaFuncGetAttributes(&attr,attentionBF));
            check(attr.ptxVersion>=80,"BF16 attention needs a build targeting sm_80 or later");
        }
        for (auto& [name,w] : items) {
            if (w.rows==1 || w.cols==1 || name=="velocity_module.linear.weight") continue;
            if (name.size()<7 || name.substr(name.size()-7)!=".weight") continue;
            packed.emplace(name,Packed(w));
            w.data.reset();  // retain dimensions for shape validation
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
    Matrix linear(const Matrix& x, const string& key) const {
        const auto& w=get(key+".weight");
        check(w.cols==x.cols, "Input dimension mismatch at "+key);
        Matrix y(x.rows,w.rows);
        float one=1, zero=0;
        if (w.p()) {
            blas(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,w.rows,x.rows,x.cols,
                             &one,w.p(),x.cols,x.p(),x.cols,&zero,y.p(),w.rows));
        } else {
            auto& b=packed.at(key+".weight");
            Packed a(x);
            blas(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,w.rows,x.rows,b.pitch,
                              &one,b.data.get(),CUDA_R_16BF,b.pitch,a.data.get(),CUDA_R_16BF,a.pitch,
                              &zero,y.p(),CUDA_R_32F,w.rows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
        if (has(key+".bias"))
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
    Matrix attention(const Matrix& x, const string& key, const Matrix& rope, bool local) const {
        int n=x.rows, d=x.cols;
        check(d%64==0 && (local || n<=8192), "Unsupported attention dimensions");
        rope.shape(n,64);
        auto qkv=linear(x,key+".qkv");
        qkv.shape(n,3*d);
        Matrix out(n,d);
        rotateK<<<dim3(n*(d/64),2),32>>>(qkv.p(),rope.p(),ptr(key+".q_norm.scale",64),
                                          ptr(key+".k_norm.scale",64),d/64);
        if (tensorAttention) {
            attentionBF<<<dim3((n+31)/32,d/64),64>>>(qkv.p(),out.p(),n,d,local);
        } else {
            attentionK<<<dim3(n,d/64),256,(local ? 128 : n)*sizeof(float)>>>(qkv.p(),out.p(),n,d,local);
        }
        return linear(out,key+".proj");
    }
    Matrix trunk(Matrix x, const string& name, const Matrix& rope, const Matrix& cond={}) const {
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
            float* m=ada.p();
            auto a=attention(norm(x,"",m),k+"attn",rope,local);
            add(x,a,m ? m+2*d : nullptr);
            auto u=norm(x,"",m ? m+3*d : nullptr);
            auto f=silu(linear(u,k+"mlp.w1"),linear(u,k+"mlp.w3"));
            add(x,linear(f,k+"mlp.w2"),m ? m+5*d : nullptr);
        }
        return x;
    }
};
}  // namespace sf2
