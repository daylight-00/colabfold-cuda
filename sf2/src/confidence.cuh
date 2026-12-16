// SimpleFold2-Confidence. Native implementation of Apple's head, see ../NOTICE.
#pragma once
#include "sampler.cuh"
#include "sequence.cuh"

namespace sf2 {
// Pair matrices are stored as [T*T,64] except during the triangle GEMMs.
__global__ void pairInit(float* z,const float* a,const float* b,const float* xyz,
                         const float* rep,const float* bins,const float* w,int t) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k>=t*t*64) return;
    int i=k/64/t,j=k/64%t,c=k%64;
    float d=0;
    for (int r=0;r<3;++r) {
        float delta=xyz[int(rep[i])*3+r]-xyz[int(rep[j])*3+r];
        d+=delta*delta;
    }
    int bin=0;
    for (int l=0;l<39;++l) bin+=sqrtf(d)>bins[l];
    z[k]=a[64*i+c]+b[64*j+c]+w[c*40+bin];
}
__global__ void outerUpdate(float* z,const float* x,int t) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<t*t*64) z[k]+=x[(k/64/t)*128+k%64]+x[(k/64%t)*128+64+k%64];
}
__global__ void gateTranspose(float* dst,const float* x,const float* g,int rows) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<rows*64) dst[(k%64)*rows+k/64]=x[k]/(1.f+expf(-g[k]));
}
__global__ void restorePair(float* dst,const float* x,int rows) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<rows*64) dst[k]=x[(k%64)*rows+k/64];
}
__global__ void gatedPairAdd(float* z,const float* x,const float* g,int n) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<n) z[k]+=x[k]/(1.f+expf(-g[k]));
}
__global__ void symPair(float* dst,const float* x,int t) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<t*t*64) dst[k]=x[k]+x[((k/64%t)*t+k/64/t)*64+k%64];
}
__global__ void clipValues(float* x,int n,float lo,float hi) {
    int k=blockIdx.x*256+threadIdx.x;
    if (k<n) x[k]=fminf(hi,fmaxf(lo,x[k]));
}
__global__ void confidencePlddt(float* out,const float* x,const float* weights,
                                 const float* map,const float* ranges) {
    int atom=blockIdx.x,token=int(map[atom]),pos=min(atom-int(ranges[token]),23);
    int i=threadIdx.x;
    __shared__ float logits[50];
    if (i<50) {
        float s=0;
        for (int j=0;j<2048;++j) s+=x[token*2048+j]*weights[(pos*2048+j)*50+i];
        logits[i]=s;
    }
    __syncthreads();
    if (!i) {
        float peak=-INFINITY,total=0,result=0;
        for (float v:logits) peak=fmaxf(peak,v);
        for (int j=0;j<50;++j) {
            float p=expf(logits[j]-peak);
            total+=p;
            result+=p*(2*j+1);
        }
        out[atom]=result/total;
    }
}
struct HeadOutput {
    vector<float> pae,pde,dist,plddt;
};
struct ConfidenceHead : Net {
    explicit ConfidenceHead(const fs::path& dir):Net(false) {
        load(dir/"confidence.safetensors");
        check(items.size()==184,"Unexpected confidence head");
        get("distance_proj.weight").shape(64,40);
        get("plddt_weight").shape(24*2048,50);
    }
    void triangle(Matrix& z,int t,const string& key,bool outgoing) const {
        auto u=norm(z,key+"norm_in");
        auto projectGate=[&](const string& side) {
            Matrix dst(64,t*t);
            auto x=linear(u,key+"proj_"+side),gate=linear(u,key+"gate_"+side);
            x.shape(z.rows,64);
            gate.shape(z.rows,64);
            gateTranspose<<<blocks(z.size()),256>>>(dst.p(),x.p(),gate.p(),z.rows);
            return dst;
        };
        Matrix product(64,t*t);
        {
            auto a=projectGate("a"),b=projectGate("b");
            float one=1,zero=0;
            // Column-major cuBLAS sees each channel as the transpose.
            blas(cublasSgemmStridedBatched(handle,outgoing?CUBLAS_OP_T:CUBLAS_OP_N,
                 outgoing?CUBLAS_OP_N:CUBLAS_OP_T,t,t,t,&one,b.p(),t,t*t,a.p(),t,t*t,&zero,product.p(),t,t*t,64));
        }
        Matrix v(t*t,64);
        restorePair<<<blocks(z.size()),256>>>(v.p(),product.p(),z.rows);
        auto x=linear(norm(v,key+"norm_out"),key+"proj_out"),gate=linear(u,key+"gate_out");
        x.shape(z.rows,64);
        gate.shape(z.rows,64);
        gatedPairAdd<<<blocks(z.size()),256>>>(z.p(),x.p(),gate.p(),z.size());
    }
    HeadOutput predict(Job& job,const vector<float>& coords,const fs::path& trace) const {
        int n=job.n,t=job.t;
        check(job.d==2048 && job.batch==1 && coords.size()==size_t(n)*3,"Invalid confidence input");
        Matrix x(n,3),y(n,3);
        gpu(cudaMemcpy(x.p(),coords.data(),x.bytes(),cudaMemcpyHostToDevice));
        centerK<<<3,256>>>(x.p(),n,1);
        gpu(cudaMemcpyAsync(y.p(),x.p(),x.bytes(),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        scaleK<<<blocks(y.size()),256>>>(y.p(),y.size(),1.f/16.f);
        auto flow=job.velocity(y,1.f,{},nullptr,true);
        const auto& rope=job.get("token_rope");
        if (!trace.empty()) {
            dump(trace/"confidence_encoding.f32",job.encoding);
            dump(trace/"confidence_flow.f32",flow);
            dump(trace/"confidence_token.f32",job.get("token"));
        }
        Matrix latent(t,2048);
        gpu(cudaMemcpyAsync(latent.p(),job.encoding.p(),latent.bytes(),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        clipValues<<<blocks(latent.size()),256>>>(latent.p(),latent.size(),-512.f,512.f);
        auto a=norm(latent,"s_trunk_ln"),b=norm(flow,"flow_latent_ln");
        Matrix both(t,4096);
        joinK<<<blocks(both.size()),256>>>(both.p(),a.p(),b.p(),both.size(),4096);
        auto s=linear(both,"s_combine_proj");
        s.shape(t,2048);
        auto left=linear(s,"pair_sum_a"),right=linear(s,"pair_sum_b");
        left.shape(t,64); right.shape(t,64);
        Matrix z(t*t,64);
        pairInit<<<blocks(z.size()),256>>>(z.p(),left.p(),right.p(),x.p(),job.get("rep").p(),
            ptr("distance_bins",39),get("distance_proj.weight").p(),t);
        for (int i=0;i<4;++i) {
            auto j=std::to_string(i),k="blocks."+j+".";
            auto bias=linear(norm(z,"pair_to_bias_lns."+j),"pair_to_bias_projs."+j);
            bias.shape(t*t,32);
            add(s,attention(s,k+"attn",rope,false,1,nullptr,bias.p()));
            auto u=norm(s);
            add(s,linear(silu(linear(u,k+"mlp.w1"),linear(u,k+"mlp.w3")),k+"mlp.w2"));
            auto p=linear(norm(s,"pair_update_lns."+j),"pair_update_projs."+j);
            p.shape(t,128);
            outerUpdate<<<blocks(z.size()),256>>>(z.p(),p.p(),t);
            triangle(z,t,"tri_mul_out."+j+".",true);
            triangle(z,t,"tri_mul_in."+j+".",false);
            k="pair_transitions."+j+".";
            auto hidden=linear(norm(z,k+"0"),k+"1");
            clipValues<<<blocks(hidden.size()),256>>>(hidden.p(),hidden.size(),0.f,INFINITY);
            add(z,linear(hidden,k+"3"));
        }
        auto logits=[&](const Matrix& input,const string& name) {
            auto m=linear(norm(input,name+"_ln"),name+"_head");
            m.shape(t*t,64);
            return m;
        };
        auto sym=[&](const Matrix& m) {
            Matrix out(t*t,64);
            symPair<<<blocks(m.size()),256>>>(out.p(),m.p(),t);
            return out;
        };
        Matrix pl(n,1);
        auto features=norm(s,"plddt_ln");
        confidencePlddt<<<n,64>>>(pl.p(),features.p(),get("plddt_weight").p(),
                                   job.get("mapping").p(),job.ranges.p());
        gpu(cudaGetLastError());
        return {logits(z,"pae").host(),logits(sym(z),"pde").host(),
                sym(logits(z,"distogram")).host(),pl.host()};
    }
};
}  // namespace sf2
