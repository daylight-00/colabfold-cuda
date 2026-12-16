// SimpleFold2 token encoding and conditioned velocity field. See LICENSE.apple and LICENSE_MODEL.
#pragma once
#include "ops.cuh"

namespace sf2 {
__global__ void fourierK(float* out, int stride, const float* xyz, const float* rep,
                         const float* freq, int n, float time, const float* clock=nullptr) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int axis=i/128, band=i%128;
    int row=xyz ? axis/3 : 0;
    int src=rep ? int(rep[row]) : row;
    float a=(xyz ? xyz[3*src+axis%3] : (clock ? *clock : time))*freq[band];
    float* dst=out+row*stride+(axis%3)*256+band;
    dst[0]=sinf(a);
    dst[128]=cosf(a);
}
__global__ void joinK(float* dst, const float* a, const float* b, int n, int d) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) dst[i]=(i%d<d/2 ? a : b)[(i/d)*(d/2)+i%(d/2)];
}
__global__ void gatherK(float* dst, const float* tok, const float* map, int count, int d) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]+=tok[int(map[i/d])*d+i%d];
}
__global__ void poolK(float* dst, int stride, const float* atom, const float* ranges, int d) {
    int r=blockIdx.x, lo=int(ranges[r]), hi=int(ranges[r+1]);
    for (int j=threadIdx.x; j<d; j+=256) {
        float v=0.f;
        for (int k=lo; k<hi; ++k) v+=atom[k*d+j];
        dst[r*stride+j]=v/((hi-lo)+1e-6f);
    }
}

struct Job : Tensors {
    const Net& net;
    int n, t, d, ad;
    Matrix ranges, encoding, length;
    Job(const Net& net, const fs::path& path) : net(net) {
        load(path);
        n=get("atom").rows; t=get("token").rows;
        check(t<=8192 && t<=n && n<=262144, "Unsupported token or atom count");
        d=net.get("residue_input_proj.proj.weight").rows;
        ad=net.get("atom_encoder_down_proj.proj.weight").rows;
        check((d==768 && ad==256) || (d==1024 && ad==384) ||
              (d==1280 && ad==512) || (d==2048 && ad==768), "Unsupported SF2 dimensions");
        get("atom").shape(n,2217);
        get("token").shape(t,4137);
        get("mapping").shape(1,n);
        get("rep").shape(1,t);
        get("length").shape(1,1);
        check(get("mix0").host()==net.get("esm_combine.0").host() &&
              get("mix1").host()==net.get("esm_combine.1").host(), "PLM mix differs from checkpoint");
        auto map=get("mapping").host(), rep=get("rep").host();
        vector<float> starts;
        int i=0;
        for (int j=0; j<t; ++j) {
            int lo=i;
            starts.push_back(lo);
            while (i<n && map[i]==j) ++i;
            check(i>lo && rep[j]>=lo && rep[j]<i && rep[j]==std::floor(rep[j]),
                  "Expected contiguous atoms and a representative for each token");
        }
        check(i==n,"Invalid token map");
        starts.push_back(n);
        ranges=Matrix(1,t+1);
        gpu(cudaMemcpy(ranges.p(),starts.data(),ranges.bytes(),cudaMemcpyHostToDevice));
        length=net.project(get("length"),"length_embedder");
        // Unconditioned encoding trunk is invariant across all steps AND poses
        // with the same feature file. Never share this state across jobs.
        encoding=net.trunk(net.project(get("token"),"residue_input_proj"),"encoding_trunk",get("token_rope"));
        encoding.shape(t,d);
    }

    Matrix velocity(const Matrix& y, float time, const Matrix& self, const float* clock=nullptr) {
        Matrix tf(1,256);
        fourierK<<<1,256>>>(tf.p(),256,nullptr,nullptr,net.ptr("time_embedder.freqs",128),128,time,clock);
        auto c=net.norm(net.linear(tf,"time_embedder.mlp.0"),"time_embedder.mlp.1");
        add(c,length);
        auto freq=net.ptr("coord_embedder.freqs",128);
        const auto& atom=get("atom");
        fourierK<<<blocks(n*384),256>>>(atom.p()+768,atom.cols,y.p(),nullptr,freq,n*384,0);
        auto u=net.project(net.project(atom,"atom_input_proj"),"atom_encoder_down_proj");
        auto a=net.trunk(u,"atom_encoder",get("atom_rope"),net.project(c,"atom_encoder_c_proj"));
        auto skip=net.project(a,"atom_encoder_up_proj");
        skip.shape(n,d);
        Matrix sc(t,d+768);
        poolK<<<t,256>>>(sc.p(),sc.cols,skip.p(),ranges.p(),d);
        if (self.p()) {
            fourierK<<<blocks(t*384),256>>>(sc.p()+d,sc.cols,self.p(),get("rep").p(),freq,t*384,0);
        } else {
            gpu(cudaMemset2DAsync(sc.p()+d,sc.cols*4,0,768*4,t,cudaStreamPerThread));
        }
        auto z=net.linear(sc,"sc_concat_proj");
        z.shape(t,d);
        Matrix input(t,d*2);
        joinK<<<blocks(input.size()),256>>>(input.p(),z.p(),encoding.p(),input.size(),input.cols);
        auto flow=net.trunk(net.project(input,"flow_latent_project"),"flow_trunk",get("token_rope"),c);
        flow.shape(t,d);
        gatherK<<<blocks(skip.size()),256>>>(skip.p(),flow.p(),get("mapping").p(),skip.size(),d);
        auto dec=net.trunk(net.project(skip,"atom_decoder_down_proj"),"atom_decoder",get("atom_rope"),
                           net.project(c,"atom_decoder_c_proj"));
        dec.shape(n,ad);
        auto mod=net.linear(silu(c),"velocity_module.adaLN_modulation.1");
        mod.shape(1,2*ad);
        auto v=net.linear(net.norm(dec,"",mod.p()),"velocity_module.linear");
        v.shape(n,3);
        return v;
    }
};
}  // namespace sf2
