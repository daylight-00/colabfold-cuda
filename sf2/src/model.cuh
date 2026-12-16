// SimpleFold2 token encoding and conditioned velocity field. See LICENSE.apple and LICENSE_MODEL.
#pragma once
#include "ops.cuh"

namespace sf2 {
__global__ void fourierK(float* out, int stride, const float* xyz, const float* rep,
                         const float* freq, int n, float time, const float* clock=nullptr) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int axis=i/128, band=i%128;
    int row=xyz ? axis/3 : axis;
    int src=rep ? int(rep[row]) : row;
    float a=(xyz ? xyz[3*src+axis%3] : (clock ? clock[row] : time))*freq[band];
    float* dst=out+row*stride+(xyz ? axis%3 : 0)*256+band;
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
    int batch=1;
    Conditions cache;
    Job(const Net& net, const fs::path& path) : net(net) {
        load(path);
        initialize();
    }
    Job(const Net& net,Tensors inputs) : Tensors(std::move(inputs)),net(net) { initialize(); }
    void initialize() {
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
        get("atom_rope").shape(n,64);
        get("token_rope").shape(t,64);
        length=net.project(get("length"),"length_embedder");
        length.shape(1,d);
        // Unconditioned encoding trunk is invariant across all steps AND poses
        // with the same feature file. Never share this state across jobs.
        encoding=net.trunk(net.project(get("token"),"residue_input_proj"),"encoding_trunk",get("token_rope"));
        encoding.shape(t,d);
    }

    // Materialize repeated rows once. Position indices and attention
    // windows reset at every boundary, even for partial 32-atom tiles.
    void setBatch(int count) {
        if (count==batch) return;
        // A short final group uses a prefix of the same buffers and cache.
        if (count<batch) {
            batch=count;
            items.at("atom").rows=items.at("atom_rope").rows=n*count;
            encoding.rows=items.at("token_rope").rows=t*count;
            return;
        }
        check(batch==1,"Cannot grow an active pose batch");
        batch=count;
        auto repeat=[&](Matrix& x) {
            Matrix many(x.rows*batch,x.cols);
            for (int i=0; i<batch; ++i)
                gpu(cudaMemcpyAsync(many.p()+i*x.size(),x.p(),x.bytes(),
                                    cudaMemcpyDeviceToDevice,cudaStreamPerThread));
            x=many;
        };
        repeat(items.at("atom"));
        repeat(items.at("token_rope"));
        repeat(items.at("atom_rope"));
        repeat(encoding);
        auto shift=[&](Matrix& x,int stride,int increment) {
            auto values=x.host();
            values.resize(stride*batch+x.cols-stride);
            for (int i=stride; i<int(values.size()); ++i) values[i]=values[i-stride]+increment;
            x=Matrix(1,int(values.size()));
            gpu(cudaMemcpy(x.p(),values.data(),x.bytes(),cudaMemcpyHostToDevice));
        };
        shift(items.at("mapping"),n,t);
        shift(items.at("rep"),t,n);
        shift(ranges,t,n);
    }

    Matrix condition(int rows, float time, const float* clock) const {
        Matrix tf(rows,256);
        fourierK<<<blocks(rows*128),256>>>(tf.p(),256,nullptr,nullptr,net.ptr("time_embedder.freqs",128),
                                           rows*128,time,clock);
        auto c=net.norm(net.linear(tf,"time_embedder.mlp.0"),"time_embedder.mlp.1");
        if (rows==1) add(c,length);
        else biasK<<<blocks(c.size()),256>>>(c.p(),length.p(),c.size(),d);
        return c;
    }
    void prepareConditions(const vector<float>& times) {
        int steps=int(times.size());
        // Keep long, nonstandard schedules on the streaming path.
        check(steps>0 && steps<=256,"Invalid conditioning cache size");
        Matrix clock(steps,1);
        gpu(cudaMemcpy(clock.p(),times.data(),clock.bytes(),cudaMemcpyHostToDevice));
        auto c=condition(steps,0,clock.p());
        int width=0;
        vector<std::pair<string,Matrix>> layers;
        auto append=[&](const string& key,Matrix m,int cols) {
            m.shape(steps,cols);
            cache.offsets.emplace(key,width);
            width+=cols;
            layers.emplace_back(key,m);
        };
        auto stack=[&](const string& name,const Matrix& input) {
            auto u=silu(input);
            for (int i=0;; ++i) {
                string k=name+".blocks."+std::to_string(i)+".";
                if (!net.has(k+"attn.qkv.weight")) break;
                append(k,net.linear(u,k+"adaLN_modulation.adaLN_modulation.1"),6*input.cols);
            }
        };
        stack("atom_encoder",net.project(c,"atom_encoder_c_proj"));
        stack("flow_trunk",c);
        stack("atom_decoder",net.project(c,"atom_decoder_c_proj"));
        append("velocity",net.linear(silu(c),"velocity_module.adaLN_modulation.1"),2*ad);
        cache.all=Matrix(steps,width);
        cache.current=Matrix(1,width);
        for (auto& [key,m] : layers)
            gpu(cudaMemcpy2DAsync(cache.all.p()+cache.offsets.at(key),width*sizeof(float),m.p(),
                                  m.cols*sizeof(float),m.cols*sizeof(float),steps,
                                  cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    }

    Matrix velocity(const Matrix& y, float time, const Matrix& self, const float* clock=nullptr,bool latentOnly=false) {
        int n=this->n*batch, t=this->t*batch;
        auto saved=cache.current.p() ? &cache : nullptr;
        Matrix c;
        if (!saved) c=condition(1,time,clock);
        auto freq=net.ptr("coord_embedder.freqs",128);
        const auto& atom=get("atom");
        fourierK<<<blocks(n*384),256>>>(atom.p()+768,atom.cols,y.p(),nullptr,freq,n*384,0);
        auto u=net.project(net.project(atom,"atom_input_proj"),"atom_encoder_down_proj");
        auto a=net.trunk(u,"atom_encoder",get("atom_rope"),saved ? Matrix{} : net.project(c,"atom_encoder_c_proj"),batch,saved);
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
        auto flow=net.trunk(net.project(input,"flow_latent_project"),"flow_trunk",get("token_rope"),c,batch,saved);
        flow.shape(t,d);
        if (latentOnly) return flow;
        gatherK<<<blocks(skip.size()),256>>>(skip.p(),flow.p(),get("mapping").p(),skip.size(),d);
        auto dec=net.trunk(net.project(skip,"atom_decoder_down_proj"),"atom_decoder",get("atom_rope"),
                           saved ? Matrix{} : net.project(c,"atom_decoder_c_proj"),batch,saved);
        dec.shape(n,ad);
        Matrix mod;
        if (!saved) {
            mod=net.linear(silu(c),"velocity_module.adaLN_modulation.1");
            mod.shape(1,2*ad);
        }
        auto v=net.linear(net.norm(dec,"",saved ? saved->at("velocity") : mod.p()),"velocity_module.linear");
        v.shape(n,3);
        return v;
    }
};
}  // namespace sf2
