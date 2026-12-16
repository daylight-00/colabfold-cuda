// Native Profluent-E1 and ESM-C single-sequence inference for SimpleFold2.
// Independent CUDA implementation for local weights. See ../NOTICE and ../NOTICE.e1.
#pragma once
#include "ops.cuh"
#include <algorithm>
#include <set>

namespace sf2 {
// Index each original shard once. Stage one projection at a time so that the
// 24 GiB FP32 ESM-C release need not fit alongside the structure model.
struct PlmWeights {
    struct Slice { fs::path path; uint64_t offset; int rows,cols; bool bf16; };
    std::map<string,Slice> index;
    explicit PlmWeights(const fs::path& dir) {
        std::set<string> files;
        auto manifest=dir/"model.safetensors.index.json";
        if (fs::exists(manifest)) {
            auto json=lf::JsonReader(readText(manifest),true).parse();
            for (auto& [_,file]: field(json,"weight_map").o) {
                fs::path p=file.s;
                check(p==p.filename() && p.extension()==".safetensors","Invalid PLM shard name");
                files.insert(file.s);
            }
        } else files.insert("model.safetensors");
        for (auto& f:files) {
            auto path=dir/f;
            std::ifstream in(path,std::ios::binary);
            uint64_t n=0;
            in.read(reinterpret_cast<char*>(&n),8);
            check(in && n && n<=(1<<24),"Cannot read PLM weights "+path.string());
            string header(n,' ');
            in.read(header.data(),n);
            check(in.good(),"Short PLM header");
            auto obj=lf::JsonReader(header,true).parse();
            uint64_t size=fs::file_size(path);
            for (auto& [key,info]:obj.o) {
                if (key=="__metadata__") continue;
                auto type=field(info,"dtype").s;
                if (type!="F32" && type!="BF16") continue;
                auto& dims=field(info,"shape").a;
                auto& off=field(info,"data_offsets").a;
                if (dims.size()!=1 && dims.size()!=2) continue;
                int64_t r=dims.size()==2 ? natural(dims[0]) : 1, c=natural(dims.back());
                check(r>0 && c>0 && r<=65536 && c<=65536 && r*c<=INT_MAX-256 &&
                      off.size()==2 && natural(off[1])-natural(off[0])==r*c*(type=="BF16"?2:4)
                      && 8+n+natural(off[1])<=size, "Invalid PLM tensor "+key);
                check(index.emplace(key,Slice{path,8+n+natural(off[0]),int(r),int(c),type=="BF16"}).second,
                      "Duplicate PLM tensor "+key);
            }
        }
    }
    const Slice& lookup(const string& key,int rows,int cols) const {
        auto it=index.find(key);
        check(it!=index.end(),"Missing PLM weight "+key);
        auto& s=it->second;
        check(s.rows==rows && s.cols==cols,"Wrong PLM shape at "+key);
        return s;
    }
    Matrix read(const string& key,int rows,int cols) const {
        auto& s=lookup(key,rows,cols);
        std::ifstream file(s.path,std::ios::binary);
        file.seekg(s.offset);
        Matrix w(rows,cols);
        vector<float> data(w.size());
        if (s.bf16) {
            vector<__nv_bfloat16> raw(w.size());
            file.read(reinterpret_cast<char*>(raw.data()),raw.size()*2);
            for (int i=0;i<w.size();++i) data[i]=__bfloat162float(raw[i]);
        } else file.read(reinterpret_cast<char*>(data.data()),w.bytes());
        check(file.good(),"Short read of "+key);
        gpu(cudaMemcpy(w.p(),data.data(),w.bytes(),cudaMemcpyHostToDevice));
        return w;
    }
};

__device__ float rounded(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }

__global__ void plmNorm(float* dst,const float* src,int d,int stride,const float* w,
                        const float* b,bool rms,bool bf,float eps) {
    int i=blockIdx.x*stride;
    float s=0;
    for (int j=threadIdx.x;j<d;j+=256) s+=src[i+j];
    float mean=rms ? 0.f : blockSum(s)/d;
    s=0;
    for (int j=threadIdx.x;j<d;j+=256) {
        float v=src[i+j]-mean;
        s+=v*v;
    }
    float inv=rsqrtf(blockSum(s)/d+eps);
    for (int j=threadIdx.x;j<d;j+=256) {
        float v=(src[i+j]-mean)*inv;
        v=v*(w?w[j]:1.f)+(b?b[j]:0.f);
        dst[i+j]=bf ? rounded(v) : v;
    }
}

__global__ void plmRound(float* x,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) x[i]=rounded(x[i]);
}
__global__ void plmRotary(float* qkv,int count,int d,float base,bool e1) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=count) return;
    int row=i/d, col=i%d, j=col%32;
    float* p=qkv+row*3*d+col/32*64+j;
    float angle=row/powf(base,j/32.f);
    float c=rounded(cosf(angle)),s=rounded(sinf(angle));
    float a=rounded(p[0]),b=rounded(p[32]);
    if (e1) {
        a=fminf(8.f,fmaxf(-8.f,a));
        b=fminf(8.f,fmaxf(-8.f,b));
        auto v=qkv+row*3*d+2*d+col;
        *v=fminf(8.f,fmaxf(-8.f,rounded(*v)));
    }
    p[0]=rounded(rounded(a*c)-rounded(b*s));
    p[32]=rounded(rounded(b*c)+rounded(a*s));
}
__global__ void plmResidual(float* x,const float* y,int n,bool e1) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) x[i]=e1 ? rounded(x[i]+rounded(y[i])) : x[i]+rounded(rounded(y[i])/sqrtf(80.f/36.f));
}
__global__ void plmGate(float* out,const float* a,const float* b,int n,int d,int stride) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int k=i/d*stride+i%d;
    float v=rounded(a[k]);
    out[i]=rounded(rounded(v/(1+expf(-v)))*rounded(b[k]));
}
__global__ void plmMix(float* out,const float* x,int n,float alpha) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) out[i]+=alpha*x[i];
}

struct Plm {
    const Net& net;
    PlmWeights weights;
    bool e1;
    int d;
    vector<float> mix;
    // The native default retains BF16 projections in host RAM between jobs.
    // Device caching is opt-in because the two towers alone need ~13 GiB.
    string cache;
    mutable std::map<string,vector<__nv_bfloat16>> cpu;
    mutable std::map<string,Packed> device;
    mutable std::map<string,Matrix> norms;
    mutable vector<float> scratch;
    Packed projection(const string& key,int rows,int cols) const {
        const auto& s=weights.lookup(key,rows,cols);
        auto found=device.find(key);
        if (found!=device.end()) return found->second;
        auto& host=cpu[key];
        Packed w(rows,cols);
        size_t count=size_t(rows)*cols;
        bool upload=!host.empty() || s.bf16;
        if (host.empty()) {
            std::ifstream in(s.path,std::ios::binary);
            in.seekg(s.offset);
            if (s.bf16) {
                host.resize(count);
                in.read(reinterpret_cast<char*>(host.data()),count*2);
                check(in.good(),"Short projection "+key);
            } else {
                scratch.resize(count);
                in.read(reinterpret_cast<char*>(scratch.data()),count*4);
                check(in.good(),"Short projection "+key);
                Matrix tmp(rows,cols);
                gpu(cudaMemcpy(tmp.p(),scratch.data(),tmp.bytes(),cudaMemcpyHostToDevice));
                packK<<<blocks(count),256>>>(w.data.get(),tmp.p(),count,cols,cols);
                if (cache=="host") {
                    host.resize(count);
                    gpu(cudaMemcpy(host.data(),w.data.get(),count*2,cudaMemcpyDeviceToHost));
                }
            }
        }
        if (upload)
            gpu(cudaMemcpy(w.data.get(),host.data(),count*2,cudaMemcpyHostToDevice));
        if (cache!="host") cpu.erase(key);
        if (cache=="device") device.emplace(key,w);
        return w;
    }
    Matrix scale(const string& key) const {
        auto& m=norms[key];
        if (!m.p()) m=weights.read(key,1,d);
        return m;
    }
    Plm(const Net& net,const fs::path& dir,bool e1,const string& mode)
        :net(net),weights(dir),e1(e1),d(e1?1280:2560),
         mix(net.get(e1?"esm_combine.0":"esm_combine.1").host()),cache(mode) {
        normalizeMix(mix,e1);
    }
    static void normalizeMix(vector<float>& mix,bool e1) {
        check(mix.size()==(e1?31:81),"Unexpected SF2 layer count");
        float peak=*std::max_element(mix.begin(),mix.end()),sum=0;
        for (auto& w:mix) sum+=(w=expf(w-peak));
        for (auto& w:mix) w/=sum;
    }
    Matrix linear(const Matrix& x,const string& key,int cols) const {
        Matrix y(x.rows,cols);
        Packed w=projection(key,cols,x.cols), a(x);
        net.plans.multiply(net.handle,w.data.get(),a.data.get(),y.p(),cols,x.rows,x.cols);
        return y;
    }
    Matrix norm(const Matrix& x,const string& key,const string& bias="") const {
        auto w=scale(key);
        Matrix y(x.rows,d),b;
        if (!bias.empty()) b=scale(bias);
        plmNorm<<<x.rows,256>>>(y.p(),x.p(),d,d,w.p(),b.p(),e1,e1,1.e-5f);
        return y;
    }
    Matrix attn(const Matrix& x,const string& prefix,int layer) const {
        int n=x.rows;
        Matrix qkv;
        if (e1) {
            qkv=Matrix(n,3*d);
            for (int m=0;m<3;++m) {
                auto part=linear(x,prefix+"qkv"[m]+"_proj.weight",d);
                gpu(cudaMemcpy2DAsync(qkv.p()+m*d,3*d*4,part.p(),d*4,d*4,n,
                                      cudaMemcpyDeviceToDevice,cudaStreamPerThread));
            }
        } else {
            qkv=linear(x,prefix+"layernorm_qkv.weight",3*d);
            plmRound<<<blocks(qkv.size()),256>>>(qkv.p(),qkv.size());
            for (int m=0;m<2;++m) {
                auto w=scale(prefix+"qk"[m]+"_ln.weight");
                auto p=qkv.p()+m*d;
                plmNorm<<<n,256>>>(p,p,d,3*d,w.p(),nullptr,false,true,1.e-5f);
            }
        }
        float base=e1 && layer%3==2 ? 500000.f : 10000.f;
        plmRotary<<<blocks(x.size()),256>>>(qkv.p(),x.size(),d,base,e1);
        Matrix y(n,d);
        attentionK<<<dim3(n,d/64),256,n*sizeof(float)>>>(qkv.p(),y.p(),n,d,false);
        return linear(y,prefix+(e1?"o_proj.weight":"out_proj.weight"),d);
    }
    void block(Matrix& x,int l) const {
        string k=(e1?"model.layers.":"esmc.transformer.blocks.")+std::to_string(l)+".";
        string pre=k+(e1?"norm_attn_norm.":"attn.");
        auto y=e1 ? norm(x,pre+"input_layernorm.weight") :
                  norm(x,pre+"layernorm_qkv.layer_norm_weight",pre+"layernorm_qkv.layer_norm_bias");
        auto a=attn(y,e1?pre+"self_attn.":pre,l);
        plmResidual<<<blocks(x.size()),256>>>(x.p(),a.p(),x.size(),e1);
        int h=e1?3840:6912;
        Matrix g(x.rows,h);
        if (e1) {
            y=norm(x,pre+"post_attention_layernorm.weight");
            auto w1=linear(y,k+"ffn.mlp.w1.weight",h);
            auto w3=linear(y,k+"ffn.mlp.w3.weight",h);
            plmGate<<<blocks(g.size()),256>>>(g.p(),w1.p(),w3.p(),g.size(),h,h);
        } else {
            y=norm(x,k+"ffn.layer_norm_weight",k+"ffn.layer_norm_bias");
            auto both=linear(y,k+"ffn.fc1_weight",2*h);
            plmGate<<<blocks(g.size()),256>>>(g.p(),both.p(),both.p()+h,g.size(),h,2*h);
        }
        auto z=linear(g,k+(e1?"ffn.mlp.w2.weight":"ffn.fc2_weight"),d);
        plmResidual<<<blocks(x.size()),256>>>(x.p(),z.p(),x.size(),e1);
    }
    Matrix run(const string& seq,const Tensors* secondary=nullptr,vector<float>* saved=nullptr) const {
        static const string alphabet="ACDEFGHIKLMNPQRSTVWY";
        static const int eids[]={8,10,11,12,13,14,15,16,18,19,20,21,23,24,25,26,27,29,30,32};
        static const int cids[]={5,23,13,9,18,6,21,12,15,4,20,17,14,16,10,8,11,7,22,19};
        vector<int> ids=e1?vector<int>{1,6}:vector<int>{0};
        for (char c:seq) {
            auto j=alphabet.find(c);
            check(j!=string::npos,"Invalid protein sequence");
            ids.push_back(e1?eids[j]:cids[j]);
        }
        if (e1) ids.push_back(7);
        ids.push_back(2);
        auto table=weights.read(e1?"model.embed_tokens.weight":"esmc.embed.weight",e1?34:64,d).host();
        vector<float> sid;
        if (e1) sid=weights.read("model.embed_seq_id.weight",512,d).host();
        Matrix x(ids.size(),d), out(seq.size(),d);
        vector<float> embeds(x.size());
        for (int i=0;i<x.rows;++i) for (int j=0;j<d;++j) {
            float v=table[ids[i]*d+j];
            embeds[i*d+j]=e1?__bfloat162float(__float2bfloat16_rn(v+sid[j])):v;
        }
        gpu(cudaMemcpy(x.p(),embeds.data(),x.bytes(),cudaMemcpyHostToDevice));
        gpu(cudaMemsetAsync(out.p(),0,out.bytes(),cudaStreamPerThread));
        Matrix aux;
        vector<float> extra;
        if (secondary) {
            check(saved,"Missing confidence PLM destination");
            extra=secondary->get(e1?"esm_combine.0":"esm_combine.1").host();
            normalizeMix(extra,e1);
            aux=Matrix(out.rows,d);
            gpu(cudaMemsetAsync(aux.p(),0,aux.bytes(),cudaStreamPerThread));
        }
        // E1 includes its input embedding. ESM-C starts at block 1 and
        // contributes the last block both before and after the final norm.
        auto add=[&](int j) {
            plmMix<<<blocks(out.size()),256>>>(out.p(),x.p()+(e1?2:1)*d,out.size(),mix[j]);
            if (secondary)
                plmMix<<<blocks(aux.size()),256>>>(aux.p(),x.p()+(e1?2:1)*d,aux.size(),extra[j]);
        };
        if (e1) add(0);
        int layers=e1?30:80;
        for (int i=0;i<layers;++i) {
            block(x,i);
            if (!e1 || i+1<layers) add(i+int(e1));
        }
        x=norm(x,e1?"model.norm.weight":"esmc.transformer.norm.weight");
        add(layers);
        plmNorm<<<out.rows,256>>>(out.p(),out.p(),d,d,nullptr,nullptr,true,e1,1.1920929e-7f);
        if (secondary) {
            plmNorm<<<aux.rows,256>>>(aux.p(),aux.p(),d,d,nullptr,nullptr,true,e1,1.1920929e-7f);
            *saved=aux.host();
        }
        gpu(cudaGetLastError());
        return out;
    }
};
} // namespace sf2
