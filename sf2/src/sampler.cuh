// SimpleFold2 flow-to-EDM sampler, adapted from Apple (MIT) and Protenix
// (Copyright 2024 ByteDance and/or its affiliates, Apache-2.0). See ../NOTICE.
#pragma once
#include "model.cuh"
#include <curand_kernel.h>

namespace sf2 {
// Match contiguous FP32 CUDA randn draws in torch 2.8. Every churn step
// consumes a draw, including steps with zero churn.
__global__ void gaussianK(float* x, int n, uint64_t seed, uint64_t offset) {
    int i=blockIdx.x*256+threadIdx.x, stride=gridDim.x*256;
    curandStatePhilox4_32_10_t rng;
    x+=blockIdx.y*n;
    curand_init(seed+blockIdx.y,i,offset,&rng);
    while (i<n) {
        float4 g=curand_normal4(&rng);
        x[i]=g.x;
        if ((i+=stride)<n) x[i]=g.y;
        if ((i+=stride)<n) x[i]=g.z;
        if ((i+=stride)<n) x[i]=g.w;
        i+=stride;
    }
}
__global__ void scaleK(float* x, int n, float scale) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) x[i]*=scale;
}
__global__ void centerK(float* x, int n, float scale) {
    x+=blockIdx.y*n*3;
    int axis=blockIdx.x, j=threadIdx.x;
    float s=0;
    for (int i=j; i<n; i+=256) s+=x[3*i+axis];
    float mean=blockSum(s)/n;
    for (int i=j; i<n; i+=256) x[3*i+axis]=(x[3*i+axis]-mean)*scale;
}
__global__ void noiseK(float* x, float* y, const float* noise, int n, float scale, float t) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) {
        x[i]=__fadd_rn(x[i],__fmul_rn(noise[i],scale));
        y[i]=x[i]*t;
    }
}
__global__ void updateK(float* x, float* y, const float* v, int n, float t, float hat, float step) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) {
        y[i]=__fadd_rn(y[i],__fmul_rn(1.f-t,v[i]));
        x[i]=__fadd_rn(x[i],__fmul_rn(step,(x[i]-y[i])/hat));
    }
}

void dump(const fs::path& file, const Matrix& m) {
    auto values=m.host();
    std::ofstream out(file,std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),m.bytes());
    out.close();
    check(out.good(),"Cannot write "+file.string());
}
__global__ void clockK(float* clock, float time) { *clock=time; }

// One graph per prepared input. Noise and the Euler update stay outside
// capture. Step zero has no self-conditioning and runs eagerly every pose.
struct VelocityGraph {
    Matrix y, self, out, clock;
    cudaGraphExec_t exec=nullptr;
    VelocityGraph()=default;
    VelocityGraph(const VelocityGraph&)=delete;
    VelocityGraph& operator=(const VelocityGraph&)=delete;
    ~VelocityGraph() { if (exec) cudaGraphExecDestroy(exec); }

    void capture(Job& job) {
        y=Matrix(job.n*job.batch,3);
        self=Matrix(job.n*job.batch,3);
        out=Matrix(job.n*job.batch,3);
        clock=Matrix(1,1);
        cudaGraph_t graph=nullptr;
        auto stream=cudaStreamPerThread;
        gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {
            auto v=job.velocity(y,0,self,clock.p());
            gpu(cudaMemcpyAsync(out.p(),v.p(),v.bytes(),cudaMemcpyDeviceToDevice,stream));
        } catch (...) {
            cudaStreamEndCapture(stream,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        gpu(cudaStreamEndCapture(stream,&graph));
        auto status=cudaGraphInstantiate(&exec,graph,0);
        cudaGraphDestroy(graph);
        gpu(status);
    }
    Matrix run(Job& job, const Matrix& input, float time, const Matrix& prev) {
        if (!exec) capture(job);
        auto stream=cudaStreamPerThread;
        gpu(cudaMemcpyAsync(y.p(),input.p(),y.bytes(),cudaMemcpyDeviceToDevice,stream));
        gpu(cudaMemcpyAsync(self.p(),prev.p(),self.bytes(),cudaMemcpyDeviceToDevice,stream));
        clockK<<<1,1>>>(clock.p(),time);
        gpu(cudaGraphLaunch(exec,stream));
        return out;
    }
};

Matrix sample(Job& job, int steps, uint64_t seed, const fs::path& trace, VelocityGraph* replay) {
    auto sigma=[steps](int i)->float {
        double hi=std::pow(160.,1./7), lo=std::pow(.0004,1./7);
        return i==steps ? 0.f : float(std::pow(hi+(double(i)/steps)*(lo-hi),7));
    };
    auto churn=[&](int i){ return sigma(i)*(sigma(i+1)>1.f/16 ? 1.8f : 1.f); };
    if (job.net.fast && !job.cache.current.p() && steps<=256) {
        vector<float> times(steps);
        for (int i=0; i<steps; ++i) times[i]=1.f/(1.f+churn(i));
        job.prepareConditions(times);
    }
    int n=job.n*job.batch, size=n*3, perPose=job.n*3;
    Matrix x(n,3), noise(n,3), self;
    cudaDeviceProp props;
    gpu(cudaGetDeviceProperties(&props,0));
    int grid=std::min(blocks(perPose),props.multiProcessorCount*(props.maxThreadsPerMultiProcessor/256));
    uint64_t skip=4*((perPose-1)/(grid*256*4)+1);
    gaussianK<<<dim3(grid,job.batch),256>>>(x.p(),perPose,seed,0);
    scaleK<<<blocks(size),256>>>(x.p(),size,sigma(0));
    for (int i=0; i<steps; ++i) {
        float last=sigma(i), next=sigma(i+1);
        float hat=churn(i);
        if (job.cache.current.p()) job.cache.select(i);
        float scale=1.003f*std::sqrt(std::max(0.f,hat*hat-last*last));
        float t=1.f/(1.f+hat);
        centerK<<<dim3(3,job.batch),256>>>(x.p(),job.n,1);
        gaussianK<<<dim3(grid,job.batch),256>>>(noise.p(),perPose,seed,skip*(i+1));
        Matrix y(n,3);
        noiseK<<<blocks(size),256>>>(x.p(),y.p(),noise.p(),size,scale,t);
        auto v=(replay && i) ? replay->run(job,y,t,self) : job.velocity(y,t,self);
        if (!trace.empty() && i==0) {
            dump(trace/"input.f32",y);
            dump(trace/"velocity.f32",v);
        }
        updateK<<<blocks(size),256>>>(x.p(),y.p(),v.p(),size,t,hat,1.5f*(next-hat));
        centerK<<<dim3(3,job.batch),256>>>(y.p(),job.n,1);
        self=y;
        gpu(cudaGetLastError());
    }
    centerK<<<dim3(3,job.batch),256>>>(x.p(),job.n,16);
    return x;
}
}  // namespace sf2
