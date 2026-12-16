// Optional per-process cuBLASLt search for the repeated BF16 TN projections.
#pragma once
#include <cublasLt.h>
#include <tuple>

namespace sf2 {
struct GemmPlans {
    struct Plan {
        cublasLtMatmulDesc_t op=nullptr;
        cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool useLt=false;
        ~Plan() {
            if (op) cublasLtMatmulDescDestroy(op);
            if (a) cublasLtMatrixLayoutDestroy(a);
            if (b) cublasLtMatrixLayoutDestroy(b);
            if (c) cublasLtMatrixLayoutDestroy(c);
        }
    };
    bool enabled=false;
    cublasLtHandle_t lt=nullptr;
    Matrix workspace;
    std::map<std::tuple<int,int,int>,Plan> cache;
    ~GemmPlans() { if (lt) cublasLtDestroy(lt); }

    void multiply(cublasHandle_t handle, const __nv_bfloat16* w, const __nv_bfloat16* x,
                  float* y, int m,int n,int k) {
        float one=1, zero=0;
        auto standard=[&]() {
            return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w,CUDA_R_16BF,k,
                                x,CUDA_R_16BF,k,&zero,y,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        };
        if (!enabled || n<32) return blas(standard());
        auto stream=cudaStreamPerThread;
        auto [it,fresh]=cache.try_emplace(std::make_tuple(m,n,k));
        auto& plan=it->second;
        auto run=[&](const cublasLtMatmulAlgo_t* algo) {
            if (!algo) return standard();
            return cublasLtMatmul(lt,plan.op,&one,w,plan.a,x,plan.b,&zero,y,plan.c,y,plan.c,
                                  algo,workspace.p(),workspace.bytes(),stream);
        };
        if (fresh) {
            // All shapes are visited eagerly before the first capture.
            if (!lt) {
                blas(cublasLtCreate(&lt));
                workspace=Matrix(4096,1024);
            }
            blas(cublasLtMatmulDescCreate(&plan.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
            cublasOperation_t trans=CUBLAS_OP_T;
            blas(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
            blas(cublasLtMatrixLayoutCreate(&plan.a,CUDA_R_16BF,k,m,k));
            blas(cublasLtMatrixLayoutCreate(&plan.b,CUDA_R_16BF,k,n,k));
            blas(cublasLtMatrixLayoutCreate(&plan.c,CUDA_R_32F,m,n,m));
            cublasLtMatmulPreference_t pref;
            blas(cublasLtMatmulPreferenceCreate(&pref));
            size_t bytes=workspace.bytes();
            blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
            cublasLtMatmulHeuristicResult_t candidates[6];
            int count=0;
            auto status=cublasLtMatmulAlgoGetHeuristic(lt,plan.op,plan.a,plan.b,plan.c,plan.c,pref,6,candidates,&count);
            cublasLtMatmulPreferenceDestroy(pref);
            if (status!=CUBLAS_STATUS_SUCCESS) count=0;
            cudaEvent_t start,stop;
            gpu(cudaEventCreate(&start));
            gpu(cudaEventCreate(&stop));
            auto measure=[&](const cublasLtMatmulAlgo_t* algo) {
                if (run(algo)!=CUBLAS_STATUS_SUCCESS) return INFINITY;
                gpu(cudaEventRecord(start,stream));
                for (int i=0; i<3; ++i) blas(run(algo));
                gpu(cudaEventRecord(stop,stream));
                gpu(cudaEventSynchronize(stop));
                float ms;
                gpu(cudaEventElapsedTime(&ms,start,stop));
                return ms;
            };
            float best=measure(nullptr);
            for (int i=0; i<count; ++i) {
                if (candidates[i].state!=CUBLAS_STATUS_SUCCESS) continue;
                float ms=measure(&candidates[i].algo);
                if (ms<0.97f*best) {
                    plan.algo=candidates[i].algo;
                    plan.useLt=true;
                    best=ms;
                }
            }
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
        }
        blas(run(plan.useLt ? &plan.algo : nullptr));
    }
};
}  // namespace sf2
