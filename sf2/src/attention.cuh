// One block owns 32 queries of a single 64-wide head. Each warp computes
// 16 rows, using 32-key tiles and an online FP32 softmax. The atom window
// and the global token window differ only in their bounds.
#pragma once
#include <cuda_bf16.h>
namespace sf2 {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned pairBF(float a, float b) {
    auto v=__floats2bfloat162_rn(a,b);
    unsigned bits;
    memcpy(&bits,&v,sizeof(bits));
    return bits;
}
__device__ __forceinline__ void mmaBF(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__global__ void attentionBF(const float* qkv, float* out, int n, int d, bool local) {
    qkv+=size_t(blockIdx.z)*n*3*d;
    out+=size_t(blockIdx.z)*n*d;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    __shared__ unsigned keys[32][36], values[32][36];
    int lane=threadIdx.x%32, group=lane/4, pair=lane%4;
    int base=32*blockIdx.x, h=64*blockIdx.y;
    int row=base+16*(threadIdx.x/32)+group;
    int lo=local ? max(0,base-48) : 0, hi=local ? min(n,base+80) : n;
    unsigned q[4][4];
    #pragma unroll
    for (int k=0; k<4; ++k) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            int off=min(n-1,row+8*(i%2))*3*d+h+16*k+8*(i/2)+2*pair;
            q[k][i]=pairBF(qkv[off],qkv[off+1]);
        }
    }
    float acc[8][4]={}, peak[2]={-INFINITY,-INFINITY}, sum[2]={};
    for (int start=lo; start<hi; start+=32) {
        __syncthreads();
        #pragma unroll
        for (int j=0; j<32; j+=2) {
            int r=j+threadIdx.x/32, src=min(start+r,hi-1);
            const float* k=qkv+(3*src+1)*d+h+2*lane;
            keys[r][lane]=pairBF(k[0],k[1]);
            values[r][lane]=pairBF(k[d],k[d+1]);
        }
        __syncthreads();
        float scores[4][4]={};
        #pragma unroll
        for (int k=0; k<4; ++k) {
            #pragma unroll
            for (int j=0; j<4; ++j) {
                auto b=keys[8*j+group]+8*k+pair;
                mmaBF(scores[j],q[k],b[0],b[4]);
            }
        }
        #pragma unroll
        for (int r=0; r<2; ++r) {
            float mx=peak[r];
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float& s=scores[j/2][2*r+j%2];
                s=start+8*(j/2)+2*pair+j%2<hi ? s*0.125f : -INFINITY;
                mx=fmaxf(s,mx);
            }
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
            float factor=expf(peak[r]-mx), sub=0;
            peak[r]=mx;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float& s=scores[j/2][2*r+j%2];
                s=expf(s-mx);
                sub+=s;
                acc[j][2*r]*=factor;
                acc[j][2*r+1]*=factor;
            }
            sub+=__shfl_xor_sync(0xffffffff,sub,1);
            sub+=__shfl_xor_sync(0xffffffff,sub,2);
            sum[r]=sum[r]*factor+sub;
        }
        #pragma unroll
        for (int k=0; k<2; ++k) {
            unsigned p[4];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                auto s=scores[2*k+j/2]+2*(j%2);
                p[j]=pairBF(s[0],s[1]);
            }
            #pragma unroll
            for (int j=0; j<8; ++j) {
                // V is row-major. Assemble two consecutive keys per output column.
                int r=16*k+2*pair, col=4*j+group/2;
                unsigned v[2];
                #pragma unroll
                for (int a=0; a<2; ++a) {
                    v[a]=__byte_perm(values[r+8*a][col],values[r+8*a+1][col],
                                     (group&1) ? 0x7632 : 0x5410);
                }
                mmaBF(acc[j],p,v[0],v[1]);
            }
        }
    }
    #pragma unroll
    for (int r=0; r<2; ++r) {
        if (row+8*r<n) {
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int off=(row+8*r)*d+h+8*j+2*pair;
                out[off]=acc[j][2*r]/sum[r];
                out[off+1]=acc[j][2*r+1]/sum[r];
            }
        }
    }
#endif
}
}  // namespace sf2
