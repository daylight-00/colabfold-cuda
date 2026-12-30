#pragma once
#include "common.cuh"
#include <memory>

// A server can reuse one side stream across non-overlapping trunk and denoiser graphs.
// cuBLAS needs a separate workspace for each concurrently executing handle.
struct CaptureStream {
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  cudaEvent_t start = nullptr, done = nullptr;
  void* workspace = nullptr;
  static constexpr size_t bytes = 64 << 20;

  CaptureStream() = default;
  CaptureStream(const CaptureStream&) = delete;
  CaptureStream& operator=(const CaptureStream&) = delete;
  ~CaptureStream() {
    if (handle) CB(cublasDestroy(handle));
    if (start) CK(cudaEventDestroy(start));
    if (done) CK(cudaEventDestroy(done));
    if (stream) CK(cudaStreamDestroy(stream));
    if (workspace) CK(lfFree(workspace));
  }

  static std::unique_ptr<CaptureStream> create() {
    auto s = std::make_unique<CaptureStream>();
    cudaError_t allocated = lfMalloc(&s->workspace, bytes);
    if (allocated == cudaErrorMemoryAllocation) { cudaGetLastError(); return nullptr; }
    CK(allocated);
    CK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    cublasStatus_t status = cublasCreate(&s->handle);
    if (status == CUBLAS_STATUS_ALLOC_FAILED) { cudaGetLastError(); return nullptr; }
    CB(status);
    CB(cublasSetStream(s->handle, s->stream));
    cublasMath_t mode;
    CB(cublasGetMathMode(H, &mode));
    CB(cublasSetMathMode(s->handle, mode));
    CB(cublasSetWorkspace(s->handle, s->workspace, bytes));
    CK(cudaEventCreateWithFlags(&s->start, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming));
    return s;
  }
  void join() { CK(cudaStreamWaitEvent(STREAM, done, 0)); }
};

struct CaptureBranch {
  CaptureStream* side;
  bool deferred;
  explicit CaptureBranch(CaptureStream* s, bool deferJoin = false) : side(s), deferred(deferJoin) {
    if (!side) return;
    CK(cudaStreamWaitEvent(side->stream, side->start, 0));
    std::swap(STREAM, side->stream);
    std::swap(H, side->handle);
  }
  CaptureBranch(const CaptureBranch&) = delete;
  CaptureBranch& operator=(const CaptureBranch&) = delete;
  ~CaptureBranch() {
    if (!side) return;
    std::swap(H, side->handle);
    std::swap(STREAM, side->stream);
    CK(cudaEventRecord(side->done, side->stream));
    if (!deferred) side->join();
  }
};
