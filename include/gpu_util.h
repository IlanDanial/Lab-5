// Small CUDA helpers shared by the .cu files
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

typedef unsigned long long u64;
extern cudaStream_t launch_stream;  // every LAUNCH goes into this stream, 0 = default

#define CUDA_CHECK(call)                                                                   \
  do {                                                                                     \
    cudaError_t err_ = (call);                                                             \
    if (err_ != cudaSuccess) {                                                             \
      fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

#ifdef USE_NCCL
#include <nccl.h>
#define NCCL_CHECK(call)                                                                   \
  do {                                                                                     \
    ncclResult_t res_ = (call);                                                            \
    if (res_ != ncclSuccess) {                                                             \
      fprintf(stderr, "NCCL error: %s (%s:%d)\n", ncclGetErrorString(res_), __FILE__, __LINE__); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)
#endif

#ifdef CPU_EMU  // CPU test build
#define LAUNCH(kern, grid, block, ...)                                                     \
  do {                                                                                     \
    dim3 g_ = (grid), b_ = (block);                                                        \
    blockDim = b_;                                                                         \
    for (unsigned by = 0; by < g_.y; by++) for (unsigned bx = 0; bx < g_.x; bx++)          \
      for (unsigned ty = 0; ty < b_.y; ty++) for (unsigned tx = 0; tx < b_.x; tx++) {      \
        blockIdx.x = bx; blockIdx.y = by; threadIdx.x = tx; threadIdx.y = ty;              \
        kern(__VA_ARGS__);                                                                 \
      }                                                                                    \
  } while (0)
#else
#define LAUNCH(kern, grid, block, ...)                                                     \
  do {                                                                                     \
    kern<<<(grid), (block), 0, launch_stream>>>(__VA_ARGS__);                                                \
    CUDA_CHECK(cudaGetLastError());                                                        \
  } while (0)
#endif

// One block per asteroid: BLOCK_FOR runs its body once in every thread, v = thread index
#ifdef CPU_EMU  // threads run one after another, so thread 0 plays every thread of the block
#define SHARED static thread_local
#define BLOCK_BEGIN(tid) if ((tid) != 0) return
#define BLOCK_FOR(v, tid, nth) for (int v = 0; v < (int)(nth); v++)
#define BLOCK_SYNC()
#else
#define SHARED __shared__
#define BLOCK_BEGIN(tid)
#define BLOCK_FOR(v, tid, nth) for (int v = (tid), once_ = 1; once_; once_ = 0)
#define BLOCK_SYNC() __syncthreads()
#endif
