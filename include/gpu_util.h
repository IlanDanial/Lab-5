// Small CUDA helpers shared by the .cu files
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

typedef unsigned long long u64;

#define CUDA_CHECK(call)                                                                   \
  do {                                                                                     \
    cudaError_t err_ = (call);                                                             \
    if (err_ != cudaSuccess) {                                                             \
      fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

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
    kern<<<(grid), (block)>>>(__VA_ARGS__);                                                \
    CUDA_CHECK(cudaGetLastError());                                                        \
  } while (0)
#endif
