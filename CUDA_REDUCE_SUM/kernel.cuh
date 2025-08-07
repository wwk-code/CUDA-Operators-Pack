#include <cuda_runtime.h>
#include <iostream>
#include <chrono>

// 检查CUDA错误
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 简单的Reduce-Sum Kernel - 第一阶段
__global__ void reduceSumKernel(float* d_out, const float* d_in, int N) {
    __shared__ float sdata[1024];
    
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 加载数据到共享内存
    sdata[tid] = 0.0f;
    if (gid < N) {
        sdata[tid] = d_in[gid];
    }
    __syncthreads();
    
    // 归约
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // 写入结果
    if (tid == 0) {
        d_out[blockIdx.x] = sdata[0];
    }
}

// 最终归约 Kernel - 第二阶段
__global__ void finalReduceKernel(float* d_out, int numBlocks) {
    
    __shared__ float sdata[1024];
    
    unsigned int tid = threadIdx.x;
    
    // 加载数据
    sdata[tid] = 0.0f;
    if (tid < numBlocks) {
        sdata[tid] = d_out[tid];
    }
    __syncthreads();
    
    // 归约
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // 写入最终结果
    if (tid == 0) {
        d_out[0] = sdata[0];
    }
}