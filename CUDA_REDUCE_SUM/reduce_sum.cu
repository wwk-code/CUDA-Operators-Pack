#include "kernel.cuh"

int main() {
    // 数据大小
    const int N = 1048576; // 1M个元素
    size_t size = N * sizeof(float);

    // Host端变量
    float* h_in;
    float h_cpu_sum = 0.0f;
    float h_gpu_sum = 0.0f;

    // Device端变量
    float* d_in;
    float* d_out;

    // 分配Host内存并初始化
    h_in = (float*)malloc(size);
    if (!h_in) {
        std::cerr << "Failed to allocate host memory." << std::endl;
        return -1;
    }

    // 初始化数据
    for (int i = 0; i < N; ++i) {
        h_in[i] = 1.0f; // 方便验证，期望结果为 N
    }

    // CPU计算并计时
    auto cpu_start = std::chrono::high_resolution_clock::now();
    
    // 使用Kahan求和算法提高精度
    float sum = 0.0f;
    float c = 0.0f;  // 补偿项
    for (int i = 0; i < N; ++i) {
        float y = h_in[i] - c;  // 补偿之前的误差
        float t = sum + y;      // 可能丢失低位
        c = (t - sum) - y;      // 新的补偿项
        sum = t;
    }
    h_cpu_sum = sum;
    
    auto cpu_end = std::chrono::high_resolution_clock::now();
    auto cpu_duration = std::chrono::duration_cast<std::chrono::microseconds>(cpu_end - cpu_start);
    float cpu_time_ms = cpu_duration.count() / 1000.0f;

    // 分配Device内存
    CUDA_CHECK(cudaMalloc(&d_in, size));

    // 计算需要的块数
    const int threadsPerBlock = 1024;
    int numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;   // CEIL_DIV
    
    // 如果numBlocks过大，需要分步归约
    if (numBlocks > 1024) {
        numBlocks = 1024; // 限制第一阶段的输出块数，以适应第二次归约
    }
    
    std::cout << "Data size: " << N << std::endl;
    std::cout << "Threads per block: " << threadsPerBlock << std::endl;
    std::cout << "Number of blocks: " << numBlocks << std::endl;
    std::cout << "Total threads: " << numBlocks * threadsPerBlock << std::endl;
    
    // 分配Device输出内存，大小为块数
    CUDA_CHECK(cudaMalloc(&d_out, numBlocks * sizeof(float)));

    // 将数据从Host拷贝到Device
    CUDA_CHECK(cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice));

    // 计时器
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 启动Kernel
    CUDA_CHECK(cudaEventRecord(start));
    
    // 第一阶段：多线程归约
    reduceSumKernel<<<numBlocks, threadsPerBlock>>>(d_out, d_in, N);
    
    // 检查Kernel启动错误
    CUDA_CHECK(cudaGetLastError());
    
    // 检查第一阶段的结果
    float* h_intermediate = (float*)malloc(numBlocks * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_intermediate, d_out, numBlocks * sizeof(float), cudaMemcpyDeviceToHost));
    
    float intermediate_sum = 0.0f;
    for (int i = 0; i < numBlocks; ++i) {
        intermediate_sum += h_intermediate[i];
    }
    std::cout << "Intermediate sum (before final reduction): " << intermediate_sum << std::endl;
    
    // 第二阶段：最终归约
    if (numBlocks > 1) {
        // 使用合适的block大小，确保能处理所有块的结果
        int finalBlockSize = min(1024, numBlocks);
        finalReduceKernel<<<1, finalBlockSize>>>(d_out, numBlocks);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_time_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time_ms, start, stop));

    // 将结果从Device拷贝回Host
    CUDA_CHECK(cudaMemcpy(&h_gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    // 打印结果并验证
    std::cout << "CPU sum: " << h_cpu_sum << std::endl;
    std::cout << "GPU sum: " << h_gpu_sum << std::endl;
    std::cout << "CPU execution time: " << cpu_time_ms << " ms" << std::endl;
    std::cout << "GPU execution time: " << gpu_time_ms << " ms" << std::endl;
    std::cout << "Speedup: " << cpu_time_ms / gpu_time_ms << "x" << std::endl;
    
    // 计算相对误差
    float relative_error = fabs(h_cpu_sum - h_gpu_sum) / fabs(h_cpu_sum);
    std::cout << "Relative error: " << relative_error << std::endl;
    
    // 允许一个小的浮点误差
    if (relative_error < 1e-6) {
        std::cout << "Verification successful!" << std::endl;
    } else {
        std::cout << "Verification failed!" << std::endl;
    }

    // 释放内存
    free(h_in);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}