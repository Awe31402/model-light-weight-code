# 8.2.3 高效利用GPU并行计算资源
import pycuda.driver as cuda
import pycuda.autoinit
import pycuda.gpuarray as gpuarray
import pycuda.compiler as compiler
import numpy as np
import time

# 定义CUDA核函数（矩阵乘法）
kernel_code = """
__global__ void matrixMul(float* A, float* B, float* C, int N) {
    __shared__ float sharedA[16][16];
    __shared__ float sharedB[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float value = 0.0;

    for (int t = 0; t < N / 16; t++) {
        sharedA[threadIdx.y][threadIdx.x] = A[row * N + t * 16 + threadIdx.x];
        sharedB[threadIdx.y][threadIdx.x] = B[(t * 16 + threadIdx.y) * N + col];
        __syncthreads();

        for (int k = 0; k < 16; k++) {
            value += sharedA[threadIdx.y][k] * sharedB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = value;
    }
}
"""

# 编译CUDA核函数
module = compiler.SourceModule(kernel_code)
matrixMul = module.get_function("matrixMul")

# 定义矩阵大小
N = 1024
size = N * N * np.dtype(np.float32).itemsize

# 生成随机矩阵
A = np.random.randn(N, N).astype(np.float32)
B = np.random.randn(N, N).astype(np.float32)
C = np.zeros((N, N), dtype=np.float32)

# 分配GPU内存
A_gpu = gpuarray.to_gpu(A)
B_gpu = gpuarray.to_gpu(B)
C_gpu = gpuarray.to_gpu(C)

# 定义线程块和网格大小
block_size = (16, 16, 1)
grid_size = (N // 16, N // 16, 1)

# 测试普通核函数的性能
start_time = time.time()
matrixMul(A_gpu, B_gpu, C_gpu, np.int32(N), block=block_size, grid=grid_size)
cuda.Context.synchronize()  # 同步GPU
normal_time = time.time() - start_time
print(f"普通核函数时间: {normal_time:.4f}秒")

# 定义CUDA流
stream1 = cuda.Stream()
stream2 = cuda.Stream()

# 将矩阵分为两部分
A1 = A[:N//2, :]
A2 = A[N//2:, :]
C1 = np.zeros((N//2, N), dtype=np.float32)
C2 = np.zeros((N//2, N), dtype=np.float32)

# 分配GPU内存
A1_gpu = gpuarray.to_gpu(A1)
A2_gpu = gpuarray.to_gpu(A2)
C1_gpu = gpuarray.to_gpu(C1)
C2_gpu = gpuarray.to_gpu(C2)

# 测试CUDA流的性能
start_time = time.time()
matrixMul(A1_gpu, B_gpu, C1_gpu, np.int32(N), block=block_size, grid=(N//32, N//16, 1), stream=stream1)
matrixMul(A2_gpu, B_gpu, C2_gpu, np.int32(N), block=block_size, grid=(N//32, N//16, 1), stream=stream2)
stream1.synchronize()
stream2.synchronize()
stream_time = time.time() - start_time
print(f"CUDA流时间: {stream_time:.4f}秒")

# 合并结果
C_stream = np.vstack((C1_gpu.get(), C2_gpu.get()))

# 验证结果是否正确
assert np.allclose(C_gpu.get(), C_stream, atol=1e-5), "CUDA流结果错误"

# 性能对比
print(f"普通核函数 vs CUDA流加速比: {normal_time / stream_time:.2f}x")
