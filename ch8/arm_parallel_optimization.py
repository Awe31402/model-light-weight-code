# 8.1.2 ARM架构上的并行计算优化
import numpy as np
import time
import os

# 设置OpenMP线程数
os.environ['OMP_NUM_THREADS'] = '4'

# 普通矩阵乘法
def matrix_multiply(A, B):
    return np.dot(A, B)

# 使用OpenMP多线程优化的矩阵乘法
def matrix_multiply_openmp(A, B):
    n = A.shape[0]
    C = np.zeros((n, n))
    # 使用OpenMP并行化外层循环
    # 注意：这里使用伪代码表示OpenMP并行化，实际需要在C/C++中实现
    # #pragma omp parallel for
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C

# 使用NEON指令集优化的矩阵乘法（伪代码）
def matrix_multiply_neon(A, B):
    n = A.shape[0]
    C = np.zeros((n, n))
    # 使用NEON指令集进行向量化计算
    # 注意：这里使用伪代码表示NEON指令集优化，实际需要在C/C++中实现
    for i in range(n):
        for j in range(n):
            # 加载A的一行和B的一列到NEON寄存器
            # 使用NEON指令进行乘加运算
            for k in range(0, n, 4):  # 假设NEON寄存器可以处理4个浮点数
                C[i, j] += A[i, k] * B[k, j] + A[i, k+1] * B[k+1, j] + \
                           A[i, k+2] * B[k+2, j] + A[i, k+3] * B[k+3, j]
    return C

# 测试矩阵乘法的性能
def test_matrix_multiply():
    # 生成随机矩阵
    n = 256
    A = np.random.rand(n, n)
    B = np.random.rand(n, n)

    # 测试普通矩阵乘法的性能
    start_time = time.time()
    C1 = matrix_multiply(A, B)
    end_time = time.time()
    print(f"普通矩阵乘法时间: {end_time - start_time:.4f}秒")

    # 测试OpenMP多线程矩阵乘法的性能
    start_time = time.time()
    C2 = matrix_multiply_openmp(A, B)
    end_time = time.time()
    print(f"OpenMP多线程矩阵乘法时间: {end_time - start_time:.4f}秒")

    # 测试NEON指令集矩阵乘法的性能
    start_time = time.time()
    C3 = matrix_multiply_neon(A, B)
    end_time = time.time()
    print(f"NEON指令集矩阵乘法时间: {end_time - start_time:.4f}秒")

    # 验证结果是否正确
    assert np.allclose(C1, C2), "OpenMP多线程矩阵乘法结果错误"
    assert np.allclose(C1, C3), "NEON指令集矩阵乘法结果错误"

# 运行测试
test_matrix_multiply()
# 8.1.3 使用NEON实现卷积等算子加速
