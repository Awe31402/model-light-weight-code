# 7.4.3 算法重构：提高算子性能
import numpy as np
import time

# 普通矩阵乘法
def matrix_multiply(A, B):
    return np.dot(A, B)

# 分块矩阵乘法
def block_matrix_multiply(A, B, block_size):
    n = A.shape[0]
    C = np.zeros((n, n))
    for i in range(0, n, block_size):
        for j in range(0, n, block_size):
            for k in range(0, n, block_size):
                # 获取当前块
                A_block = A[i:i+block_size, k:k+block_size]
                B_block = B[k:k+block_size, j:j+block_size]
                # 计算块乘积
                C[i:i+block_size, j:j+block_size] += np.dot(A_block, B_block)
    return C

# Strassen算法
def strassen_matrix_multiply(A, B):
    n = A.shape[0]
    # 如果矩阵规模较小，直接使用普通矩阵乘法
    if n <= 2:
        return matrix_multiply(A, B)
    
    # 将矩阵分解为四个子矩阵
    mid = n // 2
    A11 = A[:mid, :mid]
    A12 = A[:mid, mid:]
    A21 = A[mid:, :mid]
    A22 = A[mid:, mid:]
    B11 = B[:mid, :mid]
    B12 = B[:mid, mid:]
    B21 = B[mid:, :mid]
    B22 = B[mid:, mid:]
    
    # 计算七个中间矩阵
    P1 = strassen_matrix_multiply(A11 + A22, B11 + B22)
    P2 = strassen_matrix_multiply(A21 + A22, B11)
    P3 = strassen_matrix_multiply(A11, B12 - B22)
    P4 = strassen_matrix_multiply(A22, B21 - B11)
    P5 = strassen_matrix_multiply(A11 + A12, B22)
    P6 = strassen_matrix_multiply(A21 - A11, B11 + B12)
    P7 = strassen_matrix_multiply(A12 - A22, B21 + B22)
    
    # 计算结果矩阵的四个子矩阵
    C11 = P1 + P4 - P5 + P7
    C12 = P3 + P5
    C21 = P2 + P4
    C22 = P1 + P3 - P2 + P6
    
    # 合并结果矩阵
    C = np.zeros((n, n))
    C[:mid, :mid] = C11
    C[:mid, mid:] = C12
    C[mid:, :mid] = C21
    C[mid:, mid:] = C22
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

    # 测试分块矩阵乘法的性能
    block_size = 64
    start_time = time.time()
    C2 = block_matrix_multiply(A, B, block_size)
    end_time = time.time()
    print(f"分块矩阵乘法时间: {end_time - start_time:.4f}秒")

    # 测试Strassen算法的性能
    start_time = time.time()
    C3 = strassen_matrix_multiply(A, B)
    end_time = time.time()
    print(f"Strassen算法时间: {end_time - start_time:.4f}秒")

    # 验证结果是否正确
    assert np.allclose(C1, C2), "分块矩阵乘法结果错误"
    assert np.allclose(C1, C3), "Strassen算法结果错误"

# 运行测试
test_matrix_multiply()
