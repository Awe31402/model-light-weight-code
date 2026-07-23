# 7.2.3 多核支持与并行计算优化
import numpy as np
import concurrent.futures
import time

# 定义矩阵大小
matrix_size = 1000
A = np.random.rand(matrix_size, matrix_size)
B = np.random.rand(matrix_size, matrix_size)

# 单线程矩阵乘法
def single_thread_matrix_multiplication(A, B):
    result = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            result[i, j] = np.sum(A[i, :] * B[:, j])
    return result

# 多线程矩阵乘法
def multi_thread_matrix_multiplication(A, B):
    result = np.zeros((A.shape[0], B.shape[1]))
    def compute_element(i, j):
        return np.sum(A[i, :] * B[:, j])

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = []
        for i in range(A.shape[0]):
            for j in range(B.shape[1]):
                futures.append(executor.submit(compute_element, i, j))
        for idx, future in enumerate(concurrent.futures.as_completed(futures)):
            i = idx // B.shape[1]
            j = idx % B.shape[1]
            result[i, j] = future.result()
    return result

# 向量化矩阵乘法
def vectorized_matrix_multiplication(A, B):
    return np.dot(A, B)

# 测试单线程矩阵乘法的性能
start_time = time.time()
result_single_thread = single_thread_matrix_multiplication(A, B)
single_thread_time = time.time() - start_time
print(f"单线程矩阵乘法结果的前5x5部分:\n{result_single_thread[:5, :5]}")
print(f"单线程矩阵乘法时间: {single_thread_time:.4f}秒")

# 测试多线程矩阵乘法的性能
start_time = time.time()
result_multi_thread = multi_thread_matrix_multiplication(A, B)
multi_thread_time = time.time() - start_time
print(f"多线程矩阵乘法结果的前5x5部分:\n{result_multi_thread[:5, :5]}")
print(f"多线程矩阵乘法时间: {multi_thread_time:.4f}秒")

# 测试向量化矩阵乘法的性能
start_time = time.time()
result_vectorized = vectorized_matrix_multiplication(A, B)
vectorized_time = time.time() - start_time
print(f"向量化矩阵乘法结果的前5x5部分:\n{result_vectorized[:5, :5]}")
print(f"向量化矩阵乘法时间: {vectorized_time:.4f}秒")

# 性能对比
print(f"单线程 vs 多线程加速比: {single_thread_time / multi_thread_time:.2f}x")
print(f"单线程 vs 向量化加速比: {single_thread_time / vectorized_time:.2f}x")
