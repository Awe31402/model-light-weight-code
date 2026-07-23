# Python部分（调用NEON优化代码）
import ctypes
import numpy as np
import time

# 加载NEON优化的共享库
lib = ctypes.CDLL('./libconv2d_neon.so')
lib.conv2d_neon.argtypes = [
    ctypes.POINTER(ctypes.c_float),  # input
    ctypes.POINTER(ctypes.c_float),  # kernel
    ctypes.POINTER(ctypes.c_float),  # output
    ctypes.c_int,                    # input_size
    ctypes.c_int,                    # kernel_size
    ctypes.c_int                     # output_size
]

# 定义卷积函数
def conv2d_neon(input, kernel):
    input_size = input.shape[0]
    kernel_size = kernel.shape[0]
    output_size = input_size - kernel_size + 1
    output = np.zeros((output_size, output_size), dtype=np.float32)
    
    # 调用NEON优化的卷积函数
    lib.conv2d_neon(
        input.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        kernel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        input_size, kernel_size, output_size
    )
    return output

# 测试NEON优化的卷积性能
def test_conv2d_neon():
    # 生成随机输入数据和卷积核
    input_size = 128
    kernel_size = 3
    input = np.random.rand(input_size, input_size).astype(np.float32)
    kernel = np.random.rand(kernel_size, kernel_size).astype(np.float32)

    # 测试NEON优化的卷积性能
    start_time = time.time()
    output_neon = conv2d_neon(input, kernel)
    neon_time = time.time() - start_time
    print(f"NEON优化卷积时间: {neon_time:.4f}秒")

    # 测试普通卷积性能（作为对比）
    def conv2d_normal(input, kernel):
        input_size = input.shape[0]
        kernel_size = kernel.shape[0]
        output_size = input_size - kernel_size + 1
        output = np.zeros((output_size, output_size), dtype=np.float32)
        for i in range(output_size):
            for j in range(output_size):
                output[i, j] = np.sum(input[i:i+kernel_size, j:j+kernel_size] * kernel)
        return output

    start_time = time.time()
    output_normal = conv2d_normal(input, kernel)
    normal_time = time.time() - start_time
    print(f"普通卷积时间: {normal_time:.4f}秒")

    # 验证结果是否正确
    assert np.allclose(output_neon, output_normal, atol=1e-5), "NEON优化卷积结果错误"

    # 性能对比
    print(f"NEON加速比: {normal_time / neon_time:.2f}x")

# 运行测试
test_conv2d_neon()
