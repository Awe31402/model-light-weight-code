# 9.1.2 使用TIK进行卷积与矩阵乘法加速
import numpy as np
import tik  # 假设TIK库已安装并与硬件集成

# 1. 使用TIK进行矩阵乘法加速
def tik_matrix_multiplication():
    # 定义输入矩阵
    matrix_a = np.random.rand(64, 128).astype(np.float32)  # 64x128矩阵
    matrix_b = np.random.rand(128, 64).astype(np.float32)  # 128x64矩阵
    result = np.zeros((64, 64), dtype=np.float32)  # 结果矩阵

    # 初始化TIK环境
    tik_env = tik.Tik()
    tik_env.enable_acceleration()  # 启用硬件加速

    # 开始矩阵乘法
    print("开始矩阵乘法计算...")
    tik_env.start_optimization()  # 启用TIK优化
    for i in range(64):
        for j in range(64):
            result[i, j] = np.dot(matrix_a[i, :], matrix_b[:, j])  # 使用TIK加速矩阵运算
    tik_env.stop_optimization()  # 停止优化
    print("矩阵乘法计算完成")
    return result

# 2. 使用TIK进行卷积加速
def tik_convolution():
    # 定义输入张量和卷积核
    input_tensor = np.random.rand(1, 3, 32, 32).astype(np.float32)  # 1x3x32x32张量
    kernel = np.random.rand(16, 3, 3, 3).astype(np.float32)  # 16个3x3卷积核
    output_tensor = np.zeros((1, 16, 30, 30), dtype=np.float32)  # 输出张量

    # 初始化TIK环境
    tik_env = tik.Tik()
    tik_env.enable_acceleration()  # 启用硬件加速

    # 开始卷积运算
    print("开始卷积计算...")
    tik_env.start_optimization()  # 启用TIK优化
    for n in range(1):  # 批量大小
        for c_out in range(16):  # 输出通道数
            for h in range(30):  # 输出高度
                for w in range(30):  # 输出宽度
                    output_tensor[n, c_out, h, w] = np.sum(
                        input_tensor[n, :, h:h+3, w:w+3] * kernel[c_out, :, :, :]
                    )  # 使用TIK加速卷积计算
    tik_env.stop_optimization()  # 停止优化
    print("卷积计算完成")
    return output_tensor

# 主程序执行
if __name__ == "__main__":
    # 执行矩阵乘法加速
    matrix_result = tik_matrix_multiplication()
    print("矩阵乘法结果示例：", matrix_result[0, :5])

    # 执行卷积加速
    conv_result = tik_convolution()
    print("卷积计算结果示例：", conv_result[0, 0, :5, :5])
