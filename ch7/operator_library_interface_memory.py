# 7.4.2 优化算子库接口与内存管理
import numpy as np
import time

# 定义一个简单的卷积算子库
class Conv2DLibrary:
    def __init__(self, kernel_size, stride=1, padding=0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # 内存池，用于存储中间结果
        self.memory_pool = {}

    def _allocate_memory(self, shape):
        # 如果内存池中已有合适的内存块，则复用
        if shape in self.memory_pool:
            return self.memory_pool[shape]
        # 否则分配新的内存块
        memory = np.zeros(shape, dtype=np.float32)
        self.memory_pool[shape] = memory
        return memory

    def _conv2d_single(self, input, kernel):
        # 获取输入数据的尺寸
        in_height, in_width = input.shape
        # 初始化输出数据的尺寸
        out_height = (in_height - self.kernel_size + 2 * self.padding) // self.stride + 1
        out_width = (in_width - self.kernel_size + 2 * self.padding) // self.stride + 1
        # 分配输出内存
        output = self._allocate_memory((out_height, out_width))

        # 对输入数据进行padding
        input_padded = np.pad(input, ((self.padding, self.padding), (self.padding, self.padding)), mode='constant')

        # 进行卷积操作
        for i in range(0, out_height):
            for j in range(0, out_width):
                # 获取当前窗口
                window = input_padded[i*self.stride:i*self.stride+self.kernel_size, j*self.stride:j*self.stride+self.kernel_size]
                # 计算卷积结果
                output[i, j] = np.sum(window * kernel)

        return output

    def conv2d_batch(self, inputs, kernels):
        # 批量处理输入数据
        batch_size = len(inputs)
        outputs = []
        for i in range(batch_size):
            output = self._conv2d_single(inputs[i], kernels[i])
            outputs.append(output)
        return outputs

# 测试优化后的卷积算子库
def test_conv2d_library():
    # 初始化卷积算子库
    conv_lib = Conv2DLibrary(kernel_size=3, stride=1, padding=1)

    # 生成随机输入数据和卷积核
    batch_size = 64
    inputs = [np.random.rand(28, 28) for _ in range(batch_size)]
    kernels = [np.random.rand(3, 3) for _ in range(batch_size)]

    # 测试批量卷积操作的性能
    start_time = time.time()
    outputs = conv_lib.conv2d_batch(inputs, kernels)
    end_time = time.time()
    print(f"批量卷积操作时间: {end_time - start_time:.4f}秒")

    # 测试单次卷积操作的性能
    start_time = time.time()
    output = conv_lib._conv2d_single(inputs[0], kernels[0])
    end_time = time.time()
    print(f"单次卷积操作时间: {end_time - start_time:.4f}秒")

# 运行测试
test_conv2d_library()
