# 7.1.2 常用算子（卷积、池化等）的实现
import numpy as np

class Conv2D:
    def __init__(self, kernel_size, stride=1, padding=0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, input):
        # 获取输入数据的尺寸
        batch_size, in_channels, in_height, in_width = input.shape
        # 初始化输出数据的尺寸
        out_height = (in_height - self.kernel_size + 2 * self.padding) // self.stride + 1
        out_width = (in_width - self.kernel_size + 2 * self.padding) // self.stride + 1
        # 初始化输出数据
        output = np.zeros((batch_size, in_channels, out_height, out_width))

        # 对输入数据进行padding
        input_padded = np.pad(input, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')

        # 进行卷积操作
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(0, out_height):
                    for j in range(0, out_width):
                        # 获取当前窗口
                        window = input_padded[b, c, i*self.stride:i*self.stride+self.kernel_size, j*self.stride:j*self.stride+self.kernel_size]
                        # 计算卷积结果
                        output[b, c, i, j] = np.sum(window * self.kernel)

        return output

class MaxPool2D:
    def __init__(self, kernel_size, stride=None, padding=0):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, input):
        # 获取输入数据的尺寸
        batch_size, in_channels, in_height, in_width = input.shape
        # 初始化输出数据的尺寸
        out_height = (in_height - self.kernel_size + 2 * self.padding) // self.stride + 1
        out_width = (in_width - self.kernel_size + 2 * self.padding) // self.stride + 1
        # 初始化输出数据
        output = np.zeros((batch_size, in_channels, out_height, out_width))

        # 对输入数据进行padding
        input_padded = np.pad(input, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')

        # 进行池化操作
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(0, out_height):
                    for j in range(0, out_width):
                        # 获取当前窗口
                        window = input_padded[b, c, i*self.stride:i*self.stride+self.kernel_size, j*self.stride:j*self.stride+self.kernel_size]
                        # 计算最大池化结果
                        output[b, c, i, j] = np.max(window)

        return output

# 示例应用：图像处理
# 假设我们有一个3x3的输入图像，通道数为1
input_image = np.array([[[[1, 2, 3],
                          [4, 5, 6],
                          [7, 8, 9]]]])

# 初始化卷积核
conv_kernel = np.array([[1, 0, -1],
                        [1, 0, -1],
                        [1, 0, -1]])

# 创建卷积层
conv_layer = Conv2D(kernel_size=3, stride=1, padding=1)
conv_layer.kernel = conv_kernel

# 进行卷积操作
conv_output = conv_layer.forward(input_image)
print("卷积操作输出：")
print(conv_output)

# 创建最大池化层
max_pool_layer = MaxPool2D(kernel_size=2, stride=2, padding=0)

# 进行最大池化操作
max_pool_output = max_pool_layer.forward(input_image)
print("最大池化操作输出：")
print(max_pool_output)
