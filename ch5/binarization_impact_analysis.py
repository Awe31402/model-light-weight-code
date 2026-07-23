# 5.4.2 二值化对计算与存储的影响
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os

###############################################################################
# 1. 二值化操作与STE
###############################################################################
class BinarySTE(torch.autograd.Function):
    """
    直通估计: 前向将权重二值化, 反向忽略二值化操作的不可微部分
    """
    @staticmethod
    def forward(ctx, input):
        return torch.sign(input)

    @staticmethod
    def backward(ctx, grad_output):
        # 将梯度直接传回
        return grad_output

###############################################################################
# 2. 二值化Linear层: 前向时将权重二值化, 仍保留偏置为浮点
###############################################################################
class BinaryLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BinaryLinear, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        bin_weight = BinarySTE.apply(self.weight)
        return F.linear(x, bin_weight, self.bias)

###############################################################################
# 3. 定义两种MLP模型: 浮点版与二值化版, 用于对比计算与存储
###############################################################################
class FloatMLP(nn.Module):
    def __init__(self, in_dim=20, hidden_dim=64, out_dim=5):
        super(FloatMLP, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.fc2(x)
        return x

class BinaryMLP(nn.Module):
    def __init__(self, in_dim=20, hidden_dim=64, out_dim=5):
        super(BinaryMLP, self).__init__()
        self.fc1 = BinaryLinear(in_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = BinaryLinear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.fc2(x)
        return x

###############################################################################
# 4. 保存模型并统计文件大小, 以近似对比存储占用
###############################################################################
def save_and_get_size(model, filename):
    torch.save(model.state_dict(), filename)
    size_mb = os.path.getsize(filename) / 1e6  # MB
    os.remove(filename)
    return size_mb

###############################################################################
# 5. 测试推理速度: 多次前向传播, 记录总耗时
###############################################################################
def measure_inference_time(model, inputs, runs=100):
    model.eval()
    start = time.time()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(inputs)
    end = time.time()
    return end - start

###############################################################################
# 6. 主流程: 创建模型, 随机输入, 对比存储大小与推理耗时
###############################################################################
if __name__ == '__main__':
    torch.manual_seed(2024)

    # 模拟随机输入
    sample_data = torch.randn(64, 20)

    # 创建两个模型
    float_model = FloatMLP(in_dim=20, hidden_dim=64, out_dim=5)
    binary_model = BinaryMLP(in_dim=20, hidden_dim=64, out_dim=5)

    # 1) 比较模型文件大小 (近似衡量参数存储占用)
    float_size = save_and_get_size(float_model, 'float_model.pth')
    binary_size = save_and_get_size(binary_model, 'binary_model.pth')

    # 2) 比较推理速度
    runs = 1000
    time_float = measure_inference_time(float_model, sample_data, runs)
    time_binary = measure_inference_time(binary_model, sample_data, runs)

    print("浮点模型文件大小: {:.4f} MB".format(float_size))
    print("二值化模型文件大小: {:.4f} MB".format(binary_size))
    print("浮点模型推理时间 ({}次): {:.4f} 秒".format(runs, time_float))
    print("二值化模型推理时间 ({}次): {:.4f} 秒".format(runs, time_binary))
