# 4.3.2 常见的算子替换策略
import torch
import torch.nn as nn
import time

# 定义标准卷积模块
class StandardConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(StandardConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.conv(x))

# 定义组卷积模块
class GroupedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=2):
        super(GroupedConv, self).__init__()
        actual_groups = groups if in_channels % groups == 0 else 1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=actual_groups)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.conv(x))

# 定义包含多个卷积层的简单模型
class SimpleCNN(nn.Module):
    def __init__(self, conv_layer):
        super(SimpleCNN, self).__init__()
        self.conv1 = conv_layer(3, 32)
        self.conv2 = conv_layer(32, 64)
        self.conv3 = conv_layer(64, 128)
        self.fc = nn.Linear(128 * 28 * 28, 10)  # 假设输入图片尺寸为224x224
    
    def forward(self, x):
        x = self.conv1(x)  # [N, 32, 224, 224]
        x = nn.functional.max_pool2d(x, 2)  # [N, 32, 112, 112]
        x = self.conv2(x)  # [N, 64, 112, 112]
        x = nn.functional.max_pool2d(x, 2)  # [N, 64, 56, 56]
        x = self.conv3(x)  # [N, 128, 56, 56]
        x = nn.functional.max_pool2d(x, 2)  # [N, 128, 28, 28]
        x = x.view(x.size(0), -1)  # [N, 128*28*28]
        x = self.fc(x)  # [N, 10]
        return x

# 创建标准卷积模型和组卷积模型
model_standard = SimpleCNN(StandardConv).eval()
model_grouped = SimpleCNN(GroupedConv).eval()

# 生成随机输入数据
input_tensor = torch.randn(16, 3, 224, 224)

# 定义推理次数
num_runs = 50

# 测量标准卷积模型的推理时间
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        output_standard = model_standard(input_tensor)
    end_time = time.time()
    time_standard = end_time - start_time

# 测量组卷积模型的推理时间
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        output_grouped = model_grouped(input_tensor)
    end_time = time.time()
    time_grouped = end_time - start_time

# 计算参数量
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

params_standard = count_parameters(model_standard)
params_grouped = count_parameters(model_grouped)

# 检查输出一致性（仅比较部分输出）
difference = torch.abs(output_standard - output_grouped).max().item()

print(f"标准卷积模型总推理时间: {time_standard:.4f} 秒")
print(f"组卷积模型总推理时间: {time_grouped:.4f} 秒")
print(f"参数量 - 标准卷积: {params_standard}, 组卷积: {params_grouped}")
print(f"输出最大差异: {difference:.6f}")
