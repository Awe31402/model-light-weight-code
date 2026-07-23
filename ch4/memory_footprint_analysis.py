# 4.4.1 显存占用分析与优化
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import time

# 定义一个较大的卷积神经网络模型
class LargeCNN(nn.Module):
    def __init__(self):
        super(LargeCNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(128 * 56 * 56, 1000)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# 定义使用梯度检查点的模型
class CheckpointedCNN(nn.Module):
    def __init__(self):
        super(CheckpointedCNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(128 * 56 * 56, 1000)
    
    def forward(self, x):
        # 使用检查点函数来节省显存
        x = checkpoint.checkpoint(self.layer1, x)
        x = checkpoint.checkpoint(self.layer2, x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# 创建模型实例并迁移到GPU
model_standard = LargeCNN().cuda()
model_checkpointed = CheckpointedCNN().cuda()

# 生成随机输入数据
input_tensor = torch.randn(16, 3, 224, 224).cuda()

# 定义推理次数
num_runs = 10

# 函数用于清理缓存并同步
def clean_memory():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

# 测量标准模型的显存占用与推理时间
clean_memory()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
with torch.no_grad():
    for _ in range(num_runs):
        output = model_standard(input_tensor)
end_time = time.time()
memory_standard = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_standard = end_time - start_time

# 测量检查点模型的显存占用与推理时间
clean_memory()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
with torch.no_grad():
    for _ in range(num_runs):
        output = model_checkpointed(input_tensor)
end_time = time.time()
memory_checkpointed = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_checkpointed = end_time - start_time

# 输出结果
print(f"标准模型总推理时间: {time_standard:.4f} 秒")
print(f"标准模型峰值显存占用: {memory_standard:.2f} MB")
print(f"检查点模型总推理时间: {time_checkpointed:.4f} 秒")
print(f"检查点模型峰值显存占用: {memory_checkpointed:.2f} MB")
