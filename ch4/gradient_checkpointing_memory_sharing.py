# 4.4.2 梯度检查点与显存共享
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import time

# 定义一个深层神经网络模型
class DeepNet(nn.Module):
    def __init__(self):
        super(DeepNet, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )
    
    def forward(self, x):
        return self.layers(x)

# 定义使用梯度检查点的深层神经网络模型
class CheckpointedDeepNet(nn.Module):
    def __init__(self):
        super(CheckpointedDeepNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU()
        )
        self.layer3 = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )
    
    def forward(self, x):
        x = checkpoint.checkpoint(self.layer1, x)
        x = checkpoint.checkpoint(self.layer2, x)
        x = self.layer3(x)
        return x

# 创建模型实例并迁移到GPU
model_standard = DeepNet().cuda()
model_checkpointed = CheckpointedDeepNet().cuda()

# 生成随机输入数据
input_tensor = torch.randn(32, 1024).cuda()
target = torch.randint(0, 10, (32,)).cuda()

# 定义损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer_standard = torch.optim.Adam(model_standard.parameters(), lr=0.001)
optimizer_checkpointed = torch.optim.Adam(model_checkpointed.parameters(), lr=0.001)

# 定义训练步骤函数
def train_model(model, optimizer, input, target, num_epochs=5):
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(input)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

# 函数用于清理缓存并同步
def clean_memory():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

# 测量标准模型的显存占用与训练时间
clean_memory()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
train_model(model_standard, optimizer_standard, input_tensor, target)
end_time = time.time()
memory_standard = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_standard = end_time - start_time

# 测量检查点模型的显存占用与训练时间
clean_memory()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
train_model(model_checkpointed, optimizer_checkpointed, input_tensor, target)
end_time = time.time()
memory_checkpointed = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_checkpointed = end_time - start_time

# 输出结果
print(f"标准模型训练总时间: {time_standard:.4f} 秒")
print(f"标准模型峰值显存占用: {memory_standard:.2f} MB")
print(f"检查点模型训练总时间: {time_checkpointed:.4f} 秒")
print(f"检查点模型峰值显存占用: {memory_checkpointed:.2f} MB")
