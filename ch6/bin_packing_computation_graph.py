# 6.10.3 装箱优化对计算图的影响
import torch
import torch.nn as nn
import torch.optim as optim
import time

# 定义一个简单的神经网络模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 1024)
        self.fc4 = nn.Linear(1024, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 创建一个模型实例
model = SimpleModel()

# 定义一个损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 生成一些随机数据
inputs = torch.randn(32, 128)
labels = torch.randint(0, 10, (32,))

# 禁用装箱优化
torch.backends.cudnn.enabled = False

# 记录开始时间
start_time = time.time()

# 前向传播
outputs = model(inputs)
loss = criterion(outputs, labels)

# 反向传播
optimizer.zero_grad()
loss.backward()
optimizer.step()

# 记录结束时间
end_time = time.time()

# 输出执行时间
print(f"Without boxing optimization, execution time: {end_time - start_time:.4f} seconds")

# 启用装箱优化
torch.backends.cudnn.enabled = True

# 记录开始时间
start_time = time.time()

# 前向传播
outputs = model(inputs)
loss = criterion(outputs, labels)

# 反向传播
optimizer.zero_grad()
loss.backward()
optimizer.step()

# 记录结束时间
end_time = time.time()

# 输出执行时间
print(f"With boxing optimization, execution time: {end_time - start_time:.4f} seconds")




import torch
import torch.nn as nn
import torch.optim as optim
import time
import matplotlib.pyplot as plt
import psutil  # 用于监控内存使用情况

# 定义一个简单的神经网络模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 1024)
        self.fc4 = nn.Linear(1024, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 创建一个模型实例
model = SimpleModel()

# 定义一个损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 生成一些随机数据
inputs = torch.randn(32, 128)
labels = torch.randint(0, 10, (32,))

# 训练参数
num_epochs = 20
losses = []
accuracies = []
memory_usage = []
execution_times = []

# 训练过程
for epoch in range(num_epochs):
    # 记录开始时间
    start_time = time.time()

    # 前向传播
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    # 计算准确率
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    accuracy = correct / labels.size(0)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 记录结束时间
    end_time = time.time()

    # 记录损失、准确率、内存使用和执行时间
    losses.append(loss.item())
    accuracies.append(accuracy)
    memory_usage.append(psutil.Process().memory_info().rss / 1024 / 1024)  # 转换为MB
    execution_times.append(end_time - start_time)

    # 打印训练信息
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}")

# 可视化结果
plt.figure(figsize=(14, 10))

# 1. 训练损失曲线
plt.subplot(2, 2, 1)
plt.plot(range(1, num_epochs + 1), losses, label="Training Loss", color="blue")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()

# 2. 训练准确率曲线
plt.subplot(2, 2, 2)
plt.plot(range(1, num_epochs + 1), accuracies, label="Training Accuracy", color="green")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy Curve")
plt.legend()

# 3. 内存使用情况
plt.subplot(2, 2, 3)
plt.plot(range(1, num_epochs + 1), memory_usage, label="Memory Usage", color="red")
plt.xlabel("Epoch")
plt.ylabel("Memory Usage (MB)")
plt.title("Memory Usage During Training")
plt.legend()

# 4. 执行时间对比
plt.subplot(2, 2, 4)
plt.plot(range(1, num_epochs + 1), execution_times, label="Execution Time", color="purple")
plt.xlabel("Epoch")
plt.ylabel("Execution Time (s)")
plt.title("Execution Time Per Epoch")
plt.legend()

plt.tight_layout()
plt.show()
