# 6.9.1 GPU与CPU的异构计算模式原理
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
import numpy as np

# 数据集加载与预处理（在CPU上执行）
class CPUBasedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        # 在CPU上执行预处理
        image = self.transform(image)
        return image, label

# 加载原始数据集
raw_train_dataset = CIFAR10(root='./data', train=True, download=True)
raw_test_dataset = CIFAR10(root='./data', train=False, download=True)

# 使用自定义Dataset进行数据预处理
train_dataset = CPUBasedDataset(raw_train_dataset)
test_dataset = CPUBasedDataset(raw_test_dataset)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

# 定义模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = x.view(-1, 64 * 16 * 16)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 初始化模型、损失函数和优化器
model = SimpleCNN().cuda()  # 模型在GPU上运行
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train_model(model, train_loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.cuda(), targets.cuda()  # 数据从CPU传输到GPU

            optimizer.zero_grad()
            outputs = model(inputs)  # 模型计算在GPU上执行
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")
        print(f"Epoch {epoch+1}/{epochs}, Total Loss: {total_loss:.4f}")

# 推理函数
def test_model(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.cuda(), targets.cuda()  # 数据从CPU传输到GPU
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")

# 训练模型
print("训练模型...")
train_model(model, train_loader)

# 测试模型
print("\n测试模型...")
test_model(model, test_loader)
