# 6.8.2 内存调度与性能优化
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10

# 数据集加载与预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = CIFAR10(root='./data', train=False, download=True, transform=transform)

# 自定义动态批量大小加载器
class DynamicBatchLoader(DataLoader):
    def __init__(self, dataset, base_batch_size=64, max_memory_usage=0.8, **kwargs):
        super().__init__(dataset, batch_size=base_batch_size, **kwargs)
        self.base_batch_size = base_batch_size
        self.max_memory_usage = max_memory_usage
        self.current_batch_size = base_batch_size

    def adjust_batch_size(self):
        # 根据当前显存使用情况调整批量大小
        memory_allocated = torch.cuda.memory_allocated() / (torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 1)
        if memory_allocated > self.max_memory_usage:
            self.current_batch_size = max(1, self.current_batch_size // 2)
        else:
            self.current_batch_size = self.base_batch_size

# 创建动态批量大小加载器
train_loader = DynamicBatchLoader(train_dataset, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

# 定义模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 16 * 16, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = self.fc1(x)
        return x

# 初始化模型、损失函数和优化器
model = SimpleCNN().cuda()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 混合精度训练工具
scaler = torch.cuda.amp.GradScaler()

# 训练函数
def train_model(model, loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(loader):
            loader.adjust_batch_size()  # 动态调整批量大小
            inputs, targets = inputs.cuda(), targets.cuda()

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():  # 混合精度训练
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}, Batch Size: {loader.current_batch_size}")
        print(f"Epoch {epoch+1}/{epochs}, Total Loss: {total_loss:.4f}")

# 测试函数
def test_model(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")

# 训练与测试模型
print("训练模型...")
train_model(model, train_loader)

print("\n测试模型...")
test_model(model, test_loader)
