# 6.9.3 异构计算中的任务调度
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10

# 自定义数据集类，模拟数据预处理
class PreprocessedDataset(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        # 数据预处理任务分配到CPU
        if self.transform:
            image = self.transform(image)
        return image, label

# 数据预处理在CPU上执行
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 加载原始数据集
raw_train_dataset = CIFAR10(root='./data', train=True, download=True)
raw_test_dataset = CIFAR10(root='./data', train=False, download=True)

# 创建数据集和加载器
train_dataset = PreprocessedDataset(raw_train_dataset, transform=transform)
test_dataset = PreprocessedDataset(raw_test_dataset, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

# 定义模型
class HeterogeneousModel(nn.Module):
    def __init__(self):
        super(HeterogeneousModel, self).__init__()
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
model = HeterogeneousModel().cuda()  # 模型计算分配到GPU
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 定义训练函数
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

# 定义测试函数
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.cuda(), targets.cuda()  # 数据从CPU传输到GPU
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
