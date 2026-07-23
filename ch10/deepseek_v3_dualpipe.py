# 10.2.6 dualpipe算法
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import numpy as np
import time
# 轻量增强（管线 A）
transform_pipeline_A = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

# 强增强（管线 B）
transform_pipeline_B = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])
# 这里将会分别加载出两个DataLoader，每个loader的transform不同
trainset_A = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_pipeline_A)

trainset_B = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_pipeline_B)

# 为了简化示例，这里仅使用训练集的前5000张数据
# 实际中应使用完整训练集
indices = list(range(len(trainset_A)))
np.random.shuffle(indices)
subset_size = 5000
subset_indices = indices[:subset_size]

train_subset_A = torch.utils.data.Subset(trainset_A, subset_indices)
train_subset_B = torch.utils.data.Subset(trainset_B, subset_indices)

trainloader_A = torch.utils.data.DataLoader(
    train_subset_A, batch_size=64, shuffle=True, num_workers=2)
trainloader_B = torch.utils.data.DataLoader(
    train_subset_B, batch_size=64, shuffle=True, num_workers=2)

# 对验证集或测试集，一般不需要强增强，这里示例就统一使用简单transform
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])
testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=test_transform)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=64, shuffle=False, num_workers=2)
class DualPipeNet(nn.Module):
    def __init__(self, num_classes=10):
        super(DualPipeNet, self).__init__()
        
        # 分支 A
        self.branchA = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 16x16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 32x8x8
        )
        
        # 分支 B
        self.branchB = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 16x16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 32x8x8
        )
        
        # 融合层：将两条分支的输出在通道上做拼接
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),  # 32+32=64
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 最终分类
        self.classifier = nn.Linear(64, num_classes)
    
    def forward(self, xA, xB):
        # 分支 A
        outA = self.branchA(xA)
        # 分支 B
        outB = self.branchB(xB)
        
        # 融合
        out = torch.cat([outA, outB], dim=1)  # 在通道维拼接
        out = self.fusion(out)
        
        # 全连接
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualPipeNet(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 5

def train(model, loaderA, loaderB, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    total_steps = min(len(loaderA), len(loaderB))
    
    iterA = iter(loaderA)
    iterB = iter(loaderB)
    
    for _ in range(total_steps):
        dataA, targetA = next(iterA)
        dataB, targetB = next(iterB)
        
        # 假设我们在这里假定 targetA == targetB，即两个DataLoader取到的batch是同一批样本
        dataA, dataB, targetA = dataA.to(device), dataB.to(device), targetA.to(device)
        
        optimizer.zero_grad()
        outputs = model(dataA, dataB)
        loss = criterion(outputs, targetA)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    return running_loss / total_steps

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            # 注意：测试时，我们可以让 xA = xB = data(即相同的输入)
            # 或者使用一个轻量 transform. 这里为了简单，直接复用。
            outputs = model(data, data)
            _, predicted = torch.max(outputs, dim=1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100.0 * correct / total

for epoch in range(num_epochs):
    start_time = time.time()
    train_loss = train(model, trainloader_A, trainloader_B, optimizer, criterion, device)
    acc = evaluate(model, testloader, device)
    end_time = time.time()
    
    print(f"Epoch [{epoch+1}/{num_epochs}] - "
          f"Train Loss: {train_loss:.4f}, "
          f"Test Accuracy: {acc:.2f}%, "
          f"Time: {end_time-start_time:.2f}s")
# 10.2.7 All-to-All跨节点通信
#!/usr/bin/env python3
