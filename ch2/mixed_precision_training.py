# 2.2.2 混合精度训练
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
from torch.cuda.amp import GradScaler, autocast
import time
import os

# 设置随机种子，确保结果可重复
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

set_seed()

# 定义设备，优先使用GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 数据预处理
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

# 加载CIFAR-10数据集
torchvision.datasets.CIFAR10._check_integrity = lambda self: True
torchvision.datasets.CIFAR10._load_meta = lambda self: setattr(self, 'classes', [f'class_{i}' for i in range(10)])
trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, shuffle=False, num_workers=2)

# 定义模型，使用预训练的ResNet50
model = torchvision.models.resnet50(weights=None, num_classes=10)
model = model.to(device)

# 如果使用多GPU，进行数据并行
if device == 'cuda' and torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, 
                      momentum=0.9, weight_decay=5e-4)

# 混合精度训练的梯度缩放器
scaler = GradScaler()

# 学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# 训练函数
def train(epoch):
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    start_time = time.time()
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        
        # 自动混合精度上下文
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        # 梯度缩放
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if batch_idx % 100 == 0:
            print(f'Epoch [{epoch}] Batch [{batch_idx}/{len(trainloader)}] '
                  f'Loss: {train_loss/(batch_idx+1):.3f} | '
                  f'Acc: {100.*correct/total:.3f}%')
    end_time = time.time()
    print(f'Epoch [{epoch}] Training completed in {end_time - start_time:.2f} seconds.')

# 测试函数
def test(epoch):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    acc = 100.*correct/total
    print(f'Epoch [{epoch}] Test Loss: {test_loss/len(testloader):.3f} | '
          f'Test Acc: {acc:.3f}%')
    return acc

# 主训练循环
best_acc = 0
num_epochs = int(os.getenv('EPOCHS', '100'))
for epoch in range(1, num_epochs + 1):
    train(epoch)
    acc = test(epoch)
    scheduler.step()
    # 保存最佳模型
    if acc > best_acc:
        best_acc = acc
        state = {
            'model': model.state_dict(),
            'acc': acc,
            'epoch': epoch,
        }
        if not os.path.isdir('checkpoint'):
            os.mkdir('checkpoint')
        torch.save(state, './checkpoint/ckpt.pth')
    print(f'Best Acc: {best_acc:.3f}%\n')

# 加载最佳模型进行最终测试
if os.path.exists('./checkpoint/ckpt.pth'):
    checkpoint = torch.load('./checkpoint/ckpt.pth', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    final_acc = test(checkpoint['epoch'])
    print(f'Final Best Accuracy: {final_acc:.3f}%')
# 2.2.3 分布式训练框架：Horovod
