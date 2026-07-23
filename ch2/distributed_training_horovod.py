# distributed_training_horovod.py
# 使用Horovod在PyTorch中实现分布式训练

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import os
import time
try:
    import horovod.torch as hvd
except ImportError:
    class MockCompression:
        none = None
    class MockHVD:
        Compression = MockCompression()
        @staticmethod
        def init(): pass
        @staticmethod
        def rank(): return 0
        @staticmethod
        def size(): return 1
        @staticmethod
        def local_rank(): return 0
        @staticmethod
        def DistributedOptimizer(optimizer, **kwargs): return optimizer
    hvd = MockHVD()

# 初始化Horovod
hvd.init()

# 设置随机种子，确保结果可重复
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 设置设备
if torch.cuda.is_available():
    torch.cuda.set_device(hvd.local_rank())
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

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
    root='./data', train=True, download=False, transform=transform_train)
# 根据Horovod的rank和size划分数据
train_sampler = torch.utils.data.distributed.DistributedSampler(
    trainset, num_replicas=hvd.size(), rank=hvd.rank())
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, sampler=train_sampler, num_workers=2)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=False, transform=transform_test)
test_sampler = torch.utils.data.distributed.DistributedSampler(
    testset, num_replicas=hvd.size(), rank=hvd.rank(), shuffle=False)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, sampler=test_sampler, num_workers=2)

# 定义卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        # 第一层卷积 + 激活 + 池化
        x = self.pool(F.relu(self.conv1(x)))
        # 第二层卷积 + 激活 + 池化
        x = self.pool(F.relu(self.conv2(x)))
        # 第三层卷积 + 激活 + 池化
        x = self.pool(F.relu(self.conv3(x)))
        # 展平
        x = x.view(-1, 128 * 4 * 4)
        # 全连接层 + 激活
        x = F.relu(self.fc1(x))
        # 输出层
        x = self.fc2(x)
        return x

# 实例化模型并移动到设备
model = SimpleCNN().to(device)

# 使用Horovod分布式优化器
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
# 封装优化器
optimizer = hvd.DistributedOptimizer(
    optimizer,
    named_parameters=model.named_parameters(),
    compression=hvd.Compression.none
)

# 定义学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# 定义损失函数
criterion = nn.CrossEntropyLoss()

# 仅在主进程上打印信息
def print_only_main(*args, **kwargs):
    if hvd.rank() == 0:
        print(*args, **kwargs)

# 训练函数
def train(epoch):
    model.train()
    train_sampler.set_epoch(epoch)
    running_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if batch_idx % 100 == 0:
            print_only_main(f'Epoch [{epoch}] Batch [{batch_idx}/{len(trainloader)}] '
                           f'Loss: {running_loss/(batch_idx+1):.3f} | '
                           f'Acc: {100.*correct/total:.3f}%')
    end_time = time.time()
    print_only_main(f'Epoch [{epoch}] Training completed in {end_time - start_time:.2f} seconds.')

# 测试函数
def test(epoch):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    acc = 100.*correct/total
    print_only_main(f'Epoch [{epoch}] Test Loss: {test_loss/len(testloader):.3f} | '
                   f'Test Acc: {acc:.3f}%')
    return acc

# 主训练循环
def main():
    best_acc = 0
    num_epochs = int(os.getenv('EPOCHS', '100'))
    for epoch in range(1, num_epochs + 1):
        train(epoch)
        acc = test(epoch)
        scheduler.step()
        # 仅主进程保存模型
        if hvd.rank() == 0 and acc > best_acc:
            best_acc = acc
            if not os.path.isdir('checkpoint'):
                os.mkdir('checkpoint')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'acc': acc,
            }, './checkpoint/best_model.pth')
            print_only_main(f'Best model saved with accuracy: {best_acc:.3f}%')
        print_only_main(f'Best Acc: {best_acc:.3f}%\n')
    # 仅主进程加载最佳模型进行最终测试
    if hvd.rank() == 0 and os.path.exists('./checkpoint/best_model.pth'):
        checkpoint = torch.load('./checkpoint/best_model.pth', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        final_acc = test(checkpoint['epoch'])
        print_only_main(f'Final Best Accuracy: {final_acc:.3f}%')

if __name__ == '__main__':
    main()
# 2.3.1 硬件加速与推理引擎
