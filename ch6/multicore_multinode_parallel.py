# 6.9.2 多核心与多节点并行优化
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms
from torch.nn.parallel import DistributedDataParallel as DDP

# 初始化分布式环境
def setup_distributed():
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    torch.distributed.init_process_group(backend='nccl')

# 定义数据集与加载器
def create_dataloader(train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, num_workers=4)
    return loader

# 定义模型
class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 定义训练函数
def train(rank, epochs=5):
    setup_distributed()

    # 设置设备与数据加载器
    device = torch.device(f'cuda:{rank}')
    train_loader = create_dataloader(train=True)

    # 初始化模型、损失函数与优化器
    model = SimpleMLP().to(device)
    model = DDP(model, device_ids=[rank])  # 使用分布式数据并行
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # 开始训练
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Rank {rank}, Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    torch.distributed.destroy_process_group()

# 定义主函数
if __name__ == '__main__':
    import torch.multiprocessing as mp

    world_size = 2  # 使用两个GPU进行分布式训练
    mp.spawn(train, args=(5,), nprocs=world_size)
