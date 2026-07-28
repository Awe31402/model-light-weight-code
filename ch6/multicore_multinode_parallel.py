# 6.9.2 多核心与多节点并行优化
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms
from torch.nn.parallel import DistributedDataParallel as DDP

# 初始化分布式环境
def setup_distributed(rank, world_size):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29505'
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() >= world_size
    backend = 'nccl' if use_cuda else 'gloo'
    torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)

# 定义数据集与加载器
def create_dataloader(train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, num_workers=0)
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
def train(rank, world_size, epochs=2):
    setup_distributed(rank, world_size)

    # 设置设备与数据加载器
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() >= world_size
    device = torch.device(f'cuda:{rank}' if use_cuda else 'cpu')
    train_loader = create_dataloader(train=True)

    # 初始化模型、损失函数与优化器
    model = SimpleMLP().to(device)
    if use_cuda:
        model = DDP(model, device_ids=[rank])  # 使用分布式数据并行
    else:
        model = DDP(model)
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

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = num_gpus if num_gpus >= 2 else 2
    mp.spawn(train, args=(world_size, 2), nprocs=world_size)
