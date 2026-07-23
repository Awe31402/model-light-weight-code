# 10.2.1 FP8精度训练、混合精度训练与分布式训练
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.nn.parallel import DistributedDataParallel as DDP

# 检查是否支持NVIDIA Apex
try:
    from apex import amp
    apex_available = True
except ImportError:
    apex_available = False
    print("Apex库未安装，FP16混合精度将使用PyTorch原生支持")

# 初始化分布式训练
def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

# 数据集定义
class SimpleDataset(Dataset):
    def __init__(self, size):
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 2, (size,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 模型定义
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 训练函数
def train(rank, world_size, data_size=1000, epochs=5, batch_size=32):
    setup(rank, world_size)

    # 数据加载
    dataset = SimpleDataset(data_size)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    # 模型初始化
    model = SimpleModel().to(rank)
    model = DDP(model, device_ids=[rank])

    # 优化器与损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # 混合精度设置
    if apex_available:
        model, optimizer = amp.initialize(model, optimizer, opt_level="O1")  # 混合精度
        print(f"Rank {rank}: 使用Apex进行混合精度训练")
    else:
        print(f"Rank {rank}: 使用PyTorch原生支持")

    # 训练循环
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(rank), targets.to(rank)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if apex_available:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()

            optimizer.step()
            epoch_loss += loss.item()

        print(f"Rank {rank}, Epoch {epoch + 1}: Loss = {epoch_loss:.4f}")

    # 销毁分布式组
    dist.destroy_process_group()

# 分布式训练入口
if __name__ == "__main__":
    world_size = 2  # 设置两个分布式节点
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size)
