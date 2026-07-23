# 4.4.3 动态显存分配与内存池管理
import torch
import torch.nn as nn
import time

# 定义一个深层神经网络模型
class DeepNet(nn.Module):
    def __init__(self):
        super(DeepNet, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 56 * 56, 1000),
            nn.ReLU(),
            nn.Linear(1000, 10)
        )
    
    def forward(self, x):
        return self.layers(x)

# 创建模型实例并迁移到GPU
model = DeepNet().cuda()
model.eval()

# 生成随机输入数据
input_tensor = torch.randn(32, 3, 224, 224).cuda()

# 定义推理次数
num_runs = 50

# 函数用于清理缓存并同步
def clean_memory():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

# 测量默认内存管理的显存占用与推理时间
clean_memory()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
with torch.no_grad():
    for _ in range(num_runs):
        output = model(input_tensor)
end_time = time.time()
memory_default = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_default = end_time - start_time

# 实现简单的内存池管理
class SimpleMemoryPool:
    def __init__(self, size):
        self.pool = torch.zeros(size, dtype=torch.float32, device='cuda')
        self.ptr = 0
        self.size = size
    
    def allocate(self, num_elements):
        if self.ptr + num_elements > self.size:
            raise MemoryError("内存池已满")
        addr = self.ptr
        self.ptr += num_elements
        return self.pool[addr:addr + num_elements]
    
    def reset(self):
        self.ptr = 0

# 创建内存池，假设需要分配的总元素数不超过1e7
memory_pool = SimpleMemoryPool(int(1e7))

# 重定义模型的前向传播，使用内存池分配显存
class PooledDeepNet(DeepNet):
    def forward(self, x):
        memory_pool.reset()
        # 使用内存池分配临时显存
        temp = memory_pool.allocate(x.numel())
        # 简单地将x复制到temp，模拟显存复用
        temp.copy_(x.view(-1))
        return super().forward(x)

# 创建使用内存池的模型实例
model_pooled = PooledDeepNet().cuda()
model_pooled.eval()

# 测量内存池管理的显存占用与推理时间
clean_memory()
memory_pool.reset()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()
with torch.no_grad():
    for _ in range(num_runs):
        output_pooled = model_pooled(input_tensor)
end_time = time.time()
memory_pooled = torch.cuda.max_memory_allocated() / (1024 ** 2)  # 转换为MB
time_pooled = end_time - start_time

# 输出结果
print(f"默认内存管理总推理时间: {time_default:.4f} 秒")
print(f"默认内存管理峰值显存占用: {memory_default:.2f} MB")
print(f"内存池管理总推理时间: {time_pooled:.4f} 秒")
print(f"内存池管理峰值显存占用: {memory_pooled:.2f} MB")
