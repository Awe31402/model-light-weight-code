# 4.2.2 内存访问优化与布局选择
import torch
import torch.nn as nn
import time

# 定义多层感知器，用于处理三维输入(N, T, C)
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        # x的形状: (N, T, C)
        # 先折叠T维和C维，然后再还原
        n, t, c = x.shape
        x = x.reshape(n * t, c)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x.reshape(n, t, -1)

# 创建模型实例并迁移到CPU
model = SimpleMLP(input_dim=64, hidden_dim=128, output_dim=32).to('cpu')
model.eval()

# 定义输入数据形状: (批量N=32, 时间步T=10, 特征C=64)
input_nct = torch.randn(32, 10, 64).to('cpu')
# 转换为NTC布局: (N, C, T) -> (N, T, C) 这里先permute再contiguous
# 但由于我们原本是(N, T, C)，若想模拟其他布局导致的非连续性，可先置换再置换回来
input_ntc = input_nct.permute(0, 2, 1).contiguous().permute(0, 2, 1)

num_runs = 100
# 测量NCT输入推理时间
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        _ = model(input_nct)
    nct_time = time.time() - start_time

# 测量NTC输入推理时间
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        _ = model(input_ntc)
    ntc_time = time.time() - start_time

# 检查两次输出是否一致
output_nct = model(input_nct)
output_ntc = model(input_ntc)
diff = torch.abs(output_nct - output_ntc).max().item()

print(f"使用NCT布局的总推理时间: {nct_time:.4f} 秒")
print(f"使用NTC布局的总推理时间: {ntc_time:.4f} 秒")
print(f"最大输出差异: {diff:.6f}")
