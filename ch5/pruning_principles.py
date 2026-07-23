# 5.3.1 网络剪枝基本原理
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
import numpy as np

# =====================
# 1. 定义一个简单的两层全连接网络
# =====================
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=16, output_dim=5):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# =====================
# 2. 剪枝前后参数数量与稀疏率统计
#    正确读取作用掩码后的有效权重 (getattr(module, 'weight'))
# =====================
def count_sparsity(model):
    total_params = 0
    zero_params = 0
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and module.weight is not None:
            w = getattr(module, 'weight')
            total_params += w.numel()
            zero_params += torch.sum(w == 0).item()
        if hasattr(module, 'bias') and module.bias is not None:
            b = getattr(module, 'bias')
            total_params += b.numel()
            zero_params += torch.sum(b == 0).item()
    sparse_ratio = 100.0 * zero_params / total_params if total_params > 0 else 0.0
    return total_params, zero_params, sparse_ratio

# =====================
# 3. 训练函数（简化示例）
# =====================
def train_model(model, data, labels, epochs=5):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# =====================
# 4. 主流程：创建模型、训练、剪枝及效果对比
# =====================
if __name__ == '__main__':
    torch.manual_seed(42)
    
    # 模拟数据（批量大小为32, 特征维度为20, 分类数为5）
    data = torch.randn(32, 20)
    labels = torch.randint(0, 5, (32,))
    
    # 创建并训练模型
    model = SimpleMLP(input_dim=20, hidden_dim=16, output_dim=5)
    train_model(model, data, labels, epochs=5)
    
    # 剪枝前统计
    total_params_before, zero_params_before, sparse_ratio_before = count_sparsity(model)
    print(f"剪枝前参数总数: {total_params_before}, "
          f"零参数数: {zero_params_before}, "
          f"稀疏率: {sparse_ratio_before:.2f}%")
    
    # 对第一层全连接层进行L1非结构化剪枝，剪除40%的权重 (320 * 0.2 = 64个权重归零)
    prune.global_unstructured(
        [(model.fc1, 'weight')],
        pruning_method=prune.L1Unstructured,
        amount=0.2
    )
    
    # 剪枝后（保留掩码）统计
    total_params_after, zero_params_after, sparse_ratio_after = count_sparsity(model)
    print(f"剪枝后(含Mask)参数总数: {total_params_after}, "
          f"零参数数: {zero_params_after}, "
          f"稀疏率: {sparse_ratio_after:.2f}%")

    # 移除掩码，永久生效
    prune.remove(model.fc1, 'weight')
    total_params_removed, zero_params_removed, sparse_ratio_removed = count_sparsity(model)
    print(f"移除掩码后(微调前)参数总数: {total_params_removed}, "
          f"零参数数: {zero_params_removed}, "
          f"稀疏率: {sparse_ratio_removed:.2f}%")
