# 5.3.2 基于权重剪枝与结构剪枝
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.utils.prune as prune
import random

# =====================
# 1. 设置随机种子，便于复现
# =====================
torch.manual_seed(123)
random.seed(123)

# =====================
# 2. 定义一个简化的卷积神经网络
#    包含两层卷积与两层全连接
#    其中Conv2和fc2将在示例中分别进行结构剪枝和基于权重剪枝
# =====================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # 第1层卷积，输入通道3，输出通道8
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        # 第2层卷积，输入通道8，输出通道16
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        
        # 第1层全连接
        self.fc1 = nn.Linear(16 * 4 * 4, 64)
        # 第2层全连接
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # 输入尺寸假设为 [N, 3, 16, 16]
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2)  # 输出尺寸 [N, 8, 8, 8]
        
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)  # 输出尺寸 [N, 16, 4, 4]
        
        # 展平
        x = x.view(x.size(0), -1)  # [N, 16*4*4] = [N, 256]
        
        x = F.relu(self.fc1(x))   # [N, 64]
        x = self.fc2(x)           # [N, num_classes]
        return x

# =====================
# 3. 统计参数稀疏率与零参数数量
# =====================
def count_sparsity(model):
    total_params = 0
    total_zeros = 0
    for name, param in model.named_parameters():
        if param is not None and param.requires_grad:
            total_params += param.numel()
            total_zeros += (param == 0).sum().item()
    sparse_ratio = 100.0 * total_zeros / total_params
    return total_params, total_zeros, sparse_ratio

# =====================
# 4. 创建随机数据与标签，用于模拟训练和测试
#    假设图像大小为16x16，通道数3
# =====================
def create_random_data(num_samples=256, num_classes=10):
    data = torch.randn(num_samples, 3, 16, 16)  # 模拟图像
    labels = torch.randint(0, num_classes, (num_samples,))  # 模拟标签
    return data, labels

# =====================
# 5. 训练函数
#    包含简单的前向与反向传播，仅用随机数据训练若干个epoch
# =====================
def train_model(model, data, labels, epochs=5, batch_size=32):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        # 将数据拆分为小批量
        permutation = torch.randperm(data.size(0))
        for i in range(0, data.size(0), batch_size):
            indices = permutation[i:i+batch_size]
            batch_data = data[indices]
            batch_labels = labels[indices]
            
            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

# =====================
# 6. 测试函数
#    计算模型在随机测试集上的简单分类准确率
# =====================
def test_model(model, data, labels, batch_size=32):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, data.size(0), batch_size):
            batch_data = data[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]
            
            outputs = model(batch_data)
            _, preds = torch.max(outputs, 1)
            
            correct += (preds == batch_labels).sum().item()
            total += batch_data.size(0)
    return 100.0 * correct / total

# =====================
# 7. 主流程演示：
#    (1) 创建模型并训练
#    (2) 应用基于权重剪枝和结构剪枝
#    (3) 进行微调
#    (4) 观察剪枝前后稀疏率和性能变化
# =====================
if __name__ == '__main__':
    # 生成训练集与测试集的随机数据
    train_data, train_labels = create_random_data(num_samples=512, num_classes=10)
    test_data, test_labels = create_random_data(num_samples=128, num_classes=10)
    
    # 创建模型并执行初步训练
    model = SimpleCNN(num_classes=10)
    print(">>> 初次训练前的模型稀疏率统计:")
    p_total, p_zero, p_ratio = count_sparsity(model)
    print(f"总参数量: {p_total}, 零参数量: {p_zero}, 稀疏率: {p_ratio:.2f}%\n")
    
    print(">>> 开始初步训练...")
    train_model(model, train_data, train_labels, epochs=3, batch_size=64)
    acc_before = test_model(model, test_data, test_labels)
    print(f"初步训练完成, 随机测试集上的准确率: {acc_before:.2f}%\n")
    
    # =====================
    # 7.1 基于权重剪枝（Unstructured Pruning）
    #     对fc2层的权值进行L1非结构化剪枝
    # =====================
    print(">>> 应用基于权重剪枝到fc2层 (剪除30%的权重)...")
    prune.global_unstructured(
        [(model.fc2, 'weight')],
        pruning_method=prune.L1Unstructured,
        amount=0.3
    )
    
    # 剪枝后统计与测试
    p_total_un, p_zero_un, p_ratio_un = count_sparsity(model)
    print(f"剪枝后(fc2), 总参数量: {p_total_un}, 零参数量: {p_zero_un}, 稀疏率: {p_ratio_un:.2f}%")
    
    acc_unstructured = test_model(model, test_data, test_labels)
    print(f"剪枝后(fc2)未微调时, 准确率: {acc_unstructured:.2f}%\n")
    
    # =====================
    # 7.2 结构剪枝（Structured Pruning）
    #     对conv2层进行结构剪枝，移除部分卷积核
    #     通过按L1范数将部分过滤器权值置零
    # =====================
    print(">>> 应用结构剪枝到conv2层 (剪除25%的过滤器)...")
    # 结构剪枝需要使用ln_structured
    # dim=0 表示对输出通道进行剪枝
    prune.ln_structured(
        module=model.conv2,
        name="weight",
        amount=0.25,
        n=1,
        dim=0
    )
    
    # 剪枝后统计与测试
    p_total_st, p_zero_st, p_ratio_st = count_sparsity(model)
    print(f"剪枝后(conv2), 总参数量: {p_total_st}, 零参数量: {p_zero_st}, 稀疏率: {p_ratio_st:.2f}%")
    
    acc_structured = test_model(model, test_data, test_labels)
    print(f"剪枝后(conv2)未微调时, 准确率: {acc_structured:.2f}%\n")
    
    # =====================
    # 7.3 对剪枝后的模型进行微调(Fine-tuning)
    # =====================
    print(">>> 开始对剪枝后的模型进行微调...")
    # 在微调前先移除剪枝掩码，使得权重中被剪除的部分保持为0
    prune.remove(model.fc2, 'weight')
    prune.remove(model.conv2, 'weight')
    
    # 微调3个epoch
    train_model(model, train_data, train_labels, epochs=3, batch_size=64)
    
    # 微调后再次测试
    p_total_final, p_zero_final, p_ratio_final = count_sparsity(model)
    acc_final = test_model(model, test_data, test_labels)
    print(f"微调后最终模型准确率: {acc_final:.2f}%")
    print(f"微调后模型参数: 总数={p_total_final}, 零参数={p_zero_final}, 稀疏率={p_ratio_final:.2f}%\n")
