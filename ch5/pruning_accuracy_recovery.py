# 5.3.3 剪枝后的精度恢复方案
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
import random

###############################################################################
# 1. 设置随机种子，确保结果可复现
###############################################################################
def set_seed(seed_value=1234):
    """
    设置Python和PyTorch的随机种子，以保证每次运行实验的可复现性
    参数:
        seed_value: 整型随机种子
    """
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

###############################################################################
# 2. 构建一个多层感知器(MLP)，用于演示剪枝及精度恢复流程
###############################################################################
class MLPNetwork(nn.Module):
    """
    三层全连接网络:
    输入 -> 隐藏层1 -> 隐藏层2 -> 输出
    用于多分类任务
    """
    def __init__(self, input_dim=20, hidden_dim1=64, hidden_dim2=32, num_classes=5):
        super(MLPNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x):
        """
        前向传播
        x形状: [batch_size, input_dim]
        """
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

###############################################################################
# 3. 模拟训练数据: 随机生成多分类问题的数据
###############################################################################
def generate_synthetic_data(num_samples=1000, input_dim=20, num_classes=5):
    """
    生成随机输入特征和随机标签
    参数:
        num_samples: 样本数量
        input_dim: 特征维度
        num_classes: 类别数
    返回:
        data: (num_samples, input_dim)的浮点张量
        labels: (num_samples,)的整型张量, 表示类别
    """
    data = torch.randn(num_samples, input_dim)
    labels = torch.randint(low=0, high=num_classes, size=(num_samples,))
    return data, labels

###############################################################################
# 4. 定义训练函数
###############################################################################
def train_model(model, 
                train_data, 
                train_labels, 
                num_epochs=5, 
                batch_size=32, 
                lr=0.001):
    """
    训练模型, 使用随机小批量梯度下降进行多分类任务
    参数:
        model: 神经网络模型
        train_data: 训练数据张量 [N, input_dim]
        train_labels: 训练标签张量 [N]
        num_epochs: 训练轮数
        batch_size: 批大小
        lr: 学习率
    """
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    num_samples = train_data.size(0)
    for epoch in range(num_epochs):
        permutation = torch.randperm(num_samples)
        epoch_loss = 0.0
        total_batches = 0

        for i in range(0, num_samples, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = train_data[indices]
            batch_y = train_labels[indices]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            total_batches += 1
        
        avg_loss = epoch_loss / total_batches
        print(f"Epoch [{epoch+1}/{num_epochs}], Avg Loss: {avg_loss:.4f}")

###############################################################################
# 5. 定义评估函数, 返回准确率
###############################################################################
def evaluate_model(model, test_data, test_labels, batch_size=32):
    """
    测试模型在给定数据集上的分类准确率
    参数:
        model: 神经网络模型
        test_data: 测试数据 [N, input_dim]
        test_labels: 测试标签 [N]
        batch_size: 批大小
    返回:
        accuracy: 分类准确率 (百分比)
    """
    model.eval()
    correct = 0
    total = 0
    num_samples = test_data.size(0)
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_x = test_data[i:i+batch_size]
            batch_y = test_labels[i:i+batch_size]
            outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
    accuracy = 100.0 * correct / total
    return accuracy

###############################################################################
# 6. 剪枝前后权重稀疏率统计
###############################################################################
def calculate_sparsity(model):
    """
    统计模型参数中的稀疏率(即为0的参数占比)
    返回:
        total_params: 模型总参数数量
        zero_params: 值为零的参数数量
        sparse_ratio: 稀疏率(百分比)
    """
    total_params = 0
    zero_params = 0
    for param in model.parameters():
        if param is not None:
            total_params += param.numel()
            zero_params += (param == 0).sum().item()
    sparse_ratio = 100.0 * zero_params / total_params
    return total_params, zero_params, sparse_ratio

###############################################################################
# 7. 定义剪枝流程
#    此处演示对fc2层进行L1非结构化剪枝, 移除若干权重
###############################################################################
def prune_weights(model, prune_ratio=0.2):
    """
    对模型的某些层应用基于L1范数的非结构化剪枝
    参数:
        model: 神经网络模型
        prune_ratio: 剪除权重的比例, 取值范围0~1
    """
    # 在此示例中, 仅对fc2层的weight进行非结构化剪枝
    prune.global_unstructured(
        parameters=[(model.fc2, 'weight')],
        pruning_method=prune.L1Unstructured,
        amount=prune_ratio
    )

###############################################################################
# 8. 定义一个精度恢复方案: 先查看剪枝后性能, 再通过微调进行恢复
###############################################################################
def fine_tune_after_prune(model, 
                          train_data, 
                          train_labels, 
                          test_data, 
                          test_labels,
                          epochs=3,
                          batch_size=32,
                          lr=0.0005):
    """
    对剪枝后的模型进行短期微调, 以恢复或提升精度
    参数:
        model: 已剪枝的模型(仍含pruning mask)
        train_data: 训练数据
        train_labels: 训练标签
        test_data: 测试数据
        test_labels: 测试标签
        epochs: 微调的训练轮数
        batch_size: 批大小
        lr: 微调学习率, 可适当降低
    """
    # 移除剪枝掩码, 剪除的权值将保持为0
    prune.remove(model.fc2, 'weight')
    
    print(">>> 剪枝掩码已移除, 开始微调...")
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    num_samples = train_data.size(0)
    for epoch in range(epochs):
        permutation = torch.randperm(num_samples)
        epoch_loss = 0.0
        total_batches = 0

        for i in range(0, num_samples, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = train_data[indices]
            batch_y = train_labels[indices]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            total_batches += 1
        
        avg_loss = epoch_loss / total_batches
        print(f"[Fine-tune] Epoch [{epoch+1}/{epochs}], Avg Loss: {avg_loss:.4f}")
        
        # 每个epoch结束后可测试一下模型精度
        acc_during = evaluate_model(model, test_data, test_labels, batch_size)
        print(f"[Fine-tune] 测试准确率: {acc_during:.2f}%")

###############################################################################
# 9. 主函数: 演示完整流程
###############################################################################
if __name__ == '__main__':
    # 设置随机种子
    set_seed(2023)
    
    # 生成随机数据: 800条训练样本, 200条测试样本
    train_x, train_y = generate_synthetic_data(num_samples=800, input_dim=20, num_classes=5)
    test_x, test_y = generate_synthetic_data(num_samples=200, input_dim=20, num_classes=5)
    
    # 初始化模型
    net = MLPNetwork(input_dim=20, hidden_dim1=64, hidden_dim2=32, num_classes=5)
    print("初始化完成, 查看初始稀疏率...")
    total_init, zero_init, ratio_init = calculate_sparsity(net)
    print(f"初始参数量: {total_init}, 零参数: {zero_init}, 稀疏率: {ratio_init:.2f}%\n")
    
    # 1) 先进行正常训练
    print(">>> 开始初步训练...")
    train_model(net, train_x, train_y, num_epochs=5, batch_size=64, lr=0.001)
    acc_before_prune = evaluate_model(net, test_x, test_y, batch_size=64)
    print(f"初步训练完成, 剪枝前测试准确率: {acc_before_prune:.2f}%\n")
    
    # 2) 应用非结构化剪枝(例如剪除20%的权重)
    print(">>> 开始剪枝操作...")
    prune_weights(net, prune_ratio=0.2)
    total_after_prune, zero_after_prune, ratio_after_prune = calculate_sparsity(net)
    print(f"剪枝后参数量: {total_after_prune}, 零参数: {zero_after_prune}, 稀疏率: {ratio_after_prune:.2f}%\n")
    
    # 剪枝后直接测试
    acc_after_prune = evaluate_model(net, test_x, test_y, batch_size=64)
    print(f"剪枝后(未微调), 测试准确率: {acc_after_prune:.2f}%\n")
    
    # 3) 进行微调, 恢复剪枝导致的性能损失
    print(">>> 进行剪枝后精度恢复(微调)...")
    fine_tune_after_prune(net, 
                          train_x, 
                          train_y, 
                          test_x, 
                          test_y, 
                          epochs=3,
                          batch_size=64,
                          lr=0.0005)
    
    # 4) 微调后再次测试
    acc_final = evaluate_model(net, test_x, test_y, batch_size=64)
    final_total, final_zero, final_ratio = calculate_sparsity(net)
    print("\n>>> 剪枝后微调流程完成, 结果汇总:")
    print(f"最终稀疏率: {final_ratio:.2f}%, 测试准确率: {acc_final:.2f}%")
    print("演示结束, 剪枝后的精度恢复过程已展示完毕。")
