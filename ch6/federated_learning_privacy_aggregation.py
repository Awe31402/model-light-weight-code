# 6.1.2 联邦学习中的隐私保护机制、通信与聚合算法
import torch
import torch.nn as nn
import torch.optim as optim
import random

# =====================
# 1. 设置随机种子，便于结果复现
# =====================
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# =====================
# 2. 简易模型定义
# =====================
class SimpleModel(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=16, num_classes=5):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# =====================
# 3. 本地训练函数
#    差分隐私简化处理：在更新前对梯度进行噪声注入
# =====================
def local_train(model, data, labels, epochs=1, lr=0.01, dp_noise=0.01):
    optimizer = optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        # 差分隐私噪声注入(仅演示)
        for p in model.parameters():
            if p.grad is not None:
                p.grad += dp_noise * torch.randn_like(p.grad)
        optimizer.step()

# =====================
# 4. 参数聚合函数
#    简化的Federated Averaging
# =====================
def federated_averaging(global_model, client_models):
    global_state = global_model.state_dict()
    for key in global_state.keys():
        # 求平均
        global_state[key] = torch.mean(
            torch.stack([cm.state_dict()[key] for cm in client_models]), dim=0
        )
    global_model.load_state_dict(global_state)

# =====================
# 5. 模拟联邦学习流程：多个客户端本地训练 + 聚合
# =====================
if __name__ == '__main__':
    set_seed(2023)
    
    # 随机生成数据
    # 假设3个客户端, 每个客户端数据不同
    data_client1 = torch.randn(32, 10)
    label_client1 = torch.randint(0, 5, (32,))
    data_client2 = torch.randn(32, 10)
    label_client2 = torch.randint(0, 5, (32,))
    data_client3 = torch.randn(32, 10)
    label_client3 = torch.randint(0, 5, (32,))

    # 全局模型与客户端模型
    global_model = SimpleModel()
    client_models = [SimpleModel() for _ in range(3)]
    
    # 初始化全局模型参数到客户端模型
    for cm in client_models:
        cm.load_state_dict(global_model.state_dict())
    
    # 本地训练
    local_train(client_models[0], data_client1, label_client1, epochs=2, lr=0.01, dp_noise=0.02)
    local_train(client_models[1], data_client2, label_client2, epochs=2, lr=0.01, dp_noise=0.02)
    local_train(client_models[2], data_client3, label_client3, epochs=2, lr=0.01, dp_noise=0.02)
    
    # 进行聚合
    federated_averaging(global_model, client_models)
    
    # 显示聚合后模型部分参数
    first_layer_weight = global_model.fc1.weight.data.clone()
    print("聚合后模型的第一层权重(部分):")
    print(first_layer_weight[:2])  # 仅显示前2行作为示例
    
    # 使用全局模型进行推理
    test_data = torch.randn(5, 10)
    global_model.eval()
    with torch.no_grad():
        pred = global_model(test_data).argmax(dim=1)
    print("测试输入(5条)的预测类别:", pred.tolist())
