# 5.4.1 二值化网络的构建与训练
import torch
import torch.nn as nn
import torch.optim as optim
import random

# 设置随机种子, 便于结果复现
def set_seed(seed=2023):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 二值化函数: 将输入张量中的值限制在{-1, +1}之间
def binarize(tensor):
    # 梯度反向传播时需要STE来近似
    return torch.sign(tensor)

# 直通估计函数, 用于在反向传播中忽略二值化操作的不可导性
class BinarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        return binarize(input)

    @staticmethod
    def backward(ctx, grad_output):
        # 直接将梯度传回, 忽略二值化的不可导部分
        return grad_output

# 二值全连接层: 在前向传播中对权重进行二值化
class BinaryLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BinaryLinear, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # 使用STE对weight进行二值化
        bin_weight = BinarizeSTE.apply(self.weight)
        return nn.functional.linear(x, bin_weight, self.bias)

# 二值化多层感知器
class BinaryMLP(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=64, num_classes=5):
        super(BinaryMLP, self).__init__()
        self.fc1 = BinaryLinear(input_dim, hidden_dim)
        self.act1 = nn.ReLU()
        self.fc2 = BinaryLinear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.act1(self.fc1(x))
        x = self.fc2(x)
        return x

# 训练函数
def train_model(model, data, labels, epochs=5, batch_size=32, lr=1e-3):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n_samples = data.size(0)
    for epoch in range(epochs):
        perm = torch.randperm(n_samples)
        total_loss = 0.0
        steps = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i+batch_size]
            batch_x = data[idx]
            batch_y = labels[idx]

            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            steps += 1
        avg_loss = total_loss / steps
        print(f"Epoch [{epoch+1}/{epochs}], Avg Loss: {avg_loss:.4f}")

# 测试函数
def test_model(model, data, labels, batch_size=32):
    model.eval()
    correct = 0
    total = 0
    n_samples = data.size(0)
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch_x = data[i:i+batch_size]
            batch_y = labels[i:i+batch_size]
            out = model(batch_x)
            _, preds = torch.max(out, 1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
    return 100.0 * correct / total

if __name__ == '__main__':
    set_seed()

    # 生成随机数据, 模拟分类任务
    train_x = torch.randn(600, 20)
    train_y = torch.randint(0, 5, (600,))
    test_x = torch.randn(200, 20)
    test_y = torch.randint(0, 5, (200,))

    # 创建并训练二值化网络
    bnn = BinaryMLP(input_dim=20, hidden_dim=64, num_classes=5)
    print(">>> 开始训练二值化网络...")
    train_model(bnn, train_x, train_y, epochs=5, batch_size=64, lr=1e-3)

    # 测试二值化网络
    acc = test_model(bnn, test_x, test_y, batch_size=64)
    print(f"训练结束, 在随机测试集上的分类准确率: {acc:.2f}%")
