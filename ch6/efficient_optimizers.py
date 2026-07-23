# 6.3.2 高效优化器（如Adam、SGD）的选择
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 加载数据集
iris = load_iris()
X, y = iris.data, iris.target

# 数据标准化
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 转换为张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 定义简单的分类模型
class SimpleModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 初始化模型
input_dim = X.shape[1]
output_dim = len(np.unique(y))
model = SimpleModel(input_dim, output_dim)

# 定义损失函数
criterion = nn.CrossEntropyLoss()

# 定义优化器
optimizer_sgd = optim.SGD(model.parameters(), lr=0.01)
optimizer_adam = optim.Adam(model.parameters(), lr=0.01)

# 定义训练函数
def train_model(optimizer, name):
    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"优化器: {name} | Epoch [{epoch+1}/50] | Loss: {loss.item():.4f}")

# 使用SGD优化器训练
print("使用SGD优化器训练模型：")
train_model(optimizer_sgd, "SGD")

# 使用Adam优化器重新初始化模型和优化器
model = SimpleModel(input_dim, output_dim)
optimizer_adam = optim.Adam(model.parameters(), lr=0.01)
print("\n使用Adam优化器训练模型：")
train_model(optimizer_adam, "Adam")

# 测试模型性能
def evaluate_model():
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, predicted = torch.max(outputs, 1)
        accuracy = accuracy_score(y_test_tensor.numpy(), predicted.numpy())
    return accuracy

# 测试并打印结果
print("\n测试模型性能：")
print(f"使用SGD优化器的准确率: {evaluate_model() * 100:.2f}%")
print(f"使用Adam优化器的准确率: {evaluate_model() * 100:.2f}%")
