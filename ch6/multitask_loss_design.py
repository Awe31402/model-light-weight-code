# 6.4.2 多任务学习中的损失函数设计
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 生成分类任务数据
X_class, y_class = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
X_class_train, X_class_test, y_class_train, y_class_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# 生成回归任务数据
X_reg, y_reg = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_class_train = scaler.fit_transform(X_class_train)
X_class_test = scaler.transform(X_class_test)
X_reg_train = scaler.fit_transform(X_reg_train)
X_reg_test = scaler.transform(X_reg_test)

# 转换为张量
X_train = torch.tensor(X_class_train, dtype=torch.float32)
y_class_train = torch.tensor(y_class_train, dtype=torch.float32)
y_reg_train = torch.tensor(y_reg_train, dtype=torch.float32)

X_test = torch.tensor(X_class_test, dtype=torch.float32)
y_class_test = torch.tensor(y_class_test, dtype=torch.float32)
y_reg_test = torch.tensor(y_reg_test, dtype=torch.float32)

# 定义多任务模型
class MultiTaskModel(nn.Module):
    def __init__(self, input_dim):
        super(MultiTaskModel, self).__init__()
        self.shared_layer = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.classification_head = nn.Linear(64, 1)
        self.regression_head = nn.Linear(64, 1)

    def forward(self, x):
        shared_output = self.relu(self.shared_layer(x))
        class_output = torch.sigmoid(self.classification_head(shared_output))
        reg_output = self.regression_head(shared_output)
        return class_output, reg_output

# 初始化模型和优化器
input_dim = X_train.shape[1]
model = MultiTaskModel(input_dim)
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 定义损失函数
classification_loss_fn = nn.BCELoss()  # 二分类损失函数
regression_loss_fn = nn.MSELoss()      # 回归任务损失函数

# 定义动态损失加权策略
def dynamic_weighted_loss(class_loss, reg_loss, epoch):
    # 简单动态策略：前半程注重分类，后半程注重回归
    weight_class = max(0.5, 1 - epoch / 100)
    weight_reg = 1 - weight_class
    return weight_class * class_loss + weight_reg * reg_loss

# 训练函数
def train_model(model, X_train, y_class_train, y_reg_train):
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        class_output, reg_output = model(X_train)
        class_loss = classification_loss_fn(class_output.squeeze(), y_class_train)
        reg_loss = regression_loss_fn(reg_output.squeeze(), y_reg_train)
        total_loss = dynamic_weighted_loss(class_loss, reg_loss, epoch)
        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Classification Loss: {class_loss.item():.4f}, Regression Loss: {reg_loss.item():.4f}, Total Loss: {total_loss.item():.4f}")

# 测试函数
def evaluate_model(model, X_test, y_class_test, y_reg_test):
    model.eval()
    with torch.no_grad():
        class_output, reg_output = model(X_test)
        class_output = (class_output.squeeze() > 0.5).float()
        classification_accuracy = (class_output == y_class_test).sum().item() / len(y_class_test)
        regression_mse = regression_loss_fn(reg_output.squeeze(), y_reg_test)
        print(f"Classification Accuracy: {classification_accuracy * 100:.2f}%, Regression MSE: {regression_mse.item():.4f}")

# 训练模型
train_model(model, X_train, y_class_train, y_reg_train)

# 测试模型
print("\n测试结果：")
evaluate_model(model, X_test, y_class_test, y_reg_test)
