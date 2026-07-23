# 6.5.2 推理与训练性能的综合评估
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 数据生成与预处理
X, y = make_classification(n_samples=5000, n_features=50, n_classes=2, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 转换为张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 定义简单的分类模型
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 初始化模型
input_dim = X_train.shape[1]
output_dim = 2  # 二分类
model = SimpleClassifier(input_dim, output_dim)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 训练性能评估函数
def evaluate_training_performance(model, X_train, y_train, epochs=5):
    model.train()
    start_time = time.time()
    for epoch in range(epochs):
        epoch_start = time.time()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f} - Time: {epoch_time:.4f}s")
    total_time = time.time() - start_time
    print(f"Total Training Time: {total_time:.4f}s, Average Time per Epoch: {total_time / epochs:.4f}s")

# 推理性能评估函数
def evaluate_inference_performance(model, X_test, batch_size=64):
    model.eval()
    num_batches = len(X_test) // batch_size
    start_time = time.time()
    with torch.no_grad():
        for i in range(num_batches):
            batch_data = X_test[i * batch_size:(i + 1) * batch_size]
            _ = model(batch_data)
    end_time = time.time()
    inference_time = end_time - start_time
    throughput = len(X_test) / inference_time
    print(f"Inference Time: {inference_time:.4f}s, Throughput: {throughput:.2f} samples/s")

# 训练性能测试
print("训练性能评估：")
evaluate_training_performance(model, X_train_tensor, y_train_tensor)

# 推理性能测试
print("\n推理性能评估：")
evaluate_inference_performance(model, X_test_tensor)
