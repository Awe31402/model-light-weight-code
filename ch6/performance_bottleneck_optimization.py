# 6.5.3 性能瓶颈的识别与优化
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

# 数据加载与预处理
print("加载数据...")
start_time = time.time()
try:
    data = fetch_20newsgroups(subset='all', categories=['sci.space', 'rec.sport.hockey'])
    X, y = data.data, data.target
except Exception:
    X = ["space satellite rocket astronomy orbit telescope" * 5, "hockey team puck goal ice tournament player" * 5] * 100
    y = [0, 1] * 100

vectorizer = CountVectorizer(max_features=1000)
X = vectorizer.fit_transform(X).toarray()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 创建数据加载器
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

# 基础数据加载器（无优化）
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 定义模型
class TextClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(TextClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 初始化模型、损失函数和优化器
input_dim = X_train.shape[1]
output_dim = len(set(y_train))
model = TextClassifier(input_dim, output_dim)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 性能评估函数
def evaluate_model_performance(model, loader, criterion, optimizer, epochs=5):
    model.train()
    total_training_time = 0

    for epoch in range(epochs):
        epoch_start_time = time.time()
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(loader):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_time = time.time() - epoch_start_time
        total_training_time += epoch_time
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}, Time: {epoch_time:.2f}s")
    print(f"Total Training Time: {total_training_time:.2f}s")

# 性能优化：使用更高效的数据加载
optimized_train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)

# 优化后的训练函数
def train_optimized_model(model, loader, criterion, optimizer, epochs=5):
    model.train()
    total_training_time = 0

    for epoch in range(epochs):
        epoch_start_time = time.time()
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_time = time.time() - epoch_start_time
        total_training_time += epoch_time
        print(f"Optimized Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}, Time: {epoch_time:.2f}s")
    print(f"Optimized Total Training Time: {total_training_time:.2f}s")

# 性能评估
print("评估未优化的训练性能...")
evaluate_model_performance(model, train_loader, criterion, optimizer)

# 优化后训练
print("\n优化训练性能...")
model = model.cuda()  # 模型移动到GPU
criterion = criterion.cuda()
optimizer = optim.Adam(model.parameters(), lr=0.001)
train_optimized_model(model, optimized_train_loader, criterion, optimizer)

# 推理性能评估
def evaluate_inference_performance(model, loader):
    model.eval()
    total_inference_time = 0
    with torch.no_grad():
        for batch_idx, (inputs, _) in enumerate(loader):
            inputs = inputs.cuda()
            start_time = time.time()
            _ = model(inputs)
            total_inference_time += time.time() - start_time
    print(f"Total Inference Time: {total_inference_time:.4f}s")

print("\n评估推理性能...")
evaluate_inference_performance(model, test_loader)
