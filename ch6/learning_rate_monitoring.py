# 6.3.3 动态调整学习率与训练过程监控
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# 加载数据集
try:
    data = fetch_20newsgroups(subset='all', categories=['rec.sport.hockey', 'sci.space'])
    X, y = data.data, data.target
except Exception:
    X = ["space satellite rocket astronomy orbit telescope" * 5, "hockey team puck goal ice tournament player" * 5] * 100
    y = [0, 1] * 100

# 文本向量化
vectorizer = TfidfVectorizer(max_features=2000)
X = vectorizer.fit_transform(X).toarray()

# 标签编码
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 转换为张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 创建DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 定义简单的分类模型
class SimpleModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleModel, self).__init__()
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
output_dim = len(label_encoder.classes_)
model = SimpleModel(input_dim, output_dim)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 定义学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# 定义训练函数
def train_model(model, train_loader, optimizer, scheduler):
    model.train()
    for epoch in range(10):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # 调整学习率
        scheduler.step()
        
        print(f"Epoch [{epoch+1}/10], Loss: {total_loss:.4f}, Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

# 定义测试函数
def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
    accuracy = correct / total
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 训练模型并监控学习率
print("训练过程：")
train_model(model, train_loader, optimizer, scheduler)

# 测试模型性能
print("\n测试过程：")
evaluate_model(model, test_loader)
