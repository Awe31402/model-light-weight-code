# 6.7.1 数据格式与模型接口的设计
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_20newsgroups
import json

# 数据集加载与处理
print("加载数据集...")
try:
    data = fetch_20newsgroups(subset='all', categories=['sci.space', 'rec.sport.hockey'])
    X, y = data.data, data.target
except Exception:
    X = ["space satellite rocket astronomy orbit telescope" * 5, "hockey team puck goal ice tournament player" * 5] * 100
    y = [0, 1] * 100

# 文本向量化
vectorizer = CountVectorizer(max_features=1000)
X = vectorizer.fit_transform(X).toarray()

# 划分训练和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 自定义Dataset类，规范数据格式
class TextDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 创建DataLoader
train_dataset = TextDataset(X_train, y_train)
test_dataset = TextDataset(X_test, y_test)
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

# 初始化模型
input_dim = X_train.shape[1]
output_dim = len(set(y_train))
model = TextClassifier(input_dim, output_dim)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练模型
def train_model(model, train_loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_data, batch_labels in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# 测试模型
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            outputs = model(batch_data)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")

# 定义模型接口
def model_interface(model, input_data):
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(input_data, dtype=torch.float32)
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)
        response = {"predictions": predicted.tolist()}
        return json.dumps(response, indent=4)

# 训练和测试模型
print("训练模型...")
train_model(model, train_loader)

print("\n测试模型...")
test_model(model, test_loader)

# 模型接口调用示例
sample_input = X_test[:5]  # 使用测试集的前5个样本作为输入
response = model_interface(model, sample_input)
print("\n模型接口返回结果：")
print(response)
