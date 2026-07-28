# 6.4.3 损失函数的数值稳定性
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 加载数据集
try:
    data = fetch_20newsgroups(subset='all', categories=['sci.space', 'rec.sport.hockey'])
    X, y = data.data, data.target
except Exception:
    X = ["space satellite rocket astronomy orbit telescope" * 5, "hockey team puck goal ice tournament player" * 5] * 100
    y = [0, 1] * 100

# 文本向量化
vectorizer = CountVectorizer(max_features=1000)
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

# 定义模型
class StableClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(StableClassifier, self).__init__()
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
model = StableClassifier(input_dim, output_dim)

# 定义损失函数（增强数值稳定性）
criterion = nn.CrossEntropyLoss()

# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 定义梯度剪裁函数
def clip_gradients(model, max_norm):
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

# 训练函数
def train_model(model, X_train, y_train, criterion, optimizer, epochs=20):
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        
        # 应用梯度剪裁
        clip_gradients(model, max_norm=5.0)
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# 测试函数
def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y_test).sum().item() / len(y_test)
    print(f"测试集准确率: {accuracy * 100:.2f}%")

# 训练模型
print("训练模型：")
train_model(model, X_train_tensor, y_train_tensor, criterion, optimizer)

# 测试模型
print("\n测试模型性能：")
evaluate_model(model, X_test_tensor, y_test_tensor)
