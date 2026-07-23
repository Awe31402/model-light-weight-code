# 6.7.2 数据流与计算图的规范化
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
import numpy as np

# 模拟序列数据集
class SequenceDataset(Dataset):
    def __init__(self, num_samples=1000, max_length=10, vocab_size=50):
        self.data = [np.random.randint(1, vocab_size, size=(np.random.randint(1, max_length),)) for _ in range(num_samples)]
        self.labels = np.random.randint(0, 2, size=num_samples)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 数据加载器，使用动态填充
def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = [len(seq) for seq in sequences]
    max_length = max(lengths)
    padded_sequences = [np.pad(seq, (0, max_length - len(seq))) for seq in sequences]
    return torch.tensor(padded_sequences, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

dataset = SequenceDataset()
train_data, test_data = train_test_split(dataset, test_size=0.2)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False, collate_fn=collate_fn)

# 定义模型
class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(SequenceClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        output = self.fc(hidden[-1])
        return output

# 初始化模型
vocab_size = 50
embedding_dim = 16
hidden_dim = 32
output_dim = 2
model = SequenceClassifier(vocab_size, embedding_dim, hidden_dim, output_dim)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train_model(model, loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_data, batch_labels in loader:
            lengths = [len(seq[seq > 0]) for seq in batch_data]
            optimizer.zero_grad()
            outputs = model(batch_data, lengths)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# 测试函数
def test_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_data, batch_labels in loader:
            lengths = [len(seq[seq > 0]) for seq in batch_data]
            outputs = model(batch_data, lengths)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")

# 训练与测试
print("训练模型...")
train_model(model, train_loader)

print("\n测试模型...")
test_model(model, test_loader)
