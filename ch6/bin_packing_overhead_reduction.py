# 6.10.2 通过装箱减少计算开销
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random

# 自定义数据集类
class SequenceDataset(Dataset):
    def __init__(self, num_samples=1000, max_length=50, vocab_size=100):
        self.data = [np.random.randint(1, vocab_size, size=(random.randint(1, max_length),)) for _ in range(num_samples)]
        self.labels = np.random.randint(0, 2, size=num_samples)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 装箱操作：动态填充序列
def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = [len(seq) for seq in sequences]
    max_length = max(lengths)
    padded_sequences = [np.pad(seq, (0, max_length - len(seq))) for seq in sequences]
    return torch.tensor(padded_sequences, dtype=torch.long), torch.tensor(labels, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)

# 创建数据集和加载器
dataset = SequenceDataset(num_samples=500, max_length=50)
loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

# 定义模型
class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(SequenceClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        output = self.fc(hidden[-1])
        return output

# 初始化模型、损失函数和优化器
vocab_size = 100
embedding_dim = 16
hidden_dim = 32
output_dim = 2
torch.backends.cudnn.enabled = False
model = SequenceClassifier(vocab_size, embedding_dim, hidden_dim, output_dim).cuda()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train_model(model, loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (inputs, labels, lengths) in enumerate(loader):
            inputs, labels, lengths = inputs.cuda(), labels.cuda(), lengths.cuda()

            optimizer.zero_grad()
            outputs = model(inputs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")

        print(f"Epoch {epoch+1}/{epochs}, Total Loss: {total_loss:.4f}")

# 测试函数
def test_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels, lengths in loader:
            inputs, labels, lengths = inputs.cuda(), labels.cuda(), lengths.cuda()
            outputs = model(inputs, lengths)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")

# 训练与测试模型
print("训练模型...")
train_model(model, loader)

print("\n测试模型...")
test_model(model, loader)
