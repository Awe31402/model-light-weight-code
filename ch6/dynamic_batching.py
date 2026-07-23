# 6.8.1 动态Batch的选择与调整
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random

# 模拟序列数据集
class DynamicSequenceDataset(Dataset):
    def __init__(self, num_samples=1000, max_length=50, vocab_size=100):
        self.data = [np.random.randint(1, vocab_size, size=(random.randint(1, max_length),)) for _ in range(num_samples)]
        self.labels = np.random.randint(0, 2, size=num_samples)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 动态填充与对齐
def dynamic_collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = [len(seq) for seq in sequences]
    max_length = max(lengths)
    padded_sequences = [np.pad(seq, (0, max_length - len(seq))) for seq in sequences]
    return torch.tensor(padded_sequences, dtype=torch.long), torch.tensor(labels, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)

# 创建数据集与加载器
dataset = DynamicSequenceDataset(num_samples=500, max_length=50)
loader = DataLoader(dataset, batch_size=None, collate_fn=dynamic_collate_fn)  # 每次动态生成Batch

# 定义模型
class DynamicBatchModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(DynamicBatchModel, self).__init__()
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
vocab_size = 100
embedding_dim = 16
hidden_dim = 32
output_dim = 2
model = DynamicBatchModel(vocab_size, embedding_dim, hidden_dim, output_dim)

# 定义损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train_model(model, loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_data, batch_labels, lengths in loader:
            optimizer.zero_grad()
            outputs = model(batch_data, lengths)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# 推理函数
def inference_model(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_data, batch_labels, lengths in loader:
            outputs = model(batch_data, lengths)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
    print(f"Inference Accuracy: {correct / total * 100:.2f}%")

# 训练模型
print("训练模型...")
train_model(model, loader)

# 推理性能评估
print("\n推理性能评估...")
inference_model(model, loader)
