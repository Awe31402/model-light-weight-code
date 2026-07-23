# 10.1.1 Deepseek-V3的架构设计与创新
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# 自定义数据集
class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

# 简化版的稀疏专家模型
class SparseMoEModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super(SparseMoEModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gate = nn.Linear(embed_dim, 2)  # 门控机制，决定激活哪个专家
        self.expert1 = nn.Linear(embed_dim, embed_dim)  # 专家网络1
        self.expert2 = nn.Linear(embed_dim, embed_dim)  # 专家网络2
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        pooled = torch.mean(embedded, dim=1)
        gate_output = F.softmax(self.gate(pooled), dim=1)  # 门控输出概率
        expert1_output = self.expert1(pooled)
        expert2_output = self.expert2(pooled)

        # 稀疏激活，选择激活的专家
        output = gate_output[:, 0].unsqueeze(1) * expert1_output + \
                 gate_output[:, 1].unsqueeze(1) * expert2_output

        logits = self.classifier(output)
        return logits

# 模拟数据
texts = torch.randint(0, 1000, (100, 10))  # 100条文本，每条10个词
labels = torch.randint(0, 2, (100,))  # 二分类任务

dataset = TextDataset(texts, labels)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

# 模型训练
vocab_size = 1000
embed_dim = 128
num_classes = 2

model = SparseMoEModel(vocab_size, embed_dim, num_classes)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 训练循环
for epoch in range(5):
    model.train()
    epoch_loss = 0
    correct = 0
    total = 0
    for inputs, targets in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

    accuracy = correct / total
    print(f"Epoch {epoch + 1}: Loss = {epoch_loss:.4f}, Accuracy = {accuracy:.4f}")

# 测试数据
test_texts = torch.randint(0, 1000, (5, 10))  # 5条测试文本
model.eval()
with torch.no_grad():
    test_outputs = model(test_texts)
    test_predictions = torch.argmax(test_outputs, dim=1)
    print("\nTest Predictions:", test_predictions)
