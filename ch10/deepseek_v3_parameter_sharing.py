# 10.1.2 模型参数共享与层次结构优化
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# 自定义多任务数据集
class MultiTaskDataset(Dataset):
    def __init__(self, texts, class_labels, regression_targets):
        self.texts = texts
        self.class_labels = class_labels
        self.regression_targets = regression_targets

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.class_labels[idx], self.regression_targets[idx]

# 多任务学习模型，带参数共享和层次结构优化
class SharedMultiTaskModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, shared_hidden_dim, num_classes):
        super(SharedMultiTaskModel, self).__init__()
        # 参数共享的嵌入层和隐藏层
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.shared_fc = nn.Linear(embed_dim, shared_hidden_dim)
        
        # 分类任务的独立输出层
        self.classification_fc = nn.Linear(shared_hidden_dim, num_classes)
        
        # 回归任务的独立输出层
        self.regression_fc = nn.Linear(shared_hidden_dim, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        pooled = torch.mean(embedded, dim=1)  # 平均池化表示
        
        # 参数共享的部分
        shared_output = torch.relu(self.shared_fc(pooled))
        
        # 分类任务输出
        classification_output = self.classification_fc(shared_output)
        
        # 回归任务输出
        regression_output = self.regression_fc(shared_output)
        
        return classification_output, regression_output

# 模拟数据
texts = torch.randint(0, 1000, (100, 10))  # 100条文本，每条10个词
class_labels = torch.randint(0, 2, (100,))  # 二分类任务
regression_targets = torch.rand(100)  # 回归任务的目标值

dataset = MultiTaskDataset(texts, class_labels, regression_targets)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

# 模型训练
vocab_size = 1000
embed_dim = 128
shared_hidden_dim = 64
num_classes = 2

model = SharedMultiTaskModel(vocab_size, embed_dim, shared_hidden_dim, num_classes)
optimizer = optim.Adam(model.parameters(), lr=0.001)
classification_criterion = nn.CrossEntropyLoss()
regression_criterion = nn.MSELoss()

# 训练循环
for epoch in range(5):
    model.train()
    epoch_classification_loss = 0
    epoch_regression_loss = 0
    for inputs, class_targets, regression_targets in dataloader:
        optimizer.zero_grad()
        
        classification_outputs, regression_outputs = model(inputs)
        
        # 分类任务损失
        classification_loss = classification_criterion(classification_outputs, class_targets)
        
        # 回归任务损失
        regression_loss = regression_criterion(regression_outputs.squeeze(), regression_targets)
        
        # 总损失
        total_loss = classification_loss + regression_loss
        total_loss.backward()
        optimizer.step()
        
        epoch_classification_loss += classification_loss.item()
        epoch_regression_loss += regression_loss.item()

    print(f"Epoch {epoch + 1}: Classification Loss = {epoch_classification_loss:.4f}, Regression Loss = {epoch_regression_loss:.4f}")

# 测试数据
test_texts = torch.randint(0, 1000, (5, 10))  # 5条测试文本
model.eval()
with torch.no_grad():
    test_classification_outputs, test_regression_outputs = model(test_texts)
    test_predictions = torch.argmax(test_classification_outputs, dim=1)
    print("\nTest Classification Predictions:", test_predictions)
    print("Test Regression Predictions:", test_regression_outputs.squeeze())
