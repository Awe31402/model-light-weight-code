# 10.2.2 动态计算图
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# 自定义数据集
class AdaptiveDataset(Dataset):
    def __init__(self, size):
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 2, (size,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 自适应深度网络
class AdaptiveDepthModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, max_layers):
        super(AdaptiveDepthModel, self).__init__()
        self.max_layers = max_layers
        self.layers = nn.ModuleList([nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(max_layers)])
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            # 根据输入值动态决定是否继续执行
            x = torch.relu(layer(x))
            if torch.mean(x).item() < 0.5:  # 自定义动态退出条件
                break
        return self.classifier(x)

# 模拟数据
dataset = AdaptiveDataset(1000)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 模型初始化
input_dim = 10
hidden_dim = 64
num_classes = 2
max_layers = 5
model = AdaptiveDepthModel(input_dim, hidden_dim, num_classes, max_layers)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 训练循环
epochs = 5
for epoch in range(epochs):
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
test_inputs = torch.randn(5, 10)
model.eval()
with torch.no_grad():
    test_outputs = model(test_inputs)
    test_predictions = torch.argmax(test_outputs, dim=1)
    print("\nTest Predictions:", test_predictions)
