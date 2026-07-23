# 5.2.3 如何选择蒸馏-教师网络模型
import torch
import torch.nn as nn
import torch.optim as optim

# 定义两个不同规模的教师模型示例
class TeacherModelA(nn.Module):
    def __init__(self):
        super(TeacherModelA, self).__init__()
        self.fc1 = nn.Linear(100, 128)
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class TeacherModelB(nn.Module):
    def __init__(self):
        super(TeacherModelB, self).__init__()
        self.fc1 = nn.Linear(100, 256)
        self.fc2 = nn.Linear(256, 10)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 随机生成训练数据与标签
def random_data():
    data = torch.randn(64, 100)  # 批量大小64, 特征维度100
    labels = torch.randint(0, 10, (64,))  # 10个类别
    return data, labels

# 训练函数
def train_model(model, data, labels, num_epochs=2):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(num_epochs):
        outputs = model(data)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# 验证函数：返回准确率
def evaluate_model(model, data, labels):
    model.eval()
    with torch.no_grad():
        outputs = model(data)
        _, preds = torch.max(outputs, 1)
        acc = (preds == labels).float().mean().item()
    return acc

if __name__ == '__main__':
    # 1. 训练并评估TeacherModelA
    dataA, labelsA = random_data()
    modelA = TeacherModelA()
    train_model(modelA, dataA, labelsA)
    accA = evaluate_model(modelA, dataA, labelsA)
    
    # 2. 训练并评估TeacherModelB
    dataB, labelsB = random_data()
    modelB = TeacherModelB()
    train_model(modelB, dataB, labelsB)
    accB = evaluate_model(modelB, dataB, labelsB)
    
    # 3. 对比教师模型的表现并选择更优者
    chosen_teacher = "TeacherModelA" if accA > accB else "TeacherModelB"
    print(f"TeacherModelA准确率: {accA:.4f}")
    print(f"TeacherModelB准确率: {accB:.4f}")
    print(f"选择教师模型: {chosen_teacher}")
