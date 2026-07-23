# 10.3.1 量化与蒸馏在Deepseek-V3中的应用
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.quantization import quantize_dynamic, QuantWrapper, default_dynamic_qconfig

# 自定义数据集
class SimpleDataset(Dataset):
    def __init__(self, size):
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 2, (size,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 教师模型
class TeacherModel(nn.Module):
    def __init__(self):
        super(TeacherModel, self).__init__()
        self.fc1 = nn.Linear(10, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 学生模型
class StudentModel(nn.Module):
    def __init__(self):
        super(StudentModel, self).__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 蒸馏训练函数
def distill_teacher_to_student(teacher, student, dataloader, epochs=5):
    teacher.eval()
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    distillation_loss = nn.KLDivLoss(reduction='batchmean')  # 蒸馏损失

    for epoch in range(epochs):
        student.train()
        epoch_loss = 0
        for inputs, targets in dataloader:
            inputs, targets = inputs, targets
            optimizer.zero_grad()
            
            # 教师模型输出
            with torch.no_grad():
                teacher_logits = teacher(inputs)
            
            # 学生模型输出
            student_logits = student(inputs)
            
            # 组合损失
            hard_loss = criterion(student_logits, targets)
            soft_loss = distillation_loss(
                torch.log_softmax(student_logits / 2, dim=1),  # 温度=2
                torch.softmax(teacher_logits / 2, dim=1)
            )
            loss = hard_loss + soft_loss
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch + 1}: Loss = {epoch_loss:.4f}")

# 量化函数
def quantize_model(model):
    qconfig = default_dynamic_qconfig
    model = QuantWrapper(model)  # 包装模型
    model.qconfig = qconfig
    model_prepared = torch.quantization.prepare(model)
    return torch.quantization.convert(model_prepared)

# 数据加载
dataset = SimpleDataset(1000)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 初始化教师和学生模型
teacher_model = TeacherModel()
student_model = StudentModel()

# 蒸馏训练
distill_teacher_to_student(teacher_model, student_model, dataloader)

# 量化学生模型
quantized_student_model = quantize_dynamic(student_model, {nn.Linear}, dtype=torch.qint8)
print("\n学生模型量化完成")

# 测试数据
test_inputs = torch.randn(5, 10)
teacher_model.eval()
student_model.eval()
quantized_student_model.eval()

with torch.no_grad():
    print("教师模型预测:", teacher_model(test_inputs))
    print("学生模型预测:", student_model(test_inputs))
    print("量化学生模型预测:", quantized_student_model(test_inputs))
