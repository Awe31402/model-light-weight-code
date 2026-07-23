# 5.2.2 蒸馏的损失函数与训练过程
import torch
import torch.nn as nn
import torch.optim as optim
import time

# =====================
# 1. 定义教师模型与学生模型
# =====================
class TeacherNet(nn.Module):
    def __init__(self, input_dim=100, hidden_dim=128, num_classes=10):
        super(TeacherNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

class StudentNet(nn.Module):
    def __init__(self, input_dim=100, hidden_dim=32, num_classes=10):
        super(StudentNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.fc2(x)
        return x

# =====================
# 2. 定义蒸馏损失函数
# =====================
def distillation_loss(teacher_logits, student_logits, labels,
                      T=2.0, alpha=0.5):
    # 软目标损失
    soft_target_loss = nn.KLDivLoss(reduction='batchmean')(
        nn.LogSoftmax(dim=1)(student_logits / T),
        nn.Softmax(dim=1)(teacher_logits / T)
    ) * (T * T)
    
    # 真实标签损失
    hard_target_loss = nn.CrossEntropyLoss()(student_logits, labels)
    
    # 总损失 = alpha * 软目标损失 + (1 - alpha) * 真实标签损失
    loss = alpha * soft_target_loss + (1 - alpha) * hard_target_loss
    return loss

# =====================
# 3. 训练函数
# =====================
def train_distillation(teacher_model, student_model, optimizer, data, labels,
                       T=2.0, alpha=0.5):
    student_model.train()
    optimizer.zero_grad()
    
    # 获取教师模型输出（无需梯度）
    with torch.no_grad():
        teacher_logits = teacher_model(data)
    
    # 学生模型前向传播
    student_logits = student_model(data)
    
    # 计算蒸馏损失
    loss = distillation_loss(teacher_logits, student_logits, labels, T, alpha)
    loss.backward()
    optimizer.step()
    return loss.item()

# =====================
# 4. 主流程：初始化、训练与验证
# =====================
if __name__ == '__main__':
    # 模拟随机数据
    torch.manual_seed(0)
    input_dim = 100
    batch_size = 64
    data = torch.randn(batch_size, input_dim)
    labels = torch.randint(0, 10, (batch_size,))

    # 初始化教师模型（假设已训练好，此处仅作示例）
    teacher_model = TeacherNet(input_dim=input_dim, hidden_dim=128, num_classes=10)
    # 初始化学生模型
    student_model = StudentNet(input_dim=input_dim, hidden_dim=32, num_classes=10)
    
    # 优化器
    optimizer = optim.Adam(student_model.parameters(), lr=0.001)
    
    # 模拟训练过程
    num_epochs = 5
    for epoch in range(num_epochs):
        loss_val = train_distillation(teacher_model, student_model, optimizer, data, labels,
                                      T=2.0, alpha=0.7)
        print(f"Epoch [{epoch+1}/{num_epochs}] - 蒸馏训练损失: {loss_val:.4f}")
    
    # 简单验证：计算学生模型最终输出的分布
    student_model.eval()
    with torch.no_grad():
        output = student_model(data)
    print("训练结束, 学生模型最后输出示例:", output[0])
