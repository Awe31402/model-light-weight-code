# 10.3.2 模型压缩与推理速度提升
import torch
import torch.nn as nn
import torch.quantization as quant
from transformers import BertModel, BertTokenizer
from time import time

# 定义教师模型和学生模型
class TeacherModel(nn.Module):
    def __init__(self):
        super(TeacherModel, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_output)

class StudentModel(nn.Module):
    def __init__(self):
        super(StudentModel, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased', torchscript=True)
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_output)

# 数据准备
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
inputs = tokenizer("Deepseek model compression improves inference speed.", return_tensors="pt")

# 初始化模型
teacher_model = TeacherModel()
student_model = StudentModel()

# 定义蒸馏损失函数
class DistillationLoss(nn.Module):
    def __init__(self, temperature=2.0):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits):
        teacher_probs = nn.functional.softmax(teacher_logits / self.temperature, dim=1)
        student_probs = nn.functional.log_softmax(student_logits / self.temperature, dim=1)
        return self.kl_div(student_probs, teacher_probs)

# 蒸馏训练
optimizer = torch.optim.Adam(student_model.parameters(), lr=3e-5)
distillation_loss_fn = DistillationLoss()

teacher_model.eval()
student_model.train()

for epoch in range(5):  # 简化示例，使用小批量训练
    optimizer.zero_grad()
    
    with torch.no_grad():
        teacher_logits = teacher_model(inputs['input_ids'], inputs['attention_mask'])

    student_logits = student_model(inputs['input_ids'], inputs['attention_mask'])
    loss = distillation_loss_fn(student_logits, teacher_logits)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 量化模型
quantized_model = quant.quantize_dynamic(
    student_model, {nn.Linear}, dtype=torch.qint8
)

# 推理对比
def benchmark_model(model, inputs):
    model.eval()
    start_time = time()
    with torch.no_grad():
        for _ in range(100):
            model(inputs['input_ids'], inputs['attention_mask'])
    return time() - start_time

original_time = benchmark_model(student_model, inputs)
quantized_time = benchmark_model(quantized_model, inputs)

print(f"Original Model Inference Time: {original_time:.2f} seconds")
print(f"Quantized Model Inference Time: {quantized_time:.2f} seconds")
