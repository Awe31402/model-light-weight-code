# 5.1.1 定点量化与浮点量化的区别
import torch
import torch.nn as nn
import torch.quantization
import time
import os
import copy

# 定义一个简单的卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(16 * 32 * 32, 10)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        return x

# 创建并准备模型
model_fp32 = SimpleCNN()
model_fp32.eval()

# 定义随机输入数据
input_tensor = torch.randn(1, 3, 32, 32)

# 定点量化（INT8）
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32, {nn.Linear}, dtype=torch.qint8
)
model_int8.eval()

# 浮点量化（Float16）
model_fp16 = copy.deepcopy(model_fp32).half()
model_fp16.eval()

# 测量模型大小
def get_model_size(model):
    torch.save(model.state_dict(), "temp.p")
    size = os.path.getsize("temp.p") / 1e6  # MB
    if os.path.exists("temp.p"):
        os.remove("temp.p")
    return size

size_fp32 = get_model_size(model_fp32)
size_int8 = get_model_size(model_int8)
size_fp16 = get_model_size(model_fp16)

# 测量推理时间
def measure_inference_time(model, input_tensor, device='cpu', dtype=torch.float32):
    model = model.to(device)
    inp = input_tensor.to(device).to(dtype)
    with torch.no_grad():
        if device == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()
        for _ in range(100):
            output = model(inp)
        if device == 'cuda':
            torch.cuda.synchronize()
        end_time = time.time()
    return end_time - start_time

time_fp32 = measure_inference_time(model_fp32, input_tensor, device='cpu', dtype=torch.float32)
time_int8 = measure_inference_time(model_int8, input_tensor, device='cpu', dtype=torch.float32)
time_fp16 = measure_inference_time(model_fp16, input_tensor, device='cuda', dtype=torch.float16)

# 比较输出一致性
output_fp32 = model_fp32(input_tensor)
output_int8 = model_int8(input_tensor)
output_fp16 = model_fp16(input_tensor.cuda().half()).cpu()

diff_int8 = torch.abs(output_fp32 - output_int8.float()).max().item()
diff_fp16 = torch.abs(output_fp32 - output_fp16.float()).max().item()

# 输出结果
print(f"模型大小 - FP32: {size_fp32:.4f} MB, INT8: {size_int8:.4f} MB, FP16: {size_fp16:.4f} MB")
print(f"推理时间（100次） - FP32: {time_fp32:.4f} 秒, INT8: {time_int8:.4f} 秒, FP16: {time_fp16:.4f} 秒")
print(f"输出差异 - INT8: {diff_int8:.6f}, FP16: {diff_fp16:.6f}")
