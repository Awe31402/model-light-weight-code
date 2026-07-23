# 4.2.1 张量布局原理
import torch
import torch.nn as nn
import time

# 定义一个简单的卷积模型
class SimpleConv(nn.Module):
    def __init__(self, layout='NCHW'):
        super(SimpleConv, self).__init__()
        self.layout = layout
        self.conv = nn.Conv2d(3, 64, kernel_size=3, padding=1)
    
    def forward(self, x):
        return self.conv(x)

# 创建模型实例，分别使用NCHW和NHWC布局
model_nchw = SimpleConv(layout='NCHW').cuda()
model_nhwc = SimpleConv(layout='NHWC').cuda()

# 随机输入数据
input_nchw = torch.randn(32, 3, 224, 224).cuda()
input_nhwc = input_nchw.permute(0, 2, 3, 1).contiguous()  # 转换为NHWC布局

# 定义推理次数
num_runs = 100

# 测量NCHW布局的推理时间
model_nchw.eval()
with torch.no_grad():
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        output_nchw = model_nchw(input_nchw)
    torch.cuda.synchronize()
    end_time = time.time()
    time_nchw = end_time - start_time

# 测量NHWC布局的推理时间
model_nhwc.eval()
with torch.no_grad():
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        input = input_nhwc.permute(0, 3, 1, 2).contiguous()  # 转回NCHW进行计算
        output_nhwc = model_nhwc(input)
    torch.cuda.synchronize()
    end_time = time.time()
    time_nhwc = end_time - start_time

# 输出结果
print(f"使用NCHW布局的总推理时间: {time_nchw:.4f} 秒")
print(f"使用NHWC布局的总推理时间: {time_nhwc:.4f} 秒")
