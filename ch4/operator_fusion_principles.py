# 4.1.1 算子融合原理
import torch
import torch.nn as nn
import copy

# 定义一个包含卷积和批归一化的简单模型
class ConvBNReLU(nn.Module):
    def __init__(self):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out

# 定义融合后的卷积与批归一化
class ConvBNReLU_Fused(nn.Module):
    def __init__(self, conv, bn, relu):
        super(ConvBNReLU_Fused, self).__init__()
        # 融合卷积和批归一化参数
        self.fused_conv = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                                    conv.stride, conv.padding, bias=True)
        
        # 计算融合后的卷积权重和偏置
        w = conv.weight.clone()
        if bn.affine:
            w = w * (bn.weight / torch.sqrt(bn.running_var + bn.eps)).reshape(-1, 1, 1, 1)
            b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
            self.fused_conv.bias = b
        else:
            self.fused_conv.bias = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
        
        self.fused_conv.weight.data = w
        self.relu = relu
    
    def forward(self, x):
        out = self.fused_conv(x)
        out = self.relu(out)
        return out

# 初始化原始模型
original_model = ConvBNReLU()
original_model.eval()

# 复制模型用于融合
fused_model = copy.deepcopy(original_model)
fused_model = ConvBNReLU_Fused(fused_model.conv, fused_model.bn, fused_model.relu)
fused_model.eval()

# 创建随机输入数据
input_tensor = torch.randn(1, 3, 224, 224)

# 原始模型推理
with torch.no_grad():
    output_original = original_model(input_tensor)

# 融合后模型推理
with torch.no_grad():
    output_fused = fused_model(input_tensor)

# 计算输出差异
difference = torch.abs(output_original - output_fused).max().item()

print(f"融合前后输出最大差异: {difference:.6f}")
