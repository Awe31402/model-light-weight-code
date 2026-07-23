# 4.1.3 实验：算子融合对推理性能的提升
import torch
import torch.nn as nn
import torch.fx as fx
import copy
import time

# 定义包含卷积与ReLU的原始模型
class OriginalModel(nn.Module):
    def __init__(self):
        super(OriginalModel, self).__init__()
        self.conv1 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        return x

# 定义融合后的卷积与ReLU模块
class ConvReLU_Fused(nn.Module):
    def __init__(self, conv, relu):
        super(ConvReLU_Fused, self).__init__()
        self.fused_conv = conv
        self.relu = relu
    
    def forward(self, x):
        x = self.fused_conv(x)
        x = self.relu(x)
        return x

# 自定义算子融合的图转换器
class ConvReLUFuser(fx.Transformer):
    def call_module(self, target, args, kwargs):
        return super().call_module(target, args, kwargs)
    
    def transform(self):
        modules = dict(self.module.named_modules())
        nodes = list(self.graph.nodes)
        i = 0
        while i < len(nodes) - 1:
            node = nodes[i]
            next_node = nodes[i + 1]
            # 检查当前节点是否为Conv，且下一个节点为ReLU
            if node.op == 'call_module' and isinstance(modules[node.target], nn.Conv2d):
                if next_node.op == 'call_module' and isinstance(modules[next_node.target], nn.ReLU):
                    # 获取Conv与ReLU模块
                    conv = modules[node.target]
                    relu = modules[next_node.target]
                    # 创建融合模块
                    fused = ConvReLU_Fused(conv, relu)
                    fused_name = f"fused_{node.target}"
                    self.module.add_module(fused_name, fused)
                    # 替换节点
                    next_node.replace_all_uses_with(fused_name)
                    # 删除原有模块
                    del self.module._modules[node.target]
                    del self.module._modules[next_node.target]
                    # 更新图
                    node.target = fused_name
                    node.op = 'call_module'
                    node.args = (node.args[0],)
                    nodes.pop(i + 1)
            i += 1
        self.graph.lint()
        self.graph.compile()
        return self.module

# 初始化并打印原始模型
original_model = OriginalModel()
print("原始模型结构：")
print(original_model)

# 使用Torch.fx提取计算图
traced = fx.symbolic_trace(original_model)

# 创建并应用融合转换
fuser = ConvReLUFuser(traced)
fused_model = fuser.transform()
print("\n融合后的模型结构：")
print(fused_model)

# 创建随机输入数据
input_tensor = torch.randn(1, 64, 224, 224)

# 定义推理次数
num_runs = 100

# 测量原始模型推理时间
original_model.eval()
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        output_original = original_model(input_tensor)
    end_time = time.time()
    original_time = end_time - start_time

# 测量融合后模型推理时间
fused_model.eval()
with torch.no_grad():
    start_time = time.time()
    for _ in range(num_runs):
        output_fused = fused_model(input_tensor)
    end_time = time.time()
    fused_time = end_time - start_time

# 计算速度提升
speedup = original_time / fused_time

print(f"\n原始模型推理总时间: {original_time:.4f} 秒")
print(f"融合后模型推理总时间: {fused_time:.4f} 秒")
print(f"推理速度提升: {speedup:.2f} 倍")

# 验证输出一致性
difference = torch.abs(output_original - output_fused).max().item()
print(f"融合前后输出最大差异: {difference:.6f}")
