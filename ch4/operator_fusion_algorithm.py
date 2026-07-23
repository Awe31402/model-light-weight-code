# 4.1.2 典型算子融合算法的实现
import torch
import torch.nn as nn
import torch.fx as fx
import copy

# 定义包含卷积与ReLU的原始模型
class OriginalModel(nn.Module):
    def __init__(self):
        super(OriginalModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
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

# 自定义算子融合的图转换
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
input_tensor = torch.randn(1, 3, 224, 224)

# 原始模型推理
original_model.eval()
with torch.no_grad():
    output_original = original_model(input_tensor)

# 融合后模型推理
fused_model.eval()
with torch.no_grad():
    output_fused = fused_model(input_tensor)

# 计算输出差异
difference = torch.abs(output_original - output_fused).max().item()

print(f"\n融合前后输出最大差异: {difference:.6f}")
