# model_compatibility.py
# 解决PyTorch到ONNX转换中的兼容性问题，通过自定义导出函数处理不支持的操作

import torch
import torch.nn as nn
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import os

# 定义一个包含自定义激活函数的PyTorch模型
class CustomActivation(nn.Module):
    def __init__(self):
        super(CustomActivation, self).__init__()

    def forward(self, x):
        # 自定义激活函数，例如Swish
        return x * torch.sigmoid(x)

class CustomPyTorchModel(nn.Module):
    def __init__(self, input_size=32, hidden_size=64, num_classes=10):
        super(CustomPyTorchModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.act1 = CustomActivation()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.act2 = nn.Softmax(dim=1)  # 使用标准的Softmax激活

    def forward(self, x):
        out = self.fc1(x)
        out = self.act1(out)
        out = self.fc2(out)
        out = self.act2(out)
        return out

def create_and_save_pytorch_model(model_path):
    """
    创建并保存包含自定义激活函数的PyTorch模型
    """
    model = CustomPyTorchModel()
    # 初始化模型参数
    torch.manual_seed(42)
    for param in model.parameters():
        nn.init.uniform_(param, -0.1, 0.1)
    # 保存模型
    torch.save(model.state_dict(), model_path)
    print(f"PyTorch模型已保存到 {model_path}")
    return model

def export_pytorch_to_onnx(model, onnx_model_path, input_size=32):
    """
    将PyTorch模型导出为ONNX格式，处理不支持的自定义激活函数
    """
    model.eval()
    dummy_input = torch.randn(1, input_size)
    # 定义自定义操作符映射
    class Swish(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * torch.sigmoid(x)

        @staticmethod
        def symbolic(g, x):
            return g.op("CustomSwish", x)

    class SwishModule(nn.Module):
        def forward(self, x):
            return Swish.apply(x)

    # 替换自定义激活函数为Swish
    def replace_custom_activation(module):
        for name, child in module.named_children():
            if isinstance(child, CustomActivation):
                setattr(module, name, SwishModule())
            else:
                replace_custom_activation(child)

    replace_custom_activation(model)

    # 定义导出时的操作符处理
    def custom_op_exporter(g, input):
        return g.op("CustomSwish", input)

    # 注册自定义操作符
    torch.onnx.register_custom_op_symbolic('::Swish', custom_op_exporter, 11)

    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_model_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print(f"模型已成功导出为ONNX格式，保存在 {onnx_model_path}")
    except Exception as e:
        print(f"导出模型到ONNX时发生错误: {e}")

def verify_onnx_model(onnx_model_path):
    """
    验证ONNX模型的结构和完整性
    """
    try:
        model = onnx.load(onnx_model_path)
        onnx.checker.check_model(model)
        print("ONNX模型结构验证通过。")
    except onnx.checker.ValidationError as e:
        print(f"ONNX模型验证失败: {e}")

def run_onnx_inference(onnx_model_path, input_data):
    """
    使用ONNX Runtime进行模型推理
    """
    session = ort.InferenceSession(onnx_model_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_data})
    return outputs[0]

def main():
    # 定义路径
    pytorch_model_path = "custom_pytorch_model.pth"
    onnx_model_path = "custom_model.onnx"

    # 步骤1：创建并保存PyTorch模型
    model = create_and_save_pytorch_model(pytorch_model_path)

    # 步骤2：导出PyTorch模型为ONNX格式，处理自定义激活函数
    export_pytorch_to_onnx(model, onnx_model_path)

    # 步骤3：验证ONNX模型
    verify_onnx_model(onnx_model_path)

    # 步骤4：准备推理输入数据
    input_data = np.random.randn(1, 32).astype(np.float32)

    # 步骤5：使用ONNX Runtime进行推理
    onnx_output = run_onnx_inference(onnx_model_path, input_data)
    print(f"ONNX模型推理输出:\n{onnx_output}")

    # 步骤6：对比PyTorch和ONNX模型的推理结果
    model.eval()
    with torch.no_grad():
        pytorch_input = torch.from_numpy(input_data)
        pytorch_output = model(pytorch_input).numpy()
    print(f"PyTorch模型推理输出:\n{pytorch_output}")

    # 计算输出差异
    difference = np.abs(pytorch_output - onnx_output)
    print(f"PyTorch与ONNX模型输出差异:\n{difference}")

if __name__ == "__main__":
    main()
# 3.2.1 TensorFlow到PyTorch的转换
