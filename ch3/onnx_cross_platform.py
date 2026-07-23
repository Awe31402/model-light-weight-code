# 3.4.1 使用ONNX进行跨平台转换
# 使用ONNX进行跨平台转换的示例代码

import torch
import torch.nn as nn
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import os

# 定义一个简单的PyTorch模型
class SimpleModel(nn.Module):
    def __init__(self, input_size=10, hidden_size=20, num_classes=5):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.softmax(out)
        return out

def export_pytorch_to_onnx(model, dummy_input, onnx_path):
    """
    将PyTorch模型导出为ONNX格式
    """
    model.eval()
    torch.onnx.export(
        model,                      # 要转换的模型
        dummy_input,                # 模型的输入
        onnx_path,                  # 保存ONNX模型的路径
        export_params=True,         # 是否导出训练好的参数
        opset_version=18,           # ONNX的opset版本
        do_constant_folding=True,   # 是否执行常量折叠优化
        input_names=['input'],      # 输入名称
        output_names=['output'],    # 输出名称
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}  # 动态批次大小
    )
    print(f"模型已成功导出为ONNX格式，保存在 {onnx_path}")

def verify_onnx_model(onnx_path):
    """
    验证ONNX模型的结构和完整性
    """
    try:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print("ONNX模型结构验证通过。")
    except onnx.checker.ValidationError as e:
        print(f"ONNX模型验证失败: {e}")

def run_onnx_inference(onnx_path, input_data):
    """
    使用ONNX Runtime进行推理
    """
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_data})
    return outputs[0]

def main():
    # 定义模型路径
    onnx_model_path = "simple_model.onnx"
    
    # 实例化并初始化PyTorch模型
    model = SimpleModel()
    for param in model.parameters():
        nn.init.uniform_(param, -0.1, 0.1)
    
    # 创建一个虚拟输入
    dummy_input = torch.randn(1, 10)
    
    # 导出模型为ONNX格式
    export_pytorch_to_onnx(model, dummy_input, onnx_model_path)
    
    # 验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 准备推理输入数据
    input_data = np.random.randn(1, 10).astype(np.float32)
    
    # 使用ONNX Runtime进行推理
    onnx_output = run_onnx_inference(onnx_model_path, input_data)
    print(f"ONNX模型推理输出:\n{onnx_output}")
    
    # 对比PyTorch模型的推理结果
    model.eval()
    with torch.no_grad():
        pytorch_output = model(torch.from_numpy(input_data))
    print(f"PyTorch模型推理输出:\n{pytorch_output.numpy()}")
    
    # 计算输出差异
    difference = np.abs(onnx_output - pytorch_output.numpy())
    print(f"ONNX与PyTorch模型输出差异:\n{difference}")

if __name__ == "__main__":
    main()
# 3.4.2 TensorFlow Lite与Edge模型优化
