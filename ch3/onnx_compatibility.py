# onnx_compatibility.py
# 评估和解决ONNX与TensorFlow、PyTorch之间兼容性问题的示例

import torch
import torch.nn as nn
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import os
import subprocess
from onnx import helper, checker
from onnxruntime.quantization import quantize_dynamic, QuantType

# 定义一个包含不被ONNX直接支持的自定义操作符的PyTorch模型
class CustomActivation(nn.Module):
    def __init__(self):
        super(CustomActivation, self).__init__()

    def forward(self, x):
        # 自定义激活函数，例如Sine激活
        return torch.sin(x)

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
    将PyTorch模型导出为ONNX格式，处理自定义激活函数
    """
    model.eval()
    dummy_input = torch.randn(1, input_size)
    
    # 自定义导出函数，替换不支持的操作符
    def custom_exporter(module, inputs, export_path):
        torch.onnx.export(
            module,
            inputs,
            export_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            custom_opsets={'CustomOpset': 1}
        )
    
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_model_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print(f"模型已成功导出为ONNX格式，保存在 {onnx_model_path}")
    except Exception as e:
        print(f"导出模型到ONNX时发生错误: {e}")
        # 处理不支持的操作符
        print("尝试使用自定义导出函数处理不支持的操作符...")
        custom_exporter(model, dummy_input, onnx_model_path)
        print(f"模型已通过自定义导出函数导出为ONNX格式，保存在 {onnx_model_path}")

def verify_onnx_model(onnx_model_path):
    """
    验证ONNX模型的结构和完整性
    """
    try:
        model = onnx.load(onnx_model_path)
        checker.check_model(model)
        print("ONNX模型结构验证通过。")
    except onnx.checker.ValidationError as e:
        print(f"ONNX模型验证失败: {e}")

def modify_onnx_model_for_custom_ops(onnx_model_path, modified_onnx_path):
    """
    修改ONNX模型以处理自定义操作符，例如将CustomActivation替换为标准操作
    """
    model = onnx.load(onnx_model_path)
    graph = model.graph
    for node in graph.node:
        if node.op_type == "CustomActivation":
            # 将CustomActivation替换为Sine激活
            node.op_type = "Sin"
    onnx.save(model, modified_onnx_path)
    print(f"已将CustomActivation替换为Sin，保存为 {modified_onnx_path}")
    return modified_onnx_path

def run_onnx_inference(onnx_model_path, input_data):
    """
    使用ONNX Runtime进行模型推理
    """
    session = ort.InferenceSession(onnx_model_path)
    input_name = session.get_inputs()[0].name
    # 运行推理
    outputs = session.run(None, {input_name: input_data})
    return outputs[0]

def convert_onnx_to_tensorflow(onnx_model_path, tf_saved_model_dir):
    """
    将ONNX模型转换为TensorFlow的SavedModel格式
    """
    try:
        command = [
            "onnx2tf", 
            "-i", onnx_model_path, 
            "-o", tf_saved_model_dir
        ]
        subprocess.run(command, check=True)
        print(f"ONNX模型已转换为TensorFlow SavedModel格式，保存在 {tf_saved_model_dir}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        subprocess.run(["pip", "install", "onnx-tf"], check=True)
        command = [
            "onnx-tf", 
            "convert", 
            "-i", onnx_model_path, 
            "-o", tf_saved_model_dir
        ]
        try:
            subprocess.run(command, check=True)
            print(f"ONNX模型已转换为TensorFlow SavedModel格式，保存在 {tf_saved_model_dir}")
        except subprocess.CalledProcessError as e:
            print(f"ONNX到TensorFlow转换失败: {e}")

def run_tensorflow_inference(tf_saved_model_dir, input_data):
    """
    使用TensorFlow / TFLite进行模型推理
    """
    import tensorflow as tf
    pb_path = os.path.join(tf_saved_model_dir, "saved_model.pb")
    if os.path.exists(pb_path):
        model = tf.saved_model.load(tf_saved_model_dir)
        infer = model.signatures["serving_default"]
        tf_input = tf.constant(input_data, dtype=tf.float32)
        res = infer(tf_input) if "input" not in infer.structured_input_signature[1] else infer(input=tf_input)
        out_key = list(res.keys())[0]
        return res[out_key].numpy()

    tflite_files = [f for f in os.listdir(tf_saved_model_dir) if f.endswith(".tflite")]
    if tflite_files:
        f32_files = [f for f in tflite_files if "float32" in f]
        selected_file = f32_files[0] if f32_files else tflite_files[0]
        tflite_path = os.path.join(tf_saved_model_dir, selected_file)
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        interpreter.set_tensor(input_details[0]['index'], input_data.astype(np.float32))
        interpreter.invoke()
        return interpreter.get_tensor(output_details[0]['index'])

    raise FileNotFoundError(f"No SavedModel (.pb) or TFLite (.tflite) found in {tf_saved_model_dir}")

def main():
    # 定义路径
    pytorch_model_path = "custom_pytorch_model.pth"
    onnx_model_path = "custom_model.onnx"
    modified_onnx_path = "modified_model.onnx"
    tf_saved_model_dir = "tf_saved_model"
    
    # 步骤1：创建并保存PyTorch模型
    model = create_and_save_pytorch_model(pytorch_model_path)
    
    # 步骤2：将PyTorch模型转换为ONNX格式，处理自定义激活函数
    export_pytorch_to_onnx(model, onnx_model_path)
    
    # 步骤3：验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 步骤4：修改ONNX模型，替换不支持的CustomActivation为Sin
    if os.path.exists(onnx_model_path):
        modified_onnx_path = modify_onnx_model_for_custom_ops(onnx_model_path, modified_onnx_path)
    else:
        print(f"原始ONNX模型 {onnx_model_path} 不存在，无法修改。")
        return
    
    # 步骤5：验证修改后的ONNX模型
    verify_onnx_model(modified_onnx_path)
    
    # 步骤6：准备推理输入数据
    input_data = np.random.rand(1, 32).astype(np.float32)
    
    # 步骤7：使用ONNX Runtime进行推理
    onnx_output = run_onnx_inference(modified_onnx_path, input_data)
    print(f"ONNX模型推理输出:\n{onnx_output}")
    
    # 步骤8：将ONNX模型转换为TensorFlow的SavedModel格式
    convert_onnx_to_tensorflow(modified_onnx_path, tf_saved_model_dir)
    
    # 步骤9：使用TensorFlow进行推理
    if os.path.exists(tf_saved_model_dir):
        tf_output = run_tensorflow_inference(tf_saved_model_dir, input_data)
        print(f"TensorFlow SavedModel推理输出:\n{tf_output}")
    else:
        print(f"TensorFlow SavedModel目录 {tf_saved_model_dir} 不存在，无法进行推理。")
        return
    
    # 步骤10：对比ONNX与TensorFlow模型的推理结果
    difference = np.abs(onnx_output - tf_output)
    print(f"ONNX与TensorFlow模型输出差异:\n{difference}")

if __name__ == "__main__":
    main()
# 3.2.3 转换时的精度损失问题
