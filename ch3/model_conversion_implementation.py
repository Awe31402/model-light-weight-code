# model_conversion_implementation.py
# 从PyTorch模型转换为ONNX格式，再转换为TensorFlow的SavedModel格式，并进行推理验证

# NOTE: onnx must be imported before tensorflow to avoid protobuf segfault
# tensorflow is imported lazily inside verify_tensorflow_model() to avoid
# conflict with torch.export (dynamo ONNX exporter)
import torch
import torch.nn as nn
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import os
import subprocess

# 定义一个简单的PyTorch模型
class SimplePyTorchModel(nn.Module):
    def __init__(self, input_size=32, hidden_size=64, num_classes=10):
        super(SimplePyTorchModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def create_and_save_pytorch_model(model_path):
    """
    创建并保存PyTorch模型
    """
    model = SimplePyTorchModel()
    # 初始化模型参数
    torch.manual_seed(42)
    for param in model.parameters():
        nn.init.uniform_(param, -0.1, 0.1)
    # 保存模型
    torch.save(model.state_dict(), model_path)
    print(f"PyTorch模型已保存到 {model_path}")
    return model

def convert_pytorch_to_onnx(pytorch_model, onnx_model_path, input_size=32):
    """
    将PyTorch模型转换为ONNX格式
    """
    pytorch_model.eval()
    dummy_input = torch.randn(1, input_size)
    torch.onnx.export(
        pytorch_model, 
        dummy_input, 
        onnx_model_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names = ['input'],
        output_names = ['output'],
        dynamic_axes={'input' : {0 : 'batch_size'}, 'output' : {0 : 'batch_size'}}
    )
    print(f"模型已转换为ONNX格式，保存在 {onnx_model_path}")

def verify_onnx_model(onnx_model_path):
    """
    验证ONNX模型的结构和完整性
    """
    model = onnx.load(onnx_model_path)
    onnx.checker.check_model(model)
    print("ONNX模型结构验证通过。")

def run_onnx_model_inference(onnx_model_path, input_data):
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
    except (subprocess.CalledProcessError, FileNotFoundError):
        subprocess.run(["pip", "install", "onnx-tf"], check=True)
        command = [
            "onnx-tf", 
            "convert", 
            "-i", onnx_model_path, 
            "-o", tf_saved_model_dir
        ]
        subprocess.run(command, check=True)
    print(f"ONNX模型已转换为TensorFlow SavedModel格式，保存在 {tf_saved_model_dir}")

def verify_tensorflow_model(tf_saved_model_dir, input_data):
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
        # 优先使用 float32 版本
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
    pytorch_model_path = "simple_pytorch_model.pth"
    onnx_model_path = "simple_model.onnx"
    tf_saved_model_dir = "tf_saved_model"
    
    # 步骤1：创建并保存PyTorch模型
    pytorch_model = create_and_save_pytorch_model(pytorch_model_path)
    
    # 步骤2：将PyTorch模型转换为ONNX格式
    convert_pytorch_to_onnx(pytorch_model, onnx_model_path)
    
    # 步骤3：验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 步骤4：准备推理输入数据
    input_data = np.random.randn(1, 32).astype(np.float32)
    
    # 步骤5：使用ONNX Runtime进行推理
    onnx_output = run_onnx_model_inference(onnx_model_path, input_data)
    print(f"ONNX模型推理输出:\n{onnx_output}")
    
    # 步骤6：将ONNX模型转换为TensorFlow的SavedModel格式
    convert_onnx_to_tensorflow(onnx_model_path, tf_saved_model_dir)
    
    # 步骤7：使用TensorFlow进行推理
    tf_output = verify_tensorflow_model(tf_saved_model_dir, input_data)
    print(f"TensorFlow SavedModel推理输出:\n{tf_output}")
    
    # 步骤8：对比PyTorch、ONNX和TensorFlow的推理结果
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(torch.from_numpy(input_data))
    print(f"PyTorch模型推理输出:\n{pytorch_output.numpy()}")
    
    difference_onx = np.abs(pytorch_output.numpy() - onnx_output)
    difference_tf = np.abs(pytorch_output.numpy() - tf_output)
    print(f"PyTorch与ONNX模型输出差异:\n{difference_onx}")
    print(f"PyTorch与TensorFlow SavedModel模型输出差异:\n{difference_tf}")

if __name__ == "__main__":
    main()
# 3.1.3 模型的兼容性问题
