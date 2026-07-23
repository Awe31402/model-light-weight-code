# tensorflow_to_pytorch_conversion.py
# 从TensorFlow模型转换为PyTorch模型的实现示例

# NOTE: onnx2pytorch must be imported before tensorflow to avoid protobuf segfault
import onnx
import onnxruntime as ort
from onnx2pytorch import ConvertModel
import tensorflow as tf
import torch
import torch.nn as nn
import numpy as np
import os
import subprocess

# 定义一个简单的TensorFlow模型
class SimpleTFModel(tf.Module):
    def __init__(self):
        super(SimpleTFModel, self).__init__()
        # 定义两个全连接层
        self.dense1 = tf.keras.layers.Dense(64, activation='relu')
        self.dense2 = tf.keras.layers.Dense(10, activation='softmax')

    @tf.function(input_signature=[tf.TensorSpec([None, 32], tf.float32)])
    def __call__(self, x):
        x = self.dense1(x)
        return self.dense2(x)

def create_and_save_tf_model(saved_model_dir):
    """
    创建并保存TensorFlow模型为SavedModel格式
    """
    if not os.path.exists(saved_model_dir):
        os.makedirs(saved_model_dir)
    model = SimpleTFModel()
    # 创建一个随机输入，触发模型的构建
    dummy_input = tf.random.uniform([1, 32])
    model(dummy_input)
    # 保存模型
    tf.saved_model.save(model, saved_model_dir)
    print(f"TensorFlow模型已保存到 {saved_model_dir}")

def convert_tf_to_onnx(saved_model_dir, onnx_model_path):
    """
    使用tf2onnx将SavedModel转换为ONNX格式
    """
    # 安装tf2onnx工具
    subprocess.run(["pip", "install", "tf2onnx"], check=True)
    # 执行转换命令
    command = [
        "python", "-m", "tf2onnx.convert",
        "--saved-model", saved_model_dir,
        "--output", onnx_model_path
    ]
    subprocess.run(command, check=True)
    print(f"模型已转换为ONNX格式，保存在 {onnx_model_path}")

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

def convert_onnx_to_pytorch(onnx_model_path):
    """
    使用onnx2pytorch将ONNX模型转换为PyTorch模型
    """
    # 安装onnx2pytorch工具
    subprocess.run(["pip", "install", "onnx2pytorch"], check=True)
    # 加载ONNX模型
    onnx_model = onnx.load(onnx_model_path)
    # 转换为PyTorch模型
    pytorch_model = ConvertModel(onnx_model)
    print("ONNX模型已转换为PyTorch模型。")
    return pytorch_model

def run_tf_inference(saved_model_dir, input_data):
    """
    使用TensorFlow模型进行推理
    """
    model = tf.saved_model.load(saved_model_dir)
    infer = model.signatures["serving_default"]
    result = infer(tf.constant(input_data))
    output_key = list(result.keys())[0]
    tf_output = result[output_key]
    return tf_output.numpy()

def run_pytorch_inference(pytorch_model, input_data):
    """
    使用PyTorch模型进行推理
    """
    pytorch_model.eval()
    with torch.no_grad():
        input_tensor = torch.from_numpy(input_data).float()
        pytorch_output = pytorch_model(input_tensor)
    return pytorch_output.numpy()

def main():
    # 定义路径
    saved_model_dir = "saved_model_tf"
    onnx_model_path = "model.onnx"
    
    # 步骤1：创建并保存TensorFlow模型
    create_and_save_tf_model(saved_model_dir)
    
    # 步骤2：将TensorFlow模型转换为ONNX格式
    convert_tf_to_onnx(saved_model_dir, onnx_model_path)
    
    # 步骤3：验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 步骤4：将ONNX模型转换为PyTorch模型
    pytorch_model = convert_onnx_to_pytorch(onnx_model_path)
    
    # 步骤5：准备推理输入数据
    input_data = np.random.rand(1, 32).astype(np.float32)
    
    # 步骤6：使用TensorFlow模型进行推理
    tf_output = run_tf_inference(saved_model_dir, input_data)
    print(f"TensorFlow模型推理输出:\n{tf_output}")
    
    # 步骤7：使用PyTorch模型进行推理
    pytorch_output = run_pytorch_inference(pytorch_model, input_data)
    print(f"PyTorch模型推理输出:\n{pytorch_output}")
    
    # 步骤8：对比TensorFlow与PyTorch模型的推理结果
    difference = np.abs(tf_output - pytorch_output)
    print(f"TensorFlow与PyTorch模型输出差异:\n{difference}")

if __name__ == "__main__":
    main()
# 3.2.2 ONNX与TensorFlow、PyTorch的兼容性
