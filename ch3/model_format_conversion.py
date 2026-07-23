# model_format_conversion.py
# 使用TensorFlow创建模型，保存为SavedModel，转换为ONNX，并使用ONNX Runtime进行推理

import tensorflow as tf
import numpy as np
import os
import subprocess
import onnx
import onnxruntime as ort
import time

# 定义一个简单的TensorFlow模型
class SimpleTFModel(tf.Module):
    def __init__(self):
        super(SimpleTFModel, self).__init__()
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

def convert_savedmodel_to_onnx(saved_model_dir, onnx_model_path):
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
    model = onnx.load(onnx_model_path)
    onnx.checker.check_model(model)
    print("ONNX模型结构验证通过。")

def run_tf_model_inference(saved_model_dir, input_data):
    """
    使用TensorFlow模型进行推理
    """
    model = tf.saved_model.load(saved_model_dir)
    infer = model.signatures["serving_default"]
    result = infer(tf.constant(input_data))
    # Dynamically get the first output key (name varies across TF versions)
    output_key = list(result.keys())[0]
    tf_output = result[output_key]
    return tf_output.numpy()

def run_onnx_model_inference(onnx_model_path, input_data):
    """
    使用ONNX Runtime进行模型推理
    """
    session = ort.InferenceSession(onnx_model_path)
    input_name = session.get_inputs()[0].name
    start_time = time.time()
    onnx_output = session.run(None, {input_name: input_data})[0]
    end_time = time.time()
    inference_time = end_time - start_time
    return onnx_output, inference_time

def main():
    # 定义保存路径
    saved_model_dir = "saved_model"
    onnx_model_path = "model.onnx"
    
    # 创建并保存TensorFlow模型
    create_and_save_tf_model(saved_model_dir)
    
    # 转换为ONNX格式
    convert_savedmodel_to_onnx(saved_model_dir, onnx_model_path)
    
    # 验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 准备测试数据
    input_data = np.random.rand(1, 32).astype(np.float32)
    
    # TensorFlow模型推理
    tf_output = run_tf_model_inference(saved_model_dir, input_data)
    print(f"TensorFlow模型推理输出:\n{tf_output}")
    
    # ONNX模型推理
    onnx_output, inference_time = run_onnx_model_inference(onnx_model_path, input_data)
    print(f"ONNX模型推理输出:\n{onnx_output}")
    print(f"ONNX模型推理时间: {inference_time:.6f} 秒")
    
    # 对比输出结果
    difference = np.abs(tf_output - onnx_output)
    print(f"TensorFlow与ONNX模型输出差异:\n{difference}")

if __name__ == "__main__":
    main()
# 3.1.2 格式转换实现
