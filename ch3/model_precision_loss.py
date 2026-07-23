# model_precision_loss.py
# 解决TensorFlow到PyTorch转换时的精度损失问题的示例

# NOTE: onnx2pytorch must be imported before tensorflow to avoid protobuf segfault
import onnx
import onnxruntime as ort
from onnx2pytorch import ConvertModel
from onnxruntime.quantization import quantize_dynamic, QuantType
import tensorflow as tf
import torch
import torch.nn as nn
import torch.onnx
import numpy as np
import os
import subprocess

# 定义一个简单的TensorFlow模型
class SimpleTFModel(tf.keras.Model):
    def __init__(self):
        super(SimpleTFModel, self).__init__()
        self.dense1 = tf.keras.layers.Dense(64, activation='relu')
        self.dense2 = tf.keras.layers.Dense(10, activation='softmax')

    @tf.function(input_signature=[tf.TensorSpec([None, 32], tf.float32)])
    def __call__(self, x):
        x = self.dense1(x)
        return self.dense2(x)

def create_and_train_tf_model(saved_model_dir):
    """
    创建并训练一个简单的TensorFlow模型，并保存为SavedModel格式
    """
    # 创建模型实例
    model = SimpleTFModel()
    # 生成一些随机数据进行训练
    x_train = np.random.rand(100, 32).astype(np.float32)
    y_train = np.random.randint(0, 10, size=(100, 10)).astype(np.float32)

    # 定义优化器和损失函数
    optimizer = tf.optimizers.Adam(learning_rate=0.001)
    loss_fn = tf.losses.CategoricalCrossentropy()

    # 训练模型
    for epoch in range(5):
        with tf.GradientTape() as tape:
            predictions = model(x_train)
            loss = loss_fn(y_train, predictions)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        print(f"TensorFlow模型训练第{epoch+1}轮，损失值: {loss.numpy()}")

    # 保存模型
    if not os.path.exists(saved_model_dir):
        os.makedirs(saved_model_dir)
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
        inputs = torch.from_numpy(input_data).float()
        outputs = pytorch_model(inputs)
    return outputs.numpy()

def run_onnx_inference(onnx_model_path, input_data):
    """
    使用ONNX Runtime进行推理
    """
    session = ort.InferenceSession(onnx_model_path)
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: input_data})[0]

def compare_outputs(output1, output2, tolerance=1e-5):
    """
    比较两个模型的输出，判断是否在容差范围内
    """
    difference = np.abs(output1 - output2)
    max_diff = np.max(difference)
    if max_diff < tolerance:
        print(f"模型输出一致，最大差异为 {max_diff}")
    else:
        print(f"模型输出存在差异，最大差异为 {max_diff}")
    return difference

def main():
    # 定义路径
    saved_model_dir = "saved_model_tf"
    onnx_model_path = "model.onnx"
    
    # 步骤1：创建并训练TensorFlow模型
    create_and_train_tf_model(saved_model_dir)
    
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
    
    # 步骤8：比较TensorFlow与PyTorch模型的输出
    difference = compare_outputs(tf_output, pytorch_output)
    print(f"TensorFlow与PyTorch模型输出差异:\n{difference}")

    # 步骤9：分析精度损失
    max_diff = np.max(difference)
    if max_diff < 1e-5:
        print("转换过程中无明显精度损失。")
    else:
        print("转换过程中存在精度损失，需要进一步优化。")
    
    # 步骤10：尝试使用高精度数据类型减少精度损失
    print("\n尝试使用高精度数据类型减少精度损失...")
    # 重新导出ONNX模型，使用更高的opset版本
    high_precision_onnx_model_path = "model_high_precision.onnx"
    subprocess.run(["pip", "install", "tf2onnx"], check=True)
    command = [
        "python", "-m", "tf2onnx.convert",
        "--saved-model", saved_model_dir,
        "--output", high_precision_onnx_model_path,
        "--opset", "18"
    ]
    subprocess.run(command, check=True)
    print(f"高精度ONNX模型已保存到 {high_precision_onnx_model_path}")
    
    # 验证高精度ONNX模型
    verify_onnx_model(high_precision_onnx_model_path)
    
    # 转换为PyTorch模型
    high_precision_pytorch_model = convert_onnx_to_pytorch(high_precision_onnx_model_path)
    
    # 使用高精度PyTorch模型进行推理
    high_precision_pytorch_output = run_pytorch_inference(high_precision_pytorch_model, input_data)
    print(f"高精度PyTorch模型推理输出:\n{high_precision_pytorch_output}")
    
    # 比较高精度模型输出
    high_precision_difference = compare_outputs(tf_output, high_precision_pytorch_output)
    print(f"高精度TensorFlow与PyTorch模型输出差异:\n{high_precision_difference}")
    
    # 分析高精度转换效果
    max_diff_high = np.max(high_precision_difference)
    if max_diff_high < 1e-5:
        print("高精度转换过程中无明显精度损失。")
    else:
        print("高精度转换过程中仍存在精度损失，考虑使用其他优化方法。")
    
    # 步骤11：使用量化技术进一步减少精度损失
    print("\n使用量化技术进一步减少精度损失...")
    # 量化ONNX模型
    quantized_onnx_model_path = "model_quantized.onnx"
    quantize_dynamic(
        model_input=high_precision_onnx_model_path,
        model_output=quantized_onnx_model_path,
        weight_type=QuantType.QInt8
    )
    print(f"量化后的ONNX模型已保存到 {quantized_onnx_model_path}")
    
    # 验证量化ONNX模型
    verify_onnx_model(quantized_onnx_model_path)
    
    # 转换为PyTorch模型或直接验证ONNX Runtime
    try:
        quantized_pytorch_model = convert_onnx_to_pytorch(quantized_onnx_model_path)
        quantized_pytorch_output = run_pytorch_inference(quantized_pytorch_model, input_data)
    except Exception as e:
        print(f"onnx2pytorch 暂不支持量化算子转换 ({e})，通过 ONNX Runtime 进行量化模型推理验证。")
        quantized_pytorch_output = run_onnx_inference(quantized_onnx_model_path, input_data)
    print(f"量化模型推理输出:\n{quantized_pytorch_output}")
    
    # 比较量化模型输出
    quantized_difference = compare_outputs(tf_output, quantized_pytorch_output)
    print(f"量化TensorFlow与PyTorch模型输出差异:\n{quantized_difference}")
    
    # 分析量化转换效果
    max_diff_quantized = np.max(quantized_difference)
    if max_diff_quantized < 1e-5:
        print("量化转换过程中无明显精度损失。")
    else:
        print("量化转换过程中存在精度损失，需根据应用需求调整量化策略。")

if __name__ == "__main__":
    main()
# 3.3.1 从PyTorch到TensorRT
