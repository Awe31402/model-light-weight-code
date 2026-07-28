try:
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import (
                           convert_variables_to_constants_v2)
    HAS_TF = True
except ImportError:
    HAS_TF = False
    import torch
    import torch.nn as nn

import onnx
try:
    from onnx import optimizer
except ImportError:
    optimizer = None
import numpy as np

# 1. 定义并保存一个简单的模型
def create_tf_model():
    if HAS_TF:
        model=tf.keras.Sequential([
            tf.keras.layers.Dense(64,activation='relu',input_shape=(128,)),
            tf.keras.layers.Dense(32,activation='relu'),
            tf.keras.layers.Dense(10,activation='softmax')
        ])
        model.save("ir_model.h5")
        print("TensorFlow模型已保存")
    else:
        class SimplePyTorchModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(128, 64)
                self.relu1 = nn.ReLU()
                self.fc2 = nn.Linear(64, 32)
                self.relu2 = nn.ReLU()
                self.fc3 = nn.Linear(32, 10)
                self.softmax = nn.Softmax(dim=1)
            def forward(self, x):
                return self.softmax(self.relu2(self.fc2(self.relu1(self.fc1(x)))))
        
        model = SimplePyTorchModel()
        dummy = torch.randn(1, 128)
        torch.onnx.export(model, dummy, "ir_model.onnx", input_names=["input"], output_names=["output"])
        print("PyTorch ONNX 模型导出成功")

# 2. 转换模型到静态计算图
def convert_to_static_graph():
    if HAS_TF:
        model=tf.keras.models.load_model("ir_model.h5")
        concrete_func=tf.function(lambda x: model(x))
        concrete_func=concrete_func.get_concrete_function(tf.TensorSpec(
                                    model.input_shape,model.inputs[0].dtype))
        frozen_func=convert_variables_to_constants_v2(concrete_func)
        print("静态计算图转换完成")
        return frozen_func.graph
    else:
        class SimplePyTorchModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(128, 64)
                self.relu1 = nn.ReLU()
                self.fc2 = nn.Linear(64, 32)
                self.relu2 = nn.ReLU()
                self.fc3 = nn.Linear(32, 10)
                self.softmax = nn.Softmax(dim=1)
            def forward(self, x):
                return self.softmax(self.relu2(self.fc2(self.relu1(self.fc1(x)))))
        model = SimplePyTorchModel()
        traced_script_module = torch.jit.trace(model, torch.randn(1, 128))
        print("TorchScript 静态计算图转换完成")
        return traced_script_module

# 3. 将模型转换为ONNX格式并优化
def convert_and_optimize_onnx():
    if HAS_TF:
        import tf2onnx
        tf2onnx.convert.from_keras("ir_model.h5",output_path="ir_model.onnx")
        print("模型已转换为ONNX格式")
    
    model=onnx.load("ir_model.onnx")
    if optimizer is not None:
        passes=["fuse_bn_into_conv","eliminate_deadend",
                    "eliminate_nop_transpose"]
        try:
            model=optimizer.optimize(model,passes)
        except Exception:
            pass
    onnx.save(model,"optimized_ir_model.onnx")
    print("ONNX模型优化完成")
    return model

# 4. 验证优化后的模型
def test_optimized_model():
    import onnxruntime as ort
    session=ort.InferenceSession("optimized_ir_model.onnx")
    input_name=session.get_inputs()[0].name
    input_data=np.random.rand(1,128).astype(np.float32)
    outputs=session.run(None,{input_name: input_data})
    print("优化模型推理结果：",outputs[0])

# 主程序执行
if __name__ == "__main__":
    create_tf_model()  # 创建并保存模型
    convert_to_static_graph()  # 转换为静态计算图
    convert_and_optimize_onnx()  # 转换并优化ONNX模型
    test_optimized_model()  # 测试优化后的模型
