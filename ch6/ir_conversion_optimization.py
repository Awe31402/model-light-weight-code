# 6.6.2 IR转换与优化策略
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import (
                       convert_variables_to_constants_v2)
import onnx
from onnx import optimizer
import numpy as np

# 1. 定义并保存一个简单的TensorFlow模型
def create_tf_model():
    # 创建一个简单的网络
    model=tf.keras.Sequential([
        tf.keras.layers.Dense(64,activation='relu',input_shape=(128,)),
        tf.keras.layers.Dense(32,activation='relu'),
        tf.keras.layers.Dense(10,activation='softmax')
    ])
    
    # 保存模型
    model.save("ir_model.h5")
    print("TensorFlow模型已保存")

# 2. 转换TensorFlow模型到静态计算图
def convert_to_static_graph():
    # 加载Keras模型
    model=tf.keras.models.load_model("ir_model.h5")
    
    # 转换为静态计算图
    concrete_func=tf.function(lambda x: model(x))
    concrete_func=concrete_func.get_concrete_function(tf.TensorSpec(
                                model.input_shape,model.inputs[0].dtype))
    frozen_func=convert_variables_to_constants_v2(concrete_func)
    print("静态计算图转换完成")
    return frozen_func.graph

# 3. 将模型转换为ONNX格式并优化
def convert_and_optimize_onnx():
    # 使用tf2onnx转换模型
    import tf2onnx
    tf2onnx.convert.from_keras("ir_model.h5",output_path="ir_model.onnx")
    print("模型已转换为ONNX格式")
    
    # 加载ONNX模型
    model=onnx.load("ir_model.onnx")
    
    # 应用优化策略
    passes=["fuse_bn_into_conv","eliminate_deadend",
                "eliminate_nop_transpose"]
    optimized_model=optimizer.optimize(model,passes)
    onnx.save(optimized_model,"optimized_ir_model.onnx")
    print("ONNX模型优化完成")
    return optimized_model

# 4. 验证优化后的模型
def test_optimized_model():
    import onnxruntime as ort
    
    # 加载优化后的ONNX模型
    session=ort.InferenceSession("optimized_ir_model.onnx")
    
    # 模拟输入数据
    input_name=session.get_inputs()[0].name
    input_data=np.random.rand(1,128).astype(np.float32)
    
    # 推理
    outputs=session.run(None,{input_name: input_data})
    print("优化模型推理结果：",outputs[0])

# 主程序执行
if __name__ == "__main__":
    create_tf_model()  # 创建并保存模型
    convert_to_static_graph()  # 转换为静态计算图
    convert_and_optimize_onnx()  # 转换并优化ONNX模型
    test_optimized_model()  # 测试优化后的模型
