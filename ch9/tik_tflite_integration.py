# 9.1.1 TIK算子库与TensorFlow Lite的集成
import tensorflow as tf
import numpy as np
import tik  # 假设TIK库已安装并与特定硬件绑定

# 1. 定义模型并保存为TensorFlow Lite格式
def create_and_save_tflite_model():
    # 创建一个简单的卷积神经网络
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    
    # 编译模型
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # 保存为TensorFlow Lite格式
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open('model.tflite', 'wb') as f:
        f.write(tflite_model)
    print("模型已保存为 TensorFlow Lite 格式")

# 2. 使用TIK优化推理过程
def run_tflite_with_tik():
    # 加载TensorFlow Lite模型
    interpreter = tf.lite.Interpreter(model_path='model.tflite')
    interpreter.allocate_tensors()
    
    # 获取输入和输出张量
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 生成模拟输入数据
    input_data = np.random.rand(1, 32, 32, 3).astype(np.float32)
    
    # 使用TIK库加速特定算子
    tik_env = tik.Tik()  # 初始化TIK环境
    tik_env.enable_acceleration()  # 启用TIK硬件加速
    
    # 设置输入数据
    input_index = input_details[0]['index']
    interpreter.set_tensor(input_index, input_data)
    
    # 推理并启用TIK优化
    print("开始推理...")
    tik_env.start_optimization()  # 启动TIK优化
    interpreter.invoke()
    tik_env.stop_optimization()  # 停止TIK优化
    print("推理完成")
    
    # 获取推理结果
    output_index = output_details[0]['index']
    output_data = interpreter.get_tensor(output_index)
    print("推理输出：", output_data)

# 主程序执行
if __name__ == "__main__":
    create_and_save_tflite_model()  # 创建并保存模型
    run_tflite_with_tik()  # 加载并运行优化后的模型
