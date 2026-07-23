# 5.1.2 量化算法与工具：TensorFlow Lite
import tensorflow as tf
import numpy as np
import os
import time

# 定义一个简单的卷积神经网络模型
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10)
    ])
    return model

# 创建并编译模型
model_fp32 = create_model()
model_fp32.compile(optimizer='adam',
                   loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                   metrics=['accuracy'])

# 生成随机训练数据
x_train = np.random.rand(100, 32, 32, 3).astype(np.float32)
y_train = np.random.randint(0, 10, size=(100,))

# 训练模型
model_fp32.fit(x_train, y_train, epochs=1, batch_size=10)

# 保存原始模型
model_fp32.save('model_fp32.h5')

# 使用TensorFlow Lite进行动态范围量化
converter = tf.lite.TFLiteConverter.from_keras_model(model_fp32)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# 保存量化后的TFLite模型
with open('model_int8.tflite', 'wb') as f:
    f.write(tflite_model)

# 比较模型大小
size_fp32 = os.path.getsize('model_fp32.h5') / 1e6  # MB
size_int8 = os.path.getsize('model_int8.tflite') / 1e6  # MB

# 准备TFLite解释器
interpreter = tf.lite.Interpreter(model_path='model_int8.tflite')
interpreter.allocate_tensors()

# 获取输入输出张量信息
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 生成随机输入数据
input_data = np.random.rand(1, 32, 32, 3).astype(np.float32)

# 推理函数
def run_inference(interpreter, input_data):
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    return output

# 测量推理时间
num_runs = 100

# 测量 FP32 原始模型推理时间
start_time = time.time()
for _ in range(num_runs):
    output_fp32 = model_fp32(input_data, training=False)
end_time = time.time()
time_fp32 = end_time - start_time

# 测量 INT8 TFLite 模型推理时间
start_time = time.time()
for _ in range(num_runs):
    output_int8 = run_inference(interpreter, input_data)
end_time = time.time()
time_int8 = end_time - start_time

# 输出结果
print(f"FP32模型大小: {size_fp32:.2f} MB")
print(f"INT8模型大小: {size_int8:.2f} MB")
print(f"FP32模型推理时间（{num_runs}次）: {time_fp32:.4f} 秒")
print(f"INT8模型推理时间（{num_runs}次）: {time_int8:.4f} 秒")
