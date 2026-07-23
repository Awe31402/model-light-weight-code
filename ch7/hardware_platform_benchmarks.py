# 7.3.2 在不同硬件平台上的表现
import tensorflow as tf
import time
import numpy as np

# 定义一个简单的卷积神经网络
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    return model

# 加载MNIST数据集
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train[..., tf.newaxis] / 255.0
x_test = x_test[..., tf.newaxis] / 255.0

# 定义训练函数
def train_model(device_name):
    # 设置硬件设备
    with tf.device(device_name):
        # 创建模型
        model = create_model()
        # 编译模型
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        # 记录训练开始时间
        start_time = time.time()
        # 训练模型
        model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=0)
        # 记录训练结束时间
        end_time = time.time()
        # 返回训练时间
        return end_time - start_time

# 在CPU上训练模型
cpu_time = train_model('/CPU:0')
print(f"CPU训练时间: {cpu_time:.4f}秒")

# 在GPU上训练模型（如果可用）
if tf.config.list_physical_devices('GPU'):
    gpu_time = train_model('/GPU:0')
    print(f"GPU训练时间: {gpu_time:.4f}秒")
else:
    print("GPU不可用，跳过GPU测试。")

# 在TPU上训练模型（如果可用）
try:
    resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
    tf.config.experimental_connect_to_cluster(resolver)
    tf.tpu.experimental.initialize_tpu_system(resolver)
    tpu_strategy = tf.distribute.TPUStrategy(resolver)
    with tpu_strategy.scope():
        tpu_time = train_model('/TPU:0')
    print(f"TPU训练时间: {tpu_time:.4f}秒")
except ValueError:
    print("TPU不可用，跳过TPU测试。")

# 性能对比
if tf.config.list_physical_devices('GPU') and 'tpu_time' in locals():
    print(f"CPU vs GPU加速比: {cpu_time / gpu_time:.2f}x")
    print(f"CPU vs TPU加速比: {cpu_time / tpu_time:.2f}x")
elif tf.config.list_physical_devices('GPU'):
    print(f"CPU vs GPU加速比: {cpu_time / gpu_time:.2f}x")
elif 'tpu_time' in locals():
    print(f"CPU vs TPU加速比: {cpu_time / tpu_time:.2f}x")
