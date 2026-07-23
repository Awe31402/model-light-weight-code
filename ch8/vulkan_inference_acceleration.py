# 8.3.2 使用Vulkan进行推理加速
import tensorflow as tf
import numpy as np

# 加载MNIST数据集
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# 定义一个简单的卷积神经网络模型
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10)
])

# 编译模型
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# 训练模型（仅训练少量 epochs 以便快速示例）
model.fit(x_train.reshape(-1,28,28,1), y_train, epochs=1)

# 进行推理
test_images = x_test.reshape(-1,28,28,1)
predictions = model.predict(test_images)

# 打印前10个预测结果
print("Predictions for the first 10 test images:")
for i in range(10):
    predicted_class = np.argmax(predictions[i])
    print(f"Image {i}: Predicted class {predicted_class}, True class {y_test[i]}")



# 打印TensorFlow检测到的设备
print("Available devices:")
print(tf.config.list_physical_devices())
