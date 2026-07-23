# tensorflow_lite_edge_optimization.py
# 使用TensorFlow Lite进行边缘模型优化与转换的示例

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
import os

# 定义一个简单的卷积神经网络模型
def create_model(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential()
    model.add(layers.Conv2D(32, kernel_size=(3, 3),
                            activation='relu',
                            input_shape=input_shape))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model

# 加载并预处理MNIST数据集
def load_preprocess_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    # 归一化到0-1范围
    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.
    # 添加通道维度
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    # one-hot编码
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    return (x_train, y_train), (x_test, y_test)

# 训练并保存TensorFlow模型
def train_save_model(model_path):
    (x_train, y_train), (x_test, y_test) = load_preprocess_data()
    model = create_model()
    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    model.fit(x_train, y_train,
              batch_size=128,
              epochs=5,
              verbose=1,
              validation_data=(x_test, y_test))
    # 评估模型
    score = model.evaluate(x_test, y_test, verbose=0)
    print(f"原始模型在测试集上的准确率: {score[1]*100:.2f}%")
    # 保存模型
    model.save(model_path)
    print(f"模型已保存到 {model_path}")
    return model

# 应用模型量化并转换为TFLite格式
def convert_to_tflite(model_path, tflite_model_path):
    # 加载已保存的模型
    model = keras.models.load_model(model_path)
    # 创建TFLite转换器
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # 应用全量化
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # 为量化提供代表性数据集
    def representative_dataset():
        for _ in range(100):
            data = np.random.rand(1, 28, 28, 1).astype(np.float32)
            yield [data]
    converter.representative_dataset = representative_dataset
    # 设置量化策略
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    # 转换模型
    tflite_quant_model = converter.convert()
    
    # 保存TFLite模型
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_quant_model)
    print(f"TFLite量化模型已保存到 {tflite_model_path}")

# 加载TFLite模型并进行推理
def run_tflite_inference(tflite_model_path, input_data):
    # 加载TFLite模型
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()
    
    # 获取输入和输出张量的信息
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 预处理输入数据
    input_scale, input_zero_point = input_details[0]['quantization']
    output_scale, output_zero_point = output_details[0]['quantization']
    
    input_data = input_data / input_scale + input_zero_point
    input_data = input_data.astype(np.int8)
    
    # 设置输入张量
    interpreter.set_tensor(input_details[0]['index'], input_data)
    # 执行推理
    interpreter.invoke()
    # 获取输出张量
    output_data = interpreter.get_tensor(output_details[0]['index'])
    # 反量化输出数据
    output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale
    return output_data

# 比较原始模型与TFLite模型的推理结果
def compare_models(original_model, tflite_model_path, test_samples=10):
    (x_train, y_train), (x_test, y_test) = load_preprocess_data()
    for i in range(test_samples):
        input_data = x_test[i:i+1]
        # 原始模型推理
        original_pred = original_model.predict(input_data)
        # TFLite模型推理
        tflite_pred = run_tflite_inference(tflite_model_path, input_data)
        # 打印结果
        print(f"样本 {i+1}:")
        print(f"原始模型预测: {np.argmax(original_pred)}")
        print(f"TFLite量化模型预测: {np.argmax(tflite_pred)}")
        print(f"预测差异: {np.abs(original_pred - tflite_pred)}\n")

def main():
    # 定义模型保存路径
    model_path = "mnist_model.h5"
    tflite_model_path = "mnist_model_quant.tflite"
    
    # 步骤1：训练并保存TensorFlow模型
    original_model = train_save_model(model_path)
    
    # 步骤2：将模型转换为TFLite格式并应用量化优化
    convert_to_tflite(model_path, tflite_model_path)
    
    # 步骤3：比较原始模型与TFLite量化模型的推理结果
    compare_models(original_model, tflite_model_path, test_samples=5)

if __name__ == "__main__":
    main()
