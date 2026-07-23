# cloud_server.py
# 这是在云计算环境中部署大模型的示例代码，使用Flask搭建API服务

from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import json

app = Flask(__name__)

# 加载预训练的大模型
model = tf.keras.applications.MobileNetV2(weights='imagenet')

def preprocess_image(image_data):
    """
    对输入的图像数据进行预处理
    """
    image = tf.image.decode_image(image_data, channels=3)
    image = tf.image.resize(image, (224, 224))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    image = tf.expand_dims(image, axis=0)
    return image

def decode_predictions(preds, top=5):
    """
    解码模型的预测结果
    """
    raw = tf.keras.applications.mobilenet_v2.decode_predictions(preds.numpy() if hasattr(preds, 'numpy') else preds, top=top)[0]
    return [[str(c), str(label), float(p)] for c, label, p in raw]

@app.route('/predict', methods=['POST'])
def predict():
    """
    处理预测请求的API端点
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    try:
        img = preprocess_image(file.read())
        preds = model(img)
        results = decode_predictions(preds)
        return jsonify({'predictions': results})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # 启动Flask服务器，监听所有可用的IP地址，端口号为5000
    app.run(host='0.0.0.0', port=5000)




import os
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# 加载TensorFlow Lite模型
model_path = os.path.join(os.path.dirname(__file__), 'mobilenet_v2.tflite') if not os.path.exists('mobilenet_v2.tflite') else 'mobilenet_v2.tflite'
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# 获取输入和输出张量的信息
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def preprocess_image(input_data_or_path):
    """
    对输入的图像数据或图像路径进行预处理
    """
    if isinstance(input_data_or_path, (str, os.PathLike)):
        image = Image.open(input_data_or_path).convert('RGB')
        image = image.resize((224, 224))
        image_array = np.array(image)
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
        image_array = np.expand_dims(image_array, axis=0).astype(np.float32)
        return image_array
    else:
        image = tf.image.decode_image(input_data_or_path, channels=3)
        image = tf.image.resize(image, (224, 224))
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        image = tf.expand_dims(image, axis=0)
        return image

def decode_predictions(preds, top=5):
    """
    解码模型的预测结果，返回Top-5的预测类别
    """
    raw = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=top)[0]
    return [[str(c), str(label), float(p)] for c, label, p in raw]

def predict(image_path):
    """
    执行模型推理并返回预测结果
    """
    input_data = preprocess_image(image_path)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    results = decode_predictions(output_data)
    return results

if __name__ == '__main__':
    # 示例图像路径
    image_path = os.path.join(os.path.dirname(__file__), 'example.jpg') if not os.path.exists('example.jpg') else 'example.jpg'
    # 执行预测
    predictions = predict(image_path)
    # 输出预测结果
    print(json.dumps({'predictions': predictions}, ensure_ascii=False, indent=2))
# 1.4.4 大模型运行与维护
