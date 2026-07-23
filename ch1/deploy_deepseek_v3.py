# deploy_deepseek_v3.py
# 使用FastAPI框架部署Deepseek-V3模型服务

from fastapi import FastAPI, File, UploadFile, HTTPException
import uvicorn
import tensorflow as tf
import numpy as np
import os
import json
import logging

app = FastAPI()

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

# 加载Deepseek-V3模型
MODEL_PATH = os.getenv('MODEL_PATH', '/models/deepseek_v3')
NUM_EXPERTS = int(os.getenv('NUM_EXPERTS', '64'))

try:
    model = tf.saved_model.load(MODEL_PATH)
    logging.info("Deepseek-V3模型加载成功")
except Exception as e:
    logging.error(f"模型加载失败: {e}")
    raise e

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    处理预测请求的API端点
    """
    if not file:
        logging.warning("未接收到文件")
        raise HTTPException(status_code=400, detail="未接收到文件")
    
    try:
        contents = await file.read()
        image = preprocess_image(contents)
        preds = model(image)
        results = decode_predictions(preds)
        logging.info(f"预测成功: {results}")
        return {"predictions": results}
    except Exception as e:
        logging.error(f"预测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def preprocess_image(image_data):
    """
    对输入的图像数据进行预处理
    """
    image = tf.image.decode_image(image_data, channels=3)
    image = tf.image.resize(image, (224, 224))
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, axis=0)
    return image

def decode_predictions(preds, top=5):
    """
    解码模型的预测结果
    """
    decoded = tf.nn.softmax(preds, axis=-1)
    top_values, top_indices = tf.math.top_k(decoded, k=top)
    predictions = []
    for values, indices in zip(top_values.numpy(), top_indices.numpy()):
        for value, index in zip(values, indices):
            predictions.append({
                "class_id": str(index),
                "class_name": f"Class_{index}",
                "score": float(value)
            })
    return predictions

@app.get("/health")
def health_check():
    """
    健康检查端点
    """
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)




# requirements.txt
# Python依赖库列表

# fastapi
# uvicorn
# tensorflow==2.12.0
# numpy
# 1.4.2 云计算与边缘计算
