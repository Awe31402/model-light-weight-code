# dynamic_batch_inference_server.py
# 使用FastAPI和PyTorch实现支持动态批处理的文本分类推理服务器

import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import io
import time
import uvicorn
import os

app = FastAPI()

# 定义文本分类模型，使用简单的全连接网络示例
class TextClassifier(nn.Module):
    def __init__(self, vocab_size=10000, embed_dim=128, num_classes=10):
        super(TextClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc1 = nn.Linear(embed_dim, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        # x: [batch_size, sequence_length]
        x = self.embedding(x)  # [batch_size, sequence_length, embed_dim]
        x = torch.mean(x, dim=1)  # [batch_size, embed_dim]
        x = self.relu(self.fc1(x))  # [batch_size, 256]
        x = self.fc2(x)  # [batch_size, num_classes]
        return x

# 加载模型
model = TextClassifier()
model_path = 'text_classifier.pth'
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    print("模型加载成功")
else:
    # 如果模型不存在，进行随机初始化并保存
    torch.save(model.state_dict(), model_path)
    print("模型初始化并保存")

model.eval()

# 定义文本预处理（示例为简单的词汇编码）
def preprocess_text(text):
    # 简单的词汇编码示例
    vocab = {f"word{i}": i for i in range(1, 10001)}
    tokens = text.lower().split()
    encoded = [vocab.get(token, 0) for token in tokens]
    # 截断或填充到固定长度
    max_length = 50
    if len(encoded) < max_length:
        encoded += [0] * (max_length - len(encoded))
    else:
        encoded = encoded[:max_length]
    return torch.tensor(encoded, dtype=torch.long)

# 推理队列和锁
batch_queue = []
batch_lock = asyncio.Lock()
batch_event = asyncio.Event()

# 预测结果存储
results = {}

# 批处理参数
MAX_BATCH_SIZE = 32  # 最大批次大小
MAX_WAIT_TIME = 0.05  # 最大等待时间，单位秒

async def batch_inference():
    while True:
        await batch_event.wait()
        async with batch_lock:
            if not batch_queue:
                batch_event.clear()
                continue
            # 取出当前批次
            current_batch = batch_queue.copy()
            batch_queue.clear()
            batch_event.clear()
        # 准备输入数据
        inputs = torch.stack([item['input'] for item in current_batch])
        # 执行推理
        with torch.no_grad():
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
        # 存储结果
        for i, item in enumerate(current_batch):
            results[item['id']] = predicted[i].item()

@app.on_event("startup")
async def startup_event():
    # 启动批处理任务
    asyncio.create_task(batch_inference())

from fastapi import FastAPI, File, UploadFile, HTTPException, Body

@app.post("/predict")
async def predict(texts: List[str] = Body(...)):
    if not texts:
        raise HTTPException(status_code=400, detail="未接收到文本数据")
    batch_id = time.time()
    inputs = []
    for text in texts:
        encoded = preprocess_text(text)
        inputs.append(encoded)
    async with batch_lock:
        for input_tensor in inputs:
            batch_queue.append({'id': batch_id, 'input': input_tensor})
        if len(batch_queue) >= MAX_BATCH_SIZE:
            batch_event.set()
        else:
            # 设置延时触发
            asyncio.get_running_loop().call_later(MAX_WAIT_TIME, batch_event.set)
    # 等待结果
    while batch_id not in results:
        await asyncio.sleep(0.005)
    preds = results.pop(batch_id)
    return {"predictions": preds}

if __name__ == "__main__":
    # 启动服务器
    uvicorn.run(app, host="0.0.0.0", port=8000)
# 2.4.3 评估工具与基准测试
