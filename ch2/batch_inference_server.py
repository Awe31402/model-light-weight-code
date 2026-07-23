# batch_inference_server.py
# 使用FastAPI和PyTorch实现支持批量推理的图像分类服务器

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

app = FastAPI()

# 定义模型，使用预训练的ResNet18
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        # 第一层卷积 + 激活 + 池化
        x = self.pool(torch.relu(self.conv1(x)))
        # 第二层卷积 + 激活 + 池化
        x = self.pool(torch.relu(self.conv2(x)))
        # 展平
        x = x.view(-1, 32 * 8 * 8)
        # 全连接层 + 激活
        x = torch.relu(self.fc1(x))
        # 输出层
        x = self.fc2(x)
        return x

import os

# 加载模型
model = SimpleCNN()
model_path = os.path.join(os.path.dirname(__file__), 'simple_cnn.pth') if not os.path.exists('simple_cnn.pth') else 'simple_cnn.pth'
if not os.path.exists(model_path):
    torch.save(model.state_dict(), model_path)
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

# 定义图像预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# 推理队列和锁
batch_queue = []
batch_lock = asyncio.Lock()
batch_event = asyncio.Event()

# 预测结果存储
results = {}

# 批处理参数
MAX_BATCH_SIZE = 16  # 最大批次大小
MAX_WAIT_TIME = 0.1   # 最大等待时间，单位秒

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
        images = torch.stack([item['image'] for item in current_batch])
        # 执行推理
        with torch.no_grad():
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
        # 存储结果
        for i, item in enumerate(current_batch):
            results[item['id']] = predicted[i].item()

@app.on_event("startup")
async def startup_event():
    # 启动批处理任务
    asyncio.create_task(batch_inference())

@app.post("/predict")
async def predict(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="未上传文件")
    batch_id = time.time()
    images = []
    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            image = transform(image)
            images.append(image)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"无法处理文件 {file.filename}: {str(e)}")
    async with batch_lock:
        for img in images:
            batch_queue.append({'id': batch_id, 'image': img})
        if len(batch_queue) >= MAX_BATCH_SIZE:
            batch_event.set()
        else:
            # 设置延时触发
            asyncio.get_running_loop().call_later(MAX_WAIT_TIME, batch_event.set)
    # 等待结果
    while batch_id not in results:
        await asyncio.sleep(0.01)
    preds = results.pop(batch_id)
    return {"predictions": preds}

if __name__ == "__main__":
    # 启动服务器
    uvicorn.run(app, host="0.0.0.0", port=8000)
# 2.4.2 延迟、吞吐量与精度之间的权衡
