# semantic_segmentation_benchmark.py
# 使用PyTorch的torch.utils.benchmark模块对语义分割模型进行性能评估与基准测试

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import torch.utils.benchmark as benchmark
from PIL import Image
import numpy as np
import time
import os

# 定义一个简单的语义分割模型
class SimpleSegmentationModel(nn.Module):
    def __init__(self, num_classes=21):
        super(SimpleSegmentationModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),  # 输入为RGB图像
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),       # 下采样一半
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),  # 上采样
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, num_classes, kernel_size=2, stride=2),  # 上采样到原始大小
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# 自定义数据集类
class SyntheticSegmentationDataset(Dataset):
    def __init__(self, num_samples=100, image_size=(256, 256), num_classes=21, transform=None):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform = transform
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 生成随机图像和标签
        image = np.random.randint(0, 256, (self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        label = np.random.randint(0, self.num_classes, (self.image_size[0], self.image_size[1]), dtype=np.uint8)
        
        image = Image.fromarray(image)
        label = Image.fromarray(label)
        
        if self.transform:
            image = self.transform(image)
            label = torch.from_numpy(np.array(label)).long()
        
        return image, label

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
])

# 创建数据集和数据加载器
dataset = SyntheticSegmentationDataset(num_samples=16, transform=transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

# 初始化模型、损失函数和优化器
model = SimpleSegmentationModel(num_classes=21)
model.eval()  # 设置为评估模式

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 定义评估函数
def evaluate_model(model, dataloader, device='cpu'):
    model.to(device)
    total_loss = 0.0
    total_correct = 0
    total_pixels = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            # 计算准确率
            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == labels).item()
            total_pixels += labels.numel()
    avg_loss = total_loss / len(dataloader)
    accuracy = (total_correct / total_pixels) * 100
    return avg_loss, accuracy

# 使用torch.utils.benchmark进行基准测试
def run_benchmark(model, dataloader, device='cpu'):
    timer = benchmark.Timer(
        stmt="evaluate_model(model, dataloader, device)",
        setup="",
        globals={"model": model, "dataloader": dataloader, "device": device, "evaluate_model": evaluate_model},
        num_threads=1
    )
    print(f"正在在设备 {device} 上运行基准测试...")
    result = timer.timeit(1)
    print(result)
    return result

# 主函数
def main():
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda')
    
    for device in devices:
        avg_loss, accuracy = evaluate_model(model, dataloader, device=device)
        print(f"\n在设备 {device} 上的初始性能:")
        print(f"平均损失: {avg_loss:.4f}, 准确率: {accuracy:.2f}%")
        
        # 运行基准测试
        benchmark_result = run_benchmark(model, dataloader, device=device)
        print(f"\n设备 {device} 的基准测试结果:")
        print(f"运行时间统计: {benchmark_result}")
    
    # 比较不同设备的性能
    if len(devices) > 1:
        timer_cpu = benchmark.Timer(
            stmt="evaluate_model(model, dataloader, 'cpu')",
            setup="",
            globals={"model": model, "dataloader": dataloader, "evaluate_model": evaluate_model},
            num_threads=1
        ).timeit(1)
        
        timer_gpu = benchmark.Timer(
            stmt="evaluate_model(model, dataloader, 'cuda')",
            setup="",
            globals={"model": model, "dataloader": dataloader, "evaluate_model": evaluate_model},
            num_threads=1
        ).timeit(1)
        
        print("\n--- CPU vs CUDA 性能对比 ---")
        print(f"CPU 执行时间:  {timer_cpu.mean * 1000:.2f} ms")
        print(f"CUDA 执行时间: {timer_gpu.mean * 1000:.2f} ms")
        print(f"GPU 加速比:    {timer_cpu.mean / timer_gpu.mean:.2f}x")
    
    # 输出最终评估结果
    print("\n评估与基准测试完成。")

if __name__ == "__main__":
    main()
