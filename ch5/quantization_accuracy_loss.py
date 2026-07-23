# 5.1.3 量化带来的精度损失问题
import torch
import torch.nn as nn
import torch.quantization
import torchvision
import torchvision.transforms as transforms
import time

# 定义一个简单的卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.quant = torch.quantization.QuantStub()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.fc = nn.Linear(32 * 8 * 8, 10)
        self.dequant = torch.quantization.DeQuantStub()
    
    def forward(self, x):
        x = self.quant(x)
        x = self.conv1(x)
        x = self.relu1(x)
        x = nn.functional.max_pool2d(x, 2)
        x = self.conv2(x)
        x = self.relu2(x)
        x = nn.functional.max_pool2d(x, 2)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        x = self.dequant(x)
        return x

# 加载CIFAR-10数据集
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=100,
                                          shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=100,
                                         shuffle=False, num_workers=2)

# 初始化模型、损失函数与优化器
model_fp32 = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model_fp32.parameters(), lr=0.001)

# 训练模型
def train(model, loader, criterion, optimizer, epochs=1):
    model.train()
    for epoch in range(epochs):
        for inputs, targets in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

# 评估模型准确率
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    return correct / total

# 训练并评估FP32模型
train(model_fp32, trainloader, criterion, optimizer, epochs=1)
accuracy_fp32 = evaluate(model_fp32, testloader)
print(f"FP32模型准确率: {accuracy_fp32 * 100:.2f}%")

# 准备量化模型
model_fp32.eval()
model_fp32.fuse_model = torch.quantization.fuse_modules
model_fp32.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model_fp32, inplace=True)

# 校准量化参数
train(model_fp32, trainloader, criterion, optimizer, epochs=1)

# 转换为量化模型
model_int8 = torch.quantization.convert(model_fp32, inplace=False)
accuracy_int8 = evaluate(model_int8, testloader)
print(f"INT8量化模型准确率: {accuracy_int8 * 100:.2f}%")

# 测量推理时间
def measure_inference_time(model, loader, num_batches=10):
    model.eval()
    start_time = time.time()
    with torch.no_grad():
        for i, (inputs, _) in enumerate(loader):
            if i >= num_batches:
                break
            outputs = model(inputs)
    end_time = time.time()
    return end_time - start_time

time_fp32 = measure_inference_time(model_fp32, testloader)
time_int8 = measure_inference_time(model_int8, testloader)
print(f"FP32模型推理时间（10批次）: {time_fp32:.4f} 秒")
print(f"INT8量化模型推理时间（10批次）: {time_int8:.4f} 秒")
