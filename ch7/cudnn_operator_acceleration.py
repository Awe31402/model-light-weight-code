# 7.1.3 算子加速实战：cuDNN在深度学习中的应用
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

# 检查是否支持 cuDNN
if torch.cuda.is_available():
    device = torch.device("cuda")
    cudnn.benchmark = True  # 启用 cuDNN 的自动调优
else:
    raise RuntimeError("CUDA is not available. cuDNN requires a GPU.")

# 定义一个简单的卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 定义卷积层，输入通道数为 1，输出通道数为 32，卷积核大小为 3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        # 定义最大池化层，池化窗口大小为 2x2，步幅为 2
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 定义全连接层，输入大小为 32 * 14 * 14，输出大小为 10
        self.fc1 = nn.Linear(32 * 14 * 14, 10)

    def forward(self, x):
        # 卷积操作
        x = self.conv1(x)
        # 激活函数
        x = F.relu(x)
        # 池化操作
        x = self.pool1(x)
        # 展平操作
        x = x.view(x.size(0), -1)
        # 全连接层
        x = self.fc1(x)
        return x

# 初始化模型并将其移动到 GPU
model = SimpleCNN().to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 生成随机输入数据（模拟一个批次的数据）
batch_size = 64
input_data = torch.randn(batch_size, 1, 28, 28).to(device)  # 输入数据大小为 [64, 1, 28, 28]
target_labels = torch.randint(0, 10, (batch_size,)).to(device)  # 目标标签大小为 [64]

# 训练过程
def train(model, input_data, target_labels, criterion, optimizer):
    # 前向传播
    outputs = model(input_data)
    # 计算损失
    loss = criterion(outputs, target_labels)
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    # 更新参数
    optimizer.step()
    return loss.item()

# 运行训练过程
loss_value = train(model, input_data, target_labels, criterion, optimizer)
print(f"训练损失: {loss_value}")

# 测试 cuDNN 加速效果
import time

# 禁用 cuDNN 加速
cudnn.enabled = False
start_time = time.time()
train(model, input_data, target_labels, criterion, optimizer)
no_cudnn_time = time.time() - start_time

# 启用 cuDNN 加速
cudnn.enabled = True
start_time = time.time()
train(model, input_data, target_labels, criterion, optimizer)
cudnn_time = time.time() - start_time

# 输出结果
print(f"禁用 cuDNN 时的训练时间: {no_cudnn_time:.4f} 秒")
print(f"启用 cuDNN 时的训练时间: {cudnn_time:.4f} 秒")
print(f"cuDNN 加速比: {no_cudnn_time / cudnn_time:.2f}x")
