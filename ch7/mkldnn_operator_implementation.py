# 7.2.2 MKLDNN中的高效算子实现
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.mkldnn as mkldnn_utils
import time

# 检查是否支持MKLDNN
if torch.backends.mkldnn.is_available():
    print("MKLDNN is available!")
else:
    raise RuntimeError("MKLDNN is not available. This code requires Intel CPU with MKLDNN support.")

# 定义一个简单的卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 定义卷积层，输入通道数为1，输出通道数为32，卷积核大小为3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        # 定义最大池化层，池化窗口大小为2x2，步幅为2
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 定义全连接层，输入大小为32*14*14，输出大小为10
        self.fc1 = nn.Linear(32 * 14 * 14, 10)

    def forward(self, x):
        # 卷积操作
        x = self.conv1(x)
        # 激活函数
        x = F.relu(x)
        # 池化操作
        x = self.pool1(x)
        # 转换为稠密张量后展平（MKLDNN张量不支持view）
        x = x.to_dense()
        x = x.view(x.size(0), -1)
        # 全连接层
        x = self.fc1(x)
        return x

# 初始化模型
model = SimpleCNN()

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 生成随机输入数据（模拟一个批次的数据）
batch_size = 64
input_data = torch.randn(batch_size, 1, 28, 28)  # 输入数据大小为[64, 1, 28, 28]
target_labels = torch.randint(0, 10, (batch_size,))  # 目标标签大小为[64]
target_labels = target_labels.to(torch.long)  # 目标标签需要是长整型

# 训练过程（常规FP32模型，MKLDNN融合模型仅支持推理，不支持反向传播）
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

# 测试MKLDNN加速效果（推理阶段）
import time

# 推理函数
def infer(model, input_data):
    with torch.no_grad():
        outputs = model(input_data)
    return outputs

# 禁用MKLDNN加速
model_no_mkldnn = SimpleCNN().eval()
input_data_no_mkldnn = torch.randn(batch_size, 1, 28, 28)

start_time = time.time()
infer(model_no_mkldnn, input_data_no_mkldnn)
no_mkldnn_time = time.time() - start_time

# 启用MKLDNN加速（torch.utils.mkldnn.to_mkldnn 将模型转换为MKLDNN融合推理模型）
model_mkldnn = mkldnn_utils.to_mkldnn(SimpleCNN().eval())
input_data_mkldnn = torch.randn(batch_size, 1, 28, 28).to_mkldnn()

start_time = time.time()
infer(model_mkldnn, input_data_mkldnn)
mkldnn_time = time.time() - start_time

# 输出结果
print(f"禁用MKLDNN时的推理时间: {no_mkldnn_time:.4f}秒")
print(f"启用MKLDNN时的推理时间: {mkldnn_time:.4f}秒")
print(f"MKLDNN加速比: {no_mkldnn_time / mkldnn_time:.2f}x")
