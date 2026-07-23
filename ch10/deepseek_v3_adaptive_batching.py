# 10.2.3 自适应批处理与梯度累积技术
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 设置随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

# =============== 数据准备 ===============
num_samples = 200  # 样本数量
num_features = 10  # 特征维度

X = torch.randn(num_samples, num_features)
y = torch.randint(0, 2, (num_samples,))  # 二分类标签，0 或 1

# 简单划分训练、验证集
train_size = 160
valid_size = 40
X_train, X_valid = X[:train_size], X[train_size:]
y_train, y_valid = y[:train_size], y[train_size:]

# =============== 模型定义 ===============
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=16):
        super(SimpleClassifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # 输出二分类
        )
    
    def forward(self, x):
        return self.fc(x)

model = SimpleClassifier(num_features)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)




def adaptive_batch_train(model, X_train, y_train, initial_batch_size=64, max_epochs=3):
    current_batch_size = initial_batch_size
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)

    epoch_losses = []
    for epoch in range(max_epochs):
        # 创建 DataLoader
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=current_batch_size, shuffle=True
        )
        
        epoch_loss = 0.0
        for data, target in train_loader:
            try:
                # 前向
                outputs = model(data)
                loss = criterion(outputs, target)
                
                # 反向
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            except RuntimeError as e:
                # 如果触发显存不足等错误，就减小 batch size 并重试
                if "out of memory" in str(e).lower():
                    print(f"[WARN] OOM Error. Reduce batch size from {current_batch_size} to {current_batch_size // 2}")
                    current_batch_size = max(1, current_batch_size // 2)
                    # 中断当前 batch 并跳出循环，重新创建 DataLoader
                    break
                else:
                    raise e
        
        # 如果中途没有因为 OOM 而 break
        else:
            avg_loss = epoch_loss / len(train_loader)
            epoch_losses.append(avg_loss)
            print(f"Epoch {epoch+1}/{max_epochs}, Batch Size {current_batch_size}, Loss: {avg_loss:.4f}")
            continue
        
        # 如果因为 OOM 而 break，需要重复当前 epoch
        # 注意：这里只是示例写法，实际需要更好的容错处理
        print(f"Retry epoch {epoch+1} with smaller batch size...")
        epoch -= 1  # 使得epoch不前进
        continue
    return epoch_losses

print("========== 自适应批处理示例训练 ==========")
adaptive_losses = adaptive_batch_train(model, X_train, y_train, initial_batch_size=64, max_epochs=3)




def grad_accumulation_train(model, X_train, y_train, 
                            batch_size=32, accum_steps=4, max_epochs=3):
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    epoch_losses = []
    for epoch in range(max_epochs):
        epoch_loss = 0.0
        running_loss = 0.0
        
        # 每个 epoch 的训练循环
        for i, (data, target) in enumerate(train_loader):
            # 前向
            outputs = model(data)
            loss = criterion(outputs, target)
            loss = loss / accum_steps  # 归一化，防止梯度变大
            loss.backward()

            running_loss += loss.item()
            
            # 如果达到累积步数，或者已经是最后一个 batch，则更新参数
            if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
                epoch_loss += running_loss
                running_loss = 0.0
        
        avg_loss = epoch_loss / len(train_loader)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{max_epochs}, Loss: {avg_loss:.4f}")
    return epoch_losses

print("\n========== 梯度累积示例训练 ==========")
# 重新实例化模型和优化器，防止与前面训练冲突
model = SimpleClassifier(num_features)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

accum_losses = grad_accumulation_train(model, X_train, y_train, 
                                       batch_size=32, accum_steps=4, max_epochs=3)
