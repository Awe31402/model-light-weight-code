# 6.2.2 数据均衡与过采样策略
import torch
import random

# =====================
# 1. 生成不平衡数据
#    类别0为多数类, 类别1为少数类
# =====================
def generate_imbalanced_data(num_major=80, num_minor=20):
    """
    num_major: 多数类样本数
    num_minor: 少数类样本数
    返回: (data, labels)
    data: 特征张量, labels: 标签张量
    """
    # 多数类 (label=0)
    major_data = torch.randn(num_major, 5)
    major_labels = torch.zeros(num_major, dtype=torch.long)
    # 少数类 (label=1)
    minor_data = torch.randn(num_minor, 5)
    minor_labels = torch.ones(num_minor, dtype=torch.long)

    data = torch.cat([major_data, minor_data], dim=0)
    labels = torch.cat([major_labels, minor_labels], dim=0)
    return data, labels

# =====================
# 2. 随机过采样
# =====================
def random_oversampling(data, labels):
    """
    对少数类进行随机过采样, 使类别分布达到平衡
    返回: (resampled_data, resampled_labels)
    """
    # 找出多数类和少数类的数量
    label_vals, counts = labels.unique(return_counts=True)
    if len(label_vals) < 2:
        # 只有一个类别, 无需平衡
        return data, labels
    
    # 假设只有两类: 取最大出现次数
    max_count = counts.max().item()
    
    new_data = []
    new_labels = []
    
    for val in label_vals:
        class_mask = (labels == val)
        class_data = data[class_mask]
        class_labels = labels[class_mask]
        
        # 重复采样
        needed = max_count - class_data.size(0)
        if needed > 0:
            indices = torch.randint(0, class_data.size(0), (needed,))
            sampled_data = class_data[indices]
            sampled_labels = class_labels[indices]
            class_data = torch.cat([class_data, sampled_data], dim=0)
            class_labels = torch.cat([class_labels, sampled_labels], dim=0)
        
        new_data.append(class_data)
        new_labels.append(class_labels)
    
    return torch.cat(new_data, dim=0), torch.cat(new_labels, dim=0)

# =====================
# 3. 演示流程
# =====================
if __name__ == '__main__':
    random.seed(2025)
    torch.manual_seed(2025)
    
    data, labels = generate_imbalanced_data(num_major=80, num_minor=20)
    print("原始数据分布:")
    print("label=0数量:", (labels == 0).sum().item())
    print("label=1数量:", (labels == 1).sum().item())
    
    resampled_data, resampled_labels = random_oversampling(data, labels)
    print("\n过采样后数据分布:")
    print("label=0数量:", (resampled_labels == 0).sum().item())
    print("label=1数量:", (resampled_labels == 1).sum().item())
