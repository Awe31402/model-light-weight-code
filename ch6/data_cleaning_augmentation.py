# 6.2.1 数据清洗与增广技术
import torch
import random
from torchvision import transforms
from PIL import Image

# =====================
# 1. 构造模拟数据: 以字典形式存储图像与标签
#    演示含缺失标签与重复记录
# =====================
def generate_dummy_data(num_samples=10):
    """
    生成模拟图像数据, 每条数据用一个字典表示
    键: 'image' -> PIL图像对象, 'label' -> 整型标签或None
    """
    data_list = []
    for i in range(num_samples):
        # 使用随机像素值生成灰度图
        img_data = torch.randint(0, 255, (64, 64), dtype=torch.uint8).numpy()
        img_pil = Image.fromarray(img_data, mode='L')
        # 随机分配标签或None
        label = random.choice([0, 1, None])
        data_list.append({'image': img_pil, 'label': label})
    # 额外插入重复记录
    if data_list:
        data_list.append(data_list[0])
    return data_list

# =====================
# 2. 数据清洗函数
#    移除缺失标签样本, 去重
# =====================
def clean_data(data_list):
    """
    1) 过滤掉label为None的记录
    2) 去重, 用id()判断是否是同一对象
    """
    filtered = [item for item in data_list if item['label'] is not None]
    unique_records = []
    seen_ids = set()
    for item in filtered:
        if id(item['image']) not in seen_ids:
            unique_records.append(item)
            seen_ids.add(id(item['image']))
    return unique_records

# =====================
# 3. 数据增广: 随机翻转、随机裁剪等
#    以torchvision.transforms举例
# =====================
augmentation_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(size=32, scale=(0.8, 1.0)),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor()
])

# =====================
# 4. 演示数据清洗与增广流程
# =====================
if __name__ == '__main__':
    random.seed(2024)
    dummy_data = generate_dummy_data(num_samples=12)
    print(f"初始数据数量: {len(dummy_data)}")
    # 清洗数据
    cleaned_data = clean_data(dummy_data)
    print(f"清洗后数据数量: {len(cleaned_data)}")

    # 为每条数据应用增广, 演示输出增广后图像的张量形状与对应标签
    for idx, record in enumerate(cleaned_data):
        transformed_image = augmentation_transform(record['image'])
        label = record['label']
        print(f"索引 {idx}, 标签: {label}, 图像张量大小: {transformed_image.shape}")
