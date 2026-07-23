# 6.2.3 端侧数据处理的资源限制
import torch
import time
import random

# =====================
# 1. 构建模拟大型数据集
#    生成文件或张量时，数量极大
# =====================
def create_large_data(num_samples=10000, feature_dim=5):
    """
    创建模拟大规模数据（张量），随机生成数值用于演示
    """
    data = torch.randn(num_samples, feature_dim)
    return data

# =====================
# 2. 分块处理函数
#    利用生成器yield，每次返回部分数据，避免一次性加载过多
# =====================
def chunked_data_loader(data, chunk_size=1024):
    """
    通过生成器的方式，将大数据按块输出
    有助于在端侧设备上减少瞬时内存占用
    """
    start = 0
    while start < data.size(0):
        end = min(start + chunk_size, data.size(0))
        yield data[start:end]
        start = end

# =====================
# 3. 简单处理示例：对每块数据做某种变换
#    演示计时，观察不会因一次性载入而阻塞过久
# =====================
def process_in_chunks(data, chunk_size=1024):
    processed_results = []
    for idx, chunk in enumerate(chunked_data_loader(data, chunk_size)):
        # 模拟端侧转换操作，增加随机延时
        time.sleep(0.01)  # 假设端侧CPU较弱
        # 此处仅进行简单平方操作
        result_chunk = chunk**2
        processed_results.append(result_chunk)
    return torch.cat(processed_results, dim=0)

# =====================
# 4. 主流程
# =====================
if __name__ == '__main__':
    random.seed(2025)
    torch.manual_seed(2025)
    
    large_data = create_large_data(num_samples=5000, feature_dim=5)
    print("模拟数据大小:", large_data.size())
    
    start_time = time.time()
    output = process_in_chunks(large_data, chunk_size=1000)
    end_time = time.time()
    
    print("处理后数据大小:", output.size())
    print("总耗时: {:.4f} 秒".format(end_time - start_time))
