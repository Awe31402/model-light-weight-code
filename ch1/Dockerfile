# Dockerfile
# 基于官方Python镜像构建Deepseek-V3部署环境

FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 复制需求文件并安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 暴露端口
EXPOSE 8000

# 启动应用
CMD ["python", "deploy_deepseek_v3.py"]
