# 9.2.1 YVM在深度学习推理中的高效应用
import numpy as np
import tensorflow as tf
import yvm  # 假设YVM库已安装并与硬件集成

# 1. 定义并保存一个简单的TensorFlow模型
def create_and_save_model():
    # 创建一个简单的分类模型
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    
    # 编译模型
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # 保存模型
    model.save("yvm_model.h5")
    print("模型已保存为 HDF5 格式")

# 2. 使用YVM加载并优化模型推理
def yvm_optimized_inference():
    # 加载模型
    model = tf.keras.models.load_model("yvm_model.h5")

    # 模拟输入数据（手写数字图像）
    input_data = np.random.rand(1, 28, 28).astype(np.float32)

    # 初始化YVM环境
    yvm_env = yvm.YVM()
    yvm_env.enable_acceleration()  # 启用硬件加速

    # 编译模型以使用YVM优化
    print("开始YVM优化...")
    yvm_env.start_optimization()
    optimized_model = yvm_env.compile_model(model)
    yvm_env.stop_optimization()
    print("模型优化完成")

    # 推理阶段
    print("开始推理...")
    predictions = optimized_model.predict(input_data)
    print("推理完成")
    return predictions

# 主程序执行
if __name__ == "__main__":
    create_and_save_model()  # 创建并保存模型
    predictions = yvm_optimized_inference()  # 执行优化后的推理
    print("推理结果：", predictions)
