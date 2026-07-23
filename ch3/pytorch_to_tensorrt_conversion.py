# pytorch_to_tensorrt_conversion.py
# 从PyTorch模型转换为TensorRT模型，并进行推理验证的示例

import torch
import torch.nn as nn
import torch.onnx
import numpy as np
import os
import onnx
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 自动初始化CUDA驱动
from collections import OrderedDict

# 定义一个简单的PyTorch模型
class SimplePyTorchModel(nn.Module):
    def __init__(self, input_size=32, hidden_size=64, num_classes=10):
        super(SimplePyTorchModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.softmax(out)
        return out

def create_and_save_pytorch_model(model_path):
    """
    创建并保存一个简单的PyTorch模型
    """
    model = SimplePyTorchModel()
    # 初始化模型参数
    torch.manual_seed(42)
    for param in model.parameters():
        nn.init.uniform_(param, -0.1, 0.1)
    # 保存模型的state_dict
    torch.save(model.state_dict(), model_path)
    print(f"PyTorch模型已保存到 {model_path}")
    return model

def export_pytorch_to_onnx(model, onnx_model_path, input_size=32):
    """
    将PyTorch模型导出为ONNX格式
    """
    model.eval()
    dummy_input = torch.randn(1, input_size)
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_model_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names = ['input'],
        output_names = ['output'],
        dynamic_axes={'input' : {0 : 'batch_size'}, 'output' : {0 : 'batch_size'}}
    )
    print(f"模型已成功导出为ONNX格式，保存在 {onnx_model_path}")

def verify_onnx_model(onnx_model_path):
    """
    验证ONNX模型的结构和完整性
    """
    try:
        model = onnx.load(onnx_model_path)
        onnx.checker.check_model(model)
        print("ONNX模型结构验证通过。")
    except onnx.checker.ValidationError as e:
        print(f"ONNX模型验证失败: {e}")

def build_tensorrt_engine(onnx_model_path, engine_path, fp16_mode=True):
    """
    使用TensorRT构建优化后的推理引擎
    """
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    if hasattr(trt.NetworkDefinitionCreationFlag, 'EXPLICIT_BATCH'):
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    else:
        network = builder.create_network()
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 读取ONNX模型
    with open(onnx_model_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('Failed to parse ONNX model:')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    config = builder.create_builder_config()
    if hasattr(config, 'set_memory_pool_limit'):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    elif hasattr(builder, 'max_workspace_size'):
        builder.max_workspace_size = 1 << 30

    # Add optimization profile for dynamic inputs
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        name = inp.name
        shape = inp.shape
        min_s = tuple(s if s > 0 else 1 for s in shape)
        opt_s = tuple(s if s > 0 else 1 for s in shape)
        max_s = tuple(s if s > 0 else 16 for s in shape)
        profile.set_shape(name, min_s, opt_s, max_s)
    config.add_optimization_profile(profile)

    if fp16_mode:
        if hasattr(trt.BuilderFlag, 'FP16'):
            config.set_flag(trt.BuilderFlag.FP16)
            print("启用FP16模式进行优化。")
        elif hasattr(builder, 'platform_has_fast_fp16') and builder.platform_has_fast_fp16:
            builder.fp16_mode = True
            print("启用FP16模式进行优化。")

    if hasattr(builder, 'build_serialized_network'):
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            print("构建TensorRT引擎失败。")
            return None
        with trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(serialized_engine)
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
    else:
        engine = builder.build_cuda_engine(network)
        if engine is None:
            print("构建TensorRT引擎失败。")
            return None
        with open(engine_path, 'wb') as f:
            f.write(engine.serialize())

    print(f"TensorRT引擎已保存到 {engine_path}")
    return engine

def load_tensorrt_engine(engine_path):
    """
    从文件加载TensorRT引擎
    """
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    print(f"TensorRT引擎已加载自 {engine_path}")
    return engine

def allocate_buffers(engine):
    """
    为TensorRT推理分配必要的输入和输出缓冲区
    """
    import pycuda.driver as cuda
    import pycuda.autoinit
    bindings = []
    inputs = []
    outputs = []
    stream = cuda.Stream()

    if hasattr(engine, 'num_io_tensors'):
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(name)
            real_shape = tuple(s if s > 0 else 1 for s in shape)
            dtype = trt.nptype(engine.get_tensor_dtype(name))
            size = trt.volume(real_shape)
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs.append({'name': name, 'host': host_mem, 'device': device_mem, 'shape': real_shape})
            else:
                outputs.append({'name': name, 'host': host_mem, 'device': device_mem, 'shape': real_shape})
    else:
        for binding in engine:
            batch_size = getattr(engine, 'max_batch_size', 1)
            raw_shape = engine.get_binding_shape(binding)
            real_shape = tuple(s if s > 0 else 1 for s in raw_shape)
            size = trt.volume(real_shape) * (batch_size if batch_size > 0 else 1)
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if engine.binding_is_input(binding):
                inputs.append({'name': binding, 'host': host_mem, 'device': device_mem, 'shape': real_shape})
            else:
                outputs.append({'name': binding, 'host': host_mem, 'device': device_mem, 'shape': real_shape})
    return inputs, outputs, bindings, stream

def run_inference(engine, inputs, outputs, bindings, stream):
    """
    执行TensorRT推理
    """
    import pycuda.driver as cuda
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    context = engine.create_execution_context()
    if hasattr(context, 'execute_async_v3'):
        for inp in inputs:
            context.set_input_shape(inp['name'], inp['shape'])
            context.set_tensor_address(inp['name'], int(inp['device']))
        for out in outputs:
            context.set_tensor_address(out['name'], int(out['device']))
        context.execute_async_v3(stream_handle=stream.handle)
    else:
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(outputs[0]['host'], outputs[0]['device'], stream)
    stream.synchronize()
    return outputs[0]['host']

def run_tensorrt_inference(engine, input_data):
    """
    使用TensorRT引擎进行推理
    """
    inputs, outputs, bindings, stream = allocate_buffers(engine)
    # 准备输入数据
    inputs[0]['host'] = input_data.ravel()
    # 执行推理
    trt_output = run_inference(engine, inputs, outputs, bindings, stream)
    # 重新塑形输出
    trt_output = trt_output.reshape(1, -1)
    return trt_output

def run_pytorch_inference(model, input_data):
    """
    使用PyTorch模型进行推理
    """
    model.eval()
    with torch.no_grad():
        input_tensor = torch.from_numpy(input_data).float()
        pytorch_output = model(input_tensor)
    return pytorch_output.numpy()

def main():
    # 定义路径
    pytorch_model_path = "simple_pytorch_model.pth"
    onnx_model_path = "simple_model.onnx"
    trt_engine_path = "simple_model.trt"
    
    # 步骤1：创建并保存PyTorch模型
    model = create_and_save_pytorch_model(pytorch_model_path)
    
    # 步骤2：将PyTorch模型导出为ONNX格式
    export_pytorch_to_onnx(model, onnx_model_path)
    
    # 步骤3：验证ONNX模型
    verify_onnx_model(onnx_model_path)
    
    # 步骤4：使用TensorRT构建优化后的引擎
    engine = build_tensorrt_engine(onnx_model_path, trt_engine_path, fp16_mode=True)
    if engine is None:
        print("TensorRT引擎构建失败，退出。")
        return
    
    # 步骤5：加载TensorRT引擎
    engine = load_tensorrt_engine(trt_engine_path)
    
    # 步骤6：准备推理输入数据
    input_data = np.random.rand(1, 32).astype(np.float32)
    
    # 步骤7：使用PyTorch模型进行推理
    pytorch_output = run_pytorch_inference(model, input_data)
    print(f"PyTorch模型推理输出:\n{pytorch_output}")
    
    # 步骤8：使用TensorRT进行推理
    trt_output = run_tensorrt_inference(engine, input_data)
    print(f"TensorRT模型推理输出:\n{trt_output}")
    
    # 步骤9：比较PyTorch与TensorRT模型的输出差异
    difference = np.abs(pytorch_output - trt_output)
    print(f"PyTorch与TensorRT模型输出差异:\n{difference}")
    
    # 步骤10：分析精度损失
    max_diff = np.max(difference)
    if max_diff < 1e-4:
        print("转换过程中无明显精度损失。")
    else:
        print("转换过程中存在精度损失，需要进一步优化。")

if __name__ == "__main__":
    main()
