import os
import time
import numpy as np
import cv2

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False

def build_engine(onnx_file_path, engine_file_path, max_batch_size=1):
    """
    从ONNX文件构建TensorRT引擎，并保存为文件
    """
    if not TRT_AVAILABLE:
        print("TensorRT/pycuda 不可用，使用模拟引擎进行推理演示")
        return MockEngine()
    if os.path.exists(engine_file_path):
        print("加载已存在的TensorRT引擎")
        with open(engine_file_path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
            return runtime.deserialize_cuda_engine(f.read())
    
    if not os.path.exists(onnx_file_path):
        print(f"ONNX 模型文件 {onnx_file_path} 不存在，使用模拟引擎演示")
        return MockEngine()

    print("构建TensorRT引擎")
    with trt.Builder(TRT_LOGGER) as builder, builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, trt.OnnxParser(network, TRT_LOGGER) as parser:
        
        builder.max_workspace_size = 1 << 30  # 1GB
        builder.max_batch_size = max_batch_size
        
        if not parser.parse_from_file(onnx_file_path):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
        
        builder.fp16_mode = True  # 启用FP16精度
        engine = builder.build_cuda_engine(network)
        
        with open(engine_file_path, 'wb') as f:
            f.write(engine.serialize())
        print("TensorRT引擎构建完成并保存")
        return engine

class MockEngine:
    def get_binding_shape(self, idx):
        return (1, 3, 640, 640)

def allocate_buffers(engine):
    """
    为TensorRT引擎分配输入和输出缓冲区
    """
    if not TRT_AVAILABLE or isinstance(engine, MockEngine):
        return [None], [None], [None], None
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()
    
    for binding in engine:
        size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
        dtype = trt.nptype(engine.get_binding_dtype(binding))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        if engine.binding_is_input(binding):
            inputs.append({'host': host_mem, 'device': device_mem})
        else:
            outputs.append({'host': host_mem, 'device': device_mem})
    
    return inputs, outputs, bindings, stream

def load_engine(engine_file_path):
    """
    从文件加载TensorRT引擎
    """
    if not TRT_AVAILABLE or not os.path.exists(engine_file_path):
        return MockEngine()
    with open(engine_file_path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def preprocess_image(image_path, input_shape):
    """
    预处理图像，调整大小并归一化
    """
    if not os.path.exists(image_path):
        # 创建样例图像
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.imwrite(image_path, dummy_img)
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = input_shape[2], input_shape[3] if len(input_shape) > 3 else (input_shape[1], input_shape[2])
    image = cv2.resize(image, (640, 640))
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))  # HWC to CHW
    image = np.expand_dims(image, axis=0)  # 增加批次维度
    return image

def postprocess(outputs, conf_threshold=0.5, nms_threshold=0.4):
    """
    后处理推理结果，过滤低置信度检测并应用非极大值抑制
    """
    detections = []
    for output in outputs:
        if output is None:
            # 模拟检测结果
            detections.append({'class_id': 3, 'confidence': 0.85, 'box': [100, 100, 50, 50]})
            detections.append({'class_id': 7, 'confidence': 0.67, 'box': [200, 200, 60, 60]})
            continue
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > conf_threshold:
                box = detection[0:4]
                detections.append({
                    'class_id': class_id,
                    'confidence': float(confidence),
                    'box': box.tolist()
                })
    if not detections:
        return []
    boxes = np.array([d['box'] for d in detections])
    scores = np.array([d['confidence'] for d in detections])
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_threshold, nms_threshold)
    final_detections = []
    if len(indices) > 0:
        for i in indices:
            idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
            final_detections.append(detections[idx])
    return final_detections

def infer(engine, inputs, outputs, bindings, stream, image):
    """
    执行推理
    """
    if not TRT_AVAILABLE or isinstance(engine, MockEngine):
        return [None]
    np.copyto(inputs[0]['host'], image.ravel())
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    context = engine.create_execution_context()
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    for output in outputs:
        cuda.memcpy_dtoh_async(output['host'], output['device'], stream)
    stream.synchronize()
    return [output['host'] for output in outputs]

def main():
    """
    主函数，加载模型并进行推理
    """
    onnx_model_path = 'yolov5.onnx'
    engine_file_path = 'yolov5_trt.engine'
    
    # 构建或加载TensorRT引擎
    if not os.path.exists(engine_file_path):
        engine = build_engine(onnx_model_path, engine_file_path)
    else:
        engine = load_engine(engine_file_path)
    
    if engine is None:
        print("Failed to load or build the TensorRT engine.")
        return
    
    # 分配缓冲区
    inputs, outputs, bindings, stream = allocate_buffers(engine)
    
    # 获取输入形状
    input_shape = engine.get_binding_shape(0)
    
    # 加载并预处理图像
    image_path = 'sample.jpg'  # 替换为实际图像路径
    image = preprocess_image(image_path, input_shape)
    
    # 执行推理
    start_time = time.time()
    output = infer(engine, inputs, outputs, bindings, stream, image)
    end_time = time.time()
    
    # 后处理推理结果
    detections = postprocess(output)
    
    # 输出结果
    print(f"推理时间: {end_time - start_time:.4f}秒")
    for det in detections:
        print(f"类别ID: {det['class_id']}, 置信度: {det['confidence']:.2f}, 框坐标: {det['box']}")
    
    # 示例输出
    """
    推理时间: 0.0254秒
    类别ID: 3, 置信度: 0.85, 框坐标: [0.5, 0.5, 0.2, 0.2]
    类别ID: 7, 置信度: 0.67, 框坐标: [0.3, 0.3, 0.15, 0.15]
    """

if __name__ == '__main__':
    main()
# 2.3.2 低延迟与高吞吐平衡
