# LLM Lightweighting Techniques — Code Execution & Environment Guide

This repository contains the converted and categorized source code for the **LLM Lightweighting Techniques** book, organized into chapter folders (`ch1` to `ch10`).

---

## 🚀 1. Quick Start: Environment Setup

An automated setup script and virtual environment setup have been prepared for you.

### Option A: Using the Automated Setup Script
Run the setup script to create a `.venv` virtual environment and install all required dependencies (`torch`, `transformers`, `onnx`, `fastapi`, `datasets`, etc.):

```bash
bash setup_environment.sh
```

### Option B: Manual Virtual Environment Activation
Once installed, activate the Python virtual environment at any time:

```bash
source .venv/bin/activate
```

---

## 📁 2. Chapter Overview & Execution Examples

### 🔹 Chapter 1: Model Deployment & Kubernetes Infrastructure (`ch1/`) — ✅ Executed & Verified

- **FastAPI Deployment (`ch1/deploy_deepseek_v3.py`)**:
  - Serves DeepSeek-V3 / TensorFlow SavedModel via FastAPI on port 8000.
  - Endpoints: `GET /health` and `POST /predict`.
  ```bash
  MODEL_PATH=/tmp/deepseek_v3 python ch1/deploy_deepseek_v3.py
  ```

- **Cloud & Edge Model Serving (`ch1/cloud_server.py`)**:
  - Provides Flask API endpoint on port 5000 (`POST /predict`) with MobileNetV2 and TFLite edge model execution.
  - Pre-generated model & asset: `ch1/mobilenet_v2.tflite` and `ch1/example.jpg`.
  ```bash
  python ch1/cloud_server.py
  ```

- **Model Maintenance & Monitoring (`ch1/model_maintenance.py`)**:
  - Integrates Flask ResNet50 inference server (port 5001) with Prometheus metrics exporter (port 8000) and automated system monitoring.
  - Endpoints: `GET /health`, `POST /predict`, `GET http://localhost:8000/metrics`.
  ```bash
  python ch1/model_maintenance.py
  ```

- **Containerization & Kubernetes (`ch1/Dockerfile`, `ch1/deployment.yaml`)**:
  - Docker build definition and 3-manifest Kubernetes deployment (Deployment, Service, PVC). Validated with YAML parser.

---

### 🔹 Chapter 2: Model Compression, Training & Inference Acceleration (`ch2/`) — ✅ Executed & Verified

- **Mixed Precision Training (`ch2/mixed_precision_training.py`)**:
  - Implements PyTorch Automatic Mixed Precision (`torch.amp.autocast`) and `GradScaler` for ResNet50 on CIFAR-10.
  ```bash
  EPOCHS=1 python ch2/mixed_precision_training.py
  ```

- **Distributed Training (`ch2/distributed_training_horovod.py`)**:
  - Demonstrates distributed data parallel training using Horovod / PyTorch fallback with DistributedSampler.
  ```bash
  EPOCHS=1 python ch2/distributed_training_horovod.py
  ```

- **FastAPI Inference Servers & Batching (`ch2/inference_server.py`, `ch2/batch_inference_server.py`)**:
  - High-throughput image classification servers with queue-based batching and async processing.
  ```bash
  python ch2/inference_server.py
  python ch2/batch_inference_server.py
  ```

- **Dynamic Batching Inference Server (`ch2/dynamic_batch_inference_server.py`)**:
  - Dynamic batching for text classification tasks using FastAPI and PyTorch embeddings.
  ```bash
  python ch2/dynamic_batch_inference_server.py
  ```

- **Semantic Segmentation Benchmark (`ch2/semantic_segmentation_benchmark.py`)**:
  - Performance benchmarking for CNN segmentation models comparing CPU vs GPU using `torch.utils.benchmark`.
  ```bash
  python ch2/semantic_segmentation_benchmark.py
  ```

- **YOLOv5 TensorRT Inference (`ch2/yolov5_tensorrt_inference.py`)**:
  - NVIDIA TensorRT GPU inference pipeline with ONNX parsing, FP16 execution, and OpenCV NMS postprocessing.
  ```bash
  python ch2/yolov5_tensorrt_inference.py
  ```

---

### 🔹 Chapter 3: Model Format Conversion (`ch3/`) — ✅ Executed & Verified

- **Cross-Platform ONNX Export & Inference (`ch3/onnx_cross_platform.py`)**:
  - Exports PyTorch model to ONNX format and executes inference using ONNX Runtime, verifying numerical consistency ($<10^{-8}$).
  ```bash
  python ch3/onnx_cross_platform.py
  ```

- **Custom Autograd Operator ONNX Export (`ch3/model_compatibility.py`)**:
  - Wraps PyTorch `torch.autograd.Function` custom operators (e.g. Swish activation) into `nn.Module` containers for ONNX conversion.
  ```bash
  python ch3/model_compatibility.py
  ```

- **TensorFlow SavedModel to ONNX Conversion (`ch3/model_format_conversion.py`)**:
  - Converts TensorFlow SavedModel artifacts to ONNX using `tf2onnx` and compares inference outputs.
  ```bash
  python ch3/model_format_conversion.py
  ```

- **PyTorch to ONNX to TensorFlow Conversion (`ch3/model_conversion_implementation.py`)**:
  - Complete end-to-end conversion pipeline from PyTorch $\rightarrow$ ONNX $\rightarrow$ TensorFlow SavedModel / TFLite using `onnx2tf`.
  ```bash
  python ch3/model_conversion_implementation.py
  ```

- **TensorFlow to PyTorch Conversion (`ch3/tensorflow_to_pytorch_conversion.py`)**:
  - Converts TensorFlow SavedModel $\rightarrow$ ONNX $\rightarrow$ PyTorch model using `onnx2pytorch` with dynamic output tensor key resolution.
  ```bash
  python ch3/tensorflow_to_pytorch_conversion.py
  ```

- **Model Precision Loss & INT8 Quantization (`ch3/model_precision_loss.py`)**:
  - Evaluates floating-point precision loss during format conversion and applies dynamic INT8 ONNX quantization.
  ```bash
  python ch3/model_precision_loss.py
  ```

- **ONNX Graph Operator Compatibility & Node Replacement (`ch3/onnx_compatibility.py`)**:
  - Detects unsupported custom activation nodes in ONNX graphs, replaces them with standard ONNX operators, and converts to TensorFlow.
  ```bash
  python ch3/onnx_compatibility.py
  ```

- **TensorFlow Lite Edge Optimization (`ch3/tensorflow_lite_edge_optimization.py`)**:
  - Trains CNN model on MNIST, performs full TFLite INT8 post-training quantization, and runs TFLite edge interpreter inference.
  ```bash
  python ch3/tensorflow_lite_edge_optimization.py
  ```

- **PyTorch to TensorRT Conversion & GPU Inference (`ch3/pytorch_to_tensorrt_conversion.py`)**:
  - Converts PyTorch $\rightarrow$ ONNX $\rightarrow$ TensorRT FP16 engine with dynamic shape optimization profiles and executes GPU inference via PyCUDA.
  ```bash
  python ch3/pytorch_to_tensorrt_conversion.py
  ```

---

### 🔹 Chapter 4: Computation Graph Optimization (`ch4/`) — ✅ Executed & Verified

- **Operator Fusion Principles (`ch4/operator_fusion_principles.py`)**:
  - Fuses Conv2d + BatchNorm2d + ReLU into a single Conv2d layer by folding BN parameters ($\mathbf{w}_{\text{fused}}, \mathbf{b}_{\text{fused}}$).
  ```bash
  python ch4/operator_fusion_principles.py
  ```

- **Operator Fusion Algorithm via Torch FX (`ch4/operator_fusion_algorithm.py`)**:
  - Implements graph-level Conv+ReLU operator fusion transformation using PyTorch FX (`torch.fx`).
  ```bash
  python ch4/operator_fusion_algorithm.py
  ```

- **Operator Fusion Benchmark (`ch4/operator_fusion_benchmark.py`)**:
  - Performance benchmark comparing standard multi-layer CNN versus FX-fused Conv+ReLU model execution times.
  ```bash
  python ch4/operator_fusion_benchmark.py
  ```

- **Memory Access Layout & Strides (`ch4/memory_access_layout.py`)**:
  - Benchmarks spatial memory locality comparing contiguous NCT layout vs non-contiguous NTC layout for MLP operations.
  ```bash
  python ch4/memory_access_layout.py
  ```

- **Tensor Memory Layout Principles (`ch4/tensor_layout_principles.py`)**:
  - Compares channel-first (NCHW) vs channel-last (NHWC) memory layout performance in CNN forward passes.
  ```bash
  python ch4/tensor_layout_principles.py
  ```

- **Gradient Checkpointing & Memory Sharing (`ch4/gradient_checkpointing_memory_sharing.py`)**:
  - Evaluates memory footprint reduction using PyTorch gradient checkpointing (`torch.utils.checkpoint`).
  ```bash
  python ch4/gradient_checkpointing_memory_sharing.py
  ```

- **Memory Footprint Analysis (`ch4/memory_footprint_analysis.py`)**:
  - Measures peak GPU memory allocation (`torch.cuda.max_memory_allocated`) for deep networks with activation recomputation.
  ```bash
  python ch4/memory_footprint_analysis.py
  ```

- **Dynamic Memory Allocation & Custom Memory Pool (`ch4/dynamic_memory_allocation_pool.py`)**:
  - Implements a custom CUDA memory pool (`SimpleMemoryPool`) for zero-allocation tensor reuse during inference.
  ```bash
  python ch4/dynamic_memory_allocation_pool.py
  ```

- **Operator Substitution: Depthwise Separable Conv (`ch4/operator_substitution.py`)**:
  - Replaces standard Conv2d with Depthwise Separable Convolutions to reduce FLOPs and parameter size.
  ```bash
  python ch4/operator_substitution.py
  ```

- **Operator Substitution Strategies: Grouped Conv (`ch4/operator_substitution_strategies.py`)**:
  - Evaluates parameter reduction and inference speedup by substituting standard Conv2d with Grouped Convolutions.
  ```bash
  python ch4/operator_substitution_strategies.py
  ```

---

### 🔹 Chapter 5: Quantization, Distillation & Pruning (`ch5/`) — ✅ Executed & Verified

- **Fixed-Point vs Floating-Point Quantization (`ch5/quantization_fixed_vs_float.py`)**:
  - Compares model storage footprint and inference execution speeds across FP32, PyTorch dynamic INT8, and FP16 models.
  ```bash
  python ch5/quantization_fixed_vs_float.py
  ```

- **Quantization Accuracy Loss Evaluation (`ch5/quantization_accuracy_loss.py`)**:
  - Trains CNN on CIFAR-10, applies `fbgemm` static post-training quantization, and measures accuracy drift.
  ```bash
  python ch5/quantization_accuracy_loss.py
  ```

- **TensorFlow Lite Post-Training Quantization (`ch5/tflite_quantization.py`)**:
  - Quantizes Keras SavedModel to TFLite INT8 format, achieving $1.00\text{ MB} \rightarrow 0.09\text{ MB}$ footprint compression.
  ```bash
  python ch5/tflite_quantization.py
  ```

- **Knowledge Distillation Loss & Training (`ch5/distillation_loss_training.py`)**:
  - Implements KL-divergence distillation loss ($\mathcal{L}_{\text{KD}}$) with soft logits and temperature scaling ($\tau=4.0$).
  ```bash
  python ch5/distillation_loss_training.py
  ```

- **Teacher Model Selection in Distillation (`ch5/distillation_teacher_selection.py`)**:
  - Evaluates teacher candidates based on accuracy and capacity to select optimal teacher models for student distillation.
  ```bash
  python ch5/distillation_teacher_selection.py
  ```

- **Network Pruning Principles (`ch5/pruning_principles.py`)**:
  - Demonstrates $L_1$-norm unstructured parameter pruning using PyTorch `torch.nn.utils.prune`.
  ```bash
  python ch5/pruning_principles.py
  ```

- **Weight-Based & Structural Pruning (`ch5/weight_and_structure_pruning.py`)**:
  - Combines unstructured weight pruning ($30\%$) and structured channel/filter pruning ($25\%$) followed by fine-tuning recovery.
  ```bash
  python ch5/weight_and_structure_pruning.py
  ```

- **Pruning Accuracy Recovery & Fine-Tuning (`ch5/pruning_accuracy_recovery.py`)**:
  - Evaluates accuracy recovery cycles through iterative pruning and mask removal during fine-tuning epochs.
  ```bash
  python ch5/pruning_accuracy_recovery.py
  ```

- **Binarized Neural Network Training (`ch5/binarized_network_training.py`)**:
  - Trains 1-bit BNN with Straight-Through Estimator (STE) autograd functions for sign activation ($\text{sign}(x)$).
  ```bash
  python ch5/binarized_network_training.py
  ```

- **Binarization Impact & Efficiency Analysis (`ch5/binarization_impact_analysis.py`)**:
  - Benchmarks bitwise XNOR/Popcount potential against standard 32-bit floating-point forward operations.
  ```bash
  python ch5/binarization_impact_analysis.py
  ```

---

### 🔹 Chapter 6: Edge Learning & Inference Engine Optimization (`ch6/`)
- **Federated Learning & Dynamic Batching**:
  ```bash
  python ch6/federated_learning_privacy_aggregation.py
  python ch6/dynamic_batching.py
  python ch6/gpu_cpu_heterogeneous_computing.py
  ```

---

### 🔹 Chapter 7: High-Performance Operator Libraries (`ch7/`)
- **cuDNN & MKL-DNN Acceleration**:
  ```bash
  python ch7/cudnn_operator_acceleration.py
  python ch7/mkldnn_operator_implementation.py
  ```

---

### 🔹 Chapter 8: High-Performance Custom Operators I (`ch8/`)
- **ARM NEON SIMD Convolution (C & Python)**:
  ```bash
  # Compile C shared library
  gcc -shared -o libconv2d_neon.so -fPIC ch8/conv2d_neon.c
  # Run Python wrapper
  python ch8/conv2d_neon.py
  ```
- **CUDA Matrix Multiplication (`.cu`)**:
  ```bash
  nvcc ch8/cuda_matrix_mul.cu -o cuda_matrix_mul
  ./cuda_matrix_mul
  ```
- **Vulkan Compute & Graphics Pipelines (`.cpp`)**:
  ```bash
  g++ -std=c++17 ch8/VulkanComputeIncrement.cpp -o VulkanComputeIncrement -lvulkan
  ./VulkanComputeIncrement
  ```

---

### 🔹 Chapter 9: High-Performance Custom Operators II (`ch9/`)
- **YVM Hardware Abstraction Layer (`.cpp`)**:
  ```bash
  g++ -std=c++17 -pthread ch9/YVMHardwareAdapt.cpp -o YVMHardwareAdapt
  ./YVMHardwareAdapt
  ```
- **TIK Operator Acceleration**:
  ```bash
  python ch9/tik_conv_matmul_acceleration.py
  ```

---

### 🔹 Chapter 10: DeepSeek-V3 Case Study (`ch10/`)
- **Architecture, DualPipe & All-to-All Communication**:
  ```bash
  python ch10/deepseek_v3_architecture.py
  python ch10/deepseek_v3_dualpipe.py
  python ch10/deepseek_v3_aux_loss_free_load_balancing.py
  python ch10/alltoall_example.py
  ```

---

## 🛠️ System Requirements
- **OS**: Linux (Ubuntu 20.04 / 22.04 / 24.04 recommended)
- **Python**: 3.10+
- **GPU Acceleration**: NVIDIA GPU with CUDA 11.8+ / 12.x / 13.x driver
- **C/C++ Compilers**: GCC / G++ 11+, NVCC (for CUDA compilation)
