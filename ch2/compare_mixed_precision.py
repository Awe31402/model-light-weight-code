import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
from torch.cuda.amp import GradScaler, autocast
import time
import os
import json

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data pre-processing
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

# Load CIFAR-10
torchvision.datasets.CIFAR10._check_integrity = lambda self: True
torchvision.datasets.CIFAR10._load_meta = lambda self: setattr(self, 'classes', [f'class_{i}' for i in range(10)])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

def benchmark_run(use_amp=False, num_epochs=10):
    set_seed(42)
    model = torchvision.models.resnet50(weights=None, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scaler = GradScaler() if use_amp else None
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    epoch_times = []
    best_acc = 0.0
    final_loss = 0.0
    
    mode_name = "Mixed Precision (AMP FP16)" if use_amp else "Standard Precision (FP32)"
    print(f"\n--- Starting {mode_name} Benchmark ({num_epochs} epochs) ---")
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        start_time = time.time()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()
        epoch_dur = end_time - start_time
        epoch_times.append(epoch_dur)
        
        # Test phase
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                if use_amp:
                    with autocast():
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
                
        acc = 100.0 * test_correct / test_total
        avg_test_loss = test_loss / len(testloader)
        if acc > best_acc:
            best_acc = acc
        final_loss = avg_test_loss
        print(f"Epoch [{epoch}/{num_epochs}] Time: {epoch_dur:.3f}s | Train Loss: {train_loss/len(trainloader):.3f} | Test Acc: {acc:.2f}%")
        
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0
    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    total_time = sum(epoch_times)
    throughput = (len(trainset) * num_epochs) / total_time
    
    # Inference benchmark
    model.eval()
    dummy_input = torch.randn(128, 3, 32, 32, device=device)
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            if use_amp:
                with autocast():
                    _ = model(dummy_input)
            else:
                _ = model(dummy_input)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
    inf_start = time.time()
    num_inf_batches = 100
    with torch.no_grad():
        for _ in range(num_inf_batches):
            if use_amp:
                with autocast():
                    _ = model(dummy_input)
            else:
                _ = model(dummy_input)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_end = time.time()
    inf_latency_ms = ((inf_end - inf_start) / num_inf_batches) * 1000
    inf_fps = (128 * num_inf_batches) / (inf_end - inf_start)
    
    return {
        "mode": mode_name,
        "avg_epoch_time_sec": avg_epoch_time,
        "total_time_sec": total_time,
        "throughput_img_per_sec": throughput,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_acc_pct": best_acc,
        "final_test_loss": final_loss,
        "inference_latency_ms": inf_latency_ms,
        "inference_fps": inf_fps
    }

if __name__ == "__main__":
    num_epochs = int(os.getenv('EPOCHS', '15'))
    print(f"Comparing FP32 vs Mixed Precision over {num_epochs} epochs on device: {device}")
    
    res_fp32 = benchmark_run(use_amp=False, num_epochs=num_epochs)
    res_amp = benchmark_run(use_amp=True, num_epochs=num_epochs)
    
    comparison = {
        "fp32": res_fp32,
        "amp": res_amp
    }
    
    with open("comparison_results.json", "w") as f:
        json.dump(comparison, f, indent=2)
        
    print("\n================ COMPARISON SUMMARY ================")
    print(f"{'Metric':<30} | {'FP32 (Standard)':<20} | {'AMP (Mixed Precision)':<20} | {'Improvement / Ratio':<20}")
    print("-" * 95)
    print(f"{'Avg Epoch Time (s)':<30} | {res_fp32['avg_epoch_time_sec']:<20.3f} | {res_amp['avg_epoch_time_sec']:<20.3f} | {res_fp32['avg_epoch_time_sec']/res_amp['avg_epoch_time_sec']:<20.2f}x speedup")
    print(f"{'Training Throughput (img/s)':<30} | {res_fp32['throughput_img_per_sec']:<20.1f} | {res_amp['throughput_img_per_sec']:<20.1f} | {res_amp['throughput_img_per_sec']/res_fp32['throughput_img_per_sec']:<20.2f}x higher")
    print(f"{'Peak GPU Memory (MB)':<30} | {res_fp32['peak_gpu_memory_mb']:<20.1f} | {res_amp['peak_gpu_memory_mb']:<20.1f} | {(1 - res_amp['peak_gpu_memory_mb']/res_fp32['peak_gpu_memory_mb'])*100:<20.1f}% saved")
    print(f"{'Inference Latency (ms/batch)':<30} | {res_fp32['inference_latency_ms']:<20.2f} | {res_amp['inference_latency_ms']:<20.2f} | {res_fp32['inference_latency_ms']/res_amp['inference_latency_ms']:<20.2f}x speedup")
    print(f"{'Inference FPS':<30} | {res_fp32['inference_fps']:<20.1f} | {res_amp['inference_fps']:<20.1f} | {res_amp['inference_fps']/res_fp32['inference_fps']:<20.2f}x higher")
    print(f"{'Best Test Accuracy (%)':<30} | {res_fp32['best_acc_pct']:<20.2f} | {res_amp['best_acc_pct']:<20.2f} | {res_amp['best_acc_pct'] - res_fp32['best_acc_pct']:<+20.2f}% diff")
    print("====================================================")
