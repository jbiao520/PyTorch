"""
PyTorch 设备管理：CPU/GPU
========================

本文件介绍 PyTorch 的设备管理，包括 CPU 和 GPU 之间的数据传输。
运行方式：python 04_device_management.py
"""

import torch

print("=" * 60)
print("PyTorch 设备管理")
print("=" * 60)


# ============================================================
# 1. 检查 CUDA 可用性
# ============================================================

print("\n" + "=" * 60)
print("1. 检查 CUDA 可用性")
print("=" * 60)

print(f"CUDA 是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU 索引: {torch.cuda.current_device()}")
    print(f"当前 GPU 名称: {torch.cuda.get_device_name(0)}")
    print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("未检测到 GPU，将使用 CPU")

# 支持 Apple Silicon (M1/M2) 的 MPS
print(f"\nMPS (Apple Silicon) 是否可用: {torch.backends.mps.is_available()}")


# ============================================================
# 2. 设备对象
# ============================================================

print("\n" + "=" * 60)
print("2. 设备对象")
print("=" * 60)

# 创建设备对象
cpu_device = torch.device('cpu')
print(f"CPU 设备: {cpu_device}")

if torch.cuda.is_available():
    cuda_device = torch.device('cuda')       # 默认 GPU
    cuda_device_0 = torch.device('cuda:0')   # 第一个 GPU
    print(f"CUDA 设备: {cuda_device}")
    print(f"CUDA:0 设备: {cuda_device_0}")

if torch.backends.mps.is_available():
    mps_device = torch.device('mps')
    print(f"MPS 设备: {mps_device}")

# 自动选择最佳设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n自动选择的设备: {device}")


# ============================================================
# 3. 创建指定设备的张量
# ============================================================

print("\n" + "=" * 60)
print("3. 创建指定设备的张量")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 方法1：创建时指定设备
tensor = torch.tensor([1, 2, 3], device=device)
print(f"创建时指定设备: {tensor.device}")

# 方法2：使用工厂函数
zeros = torch.zeros(2, 3, device=device)
ones = torch.ones(2, 3, device=device)
randn = torch.randn(2, 3, device=device)

print(f"zeros device: {zeros.device}")
print(f"ones device: {ones.device}")
print(f"randn device: {randn.device}")


# ============================================================
# 4. 张量在设备间移动
# ============================================================

print("\n" + "=" * 60)
print("4. 张量在设备间移动")
print("=" * 60)

# 在 CPU 上创建张量
cpu_tensor = torch.tensor([1, 2, 3, 4, 5])
print(f"CPU 张量: {cpu_tensor.device}")

if torch.cuda.is_available():
    # 移动到 GPU
    gpu_tensor = cpu_tensor.to('cuda')
    print(f"移动到 GPU: {gpu_tensor.device}")

    # 移动回 CPU
    back_to_cpu = gpu_tensor.to('cpu')
    print(f"移动回 CPU: {back_to_cpu.device}")

    # 使用 cuda() 和 cpu() 方法
    gpu_tensor2 = cpu_tensor.cuda()
    cpu_tensor2 = gpu_tensor2.cpu()
    print(f"cuda() 方法: {gpu_tensor2.device}")
    print(f"cpu() 方法: {cpu_tensor2.device}")
else:
    print("CUDA 不可用，跳过 GPU 相关演示")


# ============================================================
# 5. 多 GPU 环境
# ============================================================

print("\n" + "=" * 60)
print("5. 多 GPU 环境")
print("=" * 60)

if torch.cuda.device_count() > 1:
    print(f"检测到 {torch.cuda.device_count()} 个 GPU")

    # 列出所有 GPU
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    # 在不同 GPU 上创建张量
    tensor_gpu0 = torch.tensor([1, 2, 3], device='cuda:0')
    tensor_gpu1 = torch.tensor([4, 5, 6], device='cuda:1')

    print(f"\nGPU 0 张量设备: {tensor_gpu0.device}")
    print(f"GPU 1 张量设备: {tensor_gpu1.device}")

    # GPU 之间移动
    tensor_on_1 = tensor_gpu0.to('cuda:1')
    print(f"移动到 GPU 1: {tensor_on_1.device}")
else:
    print("只有一个或没有 GPU，跳过多 GPU 演示")


# ============================================================
# 6. GPU 显存管理
# ============================================================

print("\n" + "=" * 60)
print("6. GPU 显存管理")
print("=" * 60)

if torch.cuda.is_available():
    # 查看显存使用情况
    print(f"已分配显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"缓存显存: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

    # 创建大张量
    large_tensor = torch.randn(1000, 1000, device='cuda')
    print(f"\n创建 1000x1000 张量后:")
    print(f"  已分配显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"  缓存显存: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

    # 清空缓存
    del large_tensor
    torch.cuda.empty_cache()
    print(f"\n清空缓存后:")
    print(f"  已分配显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"  缓存显存: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
else:
    print("CUDA 不可用，跳过显存管理演示")


# ============================================================
# 7. 设备相关的常见错误
# ============================================================

print("\n" + "=" * 60)
print("7. 设备相关的常见错误")
print("=" * 60)

print("""
常见错误：

1. 不同设备的张量运算
   错误：cpu_tensor + gpu_tensor
   解决：确保两个张量在同一设备上

2. GPU 内存不足 (CUDA out of memory)
   解决：
   - 减小 batch size
   - 使用 gradient checkpointing
   - 清空缓存 torch.cuda.empty_cache()

3. 模型和数据设备不一致
   解决：确保模型和数据都在同一设备上
   model.to(device)
   data.to(device)
""")

# 演示：不同设备的张量运算会报错
cpu_tensor = torch.tensor([1, 2, 3])
if torch.cuda.is_available():
    gpu_tensor = torch.tensor([4, 5, 6], device='cuda')
    try:
        result = cpu_tensor + gpu_tensor
    except RuntimeError as e:
        print(f"\n错误示例: {e}")

    # 正确做法：将两者移到同一设备
    result = cpu_tensor.to('cuda') + gpu_tensor
    print(f"正确做法: {result}")


# ============================================================
# 8. 性能对比：CPU vs GPU
# ============================================================

print("\n" + "=" * 60)
print("8. 性能对比：CPU vs GPU")
print("=" * 60)

import time

# 矩阵乘法性能测试
size = 1000

# CPU 测试
cpu_a = torch.randn(size, size)
cpu_b = torch.randn(size, size)

start = time.time()
for _ in range(10):
    cpu_c = torch.mm(cpu_a, cpu_b)
cpu_time = time.time() - start
print(f"CPU 矩阵乘法 ({size}x{size}) x 10: {cpu_time:.4f} 秒")

if torch.cuda.is_available():
    # GPU 测试
    gpu_a = cpu_a.to('cuda')
    gpu_b = cpu_b.to('cuda')

    # 预热 GPU
    _ = torch.mm(gpu_a, gpu_b)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(10):
        gpu_c = torch.mm(gpu_a, gpu_b)
    torch.cuda.synchronize()  # 等待 GPU 完成
    gpu_time = time.time() - start
    print(f"GPU 矩阵乘法 ({size}x{size}) x 10: {gpu_time:.4f} 秒")
    print(f"GPU 加速比: {cpu_time / gpu_time:.2f}x")
else:
    print("CUDA 不可用，跳过 GPU 性能测试")


# ============================================================
# 9. 最佳实践
# ============================================================

print("\n" + "=" * 60)
print("9. 最佳实践")
print("=" * 60)

print("""
1. 设备选择
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

2. 模型移到设备
   model = model.to(device)

3. 数据移到设备
   inputs = inputs.to(device)
   labels = labels.to(device)

4. 避免频繁的设备间数据传输
   - 在训练循环外移动数据
   - 尽量在 GPU 上完成所有计算

5. 显存优化
   - 使用 with torch.no_grad() 进行推理
   - 及时删除不需要的张量
   - 定期清空缓存

6. 使用 pin_memory 加速数据传输
   dataloader = DataLoader(dataset, pin_memory=True)
""")


# ============================================================
# 10. 实用代码模板
# ============================================================

print("\n" + "=" * 60)
print("10. 实用代码模板")
print("=" * 60)

code_template = '''
# 设备选择
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 模型移到设备
model = MyModel().to(device)

# 训练循环
for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        # 数据移到设备
        inputs = inputs.to(device)
        labels = labels.to(device)

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# 推理时禁用梯度计算
with torch.no_grad():
    outputs = model(inputs)
'''

print(code_template)


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("设备管理学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 使用 torch.cuda.is_available() 检查 GPU
2. 使用 .to(device) 移动张量和模型
3. 注意设备一致性，避免跨设备运算
4. GPU 训练时注意显存管理
5. 使用 pin_memory 和 no_grad 优化性能

PyTorch 基础部分完成！

下一步：学习 03-neural-network-basics 了解神经网络构建
    """)
