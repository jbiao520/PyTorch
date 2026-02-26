# PyTorch 基础：张量、自动求导、设备管理

本章介绍 PyTorch 的核心概念，是后续所有学习的基础。

## 什么是 PyTorch？

PyTorch 是一个开源的深度学习框架，由 Facebook AI Research 开发。它的特点：

- **动态计算图**：可以随时修改网络结构（不同于 TensorFlow 1.x 的静态图）
- **Pythonic**：与 NumPy 高度兼容，易于学习和调试
- **GPU 加速**：支持 CUDA，可以利用 GPU 进行高性能计算
- **丰富的生态**：torchvision、torchaudio、transformers 等扩展库

## PyTorch vs NumPy

| 特性 | NumPy | PyTorch |
|------|-------|---------|
| 核心数据结构 | ndarray | Tensor |
| GPU 支持 | 无 | 有 |
| 自动求导 | 无 | 有 |
| 深度学习支持 | 无 | 有 |
| API 风格 | 相似 | 相似 |

## 安装 PyTorch

```bash
# CPU 版本
pip install torch torchvision torchaudio

# GPU 版本（CUDA 11.8���
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# GPU 版本（CUDA 12.1）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

> 推荐访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取最新的安装命令。

## 验证安装

```python
import torch

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
```

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_tensor_basics.py` | 张量创建和操作 | Tensor 的基本概念 |
| `02_tensor_operations.py` | 张量运算和广播 | 数学运算和广播机制 |
| `03_autograd.py` | 自动求导机制 | 理解计算图和梯度 |
| `04_device_management.py` | CPU/GPU 设备管理 | 设备间数据传输 |

## 核心概念预览

### Tensor（张量）

张量是 PyTorch 的核心数据结构，类似于 NumPy 的 ndarray，但支持 GPU 加速和自动求导。

```python
import torch

# 创建张量
x = torch.tensor([1, 2, 3, 4, 5])
print(x)  # tensor([1, 2, 3, 4, 5])

# 张量属性
print(x.shape)    # torch.Size([5])
print(x.dtype)    # torch.int64
print(x.device)   # cpu
```

### Autograd（自动求导）

PyTorch 的自动求导系统可以自动计算梯度，这是深度学习的基础。

```python
import torch

# 创建需要梯度的张量
x = torch.tensor([2.0], requires_grad=True)

# 构建计算图
y = x ** 2
z = y.sum()

# 计算梯度
z.backward()
print(x.grad)  # tensor([4.])  (dy/dx = 2x = 4)
```

### Device Management（设备管理）

PyTorch 可以在 CPU 和 GPU 之间无缝切换。

```python
import torch

# 检查 GPU 是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 将张量移动到设备
x = torch.tensor([1, 2, 3])
x = x.to(device)
```

## 学习建议

1. **理解 Tensor**：Tensor 是 PyTorch 的基础，务必熟练掌握
2. **动手实践**：每个示例都可以运行，建议边看边改
3. **对比 NumPy**：如果你熟悉 NumPy，会发现很多相似之处
4. **理解 Autograd**：自动求导是深度学习的核心，理解它非常重要

## 常见问题

### Q: Tensor 和 ndarray 如何转换？

```python
import torch
import numpy as np

# Tensor -> NumPy
tensor = torch.tensor([1, 2, 3])
numpy_array = tensor.numpy()

# NumPy -> Tensor
numpy_array = np.array([1, 2, 3])
tensor = torch.from_numpy(numpy_array)
```

### Q: 如何选择 CPU 还是 GPU？

- **小规模数据**：CPU 即可
- **大规模数据/训练模型**：GPU 更快
- **调试**：CPU 更方便

### Q: requires_grad 什么时候用？

- **训练模型**：需要计算梯度的参数设置 `requires_grad=True`
- **推理**：不需要梯度，可以设置 `requires_grad=False` 或使用 `torch.no_grad()`

## 下一步

完成本章学习后，继续学习 [03-neural-network-basics](../03-neural-network-basics/) 了解如何构建神经网络。
