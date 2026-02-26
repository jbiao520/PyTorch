"""
PyTorch 张量基础：创建和操作
===========================

本文件介绍 PyTorch Tensor 的基本概念和操作。
运行方式：python 01_tensor_basics.py
"""

import torch
import numpy as np

print("=" * 60)
print("PyTorch 张量基础")
print("=" * 60)
print(f"PyTorch 版本: {torch.__version__}")


# ============================================================
# 1. 什么是 Tensor？
# ============================================================

print("\n" + "=" * 60)
print("1. 什么是 Tensor？")
print("=" * 60)

print("""
Tensor（张量）是 PyTorch 的核心数据结构：
- 类似于 NumPy 的 ndarray
- 可以在 GPU 上运行（加速计算）
- 支持自动求导（用于深度学习）
- 可以是标量（0D）、向量（1D）、矩阵（2D）或更高维

维度术语：
- 0D Tensor = 标量 (scalar)
- 1D Tensor = 向量 (vector)
- 2D Tensor = 矩阵 (matrix)
- 3D+ Tensor = 张量 (tensor)
""")


# ============================================================
# 2. 创建 Tensor
# ============================================================

print("\n" + "=" * 60)
print("2. 创建 Tensor")
print("=" * 60)

# 2.1 从 Python 列表创建
print("2.1 从列表创建:")
tensor_from_list = torch.tensor([1, 2, 3, 4, 5])
print(f"  一维: {tensor_from_list}")

tensor_2d = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(f"  二维:\n{tensor_2d}")

# 2.2 从 NumPy 数组创建
print("\n2.2 从 NumPy 创建:")
np_array = np.array([1, 2, 3, 4])
tensor_from_numpy = torch.from_numpy(np_array)
print(f"  NumPy 数组: {np_array}")
print(f"  Tensor: {tensor_from_numpy}")

# 2.3 使用内置函数创建
print("\n2.3 使用内置函数:")

# 全零张量
zeros = torch.zeros(3, 4)
print(f"  zeros(3, 4):\n{zeros}")

# 全一张量
ones = torch.ones(2, 3)
print(f"  ones(2, 3):\n{ones}")

# 未初始化的张量（值是随机的，需要手动初始化）
empty = torch.empty(2, 2)
print(f"  empty(2, 2):\n{empty}")

# 填充特定值
full = torch.full((2, 3), 7)
print(f"  full((2, 3), 7):\n{full}")

# 单位矩阵
eye = torch.eye(3)
print(f"  eye(3):\n{eye}")

# 2.4 创建序列
print("\n2.4 创建序列:")

# arange: 类似 Python 的 range
arange_tensor = torch.arange(0, 10, 2)
print(f"  arange(0, 10, 2): {arange_tensor}")

# linspace: 等间距
linspace_tensor = torch.linspace(0, 1, 5)
print(f"  linspace(0, 1, 5): {linspace_tensor}")

# 2.5 创建随机张量
print("\n2.5 创建随机张量:")

# 设置随机种子（确保可重复）
torch.manual_seed(42)

# [0, 1) 均匀分布
rand_tensor = torch.rand(2, 3)
print(f"  rand(2, 3):\n{rand_tensor}")

# 标准正态分布
randn_tensor = torch.randn(2, 3)
print(f"  randn(2, 3):\n{randn_tensor}")

# 随机整数
randint_tensor = torch.randint(0, 10, (2, 3))
print(f"  randint(0, 10, (2, 3)):\n{randint_tensor}")

# 随机排列
randperm_tensor = torch.randperm(5)
print(f"  randperm(5): {randperm_tensor}")

# 2.6 创建与其他张量相同形状的张量
print("\n2.6 基于现有张量创建:")

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
zeros_like = torch.zeros_like(x)
ones_like = torch.ones_like(x)
rand_like = torch.rand_like(x.float())

print(f"  原张量:\n{x}")
print(f"  zeros_like:\n{zeros_like}")
print(f"  ones_like:\n{ones_like}")
print(f"  rand_like:\n{rand_like}")


# ============================================================
# 3. Tensor 属性
# ============================================================

print("\n" + "=" * 60)
print("3. Tensor 属性")
print("=" * 60)

tensor = torch.randn(3, 4, 5)

print(f"张量形状: {tensor.shape}")        # torch.Size([3, 4, 5])
print(f"张量维度: {tensor.dim()}")        # 3
print(f"元素总数: {tensor.numel()}")      # 60
print(f"数据类型: {tensor.dtype}")        # torch.float32
print(f"所在设备: {tensor.device}")       # cpu

# 常用数据类型
print("\n常用数据类型:")
print(f"  torch.float32 / torch.float: 32位浮点数")
print(f"  torch.float64 / torch.double: 64位浮点数")
print(f"  torch.float16 / torch.half: 16位浮点数")
print(f"  torch.int32 / torch.int: 32位整数")
print(f"  torch.int64 / torch.long: 64位整数")
print(f"  torch.int16 / torch.short: 16位整数")
print(f"  torch.int8: 8位有符号整数")
print(f"  torch.uint8: 8位无符号整数")
print(f"  torch.bool: 布尔类型")


# ============================================================
# 4. 数据类型转换
# ============================================================

print("\n" + "=" * 60)
print("4. 数据类型转换")
print("=" * 60)

tensor = torch.tensor([1, 2, 3, 4, 5])
print(f"原张量: {tensor}, dtype: {tensor.dtype}")

# 方法1：使用 .to()
float_tensor = tensor.to(torch.float32)
print(f"to(float32): {float_tensor}, dtype: {float_tensor.dtype}")

# 方法2：使用类型方法
long_tensor = tensor.long()
float_tensor = tensor.float()
double_tensor = tensor.double()
half_tensor = tensor.half() if torch.cuda.is_available() else "需要 CUDA"
int_tensor = tensor.int()

print(f"long(): {long_tensor}, dtype: {long_tensor.dtype}")
print(f"float(): {float_tensor}, dtype: {float_tensor.dtype}")


# ============================================================
# 5. Tensor 与 NumPy 互操作
# ============================================================

print("\n" + "=" * 60)
print("5. Tensor 与 NumPy 互操作")
print("=" * 60)

# Tensor -> NumPy
tensor = torch.tensor([1, 2, 3, 4, 5])
numpy_array = tensor.numpy()
print(f"Tensor: {tensor}")
print(f"NumPy: {numpy_array}")

# NumPy -> Tensor
np_array = np.array([6, 7, 8, 9, 10])
tensor = torch.from_numpy(np_array)
print(f"\nNumPy: {np_array}")
print(f"Tensor: {tensor}")

# 注意：它们共享内存！
print("\n共享内存演示:")
tensor = torch.tensor([1, 2, 3])
np_array = tensor.numpy()
print(f"  原 Tensor: {tensor}, NumPy: {np_array}")

tensor[0] = 100
print(f"  修改 Tensor[0]=100 后:")
print(f"  Tensor: {tensor}, NumPy: {np_array}")  # NumPy 也变了！

# 如果需要独立的副本
tensor = torch.tensor([1, 2, 3])
np_array_copy = tensor.numpy().copy()
tensor[0] = 100
print(f"\n  使用 copy(): Tensor: {tensor}, NumPy: {np_array_copy}")  # 不变


# ============================================================
# 6. Tensor 索引和切片
# ============================================================

print("\n" + "=" * 60)
print("6. Tensor 索引和切片")
print("=" * 60)

tensor = torch.tensor([[1, 2, 3, 4],
                       [5, 6, 7, 8],
                       [9, 10, 11, 12]])
print(f"张量:\n{tensor}")

# 基本索引
print(f"\n基本索引:")
print(f"  tensor[0]: {tensor[0]}")          # 第一行
print(f"  tensor[0, 1]: {tensor[0, 1]}")    # 第一行第二列
print(f"  tensor[-1]: {tensor[-1]}")        # 最后一行

# 切片
print(f"\n切片:")
print(f"  tensor[0:2]:\n{tensor[0:2]}")           # 前两行
print(f"  tensor[:, 1:3]:\n{tensor[:, 1:3]}")     # 所有行的第2-3列
print(f"  tensor[1:, 2:]:\n{tensor[1:, 2:]}")     # 第2行及以后，第3列及以后

# 步长
print(f"\n步长:")
print(f"  tensor[::2]:\n{tensor[::2]}")           # 每隔一行
print(f"  tensor[:, ::2]:\n{tensor[:, ::2]}")     # 每隔一列

# 使用 ... 省略号
tensor_3d = torch.arange(24).reshape(2, 3, 4)
print(f"\n3D 张量 shape: {tensor_3d.shape}")
print(f"  tensor_3d[0, ...]:\n{tensor_3d[0, ...]}")   # 等同于 tensor_3d[0, :, :]
print(f"  tensor_3d[..., -1]: {tensor_3d[..., -1]}")  # 等同于 tensor_3d[:, :, -1]


# ============================================================
# 7. 高级索引
# ============================================================

print("\n" + "=" * 60)
print("7. 高级索引")
print("=" * 60)

tensor = torch.arange(12).reshape(3, 4)
print(f"张量:\n{tensor}")

# 使用列表索引
print(f"\n使用列表索引:")
print(f"  tensor[[0, 2]]:\n{tensor[[0, 2]]}")       # 第0行和第2行
print(f"  tensor[:, [0, 2]]:\n{tensor[:, [0, 2]]}")  # 第0列和第2列

# 使用布尔索引
mask = tensor > 5
print(f"\n布尔索引 (tensor > 5):")
print(f"  mask:\n{mask}")
print(f"  tensor[mask]: {tensor[mask]}")

# torch.where
result = torch.where(tensor > 5, tensor, torch.tensor(-1))
print(f"\ntorch.where(tensor > 5, tensor, -1):\n{result}")

# torch.index_select
indices = torch.tensor([0, 2])
selected = torch.index_select(tensor, dim=1, index=indices)
print(f"\ntorch.index_select(tensor, dim=1, index=[0, 2]):\n{selected}")

# torch.masked_select
mask = tensor > 5
selected = torch.masked_select(tensor, mask)
print(f"\ntorch.masked_select(tensor, mask > 5): {selected}")


# ============================================================
# 8. Tensor 形状操作
# ============================================================

print("\n" + "=" * 60)
print("8. Tensor 形状操作")
print("=" * 60)

# 8.1 reshape 和 view
print("8.1 reshape 和 view:")
tensor = torch.arange(12)
print(f"  原张量: {tensor}, shape: {tensor.shape}")

reshaped = tensor.reshape(3, 4)
print(f"  reshape(3, 4):\n{reshaped}")

viewed = tensor.view(3, 4)
print(f"  view(3, 4):\n{viewed}")

# reshape vs view
print("\n  reshape vs view:")
print("  - view: 要求张量在内存中连续，否则报错")
print("  - reshape: 如果不连续会自动复制，更安全")

# 8.2 使用 -1 自动推断
print("\n8.2 自动推断维度:")
tensor = torch.arange(12)
print(f"  reshape(3, -1): {tensor.reshape(3, -1).shape}")   # (3, 4)
print(f"  reshape(-1, 4): {tensor.reshape(-1, 4).shape}")   # (3, 4)
print(f"  reshape(-1): {tensor.reshape(-1).shape}")         # (12,)

# 8.3 flatten
print("\n8.3 flatten:")
tensor = torch.arange(12).reshape(3, 4)
print(f"  原张量 shape: {tensor.shape}")
print(f"  flatten(): {tensor.flatten().shape}")
print(f"  flatten(1): {tensor.flatten(1).shape}")  # 从第1维开始展平

# 8.4 squeeze 和 unsqueeze
print("\n8.4 squeeze 和 unsqueeze:")
tensor = torch.randn(1, 3, 1, 4)
print(f"  原张量 shape: {tensor.shape}")
print(f"  squeeze(): {tensor.squeeze().shape}")        # 移除所有大小为1的维度
print(f"  squeeze(0): {tensor.squeeze(0).shape}")      # 移除第0维（如果大小为1）

tensor = torch.randn(3, 4)
print(f"\n  原张量 shape: {tensor.shape}")
print(f"  unsqueeze(0): {tensor.unsqueeze(0).shape}")  # 在第0维增加一个维度
print(f"  unsqueeze(1): {tensor.unsqueeze(1).shape}")  # 在第1维增加一个维度
print(f"  unsqueeze(-1): {tensor.unsqueeze(-1).shape}")  # 在最后一维增加

# 8.5 transpose 和 permute
print("\n8.5 transpose 和 permute:")
tensor = torch.randn(2, 3, 4)
print(f"  原张量 shape: {tensor.shape}")
print(f"  transpose(0, 1): {tensor.transpose(0, 1).shape}")  # 交换第0和第1维
print(f"  permute(2, 1, 0): {tensor.permute(2, 1, 0).shape}")  # 按指定顺序重排

# 8.6 contiguous
print("\n8.6 contiguous:")
tensor = torch.randn(3, 4)
transposed = tensor.transpose(0, 1)
print(f"  转置后是否连续: {transposed.is_contiguous()}")
contiguous_tensor = transposed.contiguous()
print(f"  contiguous 后是否连续: {contiguous_tensor.is_contiguous()}")


# ============================================================
# 9. Tensor 拼接和分割
# ============================================================

print("\n" + "=" * 60)
print("9. Tensor 拼接和分割")
print("=" * 60)

# 9.1 cat (concatenate)
print("9.1 cat (拼接):")
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])

cat_dim0 = torch.cat([a, b], dim=0)
print(f"  cat dim=0:\n{cat_dim0}")

cat_dim1 = torch.cat([a, b], dim=1)
print(f"  cat dim=1:\n{cat_dim1}")

# 9.2 stack (堆叠)
print("\n9.2 stack (堆叠):")
stack_dim0 = torch.stack([a, b], dim=0)
print(f"  stack dim=0 shape: {stack_dim0.shape}")
print(f"  stack dim=0:\n{stack_dim0}")

stack_dim1 = torch.stack([a, b], dim=1)
print(f"  stack dim=1 shape: {stack_dim1.shape}")

# 9.3 split
print("\n9.3 split (分割):")
tensor = torch.arange(10)
splits = torch.split(tensor, 3)
print(f"  split(tensor, 3): {[list(s) for s in splits]}")

# 9.4 chunk
print("\n9.4 chunk (分块):")
tensor = torch.arange(10)
chunks = torch.chunk(tensor, 3)
print(f"  chunk(tensor, 3): {[list(c) for c in chunks]}")

# 9.5 unbind
print("\n9.5 unbind (解绑):")
tensor = torch.arange(6).reshape(2, 3)
print(f"  原张量:\n{tensor}")
unbinded = torch.unbind(tensor, dim=0)
print(f"  unbind dim=0: {[list(u) for u in unbinded]}")


# ============================================================
# 10. Tensor 克隆和复制
# ============================================================

print("\n" + "=" * 60)
print("10. Tensor 克隆和复制")
print("=" * 60)

original = torch.tensor([[1, 2, 3], [4, 5, 6]])

# 直接赋值（共享内存）
ref = original
ref[0, 0] = 100
print(f"直接赋值: original[0,0] = {original[0, 0]} (被修改了)")
original[0, 0] = 1  # 恢复

# clone（创建副本）
clone = original.clone()
clone[0, 0] = 100
print(f"clone: original[0,0] = {original[0, 0]} (未修改)")

# detach（分离梯度）
tensor_with_grad = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
detached = tensor_with_grad.detach()
print(f"\ndetach: requires_grad 从 {tensor_with_grad.requires_grad} 变为 {detached.requires_grad}")

# clone + detach
clone_detached = tensor_with_grad.clone().detach()
print(f"clone().detach(): requires_grad = {clone_detached.requires_grad}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Tensor 基础学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. Tensor 是 PyTorch 的核心数据结构
2. 支持多种创建方式：列表、NumPy、内置函数
3. 索引和切片与 NumPy 类似
4. reshape/view 可以改变形状
5. cat/stack 可以拼接张量
6. 与 NumPy 共享内存（注意！）

下一步：学习 02_tensor_operations.py 了解张量运算
    """)
