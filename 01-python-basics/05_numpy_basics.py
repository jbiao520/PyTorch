"""
NumPy 基础操作
=============

本文件介绍 NumPy 的基本操作，为 PyTorch 学习打下基础。
PyTorch 的张量操作与 NumPy 非常相似。
运行方式：python 05_numpy_basics.py
"""

import numpy as np

print("=" * 60)
print("NumPy 基础操作")
print("=" * 60)


# ============================================================
# 1. NumPy 简介
# ============================================================

print("\n" + "=" * 60)
print("1. NumPy 简介")
print("=" * 60)

print("""
NumPy 是 Python 数值计算的基础库：
- 提供高效的多维数组对象 ndarray
- 支持大量的维度数组与矩阵运算
- 是 PyTorch、TensorFlow 等深度学习框架的基础

安装：pip install numpy
导入：import numpy as np
""")

print(f"NumPy 版本: {np.__version__}")


# ============================================================
# 2. 创建数组
# ============================================================

print("\n" + "=" * 60)
print("2. 创建数组")
print("=" * 60)

# 从列表创建
arr1 = np.array([1, 2, 3, 4, 5])
print(f"从列表创建: {arr1}, 类型: {type(arr1)}")

# 二维数组（矩阵）
arr2 = np.array([[1, 2, 3], [4, 5, 6]])
print(f"二维数组:\n{arr2}")

# 特殊数组
zeros = np.zeros((3, 4))       # 全零数组
ones = np.ones((2, 3))         # 全一数组
empty = np.empty((2, 2))       # 空数组（未初始化）
full = np.full((2, 3), 7)      # 填充数组

print(f"\nzeros(3, 4):\n{zeros}")
print(f"\nones(2, 3):\n{ones}")
print(f"\nfull(2, 3, 7):\n{full}")

# 序列数组
range_arr = np.arange(0, 10, 2)    # 类似 range
linspace_arr = np.linspace(0, 1, 5)  # 等间距

print(f"\narange(0, 10, 2): {range_arr}")
print(f"linspace(0, 1, 5): {linspace_arr}")

# 随机数组
np.random.seed(42)  # 设置随机种子
rand_arr = np.random.rand(3, 3)     # [0, 1) 均匀分布
randn_arr = np.random.randn(3, 3)   # 标准正态分布
randint_arr = np.random.randint(0, 10, (3, 3))  # 整数

print(f"\nrandom.rand(3, 3):\n{rand_arr}")
print(f"\nrandom.randint(0, 10, (3, 3)):\n{randint_arr}")


# ============================================================
# 3. 数组属性
# ============================================================

print("\n" + "=" * 60)
print("3. 数组属性")
print("=" * 60)

arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])

print(f"数组:\n{arr}")
print(f"维度 (ndim): {arr.ndim}")
print(f"形状 (shape): {arr.shape}")
print(f"元素总数 (size): {arr.size}")
print(f"元素类型 (dtype): {arr.dtype}")
print(f"每个元素大小 (itemsize): {arr.itemsize} bytes")


# ============================================================
# 4. 数据类型
# ============================================================

print("\n" + "=" * 60)
print("4. 数据类型")
print("=" * 60)

# 指定数据类型
arr_int = np.array([1, 2, 3], dtype=np.int32)
arr_float = np.array([1, 2, 3], dtype=np.float32)
arr_complex = np.array([1, 2, 3], dtype=np.complex64)

print(f"int32: {arr_int.dtype}")
print(f"float32: {arr_float.dtype}")
print(f"complex64: {arr_complex.dtype}")

# 类型转换
arr = np.array([1.5, 2.7, 3.9])
arr_int = arr.astype(np.int32)  # 截断小数
print(f"\n原数组: {arr}")
print(f"转换为 int32: {arr_int}")


# ============================================================
# 5. 数组索引和切片
# ============================================================

print("\n" + "=" * 60)
print("5. 数组索引和切片")
print("=" * 60)

arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print(f"数组:\n{arr}")

# 基本索引
print(f"\narr[0, 1]: {arr[0, 1]}")      # 第一行第二列
print(f"arr[2, 3]: {arr[2, 3]}")      # 第三行第四列

# 行切片
print(f"\narr[0]: {arr[0]}")           # 第一行
print(f"arr[1:]:\n{arr[1:]}")         # 第二行及以后

# 列切片
print(f"\narr[:, 0]: {arr[:, 0]}")     # 第一列
print(f"arr[:, 1:3]:\n{arr[:, 1:3]}")  # 第二、三列

# 组合切片
print(f"\narr[0:2, 1:3]:\n{arr[0:2, 1:3]}")  # 前两行的第二、三列

# 使用数组索引
rows = np.array([0, 2])
cols = np.array([1, 3])
print(f"\narr[rows, cols]: {arr[rows, cols]}")  # (0,1) 和 (2,3)

# 布尔索引
arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
mask = arr > 5
print(f"\n布尔索引 (arr > 5): {arr[mask]}")

# 花式索引
arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"\n花式索引 arr[[0, 2], [1, 2]]: {arr[[0, 2], [1, 2]]}")  # (0,1) 和 (2,2)


# ============================================================
# 6. 数组形状操作
# ============================================================

print("\n" + "=" * 60)
print("6. 数组形状操作")
print("=" * 60)

# reshape
arr = np.arange(12)
print(f"原数组: {arr}")

reshaped = arr.reshape(3, 4)
print(f"reshape(3, 4):\n{reshaped}")

# -1 自动计算
reshaped_auto = arr.reshape(3, -1)
print(f"reshape(3, -1):\n{reshaped_auto}")

# flatten 和 ravel
flat = reshaped.flatten()  # 返回副本
ravel_arr = reshaped.ravel()  # 返回视图（如果可能）
print(f"\nflatten: {flat}")
print(f"ravel: {ravel_arr}")

# 转置
print(f"\n转置:\n{reshaped.T}")

# 升维和降维
arr = np.array([1, 2, 3])
print(f"\n原数组 shape: {arr.shape}")
print(f"newaxis 后 shape: {arr[:, np.newaxis].shape}")
print(f"squeeze 后 shape: {arr[:, np.newaxis].squeeze().shape}")

# 堆叠
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(f"\nvstack:\n{np.vstack([a, b])}")
print(f"\nhstack:\n{np.hstack([a, b])}")


# ============================================================
# 7. 数组运算
# ============================================================

print("\n" + "=" * 60)
print("7. 数组运算")
print("=" * 60)

# 元素级运算
a = np.array([1, 2, 3, 4])
b = np.array([5, 6, 7, 8])

print(f"a = {a}, b = {b}")
print(f"a + b = {a + b}")
print(f"a - b = {a - b}")
print(f"a * b = {a * b}")  # 元素级乘法
print(f"a / b = {a / b}")
print(f"a ** 2 = {a ** 2}")

# 标量运算
print(f"\na * 2 = {a * 2}")
print(f"a + 10 = {a + 10}")

# 比较运算
print(f"\na > 2 = {a > 2}")
print(f"a == b = {a == b}")

# 数学函数
arr = np.array([0, 30, 45, 60, 90])
print(f"\n角度: {arr}")
print(f"sin: {np.sin(np.radians(arr))}")

arr = np.array([1, 2, 3, 4, 5])
print(f"\nexp: {np.exp(arr)}")
print(f"log: {np.log(arr)}")
print(f"sqrt: {np.sqrt(arr)}")


# ============================================================
# 8. 广播 (Broadcasting)
# ============================================================

print("\n" + "=" * 60)
print("8. 广播 (Broadcasting)")
print("=" * 60)

print("""
广播规则：
1. 两个数组维度从右向左比较
2. 维度相等或其中一个为 1 时可以广播
3. 缺失的维度被视为 1
""")

# 示例 1
a = np.array([[1, 2, 3], [4, 5, 6]])  # shape: (2, 3)
b = np.array([10, 20, 30])             # shape: (3,)

print(f"a shape: {a.shape}, b shape: {b.shape}")
print(f"a + b:\n{a + b}")

# 示例 2
a = np.array([[1], [2], [3]])  # shape: (3, 1)
b = np.array([10, 20, 30])     # shape: (3,)

print(f"\na shape: {a.shape}, b shape: {b.shape}")
print(f"a + b:\n{a + b}")


# ============================================================
# 9. 聚合函数
# ============================================================

print("\n" + "=" * 60)
print("9. 聚合函数")
print("=" * 60)

arr = np.array([[1, 2, 3], [4, 5, 6]])
print(f"数组:\n{arr}")

print(f"\n全局:")
print(f"  sum: {arr.sum()}")
print(f"  mean: {arr.mean()}")
print(f"  max: {arr.max()}")
print(f"  min: {arr.min()}")
print(f"  std: {arr.std():.4f}")

print(f"\n按轴聚合:")
print(f"  sum(axis=0): {arr.sum(axis=0)}")  # 按列
print(f"  sum(axis=1): {arr.sum(axis=1)}")  # 按行
print(f"  mean(axis=0): {arr.mean(axis=0)}")

# argmax/argmin
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
print(f"\n数组: {arr}")
print(f"argmax: {arr.argmax()} (值为 {arr[arr.argmax()]})")
print(f"argmin: {arr.argmin()} (值为 {arr[arr.argmin()]})")


# ============================================================
# 10. 线性代数
# ============================================================

print("\n" + "=" * 60)
print("10. 线性代数")
print("=" * 60)

# 矩阵乘法
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

print(f"a:\n{a}")
print(f"b:\n{b}")

# 元素级乘法 vs 矩阵乘法
print(f"\n元素级乘法 (a * b):\n{a * b}")
print(f"\n矩阵乘法 (a @ b):\n{a @ b}")
print(f"\n矩阵乘法 (np.matmul):\n{np.matmul(a, b)}")
print(f"\n矩阵乘法 (np.dot):\n{np.dot(a, b)}")

# 矩阵运算
arr = np.array([[1, 2], [3, 4]])
print(f"\n数组:\n{arr}")
print(f"行列式: {np.linalg.det(arr)}")
print(f"逆矩阵:\n{np.linalg.inv(arr)}")
print(f"特征值: {np.linalg.eigvals(arr)}")

# 解线性方程组
# 2x + y = 5
# 3x + 2y = 8
A = np.array([[2, 1], [3, 2]])
b = np.array([5, 8])
x = np.linalg.solve(A, b)
print(f"\n解线性方程组: x = {x}")


# ============================================================
# 11. NumPy 与 PyTorch 对比
# ============================================================

print("\n" + "=" * 60)
print("11. NumPy 与 PyTorch 对比")
print("=" * 60)

print("""
NumPy 和 PyTorch 的操作非常相似：

| 操作 | NumPy | PyTorch |
|------|-------|---------|
| 创建数组 | np.array([1,2,3]) | torch.tensor([1,2,3]) |
| 全零 | np.zeros((3,4)) | torch.zeros(3,4) |
| 全一 | np.ones((3,4)) | torch.ones(3,4) |
| 随机 | np.random.rand(3,4) | torch.rand(3,4) |
| 形状 | arr.shape | tensor.shape |
| 重塑 | arr.reshape(3,4) | tensor.reshape(3,4) |
| 转置 | arr.T | tensor.t() |
| 矩阵乘法 | np.matmul(a,b) 或 a@b | torch.mm(a,b) 或 a@b |
| 求和 | arr.sum() | tensor.sum() |
| 均值 | arr.mean() | tensor.mean() |

主要区别：
1. PyTorch 支持 GPU 加速
2. PyTorch 支持自动求导
3. PyTorch 专为深度学习设计
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("NumPy 基础学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. ndarray 是 NumPy 的核心数据结构
2. 支持多种创建数组的方式
3. 切片和索引功能强大
4. 广播机制让不同形状的数组可以运算
5. 聚合函数支持按轴操作
6. 线性代数功能完善
7. 与 PyTorch 操作高度相似

下一步：学习 02-pytorch-fundamentals 开始 PyTorch 之旅！
    """)
