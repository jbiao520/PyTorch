"""
PyTorch 张量运算：数学运算和广播
===============================

本文件介绍 PyTorch 的张量运算，包括数学运算和广播机制。
运行方式：python 02_tensor_operations.py
"""

import torch

print("=" * 60)
print("PyTorch 张量运算")
print("=" * 60)


# ============================================================
# 1. 元素级运算
# ============================================================

print("\n" + "=" * 60)
print("1. 元素级运算")
print("=" * 60)

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print(f"a = {a}")
print(f"b = {b}")

# 基本运算
print(f"\n基本运算:")
print(f"  a + b = {a + b}")
print(f"  a - b = {a - b}")
print(f"  a * b = {a * b}")   # 元素级乘法
print(f"  a / b = {a / b}")
print(f"  a ** b = {a ** b}")  # 幂运算
print(f"  a // b = {a // b}")  # 整除
print(f"  a % b = {a % b}")    # 取模

# 与标量运算
print(f"\n与标量运算:")
print(f"  a + 10 = {a + 10}")
print(f"  a * 2 = {a * 2}")
print(f"  a ** 2 = {a ** 2}")

# 三角函数
print(f"\n三角函数:")
angles = torch.tensor([0.0, 30.0, 45.0, 60.0, 90.0])
angles_rad = torch.deg2rad(angles)  # 转弧度
print(f"  sin({angles[1].item()}°) = {torch.sin(angles_rad[1]):.4f}")
print(f"  cos({angles[2].item()}°) = {torch.cos(angles_rad[2]):.4f}")

# 指数和对数
print(f"\n指数和对数:")
x = torch.tensor([1.0, 2.0, 3.0])
print(f"  exp({x}) = {torch.exp(x)}")
print(f"  log({x}) = {torch.log(x)}")        # 自然对数
print(f"  log10({x}) = {torch.log10(x)}")    # 以10为底
print(f"  log2({x}) = {torch.log2(x)}")      # 以2为底

# 其他数学函数
print(f"\n其他函数:")
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"  abs({x}) = {torch.abs(x)}")
print(f"  sign({x}) = {torch.sign(x)}")
print(f"  sqrt(abs({x})) = {torch.sqrt(torch.abs(x))}")


# ============================================================
# 2. 比较运算
# ============================================================

print("\n" + "=" * 60)
print("2. 比较运算")
print("=" * 60)

a = torch.tensor([1, 2, 3, 4, 5])
b = torch.tensor([1, 2, 4, 4, 6])

print(f"a = {a}")
print(f"b = {b}")

print(f"\n比较运算:")
print(f"  a == b: {a == b}")
print(f"  a != b: {a != b}")
print(f"  a > b: {a > b}")
print(f"  a < b: {a < b}")
print(f"  a >= b: {a >= b}")
print(f"  a <= b: {a <= b}")

# torch.equal 判断两个张量是否完全相等
print(f"\ntorch.equal(a, b): {torch.equal(a, b)}")
print(f"torch.equal(a, a): {torch.equal(a, a)}")

# torch.allclose 判断是否近似相等（考虑浮点误差）
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([1.0000001, 2.0000001, 3.0000001])
print(f"\ntorch.allclose(x, y): {torch.allclose(x, y)}")


# ============================================================
# 3. 归约运算（聚合）
# ============================================================

print("\n" + "=" * 60)
print("3. 归约运算（聚合）")
print("=" * 60)

tensor = torch.tensor([[1, 2, 3, 4],
                       [5, 6, 7, 8],
                       [9, 10, 11, 12]], dtype=torch.float32)

print(f"张量:\n{tensor}")

# 全局归约
print(f"\n全局归约:")
print(f"  sum(): {tensor.sum()}")
print(f"  mean(): {tensor.mean()}")
print(f"  max(): {tensor.max()}")
print(f"  min(): {tensor.min()}")
print(f"  std(): {tensor.std():.4f}")
print(f"  var(): {tensor.var():.4f}")
print(f"  prod(): {tensor.prod()}")      # 乘积
print(f"  numel(): {tensor.numel()}")   # 元素个数

# 按轴归约
print(f"\n按轴归约:")
print(f"  sum(dim=0): {tensor.sum(dim=0)}")    # 按列求和
print(f"  sum(dim=1): {tensor.sum(dim=1)}")    # 按行求和
print(f"  mean(dim=0): {tensor.mean(dim=0)}")  # 按列求均值
print(f"  mean(dim=1): {tensor.mean(dim=1)}")  # 按行求均值

# max/min 返回值和索引
print(f"\nmax/min 返回值和索引:")
values, indices = tensor.max(dim=1)
print(f"  max(dim=1): values={values}, indices={indices}")

values, indices = tensor.min(dim=0)
print(f"  min(dim=0): values={values}, indices={indices}")

# argmax/argmin
print(f"\nargmax/argmin:")
print(f"  argmax(): {tensor.argmax()}")        # 全局最大值的扁平索引
print(f"  argmax(dim=1): {tensor.argmax(dim=1)}")  # 每行最大值的列索引

# cumsum/cumprod（累积）
print(f"\ncumsum/cumprod:")
tensor_1d = torch.tensor([1, 2, 3, 4, 5])
print(f"  cumsum({tensor_1d}): {torch.cumsum(tensor_1d, dim=0)}")
print(f"  cumprod({tensor_1d}): {torch.cumprod(tensor_1d, dim=0)}")


# ============================================================
# 4. 矩阵运算
# ============================================================

print("\n" + "=" * 60)
print("4. 矩阵运算")
print("=" * 60)

A = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
B = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)

print(f"A:\n{A}")
print(f"B:\n{B}")

# 矩阵乘法
print(f"\n矩阵乘法:")
print(f"  A @ B (矩阵乘法):\n{A @ B}")
print(f"  torch.mm(A, B):\n{torch.mm(A, B)}")
print(f"  torch.matmul(A, B):\n{torch.matmul(A, B)}")

# 元素级乘法 vs 矩阵乘法
print(f"\n元素级乘法 vs 矩阵乘法:")
print(f"  A * B (元素级):\n{A * B}")
print(f"  A @ B (矩阵乘法):\n{A @ B}")

# 转置
print(f"\n转置:")
print(f"  A.T:\n{A.T}")
print(f"  torch.t(A):\n{torch.t(A)}")

# 高维张量的转置
tensor_3d = torch.randn(2, 3, 4)
print(f"\n3D 张量 shape: {tensor_3d.shape}")
print(f"  transpose(1, 2) shape: {tensor_3d.transpose(1, 2).shape}")
print(f"  permute(2, 1, 0) shape: {tensor_3d.permute(2, 1, 0).shape}")

# 矩阵的逆和行列式
print(f"\n矩阵的逆和行列式:")
print(f"  det(A): {torch.det(A)}")
print(f"  inverse(A):\n{torch.inverse(A)}")

# 验证逆矩阵
print(f"  A @ inverse(A) (应接近单位矩阵):\n{A @ torch.inverse(A)}")


# ============================================================
# 5. 向量运算
# ============================================================

print("\n" + "=" * 60)
print("5. 向量运算")
print("=" * 60)

# 点积
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print(f"a = {a}")
print(f"b = {b}")

# 点积
dot = torch.dot(a, b)
print(f"\n点积:")
print(f"  torch.dot(a, b) = {dot}")
print(f"  (a * b).sum() = {(a * b).sum()}")

# 向量范数
print(f"\n向量范数:")
print(f"  L1 范数: {torch.norm(a, p=1)}")
print(f"  L2 范数: {torch.norm(a, p=2)}")
print(f"  无穷范数: {torch.norm(a, p=float('inf'))}")

# 外积
print(f"\n外积:")
outer = torch.outer(a, b)
print(f"  torch.outer(a, b):\n{outer}")


# ============================================================
# 6. 批量矩阵运算
# ============================================================

print("\n" + "=" * 60)
print("6. 批量矩阵运算")
print("=" * 60)

# 批量矩阵乘法 (Batch Matrix Multiplication)
A = torch.randn(3, 2, 4)  # 3 个 2x4 矩阵
B = torch.randn(3, 4, 5)  # 3 个 4x5 矩阵

print(f"A shape: {A.shape} (3 个 2x4 矩阵)")
print(f"B shape: {B.shape} (3 个 4x5 矩阵)")

# bmm: 批量矩阵乘法
result = torch.bmm(A, B)
print(f"torch.bmm(A, B) shape: {result.shape} (3 个 2x5 矩阵)")

# matmul 也支持批量
result2 = torch.matmul(A, B)
print(f"torch.matmul(A, B) shape: {result2.shape}")


# ============================================================
# 7. 广播机制 (Broadcasting)
# ============================================================

print("\n" + "=" * 60)
print("7. 广播机制")
print("=" * 60)

print("""
广播规则：
1. 从右向左比较维度
2. 维度相等，或其中一个为 1，或其中一个不存在
3. 缺失的维度视为 1
""")

# 示例 1: (3, 4) + (4,)
A = torch.ones(3, 4)
b = torch.tensor([1, 2, 3, 4])
print(f"A shape: {A.shape}")
print(f"b shape: {b.shape}")
print(f"A + b shape: {(A + b).shape}")
print(f"结果第一行: {(A + b)[0]}")

# 示例 2: (3, 1) + (1, 4)
A = torch.ones(3, 1)
B = torch.ones(1, 4) * 2
print(f"\nA shape: {A.shape}")
print(f"B shape: {B.shape}")
print(f"A + B shape: {(A + B).shape}")
print(f"结果:\n{A + B}")

# 示例 3: (2, 3, 4) + (4,)
A = torch.ones(2, 3, 4)
b = torch.tensor([1, 2, 3, 4])
print(f"\nA shape: {A.shape}")
print(f"b shape: {b.shape}")
print(f"A + b shape: {(A + b).shape}")

# 使用 expand 手动扩展
a = torch.tensor([1, 2, 3])
print(f"\n手动扩展:")
print(f"  原 shape: {a.shape}")
expanded = a.expand(2, 3)  # 扩展为 2x3
print(f"  expand(2, 3):\n{expanded}")

# unsqueeze + expand
a = torch.tensor([1, 2, 3])
expanded = a.unsqueeze(0).expand(2, 3)
print(f"\n  unsqueeze(0).expand(2, 3):\n{expanded}")


# ============================================================
# 8. 原地操作 (In-place Operations)
# ============================================================

print("\n" + "=" * 60)
print("8. 原地操作")
print("=" * 60)

print("""
原地操作以 _ 结尾，直接修改张量而不创建新张量。
优点：节省内存
缺点：可能影响梯度计算，不推荐在自动求导中使用
""")

x = torch.tensor([1.0, 2.0, 3.0])
print(f"原张量: {x}")

# 原地加法
x.add_(1)
print(f"add_(1) 后: {x}")

# 原地乘法
x.mul_(2)
print(f"mul_(2) 后: {x}")

# 其他原地操作
x = torch.tensor([1.0, 2.0, 3.0])
x.zero_()
print(f"zero_() 后: {x}")

x = torch.tensor([1.0, 2.0, 3.0])
x.fill_(10)
print(f"fill_(10) 后: {x}")


# ============================================================
# 9. 常用数学函数汇总
# ============================================================

print("\n" + "=" * 60)
print("9. 常用数学函数汇总")
print("=" * 60)

x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

print(f"输入: {x}")
print(f"\n幂函数:")
print(f"  sqrt: {torch.sqrt(x)}")
print(f"  rsqrt: {torch.rsqrt(x)}")      # 1/sqrt(x)
print(f"  square: {torch.square(x)}")
print(f"  pow(x, 3): {torch.pow(x, 3)}")

print(f"\n指数对数:")
print(f"  exp: {torch.exp(x)}")
print(f"  expm1: {torch.expm1(x)}")       # exp(x) - 1
print(f"  log: {torch.log(x)}")
print(f"  log1p: {torch.log1p(x)}")       # log(1 + x)

print(f"\n取整:")
x = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
print(f"  输入: {x}")
print(f"  floor: {torch.floor(x)}")       # 向下取整
print(f"  ceil: {torch.ceil(x)}")        # 向上取整
print(f"  round: {torch.round(x)}")      # 四舍五入
print(f"  trunc: {torch.trunc(x)}")      # 截断
print(f"  frac: {torch.frac(x)}")        # 小数部分

print(f"\n截断:")
x = torch.tensor([-1.5, -0.5, 0.5, 1.5])
print(f"  输入: {x}")
print(f"  clamp(-1, 1): {torch.clamp(x, -1, 1)}")  # 限制范围


# ============================================================
# 10. 逻辑运算
# ============================================================

print("\n" + "=" * 60)
print("10. 逻辑运算")
print("=" * 60)

a = torch.tensor([True, True, False, False])
b = torch.tensor([True, False, True, False])

print(f"a = {a}")
print(f"b = {b}")
print(f"  a & b: {a & b}")    # 与
print(f"  a | b: {a | b}")    # 或
print(f"  a ^ b: {a ^ b}")    # 异或
print(f"  ~a: {~a}")          # 非

# all / any
print(f"\n  all(a): {a.all()}")
print(f"  any(a): {a.any()}")

# 条件选择
x = torch.tensor([1, 2, 3, 4, 5])
y = torch.tensor([10, 20, 30, 40, 50])
condition = x > 3

print(f"\ntorch.where:")
print(f"  x: {x}")
print(f"  y: {y}")
print(f"  condition: {condition}")
print(f"  where(condition, x, y): {torch.where(condition, x, y)}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("张量运算学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 元素级运算：+, -, *, /, **
2. 归约运算：sum, mean, max, min, std, var
3. 矩阵运算：@, mm, matmul, bmm
4. 广播机制：自动扩展不同形状的张量
5. 原地操作：以 _ 结尾，直接修改张量

下一步：学习 03_autograd.py 了解自动求导机制
    """)
