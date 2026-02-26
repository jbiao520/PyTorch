"""
PyTorch 自动求导：Autograd 机制
==============================

本文件介绍 PyTorch 的自动求导系统，这是深度学习的核心。
运行方式：python 03_autograd.py
"""

import torch

print("=" * 60)
print("PyTorch 自动求导 (Autograd)")
print("=" * 60)


# ============================================================
# 1. 什么是自动求导？
# ============================================================

print("\n" + "=" * 60)
print("1. 什么是自动求导？")
print("=" * 60)

print("""
Autograd 是 PyTorch 的自动微分引擎，它能够：
- 自动追踪张量上的所有操作
- 自动计算梯度（反向传播）
- 构建计算图（动态图）

为什么重要？
- 深度学习需要计算梯度来更新模型参数
- 手动计算梯度非常复杂且容易出错
- Autograd 让我们可以专注于模型设计
""")


# ============================================================
# 2. requires_grad 基础
# ============================================================

print("\n" + "=" * 60)
print("2. requires_grad 基础")
print("=" * 60)

# 创建需要梯度的张量
x = torch.tensor([2.0, 3.0], requires_grad=True)
print(f"x = {x}")
print(f"x.requires_grad = {x.requires_grad}")

# 创建不需要梯度的张量
y = torch.tensor([1.0, 2.0])
print(f"\ny = {y}")
print(f"y.requires_grad = {y.requires_grad}")

# 后续设置 requires_grad
y.requires_grad_(True)
print(f"设置后 y.requires_grad = {y.requires_grad}")

# 通过操作创建的张量
z = x * 2 + y
print(f"\nz = x * 2 + y")
print(f"z = {z}")
print(f"z.requires_grad = {z.requires_grad}")  # True，因为 x 需要梯度


# ============================================================
# 3. 计算图和反向传播
# ============================================================

print("\n" + "=" * 60)
print("3. 计算图和反向传播")
print("=" * 60)

# 简单示例：y = x^2，求 dy/dx
x = torch.tensor([3.0], requires_grad=True)
print(f"x = {x}")

# 前向传播
y = x ** 2
print(f"y = x^2 = {y}")

# 反向传播
y.backward()
print(f"dy/dx = {x.grad}")  # 应该是 2x = 6

# 更复杂的示例
print("\n--- 更复杂的示例 ---")
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([3.0], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)

print(f"x = {x}, w = {w}, b = {b}")

# 前向传播: y = w * x + b
y = w * x + b
print(f"y = w * x + b = {y}")

# 计算 loss: loss = (y - 10)^2
target = torch.tensor([10.0])
loss = (y - target) ** 2
print(f"loss = (y - 10)^2 = {loss}")

# 反向传播
loss.backward()

print(f"\n梯度:")
print(f"  d_loss/d_x = {x.grad}")    # 2*(w*x+b-10)*w = 2*(6+1-10)*3 = -18
print(f"  d_loss/d_w = {w.grad}")    # 2*(w*x+b-10)*x = 2*(6+1-10)*2 = -12
print(f"  d_loss/d_b = {b.grad}")    # 2*(w*x+b-10) = 2*(6+1-10) = -6


# ============================================================
# 4. 梯度累积问题
# ============================================================

print("\n" + "=" * 60)
print("4. 梯度累积问题")
print("=" * 60)

x = torch.tensor([2.0], requires_grad=True)

# 第一次计算
y = x ** 2
y.backward()
print(f"第一次 backward: x.grad = {x.grad}")

# 第二次计算（梯度会累积！）
y = x ** 2
y.backward()
print(f"第二次 backward: x.grad = {x.grad}")  # 变成 8 了！

# 正确做法：每次 backward 前清零梯度
x.grad.zero_()
y = x ** 2
y.backward()
print(f"清零后 backward: x.grad = {x.grad}")


# ============================================================
# 5. 阻止梯度追踪
# ============================================================

print("\n" + "=" * 60)
print("5. 阻止梯度追踪")
print("=" * 60)

x = torch.tensor([2.0], requires_grad=True)

# 方法1：torch.no_grad()
print("方法1: torch.no_grad()")
with torch.no_grad():
    y = x ** 2
    print(f"  y = {y}")
    print(f"  y.requires_grad = {y.requires_grad}")

# 方法2：.detach()
print("\n方法2: .detach()")
y = x ** 2
y_detached = y.detach()
print(f"  y.requires_grad = {y.requires_grad}")
print(f"  y_detached.requires_grad = {y_detached.requires_grad}")

# 方法3：requires_grad_(False)
print("\n方法3: requires_grad_(False)")
x_temp = torch.tensor([2.0], requires_grad=True)
x_temp.requires_grad_(False)
print(f"  x_temp.requires_grad = {x_temp.requires_grad}")


# ============================================================
# 6. 计算图细节
# ============================================================

print("\n" + "=" * 60)
print("6. 计算图细节")
print("=" * 60)

x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# 构建计算图
a = x + y          # a = 5
b = a * x          # b = 10
c = b ** 2         # c = 100

print(f"x = {x}, y = {y}")
print(f"a = x + y = {a}")
print(f"b = a * x = {b}")
print(f"c = b^2 = {c}")

# 查看计算图
print(f"\n计算图信息:")
print(f"  c.grad_fn: {c.grad_fn}")
print(f"  b.grad_fn: {b.grad_fn}")
print(f"  a.grad_fn: {a.grad_fn}")

# 反向传播
c.backward()
print(f"\n梯度:")
print(f"  dc/dx = {x.grad}")  # 应该是 100
print(f"  dc/dy = {y.grad}")  # 应该是 40


# ============================================================
# 7. 非标量输出的反向传播
# ============================================================

print("\n" + "=" * 60)
print("7. 非标量输出的反向传播")
print("=" * 60)

# 当输出不是标量时，需要提供 gradient 参数
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2

print(f"x = {x}")
print(f"y = x^2 = {y}")

# 方法1：先求和再 backward
y.sum().backward()
print(f"\n方法1: y.sum().backward()")
print(f"  x.grad = {x.grad}")

# 方法2：提供 gradient 参数
x.grad.zero_()
gradient = torch.tensor([1.0, 1.0, 1.0])
y = x ** 2  # 重新计算
y.backward(gradient)
print(f"\n方法2: y.backward([1,1,1])")
print(f"  x.grad = {x.grad}")


# ============================================================
# 8. retain_graph
# ============================================================

print("\n" + 60)
print("8. retain_graph（保留计算图）")
print("=" * 60)

x = torch.tensor([2.0], requires_grad=True)
y = x ** 2

# 默认情况下，backward 后计算图会被释放
y.backward()
print(f"第一次 backward 成功")

# 再次 backward 会报错（除非重新构建计算图）
y = x ** 2  # 重新构建
y.backward()
print(f"重新构建后 backward 成功")

# 使用 retain_graph=True 保留计算图
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.backward(retain_graph=True)
print(f"\nretain_graph=True 后第一次 backward 成功")
y.backward()
print(f"retain_graph=True 后第二次 backward 成功")


# ============================================================
# 9. 梯度检查
# ============================================================

print("\n" + "=" * 60)
print("9. 梯度检查 (torch.autograd.gradcheck)")
print("=" * 60)

# gradcheck 用于验证梯度计算是否正确
def simple_func(x):
    return x ** 2

# 数值梯度 vs 解析梯度
x = torch.tensor([2.0], requires_grad=True, dtype=torch.float64)
result = torch.autograd.gradcheck(simple_func, x, eps=1e-6)
print(f"gradcheck(simple_func, x) = {result}")  # True


# ============================================================
# 10. 实际应用：简单的梯度下降
# ============================================================

print("\n" + "=" * 60)
print("10. 实际应用：简单的梯度下降")
print("=" * 60)

# 目标：找到 f(x) = (x - 3)^2 的最小值
# 理论上最小值在 x = 3 处

# 初始化
x = torch.tensor([0.0], requires_grad=True)
learning_rate = 0.1

print(f"初始 x = {x.item()}")
print(f"目标：找到 (x - 3)^2 的最小值（x = 3）")
print(f"\n梯度下降过程:")

for i in range(10):
    # 前向传播
    loss = (x - 3) ** 2

    # 反向传播
    loss.backward()

    # 更新参数（使用梯度下降）
    with torch.no_grad():
        x -= learning_rate * x.grad
        x.grad.zero_()  # 清零梯度

    print(f"  步骤 {i+1}: x = {x.item():.4f}, loss = {loss.item():.4f}")

print(f"\n最终结果: x = {x.item():.4f} (目标: 3.0)")


# ============================================================
# 11. 计算图可视化
# ============================================================

print("\n" + "=" * 60)
print("11. 计算图可视化")
print("=" * 60)

print("""
可以使用 torchviz 或 TensorBoard 可视化计算图：

# 安装 torchviz
pip install torchviz

# 使用示例
from torchviz import make_dot

x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 2 * x + 1
make_dot(y, params={'x': x}).render("graph", format="png")
""")


# ============================================================
# 12. 常见问题和解决方案
# ============================================================

print("\n" + "=" * 60)
print("12. 常见问题和解决方案")
print("=" * 60)

print("""
Q1: 梯度变成 None？
A: 检查是否忘记设置 requires_grad=True

Q2: 梯度累积导致结果不正确？
A: 每次 backward 前使用 optimizer.zero_grad() 或 x.grad.zero_()

Q3: 内存不足？
A: 使用 with torch.no_grad() 包裹不需要梯度的代码块

Q4: 想要获取中间变量的梯度？
A: 使用 retain_grad() 或 hook

Q5: inplace 操作导致错误？
A: 避免使用 inplace 操作（如 +=, *=），或使用 .clone()
""")

# retain_grad 示例
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.retain_grad()  # 保留中间变量 y 的梯度
z = y ** 2
z.backward()
print(f"中间变量 y 的梯度: {y.grad}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("自动求导学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. requires_grad=True 开启梯度追踪
2. backward() 计算梯度
3. 梯度会累积，需要手动清零
4. torch.no_grad() 阻止梯度追踪
5. .detach() 分离张量

Autograd 是 PyTorch 深度学习的核心，务必理解！

下一步：学习 04_device_management.py 了解 CPU/GPU 管理
    """)
