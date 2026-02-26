"""
优化器：更新模型参数
==================

本文件介绍 PyTorch 中常用的优化器。
运行方式：python 04_optimizers.py
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

print("=" * 60)
print("PyTorch 优化器")
print("=" * 60)


# ============================================================
# 1. 优化器简介
# ============================================================

print("\n" + "=" * 60)
print("1. 优化器简介")
print("=" * 60)

print("""
优化器的作用：
- 根据梯度更新模型参数
- 最小化损失函数
- 不同的优化器有不同的更新策略

常见优化器：
- SGD：随机梯度下降
- Momentum：带动量的 SGD
- Adam：自适应学习率
- AdamW：Adam + 权重衰减
""")


# ============================================================
# 2. SGD 优化器
# ============================================================

print("\n" + "=" * 60)
print("2. SGD 优化器")
print("=" * 60)

# 创建简单模型
model = nn.Linear(10, 1)

# 创建 SGD 优化器
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print(f"优化器类型: {type(optimizer).__name__}")
print(f"学习率: {optimizer.defaults['lr']}")

# 模拟训练步骤
x = torch.randn(32, 10)
y = torch.randn(32, 1)

# 前向传播
pred = model(x)
loss = nn.MSELoss()(pred, y)

# 反向传播
optimizer.zero_grad()  # 清零梯度
loss.backward()        # 计算梯度
optimizer.step()       # 更新参数

print(f"Loss: {loss.item():.4f}")

# SGD with Momentum
optimizer_momentum = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
print(f"\nSGD with Momentum: lr=0.01, momentum=0.9")


# ============================================================
# 3. Adam 优化器
# ============================================================

print("\n" + "=" * 60)
print("3. Adam 优化器")
print("=" * 60)

model = nn.Linear(10, 1)

# Adam 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print(f"优化器: {type(optimizer).__name__}")
print(f"学习率: {optimizer.defaults['lr']}")
print(f"betas: {optimizer.defaults['betas']}")
print(f"eps: {optimizer.defaults['eps']}")

# Adam 参数说明
print("""
Adam 参数：
- lr: 学习率（默认 0.001）
- betas: (β1, β2) 用于计算梯度的一阶和二阶矩估计
- eps: 数值稳定性项
- weight_decay: L2 正则化
""")

# AdamW（推荐用于 Transformer）
optimizer_w = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
print(f"\nAdamW: lr=0.001, weight_decay=0.01")


# ============================================================
# 4. 其他优化器
# ============================================================

print("\n" + "=" * 60)
print("4. 其他优化器")
print("=" * 60)

model = nn.Linear(10, 1)

# RMSprop
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01)
print(f"RMSprop: lr=0.01")

# Adagrad
optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01)
print(f"Adagrad: lr=0.01")

# Adadelta
optimizer = torch.optim.Adadelta(model.parameters())
print(f"Adadelta: 默认参数")


# ============================================================
# 5. 学习率调度器
# ============================================================

print("\n" + "=" * 60)
print("5. 学习率调度器")
print("=" * 60)

model = nn.Linear(10, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 5.1 StepLR：每 step_size 个 epoch 衰减 gamma
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

print("StepLR (step_size=10, gamma=0.1):")
for epoch in range(25):
    # 训练代码...
    scheduler.step()
    if epoch % 5 == 0:
        print(f"  Epoch {epoch}: lr = {optimizer.param_groups[0]['lr']:.6f}")

# 5.2 ExponentialLR：每个 epoch 按 gamma 衰减
print("\nExponentialLR (gamma=0.9):")
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

for epoch in range(5):
    print(f"  Epoch {epoch}: lr = {optimizer.param_groups[0]['lr']:.6f}")
    scheduler.step()

# 5.3 CosineAnnealingLR：余弦退火
print("\nCosineAnnealingLR (T_max=10):")
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

for epoch in range(11):
    print(f"  Epoch {epoch}: lr = {optimizer.param_groups[0]['lr']:.6f}")
    scheduler.step()

# 5.4 ReduceLROnPlateau：当指标不再改善时降低学习率
print("\nReduceLROnPlateau:")
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.1, patience=2
)

losses = [1.0, 0.9, 0.85, 0.84, 0.83, 0.83, 0.83]  # 模拟损失
for epoch, loss in enumerate(losses):
    scheduler.step(loss)
    print(f"  Epoch {epoch}: loss={loss:.2f}, lr={optimizer.param_groups[0]['lr']:.6f}")


# ============================================================
# 6. 优化器对比
# ============================================================

print("\n" + "=" * 60)
print("6. 优化器对比")
print("=" * 60)

# 定义目标函数：f(x) = (x - 3)^2 + (y + 2)^2
# 最小值在 (3, -2)

def quadratic(x):
    return (x[0] - 3) ** 2 + (x[1] + 2) ** 2

# 初始点
initial = torch.tensor([0.0, 0.0], requires_grad=True)

# 测试不同优化器
optimizers_config = {
    'SGD': torch.optim.SGD([initial.clone().detach().requires_grad_()], lr=0.1),
    'SGD+Momentum': torch.optim.SGD([initial.clone().detach().requires_grad_()], lr=0.1, momentum=0.9),
    'Adam': torch.optim.Adam([initial.clone().detach().requires_grad_()], lr=0.1),
    'RMSprop': torch.optim.RMSprop([initial.clone().detach().requires_grad_()], lr=0.1)
}

print("优化 50 步后的结果:")
for name, opt in optimizers_config.items():
    x = initial.clone().detach().requires_grad_()
    opt.param_groups[0]['params'][0] = x

    for _ in range(50):
        opt.zero_grad()
        loss = quadratic(x)
        loss.backward()
        opt.step()

    print(f"  {name:15s}: x = ({x[0].item():.4f}, {x[1].item():.4f}), loss = {loss.item():.6f}")

print(f"\n  理论最优解: x = (3.0000, -2.0000), loss = 0.000000")


# ============================================================
# 7. 参数组
# ============================================================

print("\n" + "=" * 60)
print("7. 参数组")
print("=" * 60)

# 不同层使用不同学习率
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 1)
)

# 为不同层设置不同学习率
optimizer = torch.optim.Adam([
    {'params': model[0].parameters(), 'lr': 0.001},      # 第一层
    {'params': model[2].parameters(), 'lr': 0.0005},     # 第二层
    {'params': model[4].parameters(), 'lr': 0.0001}      # 输出层
])

print("参数组学习率:")
for i, group in enumerate(optimizer.param_groups):
    print(f"  组 {i}: lr = {group['lr']}")


# ============================================================
# 8. 梯度裁剪
# ============================================================

print("\n" + "=" * 60)
print("8. 梯度裁剪")
print("=" * 60)

model = nn.Linear(10, 1)
x = torch.randn(32, 10)
y = torch.randn(32, 1)

# 前向传播
pred = model(x)
loss = nn.MSELoss()(pred, y)

# 反向传播
loss.backward()

# 查看梯度范数
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
print(f"梯度范数（裁剪后）: {total_norm:.4f}")

print("""
梯度裁剪方法：
- clip_grad_norm_: 按范数裁剪（常用）
- clip_grad_value_: 按值裁剪

作用：防止梯度爆炸，稳定训练
""")


# ============================================================
# 9. 优化器状态
# ============================================================

print("\n" + "=" * 60)
print("9. 优化器状态")
print("=" * 60)

model = nn.Linear(10, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 获取优化器状态
print("优化器状态字典:")
state_dict = optimizer.state_dict()
print(f"  state: {list(state_dict['state'].keys())}")
print(f"  param_groups: {len(state_dict['param_groups'])} 组")

# 保存和加载优化器状态
torch.save(optimizer.state_dict(), 'optimizer_state.pt')
optimizer.load_state_dict(torch.load('optimizer_state.pt', weights_only=True))
print("\n优化器状态保存和加载成功！")

import os
os.remove('optimizer_state.pt')


# ============================================================
# 10. 优化器选择指南
# ============================================================

print("\n" + "=" * 60)
print("10. 优化器选择指南")
print("=" * 60)

print("""
场景                    推荐优化器
───────────────────────────────────────
默认选择                Adam (lr=0.001)
CNN 图像分类            SGD + Momentum
Transformer/NLP         AdamW
RNN/序列模型            RMSprop
需要精细调参            SGD + Momentum
快速原型开发            Adam

学习率建议：
- Adam/AdamW: 0.001 (默认)
- SGD: 0.01 - 0.1
- 配合学习率调度器使用

常见问题：
1. 训练不收敛 → 降低学习率
2. 训练太慢 → 提高学习率
3. 梯度爆炸 → 使用梯度裁剪
4. 过拟合 → 增加权重衰减
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("优化器学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. SGD + Momentum 适合精细调参
2. Adam 是最常用的优化器
3. AdamW 适合 Transformer
4. 使用学习率调度器提升效果
5. 梯度裁剪防止梯度爆炸

下一步：学习 05_training_loop.py 了解完整训练流程
    """)
