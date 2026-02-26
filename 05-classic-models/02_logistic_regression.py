"""
逻辑回归：二分类入门
===================

本文件实现逻辑回归进行二分类。
运行方式：python 02_logistic_regression.py
"""

import torch
import torch.nn as nn
import torch.optim as optim

print("=" * 60)
print("逻辑回归")
print("=" * 60)


# ============================================================
# 1. 问题定义
# ============================================================

print("\n" + "=" * 60)
print("1. 问题定义")
print("=" * 60)

print("""
逻辑回归用于二分类问题：
- 输出是概率（0-1之间）
- 使用 Sigmoid 激活函数
- 使用二元交叉熵损失

公式：y = sigmoid(wx + b)
""")


# ============================================================
# 2. 生成数据
# ============================================================

print("\n" + "=" * 60)
print("2. 生成数据")
print("=" * 60)

torch.manual_seed(42)

# 生成两类数据
num_samples = 100

# 类别 0：中心在 (-2, -2)
class0 = torch.randn(num_samples, 2) + torch.tensor([-2, -2])

# 类别 1：中心在 (2, 2)
class1 = torch.randn(num_samples, 2) + torch.tensor([2, 2])

# 合并数据
X = torch.cat([class0, class1], dim=0)
y = torch.cat([torch.zeros(num_samples), torch.ones(num_samples)])

# 打乱数据
indices = torch.randperm(len(X))
X = X[indices]
y = y[indices]

print(f"数据形状: X={X.shape}, y={y.shape}")
print(f"类别分布: 0: {(y==0).sum()}, 1: {(y==1).sum()}")


# ============================================================
# 3. 定义模型
# ============================================================

print("\n" + "=" * 60)
print("3. 定义模型")
print("=" * 60)

class LogisticRegression(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x))

model = LogisticRegression(input_dim=2)
print(f"模型: {model}")


# ============================================================
# 4. 训练模型
# ============================================================

print("\n" + "=" * 60)
print("4. 训练模型")
print("=" * 60)

criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

num_epochs = 100

for epoch in range(num_epochs):
    # 前向传播
    y_pred = model(X).squeeze()
    loss = criterion(y_pred, y)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        # 计算准确率
        predictions = (y_pred >= 0.5).float()
        accuracy = (predictions == y).float().mean()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}, Acc: {accuracy.item():.4f}")


# ============================================================
# 5. 评估模型
# ============================================================

print("\n" + "=" * 60)
print("5. 评估模型")
print("=" * 60)

model.eval()
with torch.no_grad():
    y_pred = model(X).squeeze()
    predictions = (y_pred >= 0.5).float()
    accuracy = (predictions == y).float().mean()

print(f"最终准确率: {accuracy.item()*100:.2f}%")
print(f"模型参数:")
print(f"  权重: {model.linear.weight.data}")
print(f"  偏置: {model.linear.bias.item():.4f}")


# ============================================================
# 6. 使用 BCEWithLogitsLoss（推荐）
# ============================================================

print("\n" + "=" * 60)
print("6. 使用 BCEWithLogitsLoss（推荐）")
print("=" * 60)

class LogisticRegressionV2(nn.Module):
    """不包含 Sigmoid，使用 BCEWithLogitsLoss"""
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)  # 返回 logits

model = LogisticRegressionV2(input_dim=2)
criterion = nn.BCEWithLogitsLoss()  # 内部包含 Sigmoid
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(num_epochs):
    logits = model(X).squeeze()
    loss = criterion(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(X).squeeze()
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    accuracy = (predictions == y).float().mean()

print(f"BCEWithLogitsLoss 准确率: {accuracy.item()*100:.2f}%")
print("""
推荐使用 BCEWithLogitsLoss：
- 数值更稳定
- 减少计算步骤
- 避免手动应用 Sigmoid
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("逻辑回归学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 逻辑回归用于二分类
2. Sigmoid 将输出映射到 [0, 1]
3. 使用 BCELoss 或 BCEWithLogitsLoss
4. 推荐使用 BCEWithLogitsLoss

下一步：学习 03_mnist_classification.py 了解多分类
    """)
