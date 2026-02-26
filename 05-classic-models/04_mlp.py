"""
多层感知机 (MLP)
===============

本文件实现多层感知机，理解隐藏层和非线性激活的作用。
运行方式：python 04_mlp.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("多层感知机 (MLP)")
print("=" * 60)


# ============================================================
# 1. MLP 简介
# ============================================================

print("\n" + "=" * 60)
print("1. MLP 简介")
print("=" * 60)

print("""
多层感知机的特点：
- 多个隐藏层
- 每层之间有非线性激活函数
- 可以学习复杂的非线性关系

为什么需要隐藏层？
- 单层网络只能学习线性关系
- 隐藏层 + 非线性激活 = 可以拟合任意函数

为什么需要非线性激活？
- 没有非线性激活，多层网络等价于单层
- ReLU 是最常用的激活函数
""")


# ============================================================
# 2. 生成非线性数据
# ============================================================

print("\n" + "=" * 60)
print("2. 生成非线性数据")
print("=" * 60)

torch.manual_seed(42)

# 生成 XOR 类型的数据（非线性可分）
num_samples = 1000

# 生成两类点
class0 = []
class1 = []

for _ in range(num_samples // 2):
    x = torch.randn(2) * 2
    # XOR 模式：(+,+) 或 (-,-) 为类别 0，(+,-) 或 (-,+) 为类别 1
    if (x[0] > 0 and x[1] > 0) or (x[0] < 0 and x[1] < 0):
        class0.append(x)
    else:
        class1.append(x)

# 补充样本
while len(class0) < num_samples // 2:
    x = torch.randn(2) * 2
    if (x[0] > 0 and x[1] > 0) or (x[0] < 0 and x[1] < 0):
        class0.append(x)

while len(class1) < num_samples // 2:
    x = torch.randn(2) * 2
    if (x[0] > 0 and x[1] < 0) or (x[0] < 0 and x[1] > 0):
        class1.append(x)

X = torch.stack(class0[:num_samples//2] + class1[:num_samples//2])
y = torch.cat([torch.zeros(num_samples//2), torch.ones(num_samples//2)])

# 打乱
indices = torch.randperm(len(X))
X, y = X[indices], y[indices]

# 划分
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

print(f"训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}")


# ============================================================
# 3. 线性模型 vs MLP
# ============================================================

print("\n" + "=" * 60)
print("3. 线性模型 vs MLP")
print("=" * 60)

# 线性模型
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, x):
        return self.linear(x)

# MLP
class MLP(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.fc1 = nn.Linear(2, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 更深的 MLP
class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 4. 训练和对比
# ============================================================

print("\n" + "=" * 60)
print("4. 训练和对比")
print("=" * 60)

def train_model(model, train_loader, test_loader, num_epochs=100):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(num_epochs):
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data).squeeze()
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    # 评估
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data).squeeze()
            pred = (torch.sigmoid(output) >= 0.5).float()
            correct += (pred == target).sum().item()
            total += target.size(0)

    return correct / total

# 训练线性模型
linear_model = LinearModel()
linear_acc = train_model(linear_model, train_loader, test_loader)
print(f"线性模型准确率: {linear_acc*100:.2f}%")

# 训练 MLP
mlp = MLP(hidden_size=16)
mlp_acc = train_model(mlp, train_loader, test_loader)
print(f"MLP (1隐藏层) 准确率: {mlp_acc*100:.2f}%")

# 训练深层 MLP
deep_mlp = DeepMLP()
deep_mlp_acc = train_model(deep_mlp, train_loader, test_loader)
print(f"深层 MLP (3隐藏层) 准确率: {deep_mlp_acc*100:.2f}%")

print("""
结论：
- 线性模型无法解决 XOR 问题（~50% 准确率）
- MLP 可以学习非线性决策边界（>90% 准确率）
- 更深的网络可以学习更复杂的关系
""")


# ============================================================
# 5. 常用激活函数
# ============================================================

print("\n" + "=" * 60)
print("5. 常用激活函数")
print("=" * 60)

x = torch.linspace(-3, 3, 100)

print("""
常用激活函数：

ReLU
  - f(x) = max(0, x)
  - 计算快，梯度不消失（正区间）
  - 负区间梯度为 0（死神经元问题）

LeakyReLU
  - f(x) = max(αx, x), α 通常为 0.01
  - 解决 ReLU 的死神经元问题

Sigmoid
  - f(x) = 1 / (1 + exp(-x))
  - 输出范围 [0, 1]
  - 梯度消失问题

Tanh
  - f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
  - 输出范围 [-1, 1]
  - 梯度消失问题

GELU
  - Transformer 常用
  - 比 ReLU 更平滑
""")


# ============================================================
# 6. MLP 用于 MNIST
# ============================================================

print("\n" + "=" * 60)
print("6. MLP 用于 MNIST")
print("=" * 60)

class MNISTMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)

model = MNISTMLP()
total_params = sum(p.numel() for p in model.parameters())
print(f"MNIST MLP 参数数量: {total_params:,}")

print("""
MNIST MLP 结构：
- 输入: 784 (28x28 展平)
- 隐藏层 1: 512 + ReLU + Dropout
- 隐藏层 2: 256 + ReLU + Dropout
- 输出: 10

Dropout 作用：
- 随机丢弃神经元
- 防止过拟合
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MLP 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 隐藏层 + 非线性激活 = 学习复杂模式
2. ReLU 是最常用的激活函数
3. Dropout 防止过拟合
4. 层数越多，表达能力越强

下一步：学习 05_cnn_cifar10.py 了解卷积神经网络
    """)
