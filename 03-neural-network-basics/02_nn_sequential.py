"""
nn.Sequential：快速构建神经网络
==============================

本文件介绍如何使用 nn.Sequential 快速构建顺序网络。
运行方式：python 02_nn_sequential.py
"""

import torch
import torch.nn as nn

print("=" * 60)
print("nn.Sequential")
print("=" * 60)


# ============================================================
# 1. nn.Sequential 简介
# ============================================================

print("\n" + "=" * 60)
print("1. nn.Sequential 简介")
print("=" * 60)

print("""
nn.Sequential 是一个顺序容器：
- 按顺序执行其中的层
- 不需要定义 forward 方法
- ���合简单的、顺序的网络结构

对比 nn.Module：
- nn.Sequential：简单、快速，但灵活性低
- nn.Module：灵活、可定制，适合复杂网络
""")


# ============================================================
# 2. 创建 Sequential 网络
# ============================================================

print("\n" + "=" * 60)
print("2. 创建 Sequential 网络")
print("=" * 60)

# 方法1：直接传入层
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

print(f"方法1 - 直接传入层:\n{model}")

# 方法2：使用 OrderedDict 命名层
from collections import OrderedDict

model = nn.Sequential(OrderedDict([
    ('fc1', nn.Linear(784, 256)),
    ('relu1', nn.ReLU()),
    ('fc2', nn.Linear(256, 128)),
    ('relu2', nn.ReLU()),
    ('fc3', nn.Linear(128, 10))
]))

print(f"\n方法2 - 使用 OrderedDict:\n{model}")

# 方法3：动态添加层
model = nn.Sequential()
model.add_module('fc1', nn.Linear(784, 256))
model.add_module('relu1', nn.ReLU())
model.add_module('fc2', nn.Linear(256, 10))

print(f"\n方法3 - 动态添加:\n{model}")


# ============================================================
# 3. 使用 Sequential 网络
# ============================================================

print("\n" + "=" * 60)
print("3. 使用 Sequential 网络")
print("=" * 60)

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 前向传播
x = torch.randn(32, 784)
output = model(x)

print(f"输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")

# 访问层
print(f"\n访问层:")
print(f"  model[0]: {model[0]}")           # 通过索引
print(f"  model[1]: {model[1]}")
print(f"  model[-1]: {model[-1]}")         # 最后一层


# ============================================================
# 4. Sequential 在 nn.Module 中的应用
# ============================================================

print("\n" + "=" * 60)
print("4. Sequential 在 nn.Module 中的应用")
print("=" * 60)

class ConvBlock(nn.Module):
    """卷积块：Conv + BN + ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

class CNN(nn.Module):
    """使用 Sequential 构建的 CNN"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            nn.MaxPool2d(2),
            ConvBlock(32, 64),
            nn.MaxPool2d(2),
            ConvBlock(64, 128),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CNN()
print(f"CNN 结构:\n{model}")

# 测试
x = torch.randn(16, 1, 28, 28)
output = model(x)
print(f"\n输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 5. 动态构建 Sequential
# ============================================================

print("\n" + "=" * 60)
print("5. 动态构建 Sequential")
print("=" * 60)

def make_mlp(input_size, hidden_sizes, output_size):
    """动态创建 MLP"""
    layers = []

    # 输入层到第一个隐藏层
    prev_size = input_size
    for hidden_size in hidden_sizes:
        layers.append(nn.Linear(prev_size, hidden_size))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm1d(hidden_size))
        prev_size = hidden_size

    # 最后一层
    layers.append(nn.Linear(prev_size, output_size))

    return nn.Sequential(*layers)

# 创建不同配置的 MLP
model_small = make_mlp(784, [128], 10)
model_medium = make_mlp(784, [256, 128], 10)
model_large = make_mlp(784, [512, 256, 128], 10)

print(f"小型 MLP 参数: {sum(p.numel() for p in model_small.parameters()):,}")
print(f"中型 MLP 参数: {sum(p.numel() for p in model_medium.parameters()):,}")
print(f"大型 MLP 参数: {sum(p.numel() for p in model_large.parameters()):,}")


# ============================================================
# 6. Sequential 的局限性
# ============================================================

print("\n" + "=" * 60)
print("6. Sequential 的局限性")
print("=" * 60)

print("""
Sequential 的局限：
1. 只能顺序执行，无法处理分支结构
2. 无法在 forward 中添加条件逻辑
3. 无法复用层
4. 无法处理多输入/多输出

需要使用 nn.Module 的情况：
- 残差连接（ResNet）
- 多分支结构（Inception）
- 注意力机制
- 自定义计算逻辑
""")

# 残差连接示例（需要 nn.Module）
class ResidualBlock(nn.Module):
    """残差块 - Sequential 无法实现"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x  # 保存输入
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # 残差连接
        out = self.relu(out)
        return out

model = ResidualBlock(64)
print(f"残差块:\n{model}")


# ============================================================
# 7. 常见 Sequential 网络模板
# ============================================================

print("\n" + "=" * 60)
print("7. 常见 Sequential 网络模板")
print("=" * 60)

# MLP 分类器
mlp_classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 512),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 10)
)
print(f"MLP 分类器参数: {sum(p.numel() for p in mlp_classifier.parameters()):,}")

# 简单 CNN
simple_cnn = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(128, 10)
)
print(f"简单 CNN 参数: {sum(p.numel() for p in simple_cnn.parameters()):,}")

# 二分类网络
binary_classifier = nn.Sequential(
    nn.Linear(100, 64),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(64, 1),
    nn.Sigmoid()  # 二分类用 Sigmoid
)
print(f"二分类网络参数: {sum(p.numel() for p in binary_classifier.parameters()):,}")


# ============================================================
# 8. nn.Sequential vs nn.ModuleList
# ============================================================

print("\n" + "=" * 60)
print("8. nn.Sequential vs nn.ModuleList")
print("=" * 60)

# nn.Sequential: 自动执行 forward
seq = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10))
x = torch.randn(5, 10)
out_seq = seq(x)  # 自动执行所有层
print(f"Sequential 输出: {out_seq.shape}")

# nn.ModuleList: 需要手动执行 forward
mlist = nn.ModuleList([nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10)])
x = torch.randn(5, 10)
for layer in mlist:
    x = layer(x)
print(f"ModuleList 输出: {x.shape}")

print("""
选择建议：
- 顺序执行：nn.Sequential
- 需要循环、条件等控制流：nn.ModuleList
- 复杂结构：nn.Module
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("nn.Sequential 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. nn.Sequential 适合简单的顺序网络
2. 可以用 OrderedDict 命名层
3. 可以在 nn.Module 中嵌套使用
4. 复杂结构需要使用 nn.Module

下一步：学习 03_loss_functions.py 了解损失函数
    """)
