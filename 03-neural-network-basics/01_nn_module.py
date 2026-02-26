"""
nn.Module：构建神经网络的基础
============================

本文件介绍如何使用 nn.Module 构建自定义神经网络。
运行方式：python 01_nn_module.py
"""

import torch
import torch.nn as nn

print("=" * 60)
print("nn.Module 基础")
print("=" * 60)


# ============================================================
# 1. nn.Module 简介
# ============================================================

print("\n" + "=" * 60)
print("1. nn.Module 简介")
print("=" * 60)

print("""
nn.Module 是 PyTorch 中所有神经网络的基类：
- 可以包含其他 Module（子模块）
- 可以包含 Parameter（可学习参数）
- 必须实现 forward() 方法

自定义网络的步骤：
1. 继承 nn.Module
2. 在 __init__ 中定义层
3. 在 forward 中定义前向传播
""")


# ============================================================
# 2. 最简单的神经网络
# ============================================================

print("\n" + "=" * 60)
print("2. 最简单的神经网络")
print("=" * 60)

class SimpleNet(nn.Module):
    """最简单的线性网络"""

    def __init__(self, input_size, output_size):
        super().__init__()
        # 定义层
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        # 定义前向传播
        return self.linear(x)

# 创建网络
model = SimpleNet(input_size=10, output_size=1)
print(f"网络结构:\n{model}")

# 查看参数
print(f"\n网络参数:")
for name, param in model.named_parameters():
    print(f"  {name}: shape={param.shape}")

# 使用网络
x = torch.randn(5, 10)  # batch_size=5, input_size=10
output = model(x)
print(f"\n输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 3. 多层网络
# ============================================================

print("\n" + "=" * 60)
print("3. 多层网络")
print("=" * 60)

class MLP(nn.Module):
    """多层感知机"""

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # 定义多个层
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 创建网络
model = MLP(input_size=784, hidden_size=128, output_size=10)
print(f"网络结构:\n{model}")

# 计算参数数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n总参数: {total_params:,}")
print(f"可训练参数: {trainable_params:,}")


# ============================================================
# 4. 使用子模块组织网络
# ============================================================

print("\n" + "=" * 60)
print("4. 使用子模块组织网络")
print("=" * 60)

class Block(nn.Module):
    """自定义块"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class DeepNet(nn.Module):
    """使用 Block 构建的深度网络"""

    def __init__(self, input_size, num_classes):
        super().__init__()
        self.block1 = Block(input_size, 256)
        self.block2 = Block(256, 128)
        self.block3 = Block(128, 64)
        self.output = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.output(x)
        return x

# 创建网络
model = DeepNet(input_size=784, num_classes=10)
print(f"网络结构:\n{model}")

# 查看所有模块
print(f"\n所有模块:")
for name, module in model.named_modules():
    if name:
        print(f"  {name}: {module.__class__.__name__}")


# ============================================================
# 5. nn.ModuleList 和 nn.ModuleDict
# ============================================================

print("\n" + "=" * 60)
print("5. nn.ModuleList 和 nn.ModuleDict")
print("=" * 60)

# nn.ModuleList: 存储模块列表
class ListNet(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(sizes[i], sizes[i+1])
            for i in range(len(sizes) - 1)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x

model = ListNet([784, 256, 128, 10])
print(f"ModuleList 网络:\n{model}")

# nn.ModuleDict: 存储模块字典
class DictNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({
            'encoder': nn.Linear(784, 256),
            'decoder': nn.Linear(256, 784)
        })

    def forward(self, x):
        encoded = torch.relu(self.layers['encoder'](x))
        decoded = self.layers['decoder'](encoded)
        return decoded

model = DictNet()
print(f"\nModuleDict 网络:\n{model}")

# 注意：普通 Python list/dict 中的模块不会被注册！
class WrongNet(nn.Module):
    def __init__(self):
        super().__init__()
        # ❌ 错误：这些模块不会被注册
        self.layers = [nn.Linear(10, 10), nn.Linear(10, 10)]

model = WrongNet()
print(f"\n普通 list（参数数量）: {sum(p.numel() for p in model.parameters())}")  # 0!


# ============================================================
# 6. 参数初始化
# ============================================================

print("\n" + "=" * 60)
print("6. 参数初始化")
print("=" * 60)

def init_weights(m):
    """自定义初始化函数"""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

# 创建网络并初始化
model = MLP(784, 128, 10)
model.apply(init_weights)  # 对所有模块应用初始化

print("初始化后的权重统计:")
print(f"  fc1 weight mean: {model.fc1.weight.mean().item():.4f}")
print(f"  fc1 weight std: {model.fc1.weight.std().item():.4f}")
print(f"  fc1 bias: {model.fc1.bias[:5].tolist()}")

# 常用初始化方法
print("\n常用初始化方法:")
print("  nn.init.zeros_(tensor)      - 全零")
print("  nn.init.ones_(tensor)       - 全一")
print("  nn.init.uniform_(tensor)    - 均匀分布")
print("  nn.init.normal_(tensor)     - 正态分布")
print("  nn.init.xavier_uniform_(tensor)  - Xavier 均匀")
print("  nn.init.xavier_normal_(tensor)   - Xavier 正态")
print("  nn.init.kaiming_uniform_(tensor) - Kaiming 均匀")
print("  nn.init.kaiming_normal_(tensor)  - Kaiming 正态")


# ============================================================
# 7. 访问和修改参数
# ============================================================

print("\n" + "=" * 60)
print("7. 访问和修改参数")
print("=" * 60)

model = MLP(784, 128, 10)

# 访问参数
print("访问参数:")
print(f"  model.fc1.weight.shape: {model.fc1.weight.shape}")
print(f"  model.fc1.bias.shape: {model.fc1.bias.shape}")

# 通过名称访问
print(f"\n  model.get_parameter('fc1.weight').shape: {model.get_parameter('fc1.weight').shape}")

# 遍历所有参数
print("\n遍历所有参数:")
for name, param in model.named_parameters():
    print(f"  {name}: {param.shape}")

# 获取所有参数（用于优化器）
params = model.parameters()
print(f"\nparameters() 返回类型: {type(params)}")

# 冻结参数
model.fc1.weight.requires_grad = False
print(f"\n冻结 fc1.weight 后:")
print(f"  fc1.weight.requires_grad: {model.fc1.weight.requires_grad}")
print(f"  fc2.weight.requires_grad: {model.fc2.weight.requires_grad}")


# ============================================================
# 8. 设备移动
# ============================================================

print("\n" + "=" * 60)
print("8. 设备移动")
print("=" * 60)

model = MLP(784, 128, 10)

# 移动到 GPU（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

print(f"模型所在设备: {next(model.parameters()).device}")

# 注意：输入也需要移动到同一设备
x = torch.randn(32, 784).to(device)
output = model(x)
print(f"输入设备: {x.device}")
print(f"输出设备: {output.device}")


# ============================================================
# 9. 保存和加载模型
# ============================================================

print("\n" + "=" * 60)
print("9. 保存和加载模型")
print("=" * 60)

import os

model = MLP(784, 128, 10)

# 保存整个模型
torch.save(model, 'model_complete.pt')

# 只保存参数（推荐）
torch.save(model.state_dict(), 'model_params.pt')

# 加载模型
# 方法1：加载整个模型
loaded_model = torch.load('model_complete.pt', weights_only=False)

# 方法2：加载参数（需要先创建模型结构）
new_model = MLP(784, 128, 10)
new_model.load_state_dict(torch.load('model_params.pt', weights_only=True))

print("模型保存和加载成功！")

# 清理临时文件
os.remove('model_complete.pt')
os.remove('model_params.pt')
print("临时文件已删除")


# ============================================================
# 10. 常用层汇总
# ============================================================

print("\n" + "=" * 60)
print("10. 常用层汇总")
print("=" * 60)

print("""
全连接层:
  nn.Linear(in_features, out_features)

卷积层:
  nn.Conv1d(in_channels, out_channels, kernel_size)
  nn.Conv2d(in_channels, out_channels, kernel_size)
  nn.Conv3d(in_channels, out_channels, kernel_size)

池化层:
  nn.MaxPool2d(kernel_size)
  nn.AvgPool2d(kernel_size)
  nn.AdaptiveAvgPool2d(output_size)

循环层:
  nn.RNN(input_size, hidden_size)
  nn.LSTM(input_size, hidden_size)
  nn.GRU(input_size, hidden_size)

归一化层:
  nn.BatchNorm1d(num_features)
  nn.BatchNorm2d(num_features)
  nn.LayerNorm(normalized_shape)
  nn.GroupNorm(num_groups, num_channels)

正则化层:
  nn.Dropout(p)
  nn.Dropout2d(p)

激活函数:
  nn.ReLU()
  nn.LeakyReLU(negative_slope)
  nn.Sigmoid()
  nn.Tanh()
  nn.Softmax(dim)
  nn.GELU()

嵌入层:
  nn.Embedding(num_embeddings, embedding_dim)
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("nn.Module 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 继承 nn.Module 并实现 __init__ 和 forward
2. 使用 nn.ModuleList/ModuleDict 管理多个模块
3. 使用 apply() 初始化参数
4. 使用 state_dict() 保存/加载参数
5. 记得将模型和数据移到同一设备

下一步：学习 02_nn_sequential.py 了解更简单的网络构建方式
    """)
