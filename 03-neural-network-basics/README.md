# 神经网络基础：nn.Module、损失函数、优化器

本章介绍如何使用 PyTorch 构建神经网络，是深度学习的核心内容。

## 核心概念

### nn.Module

`nn.Module` 是 PyTorch 中所有神经网络的基类。自定义网络需要：

1. 继承 `nn.Module`
2. 在 `__init__` 中定义层
3. 在 `forward` 中定��前向传播

```python
import torch.nn as nn

class MyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)
```

### 损失函数

损失函数衡量模型预测与真实值之间的差距：

| 损失函数 | 用途 | 说明 |
|---------|------|------|
| `nn.MSELoss` | 回归 | 均方误差 |
| `nn.CrossEntropyLoss` | 分类 | 交叉熵（含 softmax） |
| `nn.BCELoss` | 二分类 | 二元交叉熵 |
| `nn.NLLLoss` | 分类 | 负对数似然 |

### 优化器

优化器根据梯度更新模型参数：

| 优化器 | 特点 |
|-------|------|
| `SGD` | 随机梯度下降，简单但需要调学习率 |
| `Adam` | 自适应学习率，常用且效果好 |
| `AdamW` | Adam + 权重��减 |
| `RMSprop` | 适合 RNN |

## 训练循环

标准的训练循环包含以下步骤：

```python
for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        # 1. 清零梯度
        optimizer.zero_grad()

        # 2. 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 3. 反向传播
        loss.backward()

        # 4. 更新参数
        optimizer.step()
```

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_nn_module.py` | nn.Module 使用 | 自定义网络 |
| `02_nn_sequential.py` | nn.Sequential | 快速构建网络 |
| `03_loss_functions.py` | 常用损失函数 | 回归和分类损失 |
| `04_optimizers.py` | 优化器使用 | SGD、Adam 等 |
| `05_training_loop.py` | 完整训练循环 | 端到端示例 |

## 常用层

### 全连接层

```python
nn.Linear(in_features, out_features)
```

### 卷积层

```python
nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
```

### 循环层

```python
nn.RNN(input_size, hidden_size, num_layers)
nn.LSTM(input_size, hidden_size, num_layers)
```

### 激活函数

```python
nn.ReLU()
nn.Sigmoid()
nn.Tanh()
nn.Softmax(dim=1)
```

### 正则化层

```python
nn.BatchNorm2d(num_features)
nn.Dropout(p=0.5)
nn.LayerNorm(normalized_shape)
```

## 学习建议

1. **理解 nn.Module**：这是构建网络的基础
2. **掌握训练循环**：理解每个步骤的作用
3. **实验不同的损失函数和优化器**：了解它们的适用场景
4. **动手实践**：运行示例代码，尝试修改参数

## 常见问题

### Q: 为什么要调用 optimizer.zero_grad()？

梯度会累积，每次迭代前需要清零，否则梯度会包含之前迭代的结果。

### Q: CrossEntropyLoss 和 NLLLoss 有什么区别？

- `CrossEntropyLoss` = `LogSoftmax` + `NLLLoss`
- 使用 `CrossEntropyLoss` 时，网络输出不需要经过 softmax

### Q: 如何选择优化器？

- **默认选择**：Adam
- **需要精细调参**：SGD + Momentum
- **Transformer 模型**：AdamW

## 下一步

完成本章学习后，继续学习 [04-data-pipeline](../04-data-pipeline/) 了解如何处理数据。
