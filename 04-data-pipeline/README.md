# 数据处理管道：Dataset、DataLoader、数据增强

本章介绍 PyTorch 的数据处理系统，是深度学习的重要环节。

## 为什么需要数据处理管道？

深度学习需要大量的数据，而原始数据往往：
- 格式不统一
- 需要预处理
- 需要增强以提高泛化能力
- 需要批量加载以提高效率

PyTorch 提供了 `Dataset` 和 `DataLoader` 来解决这些问题。

## 核心概念

### Dataset

`Dataset` 是数据的抽象容器，需要实现：
- `__len__`: 返回数据集大小
- `__getitem__`: 根据索引获取单个样本

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
```

### DataLoader

`DataLoader` 负责批量加载和迭代数据：

```python
from torch.utils.data import DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)

for batch_data, batch_labels in dataloader:
    # 训练代码
    pass
```

### Transforms

`transforms` 提供数据变换和增强功能：

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10)
])
```

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_custom_dataset.py` | 自定义 Dataset | 实现自己的数据集 |
| `02_dataloader.py` | DataLoader 使用 | 批量加载和迭代 |
| `03_transforms.py` | 数据变换与增强 | 图像增强技术 |

## 数据加载流程

```
原始数据 → Dataset → Transforms → DataLoader → 模型
           (索引)    (预处理)     (批处理)
```

## 常用数据集

PyTorch 提供了常用的内置数据集：

```python
from torchvision.datasets import MNIST, CIFAR10, ImageFolder

# MNIST
mnist = MNIST(root='./data', train=True, download=True)

# CIFAR-10
cifar10 = CIFAR10(root='./data', train=True, download=True)

# 自定义图像文件夹
dataset = ImageFolder(root='./images', transform=transform)
```

## 学习建议

1. **理解 Dataset 和 DataLoader 的分工**
   - Dataset：如何获取单个样本
   - DataLoader：如何批量加载

2. **掌握常用的 transforms**
   - 图像预处理：归一化、缩放
   - 数据增强：翻转、旋转、裁剪

3. **注意性能优化**
   - 使用 `num_workers` 多进程加载
   - 使用 `pin_memory` 加速 GPU 传输

## 常见问题

### Q: num_workers 应该设为多少？

一般设为 CPU 核心数，但要考虑内存限制。可以尝试 4-8。

### Q: shuffle=True 什么时候用？

- 训练时：`shuffle=True`（打乱数据）
- 验证/测试时：`shuffle=False`

### Q: 如何处理不平衡数据？

1. 使用 `WeightedRandomSampler`
2. 在损失函数中设置类别权重

## 下一步

完成本章学习后，继续学习 [05-classic-models](../05-classic-models/) 实现经典模型。
