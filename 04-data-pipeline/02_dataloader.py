"""
DataLoader：批量加载和迭代数据
============================

本文件介绍如何使用 DataLoader 高效加载数据。
运行方式：python 02_dataloader.py
"""

import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

print("=" * 60)
print("DataLoader 使用")
print("=" * 60)


# ============================================================
# 1. DataLoader 简介
# ============================================================

print("\n" + "=" * 60)
print("1. DataLoader 简介")
print("=" * 60)

print("""
DataLoader 的功能：
- 批量加载数据（batching）
- 打乱数据（shuffling）
- 并行加载（多进程）
- 自动整理数据（collation）

常用参数：
- dataset: 数据集
- batch_size: 批大小
- shuffle: 是否打乱
- num_workers: 加载进程数
- drop_last: 是否丢弃不完整的批次
""")


# ============================================================
# 2. 基本 DataLoader
# ============================================================

print("\n" + "=" * 60)
print("2. 基本 DataLoader")
print("=" * 60)

# 创建数据集
dataset = TensorDataset(
    torch.arange(100).float().unsqueeze(1),  # 数据
    torch.arange(100) % 10                    # 标签
)

# 创建 DataLoader
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

print(f"数据集大小: {len(dataset)}")
print(f"批次数: {len(dataloader)}")
print(f"批大小: 10")

# 遍历数据
print(f"\n遍历第一个批次:")
for batch_data, batch_labels in dataloader:
    print(f"  数据 shape: {batch_data.shape}")
    print(f"  标签: {batch_labels.tolist()}")
    break


# ============================================================
# 3. 批大小和 drop_last
# ============================================================

print("\n" + "=" * 60)
print("3. 批大小和 drop_last")
print("=" * 60)

# 103 个样本，batch_size=10
dataset = TensorDataset(torch.randn(103, 5), torch.randint(0, 2, (103,)))

# drop_last=False（默认）：保留最后一个不完整的批次
dataloader = DataLoader(dataset, batch_size=10, drop_last=False)
print(f"drop_last=False: {len(dataloader)} 批次")  # 11 批次

# drop_last=True：丢弃最后一个不完整的批次
dataloader = DataLoader(dataset, batch_size=10, drop_last=True)
print(f"drop_last=True: {len(dataloader)} 批次")   # 10 批次


# ============================================================
# 4. Shuffle 模式
# ============================================================

print("\n" + "=" * 60)
print("4. Shuffle 模式")
print("=" * 60)

dataset = TensorDataset(torch.arange(10).float().unsqueeze(1), torch.arange(10))

# 不打乱
dataloader = DataLoader(dataset, batch_size=5, shuffle=False)
print("shuffle=False:")
for data, labels in dataloader:
    print(f"  {labels.tolist()}")

# 打乱
dataloader = DataLoader(dataset, batch_size=5, shuffle=True)
print("\nshuffle=True:")
for data, labels in dataloader:
    print(f"  {labels.tolist()}")


# ============================================================
# 5. 多进程加载 (num_workers)
# ============================================================

print("\n" + "=" * 60)
print("5. 多进程加载 (num_workers)")
print("=" * 60)

class SlowDataset(Dataset):
    """模拟加载较慢的数据集"""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # 模拟耗时操作
        # time.sleep(0.01)
        return torch.randn(100), idx

dataset = SlowDataset(100)

print("""
num_workers 设置：
- 0: 单进程（主进程加载）- 适合调试
- 1+: 多进程并行加载 - 加速训练

建议：
- CPU: num_workers = 核心数
- 调试时: num_workers = 0
- Windows: 可能需要 if __name__ == '__main__'
""")

# 单进程
dataloader = DataLoader(dataset, batch_size=10, num_workers=0)
print(f"num_workers=0: {len(dataloader)} 批次")


# ============================================================
# 6. pin_memory 加速 GPU 传输
# ============================================================

print("\n" + "=" * 60)
print("6. pin_memory 加速 GPU 传输")
print("=" * 60)

print("""
pin_memory 的作用：
- 将数据固定在内存中
- 加速 CPU 到 GPU 的传输
- 只在使用 GPU 时有效

使用方法：
dataloader = DataLoader(dataset, batch_size=32, pin_memory=True)

在训练中：
for data, labels in dataloader:
    data = data.to(device, non_blocking=True)  # 非阻塞传输
    labels = labels.to(device, non_blocking=True)
""")


# ============================================================
# 7. 自定义 collate_fn
# ============================================================

print("\n" + "=" * 60)
print("7. 自定义 collate_fn")
print("=" * 60)

# 默认的 collate_fn 将数据堆叠成张量
# 有时需要自定义整理逻辑

class VariableLengthDataset(Dataset):
    """变长序列数据集"""

    def __init__(self):
        self.data = [
            torch.randn(3),
            torch.randn(5),
            torch.randn(2),
            torch.randn(4),
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# 默认 collate 会报错（因为长度不同）
# 我们需要自定义

def collate_fn(batch):
    """自定义整理函数：填充序列"""
    # 找到最大长度
    max_len = max(item.size(0) for item in batch)

    # 填充到相同长度
    padded_batch = []
    lengths = []
    for item in batch:
        padding = torch.zeros(max_len - item.size(0))
        padded = torch.cat([item, padding])
        padded_batch.append(padded)
        lengths.append(item.size(0))

    return torch.stack(padded_batch), torch.tensor(lengths)

dataset = VariableLengthDataset()
dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)

print("变长序列处理:")
for batch, lengths in dataloader:
    print(f"  填充后 shape: {batch.shape}")
    print(f"  原始长度: {lengths.tolist()}")


# ============================================================
# 8. Sampler 采样器
# ============================================================

print("\n" + "=" * 60)
print("8. Sampler 采样器")
print("=" * 60)

from torch.utils.data import (
    RandomSampler, SequentialSampler,
    SubsetRandomSampler, WeightedRandomSampler
)

dataset = TensorDataset(torch.arange(10).float().unsqueeze(1), torch.arange(10))

# SequentialSampler: 顺序采样
sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=3, sampler=sampler)
print("SequentialSampler:")
for _, labels in dataloader:
    print(f"  {labels.tolist()}")

# RandomSampler: 随机采样
sampler = RandomSampler(dataset)
dataloader = DataLoader(dataset, batch_size=3, sampler=sampler)
print("\nRandomSampler:")
for _, labels in dataloader:
    print(f"  {labels.tolist()}")

# WeightedRandomSampler: 加权采样（处理类别不平衡）
weights = [1.0, 1.0, 1.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # 类别 3,4 权重高
sampler = WeightedRandomSampler(weights, num_samples=10, replacement=True)
dataloader = DataLoader(dataset, batch_size=5, sampler=sampler)
print("\nWeightedRandomSampler:")
for _, labels in dataloader:
    print(f"  {labels.tolist()}")


# ============================================================
# 9. BatchSampler 批采样器
# ============================================================

print("\n" + "=" * 60)
print("9. BatchSampler 批采样器")
print("=" * 60)

from torch.utils.data import BatchSampler

# BatchSampler 可以更灵活地控制批次
sampler = SequentialSampler(dataset)
batch_sampler = BatchSampler(sampler, batch_size=3, drop_last=False)

dataloader = DataLoader(dataset, batch_sampler=batch_sampler)

print(f"BatchSampler 批次:")
for _, labels in dataloader:
    print(f"  {labels.tolist()}")


# ============================================================
# 10. 迭代技巧
# ============================================================

print("\n" + "=" * 60)
print("10. 迭代技巧")
print("=" * 60)

dataset = TensorDataset(torch.randn(100, 10), torch.randint(0, 2, (100,)))
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

# 获取单个批次
first_batch = next(iter(dataloader))
print(f"第一个批次: data shape={first_batch[0].shape}")

# 使用 enumerate
print("\n使用 enumerate:")
for i, (data, labels) in enumerate(dataloader):
    if i < 3:
        print(f"  批次 {i}: {labels.tolist()[:3]}...")

# 重新迭代（DataLoader 会自动重置）
print("\n重新迭代:")
for i, (data, labels) in enumerate(dataloader):
    if i < 2:
        print(f"  批次 {i}")


# ============================================================
# 11. 训练循环中的 DataLoader
# ============================================================

print("\n" + "=" * 60)
print("11. 训练循环中的 DataLoader")
print("=" * 60)

# 模拟训练循环
import torch.nn as nn
import torch.optim as optim

# 准备数据
train_dataset = TensorDataset(torch.randn(100, 10), torch.randint(0, 2, (100,)))
val_dataset = TensorDataset(torch.randn(20, 10), torch.randint(0, 2, (20,)))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# 简单模型
model = nn.Linear(10, 2)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 训练一个 epoch
model.train()
train_loss = 0
for batch_idx, (data, labels) in enumerate(train_loader):
    optimizer.zero_grad()
    outputs = model(data)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    train_loss += loss.item()

print(f"训练损失: {train_loss / len(train_loader):.4f}")

# 验证
model.eval()
val_loss = 0
correct = 0
with torch.no_grad():
    for data, labels in val_loader:
        outputs = model(data)
        loss = criterion(outputs, labels)
        val_loss += loss.item()
        pred = outputs.argmax(dim=1)
        correct += (pred == labels).sum().item()

print(f"验证损失: {val_loss / len(val_loader):.4f}")
print(f"验证准确率: {100 * correct / len(val_dataset):.2f}%")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DataLoader 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. DataLoader 负责批量加载和迭代
2. shuffle=True 用于训练，False 用于验证/测试
3. num_workers 控制并行加载
4. pin_memory 加速 GPU 传输
5. Sampler 控制采样策略
6. collate_fn 自定义数据整理

下一步：学习 03_transforms.py 了解数据变换
    """)
