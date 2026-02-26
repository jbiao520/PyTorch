"""
自定义 Dataset：实现自己的数据集
================================

本文件介绍如何创建自定义 Dataset。
运行方式：python 01_custom_dataset.py
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

print("=" * 60)
print("自定义 Dataset")
print("=" * 60)


# ============================================================
# 1. Dataset 基础
# ============================================================

print("\n" + "=" * 60)
print("1. Dataset 基础")
print("=" * 60)

print("""
Dataset 是数据的抽象容器，需要实现：
- __init__: 初始化数据
- __len__: 返回数据集大小
- __getitem__: 根据索引获取单个样本

PyTorch 的 Dataset 是抽象类，必须实现 __len__ 和 __getitem__
""")


# ============================================================
# 2. 最简单的 Dataset
# ============================================================

print("\n" + "=" * 60)
print("2. 最简单的 Dataset")
print("=" * 60)

class SimpleDataset(Dataset):
    """最简单的数据集：直接存储数据"""

    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 创建数据
data = torch.randn(100, 10)  # 100 个样本，每个 10 维
labels = torch.randint(0, 2, (100,))  # 二分类标签

# 创建数据集
dataset = SimpleDataset(data, labels)

print(f"数据集大小: {len(dataset)}")
print(f"第一个样本: {dataset[0][0].shape}, 标签: {dataset[0][1]}")

# 遍历数据集
print(f"\n遍历前 5 个样本:")
for i in range(5):
    sample, label = dataset[i]
    print(f"  样本 {i}: shape={sample.shape}, label={label}")


# ============================================================
# 3. 从文件加载数据的 Dataset
# ============================================================

print("\n" + "=" * 60)
print("3. 从文件加载数据的 Dataset")
print("=" * 60)

import os

class FileDataset(Dataset):
    """从 CSV 文件加载数据"""

    def __init__(self, csv_file, transform=None):
        # 模拟从 CSV 加载数据
        # 实际中用 pd.read_csv() 或 numpy.loadtxt()
        self.data = torch.randn(100, 5)
        self.labels = torch.randint(0, 3, (100,))
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample, label

dataset = FileDataset('dummy.csv')
print(f"文件数据集大小: {len(dataset)}")


# ============================================================
# 4. 图像数据集
# ============================================================

print("\n" + "=" * 60)
print("4. 图像数据集")
print("=" * 60)

class ImageDataset(Dataset):
    """图像数据集"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 模拟图像加载（实际使用 PIL 或 cv2）
        # image = Image.open(self.image_paths[idx])
        image = torch.randn(3, 32, 32)  # 模拟 32x32 RGB 图像
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

# 创建模拟图像路径
image_paths = [f'image_{i}.jpg' for i in range(100)]
labels = torch.randint(0, 10, (100,))

dataset = ImageDataset(image_paths, labels)
print(f"图像数据集大小: {len(dataset)}")
print(f"单个图像 shape: {dataset[0][0].shape}")


# ============================================================
# 5. 内存高效的 Dataset
# ============================================================

print("\n" + "=" * 60)
print("5. 内存高效的 Dataset")
print("=" * 60)

class LazyDataset(Dataset):
    """延迟加载：只在需要时读取数据"""

    def __init__(self, file_list, labels):
        self.file_list = file_list
        self.labels = labels
        # 不在初始化时加载所有数据

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        # 只在访问时加载单个文件
        # data = np.load(self.file_list[idx])
        data = torch.randn(100)  # 模拟加载
        label = self.labels[idx]
        return data, label

print("""
延迟加载的优点：
- 内存效率高
- 适合大型数据集
- 只加载需要的数据

缺点：
- 每个 epoch 都要重新读取
- 可以使用缓存来平衡
""")


# ============================================================
# 6. 带缓存的 Dataset
# ============================================================

print("\n" + "=" * 60)
print("6. 带缓存的 Dataset")
print("=" * 60)

class CachedDataset(Dataset):
    """带缓存的数据集"""

    def __init__(self, data, labels, cache_size=100):
        self.data = data
        self.labels = labels
        self.cache = {}
        self.cache_size = cache_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 检查缓存
        if idx in self.cache:
            return self.cache[idx], self.labels[idx]

        # 加载数据
        sample = self.data[idx]

        # 添加到缓存
        if len(self.cache) < self.cache_size:
            self.cache[idx] = sample

        return sample, self.labels[idx]

data = torch.randn(1000, 50)
labels = torch.randint(0, 5, (1000,))
dataset = CachedDataset(data, labels, cache_size=100)

print(f"缓存数据集大小: {len(dataset)}")


# ============================================================
# 7. 动态数据增强 Dataset
# ============================================================

print("\n" + "=" * 60)
print("7. 动态数据增强 Dataset")
print("=" * 60)

class AugmentedDataset(Dataset):
    """带动态数据增强的数据集"""

    def __init__(self, data, labels, augment=False):
        self.data = data
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]

        if self.augment:
            # 动态增强
            sample = self._augment(sample)

        return sample, label

    def _augment(self, sample):
        """简单的数据增强"""
        # 添加随机噪声
        noise = torch.randn_like(sample) * 0.1
        return sample + noise

data = torch.randn(100, 10)
labels = torch.randint(0, 2, (100,))

# 训练集使用增强
train_dataset = AugmentedDataset(data, labels, augment=True)
# 测试集不使用增强
test_dataset = AugmentedDataset(data, labels, augment=False)

print(f"原始样本: {data[0][:3]}")
print(f"增强样本: {train_dataset[0][0][:3]}")


# ============================================================
# 8. 组合多个 Dataset
# ============================================================

print("\n" + "=" * 60)
print("8. 组合多个 Dataset")
print("=" * 60)

from torch.utils.data import ConcatDataset

# 创建多个数据集
dataset1 = SimpleDataset(torch.randn(50, 10), torch.randint(0, 2, (50,)))
dataset2 = SimpleDataset(torch.randn(30, 10), torch.randint(0, 2, (30,)))
dataset3 = SimpleDataset(torch.randn(20, 10), torch.randint(0, 2, (20,)))

# 组合数据集
combined = ConcatDataset([dataset1, dataset2, dataset3])

print(f"数据集 1 大小: {len(dataset1)}")
print(f"数据集 2 大小: {len(dataset2)}")
print(f"数据集 3 大小: {len(dataset3)}")
print(f"组合后大小: {len(combined)}")


# ============================================================
# 9. 子集和划分
# ============================================================

print("\n" + "=" * 60)
print("9. 子集和划分")
print("=" * 60)

from torch.utils.data import random_split, Subset

# 创建数据集
full_dataset = SimpleDataset(torch.randn(1000, 10), torch.randint(0, 2, (1000,)))

# 随机划分
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size]
)

print(f"划分后大小:")
print(f"  训练集: {len(train_dataset)}")
print(f"  验证集: {len(val_dataset)}")
print(f"  测试集: {len(test_dataset)}")

# 使用 Subset 创建子集
subset = Subset(full_dataset, indices=[0, 10, 20, 30, 40])
print(f"\nSubset 大小: {len(subset)}")


# ============================================================
# 10. TensorDataset 快捷方式
# ============================================================

print("\n" + "=" * 60)
print("10. TensorDataset 快捷方式")
print("=" * 60)

from torch.utils.data import TensorDataset

# 快速创建数据集（无需自定义类）
features = torch.randn(100, 10)
labels = torch.randint(0, 2, (100,))

dataset = TensorDataset(features, labels)

print(f"TensorDataset 大小: {len(dataset)}")
print(f"样本: {dataset[0][0].shape}, 标签: {dataset[0][1]}")


# ============================================================
# 11. 完整示例：自定义图像分类数据集
# ============================================================

print("\n" + "=" * 60)
print("11. 完整示例：自定义图像分类数据集")
print("=" * 60)

class ImageClassificationDataset(Dataset):
    """
    完整的图像分类数据集示例

    目录结构：
    data/
    ├── train/
    │   ├── cat/
    │   │   ├── cat_001.jpg
    │   │   └── ...
    │   ├── dog/
    │   │   └── ...
    └── test/
        └── ...
    """

    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        # 模拟扫描目录
        self.classes = ['cat', 'dog', 'bird']
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        # 模拟文件列表（实际中扫描目录）
        self.samples = []
        for class_name in self.classes:
            for i in range(100):
                # 模拟：实际是 os.path.join(root_dir, split, class_name, f'{class_name}_{i:03d}.jpg')
                self.samples.append((f'{class_name}_{i:03d}.jpg', self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # 模拟加载图像
        # image = Image.open(img_path).convert('RGB')
        image = torch.randn(3, 224, 224)  # 模拟图像

        if self.transform:
            image = self.transform(image)

        return image, label

# 创建数据集
train_dataset = ImageClassificationDataset('data', split='train')
print(f"训练数据集大小: {len(train_dataset)}")
print(f"类别: {train_dataset.classes}")
print(f"类别映射: {train_dataset.class_to_idx}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("自定义 Dataset 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 继承 Dataset 并实现 __len__ 和 __getitem__
2. 可以在 __getitem__ 中进行数据预处理
3. 使用延迟加载节省内存
4. TensorDataset 是快速创建数据集的方式
5. random_split 可以划分训练/验证/测试集

下一步：学习 02_dataloader.py 了解批量加载
    """)
