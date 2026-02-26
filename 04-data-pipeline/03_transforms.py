"""
数据变换与���强：Transforms
=========================

本文件介绍 PyTorch 的数据变换和数据增强功能。
运行方式：python 03_transforms.py
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

print("=" * 60)
print("Transforms 数据变换与增强")
print("=" * 60)


# ============================================================
# 1. Transforms 简介
# ============================================================

print("\n" + "=" * 60)
print("1. Transforms 简介")
print("=" * 60)

print("""
Transforms 的作用：
- 数据预处理：归一化、缩放���类型转换
- 数据增强：翻转、旋转、裁剪、颜色变换
- 提高模型泛化能力

常用位置：
- Dataset 的 __init__ 或 __getitem__ 中
- DataLoader 的 collate_fn 中
""")


# ============================================================
# 2. 基础变换
# ============================================================

print("\n" + "=" * 60)
print("2. 基础变换")
print("=" * 60)

# 模拟图像数据（PIL Image 或 tensor）
# 实际使用时需要 PIL Image

# ToTensor: 转换为张量，并归一化到 [0, 1]
print("ToTensor:")
to_tensor = transforms.ToTensor()
# 将 PIL Image 或 numpy array 转换为 tensor
print("  将 PIL Image/numpy 转换为 tensor")
print("  范围从 [0, 255] 变为 [0, 1]")

# Normalize: 标准化
print("\nNormalize:")
normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
print("  mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]")
print("  公式: (x - mean) / std")
print("  结果范围: [-1, 1]")

# 演示 Normalize
x = torch.tensor([0.0, 0.5, 1.0])
normalized = (x - 0.5) / 0.5
print(f"\n  输入: {x.tolist()}")
print(f"  输出: {normalized.tolist()}")


# ============================================================
# 3. 几何变换
# ============================================================

print("\n" + "=" * 60)
print("3. 几何变换")
print("=" * 60)

print("""
常用几何变换：

Resize(size)
  - 调整图像大小
  - size 可以是 int 或 (h, w)

CenterCrop(size)
  - 中心裁剪

RandomCrop(size)
  - 随机裁剪

RandomResizedCrop(size, scale, ratio)
  - 随机裁剪并调整大小
  - scale: 裁剪面积比例范围
  - ratio: 宽高比范围

RandomHorizontalFlip(p=0.5)
  - 随机水平翻转

RandomVerticalFlip(p=0.5)
  - 随机垂直翻转

RandomRotation(degrees)
  - 随机旋转
  - degrees: 角度范围

RandomAffine(degrees, translate, scale, shear)
  - 随机仿射变换
""")

# 示例：几何变换组合
geo_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
])
print(f"\n几何变换组合:\n{geo_transform}")


# ============================================================
# 4. 颜色变换
# ============================================================

print("\n" + "=" * 60)
print("4. 颜色变换")
print("=" * 60)

print("""
颜色变换：

ColorJitter(brightness, contrast, saturation, hue)
  - 随机调整亮度、对比度、饱和度、色调

RandomGrayscale(p=0.1)
  - 随机转为灰度图

RandomApply(transforms, p=0.5)
  - 以概率 p 应用一组变换

GaussianBlur(kernel_size, sigma)
  - 高斯模糊
""")

# 颜色变换示例
color_transform = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.2,
    hue=0.1
)
print(f"颜色变换:\n{color_transform}")


# ============================================================
# 5. Compose 组合变换
# ============================================================

print("\n" + "=" * 60)
print("5. Compose 组合变换")
print("=" * 60)

# 训练时的变换（包含数据增强）
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 验证/测试时的变换（不增强）
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("训练变换:")
for t in train_transform.transforms:
    print(f"  - {t}")

print("\n验证变换:")
for t in val_transform.transforms:
    print(f"  - {t}")


# ============================================================
# 6. 在 Dataset 中使用 Transforms
# ============================================================

print("\n" + "=" * 60)
print("6. 在 Dataset 中使用 Transforms")
print("=" * 60)

class ImageDatasetWithTransform(Dataset):
    """带变换的图像数据集"""

    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 模拟获取图像
        image = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            # 对于 tensor，需要转换为 PIL Image 或使用 tensor 变换
            # 这里直接使用 tensor 变换
            pass

        return image, label

# 为 tensor 创建变换
tensor_transform = transforms.Compose([
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 创建数据集
data = torch.randn(100, 3, 224, 224)
labels = torch.randint(0, 10, (100,))

dataset = ImageDatasetWithTransform(data, labels, transform=tensor_transform)
print(f"数据集大小: {len(dataset)}")


# ============================================================
# 7. 函数式变换 (transforms.functional)
# ============================================================

print("\n" + "=" * 60)
print("7. 函数式变换")
print("=" * 60)

import torchvision.transforms.functional as F

print("""
torchvision.transforms.functional 提供函数式 API：
- 更灵活的控制
- 可以在自定义变换中使用
- 支持对单个图像的操作

常用函数：
- F.resize(img, size)
- F.center_crop(img, size)
- F.hflip(img)
- F.vflip(img)
- F.rotate(img, angle)
- F.adjust_brightness(img, factor)
- F.to_tensor(img)
- F.normalize(tensor, mean, std)
""")

# 示例：自定义变换
class CustomTransform:
    """自定义变换：添加噪声"""

    def __init__(self, noise_std=0.1):
        self.noise_std = noise_std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.noise_std
        return tensor + noise

    def __repr__(self):
        return f"CustomTransform(noise_std={self.noise_std})"

custom_transform = CustomTransform(noise_std=0.05)
x = torch.randn(3, 224, 224)
y = custom_transform(x)
print(f"自定义变换: {custom_transform}")
print(f"输入均值: {x.mean():.4f}, 输出均值: {y.mean():.4f}")


# ============================================================
# 8. AutoAugment
# ============================================================

print("\n" + "=" * 60)
print("8. AutoAugment")
print("=" * 60)

print("""
AutoAugment 是自动学习的数据增强策略：

AutoAugment(policy)
  - 使用预定义的最优增强策略
  - ImageNet 策略
  - CIFAR10 策略
  - SVHN 策略

RandAugment(num_ops, magnitude)
  - 随机选择增强操作
  - 更简单，效果接近 AutoAugment

TrivialAugmentWide()
  - 最简单的自动增强
""")

# AutoAugment 示例
auto_augment = transforms.AutoAugment(
    transforms.AutoAugmentPolicy.IMAGENET
)
print(f"AutoAugment (ImageNet): {auto_augment}")

# RandAugment 示例
rand_augment = transforms.RandAugment(num_ops=2, magnitude=9)
print(f"RandAugment: {rand_augment}")


# ============================================================
# 9. Mixup 和 CutMix
# ============================================================

print("\n" + "=" * 60)
print("9. Mixup 和 CutMix")
print("=" * 60)

print("""
Mixup 和 CutMix 是高级数据增强技术���

Mixup:
  - 混合两张图像和标签
  - mixed_image = λ * image1 + (1-λ) * image2
  - mixed_label = λ * label1 + (1-λ) * label2

CutMix:
  - 将一张图像的区域粘贴到另一张
  - 保留局部信息

实现方式：
  - 在训练循环中实现
  - 或使用 timm 库的 Mixup 类
""")

def mixup_data(x, y, alpha=0.2):
    """Mixup 实现"""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam

import numpy as np
x = torch.randn(32, 3, 224, 224)
y = torch.randint(0, 10, (32,))

mixed_x, y_a, y_b, lam = mixup_data(x, y)
print(f"Mixup λ: {lam:.4f}")


# ============================================================
# 10. 常见图像预处理流程
# ============================================================

print("\n" + "=" * 60)
print("10. 常见图像预处理流程")
print("=" * 60)

print("""
ImageNet 预训练模型的标准预处理：

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

这些值是 ImageNet 数据集的统计值。
""")

# ImageNet 标准预处理
imagenet_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# CIFAR-10 预处理
cifar10_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )
])

print("ImageNet 预处理:")
for t in imagenet_transform.transforms:
    print(f"  - {t}")

print("\nCIFAR-10 预处理:")
for t in cifar10_transform.transforms:
    print(f"  - {t}")


# ============================================================
# 11. Tensor 变换 (torchvision.transforms v2)
# ============================================================

print("\n" + "=" * 60)
print("11. Tensor 变换")
print("=" * 60)

# 对于已经转换为 tensor 的数据
tensor_transforms = transforms.Compose([
    transforms.Normalize(mean=[0.5], std=[0.5]),
    transforms.RandomErasing(p=0.5),  # 随机擦除
])

x = torch.randn(3, 224, 224)
print(f"输入 tensor shape: {x.shape}")

# RandomErasing
erasing = transforms.RandomErasing(p=1.0, scale=(0.02, 0.33))
erased = erasing(x)
print(f"RandomErasing 后: 与输入相同的 shape")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Transforms 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 使用 Compose 组合多个变换
2. 训练时使用数据增强，验证时不使用
3. Normalize 使用数据集的均值和标准差
4. 自定义变换需要实现 __call__ 方法
5. AutoAugment/RandAugment 提供自动增强

数据处理管道完成！

下一步：学习 05-classic-models 实现经典模型
    """)
