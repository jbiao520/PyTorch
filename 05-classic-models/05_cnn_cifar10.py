"""
CNN 图像分类：CIFAR-10
=====================

本文件实现卷积神经网络进行图像分类。
运行方式：python 05_cnn_cifar10.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print("=" * 60)
print("CNN 图像分类 (CIFAR-10)")
print("=" * 60)


# ============================================================
# 1. CNN 简介
# ============================================================

print("\n" + "=" * 60)
print("1. CNN 简介")
print("=" * 60)

print("""
卷积神经网络的特点：
- 使用卷积层提取局部特征
- 使用池化层降维
- 参数共享，减少参数数量
- 适合处理图像数据

CNN vs MLP：
- MLP: 每个像素与所有神经元连接，参数太多
- CNN: 使用小卷积核，参数少，提取局部特征

基本组件：
- 卷积层 (Conv2d): 提取特征
- 池化层 (MaxPool2d): 降维
- 全连接层 (Linear): 分类
""")


# ============================================================
# 2. 数据准备
# ============================================================

print("\n" + "=" * 60)
print("2. 数据准备")
print("=" * 60)

# 数据增强和预处理
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

# 下载数据
train_dataset = datasets.CIFAR10(
    root='./data', train=True, download=True, transform=train_transform
)
test_dataset = datasets.CIFAR10(
    root='./data', train=False, download=True, transform=test_transform
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")
print(f"图像形状: {train_dataset[0][0].shape}")
print(f"类别: {train_dataset.classes}")


# ============================================================
# 3. 定义 CNN 模型
# ============================================================

print("\n" + "=" * 60)
print("3. 定义 CNN 模型")
print("=" * 60)

class SimpleCNN(nn.Module):
    """简单的 CNN 模型"""

    def __init__(self, num_classes=10):
        super().__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

        # 激活和正则化
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 卷积块 1: Conv -> ReLU -> Pool
        x = self.pool(self.relu(self.conv1(x)))  # 32x32 -> 16x16

        # 卷积块 2: Conv -> ReLU -> Pool
        x = self.pool(self.relu(self.conv2(x)))  # 16x16 -> 8x8

        # 卷积块 3: Conv -> ReLU -> Pool
        x = self.pool(self.relu(self.conv3(x)))  # 8x8 -> 4x4

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x

model = SimpleCNN()
print(f"模型结构:\n{model}")

total_params = sum(p.numel() for p in model.parameters())
print(f"\n参数数量: {total_params:,}")


# ============================================================
# 4. 特征图尺寸计算
# ============================================================

print("\n" + "=" * 60)
print("4. 特征图尺寸计算")
print("=" * 60)

print("""
特征图尺寸计算公式：
output_size = (input_size - kernel_size + 2*padding) / stride + 1

CIFAR-10 图像: 32x32x3

Conv1(3->32, k=3, p=1): 32x32x32
Pool(2x2): 16x16x32

Conv2(32->64, k=3, p=1): 16x16x64
Pool(2x2): 8x8x64

Conv3(64->64, k=3, p=1): 8x8x64
Pool(2x2): 4x4x64

Flatten: 4*4*64 = 1024
FC1: 1024 -> 512
FC2: 512 -> 10
""")


# ============================================================
# 5. 训练模型
# ============================================================

print("\n" + "=" * 60)
print("5. 训练模型")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return total_loss / len(train_loader), correct / total

def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    return total_loss / len(test_loader), correct / total

# 训练几个 epoch（演示用，实际需要更多）
num_epochs = 3

for epoch in range(num_epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    scheduler.step()

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}%")
    print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc*100:.2f}%")


# ============================================================
# 6. 经典 CNN 架构
# ============================================================

print("\n" + "=" * 60)
print("6. 经典 CNN 架构")
print("=" * 60)

print("""
经典 CNN 架构：

LeNet (1998)
  - 最早的 CNN
  - Conv -> Pool -> Conv -> Pool -> FC

AlexNet (2012)
  - ImageNet 冠军
  - 使用 ReLU、Dropout、数据增强

VGG (2014)
  - 使用小卷积核 (3x3)
  - 网络更深 (16-19 层)

ResNet (2015)
  - 残差连接
  - 可以训练非常深的网络 (100+ 层)

使用预训练模型：
  from torchvision import models

  resnet = models.resnet18(pretrained=True)
  vgg = models.vgg16(pretrained=True)
""")


# ============================================================
# 7. 使用预训练模型
# ============================================================

print("\n" + "=" * 60)
print("7. 使用预训练模型")
print("=" * 60)

from torchvision import models

# 加载预训练的 ResNet18
resnet = models.resnet18(pretrained=False)  # 设置为 True 会下载权重
print(f"ResNet18 参数数量: {sum(p.numel() for p in resnet.parameters()):,}")

# 修改最后一层适应 CIFAR-10
num_features = resnet.fc.in_features
resnet.fc = nn.Linear(num_features, 10)
print(f"修改后 ResNet18 输出: 10 类")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("CNN 学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 卷积层提取局部特征
2. 池化层降维
3. 使用预训练模型加速训练
4. 数据增强提高泛化能力

经典模型部分完成！

下一步：学习 06-nlp-fundamentals 进入 NLP 领域
    """)
