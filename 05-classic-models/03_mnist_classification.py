"""
MNIST 手写数字分类
=================

本文件实现 MNIST 手写数字识别（多分类）。
运行方式：python 03_mnist_classification.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print("=" * 60)
print("MNIST 手写数字分类")
print("=" * 60)


# ============================================================
# 1. 数据准备
# ============================================================

print("\n" + "=" * 60)
print("1. 数据准备")
print("=" * 60)

# 数据变换
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 的均值和标准差
])

# 下载数据
train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

# 创建 DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")
print(f"图像形状: {train_dataset[0][0].shape}")
print(f"类别数: {len(train_dataset.classes)}")


# ============================================================
# 2. 定义模型
# ============================================================

print("\n" + "=" * 60)
print("2. 定义模型")
print("=" * 60)

class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = MNISTClassifier()
print(f"模型结构:\n{model}")

# 计算参数数量
total_params = sum(p.numel() for p in model.parameters())
print(f"\n参数数量: {total_params:,}")


# ============================================================
# 3. 训练模型
# ============================================================

print("\n" + "=" * 60)
print("3. 训练模型")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, train_loader, criterion, optimizer, device):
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

num_epochs = 5

for epoch in range(num_epochs):
    train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}%")
    print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc*100:.2f}%")


# ============================================================
# 4. 可视化预测
# ============================================================

print("\n" + "=" * 60)
print("4. 预测示例")
print("=" * 60)

model.eval()
with torch.no_grad():
    data, target = next(iter(test_loader))
    data = data.to(device)
    output = model(data)
    pred = output.argmax(dim=1)

    print("前 10 个预测:")
    for i in range(10):
        print(f"  真实: {target[i].item()}, 预测: {pred[i].item()}, {'✓' if target[i]==pred[i] else '✗'}")


# ============================================================
# 5. 保存模型
# ============================================================

print("\n" + "=" * 60)
print("5. 保存模型")
print("=" * 60)

torch.save(model.state_dict(), 'mnist_model.pt')
print("模型已保存到 mnist_model.pt")

# 加载模型
loaded_model = MNISTClassifier()
loaded_model.load_state_dict(torch.load('mnist_model.pt', weights_only=True))
print("模型加载成功")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MNIST 分类学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. CrossEntropyLoss 用于多分类
2. 不需要在模型中加 Softmax
3. 使用 argmax 获取预测类别
4. 使用 DataLoader 批量加载数据

下一步：学习 04_mlp.py 了解多层感知机
    """)

    # 清理
    import os
    if os.path.exists('mnist_model.pt'):
        os.remove('mnist_model.pt')
