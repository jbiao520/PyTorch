"""
完��训练循环：端到端示例
======================

本文件展示一个完整的 PyTorch 训练流程。
运行方式：python 05_training_loop.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

print("=" * 60)
print("完整训练循环示例")
print("=" * 60)


# ============================================================
# 1. 准备数据
# ============================================================

print("\n" + "=" * 60)
print("1. 准备数据")
print("=" * 60)

# 生成模拟数据：简单的回归问题
torch.manual_seed(42)

# y = 2x + 1 + noise
num_samples = 1000
X = torch.randn(num_samples, 1) * 10
y = 2 * X + 1 + torch.randn(num_samples, 1) * 2

print(f"数据形状: X={X.shape}, y={y.shape}")
print(f"X 范围: [{X.min():.2f}, {X.max():.2f}]")
print(f"y 范围: [{y.min():.2f}, {y.max():.2f}]")

# 划分训练集和测试集
train_size = int(0.8 * num_samples)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 创建 DataLoader
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}")
print(f"批次数: {len(train_loader)}")


# ============================================================
# 2. 定义模型
# ============================================================

print("\n" + "=" * 60)
print("2. 定义模型")
print("=" * 60)

class LinearRegression(nn.Module):
    """简单的线性回归模型"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = LinearRegression()
print(f"模型结构:\n{model}")
print(f"\n初始参数:")
print(f"  weight: {model.linear.weight.item():.4f}")
print(f"  bias: {model.linear.bias.item():.4f}")
print(f"\n目标参数: weight=2.0, bias=1.0")


# ============================================================
# 3. 定义损失函数和优化器
# ============================================================

print("\n" + "=" * 60)
print("3. 定义损失函数和优化器")
print("=" * 60)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.001)

print(f"损失函数: {criterion}")
print(f"优化器: {optimizer}")


# ============================================================
# 4. 训练循环
# ============================================================

print("\n" + "=" * 60)
print("4. 训练循环")
print("=" * 60)

def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    num_batches = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # 1. 清零梯度
        optimizer.zero_grad()

        # 2. 前向传播
        outputs = model(inputs)

        # 3. 计算损失
        loss = criterion(outputs, targets)

        # 4. 反向传播
        loss.backward()

        # 5. 更新参数
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(model, test_loader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():  # 不计算梯度
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


# 训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

num_epochs = 50
train_losses = []
test_losses = []

print(f"\n开始训练 ({num_epochs} epochs)...")
for epoch in range(num_epochs):
    train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss = evaluate(model, test_loader, criterion, device)

    train_losses.append(train_loss)
    test_losses.append(test_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

print("\n训练完成！")


# ============================================================
# 5. 查看结果
# ============================================================

print("\n" + "=" * 60)
print("5. 查看结果")
print("=" * 60)

print(f"训练后参数:")
print(f"  weight: {model.linear.weight.item():.4f} (目标: 2.0)")
print(f"  bias: {model.linear.bias.item():.4f} (目标: 1.0)")

print(f"\n最终损失:")
print(f"  训练集: {train_losses[-1]:.4f}")
print(f"  测试集: {test_losses[-1]:.4f}")


# ============================================================
# 6. 通用训练模板
# ============================================================

print("\n" + "=" * 60)
print("6. 通用训练模板")
print("=" * 60)

template = '''
class Trainer:
    """通用训练器"""

    def __init__(self, model, criterion, optimizer, device):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def evaluate(self, test_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

                # 分类任务计算准确率
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        return total_loss / len(test_loader), correct / total

    def fit(self, train_loader, test_loader, num_epochs):
        history = {'train_loss': [], 'test_loss': [], 'accuracy': []}

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            test_loss, accuracy = self.evaluate(test_loader)

            history['train_loss'].append(train_loss)
            history['test_loss'].append(test_loss)
            history['accuracy'].append(accuracy)

            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"Train Loss={train_loss:.4f}, "
                  f"Test Loss={test_loss:.4f}, "
                  f"Accuracy={accuracy:.4f}")

        return history
'''

print(template)


# ============================================================
# 7. 训练技巧
# ============================================================

print("\n" + "=" * 60)
print("7. 训练技巧")
print("=" * 60)

print("""
1. 模型模式
   - model.train(): 训练模式（Dropout、BatchNorm 生效）
   - model.eval(): 评估模式（Dropout 关闭、BatchNorm 使用移动平均）

2. 梯度管理
   - optimizer.zero_grad(): 每次迭代前清零梯度
   - with torch.no_grad(): 推理时禁用梯度计算

3. 数据移动
   - inputs.to(device): 将数据移到 GPU
   - 在 DataLoader 中使用 pin_memory=True 加速

4. 混合精度训练
   from torch.cuda.amp import autocast, GradScaler

   scaler = GradScaler()
   with autocast():
       outputs = model(inputs)
       loss = criterion(outputs, targets)
   scaler.scale(loss).backward()
   scaler.step(optimizer)
   scaler.update()

5. 梯度累积（模拟大 batch）
   accumulation_steps = 4
   for i, (inputs, targets) in enumerate(train_loader):
       outputs = model(inputs)
       loss = criterion(outputs, targets) / accumulation_steps
       loss.backward()

       if (i + 1) % accumulation_steps == 0:
           optimizer.step()
           optimizer.zero_grad()

6. Early Stopping
   if test_loss < best_loss:
       best_loss = test_loss
       patience_counter = 0
       torch.save(model.state_dict(), 'best_model.pt')
   else:
       patience_counter += 1
       if patience_counter >= patience:
           print("Early stopping!")
           break
""")


# ============================================================
# 8. 完整分类示例
# ============================================================

print("\n" + "=" * 60)
print("8. 完整分类示例")
print("=" * 60)

# 生成多分类数据
torch.manual_seed(42)
num_samples = 1000
num_classes = 3

X = torch.randn(num_samples, 2)
y = torch.zeros(num_samples, dtype=torch.long)

# 创建三个簇
y[:333] = 0
X[:333] += torch.tensor([2, 2])
y[333:666] = 1
X[333:666] += torch.tensor([-2, 2])
y[666:] = 2
X[666:] += torch.tensor([0, -2])

# 划分数据
train_size = int(0.8 * num_samples)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# 定义模型
class Classifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = Classifier(2, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 训练
print("\n训练分类器...")
for epoch in range(20):
    model.train()
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

    # 评估
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}: Accuracy = {100*correct/total:.2f}%")

print(f"\n最终测试准确率: {100*correct/total:.2f}%")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("训练循环学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 训练循环：zero_grad → forward → loss → backward → step
2. model.train() 和 model.eval() 切换模式
3. 使用 with torch.no_grad() 进行推理
4. 记录训练过程便于调试
5. 定期在验证集上评估

神经网络基础部分完成！

下一步：学习 04-data-pipeline 了解数据处理
    """)
