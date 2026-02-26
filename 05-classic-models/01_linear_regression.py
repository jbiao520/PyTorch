"""
线性回归：最简单的神经网络
=========================

本文件实现一个完整的线性回归模型。
运行方式：python 01_linear_regression.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

print("=" * 60)
print("线性回归")
print("=" * 60)


# ============================================================
# 1. 问题定义
# ============================================================

print("\n" + "=" * 60)
print("1. 问题定义")
print("=" * 60)

print("""
目标：学习函数 y = 2x + 1

这是最简单的回归问题：
- 输入：x
- 输出：y
- 参数：权重 w 和偏置 b

模型需要学习：
- w ≈ 2
- b ≈ 1
""")


# ============================================================
# 2. 生成数据
# ============================================================

print("\n" + "=" * 60)
print("2. 生成数据")
print("=" * 60)

# 设置随机种子
torch.manual_seed(42)

# 生成训练数据
num_samples = 100
X = torch.randn(num_samples, 1) * 10  # 输入
y = 2 * X + 1 + torch.randn(num_samples, 1) * 2  # 输出 + 噪声

print(f"数据形状: X={X.shape}, y={y.shape}")
print(f"X 范围: [{X.min():.2f}, {X.max():.2f}]")
print(f"y 范围: [{y.min():.2f}, {y.max():.2f}]")


# ============================================================
# 3. 定义模型
# ============================================================

print("\n" + "=" * 60)
print("3. 定义模型")
print("=" * 60)

# 方法1：使用 nn.Linear
model = nn.Linear(1, 1)  # 输入维度=1, 输出维度=1

print(f"模型: {model}")
print(f"初始权重: {model.weight.item():.4f}")
print(f"初始偏置: {model.bias.item():.4f}")

# 方法2：自定义模型
class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

# 使用自定义模型
model = LinearRegression()


# ============================================================
# 4. 定义损失函数和优化器
# ============================================================

print("\n" + "=" * 60)
print("4. 定义损失函数和优化器")
print("=" * 60)

criterion = nn.MSELoss()  # 均方误差
optimizer = optim.SGD(model.parameters(), lr=0.001)

print(f"损失函数: {criterion}")
print(f"优化器: {optimizer}")


# ============================================================
# 5. 训练模型
# ============================================================

print("\n" + "=" * 60)
print("5. 训练模型")
print("=" * 60)

num_epochs = 100
losses = []

for epoch in range(num_epochs):
    # 前向传播
    y_pred = model(X)
    loss = criterion(y_pred, y)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

print(f"\n训练完成！")
print(f"最终权重: {model.linear.weight.item():.4f} (目标: 2.0)")
print(f"最终偏置: {model.linear.bias.item():.4f} (目标: 1.0)")


# ============================================================
# 6. 可视化结果
# ============================================================

print("\n" + "=" * 60)
print("6. 可视化结果")
print("=" * 60)

# 预测
with torch.no_grad():
    y_pred = model(X)

# 绘图
plt.figure(figsize=(12, 4))

# 子图1：数据和拟合直线
plt.subplot(1, 2, 1)
plt.scatter(X.numpy(), y.numpy(), alpha=0.5, label='数据')
plt.plot(X.numpy(), y_pred.numpy(), 'r-', linewidth=2, label='预测')
plt.xlabel('X')
plt.ylabel('y')
plt.title('线性回归拟合')
plt.legend()
plt.grid(True)

# 子图2：损失曲线
plt.subplot(1, 2, 2)
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('训练损失曲线')
plt.grid(True)

plt.tight_layout()
plt.savefig('linear_regression_result.png', dpi=100)
plt.close()

print("结果已保存到 linear_regression_result.png")


# ============================================================
# 7. 完整封装版本
# ============================================================

print("\n" + "=" * 60)
print("7. 完整封装版本")
print("=" * 60)

class LinearRegressionTrainer:
    """线性回归训练器"""

    def __init__(self, lr=0.001):
        self.model = LinearRegression()
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr)
        self.losses = []

    def fit(self, X, y, num_epochs=100, verbose=True):
        """训练模型"""
        for epoch in range(num_epochs):
            y_pred = self.model(X)
            loss = self.criterion(y_pred, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            self.losses.append(loss.item())

            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

        return self

    def predict(self, X):
        """预测"""
        with torch.no_grad():
            return self.model(X)

    def get_params(self):
        """获取模型参数"""
        return {
            'weight': self.model.linear.weight.item(),
            'bias': self.model.linear.bias.item()
        }

# 使用封装版本
trainer = LinearRegressionTrainer(lr=0.001)
trainer.fit(X, y, num_epochs=50, verbose=False)
params = trainer.get_params()
print(f"封装版本 - 权重: {params['weight']:.4f}, 偏置: {params['bias']:.4f}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("线性回归学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. nn.Linear 是最基本的神经网络层
2. MSELoss 用于回归问题
3. 训练循环：forward → loss → backward → step
4. 使用 with torch.no_grad() 进行预测

下一步：学习 02_logistic_regression.py 了解分类问题
    """)

    # 清理临时文件
    import os
    if os.path.exists('linear_regression_result.png'):
        os.remove('linear_regression_result.png')
        print("临时文件已清理")
