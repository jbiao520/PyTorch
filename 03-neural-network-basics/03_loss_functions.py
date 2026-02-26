"""
损失函数：衡量模型预测与真实值的差距
===================================

本文件介绍 PyTorch 中常用的损失函数。
运行方式：python 03_loss_functions.py
"""

import torch
import torch.nn as nn

print("=" * 60)
print("PyTorch 损失函数")
print("=" * 60)


# ============================================================
# 1. 损失函数简介
# ============================================================

print("\n" + "=" * 60)
print("1. 损失函数简介")
print("=" * 60)

print("""
损失函数的作用：
- 衡量模型预测值与真实值之间的差距
- 为优化器提供梯度更新的方向
- 监控训练过程

选择损失函数：
- 回归问题：MSELoss, L1Loss, SmoothL1Loss
- 二分类问题：BCELoss, BCEWithLogitsLoss
- 多分类问题：CrossEntropyLoss, NLLLoss
""")


# ============================================================
# 2. 回归损失函数
# ============================================================

print("\n" + "=" * 60)
print("2. 回归损失函数")
print("=" * 60)

# 创建模拟数据
predictions = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
targets = torch.tensor([1.5, 2.2, 2.8, 4.1, 4.9])

print(f"预测值: {predictions}")
print(f"真实值: {targets}")

# 2.1 MSELoss（均方误差）
mse_loss = nn.MSELoss()
loss = mse_loss(predictions, targets)
print(f"\nMSELoss: {loss.item():.4f}")
# 公式: mean((predictions - targets)^2)

# 手动计算验证
manual_mse = ((predictions - targets) ** 2).mean()
print(f"手动计算: {manual_mse.item():.4f}")

# 2.2 L1Loss（平均绝对误差）
l1_loss = nn.L1Loss()
loss = l1_loss(predictions, targets)
print(f"\nL1Loss: {loss.item():.4f}")
# 公式: mean(|predictions - targets|)

# 2.3 SmoothL1Loss（平滑 L1 损失）
smooth_l1 = nn.SmoothL1Loss()
loss = smooth_l1(predictions, targets)
print(f"\nSmoothL1Loss: {loss.item():.4f}")
# 当 |x-y| < 1 时使用平方项，否则使用线性项

# 2.4 Huber Loss
huber_loss = nn.HuberLoss(delta=1.0)
loss = huber_loss(predictions, targets)
print(f"\nHuberLoss: {loss.item():.4f}")

# 2.5 reduction 参数
print(f"\nreduction 参数:")
mse_none = nn.MSELoss(reduction='none')
mse_sum = nn.MSELoss(reduction='sum')
mse_mean = nn.MSELoss(reduction='mean')

print(f"  none: {mse_none(predictions, targets)}")
print(f"  sum: {mse_sum(predictions, targets).item()}")
print(f"  mean: {mse_mean(predictions, targets).item()}")


# ============================================================
# 3. 二分类损失函数
# ============================================================

print("\n" + "=" * 60)
print("3. 二分类损失函数")
print("=" * 60)

# 模拟二分类数据
predictions = torch.tensor([0.9, 0.3, 0.8, 0.1])  # 预测概率
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])      # 真实标签

print(f"预测概率: {predictions}")
print(f"真实标签: {targets}")

# 3.1 BCELoss（二元交叉熵）
bce_loss = nn.BCELoss()
loss = bce_loss(predictions, targets)
print(f"\nBCELoss: {loss.item():.4f}")
# 公式: -[y*log(p) + (1-y)*log(1-p)]

# 手动计算验证
manual_bce = -(targets * torch.log(predictions) + (1 - targets) * torch.log(1 - predictions)).mean()
print(f"手动计算: {manual_bce.item():.4f}")

# 3.2 BCEWithLogitsLoss（推荐）
# 输入是 logits（未经 sigmoid），内部会自动应用 sigmoid
logits = torch.tensor([2.0, -0.5, 1.5, -2.0])  # 未经 sigmoid 的原始输出
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

bce_logits_loss = nn.BCEWithLogitsLoss()
loss = bce_logits_loss(logits, targets)
print(f"\nBCEWithLogitsLoss: {loss.item():.4f}")

# 等价于先 sigmoid 再 BCELoss
probs = torch.sigmoid(logits)
bce_loss = nn.BCELoss()
loss_equiv = bce_loss(probs, targets)
print(f"Sigmoid + BCELoss: {loss_equiv.item():.4f}")

print("""
推荐使用 BCEWithLogitsLoss：
- 数值更稳定
- 避免手动应用 sigmoid
- 减少计算步骤
""")


# ============================================================
# 4. 多分类损失函数
# ============================================================

print("\n" + "=" * 60)
print("4. 多分类损失函数")
print("=" * 60)

# 模拟多分类数据
# 3 个样本，5 个类别
logits = torch.tensor([
    [2.0, 1.0, 0.1, 0.5, 0.3],   # 样本1 预测类别0
    [0.5, 2.5, 0.2, 0.8, 0.1],   # 样本2 预测类别1
    [0.1, 0.2, 0.3, 3.0, 0.5]    # 样本3 预测类别3
])
targets = torch.tensor([0, 1, 3])  # 真实标签

print(f"logits shape: {logits.shape}")
print(f"targets: {targets}")

# 4.1 CrossEntropyLoss（交叉熵损失）
ce_loss = nn.CrossEntropyLoss()
loss = ce_loss(logits, targets)
print(f"\nCrossEntropyLoss: {loss.item():.4f}")

print("""
CrossEntropyLoss 注意事项：
- 输入是 logits（未经 softmax）
- targets 是类别索引（不是 one-hot）
- 内部会自动应用 softmax
""")

# 手动计算验证
import torch.nn.functional as F
log_probs = F.log_softmax(logits, dim=1)
loss_manual = F.nll_loss(log_probs, targets)
print(f"手动计算 (log_softmax + nll_loss): {loss_manual.item():.4f}")

# 4.2 NLLLoss（负对数似然损失）
# 输入需要是 log 概率
nll_loss = nn.NLLLoss()
loss = nll_loss(log_probs, targets)
print(f"\nNLLLoss: {loss.item():.4f}")

# 4.3 带权重的 CrossEntropyLoss
weights = torch.tensor([1.0, 2.0, 1.0, 3.0, 1.0])  # 类别权重
ce_weighted = nn.CrossEntropyLoss(weight=weights)
loss = ce_weighted(logits, targets)
print(f"\nWeighted CrossEntropyLoss: {loss.item():.4f}")

# 4.4 标签平滑
ce_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
loss = ce_smooth(logits, targets)
print(f"CrossEntropyLoss (label_smoothing=0.1): {loss.item():.4f}")


# ============================================================
# 5. 其他损失函数
# ============================================================

print("\n" + "=" * 60)
print("5. 其他损失函数")
print("=" * 60)

# 5.1 MultiMarginLoss（多分类间隔损失）
margin_loss = nn.MultiMarginLoss()
logits = torch.tensor([[0.5, 1.5, -0.5]])
target = torch.tensor([1])
loss = margin_loss(logits, target)
print(f"MultiMarginLoss: {loss.item():.4f}")

# 5.2 TripletMarginLoss（三元组损失，用于度量学习）
anchor = torch.randn(1, 128)
positive = torch.randn(1, 128)  # 与 anchor 同类
negative = torch.randn(1, 128)  # 与 anchor 不同类

triplet_loss = nn.TripletMarginLoss(margin=1.0)
loss = triplet_loss(anchor, positive, negative)
print(f"\nTripletMarginLoss: {loss.item():.4f}")

# 5.3 CosineEmbeddingLoss（余弦嵌入损失）
input1 = torch.randn(4, 128)
input2 = torch.randn(4, 128)
target = torch.tensor([1, 1, -1, -1])  # 1: 相似, -1: 不相似

cosine_loss = nn.CosineEmbeddingLoss(margin=0.5)
loss = cosine_loss(input1, input2, target)
print(f"\nCosineEmbeddingLoss: {loss.item():.4f}")

# 5.4 KLDivLoss（KL 散度）
kl_loss = nn.KLDivLoss(reduction='batchmean')
input_log = F.log_softmax(torch.randn(3, 5), dim=1)
target = F.softmax(torch.randn(3, 5), dim=1)
loss = kl_loss(input_log, target)
print(f"\nKLDivLoss: {loss.item():.4f}")


# ============================================================
# 6. 损失函数选择指南
# ============================================================

print("\n" + "=" * 60)
print("6. 损失函数选择指南")
print("=" * 60)

print("""
任务类型              推荐损失函数
─────────────────────────────────────
回归
  一般               MSELoss
  对异常值敏感        L1Loss / HuberLoss
  平滑               SmoothL1Loss

二分类
  输出是概率         BCELoss
  输出是 logits      BCEWithLogitsLoss (推荐)

多分类
  一般               CrossEntropyLoss
  类别不平衡         Weighted CrossEntropyLoss
  标签噪声           Label Smoothing

度量学习
  三元组             TripletMarginLoss
  对比               ContrastiveLoss
  余弦               CosineEmbeddingLoss
""")


# ============================================================
# 7. 自定义损失函数
# ============================================================

print("\n" + "=" * 60)
print("7. 自定义损失函数")
print("=" * 60)

# 方法1：使用函数
def custom_mse_loss(pred, target):
    """自定义 MSE 损失"""
    return torch.mean((pred - target) ** 2)

pred = torch.tensor([1.0, 2.0, 3.0])
target = torch.tensor([1.5, 2.0, 2.5])
loss = custom_mse_loss(pred, target)
print(f"自定义函数损失: {loss.item():.4f}")

# 方法2：继承 nn.Module
class WeightedMSELoss(nn.Module):
    """带权重的 MSE 损失"""

    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, pred, target):
        return torch.mean(self.weights * (pred - target) ** 2)

weights = torch.tensor([1.0, 2.0, 3.0])
weighted_mse = WeightedMSELoss(weights)
loss = weighted_mse(pred, target)
print(f"自定义 Module 损失: {loss.item():.4f}")

# 方法3：组合多个损失
class CombinedLoss(nn.Module):
    """组合损失：MSE + L1"""

    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        l1_loss = self.l1(pred, target)
        return self.alpha * mse_loss + (1 - self.alpha) * l1_loss

combined = CombinedLoss(alpha=0.7)
loss = combined(pred, target)
print(f"组合损失: {loss.item():.4f}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("损失函数学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 回归用 MSELoss/L1Loss
2. 二分类用 BCEWithLogitsLoss
3. 多分类用 CrossEntropyLoss
4. 注意输入格式（logits vs 概率）
5. 可以自定义损失函数

下一步：学习 04_optimizers.py 了解优化器
    """)
