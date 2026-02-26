"""
缩放点积注意力：Transformer 的核心
=================================

本文件介绍注意力机制的基本原理。
运行方式：python 01_attention.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

print("=" * 60)
print("缩放点积注意力")
print("=" * 60)


# ============================================================
# 1. 注意力机制简介
# ============================================================

print("\n" + "=" * 60)
print("1. 注意力机制简介")
print("=" * 60)

print("""
注意力机制的核心思想：
- 不是平均处理所有信息
- 根据相关性分配不同的权重
- "关注"重要的部分

在 Transformer 中：
- Query (Q): 我在找什么
- Key (K): 每个位置的特征
- Value (V): 每个位置的实际内容

公式：Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
""")


# ============================================================
# 2. 手动实现注意力
# ============================================================

print("\n" + "=" * 60)
print("2. 手动实现注意力")
print("=" * 60)

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力

    Args:
        Q: (batch_size, num_heads, seq_len, d_k)
        K: (batch_size, num_heads, seq_len, d_k)
        V: (batch_size, num_heads, seq_len, d_v)
        mask: 可选的掩码

    Returns:
        output: 注意力输出
        attention_weights: 注意力权重
    """
    d_k = Q.size(-1)

    # 计算注意力分数: QK^T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用掩码（如果有）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Softmax 得到注意力权重
    attention_weights = F.softmax(scores, dim=-1)

    # 加权求和
    output = torch.matmul(attention_weights, V)

    return output, attention_weights

# 测试
batch_size = 2
num_heads = 4
seq_len = 5
d_k = d_v = 64

Q = torch.randn(batch_size, num_heads, seq_len, d_k)
K = torch.randn(batch_size, num_heads, seq_len, d_k)
V = torch.randn(batch_size, num_heads, seq_len, d_v)

output, weights = scaled_dot_product_attention(Q, K, V)

print(f"输入 shape: Q={Q.shape}, K={K.shape}, V={V.shape}")
print(f"输出 shape: {output.shape}")
print(f"注意力权重 shape: {weights.shape}")
print(f"注意力权重和: {weights[0, 0, 0, :].sum().item():.4f}")  # 应该是 1


# ============================================================
# 3. 注意力权重可视化
# ============================================================

print("\n" + "=" * 60)
print("3. 注意力权重示例")
print("=" * 60)

# 简单示例：4 个词的序列
seq_len = 4
d_k = 8

# Q, K, V (batch=1, heads=1)
Q = torch.tensor([[[1, 0, 0, 0, 0, 0, 0, 0],
                   [0, 1, 0, 0, 0, 0, 0, 0],
                   [0, 0, 1, 0, 0, 0, 0, 0],
                   [0, 0, 0, 1, 0, 0, 0, 0]]], dtype=torch.float32)
K = Q.clone()
V = torch.arange(1, 5).float().view(1, 1, 4, 1).expand(-1, -1, -1, d_k)

output, weights = scaled_dot_product_attention(Q, K, V)

print("注意力权重矩阵 (4x4):")
print(weights[0, 0].numpy())

print("""
解释：
- 每行是一个词对所有词的注意力权重
- 由于 Q 和 K 相同，每个词最关注自己
- 权重和为 1
""")


# ============================================================
# 4. 使用掩码
# ============================================================

print("\n" + "=" * 60)
print("4. 使用掩码")
print("=" * 60)

# 因果掩码：只能看到当前和之前的词
seq_len = 5
causal_mask = torch.tril(torch.ones(seq_len, seq_len))

print("因果掩码 (下三角):")
print(causal_mask.numpy())

Q = torch.randn(1, 1, seq_len, 8)
K = torch.randn(1, 1, seq_len, 8)
V = torch.randn(1, 1, seq_len, 8)

output, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

print("\n使用因果掩码后的注意力权重:")
print(weights[0, 0].numpy())

print("""
因果掩码的作用：
- 每个位置只能关注之前的位置
- 用于自回归生成（如 GPT）
- 防止"作弊"看到未来的词
""")


# ============================================================
# 5. PyTorch 内置函数
# ============================================================

print("\n" + "=" * 60)
print("5. PyTorch 内置函数")
print("=" * 60)

# PyTorch 提供了 F.scaled_dot_product_attention
Q = torch.randn(2, 4, 10, 64)
K = torch.randn(2, 4, 10, 64)
V = torch.randn(2, 4, 10, 64)

# 使用内置函数（更高效）
output = F.scaled_dot_product_attention(Q, K, V)

print(f"PyTorch 内置函数输出 shape: {output.shape}")

print("""
PyTorch 内置函数的优点：
- 更高效（使用优化的实现）
- 支持 Flash Attention
- 支持 memory-efficient attention
""")


# ============================================================
# 6. 自注意力
# ============================================================

print("\n" + "=" * 60)
print("6. 自注意力")
print("=" * 60)

class SelfAttention(nn.Module):
    """自注意力层"""

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

        # Q, K, V 的线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        # x: (batch_size, seq_len, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 注意力
        output, weights = scaled_dot_product_attention(
            Q.unsqueeze(1), K.unsqueeze(1), V.unsqueeze(1), mask
        )

        return output.squeeze(1), weights

# 使用
d_model = 64
self_attn = SelfAttention(d_model)

x = torch.randn(2, 10, d_model)
output, weights = self_attn(x)

print(f"自注意力输入 shape: {x.shape}")
print(f"自注意力输出 shape: {output.shape}")

print("""
自注意力：
- Q, K, V 都来自同一个输入
- 学习序列内部的依赖关系
- Transformer 的核心组件
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("注意力机制学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 注意力计算 QK^T 得到相关性分数
2. Softmax 归一化得到权重
3. 缩放因子 sqrt(d_k) 防止梯度消失
4. 掩码用于控制可见范围

下一步：学习 02_multihead_attention.py 了解多头注意力
    """)
