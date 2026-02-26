"""
多头注意力：并行计算多个注意力
============================

本文件介绍多头注意力机制。
运行方式：python 02_multihead_attention.py
"""

import torch
import torch.nn as nn
import math

print("=" * 60)
print("多头注意力")
print("=" * 60)


# ============================================================
# 1. 多头注意力简介
# ============================================================

print("\n" + "=" * 60)
print("1. 多头注意力简介")
print("=" * 60)

print("""
多头注意力的思想：
- 将嵌入维度分成多个头
- 每个头独立计算注意力
- 最后拼接所有头的输出

为什么需要多头？
- 不同的头可以学习不同的关系
- 有的头关注语法，有的头关注语义
- 增强模型的表达能力

公式：
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)
""")


# ============================================================
# 2. 手动实现多头注意力
# ============================================================

print("\n" + "=" * 60)
print("2. 手动实现多头注意力")
print("=" * 60)

class MultiHeadAttention(nn.Module):
    """多头注意力实现"""

    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()

        # 线性变换
        Q = self.W_q(x)  # (batch_size, seq_len, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # 分成多个头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # 现在 shape: (batch_size, num_heads, seq_len, d_k)

        # 计算注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attention = torch.softmax(scores, dim=-1)

        # 加权求和
        output = torch.matmul(attention, V)  # (batch_size, num_heads, seq_len, d_k)

        # 拼接所有头
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 最终线性变换
        output = self.W_o(output)

        return output, attention

# 测试
d_model = 512
num_heads = 8
batch_size = 2
seq_len = 10

mha = MultiHeadAttention(d_model, num_heads)
x = torch.randn(batch_size, seq_len, d_model)

output, attention = mha(x)

print(f"输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")
print(f"注意力权重 shape: {attention.shape}")


# ============================================================
# 3. 使用 nn.MultiheadAttention
# ============================================================

print("\n" + "=" * 60)
print("3. 使用 nn.MultiheadAttention")
print("=" * 60)

# PyTorch 内置的多头注意力
mha = nn.MultiheadAttention(
    embed_dim=d_model,
    num_heads=num_heads,
    batch_first=True
)

# 输入格式
x = torch.randn(batch_size, seq_len, d_model)

# 自注意力
output, attention = mha(x, x, x, need_weights=True)

print(f"nn.MultiheadAttention 输出 shape: {output.shape}")
print(f"注意力权重 shape: {attention.shape}")


# ============================================================
# 4. 交叉注意力
# ============================================================

print("\n" + "=" * 60)
print("4. 交叉注意力")
print("=" * 60)

print("""
交叉注意力 vs 自注意力：

自注意力：
- Q, K, V 都来自同一个输入
- 用于编码器

交叉注意力：
- Q 来自一个输入（解码器）
- K, V 来自另一个输入（编码器输出）
- 用于解码器
""")

# 交叉注意力示例
encoder_output = torch.randn(batch_size, seq_len, d_model)  # 编码器输出
decoder_input = torch.randn(batch_size, seq_len // 2, d_model)  # 解码器输入

# Q 来自解码器，K, V 来自编码器
output, attention = mha(
    query=decoder_input,
    key=encoder_output,
    value=encoder_output,
    need_weights=True
)

print(f"解码器输入 shape: {decoder_input.shape}")
print(f"编码器输出 shape: {encoder_output.shape}")
print(f"交叉注意力输出 shape: {output.shape}")


# ============================================================
# 5. 多头注意力的参数
# ============================================================

print("\n" + "=" * 60)
print("5. 多头注意力的参数")
print("=" * 60)

mha = nn.MultiheadAttention(embed_dim=512, num_heads=8)
total_params = sum(p.numel() for p in mha.parameters())
print(f"多头注意力参数数量: {total_params:,}")

print("""
参数计算：
- W_q: d_model × d_model = 512 × 512 = 262,144
- W_k: d_model × d_model = 262,144
- W_v: d_model × d_model = 262,144
- W_o: d_model × d_model = 262,144
- 总计: 1,048,576 参数

注意：多头注意力的参数量与头数无关！
只是将 d_model 分割成 num_heads 个 d_k
""")


# ============================================================
# 6. 实际应用示例
# ============================================================

print("\n" + "=" * 60)
print("6. 实际应用示例")
print("=" * 60)

class TransformerEncoderLayer(nn.Module):
    """简化版的 Transformer 编码器层"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 自注意力 + 残差连接
        attn_output, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_output))

        # 前馈网络 + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x

# 使用
encoder_layer = TransformerEncoderLayer(d_model=512, num_heads=8, d_ff=2048)
x = torch.randn(2, 10, 512)
output = encoder_layer(x)

print(f"Transformer 编码器层")
print(f"输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("多头注意力学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 多头注意力并行计算多个注意力
2. 每个头学习不同的表示
3. nn.MultiheadAttention 是内置实现
4. 自注意力和交叉注意力的区别

下一步：学习 03_positional_encoding.py 了解位置编码
    """)
