"""
位置编码：为 Transformer 提供位置信息
===================================

本文件介绍位置编码的原理和实现。
运行方式：python 03_positional_encoding.py
"""

import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

print("=" * 60)
print("位置编码")
print("=" * 60)


# ============================================================
# 1. 为什么需要位置编码？
# ============================================================

print("\n" + "=" * 60)
print("1. 为什么需要位置编码？")
print("=" * 60)

print("""
Transformer 的问题：
- 自注意力是置换不变的
- 无法区分 "我爱你" 和 "你爱我"
- 需要额外的位置信息

解决方案：
- 位置编码 (Positional Encoding)
- 为每个位置添加一个向量
- 位置编码 + 词嵌入 = 带位置信息的表示

位置编码的要求：
- 每个位置有唯一的编码
- 不同位置的距离应该一致
- 能够泛化到任意长度
""")


# ============================================================
# 2. 正弦余弦位置编码
# ============================================================

print("\n" + "=" * 60)
print("2. 正弦余弦位置编码")
print("=" * 60)

class PositionalEncoding(nn.Module):
    """正弦余弦位置编码"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 计算位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算分母中的指数项
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 偶数维度用 sin，奇数维度用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 添加 batch 维度
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        # 注册为 buffer（不参与训练）
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

# 使用
d_model = 512
pos_encoder = PositionalEncoding(d_model)

x = torch.randn(2, 100, d_model)
output = pos_encoder(x)

print(f"输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")
print(f"位置编码 shape: {pos_encoder.pe.shape}")


# ============================================================
# 3. 位置编码可视化
# ============================================================

print("\n" + "=" * 60)
print("3. 位置编码可视化")
print("=" * 60)

# 提取位置编码
pe = pos_encoder.pe[0, :50, :64].numpy()  # 取前 50 个位置，前 64 维

print("位置编码形状:", pe.shape)
print("""
位置编码的特点：
- 不同位置有不同的编码
- 相邻位置的编码相似
- 低频分量变化慢，高频分量变化快
""")


# ============================================================
# 4. 可学习的位置编码
# ============================================================

print("\n" + "=" * 60)
print("4. 可学习的位置编码")
print("=" * 60)

class LearnedPositionalEncoding(nn.Module):
    """可学习的位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # 可学习的位置嵌入
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.size()
        positions = torch.arange(seq_len, device=x.device)
        pos_encoding = self.pos_embedding(positions)
        return x + pos_encoding

learned_pe = LearnedPositionalEncoding(d_model)
output = learned_pe(x)

print(f"可学习位置编码参数数量: {sum(p.numel() for p in learned_pe.parameters()):,}")

print("""
可学习 vs 固定位置编码：

固定（正弦余弦）：
- 不需要学习
- 可以泛化到任意长度
- 原始 Transformer 使用

可学习：
- 可以学习到更好的位置表示
- 有最大长度限制
- BERT、GPT 使用
""")


# ============================================================
# 5. 相对位置编码
# ============================================================

print("\n" + "=" * 60)
print("5. 相对位置编码")
print("=" * 60)

print("""
相对位置编码：
- 不编码绝对位置，而是相对位置
- 关注 token 之间的距离
- T5、DeBERTa 等模型使用

旋转位置编码 (RoPE)：
- 结合了绝对和相对位置信息
- LLaMA、GLM 等使用
- 通过旋转矩阵实现
""")


# ============================================================
# 6. 位置编码的变体
# ============================================================

print("\n" + "=" * 60)
print("6. 位置编码的变体")
print("=" * 60)

print("""
不同模型的位置编码：

原始 Transformer:
- 正弦余弦位置编码
- 加在输入上

BERT:
- 可学习的绝对位置编码
- 加在输入上

GPT:
- 可学习的绝对位置编码
- 加在输入上

T5:
- 相对位置编码
- 加在注意力计算中

LLaMA:
- 旋转位置编码 (RoPE)
- 应用在 Q 和 K 上

ALiBi:
- 线性偏置注意力
- 不需要位置编码
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("位置编码学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. Transformer 需要位置编码来感知顺序
2. 正弦余弦编码是固定编码
3. 可学习编码更灵活但有长度限制
4. 现代模型使用 RoPE 等更先进的方法

下一步：学习 04_transformer_block.py 组装完整的 Transformer
    """)
