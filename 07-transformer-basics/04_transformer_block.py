"""
Transformer 块：组装完整的 Transformer
====================================

本文件实现一个完整的 Transformer 编码器块。
运行方式：python 04_transformer_block.py
"""

import torch
import torch.nn as nn
import math

print("=" * 60)
print("Transformer 块")
print("=" * 60)


# ============================================================
# 1. Transformer 块的组成
# ============================================================

print("\n" + "=" * 60)
print("1. Transformer 块的组成")
print("=" * 60)

print("""
一个 Transformer 编码器块包含：

1. 多头自注意力 (Multi-Head Self-Attention)
   - 残差连接 (Residual Connection)
   - Layer Normalization

2. 前馈网络 (Feed-Forward Network)
   - 两层线性变换 + ReLU/GELU
   - 残差连接
   - Layer Normalization

公式：
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
""")


# ============================================================
# 2. 实现完整的 Transformer 块
# ============================================================

print("\n" + "=" * 60)
print("2. 实现完整的 Transformer 块")
print("=" * 60)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerEncoderBlock(nn.Module):
    """完整的 Transformer 编码器块"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # 多头注意力
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),  # 或 nn.ReLU()
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-Norm 结构 (现代 Transformer 常用)
        # 自注意力子层
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, need_weights=False, attn_mask=mask)
        x = self.dropout(x)
        x = residual + x

        # 前馈网络子层
        residual = x
        x = self.norm2(x)
        x = self.feed_forward(x)
        x = residual + x

        return x

class TransformerEncoder(nn.Module):
    """Transformer 编码器"""

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, num_classes, dropout=0.1):
        super().__init__()

        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model)

        # Transformer 块
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 最终的 LayerNorm
        self.norm = nn.LayerNorm(d_model)

        # 分类头
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, mask=None):
        # 词嵌入 + 位置编码
        x = self.embedding(x)
        x = self.pos_encoding(x)

        # 通过 Transformer 层
        for layer in self.layers:
            x = layer(x, mask)

        # 最终归一化
        x = self.norm(x)

        # 取 [CLS] 位置或平均池化
        x = x.mean(dim=1)  # 平均池化

        # 分类
        x = self.classifier(x)

        return x

# 创建模型
model = TransformerEncoder(
    vocab_size=10000,
    d_model=512,
    num_heads=8,
    d_ff=2048,
    num_layers=6,
    num_classes=2
)

print(f"模型结构:\n{model}")

total_params = sum(p.numel() for p in model.parameters())
print(f"\n参数数量: {total_params:,}")

# 测试
batch_size = 4
seq_len = 128
x = torch.randint(0, 10000, (batch_size, seq_len))

output = model(x)
print(f"\n输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 3. Pre-Norm vs Post-Norm
# ============================================================

print("\n" + "=" * 60)
print("3. Pre-Norm vs Post-Norm")
print("=" * 60)

print("""
Post-Norm (原始 Transformer):
x = LayerNorm(x + Sublayer(x))

Pre-Norm (现代 Transformer):
x = x + Sublayer(LayerNorm(x))

Pre-Norm 的优点：
- 训练更稳定
- 梯度流动更顺畅
- 适合更深的网络

现代模型 (GPT, LLaMA 等) 都使用 Pre-Norm
""")


# ============================================================
# 4. 使用 PyTorch 内置的 Transformer
# ============================================================

print("\n" + "=" * 60)
print("4. 使用 PyTorch 内置的 Transformer")
print("=" * 60)

# PyTorch 提供了完整的 Transformer 模块
encoder_layer = nn.TransformerEncoderLayer(
    d_model=512,
    nhead=8,
    dim_feedforward=2048,
    dropout=0.1,
    batch_first=True
)

encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

x = torch.randn(4, 128, 512)
output = encoder(x)

print(f"PyTorch TransformerEncoder 输出 shape: {output.shape}")


# ============================================================
# 5. 完整的文本分类示例
# ============================================================

print("\n" + "=" * 60)
print("5. 完整的文本分类示例")
print("=" * 60)

# 模拟训练
model = TransformerEncoder(
    vocab_size=10000,
    d_model=256,
    num_heads=8,
    d_ff=512,
    num_layers=4,
    num_classes=3
)

# 模拟数据
X = torch.randint(0, 10000, (100, 64))
y = torch.randint(0, 3, (100,))

# 训练设置
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 训练几个 epoch
model.train()
for epoch in range(3):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

print("\n训练完成！")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Transformer 块学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. Transformer 块 = 注意力 + FFN + 残差 + LayerNorm
2. Pre-Norm 比Post-Norm 更稳定
3. 可以堆叠多层获得更强的表达能力
4. PyTorch 提供了内置的 Transformer 模块

Transformer 基础部分完成！

下一步：学习 08-llm-intro 入门大语言模型
    """)
