"""
词嵌入：将词转换为向量
====================

本文件介绍词嵌入的概念和 PyTorch 中的 Embedding 层。
运行方式：python 02_word_embedding.py
"""

import torch
import torch.nn as nn

print("=" * 60)
print("词嵌入 (Word Embedding)")
print("=" * 60)


# ============================================================
# 1. 为什么需要词嵌入？
# ============================================================

print("\n" + "=" * 60)
print("1. 为什么需要词嵌入？")
print("=" * 60)

print("""
词嵌入的作用：
- 将离散的词转换为连续的向量
- 语义相近的词在向量空间中距离近
- 可以学习词之间的语义关系

One-Hot 的问题：
- 维度等于词表大小，非常稀疏
- 无法表示词之间的相似性
- 所有词的距离都相等
""")


# ============================================================
# 2. One-Hot 编码
# ============================================================

print("\n" + "=" * 60)
print("2. One-Hot 编码")
print("=" * 60)

vocab_size = 10
word_idx = torch.tensor([3])  # 第 3 个词

# One-Hot 编码
one_hot = torch.zeros(vocab_size)
one_hot[word_idx] = 1
print(f"词索引: {word_idx.item()}")
print(f"One-Hot: {one_hot.tolist()}")


# ============================================================
# 3. nn.Embedding 基础
# ============================================================

print("\n" + "=" * 60)
print("3. nn.Embedding 基础")
print("=" * 60)

# 创建嵌入层
vocab_size = 100
embedding_dim = 32
embedding = nn.Embedding(vocab_size, embedding_dim)

print(f"嵌入层参数:")
print(f"  num_embeddings (词表大小): {vocab_size}")
print(f"  embedding_dim (嵌入维度): {embedding_dim}")
print(f"  权重 shape: {embedding.weight.shape}")

# 使用嵌入层
word_indices = torch.tensor([1, 5, 10])
vectors = embedding(word_indices)

print(f"\n输入索引: {word_indices.tolist()}")
print(f"输出向量 shape: {vectors.shape}")
print(f"第 1 个词的向量 (前 5 维): {vectors[0, :5].tolist()}")


# ============================================================
# 4. 批量处理
# ============================================================

print("\n" + "=" * 60)
print("4. 批量处理")
print("=" * 60)

# 批量输入
batch_size = 4
seq_len = 10

# (batch_size, seq_len) 的索引张量
indices = torch.randint(0, vocab_size, (batch_size, seq_len))
embedded = embedding(indices)

print(f"输入 shape: {indices.shape}")
print(f"输出 shape: {embedded.shape}")
print("  (batch_size, seq_len, embedding_dim)")


# ============================================================
# 5. 预训练词嵌入
# ============================================================

print("\n" + "=" * 60)
print("5. 预训练词嵌入")
print("=" * 60)

# 使用预训练权重初始化
pretrained_weights = torch.randn(vocab_size, embedding_dim)
embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=True)

print(f"预训练嵌入:")
print(f"  权重 shape: {embedding.weight.shape}")
print(f"  freeze=True: 训练时权重不更新")

# 可微调的预训练嵌入
embedding_finetune = nn.Embedding.from_pretrained(pretrained_weights, freeze=False)
print(f"  freeze=False: 训练时权重会更新")


# ============================================================
# 6. 词嵌入可视化
# ============================================================

print("\n" + "=" * 60)
print("6. 词嵌入的性质")
print("=" * 60)

# 创建简单的嵌入层
embedding = nn.Embedding(100, 3)

# 计算词之间的余弦相似度
def cosine_similarity(v1, v2):
    return torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2))

word1 = embedding(torch.tensor(1))
word2 = embedding(torch.tensor(2))
word3 = embedding(torch.tensor(50))

sim_1_2 = cosine_similarity(word1, word2)
sim_1_3 = cosine_similarity(word1, word3)

print(f"词 1 和词 2 的相似度: {sim_1_2.item():.4f}")
print(f"词 1 和词 50 的相似度: {sim_1_3.item():.4f}")


# ============================================================
# 7. 在模型中使用 Embedding
# ============================================================

print("\n" + "=" * 60)
print("7. 在模型中使用 Embedding")
print("=" * 60)

class TextClassifier(nn.Module):
    """简单的文本分类器"""

    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.fc = nn.Linear(embedding_dim, hidden_size)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        x = x.mean(dim=1)      # (batch_size, embedding_dim) - 平均池化
        x = self.fc(x)
        x = self.relu(x)
        x = self.classifier(x)
        return x

model = TextClassifier(vocab_size=1000, embedding_dim=64, hidden_size=32, num_classes=2)
print(f"模型结构:\n{model}")

# 测试
batch_size = 8
seq_len = 20
x = torch.randint(0, 1000, (batch_size, seq_len))
output = model(x)
print(f"\n输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 8. Embedding 的进阶用法
# ============================================================

print("\n" + "=" * 60)
print("8. Embedding 的进阶用法")
print("=" * 60)

# padding_idx: 指定填充索引，其嵌入始终为 0
embedding_with_pad = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
print(f"padding_idx=0:")
print(f"  索引 0 的嵌入: {embedding_with_pad(torch.tensor(0))[:5].tolist()}")

# max_norm: 限制嵌入向量的范数
embedding_norm = nn.Embedding(vocab_size, embedding_dim, max_norm=1.0)
print(f"\nmax_norm=1.0:")
print(f"  嵌入向量范数被限制在 1.0 以内")

# scale_grad_by_freq: 按频率缩放梯度
embedding_freq = nn.Embedding(vocab_size, embedding_dim, scale_grad_by_freq=True)
print(f"\nscale_grad_by_freq=True:")
print(f"  低频词的梯度会被放大")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("词嵌入学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. nn.Embedding 将词索引转换为向量
2. 嵌入维度是超参数，通常 50-300
3. 可以使用预训练嵌入
4. padding_idx 用于处理填充

下一步：学习 03_rnn_basics.py 了解 RNN
    """)
