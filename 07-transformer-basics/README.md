# Transformer 基础：注意力机制、位置编码

本章介绍 Transformer 架构，这是现代 LLM 的基础。

## Transformer 简介

Transformer 是 2017 年提出的架构，彻底改变了 NLP 领域：
- 完全基于注意力机制
- 没有循环结构，可以并行计算
- 能够处理长距离依赖

## 核心组件

### 注意力机制

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

- Q (Query): 查询
- K (Key): 键
- V (Value): 值

### 多头注意力

将注意力分成多个头，每个头学习不同的表示。

### 位置编码

由于没有循环结构，需要位置编码来提供位置信息。

### 前馈网络 (FFN)

每个 Transformer 块包含一个前���网络。

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_attention.py` | 缩放点积注意力 | 注意力机制基础 |
| `02_multihead_attention.py` | 多头注意力 | nn.MultiheadAttention |
| `03_positional_encoding.py` | 位置编码 | 正弦余弦编码 |
| `04_transformer_block.py` | Transformer 块 | 完整编码器层 |

## Transformer 架构

```
输入 → 嵌入 → 位置编码 →
  ↓
[N × Transformer Block]
  - 多头注意力
  - 残差连接 + LayerNorm
  - 前馈网络
  - 残差连接 + LayerNorm
  ↓
输出
```

## 学习建议

1. **理解注意力机制**：这是 Transformer 的核心
2. **理解位置编码**：为什么需要它
3. **理解残差连接**：帮助训练深层网络
4. **动手实现**：从简单到复杂

## 下一步

完成本章学习后，继续学习 [08-llm-intro](../08-llm-intro/) 入门大语言模型。
