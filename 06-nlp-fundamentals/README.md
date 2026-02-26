# NLP 基础：文本处理、词嵌入、RNN/LSTM

本章介绍自然语言处理的基础知识，为理解 LLM 打下基础。

## NLP 核心概念

### 文本预处理

将原始文本转换为模型可以处理的数字：
- 分词（Tokenization）
- 构建词表（Vocabulary）
- 序列填充（Padding）

### 词嵌入

将离散的词转换为连续的向量表示：
- One-Hot 编码
- Word2Vec
- nn.Embedding

### 序列模型

处理变长序列的神经网络：
- RNN（循环神经网络）
- LSTM（长短期记忆网络）
- GRU（门控循环单元）

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_text_preprocessing.py` | 文本预处理 | 分词、词表、填充 |
| `02_word_embedding.py` | 词嵌入层 | nn.Embedding 使用 |
| `03_rnn_basics.py` | RNN 基础 | nn.RNN 实现 |
| `04_lstm_text_classification.py` | LSTM 文本分类 | 完整示例 |

## 学习路径

```
文本 → 分词 → 词表 → 索引 → 嵌入 → RNN/LSTM → 输出
```

## 关键概念

### 分词

```python
# 词级别分词
text = "Hello World"
tokens = ["Hello", "World"]

# 字符级别分词
tokens = ["H", "e", "l", "l", "o", " ", "W", "o", "r", "l", "d"]
```

### 词嵌入

```python
import torch.nn as nn

# 创建嵌入层
embedding = nn.Embedding(num_embeddings=10000, embedding_dim=128)

# 输入是词索引
indices = torch.tensor([1, 5, 10])
vectors = embedding(indices)  # shape: (3, 128)
```

### RNN

```python
import torch.nn as nn

# 创建 RNN
rnn = nn.RNN(input_size=128, hidden_size=256, num_layers=2)

# 输入 shape: (seq_len, batch_size, input_size)
output, hidden = rnn(input)
```

## 学习建议

1. **理解序列处理**：NLP 的核心是处理变长序列
2. **掌握嵌入层**：词嵌入是 NLP 的基础
3. **理解 RNN 的局限**：为什么需要 LSTM/GRU
4. **动手实践**：运行代码，观察中间结果

## 下一步

完成本章学习后，继续学习 [07-transformer-basics](../07-transformer-basics/) 了解 Transformer 架构。
