"""
文本预处理：分词、词表、填充
===========================

本文件介绍 NLP 中的文本预处理技术。
运行方式：python 01_text_preprocessing.py
"""

import torch
from collections import Counter

print("=" * 60)
print("文本预处理")
print("=" * 60)


# ============================================================
# 1. 分词 (Tokenization)
# ============================================================

print("\n" + "=" * 60)
print("1. 分词 (Tokenization)")
print("=" * 60)

# 简单的空格分词
def simple_tokenize(text):
    """简单的空格分词"""
    return text.lower().split()

text = "Hello World! This is a simple example."
tokens = simple_tokenize(text)
print(f"原文: {text}")
print(f"分词: {tokens}")

# 带标点处理的分词
import re

def tokenize_with_punctuation(text):
    """处理标点的分词"""
    # 转小写
    text = text.lower()
    # 分离标点
    text = re.sub(r'([.,!?])', r' \1', text)
    return text.split()

text = "Hello, World! How are you?"
tokens = tokenize_with_punctuation(text)
print(f"\n处理标点: {tokens}")


# ============================================================
# 2. 构建词表 (Vocabulary)
# ============================================================

print("\n" + "=" * 60)
print("2. 构建词表 (Vocabulary)")
print("=" * 60)

class Vocabulary:
    """简单的词表类"""

    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = Counter()

    def build(self, texts):
        """从文本列表构建词表"""
        # 统计词频
        for text in texts:
            tokens = simple_tokenize(text)
            self.word_freq.update(tokens)

        # 添加特殊标记
        self.word2idx = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        self.idx2word = {0: '<PAD>', 1: '<UNK>', 2: '<SOS>', 3: '<EOS>'}

        # 添加满足频率要求的词
        idx = 4
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

        return self

    def __len__(self):
        return len(self.word2idx)

    def encode(self, text):
        """将文本转换为索引序列"""
        tokens = simple_tokenize(text)
        return [self.word2idx.get(t, 1) for t in tokens]  # 1 是 <UNK>

    def decode(self, indices):
        """将索引序列转换为文本"""
        return ' '.join([self.idx2word.get(i, '<UNK>') for i in indices])

# 构建词表
texts = [
    "Hello world",
    "Hello PyTorch",
    "PyTorch is great",
    "Hello great world"
]

vocab = Vocabulary(min_freq=1)
vocab.build(texts)

print(f"词表大小: {len(vocab)}")
print(f"word2idx: {vocab.word2idx}")

# 编码和解码
text = "Hello PyTorch world"
encoded = vocab.encode(text)
decoded = vocab.decode(encoded)
print(f"\n编码: '{text}' -> {encoded}")
print(f"解码: {encoded} -> '{decoded}'")


# ============================================================
# 3. 序列填充 (Padding)
# ============================================================

print("\n" + "=" * 60)
print("3. 序列填充 (Padding)")
print("=" * 60)

def pad_sequences(sequences, pad_value=0, max_len=None):
    """填充序列到相同长度"""
    if max_len is None:
        max_len = max(len(seq) for seq in sequences)

    padded = []
    for seq in sequences:
        if len(seq) >= max_len:
            padded.append(seq[:max_len])
        else:
            padded.append(seq + [pad_value] * (max_len - len(seq)))

    return padded

# 示例
sequences = [
    [1, 2, 3],
    [4, 5],
    [6, 7, 8, 9, 10]
]

padded = pad_sequences(sequences, pad_value=0)
print(f"原始序列: {sequences}")
print(f"填充后: {padded}")

# 转换为张量
padded_tensor = torch.tensor(padded)
print(f"张量 shape: {padded_tensor.shape}")


# ============================================================
# 4. 使用 PyTorch 的工具
# ============================================================

print("\n" + "=" * 60)
print("4. 使用 PyTorch 的工具")
print("=" * 60)

from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

# pad_sequence 示例
sequences = [
    torch.tensor([1, 2, 3]),
    torch.tensor([4, 5]),
    torch.tensor([6, 7, 8, 9])
]

# 填充
padded = pad_sequence(sequences, batch_first=True, padding_value=0)
print(f"pad_sequence:\n{padded}")

# 获取长度
lengths = torch.tensor([len(s) for s in sequences])
print(f"\n序列长度: {lengths}")


# ============================================================
# 5. 完整的文本预处理流程
# ============================================================

print("\n" + "=" * 60)
print("5. 完整的文本预处理流程")
print("=" * 60)

class TextProcessor:
    """完整的文本预处理器"""

    def __init__(self, min_freq=1, max_len=None):
        self.min_freq = min_freq
        self.max_len = max_len
        self.vocab = None

    def fit(self, texts):
        """构建词表"""
        self.vocab = Vocabulary(min_freq=self.min_freq)
        self.vocab.build(texts)
        return self

    def transform(self, texts):
        """转换文本为张量"""
        sequences = [self.vocab.encode(text) for text in texts]

        if self.max_len:
            padded = pad_sequences(sequences, pad_value=0, max_len=self.max_len)
        else:
            padded = pad_sequences(sequences, pad_value=0)

        return torch.tensor(padded)

    def fit_transform(self, texts):
        """构建词表并转换"""
        return self.fit(texts).transform(texts)

# 使用示例
texts = [
    "I love PyTorch",
    "PyTorch is great for deep learning",
    "Deep learning is fun"
]

processor = TextProcessor(min_freq=1, max_len=10)
tensor = processor.fit_transform(texts)

print(f"输入文本数: {len(texts)}")
print(f"词表大小: {len(processor.vocab)}")
print(f"输出张量 shape: {tensor.shape}")
print(f"输出张量:\n{tensor}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("文本预处理学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 分词是将文本切分为词元
2. 词表将词映射到索引
3. 填充使序列长度一致
4. 使用 <PAD>, <UNK> 等特殊标记

下一步：学习 02_word_embedding.py 了解词嵌入
    """)
