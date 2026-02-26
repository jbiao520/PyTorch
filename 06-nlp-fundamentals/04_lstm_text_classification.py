"""
LSTM 文本分类：完整的 NLP 示例
=============================

本文件实现一个完整的 LSTM 文本分类模型。
运行方式：python 04_lstm_text_classification.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("LSTM 文本分类")
print("=" * 60)


# ============================================================
# 1. LSTM 简介
# ============================================================

print("\n" + "=" * 60)
print("1. LSTM 简介")
print("=" * 60)

print("""
LSTM (Long Short-Term Memory):
- 解决 RNN 的长期依赖问题
- 使用门控机制控制信息流

LSTM 的三个门：
- 遗忘门 (Forget Gate): 决定丢弃哪些信息
- 输入门 (Input Gate): 决定存储哪些新信息
- 输出门 (Output Gate): 决定输出哪些信息

LSTM vs RNN:
- RNN: 简单，但有梯度消失问题
- LSTM: 复杂，但能处理长期依赖
- GRU: LSTM 的简化版，性能接近
""")


# ============================================================
# 2. 准备数据
# ============================================================

print("\n" + "=" * 60)
print("2. 准备数据")
print("=" * 60)

# 模拟文本分类数据
torch.manual_seed(42)

vocab_size = 1000
embedding_dim = 64
hidden_size = 128
num_classes = 3
num_samples = 1000
max_seq_len = 20

# 生成随机数据
X = torch.randint(0, vocab_size, (num_samples, max_seq_len))
y = torch.randint(0, num_classes, (num_samples,))

# 划分数据
train_size = int(0.8 * num_samples)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 创建 DataLoader
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

print(f"训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}")


# ============================================================
# 3. 定义 LSTM 模型
# ============================================================

print("\n" + "=" * 60)
print("3. 定义 LSTM 模型")
print("=" * 60)

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes, num_layers=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        # 双向 LSTM 输出维度是 2 * hidden_size
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)

        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # hidden: (num_layers * 2, batch_size, hidden_size)

        # 取最后一层的双向输出
        hidden_forward = hidden[-2, :, :]  # 前向最后一层
        hidden_backward = hidden[-1, :, :]  # 后向最后一层
        hidden_concat = torch.cat([hidden_forward, hidden_backward], dim=1)

        # 分类
        out = self.dropout(hidden_concat)
        out = self.fc(out)
        return out

model = LSTMClassifier(vocab_size, embedding_dim, hidden_size, num_classes)
print(f"模型结构:\n{model}")

total_params = sum(p.numel() for p in model.parameters())
print(f"\n参数数量: {total_params:,}")


# ============================================================
# 4. 训练模型
# ============================================================

print("\n" + "=" * 60)
print("4. 训练模型")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return total_loss / len(train_loader), correct / total

def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    return total_loss / len(test_loader), correct / total

num_epochs = 10

for epoch in range(num_epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}%")
    print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc*100:.2f}%")


# ============================================================
# 5. GRU 对比
# ============================================================

print("\n" + "=" * 60)
print("5. GRU 对比")
print("=" * 60)

class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        _, hidden = self.gru(embedded)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(hidden)

print("""
GRU vs LSTM:
- GRU 参数更少，训练更快
- LSTM 更适合超长序列
- 对于大多数任务，性能接近

GRU 的门：
- 重置门 (Reset Gate)
- 更新门 (Update Gate)

LSTM 的门：
- 遗忘门 (Forget Gate)
- 输入门 (Input Gate)
- 输出门 (Output Gate)
""")


# ============================================================
# 6. 使用预训练词向量
# ============================================================

print("\n" + "=" * 60)
print("6. 使用预训练词向量")
print("=" * 60)

print("""
使用预训练词向量（如 Word2Vec, GloVe）的步骤：

1. 加载预训练向量
   from gensim.models import KeyedVectors
   word2vec = KeyedVectors.load_word2vec_format('path/to/model.bin')

2. 创建嵌入矩阵
   embedding_matrix = torch.zeros(vocab_size, embedding_dim)
   for word, idx in vocab.word2idx.items():
       if word in word2vec:
           embedding_matrix[idx] = torch.tensor(word2vec[word])

3. 初始化 Embedding 层
   embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)

4. 在模型中使用
   model.embedding = embedding
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("LSTM 文本分类学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. LSTM 解决了 RNN 的长期依赖问题
2. 双向 LSTM 同时考虑过去和未来
3. 使用最后一层的隐藏状态进行分类
4. GRU 是 LSTM 的简化版

NLP 基础部分完成！

下一步：学习 07-transformer-basics 了解 Transformer 架构
    """)
