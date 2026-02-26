"""
RNN 基础：循环神经网络
=====================

本文件介绍 RNN 的基本原理和 PyTorch 实现。
运行方式：python 03_rnn_basics.py
"""

import torch
import torch.nn as nn

print("=" * 60)
print("RNN 基础")
print("=" * 60)


# ============================================================
# 1. RNN 简介
# ============================================================

print("\n" + "=" * 60)
print("1. RNN 简介")
print("=" * 60)

print("""
RNN 的特点：
- 处理序列数据
- 有记忆能力（隐藏状态）
- 参数共享（每个时间步使用相同的参数）

RNN 公式：
h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b_h)
y_t = W_hy * h_t + b_y

RNN 的问题：
- 梯度消失/爆炸
- 长期依赖问题
""")


# ============================================================
# 2. nn.RNN 基础
# ============================================================

print("\n" + "=" * 60)
print("2. nn.RNN 基础")
print("=" * 60)

# 创建 RNN
input_size = 32    # 输入特征维度
hidden_size = 64   # 隐藏状态维度
num_layers = 2     # RNN 层数

rnn = nn.RNN(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

print(f"RNN 配置:")
print(f"  input_size: {input_size}")
print(f"  hidden_size: {hidden_size}")
print(f"  num_layers: {num_layers}")
print(f"  batch_first: True")


# ============================================================
# 3. RNN 输入输出
# ============================================================

print("\n" + "=" * 60)
print("3. RNN 输入输出")
print("=" * 60)

batch_size = 4
seq_len = 10

# 输入: (batch_size, seq_len, input_size)
x = torch.randn(batch_size, seq_len, input_size)

# 初始隐藏状态: (num_layers, batch_size, hidden_size)
h0 = torch.zeros(num_layers, batch_size, hidden_size)

# 前向传播
output, hn = rnn(x, h0)

print(f"输入 shape: {x.shape}")
print(f"初始隐藏状态 shape: {h0.shape}")
print(f"输出 shape: {output.shape}")      # (batch_size, seq_len, hidden_size)
print(f"最终隐藏状态 shape: {hn.shape}")  # (num_layers, batch_size, hidden_size)


# ============================================================
# 4. 逐步处理序列
# ============================================================

print("\n" + "=" * 60)
print("4. 逐步处理序列")
print("=" * 60)

# 手动实现简单的 RNN 单元
class SimpleRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.ih = nn.Linear(input_size, hidden_size)
        self.hh = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, h):
        # x: (batch_size, input_size)
        # h: (batch_size, hidden_size)
        h_new = torch.tanh(self.ih(x) + self.hh(h))
        return h_new

# 使用
cell = SimpleRNNCell(input_size, hidden_size)
h = torch.zeros(batch_size, hidden_size)

# 逐时间步处理
outputs = []
for t in range(seq_len):
    h = cell(x[:, t, :], h)
    outputs.append(h)

output_manual = torch.stack(outputs, dim=1)
print(f"手动实现输出 shape: {output_manual.shape}")


# ============================================================
# 5. 双向 RNN
# ============================================================

print("\n" + "=" * 60)
print("5. 双向 RNN")
print("=" * 60)

birnn = nn.RNN(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=1,
    batch_first=True,
    bidirectional=True
)

output, hn = birnn(x)

print(f"双向 RNN:")
print(f"  输出 shape: {output.shape}")  # (batch, seq, 2*hidden)
print(f"  隐藏状态 shape: {hn.shape}")  # (2*num_layers, batch, hidden)

print("""
双向 RNN:
- 同时考虑过去和未来的信息
- 前向和后向各一个 RNN
- 输出维度是 2 * hidden_size
""")


# ============================================================
# 6. RNN 用于文本分类
# ============================================================

print("\n" + "=" * 60)
print("6. RNN 用于文本分类")
print("=" * 60)

class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        _, hn = self.rnn(x)    # hn: (1, batch_size, hidden_size)
        hn = hn.squeeze(0)     # (batch_size, hidden_size)
        out = self.fc(hn)
        return out

model = RNNClassifier(vocab_size=1000, embedding_dim=64, hidden_size=128, num_classes=3)
print(f"RNN 文本分类器:\n{model}")

# 测试
x = torch.randint(0, 1000, (8, 20))
output = model(x)
print(f"\n输入 shape: {x.shape}")
print(f"输出 shape: {output.shape}")


# ============================================================
# 7. RNN 的梯度问题
# ============================================================

print("\n" + "=" * 60)
print("7. RNN 的梯度问题")
print("=" * 60)

print("""
RNN 的问题：

1. 梯度消失
   - 反向传播时梯度指数级衰减
   - 长序列前面时间步的梯度几乎为 0
   - 难以学习长期依赖

2. 梯度爆炸
   - 梯度指数级增长
   - 可以用梯度裁剪解决

解决方案：
- 使用 LSTM 或 GRU
- 梯度裁剪
- 使用更深的网络结构
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RNN 基础学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. RNN 处理序列数据，有记忆能力
2. nn.RNN 返回输出和最终隐藏状态
3. batch_first=True 使输入更直观
4. 双向 RNN 可以同时考虑过去和未来
5. RNN 有长期依赖问题

下一步：学习 04_lstm_text_classification.py 了解 LSTM
    """)
