"""
简单微调：将模型适配到自己的任务
================================

本文件介绍如何微调预训练模型。
运行方式：python 04_fine_tuning.py
"""

import torch
from torch.utils.data import DataLoader, Dataset

print("=" * 60)
print("模型微调")
print("=" * 60)

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, AdamW
    from transformers import get_linear_schedule_with_warmup
except ImportError:
    print("请先安装 transformers: pip install transformers")
    exit()


# ============================================================
# 1. 微调简介
# ============================================================

print("\n" + "=" * 60)
print("1. 微调简介")
print("=" * 60)

print("""
微调 (Fine-tuning):
- 在预训练模型基础上继续训练
- 适配到特定任务
- 需要少量标注数据

微调 vs 从头训练：
- 微调: 快速、数据少、效果好
- 从头训练: 慢、数据多、通用

微调步骤：
1. 加载预训练模型
2. 准备数据集
3. 设置优化器和调度器
4. 训练循环
5. 评估和保存
""")


# ============================================================
# 2. 准备数据
# ============================================================

print("\n" + "=" * 60)
print("2. 准备数据")
print("=" * 60)

class SentimentDataset(Dataset):
    """简单的情感分析数据集"""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label)
        }

# 模拟数据
train_texts = [
    "I love this product!",
    "This is amazing!",
    "Great service!",
    "Terrible experience.",
    "I hate this.",
    "Very disappointed.",
    "It's okay.",
    "Not bad.",
    "Average quality.",
    "Could be better.",
    "Absolutely fantastic!",
    "Worst purchase ever.",
] * 10  # 重复以增加数据量

train_labels = [1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0] * 10

print(f"训练样本数: {len(train_texts)}")


# ============================================================
# 3. 加载模型
# ============================================================

print("\n" + "=" * 60)
print("3. 加载模型")
print("=" * 60)

model_name = "distilbert-base-uncased"
print(f"加载模型: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2  # 二分类
)

print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")


# ============================================================
# 4. 设置训练
# ============================================================

print("\n" + "=" * 60)
print("4. 设置训练")
print("=" * 60)

# 创建数据集和数据加载器
train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"设备: {device}")

# 优化器
optimizer = AdamW(model.parameters(), lr=2e-5)

# 学习率调度器
num_epochs = 3
num_training_steps = num_epochs * len(train_loader)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps
)

print(f"训练轮数: {num_epochs}")
print(f"批次数: {len(train_loader)}")
print(f"总训练步数: {num_training_steps}")


# ============================================================
# 5. 训练循环
# ============================================================

print("\n" + "=" * 60)
print("5. 训练循环")
print("=" * 60)

model.train()

for epoch in range(num_epochs):
    total_loss = 0

    for batch in train_loader:
        # 移动到设备
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")


# ============================================================
# 6. 评估
# ============================================================

print("\n" + "=" * 60)
print("6. 评估")
print("=" * 60)

model.eval()

# 测试样本
test_texts = [
    "This is wonderful!",
    "I don't like it.",
    "Pretty good overall."
]
test_labels = [1, 0, 1]

correct = 0
with torch.no_grad():
    for text, label in zip(test_texts, test_labels):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()

        status = "✓" if pred == label else "✗"
        print(f"  {status} '{text}' -> 预测: {pred}, 真实: {label}")
        correct += (pred == label)

print(f"\n准确率: {correct}/{len(test_texts)} = {100*correct/len(test_texts):.1f}%")


# ============================================================
# 7. 保存模型
# ============================================================

print("\n" + "=" * 60)
print("7. 保存模型")
print("=" * 60)

save_path = "./fine_tuned_model"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"模型已保存到: {save_path}")

# 加载模型
loaded_model = AutoModelForSequenceClassification.from_pretrained(save_path)
loaded_tokenizer = AutoTokenizer.from_pretrained(save_path)
print("模型加载成功")


# ============================================================
# 8. 使用 Trainer API（推荐）
# ============================================================

print("\n" + "=" * 60)
print("8. 使用 Trainer API（推荐）")
print("=" * 60)

print("""
Hugging Face 提供了 Trainer API，简化训练过程：

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

trainer.train()

Trainer 的优点：
- 自动处理设备
- 支持分布式训练
- 支持混合精度
- 自动保存检查点
- 集成 TensorBoard
""")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("模型微调学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 微调是在预训练模型上继续训练
2. 使用较低的学习率（如 2e-5）
3. 可以使用 Trainer API 简化训练
4. 记得保存微调后的模型

恭喜完成 PyTorch 学习之旅！
    """)

    # 清理
    import shutil
    import os
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
        print("\n临时文件已清理")
