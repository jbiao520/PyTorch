"""
情感分析：使用 BERT 进行文本分类
================================

本文件介绍如何使用预训练模型进行情感分析。
运行方式：python 03_sentiment_analysis.py
"""

import torch

print("=" * 60)
print("情感分析")
print("=" * 60)

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
except ImportError:
    print("请先安装 transformers: pip install transformers")
    exit()


# ============================================================
# 1. 情感分析简介
# ============================================================

print("\n" + "=" * 60)
print("1. 情感分析简介")
print("=" * 60)

print("""
情感分析（Sentiment Analysis）：
- 判断文本的情感倾向
- 二分类：正面/负面
- 多分类：正面/中性/负面

使用 BERT 进行情感分析：
1. 加载预训练的 BERT 模型
2. 添加分类头
3. 微调或直接使用
""")


# ============================================================
# 2. 使用 Pipeline（最简单）
# ============================================================

print("\n" + "=" * 60)
print("2. 使用 Pipeline（最简单）")
print("=" * 60)

# 创建情感分析 pipeline
sentiment_pipeline = pipeline("sentiment-analysis")

# 分析文本
texts = [
    "I love this movie!",
    "This is terrible.",
    "It's okay, nothing special."
]

results = sentiment_pipeline(texts)

for text, result in zip(texts, results):
    print(f"文本: {text}")
    print(f"  标签: {result['label']}, 分数: {result['score']:.4f}")


# ============================================================
# 3. 使用中文模型
# ============================================================

print("\n" + "=" * 60)
print("3. 使用中文模型")
print("=" * 60)

# 中文情感分析模型
model_name = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
print(f"加载模型: {model_name}")

chinese_pipeline = pipeline("sentiment-analysis", model=model_name)

chinese_texts = [
    "这个产品非常好用！",
    "服务态度很差，不推荐。",
    "还行吧，一般般。"
]

results = chinese_pipeline(chinese_texts)

for text, result in zip(chinese_texts, results):
    print(f"文本: {text}")
    print(f"  标签: {result['label']}, 分数: {result['score']:.4f}")


# ============================================================
# 4. 手动实现推理
# ============================================================

print("\n" + "=" * 60)
print("4. 手动实现推理")
print("=" * 60)

# 加载模型和分词器
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

print(f"模型: {model_name}")
print(f"标签: {model.config.id2label}")

# 推理函数
def predict_sentiment(text):
    # 分词
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    # 推理
    with torch.no_grad():
        outputs = model(**inputs)

    # 获取预测
    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()

    return {
        "label": model.config.id2label[predicted_class],
        "score": probabilities[0][predicted_class].item()
    }

# 测试
text = "I really enjoyed this book!"
result = predict_sentiment(text)
print(f"\n文本: {text}")
print(f"预测: {result}")


# ============================================================
# 5. 批量推理
# ============================================================

print("\n" + "=" * 60)
print("5. 批量推理")
print("=" * 60)

texts = [
    "This product exceeded my expectations!",
    "I'm very disappointed with the service.",
    "Average quality, nothing special."
]

# 批量分词
inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True)

# 批量推理
with torch.no_grad():
    outputs = model(**inputs)

# 获取预测
probabilities = torch.softmax(outputs.logits, dim=1)
predictions = torch.argmax(probabilities, dim=1)

for text, pred, prob in zip(texts, predictions, probabilities):
    label = model.config.id2label[pred.item()]
    score = prob[pred].item()
    print(f"文本: {text}")
    print(f"  预测: {label} (置信度: {score:.4f})")


# ============================================================
# 6. 其他分类任务
# ============================================================

print("\n" + "=" * 60)
print("6. 其他分类任务")
print("=" * 60)

print("""
Pipeline 支持的其他任务：

"text-classification": 文本分类
"zero-shot-classification": 零样本分类
"token-classification": Token 分类（NER）
"question-answering": 问答
"fill-mask": 完形填空
""")

# 零样本分类示例
classifier = pipeline("zero-shot-classification")

text = "This is a tutorial about PyTorch and deep learning."
candidate_labels = ["education", "politics", "sports", "technology"]

result = classifier(text, candidate_labels)
print(f"\n零样本分类:")
print(f"文本: {text}")
print(f"标签: {result['labels']}")
print(f"分数: {[f'{s:.4f}' for s in result['scores']]}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("情感分析学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. Pipeline 是最简单的使用方式
2. 可以使用中文预训练模型
3. AutoModelForSequenceClassification 用于分类
4. 零样本分类不需要训练数据

下一步：学习 04_fine_tuning.py 了解模型微调
    """)
