"""
加载预训练模型：使用 Hugging Face Transformers
==========================================

本文件介绍如何使用 Hugging Face Transformers 加载预训练模型。
运行方式：python 01_load_pretrained.py
"""

import torch

print("=" * 60)
print("加载预训练模型")
print("=" * 60)

# 检查 transformers 是否安装
try:
    from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
    print("transformers 已安装")
except ImportError:
    print("请先安装 transformers: pip install transformers")
    exit()


# ============================================================
# 1. Hugging Face 简介
# ============================================================

print("\n" + "=" * 60)
print("1. Hugging Face 简介")
print("=" * 60)

print("""
Hugging Face Transformers:
- 最流行的 NLP 库
- 提供数千个预训练模型
- 统一的 API 接口
- 支持 PyTorch 和 TensorFlow

核心组件：
- AutoTokenizer: 分词器
- AutoModel: 模型（自动检测类型）
- AutoConfig: 配置

常用模型：
- bert-base-chinese: 中文 BERT
- gpt2: GPT-2
- hfl/chinese-roberta-wwm-ext: 中文 RoBERTa
""")


# ============================================================
# 2. 加载分词器
# ============================================================

print("\n" + "=" * 60)
print("2. 加载分词器")
print("=" * 60)

# 加载中文 BERT 分词器
model_name = "bert-base-chinese"
print(f"加载模型: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print(f"词表大小: {tokenizer.vocab_size}")

# 分词示例
text = "你好，世界！"
tokens = tokenizer.tokenize(text)
print(f"\n文本: {text}")
print(f"分词: {tokens}")

# 编码
encoded = tokenizer(text)
print(f"\n编码: {encoded}")

# 解码
decoded = tokenizer.decode(encoded['input_ids'])
print(f"解码: {decoded}")


# ============================================================
# 3. 加载模型
# ============================================================

print("\n" + "=" * 60)
print("3. 加载模型")
print("=" * 60)

# 加载 BERT 模型
model = AutoModel.from_pretrained(model_name)
print(f"模型类型: {type(model).__name__}")

# 查看模型参数数量
total_params = sum(p.numel() for p in model.parameters())
print(f"参数数量: {total_params:,}")

# 查看模型配置
print(f"\n模型配置:")
print(f"  hidden_size: {model.config.hidden_size}")
print(f"  num_attention_heads: {model.config.num_attention_heads}")
print(f"  num_hidden_layers: {model.config.num_hidden_layers}")


# ============================================================
# 4. 使用模型
# ============================================================

print("\n" + "=" * 60)
print("4. 使用模型")
print("=" * 60)

# 准备输入
texts = ["你好，世界！", "PyTorch 是一个深度学习框架。"]

# 分词
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
print(f"输入形状: {inputs['input_ids'].shape}")

# 前向传播
with torch.no_grad():
    outputs = model(**inputs)

# 输出
print(f"\n模型输出:")
print(f"  last_hidden_state shape: {outputs.last_hidden_state.shape}")
print(f"  pooler_output shape: {outputs.pooler_output.shape}")


# ============================================================
# 5. 不同任务的模型
# ============================================================

print("\n" + "=" * 60)
print("5. 不同任务的模型")
print("=" * 60)

print("""
AutoModel 的变体：

AutoModel: 基础模型，输出隐藏状态
AutoModelForCausalLM: 因果语言模型（GPT 类）
AutoModelForMaskedLM: 掩码语言模型（BERT 类）
AutoModelForSequenceClassification: 序列分类
AutoModelForTokenClassification: Token 分类（NER）
AutoModelForQuestionAnswering: 问答
""")

# 分类模型示例
classifier = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-chinese",
    num_labels=2  # 二分类
)
print(f"\n分类模型: {type(classifier).__name__}")


# ============================================================
# 6. 保存和加载模型
# ============================================================

print("\n" + "=" * 60)
print("6. 保存和加载模型")
print("=" * 60)

# 保存模型
save_path = "./saved_model"
# model.save_pretrained(save_path)
# tokenizer.save_pretrained(save_path)
print(f"模型保存到: {save_path}")

# 加载模型
# model = AutoModel.from_pretrained(save_path)
# tokenizer = AutoTokenizer.from_pretrained(save_path)
print("加载完成")


# ============================================================
# 7. 使用 GPU
# ============================================================

print("\n" + "=" * 60)
print("7. 使用 GPU")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# 将模型移到 GPU
model = model.to(device)

# 将输入移到 GPU
inputs = {k: v.to(device) for k, v in inputs.items()}

# 推理
with torch.no_grad():
    outputs = model(**inputs)

print(f"输出设备: {outputs.last_hidden_state.device}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("加载预训练模型学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. AutoTokenizer 处理文本输入
2. AutoModel 加载预训练模型
3. 不同任务使用不同的模型变体
4. 使用 GPU 加速推理

下一步：学习 02_text_generation.py 了解文本生成
    """)
