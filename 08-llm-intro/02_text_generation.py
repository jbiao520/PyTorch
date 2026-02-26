"""
文本生成：使用 GPT 生成文本
==========================

本文件介绍如何使用预训练语言模型进行文本生成。
运行方式：python 02_text_generation.py
"""

import torch

print("=" * 60)
print("文本生成")
print("=" * 60)

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    print("请先安装 transformers: pip install transformers")
    exit()


# ============================================================
# 1. 文本生成简介
# ============================================================

print("\n" + "=" * 60)
print("1. 文本生成简介")
print("=" * 60)

print("""
文本生成（因果语言模型）：
- 自回归生成：根据前面的词预测下一个词
- 逐词生成直到结束符或达到最大长度
- GPT、LLaMA 等是典型的生成模型

生成策略：
- Greedy: 每次选概率最高的词
- Beam Search: 保留多个候选序列
- Sampling: 从概率分布中采样
- Top-k: 从前 k 个词中采样
- Top-p (Nucleus): 从累积概率达到 p 的词中采样
""")


# ============================================================
# 2. 加载 GPT-2 模型
# ============================================================

print("\n" + "=" * 60)
print("2. 加载 GPT-2 模型")
print("=" * 60)

model_name = "gpt2"  # 或 "gpt2-medium", "gpt2-large"
print(f"加载模型: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 设置 pad_token
tokenizer.pad_token = tokenizer.eos_token

print(f"词表大小: {tokenizer.vocab_size}")
print(f"参数数量: {sum(p.numel() for p in model.parameters()):,}")


# ============================================================
# 3. 基本生成
# ============================================================

print("\n" + "=" * 60)
print("3. 基本文本生成")
print("=" * 60)

prompt = "Once upon a time"
print(f"提示: {prompt}")

# 编码输入
inputs = tokenizer(prompt, return_tensors="pt")

# 生成
with torch.no_grad():
    outputs = model.generate(
        inputs['input_ids'],
        max_new_tokens=50,
        pad_token_id=tokenizer.eos_token_id
    )

# 解码
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"生成: {generated_text}")


# ============================================================
# 4. 生成参数详解
# ============================================================

print("\n" + "=" * 60)
print("4. 生成参数详解")
print("=" * 60)

print("""
常用生成参数：

max_new_tokens: 生成的最大新 token 数
max_length: 总序列的最大长度
temperature: 控制随机性（<1 更确定，>1 更随机）
top_k: Top-k 采样的 k 值
top_p: Nucleus 采样的 p 值
do_sample: 是否采样（False 则使用 greedy）
num_beams: Beam Search 的 beam 数
repetition_penalty: 重复惩罚
no_repeat_ngram_size: 防止 n-gram 重复
""")


# ============================================================
# 5. 不同生成策略
# ============================================================

print("\n" + "=" * 60)
print("5. 不同生成策略")
print("=" * 60)

prompt = "The future of AI is"

# Greedy
print("\nGreedy (do_sample=False):")
with torch.no_grad():
    outputs = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=30,
        do_sample=False
    )
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# Top-k Sampling
print("\nTop-k Sampling (top_k=50):")
with torch.no_grad():
    outputs = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=30,
        do_sample=True,
        top_k=50
    )
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# Top-p (Nucleus) Sampling
print("\nTop-p Sampling (top_p=0.9):")
with torch.no_grad():
    outputs = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=30,
        do_sample=True,
        top_p=0.9
    )
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# Temperature
print("\nLow Temperature (temperature=0.7):")
with torch.no_grad():
    outputs = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7
    )
print(tokenizer.decode(outputs[0], skip_special_tokens=True))


# ============================================================
# 6. 流式生成
# ============================================================

print("\n" + "=" * 60)
print("6. 流式生成")
print("=" * 60)

from transformers import TextIteratorStreamer
from threading import Thread

print("""
流式生成：
- 边生成边输出
- 提升用户体验
- 使用 TextIteratorStreamer

# 示例代码
streamer = TextIteratorStreamer(tokenizer)
generation_kwargs = dict(inputs, streamer=streamer, max_new_tokens=50)
thread = Thread(target=model.generate, kwargs=generation_kwargs)
thread.start()

for text in streamer:
    print(text, end='', flush=True)
""")


# ============================================================
# 7. 批量生成
# ============================================================

print("\n" + "=" * 60)
print("7. 批量生成")
print("=" * 60)

prompts = [
    "Hello, my name is",
    "The capital of France is",
    "Machine learning is"
]

# 批量编码
inputs = tokenizer(prompts, padding=True, return_tensors="pt")

# 批量生成
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=20,
        pad_token_id=tokenizer.eos_token_id
    )

# 解码
for i, output in enumerate(outputs):
    print(f"\n提示: {prompts[i]}")
    print(f"生成: {tokenizer.decode(output, skip_special_tokens=True)}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("文本生成学习完成！")
    print("=" * 60)
    print("""
关键要点：
1. 使用 AutoModelForCausalLM 进行文本生成
2. temperature 控制随机性
3. top_k 和 top_p 控制采样范围
4. do_sample=False 使用贪婪解码

下一步：学习 03_sentiment_analysis.py 了解情感分析
    """)
