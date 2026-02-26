# LLM 入门：预训练模型、文本生成、微调

本章介绍大语言模型（LLM）的基础使用方法。

## 什么是 LLM？

大语言模型（Large Language Model）是：
- 基于 Transformer 架构
- 在海量文本上预训练
- 可以生成、理解、翻译文本
- 如 GPT、BERT、LLaMA 等

## Hugging Face Transformers

Hugging Face 的 `transformers` 库是最流行的 LLM 工具：
- 提供数千个预训练模型
- 统一的 API 接口
- 支持 PyTorch 和 TensorFlow

```python
from transformers import AutoModel, AutoTokenizer

# 加载模型和分词器
model = AutoModel.from_pretrained("bert-base-chinese")
tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
```

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_load_pretrained.py` | 加载预训练模型 | 模型和分词器 |
| `02_text_generation.py` | 文本生成推理 | GPT 生成 |
| `03_sentiment_analysis.py` | 情感分析示例 | BERT 分类 |
| `04_fine_tuning.py` | 简单微调示例 | 微调流程 |

## 常用模型

### 编码器模型（理解）

- **BERT**: 双向编码器，适合分类、NER
- **RoBERTa**: BERT 的改进版
- **DistilBERT**: 轻量版 BERT

### 解码器模型（生成）

- **GPT-2/GPT-3**: 自回归生成
- **LLaMA**: Meta 的开源模型
- **Qwen**: 通义千问

### 编码器-解码器模型

- **T5**: 文本到文本
- **BART**: 序列到序列

## 环境配置

```bash
pip install transformers torch accelerate
```

## 学习建议

1. **从 BERT 开始**：理解编码器的工作方式
2. **尝试 GPT**：体验文本生成
3. **学习微调**：将模型适配到自己的任务
4. **关注资源**：LLM 需要大量显存

## 注意事项

- 首次运行会下载模型（可能很大）
- 需要足够的 GPU 显存
- 可以使用量化减小显存占用

## 恭喜完成学习！

完成本章后，您已经掌握了：
- Python 基础
- PyTorch 核心概念
- 神经网络构建
- 经典模型实现
- NLP 和 Transformer
- LLM 基础使用

继续探索更多深度学习的精彩内容！
