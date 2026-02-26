# PyTorch 学习项目

面向 Java 开发者的 PyTorch 深度学习入门教程，从 Python 基础到 LLM 应用的完整学习路径。

## 项目简介

本项目专为有 Java 编程背景但不熟悉 Python 的开发者设计。通过循序渐进的方式，帮助您：

- 快速掌握 Python 语法（对比 Java）
- 理解 PyTorch 核心概念
- 实现经典神经网络模型
- 学习 NLP 和 Transformer 架构
- 入门大语言模型（LLM）应用

## 目录结构

```
PyTorch/
├── 01-python-basics/          # Python 基础语法（面向 Java 开发者）
├── 02-pytorch-fundamentals/   # PyTorch 核心：张量、自动求导、设备管理
├── 03-neural-network-basics/  # 神经网络基础：nn.Module、损失函数、优化器
├── 04-data-pipeline/          # 数据处理：Dataset、DataLoader、数据增强
├── 05-classic-models/         # 经典模型：线性回归、MLP、CNN
├── 06-nlp-fundamentals/       # NLP 基础：文本处理、词嵌入、RNN/LSTM
├── 07-transformer-basics/     # Transformer：注意力机制、位置编码
├── 08-llm-intro/              # LLM 入门：预训练模型、微调
└── requirements.txt           # 项目依赖
```

## 学习路径

建议按顺序学习每个目录：

1. **01-python-basics**: 如果您不熟悉 Python，从这里开始
2. **02-pytorch-fundamentals**: 学习 PyTorch 的核心数据结构
3. **03-neural-network-basics**: 理解神经网络的构建模块
4. **04-data-pipeline**: 掌握数据加载��预处理
5. **05-classic-models**: 动手实现经典模型
6. **06-nlp-fundamentals**: 进入 NLP 领域
7. **07-transformer-basics**: 理解现代 NLP 的基石
8. **08-llm-intro**: 大语言模型应用入门

## 环境配置

### 前置要求

- Python 3.10 或更高版本
- pip 包管理器

### 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### PyTorch 安装

PyTorch 的安装取决于您的硬件：

```bash
# CPU 版本
pip install torch torchvision torchaudio

# GPU 版本（CUDA 11.8）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# GPU 版本（CUDA 12.1）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

> 推荐访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取最新的安装命令。

## 验证安装

```python
import torch
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
```

## 如何使用本教程

1. 每个目录包含一个 `README.md` 说明文件
2. 代码文件按顺序编号，建议按顺序学习
3. 每个代码文件都可以独立运行
4. 建议边学边改，加深理解

## 推荐资源

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [d2l.ai 动手学深度学习](https://zh.d2l.ai/)

## 许可证

本项目仅供学习使用。
