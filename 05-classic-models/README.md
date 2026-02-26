# 经典模型实现：从简单到复杂

本章通过实现经典神经网络模型，将前面学到的知识融会贯通。

## 学习路径

1. **线性回归** - 最简单的神经网络
2. **逻辑回归** - 二分类入门
3. **MNIST 分类** - 多分类实战
4. **MLP** - 多层感知机
5. **CNN** - 卷积神经网络

## 模型概览

### 线性回归

```
y = wx + b
```

- 最基础的模型
- 学习训练循环
- 理解损失函数和优化器

### 逻辑回归

```
y = sigmoid(wx + b)
```

- 二分类问题
- 使用 BCELoss
- 理解 Sigmoid 激活函数

### MNIST 分类

```
Input(784) → Hidden(128) → Output(10)
```

- 多分类问题
- 使用 CrossEntropyLoss
- 理解 Softmax

### MLP

```
Input → Linear → ReLU → Linear → ReLU → Linear → Output
```

- 多层结构
- 非线性激活函数
- 理解隐藏层的作用

### CNN

```
Input → Conv → ReLU → Pool → Conv → ReLU → Pool → FC → Output
```

- 卷积层提取特征
- 池化层降维
- 适合图像任务

## 本章内容

| 文件 | 内容 | 难度 |
|------|------|------|
| `01_linear_regression.py` | 线性回归完整实现 | ⭐ |
| `02_logistic_regression.py` | 逻辑回归二分类 | ⭐ |
| `03_mnist_classification.py` | MNIST 手写数字分类 | ⭐⭐ |
| `04_mlp.py` | 多层感知机 | ⭐⭐ |
| `05_cnn_cifar10.py` | CNN 图像分类 | ⭐⭐⭐ |

## 学习建议

1. **按顺序学习**：每个模型都建立在前一个的基础上
2. **运行代码**：所有示例都可以直接运行
3. **修改参数**：尝试不同的超参数，观察效果
4. **理解原理**：不只是运行代码，要理解为什么

## 运行示例

```bash
# 进入目录
cd 05-classic-models

# 运行线性回归
python 01_linear_regression.py

# 运行 MNIST（会自动下载数据）
python 03_mnist_classification.py
```

## 常见问题

### Q: 为什么训练 loss 不下降？

- 学习率可能太大或太小
- 数据可能没有标准化
- 模型可能太简单或太复杂

### Q: 如何选择超参数？

- 学习率：从 0.001 开始尝试
- 批大小：32, 64, 128
- 隐藏层大小：根据输入大小调整

### Q: CPU 和 GPU 哪个快？

- 小数据：CPU 可能更快（避免数据传输）
- 大数据：GPU 显著更快

## 下一步

完成本章学习后，继续学习 [06-nlp-fundamentals](../06-nlp-fundamentals/) 进入 NLP 领域。
