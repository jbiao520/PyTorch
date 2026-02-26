# Python 基础语法速成（面向 Java 开发者）

本章帮助有 Java 背景的开发者快速掌握 Python 核心语法，为后续 PyTorch 学习打下基础。

## Python vs Java 核心差异

| 特性 | Python | Java |
|------|--------|------|
| 类型系统 | 动态类型 | 静态类型 |
| 变量声明 | 无需声明类型 | 必须声明类型 |
| 代码块 | 缩进 | 大括号 `{}` |
| 分号 | 不需要 | 必须 |
| 字符串 | 单引号或双引号 | 双引号 |
| 注释 | `#` 单行，`"""` 多行 | `//` 单行，`/* */` 多��� |
| 主函数 | `if __name__ == "__main__":` | `public static void main()` |

## 快速对比示例

### 变量声明

```python
# Python - 动态类型
name = "Hello"      # 自动推断为字符串
count = 42          # 自动推断为整数
price = 3.14        # 自动推断为浮点数
```

```java
// Java - 静态类型
String name = "Hello";
int count = 42;
double price = 3.14;
```

### 函数定义

```python
# Python
def greet(name: str) -> str:
    return f"Hello, {name}!"
```

```java
// Java
public String greet(String name) {
    return "Hello, " + name + "!";
}
```

### 类定义

```python
# Python
class Person:
    def __init__(self, name: str, age: int):
        self.name = name
        self.age = age

    def introduce(self) -> str:
        return f"I'm {self.name}, {self.age} years old."
```

```java
// Java
public class Person {
    private String name;
    private int age;

    public Person(String name, int age) {
        this.name = name;
        this.age = age;
    }

    public String introduce() {
        return "I'm " + name + ", " + age + " years old.";
    }
}
```

## 本章内容

| 文件 | 内容 | 说明 |
|------|------|------|
| `01_syntax.py` | 变量、数据类型、控制流 | Python 基础语法 |
| `02_functions.py` | 函数定义、lambda、装饰器 | Python 函数特性 |
| `03_classes.py` | 类定义、继承、魔术方法 | Python 面向对象 |
| `04_common_traps.py` | Python 常见陷阱 | 避免踩坑 |
| `05_numpy_basics.py` | NumPy 基础操作 | 数值计算基础 |

## 学习建议

1. **动手实践**: 每个示例都可以直接运行，建议边看边改
2. **对比学习**: 将 Python 代码与您熟悉的 Java 对比
3. **理解差异**: 特别注意 Python 的动态特性和缩进规则
4. **避免陷阱**: Python 有一些与 Java 不同的行为，务必阅读 `04_common_traps.py`

## 运行示例

```bash
# 进入目录
cd 01-python-basics

# 运行单个文件
python 01_syntax.py

# 启动交互式 Python
python
>>> from 01_syntax import *
```

## Python 开发环境推荐

- **IDE**: PyCharm, VS Code (with Python extension)
- **交互式**: Jupyter Notebook / JupyterLab
- **包管理**: pip, conda

## 下一步

完成本章学习后，继续学习 [02-pytorch-fundamentals](../02-pytorch-fundamentals/) 开始 PyTorch 之旅。
