"""
Python 函数：函数定义、lambda、装饰器
====================================

本文件介绍 Python 的函数特性，包括高级用法如装饰器。
运行方式：python 02_functions.py
"""

# ============================================================
# 1. 函数定义基础
# ============================================================

print("=" * 60)
print("1. 函数定义基础")
print("=" * 60)

# 基本函数定义
# Java: public int add(int a, int b) { return a + b; }
def add(a, b):
    """计算两个数的和（文档字符串）"""
    return a + b

result = add(3, 5)
print(f"add(3, 5) = {result}")

# 带类型注解的函数（Python 3.5+）
# 类型注解只是提示，不影响运行
def greet(name: str) -> str:
    """问候函数"""
    return f"Hello, {name}!"

print(f"greet('World') = {greet('World')}")

# 函数文档字符串
def calculate_area(radius: float) -> float:
    """
    计算圆的面积

    Args:
        radius: 圆的半径

    Returns:
        圆的面积
    """
    import math
    return math.pi * radius ** 2

print(f"圆面积(半径=2): {calculate_area(2):.2f}")
print(f"函数文档: {calculate_area.__doc__[:30]}...")


# ============================================================
# 2. 参数类型
# ============================================================

print("\n" + "=" * 60)
print("2. 参数类型")
print("=" * 60)

# 默认参数
# Java: 需要重载或使用 Optional
def greet_with_title(name, title="先生"):
    return f"你好，{name}{title}！"

print(f"默认参数: {greet_with_title('张三')}")
print(f"指定参数: {greet_with_title('李四', '女士')}")

# 关键字参数 - 可以按名称传递参数
def create_profile(name, age, city):
    return f"{name}, {age}岁, 来自{city}"

# 可以打乱顺序
print(f"\n关键字参数:")
print(create_profile(name="王五", city="上海", age=30))

# *args - 可变位置参数（类似 Java 的可变参数 ...）
# Java: public int sum(int... numbers)
def sum_all(*numbers):
    """计算所有参数的和"""
    total = 0
    for num in numbers:
        total += num
    return total

print(f"\n*args 示例:")
print(f"sum_all(1, 2, 3) = {sum_all(1, 2, 3)}")
print(f"sum_all(1, 2, 3, 4, 5) = {sum_all(1, 2, 3, 4, 5)}")

# **kwargs - 可变关键字参数
def print_info(**kwargs):
    """打印所有关键字参数"""
    for key, value in kwargs.items():
        print(f"  {key}: {value}")

print(f"\n**kwargs 示例:")
print_info(name="张三", age=25, city="北京")

# 组合使用
def complex_function(a, b, *args, default_param=10, **kwargs):
    """
    复杂参数示例
    参数顺序：普通参数 -> *args -> 默认参数 -> **kwargs
    """
    print(f"  a={a}, b={b}")
    print(f"  args={args}")
    print(f"  default_param={default_param}")
    print(f"  kwargs={kwargs}")

print(f"\n组合参数示例:")
complex_function(1, 2, 3, 4, 5, default_param=20, extra="info")


# ============================================================
# 3. Lambda 表达式
# ============================================================

print("\n" + "=" * 60)
print("3. Lambda 表达式")
print("=" * 60)

# Lambda 是匿名函数，只能包含一个表达式
# Java: (a, b) -> a + b
add_lambda = lambda a, b: a + b
print(f"lambda add: {add_lambda(3, 5)}")

# 常见用途：作为函数参数
numbers = [1, 2, 3, 4, 5]

# map - 对每个元素应用函数
# Java: numbers.stream().map(x -> x * 2).collect(Collectors.toList())
squared = list(map(lambda x: x ** 2, numbers))
print(f"\nmap 平方: {squared}")

# filter - 过滤元素
# Java: numbers.stream().filter(x -> x % 2 == 0).collect(Collectors.toList())
evens = list(filter(lambda x: x % 2 == 0, numbers))
print(f"filter 偶数: {evens}")

# sorted - 自定义排序
students = [
    {"name": "张三", "score": 85},
    {"name": "李四", "score": 92},
    {"name": "王五", "score": 78}
]
sorted_students = sorted(students, key=lambda s: s["score"], reverse=True)
print(f"\n按分数排序:")
for s in sorted_students:
    print(f"  {s['name']}: {s['score']}")

# reduce - 累积计算
from functools import reduce
# Java: numbers.stream().reduce(0, (a, b) -> a + b)
total = reduce(lambda a, b: a + b, numbers)
print(f"\nreduce 求和: {total}")


# ============================================================
# 4. 闭包
# ============================================================

print("\n" + "=" * 60)
print("4. 闭包")
print("=" * 60)

# 闭包：内部函数可以访问外部函数的变量
def make_multiplier(factor):
    """创建一个乘法器"""
    def multiplier(x):
        return x * factor
    return multiplier

double = make_multiplier(2)
triple = make_multiplier(3)

print(f"double(5) = {double(5)}")
print(f"triple(5) = {triple(5)}")

# 实际应用：计数器
def make_counter():
    count = 0
    def counter():
        nonlocal count  # 声明使用外部变量
        count += 1
        return count
    return counter

counter = make_counter()
print(f"\n计数器:")
print(f"  第一次: {counter()}")
print(f"  第二次: {counter()}")
print(f"  第三次: {counter()}")


# ============================================================
# 5. 装饰器 (Decorator)
# ============================================================

print("\n" + "=" * 60)
print("5. 装饰器")
print("=" * 60)

# 装饰器是 Python 的高级特性，用于修改函数行为
# Java 中没有直接对应的概念，类似 AOP（面向切面编程）

# 简单装饰器
def my_decorator(func):
    """一个简单的装饰器"""
    def wrapper(*args, **kwargs):
        print(f"  [调用前] 函数: {func.__name__}")
        result = func(*args, **kwargs)
        print(f"  [调用后] 结果: {result}")
        return result
    return wrapper

@my_decorator
def say_hello(name):
    return f"Hello, {name}!"

print("装饰器示例:")
say_hello("World")

# 实用装饰器：计时器
import time

def timer(func):
    """计算函数执行时间"""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"  [计时] {func.__name__} 执行耗时: {end - start:.4f} 秒")
        return result
    return wrapper

@timer
def slow_function():
    """模拟耗时操作"""
    time.sleep(0.1)
    return "完成"

print(f"\n计时装饰器:")
slow_function()

# 带参数的装饰器
def repeat(times):
    """重复执行多次"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            results = []
            for i in range(times):
                result = func(*args, **kwargs)
                results.append(result)
            return results
        return wrapper
    return decorator

@repeat(times=3)
def get_random():
    import random
    return random.randint(1, 100)

print(f"\n带参数的装饰器 (重复3次): {get_random()}")

# 常用内置装饰器：@property
class Circle:
    def __init__(self, radius):
        self._radius = radius

    @property
    def radius(self):
        """getter"""
        return self._radius

    @radius.setter
    def radius(self, value):
        """setter"""
        if value > 0:
            self._radius = value
        else:
            raise ValueError("半径必须为正数")

    @property
    def area(self):
        """只读属性"""
        import math
        return math.pi * self._radius ** 2

print(f"\n@property 装饰器:")
circle = Circle(5)
print(f"  半径: {circle.radius}")
print(f"  面积: {circle.area:.2f}")
circle.radius = 10
print(f"  新面积: {circle.area:.2f}")


# ============================================================
# 6. 生成器 (Generator)
# ============================================================

print("\n" * 60)
print("6. 生成器")
print("=" * 60)

# 生成器使用 yield 返回值，节省内存
# Java 中需要实现 Iterable 接口

def countdown(n):
    """倒计时生成器"""
    while n > 0:
        yield n
        n -= 1

print("生成器示例:")
for i in countdown(5):
    print(f"  {i}")

# 生成器表达式（类似列表推导式）
squares_gen = (x ** 2 for x in range(5))
print(f"\n生成器表达式: {list(squares_gen)}")

# 实际应用：读取大文件
def read_large_file(file_path, chunk_size=1024):
    """分块读取大文件"""
    with open(file_path, 'r') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk

# 无限序列生成器
def fibonacci():
    """斐波那契数列生成器"""
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

print("\n斐波那契数列前10个:")
fib = fibonacci()
fib_numbers = [next(fib) for _ in range(10)]
print(f"  {fib_numbers}")


# ============================================================
# 7. 高阶函数
# ============================================================

print("\n" + "=" * 60)
print("7. 高阶函数")
print("=" * 60)

# 函数可以作为参数传递和返回
def apply_operation(x, y, operation):
    """应用操作"""
    return operation(x, y)

def add_op(a, b):
    return a + b

def multiply_op(a, b):
    return a * b

print(f"加法: {apply_operation(5, 3, add_op)}")
print(f"乘法: {apply_operation(5, 3, multiply_op)}")

# 函数组合
def compose(f, g):
    """组合两个函数: f(g(x))"""
    return lambda x: f(g(x))

add_one = lambda x: x + 1
double = lambda x: x * 2

add_one_then_double = compose(double, add_one)
print(f"\n函数组合 (先+1再*2): {add_one_then_double(5)}")

# 偏函数
from functools import partial

def power(base, exponent):
    return base ** exponent

square = partial(power, exponent=2)
cube = partial(power, exponent=3)

print(f"\n偏函数:")
print(f"  square(4) = {square(4)}")
print(f"  cube(3) = {cube(3)}")


# ============================================================
# 8. 类型提示进阶
# ============================================================

print("\n" + "=" * 60)
print("8. 类型提示进阶")
print("=" * 60)

from typing import List, Dict, Optional, Union, Callable

def process_names(
    names: List[str],
    prefix: Optional[str] = None
) -> List[str]:
    """
    处理名称列表

    Args:
        names: 名称列表
        prefix: 可选前缀

    Returns:
        处理后的名称列表
    """
    if prefix:
        return [f"{prefix}_{name}" for name in names]
    return names

print(f"类型提示示例:")
print(f"  {process_names(['a', 'b'], 'test')}")

# Union 类型
def process_value(value: Union[int, str]) -> str:
    if isinstance(value, int):
        return f"数字: {value}"
    return f"字符串: {value}"

print(f"\nUnion 类型:")
print(f"  {process_value(42)}")
print(f"  {process_value('hello')}")

# Callable 类型
def execute_callback(callback: Callable[[int, int], int]) -> int:
    return callback(10, 5)

print(f"\nCallable 类型:")
print(f"  加法: {execute_callback(add_op)}")
print(f"  乘法: {execute_callback(multiply_op)}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
    print("""
关键要点（Java 开发者注意）：
1. Python 函数支持默认参数、可变参数
2. Lambda 只能是单个表达式
3. 装饰器类似于 AOP，可以修改函数行为
4. 生成器使用 yield，节省内存
5. 函数是一等公民，可以赋值、传递、返回
6. 类型提示只是文档，不影响运行
    """)
