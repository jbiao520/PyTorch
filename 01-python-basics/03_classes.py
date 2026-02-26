"""
Python 类：类定义、继承、魔术方法
================================

本文件介绍 Python 的面向对象编程，对比 Java 的实现方式。
运行方式：python 03_classes.py
"""

# ============================================================
# 1. 类的基本定义
# ============================================================

print("=" * 60)
print("1. 类的基本定义")
print("=" * 60)

class Person:
    """人员类"""

    # 类变量（类似 Java 的 static 变量）
    species = "人类"
    count = 0

    # 构造方法（类似 Java 的构造函数）
    # self 类似 Java 的 this，必须作为第一个参数
    def __init__(self, name: str, age: int):
        # 实例变量（类似 Java 的成员变量）
        self.name = name
        self.age = age
        Person.count += 1

    # 实例方法
    def introduce(self) -> str:
        return f"我是{self.name}，今年{self.age}岁"

    # 类方法（类似 Java 的 static 方法）
    @classmethod
    def get_count(cls):
        return cls.count

    # 静态方法（不访问类或实例变量）
    @staticmethod
    def is_adult(age):
        return age >= 18

# 创建实例
person1 = Person("张三", 25)
person2 = Person("李四", 30)

print(f"实例1: {person1.introduce()}")
print(f"实例2: {person2.introduce()}")
print(f"类变量 species: {Person.species}")
print(f"创建的人数: {Person.get_count()}")
print(f"25岁是成年人吗？ {Person.is_adult(25)}")


# ============================================================
# 2. 访问控制
# ============================================================

print("\n" + "=" * 60)
print("2. 访问控制")
print("=" * 60)

class BankAccount:
    """银行账户类 - 演示访问控制"""

    # Python 没有严格的访问控制，只有约定
    # _var: 受保护（约定不直接访问）
    # __var: 私有（名称修饰，更难访问）

    def __init__(self, owner: str, balance: float):
        self.owner = owner           # 公有
        self._balance = balance      # 受保护（约定）
        self.__pin = "1234"          # 私有（名称修饰）

    def deposit(self, amount: float):
        """存款"""
        if amount > 0:
            self._balance += amount
            return True
        return False

    def withdraw(self, amount: float) -> bool:
        """取款"""
        if 0 < amount <= self._balance:
            self._balance -= amount
            return True
        return False

    def get_balance(self) -> float:
        """查询余额"""
        return self._balance

    # property 装饰器实现 getter
    @property
    def balance(self) -> float:
        return self._balance

    # 带验证的 setter
    @balance.setter
    def balance(self, value: float):
        if value >= 0:
            self._balance = value
        else:
            raise ValueError("余额不能为负")

account = BankAccount("张三", 1000)
print(f"户主: {account.owner}")
print(f"余额 (getter): {account.get_balance()}")
print(f"余额 (property): {account.balance}")

account.deposit(500)
print(f"存款后: {account.balance}")

account.withdraw(200)
print(f"取款后: {account.balance}")

# 私有变量访问（不推荐，但可以做到）
print(f"私有变量（通过名称修饰）: {account._BankAccount__pin}")


# ============================================================
# 3. 继承
# ============================================================

print("\n" + "=" * 60)
print("3. 继承")
print("=" * 60)

class Animal:
    """动物基类"""

    def __init__(self, name: str):
        self.name = name

    def speak(self) -> str:
        return "某种声音"

    def info(self) -> str:
        return f"我是{name}"

class Dog(Animal):
    """狗类 - 继承自 Animal"""

    def __init__(self, name: str, breed: str):
        # 调用父类构造方法
        super().__init__(name)
        self.breed = breed

    # 重写方法
    def speak(self) -> str:
        return "汪汪！"

    def info(self) -> str:
        # 调用父类方法
        return f"{super().info()}，是一只{self.breed}"

class Cat(Animal):
    """猫类 - 继承自 Animal"""

    def speak(self) -> str:
        return "喵喵~"

# 多态演示
animals = [Dog("旺财", "金毛"), Cat("咪咪"), Dog("小黑", "拉布拉多")]

print("多态演示:")
for animal in animals:
    print(f"  {animal.name}: {animal.speak()}")

# 类型检查
dog = Dog("旺财", "金毛")
print(f"\n类型检查:")
print(f"  isinstance(dog, Dog): {isinstance(dog, Dog)}")
print(f"  isinstance(dog, Animal): {isinstance(dog, Animal)}")
print(f"  issubclass(Dog, Animal): {issubclass(Dog, Animal)}")


# ============================================================
# 4. 多重继承
# ============================================================

print("\n" + "=" * 60)
print("4. 多重继承")
print("=" * 60)

# Python 支持多重继承，Java 不支持（但可以实现多个接口）

class Flyable:
    """可飞行的"""

    def fly(self):
        return "在空中飞翔"

class Swimmable:
    """可游泳的"""

    def swim(self):
        return "在水中游泳"

class Duck(Animal, Flyable, Swimmable):
    """鸭子 - 会飞也会游泳"""

    def speak(self):
        return "嘎嘎~"

duck = Duck("唐老鸭")
print(f"鸭子说话: {duck.speak()}")
print(f"鸭子飞行: {duck.fly()}")
print(f"鸭子游泳: {duck.swim()}")

# MRO (Method Resolution Order) - 方法解析顺序
print(f"\nMRO: {[c.__name__ for c in Duck.__mro__]}")


# ============================================================
# 5. 魔术方法 (Magic Methods / Dunder Methods)
# ============================================================

print("\n" + "=" * 60)
print("5. 魔术方法")
print("=" * 60)

# 魔术方法以双下划线开头和结尾，用于特殊操作

class Vector:
    """二维向量类 - 演示魔术方法"""

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    # __str__: str() 和 print() 使用
    def __str__(self):
        return f"Vector({self.x}, {self.y})"

    # __repr__: repr() 使用，用于调试
    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

    # __add__: + 运算符
    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    # __sub__: - 运算符
    def __sub__(self, other):
        return Vector(self.x - other.x, self.y - other.y)

    # __mul__: * 运算符
    def __mul__(self, scalar):
        return Vector(self.x * scalar, self.y * scalar)

    # __eq__: == 运算符
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    # __len__: len() 函数
    def __len__(self):
        return 2  # 二维向量

    # __getitem__: 索引访问 []
    def __getitem__(self, index):
        if index == 0:
            return self.x
        elif index == 1:
            return self.y
        raise IndexError("Vector index out of range")

    # __iter__: 迭代
    def __iter__(self):
        yield self.x
        yield self.y

    # __abs__: abs() 函数
    def __abs__(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5

# 测试魔术方法
v1 = Vector(3, 4)
v2 = Vector(1, 2)

print(f"v1 = {v1}")
print(f"v2 = {v2}")
print(f"v1 + v2 = {v1 + v2}")
print(f"v1 - v2 = {v1 - v2}")
print(f"v1 * 2 = {v1 * 2}")
print(f"v1 == v2: {v1 == v2}")
print(f"len(v1): {len(v1)}")
print(f"v1[0]: {v1[0]}, v1[1]: {v1[1]}")
print(f"abs(v1): {abs(v1):.2f}")
print(f"迭代 v1: {list(v1)}")


# ============================================================
# 6. 上下文管理器
# ============================================================

print("\n" + "=" * 60)
print("6. 上下文管理器")
print("=" * 60)

# 类似 Java 的 try-with-resources

class FileManager:
    """文件管理器 - 演示上下文管理器"""

    def __init__(self, filename: str, mode: str):
        self.filename = filename
        self.mode = mode
        self.file = None

    def __enter__(self):
        """进入 with 块时调用"""
        print(f"  打开文件: {self.filename}")
        self.file = open(self.filename, self.mode, encoding='utf-8')
        return self.file

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出 with 块时调用"""
        print(f"  关闭文件: {self.filename}")
        if self.file:
            self.file.close()
        # 返回 False 会传播异常，True 会吞掉异常
        return False

# 使用上下文管理器
print("使用 with 语句:")
with FileManager("test.txt", "w") as f:
    f.write("Hello, Python!")
    print("  写入内容")

# 清理
import os
os.remove("test.txt")
print("  文件已删除")


# ============================================================
# 7. 数据类 (Data Class)
# ============================================================

print("\n" + "=" * 60)
print("7. 数据类 (Data Class)")
print("=" * 60)

from dataclasses import dataclass, field
from typing import List

# Python 3.7+ 的数据类，自动生成 __init__, __repr__, __eq__ 等
# 类似 Java 的 record (Java 14+) 或 Lombok 的 @Data

@dataclass
class Student:
    """学生数据类"""
    name: str
    age: int
    grades: List[float] = field(default_factory=list)

    def average_grade(self) -> float:
        if not self.grades:
            return 0.0
        return sum(self.grades) / len(self.grades)

# 创建数据类实例
student1 = Student("张三", 20, [85.5, 90.0, 78.5])
student2 = Student("李四", 21)
student3 = Student("张三", 20, [85.5, 90.0, 78.5])

print(f"学生1: {student1}")
print(f"学生2: {student2}")
print(f"学生1 平均分: {student1.average_grade():.2f}")
print(f"学生1 == 学生3: {student1 == student3}")  # 自动生成的 __eq__


# ============================================================
# 8. 枚举类
# ============================================================

print("\n" + "=" * 60)
print("8. 枚举类")
print("=" * 60)

from enum import Enum, auto

class Color(Enum):
    """颜色枚举"""
    RED = 1
    GREEN = 2
    BLUE = 3

class Status(Enum):
    """状态枚举 - 使用 auto() 自动分配值"""
    PENDING = auto()
    APPROVED = auto()
    REJECTED = auto()

print(f"Color.RED: {Color.RED}")
print(f"Color.RED.name: {Color.RED.name}")
print(f"Color.RED.value: {Color.RED.value}")

# 枚举比较
print(f"\nStatus.PENDING == Status.PENDING: {Status.PENDING == Status.PENDING}")
print(f"Status.PENDING == Status.APPROVED: {Status.PENDING == Status.APPROVED}")

# 遍历枚举
print("\n所有颜色:")
for color in Color:
    print(f"  {color.name}: {color.value}")


# ============================================================
# 9. 抽象类
# ============================================================

print("\n" * 60)
print("9. 抽象类")
print("=" * 60)

from abc import ABC, abstractmethod

class Shape(ABC):
    """形状抽象类"""

    @abstractmethod
    def area(self) -> float:
        """计算面积"""
        pass

    @abstractmethod
    def perimeter(self) -> float:
        """计算周长"""
        pass

    def info(self) -> str:
        """具体方法"""
        return f"面积: {self.area():.2f}, 周长: {self.perimeter():.2f}"

class Rectangle(Shape):
    """矩形"""

    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height

    def area(self) -> float:
        return self.width * self.height

    def perimeter(self) -> float:
        return 2 * (self.width + self.height)

class Circle(Shape):
    """圆形"""

    def __init__(self, radius: float):
        self.radius = radius

    def area(self) -> float:
        import math
        return math.pi * self.radius ** 2

    def perimeter(self) -> float:
        import math
        return 2 * math.pi * self.radius

# 使用抽象类
shapes = [Rectangle(4, 5), Circle(3)]
for shape in shapes:
    print(f"{shape.__class__.__name__}: {shape.info()}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
    print("""
关键要点（Java 开发者注意）：
1. self 类似 this，必须显式声明
2. 没有严格的访问控制，_ 和 __ 只是约定
3. 支持多重继承，注意 MRO
4. 魔术方法可以重载运算符
5. @dataclass 可以快速创建数据类
6. 抽象类需要继承 ABC 并使用 @abstractmethod
    """)
