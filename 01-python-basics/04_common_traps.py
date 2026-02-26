"""
Python 常见陷阱
==============

本文件介绍 Python 中容易踩的坑，特别是对 Java 开发者来说。
运行方式：python 04_common_traps.py
"""

import copy

print("=" * 60)
print("Python 常见陷阱（特别是对 Java 开发者）")
print("=" * 60)


# ============================================================
# 1. 可变默认参数 - 最经典的陷阱！
# ============================================================

print("\n" + "=" * 60)
print("1. 可变默认参数")
print("=" * 60)

# ❌ 错误示范
def add_item_wrong(item, items=[]):
    """错误的写法：使用可变默认参数"""
    items.append(item)
    return items

print("错误示范:")
print(f"  第一次调用: {add_item_wrong('a')}")  # ['a']
print(f"  第二次调用: {add_item_wrong('b')}")  # ['a', 'b'] - 不是预期的！
print(f"  第三次调用: {add_item_wrong('c')}")  # ['a', 'b', 'c']

# 原因：默认参数在函数定义时只创建一次！

# ✅ 正确写法
def add_item_correct(item, items=None):
    """正确的写法：使用 None 作为默认值"""
    if items is None:
        items = []
    items.append(item)
    return items

print("\n正确示范:")
print(f"  第一��调用: {add_item_correct('a')}")
print(f"  第二次调用: {add_item_correct('b')}")
print(f"  第三次调用: {add_item_correct('c')}")


# ============================================================
# 2. 列表复制陷阱
# ============================================================

print("\n" + "=" * 60)
print("2. 列表复制陷阱")
print("=" * 60)

original = [1, 2, [3, 4]]

# ❌ 错误：直接赋值只是引用
ref_copy = original
ref_copy[0] = 99
print(f"直接赋值修改后 original: {original}")  # original 也被修改了！
original[0] = 1  # 恢复

# ❌ 浅拷贝：只复制一层
shallow_copy = original.copy()  # 或 original[:] 或 list(original)
shallow_copy[0] = 99
print(f"浅拷贝修改外层后 original: {original}")  # 外层不受影响
shallow_copy[2][0] = 999
print(f"浅拷贝修改内层后 original: {original}")  # 内层被修改了！

# ✅ 深拷贝：���全独立的副本
original = [1, 2, [3, 4]]  # 重置
deep_copy = copy.deepcopy(original)
deep_copy[2][0] = 999
print(f"深拷贝修改后 original: {original}")  # 完全不受影响


# ============================================================
# 3. 循环中修改列表
# ============================================================

print("\n" + "=" * 60)
print("3. 循环中修改列表")
print("=" * 60)

# ❌ 错误：在遍历时删除元素
numbers = [1, 2, 3, 4, 5, 6]
print(f"原列表: {numbers}")

# 尝试删除所有偶数
for num in numbers[:]:  # 如果不用 [:]，会出问题
    if num % 2 == 0:
        numbers.remove(num)

print(f"删除偶数后: {numbers}")

# ✅ 正确方法1：遍历副本
numbers = [1, 2, 3, 4, 5, 6]
for num in numbers[:]:  # [:] 创建副本
    if num % 2 == 0:
        numbers.remove(num)
print(f"方法1（遍历副本）: {numbers}")

# ✅ 正确方法2：列表推导式
numbers = [1, 2, 3, 4, 5, 6]
numbers = [x for x in numbers if x % 2 != 0]
print(f"方法2（列表推导式）: {numbers}")


# ============================================================
# 4. 整数缓存陷阱
# ============================================================

print("\n" + "=" * 60)
print("4. 整数缓存陷阱")
print("=" * 60)

# Python 会缓存小整数（-5 到 256）
a = 256
b = 256
print(f"a = 256, b = 256, a is b: {a is b}")  # True

c = 257
d = 257
print(f"c = 257, d = 257, c is d: {c is d}")  # 可能是 False！

# 注意：is 比较的是身份（内存地址），== 比较的是值
print(f"c == d: {c == d}")  # True

# 建议：比较值时总是使用 ==，不要用 is


# ============================================================
# 5. 字典键的陷阱
# ============================================================

print("\n" + "=" * 60)
print("5. 字典键的陷阱")
print("=" * 60)

# ❌ 错误：使用可变对象作为键
try:
    bad_dict = {[1, 2]: "value"}  # TypeError!
except TypeError as e:
    print(f"使用列表作为键: TypeError - {e}")

# ✅ 正确：使用不可变对象
good_dict = {(1, 2): "value"}  # 元组可以作为键
print(f"使用元组作为键: {good_dict}")


# ============================================================
# 6. 变量作用域陷阱
# ============================================================

print("\n" + "=" * 60)
print("6. 变量作用域陷阱")
print("=" * 60)

# Python 的作用域规则：LEGB (Local, Enclosing, Global, Built-in)

x = 10  # 全局变量

def modify_wrong():
    # ❌ 错误：尝试修改全局变量
    # x = x + 1  # UnboundLocalError!
    pass

def modify_correct():
    global x  # ✅ 正确：声明使用全局变量
    x = x + 1

print(f"修改前 x = {x}")
modify_correct()
print(f"修改后 x = {x}")

# 嵌套函数中的作用域
def outer():
    y = 10

    def inner_wrong():
        # y = y + 1  # UnboundLocalError!
        pass

    def inner_correct():
        nonlocal y  # ✅ 声明使用外层变量
        y = y + 1

    inner_correct()
    return y

print(f"嵌套函数修改后: {outer()}")


# ============================================================
# 7. 延迟绑定闭包陷阱
# ============================================================

print("\n" + "=" * 60)
print("7. 延迟绑定闭包陷阱")
print("=" * 60)

# ❌ 错误示范
functions_wrong = [lambda: i for i in range(3)]
print("错误示范 (延迟绑定):")
for f in functions_wrong:
    print(f"  {f()}")  # 全部打印 2！

# 原因：lambda 中的 i 是延迟绑定的，调用时 i 已经是 2

# ✅ 正确方法1：使用默认参数
functions_correct1 = [lambda i=i: i for i in range(3)]
print("正确方法1 (默认参数):")
for f in functions_correct1:
    print(f"  {f()}")

# ✅ 正确方法2：使用 functools.partial
from functools import partial
def make_func(i):
    return lambda: i

functions_correct2 = [make_func(i) for i in range(3)]
print("正确方法2 (辅助函数):")
for f in functions_correct2:
    print(f"  {f()}")


# ============================================================
# 8. 浮点数精度陷阱
# ============================================================

print("\n" + "=" * 60)
print("8. 浮点数精度陷阱")
print("=" * 60)

# ❌ 问题：浮点数精度
a = 0.1 + 0.2
print(f"0.1 + 0.2 = {a}")
print(f"0.1 + 0.2 == 0.3: {a == 0.3}")  # False!

# ✅ 正确方法1：使用容差比较
def float_equal(x, y, tolerance=1e-9):
    return abs(x - y) < tolerance

print(f"容差比较: {float_equal(0.1 + 0.2, 0.3)}")

# ✅ 正确方法2：使用 Decimal
from decimal import Decimal
a = Decimal('0.1') + Decimal('0.2')
print(f"Decimal: {a} == 0.3: {a == Decimal('0.3')}")


# ============================================================
# 9. 字符串不可变性
# ============================================================

print("\n" + "=" * 60)
print("9. 字符串不可变性")
print("=" * 60)

# 字符串是不可变的
s = "hello"
# s[0] = 'H'  # TypeError!

# ✅ 正确方法
s = 'H' + s[1:]  # 创建新字符串
print(f"修改后: {s}")

# 拼接大量字符串时
# ❌ 低效
result = ""
for i in range(5):
    result += str(i)  # 每次都创建新字符串
print(f"低效拼接: {result}")

# ✅ 高效
parts = [str(i) for i in range(5)]
result = "".join(parts)
print(f"高效拼接: {result}")


# ============================================================
# 10. None 比较陷阱
# ============================================================

print("\n" + "=" * 60)
print("10. None 比较陷阱")
print("=" * 60)

value = None

# ❌ 不推荐
if value == None:
    print("使用 == 比较 None")

# ✅ 推荐：使用 is
if value is None:
    print("使用 is 比较 None (推荐)")

# 原因：None 是单例，is 比较更快更准确


# ============================================================
# 11. 布尔值陷阱
# ============================================================

print("\n" + "=" * 60)
print("11. 布尔值陷阱")
print("=" * 60)

# Python 中很多值都是 "假" (Falsy)
falsy_values = [None, False, 0, 0.0, "", [], {}, (), set()]

print("Falsy 值:")
for val in falsy_values:
    print(f"  {repr(val)}: bool = {bool(val)}")

# 注意：空容器和 0 是 Falsy
my_list = []
if not my_list:
    print("\n空列表是 Falsy，进入 if 块")

# 但注意 NaN 的特殊情况
nan = float('nan')
print(f"\nNaN 比较:")
print(f"  bool(nan): {bool(nan)}")  # True!
print(f"  nan == nan: {nan == nan}")  # False!


# ============================================================
# 12. 异常处理陷阱
# ============================================================

print("\n" + "=" * 60)
print("12. 异常处理陷阱")
print("=" * 60)

# ❌ 裸 except 会捕获所有异常（包括 KeyboardInterrupt）
def bad_exception():
    try:
        # 一些操作
        raise ValueError("出错了")
    except:  # 太宽泛！
        print("捕获了异常（不推荐）")

bad_exception()

# ✅ 指定异常类型
def good_exception():
    try:
        raise ValueError("出错了")
    except ValueError as e:
        print(f"捕获 ValueError: {e}")
    except Exception as e:
        print(f"捕获其他异常: {e}")

good_exception()


# ============================================================
# 13. 迭代器耗尽陷阱
# ============================================================

print("\n" + "=" * 60)
print("13. 迭代器耗尽陷阱")
print("=" * 60)

# 生成器/迭代器只能遍历一次
numbers = (x for x in range(3))

print("第一次遍历:")
for n in numbers:
    print(f"  {n}")

print("第二次遍历:")
for n in numbers:
    print(f"  {n}")  # 没有输出！迭代器已耗尽

# ✅ 如果需要多次遍历，转换为列表
numbers = list(x for x in range(3))
print(f"列表可以多次遍历: {numbers}")


# ============================================================
# 14. += 的原地操作
# ============================================================

print("\n" + "=" * 60)
print("14. += 的原地操作")
print("=" * 60)

# 对于列表，+= 是原地操作
a = [1, 2, 3]
print(f"原列表 a: {a}, id: {id(a)}")

a += [4, 5]
print(f"a += [4, 5] 后: {a}, id: {id(a)}")  # id 不变，原地修改

a = a + [6, 7]
print(f"a = a + [6, 7] 后: {a}, id: {id(a)}")  # id 变化，创建新对象

# 这对元组有影响
t = ([1, 2], [3, 4])
try:
    t[0] += [5, 6]  # 会修改元组内的列表，但会抛出 TypeError
except TypeError as e:
    print(f"元组内列表 += 操作: {e}")
print(f"但元组内的列表被修改了: {t}")


# ============================================================
# 总结
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("陷阱总结")
    print("=" * 60)
    print("""
1. 可变默认参数 - 使用 None 作为默认值
2. 列表复制 - 使用 copy.deepcopy() 进行深拷贝
3. 循环中修改列表 - 遍历副本或使用列表推导式
4. 整数缓存 - 比较值用 ==，不用 is
5. 字典键 - 必须是不可变对象
6. 变量作用域 - 使用 global/nonlocal 声明
7. 延迟绑定闭包 - 使用默认参数捕获值
8. 浮点数精度 - 使用 Decimal 或容差比较
9. 字符串不可变 - 使用 join() 拼接
10. None 比较 - 使用 is 而不是 ==
11. 布尔值陷阱 - 注意空容器和 NaN
12. 异常处理 - 指定异常类型
13. 迭代器耗尽 - 转换为列表复用
14. += 操作 - 注意原地修改和创建新对象的区别

记住这些陷阱，可以避免很多难以调试的 bug！
    """)
