"""
Python 基础语法：变量、数据类型、控制流
==========================================

本文件介绍 Python 的基础语法，并与 Java 进行对比说明。
运行方式：python 01_syntax.py
"""

# ============================================================
# 1. 变量和数据类型
# ============================================================

print("=" * 60)
print("1. 变量和数据类型")
print("=" * 60)

# Python 是动态类型语言，变量不需要声明类型
# Java: String name = "张三";
name = "张三"          # 字符串 (str)
age = 25              # 整数 (int)
height = 1.75         # 浮点数 (float)
is_student = True     # ��尔值 (bool) - 注意大写 True/False

print(f"姓名: {name}, 类型: {type(name)}")
print(f"年龄: {age}, 类型: {type(age)}")
print(f"身高: {height}, 类型: {type(height)}")
print(f"是否学生: {is_student}, 类型: {type(is_student)}")

# 类型转换
# Java: String numStr = String.valueOf(42);
# Java: int num = Integer.parseInt("42");
num_str = str(42)       # 整数转字符串
num_int = int("42")     # 字符串转整数
num_float = float("3.14")  # 字符串转浮点数

print(f"\n类型转换: {num_str} -> {type(num_str)}")
print(f"类型转换: {num_int} -> {type(num_int)}")
print(f"类型转换: {num_float} -> {type(num_float)}")


# ============================================================
# 2. 字符串操作
# ============================================================

print("\n" + "=" * 60)
print("2. 字符串操作")
print("=" * 60)

# Python 字符串可以用单引号或双引号
s1 = 'Hello'
s2 = "World"

# 字符串拼接
# Java: String result = s1 + " " + s2;
result = s1 + " " + s2
print(f"拼接: {result}")

# f-string 格式化（Python 3.6+，推荐使用）
# Java: String.format("姓名: %s, 年龄: %d", name, age)
print(f"格式化: 姓名: {name}, 年龄: {age}")

# 多行字符串
# Java: 使用 + 号连接多行，��使用文本块 (Java 15+)
multiline = """
这是一个
多行字符串
"""
print(f"多行字符串: {multiline.strip()}")

# 常用字符串方法
text = "  Hello, Python!  "
print(f"原始: '{text}'")
print(f"strip(): '{text.strip()}'")       # 去除首尾空格
print(f"lower(): '{text.lower()}'")       # 转小写
print(f"upper(): '{text.upper()}'")       # 转大写
print(f"replace(): '{text.replace('Python', 'Java')}'")  # 替换
print(f"split(): {text.split(',')}")      # 分割


# ============================================================
# 3. 列表 (List) - 类似 Java 的 ArrayList
# ============================================================

print("\n" + "=" * 60)
print("3. 列表 (List)")
print("=" * 60)

# 创建列表
# Java: List<Integer> numbers = new ArrayList<>(Arrays.asList(1, 2, 3));
numbers = [1, 2, 3, 4, 5]
mixed = [1, "hello", 3.14, True]  # Python 列表可以混合类型

print(f"整数列表: {numbers}")
print(f"混合列表: {mixed}")

# 列表操作
numbers.append(6)          # 添加元素 (Java: numbers.add(6))
numbers.insert(0, 0)       # 在指定位置插入
numbers.remove(3)          # 删除指定值
popped = numbers.pop()     # 弹出最后一个元素

print(f"操作后: {numbers}")
print(f"弹出的元素: {popped}")

# 列表切片 - Python 特有，非常强大
# 语法: list[start:end:step]  (end 不包含在内)
nums = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
print(f"\n列表切片演示 (原列表: {nums})")
print(f"nums[0:5]: {nums[0:5]}")     # 前5个元素
print(f"nums[:5]: {nums[:5]}")       # 同上，省略 start
print(f"nums[5:]: {nums[5:]}")       # 从第5个到末尾
print(f"nums[-3:]: {nums[-3:]}")     # 最后3个元素
print(f"nums[::2]: {nums[::2]}")     # 每隔一个取一个
print(f"nums[::-1]: {nums[::-1]}")   # 反转列表

# 列表推导式 - Python 特有的简洁写法
# Java: List<Integer> squares = numbers.stream().map(x -> x * x).collect(Collectors.toList());
squares = [x ** 2 for x in range(10)]
print(f"\n列表推导式 (0-9的平方): {squares}")

# 带条件的列表推导式
# Java: List<Integer> evenSquares = numbers.stream().filter(x -> x % 2 == 0).map(x -> x * x).collect(Collectors.toList());
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]
print(f"偶数的平方: {even_squares}")


# ============================================================
# 4. 元组 (Tuple) - 不可变列表
# ============================================================

print("\n" + "=" * 60)
print("4. 元组 (Tuple)")
print("=" * 60)

# 元组是不可变的，类似于 Java 的 final 数组或不可变集合
point = (3, 4)
print(f"点坐标: {point}")

# 元组解包 - Python 特有
x, y = point
print(f"解包: x={x}, y={y}")

# 函数返回多个值时常用元组
def get_min_max(numbers):
    return min(numbers), max(numbers)

minimum, maximum = get_min_max([1, 2, 3, 4, 5])
print(f"最小值: {minimum}, 最大值: {maximum}")


# ============================================================
# 5. 字典 (Dictionary) - 类似 Java 的 HashMap
# ============================================================

print("\n" + "=" * 60)
print("5. 字典 (Dictionary)")
print("=" * 60)

# 创建字典
# Java: Map<String, Object> person = new HashMap<>();
person = {
    "name": "张三",
    "age": 25,
    "city": "北京"
}
print(f"字典: {person}")

# 访问和修改
print(f"姓名: {person['name']}")       # 如果键不存在会报错
print(f"姓名: {person.get('name')}")   # 推荐使用 get 方法
print(f"性别: {person.get('gender', '未知')}")  # 提供默认值

# 添加/修改
person["gender"] = "男"
person["age"] = 26
print(f"修改后: {person}")

# 遍历字典
print("\n遍历字典:")
for key, value in person.items():
    print(f"  {key}: {value}")

# 字典推导式
squares_dict = {x: x ** 2 for x in range(5)}
print(f"\n字典推导式: {squares_dict}")


# ============================================================
# 6. 集合 (Set) - 类似 Java 的 HashSet
# ============================================================

print("\n" + "=" * 60)
print("6. 集合 (Set)")
print("=" * 60)

# 创建集合
# Java: Set<Integer> set = new HashSet<>(Arrays.asList(1, 2, 3));
numbers_set = {1, 2, 3, 4, 5}
print(f"集合: {numbers_set}")

# 集合自动去重
duplicates = {1, 1, 2, 2, 3, 3}
print(f"去重: {duplicates}")

# 集合操作
a = {1, 2, 3}
b = {3, 4, 5}
print(f"\n集合 a: {a}, 集合 b: {b}")
print(f"并集: {a | b}")      # 或 a.union(b)
print(f"交集: {a & b}")      # 或 a.intersection(b)
print(f"差集: {a - b}")      # 或 a.difference(b)


# ============================================================
# 7. 控制流
# ============================================================

print("\n" + "=" * 60)
print("7. 控制流")
print("=" * 60)

# if-elif-else
# Java: if (...) { } else if (...) { } else { }
score = 85

if score >= 90:
    grade = "A"
elif score >= 80:    # 注意是 elif，不是 else if
    grade = "B"
elif score >= 70:
    grade = "C"
else:
    grade = "D"

print(f"分数 {score} 等级: {grade}")

# for 循环
# Java: for (int i = 0; i < 5; i++) { }
print("\nfor 循环:")
for i in range(5):
    print(f"  i = {i}")

# 遍历列表
fruits = ["苹果", "香蕉", "橙子"]
print("\n遍历列表:")
for index, fruit in enumerate(fruits):  # 类似 Java 的 for-each with index
    print(f"  {index}: {fruit}")

# while 循环
# Java: while (count < 3) { ... }
count = 0
print("\nwhile 循环:")
while count < 3:
    print(f"  count = {count}")
    count += 1

# 循环控制
print("\n循环控制:")
for i in range(10):
    if i == 3:
        continue  # 跳过本次循环
    if i == 7:
        break     # 跳出循环
    print(f"  i = {i}")


# ============================================================
# 8. 异常处理
# ============================================================

print("\n" + "=" * 60)
print("8. 异常处理")
print("=" * 60)

# try-except (类似 Java 的 try-catch)
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"捕获异常: {e}")

# 多个异常类型
try:
    numbers = [1, 2, 3]
    print(numbers[10])
except (IndexError, KeyError) as e:
    print(f"捕获索引/键错误: {e}")

# try-except-else-finally
try:
    result = 10 / 2
except ZeroDivisionError:
    print("除零错误")
else:
    print(f"计算成功: {result}")  # 没有异常时执行
finally:
    print("无论如何都执行")       # 总是执行


# ============================================================
# 9. 文件操作
# ============================================================

print("\n" + "=" * 60)
print("9. 文件操作")
print("=" * 60)

# 写入文件
# Java: try (FileWriter writer = new FileWriter("test.txt")) { ... }
with open("test.txt", "w", encoding="utf-8") as f:
    f.write("Hello, Python!\n")
    f.write("你好，Python！\n")

print("文件已写入")

# 读取文件
with open("test.txt", "r", encoding="utf-8") as f:
    content = f.read()
    print(f"文件内容:\n{content}")

# 逐行读取
print("逐行读取:")
with open("test.txt", "r", encoding="utf-8") as f:
    for line in f:
        print(f"  {line.strip()}")

# 清理测试文件
import os
os.remove("test.txt")
print("测试文件已删除")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
    print("""
关键要点（Java 开发者注意）：
1. Python 使用缩进而不是大括号
2. 变量不需要声明类型（动态类型）
3. 列表切片非常强大 [start:end:step]
4. 字典、列表、集合都有推导式
5. for 循环更像是 Java 的 for-each
6. 使用 with 语句处理资源（类似 Java 的 try-with-resources）
    """)
