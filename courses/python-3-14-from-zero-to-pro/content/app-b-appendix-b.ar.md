# الملحق ب: حلول جميع التمارين

**في هذا الملحق**

- **** ملاحظة قبل البدء
- **** الفصل 3: المتغيرات
- **** الفصل 4: التعامل مع النصوص
- **** الفصل 5: الأرقام والعمليات الحسابية
- **** الفصل 6: اتخاذ القرار (Control Flow)
- **** الفصل 7: التكرار (Loops)
- **** الفصل 8: القوائم (Lists)
- **** الفصل 9: القواميس والمجموعات
- **** الفصل 10: الدوال
- **** الفصل 11: معالجة الأخطاء
- **** الفصل 12: الدوال المتقدمة
- **** الفصل 13 و14: البرمجة الكائنية
- **** الفصل 15: Type Hints
- **** الفصل 16: الملفات وتنسيقات البيانات
- **** الفصل 17: البرمجة غير المتزامنة
- **** الفصل 18: إدارة المشاريع
- **** الفصل 19: FastAPI
- **** الفصل 20: تحليل البيانات
- **** الفصل 21: Web Scraping
- **** الفصل 22: الذكاء الاصطناعي
- **** الفصل 23: أدوات CLI
- **** الفصل 24: Clean Code
- **** الفصل 25: الاختبار (Testing)
- **** الفصل 26: من الكود إلى المنتج
- **** خاتمة الملحق

---

## ملاحظة قبل البدء

هذا الملحق يُقدّم حلولًا نموذجية لتمارين الكتاب، مرتّبة حسب الفصول. تذكّر دائمًا: **«الحل النموذجي» ليس «الحل الوحيد الصحيح»** — في البرمجة، غالبًا توجد عدة طرق صحيحة للوصول لنفس النتيجة. إذا توصّلت لحل مختلف يعمل بشكل صحيح ويتبع الممارسات الجيدة، فهو صحيح تمامًا ولو اختلف عن المعروض هنا.

> 💡 **نصيحة قبل القراءة:** حاول حل كل تمرين بنفسك أولًا، مهما استغرق الأمر، قبل النظر إلى الحل. القيمة التعليمية الحقيقية تكمن في الصراع مع المشكلة، وليس في قراءة الحل النهائي.

نظرًا لضخامة عدد التمارين عبر 26 فصلاً، سنعرض حلولًا كاملة وعملية لتمارين مُختارة من كل مستوى في كل فصل، مع التركيز على الأمثلة الأكثر تمثيلاً للمفاهيم الأساسية.

---

## الفصل 3: المتغيرات

<details>
<summary>✅ 🟢 تمرين: أنشئ متغيرات لاسمك وعمرك وطولك، واطبعها بجملة واحدة</summary>
```python
name: str = "سارة"
age: int = 25
height: float = 1.65

print(f"اسمي {name}، عمري {age} سنة، وطولي {height} متر.")
```

</details>

<details>
<summary>✅ 🟡 تمرين: بدّل قيم متغيرين دون استخدام متغيّر ثالث</summary>
```python
a: int = 5
b: int = 10

a, b = b, a  # الطريقة البايثونية لتبديل القيم مباشرة

print(f"a = {a}, b = {b}")  # a = 10, b = 5
```

> 🔄 هذه الطريقة ("Tuple Unpacking") تُعدّ الأسلوب المثالي في بايثون، مقارنة بلغات مثل C التي تتطلب متغيرًا ثالثًا مؤقتًا.
</details>

<details>
<summary>✅ 🔴 تحدي: احسب عمر شخص بالأيام تقريبيًا من عمره بالسنوات</summary>
```python
age_years: int = 25
days_per_year: float = 365.25  # لمراعاة السنوات الكبيسة تقريبيًا

age_in_days: float = age_years * days_per_year
print(f"العمر التقريبي بالأيام: {age_in_days:.0f} يوم")
```

</details>

---

## الفصل 4: التعامل مع النصوص

<details>
<summary>✅ 🟢 تمرين: اطبع اسمك بأحرف كبيرة وصغيرة</summary>
```python
name = "Ahmed"
print(name.upper())   # AHMED
print(name.lower())   # ahmed
```

</details>

<details>
<summary>✅ 🟡 تمرين: تحقق إن كانت كلمة معينة موجودة داخل جملة</summary>
```python
sentence = "تعلم بايثون ممتع ومفيد"
word = "ممتع"

if word in sentence:
    print(f"الكلمة '{word}' موجودة في الجملة")
else:
    print(f"الكلمة '{word}' غير موجودة")
```

</details>

<details>
<summary>✅ 🔴 تحدي: اعكس كل كلمة في جملة مع الحفاظ على ترتيب الكلمات</summary>
```python
sentence = "Python is powerful"
words = sentence.split()
reversed_words = [word[::-1] for word in words]
result = " ".join(reversed_words)

print(result)  # nohtyP si lufrewop
```

</details>

---

## الفصل 5: الأرقام والعمليات الحسابية

<details>
<summary>✅ 🟢 تمرين: احسب مساحة ومحيط مستطيل</summary>
```python
length: float = 8.5
width: float = 4.2

area = length * width
perimeter = 2 * (length + width)

print(f"المساحة: {area} | المحيط: {perimeter}")
```

</details>

<details>
<summary>✅ 🟡 تمرين: حوّل درجة حرارة من فهرنهايت إلى مئوية</summary>
```python
fahrenheit: float = 98.6
celsius = (fahrenheit - 32) * 5 / 9

print(f"{fahrenheit}°F = {celsius:.2f}°C")
```

</details>

<details>
<summary>✅ 🔴 تحدي: احسب الفائدة المركبة على مبلغ معين</summary>
```python
principal: float = 1000.0
annual_rate: float = 0.05
years: int = 10

final_amount = principal * (1 + annual_rate) ** years
print(f"المبلغ بعد {years} سنوات: {final_amount:.2f}")
```

</details>

---

## الفصل 6: اتخاذ القرار (Control Flow)

<details>
<summary>✅ 🟢 تمرين: برنامج يحدد إن كان الرقم زوجيًا أم فرديًا</summary>
```python
number = int(input("أدخل رقمًا: "))

if number % 2 == 0:
    print("الرقم زوجي")
else:
    print("الرقم فردي")
```

</details>

<details>
<summary>✅ 🟡 تمرين: برنامج تقدير درجة الطالب (A/B/C/D/F)</summary>
```python
score = int(input("أدخل الدرجة: "))

if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
elif score >= 70:
    grade = "C"
elif score >= 60:
    grade = "D"
else:
    grade = "F"

print(f"التقدير: {grade}")
```

</details>

<details>
<summary>✅ 🔴 تحدي: برنامج يحدد نوع المثلث (متساوي الأضلاع/متساوي الساقين/مختلف الأضلاع) من أطوال أضلاعه الثلاثة</summary>
```python
a, b, c = 5, 5, 8

if a == b == c:
    triangle_type = "متساوي الأضلاع"
elif a == b or b == c or a == c:
    triangle_type = "متساوي الساقين"
else:
    triangle_type = "مختلف الأضلاع"

# التحقق من صحة المثلث أولاً
if a + b > c and a + c > b and b + c > a:
    print(f"نوع المثلث: {triangle_type}")
else:
    print("هذه الأطوال لا تُشكّل مثلثًا صحيحًا")
```

</details>

---

## الفصل 7: التكرار (Loops)

<details>
<summary>✅ 🟢 تمرين: اطبع جدول الضرب لرقم معين</summary>
```python
number = 7

for i in range(1, 11):
    print(f"{number} × {i} = {number * i}")
```

</details>

<details>
<summary>✅ 🟡 تمرين: احسب مجموع الأعداد الفردية من 1 إلى 100</summary>
```python
total = sum(n for n in range(1, 101) if n % 2 != 0)
print(f"مجموع الأعداد الفردية: {total}")
```

</details>

<details>
<summary>✅ 🔴 تحدي: اطبع مثلثًا من النجوم بعدد أسطر يحدده المستخدم</summary>
```python
rows = 5

for i in range(1, rows + 1):
    print("*" * i)

# شكل هرمي متناظر
for i in range(1, rows + 1):
    spaces = " " * (rows - i)
    stars = "*" * (2 * i - 1)
    print(spaces + stars)
```

</details>

---

## الفصل 8: القوائم (Lists)

<details>
<summary>✅ 🟢 تمرين: أنشئ قائمة بأسماء فواكه واطبع كل اسم مع رقمه</summary>
```python
fruits = ["تفاح", "موز", "برتقال", "عنب"]

for index, fruit in enumerate(fruits, start=1):
    print(f"{index}. {fruit}")
```

</details>

<details>
<summary>✅ 🟡 تمرين: أزل التكرارات من قائمة مع الحفاظ على الترتيب</summary>
```python
numbers = [1, 3, 2, 3, 1, 5, 4, 2]

seen = set()
unique_numbers = []
for n in numbers:
    if n not in seen:
        seen.add(n)
        unique_numbers.append(n)

print(unique_numbers)  # [1, 3, 2, 5, 4]
```

</details>

<details>
<summary>✅ 🔴 تحدي: دمج قائمتين مرتبتين في قائمة واحدة مرتبة (بدون استخدام sorted مباشرة)</summary>
```python
def merge_sorted(list1: list[int], list2: list[int]) -> list[int]:
    merged = []
    i, j = 0, 0

    while i < len(list1) and j < len(list2):
        if list1[i] <= list2[j]:
            merged.append(list1[i])
            i += 1
        else:
            merged.append(list2[j])
            j += 1

    merged.extend(list1[i:])
    merged.extend(list2[j:])
    return merged

result = merge_sorted([1, 3, 5, 7], [2, 4, 6, 8])
print(result)  # [1, 2, 3, 4, 5, 6, 7, 8]
```

</details>

---

## الفصل 9: القواميس والمجموعات

<details>
<summary>✅ 🟢 تمرين: أنشئ قاموسًا لمعلومات طالب واطبعها</summary>
```python
student = {
    "name": "ليلى",
    "age": 20,
    "major": "هندسة برمجيات",
}

for key, value in student.items():
    print(f"{key}: {value}")
```

</details>

<details>
<summary>✅ 🟡 تمرين: احسب عدد تكرار كل كلمة في نص</summary>
```python
text = "python is great python is fun"
words = text.split()

word_count: dict[str, int] = {}
for word in words:
    word_count[word] = word_count.get(word, 0) + 1

print(word_count)  # {'python': 2, 'is': 2, 'great': 1, 'fun': 1}
```

</details>

<details>
<summary>✅ 🔴 تحدي: أوجد العناصر المشتركة والمختلفة بين مجموعتين</summary>
```python
set_a = {1, 2, 3, 4, 5}
set_b = {4, 5, 6, 7, 8}

common = set_a & set_b
only_in_a = set_a - set_b
only_in_b = set_b - set_a
all_unique = set_a ^ set_b  # الاختلاف المتماثل

print(f"مشترك: {common}")
print(f"فقط في أ: {only_in_a}")
print(f"فقط في ب: {only_in_b}")
print(f"غير مشترك بينهما: {all_unique}")
```

</details>

---

## الفصل 10: الدوال

<details>
<summary>✅ 🟢 تمرين: دالة تحسب مساحة دائرة</summary>
```python
import math

def circle_area(radius: float) -> float:
    return math.pi * radius ** 2

print(f"{circle_area(5):.2f}")  # 78.54
```

</details>

<details>
<summary>✅ 🟡 تمرين: دالة تتحقق إن كان رقم أوليًا</summary>
```python
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True

primes = [n for n in range(2, 50) if is_prime(n)]
print(primes)
```

</details>

<details>
<summary>✅ 🔴 تحدي: دالة recursion لحساب متتالية فيبوناتشي مع Memoization</summary>
```python
from functools import lru_cache

@lru_cache(maxsize=None)
def fibonacci(n: int) -> int:
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

result = [fibonacci(i) for i in range(15)]
print(result)
```

> 💡 بدون `@lru_cache`، حساب `fibonacci(35)` يستغرق ثواني بسبب إعادة حساب نفس القيم ملايين المرات. الـ memoization تحل هذه المشكلة بتخزين النتائج المحسوبة مسبقًا.
</details>

---

## الفصل 11: معالجة الأخطاء

<details>
<summary>✅ 🟢 تمرين: تعامل مع خطأ القسمة على صفر</summary>
```python
def safe_divide(a: float, b: float) -> float | None:
    try:
        return a / b
    except ZeroDivisionError:
        print("خطأ: لا يمكن القسمة على صفر")
        return None

print(safe_divide(10, 2))   # 5.0
print(safe_divide(10, 0))   # خطأ: ... ثم None
```

</details>

<details>
<summary>✅ 🟡 تمرين: تحقق من صحة إدخال المستخدم لرقم باستخدام try/except في حلقة</summary>
```python
def get_valid_number() -> int:
    while True:
        try:
            return int(input("أدخل رقمًا صحيحًا: "))
        except ValueError:
            print("إدخال غير صالح، حاول مرة أخرى")

# number = get_valid_number()
```

</details>

<details>
<summary>✅ 🔴 تحدي: أنشئ استثناءً مخصصًا لرصيد غير كافٍ في نظام حسابات بنكية</summary>
```python
class InsufficientFundsError(Exception):
    def __init__(self, balance: float, amount: float) -> None:
        self.balance = balance
        self.amount = amount
        super().__init__(
            f"رصيد غير كافٍ: الرصيد {balance}, المطلوب سحبه {amount}"
        )

def withdraw(balance: float, amount: float) -> float:
    if amount > balance:
        raise InsufficientFundsError(balance, amount)
    return balance - amount

try:
    withdraw(100, 150)
except InsufficientFundsError as e:
    print(f"فشلت العملية: {e}")
```

</details>

---

## الفصل 12: الدوال المتقدمة

<details>
<summary>✅ 🟢 تمرين: استخدم lambda مع sorted لترتيب قائمة أزواج حسب العنصر الثاني</summary>
```python
pairs = [(1, 5), (2, 2), (3, 8), (4, 1)]
sorted_pairs = sorted(pairs, key=lambda pair: pair[1])
print(sorted_pairs)  # [(4, 1), (2, 2), (1, 5), (3, 8)]
```

</details>

<details>
<summary>✅ 🟡 تمرين: اكتب generator يُنتج الأعداد الأولية بلا حدود</summary>
```python
from collections.abc import Iterator

def prime_generator() -> Iterator[int]:
    n = 2
    while True:
        if all(n % i != 0 for i in range(2, int(n ** 0.5) + 1)):
            yield n
        n += 1

gen = prime_generator()
first_10_primes = [next(gen) for _ in range(10)]
print(first_10_primes)
```

</details>

<details>
<summary>✅ 🔴 تحدي: اكتب decorator يقيس زمن تنفيذ أي دالة</summary>
```python
import time
from functools import wraps
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

def timer(func: Callable[..., T]) -> Callable[..., T]:
    @wraps(func)
    def wrapper(*args, **kwargs) -> T:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"{func.__name__} استغرقت {elapsed:.4f} ثانية")
        return result
    return wrapper

@timer
def slow_function() -> None:
    time.sleep(0.5)

slow_function()
```

</details>

---

## الفصل 13 و14: البرمجة الكائنية

<details>
<summary>✅ 🟢 تمرين: صنف `Car` بخصائص وتابع `honk`</summary>
```python
class Car:
    def __init__(self, brand: str, model: str, year: int) -> None:
        self.brand = brand
        self.model = model
        self.year = year

    def honk(self) -> str:
        return f"{self.brand} {self.model}: بيب بيب! 🚗"

    def __str__(self) -> str:
        return f"{self.year} {self.brand} {self.model}"

car = Car("Toyota", "Corolla", 2024)
print(car)
print(car.honk())
```

</details>

<details>
<summary>✅ 🟡 تمرين: وراثة — صنف `ElectricCar` يرث من `Car` ويضيف `battery_range`</summary>
```python
class ElectricCar(Car):
    def __init__(
        self, brand: str, model: str, year: int, battery_range: int
    ) -> None:
        super().__init__(brand, model, year)
        self.battery_range = battery_range

    def __str__(self) -> str:
        base = super().__str__()
        return f"{base} (مدى البطارية: {self.battery_range} كم)"

tesla = ElectricCar("Tesla", "Model 3", 2024, 500)
print(tesla)
```

</details>

<details>
<summary>✅ 🔴 تحدي: نظام أشكال هندسية باستخدام Abstract Base Class ومبدأ Polymorphism</summary>
```python
from abc import ABC, abstractmethod
import math

class Shape(ABC):
    @abstractmethod
    def area(self) -> float: ...

    @abstractmethod
    def perimeter(self) -> float: ...

class Circle(Shape):
    def __init__(self, radius: float) -> None:
        self.radius = radius

    def area(self) -> float:
        return math.pi * self.radius ** 2

    def perimeter(self) -> float:
        return 2 * math.pi * self.radius

class Rectangle(Shape):
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height

    def area(self) -> float:
        return self.width * self.height

    def perimeter(self) -> float:
        return 2 * (self.width + self.height)

shapes: list[Shape] = [Circle(5), Rectangle(4, 6)]

for shape in shapes:
    print(f"{type(shape).__name__}: مساحة={shape.area():.2f}, محيط={shape.perimeter():.2f}")
```

</details>

---

## الفصل 15: Type Hints

<details>
<summary>✅ 🟡 تمرين: أضف Type Hints كاملة لدالة تُعالج قائمة طلبات</summary>
```python
from dataclasses import dataclass

@dataclass
class Order:
    item: str
    quantity: int
    price: float

def total_revenue(orders: list[Order]) -> float:
    return sum(order.quantity * order.price for order in orders)

orders = [Order("كتاب", 3, 20.0), Order("قلم", 10, 2.5)]
print(total_revenue(orders))  # 85.0
```

</details>

<details>
<summary>✅ 🔴 تحدي: استخدم Generic لكتابة صنف `Stack` يعمل مع أي نوع بيانات</summary>
```python
from typing import Generic, TypeVar

T = TypeVar("T")

class Stack(Generic[T]):
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        return self._items.pop()

    def is_empty(self) -> bool:
        return len(self._items) == 0

int_stack: Stack[int] = Stack()
int_stack.push(1)
int_stack.push(2)
print(int_stack.pop())  # 2
```

</details>

---

## الفصل 16: الملفات وتنسيقات البيانات

<details>
<summary>✅ 🟡 تمرين: اقرأ ملف CSV واحسب متوسط عمود معين</summary>
```python
import csv
from pathlib import Path

csv_path = Path("students.csv")

ages: list[int] = []
with csv_path.open(encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        ages.append(int(row["age"]))

average_age = sum(ages) / len(ages) if ages else 0
print(f"متوسط الأعمار: {average_age:.1f}")
```

</details>

<details>
<summary>✅ 🔴 تحدي: احفظ واسترجع كائنات مخصصة من/إلى JSON</summary>
```python
import json
from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass
class Contact:
    name: str
    phone: str

contacts = [Contact("أحمد", "0501234567"), Contact("سارة", "0559876543")]

# الحفظ
data = [asdict(c) for c in contacts]
Path("contacts.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
)

# الاسترجاع
loaded_data = json.loads(Path("contacts.json").read_text(encoding="utf-8"))
loaded_contacts = [Contact(**item) for item in loaded_data]
print(loaded_contacts)
```

</details>

---

## الفصل 17: البرمجة غير المتزامنة

<details>
<summary>✅ 🟡 تمرين: نفّذ عدة طلبات «وهمية» بالتوازي باستخدام asyncio.gather</summary>
```python
import asyncio

async def fetch_data(source: str, delay: float) -> str:
    await asyncio.sleep(delay)
    return f"بيانات من {source}"

async def main() -> None:
    results = await asyncio.gather(
        fetch_data("API-1", 1),
        fetch_data("API-2", 2),
        fetch_data("API-3", 0.5),
    )
    print(results)

asyncio.run(main())
```

</details>

<details>
<summary>✅ 🔴 تحدي: استخدم asyncio.Semaphore لتحديد عدد العمليات المتزامنة</summary>
```python
import asyncio

async def limited_task(semaphore: asyncio.Semaphore, task_id: int) -> None:
    async with semaphore:
        print(f"بدء المهمة {task_id}")
        await asyncio.sleep(1)
        print(f"انتهت المهمة {task_id}")

async def main() -> None:
    semaphore = asyncio.Semaphore(3)  # 3 مهام متزامنة كحد أقصى
    tasks = [limited_task(semaphore, i) for i in range(10)]
    await asyncio.gather(*tasks)

asyncio.run(main())
```

</details>

---

## الفصل 18: إدارة المشاريع

<details>
<summary>✅ 🟡 تمرين: أنشئ مشروعًا جديدًا بـ uv وأضف تبعية وفعّل Git</summary>
```bash
uv init my_project
cd my_project
uv add requests
git init
git add .
git commit -m "Initial commit"
```

</details>

---

## الفصل 19: FastAPI

<details>
<summary>✅ 🟡 تمرين: أضف endpoint لحذف مهمة بالـ ID</summary>
```python
from fastapi import FastAPI, HTTPException

app = FastAPI()
tasks_db: dict[int, dict] = {1: {"title": "تعلم FastAPI"}}

@app.delete("/tasks/{task_id}")
def delete_task(task_id: int) -> dict[str, str]:
    if task_id not in tasks_db:
        raise HTTPException(status_code=404, detail="المهمة غير موجودة")
    del tasks_db[task_id]
    return {"message": "تم الحذف بنجاح"}
```

</details>

<details>
<summary>✅ 🔴 تحدي: أضف نظام ترقيم صفحات (Pagination) لقائمة المهام</summary>
```python
from fastapi import FastAPI, Query

app = FastAPI()
all_tasks = [{"id": i, "title": f"مهمة {i}"} for i in range(1, 101)]

@app.get("/tasks")
def list_tasks(
    page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=50)
) -> dict:
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "page": page,
        "page_size": page_size,
        "total": len(all_tasks),
        "items": all_tasks[start:end],
    }
```

</details>

---

## الفصل 20: تحليل البيانات

<details>
<summary>✅ 🟡 تمرين: استخدم pandas لإيجاد أعلى 5 قيم مبيعات في ملف بيانات</summary>
```python
import pandas as pd

df = pd.read_csv("sales.csv")
top_5 = df.nlargest(5, "sales_amount")
print(top_5[["product", "sales_amount"]])
```

</details>

<details>
<summary>✅ 🔴 تحدي: ارسم رسمًا بيانيًا يوضح المبيعات الشهرية مع تمييز أعلى شهر</summary>
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("sales.csv", parse_dates=["date"])
monthly = df.groupby(df["date"].dt.to_period("M"))["sales_amount"].sum()

colors = ["orange" if v == monthly.max() else "steelblue" for v in monthly]

plt.figure(figsize=(10, 5))
plt.bar(monthly.index.astype(str), monthly.values, color=colors)
plt.title("المبيعات الشهرية")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_sales.png")
```

</details>

---

## الفصل 21: Web Scraping

<details>
<summary>✅ 🟡 تمرين: استخرج جميع الروابط من صفحة ويب</summary>
```python
import requests
from bs4 import BeautifulSoup

response = requests.get("https://example.com", timeout=10)
response.raise_for_status()
soup = BeautifulSoup(response.text, "html.parser")

links = [a["href"] for a in soup.find_all("a", href=True)]
print(links)
```

</details>

<details>
<summary>✅ 🔴 تحدي: تعامل مع pagination لاستخراج بيانات من عدة صفحات</summary>
```python
import time
import requests
from bs4 import BeautifulSoup

all_titles: list[str] = []

for page in range(1, 4):
    url = f"https://books.toscrape.com/catalogue/page-{page}.html"
    response = requests.get(url, timeout=10)
    if response.status_code != 200:
        break

    soup = BeautifulSoup(response.text, "html.parser")
    titles = [h3.a["title"] for h3 in soup.select("h3")]
    all_titles.extend(titles)
    time.sleep(1)  # احترام الخادم

print(f"إجمالي الكتب المستخرجة: {len(all_titles)}")
```

</details>

---

## الفصل 22: الذكاء الاصطناعي

<details>
<summary>✅ 🟡 تمرين: درّب نموذج تصنيف بسيط وقيّم دقته</summary>
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"الدقة: {accuracy_score(y_test, predictions):.2%}")
```

</details>

<details>
<summary>✅ 🔴 تحدي: قارن أداء 3 نماذج مختلفة باستخدام Pipeline وStandardScaler</summary>
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(random_state=42),
}

for name, model in models.items():
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipeline.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"{name}: {accuracy:.2%}")
```

</details>

---

## الفصل 23: أدوات CLI

<details>
<summary>✅ 🟡 تمرين: أداة click تحسب إحصائيات ملف نصي (عدد الأسطر/الكلمات/الأحرف)</summary>
```python
import click
from pathlib import Path

@click.command()
@click.argument("file_path", type=click.Path(exists=True))
def wordcount(file_path: str) -> None:
    """يحسب عدد الأسطر والكلمات والأحرف في ملف نصي."""
    text = Path(file_path).read_text(encoding="utf-8")
    lines = text.splitlines()
    words = text.split()

    click.echo(f"الأسطر: {len(lines)}")
    click.echo(f"الكلمات: {len(words)}")
    click.echo(f"الأحرف: {len(text)}")

if __name__ == "__main__":
    wordcount()
```

</details>

<details>
<summary>✅ 🔴 تحدي: أداة CLI بأوامر فرعية متعددة (مجموعة أوامر click.group)</summary>
```python
import click

@click.group()
def cli() -> None:
    """أداة إدارة مهام بسيطة."""
    pass

@cli.command()
@click.argument("title")
def add(title: str) -> None:
    """إضافة مهمة جديدة."""
    click.echo(f"تمت إضافة: {title}")

@cli.command()
def list() -> None:
    """عرض كل المهام."""
    click.echo("عرض المهام...")

if __name__ == "__main__":
    cli()
```

</details>

---

## الفصل 24: Clean Code

<details>
<summary>✅ 🟡 تمرين: أعد هيكلة دالة طويلة تخالف مبدأ المسؤولية الواحدة</summary>
```python
# قبل: دالة واحدة تفعل كل شيء
def process_order_bad(order: dict) -> None:
    # تحقق + حساب + طباعة + حفظ، كل هذا في دالة واحدة
    ...

# بعد: تقسيم حسب المسؤولية
def validate_order(order: dict) -> bool:
    return order.get("quantity", 0) > 0

def calculate_total(order: dict) -> float:
    return order["quantity"] * order["price"]

def save_order(order: dict, total: float) -> None:
    print(f"تم حفظ الطلب بمبلغ {total}")

def process_order(order: dict) -> None:
    if not validate_order(order):
        raise ValueError("طلب غير صالح")
    total = calculate_total(order)
    save_order(order, total)
```

</details>

---

## الفصل 25: الاختبار (Testing)

<details>
<summary>✅ 🟡 تمرين: اكتب اختبارات باستخدام parametrize لدالة is_prime</summary>
```python
import pytest

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))

@pytest.mark.parametrize(
    "number, expected",
    [(2, True), (4, False), (17, True), (1, False), (0, False)],
)
def test_is_prime(number: int, expected: bool) -> None:
    assert is_prime(number) == expected
```

</details>

<details>
<summary>✅ 🔴 تحدي: استخدم mock لاختبار دالة تعتمد على استدعاء API خارجي</summary>
```python
from unittest.mock import patch, MagicMock
import requests

def get_user_name(user_id: int) -> str:
    response = requests.get(f"https://api.example.com/users/{user_id}")
    response.raise_for_status()
    return response.json()["name"]

@patch("requests.get")
def test_get_user_name(mock_get: MagicMock) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"name": "أحمد"}
    mock_get.return_value = mock_response

    result = get_user_name(1)

    assert result == "أحمد"
    mock_get.assert_called_once_with("https://api.example.com/users/1")
```

</details>

---

## الفصل 26: من الكود إلى المنتج

<details>
<summary>✅ 🟢 تمرين: أنشئ ملف .gitignore مناسب لمشروع بايثون</summary>
```
.venv/
__pycache__/
*.pyc
.env
dist/
*.egg-info/
.pytest_cache/
.coverage
htmlcov/
.mypy_cache/
.ruff_cache/
```

</details>

<details>
<summary>✅ 🟡 تمرين: أنشئ مكتبة math_helpers كاملة وانشرها على TestPyPI</summary>
```python
# src/math_helpers/__init__.py
from math_helpers.core import is_prime, fibonacci

__all__ = ["is_prime", "fibonacci"]
__version__ = "0.1.0"

# src/math_helpers/core.py
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))

def fibonacci(n: int) -> list[int]:
    sequence = [0, 1]
    while len(sequence) < n:
        sequence.append(sequence[-1] + sequence[-2])
    return sequence[:n]
```

```bash
uv build
uv publish --publish-url https://test.pypi.org/legacy/ --token XXX
```

</details>

---

## خاتمة الملحق

هذا الملحق ليس بديلاً عن محاولتك الشخصية لحل التمارين — بل مرجعًا تعود إليه عند التعثر أو للمقارنة بعد الانتهاء من حلّك الخاص. أفضل طريقة للاستفادة منه: **حاول، تعثّر، فكّر، ثم قارن**. هذه الدورة بالذات هي ما يبني مهارة البرمجة الحقيقية، وليس قراءة الحلول مباشرة.
