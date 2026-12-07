# الملحق ج: جدول مرجعي سريع (Cheat Sheet) شامل

**في هذا الملحق**

- **** لماذا هذا الملحق؟
- **** أساسيات اللغة
- **** النصوص (Strings)
- **** هياكل البيانات
- **** التحكم بسير التنفيذ
- **** الدوال
- **** معالجة الأخطاء
- **** البرمجة الكائنية
- **** الدوال المتقدمة
- **** Type Hints مرجع سريع
- **** الملفات والبيانات
- **** البرمجة غير المتزامنة
- **** إدارة المشاريع (uv)
- **** FastAPI مرجع سريع
- **** pandas/NumPy مرجع سريع
- **** scikit-learn مرجع سريع
- **** click (CLI) مرجع سريع
- **** جودة الكود
- **** الاختبار (pytest)
- **** التحزيم والنشر
- **** جدول الدوال المدمجة (Built-in Functions) الأكثر استخدامًا
- **** خاتمة الملحق

---

## لماذا هذا الملحق؟

هذا الملحق هو **مرجعك اليومي** بعد إغلاق الكتاب. لا تحتاج لحفظ أي شيء هنا عن ظهر قلب — الهدف أن تعرف «أين أبحث» عندما تنسى صياغة معينة أثناء العمل على مشروع حقيقي. احتفظ بهذا الملحق مفتوحًا بجانبك دائمًا.

---

## أساسيات اللغة

### المتغيرات والأنواع

```python
# التعريف مع Type Hints
name: str = "محمد"
age: int = 30
price: float = 19.99
is_active: bool = True
data: None = None

# تحويل الأنواع
int("42")          # 42
float("3.14")      # 3.14
str(100)           # "100"
bool(0)            # False
list("abc")        # ['a', 'b', 'c']

# فحص النوع
type(x)             # النوع الفعلي
isinstance(x, int)  # فحص إن كان من نوع معيّن
```

### الأنواع الأساسية

| النوع | مثال | قابل للتعديل؟ |
|---|---|---|
| `int` | `42` | لا |
| `float` | `3.14` | لا |
| `str` | `"text"` | لا |
| `bool` | `True`/`False` | لا |
| `list` | `[1, 2, 3]` | نعم |
| `tuple` | `(1, 2, 3)` | لا |
| `dict` | `{"a": 1}` | نعم |
| `set` | `{1, 2, 3}` | نعم |
| `None` | `None` | — |

### عمليات حسابية ومقارنة

```python
+  -  *  /       # عمليات أساسية (/ تُنتج float دائمًا)
//              # قسمة صحيحة (floor division)
%               # باقي القسمة
**              # قوة (أس)

==  !=  <  >  <=  >=    # مقارنة
and  or  not             # منطقية
```

### F-strings

```python
name, age = "سارة", 25
f"{name} عمرها {age}"
f"{price:.2f}"           # تنسيق عشري بمنزلتين
f"{number:,}"            # فاصلة آلاف
f"{value:>10}"           # محاذاة يمين بعرض 10
f"{value=}"              # يطبع "value=10" (مفيد للتنقيح)
```

---

## النصوص (Strings)

```python
s = "Hello World"

s.upper()           # "HELLO WORLD"
s.lower()           # "hello world"
s.strip()           # إزالة المسافات من الطرفين
s.replace("a", "b") # استبدال
s.split(" ")        # تقسيم لقائمة
"-".join(["a","b"]) # دمج قائمة لنص
s.startswith("He")  # True
s.endswith("ld")    # True
s.find("World")     # 6 (أو -1 إن لم يوجد)
len(s)              # طول النص
s[0]                # أول حرف
s[-1]               # آخر حرف
s[0:5]              # تقطيع (Slicing)
s[::-1]             # عكس النص
```

---

## هياكل البيانات

### القوائم (Lists)

```python
lst = [1, 2, 3]

lst.append(4)        # إضافة في النهاية
lst.insert(0, 0)      # إضافة في موضع محدد
lst.remove(2)         # إزالة أول قيمة مطابقة
lst.pop()             # إزالة وإرجاع آخر عنصر
lst.pop(0)            # إزالة وإرجاع عنصر بموضع محدد
lst.sort()            # ترتيب في المكان
sorted(lst)           # ترتيب في نسخة جديدة
lst.reverse()         # عكس في المكان
len(lst)              # الطول
lst[1:3]              # تقطيع
2 in lst              # فحص الوجود

# List Comprehension
squares = [x**2 for x in range(10)]
evens = [x for x in range(20) if x % 2 == 0]
```

### القواميس (Dict)

```python
d = {"name": "علي", "age": 30}

d["name"]              # قراءة
d["city"] = "الرياض"   # إضافة/تعديل
d.get("key", default)  # قراءة آمنة بقيمة افتراضية
d.keys()                # المفاتيح
d.values()              # القيم
d.items()               # أزواج (مفتاح، قيمة)
del d["age"]            # حذف
"name" in d             # فحص وجود مفتاح

# Dict Comprehension
squares = {x: x**2 for x in range(5)}
```

### المجموعات (Set)

```python
s = {1, 2, 3}

s.add(4)
s.remove(2)
s1 | s2    # اتحاد
s1 & s2    # تقاطع
s1 - s2    # فرق
s1 ^ s2    # فرق متماثل
```

### الصفوف (Tuple)

```python
t = (1, 2, 3)
a, b, c = t          # فك التغليف (Unpacking)
```

---

## التحكم بسير التنفيذ

```python
# شرطية
if condition:
    ...
elif other_condition:
    ...
else:
    ...

# التعبير الشرطي (Ternary)
result = "نعم" if condition else "لا"

# حلقة for
for item in iterable:
    ...
for i in range(10):          # 0 → 9
for i, item in enumerate(lst):  # مع الفهرس
for a, b in zip(list1, list2):  # تكرار متوازٍ

# حلقة while
while condition:
    ...

# كلمات تحكم
break       # إيقاف الحلقة
continue    # تخطي الدورة الحالية
pass        # عدم فعل شيء (حجز مكان)
```

---

## الدوال

```python
def greet(name: str, greeting: str = "مرحبًا") -> str:
    """Docstring يشرح الدالة."""
    return f"{greeting}, {name}!"

# وسائط متغيرة
def total(*args: int) -> int:
    return sum(args)

def config(**kwargs: str) -> None:
    for key, value in kwargs.items():
        print(key, value)

# Lambda
square = lambda x: x ** 2

# Type Hints شائعة
def process(items: list[str]) -> dict[str, int]: ...
def maybe(value: int | None = None) -> bool: ...
```

---

## معالجة الأخطاء

```python
try:
    risky_operation()
except ValueError as e:
    print(f"خطأ: {e}")
except (TypeError, KeyError):
    print("أحد هذين الخطأين")
else:
    print("نُفِّذ بدون أخطاء")
finally:
    print("يُنفَّذ دائمًا")

raise ValueError("رسالة الخطأ")

class CustomError(Exception):
    pass
```

### الاستثناءات الشائعة

| الاستثناء | متى يحدث |
|---|---|
| `ValueError` | قيمة من النوع الصحيح لكن غير صالحة |
| `TypeError` | عملية غير مدعومة لنوع البيانات |
| `KeyError` | مفتاح غير موجود في قاموس |
| `IndexError` | فهرس خارج نطاق القائمة |
| `ZeroDivisionError` | قسمة على صفر |
| `FileNotFoundError` | ملف غير موجود |
| `AttributeError` | خاصية/تابع غير موجود في الكائن |

---

## البرمجة الكائنية

```python
class Animal:
    species_count = 0                 # خاصية صنف (Class Attribute)

    def __init__(self, name: str) -> None:
        self.name = name              # خاصية كائن (Instance Attribute)
        Animal.species_count += 1

    def speak(self) -> str:
        return f"{self.name} يصدر صوتًا"

    def __str__(self) -> str:
        return f"Animal({self.name})"

    def __repr__(self) -> str:
        return f"Animal(name={self.name!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Animal):
            return NotImplemented
        return self.name == other.name

class Dog(Animal):                    # الوراثة
    def speak(self) -> str:           # تجاوز (Override)
        return f"{self.name} ينبح!"

# Dataclass
from dataclasses import dataclass, field

@dataclass
class Point:
    x: float
    y: float
    tags: list[str] = field(default_factory=list)

# Property
class Circle:
    def __init__(self, radius: float) -> None:
        self._radius = radius

    @property
    def area(self) -> float:
        return 3.14159 * self._radius ** 2
```

### Magic Methods الشائعة

| التابع | يُستدعى عند |
|---|---|
| `__init__` | إنشاء الكائن |
| `__str__` | `print(obj)` / `str(obj)` |
| `__repr__` | التمثيل التقني (في Shell) |
| `__eq__` | $obj1 == obj2$ |
| `__lt__` | $obj1 < obj2$ |
| `__len__` | `len(obj)` |
| `__getitem__` | `obj[key]` |
| `__iter__` | استخدام الكائن في حلقة `for` |

---

## الدوال المتقدمة

```python
# Decorator
from functools import wraps

def my_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("قبل التنفيذ")
        result = func(*args, **kwargs)
        print("بعد التنفيذ")
        return result
    return wrapper

@my_decorator
def say_hello():
    print("مرحبًا")

# Generator
def count_up(n: int):
    for i in range(n):
        yield i

# Closure
def make_multiplier(factor: int):
    def multiply(x: int) -> int:
        return x * factor
    return multiply

double = make_multiplier(2)
```

---

## Type Hints مرجع سريع

```python
from typing import TypeVar, Generic
from collections.abc import Callable, Iterator, Iterable

x: int
x: str | None                    # Union (بايثون 3.10+)
x: list[int]
x: dict[str, int]
x: tuple[int, str]
x: tuple[int, ...]               # عدد غير محدد من نفس النوع
x: Callable[[int, int], int]     # دالة تأخذ int,int وتُعيد int
x: Iterator[int]

T = TypeVar("T")
class Box(Generic[T]):
    def __init__(self, item: T) -> None:
        self.item = item
```

---

## الملفات والبيانات

### قراءة/كتابة ملفات

```python
from pathlib import Path

p = Path("data.txt")
p.write_text("محتوى", encoding="utf-8")
content = p.read_text(encoding="utf-8")
p.exists()
p.is_file()
p.mkdir(parents=True, exist_ok=True)

with open("file.txt", "r", encoding="utf-8") as f:
    content = f.read()
```

### JSON

```python
import json

json.dumps(data, ensure_ascii=False, indent=2)   # كائن → نص JSON
json.loads(json_string)                          # نص JSON → كائن
Path("data.json").write_text(json.dumps(data))
```

### CSV

```python
import csv

with open("file.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(row)

with open("out.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["name", "age"])
    writer.writeheader()
    writer.writerow({"name": "علي", "age": 30})
```

---

## البرمجة غير المتزامنة

```python
import asyncio

async def fetch(url: str) -> str:
    await asyncio.sleep(1)
    return f"data from {url}"

async def main() -> None:
    result = await fetch("url")
    results = await asyncio.gather(fetch("a"), fetch("b"))

asyncio.run(main())
```

---

## إدارة المشاريع (uv)

```bash
uv init my_project              # مشروع جديد
uv init --lib my_lib            # مكتبة قابلة للنشر
uv add requests                 # إضافة تبعية
uv add --dev pytest             # تبعية تطوير فقط
uv remove requests              # إزالة تبعية
uv sync                         # مزامنة البيئة مع pyproject.toml
uv run main.py                  # تشغيل سكربت داخل البيئة
uv run pytest                   # تشغيل أمر داخل البيئة
uv build                        # بناء الحزمة (sdist + wheel)
uv publish                      # نشر على PyPI
uv python install 3.14          # تثبيت إصدار بايثون معين
```

### Git أساسيات

```bash
git init
git status
git add .
git commit -m "رسالة الالتزام"
git log --oneline
git branch new-feature
git checkout new-feature        # أو: git switch new-feature
git merge new-feature
git push origin main
git pull origin main
git clone <url>
```

---

## FastAPI مرجع سريع

```python
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

app = FastAPI()

class Item(BaseModel):
    name: str
    price: float

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = Query(None)) -> dict:
    return {"item_id": item_id, "q": q}

@app.post("/items")
def create_item(item: Item) -> Item:
    return item

@app.put("/items/{item_id}")
def update_item(item_id: int, item: Item) -> dict:
    return {"item_id": item_id, **item.model_dump()}

@app.delete("/items/{item_id}")
def delete_item(item_id: int) -> dict:
    if item_id not in db:
        raise HTTPException(status_code=404, detail="غير موجود")
    return {"message": "تم الحذف"}
```

```bash
uv run uvicorn main:app --reload    # تشغيل محلي
# التوثيق التفاعلي: http://localhost:8000/docs
```

---

## pandas/NumPy مرجع سريع

```python
import pandas as pd
import numpy as np

# NumPy
arr = np.array([1, 2, 3])
arr.mean(), arr.sum(), arr.std()

# pandas - القراءة
df = pd.read_csv("file.csv")
df.head()
df.info()
df.describe()

# الاختيار
df["column"]
df.loc[0, "column"]        # بالتسمية
df.iloc[0, 0]               # بالموضع
df[df["age"] > 18]          # فلترة

# المعالجة
df.dropna()
df.fillna(0)
df.groupby("category")["sales"].sum()
df.sort_values("price", ascending=False)
df.merge(other_df, on="id")
pd.pivot_table(df, values="sales", index="region", aggfunc="sum")
```

### matplotlib

```python
import matplotlib.pyplot as plt

plt.plot(x, y)
plt.bar(categories, values)
plt.scatter(x, y)
plt.hist(data, bins=20)
plt.title("العنوان")
plt.xlabel("x"); plt.ylabel("y")
plt.savefig("chart.png")
plt.show()
```

---

## scikit-learn مرجع سريع

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy_score(y_test, predictions)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
pipeline.fit(X_train, y_train)

import joblib
joblib.dump(model, "model.pkl")
model = joblib.load("model.pkl")
```

---

## click (CLI) مرجع سريع

```python
import click

@click.command()
@click.argument("name")
@click.option("--greeting", default="مرحبًا", help="نص الترحيب")
@click.option("--loud", is_flag=True, help="بأحرف كبيرة")
def hello(name: str, greeting: str, loud: bool) -> None:
    message = f"{greeting}, {name}!"
    click.echo(message.upper() if loud else message)

@click.group()
def cli(): ...

@cli.command()
def sub_command(): ...

if __name__ == "__main__":
    hello()
```

```toml
# pyproject.toml - لتحويل الأداة لأمر نظام
[project.scripts]
mytool = "package.cli:cli"
```

---

## جودة الكود

```bash
uv add --dev ruff black mypy
uv run ruff check .          # فحص الأخطاء الأسلوبية
uv run ruff check --fix .    # إصلاح تلقائي
uv run black .               # تنسيق تلقائي
uv run mypy src/             # فحص الأنواع
```

### مبادئ سريعة

| المبدأ | الفكرة |
|---|---|
| DRY | Don't Repeat Yourself — لا تكرر الكود |
| KISS | Keep It Simple, Stupid — ابقَ بسيطًا |
| YAGNI | You Aren't Gonna Need It — لا تُضف ميزات غير ضرورية الآن |
| SRP | مسؤولية واحدة لكل دالة/صنف |
| Guard Clauses | تحقّق من الشروط السلبية أولاً واخرج مبكرًا |

---

## الاختبار (pytest)

```python
import pytest

def test_simple():
    assert 1 + 1 == 2

def test_exception():
    with pytest.raises(ValueError):
        int("abc")

def test_float():
    assert 0.1 + 0.2 == pytest.approx(0.3)

@pytest.fixture
def sample_data():
    return {"name": "test"}

def test_with_fixture(sample_data):
    assert sample_data["name"] == "test"

@pytest.mark.parametrize("input,expected", [(1, 1), (2, 4), (3, 9)])
def test_square(input, expected):
    assert input ** 2 == expected
```

```bash
uv run pytest                              # تشغيل كل الاختبارات
uv run pytest -v                           # تفصيلي
uv run pytest tests/test_file.py           # ملف محدد
uv run pytest -k "test_name"               # حسب الاسم
uv run pytest --cov=src --cov-report=term-missing   # مع التغطية
```

### Mocking

```python
from unittest.mock import patch, MagicMock

@patch("module.requests.get")
def test_api_call(mock_get):
    mock_get.return_value.json.return_value = {"key": "value"}
    result = my_function()
    mock_get.assert_called_once()
```

---

## التحزيم والنشر

```bash
uv init --lib my_lib
uv build
uv publish --publish-url https://test.pypi.org/legacy/ --token XXX   # تجريبي
uv publish --token XXX                                                # حقيقي
```

```dockerfile
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY src/ ./src/
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t myapp:1.0 .
docker run -p 8000:8000 myapp:1.0
```

---

## جدول الدوال المدمجة (Built-in Functions) الأكثر استخدامًا

| الدالة | الاستخدام |
|---|---|
| `len()` | طول تسلسل |
| `range()` | توليد متتالية أرقام |
| `print()` | طباعة |
| `input()` | قراءة إدخال من المستخدم |
| `type()` | نوع الكائن |
| `isinstance()` | فحص النوع |
| `enumerate()` | تكرار مع فهرس |
| `zip()` | دمج تسلسلات متوازية |
| `sorted()` | ترتيب بنسخة جديدة |
| `map()` | تطبيق دالة على كل عنصر |
| `filter()` | تصفية عناصر حسب شرط |
| `sum()` / `max()` / `min()` | عمليات تجميعية |
| `all()` / `any()` | فحص منطقي جماعي |
| `open()` | فتح ملف |

---

## خاتمة الملحق

احتفظ بهذا الملحق كمرجع دائم. مع الوقت، ستلاحظ أنك تراجعه أقل فأقل — ليس لأنك نسيت بايثون، بل لأنها أصبحت جزءًا من طريقة تفكيرك.
