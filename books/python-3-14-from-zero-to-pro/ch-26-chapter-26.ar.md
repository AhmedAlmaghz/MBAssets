# الفصل السادس والعشرون: من الكود إلى المنتج (Packaging, Deployment، وخارطة الطريق)

**في هذا الفصل**

- **26.1** مقدمة: اللحظة التي ينتظرها كل مبرمج
- **26.2** من «سكربت» إلى «منتج»: الفرق الجوهري
- **26.3** تشريح `pyproject.toml` الكامل
- **26.4** كتابة الكود القابل للنشر
- **26.5** بناء الحزمة (Build)
- **26.6** النشر على PyPI (و TestPyPI أولاً)
- **26.7** ملفات لا غنى عنها في أي حزمة احترافية
- **26.8** لمحة عن Deployment: من جهازك إلى الإنترنت
- **26.9** متغيرات البيئة وإدارة الأسرار
- **26.10** مقدمة إلى Docker: «يعمل على جهازي» تصبح من الماضي
- **26.11** كتابة Dockerfile لتطبيق FastAPI
- **26.12** لمحة سريعة: أين تُشغّل الحاوية فعليًا؟
- **26.13** لمحة عن CI/CD: الأتمتة الكاملة
- **26.14** مشروع تطبيقي متكامل: من مكتبة محلية إلى منتج منشور بالكامل
- **26.15** تمارين
- **26.16** اختبر فهمك (Quiz)
- **26.17** ملخص الفصل (Cheat Sheet)
- **26.18** خاتمة: نهاية الكتاب... وبداية رحلتك الحقيقية

---

## 26.1 مقدمة: اللحظة التي ينتظرها كل مبرمج

تخيّل هذا المشهد: أمضيت أسابيع في بناء أداة رائعة — ربما مكتبة لتحليل النصوص العربية، أو واجهة API لإدارة المهام، أو أداة سطر أوامر لتنظيم الملفات. الكود يعمل بشكل ممتاز على جهازك. الاختبارات كلها خضراء. الكود نظيف ومنظم وفق كل ما تعلمته في الفصلين الماضيين.

ثم يسألك صديق: «رائع! كيف أستخدمها أنا؟»

وهنا تقف صامتًا. لأن الإجابة الصادقة هي: *«يجب أن تنسخ الكود، تثبّت نفس الإصدار من بايثون، تثبّت نفس المكتبات يدويًا، وتدعو ألا يتعارض شيء مع إعدادات جهازك.»* هذه ليست إجابة مُرضية لمنتج حقيقي.

الفجوة بين **«كود يعمل عندي»** و **«منتج يستخدمه الآخرون»** هي بالضبط ما سنردمه في هذا الفصل الأخير. سنتعلم:

1. كيف نُحوّل مجلد الكود إلى **حزمة (Package)** رسمية يمكن تثبيتها بأمر واحد (`pip install` أو `uv add`)، وكيف ننشرها على **PyPI** (المتجر الرسمي لحزم بايثون).
2. لمحة عملية عن **Deployment**: كيف نأخذ تطبيق ويب ونُشغّله على خادم حقيقي يصل إليه أي شخص عبر الإنترنت، باستخدام **Docker** — المعيار العالمي لتعبئة التطبيقات.
3. وأخيرًا، **خارطة طريق** تُجيب على السؤال الذي سيدور في ذهنك بعد إغلاق هذا الكتاب: *«تعلّمتُ كل هذا... والآن ماذا؟»*

هذا الفصل مختلف قليلًا عن سابقيه؛ فهو لا يُعلّمك «لغة» بقدر ما يُعلّمك «طريق الخروج إلى العالم الحقيقي». لنبدأ.

---

## 26.2 من «سكربت» إلى «منتج»: الفرق الجوهري

حتى الآن، كل أكوادنا كانت تعمل بصيغة: افتح VS Code، شغّل `python main.py` أو `uv run main.py`، وشاهد النتيجة. هذا ممتاز للتعلم، لكنه غير كافٍ لثلاثة أسباب:

| المشكلة | الشرح |
|---|---|
| **قابلية التوزيع** | لا يمكنك إرسال مجلد المشروع لصديق ويتوقع أن يعمل فورًا؛ قد يفتقد مكتبات أو يملك إصدار بايثون مختلف |
| **قابلية إعادة الاستخدام** | إذا أردت استخدام دالة من مشروعك في مشروع آخر، يجب نسخ الكود يدويًا — لا توجد طريقة لـ«استيرادها» كمكتبة |
| **الوصول عبر الإنترنت** | تطبيقات الويب (مثل FastAPI من الفصل 19) تحتاج لتعمل على خادم متاح 24 ساعة، وليس فقط على جهازك المحلي |

الحل لهذه المشاكل الثلاث هو بالترتيب: **Packaging** (للمشكلتين الأولى والثانية)، و **Deployment** (للمشكلة الثالثة).

> 💡 **نصيحة الخبير:** لا تحتاج كل مشروع للتحزيم أو النشر. إذا كان المشروع سكربتًا شخصيًا بسيطًا تستخدمه أنت فقط، فلا داعي للتعقيد. التحزيم والنشر يستحقان الجهد عندما يكون هدفك مشاركة عملك مع الآخرين — سواء كانوا مستخدمين أو مطورين آخرين.

---

## 26.3 تشريح `pyproject.toml` الكامل

تعرّفنا على `pyproject.toml` بشكل سريع في الفصل 18 كملف تُنشئه أداة `uv` تلقائيًا. الآن حان وقت فهمه بعمق، لأنه **جواز سفر** مشروعك إلى العالم الخارجي.

لنفترض أننا بدأنا مشروع مكتبة جديدة:
```bash
uv init --lib textkit
cd textkit
```

> 🔄 **مقارنة: `--lib` مقابل الافتراضي**
> في الفصل 18 استخدمنا `uv init` العادي لإنشاء تطبيق (Application). أما `uv init --lib` فيُنشئ هيكلية **مكتبة (Library)** جاهزة للنشر، بفارق جوهري: الكود يوضع مباشرة تحت `src/textkit/` مع ملف `__init__.py` يُصدّر الدوال العامة، وهذا هو الشكل القياسي لأي حزمة تُنشر على PyPI.

الهيكل الناتج:
```
textkit/
├── pyproject.toml
├── README.md
├── src/
│   └── textkit/
│       ├── __init__.py
│       └── py.typed
└── tests/
```

> 💡 **ما هو `py.typed`؟** ملف فارغ تمامًا، لكنه علامة رسمية (PEP 561) تُخبر أدوات مثل `mypy` و Pylance أن حزمتك تحتوي Type Hints يمكن الوثوق بها عند استيرادها في مشروع آخر. أي مكتبة احترافية حديثة يجب أن تتضمنه.

الآن لنفتح `pyproject.toml` ونفهم كل قسم فيه:
```toml
[project]
name = "textkit"
version = "0.1.0"
description = "مجموعة أدوات بسيطة لمعالجة النصوص العربية والإنجليزية"
readme = "README.md"
requires-python = ">=3.12"
license = { text = "MIT" }
authors = [
    { name = "اسمك هنا", email = "you@example.com" }
]
keywords = ["text", "nlp", "arabic", "utilities"]
classifiers = [
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.12",
    "License :: OSI Approved :: MIT License",
    "Operating System :: OS Independent",
    "Intended Audience :: Developers",
]
dependencies = []

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "ruff>=0.5",
    "black>=24.0",
    "mypy>=1.10",
]

[project.urls]
Homepage = "https://github.com/username/textkit"
Repository = "https://github.com/username/textkit"
Issues = "https://github.com/username/textkit/issues"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

لنُفكك كل جزء:

| القسم | الغرض |
|---|---|
| `[project]` | البيانات الوصفية الأساسية: الاسم، الإصدار، الوصف، المؤلف |
| `requires-python` | أقل إصدار بايثون متوافق — pip سيرفض التثبيت على إصدار أقدم |
| `classifiers` | وسوم معيارية يستخدمها PyPI للفهرسة والبحث (القائمة الكاملة في [pypi.org/classifiers](https://pypi.org/classifiers)) |
| `dependencies` | المكتبات المطلوبة *لتشغيل* الحزمة (فارغة هنا لأن مكتبتنا بسيطة) |
| `[project.optional-dependencies]` | مجموعات تبعيات اختيارية، مثل `dev` للتطوير فقط |
| `[project.urls]` | روابط تظهر في صفحة الحزمة على PyPI |
| `[build-system]` | يُحدد الأداة المسؤولة عن *بناء* الحزمة (هنا: `hatchling`، وهي الافتراضية مع uv) |

> ⚠️ **خطأ شائع: نسيان رفع رقم الإصدار**
> إذا حاولت النشر على PyPI برقم إصدار سبق استخدامه (مثل `0.1.0` مرتين)، سيُرفض الطلب فورًا — PyPI **لا يسمح** بالكتابة فوق إصدار منشور سابقًا، حتى لو حذفته. هذا إجراء أمان مقصود لحماية من يعتمدون على حزمتك. الحل: اتبع **الترقيم الدلالي (Semantic Versioning)** دائمًا.

### الترقيم الدلالي (Semantic Versioning)

الصيغة القياسية هي `MAJOR.MINOR.PATCH` (مثل `2.4.1`):

| الجزء | يتغيّر متى؟ | مثال |
|---|---|---|
| **MAJOR** | تغييرات جذرية تكسر التوافق مع الإصدارات السابقة | $1.0.0 \to 2.0.0$ |
| **MINOR** | إضافة ميزة جديدة متوافقة مع القديم | $1.2.0 \to 1.3.0$ |
| **PATCH** | إصلاح خطأ (Bug Fix) دون تغيير السلوك المتوقع | $1.2.3 \to 1.2.4$ |

> 💡 **نصيحة الخبير:** قبل الوصول إلى `1.0.0`، تُعتبر الحزمة في طور «عدم استقرار الواجهة» بشكل ضمني — استخدم `0.x.y` للإشارة إلى أن الواجهة ما تزال قابلة للتغيير الكبير. أغلب المكتبات الشهيرة (بما فيها FastAPI لسنوات طويلة) بقيت تحت `0.x` حتى اكتمل نضجها.

---

## 26.4 كتابة الكود القابل للنشر

لنملأ مكتبتنا `textkit` بمحتوى حقيقي. في `src/textkit/formatters.py`:
```python
"""أدوات معالجة وتنسيق النصوص."""

import re

def slugify(text: str) -> str:
    """
    يحوّل نصًا إلى صيغة "slug" مناسبة للروابط.

    >>> slugify("Hello World!")
    'hello-world'
    >>> slugify("  Python 3.14  Guide  ")
    'python-3-14-guide'
    """
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    return text.strip("-")

def truncate(text: str, max_length: int, suffix: str = "...") -> str:
    """
    يختصر نصًا طويلاً ويضيف لاحقة إن تجاوز الطول المحدد.

    >>> truncate("Python is amazing", 10)
    'Python is...'
    """
    if len(text) <= max_length:
        return text
    return text[:max_length].rstrip() + suffix

def word_count(text: str) -> int:
    """يُحصي عدد الكلمات في نص."""
    return len(text.split())

def is_palindrome(text: str) -> bool:
    """
    يتحقق إن كان النص متناظرًا (يُقرأ نفسه عكسيًا).

    >>> is_palindrome("Was it a car or a cat I saw")
    True
    """
    cleaned = re.sub(r"[^\w]", "", text.lower())
    return cleaned == cleaned[::-1]
```

لاحظ استخدام الأمثلة بصيغة **Doctest** (الأسطر التي تبدأ بـ `>>>` داخل الـ docstring). هذه ليست مجرد توثيق — يمكن تشغيلها فعليًا كاختبارات عبر `python -m doctest`، وهي أداة توثيق قوية نادرًا ما يستغلها المبتدئون.

الآن في `src/textkit/__init__.py`، نُصدّر الدوال العامة بوضوح:
```python
"""textkit: مجموعة أدوات بسيطة لمعالجة النصوص."""

from textkit.formatters import is_palindrome, slugify, truncate, word_count

__version__ = "0.1.0"

__all__ = [
    "slugify",
    "truncate",
    "word_count",
    "is_palindrome",
]
```

> 💡 **نصيحة الخبير: لماذا `__all__`؟** هذه القائمة تُحدد بوضوح ما الذي يُعتبر «واجهة عامة» للمكتبة عند كتابة `from textkit import *`. أكثر أهمية من ذلك: محررات الأكواد (مثل Pylance) تستخدمها لاقتراح الأسماء الصحيحة للمستخدم، مما يجعل تجربة استخدام مكتبتك أكثر احترافية.

> 🔄 **مقارنة: `__version__` داخل الكود مقابل `pyproject.toml`**
> لاحظ أننا كتبنا رقم الإصدار في مكانين (`pyproject.toml` و `__init__.py`). هذا تكرار قد يُسبب تضاربًا إن نسيت تحديث أحدهما. الحل الاحترافي: استخدام أدوات مثل `hatch-vcs` التي تستنتج الإصدار تلقائيًا من Git tags، أو ببساطة الاكتفاء بمصدر واحد والقراءة منه ديناميكيًا عبر `importlib.metadata.version("textkit")`. للمشاريع الصغيرة، التكرار اليدوي مقبول طالما تتذكره في كل إصدار.

الآن نكتب اختبارات (كما تعلمنا في الفصل 25) في `tests/test_formatters.py`:
```python
import pytest

from textkit import is_palindrome, slugify, truncate, word_count

class TestSlugify:
    def test_simple_sentence(self) -> None:
        assert slugify("Hello World!") == "hello-world"

    def test_multiple_spaces(self) -> None:
        assert slugify("  Python   Guide  ") == "python-guide"

    def test_already_slug(self) -> None:
        assert slugify("already-a-slug") == "already-a-slug"

class TestTruncate:
    @pytest.mark.parametrize(
        "text, max_length, expected",
        [
            ("Python", 10, "Python"),
            ("Python is amazing", 10, "Python is..."),
            ("", 5, ""),
        ],
    )
    def test_truncate_cases(
        self, text: str, max_length: int, expected: str
    ) -> None:
        assert truncate(text, max_length) == expected

def test_word_count() -> None:
    assert word_count("Python is fun") == 3

def test_is_palindrome() -> None:
    assert is_palindrome("A man a plan a canal Panama") is True
    assert is_palindrome("Hello") is False
```

نُشغّل الاختبارات ونتأكد من النجاح قبل أي خطوة أخرى:
```bash
uv run pytest --cov=src --cov-report=term-missing
```

> ⚠️ **تحذير: لا تنشر حزمة بدون اختبارات**
> النشر على PyPI يعني أن **أي شخص في العالم** قد يعتمد على حزمتك في مشروعه. حزمة بدون اختبارات هي قنبلة موقوتة — أي تعديل بسيط لاحقًا قد يكسر شيئًا لم تنتبه له. اجعل تشغيل الاختبارات خطوة إلزامية قبل كل نشر جديد (وسنرى لاحقًا كيف نُؤتمت هذا عبر CI/CD).

---

## 26.5 بناء الحزمة (Build)

«البناء» يعني تحويل كود المصدر إلى صيغتين موزّعتين قياسيًا:

| الصيغة | الامتداد | الوصف |
|---|---|---|
| **Source Distribution (sdist)** | `.tar.gz` | أرشيف يحتوي الكود المصدري كاملاً، يحتاج بناءً محليًا عند التثبيت |
| **Wheel** | `.whl` | صيغة «جاهزة للتثبيت» مُجمّعة مسبقًا — أسرع في التثبيت، وهي المفضّلة اليوم |

مع `uv`، البناء أمر واحد:
```bash
uv build
```

الناتج يظهر في مجلد `dist/`:
```
dist/
├── textkit-0.1.0-py3-none-any.whl
└── textkit-0.1.0.tar.gz
```

> 💡 **نصيحة الخبير:** يمكنك تثبيت الحزمة محليًا من ملف الـ wheel مباشرة للتأكد من أنها تعمل قبل نشرها للعالم:
> ```bash
> uv pip install dist/textkit-0.1.0-py3-none-any.whl
> ```
> جرّب هذا دائمًا في بيئة افتراضية نظيفة (مشروع فارغ جديد) — فقد تنسى إضافة تبعية في `pyproject.toml` وتعمل الحزمة «بالصدفة» على جهازك لأنها مثبّتة أصلاً لغرض آخر.

---

## 26.6 النشر على PyPI (و TestPyPI أولاً)

**PyPI** (Python Package Index، يُنطق «باي-بي-آي») هو المستودع الرسمي الذي يسحب منه `pip` و `uv` كل الحزم. عندما تكتب `uv add requests`، فإن `requests` تُسحب من PyPI.

> ⚠️ **تحذير حاسم: استخدم TestPyPI أولاً دائمًا**
> PyPI الحقيقي لا يسمح بحذف أو إعادة استخدام أرقام الإصدارات. قبل نشر أي شيء حقيقي، تدرّب على **TestPyPI** — نسخة طبق الأصل مخصصة للتجربة والتعلم، متاحة على [test.pypi.org](https://test.pypi.org).

### الخطوات العملية

**1. إنشاء حساب** على [pypi.org](https://pypi.org) و [test.pypi.org](https://test.pypi.org) (حسابان منفصلان).

**2. إنشاء API Token** من إعدادات الحساب (Account Settings → API tokens) بدلاً من استخدام كلمة المرور مباشرة — هذه هي الطريقة الآمنة المعتمدة اليوم.

**3. النشر على TestPyPI للتجربة:**
```bash
uv publish --publish-url https://test.pypi.org/legacy/ --token pypi-xxxxxxxx
```

**4. التحقق من التثبيت من TestPyPI:**
```bash
uv pip install --index-url https://test.pypi.org/simple/ textkit
```

**5. عند الرضا التام، النشر الحقيقي على PyPI:**
```bash
uv publish --token pypi-xxxxxxxx
```

وبعدها، أي شخص في العالم يمكنه كتابة:
```bash
uv add textkit
# أو
pip install textkit
```

وستُصبح مكتبتك جزءًا من النظام البيئي العالمي لبايثون! 🎉

> 💡 **نصيحة الخبير: لا تضع الـ Token في الكود مباشرة**
> لا تكتب التوكن في أمر الطرفية بشكل دائم (قد يُحفظ في سجل الأوامر `history`). الممارسة الأفضل هي تخزينه كمتغير بيئة:
> ```bash
> export UV_PUBLISH_TOKEN="pypi-xxxxxxxx"
> uv publish
> ```
> أو — الأفضل من ذلك كله — تفويض النشر لـ GitHub Actions (سنراه في القسم 26.9) بحيث لا يلمس التوكن جهازك الشخصي إطلاقًا.

> 🔄 **مقارنة: `uv publish` مقابل `twine`**
> قبل ظهور `uv`، كانت الأداة القياسية للنشر هي `twine` (`pip install twine` ثم `twine upload dist/*`). ما تزال تعمل وتُستخدم في مشاريع كثيرة قديمة، لكن `uv publish` تدمج البناء والنشر في تجربة واحدة أبسط ومتوافقة مع فلسفة أدوات uv الموحّدة.

---

## 26.7 ملفات لا غنى عنها في أي حزمة احترافية

| الملف | الغرض |
|---|---|
| `README.md` | أول شيء يراه الزائر على PyPI أو GitHub — يجب أن يشرح: ما هي المكتبة، كيف تُثبَّت، مثال استخدام سريع |
| `LICENSE` | رخصة الاستخدام القانونية. بدونها، من الناحية القانونية لا يحق لأحد استخدام كودك رسميًا! |
| `CHANGELOG.md` | سجل بالتغييرات في كل إصدار، يساعد المستخدمين على فهم ما تغيّر عند الترقية |
| `.gitignore` | يمنع رفع ملفات غير مرغوبة لـ Git (`__pycache__`, `.venv`, `dist/`, إلخ) |

### مثال `LICENSE` (رخصة MIT، الأكثر شيوعًا للمشاريع مفتوحة المصدر)

```
MIT License

Copyright (c) 2025 اسمك هنا

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software...
```

> 💡 **نصيحة الخبير:** لا تحتاج لكتابة نص الرخصة يدويًا — موقع [choosealicense.com](https://choosealicense.com) يساعدك على اختيار الرخصة المناسبة ويوفر النص الكامل جاهزًا للنسخ. MIT هي الأكثر تساهلاً وشيوعًا؛ Apache 2.0 تضيف حماية من براءات الاختراع؛ GPL تفرض أن أي مشروع يستخدم كودك يجب أن يبقى مفتوح المصدر أيضًا.

### مثال `README.md` مختصر وفعّال

```markdown
# textkit

مجموعة أدوات بسيطة وسريعة لمعالجة النصوص بلغة بايثون.

## التثبيت

```bash
pip install textkit
```

## الاستخدام السريع

```python
from textkit import slugify, truncate

slugify("Hello World!")       # "hello-world"
truncate("نص طويل جداً", 5)   # "نص طو..."
```

## الترخيص

MIT
```

---

## 26.8 لمحة عن Deployment: من جهازك إلى الإنترنت

حزمة بايثون (مثل `textkit`) تُستخدم عبر الاستيراد. لكن تطبيقًا مثل واجهة API التي بنيناها بـ FastAPI في الفصل 19 يحتاج إلى شيء مختلف تمامًا: أن يبقى **يعمل باستمرار** على خادم يمكن لأي متصفح أو تطبيق الوصول إليه عبر الإنترنت، 24 ساعة في اليوم. هذا هو **Deployment** (النشر التشغيلي).

### لماذا لا يكفي تشغيل `uvicorn main:app` على جهازك؟

| المشكلة | الشرح |
|---|---|
| جهازك ليس متاحًا دائمًا | إذا أغلقت الحاسوب أو انقطع الإنترنت، يتوقف التطبيق |
| لا يملك عنوان IP عام ثابت | لا يمكن لأحد خارج شبكتك المحلية الوصول إليه |
| بيئة غير متطابقة | «يعمل عندي» لا يعني أنه سيعمل على خادم بإصدار بايثون أو نظام تشغيل مختلف |

الحل القياسي لمشكلة «البيئة غير المتطابقة» اليوم هو **Docker**.

---

## 26.9 متغيرات البيئة وإدارة الأسرار

قبل الحديث عن Docker، يجب فهم مبدأ أساسي في أي تطبيق حقيقي: **لا تضع المعلومات الحساسة (كلمات المرور، مفاتيح API، روابط قواعد البيانات) داخل الكود مباشرة.**
```python
# ❌ خطأ فادح وشائع جدًا
DATABASE_URL = "postgresql://admin:my_secret_password@db.example.com/prod"
```

> ⚠️ **تحذير أمني خطير:** إذا رفعت هذا الكود على GitHub (حتى في مستودع خاص)، فإن كلمة المرور أصبحت جزءًا من سجل Git إلى الأبد — حتى لو حذفتها لاحقًا، تبقى في التاريخ (history) ويمكن لأي شخص الوصول إليها. حوادث تسريب مفاتيح AWS وقواعد بيانات بهذه الطريقة تحدث يوميًا في العالم الحقيقي وتُكلّف شركات ملايين الدولارات.

### الحل: متغيرات البيئة (Environment Variables)

نضع القيم الحساسة في ملف `.env` (لا يُرفع أبدًا على Git):
```bash
# .env
DATABASE_URL=postgresql://admin:my_secret_password@db.example.com/prod
SECRET_KEY=a1b2c3d4e5f6
DEBUG=False
```

ونضيفه فورًا إلى `.gitignore`:
```
# .gitignore
.env
__pycache__/
.venv/
dist/
*.egg-info/
```

نقرأ القيم في الكود عبر مكتبة `python-dotenv`:
```bash
uv add python-dotenv
```

```python
from dotenv import load_dotenv
import os

load_dotenv()  # يقرأ ملف .env ويضع قيمه في متغيرات البيئة

database_url = os.environ["DATABASE_URL"]
secret_key = os.environ.get("SECRET_KEY", "default-fallback-key")
```

> 💡 **نصيحة الخبير:** في مشاريع FastAPI الحديثة، يُفضّل استخدام `pydantic-settings` بدلاً من `os.environ` المباشر — فهي توفر Type Hints وتحقّقًا تلقائيًا من القيم:
> ```python
> from pydantic_settings import BaseSettings
>
> class Settings(BaseSettings):
>     database_url: str
>     secret_key: str
>     debug: bool = False
>
>     class Config:
>         env_file = ".env"
>
> settings = Settings()
> ```

> ⚠️ **خطأ شائع:** رفع ملف `.env` عن طريق الخطأ لأنك أضفته لـ `.gitignore` *بعد* أن كان قد تمّت إضافته مسبقًا لـ Git. تحقّق دائمًا بالأمر `git status` قبل أول `commit`، وإن حدث الخطأ، استخدم `git rm --cached .env` فورًا ثم غيّر كل المفاتيح المسرّبة فورًا (لا يكفي حذفها من الكود).

---

## 26.10 مقدمة إلى Docker: «يعمل على جهازي» تصبح من الماضي

### المشكلة التي يحلّها Docker

عبارة «يعمل عندي لكن لا يعمل على الخادم» هي من أشهر جمل الإحباط في تاريخ البرمجة. السبب: فروقات دقيقة بين البيئات — إصدار بايثون مختلف، مكتبة نظام مفقودة، متغير بيئة منسي.

**Docker** يحل هذا بفكرة بسيطة وعبقرية: بدلاً من نشر الكود فقط، ننشر **حاوية (Container)** تحتوي كل شيء يحتاجه التطبيق ليعمل — نظام التشغيل المصغّر، بايثون بالإصدار الصحيح، كل المكتبات، والكود نفسه — كوحدة واحدة متكاملة تعمل **بنفس الطريقة تمامًا** على أي جهاز: حاسوبك، خادم الشركة، أو سحابة Amazon.

> 🔄 **مقارنة: الحاويات (Containers) مقابل الآلات الافتراضية (Virtual Machines)**

| المعيار | Virtual Machine | Docker Container |
|---|---|---|
| تحتوي نظام تشغيل كامل؟ | نعم (ثقيلة، جيجابايتات) | لا، تشارك نواة النظام المضيف (خفيفة، ميجابايتات) |
| وقت الإقلاع | دقائق | ثوانٍ |
| الاستخدام الشائع | عزل كامل بين أنظمة مختلفة | تعبئة تطبيق واحد ببيئته الدقيقة |

### المفاهيم الأساسية

| المصطلح | الشرح |
|---|---|
| **Image (صورة)** | «القالب» الثابت الذي يحتوي كل ما يحتاجه التطبيق (كتوصيف وصفة طبخ) |
| **Container (حاوية)** | نسخة «حيّة» قيد التشغيل من الصورة (كالطبق المطبوخ فعليًا من الوصفة) |
| **Dockerfile** | ملف نصي يصف خطوة بخطوة كيف تُبنى الصورة |
| **Docker Hub** | مستودع عام لمشاركة الصور الجاهزة (مثل PyPI لكن للحاويات) |

### تثبيت Docker

نزّل **Docker Desktop** من [docker.com](https://www.docker.com/products/docker-desktop) (متوفر لـ Windows وMac وLinux). بعد التثبيت، تحقّق بالأمر:
```bash
docker --version
```

---

## 26.11 كتابة Dockerfile لتطبيق FastAPI

لنُعد استخدام مشروع «API إدارة المهام» من الفصل 19 ونُحوّله إلى حاوية جاهزة للنشر.

هيكل المشروع (مُبسّط للتذكير):
```
task_api/
├── pyproject.toml
├── src/
│   └── task_api/
│       └── main.py
├── Dockerfile
└── .dockerignore
```

```dockerfile
# Dockerfile

# 1. الصورة الأساسية: بايثون 3.14 بنسخة خفيفة (slim)
FROM python:3.14-slim

# 2. تثبيت uv داخل الحاوية
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# 3. تحديد مجلد العمل داخل الحاوية
WORKDIR /app

# 4. نسخ ملفات التبعيات أولاً (لتحسين الـ caching)
COPY pyproject.toml uv.lock ./

# 5. تثبيت التبعيات (بدون تثبيت المشروع نفسه بعد)
RUN uv sync --frozen --no-install-project --no-dev

# 6. نسخ باقي كود المشروع
COPY src/ ./src/

# 7. تثبيت المشروع نفسه الآن
RUN uv sync --frozen --no-dev

# 8. فتح المنفذ الذي سيستمع عليه التطبيق
EXPOSE 8000

# 9. أمر التشغيل الافتراضي عند بدء الحاوية
CMD ["uv", "run", "uvicorn", "task_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

> 💡 **نصيحة الخبير: لماذا ننسخ `pyproject.toml` قبل `src/`؟**
> هذا ترتيب مقصود وليس عشوائيًا! Docker يبني الصور طبقة (Layer) فوق طبقة، ويُعيد استخدام الطبقات غير المتغيّرة من عمليات بناء سابقة (caching). إذا غيّرت سطرًا واحدًا في كود `main.py` فقط، لن تُعاد تثبيت كل التبعيات من الصفر طالما لم يتغيّر `pyproject.toml` — هذا يوفّر دقائق ثمينة في كل عملية بناء.

نُنشئ أيضًا `.dockerignore` (تمامًا كمفهوم `.gitignore`، لكن لمنع نسخ ملفات غير ضرورية داخل الصورة):
```
# .dockerignore
.venv/
__pycache__/
*.pyc
.git/
.env
tests/
dist/
```

### بناء وتشغيل الحاوية

```bash
# بناء الصورة وإعطاؤها اسمًا (tag)
docker build -t task-api:1.0 .

# تشغيل حاوية من الصورة، وربط المنفذ 8000 بجهازك
docker run -p 8000:8000 task-api:1.0
```

الآن يمكنك زيارة `http://localhost:8000/docs` وستجد توثيق FastAPI التفاعلي يعمل — لكن هذه المرة من داخل حاوية Docker معزولة تمامًا عن بقية نظامك!

> ⚠️ **خطأ شائع: نسيان `--host 0.0.0.0`**
> إذا شغّلت uvicorn بالإعداد الافتراضي `--host 127.0.0.1` داخل الحاوية، فلن تستطيع الوصول إليه من خارجها إطلاقًا، لأن `127.0.0.1` تعني «استمع فقط من داخل هذا الجهاز نفسه» — والحاوية تعتبر «جهازًا» منفصلاً عن حاسوبك. يجب استخدام `0.0.0.0` للاستماع على كل الواجهات المتاحة.

---

## 26.12 لمحة سريعة: أين تُشغّل الحاوية فعليًا؟

بعد أن أصبح تطبيقك «حاويًا»، يمكنك تشغيله على أي خدمة سحابية تدعم Docker. من أبسط الخيارات للمبتدئين (توفر خططًا مجانية أو رخيصة للمشاريع الصغيرة):

| المنصة | الميزة الأبرز |
|---|---|
| **Render** | بسيطة جدًا، تربط مستودع GitHub مباشرة وتنشر تلقائيًا |
| **Railway** | واجهة سهلة، دعم ممتاز لقواعد البيانات المرفقة |
| **Fly.io** | قريبة من المستخدم جغرافيًا (CDN عالمي)، سطر أوامر قوي |
| **AWS / Google Cloud / Azure** | أقوى وأكثر مرونة، لكنها أكثر تعقيدًا، مناسبة للمشاريع الكبيرة والشركات |

الخطوات العامة (تختلف التفاصيل بين منصة وأخرى) تكون عادة:
1. ربط حساب GitHub بالمنصة
2. اختيار المستودع الذي يحتوي الـ `Dockerfile`
3. ضبط متغيرات البيئة (من قسم 26.8) عبر لوحة تحكم المنصة (لا تُكتب في الكود أبدًا)
4. الضغط على "Deploy" ومراقبة السجلات (Logs)

> 💡 **نصيحة الخبير:** لا تحتاج لإتقان كل هذه المنصات. اختر واحدة (ننصح بـ Render للمبتدئين لبساطتها) وتعمّق فيها عبر مشروع تجريبي صغير حقيقي — ستتعلم المفاهيم العامة (متغيرات البيئة، السجلات، إعادة النشر التلقائي) التي تنتقل بسهولة لأي منصة أخرى لاحقًا.

---

## 26.13 لمحة عن CI/CD: الأتمتة الكاملة

**CI/CD** (Continuous Integration / Continuous Deployment) تعني: عند كل `git push`، تُنفَّذ تلقائيًا سلسلة من الخطوات — تشغيل الاختبارات، فحص جودة الكود، وربما حتى النشر المباشر — دون تدخل يدوي.

أشهر أداة مجانية ومدمجة مع GitHub هي **GitHub Actions**. نُنشئ ملف `.github/workflows/ci.yml`:
```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - name: سحب الكود
        uses: actions/checkout@v4

      - name: تثبيت uv
        uses: astral-sh/setup-uv@v3

      - name: تثبيت بايثون 3.14
        run: uv python install 3.14

      - name: تثبيت التبعيات
        run: uv sync --all-extras --dev

      - name: فحص التنسيق بـ ruff
        run: uv run ruff check .

      - name: تشغيل الاختبارات مع التغطية
        run: uv run pytest --cov=src --cov-report=term-missing
```

من الآن فصاعدًا، كل مرة تدفع كودًا (`git push`) إلى GitHub، سيُشغّل هذا الملف تلقائيًا: يُثبّت بايثون والتبعيات، يفحص جودة الكود، ويُشغّل كل الاختبارات. إذا فشل أي شيء، سترى علامة ❌ حمراء على الـ commit مباشرة في GitHub، قبل أن يصل الخطأ لأي مستخدم حقيقي.

> 💡 **نصيحة الخبير:** هذه هي بالضبط الممارسة التي تفصل «الهواة» عن «المحترفين» في عالم تطوير البرمجيات. الشركات الكبرى (Google, Microsoft, Meta) تعتمد بالكامل على خطوط أنابيب CI/CD مشابهة، لكن بتعقيد أكبر بكثير. إتقان هذا المفهوم مبكرًا يضعك في مسار احترافي حقيقي.

---

## 26.14 مشروع تطبيقي متكامل: من مكتبة محلية إلى منتج منشور بالكامل

**الهدف:** أخذ مشروع بسيط عبر رحلته الكاملة: كتابة → اختبار → تحزيم → نشر تجريبي → حوسلة (Docker) → أتمتة (CI).

**المتطلبات:**
1. مكتبة `textkit` (من هذا الفصل) مع بنية كاملة جاهزة للنشر على TestPyPI.
2. تطبيق ويب بسيط بـ FastAPI يستخدم `textkit` كواجهة API (`/slugify`, `/truncate`).
3. `Dockerfile` لحوسلة التطبيق.
4. ملف GitHub Actions لتشغيل الاختبارات تلقائيًا.

### الهيكل النهائي الكامل

```
textkit-project/
├── textkit/                      # المكتبة القابلة للنشر
│   ├── pyproject.toml
│   ├── README.md
│   ├── LICENSE
│   ├── src/
│   │   └── textkit/
│   │       ├── __init__.py
│   │       ├── formatters.py
│   │       └── py.typed
│   └── tests/
│       └── test_formatters.py
│
└── textkit_api/                  # تطبيق الويب الذي يستهلك المكتبة
    ├── pyproject.toml
    ├── Dockerfile
    ├── .dockerignore
    ├── .github/
    │   └── workflows/
    │       └── ci.yml
    ├── src/
    │   └── textkit_api/
    │       └── main.py
    └── tests/
        └── test_main.py
```

<details>
<summary>✅ الحل النموذجي الكامل</summary>

**`textkit/pyproject.toml`** (مكتمل كما شرحناه في القسم 26.2، مع الإضافة):
```toml
[project]
name = "textkit"
version = "0.1.0"
description = "مجموعة أدوات بسيطة لمعالجة النصوص"
readme = "README.md"
requires-python = ">=3.12"
license = { text = "MIT" }
authors = [{ name = "اسمك هنا", email = "you@example.com" }]
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov>=5.0", "ruff>=0.5"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

**`textkit/src/textkit/formatters.py`** و **`__init__.py`**: كما وردا كاملين في القسمين 26.3 أعلاه.

**`textkit/tests/test_formatters.py`**: كما ورد كاملاً في القسم 26.3.

---

**`textkit_api/pyproject.toml`**:
```toml
[project]
name = "textkit-api"
version = "0.1.0"
description = "واجهة ويب لمكتبة textkit"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "textkit @ file://../textkit",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "httpx>=0.27", "ruff>=0.5"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

> ملاحظة: `textkit @ file://../textkit` تُثبّت المكتبة المحلية مباشرة من مجلدها أثناء التطوير. عند النشر الحقيقي، تُستبدل هذا السطر بـ `"textkit>=0.1.0"` بعد نشر `textkit` فعليًا على PyPI.

**`textkit_api/src/textkit_api/main.py`**:
```python
"""واجهة API بسيطة تستخدم مكتبة textkit."""

from fastapi import FastAPI
from pydantic import BaseModel

from textkit import slugify, truncate

app = FastAPI(
    title="Textkit API",
    description="واجهة ويب لأدوات معالجة النصوص",
    version="0.1.0",
)

class TextRequest(BaseModel):
    text: str

class TruncateRequest(BaseModel):
    text: str
    max_length: int = 50

@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "مرحبًا بك في Textkit API"}

@app.post("/slugify")
def slugify_endpoint(request: TextRequest) -> dict[str, str]:
    return {"result": slugify(request.text)}

@app.post("/truncate")
def truncate_endpoint(request: TruncateRequest) -> dict[str, str]:
    return {"result": truncate(request.text, request.max_length)}
```

**`textkit_api/tests/test_main.py`** (اختبار تكامل بسيط باستخدام `TestClient`):
```python
from fastapi.testclient import TestClient

from textkit_api.main import app

client = TestClient(app)

def test_read_root() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_slugify_endpoint() -> None:
    response = client.post("/slugify", json={"text": "Hello World!"})
    assert response.status_code == 200
    assert response.json() == {"result": "hello-world"}

def test_truncate_endpoint() -> None:
    response = client.post(
        "/truncate", json={"text": "Python is amazing", "max_length": 10}
    )
    assert response.status_code == 200
    assert response.json() == {"result": "Python is..."}
```

**`textkit_api/Dockerfile`**:
```dockerfile
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY ../textkit ./textkit

RUN uv sync --frozen --no-dev

COPY src/ ./src/

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "textkit_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**`textkit_api/.dockerignore`**:
```
.venv/
__pycache__/
*.pyc
.git/
.env
tests/
```

**`textkit_api/.github/workflows/ci.yml`**:
```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.14
      - run: uv sync --all-extras --dev
      - run: uv run ruff check .
      - run: uv run pytest -v
```

**تشغيل المشروع محليًا للتأكد من كل شيء:**
```bash
# 1. اختبار المكتبة
cd textkit
uv run pytest --cov=src --cov-report=term-missing

# 2. بناء المكتبة
uv build

# 3. اختبار الـ API
cd ../textkit_api
uv run pytest -v

# 4. تشغيل الـ API محليًا
uv run uvicorn textkit_api.main:app --reload

# 5. بناء وتشغيل حاوية Docker
docker build -t textkit-api:1.0 .
docker run -p 8000:8000 textkit-api:1.0
```

</details>

---

## 26.15 تمارين

### 🟢 مستوى مبتدئ

1. أنشئ مكتبة بسيطة جديدة باسم `math_helpers` تحتوي دالتين: `is_prime(n: int) -> bool` و `fibonacci(n: int) -> list[int]`. أنشئ لها `pyproject.toml` كاملاً واكتب لها اختبارات تغطي 100% من الكود.

2. اكتب ملف `.gitignore` مناسب لمشروع بايثون نموذجي (يتضمن `.venv/`, `__pycache__/`, `.env`, `dist/`).

3. اختر رخصة مناسبة لمشروعك الشخصي من [choosealicense.com](https://choosealicense.com) واشرح بجملتين لماذا اخترتها.

### 🟡 مستوى متوسط

4. خذ مكتبة `math_helpers` من التمرين الأول وابنِها (`uv build`) ثم انشرها على **TestPyPI**. تحقّق من نجاح النشر بتثبيتها في بيئة افتراضية جديدة والاستيراد منها.

5. اكتب `Dockerfile` لتطبيق CLI بسيط (مثل أداة `forganize` من الفصل 23) بحيث يمكن تشغيله كـ:
   ```bash
   docker run my-cli-tool --help
   ```

6. أضف ملف GitHub Actions لمشروعك الشخصي (أي مشروع سابق في هذا الكتاب) بحيث تُشغَّل الاختبارات تلقائيًا عند كل `push`.

### 🔴 تحدي

7. صمّم Dockerfile **متعدد المراحل (Multi-stage build)** لتطبيق FastAPI، بحيث تكون مرحلة البناء منفصلة عن مرحلة التشغيل النهائية، مما يُنتج صورة نهائية أصغر حجمًا (ابحث عن `FROM ... AS builder` كنقطة انطلاق).

8. انشر تطبيق `textkit_api` (من المشروع التطبيقي) فعليًا على منصة مجانية مثل Render أو Railway، واحصل على رابط عام يعمل عليه. وثّق خطواتك في ملف `DEPLOYMENT.md`.

9. أضف خطوة في ملف GitHub Actions تقوم بنشر الحزمة تلقائيًا على PyPI عند إنشاء "Release" جديد على GitHub (ابحث عن `on: release: types: [published]` و `pypa/gh-action-pypi-publish`).

---

## 26.16 اختبر فهمك (Quiz)

<details>
<summary>1. ما الفرق بين sdist و wheel؟</summary>

**sdist** (Source Distribution) هو أرشيف `.tar.gz` يحتوي الكود المصدري كاملاً ويحتاج بناءً عند التثبيت. **wheel** هو صيغة `.whl` جاهزة ومُجمَّعة مسبقًا، تُثبَّت بشكل أسرع وهي الصيغة المفضّلة حاليًا لمعظم الحزم.
</details>

<details>
<summary>2. لماذا لا يُسمح بإعادة استخدام رقم إصدار سبق نشره على PyPI؟</summary>

لضمان الاستقرار والأمان: إذا اعتمد مستخدمون على $mylib==1.0.0$ واستطعت لاحقًا «استبدال» محتوى هذا الإصدار بكود مختلف، فقد يُكسر تطبيقهم فجأة دون أي تغيير ظاهر من جانبهم، أو قد يُستغل ذلك لحقن كود خبيث (Supply Chain Attack). لذلك PyPI يفرض أن كل إصدار منشور يبقى ثابتًا للأبد.
</details>

<details>
<summary>3. لماذا نضع ملفات `pyproject.toml` قبل نسخ كود المصدر في Dockerfile؟</summary>

للاستفادة من آلية الـ layer caching في Docker. إذا لم يتغيّر ملف التبعيات، يُعيد Docker استخدام طبقة التثبيت المخزّنة مسبقًا دون إعادة تثبيت كل المكتبات من جديد، مما يُسرّع عمليات البناء المتكررة بشكل كبير أثناء التطوير.
</details>

<details>
<summary>4. لماذا يجب تجنّب وضع كلمات المرور ومفاتيح API مباشرة في الكود؟</summary>

لأن الكود غالبًا يُرفع إلى أنظمة التحكم بالإصدار (مثل Git/GitHub)، وإذا كانت القيم الحساسة مكتوبة مباشرة، فإنها تصبح جزءًا دائمًا من تاريخ المستودع حتى لو حُذفت لاحقًا، مما يُعرّضها للتسريب والاستغلال. الحل القياسي هو تخزينها في متغيرات بيئة أو ملفات `.env` غير مرفوعة إلى Git.
</details>

<details>
<summary>5. ما الفائدة العملية من CI/CD في مشروع صغير يعمل عليه مطور واحد فقط؟</summary>

حتى في مشروع فردي، CI/CD يضمن تشغيل الاختبارات تلقائيًا على بيئة نظيفة ومحايدة (وليس فقط جهازك الذي قد يحتوي إعدادات أو ملفات قديمة تُخفي أخطاء)، ويمنع دمج كود معطوب بالخطأ، ويُوثّق تلقائيًا أن كل إصدار مرّ باختبارات ناجحة — وهي عادة احترافية تنمو معك عندما يكبر المشروع أو ينضم إليه مطورون آخرون.
</details>

---

## 26.17 ملخص الفصل (Cheat Sheet)

```markdown
# التحزيم (Packaging)
uv init --lib my_package       # إنشاء مكتبة جديدة بهيكل جاهز للنشر
uv build                       # بناء sdist + wheel في dist/
uv publish --publish-url https://test.pypi.org/legacy/ --token XXX  # نشر تجريبي
uv publish --token XXX         # نشر حقيقي على PyPI

# ملفات أساسية لأي حزمة احترافية
pyproject.toml   → البيانات الوصفية والتبعيات
README.md        → شرح الاستخدام
LICENSE          → الرخصة القانونية (MIT, Apache-2.0, ...)
CHANGELOG.md     → سجل التغييرات
py.typed         → علامة دعم Type Hints (PEP 561)

# الترقيم الدلالي
MAJOR.MINOR.PATCH
  MAJOR → تغيير جذري يكسر التوافق
  MINOR → ميزة جديدة متوافقة
  PATCH → إصلاح خطأ

# متغيرات البيئة
.env              → القيم الحساسة (لا تُرفع لـ Git أبدًا!)
.gitignore        → يجب أن يتضمن .env, .venv/, __pycache__/
python-dotenv     → load_dotenv() لقراءة .env في بايثون

# Docker
docker build -t name:tag .     # بناء صورة من Dockerfile
docker run -p 8000:8000 name   # تشغيل حاوية وربط منفذ
FROM python:3.14-slim          # صورة بايثون أساسية خفيفة
EXPOSE 8000                    # توثيق المنفذ المستخدم
CMD [...]                      # أمر التشغيل الافتراضي للحاوية

# CI/CD (GitHub Actions)
.github/workflows/ci.yml       # يُشغَّل تلقائيًا عند push/pull_request
خطوات نموذجية: checkout → تثبيت uv/بايثون → sync → ruff check → pytest
```

---

## 26.18 خاتمة: نهاية الكتاب... وبداية رحلتك الحقيقية

لحظة مهمة: لقد وصلنا معًا إلى ختام **المتن الأساسي** لهذا الكتاب. انطلقنا من السؤال الأبسط — «كيف يُفكّر المبرمج؟» — ومررنا بالمتغيرات، النصوص، الحلقات، الدوال، البرمجة الكائنية، معالجة الأخطاء، الأنماط الحديثة في بايثون، ثم فتحنا نوافذ على خمسة مسارات احترافية كاملة: تطوير الويب، تحليل البيانات، الأتمتة، الذكاء الاصطناعي، وأدوات سطر الأوامر. وأخيرًا، تعلّمنا كيف نكتب كودًا نظيفًا، كيف نختبره بثقة، وكيف نُحوّله إلى منتج حقيقي يصل للعالم.

هذا ليس «نهاية» بقدر ما هو **خط انطلاق**. اللغة التي تعلمتها أداة؛ وما ستبنيه بها الآن هو القصة الحقيقية.

تبقّت لدينا **خمسة ملاحق** ستكون مرجعك السريع في الأيام والأشهر القادمة:

- **الملحق أ:** قاموس المصطلحات البرمجية (عربي-إنجليزي) — لفك شيفرة أي مصطلح تقني تصادفه لاحقًا.
- **الملحق ب:** حلول جميع التمارين في الكتاب كاملة.
- **الملحق ج:** جدول مرجعي سريع (Cheat Sheet) شامل لكل ما تعلمته.
- **الملحق د:** خارطة طريق مفصّلة لما بعد هذا الكتاب — أي مسار تختار، وبأي ترتيب، وبأي مصادر.
- **الملحق هـ:** الأخطاء الشائعة الثلاثين التي يقع فيها كل مبرمج بايثون تقريبًا، مع حلولها.
