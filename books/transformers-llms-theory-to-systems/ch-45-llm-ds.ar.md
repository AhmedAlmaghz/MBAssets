## الفصل 45: توليد الكود وتحليله — عندما يكتب النموذج كودًا يعمل، لكنه يقتل

## افتتاحية: حكاية المبرمج الذي كتب دالة "تسجيل الدخول" في ثلاث دقائق

في إحدى الشركات الناشئة، كان هناك مبرمج شاب اسمه “يوسف”. طُلب منه بناء نظام تسجيل دخول. جلس يوسف أمام ChatGPT، وكتب: “اكتب دالة Python لتسجيل الدخول باستخدام اسم المستخدم وكلمة المرور”. في ثلاث دقائق، كان الكود جاهزًا:

````python
def login(username, password):
    query = f"SELECT * FROM users WHERE username='{username}' AND password='{password}'"
    user = db.execute(query).fetchone()
    return user is not None
````

الكود **يعمل**. تسجيل الدخول ينجح. يوسف فرح. نشره. بعد أسبوع، تم **اختراق** قاعدة البيانات. المهاجم كتب في حقل اسم المستخدم: `' OR '1'='1`، ودخل **بدون كلمة مرور**. هذا **SQL Injection**، أشهر ثغرة في التاريخ. النموذج كتب كودًا **يعمل**، لكنه **غير آمن**. يوسف لم يكن مبرمجًا سيئًا. كان **متحمسًا**، ولم يراجع.

هذا هو عالم **توليد الكود**. النماذج اللغوية اليوم تكتب كودًا مذهلًا: دوال كاملة، اختبارات، توثيق. لكنها **لا تفهم الأمان**. تكتب ما يبدو صحيحًا، وليس ما هو آمن. تكتب ما يحل المشكلة، وليس ما يتحمل الإنتاج. هذا الفصل هو دليل “يوسف” الذي لا ينشر كودًا دون مراجعة. سنرى كيف نولّد كودًا، كيف نراجعه، كيف نولّد اختبارات، كيف نكتشف الثغرات، وكيف نقيس الجودة. وسنكتشف أن **الكود المولد** ليس “كودًا جاهزًا”. إنه **مسودة** تحتاج إلى **مهندس**.

## 45.1 لماذا توليد الكود مختلف عن توليد النص؟

### 45.1.1 الفروق الجوهرية

|  | **توليد النص** | **توليد الكود** |
| --- | --- | --- |
| **الصحة** | قد تكون متعددة | **واحدة** (يعمل أو لا يعمل) |
| **الأمان** | قد يكون مقبولًا | **حرج** (ثغرة = كارثة) |
| **الاختبار** | صعب | **ممكن** (اختبارات آلية) |
| **التقييم** | ذاتي | **موضوعي** (يعمل/لا يعمل) |
| **السياق** | واسع | **دقيق** (المتغيرات، المكتبات، الإصدارات) |

### 45.1.2 لماذا الكود خطر؟

لأن الكود **ينفذ**. النص الخاطئ قد يضلل. الكود الخاطئ قد **يحذف ملفات**، **يسرب بيانات**، **يفتح ثغرات**، أو **يعطل نظامًا**. النموذج لا يتحمل المسؤولية. **أنت** تتحملها.

> **درس**: كل كود تولده، **راجعه**. لا تنشر كودًا لم تفهمه. إذا لم تستطع شرح الكود سطرًا سطرًا، فلا تنشره.

## 45.2 توليد الكود: من Prompt إلى دالة

### 45.2.1 Prompt بسيط

````python
from openai import OpenAI
client = OpenAI()

def generate_code(description: str, language: str = "Python") -> str:
    """يولد كودًا من وصف."""
    prompt = f"""اكتب دالة {language} تفعل ما يلي:
{description}

المتطلبات:
- اكتب كودًا نظيفًا، مع تعليقات.
- استخدم أسماء متغيرات واضحة.
- تعامل مع الحالات الحدية (None، قائمة فارغة، إلخ).
- أعد الكود فقط، دون شرح."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
````

> **نصيحة**: $temperature=0$ للكود. تريد **حلًا واحدًا محددًا**، وليس إبداعًا. الإبداع في الكود = أخطاء.

### 45.2.2 Prompt مع سياق

````python
def generate_code_with_context(
    description: str,
    language: str,
    existing_code: str = "",
    libraries: list[str] = None,
    style: str = "PEP8",
) -> str:
    """يولد كودًا مع سياق."""
    libs = ", ".join(libraries) if libraries else "المكتبات القياسية فقط"

    prompt = f"""اكتب دالة {language} تفعل ما يلي:
{description}

السياق:
- المكتبات المتاحة: {libs}
- أسلوب الكود: {style}
- الكود الموجود (إن وجد):
```
{existing_code}
```

المتطلبات:
- اكتب كودًا نظيفًا، مع تعليقات.
- تعامل مع الحالات الحدية.
- لا تستخدم مكتبات غير مذكورة.
- أعد الكود فقط."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
````

> **نصيحة**: **حدد المكتبات**. إذا لم تحدد، النموذج قد يستخدم مكتبة غير مثبتة، أو غير مرخصة، أو غير آمنة. “استخدم `requests` فقط، لا `urllib3` مباشرة”، “لا تستخدم `eval`”، “لا تستخدم `pickle` للمدخلات غير الموثوقة”.

### 45.2.3 كود كامل: توليد دالة مع اختبار

````python
def generate_code_with_tests(description: str, language: str = "Python") -> dict:
    """يولد كودًا واختبارات له."""
    prompt = f"""اكتب دالة {language} تفعل ما يلي:
{description}

ثم اكتب اختبارات (pytest) تغطي:
- الحالة العادية
- الحالات الحدية (None، فارغ، صفر)
- المدخلات غير الصالحة

أعد JSON:
{{"code": "الكود", "tests": "الاختبارات"}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    import json
    return json.loads(response.choices[0].message.content)

# مثال
result = generate_code_with_tests("دالة تحسب متوسط قائمة أرقام، وتعيد None إذا كانت فارغة")
print(result["code"])
print(result["tests"])
````

> **تحذير**: النموذج قد يولد اختبارات **لا تغطي** الحالات الحدية الحقيقية، أو **تنجح** على كود خاطئ. **راجع الاختبارات**، وأضف حالاتك.

## 45.3 مراجعة الكود: كيف نكشف الأخطاء؟

### 45.3.1 كود: مراجعة آلية

````python
def review_code(code: str, language: str = "Python") -> dict:
    """يراجع الكود ويكشف المشاكل."""
    prompt = f"""راجع الكود التالي ({language})، واكشف:

1. أخطاء منطقية (bugs)
2. ثغرات أمنية (SQL Injection، XSS، path traversal، eval، pickle)
3. مشاكل أداء (حلقات غير ضرورية، استعلامات N+1)
4. مشاكل أسلوب (أسماء غير واضحة، تعليقات ناقصة)
5. حالات حدية غير معالجة

الكود:
```
{code}
```

أعد JSON:
{{"issues": [{{"type": "...", "severity": "high/medium/low", "line": 0, "description": "...", "suggestion": "..."}}], "overall": "..."}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    import json
    return json.loads(response.choices[0].message.content)
````

> **نصيحة**: استخدم **أدوات ثابتة** (Bandit، Semgrep، Pylint) أولًا. إنها أسرع وأرخص وأكثر موثوقية للثغرات المعروفة. ثم استخدم LLM للمراجعة الدلالية (المنطق، التصميم).

### 45.3.2 كود: مراجعة بـ Bandit

````python
import subprocess
import json

def run_bandit(code_path: str) -> dict:
    """يشغل Bandit لكشف الثغرات."""
    result = subprocess.run(
        ["bandit", "-r", code_path, "-f", "json"],
        capture_output=True, text=True,
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": "Bandit failed", "raw": result.stdout}
````

> **نصيحة**: **Bandit** يكشف: `eval`، `exec`، `pickle`، `subprocess` مع `shell=True`، SQL Injection، `assert` في الإنتاج. استخدمه دائمًا قبل LLM.

## 45.4 كشف الثغرات: أهم من توليد الكود

### 45.4.1 الثغرات الشائعة في الكود المولد

| الثغرة | مثال | كيف نكشف؟ |
| --- | --- | --- |
| **SQL Injection** | `f"SELECT * WHERE id={id}"` | Bandit، مراجعة يدوية |
| **Command Injection** | `os.system(f"ls {user_input}")` | Bandit، مراجعة |
| **Path Traversal** | `open(os.path.join(base, user_input))` | مراجعة |
| **XSS** | `innerHTML = user_input` | ESLint، مراجعة |
| **Insecure Deserialization** | `pickle.load(user_input)` | Bandit |
| **Hardcoded Secrets** | `API_KEY = "sk-..."` | GitGuardian، truffleHog |
| **Weak Crypto** | `hashlib.md5(password)` | Bandit، مراجعة |
| **Eval/Exec** | `eval(user_input)` | Bandit |

### 45.4.2 كود: كشف SQL Injection

````python
import ast

def detect_sql_injection(code: str) -> list[dict]:
    """
    يكشف SQL Injection في كود Python (تحليل AST).
    """
    issues = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return issues

    for node in ast.walk(tree):
        # نبحث عن f-strings أو .format أو % في استعلامات SQL
        if isinstance(node, ast.JoinedStr):  # f-string
            # تحقق إذا كان هناك متغير في f-string
            for value in node.values:
                if isinstance(value, ast.FormattedValue):
                    issues.append({
                        "type": "SQL Injection (possible)",
                        "line": node.lineno,
                        "description": "f-string في استعلام SQL قد يكون خطرًا",
                        "suggestion": "استخدم parameterized queries: cursor.execute('... WHERE id=?', (id,))",
                    })
                    break
    return issues
````

> **تحذير**: هذا الكشف **بسيط**، ويكشف **احتمالات**، وليس **تأكيدات**. قد يكون `f"SELECT * WHERE id={int(id)}"` آمنًا (لأن `id` رقم). استخدمه كإشارة، وراجع يدويًا.

### 45.4.3 كود: التصحيح التلقائي

````python
def fix_vulnerability(code: str, vulnerability: str) -> str:
    """يقترح إصلاحًا لثغرة."""
    prompt = f"""الكود التالي يحتوي على ثغرة: {vulnerability}

الكود:
```
{code}
```

أعد نسخة **آمنة** من الكود. أصلح الثغرة، مع الحفاظ على الوظيفة.
أعد الكود فقط."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
````

> **تحذير**: الإصلاح المولد قد يكون **خاطئًا**، أو **يغير السلوك**، أو **يضيف ثغرة جديدة**. **راجعه**، و**اختبره**، ولا تنشره دون مراجعة بشرية.

## 45.5 توليد الاختبارات

### 45.5.1 كود: توليد اختبارات pytest

````python
def generate_tests(code: str, language: str = "Python") -> str:
    """يولد اختبارات للكود."""
    prompt = f"""الكود التالي ({language}):
```
{code}
```

اكتب اختبارات (pytest) تغطي:
- الحالة العادية
- الحالات الحدية (None، فارغ، صفر، سالب)
- المدخلات غير الصالحة (نوع خاطئ، قيمة خارج النطاق)
- الحالات التي قد تسبب استثناءات

أعد الاختبارات فقط، دون شرح."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
````

> **نصيحة**: بعد التوليد، **شغّل** الاختبارات. إذا فشلت، فإما الكود خاطئ، أو الاختبار خاطئ. كلاهما مفيد. النموذج قد يكشف أخطاء في كوده الخاص.

### 45.5.2 كود: تشغيل الاختبارات

````python
import subprocess
import tempfile
import os

def run_tests(code: str, tests: str) -> dict:
    """يشغل الاختبارات على الكود."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # اكتب الكود
        with open(os.path.join(tmpdir, "solution.py"), "w") as f:
            f.write(code)

        # اكتب الاختبارات
        with open(os.path.join(tmpdir, "test_solution.py"), "w") as f:
            f.write(f"from solution import *\n\n{tests}")

        # شغّل pytest
        result = subprocess.run(
            ["pytest", os.path.join(tmpdir, "test_solution.py"), "-v"],
            capture_output=True, text=True, timeout=30,
        )

        return {
            "passed": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
````

> **تحذير**: شغّل الكود المولد في **بيئة معزولة** (sandbox، Docker، VM). لا تشغله على جهازك مباشرة. الكود قد يحذف ملفات، أو يتصل بالشبكة، أو ينفذ أوامر.

## 45.6 تقييم الكود: HumanEval وMBPP

### 45.6.1 HumanEval

**HumanEval** (Chen et al., 2021) هو معيار من **164 مسألة برمجية**، كل واحدة تحتوي على:

- توقيع الدالة (signature).
- وصف (docstring).
- اختبارات (test cases).

النموذج يولد الكود، ثم يُختبر على الاختبارات. النتيجة: **pass@k** (احتمال أن تمر إحدى المحاولات k).

### 45.6.2 MBPP

**MBPP** (Mostly Basic Python Problems) هو معيار من **974 مسألة**، أبسط من HumanEval، لكنه يغطي مواضيع أكثر.

### 45.6.3 كود: تقييم pass@k

````python
def evaluate_pass_at_k(model, tokenizer, problems: list[dict], k: int = 1, num_samples: int = 1):
    """
    يقيس pass@k على HumanEval/MBPP.
    problems: list of {"prompt": ..., "tests": ...}
    """
    correct = 0
    for problem in problems:
        passed = False
        for _ in range(num_samples):
            # ولّد الكود
            inputs = tokenizer(problem["prompt"], return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.2)
            code = tokenizer.decode(output[0], skip_special_tokens=True)

            # شغّل الاختبارات
            result = run_tests(code, problem["tests"])
            if result["passed"]:
                passed = True
                break
        if passed:
            correct += 1
    return correct / len(problems)
````

> **نصيحة**: `pass@1` هو الأهم. `pass@10` يقيس “إذا حاولنا 10 مرات، هل ننجح؟”. في الإنتاج، أنت تحاول **مرة واحدة** (أو بضع مرات). لا تبالغ في `pass@k`.

### 45.6.4 أرقام 2026

| النموذج | HumanEval (pass@1) | MBPP (pass@1) |
| --- | --- | --- |
| **GPT-4** | ~90% | ~85% |
| **Claude 3.5 Sonnet** | ~92% | ~87% |
| **Qwen2.5-Coder-32B** | ~92% | ~88% |
| **DeepSeek-V3** | ~90% | ~86% |
| **Llama-3.3-70B** | ~88% | ~83% |

> **حقيقة 2026**: HumanEval أصبح **مشبعًا**. النماذج تتقارب نحو 90%+. ظهرت معايير أصعب: **HumanEval+** (اختبارات أكثر)، **LiveCodeBench** (مسائل جديدة)، **SWE-bench** (مهام واقعية من GitHub). إذا كنت تقيّم نموذجًا للكود، استخدم **SWE-bench** أو **LiveCodeBench**، وليس HumanEval وحده.

## 45.7 الكود العربي: تحديات خاصة

### 45.7.1 أسماء المتغيرات

النموذج قد يستخدم أسماء إنجليزية، حتى لو كان السياق عربيًا. هذا **مقبول** (أفضل ممارسة)، لكنه قد يربك إذا كنت تريد أسماء عربية.

> **نصيحة**: حدد في الأمر: “استخدم أسماء متغيرات إنجليزية، وتعليقات عربية”. هذا أفضل توازن.

### 45.7.2 التعليقات

التعليقات العربية قد تكون **مقطوعة**، أو **معكوسة**، أو **غير دقيقة**. راجعها.

### 45.7.3 النصوص

إذا كان الكود يتعامل مع نصوص عربية (بحث، تصنيف)، تأكد من **التطبيع**، **الترميز** (UTF-8)، **اتجاه النص**.

> **نصيحة**: اختبر الكود على نصوص عربية حقيقية (مع تشكيل، همزات، إيموجي). النموذج قد يفترض الإنجليزية.

## 45.8 الأخطاء الشائعة: القائمة السوداء

### 1. نشر الكود دون مراجعة

**العرض**: SQL Injection، ثغرات، أخطاء.

**الحل**: راجع كل كود. استخدم Bandit، Semgrep، ومراجعة بشرية.

### 2. تشغيل الكود على جهازك مباشرة

**العرض**: حذف ملفات، تسريب بيانات.

**الحل**: استخدم sandbox (Docker، VM).

### 3. الاعتقاد أن “الكود يعمل = الكود آمن”

**العرض**: كود يعمل، لكنه غير آمن.

**الحل**: اختبر الأمان (Bandit، مراجعة).

### 4. عدم توليد اختبارات

**العرض**: الكود يبدو صحيحًا، لكنه يفشل في الحالات الحدية.

**الحل**: ولّد اختبارات، وراجعها، وشغّلها.

### 5. استخدام `eval` أو `pickle` من مدخلات المستخدم

**العرض**: تنفيذ كود ضار.

**الحل**: لا تستخدم `eval`/`pickle` مع مدخلات غير موثوقة.

### 6. تجاهل SQL Injection

**العرض**: ثغرة، اختراق.

**الحل**: parameterized queries دائمًا.

### 7. استخدام HumanEval وحده

**العرض**: النموذج يبدو جيدًا، لكنه يفشل في مهام واقعية.

**الحل**: استخدم SWE-bench، LiveCodeBench.

### 8. عدم تحديد المكتبات

**العرض**: النموذج يستخدم مكتبة غير مرخصة، أو غير آمنة.

**الحل**: حدد المكتبات في الأمر.

### 9. تجاهل الكود العربي

**العرض**: الكود يفشل على نصوص عربية.

**الحل**: اختبر على عربية حقيقية.

### 10. عدم توثيق الكود

**العرض**: لا تعرف لماذا هذا الكود أفضل.

**الحل**: وثّق الأمر، النموذج، الإعدادات.

## 45.9 أفضل الممارسات: قائمة المهندس المحترف

1. **راجع كل كود**. لا تنشر ما لم تفهمه.
2. **استخدم Bandit/Semgrep** كخط أول.
3. **شغّل الكود في sandbox**. لا على جهازك.
4. **ولّد اختبارات**، وراجعها، وشغّلها.
5. **استخدم parameterized queries** دائمًا.
6. **لا تستخدم `eval`/`pickle`/`exec`** مع مدخلات غير موثوقة.
7. **حدد المكتبات** في الأمر.
8. **اختبر على بيانات عربية**.
9. **استخدم SWE-bench**، وليس HumanEval وحده.
10. **وثّق كل شيء**: الأمر، النموذج، الإعدادات، المراجعة. “لماذا هذا الكود آمن؟” سؤال ستحتاج الإجابة عليه.
11. **لا تعتمد على النموذج للأمان**. الأمان مسؤوليتك.
12. **القياس هو الحكم**. اختبر، راجع، ووثّق.

## 45.10 تمرين شامل: مختبر توليد الكود

### السيناريو

تريد بناء دالة Python لتحليل ملف CSV عربي (يحتوي على أسماء، أرقام، تواريخ)، وحساب إحصاءات. تريد أن تكون آمنة.

### المطلوب

1. **ولّد الكود** بـ GPT-4o. راجعه.
2. **شغّل Bandit**. هل يكتشف ثغرات؟
3. **راجعه بـ LLM** (مراجعة دلالية). ما المشاكل؟
4. **ولّد اختبارات** (pytest). شغّلها.
5. **أصلح الثغرات** (إن وجدت). أعد الاختبار.
6. **اختبر على CSV عربي حقيقي** (مع تشكيل، أرقام عربية).
7. **اكتب تقريرًا**: ما الثغرات؟ ما الإصلاحات؟ هل الكود آمن؟

### تمرين إضافي (متقدم)

استخدم **SWE-bench** (أو نسخة مصغرة) لتقييم نموذجين (GPT-4o vs Qwen2.5-Coder). أيهما أفضل؟ لماذا؟

### تمرين بحثي

اقرأ ورقة **"Evaluating Large Language Models Trained on Code"** (Chen et al., 2021). كيف صمموا HumanEval؟ ما القيود التي واجهوها؟ هل يمكنك تصميم معيار كود عربي؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **الكود المولد مسودة**، وليس كودًا جاهزًا.
2. **الكود يعمل ≠ الكود آمن**. SQL Injection، eval، pickle.
3. **راجع كل كود**. استخدم Bandit، Semgrep، ومراجعة بشرية.
4. **شغّل الكود في sandbox**. لا على جهازك.
5. **ولّد اختبارات**، وراجعها، وشغّلها.
6. **استخدم parameterized queries** دائمًا.
7. **HumanEval مشبع**. استخدم SWE-bench، LiveCodeBench.
8. **الكود العربي** يحتاج اختبارًا على بيانات حقيقية.
9. **الأخطاء الشائعة قاتلة**: نشر دون مراجعة، eval، SQL Injection.
10. **القياس هو الحكم**. اختبر، راجع، ووثّق.

## افتتاحية الفصل السادس والأربعين: “أسئلة المقابلات — خريطة شاملة”

في الفصل التالي، سنبدأ **الجزء العاشر** من الكتاب: المقابلات والمسار المهني. سنرى خريطة أسئلة المقابلات في LLM: الانتباه، التضمينات، التوسع، RAG، PEFT، التقييم، النشر. سنرى كيف نجيب على كل سؤال، وما الأخطاء التي يقع فيها المرشحون. وسنكتشف أن المقابلة ليست “اختبار حفظ”، بل **محادثة هندسية**.

> **سؤال يفتح الشهية**: هل تعلم أن السؤال “اشرح Self-Attention” قد يكون **فخًا**؟ كيف؟ سنكتشف في الفصل القادم.

# الجزء العاشر: المقابلات والمسار المهني
