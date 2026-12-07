# <span class="chapter-number">05 / 69</span> الفصل الخامس: أساسيات PyTorch العملية والبنية التحتية الحسابية {#chapter-05 .chapter-title}

![خريطة الفصل 05: الفصل الخامس: أساسيات PyTorch العملية والبنية التحتية الحسابية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-05.svg){.mind-map}

![مخطط مفاهيم الفصل 05: الفصل الخامس: أساسيات PyTorch العملية والبنية التحتية الحسابية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-05.svg){.concept-diagram}

![دورة تدريب النموذج](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/training-loop.svg){.concept-diagram}

## من الرياضيات على الورق إلى الحوسبة على المعدن

---

## 1. 🟢 لماذا يهمّك هذا؟

في الفصول الأربعة الماضية، بنينا فهمًا رياضيًا صلبًا: كيف تتعلم الشبكة (Backpropagation)، كيف تُحسَّن (Optimizers)، وكيف نتأكد من صدق تعلّمها (Regularization). لكن كل أكوادنا حتى الآن عملت على شبكات صغيرة جدًا، بآلاف قليلة من البارامترات، على معالج (CPU) عادي، في ثوانٍ معدودة.

الآن اسأل نفسك سؤالًا يغيّر قواعد اللعبة تمامًا:

> ماذا لو أردنا تدريب نموذج بـ 7 مليار بارامتر؟ كم من الذاكرة سيحتاج؟ كم سيستغرق تدريبه؟ ولماذا يحتاج هذا تحديدًا بطاقات GPU متخصصة بدل معالج قوي عادي؟

وسؤال أعمق يواجه كل مهندس LLM يوميًا:

> لماذا يفشل تدريبي بخطأ `CUDA out of memory` رغم أن بطاقتي الرسومية "تبدو" قوية؟ وكيف أعرف *مسبقًا*، قبل إهدار ساعات التدريب، ما إذا كانت تجربتي ستنجح أصلًا من حيث الذاكرة والوقت؟

هذا الفصل هو جسر العبور من "فهم الرياضيات" إلى "إتقان الهندسة الحسابية الفعلية". ستتعلم هنا: كيف تتعامل مع Tensors باحترافية، كيف تُدير جهاز الحوسبة (CPU/GPU/TPU)، كيف تحسب حجم الذاكرة ومتطلبات FLOPs *قبل* بدء التدريب (مهارة تُوفّر عليك ساعات من المحاولة والخطأ)، وكيف تستخدم أدوات PyTorch الحديثة (Mixed Precision، `torch.compile`) لتسريع كل شيء دون تضحية بالدقة.

هذا الفصل يُغلق الجزء الأول من الكتاب (الأساسيات)، ويُجهّزك تمامًا للانتقال نحو عالم التضمينات والمحوّلات في الأجزاء القادمة.

---


---

## 3. 🟡 الشرح المتدرّج: من الحدس إلى الكود

### 3.1 Tensor: أكثر من مجرد مصفوفة NumPy

في الفصول السابقة استخدمنا `torch.Tensor` بشكل طبيعي، لكن دعنا نسأل: ما الذي يُميّزه فعليًا عن `numpy.ndarray`؟ الإجابة في ثلاث خصائص حاسمة:

1. **يمكنه العيش على GPU** (وليس فقط CPU).
2. **يحمل تاريخ العمليات** (Computational Graph) إن كان `requires_grad=True`.
3. **مُحسَّن لعمليات موازية ضخمة** عبر مكتبات CUDA/cuDNN.

#### أنواع البيانات (dtype) — قرار له تأثير هائل

```python
import torch

x_fp32 = torch.randn(1000, 1000, dtype=torch.float32)   # الدقة الكاملة، 4 بايت/عنصر
x_fp16 = torch.randn(1000, 1000, dtype=torch.float16)   # نصف الدقة، 2 بايت/عنصر
x_bf16 = torch.randn(1000, 1000, dtype=torch.bfloat16)  # "Brain Float"، 2 بايت/عنصر
```

السؤال الجوهري: لماذا توجد ثلاثة أنواع، ولماذا لا نستخدم دائمًا `float16` لتوفير الذاكرة؟

| النوع | البتات (الإشارة/الأس/الكسر) | المدى الديناميكي | الدقة | الاستخدام النموذجي |
|---|---|---|---|---|
| `float32` | 1/8/23 | واسع جدًا | عالية | الحساب الافتراضي الآمن، مرجع الدقة |
| `float16` | 1/5/10 | **ضيق** (قد يفيض Overflow بسهولة) | متوسطة | استدلال/تدريب مع Loss Scaling حذر |
| `bfloat16` | 1/8/7 | **واسع مثل fp32** | منخفضة | **المعيار في تدريب LLM الحديثة** |

**الحدس الأهم هنا:** `bfloat16` يحتفظ بنفس عدد بتات الأس (Exponent) كـ `float32`، لذا له **نفس المدى الديناميكي** (لا يفيض/ينفد بسهولة عند قيم كبيرة أو صغيرة جدًا كالتدرجات)، لكنه يُضحّي بدقة الكسر العشري (Mantissa). هذا بالضبط سبب كون `bfloat16` الخيار الأفضل لتدريب الشبكات العميقة: الاستقرار العددي أهم من الدقة الدقيقة جدًا في أغلب عمليات Deep Learning.

```python
"""
dtype_precision_demo.py
توضيح عملي للفرق بين fp32, fp16, bf16 من حيث المدى والدقة.
"""
from __future__ import annotations

import torch

torch.manual_seed(0)

# --- اختبار المدى الديناميكي (Dynamic Range) ---
large_value = torch.tensor(70000.0)
print("قيمة كبيرة في fp32:", large_value.to(torch.float32).item())
print("قيمة كبيرة في fp16:", large_value.to(torch.float16).item())   # inf! فاض الحد
print("قيمة كبيرة في bf16:", large_value.to(torch.bfloat16).item())  # يبقى محدودًا بدقة

# --- اختبار الدقة (Precision) ---
precise_value = torch.tensor(1.0001234567)
print("\nقيمة دقيقة في fp32:", precise_value.to(torch.float32).item())
print("قيمة دقيقة في fp16:", precise_value.to(torch.float16).item())
print("قيمة دقيقة في bf16:", precise_value.to(torch.bfloat16).item())  # أقل دقة من fp16!

# --- حجم الذاكرة الفعلي ---
tensor_1m_params = torch.randn(1_000_000)
for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    size_mb = tensor_1m_params.to(dtype).element_size() * tensor_1m_params.numel() / 1e6
    print(f"\n1M عنصر بنوع {dtype}: {size_mb:.2f} MB")
```

### 3.2 إدارة الأجهزة (Device Management): CPU, GPU, TPU

السؤال العملي الأول في أي مشروع PyTorch: **كيف أنقل الحوسبة إلى GPU بأمان ومرونة؟**

```python
"""
device_management.py
نمط احترافي قياسي لإدارة الأجهزة، متوافق مع أي بيئة (CPU فقط، GPU واحد، عدة GPUs).
"""
from __future__ import annotations

import torch


def get_best_device() -> torch.device:
    """يختار أفضل جهاز متاح بترتيب الأولوية: CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # لأجهزة Mac بمعالج Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


device = get_best_device()
print(f"الجهاز المُستخدم: {device}")

# --- النمط القياسي: انقل النموذج والبيانات لنفس الجهاز دائمًا ---
model = torch.nn.Linear(10, 5).to(device)
x = torch.randn(32, 10).to(device)
output = model(x)   # يعمل بشكل صحيح لأن كل شيء على نفس الجهاز

# ⚠️ خطأ كلاسيكي: نسيان نقل أحد الأطراف
# y = torch.randn(32, 10)        # هذا يبقى على CPU!
# output = model(y)              # RuntimeError: Expected all tensors to be on the same device
```

> 💡 **معلومة عملية:** عدد البطاقات المتاحة يُستعلم عنه بـ `torch.cuda.device_count()`، واسم كل بطاقة بـ `torch.cuda.get_device_name(i)`. في بيئات التدريب الموزّع (سنتعمّق فيها في الفصل 23)، كل عملية (Process) عادة تُخصَّص لبطاقة GPU واحدة عبر متغير `LOCAL_RANK`.

#### الفرق بين CPU و GPU و TPU — لماذا هذا الاختلاف الجذري؟

| الخاصية | CPU | GPU | TPU |
|---|---|---|---|
| عدد الأنوية | قليلة (4-64) قوية جدًا لكل منها | آلاف الأنوية (CUDA Cores) بسيطة | وحدات Matrix Multiply متخصصة (MXU) |
| الأفضل في | عمليات متسلسلة معقدة، تفرّع منطقي | عمليات متوازية ضخمة متطابقة (مصفوفات!) | ضرب مصفوفات ضخم جدًا بكفاءة قصوى |
| الذاكرة | كبيرة نسبيًا (RAM عادية) | محدودة نسبيًا لكن سريعة جدًا (HBM) | ذاكرة متخصصة مُحسّنة لـ XLA |
| البرمجة | عامة الغرض | CUDA / ROCm | XLA (عبر JAX أو TensorFlow أو PyTorch/XLA) |

**لماذا الشبكات العصبية "تحب" الـ GPU تحديدًا؟** لأن العملية الأساسية في الشبكات العصبية هي **ضرب المصفوفات (Matrix Multiplication)** — وهي عملية قابلة للتوازي الكامل (كل عنصر في المصفوفة الناتجة يُحسب بشكل مستقل عن الآخرين). GPU مُصمّم أصلًا لمعالجة ملايين البكسلات بالتوازي (للرسوميات)، وهذا نفس نمط الحوسبة المطلوب لضرب المصفوفات الضخمة.

### 3.3 Views، Contiguous Memory، وفخاخ الذاكرة الخفية

سؤال دقيق قد يُحيّر حتى المبرمجين المتمرسين: لماذا يفشل أحيانًا استدعاء `.view()` برسالة خطأ غريبة، بينما `.reshape()` يعمل دائمًا؟

```python
"""
contiguous_memory_demo.py
فهم الفرق بين view() و reshape()، ولماذا contiguous() أحيانًا ضرورية.
"""
from __future__ import annotations

import torch

x = torch.randn(4, 6)
print("x متصلة في الذاكرة (contiguous)?", x.is_contiguous())  # True

x_transposed = x.t()   # النقل (Transpose) لا ينسخ البيانات، فقط يُغيّر "الخرائط" (strides)
print("x_transposed متصلة؟", x_transposed.is_contiguous())    # False!

try:
    x_transposed.view(24)   # يفشل! view تتطلب ذاكرة متصلة فعليًا
except RuntimeError as e:
    print(f"\n❌ خطأ متوقع: {e}")

# ✅ الحل الأول: استخدم reshape() التي تتعامل مع الحالتين تلقائيًا (تنسخ إن لزم الأمر)
x_reshaped = x_transposed.reshape(24)
print("\n✅ reshape() نجحت:", x_reshaped.shape)

# ✅ الحل الثاني: اجعلها متصلة صراحة ثم استخدم view()
x_contiguous = x_transposed.contiguous()
x_viewed = x_contiguous.view(24)
print("✅ contiguous() + view() نجحت:", x_viewed.shape)
```

**القاعدة العملية:** استخدم `.reshape()` كخيار افتراضي آمن دائمًا، إلا إذا كنت تحتاج التحكم الدقيق في الأداء (`.view()` أسرع لأنها لا تنسخ البيانات أبدًا، فقط تفشل إن تعذّر ذلك).

### 3.4 حساب حجم الذاكرة قبل التدريب — المهارة التي توفّر عليك الكوارث

هذا هو جوهر هذا الفصل عمليًا. قبل أن تبدأ أي تدريب جدّي، يجب أن تستطيع الإجابة: **"هل سيتسع هذا النموذج فعلًا في ذاكرة الـ GPU المتوفرة لدي؟"**

عند التدريب بـ AdamW، كل بارامتر واحد يحتاج تخزين **أربعة** عناصر أساسية في الذاكرة (إضافة لذاكرة الـ Activations):

```
لكل بارامتر واحد (بدقة fp32 = 4 بايت):
  1. الوزن نفسه (Parameter)              → 4 بايت
  2. التدرج (Gradient)                   → 4 بايت
  3. عزم أول في AdamW (m)                → 4 بايت
  4. عزم ثانٍ في AdamW (v)                → 4 بايت
  ───────────────────────────────────────
  المجموع: 16 بايت لكل بارامتر (بدقة fp32 الكاملة)
```

فإذا كان نموذجك 1 مليار بارامتر، فقط لتخزين الحالة الأساسية (دون أي Activations أو بيانات) تحتاج:

```
1,000,000,000 × 16 بايت = 16 جيجابايت!
```

وهذا **قبل** حتى حساب ذاكرة الـ Activations (المخرجات الوسيطة المحفوظة أثناء Forward Pass لاستخدامها في Backward Pass)، والتي تنمو مع حجم الدفعة (Batch Size) وطول التسلسل (Sequence Length) بشكل كبير جدًا في المحوّلات (سنتعمّق في هذا بالفصل 14).

```python
"""
memory_estimator.py
أداة عملية لتقدير ذاكرة GPU المطلوبة قبل بدء أي تدريب.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryEstimate:
    params_gb: float
    gradients_gb: float
    optimizer_state_gb: float
    total_training_gb: float
    inference_only_gb: float


def estimate_memory(
    num_params: int,
    *,
    bytes_per_param: int = 4,       # 4=fp32, 2=fp16/bf16
    optimizer: str = "adamw",       # "adamw" يحتاج عزمين، "sgd" لا يحتاج شيء إضافي
) -> MemoryEstimate:
    """
    تقدير تقريبي (Rule of Thumb) لذاكرة GPU اللازمة.
    لا يشمل ذاكرة Activations (تعتمد على batch_size وseq_len ومعمارية النموذج).
    """
    params_bytes = num_params * bytes_per_param
    gradients_bytes = num_params * bytes_per_param  # نفس دقة الأوزان عادة

    optimizer_multiplier = {"adamw": 2, "adam": 2, "sgd": 0, "sgd_momentum": 1}
    opt_bytes = num_params * bytes_per_param * optimizer_multiplier.get(optimizer, 2)

    total_bytes = params_bytes + gradients_bytes + opt_bytes
    gb = 1024 ** 3

    return MemoryEstimate(
        params_gb=params_bytes / gb,
        gradients_gb=gradients_bytes / gb,
        optimizer_state_gb=opt_bytes / gb,
        total_training_gb=total_bytes / gb,
        inference_only_gb=params_bytes / gb,  # الاستدلال يحتاج فقط الأوزان
    )


if __name__ == "__main__":
    scenarios = [
        ("نموذج صغير (125M، fp32، AdamW)", 125_000_000, 4, "adamw"),
        ("نموذج 1B (fp32، AdamW)", 1_000_000_000, 4, "adamw"),
        ("نموذج 7B (fp32، AdamW)", 7_000_000_000, 4, "adamw"),
        ("نموذج 7B (bf16 مختلط، AdamW)", 7_000_000_000, 2, "adamw"),
        ("نموذج 7B — استدلال فقط (fp16)", 7_000_000_000, 2, "adamw"),
    ]

    for name, n_params, bytes_pp, opt in scenarios:
        est = estimate_memory(n_params, bytes_per_param=bytes_pp, optimizer=opt)
        print(f"\n{name}")
        print(f"  الأوزان            : {est.params_gb:8.2f} GB")
        print(f"  التدرجات           : {est.gradients_gb:8.2f} GB")
        print(f"  حالة Optimizer      : {est.optimizer_state_gb:8.2f} GB")
        print(f"  الإجمالي (تدريب)    : {est.total_training_gb:8.2f} GB  ⚠️ بدون Activations")
        print(f"  الإجمالي (استدلال)  : {est.inference_only_gb:8.2f} GB")
```

**النتيجة الصادمة التي ستلاحظها:** نموذج بـ 7 مليار بارامتر يحتاج تقريبًا **112 جيجابايت فقط لحالة التدريب الأساسية بدقة fp32** — أكبر بكثير من أي بطاقة GPU استهلاكية (عادة 24-80 جيجابايت)! هذا بالضبط سبب حاجتنا لتقنيات مثل **Mixed Precision**، **Gradient Checkpointing**، و**التدريب الموزّع (Distributed Training)** التي سنتعمّق فيها في الفصل 23. لكن دعنا نبدأ بأبسط حل متاح فورًا: **Mixed Precision Training**.

### 3.5 Mixed Precision Training: أفضل ما في العالمين

الفكرة: نُجري **معظم** العمليات الحسابية (الضرب الكبير، Forward/Backward) بدقة منخفضة (`bf16` أو `fp16`) لتوفير الذاكرة والسرعة، لكن نحتفظ ببعض العمليات الحسّاسة (مثل التراكمات الإحصائية في LayerNorm، أو خطوة تحديث الـ Optimizer) بدقة `fp32` لضمان الاستقرار العددي.

PyTorch يُوفّر هذا تلقائيًا عبر `torch.amp` (Automatic Mixed Precision):

```python
"""
mixed_precision_training.py
مقارنة عملية بين التدريب بـ fp32 الكامل وبـ Mixed Precision (bf16/fp16)،
مع قياس الذاكرة والوقت الفعليين على GPU.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def train_step_fp32(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_step_amp(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    x: torch.Tensor,
    y: torch.Tensor,
    device_type: str,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    # autocast يُحوّل العمليات المناسبة تلقائيًا لـ bf16/fp16 داخل هذا السياق فقط
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        logits = model(x)
        loss = F.cross_entropy(logits, y)

    # GradScaler ضروري مع fp16 (ليس bf16) لمنع فيضان/تلاشي التدرجات الصغيرة جدًا
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = device.type

    model = nn.Sequential(
        nn.Linear(1024, 2048), nn.GELU(),
        nn.Linear(2048, 2048), nn.GELU(),
        nn.Linear(2048, 10),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randn(256, 1024, device=device)
    y = torch.randint(0, 10, (256,), device=device)

    # --- تدريب fp32 عادي ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        train_step_fp32(model, optimizer, x, y)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fp32_time = time.perf_counter() - start
    fp32_peak_mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    # --- إعادة تهيئة النموذج لمقارنة عادلة ---
    model2 = nn.Sequential(
        nn.Linear(1024, 2048), nn.GELU(),
        nn.Linear(2048, 2048), nn.GELU(),
        nn.Linear(2048, 10),
    ).to(device)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler(enabled=(device_type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        train_step_amp(model2, optimizer2, scaler, x, y, device_type)
    if device.type == "cuda":
        torch.cuda.synchronize()
    amp_time = time.perf_counter() - start
    amp_peak_mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    print(f"الجهاز: {device}")
    print(f"fp32 عادي     : {fp32_time:.3f} ثانية | ذروة الذاكرة: {fp32_peak_mem:.3f} GB")
    print(f"Mixed Precision: {amp_time:.3f} ثانية | ذروة الذاكرة: {amp_peak_mem:.3f} GB")
    if device.type == "cuda":
        print(f"\nتسريع: {fp32_time/amp_time:.2f}x | توفير ذاكرة: {(1 - amp_peak_mem/fp32_peak_mem)*100:.1f}%")
```

> ⚠️ **لماذا نحتاج `GradScaler` مع `fp16` لكن ليس بالضرورة مع `bf16`؟** تذكّر من القسم 3.1: `fp16` له مدى ديناميكي ضيّق، فالتدرجات الصغيرة جدًا (شائعة في الشبكات العميقة) قد "تتلاشى لتُصبح صفرًا" (Underflow) عند تمثيلها بـ `fp16`. `GradScaler` يحل هذا بضرب الخسارة بعامل كبير قبل `backward()` (مما "يرفع" التدرجات الصغيرة لمجال آمن)، ثم يقسم عليها مجددًا قبل `optimizer.step()`. أما `bf16` فمداه الديناميكي واسع مثل `fp32` أصلًا، فلا حاجة لهذه الخدعة غالبًا.

### 3.6 `torch.compile()`: التسريع التلقائي بأقل جهد (PyTorch 2.0+)

ميزة ثورية أُضيفت في PyTorch 2.0: سطر واحد يُحوّل نموذجك إلى كود مُحسَّن (عبر تتبّع الرسم الحسابي ودمج العمليات - Kernel Fusion - باستخدام مُصرّف TorchInductor خلف الكواليس) دون تغيير منطق الكود إطلاقًا.

```python
"""
torch_compile_demo.py
استخدام torch.compile لتسريع التدريب تلقائيًا، مع ملاحظات عملية حول التحذيرات الشائعة.
"""
from __future__ import annotations

import torch
import torch.nn as nn

torch.manual_seed(0)


class SimpleBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = self.fc2(self.act(self.fc1(h)))
        return x + h   # اتصال تخطّي (Residual Connection) — سنتعمّق فيها لاحقًا


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleBlock(dim=512).to(device)

    # السطر السحري: compile النموذج دون تغيير أي منطق آخر
    compiled_model = torch.compile(model)

    x = torch.randn(32, 128, 512, device=device)

    # أول استدعاء يكون أبطأ (يحدث "تسخين" Warm-up أثناء التصريف JIT)
    out_first = compiled_model(x)
    print("الناتج الأول (مع تكلفة التصريف):", out_first.shape)

    # الاستدعاءات اللاحقة بنفس الشكل (Shape) تكون أسرع بشكل ملحوظ
    out_second = compiled_model(x)
    print("الناتج الثاني (مُسرَّع):", out_second.shape)
```

> 💡 **نصيحة عملية:** `torch.compile()` يُصرّف الكود **لكل شكل (Shape) مختلف** من المدخلات على حدة. إذا كانت أحجام الدفعات أو أطوال التسلسل تتغير باستمرار أثناء التدريب، قد يُعيد التصريف مرارًا ويُبطئ الأداء بدل تسريعه. استخدم `dynamic=True` في هذه الحالة، أو ثبّت الأشكال قدر الإمكان (Padding لطول موحّد، مثلًا).

### 3.7 حساب FLOPs: قاعدة "6N" الشهيرة لتقدير تكلفة التدريب

سؤال استراتيجي مهم: قبل تدريب نموذج ضخم، كيف نُقدّر **كم ستستغرق العملية بالساعات/الأيام** على عتاد معيّن؟ توجد قاعدة تقريبية مشهورة جدًا في أدبيات Scaling Laws (سنتعمّق فيها لاحقًا بالفصل 22):

```
FLOPs التدريب الكلية ≈ 6 × N × D

حيث:
  N = عدد بارامترات النموذج
  D = عدد التوكنز الكلي في بيانات التدريب
```

**من أين يأتي الرقم 6؟** تقريبيًا: Forward Pass يحتاج `2N` FLOPs لكل توكن (كل بارامتر يُشارك في عملية ضرب وجمع واحدة تقريبًا)، وBackward Pass يحتاج ضعف ذلك تقريبًا (`4N`) لأنه يحسب تدرجات بالنسبة للأوزان وللمدخلات معًا. المجموع: $2N + 4N = 6N$ لكل توكن.

```python
"""
flops_estimator.py
تقدير وقت التدريب التقريبي باستخدام قاعدة 6ND، بالاعتماد على معدّل FLOPs
الفعلي لبطاقة GPU معيّنة (Model FLOPs Utilization - MFU).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingTimeEstimate:
    total_flops: float
    estimated_hours: float
    estimated_days: float


# أرقام تقريبية لأداء الذروة النظري لبعض بطاقات GPU الشائعة (TFLOPS بدقة bf16)
GPU_PEAK_TFLOPS_BF16: dict[str, float] = {
    "A100_80GB": 312.0,
    "H100_80GB": 989.0,
    "RTX_4090": 165.0,
}


def estimate_training_time(
    num_params: int,
    num_tokens: int,
    gpu_name: str,
    num_gpus: int = 1,
    mfu: float = 0.4,   # Model FLOPs Utilization: الكفاءة الفعلية، عادة 30-50%
) -> TrainingTimeEstimate:
    """
    مبدأ MFU: بطاقات GPU تُعلن عن "أداء الذروة النظري"، لكن لا يمكن الوصول إليه
    فعليًا بسبب نقل البيانات، التزامن، واختناقات أخرى. 40-50% اعتبار جيد وواقعي.
    """
    total_flops = 6 * num_params * num_tokens
    peak_flops_per_gpu = GPU_PEAK_TFLOPS_BF16[gpu_name] * 1e12
    effective_flops_per_sec = peak_flops_per_gpu * num_gpus * mfu

    seconds = total_flops / effective_flops_per_sec
    hours = seconds / 3600
    days = hours / 24

    return TrainingTimeEstimate(total_flops=total_flops, estimated_hours=hours, estimated_days=days)


if __name__ == "__main__":
    # مثال: تدريب نموذج 1B بارامتر على 20B توكن (نسبة Chinchilla تقريبية: 20 توكن/بارامتر)
    scenarios = [
        ("1B على 20B توكن، 8×A100", 1_000_000_000, 20_000_000_000, "A100_80GB", 8),
        ("7B على 1.4T توكن، 64×A100", 7_000_000_000, 1_400_000_000_000, "A100_80GB", 64),
        ("7B على 1.4T توكن، 64×H100", 7_000_000_000, 1_400_000_000_000, "H100_80GB", 64),
    ]

    for name, n_params, n_tokens, gpu, n_gpus in scenarios:
        est = estimate_training_time(n_params, n_tokens, gpu, n_gpus)
        print(f"\n{name}")
        print(f"  إجمالي FLOPs المطلوبة : {est.total_flops:.3e}")
        print(f"  الوقت التقديري       : {est.estimated_hours:,.1f} ساعة (~{est.estimated_days:,.1f} يوم)")
```

هذه الأداة بسيطة لكنها **قوية جدًا عمليًا**: قبل أن تطلب ميزانية حوسبة ضخمة أو تبدأ تجربة ستستمر أسابيع، احسب تقديرًا سريعًا أولًا بهذه القاعدة لتتجنب المفاجآت.

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنجمع كل ما تعلمناه في "فحص جاهزية تدريب" شامل قبل إطلاق أي تجربة فعلية — سكربت تشخيصي احترافي يُستخدم حرفيًا في بيئات الإنتاج قبل تخصيص موارد GPU باهظة التكلفة.

```python
"""
pretraining_readiness_check.py
سكربت تشخيصي شامل: يفحص البيئة، يُقدّر الذاكرة والوقت، ويُحذّر من المشاكل
المحتملة قبل إطلاق تدريب فعلي مكلف.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReadinessReport:
    device_info: str
    num_gpus: int
    total_gpu_memory_gb: float
    estimated_required_memory_gb: float
    memory_sufficient: bool
    warnings: list[str]


def check_training_readiness(
    num_params: int,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_layers: int,
    bytes_per_param: int = 2,  # bf16 الافتراضي الحديث
    safety_margin: float = 1.3,  # هامش أمان 30% لذاكرة Activations غير المحسوبة بدقة
) -> ReadinessReport:
    warnings: list[str] = []

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus == 0:
        device_info = "لا يوجد GPU متاح — سيتم التدريب على CPU (بطيء جدًا لنماذج كبيرة)"
        total_gpu_mem = 0.0
        warnings.append("⚠️ لا يوجد GPU — مناسب فقط للتجارب الصغيرة جدًا أو الاختبار")
    else:
        device_info = torch.cuda.get_device_name(0)
        total_gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9

    # تقدير ذاكرة الحالة الأساسية (أوزان + تدرجات + AdamW)
    base_memory_bytes = num_params * bytes_per_param * 4  # 4x: weight+grad+m+v
    base_memory_gb = base_memory_bytes / 1e9

    # تقدير تقريبي جدًا لذاكرة Activations (قاعدة تقريبية شائعة لمحوّلات)
    activations_gb = (
        batch_size * seq_len * hidden_dim * num_layers * bytes_per_param * 2
    ) / 1e9

    estimated_total = (base_memory_gb + activations_gb) * safety_margin

    if num_gpus > 0 and estimated_total > total_gpu_mem:
        warnings.append(
            f"⚠️ الذاكرة المُقدَّرة ({estimated_total:.1f}GB) تتجاوز "
            f"الذاكرة المتاحة ({total_gpu_mem:.1f}GB)! فكّر في:"
        )
        warnings.append("   - تقليل batch_size أو seq_len")
        warnings.append("   - استخدام Gradient Checkpointing")
        warnings.append("   - استخدام Gradient Accumulation بدل دفعة كبيرة واحدة")
        warnings.append("   - التدريب الموزّع عبر عدة GPUs (ZeRO/FSDP — الفصل 23)")

    if bytes_per_param == 4:
        warnings.append("💡 تلميح: تستخدم fp32 الكاملة — جرّب bf16 لتوفير نصف الذاكرة تقريبًا")

    return ReadinessReport(
        device_info=device_info,
        num_gpus=max(num_gpus, 1),
        total_gpu_memory_gb=total_gpu_mem,
        estimated_required_memory_gb=estimated_total,
        memory_sufficient=(estimated_total <= total_gpu_mem) if num_gpus > 0 else False,
        warnings=warnings,
    )


if __name__ == "__main__":
    report = check_training_readiness(
        num_params=1_000_000_000,
        batch_size=16,
        seq_len=2048,
        hidden_dim=2048,
        num_layers=24,
        bytes_per_param=2,
    )

    print(f"الجهاز: {report.device_info}")
    print(f"عدد GPUs: {report.num_gpus}")
    print(f"الذاكرة الكلية المتاحة: {report.total_gpu_memory_gb:.1f} GB")
    print(f"الذاكرة المُقدَّرة المطلوبة: {report.estimated_required_memory_gb:.1f} GB")
    print(f"هل الذاكرة كافية؟ {'✅ نعم' if report.memory_sufficient else '❌ لا'}")
    if report.warnings:
        print("\nالتحذيرات والتوصيات:")
        for w in report.warnings:
            print(f"  {w}")
```

---

## 5. 💡 نصائح وحيل (Tips & Tricks)

- **استخدم `bf16` كخيار افتراضي للتدريب الحديث** (وليس `fp16`) إن كان عتادك يدعمه (A100 فما فوق، أو TPU) — توفّر تعقيد `GradScaler` وتحصل على استقرار أفضل.
- **راقب استخدام الذاكرة بأدوات PyTorch المدمجة:** `torch.cuda.memory_allocated()`, `torch.cuda.max_memory_allocated()`, و`torch.cuda.memory_summary()` تُعطيك تفاصيل دقيقة جدًا عند تشخيص مشاكل الذاكرة.
- **لا تنسَ `torch.cuda.empty_cache()`** بين التجارب المختلفة في نفس الجلسة البرمجية (مثل Jupyter Notebook) لتحرير الذاكرة المُحتجزة من تجارب سابقة.
- **استخدم `nvidia-smi`** (أو `nvtop` لواجهة أجمل) في الطرفية لمراقبة استخدام GPU الفعلي في الوقت الحقيقي أثناء التدريب — أداة تشخيصية لا غنى عنها.
- **ابدأ دائمًا بـ Batch Size صغير للتأكد من عدم وجود أخطاء منطقية**، ثم زده تدريجيًا لإيجاد أقصى حجم يتسع في الذاكرة (تقنية تُعرف بـ "Batch Size Finder").
- **فعّل `torch.backends.cudnn.benchmark = True`** عند تثبيت أحجام المدخلات (Shapes) طوال التدريب — يُسرّع العمليات عبر اختيار أفضل خوارزميات cuDNN تلقائيًا بعد تجربتها مرة واحدة.

---

## 6. ⚠️ أخطاء شائعة ومصائد (Common Pitfalls)

### الخطأ 1: خلط الأجهزة بين النموذج والبيانات

```python
# ❌ خطأ كلاسيكي: نسيان نقل البيانات الجديدة للجهاز في كل حلقة
model = model.to(device)
for xb, yb in loader:
    output = model(xb)   # RuntimeError: xb لا يزال على CPU!
```

```python
# ✅ صحيح: انقل كل دفعة بيانات للجهاز بشكل صريح في كل مرة
model = model.to(device)
for xb, yb in loader:
    xb, yb = xb.to(device), yb.to(device)
    output = model(xb)
```

### الخطأ 2: تجاهل تحرير ذاكرة الرسم الحسابي

```python
# ❌ خطأ: تخزين loss مع رسمه الحسابي الكامل يُراكم الذاكرة بلا داعٍ
losses = []
for xb, yb in loader:
    loss = compute_loss(model, xb, yb)
    losses.append(loss)   # يحتفظ بكل الرسم الحسابي لكل دفعة! تسريب ذاكرة فعلي
```

```python
# ✅ صحيح: استخدم .item() لاستخراج القيمة العددية فقط، وتخلّص من الرسم
losses = []
for xb, yb in loader:
    loss = compute_loss(model, xb, yb)
    losses.append(loss.item())   # رقم Python عادي، لا رسم حسابي مرتبط به
```

### الخطأ 3: استخدام `torch.no_grad()` بشكل خاطئ أو نسيانه أثناء الاستدلال

```python
# ❌ هدر للذاكرة: PyTorch يبني رسمًا حسابيًا كاملًا حتى أثناء الاستدلال فقط
def predict(model, x):
    return model(x).argmax(dim=-1)
```

```python
# ✅ صحيح: عطّل تتبع التدرجات تمامًا عند عدم الحاجة لـ backward()
@torch.no_grad()
def predict(model, x):
    return model(x).argmax(dim=-1)
```

### الخطأ 4: مقارنة أداء GPU/CPU دون مزامنة صحيحة

```python
# ❌ خطأ: عمليات CUDA غير متزامنة (Asynchronous)؛ القياس سيكون غير دقيق
start = time.perf_counter()
output = model(x)
elapsed = time.perf_counter() - start   # قد يقيس فقط وقت "إطلاق" العملية، لا تنفيذها!
```

```python
# ✅ صحيح: استدعِ synchronize() قبل وبعد القياس لضمان اكتمال كل عمليات GPU فعليًا
torch.cuda.synchronize()
start = time.perf_counter()
output = model(x)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
```

### الخطأ 5: تجاهل `num_workers` و`pin_memory` في DataLoader

```python
# ❌ غير مُحسَّن: تحميل البيانات يصبح عنق الزجاجة (Bottleneck) بدل GPU
loader = DataLoader(dataset, batch_size=64)
```

```python
# ✅ أفضل: استخدم عدة عمليات لتحميل البيانات بالتوازي مع التدريب
loader = DataLoader(
    dataset, batch_size=64,
    num_workers=4,       # عمليات موازية لتحضير الدفعات التالية مسبقًا
    pin_memory=True,     # يُسرّع نقل البيانات من CPU إلى GPU
)
```

---

## 7. ⚖️ جدول مقارنة: خيارات الدقة العددية (Precision)

| النوع | الذاكرة/عنصر | المدى الديناميكي | الاستقرار | يحتاج GradScaler؟ | التوصية |
|---|---|---|---|---|---|
| `float32` | 4 بايت | واسع جدًا | ممتاز | لا | آمن دائمًا، لكن بطيء وثقيل |
| `float16` | 2 بايت | ضيّق | متوسط | **نعم** | عتاد قديم لا يدعم bf16 |
| `bfloat16` | 2 بايت | واسع (مثل fp32) | جيد جدًا | عادة لا | **المعيار الحديث لتدريب LLM** |
| `fp8` (حديث جدًا) | 1 بايت | ضيّق جدًا | يحتاج تقنيات خاصة | نعم، متقدم | H100+ فقط، أبحاث متقدمة |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] تستخدم `get_best_device()` أو مكافئها بدل تثبيت `"cuda"` يدويًا (مرونة عبر البيئات).
- [ ] تنقل كل من النموذج والبيانات لنفس الجهاز بشكل صريح في كل حلقة تدريب.
- [ ] قدّرت حجم الذاكرة المطلوبة (أوزان + تدرجات + Optimizer State) **قبل** بدء أي تدريب كبير.
- [ ] تستخدم `bf16` (أو `fp16` + `GradScaler`) بدل `fp32` الكاملة لتوفير الذاكرة والوقت.
- [ ] تستخدم `@torch.no_grad()` لكل كود استدلال لا يحتاج `backward()`.
- [ ] فعّلت `num_workers` و`pin_memory` في `DataLoader` لتجنب اختناق تحميل البيانات.
- [ ] تستخدم `.item()` بدل الاحتفاظ بـ Tensor كامل عند تخزين قيم Loss للتتبّع.
- [ ] جرّبت `torch.compile()` كخطوة تسريع سهلة التطبيق قبل أي تحسين معقّد يدويًا.
- [ ] تُزامن (`torch.cuda.synchronize()`) عند قياس الوقت الفعلي لعمليات GPU.
- [ ] تحسب FLOPs التقديرية بقاعدة `6ND` قبل إطلاق تجارب تدريب طويلة ومكلفة.

---

## 9. 🎯 أسئلة مقابلات شخصية

**س1: لماذا يُفضَّل `bfloat16` على `float16` في تدريب نماذج اللغة الكبيرة الحديثة؟**

> `bfloat16` يحتفظ بنفس عدد بتات الأس (8 بتات) الموجودة في `float32`، مما يمنحه **نفس المدى الديناميكي** الواسع، فلا يُعاني من مشاكل الفيضان (Overflow) أو التلاشي (Underflow) الشائعة في `float16` (الذي له 5 بتات أس فقط). هذا يجعل `bfloat16` أكثر استقرارًا أثناء التدريب دون الحاجة لتقنيات تعويضية معقّدة مثل `GradScaler`، رغم أنه يُضحّي بدقة الكسر العشري (Mantissa) مقارنة بـ `float16` — وهي تضحية مقبولة جدًا في سياق تدريب الشبكات العميقة حيث الاستقرار العددي أهم من الدقة الدقيقة جدًا.

**س2: اشرح قاعدة "6ND" لتقدير FLOPs التدريب. من أين يأتي الرقم 6؟**

> القاعدة تنص على أن إجمالي FLOPs اللازمة لتدريب نموذج تقريبًا تساوي $6 \times N \times D$، حيث N عدد البارامترات وD عدد توكنز التدريب. الرقم 6 يأتي من: Forward Pass يحتاج تقريبًا `2N` FLOPs لكل توكن (كل بارامتر يُشارك في عملية ضرب وجمع)، بينما Backward Pass يحتاج ضعف ذلك تقريبًا (`4N`) لأنه يحسب التدرجات بالنسبة لكل من الأوزان والمدخلات الوسيطة. المجموع $2N+4N=6N$ لكل توكن، ونضربه بعدد التوكنز الكلي D للحصول على التكلفة الإجمالية.

**س3: ما الفرق بين `.view()` و `.reshape()` في PyTorch؟ ولماذا قد تفشل `.view()` أحيانًا؟**

> `.view()` تُنشئ Tensor جديد "يُشارك" نفس الذاكرة الأساسية مع الأصل دون نسخ أي بيانات، لكن هذا يتطلب أن تكون البيانات **متصلة (Contiguous)** في الذاكرة بالترتيب المطلوب. عمليات مثل `.transpose()` أو `.permute()` تُغيّر فقط "خرائط القراءة" (Strides) دون إعادة ترتيب البيانات فعليًا، فتصبح النتيجة غير متصلة، مما يجعل `.view()` تفشل. `.reshape()` أذكى: تحاول استخدام `view()` إن أمكن، وإلا تُنشئ نسخة جديدة متصلة تلقائيًا — لذا هي الخيار الأكثر أمانًا عمومًا، رغم أن `.view()` أسرع حين تنجح لأنها لا تنسخ البيانات أبدًا.

**س4: ماذا يحدث فعليًا عند استخدام `GradScaler` مع `float16`؟ ولماذا لا نحتاجه عادة مع `bfloat16`؟**

> `GradScaler` يحل مشكلة تلاشي التدرجات الصغيرة جدًا (Underflow) الشائعة عند استخدام `float16` بسبب مداه الديناميكي الضيّق — فتدرجات صغيرة قد تُصبح صفرًا تمامًا عند تمثيلها بهذه الدقة. الحل: نضرب قيمة الخسارة بعامل كبير (Scale Factor) قبل `backward()`، مما "يرفع" كل التدرجات الناتجة لمجال آمن رقميًا بعيد عن الصفر، ثم نقسم عليها مجددًا قبل تطبيق خطوة `optimizer.step()`. بما أن `bfloat16` له مدى ديناميكي واسع مماثل لـ `float32` أصلًا، فمشكلة التلاشي أقل حدة بكثير، ولذلك غالبًا لا نحتاج `GradScaler` معه.

**س5: كيف تُقدّر إن كان نموذج معيّن سيتسع في ذاكرة بطاقة GPU محددة قبل بدء التدريب فعليًا؟**

> أحسب أولًا ذاكرة "الحالة الأساسية" للنموذج: البارامترات، التدرجات، وحالة الـ Optimizer (في AdamW، ضعف حجم البارامترات إضافيًا للعزمين m وv) — تقريبًا `4× bytes_per_param × N` باستخدام AdamW بدقة موحّدة. ثم أُضيف تقديرًا لذاكرة الـ Activations التي تعتمد على حجم الدفعة وطول التسلسل وعدد الطبقات وأبعاد النموذج الداخلية (وهذا الجزء الأعقد وسنتعمّق فيه حسابيًا في فصل تحليل التعقيد، الفصل 14). أخيرًا أُضيف هامش أمان (عادة 20-30%) للعمليات الوسيطة غير المحسوبة بدقة، وأُقارن الناتج النهائي بإجمالي ذاكرة الـ GPU المتاحة (`torch.cuda.get_device_properties(0).total_memory`).

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المهمة: "لوحة قيادة جاهزية التدريب" — Training Readiness Dashboard**

ابنِ أداة سطر أوامر (CLI) تأخذ مواصفات نموذج ومعدات متاحة، وتُصدر تقريرًا كاملاً: الذاكرة المطلوبة، الوقت التقديري، والتوصيات.

```python
"""
training_dashboard.py — هيكل بداية للتمرين
أداة CLI شاملة لتقييم جاهزية تدريب نموذج معيّن.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelSpec:
    num_params: int
    hidden_dim: int
    num_layers: int
    seq_len: int
    batch_size: int


@dataclass(frozen=True)
class HardwareSpec:
    gpu_name: str
    num_gpus: int
    memory_per_gpu_gb: float


def build_arg_parser() -> argparse.ArgumentParser:
    """
    TODO: أنشئ argparse.ArgumentParser بالحقول التالية:
    --num-params (int, مطلوب)
    --hidden-dim (int, افتراضي 2048)
    --num-layers (int, افتراضي 24)
    --seq-len (int, افتراضي 2048)
    --batch-size (int, افتراضي 16)
    --num-tokens (int, للتدريب الكامل، مطلوب لحساب FLOPs)
    --gpu-name (str, من قائمة محددة مسبقًا)
    --num-gpus (int, افتراضي 1)
    --dtype (str، إما "fp32" أو "bf16"، افتراضي "bf16")
    """
    raise NotImplementedError


def generate_full_report(model_spec: ModelSpec, hw_spec: HardwareSpec, num_tokens: int, dtype: str) -> str:
    """
    TODO: ادمج estimate_memory() و estimate_training_time() و check_training_readiness()
    (من الأمثلة السابقة في هذا الفصل) في تقرير نصي واحد منسّق وجميل، يتضمن:
    1. ملخص المواصفات المُدخلة
    2. تقدير الذاكرة (كافية أم لا، مع تحذيرات)
    3. تقدير الوقت الإجمالي للتدريب
    4. توصيات محددة إن لزم الأمر (تقليل batch_size، تفعيل bf16، عدد GPUs إضافي مطلوب...)
    """
    raise NotImplementedError


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    # TODO: ابنِ ModelSpec و HardwareSpec من args، واستدعِ generate_full_report، واطبع النتيجة

    # اختبر أداتك بسيناريوهات مختلفة من سطر الأوامر، مثال:
    # python training_dashboard.py --num-params 7000000000 --num-tokens 1400000000000 \
    #     --gpu-name A100_80GB --num-gpus 8 --dtype bf16
```

---

## 11. 🔗 جسر للفصل التالي

بهذا نُغلق **الجزء الأول: الأساسيات** من رحلتنا. تمتلك الآن الأساس الرياضي الكامل (الفصل 1)، فهم الشبكات العصبية من الصفر (الفصل 2)، آلية التعلّم والتحسين (الفصل 3)، معايير التقييم والتعميم (الفصل 4)، والبنية التحتية الحسابية العملية (هذا الفصل). هذه الأسس الخمسة ستُرافقك بصمت في كل فصل قادم — فكل نموذج لغوي ضخم، مهما بدا معقدًا، هو في جوهره نفس هذه المبادئ مُطبّقة على نطاق أوسع بكثير.

الآن، السؤال الذي يجب أن يشغلك: الشبكات العصبية تتعامل مع أرقام (Tensors)، لكن اللغة البشرية تتكون من **كلمات ورموز**. كيف نُحوّل جملة مثل "القطة تحب أكل السمك" إلى أرقام يفهمها نموذج رياضي، بطريقة تحافظ على **المعنى** وليس فقط الترميز العشوائي؟

هذا هو موضوع **الجزء الثاني: التضمينات (Embeddings)**، ونبدأه في الفصل السادس بـ **Tokenization** — الخطوة الأولى والأكثر جوهرية في أي خط أنابيب معالجة لغة طبيعية: كيف نُقسّم النص إلى وحدات قابلة للمعالجة (Tokens)، ولماذا اختيار استراتيجية التقسيم هذه يؤثر بعمق على كل شيء لاحق في النموذج بأكمله.

---

## 12. 📚 مراجع للتعمّق

| المرجع | النوع | الرابط/المصدر |
|---|---|---|
| Micikevicius et al. (2017), *"Mixed Precision Training"* | ورقة تأسيسية | arXiv:1710.03740 |
| Kaplan et al. (2020), *"Scaling Laws for Neural Language Models"* | ورقة بحثية (خلفية FLOPs) | arXiv:2001.08361 |
| PyTorch Official Docs — *"Automatic Mixed Precision"* | توثيق تقني | pytorch.org/docs/stable/amp.html |
| PyTorch Official Docs — *"torch.compile Tutorial"* | توثيق تقني | pytorch.org/tutorials |
| NVIDIA, *"CUDA C++ Programming Guide"* | دليل مرجعي متقدم | docs.nvidia.com/cuda |
| Hugging Face, *"Model Memory Calculator"* | أداة تفاعلية | huggingface.co/docs/transformers/perf_train_gpu_one |
| Google Cloud, *"TPU Architecture Documentation"* | توثيق تقني | cloud.google.com/tpu/docs |

==================================================================================================================

---

- **تجربة Python:** [`chapter_05.py`](../../../book_code/examples/chapters/chapter_05.py)
- **دفتر تفاعلي:** [`chapter_05.ipynb`](../../../book_code/notebooks/chapters/chapter_05.ipynb)
