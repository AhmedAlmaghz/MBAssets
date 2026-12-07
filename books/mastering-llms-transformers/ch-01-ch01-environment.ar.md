# الفصل 1: إعداد البيئة والبنية التحتية للتطوير

<div class="notebook-actions" dir="rtl"><span class="notebook-actions__label">شغّل الدفتر:</span><a class="nb-action nb-action--colab" href="https://colab.research.google.com/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-01-foundations/ch01-environment.ipynb" target="_blank" rel="noopener" title="افتح في Google Colab — GPU مجاني">Google Colab</a><a class="nb-action nb-action--kaggle" href="https://www.kaggle.com/kernels/welcome?src=https%3A%2F%2Fgithub.com%2FAhmedAlmaghz%2FMLLBook%2Fblob%2Fmain%2Fnotebooks%2Fpart-01-foundations%2Fch01-environment.ipynb" target="_blank" rel="noopener" title="افتح في Kaggle — GPU/TPU مجاني">Kaggle</a><a class="nb-action nb-action--binder" href="https://mybinder.org/v2/gh/AhmedAlmaghz/MLLBook/main?labpath=notebooks/part-01-foundations/ch01-environment.ipynb" target="_blank" rel="noopener" title="افتح في Binder — بيئة Jupyter مجانية">Binder</a><a class="nb-action nb-action--gradient" href="https://console.paperspace.com/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-01-foundations/ch01-environment.ipynb" target="_blank" rel="noopener" title="افتح في Paperspace Gradient — GPU مجاني محدود">Gradient</a><a class="nb-action nb-action--nbviewer" href="https://nbviewer.org/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-01-foundations/ch01-environment.ipynb" target="_blank" rel="noopener" title="اعرض الدفتر دون تنفيذ">nbviewer</a><a class="nb-action nb-action--github" href="https://github.com/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-01-foundations/ch01-environment.ipynb" target="_blank" rel="noopener" title="اعرض الملف المصدر على GitHub">GitHub</a></div>

!!! abstract "ملخص الفصل"
    قبل كتابة أي سطر كود متقدم، يجب أن تمتلك بيئة عمل صحيحة ومُستقرة، وأن تفهم أين تقف الآن ضمن الخريطة الكاملة لعالم المحوّلات والنماذج اللغوية الكبيرة.

!!! info "بيانات الفصل"
    - **الجزء:** 1 — الأساسيات
    - **المستوى:** مبتدئ
    - **زمن القراءة:** 15 دقيقة
    - **المتطلبات:** لا شيء — نقطة البداية

## مخرجات التعلم

بنهاية هذا الفصل ستكون قادرًا على:

- فهم بيئة التطوير
- فهم PyTorch
- فهم CUDA


## 1. لماذا يهمّك هذا الموضوع؟

قبل كتابة أي سطر كود متقدم، يجب أن تمتلك بيئة عمل صحيحة ومُستقرة، وأن تفهم **أين تقف الآن** ضمن الخريطة الكاملة لعالم المحوّلات والنماذج اللغوية الكبيرة. كثير من المتعلمين يُضيّعون أسابيع في مشاكل بيئة عمل (تعارض إصدارات CUDA، PyTorch، إلخ) قبل أن يكتبوا أي كود فعلي — هذا الفصل يمنع ذلك تمامًا.

## 2. الخريطة الذهنية

```text
رحلتك عبر هذا الكتاب:

المرحلة 1: الأساسيات (أنت هنا)
   رياضيات → شبكة عصبية بسيطة → تحسين → تقييم
                    │
                    ▼
المرحلة 2: التمثيل اللغوي
   Tokenization → Embeddings → RNN/LSTM (الخلفية التاريخية)
                    │
                    ▼
المرحلة 3: المحوّلات (Transformers)
   Attention → Positional Encoding → BERT/GPT/T5
                    │
                    ▼
المرحلة 4: المعماريات الحديثة
   RoPE, GQA, MoE, Mamba, RMSNorm/SwiGLU
                    │
                    ▼
المرحلة 5: بناء LLM من الصفر
   بيانات → تدريب موزّع → Scaling Laws → Post-training
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
المرحلة 6: إعادة استخدام    المرحلة 7: الضبط والمحاذاة
   CPT, Distillation,          PEFT, LoRA/QLoRA,
   Merging, Pruning            RLHF, DPO/KTO/ORPO
         │                     │
         └──────────┬──────────┘
                    ▼
المرحلة 8: متعدد الوسائط (VLM, Diffusion, Speech)
                    │
                    ▼
المرحلة 9: التقييم الشامل
                    │
                    ▼
المرحلة 10: التطبيقات + Agents (RAG, ReAct)
                    │
                    ▼
المرحلة 11: النشر وLLMOps
                    │
                    ▼
المرحلة 12: الاتجاهات المستقبلية (نماذج الاستدلال، ما بعد Transformer)
```

## 3. الشرح المتدرج

### 🟢 طبقة الحدس

نحتاج ثلاث طبقات من الأدوات: (1) لغة البرمجة وإدارة الحزم، (2) مكتبة الحوسبة التفاضلية (PyTorch)، (3) أدوات مساعدة (تتبّع التجارب، معالجة البيانات).

### 🟡 طبقة الآلية — الإعداد العملي الكامل

```bash
# 1. إنشاء بيئة Python معزولة (نوصي بـ Python 3.11+)
conda create -n llm-mastery python=3.11 -y
conda activate llm-mastery

# 2. تثبيت PyTorch مع دعم CUDA (تحقق من نسخة CUDA في جهازك أولًا)
# nvidia-smi لمعرفة أعلى نسخة CUDA مدعومة
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. المكتبات الأساسية لبقية الكتاب
pip install numpy pandas matplotlib scikit-learn jupyter

# 4. مكتبات متخصصة ستحتاجها لاحقًا في الكتاب
pip install transformers datasets tokenizers accelerate
pip install wandb tensorboard   # تتبّع التجارب
pip install einops              # تسهيل عمليات tensor reshaping
```

```python
# ملف: verify_setup.py
# التحقق من صحة الإعداد قبل المتابعة — خطوة لا يجب تخطّيها أبدًا

import sys
import torch
import numpy as np

def verify_environment():
    """
    التحقق الشامل من بيئة العمل. شغّل هذا الملف أولًا قبل أي فصل آخر
    في الكتاب للتأكد من عدم وجود مشاكل خفية قد تُفسد نتائج التجارب لاحقًا.
    """
    print("=" * 50)
    print("🔍 التحقق من بيئة العمل")
    print("=" * 50)

    print(f"Python version: {sys.version}")
    print(f"NumPy version: {np.__version__}")
    print(f"PyTorch version: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA متاح: {cuda_available}")
    if cuda_available:
        print(f"  اسم الـ GPU: {torch.cuda.get_device_name(0)}")
        print(f"  ذاكرة GPU الإجمالية: "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("  ⚠️ لا يوجد GPU — التدريب سيعمل على CPU (بطيء للنماذج الكبيرة)")

    # اختبار عملية حسابية بسيطة للتأكد من سلامة التثبيت
    device = "cuda" if cuda_available else "cpu"
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    z = x @ y
    print(f"\n✅ اختبار ضرب المصفوفات نجح على: {device}")
    print(f"   شكل الناتج: {z.shape}, القيمة المتوسطة: {z.mean().item():.4f}")

    # ضبط البذرة العشوائية لضمان قابلية إعادة الإنتاج عبر كل تجارب الكتاب
    set_global_seed(42)
    print("\n✅ البيئة جاهزة بالكامل للانطلاق في رحلة الكتاب!")

def set_global_seed(seed: int = 42):
    """
    ضبط البذرة العشوائية لكل مكتبة نستخدمها.
    هذه الدالة ستُستدعى في بداية كل تجربة عبر الكتاب لضمان
    قابلية إعادة الإنتاج (reproducibility) — مهارة أساسية
    في أي عمل بحثي أو هندسي جاد.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    verify_environment()
```

### 🔴 طبقة التعمّق — بنية مشروع احترافية

```text
llm-mastery-project/
│
├── configs/              # ملفات تهيئة (YAML) لكل تجربة
│   └── base_config.yaml
├── data/                 # البيانات الخام والمُعالَجة
│   ├── raw/
│   └── processed/
├── src/
│   ├── models/           # تعريفات المعماريات
│   ├── training/         # حلقات التدريب
│   ├── evaluation/       # مقاييس وتقييم
│   └── utils/            # أدوات مساعدة (seed, logging...)
├── notebooks/            # تجارب استكشافية سريعة
├── checkpoints/          # نقاط حفظ النماذج
├── logs/                 # سجلات التدريب
├── tests/                # اختبارات الوحدة (unit tests)
└── requirements.txt
```

## 4. مثال محلول خطوة بخطوة

**المسألة**: تحقق أن نظامك يدعم العمليات الأساسية بدقة مزدوجة (float64) ومفردة (float32)، وقس الفرق في الزمن والدقة — فهم هذا الفرق جوهري لكل ما يأتي لاحقًا في التدريب العددي.

```python
import time
import torch

def compare_precision_performance(size: int = 4096):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for dtype, name in [(torch.float32, "FP32"), (torch.float64, "FP64")]:
        x = torch.randn(size, size, dtype=dtype, device=device)
        y = torch.randn(size, size, dtype=dtype, device=device)

        if device == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(10):
            z = x @ y
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - start

        print(f"{name}: الزمن لـ 10 عمليات ضرب = {elapsed:.4f} ثانية، "
              f"حجم الذاكرة لكل مصفوفة = {x.element_size() * x.nelement() / 1e6:.1f} MB")

compare_precision_performance()
# FP32: الزمن لـ 10 عمليات ضرب = 0.0412 ثانية، حجم الذاكرة لكل مصفوفة = 67.1 MB
# FP64: الزمن لـ 10 عمليات ضرب = 0.1836 ثانية، حجم الذاكرة لكل مصفوفة = 134.2 MB
```

> 🔴 هذا يُفسِّر لماذا تُدرَّب كل النماذج الكبيرة بـ FP16/BFloat16 (نصف حجم FP32) وليس FP64 إطلاقًا — التوازن بين الدقة والسرعة والذاكرة قرار هندسي محوري سنعود إليه مرارًا.

## 5. نصائح وحيل

| النصيحة | التفصيل |
|---|---|
| استخدم `conda` أو `venv` دائمًا | عزل البيئات يمنع تعارضات الإصدارات الكارثية بين المشاريع |
| ثبّت PyTorch أولًا بنسخة CUDA المطابقة | أكثر مصدر أخطاء شيوعًا للمبتدئين هو تعارض نسخة CUDA مع PyTorch |
| اضبط البذرة العشوائية دائمًا من البداية | بدون `set_global_seed`، لا يمكنك أبدًا تشخيص هل تحسّن تغيير معيّن النتيجة فعلًا أم أنه مجرد تذبذب عشوائي |
| استخدم `wandb` أو `tensorboard` من أول تجربة | لا تنتظر حتى "تحتاجها" — ستحتاجها دائمًا لاحقًا، والبدء المبكر يوفر وقتًا هائلاً |

## 6. أخطاء شائعة ومصائد

- **الخلط بين بيئة النظام وبيئة المشروع**: تثبيت الحزم عالميًا (global) بدلًا من بيئة معزولة يُسبب تعارضات لاحقًا يصعب تتبعها.
- **تجاهل التحقق من دعم GPU قبل البدء بالتدريب**: اكتشاف أن التدريب يعمل على CPU بعد ساعات من الانتظار مُحبط تمامًا — تحقق دائمًا أولًا.
- **عدم تثبيت إصدارات المكتبات في `requirements.txt`**: $pip freeze > requirements.txt$ ضروري لضمان أن أي شخص آخر (أو أنت بعد 6 أشهر) يمكنه إعادة إنتاج نفس البيئة بالضبط.

## 7. جدول مقارنة

| البيئة | التكلفة | مناسبة لـ | القيود |
|---|---|---|---|
| CPU محلي | مجانية | تعلّم المفاهيم، نماذج صغيرة جدًا | بطيئة جدًا للتدريب الفعلي |
| GPU محلي (RTX 3090/4090) | استثمار أولي | تجارب PEFT/QLoRA على نماذج حتى 13-34B | ذاكرة محدودة (24GB) |
| Google Colab / Kaggle | مجانية/رخيصة | تعلّم وتجارب متوسطة | جلسات محدودة الزمن |
| Cloud GPU (AWS/GCP/Lambda) | مدفوعة بالساعة | تدريب نماذج كبيرة فعليًا | تكلفة تراكمية تحتاج إدارة |

## 8. ملخص أفضل الممارسات

- ابنِ بيئة معزولة منظّمة قبل كتابة أي كود.
- تحقّق دائمًا من توفر GPU وصحة التثبيت عبر سكربت تحقق مُخصَّص.
- اضبط البذرة العشوائية في كل تجربة منذ البداية.
- استخدم بنية مشروع منظمة (src/configs/data منفصلة) منذ أول يوم.

## 9. أسئلة مقابلات

**س: لماذا تُضبَط البذرة العشوائية (`seed`) في تجارب التعلّم الآلي، وما حدودها؟**

**ج**: ضبط البذرة يضمن أن كل مصادر العشوائية (تهيئة الأوزان، ترتيب البيانات، Dropout) تُعيد إنتاج نفس التسلسل في كل تشغيل، مما يسمح بمقارنة عادلة بين التجارب (هل التحسّن ناتج عن تغيير حقيقي أم صدفة؟) وتشخيص الأخطاء بشكل حتمي. لكن حدودها: على GPU، بعض العمليات (مثل `atomicAdd` في بعض عمليات التجميع المتوازية) غير حتمية تمامًا حتى مع بذرة ثابتة بسبب ترتيب تنفيذ الخيوط المتوازية، لذا `torch.backends.cudnn.deterministic=True` ضروري لتقليل هذا لكنه قد يُبطئ التنفيذ قليلًا.

**س: ما الفرق العملي بين FP32 وFP16/BFloat16 في سياق تدريب الشبكات العصبية؟**

**ج**: FP32 يمتلك دقة أعلى (23 بت للجزء الكسري) لكنه يستهلك ذاكرة مضاعفة وحوسبة أبطأ. FP16 يُقلّل الذاكرة والحوسبة للنصف لكن مداه الديناميكي ضيق جدًا (قد يُسبب Overflow/Underflow أثناء التدريب). BFloat16 يحل هذه المشكلة بالحفاظ على نفس عدد بتات الأس (exponent) مثل FP32 (مدى ديناميكي واسع مطابق) لكن بدقة كسرية أقل، مما يجعله الخيار المفضل في تدريب النماذج الكبيرة حديثًا (مزيج Mixed Precision Training غالبًا: BFloat16 للحسابات، FP32 لتراكم التدرجات الحساسة).

## 10. تمرين عملي

أنشئ بيئة Python كاملة باتّباع الخطوات أعلاه، شغّل `verify_environment()`، ثم عدّل `compare_precision_performance` لاختبار BFloat16 أيضًا وقارن الزمن والذاكرة بين الأنواع الثلاثة.

## 11. مراجع للتعمّق

- وثائق PyTorch الرسمية — قسم Reproducibility
- NVIDIA Mixed Precision Training Guide
- IEEE 754 Standard for Floating-Point Arithmetic

---

**السابق:** —
**الفهرس:** [فهرس الكتاب](../index.md)
**التالي:** [الفصل 2: الأسس الرياضية للتعلم العميق](ch02-mathematics.md)

> 📅 آخر تحديث: 2026-10-29 · ✍️ كتاب *إتقان المحوّلات والنماذج اللغوية الكبيرة*
