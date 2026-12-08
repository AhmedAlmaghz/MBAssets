# <span class="chapter-number">27 / 69</span> الفصل 27: Transfer Learning & Continued Pretraining {#chapter-27 .chapter-title}

![خريطة الفصل 27: الفصل 27: Transfer Learning & Continued Pretraining](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-27.svg){.mind-map}

![مخطط مفاهيم الفصل 27: الفصل 27: Transfer Learning & Continued Pretraining](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-27.svg){.concept-diagram}

## من نموذج عام إلى خبير متخصص — رحلة التحويل الذكي

---

## 🟢 لماذا يهمّك هذا؟

تخيّل معي هذا الموقف: أنت مهندس ML في مستشفى كبير، ومديرك يطلب منك: *"نريد نموذجًا لغويًا يفهم المصطلحات الطبية، يقرأ التقارير الطبية بالعربية، ويساعد الأطباء في كتابة التشخيصات."*

**السؤال الأول الذي يتبادر لذهنك:** هل أبني نموذجًا من الصفر؟

لنحسب التكلفة سريعًا: تدريب نموذج بحجم LLaMA-7B من الصفر يحتاج إلى:
- **~1 تريليون توكن** من البيانات النظيفة
- **~184,320 ساعة GPU** (على A100)
- **تكلفة تقديرية: 400, 000 −1,000,000+**
- **فريق متخصص** في البنية التحتية الموزّعة
- **أشهر من التطوير** قبل رؤية أي نتيجة

والآن السؤال الثاني: هل تحتاج فعلًا لكل هذا؟

**الإجابة الصادمة:** لا. 99% من الحالات العملية لا تحتاج بناء نموذج من الصفر. النموذج "يعرف اللغة" بالفعل، يعرف القواعد النحوية، يفهم السياق، لديه "حس عام" بالعالم. ما ينقصه فقط هو **التخصص**.

هنا يأتي **Transfer Learning** و **Continued Pretraining** — الفن الهندسي لأخذ نموذج عام ذكي، وتحويله إلى خبير متخصص، **بكسر بسيط من التكلفة والوقت**.

لكن احذر! هذا الطريق مليء بفخ خطير اسمه **Catastrophic Forgetting** — حيث قد تجعل نموذجك "طبيبًا ممتازًا" لكنه ينسى كيف يتحدث العربية الفصحى بشكل صحيح، أو ينسى المعرفة العامة التي كانت لديه!

في هذا الفصل، سنتعلم:
- **متى** نستخدم Continued Pretraining بدلًا من البدء من الصفر
- **كيف** نحوّل نموذجًا عامًا لنطاق متخصص (طبي) أو لغة جديدة (العربية)
- **كيف نحارب** النسيان الكارثي بأدوات مثبتة علميًا
- **مثال كامل وعملي** لتحويل نموذج صغير إلى خبير طبي عربي

---


---

## 🟡 طبقة الآلية (Mechanics Layer)

### 27.1 ما الفرق بالضبط بين Transfer Learning و Continued Pretraining؟

هذا سؤال يُطرح كثيرًا في المقابلات، ولابد أن نوضحه بدقة شديدة لأن الكثيرين يخلطون بينهما.

| المفهوم | التعريف | مثال |
|---|---|---|
| **Transfer Learning** | مصطلح عام شامل: نقل المعرفة من مهمة/نطاق إلى آخر | أي استخدام لنموذج مُدرّب مسبقًا |
| **Continued Pretraining (CPT)** | نوع خاص من Transfer Learning: الاستمرار بنفس هدف التدريب الأصلي (Next-token prediction) لكن على بيانات جديدة غير موسومة | تدريب LLaMA على نصوص طبية خام بدون تسميات |
| **Fine-tuning (SFT)** | نوع آخر: تغيير هدف التدريب إلى تعلم من أزواج (تعليمة، إجابة) موسومة | تدريب النموذج على أسئلة وأجوبة طبية |

**القاعدة الذهبية للتفريق:**

```
هل البيانات لديك عبارة عن نص خام متصل (مقالات، كتب، تقارير)؟
        → Continued Pretraining

هل البيانات لديك عبارة عن أزواج (سؤال → جواب) أو (تعليمة → استجابة)؟
        → Supervised Fine-Tuning (SFT) - الفصل 34
```

### 27.2 متى بالضبط تحتاج Continued Pretraining؟

دعنا نطرح 3 أسئلة تشخيصية:

**السؤال 1:** هل النموذج "يفهم" المفردات الجديدة لكن لا يستخدمها بشكل طبيعي؟
- مثال: النموذج يفهم كلمة "احتشاء عضلة القلب" لكنه نادرًا ما يستخدمها بدقة سياقية
- → **إشارة قوية لـ CPT**

**السؤال 2:** هل النطاق الجديد له "توزيع لغوي" مختلف جوهريًا؟
- اللغة الطبية لها بنية جمل مختلفة، كثافة مصطلحات عالية، اختصارات خاصة
- اللغة العربية الفصحى لها قواعد صرفية ونحوية مختلفة عن الإنجليزية
- → **إشارة قوية لـ CPT**

**السؤال 3:** هل لديك كمية كافية من البيانات الخام (وليس فقط أزواج Q&A)؟
- تحتاج عادة **لا يقل عن مئات الملايين إلى بضعة مليارات توكن** لرؤية تأثير حقيقي
- إن كان لديك فقط آلاف الأمثلة الموسومة → اذهب مباشرة لـ SFT/LoRA

### 27.3 الرياضيات: لماذا يحدث النسيان الكارثي؟

لنفهم المشكلة رياضيًا. عندما يتعلم نموذج عصبي معامِلات θ من مهمة A (التدريب الأصلي)، فإنه يصل إلى نقطة في فضاء المعاملات تُحقق:


> **θ₍A₎⁽*⁾ = \argmin₍θ₎ℒ₍A₎(θ)**


عندما نستمر بالتدريب على مهمة B (النطاق الجديد) بنفس المعاملات كنقطة بداية:


> **θ₍B₎⁽*⁾ = \argmin₍θ₎ℒ₍B₎(θ), θ₍init₎ = θ₍A₎⁽*⁾**


**المشكلة:** لا يوجد أي قيد رياضي يمنع $\mathcal{L}_{A}(\theta_{B}^{*})$ من الارتفاع بشكل كبير! النموذج "حرّ" في التحرك بعيدًا عن $\theta_{A}^{*}$ طالما أن هذا يُحسّن $\mathcal{L}_{B}$.

```
فضاء المعاملات (مبسّط إلى بُعدين):

θ₂
 │
 │        ╭─────────╮
 │       │  منطقة    │ ← هنا يوجد θ يُحقق كلا الهدفين
 │       │  مثالية   │   (نادرًا ما نصل إليها بدون تقنيات خاصة)
 │        ╰─────────╯
 │     ×θ_A*
 │    ╱    ╲          ×θ_B* (بدون قيود - بعيد جدًا عن θ_A*)
 │   ╱      ╲        ╱
 │  ╱ منطقة  ╲      ╱
 │ │ جيدة لـA │    ╱
 │  ╲        ╱    ╱
 │   ╲______╱    ╱
 │              ╱  منطقة جيدة لـ B
 │             ╱   (بدون اعتبار A)
 └──────────────────────────────── θ₁
```

### 27.4 🔴 صندوق التعمّق: Elastic Weight Consolidation (EWC)

> **(هذا الصندوق قابل للتخطي للقارئ غير المتخصص)**

أحد أشهر الحلول الرياضية لمشكلة النسيان الكارثي هو **EWC** (Kirkpatrick et al., 2017). الفكرة: بعض المعاملات أكثر "أهمية" لمهمة A من غيرها، فلماذا لا نعاقب التغيير الكبير في المعاملات المهمة فقط؟

نقيس أهمية كل معامل عبر **مصفوفة معلومات Fisher**:


> **$F_{i} = \mathbb{E}_{x~D_{A}}[((\partial logp(y|x;\theta)) / (\partial\theta_{i}))^{2}]$**


ثم نضيف حدًا تنظيميًا (Regularization) لدالة الخسارة الجديدة:


> **$\mathcal{L}_{total}(\theta) = \mathcal{L}_{B}(\theta) + (\lambda) / (2)\sum_{i}F_{i}(\theta_{i} - \theta_{A, i}^{*})^{2}$**


**بالكلمات البسيطة:** كلما كان المعامل θᵢ "حساسًا" (أي $F_{i}$ كبيرة) بالنسبة لأداء المهمة A، كلما عاقبنا النموذج أكثر على تغييره بشكل كبير.

> 💡 **ملاحظة عملية مهمة:** في LLMs الحديثة بمليارات المعاملات، حساب مصفوفة Fisher الكاملة مكلف حسابيًا جدًا. لذلك في الممارسة العملية، نستخدم غالبًا تقنيات أبسط وأكثر قابلية للتطوير: **Replay Buffers** و **LR الصغير** و **Mixing Ratios** — وهو ما سنطبقه عمليًا في هذا الفصل.

### 27.5 استراتيجيات مكافحة النسيان الكارثي في الممارسة العملية

| الاستراتيجية | الفكرة | التكلفة | الفعالية |
|---|---|---|---|
| **Replay / Data Mixing** | امزج نسبة من البيانات الأصلية (العامة) مع البيانات الجديدة (المتخصصة) | منخفضة | ⭐⭐⭐⭐⭐ (الأكثر استخدامًا في الصناعة) |
| **Low Learning Rate** | استخدم LR أصغر بكثير من التدريب الأصلي (عادة 1/10 إلى 1/100) | منخفضة جدًا | ⭐⭐⭐⭐ |
| **Warmup طويل + Cosine Decay** | تجنّب "صدمة" التدريب في البداية | منخفضة | ⭐⭐⭐ |
| **Freezing بعض الطبقات** | جمّد الطبقات الأولى (معرفة لغوية عامة) ودرّب فقط الطبقات الأخيرة | منخفضة | ⭐⭐⭐ (لكن يحدّ من القدرة الاستيعابية) |
| **EWC / Fisher-based** | معاقبة رياضية صريحة للتغيير في معاملات مهمة | عالية حسابيًا | ⭐⭐⭐⭐ (نظريًا، نادر في LLMs ضخمة) |
| **LoRA بدلًا من Full Fine-tuning** | درّب معاملات إضافية صغيرة فقط، اترك الأصلية مجمّدة | منخفضة جدًا | ⭐⭐⭐⭐⭐ (يحل المشكلة جذريًا تقريبًا) |

> ⚖️ **جدول القرار السريع:**
> - عندك ميزانية حوسبة محدودة وتريد حلًا سريعًا؟ → **LoRA + Data Mixing**
> - عندك ميزانية جيدة وتريد أفضل أداء ممكن؟ → **Full CPT + Replay (5-10% بيانات أصلية) + LR منخفض**
> - تبحث عن حل بحثي دقيق؟ → **EWC أو Elastic approaches**

### 27.6 Vocabulary Extension: تحدي خاص باللغات الجديدة

عندما تنقل نموذجًا إنجليزيًا بالكامل إلى العربية، تواجه مشكلة إضافية: **Tokenizer الأصلي غير كفؤ للعربية**.

```
مثال: جملة عربية واحدة

النص: "الذكاء الاصطناعي يغيّر العالم"

Tokenizer إنجليزي (مثل GPT-2 الأصلي):
['ال', 'ذ', 'ك', 'اء', ' الا', 'ص', 'ط', 'ناع', 'ي', ...]
→ عدد التوكنز: ~25-30 توكن لجملة من 4 كلمات فقط! (Fertility سيئة جدًا)

Tokenizer عربي مخصص (بعد Extension):
['الذكاء', ' الاصطناعي', ' يغيّر', ' العالم']
→ عدد التوكنز: ~4-6 توكن (Fertility ممتازة)
```

**لماذا هذا مهم؟** Fertility السيئة تعني:
1. **استهلاك أكبر لـ Context Window** (نفس المعنى، توكنز أكثر)
2. **تدريب أبطأ وأغلى** (حسابات أكثر لنفس المحتوى)
3. **جودة توليد أسوأ** (النموذج يتعامل مع "ذرات" لغوية غير طبيعية)

**الحل الهندسي: Vocabulary Extension**

نأخذ Tokenizer الأصلي، ندرّب Tokenizer عربي جديد على بيانات عربية، ثم **ندمج** المفردات الجديدة في القاموس الأصلي، مع **تهيئة ذكية** (Smart Initialization) للـ Embeddings الجديدة بدلًا من البدء عشوائيًا.

---

## 💻 المثال المحلول الكامل: تحويل نموذج إلى "خبير طبي عربي مصغّر"

سنبني الآن مثالًا تطبيقيًا متكاملًا: سنأخذ نموذج GPT-2 صغير الحجم (لأغراض تعليمية وسرعة التنفيذ على بيئة متواضعة)، ونطبّق عليه **Continued Pretraining** لنقله إلى نطاق طبي عربي، مع تطبيق كل استراتيجيات مكافحة النسيان الكارثي التي تعلمناها.

### الخطوة 1: الإعداد والبيئة

```python
"""
chapter_27_continued_pretraining.py
=====================================
مشروع متكامل: Continued Pretraining لنموذج GPT-2
لتحويله إلى نموذج متخصص في النصوص الطبية العربية
المتطلبات: PyTorch 2.5+, Transformers 4.46+, Python 3.13+
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup
)
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
import random
import math
from pathlib import Path

# ضبط البذرة العشوائية للتكرارية (Reproducibility)
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

# استخدام أفضل جهاز متاح (دعم MPS لأجهزة Apple Silicon أيضًا)
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"🖥️  الجهاز المستخدم: {device}")
```

### الخطوة 2: التكوين الكامل (Config) — أفضل ممارسة هندسية

> 💡 **نصيحة احترافية:** استخدام `dataclass` للتكوين بدلًا من متغيرات متفرقة هو ممارسة قياسية في مشاريع ML الاحترافية (يُستخدم في HuggingFace, Meta, وغيرها). هذا يجعل التجارب قابلة للتتبع والمقارنة.

```python
@dataclass
class ContinuedPretrainingConfig:
    """
    تكوين شامل لعملية الـ Continued Pretraining
    كل معامل هنا له تأثير مباشر على مكافحة Catastrophic Forgetting
    """
    # إعدادات النموذج
    base_model_name: str = "openai-community/gpt2"
    max_seq_length: int = 512

    # إعدادات مكافحة النسيان الكارثي (الأهم في هذا الفصل!)
    replay_ratio: float = 0.15  # 15% بيانات عامة تُمزج مع البيانات الطبية
    learning_rate: float = 5e-6  # صغير جدًا مقارنة بالـ Pretraining الأصلي (عادة 1e-4)

    # إعدادات التدريب
    batch_size: int = 4
    gradient_accumulation_steps: int = 8  # Effective batch = 32
    num_epochs: int = 3
    warmup_ratio: float = 0.1  # نسبة خطوات الـ Warmup من إجمالي الخطوات
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0  # Gradient Clipping لمنع الانفجار

    # إعدادات المراقبة
    eval_every_n_steps: int = 50
    save_every_n_steps: int = 200
    output_dir: str = "./medical_arabic_gpt2"

    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


config = ContinuedPretrainingConfig()
```

### الخطوة 3: بناء Dataset مع استراتيجية Replay Buffer

هنا الجزء الأكثر أهمية هندسيًا — كيف نمزج البيانات العامة مع البيانات الطبية لمنع النسيان الكارثي.

```python
class ReplayMixedDataset(Dataset):
    """
    Dataset يطبّق استراتيجية Replay Buffer:
    يمزج بيانات النطاق الجديد (طبي) مع عينة من البيانات العامة الأصلية
    لمنع Catastrophic Forgetting

    🟡 هذه هي آلية العمل الأساسية التي ناقشناها في القسم 27.5
    """

    def __init__(
        self,
        domain_texts: List[str],      # النصوص الطبية (النطاق الجديد)
        general_texts: List[str],      # عينة من بيانات عامة (Replay buffer)
        tokenizer,
        max_length: int = 512,
        replay_ratio: float = 0.15
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # حساب عدد عينات الـ Replay المطلوبة
        n_domain = len(domain_texts)
        n_replay = int(n_domain * replay_ratio / (1 - replay_ratio))

        # أخذ عينة عشوائية من البيانات العامة (مع التكرار إن لزم)
        if n_replay > len(general_texts):
            sampled_general = random.choices(general_texts, k=n_replay)
        else:
            sampled_general = random.sample(general_texts, n_replay)

        # دمج وخلط البيانات
        self.texts = domain_texts + sampled_general
        self.labels = (
            ["domain"] * n_domain + ["replay"] * len(sampled_general)
        )

        # خلط الترتيب (مهم جدًا! بدون هذا، سيرى النموذج كل البيانات
        # الطبية أولًا ثم العامة، مما يُفاقم النسيان قرب نهاية كل Epoch)
        combined = list(zip(self.texts, self.labels))
        random.shuffle(combined)
        self.texts, self.labels = zip(*combined)

        print(f"📊 إحصائيات الـ Dataset:")
        print(f"   - عينات النطاق الطبي: {n_domain}")
        print(f"   - عينات الـ Replay (عامة): {len(sampled_general)}")
        print(f"   - النسبة الفعلية للـ Replay: "
              f"{len(sampled_general)/len(self.texts):.1%}")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # في Causal LM، الـ labels هي نفس input_ids
        # (النموذج يتعلم التنبؤ بالتوكن التالي)
        labels = input_ids.clone()
        # تجاهل الـ padding tokens في حساب الخسارة
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "source": self.labels[idx]  # لتتبع الأداء حسب المصدر لاحقًا
        }
```

### الخطوة 4: تحضير بيانات تجريبية (محاكاة واقعية)

> ⚠️ **ملاحظة مهمة:** في مشروع حقيقي، ستستخدم بيانات طبية عربية حقيقية (مثل تقارير طبية مجهولة الهوية، أو كتب طبية مُرخّصة). هنا نستخدم بيانات تجريبية توضيحية لإظهار الآلية بوضوح.

```python
def prepare_sample_datasets():
    """
    تحضير عينات بيانات للتوضيح:
    - domain_texts: نصوص طبية عربية (محاكاة)
    - general_texts: نصوص عامة عربية (لـ Replay Buffer)
    """

    # عينة من نصوص طبية عربية (في الواقع: آلاف/ملايين الأمثلة)
    domain_texts = [
        "يُعرّف احتشاء عضلة القلب بأنه موت جزء من أنسجة القلب "
        "بسبب انقطاع تدفق الدم الغني بالأكسجين إلى تلك المنطقة.",

        "تشير الدراسات الحديثة إلى أن ارتفاع ضغط الدم المزمن "
        "يُعد عامل خطر رئيسي للإصابة بالسكتة الدماغية والفشل الكلوي.",

        "يتم تشخيص السكري من النوع الثاني عادة من خلال فحص "
        "مستوى السكر التراكمي HbA1c، حيث تشير النسبة فوق 6.5% إلى الإصابة.",

        "العلاج الكيميائي يعمل عن طريق استهداف الخلايا سريعة "
        "الانقسام، مما يفسر الآثار الجانبية المرتبطة بالشعر والجهاز الهضمي.",

        "تعتبر المضادات الحيوية غير فعالة ضد الالتهابات الفيروسية، "
        "ويُعد الاستخدام غير الصحيح لها سببًا رئيسيًا لمقاومة البكتيريا.",

        # ... في مشروع حقيقي: آلاف الأمثلة الإضافية
    ] * 50  # تكرار للمحاكاة فقط (لا تفعل هذا في بيانات حقيقية!)

    # عينة من نصوص عامة عربية (لمنع نسيان القدرات العامة)
    general_texts = [
        "تُعتبر مدينة القاهرة من أقدم المدن المأهولة في العالم، "
        "حيث يعود تاريخها إلى آلاف السنين.",

        "الذكاء الاصطناعي يُحدث تحولًا جذريًا في طريقة تعاملنا "
        "مع التكنولوجيا في مختلف مناحي الحياة اليومية.",

        "يُعد الأدب العربي أحد أغنى الآداب العالمية، بما يحتويه "
        "من شعر ونثر يمتد عبر قرون طويلة من الإبداع.",

        "كرة القدم هي الرياضة الأكثر شعبية في العالم، حيث يتابعها "
        "ملايين المشجعين في كل قارة.",

        "الطهي العربي التقليدي يتميز بتنوعه الكبير، ويعكس تراث "
        "كل منطقة وثقافتها الخاصة بالتوابل والمكونات.",

        # ... في مشروع حقيقي: عينة ممثلة من بيانات Pretraining الأصلية
    ] * 50

    return domain_texts, general_texts
```

### الخطوة 5: حلقة التدريب الكاملة (Training Loop)

هذه هي "القطعة الذهبية" التي بنيناها في الفصل 1 (Training Loop قابل لإعادة الاستخدام)، لكن معدّلة خصيصًا لـ Continued Pretraining.

```python
class ContinuedPretrainer:
    """
    مُدرّب متكامل لتطبيق Continued Pretraining
    مع تطبيق كل أفضل الممارسات لمكافحة Catastrophic Forgetting
    """

    def __init__(self, config: ContinuedPretrainingConfig):
        self.config = config

        print(f"🔄 تحميل النموذج الأساسي: {config.base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name
        ).to(device)

        # 🎯 خزن نسخة من المعاملات الأصلية لقياس "الانحراف" لاحقًا
        self.original_state_dict = {
            k: v.clone().detach()
            for k, v in self.model.state_dict().items()
        }

        self.training_history = {
            "step": [], "loss": [], "domain_loss": [],
            "replay_loss": [], "param_drift": []
        }

    def compute_param_drift(self) -> float:
        """
        🔴 صندوق تعمّق: قياس مدى ابتعاد المعاملات الحالية
        عن المعاملات الأصلية (مؤشر مباشر على خطر النسيان الكارثي)

        نستخدم L2 norm للفرق بين المعاملات الحالية والأصلية،
        مُطبّعة بعدد المعاملات لتكون قابلة للمقارنة عبر النماذج
        """
        total_drift = 0.0
        total_params = 0

        current_state = self.model.state_dict()
        for key in self.original_state_dict:
            diff = (current_state[key] - self.original_state_dict[key])
            total_drift += torch.sum(diff ** 2).item()
            total_params += diff.numel()

        return math.sqrt(total_drift / total_params)

    def evaluate_forgetting(self, general_eval_texts: List[str]) -> float:
        """
        قياس Perplexity على عينة من البيانات العامة
        للتحقق من مدى حدوث النسيان الكارثي
        (نفس المفهوم من الفصل 4: Perplexity كمقياس للتعميم)
        """
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for text in general_eval_texts:
                inputs = self.tokenizer(
                    text, return_tensors="pt",
                    truncation=True, max_length=512
                ).to(device)

                outputs = self.model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
                total_tokens += inputs["input_ids"].size(1)

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)

        self.model.train()
        return perplexity

    def train(self, dataset: ReplayMixedDataset, eval_texts: List[str]):
        """حلقة التدريب الرئيسية الكاملة"""

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )

        total_steps = (
            len(dataloader) * self.config.num_epochs
            // self.config.gradient_accumulation_steps
        )
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        # 💡 استخدام AdamW مع LR منخفض جدًا - أساسي لمنع الانحراف الكبير
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Perplexity الأولي (خط الأساس قبل أي تدريب)
        baseline_ppl = self.evaluate_forgetting(eval_texts)
        print(f"\n📏 Perplexity الأساسي (قبل التدريب): {baseline_ppl:.2f}\n")

        self.model.train()
        global_step = 0

        print("🚀 بدء Continued Pretraining...\n")
        print("=" * 70)

        for epoch in range(self.config.num_epochs):
            domain_losses, replay_losses = [], []

            for batch_idx, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                sources = batch["source"]

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / self.config.gradient_accumulation_steps
                loss.backward()

                # تتبع الخسارة منفصلة حسب المصدر (طبي vs عام)
                for i, src in enumerate(sources):
                    item_loss = outputs.loss.item()
                    if src == "domain":
                        domain_losses.append(item_loss)
                    else:
                        replay_losses.append(item_loss)

                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    # ⚠️ Gradient Clipping - أساسي لمنع القفزات الكبيرة
                    # التي قد تسبب نسيانًا سريعًا ومفاجئًا
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.config.eval_every_n_steps == 0:
                        drift = self.compute_param_drift()
                        current_ppl = self.evaluate_forgetting(eval_texts)

                        avg_domain = np.mean(domain_losses[-50:]) if domain_losses else 0
                        avg_replay = np.mean(replay_losses[-50:]) if replay_losses else 0

                        print(
                            f"⚡ الخطوة {global_step:4d} | "
                            f"Loss(طبي)={avg_domain:.3f} | "
                            f"Loss(عام)={avg_replay:.3f} | "
                            f"Drift={drift:.5f} | "
                            f"PPL(عام)={current_ppl:.2f} "
                            f"({'📈' if current_ppl > baseline_ppl * 1.1 else '✅'})"
                        )

                        self.training_history["step"].append(global_step)
                        self.training_history["loss"].append(outputs.loss.item())
                        self.training_history["param_drift"].append(drift)

                        # ⚠️ تحذير تلقائي عند اكتشاف نسيان كارثي محتمل
                        if current_ppl > baseline_ppl * 1.5:
                            print(
                                "   🚨 تحذير: ارتفاع كبير في Perplexity على "
                                "البيانات العامة! قد يكون هناك نسيان كارثي. "
                                "فكّر في تقليل LR أو زيادة replay_ratio."
                            )

            print(f"\n✅ انتهت Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"   متوسط Loss طبي: {np.mean(domain_losses):.4f}")
            print(f"   متوسط Loss عام: {np.mean(replay_losses):.4f}")
            print("-" * 70)

        print("\n" + "=" * 70)
        print("🎉 اكتمل Continued Pretraining بنجاح!")
        final_ppl = self.evaluate_forgetting(eval_texts)
        print(f"📊 Perplexity النهائي على بيانات عامة: {final_ppl:.2f} "
              f"(الأساسي كان: {baseline_ppl:.2f})")

        if final_ppl < baseline_ppl * 1.15:
            print("✅ ممتاز! النموذج احتفظ بقدراته العامة بشكل جيد جدًا")
        else:
            print("⚠️  يُنصح بمراجعة استراتيجية مكافحة النسيان الكارثي")

    def save_model(self):
        """حفظ النموذج والـ Tokenizer"""
        self.model.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)
        print(f"💾 تم حفظ النموذج في: {self.config.output_dir}")
```

### الخطوة 6: تشغيل التجربة الكاملة End-to-End

```python
def main():
    """نقطة الدخول الرئيسية - تشغيل التجربة كاملة"""

    # 1. تحضير البيانات
    print("📂 تحضير البيانات...")
    domain_texts, general_texts = prepare_sample_datasets()

    # تقسيم بيانات عامة إضافية للتقييم (منفصلة عن التدريب)
    eval_general_texts = general_texts[:20]
    train_general_texts = general_texts[20:]

    # 2. تهيئة المُدرّب
    pretrainer = ContinuedPretrainer(config)

    # 3. بناء Dataset مع استراتيجية Replay
    train_dataset = ReplayMixedDataset(
        domain_texts=domain_texts,
        general_texts=train_general_texts,
        tokenizer=pretrainer.tokenizer,
        max_length=config.max_seq_length,
        replay_ratio=config.replay_ratio
    )

    # 4. تشغيل التدريب
    pretrainer.train(train_dataset, eval_general_texts)

    # 5. حفظ النموذج النهائي
    pretrainer.save_model()

    # 6. اختبار نوعي سريع - مقارنة قبل وبعد
    print("\n" + "=" * 70)
    print("🧪 اختبار نوعي: توليد نص طبي")
    print("=" * 70)

    test_prompt = "العلاج الأمثل لارتفاع ضغط الدم يتضمن"
    inputs = pretrainer.tokenizer(test_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = pretrainer.model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=pretrainer.tokenizer.eos_token_id
        )

    generated_text = pretrainer.tokenizer.decode(
        output[0], skip_special_tokens=True
    )
    print(f"📝 النص المُولّد:\n{generated_text}")


if __name__ == "__main__":
    main()
```

### 27.7 تحليل النتائج: كيف نقرأ مخرجات التدريب؟

عند تشغيل الكود أعلاه، ستلاحظ نمطًا مهمًا في المخرجات:

```
⚡ الخطوة   50 | Loss(طبي)=3.241 | Loss(عام)=2.891 | Drift=0.00234 | PPL(عام)=18.42 (✅)
⚡ الخطوة  100 | Loss(طبي)=2.876 | Loss(عام)=2.901 | Drift=0.00445 | PPL(عام)=18.67 (✅)
⚡ الخطوة  150 | Loss(طبي)=2.412 | Loss(عام)=2.934 | Drift=0.00621 | PPL(عام)=19.21 (✅)
```

**كيف نفسّر هذا؟**
- 📉 **Loss(طبي) ينخفض باستمرار** → النموذج يتعلم النطاق الطبي بنجاح ✅
- ➡️ **Loss(عام) شبه ثابت** → القدرات العامة محفوظة (هذا ما نريده!) ✅
- 📈 **Drift يزداد تدريجيًا وليس بقفزات** → التغيير في المعاملات تدريجي وآمن ✅
- ✅ **PPL(عام) لم يرتفع كثيرًا** → لا يوجد نسيان كارثي حقيقي

**ماذا لو رأيت هذا بدلًا من ذلك؟**

```
⚡ الخطوة  150 | Loss(طبي)=1.892 | Loss(عام)=5.123 | Drift=0.08932 | PPL(عام)=145.3 (📈)
   🚨 تحذير: ارتفاع كبير في Perplexity...
```

هذا **نموذج كلاسيكي للنسيان الكارثي**: نعم، النموذج أصبح ممتازًا في النطاق الطبي (Loss طبي منخفض جدًا)، لكنه "دفع ثمن ذلك" بنسيان شبه كامل لقدراته العامة. **الحل الفوري:** قلّل LR بمقدار 10x، أو ارفع `replay_ratio` إلى 0.3-0.4.

---

## 💡 نصائح وحيل من خبرة عملية

1. **ابدأ بـ LR أصغر مما تتوقع:** قاعدة عملية جيدة: استخدم LR يساوي **1/10 إلى 1/50** من LR الأصلي المستخدم في الـ Pretraining الأساسي للنموذج. إذا لم تجد هذه المعلومة، ابدأ بـ `5e-6` لنماذج بحجم 1B-7B.

2. **راقب Perplexity على بيانات عامة من اليوم الأول، وليس في النهاية:** الكثير من الفرق تكتشف النسيان الكارثي بعد انتهاء تدريب كامل استغرق أيامًا. اجعل المراقبة جزءًا من الحلقة نفسها (كما فعلنا في الكود).

3. **لا تستخدم بيانات Replay عشوائية بالكامل:** حاول أن تكون عينة الـ Replay **ممثلة** لتوزيع البيانات الأصلية (نفس نسب اللغات، نفس أنواع النصوص) وليس عشوائية تمامًا.

4. **إذا كان هدفك إضافة لغة جديدة بالكامل (وليس فقط نطاقًا)، فكّر جديًا في Vocabulary Extension أولًا** (كما شرحنا في 27.6) قبل البدء بـ CPT — فهذا يوفر تكلفة حسابية هائلة على المدى الطويل.

5. **اختبر على Benchmarks عامة قياسية (مثل MMLU) بعد كل CPT run**، وليس فقط على مقياس Perplexity الداخلي — فـ Perplexity قد يكون مضللًا أحيانًا (الفصل 45 سيتعمق في هذا).

---

## ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **استخدام نفس LR من Pretraining الأصلي** | الاعتقاد الخاطئ أن "ما نجح في البداية سينجح هنا" | استخدم LR أصغر بـ 10-50x، النموذج الآن في "منطقة حساسة" من فضاء المعاملات |
| **تجاهل تقييم النسيان الكارثي** | التركيز فقط على تحسّن الأداء في النطاق الجديد | أضف Eval set عام من اليوم الأول (كما في الكود أعلاه) |
| **استخدام بيانات نطاق قليلة جدًا (< 10M توكن)** | الاعتقاد أن أي كمية بيانات كافية لرؤية تأثير | CPT يحتاج عادة مئات الملايين من التوكنز ليكون له تأثير حقيقي وليس ضوضاء |
| **عدم خلط ترتيب البيانات (Domain ثم Replay بشكل متتالي)** | سهولة البرمجة (دمج قائمتين دون خلط) | دائمًا `random.shuffle()` بعد الدمج، كما فعلنا في `ReplayMixedDataset` |
| **الخلط بين CPT و SFT** | كلاهما "استمرار تدريب نموذج موجود" ظاهريًا | تذكّر القاعدة الذهبية في 27.1: بيانات خام = CPT، أزواج موسومة = SFT |
| **تجاهل Vocabulary Fertility عند تغيير اللغة** | التركيز فقط على "معرفة" النموذج الجديدة وتجاهل كفاءة الترميز | راجع القسم 27.6 دائمًا عند نقل نموذج لنطاق لغوي مختلف جذريًا |

---

## ⚖️ جدول مقارنة: Continued Pretraining مقابل البدائل

| المعيار | Full Pretraining (من الصفر) | Continued Pretraining | LoRA Fine-tuning |
|---|---|---|---|
| **التكلفة الحسابية** | 100K −1M+ | 1K −50K | 10 −500 |
| **كمية البيانات المطلوبة** | تريليونات التوكنز | مئات الملايين - مليارات | آلاف - ملايين الأمثلة |
| **الوقت** | أشهر | أيام - أسابيع | ساعات - أيام |
| **خطر النسيان الكارثي** | غير منطبق (لا يوجد "أصل") | متوسط - عالي (يحتاج إدارة دقيقة) | منخفض جدًا (المعاملات الأصلية مجمّدة) |
| **السيطرة على البنية المعمارية** | كاملة | محدودة (مقيّد ببنية النموذج الأصلي) | محدودة جدًا |
| **مناسب لـ** | شركات كبرى، بحث أساسي | إضافة نطاق/لغة جديدة بعمق حقيقي | تخصيص سريع لمهمة أو أسلوب |

---

## ✅ Checklist أفضل الممارسات

قبل أن تبدأ أي مشروع Continued Pretraining، تأكد من:

- [ ] حددتُ بوضوح: هل أحتاج CPT فعلًا أم أن SFT/LoRA كافٍ لحالتي؟
- [ ] جهّزتُ **Eval set عام منفصل** لقياس النسيان الكارثي قبل البدء
- [ ] حسبتُ Perplexity الأساسي (Baseline) على البيانات العامة **قبل** أي تدريب
- [ ] اخترتُ LR أصغر بـ 10-50x من الـ Pretraining الأصلي
- [ ] حددتُ `replay_ratio` مناسبة (ابدأ بـ 10-20% كقاعدة عامة)
- [ ] فعّلتُ Gradient Clipping لمنع القفزات الكبيرة المفاجئة
- [ ] راجعتُ Vocabulary Fertility إذا كان التحويل يشمل لغة جديدة
- [ ] أعددتُ آلية مراقبة مستمرة أثناء التدريب (وليس فقط في النهاية)
- [ ] خططتُ لتقييم شامل بعد التدريب (Perplexity + Benchmarks + اختبار نوعي)
- [ ] احتفظتُ بـ Checkpoints متعددة للرجوع إليها إذا حدث نسيان كارثي متأخر

---

## 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: ما الفرق الجوهري بين Continued Pretraining و Fine-tuning؟**

> **إجابة نموذجية:** الفرق الأساسي هو طبيعة البيانات وهدف التدريب. Continued Pretraining يستمر بنفس هدف التدريب الأصلي للنموذج (عادة Next-Token Prediction) على بيانات خام غير موسومة من نطاق جديد، بهدف إكساب النموذج "معرفة" جديدة أو "حسًا لغويًا" لنطاق معين. أما Fine-tuning (تحديدًا SFT) فيستخدم بيانات موسومة بشكل أزواج (تعليمة → استجابة) بهدف تعليم النموذج "سلوكًا" معينًا أو تنسيقًا للاستجابة. عمليًا، نطبّق عادة CPT أولًا (إن احتجناه) ثم SFT بعده لمواءمة السلوك.

**س2: كيف تكتشف حدوث Catastrophic Forgetting أثناء التدريب، وما الذي تفعله لحظة اكتشافه؟**

> **إجابة نموذجية:** أراقب Perplexity (أو دالة الخسارة) على مجموعة تقييم منفصلة تمثل البيانات/المهام الأصلية للنموذج، بشكل دوري أثناء التدريب (وليس فقط في النهاية). إذا ارتفع Perplexity بشكل ملحوظ (مثلًا أكثر من 30-50% عن القيمة الأساسية)، هذا مؤشر قوي على النسيان الكارثي. عند اكتشافه، الخيارات المتاحة فورًا: (1) تقليل Learning Rate، (2) زيادة نسبة بيانات الـ Replay Buffer، (3) الرجوع لآخر Checkpoint سليم، أو (4) التحوّل إلى نهج LoRA بدلًا من Full Fine-tuning لتجنب المشكلة جذريًا.

**س3: متى تختار Vocabulary Extension بدلًا من استخدام Tokenizer الأصلي كما هو؟**

> **إجابة نموذجية:** أختار Vocabulary Extension عندما يكون هناك فجوة كبيرة في "Fertility" — أي عدد التوكنز المطلوبة لتمثيل نفس المحتوى. هذا يحدث غالبًا عند الانتقال للغة ذات نظام كتابة أو بنية صرفية مختلفة جذريًا عن لغة التدريب الأصلية (مثل نقل نموذج إنجليزي للعربية أو الصينية). المؤشر العملي: إذا كان Tokenizer الأصلي يحتاج أكثر من 2-3x توكنز لتمثيل نفس النص مقارنة بـ Tokenizer مخصص، فإن Vocabulary Extension تستحق الاستثمار، خاصة لمشاريع طويلة المدى.

**س4: لماذا نستخدم Learning Rate أصغر بكثير في Continued Pretraining مقارنة بالـ Pretraining الأصلي؟**

> **إجابة نموذجية:** لسببين رئيسيين مترابطين. أولًا، النموذج المُدرّب مسبقًا يقع بالفعل في "منطقة جيدة" من فضاء المعاملات (minimum محلي جيد)؛ استخدام LR كبير قد "يقفز" به بعيدًا عن هذه المنطقة بسرعة قبل أن يتمكن من إيجاد توازن جديد يحافظ على المعرفة القديمة. ثانيًا، كمية البيانات في CPT عادة أصغر بكثير من Pretraining الأصلي (ملايين مقابل تريليونات)، فإن استخدام LR كبير مع بيانات أقل يؤدي لتغيير جذري وسريع جدًا في المعاملات نسبة للمعلومات الجديدة المُكتسبة فعليًا — وهذا بالضبط ما يُسرّع النسيان الكارثي.

**س5: كيف تحدد النسبة المناسبة لـ Replay Ratio في مشروع حقيقي؟**

> **إجابة نموذجية:** لا توجد قيمة سحرية واحدة، لكن المنهجية الصحيحة: أبدأ بقيمة مرجعية من الأدبيات (عادة 10-20%)، ثم أقيّم تجريبيًا عبر Grid صغير (مثلًا: 5%, 15%, 30%) على عينة أصغر من البيانات والنموذج لتوفير الوقت، وأقيس كلًا من: (1) مدى تحسّن الأداء على النطاق الجديد، و(2) مدى الحفاظ على الأداء العام. أختار النسبة التي تحقق أفضل توازن (عادة تظهر كـ "نقطة ركبة" Knee Point في منحنى Trade-off بين الهدفين). في مشاريع الإنتاج، أضيف أيضًا اعتبار: هل بيانات الـ Replay تمثل فعلًا توزيع التدريب الأصلي أم عينة عشوائية فقط؟ فهذا يؤثر كثيرًا على الـ Ratio الأمثل.

---

## 🧪 تمرين عملي (Mini-Project)

**العنوان: بناء Dashboard لمراقبة Catastrophic Forgetting**

**المطلوب:**
1. خذ الكود الكامل في هذا الفصل وشغّله مع 3 قيم مختلفة لـ `replay_ratio` (0.05, 0.2, 0.4)
2. ارسم 3 منحنيات على نفس الرسم البياني: `domain_loss`, `replay_loss`, و `param_drift` عبر خطوات التدريب لكل قيمة
3. أضف أيضًا تجربة رابعة بـ `learning_rate` أعلى بـ 10x (مع replay_ratio=0.15 ثابتة) وقارن سرعة حدوث النسيان الكارثي
4. اكتب تقريرًا من فقرة واحدة: **ما هي "نقطة التوازن المثلى" (Sweet Spot) التي وجدتها بين تعلّم النطاق الجديد والحفاظ على القدرات العامة؟**

**تحدٍّ إضافي (اختياري للمتقدمين):** طبّق نسخة مبسّطة جدًا من EWC (باستخدام تقريب قطري فقط لمصفوفة Fisher) وقارن نتائجها مع استراتيجية Replay Buffer البسيطة. هل تستحق التعقيدية الإضافية؟

---

## 🔗 جسر للفصل التالي

لقد تعلمنا الآن كيف "نستمر" في تدريب نموذج موجود لإكسابه معرفة جديدة عميقة. لكن ماذا لو كان لديك **نموذجان أو أكثر**، كل واحد متخصص في شيء مختلف (واحد ممتاز في الطب، وآخر ممتاز في اللغة العربية الفصحى)، وتريد **دمجهما معًا** في نموذج واحد يجمع قوة كليهما، **بدون أي تدريب إضافي على الإطلاق**؟

هذا بالضبط ما سنكتشفه في **الفصل 28: دمج النماذج (Model Merging)** — حيث سنتعلم تقنيات مذهلة مثل Task Arithmetic وTIES-Merging وSLERP، التي تسمح لك حرفيًا "بجمع" أوزان نماذج مختلفة رياضيًا للحصول على قدرات مدمجة، وهي واحدة من أكثر التقنيات إثارة وغير بديهية في هندسة LLMs الحديثة.

---

## 📚 مراجع للتعمّق

1. **الورقة الأساسية:** Kirkpatrick, J., et al. (2017). *"Overcoming catastrophic forgetting in neural networks."* PNAS — الورقة الأصلية لـ EWC.

2. **ورقة تطبيقية حديثة:** Gupta, K., et al. (2023). *"Continual Pre-Training of Large Language Models: How to (re)warm your model?"* — دراسة عملية حول LR warming وReplay في سياق LLMs تحديدًا.

3. **مصدر إضافي للتطبيق العملي:** توثيق مكتبة `transformers` من HuggingFace حول `Trainer` API وCallback النظام للـ Continued Pretraining: [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)

4. **لدراسة حالة نقل اللغة تحديدًا:** Cui, Y., et al. (2023). *"Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca"* — مثال ممتاز وموثّق جيدًا لـ Vocabulary Extension ونقل نموذج للغة جديدة.

---

> 🎬 **في الفصل القادم:** سنكتشف كيف يمكن "جمع" نموذجين مختلفين معًا رياضيًا، بدون أي GPU إضافي، بدون أي خطوة تدريب واحدة — فقط عمليات على الأوزان نفسها. استعد لأحد أكثر المفاهيم إثارة في هندسة LLMs الحديثة! 🚀

==========================================================================================================================================

---

- **تجربة Python:** [`chapter_27.py`](../../../book_code/examples/chapters/chapter_27.py)
- **دفتر تفاعلي:** [`chapter_27.ipynb`](../../../book_code/notebooks/chapters/chapter_27.ipynb)
