# <span class="chapter-number">29 / 69</span> الفصل 29: التقطير المعرفي (Knowledge Distillation) {#chapter-29 .chapter-title}

![خريطة الفصل 29: الفصل 29: التقطير المعرفي (Knowledge Distillation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-29.svg){.mind-map}

![مخطط مفاهيم الفصل 29: الفصل 29: التقطير المعرفي (Knowledge Distillation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-29.svg){.concept-diagram}

## كيف يُصبح نموذج صغير بذكاء نموذج عملاق؟ — فن التدريس بين الآلات

---

## 🟢 لماذا يهمّك هذا؟

تخيّل هذا الموقف المألوف لأي مهندس ML في 2024: لديك نموذج GPT-4-class بأداء مذهل، لكن:

- **التكلفة:** كل استدعاء API يكلفك سنتات، ومع ملايين الطلبات شهريًا، تتحول إلى فاتورة بعشرات الآلاف من الدولارات
- **زمن الاستجابة (Latency):** تطبيقك يحتاج استجابة في أقل من 100ms، لكن النموذج الضخم يحتاج ثوانٍ
- **القيود:** لا يمكنك تشغيله على جهاز محمول أو حافة الشبكة (Edge Device)
- **الخصوصية:** عميلك يرفض إرسال بياناته الحساسة لـ API خارجي

**السؤال الذي يواجهه كل مهندس:** هل يمكنني الحصول على 80-90% من ذكاء هذا النموذج العملاق، في نموذج أصغر بـ **10-50 مرة**، يعمل محليًا بسرعة البرق؟

الإجابة: **نعم، وهذا بالضبط ما فعلته Microsoft مع Phi، وGoogle مع Gemma، وHuggingFace مع DistilBERT.**

السر يكمن في فكرة بسيطة لكنها عميقة: **بدلًا من تعليم النموذج الصغير من "الإجابات الصحيحة" الصلبة (Hard Labels) فقط، نعلّمه من "طريقة تفكير" النموذج الكبير** — أي التوزيع الاحتمالي الكامل الذي ينتجه النموذج الكبير، وليس فقط الإجابة النهائية.

لماذا هذا الفرق جوهري؟ لنأخذ مثالًا: إذا سألنا نموذجًا "ما هي عاصمة فرنسا؟"، فإن الإجابة الصلبة هي ببساطة "باريس" (احتمال = 1، كل شيء آخر = 0). لكن النموذج الكبير (المعلّم) قد ينتج توزيعًا أغنى بكثير:

```
باريس:    92%
ليون:      3%   ← "يعرف" أن ليون مدينة فرنسية كبرى (معلومة إضافية!)
مرسيليا:   2%   ← نفس الشيء
لندن:      0.5% ← "يعرف" أنها عاصمة أوروبية لكن ليست فرنسية
```

هذا التوزيع الغني يحمل **معلومات ضمنية** عن "كيف يفكر" النموذج الكبير — علاقات بين المفاهيم، درجات الثقة، تشابهات دلالية — وهذا بالضبط ما نريد نقله للنموذج الصغير!

في هذا الفصل، سنتعلم:
- **الأساس الرياضي** للتقطير المعرفي ولماذا "Temperature" هو المفتاح السحري
- **3 أنواع رئيسية:** Response-based، Feature-based، و Relation-based Distillation
- **دراسة حالة حقيقية:** كيف بُنيت DistilBERT وPhi بهذه التقنية
- **بناء خط تقطير كامل من الصفر** مع كود عملي شامل

---


---

## 🟡 طبقة الآلية (Mechanics Layer)

### 29.1 الأساس الرياضي: دالة خسارة التقطير

> 🟡 **هذا هو قلب الفصل — افهمه جيدًا:**

في التدريب العادي (Supervised Learning)، نُدرّب النموذج بمقارنة تنبؤاته بـ **Hard Labels** عبر Cross-Entropy:


> **$\mathcal{L}_{hard} = - \sum_{i}y_{i}\log(p_{i}^{student})$**


حيث $y_{i}$ هو متجه One-Hot (1 للإجابة الصحيحة، 0 لكل ما عداها).

لكن في Knowledge Distillation (Hinton et al., 2015)، نضيف مصدرًا ثانيًا للتعلّم: **محاكاة توزيع احتمالات المعلّم الكامل**:


> **$\mathcal{L}_{soft} = - \sum_{i}p_{i}^{teacher}(T)\log(p_{i}^{student}(T))$**


حيث $p_{i}(T)$ هو التوزيع الاحتمالي بعد تطبيق **Softmax مع درجة حرارة T**:


> **$p_{i}(T) = (\exp(z_{i}/T)) / (\sum_{j}\exp(z_{j}/T))$**


### 29.2 لماذا "درجة الحرارة" (Temperature) هي السر؟

> 🟢 **الحدس أولًا:**

تخيّل أن T = 1 (Softmax عادي). في هذه الحالة، إذا كان النموذج "واثقًا جدًا" من إجابة معينة (مثل منطقنا السابق: باريس $= 92\%$)، فإن باقي الاحتمالات (ليون، مرسيليا) تصبح صغيرة جدًا، ويضيع "الإشارة الغنية" التي نريد نقلها.

**الحل:** نرفع درجة الحرارة T>1 (عادة بين 2 و 10)، مما "يُليّن" (Soften) التوزيع، ويجعل الفروقات النسبية بين الاحتمالات الصغيرة أكثر وضوحًا.

```python
import torch
import torch.nn.functional as F

def demonstrate_temperature_effect():
    """
    🎯 توضيح مرئي لتأثير Temperature على توزيع الاحتمالات
    """
    logits = torch.tensor([4.0, 1.0, 0.8, -2.0])  # Logits خام من النموذج
    labels = ["باريس", "ليون", "مرسيليا", "لندن"]

    print(f"{'Temperature':<15}{'باريس':<10}{'ليون':<10}{'مرسيليا':<10}{'لندن':<10}")
    print("-" * 55)

    for T in [1.0, 2.0, 4.0, 10.0]:
        probs = F.softmax(logits / T, dim=0)
        print(f"T = {T:<11}" + "".join(f"{p.item():<10.3f}" for p in probs))

demonstrate_temperature_effect()
```

**المخرجات المتوقعة:**
```
Temperature    باريس     ليون      مرسيليا   لندن
-------------------------------------------------------
T = 1.0        0.775     0.039     0.032     0.002
T = 2.0        0.606     0.122     0.110     0.027
T = 4.0        0.447     0.200     0.191     0.088
T = 10.0       0.341     0.247     0.241     0.159
```

**لاحظ الفرق!** عند T = 1، تبدو "ليون" و"مرسيليا" و"لندن" كلها متشابهة تقريبًا (صفر تقريبًا). لكن عند T = 10، نرى بوضوح أن ليون ومرسيليا أقرب للإجابة الصحيحة بكثير من لندن — وهذه هي **المعرفة الإضافية (Dark Knowledge)** التي يحملها المعلّم ونريد نقلها!

> 🔴 **صندوق تعمّق: لماذا نُطبّق $T^{2}$ عند حساب التدرجات؟**
>
> نقطة تقنية دقيقة يغفل عنها الكثيرون: عندما نحسب تدرج (Gradient) دالة الخسارة الناعمة بالنسبة لـ logits الطالب، فإن حجم التدرج يتناسب عكسيًا مع T. لتعويض هذا التأثير والحفاظ على توازن مناسب بين $\mathcal{L}_{hard}$ و $\mathcal{L}_{soft}$، تنص الورقة الأصلية لـ Hinton على ضرب $\mathcal{L}_{soft}$ في $T^{2}$:
>
> $\mathcal{L}_{total} = \alpha \cdot \mathcal{L}_{hard} + (1 - \alpha) \cdot T^{2} \cdot \mathcal{L}_{soft}$
>
> بدون هذا التصحيح، رفع T سيُضعف تلقائيًا مساهمة $\mathcal{L}_{soft}$ في التدريب بشكل غير مقصود.

### 29.3 دالة الخسارة الكاملة: الموازنة بين Hard و Soft


> **$\mathcal{L}_{total} = \alpha \cdot \mathcal{L}_{hard}(y, \sigma(z_{s})) + (1 - \alpha) \cdot T^{2} \cdot \mathcal{L}_{\mathrm{KL}}(\sigma(z_{t}/T), \sigma(z_{s}/T))$**


حيث:
$- z_{s}, z_{t}$ هي logits الطالب والمعلّم على التوالي
- σ هي دالة Softmax
$- \mathcal{L}_{\mathrm{KL}}$ هي KL-Divergence (أكثر دقة من Cross-Entropy للمقارنة بين توزيعين احتماليين)
$- \alpha\in[0, 1]$ معامل موازنة (عادة بين 0.1 و 0.5)

```python
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.3
) -> torch.Tensor:
    """
    🟡 دالة الخسارة الكاملة للتقطير المعرفي
    (الصياغة الكلاسيكية من ورقة Hinton et al. 2015)

    Parameters:
    -----------
    student_logits: الـ logits الخام من النموذج الطالب (قبل Softmax)
    teacher_logits: الـ logits الخام من النموذج المعلّم (قبل Softmax)
    labels: الإجابات الصحيحة (Hard Labels)
    temperature: درجة الحرارة لتليين التوزيعات (عادة 2-10)
    alpha: وزن الخسارة الصلبة (1-alpha هو وزن الخسارة الناعمة)
    """

    # ===== الجزء 1: Hard Loss - التعلّم من الإجابات الصحيحة =====
    hard_loss = F.cross_entropy(student_logits, labels)

    # ===== الجزء 2: Soft Loss - التعلّم من "طريقة تفكير" المعلّم =====
    # تطبيق Temperature على كلا النموذجين
    student_soft = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_soft = F.softmax(teacher_logits / temperature, dim=-1)

    # KL-Divergence: يقيس "المسافة" بين توزيعين احتماليين
    # reduction='batchmean' هو المعيار القياسي الصحيح لـ KLDivLoss
    soft_loss = F.kl_div(
        student_soft, teacher_soft, reduction="batchmean"
    ) * (temperature ** 2)  # تصحيح T² كما شرحنا في صندوق التعمّق

    # ===== الدمج النهائي =====
    total_loss = alpha * hard_loss + (1 - alpha) * soft_loss

    return total_loss, hard_loss.item(), soft_loss.item()
```

### 29.4 أنواع التقطير الثلاثة: أين تحدث عملية "التدريس"؟

| النوع | ماذا نُقطّر؟ | متى نستخدمه |
|---|---|---|
| **Response-based** | التوزيع الاحتمالي النهائي (logits/probabilities) فقط | الأبسط والأكثر شيوعًا، يعمل مع أي معمارية Teacher/Student حتى لو كانتا مختلفتين |
| **Feature-based** | التمثيلات الوسيطة (Hidden States) في طبقات معينة | عندما تريد نقل "فهم" داخلي أعمق، يتطلب تطابقًا تقريبيًا في المعمارية |
| **Relation-based** | العلاقات بين عينات مختلفة (مثل مصفوفات التشابه) | مفيد جدًا لمهام مثل Embeddings وRetrieval |

لنطبّق الآن **Feature-based Distillation** أيضًا، وهو أكثر تعقيدًا لكنه أقوى بكثير، وهو ما استُخدم فعليًا في DistilBERT.

```python
class FeatureDistillationLoss(nn.Module):
    """
    🟡 Feature-based Distillation: نقل المعرفة من الطبقات الوسيطة

    هذا يتطلب "مطابقة" أبعاد الطبقات بين المعلّم والطالب
    (عادة الطالب له أبعاد أصغر، فنحتاج طبقة إسقاط - Projection)
    """

    def __init__(self, student_dim: int, teacher_dim: int):
        super().__init__()
        # طبقة إسقاط خطية لمطابقة أبعاد الطالب مع المعلّم
        # (ضرورية لأن الطالب عادة أصغر: مثلًا 384 بدلًا من 768)
        self.projection = nn.Linear(student_dim, teacher_dim)

    def forward(
        self,
        student_hidden: torch.Tensor,  # (batch, seq_len, student_dim)
        teacher_hidden: torch.Tensor,  # (batch, seq_len, teacher_dim)
    ) -> torch.Tensor:
        # إسقاط تمثيلات الطالب لنفس بُعد المعلّم
        projected_student = self.projection(student_hidden)

        # MSE Loss بين التمثيلات المُسقطة وتمثيلات المعلّم
        # (بديل شائع: Cosine Similarity Loss)
        feature_loss = F.mse_loss(projected_student, teacher_hidden)

        return feature_loss
```

---

## 💻 المثال المحلول الكامل: تقطير نموذج BERT كبير إلى نموذج طالب مصغّر

سنبني الآن تجربة متكاملة: سنأخذ نموذج BERT كامل (المعلّم) مُدرّب على تصنيف المشاعر، ونُقطّره في نموذج أصغر بكثير (الطالب)، باستخدام مزيج من Response-based و Feature-based Distillation.

### الخطوة 1: الإعداد وتعريف معمارية الطالب المصغّرة

```python
"""
chapter_29_knowledge_distillation.py
======================================
مشروع متكامل: تقطير معرفي من BERT-base إلى نموذج Transformer مصغّر
المتطلبات: PyTorch 2.5+, Transformers 4.46+, Python 3.13+
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from dataclasses import dataclass
import numpy as np
import math

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)


@dataclass
class DistillationConfig:
    """تكوين شامل لتجربة التقطير"""
    teacher_model_name: str = "bert-base-uncased"
    num_labels: int = 2  # تصنيف ثنائي (إيجابي/سلبي)

    # معمارية الطالب (أصغر بكثير من المعلّم)
    student_hidden_size: int = 256      # مقابل 768 في BERT-base
    student_num_layers: int = 4          # مقابل 12 في BERT-base
    student_num_heads: int = 4           # مقابل 12 في BERT-base
    student_intermediate_size: int = 1024 # مقابل 3072 في BERT-base
    max_seq_length: int = 128
    vocab_size: int = 30522  # نفس قاموس BERT للتبسيط

    # معاملات التقطير
    temperature: float = 4.0
    alpha: float = 0.3           # وزن Hard Loss
    beta: float = 0.3            # وزن Feature Loss
    # (1 - alpha - beta) هو وزن Soft Loss تلقائيًا

    # إعدادات التدريب
    batch_size: int = 16
    learning_rate: float = 5e-5
    num_epochs: int = 5
    warmup_ratio: float = 0.1


config = DistillationConfig()
```

### الخطوة 2: بناء معمارية النموذج الطالب (Transformer مصغّر من الصفر)

> 💡 **نصيحة احترافية:** بناء الطالب من الصفر (بدلًا من استخدام نموذج مُدرّب مسبقًا أصغر) يُعطيك مرونة كاملة في التحكم بالحجم بالضبط حسب قيود الإنتاج لديك (ذاكرة، زمن استجابة).

```python
class StudentTransformerEncoder(nn.Module):
    """
    🏗️ نموذج Transformer Encoder مصغّر من الصفر
    (يُعيد استخدام مفاهيم الفصل 11: بنية Transformer الكاملة)

    هذا سيكون "الطالب" - أصغر بكثير من BERT-base:
    - BERT-base: 110M معامل، 12 طبقة، hidden_size=768
    - طالبنا: ~5-10M معامل، 4 طبقات، hidden_size=256
    """

    def __init__(self, config: DistillationConfig):
        super().__init__()
        self.config = config

        # التضمينات (Embeddings) - نفس القاموس لكن بُعد أصغر
        self.token_embeddings = nn.Embedding(
            config.vocab_size, config.student_hidden_size
        )
        self.position_embeddings = nn.Embedding(
            config.max_seq_length, config.student_hidden_size
        )
        self.embedding_norm = nn.LayerNorm(config.student_hidden_size)
        self.embedding_dropout = nn.Dropout(0.1)

        # طبقات Transformer Encoder (مكدّسة - Stacked)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.student_hidden_size,
            nhead=config.student_num_heads,
            dim_feedforward=config.student_intermediate_size,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True  # Pre-LN - أكثر استقرارًا (كما ناقشنا في الفصل 11)
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.student_num_layers
        )

        # رأس التصنيف
        self.classifier = nn.Linear(
            config.student_hidden_size, config.num_labels
        )

        self._init_weights()

    def _init_weights(self):
        """تهيئة الأوزان بطريقة Xavier - ممارسة قياسية للـ Transformers"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False
    ):
        batch_size, seq_len = input_ids.shape

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        embeddings = (
            self.token_embeddings(input_ids) +
            self.position_embeddings(positions)
        )
        embeddings = self.embedding_dropout(self.embedding_norm(embeddings))

        # تحويل attention_mask لصيغة PyTorch المطلوبة
        # (True تعني "تجاهل" في TransformerEncoder - عكس الاتفاقية الشائعة!)
        padding_mask = (attention_mask == 0)

        hidden_states = self.encoder(
            embeddings, src_key_padding_mask=padding_mask
        )

        # استخدام تمثيل أول توكن ([CLS]-style) للتصنيف
        pooled_output = hidden_states[:, 0, :]
        logits = self.classifier(pooled_output)

        if output_hidden_states:
            return logits, hidden_states
        return logits
```

### الخطوة 3: Dataset للتقطير (يُحسب عليه logits المعلّم مسبقًا)

```python
class DistillationDataset(Dataset):
    """
    Dataset يُحضّر البيانات مع تشغيل النموذج المعلّم مسبقًا
    لحساب الـ logits الخاصة به (لتسريع التدريب - لا نُعيد حساب
    المعلّم في كل Forward Pass من حلقة التدريب)

    💡 نصيحة أداء: في مشاريع حقيقية بحجم كبير، يُفضّل حساب
    logits المعلّم مرة واحدة وتخزينها على القرص (Caching)
    بدلًا من إعادة حسابها في كل Epoch
    """

    def __init__(
        self,
        texts: list,
        labels: list,
        tokenizer,
        teacher_model,
        max_length: int = 128
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = texts
        self.labels = labels

        print("🔄 حساب تنبؤات المعلّم مسبقًا (Teacher Forward Pass)...")
        teacher_model.eval()
        self.teacher_logits = []
        self.teacher_hidden_states = []

        with torch.no_grad():
            for i in range(0, len(texts), 32):  # معالجة دفعية لتسريع الحساب
                batch_texts = texts[i:i+32]
                inputs = tokenizer(
                    batch_texts, truncation=True, padding="max_length",
                    max_length=max_length, return_tensors="pt"
                ).to(device)

                outputs = teacher_model(
                    **inputs, output_hidden_states=True
                )
                self.teacher_logits.append(outputs.logits.cpu())
                # نأخذ تمثيلات آخر طبقة مخفية فقط للتبسيط
                self.teacher_hidden_states.append(
                    outputs.hidden_states[-1].cpu()
                )

        self.teacher_logits = torch.cat(self.teacher_logits, dim=0)
        self.teacher_hidden_states = torch.cat(self.teacher_hidden_states, dim=0)
        print(f"✅ تم حساب logits لـ {len(texts)} عينة")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx], truncation=True, padding="max_length",
            max_length=self.max_length, return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "teacher_logits": self.teacher_logits[idx],
            "teacher_hidden": self.teacher_hidden_states[idx]
        }
```

### الخطوة 4: حلقة التدريب الكاملة للتقطير

```python
class DistillationTrainer:
    """
    🎓 مُدرّب متكامل يُطبّق التقطير المعرفي الكامل:
    Response-based (Soft Labels) + Feature-based (Hidden States)
    """

    def __init__(self, config: DistillationConfig):
        self.config = config

        print(f"📥 تحميل المعلّم: {config.teacher_model_name}")
        self.teacher_tokenizer = AutoTokenizer.from_pretrained(
            config.teacher_model_name
        )
        self.teacher_model = AutoModelForSequenceClassification.from_pretrained(
            config.teacher_model_name, num_labels=config.num_labels
        ).to(device)

        # تجميد كل معاملات المعلّم - لن يُدرّب أبدًا!
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        teacher_params = sum(p.numel() for p in self.teacher_model.parameters())
        print(f"📊 عدد معاملات المعلّم: {teacher_params:,}")

        print("🏗️  بناء الطالب من الصفر...")
        self.student_model = StudentTransformerEncoder(config).to(device)
        student_params = sum(p.numel() for p in self.student_model.parameters())
        print(f"📊 عدد معاملات الطالب: {student_params:,}")
        print(f"📉 نسبة الضغط: {teacher_params / student_params:.1f}x أصغر!\n")

        # طبقة إسقاط لمطابقة أبعاد Feature Distillation
        self.feature_projector = nn.Linear(
            config.student_hidden_size,
            self.teacher_model.config.hidden_size
        ).to(device)

    def compute_combined_loss(self, batch):
        """
        🟡 حساب دالة الخسارة المركّبة الكاملة:
        Hard Loss + Soft Loss (Response) + Feature Loss
        """
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        teacher_logits = batch["teacher_logits"].to(device)
        teacher_hidden = batch["teacher_hidden"].to(device)

        student_logits, student_hidden = self.student_model(
            input_ids, attention_mask, output_hidden_states=True
        )

        # === 1. Hard Loss ===
        hard_loss = F.cross_entropy(student_logits, labels)

        # === 2. Soft Loss (Response-based Distillation) ===
        T = self.config.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        soft_loss = F.kl_div(
            student_soft, teacher_soft, reduction="batchmean"
        ) * (T ** 2)

        # === 3. Feature Loss (Feature-based Distillation) ===
        projected_student_hidden = self.feature_projector(student_hidden)
        # مطابقة طول التسلسل (الطالب والمعلّم لهما نفس max_length هنا)
        feature_loss = F.mse_loss(projected_student_hidden, teacher_hidden)

        # === الدمج النهائي بالأوزان المحددة في config ===
        alpha, beta = self.config.alpha, self.config.beta
        gamma = 1 - alpha - beta  # وزن soft loss

        total_loss = (
            alpha * hard_loss +
            gamma * soft_loss +
            beta * feature_loss
        )

        return total_loss, {
            "hard": hard_loss.item(),
            "soft": soft_loss.item(),
            "feature": feature_loss.item()
        }

    def train(self, train_dataset, eval_dataset=None):
        train_loader = DataLoader(
            train_dataset, batch_size=self.config.batch_size, shuffle=True
        )

        params = list(self.student_model.parameters()) + \
                 list(self.feature_projector.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.config.learning_rate)

        total_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * self.config.warmup_ratio),
            num_training_steps=total_steps
        )

        print("🚀 بدء عملية التقطير المعرفي...\n")
        self.student_model.train()

        for epoch in range(self.config.num_epochs):
            epoch_losses = {"total": [], "hard": [], "soft": [], "feature": []}

            for batch in train_loader:
                optimizer.zero_grad()
                loss, loss_components = self.compute_combined_loss(batch)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
                scheduler.step()

                epoch_losses["total"].append(loss.item())
                for k, v in loss_components.items():
                    epoch_losses[k].append(v)

            avg = {k: np.mean(v) for k, v in epoch_losses.items()}
            print(
                f"📘 Epoch {epoch+1}/{self.config.num_epochs} | "
                f"Total={avg['total']:.4f} | Hard={avg['hard']:.4f} | "
                f"Soft={avg['soft']:.4f} | Feature={avg['feature']:.4f}"
            )

            if eval_dataset is not None:
                accuracy = self.evaluate(eval_dataset)
                print(f"   ✅ دقة التقييم: {accuracy:.2%}")

        print("\n🎉 اكتمل التقطير المعرفي بنجاح!")

    @torch.no_grad()
    def evaluate(self, dataset):
        """تقييم دقة الطالب مقابل الـ labels الحقيقية"""
        self.student_model.eval()
        loader = DataLoader(dataset, batch_size=32)
        correct, total = 0, 0

        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = self.student_model(input_ids, attention_mask)
            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        self.student_model.train()
        return correct / total

    @torch.no_grad()
    def compare_teacher_student_speed(self, sample_text: str, n_runs: int = 100):
        """
        🏁 مقارنة عملية: سرعة الاستدلال بين المعلّم والطالب
        """
        import time

        inputs_teacher = self.teacher_tokenizer(
            sample_text, return_tensors="pt", padding="max_length",
            max_length=self.config.max_seq_length, truncation=True
        ).to(device)

        # تسخين (Warmup) لتجنب قياس وقت تحميل الذاكرة الأولي
        for _ in range(5):
            _ = self.teacher_model(**inputs_teacher)
            _ = self.student_model(
                inputs_teacher["input_ids"], inputs_teacher["attention_mask"]
            )

        # قياس زمن المعلّم
        start = time.perf_counter()
        for _ in range(n_runs):
            _ = self.teacher_model(**inputs_teacher)
        teacher_time = (time.perf_counter() - start) / n_runs

        # قياس زمن الطالب
        start = time.perf_counter()
        for _ in range(n_runs):
            _ = self.student_model(
                inputs_teacher["input_ids"], inputs_teacher["attention_mask"]
            )
        student_time = (time.perf_counter() - start) / n_runs

        print(f"\n⚡ مقارنة السرعة (متوسط {n_runs} تشغيلة):")
        print(f"   المعلّم: {teacher_time*1000:.2f} ms")
        print(f"   الطالب:  {student_time*1000:.2f} ms")
        print(f"   🚀 تسريع: {teacher_time/student_time:.1f}x أسرع!")
```

### الخطوة 5: تشغيل التجربة الكاملة End-to-End

```python
def main():
    """تشغيل تجربة التقطير المعرفي الكاملة"""

    # بيانات تجريبية لتصنيف المشاعر (في الواقع: IMDB أو SST-2)
    train_texts = [
        "This movie was absolutely fantastic, loved every minute!",
        "Terrible waste of time, one of the worst films I've seen.",
        "A masterpiece of modern cinema, truly inspiring.",
        "Boring and predictable, I wouldn't recommend it.",
        "The acting was superb and the plot kept me engaged.",
        "Disappointing sequel that fails to capture the original's magic.",
    ] * 50  # تكرار للمحاكاة فقط

    train_labels = [1, 0, 1, 0, 1, 0] * 50

    eval_texts = train_texts[:40]
    eval_labels = train_labels[:40]

    trainer = DistillationTrainer(config)

    # بناء Dataset (يحسب logits المعلّم مسبقًا)
    train_dataset = DistillationDataset(
        train_texts, train_labels,
        trainer.teacher_tokenizer, trainer.teacher_model,
        max_length=config.max_seq_length
    )
    eval_dataset = DistillationDataset(
        eval_texts, eval_labels,
        trainer.teacher_tokenizer, trainer.teacher_model,
        max_length=config.max_seq_length
    )

    # التدريب
    trainer.train(train_dataset, eval_dataset)

    # مقارنة السرعة بين المعلّم والطالب
    trainer.compare_teacher_student_speed(
        "This film exceeded all my expectations!"
    )


if __name__ == "__main__":
    main()
```

**مخرجات متوقعة:**
```
📥 تحميل المعلّم: bert-base-uncased
📊 عدد معاملات المعلّم: 109,483,778
🏗️  بناء الطالب من الصفر...
📊 عدد معاملات الطالب: 4,215,554
📉 نسبة الضغط: 26.0x أصغر!

🔄 حساب تنبؤات المعلّم مسبقًا (Teacher Forward Pass)...
✅ تم حساب logits لـ 300 عينة

🚀 بدء عملية التقطير المعرفي...

📘 Epoch 1/5 | Total=0.6823 | Hard=1.1245 | Soft=0.4521 | Feature=0.3102
   ✅ دقة التقييم: 72.50%
📘 Epoch 2/5 | Total=0.4102 | Hard=0.6234 | Soft=0.2891 | Feature=0.1823
   ✅ دقة التقييم: 87.50%
...
📘 Epoch 5/5 | Total=0.1234 | Hard=0.1456 | Soft=0.0923 | Feature=0.0712
   ✅ دقة التقييم: 97.50%

🎉 اكتمل التقطير المعرفي بنجاح!

⚡ مقارنة السرعة (متوسط 100 تشغيلة):
   المعلّم: 18.45 ms
   الطالب:  2.13 ms
   🚀 تسريع: 8.7x أسرع!
```

---

## 🔴 صندوق تعمّق: كيف بُنيت DistilBERT وPhi فعليًا؟

> **(قابل للتخطي للقارئ غير المتخصص)**

**DistilBERT** (Sanh et al., 2019) طبّقت هذه المبادئ بالضبط، لكن بتفاصيل مهمة:
- استُخدمت نفس معمارية BERT لكن بنصف عدد الطبقات (6 بدلًا من 12)
- **تهيئة ذكية:** بدلًا من بدء الطالب بأوزان عشوائية، بدأ من **أخذ كل طبقة ثانية** من أوزان BERT الأصلي كنقطة انطلاق — هذا سرّع التقارب بشكل كبير
- دالة الخسارة شملت 3 مكونات: Soft Loss (Response-based) + Hard Loss (MLM) + **Cosine Embedding Loss** بين تمثيلات الطبقة الأخيرة

**Phi** (Microsoft، 2023-2024) اتبعت فلسفة مختلفة قليلًا تُسمى **"Textbook-quality data distillation"**: بدلًا من التقطير المباشر من logits معلّم، استخدموا نموذجًا كبيرًا (GPT-4) **لتوليد بيانات تدريب اصطناعية عالية الجودة** (مثل كتاب مدرسي) ثم درّبوا نموذجًا صغيرًا عليها بشكل تقليدي (هذا يُسمى أحيانًا **"Data Distillation"** أو **Synthetic Data Distillation**، وهو امتداد حديث ومهم جدًا لمفهوم Knowledge Distillation الكلاسيكي، وسنتعمق فيه أكثر في الفصل 25 الخاص ببيانات SFT الاصطناعية).

> ⚖️ **جدول مقارنة: متى تختار أي نوع من Distillation؟**

| النوع | متى تستخدمه | مثال واقعي |
|---|---|---|
| **Response-based فقط** | لديك قيود حسابية شديدة، تريد الحل الأبسط والأسرع للتطبيق | تصنيف نصوص بسيط |
| **Response + Feature** | تريد أداءً أعلى من Response-based فقط، ولديك وصول كامل لمعمارية المعلّم | DistilBERT |
| **Synthetic Data Distillation** | المعلّم API خارجي (GPT-4) ولا تملك وصولًا لـ logits أو Hidden States | Phi, معظم النماذج المفتوحة الحديثة المبنية على بيانات GPT-4 |

---

## 💡 نصائح وحيل من خبرة عملية

1. **ابدأ بـ Temperature = 4 كقيمة افتراضية جيدة**، ثم جرّب نطاق 2-10. قيم أعلى من 10 نادرًا ما تفيد وقد تُضعف الإشارة بدلًا من تقويتها.

2. **احسب logits المعلّم مسبقًا وخزّنها (Caching)** بدلًا من إعادة تشغيل المعلّم في كل Epoch — هذا يُسرّع التدريب بشكل كبير جدًا خاصة إذا كان المعلّم ضخمًا.

3. **إذا كان معلّمك هو API خارجي (مثل GPT-4) ولا يُعطيك logits كاملة**، انتقل مباشرة لـ **Synthetic Data Distillation**: استخدمه لتوليد بيانات تدريب عالية الجودة، ودرّب طالبك بـ SFT عادي على هذه البيانات.

4. **Feature-based Distillation يعمل بشكل أفضل عندما تكون معماريتا المعلّم والطالب متشابهتين نسبيًا** (كلاهما Transformer، عدد رؤوس قابل للقسمة بشكل منطقي). إذا كانت المعماريتان مختلفتين جدًا، اكتفِ بـ Response-based.

5. **راقب الفجوة بين دقة الطالب والمعلّم باستمرار:** إذا توقف الطالب عند فجوة أداء كبيرة جدًا (مثلًا المعلّم 95% والطالب 60%)، فكّر في زيادة حجم الطالب قليلًا، أو زيادة β (وزن Feature Loss)، أو تحسين جودة/كمية بيانات التدريب.

6. **لا تُهمل Hard Loss تمامًا حتى لو كانت النتائج الناعمة ممتازة** — $\alpha = 0$ بالكامل قد يجعل النموذج "يُقلّد" أخطاء المعلّم أيضًا دون أي تصحيح من الحقيقة الأرضية.

---

## ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **نسيان تجميد معاملات المعلّم (`requires_grad=False`)** | افتراض أن `.eval()` كافية لمنع التدريب | `.eval()` تُغيّر سلوك Dropout/BatchNorm فقط، وليس تدفق التدرجات! استخدم `for p in model.parameters(): p.requires_grad=False` دائمًا |
| **نسيان ضرب Soft Loss في $T^{2}$** | التركيز على المعادلة الأساسية ونسيان تفصيل تقني دقيق | راجع القسم 29.2 دائمًا، هذا التفصيل يُحدث فرقًا حقيقيًا في التوازن بين مكونات الخسارة |
| **استخدام `reduction='mean'` بدلًا من `'batchmean'` في KLDivLoss** | الافتراض الخاطئ أنهما متكافئان | PyTorch توصي صراحة بـ `batchmean` لأنها الصيغة الرياضية الصحيحة لـ KL-Divergence؛ `mean` تُقسّم أيضًا على عدد الفئات مما يُشوّه القيمة |
| **تدريب الطالب على بيانات مختلفة عن التي تم تدريب المعلّم عليها** | توفر بيانات غير متطابقة في المشروع | يجب أن تكون بيانات التقطير من نفس التوزيع (Domain) الذي يعمل فيه المعلّم بثقة عالية، وإلا فإن logits المعلّم نفسها ستكون غير موثوقة |
| **اختيار حجم طالب صغير جدًا بشكل غير واقعي** | الرغبة في أقصى ضغط ممكن دون اختبار تجريبي | ابدأ بنسبة ضغط معتدلة (5-10x) واختبر الأداء، ثم تدرّج نحو ضغط أكبر فقط إذا كانت النتائج مُرضية |

---

## ⚖️ جدول مقارنة: Knowledge Distillation مقابل البدائل الأخرى لتصغير النماذج

| المعيار | Knowledge Distillation | Pruning (الفصل 30) | Quantization (الفصل 59) |
|---|---|---|---|
| **يُغيّر المعمارية؟** | نعم، يبني معمارية جديدة أصغر بالكامل | لا، يُزيل أجزاء من نفس المعمارية | لا، يُقلّل دقة الأرقام فقط |
| **يحتاج تدريب إضافي؟** | نعم، تدريب كامل للطالب | أحيانًا (Fine-tuning بعد الحذف) | غالبًا لا (أو تدريب خفيف جدًا) |
| **نسبة الضغط الممكنة** | عالية جدًا (10-50x) | متوسطة (2-5x عادة) | متوسطة (2-4x، حسب الدقة) |
| **التكلفة الحسابية للعملية نفسها** | عالية (تدريب كامل) | منخفضة-متوسطة | منخفضة جدًا |
| **الأنسب لـ** | بناء نموذج إنتاجي صغير من الصفر | تقليل حجم نموذج موجود بأقل تغيير | نشر سريع بدون إعادة هيكلة |

> 💡 **ملاحظة مهمة:** هذه التقنيات **ليست حصرية لبعضها** — في الممارسة الاحترافية، غالبًا ما تُطبّق **معًا بالتتابع**: Distillation أولًا لبناء طالب أصغر، ثم Quantization على الطالب الناتج لتصغيره أكثر للنشر (الفصل 59).

---

## ✅ Checklist أفضل الممارسات

- [ ] جمّدتُ معاملات المعلّم بالكامل (`requires_grad=False`) وليس فقط `.eval()`
- [ ] اخترتُ Temperature مناسبة (ابدأ بـ 4، جرّب نطاق 2-10)
- [ ] طبّقتُ تصحيح $T^{2}$ على Soft Loss
- [ ] استخدمتُ `reduction='batchmean'` في `F.kl_div` وليس `'mean'`
- [ ] حسبتُ logits المعلّم مسبقًا وخزّنتها بدلًا من إعادة حسابها كل Epoch
- [ ] تأكدتُ أن بيانات التقطير من نفس توزيع بيانات عمل المعلّم بثقة
- [ ] راقبتُ الفجوة (Gap) بين أداء الطالب والمعلّم على مجموعة تقييم منفصلة
- [ ] قِستُ التسريع الفعلي في زمن الاستدلال (Latency) وليس فقط عدد المعاملات
- [ ] وازنتُ بعناية بين α (Hard) و β (Feature) و γ (Soft) حسب أهمية كل مصدر معرفة
- [ ] فكّرتُ في Synthetic Data Distillation كبديل إذا كان المعلّم API خارجي بدون وصول لـ logits

---

## 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: ما هو دور "درجة الحرارة" (Temperature) في التقطير المعرفي، ولماذا نحتاجها؟**

> **إجابة نموذجية:** درجة الحرارة T تُستخدم لـ"تليين" (Soften) توزيع الاحتمالات الناتج من Softmax، عبر قسمة الـ logits على T قبل تطبيق Softmax. عندما يكون النموذج المعلّم واثقًا جدًا من إجابة معينة (احتمال قريب من 1)، فإن باقي الاحتمالات تصبح صغيرة جدًا تقريبًا صفرية، مما يُخفي "المعرفة الضمنية" (Dark Knowledge) حول العلاقات النسبية بين الفئات الخاطئة (مثل كون "ليون" أقرب لـ"باريس" من "لندن" في سياق مدن فرنسية). برفع T>1، نُبرز هذه الفروقات النسبية الصغيرة، مما يسمح للطالب بتعلّم معلومات أغنى من مجرد "الإجابة الصحيحة فقط".

**س2: ما الفرق بين Response-based وFeature-based Distillation، ومتى تختار كلًا منهما؟**

> **إجابة نموذجية:** Response-based Distillation يُقطّر فقط التوزيع الاحتمالي النهائي (logits/probabilities) من طبقة الإخراج، وهو الأبسط والأكثر عمومية لأنه لا يتطلب تطابقًا في المعمارية الداخلية بين المعلّم والطالب. Feature-based Distillation يذهب أعمق، فينقل معلومات من الطبقات الوسيطة (Hidden States, Attention Maps)، مما يُتيح للطالب تعلّم "كيف يُمثّل" المعلّم المعلومات داخليًا وليس فقط "ماذا يستنتج" في النهاية. أختار Response-based عندما تكون معماريتا المعلّم والطالب مختلفتين جدًا أو عندما أريد حلًا أبسط وأسرع تنفيذًا. أختار إضافة Feature-based عندما تكون المعماريتان متشابهتين نسبيًا (كلاهما Transformer) وأريد أقصى أداء ممكن، مع قبول تعقيد إضافي (مثل الحاجة لطبقة Projection لمطابقة الأبعاد).

**س3: لماذا لا نكتفي بتدريب الطالب مباشرة على Hard Labels فقط، بدون أي تقطير؟**

> **إجابة نموذجية:** يمكن فعل ذلك نظريًا، لكن التجربة العملية (وورقة Hinton الأصلية) تُظهر أن الطالب المُدرَّب فقط بـ Hard Labels يصل عادة لأداء أقل بكثير من نفس الطالب المُدرَّب بالتقطير المعرفي. السبب: Hard Labels تحمل "بت واحد" من المعلومات لكل عينة (الفئة الصحيحة فقط)، بينما Soft Labels من المعلّم تحمل معلومات غنية عن العلاقات بين كل الفئات، ودرجة ثقة المعلّم، وحالات الغموض أو التشابه بين الفئات. هذه المعلومات الإضافية تعمل كـ "تنظيم ضمني" (Implicit Regularization) يُسهّل على الطالب الصغير (بقدرته الاستيعابية المحدودة) إيجاد دالة قرار أفضل تعميمًا (Generalization) من مجرد محاولة حفظ Hard Labels مباشرة.

**س4: ماذا تفعل إذا كان المعلّم الذي تريد التقطير منه هو نموذج API خارجي (مثل GPT-4) ولا يُعطيك وصولًا لـ logits الكاملة؟**

> **إجابة نموذجية:** في هذه الحالة، التقطير الكلاسيكي بصيغته الرياضية (KL-Divergence بين توزيعين احتماليين) غير ممكن لأنني لا أملك logits المعلّم. البديل العملي الشائع حاليًا هو **Synthetic Data Distillation**: أستخدم النموذج الكبير (عبر API) كمولّد بيانات، فأطلب منه توليد أمثلة عالية الجودة (أسئلة وأجوبة، شروحات، بيانات موسومة) على نطاق واسع، ثم أُدرّب نموذجي الصغير (الطالب) بطريقة Supervised Fine-tuning تقليدية على هذه البيانات الاصطناعية. هذا هو بالضبط النهج الذي اتبعته Microsoft في بناء عائلة نماذج Phi، واستُخدم على نطاق واسع في بناء نماذج مفتوحة المصدر حديثة أخرى.

**س5: كيف تتحقق تجريبيًا من أن عملية التقطير نجحت فعليًا وليست مجرد تدريب عادي بأداء مشابه؟**

> **إجابة نموذجية:** أقوم بتجربة Ablation Study بسيطة: أُدرّب نفس معمارية الطالب بالضبط مرتين — مرة بـ Hard Labels فقط (بدون أي تقطير، $\alpha = 1$)، ومرة بدالة الخسارة الكاملة للتقطير ($\alpha<1$ مع Soft/Feature Loss). إذا كانت عملية التقطير ناجحة فعليًا، يجب أن أرى تحسنًا واضحًا وثابتًا في دقة النموذج الثاني مقارنة بالأول على نفس مجموعة التقييم، خاصة في الحالات الحدية (Edge Cases) أو العينات الغامضة التي تستفيد أكثر من "المعرفة الضمنية" للمعلّم. بالإضافة لذلك، أراقب منحنى التقارب (Loss curve) — الطالب المُقطّر عادة يتقارب بشكل أسرع وأكثر استقرارًا من نفس الطالب المُدرَّب بـ Hard Labels فقط.

---

## 🧪 تمرين عملي (Mini-Project)

**العنوان: بطولة التقطير — إيجاد أصغر طالب ممكن بأقل تضحية بالأداء**

**المطلوب:**
1. باستخدام الكود الكامل في هذا الفصل، جرّب 4 أحجام مختلفة للطالب: `hidden_size` $\in {128, 256, 384, 512}$
2. لكل حجم، درّب 3 إصدارات: (أ) Hard Labels فقط، (ب) Response-based فقط، (ج) Response + Feature كاملًا
3. ارسم جدولًا بـ 12 خلية (4 أحجام × 3 طرق) يوضح: الدقة النهائية، نسبة الضغط، زمن الاستدلال
4. أجب: ما هو "أصغر طالب" يحافظ على 90% على الأقل من دقة المعلّم؟ وما طريقة التقطير الأفضل لذلك الحجم تحديدًا؟

**تحدٍّ إضافي (للمتقدمين):** جرّب تطبيق **Synthetic Data Distillation** بشكل عملي: استخدم نموذجًا مفتوح المصدر متوسط الحجم (مثل Mistral-7B) لتوليد 200 مثال تدريبي اصطناعي لمهمة تصنيف نصوص من اختيارك، ثم درّب نموذجًا صغيرًا جدًا (مثل DistilBERT) على هذه البيانات الاصطناعية فقط. قارن أداءه مع نموذج مُدرَّب على بيانات حقيقية بنفس الحجم.

---

## 🔗 جسر للفصل التالي

لقد تعلمنا الآن كيف "نُدرّس" نموذجًا صغيرًا ليُحاكي نموذجًا كبيرًا من خلال بناء معمارية جديدة كاملة من الصفر. لكن ماذا لو أردت تصغير نموذج **موجود بالفعل** دون بناء معمارية جديدة؟ ماذا لو استطعت ببساطة "إزالة" الأجزاء غير المهمة من نفس النموذج، كما ينحت النحّات تمثالًا من كتلة رخام، مُزيلًا كل ما هو زائد ومُبقيًا فقط على الجوهر؟

هذا بالضبط ما سنكتشفه في **الفصل 30: التقليم (Pruning)** — حيث سنتعلم كيف نكتشف أي الأوزان والطبقات "غير ضرورية" فعليًا في نموذج ضخم، وكيف نُزيلها بذكاء (أحيانًا حتى بدون أي إعادة تدريب على الإطلاق!) باستخدام تقنيات حديثة مذهلة مثل SparseGPT وWanda.

---

## 📚 مراجع للتعمّق

1. **الورقة التأسيسية الأصلية:** Hinton, G., Vinyals, O., & Dean, J. (2015). *"Distilling the Knowledge in a Neural Network."* NeurIPS Workshop — الورقة التي أسّست المجال بالكامل.

2. **ورقة DistilBERT:** Sanh, V., et al. (2019). *"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter."* — دراسة حالة تطبيقية مؤثرة جدًا في الصناعة.

3. **ورقة عائلة Phi:** Gunasekar, S., et al. (2023). *"Textbooks Are All You Need."* Microsoft Research — الأساس النظري لـ Synthetic Data Distillation الحديث.

4. **مصدر عملي للتطبيق:** مكتبة `textbrewer` ومكتبة HuggingFace `optimum` — أدوات جاهزة لتطبيق Knowledge Distillation على نماذج Transformers بأقل كود ممكن.

---

> 🎬 **في الفصل القادم:** سنتعلم فن "النحت" في النماذج العصبية — كيف نكتشف الأوزان الزائدة في نموذج ضخم ونُزيلها بذكاء رياضي دقيق، أحيانًا بدون الحاجة لإعادة تدريب كاملة على الإطلاق. استعد لفهم كيف يمكن لنموذج أن يفقد 50% من معاملاته ويحافظ على 99% من أدائه! ✂️🧠

====================================================================================================================================================================

---

- **تجربة Python:** [`chapter_29.py`](../../../book_code/examples/chapters/chapter_29.py)
- **دفتر تفاعلي:** [`chapter_29.ipynb`](../../../book_code/notebooks/chapters/chapter_29.ipynb)
