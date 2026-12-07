# <span class="chapter-number">34 / 69</span> الفصل 34: الضبط الفعّال للمعاملات — PEFT وLoRA وQLoRA {#chapter-34 .chapter-title}

![خريطة الفصل 34: الفصل 34: الضبط الفعّال للمعاملات — PEFT وLoRA وQLoRA](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-34.svg){.mind-map}

![مخطط مفاهيم الفصل 34: الفصل 34: الضبط الفعّال للمعاملات — PEFT وLoRA وQLoRA](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-34.svg){.concept-diagram}

![البنية المبسّطة لتكييف LoRA](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/lora.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل هذا الرقم أمامك: نموذج Llama 3 بحجم 70 مليار معامل. لتدريبه بالطريقة التقليدية (Full Fine-tuning)، تحتاج لتخزين أربعة أشياء في الذاكرة لكل معامل: الوزن نفسه (2 بايت بصيغة bf16)، التدرّج (Gradient، 2 بايت)، وحالتَي Adam الأُولى والثانية (4+4 بايت). هذا يعني تقريبًا **12 بايت لكل معامل**، أي ما يقارب **840 جيجابايت من ذاكرة GPU** لمجرد تدريب هذا النموذج — قبل حتى احتساب الـ Activations. هذا يعادل عشرة بطاقات H100 بسعة 80 جيجابايت لكل واحدة، فقط لتخزين حالة التحسين (Optimizer State)!

الآن، ماذا لو أخبرتك أن هناك طريقة تدرّب بها هذا النموذج ذاته على **بطاقة رسومات واحدة** بسعة 24 جيجابايت فقط — تلك الموجودة في حاسوبك المكتبي أو حتى بعض اللابتوبات القوية — وتحصل على أداء يضاهي تقريبًا الـ Full Fine-tuning على معظم المهام؟

هذا ليس خيالًا علميًا. هذا بالضبط ما أتاحته تقنيتان ثوريتان نُشرتا بفارق سنتين: **LoRA** (Hu et al., 2021) و**QLoRA** (Dettmers et al., 2023). هاتان التقنيتان هما السبب الحقيقي وراء "ديمقراطية" ضبط النماذج الكبيرة — السبب الذي يجعل طالبًا بجهاز لابتوب عادي، أو شركة ناشئة بميزانية محدودة، قادرين على تخصيص نموذج بحجم عشرات المليارات من المعاملات لمهمتهم الخاصة.

وهذا بالضبط سؤال المقابلة الذي يُطرح في كل شركة تقريبًا تبني منتجات LLM اليوم: *"اشرح لي كيف يعمل LoRA رياضيًا، ولماذا يعمل بفعالية رغم أنه يدرّب أقل من 1% من المعاملات؟"* إذا استطعت الإجابة بثقة ورسم رياضي واضح، فأنت على الأرجح تجاوزت أحد أهم فلاتر التوظيف في هندسة LLM.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الحدسية: لماذا لا نحتاج لتحديث *كل* الأوزان؟

تخيّل أن لديك نموذجًا ضخمًا مدرَّبًا مسبقًا على كمّ هائل من النصوص. هذا النموذج يملك بالفعل "فهمًا" عامًا شاملًا للغة، للمنطق، للعلاقات بين الأفكار. حين تريد تخصيصه لمهمة جديدة (قل: تصنيف الشكاوى القانونية بالعربية)، هل تحتاج فعليًا لإعادة كتابة **كل** ما يعرفه النموذج عن اللغة والمنطق؟ أم أن المطلوب هو فقط "تعديل طفيف ومركّز" يُحرّك سلوك النموذج نحو الاتجاه المطلوب، دون المساس بكل ما تعلّمه سابقًا؟

هذا السؤال الحدسي هو ما قاد فريق مايكروسوفت للبحث في فرضية أساسية: التغيير الفعلي المطلوب في الأوزان (مصفوفة ΔW) عند التكيّف مع مهمة جديدة لا يحتاج أن يكون مصفوفة **كاملة الرتبة (Full Rank)** بحجم مطابق للوزن الأصلي، بل يمكن أن يكون "محصورًا" ضمن حيّز صغير جدًا من الاتجاهات المهمة فقط — أي أنه **منخفض الرتبة (Low-Rank)**.

### 🟡 الطبقة الآلية: فرضية Intrinsic Rank ورياضيات LoRA

#### الأساس النظري: Intrinsic Dimensionality

قبل LoRA مباشرة، ورقة Aghajanyan et al. (2020) "Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning" أظهرت تجريبيًا شيئًا مذهلًا: يمكن ضبط نموذج لغوي ضخم بنجاح **عبر تحسين عدد صغير جدًا من المعاملات الحرة** (أحيانًا بضع مئات فقط!) إذا أُسقطت مساحة التحديث الكاملة على حيّز منخفض البُعد عشوائيًا. هذا يعني أن "اتجاه التغيير" المطلوب فعليًا للتكيّف مع مهمة جديدة يعيش في **حيّز فرعي (Subspace) صغير جدًا** من الفضاء الكامل لمعاملات النموذج.

#### صياغة LoRA الرياضية

لنفترض أن لدينا طبقة خطية في الشبكة بوزن $W_{0}\in\mathbb{R}^{d × k}$ (مثلًا طبقة الإسقاط في Self-Attention). في Full Fine-tuning، نُحدِّث هذا الوزن مباشرة:


> **$W = W_{0} + \Delta W$**


حيث $\Delta W\in\mathbb{R}^{d × k}$ مصفوفة كاملة الحجم، تحتاج d × k معامل قابل للتدريب.

فكرة LoRA (Hu et al., 2021): بدل تدريب ΔW كاملة، نُقيّدها بأن تكون **حاصل ضرب مصفوفتين منخفضتَي الرتبة**:


> **$\Delta W = B \cdot A, B\in\mathbb{R}^{d × r}, A\in\mathbb{R}^{r × k}, r≪\min(d, k)$**


حيث r هو **الرتبة (Rank)** — غالبًا تتراوح بين 4 و64 في التطبيقات العملية، مقارنة بـ d, k التي قد تكون آلاف. الوزن الفعلي المُستخدَم في Forward Pass يصبح:


> **$h = W_{0}x + \Delta Wx = W_{0}x + BAx$**


**لماذا هذا موفِّر هائل؟** عدد المعاملات القابلة للتدريب أصبح:


> **|$\theta_{LoRA}$| $= r \times (d + k)$**


بدل d × k الأصلية. لنحسب مثالًا ملموسًا: طبقة Attention بـ d = k = 4096 (حجم نموذجي لنموذج 7B)، ورتبة r = 8:


> **Full:4096 × 4096 = 16, 777, 216 معامل**


> **$LoRA:8 \times (4096 + 4096) = 65, 536$ معامل**


هذا تخفيض بمقدار **256 ضعفًا** في عدد المعاملات القابلة للتدريب لهذه الطبقة وحدها! وبما أن معظم أوزان النموذج (90%+ من المعاملات) تبقى **مجمّدة تمامًا (Frozen)**، فإن ذاكرة الـ Gradient وOptimizer State (التي كانت أكبر استهلاك للذاكرة) تنخفض بنفس النسبة تقريبًا.

#### لماذا تُهيَّأ B بصفر وA عشوائيًا؟

هذا تفصيل تصميمي ذكي يستحق التوقف عنده. عند بداية التدريب:


> **$B = 0, A~\mathcal{N}(0, \sigma^{2})$**


هذا يضمن أن $\Delta W = BA = 0$ **عند بداية التدريب بالضبط**، أي أن النموذج يبدأ التدريب الجديد **من نفس سلوك النموذج الأصلي تمامًا** (لأن $W_{0} + \Delta W = W_{0}$). هذا مهم جدًا للاستقرار: لا نريد أن يبدأ التدريب بقفزة عشوائية تُخرّب القدرات المُكتسَبة مسبقًا، بل نريد انتقالًا تدريجيًا وسلسًا من السلوك الأصلي نحو السلوك المُخصَّص للمهمة الجديدة.

#### عامل القياس Alpha

عمليًا، LoRA تُطبَّق مع عامل قياس (Scaling Factor):


> **$h = W_{0}x + (\alpha) / (r)BAx$**


حيث α معامل ثابت (Hyperparameter) يُحدّد "قوة" تأثير LoRA. القاعدة العملية الشائعة هي ضبط $\alpha = 2r$ أو $\alpha = r$، وهذا يسمح بتغيير r دون إعادة ضبط Learning Rate بشكل جذري، لأن النسبة α/r تبقى منضبطة.

### 🟡 أين تُطبَّق LoRA داخل النموذج؟

الورقة الأصلية جرّبت تطبيق LoRA على مصفوفات مختلفة داخل Self-Attention: W₍q₎, Wₖ, W₍v₎, W₍o₎. النتيجة التجريبية المثيرة: تطبيق LoRA على **$W_{q}$ و$W_{v}$ فقط** بنفس إجمالي عدد المعاملات يُعطي أداءً أفضل من تطبيقه على $W_{q}$ وحدها برتبة أعلى. أما في الممارسات الحديثة (2023+)، أصبح الاتجاه السائد تطبيق LoRA على **كل** المصفوفات الخطية الممكنة (بما فيها طبقات Feed-Forward)، لأن تكلفة الذاكرة الإضافية ضئيلة جدًا مقارنة بالتحسن في الأداء — وهذا ما تفعله تلقائيًا مكتبة `peft` حين تحدّد `target_modules="all-linear"`.

### 🔴 التعمّق: لماذا منخفض الرتبة وليس أي تقييد آخر؟

سؤال مشروع: لماذا بالتحديد "منخفض الرتبة" كشكل للتقييد، وليس مثلًا تقييد Sparsity (أغلب العناصر صفر، كما في Pruning من الفصل 30)؟ الإجابة النظرية الأعمق تتعلق بطبيعة التمثيلات في الشبكات العصبية: أبحاث متعددة حول Mode Connectivity وLandscape التحسين تُشير إلى أن التحويلات المطلوبة للتكيّف مع مهام جديدة ذات صلة (Downstream tasks ضمن نفس التوزيع العام للغة) غالبًا تقع في **اتجاهات مترابطة قليلة العدد** في فضاء الأوزان، لا في نقاط متفرقة عشوائيًا — وهذا بالضبط ما يلتقطه قيد الرتبة المنخفضة بكفاءة بعكس قيد الـ Sparsity الذي يفترض استقلالية العناصر.

### 🟡 QLoRA: حين نضغط الوزن المجمَّد نفسه

LoRA وحدها توفّر في تكلفة **التدريب** (Gradients + Optimizer)، لكن الوزن الأصلي $W_{0}$ (المجمَّد) لا يزال يحتاج تحميله كاملًا في الذاكرة — ولنموذج 70B بصيغة bf16، هذا يعني 140 جيجابايت فقط لتحميل الأوزان، قبل أي تدريب! هنا يأتي QLoRA (Dettmers et al., 2023) بفكرة جريئة: **لماذا لا نُحمّل الأوزان المجمَّدة بدقة أقل بكثير (4-bit) بدل bf16 (16-bit)؟**

#### العناصر الثلاثة لـ QLoRA

**1. NF4 (4-bit NormalFloat):** تنسيق ترميز جديد مصمَّم خصيصًا لتوزيع الأوزان العصبية (التي عادة تتبع توزيعًا طبيعيًا تقريبًا حول الصفر). بدل تقسيم المجال رقميًا بتساوٍ (كما في Int4 التقليدي)، NF4 يستخدم **كوانتيل (Quantiles)** من التوزيع الطبيعي القياسي كنقاط تمثيل، بحيث تكون الدقة أعلى في المناطق كثيفة الكثافة الاحتمالية (قرب الصفر) وأقل في الأطراف النادرة:


> **qᵢ = Quantile₍𝒩(0, 1)₎((i) / (16)), i = 0, …, 15**


هذا يُقلّل خطأ التكمية (Quantization Error) بشكل كبير مقارنة بالتكمية الخطية البسيطة، لأن توزيع أوزان الشبكات العصبية بعد التدريب يتركّز فعليًا قرب الصفر بشكل يقارب جرسيًا.

**2. Double Quantization:** حتى عامل القياس (Scale Factor) المستخدَم في عملية التكمية نفسه يستهلك ذاكرة إذا خُزِّن بدقة كاملة (fp32) لكل بلوك من الأوزان. QLoRA تُطبّق تكمية ثانية على عوامل القياس هذه نفسها (من fp32 إلى 8-bit)، موفّرة حوالي 0.37 بت إضافي لكل معامل — تفصيل صغير لكنه يصبح مهمًا جدًا عند التوسّع لمليارات المعاملات.

**3. Paged Optimizers:** تستخدم آلية NVIDIA Unified Memory لنقل حالات الـ Optimizer تلقائيًا بين ذاكرة الـ GPU وذاكرة الـ CPU عند حدوث ذروات استهلاك الذاكرة (Out-of-Memory spikes)، بدل أن يفشل التدريب بالكامل — شبيه بآلية الـ Paging في أنظمة التشغيل التقليدية.

#### كيف يعمل Forward/Backward Pass فعليًا؟

النقطة الدقيقة هنا: الوزن $W_{0}$ **مُخزَّن** بصيغة NF4 (4-bit) لتوفير الذاكرة، لكن عند الحاجة الفعلية لحسابه في Forward أو Backward Pass، يُفكّك (Dequantize) مؤقتًا إلى bf16 لإجراء عملية الضرب المصفوفي، ثم يُطرح النتيجة من الذاكرة:


> **Y = Dequantize₍NF4 → BF16₎(W₀) · X + (α) / (r)BAX**


المهم هنا: **التدرّجات (Gradients) تُحسَب وتُحدَّث فقط لمصفوفتي LoRA A وB** (بصيغة bf16 كاملة الدقة للاستقرار)، أما $W_{0}$ فتبقى مجمَّدة تمامًا بصيغتها المضغوطة 4-bit طوال التدريب. هذا الفصل الذكي — حمل الأوزان الكبيرة بدقة منخفضة، لكن درّب الإضافة الصغيرة بدقة كاملة — هو جوهر عبقرية QLoRA.

## 4. مثال محلول End-to-End

### الخطوة 1: بناء طبقة LoRA من الصفر (لفهم الآلية الداخلية)

```python
"""
بناء LoRA من الصفر لفهم الآلية الداخلية قبل استخدام مكتبات جاهزة
Python 3.13+ | PyTorch 2.x
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    طبقة خطية مع إضافة LoRA.
    تُغلّف طبقة nn.Linear أصلية مجمَّدة، وتضيف مسارًا موازيًا منخفض الرتبة.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # تجميد الطبقة الأصلية بالكامل — هذا هو جوهر الكفاءة
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # A: تهيئة عشوائية (Kaiming) — تُسقط المدخل على حيّز منخفض الرتبة
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # B: تهيئة بصفر — تضمن أن ΔW = 0 عند بداية التدريب
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        self.lora_dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # المسار الأصلي (مجمَّد تمامًا، بدون تدرّجات)
        base_output = self.base_layer(x)

        # المسار الموازي منخفض الرتبة: x -> A -> B -> scaling
        lora_output = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        lora_output = lora_output * self.scaling

        return base_output + lora_output

    def merge_weights(self) -> nn.Linear:
        """
        دمج أوزان LoRA في الطبقة الأصلية لإنتاج طبقة واحدة نهائية
        — مفيد جدًا عند النشر الإنتاجي (Inference) لتفادي أي Overhead إضافي.
        """
        merged = nn.Linear(
            self.base_layer.in_features,
            self.base_layer.out_features,
            bias=self.base_layer.bias is not None,
        )
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.data = self.base_layer.weight.data + delta_w
        if self.base_layer.bias is not None:
            merged.bias.data = self.base_layer.bias.data.clone()
        return merged

    def count_trainable_params(self) -> dict[str, int]:
        trainable = self.lora_A.numel() + self.lora_B.numel()
        frozen = sum(p.numel() for p in self.base_layer.parameters())
        return {"trainable": trainable, "frozen": frozen, "ratio": trainable / (trainable + frozen)}


def inject_lora(model: nn.Module, target_module_names: list[str], rank: int = 8, alpha: int = 16) -> nn.Module:
    """
    يستبدل كل طبقة nn.Linear باسمها ضمن target_module_names بنسخة LoRALinear
    — هذا بالضبط ما تفعله مكتبة peft داخليًا بشكل أكثر تعقيدًا وعمومية.
    """
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(t in full_name for t in target_module_names):
                lora_layer = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, lora_layer)
    return model


# ------------------------------------------------------------------
# تحقق سريع: تأكيد أن الإخراج متطابق عند بداية التدريب (B=0)
# ------------------------------------------------------------------

torch.manual_seed(42)
original_layer = nn.Linear(512, 512)
lora_layer = LoRALinear(original_layer, rank=8, alpha=16)

x_test = torch.randn(4, 512)
with torch.no_grad():
    original_out = original_layer(x_test)
    lora_out = lora_layer(x_test)

assert torch.allclose(original_out, lora_out, atol=1e-6), "يجب أن يتطابق الإخراج عند B=0!"
print("✅ تحقّقنا: عند بداية التدريب، LoRA لا تُغيّر سلوك النموذج إطلاقًا")

stats = lora_layer.count_trainable_params()
print(f"معاملات قابلة للتدريب: {stats['trainable']:,}")
print(f"معاملات مجمَّدة: {stats['frozen']:,}")
print(f"نسبة المعاملات القابلة للتدريب: {stats['ratio']:.4%}")
```

### الخطوة 2: مشروع كامل — ضبط نموذج عربي بـ QLoRA لمهمة تصنيف المشاعر

الآن لننتقل من الفهم النظري إلى التطبيق الإنتاجي الكامل باستخدام مكتبتَي `peft` و`bitsandbytes`، على مهمة واقعية: ضبط نموذج توليدي عربي ليصنّف مراجعات المنتجات كإيجابية أو سلبية أو محايدة، بصيغة توليد نصي (Generative Classification) لا تصنيف تقليدي.

```python
"""
مشروع كامل: ضبط نموذج عربي بـ QLoRA لتصنيف المشاعر
المتطلبات: pip install transformers peft bitsandbytes accelerate datasets trl
"""

from __future__ import annotations
import torch
from dataclasses import dataclass
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # يمكن استبداله بأي نموذج أكبر لإظهار فائدة QLoRA الحقيقية


# ------------------------------------------------------------------
# 1) إعداد التكمية لتحميل النموذج بـ 4-bit (NF4)
# ------------------------------------------------------------------

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",                    # NF4 بدل التكمية الخطية العادية
    bnb_4bit_compute_dtype=torch.bfloat16,         # دقة الحساب أثناء Dequantize المؤقت
    bnb_4bit_use_double_quant=True,                # Double Quantization لضغط عوامل القياس أيضًا
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

# تحضير النموذج 4-bit للتدريب (يُثبّت LayerNorm بدقة fp32 لاستقرار التدريب
# ويُفعّل Gradient Checkpointing لتوفير ذاكرة إضافية)
model = prepare_model_for_kbit_training(model)


# ------------------------------------------------------------------
# 2) إعداد LoRA Config وحقنها في النموذج المُكمَّم
# ------------------------------------------------------------------

lora_config = LoraConfig(
    r=16,                           # الرتبة — توازن بين القدرة التعبيرية والكفاءة
    lora_alpha=32,                  # alpha = 2r، قاعدة عملية شائعة
    target_modules=[                # الطبقات المستهدفة داخل كل Transformer Block
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# المتوقع: شيء مثل "trainable params: 18,874,368 || all params: 1,562,714,624 || trainable%: 1.2077"


# ------------------------------------------------------------------
# 3) بناء بيانات تدريب بصيغة تعليمات (Instruction Format)
# ------------------------------------------------------------------

PROMPT_TEMPLATE = """صنّف المشاعر في المراجعة التالية إلى: إيجابي، سلبي، أو محايد.

المراجعة: {review}
التصنيف:"""


raw_examples = [
    {"review": "المنتج رائع جدًا والتوصيل كان سريعًا، تجربة ممتازة!", "label": "إيجابي"},
    {"review": "جودة سيئة جدًا ولم يطابق الوصف إطلاقًا، لا أنصح به.", "label": "سلبي"},
    {"review": "المنتج عادي، لا بأس به لكن لا شيء مميز فيه.", "label": "محايد"},
    {"review": "خدمة العملاء كانت متعاونة لكن المنتج تأخر كثيرًا في الوصول.", "label": "محايد"},
    {"review": "أفضل عملية شراء قمت بها هذا العام، ممتاز بكل المقاييس.", "label": "إيجابي"},
    {"review": "تحطّم المنتج من أول استخدام، إهدار كامل للمال.", "label": "سلبي"},
    # في مشروع حقيقي: مئات أو آلاف الأمثلة الموسومة
]


def format_example(example: dict) -> dict:
    full_text = PROMPT_TEMPLATE.format(review=example["review"]) + f" {example['label']}"
    return {"text": full_text}


dataset = Dataset.from_list(raw_examples).map(format_example)


# ------------------------------------------------------------------
# 4) إعداد التدريب باستخدام SFTTrainer من مكتبة trl
# ------------------------------------------------------------------

training_args = TrainingArguments(
    output_dir="./qlora-arabic-sentiment",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # batch فعّال = 8، رغم batch صغير فعليًا على GPU
    num_train_epochs=3,
    learning_rate=2e-4,              # LR أعلى من Full FT معتاد — LoRA يحتمل معدلات تعلّم أكبر
    bf16=True,
    logging_steps=1,
    save_strategy="epoch",
    optim="paged_adamw_8bit",        # Paged Optimizer من QLoRA — يمنع OOM spikes
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=256,
)

trainer.train()


# ------------------------------------------------------------------
# 5) حفظ Adapter فقط (ليس النموذج كاملًا!) — ميزة عملية هائلة
# ------------------------------------------------------------------

model.save_pretrained("./qlora-arabic-sentiment-adapter")
# حجم الملف المحفوظ: عادة بضعة ميجابايتات فقط، وليس جيجابايتات كاملة النموذج!


# ------------------------------------------------------------------
# 6) الاستدلال: تحميل النموذج الأساسي + الـ Adapter معًا
# ------------------------------------------------------------------

from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto"
)
inference_model = PeftModel.from_pretrained(base_model, "./qlora-arabic-sentiment-adapter")

test_review = "الجودة فوق التوقعات لكن السعر مرتفع قليلًا مقارنة بالمنافسين."
prompt = PROMPT_TEMPLATE.format(review=test_review)
inputs = tokenizer(prompt, return_tensors="pt").to(inference_model.device)

with torch.no_grad():
    output = inference_model.generate(**inputs, max_new_tokens=10, do_sample=False)

result = tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
print(f"التصنيف المتوقع: {result.strip()}")
```

**ملاحظة هندسية مهمة جدًا حول الخطوة الأخيرة:** لاحظ أننا حفظنا فقط **مجلد الـ Adapter** (بضعة ميجابايتات) لا النموذج كاملًا. هذا يفتح إمكانية عملية ضخمة: تستطيع تخزين **عشرات أو مئات الـ Adapters المختلفة** لمهام مختلفة (تصنيف مشاعر، تلخيص قانوني، ترجمة تقنية) جميعها تُحمَّل فوق **نفس النموذج الأساسي المُكمَّم مرة واحدة فقط في الذاكرة**، وتُبدَّل بينها ديناميكيًا حسب الطلب الوارد — نمط يُعرف بـ **Multi-LoRA Serving**، وهو أساس أنظمة إنتاجية حديثة مثل S-LoRA وLoRAX التي تخدم آلاف المستخدمين بتخصيصات مختلفة من نموذج واحد مُحمَّل.

## 5. 💡 نصائح وحيل عملية

- **ابدأ دائمًا برتبة منخفضة (r = 8 أو r = 16) وزِد تدريجيًا فقط إذا كان الأداء غير كافٍ.** معظم المهام العملية لا تحتاج رتبة أعلى من 32-64؛ رتب أعلى تقترب من تكلفة Full Fine-tuning دون فائدة مكافئة.
- **طبّق LoRA على كل الطبقات الخطية (`target_modules="all-linear"`) لا فقط Attention.** الأبحاث الحديثة (مثل QLoRA نفسها) تُظهر تحسنًا ملموسًا حين تشمل طبقات Feed-Forward (`gate_proj`, `up_proj`, `down_proj`) أيضًا.
- **استخدم `gradient_checkpointing=True` دائمًا مع QLoRA** — التكلفة الحسابية الإضافية الطفيفة (~20% وقتًا أبطأ) تستحق التوفير الهائل في الذاكرة الذي يسمح لك بزيادة Batch Size أو طول السياق.
- **لا تنسَ دمج LoRA في الوزن الأصلي (`merge_and_unload()`) قبل النشر الإنتاجي إن لم تحتج Multi-LoRA Serving** — هذا يُلغي أي Overhead زمني إضافي وقت الاستدلال، لأن المسارين الموازيين يصبحان مسارًا واحدًا.
- **راقب Learning Rate بعناية:** LoRA عادة تحتاج معدلات تعلّم أعلى بكثير من Full Fine-tuning (عادة $10^{ − 4}$ إلى $3 \times 10^{ − 4}$ مقابل $10^{ − 5}$ إلى $5 \times 10^{ − 5}$ للـ Full FT) لأن عدد المعاملات القابلة للتحديث أقل بكثير.
- **جرّب DoRA (Weight-Decomposed Low-Rank Adaptation، 2024) إذا احتجت دقة أعلى بنفس تكلفة LoRA تقريبًا** — تقنية حديثة تفصل الوزن إلى حجم (Magnitude) واتجاه (Direction) وتُطبّق LoRA على الاتجاه فقط، محققة أداءً أقرب لـ Full FT.

## 6. ⚠️ أخطاء شائعة ومصائد

- **نسيان `prepare_model_for_kbit_training()` قبل حقن LoRA في نموذج مُكمَّم.** هذه الدالة ضرورية لتثبيت بعض الطبقات (مثل LayerNorm) بدقة fp32 وتفعيل بعض الإعدادات الضرورية لاستقرار التدريب؛ تجاهلها غالبًا يُنتج NaN loss بسرعة.
- **الخلط بين `lora_alpha` و`r` وعدم فهم أن النسبة `alpha/r` هي ما يُهم فعليًا.** تغيير `r` دون تعديل `alpha` بما يحافظ على النسبة نفسها قد يُغيّر سلوك التدريب بشكل غير متوقع.
- **تطبيق Dropout عالٍ جدًا على LoRA (أكثر من 0.1) مع بيانات تدريب قليلة بالفعل**، مما يُضعف التعلّم الفعلي بدل منع Overfitting.
- **الاعتقاد الخاطئ بأن QLoRA تُسرّع التدريب.** QLoRA توفّر **ذاكرة** لا **زمن تدريب** — فك التكمية المؤقت (Dequantize) أثناء كل Forward/Backward يُضيف تكلفة حسابية فعلية، وغالبًا التدريب بـ QLoRA **أبطأ** زمنيًا من LoRA العادي بدقة bf16 كاملة إذا كانت الذاكرة متوفرة أصلًا.
- **محاولة دمج (Merge) عدة Adapters LoRA مدرَّبة بشكل مستقل مباشرة بالجمع الخطي البسيط** دون استخدام تقنيات الدمج المتقدّمة من الفصل 28 (TIES، DARE) — هذا غالبًا يُنتج تداخلًا مدمّرًا (Interference) بين المهام المختلفة.
- **عدم اختبار النموذج المدمَج (`merge_and_unload()`) للتأكد من تطابق مخرجاته مع النموذج غير المدمَج** قبل النشر — أخطاء دقيقة في الدمج (مثل خطأ في عامل القياس) قد تمر دون ملاحظة إن لم تُختبَر صراحة.

## 7. ⚖️ جدول مقارنة تقنيات PEFT

| التقنية | الفكرة الأساسية | نسبة المعاملات القابلة للتدريب | الأداء مقارنة بـ Full FT | الأنسب لـ |
|---|---|---|---|---|
| **LoRA** | تفكيك $\Delta W = BA$ منخفض الرتبة | ~0.1% - 1% | قريب جدًا (غالبًا ضمن 1-2%) | الحالة العامة الافتراضية |
| **QLoRA** | LoRA + تكمية 4-bit (NF4) للوزن الأساسي | ~0.1% - 1% (نفس LoRA) | مطابق تقريبًا لـ LoRA | نماذج ضخمة (30B+) على GPU محدود |
| **DoRA** | فصل الوزن لحجم+اتجاه، LoRA على الاتجاه | ~0.1% - 1% | أعلى قليلًا من LoRA | حين تحتاج أعلى دقة ممكنة بنفس الكفاءة |
| **Prefix Tuning** | متجهات قابلة للتعلّم تُضاف لبداية كل طبقة Attention | ~0.1% | أضعف من LoRA على مهام معقدة | مهام توليدية بسيطة نسبيًا |
| **Prompt Tuning** | Embeddings قابلة للتعلّم تُضاف فقط لطبقة الإدخال | أقل من 0.01% | الأضعف عمومًا لكن الأرخص جدًا | نماذج ضخمة جدًا (100B+) مع موارد شحيحة للغاية |
| **Adapter Layers** | طبقات صغيرة إضافية بين طبقات الشبكة الأصلية | ~1% - 5% | جيد لكن يُضيف تأخيرًا زمنيًا | حين القابلية للتفسير والعزل أهم من السرعة |
| **$IA^{3}$** | متجهات قياس (Scaling) تُضرب في Activations | أقل من 0.01% | جيد جدًا نسبة لحجمه الصغير | بيئات بالغة القيود على الذاكرة |
| **BitFit** | تدريب الـ Bias فقط | أقل من 0.1% | ضعيف على مهام معقدة | Baseline سريع للتجربة فقط |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل اخترت الرتبة r بناءً على تجربة فعلية (ابدأ بـ 8-16) لا تخمينًا؟
- [ ] هل ضبطت $\alpha = 2r$ كنقطة بداية، ثم عدّلت تجريبيًا؟
- [ ] هل طبّقت LoRA على كل الطبقات الخطية المناسبة لا فقط Attention؟
- [ ] هل استخدمت `prepare_model_for_kbit_training()` إذا كنت تعمل مع QLoRA؟
- [ ] هل استخدمت Learning Rate أعلى مناسب لـ PEFT (عادة $10^{ − 4}$ المدى)؟
- [ ] هل فعّلت Gradient Checkpointing لتوفير ذاكرة إضافية؟
- [ ] هل اختبرت النموذج المدمَج (merged) للتأكد من تطابق سلوكه قبل النشر؟
- [ ] هل قارنت أداء QLoRA مقابل LoRA العادي إن كانت الذاكرة تسمح، للتأكد من عدم خسارة دقة غير ضرورية؟
- [ ] هل وثّقت Adapter Config كاملًا (r, alpha, target_modules) لإعادة الإنتاج (Reproducibility)؟
- [ ] هل فكّرت في Multi-LoRA Serving إذا كان لديك عدة مهام تحتاج نفس النموذج الأساسي؟

## 9. 🎯 أسئلة مقابلات

**س1: اشرح رياضيًا لماذا يعمل LoRA رغم أنه يُحدِّث أقل من 1% من المعاملات.**
> LoRA يفترض أن التغيير الفعلي المطلوب في الأوزان للتكيّف مع مهمة جديدة (ΔW) لا يحتاج أن يكون كامل الرتبة، بل يمكن تفكيكه إلى $\Delta W = BA$ حيث $B\in\mathbb{R}^{d × r}$ و$A\in\mathbb{R}^{r × k}$ مع r≪min(d, k). هذا مبني على فرضية "البُعد الجوهري المنخفض" (Intrinsic Dimensionality) الموثقة تجريبيًا في Aghajanyan et al. 2020، والتي تُظهر أن التكيّف مع المهام الفرعية (Downstream tasks) يحدث فعليًا ضمن حيّز فرعي صغير جدًا من فضاء المعاملات الكامل. تهيئة B = 0 تضمن بداية تدريب آمنة بدون تعطيل سلوك النموذج المُدرَّب مسبقًا.

**س2: ما الفرق التقني الدقيق بين LoRA وQLoRA، وما الذي توفّره كل منهما فعليًا؟**
> LoRA توفّر في ذاكرة **Gradient وOptimizer State** بتقييد التحديث لمصفوفتين منخفضتَي الرتبة بدل الوزن الكامل، بينما الوزن الأساسي يبقى محمّلًا بدقته الكاملة (fp16/bf16). QLoRA تضيف طبقة توفير إضافية: تحميل الوزن الأساسي نفسه بدقة 4-bit (NF4) بدل 16-bit، موفّرة إضافيًا في ذاكرة **تحميل النموذج نفسه**. النتيجة: LoRA وحدها قد لا تكفي لتدريب نموذج 70B على GPU واحد لأن مجرد تحميل الأوزان بـ bf16 يحتاج 140GB، بينما QLoRA تُقلّل هذا إلى ~35GB تقريبًا (4-bit)، مما يجعل التدريب ممكنًا على بطاقة واحدة بسعة 48GB مثلًا.

**س3: لماذا نحتاج فك التكمية (Dequantization) أثناء Forward Pass في QLoRA بدل إجراء الضرب المصفوفي مباشرة بصيغة 4-bit؟**
> لأن عمليات الضرب المصفوفي عالية الدقة (Matrix Multiplication) على معالجات GPU الحديثة (Tensor Cores) مُحسَّنة ومُسرَّعة للعمل بصيغ 16/32-bit، وليس هناك دعم عتادي فعّال وواسع الانتشار لإجراء هذه العمليات مباشرة بدقة 4-bit بنفس الكفاءة. لذا الاستراتيجية العملية هي: خزّن الوزن بدقة منخفضة لتوفير الذاكرة (العنق الزجاجي الأكبر)، لكن فُكّ تكميته مؤقتًا لحظة الحاجة الفعلية للحساب، ثم تخلّص من النسخة المفكوكة التكمية فورًا — مقايضة ذكية بين الذاكرة والزمن الحسابي.

**س4: متى تُفضّل Full Fine-tuning على LoRA رغم تكلفته الأعلى بكثير؟**
> حين تكون الفجوة بين قدرات النموذج الحالية والمطلوبة كبيرة جدًا وتتطلب تغييرًا جوهريًا وواسعًا في التمثيلات الداخلية للنموذج، لا مجرد "تعديل طفيف موجَّه" — وهذا يتداخل مع نقاش الفصل 32 حول متى نحتاج Continued Pretraining الكامل بدل PEFT. كذلك في حالات نادرة حيث الدقة القصوى المطلقة حاسمة (سياقات بحثية أو تنافسية شديدة الحساسية) وتوجد ميزانية حوسبة غير محدودة عمليًا، حيث حتى الفارق الصغير (1-2%) في الأداء بين LoRA وFull FT له قيمة حاسمة.

**س5: كيف تخدم عدة مهام مختلفة (Multi-tenant) من نموذج أساسي واحد بكفاءة باستخدام LoRA؟**
> أدرّب Adapter LoRA منفصل لكل مهمة/عميل، ثم أُحمّل النموذج الأساسي **مرة واحدة فقط** في ذاكرة GPU، وأُبدّل ديناميكيًا بين الـ Adapters المختلفة حسب الطلب الوارد — نمط يُعرف بـ Multi-LoRA Serving، تُنفّذه أنظمة متخصصة مثل S-LoRA وLoRAX التي تدعم معالجة دفعات (Batching) من طلبات تستخدم Adapters مختلفة في نفس اللحظة عبر تقنيات حوسبة مصفوفية مُحسَّنة. هذا يُقلّل بشكل جذري التكلفة التشغيلية مقارنة بتحميل نموذج كامل منفصل لكل عميل أو مهمة.

## 10. 🧪 تمرين عملي

**Mini-project: تحليل مقارن شامل لتأثير الرتبة (Rank) على الأداء والكفاءة**

1. باستخدام نفس إعداد المشروع أعلاه، درّب نموذج QLoRA على مهمة تصنيف المشاعر بأربع قيم مختلفة للرتبة: $r\in{4, 8, 16, 32, 64}$، مع الحفاظ على $\alpha = 2r$ ثابتة النسبة في كل تجربة.

2. لكل قيمة r، سجّل: (أ) عدد المعاملات القابلة للتدريب، (ب) الدقة (Accuracy) على مجموعة اختبار محجوزة، (ج) زمن تدريب حقبة واحدة (Epoch)، (د) حجم ملف الـ Adapter المحفوظ بالميجابايت.

3. ارسم رسمًا بيانيًا يُظهر العلاقة بين الرتبة والدقة — عند أي نقطة يتوقف التحسن الإضافي (نقطة تشبّع العائد، Diminishing Returns)؟

**تحدٍّ للمتقدمين:** نفّذ Multi-LoRA Serving بسيط: درّب Adapterين منفصلين (أحدهما لتصنيف المشاعر، والآخر لتلخيص نصوص قصيرة)، ثم ابنِ دالة Python واحدة تُحمّل النموذج الأساسي مرة واحدة، وتستقبل طلبات بالتناوب لكل من المهمتين، مُبدّلة الـ Adapter النشط ديناميكيًا باستخدام `model.set_adapter(adapter_name)` من مكتبة `peft`، وقِس الـ Overhead الزمني لعملية التبديل نفسها.

## 11. 🔗 جسر إلى الفصل القادم

لقد تعلّمنا الآن **كيف** نُعلّم النموذج مهارة أو أسلوبًا جديدًا بكفاءة هندسية مذهلة عبر LoRA وQLoRA — لكن لاحظ شيئًا مهمًا في كل الأمثلة التي بنيناها: كنا دائمًا نُدرّب النموذج على **إجابات صحيحة معروفة مسبقًا** (بيانات موسومة: مراجعة → تصنيفها الصحيح). هذا يُسمى Supervised Fine-tuning، وهو ممتاز حين تعرف بالضبط "الإجابة الصحيحة" لكل مدخل.

لكن ماذا لو كانت المشكلة أعقد من ذلك؟ ماذا لو كان المطلوب ليس "تصنيف صحيح" بل **"أسلوب أفضل من بين عدة أساليب ممكنة، لا أحد منها خاطئ تمامًا"**؟ كيف تُعلّم نموذجًا أن يكون "مفيدًا وغير ضار ومتوازنًا" حين لا توجد "إجابة صحيحة واحدة" يمكن وسمها في بيانات التدريب، بل فقط **تفضيل بشري نسبي**: هذه الإجابة أفضل من تلك؟

هذا بالضبط هو التحدي الذي واجهته OpenAI عند بناء ChatGPT، وهو ما قادهم لتطوير واحدة من أهم وأعقد تقنيات محاذاة النماذج في التاريخ الحديث لهذا المجال: **RLHF — التعلّم المعزَّز من التغذية الراجعة البشرية**. في الفصل القادم، سنفكّك هذه التقنية طبقة بطبقة: نموذج المكافأة (Reward Model)، خوارزمية PPO، ولماذا تحتاج العملية كلها إلى **أربعة نماذج مختلفة تعمل معًا في آن واحد**.

## 12. 📚 مراجع للتعمّق

- Hu, E. J., et al. (2021). *"LoRA: Low-Rank Adaptation of Large Language Models."* — الورقة التأسيسية لـ LoRA.
- Dettmers, T., et al. (2023). *"QLoRA: Efficient Finetuning of Quantized LLMs."* NeurIPS — الورقة التأسيسية لـ QLoRA، تشرح NF4 وDouble Quantization وPaged Optimizers بالتفصيل.
- Aghajanyan, A., et al. (2020). *"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning."* — الأساس النظري لفرضية البُعد الجوهري المنخفض.
- Liu, S.-Y., et al. (2024). *"DoRA: Weight-Decomposed Low-Rank Adaptation."* — تطوير حديث على LoRA بأداء أعلى.
- Sheng, Y., et al. (2023). *"S-LoRA: Serving Thousands of Concurrent LoRA Adapters."* — أساس أنظمة Multi-LoRA Serving الإنتاجية.
- مكتبة `peft` من Hugging Face: github.com/huggingface/peft — التطبيق المرجعي المفتوح المصدر لكل تقنيات PEFT.
- مكتبة `bitsandbytes`: github.com/TimDettmers/bitsandbytes — التطبيق المرجعي لـ NF4 والتكمية المستخدَمة في QLoRA.

---

🎬 **في الفصل القادم، سنكتشف لماذا احتاجت OpenAI أربعة نماذج مختلفة تعمل في تناغم معقّد لتحويل GPT الخام إلى ChatGPT الذي نعرفه.**

=====================================================================================================================================

---

- **تجربة Python:** [`chapter_34.py`](../../../book_code/examples/chapters/chapter_34.py)
- **دفتر تفاعلي:** [`chapter_34.ipynb`](../../../book_code/notebooks/chapters/chapter_34.ipynb)
