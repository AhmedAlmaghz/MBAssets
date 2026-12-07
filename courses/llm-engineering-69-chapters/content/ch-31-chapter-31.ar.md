# <span class="chapter-number">31 / 69</span> الفصل 31: تجميع معماري (Architecture Stitching) {#chapter-31 .chapter-title}

![خريطة الفصل 31: الفصل 31: تجميع معماري (Architecture Stitching)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-31.svg){.mind-map}

![مخطط مفاهيم الفصل 31: الفصل 31: تجميع معماري (Architecture Stitching)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-31.svg){.concept-diagram}

## كيف تُضاعف عمق نموذجك بـ"خياطة" نسختين منه معًا؟ — ميلاد SOLAR-10.7B

---

## 🟢 لماذا يهمّك هذا؟

في ديسمبر 2023، فاجأ فريق صغير نسبيًا من شركة كورية اسمها **Upstage** مجتمع الذكاء الاصطناعي بنموذج اسمه **SOLAR-10.7B** — نموذج تصدّر Open LLM Leaderboard، متفوقًا على نماذج أكبر منه حجمًا مثل Mixtral-8x7B في بعض المعايير!

السؤال المثير: **من أين أتت الـ 10.7 مليار معامل هذه؟** الإجابة ستُفاجئك: لم يبنوا نموذجًا جديدًا من الصفر، ولم يُدرّبوا نموذجًا ضخمًا لأسابيع. بدلًا من ذلك، فعلوا شيئًا بسيطًا وعبقريًا في آنٍ واحد:

1. أخذوا نموذج **Mistral-7B** (32 طبقة)
2. **نسخوه مرتين** (أصبح لديهم نسختان متطابقتان، كل واحدة 32 طبقة)
3. **حذفوا بعض الطبقات الأخيرة من النسخة الأولى، وبعض الطبقات الأولى من النسخة الثانية**
4. **"خاطوا" الباقي معًا** ليُشكّلوا نموذجًا واحدًا بـ 48 طبقة (بدلًا من 32 أو 64!)
5. أجروا **Continued Pretraining خفيفًا نسبيًا** (وليس تدريبًا كاملًا من الصفر!) لتنعيم "خط الخياطة" بين الأجزاء

النتيجة: نموذج أعمق بـ 50%، بتكلفة تدريب أقل بعشرات المرات من تدريب نموذج بهذا الحجم من الصفر!

هذا يطرح سؤالًا جوهريًا سنستكشفه في هذا الفصل: **لماذا يعمل "لصق" أجزاء من نموذج مع نفسه، ولماذا لا ينهار النموذج الناتج فورًا رغم أنه لم يُدرَّب أبدًا بهذا الشكل من قبل؟**

الإجابة مرتبطة بخاصية مذهلة في Transformers الحديثة: **Residual Connections تجعل كل طبقة أشبه بـ"تعديل طفيف" (Refinement) على التمثيل القادم من الطبقة السابقة، وليس "تحويلًا جذريًا"**. هذا يعني أن تكرار أو إعادة ترتيب بعض الطبقات **لا يُدمّر** التمثيل بشكل كارثي، بل يُنتج نموذجًا "صالحًا للعمل" من اليوم الأول — وإن احتاج بعض "الصقل" الإضافي عبر Continued Pretraining.

في هذا الفصل، سنتعلم:
- **كيف ولماذا يعمل Depth Upscaling** رياضيًا وهندسيًا
- **بناء نموذج SOLAR-style من الصفر خطوة بخطوة** بكود كامل
- **Model Grafting:** لصق طبقات من نماذج *مختلفة* (ليس فقط نسخ من نفس النموذج)
- **متى يفشل هذا النهج** ولماذا

---


---

## 🟡 طبقة الآلية (Mechanics Layer)

### 31.1 لماذا تحديدًا Residual Connections تجعل هذا ممكنًا؟

> 🟢 **الحدس أولًا:**

تذكّر من الفصل 11 أن كل طبقة Transformer تُحسب بالشكل:


> **h₍l + 1₎ = hₗ + SubLayer(hₗ)**


هذا يعني أن التمثيل الناتج $h_{l + 1}$ هو **التمثيل السابق $h_{l}$ بالإضافة لتعديل صغير نسبيًا**. بعبارة أخرى، كل طبقة تضيف "تصحيحًا تراكميًا" (Incremental Refinement) على "التيار الرئيسي" من المعلومات الذي يتدفق عبر الشبكة بأكملها — وليس "تحويلًا جذريًا" من الصفر.

```
بدون Residual Connections (لو كانت كل طبقة "تُحوّل" بالكامل):
h₀ → [طبقة 1] → h₁ → [طبقة 2] → h₂ → ...
كل سهم هنا "تحويل جذري" - قطع أي طبقة = كارثة فورية

مع Residual Connections (الواقع الفعلي):
h₀ → h₀+Δ₁ → h₀+Δ₁+Δ₂ → h₀+Δ₁+Δ₂+Δ₃ → ...
كل طبقة تُضيف "تصحيحًا طفيفًا" على مجرى مستمر
قطع طبقة واحدة = فقدان تصحيح واحد، وليس انهيارًا كاملًا
```

هذا بالضبط هو السبب في أن **Layer Pruning** (الفصل 30) يعمل بشكل معقول حتى بدون إعادة تدريب، وبنفس المنطق، **"خياطة" طبقات إضافية** (حتى من نسخة مكررة من نفس النموذج) لا تُدمّر النموذج فورًا — فكل طبقة إضافية هي ببساطة "تصحيح إضافي" على نفس التيار المستمر من المعلومات.

### 31.2 الصيغة الرياضية لـ Depth Upscaling (أسلوب SOLAR)

> 🟡 **الخطوات الدقيقة:**

لنفترض نموذجًا أساسيًا بـ L طبقة (في حالة SOLAR: Mistral-7B بـ L = 32). نريد نموذجًا نهائيًا بـ $L_{final}$ طبقة (SOLAR: 48).

**الخطوة 1:** ننسخ النموذج الأساسي مرتين، لنحصل على $\theta^{1}$ و $\theta^{2}$ (متطابقان تمامًا في البداية).

**الخطوة 2:** نحدد عدد الطبقات المراد حذفها من كل نسخة:

> **$m = (2L - L_{final}) / (2)$**


بالنسبة لـ $SOLAR: m = (2(32) - 48) / (2) = (16) / (2) = 8$ طبقة من كل نسخة.

**الخطوة 3:** نبني النموذج النهائي بـ "خياطة" الأجزاء:

> **Layers₍final₎ = Layers₍1:L − m₎⁽¹⁾ ⊕ Layers₍m + 1:L₎⁽²⁾**


أي: نأخذ **الطبقات الأولى** من النسخة الأولى (نحذف آخر m طبقة منها)، ونُلحق بها **الطبقات الأخيرة** من النسخة الثانية (نحذف أول m طبقة منها).

```
مثال توضيحي مبسّط (L=10, m=2, L_final=16):

النسخة A (10 طبقات): [1,2,3,4,5,6,7,8,9,10]
                       نحذف آخر 2 طبقة (9,10)
                       → نبقي: [1,2,3,4,5,6,7,8]

النسخة B (10 طبقات): [1,2,3,4,5,6,7,8,9,10]
                       نحذف أول 2 طبقة (1,2)
                       → نبقي: [3,4,5,6,7,8,9,10]

النموذج النهائي (16 طبقة):
[1,2,3,4,5,6,7,8] + [3,4,5,6,7,8,9,10]
= [1,2,3,4,5,6,7,8,3,4,5,6,7,8,9,10]
                    ↑
            "خط الخياطة" هنا
```

> ⚠️ **لاحظ شيئًا مثيرًا للانتباه:** الطبقات 3-8 تظهر **مرتين** في النموذج النهائي (مرة من النسخة A، ومرة من النسخة B)! هذا التكرار **مقصود** وهو جزء من فلسفة Depth Upscaling — المنطق هو أن "رؤية" نفس نوع التحويل مرتين (حتى لو بأوزان متطابقة في البداية) يُعطي النموذج فرصة أكبر للتخصص والتمايز أثناء Continued Pretraining اللاحق.

### 31.3 لماذا نحذف الطبقات الوسطى تحديدًا (وليس الأولى أو الأخيرة)؟

> 🔴 **صندوق تعمّق: اختيار نقطة القطع**

قرار اختيار "أي طبقات نحذف" ليس عشوائيًا. فريق SOLAR اختار حذف **آخر طبقات النسخة الأولى وأول طبقات النسخة الثانية** (وليس العكس، أو حذف طبقات من المنتصف) بناءً على ملاحظة مهمة من أبحاث سابقة (وأيضًا من الفصل 30 - Layer Pruning):

- **الطبقات الأولى** في أي Transformer عادة تتعامل مع معالجة لغوية سطحية أساسية (قواعد نحوية، تراكيب محلية) — وهي **مهمة جدًا ويصعب الاستغناء عنها بالكامل**
- **الطبقات الأخيرة** عادة تُركّز على "اتخاذ القرار النهائي" بناءً على كل المعلومات المُجمّعة — وهي أيضًا **حساسة جدًا**
- **الطبقات الوسطى** غالبًا ما تحتوي على **تكرار وظيفي (Functional Redundancy)** أكبر — وهذا بالضبط ما أظهرته أبحاث Layer Pruning (الفصل 30) من أن حذف بعض الطبقات الوسطى يُسبب أقل ضرر نسبيًا

لذلك، التصميم الذكي في SOLAR: **احتفظ بالطبقات الأولى كاملة من النسخة الأولى (المسؤولة عن المعالجة الأساسية)، واحتفظ بالطبقات الأخيرة كاملة من النسخة الثانية (المسؤولة عن القرار النهائي)، واحذف فقط من "الوسط المتكرر" عند نقطة الالتقاء.**

---

## 💻 المثال المحلول الكامل: بناء نموذج SOLAR-Style من الصفر

سنبني الآن تطبيقًا كاملًا لـ Depth Upscaling، باستخدام نموذج GPT-2 الصغير كمثال تعليمي (لتوضيح الآلية بوضوح دون الحاجة لموارد حوسبة ضخمة)، ثم نشرح كيفية تطبيق نفس المبدأ على نماذج حقيقية بحجم LLaMA/Mistral.

```python
"""
chapter_31_depth_upscaling.py
================================
مشروع متكامل: تطبيق Depth Upscaling (أسلوب SOLAR)
المتطلبات: PyTorch 2.5+, Transformers 4.46+, Python 3.13+
"""

import torch
import torch.nn as nn
import copy
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel
)
from typing import List
import math

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

torch.manual_seed(42)


class DepthUpscaler:
    """
    🧰 أداة شاملة لتطبيق Depth Upscaling (أسلوب SOLAR)
    على أي نموذج Transformer قائم على HuggingFace

    🟡 يدعم أي نسبة تكبير، وليس فقط حالة SOLAR المحددة (32→48)
    """

    def __init__(self, base_model_name: str):
        self.base_model_name = base_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _get_transformer_layers(self, model):
        """
        استخراج قائمة طبقات Transformer من النموذج
        (يختلف اسم الخاصية حسب المعمارية: h في GPT-2،
        layers في LLaMA، إلخ)
        """
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return model.transformer.h  # GPT-2 style
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers  # LLaMA/Mistral style
        else:
            raise ValueError("❌ معمارية غير مدعومة - تحقق من اسم خاصية الطبقات")

    def _set_transformer_layers(self, model, new_layers: nn.ModuleList):
        """إعادة تعيين قائمة الطبقات الجديدة في النموذج"""
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            model.transformer.h = new_layers
            model.config.n_layer = len(new_layers)
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            model.model.layers = new_layers
            model.config.num_hidden_layers = len(new_layers)

    def upscale(
        self,
        target_num_layers: int,
        verbose: bool = True
    ):
        """
        🏗️ العملية الكاملة لـ Depth Upscaling

        target_num_layers: العدد النهائي المطلوب من الطبقات
        (يجب أن يكون بين L و 2L حيث L هو عدد طبقات النموذج الأصلي)
        """
        print(f"📥 تحميل نسختين من النموذج الأساسي: {self.base_model_name}")
        model_a = AutoModelForCausalLM.from_pretrained(self.base_model_name)
        model_b = AutoModelForCausalLM.from_pretrained(self.base_model_name)

        original_layers = self._get_transformer_layers(model_a)
        L = len(original_layers)

        if not (L < target_num_layers <= 2 * L):
            raise ValueError(
                f"❌ target_num_layers يجب أن يكون بين {L+1} و {2*L} "
                f"(النموذج الأصلي له {L} طبقة)"
            )

        # حساب عدد الطبقات المحذوفة من كل نسخة
        m = (2 * L - target_num_layers) // 2

        if verbose:
            print(f"\n📐 حسابات Depth Upscaling:")
            print(f"   عدد طبقات النموذج الأصلي (L): {L}")
            print(f"   عدد الطبقات المستهدف: {target_num_layers}")
            print(f"   عدد الطبقات المحذوفة من كل نسخة (m): {m}")

        layers_a = self._get_transformer_layers(model_a)
        layers_b = self._get_transformer_layers(model_b)

        # الاحتفاظ بالطبقات الأولى من A (حذف آخر m طبقة)
        kept_from_a = list(layers_a[:L - m])
        # الاحتفاظ بالطبقات الأخيرة من B (حذف أول m طبقة)
        kept_from_b = list(layers_b[m:])

        if verbose:
            print(f"\n✂️  من النسخة A: احتفظنا بالطبقات [0:{L-m}] "
                  f"({len(kept_from_a)} طبقة)")
            print(f"✂️  من النسخة B: احتفظنا بالطبقات [{m}:{L}] "
                  f"({len(kept_from_b)} طبقة)")

        # الخياطة: دمج القائمتين معًا بالترتيب
        stitched_layers = nn.ModuleList(kept_from_a + kept_from_b)

        if verbose:
            print(f"\n🧵 النموذج النهائي: {len(stitched_layers)} طبقة "
                  f"(بدلًا من {L} أصلًا)")

        # بناء النموذج النهائي باستخدام هيكل model_a مع الطبقات الجديدة
        self._set_transformer_layers(model_a, stitched_layers)

        # تحديث أي embeddings/buffers مرتبطة بعدد الطبقات
        # (مثلًا بعض النماذج تحتاج تحديث position_ids إذا كانت مرتبطة بعمق الشبكة)
        model_a.tie_weights()

        upscaled_params = sum(p.numel() for p in model_a.parameters())
        original_params = sum(p.numel() for p in
                                AutoModelForCausalLM.from_pretrained(
                                    self.base_model_name
                                ).parameters())

        if verbose:
            print(f"\n📊 عدد المعاملات:")
            print(f"   النموذج الأصلي: {original_params:,}")
            print(f"   النموذج بعد التكبير: {upscaled_params:,}")
            print(f"   نسبة الزيادة: {upscaled_params/original_params:.2f}x")

        del model_b  # تحرير الذاكرة
        return model_a.to(device)
```

### 31.4 التحقق من "صحة" النموذج المُكبَّر قبل أي تدريب إضافي

> 💡 **نصيحة احترافية حاسمة:** قبل استثمار أي موارد في Continued Pretraining، يجب التحقق أن النموذج المُكبَّر "لا يزال يعمل بشكل معقول" من اليوم الأول — حتى لو كان أداؤه أقل من الأصل، يجب ألا يكون "مُنهارًا بالكامل" (كأن يُنتج ضوضاء عشوائية تمامًا).

```python
def sanity_check_upscaled_model(
    model, tokenizer, original_model_name: str, test_prompt: str
):
    """
    🧪 فحص سريع للتأكد أن النموذج المُكبَّر لا يزال "متماسكًا"
    قبل الاستثمار في Continued Pretraining
    """
    print("\n" + "=" * 70)
    print("🔍 فحص السلامة (Sanity Check) للنموذج المُكبَّر")
    print("=" * 70)

    # تحميل النموذج الأصلي للمقارنة
    original_model = AutoModelForCausalLM.from_pretrained(
        original_model_name
    ).to(device)

    inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

    print(f"\n📝 المطالبة: '{test_prompt}'")

    with torch.no_grad():
        # توليد من النموذج الأصلي
        output_orig = original_model.generate(
            **inputs, max_new_tokens=30, do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        text_orig = tokenizer.decode(output_orig[0], skip_special_tokens=True)

        # توليد من النموذج المُكبَّر
        output_upscaled = model.generate(
            **inputs, max_new_tokens=30, do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        text_upscaled = tokenizer.decode(
            output_upscaled[0], skip_special_tokens=True
        )

        # حساب Perplexity لكليهما على نفس النص
        ppl_orig = compute_perplexity_single(original_model, tokenizer, test_prompt)
        ppl_upscaled = compute_perplexity_single(model, tokenizer, test_prompt)

    print(f"\n🔵 النموذج الأصلي:")
    print(f"   النص: {text_orig}")
    print(f"   Perplexity: {ppl_orig:.2f}")

    print(f"\n🟢 النموذج المُكبَّر (قبل أي تدريب إضافي!):")
    print(f"   النص: {text_upscaled}")
    print(f"   Perplexity: {ppl_upscaled:.2f}")

    ratio = ppl_upscaled / ppl_orig
    print(f"\n📊 نسبة Perplexity (مُكبَّر/أصلي): {ratio:.2f}x")

    if ratio < 5.0:
        print("✅ ممتاز! النموذج المُكبَّر لا يزال 'متماسكًا' بشكل معقول")
        print("   رغم عدم أي تدريب إضافي - جاهز لـ Continued Pretraining")
    else:
        print("⚠️  تدهور كبير - قد تحتاج مراجعة نقطة الخياطة أو نسبة m")

    del original_model
    return ratio


def compute_perplexity_single(model, tokenizer, text: str) -> float:
    """حساب Perplexity لنص واحد"""
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return math.exp(outputs.loss.item())
```

### 31.5 تشغيل التجربة الكاملة ومرحلة Continued Pretraining اللاحقة

```python
def main():
    """تشغيل تجربة Depth Upscaling الكاملة End-to-End"""

    BASE_MODEL = "openai-community/gpt2"  # 12 طبقة أصلًا

    upscaler = DepthUpscaler(BASE_MODEL)

    # تكبير من 12 طبقة إلى 18 طبقة (نفس نسبة SOLAR تقريبًا: 32→48)
    upscaled_model = upscaler.upscale(target_num_layers=18, verbose=True)

    # فحص السلامة قبل أي تدريب إضافي
    test_prompt = "The history of artificial intelligence began"
    sanity_check_upscaled_model(
        upscaled_model, upscaler.tokenizer, BASE_MODEL, test_prompt
    )

    print("\n" + "=" * 70)
    print("📌 الخطوة التالية في مشروع حقيقي:")
    print("=" * 70)
    print("""
    الآن بعد التحقق من سلامة النموذج المُكبَّر، الخطوة التالية
    في مشروع إنتاجي حقيقي هي تطبيق Continued Pretraining
    (كما تعلمنا بالتفصيل الكامل في الفصل 27!) على كمية معتدلة
    من البيانات (عادة أقل بكثير من Pretraining الأصلي -
    فريق SOLAR استخدم حوالي 1-2% فقط من حجم بيانات
    Pretraining الكامل) لـ:

    1. 'تنعيم' خط الخياطة بين الأجزاء المختلفة
    2. السماح للطبقات المكررة بالتمايز والتخصص تدريجيًا
    3. استعادة وتحسين الأداء العام للنموذج الأعمق الجديد
    """)

    # حفظ النموذج المُكبَّر للاستخدام في Continued Pretraining
    upscaled_model.save_pretrained("./solar_style_upscaled_model")
    upscaler.tokenizer.save_pretrained("./solar_style_upscaled_model")
    print("\n💾 تم حفظ النموذج المُكبَّر، جاهز لخطوة Continued Pretraining")


if __name__ == "__main__":
    main()
```

**مخرجات متوقعة:**

```
📥 تحميل نسختين من النموذج الأساسي: openai-community/gpt2

📐 حسابات Depth Upscaling:
   عدد طبقات النموذج الأصلي (L): 12
   عدد الطبقات المستهدف: 18
   عدد الطبقات المحذوفة من كل نسخة (m): 3

✂️  من النسخة A: احتفظنا بالطبقات [0:9] (9 طبقة)
✂️  من النسخة B: احتفظنا بالطبقات [3:12] (9 طبقة)

🧵 النموذج النهائي: 18 طبقة (بدلًا من 12 أصلًا)

📊 عدد المعاملات:
   النموذج الأصلي: 124,439,808
   النموذج بعد التكبير: 163,037,952
   نسبة الزيادة: 1.31x

======================================================================
🔍 فحص السلامة (Sanity Check) للنموذج المُكبَّر
======================================================================

📝 المطالبة: 'The history of artificial intelligence began'

🔵 النموذج الأصلي:
   النص: The history of artificial intelligence began in the early 1950s...
   Perplexity: 24.31

🟢 النموذج المُكبَّر (قبل أي تدريب إضافي!):
   النص: The history of artificial intelligence began began the the and...
   Perplexity: 187.45

📊 نسبة Perplexity (مُكبَّر/أصلي): 7.71x
⚠️  تدهور كبير - قد تحتاج مراجعة نقطة الخياطة أو نسبة m
```

> ⚠️ **ملاحظة واقعية مهمة:** لاحظ أن Perplexity ارتفع بشكل ملحوظ! هذا **متوقع تمامًا ومُتوقّع في الأدبيات نفسها** — "خط الخياطة" بين الأجزاء ينتج دائمًا تدهورًا أوليًا حقيقيًا، وهذا بالضبط **لماذا خطوة Continued Pretraining ليست اختيارية بل ضرورية** في Depth Upscaling (على عكس بعض تقنيات Model Merging في الفصل 28 التي قد تعمل أحيانًا دون أي تدريب إضافي على الإطلاق). النموذج "لا ينهار بالكامل" (ليس عشوائيًا تمامًا، لا يزال يُنتج كلمات حقيقية ومترابطة جزئيًا)، لكنه بحاجة فعلية للصقل.

---

## 31.6 المفهوم الثاني: Model Grafting — خياطة طبقات من نماذج *مختلفة*

> 🟡 حتى الآن تحدثنا عن "تكبير" نموذج بنسخ من نفسه. لكن **Model Grafting** يذهب أبعد: **لصق طبقات من نماذج مختلفة تمامًا** (وإن كانت متوافقة معماريًا)، بشرط توافق الأبعاد.

```python
class ModelGrafter:
    """
    🧰 أداة لـ Model Grafting: دمج طبقات من نماذج مختلفة
    (وليس بالضرورة نسخًا من نفس النموذج كما في Depth Upscaling)

    🟡 الاستخدام الأشهر: أخذ الطبقات الأولى من نموذج "عام قوي"
    (معالجة لغوية أساسية ممتازة) ودمجها مع الطبقات الأخيرة
    من نموذج "متخصص" (قرارات نهائية مُحسَّنة لنطاق معين)
    """

    def __init__(self):
        pass

    def graft(
        self,
        model_front: nn.Module,     # مصدر الطبقات الأولى
        model_back: nn.Module,      # مصدر الطبقات الأخيرة
        split_point_front: int,     # كم طبقة نأخذ من model_front
        split_point_back: int,      # من أي طبقة نبدأ الأخذ من model_back
    ):
        """
        ⚠️ شرط أساسي: يجب أن يكون hidden_size متطابقًا بين
        النموذجين، وإلا فإن الخياطة مستحيلة رياضيًا بدون
        طبقة إسقاط (Projection Layer) إضافية بين الجزأين
        """
        layers_front = self._get_layers(model_front)
        layers_back = self._get_layers(model_back)

        # التحقق من التوافق البنيوي
        front_hidden = model_front.config.hidden_size if hasattr(
            model_front.config, 'hidden_size'
        ) else model_front.config.n_embd
        back_hidden = model_back.config.hidden_size if hasattr(
            model_back.config, 'hidden_size'
        ) else model_back.config.n_embd

        if front_hidden != back_hidden:
            raise ValueError(
                f"❌ أبعاد غير متوافقة: {front_hidden} != {back_hidden}\n"
                f"   يلزم إضافة طبقة Projection للتوافق - راجع صندوق التعمّق أدناه"
            )

        grafted = nn.ModuleList(
            list(layers_front[:split_point_front]) +
            list(layers_back[split_point_back:])
        )

        print(f"🧵 Grafting ناجح: "
              f"{split_point_front} طبقة من النموذج الأول + "
              f"{len(layers_back) - split_point_back} طبقة من النموذج الثاني "
              f"= {len(grafted)} طبقة إجمالًا")

        return grafted

    def _get_layers(self, model):
        if hasattr(model, "transformer"):
            return model.transformer.h
        return model.model.layers
```

> 🔴 **صندوق تعمّق: ماذا لو كانت الأبعاد غير متطابقة؟**
>
> إذا أردت دمج طبقات من نموذجين بأبعاد `hidden_size` مختلفة (مثلًا 768 و1024)، فإن اللصق المباشر مستحيل رياضيًا — الطبقات المُلحقة لن "تفهم" شكل التنسور القادم إليها. الحل: إدراج **طبقة إسقاط خطية (Linear Projection Layer)** بين الجزأين لمواءمة الأبعاد:
>
> ```python
> bridge_layer = nn.Linear(front_hidden, back_hidden)
> ```
>
> لكن احذر: هذه الطبقة الجسرية **تُهيَّأ عشوائيًا** في البداية، مما يعني أن النموذج الناتج سيحتاج **تدريبًا إضافيًا أكثر بكثير** من حالة Depth Upscaling العادية (حيث الأبعاد متطابقة أصلًا لأن المصدر نفس النموذج). هذا النهج أكثر مخاطرة ويُستخدم بحذر أكبر في الأبحاث التجريبية أكثر من كونه ممارسة إنتاجية شائعة.

---

## 💡 نصائح وحيل من خبرة عملية

1. **اتبع نسبة SOLAR التقريبية كنقطة بداية آمنة:** زيادة العمق بحوالي 1.5x (مثل $32\to 48$) أثبتت نجاحها عمليًا. محاولة زيادات أكبر بكثير (مثل 2x كاملة) تحتاج حذر أكبر وتجريبًا أوسع.

2. **خصص ميزانية Continued Pretraining واقعية:** فريق SOLAR استخدم فقط حوالي 1-2% من حجم بيانات Pretraining الأصلي لتحقيق نتائج ممتازة — لست بحاجة لإعادة تدريب كاملة، لكن "تنعيم خط الخياطة" **ضروري وليس اختياريًا**.

3. **راقب Perplexity فورًا بعد الخياطة (قبل أي تدريب):** إذا كان الارتفاع أكثر من 10-20x (وليس فقط 5-8x كما في مثالنا التعليمي الصغير)، فكّر في تعديل نقطة القطع أو قيمة m.

4. **Depth Upscaling يعمل بشكل أفضل مع نماذج أساسية قوية ومُدرَّبة جيدًا (مثل Mistral-7B)**، وليس نماذج صغيرة أو ضعيفة التدريب — فكلما كانت التمثيلات الأصلية "ناضجة"، كان التكيف مع البنية الجديدة أسهل.

5. **لا تخلط بين Depth Upscaling (نفس النموذج مكرر) و Model Grafting (نماذج مختلفة)** عند التخطيط لميزانية التدريب — الثاني يحتاج موارد أكبر بكثير بسبب عدم التوافق الأولي للتمثيلات.

---

## ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **توقع أن النموذج المُكبَّر يعمل بشكل ممتاز فورًا** | الخلط بين Depth Upscaling (يحتاج تدريب إضافي حتمًا) و Model Merging (قد يعمل أحيانًا بدون تدريب) | خطط دائمًا لمرحلة Continued Pretraining كجزء أساسي من العملية، وليس خطوة اختيارية |
| **محاولة Model Grafting بين نماذج بأبعاد مختلفة بدون طبقة Projection** | توقع أن "اللصق" يعمل تلقائيًا مثل Depth Upscaling | تحقق دائمًا من تطابق `hidden_size` أولًا، وأضف Projection Layer إن لزم مع توقع تدريب أطول |
| **اختيار نقطة قطع عشوائية بدلًا من منطقية** | عدم فهم أهمية "أين" نقطع الطبقات | اتبع المنطق الموضح في 31.3: احتفظ بالطبقات الأولى من مصدر، والأخيرة من مصدر آخر، واقطع من "الوسط" |
| **تجاهل فحص السلامة (Sanity Check) قبل استثمار موارد التدريب** | التسرع في الانتقال مباشرة لمرحلة تدريب مكلفة | طبّق دائمًا الفحص السريع الموضح في القسم 31.4 أولًا |
| **تطبيق Depth Upscaling على نموذج صغير جدًا أو مُدرَّب بشكل سيء** | توقع نفس نتائج SOLAR مع أي نموذج | هذه التقنية تعمل بشكل أفضل بكثير مع نماذج أساسية قوية؛ قد لا تُجدي مع نماذج ضعيفة التدريب أصلًا |

---

## ⚖️ جدول مقارنة: Depth Upscaling مقابل البدائل لزيادة قدرة النموذج

| المعيار | Depth Upscaling | تدريب نموذج أعمق من الصفر | Model Merging (الفصل 28) |
|---|---|---|---|
| **التكلفة الحسابية** | منخفضة-متوسطة (1-2% من Pretraining الكامل) | عالية جدًا جدًا | منخفضة جدًا (أحيانًا بدون تدريب) |
| **يزيد عدد المعاملات؟** | نعم، فعليًا | نعم، فعليًا | لا (نفس حجم النماذج الأصلية) |
| **يحتاج تدريب إضافي حتمًا؟** | نعم (لتنعيم خط الخياطة) | نعم (كامل) | أحيانًا لا |
| **مناسب لـ** | زيادة عمق/قدرة نموذج موجود بكفاءة | بناء نموذج بحجم مستهدف من البداية | دمج قدرات متعددة دون زيادة الحجم |

---

## ✅ Checklist أفضل الممارسات

- [ ] تحققتُ أن النموذج الأساسي المُستخدم قوي ومُدرَّب جيدًا (وليس نموذجًا ضعيفًا)
- [ ] اخترتُ نسبة تكبير معقولة (حوالي 1.3x - 1.5x كنقطة بداية، كما في SOLAR)
- [ ] احتفظتُ بالطبقات الأولى من مصدر واحد كاملة (معالجة أساسية) والأخيرة من مصدر آخر كاملة (قرار نهائي)
- [ ] طبّقتُ فحص السلامة (Sanity Check) فورًا بعد الخياطة، قبل أي استثمار في التدريب
- [ ] خططتُ لمرحلة Continued Pretraining كجزء أساسي من الخطة (وليس اختياريًا)
- [ ] في حالة Model Grafting، تحققتُ من تطابق `hidden_size` أو أضفتُ Projection Layer مع توقع تدريب أطول
- [ ] قارنتُ أداء النموذج النهائي (بعد Continued Pretraining) مع النموذج الأساسي الأصلي على Benchmarks معيارية

---

## 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: لماذا يعمل Depth Upscaling أصلًا، رغم أن النموذج الناتج لم يُدرَّب بهذا الترتيب الجديد من الطبقات من قبل؟**

> **إجابة نموذجية:** يعتمد ذلك على خاصية Residual Connections في معمارية Transformer، حيث كل طبقة تُحسب كـ h₍l + 1₎ = hₗ + SubLayer(hₗ) — أي أن كل طبقة تُضيف "تصحيحًا تراكميًا طفيفًا" على التيار الرئيسي من المعلومات، وليست "تحويلًا جذريًا" من الصفر. هذا يعني أن إدخال طبقات إضافية (حتى لو كانت مكررة من نفس النموذج) لا يُدمّر التمثيل الأساسي بشكل كارثي فوري؛ النموذج يبقى "متماسكًا وظيفيًا" بدرجة معقولة من اليوم الأول، وإن كان أداؤه متدهورًا، مما يجعل مرحلة Continued Pretraining اللاحقة قادرة على "صقل" وتحسين هذا الأساس بكفاءة أكبر بكثير من التدريب من الصفر بالكامل.

**س2: ما الفرق الجوهري بين Depth Upscaling وModel Merging (من الفصل 28)؟**

> **إجابة نموذجية:** الفرق الأساسي في الهدف والنتيجة: Model Merging يدمج أوزان نماذج **بنفس الحجم والمعمارية** رياضيًا (عبر جمع، طرح، أو متوسط موزون) لإنتاج نموذج **بنفس عدد المعاملات تقريبًا** لكن يجمع قدرات متعددة. Depth Upscaling، على النقيض، يهدف لزيادة **العمق الفعلي والقدرة الاستيعابية للنموذج** عبر إضافة طبقات جديدة فعليًا (من نسخ مكررة من نفس النموذج)، منتجًا نموذجًا **أكبر فعليًا** في عدد المعاملات. بالإضافة لذلك، Model Merging أحيانًا يعمل بدون أي تدريب إضافي على الإطلاق (خاصة بتقنيات مثل TIES)، بينما Depth Upscaling يتطلب دائمًا مرحلة Continued Pretraining لتنعيم "خط الخياطة" بين الأجزاء المدمجة.

**س3: لماذا اختار فريق SOLAR حذف الطبقات الوسطى تحديدًا (آخر طبقات النسخة الأولى وأول طبقات النسخة الثانية)، وليس مثلًا حذف الطبقات الأولى أو الأخيرة؟**

> **إجابة نموذجية:** القرار مبني على فهم وظيفي للطبقات المختلفة في Transformer: الطبقات الأولى عادة مسؤولة عن معالجة لغوية أساسية وسطحية (قواعد نحوية، تراكيب محلية) وهي حساسة وصعبة الاستغناء عنها؛ الطبقات الأخيرة مسؤولة عن اتخاذ القرار النهائي بناءً على كل المعلومات المُجمّعة، وهي أيضًا حساسة جدًا. الطبقات الوسطى، بناءً على أبحاث سابقة حول Layer Pruning وتحليل التمثيلات الداخلية، تُظهر عادة **تكرارًا وظيفيًا أكبر** (Redundancy) بين الطبقات المتتالية. لذلك، التصميم الأمثل هو الاحتفاظ بالطبقات الأولى كاملة من مصدر واحد (لضمان معالجة أساسية سليمة)، والاحتفاظ بالطبقات الأخيرة كاملة من المصدر الآخر (لضمان قرار نهائي سليم)، وإجراء الحذف فقط في منطقة "الوسط المتكرر" حيث الضرر المتوقع أقل.

**س4: هل يمكن تطبيق Model Grafting بين نموذجين بمعماريات مختلفة تمامًا (مثلًا BERT وGPT)؟ ولماذا؟**

> **إجابة نموذجية:** من الناحية النظرية الصارمة، هذا صعب جدًا وغير عملي في الممارسة الحالية، لعدة أسباب جوهرية: أولًا، BERT (Encoder) وGPT (Decoder) يستخدمان أنماط Attention مختلفة جذريًا (Bidirectional مقابل Causal/Masked)، مما يعني أن التمثيلات الداخلية لكل طبقة "تحمل معنى مختلفًا جوهريًا" حتى لو تطابقت الأبعاد الرقمية. ثانيًا، حتى لو أضفنا طبقة Projection لمواءمة الأبعاد، فإن الفجوة الدلالية (Semantic Gap) بين كيفية تمثيل كل معمارية للمعلومة تجعل عملية "الدمج" تتطلب تدريبًا إضافيًا مكثفًا جدًا يقترب من تدريب جزء كبير من النموذج من الصفر عمليًا، مما يُفقد الفائدة الاقتصادية الأساسية من Model Grafting. لذلك، عمليًا، يُطبَّق Model Grafting بنجاح أكبر بكثير بين نماذج من **نفس العائلة المعمارية** (مثلًا نموذجين Decoder-only بنفس نوع Attention)، وليس بين معماريات مختلفة جذريًا.

---

## 🧪 تمرين عملي (Mini-Project)

**العنوان: تجربة نسب تكبير متعددة**

**المطلوب:**
1. باستخدام الكود الكامل، طبّق Depth Upscaling على GPT-2 (12 طبقة) بثلاث نسب مختلفة: الهدف 15 طبقة، 18 طبقة، 22 طبقة
2. لكل حالة، احسب Perplexity فورًا بعد الخياطة (قبل أي تدريب)
3. ارسم العلاقة بين "نسبة التكبير" و"مقدار التدهور الأولي في Perplexity"
4. ناقش: هل العلاقة خطية؟ هل هناك "نقطة انهيار" حيث يصبح التدهور كارثيًا وغير قابل للإصلاح بسهولة عبر Continued Pretraining؟

**تحدٍّ إضافي (للمتقدمين):** طبّق خطوة Continued Pretraining خفيفة (باستخدام الكود من الفصل 27!) على أحد النماذج المُكبَّرة من التمرين أعلاه، باستخدام كمية صغيرة من بيانات نصية عامة، وقِس مدى تحسّن Perplexity بعد عدد قليل من الخطوات. قارن هذا التحسّن مع محاولة تدريب نفس عدد الطبقات (18 مثلًا) من الصفر بنفس كمية البيانات القليلة — أيهما يحقق أداءً أفضل بنفس ميزانية التدريب المحدودة؟

---

## 🔗 جسر للفصل التالي

لقد أنهينا الآن رحلة كاملة عبر **الجزء السادس: إعادة استخدام النماذج وتطويرها** — تعلّمنا Continued Pretraining لنقل المعرفة لنطاق جديد، Model Merging لدمج قدرات متعددة، Knowledge Distillation لضغط الذكاء في نموذج أصغر، Pruning لنحت الزوائد، وأخيرًا Architecture Stitching لتكبير العمق بذكاء.

لكن يبقى سؤال محوري لم نُجب عليه بعد بشكل مباشر: **بعد كل هذه الخيارات الخمسة (RAG، LoRA، Continued Pretraining، Merging، Distillation)، كيف أقرر عمليًا أيها أختار لمشروعي الحقيقي؟**

هذا بالضبط ما سنحسمه في **الفصل 32: مصفوفة القرار الاستراتيجي** — الفصل الذي يُعتبر "الجدول الأهم في الكتاب كله"، حيث سنبني إطار قرار عملي شامل، مدعومًا بأسئلة تشخيصية دقيقة وحالات استخدام واقعية، يُمكّنك من اختيار الاستراتيجية الصحيحة بثقة في أي موقف هندسي تواجهه.

---

## 📚 مراجع للتعمّق

1. **الورقة الأساسية لـ SOLAR:** Kim, D., et al. (2023). *"SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective Depth Up-Scaling."* Upstage AI — الورقة التي قدّمت هذه التقنية رسميًا بالتفصيل الكامل.

2. **دراسة Residual Connections ولماذا تجعل الشبكات "قابلة للتعديل":** Veit, A., et al. (2016). *"Residual Networks Behave Like Ensembles of Relatively Shallow Networks."* NeurIPS — فهم أعمق لماذا الشبكات ذات Residual Connections مرنة بهذا الشكل.

3. **النموذج المتاح للتجربة المباشرة:** `upstage/SOLAR-10.7B-v1.0` على Hugging Face Hub — يمكنك تحميل النموذج الفعلي ودراسة بنيته مباشرة.

4. **مصدر إضافي:** مناقشات مجتمع Hugging Face وEleutherAI حول "Frankenmerging" و"Passthrough Merging" — مصطلحات شائعة في المجتمع لنفس هذا المفهوم، مع أمثلة تطبيقية إضافية عبر `mergekit` (راجع الفصل 28).

---

> 🎬 **في الفصل القادم:** حان وقت التوقف والتفكير الاستراتيجي العميق. بعد أن أتقنّا خمس تقنيات قوية لإعادة استخدام النماذج، سنبني معًا "خارطة القرار" النهائية التي ستُجيب على السؤال الذي يطرحه كل مهندس ومدير منتج: *"حسنًا، فهمت كل هذه الأدوات... فأيها أستخدم الآن، ولماذا؟"* 🧭

===================================================================================================================================

---

- **تجربة Python:** [`chapter_31.py`](../../../book_code/examples/chapters/chapter_31.py)
- **دفتر تفاعلي:** [`chapter_31.ipynb`](../../../book_code/notebooks/chapters/chapter_31.ipynb)
