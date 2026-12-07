# <span class="chapter-number">28 / 69</span> الفصل 28: دمج النماذج (Model Merging) {#chapter-28 .chapter-title}

![خريطة الفصل 28: الفصل 28: دمج النماذج (Model Merging)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-28.svg){.mind-map}

![مخطط مفاهيم الفصل 28: الفصل 28: دمج النماذج (Model Merging)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-28.svg){.concept-diagram}

## كيف تُنشئ نموذجًا جديدًا بدون تدريب واحد؟ — سحر الجبر الخطي في فضاء الأوزان

---

## 🟢 لماذا يهمّك هذا؟

توقف لحظة وفكّر في هذا السيناريو الغريب: لديك نموذجان، كلاهما مبنيان على نفس المعمارية الأساسية (لنقل LLaMA-7B):

- **النموذج A:** تم ضبطه (Fine-tuned) ليكون ممتازًا في البرمجة وحل المسائل الرياضية
- **النموذج B:** تم ضبطه ليكون ممتازًا في المحادثة بالعربية الفصحى وفهم السياق الثقافي

**السؤال الذي يبدو مستحيلًا:** هل يمكنني الحصول على نموذج واحد يجمع قوة كليهما، **بدون أي GPU، بدون أي بيانات تدريب، بدون أي خطوة Backpropagation واحدة**؟

الإجابة المذهلة: **نعم، ويستغرق الأمر دقائق على معالج عادي (CPU)!**

كيف؟ الفكرة تبدو كأنها سحر للوهلة الأولى: **ببساطة نجمع (أو ندمج بطريقة ذكية) أوزان النموذجين رياضيًا**. هذا يبدو غير منطقي — كيف يمكن لمتوسط حسابي بسيط بين مليارات الأرقام أن ينتج نموذجًا يعمل، ناهيك عن أن يكون أفضل؟

لكن الحقيقة المدهشة التي اكتشفها الباحثون: **النماذج المضبوطة من نفس النموذج الأساسي (Base Model) غالبًا ما تقع في "نفس الحوض" (Basin) في فضاء الخسارة (Loss Landscape)**. هذا يعني أن التحرك الخطي بينها في فضاء الأوزان **يبقى في منطقة منخفضة الخسارة**، مما يجعل الدمج ممكنًا ومُجديًا!

هذا المجال — **Model Merging** — أصبح في 2023-2024 واحدًا من أكثر المجالات نشاطًا في هندسة LLMs. العديد من النماذج المتصدرة على منصات مثل Open LLM Leaderboard هي في الحقيقة **نماذج مدموجة** (Merged Models) وليست نماذج مُدرّبة من الصفر!

في هذا الفصل، سنكتشف:
- **لماذا** يعمل دمج النماذج رياضيًا (الحدس والنظرية)
- **5 تقنيات دمج رئيسية:** من البسيط (Linear Averaging) إلى المتطور (TIES, DARE, SLERP)
- **بناء مكتبة دمج من الصفر** لفهم الآلية بعمق
- **استخدام `mergekit`** الأداة القياسية في الصناعة
- **متى** يفشل الدمج ولماذا

---


---

## 🟡 طبقة الآلية (Mechanics Layer)

### 28.1 لماذا يعمل هذا أصلًا؟ الحدس الهندسي

> 🟢 **طبقة الحدس أولًا:**

تخيّل فضاء الخسارة (Loss Landscape) كأنه منظر جبلي معقّد، حيث الارتفاع يمثّل قيمة دالة الخسارة، والموقع الأفقي يمثّل قيم المعاملات.

عندما تُدرّب نموذجين A و B **انطلاقًا من نفس نقطة البداية** (نفس Base Model)، فإنهما يتحركان في هذا المنظر الجبلي، لكنهما **غالبًا ما ينتهيان في نفس "الوادي" الواسع** (نفس Basin)، حتى لو كانا في نقاط مختلفة بداخله.

```
فضاء الخسارة (مقطع مبسّط ثنائي البُعد):

الخسارة
  │
  │     ╱╲                           ╱╲
  │    ╱  ╲                         ╱  ╲      ← "جبل" (منطقة سيئة)
  │   ╱    ╲___________θ_merged____╱    ╲
  │  ╱      ╲    ×θ_A      ×θ_B   ╱      ╲
  │ ╱        ╲__╱__________╲____╱        ╲
  │╱         نفس الـ"وادي" الواسع          ╲
  └──────────────────────────────────────────→ فضاء المعاملات
       θ_base (نقطة البداية المشتركة)
```

**الفكرة الجوهرية:** إذا كان θ_A و θ_B في نفس الوادي، فإن أي نقطة على الخط الواصل بينهما (بما فيها المتوسط البسيط) **من المرجّح جدًا أن تبقى أيضًا في نفس الوادي**، وبالتالي تحافظ على أداء منخفض الخسارة نسبيًا — وأحيانًا تجمع مزايا الاثنين معًا!

هذه الظاهرة موثّقة علميًا في أبحاث **"Linear Mode Connectivity"** و **"Model Soups"** (Wortsman et al., 2022).

> ⚠️ **الشرط الحرج:** هذا **لا يعمل** إذا كان النموذجان من معماريات مختلفة، أو حتى من نفس المعمارية لكن مُدرّبين من نقطتي بداية عشوائيتين مختلفتين تمامًا (بدون Base مشترك). الدمج يتطلب **أصلًا مشتركًا**.

### 28.2 التقنية الأولى: Linear Averaging (Model Soups)

> 🟡 **الرياضيات:**

أبسط تقنية دمج ممكنة. إذا كان لدينا k نماذج بنفس المعمارية، ندمجها بأخذ المتوسط البسيط لكل معامل:


> **$\theta_{merged} = (1) / (k)\sum_{i=1}^{k}\theta_{i}$**


أو بشكل موزون (Weighted Averaging):


> **$\theta_{merged} = \sum_{i=1}^{k}w_{i} \cdot \theta_{i}$, حيث$\sum_{i}w_{i} = 1$**


```python
import torch
from typing import List, Dict

def linear_average_merge(
    state_dicts: List[Dict[str, torch.Tensor]],
    weights: List[float] = None
) -> Dict[str, torch.Tensor]:
    """
    دمج بسيط بالمتوسط الموزون لمجموعة من النماذج

    🟡 الأبسط والأسرع، لكن الأقل تحكمًا في حل التعارضات
    بين النماذج (كما سنرى لاحقًا مع TIES)
    """
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)

    assert abs(sum(weights) - 1.0) < 1e-6, "يجب أن يكون مجموع الأوزان = 1"

    merged_state_dict = {}

    # التحقق من تطابق المفاتيح (المعمارية) بين كل النماذج
    keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        assert set(sd.keys()) == keys, (
            "❌ النماذج لا تملك نفس البنية - لا يمكن الدمج الخطي!"
        )

    for key in keys:
        # تجميع موزون لنفس الطبقة عبر كل النماذج
        merged_tensor = sum(
            w * sd[key].float() for w, sd in zip(weights, state_dicts)
        )
        # إعادة التحويل لنفس نوع البيانات الأصلي
        merged_state_dict[key] = merged_tensor.to(state_dicts[0][key].dtype)

    return merged_state_dict
```

### 28.3 التقنية الثانية: Task Arithmetic — الجبر مع "متجهات المهام"

> 🟡 **الرياضيات — هذا هو المفهوم الأهم في الفصل كله:**

هنا تأتي الفكرة الثورية من ورقة Ilharco et al. (2023): بدلًا من التعامل مع الأوزان مباشرة، نُعرّف **متجه المهمة (Task Vector)**:


> **$\tau_{i} = \theta_{i}^{finetuned} - \theta_{base}$**


هذا المتجه يمثّل **"اتجاه التغيير"** الذي أحدثه الضبط الدقيق على النموذج — أي "ما تعلمه النموذج" مقارنة بنقطة البداية.

**الأمر المذهل:** يمكننا الآن التعامل مع هذه المتجهات بعمليات جبرية بسيطة!

**الجمع (لدمج قدرات متعددة):**

> **$\theta_{merged} = \theta_{base} + \lambda\sum_{i=1}^{k}\tau_{i}$**


**الطرح (لحذف سلوك غير مرغوب — Negation!):**

> **$\theta_{merged} = \theta_{base} - \lambda \cdot \tau_{unwanted}$**


هذا يعني أنه يمكنك حرفيًا **"طرح" سلوك سام أو غير مرغوب** من نموذج، إذا كان لديك نموذج تم ضبطه خصيصًا على ذلك السلوك!

```python
def compute_task_vector(
    base_state_dict: Dict[str, torch.Tensor],
    finetuned_state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    حساب متجه المهمة: الفرق بين النموذج المضبوط والنموذج الأساسي

    🟡 هذا هو "جوهر ما تعلمه النموذج" من الضبط الدقيق
    """
    task_vector = {}
    for key in base_state_dict:
        task_vector[key] = (
            finetuned_state_dict[key].float() - base_state_dict[key].float()
        )
    return task_vector


def apply_task_arithmetic(
    base_state_dict: Dict[str, torch.Tensor],
    task_vectors: List[Dict[str, torch.Tensor]],
    scaling_coefficients: List[float],
) -> Dict[str, torch.Tensor]:
    """
    تطبيق Task Arithmetic: دمج عدة متجهات مهام على النموذج الأساسي

    scaling_coefficients موجبة → إضافة القدرة (Task Addition)
    scaling_coefficients سالبة → حذف السلوك (Task Negation)

    💡 نصيحة: ابدأ بـ λ=1.0 لكل متجه، وقلّله إذا رأيت تدهورًا في الأداء
    """
    merged_state_dict = {}

    for key in base_state_dict:
        # ابدأ من النموذج الأساسي
        merged_value = base_state_dict[key].float().clone()

        # أضف كل متجه مهمة مع معامل التحجيم الخاص به
        for tv, lam in zip(task_vectors, scaling_coefficients):
            merged_value += lam * tv[key]

        merged_state_dict[key] = merged_value.to(base_state_dict[key].dtype)

    return merged_state_dict
```

> 🔴 **صندوق تعمّق: لماذا Task Arithmetic يعمل رياضيًا بشكل أفضل من Linear Averaging؟**
>
> الفرق الجوهري: Linear Averaging يتعامل مع $\theta_{i}$ مباشرة، بينما Task Arithmetic يتعامل مع **الفروقات** $\tau_{i}$. هذا مهم لأن:
>
> $\theta_{base} + \lambda_{1}\tau_{1} + \lambda_{2}\tau_{2} = \theta_{base} + \lambda_{1}(\theta_{1} - \theta_{base}) + \lambda_{2}(\theta_{2} - \theta_{base})$
>
> بينما Linear Averaging البسيط (بأوزان متساوية) هو حالة خاصة فقط عندما $\lambda_{1} = \lambda_{2} = 0.5$ ومجموعهما = 1. لكن Task Arithmetic يعطينا **حرية كاملة** في اختيار λ بشكل مستقل لكل متجه (حتى > 1 أو سالب)، مما يسمح بتحكم أدق بكثير، خصوصًا في Task Negation التي لا معنى لها إطلاقًا في إطار Averaging البسيط.

### 28.4 التقنية الثالثة: TIES-Merging — حل مشكلة "تداخل الإشارات"

> 🟡 **المشكلة التي يحلها TIES:**

عندما تدمج متجهين مهمة أو أكثر، تحدث مشكلة خطيرة: **تعارض الإشارة (Sign Conflict)**. تخيّل معاملًا معينًا $\theta_{i}$ حيث:
- متجه المهمة A يريد زيادته بمقدار + 0.5
- متجه المهمة B يريد تقليله بمقدار − 0.3

في Linear Averaging البسيط، النتيجة = + 0.1 — وهذا **قد يُلغي فائدة كلا التغييرين** بدلًا من دمجهما!

**TIES-Merging** (Yadav et al., 2023) يحل هذا عبر 3 خطوات ذكية:

```
خطوات TIES-Merging:

1️⃣ TRIM (التقليم):
   احتفظ فقط بأكبر k% من القيم في كل متجه مهمة (بالقيمة المطلقة)
   صفّر الباقي (قيم صغيرة = ضوضاء، لا تستحق الاحتفاظ بها)

2️⃣ ELECT SIGN (انتخاب الإشارة):
   لكل معامل، احسب مجموع الإشارات عبر كل متجهات المهام
   اختر الإشارة الأغلبية (Majority Vote) كـ "الإشارة الفائزة"

3️⃣ DISJOINT MERGE (الدمج المنفصل):
   ادمج فقط القيم التي تتفق إشارتها مع "الإشارة الفائزة"
   تجاهل (صفّر) القيم التي تتعارض مع الإشارة الفائزة
```

```python
def ties_merge(
    task_vectors: List[Dict[str, torch.Tensor]],
    trim_ratio: float = 0.2,  # احتفظ بأعلى 20% من القيم فقط
    scaling_coefficient: float = 1.0
) -> Dict[str, torch.Tensor]:
    """
    تطبيق TIES-Merging الكامل: Trim → Elect Sign → Disjoint Merge

    🟡 هذا يحل مشكلة "التشويش المتبادل" بين متجهات المهام المختلفة
    """
    merged_task_vector = {}
    keys = task_vectors[0].keys()

    for key in keys:
        # جمع نفس الطبقة من كل متجهات المهام في Tensor واحد
        # الشكل: (num_tasks, *param_shape)
        stacked = torch.stack([tv[key] for tv in task_vectors], dim=0)

        # ========== الخطوة 1: TRIM ==========
        # نحسب العتبة (threshold) لكل متجه مهمة على حدة
        trimmed = stacked.clone()
        for i in range(stacked.shape[0]):
            flat_abs = stacked[i].abs().flatten()
            k = max(1, int(len(flat_abs) * trim_ratio))
            # إيجاد قيمة العتبة: أصغر قيمة بين أعلى k قيمة
            threshold = torch.topk(flat_abs, k).values.min()
            # تصفير كل القيم الأصغر من العتبة
            mask = stacked[i].abs() >= threshold
            trimmed[i] = stacked[i] * mask

        # ========== الخطوة 2: ELECT SIGN ==========
        # مجموع الإشارات عبر كل متجهات المهام (بعد التقليم)
        sign_sum = torch.sign(trimmed).sum(dim=0)
        # الإشارة الفائزة: موجبة إن كان المجموع > 0، سالبة إن كان < 0
        elected_sign = torch.sign(sign_sum)

        # ========== الخطوة 3: DISJOINT MERGE ==========
        # لكل متجه، احتفظ فقط بالقيم المتفقة مع الإشارة الفائزة
        agreement_mask = (torch.sign(trimmed) == elected_sign.unsqueeze(0))
        agreed_values = trimmed * agreement_mask

        # المتوسط فقط على القيم "غير الصفرية والمتفقة"
        # (تجنب تمييع القيم بقسمتها على عدد كل المهام دائمًا)
        count_nonzero = agreement_mask.sum(dim=0).clamp(min=1)
        merged_value = agreed_values.sum(dim=0) / count_nonzero

        merged_task_vector[key] = scaling_coefficient * merged_value

    return merged_task_vector
```

> 💡 **لماذا هذا أفضل؟** تخيّل أن 3 من 4 نماذج تتفق على أن معاملًا معينًا يجب أن يزداد، بينما نموذج واحد فقط (ربما بسبب ضوضاء في بياناته) يقترح تقليله. TIES "يصوّت ديمقراطيًا" ويتبع الأغلبية، متجاهلًا الرأي الشاذ — بدلًا من حساب متوسط يُضعف الإشارة الصحيحة.

### 28.5 التقنية الرابعة: DARE — تخفيف كثافة التداخل

**DARE** (Drop And REscale, Yu et al., 2024) تقدّم فكرة مختلفة لكنها تكمل TIES بشكل ممتاز: **معظم القيم في متجه المهمة زائدة عن الحاجة (Redundant)**!

```
فكرة DARE:

1. DROP: احذف عشوائيًا نسبة p من قيم متجه المهمة (اجعلها صفرًا)
   مثال: p = 0.9 → احذف 90% من القيم عشوائيًا!

2. RESCALE: لتعويض القيم المحذوفة، كبّر القيم الباقية
   بمعامل 1/(1-p)
```


> **τ~ᵢ = (1) / (1 − p) · τᵢ⊙M, M~Bernoulli(1 − p)**


```python
def dare_sparsify(
    task_vector: Dict[str, torch.Tensor],
    drop_rate: float = 0.9,
    seed: int = 42
) -> Dict[str, torch.Tensor]:
    """
    تطبيق DARE: حذف عشوائي + إعادة تحجيم

    🟡 مفاجأة بحثية: يمكن حذف حتى 90-99% من قيم متجه المهمة
    عشوائيًا والاحتفاظ بمعظم الأداء! هذا يدل على أن متجهات
    المهام "كثيفة الضوضاء" أكثر مما نعتقد

    عادة تُستخدم DARE قبل TIES أو Task Arithmetic كخطوة تمهيدية
    لتقليل التداخل (Interference) بين متجهات متعددة
    """
    torch.manual_seed(seed)
    sparsified = {}

    for key, tensor in task_vector.items():
        # قناع Bernoulli: 1 يعني "احتفظ"، 0 يعني "احذف"
        mask = torch.bernoulli(
            torch.full_like(tensor, 1 - drop_rate)
        )
        # الحذف + إعادة التحجيم للحفاظ على التوقع الرياضي للقيمة
        sparsified[key] = (tensor * mask) / (1 - drop_rate)

    return sparsified
```

### 28.6 التقنية الخامسة: SLERP — الدمج على سطح الكرة

> 🟡 **لماذا لا نكتفي بـ Linear Interpolation دائمًا؟**

المشكلة: في فضاءات عالية الأبعاد (مثل أوزان LLMs)، المتوسط الخطي البسيط بين متجهين يميل لإنتاج متجه **أقصر** (Norm أصغر) من كليهما — وهذا قد يُفقد النموذج "قوة" معيّنة في تمثيلاته.

**SLERP (Spherical Linear Interpolation)** يحل هذا بالتحرك على **قوس الكرة** بدلًا من الخط المستقيم، محافظًا على الـ Norm الأصلي:


> **$SLERP(\theta_{1}, \theta_{2}, t) = (\sin((1 - t)\Omega)) / (\sin\Omega)\theta_{1} + (\sin(t\Omega)) / (\sin\Omega)\theta_{2}$**


حيث Ω هي الزاوية بين المتجهين $\theta_{1}$ و $\theta_{2}$، و $t\in[0, 1]$ هو معامل الدمج.

```python
def slerp_merge(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    t: float = 0.5,
    epsilon: float = 1e-8
) -> torch.Tensor:
    """
    دمج كروي بين تنسورين (عادة يُطبّق على كل طبقة على حدة)

    🟡 يُستخدم غالبًا لدمج نموذجين فقط (وليس عدة نماذج)
    ويُفضّل عندما تكون النماذج "متشابهة جدًا" في الاتجاه
    """
    a_flat = tensor_a.flatten().float()
    b_flat = tensor_b.flatten().float()

    # تطبيع المتجهات لحساب الزاوية بينها فقط
    a_norm = a_flat / (a_flat.norm() + epsilon)
    b_norm = b_flat / (b_flat.norm() + epsilon)

    # حساب الزاوية بين المتجهين عبر جيب التمام (Cosine Similarity)
    dot_product = torch.clamp(torch.dot(a_norm, b_norm), -1.0, 1.0)
    omega = torch.acos(dot_product)
    sin_omega = torch.sin(omega)

    # إذا كانت الزاوية صغيرة جدًا (متجهات شبه متطابقة)
    # نستخدم Linear Interpolation لتجنب القسمة على صفر
    if sin_omega.abs() < epsilon:
        result = (1 - t) * a_flat + t * b_flat
    else:
        coef_a = torch.sin((1 - t) * omega) / sin_omega
        coef_b = torch.sin(t * omega) / sin_omega
        result = coef_a * a_flat + coef_b * b_flat

    return result.reshape(tensor_a.shape).to(tensor_a.dtype)


def slerp_merge_models(
    state_dict_a: Dict[str, torch.Tensor],
    state_dict_b: Dict[str, torch.Tensor],
    t: float = 0.5
) -> Dict[str, torch.Tensor]:
    """تطبيق SLERP على كل طبقة في النموذج بشكل منفصل"""
    merged = {}
    for key in state_dict_a:
        merged[key] = slerp_merge(state_dict_a[key], state_dict_b[key], t=t)
    return merged
```

---

## 💻 المثال المحلول الكامل: دمج نموذج "طبي" مع نموذج "عربي فصيح"

الآن لنُطبّق كل هذا في مثال End-to-End متكامل: لدينا نموذج أساسي (GPT-2)، تم ضبطه بشكل منفصل مرتين — مرة على نصوص طبية (كما فعلنا في الفصل 27)، ومرة أخرى على نصوص أدبية عربية فصيحة. سندمجهما بعدة طرق ونقارن النتائج.

```python
"""
chapter_28_model_merging.py
=============================
مشروع متكامل: دمج نموذجين مُضبوطين باستخدام 5 تقنيات مختلفة
المتطلبات: PyTorch 2.5+, Transformers 4.46+, Python 3.13+
"""

import torch
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List
import math

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


class ModelMerger:
    """
    🧰 أداة شاملة لدمج النماذج بكل التقنيات التي تعلمناها
    مصمّمة لتكون قابلة لإعادة الاستخدام عبر أي نموذجين بنفس المعمارية
    """

    def __init__(self, base_model_name: str):
        self.base_model_name = base_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"📥 تحميل النموذج الأساسي: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
        self.base_state_dict = {
            k: v.clone() for k, v in base_model.state_dict().items()
        }
        del base_model  # تحرير الذاكرة

    def load_finetuned(self, path_or_name: str) -> Dict[str, torch.Tensor]:
        """تحميل state_dict لنموذج مُضبوط"""
        model = AutoModelForCausalLM.from_pretrained(path_or_name)
        state_dict = {k: v.clone() for k, v in model.state_dict().items()}
        del model
        return state_dict

    def compute_task_vector(
        self, finetuned_sd: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """حساب متجه المهمة بالنسبة للنموذج الأساسي"""
        return {
            k: finetuned_sd[k].float() - self.base_state_dict[k].float()
            for k in self.base_state_dict
        }

    def build_model_from_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ):
        """بناء نموذج PyTorch كامل من state_dict مدموج"""
        model = AutoModelForCausalLM.from_pretrained(self.base_model_name)
        # التأكد من مطابقة أنواع البيانات قبل التحميل
        casted_sd = {
            k: v.to(model.state_dict()[k].dtype)
            for k, v in state_dict.items()
        }
        model.load_state_dict(casted_sd)
        return model.to(device)

    # ============================================================
    # طرق الدمج الخمسة - واجهة موحّدة لكل منها
    # ============================================================

    def merge_linear_average(
        self,
        finetuned_models: List[Dict[str, torch.Tensor]],
        weights: List[float] = None
    ) -> Dict[str, torch.Tensor]:
        """الطريقة 1: متوسط خطي بسيط"""
        if weights is None:
            weights = [1.0 / len(finetuned_models)] * len(finetuned_models)

        merged = {}
        for key in self.base_state_dict:
            merged[key] = sum(
                w * fm[key].float()
                for w, fm in zip(weights, finetuned_models)
            )
        return merged

    def merge_task_arithmetic(
        self,
        finetuned_models: List[Dict[str, torch.Tensor]],
        coefficients: List[float]
    ) -> Dict[str, torch.Tensor]:
        """الطريقة 2: Task Arithmetic"""
        task_vectors = [self.compute_task_vector(fm) for fm in finetuned_models]

        merged = {}
        for key in self.base_state_dict:
            value = self.base_state_dict[key].float().clone()
            for tv, lam in zip(task_vectors, coefficients):
                value += lam * tv[key]
            merged[key] = value
        return merged

    def merge_ties(
        self,
        finetuned_models: List[Dict[str, torch.Tensor]],
        trim_ratio: float = 0.2,
        scaling: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """الطريقة 3: TIES-Merging"""
        task_vectors = [self.compute_task_vector(fm) for fm in finetuned_models]
        merged_tv = ties_merge(task_vectors, trim_ratio, scaling)

        merged = {}
        for key in self.base_state_dict:
            merged[key] = self.base_state_dict[key].float() + merged_tv[key]
        return merged

    def merge_dare_ties(
        self,
        finetuned_models: List[Dict[str, torch.Tensor]],
        drop_rate: float = 0.9,
        trim_ratio: float = 0.2,
        scaling: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """الطريقة 4: DARE + TIES معًا (شائع جدًا في الممارسة العملية)"""
        task_vectors = [self.compute_task_vector(fm) for fm in finetuned_models]

        # خطوة DARE أولًا: تخفيف كل متجه مهمة
        sparsified = [
            dare_sparsify(tv, drop_rate=drop_rate, seed=42 + i)
            for i, tv in enumerate(task_vectors)
        ]

        # ثم TIES على النتيجة المخففة
        merged_tv = ties_merge(sparsified, trim_ratio, scaling)

        merged = {}
        for key in self.base_state_dict:
            merged[key] = self.base_state_dict[key].float() + merged_tv[key]
        return merged

    def merge_slerp(
        self,
        model_a: Dict[str, torch.Tensor],
        model_b: Dict[str, torch.Tensor],
        t: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """الطريقة 5: SLERP (لنموذجين فقط)"""
        return slerp_merge_models(model_a, model_b, t=t)


def evaluate_merged_model(model, tokenizer, test_prompts: List[Dict]):
    """
    🧪 دالة تقييم موحّدة: تختبر النموذج المدموج على
    مطالبات من كلا النطاقين (طبي + عربي أدبي) لقياس
    مدى نجاح الدمج في الحفاظ على القدرتين معًا
    """
    model.eval()
    results = []

    for item in test_prompts:
        prompt = item["prompt"]
        domain = item["domain"]

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=40,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(output[0], skip_special_tokens=True)
        results.append({"domain": domain, "prompt": prompt, "output": generated})

    return results


def main():
    """تشغيل التجربة الكاملة: مقارنة كل طرق الدمج"""

    BASE_MODEL = "openai-community/gpt2"

    merger = ModelMerger(BASE_MODEL)

    # 📥 تحميل النموذجين المضبوطين (من الفصل 27 مثلًا، أو أي نماذج مماثلة)
    print("\n📥 تحميل النموذج الطبي المُضبوط...")
    medical_sd = merger.load_finetuned("./medical_arabic_gpt2")  # من الفصل 27

    print("📥 تحميل نموذج افتراضي ثانٍ (أدبي عربي)...")
    # في مشروع حقيقي: نموذج مُضبوط فعليًا على نصوص أدبية
    # هنا نفترض وجوده بنفس الطريقة للتوضيح
    literary_sd = merger.load_finetuned("./literary_arabic_gpt2")

    test_prompts = [
        {"prompt": "العلاج الأمثل لارتفاع ضغط الدم", "domain": "طبي"},
        {"prompt": "في ليالي الشتاء الطويلة، كان الشاعر", "domain": "أدبي"},
    ]

    print("\n" + "=" * 70)
    print("🔬 مقارنة طرق الدمج المختلفة")
    print("=" * 70)

    # --- التجربة 1: Linear Averaging ---
    print("\n1️⃣ Linear Averaging (50/50)...")
    merged_linear = merger.merge_linear_average(
        [medical_sd, literary_sd], weights=[0.5, 0.5]
    )
    model_linear = merger.build_model_from_state_dict(merged_linear)
    results_linear = evaluate_merged_model(model_linear, merger.tokenizer, test_prompts)
    for r in results_linear:
        print(f"   [{r['domain']}] {r['output'][:100]}...")

    # --- التجربة 2: Task Arithmetic ---
    print("\n2️⃣ Task Arithmetic (λ=0.6 لكل مهمة)...")
    merged_ta = merger.merge_task_arithmetic(
        [medical_sd, literary_sd], coefficients=[0.6, 0.6]
    )
    model_ta = merger.build_model_from_state_dict(merged_ta)
    results_ta = evaluate_merged_model(model_ta, merger.tokenizer, test_prompts)
    for r in results_ta:
        print(f"   [{r['domain']}] {r['output'][:100]}...")

    # --- التجربة 3: TIES-Merging ---
    print("\n3️⃣ TIES-Merging (trim_ratio=0.2)...")
    merged_ties = merger.merge_ties(
        [medical_sd, literary_sd], trim_ratio=0.2, scaling=1.0
    )
    model_ties = merger.build_model_from_state_dict(merged_ties)
    results_ties = evaluate_merged_model(model_ties, merger.tokenizer, test_prompts)
    for r in results_ties:
        print(f"   [{r['domain']}] {r['output'][:100]}...")

    # --- التجربة 4: DARE + TIES ---
    print("\n4️⃣ DARE + TIES (drop_rate=0.9)...")
    merged_dare = merger.merge_dare_ties(
        [medical_sd, literary_sd], drop_rate=0.9, trim_ratio=0.2
    )
    model_dare = merger.build_model_from_state_dict(merged_dare)
    results_dare = evaluate_merged_model(model_dare, merger.tokenizer, test_prompts)
    for r in results_dare:
        print(f"   [{r['domain']}] {r['output'][:100]}...")

    # --- التجربة 5: SLERP ---
    print("\n5️⃣ SLERP (t=0.5)...")
    merged_slerp = merger.merge_slerp(medical_sd, literary_sd, t=0.5)
    model_slerp = merger.build_model_from_state_dict(merged_slerp)
    results_slerp = evaluate_merged_model(model_slerp, merger.tokenizer, test_prompts)
    for r in results_slerp:
        print(f"   [{r['domain']}] {r['output'][:100]}...")

    print("\n" + "=" * 70)
    print("✅ اكتملت المقارنة! راجع المخرجات أعلاه لتقييم أي طريقة")
    print("   حافظت على القدرتين (طبي + أدبي) بشكل أفضل")
    print("=" * 70)


if __name__ == "__main__":
    main()
```

### 28.7 الاستخدام العملي الصناعي: `mergekit`

في الممارسة العملية، نادرًا ما نكتب دمج النماذج يدويًا للنماذج الكبيرة الحقيقية — نستخدم مكتبة **`mergekit`** (من Arcee AI)، وهي الأداة القياسية في الصناعة والتي استُخدمت لإنتاج العشرات من النماذج المتصدرة على Hugging Face.

```yaml
# config_merge.yaml
# مثال: دمج 3 نماذج LLaMA مُضبوطة بطريقة TIES باستخدام mergekit

models:
  - model: meta-llama/Llama-2-7b-hf
    # النموذج الأساسي لا يحتاج parameters لأنه الأساس (base)

  - model: ./medical-llama-7b           # نموذج طبي مُضبوط
    parameters:
      weight: 0.4
      density: 0.5    # نسبة القيم المحتفظ بها (مشابه لـ trim_ratio)

  - model: ./arabic-literary-llama-7b   # نموذج أدبي عربي مُضبوط
    parameters:
      weight: 0.4
      density: 0.5

merge_method: ties          # يمكن أيضًا: linear, task_arithmetic, dare_ties, slerp
base_model: meta-llama/Llama-2-7b-hf
parameters:
  normalize: true
  int8_mask: true           # لتوفير الذاكرة أثناء الدمج

dtype: bfloat16
```

```bash
# تشغيل الدمج من سطر الأوامر - بهذه البساطة!
pip install mergekit

mergekit-yaml config_merge.yaml ./merged_output_model \
    --cuda \
    --low-cpu-memory \
    --allow-crimes
```

```python
# أو برمجيًا عبر Python API
from mergekit.config import MergeConfiguration
from mergekit.merge import run_merge
from mergekit.options import MergeOptions

config = MergeConfiguration.model_validate({
    "models": [
        {"model": "meta-llama/Llama-2-7b-hf"},
        {
            "model": "./medical-llama-7b",
            "parameters": {"weight": 0.4, "density": 0.5}
        },
        {
            "model": "./arabic-literary-llama-7b",
            "parameters": {"weight": 0.4, "density": 0.5}
        },
    ],
    "merge_method": "ties",
    "base_model": "meta-llama/Llama-2-7b-hf",
    "parameters": {"normalize": True},
    "dtype": "bfloat16"
})

run_merge(
    config,
    out_path="./merged_output_model",
    options=MergeOptions(cuda=True, low_cpu_memory=True)
)
print("✅ تم الدمج! النموذج جاهز في ./merged_output_model")
```

> 💡 **نصيحة احترافية:** ابدأ دائمًا بتجربة صغيرة الحجم (مثل GPT-2 أو نماذج 1B) لفهم سلوك كل طريقة دمج قبل تطبيقها على نماذج ضخمة (7B+) حيث التكلفة الحسابية والزمنية لكل تجربة أعلى بكثير.

---

## 💡 نصائح وحيل من خبرة عملية

1. **ابدأ دائمًا بـ Linear Averaging كخط أساس (Baseline):** رغم بساطته، فهو غالبًا ما يعطي نتائج مفاجئة جيدة في 60-70% من الحالات، خاصة إذا كانت النماذج متقاربة جدًا من حيث المصدر.

2. **DARE + TIES هو التوليفة الأكثر شيوعًا في الإنتاج الحقيقي حاليًا** (2024-2025) — معظم النماذج المدموجة المتصدرة على Open LLM Leaderboard تستخدم هذا المزيج تحديدًا.

3. **لا تدمج أكثر من 3-4 نماذج في محاولة واحدة:** كل متجه مهمة إضافي يزيد من فرصة "التشويش المتبادل" (Interference)، حتى مع TIES. إذا احتجت دمج عدد كبير، فكّر في الدمج التدريجي (دمج 2، ثم دمج النتيجة مع الثالث، وهكذا).

4. **SLERP يُفضَّل تحديدًا عندما يكون النموذجان "متشابهين جدًا"** (مثلًا نفس النموذج الأساسي مع اختلاف بسيط في بيانات SFT) — وليس للنماذج البعيدة جدًا عن بعضها في القدرات.

5. **قيّم دائمًا على Benchmarks لكل نطاق على حدة بعد الدمج**، وليس فقط بتوليد نصوص توضيحية كما في مثالنا — استخدم `lm-evaluation-harness` (الفصل 50) للحصول على أرقام موضوعية قابلة للمقارنة.

6. **احفظ الـ `trim_ratio` و`drop_rate` بين 0.1-0.3 كنقطة بداية آمنة:** قيم أكبر جدًا (مثل الاحتفاظ بـ 90% من القيم) تُقلّل من فعالية حل التعارض، وقيم أصغر جدًا (10% فقط) قد تحذف معلومات مهمة فعلًا.

---

## ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **محاولة دمج نماذج من معماريات مختلفة (مثلًا LLaMA مع Mistral)** | الاعتقاد أن الدمج "سحري" ويعمل مع أي نموذجين | تأكد من تطابق المعمارية تمامًا (نفس عدد الطبقات، نفس الأبعاد) — إلا في تقنيات متقدمة جدًا مثل Depth Upscaling (الفصل 31) |
| **دمج نماذج لم تُشتق من نفس Base Model** | الافتراض الخاطئ أن "التشابه الوظيفي" كافٍ | الشرط الأساسي لنجاح الدمج هو الأصل المشترك (Linear Mode Connectivity)، وليس فقط تطابق البنية |
| **استخدام Linear Averaging مع نماذج متعارضة بشدة** | البساطة تغري بتجربتها أولًا دون فهم القيود | إذا لاحظت تدهورًا كبيرًا في الأداء، انتقل مباشرة لـ TIES أو DARE-TIES |
| **عدم تطبيع (Normalize) الأوزان بعد TIES** | نسيان أن حذف القيم المتعارضة يُغيّر "كتلة" المتجه الكلية | استخدم `normalize: true` في mergekit، أو طبّق إعادة تحجيم يدوية |
| **تقييم الدمج بالتوليد النوعي فقط دون Benchmarks رقمية** | الاكتفاء بـ "يبدو جيدًا" من أمثلة قليلة | استخدم دائمًا تقييمًا كميًا منهجيًا قبل اعتماد نموذج مدموج في الإنتاج |
| **تجاهل كون الدمج قد "يُخفّف" مهارة قوية جدًا في أحد النماذج** | التركيز على "الجمع" فقط دون مراقبة فقدان الجودة في كل نطاق على حدة | قيّم دائمًا أداء النموذج المدموج **لكل نطاق على حدة**، وليس فقط أداءً عامًا مجمّعًا |

---

## ⚖️ جدول مقارنة شامل: متى تستخدم كل تقنية دمج؟

| التقنية | متى تُستخدم | التعقيد | المميزات | العيوب |
|---|---|---|---|---|
| **Linear Averaging** | نماذج متقاربة جدًا، تجربة أولية سريعة | منخفض جدًا | بسيط، سريع، لا حسابات معقدة | يعاني من تعارض الإشارات بين النماذج |
| **Task Arithmetic** | تحتاج تحكمًا دقيقًا (إضافة/حذف قدرات) | منخفض | يسمح بـ Negation (حذف سلوك)، مرن | لا يحل تعارض الإشارات تلقائيًا |
| **TIES-Merging** | دمج 2-4 نماذج بقدرات متمايزة بوضوح | متوسط | يحل تعارض الإشارات بذكاء | يحتاج ضبط `trim_ratio` بعناية |
| **DARE + TIES** | الحالة الأكثر شيوعًا في الإنتاج الحقيقي | متوسط-عالٍ | الأفضل تجريبيًا في معظم الحالات الموثّقة | أبطأ قليلًا، يحتاج tuning لمعاملين |
| **SLERP** | دمج نموذجين فقط، متشابهين جدًا | متوسط | يحافظ على "قوة" التمثيل (Norm) | لا يدعم أكثر من نموذجين مباشرة |

---

## ✅ Checklist أفضل الممارسات

- [ ] تأكدتُ أن كل النماذج المراد دمجها تشترك في **نفس المعمارية بالضبط**
- [ ] تأكدتُ أن كل النماذج مُشتقة من **نفس Base Model** (شرط Linear Mode Connectivity)
- [ ] جربتُ Linear Averaging أولًا كخط أساس سريع قبل الانتقال لتقنيات أعقد
- [ ] استخدمتُ TIES أو DARE-TIES إذا كان لدي أكثر من نموذجين بقدرات متمايزة
- [ ] ضبطتُ `trim_ratio`/`density` بين 0.1-0.5 حسب عدد النماذج المدموجة
- [ ] قيّمتُ النموذج المدموج **على كل نطاق على حدة** (وليس أداءً مجمّعًا فقط)
- [ ] استخدمتُ `mergekit` للمشاريع الحقيقية بدلًا من إعادة كتابة كل شيء يدويًا
- [ ] وثّقتُ إعدادات الدمج بالكامل (config file) لإمكانية التكرار لاحقًا
- [ ] قارنتُ النموذج المدموج مع كل نموذج أصلي على حدة، للتأكد من عدم وجود تراجع (Regression)

---

## 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: لماذا يعمل دمج النماذج (Model Merging) أصلًا من الناحية الرياضية؟**

> **إجابة نموذجية:** يعتمد ذلك على ظاهرة **Linear Mode Connectivity**: عندما تُدرَّب عدة نماذج انطلاقًا من نفس نقطة البداية (Base Model مشترك)، فإنها تميل للاستقرار في نفس "الحوض" الواسع نسبيًا في فضاء الخسارة (Loss Landscape)، حتى لو انتهت في نقاط مختلفة داخله. هذا يعني أن المسار الخطي (أو شبه الخطي) بين هذه النماذج **يبقى غالبًا في منطقة منخفضة الخسارة**، مما يجعل أي نقطة على هذا المسار (بما فيها الدمج) نموذجًا صالحًا وظيفيًا، وأحيانًا يجمع مزايا النماذج الأصلية. هذا **لا يعمل** إذا كانت النماذج مُدرّبة من نقاط بداية عشوائية مختلفة تمامًا.

**س2: ما الفرق الجوهري بين Linear Averaging و Task Arithmetic؟**

> **إجابة نموذجية:** Linear Averaging يتعامل مباشرة مع الأوزان الكاملة للنماذج $(\theta_{i})$، ويحسب متوسطها الموزون مباشرة. أما Task Arithmetic فيتعامل مع **متجهات المهام** $(\tau_{i} = \theta_{i} - \theta_{base})$ — أي "الفرق" الذي أحدثه الضبط الدقيق عن النموذج الأساسي. هذا الفرق مهم جدًا لأنه يسمح بعمليات جبرية أكثر تعبيرية: يمكنك جمع عدة متجهات مهام بمعاملات تحجيم مستقلة (حتى أكبر من 1)، أو حتى **طرح** متجه مهمة لحذف سلوك غير مرغوب فيه (Task Negation) — وهو أمر لا معنى له في إطار Averaging البسيط.

**س3: اشرح مشكلة "تعارض الإشارة" (Sign Conflict) وكيف يحلها TIES-Merging.**

> **إجابة نموذجية:** عند دمج عدة متجهات مهام، قد يقترح متجه واحد زيادة معامل معين بينما يقترح متجه آخر تقليله. في Linear Averaging البسيط، هذان التغييران المتعارضان "يتوسطان" ويُلغي أحدهما الآخر جزئيًا، مُضعِفًا فائدة كليهما. TIES-Merging يحل هذا بثلاث خطوات: أولًا **Trim** — الاحتفاظ فقط بأكبر القيم (بالقيمة المطلقة) في كل متجه مهمة وتصفير الباقي كضوضاء؛ ثانيًا **Elect Sign** — لكل معامل، تحديد الإشارة الأغلبية (موجبة أو سالبة) عبر كل متجهات المهام بعد التقليم؛ ثالثًا **Disjoint Merge** — دمج فقط القيم المتفقة مع الإشارة الفائزة، وتجاهل القيم المتعارضة معها تمامًا. هذا يحافظ على الإشارات القوية والمتفق عليها ويزيل الضوضاء المتعارضة.

**س4: متى تختار SLERP بدلًا من Linear Averaging لدمج نموذجين؟**

> **إجابة نموذجية:** SLERP مفيد تحديدًا عندما يكون الحفاظ على "قوة" أو "حجم" تمثيلات الأوزان (Norm) مهمًا. في فضاءات عالية الأبعاد، المتوسط الخطي البسيط بين متجهين (خصوصًا إن كانت الزاوية بينهما كبيرة) ينتج متجهًا بـ Norm أصغر من كليهما، مما قد يُضعف "حدة" تمثيلات النموذج. SLERP يتحرك على قوس الكرة بدلًا من الخط المستقيم، محافظًا على الـ Norm الأصلي بشكل أفضل. عمليًا، أختار SLERP تحديدًا عند دمج **نموذجين فقط** (وليس أكثر، فهو غير مصمم بشكل طبيعي لأكثر من نموذجين)، خصوصًا عندما يكون النموذجان متشابهين بدرجة كبيرة (مثل نسختين مختلفتين قليلًا من SFT على نفس الأساس).

**س5: ما هي أدوات التقييم التي يجب استخدامها بعد دمج النماذج، ولماذا لا يكفي التقييم النوعي بالتوليد؟**

> **إجابة نموذجية:** التقييم النوعي (قراءة بضع عينات مولّدة والحكم عليها "تبدو جيدة") غير كافٍ إطلاقًا لأنه عرضة للانطباعات الشخصية ولا يكشف التراجع الخفي في القدرات. يجب تقييم النموذج المدموج كميًا على **Benchmarks قياسية لكل نطاق على حدة** (مثلًا: MMLU للمعرفة العامة، HumanEval للبرمجة، أو معايير مخصصة للنطاق المستهدف مثل ArabicMMLU للعربية)، باستخدام أدوات مثل `lm-evaluation-harness`. الأهم: يجب مقارنة أداء النموذج المدموج **مقابل كل نموذج أصلي على حدة** في نطاقه الخاص — فقد يبدو الدمج ناجحًا إجمالًا لكنه يُظهر تراجعًا حادًا وغير مقبول في أحد النطاقين تحديدًا، وهذا لا يظهر إلا بتقييم منفصل لكل نطاق.

---

## 🧪 تمرين عملي (Mini-Project)

**العنوان: بطولة دمج النماذج (Merge Tournament)**

**المطلوب:**
1. درّب (أو استخدم) نموذجين GPT-2 صغيرين مُضبوطين على نطاقين مختلفين تمامًا (مثلًا: أحدهما على نصوص قانونية، والآخر على نصوص شعرية)
2. طبّق كل تقنيات الدمج الخمس المشروحة في هذا الفصل (Linear, Task Arithmetic, TIES, DARE-TIES, SLERP)
3. صمّم مجموعة تقييم صغيرة (10-15 مطالبة) لكل نطاق على حدة
4. ابنِ جدولًا يُقارن أداء كل تقنية دمج على كلا النطاقين (يمكن استخدام Perplexity كمقياس سريع، كما تعلمنا في الفصل 27)
5. حدد "الفائز" بناءً على: أي تقنية حافظت على أفضل أداء في **كلا** النطاقين معًا (وليس نطاقًا واحدًا فقط على حساب الآخر)؟

**تحدٍّ إضافي (للمتقدمين):** جرّب الدمج التدريجي (Hierarchical Merging) — ادمج 4 نماذج بطريقتين مختلفتين: مرة بدمج الأربعة دفعة واحدة بـ TIES، ومرة بدمج زوجين أولًا ثم دمج الناتجين معًا. قارن النتائج وناقش لماذا قد يختلف الأداء.

---

## 🔗 جسر للفصل التالي

لقد تعلمنا كيف نجمع "معرفة" عدة نماذج في نموذج واحد عبر عمليات جبرية بسيطة نسبيًا على الأوزان. لكن ماذا لو كان هدفك مختلفًا تمامًا: ليس دمج نموذجين متساويين في الحجم، بل **ضغط** نموذج ضخم وقوي جدًا (مثل GPT-4 أو LLaMA-70B) في نموذج **أصغر بكثير وأسرع**، مع الحفاظ على أكبر قدر ممكن من "ذكائه"؟

هذا بالضبط ما سنتعلمه في **الفصل 29: التقطير المعرفي (Knowledge Distillation)** — التقنية التي أنتجت نماذج مثل DistilBERT وPhi وGemma، حيث يصبح نموذج ضخم "معلمًا" (Teacher) يُدرّس نموذجًا أصغر (Student) ليُحاكي سلوكه بكفاءة مذهلة، بكسر صغير من الحجم والتكلفة.

---

## 📚 مراجع للتعمّق

1. **الورقة الأساسية لـ Task Arithmetic:** Ilharco, G., et al. (2023). *"Editing Models with Task Arithmetic."* ICLR — الورقة التي أسّست مفهوم متجهات المهام.

2. **الورقة الأساسية لـ TIES-Merging:** Yadav, P., et al. (2023). *"TIES-Merging: Resolving Interference When Merging Models."* NeurIPS.

3. **الورقة الأساسية لـ DARE:** Yu, L., et al. (2024). *"Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch."* — الورقة الأصلية لتقنية DARE.

4. **ورقة Model Soups:** Wortsman, M., et al. (2022). *"Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time."* ICML — الأساس النظري لـ Linear Mode Connectivity.

5. **المصدر العملي الأهم:** توثيق مكتبة `mergekit`: [github.com/arcee-ai/mergekit](https://github.com/arcee-ai/mergekit) — راجع قسم "Merge Methods" للاطلاع على كل التقنيات المدعومة وأمثلة Config حقيقية.

---

> 🎬 **في الفصل القادم:** سنغيّر زاوية النظر تمامًا — بدلًا من دمج نماذج متكافئة، سنتعلم كيف "يُدرّس" نموذج ضخم نموذجًا أصغر ليصبح شبه مطابق له في القدرة، لكن بحجم أصغر بعشرات المرات. استعد لفهم السر وراء كيف أصبحت نماذج صغيرة مثل Phi-3 تنافس نماذج أكبر منها بأضعاف! 🚀

===============================================================================================================================

---

- **تجربة Python:** [`chapter_28.py`](../../../book_code/examples/chapters/chapter_28.py)
- **دفتر تفاعلي:** [`chapter_28.ipynb`](../../../book_code/notebooks/chapters/chapter_28.ipynb)
