# <span class="chapter-number">32 / 69</span> الفصل 32: مصفوفة القرار الاستراتيجي — متى تختار ماذا؟ {#chapter-32 .chapter-title}

![خريطة الفصل 32: الفصل 32: مصفوفة القرار الاستراتيجي — متى تختار ماذا؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-32.svg){.mind-map}

![مخطط مفاهيم الفصل 32: الفصل 32: مصفوفة القرار الاستراتيجي — متى تختار ماذا؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-32.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل أنك جالس في اجتماع تقني حاسم. مديرة المنتج تقول: "عملاؤنا يسألون أسئلة عن سياسات الشركة المحدّثة أسبوعيًا، والنموذج الحالي يعطي إجابات قديمة." يلتفت الجميع إليك بصفتك "مهندس LLM في الفريق"، وينتظرون حلًا.

في رأسك الآن خمسة خيارات تتصارع:
- "نبني نظام **RAG** يجلب المعلومات الطازجة وقت الاستعلام."
- "لا، **LoRA** أسرع، ندرّب Adapter خفيف على البيانات الجديدة."
- "ربما نحتاج **Continued Pretraining** كامل إذا كانت المعرفة عميقة ومتجذرة."
- "أو نأخذ نموذجًا مدرّبًا مسبقًا على نفس المجال وندمجه بتقنية **Merging**."
- "أو ندرّب نموذجًا أصغر بـ**Distillation** من نموذج كبير يعرف الإجابة بالفعل."

كل خيار منطقي على الورق. كل خيار له ورقة بحثية تدعمه. لكن أيّها **صحيح لمشكلتك أنت، الآن، بهذه القيود**؟

هذا بالضبط ما يفرّق بين مهندس يحفظ الأدوات ومهندس يعرف متى يستخدم كل أداة. والأخبار السارة؟ هذا السؤال — "RAG أم Fine-tuning؟" — هو من أكثر أسئلة مقابلات LLM Engineering تكرارًا في 2024-2025، لأنه يكشف فهمك الحقيقي لا مجرد حفظك للمصطلحات.

هذا الفصل لا يقدّم إجابة واحدة؛ يقدّم لك **إطار تفكير** (Decision Framework) تستطيع تطبيقه على أي مشكلة تواجهها مستقبلًا، مع **مصفوفة قرار كمّية** تحوّل الحدس إلى أرقام تقارن بها.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الحدسية: السؤال الذهبي

قبل أي شيء، اسأل نفسك سؤالًا واحدًا يحسم 70% من القرار:

> **"هل المشكلة أن النموذج لا يعرف المعلومة، أم أن النموذج لا يعرف كيف يتصرف بالمعلومة؟"**

- إذا كان النموذج **لا يعرف حقيقة** (سعر منتج اليوم، سياسة الشركة المحدّثة، نتيجة مباراة أمس) → هذه مشكلة **معرفة واقعية متغيرة**، والحل الطبيعي هو **RAG**، لأن تدريب النموذج على حقيقة ستتغير غدًا هو جهد ضائع.

- إذا كان النموذج **يعرف المعلومات لكن لا يتصرف بالأسلوب المطلوب** (لا يجيب بصيغة قانونية، لا يتبع تنسيق JSON معين، لا يحاكي نبرة علامتك التجارية) → هذه مشكلة **سلوك/أسلوب**، والحل الطبيعي هو **LoRA/PEFT** (الفصل القادم).

- إذا كان النموذج **يحتاج فهمًا عميقًا لمجال كامل** غير ممثَّل جيدًا في بيانات التدريب الأصلية (لغة نادرة، مجال طبي متخصص بمفرداته الكاملة) → هذه مشكلة **فجوة معرفية بنيوية**، والحل هو **Continued Pretraining** (الفصل 27).

- إذا كان لديك بالفعل **نماذج متخصصة متعددة** وتريد قدراتها مجتمعة في نموذج واحد دون تدريب من الصفر → **Model Merging** (الفصل 28).

- إذا كان النموذج **يعمل بشكل ممتاز لكنه بطيء/مكلف للنشر** → **Distillation** (الفصل 29)، ربما مع Pruning (الفصل 30).

هذا الحدس يحلّ الحالات الواضحة. لكن العالم الحقيقي مليء بالحالات الرمادية: ماذا لو احتجت الاثنين معًا؟ ماذا لو كانت الميزانية هي القيد الحقيقي لا نوع المشكلة؟ هنا نحتاج رياضيات القرار.

### 🟡 الطبقة الآلية: تحويل الحدس إلى معايير قابلة للقياس

لنُعرّف خمسة محاور نقيس عليها كل تقنية بمقياس من 1 إلى 5:

**المحور 1: تكلفة البيانات (Data Cost)**
كم بيانات تحتاج لتطبيق التقنية بفعالية؟

| التقنية | بيانات مطلوبة تقريبًا |
|---|---|
| RAG | لا تحتاج بيانات تدريب، فقط مستندات (حتى مستند واحد يكفي) |
| LoRA | 100 - 10,000 مثال |
| Continued Pretraining | ملايين إلى مليارات التوكنز |
| Merging | صفر (تستخدم نماذج موجودة) |
| Distillation | يحتاج Teacher model + بيانات غير موسومة بالآلاف |

**المحور 2: تكلفة الحوسبة (Compute Cost)**


> **C₍total₎ = C₍forward₎ · N₍tokens₎ · 1[inference only] + C₍backward₎ · N₍tokens₎ · 1[training]**


حيث التدريب الكامل (Continued Pretraining) يتطلب تمريرة أمامية وخلفية على كل باراميتر، بينما LoRA يتطلب تمريرة خلفية فقط على نسبة ضئيلة من الباراميترات (عادة $< 1\%$):


> **$(C_{LoRA}) / (C_{full})\approx(r \cdot (d_{in} + d_{out})) / (d_{in} \cdot d_{out})≪1$**


**المحور 3: زمن التحديث (Time-to-Update)**

هذا هو المحور الذي يُهمَل غالبًا لكنه الأهم تجاريًا. عرّف:


> **$T_{update} = T_{data_collection} + T_{training} + T_{eval} + T_{deployment}$**


لـ $RAG: T_{update}\approx T_{indexing}\approx$ دقائق.
لـ Continued Pretraining: T₍update₎≈ أيام إلى أسابيع.

**المحور 4: قابلية التتبع (Attributability)**

في RAG تستطيع أن تقول للمستخدم: "هذه الإجابة مبنية على المستند X، الفقرة Y". هذا مستحيل عمليًا في نموذج تم Fine-tuning عليه، لأن المعرفة أصبحت موزعة ضمن الأوزان (Distributed Representation) ولا توجد طريقة مباشرة لعزل "من أين أتت هذه الحقيقة". هذا محور حاسم في المجالات المنظَّمة قانونيًا (طبي، مالي، قانوني).

**المحور 5: الأداء عند زيادة الحجم (Scalability of Knowledge)**

ماذا يحدث حين تملك مليون مستند تريد للنموذج معرفته؟
- RAG: يتوسّع بسهولة — فقط أضف مستندات لقاعدة المتجهات (Vector DB).
- Fine-tuning: لا يتوسّع جيدًا — حقن مليون حقيقة في الأوزان عبر Fine-tuning يعاني من Catastrophic Forgetting (الفصل 27) ولا ضمان لاسترجاع كل حقيقة بدقة.

هذه الملاحظة الأخيرة مبنية على ما يُعرف تجريبيًا بأن الشبكات العصبية أدوات ممتازة لتعلّم **الأنماط والمهارات** (Procedural Knowledge) لكنها أدوات ضعيفة نسبيًا لتخزين **الحقائق الدقيقة القابلة للاسترجاع بثقة تامة** (Declarative Knowledge) مقارنة بقاعدة بيانات صريحة.

### 🔴 التعمّق: لماذا الـ Fine-tuning سيّئ نسبيًا في "حقن الحقائق الجديدة"؟

ورقة بحثية مهمة من 2024 (Gekhman et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?") تُظهر ظاهرة مثيرة للقلق: حين تُدرّب نموذجًا على حقائق **لم يرَها أبدًا** أثناء Pretraining، فإن النموذج يتعلّم "الصيغة اللغوية" للإجابة بسرعة أكبر بكثير من تعلّمه "الحقيقة ذاتها" بدقة، وتزداد نسبة الهلوسة (Hallucination) حين يُسأل عن حقائق مشابهة لم يرها، لأن Fine-tuning على معرفة جديدة تمامًا **يُدرّب النموذج على الثقة** أكثر مما يُدرّبه على الدقة.

بصيغة رياضية مبسّطة: لنفترض أن النموذج قبل Fine-tuning كانت لديه معرفة ضمنية $p_{\theta}(y|x)$ غير مؤكدة حول حقيقة x. حين ندرّبه بخسارة Cross-Entropy القياسية:


> **$\mathcal{L} = - logp_{\theta}(y^{*}|x)$**


فإن التدريب يدفع التوزيع ليصبح **واثقًا جدًا (Overconfident)** من الإجابة الصحيحة $y^{*}$ المحدّدة في بيانات التدريب، لكنه لا يضمن أن هذا التعميم (Generalization) سيمتد بشكل موثوق لحقائق مشابهة لم يرَها. أما RAG فلا يعاني هذه المشكلة لأن الحقيقة تُحقن في وقت الاستدلال كسياق صريح (Context) وليست مطلوبة من الذاكرة الداخلية.

هذا هو **السبب الرياضي العميق** وراء القاعدة العملية الشهيرة:

> **"استخدم RAG للمعرفة، واستخدم Fine-tuning للمهارة."**

## 4. مثال محلول End-to-End: بناء محرك قرار استراتيجي

لنبنِ أداة برمجية حقيقية تُدخل خصائص المشكلة وتُخرج توصية مُرتَّبة مع تبرير، ثم نطبّقها على أربعة سيناريوهات واقعية.

```python
"""
محرك القرار الاستراتيجي لاختيار تقنية تطوير LLM
Python 3.13+ | لا يحتاج مكتبات تدريب فعلية، هذا محرك تقييم منطقي-كمّي
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable


# ------------------------------------------------------------------
# 1) تعريف محاور المشكلة التي يصفها المستخدم
# ------------------------------------------------------------------

class KnowledgeType(Enum):
    """طبيعة الفجوة التي نريد سدّها."""
    VOLATILE_FACTS = auto()      # حقائق تتغير باستمرار (أسعار، أخبار)
    STABLE_DOMAIN = auto()       # معرفة مجال مستقرة لكن غير مُمثَّلة (طب نادر، لغة نادرة)
    BEHAVIOR_STYLE = auto()      # أسلوب/تنسيق/نبرة الاستجابة
    REASONING_SKILL = auto()     # مهارة استدلال أو حل مسائل جديدة
    COMBINED_CAPABILITY = auto() # دمج قدرات نماذج متخصصة متعددة موجودة فعلاً


@dataclass
class ProblemProfile:
    """وصف كمّي كامل للمشكلة التي يواجهها المهندس."""
    knowledge_type: KnowledgeType
    data_volume_examples: int          # عدد الأمثلة المتاحة للتدريب (0 إذا RAG فقط)
    update_frequency_days: float       # كل كم يوم تتغيّر المعرفة؟ (inf إذا ثابتة)
    traceability_required: bool        # هل تحتاج تتبّع مصدر الإجابة؟ (قانوني/طبي)
    latency_budget_ms: float           # الميزانية الزمنية لكل استعلام
    deployment_memory_gb: float        # الذاكرة المتاحة للنشر
    compute_budget_gpu_hours: float    # ميزانية التدريب المتاحة
    has_pretrained_specialist_models: bool = False  # هل توجد نماذج متخصصة جاهزة؟
    team_ml_expertise_level: int = 3   # 1 (مبتدئ) إلى 5 (خبير أبحاث)


class Technique(Enum):
    RAG = "Retrieval-Augmented Generation"
    LORA = "LoRA / PEFT Fine-tuning"
    CPT = "Continued Pretraining"
    MERGING = "Model Merging"
    DISTILLATION = "Knowledge Distillation"


# ------------------------------------------------------------------
# 2) دوال التقييم: كل تقنية لها دالة تُرجع درجة ملاءمة 0-100 + تبرير
# ------------------------------------------------------------------

@dataclass
class ScoreResult:
    technique: Technique
    score: float
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def score_rag(p: ProblemProfile) -> ScoreResult:
    score, reasons, warnings = 0.0, [], []

    if p.knowledge_type == KnowledgeType.VOLATILE_FACTS:
        score += 40
        reasons.append("المعرفة متغيرة زمنيًا؛ RAG يحدّثها دون إعادة تدريب")
    if p.update_frequency_days < 30:
        score += 25
        reasons.append(f"التحديث كل {p.update_frequency_days:.0f} يوم — تدريب متكرر غير عملي")
    if p.traceability_required:
        score += 20
        reasons.append("تتطلب تتبّع المصدر؛ RAG يوفر استشهادًا مباشرًا بالمستندات")
    if p.data_volume_examples < 50:
        score += 10
        reasons.append("بيانات تدريب قليلة جدًا لأي Fine-tuning فعّال")

    if p.latency_budget_ms < 200:
        score -= 15
        warnings.append("زمن استجابة ضيق جدًا؛ خطوة الاسترجاع (Retrieval) تضيف تأخيرًا")
    if p.knowledge_type == KnowledgeType.BEHAVIOR_STYLE:
        score -= 20
        warnings.append("RAG لا يُصلح مشاكل الأسلوب/التنسيق، فقط يضيف معلومات")

    return ScoreResult(Technique.RAG, max(0, min(100, score)), reasons, warnings)


def score_lora(p: ProblemProfile) -> ScoreResult:
    score, reasons, warnings = 0.0, [], []

    if p.knowledge_type in (KnowledgeType.BEHAVIOR_STYLE, KnowledgeType.REASONING_SKILL):
        score += 40
        reasons.append("هذه مشكلة سلوك/مهارة — المجال الأمثل لـ LoRA")
    if 100 <= p.data_volume_examples <= 50_000:
        score += 25
        reasons.append(f"{p.data_volume_examples} مثال — نطاق مثالي لـ PEFT")
    if p.compute_budget_gpu_hours < 50:
        score += 15
        reasons.append("ميزانية حوسبة محدودة؛ LoRA يحتاج جزءًا صغيرًا من تكلفة Full FT")
    if p.deployment_memory_gb < 24:
        score += 10
        reasons.append("ذاكرة نشر محدودة؛ يمكن دمج Adapters متعددة بكفاءة")

    if p.knowledge_type == KnowledgeType.VOLATILE_FACTS:
        score -= 30
        warnings.append("LoRA غير مناسب لمعرفة سريعة التغيّر — سيحتاج إعادة تدريب متكرر")
    if p.data_volume_examples < 50:
        score -= 20
        warnings.append("بيانات قليلة جدًا حتى لـ LoRA؛ خطر Overfitting مرتفع")

    return ScoreResult(Technique.LORA, max(0, min(100, score)), reasons, warnings)


def score_cpt(p: ProblemProfile) -> ScoreResult:
    score, reasons, warnings = 0.0, [], []

    if p.knowledge_type == KnowledgeType.STABLE_DOMAIN:
        score += 45
        reasons.append("فجوة معرفية بنيوية مستقرة — تحتاج تعديل التمثيلات الداخلية عميقًا")
    if p.data_volume_examples > 1_000_000:
        score += 25
        reasons.append("حجم بيانات ضخم يبرر تكلفة Continued Pretraining")
    if p.update_frequency_days > 180:
        score += 15
        reasons.append("معرفة مستقرة طويلة الأمد؛ لا حاجة لتحديث متكرر")
    if p.team_ml_expertise_level >= 4:
        score += 10
        reasons.append("الفريق يملك الخبرة لإدارة Catastrophic Forgetting والـ LR Warmup")

    if p.compute_budget_gpu_hours < 500:
        score -= 35
        warnings.append("ميزانية الحوسبة غير كافية لـ Continued Pretraining الجاد")
    if p.update_frequency_days < 30:
        score -= 30
        warnings.append("معرفة سريعة التغيّر؛ CPT مكلف جدًا للتحديث المتكرر")

    return ScoreResult(Technique.CPT, max(0, min(100, score)), reasons, warnings)


def score_merging(p: ProblemProfile) -> ScoreResult:
    score, reasons, warnings = 0.0, [], []

    if p.knowledge_type == KnowledgeType.COMBINED_CAPABILITY:
        score += 45
        reasons.append("الهدف دمج قدرات موجودة — هذا بالضبط ما صُمم له Merging")
    if p.has_pretrained_specialist_models:
        score += 30
        reasons.append("تتوفر نماذج متخصصة جاهزة — Merging يستغلها دون تدريب إضافي")
    if p.compute_budget_gpu_hours < 10:
        score += 15
        reasons.append("ميزانية حوسبة شبه معدومة؛ Merging يحتاج CPU غالبًا فقط")

    if not p.has_pretrained_specialist_models:
        score -= 40
        warnings.append("لا توجد نماذج متخصصة جاهزة للدمج — Merging غير قابل للتطبيق حاليًا")

    return ScoreResult(Technique.MERGING, max(0, min(100, score)), reasons, warnings)


def score_distillation(p: ProblemProfile) -> ScoreResult:
    score, reasons, warnings = 0.0, [], []

    if p.deployment_memory_gb < 8:
        score += 35
        reasons.append("قيد ذاكرة نشر صارم — Distillation يُنتج نموذجًا مضغوطًا")
    if p.latency_budget_ms < 100:
        score += 30
        reasons.append("ميزانية زمن استجابة ضيقة جدًا — نموذج Student أسرع بشكل جوهري")
    if p.knowledge_type in (KnowledgeType.BEHAVIOR_STYLE, KnowledgeType.REASONING_SKILL):
        score += 15
        reasons.append("يمكن نقل المهارة من Teacher كبير إلى Student صغير فعّال")

    if p.compute_budget_gpu_hours < 100:
        score -= 20
        warnings.append("Distillation الجيد يحتاج تدريبًا على مخرجات Teacher — تكلفة ليست صفرية")
    if p.deployment_memory_gb > 40:
        score -= 15
        warnings.append("لا قيد حقيقي على الذاكرة — فائدة Distillation أقل إلحاحًا")

    return ScoreResult(Technique.DISTILLATION, max(0, min(100, score)), reasons, warnings)


SCORERS: list[Callable[[ProblemProfile], ScoreResult]] = [
    score_rag, score_lora, score_cpt, score_merging, score_distillation
]


# ------------------------------------------------------------------
# 3) محرك القرار الرئيسي
# ------------------------------------------------------------------

def recommend(profile: ProblemProfile, top_k: int = 3) -> list[ScoreResult]:
    """يُرجع أفضل k تقنيات مرتبة تنازليًا بالدرجة."""
    results = [scorer(profile) for scorer in SCORERS]
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]


def print_recommendation(profile: ProblemProfile) -> None:
    print("=" * 70)
    print("تحليل المشكلة وتوصية الحل الاستراتيجي")
    print("=" * 70)
    results = recommend(profile, top_k=5)
    for i, r in enumerate(results, 1):
        bar = "█" * int(r.score / 5)
        print(f"\n{i}. {r.technique.value}  [{r.score:.0f}/100]  {bar}")
        for reason in r.reasons:
            print(f"   ✓ {reason}")
        for warning in r.warnings:
            print(f"   ⚠ {warning}")
    print("\n" + "=" * 70)
```

الآن لنطبّق هذا المحرك على **أربعة سيناريوهات واقعية** تمامًا كما تُطرح في اجتماعات المنتج أو مقابلات العمل:

```python
# ------------------------------------------------------------------
# السيناريو 1: شات بوت دعم فني يجيب عن سياسات شركة تتغيّر أسبوعيًا
# ------------------------------------------------------------------
scenario_1 = ProblemProfile(
    knowledge_type=KnowledgeType.VOLATILE_FACTS,
    data_volume_examples=0,
    update_frequency_days=7,
    traceability_required=True,
    latency_budget_ms=800,
    deployment_memory_gb=16,
    compute_budget_gpu_hours=20,
)
print_recommendation(scenario_1)
# التوقع: RAG يتصدّر بفارق كبير

# ------------------------------------------------------------------
# السيناريو 2: نموذج يجب أن يجيب دائمًا بصيغة JSON منظّمة
# بأسلوب علامة تجارية محدّدة (توجد 3000 مثال موسوم)
# ------------------------------------------------------------------
scenario_2 = ProblemProfile(
    knowledge_type=KnowledgeType.BEHAVIOR_STYLE,
    data_volume_examples=3000,
    update_frequency_days=365,
    traceability_required=False,
    latency_budget_ms=500,
    deployment_memory_gb=24,
    compute_budget_gpu_hours=30,
)
print_recommendation(scenario_2)
# التوقع: LoRA يتصدّر

# ------------------------------------------------------------------
# السيناريو 3: بناء نموذج يفهم لهجة طبية عربية متخصصة نادرة
# (2 مليار توكن من نصوص طبية عربية، ميزانية حوسبة كبيرة)
# ------------------------------------------------------------------
scenario_3 = ProblemProfile(
    knowledge_type=KnowledgeType.STABLE_DOMAIN,
    data_volume_examples=2_000_000_000,
    update_frequency_days=730,
    traceability_required=False,
    latency_budget_ms=1000,
    deployment_memory_gb=40,
    compute_budget_gpu_hours=2000,
    team_ml_expertise_level=5,
)
print_recommendation(scenario_3)
# التوقع: Continued Pretraining يتصدّر

# ------------------------------------------------------------------
# السيناريو 4: لدينا 3 نماذج متخصصة (كود، رياضيات، عربي) جاهزة
# نريد نموذجًا واحدًا يجمع الثلاث قدرات دون تدريب
# ------------------------------------------------------------------
scenario_4 = ProblemProfile(
    knowledge_type=KnowledgeType.COMBINED_CAPABILITY,
    data_volume_examples=0,
    update_frequency_days=float("inf"),
    traceability_required=False,
    latency_budget_ms=500,
    deployment_memory_gb=24,
    compute_budget_gpu_hours=5,
    has_pretrained_specialist_models=True,
)
print_recommendation(scenario_4)
# التوقع: Model Merging يتصدّر

# ------------------------------------------------------------------
# السيناريو 5: نموذج ممتاز الأداء لكن يجب أن يعمل على هاتف محمول
# ------------------------------------------------------------------
scenario_5 = ProblemProfile(
    knowledge_type=KnowledgeType.REASONING_SKILL,
    data_volume_examples=5000,
    update_frequency_days=365,
    traceability_required=False,
    latency_budget_ms=50,
    deployment_memory_gb=2,
    compute_budget_gpu_hours=150,
)
print_recommendation(scenario_5)
# التوقع: Distillation يتصدّر
```

شغّل هذا الكود وستلاحظ أن المحرك لا يُعطي "إجابة سحرية واحدة" بل **توزيع درجات مع تبرير شفّاف** — وهذا بالضبط ما يجب أن يحدث في اجتماع حقيقي: تعرض الخيارات مع أسبابها الكمّية، لا تملي قرارًا من فراغ.

**نقطة جوهرية يكشفها الكود:** في الواقع العملي، النتيجة النهائية غالبًا ليست تقنية واحدة بل **تركيبة**. السيناريو 1 مثلًا قد يحتاج RAG للحقائق المتغيرة + LoRA خفيف لضبط أسلوب الإجابة. هذا يقودنا للنقطة التالية.

### التركيبات الهجينة: الواقع ليس اختيارًا أحاديًا

```python
@dataclass
class HybridRecommendation:
    primary: Technique
    complementary: list[Technique]
    rationale: str


HYBRID_PATTERNS: dict[tuple[KnowledgeType, bool], HybridRecommendation] = {
    (KnowledgeType.VOLATILE_FACTS, True): HybridRecommendation(
        primary=Technique.RAG,
        complementary=[Technique.LORA],
        rationale=(
            "RAG يجلب الحقائق المحدّثة، بينما LoRA خفيف يُدرَّب على كيفية "
            "استخدام هذا السياق بأسلوب الإجابة المطلوب (تنسيق، نبرة، لغة الاستشهاد)"
        ),
    ),
    (KnowledgeType.COMBINED_CAPABILITY, True): HybridRecommendation(
        primary=Technique.MERGING,
        complementary=[Technique.DISTILLATION],
        rationale=(
            "ادمج النماذج المتخصصة أولًا بـ TIES/DARE، ثم قطّر الناتج "
            "إلى نموذج أصغر إذا كانت الميزانية التشغيلية (Inference) هي القيد النهائي"
        ),
    ),
    (KnowledgeType.STABLE_DOMAIN, True): HybridRecommendation(
        primary=Technique.CPT,
        complementary=[Technique.LORA, Technique.RAG],
        rationale=(
            "CPT يبني الأساس المعرفي العميق للمجال، ثم LoRA يضبط المهام "
            "النهائية (Instruction Following)، ثم RAG يغطي أي تحديثات لاحقة"
        ),
    ),
}
```

هذا النمط — **RAG + LoRA معًا** — أصبح النمط السائد فعليًا في الأنظمة الإنتاجية الحديثة (2024-2025): RAG يحل مشكلة "ماذا أعرف الآن؟" وLoRA يحل مشكلة "كيف أتصرف بما أعرف؟". لا تقع في فخ التفكير بأنها خيارات حصرية متبادلة.

## 5. 💡 نصائح وحيل عملية

- **ابدأ دائمًا بـ RAG كخط أساس (Baseline)** حتى لو كنت متأكدًا أن الحل النهائي Fine-tuning. RAG أرخص وأسرع للتجربة، وغالبًا يكشف أن 60% من "مشاكل المعرفة" المُتصوَّرة هي في الحقيقة مشاكل استرجاع لا مشاكل نموذج.
- **قبل أي Fine-tuning، اسأل: "هل يمكن حل هذا بـ Prompt Engineering فقط؟"** (الفصل 33). الترتيب الصحيح للتكلفة التصاعدية: Prompting < RAG < LoRA < Merging < Distillation < Continued Pretraining < Full Fine-tuning < Pretraining من الصفر.
- **لا تخلط بين "النموذج لا يعرف" و"النموذج لا يستطيع الوصول للمعلومة في السياق الحالي".** أحيانًا الحل هو ببساطة سياق أطول (Long Context) أو تلخيص أفضل للمستندات، لا تقنية جديدة كاملة.
- **قِس تكلفة الصيانة طويلة الأمد لا تكلفة البناء الأولى فقط.** نظام RAG يحتاج صيانة لقاعدة المتجهات والفهرسة باستمرار؛ نموذج مُدرَّب بـ Fine-tuning "يتجمّد" حتى إعادة التدريب — أيهما أرخص على مدى سنة كاملة؟
- **استخدم A/B Testing حقيقي لا مجرد حدس** قبل الالتزام بأي تقنية مكلفة؛ جرّب على عيّنة صغيرة من المستخدمين قبل تعميم الحل.

## 6. ⚠️ أخطاء شائعة ومصائد

- **الخطأ الأكبر: اللجوء لـ Fine-tuning لحل مشكلة معرفة متغيرة.** هذا يُنتج نظامًا يحتاج إعادة تدريب أسبوعية، وهو غير مستدام ماليًا وهندسيًا.
- **افتراض أن RAG "يحل كل شيء دون تدريب".** RAG لا يُصلح مشاكل الأسلوب أو التنسيق أو القدرة على التفكير المركّب (Multi-hop Reasoning) الذي يتطلب أحيانًا ضبطًا في كيفية استخدام النموذج للسياق المُسترجَع.
- **تجاهل تكلفة بناء وصيانة Pipeline الاسترجاع نفسه** (Chunking، Embedding model، Vector DB، Re-ranking) عند تقدير "تكلفة RAG" — هذه ليست تقنية بسيطة مجانية، بل نظام هندسي كامل سيُغطى لاحقًا بالتفصيل.
- **الخلط بين "قابلية الدمج التقنية" و"قابلية الدمج الدلالية"** في Merging: دمج نموذجين غير متوافقين معرفيًا (أحدهما يجيب بالعربية الفصحى والآخر بالعامية) ينتج نموذجًا هجينًا غير متّسق، حتى لو نجحت العملية الحسابية.
- **استخدام Distillation كحل سحري لكل مشكلة أداء** متجاهلًا أن الـ Student قد يفقد قدرات دقيقة (خصوصًا في الاستدلال المنطقي المعقّد) لا يمكن استعادتها بسهولة.

## 7. ⚖️ مصفوفة المقارنة الشاملة — الجدول الأهم في الكتاب

| المعيار | RAG | LoRA/PEFT | Continued Pretraining | Model Merging | Distillation |
|---|---|---|---|---|---|
| **نوع المشكلة المثالي** | حقائق متغيرة | أسلوب/تنسيق/مهارة محدّدة | فجوة معرفية بنيوية عميقة | دمج قدرات موجودة | تقليل تكلفة الاستدلال |
| **بيانات مطلوبة** | مستندات فقط (0 أمثلة تدريب) | 100 – 50K مثال | ملايين-مليارات توكن | صفر (نماذج جاهزة) | آلاف الأمثلة + Teacher |
| **تكلفة حوسبة** | منخفضة جدًا (بدون تدريب) | منخفضة | عالية جدًا | منخفضة جدًا (CPU غالبًا) | متوسطة |
| **زمن التحديث** | دقائق | ساعات | أيام-أسابيع | ساعات (دمج) | أيام (تدريب Student) |
| **قابلية التتبع/الاستشهاد** | ممتازة (مصدر صريح) | معدومة | معدومة | معدومة | معدومة |
| **يُصلح مشاكل الأسلوب؟** | لا | نعم | جزئيًا | يعتمد على النماذج المدموجة | نعم (إن وُجد في Teacher) |
| **يُصلح مشاكل الحقائق المتغيرة؟** | نعم بامتياز | لا (يحتاج إعادة تدريب) | لا (نفس المشكلة بتكلفة أعلى) | لا | لا |
| **خطر Catastrophic Forgetting** | لا يوجد (لا تدريب) | منخفض | مرتفع (يُدار بـ EWC/Replay) | متوسط (Interference) | يعتمد على جودة التقطير |
| **يُسرّع الاستدلال؟** | لا (بل يُبطئه قليلًا بخطوة الاسترجاع) | لا | لا | لا (ما لم يُدمج مع Pruning) | نعم بشكل جوهري |
| **يقلّل حجم النموذج؟** | لا | لا (Adapter صغير يُضاف) | لا | لا (أحيانًا يكبر الحجم، كما في Depth Upscaling) | نعم، هذا هدفه الأساسي |
| **تعقيد البنية التحتية** | عالٍ (Vector DB + Embedding + Retrieval Pipeline) | منخفض | منخفض نسبيًا (تدريب تقليدي) | منخفض جدًا | متوسط (يحتاج Teacher نشطًا وقت التدريب) |
| **مستوى الخبرة المطلوب** | متوسط | متوسط | عالٍ | متوسط-عالٍ | عالٍ |
| **الحالة الأسوأ عند سوء التطبيق** | معلومات غير ذات صلة تُسترجَع (Noisy Context) | Overfitting على بيانات قليلة | نسيان كارثي للقدرات الأصلية | تداخل مدمّر (Catastrophic Interference) | فقدان قدرات دقيقة من Teacher |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل حدّدت بوضوح: هل المشكلة "معرفة" أم "سلوك"؟ (السؤال الذهبي أولًا)
- [ ] هل جرّبت Prompt Engineering قبل أي استثمار في تدريب أو بنية استرجاع؟
- [ ] هل قِست تكرار تغيّر المعلومات المطلوبة (Update Frequency) بشكل كمّي؟
- [ ] هل تحتاج قابلية تتبّع المصدر (مجال منظَّم قانونيًا/طبيًا)؟ إن كان نعم، RAG أولوية قصوى
- [ ] هل حسبت تكلفة الصيانة طويلة الأمد لا فقط تكلفة البناء الأولى؟
- [ ] هل اختبرت الحل المقترح على عيّنة محدودة (Pilot) قبل التعميم؟
- [ ] هل فكّرت في تركيبة هجينة (RAG+LoRA، Merging+Distillation) بدل خيار أحادي؟
- [ ] هل قِست الأثر الجانبي المحتمل (نسيان، تداخل، هلوسة) قبل النشر الإنتاجي؟
- [ ] هل وثّقت القرار وأسبابه الكمّية للرجوع إليها لاحقًا عند مراجعة الأداء؟

## 9. 🎯 أسئلة مقابلات

**س1: متى تختار RAG بدل Fine-tuning، ولماذا تحديدًا؟**
> عندما تكون المشكلة متعلقة بمعرفة متغيرة زمنيًا أو تتطلب قابلية تتبّع للمصدر. الفكرة الجوهرية أن RAG يفصل "المعرفة" عن "الأوزان"، فتحديث المعرفة يصبح بسرعة تحديث قاعدة بيانات بدل إعادة تدريب نموذج كامل. كذلك أبحاث مثل Gekhman et al. 2024 تُظهر أن تعليم النموذج حقائق جديدة تمامًا عبر Fine-tuning يزيد خطر الهلوسة لأن النموذج يتعلّم "الثقة" أسرع من تعلّمه "الدقة".

**س2: ما الفرق الجوهري بين استخدام LoRA واستخدام Continued Pretraining لنفس الهدف؟**
> LoRA يضبط سلوك النموذج الحالي ضمن حيّز صغير من الباراميترات (Low-Rank Update) دون تغيير جوهري في التمثيلات الداخلية، مناسب لتعليم مهارة أو أسلوب جديد باستخدام بيانات قليلة نسبيًا. أما Continued Pretraining فيُحدّث كل الأوزان (أو جزءًا كبيرًا منها) على كمّ ضخم من النصوص لبناء معرفة مجال جديدة بالكامل في التمثيلات الداخلية للنموذج، وهو أكثر قوة لكن أكثر تكلفة وأعلى خطرًا من حيث النسيان الكارثي.

**س3: لديك نموذج يعمل جيدًا لكنه بطيء جدًا للنشر على الهاتف. هل تستخدم Pruning أم Distillation؟ وكيف تقرر؟**
> يعتمد على مقدار التقليص المطلوب ومدى الحساسية للدقة. Pruning (خصوصًا Structured) أسرع لتطبيقه ويحافظ على البنية الأصلية تقريبًا، مناسب لتقليص معتدل (20-50%). Distillation أقوى لتقليص جذري (نموذج أصغر بعشر مرات مثلًا) لأنه يسمح بتصميم بنية Student جديدة بالكامل محسّنة للهدف، لكنه يتطلب تدريبًا كاملًا من جديد وبيانات أكثر ووقتًا أطول. غالبًا أفضل نتيجة تأتي من دمجهما: تقليم أولي ثم تقطير، أو العكس.

**س4: نظام RAG لديك يعطي إجابات خاطئة رغم أن المعلومة الصحيحة موجودة في قاعدة البيانات. هل الحل Fine-tuning النموذج ليفهم أفضل؟**
> ليس بالضرورة أولًا. يجب تشخيص أين تكمن المشكلة تحديدًا: هل في خطوة الاسترجاع (Retrieval) — المستند الصحيح لم يُسترجَع أصلًا بسبب جودة Embedding أو استراتيجية Chunking سيئة؟ أم في خطوة التوليد (Generation) — المستند الصحيح وُجد في السياق لكن النموذج تجاهله أو أخطأ في قراءته؟ التشخيص الأول (الأشيع) يُصلح بتحسين Retrieval Pipeline، والثاني فقط قد يستدعي LoRA خفيف لتحسين "الانتباه" للسياق المُقدَّم (يُعرف أحيانًا بـ RAG Fine-tuning أو Context Grounding Training).

**س5: كيف تبرّر لمدير غير تقني اختيارك بين هذه التقنيات من منظور تكلفة-عائد (ROI)؟**
> أترجم كل تقنية لثلاثة أرقام يفهمها أي مدير: (1) تكلفة البناء الأولى بالدولار/الساعات، (2) تكلفة الصيانة الشهرية، (3) زمن الاستجابة لتغيّر المتطلبات. RAG غالبًا الأرخص بنيًا وصيانة لكنه يحتاج بنية تحتية أولية (Vector DB)؛ LoRA رخيص البناء ومتوسط الصيانة؛ Continued Pretraining الأغلى بناءً لكن قد يكون الأرخص تشغيليًا إن كانت المعرفة مستقرة طويلة الأمد. أعرض هذا كجدول قرار بسيط مشابه لمصفوفة هذا الفصل، لا كحديث تقني معقّد.

## 10. 🧪 تمرين عملي

**Mini-project: محرك القرار الخاص بك**

1. وسّع `ProblemProfile` ليشمل معيارًا سادسًا: **"حساسية البيانات" (Data Sensitivity)** — هل البيانات سرّية جدًا بحيث لا يمكن إرسالها لنموذج Teacher خارجي (لـ Distillation) أو تخزينها في Vector DB سحابي (لـ RAG)؟ عدّل دوال `score_*` لتعكس هذا القيد (مثلًا: إذا كانت البيانات حساسة جدًا وDistillation يتطلب Teacher API خارجي، خفّض درجة Distillation بشكل كبير).

2. طبّق المحرك على مشكلة حقيقية من عملك أو دراستك (أو اختلق سيناريو واقعيًا من مجالك: تعليمي، صحي، قانوني، تجارة إلكترونية) واكتب تقرير قصير (نصف صفحة) يبرر التوصية النهائية بلغة يفهمها مدير منتج غير تقني.

3. **تحدٍّ للمتقدمين:** حوّل `recommend()` إلى دالة تُقدّر **تكلفة مالية تقريبية بالدولار** لكل تقنية بناءً على: سعر GPU-hour، تكلفة API لنموذج Teacher (إن وُجد)، تكلفة Vector DB الشهرية (لـ RAG)، وأنتج رسمًا بيانيًا (باستخدام matplotlib) يقارن **التكلفة التراكمية خلال 12 شهرًا** للتقنيات الثلاث الأعلى تقييمًا، لتوضيح نقطة التعادل (Break-even Point) بين الحلول — مثلًا متى يصبح بناء RAG أرخص من الاستمرار بفواتير API لنموذج Teacher ضخم؟

## 11. 🔗 جسر إلى الفصل القادم

لقد بنيت الآن البوصلة الاستراتيجية الكاملة: متى تلجأ لكل تقنية من تقنيات إعادة استخدام النماذج الخمس. لكن لاحظ أن أحد الخيارات الأكثر شيوعًا في مصفوفتنا — **LoRA/PEFT** — ذُكر عشرات المرات كـ"الحل الأرخص والأسرع لتعليم المهارة والأسلوب"، لكننا لم نشرح بعد **كيف يعمل فعليًا تحت غطاء المحرك**، ولا كيف نطبّقه بالضبط من الصفر بكود كامل، ولا كيف نضغطه أكثر بتقنية QLoRA لتدريب نماذج ضخمة على GPU واحد متواضع.

والأهم: قبل أن نصل حتى إلى LoRA، هناك سؤال أبسط وأرخص يجب أن تطرحه دائمًا أولًا — وهو ما لمّحنا إليه في نصائح هذا الفصل: **"هل يمكنني حل هذه المشكلة بصياغة Prompt أذكى فقط، دون أي تدريب على الإطلاق؟"**

هذا هو بالضبط بوابة الجزء السابع من كتابنا: **الضبط والمحاذاة**. سنبدأ بالفصل 33 — **هندسة الأوامر (Prompt Engineering)** — حيث ستكتشف أن أرخص وأذكى تقنية في كامل هذا الكتاب قد لا تكون تدريبًا على الإطلاق، بل فنًّا دقيقًا في كيفية "التحدث" مع النموذج الذي تملكه بالفعل.

## 12. 📚 مراجع للتعمّق

- Gekhman, Z., et al. (2024). *"Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?"* — الورقة الأساسية التي تشرح رياضيًا لماذا Fine-tuning على معرفة جديدة تمامًا يزيد الهلوسة، وتدعم قاعدة "RAG للمعرفة، Fine-tuning للمهارة".
- Lewis, P., et al. (2020). *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."* NeurIPS — الورقة التأسيسية لـ RAG (سنتعمّق فيها لاحقًا في الجزء العاشر عند تناول التطبيقات والوكلاء).
- Ovadia, O., et al. (2024). *"Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs."* — دراسة تجريبية مباشرة تقارن الطريقتين على معايير متعددة، نتائجها تدعم مصفوفة هذا الفصل تجريبيًا.
- Balaguer, A., et al. (2024). *"RAG vs Fine-tuning: Pipelines, Tradeoffs, and a Case Study on Agriculture."* NVIDIA — دراسة حالة صناعية واقعية توضح التركيبات الهجينة بين RAG وFine-tuning.

---

🎬 **إلى اللقاء في الفصل القادم**، حيث سنكتشف معًا أن أحيانًا أقوى أدوات هندسة LLM ليست خوارزمية تدريب معقّدة، بل جملة مكتوبة بعناية.

=================================================================================================================

---

- **تجربة Python:** [`chapter_32.py`](../../../book_code/examples/chapters/chapter_32.py)
- **دفتر تفاعلي:** [`chapter_32.ipynb`](../../../book_code/notebooks/chapters/chapter_32.ipynb)
