# <span class="chapter-number">64 / 69</span> الفصل 64: هندسة التكلفة — Self-Hosting مقابل API، والتوجيه الذكي للنماذج {#chapter-64 .chapter-title}

![خريطة الفصل 64: الفصل 64: هندسة التكلفة — Self-Hosting مقابل API، والتوجيه الذكي للنماذج](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-64.svg){.mind-map}

![مخطط مفاهيم الفصل 64: الفصل 64: هندسة التكلفة — Self-Hosting مقابل API، والتوجيه الذكي للنماذج](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-64.svg){.concept-diagram}

> *الجزء 11: النشر والتشغيل (LLMOps) — الفصل الختامي*

---

## 1. لماذا يهمّك هذا؟ 🤔

اجتماع مجلس إدارة متوتر. أنت مهندس LLMOps الرئيسي، ومدير المالية يعرض شريحة واحدة على الشاشة: **"فاتورة OpenAI API هذا الشهر: 187,000 دولار. الشهر الماضي كانت 94,000 دولار. من يستطيع تفسير هذا؟"**

تتلعثم قليلاً، لأن الحقيقة محرجة: لا أحد كان يراقب التكلفة بشكل منهجي. كل مطور في الفريق كان يستدعي `gpt-4` لكل شيء — حتى لتصنيف بسيط لنوايا المستخدم كان يمكن حله بنموذج أصغر بـ 50 مرة أرخص! وأسوأ من ذلك: محادثات طويلة السياق كانت تُعاد إرسالها بالكامل مع كل رسالة جديدة (لأن أحدًا لم يُطبّق KV Caching أو إدارة سياق ذكية)، مما يضاعف التكلفة مرات عديدة بلا داعٍ.

يسألك المدير التنفيذي سؤالًا مباشرًا: **"هل نبني بنية تحتية خاصة بنا (Self-Hosting) لنوفر المال، أم نستمر مع API الخارجي؟"** تجيب بصدق: "لا أعرف... لم أحسبها رقميًا بعد." هذه الإجابة — مهما كانت صادقة — تُضعف ثقة القيادة بك كمهندس مسؤول عن القرارات الاستراتيجية.

هذا بالضبط ما يحدث في عشرات الشركات الناشئة: قرارات التكلفة تُتخذ بالحدس والعاطفة ("Self-hosting يبدو أرخص لأننا لا ندفع لكل طلب!") بدلًا من حساب رياضي دقيق يأخذ في الاعتبار: تكلفة الأجهزة، معدل الاستخدام الفعلي (Utilization)، تكلفة الفريق الهندسي اللازم للصيانة، ومرونة التوسع.

في هذا الفصل الختامي من جزء LLMOps، سنبني **حاسبة تكلفة حقيقية** تقارن Self-Hosting مقابل API رقميًا، وسنصمم نظام **Model Routing/Cascading** ذكي يوجّه كل طلب للنموذج الأرخص الكافي لحل المهمة — بدلًا من استخدام "المدفع الأكبر" لكل عصفور.

---


**الفكرة الجوهرية:** هندسة التكلفة ليست "تقليل الإنفاق بأي ثمن"، بل **مطابقة دقيقة بين تعقيد المهمة وقوة (وتكلفة) النموذج المستخدم لحلها** — بالإضافة لقرار بنيوي مدروس حول من يملك البنية التحتية.

---

## 3. الشرح المتدرّج

### 🟢 3.1 طبقة الحدس: لماذا "الأرخص ظاهريًا" قد يكون الأغلى فعليًا؟

قبل الغوص في الأرقام، يجب أن نُفكك خرافة شائعة: **"تشغيل نموذجي الخاص دائمًا أرخص من دفع API."** هذا صحيح فقط في ظروف معينة. السؤال الحقيقي الذي يجب طرحه هو:

> **هل معدل استخدامي (Utilization Rate) لهذه الأجهزة مرتفع بما يكفي لتبرير تكلفتها الثابتة؟**

فكّر في الأمر كتأجير سيارة مقابل شرائها: إذا كنت تقود يوميًا بكثافة، الشراء (Self-Hosting) أرخص على المدى الطويل. لكن إذا كنت تقود مرة في الأسبوع، التأجير (API) أرخص بكثير لأنك لا تدفع ثمن السيارة وهي واقفة في المرآب (GPU idle time).

### 🟡 3.2 طبقة الآلية: بناء حاسبة التكلفة الرياضية

لنصغ المعادلة بدقة. تكلفة **Self-Hosting الشهرية** تتكوّن من:


> **$C_{self} = N_{gpu} \times P_{gpu/hr} \times 730_{⏟(}$تكلفة الأجهزة$_{)} + S_{eng⏟(}$تكلفة فريق الصيانة$_{)} + C_{overhead⏟(}$شبكة، تخزين، مراقبة₎**


بينما تكلفة **API الخارجي** الشهرية:


> **$C_{api} = \sum_{i=1}^{n}(T_{in, i} \times P_{in} + T_{out, i} \times P_{out})$**


حيث $T_{in, i}$ و$T_{out, i}$ هما عدد Tokens الدخول والخروج للطلب i، و$P_{in}, P_{out}$ أسعار الوحدة. **نقطة التعادل (Break-even Point)** هي عدد الطلبات الشهرية $n^{*}$ حيث $C_{self} = C_{api}$:


> **$n^{*} = (C_{self}) / (T¯_{in} \times P_{in} + T¯_{out} \times P_{out})$**


فوق هذا العدد، Self-Hosting أرخص؛ تحته، API أرخص. لنُحوّل هذا لكود عملي.

```python
"""
cost_calculator.py
حاسبة تكلفة شاملة تقارن Self-Hosting مقابل API الخارجي
بناءً على معاملات حقيقية قابلة للتخصيص حسب سيناريو كل شركة.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class SelfHostingConfig:
    """معاملات تكلفة الاستضافة الذاتية"""
    num_gpus: int
    gpu_hourly_cost_usd: float          # مثال: H100 على AWS ≈ $4-8/ساعة حسب النوع والمنطقة
    engineering_fte_monthly_cost: float  # تكلفة مهندس LLMOps جزئي/كامل شهريًا
    engineering_fte_fraction: float      # أي جزء من وقت المهندس مخصص لهذا (0.0-1.0)
    overhead_monthly_usd: float = 2000.0  # شبكة، تخزين، مراقبة، نسخ احتياطي
    gpu_utilization_rate: float = 1.0     # نسبة الوقت الفعلي للاستخدام (أهم متغير!)

    @property
    def monthly_hours(self) -> float:
        return 730.0  # متوسط ساعات الشهر

    @property
    def total_monthly_cost(self) -> float:
        gpu_cost = (
            self.num_gpus * self.gpu_hourly_cost_usd *
            self.monthly_hours * self.gpu_utilization_rate
        )
        eng_cost = self.engineering_fte_monthly_cost * self.engineering_fte_fraction
        return gpu_cost + eng_cost + self.overhead_monthly_usd


@dataclass
class APIConfig:
    """معاملات تكلفة استخدام API خارجي (أسعار تقريبية توضيحية — تحقق من المزوّد الفعلي)"""
    price_per_million_input_tokens: float
    price_per_million_output_tokens: float
    avg_input_tokens_per_request: int
    avg_output_tokens_per_request: int

    def monthly_cost(self, monthly_requests: int) -> float:
        input_cost = (
            monthly_requests * self.avg_input_tokens_per_request / 1_000_000
            * self.price_per_million_input_tokens
        )
        output_cost = (
            monthly_requests * self.avg_output_tokens_per_request / 1_000_000
            * self.price_per_million_output_tokens
        )
        return input_cost + output_cost


class CostComparisonEngine:
    """
    محرك مقارنة شامل يحسب نقطة التعادل (Break-even Point)
    ويُولّد توصية واضحة بناءً على الحجم المتوقع للطلبات.
    """

    def __init__(self, self_hosting: SelfHostingConfig, api: APIConfig) -> None:
        self.self_hosting = self_hosting
        self.api = api

    def break_even_requests(self) -> float:
        """عند كم طلب شهري تتساوى التكلفتان؟"""
        cost_per_request = (
            self.api.avg_input_tokens_per_request / 1_000_000 * self.api.price_per_million_input_tokens
            + self.api.avg_output_tokens_per_request / 1_000_000 * self.api.price_per_million_output_tokens
        )
        if cost_per_request == 0:
            return float("inf")
        return self.self_hosting.total_monthly_cost / cost_per_request

    def compare_at_volume(self, monthly_requests: int) -> dict:
        self_cost = self.self_hosting.total_monthly_cost
        api_cost = self.api.monthly_cost(monthly_requests)
        cheaper = "self_hosting" if self_cost < api_cost else "api"
        savings = abs(self_cost - api_cost)

        return {
            "monthly_requests": monthly_requests,
            "self_hosting_cost_usd": round(self_cost, 2),
            "api_cost_usd": round(api_cost, 2),
            "cheaper_option": cheaper,
            "monthly_savings_usd": round(savings, 2),
            "break_even_requests": round(self.break_even_requests()),
        }

    def generate_recommendation(self, projected_monthly_requests: int, growth_rate: float = 0.1) -> str:
        """
        توصية استراتيجية تأخذ بالحسبان ليس فقط التكلفة الحالية
        بل اتجاه النمو المتوقع — قرار ديناميكي وليس لحظيًا فقط.
        """
        current = self.compare_at_volume(projected_monthly_requests)
        future_volume = int(projected_monthly_requests * (1 + growth_rate) ** 6)  # توقع 6 أشهر
        future = self.compare_at_volume(future_volume)

        lines = [
            f"📊 عند الحجم الحالي ({projected_monthly_requests:,} طلب/شهر):",
            f"   Self-Hosting: ${current['self_hosting_cost_usd']:,.2f} | "
            f"API: ${current['api_cost_usd']:,.2f}",
            f"   الأرخص: {current['cheaper_option']} "
            f"(توفير ${current['monthly_savings_usd']:,.2f})",
            "",
            f"📈 عند الحجم المتوقع بعد 6 أشهر ({future_volume:,} طلب/شهر "
            f"بافتراض نمو {growth_rate:.0%} شهريًا):",
            f"   Self-Hosting: ${future['self_hosting_cost_usd']:,.2f} | "
            f"API: ${future['api_cost_usd']:,.2f}",
            f"   الأرخص: {future['cheaper_option']}",
            "",
            f"⚖️ نقطة التعادل: {current['break_even_requests']:,} طلب/شهر",
        ]

        if current['cheaper_option'] != future['cheaper_option']:
            lines.append(
                "\n🔄 تنبيه استراتيجي: التوصية المثلى تتغيّر مع النمو! "
                "خطّط لهجرة تدريجية بدل قرار نهائي الآن."
            )

        return "\n".join(lines)


# ───────────────────────── مثال تطبيقي واقعي ─────────────────────────
if __name__ == "__main__":
    # سيناريو: شركة تفكر باستضافة LLaMA 3 70B على 4x H100
    self_hosting_config = SelfHostingConfig(
        num_gpus=4,
        gpu_hourly_cost_usd=5.5,              # تقريبي لـ H100 على سحابة تجارية
        engineering_fte_monthly_cost=12_000,   # راتب مهندس LLMOps متوسط
        engineering_fte_fraction=0.3,          # 30% من وقته فقط مخصص لهذا النظام
        overhead_monthly_usd=1500,
        gpu_utilization_rate=0.6,              # ⚠️ الأجهزة ليست مُستغَلّة 100% من الوقت!
    )

    api_config = APIConfig(
        price_per_million_input_tokens=3.0,    # مثال توضيحي قريب من أسعار GPT-4-class
        price_per_million_output_tokens=15.0,
        avg_input_tokens_per_request=800,
        avg_output_tokens_per_request=300,
    )

    engine = CostComparisonEngine(self_hosting_config, api_config)

    print(engine.generate_recommendation(projected_monthly_requests=500_000, growth_rate=0.15))
    print("\n" + "=" * 60)
    print("📋 مقارنات عند أحجام مختلفة:")
    for volume in [50_000, 200_000, 500_000, 2_000_000]:
        result = engine.compare_at_volume(volume)
        print(f"  {volume:>10,} طلب/شهر → الأرخص: {result['cheaper_option']:12} "
              f"(توفير ${result['monthly_savings_usd']:>10,.2f})")
```

> 🟪 **صندوق التعمّق:** لاحظ أن `gpu_utilization_rate = 0.6` في المثال أعلاه — هذا **المتغير الأهم** الذي يتجاهله معظم المهندسين. إذا كانت أجهزتك تعمل بكامل طاقتها 24/7 بمعدل استخدام 95%+ (مثل خدمة عالية الطلب ثابتة)، Self-Hosting يصبح جذابًا جدًا. لكن إذا كان الطلب متذبذبًا (Bursty) — ذروة صباحية وخمول ليلي — فإنك تدفع ثمن GPU تجلس خاملة نصف اليوم، وهذا يقلب المعادلة تمامًا لصالح API أو **Hybrid Approach** (نناقشه أدناه).

### 🟡 3.3 طبقة الآلية: Model Routing/Cascading — لا تستخدم مدفعًا لقتل بعوضة

الآن للجزء الأكثر تأثيرًا عمليًا: **ليس كل طلب يحتاج أقوى (وأغلى) نموذج لديك.** تصنيف نية بسيطة لا يحتاج GPT-4-class؛ يكفيه نموذج صغير بتكلفة أقل بعشرات المرات. الفكرة: ابنِ **تسلسلاً هرميًا (Cascade)** من النماذج، ووجّه كل طلب أولاً للأرخص، وصعّده فقط عند الحاجة الفعلية.

```python
"""
model_cascade_router.py
نظام توجيه هرمي (Cascading) يوجّه كل طلب للنموذج الأرخص الكافي،
ويُصعّد فقط عند عدم الثقة الكافية في الإجابة.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol


class ModelTier(Enum):
    TIER_1_SMALL = "small"      # مثال: نموذج محلي صغير (Phi-3, Gemma-2B) — شبه مجاني
    TIER_2_MEDIUM = "medium"    # مثال: GPT-4o-mini / Claude Haiku — رخيص
    TIER_3_LARGE = "large"       # مثال: GPT-4o / Claude Opus — الأغلى والأقوى


@dataclass
class TierConfig:
    tier: ModelTier
    cost_per_1k_tokens_usd: float
    confidence_threshold: float   # الحد الأدنى للثقة قبل القبول دون تصعيد
    call_fn: Callable[[str], "ModelResponse"]


@dataclass
class ModelResponse:
    text: str
    confidence_score: float       # 0.0-1.0، كيف نحصل عليها؟ (راجع القسم التالي)
    tokens_used: int
    tier_used: ModelTier


@dataclass
class CascadeResult:
    final_response: ModelResponse
    escalation_path: list[ModelTier] = field(default_factory=list)
    total_cost_usd: float = 0.0


class ModelCascadeRouter:
    """
    يوجّه الطلبات عبر سلسلة نماذج متصاعدة التكلفة والقوة.
    يتوقف عند أول Tier يُحقق ثقة كافية، موفرًا التكلفة في الحالات السهلة
    (وهي الأغلبية الساحقة من الطلبات الواقعية في معظم التطبيقات).
    """

    def __init__(self, tiers: list[TierConfig]) -> None:
        # التأكد أن الـ Tiers مرتبة من الأرخص للأغلى
        self.tiers = sorted(tiers, key=lambda t: t.cost_per_1k_tokens_usd)
        self.stats = {tier.tier: 0 for tier in self.tiers}
        self.total_cost_saved_estimate = 0.0

    def route(self, prompt: str) -> CascadeResult:
        escalation_path: list[ModelTier] = []
        total_cost = 0.0

        for i, tier_config in enumerate(self.tiers):
            response = tier_config.call_fn(prompt)
            escalation_path.append(tier_config.tier)

            cost = (response.tokens_used / 1000) * tier_config.cost_per_1k_tokens_usd
            total_cost += cost
            self.stats[tier_config.tier] += 1

            # هل هذا الـ Tier واثق بما يكفي من إجابته؟
            if response.confidence_score >= tier_config.confidence_threshold:
                # حساب التوفير التقديري: ماذا لو ذهبنا مباشرة للـ Tier الأعلى؟
                if i < len(self.tiers) - 1:
                    hypothetical_largest_cost = (
                        response.tokens_used / 1000 * self.tiers[-1].cost_per_1k_tokens_usd
                    )
                    self.total_cost_saved_estimate += (hypothetical_largest_cost - cost)

                return CascadeResult(
                    final_response=response,
                    escalation_path=escalation_path,
                    total_cost_usd=round(total_cost, 6),
                )

            # غير واثق بما يكفي → صعّد للـ Tier التالي (إن وُجد)

        # وصلنا لآخر Tier دون ثقة كافية — نُعيد أفضل ما لدينا على أي حال
        return CascadeResult(
            final_response=response,
            escalation_path=escalation_path,
            total_cost_usd=round(total_cost, 6),
        )

    def report(self) -> str:
        total_requests = sum(self.stats.values())
        lines = [f"📊 توزيع الطلبات عبر {total_requests} استدعاء:"]
        for tier, count in self.stats.items():
            pct = count / total_requests * 100 if total_requests else 0
            lines.append(f"   {tier.value:10}: {count:5} طلب ({pct:.1f}%)")
        lines.append(f"💰 التوفير التقديري الإجمالي: ${self.total_cost_saved_estimate:.4f}")
        return "\n".join(lines)


# ───────────────── محاكاة دوال استدعاء كل Tier ─────────────────
def simulate_small_model_call(prompt: str) -> ModelResponse:
    """نموذج صغير محلي — سريع ورخيص جدًا، لكن ثقته منخفضة للمهام المعقدة"""
    is_simple = len(prompt.split()) < 15  # قاعدة تبسيطية؛ في الواقع نستخدم heuristics أذكى
    confidence = 0.9 if is_simple else 0.4
    return ModelResponse(
        text=f"[Tier1] إجابة سريعة لـ: {prompt[:30]}",
        confidence_score=confidence,
        tokens_used=50,
        tier_used=ModelTier.TIER_1_SMALL,
    )


def simulate_medium_model_call(prompt: str) -> ModelResponse:
    confidence = 0.85 if "معقد جدًا" not in prompt else 0.5
    return ModelResponse(
        text=f"[Tier2] إجابة متوسطة لـ: {prompt[:30]}",
        confidence_score=confidence,
        tokens_used=150,
        tier_used=ModelTier.TIER_2_MEDIUM,
    )


def simulate_large_model_call(prompt: str) -> ModelResponse:
    return ModelResponse(
        text=f"[Tier3] إجابة شاملة وقوية لـ: {prompt[:30]}",
        confidence_score=0.98,  # النموذج الأقوى، ثقة عالية دائمًا تقريبًا
        tokens_used=300,
        tier_used=ModelTier.TIER_3_LARGE,
    )


# ───────────────────────── مثال تطبيقي ─────────────────────────
if __name__ == "__main__":
    router = ModelCascadeRouter(tiers=[
        TierConfig(ModelTier.TIER_1_SMALL, cost_per_1k_tokens_usd=0.0001,
                   confidence_threshold=0.8, call_fn=simulate_small_model_call),
        TierConfig(ModelTier.TIER_2_MEDIUM, cost_per_1k_tokens_usd=0.002,
                   confidence_threshold=0.75, call_fn=simulate_medium_model_call),
        TierConfig(ModelTier.TIER_3_LARGE, cost_per_1k_tokens_usd=0.03,
                   confidence_threshold=0.0, call_fn=simulate_large_model_call),  # آخر محطة، يقبل دائمًا
    ])

    test_prompts = [
        "ما هي ساعات العمل؟",                                    # بسيط → يُحل في Tier 1
        "كيف ألغي اشتراكي في الخطة السنوية؟",                      # متوسط → قد يحتاج Tier 2
        "حلّل لي استراتيجية تسعير معقدة جدًا لمنتج SaaS متعدد الطبقات مع مراعاة المنافسين",  # معقد → Tier 3
    ]

    for prompt in test_prompts:
        result = router.route(prompt)
        print(f"\nالطلب: {prompt[:50]}...")
        print(f"  مسار التصعيد: {[t.value for t in result.escalation_path]}")
        print(f"  التكلفة: ${result.total_cost_usd}")
        print(f"  الإجابة النهائية: {result.final_response.text}")

    print("\n" + router.report())
```

### 🟪 صندوق التعمّق: كيف نقيس "الثقة" (Confidence) فعليًا؟

السؤال العملي الملحّ: في المثال أعلاه استخدمنا ثقة مُحاكاة، لكن كيف نحسبها فعليًا من نموذج حقيقي؟ ثلاث تقنيات شائعة في الصناعة:

1. **Log Probability متوسطة:** استخدم `logprobs` التي تعيدها معظم APIs — متوسط احتمالية الـ Tokens المُولَّدة. احتمالية منخفضة تعني ترددًا من النموذج.
2. **Self-Consistency (راجع الفصل 33):** استدعِ نفس النموذج الصغير 3 مرات بـ `temperature` منخفضة، وإذا اتفقت الإجابات، الثقة عالية؛ إذا تضاربت، صعّد للـ Tier الأعلى.
3. **مصنّف ثقة مُدرَّب منفصل (Lightweight Confidence Classifier):** نموذج صغير جدًا مُدرَّب تحديدًا للتنبؤ "هل هذا السؤال ضمن قدرة Tier 1 أم لا؟" بناءً على بيانات تاريخية فعلية — هذا الأدق لكنه يتطلب استثمارًا هندسيًا إضافيًا.

---

## 4. مثال محلول End-to-End: نظام تكلفة متكامل في الإنتاج 🔧

لنجمع الحاسبة والـ Cascade في خدمة واحدة تراقب التكلفة الفعلية لحظيًا وتُقدّم تقريرًا تنفيذيًا جاهزًا.

```python
"""
cost_governance_service.py
خدمة حوكمة تكلفة متكاملة: توجيه Cascading + تتبع لحظي + تنبيهات تجاوز الميزانية
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_cascade_router import (
    ModelCascadeRouter, TierConfig, ModelTier,
    simulate_small_model_call, simulate_medium_model_call, simulate_large_model_call,
)


@dataclass
class BudgetTracker:
    """يُراقب الإنفاق التراكمي مقابل ميزانية شهرية محددة، ويُنذر عند الاقتراب من الحد"""
    monthly_budget_usd: float
    current_spend_usd: float = 0.0
    alert_threshold_pct: float = 0.8  # نبّه عند 80% من الميزانية

    def record_spend(self, amount: float) -> str | None:
        self.current_spend_usd += amount
        usage_pct = self.current_spend_usd / self.monthly_budget_usd

        if usage_pct >= 1.0:
            return "🔴 تجاوزت الميزانية الشهرية بالكامل!"
        elif usage_pct >= self.alert_threshold_pct:
            return f"🟡 تحذير: استُهلك {usage_pct:.0%} من الميزانية الشهرية"
        return None

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self.monthly_budget_usd - self.current_spend_usd)


class ChatRequest(BaseModel):
    prompt: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.router = ModelCascadeRouter(tiers=[
        TierConfig(ModelTier.TIER_1_SMALL, 0.0001, 0.8, simulate_small_model_call),
        TierConfig(ModelTier.TIER_2_MEDIUM, 0.002, 0.75, simulate_medium_model_call),
        TierConfig(ModelTier.TIER_3_LARGE, 0.03, 0.0, simulate_large_model_call),
    ])
    app.state.budget = BudgetTracker(monthly_budget_usd=5000.0)
    app.state.alerts_log: list[str] = []
    yield


app = FastAPI(title="LLM Cost Governance Service", lifespan=lifespan)


@app.post("/chat")
async def chat(req: ChatRequest) -> dict:
    budget: BudgetTracker = app.state.budget

    # 🚨 حارس صارم: ارفض الطلب تمامًا إذا تجاوزت الميزانية بالكامل
    if budget.remaining_budget <= 0:
        raise HTTPException(
            status_code=429,
            detail="تم تجاوز الميزانية الشهرية المحددة. يرجى مراجعة الفريق المالي.",
        )

    result = app.state.router.route(req.prompt)
    alert = budget.record_spend(result.total_cost_usd)

    if alert:
        app.state.alerts_log.append(f"{datetime.now(timezone.utc).isoformat()} | {alert}")
        print(f"[BUDGET ALERT] {alert}")

    return {
        "response": result.final_response.text,
        "cost_usd": result.total_cost_usd,
        "escalation_path": [t.value for t in result.escalation_path],
        "remaining_budget_usd": round(budget.remaining_budget, 2),
    }


@app.get("/cost-report")
async def cost_report() -> dict:
    """تقرير تنفيذي جاهز للعرض على الإدارة — إجابة مباشرة لسؤال 'أين يذهب المال؟'"""
    router: ModelCascadeRouter = app.state.router
    budget: BudgetTracker = app.state.budget

    total_requests = sum(router.stats.values())
    tier_breakdown = {
        tier.value: {
            "requests": count,
            "pct": round(count / total_requests * 100, 1) if total_requests else 0,
        }
        for tier, count in router.stats.items()
    }

    return {
        "budget_summary": {
            "monthly_budget_usd": budget.monthly_budget_usd,
            "spent_usd": round(budget.current_spend_usd, 2),
            "remaining_usd": round(budget.remaining_budget, 2),
            "usage_pct": round(budget.current_spend_usd / budget.monthly_budget_usd * 100, 1),
        },
        "tier_distribution": tier_breakdown,
        "estimated_cascade_savings_usd": round(router.total_cost_saved_estimate, 2),
        "recent_alerts": app.state.alerts_log[-5:],
    }
```

> 💡 **القيمة التنفيذية هنا:** نقطة النهاية `/cost-report` هذه تُجيب مباشرة على السؤال الذي بدأنا به الفصل: *"من يستطيع تفسير هذا الارتفاع؟"* الآن يمكنك أن تُجيب بثقة: "71% من طلباتنا تُحل بنموذج Tier 1 الرخيص، لكن 12% فقط تصل لـ Tier 3 الباهظ — وهذه الـ 12% تحديدًا هي سبب 60% من فاتورتنا. دعونا نحلل هذه الفئة تحديدًا."

---

## 5. نصائح وحيل من خبرة عملية 💡

- **لا تقرر Self-Hosting بناءً على التكلفة اللحظية فقط:** احسب دائمًا سيناريو "بعد 6-12 شهرًا" من النمو المتوقع — القرار الأمثل اليوم قد ينقلب خلال سنة.
- **فكّر بنموذج Hybrid بدل الاختيار الثنائي:** استضف محليًا النماذج الصغيرة عالية التكرار (Tier 1 في الـ Cascade)، واستخدم API فقط للحالات المعقدة النادرة (Tier 3). هذا غالبًا الخيار الأذكى عمليًا وليس "إما/أو".
- **راقب "تكلفة الفرصة البديلة" لوقت فريقك الهندسي:** ساعات مهندس تقضيها في صيانة بنية Self-Hosted لها تكلفة حقيقية (راتبه) يجب حسابها، وليس فقط تكلفة الأجهزة الظاهرة.
- **اختبر عتبات الثقة في الـ Cascade تجريبيًا وليس نظريًا:** عتبة 0.8 قد تبدو منطقية، لكن الاختبار الفعلي على بيانات حقيقية قد يكشف أنها تُصعّد طلبات بسيطة لا داعي لتصعيدها، أو العكس.
- **ضع سقفًا صارمًا (Hard Cap) للميزانية وليس تنبيهًا فقط:** تنبيه وحده يُقرأ متأخرًا أحيانًا؛ Rate Limiting تلقائي عند تجاوز حدود معينة يحميك من مفاجآت الفاتورة الشهرية.

---

## 6. أخطاء شائعة ومصائد ⚠️

| الخطأ | لماذا يحدث؟ | النتيجة الكارثية |
|---|---|---|
| **حساب تكلفة GPU بافتراض استخدام 100%** | تبسيط مريح للحسابات | تقدير متفائل جدًا لتكلفة Self-Hosting يُضلل القرار الاستراتيجي |
| **تجاهل تكلفة الفريق الهندسي في مقارنة Self-Hosting** | التركيز فقط على "فاتورة الأجهزة" | مقارنة غير عادلة تُفضّل Self-Hosting زورًا |
| **استخدام نفس النموذج القوي لكل أنواع الطلبات** | البساطة الهندسية، تجنّب التعقيد | فاتورة API متضخمة بلا داعٍ لمهام كان يمكن حلها برخص |
| **عتبات ثقة ثابتة لكل أنواع المهام** | نسخ نفس العتبة من مثال أو ورقة بحثية | تصعيد مفرط (تكلفة ضائعة) أو تصعيد ناقص (جودة متدنية) حسب طبيعة كل نوع مهمة |
| **عدم إعادة تقييم القرار الاستراتيجي دوريًا** | اعتبار القرار "نهائيًا" بعد اتخاذه مرة | أسعار API تتغيّر، أسعار GPU تتغيّر، حجم الطلبات ينمو — القرار الأمثل يتغيّر معها |
| **الخلط بين "تقليل التكلفة" و"تقليل الجودة"** | ضغط غير مدروس لخفض الفاتورة | توجيه طلبات معقدة فعليًا لنماذج صغيرة ضعيفة، مما يضر تجربة المستخدم جوهريًا |

---

## 7. جدول مقارنة: استراتيجيات تحسين التكلفة ⚖️

| الاستراتيجية | التوفير المحتمل | التعقيد الهندسي | الأنسب لـ |
|---|---|---|---|
| **Model Cascading/Routing** | 40-70% | متوسط | تطبيقات بتنوع كبير في تعقيد الطلبات |
| **Semantic Caching** (الفصل 61) | 20-40% | منخفض-متوسط | تطبيقات بأسئلة متكررة معنويًا (دعم فني، FAQ) |
| **Self-Hosting للنماذج الصغيرة فقط** | 30-60% | متوسط-عالٍ | حجم طلبات ثابت ومرتفع لمهام محددة |
| **Prompt Compression** | 10-30% | منخفض | طلبات بسياقات طويلة متكررة (System Prompts ضخمة) |
| **Batching/Continuous Batching** (الفصل 59-60) | 20-50% (على البنية الذاتية) | عالٍ | Self-Hosting بحجم طلبات مرتفع ومتزامن |
| **Quantization** (الفصل 59) | توفير ذاكرة/حوسبة لا تكلفة API مباشرة | متوسط | Self-Hosting فقط |

---

## 8. Checklist أفضل الممارسات ✅

- [ ] قرار Self-Hosting مقابل API مبني على حساب رقمي شامل (GPU + فريق + Overhead) وليس حدسًا
- [ ] معدل استخدام الأجهزة (Utilization Rate) الواقعي مُدرج في الحساب، وليس افتراض 100%
- [ ] نظام Model Cascading/Routing مُفعَّل لأي تطبيق بتنوع واضح في تعقيد الطلبات
- [ ] عتبات الثقة في الـ Cascade مُختبرة تجريبيًا على عينة حقيقية من بيانات التطبيق
- [ ] ميزانية شهرية محددة مع تنبيهات تصاعدية (80%, 95%) وسقف صارم اختياري عند 100%
- [ ] تقرير تكلفة تنفيذي (Cost Dashboard) يُعرض دوريًا يوضح توزيع الإنفاق عبر الـ Tiers/الميزات
- [ ] إعادة تقييم القرار الاستراتيجي كل 3-6 أشهر بناءً على تغيّر الحجم والأسعار
- [ ] مراعاة "تكلفة الفرصة البديلة" لوقت الفريق الهندسي في أي مقارنة Self-Hosting

---

## 9. أسئلة مقابلات شائعة 🎯

**س1: ما هو العامل الوحيد الأكثر تأثيرًا في قرار Self-Hosting مقابل API؟**
> **الإجابة النموذجية:** معدل استخدام الأجهزة (GPU Utilization Rate). حتى لو كانت تكلفة Self-Hosting للساعة أرخص رياضيًا من المعادل بالـ API، فإن أي وقت خمول (Idle Time) للـ GPU هو تكلفة ضائعة بالكامل تدفعها بغض النظر عن الاستخدام الفعلي. التطبيقات ذات الطلب المتذبذب (Bursty Traffic) غالبًا تجد API أرخص فعليًا رغم ارتفاع السعر الظاهري للوحدة، لأنك تدفع فقط مقابل ما تستخدمه فعلًا.

**س2: اشرح مفهوم Model Cascading وكيف يختلف عن مجرد "استخدام نموذج أرخص دائمًا"؟**
> **الإجابة النموذجية:** Model Cascading هو توجيه هرمي ديناميكي: نبدأ بأرخص نموذج قادر على المحاولة، ونُصعّد فقط عند عدم كفاية ثقته في الإجابة. هذا مختلف جوهريًا عن "استخدام نموذج أرخص دائمًا" (الذي يضحي بالجودة في الحالات المعقدة) أو "استخدام نموذج قوي دائمًا" (الذي يهدر المال في الحالات البسيطة). الـ Cascading يحقق **أفضل الاثنين**: توفير التكلفة في الأغلبية البسيطة، مع الحفاظ على الجودة في الأقلية المعقدة عبر التصعيد التلقائي.

**س3: كيف تقيس "ثقة" نموذج صغير في إجابته لتقرر التصعيد أم لا؟**
> **الإجابة النموذجية:** ثلاث طرق شائعة: (1) متوسط Log Probability للـ Tokens المُولَّدة من الـ API مباشرة، (2) اختبار Self-Consistency عبر استدعاء النموذج عدة مرات بدرجة حرارة منخفضة ومقارنة التطابق، (3) تدريب مصنّف ثقة خفيف منفصل متخصص في التنبؤ بصعوبة الطلب بناءً على بيانات تاريخية. الخيار الثالث الأدق لكنه يتطلب استثمارًا هندسيًا إضافيًا مقارنة بالأول الأسرع والأبسط.

**س4: ما هي أكبر تكلفة خفية غالبًا ما تُهمل عند حساب Self-Hosting؟**
> **الإجابة النموذجية:** تكلفة الفريق الهندسي اللازم للصيانة المستمرة (ترقيات، مراقبة، معالجة الأعطال، تحديث النماذج) — وليس فقط تكلفة الأجهزة الظاهرة في فاتورة السحابة. كثير من الشركات تحسب فقط تكلفة GPU/hour وتتجاهل أن الحاجة لمهندس LLMOps متخصص (جزئي أو كامل) هي تكلفة ثابتة شهرية كبيرة يجب إدراجها في أي مقارنة عادلة.

**س5: متى يكون الخيار الهجين (Hybrid) بين Self-Hosting وAPI هو الأفضل استراتيجيًا؟**
> **الإجابة النموذجية:** عندما يكون هناك تمايز واضح في أنماط الاستخدام: استضافة ذاتية لنماذج صغيرة عالية التكرار (مثل التصنيف الأولي، كشف النوايا البسيطة) حيث الحجم الكبير الثابت يبرر الاستثمار في البنية التحتية، مع الاعتماد على API للنماذج الكبيرة المستخدمة فقط في الحالات المعقدة النادرة نسبيًا، حيث لا يبرر الحجم المنخفض الاستثمار في أجهزة مخصصة لها. هذا النموذج الهجين يجمع بين كفاءة التكلفة للعمليات الضخمة المتكررة ومرونة API للحالات الاستثنائية.

---

## 10. تمرين عملي 🧪

**المهمة:** وسّع `ModelCascadeRouter` ليدعم **Routing حسب نوع المهمة (Task-Aware Routing)** بدلًا من الاعتماد فقط على الثقة اللاحقة:

1. أضف مصنّفًا أوليًا سريعًا وخفيفًا جدًا (Rule-based أو نموذج صغير جدًا) يُصنّف كل طلب وارد إلى فئة (مثال: `factual_qa`, `creative_writing`, `code_generation`, `complex_reasoning`) **قبل** الدخول للـ Cascade.
2. اربط كل فئة بـ Tier ابتدائي مختلف (مثلاً: `factual_qa` تبدأ دائمًا من Tier 1، بينما `complex_reasoning` تبدأ مباشرة من Tier 2 لتوفير وقت تصعيد غير ضروري).
3. قارن التكلفة الإجمالية والزمن الكلي بين النظام القديم (يبدأ الجميع من Tier 1) والنظام الجديد (Task-Aware) على مجموعة اختبار من 100 طلب متنوع من تصميمك.
4. (تحدٍّ إضافي) أضف آلية **تعلّم تكيّفي**: سجّل مسار كل طلب وفئته، وحدّث تلقائيًا "Tier البداية المُفضَّل" لكل فئة بناءً على معدل التصعيد التاريخي الفعلي لها (إذا كانت فئة معينة تُصعَّد دائمًا تقريبًا، ابدأها مباشرة من Tier أعلى مستقبلاً).

---

## 11. جسر للفصل التالي 🔗

بهذا الفصل، نكون قد أكملنا **الجزء 11: النشر والتشغيل (LLMOps)** بالكامل — من تحسين الاستدلال وخوادم التقديم، مرورًا بإدارة الإصدارات والنشر التدريجي، إلى المراقبة والأمان، وأخيرًا هندسة التكلفة. لديك الآن كل الأدوات اللازمة لتشغيل نظام LLM إنتاجي بمسؤولية هندسية ومالية كاملة.

لكن يبقى سؤال أكبر لم نُجبه بعد: **إلى أين يتجه هذا المجال بالكامل؟** كل ما تعلمناه مبني على جيل حالي من النماذج — لكن ماذا عن نماذج الاستدلال الجديدة مثل o1 وDeepSeek-R1 التي "تفكر" قبل أن تُجيب؟ وماذا عن السياق الطويل جدًا الذي يُغيّر قواعد اللعبة كليًا؟ ننتقل الآن إلى **الجزء 12: الاتجاهات الحديثة والبحث المستقبلي**، بدءًا من الفصل 65: **نماذج الاستدلال الحديثة وTest-Time Compute Scaling** — حيث سنكتشف كيف غيّرت هذه النماذج مفهومنا بالكامل لما يعنيه "التفكير" الاصطناعي.

---

## 12. مراجع للتعمّق 📚

- **Chen, L. et al. — "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance"** (arXiv:2305.05176) — الورقة التأسيسية لمفهوم LLM Cascading بالتفصيل الرياضي الكامل.
- **a16z — "The Economics of Large Language Models"** — تحليل صناعي شامل لمقارنة تكلفة Self-Hosting مقابل API عبر سيناريوهات حقيقية متعددة.
- **Databricks Engineering Blog — "LLM Inference Cost Optimization"** — دراسات حالة فعلية لشركات طبّقت استراتيجيات تحسين تكلفة مشابهة لما تناولناه.
- **Chen, M. et al. — "AutoMix: Automatically Mixing Language Models"** (arXiv:2310.12963) — تقنيات متقدمة إضافية في التوجيه الذكي متعدد النماذج باستخدام Self-Verification.

====================================================================================================================

---

- **تجربة Python:** [`chapter_64.py`](../../../book_code/examples/chapters/chapter_64.py)
- **دفتر تفاعلي:** [`chapter_64.ipynb`](../../../book_code/notebooks/chapters/chapter_64.ipynb)
