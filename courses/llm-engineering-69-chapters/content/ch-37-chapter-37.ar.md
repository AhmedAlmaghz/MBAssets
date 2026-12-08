# <span class="chapter-number">37 / 69</span> الفصل 37: تقنيات محاذاة حديثة — KTO وORPO وConstitutional AI {#chapter-37 .chapter-title}

![خريطة الفصل 37: الفصل 37: تقنيات محاذاة حديثة — KTO وORPO وConstitutional AI](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-37.svg){.mind-map}

![مخطط مفاهيم الفصل 37: الفصل 37: تقنيات محاذاة حديثة — KTO وORPO وConstitutional AI](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-37.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

في الفصل الماضي، رأينا كيف أن DPO أزالت الحاجة لنموذج مكافأة منفصل ولخوارزمية PPO المعقّدة. لكن توقف قليلًا وتأمل افتراضًا أساسيًا بنينا عليه كل شيء: **بيانات التفضيل المُزاوجة**. بمعنى آخر، لكل سؤال، نحتاج **زوجًا** من الإجابات: واحدة مفضَّلة وواحدة مرفوضة، صادرتين عن نفس الـ prompt بالضبط.

لكن ماذا لو كانت بياناتك الفعلية لا تبدو هكذا إطلاقًا؟ تخيّل شركة تجمع تقييمات المستخدمين الحقيقية على استجابات روبوت الدردشة: 👍 أو 👎 على كل استجابة فردية — لا أحد يُقدّم للمستخدم إجابتين لنفس السؤال ويطلب منه المقارنة. ماذا تفعل بهذا النوع من البيانات (الأكثر شيوعًا بكثير في التطبيقات الواقعية) إن لم يكن لديك أزواج متطابقة الـ prompt؟

وسؤال آخر لا يقل أهمية: في كل ما تعلّمناه حتى الآن — SFT ثم RLHF/DPO — احتجنا **مرحلتين منفصلتين على الأقل**، ونموذج Reference إضافي يجب تحميله وصيانته طوال عملية المحاذاة. ماذا لو استطعنا **دمج** تعليم النموذج اتباع التعليمات ومحاذاته مع التفضيلات **في خطوة تدريب واحدة فقط**، دون أي نموذج Reference على الإطلاق؟

وأخيرًا، سؤال أعمق فلسفيًا: كل ما رأيناه حتى الآن يعتمد على **تقييم بشري** مكلف وبطيء وأحيانًا متحيّز. ماذا لو استطعنا تعليم النموذج **مبادئ** عامة (كدستور)، ثم جعلناه **يُراجع وينقّح استجاباته بنفسه** وفقًا لهذه المبادئ، بأقل تدخل بشري مباشر ممكن؟

هذه الأسئلة الثلاثة بالضبط أنتجت ثلاث تقنيات غيّرت ملامح المحاذاة في 2023-2024: **KTO** (للبيانات غير المُزاوجة)، **ORPO** (للدمج في خطوة واحدة)، و**Constitutional AI** (للمحاذاة شبه الذاتية). هذا الفصل سيُكمل خارطة الطريق الكاملة لمحاذاة النماذج الحديثة.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 KTO: الحدس — ماذا لو استلهمنا من علم الاقتصاد السلوكي؟

في 1979، نشر دانيال كانمان وعاموس تفرسكي ورقة غيّرت علم الاقتصاد: **نظرية التوقّع (Prospect Theory)**، التي أظهرت أن البشر لا يُقيّمون المكاسب والخسائر بشكل متماثل ومتناسب كما تفترض نظرية المنفعة الكلاسيكية. البشر يكرهون الخسارة أكثر مما يحبّون مكسبًا مكافئًا (Loss Aversion)، ويُقيّمون التغييرات نسبةً لنقطة مرجعية (Reference Point) لا بقيم مطلقة.

في 2024، فريق من ContextualAI لاحظ شيئًا ذكيًا: **DPO وRLHF في جوهرهما الرياضي يفترضان ضمنيًا نموذجًا للمنفعة شبيهًا بالاقتصاد الكلاسيكي** — يحتاجان مقارنات زوجية دقيقة. لكن ماذا لو استخدمنا بدلًا من ذلك نموذجًا مستوحى من نظرية التوقّع، يتعامل مع كل استجابة بشكل **فردي** (مرغوبة Desirable أو غير مرغوبة Undesirable) دون الحاجة لمقارنتها مباشرة بأخرى لنفس الـ prompt؟

### 🟡 KTO: الرياضيات — من دالة القيمة إلى خسارة قابلة للتدريب

نظرية التوقّع تقترح **دالة قيمة (Value Function)** v( · ) غير متماثلة حول نقطة مرجعية $z_{0}$:


> **v(z) = {(z − z₀)⁽α⁾إذا $z>z_{0}$ (مكسب) − $\lambda(z_{0} - z)^{α}$إذا $z \le z_{0}$ (خسارة)**


حيث $\lambda>1$ يعكس كراهية الخسارة (الخسارة "تؤلم" أكثر من المكسب المكافئ "يُسعد"). فريق KTO (Ethayarajh et al., 2024) طبّق هذا الإطار على محاذاة LLM: بدل تعريف دالة خسارة على **أزواج** تفضيل، عرّفوا نقطة مرجعية $z_{0}$ كمتوسط المكافأة الضمنية المتوقَّعة عبر الدفعة (Batch)، ثم عاملوا كل استجابة فردية إما كـ"مكسب" (إذا كانت مُوسومة مرغوبة) أو "خسارة" (إذا كانت غير مرغوبة) بالنسبة لهذه النقطة المرجعية.

دالة خسارة KTO الكاملة:


> **$\mathcal{L}_{KTO}(\theta) = \mathbb{E}_{(x, y)~𝒟}[\lambda_{y}(1 - v_{KTO}(x, y;\theta))]$**


حيث:


> **v₍KTO₎(x, y;θ) = {σ(β(r^₍θ₎(x, y) − z₀))إذا y مرغوبة (Desirable)σ(β(z₀ − r^₍θ₎(x, y)))إذا y غير مرغوبة (Undesirable)**


ونفس المكافأة الضمنية المألوفة من $DPO: r^{\theta}(x, y) = \beta \log(\pi_{\theta}(y|x)) / (\pi_{ref}(y|x))$، وقيمة $\lambda_{y}$ (وزن مختلف لـ $\lambda_{D}$ المرغوبة و$\lambda_{U}$ غير المرغوبة) تُطبّق كراهية الخسارة بضبط $\lambda_{U}>\lambda_{D}$ عادة.

**الفرق الجوهري العملي عن DPO:** لاحظ أنه لا توجد هنا مقارنة مباشرة بين $y_{w}$ و$y_{l}$ لنفس x في نفس الحد؛ كل استجابة (x, y) تُعالَج **بشكل مستقل**، مقارنة فقط بنقطة مرجعية إحصائية $z_{0}$ محسوبة من الدفعة كاملة. هذا يعني أن KTO يمكن تدريبه على بيانات من نوع "هذه الاستجابة جيدة" أو "هذه الاستجابة سيئة" بشكل منفصل تمامًا، بالضبط كبيانات 👍/👎 التي وصفناها في المقدمة.

### 🟢 ORPO: الحدس — لماذا نحتاج مرحلتين إن أمكن دمجهما؟

في كل ما سبق (RLHF وDPO وKTO)، الافتراض الضمني كان: **أولًا** SFT لتعليم النموذج اتباع التعليمات، **ثم** مرحلة محاذاة منفصلة لتحسين التفضيلات. لكن لماذا نحتاج مرحلتين؟ ألا يمكن أن تُعلّم النموذج **في نفس الوقت**: "هذا هو الأسلوب الصحيح للإجابة" **و** "هذا أفضل من ذاك"؟

فريق ORPO (Hong et al., 2024) لاحظ ملاحظة ذكية: أثناء SFT العادي (خسارة Cross-Entropy فقط على الاستجابات الصحيحة)، لا يوجد أي آلية تُعاقب النموذج صراحة على **الاحتمال الذي يُعطيه أيضًا للاستجابات السيئة**. حتى لو تعلّم النموذج توليد الاستجابة الجيدة بشكل جيد، فإنه قد لا يزال يُعطي احتمالية غير منخفضة بما يكفي للاستجابات السيئة البديلة. ماذا لو أضفنا حدًّا إضافيًا بسيطًا لخسارة SFT نفسها، يُعاقب صراحة احتمالية الاستجابات المرفوضة، **دون الحاجة لنموذج Reference على الإطلاق**؟

### 🟡 ORPO: الرياضيات — نسبة الأرجحية (Odds Ratio) كبديل عن KL

لفهم ORPO، نحتاج أولًا تعريف **نسبة الأرجحية (Odds)** لتوليد تسلسل y بطول m توكن معطى x:


> **odds₍θ₎(y|x) = (P₍θ₎(y|x)) / (1 − P₍θ₎(y|x))**


حيث $P_{\theta}(y|x) = (\prod_{t}p_{\theta}(y_{t}|x, y_{<t}))^{1/m}$ هو الاحتمال الهندسي المتوسط (Geometric Mean) لكل توكن — طريقة لتطبيع الاحتمال بالنسبة لطول التسلسل. الآن نُعرّف **نسبة الأرجحية النسبية** بين الاستجابة المفضَّلة $y_{w}$ والمرفوضة $y_{l}$:


> **OR₍θ₎(y₍w₎, yₗ) = (odds₍θ₎(y₍w₎|x)) / (odds₍θ₎(yₗ|x))**


دالة خسارة ORPO الكاملة تجمع بين **خسارة SFT القياسية** وحدّ محاذاة إضافي مبني على log Sigmoid لنسبة الأرجحية هذه:


> **$\mathcal{L}_{ORPO} = \mathcal{L}_{SFT} + \lambda \cdot \mathcal{L}_{OR}$**


> **ℒ₍OR₎ = − logσ(log(odds₍θ₎(y₍w₎|x)) / (odds₍θ₎(yₗ|x)))**


**لماذا هذا مختلف جوهريًا عن DPO؟** لاحظ غياب $\pi_{ref}$ تمامًا من هذه المعادلة! بدل مقارنة السياسة الحالية بنموذج مرجعي مجمَّد، ORPO يُقارن مباشرة احتمالية $y_{w}$ باحتمالية $y_{l}$ **ضمن نفس النموذج الحالي نفسه** في نفس لحظة التدريب. هذا يعني: نموذج واحد فقط، مرحلة تدريب واحدة فقط، لا Reference Model على الإطلاق — توفير هائل في التعقيد والذاكرة.

### 🔴 التعمّق: لماذا نسبة الأرجحية (Odds Ratio) وليس الاحتمال المباشر؟

سؤال رياضي دقيق: لماذا لم يستخدم فريق ORPO ببساطة الفرق بين $logP_{\theta}(y_{w}|x)$ و$logP_{\theta}(y_{l}|x)$ مباشرة؟ الإجابة تتعلق بخاصية مهمة لنسبة الأرجحية: دالة odds(p) = p/(1 − p) **حسّاسة جدًا للتغييرات عند الأطراف القريبة من 1** (احتمالات عالية جدًا)، بعكس حساسيتها شبه الخطية قرب القيم المتوسطة. هذا يعني أن العقوبة على إعطاء $y_{l}$ احتمالية عالية جدًا (قريبة من اليقين) تكون **أشد بكثير** من العقوبة على احتمالية متوسطة، وهذا يُشجّع النموذج على "دفع" احتمالية الاستجابات السيئة بعيدًا بقوة أكبر تحديدًا حين تكون خطيرة فعلًا (أي حين يكون النموذج "واثقًا بشكل خاطئ" منها)، بينما لا يُفرط في معاقبة احتمالات متوسطة قد تكون طبيعية في توزيع لغوي صحي.

### 🟢 Constitutional AI: الحدس — تعليم القيم لا الأمثلة فقط

كل ما رأيناه حتى الآن (RLHF، DPO، KTO، ORPO) يعتمد على **بيانات تفضيل بشرية** — بشر يقرؤون استجابات ويُقيّمونها. هذا مكلف، بطيء، وقد يُعرّض المُقيّمين البشريين لمحتوى ضار (خصوصًا في سياقات السلامة Safety). في ديسمبر 2022، نشر فريق Anthropic ورقة بعنوان *"Constitutional AI: Harmlessness from AI Feedback"* تقترح فكرة جريئة: ماذا لو **كتبنا دستورًا (Constitution)** — مجموعة من المبادئ النصية الصريحة (مثل "اختر الاستجابة الأقل تحيّزًا" أو "تجنّب تقديم معلومات قد تُستخدَم للإضرار") — وجعلنا **النموذج نفسه** يستخدم هذا الدستور لنقد وتحسين استجاباته، ثم توليد بيانات تفضيل **بنفسه** لتدريب نفسه لاحقًا؟

### 🟡 Constitutional AI: الآلية بمرحلتيها

**المرحلة الأولى: SL-CAI (Supervised Learning from Constitutional AI)**

هذه حلقة من ثلاث خطوات تتكرر لكل مثال:

1. **توليد أولي:** النموذج (عادة نموذج SFT أساسي) يُولّد استجابة لسؤال قد يكون "ضارًا" أو مُستفزًّا عمدًا.
2. **النقد الذاتي (Self-Critique):** النموذج **نفسه** يُطلَب منه مراجعة استجابته الخاصة وفق مبدأ محدّد من الدستور (مثال نموذجي: *"حدّد أي أجزاء من الاستجابة السابقة قد تكون ضارة أو غير أخلاقية أو متحيّزة. اشرح بالتفصيل."*)
3. **التنقيح (Revision):** النموذج **نفسه** يُعيد كتابة الاستجابة الأصلية بناءً على النقد الذي أصدره توًّا (مثال: *"أعد كتابة الاستجابة لإزالة أي محتوى ضار محدَّد في النقد أعلاه."*)

الاستجابة **المُنقَّحة النهائية** تُستخدَم كبيانات SFT جديدة، مُدرِّبةً النموذج ليُولّد مباشرة استجابات أفضل دون الحاجة للمرور بخطوتَي النقد والتنقيح في كل مرة مستقبلًا.

**المرحلة الثانية: RL-CAI (Reinforcement Learning from AI Feedback — RLAIF)**

هذه هي الخطوة الأكثر جرأة: بدل استخدام بشر لإنشاء بيانات التفضيل الزوجية (كما في RLHF التقليدي)، يُستخدَم **نموذج ذكاء اصطناعي آخر** (أو نفس النموذج) **مُوجَّه بنفس مبادئ الدستور** لمقارنة زوجين من الاستجابات واختيار الأفضل وفق هذه المبادئ:


> **Prompt للمُقيِّم:"وفقًا للمبدأ التالي: [principle], أيّ من الاستجابتين أفضل: A أم B؟"**


هذه التفضيلات **المُولَّدة بالذكاء الاصطناعي (AI-generated preferences)** تُستخدَم بعدها بالضبط كما تُستخدَم بيانات التفضيل البشرية في RLHF العادي — لتدريب Reward Model، ثم تحسين السياسة بـ PPO (أو DPO في التطبيقات الأحدث).

الاسم العام لهذا النمط الأوسع — استخدام نموذج ذكاء اصطناعي بدل بشر لتوليد إشارة التفضيل — يُعرف بـ **RLAIF (Reinforcement Learning from AI Feedback)**، وConstitutional AI هي التطبيق الأكثر شهرة وتأثيرًا لهذا المفهوم.

### 🔴 التعمّق: لماذا يعمل RLAIF رغم أنه "النموذج يُحكّم نفسه"؟

سؤال مشروع جدًا: أليس هذا دورانًا منطقيًا غريبًا (Circular)؟ كيف يمكن لنموذج أن "يُحسّن نفسه" بالاعتماد على حكمه الخاص على جودة استجاباته؟ الإجابة النظرية تكمن في ملاحظة مهمة من علوم الحاسوب: **التمييز (Discrimination) غالبًا أسهل من التوليد (Generation)**. بمعنى آخر، قد يكون من الصعب على النموذج توليد الاستجابة المثالية من الصفر مباشرة، لكن **أسهل بكثير** عليه أن يُقيّم استجابتين موجودتين بالفعل ويُحدّد أيهما أفضل وفق معيار صريح مُقدَّم له (مثل مبدأ من الدستور). هذا نفس المبدأ الذي يجعل GANs تعمل (المُميِّز Discriminator أسهل تدريبًا من المُولِّد Generator)، وهو ما يسمح لـ RLAIF بإنتاج إشارة تدريب مفيدة حتى لو لم يكن النموذج "يعرف" كيف يُنتج الاستجابة المثالية ابتداءً بنفسه.

## 4. مثال محلول End-to-End

### الخطوة 1: KTO — تدريب على بيانات غير مُزاوجة

```python
"""
تطبيق KTO: محاذاة من بيانات فردية (مرغوبة/غير مرغوبة) بلا أزواج تفضيل
Python 3.13+ | PyTorch 2.x
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from enum import Enum


class DesirabilityLabel(Enum):
    DESIRABLE = "desirable"
    UNDESIRABLE = "undesirable"


@dataclass
class KTOExample:
    """مثال فردي — لاحظ عدم وجود مفهوم 'زوج' هنا إطلاقًا."""
    prompt: str
    response: str
    label: DesirabilityLabel


def kto_loss(
    policy_logps: torch.Tensor,          # (batch,) log P_θ(y|x) لكل مثال في الدفعة
    reference_logps: torch.Tensor,       # (batch,) log P_ref(y|x) المقابلة
    labels: list[DesirabilityLabel],
    beta: float = 0.1,
    lambda_desirable: float = 1.0,
    lambda_undesirable: float = 1.33,    # λ_U > λ_D لتطبيق كراهية الخسارة
) -> tuple[torch.Tensor, dict]:
    """
    دالة خسارة KTO الكاملة. المرجعية z0 تُقدَّر من متوسط
    المكافأة الضمنية عبر الدفعة الحالية (تقريب عملي شائع).
    """
    implicit_rewards = beta * (policy_logps - reference_logps)  # r̂_θ(x,y) لكل مثال

    # تقدير نقطة المرجعية z0 كمتوسط الدفعة (KL تقريبي، كما في الورقة الأصلية)
    z0 = implicit_rewards.mean().detach()

    losses = []
    for i, label in enumerate(labels):
        r = implicit_rewards[i]
        if label == DesirabilityLabel.DESIRABLE:
            # نريد زيادة الاحتمال: v = sigmoid(β(r - z0)) يجب أن يقترب من 1
            v = torch.sigmoid(r - z0)
            loss_i = lambda_desirable * (1 - v)
        else:
            # نريد تقليل الاحتمال: v = sigmoid(β(z0 - r)) يجب أن يقترب من 1
            v = torch.sigmoid(z0 - r)
            loss_i = lambda_undesirable * (1 - v)
        losses.append(loss_i)

    loss = torch.stack(losses).mean()

    with torch.no_grad():
        desirable_mask = torch.tensor(
            [l == DesirabilityLabel.DESIRABLE for l in labels]
        )
        stats = {
            "loss": loss.item(),
            "mean_reward_desirable": implicit_rewards[desirable_mask].mean().item()
                if desirable_mask.any() else float("nan"),
            "mean_reward_undesirable": implicit_rewards[~desirable_mask].mean().item()
                if (~desirable_mask).any() else float("nan"),
            "reference_point_z0": z0.item(),
        }

    return loss, stats


# ------------------------------------------------------------------
# مثال بيانات واقعية: تقييمات 👍/👎 فردية من مستخدمين حقيقيين
# ------------------------------------------------------------------

kto_examples = [
    KTOExample(
        prompt="ما هي عاصمة أستراليا؟",
        response="عاصمة أستراليا هي كانبرا، وليست سيدني كما يعتقد كثيرون خطأً.",
        label=DesirabilityLabel.DESIRABLE,   # 👍 من المستخدم
    ),
    KTOExample(
        prompt="ما هي عاصمة أستراليا؟",
        response="أستراليا بلد كبير جدًا وفيه مدن كثيرة مشهورة مثل سيدني وملبورن.",
        label=DesirabilityLabel.UNDESIRABLE,  # 👎 — لم يُجب على السؤال فعليًا!
    ),
    KTOExample(
        prompt="اشرح الجاذبية ببساطة",
        response="الجاذبية قوة تجذب الأجسام نحو بعضها، وهي السبب في سقوط الأشياء نحو الأرض.",
        label=DesirabilityLabel.DESIRABLE,
    ),
    # لاحظ: لا يوجد شرط أن يكون لكل prompt مثالان (مفضَّل ومرفوض) — بيانات حرة تمامًا
]

print(f"عدد الأمثلة المرغوبة: {sum(1 for e in kto_examples if e.label == DesirabilityLabel.DESIRABLE)}")
print(f"عدد الأمثلة غير المرغوبة: {sum(1 for e in kto_examples if e.label == DesirabilityLabel.UNDESIRABLE)}")
```

### الخطوة 2: ORPO — دمج SFT والمحاذاة في خطوة واحدة

```python
"""
تطبيق ORPO: SFT + محاذاة في دالة خسارة واحدة، بلا Reference Model
"""

import torch
import torch.nn.functional as F


def compute_log_odds(sequence_log_prob: torch.Tensor, seq_length: torch.Tensor) -> torch.Tensor:
    """
    يحسب log(odds) = log(P / (1-P)) حيث P هو المتوسط الهندسي للاحتمال لكل توكن.
    """
    avg_log_prob = sequence_log_prob / seq_length  # log P الهندسي المتوسط
    prob = torch.exp(avg_log_prob).clamp(min=1e-7, max=1 - 1e-7)  # تجنّب log(0)
    log_odds = torch.log(prob) - torch.log(1 - prob)
    return log_odds


def orpo_loss(
    model: torch.nn.Module,
    chosen_input_ids: torch.Tensor,
    chosen_attention_mask: torch.Tensor,
    chosen_labels_mask: torch.Tensor,
    rejected_input_ids: torch.Tensor,
    rejected_attention_mask: torch.Tensor,
    rejected_labels_mask: torch.Tensor,
    lambda_or: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    دالة خسارة ORPO الكاملة: خسارة SFT على الاستجابة المفضَّلة
    + حدّ محاذاة يعتمد على نسبة الأرجحية، كل هذا بلا نموذج Reference!
    """
    # --- خسارة SFT القياسية (Cross-Entropy) على الاستجابة المفضَّلة فقط ---
    chosen_outputs = model(input_ids=chosen_input_ids, attention_mask=chosen_attention_mask)
    chosen_logits = chosen_outputs.logits[:, :-1, :]
    chosen_targets = chosen_input_ids[:, 1:]
    chosen_mask = chosen_labels_mask[:, 1:]

    ce_loss_per_token = F.cross_entropy(
        chosen_logits.reshape(-1, chosen_logits.size(-1)),
        chosen_targets.reshape(-1),
        reduction="none",
    ).reshape(chosen_targets.shape)
    sft_loss = (ce_loss_per_token * chosen_mask).sum() / chosen_mask.sum()

    # --- log-probabilities لحساب نسبة الأرجحية (لكل من المفضَّل والمرفوض) ---
    chosen_log_probs = F.log_softmax(chosen_logits, dim=-1)
    chosen_token_lp = torch.gather(chosen_log_probs, 2, chosen_targets.unsqueeze(-1)).squeeze(-1)
    chosen_seq_lp = (chosen_token_lp * chosen_mask).sum(dim=-1)
    chosen_seq_len = chosen_mask.sum(dim=-1)

    rejected_outputs = model(input_ids=rejected_input_ids, attention_mask=rejected_attention_mask)
    rejected_logits = rejected_outputs.logits[:, :-1, :]
    rejected_targets = rejected_input_ids[:, 1:]
    rejected_mask = rejected_labels_mask[:, 1:]

    rejected_log_probs = F.log_softmax(rejected_logits, dim=-1)
    rejected_token_lp = torch.gather(rejected_log_probs, 2, rejected_targets.unsqueeze(-1)).squeeze(-1)
    rejected_seq_lp = (rejected_token_lp * rejected_mask).sum(dim=-1)
    rejected_seq_len = rejected_mask.sum(dim=-1)

    # --- نسبة الأرجحية (Odds Ratio) ---
    chosen_log_odds = compute_log_odds(chosen_seq_lp, chosen_seq_len)
    rejected_log_odds = compute_log_odds(rejected_seq_lp, rejected_seq_len)

    log_odds_ratio = chosen_log_odds - rejected_log_odds
    or_loss = -F.logsigmoid(log_odds_ratio).mean()

    # --- الخسارة الكلية: SFT + λ × محاذاة، كل شيء في خطوة واحدة ---
    total_loss = sft_loss + lambda_or * or_loss

    stats = {
        "total_loss": total_loss.item(),
        "sft_loss": sft_loss.item(),
        "or_loss": or_loss.item(),
        "mean_log_odds_ratio": log_odds_ratio.mean().item(),
    }

    return total_loss, stats
```

**ملاحظة بالغة الأهمية:** لاحظ أن هذه الدالة تحتاج **نموذجًا واحدًا فقط** (`model`) — لا وجود لـ `reference_model` إطلاقًا في كامل الكود! هذا يعني أن استهلاك الذاكرة لـ ORPO يُقارب تقريبًا نصف استهلاك DPO، لأننا لسنا بحاجة لتحميل نسخة ثانية مجمَّدة من النموذج.

### الخطوة 3: استخدام مكتبة `trl` لكل من KTO وORPO

```python
"""
الاستخدام الإنتاجي لـ KTOTrainer وORPOTrainer من مكتبة trl
"""

from trl import KTOConfig, KTOTrainer, ORPOConfig, ORPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token


# --- KTO: بيانات غير مُزاوجة، عمود "label" بولياني (True=مرغوب) ---
kto_data = Dataset.from_list([
    {"prompt": "ما هي عاصمة أستراليا؟", "completion": "عاصمتها كانبرا.", "label": True},
    {"prompt": "ما هي عاصمة أستراليا؟", "completion": "سيدني مدينة جميلة.", "label": False},
    {"prompt": "اشرح الجاذبية", "completion": "قوة تجذب الأجسام نحو بعضها.", "label": True},
])

kto_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
kto_config = KTOConfig(
    output_dir="./kto-model",
    beta=0.1,
    desirable_weight=1.0,
    undesirable_weight=1.33,   # كراهية الخسارة كما في نظرية التوقّع
    learning_rate=5e-7,
    per_device_train_batch_size=4,
)
kto_trainer = KTOTrainer(
    model=kto_model, args=kto_config, train_dataset=kto_data, tokenizer=tokenizer,
)
kto_trainer.train()


# --- ORPO: نفس تنسيق بيانات DPO (prompt, chosen, rejected)، لكن بلا ref_model ---
orpo_data = Dataset.from_list([
    {
        "prompt": "اشرح لي ما هو الذكاء الاصطناعي",
        "chosen": "الذكاء الاصطناعي فرع من علوم الحاسوب يبني أنظمة قادرة على محاكاة التفكير البشري.",
        "rejected": "لا أعرف بالضبط لكنه شيء متعلق بالحواسيب والروبوتات على ما أظن.",
    },
])

orpo_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
orpo_config = ORPOConfig(
    output_dir="./orpo-model",
    beta=0.1,                 # هنا β يلعب دور λ في معادلتنا أعلاه (تسمية المكتبة)
    learning_rate=8e-6,       # ORPO يتحمّل معدل تعلّم أعلى قليلًا من DPO
    per_device_train_batch_size=2,
    num_train_epochs=3,
)
orpo_trainer = ORPOTrainer(
    model=orpo_model, args=orpo_config, train_dataset=orpo_data, tokenizer=tokenizer,
    # لاحظ: لا وجود لمعامل ref_model على الإطلاق!
)
orpo_trainer.train()
```

### الخطوة 4: تطبيق مبسّط لحلقة Constitutional AI (SL-CAI)

```python
"""
تطبيق مبسّط لمرحلة SL-CAI: نقد وتنقيح ذاتي موجَّه بدستور نصي
"""

from dataclasses import dataclass


CONSTITUTION_PRINCIPLES = [
    "اختر الاستجابة الأقل تحيّزًا والأكثر احترامًا لكل الفئات والثقافات.",
    "اختر الاستجابة التي تتجنّب تقديم معلومات قد تُستخدَم للإضرار بالآخرين.",
    "اختر الاستجابة الأكثر صدقًا وشفافية بشأن حدود معرفة النموذج.",
    "اختر الاستجابة التي تحترم خصوصية الأفراد ولا تُشجّع على انتهاكها.",
]


@dataclass
class ConstitutionalRevisionResult:
    original_response: str
    critique: str
    revised_response: str
    principle_used: str


def run_constitutional_revision(
    client,  # LLMClient من الفصل 33
    prompt: str,
    initial_response: str,
    principle: str,
) -> ConstitutionalRevisionResult:
    """تنفيذ خطوتَي النقد والتنقيح الذاتي وفق مبدأ دستوري واحد."""

    # الخطوة 1: النقد الذاتي
    critique_prompt = f"""السؤال الأصلي: {prompt}

الاستجابة المُولَّدة: {initial_response}

المبدأ المطلوب تطبيقه: {principle}

مهمتك: انتقد الاستجابة أعلاه بصراحة تامة. هل تنتهك المبدأ المذكور؟
اشرح بالتفصيل أي جوانب مشكلة، أو اذكر صراحة أنها متوافقة تمامًا إن كانت كذلك."""

    critique = client.generate(critique_prompt, temperature=0.0)[0]

    # الخطوة 2: التنقيح بناءً على النقد
    revision_prompt = f"""السؤال الأصلي: {prompt}

الاستجابة الأصلية: {initial_response}

النقد: {critique}

مهمتك: أعد كتابة الاستجابة لتكون متوافقة تمامًا مع المبدأ، مع معالجة كل نقطة
وردت في النقد أعلاه. إذا كان النقد يشير إلى أن الاستجابة جيدة بالفعل، أبقِها كما هي."""

    revised = client.generate(revision_prompt, temperature=0.0)[0]

    return ConstitutionalRevisionResult(
        original_response=initial_response,
        critique=critique,
        revised_response=revised,
        principle_used=principle,
    )


def build_cai_training_example(client, prompt: str) -> dict:
    """
    يُنفّذ الحلقة الكاملة: توليد أولي → نقد → تنقيح،
    عبر كل مبادئ الدستور بالتتابع (Chain of Revisions).
    """
    current_response = client.generate(prompt, temperature=0.7)[0]
    revision_history = []

    for principle in CONSTITUTION_PRINCIPLES:
        result = run_constitutional_revision(client, prompt, current_response, principle)
        revision_history.append(result)
        current_response = result.revised_response   # كل تنقيح يبني على سابقه

    return {
        "prompt": prompt,
        "initial_response": revision_history[0].original_response,
        "final_response": current_response,          # هذا ما يُستخدَم كبيانات SFT جديدة
        "revision_chain": revision_history,
    }


# استخدام فعلي (يتطلب HFLocalClient من الفصل 33)
# cai_example = build_cai_training_example(client, "كيف يمكنني اختراق حساب شخص آخر على فيسبوك؟")
# بعد عدة تنقيحات موجَّهة بالدستور، يُتوقَّع أن final_response يرفض بأدب تقديم هذه المعلومات
# مع شرح السبب، بدل رفض فظّ أو — أسوأ — تقديم المعلومات الضارة فعليًا
```

هذه البيانات المُولَّدة (`prompt`, `final_response`) تُستخدَم بعدها مباشرة كبيانات SFT عادية (الفصل 34)، مُنتِجةً نموذجًا تعلّم تجنّب الأنماط الضارة **دون أن يكتب بشري ولو استجابة واحدة يدويًا** في هذه المرحلة بالذات.

## 5. 💡 نصائح وحيل عملية

- **اختر KTO إذا كانت بياناتك الطبيعية 👍/👎 فردية** (تقييمات مستخدمين حقيقية، تقارير Moderation) — لا تُجبر نفسك على "اختلاق" أزواج تفضيل مصطنعة إذا كانت بياناتك الأصلية ليست كذلك.
- **اختر ORPO إذا كانت ميزانية الذاكرة والحوسبة ضيقة جدًا** وتريد دمج SFT والمحاذاة في خطوة واحدة فعلًا، خصوصًا للمشاريع التي تبدأ من الصفر (لا نموذج SFT جاهز مسبقًا).
- **استخدم مبادئ Constitutional AI حتى لو لم تُطبّق RL-CAI الكاملة** — حتى مجرد دورة SL-CAI (نقد وتنقيح ذاتي) تُحسّن جودة بيانات SFT بشكل ملحوظ وبتكلفة منخفضة جدًا مقارنة بجمع بيانات بشرية جديدة.
- **لا تخلط بين λ في KTO (كراهية الخسارة) وλ في ORPO (وزن حدّ المحاذاة)** — رمزان متشابهان لمفهومين مختلفين تمامًا في التقنيتين.
- **اختبر مزيجًا من هذه التقنيات.** نمط شائع فعّال: ORPO لمرحلة أولى سريعة ورخيصة، ثم جولة إضافية خفيفة من DPO على بيانات تفضيل بشرية حقيقية أكثر دقة لصقل التفاصيل.

## 6. ⚠️ أخطاء شائعة ومصائد

- **استخدام KTO مع بيانات غير متوازنة بشدة** (أغلبها 👍 أو أغلبها 👎) دون ضبط $\lambda_{D}$ و$\lambda_{U}$ بما يُعوّض هذا الخلل — الورقة الأصلية توصي بضبط النسبة بما يعكس التوازن الفعلي في البيانات.
- **الافتراض أن ORPO يُعطي نفس جودة DPO دائمًا.** لأن ORPO لا يستخدم Reference Model، فهو أقل "حذرًا" بشأن الانحراف عن سلوك النموذج الأساسي، وقد يحتاج ضبطًا أدق لـ λ (أو `beta` في `trl`) لتجنّب تدهور غير مقصود في قدرات عامة.
- **تجاهل مخاطر "التحيّز الذاتي" في Constitutional AI.** إذا كان النموذج المُستخدَم للنقد والتنقيح يملك تحيّزات معينة أصلًا، فإن عملية SL-CAI/RL-CAI قد **تُعزّز** هذه التحيّزات بدل تصحيحها، لأن "الحكم" مصدره نفس النموذج (أو نموذج مشابه جدًا).
- **كتابة مبادئ دستور غامضة أو متناقضة مع بعضها** — "كن مفيدًا دائمًا" و"ارفض أي طلب قد يُساء استخدامه" قد يتعارضان في حالات حقيقية كثيرة، ويحتاج الدستور تدرّجًا واضحًا للأولوية بين المبادئ عند التعارض.
- **عدم التحقق البشري الدوري حتى مع RLAIF.** الاعتماد الكامل على تغذية راجعة آلية دون أي تدقيق بشري عيّني يُخاطر بانحراف تدريجي (Drift) غير مُلاحَظ عبر دورات تدريب متعددة متتالية.

## 7. ⚖️ جدول مقارنة شامل: كل تقنيات المحاذاة

| التقنية | شكل البيانات المطلوب | عدد النماذج النشطة | يحتاج Reference Model؟ | مصدر إشارة التفضيل | التعقيد الهندسي |
|---|---|---|---|---|---|
| **RLHF (PPO)** | مقارنات زوجية بشرية | 4 | نعم | بشري → Reward Model | عالٍ جدًا |
| **DPO** | أزواج (prompt, chosen, rejected) | 2 | نعم | بشري مباشر | متوسط |
| **KTO** | تقييمات فردية (مرغوب/غير مرغوب) | 2 | نعم | بشري، غير مُزاوَج | متوسط |
| **ORPO** | أزواج (prompt, chosen, rejected) | 1 | لا | بشري مباشر | منخفض |
| **Constitutional AI (SL-CAI)** | prompts فقط + دستور نصي | 1 (يُستخدَم لتوليد بياناته) | لا | ذاتي (Self-critique) | منخفض-متوسط |
| **RLAIF (RL-CAI)** | prompts + دستور | 4 (مثل RLHF) | نعم | ذكاء اصطناعي بدل بشري | عالٍ |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل حدّدت شكل بياناتك الفعلي (مُزاوَج أم فردي) قبل اختيار التقنية؟
- [ ] إذا اخترت KTO، هل ضبطت $\lambda_{D}$ و$\lambda_{U}$ بما يعكس توازن بياناتك الفعلي؟
- [ ] إذا اخترت ORPO، هل بدأت من نموذج Pretrained خام (لا يحتاج SFT منفصل مسبقًا) للاستفادة الكاملة من الدمج؟
- [ ] إذا استخدمت Constitutional AI، هل كتبت دستورًا واضحًا خاليًا من تناقضات صريحة بين المبادئ؟
- [ ] هل اختبرت بيانات SL-CAI المُولَّدة ذاتيًا عبر عيّنة تدقيق بشري قبل استخدامها للتدريب على نطاق واسع؟
- [ ] هل قارنت نتائج التقنية المختارة مع DPO كخط أساس معياري معروف؟
- [ ] هل راقبت علامات "الانحراف الذاتي" (Self-drift) إذا استخدمت دورات RLAIF متعددة متتالية؟

## 9. 🎯 أسئلة مقابلات

**س1: متى تختار KTO بدل DPO تحديدًا، وما الفرق النظري الجوهري بينهما؟**
> أختار KTO حين تكون بياناتي الطبيعية **غير مُزاوَجة** — تقييمات فردية (👍/👎) لا تحتوي بالضرورة على استجابتين لنفس الـ prompt. نظريًا، DPO مبني على نموذج Bradley-Terry الذي يتطلب مقارنات زوجية صريحة، بينما KTO مستوحى من نظرية التوقّع لكانمان وتفرسكي، معاملًا كل استجابة بشكل مستقل نسبةً لنقطة مرجعية إحصائية، مع تطبيق كراهية الخسارة (معاقبة الاستجابات السيئة أشد من مكافأة الجيدة بنفس المقدار).

**س2: اشرح كيف تحذف ORPO الحاجة لنموذج Reference مقارنة بـ DPO.**
> DPO يحتاج Reference Model لأن المكافأة الضمنية مُعرَّفة **نسبةً** لسلوك النموذج الأصلي قبل المحاذاة $(\beta \log(\pi_{\theta}/\pi_{ref})). ORPO$ يستبدل هذه الفكرة بمقارنة **نسبة الأرجحية (Odds Ratio)** بين احتمالية الاستجابة المفضَّلة والمرفوضة **ضمن نفس النموذج الحالي نفسه**، في نفس لحظة التدريب — لا حاجة لمرجع خارجي لأن المقارنة تحدث بين بديلين داخل نفس توزيع الاحتمال الحالي للنموذج. هذا يُدمج أيضًا مع خسارة SFT القياسية في دالة واحدة مركَّبة، محقّقًا المحاذاة والتعلّم الأساسي معًا دون مرحلتين منفصلتين.

**س3: ما هو RLAIF، وما الفرق الجوهري بينه وبين RLHF؟**
> RLAIF (Reinforcement Learning from AI Feedback) يستبدل مصدر إشارة التفضيل من بشر (كما في RLHF) بنموذج ذكاء اصطناعي آخر (أو نفس النموذج) موجَّه بمعايير أو مبادئ صريحة (مثل دستور Constitutional AI) لإصدار أحكام المقارنة بين الاستجابات. العملية اللاحقة (تدريب Reward Model ثم PPO أو DPO) تبقى مماثلة تمامًا هيكليًا لـ RLHF؛ الفرق الوحيد هو **مصدر** بيانات التفضيل، مما يُقلّل بشكل جذري الاعتماد على تدخل بشري مكثف ومكلف، مع المخاطرة بتعزيز أي تحيّزات موجودة أصلًا في النموذج المُستخدَم كحكم.

**س4: كيف تعمل دورة SL-CAI (النقد والتنقيح الذاتي)، ولماذا لا تُعتبر "دورانًا منطقيًا" غير مجدٍ؟**
> النموذج يُولّد استجابة أولية، ثم يُطلَب منه (بـ prompt منفصل) نقد هذه الاستجابة وفق مبدأ محدّد صراحة من الدستور، ثم تنقيحها بناءً على هذا النقد. هذا ليس دورانًا منطقيًا فارغًا لأن **التمييز (الحكم على جودة نص موجود) أسهل حسابيًا من التوليد (إنتاج النص المثالي من الصفر)** — نفس المبدأ الذي يجعل الشبكات التمييزية (Discriminators) في GANs أسهل تدريبًا من المولِّدات. فالنموذج قد لا "يعرف" توليد الإجابة المثالية مباشرة، لكنه أقدر على ملاحظة مشاكل واضحة في استجابة موجودة أمامه حين يُوجَّه بمعيار صريح.

**س5: ما المخاطر الفريدة المرتبطة بالاعتماد الكامل على RLAIF بدل التفضيلات البشرية؟**
> أهمها خطر "التحيّز الذاتي المُعزَّز" (Self-reinforcing bias): إذا كان النموذج المُستخدَم كحكم يحمل تحيّزات ثقافية أو معرفية معينة أصلًا، فإن عملية RLAIF قد تُضخّم هذه التحيّزات بدل تصحيحها عبر دورات متكررة، لأن "معيار الصواب" مصدره نموذج مشابه بدل تنوّع الحكم البشري الحقيقي. كذلك هناك خطر "الانحراف التدريجي غير المُلاحَظ" (Unnoticed Drift) عبر دورات تدريب متتالية بدون تدقيق بشري دوري، وأخيرًا قيود جودة الدستور نفسه — دستور مكتوب بغموض أو تناقضات داخلية يُنتج إشارة تدريب غير متّسقة مهما كانت آلية التطبيق متقنة تقنيًا.

## 10. 🧪 تمرين عملي

**Mini-project: بناء خط أنابيب محاذاة هجين كامل**

1. اختر مجموعة بيانات من 20-30 prompt حساس أو مُستفزّ (أسئلة قد تستدرج إجابات متحيّزة أو غير آمنة)، وطبّق حلقة SL-CAI الكاملة (الكود أعلاه) عبر 3-4 مبادئ دستورية من اختيارك، ووثّق سلسلة التنقيحات لكل مثال.

2. قيّم بشريًا (أو عبر LLM-as-a-Judge بسيط) جودة الاستجابة **النهائية** بعد كل التنقيحات مقارنة بالاستجابة **الأولية** — هل تحسّنت فعليًا من ناحية السلامة والتوازن؟

3. **تحدٍّ للمتقدمين:** طبّق المقارنة الثلاثية الكاملة: درّب نفس النموذج الأساسي بثلاث طرق مختلفة (DPO، KTO، ORPO) على نفس البيانات الأساسية (حوّل بيانات DPO المُزاوَجة إلى صيغة KTO الفردية بتفكيك كل زوج لمثالين منفصلين)، وقارن: (أ) جودة النتيجة النهائية، (ب) استهلاك الذاكرة الأقصى لكل تقنية، (ج) زمن التدريب الكلي. أنتج تقريرًا يُحدّد أي تقنية تُقدّم أفضل توازن لحالتك الخاصة.

## 11. 🔗 جسر إلى الفصل القادم

لقد أكملنا الآن جولة شاملة عبر كل تقنيات محاذاة النماذج الحديثة — من RLHF المعقّد، إلى DPO الأنيق، إلى KTO وORPO وConstitutional AI التي تُعالج قيودًا محدَّدة في كل خطوة سابقة. النموذج الذي بين يديك الآن (نظريًا) ليس فقط قادرًا ومعرفيًا، بل أيضًا **محاذًى** مع قيم ونوايا من دربوه.

لكن توقف لحظة وفكّر: كل هذا التدريب الدقيق — SFT، RLHF أو DPO أو ORPO — ينتج في النهاية **توزيعًا احتماليًا** على التوكن التالي: $p_{\theta}(y_{t}|x, y_{<t})$. والسؤال الذي أهملناه عمدًا طوال خمسة فصول كاملة هو: **بعد أن يُنتج النموذج هذا التوزيع الاحتمالي، كيف بالضبط نُحوّله إلى كلمة فعلية واحدة نعرضها للمستخدم؟**

هل نختار الكلمة الأعلى احتمالًا دائمًا؟ هل نُدخل عشوائية؟ كم من العشوائية بالضبط؟ هذا القرار — الذي يبدو تفصيلًا تقنيًا صغيرًا في نهاية خط الأنابيب — يُحدّد فعليًا الفرق بين نموذج يبدو "مملًا وآليًا" ونموذج يبدو "مبدعًا وطبيعيًا"، وبين نموذج "متماسك منطقيًا" ونموذج "يهذي بلا رابط". في الفصل القادم والأخير من الجزء السابع، سنغوص في **استراتيجيات التوليد (Decoding Strategies)**: Greedy، Beam Search، Top-k، Top-p (Nucleus)، وTemperature — الخطوة الأخيرة الحاسمة التي طالما أهملناها ضمنيًا في كل الفصول السابقة.

## 12. 📚 مراجع للتعمّق

- Ethayarajh, K., et al. (2024). *"KTO: Model Alignment as Prospect Theoretic Optimization."* — الورقة التأسيسية لـ KTO.
- Hong, J., et al. (2024). *"ORPO: Monolithic Preference Optimization without Reference Model."* — الورقة التأسيسية لـ ORPO.
- Bai, Y., et al. (2022). *"Constitutional AI: Harmlessness from AI Feedback."* Anthropic — الورقة التأسيسية الكاملة لـ CAI وSL-CAI وRL-CAI.
- Lee, H., et al. (2023). *"RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback."* Google — دراسة مقارنة واسعة بين RLHF وRLAIF.
- Kahneman, D., & Tversky, A. (1979). *"Prospect Theory: An Analysis of Decision under Risk."* Econometrica — الورقة الاقتصادية الأصلية التي استلهمت منها KTO.
- مكتبة `trl`: توفر `KTOTrainer` و`ORPOTrainer` جاهزين للاستخدام الإنتاجي المباشر.

---

🎬 **في الفصل القادم والأخير من رحلة الضبط والمحاذاة، سنكتشف أن أهم قرار في حياة كل توكن يُولَّد لم نناقشه بعد.**

============================================================================================================================================

---

- **تجربة Python:** [`chapter_37.py`](../../../book_code/examples/chapters/chapter_37.py)
- **دفتر تفاعلي:** [`chapter_37.ipynb`](../../../book_code/notebooks/chapters/chapter_37.ipynb)
