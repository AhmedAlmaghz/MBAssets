# <span class="chapter-number">65 / 69</span> الفصل 65: نماذج الاستدلال الحديثة — Test-Time Compute Scaling وثورة "التفكير قبل الإجابة" {#chapter-65 .chapter-title}

![خريطة الفصل 65: الفصل 65: نماذج الاستدلال الحديثة — Test-Time Compute Scaling وثورة "التفكير قبل الإجابة"](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-65.svg){.mind-map}

![مخطط مفاهيم الفصل 65: الفصل 65: نماذج الاستدلال الحديثة — Test-Time Compute Scaling وثورة "التفكير قبل الإجابة"](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-65.svg){.concept-diagram}

> *الجزء 12: الاتجاهات الحديثة والبحث المستقبلي (Frontier Trends)*

---

## 1. لماذا يهمّك هذا؟ 🤔

تخيّل أنك تجري مقابلة توظيف لمهندس ML، وتطرح عليه مسألة رياضية بسيطة نسبيًا: "إذا كان لدي 17 تفاحة، وأعطيت 3 أشخاص 4 تفاحات لكل منهم، ثم اشتريت ضعف ما تبقى، كم تفاحة لدي الآن؟" المرشح الجيد لن يُجيب فورًا — سيتوقف، يكتب خطوات حسابية على الورقة، يتحقق من كل خطوة، وربما يُعيد حساب جزء شكّ فيه، **ثم** يُعطيك الإجابة النهائية.

الآن قارن هذا بنموذج LLM تقليدي مثل GPT-4 في وضعه الافتراضي: يُولّد الإجابة **Token تلو الآخر، فورًا، بدون توقف للتفكير**. كل "قرار" يتخذه النموذج (أي Token التالي) يُحسب بكمية ثابتة من الحوسبة (Fixed Compute per Token) — سواء كان السؤال "ما لون السماء؟" أو مسألة رياضية معقدة من 10 خطوات! أليس هذا غريبًا؟ لماذا نُعطي نفس "الجهد الذهني" لسؤال تافه ومسألة معقدة؟

في سبتمبر 2024، أطلقت OpenAI نموذج **o1**، وفي يناير 2025 أطلقت DeepSeek نموذج **R1** مفتوح المصدر بأداء منافس — وكلاهما قلب هذه القاعدة رأسًا على عقب. الفكرة الثورية: **ماذا لو سمحنا للنموذج "بالتفكير" فعليًا قبل الإجابة، عبر توليد سلسلة طويلة من خطوات الاستدلال الداخلية (غير المرئية غالبًا للمستخدم)، واستثمار حوسبة إضافية في وقت الاستدلال (Test-Time) وليس فقط وقت التدريب؟**

النتيجة؟ نموذج o1 حقق قفزة مذهلة في مسائل الرياضيات والبرمجة المعقدة — ليس لأنه أكبر حجمًا، بل لأنه ببساطة **يُفكر لوقت أطول** قبل أن يُجيب. هذا يفتح سؤالًا بحثيًا وهندسيًا عميقًا جدًا سنستكشفه في هذا الفصل: هل "حجم النموذج" (Parameter Scaling) هو الطريق الوحيد للتحسين، أم أن "وقت التفكير" (Test-Time Compute Scaling) هو البُعد الجديد الذي يجب أن نستثمر فيه؟

---


**الفكرة الجوهرية:** لعقود، كان تحسين النماذج يعني "اجعل النموذج أكبر وأذكى عبر التدريب". الآن، ظهر بُعد جديد تمامًا: "اجعل النموذج يستثمر حوسبة أكثر **أثناء الإجابة نفسها**" — وهذا يُغيّر كل افتراضاتنا عن التكلفة، زمن الاستجابة، وحتى كيفية تصميم الأنظمة.

---

## 3. الشرح المتدرّج

### 🟢 3.1 طبقة الحدس: لماذا Chain-of-Thought العادي لا يكفي؟

تذكّر من الفصل 33 تقنية **Chain-of-Thought (CoT) Prompting**: ببساطة نطلب من النموذج "فكّر خطوة بخطوة" عبر الـ Prompt. هذا يُحسّن الأداء فعلاً، لكن له حدود جوهرية:

1. **الطول محدود وثابت تقريبًا:** النموذج يُولّد تسلسل تفكير بطول "معقول" لأنه تعلّم من أمثلة بشرية قصيرة نسبيًا في بيانات التدريب.
2. **لا توجد آلية تصحيح ذاتي حقيقية:** إذا أخطأ النموذج في الخطوة 3، نادرًا ما "يعود" ويُراجع، بل يستمر في البناء على الخطأ.
3. **لم يُدرَّب النموذج صراحة على "قيمة التفكير الطويل"** — إنه فقط يُقلّد نمط الكتابة البشرية لحل المسائل، وليس مُحسّنًا رياضيًا لإيجاد أفضل مسار تفكير.

نماذج الاستدلال الحديثة (o1, R1) تحل هذا عبر **تدريب النموذج صراحةً، باستخدام Reinforcement Learning، على توليد سلاسل تفكير طويلة جدًا ومُصحَّحة ذاتيًا**، حيث "طول التفكير ونوعيته" يُصبح جزءًا من دالة المكافأة (Reward Function) نفسها، وليس مجرد نمط مُقلَّد من البيانات.

### 🟡 3.2 طبقة الآلية: من أين أتت الفكرة؟ قانون التوسع الجديد

#### Scaling Laws الكلاسيكية مقابل Test-Time Scaling

في الفصل 22 تعلمنا **Chinchilla Scaling Laws**: الأداء L (الخسارة) يتبع علاقة قوة مع عدد المعاملات N وحجم البيانات D:


> **$L(N, D)\approx E + (A) / (N^{α}) + (B) / (D^{β})$**


هذا القانون يحكم **وقت التدريب**. لكن ورقة OpenAI "Scaling LLM Test-Time Compute Optimally" (2024) ونتائج o1 أظهرت علاقة قوة **مشابهة لكن في بُعد مختلف تمامًا**: دقة حل المسألة Acc تتحسن كدالة لوغاريتمية في **عدد Tokens التفكير** المُستخدمة أثناء الاستدلال:


> **Acc(k)≈Acc₍∞₎ − (C) / (log(k))**


حيث k هو عدد خطوات/Tokens التفكير المسموح بها. السؤال المحوري الذي طرحته هذه الأبحاث: **إذا كان لدي ميزانية حوسبة ثابتة، هل الأفضل أن أُنفقها على تدريب نموذج أكبر، أم على السماح لنموذج أصغر "بالتفكير أطول" وقت الاستدلال؟** الجواب المدهش من الأبحاث: **في كثير من الحالات (خاصة المسائل التي تتطلب استدلالًا متعدد الخطوات)، التفكير الأطول وقت الاستدلال لنموذج أصغر، يتفوق على نموذج أكبر بكثير يُجيب فورًا!**

### 🟡 3.3 طبقة الآلية: كيف نبني نموذج استدلال من الصفر؟ خط أنابيب DeepSeek-R1 المُبسّط

لنفهم الآلية الفعلية عبر إعادة بناء الفكرة الجوهرية وراء DeepSeek-R1 (الذي نشرت الشركة تفاصيله البحثية الكاملة، على عكس o1 المُغلق). الخط العام:

1. **المرحلة 1 (R1-Zero):** تدريب نموذج أساسي عبر RL **مباشرة** (بدون SFT أولي!) بمكافأة بسيطة: هل الإجابة النهائية صحيحة؟ هذا يُظهر ظهورًا تلقائيًا (Emergent Behavior) لسلوكيات تفكير معقدة مثل "التراجع والمراجعة" (Self-Reflection) دون تصميمها يدويًا!
2. **المرحلة 2 (R1):** لحل مشاكل القراءة والتنسيق في R1-Zero، يُضاف SFT أولي على بيانات "بذرة" عالية الجودة (Cold-Start Data)، ثم RL إضافي، ثم SFT على بيانات مُولَّدة ذاتيًا من النموذج المُحسَّن، وأخيرًا RL للمحاذاة النهائية.

لنبنِ نسخة تعليمية مبسّطة توضح **جوهر آلية المكافأة القائمة على صحة النتيجة النهائية (Rule-Based Reward)** — وهي الابتكار الأبسط والأهم في R1 (استخدام قواعد تحقق مباشرة بدل Reward Model مُدرَّب منفصل، لتجنّب Reward Hacking).

```python
"""
reasoning_rl_core.py
تطبيق تعليمي مُبسّط لجوهر آلية التدريب بـ RL لنماذج الاستدلال
على نمط DeepSeek-R1: مكافأة قائمة على قواعد تحقق (Rule-Based Reward)
بدل الاعتماد على Reward Model منفصل عرضة لـ Reward Hacking.

ملاحظة: هذا تبسيط تعليمي لتوضيح المبدأ الرياضي والخوارزمي؛
التطبيق الصناعي الفعلي يتطلب GRPO/PPO كاملين على نطاق موزّع (راجع الفصل 23 و35).
"""
from __future__ import annotations

import re
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ReasoningSample:
    """عينة تدريب: سؤال + الإجابة الصحيحة المعروفة (للتحقق الآلي)"""
    question: str
    ground_truth_answer: str


class RuleBasedRewardModel:
    """
    بدل تدريب Reward Model منفصل (عرضة للخداع - Reward Hacking)،
    نستخدم قواعد تحقق صريحة وموضوعية:
    1. مكافأة الدقة (Accuracy Reward): هل الإجابة النهائية صحيحة رياضيًا/منطقيًا؟
    2. مكافأة التنسيق (Format Reward): هل اتّبع النموذج بنية <think>...</think><answer>...</answer>؟
    هذا بالضبط جوهر ما استخدمته DeepSeek-R1-Zero لتجنّب تعقيد Reward Models المُتعلَّمة.
    """

    THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
    ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

    def compute_format_reward(self, generated_text: str) -> float:
        """هل التزم النموذج بالبنية الهيكلية المطلوبة؟"""
        has_think = bool(self.THINK_PATTERN.search(generated_text))
        has_answer = bool(self.ANSWER_PATTERN.search(generated_text))
        if has_think and has_answer:
            return 1.0
        elif has_answer:  # على الأقل أعطى إجابة، حتى لو بدون تفكير ظاهر
            return 0.3
        return 0.0

    def compute_accuracy_reward(self, generated_text: str, ground_truth: str) -> float:
        """هل الإجابة المُستخرجة من <answer> مطابقة للحل الصحيح؟"""
        match = self.ANSWER_PATTERN.search(generated_text)
        if not match:
            return 0.0

        extracted_answer = match.group(1).strip()
        # تطبيع بسيط للمقارنة (في التطبيق الفعلي: تحقق رياضي/رمزي أعمق عبر SymPy مثلاً)
        normalized_extracted = re.sub(r"[^\d.\-]", "", extracted_answer)
        normalized_truth = re.sub(r"[^\d.\-]", "", ground_truth)

        return 1.0 if normalized_extracted == normalized_truth else 0.0

    def compute_total_reward(self, generated_text: str, ground_truth: str) -> dict[str, float]:
        format_r = self.compute_format_reward(generated_text)
        accuracy_r = self.compute_accuracy_reward(generated_text, ground_truth)

        # الدقة أهم بكثير من التنسيق — هذا يعكس أولوية R1: النتيجة الصحيحة أولاً
        total = 0.8 * accuracy_r + 0.2 * format_r

        return {
            "format_reward": format_r,
            "accuracy_reward": accuracy_r,
            "total_reward": total,
        }


class GRPOTrainer:
    """
    تطبيق مُبسّط لـ GRPO (Group Relative Policy Optimization) —
    الخوارزمية التي استخدمتها DeepSeek-R1 بدلًا من PPO التقليدي.

    الفكرة الجوهرية لـ GRPO: بدل تدريب Value Model منفصل (كما في PPO)
    لتقدير "ميزة" (Advantage) كل إجابة، نُولّد مجموعة (Group) من الإجابات
    لنفس السؤال، ونحسب الميزة بالمقارنة النسبية داخل المجموعة نفسها:

        A_i = (r_i - mean(r_group)) / std(r_group)

    هذا يُلغي الحاجة الكاملة لـ Value Model منفصل — توفير ضخم في الذاكرة والحوسبة!
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        reward_model: RuleBasedRewardModel,
        group_size: int = 8,
        kl_coefficient: float = 0.04,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.group_size = group_size
        self.kl_coef = kl_coefficient
        self.reference_model = None  # نسخة مجمّدة من النموذج الأصلي لحساب KL Penalty

    def set_reference_model(self, reference_model: AutoModelForCausalLM) -> None:
        """نسخة مرجعية مُجمَّدة (لا تُحدَّث) تمنع النموذج من الانحراف الجذري أثناء RL"""
        self.reference_model = reference_model
        for param in self.reference_model.parameters():
            param.requires_grad = False

    def _build_reasoning_prompt(self, question: str) -> str:
        """نفس تنسيق الـ Prompt المُستخدم في R1-Zero لتشجيع التفكير الصريح"""
        return (
            f"حل المسألة التالية خطوة بخطوة. ضع تفكيرك الكامل داخل "
            f"<think></think> ثم ضع الإجابة النهائية فقط داخل <answer></answer>.\n\n"
            f"المسألة: {question}\n"
        )

    @torch.no_grad()
    def generate_group(self, sample: ReasoningSample) -> list[tuple[str, Tensor]]:
        """
        توليد مجموعة من G إجابات مختلفة لنفس السؤال (عبر temperature sampling)
        هذا بديل GRPO لتوليد "عينات متنوعة للمقارنة النسبية" بدل Value Model
        """
        prompt = self._build_reasoning_prompt(sample.question)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1024,          # مساحة كافية لسلاسل تفكير طويلة
            num_return_sequences=self.group_size,
            do_sample=True,
            temperature=0.8,               # تنوع كافٍ بين أفراد المجموعة
            return_dict_in_generate=True,
            output_scores=True,
        )

        generated_texts = [
            self.tokenizer.decode(seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for seq in outputs.sequences
        ]
        return list(zip(generated_texts, outputs.sequences))

    def compute_group_advantages(
        self, sample: ReasoningSample, generated_texts: list[str]
    ) -> Tensor:
        """
        جوهر GRPO: حساب الميزة النسبية داخل المجموعة بدل استخدام Value Model
        A_i = (r_i - mean(rewards)) / (std(rewards) + eps)
        """
        rewards = torch.tensor([
            self.reward_model.compute_total_reward(text, sample.ground_truth_answer)["total_reward"]
            for text in generated_texts
        ])

        mean_reward = rewards.mean()
        std_reward = rewards.std() + 1e-8  # تجنّب القسمة على صفر

        advantages = (rewards - mean_reward) / std_reward
        return advantages

    def compute_kl_penalty(self, sequences: Tensor, policy_logits: Tensor) -> Tensor:
        """
        عقوبة KL Divergence بين النموذج الحالي والنموذج المرجعي المُجمَّد —
        تمنع "نسيان كارثي" أو انحراف غير آمن أثناء تحسين RL (راجع الفصل 35)
        """
        if self.reference_model is None:
            return torch.tensor(0.0)

        with torch.no_grad():
            ref_logits = self.reference_model(sequences).logits

        policy_log_probs = F.log_softmax(policy_logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        kl_div = F.kl_div(policy_log_probs, ref_log_probs, reduction="batchmean", log_target=True)
        return kl_div

    def training_step(self, sample: ReasoningSample) -> dict[str, float]:
        """خطوة تدريب واحدة كاملة بمنطق GRPO"""
        # 1. توليد مجموعة من الإجابات المتنوعة
        generated_pairs = self.generate_group(sample)
        generated_texts = [text for text, _ in generated_pairs]

        # 2. حساب الميزة النسبية داخل المجموعة (بدل Value Model)
        advantages = self.compute_group_advantages(sample, generated_texts)

        # 3. حساب دالة الخسارة: -log(policy) * advantage + KL penalty
        #    (تبسيط تعليمي؛ GRPO الفعلي يستخدم أيضًا clipping مشابه لـ PPO)
        total_loss = torch.tensor(0.0, requires_grad=True)
        for (text, sequence), advantage in zip(generated_pairs, advantages):
            logits = self.model(sequence.unsqueeze(0)).logits
            log_probs = F.log_softmax(logits, dim=-1)

            # الخسارة السياسية: نُشجّع التسلسلات ذات الميزة الموجبة
            policy_loss = -log_probs.mean() * advantage
            kl_penalty = self.compute_kl_penalty(sequence.unsqueeze(0), logits)

            total_loss = total_loss + policy_loss + self.kl_coef * kl_penalty

        avg_loss = total_loss / len(generated_pairs)
        avg_loss.backward()

        return {
            "loss": avg_loss.item(),
            "mean_reward": advantages.mean().item(),
            "max_reward_in_group": advantages.max().item(),
        }


# ───────────────────────── مثال تطبيقي (مُبسّط) ─────────────────────────
if __name__ == "__main__":
    reward_model = RuleBasedRewardModel()

    # اختبار منطق المكافأة مباشرة قبل أي تدريب فعلي
    good_response = """<think>
    لدي 17 تفاحة. أعطيت 3 أشخاص × 4 تفاحات = 12 تفاحة. تبقى 17-12=5.
    اشتريت ضعف المتبقي = 2×5=10. المجموع النهائي = 5+10=15.
    </think>
    <answer>15</answer>"""

    bad_response_no_format = "الإجابة هي 15 تقريبًا"

    bad_response_wrong_answer = """<think>حسابات خاطئة هنا</think><answer>99</answer>"""

    for name, response in [
        ("إجابة صحيحة ومنسّقة", good_response),
        ("بدون تنسيق صحيح", bad_response_no_format),
        ("منسّقة لكن إجابة خاطئة", bad_response_wrong_answer),
    ]:
        rewards = reward_model.compute_total_reward(response, ground_truth="15")
        print(f"\n{name}:")
        for key, value in rewards.items():
            print(f"  {key}: {value:.2f}")
```

> 🟪 **صندوق التعمّق: لماذا GRPO وليس PPO التقليدي؟** في PPO الكلاسيكي (الفصل 35)، نحتاج **Value Model** منفصل بنفس حجم النموذج الأساسي تقريبًا لتقدير "القيمة المتوقعة" لكل حالة — هذا يُضاعف متطلبات الذاكرة تقريبًا! GRPO يتجاوز هذه المشكلة بذكاء بسيط وأنيق: بدل تقدير القيمة عبر نموذج مُتعلَّم، **وَلِّد مجموعة من الإجابات لنفس السؤال، وقارنها ببعضها البعض مباشرة**. الإجابة الأفضل من المجموعة تحصل على ميزة موجبة، والأسوأ تحصل على ميزة سالبة — بدون أي Value Model على الإطلاق! هذا وفّر لـ DeepSeek حوالي 50% من متطلبات الذاكرة في مرحلة RL مقارنة بـ PPO، وهو أحد أسرار كفاءتهم التدريبية المُعلنة.

### 🟡 3.4 طبقة الآلية: Test-Time Search — البديل الآخر لـ "التفكير"

هناك مسار بديل (وأحيانًا مُكمِّل) لتوليد سلاسل تفكير طويلة عبر RL: استخدام **خوارزميات بحث (Search)** صريحة وقت الاستدلال، مثل **Best-of-N** أو **Monte Carlo Tree Search (MCTS)**، مع **Process Reward Model (PRM)** يُقيّم جودة كل خطوة تفكير على حدة، وليس فقط النتيجة النهائية.

```python
"""
test_time_search.py
تطبيق Best-of-N مع Process Reward Model (PRM) مُبسّط —
بديل/مُكمّل لـ RL الكامل، يُستخدم وقت الاستدلال مباشرة دون الحاجة لإعادة تدريب.
"""
from __future__ import annotations

from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


@dataclass
class ReasoningStep:
    text: str
    step_score: float   # تقييم PRM لجودة هذه الخطوة تحديدًا


@dataclass
class ReasoningPath:
    steps: list[ReasoningStep]
    final_answer: str

    @property
    def aggregate_score(self) -> float:
        """تجميع تقييمات الخطوات — نستخدم الحد الأدنى (Min) كما في أبحاث PRM
        لأن سلسلة التفكير تنكسر عند أضعف حلقة فيها، وليس بمتوسط كل الخطوات"""
        if not self.steps:
            return 0.0
        return min(step.step_score for step in self.steps)


class ProcessRewardModel:
    """
    نموذج تقييم خطوة بخطوة — يُجيب على سؤال: 'هل هذه الخطوة التفكيرية
    المحددة صحيحة منطقيًا، بناءً على ما سبقها؟' وليس فقط 'هل النتيجة النهائية صحيحة؟'
    هذا أدق بكثير من Reward Model يُقيّم فقط الإجابة الأخيرة (Outcome Reward Model).
    """

    def __init__(self, model_name: str = "prm-scorer-checkpoint") -> None:
        # في الإنتاج الفعلي: نموذج مُدرَّب خصيصًا لتقييم الخطوات
        # (مثال معروف: Math-Shepherd من Microsoft، أو PRM800K من OpenAI)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")  # بديل توضيحي بسيط
        self.model = None  # Placeholder — نُحاكي السلوك للتبسيط التعليمي

    def score_step(self, previous_steps: list[str], current_step: str) -> float:
        """
        في التطبيق الفعلي: نمرر السياق الكامل (الخطوات السابقة + الحالية)
        لنموذج مُدرَّب على بيانات مُعلَّمة بشريًا (أو ذاتيًا عبر MCTS)
        يُنتج احتمالية أن هذه الخطوة 'صحيحة منطقيًا'.
        هنا نُحاكي heuristically لأغراض الشرح.
        """
        # محاكاة: خطوات تحتوي حسابات رقمية واضحة تحصل على تقييم أعلى
        has_explicit_calculation = any(c.isdigit() for c in current_step)
        has_contradiction_markers = "لكن" in current_step and "خطأ" in current_step
        base_score = 0.85 if has_explicit_calculation else 0.6
        if has_contradiction_markers:
            base_score -= 0.3
        return max(0.0, min(1.0, base_score))


class BestOfNSearcher:
    """
    استراتيجية Test-Time Compute بسيطة وفعالة جدًا عمليًا:
    1. وَلِّد N مسار تفكير كامل ومستقل لنفس السؤال
    2. قيّم كل خطوة في كل مسار عبر PRM
    3. اختر المسار ذا أعلى تقييم إجمالي (وليس فقط أول إجابة تظهر)

    هذا يُجسّد عمليًا مبدأ 'Test-Time Compute Scaling': كلما زاد N،
    زادت دقة النتيجة النهائية — بتكلفة حوسبة إضافية خطية تقريبًا.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        prm: ProcessRewardModel,
        n_samples: int = 8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prm = prm
        self.n_samples = n_samples

    def _parse_steps(self, generated_text: str) -> list[str]:
        """تقسيم النص المُولَّد إلى خطوات منفصلة (بافتراض فواصل أسطر أو ترقيم)"""
        raw_steps = [s.strip() for s in generated_text.split("\n") if s.strip()]
        return raw_steps

    def _extract_final_answer(self, generated_text: str) -> str:
        """استخراج الإجابة النهائية من آخر سطر عادة"""
        lines = [l.strip() for l in generated_text.split("\n") if l.strip()]
        return lines[-1] if lines else ""

    @torch.no_grad()
    def search(self, question: str) -> ReasoningPath:
        """البحث الكامل: توليد N مسارات، تقييمها، واختيار الأفضل"""
        prompt = f"حل المسألة التالية خطوة بخطوة:\n{question}\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=512,
            num_return_sequences=self.n_samples,
            do_sample=True,
            temperature=0.7,
        )

        candidate_paths: list[ReasoningPath] = []

        for seq in outputs:
            generated_text = self.tokenizer.decode(
                seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            raw_steps = self._parse_steps(generated_text)

            scored_steps: list[ReasoningStep] = []
            previous_context: list[str] = []
            for step_text in raw_steps:
                score = self.prm.score_step(previous_context, step_text)
                scored_steps.append(ReasoningStep(text=step_text, step_score=score))
                previous_context.append(step_text)

            path = ReasoningPath(
                steps=scored_steps,
                final_answer=self._extract_final_answer(generated_text),
            )
            candidate_paths.append(path)

        # 🎯 اختيار المسار الأفضل بناءً على أضعف حلقة فيه (Min Aggregation)
        best_path = max(candidate_paths, key=lambda p: p.aggregate_score)
        return best_path


# ───────────────────────── مثال تطبيقي توضيحي ─────────────────────────
if __name__ == "__main__":
    prm = ProcessRewardModel()

    # محاكاة تقييم مسارين متنافسين دون الحاجة لنموذج فعلي ضخم هنا
    path_good = ReasoningPath(
        steps=[
            ReasoningStep("لدي 17 تفاحة", 0.9),
            ReasoningStep("3 أشخاص × 4 = 12 تفاحة أُعطيت", 0.9),
            ReasoningStep("17 - 12 = 5 تفاحات متبقية", 0.95),
            ReasoningStep("اشتريت ضعف 5 = 10", 0.9),
            ReasoningStep("5 + 10 = 15 تفاحة إجمالًا", 0.92),
        ],
        final_answer="15",
    )

    path_flawed = ReasoningPath(
        steps=[
            ReasoningStep("لدي 17 تفاحة", 0.9),
            ReasoningStep("أعطيت الكثير من التفاح للناس", 0.4),  # خطوة غامضة بلا حساب دقيق
            ReasoningStep("لذلك الإجابة تقريبًا 20", 0.2),         # خطأ واضح، تقييم منخفض
        ],
        final_answer="20",
    )

    print(f"تقييم المسار الجيد (Min Aggregation): {path_good.aggregate_score:.2f}")
    print(f"تقييم المسار المعيب (Min Aggregation): {path_flawed.aggregate_score:.2f}")
    print(f"\n✅ المسار المُختار: المسار ذو التقييم الأعلى → '{path_good.final_answer}'")
```

> 💡 **لماذا نستخدم Min بدل Average لتجميع تقييمات الخطوات؟** لأن التفكير المنطقي سلسلة مترابطة (Chain) — إذا انكسرت حلقة واحدة (خطوة خاطئة واحدة)، فإن كل ما يُبنى عليها بعدها غير موثوق، بغض النظر عن جودة الخطوات الأخرى. هذا مبدأ أساسي من أبحاث **Let's Verify Step by Step** (OpenAI, 2023) التي أثبتت تفوق Process Reward Models على Outcome Reward Models في مهام الاستدلال الرياضي المعقدة.

---

## 4. مثال محلول End-to-End: مقارنة عملية بين الاستراتيجيات 🔧

لنبنِ تجربة متكاملة تقارن أداء وتكلفة ثلاث استراتيجيات مختلفة لحل نفس مجموعة من المسائل: (1) إجابة مباشرة بدون تفكير، (2) Chain-of-Thought عادي، (3) Best-of-N مع PRM.

```python
"""
reasoning_strategy_benchmark.py
مقارنة تجريبية شاملة بين استراتيجيات الاستدلال المختلفة:
الدقة المحققة مقابل تكلفة الحوسبة (Tokens المُستهلكة) لكل استراتيجية.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ReasoningStrategy(Enum):
    DIRECT_ANSWER = "direct"                 # بدون تفكير، إجابة فورية
    CHAIN_OF_THOUGHT = "cot"                 # تفكير واحد خطوة بخطوة
    BEST_OF_N = "best_of_n"                   # عدة مسارات + اختيار الأفضل عبر PRM
    LONG_REASONING_RL = "long_reasoning_rl"   # نموذج مُدرَّب بـ RL على نمط o1/R1


@dataclass
class BenchmarkResult:
    strategy: ReasoningStrategy
    accuracy: float
    avg_tokens_used: int
    avg_latency_seconds: float
    estimated_cost_usd_per_1000_queries: float


class ReasoningBenchmark:
    """
    محاكاة بيانات مرجعية (مبنية على اتجاهات عامة موثقة في الأدبيات البحثية
    مثل ورقة o1 technical report وDeepSeek-R1 paper) لتوضيح العلاقة
    بين استثمار الحوسبة وقت الاستدلال والدقة المحققة.
    """

    # بيانات تقريبية ملهمة من الاتجاهات المنشورة في الأبحاث (AIME, MATH benchmarks)
    SIMULATED_RESULTS: dict[ReasoningStrategy, dict] = {
        ReasoningStrategy.DIRECT_ANSWER: {
            "accuracy": 0.42, "avg_tokens": 50, "avg_latency": 0.8,
        },
        ReasoningStrategy.CHAIN_OF_THOUGHT: {
            "accuracy": 0.58, "avg_tokens": 300, "avg_latency": 2.1,
        },
        ReasoningStrategy.BEST_OF_N: {
            "accuracy": 0.71, "avg_tokens": 300 * 8,  # N=8 مسارات متوازية
            "avg_latency": 3.5,  # يمكن التوازي، فالزمن لا يتضاعف خطيًا بالضرورة
        },
        ReasoningStrategy.LONG_REASONING_RL: {
            "accuracy": 0.83, "avg_tokens": 4500,  # سلاسل تفكير طويلة جدًا (كما في o1/R1)
            "avg_latency": 12.0,
        },
    }

    PRICE_PER_1K_TOKENS_USD = 0.01  # افتراضي توضيحي

    def run_comparison(self) -> list[BenchmarkResult]:
        results = []
        for strategy, data in self.SIMULATED_RESULTS.items():
            cost_per_query = (data["avg_tokens"] / 1000) * self.PRICE_PER_1K_TOKENS_USD
            results.append(BenchmarkResult(
                strategy=strategy,
                accuracy=data["accuracy"],
                avg_tokens_used=data["avg_tokens"],
                avg_latency_seconds=data["avg_latency"],
                estimated_cost_usd_per_1000_queries=round(cost_per_query * 1000, 2),
            ))
        return results

    def recommend_strategy(
        self, accuracy_requirement: float, max_latency_seconds: float, max_cost_per_1k_usd: float
    ) -> ReasoningStrategy | None:
        """
        🎯 القرار الهندسي الحقيقي: بناءً على متطلبات تطبيقك
        (SLA زمني، ميزانية، دقة مطلوبة)، أي استراتيجية تختار؟
        """
        results = self.run_comparison()
        eligible = [
            r for r in results
            if r.accuracy >= accuracy_requirement
            and r.avg_latency_seconds <= max_latency_seconds
            and r.estimated_cost_usd_per_1000_queries <= max_cost_per_1k_usd
        ]
        if not eligible:
            return None
        # من بين المؤهلين، اختر الأرخص (لأنهم جميعًا يحققون المتطلبات بالفعل)
        cheapest = min(eligible, key=lambda r: r.estimated_cost_usd_per_1000_queries)
        return cheapest.strategy


# ───────────────────────── مثال تطبيقي ─────────────────────────
if __name__ == "__main__":
    benchmark = ReasoningBenchmark()
    results = benchmark.run_comparison()

    print("📊 مقارنة شاملة بين استراتيجيات الاستدلال:\n")
    print(f"{'الاستراتيجية':<25}{'الدقة':<10}{'Tokens':<10}{'الزمن(ث)':<12}{'التكلفة/1000':<15}")
    print("-" * 75)
    for r in results:
        print(
            f"{r.strategy.value:<25}{r.accuracy:<10.2%}{r.avg_tokens_used:<10}"
            f"{r.avg_latency_seconds:<12.1f}${r.estimated_cost_usd_per_1000_queries:<15.2f}"
        )

    print("\n🎯 سيناريو 1: تطبيق دردشة فورية (SLA صارم، دقة متوسطة كافية)")
    choice = benchmark.recommend_strategy(
        accuracy_requirement=0.5, max_latency_seconds=3.0, max_cost_per_1k_usd=10.0
    )
    print(f"   التوصية: {choice.value if choice else 'لا يوجد خيار مناسب'}")

    print("\n🎯 سيناريو 2: حل مسائل أولمبياد رياضية (دقة قصوى، زمن غير حرج)")
    choice = benchmark.recommend_strategy(
        accuracy_requirement=0.8, max_latency_seconds=20.0, max_cost_per_1k_usd=100.0
    )
    print(f"   التوصية: {choice.value if choice else 'لا يوجد خيار مناسب'}")
```

> 🎯 **الدرس الاستراتيجي الأهم هنا:** لا توجد "استراتيجية استدلال واحدة صحيحة للجميع". تطبيق دردشة عملاء يحتاج ردًا فوريًا (`CHAIN_OF_THOUGHT` أو حتى `DIRECT_ANSWER` يكفيان)، بينما نظام يحل مسائل بحثية معقدة أو توليد كود حرج يستحق استثمار حوسبة أكبر بكثير عبر `LONG_REASONING_RL`. هذا بالضبط لماذا تُقدّم OpenAI حاليًا نماذج متعددة (`gpt-4o` السريع مقابل `o1` البطيء العميق) بدل نموذج واحد يناسب الجميع.

---

## 5. نصائح وحيل من خبرة عملية 💡

- **لا تستخدم نماذج الاستدلال الطويل (o1/R1-class) لكل شيء:** تكلفتها وزمن استجابتها أعلى بكثير؛ استخدمها فقط للمهام التي تتطلب فعلاً استدلالًا متعدد الخطوات (رياضيات، برمجة معقدة، تخطيط منطقي)، ووجّه الأسئلة البسيطة لنماذج أسرع عبر Cascading (الفصل 64).
- **احذر الاعتماد الكامل على "سلسلة التفكير الظاهرة" كتفسير حقيقي:** أبحاث حديثة (Anthropic, 2025) أظهرت أن سلسلة التفكير المعروضة أحيانًا **لا تعكس بالضرورة** العملية الداخلية الفعلية التي أدت للإجابة — قد تكون "تبريرًا لاحقًا" (Post-hoc Rationalization) وليست السبب الحقيقي.
- **راقب "فرط التفكير" (Overthinking):** بعض نماذج الاستدلال تُولّد سلاسل تفكير طويلة جدًا وغير ضرورية حتى لأسئلة بسيطة، مما يُهدر تكلفة وزمنًا — هذا مجال بحثي نشط حاليًا (Adaptive Compute).
- **استخدم Best-of-N كحل وسط عملي فوري:** إذا لم تملك موارد لتدريب نموذج RL كامل على نمط R1، يمكنك تحقيق جزء كبير من الفائدة فورًا عبر Best-of-N مع نموذج تقييم بسيط، بدون أي إعادة تدريب.
- **اختبر دائمًا على مسائل خارج التوزيع (Out-of-Distribution):** نماذج الاستدلال قد تُظهر أداءً مبهرًا على Benchmarks القياسية (AIME, MATH) لكن تفشل بشكل مفاجئ على مسائل بصياغة غير مألوفة — اختبر دائمًا على بيانات نطاقك الفعلي.

---

## 6. أخطاء شائعة ومصائد ⚠️

| الخطأ | لماذا يحدث؟ | النتيجة الكارثية |
|---|---|---|
| **استخدام نموذج استدلال طويل لكل الاستعلامات بلا تمييز** | الانبهار بالأداء المرتفع في Benchmarks | تكلفة وزمن استجابة مرتفعان بلا داعٍ لـ90% من الطلبات الفعلية البسيطة |
| **الوثوق الكامل بسلسلة التفكير كـ"تفسير" دقيق لقرار النموذج** | افتراض أن ما يُكتب هو بالضبط ما "يُفكر" فيه النموذج | قرارات أمان/حوكمة خاطئة مبنية على تفسير قد لا يعكس الواقع الداخلي |
| **تقييم Process Reward Model فقط على النتيجة النهائية** | تبسيط غير مقصود يُفقد جوهر الفكرة | فقدان القدرة على اكتشاف "الحظ" (إجابة صحيحة بمنطق خاطئ) |
| **تجاهل تكلفة Best-of-N الحقيقية (N استدعاءات متوازية)** | التركيز فقط على تحسن الدقة | فاتورة حوسبة مضاعفة N مرة دون تخطيط ميزانية مسبق |
| **محاولة تطبيق GRPO دون بنية تحتية كافية للتوليد المتوازي السريع** | الانبهار بالورقة البحثية دون تقييم الجاهزية الهندسية | عنق زجاجة حاد في سرعة التدريب (توليد G عينات لكل خطوة مكلف جدًا) |
| **الخلط بين "نموذج استدلال" و"نموذج أكبر حجمًا"** | افتراض أن القدرة الجديدة تتطلب حتمًا نموذجًا ضخمًا | تفويت فرصة استخدام نماذج أصغر مع استدلال أطول، وهو غالبًا أكفأ اقتصاديًا |

---

## 7. جدول مقارنة: استراتيجيات Test-Time Compute ⚖️

| الاستراتيجية | التحسن في الدقة | التكلفة الإضافية | الحاجة لإعادة تدريب | الأنسب لـ |
|---|---|---|---|---|
| **Chain-of-Thought (Prompting فقط)** | متوسط | منخفضة | لا | تحسين سريع بدون استثمار هندسي |
| **Self-Consistency (تصويت عدة عينات)** | متوسط-جيد | متوسطة (N استدعاءات) | لا | تحسين فوري دون تدريب، مسائل حسابية |
| **Best-of-N + PRM** | جيد-ممتاز | عالية (N استدعاءات + تقييم) | لا (فقط PRM) | تطبيقات تتحمل زمن استجابة أعلى |
| **MCTS (Monte Carlo Tree Search)** | ممتاز | عالية جدًا | لا (فقط PRM) | مسائل معقدة جدًا بخطوات متفرعة واضحة |
| **RL على سلاسل تفكير طويلة (o1/R1)** | الأعلى | عالية جدًا وقت الاستدلال | نعم (تدريب كامل) | نماذج إنتاجية عامة الغرض عالية القدرة |

---

## 8. Checklist أفضل الممارسات ✅

- [ ] توجيه استعلامات بسيطة لنماذج سريعة، واستعلامات معقدة فقط لنماذج استدلال طويل (عبر Cascading من الفصل 64)
- [ ] عدم افتراض أن سلسلة التفكير الظاهرة هي بالضرورة "التفسير الحقيقي" لقرار النموذج في سياقات حساسة (أمان، قانونية)
- [ ] قياس تكلفة Tokens الفعلية المُستهلكة في التفكير الداخلي، وليس فقط المُخرج النهائي الظاهر للمستخدم
- [ ] اختبار نماذج الاستدلال على بيانات خاصة بنطاقك، وليس فقط الاعتماد على نتائج Benchmarks العامة المنشورة
- [ ] مراقبة ظاهرة "فرط التفكير" (Overthinking) التي تُهدر موارد على أسئلة بسيطة
- [ ] إذا استخدمت Best-of-N، احسب التكلفة الفعلية لـ N استدعاءات متوازية في ميزانيتك مسبقًا
- [ ] فهم الفرق بين Outcome Reward Model (يُقيّم فقط النتيجة) وProcess Reward Model (يُقيّم كل خطوة) واختيار المناسب لمهمتك

---

## 9. أسئلة مقابلات شائعة 🎯

**س1: ما الفرق الجوهري بين Train-Time Compute Scaling وTest-Time Compute Scaling؟**
> **الإجابة النموذجية:** Train-Time Scaling (كما في Chinchilla Laws) يُحسّن الأداء عبر زيادة عدد المعاملات وحجم بيانات التدريب — تكلفة ثابتة تُدفع مرة واحدة عند التدريب، لكن تكلفة الاستدلال لكل طلب تبقى ثابتة بعدها. Test-Time Compute Scaling يُحسّن الأداء عبر السماح للنموذج "بالتفكير" أو "البحث" لوقت أطول أثناء الاستدلال نفسه لكل طلب على حدة — هذا يعني تكلفة استدلال **متغيرة** حسب صعوبة السؤال، لكنه يُحقق أحيانًا تحسنًا في الدقة يفوق ما يُحققه تكبير النموذج نفسه بتكلفة إجمالية أقل.

**س2: اشرح لماذا استخدمت DeepSeek-R1 خوارزمية GRPO بدل PPO التقليدي، وما الفائدة العملية؟**
> **الإجابة النموذجية:** PPO التقليدي يتطلب Value Model منفصل (بحجم مشابه تقريبًا للنموذج الأساسي) لتقدير القيمة المتوقعة لكل حالة، مما يُضاعف تقريبًا متطلبات الذاكرة والحوسبة أثناء RL. GRPO يتجاوز هذه الحاجة عبر توليد مجموعة (Group) من الإجابات لنفس السؤال، وحساب "الميزة" (Advantage) بالمقارنة النسبية الإحصائية (الانحراف عن متوسط المجموعة) بدلًا من الاعتماد على نموذج قيمة مُتعلَّم منفصل. هذا وفّر موارد حسابية كبيرة لـ DeepSeek، وهو أحد أسباب كفاءتهم التدريبية المُعلنة مقارنة بنهج PPO الأثقل.

**س3: لماذا تُستخدم دالة Min لتجميع تقييمات الخطوات في Process Reward Models بدل المتوسط؟**
> **الإجابة النموذجية:** لأن الاستدلال المنطقي سلسلة مترابطة — إذا كانت إحدى الخطوات خاطئة، فإن كل الاستنتاجات اللاحقة المبنية عليها تصبح غير موثوقة بغض النظر عن جودة باقي الخطوات. استخدام المتوسط قد "يُخفي" خطوة واحدة سيئة وسط عدة خطوات جيدة، بينما Min يعكس بدقة أكبر مبدأ "السلسلة بقوة أضعف حلقاتها"، وهو ما أثبتته تجريبيًا ورقة "Let's Verify Step by Step" من OpenAI.

**س4: ما هي "ظاهرة الإيقاظ" (Emergent Behavior) التي لوحظت في DeepSeek-R1-Zero، ولماذا كانت مفاجئة بحثيًا؟**
> **الإجابة النموذجية:** في R1-Zero، تم تدريب النموذج عبر RL مباشرة بمكافأة بسيطة جدًا (هل الإجابة النهائية صحيحة؟) **دون** أي SFT أولي أو أمثلة بشرية موضحة لكيفية "التفكير". المفاجأة أن النموذج طوّر تلقائيًا سلوكيات استدلال معقدة مثل التراجع عن مسار خاطئ ومراجعته (Self-Reflection) و"لحظات Aha" حيث يُعيد النموذج تقييم حله فجأة — هذه السلوكيات لم تُصمَّم أو تُدرَّس يدويًا، بل **ظهرت تلقائيًا** كنتيجة طبيعية لتحسين دالة المكافأة عبر RL، مما يدعم فرضية أن قدرات الاستدلال المعقدة يمكن أن "تنبثق" من حوافز بسيطة بما يكفي.

**س5: متى تختار Best-of-N بدل تدريب نموذج كامل بـ RL على نمط o1/R1؟**
> **الإجابة النموذجية:** Best-of-N مناسب عندما: (1) لا تملك الموارد الهندسية/الحسابية الضخمة اللازمة لتدريب RL كامل (يتطلب بنية تحتية توليد متوازية ضخمة وخبرة RL متخصصة)، (2) تحتاج حلًا سريعًا قابلًا للتطبيق فورًا على نموذج موجود دون إعادة تدريب، (3) نطاق تطبيقك محدود بما يكفي ليُبنى له Process Reward Model بسيط وموثوق. أما RL الكامل فهو الخيار الأمثل عندما تملك الموارد لبناء نموذج عام الغرض عالي القدرة يُستخدم على نطاق واسع، حيث الاستثمار الأولي الضخم يُبرَّر بالاستخدام المتكرر لاحقًا بتكلفة استدلال أقل نسبيًا لكل استعلام مقارنة بـ Best-of-N في كل مرة.

---

## 10. تمرين عملي 🧪

**المهمة:** ابنِ نظام **Adaptive Test-Time Compute** بسيطًا يقرر ديناميكيًا "كم من الوقت يجب أن يُفكر النموذج" بناءً على صعوبة السؤال المُقدَّرة مسبقًا:

1. صمّم مصنّف صعوبة أولي بسيط (Rule-based أو نموذج صغير) يُقدّر: هل هذا السؤال "بسيط" (إجابة مباشرة كافية)، "متوسط" (يحتاج CoT واحد)، أم "معقد" (يحتاج Best-of-N أو تفكير RL طويل)؟
2. اربط كل مستوى صعوبة بميزانية `max_tokens` وعدد عينات `N` مختلفة.
3. اختبر النظام على مجموعة من 20 سؤالًا متنوعة الصعوبة من تصميمك، وقارن التكلفة الإجمالية مقابل نظام "يستخدم نفس الاستراتيجية الثابتة لكل الأسئلة" (إما دائمًا بسيط أو دائمًا معقد).
4. (تحدٍّ إضافي) طبّق فكرة "**مؤشر التوقف المبكر**" (Early Stopping Signal): إذا توصّل النموذج لنفس الإجابة في أول عينتين من أصل N مخطط لها، توقف فورًا عن توليد باقي العينات لتوفير التكلفة، بدل الانتظار لتوليد N كاملة دائمًا.

---

## 11. جسر للفصل التالي 🔗

لقد اكتشفنا كيف يُمكن للنماذج أن "تُفكر لوقت أطول" لحل مسألة واحدة بعمق أكبر. لكن سؤالًا مختلفًا تمامًا يطرح نفسه الآن: ماذا لو كانت المشكلة ليست "عمق التفكير" بل **"حجم المعلومات" التي يجب على النموذج استيعابها دفعة واحدة؟** تخيّل نموذجًا يحتاج قراءة كتاب كامل، أو قاعدة كود برمجي ضخمة، أو ساعات من تسجيل فيديو، قبل أن يُجيب على سؤال واحد. هذا يقودنا مباشرة للفصل القادم: **السياق الطويل جدًا (Very Long Context)**، حيث سنستكشف كيف تمكّنت نماذج مثل Gemini 1.5/2.0 من التعامل مع ملايين الـ Tokens في نافذة سياق واحدة، وتقنيات مثل Ring Attention التي جعلت ذلك ممكنًا حسابيًا.

---

## 12. مراجع للتعمّق 📚

- **OpenAI — "Learning to Reason with LLMs" (o1 System Card)** (2024) — التقرير التقني الرسمي لنموذج o1 وفلسفة Test-Time Compute.
- **DeepSeek-AI — "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"** (arXiv:2501.12948) — الورقة البحثية الكاملة التي كشفت تفاصيل GRPO وR1-Zero وR1.
- **Lightman, H. et al. — "Let's Verify Step by Step"** (OpenAI, arXiv:2305.20050) — الورقة التأسيسية لـ Process Reward Models مقابل Outcome Reward Models.
- **Snell, C. et al. — "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Parameters"** (arXiv:2408.03314) — التحليل الرياضي الدقيق لمفاضلة Test-Time مقابل Train-Time Compute.

==========================================================================================================================

---

- **تجربة Python:** [`chapter_65.py`](../../../book_code/examples/chapters/chapter_65.py)
- **دفتر تفاعلي:** [`chapter_65.ipynb`](../../../book_code/notebooks/chapters/chapter_65.ipynb)
