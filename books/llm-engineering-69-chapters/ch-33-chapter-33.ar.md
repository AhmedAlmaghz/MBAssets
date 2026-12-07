# <span class="chapter-number">33 / 69</span> الفصل 33: هندسة الأوامر (Prompt Engineering) {#chapter-33 .chapter-title}

![خريطة الفصل 33: الفصل 33: هندسة الأوامر (Prompt Engineering)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-33.svg){.mind-map}

![مخطط مفاهيم الفصل 33: الفصل 33: هندسة الأوامر (Prompt Engineering)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-33.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

انتهينا للتو من فصل كامل قارن بين RAG وLoRA وContinued Pretraining وMerging وDistillation — خمس تقنيات، كل واحدة تتطلب بيانات، حوسبة، وقتًا، وخبرة هندسية. والآن، تخيّل معي هذا الموقف:

مهندس يقضي أسبوعين يجمع بيانات، يضبط Hyperparameters، يدرّب LoRA Adapter على مهمة تصنيف نصوص... ليكتشف في النهاية أن زميلته حلّت **نفس المهمة بدقة مماثلة** في عشر دقائق، فقط بكتابة Prompt أذكى يتضمّن ثلاثة أمثلة محلولة (Few-shot) وجملة واحدة تطلب من النموذج "فكّر خطوة بخطوة قبل الإجابة".

هل هذا يعني أن كل ما تعلمناه في الفصول الخمسة الماضية كان عبئًا غير ضروري؟ بالطبع لا — لكنه يعني شيئًا أهم: **أرخص سطر في معادلة التكلفة الكاملة لهندسة LLM هو السطر الذي لم تكتبه بعد: الـ Prompt نفسه.**

السؤال الذي يطرحه كل مدير تقني ذكي قبل الموافقة على أي ميزانية تدريب هو: *"هل جرّبنا تحسين الـ Prompt أولًا؟"* وإذا كانت إجابتك "لا"، فأنت على الأرجح تُنفق مالًا وجهدًا على حل مشكلة ربما لم تكن موجودة أصلًا.

لكن هندسة الأوامر ليست "كتابة جملة لطيفة والتمني بالتوفيق". إنها **تخصص هندسي له أسسه النظرية، بنياته القابلة لإعادة الاستخدام، وأنماط فشل متكررة يمكن تجنّبها بمنهجية**. هذا الفصل سيأخذك من "لماذا يعمل الـ Prompting أصلًا من الناحية الرياضية؟" إلى بناء نظام إنتاجي كامل لاختبار وتحسين الأوامر برمجيًا.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الحدسية: لماذا يستجيب النموذج لمجرد "طلبك" له؟

هنا سؤال يستحق التوقف عنده: النموذج لم يُدرَّب مطلقًا على "اتبع هذا التعليمات بالضبط" كمهمة منفصلة في Pretraining الأساسي (قبل Instruction Tuning على الأقل). فكيف إذن يفهم طلبك حين تكتب "لخّص هذا النص في ثلاث نقاط"؟

الإجابة الحدسية: النموذج خلال التدريب على كميات هائلة من النصوص البشرية، رأى **ملايين الأنماط** التي فيها تعليمات تتبعها استجابات (منتديات أسئلة وأجوبة، كتب تعليمية، محادثات، وثائق). حين يرى في سياقك نمط "تعليمة → ثم شيء يشبه بداية استجابة"، فإنه يُكمل النمط الأكثر احتمالًا إحصائيًا بناءً على كل ما رآه من أنماط مشابهة. الـ Prompt الجيد إذن هو **محاولة لإيجاد المنطقة الصحيحة في "فضاء الأنماط" التي تعلّمها النموذج**، وتوجيهه نحوها بأقل غموض ممكن.

### 🟡 الطبقة الآلية: In-Context Learning كاستدلال بايزي ضمني

لماذا يتحسّن أداء النموذج حين تعطيه أمثلة (Few-shot) بدل وصف المهمة فقط (Zero-shot)؟ إحدى أقوى الأطر النظرية لفهم هذا جاءت من ورقة Xie et al. (2022) "An Explanation of In-Context Learning as Implicit Bayesian Inference"، والتي تقترح النموذج التالي:

النموذج اللغوي خلال Pretraining تعلّم توزيعًا احتماليًا على "المهام" الضمنية θ الموجودة في بيانات التدريب (كل "مهمة" هي نمط توليد نص معين: ترجمة، تلخيص، تصنيف مشاعر، إلخ). حين تعطيه أمثلة Few-shot (x₁, y₁), ..., (xₖ, yₖ) في الـ Prompt، فإن النموذج فعليًا يحسب (بشكل ضمني غير صريح):


> **p(y|x, x₁, y₁, …, xₖ, yₖ) = ∫p(y|x, θ)p(θ|x₁, y₁, …, xₖ, yₖ)dθ**


بمعنى آخر: كل مثال في الـ Prompt يعمل كدليل (Evidence) يُحدِّث اعتقاد النموذج الضمني حول "أي مهمة θ أنا بصدد حلّها الآن؟". كلما زادت الأمثلة، كلما ضاق التوزيع p(θ|context) حول المهمة الصحيحة الفعلية، وكلما كانت تنبؤات y أدق.

هذا يُفسّر ملاحظات تجريبية مهمة:
- لماذا الأمثلة **المتنوعة وغير الغامضة** أفضل من الأمثلة المتشابهة جدًا (تُحدِّث θ بشكل أوضح)
- لماذا **ترتيب** الأمثلة يؤثر (Lu et al. 2022 "Fantastically Ordered Prompts") — لأن النموذج يُحدِّث تدريجيًا، والأمثلة الأخيرة لها تأثير Recency أقوى
- لماذا حتى أمثلة بتسميات (Labels) عشوائية خاطئة أحيانًا **لا تُفسد الأداء كثيرًا** (Min et al. 2022) — لأن الأهم هو الشكل/التوزيع الإحصائي للمهمة لا صحة كل تسمية فرديًا

### 🔴 التعمّق: فرضية Induction Heads

على المستوى الميكانيكي داخل الشبكة، ورقة Olsson et al. (2022) من Anthropic "In-context Learning and Induction Heads" تقترح آلية محدّدة: رؤوس انتباه خاصة (Induction Heads) تتعلّم نمط "إذا رأيتُ التسلسل [A][B] سابقًا في السياق، وأرى [A] الآن، توقّع [B] تاليًا". هذه الرؤوس تتشكّل مبكرًا أثناء التدريب وتُفسّر جزءًا كبيرًا من قدرة النماذج على "النسخ النمطي" من السياق، وهي اللبنة الأساسية التي تُبنى عليها قدرة Few-shot Learning الأكبر.

رياضيًا، رأس Induction Head النموذجي يحسب نمط انتباه يُقارب:


> **Attention(Qᵢ, Kⱼ)∝1[tokenⱼ = tokenᵢ] · (القيمة التي تلتtokenⱼسابقًا)**


هذا يُفسّر لماذا إعادة نفس الكلمة المفتاحية بدقة في أمثلتك Few-shot (بدل مرادفات مختلفة في كل مرة) غالبًا يُحسّن الأداء — النموذج حرفيًا "يبحث" عن تطابقات نصية حرفية ليُكمل النمط.

### 🟡 الأنماط الأساسية: من Zero-shot إلى ReAct

الآن لننتقل للتقنيات العملية، كل واحدة بنيت على فهم نظري معين:

**Zero-shot:** تصف المهمة فقط دون أمثلة. يعمل جيدًا مع النماذج الكبيرة المُدرَّبة جيدًا على Instruction Tuning (الفصل القادم سنرى كيف تُبنى هذه القدرة فعليًا عبر RLHF/DPO).

**Few-shot (In-Context Learning):** إضافة 2-10 أمثلة محلولة قبل السؤال الفعلي، كما شرحنا رياضيًا أعلاه.

**Chain-of-Thought (CoT):** بدل أن تطلب الإجابة مباشرة، تطلب من النموذج "التفكير بصوت عالٍ" خطوة بخطوة قبل الإجابة النهائية. ورقة Wei et al. (2022) "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" أظهرت قفزات هائلة في الدقة (من ~18% إلى ~57% على GSM8K لنموذج PaLM 540B) لمجرد إضافة خطوات وسيطة من التفكير.

لماذا يعمل هذا؟ لأن توليد النص ذاته **تسلسلي وسببي (Autoregressive)**: كل توكن يعتمد على التوكنات السابقة. حين تطلب من النموذج "القفز مباشرة للإجابة"، فإنه يحاول حساب إجابة معقدة في "خطوة حسابية واحدة" (Forward pass واحد لكل توكن)، بينما حين تسمح له بكتابة خطوات وسيطة، فإنك فعليًا **تمنحه ذاكرة عمل خارجية (External Working Memory)** مكتوبة في السياق، يستطيع البناء عليها تدريجيًا بدل الاعتماد فقط على القدرة الحسابية الداخلية لطبقة واحدة.

**Zero-shot CoT:** اكتشاف مذهل من Kojima et al. (2022): مجرد إضافة الجملة **"Let's think step by step"** دون أي أمثلة إطلاقًا، تُحسّن الدقة بشكل كبير مقارنة بـ Zero-shot العادي. هذا يُظهر أن القدرة على التفكير التدريجي موجودة أصلًا كامنة في النموذج من Pretraining، والمشكلة فقط هي "تفعيلها" بالصياغة الصحيحة.

**Self-Consistency:** بدل توليد إجابة واحدة بـ Temperature منخفض، نولّد عدة مسارات تفكير مستقلة (CoT) بـ Temperature أعلى، ثم نأخذ **الإجابة الأكثر تكرارًا (Majority Vote)** بينها (Wang et al. 2022). الحدس: المسارات الصحيحة للوصول لنفس الإجابة الصحيحة أكثر تنوعًا من المسارات الخاطئة، فالتصويت الأغلبي يُصفّي الضوضاء.

**Tree-of-Thought (ToT):** توسيع لـ CoT حيث بدل مسار تفكير خطي واحد، يُبنى شجرة من الاحتمالات الجزئية، يُقيَّم كل فرع، ويُستكشف الواعد منها فقط (بحث شبيه بـ BFS/DFS)، مناسب للمسائل التي تحتاج تخطيطًا واستكشافًا (Yao et al. 2023).

**ReAct (Reasoning + Acting):** يدمج التفكير مع استدعاء أدوات خارجية (بحث ويب، آلة حاسبة، قاعدة بيانات) في حلقة تكرارية: فكّر → تصرّف (استدعِ أداة) → لاحظ النتيجة → فكّر مجددًا (Yao et al. 2022). هذا هو الأساس النظري لكل أنظمة الوكلاء (Agents) التي سنتعمّق فيها لاحقًا في الجزء العاشر.

## 4. مثال محلول End-to-End: بناء نظام هندسة أوامر إنتاجي

لنبنِ نظامًا برمجيًا كاملًا يطبّق كل هذه الأنماط، قابلًا للاستخدام مع أي نموذج محلي عبر `transformers`.

```python
"""
نظام هندسة الأوامر الشامل
Python 3.13+ | PyTorch | HuggingFace Transformers
"""

from __future__ import annotations
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import Counter
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ------------------------------------------------------------------
# 1) واجهة موحّدة لأي نموذج لغوي (Abstraction Layer)
# ------------------------------------------------------------------

class LLMClient(ABC):
    """واجهة موحّدة تفصل منطق هندسة الأوامر عن تفاصيل النموذج المُستخدَم."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        num_return_sequences: int = 1,
    ) -> list[str]:
        ...


class HFLocalClient(LLMClient):
    """تطبيق فعلي باستخدام نموذج محلي من HuggingFace."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        num_return_sequences: int = 1,
    ) -> list[str]:
        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)

        do_sample = temperature > 0.0
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=max(temperature, 1e-4),
                top_p=0.95 if do_sample else None,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        results = []
        for out in outputs:
            generated = out[input_ids.shape[-1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            results.append(text.strip())
        return results


# ------------------------------------------------------------------
# 2) بنية الـ Prompt المحترف: عناصر قابلة للتركيب
# ------------------------------------------------------------------

@dataclass
class FewShotExample:
    """مثال واحد محلول يُستخدم في In-Context Learning."""
    input_text: str
    reasoning: str | None = None   # خطوات التفكير (للـ CoT)
    output_text: str = ""


@dataclass
class PromptSpec:
    """المواصفة الكاملة لأي Prompt — تفصل المحتوى عن طريقة العرض."""
    system_instruction: str
    task_description: str
    examples: list[FewShotExample] = field(default_factory=list)
    use_cot: bool = False
    output_format_hint: str | None = None


class PromptBuilder:
    """يُحوّل PromptSpec إلى نص Prompt فعلي جاهز للإرسال للنموذج."""

    COT_TRIGGER = "لنفكّر في هذا خطوة بخطوة قبل الوصول للإجابة النهائية."

    @staticmethod
    def build(spec: PromptSpec, query: str) -> str:
        parts: list[str] = []

        # 1. التعليمة النظامية
        parts.append(f"### التعليمات\n{spec.system_instruction}\n")

        # 2. وصف المهمة
        parts.append(f"### المهمة\n{spec.task_description}\n")

        # 3. الأمثلة (Few-shot)
        if spec.examples:
            parts.append("### أمثلة محلولة")
            for i, ex in enumerate(spec.examples, 1):
                parts.append(f"\nمثال {i}:")
                parts.append(f"السؤال: {ex.input_text}")
                if spec.use_cot and ex.reasoning:
                    parts.append(f"التفكير: {ex.reasoning}")
                parts.append(f"الإجابة: {ex.output_text}")
            parts.append("")

        # 4. تنسيق المخرجات المطلوب
        if spec.output_format_hint:
            parts.append(f"### تنسيق الإجابة المطلوب\n{spec.output_format_hint}\n")

        # 5. السؤال الفعلي
        parts.append("### الآن حلّ هذا السؤال")
        parts.append(f"السؤال: {query}")

        if spec.use_cot:
            parts.append(f"التفكير: {PromptBuilder.COT_TRIGGER}")
        else:
            parts.append("الإجابة:")

        return "\n".join(parts)


# ------------------------------------------------------------------
# 3) استخراج الإجابة النهائية من مخرجات CoT
# ------------------------------------------------------------------

def extract_final_answer(generated_text: str) -> str:
    """
    يبحث عن نمط 'الإجابة النهائية: X' أو آخر رقم/جملة في النص.
    هذا جزء حسّاس عمليًا — استخراج إجابة موثوق من نص حر هو تحدٍّ هندسي حقيقي.
    """
    match = re.search(r"الإجابة النهائية\s*[:：]\s*(.+)", generated_text)
    if match:
        return match.group(1).strip().split("\n")[0]

    # fallback: آخر رقم في النص (مفيد لمسائل رياضية)
    numbers = re.findall(r"-?\d+\.?\d*", generated_text)
    if numbers:
        return numbers[-1]

    return generated_text.strip().split("\n")[-1]


# ------------------------------------------------------------------
# 4) Self-Consistency: تصويت على مسارات تفكير متعددة
# ------------------------------------------------------------------

class SelfConsistencyEngine:
    """ينفّذ Self-Consistency: توليد عدة إجابات بـ Temperature > 0، ثم التصويت."""

    def __init__(self, client: LLMClient, num_samples: int = 5, temperature: float = 0.7):
        self.client = client
        self.num_samples = num_samples
        self.temperature = temperature

    def solve(self, prompt: str, max_new_tokens: int = 300) -> dict:
        raw_outputs = self.client.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=self.temperature,
            num_return_sequences=self.num_samples,
        )

        answers = [extract_final_answer(o) for o in raw_outputs]
        vote_counts = Counter(answers)
        majority_answer, majority_count = vote_counts.most_common(1)[0]

        return {
            "final_answer": majority_answer,
            "confidence": majority_count / self.num_samples,
            "all_answers": answers,
            "all_reasoning_paths": raw_outputs,
            "vote_distribution": dict(vote_counts),
        }
```

الآن لنطبّق هذا النظام على مسألة حسابية كلاسيكية تُظهر الفرق الجوهري بين الأنماط الأربعة الأساسية:

```python
# ------------------------------------------------------------------
# مثال End-to-End: مسألة رياضية تتطلب استدلالًا متعدد الخطوات
# ------------------------------------------------------------------

QUESTION = (
    "اشترى أحمد 3 صناديق من التفاح، كل صندوق يحتوي على 24 تفاحة. "
    "باع ثلث الكمية الكلية في اليوم الأول، ثم باع 15 تفاحة إضافية في اليوم الثاني. "
    "كم تفاحة تبقّت لديه؟"
)

client = HFLocalClient(model_name="Qwen/Qwen2.5-1.5B-Instruct")

# --- 1) Zero-shot: بلا أمثلة وبلا تفكير صريح ---
zero_shot_spec = PromptSpec(
    system_instruction="أنت مساعد رياضي دقيق.",
    task_description="أجب عن السؤال التالي مباشرة برقم واحد فقط.",
    use_cot=False,
)
zs_prompt = PromptBuilder.build(zero_shot_spec, QUESTION)
zs_output = client.generate(zs_prompt, temperature=0.0)[0]
print("=== Zero-shot ===")
print(zs_output)
print(f"الإجابة المستخرجة: {extract_final_answer(zs_output)}\n")

# --- 2) Zero-shot CoT: فقط إضافة "لنفكر خطوة بخطوة" ---
zero_cot_spec = PromptSpec(
    system_instruction="أنت مساعد رياضي دقيق.",
    task_description="أجب عن السؤال التالي، واذكر الإجابة النهائية بصيغة: 'الإجابة النهائية: X'",
    use_cot=True,
)
zc_prompt = PromptBuilder.build(zero_cot_spec, QUESTION)
zc_output = client.generate(zc_prompt, temperature=0.0)[0]
print("=== Zero-shot CoT ===")
print(zc_output)
print(f"الإجابة المستخرجة: {extract_final_answer(zc_output)}\n")

# --- 3) Few-shot CoT: مع أمثلة محلولة توضح أسلوب التفكير المطلوب ---
few_shot_examples = [
    FewShotExample(
        input_text="لدى سارة 5 صناديق، كل صندوق فيه 10 أقلام. استخدمت 12 قلمًا. كم تبقى؟",
        reasoning=(
            "العدد الكلي = 5 × 10 = 50 قلمًا. "
            "بعد الاستخدام = 50 - 12 = 38 قلمًا."
        ),
        output_text="الإجابة النهائية: 38",
    ),
    FewShotExample(
        input_text="مصنع ينتج 200 قطعة يوميًا. باع نصف الإنتاج في يوم، ثم 30 قطعة إضافية. كم تبقى؟",
        reasoning=(
            "نصف الإنتاج المباع = 200 ÷ 2 = 100 قطعة. "
            "المتبقي بعد البيع الأول = 200 - 100 = 100. "
            "المتبقي بعد البيع الثاني = 100 - 30 = 70 قطعة."
        ),
        output_text="الإجابة النهائية: 70",
    ),
]

few_shot_cot_spec = PromptSpec(
    system_instruction="أنت مساعد رياضي دقيق يحل المسائل خطوة بخطوة.",
    task_description="اتبع أسلوب الأمثلة التالية في التفكير، ثم اذكر الإجابة النهائية بنفس الصيغة.",
    examples=few_shot_examples,
    use_cot=True,
    output_format_hint="الإجابة النهائية: <رقم فقط>",
)
fc_prompt = PromptBuilder.build(few_shot_cot_spec, QUESTION)
fc_output = client.generate(fc_prompt, temperature=0.0)[0]
print("=== Few-shot CoT ===")
print(fc_output)
print(f"الإجابة المستخرجة: {extract_final_answer(fc_output)}\n")

# --- 4) Self-Consistency: توليد 5 مسارات تفكير والتصويت ---
sc_engine = SelfConsistencyEngine(client, num_samples=5, temperature=0.7)
sc_result = sc_engine.solve(fc_prompt)
print("=== Self-Consistency (5 عيّنات) ===")
print(f"الإجابة النهائية (تصويت الأغلبية): {sc_result['final_answer']}")
print(f"مستوى الثقة: {sc_result['confidence']:.0%}")
print(f"توزيع الأصوات: {sc_result['vote_distribution']}")
```

**الإجابة الصحيحة لهذه المسألة:** $3 \times 24 = 72$ تفاحة، باع الثلث = 24، تبقّى 48، ثم باع 15 إضافية، فتبقّى 33 تفاحة.

ما ستلاحظه عمليًا عند تشغيل هذا الكود (النتائج تختلف حسب النموذج المستخدَم، لكن النمط العام ثابت تجريبيًا عبر عشرات الدراسات): **Zero-shot** غالبًا يُخطئ أو يُعطي رقمًا دون منطق واضح يمكن تدقيقه. **Zero-shot CoT** يتحسّن ملحوظًا لمجرد إضافة جملة التفكير. **Few-shot CoT** الأكثر دقة لأنه يُقلّد بنية حل واضحة بخطوات مشابهة. و**Self-Consistency** يضيف طبقة أمان إضافية: حتى لو أخطأ مسار تفكير واحد بسبب خطأ حسابي عشوائي، الأغلبية تُصحّح ذلك.

### بناء حلقة ReAct مبسّطة

لنختم المثال العملي ببناء نمط **ReAct** الذي يُشكّل أساس الوكلاء (Agents)، حيث يستطيع النموذج استدعاء أداة حقيقية (آلة حاسبة) بدل الاعتماد فقط على حسابه الداخلي غير الموثوق دائمًا:

```python
# ------------------------------------------------------------------
# 5) ReAct: تفكير + فعل (استدعاء أدوات خارجية)
# ------------------------------------------------------------------

import ast
import operator


def safe_calculator(expression: str) -> str:
    """آلة حاسبة آمنة تدعم العمليات الأساسية فقط (لا eval() خطير)."""
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](_eval(node.operand))
        raise ValueError("تعبير غير مدعوم")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree.body))
    except Exception as e:
        return f"خطأ في الحساب: {e}"


REACT_SYSTEM_PROMPT = """أنت وكيل يحل المسائل باستخدام نمط التفكير والفعل.
في كل خطوة اكتب بالضبط أحد الأنماط التالية:

Thought: <تفكيرك في الخطوة التالية>
Action: calculator[<تعبير حسابي>]

أو إذا وصلت للإجابة النهائية:
Thought: <تفكيرك الأخير>
Final Answer: <الرقم النهائي فقط>

لا تكتب أي شيء آخر غير هذه الأنماط."""


def run_react_loop(client: LLMClient, question: str, max_steps: int = 5) -> str:
    """حلقة ReAct: فكّر → نفّذ أداة → لاحظ → كرّر حتى الوصول لإجابة نهائية."""
    transcript = f"{REACT_SYSTEM_PROMPT}\n\nQuestion: {question}\n"

    for step in range(max_steps):
        output = client.generate(transcript, max_new_tokens=150, temperature=0.0)[0]
        transcript += output + "\n"
        print(f"--- خطوة {step + 1} ---\n{output}\n")

        final_match = re.search(r"Final Answer\s*[:：]\s*(.+)", output)
        if final_match:
            return final_match.group(1).strip()

        action_match = re.search(r"Action\s*[:：]\s*calculator\[(.+?)\]", output)
        if action_match:
            expression = action_match.group(1)
            observation = safe_calculator(expression)
            transcript += f"Observation: {observation}\n"
            print(f"Observation: {observation}\n")

    return "لم يتم الوصول لإجابة نهائية ضمن الحد الأقصى من الخطوات"


# تشغيل الحلقة على نفس المسألة
final = run_react_loop(client, QUESTION)
print(f"\n🎯 الإجابة النهائية من ReAct: {final}")
```

هذا النمط — تفكير يُنتج فعلًا، فعل يُنتج ملاحظة، ملاحظة تُغذّي تفكيرًا جديدًا — هو بالضبط القلب النابض لكل أنظمة الوكلاء الحديثة التي سنفصّلها بعمق في الجزء العاشر من الكتاب.

## 5. 💡 نصائح وحيل عملية

- **كن صريحًا جدًا بشأن تنسيق المخرجات.** لا تقل "أجب بإيجاز"، قل "أجب بـ JSON بالضبط بهذا الشكل: `{"answer": ...}`". الغموض في التعليمات = غموض في المخرجات.
- **ضع الأمثلة الأكثر تشابهًا مع سؤالك الفعلي في النهاية (Recency Effect).** ترتيب الأمثلة يؤثر فعليًا على الدقة، كما أثبتت دراسة Lu et al. 2022.
- **استخدم Delimiters واضحة** (مثل `###` أو `"""`) لفصل أقسام الـ Prompt (التعليمات، الأمثلة، السؤال) — هذا يقلّل الالتباس بشكل كبير خصوصًا مع نصوص طويلة.
- **اطلب من النموذج "فكّر أولًا ثم أجب"، لا "أجب ثم برّر".** الترتيب السببي يهم بسبب الطبيعة التسلسلية للتوليد — إجابة مكتوبة أولًا لا يمكن للنموذج "التراجع" عنها لاحقًا حتى لو اكتشف خطأ أثناء التبرير.
- **للمهام الحرجة (طبية، مالية، قانونية)، استخدم Self-Consistency دائمًا** حتى لو كلّف أضعافًا من زمن الاستدلال — الدقة الإضافية تستحق التكلفة في هذه السياقات.
- **اختبر حساسية الـ Prompt** بتغييرات طفيفة (إعادة صياغة، تبديل ترتيب الأمثلة) وقِس تباين الدقة — إذا كان التباين كبيرًا، فـ Prompt هش ويحتاج صياغة أكثر قوة (Robust).

## 6. ⚠️ أخطاء شائعة ومصائد

- **الاعتماد على CoT دون التحقق من صحة كل خطوة وسيطة.** النموذج قد يُنتج "تفكيرًا" يبدو منطقيًا لكنه يحتوي خطأ حسابيًا دقيقًا (Hallucinated Reasoning) يؤدي لإجابة خاطئة بثقة عالية — ظاهرة تُعرف بـ "Unfaithful Reasoning".
- **المبالغة في عدد الأمثلة Few-shot** دون داعٍ: بعد عدد معين (عادة 5-8 أمثلة جيدة)، العائد الإضافي يتناقص بسرعة بينما تكلفة التوكنز (Context Length) تزداد خطيًا.
- **نسيان أن النماذج المختلفة تستجيب لصياغات مختلفة بشكل متفاوت جدًا.** Prompt محسَّن لـ GPT-4 قد لا يعمل جيدًا إطلاقًا على نموذج مفتوح المصدر أصغر — Prompt Engineering ليست عالمية، بل يجب إعادة ضبطها لكل نموذج.
- **الخلط بين "الإجابة الواثقة" و"الإجابة الصحيحة".** نماذج اللغة تميل لتوليد نصوص بنبرة واثقة بغض النظر عن الدقة الفعلية، وCoT لا يحل هذه المشكلة جذريًا، فقط يقلّل احتمالها إحصائيًا.
- **تجاهل تكلفة التوكنز في الإنتاج.** Self-Consistency بخمس عيّنات تعني خمسة أضعاف تكلفة الاستدلال — قرار يجب أن يكون واعيًا بميزانية التشغيل لا افتراضيًا.
- **استخدام استخراج إجابة هش (Regex بسيط) في الإنتاج** دون معالجة حالات الفشل (النموذج لم يتبع التنسيق المطلوب) — يجب دائمًا وجود آلية Fallback واختبار شامل لحالات حافة.

## 7. ⚖️ جدول مقارنة أنماط الـ Prompting

| النمط | متى يُستخدم | التكلفة (توكنز/زمن) | تحسين الدقة النموذجي | القيد الأساسي |
|---|---|---|---|---|
| **Zero-shot** | مهام بسيطة وواضحة، نماذج مُدرَّبة جيدًا على Instructions | منخفضة جدًا | خط الأساس | ضعيف على الاستدلال متعدد الخطوات |
| **Few-shot** | مهام تحتاج توضيح الشكل/الأسلوب المطلوب | منخفضة-متوسطة | +10-30% عادة | يحتاج أمثلة ممثِّلة وعالية الجودة |
| **Zero-shot CoT** | استدلال بسيط دون أمثلة متاحة | منخفضة | +20-40% على مهام الاستدلال | أقل دقة من Few-shot CoT عادة |
| **Few-shot CoT** | استدلال معقد متعدد الخطوات (رياضيات، منطق) | متوسطة | الأعلى بين الأنماط الفردية | يحتاج أمثلة تفكير مصمَّمة بعناية |
| **Self-Consistency** | مهام حرجة تتطلب أعلى دقة ممكنة | عالية (×N من الاستدلال) | +5-15% إضافية فوق CoT | تكلفة حوسبة مضاعفة |
| **Tree-of-Thought** | مسائل تخطيط واستكشاف (ألغاز، تخطيط استراتيجي) | عالية جدًا | قوي جدًا لمسائل بحث الحلول | معقّد التنفيذ، بطيء |
| **ReAct** | مهام تحتاج معلومات/حسابات خارجية حقيقية | متوسطة-عالية (حلقات متعددة) | يحل مشاكل لا يستطيع LLM وحده حلها | يحتاج بنية تحتية لأدوات خارجية |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل التعليمات صريحة وغير قابلة لتفسيرين مختلفين؟
- [ ] هل حدّدت تنسيق المخرجات بدقة (مع مثال على الشكل المطلوب)؟
- [ ] هل جرّبت Zero-shot CoT قبل الانتقال لـ Few-shot (أرخص تدريجيًا)؟
- [ ] هل الأمثلة Few-shot متنوعة وتغطي حالات حافة محتملة؟
- [ ] هل اختبرت حساسية الـ Prompt بصياغات بديلة؟
- [ ] هل بنيت آلية Fallback لحالة فشل النموذج في اتباع التنسيق المطلوب؟
- [ ] هل قِست التوازن بين تكلفة Self-Consistency (إن استُخدمت) والدقة المُكتسَبة؟
- [ ] هل وثّقت إصدار الـ Prompt المُختبَر (Prompt Versioning) لتتبّع التغييرات عبر الزمن؟
- [ ] هل أجريت تقييمًا كمّيًا (ليس انطباعيًا فقط) على مجموعة اختبار (Test Set) حقيقية قبل النشر؟

## 9. 🎯 أسئلة مقابلات

**س1: لماذا تُحسّن إضافة "Let's think step by step" دقة النموذج دون أي تدريب إضافي؟**
> لأن النماذج اللغوية تولّد النص تسلسليًا (Autoregressive)، وكل توكن محسوب بتمريرة أمامية محدودة العمق الحسابي. حين تُجبر النموذج على كتابة خطوات وسيطة، فإنك تمنحه فعليًا "ذاكرة عمل خارجية" مكتوبة في السياق يستطيع الاعتماد عليها لحساب الخطوة التالية، بدل محاولة حساب إجابة معقدة في خطوة واحدة. هذا موثّق تجريبيًا في Wei et al. 2022 وKojima et al. 2022.

**س2: ما الفرق بين Few-shot Learning كما نفهمه في Prompting وFew-shot Learning الكلاسيكي في التعلم الآلي (مثل Meta-Learning)؟**
> في التعلم الآلي الكلاسيكي، Few-shot Learning يتضمّن تحديث فعلي لأوزان النموذج (ولو جزئيًا) بناءً على عدد قليل من الأمثلة، عادة عبر خوارزميات مثل MAML. أما في سياق LLMs، الـ Few-shot Prompting (In-Context Learning) **لا يُحدّث أي وزن إطلاقًا** — الأمثلة تظهر فقط في السياق المُدخَل وقت الاستدلال، والنموذج "يتعلّم" ضمنيًا من هذا السياق عبر آلية الانتباه، دون أي خطوة Backpropagation. هذا ما يجعله فوريًا ورخيصًا مقارنة بالتدريب الفعلي.

**س3: متى تختار Self-Consistency بدل زيادة عدد الأمثلة Few-shot؟**
> هذان حلّان لمشكلتين مختلفتين: زيادة الأمثلة تحسّن **فهم النموذج للمهمة المطلوبة** (توضيح θ في الإطار البايزي)، بينما Self-Consistency تُصفّي **الضوضاء العشوائية في عملية التوليد نفسها** (أخطاء حسابية عرضية حتى مع فهم صحيح للمهمة). إذا كان النموذج يخطئ بشكل منهجي متكرر (نفس الخطأ كل مرة)، فالمشكلة في فهم المهمة وتحتاج أمثلة أفضل. إذا كان الخطأ عشوائيًا متغيرًا بين المحاولات، فـ Self-Consistency هي الحل الأنسب.

**س4: كيف تتعامل مع نموذج لا يتبع تنسيق المخرجات المطلوب (مثلًا JSON) بشكل موثوق؟**
> عدة طبقات دفاع متكاملة: (1) أمثلة Few-shot توضّح التنسيق بدقة، (2) استخدام ميزات "Structured Output" أو "Function Calling" المدمجة في النماذج الحديثة (إن توفرت) بدل الاعتماد على اتباع التعليمات النصية فقط، (3) آلية Parsing مرنة مع Fallback (مثل استخراج أول كتلة JSON صحيحة من النص بدل افتراض أن الناتج كله JSON نقي)، (4) في الحالات الحرجة، استخدام مكتبات مثل Outlines أو Guidance التي تفرض بنية المخرجات على مستوى عملية فك التشفير (Decoding) نفسها، وهو موضوع سنتعمّق فيه في فصل استراتيجيات التوليد القادم.

**س5: هل Prompt Engineering سيبقى مهارة مطلوبة مع تطوّر النماذج لتصبح "أذكى" في فهم النوايا الغامضة؟**
> جزئيًا سيتغيّر شكلها لا أهميتها. النماذج الأحدث فعلًا أكثر تسامحًا مع صياغات غامضة، لكن هذا لا يُلغي الحاجة لهندسة الأوامر في الأنظمة الإنتاجية الحقيقية، لأن المطلوب هناك ليس فقط "فهم صحيح" بل **سلوك متّسق وقابل للتنبؤ عبر آلاف الاستعلامات المختلفة**، وهذا يتطلب صياغة دقيقة ومُختبَرة ممنهجة، تمامًا كما لا تُلغي لغات البرمجة عالية المستوى الحاجة لفهم عميق لكيفية كتابة كود نظيف وقابل للصيانة.

## 10. 🧪 تمرين عملي

**Mini-project: مختبر A/B لهندسة الأوامر**

1. اختر مجموعة بيانات تقييم بسيطة (مثلًا 20 مسألة من GSM8K أو أسئلة منطقية بالعربية تصنعها بنفسك)، وابنِ دالة `evaluate_prompt_strategy()` تُشغّل كل استراتيجية (Zero-shot, Zero-shot CoT, Few-shot CoT, Self-Consistency) على كامل المجموعة، وتحسب **الدقة (Accuracy)** لكل استراتيجية.

2. ارسم رسمًا بيانيًا (matplotlib) يقارن **الدقة مقابل تكلفة التوكنز الإجمالية** لكل استراتيجية — هل الاستراتيجية الأدق تستحق فعليًا الكلفة الإضافية؟ عند أي نقطة يصبح العائد الإضافي من Self-Consistency غير مبرر اقتصاديًا؟

3. **تحدٍّ للمتقدمين:** طبّق خوارزمية بحث تلقائي بسيطة لتحسين صياغة الـ Prompt (Automatic Prompt Optimization)، مستلهمًا من فكرة APE (Automatic Prompt Engineer، Zhou et al. 2022): ولّد 5 صياغات مختلفة للتعليمة الأساسية باستخدام LLM نفسه ("اقترح 5 طرق مختلفة لصياغة هذا الطلب")، قيّم كل صياغة على مجموعة تحقق صغيرة (Validation Set)، واختر الأفضل أداءً تلقائيًا دون تدخل بشري.

## 11. 🔗 جسر إلى الفصل القادم

لقد رأيت الآن كيف يمكن لصياغة ذكية أن تُحرّر قدرات كامنة في النموذج دون تغيير **ولو بت واحد** من أوزانه. لكن ماذا يحدث حين تصطدم بجدار Prompt Engineering؟ ماذا لو كانت المهمة تتطلب تعلّم نمط دقيق جدًا لا يمكن التقاطه بوصف نصي مهما كان بارعًا — مثل تصنيف دقيق بمعايير متخصصة، أو توليد نص بأسلوب شديد التحديد، أو فهم بيانات هيكلية فريدة لمؤسستك؟

هنا بالضبط يبدأ الحد الفاصل بين "التوجيه" (Prompting) و"التعليم" (Fine-tuning). وهنا نعود لأحد الأبطال الذين ذكرناهم عشرات المرات في الفصلين الماضين دون أن نفتح صندوقه الأسود: **LoRA**.

في الفصل القادم — **PEFT، LoRA، وQLoRA** — سنغوص في السؤال الهندسي الأعمق: كيف يمكن تدريب نموذج بمليارات الباراميترات على GPU واحد متواضع؟ ما السر الرياضي وراء "تحديث منخفض الرتبة (Low-Rank Update)" الذي يجعل تعديل أقل من 1% من الأوزان كافيًا لتعليم النموذج مهارة جديدة بالكامل؟ وكيف تدمج هذا مع تقنيات الضغط الكمّي (Quantization) من الفصل الذي يسبقه لتدريب نموذج بـ 70 مليار معامل على بطاقة رسومات واحدة فقط؟

## 12. 📚 مراجع للتعمّق

- Wei, J., et al. (2022). *"Chain-of-Thought Prompting Elicits Reasoning in Large Language Models."* NeurIPS — الورقة التأسيسية لـ CoT.
- Kojima, T., et al. (2022). *"Large Language Models are Zero-Shot Reasoners."* NeurIPS — اكتشاف "Let's think step by step".
- Wang, X., et al. (2022). *"Self-Consistency Improves Chain of Thought Reasoning in Language Models."* — أساس Self-Consistency.
- Yao, S., et al. (2023). *"Tree of Thoughts: Deliberate Problem Solving with Large Language Models."* NeurIPS — أساس ToT.
- Yao, S., et al. (2022). *"ReAct: Synergizing Reasoning and Acting in Language Models."* ICLR — أساس ReAct ونمط الوكلاء.
- Xie, S. M., et al. (2022). *"An Explanation of In-Context Learning as Implicit Bayesian Inference."* ICLR — الإطار النظري البايزي لـ ICL.
- Olsson, C., et al. (2022). *"In-context Learning and Induction Heads."* Anthropic — التفسير الميكانيكي الداخلي.
- Brown, T., et al. (2020). *"Language Models are Few-Shot Learners."* NeurIPS (ورقة GPT-3) — أول توثيق واسع لقدرات Few-shot الناشئة.

---

🎬 **في الفصل القادم، سنفتح الصندوق الأسود لأكثر تقنية Fine-tuning عملية وانتشارًا في العالم اليوم.**

==========================================================================================

---

- **تجربة Python:** [`chapter_33.py`](../../../book_code/examples/chapters/chapter_33.py)
- **دفتر تفاعلي:** [`chapter_33.ipynb`](../../../book_code/notebooks/chapters/chapter_33.ipynb)
