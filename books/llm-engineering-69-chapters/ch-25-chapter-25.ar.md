# <span class="chapter-number">25 / 69</span> الفصل 25: من Base إلى نموذج قابل للاستخدام — Supervised Fine-Tuning والبيانات الاصطناعية {#chapter-25 .chapter-title}

![خريطة الفصل 25: الفصل 25: من Base إلى نموذج قابل للاستخدام — Supervised Fine-Tuning والبيانات الاصطناعية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-25.svg){.mind-map}

![مخطط مفاهيم الفصل 25: الفصل 25: من Base إلى نموذج قابل للاستخدام — Supervised Fine-Tuning والبيانات الاصطناعية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-25.svg){.concept-diagram}

---

## 1. 🟢 لماذا يهمّك هذا؟

لديك الآن، بعد رحلة طويلة عبر الفصول العشرين إلى الرابع والعشرين، نموذج أساسي (Base Model) مُدرَّب بنجاح على مئات المليارات من الرموز. تفتح جلسة استدلال، تكتب الطلب التالي:

```
المستخدم: ما عاصمة فرنسا؟
```

وتتوقع إجابة مباشرة: "باريس". لكن بدلاً من ذلك، يُكمل النموذج النص كالتالي:

```
المستخدم: ما عاصمة فرنسا؟
المستخدم: وما عاصمة ألمانيا؟
المستخدم: وما عاصمة إيطاليا؟
الأستاذ: هذا سؤال جيد لاختبار الطلاب في مادة الجغرافيا...
```

ماذا حدث هنا؟ النموذج لم "يفشل" بأي معنى تقني — إنه ببساطة يفعل بالضبط ما دُرِّب على فعله: **التنبؤ بالرمز التالي الأكثر احتمالاً إحصائيًا بناءً على كل النصوص التي رآها في Common Crawl**. وإذا كانت أنماط نصوص الإنترنت التي تبدأ بسؤال مشابه غالبًا ما تكون أسئلة متتالية في اختبار، أو منتدى أسئلة وأجوبة، أو قائمة أسئلة شائعة، فإن النموذج سيُكمل بهذا النمط الإحصائي الأكثر شيوعًا — لأنه لم يتعلّم أبدًا مفهوم "أنت مساعد، والمستخدم يسألك سؤالاً مباشرًا، ويجب أن تجيب بإيجاز ومباشرة ثم تتوقف".

هذه هي بالضبط الفجوة الهائلة بين **إكمال النص الإحصائي (Next Token Prediction)** الذي تعلّمه النموذج في Pretraining، و**اتّباع التعليمات (Instruction Following)** الذي نحتاجه في منتج حقيقي كـChatGPT أو Claude أو أي مساعد ذكاء اصطناعي. سد هذه الفجوة هو بالضبط موضوع هذا الفصل: **Supervised Fine-Tuning (SFT)** — المرحلة التي تُحوّل "آلة إكمال نص عملاقة" إلى "مساعد محادثة يتبع التعليمات".

السؤال الذي يقودنا طوال هذا الفصل هو: كيف نبني مجموعة بيانات من أزواج (تعليمة، استجابة مثالية) كافية الجودة والتنوع لتعليم النموذج هذا السلوك الجديد تمامًا، دون أن "ننسيه" كل المعرفة الهائلة التي اكتسبها في Pretraining؟ وكيف نُنتج هذه البيانات على نطاق كبير بما يكفي (عشرات أو مئات الآلاف من الأمثلة) دون الاعتماد حصرًا على عمّال بشريين مكلفين وبطيئين؟

---


---

## 3. 🟡 الشرح المتدرّج

### 3.1 الفجوة بدقة: ماذا بالضبط تعلّم النموذج الأساسي؟

في الفصل الثاني عشر، تعلّمنا أن نماذج Decoder-Only (مثل عائلة GPT) تُدرَّب بهدف واحد بسيط رياضيًا:


> **$\mathcal{L} = - \sum_{t=1}^{\mathsf{T}}logP(x_{t}\mid x_{1}, x_{2}, \dots, x_{t - 1})$**


هذا الهدف لا يحتوي على أي مفهوم لـ"الأدوار" (من يتكلم؟ المستخدم أم المساعد؟) ولا مفهوم لـ"النية" (هل هذا طلب يحتاج إجابة، أم مجرد نص سردي يُكمل نفسه؟). النموذج ببساطة تعلّم: **"بناءً على كل ما رأيته من نصوص الإنترنت، ما هو الرمز التالي الأكثر احتمالاً؟"**

والمثير للاهتمام أن هذا النموذج "يعرف" ضمنيًا كيف تبدو محادثة سؤال وجواب — لأنه رأى ملايين الأمثلة من هذا النمط في بيانات التدريب (منتديات، مواقع أسئلة شائعة، كتب حوارية). لكن المشكلة هي أنه **لا يعرف متى يجب أن يتبنى هذا النمط تحديدًا**، ولا "يلتزم" بالتوقف عند نهاية إجابة واحدة بدلاً من الاستمرار في توليد المزيد من الأسئلة والأجوبة الوهمية.

> 🧠 **صندوق تعمّق:** هذه الظاهرة تُسمى أحيانًا "الفجوة بين قدرة النموذج الكامنة (Latent Capability) وسلوكه الفعلي الافتراضي (Default Behavior)". الورقة البحثية الشهيرة لـOpenAI حول InstructGPT (Ouyang et al., 2022) أظهرت تجريبيًا نتيجة مذهلة: نموذج GPT-3 بحجم 1.3 مليار معامل بعد SFT+RLHF (الذي سنغطيه لاحقًا في الجزء السابع) كان يُفضَّله المقيّمون البشريون على نموذج GPT-3 الأصلي بحجم 175 مليار معامل (أكبر بـ100 ضعف!) في معظم المهام الحوارية. هذا يثبت أن **المحاذاة (Alignment) مع تنسيق وسلوك مُرغوب قد تكون أهم من مجرد زيادة الحجم الخام** للحصول على مساعد مفيد عمليًا.

### 3.2 صيغة البيانات: Chat Templates

الخطوة الأولى العملية هي تعريف تنسيق موحّد (Template) يُحوّل محادثة بنيوية (قائمة من الأدوار والرسائل) إلى سلسلة نصية واحدة يمكن للنموذج معالجتها بنفس آلية Next Token Prediction، لكن بإشارات واضحة تُفرّق بين "من يتكلم الآن".

التنسيق الأكثر شيوعًا اليوم (مُستخدَم بأشكال متشابهة في معظم النماذج الحديثة) يُسمى **ChatML** أو تنويعات منه، ويعتمد فكرة بسيطة: رموز خاصة (Special Tokens) تُحدّد بداية ونهاية كل "دور":

```
<|im_start|>system
أنت مساعد ذكاء اصطناعي مفيد ومحترم.<|im_end|>
<|im_start|>user
ما عاصمة فرنسا؟<|im_end|>
<|im_start|>assistant
عاصمة فرنسا هي باريس.<|im_end|>
```

تنسيق LLaMA 3 الرسمي (مختلف قليلاً لكن بنفس الفلسفة):

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

أنت مساعد ذكاء اصطناعي مفيد.<|eot_id|><|start_header_id|>user<|end_header_id|>

ما عاصمة فرنسا؟<|eot_id|><|start_header_id|>assistant<|end_header_id|>

عاصمة فرنسا هي باريس.<|eot_id|>
```

لماذا هذه الرموز الخاصة مهمة جدًا؟ لأنها تمنح النموذج "إشارات حدودية" واضحة لا لبس فيها يمكن تمييزها إحصائيًا بسهولة من أي نص طبيعي آخر — فاحتمال ظهور `<|eot_id|>` في نص الإنترنت الخام هو صفر تقريبًا (لأنه رمز لم يكن موجودًا أصلاً قبل إضافته خصيصًا لهذا الغرض)، مما يجعل تعلّم "متى أتوقف؟" أسهل بكثير للنموذج.

```python
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChatMessage:
    role: str   # "system" | "user" | "assistant"
    content: str


@dataclass
class ChatTemplate:
    """تطبيق مبسّط لتنسيق على نمط ChatML، قابل للتخصيص لتنسيقات أخرى
    (Llama-3, Mistral, Alpaca) بتغيير الرموز الخاصة فقط."""

    bos_token: str = "<|im_start|>"
    eos_token: str = "<|im_end|>"

    def format_conversation(self, messages: list[ChatMessage]) -> str:
        formatted_parts: list[str] = []
        for msg in messages:
            formatted_parts.append(
                f"{self.bos_token}{msg.role}\n{msg.content}{self.eos_token}\n"
            )
        return "".join(formatted_parts)

    def format_for_training(
        self, messages: list[ChatMessage]
    ) -> tuple[str, list[tuple[int, int]]]:
        """يُرجع النص الكامل بالإضافة إلى نطاقات (start, end) بالأحرف
        لكل جزء "assistant" فقط — ضروري لاحقًا لبناء قناع الخسارة (Loss Mask)."""
        full_text = ""
        assistant_spans: list[tuple[int, int]] = []

        for msg in messages:
            prefix = f"{self.bos_token}{msg.role}\n"
            content_start = len(full_text) + len(prefix)
            segment = f"{prefix}{msg.content}{self.eos_token}\n"

            if msg.role == "assistant":
                content_end = content_start + len(msg.content) + len(self.eos_token)
                assistant_spans.append((content_start, content_end))

            full_text += segment

        return full_text, assistant_spans
```

### 3.3 دالة الخسارة المُقنَّعة: لماذا لا نُدرّب على كل الرموز؟

هنا نصل إلى نقطة تقنية جوهرية غالبًا ما يُساء فهمها. إذا دربنا النموذج بـCross-Entropy العادية على *كل* رموز المحادثة (بما فيها التعليمة نفسها من المستخدم)، فإننا نُعلّم النموذج أيضًا أن **يتنبأ بأسئلة المستخدم نفسها**! هذا ليس فقط مضيعة لقدرة النموذج، بل قد يُشوّش التدريب — فنحن لا نريد أن "يتعلّم" النموذج كيف يصوغ أسئلة المستخدمين، بل فقط كيف يُجيب عليها.

الحل هو **قناع الخسارة (Loss Masking)**: نحسب Cross-Entropy فقط على الرموز التي تنتمي لرسائل "assistant"، ونضع قيمة خاصة (عادة `-100` في PyTorch، وهي القيمة الافتراضية لـ`ignore_index` في `CrossEntropyLoss`) على كل الرموز الأخرى (النظام، تعليمة المستخدم، الرموز الخاصة للفصل)، بحيث لا تُساهم في حساب التدرّج إطلاقًا.

```python
from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase


def build_training_example(
    messages: list[ChatMessage],
    tokenizer: PreTrainedTokenizerBase,
    template: ChatTemplate,
    max_length: int = 2048,
) -> dict[str, torch.Tensor]:
    """بناء مثال تدريب كامل: input_ids + labels مع قناع الخسارة الصحيح
    على كل شيء عدا رموز استجابة المساعد."""

    full_text, assistant_char_spans = template.format_for_training(messages)

    encoding = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        return_offsets_mapping=True,  # ضروري لربط كل رمز بموضعه الحرفي الأصلي
    )

    input_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]

    # نبدأ بتقنيع كل شيء (-100)، ثم "نفتح" فقط رموز استجابة المساعد
    labels = [-100] * len(input_ids)

    for token_idx, (char_start, char_end) in enumerate(offsets):
        if char_start == char_end:  # رمز خاص بلا نطاق حرفي حقيقي
            continue
        for span_start, span_end in assistant_char_spans:
            if char_start >= span_start and char_end <= span_end:
                labels[token_idx] = input_ids[token_idx]
                break

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
```

> ⚠️ **ملاحظة دقيقة:** بعض فرق التدريب الحديثة (مثل تجربة بعض إعدادات LLaMA وQwen) تختار تضمين **رمز EOS الخاص بنهاية الاستجابة نفسه** (`<|eot_id|>` أو ما يماثله) ضمن الجزء المُدرَّب عليه (غير مُقنَّع)، لأن تعلّم "متى تتوقف" هو جزء جوهري من السلوك المطلوب. تأكد من اتخاذ هذا القرار بوعي وليس كخطأ برمجي عرضي.

### 3.4 مصادر بيانات SFT: البشري مقابل الاصطناعي

لبناء مجموعة بيانات SFT، هناك ثلاثة مصادر رئيسية، لكل منها مزايا وعيوب واضحة:

**المصدر الأول: بيانات بشرية مُنسّقة يدويًا.** فريق من المُعلّقين (Annotators) البشريين يكتبون تعليمات واقعية متنوعة، ثم يكتبون استجابات "مثالية" لها بأنفسهم. هذا هو أساس بيانات SFT في InstructGPT الأصلي من OpenAI. **الميزة:** أعلى جودة ممكنة، تعكس نية إنسانية حقيقية وتنوعًا طبيعيًا. **العيب:** مكلف جدًا من حيث الوقت والمال (قد تتكلف عشرات الآلاف من الأمثلة ملايين الدولارات إذا استُخدم مُعلّقون محترفون متخصصون).

**المصدر الثاني: بيانات اصطناعية مُولّدة بنموذج معلّم (Teacher Model) أقوى.** بدلاً من كتابة كل شيء يدويًا، نستخدم نموذجًا قويًا موجودًا مسبقًا (مثل GPT-4 أو Claude) لتوليد أزواج (تعليمة، استجابة) تلقائيًا، ثم نُدرّب نموذجنا الأصغر على هذه البيانات المُولَّدة. هذه هي الفكرة الأساسية وراء **Alpaca** (من ستانفورد) و**Self-Instruct**.

**المصدر الثالث: تقطير من محادثات مستخدمين حقيقية** — مثل مجموعات بيانات ShareGPT التي جُمعت من محادثات حقيقية بين مستخدمين ونماذج موجودة (مع موافقات الخصوصية المناسبة).

### 3.5 Self-Instruct: توليد بيانات اصطناعية على نطاق واسع

منهجية **Self-Instruct** (Wang et al., 2022)، التي استُلهمت منها Alpaca لاحقًا، تحل مشكلة محددة: كيف نُولّد **آلاف** التعليمات المتنوعة تلقائيًا، بدلاً من الاعتماد فقط على عدد محدود كتبه بشر؟

الخوارزمية تعمل بشكل تكراري (Iterative Bootstrapping):

1. **البذور الأولية (Seed Tasks):** نبدأ بمجموعة صغيرة (175 مهمة في الورقة الأصلية) من التعليمات المكتوبة يدويًا عالية الجودة والتنوع.
2. **توليد تعليمات جديدة:** نطلب من نموذج معلّم قوي أن يُولّد تعليمات *جديدة* مشابهة في الأسلوب لكن مختلفة في المحتوى، عبر عرض عينة عشوائية من البذور كأمثلة (Few-Shot Prompting).
3. **تصنيف نوع المهمة:** تحديد إذا كانت التعليمة الجديدة تتطلب مدخلاً إضافيًا (مثل "لخّص هذا النص: [نص]") أو تعليمة قائمة بذاتها (مثل "اشرح الجاذبية").
4. **توليد الاستجابة:** نطلب من نفس النموذج المعلّم أن يُولّد استجابة لهذه التعليمة الجديدة.
5. **تصفية الجودة:** إزالة التعليمات المكررة جدًا (تشابه عالٍ مع بذور أو تعليمات موجودة مسبقًا عبر ROUGE-L مثلاً)، والاستجابات ذات الجودة المنخفضة بوضوح (قصيرة جدًا، غير مكتملة، متكررة بشكل آلي).
6. **إضافة للمجموعة والتكرار:** التعليمات والاستجابات المقبولة تُضاف إلى "مجمع البذور" ويُعاد الكرّة، بحيث يكبر التنوع تدريجيًا مع كل جولة.

```python
from __future__ import annotations

import difflib
import random
from dataclasses import dataclass


@dataclass
class InstructionExample:
    instruction: str
    input_text: str = ""
    output: str = ""


class SelfInstructPipeline:
    """تطبيق مبسّط تعليمي لخوارزمية Self-Instruct — في الإنتاج الفعلي
    تُستبدل دالة التوليد بنداء حقيقي لـ API نموذج معلّم قوي (GPT-4/Claude)."""

    def __init__(
        self,
        seed_tasks: list[InstructionExample],
        similarity_threshold: float = 0.7,
        num_few_shot_examples: int = 6,
    ) -> None:
        self.task_pool: list[InstructionExample] = list(seed_tasks)
        self.similarity_threshold = similarity_threshold
        self.num_few_shot_examples = num_few_shot_examples
        self._rng = random.Random(42)

    def _build_few_shot_prompt(self) -> str:
        """بناء Prompt يحتوي عينة عشوائية من المهام الموجودة كأمثلة توجيهية
        للنموذج المعلّم، لتوليد تعليمة جديدة مشابهة في الأسلوب والتنوع."""
        samples = self._rng.sample(
            self.task_pool, min(self.num_few_shot_examples, len(self.task_pool))
        )
        prompt_lines = ["وَلِّد تعليمة جديدة متنوعة على نمط الأمثلة التالية:\n"]
        for i, ex in enumerate(samples, start=1):
            prompt_lines.append(f"{i}. {ex.instruction}")
        prompt_lines.append(f"{len(samples) + 1}.")
        return "\n".join(prompt_lines)

    def _is_too_similar(self, new_instruction: str) -> bool:
        """فحص تشابه بسيط (ROUGE-L مبسّط عبر SequenceMatcher) لمنع
        تكرار تعليمات شبه متطابقة في مجموعة البيانات النهائية."""
        for existing in self.task_pool:
            similarity = difflib.SequenceMatcher(
                None, new_instruction.lower(), existing.instruction.lower()
            ).ratio()
            if similarity > self.similarity_threshold:
                return True
        return False

    def generate_new_instruction(self, teacher_model_call: callable) -> str | None:
        """teacher_model_call: دالة تستدعي نموذج معلّم حقيقي (API) وتُرجع نصًا.
        هنا نُحاكي واجهتها فقط لأغراض توضيحية."""
        prompt = self._build_few_shot_prompt()
        candidate_instruction = teacher_model_call(prompt).strip()

        if self._is_too_similar(candidate_instruction):
            return None  # رُفض بسبب التشابه الزائد — دورة أخرى مطلوبة

        return candidate_instruction

    def generate_response(
        self, instruction: str, teacher_model_call: callable
    ) -> str:
        response_prompt = f"أجب على التعليمة التالية بدقة ووضوح:\n{instruction}"
        return teacher_model_call(response_prompt).strip()

    def run_bootstrap_round(
        self, teacher_model_call: callable, num_new_examples: int = 50
    ) -> list[InstructionExample]:
        new_examples: list[InstructionExample] = []
        attempts = 0
        max_attempts = num_new_examples * 3  # هامش أمان لمحاولات التشابه الفاشلة

        while len(new_examples) < num_new_examples and attempts < max_attempts:
            attempts += 1
            instruction = self.generate_new_instruction(teacher_model_call)
            if instruction is None:
                continue

            output = self.generate_response(instruction, teacher_model_call)
            example = InstructionExample(instruction=instruction, output=output)
            new_examples.append(example)
            self.task_pool.append(example)  # يُغذّي الجولات التالية بمزيد من التنوع

        return new_examples
```

> 💡 **نصيحة:** منهجية **Evol-Instruct** (من ورقة WizardLM، Xu et al., 2023) تأخذ فكرة مشابهة خطوة أبعد: بدلاً من توليد تعليمات جديدة عشوائية التعقيد، تطلب من النموذج المعلّم **زيادة تعقيد** تعليمة موجودة بطرق محددة (إضافة قيود، دمج عدة مهام في واحدة، زيادة العمق المنطقي المطلوب، أو تضييق/توسيع نطاق السؤال). هذا يسمح بالتحكم الدقيق في "منحنى صعوبة" مجموعة البيانات النهائية، وهو أمر ثبتت فعاليته في تحسين أداء النماذج على المهام المعقدة بشكل خاص.

### 3.6 خطر حقيقي: انهيار النموذج (Model Collapse)

عندما نُولّد بيانات تدريب اصطناعية من نموذج آخر (وربما لاحقًا نُدرّب نموذجًا جديدًا على مخرجات نموذجنا الحالي)، نواجه خطرًا موثقًا بحثيًا يُسمى **Model Collapse** (Shumailov et al., 2024): إذا دُرِّبت أجيال متتالية من النماذج بشكل متكرر على بيانات مُولَّدة من نماذج سابقة (بدون كمية كافية من بيانات حقيقية طازجة)، يبدأ توزيع المخرجات بالانحراف تدريجيًا عن التوزيع الحقيقي للغة البشرية — الأحداث النادرة والمتنوعة (Tails) تختفي تدريجيًا، ويتقارب النموذج نحو أنماط متكررة ومملة إحصائيًا، مثل لعبة "الهاتف المكسور" (Telephone Game) عبر أجيال متتالية.

**آليات الوقاية العملية:**
- **الحفاظ على نسبة كبيرة من البيانات البشرية الحقيقية الطازجة** في كل جولة تدريب، وعدم الاعتماد الكامل على البيانات الاصطناعية.
- **تصفية جودة صارمة** على المخرجات الاصطناعية (باستخدام مُصنِّفات جودة أو حتى نماذج أخرى كحكم — مفهوم LLM-as-a-Judge الذي سنتعمّق فيه في الفصل السابع والأربعين).
- **التنويع المتعمّد** (كما في Self-Instruct وEvol-Instruct) لمنع التقارب نحو أنماط ضيقة جدًا.
- **مراقبة التنوع إحصائيًا** عبر مقاييس مثل Distinct-N أو تحليل التوزيع المعجمي لمجموعة البيانات المُولَّدة مقارنة بعينة من نصوص بشرية طبيعية.

### 3.7 حلقة تدريب SFT عمليًا: الفروق الجوهرية عن Pretraining

تدريب SFT يختلف عمليًا عن Pretraining في عدة جوانب حاسمة يجب الانتباه لها:

**الفرق الأول — معدل التعلّم:** معدلات تعلّم SFT أقل بكثير من Pretraining (عادة $1\times 10^{-5}$ إلى $2\times 10^{-5}$، مقارنة بـ$1\times 10^{-4}$ إلى $3\times 10^{-4}$ في Pretraining)، لأننا لا نريد "محو" المعرفة المُكتسبة سابقًا، بل فقط "توجيهها" نحو سلوك جديد بتعديلات طفيفة نسبيًا على الأوزان.

**الفرق الثاني — عدد الحقبات (Epochs):** بينما Pretraining يمر عادة مرة واحدة فقط (أو أقل) عبر مجموعة بيانات ضخمة، SFT يستخدم عادة 2-3 حقبات فقط على مجموعة بيانات أصغر بكثير (عشرات أو مئات الآلاف من الأمثلة بدلاً من تريليونات الرموز)، لأن حقبات أكثر تؤدي بسرعة إلى Overfitting الحاد (الفصل الرابع) بسبب صغر حجم البيانات نسبيًا.

**الفرق الثالث — Packing مقابل Padding:** في Pretraining، يمكن ببساطة "حشو" (Concatenate) وثائق متعددة متتالية بلا اهتمام كبير بالحدود. لكن في SFT، كل محادثة هي وحدة منطقية مستقلة، ويجب الحذر الشديد عند "حشم" (Packing) عدة محادثات في نفس تسلسل الإدخال لتحسين الكفاءة الحسابية، للتأكد من أن قناع الانتباه (Attention Mask) يمنع محادثة من "رؤية" محادثة أخرى غير متعلقة بها ضمن نفس التسلسل.

```python
from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SFTDataset(Dataset):
    """مجموعة بيانات SFT بسيطة تطبّق Padding بدلاً من Packing —
    أبسط للفهم والتصحيح، وإن كانت أقل كفاءة حسابية قليلاً من Packing
    المتقدّم الذي يتطلب قناع انتباه حدودي (Block-Diagonal Attention Mask)."""

    def __init__(
        self,
        examples: list[list[ChatMessage]],
        tokenizer,
        template: ChatTemplate,
        max_length: int = 2048,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.template = template
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        messages = self.examples[idx]
        return build_training_example(
            messages, self.tokenizer, self.template, self.max_length
        )


def sft_collate_fn(
    batch: list[dict[str, torch.Tensor]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """تجميع دفعة مع Padding ديناميكي (إلى أطول عيّنة في الدفعة فقط،
    وليس إلى max_length الثابت) لتوفير حوسبة غير ضرورية."""
    max_len_in_batch = max(item["input_ids"].size(0) for item in batch)

    input_ids_batch = []
    labels_batch = []
    attention_mask_batch = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len_in_batch - seq_len

        input_ids_batch.append(
            torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id)])
        )
        # -100 دائمًا للحشو — لا نريد حساب خسارة على رموز Padding أبدًا
        labels_batch.append(
            torch.cat([item["labels"], torch.full((pad_len,), -100)])
        )
        attention_mask_batch.append(
            torch.cat([torch.ones(seq_len), torch.zeros(pad_len)])
        )

    return {
        "input_ids": torch.stack(input_ids_batch).long(),
        "labels": torch.stack(labels_batch).long(),
        "attention_mask": torch.stack(attention_mask_batch).long(),
    }


def sft_training_step(
    model, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer
) -> float:
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],  # معظم مكتبات HF تحسب الخسارة المُقنَّعة داخليًا تلقائيًا
    )
    loss = outputs.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()
```

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنأخذ مثالاً ملموسًا كاملاً: محادثة بسيطة سنحوّلها خطوة بخطوة من بيانات بنيوية إلى مثال تدريب جاهز مع قناع الخسارة.

**الخطوة 1 — البيانات البنيوية الخام:**

```python
messages = [
    ChatMessage(role="system", content="أنت مساعد مفيد."),
    ChatMessage(role="user", content="ما نتيجة 2+2؟"),
    ChatMessage(role="assistant", content="نتيجة 2+2 هي 4."),
]
```

**الخطوة 2 — تطبيق Chat Template:**

```
<|im_start|>system
أنت مساعد مفيد.<|im_end|>
<|im_start|>user
ما نتيجة 2+2؟<|im_end|>
<|im_start|>assistant
نتيجة 2+2 هي 4.<|im_end|>
```

**الخطوة 3 — Tokenization (بتبسيط توضيحي، كل كلمة تقريبًا = رمز واحد):**

لنفترض التسلسل المُرمَّز (بتبسيط شديد لأغراض التوضيح فقط):

```
[<im_start>, system, \n, أنت, مساعد, مفيد, ., <im_end>, \n,
 <im_start>, user, \n, ما, نتيجة, 2, +, 2, ؟, <im_end>, \n,
 <im_start>, assistant, \n, نتيجة, 2, +, 2, هي, 4, ., <im_end>, \n]
```

**الخطوة 4 — بناء قناع الخسارة (Loss Mask):**

نُقنّع (نضع -100) كل الرموز **حتى** نصل إلى محتوى رسالة "assistant" الفعلي:

```
input_ids: [<im_start>, system, \n, ..., <im_start>, assistant, \n, نتيجة, 2, +, 2, هي, 4, ., <im_end>, \n]
labels:    [-100,       -100,   -100, ..., -100,      -100,     -100, نتيجة, 2, +, 2, هي, 4, ., <im_end>, -100]
```

لاحظ أن رمز `<im_end>` **الذي يلي** مباشرة محتوى المساعد (وليس الذي يلي رسائل النظام أو المستخدم) **مُدرَّب عليه أيضًا** (غير مُقنَّع)، لأن تعلّم "أين أتوقف بالضبط" هو جزء جوهري من السلوك المطلوب. هذا القرار التصميمي يجب أن يكون واعيًا كما ذكرنا سابقًا.

**الخطوة 5 — حساب الخسارة الفعلية:** عند التدريب، `CrossEntropyLoss(ignore_index=-100)` ستحسب الخسارة **فقط** على الرموز `[نتيجة, 2, +, 2, هي, 4, ., <im_end>]` — ثمانية رموز فقط من أصل أكثر من 30 رمزًا في التسلسل الكامل. هذا يعني أن إشارة التدريب مركّزة تمامًا على "كيف يصوغ النموذج استجابته" وليس على "كيف يُعيد صياغة سؤال المستخدم أو تعليمات النظام".

---

## 5. 💡 نصائح وحيل

- **نوّع أطوال الاستجابات عمدًا في بيانات SFT:** إذا كانت كل أمثلة التدريب تحتوي استجابات طويلة فقط، سيتعلّم النموذج "التطويل الزائد" حتى للأسئلة البسيطة. امزج استجابات قصيرة مباشرة مع أخرى مفصّلة حسب طبيعة السؤال.
- **احرص على تنوع لغوي حقيقي، وليس فقط تنوعًا موضوعيًا:** بيانات SFT يجب أن تغطي أساليب كتابة متنوعة (رسمي، غير رسمي، تقني، محادثي) وليس فقط مواضيع متنوعة.
- **اختبر Chat Template الخاص بك بعناية فائقة قبل التدريب الكامل:** خطأ بسيط في الرموز الخاصة (مسافة زائدة، سطر جديد مفقود) قد يُفسد تدريب SFT كاملاً بصمت، لأن النموذج سيتعلّم تنسيقًا مختلفًا قليلاً عمّا ستستخدمه فعليًا وقت الاستدلال.
- **استخدم Validation Set منفصل تمامًا من حيث التوزيع (ليس فقط التقسيم العشوائي):** لتقييم حقيقي لقدرة التعميم على أنواع تعليمات لم يرها النموذج أثناء التدريب إطلاقًا.
- **راقب "نسبة التكرار" (Exact Match Repetition) بين بياناتك الاصطناعية والبذور الأصلية:** نسبة عالية جدًا من التشابه تعني أن خوارزمية التوليد لم تُنتج تنوعًا كافيًا فعليًا.

---

## 6. ⚠️ أخطاء شائعة ومصائد

**الخطأ الأول: حساب الخسارة على كامل التسلسل بدون قناع**

```python
# ❌ خطأ: النموذج "يتعلّم" أيضًا كيف يُعيد كتابة أسئلة المستخدمين
labels = input_ids.clone()  # بلا أي تقنيع!
loss = cross_entropy(logits, labels)

# ✅ صحيح: قناع صريح يحصر الخسارة على استجابة المساعد فقط
labels = build_masked_labels(input_ids, assistant_spans)
loss = cross_entropy(logits, labels, ignore_index=-100)
```

**الخطأ الثاني: استخدام نفس معدل التعلّم المستخدم في Pretraining**

```python
# ❌ خطأ: معدل تعلّم عالٍ جدًا لـ SFT يمحو جزءًا كبيرًا من المعرفة
# المُكتسبة في Pretraining (ظاهرة تُسمى "Catastrophic Forgetting")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)  # مناسب لـ Pretraining فقط

# ✅ صحيح: معدل تعلّم أقل بعشرة أضعاف تقريبًا لـ SFT
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
```

**الخطأ الثالث: الإفراط في عدد الحقبات على بيانات SFT الصغيرة نسبيًا**

```python
# ❌ خطأ: 10 حقبات على 50,000 مثال فقط يؤدي لـ Overfitting حاد،
# والنموذج يبدأ "بحفظ" الاستجابات بدلاً من تعميم السلوك
for epoch in range(10):
    train_one_epoch(model, sft_dataloader)

# ✅ صحيح: 2-3 حقبات عادة كافية تمامًا، مع مراقبة Validation Loss
# للتوقف المبكر (Early Stopping) إذا بدأ بالتدهور
for epoch in range(3):
    train_one_epoch(model, sft_dataloader)
    val_loss = evaluate(model, val_dataloader)
    if val_loss > best_val_loss:
        break  # إشارة Overfitting مبكرة
```

**الخطأ الرابع: Packing ساذج بدون قناع انتباه حدودي صحيح**

```python
# ❌ خطير: دمج عدة محادثات في تسلسل واحد لتحسين الكفاءة، لكن بدون منع
# الانتباه عبر حدود المحادثات — النموذج "يرى" محادثة أخرى غير متعلقة!
packed_sequence = concat([conv1_tokens, conv2_tokens, conv3_tokens])
# بدون قناع خاص، Self-Attention يسمح لرموز conv2 برؤية رموز conv1 بالكامل

# ✅ صحيح: استخدام قناع انتباه Block-Diagonal يعزل كل محادثة عن الأخرى
# (مدعوم أصلاً في تطبيقات حديثة مثل flash_attn_varlen_func)
attention_mask = build_block_diagonal_mask(sequence_boundaries)
```

---

## 7. ⚖️ جدول مقارنة: استراتيجيات بناء بيانات SFT

| الاستراتيجية | الجودة | التكلفة | قابلية التوسع | الخطر الرئيسي |
|---|---|---|---|---|
| **بشرية يدوية بالكامل** | الأعلى | مرتفعة جدًا (&#36;&#36;&#36;) | منخفضة جدًا | بطيئة، مكلفة، صعبة التوسع لآلاف الأمثلة |
| **Self-Instruct (اصطناعي بحت)** | متوسطة إلى جيدة | منخفضة نسبيًا | عالية جدًا | خطر Model Collapse إذا أُسيء استخدامها عبر أجيال |
| **Evol-Instruct (تعقيد تدريجي)** | جيدة إلى عالية | منخفضة-متوسطة | عالية | يتطلب نموذج معلّم قوي جدًا للتوليد والتقييم |
| **تقطير من محادثات حقيقية (ShareGPT-style)** | جيدة جدًا | منخفضة (بيانات موجودة) | متوسطة | قضايا خصوصية وحقوق استخدام يجب مراعاتها |
| **مزيج هجين (الممارسة الفعلية الشائعة اليوم)** | عالية جدًا | متوسطة | عالية | يتطلب هندسة دقيقة لنسب المزج |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] هل اخترت Chat Template واضحًا ومُختبرًا جيدًا، ويتطابق تمامًا بين وقت التدريب ووقت الاستدلال؟
- [ ] هل تُطبّق قناع الخسارة (Loss Masking) بشكل صحيح، بحيث تُحسب الخسارة فقط على استجابات المساعد؟
- [ ] هل خفّضت معدل التعلّم بشكل كبير مقارنة بـPretraining (عادة بعامل 10x أقل)؟
- [ ] هل اقتصرت على عدد قليل من الحقبات (2-3) مع مراقبة Validation Loss للتوقف المبكر؟
- [ ] هل نوّعت مصادر بياناتك (بشرية + اصطناعية) بدلاً من الاعتماد الكلي على مصدر واحد؟
- [ ] هل طبّقت تصفية جودة صارمة على البيانات الاصطناعية لتجنب Model Collapse؟
- [ ] هل تحققت من تنوع أطوال وأساليب الاستجابات في مجموعة بياناتك؟
- [ ] هل عزلت المحادثات بشكل صحيح عند استخدام Packing (قناع Block-Diagonal)؟
- [ ] هل اختبرت النموذج بعد SFT على أمثلة لم تظهر إطلاقًا أثناء التدريب للتأكد من التعميم الحقيقي؟

---

## 9. 🎯 أسئلة مقابلات شخصية

**السؤال 1: لماذا لا يكفي نموذج Pretrained وحده لبناء مساعد محادثة مثل ChatGPT، رغم أنه "يعرف" إحصائيًا كيف تبدو المحادثات؟**

الإجابة النموذجية: النموذج الأساسي تعلّم فقط هدفًا إحصائيًا واحدًا هو التنبؤ بالرمز التالي الأكثر احتمالاً بناءً على توزيع نصوص الإنترنت، دون أي مفهوم صريح لـ"الأدوار" (من المستخدم ومن المساعد) أو "النية" (هل هذا طلب يستحق إجابة مباشرة، أم مجرد نص يُكمل نفسه). لذلك، عند إعطائه سؤالاً مباشرًا، قد يُكمله بنمط إحصائي شائع في بيانات التدريب (مثل توليد أسئلة إضافية، أو الاستمرار كأنه في منتدى) بدلاً من الإجابة المباشرة والتوقف. SFT يحل هذه المشكلة عبر تدريب إضافي على بيانات مُهيكلة بوضوح بأدوار محددة واستجابات مثالية، مع قناع خسارة يُركّز التعلّم على "كيف نستجيب" تحديدًا.

**السؤال 2: ما هي دالة قناع الخسارة (Loss Masking) في تدريب SFT، ولماذا هي ضرورية؟**

الإجابة النموذجية: قناع الخسارة يعني حساب دالة الخسارة (Cross-Entropy) فقط على الرموز التي تنتمي لاستجابة المساعد، بينما تُقنَّع (توضع لها قيمة `ignore_index` مثل -100) كل الرموز الأخرى — تعليمات النظام، رسائل المستخدم، والرموز الخاصة للفصل. السبب الجوهري هو أننا لا نريد تعليم النموذج "كيف يصوغ أسئلة المستخدمين" (وهو ليس الهدف المطلوب، وقد يُشوّش التدريب أو يُهدر سعة النموذج)، بل فقط "كيف يستجيب بشكل مناسب" لتلك التعليمات. بدون هذا القناع، سيحاول النموذج التنبؤ بكل رمز في التسلسل بما فيها أسئلة المستخدم نفسها، مما يُقلل كفاءة التدريب ويُشوّش الإشارة التعليمية المطلوبة.

**السؤال 3: اشرح منهجية Self-Instruct بإيجاز، وما الفرق الأساسي بينها وبين Evol-Instruct؟**

الإجابة النموذجية: Self-Instruct يبدأ بمجموعة صغيرة من التعليمات البذرية المكتوبة يدويًا، ثم يستخدم نموذجًا معلّمًا قويًا لتوليد تعليمات جديدة مشابهة أسلوبيًا (عبر Few-Shot Prompting بعينات من البذور)، ويُولّد استجابات لها، ثم يُصفّي التكرارات والجودة المنخفضة قبل إضافة النتائج الجيدة إلى مجمع البذور نفسه بشكل تراكمي عبر دورات متكررة. الفرق الأساسي مع Evol-Instruct هو التركيز: Self-Instruct يسعى بشكل أساسي لزيادة **التنوع الموضوعي** للتعليمات، بينما Evol-Instruct يأخذ تعليمات موجودة بالفعل ويُطبّق عليها عمليات "تطوير" محددة (زيادة القيود، دمج عدة مهام، زيادة العمق المنطقي) لزيادة **تعقيد وصعوبة** التعليمات بشكل متحكم فيه، وهو مفيد خصوصًا لتحسين أداء النموذج على المهام المعقدة.

**السؤال 4: ما هو "Model Collapse" وكيف ترتبط هذه الظاهرة بالمخاطر العملية لاستخدام بيانات SFT اصطناعية بالكامل؟**

الإجابة النموذجية: Model Collapse هي ظاهرة موثقة بحثيًا تحدث عندما تُدرَّب أجيال متتالية من النماذج بشكل متكرر على بيانات مُولَّدة من نماذج سابقة دون كمية كافية من بيانات بشرية حقيقية طازجة. النتيجة هي انحراف تدريجي لتوزيع مخرجات النموذج عن التوزيع الحقيقي للغة الطبيعية — الأحداث النادرة والمتنوعة تختفي تدريجيًا (مشابه لفقدان المعلومات عبر أجيال في لعبة "الهاتف المكسور")، ويتقارب النموذج نحو أنماط متكررة ومملة إحصائيًا. الوقاية العملية تشمل: الحفاظ على نسبة كبيرة من بيانات بشرية حقيقية في كل جولة تدريب، تطبيق تصفية جودة صارمة على البيانات الاصطناعية، التنويع المتعمّد عبر تقنيات مثل Self-Instruct وEvol-Instruct، ومراقبة التنوع إحصائيًا بمقاييس كمية بدلاً من الاعتماد على الحدس وحده.

**السؤال 5: فريقك يملك نموذجًا أساسيًا ومجموعة بيانات SFT صغيرة (5000 مثال فقط) لكن عالية الجودة جدًا (مكتوبة بشريًا بالكامل). ما الاستراتيجية التي تقترحها لتحقيق أفضل نتيجة ممكنة من هذه البيانات المحدودة؟**

الإجابة النموذجية: مع 5000 مثال فقط، المخاطرة الأساسية هي Overfitting السريع جدًا. الاستراتيجية المقترحة: أولاً، استخدام معدل تعلّم منخفض جدًا (قريب من $1\times 10^{-5}$) مع عدد حقبات محدود جدًا (ربما حقبتين فقط) مع مراقبة Validation Loss بدقة عالية للتوقف المبكر عند أول إشارة تدهور. ثانيًا، الاستفادة من هذه البيانات عالية الجودة كـ"بذور" لتوسيع المجموعة عبر Self-Instruct أو Evol-Instruct باستخدام نموذج معلّم قوي، مع الحفاظ على البيانات الأصلية البشرية كنسبة ثابتة ومضمونة الجودة ضمن المزيج النهائي (مثلاً لا تقل عن 20-30% من إجمالي البيانات النهائية). ثالثًا، تطبيق تقنيات تنظيم إضافية مثل Dropout أعلى قليلاً أو Weight Decay أقوى أثناء SFT لمواجهة ميل النموذج الطبيعي للحفظ الحرفي بدلاً من التعميم على مجموعة بيانات بهذا الحجم الصغير.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**الهدف:** بناء خط أنابيب SFT كامل من البداية للنهاية: توليد بيانات اصطناعية بسيطة، بناء Dataset مع قناع الخسارة الصحيح، وتدريب نموذج صغير (يمكن استخدام نموذج GPT-2 صغير محليًا كتمرين) ليتحوّل من "مُكمل نص" إلى "متبع تعليمات بسيط".

```python
"""
مشروع تطبيقي: خط أنابيب SFT كامل من البداية للنهاية

المطلوب إكماله:
1. استخدم نموذجًا صغيرًا مُدرَّبًا مسبقًا (مثل "gpt2" أو "distilgpt2" من Hugging Face)
   كـ"نموذج أساسي" توضيحي (بالطبع أصغر بكثير من LLM حقيقي، لكن المبدأ واحد)
2. اصنع يدويًا 30-50 زوج (تعليمة، استجابة) بسيطة جدًا (رياضيات، حقائق عامة)
3. طبّق ChatTemplate وbuild_training_example لتحضير بيانات التدريب
4. درّب النموذج لـ 3 حقبات بمعدل تعلّم منخفض (2e-5)
5. قارن سلوك النموذج قبل وبعد SFT على نفس مجموعة أسئلة اختبار
   (هل يُجيب مباشرة بعد SFT بدلاً من "إكمال نص" عشوائي؟)
"""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer


def load_base_model_and_tokenizer(
    model_name: str = "distilgpt2",
) -> tuple:
    """TODO: حمّل النموذج والـ tokenizer، وأضف الرموز الخاصة
    (<|im_start|>, <|im_end|>) إلى الـ tokenizer، ثم وسّع embedding
    الخاص بالنموذج ليتوافق مع المفردات الجديدة
    (model.resize_token_embeddings)."""
    raise NotImplementedError


def create_toy_sft_dataset() -> list[list[ChatMessage]]:
    """TODO: أنشئ يدويًا 30-50 محادثة بسيطة (تعليمة + استجابة مباشرة)
    تغطي: حقائق رياضية بسيطة، أسئلة عامة، تعليمات بسيطة
    (مثال: "اكتب جملة عن الشمس" -> استجابة قصيرة مباشرة)."""
    raise NotImplementedError


def evaluate_before_after(
    model, tokenizer, test_prompts: list[str]
) -> None:
    """TODO: ولّد استجابات للنموذج على test_prompts قبل وبعد SFT،
    واطبع المقارنة جنبًا إلى جنب. راقب: هل يتوقف النموذج بشكل مناسب
    بعد SFT بدلاً من الاستمرار في توليد نص عشوائي؟"""
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: اربط كل الدوال في تجربة متكاملة، وسجّل ملاحظاتك
    # حول الفرق الملموس في السلوك قبل وبعد SFT حتى على نموذج صغير جدًا
    pass
```

---

## 11. 🔗 جسر للفصل التالي

لقد قطعنا الآن الرحلة النظرية الكاملة لبناء LLM من الصفر: جمعنا البيانات (الفصل 20)، صممنا Tokenizer مخصصًا (الفصل 21)، حسبنا المعمارية المثلى عبر Scaling Laws (الفصل 22)، وزّعنا التدريب عبر آلاف الأجهزة (الفصل 23)، أدرنا حلقة Pretraining بأمان (الفصل 24)، وحوّلنا النموذج الأساسي إلى مساعد يتبع التعليمات عبر SFT (هذا الفصل). كل قطعة من هذا اللغز موجودة الآن بشكل منفصل ومفهوم بعمق.

لكن السؤال الطبيعي التالي هو: **كيف تبدو هذه القطع كلها مجتمعة في مشروع واحد متكامل وقابل للتنفيذ الفعلي، ولو على نطاق مصغّر يناسب موارد حاسوبية محدودة؟** هذا بالضبط هو هدف **الفصل السادس والعشرين: مشروع تطبيقي متكامل — تدريب Mini-LLM من الصفر**، الفصل الختامي للجزء الخامس بأكمله، حيث سنجمع كل أدوات ومفاهيم الفصول الست الماضية في كود عملي واحد متماسك، يبني ويُدرّب ويُقيّم نموذجًا لغويًا صغيرًا لكن حقيقيًا، من أول رمز بيانات حتى أول استجابة تتبع تعليمات.

---

## 12. 📚 مراجع للتعمّق

| المرجع | الموضوع |
|---|---|
| Ouyang et al., 2022 — *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT) | الورقة الأساسية لمفهوم SFT+RLHF |
| Wang et al., 2022 — *Self-Instruct: Aligning Language Models with Self-Generated Instructions* | منهجية Self-Instruct الكاملة |
| Taori et al., 2023 — *Stanford Alpaca: An Instruction-Following LLaMA Model* | تطبيق عملي أول مشهور لـSelf-Instruct |
| Xu et al., 2023 — *WizardLM: Empowering Large Language Models to Follow Complex Instructions* | منهجية Evol-Instruct |
| Shumailov et al., 2024 — *AI Models Collapse When Trained on Recursively Generated Data* (Nature) | ظاهرة Model Collapse وآليات الوقاية |
| Zheng et al., 2023 — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* | أسس تقييم جودة الاستجابات الاصطناعية |
| وثائق Hugging Face `trl` (Transformer Reinforcement Learning) | أدوات SFT عملية جاهزة (`SFTTrainer`) |

=======================================================================================================================

---

- **تجربة Python:** [`chapter_25.py`](../../../book_code/examples/chapters/chapter_25.py)
- **دفتر تفاعلي:** [`chapter_25.ipynb`](../../../book_code/notebooks/chapters/chapter_25.ipynb)
