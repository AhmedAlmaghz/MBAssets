## الفصل 17: ضبط التفضيلات (RLHF وDPO) — كيف تعلّم النموذج أن يختار "الأفضل" لا "الصحيح" فقط

## افتتاحية: حكاية الناقد الذي كان يكتفي بكلمة "لا"

في إحدى دور النشر، كان هناك محرر شاب اسمه “ليلى”. كان عملها مراجعة مخطوطات الروايات. كل مخطوط كانت تمرره عبر معيارين: “هل هذا مقبول؟” و“هل هذا جيد؟”. المشكلة أن “مقبول” و“جيد” ليسا نفس الشيء. رواية قد تكون خالية من الأخطاء النحوية (مقبولة)، لكنها مملة. وأخرى قد تحتوي على أخطاء بسيطة (غير مقبولة تقنيًا)، لكنها تأسر القارئ.

في SFT (الفصل السادس عشر)، دربنا النموذج على أن يقول “هذه هي الإجابة”، تمامًا كما لو أن ليلى تلقت مخطوطًا واحدًا فقط لكل رواية، وقيل لها: “هذا هو المخطوط الصحيح”. لكن في العالم الحقيقي، غالبًا ما تكون هناك **إجابات متعددة صحيحة**، وبعضها **أفضل من بعض**. كيف نعلّم النموذج أن يختار الأفضل عندما لا يكون هناك “صحيح” و“خطأ”، بل “أفضل” و“أقل جودة”؟

هذا هو **ضبط التفضيلات (Preference Tuning)**. إنه الفرق بين تعليم النموذج **ماذا يقول** (SFT)، وتعليمه **ماذا يفضّل** عندما تكون هناك خيارات. في هذا الفصل، سنرى كيف تطورت هذه الفكرة من **RLHF** (المعقد، بأربعة نماذج) إلى **DPO** (الأنيق، بنموذجين)، وإلى عائلة كاملة من البدائل (ORPO، KTO، SimPO، GRPO) التي تحل مشاكل محددة. وسنكتشف لماذا أصبح **DPO هو الافتراضي الآمن في 2026**، ومتى يجب أن تختار غيره.

## 17.1 لماذا لا يكفي SFT؟

### 17.1.1 مشكلة "الإجابة الواحدة"

في SFT، لكل تعليمات، نعطي النموذج **إجابة واحدة** (gold response). النموذج يتعلم أن هذه الإجابة هي "الصحيحة". لكن ماذا لو كانت هناك إجابة **أفضل**؟ أو إجابة **أسوأ**؟ SFT لا يخبره. النتيجة: النموذج قد ينتج إجابات “مقبولة” لكنها ليست “ممتازة”، أو قد يقع في أسلوب واحد ولا يتنوع.

> **تشبيه**: SFT مثل تعليم طالب حل مسألة رياضيات بطريقة واحدة. إذا رأى طريقة أخرى، قد لا يعرف أنها صحيحة أيضًا. ضبط التفضيلات مثل إعطائه مسألتين محلولتين، وإخباره: “هذا الحل أفضل من ذاك”. يتعلم **المقارنة**، وليس **النسخ**.

### 17.1.2 ما الذي نريد تحسينه؟

نريد أن يتعلم النموذج:

- **المساعدة (Helpfulness)**: أن يكون مفيدًا، وليس مجرد صحيح.
- **الأمان (Safety)**: أن يرفض الطلبات الضارة، حتى لو كانت صياغتها "مقبولة".
- **الأسلوب (Style)**: أن يكون مهذبًا، واضحًا، ومنظمًا.
- **الصدق (Honesty)**: أن يقول "لا أعرف" بدلًا من اختلاق إجابة.

هذه الصفات **لا يمكن** تعلمها من إجابة واحدة. تحتاج إلى **مقارنات**: “هذه الإجابة أفضل من تلك، لأنها أكثر أمانًا/وضوحًا/صدقًا”.

## 17.2 RLHF: الطريق الكلاسيكي (والمكلف)

### 17.2.1 الفكرة

**Reinforcement Learning from Human Feedback (RLHF)** كان النهج الأول (InstructGPT، 2022). يتكون من ثلاث مراحل:

1. **SFT**: تدريب النموذج على إجابات جيدة.
2. **Reward Model (RM)**: تدريب نموذج منفصل ليتنبأ بـ“كم هذه الإجابة جيدة؟” بناءً على تفضيلات البشر.
3. **PPO**: استخدام التعلم المعزز (Proximal Policy Optimization) لتدريب النموذج على تعظيم “المكافأة” من RM، مع قيد KL يمنعه من الابتعاد كثيرًا عن النموذج الأصلي.

### 17.2.2 لماذا كان معقدًا؟

- **أربعة نماذج في الذاكرة**: Policy، Reference، Reward، Value.
- **PPO حساس للمعاملات الفائقة**: معامل KL، معدل التعلم، حجم الدفعة.
- **Reward Hacking**: النموذج قد يتعلم “خداع” RM بدلًا من أن يكون مفيدًا حقًا.
- **عدم استقرار**: التدريب قد ينهار فجأة.

> **مقارنة**: PPO لا يزال يتفوق على DPO بنحو **1.3–2.9 نقطة** في مهام الاستدلال/البرمجة/الأمان. لكنه مكلف ومعقد. لهذا، فإن **RLHF الكلاسيكي (RM + PPO) أصبح "متقاعدًا" خارج مختبرات الحدود** (OpenAI، Anthropic، DeepSeek).

### 17.2.3 كود توضيحي: Reward Model

````python
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

class RewardModel(nn.Module):
    """
    نموذج مكافأة: يأخذ (prompt + response)، ويعيد درجة عددية.
    """
    def __init__(self, base_model_name="meta-llama/Llama-3.2-1B"):
        super().__init__()
        self.backbone = AutoModelForSequenceClassification.from_pretrained(
            base_model_name, num_labels=1
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits.squeeze(-1)  # (batch,)

def reward_model_loss(chosen_rewards, rejected_rewards):
    """
    خسارة Bradley-Terry: نريد chosen_rewards > rejected_rewards.
    """
    return -torch.nn.functional.logsigmoid(chosen_rewards - rejected_rewards).mean()
````

> **ملاحظة**: هذا مجرد مثال تعليمي. في RLHF الحقيقي، يتم تدريب RM على بيانات تفضيل بشرية، ثم استخدامه في PPO. لكننا لن نبني PPO هنا، لأن DPO يغنينا عنه.

## 17.3 DPO: الثورة التي أبسطت كل شيء

### 17.3.1 الفكرة في سطر واحد

**Direct Preference Optimization (DPO)** (Rafailov et al., 2023) يسأل: لماذا نحتاج إلى نموذج مكافأة منفصل؟ يمكننا اشتقاق دالة خسارة **مباشرة** من بيانات التفضيل الزوجية، دون تعلم RM ودون توليد عينات أثناء التدريب.

النتيجة: **نموذجان فقط** (Policy وReference)، خسارة مُغلقة (closed-form)، تدريب أبسط وأكثر استقرارًا. DPO يقلل تكاليف المحاذاة بنسبة **40–60%**، ويقلل متطلبات الذاكرة بنسبة **33–50%**، مع مطابقة أو تجاوز أداء RLHF في التلخيص والحوار.

### 17.3.2 الرياضيات: كيف يعمل؟

لنفترض أن لدينا:

- x: التعليمات (prompt).
- y_(w): الإجابة المفضلة (chosen).
$- y_{l}$: الإجابة غير المفضلة (rejected).
- π_(θ): النموذج الذي ندرّبه (policy).
- π_(ref): النموذج المرجعي (عادة النموذج بعد SFT، مجمد).

خسارة DPO:

𝓛_(DPO) = -𝔼_((x, y_(w), yₗ)) [ log σ ( β ( log (π_(θ)(y_(w)|x))/(π_(ref)(y_(w)|$x)) - \log (π_{\theta}(y_{l}$|x))/(π_(ref)(yₗ|x)) ) ) ]

حيث β يتحكم في قوة الابتعاد عن النموذج المرجعي (عادة 0.1).

**التفسير**:

- log (π_(θ)(y|x))/(π_(ref)(y|x)): “كم زاد احتمال هذه الإجابة مقارنة بالنموذج المرجعي؟”
- الفرق بين الاثنين: “كم زاد احتمال الإجابة المفضلة أكثر من غير المفضلة؟”
- σ: دالة sigmoid. نريد أن يكون هذا الفرق كبيرًا (موجبًا)، بحيث يكون σ قريبًا من 1.
- β: يمنع النموذج من الابتعاد كثيرًا عن المرجع (KL implicit).

> **تشبيه**: تخيل أن لديك مرجعًا (كتابًا مدرسيًا). DPO يقول: “زد احتمال الإجابات الجيدة، وقلل احتمال الإجابات السيئة، لكن لا تبتعد كثيرًا عن الكتاب المدرسي”. β هو “طول الحبل” الذي يربطك بالكتاب.

### 17.3.3 كود: خسارة DPO من الصفر

````python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps: torch.Tensor,    # (batch,)
    policy_rejected_logps: torch.Tensor,  # (batch,)
    ref_chosen_logps: torch.Tensor,       # (batch,)
    ref_rejected_logps: torch.Tensor,     # (batch,)
    beta: float = 0.1,
):
    """
    حساب خسارة DPO.
    logps: مجموع لوغاريتمات الاحتمالات لتسلسل الإجابة (بعد قناع -100 على التعليمات).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits).mean()

    # للتحليل: هامش التفضيل الضمني
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    margin = (chosen_rewards - rejected_rewards).mean()

    return loss, margin
````

> **نصيحة**: استخدم `F.logsigmoid` بدلًا من `torch.log(torch.sigmoid(...))`، لأنه أكثر استقرارًا عدديًا (يتجنب `log(0)`). هذا تفصيل صغير، لكنه مهم.

### 17.3.4 كيف نحسب `logps`؟

نحتاج إلى **مجموع لوغاريتمات الاحتمالات** لتسلسل الإجابة، مع تجاهل رموز التعليمات.

````python
def compute_logps(model, input_ids, labels, attention_mask):
    """
    يحسب مجموع لوغاريتمات الاحتمالات للرموز التي ليست -100.
    """
    with torch.no_grad() if model.training is False else torch.enable_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    # logits: (batch, seq, vocab)
    # نزيح: logits[:, :-1] تتنبأ بـ labels[:, 1:]
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]

    # log_softmax
    log_probs = F.log_softmax(logits, dim=-1)

    # نجمع فقط حيث labels != -100
    mask = (labels != -100).float()
    # gathered: (batch, seq)
    gathered = log_probs.gather(dim=-1, index=labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    gathered = gathered * mask
    return gathered.sum(dim=-1)  # (batch,)
````

> **تحذير**: إذا لم تستخدم `labels.clamp(min=0)`، فستحصل على خطأ عندما يكون `labels` فيه `-100` (لأن `gather` لا يقبل قيمًا سالبة). القناع (`mask`) يزيل هذه المواضع بعد ذلك، لكن `gather` يحتاج إلى فهرس صالح.

### 17.3.5 حلقة تدريب DPO الكاملة (باستخدام TRL)

الطريقة الأسهل هي استخدام `DPOTrainer` من TRL، الذي يتعامل مع النموذج المرجعي تلقائيًا (ويمنع OOM الشائع من تحميل نسختين كاملتين).

````python
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

# بيانات تفضيل: {"prompt": "...", "chosen": "...", "rejected": "..."}
dataset = load_dataset("json", data_files="preference_data.jsonl", split="train")

training_args = DPOConfig(
    output_dir="./dpo_output",
    beta=0.1,                    # الافتراضي الآمن
    learning_rate=5e-7,          # أقل بكثير من SFT!
    num_train_epochs=1,          # 1-2 حقب فقط
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    loss_type="sigmoid",         # DPO القياسي
    max_length=1024,
    max_prompt_length=512,
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,              # TRL سينشئ مرجعًا تلقائيًا من النموذج الأساسي
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
)

trainer.train()
trainer.save_model("./dpo_final")
````

> **تحذير**: **لا تنقل معدل تعلم SFT إلى DPO**. هذا هو الخطأ الأكثر شيوعًا. DPO يستخدم `5e-7` إلى `1e-6`، وليس `2e-4`. إذا استخدمت معدلًا مرتفعًا، فسيتدهور النموذج بسرعة (Catastrophic Forgetting).

> **نصيحة**: `ref_model=None` مع TRL الحديث يعني أنه سيستخدم النموذج الأساسي كمرجع تلقائيًا. هذا يوفر الذاكرة ويمنع الأخطاء.

## 17.4 العائلة الحديثة: ماذا بعد DPO؟

DPO ليس النهاية. لكل قيد من قيوده، ظهر بديل:

| الطريقة | مشكلة DPO التي تحلها | البيانات المطلوبة | النموذج المرجعي | متى تختارها |
| --- | --- | --- | --- | --- |
| **DPO** | (الأساس) | أزواج (chosen/rejected) | **نعم** | **الافتراضي الآمن**. لديك أزواج نظيفة، وذاكرة كافية |
| **ORPO** | لا يحتاج مرجعًا + يدمج SFT والتفضيل | أزواج | **لا** | ذاكرة محدودة، أو لا يوجد SFT checkpoint منفصل |
| **KTO** | لا يحتاج أزواجًا | **غير مقترنة** (thumbs up/down) | نعم | لديك إعجاب/عدم إعجاب فقط، وليس مقارنات |
| **SimPO** | يحل تحيز الطول | أزواج | **لا** | لاحظت أن DPO يفضل الإجابات الطويلة، ولديك ميزانية ضبط |
| **GRPO** | لا يحتاج نموذج قيمة (critic) | مكافأة قابلة للتحقق (verifiable reward) | يعتمد | مهام الاستدلال (رياضيات، كود) حيث يمكن التحقق آليًا |

> **حقيقة 2026**: دراسة على 240 تشغيلًا بـ H100 وجدت أن **اختيار دالة الخسارة يساوي حوالي 1 نقطة مئوية فقط** في الأداء النهائي. الأهم هو **جودة البيانات** و**اختيار النموذج المرجعي**، وليس “أحدث خسارة”.

### 17.4.1 ORPO: SFT + التفضيل في خطوة واحدة

**ORPO** (Hong et al., 2024) يدمج SFT والتفضيل في خسارة واحدة، **بدون نموذج مرجعي**:

$𝓛_{ORPO} = 𝓛_{SFT} + \lambda \cdot 𝓛_{OR}$

حيث 𝓛_(OR) هي عقوبة على “نسبة الأرجحية” (odds ratio) بين الإجابة المفضلة وغير المفضلة. النتيجة: لا تحتاج إلى SFT منفصل، ولا إلى مرجع. هذا يوفره ذاكرة كبيرة.

````python
# في TRL: استخدم ORPOTrainer
from trl import ORPOTrainer, ORPOConfig

config = ORPOConfig(
    output_dir="./orpo_output",
    learning_rate=8e-6,          # أعلى من DPO قليلًا
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    bf16=True,
)
trainer = ORPOTrainer(model=model, args=config, train_dataset=dataset, tokenizer=tokenizer)
trainer.train()
````

> **متى تختار ORPO؟** عندما تكون الذاكرة محدودة، أو عندما لا يكون لديك SFT checkpoint منفصل تريد البدء منه.

### 17.4.2 KTO: عندما تكون البيانات غير مقترنة

**KTO** (Kahneman-Tversky Optimization) لا يحتاج إلى أزواج. يكفيه **إعجاب/عدم إعجاب** لكل مثال على حدة. هذا مثالي عندما تجمع تعليقات المستخدمين (thumbs up/down) ولا تستطيع تكوين أزواج.

````python
from trl import KTOTrainer, KTOConfig

config = KTOConfig(
    output_dir="./kto_output",
    learning_rate=5e-7,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    bf16=True,
)
trainer = KTOTrainer(model=model, args=config, train_dataset=kto_dataset, tokenizer=tokenizer)
trainer.train()
````

> **تحذير**: **لا تحاول تحويل بيانات غير مقترنة إلى أزواج اصطناعية** لاستخدام DPO. هذا يضيع الإشارة، وقد ينتج أزواجًا غير متسقة. استخدم KTO.

### 17.4.3 GRPO: للاستدلال القابل للتحقق

**GRPO** (Group Relative Policy Optimization)، الذي اشتهر مع **DeepSeek-R1**، لا يحتاج إلى نموذج قيمة (critic). بدلًا من ذلك، لكل تعليمات، يولّد **مجموعة** من الإجابات، ويحسب المكافأة (من نموذج مكافأة أو **مُحقِّق برمجي** مثل اختبارات الوحدة في الكود). ثم يحسب “الميزة النسبية” لكل إجابة مقارنة بمتوسط المجموعة.

````python
from trl import GRPOTrainer, GRPOConfig

config = GRPOConfig(
    output_dir="./grpo_output",
    learning_rate=1e-6,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_generations=4,           # عدد الإجابات لكل تعليمات
    bf16=True,
)
trainer = GRPOTrainer(model=model, args=config, train_dataset=grpo_dataset, tokenizer=tokenizer)
trainer.train()
````

> **متى تختار GRPO؟** في المهام التي يمكنك فيها **التحقق من صحة الإجابة آليًا** (رياضيات، كود، منطق). هذا هو السبب في أن DeepSeek-R1 استخدمه: يمكن التحقق من صحة الحل النهائي برمجيًا.

## 17.5 بناء بيانات التفضيل: الجزء الأصعب

### 17.5.1 كيف نحصل على أزواج (chosen, rejected)؟

1. **من البشر**: عيّنة من الإجابات، ومراجع بشرية تختار الأفضل.
2. **من نموذج أقوى**: استخدم GPT-4 أو Claude لتقييم إجابتين، واختيار الأفضل.
3. **من نماذج مختلفة**: ولّد إجابة من نموذج قوي، وأخرى من نموذج ضعيف. القوية هي “chosen”.
4. **من نفس النموذج بإعدادات مختلفة**: استخدم `temperature` عالية، و`top_k` مختلفة. قيّم النتائج.

> **نصيحة 2026**: دراسة حديثة توصي بأنه يجب أن يكون هناك **فرق جوهري في الجودة** بين `chosen` و`rejected`، وليس مجرد اختلاف في الأسلوب. كما يجب أن يكون النموذج قد تعلم **أساسيات السياق** عبر SFT قبل ضبط التفضيلات. النهج ثنائي المرحلة (SFT ثم DPO/ORPO) يضمن التهيئة الصحيحة.

### 17.5.2 كود: تنسيق بيانات التفضيل

````python
def format_preference_example(example, tokenizer):
    """
    example: {"prompt": "...", "chosen": "...", "rejected": "..."}
    """
    prompt_ids = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
    chosen_ids = tokenizer(example["chosen"], add_special_tokens=False)["input_ids"]
    rejected_ids = tokenizer(example["rejected"], add_special_tokens=False)["input_ids"]

    # input_ids: prompt + chosen (أو rejected)
    # labels: -100 على prompt، ثم رموز الإجابة
    chosen_input = prompt_ids + chosen_ids
    chosen_labels = [-100] * len(prompt_ids) + chosen_ids

    rejected_input = prompt_ids + rejected_ids
    rejected_labels = [-100] * len(prompt_ids) + rejected_ids

    return {
        "prompt_input_ids": prompt_ids,
        "chosen_input_ids": chosen_input,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_input,
        "rejected_labels": rejected_labels,
    }
````

> **تحذير**: تأكد من أن `chosen` و`rejected` لهما نفس `prompt`. وإلا، فالمقارنة غير عادلة. DPO يفترض أن x هو نفسه، والفرق فقط في y.

## 17.6 الأخطاء الشائعة: القائمة السوداء

### 1. استخدام معدل تعلم SFT في DPO

**العرض**: النموذج يتدهور بسرعة، أو ينسى ما تعلمه.

**الحل**: استخدم `5e-7` إلى `1e-6`，وليس `2e-4`.

### 2. تشغيل DPO على نموذج أساسي غير مضبوط بـ SFT

**العرض**: النتائج غير متوقعة، أو النموذج ينتج إجابات غير متماسكة.

**الحل**: ابدأ دائمًا من SFT checkpoint. DPO يفترض أن النموذج يعرف كيف يولد إجابات معقولة.

### 3. `beta` خاطئ

**العرض**: $beta=1.0$ (تحديث ضعيف جدًا) أو $beta=0.01$ (تحديث قوي جدًا، انهيار).

**الحل**: $beta=0.1$ هو الافتراضي الآمن. جرّب `0.05`–`0.2` فقط عند الحاجة.

### 4. نسيان `-100` على رموز التعليمات

**العرض**: DPO يحسب احتمالات التعليمات، والمقارنة تصبح غير صحيحة.

**الحل**: `labels` يجب أن تكون `-100` على `prompt`.

### 5. استخدام بيانات غير مقترنة مع DPO

**العرض**: أزواج اصطناعية غير متسقة، وتدهور في الأداء.

**الحل**: استخدم KTO للبيانات غير المقترنة.

### 6. تحميل نسختين كاملتين من النموذج (Policy + Reference) في الذاكرة

**العرض**: OOM.

**الحل**: استخدم `DPOTrainer` من TRL مع `ref_model=None`، أو استخدم ORPO (بدون مرجع).

### 7. الإفراط في التدريب

**العرض**: `eval_loss` يبدأ في الارتفاع بعد حقبة واحدة.

**الحل**: 1–2 حقب فقط. DPO يتقارب بسرعة، وأكثر من ذلك يسبب Overfitting.

### 8. عدم تقييم الهامش

**العرض**: لا تعرف إذا كان النموذج يتعلم التفضيل فعلًا.

**الحل**: راقب `margin` (الفرق بين مكافأة chosen وrejected). يجب أن يزداد.

### 9. استخدام DPO لمهام الاستدلال المعقدة

**العرض**: النتائج أقل من PPO/GRPO.

**الحل**: للمهام التي يمكن التحقق منها آليًا، استخدم GRPO. للمهام العامة، DPO كافٍ.

### 10. تجاهل تحيز الطول

**العرض**: النموذج يفضل الإجابات الطويلة دائمًا.

**الحل**: استخدم SimPO (الذي يطبع الطول)، أو أضف عقوبة على الطول في DPO.

## 17.7 أفضل الممارسات: قائمة المهندس المحترف

1. **DPO هو الافتراضي الآمن**. $beta=0.1$، `lr=5e-7`، 1–2 حقب.
2. **ابدأ من SFT checkpoint**، وليس من نموذج أساسي.
3. **لا تنقل معدل تعلم SFT إلى DPO**. هذا خطأ شائع.
4. **راقب `margin` و`eval_loss`**، وليس فقط `train_loss`.
5. **استخدم ORPO** إذا كانت الذاكرة محدودة أو لا يوجد SFT منفصل.
6. **استخدم KTO** للبيانات غير المقترنة (thumbs up/down).
7. **استخدم GRPO** للمهام القابلة للتحقق (رياضيات، كود).
8. **لا تحول البيانات غير المقترنة إلى أزواج** لاستخدام DPO. استخدم KTO.
9. **تأكد من أن `chosen` و`rejected` لهما نفس `prompt`**.
10. **ادمج المحولات بعد DPO** إذا كنت تستخدم LoRA.
11. **قارن مع خط أساس**: SFT فقط. هل DPO حسّن الأداء فعلًا؟
12. **اختيار النموذج المرجعي مهم**. دراسة 2026 وجدت أن اختيار مرجع أفضل يمكن أن يحسن “win rate” بنسبة تصل إلى **67.6%**.

## 17.8 تمرين شامل: مختبر التفضيلات

### السيناريو

لديك SFT checkpoint لنموذج `Llama-3.2-1B` (من الفصل السادس عشر)، و5,000 زوج تفضيل عربي (chosen/rejected). تريد تحسين جودة الإجابات (وضوحًا، أمانًا، فائدة).

### المطلوب

1. **نظّف البيانات**: تأكد من أن `prompt` نفسه لكل زوج، وأن `chosen` و`rejected` يختلفان جوهريًا.
2. **شغّل DPO** بـ $beta=0.1$، `lr=5e-7`، حقبة واحدة. راقب `margin` و`eval_loss`.
3. **قارن** مع SFT checkpoint على 20 سؤالًا. هل الإجابات أصبحت أفضل؟
4. **جرّب ORPO** (بدون مرجع). قارن الذاكرة والجودة.
5. **جرّب KTO** إذا كانت لديك بيانات غير مقترنة (يمكنك تحويل بعض الأزواج إلى إعجاب/عدم إعجاب).
6. **اختبر تحيز الطول**: هل DPO يفضل الإجابات الطويلة؟ إذا نعم، جرّب SimPO.
7. **اكتب تقريرًا**: ما الطريقة التي أعطت أفضل جودة؟ ما التكلفة؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

استخدم **GRPO** على مهمة رياضيات بسيطة (مثل جمع أعداد). استخدم `sympy` أو `eval` للتحقق من صحة الإجابة. قارن مع DPO على نفس البيانات (إذا أمكن تكوين أزواج).

### تمرين بحثي

اقرأ ورقة **“Is DPO Superior to PPO for LLM Alignment?”** (Xu et al., 2024). ما الحجة التي تقدمها؟ متى يتفوق PPO؟ هل تستطيع تصميم تجربة صغيرة لاختبارها؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **SFT يعلم “ماذا يقول”. ضبط التفضيلات يعلم “ماذا يفضل”**.
2. **RLHF (RM + PPO) معقد ومكلف**، وأصبح “متقاعدًا” خارج مختبرات الحدود.
3. **DPO هو الافتراضي في 2026**. نموذجان، خسارة مغلقة، تكلفة أقل بـ 40–60%.
4. **ORPO** يدمج SFT والتفضيل، بدون مرجع. **KTO** للبيانات غير المقترنة. **SimPO** لتحيز الطول. **GRPO** للاستدلال القابل للتحقق.
5. **$beta=0.1$، `lr=5e-7`، 1–2 حقب** هي نقطة البداية.
6. **لا تبدأ DPO من نموذج أساسي**. ابدأ من SFT.
7. **اختيار الخسارة أقل أهمية من جودة البيانات**. ركز على البيانات.
8. **الأخطاء الشائعة قاتلة**: معدل تعلم SFT، `beta` خاطئ، نسيان `-100`، الإفراط في التدريب.
9. **القياس هو الحكم**. راقب `margin`، `eval_loss`، وقارن مع SFT.
10. **كل طريقة لها حالة استخدام**. لا تتبع “أحدث صيحة” دون فهم.

## افتتاحية الفصل الثامن عشر: “الاستدلال والتوليد”

في الفصل التالي، سنغادر تدريب النموذج، وندخل **وقت الاستخدام**: كيف نولّد النص؟ ما الفرق بين Greedy وBeam Search وTop-k وTop-p؟ كيف نستخدم KV Cache لتسريع التوليد؟ وكيف نتحكم في “الإبداع” (temperature) و“الطول” (max_tokens) دون أن يفقد النموذج تماسكه؟

> **سؤال يفتح الشهية**: هل تعلم أن `temperature` العالية جدًا تنتج نصًا غير متماسك، والمنخفضة جدًا تجعل النموذج مملًا ومتكررًا؟ أين “المنطقة الذهبية”؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![من PPO إلى DPO: نفس الهدف، نصف العتاد](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f18_dpo.png)
*شكل 17.1: من PPO إلى DPO: نفس الهدف، نصف العتاد*
