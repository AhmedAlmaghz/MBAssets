## الفصل 16: الضبط الدقيق (SFT) والضبط الفعّال (LoRA/QLoRA) — كيف تعلّم نموذجًا أن يطيع دون أن تعيد بناءه

## افتتاحية: حكاية الحصان الذي يعرف كل شيء ولا يفهم شيئًا

في إحدى المزارع، كان هناك حصان قوي، سريع، يعرف كل تضاريس الأرض. يستطيع أن يركض لساعات دون تعب، ويتجنب الحفر، ويجد الطريق في الضباب. لكنه لم يكن **مدربًا على الاستجابة للأوامر**. إذا قلت له “توقف”، يستمر. إذا قلت “اذهب يمينًا”، يذهب شمالًا. كان حصانًا ممتازًا في **اللغة**، لكنه لا يفهم **التعليمات**.

نموذج Pre-training (الذي بنيناه في الفصول السابقة) هو ذلك الحصان. يعرف اللغة، النحو، الدلالة، وبعض المعرفة العامة. لكنه لم يتعلم **كيف يطيع**. إذا سألته “ما عاصمة فرنسا؟”، فقد يكمل النص: “ما عاصمة فرنسا؟ هل تسأل عن باريس؟” أو “ما عاصمة فرنسا؟ سؤال جيد. عاصمة إيطاليا هي روما”. هو لا يتبع التعليمات، بل **يكمل النص**. وهذا هو الفرق بين نموذج “يكمل” ونموذج “يجيب”.

**Supervised Fine-Tuning (SFT)** هو تدريب الحصان على الأوامر. نعطيه أمثلة: “سؤال: ما عاصمة فرنسا؟ ← جواب: باريس”. “سؤال: لخص هذا النص ← جواب: ...”. النموذج يتعلم أن **بعد السؤال، تأتي الإجابة**، وليس مجرد أي نص. لكن تدريب نموذج بحجم 7B أو 70B **بالكامل** على SFT مكلف جدًا: يحتاج إلى ذاكرة هائلة، ووقت طويل، وقد ينسى النموذج ما تعلمه (Catastrophic Forgetting).

هنا يأتي **LoRA** (Low-Rank Adaptation) و**QLoRA** (Quantized LoRA). الفكرة: بدلًا من تعديل **كل** أوزان النموذج، نضيف **مصفوفات صغيرة** بجانب الأوزان الأصلية، وندربها فقط. النتيجة: **أقل من 1% من المعاملات قابلة للتدريب**، وذاكرة أقل بكثير، وجودة تقارب الضبط الكامل في كثير من الحالات. QLoRA يذهب أبعد: يخزن النموذج الأساسي في **4 بت** (NF4)، فيصبح تدريب نموذج 13B ممكنًا على GPU بـ 24 غيغابايت، ونموذج 65B على GPU واحدة بـ 48 غيغابايت.

هذا الفصل هو دليل تحويل الحصان إلى حصان مطيع، دون أن تفقد قوته.

## 16.1 SFT: ماذا نعلّم النموذج، وكيف؟

### 16.1.1 الفرق بين Pre-training وSFT

|  | **Pre-training** | **SFT** |
| --- | --- | --- |
| **الهدف** | توقع الرمز التالي في نص عام | توقع الإجابة الصحيحة بعد تعليمات |
| **البيانات** | تريليونات من الرموز (ويب، كتب) | آلاف إلى ملايين من أزواج (تعليمات، إجابات) |
| **دالة الخسارة** | Cross-Entropy على كل الرموز | Cross-Entropy على رموز **الإجابة فقط** |
| **النتيجة** | نموذج “يكمل النص” | نموذج “يتبع التعليمات” |
| **التكلفة** | ملايين الدولارات | مئات إلى آلاف الدولارات |

### 16.1.2 تنسيق البيانات: كيف نحوّل (تعليمات، إجابات) إلى تسلسل؟

النموذج لا يفهم “سؤال” و“جواب” ككيانين منفصلين. ندمجهما في **تسلسل واحد**، مع **قناع** يخبر النموذج أي الرموز يجب أن يتنبأ بها (الإجابة) وأيها يجب أن يتجاهلها (التعليمات).

مثال باستخدام **Chat Template** (نمط LLaMA 3):

````txt
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

ما عاصمة فرنسا؟<|eot_id|><|start_header_id|>assistant<|end_header_id|>

باريس.<|eot_id|>
````

**مفتاح SFT**: دالة الخسارة تُحسب فقط على رموز **الإجابة** (`باريس.<|eot_id|>`)، وليس على رموز التعليمات. هذا يمنع النموذج من “تعلم نسخ السؤال”، ويجعله يركز على توليد الإجابة.

### 16.1.3 كود: تجهيز بيانات SFT مع قناع

````python
import torch
from transformers import AutoTokenizer

def format_sft_example(example, tokenizer):
    """
    example: {"instruction": "...", "response": "..."}
    يُرجع input_ids و labels مع -100 على رموز التعليمات.
    """
    # بناء النص الكامل باستخدام chat template
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    # ترميز النص الكامل
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    # لبناء labels، نكرر الترميز على التعليمات فقط لمعرفة طولها
    prompt_messages = [{"role": "user", "content": example["instruction"]}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    prompt_len = len(prompt_ids)
    labels = [-100] * prompt_len + full_ids[prompt_len:]

    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
````

> **تحذير**: إذا نسيت `-100` على رموز التعليمات، فسيتعلم النموذج توقع السؤال نفسه، وليس الإجابة. هذا خطأ شائع يؤدي إلى نموذج “يكرر السؤال” بدلًا من الإجابة عنه.

> **نصيحة**: استخدم `tokenizer.apply_chat_template` بدلًا من كتابة القالب يدويًا. كل نموذج له قالبه الخاص (LLaMA 3، Qwen، Mistral، Gemma). القالب الخاطئ يسبب تدهورًا كبيرًا.

## 16.2 LoRA: كيف نضيف أقل من 1% من المعاملات؟

### 16.2.1 الفكرة الرياضية

لنأخذ مصفوفة وزن مجمدة $W_{0} \in \mathbb{R}^{d \times k}$. بدلًا من تحديثها بالكامل، نضيف تحديثًا منخفض الرتبة:

$W = W_{0} + \Delta W = W_{0} + \alpha/r B A$

حيث:

$- A \in \mathbb{R}^{r \times k}$: مصفوفة الإسقاط “الهابط” (down-projection).
$- B \in \mathbb{R}^{d \times r}$: مصفوفة الإسقاط “الصاعد” (up-projection).
- r ≪ min(d, k): الرتبة (rank)، عادة 8–64.
- α: معامل التحجيم (scaling).

**التهيئة**: B = 0 وA عشوائي. في الخطوة 0، $\Delta W = 0$، فالنموذج يتصرف **تمامًا** كالنموذج الأساسي. هذا يضمن أن التدريب يبدأ من نقطة مستقرة.

### 16.2.2 لماذا يوفر الذاكرة؟

في الضبط الكامل، لكل معامل:

- وزن (2 بايت في BF16)
- تدرج (2 بايت)
- حالة المحسّن (Adam: 8 بايت لـ m وv في FP32)

= **12 بايت لكل معامل** لنموذج 7B: ~84 غيغابايت.

في LoRA:

- النموذج الأساسي مجمد: **2 بايت لكل معامل** (14 غيغابايت لـ 7B).
- المحولات فقط لها تدرجات وحالات محسّن: **~0.1% من المعاملات**.

النتيجة: ذاكرة أقل بـ 4× تقريبًا، وأحيانًا أكثر.

### 16.2.3 أين نضع المحولات؟ (Target Modules)

| الخيار | ما يُعدَّل | متى تختاره |
| --- | --- | --- |
| **`q_proj`, `v_proj`** | فقط Q وV في الانتباه | التقليد الكلاسيكي (الورقة الأصلية). أقل ذاكرة، لكن قدرة محدودة |
| **`all-linear`** | كل الطبقات الخطية (Q، K، V، O، FFN) | **الافتراضي في 2026**. أفضل توازن بين القدرة والذاكرة |
| **`all-linear` + rank أعلى** | كل شيء، بسعة أكبر | عندما تحتاج إلى مزيد من القدرة (بيانات كبيرة، مهمة معقدة) |

> **نصيحة 2026**: ابدأ بـ `target_modules="all-linear"` و`r=16`. هذا هو الإعداد الموصى به من معظم الأدلة الحديثة. لا تبدأ بـ `q_proj, v_proj` فقط إلا إذا كنت محدود الذاكرة جدًا.

### 16.2.4 الرتبة (r) وAlpha: كيف تختار؟

| المعامل | القيمة الافتراضية | النطاق | ملاحظات |
| --- | --- | --- | --- |
| **`r`** | 16 | 8–64 | أعلى = قدرة أكبر، ذاكرة أكبر. ابدأ 16، وزد إلى 32 أو 64 عند نقص التخصيص (underfitting) |
| **`lora_alpha`** | `r` (أو `2r`) | 8–128 | يتحكم في قوة التحديث. `alpha = r` آمن. إذا كان النموذج لا يتعلم، جرّب `alpha = 2r` |
| **`lora_dropout`** | 0.0–0.1 | 0.0–0.1 | عادة 0.05. زدها إذا كان هناك إفراط في التخصيص |

> **قاعدة عملية**: `alpha / r` هو “معدل التعلم الفعلي” للمحول. إذا كان `alpha = r`، فالمعدل 1. إذا كان `alpha = 2r`، فالمعدل 2 (تحديث أقوى). ابدأ بـ `alpha = r`، وعدّل إذا لزم.

### 16.2.5 كود: إعداد LoRA باستخدام PEFT

````python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,          # alpha = r
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",            # لا تدرب bias
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# مثال: trainable params: 2,162,688 || all params: 1,238,468,608 || trainable%: 0.17%
````

## 16.3 QLoRA: عندما لا يتسع النموذج في الذاكرة

### 16.3.1 ما الذي يفعله QLoRA بالضبط؟

QLoRA لا يغير LoRA. إنه يضيف **ثلاث تقنيات** لتقليل ذاكرة النموذج الأساسي:

1. **NF4 (4-bit NormalFloat)**: تنسيق 4 بت مصمم خصيصًا لتوزيع أوزان المحوّل (ذي المتوسط الصفري). يستخدم 16 مستوى غير خطي، ويحقق دقة أفضل من INT4 التقليدي.
2. **التكميم المزدوج (Double Quantization)**: يكمّم **ثوابت التكميم** نفسها، مما يوفر ~0.4 بت إضافي لكل معامل.
3. **المحسّنات المرقّمة (Paged Optimizers)**: تستخدم الذاكرة الموحدة (unified memory) لنقل حالات المحسّن إلى CPU عند الحاجة، مما يمنع OOM أثناء ارتفاع ذروة التنشيط.

النتيجة: النموذج الأساسي يُخزَّن في ~4 بت، لكنه **يُفكّ تكميمه عند الطلب** لكل عملية ضرب مصفوفات. المحولات (LoRA) تبقى في BF16 أو FP32.

### 16.3.2 الأرقام

| النموذج | LoRA (BF16) | QLoRA (4-bit) | التوفير |
| --- | --- | --- | --- |
| **7B** | ~16 GB | ~6 GB | ~62% |
| **13B** | ~28 GB | ~10 GB | ~64% |
| **70B** | ~140 GB | ~48 GB | ~66% |

> **تحذير**: QLoRA **لا يقلل ذاكرة التنشيط (activations)**. إذا كان لديك سياق طويل جدًا أو دفعة كبيرة، فقد تظل بحاجة إلى `gradient_checkpointing`. QLoRA يقلل **ذاكرة الأوزان المجمدة** فقط.

### 16.3.3 كود: إعداد QLoRA

````python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NF4
    bnb_4bit_use_double_quant=True,      # التكميم المزدوج
    bnb_4bit_compute_dtype=torch.bfloat16, # الحساب في BF16
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    quantization_config=bnb_config,
    device_map="auto",
)

# يجب استدعاء هذا قبل get_peft_model!
from peft import prepare_model_for_kbit_training
model = prepare_model_for_kbit_training(model)

model = get_peft_model(model, lora_config)
````

> **خطأ شائع قاتل**: نسيان `prepare_model_for_kbit_training`. بدونه، لا يتم تجميد النموذج الأساسي بشكل صحيح، أو لا يتم تحويل LayerNorm إلى FP32، وقد تحصل على `NaN` أو تدهور في الأداء.

## 16.4 حلقة التدريب الكاملة: SFT مع LoRA/QLoRA

### 16.4.1 باستخدام `SFTTrainer` من TRL (الأسهل)

````python
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

dataset = load_dataset("json", data_files="sft_data.jsonl", split="train")

training_args = SFTConfig(
    output_dir="./sft_lora_output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,
    max_length=1024,
    packing=False,                # ابدأ بدون packing
    dataset_text_field="text",    # أو استخدم formatting_func
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
)

trainer.train()
trainer.save_model("./sft_lora_final")
````

> **نصيحة**: `learning_rate=2e-4` هو نقطة البداية الموصى بها لـ LoRA/QLoRA. هذا أعلى بحوالي 10× من الضبط الكامل، لأن المحولات صغيرة وتحتاج إلى تحديثات أكبر.

### 16.4.2 حلقة تدريب يدوية (للفهم الكامل)

إذا أردت التحكم الكامل، إليك الحلقة:

````python
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

def train_lora(model, train_dataset, tokenizer, config):
    device = "cuda"
    model.train()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr"],
        weight_decay=0.01,
    )

    def collate_fn(batch):
        # batch: قائمة من dicts مع input_ids و labels
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            input_ids[i, :n] = x["input_ids"]
            labels[i, :n] = x["labels"]
            attention_mask[i, :n] = 1
        return input_ids, labels, attention_mask

    loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                        shuffle=True, collate_fn=collate_fn)

    total_steps = len(loader) * config["epochs"] // config["accum_steps"]
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.03),
        num_training_steps=total_steps,
    )

    global_step = 0
    for epoch in range(config["epochs"]):
        for step, (input_ids, labels, attention_mask) in enumerate(loader):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / config["accum_steps"]

            loss.backward()

            if (step + 1) % config["accum_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()), 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    print(f"Epoch {epoch}, Step {global_step}, Loss: {loss.item() * config['accum_steps']:.4f}")

    return model
````

> **تحذير**: في QLoRA، لا تستخدم `torch.autocast` مع `dtype=torch.bfloat16` حول النموذج **إذا** كان `bnb_4bit_compute_dtype=torch.bfloat16` مضبوطًا بالفعل. قد يسبب تعارضًا. اتبع وصفة `SFTTrainer` أو استخدم `autocast` فقط إذا كنت متأكدًا.

## 16.5 بعد التدريب: الدمج والنشر

### 16.5.1 دمج المحولات (Merging)

أحد أجمل جوانب LoRA: يمكن **دمج** المحولات في النموذج الأساسي بعد التدريب، فيصبح النموذج النهائي **بنفس حجم النموذج الأصلي**، دون أي تأخير إضافي في الاستدلال.

````python
from peft import PeftModel

# تحميل النموذج الأساسي (بدون تكميم إذا أردت الدمج)
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# تحميل المحولات
peft_model = PeftModel.from_pretrained(base_model, "./sft_lora_final")

# دمج
merged_model = peft_model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")
````

> **تحذير**: لا تدمج محولات QLoRA مباشرة في نموذج **مكمم**. الدمج يتطلب نموذجًا أساسيًا بدقة كاملة (BF16/FP16). إذا كنت تريد نشر QLoRA، فإما تدمج المحولات في نسخة BF16، أو تخدم المحولات منفصلة (مثل vLLM مع دعم multi-LoRA).

### 16.5.2 النشر: محولات منفصلة أم مدموجة؟

|  | **مدموجة** | **منفصلة (Adapter Serving)** |
| --- | --- | --- |
| **الحجم** | حجم النموذج الأساسي | النموذج الأساسي + محولات صغيرة |
| **زمن الاستدلال** | لا تأخير إضافي | تأخير ضئيل (يُحسب المحول لكل forward) |
| **المرونة** | محول واحد لكل نشر | **محولات متعددة على نفس القاعدة** (multi-LoRA) |
| **متى تختار** | محول واحد، أقصى أداء | عدة مهام/عملاء، توفير ذاكرة |

> **نصيحة 2026**: إذا كنت تخدم عدة محولات (مثلًا، عميل A لخدمة العملاء، عميل B للترجمة)، فاستخدم **multi-LoRA serving** (vLLM، Fireworks، Together). تحمّل النموذج الأساسي مرة واحدة، وتبدّل المحولات عند الطلب.

## 16.6 الأخطاء الشائعة: القائمة السوداء

### 1. نسيان `-100` على رموز التعليمات

**العرض**: النموذج يتعلم نسخ السؤال، ولا يجيب.

**الحل**: ابنِ `labels` بحيث تكون `-100` على كل رموز التعليمات.

### 2. عدم استخدام `prepare_model_for_kbit_training` مع QLoRA

**العرض**: `NaN`، أو تدهور في الأداء.

**الحل**: استدعها **قبل** `get_peft_model`.

### 3. اختيار `target_modules` خاطئ

**العرض**: النموذج لا يتعلم، أو يتعلم ببطء.

**الحل**: استخدم `"all-linear"` افتراضيًا. تحقق من أسماء الوحدات في نموذجك (`model.named_modules()`).

### 4. `learning_rate` منخفض جدًا

**العرض**: النموذج لا يتعلم (لأن LoRA تحتاج LR أعلى).

**الحل**: ابدأ بـ `2e-4`، وليس `5e-5` (المناسب للضبط الكامل).

### 5. `alpha` غير متناسب مع `r`

**العرض**: تحديثات ضعيفة جدًا أو قوية جدًا.

**الحل**: `alpha = r` أو `alpha = 2r`. لا تستخدم `alpha=128` مع `r=8` دون سبب.

### 6. نسيان `gradient_checkpointing`

**العرض**: OOM أثناء التدريب، خاصة مع السياقات الطويلة.

**الحل**: `gradient_checkpointing=True` (يوفر ذاكرة التنشيط، مقابل ~20% بطء).

### 7. `packing=True` دون فهم

**العرض**: تسريب في دالة الخسارة (النموذج يرى إجابات من أمثلة أخرى).

**الحل**: ابدأ بـ `packing=False`. إذا استخدمت `packing`، فتأكد من أن `SFTTrainer` يتعامل مع `labels` بشكل صحيح.

### 8. دمج QLoRA في نموذج مكمم

**العرض**: خطأ أو نتائج سيئة.

**الحل**: ادمج في نسخة BF16 من النموذج الأساسي.

### 9. عدم تقييم على مجموعة تحقق

**العرض**: النموذج يحفظ بيانات التدريب، ويفشل في الإنتاج.

**الحل**: قسّم بياناتك، وراقب `eval_loss` و`LLM-as-a-Judge`.

### 10. استخدام قالب محادثة خاطئ

**العرض**: النموذج لا يستجيب بشكل صحيح.

**الحل**: استخدم `tokenizer.apply_chat_template`، وتأكد من القالب الصحيح للنموذج.

## 16.7 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ LoRA/QLoRA، وليس الضبط الكامل**. في 2026، المحولات هي الافتراضي.
2. **`r=16`، `alpha=16`، `target_modules="all-linear"`، `lr=2e-4`**. هذه نقطة البداية الآمنة.
3. **إذا لم يتسع النموذج في الذاكرة، انتقل إلى QLoRA** قبل شراء GPU أكبر.
4. **استخدم `prepare_model_for_kbit_training`** مع QLoRA. لا تنسَ.
5. **أضف `gradient_checkpointing=True`** للسياقات الطويلة.
6. **لا تنسَ `-100` على رموز التعليمات**. هذا هو جوهر SFT.
7. **استخدم `apply_chat_template`**، وليس قالبًا يدويًا.
8. **راقب `eval_loss`**، وليس فقط `train_loss`. SFT عرضة للإفراط في التخصيص.
9. **ابدأ بـ 1–3 حقب**. أكثر من ذلك نادرًا ما يفيد، وغالبًا يضر.
10. **ادمج المحولات للنشر** إذا كنت تخدم محولًا واحدًا. استخدم multi-LoRA إذا كنت تخدم عدة محولات.
11. **وثّق كل قرار**: `r`، `alpha`، `target_modules`، `lr`. "لماذا هذا المحول أفضل؟" سؤال ستحتاج الإجابة عليه.
12. **لا تبدأ بـ QLoRA إذا كان LoRA يناسب ذاكرتك**. LoRA أسرع وأدق قليلًا.

## 16.8 تمرين شامل: مختبر الضبط الدقيق

### السيناريو

لديك نموذج `Llama-3.2-1B`، وتريد ضبطه ليكون مساعدًا عربيًا يجيب على أسئلة المستخدمين بأسلوب مهذب ومفيد. لديك 5,000 زوج (تعليمات، إجابات) بالعربية. GPU واحدة بـ 16 غيغابايت.

### المطلوب

1. **جهّز البيانات**: حمّل الأزواج، طبّق قالب المحادثة، أنشئ `input_ids` و`labels` مع `-100` على التعليمات.
2. **جرّب LoRA** (BF16) مع `r=16`، `alpha=16`، `all-linear`، `lr=2e-4`. درّب 3 حقب.
3. **قِس `train_loss` و`eval_loss`**. هل هناك إفراط في التخصيص؟
4. **جرّب QLoRA** (NF4 + double quant). قارن الذاكرة والسرعة والجودة.
5. **ولّد 10 إجابات** من أسئلة لم يرها النموذج. قيّمها يدويًا (أو بـ LLM-as-a-Judge).
6. **ادمج المحولات**، واختبر الاستدلال. هل هناك فرق في الجودة؟
7. **جرّب `r=32` و`r=64`**. هل تتحسن الجودة؟ هل تستحق الذاكرة الإضافية؟
8. **اكتب تقريرًا**: ما الإعداد الأمثل؟ ما المقايضات؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

استخدم **DoRA** (Weight-Decomposed Low-Rank Adaptation) بدلًا من LoRA. نفس ميزانية المعاملات، لكن أداء أفضل عادةً. قارن `eval_loss` ووقت التدريب.

### تمرين بحثي

اقرأ ورقة **“LoRA Learns Less and Forgets Less”**. ما الحجة التي تقدمها؟ متى يكون الضبط الكامل أفضل من LoRA؟ (تلميح: عندما تكون البيانات كبيرة جدًا ونسبة إلى سعة المحول.)

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **SFT يحوّل نموذجًا “يكمل” إلى نموذج “يطيع”**. المفتاح هو `-100` على رموز التعليمات.
2. **LoRA يضيف أقل من 1% من المعاملات**، ويوفر ذاكرة هائلة، ويطابق الضبط الكامل في كثير من الحالات.
3. **QLoRA يخزن النموذج الأساسي في 4 بت**، ويسمح بتدريب 13B على 24 غيغابايت، و65B على 48 غيغابايت.
4. **`r=16`، `alpha=16`، `all-linear`، `lr=2e-4`** هي نقطة البداية في 2026.
5. **`prepare_model_for_kbit_training`** ضرورية مع QLoRA. لا تنسَ.
6. **الدمج** يجعل المحول جزءًا من النموذج، دون تأخير في الاستدلال.
7. **multi-LoRA serving** يسمح بخدمة عدة محولات على نفس القاعدة.
8. **الأخطاء الشائعة قاتلة**: نسيان `-100`، LR منخفض جدًا، `target_modules` خاطئ، دمج QLoRA في نموذج مكمم.
9. **القياس هو الحكم**. قارن LoRA وQLoRA، وجرّب `r` مختلفة.
10. **لا تبدأ من الصفر**. ابدأ من نموذج مُدرَّب مسبقًا، وأضف محولًا صغيرًا. هذا هو فن 2026.

## افتتاحية الفصل السابع عشر: “ضبط التفضيلات (RLHF وDPO)”

في الفصل التالي، سنغادر SFT (حيث نعلم النموذج “ماذا يقول”)، وندخل **ضبط التفضيلات** (حيث نعلمه “ماذا يفضل”). كيف نجعل النموذج يختار الإجابة “الأفضل” عندما تكون هناك إجابات متعددة صحيحة؟ سنرى لماذا كان RLHF معقدًا (4 نماذج)، وكيف بسّط DPO العملية (نموذجان فقط)، ومتى يكون كل منهما مناسبًا.

> **سؤال يفتح الشهية**: هل تعلم أن DPO يمكن أن يحقق نتائج مماثلة لـ RLHF بدون نموذج مكافأة منفصل، وبدون توليد عينات أثناء التدريب؟ كيف يعمل؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![LoRA: زيادة صغيرة فوق أوزان جامدة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f17_lora.png)
*شكل 16.1: LoRA: زيادة صغيرة فوق أوزان جامدة*
