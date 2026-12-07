## الفصل 27: بناء VLM عمليًا من نموذج موجود — من الصفر إلى نموذج يرى بالعربية

## افتتاحية: حكاية النجار الذي بنى طاولة من قطع جاهزة

في ورشة نجارة، طُلب من نجار شاب بناء **طاولة قهوة** أنيقة. كان أمامه خياران: يقطع الأشجار بنفسه، ويجفف الخشب، ويصنع الألواح من الصفر. أو يذهب إلى مستودع مليء بقطع جاهزة: سطح مستوٍ، أربع أرجل، براغٍ. اختار الثاني. في يوم واحد، كانت الطاولة جاهزة. لم يكن أقل مهارة. كان فقط **أذكى**.

بناء VLM من الصفر يشبه قطع الأشجار. يحتاج إلى مليارات من أزواج (صورة، نص)، وآلاف GPU-ساعات، وفريق. لكن بناء VLM **من نموذج موجود** يشبه تجميع الطاولة من قطع جاهزة. تختار LLM جيدًا (السطح)، وVision Encoder جيدًا (الأرجل)، وProjector (البراغي)، ثم تدرّبها معًا. النتيجة: VLM يعمل في **أقل من يوم**، على **GPU واحدة**، بكود **أقل من 500 سطر**.

هذا الفصل هو دليل ذلك النجار. سنبني **VLM عربيًا**، خطوة بخطوة، بكود كامل، من اختيار النموذج إلى النشر. وسنكتشف أن **البيانات** أهم من المعمارية، وأن **التجميد الصحيح** أهم من التعقيد، وأن **التقييم** ليس ترفًا.

## 27.1 الاستراتيجية: لماذا لا تبدأ من الصفر؟

### 27.1.1 التكلفة الحقيقية

| المسار | البيانات | العتاد | الوقت | التكلفة التقديرية |
| --- | --- | --- | --- | --- |
| **من الصفر** (LLaVA-style) | 558K (alignment) + 665K (SFT) | 8×A100 (80GB) | أسبوعان | \$30,000+ |
| **من نموذج موجود** (LoRA + Projector) | 10K (alignment) + 5K (SFT) | 1×RTX 4090 (24GB) | يوم واحد | <\$50 |

> **درس**: 99% من المشاريع لا تحتاج إلى بناء VLM من الصفر. استخدم نموذجًا موجودًا، وأضف طبقة Projector، واضبطها على بياناتك. إذا نجح، كبّر لاحقًا.

### 27.1.2 ماذا نبني في هذا الفصل؟

**الهدف**: VLM عربي بسيط يجيب على أسئلة عن الصور العربية (لافتات، منتجات، مشاهد)، ويقرأ النص (OCR بسيط).

**المكونات**:

- **LLM**: `Qwen2.5-1.5B-Instruct` (يدعم العربية، صغير بما يكفي لـ 24GB).
- **Vision Encoder**: `SigLIP-SO400M` (1024 بُعد، ممتاز للعربية).
- **Projector**: MLP (طبقتان خطيتان).
- **التدريب**: Projector فقط (المرحلة 1)، ثم LoRA على LLM (المرحلة 2).

> **نصيحة**: إذا كان لديك 24GB، فـ `Qwen2.5-1.5B` + `SigLIP-SO400M` + MLP يمكن تدريبهما بـ **QLoRA 4-bit** على بيانات 5K في ساعات. ابدأ هنا، ثم كبّر.

## 27.2 اختيار المكونات: القطع الجاهزة

### 27.2.1 اختيار LLM

| النموذج | الحجم | العربية | متى تختاره |
| --- | --- | --- | --- |
| `Qwen2.5-1.5B-Instruct` | 1.5B | ✅ جيد | **البداية المثالية** (24GB) |
| `Qwen2.5-7B-Instruct` | 7B | ✅ ممتاز | 40GB+ |
| `Llama-3.2-3B-Instruct` | 3B | ✅ جيد | بديل جيد |
| `Aya-23-8B` | 8B | ✅✅ ممتاز للعربية | إذا كانت العربية أولوية |
| `ALLaM-7B` | 7B | ✅✅ (سعودي) | سياق ثقافي سعودي |

> **نصيحة**: لـ VLM عربي، `Qwen2.5-1.5B-Instruct` نقطة البداية. إذا أردت جودة أفضل، `Aya-23-8B` أو `Qwen2.5-7B` مع QLoRA.

### 27.2.2 اختيار Vision Encoder

| النموذج | الأبعاد | الرقع | ملاحظات |
| --- | --- | --- | --- |
| `SigLIP-SO400M-patch14-384` | 1152 | 729 (27×27) | **الافتراضي في 2026** |
| `SigLIP2-SO400M` | 1152 | 729 | أحدث، أفضل قليلًا |
| `CLIP-ViT-L/14-336` | 1024 | 576 | كلاسيكي (LLaVA) |
| `DINOv2-L` | 1024 | 576 | ممتاز للتفاصيل البصرية |

> **نصيحة**: `SigLIP-SO400M` هو الأفضل للعربية. ينتج 729 رمزًا (لكل صورة 384×384)، وهو أكثر من LLaVA (576)، لكنه يستحق.

### 27.2.3 كود: تحميل المكونات

````python
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    AutoModel, AutoImageProcessor,
)
import torch.nn as nn

def load_components(device="cuda"):
    # 1. LLM
    llm_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(llm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        llm_name, torch_dtype=torch.bfloat16, device_map=device
    )

    # 2. Vision Encoder
    vision_name = "google/siglip-so400m-patch14-384"
    vision_processor = AutoImageProcessor.from_pretrained(vision_name)
    vision_encoder = AutoModel.from_pretrained(
        vision_name, torch_dtype=torch.bfloat16
    ).to(device)

    return llm, tokenizer, vision_encoder, vision_processor

llm, tokenizer, vision_encoder, vision_processor = load_components()
print(f"LLM hidden dim: {llm.config.hidden_size}")          # 1536
print(f"Vision hidden dim: {vision_encoder.config.hidden_size}")  # 1152
````

## 27.3 Projector: الجسر

### 27.3.1 التصميم

Projector بسيط: طبقتان خطيتان مع GELU. يُسقط من `vision_dim` (1152) إلى `llm_dim` (1536).

````python
class MLPProjector(nn.Module):
    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(vision_dim, llm_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))
````

> **ملاحظة**: عدد رموز الصورة 729 (من SigLIP). هذا يستهلك سياقًا كبيرًا. إذا كنت تخدم سياقًا 4K، فكل صورة تستهلك 18% من السياق. فكر في **Pooling** (مثل Perceiver) لتقليل الرموز إلى 64 أو 128.

### 27.3.2 اختياري: Pooling لتقليل الرموز

إذا كان السياق محدودًا، أضف `AvgPool` أو `Perceiver`:

````python
class PooledProjector(nn.Module):
    """
    Projector مع AvgPool: يقلل الرموز من 729 إلى 144 (عبر pool_size=3).
    """
    def __init__(self, vision_dim, llm_dim, pool_size=3):
        super().__init__()
        self.fc1 = nn.Linear(vision_dim, llm_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(llm_dim, llm_dim)
        self.pool = nn.AvgPool2d(pool_size)  # 27x27 -> 9x9

    def forward(self, x):
        # x: (B, 729, 1152) -> (B, 27, 27, 1152) -> (B, 1152, 27, 27)
        B, N, D = x.shape
        side = int(N ** 0.5)
        x = x.view(B, side, side, D).permute(0, 3, 1, 2)
        x = self.pool(x)  # (B, D, 9, 9)
        x = x.permute(0, 2, 3, 1).reshape(B, -1, D)  # (B, 81, D)
        return self.fc2(self.act(self.fc1(x)))
````

## 27.4 تجهيز البيانات: الجزء الأصعب

### 27.4.1 نوعا البيانات

**المرحلة 1 (Alignment)**: أزواج (صورة، تعليق وصفي). الهدف: ربط الصورة بالنص.

**المرحلة 2 (SFT)**: تعليمات بصرية (صورة، سؤال، إجابة). الهدف: اتباع التعليمات.

### 27.4.2 كود: بناء Dataset

````python
from torch.utils.data import Dataset
from PIL import Image

class ImageCaptionDataset(Dataset):
    """
    المرحلة 1: (صورة، تعليق).
    """
    def __init__(self, pairs, processor, tokenizer, image_token="<image>", max_length=512):
        self.pairs = pairs  # list of (image_path, caption)
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_token = image_token
        self.max_length = max_length

        # أضف <image> كرمز خاص
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)
        if self.image_token_id == tokenizer.unk_token_id:
            tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
            self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, caption = self.pairs[idx]
        image = Image.open(image_path).convert("RGB")

        # النص: <image>\n{تعليق}
        text = f"{self.image_token}\n{caption}"

        # معالجة الصورة
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]

        # ترميز النص
        text_inputs = self.tokenizer(
            text, return_tensors="pt", max_length=self.max_length,
            truncation=True, padding="max_length"
        )
        input_ids = text_inputs["input_ids"][0]
        attention_mask = text_inputs["attention_mask"][0]

        # labels: -100 على الحشو، و-100 على <image> (لا نتنبأ بالصورة)
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        labels[labels == self.image_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
        }
````

> **تحذير**: نسيان `-100` على `image_token_id` سيجعل النموذج يتعلم التنبؤ بالصورة، وهذا يفسد التدريب. تحقق دائمًا من أن `labels` تحتوي على `-100` في كل مواضع الصورة.

### 27.4.3 كود: بناء VLM كامل

````python
class ArabicVLM(nn.Module):
    def __init__(self, vision_encoder, llm, projector):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.llm = llm
        self.projector = projector

        # جمّد Vision Encoder
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        # جمّد LLM (سنستخدم LoRA لاحقًا)
        for p in self.llm.parameters():
            p.requires_grad = False

    def forward(self, input_ids, pixel_values, attention_mask=None, labels=None):
        # 1. ترميز الصورة
        with torch.no_grad():
            vision_out = self.vision_encoder(pixel_values=pixel_values)
            vision_features = vision_out.last_hidden_state  # (B, 729, 1152)

        # 2. إسقاط
        visual_tokens = self.projector(vision_features)  # (B, 729, llm_dim)

        # 3. تضمين النص
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, seq, llm_dim)

        # 4. استبدال <image> برموز بصرية
        B, seq_len, D = text_embeds.shape
        num_visual = visual_tokens.size(1)

        # نفترض أن كل عينة لها <image> واحد
        new_embeds = []
        new_attention = []
        new_labels = []

        for i in range(B):
            # موضع <image>
            img_positions = (input_ids[i] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(img_positions) == 0:
                new_embeds.append(text_embeds[i])
                new_attention.append(attention_mask[i] if attention_mask is not None else torch.ones(seq_len, device=input_ids.device))
                new_labels.append(labels[i] if labels is not None else torch.full((seq_len,), -100, device=input_ids.device))
                continue

            pos = img_positions[0].item()
            before = text_embeds[i, :pos]
            after = text_embeds[i, pos+1:]

            combined = torch.cat([before, visual_tokens[i], after], dim=0)
            new_embeds.append(combined)

            # attention_mask: 1 للصورة، ثم النص
            if attention_mask is not None:
                attn_before = attention_mask[i, :pos]
                attn_visual = torch.ones(num_visual, device=input_ids.device)
                attn_after = attention_mask[i, pos+1:]
                new_attention.append(torch.cat([attn_before, attn_visual, attn_after]))
            else:
                new_attention.append(torch.ones(combined.size(0), device=input_ids.device))

            # labels: -100 للصورة
            if labels is not None:
                lab_before = labels[i, :pos]
                lab_visual = torch.full((num_visual,), -100, device=input_ids.device)
                lab_after = labels[i, pos+1:]
                new_labels.append(torch.cat([lab_before, lab_visual, lab_after]))

        # حشو إلى أقصى طول (لأن الأطوال قد تختلف)
        max_len = max(e.size(0) for e in new_embeds)
        padded_embeds = torch.zeros(B, max_len, D, device=input_ids.device, dtype=text_embeds.dtype)
        padded_attn = torch.zeros(B, max_len, device=input_ids.device, dtype=torch.long)
        padded_labels = torch.full((B, max_len), -100, device=input_ids.device, dtype=torch.long)

        for i in range(B):
            L = new_embeds[i].size(0)
            padded_embeds[i, :L] = new_embeds[i]
            padded_attn[i, :L] = new_attention[i]
            if labels is not None:
                padded_labels[i, :L] = new_labels[i]

        outputs = self.llm(
            inputs_embeds=padded_embeds,
            attention_mask=padded_attn,
            labels=padded_labels if labels is not None else None,
        )
        return outputs
````

> **تحذير**: هذا الكود يفترض أن كل عينة لها **صورة واحدة** و**`<image>` واحد**. للصور المتعددة، تحتاج إلى حلقة أكثر تعقيدًا. ابدأ بصورة واحدة.

## 27.5 المرحلة 1: تدريب Projector (Alignment)

### 27.5.1 الهدف

ربط الصورة بالنص، بحيث يفهم LLM أن الرموز البصرية “تعني” شيئًا.

### 27.5.2 كود: حلقة التدريب

````python
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

def train_alignment(vlm, dataset, epochs=1, batch_size=2, lr=1e-3, device="cuda"):
    """
    المرحلة 1: تدريب Projector فقط.
    """
    vlm = vlm.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = torch.optim.AdamW(vlm.projector.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, 100, total_steps)

    vlm.projector.train()
    vlm.llm.eval()
    vlm.vision_encoder.eval()

    for epoch in range(epochs):
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            outputs = vlm(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(vlm.projector.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step % 50 == 0:
                print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")

    return vlm
````

> **نصيحة**: `lr=1e-3` أعلى من المعتاد، لأن Projector صغير، ويحتاج إلى تحديثات أكبر. راقب `loss`: يجب أن ينخفض من ~10 إلى ~3 في 500 خطوة.

## 27.6 المرحلة 2: SFT (Visual Instruction Tuning) مع LoRA

### 27.6.1 الهدف

تعليم النموذج اتباع التعليمات البصرية: “صف الصورة”، “اقرأ النص”، “ماذا يفعل الشخص؟”.

### 27.6.2 إضافة LoRA

````python
from peft import LoraConfig, get_peft_model

def add_lora_to_llm(llm):
    config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(llm, config)

# استخدم LoRA
vlm.llm = add_lora_to_llm(vlm.llm)
vlm.llm.print_trainable_parameters()
````

> **تحذير**: إذا استخدمت LoRA، فتأكد من أن `requires_grad` للـ LLM الأساسي لا يزال `False`. `get_peft_model` يتعامل مع ذلك، لكن تحقق.

### 27.6.3 كود: SFT Dataset

````python
class VQADataset(Dataset):
    """
    المرحلة 2: (صورة، سؤال، إجابة).
    """
    def __init__(self, samples, processor, tokenizer, image_token="<image>", max_length=1024):
        self.samples = samples
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_token = image_token
        self.max_length = max_length
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, question, answer = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]

        # بناء النص: <image>\nسؤال: {question}\nجواب: {answer}
        prompt = f"{self.image_token}\nسؤال: {question}\nجواب: "
        full = prompt + answer

        # labels: -100 على prompt (بما فيها <image>)، ثم رموز الإجابة
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(full, add_special_tokens=False, max_length=self.max_length, truncation=True)["input_ids"]
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

        # تأكد من الطول
        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
        }
````

> **نصيحة**: لاحظ استخدام `-100` على `prompt` (بما فيها `<image>`). هذا يجعل النموذج يتعلم **الإجابة فقط**، وليس السؤال. هذا هو جوهر SFT.

### 27.6.4 كود: حلقة SFT

````python
def train_sft(vlm, dataset, epochs=3, batch_size=1, lr=2e-4, device="cuda", accum_steps=8):
    vlm = vlm.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # فقط معاملات Projector + LoRA
    trainable = list(vlm.projector.parameters()) + [p for p in vlm.llm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs // accum_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, 20, total_steps)

    vlm.projector.train()
    vlm.llm.train()

    global_step = 0
    for epoch in range(epochs):
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = vlm(**batch)
            loss = outputs.loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    print(f"Epoch {epoch} | Step {global_step} | Loss: {loss.item() * accum_steps:.4f}")

    return vlm
````

> **تحذير**: `accum_steps=8` مهم لأن `batch_size=1` (بسبب الذاكرة). إذا لم تقسم الخسارة، فسيكون معدل التعلم الفعلي أعلى بـ 8 مرات، وقد ينفجر التدريب.

## 27.7 التقييم: هل يرى النموذج فعلًا؟

### 27.7.1 التوليد

````python
@torch.no_grad()
def generate_answer(vlm, image: Image.Image, question: str, processor, tokenizer, max_new_tokens=100):
    vlm.eval()
    device = next(vlm.parameters()).device

    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    prompt = f"<image>\nسؤال: {question}\nجواب: "
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    # احصل على التضمينات
    vision_features = vlm.vision_encoder(pixel_values=pixel_values).last_hidden_state
    visual_tokens = vlm.projector(vision_features)

    text_embeds = vlm.llm.get_input_embeddings()(input_ids)

    # استبدال <image>
    img_pos = (input_ids[0] == vlm.image_token_id).nonzero(as_tuple=True)[0][0].item()
    combined = torch.cat([
        text_embeds[:, :img_pos],
        visual_tokens,
        text_embeds[:, img_pos+1:],
    ], dim=1)

    # توليد
    output_ids = vlm.llm.generate(
        inputs_embeds=combined,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
````

### 27.7.2 مقاييس التقييم

| المقياس | كيف تقيس؟ |
| --- | --- |
| **دقة OCR** | قارن النص المستخرج بالنص الحقيقي (Character Error Rate) |
| **دقة VQA** | مطابقة الإجابة، أو LLM-as-a-Judge |
| **الوصف** | BLEU/CIDEr، أو LLM-as-a-Judge |
| **الهلوسة** | نسبة الإجابات التي لا تدعمها الصورة |

> **نصيحة**: استخدم **LLM-as-a-Judge** (مثل GPT-4o) لتقييم 50 إجابة على مقياس 1-5. هذا أسرع من التقييم البشري، وأكثر مرونة من المطابقة الحرفية. لكن لا تعتمد عليه وحده.

### 27.7.3 كود: تقييم بسيط

````python
def evaluate_ocr(vlm, samples, processor, tokenizer, max_samples=20):
    """
    samples: list of (image_path, expected_text)
    """
    correct = 0
    total = 0
    for image_path, expected in samples[:max_samples]:
        image = Image.open(image_path).convert("RGB")
        pred = generate_answer(vlm, image, "اقرأ كل النص في الصورة.", processor, tokenizer)
        # تنظيف بسيط
        pred = pred.strip()
        if expected.strip() in pred or pred in expected.strip():
            correct += 1
        total += 1
    return correct / total if total > 0 else 0
````

> **تحذير**: OCR الدقيق صعب. VLM قد يخطئ في الحروف المتشابهة (ب/ت/ث)، أو يختلق نصًا. استخدم OCR تقليدي (Tesseract) كخط أساس، وقارن.

## 27.8 النشر: دمج LoRA وتكميم

### 27.8.1 دمج LoRA

````python
from peft import PeftModel

def merge_and_save(vlm, save_path="./arabic_vlm"):
    # دمج LoRA في LLM
    merged_llm = vlm.llm.merge_and_unload()

    # حفظ LLM
    merged_llm.save_pretrained(f"{save_path}/llm")
    vlm.tokenizer.save_pretrained(f"{save_path}/llm")

    # حفظ Projector
    torch.save(vlm.projector.state_dict(), f"{save_path}/projector.pt")

    # حفظ Vision Encoder (أو استخدم اسم النموذج الأصلي)
    vlm.vision_encoder.save_pretrained(f"{save_path}/vision_encoder")
    vlm.vision_processor.save_pretrained(f"{save_path}/vision_encoder")

    print(f"Saved to {save_path}")
````

> **تحذير**: لا تدمج LoRA في LLM **مكمم** (4-bit). إذا استخدمت QLoRA، ادمج في نسخة BF16 أولًا، ثم كمّم للنشر.

### 27.8.2 التكميم للنشر

````python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# تحميل النموذج المدمج بـ 4-bit
llm_4bit = AutoModelForCausalLM.from_pretrained(
    f"{save_path}/llm",
    quantization_config=bnb_config,
    device_map="auto",
)
````

> **نصيحة**: بعد الدمج، النموذج بحجم LLM + Projector + Vision Encoder. في 4-bit، `Qwen2.5-1.5B` يصبح ~1GB، وSigLIP ~400MB. النموذج كامل ~2GB. يمكن تشغيله على لابتوب حديث.

## 27.9 الأخطاء الشائعة: القائمة السوداء

### 1. نسيان `-100` على `<image>` في `labels`

**العرض**: النموذج يتعلم التنبؤ بالصورة، وليس النص.

**الحل**: `labels[labels == image_token_id] = -100`.

### 2. عدم تجميد Vision Encoder

**العرض**: OOM، أو تدمير التمثيلات البصرية.

**الحل**: `requires_grad = False`.

### 3. `attention_mask` خاطئ بعد إدراج الرموز البصرية

**العرض**: النموذج يعطي اهتمامًا للحشو.

**الحل**: أنشئ `attention_mask` جديدًا يشمل الرموز البصرية.

### 4. استخدام `batch_size > 1` دون التعامل مع أطوال متغيرة

**العرض**: خطأ في الشكل، أو حشو خاطئ.

**الحل**: ابدأ بـ `batch_size=1`، واستخدم `gradient_accumulation`.

### 5. عدم استخدام LoRA

**العرض**: OOM عند تدريب SFT.

**الحل**: LoRA على LLM، مع `requires_grad=False` للأساسي.

### 6. `lr` مرتفع جدًا في SFT

**العرض**: النموذج ينسى ما تعلمه (Catastrophic Forgetting).

**الحل**: `lr=2e-4` مع LoRA (وليس `1e-3`).

### 7. بيانات قليلة جدًا

**العرض**: النموذج يحفظ، ويفشل في التعميم.

**الحل**: ابدأ بـ 10K (alignment) + 5K (SFT). إذا كانت أقل، فاستخدم Few-shot.

### 8. عدم تقييم OCR عربي

**العرض**: النموذج يقرأ الإنجليزية، ويفشل في العربية.

**الحل**: اختبر دائمًا على عربية حقيقية.

### 9. دمج LoRA في نموذج مكمم

**العرض**: خطأ أو نتائج سيئة.

**الحل**: ادمج في نسخة BF16.

### 10. تجاهل عدد الرموز البصرية

**العرض**: نفاد السياق عند 3 صور.

**الحل**: استخدم Pooling (لتقليل 729 إلى 144 أو 64).

## 27.10 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ Qwen2.5-1.5B + SigLIP + MLP**. هذه نقطة البداية الآمنة.
2. **جمّد Vision Encoder دائمًا**. درّب Projector فقط في المرحلة 1.
3. **استخدم LoRA في المرحلة 2**. لا تدرب LLM كاملًا.
4. **`-100` على `<image>` و`prompt`**. لا تنسَ.
5. **`batch_size=1` + `gradient_accumulation`**. لا تحاول `batch_size>1` دون التعامل مع الأطوال.
6. **`lr=1e-3` للمرحلة 1، `2e-4` للمرحلة 2**. مختلفان.
7. **10K (alignment) + 5K (SFT)** هي بداية معقولة.
8. **قيّم على 20–50 عينة يدويًا**. LLM-as-a-Judge مساعد، وليس حكمًا.
9. **اختبر OCR عربي** قبل النشر.
10. **ادمج LoRA في BF16**، ثم كمّم للنشر.
11. **وثّق كل قرار**: LLM، Vision Encoder، Pooling، حجم البيانات. "لماذا هذا النموذج أفضل؟" سؤال ستحتاج الإجابة عليه.
12. **القياس هو الحكم**. لا تفترض. اختبر، قارن، ووثّق.

## 27.11 تمرين شامل: بناء VLM عربي في يوم

### السيناريو

لديك GPU واحدة (24GB)، و5,000 صورة عربية (لافتات، منتجات، مشاهد)، مع تعليقات وأسئلة. تريد بناء VLM يجيب على أسئلة عنها.

### المطلوب

1. **جهّز البيانات**: 10K زوج (صورة، تعليق) للمرحلة 1، و5K (صورة، سؤال، جواب) للمرحلة 2.
2. **حمّل Qwen2.5-1.5B + SigLIP-SO400M**. تحقق من الأبعاد.
3. **ابنِ Projector** (MLP). اختبر الأشكال.
4. **درّب المرحلة 1** (Projector فقط) لمدة حقبة واحدة. راقب `loss`.
5. **أضف LoRA** إلى LLM. تحقق من المعاملات القابلة للتدريب.
6. **درّب المرحلة 2** (SFT) لمدة 3 حقب. راقب `loss`.
7. **ولّد إجابات** على 20 سؤالًا. قيّمها يدويًا.
8. **ادمج LoRA**، وكمّم النموذج. اختبر الاستدلال.
9. **اكتب تقريرًا**: ما الإعدادات؟ ما الجودة؟ ما المشاكل؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

أضف **Pooling** (لتقليل 729 إلى 144). قارن الجودة والسرعة والسياق. هل يستحق؟

### تمرين بحثي

اقرأ ورقة **"LLaVA: Visual Instruction Tuning"**. كيف جمعوا 158K مثال تعليمات بصرية باستخدام GPT-4؟ هل يمكنك تطبيق نفس المنهجية على العربية؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **لا تبدأ من الصفر**. ابدأ من LLM + Vision Encoder موجودين.
2. **Qwen2.5-1.5B + SigLIP + MLP** هي نقطة البداية في 2026.
3. **جمّد Vision Encoder**. درّب Projector فقط في المرحلة 1.
4. **استخدم LoRA في المرحلة 2**. لا تدرب LLM كاملًا.
5. **`-100` على `<image>` و`prompt`**. هذا هو جوهر SFT.
6. **`batch_size=1` + `gradient_accumulation`** للذاكرة المحدودة.
7. **10K (alignment) + 5K (SFT)** بداية معقولة.
8. **الأخطاء الشائعة قاتلة**: نسيان `-100`، عدم التجميد، `attention_mask` خاطئ، `lr` مرتفع.
9. **قيّم يدويًا**، وليس فقط بـ LLM-as-a-Judge.
10. **ادمج LoRA في BF16**، ثم كمّم للنشر.
11. **القياس هو الحكم**. لا تفترض. اختبر، قارن، ووثّق.

## افتتاحية الفصل الثامن والعشرين: "تقييم النماذج متعددة الوسائط"

في الفصل التالي، سنغادر بناء VLM، وندخل عالم **تقييمه**: كيف نقيس دقة OCR؟ كيف نقيس "الفهم" البصري؟ كيف نكتشف الهلوسة في وصف الصور؟ ما الفرق بين VQAv2 وMMMU وDocVQA؟ وكيف نصمم تقييمًا مخصصًا لمهمتنا؟

> **سؤال يفتح الشهية**: هل تعلم أن نموذجًا قد يتفوق على GPT-4o في VQAv2، ويفشل في DocVQA؟ لماذا؟ سنكتشف في الفصل القادم.
