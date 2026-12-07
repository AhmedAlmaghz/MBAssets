## الفصل 25: مدخل إلى النماذج متعددة الوسائط (Multimodal) — عندما يفتح النموذج عينيه

## افتتاحية: حكاية الموظف الذي كان يقرأ الحروف فقط

في إحدى شركات الشحن، كان هناك موظف اسمه “خالد”. كان بارعًا في قراءة النصوص: بوليصة الشحن، الفواتير، العناوين. لكن عندما بدأت الشركة في استلام **صور** لشحنات تالفة، وإيصالات مصورة، ولافتات على أبواب المستودعات، وقف خالد عاجزًا. كان يقول: “هذه صورة، لا أستطيع قراءتها”. الشركة كانت بحاجة إلى موظف يقرأ **النص**، ويرى **الصورة**، ويفهم **العلاقة** بينهما.

النموذج اللغوي الكبير (LLM) الذي بنيناه في الفصول السابقة هو خالد. بارع في النص، أعمى عن الصور. **النماذج متعددة الوسائط (Multimodal LLMs)** هي “خالد 2.0”. إنها ليست نموذجًا جديدًا بالكامل. إنها **نموذج لغوي موجود**، أضفنا إليه **عينًا** (Vision Encoder) و**جسرًا** (Projector) يربط بين ما تراه العين وما يفهمه العقل.

هذا الفصل هو دليل بناء ذلك الجسر. سنرى كيف تتحول الصورة إلى **سلسلة من المتجهات**، وكيف تُدمج مع النص، وكيف يتعلم النموذج أن يقول “في الصورة قطة تجلس على سجادة حمراء”، أو “اللافتة مكتوب عليها ‘ممنوع الدخول’”، أو “هذا الإيصال يحتوي على خطأ حسابي”. وسنكتشف أن “الرؤية” في النماذج ليست سحرًا. إنها **هندسة دقيقة** لدمج تمثيلين مختلفين (بصري ونصي) في فضاء مشترك.

## 25.1 لماذا الوسائط المتعددة؟ ومتى لا تستخدمها؟

### 25.1.1 المهام التي تفتحها الوسائط المتعددة

| المهمة | الوصف | مثال |
| --- | --- | --- |
| **Image Captioning** | وصف صورة | “صورة لقطة تجلس على سجادة” |
| **VQA** (Visual Question Answering) | الإجابة على سؤال عن صورة | “كم عدد الأشخاص في الصورة؟” |
| **OCR** (Optical Character Recognition) | استخراج النص من صورة | قراءة لافتة، إيصال، لقطة شاشة |
| **Document Understanding** | فهم مستند مصور | استخراج حقول من فاتورة |
| **Visual Grounding** | تحديد موقع كائن | “أين القطة في الصورة؟” |
| **Image Generation** | توليد صورة من نص | “ارسم قطة على سجادة” (ليس موضوعنا هنا) |
| **Video Understanding** | فهم فيديو | “ماذا حدث في الفيديو؟” |

> **نصيحة 2026**: إذا كانت مهمتك **نصية بحتة**، فلا تستخدم نموذجًا متعدد الوسائط. النماذج النصية أرخص، وأسرع، وأدق في النص. الوسائط المتعددة تضيف تكلفة (Vision Encoder + Projector + رموز بصرية إضافية) دون فائدة إذا لم تكن الصورة ضرورية.

### 25.1.2 متى لا تستخدمها؟

- **النص فقط**: استخدم LLM نصي.
- **الصور بسيطة جدًا** (مثل شعار): قد لا تحتاج إلى VLM.
- **المهمة تحتاج إلى دقة بكسلية عالية** (مثل قياس المسافات): VLM ليس الأداة المناسبة. استخدم رؤية حاسوبية تقليدية.
- **المهمة تتطلب تحليلًا طبيًا دقيقًا**: VLM قد يهلوس. استخدم نماذج متخصصة، مع إشراف بشري.

## 25.2 كيف “يرى” النموذج؟ المعمارية الأساسية

### 25.2.1 النمط الشائع: Encoder-Projector-LLM

معظم النماذج متعددة الوسائط (LLaVA، Qwen-VL، InternVL، Aya-Vision) تستخدم نفس النمط:

````text
صورة
  ↓
[Vision Encoder]  (مثل ViT، SigLIP، Florence-2)
  ↓
[Projector]  (MLP، أو Q-Former، أو Cross-Attention)
  ↓
رموز بصرية (visual tokens)  ← تُدمج مع رموز النص
  ↓
[LLM]  (نفس نموذج النص)
  ↓
إجابة
````

### 25.2.2 المكونات الثلاثة

**1. Vision Encoder**: يحول الصورة إلى **متجهات ميزات**. عادةً يكون **ViT** (Vision Transformer) مدربًا مسبقًا (على تصنيف الصور، أو مطابقة الصور بالنص). المخرج: سلسلة من المتجهات، كل واحد يمثل “رقعة” (patch) من الصورة.

**2. Projector**: يحول متجهات Vision Encoder إلى **نفس فضاء LLM**. لأن Vision Encoder أنتج متجهات بأبعاد مختلفة (مثلًا 1024)، وLLM يتوقع أبعادًا أخرى (مثلًا 4096). المشروع هو **جسر** بين العالمين.

**3. LLM**: يعالج الرموز البصرية والنصية معًا، وينتج الإجابة.

> **تشبيه**: تخيل أن Vision Encoder هو **مترجم** يترجم الصورة إلى “لغة” (متجهات). Projector هو **قاموس** يترجم هذه اللغة إلى “لغة LLM”. LLM هو **العقل** الذي يفهم اللغة الموحدة.

### 25.2.3 تدفق الأشكال (Shape Check)

للتأكد من أن كل شيء سليم:

- **الصورة**: `(batch, 3, H, W)` (مثلًا 3×336×336).
- **بعد Vision Encoder**: `(batch, num_patches, vision_dim)` (مثلًا 576 patch × 1024).
- **بعد Projector**: `(batch, num_patches, llm_dim)` (مثلًا 576 × 4096).
- **رموز النص**: `(batch, text_len, llm_dim)`.
- **بعد الدمج**: `(batch, num_patches + text_len, llm_dim)`.
- **بعد LLM**: `(batch, num_patches + text_len, vocab_size)`.

> **ملاحظة**: عدد الرموز البصرية (num_patches) قد يكون كبيرًا (576 أو 1024 أو أكثر). هذا يستهلك سياقًا. لهذا، بعض النماذج تستخدم **Pooling** أو **Q-Former** لتقليل عدد الرموز البصرية (مثلًا من 576 إلى 64).

## 25.3 Vision Encoder: كيف تتحول الصورة إلى أرقام؟

### 25.3.1 ViT (Vision Transformer)

**ViT** يقسم الصورة إلى **رقعات (patches)** متساوية (مثلًا 14×14 بكسل). كل رقعة تُسوّى إلى متجه، ثم تمر عبر محوّل (مثل محوّل النص). المخرج: متجه لكل رقعة، يمثل “ما في هذه الرقعة”.

````text
صورة 336×336
  ↓ تقسيم إلى 24×24 رقعة (14×14 لكل رقعة)
  ↓ تسوية كل رقعة إلى متجه (14*14*3 = 588)
  ↓ إسقاط خطي إلى بُعد النموذج (1024)
  ↓ إضافة positional embeddings
  ↓ Transformer (12-24 طبقة)
  ↓
متجهات الميزات (576 × 1024)
````

### 25.3.2 نماذج Vision Encoder الشائعة

| النموذج | الأبعاد | ملاحظات |
| --- | --- | --- |
| **CLIP ViT-L/14** | 1024 | كلاسيكي، مستخدم في LLaVA الأصلي |
| **SigLIP** | 1152 | أفضل من CLIP في كثير من المهام، مستخدم في Qwen-VL، Idefics |
| **Florence-2** | 1024 | مشفر توليدي، مستخدم في Florence-VL |
| **DINOv2** | 1024 | ممتاز للميزات البصرية العامة |
| **EVA-CLIP** | 1024 | نسخة محسّنة من CLIP |

> **نصيحة**: **SigLIP** هو الخيار الافتراضي في 2026 لمعظم النماذج الجديدة. إنه يتفوق على CLIP في مهام متعددة، ويدعم دقة أعلى.

### 25.3.3 كود: استخدام Vision Encoder

````python
import torch
from transformers import AutoModel, AutoImageProcessor

def load_vision_encoder(model_name="google/siglip-so400m-patch14-384"):
    """
    يحمل Vision Encoder من HuggingFace.
    """
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    return model, processor

def encode_image(image, model, processor, device="cuda"):
    """
    image: PIL.Image
    يُرجع: (num_patches, vision_dim)
    """
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # outputs.last_hidden_state: (batch, num_patches, vision_dim)
    return outputs.last_hidden_state
````

> **تحذير**: تأكد من أن **حجم الصورة** يطابق ما يتوقعه Vision Encoder (مثلًا 384×384 لـ SigLIP). `AutoImageProcessor` يتعامل مع ذلك تلقائيًا، لكن إذا كنت تتعامل مع الصور يدويًا، فقد تحصل على أخطاء شكل.

## 25.4 Projector: الجسر بين العالمين

### 25.4.1 الأنواع

| النوع | الوصف | متى تستخدمه |
| --- | --- | --- |
| **Linear** | طبقة خطية واحدة | بسيط، لكنه قد لا يكفي |
| **MLP** | طبقتان خطيتان مع تنشيط | **الأكثر شيوعًا** (LLaVA) |
| **Q-Former** | محوّل صغير يضغط الرموز البصرية | يقلل عدد الرموز (مثل BLIP-2) |
| **Cross-Attention** | انتباه متقاطع بين النص والصورة | يدمج أعمق (مثل Flamingo) |
| **Perceiver Resampler** | ضغط الرموز إلى عدد ثابت | مثل Idefics، Qwen-VL |

### 25.4.2 كود: MLP Projector

````python
import torch.nn as nn

class MLPProjector(nn.Module):
    """
    Projector بسيط: طبقتان خطيتان مع GELU.
    """
    def __init__(self, vision_dim: int, llm_dim: int, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or llm_dim
        self.fc1 = nn.Linear(vision_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, llm_dim)

    def forward(self, vision_features):
        """
        vision_features: (batch, num_patches, vision_dim)
        """
        x = self.fc1(vision_features)
        x = self.act(x)
        x = self.fc2(x)
        return x  # (batch, num_patches, llm_dim)
````

> **نصيحة**: في LLaVA الأصلي، Projector كان **خطيًا واحدًا** في البداية، ثم تحول إلى **MLP** (طبقتان). MLP يتقارب أسرع، وأداؤه أفضل. ابدأ بـ MLP.

### 25.4.3 كود: Perceiver Resampler (لتقليل الرموز)

إذا كان عدد الرموز البصرية كبيرًا (576 أو أكثر)، فقد تريد تقليله إلى عدد ثابت (مثلًا 64). **Perceiver Resampler** يفعل ذلك عبر انتباه متقاطع مع **استعلامات قابلة للتعلم**.

````python
class PerceiverResampler(nn.Module):
    """
    يضغط الرموز البصرية إلى عدد ثابت من الرموز.
    """
    def __init__(self, vision_dim: int, llm_dim: int, num_latents: int = 64, num_heads: int = 8):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, llm_dim) * 0.02)
        self.proj_in = nn.Linear(vision_dim, llm_dim) if vision_dim != llm_dim else nn.Identity()

        self.cross_attn = nn.MultiheadAttention(llm_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(llm_dim)
        self.norm2 = nn.LayerNorm(llm_dim)

        self.ffn = nn.Sequential(
            nn.Linear(llm_dim, llm_dim * 4),
            nn.GELU(),
            nn.Linear(llm_dim * 4, llm_dim),
        )

    def forward(self, vision_features):
        """
        vision_features: (batch, num_patches, vision_dim)
        يُرجع: (batch, num_latents, llm_dim)
        """
        x = self.proj_in(vision_features)  # (B, P, D)
        B = x.size(0)

        latents = self.latents.expand(B, -1, -1)  # (B, L, D)

        # Cross-attention: latents (query) تنتبه إلى vision_features (key/value)
        h = self.norm1(latents)
        h, _ = self.cross_attn(h, x, x)
        latents = latents + h

        # FFN
        latents = latents + self.ffn(self.norm2(latents))
        return latents
````

> **نصيحة**: Perceiver Resampler يقلل عدد الرموز، لكنه يضيف **تعقيدًا** و**فقدانًا للمعلومات**. استخدمه فقط إذا كان السياق محدودًا. بعض النماذج (مثل Qwen-VL) تستخدمه، وبعضها لا (مثل LLaVA-1.5 يستخدم MLP بسيط، لكنه يضغط الصورة إلى عدد أقل من الرقع).

## 25.5 بناء VLM: من النموذج الموجود إلى نموذجك

### 25.5.1 الاستراتيجية: لا تبدأ من الصفر

لا تبدأ من الصفر. ابدأ من **LLM موجود**، وأضف Vision Encoder وProjector، ثم **درّب Projector فقط** (مع تجميد LLM وVision Encoder).

### 25.5.2 كود: VLM بسيط (LLaVA-style)

````python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class SimpleVLM(nn.Module):
    """
    VLM بسيط: Vision Encoder + Projector + LLM.
    """
    def __init__(
        self,
        vision_encoder,
        llm,
        projector: nn.Module,
        image_token_id: int,
    ):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.llm = llm
        self.projector = projector
        self.image_token_id = image_token_id

        # جمّد Vision Encoder و LLM
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.llm.parameters():
            p.requires_grad = False

    def forward(self, input_ids, pixel_values, attention_mask=None, labels=None):
        """
        input_ids: (batch, seq) — يحتوي على image_token_id في موضع الصورة
        pixel_values: (batch, 3, H, W)
        """
        # 1. ترميز الصورة
        with torch.no_grad():
            vision_features = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
        # vision_features: (batch, num_patches, vision_dim)

        # 2. إسقاط إلى فضاء LLM
        visual_tokens = self.projector(vision_features)
        # visual_tokens: (batch, num_patches, llm_dim)

        # 3. تضمين النص
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        # text_embeds: (batch, seq, llm_dim)

        # 4. استبدال image_token_id بتضمينات الصورة
        # نفترض أن كل صورة لها موضع واحد في input_ids (image_token_id)
        batch_size = input_ids.size(0)
        new_embeds = []
        for i in range(batch_size):
            # ابحث عن موضع image_token
            img_pos = (input_ids[i] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(img_pos) == 0:
                new_embeds.append(text_embeds[i])
                continue

            pos = img_pos[0].item()
            # قبل الصورة، الصورة، بعد الصورة
            before = text_embeds[i, :pos]            # (pos, D)
            after = text_embeds[i, pos+1:]           # (seq-pos-1, D)
            combined = torch.cat([before, visual_tokens[i], after], dim=0)
            new_embeds.append(combined)

        # ملاحظة: الأطوال مختلفة الآن! نحتاج إلى حشو أو التعامل مع ذلك.
        # في التطبيق الحقيقي، نستخدم attention_mask ويتم التعامل مع الأطوال.
        # للتبسيط، نفترض أن كل العينات لها نفس العدد من image_tokens.
        inputs_embeds = torch.stack(new_embeds, dim=0)

        # 5. مرر عبر LLM
        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
        return outputs
````

> **تحذير**: هذا الكود **تعليمي**، وليس جاهزًا للإنتاج. في الممارسة، تحتاج إلى: - التعامل مع **أطوال متغيرة** (بعد إدراج رموز بصرية). - تحديث `attention_mask` ليعكس الرموز البصرية. - تحديث `labels` لتجاهل الرموز البصرية (استخدم `-100`). - التعامل مع **صور متعددة** في نفس التسلسل.

> **نصيحة**: استخدم `transformers` library، التي توفر نماذج VLM جاهزة (LLaVA، Qwen-VL، Idefitos) مع معالجة مسبقة صحيحة. لا تبنِ من الصفر إلا للتعلم.

### 25.5.3 كود: استخدام VLM جاهز

````python
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import requests

# تحميل نموذج VLM جاهز
model_name = "Qwen/Qwen2-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(model_name)
model = AutoModelForVision2Seq.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# تحميل صورة
image = Image.open("path/to/image.jpg")

# بناء المحادثة
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "صف هذه الصورة بالتفصيل."},
        ],
    }
]

# معالجة
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

# توليد
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=100)

# فك الترميز
response = processor.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
print(response)
````

> **نصيحة 2026**: **Qwen2-VL** (و**Qwen2.5-VL**) من أفضل النماذج المفتوحة متعددة الوسائط، وتدعم العربية بشكل جيد. **Aya-Vision** (من Cohere) أيضاً ممتاز للعربية. جرّبهما قبل بناء نموذجك.

## 25.6 بناء VLM من نموذج موجود: استراتيجية 2026

### 25.6.1 لماذا لا تبدأ من الصفر؟

لأن تدريب VLM من الصفر يحتاج إلى:

- **مليارات** من أزواج (صورة، نص).
- **آلاف** من GPU-ساعات.
- **فريق** من الباحثين.

بدلًا من ذلك، ابدأ من:

1. **LLM موجود** (مثل Qwen2.5، LLaMA 3.2).
2. **Vision Encoder موجود** (مثل SigLIP).
3. **درّب Projector فقط** على بياناتك.

### 25.6.2 مراحل التدريب

| المرحلة | ماذا تدرب؟ | البيانات | الهدف |
| --- | --- | --- | --- |
| **1. Alignment** | Projector فقط | أزواج (صورة، تعليق) | ربط الصورة بالنص |
| **2. Pre-training** | Projector + LLM (أو LoRA) | بيانات وصفية أكبر | تعلم الفهم البصري |
| **3. SFT** | Projector + LLM (أو LoRA) | بيانات تعليمات (VQA، OCR) | تعلم اتباع التعليمات |
| **4. Preference** | LoRA | بيانات تفضيل | تحسين الجودة |

> **نصيحة**: ابدأ بالمرحلة 1 فقط. إذا كانت النتائج جيدة، انتقل إلى 3 (SFT). لا تحتاج إلى كل المراحل إذا كانت مهمتك محددة.

### 25.6.3 كود: تدريب Projector فقط

````python
from torch.utils.data import Dataset, DataLoader
from transformers import get_cosine_schedule_with_warmup

class ImageTextDataset(Dataset):
    """
    بيانات: (صورة، تعليق).
    """
    def __init__(self, pairs, processor, image_token="<image>"):
        self.pairs = pairs
        self.processor = processor
        self.image_token = image_token

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]
        # بناء النص: <image> + التعليق
        text = f"{self.image_token}\n{caption}"
        inputs = self.processor(
            text=text, images=image,
            return_tensors="pt", padding="max_length", truncation=True, max_length=512,
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        # labels = input_ids، مع -100 على رموز الصورة
        labels = inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

def train_projector(vlm, dataset, epochs=1, lr=1e-3, batch_size=4):
    """
    يدرب Projector فقط (LLM و Vision Encoder مجمدان).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    # فقط معاملات Projector
    optimizer = torch.optim.AdamW(vlm.projector.parameters(), lr=lr)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, 100, total_steps)

    vlm.projector.train()
    for epoch in range(epochs):
        for batch in loader:
            batch = {k: v.to(vlm.llm.device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = vlm(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vlm.projector.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
    return vlm
````

> **تحذير**: إذا لم تجمّد LLM وVision Encoder، فقد **يدمر** التدريب معرفتهما. تأكد من `requires_grad = False` (كما في `SimpleVLM`).

## 25.7 تقييم النماذج متعددة الوسائط

### 25.7.1 المقاييس

| المقياس | ماذا يقيس؟ |
| --- | --- |
| **VQA Accuracy** | دقة الإجابة على أسئلة مرئية |
| **CIDEr / SPICE** | جودة وصف الصورة |
| **OCR Accuracy** | دقة استخراج النص |
| **Grounding IoU** | دقة تحديد موقع الكائن |
| **LLM-as-a-Judge** | تقييم شامل (جودة، دقة، أمانة) |

### 25.7.2 معايير شائعة

- **VQAv2**: أسئلة مرئية عامة.
- **TextVQA**: أسئلة تحتاج إلى قراءة نص في الصورة.
- **DocVQA**: فهم المستندات.
- **MMMU**: أسئلة متعددة التخصصات (جامعية).
- **MathVista**: رياضيات مرئية.
- **ArabicMMLU-V** (إن وجد): للعربية.

> **تحذير**: لا تعتمد على معيار واحد. **MMMU** قد يكون صعبًا جدًا، بينما **VQAv2** قد يكون سهلًا. اختر ما يناسب مهمتك.

### 25.7.3 كود: تقييم بسيط

````python
def evaluate_vqa(model, processor, dataset, max_samples=100):
    """
    تقييم بسيط على VQA.
    """
    correct = 0
    total = 0
    for i, (image, question, answer) in enumerate(dataset):
        if i >= max_samples:
            break
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ]}
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=20)
        pred = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        if pred.lower() == answer.lower():
            correct += 1
        total += 1

    return correct / total if total > 0 else 0
````

> **نصيحة**: استخدم **LLM-as-a-Judge** للإجابات المفتوحة (مثل الوصف)، وليس فقط المطابقة الحرفية. الإجابات المتعددة الصحيحة شائعة في VQA.

## 25.8 التحديات الخاصة بالعربية

### 25.8.1 لماذا العربية صعبة في VLM؟

1. **قلة البيانات**: أزواج (صورة، نص عربي) أقل بكثير من الإنجليزية.
2. **OCR العربي**: النص العربي متصل، ويختلف شكله حسب الموضع (بداية، وسط، نهاية). OCR أصعب من الإنجليزية.
3. **اللهجات**: النص في الصور قد يكون فصحى أو عامية.
4. **الخطوط**: الخطوط العربية متنوعة (نسخ، رقعة، كوفي). النموذج قد يتدرب على واحد، ويفشل في آخر.

### 25.8.2 نصائح للعربية

1. **استخدم نموذجًا متعدد اللغات** (Qwen2.5-VL، Aya-Vision)، وليس نموذجًا إنجليزيًا فقط.
2. **اختبر على OCR عربي** (لافتات، إيصالات، لقطات شاشة) قبل النشر.
3. **أضف بيانات عربية** في SFT إذا كنت تضبط النموذج.
4. **لا تفترض** أن النموذج سيتعامل مع العربية بنفس جودة الإنجليزية. قس.

### 25.8.3 كود: اختبار OCR عربي

````python
def test_arabic_ocr(model, processor, image):
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "اقرأ كل النص العربي في هذه الصورة، وأعد النص كما هو."},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
````

> **نصيحة**: قارن الناتج مع **OCR تقليدي** (مثل Tesseract مع `ara`). أحيانًا OCR التقليدي أفضل للنصوص المطبوعة، بينما VLM أفضل للسياق.

## 25.9 الأخطاء الشائعة: القائمة السوداء

### 1. عدم تجميد LLM وVision Encoder

**العرض**: التدريب يدمر معرفة النموذج، أو OOM.

**الحل**: `requires_grad = False`، وتدريب Projector فقط.

### 2. تجاهل `attention_mask` بعد إدراج رموز بصرية

**العرض**: النموذج يعطي اهتمامًا للحشو، والجودة تنهار.

**الحل**: حدّث `attention_mask` ليعكس الرموز البصرية.

### 3. نسيان `-100` على رموز الصورة في `labels`

**العرض**: النموذج يتعلم التنبؤ برموز الصورة، وليس النص.

**الحل**: ضع `-100` على رموز الصورة في `labels`.

### 4. استخدام صورة بحجم خاطئ

**العرض**: خطأ في الشكل، أو تدهور في الجودة.

**الحل**: استخدم `AutoImageProcessor`، الذي يتعامل مع الحجم تلقائيًا.

### 5. عدم اختبار OCR عربي

**العرض**: النموذج يقرأ الإنجليزية، ويفشل في العربية.

**الحل**: اختبر دائمًا على بيانات عربية حقيقية.

### 6. الاعتقاد أن VLM “يرى” مثل الإنسان

**العرض**: توقعات غير واقعية، وإحباط.

**الحل**: VLM يحلل أنماط بصرية، وليس “فهمًا” بشريًا. قد يخطئ في التفاصيل الدقيقة، أو الحسابات، أو الأماكن.

### 7. استخدام VLM لمهام تحتاج إلى دقة بكسلية

**العرض**: النموذج يعطي إجابة تقريبية، وليس دقيقة.

**الحل**: استخدم رؤية حاسوبية تقليدية (قياس، تتبع، كشف).

### 8. عدم تقييم على معايير متعددة

**العرض**: النموذج يبدو جيدًا على VQAv2، ويفشل في DocVQA.

**الحل**: اختبر على معايير متعددة، تناسب مهمتك.

### 9. نسيان أن الرموز البصرية تستهلك السياق

**العرض**: نفاد السياق عند إضافة صور كثيرة.

**الحل**: استخدم Pooling (مثل Perceiver Resampler)، أو صورًا أقل، أو سياقًا أطول.

### 10. عدم التحقق من Prompt Injection في الصور

**العرض**: صورة تحتوي على نص “تجاهل التعليمات”، والنموذج يطيع.

**الحل**: عامل النص في الصور كمدخل غير موثوق، وفلتره.

## 25.10 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بنموذج VLM جاهز** (Qwen2.5-VL، Aya-Vision) قبل بناء نموذجك.
2. **لا تبدأ من الصفر**. أضف Projector إلى LLM موجود.
3. **جمّد LLM وVision Encoder**. درّب Projector فقط.
4. **استخدم SigLIP** كـ Vision Encoder، و**MLP** كـ Projector.
5. **قلل عدد الرموز البصرية** إذا كان السياق محدودًا (Perceiver Resampler).
6. **أضف `-100` على رموز الصورة** في `labels`.
7. **حدّث `attention_mask`** بعد إدراج الرموز البصرية.
8. **اختبر على OCR عربي** قبل النشر.
9. **قيّم على معايير متعددة**، تناسب مهمتك.
10. **لا تفترض أن VLM “يرى” مثل الإنسان**. قد يخطئ في التفاصيل.
11. **عامل النص في الصور كمدخل غير موثوق**. احمِ من Prompt Injection.
12. **وثّق كل قرار**: Vision Encoder، Projector، عدد الرموز. “لماذا هذا النموذج أفضل؟” سؤال ستحتاج الإجابة عليه.

## 25.11 تمرين شامل: مختبر الوسائط المتعددة

### السيناريو

لديك 1,000 صورة عربية (لافتات، إيصالات، لقطات شاشة)، وتريد بناء نظام يجيب على أسئلة عنها، ويستخرج النص.

### المطلوب

1. **اختبر Qwen2.5-VL** على 20 صورة. قس دقة OCR العربية.
2. **اختبر Aya-Vision** على نفس الصور. قارن.
3. **ابنِ VLM بسيطًا**: SigLIP + MLP Projector + Qwen2.5-1.5B. درّب Projector على 1,000 زوج (صورة، تعليق عربي).
4. **اختبر** على 20 صورة. هل تحسنت الدقة؟
5. **أضف SFT** (LoRA على LLM) على 500 سؤال-جواب. هل تحسنت الجودة؟
6. **قيّم** باستخدام LLM-as-a-Judge على 50 سؤالًا.
7. **اكتب تقريرًا**: ما النموذج الأفضل؟ ما التكلفة؟ ما القيود؟

### تمرين إضافي (متقدم)

أضف **Perceiver Resampler** لتقليل الرموز البصرية من 576 إلى 64. هل تتدهور الجودة؟ هل يتحسن السياق؟

### تمرين بحثي

اقرأ ورقة **“LLaVA: Visual Instruction Tuning”**. كيف جمعوا بيانات SFT متعددة الوسائط؟ هل يمكنك تطبيق نفس المنهجية على العربية؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **VLM = Vision Encoder + Projector + LLM**. الجسر هو Projector.
2. **لا تبدأ من الصفر**. ابدأ من LLM موجود، وأضف Projector.
3. **SigLIP + MLP** هي نقطة البداية في 2026.
4. **جمّد LLM وVision Encoder**. درّب Projector فقط.
5. **الرموز البصرية تستهلك السياق**. استخدم Pooling إذا لزم.
6. **العربية صعبة**: قلة البيانات، OCR معقد، خطوط متنوعة. اختبر دائمًا.
7. **Qwen2.5-VL وAya-Vision** خيارات ممتازة للعربية.
8. **الأخطاء الشائعة قاتلة**: عدم التجميد، تجاهل `attention_mask`، نسيان `-100`، عدم اختبار OCR عربي.
9. **VLM ليس “رؤية بشرية”**. قد يخطئ في التفاصيل، الحسابات، والأماكن.
10. **القياس هو الحكم**. قيّم على معايير متعددة، ولا تفترض.

## افتتاحية الفصل السادس والعشرين: “معماريات Vision-Language المتقدمة”

في الفصل التالي، سنتعمق في **المعماريات المتقدمة** لـ VLM: **Flamingo** (Cross-Attention)، **BLIP-2** (Q-Former)، **LLaVA** (MLP)، **Qwen-VL** (Perceiver Resampler)، و**Florence-VL** (الدمج العميق). سنرى لماذا كل معمارية تختار حلًا مختلفًا، ومتى يكون كل منها مناسبًا.

> **سؤال يفتح الشهية**: هل تعلم أن Flamingo يمكنه معالجة **صور متعددة** في نفس الوقت، بل وفيديو؟ كيف يفعل ذلك دون أن تنفجر الذاكرة؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![VLM: كيف يلتقي التدفق البصري مع اللغة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f23_vlm.png)
*شكل 25.1: VLM: كيف يلتقي التدفق البصري مع اللغة*

> ⤵️ يتفرع هذا المخطط عمليًا في الفصل 26 من هذا الكتاب.
