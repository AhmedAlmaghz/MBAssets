## الفصل 26: معماريات Vision-Language المتقدمة — خمس فلسفات في رؤية واحدة

## افتتاحية: حكاية خمسة مترجمين في مؤتمر دولي

في مؤتمر دولي، اجتمع خمسة مترجمين، كل واحد له فلسفته في ترجمة خطاب يلقيه متحدث أجنبي أمام شاشة عرض شرائح. الأول كان يترجم **كل شريحة** إلى ملاحظات مختصرة، ثم يلقي الخطاب من الملاحظات (Flamingo). الثاني كان يرسل **مساعدًا** إلى الشاشة، يعود إليه بملخص كل شريحة، ثم يترجم الملخص (BLIP-2). الثالث كان يترجم **مباشرة** من الشاشة، دون وسيط، لكنه يستخدم قاموسًا بسيطًا (LLaVA). الرابع كان يستخدم **فريقًا** من المساعدين، كل واحد متخصص في نوع شرائح (نصوص، رسوم، صور)، ثم يدمج تقاريرهم (Qwen-VL). الخامس كان يجلس **أمام** الشاشة، ويرى كل شيء، ويترجم **بالتفاعل** مع المتحدث (Florence-VL).

خمس فلسفات. خمس معماريات. كل واحدة تحل مشكلة “كيف ندمج الصورة مع النص” بطريقة مختلفة. هذا الفصل هو دليل تلك الفلسفات. لن نقول “أيها أفضل”، لأن الإجابة تعتمد على المهمة. لكننا سنكشف **لماذا** اختار كل فريق فلسفته، و**ماذا** يدفع ثمنًا مقابلها.

## 26.1 الخريطة: خمس معماريات، خمس مقايضات

| المعمارية | آلية الدمج | عدد الرموز البصرية | قوة | ضعف | الاستخدام |
| --- | --- | --- | --- | --- | --- |
| **LLaVA** | MLP بسيط | مرتفع (576) | بسيط، سريع التدريب | سياق مكلف | VQA عام، تعليمات بسيطة |
| **BLIP-2** | Q-Former | منخفض (32) | كفء في السياق | يفقد تفاصيل | وصف الصور، استرجاع |
| **Flamingo** | Cross-Attention + Perceiver | منخفض (64) | يدعم صورًا متعددة/فيديو | معقد، بطيء | محادثة متعددة الصور |
| **Qwen-VL** | Perceiver + دقة ديناميكية | متغير | يدعم دقة عالية/عربية | معقد | OCR، مستندات |
| **Florence-VL** | Deep Fusion | منخفض | تمثيل بصري غني | تكلفة تدريب عالية | مهام بصرية معقدة |

> **نصيحة**: لا تختر المعمارية بناءً على “الأحدث”. اختر بناءً على **المهمة**: إذا كانت مهمتك OCR بدقة عالية، فـ Qwen-VL. إذا كانت محادثة متعددة الصور، فـ Flamingo. إذا كانت VQA بسيطة، فـ LLaVA كافٍ.

## 26.2 LLaVA: البساطة التي انتصرت

### 26.2.1 الفكرة

**LLaVA** (Liu et al., 2023) هو أبسط نموذج VLM: **CLIP ViT + MLP Projector + LLaMA**. لا Q-Former، لا Cross-Attention، لا Perceiver. فقط طبقتان خطيتان تربط بين Vision Encoder وLLM.

### 26.2.2 لماذا نجح رغم بساطته؟

1. **التدريب على بيانات تعليمات بصرية**: LLaVA كان أول من جمع **158K** مثال (صورة، تعليمات، إجابة) باستخدام GPT-4. هذا جعل النموذج يتعلم اتباع التعليمات، وليس فقط الوصف.
2. **تجربة بسيطة**: لا تعقيد في المعمارية، فالتدريب مستقر، والتكرار سريع.
3. **الأداء**: رغم بساطته، تفوق على نماذج أعقد في VQA.

> **درس**: في التعلم العميق، **البساطة + البيانات الجيدة** غالبًا تتفوق على **التعقيد + البيانات القليلة**. LLaVA أثبت ذلك.

### 26.2.3 كود: LLaVA Projector

````python
import torch
import torch.nn as nn

class LLaVAProjector(nn.Module):
    """
    MLP بسيط: Linear → GELU → Linear.
    هذا هو Projector المستخدم في LLaVA-1.5.
    """
    def __init__(self, vision_dim: int = 1024, llm_dim: int = 4096):
        super().__init__()
        self.fc1 = nn.Linear(vision_dim, llm_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def forward(self, vision_features):
        """
        vision_features: (batch, num_patches, vision_dim)
        """
        return self.fc2(self.act(self.fc1(vision_features)))
````

### 26.2.4 LLaVA-1.5: تحسينات

- **MLP بدلًا من Linear**: أداء أفضل.
- **دقة أعلى**: 336×336 بدلًا من 224×224، مما يزيد الرقع من 256 إلى 576.
- **بيانات أكثر**: 665K مثال تعليمات.

> **تحذير**: LLaVA-1.5 يستخدم **576 رمزًا بصريًا** لكل صورة. هذا يستهلك سياقًا كبيرًا. إذا كنت تخدم سياقًا 4K، فالصورة وحدها تستهلك 14% من السياق. فكر في تقليل الرموز (عبر Pooling) إذا كان السياق محدودًا.

## 26.3 BLIP-2: Q-Former والكفاءة

### 26.3.1 الفكرة

**BLIP-2** (Li et al., 2023) يسأل: لماذا نمرر **كل** رقع الصورة إلى LLM؟ لماذا لا نضغطها إلى عدد صغير من الرموز، تحمل “جوهر” الصورة؟

الحل: **Q-Former** (Querying Transformer). إنه محوّل صغير يحتوي على **32 استعلامًا قابلًا للتعلم**. هذه الاستعلامات **تنتبه** إلى رقع الصورة، وتستخرج المعلومات الأكثر أهمية. النتيجة: 32 رمزًا بصريًا فقط (بدلًا من 576).

### 26.3.2 كيف يعمل Q-Former؟

````text
رقع الصورة (576 × 1024)
    ↓
[Q-Former]
    ├── 32 استعلامًا قابلًا للتعلم (query)
    ├── Cross-Attention: استعلامات تنتبه إلى رقع الصورة
    ├── Self-Attention: استعلامات تتفاعل مع بعضها
    └── FFN
    ↓
32 رمزًا بصريًا (32 × 768)
    ↓
[Linear Projector]
    ↓
32 رمزًا (32 × llm_dim)
````

### 26.3.3 كود: Q-Former مبسط

````python
class QFormer(nn.Module):
    """
    Q-Former مبسط: 32 استعلامًا + Cross-Attention + Self-Attention.
    """
    def __init__(
        self,
        vision_dim: int = 1024,
        hidden_dim: int = 768,
        num_queries: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.num_queries = num_queries

        # الاستعلامات القابلة للتعلم
        self.queries = nn.Parameter(torch.randn(1, num_queries, hidden_dim) * 0.02)

        # إسقاط رقع الصورة
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)

        # طبقات Q-Former
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "self_attn": nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True),
                "norm1": nn.LayerNorm(hidden_dim),
                "cross_attn": nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True),
                "norm2": nn.LayerNorm(hidden_dim),
                "ffn": nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.GELU(),
                    nn.Linear(hidden_dim * 4, hidden_dim),
                ),
                "norm3": nn.LayerNorm(hidden_dim),
            })
            for _ in range(num_layers)
        ])

    def forward(self, vision_features):
        """
        vision_features: (batch, num_patches, vision_dim)
        يُرجع: (batch, num_queries, hidden_dim)
        """
        B = vision_features.size(0)
        x = self.vision_proj(vision_features)  # (B, P, H)
        q = self.queries.expand(B, -1, -1)      # (B, Q, H)

        for layer in self.layers:
            # Self-Attention على الاستعلامات
            h = layer["norm1"](q)
            h, _ = layer["self_attn"](h, h, h)
            q = q + h

            # Cross-Attention: استعلامات تنتبه إلى رقع الصورة
            h = layer["norm2"](q)
            h, _ = layer["cross_attn"](h, x, x)
            q = q + h

            # FFN
            q = q + layer["ffn"](layer["norm3"](q))

        return q
````

> **تحذير**: Q-Former في BLIP-2 الحقيقي أكثر تعقيدًا (يستخدم أهداف تدريب متعددة: ITM، ITC، ITG). النسخة أعلاه تعليمية، لكنها توضح الفكرة.

### 26.3.4 متى تختار BLIP-2؟

| الحالة | BLIP-2؟ |
| --- | --- |
| سياق محدود (32 رمزًا فقط) | ✅ نعم |
| مهام وصف الصور، الاسترجاع | ✅ نعم |
| مهام تحتاج إلى تفاصيل دقيقة (OCR) | ❌ LLaVA أو Qwen-VL |
| تريد تدريبًا سريعًا | ✅ نعم (لكن LLaVA أبسط) |

## 26.4 Flamingo: Cross-Attention لدعم صور متعددة

### 26.4.1 الفكرة

**Flamingo** (Alayrac et al., 2022) من DeepMind يسأل: ماذا لو أردنا معالجة **عدة صور** (أو فيديو) في نفس الوقت؟ إذا كان لكل صورة 576 رمزًا، فـ 10 صور = 5760 رمزًا. السياق ينفجر.

الحل: **لا تضع الرموز البصرية في السياق**. بدلًا من ذلك، استخدم **Cross-Attention** بين طبقات LLM والصور. LLM يبقى “نصيًا”، لكنه **ينتبه** إلى الصور عبر طبقات إضافية.

### 26.4.2 المعمارية

````text
النص → [LLM Layers] → ...
                ↑
        [Cross-Attention Layer] ← [Perceiver Resampler] ← [Vision Encoder] ← صورة
````

في كل طبقة LLM (أو كل عدة طبقات)، تُدرج طبقة **Cross-Attention** جديدة:

- **Query**: من LLM (التمثيل النصي الحالي).
- **Key/Value**: من الصور (بعد Perceiver Resampler).

### 26.4.3 Perceiver Resampler: ضغط الصور المتعددة

Flamingo يستخدم **Perceiver Resampler** لضغط كل صورة (أو إطار فيديو) إلى **64 رمزًا** ثابتًا. هذه الرموز تُخزن في “ذاكرة بصرية” يمكن لـ Cross-Attention الوصول إليها.

````python
class FlamingoCrossAttention(nn.Module):
    """
    Cross-Attention بين LLM والذاكرة البصرية.
    """
    def __init__(self, llm_dim: int, num_heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(llm_dim)
        self.cross_attn = nn.MultiheadAttention(llm_dim, num_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))  # بوابة تان

    def forward(self, x, visual_memory, visual_mask=None):
        """
        x: (batch, seq, llm_dim) - تمثيل النص
        visual_memory: (batch, num_visual_tokens, llm_dim)
        """
        h = self.norm(x)
        attn_out, _ = self.cross_attn(
            query=h, key=visual_memory, value=visual_memory,
            key_padding_mask=visual_mask,
        )
        # بوابة تان: في البداية، 0، فالنموذج لا يتأثر
        return x + torch.tanh(self.gate) * attn_out
````

> **نصيحة**: `gate` مهيأ بأصفار، ثم $\tanh(0) = 0$، فالنموذج في البداية **يتجاهل** الصورة. هذا يسمح للنموذج بتعلم “متى” ينتبه إلى الصورة، ويمنع التدمير المبكر. تقنية “Tanh Gating” من Flamingo، وتستخدم في نماذج أخرى (مثل Idefics).

### 26.4.4 متى تختار Flamingo؟

| الحالة | Flamingo؟ |
| --- | --- |
| محادثة متعددة الصور (few-shot) | ✅ نعم (مصمم لذلك) |
| فيديو | ✅ نعم |
| سياق محدود | ✅ نعم (64 رمزًا لكل صورة) |
| VQA بسيط | ❌ LLaVA أبسط |
| OCR دقيق | ❌ Qwen-VL أفضل |

> **تحذير**: Flamingo **مغلق المصدر** (DeepMind لم تنشره). لكن فكرته متاحة في نماذج مفتوحة مثل **OpenFlamingo** و**Idefics**. إذا أردت استخدامه، فاستخدم بديلًا مفتوحًا.

## 26.5 Qwen-VL: الدقة الديناميكية والعربية

### 26.5.1 الفكرة

**Qwen-VL** (Bai et al., 2023) من Alibaba يسأل: ماذا لو كانت الصورة تحتوي على **نص صغير** (مثل إيصال، مستند)؟ 576 رمزًا قد لا تكفي لقراءته بدقة.

الحل: **دقة ديناميكية (Dynamic Resolution)**. بدلًا من تحجيم كل صورة إلى 336×336، يحافظ النموذج على دقة أعلى للصور التي تحتاج إليها. النتيجة: عدد رموز متغير (قد يكون 1024 أو أكثر للصور عالية الدقة).

### 26.5.2 المكونات

1. **Vision Encoder**: ViT مع **دقة ديناميكية** (تدعم أحجامًا مختلفة).
2. **Perceiver Resampler**: لضغط الرموز (لكن مع احتفاظ بتفاصيل أكثر).
3. **LLM**: Qwen (نموذج متعدد اللغات، بما فيها العربية).
4. **M-ROPE (Multimodal RoPE)**: ترميز موضعي متعدد الوسائط، يميز بين النص والصورة.

### 26.5.3 Qwen2.5-VL: تحسينات 2026

- **Absolute Position Embedding**: بدلًا من ترميز نسبي، يستخدم مواضع مطلقة، مما يحسن فهم المواقع في الصور.
- **Interleaved-MRoPE**: لتحديد المواقع في الزمان والمكان للفيديو.
- **DeepStack**: دمج ميزات ViT متعددة المستويات.
- **دعم عربي ممتاز**: Qwen2.5-VL يدعم العربية في OCR والفهم.

> **نصيحة 2026**: **Qwen2.5-VL** هو الخيار الأول للعربية في 2026. يدعم OCR عربي، فهم المستندات، والفيديو. اختبره قبل بناء نموذجك.

### 26.5.4 كود: استخدام Qwen2.5-VL

````python
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import torch

model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_name)
model = AutoModelForVision2Seq.from_pretrained(
    model_name, torch_dtype=torch.bfloat16, device_map="auto"
)

def ask_qwen(image: Image.Image, question: str) -> str:
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

# مثال: OCR عربي
image = Image.open("arabic_sign.jpg")
print(ask_qwen(image, "اقرأ كل النص العربي في هذه الصورة، وأعد النص كما هو."))
````

> **تحذير**: Qwen2.5-VL قد يهلوس في النصوص الصغيرة جدًا. إذا كانت الصورة منخفضة الدقة، فقد يختلق نصًا. استخدم دقة أعلى، أو OCR تقليدي للتحقق.

## 26.6 Florence-VL: الدمج العميق

### 26.6.1 الفكرة

**Florence-VL** (2024–2026) يسأل: لماذا نستخدم Vision Encoder “عامًا” (مثل CLIP)؟ لماذا لا نستخدم **مشفرًا بصريًا توليديًا** (Florence-2) يفهم الصورة أعمق؟

الحل: **Florence-2** كمشفر بصري، مع **Depth-Breadth Fusion**. بدلًا من إسقاط سطحي (MLP)، يتم دمج تمثيلات الرؤية واللغة على **مستويات متعددة** من العمق.

### 26.6.2 المكونات

1. **Florence-2**: مشفر بصري متعدد المهام (وصف، كشف، تقسيم).
2. **Depth-Breadth Fusion**: دمج ميزات من طبقات مختلفة (depth)، ومن رؤوس مختلفة (breadth).
3. **Projector متعدد المستويات**: ليس مجرد MLP، بل دمج هرمي.

### 26.6.3 لماذا هذا مهم؟

لأن Florence-2 **يدرك** الصورة بشكل أغنى من CLIP. CLIP درب على مطابقة الصورة بالنص (contrastive)، لكنه لا “يفهم” التفاصيل. Florence-2 درب على مهام متعددة (وصف، كشف، OCR)، فتمثيلاته أغنى.

> **نصيحة**: Florence-VL ليس نموذجًا جاهزًا للاستخدام المباشر (حتى 2026، التطبيقات محدودة). لكن فكرته (استخدام مشفر بصري أقوى) تستحق المتابعة. إذا كنت تبني VLM، جرّب Florence-2 كمشفر بدلًا من CLIP.

### 26.6.4 كود: استخدام Florence-2 كمشفر

````python
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image

model_name = "microsoft/Florence-2-large"
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name, trust_remote_code=True, torch_dtype=torch.bfloat16
).to("cuda")

def florence_caption(image: Image.Image) -> str:
    prompt = "<MORE_DETAILED_CAPTION>"
    inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=100)
    return processor.batch_decode(out, skip_special_tokens=True)[0]
````

> **تحذير**: Florence-2 ليس VLM بالمعنى الكامل (لا يحادث). إنه مشفر بصري متعدد المهام. لبناء VLM، تحتاج إلى ربطه بـ LLM عبر Projector، وتدريب المشروع.

## 26.7 المقارنة العملية: أي معمارية لأي مهمة؟

### 26.7.1 جدول القرار

| المهمة | المعمارية المفضلة | السبب |
| --- | --- | --- |
| **VQA عام** | LLaVA | بسيط، سريع، كافٍ |
| **OCR عربي** | Qwen2.5-VL | دقة ديناميكية، دعم عربي |
| **مستندات (DocVQA)** | Qwen2.5-VL | دقة عالية، فهم تخطيط |
| **محادثة متعددة الصور** | Flamingo (OpenFlamingo/Idefics) | Cross-Attention، ذاكرة بصرية |
| **فيديو** | Qwen2.5-VL أو Flamingo | دعم زمني |
| **وصف الصور** | BLIP-2 أو LLaVA | كفء، جودة جيدة |
| **مهام بصرية معقدة (كشف، تقسيم)** | Florence-VL (أو نموذج متخصص) | مشفر بصري غني |
| **سياق محدود** | BLIP-2 أو Flamingo | رموز بصرية قليلة |

### 26.7.2 ماذا تختار في 2026؟

1. **للعربية**: Qwen2.5-VL (أو Aya-Vision إذا كنت تريد نموذجًا أصغر).
2. **للبساطة**: LLaVA (أو LLaVA-OneVision).
3. **للسياق المحدود**: BLIP-2 أو Idefics.
4. **للفيديو**: Qwen2.5-VL.
5. **للبحث**: Florence-VL (إذا كنت تبني نموذجك).

> **نصيحة**: لا تبنِ نموذجك من الصفر إلا إذا كنت **باحثًا** أو لديك **مهمة متخصصة جدًا**. استخدم نموذجًا جاهزًا، واضبطه بـ LoRA إذا لزم.

## 26.8 الأخطاء الشائعة: القائمة السوداء

### 1. استخدام LLaVA لـ OCR دقيق

**العرض**: النموذج يقرأ النص بشكل خاطئ، أو يختلق.

**الحل**: استخدم Qwen2.5-VL، أو OCR تقليدي.

### 2. اختيار معمارية بناءً على “الأحدث”

**العرض**: استخدام Florence-VL لمهمة بسيطة، وتعقيد بلا فائدة.

**الحل**: اختر بناءً على المهمة.

### 3. تجاهل عدد الرموز البصرية

**العرض**: نفاد السياق عند 5 صور.

**الحل**: استخدم Pooling، أو معمارية برموز أقل (BLIP-2، Flamingo).

### 4. عدم تجميد Vision Encoder

**العرض**: التدريب يدمر التمثيلات البصرية.

**الحل**: `requires_grad = False`.

### 5. استخدام Q-Former دون تدريب كافٍ

**العرض**: الاستعلامات لا تتعلم شيئًا مفيدًا.

**الحل**: Q-Former يحتاج إلى بيانات كبيرة (ملايين الأزواج). ابدأ بـ MLP إذا كانت بياناتك محدودة.

### 6. تجاهل Tanh Gating في Cross-Attention

**العرض**: النموذج يتدهور في البداية، أو لا يتعلم.

**الحل**: هيّئ `gate` بأصفار.

### 7. الاعتقاد أن Florence-2 هو VLM

**العرض**: محاولة محادثته، والفشل.

**الحل**: Florence-2 مشفر بصري، وليس VLM. اربطه بـ LLM أولًا.

### 8. عدم اختبار OCR عربي

**العرض**: النموذج يقرأ الإنجليزية، ويفشل في العربية.

**الحل**: اختبر دائمًا على عربية حقيقية.

### 9. استخدام دقة منخفضة للصور النصية

**العرض**: النموذج لا يقرأ النص الصغير.

**الحل**: استخدم دقة أعلى (Qwen-VL يدعم ذلك)، أو قص الصورة.

### 10. عدم تقييم على معايير متعددة

**العرض**: النموذج يبدو جيدًا على VQAv2، ويفشل في DocVQA.

**الحل**: اختبر على معايير متعددة تناسب مهمتك.

## 26.9 أفضل الممارسات: قائمة المهندس المحترف

1. **اختر المعمارية بناءً على المهمة**، وليس “الأحدث”.
2. **للعربية**: Qwen2.5-VL أو Aya-Vision.
3. **للبساطة**: LLaVA.
4. **للسياق المحدود**: BLIP-2 أو Flamingo.
5. **جمّد Vision Encoder دائمًا**. درّب Projector فقط.
6. **Tanh Gating** في Cross-Attention. لا تنسها.
7. **Q-Former يحتاج إلى بيانات كبيرة**. ابدأ بـ MLP إذا كانت بياناتك محدودة.
8. **اختبر OCR عربي** قبل النشر.
9. **استخدم دقة ديناميكية** للصور النصية.
10. **قيّم على معايير متعددة**، تناسب مهمتك.
11. **وثّق كل قرار**: المعمارية، Vision Encoder، عدد الرموز. “لماذا هذا النموذج أفضل؟” سؤال ستحتاج الإجابة عليه.
12. **القياس هو الحكم**. لا تفترض. اختبر، قارن، ووثّق.

## 26.10 تمرين شامل: مختبر المعماريات

### السيناريو

لديك ثلاث مهام:

1. الإجابة على أسئلة عامة عن صور (VQA).
2. قراءة لافتات عربية (OCR).
3. محادثة عن 5 صور متعددة.

### المطلوب

1. **لكل مهمة**، اختر المعمارية المناسبة، وبرر.
2. **نفّذ المهمة 1** بـ LLaVA (أو Qwen2.5-VL). قس الدقة على 20 سؤالًا.
3. **نفّذ المهمة 2** بـ Qwen2.5-VL. قارن مع Tesseract (OCR تقليدي).
4. **نفّذ المهمة 3** بـ Qwen2.5-VL (يدعم صورًا متعددة). هل يعمل؟ كم يستهلك من السياق؟
5. **جرّب BLIP-2** على المهمة 1. قارن عدد الرموز والدقة.
6. **اكتب تقريرًا**: أي معمارية كانت الأفضل لكل مهمة؟ لماذا؟ ما التكلفة؟

### تمرين إضافي (متقدم)

ابنِ VLM بسيطًا (LLaVA-style) باستخدام **Florence-2** كمشفر، بدلًا من CLIP. هل يتحسن الأداء؟ (تلميح: تحتاج إلى Projector يتعامل مع أبعاد Florence-2.)

### تمرين بحثي

اقرأ ورقة **“Flamingo: a Visual Language Model for Few-Shot Learning”**. كيف يدعم Flamingo **few-shot** مع صور متعددة؟ ما التقنية التي تسمح بذلك دون إعادة تدريب؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **خمس معماريات، خمس فلسفات**. لا “أفضل” مطلق.
2. **LLaVA**: بسيط، MLP، 576 رمزًا. جيد لـ VQA العام.
3. **BLIP-2**: Q-Former، 32 رمزًا. جيد للسياق المحدود.
4. **Flamingo**: Cross-Attention + Perceiver، 64 رمزًا. جيد لصور متعددة/فيديو.
5. **Qwen2.5-VL**: دقة ديناميكية، دعم عربي. جيد لـ OCR والمستندات.
6. **Florence-VL**: دمج عميق، مشفر بصري غني. جيد للمهام البصرية المعقدة.
7. **Tanh Gating** في Cross-Attention ضروري للاستقرار.
8. **جمّد Vision Encoder**. درّب Projector فقط.
9. **الأخطاء الشائعة قاتلة**: استخدام LLaVA لـ OCR، تجاهل عدد الرموز، عدم اختبار العربية.
10. **القياس هو الحكم**. اختر بناءً على المهمة، واختبر على بياناتك.

## افتتاحية الفصل السابع والعشرين: “بناء VLM عمليًا من نموذج موجود”

في الفصل التالي، سنطبق ما تعلمناه. سنبني **VLM عربيًا** خطوة بخطوة: من اختيار النموذج الأساسي، إلى تجهيز البيانات، إلى تدريب Projector، إلى SFT، إلى التقييم. سنستخدم كودًا كاملًا، قابلًا للتشغيل، مع نصائح وتلميحات لكل خطوة.

> **سؤال يفتح الشهية**: هل تعلم أنك يمكن أن تبني VLM عربيًا يفهم الصور في **أقل من يوم**، باستخدام GPU واحدة، ونموذج موجود؟ كيف؟ سنكتشف في الفصل القادم.
