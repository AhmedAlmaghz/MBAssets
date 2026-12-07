# <span class="chapter-number">41 / 69</span> الفصل 41: نماذج الرؤية واللغة (VLMs) — LLaVA وFlamingo وBLIP-2 {#chapter-41 .chapter-title}

![خريطة الفصل 41: الفصل 41: نماذج الرؤية واللغة (VLMs) — LLaVA وFlamingo وBLIP-2](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-41.svg){.mind-map}

![مخطط مفاهيم الفصل 41: الفصل 41: نماذج الرؤية واللغة (VLMs) — LLaVA وFlamingo وBLIP-2](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-41.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

لنعد إلى حيث توقفنا. لدينا الآن مكوّنان قويان جاهزان تمامًا: **Vision Transformer** يستطيع تحويل أي صورة إلى تسلسل غني من التمثيلات الرقمية، و**CLIP** يستطيع ربط هذه التمثيلات بالمعنى اللغوي عبر فضاء مشترك. ولدينا من فصول سابقة في هذا الكتاب **نموذج لغوي ضخم** قادر على الاستدلال المعقد، الحوار الطبيعي، وتوليد نص متماسك بطلاقة مذهلة.

السؤال الذي يطرحه أي مهندس Multimodal فور أن يصل إلى هذه النقطة: **كيف أدمج هذين العالمين في نظام واحد؟** كيف أجعل GPT، أو Llama، أو أي LLM بنيناه عبر هذا الكتاب، "يرى" صورة فعليًا، ثم يستخدم قدراته اللغوية الكاملة — الاستدلال، التلخيص، الإجابة على الأسئلة، حتى كتابة كود — ليتفاعل مع محتوى تلك الصورة؟

هذا بالضبط هو التحدي الذي واجهته فرق البحث في 2022-2023، وأنتج حلولًا متعددة الإبداع تحت مظلة واحدة تُسمى **Vision-Language Models (VLMs)**: BLIP-2 من Salesforce، Flamingo من DeepMind، وLLaVA من جامعة ويسكونسن-ماديسون ومايكروسوفت. ثلاثتها تحل نفس المشكلة الجوهرية بثلاث فلسفات هندسية مختلفة، وفهم الفروقات بينها هو بالضبط ما يُسأل عنه في مقابلات هندسة Multimodal الحديثة: *"GPT-4V وGemini يستطيعان "رؤية" الصور رغم أنهما في الأساس Transformer نصي — كيف هندسيًا يتم هذا الدمج؟ وما المقايضات بين الطرق المختلفة؟"*

المشكلة الجوهرية التي يجب حلّها هي مشكلة **"المحاذاة المعمارية" (Architectural Alignment)**: تمثيلات ViT تعيش في فضاء بُعده مختلف تمامًا عن فضاء Embedding الخاص بالـ LLM، وبِنيتهما مُدرَّبتان بشكل منفصل تمامًا على مهام مختلفة جذريًا. كيف "تتحدث" هاتان الشبكتان مع بعضهما البعض دون إعادة تدريب كل شيء من الصفر (مكلف جدًا) ودون فقدان القدرات اللغوية الهائلة التي اكتسبها الـ LLM بالفعل عبر تريليونات الرموز؟

---


---

## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

تخيّل أن لديك مترجمًا بشريًا محترفًا للغة الإشارة (الـ LLM)، ولديك مصوّرًا محترفًا (ViT/CLIP) يستطيع "فهم" الصورة بدقة لكنه لا يتحدث اللغة نفسها التي يفهمها المترجم. السؤال: كيف تجعلهما يتعاونان لإنتاج وصف أو إجابة؟

الحل الأبسط رياضيًا (وهو بالضبط ما فعلته LLaVA): ضع **مترجمًا صغيرًا بينهما** — شبكة بسيطة جدًا (حتى لو كانت طبقة خطية واحدة أو MLP بطبقتين) مهمتها الوحيدة هي أخذ "لغة الصورة" (تمثيلات ViT) وتحويلها إلى شيء يبدو "كالكلمات" من منظور الـ LLM. أي، نُحوّل كل Patch من الصورة إلى متجه بنفس بُعد Token Embedding الذي يتوقعه الـ LLM، ثم **نحقن هذه المتجهات مباشرة في بداية تسلسل المدخلات**، قبل الكلمات النصية الفعلية للسؤال.

من منظور الـ LLM، هذا "الرمز البصري" لا يختلف شكليًا عن أي رمز نصي آخر — هو مجرد متجه بنفس الأبعاد يدخل في نفس آلية Self-Attention، ويتفاعل مع باقي الرموز (النصية) تمامًا كما تتفاعل الكلمات مع بعضها. الفرق الوحيد: هذا المتجه **لم يأتِ من جدول Embedding المفردات النصية، بل من ViT بعد مروره عبر طبقة الإسقاط (Connector)**.

الفكرة الأعمق هنا، والتي يجب أن تستوعبها جيدًا: **LLM لا "يعرف" أنه يرى صورة بالمعنى الحرفي**. كل ما يفعله هو معالجة تسلسل من المتجهات عبر Self-Attention كالمعتاد تمامًا. "الرؤية" تحدث بالكامل في كيفية **تحويل** الصورة إلى هذه المتجهات قبل أن تدخل الـ LLM — وهذا بالضبط هو سحر وبساطة هذه الفكرة في آن واحد.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ) المعمارية العامة لأي VLM

بغض النظر عن التفاصيل، كل VLM حديث يتبع هذا المخطط الرياضي العام:


> **$𝐙_{visual} = f_{vision}(𝐱_{image})\in\mathbb{R}^{N \times d_{v}}$**


> **$𝐇_{visual} = g_{connector}(𝐙_{visual})\in\mathbb{R}^{M × dllm}$**


> **$𝐇_{input} = [𝐇_{visual};𝐄_{text}(𝐱_{text})]\in\mathbb{R}^{(M + T) × dllm}$**


> **$𝐲 = LLM(𝐇_{input})$**


حيث:
$- f_{vision}$: مشفّر الرؤية (ViT/CLIP) يُنتج N تمثيل رقعة ببُعد $d_{v}$.
$- g_{connector}$: الجسر الذي يحوّل البُعد $d_{v}$ إلى $d_{llm}$ (بُعد Embedding للـ LLM)، وقد يُغيّر العدد من N إلى M (في Q-Former وPerceiver Resampler، عادة M<N لضغط المعلومات).
$- 𝐄_{text}$: طبقة Embedding النصية القياسية للـ LLM.
- [ · ; · ]: الدمج (Concatenation) على طول محور التسلسل.

هذا التسلسل المدموج 𝐇₍input₎ يُمرَّر للـ LLM **كأنه تسلسل نصي عادي بالكامل** (في LLaVA وBLIP-2) — هنا يكمن جمال الفكرة: **لا حاجة لتعديل معمارية الـ LLM نفسها إطلاقًا**.

#### ب) LLaVA: الإسقاط الخطي/MLP البسيط

في LLaVA (Liu et al., 2023)، الـ Connector هو ببساطة:


> **$g_{connector}(𝐙_{visual}) = 𝐖_{2} \cdot GELU(𝐖_{1} \cdot 𝐙_{visual})$**


(في النسخة الأصلية كان إسقاطًا خطيًا واحدًا فقط $𝐖 \cdot 𝐙_{visual}$؛ LLaVA-1.5 استبدله بـ MLP بطبقتين لتحسين الأداء). هنا **M = N**: عدد الرموز البصرية الداخلة للـ LLM يساوي بالضبط عدد رقع ViT (مثلًا 576 رمزًا بصريًا لصورة 336×336 برقعة 14×14) — لا ضغط أو تلخيص، كل رقعة تصبح رمزًا بصريًا مباشرة.

**مقايضة مهمة**: البساطة هنا رائعة للتدريب والفهم، لكن 576 رمزًا بصريًا لكل صورة يعني تسلسل مدخلات طويلًا جدًا — مكلف حسابيًا خاصة مع صور متعددة أو فيديو.

#### ج) BLIP-2: Querying Transformer (Q-Former)

BLIP-2 (Li et al., 2023) يحل مشكلة طول التسلسل عبر شبكة وسيطة صغيرة تُسمى **Q-Former**، تحتوي عددًا **ثابتًا** من "الاستعلامات القابلة للتعلّم" (Learnable Queries)، عادة 32 استعلامًا فقط بغض النظر عن حجم الصورة:


> **$𝐐\in\mathbb{R}^{32 \times d_{qformer}}$(قابلة للتعلّم، ثابتة الحجم)**


هذه الاستعلامات تتفاعل مع ميزات ViT عبر **Cross-Attention**:


> **𝐐⁽′⁾ = CrossAttention(Query = 𝐐, Key/Value = 𝐙₍visual₎)**


بالإضافة إلى Self-Attention بين الاستعلامات نفسها، وأحيانًا Self-Attention مشترك مع نص (في مرحلة تدريب أولى تجمع بين مهام Contrastive شبيهة بـ CLIP، Image-Text Matching، وImage-Grounded Text Generation). الناتج النهائي: **32 متجهًا فقط** بغض النظر عن حجم الصورة الأصلية أو عدد رقعها، تُسقَط خطيًا لبُعد الـ LLM ثم تُدمَج في التسلسل.

**لماذا هذا أذكى حسابيًا؟** لأن M = 32≪N = 576 — ضغط هائل في طول التسلسل البصري يقلّل التكلفة الحسابية في الـ LLM بشكل كبير، خاصة عند التعامل مع عدة صور أو فيديو. الثمن: عملية تدريب Q-Former أكثر تعقيدًا (مرحلتان منفصلتان بأهداف متعددة).

#### د) Flamingo: Perceiver Resampler + Gated Cross-Attention

Flamingo (Alayrac et al., 2022, DeepMind) يأخذ نهجًا مختلفًا جذريًا: بدلًا من حقن الرموز البصرية **داخل** تسلسل المدخلات النصي، يُدخل **طبقات Cross-Attention جديدة بالكامل** تتخلل طبقات الـ LLM الأصلية (المُجمَّدة تمامًا):


> **𝐡₍ℓ₎ = 𝐡₍ℓ₎ + tanh(α₍ℓ₎) · CrossAttention(𝐡₍ℓ₎, 𝐇₍visual₎)**


حيث $\alpha_{\ell}$ معامل **بوابة (Gate) قابل للتعلّم، يبدأ عند الصفر**. هذا التفصيل بالغ الأهمية: ببدء $\alpha_{\ell} = 0$، فإن $\tanh(0) = 0$، مما يعني أن **الشبكة في بداية التدريب تتصرف بالضبط كأن طبقات Cross-Attention الجديدة غير موجودة** — القدرات اللغوية المُدرَّبة مسبقًا للـ LLM محفوظة تمامًا دون أي اضطراب، والشبكة تتعلّم **تدريجيًا** متى وكيف تستخدم المعلومات البصرية عبر زيادة $\alpha_{\ell}$ تدريجيًا أثناء التدريب. هذه التقنية تُسمى **Zero-Initialized Gating**، وهي حيلة هندسية أنيقة تحل مشكلة شائعة: كيف تُضيف قدرة جديدة لنموذج مُدرَّب مسبقًا دون أن "تُفسد" ما تعلّمه سابقًا؟

الميزة الكبرى لـ Flamingo: قدرته الطبيعية على التعامل مع **عدة صور متداخلة مع النص** (كمحادثة تحتوي عدة صور عبر الزمن، أو فيديو كتسلسل فريمات)، لأن المعلومات البصرية تُعالَج عبر Cross-Attention منفصل تمامًا عن Self-Attention النصي، فلا تُطيل تسلسل المدخلات النصي مباشرة.

### 🔴 الطبقة الثالثة: تعمّق قابل للتخطي

**مرحلتا تدريب VLM — لماذا لا ندرّب كل شيء دفعة واحدة؟**

التدريب الفعّال لأي VLM يمر بمرحلتين متمايزتين تمامًا في الهدف والبيانات:

**المرحلة الأولى — محاذاة الميزات (Feature Alignment / Pretraining)**: نُجمِّد كلًا من ViT والـ LLM بالكامل، وندرّب **فقط** الـ Connector (الإسقاط الخطي في LLaVA، أو Q-Former في BLIP-2) على ملايين أزواج (صورة، تعليق قصير بسيط) مثل تلك الموجودة في مجموعات بيانات مثل CC3M أو LAION. الهدف الوحيد هنا: تعليم الـ Connector كيف "يترجم" من فضاء Viz إلى فضاء يفهمه الـ LLM — مهمة أبسط بكثير من فهم محادثات معقدة.

**المرحلة الثانية — الضبط الدقيق بالتعليمات البصرية (Visual Instruction Tuning)**: نستخدم مجموعة بيانات أصغر بكثير لكن أعلى جودة بكثير، تحتوي محادثات متعددة الأدوار حول صور (مثل LLaVA-Instruct-150K، التي وُلِّدت جزئيًا بواسطة GPT-4 نفسه لتوليد أسئلة وأجوبة معقدة حول صور موصوفة!). هنا، نُفعِّل تدريب الـ Connector مجددًا بالإضافة إلى — عادة — **LoRA على طبقات الـ LLM** (تذكّر الفصل 34!) لتعليم النموذج كيف يستخدم المعلومات البصرية في سياق محادثة طبيعية، اتباع تعليمات، واستدلال معقد.

لماذا هذا الفصل بين المرحلتين ضروري؟ لأن دمج الهدفين معًا من البداية (محاذاة أساسية + استدلال معقد) يجعل التدريب غير مستقر: الـ Connector، وهو عشوائي التهيئة تمامًا في البداية، سينتج "ضوضاء" بصرية عشوائية تمامًا تدخل تسلسل الـ LLM، فإذا حاولنا في نفس الوقت تعليم الـ LLM استدلالًا معقدًا بناءً على هذه الضوضاء، فستنهار إشارة التدريب. الفصل بين المرحلتين يضمن أن الـ Connector "يتعلّم الكلام الأساسي" أولًا قبل الانتقال لـ"محادثات معقدة".

---

## 4. مثال محلول End-to-End

لنبنِ VLM مصغّرًا بأسلوب LLaVA (أبسط الفلسفات الثلاث وأكثرها قابلية للتطبيق تعليميًا)، نربط فيه ViT بسيط (من الفصل 39) بنموذج لغوي صغير (Decoder-only بسيط)، وندرّبه على مهمة Image Captioning.

```python
"""
VLM مصغّر بأسلوب LLaVA — ربط Vision Encoder بنموذج لغوي عبر Connector بسيط
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# 1) مشفّر الرؤية (نفس فكرة ViT من الفصل 39، لكن مبسّط)
# ---------------------------------------------------------------------
@dataclass
class VisionConfig:
    image_size: int = 28
    patch_size: int = 4
    num_channels: int = 1
    embed_dim: int = 128
    depth: int = 4
    num_heads: int = 4

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


class SimpleViT(nn.Module):
    """مشفّر رؤية مصغّر — يُنتج تمثيلًا لكل رقعة (بدون [CLS] هنا، نحتاج كل الرقع)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            config.num_channels, config.embed_dim,
            kernel_size=config.patch_size, stride=config.patch_size,
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.num_patches, config.embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim, nhead=config.num_heads,
            dim_feedforward=config.embed_dim * 4,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.depth)
        self.norm = nn.LayerNorm(config.embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        patches = patches + self.position_embedding
        encoded = self.encoder(patches)
        return self.norm(encoded)  # [B, N, D_vision] — نُعيد كل الرقع، لا رمز CLS وحده


# ---------------------------------------------------------------------
# 2) Connector (بأسلوب LLaVA): MLP يُسقط كل رقعة لبُعد الـ LLM
# ---------------------------------------------------------------------
class VisionLanguageConnector(nn.Module):
    """
    يحوّل تمثيلات ViT [B, N, D_vision] إلى "رموز بصرية"
    [B, N, D_llm] قابلة للحقن مباشرة في تسلسل مدخلات الـ LLM.
    """

    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        return self.projector(vision_features)


# ---------------------------------------------------------------------
# 3) نموذج لغوي بسيط (Decoder-only) — "عمودنا الفقري اللغوي"
# ---------------------------------------------------------------------
@dataclass
class LLMConfig:
    vocab_size: int
    embed_dim: int = 128
    depth: int = 4
    num_heads: int = 4
    max_seq_len: int = 64


class CausalSelfAttentionBlock(nn.Module):
    def __init__(self, config: LLMConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.attn = nn.MultiheadAttention(
            config.embed_dim, config.num_heads, dropout=0.1, batch_first=True
        )
        self.norm2 = nn.LayerNorm(config.embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim * 4),
            nn.GELU(),
            nn.Linear(config.embed_dim * 4, config.embed_dim),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            normed, normed, normed, attn_mask=causal_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SimpleLLM(nn.Module):
    """
    نموذج لغوي بسيط يقبل مدخلات Embeddings مباشرة
    (بدلًا من فقط معرّفات رموز) — هذا أساسي لدمج الرموز البصرية!
    """

    def __init__(self, config: LLMConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.max_seq_len, config.embed_dim)
        )
        self.blocks = nn.ModuleList(
            [CausalSelfAttentionBlock(config) for _ in range(config.depth)]
        )
        self.norm = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

    def embed_text(self, text_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(text_ids)

    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        """
        يقبل input_embeds جاهزة (قد تكون دمجًا من رموز بصرية + نصية)
        بدلًا من معرّفات رموز خام — هذا ما يسمح بحقن الرؤية.
        """
        seq_len = input_embeds.size(1)
        x = input_embeds + self.position_embedding[:, :seq_len, :]

        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1
        )

        for block in self.blocks:
            x = block(x, causal_mask)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


# ---------------------------------------------------------------------
# 4) نموذج VLM الكامل — يجمع الثلاثة معًا
# ---------------------------------------------------------------------
class MiniLLaVA(nn.Module):
    def __init__(
        self, vision_config: VisionConfig, llm_config: LLMConfig, freeze_vision: bool = True
    ):
        super().__init__()
        self.vision_encoder = SimpleViT(vision_config)
        self.connector = VisionLanguageConnector(
            vision_dim=vision_config.embed_dim, llm_dim=llm_config.embed_dim
        )
        self.llm = SimpleLLM(llm_config)

        # في التدريب الحقيقي: مشفّر الرؤية مُدرَّب مسبقًا ويُجمَّد في المرحلة الأولى
        if freeze_vision:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False

    def forward(self, images: torch.Tensor, text_ids: torch.Tensor) -> torch.Tensor:
        # 1. استخراج تمثيلات الرقع من الصورة
        vision_features = self.vision_encoder(images)        # [B, N_patches, D_vision]

        # 2. تحويلها إلى "رموز بصرية" بنفس بُعد الـ LLM
        visual_tokens = self.connector(vision_features)      # [B, N_patches, D_llm]

        # 3. تضمين النص عبر جدول Embedding القياسي للـ LLM
        text_embeds = self.llm.embed_text(text_ids)           # [B, T, D_llm]

        # 4. الدمج: الرموز البصرية أولًا، ثم النصية — بالضبط كما في LLaVA
        combined_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        # 5. تمرير التسلسل المدموج عبر الـ LLM كأنه نص عادي بالكامل!
        logits = self.llm(combined_embeds)

        # نهتم فقط بتنبؤات الجزء النصي (بعد الرموز البصرية)
        num_visual_tokens = visual_tokens.size(1)
        text_logits = logits[:, num_visual_tokens:, :]
        return text_logits


# ---------------------------------------------------------------------
# 5) بيانات تدريبية: Image Captioning على Fashion-MNIST
# ---------------------------------------------------------------------
CLASS_NAMES = [
    "تيشيرت", "بنطال", "بلوفر", "فستان", "معطف",
    "صندل", "قميص", "حذاء", "حقيبة", "كاحل",
]
VOCAB = ["<pad>", "<bos>", "<eos>"] + sorted(set("".join(CLASS_NAMES) + " هذهصورة"))
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
MAX_CAPTION_LEN = 10


def tokenize_caption(caption: str) -> list[int]:
    tokens = ["<bos>"] + list(caption) + ["<eos>"]
    ids = [TOKEN_TO_ID.get(ch, 0) for ch in tokens]
    ids += [TOKEN_TO_ID["<pad>"]] * (MAX_CAPTION_LEN - len(ids))
    return ids[:MAX_CAPTION_LEN]


class CaptioningDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        caption = f"هذه صورة {CLASS_NAMES[label]}"
        caption_ids = torch.tensor(tokenize_caption(caption), dtype=torch.long)
        # مدخل الـ LLM: كل الرموز عدا الأخير / الهدف: كل الرموز عدا الأول (shift)
        return image, caption_ids[:-1], caption_ids[1:]


# ---------------------------------------------------------------------
# 6) حلقة التدريب
# ---------------------------------------------------------------------
def train_vlm(model: MiniLLaVA, train_loader: DataLoader, num_epochs: int = 15):
    model.to(device)
    # فقط البارامترات القابلة للتدريب (Connector + LLM؛ ViT مُجمَّد)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=3e-4, weight_decay=0.01)
    pad_id = TOKEN_TO_ID["<pad>"]

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, input_ids, target_ids in train_loader:
            images = images.to(device)
            input_ids, target_ids = input_ids.to(device), target_ids.to(device)

            optimizer.zero_grad()
            logits = model(images, input_ids)

            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                target_ids.reshape(-1),
                ignore_index=pad_id,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1:02d}/{num_epochs} | Loss: {running_loss/len(train_loader):.4f}")


# ---------------------------------------------------------------------
# 7) الاستدلال: توليد وصف لصورة جديدة (Autoregressive Generation)
# ---------------------------------------------------------------------
@torch.no_grad()
def generate_caption(model: MiniLLaVA, image: torch.Tensor, max_length: int = 10) -> str:
    model.eval()
    image = image.unsqueeze(0).to(device)

    vision_features = model.vision_encoder(image)
    visual_tokens = model.connector(vision_features)

    generated_ids = [TOKEN_TO_ID["<bos>"]]
    for _ in range(max_length):
        current_ids = torch.tensor([generated_ids], device=device)
        text_embeds = model.llm.embed_text(current_ids)
        combined = torch.cat([visual_tokens, text_embeds], dim=1)
        logits = model.llm(combined)

        next_token_logits = logits[0, -1, :]
        next_token = next_token_logits.argmax().item()
        generated_ids.append(next_token)

        if next_token == TOKEN_TO_ID["<eos>"]:
            break

    id_to_token = {v: k for k, v in TOKEN_TO_ID.items()}
    tokens = [id_to_token[i] for i in generated_ids[1:-1]]  # إزالة bos/eos
    return "".join(tokens)


# ---------------------------------------------------------------------
# 8) التشغيل الكامل
# ---------------------------------------------------------------------
if __name__ == "__main__":
    transform = T.Compose([T.ToTensor()])
    train_base = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform
    )
    train_dataset = CaptioningDataset(train_base)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)

    vision_config = VisionConfig(image_size=28, patch_size=4, embed_dim=128)
    llm_config = LLMConfig(
        vocab_size=VOCAB_SIZE,
        embed_dim=128,
        max_seq_len=vision_config.num_patches + MAX_CAPTION_LEN,
    )

    model = MiniLLaVA(vision_config, llm_config, freeze_vision=False)
    # ملاحظة: في هذا المثال التعليمي الصغير لم نجمّد ViT لصغر حجم البيانات،
    # لكن في الإنتاج الحقيقي يُجمَّد ViT دائمًا في المرحلة الأولى (محاذاة الميزات).

    train_vlm(model, train_loader, num_epochs=15)

    # اختبار على صور جديدة
    test_base = torchvision.datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform
    )
    for i in range(5):
        image, label = test_base[i]
        caption = generate_caption(model, image)
        print(f"الفئة الحقيقية: {CLASS_NAMES[label]} | الوصف المُولَّد: {caption}")
```

**في الإنتاج الحقيقي**: استخدام LLaVA الفعلي عبر `transformers`:

```python
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image

model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf", torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")

image = Image.open("diagram.png")
prompt = "USER: <image>\nما الخطأ في هذا الرسم البياني؟\nASSISTANT:"

inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=200)
print(processor.decode(output_ids[0], skip_special_tokens=True))
```

لاحظ رمز `<image>` الخاص في الـ Prompt — هذا بالضبط الموضع الذي يُحقن فيه `processor` الرموز البصرية الناتجة عن الـ Connector، بنفس المبدأ الذي طبّقناه يدويًا في `MiniLLaVA`.

---

## 5. 💡 نصائح وحيل عملية

- **ابدأ دائمًا بتجميد مشفّر الرؤية** في المرحلة الأولى من التدريب — إعادة تدريبه من الصفر أو حتى ضبطه دقيقًا مبكرًا قد يُفسد التمثيلات القوية التي تعلّمها على مليارات الصور.
- **استخدم LoRA وليس Full Fine-tuning على الـ LLM** في المرحلة الثانية (Visual Instruction Tuning) — هذا يحافظ على القدرات اللغوية العامة للنموذج بينما يُكيِّفه لفهم السياق البصري، ويقلل بشدة تكلفة التدريب (راجع الفصل 34).
- **جودة بيانات الـ Instruction Tuning أهم من كميتها**: LLaVA أثبتت أن 150 ألف مثال محادثة عالية الجودة (مُولَّدة جزئيًا بـ GPT-4) يمكن أن تُنتج نموذج محادثة بصرية منافسًا جدًا، مقارنة بملايين الأمثلة الضعيفة الجودة.
- **انتبه لدقة الصورة المُدخلة**: ViT يعمل بدقة ثابتة عادة (224×224 أو 336×336) — صور بدقة أعلى تحتاج إما تصغيرًا (فقدان تفاصيل) أو تقنيات حديثة مثل **Dynamic Tiling** (تقسيم الصورة لعدة قطع تُعالَج كل منها بشكل منفصل ثم تُدمَج، كما في LLaVA-1.6).
- **عدد الرموز البصرية يُثقل تسلسل المدخلات بسرعة**: إذا كنت تدعم عدة صور في محادثة واحدة، ففكّر جديًا في الفلسفات التي تضغط المعلومة (Q-Former، Perceiver Resampler) بدلًا من الإسقاط الخطي البسيط.
- **اختبر "الهلوسة البصرية" (Visual Hallucination)** بعناية: مشكلة شائعة في VLMs هي أن النموذج "يصف" أشياء غير موجودة فعليًا في الصورة، معتمدًا على أنماط لغوية شائعة بدل المحتوى البصري الفعلي — هذا موضوع بحثي نشط جدًا حاليًا.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| تدريب الـ Connector والـ LLM معًا من الصفر دون مرحلتين منفصلتين | الـ Connector العشوائي في البداية يُدخل "ضوضاء" بصرية تُفسد إشارة تدريب الاستدلال المعقد | اتبع البروتوكول القياسي: محاذاة أولًا، ثم Instruction Tuning |
| تجاهل أن تسلسل المدخلات أصبح أطول بكثير بعد إضافة الرموز البصرية | استهلاك ذاكرة ووقت استدلال أعلى بكثير من المتوقع، خاصة مع Context Window محدود | احسب `num_visual_tokens + max_text_tokens` مسبقًا وتأكد من توافقه مع `max_seq_len` للـ LLM |
| استخدام نفس معدل التعلّم للـ Connector (عشوائي التهيئة) والـ LLM (مُدرَّب مسبقًا) | الـ Connector يحتاج معدل تعلّم أعلى نسبيًا، بينما الـ LLM (إن تدرّب جزئيًا) يحتاج معدلًا أقل بكثير لتفادي "نسيان كارثي" | استخدم معدلات تعلّم مختلفة لكل مجموعة بارامترات (Parameter Groups في المُحسِّن) |
| الافتراض أن VLM "يرى" بدقة تفاصيل صغيرة جدًا أو نصًا داخل الصورة بدقة عالية | دقة ViT محدودة (عادة 224-336 بكسل)، فتفاصيل صغيرة جدًا (نص كثيف، أرقام دقيقة) قد تُفقد في عملية تقسيم الرقع | استخدم نماذج بدقة أعلى أو تقنيات Dynamic Tiling لمهام تتطلب دقة بصرية عالية (OCR مثلًا) |
| عدم التحقق من محاذاة ترتيب الرموز البصرية والنصية بشكل صحيح | خلط ترتيب الدمج (نص قبل صورة أو العكس) دون اتساق بين التدريب والاستدلال يُفسد الأداء تمامًا | التزم بترتيب ثابت ومتسق بين مرحلتي التدريب والاستدلال (عادة: صورة ثم نص) |
| نسيان تجميد ViT بالخطأ ثم ملاحظة "انهيار" الأداء البصري بعد عدة Epochs | التدريب الكامل (Full Fine-tuning) لـ ViT على بيانات محدودة الحجم يُفسد تمثيلاته العامة القوية (Catastrophic Forgetting) | تحقق دائمًا من `requires_grad=False` على بارامترات ViT في المرحلة الأولى |

---

## 7. ⚖️ جدول مقارنة

| المعيار | LLaVA (Linear/MLP Projection) | BLIP-2 (Q-Former) | Flamingo (Perceiver Resampler + Gated Cross-Attn) |
|---|---|---|---|
| **عدد الرموز البصرية لكل صورة** | مرتفع (يساوي عدد الرقع، مثلًا 576) | ثابت ومنخفض (عادة 32) | ثابت ومنخفض (عدد Latents قابل للضبط) |
| **البارامترات القابلة للتدريب في الـ Connector** | قليلة جدًا (MLP بسيط) | متوسطة (شبكة Transformer كاملة بأهداف متعددة) | متوسطة إلى عالية (Resampler + طبقات Gated Cross-Attention) |
| **تعديل معمارية الـ LLM الأصلية** | لا يوجد (حقن في التسلسل فقط) | لا يوجد (حقن في التسلسل فقط) | نعم (إضافة طبقات Cross-Attention جديدة بين طبقات الـ LLM) |
| **الكفاءة مع عدة صور/فيديو** | ضعيفة (التسلسل يطول بسرعة) | جيدة (ضغط ثابت لكل صورة) | ممتازة (مصمَّم خصيصًا لهذا الغرض) |
| **تعقيد التدريب** | الأبسط | متوسط (مراحل تدريب متعددة بأهداف متنوعة) | الأعقد (يتطلب بيانات متعددة الصور/فيديو ضخمة) |
| **سهولة إعادة الإنتاج والتطبيق مفتوح المصدر** | ممتازة (أبسط معماريًا وأكثرها انتشارًا مجتمعيًا) | جيدة | أصعب نسبيًا (الورقة الأصلية مغلقة جزئيًا، إعادة الإنتاج أصعب) |
| **أبرز الأمثلة الحديثة المبنية على هذا النهج** | LLaVA-1.5/1.6, VILA, Idefics | InstructBLIP, MiniGPT-4 (مستوحى) | OpenFlamingo (إعادة إنتاج مفتوحة المصدر) |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] جمّدت مشفّر الرؤية (ViT/CLIP) في مرحلة محاذاة الميزات الأولى قبل أي ضبط دقيق.
- [ ] اتبعت بروتوكول التدريب على مرحلتين: محاذاة أساسية ثم Instruction Tuning، وليس دمجهما من البداية.
- [ ] استخدمت LoRA للـ LLM في مرحلة Instruction Tuning بدلًا من Full Fine-tuning، للحفاظ على القدرات اللغوية العامة.
- [ ] حسبت طول التسلسل الكلي (رموز بصرية + نصية) وتأكدت من توافقه مع حدود الذاكرة والـ Context Window.
- [ ] اخترت فلسفة Connector مناسبة لحالة استخدامي: بساطة LLaVA لصورة واحدة، أو كفاءة Q-Former/Resampler لعدة صور وفيديو.
- [ ] ضبطت معدلات تعلّم مختلفة (Parameter Groups) للـ Connector العشوائي التهيئة مقابل الـ LLM المُدرَّب مسبقًا.
- [ ] اختبرت النموذج بحثًا عن الهلوسة البصرية (وصف تفاصيل غير موجودة فعليًا في الصورة) قبل النشر.
- [ ] تحققت من جودة بيانات Instruction Tuning (التنوع والدقة) بدل التركيز فقط على الكمية.

---

## 9. 🎯 أسئلة مقابلات

**س1: اشرح كيف يستطيع نموذج لغوي، مصمَّم أصلًا للنص فقط، أن "يرى" صورة دون تعديل معماريته الأساسية؟**

> في نهج LLaVA/BLIP-2، تُحوَّل الصورة أولًا إلى تسلسل من التمثيلات عبر مشفّر رؤية (ViT)، ثم تمر هذه التمثيلات عبر شبكة وسيطة صغيرة (Connector) تُسقطها إلى نفس البُعد الذي يتوقعه جدول Embedding النصي للـ LLM. الناتج — "رموز بصرية" — يُدمَج مباشرة مع رموز النص في بداية تسلسل المدخلات. من منظور الـ LLM، هذه الرموز البصرية لا تختلف شكليًا عن أي رمز نصي آخر؛ فآلية Self-Attention تعالجها بنفس الطريقة تمامًا. "الرؤية" بالكامل تحدث في مرحلة التحويل قبل الدخول للـ LLM، وليس في أي تعديل لبنية الـ LLM نفسها.

**س2: ما الفرق الجوهري بين نهج LLaVA ونهج Flamingo في دمج المعلومات البصرية؟**

> LLaVA يحقن الرموز البصرية **داخل تسلسل المدخلات نفسه**، فتُعالَج عبر نفس طبقات Self-Attention التي تعالج النص — هذا يُطيل التسلسل لكنه بسيط معماريًا ولا يتطلب أي تعديل في بنية الـ LLM. Flamingo، في المقابل، يُدخل **طبقات Cross-Attention جديدة بالكامل** تتخلل طبقات الـ LLM الأصلية المُجمَّدة، بحيث يبقى تسلسل النص قصيرًا، والمعلومات البصرية "تتسرب" إليه عبر آلية انتباه منفصلة مزودة بمعامل بوابة (Gate) يبدأ من الصفر لضمان عدم إفساد القدرات اللغوية المُدرَّبة مسبقًا في بداية التدريب.

**س3: لماذا يستخدم BLIP-2 عددًا ثابتًا من الاستعلامات (32 مثلًا) بدلًا من تمرير كل رقع الصورة مباشرة كما في LLaVA؟**

> لضغط المعلومات البصرية إلى عدد ثابت وصغير من الرموز بغض النظر عن حجم أو دقة الصورة الأصلية، مما يحلّ مشكلة تضخم طول تسلسل المدخلات التي تظهر في LLaVA (حيث عدد الرموز البصرية يساوي عدد رقع ViT، وقد يصل لمئات الرموز لكل صورة). هذا يصبح حاسمًا عند التعامل مع عدة صور في محادثة واحدة أو فيديو كامل (تسلسل فريمات)، حيث تضخم التسلسل بدون ضغط يجعل الحوسبة غير عملية بسبب التعقيد التربيعي لـ Self-Attention.

**س4: ما أهمية تقسيم تدريب VLM إلى مرحلتين (محاذاة الميزات ثم Instruction Tuning) بدلًا من تدريب كل شيء دفعة واحدة؟**

> لأن الـ Connector عشوائي التهيئة تمامًا في بداية التدريب، فإن دمج تعلّم "الترجمة الأساسية" بين فضاءي الرؤية واللغة مع تعلّم "استدلال معقد متعدد الأدوار" في آن واحد يُنتج إشارة تدريب غير مستقرة — الـ LLM يحاول تعلّم الاستدلال بناءً على معلومات بصرية عشوائية الجودة في البداية. المرحلة الأولى (محاذاة بسيطة على تعليقات قصيرة، مع تجميد كل من ViT والـ LLM) تُعلِّم الـ Connector فقط "الترجمة الأساسية" أولًا. بعدها، في المرحلة الثانية، يكون الـ Connector قادرًا على إنتاج تمثيلات بصرية ذات معنى كافٍ لتمكين تعلّم استدلال ومحادثة أكثر تعقيدًا.

**س5: لماذا يُفضَّل استخدام LoRA بدلًا من Full Fine-tuning عند تدريب الـ LLM في مرحلة Visual Instruction Tuning؟**

> لأن الـ LLM يحمل بالفعل قدرات لغوية هائلة اكتسبها من تدريب مسبق على كميات بيانات نصية ضخمة جدًا، وبيانات Instruction Tuning البصرية عادة أصغر حجمًا بكثير نسبيًا. Full Fine-tuning على بيانات محدودة نسبيًا يخاطر بـ"نسيان كارثي" (Catastrophic Forgetting) لقدرات لغوية عامة قيّمة. LoRA (كما رأينا في الفصل 34) يُدخل تحديثات منخفضة الرتبة محدودة التأثير، مما يسمح للنموذج بالتكيّف لفهم السياق البصري الجديد مع الحفاظ على معظم الأوزان الأصلية (وبالتالي القدرات الأصلية) سليمة تمامًا، إضافة إلى توفير كبير في تكلفة التدريب والذاكرة.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المشروع**: وسّع نموذج `MiniLLaVA` الذي بنيناه ليدعم **الإجابة على الأسئلة البصرية (Visual Question Answering - VQA)** بدلًا من التوصيف فقط:

```python
class VQADataset(Dataset):
    """
    بدل تعليق ثابت، كل مثال يحتوي: صورة + سؤال + إجابة.
    مثال: (صورة فستان، "ما لون هذه القطعة؟", "لا يمكن تحديد اللون من صورة رمادية")
    أو أسئلة بسيطة مبنية على الفئة: "ما نوع هذه القطعة؟" -> اسم الفئة.
    """
    def __getitem__(self, idx):
        # صمّم تنسيق تسلسل يجمع: [صورة] + [رموز السؤال] + [رموز الإجابة]
        # تلميح: استخدم فاصلًا خاصًا بين السؤال والإجابة، واحسب الخسارة
        # فقط على جزء الإجابة (أخفِ Loss عن رموز السؤال بـ ignore_index)
        ...
```

درّب النموذج الموسَّع، واختبر: هل يستطيع النموذج فعليًا تمييز أسئلة مختلفة عن نفس الصورة والإجابة بدقة بناءً على السؤال المطروح تحديدًا؟

**تحدٍّ إضافي للمتقدمين**: نفّذ نسخة مبسطة جدًا من **Q-Former** (بدلًا من الـ Connector الخطي البسيط) تحتوي 8 Learnable Queries تتفاعل مع تمثيلات ViT عبر طبقة Cross-Attention واحدة، وقارن: هل ضغط 49 رقعة (لصورة Fashion-MNIST مُقسَّمة برقعة 4×4) إلى 8 رموز فقط يُقلّل الأداء بشكل ملحوظ مقارنة بتمرير كل الـ 49 رقعة مباشرة؟ هذه التجربة الصغيرة تعطيك حدسًا مباشرًا حول المقايضة الحقيقية التي واجهها مصممو BLIP-2.

---

## 11. 🔗 الجسر إلى الفصل التالي

لقد بنينا الآن نموذجًا يستطيع "رؤية" صورة واحدة والتحدث عنها بذكاء — خطوة هائلة. لكن توقف وتأمل: العالم الحقيقي ليس صورًا ثابتة فقط. فكّر في مساعد صوتي يفهم ما تقوله له مباشرة بصوتك، أو نظام يحوّل محاضرة صوتية كاملة إلى ملخص نصي دقيق، أو حتى الاتجاه المعاكس: نموذج يستطيع أن "يتحدث" بصوت طبيعي بدلًا من كتابة النص فقط.

الصوت مختلف جذريًا عن الصورة من الناحية الهندسية: هو **إشارة مستمرة عبر الزمن (Continuous Time-Series Signal)**، تُقاس عادة بمعدل 16000 أو حتى 44100 عينة في الثانية الواحدة — كمية بيانات خام هائلة لثانية واحدة من الكلام. كيف نحوّل هذه الموجة الصوتية المستمرة إلى شيء يشبه "الرموز" التي يفهمها Transformer، تمامًا كما حوّلنا الصورة إلى رقع والنص إلى كلمات؟

هذا بالضبط ما نكتشفه في الفصل القادم عبر معماريات مثل **Whisper** من OpenAI (للتعرف على الكلام)، ونماذج **Text-to-Speech** الحديثة المبنية على مبادئ Transformer، وصولًا إلى سؤال أعمق: كيف تُبنى أنظمة **Speech-to-Speech** تتفاعل صوتيًا في الوقت الفعلي دون المرور حتى عبر نص وسيط؟

🎬 في الفصل القادم، ننتقل من عالم الرؤية إلى عالم الصوت — لنكتشف كيف "يسمع" ويتحدث نموذجنا الذي بنيناه بصبر طوال هذا الكتاب.

---

## 12. 📚 مراجع للتعمّق

- **Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). "Visual Instruction Tuning."** (LLaVA) *NeurIPS 2023*. — الورقة الأصلية لـ LLaVA، تشرح بالتفصيل بروتوكول التدريب على مرحلتين وكيفية توليد بيانات Instruction Tuning البصرية باستخدام GPT-4.
- **Li, J., Li, D., Savarese, S., & Hoi, S. (2023). "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models."** *ICML 2023*. — تفاصيل معمارية Q-Former الكاملة ومراحل تدريبها المتعددة الأهداف.
- **Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). "Flamingo: a Visual Language Model for Few-Shot Learning."** *NeurIPS 2022*. — الورقة الأصلية من DeepMind، تشرح Perceiver Resampler وGated Cross-Attention بالتفصيل الرياضي الكامل.
- **مصدر إضافي عملي**: مستودع `LLaVA` الرسمي على GitHub (haotian-liu/LLaVA) — يحتوي كود التدريب الكامل، سكربتات تحضير البيانات، وأوزانًا مُدرَّبة مسبقًا جاهزة للتجربة والضبط الدقيق المباشر.

=========================================================================================================================================================

---

- **تجربة Python:** [`chapter_41.py`](../../../book_code/examples/chapters/chapter_41.py)
- **دفتر تفاعلي:** [`chapter_41.ipynb`](../../../book_code/notebooks/chapters/chapter_41.ipynb)
