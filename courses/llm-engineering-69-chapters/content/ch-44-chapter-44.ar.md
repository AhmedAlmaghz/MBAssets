# <span class="chapter-number">44 / 69</span> الفصل 44: النماذج متعددة الوسائط الموحّدة (Unified Multimodal Models) {#chapter-44 .chapter-title}

![خريطة الفصل 44: الفصل 44: النماذج متعددة الوسائط الموحّدة (Unified Multimodal Models)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-44.svg){.mind-map}

![مخطط مفاهيم الفصل 44: الفصل 44: النماذج متعددة الوسائط الموحّدة (Unified Multimodal Models)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-44.svg){.concept-diagram}

![دمج التمثيلات متعددة الوسائط](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/multimodal.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

توقف لحظة وتأمل ما تعلمته في الفصول الخمسة الماضية. في الفصل 39 تعلّمت كيف يرى الترانسفورمر الصورة كسلسلة من الرقع (ViT). في الفصل 40 تعلّمت كيف يُحاذي CLIP فضاء الصور مع فضاء النصوص عبر Contrastive Learning. في الفصل 41 رأيت كيف تُحوَّل الصورة إلى "رموز بصرية" تُغذّى في نموذج لغوي عبر Connector (LLaVA، BLIP-2، Flamingo). في الفصل 42 حوّلنا الصوت إلى طيف Mel ثم إلى نص عبر Whisper، والعكس عبر TTS. وفي الفصل 43 تعلّمنا كيف يولّد الانتشار صورًا من الضجيج.

لكن إن أمعنت النظر، ستلاحظ شيئًا مزعجًا: **كل هذه الأنظمة مبنية من قطع منفصلة مُلصَقة ببعضها**. مساعد صوتي نموذجي من الفصل 42 هو في الحقيقة ثلاثة نماذج مستقلة تمامًا: Whisper يسمع، LLM يفكر، TTS يتكلم. وLLaVA هو نموذجان مستقلان (ViT وLLM) ملتصقان بطبقة MLP صغيرة. فضلاً عن أن أيًا من هذه الأنظمة **لا يستطيع توليد صورة أو صوت**؛ هي تفهم المدخلات متعددة الوسائط لكنها تُخرج نصًا فقط.

فماذا لو سألتك شركة توظّفك: **"صمّم لي نظامًا كـ GPT-4o، قادرًا على سماع صوتك، ورؤية الفيديو من كاميرتك، والرد بصوت طبيعي خلال 300 مللي ثانية، بذكاء عاطفي يلتقط نبرة صوتك؟"** هل ستجيب: "سأضع Whisper ثم GPT-4 ثم TTS متسلسلين"؟ ستكتشف فورًا أن هذا الحل بطيء (كل مرحلة تنتظر اكتمال سابقتها)، ويفقد معلومات حيوية (نبرة الصوت، التنهدات، الضحك تختفي بمجرد تحويلها إلى نص)، ولا يملك "فهمًا" مشتركًا موحدًا — بل مجرد تمرير رسائل بين عمال لا يتكلمون نفس اللغة الداخلية.

هذا بالضبط هو السؤال الذي يجيب عنه هذا الفصل: **كيف تُصمَّم معمارية واحدة حقيقية تتعامل مع النص والصورة والصوت والفيديو كـ"لغة واحدة"، فهمًا وتوليدًا، في نفس الشبكة العصبية؟** هذا هو جوهر GPT-4o وGemini وChameleon وTransfusion — ونهاية رحلتنا في الجزء الثامن من هذا الكتاب.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

تخيّل أنك تتعلّم لغة أجنبية جديدة بطريقتين مختلفتين.

**الطريقة الأولى (Cascade):** تتعلّم الإنجليزية، ثم كلما أردت أن تفكر بالفرنسية تستدعي مترجمًا يحوّل أفكارك إلى إنجليزية، ثم تفكّر بالإنجليزية، ثم تستدعي مترجمًا آخر ليحوّل ردّك إلى فرنسية مرة أخرى. هذا بطيء، ويفقد الفروق الدقيقة (النكتة التي لا تُترجم، النبرة الساخرة)، وكل مترجم قد يرتكب خطأً يتضخّم مع كل تحويل. هذه بالضبط بنية المساعد الصوتي في الفصل 42: صوت → نص (ASR) → تفكير (LLM) → نص → صوت (TTS).

**الطريقة الثانية (Unified/Early Fusion):** تتعلّم الفرنسية والإنجليزية **في نفس الدماغ، بنفس الشبكة العصبية**، بحيث تستطيع التفكير مباشرة في أي من اللغتين دون مرور عبر وسيط. حين تسمع نكتة بالفرنسية، تفهمها وتضحك عليها مباشرة — لا تحتاج ترجمتها أولًا. هذا هو جوهر التوحيد متعدد الوسائط: **بدلاً من تعلّم "النص" و"الصورة" و"الصوت" كأنظمة منفصلة ثم إلصاقها، نُعلّم شبكة واحدة أن تفكّر بلغة مشتركة تحتوي كل هذه الوسائط كـ"كلمات" في نفس القاموس.**

والسؤال الحتمي: كيف تجعل الصورة "كلمة"؟ الصورة مصفوفة بكسلات مستمرة (قيم عشرية)، بينما الكلمة رمز منفصل من قاموس محدود. الحل الذي توصّل إليه الباحثون: **علّم الشبكة "قاموسًا بصريًا"** — مجموعة محدودة من "الأنماط البصرية النموذجية" (مثلاً 8192 نمطًا)، ثم مثّل أي صورة كسلسلة من الإشارات إلى هذه الأنماط. هذا بالضبط ما يفعله VQ-VAE/VQGAN: يحوّل رقعة من الصورة إلى أقرب "كلمة بصرية" في قاموس متعلَّم. وبمجرد أن أصبحت الصورة سلسلة أرقام صحيحة (Discrete Tokens) تمامًا كالنص، يمكن لنفس الترانسفورمر الذي يتنبأ بالكلمة التالية أن يتنبأ بـ"رمز الصورة التالي" بنفس الآلية تمامًا.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ. الترميز المنفصل الموحّد (Unified Discrete Tokenization)

الخطوة الحاسمة في أي نموذج Early Fusion هي الحصول على قاموس واحد $\mathcal{V} = \mathcal{V}_{text}\cup\mathcal{V}_{image}\cup\mathcal{V}_{audio}$، بحيث:


> **$ID_{image}(i) = i + |\mathcal{V}_{text}|, ID_{audio}(j) = j + |\mathcal{V}_{text}| + |\mathcal{V}_{image}|$**


لتحويل صورة إلى رموز منفصلة، نستخدم **Vector Quantization (VQ)**. المشفّر $E_{\phi}$ يحوّل الصورة إلى خريطة ميزات مستمرة $z\in\mathbb{R}^{H^{′} \times W^{′} \times D}$، ثم لكل متجه في هذه الخريطة نجد أقرب "كلمة" في قاموس متعلَّم ${e_{1}, ..., e_{K}}\subset\mathbb{R}^{D}$:


> **q(z) = eₖ, k = \argminⱼ‖z − eⱼ‖₂**


ولأن عملية \argmin غير قابلة للاشتقاق، يُستخدم **مُقدِّر المرور المباشر (Straight-Through Estimator)**:


> **$z_{q} = z + sg[q(z) - z]$**


حيث sg[ · ] تعني "أوقف التدرّج" (stop-gradient) — في التمرير الأمامي نستخدم القيمة المُكمّمة q(z)، لكن في التمرير الخلفي يمرّ التدرّج كأن $z_{q} = z$ تمامًا (كأن عملية التكميم شفافة). دالة الخسارة الكلية لـ VQ-VAE:


> **$\mathcal{L}_{VQVAE} = \parallel x - D(z_{q})\parallel_{⏟(}^{2}$خسارة إعادة البناء$_{)} + \parallel sg[z] - e_{k}\parallel_{⏟(}^{2}$خسارة القاموس$_{)} + \beta\parallel z - sg[e_{k}]\parallel_{⏟(}^{2}$خسارة الالتزام₎**


الحد الأول يدرّب المشفّر/المفكّك على إعادة بناء الصورة. الحد الثاني يحرّك "كلمات" القاموس نحو المتجهات التي تُستخدم فعلًا. الحد الثالث (Commitment Loss، بمعامل $\beta\approx 0.25$) يمنع المشفّر من "الهروب" بعيدًا عن القاموس.

بمجرد تدريب VQ-VAE، أصبحت أي صورة قابلة للتمثيل كمصفوفة من الأعداد الصحيحة (مؤشرات القاموس) — تمامًا كجملة نصية بعد Tokenization.

#### ب. من الترميز الموحّد إلى نموذج واحد

بعد أن أصبح كل شيء رموزًا منفصلة، تُبنى تسلسلات **متداخلة (Interleaved)** تمزج النص والصورة في وثيقة واحدة، مثلًا:

```
[BOS] "صورة قطة أسود" [IMG_START] <رمز 1> <رمز 2> ... <رمز 256> [IMG_END] [EOS]
```

ويُدرَّب ترانسفورمر Decoder-Only **واحد** على هذه التسلسلات بنفس هدف التدريب الذي نعرفه منذ الفصول الأولى من هذا الكتاب: **التنبؤ بالرمز التالي (Next-Token Prediction)**، بغض النظر عن كون هذا الرمز كلمة أو جزءًا من صورة:


> **$\mathcal{L} = - \sum_{t=1}^{\mathsf{T}}logp_{\theta}(x_{t}\mid x_{<t})$**


هذا هو بالضبط نهج **Chameleon** من Meta (2024): معمارية "Early-Fusion Token-Based" تعامل الصورة والنص كتدفّق رموز واحد منذ اللحظة الأولى للتدريب المسبق، وليس كإضافة لاحقة فوق LLM جاهز. والنتيجة: نموذج واحد يمكنه توليد نص متبوعًا بصورة متبوعة بنص، في محادثة واحدة متماسكة — تمامًا كما يفعل الدماغ البشري حين "يتخيّل صورة" أثناء الحديث.

#### ج. المشكلة: VQ يُفقِد التفاصيل الدقيقة

لكن هنا تكمن مشكلة جوهرية: تحويل صورة مستمرة عالية الدقة إلى 256 "كلمة بصرية" خشنة يفقد تفاصيل كثيرة (بالضبط كضغط JPEG بجودة منخفضة). هل نضحّي بجودة الصور مقابل بساطة "كل شيء رموز"؟

هنا يأتي الحل الهجين الذي تبنّته أبحاث حديثة مثل **Transfusion** (Meta، 2024): **لماذا لا نُبقي النص رموزًا منفصلة (حيث التكميم طبيعي تمامًا — الكلمات أصلًا منفصلة) بينما نُبقي الصورة في فضائها المستمر ونستخدم خسارة الانتشار (Diffusion Loss) بدلاً من VQ؟**

في Transfusion، يحتوي التسلسل الواحد على نوعين من "الكتل": كتل نصية تُعامَل بخسارة Cross-Entropy المعتادة، وكتل صورة (رقع مستمرة من VAE خفيف الوزن وليس VQ) تُعامَل بخسارة الانتشار من الفصل 43:


> **ℒ₍Transfusion₎ = ∑₍t∈نص₎ − logp₍θ₎(x₍t₎∣x₍<t₎)₍⏟₎₍Next-Token Prediction₎ + λ · ∑₍t∈صورة₎𝔼₍ϵ, τ₎[‖ϵ − ϵ₍θ₎(x₍t₎⁽τ⁾, τ, x₍<t₎)‖²]₍⏟₎₍Diffusion Denoising Loss₎**


والأهم: **قناع الانتباه (Attention Mask) يتغيّر حسب نوع الكتلة**. بين الكتل المختلفة (نص قبل صورة، صورة قبل نص) يبقى الانتباه **سببيًا (Causal)** كالمعتاد — كل رمز يرى فقط ما قبله. لكن **داخل كتلة الصورة الواحدة**، تتبادل رقع الصورة الانتباه **ثنائي الاتجاه (Bidirectional)** فيما بينها (كما في ViT العادي)، لأن رقع صورة واحدة ليست متسلسلة زمنيًا بطبيعتها — رقعة الزاوية اليمنى العليا لا "تسبق" منطقيًا رقعة الوسط.

```python
# توضيح مفاهيمي (غير مخصص للتشغيل المباشر) لقناع الانتباه الهجين في Transfusion
def build_hybrid_attention_mask(block_types: list[str], block_lengths: list[int]) -> torch.Tensor:
    """
    block_types: قائمة من "text" أو "image" لكل كتلة في التسلسل
    block_lengths: طول كل كتلة بالرموز/الرقع
    يُرجع قناع انتباه (T, T): سببي بين الكتل، ثنائي الاتجاه داخل كتل الصور
    """
    total_len = sum(block_lengths)
    mask = torch.tril(torch.ones(total_len, total_len))  # سببي كخط أساس

    offset = 0
    for block_type, length in zip(block_types, block_lengths):
        if block_type == "image":
            # افتح الانتباه الثنائي الاتجاه بين رقع نفس كتلة الصورة فقط
            mask[offset:offset+length, offset:offset+length] = 1
        offset += length
    return mask
```

هذا الهجين يحقق أفضل ما في العالمين: جودة بصرية عالية (لأن الصورة لا تُكمَّم بخشونة)، مع الحفاظ على بساطة وفعالية التنبؤ بالرمز التالي للنص، كل ذلك **بمجموعة أوزان واحدة وشبكة انتباه واحدة**.

### 🔴 الطبقة الثالثة: التعمّق (قابل للتخطي)

**كيف يتعامل Gemini وGPT-4o فعليًا؟** التفاصيل الدقيقة غير منشورة علنًا (أسرار تجارية)، لكن التقارير التقنية تشير إلى مبادئ مشتركة:

- **Gemini** (تقرير Google التقني، 2023): تم تدريبه "أصليًا متعدد الوسائط" (Natively Multimodal) منذ البداية على بيانات متداخلة من نص وصورة وصوت وفيديو وكود، وليس عبر دمج نماذج مُدرَّبة مسبقًا بشكل منفصل. هذا يعني أن طبقات الانتباه السفلى تتعلّم ميزات مشتركة عبر الوسائط منذ الحجر الأول للتدريب، لا في مرحلة Fine-Tuning لاحقة.

- **GPT-4o** ("o" = omni): بحسب إعلانات OpenAI، هو نموذج واحد End-to-End عبر النص والرؤية والصوت، مُدرَّب لتوليد أي تركيبة منها. هذا يفسّر زمن استجابته الصوتي المنخفض جدًا (حوالي 320 مللي ثانية، مقارب لزمن استجابة الإنسان) — فهو لا يمرّ بثلاث مراحل متسلسلة $(ASR\to LLM\to TTS)$ بل يعالج الصوت مباشرة ويولّد صوتًا مباشرة، مما يحافظ أيضًا على نبرة الصوت والعاطفة والضحك والتنهدات التي كانت ستُفقَد لو حُوِّل الصوت إلى نص أولًا.

- **التحدي الهندسي الأكبر** في كل هذه الأنظمة ليس فقط "كيف نوحّد الترميز؟" بل **"كيف نوازن بيانات التدريب بين الوسائط؟"**. بيانات النص على الإنترنت أكبر بمراتب من بيانات الصوت المزدوجة باللغة (نص+صوت متزامن عالي الجودة)، وأكبر أيضًا من بيانات الفيديو الموصوفة. حل هذه المشكلة (Data Mixing Ratios، Curriculum عبر الوسائط) هو من أكثر "أسرار" بناء هذه النماذج قيمة، وغالبًا ما يُحسم تجريبيًا (Scaling Laws متعددة الوسائط) أكثر من كونه قرارًا نظريًا بحتًا.

- **CM3Leon** (Meta) طبّق فكرة مشابهة لـ Chameleon لكنه أضاف **الاسترجاع المعزَّز (Retrieval-Augmented)**: قبل التوليد، يسترجع النموذج أمثلة نص-صورة ذات صلة من قاعدة بيانات ضخمة ليُحسّن جودة وواقعية الصور المولَّدة — مزيج مثير بين RAG (فصل 32) والتوحيد متعدد الوسائط.

## 4. مثال محلول End-to-End: MiniUnified

لنبنِ الآن نسخة مصغّرة لكنها حقيقية وقابلة للتشغيل من فكرة Chameleon: **ترانسفورمر واحد بأوزان واحدة** يتعلّم **الاتجاهين معًا**: تحويل وصف نصي ("digit seven") إلى صورة رقم مكتوب بخط اليد، **و** تحويل صورة إلى وصفها النصي — بنفس الشبكة بالضبط، فقط عبر رموز توجيه مختلفة في بداية التسلسل.

```python
"""
MiniUnified: نموذج موحّد مصغّر يتعامل مع النص والصورة كرموز في قاموس واحد.
مستوحى من فلسفة Chameleon (Meta, 2024): Early-Fusion Token-Based Architecture.
"""

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)
random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"الجهاز المستخدم: {device}")

# ============================================================
# الجزء 1: VQ-VAE — تحويل الصور إلى "كلمات بصرية" منفصلة
# ============================================================

class VectorQuantizer(nn.Module):
    """طبقة التكميم المتجهي: تحوّل متجهات مستمرة إلى أقرب 'كلمة' في قاموس متعلَّم."""

    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z: torch.Tensor):
        # z: (B, C, H, W) -> (B, H, W, C) لتسهيل البحث عن أقرب جار لكل موضع مكاني
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.embedding_dim)

        # المسافة الإقليدية بين كل متجه وكل "كلمة" في القاموس
        distances = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(1)
        )
        encoding_indices = torch.argmin(distances, dim=1)
        quantized = self.codebook(encoding_indices).view(z.shape)

        # خسارتا القاموس والالتزام (انظر الاشتقاق في القسم 🟡 أعلاه)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commitment_loss = F.mse_loss(quantized.detach(), z)
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        # مُقدِّر المرور المباشر (Straight-Through Estimator)
        quantized_st = z + (quantized - z).detach()
        quantized_st = quantized_st.permute(0, 3, 1, 2).contiguous()

        encoding_indices = encoding_indices.view(z.shape[0], z.shape[1], z.shape[2])
        return quantized_st, vq_loss, encoding_indices


class VQVAE(nn.Module):
    """VQ-VAE مصغّر: يحوّل صورة MNIST (28x28) إلى خريطة 7x7 من الرموز المنفصلة."""

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64,
                 embedding_dim: int = 64, num_embeddings: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 4, stride=2, padding=1),   # 28 -> 14
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),    # 14 -> 7
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, embedding_dim, 3, stride=1, padding=1),  # يبقى 7x7
        )
        self.vq = VectorQuantizer(num_embeddings, embedding_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embedding_dim, hidden_dim, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),  # 7 -> 14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_dim, in_channels, 4, stride=2, padding=1),  # 14 -> 28
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        quantized, vq_loss, indices = self.vq(z)
        x_recon = self.decoder(quantized)
        return x_recon, vq_loss, indices

    @torch.no_grad()
    def encode_to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """يحوّل صورة إلى خريطة رموز (B, 7, 7) من مؤشرات القاموس."""
        z = self.encoder(x)
        _, _, indices = self.vq(z)
        return indices

    @torch.no_grad()
    def decode_from_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """يعيد بناء صورة من خريطة رموز (B, 7, 7)."""
        quantized = self.vq.codebook(indices)          # (B, 7, 7, C)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        return self.decoder(quantized)


def train_vqvae(epochs: int = 8) -> VQVAE:
    """يدرّب VQ-VAE على MNIST حتى يتقن ضغط الصور إلى 49 رمزًا منفصلًا."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=2)

    model = VQVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    for epoch in range(epochs):
        total_recon, total_vq = 0.0, 0.0
        for x, _ in loader:
            x = x.to(device)
            x_recon, vq_loss, _ = model(x)
            recon_loss = F.mse_loss(x_recon, x)
            loss = recon_loss + vq_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_recon += recon_loss.item()
            total_vq += vq_loss.item()

        n = len(loader)
        print(f"[VQ-VAE] حقبة {epoch+1}/{epochs} | إعادة بناء: {total_recon/n:.4f} | VQ: {total_vq/n:.4f}")

    return model


# ============================================================
# الجزء 2: القاموس الموحّد (نص + صورة في مساحة رموز واحدة)
# ============================================================

TEXT_TOKENS = [
    "<PAD>", "<BOS>", "<EOS>", "<SEP>", "<DIGIT>", "<IMG>",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
]
TEXT_VOCAB_SIZE = len(TEXT_TOKENS)          # = 16
TOKEN2ID = {t: i for i, t in enumerate(TEXT_TOKENS)}
ID2TOKEN = {i: t for i, t in enumerate(TEXT_TOKENS)}

PAD_ID, BOS_ID, EOS_ID, SEP_ID = TOKEN2ID["<PAD>"], TOKEN2ID["<BOS>"], TOKEN2ID["<EOS>"], TOKEN2ID["<SEP>"]
DIGIT_MARK_ID, IMG_MARK_ID = TOKEN2ID["<DIGIT>"], TOKEN2ID["<IMG>"]

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

NUM_IMAGE_CODES = 256         # حجم قاموس VQ-VAE (نفس num_embeddings أعلاه)
IMAGE_TOKEN_OFFSET = TEXT_VOCAB_SIZE          # الرموز البصرية تبدأ بعد مفردات النص
TOTAL_VOCAB_SIZE = TEXT_VOCAB_SIZE + NUM_IMAGE_CODES  # = 272

NUM_IMAGE_TOKENS = 7 * 7      # = 49 رمزًا لكل صورة (خريطة VQ-VAE)
# أطول تسلسل: [BOS] <IMG> 49 رمز [SEP] <DIGIT> word [EOS] = 55 رمزًا
MAX_SEQ_LEN = 1 + 1 + NUM_IMAGE_TOKENS + 1 + 1 + 1 + 1

print(f"حجم القاموس الموحّد: {TOTAL_VOCAB_SIZE} (نص: {TEXT_VOCAB_SIZE} + صورة: {NUM_IMAGE_CODES})")


# ============================================================
# الجزء 3: بناء بيانات ثنائية الاتجاه (نص↔صورة) من نفس العينة
# ============================================================

class UnifiedMultimodalDataset(Dataset):
    """
    لكل صورة MNIST، نبني تسلسلين تدريبيين مختلفي الاتجاه:
      1) نص -> صورة:  [BOS] <DIGIT> word <SEP> [49 رمز صورة] [EOS]
      2) صورة -> نص:  [BOS] <IMG> [49 رمز صورة] <SEP> <DIGIT> word [EOS]
    هذا يُعلّم نموذجًا واحدًا كلا الاتجاهين بنفس الأوزان — جوهر "التوحيد".
    """

    def __init__(self, mnist_dataset, vqvae: VQVAE, max_samples: int | None = None):
        self.sequences: list[torch.Tensor] = []
        vqvae.eval()
        loader = DataLoader(mnist_dataset, batch_size=512, shuffle=False)

        count = 0
        for images, labels in loader:
            images = images.to(device)
            token_maps = vqvae.encode_to_tokens(images)                 # (B, 7, 7)
            token_maps = token_maps.view(token_maps.size(0), -1)        # (B, 49)
            token_maps = (token_maps + IMAGE_TOKEN_OFFSET).cpu()

            for img_tokens, label in zip(token_maps, labels):
                word_id = TOKEN2ID[DIGIT_WORDS[label.item()]]
                img_list = img_tokens.tolist()

                seq_text_to_image = [BOS_ID, DIGIT_MARK_ID, word_id, SEP_ID] + img_list + [EOS_ID]
                seq_image_to_text = [BOS_ID, IMG_MARK_ID] + img_list + [SEP_ID, DIGIT_MARK_ID, word_id, EOS_ID]

                self.sequences.append(torch.tensor(seq_text_to_image, dtype=torch.long))
                self.sequences.append(torch.tensor(seq_image_to_text, dtype=torch.long))

                count += 1
                if max_samples and count >= max_samples:
                    return

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


def collate_fn(batch: list[torch.Tensor]) -> torch.Tensor:
    """حشو كل التسلسلات إلى MAX_SEQ_LEN برمز <PAD>."""
    padded = torch.full((len(batch), MAX_SEQ_LEN), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded


# ============================================================
# الجزء 4: الترانسفورمر الموحّد (Decoder-Only) — قلب النظام
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # كل منها: (B, n_heads, T, head_dim)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(attn_mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class UnifiedMultimodalTransformer(nn.Module):
    """
    ترانسفورمر واحد يتعامل مع كل الرموز (نص أو صورة) بنفس الطريقة بالضبط —
    هذا هو جوهر معمارية Early-Fusion (مستوحاة من Chameleon).
    """

    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 6, d_ff: int = 1024, max_seq_len: int = MAX_SEQ_LEN,
                 dropout: float = 0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)

        mask = self.causal_mask[:, :, :T, :T]
        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        return self.head(x)


def train_unified_model(model: UnifiedMultimodalTransformer, dataloader: DataLoader,
                         epochs: int = 15, lr: float = 3e-4) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            inputs, targets = batch[:, :-1], batch[:, 1:]

            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        print(f"[موحّد] حقبة {epoch+1}/{epochs} | الخسارة: {total_loss/len(dataloader):.4f}")


# ============================================================
# الجزء 5: التوليد ثنائي الاتجاه — نفس النموذج، مهمتان مختلفتان
# ============================================================

@torch.no_grad()
def generate_image_from_digit(model: UnifiedMultimodalTransformer, vqvae: VQVAE,
                               digit_word: str) -> torch.Tensor:
    """التوليد النصي -> البصري: 'اكتب لي الرقم سبعة' فتولّد الشبكة صورة."""
    model.eval()
    word_id = TOKEN2ID[digit_word]
    seq = torch.tensor([[BOS_ID, DIGIT_MARK_ID, word_id, SEP_ID]], device=device)

    for _ in range(NUM_IMAGE_TOKENS):
        logits = model(seq)[:, -1, :]
        logits[:, :IMAGE_TOKEN_OFFSET] = float("-inf")   # اقصر الاختيار على رموز الصورة فقط
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        seq = torch.cat([seq, next_token], dim=1)

    image_tokens = seq[0, 4:4 + NUM_IMAGE_TOKENS] - IMAGE_TOKEN_OFFSET
    image_tokens = image_tokens.view(1, 7, 7)
    return vqvae.decode_from_tokens(image_tokens)


@torch.no_grad()
def generate_caption_from_image(model: UnifiedMultimodalTransformer, vqvae: VQVAE,
                                 image: torch.Tensor, max_new_tokens: int = 3) -> str:
    """التوليد البصري -> النصي: صورة رقم مكتوب بخط اليد فيصفها النموذج نصًا."""
    model.eval()
    image = image.to(device).unsqueeze(0)
    img_tokens = vqvae.encode_to_tokens(image).view(1, -1) + IMAGE_TOKEN_OFFSET

    seq = torch.cat([
        torch.tensor([[BOS_ID, IMG_MARK_ID]], device=device),
        img_tokens,
        torch.tensor([[SEP_ID]], device=device),
    ], dim=1)

    generated_ids = []
    for _ in range(max_new_tokens):
        logits = model(seq)[:, -1, :]
        logits[:, IMAGE_TOKEN_OFFSET:] = float("-inf")  # اقصر الاختيار على مفردات النص فقط
        next_id = torch.argmax(logits, dim=-1, keepdim=True)
        seq = torch.cat([seq, next_id], dim=1)
        if next_id.item() == EOS_ID:
            break
        generated_ids.append(next_id.item())

    words = [ID2TOKEN[t] for t in generated_ids if t != DIGIT_MARK_ID]
    return " ".join(words)


# ============================================================
# الجزء 6: تشغيل خط الأنابيب الكامل
# ============================================================

if __name__ == "__main__":
    print("\n===== المرحلة 1: تدريب VQ-VAE =====")
    vqvae = train_vqvae(epochs=8)
    for p in vqvae.parameters():
        p.requires_grad_(False)   # نُجمّد VQ-VAE بعد تدريبه — مثل تجميد مُرمِّز الصور في LLaVA

    print("\n===== المرحلة 2: بناء بيانات التدريب الموحّدة =====")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    unified_dataset = UnifiedMultimodalDataset(mnist_train, vqvae, max_samples=6000)
    unified_loader = DataLoader(unified_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)
    print(f"عدد التسلسلات التدريبية (الاتجاهان معًا): {len(unified_dataset)}")

    print("\n===== المرحلة 3: تدريب الترانسفورمر الموحّد =====")
    unified_model = UnifiedMultimodalTransformer(vocab_size=TOTAL_VOCAB_SIZE).to(device)
    train_unified_model(unified_model, unified_loader, epochs=15)

    print("\n===== المرحلة 4: التوليد ثنائي الاتجاه بنفس الأوزان =====")

    # (أ) نص -> صورة
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, word in enumerate(DIGIT_WORDS):
        img = generate_image_from_digit(unified_model, vqvae, word)
        img = (img.squeeze().cpu() * 0.5 + 0.5).clamp(0, 1)
        ax = axes[i // 5, i % 5]
        ax.imshow(img, cmap="gray")
        ax.set_title(f"'{word}'")
        ax.axis("off")
    plt.suptitle("توليد صور من وصف نصي (نفس أوزان النموذج)")
    plt.tight_layout()
    plt.savefig("unified_text_to_image.png", dpi=120)
    print("تم حفظ: unified_text_to_image.png")

    # (ب) صورة -> نص
    mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    print("\nأمثلة على التوصيف (صورة -> نص):")
    for i in range(5):
        image, true_label = mnist_test[i]
        caption = generate_caption_from_image(unified_model, vqvae, image)
        print(f"  الرقم الحقيقي: {true_label} | وصف النموذج: '{caption}'")
```

لاحظ جوهر ما حدث هنا: **نفس `unified_model`** استُخدم لتوليد صور من أوصاف نصية (`generate_image_from_digit`) **ولوصف صور بالنص** (`generate_caption_from_image`). لا يوجد نموذجان منفصلان، ولا Connector، ولا مرحلة تسلسلية — رمز `<IMG>` أو `<DIGIT>` في بداية التسلسل هو فقط "إشارة توجيه" تخبر نفس الشبكة أي اتجاه تسلك. هذا بالضبط المبدأ الذي يتوسّع إليه Chameleon وGemini وGPT-4o، لكن بآلاف الأضعاف من الحجم وعبر وسائط أكثر (صوت، فيديو) وقواميس أكبر بكثير.

## 5. 💡 نصائح وحيل عملية

- **ابدأ دائمًا بتجميد مُرمِّز/مُفكِّك VQ-VAE بعد تدريبه.** إذا تركته قابلًا للتدريب أثناء تدريب الترانسفورمر الموحّد، فإن القاموس البصري سيتغيّر باستمرار تحت قدمي النموذج اللغوي (مشكلة "الهدف المتحرك")، تمامًا كما نصحنا بتجميد ViT في LLaVA (فصل 41).
- **حجم القاموس البصري قرار معماري حرج.** قاموس صغير (256 كما هنا) يُفقِد تفاصيل كثيرة؛ قاموس كبير (8192+ كما في VQGAN الحقيقي) يحافظ على جودة أعلى لكنه يزيد طول التسلسل المطلوب لتمثيل صورة واحدة بشكل كبير، مما يُثقل كاهل الترانسفورمر (تذكّر التعقيد $O(N^{2})$ من فصل 39).
- **درّب على الاتجاهين دائمًا، لا على اتجاه واحد فقط.** لو درّبنا فقط على "نص→صورة"، لن يتعلّم النموذج توصيف الصور إطلاقًا رغم أن الأوزان "تقنيًا" تحتوي كل المعرفة اللازمة — التدريب متعدد المهام (Multi-Task) هو ما يُفعِّل التوحيد الحقيقي، وليس مجرد توحيد القاموس.
- **راقب توازن بيانات التدريب بين الوسائط.** في نماذج الإنتاج، إن كانت عينات "صورة→نص" أكثر بكثير من "نص→صورة"، سيتفوّق النموذج في مهمة الوصف على مهمة التوليد (ولاحظ بنفسك هذا الأثر إن جرّبت تغيير نسب العينات في التمرين أدناه).
- **لأنظمة الإنتاج الحقيقية، ضَع Rotary Position Embeddings (فصل مبكر) بدلاً من التضمينات المطلقة** عند التوسّع لتسلسلات طويلة تحتوي فيديو كاملًا (آلاف الرموز)، لأن RoPE يتعامل بامتياز أكبر مع الأطوال المتغيرة بين النص القصير والفيديو الطويل.

## 6. ⚠️ أخطاء شائعة ومصائد

1. **الخلط بين "فهم متعدد الوسائط" و"توليد متعدد الوسائط".** LLaVA وBLIP-2 وFlamingo (فصل 41) تفهم الصور (مدخلات) لكنها **لا تولّد** صورًا أو صوتًا (مخرجات نصية فقط). الفخ الشائع في المقابلات هو وصفها بأنها "موحّدة" (Unified) بنفس معنى Chameleon أو GPT-4o — وهذا خطأ مفاهيمي دقيق لكنه مهم.
2. **نسيان أن التكميم المتجهي (VQ) خسارة معلومات دائمة.** أي تفاصيل أدق من دقة الشبكة المكانية لـ VQ-VAE (هنا 7×7 لصورة 28×28، أي عامل ضغط 16x) تختفي تمامًا ولا يمكن استرجاعها — هذا تحديدًا ما يحاول Transfusion تجنّبه بإبقاء الصور مستمرة.
3. **استخدام قناع انتباه سببي بحت (Causal) على كل الرموز بما فيها رموز الصورة الداخلية.** كما شرحنا، هذا يُجبر النموذج على معالجة رقع الصورة بترتيب تعسفي (عادة من اليسار لليمين) رغم أن العلاقات المكانية بين رقعة وأخرى ليست سببية بطبيعتها — هذا يُضعف الأداء البصري مقارنة بقناع هجين يسمح بانتباه ثنائي الاتجاه داخل كتلة الصورة الواحدة (كما في Transfusion).
4. **الظن أن "الدمج المبكر دائمًا أفضل من الدمج المتأخر".** هذا غير صحيح بإطلاق؛ الدمج المبكر (Chameleon) يتطلب إعادة تدريب الشبكة بالكامل من الصفر على بيانات متعددة الوسائط ضخمة (مكلف جدًا)، بينما الدمج عبر Connector (LLaVA) يعيد استخدام نماذج جاهزة ممتازة (CLIP + LLM مُدرَّب مسبقًا) بتكلفة أقل بكثير — القرار استراتيجي يعتمد على الموارد المتاحة، وليس "الأحدث هو الأفضل دائمًا".
5. **تجاهل مشكلة تضخّم طول التسلسل.** صورة واحدة بدقة 512×512 قد تحتاج آلاف الرموز في تمثيل VQ خام، وفيديو من 10 ثوانٍ يحتاج عشرات الآلاف. أنظمة الإنتاج تستخدم تقنيات ضغط إضافية (Token Merging، Resampling كما في Perceiver من فصل 41) لتفادي انفجار تكلفة الانتباه.

## 7. ⚖️ جدول مقارنة: أطياف التوحيد متعدد الوسائط

| المعمارية | مثال | الفهم | التوليد | التدريب | التكلفة | القيود الرئيسية |
|---|---|---|---|---|---|---|
| **Cascade (تسلسل كامل)** | Whisper→LLM→TTS (فصل 42) | ✅ متعدد الوسائط | ✅ لكن بنماذج منفصلة | مستقل لكل مكوّن | 💰 منخفضة (إعادة استخدام جاهز) | فقدان معلومات، زمن استجابة تراكمي، أخطاء متراكمة |
| **Connector Fusion** | LLaVA / BLIP-2 / Flamingo (فصل 41) | ✅ ممتاز (صورة+نص) | ❌ نص فقط | مرحلتان (محاذاة ثم تعليمات) | 💰💰 متوسطة | لا يولّد صورًا/صوتًا، الوسائط "مُسقَطة" على فضاء اللغة فقط |
| **Early Fusion (رموز منفصلة)** | Chameleon | ✅ ممتاز | ✅ كامل (نص وصورة) | من الصفر على بيانات متداخلة ضخمة | 💰💰💰💰 عالية جدًا | فقدان دقة VQ، تسلسلات طويلة |
| **Hybrid (رموز + انتشار)** | Transfusion، GPT-4o (مُرجَّح) | ✅ ممتاز | ✅ كامل بجودة أعلى | من الصفر، هدفان مدمجان | 💰💰💰💰💰 الأعلى | تعقيد هندسي كبير (هدفا تدريب، قناع انتباه هجين) |
| **Natively Multimodal من البداية** | Gemini | ✅ ممتاز | ✅ (حسب الإصدار) | بيانات متعددة الوسائط منذ أول خطوة Pretraining | 💰💰💰💰💰 الأعلى | يتطلب بنية تحتية ضخمة وبيانات نادرة الجودة |

## 8. ✅ Checklist أفضل الممارسات

- [ ] حدّدت بوضوح: هل أحتاج **فهمًا فقط** (عندها Connector Fusion كافٍ وأرخص بكثير) أم **فهمًا وتوليدًا معًا**؟
- [ ] إن اخترت الترميز المنفصل (VQ)، اختبرت جودة إعادة البناء (Reconstruction Quality) بمعزل عن المهمة اللغوية أولًا.
- [ ] جمّدت مُرمِّز/مُفكِّك VQ-VAE (أو أي مُرمِّز وسائط) بعد تدريبه المسبق، قبل بدء تدريب الترانسفورمر الموحّد.
- [ ] درّبت على **كل الاتجاهات المطلوبة** صراحة (نص→صورة، صورة→نص، وربما صورة→صورة، نص→صوت...) وليس اتجاهًا واحدًا فقط.
- [ ] راجعت توازن نسب البيانات بين الوسائط المختلفة في مجموعة التدريب.
- [ ] فكّرت في قناع الانتباه: هل يحتاج التسلسل انتباهًا ثنائي الاتجاه داخل كتل معيّنة (صورة/فيديو) رغم بقائه سببيًا بين الكتل؟
- [ ] قِست زمن الاستجابة الفعلي (Latency) إن كان الهدف تطبيقًا تفاعليًا (صوت مباشر)، وليس فقط الجودة النهائية.
- [ ] وثّقت بوضوح أي "فقدان معلومات" متوقَّع بسبب التكميم (VQ) إن استخدمته، خصوصًا للتطبيقات التي تتطلب دقة بصرية عالية.

## 9. 🎯 أسئلة مقابلات

**س1: ما الفرق الجوهري بين LLaVA وChameleon من ناحية المعمارية؟**

> LLaVA يستخدم **Late/Connector Fusion**: مُرمِّز صور مُدرَّب مسبقًا (CLIP ViT) منفصل تمامًا عن نموذج اللغة، يُربَط بينهما بطبقة MLP صغيرة (Connector) تُسقِط ميزات الصورة المستمرة إلى فضاء تضمينات النموذج اللغوي. النتيجة نموذج يفهم الصور لكنه يُخرج نصًا فقط، ولا يمكنه توليد صورة. Chameleon يستخدم **Early Fusion**: يحوّل الصورة إلى رموز منفصلة (عبر VQ) منذ البداية، ويدرّب ترانسفورمرًا واحدًا على تسلسلات متداخلة من رموز نصية وبصرية بنفس هدف التنبؤ بالرمز التالي — مما يجعله قادرًا على **فهم وتوليد** كلتا الوسيلتين بنفس الأوزان.

**س2: لماذا لا نستخدم VQ-VAE لترميز الصوت أيضًا بدلاً من EnCodec/SoundStream؟**

> في الواقع EnCodec وSoundStream (فصل 42) هما بالضبط VQ-VAE مُخصَّصان للصوت، لكن بخاصية إضافية مهمة: **التكميم المتجهي المتبقي (Residual Vector Quantization - RVQ)**. بدلاً من قاموس واحد، تستخدم عدة قواميس متتالية، كل واحد يُكمِّم "الخطأ المتبقي" من سابقه، مما يحافظ على جودة صوتية أعلى بكثير من VQ بسيط واحد (ضروري لأن الأذن البشرية حساسة جدًا للتشوهات الصوتية). المبدأ الرياضي (أقرب جار في قاموس متعلَّم) هو نفسه تمامًا بين VQ-VAE البصري وEnCodec الصوتي.

**س3: ما سبب اختيار Transfusion الدمج بين Cross-Entropy للنص وDiffusion Loss للصور، بدلاً من استخدام VQ للصور كما في Chameleon؟**

> لأن VQ يفرض عنق زجاجة معلوماتي صارمًا (كل رقعة صورة تُختصر لأقرب "كلمة" من قاموس محدود، بغض النظر عن مدى دقة هذه التقريب)، مما يُفقد تفاصيل بصرية مهمة خصوصًا في الصور عالية الدقة. خسارة الانتشار تتيح للنموذج التعامل مع الصورة في فضائها **المستمر** الأصلي (عبر التنبؤ بالضجيج كما في فصل 43)، محافظًا على جودة أعلى بكثير، بثمن تعقيد هندسي إضافي (دمج هدفي تدريب مختلفين وقناع انتباه هجين داخل نفس الشبكة).

**س4: صمّم لي بإيجاز كيف تجعل نظامًا صوتيًا End-to-End (كـ GPT-4o) أسرع من نظام Cascade؟**

> بدلاً من ASR منفصل$\to LLM\to TTS$ (ثلاث مراحل متتالية، كل منها تحتاج معالجة التسلسل كاملًا قبل أن تبدأ التالية)، نحوّل الصوت مباشرة إلى رموز منفصلة (عبر EnCodec مثلًا) بنفس أسلوب VQ-VAE البصري، وندرّب ترانسفورمرًا واحدًا يتنبأ بالرمز الصوتي/النصي التالي مباشرة — فنتجنّب إعادة معالجة كامل التسلسل في كل مرحلة، ويمكننا توليد الصوت بشكل تدفقي (Streaming) فور توفّر أول رموز كافية، كما ناقشنا آليات Streaming في الفصل 42.

**س5: ما الخطر الرئيسي لتدريب نموذج موحّد من الصفر (كـ Chameleon) مقارنة بالاعتماد على Connector فوق LLM جاهز؟**

> التكلفة الهائلة: تدريب نموذج موحّد من الصفر يعني أنك لا تستفيد من مليارات الدولارات المستثمرة في تدريب نموذج لغوي ضخم جاهز (كـ Llama أو GPT) — يجب إعادة تعلّم كل القدرات اللغوية **مع** القدرات البصرية في آن واحد، مما يتطلب بيانات وحوسبة أكبر بمراتب. هذا هو بالضبط سبب أن معظم المؤسسات (بما فيها الأبحاث الأكاديمية) تفضّل الدمج عبر Connector (LLaVA-style) لإعادة استخدام LLM مُدرَّب مسبقًا، ولا يملك تدريب النماذج الموحّدة من الصفر إلا عدد محدود من المختبرات الكبرى (Meta، Google، OpenAI).

## 10. 🧪 تمرين عملي

**المشروع الأساسي:** عدّل كود `MiniUnified` أعلاه بحيث:
1. أضف رمز توجيه ثالث `<COLOR>` ومفردات ألوان (`red`, `blue`, `green`)، ثم درّب VQ-VAE على نسخة ملوّنة اصطناعيًا من MNIST (اضرب القناة الرمادية في متجه لون عشوائي لكل صورة).
2. وسّع تسلسلات التدريب لتشمل الاتجاهين الجديدين: "digit seven color red" → صورة، وصورة ← "digit seven color red".
3. قِس دقّة النموذج في استخراج **كل من** الرقم واللون الصحيحين من صورة لم يرَها من قبل.
4. ارسم مصفوفة ارتباك (Confusion Matrix) لدقة توليد الصور: هل الأرقام المولَّدة للون "أحمر" مختلفة بصريًا بوضوح عن "أزرق"، أم أن النموذج يتجاهل إشارة اللون؟

**تحدٍّ للمتقدمين:** نفّذ نسخة مبسّطة جدًا من فكرة Transfusion: بدلاً من VQ للصور، استخدم VAE مستمر بسيط (Encoder/Decoder بدون تكميم) + رأس انتشار صغير (أعد استخدام `SimpleUNet` من الفصل 43) متصل بنفس الترانسفورمر، بحيث:
- الرموز النصية تُدرَّب بخسارة Cross-Entropy كالمعتاد.
- "كتلة الصورة" (تمثيل VAE المستمر) تُدرَّب بخسارة Diffusion المبسَّطة (MSE على الضجيج المتنبَّأ).
- قارن جودة الصور المولَّدة (بصريًا، بالعين) بين هذا النهج الهجين ونهج VQ الخالص من المشروع الأساسي. هل تلاحظ تحسّنًا في وضوح الحواف وتفاصيل الخط؟

## 11. 🔗 جسر صريح للفصل التالي

لقد أنهينا للتو رحلة طويلة عبر الجزء الثامن من هذا الكتاب: بدأنا من ViT الذي علّم الترانسفورمر أن "يرى"، مرورًا بـCLIP الذي علّمه أن "يُحاذي" الرؤية باللغة، ثم VLMs التي جعلته "يصف" ما يرى، فمعالجة الصوت التي جعلته "يسمع ويتكلم"، فنماذج الانتشار التي جعلته "يرسم"، وانتهاءً بهذا الفصل الذي أراك كيف تتوحّد كل هذه القدرات في معمارية واحدة متماسكة.

لكن اطرح على نفسك الآن سؤالًا مزعجًا: **بعد كل هذا الجهد الهندسي الهائل — كيف نعرف أصلًا أن النموذج الذي بنيناه جيد؟** كيف نقيس أن GPT-4o "يفهم" الصوت حقًا وليس يُخمِّن؟ كيف نقارن بموضوعية بين نموذجين لغويين من شركتين مختلفتين؟ وكيف نكتشف أن نموذجًا "يهلوس" قبل أن يصل هذا الهلوسة إلى مستخدم حقيقي في الإنتاج؟

هذا بالضبط ما يفتحه **الجزء التاسع: التقييم (Evaluation)**، الذي يبدأ بالفصل القادم — **الفصل 45: أسس قياس أداء النماذج اللغوية** — حيث سننتقل من "كيف نبني؟" إلى السؤال الأهم في أي مشروع هندسي ناضج: **"كيف نثبت أن ما بنيناه يعمل فعلًا؟"**

## 12. 📚 مراجع للتعمّق

- **Chameleon Team, Meta AI (2024).** *"Chameleon: Mixed-Modal Early-Fusion Foundation Models."* — الورقة الأساسية للمعمارية الموحّدة المبكرة الدمج التي بُني عليها المثال العملي في هذا الفصل.
- **Zhou, C., et al., Meta AI (2024).** *"Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model."* — الورقة التي تشرح الدمج الهجين بين Next-Token Prediction وDiffusion Loss داخل نفس الترانسفورمر.
- **van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017).** *"Neural Discrete Representation Learning."* NeurIPS — الورقة الأصلية لـ VQ-VAE التي قامت عليها كل أفكار الترميز المنفصل متعدد الوسائط.
- **Esser, P., Rombach, R., & Ommer, B. (2021).** *"Taming Transformers for High-Resolution Image Synthesis."* CVPR — ورقة VQGAN التي حسّنت جودة VQ-VAE عبر خسارة Perceptual وAdversarial.
- **Google DeepMind (2023).** *"Gemini: A Family of Highly Capable Multimodal Models"* (التقرير التقني) — يشرح فلسفة "Natively Multimodal" في التدريب.
- **OpenAI (2024).** مدوّنة GPT-4o التقنية ("Hello GPT-4o") — لمحة عامة (غير تفصيلية هندسيًا) عن فلسفة النموذج الصوتي-البصري-النصي الموحّد.
- **Yu, L., et al. (2023).** *"Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning"* (CM3Leon) — Meta AI، نموذج موحّد معزَّز بالاسترجاع.

🎬 **استعدّ إذن لتبديل القبعة: من "المهندس البنّاء" إلى "المهندس الحَكَم" — في الفصل القادم سنتعلّم كيف نقيس، بأرقام صارمة وليس انطباعات، ما إذا كان كل ما بنيناه في الأجزاء الستة الماضية يستحق فعلًا أن يصل إلى مستخدم حقيقي.**

=============================================================================================================================================

---

- **تجربة Python:** [`chapter_44.py`](../../../book_code/examples/chapters/chapter_44.py)
- **دفتر تفاعلي:** [`chapter_44.ipynb`](../../../book_code/notebooks/chapters/chapter_44.ipynb)
