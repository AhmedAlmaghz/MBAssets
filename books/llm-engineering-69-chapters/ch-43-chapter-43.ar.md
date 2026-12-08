# <span class="chapter-number">43 / 69</span> الفصل 43: نماذج الانتشار (Diffusion Models) — التوليد من الضوضاء {#chapter-43 .chapter-title}

![خريطة الفصل 43: الفصل 43: نماذج الانتشار (Diffusion Models) — التوليد من الضوضاء](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-43.svg){.mind-map}

![مخطط مفاهيم الفصل 43: الفصل 43: نماذج الانتشار (Diffusion Models) — التوليد من الضوضاء](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-43.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

توقّف لحظة أمام سؤال يبدو غريبًا للوهلة الأولى: **كيف تُنشئ شيئًا من لا شيء؟** حين تكتب لـ Midjourney أو Stable Diffusion جملة مثل "قطة فضائية ترتدي بدلة رائد فضاء تحت ضوء القمر، بأسلوب لوحة زيتية"، وتحصل في ثوانٍ معدودة على صورة مذهلة مُفصَّلة **لم توجد من قبل إطلاقًا** — ما الذي يحدث فعليًا داخل هذا "الصندوق الأسود"؟

كل ما بنيناه حتى الآن في هذا الكتاب كان عن **الفهم والتنبؤ المتسلسل**: GPT يتنبأ بالكلمة التالية، ViT يصنّف صورة، Whisper يُفرِّغ صوتًا. هذه كلها مهام "تمييزية" أو "تنبؤية تسلسلية" بطبيعتها. لكن توليد صورة كاملة من جملة نصية هو مهمة مختلفة جذريًا: لا يوجد "تسلسل طبيعي" نتنبأ فيه برقعة تلو الأخرى بترتيب واضح (رغم وجود محاولات بهذا الاتجاه كـ PixelRNN)، والفضاء الاحتمالي لكل الصور الممكنة بحجم 512×512×3 هائل بشكل يفوق الخيال — مليارات مليارات التوليفات الممكنة من قيم البكسل.

هذا سؤال مقابلة متكرر جدًا لأي مهندس يعمل على أنظمة توليد الصور: *"اشرح كيف تعمل Stable Diffusion أو DALL-E 2 من الداخل. لماذا هذا النهج تفوّق على المنافسين السابقين مثل GANs؟"* الإجابة الكاملة تأخذنا إلى فكرة فيزيائية مُستعارة من **الديناميكا الحرارية غير المتوازنة (Non-Equilibrium Thermodynamics)**: تخيّل أنك تُذيب قطرة حبر في كوب ماء — الحبر ينتشر تدريجيًا حتى يختفي تمامًا في فوضى عشوائية موزّعة بانتظام. هذه عملية **يمكن محاكاتها رياضيًا بدقة** (نُضيف ضوضاء غاوسية تدريجيًا لصورة حتى تصبح ضوضاء خالصة). والسؤال العبقري الذي طرحه الباحثون: **ماذا لو دربنا شبكة عصبية لتتعلّم عكس هذه العملية بالضبط؟** أن "تُعيد تجميع" قطرة الحبر من الفوضى، خطوة بخطوة، حتى تعود صورة واضحة؟

هذه هي **نماذج الانتشار (Diffusion Models)**، الأساس الرياضي والهندسي وراء كل نظام توليد صور حديث تقريبًا: Stable Diffusion، DALL-E 2/3، Midjourney، Imagen، وحتى أنظمة توليد الفيديو الحديثة مثل Sora.

---


---

## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

لنبدأ بتجربة ذهنية بسيطة. خذ صورة واضحة لقطة. أضف إليها القليل جدًا من "التشويش العشوائي" (Noise) — ستظل القطة واضحة تقريبًا، فقط بها حبيبات خفيفة. كرر هذه العملية مرة أخرى: أضف المزيد من الضوضاء للنتيجة. وكرر، وكرر... بعد مئات التكرارات، ستصل إلى صورة **لا تحمل أي أثر** للقطة الأصلية — مجرد نقاط عشوائية تمامًا، بالضبط مثل تشويش شاشة التلفاز القديم بلا إشارة.

هذه هي **العملية الأمامية (Forward Process)** — وهي **بسيطة جدًا وثابتة رياضيًا، لا تحتاج أي تدريب**: مجرد إضافة ضوضاء غاوسية بمقدار محدد مسبقًا في كل خطوة. السؤال الثوري الذي طرحه Sohl-Dickstein وزملاؤه (2015) ثم طوّره Ho وزملاؤه (2020) في DDPM: **ماذا لو دربنا شبكة عصبية لتنظر إلى الصورة المشوّشة في أي خطوة، وتُخمِّن "ما هي الضوضاء بالضبط التي أُضيفت" في تلك الخطوة؟**

إذا استطعنا تدريب شبكة بهذه الدقة، فيمكننا عكس العملية بالكامل: ابدأ من **ضوضاء عشوائية خالصة** (وهي نقطة البداية المثالية لأن الخطوة الأخيرة من التدمير التدريجي تنتهي دائمًا بتوزيع غاوسي معياري معروف تمامًا رياضيًا)، ثم اطلب من الشبكة: "ما الضوضاء التي يجب إزالتها لنعود خطوة للوراء؟" كرر هذا مئات المرات، وستجد نفسك — بشكل يكاد يكون سحريًا — قد "نحتّ" صورة واضحة تمامًا من الفوضى البحتة!

والأجمل من ذلك: إذا **اشترطنا** هذه العملية بوصف نصي (مثلًا نُخبر الشبكة في كل خطوة "تذكّر، يجب أن تكون النتيجة النهائية قطة فضائية") فإننا نوجّه عملية "النحت" بالكامل نحو تحقيق ذلك الوصف تحديدًا — وهذا بالضبط ما يحدث في Stable Diffusion وDALL-E.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ) العملية الأمامية (Forward Diffusion Process)

لتكن 𝐱₀ الصورة الأصلية. نُعرِّف سلسلة ماركوف تضيف ضوضاء غاوسية تدريجيًا عبر T خطوة (عادة T = 1000):


> **$q(𝐱_{t}\mid𝐱_{t - 1}) = \mathcal{N}(𝐱_{t};\sqrt{1 - \beta_{t}}𝐱_{t - 1}, \beta_{t}𝐈)$**


حيث $\beta_{t}\in(0, 1)$ **جدول الضوضاء (Noise Schedule)**، صغير جدًا في البداية $(\beta_{1}\approx 0.0001)$ ويكبر تدريجيًا $(\beta_{T}\approx 0.02)$. هذا يعني أن كل خطوة تُضيف كمية ضئيلة من الضوضاء مع تقليص طفيف لحجم الإشارة الأصلية.

**الخاصية السحرية الأولى**: بفضل خاصية الجمع للتوزيعات الغاوسية، يمكننا اشتقاق صيغة **مغلقة (Closed-Form)** تقفز مباشرة من 𝐱₀ إلى أي خطوة t دون المرور بكل الخطوات الوسيطة. لتكن $\alpha_{t} = 1 - \beta_{t}$ و$\alpha¯_{t} = \prod_{s=1}^{t}\alpha_{s}$:


> **$q(𝐱_{t}\mid𝐱_{0}) = \mathcal{N}(𝐱_{t};\sqrt{\alpha¯_{t}}𝐱_{0}, (1 - \alpha¯_{t})𝐈)$**


وبصياغة **إعادة المعلمة (Reparameterization Trick)** — نفس الحيلة الرياضية التي رأيناها سابقًا في VAE:


> **$𝐱_{t} = \sqrt{\alpha¯_{t}}𝐱_{0} + \sqrt{1 - \alpha¯_{t}}\epsilon, \epsilon~\mathcal{N}(0, 𝐈)$**


هذه الصيغة **بالغة الأهمية عمليًا**: تعني أننا نستطيع توليد صورة مشوَّشة بأي درجة t مباشرة بخطوة حسابية واحدة فقط (أخذ عيّنة ضوضاء ϵ، ضربها، وجمعها) — بلا حاجة لمحاكاة t خطوة فعلية! هذا يجعل التدريب فائق الكفاءة.

عندما $t \to T$، فإن $\alpha¯_{T} \to 0$ تقريبًا، فتصبح $𝐱_{T}\approx\epsilon$ — أي **ضوضاء غاوسية خالصة بالكامل**، بلا أي أثر من 𝐱₀. هذا بالضبط ما نحتاجه كنقطة بداية للتوليد.

#### ب) العملية العكسية (Reverse Diffusion Process) — هنا التعلّم

الهدف: تعلّم $p_{\theta}(𝐱_{t - 1}\mid𝐱_{t})$ — أي "كيف أعود خطوة للوراء من صورة مشوَّشة قليلًا إلى صورة أقل تشويشًا؟" من إثبات رياضي (باستخدام Bayes وخاصية ماركوف)، يمكن إظهار أن هذا التوزيع العكسي أيضًا غاوسي، بمتوسط يعتمد على ϵ (الضوضاء الأصلية المُضافة):


> **$p_{\theta}(𝐱_{t - 1}\mid𝐱_{t}) = \mathcal{N}(𝐱_{t - 1};\mu_{\theta}(𝐱_{t}, t), \Sigma_{\theta}(𝐱_{t}, t))$**


الاكتشاف المهم في ورقة DDPM: بدلًا من تدريب شبكة لتتنبأ مباشرة بـ $\mu_{\theta}$ (معقد)، الأبسط والأكثر استقرارًا هو تدريب شبكة ϵ₍θ₎(𝐱₍t₎, t) لتتنبأ **مباشرة بالضوضاء ϵ التي أُضيفت** لإنتاج 𝐱₍t₎ من 𝐱₀! بمجرد معرفة هذه الضوضاء المُتنبَّأ بها، يمكن حساب $\mu_{\theta}$ تحليليًا:


> **$\mu_{\theta}(𝐱_{t}, t) = (1) / (\sqrt{\alpha_{t}})(𝐱_{t} - (\beta_{t}) / (\sqrt{1 - \alpha¯_{t}})\epsilon_{\theta}(𝐱_{t}, t))$**


#### ج) دالة الخسارة المبسَّطة — بساطة مذهلة!

بعد كل الاشتقاق الرياضي المعقد أعلاه (Variational Lower Bound على الاحتمالية اللوغاريتمية، بالضبط كما في VAE)، الورقة الأصلية لـ DDPM أظهرت أن التبسيط التالي **يعمل بشكل أفضل عمليًا** من الصيغة الكاملة النظرية:


> **$\mathcal{L}_{simple}(\theta) = \mathbb{E}_{t, 𝐱_{0}, \epsilon}[\parallel\epsilon - \epsilon_{\theta}(\sqrt{\alpha¯_{t}}𝐱_{0} + \sqrt{1 - \alpha¯_{t}}\epsilon, t)\parallel^{2}]$**


بعبارة أخرى، وهذا جوهر الفكرة كلها: **خذ صورة حقيقية، اختر خطوة زمنية عشوائية t، أضف ضوضاء عشوائية بمقدار يحدده t، ثم دُرِّب الشبكة لتخمين تلك الضوضاء بالضبط عبر خسارة MSE بسيطة جدًا**. هذا تدريب **خاضع للإشراف ضمنيًا (Self-Supervised)** بامتياز: لا نحتاج تسميات، فقط صور وصيغة رياضية بسيطة.

#### د) خوارزمية التدريب والاستدلال

**التدريب (Algorithm)**:
```
كرر حتى التقارب:
    1. خذ صورة x_0 من بيانات التدريب
    2. اختر خطوة زمنية t عشوائية من {1, ..., T}
    3. اختر ضوضاء عشوائية ε ~ N(0, I)
    4. احسب x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε
    5. درّب الشبكة لتقليل: ||ε - ε_θ(x_t, t)||²
```

**الاستدلال/التوليد (Sampling)**:
```
ابدأ بـ x_T ~ N(0, I)   # ضوضاء خالصة
لكل t من T إلى 1:
    تنبأ بالضوضاء: ε̂ = ε_θ(x_t, t)
    احسب x_{t-1} باستخدام ε̂ (مع إضافة ضوضاء عشوائية صغيرة إن t > 1)
أعد x_0   # الصورة النهائية المُولَّدة
```

#### هـ) معمارية الشبكة: U-Net

الشبكة $\epsilon_{\theta}$ تحتاج أن تأخذ صورة مشوَّشة بحجم معين وتُخرج تنبؤًا بالضوضاء **بنفس الحجم تمامًا** — هذا يجعل معمارية **U-Net** (الأصل من التجزئة الطبية للصور Medical Image Segmentation) مثالية: مسار تقليص (Downsampling) يستخرج ميزات على مستويات دقة متعددة، ثم مسار توسيع (Upsampling) يعيد بناء الحجم الأصلي، مع **اتصالات تخطي (Skip Connections)** تربط المستويات المتناظرة للحفاظ على التفاصيل الدقيقة.

تفصيل حاسم: الشبكة يجب أن "تعرف" في أي خطوة زمنية t هي تعمل حاليًا (الضوضاء المتوقعة مختلفة تمامًا بين t = 10 وt = 900)، لذا نُضيف **تضمين الخطوة الزمنية (Timestep Embedding)** — غالبًا تضمين جيبي (Sinusoidal، بنفس فكرة Position Embedding في Transformer الأصلي!) يُحقَن في كل كتلة من U-Net.

#### و) Classifier-Free Guidance (CFG) — حقن النص بذكاء

لتوليد صورة موجَّهة بنص (Text-to-Image)، نحتاج الشبكة لتتعلّم ϵ₍θ₎(𝐱₍t₎, t, 𝐜) حيث 𝐜 تمثيل النص (عادة من CLIP Text Encoder أو T5). لكن كيف نضمن أن النموذج **يتبع** الشرط النصي بقوة كافية وليس بشكل ضعيف؟

الحل الذكي من Ho & Salimans (2022): **درِّب نموذجًا واحدًا على كلا الحالتين معًا** — أحيانًا بشرط نصي حقيقي، وأحيانًا (بنسبة 10-20% عشوائيًا أثناء التدريب) **باستبدال الشرط برمز فارغ** ∅ (غير شرطي). وقت الاستدلال، نحسب التنبؤين معًا ونستقرئ (Extrapolate) بينهما:


> **$\epsilon^{\theta}(𝐱_{t}, t, 𝐜) = \epsilon_{\theta}(𝐱_{t}, t, ∅) + w \cdot (\epsilon_{\theta}(𝐱_{t}, t, 𝐜) - \epsilon_{\theta}(𝐱_{t}, t, ∅))$**


حيث w **مقياس التوجيه (Guidance Scale)**، عادة بين 7 و15 في Stable Diffusion. عند w = 1، نحصل على التوليد الشرطي العادي. عند w>1، نُبالغ في اتجاه "الفرق" بين الشرطي وغير الشرطي، مما **يُقوِّي** التزام الصورة الناتجة بالوصف النصي (على حساب التنوع أحيانًا — مقايضة Fidelity/Diversity كلاسيكية).

### 🔴 الطبقة الثالثة: تعمّق قابل للتخطي

**Latent Diffusion Models (LDM) — سر كفاءة Stable Diffusion**

تدريب واستدلال الانتشار مباشرة في فضاء البكسل الكامل (مثلًا $512\times 512\times 3 = 786,432$ بُعد) مكلف حسابيًا للغاية — كل خطوة من الـ 1000 خطوة تتطلب تمريرة كاملة عبر U-Net ضخمة على هذا الحجم الهائل. ورقة Rombach et al. (2022) — التي أصبحت أساس **Stable Diffusion** — اقترحت حلًا بسيطًا وعبقريًا:

**اضغط الصورة أولًا** عبر **Variational Autoencoder (VAE)** مُدرَّب مسبقًا إلى **فضاء كامن (Latent Space)** أصغر بكثير (مثلًا 64×64×4 بدلًا من 512×512×3 — تقليل يصل لـ 48 ضعفًا في عدد الأبعاد!)، ثم **طبّق كل عملية الانتشار بالكامل (الأمامية والعكسية) في هذا الفضاء المضغوط**. فقط في النهاية، بعد الحصول على 𝐳₀ النظيف في الفضاء الكامن، نُمرره عبر **فاكّ ترميز VAE (VAE Decoder)** لإعادة بنائه كصورة كاملة الدقة في فضاء البكسل.

لماذا هذا يعمل جيدًا؟ لأن VAE مُدرَّب ليحتفظ بالمعلومات **الدلالية والإدراكية** المهمة (الأشكال، الألوان، البنية) بينما يتخلص من التفاصيل عالية التردد غير المهمة إدراكيًا (ضوضاء البكسل الدقيقة). هذا يعني أن عملية الانتشار بأكملها — الأبطأ والأكثر تكلفة — تعمل الآن في فضاء أصغر بكثير، مما يُسرّع التدريب والاستدلال بشكل هائل دون خسارة ملموسة في الجودة الإدراكية النهائية. هذا بالضبط سبب تسمية **"Stable Diffusion"**: الانتشار **المستقر** اقتصاديًا وحسابيًا بفضل العمل في الفضاء الكامن.

---

## 4. مثال محلول End-to-End

لنبنِ نموذج DDPM مصغّرًا من الصفر، ندرّبه على توليد صور أرقام MNIST، ونطبّق كلًا من عملية التدريب والاستدلال (Sampling) الكاملتين.

```python
"""
Denoising Diffusion Probabilistic Model (DDPM) من الصفر
تدريب على توليد صور أرقام MNIST غير الموجّه (Unconditional)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
import torchvision.utils as vutils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# 1) جدول الضوضاء (Noise Schedule) — ثابت، لا يُدرَّب
# ---------------------------------------------------------------------
@dataclass
class DiffusionSchedule:
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def __post_init__(self):
        self.betas = torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def to(self, device):
        for attr in [
            "betas", "alphas", "alphas_cumprod",
            "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
        ]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self


def forward_diffusion_sample(
    x0: torch.Tensor, t: torch.Tensor, schedule: DiffusionSchedule
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    تطبيق مباشر للصيغة المغلقة: x_t = √ᾱ_t·x0 + √(1-ᾱ_t)·ε
    يسمح بالقفز مباشرة لأي خطوة t دون محاكاة كل الخطوات الوسيطة.
    """
    noise = torch.randn_like(x0)
    sqrt_alpha_cumprod_t = schedule.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_cumprod_t = schedule.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

    x_t = sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise
    return x_t, noise


# ---------------------------------------------------------------------
# 2) تضمين الخطوة الزمنية (Sinusoidal Timestep Embedding)
# ---------------------------------------------------------------------
class TimestepEmbedding(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim * 4),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=timesteps.device) / half_dim
        )
        args = timesteps[:, None].float() * freqs[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(embedding)


# ---------------------------------------------------------------------
# 3) كتلة U-Net الأساسية مع حقن تضمين الزمن
# ---------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_embed_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_projection = nn.Linear(time_embed_dim, out_channels)

        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.residual_connection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # حقن معلومة الخطوة الزمنية في كل قناة من خريطة السمات
        h = h + self.time_projection(time_embed)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.residual_connection(x)


class SimpleUNet(nn.Module):
    """U-Net مصغّرة لتوليد صور MNIST (28x28، قناة واحدة)."""

    def __init__(self, image_channels: int = 1, base_channels: int = 64, time_embed_dim: int = 64):
        super().__init__()
        self.time_embedding = TimestepEmbedding(time_embed_dim)
        time_dim = time_embed_dim * 4

        # مسار التقليص (Downsampling)
        self.init_conv = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)
        self.down1 = ResidualBlock(base_channels, base_channels, time_dim)
        self.downsample1 = nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)  # 28->14

        self.down2 = ResidualBlock(base_channels, base_channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)  # 14->7

        # عنق الزجاجة (Bottleneck)
        self.bottleneck = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)

        # مسار التوسيع (Upsampling) مع اتصالات تخطي (Skip Connections)
        self.upsample1 = nn.ConvTranspose2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)  # 7->14
        self.up1 = ResidualBlock(base_channels * 2 + base_channels * 2, base_channels, time_dim)

        self.upsample2 = nn.ConvTranspose2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)  # 14->28
        self.up2 = ResidualBlock(base_channels + base_channels, base_channels, time_dim)

        self.final_conv = nn.Conv2d(base_channels, image_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time_embed = self.time_embedding(timesteps)

        x0 = self.init_conv(x)
        d1 = self.down1(x0, time_embed)
        d1_down = self.downsample1(d1)

        d2 = self.down2(d1_down, time_embed)
        d2_down = self.downsample2(d2)

        bottleneck = self.bottleneck(d2_down, time_embed)

        u1 = self.upsample1(bottleneck)
        u1 = self.up1(torch.cat([u1, d2], dim=1), time_embed)  # اتصال تخطي مع d2

        u2 = self.upsample2(u1)
        u2 = self.up2(torch.cat([u2, d1], dim=1), time_embed)  # اتصال تخطي مع d1

        return self.final_conv(u2)


# ---------------------------------------------------------------------
# 4) حلقة التدريب
# ---------------------------------------------------------------------
def train_ddpm(
    model: nn.Module, schedule: DiffusionSchedule, train_loader: DataLoader, num_epochs: int = 20
):
    model.to(device)
    schedule.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device)
            batch_size = images.size(0)

            # اختيار خطوة زمنية عشوائية مختلفة لكل عنصر في الدفعة
            t = torch.randint(0, schedule.num_timesteps, (batch_size,), device=device)

            # تطبيق العملية الأمامية: توليد الصورة المشوّشة والضوضاء الحقيقية
            x_t, true_noise = forward_diffusion_sample(images, t, schedule)

            # تنبؤ الشبكة بالضوضاء
            predicted_noise = model(x_t, t)

            # الخسارة المبسَّطة: MSE بين الضوضاء الحقيقية والمتنبأ بها
            loss = F.mse_loss(predicted_noise, true_noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1:02d}/{num_epochs} | Loss: {running_loss/len(train_loader):.5f}")


# ---------------------------------------------------------------------
# 5) الاستدلال: التوليد عبر عكس عملية الانتشار خطوة بخطوة
# ---------------------------------------------------------------------
@torch.no_grad()
def sample_ddpm(
    model: nn.Module, schedule: DiffusionSchedule, image_shape: tuple, num_samples: int = 16
) -> torch.Tensor:
    """
    ابدأ من ضوضاء خالصة، وطبّق التنبؤ بشكل تكراري لعكس الانتشار
    خطوة بخطوة من T إلى 0.
    """
    model.eval()
    x = torch.randn((num_samples, *image_shape), device=device)

    for t_step in reversed(range(schedule.num_timesteps)):
        t = torch.full((num_samples,), t_step, device=device, dtype=torch.long)

        predicted_noise = model(x, t)

        alpha_t = schedule.alphas[t_step]
        alpha_cumprod_t = schedule.alphas_cumprod[t_step]
        beta_t = schedule.betas[t_step]

        # حساب المتوسط μ_θ وفق الصيغة التحليلية المشتقة من ε_θ
        coefficient = beta_t / torch.sqrt(1 - alpha_cumprod_t)
        mean = (1 / torch.sqrt(alpha_t)) * (x - coefficient * predicted_noise)

        if t_step > 0:
            noise = torch.randn_like(x)
            variance = torch.sqrt(beta_t)
            x = mean + variance * noise
        else:
            x = mean  # في الخطوة الأخيرة، لا نضيف ضوضاء إضافية

    return x.clamp(-1, 1)


# ---------------------------------------------------------------------
# 6) التشغيل الكامل
# ---------------------------------------------------------------------
if __name__ == "__main__":
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,)),  # تطبيع إلى [-1, 1] — شائع في تدريب Diffusion
    ])

    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)

    schedule = DiffusionSchedule(num_timesteps=1000)
    model = SimpleUNet(image_channels=1, base_channels=64)

    print(f"عدد البارامترات: {sum(p.numel() for p in model.parameters()):,}")

    train_ddpm(model, schedule, train_loader, num_epochs=20)

    # توليد صور جديدة من ضوضاء خالصة
    generated_images = sample_ddpm(model, schedule, image_shape=(1, 28, 28), num_samples=16)

    # حفظ الشبكة الناتجة كصورة واحدة مجمّعة
    grid = vutils.make_grid(generated_images, nrow=4, normalize=True)
    vutils.save_image(grid, "ddpm_generated_samples.png")
    print("\n✅ تم حفظ الصور المُولَّدة في ddpm_generated_samples.png")
```

**في الإنتاج الحقيقي**: استخدام Stable Diffusion الكامل (الذي يطبّق بالضبط المفاهيم أعلاه، لكن في الفضاء الكامن مع حقن نصي عبر Cross-Attention) عبر مكتبة `diffusers`:

```python
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch

pipeline = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")

# استبدال الجدولة الافتراضية بـ DDIM لاستدلال أسرع (20-50 خطوة بدل 1000)
pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)

image = pipeline(
    prompt="قطة فضائية ترتدي بدلة رائد فضاء تحت ضوء القمر، لوحة زيتية",
    num_inference_steps=30,
    guidance_scale=7.5,  # مقياس Classifier-Free Guidance
).images[0]

image.save("generated_cat.png")
```

لاحظ `guidance_scale=7.5` — هذا بالضبط معامل w الذي اشتققناه رياضيًا في Classifier-Free Guidance، و`num_inference_steps=30` يعكس استخدام DDIM بدلًا من 1000 خطوة DDPM الكاملة.

---

## 5. 💡 نصائح وحيل عملية

- **استخدم DDIM أو جدولات أسرع (مثل DPM-Solver++) للاستدلال دائمًا في الإنتاج**: DDPM الأصلي يحتاج 1000 خطوة، بينما DDIM يُنتج نتائج مشابهة الجودة بـ 20-50 خطوة فقط — فرق سرعة يصل لـ 20-50 ضعفًا دون خسارة ملموسة.
- **ابدأ بـ `guidance_scale` بين 7 و10** كنقطة انطلاق — قيم أقل (3-5) تُنتج تنوعًا أكبر لكن التزامًا أضعف بالنص، قيم أعلى (15+) تُنتج التزامًا قويًا لكن قد تُنتج تشوهات بصرية أو ألوانًا مُفرطة التشبع (Over-saturation).
- **استخدم Negative Prompts** في Stable Diffusion (تمرير وصف لما **لا** تريده في الصورة، مثل "ضبابي، تشوهات، جودة منخفضة") — هذا يُطبَّق فعليًا عبر استبدال الشرط الفارغ ∅ في معادلة CFG بتمثيل الـ Negative Prompt، مما يُبعد التوليد عن تلك الصفات بقوة.
- **الفضاء الكامن في Stable Diffusion ليس مباشرًا بصريًا**: لا تحاول تفسير قيم 𝐳 الكامنة بصريًا مباشرة دون المرور عبر VAE Decoder أولًا.
- **لتخصيص أسلوب توليد معين (شخصية، أسلوب فني)** دون إعادة تدريب النموذج بالكامل، استخدم **LoRA لنماذج Diffusion** (نفس مبدأ الفصل 34 لكن مطبّق على طبقات U-Net/Cross-Attention) أو تقنية **DreamBooth** لتخصيص موضوع معين بعدد قليل من الصور.
- **لا تتجاهل جودة VAE في LDM**: جودة فاكّ الترميز (Decoder) النهائي تحدد مباشرة جودة التفاصيل الدقيقة (خاصة الوجوه والنصوص داخل الصور) — نسخ VAE محسَّنة (مثل `sdxl-vae`) تُحسِّن الجودة النهائية بشكل ملحوظ دون تغيير نموذج الانتشار نفسه.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| نسيان تطبيع الصور إلى نطاق `[-1, 1]` بدلًا من `[0, 1]` | عملية الانتشار الرياضية مبنية على افتراض توزيع متمركز حول الصفر؛ التطبيع الخاطئ يُفسد التدريب | استخدم `Normalize((0.5,), (0.5,))` أو المكافئ متعدد القنوات قبل التدريب |
| استخدام جدول ضوضاء خطي (Linear) للنماذج عالية الدقة دون اختبار بدائل | الجداول الخطية البسيطة قد لا تكون مثالية لكل أحجام الصور؛ جداول Cosine (من Nichol & Dhariwal) غالبًا أفضل لنتائج أعلى جودة | جرّب جدول Cosine Schedule كبديل، خاصة لصور عالية الدقة |
| تجاهل Classifier-Free Guidance تمامًا وتوقع التزامًا قويًا بالنص | التوليد الشرطي البسيط دون CFG غالبًا يُنتج صورًا "تتجاهل" تفاصيل مهمة من الوصف النصي | طبّق CFG دائمًا للتوليد الموجَّه بنص، واضبط `guidance_scale` تجريبيًا |
| الخلط بين عدد خطوات **التدريب** (T في DDPM، عادة 1000) وعدد خطوات **الاستدلال** (يمكن أن يكون أقل بكثير مع DDIM) | افتراض أن الاستدلال يحتاج بالضرورة نفس عدد خطوات التدريب يُهدر وقتًا حسابيًا كبيرًا بلا داعٍ | استخدم جدولات استدلال سريعة (DDIM/DPM-Solver) منفصلة عن جدول التدريب |
| توقع أن نموذج Diffusion يحافظ على اتساق تفاصيل دقيقة جدًا (أصابع اليد، نصوص داخل الصور) دون تحسينات إضافية | قيود معمارية وتدريبية معروفة في نماذج الانتشار الأساسية مع تفاصيل ذات بنية دقيقة ومعقدة | استخدم نماذج أحدث مُحسَّنة لهذه المشاكل (SDXL، DALL-E 3) أو تقنيات Post-processing متخصصة (مثل ADetailer لليدين والوجوه) |
| تدريب نموذج Diffusion من الصفر على بيانات قليلة جدًا | نماذج الانتشار تحتاج عادة بيانات أكثر من GANs لتصل لجودة مماثلة من الصفر | استخدم Fine-tuning (LoRA/DreamBooth) على نموذج مُدرَّب مسبقًا بدلًا من التدريب من الصفر |

---

## 7. ⚖️ جدول مقارنة

| المعيار | GAN | VAE | Diffusion Models |
|---|---|---|---|
| **استقرار التدريب** | صعب جدًا (Mode Collapse، توازن Generator/Discriminator الحساس) | مستقر جدًا | مستقر جدًا (خسارة MSE بسيطة) |
| **جودة الصور الناتجة** | عالية جدًا تاريخيًا، لكن أحيانًا تنوع محدود | متوسطة (صور أكثر ضبابية نسبيًا) | الأعلى حاليًا (State-of-the-Art) |
| **تنوع المخرجات (Mode Coverage)** | محدود أحيانًا (Mode Collapse) | جيد | ممتاز |
| **سرعة التوليد (Inference)** | سريعة جدًا (تمريرة أمامية واحدة) | سريعة جدًا (تمريرة واحدة) | أبطأ تاريخيًا (خطوات متعددة)، تحسّنت كثيرًا مع DDIM/Distillation |
| **سهولة التوجيه بالنص** | ممكنة (Conditional GANs) لكن أقل مرونة | ممكنة لكن محدودة | ممتازة (CFG + Cross-Attention مع تمثيلات نصية غنية) |
| **التحكم الدقيق أثناء التوليد (Guidance, ControlNet)** | محدود | محدود | مرن جدًا (CFG، ControlNet، Img2Img، Inpainting) |
| **الأساس الرياضي** | نظرية الألعاب (Minimax Game) | الاستدلال المتغيّر (Variational Inference) | نمذجة احتمالية + سلاسل ماركوف / SDE |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] طبّعت الصور إلى نطاق `[-1, 1]` قبل تدريب أي نموذج Diffusion.
- [ ] استخدمت جدول ضوضاء مناسب (Linear أو Cosine) واختبرت بديلًا إن لم تكن النتائج مُرضية.
- [ ] طبّقت Classifier-Free Guidance للتوليد الموجَّه بنص، وضبطت `guidance_scale` تجريبيًا بدل الاعتماد على قيمة افتراضية عمياء.
- [ ] استخدمت جدولة استدلال سريعة (DDIM/DPM-Solver) بدلًا من 1000 خطوة DDPM الكاملة في الإنتاج.
- [ ] فكّرت في العمل في الفضاء الكامن (Latent Diffusion) بدلًا من فضاء البكسل الكامل لأي تطبيق بدقة صورة معقولة.
- [ ] استخدمت Fine-tuning (LoRA/DreamBooth) بدلًا من التدريب من الصفر عند الحاجة لتخصيص نموذج موجود.
- [ ] اختبرت Negative Prompts لتحسين جودة المخرجات وتجنّب عيوب شائعة (تشوهات، جودة منخفضة).
- [ ] تحققت من قيود النموذج المعروفة (تفاصيل دقيقة، نصوص داخل الصور) قبل الاعتماد عليه لتطبيقات تتطلب دقة عالية في هذه الجوانب.

---

## 9. 🎯 أسئلة مقابلات

**س1: اشرح الفكرة الأساسية وراء نماذج الانتشار خطوة بخطوة.**

> نبدأ بعملية أمامية ثابتة رياضيًا (بلا تعلّم) تُضيف ضوضاء غاوسية تدريجيًا لصورة حقيقية عبر سلسلة ماركوف، حتى تتحول الصورة بالكامل إلى ضوضاء عشوائية خالصة بعد عدد كافٍ من الخطوات. ثم ندرّب شبكة عصبية (عادة U-Net) لتتعلّم **عكس** هذه العملية: إعطاءها صورة مشوَّشة بدرجة معينة ورقم الخطوة الزمنية، وتدريبها لتتنبأ بالضوضاء المحددة التي أُضيفت لإنتاج تلك الصورة. بمجرد تدريب هذه الشبكة، يمكن التوليد بالبدء من ضوضاء عشوائية خالصة، وتطبيق التنبؤ بالضوضاء بشكل متكرر لإزالتها تدريجيًا خطوة بخطوة، حتى نصل لصورة واضحة ومتماسكة لم توجد من قبل.

**س2: لماذا تدرّب الشبكة لتتنبأ بالضوضاء ϵ بدلًا من التنبؤ المباشر بالصورة النظيفة 𝐱₀؟**

> تجريبيًا ونظريًا (من اشتقاق Variational Lower Bound)، تبيّن أن إعادة صياغة الهدف للتنبؤ بالضوضاء المُضافة بدلًا من الصورة الأصلية مباشرة يُنتج إشارة تدريب أكثر استقرارًا وأسهل تحسينًا، وتُترجم إلى دالة خسارة بسيطة جدًا هي ببساطة MSE بين الضوضاء الحقيقية والمتنبأ بها. بالإضافة لذلك، بما أن عملية الأمامية نفسها مُعرَّفة رياضيًا بإضافة ضوضاء غاوسية معروفة بدقة، فإن التنبؤ بهذه الضوضاء تحديدًا يتماشى طبيعيًا مع بنية المسألة الرياضية، ويسمح باشتقاق الخطوة العكسية تحليليًا بسهولة بمجرد معرفة $\epsilon_{\theta}$.

**س3: ما الفرق بين DDPM وDDIM، ولماذا نستخدم DDIM غالبًا في الإنتاج؟**

> DDPM هو الصياغة الأصلية، حيث عملية التوليد **عشوائية** (تضيف ضوضاء عشوائية إضافية في كل خطوة عكسية) وتتطلب عادة 1000 خطوة كاملة لنتائج عالية الجودة. DDIM يُعيد صياغة العملية لتكون **حتمية** (Deterministic) عبر معادلة تفاضلية عادية مكافئة، مما يسمح بـ "تخطي" خطوات وسيطة دون المرور بكل خطوة على حدة، فيُنتج نتائج مشابهة الجودة بـ 20-50 خطوة فقط بدلًا من 1000. في الإنتاج، هذا يعني تسريع الاستدلال بعشرات المرات، وهو حاسم لأي تطبيق تفاعلي يتطلب استجابة سريعة.

**س4: كيف يعمل Classifier-Free Guidance، ولماذا هو أفضل من Classifier Guidance التقليدي؟**

> Classifier-Free Guidance يدرّب نموذجًا واحدًا على التنبؤ بالضوضاء في كلتا الحالتين: مع شرط نصي حقيقي، ومع شرط فارغ (استبدال النص برمز فارغ عشوائيًا أثناء التدريب). وقت الاستدلال، نحسب كلا التنبؤين ونستقرئ خطيًا بينهما بمعامل w، مما يُضخِّم الفرق بين التوليد الشرطي وغير الشرطي لتقوية الالتزام بالشرط النصي. هذا أفضل من Classifier Guidance التقليدي (الذي يحتاج نموذج تصنيف منفصل مُدرَّب على صور مشوَّشة لحساب تدرجات توجيهية) لأنه لا يتطلب تدريب أو صيانة نموذج إضافي منفصل تمامًا، ويُدمج بسلاسة في نفس عملية تدريب نموذج الانتشار الأساسي.

**س5: ما الابتكار الأساسي في Latent Diffusion Models الذي يجعل Stable Diffusion عمليًا وفعّالًا على عتاد استهلاكي؟**

> الابتكار هو ضغط الصورة أولًا عبر Variational Autoencoder مُدرَّب مسبقًا إلى فضاء كامن أصغر بكثير (تقليل يصل لعشرات الأضعاف في عدد الأبعاد)، ثم تطبيق كامل عملية الانتشار — الأمامية والعكسية، وكل خطوات التدريب والاستدلال — في هذا الفضاء المضغوط بدلًا من فضاء البكسل الكامل. هذا يُقلِّل التكلفة الحسابية بشكل هائل (لأن U-Net تعمل الآن على مدخلات أصغر بكثير)، مع الحفاظ على الجودة الإدراكية النهائية لأن VAE مُصمَّم ليحتفظ بالمعلومات الدلالية المهمة بصريًا بينما يتجاهل تفاصيل البكسل الدقيقة غير المهمة إدراكيًا. فقط في الخطوة الأخيرة، يُستخدم VAE Decoder لإعادة بناء الصورة كاملة الدقة من التمثيل الكامن النظيف الناتج.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المشروع**: وسّع نموذج `SimpleUNet` الذي بنيناه ليدعم **التوليد الموجَّه (Conditional Generation)** بفئة الرقم (0-9) بدلًا من التوليد العشوائي البحت:

```python
class ConditionalUNet(SimpleUNet):
    """
    أضف Embedding لفئة الرقم (0-9)، وادمجه مع تضمين الخطوة الزمنية
    قبل حقنه في كل ResidualBlock — بنفس طريقة حقن النص في Stable Diffusion
    لكن بشكل مبسّط (Class Embedding بدل Cross-Attention مع نص كامل).
    """
    def __init__(self, num_classes: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.class_embedding = nn.Embedding(num_classes + 1, kwargs.get("time_embed_dim", 64) * 4)
        # +1 لرمز "فارغ" (Unconditional) يُستخدم في Classifier-Free Guidance

    def forward(self, x, timesteps, class_labels):
        # ادمج class_embedding مع time_embedding قبل تمريرهما لكتل ResidualBlock
        ...
```

درّب النموذج مع تطبيق **Classifier-Free Guidance** فعليًا (استبدال `class_labels` برمز "فارغ" بنسبة 10% عشوائيًا أثناء التدريب)، ثم في الاستدلال، جرّب توليد أرقام محددة (مثلًا "ولّد لي فقط صورًا للرقم 7") بقيم مختلفة لـ `guidance_scale`. لاحظ كيف تتغير جودة والتزام الصور الناتجة بالفئة المطلوبة مع زيادة معامل التوجيه.

**تحدٍّ إضافي للمتقدمين**: نفّذ **DDIM Sampling** من الصفر (بدلًا من DDPM الكامل في `sample_ddpm`) باستخدام الصيغة الحتمية التالية، وقارن عدد الخطوات اللازمة (جرّب 50، 100، 250، 1000) مقابل جودة الصور الناتجة (بصريًا أو عبر مقياس كمي مثل FID إن توفرت الأدوات):


> **$𝐱_{t - 1} = \sqrt{\alpha¯_{t - 1}}((𝐱_{t} - \sqrt{1 - \alpha¯_{t}}\epsilon_{\theta}(𝐱_{t}, t)) / (\sqrt{\alpha¯_{t}}))_{⏟(}$تنبؤ $𝐱^{0)} + \sqrt{1 - \alpha¯_{t - 1}}\epsilon_{\theta}(𝐱_{t}, t)$**


---

## 11. 🔗 الجسر إلى الفصل التالي

لقد أكملنا الآن جولة شاملة عبر أركان عالم Multimodal: نموذجنا يرى (ViT)، يربط الرؤية باللغة (CLIP)، يتحدث عن الصور بذكاء (VLMs)، يسمع ويتكلم (Whisper/TTS)، وأخيرًا يُنشئ صورًا جديدة بالكامل من وصف نصي (Diffusion Models). هذه قدرات منفصلة قوية، لكن سؤالًا طبيعيًا يطرح نفسه في نهاية هذه الرحلة: **هل يمكن لنموذج واحد أن يفعل كل هذا معًا، بسلاسة، في نظام موحّد واحد؟**

فكّر في GPT-4o أو Gemini: تستطيع أن ترفق صورة، تسأل سؤالًا صوتيًا، وتطلب توليد صورة جديدة — كل هذا في محادثة واحدة متصلة، مع نموذج واحد يفهم كل هذه الوسائط معًا بشكل أصلي (Native)، وليس كمجموعة أنظمة منفصلة مُلصَقة ببعضها. كيف تُبنى هذه الأنظمة الموحّدة فعليًا؟ وما هي التحديات الهندسية الحقيقية في دمج قنوات متعددة من البيانات (نص، صورة، صوت، وحتى فيديو) في فضاء تمثيل واحد يتيح الاستدلال والتوليد عبر كل الوسائط بسلاسة؟

هذا هو الموضوع الختامي لهذا الجزء من الكتاب — خاتمة Multimodal التي تربط كل ما تعلمناه في الفصول الخمسة الماضية معًا في رؤية معمارية موحّدة.

🎬 في الفصل القادم والأخير من الجزء الثامن، سنستكشف كيف تُبنى **النماذج متعددة الوسائط الموحّدة (Unified Multimodal Models)**، وكيف تتعامل مع تحدي الدمج الحقيقي بين كل هذه القدرات في معمارية واحدة متماسكة.

---

## 12. 📚 مراجع للتعمّق

- **Ho, J., Jain, A., & Abbeel, P. (2020). "Denoising Diffusion Probabilistic Models."** (DDPM) *NeurIPS 2020*. — الورقة الأساسية التي أعادت إحياء نماذج الانتشار، تحتوي الاشتقاق الرياضي الكامل ودالة الخسارة المبسَّطة.
- **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). "High-Resolution Image Synthesis with Latent Diffusion Models."** (أساس Stable Diffusion) *CVPR 2022*. — الورقة التي قدّمت فكرة العمل في الفضاء الكامن، أساس كل تطبيقات Stable Diffusion الحديثة.
- **مصدر إضافي عملي**: مكتبة `diffusers` من Hugging Face — تحتوي تطبيقات جاهزة ومحسَّنة لكل الجدولات (DDPM, DDIM, DPM-Solver++)، ومعماريات (Stable Diffusion، SDXL)، مع توثيق تطبيقي ممتاز يشرح كل مفهوم رياضي مع كود مباشر قابل للتجربة الفورية. كذلك، سلسلة مقالات "The Annotated Diffusion Model" (Hugging Face Blog) لشرح تفصيلي مصحوب بكود لكل معادلة في هذا الفصل.

==============================================================================================================================================================

---

- **تجربة Python:** [`chapter_43.py`](../../../book_code/examples/chapters/chapter_43.py)
- **دفتر تفاعلي:** [`chapter_43.ipynb`](../../../book_code/notebooks/chapters/chapter_43.ipynb)
