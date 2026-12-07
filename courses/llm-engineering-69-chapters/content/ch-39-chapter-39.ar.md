# <span class="chapter-number">39 / 69</span> الفصل 39: Vision Transformer (ViT) — من البكسل إلى الرمز {#chapter-39 .chapter-title}

![خريطة الفصل 39: الفصل 39: Vision Transformer (ViT) — من البكسل إلى الرمز](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-39.svg){.mind-map}

![مخطط مفاهيم الفصل 39: الفصل 39: Vision Transformer (ViT) — من البكسل إلى الرمز](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-39.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

توقّف للحظة وتأمل ما أنجزناه حتى الآن. بنينا Transformer يفهم النصوص، درّبناه، ضبطناه، حاذيناه مع تفضيلات بشرية، وعلّمناه كيف يتحدث بطلاقة. لكن في الإنتاج الحقيقي، يصلك طلب من مستخدم يقول: *"ما هذا الخطأ في لقطة الشاشة هذه؟"* ويرفق صورة. أو مهندس Computer Vision يسألك في مقابلة: *"لماذا أصبح Transformer — المعمارية التي صُمِّمت أصلًا للترجمة الآلية — هو العمود الفقري لأحدث أنظمة الرؤية الحاسوبية، متجاوزًا شبكات الـ CNN التي هيمنت على المجال لعقد كامل؟"*

السؤال الأعمق هنا: **كيف "يرى" Transformer أصلًا؟** معمارية Attention صُمّمت لتعمل على **تسلسل من المتجهات** (رموز نصية محوّلة لـ Embeddings). لكن الصورة ليست تسلسلًا — إنها شبكة ثنائية الأبعاد من البكسلات، قد تحتوي صورة واحدة بحجم 224×224×3 على أكثر من 150,000 قيمة بكسل خام. لو عاملنا كل بكسل كـ"رمز" منفصل، لصارت مصفوفة Attention بحجم 150,000 × 150,000 — عمليًا مستحيلة حسابيًا (التعقيد التربيعي لـ Self-Attention يجعل هذا كابوسًا).

في 2020، طرح فريق Google Brain فكرة بسيطة بشكل مذهل وجريئة بشكل غير متوقع في ورقة بعنوان **"An Image is Worth 16x16 Words"**: ماذا لو **قسّمنا الصورة إلى رقع صغيرة (Patches)**، وعاملنا كل رقعة كأنها **"كلمة" واحدة في جملة**؟ فجأة، أصبحت الصورة تسلسلًا من "الرموز المرئية" (Visual Tokens) يمكن تغذيته مباشرة لمعمارية Transformer القياسية — بلا أي تعديل معماري جوهري!

هذه الفكرة ليست مجرد حيلة هندسية ذكية؛ إنها **حجر الأساس الذي بُني عليه كل نظام Multimodal حديث تعرفه**: CLIP الذي يربط النص بالصورة، GPT-4V وGemini اللذان "يريان" الصور المرفقة، LLaVA الذي يحوّل أي LLM إلى محادث بصري، وحتى نماذج توليد الصور الحديثة تستخدم مبادئ مشابهة في جزء الفهم. إذا كنت تريد أن تفهم كيف يرى نموذج لغوي حديث صورةً، فعليك أن تبدأ من هنا: **Vision Transformer (ViT)**.

---


---

## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

لنبدأ بسؤال بسيط: حين تقرأ جملة، هل تقرأ حرفًا حرفًا؟ لا — أنت تقرأ **كلمات**، كل كلمة وحدة معنى متكاملة نسبيًا. الآن، حين تنظر إلى صورة، هل "ترى" كل بكسل منفردًا؟ أيضًا لا — عينك وعقلك يُجمِّعان مناطق صغيرة متجاورة (حواف، ألوان، أنسجة) إلى "وحدات بصرية" ذات معنى، ثم يدمجان هذه الوحدات لفهم الصورة ككل.

هذا بالضبط ما يفعله ViT: بدلًا من معالجة كل بكسل منفردًا (مكلف حسابيًا وبلا معنى دلالي)، **يقسّم الصورة إلى رقع صغيرة** (مثلًا 16×16 بكسل)، ويعامل كل رقعة كـ"كلمة مرئية" واحدة. صورة 224×224 بكسل تتحول إلى 196 "كلمة"، بالضبط كما تتحول جملة من 196 كلمة إلى 196 رمز نصي. من هنا فصاعدًا، **لا فرق جوهري بين معالجة النص ومعالجة الصورة** — نفس معمارية Transformer، نفس آلية Attention، نفس كل شيء!

لكن هناك فارق فلسفي مهم يستحق التأمل: شبكات CNN (الشبكات الالتفافية) لديها **افتراض مسبق مُدمج في بنيتها** يُسمى Inductive Bias — وهو أن البكسلات المتجاورة مترابطة مكانيًا (Locality)، وأن نمطًا بصريًا في زاوية الصورة يجب التعرف عليه بنفس الطريقة إذا ظهر في زاوية أخرى (Translation Invariance). هذا الافتراض "مجاني" ومفيد عندما تكون بيانات التدريب محدودة.

ViT، في المقابل، **لا يملك أي افتراض مسبق عن طبيعة الصور** — فهو يتعامل مع الرقع كتسلسل مجرد تمامًا كما يتعامل مع الكلمات، ويجب أن **يتعلّم** من البيانات نفسها أن الرقع المتجاورة مهمة مكانيًا. هذا يعني أن ViT يحتاج كميات هائلة من بيانات التدريب ليتفوق على CNN، لكن حين يحصل على هذه البيانات، فإنه **يتوسع (Scale)** بشكل أفضل بكثير — وهذا بالضبط نمط رأيناه مرارًا في هذا الكتاب مع النماذج اللغوية: كلما قلّت الافتراضات المسبقة المُدمجة في المعمارية، زادت قدرتها على الاستفادة من البيانات الضخمة.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ) تقسيم الصورة إلى رقع وتضمينها (Patch Embedding)

لتكن الصورة $𝐱\in\mathbb{R}^{H × W × C}$ (الارتفاع × العرض × القنوات اللونية، مثلًا 224×224×3). نقسّمها إلى رقع بحجم P × P، فينتج عدد الرقع:


> **$N = (H \times W) / (P^{2})$**


مثال: $H = W = 224, P = 16\Rightarrow N = (224 \times 224) / (16 \times 16) = 196$ رقعة.

كل رقعة $𝐱_{p}^{i}\in\mathbb{R}^{P2 · C}$ (مسطّحة/Flattened) تُسقَط خطيًا إلى بُعد التضمين D عبر مصفوفة أوزان قابلة للتعلّم $𝐄\in\mathbb{R}^{(P2 · C) × D}$:


> **$𝐳_{0} = [𝐱_{class};𝐱_{p}^{1}𝐄;𝐱_{p}^{2}𝐄;\dots;𝐱_{p}^{(N)}𝐄] + 𝐄_{pos}$**


لاحظ ثلاثة عناصر هنا تستحق التوقف عندها:

1. **𝐱₍class₎**: رمز خاص قابل للتعلّم (مستعار حرفيًا من فكرة `[CLS]` في BERT) يُضاف في بداية التسلسل. بعد مرور التسلسل كله عبر طبقات Transformer، تمثيل هذا الرمز النهائي 𝐳₍L₎⁰ يُستخدم كملخّص شامل للصورة بأكملها لأغراض التصنيف.

2. **𝐄₍pos₎**: تضمينات موضعية (Position Embeddings) قابلة للتعلّم، مُضافة لأن Self-Attention بطبيعته **لا يملك أي مفهوم للترتيب** (Permutation Invariant) — فبدون هذه الإضافة، لن يعرف النموذج أن الرقعة رقم 5 تقع فوق الرقعة رقم 15 مثلًا.

3. عمليًا، عملية "التسطيح ثم الإسقاط الخطي" تُنفَّذ بكفاءة هندسية باستخدام **طبقة Convolution واحدة** بحجم Kernel مساوٍ تمامًا لحجم الرقعة (P × P) وبخطوة Stride مساوية لـ P أيضًا — وهذا يُنتج نفس النتيجة رياضيًا لكن بسرعة GPU محسّنة.

#### ب) الترميز عبر Transformer Encoder

بعد التضمين، التسلسل $𝐳_{0}\in\mathbb{R}^{(N + 1) × D}$ يمر عبر L طبقة من Transformer Encoder القياسي تمامًا (نفس ما رأيناه في فصول سابقة عن BERT/GPT)، باستخدام ترتيب **Pre-Layer Norm** (الأكثر استقرارًا تدريبيًا):


> **$𝐳_{\ell}^{′} = MSA(LN(𝐳_{\ell - 1})) + 𝐳_{\ell - 1}, \ell = 1\dots L$**


> **$𝐳_{\ell} = MLP(LN(𝐳_{\ell}^{′})) + 𝐳_{\ell}^{′}, \ell = 1\dots L$**


حيث MSA هي Multi-Head Self-Attention، وMLP طبقة Feed-Forward بدالة تفعيل GELU عادة (أحيانًا تُستبدل بمتغيرات حديثة مثل SwiGLU في النسخ الأحدث).

#### ج) رأس التصنيف

بعد الطبقة الأخيرة L، نأخذ تمثيل رمز `[CLS]` فقط:


> **$𝐲 = LN(𝐳_{L}^{0})$**


ثم نمرره عبر MLP بسيط (طبقة خطية واحدة في الضبط الدقيق النهائي، أو MLP بطبقة مخفية واحدة في التدريب المسبق) للحصول على التنبؤ النهائي.

#### د) التعقيد الحسابي: لماذا الرقع تحلّ المشكلة؟

لو عاملنا كل بكسل كرمز منفصل: $N_{pixels} = 224 \times 224 = 50176$، وتعقيد Self-Attention هو $O(N^{2} \cdot D)$، فستكون المصفوفة ضخمة جدًا ($50176^{2}\approx 2.5$ مليار عنصر لكل رأس Attention!) — مستحيل عمليًا.

بالرقع بحجم $16\times 16: N_{patches} = 196$، وتعقيد Attention يصبح $196^{2}\approx 38416$ — أصغر بـ **65000 مرة** تقريبًا! هذا هو السبب الهندسي الجوهري وراء اختيار حجم الرقعة: **مقايضة مباشرة بين الدقة المكانية (رقع أصغر = تفاصيل أدق) والتكلفة الحسابية (رقع أصغر = رموز أكثر = تعقيد تربيعي أعلى)**.

### 🔴 الطبقة الثالثة: تعمّق قابل للتخطي

**لماذا يحتاج ViT بيانات أكثر من CNN ليتفوّق؟** الجواب يكمن في نظرية **Inductive Bias** رياضيًا: CNN تفرض قيودًا صارمة على فضاء الفرضيات (Hypothesis Space) عبر المشاركة الموزونة (Weight Sharing) والتوضّع (Locality) — هذا يعني أن CNN "تبحث" في فضاء أصغر بكثير من الحلول الممكنة، فتتعلم بكفاءة من بيانات أقل، لكنها أيضًا **محدودة بهذا الافتراض** حتى لو كانت البيانات لا تنسجم معه تمامًا.

ViT، بفضل Self-Attention الكامل بين كل رقعتين بغض النظر عن المسافة بينهما، يملك فضاء فرضيات أوسع بكثير دون أي قيد مكاني مُدمج. ورقة ViT الأصلية (Dosovitskiy et al., 2020) أظهرت تجريبيًا: عند تدريب على ImageNet فقط (~1.3 مليون صورة)، يخسر ViT أمام ResNet. لكن عند التدريب على JFT-300M (300 مليون صورة!)، يتفوق ViT بوضوح — منحنى التوسّع (Scaling Curve) لـ ViT أفضل بكثير من CNN عند زيادة حجم البيانات والنموذج معًا، تمامًا كما رأينا Scaling Laws في فصول سابقة عن النماذج اللغوية.

تقنية **DeiT** (Data-efficient Image Transformers، Touvron et al., 2021) حلّت هذه المشكلة جزئيًا عبر **التقطير المعرفي من معلّم CNN** (مفهوم رأيناه في الفصل 29) مع رمز `[distillation]` إضافي، مما سمح لـ ViT بالتفوق حتى بتدريب على ImageNet وحدها فقط.

---

## 4. مثال محلول End-to-End

لنبنِ Vision Transformer كاملًا من الصفر بـ PyTorch، وندرّبه على تصنيف الصور في CIFAR-10.

```python
"""
Vision Transformer (ViT) من الصفر — تدريب على CIFAR-10
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# 1) إعدادات المعمارية
# ---------------------------------------------------------------------
@dataclass
class ViTConfig:
    image_size: int = 32          # أبعاد الصورة (CIFAR-10 أصغر من 224)
    patch_size: int = 4           # حجم الرقعة
    num_channels: int = 3
    num_classes: int = 10
    embed_dim: int = 256
    depth: int = 6                # عدد طبقات Transformer
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


# ---------------------------------------------------------------------
# 2) طبقة تضمين الرقع (Patch Embedding) عبر Convolution
# ---------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    """
    تحويل صورة [B, C, H, W] إلى تسلسل رقع مُضمَّنة [B, N, D].
    نستخدم Conv2d بـ kernel=stride=patch_size — هذا مكافئ رياضيًا
    لتسطيح كل رقعة ثم إسقاطها خطيًا، لكن أسرع على GPU.
    """

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, D, H/P, W/P]
        x = self.projection(x)
        # تسطيح الأبعاد المكانية ثم نقل المحاور: [B, D, N] -> [B, N, D]
        x = x.flatten(2).transpose(1, 2)
        return x


# ---------------------------------------------------------------------
# 3) كتلة Transformer Encoder (Pre-LN) — نفس معمارية BERT/GPT
# ---------------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, config: ViTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(config.embed_dim)
        hidden_dim = int(config.embed_dim * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN: التطبيع قبل Attention/MLP، مع Residual Connection
        normed = self.norm1(x)
        attn_out, _ = self.attention(normed, normed, normed, need_weights=False)
        x = x + attn_out

        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------
# 4) معمارية ViT الكاملة
# ---------------------------------------------------------------------
class VisionTransformer(nn.Module):
    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbedding(config)

        # رمز [CLS] قابل للتعلّم — يُستخدم تمثيله النهائي للتصنيف
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))

        # تضمينات موضعية قابلة للتعلّم (+1 لأجل رمز CLS)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.num_patches + 1, config.embed_dim)
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(config) for _ in range(config.depth)]
        )

        self.norm = nn.LayerNorm(config.embed_dim)
        self.classification_head = nn.Linear(config.embed_dim, config.num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)

        # 1. تحويل الصورة إلى تسلسل رقع مُضمَّنة
        patches = self.patch_embed(x)  # [B, N, D]

        # 2. إضافة رمز [CLS] في البداية
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # [B, 1, D]
        tokens = torch.cat([cls_tokens, patches], dim=1)        # [B, N+1, D]

        # 3. إضافة التضمينات الموضعية
        tokens = tokens + self.position_embedding
        tokens = self.dropout(tokens)

        # 4. تمرير عبر طبقات Transformer
        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        # 5. استخلاص تمثيل [CLS] فقط للتصنيف
        cls_representation = tokens[:, 0]
        logits = self.classification_head(cls_representation)
        return logits


# ---------------------------------------------------------------------
# 5) تجهيز بيانات CIFAR-10
# ---------------------------------------------------------------------
def build_dataloaders(batch_size: int = 128):
    train_transform = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
        ]
    )
    test_transform = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
        ]
    )

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=2
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------
# 6) حلقة التدريب والتقييم
# ---------------------------------------------------------------------
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total


def train_vit(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = 20,
    learning_rate: float = 3e-4,
):
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.05
    )
    # جدولة Cosine شائعة جدًا في تدريب ViT
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / len(train_loader)
        test_accuracy = evaluate(model, test_loader)
        print(
            f"Epoch {epoch+1:02d}/{num_epochs} | "
            f"Loss: {avg_loss:.4f} | Test Accuracy: {test_accuracy:.2%}"
        )


# ---------------------------------------------------------------------
# 7) التشغيل الكامل
# ---------------------------------------------------------------------
if __name__ == "__main__":
    config = ViTConfig(
        image_size=32,
        patch_size=4,
        num_classes=10,
        embed_dim=256,
        depth=6,
        num_heads=8,
    )

    model = VisionTransformer(config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"عدد البارامترات: {num_params:,}")
    print(f"عدد الرقع لكل صورة: {config.num_patches}")

    train_loader, test_loader = build_dataloaders(batch_size=128)
    train_vit(model, train_loader, test_loader, num_epochs=20)
```

**ملاحظة هندسية مهمة**: لاحظ أننا استخدمنا `patch_size=4` على صور CIFAR-10 الصغيرة (32×32) بدلًا من `patch_size=16` المستخدم في ViT الأصلي على ImageNet (224×224). القاعدة العامة: **عدد الرقع يجب أن يبقى معقولًا** (هنا 32/4)² = 64 رقعة) — رقعة كبيرة جدًا على صورة صغيرة تترك عددًا ضئيلًا جدًا من الرموز، مما يُضعف قدرة Attention على التقاط التفاصيل.

---

## 5. 💡 نصائح وحيل عملية

- **ViT جائع للبيانات حرفيًا**: إذا كانت بياناتك محدودة (أقل من مئات الآلاف من الصور)، فكّر جديًا في استخدام نموذج ViT **مُدرَّب مسبقًا** (Pretrained) وضبطه دقيقًا (Fine-tuning) بدلًا من التدريب من الصفر — هذا بالضبط نفس مبدأ Transfer Learning الذي رأيناه في الفصل 27، لكن هنا للصور.
- **زد Data Augmentation بقوة** عند تدريب ViT من الصفر على بيانات محدودة: RandAugment، Mixup، CutMix كلها تقنيات أساسية في وصفات تدريب ViT الناجحة (راجع ورقة DeiT لوصفة كاملة).
- **استخدم Warmup طويل نسبيًا** لمعدل التعلّم — ViT حساس جدًا لعدم استقرار التدريب في البداية بسبب غياب الـ Inductive Bias الذي يُثبّت CNN.
- **حجم الرقعة قرار معماري حقيقي**: رقع أصغر (مثل 8×8) تُعطي دقة أعلى لكن تكلفة حسابية أكبر (رموز أكثر)؛ رقع أكبر (مثل 32×32) أسرع لكن تفقد تفاصيل دقيقة. اختر بناءً على دقة الصورة الأصلية وميزانية الحوسبة.
- **تمثيل `[CLS]` ليس الخيار الوحيد**: بعض التطبيقات (خاصة في الـ Dense Prediction كالتجزئة الدلالية Semantic Segmentation) تستخدم **Global Average Pooling** على كل الرموز بدلًا من `[CLS]` وحده، وأحيانًا يُعطي نتائج أفضل.
- **عند دمج ViT ضمن نظام Multimodal أكبر** (كما سنرى في الفصول القادمة)، غالبًا ما تُستخدم **كل** تمثيلات الرقع (وليس `[CLS]` فقط) كمدخلات لنموذج اللغة — لأن كل رقعة تحمل معلومات مكانية مفيدة يمكن لنموذج اللغة الانتباه إليها بشكل انتقائي.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| تدريب ViT من الصفر على مجموعة بيانات صغيرة وتوقّع أداء يتفوق على CNN | غياب Inductive Bias يجعل ViT يحتاج بيانات أكثر بكثير ليتعلم المفاهيم المكانية التي CNN تملكها مجانًا | استخدم نموذج مُدرَّب مسبقًا، أو زِد Augmentation بقوة، أو استخدم DeiT-style Distillation |
| نسيان Position Embeddings تمامًا | النموذج يتدرب لكن بأداء ضعيف جدًا لأن Attention لا يملك أي مفهوم للترتيب المكاني | تأكد دائمًا من إضافة `position_embedding` قبل الطبقة الأولى |
| استخدام حجم رقعة غير مُقسِّم لأبعاد الصورة بالتساوي | `image_size % patch_size != 0` يُنتج خطأ أو رقعًا مبتورة | تأكد من `image_size % patch_size == 0` أو استخدم Padding/Interpolation |
| تجميد (Freeze) كل الطبقات عدا الرأس الأخير عند Fine-tuning على مهمة مختلفة جذريًا عن مهمة التدريب المسبق | الطبقات العميقة قد تحتاج تعديلًا أيضًا إذا كان النطاق الجديد مختلفًا بشدة (مثلًا صور طبية مقابل صور عامة) | جرّب Fine-tuning جزئي تدريجي (Unfreezing تدريجي للطبقات العليا أولًا) |
| مقارنة ViT وCNN بنفس عدد Epochs دون مراعاة الفرق في منحنى التعلّم | ViT يحتاج أحيانًا جدولة مختلفة تمامًا (Warmup أطول، معدلات تعلّم أقل) | اتبع وصفات تدريب مُثبَتة تجريبيًا (ViT الأصلي، DeiT) بدل افتراضات CNN |
| استخدام `nn.MultiheadAttention` دون `batch_first=True` بالخطأ | يُنتج أبعادًا مقلوبة (Sequence-first بدلًا من Batch-first) تُسبب أخطاء صامتة في الشكل | تحقق دائمًا من `batch_first=True` عند استخدام الطبقة الجاهزة من PyTorch |

---

## 7. ⚖️ جدول مقارنة

| المعيار | CNN (مثل ResNet) | Vision Transformer (ViT) | Hybrid (CNN + ViT) |
|---|---|---|---|
| **Inductive Bias** | قوي (Locality + Translation Invariance) | ضعيف جدًا (تقريبًا معدوم) | متوسط |
| **الحاجة للبيانات** | معتدلة (يعمل جيدًا بآلاف-ملايين الصور) | عالية جدًا (أفضل بملايين-مئات ملايين الصور) | متوسطة |
| **قابلية التوسّع (Scaling)** | محدودة نسبيًا بعد حد معين | ممتازة — تستفيد بقوة من زيادة البيانات والحجم | جيدة |
| **المجال الاستقبالي (Receptive Field)** | محلي يتسع تدريجيًا بعمق الشبكة | عالمي منذ الطبقة الأولى (Self-Attention الكامل) | مختلط |
| **التكلفة الحسابية للصور الكبيرة** | أقل نسبيًا (Convolution خطي تقريبًا بالحجم) | أعلى (تعقيد تربيعي بعدد الرقع) | متوسطة |
| **سهولة النقل لمهام Multimodal** | محدودة (تمثيلات مكانية صعبة الدمج مع النص) | ممتازة جدًا (نفس بنية Transformer كالنص!) | جيدة جدًا |
| **أمثلة بارزة** | ResNet, EfficientNet, ConvNeXt | ViT, DeiT (الأصلي) | Swin Transformer, CoAtNet |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] تحققت أن `image_size % patch_size == 0` قبل بناء النموذج.
- [ ] أضفت رمز `[CLS]` وPosition Embeddings — كلاهما ضروري وليس اختياريًا.
- [ ] استخدمت Pre-LN (التطبيع قبل Attention/MLP) للاستقرار التدريبي الأفضل.
- [ ] إذا كانت بياناتي محدودة، فكّرت أولًا في نموذج مُدرَّب مسبقًا بدلًا من التدريب من الصفر.
- [ ] طبّقت Data Augmentation قويًا (RandAugment/Mixup/CutMix) عند التدريب من الصفر.
- [ ] استخدمت AdamW مع Weight Decay وCosine Schedule مع Warmup — الوصفة المعيارية لتدريب ViT.
- [ ] قارنت حجم الرقعة مقابل عدد الرموز الناتج والتكلفة الحسابية بوعي، وليس افتراضيًا.
- [ ] تحققت من استقرار Gradient Norm (استخدمت Gradient Clipping) خاصة في المراحل الأولى من التدريب.
- [ ] فكّرت فيما إذا كانت مهمتي تحتاج فعلًا Global Attention (ViT) أو يكفيها CNN أرخص حسابيًا.

---

## 9. 🎯 أسئلة مقابلات

**س1: كيف يتعامل Vision Transformer مع صورة بما أن Self-Attention يحتاج تسلسلًا؟**

> يُقسَّم الصورة إلى رقع صغيرة غير متداخلة بحجم ثابت (مثلًا 16×16 بكسل)، تُسطَّح كل رقعة ثم تُسقَط خطيًا إلى متجه بُعد ثابت D — تمامًا كما نحوّل كلمة إلى Token Embedding. هذا يحوّل الصورة إلى تسلسل من "الرموز المرئية"، يُضاف إليه رمز `[CLS]` قابل للتعلّم وتضمينات موضعية، ثم يُمرَّر التسلسل الناتج عبر معمارية Transformer Encoder القياسية بلا أي تعديل معماري إضافي.

**س2: لماذا يحتاج ViT بيانات تدريب أكبر بكثير من CNN ليحقق أداءً منافسًا؟**

> لأن CNN يمتلك Inductive Bias قويًا مُدمجًا في بنيته — المشاركة الموزونة (Weight Sharing) والتوضّع المكاني (Locality) يُقيّدان فضاء الفرضيات مسبقًا بافتراضات صحيحة غالبًا عن الصور (البكسلات المتجاورة مترابطة، الأنماط تتكرر بغض النظر عن الموقع). ViT لا يملك أي من هذه الافتراضات مُدمجة، فيجب أن **يتعلّمها بالكامل من البيانات** عبر آلية Attention العامة. هذا يجعله أكثر مرونة ويحسّن قابلية التوسّع (Scaling) على المدى الطويل، لكنه يتطلب كميات بيانات أكبر بكثير (ملايين إلى مئات ملايين الصور) ليتفوق فعليًا على CNN.

**س3: ما دور رمز `[CLS]` في ViT، وهل هو الخيار الوحيد لاستخلاص تمثيل الصورة؟**

> رمز `[CLS]` رمز خاص قابل للتعلّم يُضاف في بداية تسلسل الرقع، ويمرّ عبر كل طبقات Transformer جنبًا إلى جنب مع رموز الرقع، فيتفاعل معها عبر Self-Attention ويجمع معلومات من كامل الصورة. بعد الطبقة الأخيرة، تمثيله يُستخدم كملخّص شامل للصورة لأغراض التصنيف. ليس الخيار الوحيد: بديل شائع هو Global Average Pooling على تمثيلات كل الرقع النهائية بدلًا من الاعتماد على `[CLS]` وحده، وهو مفيد خصوصًا في مهام تتطلب معلومات مكانية موزّعة (كالتجزئة الدلالية).

**س4: ما التعقيد الحسابي لـ Self-Attention في ViT، وكيف يؤثر اختيار حجم الرقعة عليه؟**

> تعقيد Self-Attention هو $O(N^{2} \cdot D)$ حيث N عدد الرموز (الرقع هنا) وD بُعد التضمين. حجم الرقعة P يحدد N عبر العلاقة $N = (H \times W)/P^{2}$. رقعة أصغر تعني رموزًا أكثر (N أكبر) وبالتالي تكلفة Attention أعلى تربيعيًا، لكن دقة مكانية أفضل لالتقاط التفاصيل الدقيقة. رقعة أكبر تقلّل التكلفة الحسابية بشدة لكنها تفقد تفاصيل دقيقة محتملة. هذه مقايضة هندسية مباشرة بين الدقة والكفاءة الحسابية يجب ضبطها حسب المهمة.

**س5: كيف يختلف المجال الاستقبالي (Receptive Field) بين CNN وViT؟**

> في CNN، المجال الاستقبالي يتسع **تدريجيًا** مع العمق — الطبقة الأولى ترى منطقة صغيرة جدًا من الصورة، وتحتاج طبقات متعددة متتالية ليتسع المجال ليشمل الصورة كاملة. في ViT، بفضل Self-Attention الكامل، **كل رقعة يمكنها الانتباه إلى كل رقعة أخرى منذ الطبقة الأولى** — المجال الاستقبالي عالمي (Global) من البداية. هذا يمنح ViT قدرة أكبر على التقاط علاقات بعيدة المدى مبكرًا في الشبكة، وهو أحد أسباب نجاحه في المهام التي تتطلب فهم السياق الكلي للصورة.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المشروع**: وسّع الكود السابق لبناء **أداة تصوير لخرائط الانتباه (Attention Map Visualizer)** تُظهر أي رقع من الصورة ركّز عليها رمز `[CLS]` أكثر عند اتخاذ قراره النهائي — تصوّر تفسيري (Interpretability) مهم جدًا في الإنتاج.

**المتطلبات**:

```python
def extract_cls_attention_weights(model: VisionTransformer, image: torch.Tensor) -> torch.Tensor:
    """
    عدّل forward pass لاستخراج أوزان Attention من [CLS] إلى كل الرقع
    في الطبقة الأخيرة فقط.
    تلميح: ستحتاج لتعديل MultiheadAttention لإرجاع average_attn_weights=False
    أو need_weights=True عند الاستدعاء.
    """
    ...

def visualize_attention_map(image: torch.Tensor, attention_weights: torch.Tensor, patch_size: int):
    """
    أعد تشكيل أوزان الانتباه (196 قيمة مثلًا) إلى شبكة 2D (14×14)،
    كبّرها (Upsample) لتطابق حجم الصورة الأصلية،
    وارسمها كـ Heatmap فوق الصورة الأصلية باستخدام matplotlib.
    """
    ...
```

اختبر الأداة على عدة صور من CIFAR-10 بعد التدريب، وتحقق: هل يركّز `[CLS]` فعليًا على المنطقة التي تحتوي الكائن المُصنَّف (مثلًا جسم القطة في صورة قطة) أم على الخلفية؟ هذا يعطيك حدسًا مباشرًا حول ما تعلّمه النموذج فعلًا.

**تحدٍّ إضافي للمتقدمين**: نفّذ **Hybrid ViT** يستبدل طبقة `PatchEmbedding` البسيطة بشبكة CNN صغيرة (مثل أول 3 طبقات من ResNet) قبل تقسيم خريطة السمات الناتجة إلى "رقع". قارن تقارب التدريب (Convergence Speed) ودقة التصنيف النهائية بين ViT النقي وHybrid ViT على CIFAR-10 — هل يُسرّع الدمج مع CNN التقارب فعلًا كما تتوقع نظرية Inductive Bias؟

---

## 11. 🔗 الجسر إلى الفصل التالي

والآن، أصبح لدى نموذجنا "عين" حقيقية — يستطيع تحويل أي صورة إلى تسلسل من التمثيلات الغنية عبر Vision Transformer، تمامًا كما يحوّل نموذج اللغة جملة نصية إلى تسلسل من تمثيلات السياق. لكن توقف لحظة وتأمل: **لدينا الآن عينان منفصلتان تمامًا** — واحدة ترى الصور (ViT)، وأخرى تفهم النصوص (نموذج اللغة الذي بنيناه طوال هذا الكتاب). لكل منهما فضاء تمثيل (Embedding Space) خاص بها، منفصل تمامًا عن الآخر.

السؤال الذي يطرح نفسه بإلحاح: كيف نجعل النموذج يفهم أن **كلمة "قطة" في النص** وأن **صورة قطة فعلية** يُشيران إلى **نفس المفهوم**؟ كيف نُقرِّب فضاءي التمثيل البصري واللغوي من بعضهما بحيث يصبح بالإمكان البحث عن صورة بوصف نصي، أو توليد وصف نصي دقيق لصورة، أو حتى الإجابة على أسئلة حول محتوى صورة؟

هذا بالضبط ما حلّته OpenAI في 2021 بفكرة ثورية بسيطة وقوية: **درّب نموذجي ViT وTransformer نصي معًا، بهدف واحد فقط — اجعل تمثيل صورة القطة وتمثيل جملة "صورة قطة" قريبين من بعضهما في نفس الفضاء الرياضي، وابعد كل شيء آخر**. هذه هي معمارية **CLIP (Contrastive Language-Image Pretraining)**، وهي نقطة التحول الحقيقية التي جعلت كل نموذج Multimodal حديث ممكنًا.

🎬 في الفصل القادم، سنكتشف كيف يتعلّم نموذجان مختلفان تمامًا — أحدهما يرى، والآخر يقرأ — أن "يتفقا" على معنى مشترك، عبر واحدة من أذكى دوال الخسارة التي ابتُكرت في تاريخ التعلم العميق: **Contrastive Loss**.

---

## 12. 📚 مراجع للتعمّق

- **Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale."** *ICLR 2021*. — الورقة الأصلية لـ Vision Transformer، تحتوي التفاصيل الكاملة للمعمارية ومقارنات Scaling الشاملة مع CNN.
- **Touvron, H., Cord, M., Douze, M., et al. (2021). "Training data-efficient image transformers & distillation through attention."** (DeiT) — تقنية التقطير المعرفي التي جعلت ViT قابلًا للتدريب الفعّال بدون بيانات JFT-300M الضخمة.
- **مصدر إضافي عملي**: مستودع `timm` (PyTorch Image Models) من Ross Wightman — يحتوي تطبيقات مرجعية محسَّنة وأوزانًا مُدرَّبة مسبقًا لعشرات المتغيرات من ViT (ViT-Base, ViT-Large, ViT-Huge) وأدوات Fine-tuning جاهزة للاستخدام الإنتاجي المباشر.

=============================================================================================================================================================================================

---

- **تجربة Python:** [`chapter_39.py`](../../../book_code/examples/chapters/chapter_39.py)
- **دفتر تفاعلي:** [`chapter_39.ipynb`](../../../book_code/notebooks/chapters/chapter_39.ipynb)
