# <span class="chapter-number">40 / 69</span> الفصل 40: CLIP — عندما تتعلّم الصورة والكلمة لغة مشتركة {#chapter-40 .chapter-title}

![خريطة الفصل 40: الفصل 40: CLIP — عندما تتعلّم الصورة والكلمة لغة مشتركة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-40.svg){.mind-map}

![مخطط مفاهيم الفصل 40: الفصل 40: CLIP — عندما تتعلّم الصورة والكلمة لغة مشتركة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-40.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

جرّب أن تفتح أي محرك بحث صور حديث، اكتب "قطة برتقالية نائمة على كرسي خشبي"، وشاهد النتائج تظهر فورًا — صور لم تُوسَم يدويًا بهذا الوصف الدقيق بالضرورة، لكن المحرك "فهم" أن المحتوى البصري يطابق المعنى النصي. أو فكّر في كيف يستطيع DALL-E أو Stable Diffusion أن يحوّل جملة نصية إلى صورة مطابقة تمامًا لمعناها. أو تذكّر كيف يستطيع GPT-4V أن "يرى" صورة ويُجيب عن أسئلة دقيقة حول محتواها. **كل هذه الأنظمة، في جوهرها، مبنية على فكرة واحدة طوّرتها OpenAI عام 2021: CLIP.**

في الفصل السابق، بنينا ViT الذي يحوّل صورة إلى تمثيل رقمي غني. ولدينا من فصول سابقة في هذا الكتاب نموذج لغوي يحوّل نصًا إلى تمثيل رقمي غني أيضًا. لكن هنا يكمن السؤال الجوهري الذي يطرحه أي مهندس Multimodal فعليًا: **هذان التمثيلان يعيشان في فضاءين رياضيين منفصلين تمامًا**. تمثيل صورة قطة هو متجه من 768 رقمًا نتج من شبكة رؤية حاسوبية. تمثيل كلمة "قطة" هو متجه مختلف تمامًا من 768 رقمًا نتج من شبكة لغوية. **لا يوجد أي ضمان رياضي أن هذين المتجهين متشابهان أو حتى قريبان من بعضهما** — ببساطة لأنهما دُرِّبا بشكل منفصل تمامًا، على مهام مختلفة تمامًا، بدون أي إشارة تدريبية تربطهما ببعضهما.

هذا بالضبط ما حلّته CLIP بفكرة بسيطة العبقرية: **بدلًا من تدريب كل نموذج بمعزل عن الآخر، درّب الاثنين معًا، بهدف تدريبي واحد: اجعل تمثيل الصورة وتمثيل وصفها النصي الصحيح متقاربين في فضاء رياضي مشترك، وكل زوج (صورة، نص) غير متطابق بعيدًا عن بعضه.** لا حاجة لتسميات (Labels) تقليدية، لا حاجة لفئات مُحدَّدة سلفًا — فقط ملايين من أزواج (صورة، تعليق نصي) مأخوذة من الإنترنت، ودالة خسارة ذكية تسمى **Contrastive Loss**.

هذا سؤال مقابلة كلاسيكي في أي شركة تبني أنظمة بحث بصري أو توليد صور: *"كيف تبني نظام بحث بالصور يقبل استعلامًا نصيًا؟"* الإجابة الاحترافية تبدأ دائمًا من هنا: CLIP هو حجر الأساس الذي يجعل الصورة والنص "يتحدثان نفس اللغة الرياضية".

---


---

## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

تخيّل غرفة فيها صندوقان: صندوق للصور وصندوق للجمل النصية. مهمتك أن "ترتب" الصور والجمل في هذه الغرفة الكبيرة (فضاء متعدد الأبعاد) بحيث **الصورة وجملتها الصحيحة تكونان قريبتين جدًا من بعضهما**، بينما **أي صورة مع أي جملة لا تصفها تكونان بعيدتين عن بعضهما**. هذا بالضبط ما يفعله CLIP.

كيف نحقق هذا عمليًا؟ الفكرة تُسمى **التعلّم التبايني (Contrastive Learning)**: بدلًا من إخبار النموذج "هذه صورة قطة" (تصنيف تقليدي بفئات محدودة)، نُريه **دفعة (Batch)** من مثلًا 256 صورة مع 256 جملة نصية مرافقة لها، ونقول له: *"من بين كل الجمل الـ256، أيّها يصف هذه الصورة بالتحديد؟"* الجملة الصحيحة واحدة فقط، والـ255 الأخرى "سلبيات" (Negatives) يجب إبعادها. وبالمثل في الاتجاه المعاكس: *"من بين كل الصور الـ256، أيّتها تطابق هذه الجملة؟"*

لماذا هذا أذكى من التصنيف التقليدي؟ لأن التصنيف التقليدي يحتاج فئات محددة سلفًا (قطة، كلب، سيارة...) — لو أردت إضافة فئة جديدة ("طائرة بدون طيار" مثلًا)، تحتاج إعادة تدريب الرأس التصنيفي بالكامل. أما CLIP، فبما أنه تعلّم **فضاء تمثيل مشترك** مرن تمامًا، يمكنك ببساطة أن تكتب أي جملة وصفية جديدة ("صورة طائرة بدون طيار")، وستحصل فورًا على تمثيل يمكن مقارنته بأي صورة — بلا أي إعادة تدريب! هذه هي قوة **Zero-Shot Classification** التي جعلت CLIP ثوريًا.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ) المعمارية: برجان متوازيان (Dual Encoder)

CLIP يتكوّن من شبكتين مستقلتين تمامًا في البنية، لكنهما تتشاركان هدف تدريب واحد:


> **$𝐯 = f_{image}(𝐱_{image})\in\mathbb{R}^{d}, 𝐭 = f_{text}(𝐱_{text})\in\mathbb{R}^{d}$**


حيث $f_{image}$ هو Vision Transformer (كما بنينا في الفصل السابق تمامًا!) أو ResNet، و$f_{text}$ هو Transformer نصي قياسي (بنية شبيهة بـ GPT لكن تُستخدم فيه حالة الرمز الأخير أو `[EOS]` كتمثيل الجملة الكامل). كلا الخرجين يمران عبر **طبقة إسقاط خطي (Linear Projection)** منفصلة لكل برج، لضمان أن كليهما ينتهيان بنفس البُعد d (مثلًا 512 أو 768)، ليكونا قابلين للمقارنة في نفس الفضاء.

خطوة حاسمة: **تطبيع L2** على كل متجه بعد الإسقاط:


> **𝐯^ = (𝐯) / (‖𝐯‖₂), 𝐭^ = (𝐭) / (‖𝐭‖₂)**


هذا يحوّل متجهاتنا إلى نقاط على سطح كرة وحدوية (Unit Hypersphere)، مما يعني أن **حاصل الضرب النقطي بين متجهين مطبّعين يساوي تمامًا جيب تمام الزاوية بينهما (Cosine Similarity)** — مقياس تشابه اتجاهي بحت، مستقل عن حجم المتجه.

#### ب) Contrastive Loss (InfoNCE Symmetric)

لنأخذ Batch بحجم N يحتوي N زوجًا (𝐱ᵢ⁽image⁾, 𝐱ᵢ⁽text⁾). بعد الترميز والتطبيع، نحسب **مصفوفة التشابه** الكاملة بين كل صورة وكل نص في الـ Batch:


> **$S_{ij} = 𝐯^{i} \cdot 𝐭^{j} \cdot \exp(\tau)$**


حيث τ معامل درجة حرارة **قابل للتعلّم** (وليس ثابتًا يدويًا — هذا تفصيل مهم في CLIP الأصلي)، يُضرب كـ exp(τ) ليبقى موجبًا دائمًا، ويُقيَّد عمليًا (Clamping) لمنع الانفجار العددي.

الآن، S هي مصفوفة N × N. **القطر** $S_{ii}$ يمثّل التشابه بين الصورة i ونصها الصحيح المرافق — هذه هي "الموجبات" (Positives) التي نريد تعظيمها. **كل العناصر خارج القطر** في نفس الصف أو نفس العمود هي "السلبيات" (Negatives) التي نريد تصغيرها.

نحسب **Cross-Entropy في اتجاهين متناظرين**:

**الاتجاه الأول (صورة → نص)**: لكل صف i (صورة)، نطبّق softmax عبر الأعمدة (كل النصوص المرشحة)، ونريد أن يكون الاحتمال الأعلى عند j = i:


> **$\mathcal{L}_{image \to text} = - (1) / (N)\sum_{i=1}^{N}\log(\exp(S_{ii})) / (\sum_{j=1}^{N}\exp(S_{ij}))$**


**الاتجاه الثاني (نص → صورة)**: بالمثل، لكل عمود j (نص)، نطبّق softmax عبر الصفوف:


> **$\mathcal{L}_{text \to image} = - (1) / (N)\sum_{j=1}^{N}\log(\exp(S_{jj})) / (\sum_{i=1}^{N}\exp(S_{ij}))$**


والخسارة النهائية هي المتوسط:


> **$\mathcal{L}_{CLIP} = (1) / (2)(\mathcal{L}_{image \to text} + \mathcal{L}_{text \to image})$**


**لماذا التناظر مهم؟** لأن النموذج يجب أن يكون جيدًا في كلا الاتجاهين: "أعطني أفضل نص لهذه الصورة" و"أعطني أفضل صورة لهذا النص". تحسين اتجاه واحد فقط لا يضمن التحسين في الآخر بسبب عدم تماثل بنية الشبكتين.

#### ج) لماذا حجم الـ Batch بهذا الأهمية؟

في Contrastive Learning، **حجم الـ Batch N يحدد مباشرة عدد السلبيات (Negatives) في كل خطوة تدريب** — لكل مثال موجب، لديك N − 1 مثالًا سلبيًا للتمييز عنه. كلما زاد N، زادت صعوبة المهمة (وبالتالي جودة التمثيلات المتعلّمة، لأن النموذج يُجبَر على تمييزات أدق). هذا هو السبب الذي جعل CLIP الأصلي يُدرَّب بـ **Batch Size يصل إلى 32768** — رقم ضخم يتطلب تقنيات تدريب موزّع متقدمة (سنتطرق لها في فصول LLMOps لاحقًا).

### 🔴 الطبقة الثالثة: تعمّق قابل للتخطي

**مشكلة الذاكرة في Softmax الكبير، وحلّ SigLIP:** حساب Cross-Entropy فوق مصفوفة N × N ضخمة (مع N يصل لعشرات الآلاف) مكلف حسابيًا وذاكريًا، ويتطلب أن تكون كل التمثيلات في نفس الـ Batch على نفس الجهاز (GPU) أو تبادلها عبر الأجهزة (All-Gather) — عنق زجاجة حقيقي في التدريب الموزّع.

ورقة **SigLIP** (Zhai et al., 2023, Google) اقترحت حلًا أبسط: بدلًا من Softmax عبر الصف/العمود بالكامل (الذي يتطلب معرفة كل العناصر الأخرى في الـ Batch لحساب المقام)، استخدم **خسارة Sigmoid ثنائية مستقلة لكل زوج (صورة، نص)**:


> **$\mathcal{L}_{SigLIP} = - (1) / (N)\sum_{i=1}^{N}\sum_{j=1}^{N}\log\sigma(z_{ij} \cdot (S_{ij} - b))$**


حيث $z_{ij} = 1$ إذا كان i = j (زوج صحيح) و$z_{ij} = - 1$ خلاف ذلك، وb انحياز (Bias) قابل للتعلّم. بما أن هذه خسارة **زوجية مستقلة** (لا تتطلب التطبيع عبر الصف/العمود بالكامل كـ Softmax)، يمكن توزيعها بسهولة أكبر عبر الأجهزة دون الحاجة لتبادل كامل التمثيلات، مما يسمح بـ Batch Sizes أكبر وتدريب أكفأ ذاكريًا. تجريبيًا، SigLIP يُنافس CLIP بل يتفوق عليه أحيانًا خصوصًا عند أحجام Batch أصغر.

---

## 4. مثال محلول End-to-End

لنبنِ CLIP مصغّرًا من الصفر، ونُدرّبه على مجموعة بيانات بسيطة (صور من Fashion-MNIST مع أوصاف نصية مُولَّدة من فئاتها)، ثم نختبر قدرته على **Zero-Shot Classification**.

```python
"""
CLIP مصغّر من الصفر — تدريب تبايني (Contrastive) بين صور ونصوص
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

# أسماء فئات Fashion-MNIST — ستكون "المفردات" النصية لدينا
CLASS_NAMES = [
    "تي شيرت", "بنطال", "بلوفر", "فستان", "معطف",
    "صندل", "قميص", "حذاء رياضي", "حقيبة", "حذاء كاحل",
]

# قاموس حروف بسيط لترميز النصوص العربية حرفيًا (توضيحي وبسيط للتجربة)
VOCAB = sorted(set("".join(CLASS_NAMES) + " صورةهذهمنفئة"))
CHAR_TO_ID = {ch: i + 1 for i, ch in enumerate(VOCAB)}  # 0 محجوز للـ padding
VOCAB_SIZE = len(VOCAB) + 1
MAX_TEXT_LEN = 24


def encode_text(text: str) -> torch.Tensor:
    ids = [CHAR_TO_ID.get(ch, 0) for ch in text[:MAX_TEXT_LEN]]
    ids += [0] * (MAX_TEXT_LEN - len(ids))
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------
# 1) مجموعة بيانات (صورة، نص) مبنية من Fashion-MNIST
# ---------------------------------------------------------------------
class ImageTextDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        caption = f"صورة من فئة {CLASS_NAMES[label]}"
        text_ids = encode_text(caption)
        return image, text_ids, label


# ---------------------------------------------------------------------
# 2) مشفّر الصور (Image Encoder) — CNN بسيط (بديل مبسّط عن ViT)
# ---------------------------------------------------------------------
class ImageEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(128, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.conv_layers(images).flatten(1)
        return self.projection(features)


# ---------------------------------------------------------------------
# 3) مشفّر النصوص (Text Encoder) — Transformer نصي بسيط
# ---------------------------------------------------------------------
class TextEncoder(nn.Module):
    def __init__(
        self, vocab_size: int, embed_dim: int = 128, num_heads: int = 4, depth: int = 2
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, MAX_TEXT_LEN, embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        padding_mask = text_ids == 0
        x = self.token_embedding(text_ids) + self.position_embedding
        x = self.encoder(x, src_key_padding_mask=padding_mask)

        # استخلاص تمثيل أول رمز غير محشو كـ "ملخّص" للجملة (مشابه لـ [EOS] pooling)
        lengths = (~padding_mask).sum(dim=1) - 1
        lengths = lengths.clamp(min=0)
        pooled = x[torch.arange(x.size(0)), lengths]
        return self.projection(pooled)


# ---------------------------------------------------------------------
# 4) نموذج CLIP الكامل
# ---------------------------------------------------------------------
class MiniCLIP(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim)
        # معامل درجة الحرارة القابل للتعلّم — يبدأ بما يوافق 1/0.07 كما في CLIP الأصلي
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        features = self.image_encoder(images)
        return F.normalize(features, dim=-1)

    def encode_text(self, text_ids: torch.Tensor) -> torch.Tensor:
        features = self.text_encoder(text_ids)
        return F.normalize(features, dim=-1)

    def forward(self, images: torch.Tensor, text_ids: torch.Tensor):
        image_features = self.encode_image(images)
        text_features = self.encode_text(text_ids)

        # تقييد logit_scale لتفادي الانفجار العددي (كما في CLIP الأصلي، يُقيَّد بـ 100)
        logit_scale = self.logit_scale.exp().clamp(max=100.0)

        # مصفوفة التشابه N x N
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()
        return logits_per_image, logits_per_text


# ---------------------------------------------------------------------
# 5) دالة خسارة CLIP التبايني المتناظر (Symmetric InfoNCE)
# ---------------------------------------------------------------------
def clip_loss(logits_per_image: torch.Tensor, logits_per_text: torch.Tensor) -> torch.Tensor:
    batch_size = logits_per_image.size(0)
    # العلامات الصحيحة هي ببساطة القطر: العنصر i يطابق العنصر i
    ground_truth = torch.arange(batch_size, device=logits_per_image.device)

    loss_image_to_text = F.cross_entropy(logits_per_image, ground_truth)
    loss_text_to_image = F.cross_entropy(logits_per_text, ground_truth)

    return (loss_image_to_text + loss_text_to_image) / 2.0


# ---------------------------------------------------------------------
# 6) حلقة التدريب
# ---------------------------------------------------------------------
def train_clip(model: nn.Module, train_loader: DataLoader, num_epochs: int = 10):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, text_ids, _ in train_loader:
            images, text_ids = images.to(device), text_ids.to(device)

            optimizer.zero_grad()
            logits_per_image, logits_per_text = model(images, text_ids)
            loss = clip_loss(logits_per_image, logits_per_text)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # تقييد logit_scale يدويًا بعد كل خطوة (ممارسة قياسية في CLIP)
            with torch.no_grad():
                model.logit_scale.clamp_(max=math.log(100.0))

            running_loss += loss.item()

        scheduler.step()
        print(f"Epoch {epoch+1:02d}/{num_epochs} | Loss: {running_loss/len(train_loader):.4f}")


# ---------------------------------------------------------------------
# 7) الاستدلال: Zero-Shot Classification
# ---------------------------------------------------------------------
@torch.no_grad()
def zero_shot_classify(model: MiniCLIP, images: torch.Tensor, class_names: list[str]) -> torch.Tensor:
    """
    صنّف صورًا دون أي تدريب إضافي: حوّل كل فئة إلى جملة نصية،
    قارن تمثيل كل صورة بتمثيل كل جملة، واختر الأعلى تشابهًا.
    """
    model.eval()
    prompts = [f"صورة من فئة {name}" for name in class_names]
    text_ids = torch.stack([encode_text(p) for p in prompts]).to(device)

    text_features = model.encode_text(text_ids)        # [num_classes, D]
    image_features = model.encode_image(images.to(device))  # [B, D]

    similarity = image_features @ text_features.t()     # [B, num_classes]
    predictions = similarity.argmax(dim=-1)
    return predictions


# ---------------------------------------------------------------------
# 8) التشغيل الكامل
# ---------------------------------------------------------------------
if __name__ == "__main__":
    transform = T.Compose([T.ToTensor()])

    train_base = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_base = torchvision.datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_dataset = ImageTextDataset(train_base)
    test_dataset = ImageTextDataset(test_base)

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True, num_workers=2, drop_last=True
    )

    model = MiniCLIP(vocab_size=VOCAB_SIZE, embed_dim=128)
    train_clip(model, train_loader, num_epochs=10)

    # تقييم Zero-Shot على مجموعة الاختبار
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    correct, total = 0, 0
    for images, _, labels in test_loader:
        predictions = zero_shot_classify(model, images, CLASS_NAMES)
        correct += (predictions.cpu() == labels).sum().item()
        total += labels.size(0)

    print(f"\nدقة Zero-Shot Classification: {correct/total:.2%}")
```

**استخدام CLIP الحقيقي المُدرَّب مسبقًا في الإنتاج** (عبر مكتبة `transformers` أو `open_clip`):

```python
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

image = Image.open("cat.jpg")
candidate_labels = ["a photo of a cat", "a photo of a dog", "a photo of a car"]

inputs = processor(
    text=candidate_labels, images=image, return_tensors="pt", padding=True
)
outputs = model(**inputs)

# logits_per_image: [1, num_labels] -> التشابه بين الصورة وكل نص مرشح
probs = outputs.logits_per_image.softmax(dim=1)
for label, prob in zip(candidate_labels, probs[0].tolist()):
    print(f"{label}: {prob:.2%}")
```

هذا بالضبط ما يُستخدم خلف الكواليس في أنظمة Moderation للمحتوى، بحث الصور الدلالي، وكطبقة "عين" في أنظمة Multimodal أكبر مثل LLaVA التي سنتناولها لاحقًا.

---

## 5. 💡 نصائح وحيل عملية

- **حجم الـ Batch أهم معيار تدريبي في Contrastive Learning**: إذا توفرت لك ذاكرة GPU، استخدم أكبر Batch ممكن — كل سلبية إضافية في الـ Batch تُحسّن جودة التمثيلات المتعلَّمة. إن كانت ذاكرتك محدودة، استخدم Gradient Accumulation أو تقنيات مثل Memory Bank (من MoCo) لمحاكاة Batch أكبر منطقيًا.
- **لا تنسَ تقييد `logit_scale`**: بدون `clamp`، قد ينفجر هذا المعامل القابل للتعلّم أثناء التدريب ويُفسد الاستقرار العددي للـ softmax بالكامل.
- **لصياغة Prompts فعّالة في Zero-Shot Classification**، لاحظ أن CLIP الأصلي استخدم **قوالب متعددة** لكل فئة ثم جمع متوسط تمثيلاتها (مثل: "صورة {}", "صورة واضحة لـ {}", "رسم توضيحي لـ {}") — هذا يُحسّن الدقة بشكل ملحوظ مقارنة بقالب واحد ثابت (تقنية تُسمى **Prompt Ensembling**).
- **عند استخدام CLIP كطبقة تمثيل (Feature Extractor) لنظام أكبر**، استخدم تمثيلات ما **قبل** التطبيع L2 النهائي أحيانًا إذا أردت الحفاظ على معلومات الحجم (Magnitude)، أو التمثيلات المطبّعة إذا كنت تحتاج فقط التشابه الاتجاهي.
- **احذر من الانحياز المُضمَّن في بيانات الإنترنت**: بما أن CLIP يتعلّم من نصوص وصور الإنترنت الخام بلا تنقية بشرية صارمة، فهو يرث انحيازات اجتماعية وثقافية موجودة في تلك البيانات — ضروري اختباره بعناية قبل استخدامه في تطبيقات حساسة (توظيف، تعرف على الوجوه، إلخ).
- **للتطبيقات العربية أو متعددة اللغات**، ابحث عن نسخ CLIP مدرَّبة متعددة اللغات (مثل `M-CLIP` أو `AltCLIP`) بدلًا من الاعتماد على CLIP الإنجليزي الأصلي مع ترجمة آلية للنصوص — الترجمة تفقد فروقًا دلالية مهمة.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| نسيان تطبيق L2 Normalization على التمثيلات قبل حساب التشابه | التشابه يصبح حاصل ضرب نقطي عاديًا (يتأثر بحجم المتجه لا اتجاهه فقط) بدل Cosine Similarity النظيف | طبّق `F.normalize(x, dim=-1)` دائمًا على كلا التمثيلين قبل الضرب النقطي |
| استخدام Batch Size صغير جدًا (أقل من 64) في تدريب Contrastive من الصفر | عدد السلبيات قليل جدًا، فالمهمة التمييزية سهلة جدًا والتمثيلات المتعلَّمة ضعيفة | استخدم أكبر Batch ممكن، أو ابدأ من نموذج CLIP مُدرَّب مسبقًا بدل التدريب من الصفر |
| الخلط بين `logits_per_image` و`logits_per_text` عند حساب الخسارة | يُنتج تدريبًا غير متماثل أو أخطاء في الشكل (Shape Mismatch) بصمت | تذكّر: `logits_per_text = logits_per_image.transpose()` دائمًا بسبب تناظر التشابه |
| توقّع أن CLIP "يفهم" العلاقات المكانية الدقيقة أو العدّ (كم عدد الكائنات في الصورة) | CLIP يتعلّم تشابهًا دلاليًا عامًا من أوصاف نصية خام، وليس فهمًا تركيبيًا دقيقًا (Compositional Reasoning) | لا تعتمد على CLIP وحده لمهام تتطلب فهمًا دقيقًا للعلاقات المكانية أو العدّ — استخدم نماذج Multimodal أكثر تطورًا (VQA متخصصة) |
| استخدام نفس الـ Encoder (الشبكة) لكل من الصورة والنص دون طبقة إسقاط منفصلة | البعدان الناتجان من الشبكتين قد لا يتطابقان، أو الفضاءان قد لا يتوحّدان بشكل صحيح | استخدم طبقة Linear Projection منفصلة لكل برج تُسقط كلا التمثيلين لنفس البُعد المشترك |
| الاعتماد الكامل على CLIP للتصنيف في مجال متخصص جدًا (طبي، فلكي) بدون Fine-tuning | CLIP دُرِّب على بيانات إنترنت عامة، وقد لا يعرف مصطلحات أو تمييزات بصرية دقيقة في مجالات متخصصة | ضبط دقيق (Fine-tune) إضافي على بيانات المجال، أو استخدام نسخ متخصصة (BiomedCLIP مثلًا) |

---

## 7. ⚖️ جدول مقارنة

| المعيار | التصنيف التقليدي (Supervised) | CLIP (Contrastive) |
|---|---|---|
| **الحاجة لتسميات بشرية دقيقة** | عالية (كل صورة تحتاج فئة محددة مُعتمدة) | منخفضة (نص وصفي طبيعي من الإنترنت يكفي) |
| **القدرة على التعميم لفئات جديدة** | معدومة بدون إعادة تدريب الرأس | ممتازة (Zero-Shot عبر أي وصف نصي جديد) |
| **حجم البيانات اللازم** | عشرات الآلاف-ملايين (حسب المهمة) | مئات الملايين (للتدريب من الصفر) |
| **المرونة في المهام** | مهمة واحدة محددة سلفًا | متعدد الاستخدامات (تصنيف، بحث، أساس لأنظمة أخرى) |
| **تكلفة التدريب** | أقل نسبيًا | عالية جدًا (Batch ضخم، بيانات هائلة) |
| **الدقة على مهمة محددة ضيقة جدًا (In-Domain)** | أعلى عادة (إذا توفرت بيانات مُسمّاة كافية) | جيدة لكن قد تحتاج Fine-tuning لتضاهي النموذج المتخصص |

| المعيار | CLIP (Softmax Contrastive) | SigLIP (Sigmoid Contrastive) |
|---|---|---|
| **دالة الخسارة** | Cross-Entropy عبر الصف/العمود الكامل | Sigmoid ثنائي مستقل لكل زوج |
| **الحاجة لتبادل التمثيلات الكاملة عبر الأجهزة** | نعم (All-Gather مكلف) | أقل اعتمادًا (قابل للتوزيع بكفاءة أكبر) |
| **الأداء عند Batch صغير نسبيًا** | يتراجع بوضوح | أكثر استقرارًا |
| **تعقيد التطبيق** | معياري ومعروف جيدًا | أبسط قليلًا من ناحية التوزيع |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] طبّعت (L2 Normalize) كل من تمثيل الصورة وتمثيل النص قبل حساب أي تشابه.
- [ ] استخدمت معامل `logit_scale` قابل للتعلّم مع تقييد أعلى حد لمنع الانفجار العددي.
- [ ] تأكدت من حساب الخسارة بشكل متناظر (كلا الاتجاهين: صورة→نص ونص→صورة).
- [ ] استخدمت أكبر Batch Size ممكن ضمن حدود الذاكرة المتاحة.
- [ ] إن كان حجم بياناتي محدودًا، بدأت من نموذج CLIP مُدرَّب مسبقًا بدل التدريب من الصفر.
- [ ] استخدمت Prompt Ensembling (قوالب نصية متعددة) عند القيام بـ Zero-Shot Classification لتحسين الدقة.
- [ ] اختبرت النموذج بحثًا عن انحيازات محتملة قبل نشره في تطبيق حساس.
- [ ] تحققت من ملاءمة اللغة (عربي/إنجليزي/متعدد اللغات) لنموذج CLIP المُستخدم بناءً على حالة الاستخدام الفعلية.

---

## 9. 🎯 أسئلة مقابلات

**س1: اشرح كيف تعمل Contrastive Loss في CLIP خطوة بخطوة.**

> في كل Batch بحجم N، نحسب تمثيلات مطبّعة لكل الصور وكل النصوص، ثم نبني مصفوفة تشابه N × N عبر الضرب النقطي بين كل زوج صورة-نص، مضروبة بمعامل درجة حرارة قابل للتعلّم. القطر يمثّل الأزواج الصحيحة (صورة مع نصها الحقيقي)، والعناصر الأخرى في نفس الصف/العمود تمثّل سلبيات. نطبّق Cross-Entropy في اتجاهين: أولًا نعتبر كل صف توزيعًا احتماليًا عبر الأعمدة (هل يستطيع النموذج اختيار النص الصحيح من بين كل النصوص؟)، وثانيًا نعتبر كل عمود توزيعًا عبر الصفوف (العكس). الخسارة النهائية هي متوسط الاتجاهين، مما يضمن تدريبًا متوازنًا في كلا الاتجاهين.

**س2: لماذا تحتاج CLIP حجم Batch كبيرًا جدًا للتدريب بفعالية؟**

> لأن حجم الـ Batch يحدد مباشرة عدد الأمثلة السلبية (Negatives) المتاحة لكل مثال موجب في كل خطوة تدريب. كلما زاد عدد السلبيات، أصبحت مهمة التمييز أصعب وأكثر دقة، مما يدفع النموذج لتعلّم تمثيلات أكثر تمييزًا ودقة دلاليًا. Batch صغير يعني مهمة سهلة جدًا (تمييز بين عدد قليل من الخيارات) فلا يضطر النموذج لتعلّم تفاصيل دقيقة.

**س3: كيف يُمكِّن CLIP التصنيف بدون تدريب إضافي (Zero-Shot)، بينما نموذج تصنيف تقليدي لا يستطيع ذلك؟**

> لأن CLIP لا يتعلّم فئات ثابتة مُحدَّدة سلفًا برأس تصنيفي مُخصَّص، بل يتعلّم **فضاء تمثيل مشترك** مرن بين أي نص وأي صورة. عند الاستدلال، نحوّل كل فئة مرشحة إلى جملة نصية طبيعية (مثل "صورة قطة")، نحصل على تمثيلها عبر Text Encoder، ثم نقارنها بتمثيل الصورة عبر تشابه جيب التمام — الفئة ذات أعلى تشابه هي التنبؤ. بما أن هذه العملية لا تتطلب أي تدريب إضافي أو تعديل أوزان، يمكن تغيير مجموعة الفئات المرشحة ديناميكيًا وقت الاستدلال بلا أي قيد.

**س4: ما الفرق بين CLIP وSigLIP من الناحية الرياضية، وما الفائدة العملية لهذا الفرق؟**

> CLIP يستخدم Softmax Cross-Entropy، حيث يحتاج حساب مقام التوزيع الاحتمالي لكل صف/عمود معرفة **كل** التمثيلات الأخرى في الـ Batch في آن واحد — يتطلب هذا تبادلًا كاملًا للتمثيلات عبر كل الأجهزة (All-Gather) في التدريب الموزّع، وهو مكلف ذاكريًا وحسابيًا. SigLIP يستبدل هذا بخسارة Sigmoid **ثنائية ومستقلة لكل زوج (i,j)** على حدة (هل هذا الزوج صحيح أم خاطئ؟)، دون الحاجة لتطبيع عبر الصف/العمود الكامل. هذا يجعل SigLIP أكثر قابلية للتوزيع بكفاءة، ويسمح بالتدريب بـ Batch Sizes أكبر وبموارد ذاكرة أقل، مع أداء تجريبي منافس أو أفضل من CLIP التقليدي.

**س5: ما حدود CLIP الأساسية التي يجب مراعاتها قبل اعتماده في منتج حقيقي؟**

> أولًا، CLIP يتعلّم تشابهًا دلاليًا عامًا من أوصاف نصية خام من الإنترنت، وليس فهمًا تركيبيًا دقيقًا — فهو ضعيف نسبيًا في مهام تتطلب فهم العلاقات المكانية الدقيقة أو العدّ الدقيق للكائنات. ثانيًا، يرث الانحيازات الاجتماعية والثقافية الموجودة في بيانات الإنترنت التي دُرِّب عليها، مما يستوجب اختبارًا دقيقًا قبل استخدامه في سياقات حساسة. ثالثًا، أداؤه في المجالات المتخصصة جدًا (طبي، علمي دقيق) محدود ما لم يُضبط دقيقًا على بيانات ذلك المجال تحديدًا.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المشروع**: ابنِ محرّك **بحث صور دلالي (Semantic Image Search Engine)** باستخدام نموذج CLIP مُدرَّب مسبقًا من `transformers`:

```python
def build_image_index(image_paths: list[str], model, processor) -> torch.Tensor:
    """
    مرّر كل الصور عبر Image Encoder، استخرج تمثيلاتها المطبّعة،
    واحفظها في مصفوفة فهرس واحدة [num_images, embed_dim].
    """
    ...

def search_by_text(query: str, image_index: torch.Tensor, image_paths: list[str],
                    model, processor, top_k: int = 5) -> list[tuple[str, float]]:
    """
    حوّل الاستعلام النصي إلى تمثيل، احسب التشابه مع كل الصور المفهرسة،
    أعد أفضل top_k صورة مع درجة تشابهها.
    """
    ...
```

اختبر محرّكك على مجموعة من 100-200 صورة متنوعة (يمكنك استخدام مجموعة فرعية من COCO أو صورك الخاصة)، وجرّب استعلامات نصية متنوعة الدقة ("كلب على الشاطئ"، "غروب الشمس فوق الجبال"، "شخص يرتدي قبعة حمراء") — راقب أين ينجح البحث الدلالي وأين يُخطئ.

**تحدٍّ إضافي للمتقدمين**: نفّذ **SigLIP Loss من الصفر** بدلًا من CLIP Loss التقليدي في مشروع `MiniCLIP` الذي بنيناه في هذا الفصل، وقارن منحنى التقارب (Convergence) بين الاثنين على نفس البيانات ونفس حجم الـ Batch. هل تلاحظ استقرارًا أفضل مع SigLIP عند تقليل حجم الـ Batch تدريجيًا (مثلًا من 256 إلى 32)؟

---

## 11. 🔗 الجسر إلى الفصل التالي

الآن أصبح لدينا نموذج يفهم العلاقة الدلالية بين الصور والنصوص — يستطيع البحث، التصنيف Zero-Shot، وربط المفاهيم البصرية باللغوية في فضاء رياضي واحد. لكن CLIP له حدود واضحة: هو **نموذج فهم وتمييز (Discriminative)**، يستطيع أن يخبرك "أي نص يطابق هذه الصورة من بين خيارات معطاة" — لكنه **لا يستطيع توليد وصف نصي حر** لصورة جديدة كليًا، ولا يستطيع الإجابة عن سؤال مفتوح مثل "ماذا يحدث في هذه الصورة بالتفصيل؟"

السؤال الطبيعي التالي: كيف نأخذ قدرة "الرؤية" التي بنيناها (ViT وCLIP) وندمجها مع قدرة "الكلام الحر والاستدلال" التي بنيناها طوال هذا الكتاب في نموذج اللغة الكبير؟ كيف نجعل LLM **يرى فعليًا** ما تحتويه صورة، ثم يستخدم كامل قدراته اللغوية والاستدلالية ليصف، يحلّل، أو يجيب عن أسئلة حولها؟

هذا بالضبط ما تحلّه معماريات **Vision-Language Models (VLMs)** مثل **LLaVA**، **Flamingo**، و**BLIP-2** — بربط مشفّر الرؤية (الذي بنيناه للتو) بنموذج لغوي كبير جاهز عبر طبقة "جسر" ذكية تُترجم التمثيلات البصرية إلى "لغة" يفهمها الـ LLM مباشرة.

🎬 في الفصل القادم، سنفكّك هذا الجسر المعماري قطعة قطعة، ونكتشف كيف يستطيع نموذج لغوي، بلا أي تعديل جذري في بنيته الأساسية، أن "يقرأ" تمثيلات بصرية كأنها مجرد كلمات إضافية في سياقه.

---

## 12. 📚 مراجع للتعمّق

- **Radford, A., Kim, J. W., Hallacy, C., et al. (2021). "Learning Transferable Visual Models From Natural Language Supervision."** *ICML 2021*. — الورقة الأصلية لـ CLIP من OpenAI، تحتوي كل التفاصيل المعمارية والتجريبية بما فيها مقارنات Zero-Shot الشاملة عبر عشرات مجموعات البيانات.
- **Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). "Sigmoid Loss for Language Image Pre-Training."** (SigLIP) — بديل الخسارة الأكثر كفاءة ذاكريًا والقابل للتوسّع بشكل أفضل، من Google DeepMind.
- **مصدر إضافي عملي**: مكتبة `open_clip` مفتوحة المصدر (LAION) — تحتوي تطبيقات مُعاد إنتاجها بدقة لـ CLIP وSigLIP مع أوزان مُدرَّبة مسبقًا على بيانات مفتوحة (LAION-5B)، وأدوات تدريب جاهزة لإعادة إنتاج التجارب أو الضبط الدقيق على بيانات مخصصة.

======================================================================================================================================================

---

- **تجربة Python:** [`chapter_40.py`](../../../book_code/examples/chapters/chapter_40.py)
- **دفتر تفاعلي:** [`chapter_40.ipynb`](../../../book_code/notebooks/chapters/chapter_40.ipynb)
