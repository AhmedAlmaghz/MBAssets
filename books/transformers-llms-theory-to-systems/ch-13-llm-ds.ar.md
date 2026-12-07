## الفصل 13: بناء Tokenizer وتجهيز البيانات بعمق — المطبخ الخفي الذي يحدد جودة النموذج

## افتتاحية: حكاية الطاهي الذي غيّر وصفة الحساء فأنقذ المطعم

في أحد المطاعم، كان الطاهي الرئيسي يصرخ كل صباح: "الخضار سيئة! الطماطم ليست طازجة!". اشترى المطعم أفخر أنواع الطماطم، لكن الحساء بقي بلا طعم. جاء طاهٍ شاب، ولم يغيّر الطماطم. غيّر **طريقة تقطيعها**: بدلًا من تقطيع عشوائي، قطعها إلى مكعبات متساوية، وأزال السيقان، ووازن بين الحموضة والحلاوة. الحساء تغيّر تمامًا. المشكلة لم تكن في المكونات، بل في **التحضير**.

النموذج اللغوي يشبه ذلك الحساء. يمكنك أن تملك أفضل معمارية (MiniGPT بنمط LLaMA)، وأفضل GPU، وأفضل حلقة تدريب. لكن إذا كانت **بياناتك سيئة التحضير**، فالنموذج سيكون سيئًا. والتحضير يبدأ من **الترميز (Tokenization)** و**التطبيع (Normalization)**، ويمتد إلى **تجميع التسلسلات (Packing)** و**إدارة DataLoader**. هذه ليست "خطوات ما قبل المعالجة". إنها **قرارات معمارية** تحدد التكلفة، والسياق الفعلي، وجودة التعلم.

في هذا الفصل، سنبني **خط أنابيب بيانات كاملًا**، بالكود، من النص الخام إلى الدفعة الجاهزة لـ GPU. سنبدأ بالتطبيع العربي، ثم تدريب Tokenizer، ثم قياس كفاءته، ثم تجميع التسلسلات دون تقطيعها عبثًا، ثم بناء DataLoader لا يخنق GPU، وأخيرًا حماية مجموعة الاختبار من التسريب. كل خطوة مصحوبة بكود كامل، ونصائح، وتحذيرات، وأخطاء شائعة.

## 13.1 التطبيع العربي: عندما تتغير الكلمة دون أن تدري

### لماذا التطبيع ضروري للعربية تحديدًا؟

العربية ليست مجرد لغة أخرى. لها خصائص تجعل الترميز بلا تطبيع **مكلفًا وصاخبًا**:

1. **الهمزات**: "أ" (همزة فوق الألف)، "إ" (همزة تحت الألف)، "آ" (ألف ممدودة)، "ا" (ألف مجردة). الكلمة نفسها قد تُكتب بأشكال مختلفة. إذا لم تُوحَّد، فكل شكل يستهلك وحدة مختلفة، وتُهدر مساحة المفردات.
2. **التشكيل**: الفتحة، الضمة، الكسرة، السكون، الشدة، التنوين. النص المشكول يستهلك وحدات أكثر بكثير. ومعظم النصوص غير مشكولة، لكن بعضها مشكول جزئيًا. هذا التنوع يشتت النموذج.
3. **التاء المربوطة والهاء**: "ة" و"ه" قد تُستخدم بشكل متبادل في بعض الكتابات.
4. **التطويل (الكشيدة)**: حرف `ـ` يُستخدم لتمديد النص جماليًا، ولا يحمل معنى.
5. **الأرقام العربية-الهندية**: "٠١٢٣" مقابل "0123". إذا لم تُوحَّد، فالنموذج يتعامل معهما كرموز مختلفة.

دراسة AraToken (2025) أظهرت أن تطبيع النص العربي قبل الترميز يقلل **الخصوبة (Fertility)** — عدد الوحدات لكل كلمة — بنسبة **8–9%** عبر جميع الخوارزميات. ومع SentencePiece Unigram، وصلت الخصوبة إلى **1.199** وحدة/كلمة، مقابل **1.35** بدون تطبيع. هذا فرق هائل في التكلفة والسياق.

> **تشبيه**: تخيل أنك تكتب كلمة "أحمد" بأربع طرق: "أحمد"، "إحمد"، "آحمد"، "احمد". بدون تطبيع، النموذج يرى أربع كلمات مختلفة. مع التطبيع، يراها كلمة واحدة، ويتعلم تمثيلًا أفضل.

### 13.1.1 كود: دالة تطبيع عربي شاملة

````python
import re
import unicodedata

def normalize_arabic(
    text: str,
    unify_alef: bool = True,
    unify_teh_marbuta: bool = True,
    remove_diacritics: bool = True,
    remove_tatweel: bool = True,
    normalize_numerals: bool = True,
) -> str:
    """
    تطبيع النص العربي بشكل متسق.
    """
    if not text:
        return text

    # 1. تطبيع Unicode NFKC (يوحد الأشكال المركبة)
    text = unicodedata.normalize("NFKC", text)

    # 2. إزالة التطويل
    if remove_tatweel:
        text = re.sub(r"\u0640", "", text)

    # 3. إزالة التشكيل
    if remove_diacritics:
        # harakat: fatha, damma, kasra, sukun, shadda, tanwin
        text = re.sub(r"[\u064B-\u0652]", "", text)

    # 4. توحيد الهمزات
    if unify_alef:
        text = re.sub(r"[إأآٱ]", "ا", text)
        # الهمزة على واو/ياء (مثل: مسئول -> مسؤول)
        text = text.replace("ئ", "ء").replace("ؤ", "ء")
        # الهمزة المفردة تبقى
        text = text.replace("ء", "ء")  # لا تغيير، لكن للتوضيح

    # 5. توحيد التاء المربوطة
    if unify_teh_marbuta:
        text = text.replace("ة", "ه")

    # 6. توحيد الأرقام العربية-الهندية
    if normalize_numerals:
        arabic_indic = "٠١٢٣٤٥٦٧٨٩"
        western = "0123456789"
        trans = str.maketrans(arabic_indic, western)
        text = text.translate(trans)

    # 7. إزالة علامات الترقيم العربية الخاصة وتحويلها
    text = text.replace("؟", "?").replace("؛", ";").replace("،", ",")

    # 8. توحيد المسافات
    text = re.sub(r"\s+", " ", text).strip()

    return text

# اختبار
samples = [
    "إِنَّ الْحَمْدَ لِلَّهِ",
    "مسئولية",
    "أحمد في المدرسة",
    "الطالبُ مجتهدٌ",
]
for s in samples:
    print(f"Original: {s}")
    print(f"Normalized: {normalize_arabic(s)}")
    print()
````

> **تحذير**: التطبيع المفرط قد يمحو معلومات حاسمة. مثلًا، توحيد "ة" إلى "ه" قد يخلط بين كلمات مختلفة في بعض السياقات. في الترجمة أو التحليل النحوي، قد تحتاج إلى الحفاظ على التمييز. **اختر ما يناسب مهمتك، وطبّقه بشكل متسق في التدريب والاستدلال**.

> **نصيحة**: لا تطبق التطبيع بعد الترميز. طبّقه **قبل** الترميز، لأن الترميز يعتمد على توزيع الأحرف. وإذا طبقت تطبيعًا مختلفًا في الاستدلال، فستحصل على تمثيلات مختلفة.

## 13.2 تدريب Tokenizer: من الخوارزمية إلى المفردات

### 13.2.1 اختيار الخوارزمية: BPE أم Unigram أم WordPiece؟

| الخوارزمية | مبدأ الدمج | متى تختارها | ملاحظات |
| --- | --- | --- | --- |
| **BPE** | دمج أكثر الأزواج تكرارًا | عامة، متينة | تعمل جيدًا مع `tokenizers`، سريعة |
| **WordPiece** | دمج يعظم الاحتمالية | نماذج BERT | تحتاج إلى `##` للوحدات الداخلية |
| **Unigram** | حذف الوحدات الأقل فائدة من مفردات كبيرة | عندما تريد تقسيمات احتمالية متعددة | أفضل للغات ذات الصرف الغني (كما في AraToken) |

دراسة AraToken وجدت أن **SentencePiece Unigram** يتفوق على BPE وWordPiece في الخصوبة ومعدل الضغط للعربية. لكن BPE لا يزال خيارًا قويًا وسريعًا. إذا كنت تريد أفضل نتيجة للعربية، جرّب Unigram.

### 13.2.2 كود: تدريب BPE باستخدام `tokenizers` (HuggingFace)

سنستخدم `ByteLevelBPETokenizer` لضمان تمثيل أي رمز (لا `<unk>`). هذا هو النهج الشائع في النماذج الحديثة.

````python
from tokenizers import ByteLevelBPETokenizer
from datasets import load_dataset
from itertools import islice
from tqdm import tqdm

def train_bpe_tokenizer(
    texts,
    vocab_size=32000,
    min_frequency=2,
    save_prefix="arabic_bpe",
):
    """
    تدريب Byte-Level BPE على نصوص عربية (أو مختلطة).
    """
    tokenizer = ByteLevelBPETokenizer()

    def corpus_iterator():
        for text in texts:
            if text and text.strip():
                yield text

    tokenizer.train_from_iterator(
        corpus_iterator(),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=True,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )

    tokenizer.save_model(".", save_prefix)
    print(f"Saved: {save_prefix}-vocab.json, {save_prefix}-merges.txt")
    return tokenizer

# مثال: تحميل بيانات عربية (استبدل بالمصدر الخاص بك)
def load_arabic_texts(limit=100_000):
    ds = load_dataset(
        "wikimedia/wikipedia", "20231101.ar",
        split="train", streaming=True
    )
    texts = []
    for item in tqdm(islice(ds, limit), total=limit):
        text = normalize_arabic(item["text"])
        if len(text) > 50:
            texts.append(text)
    return texts

texts = load_arabic_texts(limit=50_000)
tokenizer = train_bpe_tokenizer(texts, vocab_size=32_000)
````

> **نصيحة**: إذا كانت بياناتك **ثنائية اللغة** (عربي + إنجليزي)، فخلطها في **نفس مجرى التدريب** قبل تعلم الدمجات. دراسة Nawah-BERT أظهرت أن خلط المستندات العربية والإنجليزية واحدًا لواحد يضمن أن كل لغة تحصل على نصيب عادل من المفردات، بدلًا من أن تكون الإنجليزية "فكرة لاحقة".

### 13.2.3 كود: تدريب SentencePiece Unigram (للأداء الأفضل في العربية)

````python
import sentencepiece as spm
import tempfile
import os

def train_sentencepiece_unigram(
    texts,
    vocab_size=32000,
    model_prefix="arabic_sp",
    character_coverage=1.0,
):
    # كتابة النصوص إلى ملف مؤقت (SentencePiece يحتاج إلى ملف)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        for text in texts:
            f.write(text + "\n")
        temp_path = f.name

    try:
        spm.SentencePieceTrainer.train(
            input=temp_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="unigram",       # أو "bpe"
            character_coverage=character_coverage,
            byte_fallback=True,         # لتمثيل أي رمز دون <unk>
            normalization_rule_name="identity",  # نطبع نحن مسبقًا
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        )
        print(f"Saved: {model_prefix}.model, {model_prefix}.vocab")
    finally:
        os.unlink(temp_path)

    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
    return sp

sp = train_sentencepiece_unigram(texts, vocab_size=32_000)
````

> **تحذير**: إذا استخدمت `normalization_rule_name="identity"` (كما هنا)، فتأكد من أنك طبقت التطبيع **قبل** تمرير النص. وإلا، ستُدرَّب الوحدات على نص غير مطبع، وتفقد فوائد التطبيع.

## 13.3 قياس كفاءة الترميز: الأرقام لا تكذب

### 13.3.1 المقاييس الثلاثة الأساسية

| المقياس | التعريف | القيمة المثالية | ماذا تعني؟ |
| --- | --- | --- | --- |
| **Fertility** | عدد الوحدات لكل كلمة | الأقل | كلما قل، كان الترميز أكفأ |
| **Compression Ratio** | عدد الأحرف لكل وحدة | الأعلى | كلما زاد، كانت الوحدة تحمل معلومات أكثر |
| **OOV Rate** | نسبة الكلمات التي تحتوي على `<unk>` | 0% (مع byte-level) | كلما قل، كانت التغطية أفضل |

### 13.3.2 كود: حساب المقاييس

````python
def compute_tokenizer_metrics(texts, tokenizer, is_sp=False):
    """
    tokenizer: إما HuggingFace tokenizer أو SentencePieceProcessor.
    is_sp: True إذا كان SentencePiece.
    """
    total_tokens = 0
    total_words = 0
    total_chars = 0
    oov_count = 0
    total_count = 0

    for text in texts:
        words = text.split()
        if not words:
            continue

        if is_sp:
            ids = tokenizer.encode(text)
            # SentencePiece: unk_id
            oov = sum(1 for i in ids if i == tokenizer.unk_id())
        else:
            encoding = tokenizer.encode(text)
            ids = encoding.ids
            oov = sum(1 for i in ids if i == tokenizer.token_to_id("<unk>"))

        total_tokens += len(ids)
        total_words += len(words)
        total_chars += len(text)
        oov_count += oov
        total_count += 1

    fertility = total_tokens / max(total_words, 1)
    compression = total_chars / max(total_tokens, 1)
    oov_rate = oov_count / max(total_tokens, 1)

    return {
        "fertility": fertility,
        "compression": compression,
        "oov_rate": oov_rate,
        "total_tokens": total_tokens,
        "total_words": total_words,
    }

# مثال
metrics = compute_tokenizer_metrics(texts[:1000], tokenizer)
print(f"Fertility: {metrics['fertility']:.3f} tokens/word")
print(f"Compression: {metrics['compression']:.2f} chars/token")
print(f"OOV rate: {metrics['oov_rate']*100:.2f}%")
````

> **تفسير**: إذا كانت Fertility 1.199 (كما في AraToken بعد التطبيع)، فهذا يعني أن كل كلمة عربية تستهلك ~1.2 وحدة. إذا كانت 2.0، فأنت تستهلك ضعف السياق. بالنسبة للعربية، **1.2–1.5** نطاق جيد. إذا تجاوزت 2.0، فعادةً هناك مشكلة في التطبيع أو حجم المفردات.

## 13.4 تجميع التسلسلات: لا تقطع الجمل عبثًا

### المشكلة: التجميع الساذج يدمر السياق

الطريقة الشائعة هي **concatenation-then-split**: ا concatenate كل المستندات، ثم قسّمها إلى كتل بطول `block_size`. هذا فعال (لا حشو)، لكنه **يقطع المستندات في منتصفها**. النموذج يرى نصف جملة، ثم نصف جملة أخرى من مستند مختلف. هذا يضعف التعلم، ويزيد الهلوسة.

دراسة "Fewer Truncations" أظهرت أن الحفاظ على **اكتمال المستندات** (أو على الأقل حدودها) يحسن الأداء بشكل ملحوظ: **+4.7%** في فهم القراءة، **+16.8%** في اتباع التعليمات، و**-58.3%** في الهلوسة.

> **تشبيه**: تخيل أنك تقرأ رواية، وكل صفحة ممزقة إلى نصفين، والنصف الثاني من صفحة أخرى. ستفقد الحبكة. النموذج أيضًا.

### 13.4.1 الحل الأول: إدارة حدود المستندات (Document Boundaries)

أبسط حل: أضف **رمز فاصل** (`<eos>` أو `</s>`) بين المستندات. عندما تُقطع الكتلة، يعرف النموذج أن هناك مستندًا جديدًا. لكن هذا لا يمنع القطع نفسه.

````python
def build_token_stream(texts, tokenizer, eos_id, is_sp=False):
    """يبني مجرى وحدات مسطحًا مع فواصل بين المستندات."""
    all_ids = []
    for text in texts:
        if is_sp:
            ids = tokenizer.encode(text)
        else:
            ids = tokenizer.encode(text).ids
        all_ids.extend(ids)
        all_ids.append(eos_id)  # فاصل
    return all_ids

def split_into_blocks(ids, block_size):
    """يقسم المجرى إلى كتل متتالية."""
    blocks = []
    for i in range(0, len(ids) - block_size, block_size):
        blocks.append(ids[i : i + block_size])
    return blocks
````

> **نصيحة**: إذا كان المستند أطول من `block_size`، فيجب تقطيعه. لكن إذا كان أقصر، فلا تقطعه. استخدم استراتيجية "لا تقطع المستندات القصيرة".

### 13.4.2 الحل الأفضل: Best-fit Packing (للمستندات القصيرة)

بدلًا من القطع الأعمى، **جمّع** المستندات القصيرة في كتل بحيث لا تُقطع، باستخدام **تحسين تركيبي** (خوارزمية First-Fit-Decreasing مثلًا). هذا يحافظ على اكتمال المستندات، ويحقق نفس كفاءة التجميع.

````python
def best_fit_pack(documents, block_size, eos_id=None):
    """
    documents: قائمة قوائم من معرفات الوحدات (كل مستند قائمة).
    يجمع المستندات القصيرة في كتل دون تقطيعها.
    المستندات الأطول من block_size تُقطع.
    """
    # افصل المستندات الطويلة
    chunks = []
    for doc in documents:
        if len(doc) <= block_size:
            chunks.append(doc)
        else:
            for i in range(0, len(doc), block_size):
                chunks.append(doc[i : i + block_size])

    # رتب تنازليًا حسب الطول (FFD)
    chunks.sort(key=len, reverse=True)

    bins = []  # قائمة الكتل
    for chunk in chunks:
        placed = False
        # ابحث عن كتلة بها مساحة كافية
        for b in bins:
            if len(b) + len(chunk) + (1 if eos_id else 0) <= block_size:
                if eos_id is not None:
                    b.append(eos_id)
                b.extend(chunk)
                placed = True
                break
        if not placed:
            new_bin = []
            if eos_id is not None:
                new_bin.append(eos_id)
            new_bin.extend(chunk)
            bins.append(new_bin)

    return bins
````

> **ملاحظة**: Best-fit Packing يحافظ على اكتمال المستندات، لكنه قد يترك بعض المساحة غير مستخدمة في كل كتلة. هذا مقايضة: سياق أفضل، مقابل كفاءة أقل قليلًا. في الممارسة، الفرق في الكفاءة صغير، والفائدة في الجودة كبيرة.

### 13.4.3 حل متقدم: Sliding Window للمستندات الطويلة

إذا كان المستند أطول من `block_size`، فلا تقطعه قطعًا عشوائيًا. استخدم **نافذة منزلقة** مع تداخل (overlap)، لتحافظ على السياق بين الأجزاء.

````python
def sliding_window_chunks(doc_ids, block_size, stride=None):
    """تقسيم مستند طويل إلى أجزاء متداخلة."""
    stride = stride or block_size // 2
    chunks = []
    for i in range(0, len(doc_ids), stride):
        chunk = doc_ids[i : i + block_size]
        if len(chunk) < block_size // 2 and chunks:
            break  # تجاهل الجزء الأخير الصغير جدًا
        chunks.append(chunk)
        if i + block_size >= len(doc_ids):
            break
    return chunks
````

## 13.5 بناء Dataset وDataLoader فعال

### 13.5.1 Dataset: من الكتل إلى التنسورات

````python
import torch
from torch.utils.data import Dataset, DataLoader

class PackedLMDataset(Dataset):
    def __init__(self, blocks):
        """
        blocks: قائمة قوائم معرفات (كل كتلة بطول block_size تقريبًا).
        """
        self.input_ids = []
        self.target_ids = []

        for block in blocks:
            if len(block) < 2:
                continue
            # إذا كانت الكتلة أقصر من block_size، احشها (أو تجاهلها)
            # هنا نفترض أن كل الكتل بنفس الطول تقريبًا.
            input_chunk = block[:-1]
            target_chunk = block[1:]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
````

> **تحذير**: إذا كانت الكتل بأطوال مختلفة، فستحتاج إلى `collate_fn` مخصص للحشو. هذا يضيف تعقيدًا. من الأفضل توحيد الطول في مرحلة التجميع.

### 13.5.2 DataLoader: لا تخنق GPU

````python
def create_dataloader(blocks, batch_size=8, num_workers=4, pin_memory=True):
    dataset = PackedLMDataset(blocks)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,      # لتحميل البيانات بالتوازي
        pin_memory=pin_memory,        # لتسريع النقل إلى GPU
        drop_last=True,
        persistent_workers=num_workers > 0,  # يحتفظ بالعمال بين الحقب
    )
````

> **نصيحة**: `num_workers` يجب أن يكون **أقل من عدد أنوية CPU**، وليس أكثر. إذا كان لديك 8 أنوية، استخدم 4–6. زيادة `num_workers` أكثر من اللازم تسبب تنافسًا على الموارد، وليس تسريعًا.

> **تحذير**: `pin_memory=True` يفيد فقط إذا كنت تنقل البيانات إلى GPU. إذا كنت على CPU، فلا فائدة. ومع `num_workers=0`، قد لا يعمل `pin_memory` بشكل صحيح.

### 13.5.3 للبيانات الضخمة: Streaming

إذا كانت بياناتك أكبر من ذاكرة RAM، فلا تحملها كلها. استخدم **Dataset تدفقي** (iterable):

````python
from torch.utils.data import IterableDataset

class StreamingLMDataset(IterableDataset):
    def __init__(self, text_iterator, tokenizer, block_size):
        self.text_iterator = text_iterator
        self.tokenizer = tokenizer
        self.block_size = block_size

    def __iter__(self):
        buffer = []
        for text in self.text_iterator:
            ids = self.tokenizer.encode(text).ids
            buffer.extend(ids)
            while len(buffer) >= self.block_size:
                chunk = buffer[: self.block_size]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )
                buffer = buffer[self.block_size :]
````

> **ملاحظة**: مع `IterableDataset`، لا يمكنك استخدام `shuffle=True` مباشرة. تحتاج إلى خلط على مستوى الملفات أو المصادر، وليس العينات.

## 13.6 منع تسريب البيانات: العدو الخفي

### لماذا التسريب خطير؟

تسريب البيانات يعني أن معلومات من مجموعة الاختبار (أو التحقق) تتسرب إلى التدريب. النتيجة: النموذج يبدو ممتازًا في التقييم، لكنه يفشل في الإنتاج. هذا ليس "خطأً صغيرًا". إنه يجعل كل قياساتك مضللة.

### أنواع التسريب في NLP

1. **تكرار العينات**: نفس النص (أو نسخة منه) في التدريب والاختبار.
2. **تسريب المجموعات**: مستندات مرتبطة (نفس المؤلف، نفس الموضوع، نفس المحادثة) موزعة بين التدريب والاختبار.
3. **تسريب زمني**: في البيانات الزمنية، استخدام المستقبل للتنبؤ بالماضي.
4. **تسريب المعالجة**: تطبيع أو ترميز مختلف بين التدريب والاختبار.

### 13.6.1 الحل: التقسيم المجموعي (Grouped Split)

بدلًا من تقسيم عشوائي على مستوى الصف، قسّم على مستوى **المجموعة** (case ID، document family، customer ID). كل مجموعة بالكامل في جانب واحد.

````python
from sklearn.model_selection import GroupShuffleSplit
import hashlib

def grouped_split(texts, groups, test_size=0.15, val_size=0.15, seed=42):
    """
    texts: قائمة النصوص.
    groups: قائمة معرفات المجموعة (نفس الطول).
    """
    # أولًا: افصل الاختبار
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(texts, groups=groups))

    # ثانيًا: افصل التحقق من التدريب
    train_val_texts = [texts[i] for i in train_val_idx]
    train_val_groups = [groups[i] for i in train_val_idx]

    gss_val = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size / (1 - test_size),
        random_state=seed
    )
    train_idx_rel, val_idx_rel = next(
        gss_val.split(train_val_texts, groups=train_val_groups)
    )

    train_idx = [train_val_idx[i] for i in train_idx_rel]
    val_idx = [train_val_idx[i] for i in val_idx_rel]

    return train_idx, val_idx, test_idx
````

> **نصيحة**: إذا لم يكن لديك معرفات مجموعة صريحة، فاستخدم **بصمة النص** (fingerprint) لاكتشاف التكرار. طبّق NFKC، ووحّد الحالة، وأزل المسافات، ثم احسب SHA-256. هذا يكتشف النسخ ذات التغييرات الشكلية.

### 13.6.2 كود: اكتشاف التكرار

````python
import hashlib

def text_fingerprint(text):
    # تطبيع بسيط
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def deduplicate(texts, groups=None):
    seen = set()
    unique_texts = []
    unique_groups = []
    for i, text in enumerate(texts):
        fp = text_fingerprint(text)
        if fp in seen:
            continue
        seen.add(fp)
        unique_texts.append(text)
        if groups:
            unique_groups.append(groups[i])
    return unique_texts, (unique_groups if groups else None)
````

> **تحذير**: اكتشاف التكرار قبل التقسيم، وليس بعده. إذا كررت بعد التقسيم، فقد تزال عينات من التدريب، لكن تبقى نسخها في الاختبار. راجع خط الأنابيب كاملًا.

## 13.7 الأخطاء الشائعة: القائمة السوداء

### 1. التطبيع بعد الترميز

**العرض**: النموذج يرى "أحمد" و"إحمد" كرموز مختلفة، والخصوبة ترتفع.

**الحل**: طبّق التطبيع **قبل** الترميز، وبشكل متسق.

### 2. عدم تطبيع النص في الاستدلال

**العرض**: النتائج مختلفة بين التدريب والاستدلال.

**الحل**: استخدم نفس دالة التطبيع في كل مكان.

### 3. استخدام Tokenizer إنجليزي على العربية دون قياس

**العرض**: 2–2.5 وحدة/كلمة، وسياق فعلي نصف ما تتوقع.

**الحل**: قس `fertility` دائمًا. إذا كان مرتفعًا، درّب Tokenizer خاصًا.

### 4. القطع الأعمى للمستندات

**العرض**: النموذج يهلوس، ويضعف في المهام التي تحتاج إلى سياق كامل.

**الحل**: استخدم `Best-fit Packing` أو على الأقل أضف `eos` بين المستندات.

### 5. `num_workers=0` مع بيانات كبيرة

**العرض**: GPU تنتظر DataLoader، والتدريب بطيء.

**الحل**: استخدم `num_workers=4` (أو أكثر، حسب CPU)، و`pin_memory=True`.

### 6. `num_workers` أكبر من عدد أنوية CPU

**العرض**: تنافس على الموارد، وليس تسريعًا.

**الحل**: `num_workers` ≤ عدد الأنوية - 1.

### 7. تقسيم عشوائي دون مراعاة المجموعات

**العرض**: أداء اختبار مرتفع، لكن فشل في الإنتاج.

**الحل**: استخدم `GroupShuffleSplit` مع معرفات المجموعة.

### 8. عدم إزالة التكرار قبل التقسيم

**العرض**: نفس النص في التدريب والاختبار.

**الحل**: استخدم بصمة النص، وأزل التكرار **قبل** التقسيم.

### 9. نسيان `eos` بين المستندات

**العرض**: النموذج لا يعرف أين ينتهي مستند ويبدأ آخر.

**الحل**: أضف `eos_id` بعد كل مستند.

### 10. `collate_fn` خاطئ مع تسلسلات متغيرة الطول

**العرض**: أخطاء شكل، أو حشو غير صحيح.

**الحل**: وحّد الطول في مرحلة التجميع، أو استخدم `collate_fn` مع `pad_sequence` و`attention_mask`.

## 13.8 أفضل الممارسات: قائمة المهندس المحترف

1. **طبّق التطبيع العربي** (NFKC، إزالة التشكيل، توحيد الهمزات، الأرقام). قس الفرق في `fertility`.
2. **درّب Tokenizer خاصًا بلغتك**، وليس الافتراضي.
3. **استخدم SentencePiece Unigram** إذا كان الأداء الأفضل مطلوبًا للعربية. BPE خيار سريع وقوي.
4. **أضف `byte_fallback`** لضمان تمثيل أي رمز دون `<unk>`.
5. **قس `fertility`، `compression`، و`OOV`** قبل التدريب. لا تفترض.
6. **لا تقطع المستندات عبثًا**. استخدم `Best-fit Packing` أو `sliding window`.
7. **أضف `eos` بين المستندات** دائمًا.
8. **استخدم `num_workers` و`pin_memory`** في DataLoader.
9. **للبيانات الضخمة**، استخدم `IterableDataset` تدفقيًا.
10. **قسّم على مستوى المجموعة**، وليس عشوائيًا.
11. **أزل التكرار قبل التقسيم**، باستخدام بصمة النص.
12. **وثّق كل قرار**: التطبيع، حجم المفردات، التجميع. "لماذا هذا النموذج أفضل؟" سؤال ستحتاج الإجابة عليه.

## 13.9 تمرين شامل: مختبر خط أنابيب البيانات

### السيناريو

لديك مجموعة نصوص عربية (50,000 مستند). تريد بناء خط أنابيب بيانات كاملًا لنموذج لغوي.

### المطلوب

1. **طبّق التطبيع** (دالة `normalize_arabic`). قس عدد الأحرف قبل وبعد.
2. **درّب Tokenizer** (BPE وSentencePiece Unigram) بحجم 32K. قس `fertility` لكل منهما.
3. **قارن**: أي Tokenizer يعطي أقل `fertility`؟ ما الفرق بالنسبة المئوية؟
4. **جمّع التسلسلات** باستخدام `concatenation-then-split` و`Best-fit Packing`. قس نسبة المستندات المقطوعة في كل منهما.
5. **ابنِ DataLoader** بـ `num_workers=4` و`pin_memory=True`. قس سرعة تحميل الدفعات.
6. **قسّم البيانات** باستخدام `GroupShuffleSplit` (استخدم معرف المستند كمجموعة). تحقق من عدم وجود تسريب.
7. **اكتب تقريرًا**: ما التطبيع الذي استخدمته؟ ما Tokenizer الأفضل؟ ما استراتيجية التجميع؟ هل هناك تسريب؟

### تمرين إضافي (متقدم)

قارن بين `ByteLevelBPETokenizer` و`SentencePiece` على نفس البيانات. أي منهما يعطي `fertility` أقل للعربية؟ وأيهما أسرع في التدريب؟ (تلميح: استخدم `time.perf_counter`.)

### تمرين بحثي

اقرأ ورقة **"Fewer Truncations"** (Ding et al., 2024). كيف يقيسون تأثير التقطيع على الهلوسة؟ جرّب تطبيق `Best-fit Packing` على مجموعة صغيرة، وقارن PPL مع `concatenation-then-split`.

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **التطبيع ليس اختياريًا للعربية**. إنه يوفر 8–9% في `fertility`، ويحسن جودة التمثيل.
2. **Tokenizer خاص بلغتك** هو أعلى استثمار مردودًا. لا تعتمد على الافتراضي.
3. **SentencePiece Unigram يتفوق على BPE** في العربية من حيث الخصوبة، لكن BPE أسرع وأبسط.
4. **`fertility` هو المقياس الأول**. إذا كان > 2.0، فأنت تخسر سياقًا وتكلفة.
5. **لا تقطع المستندات عبثًا**. `Best-fit Packing` يحافظ على السياق، ويحسن الأداء بنسبة تصل إلى +16.8% في اتباع التعليمات.
6. **`eos` بين المستندات** ضروري. بدونه، النموذج لا يعرف الحدود.
7. **`num_workers` و`pin_memory`** ضروريان لأداء DataLoader. لا تتركهما على القيم الافتراضية.
8. **التقسيم المجموعي** يمنع التسريب. التقسيم العشوائي قد يخدعك.
9. **أزل التكرار قبل التقسيم**، وليس بعده.
10. **القياس هو الحكم**. لا تفترض أن Tokenizer "جيد". قس، قارن، ووثّق.

## افتتاحية الفصل القادم: "بناء النموذج — من Embedding إلى GPT Block"

في الفصل التالي، سنغادر خط أنابيب البيانات، وندخل **قلب النموذج**. سنبني **MiniGPT** كاملًا، بالكود، من طبقة التضمين إلى رأس اللغة. سنرى كيف تتجمع القطع التي تعلمناها (RMSNorm، RoPE، SwiGLU، Causal Attention) في كتلة واحدة، وكيف نختبر الأشكال، وكيف نضمن أن النموذج "يعمل" قبل التدريب.

> **سؤال يفتح الشهية**: هل تعلم أن نموذجًا بـ 124 مليون معامل يمكن أن يحتوي على 12 طبقة، 12 رأسًا، وd_(model)=768، وأن تدريبه على GPU واحدة ممكن في ساعات؟ كيف نبني هذا النموذج دون أخطاء `.view()` و`transpose`؟ سنكتشف في الفصل القادم.
