# <span class="chapter-number">06 / 69</span> الفصل السادس: Tokenization — كيف نُحوّل اللغة إلى أرقام؟ {#chapter-06 .chapter-title}

![خريطة الفصل 06: الفصل السادس: Tokenization — كيف نُحوّل اللغة إلى أرقام؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-06.svg){.mind-map}

![مخطط مفاهيم الفصل 06: الفصل السادس: Tokenization — كيف نُحوّل اللغة إلى أرقام؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-06.svg){.concept-diagram}

## الجزء الثاني: التضمينات (Embeddings)

### عندما تصبح الكلمة رقمًا: أول وأهم قرار هندسي في أي نظام لغوي

---

## 1. 🟢 لماذا يهمّك هذا؟

في الفصل الخامس أتقنّا البنية التحتية الحسابية: كيف نُدير Tensors، الذاكرة، والأجهزة. لكن توقف لحظة وتأمّل مشكلة أساسية لم نُجب عنها بعد:

> كل شيء تعلمناه حتى الآن يتعامل مع **أرقام**. لكن المدخل الحقيقي لأي نموذج لغوي هو **نص**: حروف، كلمات، علامات ترقيم، رموز تعبيرية، أكواد برمجية، حتى لغات مُختلطة في جملة واحدة. كيف بالضبط نُحوّل جملة مثل "لا أُحب الذهاب إلى المدرسة يوم الإثنين 😩" إلى تسلسل أرقام يفهمه نموذج رياضي؟

قد يبدو هذا سؤالًا تقنيًا بسيطًا — "فقط رقّم كل كلمة!" لكن إليك سؤالًا يكشف عمق المشكلة الحقيقية:

> ماذا تفعل عندما يواجه نموذجك كلمة **لم يرها إطلاقًا** أثناء التدريب؟ كلمة مثل "كوفيدية" أو اسم منتج جديد أو خطأ إملائي؟ هل "يتجمّد" النموذج ويفشل، أم لديه طريقة ذكية للتعامل مع المجهول؟

وسؤال آخر لا يقل أهمية استراتيجيًا:

> لماذا تحتوي بعض نماذج اللغة على "قاموس" (Vocabulary) بحجم 32 ألف توكن، وأخرى بحجم 150 ألف توكن؟ ولماذا تتعامل بعض النماذج مع اللغة العربية بكفاءة أقل بكثير من الإنجليزية رغم تدريبها على بيانات ضخمة من الاثنتين؟

الإجابات على كل هذه الأسئلة تكمن في **Tokenization** — وهي، رغم كونها أول خطوة في أي خط أنابيب NLP، إلا أنها من أكثر القرارات الهندسية تأثيرًا وأقلّها اهتمامًا من المبتدئين. اختيار استراتيجية Tokenization الخاطئة يمكن أن يجعل نموذجك يستهلك ضعف عدد التوكنز لمعالجة نفس الجملة العربية مقارنة بالإنجليزية (وهذه مشكلة حقيقية جدًا في نماذج تجارية كثيرة اليوم!)، أو يفشل تمامًا في فهم كلمات نادرة أو مُركّبة.

بنهاية هذا الفصل، ستفهم بعمق الخوارزميات الثلاث المهيمنة على Tokenization الحديث (BPE، WordPiece، Unigram)، وستبني Tokenizer من الصفر بيديك، وستتعلم كيف تُقيّم جودة أي Tokenizer قبل استخدامه في نموذج حقيقي.

---


---

## 3. 🟡 الشرح المتدرّج: من الحدس إلى الكود

### 3.1 المستوى الأول: ما الوحدة الأساسية التي نُقسّم إليها النص؟

قبل الحديث عن خوارزميات معقدة، يجب أن نُجيب عن سؤال أبسط: هل نُقسّم النص إلى **أحرف**، **كلمات**، أم شيء بينهما؟

#### الخيار الأول: Character-Level Tokenization

```python
text = "القطة تنام"
tokens = list(text)  # ['ا', 'ل', 'ق', 'ط', 'ة', ' ', 'ت', 'ن', 'ا', 'م']
```

**المزايا:** مفردات صغيرة جدًا (حوالي 100-200 رمز تغطي معظم اللغات)، **لا توجد مشكلة كلمات مجهولة (OOV - Out Of Vocabulary) إطلاقًا** — أي كلمة يمكن تمثيلها بأحرفها.

**العيوب:** تسلسلات طويلة جدًا رقميًا (كل حرف توكن منفصل)، مما يُضاعف التكلفة الحسابية بشكل كبير (تذكّر من الفصل 5: تكلفة Attention تنمو تربيعيًا مع طول التسلسل!)، والنموذج يحتاج تعلّم تجميع الأحرف لتكوين معنى من الصفر — عبء إضافي غير ضروري.

#### الخيار الثاني: Word-Level Tokenization

```python
text = "القطة تنام على السرير"
tokens = text.split()  # ['القطة', 'تنام', 'على', 'السرير']
```

**المزايا:** تسلسلات قصيرة نسبيًا، كل توكن يحمل معنى كاملاً وواضحًا مباشرة.

**العيوب:** مشكلة OOV **كارثية** — أي كلمة لم تظهر في بيانات بناء المفردات (ناهيك عن الأخطاء الإملائية، الأسماء الجديدة، أو الكلمات المُركّبة) تُصبح ببساطة رمز `[UNK]` غامض، فيفقد النموذج أي معلومة عنها. كما أن حجم المفردات ينفجر (مئات الآلاف من الكلمات الفريدة في أي لغة بمشتقاتها المختلفة، وهذا أسوأ بكثير في اللغة العربية بسبب الاشتقاق والتصريف الغني).

#### الحل الوسط الذهبي: Subword Tokenization

هنا يأتي السؤال الحاسم: ماذا لو قسّمنا الكلمات النادرة أو المعقدة إلى **أجزاء فرعية (Subwords)** ذات معنى، بينما نُبقي الكلمات الشائعة جدًا كوحدة واحدة؟

```python
text = "اللامركزية"
# Word-level: ['اللامركزية']  →  غالبًا [UNK] إن كانت نادرة!
# Subword:    ['ال', 'لا', 'مركزي', 'ة']  →  كل جزء مألوف، المعنى قابل للتركيب
```

**هذا بالضبط ما تفعله كل نماذج اللغة الحديثة تقريبًا:** GPT وLLaMA تستخدم BPE، BERT يستخدم WordPiece، T5 وALBERT يستخدمان Unigram/SentencePiece. دعنا نفهم كل واحدة بعمق.

### 3.2 Byte-Pair Encoding (BPE) — من ضغط البيانات إلى نمذجة اللغة

قصة مثيرة: خوارزمية BPE لم تُخترع أصلًا لمعالجة اللغة! بل هي خوارزمية **ضغط بيانات كلاسيكية** من عام 1994 (Philip Gage)، أُعيد توظيفها لـ NLP في 2016 (Sennrich et al.) لحل مشكلة الكلمات النادرة في الترجمة الآلية.

#### الفكرة الحدسية

ابدأ بتقسيم النص إلى أصغر وحدة ممكنة (أحرف فردية)، ثم **كرّر** هذه الخطوة: ابحث عن أكثر **زوج متجاور** من الرموز تكرارًا في كل بيانات التدريب، وادمجه في رمز واحد جديد. استمر في هذا الدمج التكراري حتى تصل لحجم المفردات المستهدف.

#### الخوارزمية خطوة بخطوة

```
1. ابدأ بمفردات = كل الأحرف الفريدة في النص (+ رمز نهاية الكلمة خاص)
2. كرّر N مرة (N = عدد عمليات الدمج المطلوبة):
   أ. عدّ تكرار كل زوج متجاور من الرموز في كل الكلمات
   ب. ابحث عن أكثر زوج تكرارًا
   ج. ادمج هذا الزوج في رمز واحد جديد، أضفه للمفردات
3. المفردات النهائية = الأحرف الأصلية + كل الرموز المُدمجة التي أُنشئت
```

لنُطبّق هذا يدويًا على مثال صغير جدًا ليتضح المنطق تمامًا:

```python
"""
bpe_from_scratch.py
تطبيق كامل وواضح لخوارزمية BPE من الصفر، بدون أي مكتبات خارجية،
لفهم الآلية الداخلية حرفيًا قبل استخدام المكتبات الجاهزة.
Python 3.13+
"""
from __future__ import annotations

from collections import Counter, defaultdict


def get_word_frequencies(corpus: list[str]) -> dict[tuple[str, ...], int]:
    """
    يُحوّل كل كلمة إلى تسلسل من الأحرف + رمز خاص لنهاية الكلمة (</w>)،
    ويحسب تكرار كل كلمة في المجموعة.
    رمز </w> ضروري ليُميّز الـ Tokenizer بين "قطة" في وسط جملة و"قطة" في نهايتها
    (فقد يختلف المعنى السياقي أو النحوي، ويساعد على إعادة بناء النص لاحقًا).
    """
    freqs: Counter[tuple[str, ...]] = Counter()
    for sentence in corpus:
        for word in sentence.split():
            char_tuple = tuple(word) + ("</w>",)
            freqs[char_tuple] += 1
    return dict(freqs)


def get_pair_frequencies(word_freqs: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
    """يحسب تكرار كل زوج متجاور من الرموز عبر كل الكلمات، موزونًا بتكرار الكلمة."""
    pairs: Counter[tuple[str, str]] = Counter()
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


def merge_pair(
    pair: tuple[str, str], word_freqs: dict[tuple[str, ...], int]
) -> dict[tuple[str, ...], int]:
    """يدمج كل ظهور لزوج معيّن في كل الكلمات، منتجًا مفردات جديدة."""
    new_word_freqs: dict[tuple[str, ...], int] = {}
    merged_token = pair[0] + pair[1]

    for word, freq in word_freqs.items():
        new_word: list[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                new_word.append(merged_token)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_word_freqs[tuple(new_word)] = freq

    return new_word_freqs


def train_bpe(
    corpus: list[str], num_merges: int
) -> tuple[list[tuple[str, str]], set[str]]:
    """
    التدريب الكامل: يُعيد قائمة عمليات الدمج بترتيبها (ضرورية للترميز لاحقًا)
    ومجموعة المفردات النهائية.
    """
    word_freqs = get_word_frequencies(corpus)
    merges: list[tuple[str, str]] = []

    vocabulary: set[str] = set()
    for word in word_freqs:
        vocabulary.update(word)

    for step in range(num_merges):
        pair_freqs = get_pair_frequencies(word_freqs)
        if not pair_freqs:
            print(f"توقف مبكرًا عند الخطوة {step}: لا توجد أزواج متبقية للدمج")
            break

        best_pair = max(pair_freqs, key=lambda p: pair_freqs[p])
        word_freqs = merge_pair(best_pair, word_freqs)
        merges.append(best_pair)
        vocabulary.add(best_pair[0] + best_pair[1])

        print(f"الدمج {step + 1:02d}: {best_pair} → '{best_pair[0]+best_pair[1]}' "
              f"(تكرار: {pair_freqs[best_pair]})")

    return merges, vocabulary


def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """يُطبّق عمليات الدمج المُتعلَّمة على كلمة جديدة، بنفس الترتيب الذي تعلّمناه."""
    tokens = list(word) + ["</w>"]

    for pair in merges:
        new_tokens: list[str] = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                new_tokens.append(pair[0] + pair[1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens

    return tokens


if __name__ == "__main__":
    corpus = [
        "القطة تحب اللعب",
        "القطة تحب النوم",
        "الكلب يحب اللعب",
        "الكلب يحب الجري",
        "القطة والكلب يلعبان معا",
    ]

    print("=== تدريب BPE على مجموعة نصوص صغيرة ===\n")
    merges, vocab = train_bpe(corpus, num_merges=15)

    print(f"\nحجم المفردات النهائي: {len(vocab)}")
    print(f"عدد عمليات الدمج: {len(merges)}")

    print("\n=== اختبار على كلمات جديدة (بعضها لم يظهر حرفيًا من قبل) ===")
    test_words = ["القطة", "الكلاب", "يلعب"]  # "الكلاب" و"يلعب" أشكال جديدة!
    for word in test_words:
        tokens = apply_bpe(word, merges)
        print(f"'{word}' → {tokens}")
```

**لاحظ النتيجة المذهلة:** كلمة "الكلاب" (جمع لم يظهر حرفيًا في بيانات التدريب، التي حوت "الكلب" فقط) **لا تزال قابلة للترميز بمعنى**، لأن BPE يُعيد استخدام الأجزاء الفرعية المُتعلَّمة ("ال"، "كلب/كلا"...) بدل الفشل الكامل كما كان سيحدث مع Word-Level Tokenization.

### 3.3 WordPiece — تلميذ BPE الأذكى إحصائيًا

WordPiece (المُستخدم في BERT) يشبه BPE في الجوهر (بناء المفردات تدريجيًا بالدمج)، لكن معيار اختيار الزوج الذي يُدمَج مختلف جوهريًا:

```
BPE يختار الزوج:        الأكثر تكرارًا (Frequency)
WordPiece يختار الزوج:  الذي يُعظّم الاحتمالية (Likelihood) لبيانات التدريب
```

رياضيًا، WordPiece يختار الزوج `(a, b)` الذي يُعظّم:

```
score(a, b) = freq(a, b) / (freq(a) × freq(b))
```

**لماذا هذا الفرق منطقي؟** هذه الصيغة تُشبه كثيرًا **Pointwise Mutual Information (PMI)** من نظرية المعلومات: هي لا تسأل فقط "كم مرة ظهر هذا الزوج معًا؟" بل "كم مرة ظهر هذا الزوج معًا **مقارنة بما نتوقعه لو كانا مستقلين تمامًا إحصائيًا**؟" هذا يُفضّل أزواجًا "مُتماسكة لغويًا" (مثل أجزاء كلمة مُركّبة ترتبط دائمًا ببعضها) على أزواج شائعة فقط بالصدفة الإحصائية البحتة (مثل حرف شائع جدًا يظهر بجانب كل شيء تقريبًا).

```python
"""
wordpiece_scoring.py
توضيح الفرق الجوهري بين معيار اختيار الدمج في BPE مقابل WordPiece.
"""
from __future__ import annotations

from collections import Counter


def bpe_score(pair_freq: int, *_: int) -> float:
    """BPE: يختار فقط بناءً على التكرار المطلق."""
    return float(pair_freq)


def wordpiece_score(pair_freq: int, freq_a: int, freq_b: int) -> float:
    """WordPiece: يُطبّع بالتكرار الفردي لكل عنصر (شبه PMI)."""
    return pair_freq / (freq_a * freq_b)


if __name__ == "__main__":
    # سيناريو توضيحي: زوج شائع جدًا لكن عشوائيًا (حروف شائعة تظهر مع كل شيء)
    # مقابل زوج أقل تكرارًا لكن "متماسك" لغويًا بقوة
    scenarios = {
        "('ة', ' ') - شائع جدًا لكن عشوائي": (5000, 50000, 80000),
        "('مر', 'كزي') - أقل تكرارًا لكن مترابط دائمًا": (800, 900, 850),
    }

    print(f"{'السيناريو':<45}{'BPE Score':<15}{'WordPiece Score':<15}")
    for name, (pair_f, freq_a, freq_b) in scenarios.items():
        bpe_s = bpe_score(pair_f)
        wp_s = wordpiece_score(pair_f, freq_a, freq_b)
        print(f"{name:<45}{bpe_s:<15.1f}{wp_s:<15.8f}")

    print("\nلاحظ: BPE يُفضّل الزوج الأول (تكرار خام أعلى)")
    print("بينما WordPiece يُفضّل الزوج الثاني (ترابط إحصائي أقوى نسبيًا)")
```

### 3.4 Unigram Language Model Tokenization — المقاربة المعاكسة تمامًا

هنا نصل لفكرة مختلفة جذريًا، يستخدمها SentencePiece (المُعتمد في T5، ALBERT، XLNet، ونماذج Google عمومًا). بينما BPE وWordPiece يبنيان المفردات **تصاعديًا** (من الأحرف نحو الأعلى بالدمج)، فإن **Unigram** يعمل **تنازليًا**:

```
1. ابدأ بمفردات كبيرة جدًا جدًا (كل الكلمات الفرعية المحتملة تقريبًا،
   عادة عبر تجميع كل Substrings الشائعة من BPE مبدئيًا)
2. لكل رمز في المفردات، احسب "مدى أهميته" عبر فقدان الاحتمالية الكلية
   لبيانات التدريب لو أُزيل هذا الرمز
3. احذف نسبة معيّنة (مثلًا 10-20%) من الرموز الأقل أهمية
4. كرّر حتى تصل لحجم المفردات المستهدف
```

**الفرق العملي الأهم:** Unigram لا يُنتج **تقسيمًا واحدًا حتميًا** للكلمة، بل نموذجًا احتماليًا كاملاً يسمح بعدة تقسيمات ممكنة لنفس الكلمة، ويختار (أو يُرجّح بالعينة) الأكثر احتمالية وفق نموذج لغوي بسيط من نوع Unigram (حيث احتمال كل توكن مستقل عن سياقه):

```
P(تقسيم الكلمة) = Π P(كل توكن فيه)
```

هذا يمنح مرونة أكبر (يمكن حتى أخذ عينة عشوائية من تقسيمات مختلفة أثناء التدريب، تقنية تُسمى **Subword Regularization**، وهي شكل إضافي من Data Augmentation يُحسّن متانة النموذج أمام تنويعات التقسيم).

### 3.5 جسر عملي: استخدام مكتبة `tokenizers` من Hugging Face

بعد فهم الآلية الداخلية يدويًا، دعنا نرَ كيف نُدرّب Tokenizer احترافي بسرعة باستخدام المكتبة القياسية الصناعية:

```python
"""
train_production_tokenizer.py
تدريب BPE Tokenizer احترافي وسريع باستخدام مكتبة tokenizers من Hugging Face
(المكتوبة بـ Rust لسرعة فائقة)، جاهز للاستخدام في نموذج حقيقي.
المتطلبات: pip install tokenizers
"""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from tokenizers.normalizers import NFC, Sequence as NormSequence


def build_and_train_tokenizer(
    corpus_files: list[str],
    vocab_size: int = 8000,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

    # Normalization: NFC تُوحّد الأشكال المختلفة لنفس الحرف
    # (مهم جدًا للعربية: الألف المهموزة، الهمزات المنفصلة، إلخ)
    tokenizer.normalizer = NormSequence([NFC()])

    # Pre-tokenization: تقسيم أولي بسيط على المسافات قبل تطبيق BPE داخل كل كلمة
    tokenizer.pre_tokenizer = Whitespace()

    special_tokens = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]", "[BOS]", "[EOS]"]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )

    tokenizer.train(files=corpus_files, trainer=trainer)
    return tokenizer


if __name__ == "__main__":
    # إعداد ملف نصي تجريبي صغير للتدريب
    sample_corpus = Path("sample_arabic_corpus.txt")
    sample_text = """القطة تحب اللعب في الحديقة كل صباح
الكلب يحب الجري خلف الكرة في الحديقة
الأطفال يلعبون مع القطة والكلب معا كل يوم
تعلم البرمجة يحتاج صبرا وممارسة مستمرة
النماذج اللغوية الكبيرة تغير طريقة تفاعلنا مع التقنية
""" * 50
    sample_corpus.write_text(sample_text, encoding="utf-8")

    tokenizer = build_and_train_tokenizer(
        corpus_files=[str(sample_corpus)], vocab_size=500
    )

    # اختبار الترميز
    test_sentence = "الأطفال والقطط يلعبون في الحدائق الجميلة"
    encoding = tokenizer.encode(test_sentence)

    print(f"الجملة الأصلية: {test_sentence}")
    print(f"عدد التوكنز   : {len(encoding.tokens)}")
    print(f"التوكنز       : {encoding.tokens}")
    print(f"المعرّفات (IDs): {encoding.ids}")

    # فك الترميز للتأكد من إعادة البناء الصحيحة
    decoded = tokenizer.decode(encoding.ids)
    print(f"\nبعد فك الترميز: {decoded}")

    # حفظ الـ Tokenizer لإعادة استخدامه لاحقًا دون إعادة تدريب
    tokenizer.save("my_arabic_tokenizer.json")
    print("\n✅ تم حفظ الـ Tokenizer في my_arabic_tokenizer.json")

    sample_corpus.unlink()  # تنظيف الملف التجريبي
```

### 3.6 Special Tokens ومعالجة النصوص: التفاصيل التي لا يجب إغفالها

كل Tokenizer حقيقي يحتاج رموزًا خاصة لأغراض وظيفية محددة:

| الرمز | الاستخدام |
|---|---|
| `[PAD]` | حشو التسلسلات القصيرة لتصل لنفس الطول داخل Batch واحد |
| `[UNK]` | تمثيل أي رمز غير معروف تمامًا (نادر جدًا مع Subword الجيد) |
| `[CLS]` | رمز "تصنيف" يُوضع في بداية التسلسل (BERT يستخدم تمثيله النهائي لمهام التصنيف) |
| `[SEP]` | فاصل بين جُملتين أو مقطعين (مهام مثل Next Sentence Prediction) |
| `[MASK]` | رمز الإخفاء في Masked Language Modeling (BERT) |
| `[BOS]`/`[EOS]` | بداية/نهاية التسلسل (شائع في نماذج GPT التوليدية) |

> 🔴 **صندوق التعمّق: Unicode Normalization — فخ خفي في اللغة العربية خصوصًا**
>
> هل تعلم أن الحرف "أ" يمكن تمثيله بأكثر من طريقة في معيار Unicode؟ مثلاً، "أ" المركّبة مسبقًا (Precomposed) مقابل "ا" + علامة همزة منفصلة (Decomposed) قد تبدوان متطابقتين بصريًا لكنهما **بايتات مختلفة تمامًا** داخليًا! بدون **Unicode Normalization** (عادة NFC - Normalization Form Canonical Composition)، قد يرى Tokenizer نفس الكلمة المكتوبة بطريقتين مختلفتين كرمزين مختلفين تمامًا، مما يُضاعف حجم المفردات دون داعٍ ويُشتت الإحصائيات. هذه مشكلة حقيقية جدًا وشائعة في معالجة النصوص العربية، حيث تتعدد طرق كتابة الهمزات والتشكيل.

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنبنِ تجربة مقارنة كاملة: نُدرّب Tokenizer بثلاث استراتيجيات مختلفة (Character، Word، BPE) على نفس النص العربي، ونقارن عدد التوكنز الناتج وقدرة كل منها على التعامل مع كلمات جديدة.

```python
"""
tokenization_comparison.py
مقارنة عملية شاملة بين Character-Level, Word-Level, و BPE Tokenization
على نص عربي، مع قياس كفاءة كل استراتيجية.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenizationResult:
    strategy: str
    num_tokens: int
    vocab_size: int
    handles_oov: bool
    example_tokens: list[str]


def tokenize_char_level(text: str) -> list[str]:
    return list(text.replace(" ", "▁"))  # ▁ يُمثّل المسافة بوضوح (تقليد SentencePiece)


def tokenize_word_level(text: str, vocab: set[str]) -> list[str]:
    words = text.split()
    return [w if w in vocab else "[UNK]" for w in words]


def build_word_vocab(corpus: list[str]) -> set[str]:
    vocab: set[str] = set()
    for sentence in corpus:
        vocab.update(sentence.split())
    return vocab


def run_comparison(corpus: list[str], test_sentence: str) -> list[TokenizationResult]:
    results = []

    # --- Character-Level ---
    char_tokens = tokenize_char_level(test_sentence)
    char_vocab = set()
    for s in corpus:
        char_vocab.update(tokenize_char_level(s))
    results.append(TokenizationResult(
        strategy="Character-Level",
        num_tokens=len(char_tokens),
        vocab_size=len(char_vocab),
        handles_oov=True,  # لا توجد كلمة لا يمكن تمثيلها بأحرفها
        example_tokens=char_tokens[:10],
    ))

    # --- Word-Level ---
    word_vocab = build_word_vocab(corpus)
    word_tokens = tokenize_word_level(test_sentence, word_vocab)
    results.append(TokenizationResult(
        strategy="Word-Level",
        num_tokens=len(word_tokens),
        vocab_size=len(word_vocab),
        handles_oov="[UNK]" not in word_tokens,
        example_tokens=word_tokens,
    ))

    # --- BPE (باستخدام تطبيقنا اليدوي من القسم 3.2) ---
    from bpe_from_scratch import train_bpe, apply_bpe  # يفترض وجود الملف بنفس المجلد

    merges, bpe_vocab = train_bpe(corpus, num_merges=40)
    bpe_tokens: list[str] = []
    for word in test_sentence.split():
        bpe_tokens.extend(apply_bpe(word, merges))
    results.append(TokenizationResult(
        strategy="BPE (Subword)",
        num_tokens=len(bpe_tokens),
        vocab_size=len(bpe_vocab),
        handles_oov=True,  # قادر على تركيب أي كلمة من أجزاء معروفة
        example_tokens=bpe_tokens,
    ))

    return results


if __name__ == "__main__":
    corpus = [
        "القطة تحب اللعب في الحديقة",
        "الكلب يحب الجري في الحديقة",
        "الأطفال يحبون اللعب مع الحيوانات",
        "القراءة تفتح آفاقا جديدة للعقل",
        "البرمجة مهارة مهمة في هذا العصر",
    ]
    # جملة اختبار تحتوي كلمات مُركّبة/مُصرّفة لم تظهر حرفيًا من قبل
    test_sentence = "الأطفال والقطط يلعبان في الحدائق"

    results = run_comparison(corpus, test_sentence)

    print(f"\n{'الاستراتيجية':<20}{'عدد التوكنز':<15}{'حجم المفردات':<15}{'يتعامل مع OOV؟':<15}")
    print("-" * 65)
    for r in results:
        oov_mark = "✅" if r.handles_oov else "❌"
        print(f"{r.strategy:<20}{r.num_tokens:<15}{r.vocab_size:<15}{oov_mark:<15}")

    print("\n=== أمثلة التوكنز الناتجة ===")
    for r in results:
        print(f"\n{r.strategy}:")
        print(f"  {r.example_tokens}")
```

**ما الذي يُظهره هذا المثال عمليًا؟** ستلاحظ أن Word-Level يفشل في التعامل مع "والقطط" و"يلعبان" و"الحدائق" (أشكال مُصرّفة جديدة لم تظهر في corpus التدريب بالضبط)، منتجًا `[UNK]` لها — فقدان كامل للمعلومة. بينما BPE يُقسّمها لأجزاء مألوفة (مثل "ال" + "قطط" أو ما شابه حسب عمليات الدمج المتعلّمة)، محافظًا على معلومة جزئية مفيدة رغم عدم رؤية الكلمة الكاملة من قبل.

---

## 5. 💡 نصائح وحيل (Tips & Tricks)

- **حجم المفردات (Vocab Size) قرار استراتيجي مهم:** مفردات أكبر = توكنز أقل لكل جملة (تسلسل أقصر، أرخص حسابيًا) لكن Embedding Matrix أكبر (أثقل ذاكريًا). القيم الشائعة: 32K (LLaMA، Mistral)، 50K (GPT-2)، 100K+ (GPT-4، نماذج متعددة اللغات حديثة).
- **درّب Tokenizer على بيانات تُمثّل توزيع الاستخدام الفعلي:** إن كان نموذجك سيتعامل بكثافة مع كود برمجي أو نصوص طبية، يجب أن يحتوي corpus تدريب الـ Tokenizer على نسبة مماثلة من هذه الأنواع، وإلا ستُقسَّم هذه النصوص بكفاءة سيئة (توكنز كثيرة جدًا لكل كلمة تقنية).
- **قِس "Fertility" لكل لغة:** وهي متوسط عدد التوكنز اللازمة لتمثيل كلمة واحدة. إذا كانت fertility اللغة العربية في Tokenizer معيّن أعلى بكثير من الإنجليزية (شائع جدًا في نماذج مُدرَّبة أساسًا على بيانات إنجليزية)، فهذا يعني تكلفة حسابية أعلى وسياق فعّال أقصر لنفس المحتوى العربي — مشكلة عدالة حقيقية في النماذج التجارية.
- **استخدم `NFC` Normalization دائمًا كخطوة أولى** قبل تدريب أي Tokenizer للعربية أو أي لغة بها أشكال Unicode متعددة لنفس الحرف.
- **احتفظ دائمًا بنسخة من الـ Tokenizer المُستخدم بالضبط مع النموذج** — استخدام Tokenizer مختلف ولو بتفاصيل بسيطة (ترتيب Special Tokens مثلاً) مع نموذج مُدرَّب مسبقًا يُنتج نتائج عشوائية تمامًا وكارثية.

---

## 6. ⚠️ أخطاء شائعة ومصائد (Common Pitfalls)

### الخطأ 1: استخدام Tokenizer مختلف عن ذلك المستخدم في تدريب النموذج

```python
# ❌ خطأ فادح: تحميل نموذج مُدرَّب بـ tokenizer معيّن، واستخدام tokenizer آخر معه
model = load_pretrained_model("some-llm")
tokenizer = AutoTokenizer.from_pretrained("different-model-tokenizer")  # ❌!
```

```python
# ✅ صحيح: استخدم دائمًا نفس اسم/مسار الـ checkpoint لكل من النموذج والـ tokenizer
model_name = "some-llm"
model = load_pretrained_model(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)  # ✅ متطابق تمامًا
```

### الخطأ 2: نسيان Normalization قبل تدريب Tokenizer على نص عربي

```python
# ❌ بدون Normalization، نفس الكلمة بأشكال Unicode مختلفة = توكنز مختلفة
tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = Whitespace()
# لا يوجد normalizer! قد تتضاعف المفردات بلا داعٍ
```

```python
# ✅ صحيح: أضف NFC Normalization دائمًا كخطوة أولى
from tokenizers.normalizers import NFC
tokenizer.normalizer = NFC()
tokenizer.pre_tokenizer = Whitespace()
```

### الخطأ 3: تجاهل حدود الطول الأقصى (Max Sequence Length) عند الترميز

```python
# ❌ نص طويل جدًا قد يتجاوز الحد الأقصى الذي يدعمه النموذج دون أي تحذير
ids = tokenizer.encode(very_long_document).ids
model(ids)  # قد يفشل أو يُعطي نتائج سيئة جدًا إن تجاوز max_position_embeddings
```

```python
# ✅ صحيح: فعّل القص الصريح (truncation) مع تحديد الحد الأقصى بوضوح
encoding = tokenizer.encode(very_long_document)
ids = encoding.ids[:MAX_SEQ_LEN]  # أو استخدم truncation المدمجة في المكتبة
```

### الخطأ 4: الخلط بين عدد "الكلمات" وعدد "التوكنز" عند تقدير التكلفة

```python
# ❌ خطأ شائع: افتراض أن عدد التوكنز ≈ عدد الكلمات (قد يكون مضاعفًا بسهولة!)
num_words = len(text.split())
estimated_cost = num_words * cost_per_token  # تقدير غير دقيق!
```

```python
# ✅ صحيح: احسب عدد التوكنز الفعلي دائمًا باستخدام نفس الـ tokenizer المُستهدف
actual_tokens = len(tokenizer.encode(text).ids)
estimated_cost = actual_tokens * cost_per_token  # دقيق، خاصة مهم في APIs تجارية
```

### الخطأ 5: عدم التعامل بشكل صحيح مع رموز PAD أثناء حساب Loss

```python
# ❌ حساب Loss على رموز PAD يُضيف ضوضاء ويُحرّف النتيجة
loss = F.cross_entropy(logits.view(-1, vocab_size), labels.view(-1))
```

```python
# ✅ صحيح: استخدم ignore_index لتجاهل توكنز PAD تمامًا في حساب الخسارة
loss = F.cross_entropy(
    logits.view(-1, vocab_size), labels.view(-1),
    ignore_index=tokenizer.pad_token_id,
)
```

---

## 7. ⚖️ جدول مقارنة: استراتيجيات Tokenization

| الاستراتيجية | حجم المفردات | طول التسلسل | التعامل مع OOV | الاستخدام الشهير |
|---|---|---|---|---|
| **Character-Level** | صغير جدًا (~100-300) | طويل جدًا | ممتاز (لا توجد OOV) | نماذج متخصصة، لغات نادرة البيانات |
| **Word-Level** | ضخم جدًا (100K+) | قصير | سيء جدًا (`[UNK]` متكرر) | أنظمة NLP تقليدية قديمة |
| **BPE** | متوسط (30K-100K) | متوسط | جيد جدًا (تركيب من أجزاء) | GPT-2/3/4، LLaMA، Mistral، RoBERTa |
| **WordPiece** | متوسط | متوسط | جيد جدًا | BERT، DistilBERT، Electra |
| **Unigram/SentencePiece** | متوسط | متوسط | جيد جدًا + مرونة احتمالية | T5، ALBERT، XLNet، Gemma |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] طبّقت Unicode Normalization (NFC عادة) قبل تدريب أي Tokenizer جديد.
- [ ] درّبت الـ Tokenizer على بيانات تُمثّل فعليًا التوزيع المُستهدف للاستخدام (لغات، نطاقات، كود...).
- [ ] تحققت من "Fertility" (توكنز/كلمة) لكل لغة مهمة لمشروعك، وليس الإنجليزية فقط.
- [ ] أضفت كل الـ Special Tokens اللازمة (`[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`...) بوضوح وقبل بدء التدريب.
- [ ] تستخدم دائمًا نفس إصدار الـ Tokenizer المرافق تمامًا لإصدار النموذج المُدرَّب.
- [ ] تتعامل مع `ignore_index` بشكل صحيح عند حساب Loss لتجاهل رموز PAD.
- [ ] اختبرت الـ Tokenizer على كلمات/عبارات نادرة أو مُركّبة للتأكد من تعامله الجيد معها.
- [ ] تحققت من حدود الطول الأقصى (Max Sequence Length) وطبّقت Truncation بوضوح عند الحاجة.
- [ ] حفظت واختبرت عملية فك الترميز (Decode) للتأكد من إعادة بناء النص الأصلي بدقة.
- [ ] قارنت حجم المفردات مقابل طول التسلسل الناتج لإيجاد التوازن الأمثل لمشروعك تحديدًا.

---

## 9. 🎯 أسئلة مقابلات شخصية

**س1: ما الفرق الجوهري بين معيار اختيار الدمج في BPE ومعياره في WordPiece؟**

> BPE يختار في كل خطوة الزوج **الأكثر تكرارًا مطلقًا (Raw Frequency)** في بيانات التدريب. WordPiece يختار الزوج الذي يُعظّم نسبة $freq(pair) / (freq(a) \times freq(b))$، وهي صيغة تُشبه Pointwise Mutual Information، تقيس "الترابط الإحصائي الحقيقي" بين العنصرين بدل مجرد التكرار الخام. هذا يجعل WordPiece يُفضّل أحيانًا أزواجًا أقل تكرارًا لكنها "متماسكة لغويًا" بقوة أكبر (تظهر دائمًا معًا نسبيًا)، على أزواج شائعة فقط لأن أحد عنصريها (أو كلاهما) شائع عمومًا في كل سياق.

**س2: لماذا تُعتبر Subword Tokenization حلاً وسطًا أفضل من Character-Level وWord-Level؟ اشرح بدقة.**

> Character-Level يحل مشكلة OOV تمامًا (كل كلمة قابلة للتمثيل بأحرفها) لكن يُنتج تسلسلات طويلة جدًا تُثقل الحوسبة (خاصة مع تعقيد Attention التربيعي) وتُحمّل النموذج عبء تعلّم تجميع المعنى من الصفر. Word-Level يُنتج تسلسلات قصيرة ذات معنى مباشر، لكنه يفشل كليًا أمام أي كلمة جديدة أو مُصرّفة لم تظهر في بيانات تدريب المفردات، منتجًا `[UNK]` وفقدان المعلومة بالكامل. Subword Tokenization (BPE، WordPiece، Unigram) يُوازن بين الاثنين: الكلمات الشائعة تبقى كوحدة واحدة مُفيدة (تسلسل قصير نسبيًا)، بينما الكلمات النادرة أو الجديدة تُقسَّم لأجزاء فرعية مألوفة يمكن تركيبها لاستخلاص معنى جزئي مفيد، دون فشل كامل أو انفجار في حجم المفردات.

**س3: ما أهمية Unicode Normalization عند بناء Tokenizer للغة العربية تحديدًا؟**

> بعض الحروف والتراكيب في اللغة العربية (خصوصًا الهمزات) يمكن تمثيلها بأكثر من شكل Unicode مختلف بايتيًا رغم تطابقها بصريًا تمامًا (مثل الألف المهموزة المركّبة مسبقًا مقابل تسلسل حرف + علامة همزة منفصلة). بدون تطبيق Normalization (عادة NFC)، يرى الـ Tokenizer هذه الأشكال كرموز مختلفة تمامًا، مما يُضاعف حجم المفردات دون أي فائدة لغوية حقيقية، ويُشتت الإحصائيات الخاصة بتكرار كل رمز، مما يُضعف جودة عمليات الدمج المُتعلَّمة ويُقلّل كفاءة التمثيل النهائي للغة العربية.

**س4: كيف يُعالج Unigram Tokenization الكلمة بشكل مختلف جوهريًا عن BPE/WordPiece؟**

> BPE وWordPiece يبنيان المفردات **تصاعديًا**: يبدآن بالأحرف الفردية ويدمجانها تدريجيًا بناءً على معيار معيّن حتى الوصول لحجم المفردات المستهدف، وينتجان **تقسيمًا حتميًا واحدًا** لكل كلمة عند التطبيق. Unigram يعمل **تنازليًا**: يبدأ بمفردات كبيرة جدًا، ويحذف تدريجيًا الرموز الأقل مساهمة في احتمالية بيانات التدريب الكلية (وفق نموذج احتمالي من نوع Unigram)، وينتج **نموذجًا احتماليًا كاملاً** يسمح بعدة تقسيمات ممكنة لنفس الكلمة، مع إمكانية أخذ عينة عشوائية من هذه التقسيمات أثناء التدريب (Subword Regularization) كشكل من أشكال تعزيز متانة النموذج.

**س5: لماذا يجب أن يكون Tokenizer مرتبطًا دائمًا بنسخة محددة بدقة من النموذج، ولا يمكن استبداله بحرية؟**

> لأن النموذج تعلّم أوزانه (خصوصًا Embedding Matrix، كما سنرى في الفصل التالي) بناءً على **تخصيص رقمي محدد تمامًا** لكل توكن في مفردات ذلك الـ Tokenizer بالضبط: التوكن رقم 523 مثلاً يحمل معنى معيّنًا تعلّمه النموذج فقط لأن ذلك الـ Tokenizer المحدد يُخصّص هذا الرقم لكلمة أو جزء كلمة معيّن. استخدام Tokenizer مختلف (حتى لو كان بنفس الخوارزمية لكن مُدرَّبًا على بيانات مختلفة، أو بترتيب Special Tokens مختلف) يعني أن نفس الرقم 523 قد يُمثّل الآن كلمة مختلفة تمامًا، فيتلقى النموذج "إشارات" عشوائية لا معنى لها بالنسبة لأوزانه المُدرَّبة، مما يُنتج مخرجات عشوائية وكارثية تمامًا.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المهمة: "محلل كفاءة Tokenizer" — Fertility Analyzer**

ابنِ أداة تُقارن "عدالة" Tokenizer معيّن بين لغتين (مثلاً العربية والإنجليزية) عبر قياس Fertility (متوسط توكنز/كلمة).

```python
"""
fertility_analyzer.py — هيكل بداية للتمرين
أداة لقياس وتحليل "عدالة" أي Tokenizer عبر لغات مختلفة.
"""
from __future__ import annotations

from dataclasses import dataclass

from tokenizers import Tokenizer


@dataclass(frozen=True)
class FertilityReport:
    language: str
    num_words: int
    num_tokens: int
    fertility: float  # tokens / words، كلما قلّ كان أفضل (أكثر كفاءة)


def compute_fertility(
    tokenizer: Tokenizer, text: str, language_name: str
) -> FertilityReport:
    """
    TODO:
    1. احسب عدد الكلمات في text عبر .split() (تقريب بسيط كافٍ لهذا التمرين)
    2. رمّز النص الكامل بـ tokenizer.encode(text)، واحسب عدد التوكنز الناتجة
    3. احسب fertility = num_tokens / num_words
    4. أعد FertilityReport بالقيم المحسوبة
    """
    raise NotImplementedError


def compare_languages_fairness(
    tokenizer: Tokenizer,
    texts_by_language: dict[str, str],
) -> list[FertilityReport]:
    """
    TODO: طبّق compute_fertility على كل لغة في القاموس، وأعد قائمة بكل التقارير
    مُرتّبة تنازليًا حسب fertility (الأسوأ أولًا) لتسليط الضوء على اللغات
    "المظلومة" من هذا الـ Tokenizer تحديدًا.
    """
    raise NotImplementedError


def print_fairness_report(reports: list[FertilityReport]) -> None:
    """
    TODO: اطبع جدولاً منسّقًا يُقارن fertility بين اللغات، مع تحذير واضح
    (⚠️) لأي لغة تتجاوز fertility فيها ضعف أقل لغة في القائمة
    (مؤشر على عدم توازن واضح في تمثيل الـ Tokenizer لتلك اللغة).
    """
    raise NotImplementedError


if __name__ == "__main__":
    # نصوص متكافئة معنويًا تقريبًا بلغات مختلفة لمقارنة عادلة
    texts_by_language = {
        "العربية": "الذكاء الاصطناعي يغير العالم بسرعة كبيرة جدا في هذه الايام",
        "English": "Artificial intelligence is changing the world very quickly these days",
        "Français": "L'intelligence artificielle change le monde très rapidement ces jours-ci",
    }

    # TODO: حمّل tokenizer حقيقي (مثلاً GPT-2 أو أي نموذج مفتوح عبر Hugging Face)
    # from tokenizers import Tokenizer
    # tokenizer = Tokenizer.from_pretrained("gpt2")
    #
    # reports = compare_languages_fairness(tokenizer, texts_by_language)
    # print_fairness_report(reports)

    # سؤال للتفكير بعد إتمام التمرين:
    # هل النتائج التي حصلت عليها مفاجئة؟ أي اللغات كانت الأقل "عدالة"؟
    # كيف يمكن لمطوّري نموذج جديد معالجة هذه المشكلة عند بناء Tokenizer مخصص؟
    print("أكمل الدوال أعلاه وفعّل سطور التحميل، ثم شغّل التحليل!")
```

---

## 11. 🔗 جسر للفصل التالي

الآن نمتلك الأداة الأساسية لتحويل أي نص إلى تسلسل من **أرقام صحيحة** (Token IDs). لكن توقف وفكّر: هل هذه الأرقام بحد ذاتها تحمل أي معنى رياضي؟ هل التوكن رقم 523 "أقرب" بشكل ما للتوكن رقم 524 أكثر من قربه للتوكن رقم 9000؟ الجواب **لا على الإطلاق** — هذه مجرد فهارس عشوائية (Indices) لا تحمل أي بنية دلالية.

السؤال الطبيعي التالي: كيف نُحوّل هذه الفهارس الرقمية الجامدة إلى **تمثيلات متجهية (Vectors) ذات معنى**، بحيث تكون الكلمات متشابهة المعنى "قريبة" من بعضها في فضاء رياضي ما؟ هذا بالضبط موضوع الفصل السابع القادم: **Word2Vec** — حيث سنكتشف كيف تعلّمت الشبكات العصبية، لأول مرة في تاريخ NLP الحديث، أن "ملك - رجل + امرأة ≈ ملكة" من خلال مجرد النظر إلى ملايين الجمل، دون أي قاموس أو قواعد لغوية مُبرمَجة يدويًا.

---

## 12. 📚 مراجع للتعمّق

| المرجع | النوع | الرابط/المصدر |
|---|---|---|
| Sennrich, Haddow & Birch (2016), *"Neural Machine Translation of Rare Words with Subword Units"* | ورقة تأسيسية (BPE لـ NLP) | arXiv:1508.07909 |
| Schuster & Nakajima (2012), *"Japanese and Korean Voice Search"* | ورقة تأسيسية (WordPiece) | ICASSP 2012 |
| Kudo (2018), *"Subword Regularization"* | ورقة بحثية (Unigram LM) | arXiv:1804.10959 |
| Kudo & Richardson (2018), *"SentencePiece"* | ورقة بحثية + أداة | arXiv:1808.06226 |
| Gage (1994), *"A New Algorithm for Data Compression"* | ورقة تأسيسية أصلية لـ BPE | C Users Journal |
| Hugging Face, *"tokenizers" library documentation* | توثيق تقني وأمثلة | huggingface.co/docs/tokenizers |
| Rust et al. (2021), *"How Good is Your Tokenizer?"* | ورقة بحثية (Fertility عبر اللغات) | arXiv:2012.15613 |

=======================================================================================================

---

- **تجربة Python:** [`chapter_06.py`](../../../book_code/examples/chapters/chapter_06.py)
- **دفتر تفاعلي:** [`chapter_06.ipynb`](../../../book_code/notebooks/chapters/chapter_06.ipynb)
