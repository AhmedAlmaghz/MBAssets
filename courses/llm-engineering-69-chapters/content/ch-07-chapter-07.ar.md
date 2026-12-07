# <span class="chapter-number">07 / 69</span> الفصل السابع: Word2Vec — كيف تتعلّم الآلة معنى الكلمات؟ {#chapter-07 .chapter-title}

![خريطة الفصل 07: الفصل السابع: Word2Vec — كيف تتعلّم الآلة معنى الكلمات؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-07.svg){.mind-map}

![مخطط مفاهيم الفصل 07: الفصل السابع: Word2Vec — كيف تتعلّم الآلة معنى الكلمات؟](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-07.svg){.concept-diagram}

## (CBOW, Skip-gram, Negative Sampling, GloVe)

---

## 1. 🟢 لماذا يهمّك هذا؟

في الفصل السادس تعلّمنا كيف نُقطّع النص إلى وحدات (Tokens) ونُحوّلها إلى أرقام صحيحة (IDs). لكن توقّف قليلًا وتأمّل: ماذا لو كانت الكلمة "ملك" تحمل الرقم `4821` والكلمة "ملكة" تحمل الرقم `193`؟ هل هناك أي علاقة رياضية بين الرقمين `4821` و `193`؟ الجواب القاطع: **لا، إطلاقًا**. الترقيم الذي ننتجه من الـ Tokenizer هو ترقيم **اعتباطي بحت** (Arbitrary) — تمامًا كترقيم الأسماء في دفتر هاتف. لا شيء في الرقم `4821` يُخبر النموذج أن "ملك" قريبة المعنى من "ملكة"، أو أن "باريس" ترتبط بـ"فرنسا" بنفس الطريقة التي ترتبط بها "القاهرة" بـ"مصر".

فإذا غذّينا شبكة عصبية بهذه الأرقام كما هي، أو حتى كـ One-Hot Vectors (متجهات طولها = حجم المفردات، كلها أصفار إلا واحد في موضع الكلمة)، فإننا نرتكب خطيئة هندسية فادحة: **كل كلمتين متعامدتان تمامًا** (Orthogonal) في الفضاء الرياضي، بغضّ النظر عن قربهما الدلالي. المسافة بين "قطة" و"كلب" تساوي تمامًا المسافة بين "قطة" و"ديمقراطية". هل هذا معقول؟

السؤال الذي يقودنا طوال هذا الفصل هو: **هل نستطيع أن نجعل الآلة "تتعلّم" إحداثيات لكل كلمة في فضاء رياضي متعدد الأبعاد، بحيث تكون الكلمات متقاربة المعنى متقاربة في الإحداثيات أيضًا؟** وإذا استطعنا ذلك، فهل يمكن أن تنبثق من هذا الفضاء خصائص جبرية مذهلة، مثل أن:


> **v → (ملك) − v → (رجل) + v → (امرأة)≈v → (ملكة)**


هذا بالضبط ما حقّقه توماس ميكولوف وفريقه في Google عام 2013 بنموذج **Word2Vec**، وهو أحد أهم الاختراقات في تاريخ معالجة اللغة الطبيعية الحديثة. هذا الفصل هو حجر الأساس الذي سيجعلك تفهم لاحقًا كيف تعمل طبقة `nn.Embedding` في كل نموذج لغوي ضخم تستخدمه اليوم — من BERT إلى GPT-4 إلى LLaMA. فبدون فهم Word2Vec، ستتعامل مع طبقة التضمين كصندوق أسود سحري؛ وبعد هذا الفصل، ستفهم بالضبط *لماذا* ينجح هذا الصندوق.

---


---

## 3. 🟡 الشرح المتدرّج: من الحدس إلى الرياضيات إلى الكود

### 3.1 الفرضية التوزيعية: "تُعرف الكلمة من رفقتها"

اسأل نفسك سؤالًا بسيطًا: كيف تعرف أنت، كإنسان، معنى كلمة لم تسمع بها من قبل؟ لنفترض أنك قرأت الجملة التالية:

> "تناول الفيل كمية كبيرة من الـ**زبزوب** في الحديقة."

أنت لا تعرف كلمة "زبزوب" (لأنني اخترعتها الآن)، لكن حدسك اللغوي يخبرك فورًا أنها على الأرجح **نوع من النبات أو الطعام**. كيف عرفت ذلك؟ لم تَرَ تعريفًا في القاموس — لقد استنتجت المعنى *من السياق المحيط بالكلمة*. هذه هي بالضبط الفكرة التي صاغها اللغوي جون فيرث عام 1957 في مقولته الشهيرة:

> *"You shall know a word by the company it keeps"* — ستعرف الكلمة من خلال الصحبة التي تُرافقها.

هذه هي **الفرضية التوزيعية** (Distributional Hypothesis): الكلمات التي تظهر في سياقات متشابهة تميل إلى أن تحمل معاني متشابهة. "قطة" و"كلب" يظهران غالبًا بجوار كلمات مثل "أليف"، "يأكل"، "حديقة"، "بيت" — بينما "ديمقراطية" تظهر بجوار "انتخابات"، "برلمان"، "حكومة". التشابه في السياق ⟵ تشابه في المعنى.

Word2Vec يُترجم هذه الفكرة اللغوية الفلسفية إلى **مسألة تعلّم آلي محض**: درّب شبكة عصبية بسيطة جدًا (طبقة واحدة مخفية، بلا دوال تفعيل غير خطية حتى!) على مهمة وهمية — **التنبؤ بالسياق من الكلمة، أو التنبؤ بالكلمة من السياق**. لكن الهدف الحقيقي ليس التنبؤ بحد ذاته، بل **الأوزان الداخلية** التي تتعلّمها الشبكة أثناء محاولتها حل هذه المهمة. هذه الأوزان ستكون هي التضمينات (Embeddings) التي نريدها.

> 💡 **نقطة محورية يجب أن ترسخ في ذهنك:** Word2Vec ليس هدفه النهائي أن يكون "متنبئًا" جيدًا. مهمة التنبؤ هي مجرد **ذريعة تدريبية** (Pretext Task) أو ما يُسمى اليوم Self-Supervised Learning. المنتج الحقيقي الذي نريده هو الأوزان الوسيطة، لا المخرجات.

---

### 3.2 نافذة السياق (Context Window)

قبل أن ندخل في المعماريتين، نحتاج تعريفًا عمليًا للسياق. نُحدّد حجم نافذة m (مثلًا m = 2)، وبالنسبة لكل كلمة مركزية $w_{t}$ في الجملة، نعتبر الكلمات ضمن مسافة m قبلها وبعدها هي "سياقها".

مثال: الجملة "الذكاء الاصطناعي يغيّر العالم بسرعة كبيرة" مع m = 2 ومركز الكلمة = "يغيّر":

```
الذكاء   الاصطناعي   [يغيّر]   العالم   بسرعة
  ↑سياق    ↑سياق      مركز     سياق↓    سياق↓
```

من هذه الجملة الواحدة فقط، ننتج أزواج تدريب (مركز، سياق) متعددة بتحريك النافذة على كل كلمة بدورها تكون مركزًا.

---

### 3.3 المعمارية الأولى: CBOW (Continuous Bag of Words)

**السؤال الذي يطرحه CBOW:** "لدي مجموعة كلمات سياق حولي، فما هي الكلمة المركزية الأرجح التي ينبغي أن تكون هنا؟"

بمعنى آخر: المدخل هو **متوسط** تضمينات كلمات السياق، والمخرج هو توزيع احتمالي على كل كلمات المفردات، نريد أن تكون الكلمة المركزية الصحيحة هي الأعلى احتمالًا.


> **$v^{context} = (1) / (2m)\sum_{ - m \le j \le m, j \ne 0}v_{w_{t + j}}$**


**البنية الكاملة:**

1. **طبقة الإدخال**: مصفوفة $W_{in}\in\mathbb{R}^{V × d}$ حيث V = حجم المفردات، d = أبعاد التضمين (مثلًا 100 أو 300). كل صف هو تضمين كلمة واحدة.
2. **الإسقاط (Projection)**: نأخذ متوسط متجهات تضمين كلمات السياق.
3. **طبقة الإخراج**: مصفوفة $W_{out}\in\mathbb{R}^{d × V}$، نضرب فيها متجه السياق لنحصل على "درجات" (logits) لكل كلمة في المفردات: z = v^₍context₎ᵀW₍out₎
4. **Softmax**: P(w₍t₎|context) = (exp(z₍w₍t₎₎)) / (∑ₖ₌₁⁽V⁾exp(zₖ))
5. **دالة الخسارة**: Cross-Entropy بين التوزيع المتوقع والكلمة الصحيحة الفعلية.

> 🧠 **صندوق تعمّق (Deep Dive): لماذا لا توجد دالة تفعيل غير خطية بين الطبقتين؟**
> هذا قرار معماري متعمّد من ميكولوف. الهدف الأساسي من Word2Vec هو **السرعة** — يجب أن يتدرّب على مليارات الكلمات في وقت معقول على عتاد 2013 المتواضع. إزالة اللاخطية (tanh/sigmoid في الطبقة المخفية، كما كان معتادًا في نماذج اللغة العصبية السابقة مثل Bengio 2003) تجعل التدريب أسرع بعشرات المرات، لأن معظم الكلفة الحسابية في النماذج القديمة كانت في الطبقة المخفية غير الخطية الكبيرة. Word2Vec ضحّى بالتعبيرية (Expressiveness) من أجل **قابلية التوسّع (Scalability)** — وهذه مقايضة ستراها مرارًا وتكرارًا في هندسة LLM: أحيانًا نموذج أبسط + بيانات أكثر > نموذج معقّد + بيانات أقل.

---

### 3.4 المعمارية الثانية: Skip-gram

**السؤال الذي يطرحه Skip-gram:** "أمامي كلمة واحدة، فما هي الكلمات التي يُرجَّح وجودها حولها؟"

هذه هي المعمارية المعكوسة تمامًا لـ CBOW: المدخل كلمة مركزية واحدة، والمخرج محاولة التنبؤ بكل كلمة من كلمات السياق (بشكل مستقل).


> **$\max\prod_{ - m \le j \le m, j \ne 0}P(w_{t + j}\mid w_{t})$**


أو بصيغة اللوغاريتم السلبي (دالة الخسارة التي نُصغّرها فعليًا):


> **$J(\theta) = - (1) / (T)\sum_{t=1}^{\mathsf{T}}\sum_{ - m \le j \le m, j \ne 0}logP(w_{t + j}\mid w_{t};\theta)$**


وكل احتمال شرطي يُحسب أيضًا بـ Softmax على كامل المفردات:


> **$P(w_{O}\mid w_{I}) = (\exp(v_{w_{O}}^{′⊤}v_{w_{I}})) / (\sum_{k=1}^{V}\exp(v_{k}^{′⊤}v_{w_{I}}))$**


حيث $v_{w_{I}}$ هو تضمين الكلمة المدخلة (من $W_{in}$)، و $v_{w_{O}}^{′}$ هو تضمين كلمة الإخراج (من $W_{out}$). **لاحظ أن لكل كلمة تضمينين منفصلين**: واحد عندما تكون "مركزًا" (Input/Center Vector) وآخر عندما تكون "سياقًا" (Output/Context Vector). في النهاية، التضمين النهائي المُستخدَم عمليًا هو عادةً $W_{in}$ فقط (أو أحيانًا متوسط الاثنين).

> ⚖️ **لماذا Skip-gram أفضل عادة من CBOW عمليًا، رغم أن CBOW "أسرع"؟**
> CBOW يُنتج عيّنة تدريب واحدة من كل نافذة سياق (يُنعّم/يُمتوسط كل السياق في متجه واحد)، بينما Skip-gram يُنتج 2m عيّنة تدريب من نفس النافذة (زوج منفصل لكل كلمة سياق). هذا يعني أن Skip-gram يرى بيانات تدريب أكثر فعليًا من نفس النص، وهو ما يجعله أداءً أفضل خاصة مع **الكلمات النادرة** (Rare Words) — لأن كل ظهور للكلمة النادرة كمركز يُولّد عدّة أزواج تدريب مباشرة لها، بينما في CBOW تُمتوسط مساهمتها مع كلمات أخرى فتضعف إشارتها. الثمن: Skip-gram أبطأ في التدريب لأنه يعالج عيّنات أكثر.

---

### 3.5 المشكلة الحسابية الكبرى: Softmax على مليون كلمة!

توقّف هنا وتأمّل المقام (Denominator) في معادلة Softmax أعلاه: $\sum_{k=1}^{V}\exp( \cdot )$. إذا كان حجم المفردات V = 1, 000, 000 كلمة (شائع جدًا في مجموعات بيانات حقيقية)، فهذا يعني أنه **لكل خطوة تدريب واحدة، لكل كلمة واحدة في الجملة**، يجب أن نحسب مليون عملية ضرب نقطي (Dot Product) ثم مليون أُس (exponential) فقط لحساب احتمال **كلمة واحدة صحيحة**! وهذا يتكرر لكل كلمة في مجموعة بيانات تحتوي مليارات الكلمات.

هذه الكلفة الحسابية غير قابلة للتطبيق عمليًا (O(V) لكل عيّنة). هنا يأتي الاختراع الثاني الأهمّ في ورقة ميكولوف الثانية (Mikolov et al., 2013b) — **Negative Sampling**.

---

### 3.6 Negative Sampling: الحل العبقري البسيط

**الفكرة الجوهرية:** بدلًا من طرح سؤال معقّد جدًا ("من بين مليون كلمة محتملة، ما احتمال كل واحدة؟")، لنُحوّل المهمة بالكامل إلى **سؤال تصنيف ثنائي بسيط جدًا**:

> "هل هذا الزوج (كلمة مركزية، كلمة سياق) هو زوج **حقيقي** ظهر فعلًا معًا في النص، أم هو زوج **مُزيَّف** اخترعناه عشوائيًا؟"

لكل عيّنة تدريب حقيقية (موجبة) مثل (`يغيّر`, `الاصطناعي`)، نولّد k عيّنات سلبية مزيّفة عشوائيًا، مثل (`يغيّر`, `موزة`)، (`يغيّر`, `اقتصاد`)... إلخ، بافتراض أن هذه الكلمات لم تظهر فعليًا كسياق لـ"يغيّر" في هذا الموضع. (k تتراوح عادة بين 5-20 للمجموعات الصغيرة، و2-5 للمجموعات الضخمة).

الآن بدلًا من Softmax على V كلمة، نستخدم **Sigmoid بسيط** على 1 + k أزواج فقط! التعقيد الحسابي ينخفض من O(V) إلى O(k) حيث k≪V — تخفيض هائل!

**دالة الخسارة الجديدة (لعيّنة واحدة في Skip-gram):**


> **$J_{neg}(\theta) = - \log\sigma(v_{w_{O}}^{′⊤}v_{w_{I}}) - \sum_{i=1}^{k}𝔼_{w_{i}~P_{n}(w)}[\log\sigma( - v_{w_{i}}^{′⊤}v_{w_{I}})]$**


حيث σ هي دالة السيجمويد، والحدّ الأول يدفع الزوج الحقيقي ليُعطي احتمالًا قريبًا من 1، والحدّ الثاني يدفع كل زوج سلبي ليُعطي احتمالًا قريبًا من 0 (لاحظ الإشارة السالبة داخل σ( − · ) التي تحقق ذلك).

**من أين تُسحب الكلمات السلبية؟** هنا تفصيلة هندسية بديعة من الورقة الأصلية: لا نسحبها بالتردد الخام (Unigram Frequency) المباشر P(w)، بل بتردد **مُعدَّل بالأُس 3/4**:


> **$P_{n}(w) = (f(w)^{3/4}) / (\sum_{w^{′}}f(w^{′})^{3/4})$**


**لماذا بالضبط الأُس 3/4؟** لأنه يُحدث توازنًا ذكيًا: يُقلّل قليلًا من هيمنة الكلمات شديدة التكرار (مثل أدوات الربط "من"، "في"، "على" في العربية، أو "the/a" في الإنجليزية) بحيث لا تُسحَب كعيّنة سلبية بكثرة مُبالغ فيها، بينما يرفع قليلًا من فرصة ظهور الكلمات النادرة كعيّنات سلبية، مقارنة بالسحب العشوائي المباشر بالتردد الخام. جرّب حساب: كلمة بتردد 0.9 (شائعة جدًا) تُصبح $0.9^{0.75}\approx 0.92$ (تغيّر طفيف)، بينما كلمة بتردد 0.01 (نادرة) تُصبح $0.01^{0.75}\approx 0.032$ (قفزة نسبية كبيرة في فرصة ظهورها!). هذه التفصيلة الصغيرة ثبت تجريبيًا أنها تُحسّن جودة التضمينات بشكل ملموس.

---

### 3.7 Hierarchical Softmax (بديل سريع ذكرًا لا تطبيقًا)

طريقة أخرى مذكورة في الورقة الأصلية لتفادي Softmax الكامل: نبني شجرة ثنائية هوفمان (Huffman Tree) حيث كل كلمة في المفردات هي ورقة (Leaf)، والكلمات الأكثر تكرارًا تكون أقرب للجذر (مسار أقصر). احتمال الكلمة يُحسب كحاصل ضرب احتمالات القرارات الثنائية (يسار/يمين) على طول المسار من الجذر إلى الورقة، فيصبح التعقيد O(logV) بدلًا من O(V). عمليًا، **Negative Sampling تفوّقت عليها في الانتشار** بسبب بساطة تطبيقها وسرعتها الفعلية الأعلى، لذا سنركّز الكود عليها.

---

### 3.8 الكود: بناء Skip-gram with Negative Sampling من الصفر بـ PyTorch

لنبنِ الآن نموذجًا تدريبيًا كاملًا، بأحدث ممارسات Python 3.13 وPyTorch.

```python
"""
skip_gram_negative_sampling.py
تطبيق كامل لـ Skip-gram with Negative Sampling من الصفر.
Python 3.13+ | PyTorch 2.x
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader

SEED = 42
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------------
# 1) بناء المفردات وتوزيع السحب العشوائي للعيّنات السلبية (Noise Distribution)
# ---------------------------------------------------------------------
@dataclass
class Vocabulary:
    word2idx: dict[str, int] = field(default_factory=dict)
    idx2word: dict[int, str] = field(default_factory=dict)
    freqs: Counter[str] = field(default_factory=Counter)

    @classmethod
    def build(cls, tokenized_sentences: list[list[str]], min_count: int = 2) -> "Vocabulary":
        vocab = cls()
        counter: Counter[str] = Counter()
        for sent in tokenized_sentences:
            counter.update(sent)
        # نحتفظ فقط بالكلمات التي تكررت min_count مرة على الأقل
        kept_words = [w for w, c in counter.items() if c >= min_count]
        for idx, word in enumerate(kept_words):
            vocab.word2idx[word] = idx
            vocab.idx2word[idx] = word
        vocab.freqs = Counter({w: counter[w] for w in kept_words})
        return vocab

    def __len__(self) -> int:
        return len(self.word2idx)

    def negative_sampling_distribution(self, power: float = 0.75) -> np.ndarray:
        """يبني توزيع الاحتمال P_n(w) ∝ freq(w)^0.75 المُستخدم لسحب العيّنات السلبية."""
        freqs_sorted = np.array(
            [self.freqs[self.idx2word[i]] for i in range(len(self))], dtype=np.float64
        )
        adjusted = freqs_sorted ** power
        return adjusted / adjusted.sum()


def simple_tokenize(text: str) -> list[str]:
    """محاكاة مبسّطة لمحلّل نصوص (في الإنتاج استخدم tokenizer حقيقي من الفصل السادس)."""
    text = text.lower()
    return re.findall(r"[\w']+", text)


# ---------------------------------------------------------------------
# 2) توليد أزواج (مركز، سياق) من النصوص
# ---------------------------------------------------------------------
def generate_skipgram_pairs(
    tokenized_sentences: list[list[str]],
    vocab: Vocabulary,
    window_size: int = 2,
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for sentence in tokenized_sentences:
        indices = [vocab.word2idx[w] for w in sentence if w in vocab.word2idx]
        n = len(indices)
        for center_pos in range(n):
            # حجم نافذة ديناميكي (dynamic window) -- حيلة تحسين من الورقة الأصلية:
            # النوافذ الأصغر تُعطى وزنًا أكبر ضمنيًا بسحب حجم عشوائي <= window_size
            dynamic_window = rng.integers(1, window_size + 1)
            start = max(0, center_pos - dynamic_window)
            end = min(n, center_pos + dynamic_window + 1)
            for context_pos in range(start, end):
                if context_pos != center_pos:
                    pairs.append((indices[center_pos], indices[context_pos]))
    return pairs


# ---------------------------------------------------------------------
# 3) Dataset بـ PyTorch مع Negative Sampling مدمج
# ---------------------------------------------------------------------
class SkipGramNegSamplingDataset(Dataset):
    def __init__(
        self,
        pairs: list[tuple[int, int]],
        vocab_size: int,
        noise_dist: np.ndarray,
        num_negatives: int = 5,
    ) -> None:
        self.pairs = pairs
        self.vocab_size = vocab_size
        self.noise_dist = noise_dist
        self.num_negatives = num_negatives

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int, np.ndarray]:
        center, context = self.pairs[idx]
        negatives = rng.choice(
            self.vocab_size, size=self.num_negatives, p=self.noise_dist, replace=True
        )
        return center, context, negatives


def collate_fn(
    batch: list[tuple[int, int, np.ndarray]]
) -> tuple[Tensor, Tensor, Tensor]:
    centers, contexts, negatives = zip(*batch)
    return (
        torch.tensor(centers, dtype=torch.long),
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(np.stack(negatives), dtype=torch.long),
    )


# ---------------------------------------------------------------------
# 4) النموذج: مصفوفتا تضمين منفصلتان (in/out) بحسب الورقة الأصلية
# ---------------------------------------------------------------------
class SkipGramNegSampling(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 100) -> None:
        super().__init__()
        self.center_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self._init_weights(embedding_dim)

    def _init_weights(self, embedding_dim: int) -> None:
        # تهيئة بتوزيع منتظم ضيّق — ممارسة شائعة في Word2Vec الأصلي
        init_range = 0.5 / embedding_dim
        nn.init.uniform_(self.center_embeddings.weight, -init_range, init_range)
        nn.init.zeros_(self.context_embeddings.weight)

    def forward(self, center: Tensor, context: Tensor, negatives: Tensor) -> Tensor:
        """
        center:    (batch,)
        context:   (batch,)
        negatives: (batch, k)
        يُعيد: الخسارة القياسية (scalar)
        """
        v_center = self.center_embeddings(center)          # (batch, d)
        v_context = self.context_embeddings(context)       # (batch, d)
        v_negatives = self.context_embeddings(negatives)   # (batch, k, d)

        # الحد الموجب: log σ(v'ᵀ_context · v_center)
        pos_score = torch.sum(v_center * v_context, dim=1)          # (batch,)
        pos_loss = torch.nn.functional.logsigmoid(pos_score)        # (batch,)

        # الحد السلبي: Σ log σ(-v'ᵀ_neg · v_center)
        neg_score = torch.bmm(v_negatives, v_center.unsqueeze(2)).squeeze(2)  # (batch, k)
        neg_loss = torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)     # (batch,)

        total_loss = -(pos_loss + neg_loss)   # نُصغّر السالب (= نُعظّم الاحتمال)
        return total_loss.mean()

    def get_word_vectors(self) -> Tensor:
        """التضمين النهائي المُستخدم عمليًا = متجهات المركز فقط (الممارسة الأشيع)."""
        return self.center_embeddings.weight.detach()


# ---------------------------------------------------------------------
# 5) حلقة التدريب الكاملة
# ---------------------------------------------------------------------
def train_skipgram(
    tokenized_sentences: list[list[str]],
    embedding_dim: int = 100,
    window_size: int = 3,
    num_negatives: int = 5,
    min_count: int = 1,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.01,
    device: str | None = None,
) -> tuple[SkipGramNegSampling, Vocabulary]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocabulary.build(tokenized_sentences, min_count=min_count)
    pairs = generate_skipgram_pairs(tokenized_sentences, vocab, window_size)
    noise_dist = vocab.negative_sampling_distribution()

    dataset = SkipGramNegSamplingDataset(pairs, len(vocab), noise_dist, num_negatives)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )

    model = SkipGramNegSampling(len(vocab), embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for center, context, negatives in loader:
            center = center.to(device)
            context = context.to(device)
            negatives = negatives.to(device)

            optimizer.zero_grad()
            loss = model(center, context, negatives)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * center.size(0)

        avg_loss = total_loss / len(dataset)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    return model, vocab
```

لاحظ النقطة الهندسية الدقيقة: استخدمنا `torch.nn.functional.logsigmoid` بدلًا من `torch.log(torch.sigmoid(x))`. لماذا؟ لأن `logsigmoid` **أكثر استقرارًا عدديًا** (Numerically Stable) — إذا كانت x سالبة جدًا، فإن σ(x) تقترب من الصفر، و log(0) ينتج `-inf` أو `NaN`؛ بينما `logsigmoid` يُحسب بصيغة رياضية مكافئة تتجنّب هذا الانفجار العددي تمامًا (`-softplus(-x)`). **هذه حيلة ستراها تتكرر في كل مكان في PyTorch** — ابحث دائمًا عن النسخة "المدمجة رقميًا" (Fused/Stable) لأي دالة قبل أن تبنيها يدويًا من مكوناتها.

---

### 3.9 GloVe: الطريق الآخر — العدّ بدلًا من التنبؤ

بينما كان Word2Vec يحلّ المشكلة بطريقة **تنبؤية محلية** (ينظر إلى نافذة صغيرة في كل مرة)، جاء فريق ستانفورد (Pennington, Socher, Manning, 2014) بسؤال مختلف: **لماذا لا نستفيد من الإحصائيات العامة لكامل المجموعة (Corpus) دفعة واحدة؟**

**الخطوة الأولى في GloVe:** ابنِ **مصفوفة التعايش المشترك** (Co-occurrence Matrix) X حيث Xᵢⱼ = عدد المرات التي ظهرت فيها الكلمة j ضمن نافذة سياق الكلمة i عبر **كامل** مجموعة النصوص (وليس batch واحد فقط).

**الملاحظة العبقرية لفريق GloVe:** ليست القيم الخام $X_{ij}$ هي الأهم، بل **نِسَب الاحتمالات** بين كلمتين بالنسبة لكلمة ثالثة (probe word) تحمل المعنى الحقيقي. مثالهم الشهير في الورقة الأصلية:

| النسبة | k=solid (صلب) | k=gas (غاز) | k=water (ماء) | k=fashion (موضة) |
|---|---|---|---|---|
| P(k∣ice) | كبيرة | صغيرة | كبيرة | صغيرة |
| P(k∣steam) | صغيرة | كبيرة | كبيرة | صغيرة |
| (P(k∣ice)) / (P(k∣steam)) | **كبيرة** | **صغيرة** | $\approx 1$ | $\approx 1$ |

عندما تكون k مرتبطة بـ"ice" (جليد) فقط مثل "solid"، تكون النسبة كبيرة جدًا. عندما ترتبط بـ"steam" (بخار) فقط مثل "gas"، تكون النسبة صغيرة جدًا. وعندما ترتبط بكليهما ("water") أو بلا منهما ("fashion")، تقترب النسبة من 1. **هذه النسبة بالذات** هي الإشارة الأنقى للمعنى — أنقى من الاحتمالات الخام نفسها.

بناءً على هذا الاستنتاج، يشتق GloVe دالة خسارة من نوع **المربعات الصغرى الموزونة** (Weighted Least Squares):


> **$J = \sum_{i, j=1}^{V}f(X_{ij})(v_{i}^{⊤}v~_{j} + b_{i} + b~_{j} - logX_{ij})^{2}$**


حيث $f(X_{ij})$ هي دالة موازنة (Weighting Function) تُخفّف من تأثير الأزواج شديدة التكرار (مثل أدوات الربط) حتى لا تُهيمن على التدريب، وتُهمل الأزواج التي لم تتعايش أبدًا ($X_{ij} = 0$، حيث log0 غير مُعرَّف):


> **f(x) = {(x/x₍max₎)⁽α⁾if x<x₍max₎1otherwise**


عادة $x_{\max} = 100$ و $\alpha = 0.75$ (لاحظ: نفس الأُس 3/4 يظهر مجددًا! ليس صدفة — إنه رقم تجريبي جيد لتخفيف هيمنة التكرارات العالية في عدة سياقات).

```python
"""
glove_cooccurrence.py
بناء مصفوفة التعايش المشترك كخطوة تمهيدية لـ GloVe (الخطوة الأغلى حسابيًا).
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np


def build_cooccurrence_matrix(
    tokenized_sentences: list[list[str]],
    vocab: "Vocabulary",
    window_size: int = 5,
) -> dict[tuple[int, int], float]:
    """
    يبني مصفوفة تعايش مرجّحة بالمسافة (أقرب كلمة للمركز = وزن أعلى).
    نستخدم dict متفرّق (sparse) لأن أغلب الأزواج X_ij = 0.
    """
    cooccurrence: dict[tuple[int, int], float] = defaultdict(float)

    for sentence in tokenized_sentences:
        indices = [vocab.word2idx[w] for w in sentence if w in vocab.word2idx]
        n = len(indices)
        for i, center in enumerate(indices):
            start, end = max(0, i - window_size), min(n, i + window_size + 1)
            for j in range(start, end):
                if j == i:
                    continue
                distance = abs(i - j)
                weight = 1.0 / distance  # كلما بعُدت الكلمة، قلّ وزن تعايشها
                cooccurrence[(center, indices[j])] += weight

    return cooccurrence


def glove_weighting_function(x: np.ndarray, x_max: float = 100.0, alpha: float = 0.75) -> np.ndarray:
    """دالة الموازنة f(X_ij) من ورقة GloVe الأصلية."""
    return np.where(x < x_max, (x / x_max) ** alpha, 1.0)
```

تدريب GloVe الكامل يتطلّب تحسين J بالتدرّج العشوائي عبر كل الأزواج غير الصفرية في المصفوفة — تمرين ممتاز موسّع سنتركه في قسم التمارين، لأن التركيز الهندسي الأهم هنا هو **فهم الفرق الفلسفي** بين النهجين، لا إعادة تطبيق GloVe بالكامل (نادرًا ما يُدرَّب GloVe من الصفر اليوم؛ عادة تُستخدم أوزان مُدرَّبة مسبقًا).

---

## 4. 🧪 مثال محلول خطوة بخطوة (End-to-End)

لنأخذ مجموعة نصوص عربية صغيرة جدًا كي نُتابع الحساب يدويًا ثم بالكود.

**النصوص:**
```
الملك يحكم البلاد بعدل
الملكة تحكم البلاد بحكمة
الرجل يعمل في المصنع
المرأة تعمل في المستشفى
```

**الخطوة 1 — بناء المفردات** (بعد إزالة أدوات الربط البسيطة للتوضيح):
`{الملك, يحكم, البلاد, بعدل, الملكة, تحكم, بحكمة, الرجل, يعمل, المصنع, المرأة, المستشفى}` $\to V = 12$

**الخطوة 2 — توليد أزواج Skip-gram** بنافذة m = 1 من الجملة الأولى "الملك يحكم البلاد بعدل":
```
(الملك, يحكم)
(يحكم, الملك)
(يحكم, البلاد)
(البلاد, يحكم)
(البلاد, بعدل)
(بعدل, البلاد)
```

**الخطوة 3 — لعيّنة واحدة** `(center=الملك, context=يحكم)`:
- نسحب k = 2 كلمات سلبية عشوائيًا بتوزيع $P_{n}$، لنفترض أنها سحبت: `المستشفى`، `المصنع`.
- نحسب: $v_{(}$الملك$_{)} \cdot v_{(}$يحكم₎⁽′⁾ (نريده كبيرًا موجبًا)
- نحسب: $v_{(}$الملك$_{)} \cdot v_{(}$المستشفى₎⁽′⁾ و $v_{(}$الملك$_{)} \cdot v_{(}$المصنع₎⁽′⁾ (نريدهما كبيرين سالبين)
- الخسارة = − logσ(score₍pos₎) − logσ( − score₍neg1₎) − logσ( − score₍neg2₎)

**بعد مئات التكرارات على كل الجمل**، الشبكة تتعلّم تدريجيًا أن `الملك` و`الملكة` يظهران في سياقات متشابهة (`يحكم/تحكم`, `البلاد`)، فتتقارب متجهاتهما، وكذلك `الرجل`/`المرأة` يتقاربان بحكم سياقهما المشترك (`يعمل`). والأهم: الاتجاه من `الرجل`→`المرأة` في الفضاء المتجهي يصبح *مشابهًا جدًا* للاتجاه من `الملك`→`الملكة` — لأن كلا الزوجين "يحمل نفس العلاقة الدلالية" (مذكّر↔مؤنث) ضمن سياقات مماثلة البنية. هذا هو سرّ المعادلة الشهيرة king − man + woman≈queen.

**الكود للتحقق من هذا بعد التدريب:**

```python
def cosine_similarity(a: Tensor, b: Tensor) -> Tensor:
    return torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))


def most_similar(
    word: str, vocab: Vocabulary, embeddings: Tensor, top_k: int = 5
) -> list[tuple[str, float]]:
    if word not in vocab.word2idx:
        raise KeyError(f"الكلمة '{word}' غير موجودة في المفردات")

    word_vec = embeddings[vocab.word2idx[word]]
    similarities = torch.nn.functional.cosine_similarity(
        embeddings, word_vec.unsqueeze(0), dim=1
    )
    top_indices = torch.topk(similarities, top_k + 1).indices.tolist()

    results = [
        (vocab.idx2word[idx], similarities[idx].item())
        for idx in top_indices
        if vocab.idx2word[idx] != word
    ][:top_k]
    return results


def analogy(
    a: str, b: str, c: str, vocab: Vocabulary, embeddings: Tensor, top_k: int = 3
) -> list[tuple[str, float]]:
    """يحل المعادلة: a is to b as c is to ?  (مثال: رجل:ملك :: امرأة:؟)"""
    vec = (
        embeddings[vocab.word2idx[b]]
        - embeddings[vocab.word2idx[a]]
        + embeddings[vocab.word2idx[c]]
    )
    similarities = torch.nn.functional.cosine_similarity(
        embeddings, vec.unsqueeze(0), dim=1
    )
    excluded = {vocab.word2idx[a], vocab.word2idx[b], vocab.word2idx[c]}
    top_indices = torch.topk(similarities, top_k + len(excluded)).indices.tolist()
    results = [
        (vocab.idx2word[idx], similarities[idx].item())
        for idx in top_indices
        if idx not in excluded
    ][:top_k]
    return results


# مثال استخدام (بافتراض تدريب كافٍ على مجموعة بيانات كبيرة بما يكفي):
# model, vocab = train_skipgram(large_corpus, embedding_dim=100, epochs=100)
# vectors = model.get_word_vectors()
# print(most_similar("ملك", vocab, vectors))
# print(analogy("رجل", "ملك", "امرأة", vocab, vectors))  # نتوقع: ملكة
```

> ⚠️ **ملاحظة واقعية مهمّة:** المعادلة التناظرية الشهيرة (king − man + woman = queen) تعمل بشكل مبهر في الأوراق البحثية الأصلية لأنها دُرِّبت على **مليارات** الكلمات (Google News Corpus بحجم 100 مليار كلمة!). على مجموعة بيانات صغيرة توضيحية من بضع جمل كما أعلاه، **لن تحصل على نتائج مبهرة مماثلة** — هذا طبيعي تمامًا، فالتضمينات الجيدة تحتاج كمًّا هائلًا من البيانات لتتعلم أنماطًا دلالية موثوقة إحصائيًا.

---

## 5. 💡 نصائح وحيل (Tips & Tricks)

1. **Subsampling للكلمات شديدة التكرار**: في الورقة الأصلية، تُحذف كلمات مثل "the/في/من" من التدريب باحتمال معين قبل حتى توليد الأزواج، بصيغة: P(discard) = 1 − √(t/f(w)) حيث $t\approx 10^{ − 5}$. هذا يمنع هذه الكلمات عديمة المعنى تقريبًا من إغراق إشارة التدريب.
2. **أبعاد التضمين (d)**: القيم الشائعة 100-300. أبعاد أكبر تلتقط فروقًا دلالية أدقّ لكن تحتاج بيانات أكثر لتجنّب الإفراط في المطابقة (Overfitting) وتزيد الكلفة الحسابية.
3. **حجم النافذة الديناميكي**: كما رأينا في الكود، اختيار حجم نافذة عشوائي لكل عيّنة (بدلًا من ثابت) يُحسّن الجودة لأنه يُعطي وزنًا ضمنيًا أكبر للكلمات الأقرب للمركز.
4. **التهيئة (Initialization) المختلفة للمصفوفتين**: لاحظ في كودنا أننا هيّأنا `context_embeddings` بالأصفار بينما `center_embeddings` بتوزيع منتظم صغير — هذه ممارسة قياسية في تطبيقات Word2Vec الموثوقة (مثل Gensim) تُحسّن استقرار التدريب المبكر.
5. **استخدم مكتبة Gensim للإنتاج الفعلي**: لا تُعد اختراع العجلة؛ في المشاريع الحقيقية استخدم `gensim.models.Word2Vec` المُحسّنة بلغة C تحت الغطاء، أو استخدم تضمينات مُدرَّبة مسبقًا (fastText, GloVe الرسمية).
6. **لا تنسَ Normalization قبل حساب التشابه**: تشابه جيب التمام (Cosine Similarity) يتطلب أن تكون المتجهات ذات معنى متناسب الاتجاه بغضّ النظر عن المقدار — وهذا بالضبط ما تحسبه `F.cosine_similarity` تلقائيًا، لكن إن حسبت المسافة الإقليدية بدلًا من ذلك فتذكّر تطبيع المتجهات يدويًا أولًا.

---

## 6. ⚠️ أخطاء شائعة ومصائد

**❌ الخطأ 1: استخدام مصفوفة تضمين واحدة مشتركة بين center وcontext**

```python
# خطأ: استخدام نفس الطبقة للمركز والسياق
self.embeddings = nn.Embedding(vocab_size, dim)
score = self.embeddings(center) @ self.embeddings(context).T  # ❌ قد يسبب تآكل تدرّج غريب
```

✅ **الصحيح**: استخدم مصفوفتين منفصلتين كما فعلنا (`center_embeddings` و`context_embeddings`). استخدام مصفوفة واحدة مشتركة يجعل $v_{w} \cdot v_{w}$ (تشابه الكلمة مع نفسها) يدخل ضمنيًا في حسابات غير مقصودة ويُربك التحسين، رغم أنه يعمل تقنيًا، لكن النتائج التجريبية أسوأ بوضوح.

**❌ الخطأ 2: نسيان حذف الكلمات النادرة جدًا (أو عدم ضبط `min_count`)**

```python
vocab = Vocabulary.build(sentences, min_count=1)  # ❌ يُبقي كل كلمة ظهرت مرة واحدة فقط
```

الكلمات التي ظهرت مرة واحدة فقط في كامل المجموعة لا تملك إشارة إحصائية كافية لتعلّم تضمين ذي معنى — ستبقى عشوائية تقريبًا وتُهدر ذاكرة GPU. ✅ استخدم `min_count` بين 5-10 كحد أدنى معقول لمجموعات البيانات المتوسطة والكبيرة.

**❌ الخطأ 3: الخلط بين تضمين Word2Vec الثابت وتضمين Contextual الحديث**

```python
# خطأ مفاهيمي: توقع أن تضمين "بنك" يتغيّر حسب الجملة
vector_bank_river = word2vec_model["بنك"]   # ❌ نفس المتجه دائمًا!
vector_bank_money = word2vec_model["بنك"]   # ❌ متطابق تمامًا، رغم اختلاف المعنى!
```

تضمينات Word2Vec **ثابتة** (Static) — كل كلمة لها متجه واحد وحيد بغضّ النظر عن السياق الذي تظهر فيه. كلمة "بنك" (ضفة النهر) و"بنك" (مؤسسة مالية) ستحصلان على نفس المتجه بالضبط! هذا قيد جوهري سنحلّه لاحقًا في الفصل الثامن (RNN/LSTM) ثم بشكل كامل في فصول Transformer حيث التضمينات تصبح **سياقية** (Contextual) — متجه الكلمة يتغيّر ديناميكيًا حسب الجملة المحيطة بها.

**❌ الخطأ 4: مقارنة خسائر Word2Vec عبر إعدادات مختلفة من k (عدد العيّنات السلبية) كأنها قابلة للمقارنة مباشرة**

تغيير k يُغيّر بنية دالة الخسارة نفسها (عدد الحدود المجموعة)، لذا فإن قيمة الخسارة المطلقة بـ k = 5 لا تُقارَن مباشرة بقيمتها بـ k = 15. ✅ قارن دائمًا عبر مقياس خارجي ثابت (مثل أداء Analogy Task أو تشابه مع تقييم بشري) وليس قيمة دالة الخسارة الخام.

---

## 7. ⚖️ جدول مقارنة

| المعيار | CBOW | Skip-gram | GloVe |
|---|---|---|---|
| **المدخل → المخرج** | سياق → كلمة مركزية | كلمة مركزية → سياق | إحصائيات تعايش عامة |
| **نوع التعلّم** | تنبؤي محلي (Local) | تنبؤي محلي (Local) | عدّي شامل (Global Count-based) |
| **عدد عيّنات التدريب لكل نافذة** | 1 | 2m | يعتمد على حجم مصفوفة التعايش |
| **الأداء مع الكلمات النادرة** | ضعيف نسبيًا (يُمتوسط السياق) | أفضل | جيد (يستفيد من كامل الإحصاء) |
| **سرعة التدريب** | أسرع | أبطأ قليلًا | يتطلب بناء مصفوفة تعايش أولًا (مكلف ذاكرة) |
| **استغلال المعلومات الإحصائية العامة** | لا (نافذة محلية فقط) | لا (نافذة محلية فقط) | نعم (إحصائيات العالم كله دفعة واحدة) |
| **الاستخدام في الإنتاج الحديث** | نادر | أكثر شيوعًا من CBOW | يُستخدم كأوزان مُدرَّبة مسبقًا جاهزة |
| **يُعالج الكلمات خارج المفردات (OOV)؟** | لا | لا | لا (بخلاف fastText الذي يُعالجها بالـ character n-grams) |
| **سياقية التضمين** | ثابت (Static) | ثابت (Static) | ثابت (Static) |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] هل بنيت المفردات مع حدّ أدنى معقول للتكرار (`min_count`) لتفادي ضجيج الكلمات النادرة؟
- [ ] هل استخدمت توزيع $P_{n}(w)\propto f(w)^{3/4}$ للعيّنات السلبية بدلًا من التردد الخام أو التوزيع المنتظم؟
- [ ] هل استخدمت مصفوفتي تضمين منفصلتين (center/context) في Skip-gram أو CBOW؟
- [ ] هل طبّقت Subsampling للكلمات شديدة التكرار قبل توليد الأزواج؟
- [ ] هل اخترت d (أبعاد التضمين) بما يتناسب مع حجم بيانات التدريب المتاحة لديك (ليس أكبر مما تدعمه البيانات)؟
- [ ] هل تذكّرت أن هذه تضمينات **ثابتة غير سياقية**، وتجنّبت استخدامها في مهام تتطلب تمييز المعاني المتعددة لنفس الكلمة (Polysemy)؟
- [ ] هل استخدمت `logsigmoid` بدلًا من `log(sigmoid(x))` تجنّبًا لعدم الاستقرار العددي؟
- [ ] عند التقييم، هل استخدمت مقياسًا خارجيًا (Analogy Task, Similarity Benchmark) لا مجرد قيمة الخسارة النهائية؟
- [ ] في مشاريع حقيقية، هل فكّرت باستخدام تضمينات مُدرَّبة مسبقًا (Pretrained) بدلًا من التدريب من الصفر إن كانت بياناتك محدودة؟

---

## 9. 🎯 أسئلة مقابلات شخصية + إجابات نموذجية

**س1: ما الفرق الجوهري بين CBOW وSkip-gram، ومتى تفضّل كلًا منهما؟**

> CBOW يتنبأ بالكلمة المركزية من متوسط سياقها (يُنتج عيّنة تدريب واحدة لكل نافذة، وأسرع)، بينما Skip-gram يتنبأ بكل كلمة سياق انطلاقًا من الكلمة المركزية (يُنتج 2m عيّنة لكل نافذة، أبطأ لكنه يتعامل بشكل أفضل مع الكلمات النادرة لأن كل ظهور لها يُولّد إشارة تدريب مباشرة). عمليًا، يُفضَّل Skip-gram عند التعامل مع مجموعات بيانات صغيرة/متوسطة فيها كلمات نادرة مهمة، بينما CBOW مُفضَّل عند توفّر بيانات ضخمة جدًا وأولوية السرعة.

**س2: لماذا نحتاج Negative Sampling أصلًا؟ ولماذا لا نستخدم Softmax العادي؟**

> لأن Softmax العادي يتطلب حساب المقام على كامل حجم المفردات V (قد يصل لمليون كلمة)، في كل خطوة تدريب، لكل كلمة، مما يجعل التدريب غير قابل للتطبيق حسابيًا على نطاق واسع. Negative Sampling يُحوّل المسألة إلى تصنيف ثنائي بسيط بين زوج حقيقي وk أزواج مزيّفة، فيصبح التعقيد O(k) بدلًا من O(V)، وهو تخفيض هائل يجعل التدريب على مليارات الكلمات ممكنًا في وقت معقول.

**س3: لماذا يُستخدم الأُس 3/4 في توزيع العيّنات السلبية تحديدًا؟**

> لأنه يُحدث توازنًا تجريبيًا جيدًا: يُخفّض هيمنة الكلمات شديدة التكرار (مثل أدوات الربط) على عملية السحب العشوائي للعيّنات السلبية، بينما يرفع قليلًا فرصة سحب الكلمات النادرة نسبيًا مقارنة بسحبها حسب ترددها الخام المباشر. هذا الرقم (0.75) مُستخرج تجريبيًا من الورقة الأصلية وأثبت تفوّقه عمليًا على كل من التوزيع الموحّد (Uniform) والتوزيع الخام (Raw Unigram).

**س4: ما الفرق الفلسفي بين Word2Vec وGloVe؟**

> Word2Vec نموذج تنبؤي (Predictive) يتعلّم من نوافذ سياق محلية صغيرة عبر تمرير تدريجي على النص (Online)، بينما GloVe نموذج عدّي (Count-based) يبني أولًا مصفوفة تعايش مشترك إحصائية لكامل مجموعة النصوص دفعة واحدة، ثم يحلّلها عامليًا بأسلوب شبيه بالمربعات الصغرى الموزونة. يمكن اعتبار GloVe محاولة للاستفادة من أفضل ما في عالمين: إحصائيات العدّ الشاملة لمصفوفات التعايش التقليدية (مثل LSA) + الفضاء المتجهي المستمر ذو الأبعاد المنخفضة لـ Word2Vec.

**س5: لماذا تضمينات Word2Vec غير مناسبة لحل مشكلة تعدد المعاني (Polysemy)، وما الذي حلّها لاحقًا؟**

> لأن Word2Vec يُنتج متجهًا واحدًا ثابتًا لكل كلمة بصرف النظر عن السياق — فكلمة "عين" (في الوجه) و"عين" (نبع ماء) تحصلان على نفس المتجه بالضبط، لأن النموذج لا يرى الجملة الكاملة بل فقط نافذة سياق محلية عند التدريب، والمتجه النهائي يُخزَّن ثابتًا في جدول بحث واحد. الحل جاء لاحقًا مع النماذج السياقية مثل ELMo (باستخدام LSTM ثنائي الاتجاه) ثم بشكل أقوى بكثير مع آلية Self-Attention في المحوّلات (BERT، GPT)، حيث يُعاد حساب تمثيل الكلمة ديناميكيًا في كل مرة بناءً على كامل الجملة المحيطة بها.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المهمة: بناء "مُكتشف تشابه دلالي عربي" من نصوص حرة**

1. اجمع مجموعة نصوص عربية (يمكن استخدام مقالات ويكيبيديا العربية، أو أي مجموعة نصوص عربية مفتوحة لا تقل عن بضعة ملايين كلمة للحصول على نتائج معقولة).
2. طبّق الـ Tokenizer من الفصل السادس (BPE أو WordPiece) أو Tokenizer بسيط على مستوى الكلمة.
3. درّب نموذج Skip-gram with Negative Sampling باستخدام الكود المُقدَّم في هذا الفصل، مع تجربة قيم مختلفة لـ: `embedding_dim` (50، 100، 300)، `window_size` (2، 5، 10)، `num_negatives` (5، 15).
4. قيّم جودة التضمينات الناتجة عبر:
   - دالة `most_similar()` لاختبار كلمات معروفة (مثل: "ملك"، "جامعة"، "حاسوب").
   - دالة `analogy()` لاختبار علاقات مثل: `القاهرة : مصر :: الرياض : ؟` (نتوقع: السعودية).
   - تصوّر التضمينات بتقليل الأبعاد إلى بُعدين باستخدام t-SNE أو PCA ورسمها.

**هيكل بداية الكود:**

```python
"""
arabic_word_similarity_project.py
مشروع تطبيقي: مُكتشف تشابه دلالي عربي باستخدام Word2Vec.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# TODO 1: حمّل مجموعة نصوص عربية من ملف أو مكتبة (مثل datasets من HuggingFace)
def load_arabic_corpus(path: Path) -> list[str]:
    raise NotImplementedError("حمّل نصوصك هنا")


# TODO 2: نظّف ورمّز النصوص (استخدم simple_tokenize أو Tokenizer BPE من الفصل 6)
def preprocess(raw_texts: list[str]) -> list[list[str]]:
    raise NotImplementedError


# TODO 3: درّب النموذج باستخدام train_skipgram() المُعرَّفة في هذا الفصل
# model, vocab = train_skipgram(tokenized_sentences, embedding_dim=100, epochs=50)


# TODO 4: دالة تصوير التضمينات بعد تقليل الأبعاد
def visualize_embeddings(
    words: list[str], vocab: "Vocabulary", embeddings, output_path: str = "embeddings.png"
) -> None:
    indices = [vocab.word2idx[w] for w in words if w in vocab.word2idx]
    vectors = embeddings[indices].numpy()

    reduced = TSNE(n_components=2, random_state=42, perplexity=5).fit_transform(vectors)

    plt.figure(figsize=(10, 8))
    for i, word in enumerate(words):
        if vocab.word2idx.get(word) is None:
            continue
        x, y = reduced[i]
        plt.scatter(x, y)
        plt.annotate(word, (x, y), fontsize=12)
    plt.title("تصوّر التضمينات الدلالية (Word2Vec)")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"تم حفظ الرسم في: {output_path}")


# TODO 5 (تحدٍّ إضافي): قارن نتائج نموذجك المُدرَّب محليًا بنموذج fastText
# العربي المُدرَّب مسبقًا (Facebook AI)، وناقش الفروقات في الجودة والتغطية.
```

**معيار النجاح:** إذا استطاع نموذجك إرجاع كلمات ذات صلة منطقية حقيقية عند استدعاء `most_similar("طبيب")` (مثل: "مستشفى"، "ممرضة"، "مريض"، "علاج")، فقد نجحت في بناء تضمينات ذات معنى فعلي من الصفر.

---

## 11. 🔗 جسر للفصل التالي

لقد تعلّمنا في هذا الفصل كيف نُنتج متجهًا **ثابتًا** لكل كلمة بمعزل عن موقعها في الجملة. لكن بقي سؤال جوهري معلّق لم نحلّه بعد: ماذا عن **الجملة بأكملها**؟ كيف نُمثّل تسلسلًا كاملًا من الكلمات، حيث يهمّ **الترتيب** (فـ"الكلب عضّ الرجل" مختلفة تمامًا عن "الرجل عضّ الكلب" رغم أن كلتا الجملتين تحتويان نفس الكلمات بنفس التضمينات)؟

هذا بالضبط ما سنكتشفه في **الفصل الثامن**: سنبدأ بالشبكات العصبية المتكررة (RNN) التي تُعالج الكلمات كتسلسل زمني خطوة بخطوة، ذاكرتها تتراكم عبر الزمن؛ ثم سنكتشف لماذا تفشل RNN البسيطة في تذكّر المعلومات البعيدة (مشكلة تلاشي التدرّج — Vanishing Gradient)؛ وكيف حلّتها بنيتا LSTM وGRU ببوابات ذكية للتحكم بتدفّق المعلومات. هذا الفصل سيكون الحلقة الأخيرة في "عالم ما قبل Transformer"، ويُمهّد الطريق مباشرة لفهم **لماذا كانت الحاجة ماسّة** لاختراع آلية Self-Attention التي شرحناها بعمق في الفصل العاشر — لأن RNN وLSTM، كما سترى، تحملان قيدًا بنيويًا أساسيًا هو **التتابع الإجباري** (Sequential Processing) الذي يمنع التوازي الكامل على GPU، وهي بالضبط المشكلة التي أتت المحوّلات لحلّها.

---

## 12. 📚 مراجع للتعمّق

| المرجع | الوصف |
|---|---|
| Mikolov et al., 2013a — *"Efficient Estimation of Word Representations in Vector Space"* | الورقة الأصلية التي قدّمت CBOW وSkip-gram |
| Mikolov et al., 2013b — *"Distributed Representations of Words and Phrases and their Compositionality"* | الورقة التي قدّمت Negative Sampling وSubsampling |
| Pennington, Socher & Manning, 2014 — *"GloVe: Global Vectors for Word Representation"* | الورقة الأصلية لـ GloVe مع التحليل الرياضي الكامل لنسب الاحتمالات |
| Goldberg & Levy, 2014 — *"word2vec Explained"* | شرح رياضي تبسيطي ممتاز لاشتقاق Negative Sampling |
| Bojanowski et al., 2017 — *"Enriching Word Vectors with Subword Information"* (fastText) | امتداد Word2Vec لمعالجة الكلمات خارج المفردات عبر character n-grams |
| Firth, J.R., 1957 — *"A synopsis of linguistic theory"* | المصدر اللغوي الأصلي للفرضية التوزيعية |
| Levy & Goldberg, 2014 — *"Neural Word Embedding as Implicit Matrix Factorization"* | يُثبت أن Skip-gram with Negative Sampling مكافئ ضمنيًا لتحليل عاملي لمصفوفة PMI |
| Rong, X., 2014 — *"word2vec Parameter Learning Explained"* | اشتقاق تفصيلي خطوة بخطوة للتدرجات في CBOW وSkip-gram (مرجع ممتاز للمراجعة الرياضية العميقة) |
| مكتبة Gensim (الوثائق الرسمية) | التطبيق المرجعي الصناعي لـ Word2Vec/FastText/Doc2Vec |

====================================================================================================

---

- **تجربة Python:** [`chapter_07.py`](../../../book_code/examples/chapters/chapter_07.py)
- **دفتر تفاعلي:** [`chapter_07.ipynb`](../../../book_code/notebooks/chapters/chapter_07.ipynb)
