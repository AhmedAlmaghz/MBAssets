## الفصل 5: تضمينات الكلمات (Word2Vec وGloVe) — كيف تتحول الكلمة إلى إحداثيات في فضاء المعنى

## افتتاحية: حكاية العالم الذي رسم خريطة للكلمات

في عام 2013، كان توماس ميكولوف (Tomáš Mikolov) وفريقه في Google يعملون على مشكلة تبدو بسيطة: كيف نجعل الحاسوب يفهم أن "باريس" و"طوكيو" متشابهتان؟ لا شكليًا (الحروف مختلفة تمامًا)، ولا وظيفيًا (كلتاهما عاصمة). لكنهما متشابهتان **دلاليًا**. كيف نمثل هذا التشابه رقميًا؟

كان الحل الذي توصلوا إليه أنيقًا لدرجة أنه بدا سحرًا: **مروا كل كلمة إلى متجه، بحيث تكون الكلمات المتشابهة في المعنى قريبة في الفضاء**. لم يتوقف الأمر عند التشابه. اكتشفوا أن العلاقات الدلالية تصبح **عمليات رياضية**:

vec("king") - vec("man") + vec("woman") ≈ vec("queen")

تخيل ذلك. متجه "ملك" ناقص متجه "رجل" زائد متجه "امرأة" يعطيك متجه "ملكة". وكأن المعنى له **هندسة**. وكأن اللغة يمكن أن تُرسم على خريطة، والاتجاهات على هذه الخريطة تحمل معاني: اتجاه "الجنس"، اتجاه "الزمن"، اتجاه "الملكية".

هذا الاكتشاف لم يكن مجرد فضول أكاديمي. كان الأساس الذي بُنيت عليه كل النماذج اللغوية الحديثة. حتى المحوّلات التي نستخدمها اليوم، بدأت من فكرة بسيطة: **الكلمة ليست رمزًا معزولًا، بل نقطة في فضاء، ونقطة تُفهم من جيرانها**.

هذا الفصل هو رحلة إلى ذلك الفضاء. كيف بُني؟ كيف نقرأه؟ وما حدوده التي أدت إلى ظهور المحوّلات؟

## 5.1 المشكلة: لماذا لا يكفي One-Hot Encoding؟

### التمثيل الساذج

أبسط طريقة لتمثيل كلمة رقميًا هي **One-Hot Encoding**: متجه طوله يساوي حجم المفردات، فيه 1 في موضع الكلمة، و0 في كل مكان آخر.

````txt
king   = [0, 0, 0, 1, 0, 0, ..., 0]
queen  = [0, 0, 0, 0, 1, 0, ..., 0]
apple  = [0, 0, 1, 0, 0, 0, ..., 0]
````

المشكلة الأولى: **التمثيل ضخم**. مفردات بـ 50,000 كلمة تعني متجهًا بـ 50,000 بُعد. إذا كان لديك مليون كلمة في corpus، فهذا تريليون رقم. لا يمكن تخزينه، ولا معالجته.

المشكلة الثانية، وهي الأهم: **كل الكلمات متساوية المسافة**. المسافة بين "king" و"queen" هي نفس المسافة بين "king" و"apple". كلاهما $\sqrt{2}$. لا يوجد أي تمثيل للتشابه. النموذج لا يستطيع أن يعرف أن "king" أقرب إلى "queen" من "apple".

المشكلة الثالثة: **لا يوجد تعميم**. إذا تعلم النموذج شيئًا عن "king"، فلا يمكنه تطبيقه على "queen"، لأنهما متجهان مستقلان تمامًا.

> **سؤال يستحق التفكير**: لماذا لا نستخدم تمثيلًا يعتمد على خصائص يدوية (مثل: هل الكلمة اسم؟ هل هي مذكر؟ هل هي عاصمة؟)؟ الجواب: لأن الخصائص اليدوية تحتاج إلى خبراء لغويين، ولا تغطي كل شيء. والأهم: الكلمات تحمل معاني يصعب وصفها بالكلمات. "الشعر" و"الغزل" و"الحنين" — كيف تصفها بخصائص محدودة؟ التضمينات تتعلم هذه الخصائص من البيانات نفسها، دون تدخل بشري.

## 5.2 الفكرة الثورية: الكلمة تُعرف بجيرانها

### فرضية التوزيع (Distributional Hypothesis)

في عام 1957، كتب اللغوي جون فيرث (J.R. Firth) جملة أصبحت مبدأً في معالجة اللغة:

> "You shall know a word by the company it keeps." (ستعرف الكلمة من رفاقها.)

الفكرة: الكلمات التي تظهر في سياقات متشابهة، لها معاني متشابهة. "القطة" و"الكلب" يظهران مع "يجري"، "يأكل"، "ينام". "السيارة" و"الطائرة" يظهران مع "يسافر"، "سريع"، "محرك". إذًا، يمكننا تمثيل معنى الكلمة من خلال **توزيع سياقاتها**.

Word2Vec وGloVe هما مجرد طريقتان لتحويل هذه الفكرة إلى خوارزمية. الفكرة نفسها أقدم بكثير، لكن الأدوات الحسابية هي التي جعلتها ممكنة.

## 5.3 Word2Vec: الشبكة العصبية الصغيرة التي هزت العالم

### الفكرة المعمارية

Word2Vec ليست نموذجًا واحدًا، بل **معماريتان**:

1. **CBOW** (Continuous Bag of Words): تنبأ بالكلمة من سياقها.
2. **Skip-gram**: تنبأ بالسياق من الكلمة.

كلتاهما شبكة عصبية بسيطة جدًا: طبقة إدخال، طبقة مخفية (وهي التضمين الذي نريده)، طبقة إخراج. لا دالة تنشيط في الطبقة المخفية. لا عمق. ومع ذلك، تنتج تمثيلات مذهلة.

### 5.3.1 CBOW: السياق يتنبأ بالكلمة

تخيل الجملة: "القطة ___ على السجادة". الكلمة المفقودة هي "جلست". CBOW تأخذ الكلمات المحيطة ("القطة"، "على"، "السجادة")، وتحاول التنبؤ بالكلمة المفقودة.

**المعمارية**:

- المدخل: متوسط متجهات الكلمات السياقية (أو مجموعها).
- الطبقة المخفية: بُعد d (مثلًا 300).
- المخرج: توزيع احتمالي على المفردات كلها.

````python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CBOW(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size)

    def forward(self, context_ids):
        # context_ids: (batch, context_size)
        embeds = self.embeddings(context_ids)          # (batch, context_size, dim)
        context_vec = embeds.mean(dim=1)               # (batch, dim)
        logits = self.output(context_vec)              # (batch, vocab_size)
        return logits
````

### 5.3.2 Skip-gram: الكلمة تتنبأ بالسياق

العكس: نأخذ كلمة ("جلست")، ونحاول التنبؤ بالكلمات المحيطة ("القطة"، "على"). يبدو هذا أصعب، لكنه في الواقع يعطي تمثيلات **أفضل** للكلمات النادرة، لأنه يولّد عينات أكثر لكل كلمة.

**المعمارية**:

- المدخل: كلمة واحدة.
- المخرج: توزيع على المفردات لكل موضع في السياق.

````python
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size)

    def forward(self, center_ids, context_ids):
        # center_ids: (batch,)
        # context_ids: (batch, context_size)
        center_embeds = self.embeddings(center_ids)    # (batch, dim)
        logits = self.output(center_embeds)            # (batch, vocab_size)
        # نقارن مع كل كلمة في السياق
        loss = F.cross_entropy(
            logits.unsqueeze(1).expand(-1, context_ids.size(1), -1).reshape(-1, logits.size(-1)),
            context_ids.reshape(-1),
        )
        return loss
````

> **مقارنة**: CBOW أسرع، ومناسب للكلمات الشائعة. Skip-gram أبطأ، لكنه أفضل للكلمات النادرة والتمثيلات الدلالية الدقيقة. الورقة الأصلية توصي بـ Skip-gram كخيار افتراضي.

### 5.3.3 المشكلة: softmax على 50,000 كلمة مكلف

حساب softmax على المفردات كاملة في كل خطوة تدريب مكلف جدًا. إذا كانت المفردات 100,000 كلمة، فكل خطوة تحتاج إلى حساب 100,000 احتمال. ومليون خطوة تدريب تعني مئة مليار عملية. لا يمكن.

### الحل: Negative Sampling

بدلًا من حساب softmax على كل المفردات، نحوّل المشكلة إلى **تصنيف ثنائي**: هل هذا الزوج (كلمة مركزية، كلمة سياق) حقيقي أم مزيف؟

- **عينات موجبة**: أزواج حقيقية من النص (مثل: "القطة"، "جلست").
- **عينات سالبة**: أزواج عشوائية (مثل: "القطة"، "محرك").
- النموذج يتعلم أن يميز الموجب من السالب.

رياضيًا، نخفض المشكلة من O(V) إلى O(k)، حيث k عدد العينات السالبة (عادة 5–20). تسريع هائل.

````python
class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.center_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center_ids, pos_context_ids, neg_context_ids):
        # center: (batch,)
        # pos: (batch,)
        # neg: (batch, k)
        center = self.center_embeddings(center_ids)         # (batch, dim)
        pos = self.context_embeddings(pos_context_ids)      # (batch, dim)
        neg = self.context_embeddings(neg_context_ids)      # (batch, k, dim)

        # النقاط: كلما زادت، زاد احتمال أن الزوج حقيقي
        pos_score = torch.sum(center * pos, dim=-1)         # (batch,)
        neg_score = torch.bmm(neg, center.unsqueeze(-1)).squeeze(-1)  # (batch, k)

        # خسارة: نريد pos_score عاليًا، neg_score منخفضًا
        loss = -(F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).mean())
        return loss
````

> **ملاحظة مهمة**: في Word2Vec الأصلية، يوجد **مصفوفتان** للتضمين: واحدة للكلمة المركزية، وواحدة للسياق. بعد التدريب، عادة ما نجمع الاثنتين، أو نستخدم الأولى فقط. هذا التفصيل الصغير يحسن الأداء بشكل ملحوظ.

### 5.3.4 Negative Sampling: كيف نختار العينات السالبة؟

ليس عشوائيًا بالتساوي. الكلمات الشائعة (مثل "في"، "من") تظهر كثيرًا، فلو اخترناها عشوائيًا، ستطغى على التدريب. الورقة الأصلية تقترح اختيارها باحتمال يتناسب مع **تكرارها مرفوعًا للأس 0.75**:

P(w) = (freq(w)^(0.75))/(Σ_(w') freq(w')^(0.75))

هذا يقلل هيمنة الكلمات الشائعة، ويعطي فرصة أكبر للكلمات المتوسطة والنادرة.

> **سؤال يستحق التفكير**: لماذا 0.75 وليس 1.0 أو 0.5؟ الجواب: 1.0 يعطي الكلمات الشائعة وزنًا كبيرًا جدًا، فيصبح التدريب مركزًا على تمييز "في" من "من"، وهذا غير مفيد. 0.5 يقلل من أهمية الكلمات الشائعة أكثر من اللازم، وقد يضعف التمثيل. 0.75 قيمة تجريبية وجدت توازنًا. هذا مثال جميل على أن المعاملات الفائقة في التعلم العميق غالبًا ما تكون تجريبية، وليس نظرية بحتة.

### 5.3.5 كود كامل: Word2Vec من الصفر

````python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import random

# ===== 1. تجهيز البيانات =====
def build_vocab(sentences, min_count=1):
    counter = Counter()
    for sent in sentences:
        counter.update(sent)
    vocab = {w: i for i, (w, c) in enumerate(counter.items()) if c >= min_count}
    return vocab, counter

def generate_pairs(sentences, vocab, window=2):
    pairs = []
    for sent in sentences:
        ids = [vocab.get(w, -1) for w in sent]
        ids = [i for i in ids if i >= 0]
        for i, center in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    pairs.append((center, ids[j]))
    return pairs

# ===== 2. Dataset =====
class SkipGramDataset(Dataset):
    def __init__(self, pairs, vocab_size, n_neg=5, power=0.75):
        self.pairs = pairs
        self.vocab_size = vocab_size
        self.n_neg = n_neg
        # توزيع العينات السالبة
        self.neg_probs = torch.tensor([power], dtype=torch.float32)  # سيُحدّث لاحقًا

    def set_neg_distribution(self, counter, vocab):
        freqs = torch.zeros(self.vocab_size)
        for w, i in vocab.items():
            freqs[i] = counter[w] ** 0.75
        self.neg_probs = freqs / freqs.sum()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        center, pos = self.pairs[idx]
        negatives = torch.multinomial(self.neg_probs, self.n_neg, replacement=True)
        return torch.tensor(center), torch.tensor(pos), negatives

# ===== 3. النموذج =====
class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.center = nn.Embedding(vocab_size, embed_dim)
        self.context = nn.Embedding(vocab_size, embed_dim)
        # تهيئة صغيرة
        nn.init.uniform_(self.center.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.context.weight)

    def forward(self, center, pos, neg):
        c = self.center(center)                     # (B, D)
        p = self.context(pos)                       # (B, D)
        n = self.context(neg)                       # (B, K, D)

        pos_score = (c * p).sum(-1)                 # (B,)
        neg_score = torch.bmm(n, c.unsqueeze(-1)).squeeze(-1)  # (B, K)

        loss = -(F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).mean())
        return loss

# ===== 4. التدريب =====
def train_word2vec(sentences, embed_dim=100, window=2, n_neg=5,
                   epochs=5, batch_size=256, lr=0.025):
    vocab, counter = build_vocab(sentences)
    pairs = generate_pairs(sentences, vocab, window)
    dataset = SkipGramDataset(pairs, len(vocab), n_neg)
    dataset.set_neg_distribution(counter, vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = Word2Vec(len(vocab), embed_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for center, pos, neg in loader:
            optimizer.zero_grad()
            loss = model(center, pos, neg)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss / len(loader):.4f}")

    # التضمين النهائي: متوسط المصفوفتين
    embeddings = (model.center.weight + model.context.weight).detach().numpy()
    id2word = {i: w for w, i in vocab.items()}
    return embeddings, vocab, id2word

# ===== 5. البحث عن أقرب الجيران =====
def nearest_neighbors(word, embeddings, vocab, id2word, top_k=10):
    from sklearn.metrics.pairwise import cosine_similarity
    if word not in vocab:
        print(f"'{word}' not in vocab")
        return
    idx = vocab[word]
    sims = cosine_similarity([embeddings[idx]], embeddings)[0]
    top = sims.argsort()[::-1][1:top_k+1]
    return [(id2word[i], float(sims[i])) for i in top]

# ===== مثال =====
if __name__ == "__main__":
    sentences = [
        "الملك يحكم البلاد".split(),
        "الملكة تحكم البلاد".split(),
        "الرجل يعمل في الحقل".split(),
        "المرأة تعمل في الحقل".split(),
        # ... (أضف المزيد من الجمل المتنوعة)
    ]
    embeddings, vocab, id2word = train_word2vec(sentences, embed_dim=50, epochs=10)
    for w in ["الملك", "الرجل"]:
        print(w, "→", nearest_neighbors(w, embeddings, vocab, id2word, 3))
````

> **تحذير**: هذا الكود تعليمي، وليس جاهزًا للإنتاج. Word2Vec الأصلية تستخدم **subsampling** للكلمات الشائعة (لتحسين الجودة والسرعة)، و**learning rate decay**، و**phrase detection**. للاستخدام الحقيقي، استخدم `gensim.models.Word2Vec`، التي تحتوي على كل هذه التحسينات.

### 5.3.6 Subsampling: التخلص من الكلمات المزعجة

الكلمات مثل "في"، "من"، "على" تظهر في كل مكان. هي ضرورية للنحو، لكنها لا تحمل معنى دلاليًا غنيًا. Word2Vec تقترح **حذفها عشوائيًا** أثناء التدريب، باحتمال يتناسب مع تكرارها:

P(drop(w)) = 1 - √((t)/(f(w)))

حيث t عتبة (عادة $10^{-5}$)، وf(w) تكرار الكلمة. النتيجة: الكلمات الشائعة جدًا تُحذف بنسبة عالية، والكلمات النادرة تبقى. هذا يسرّع التدريب ويحسّن جودة التمثيلات.

> **نصيحة**: إذا كنت تنفذ Word2Vec بنفسك، **لا تتجاهل subsampling**. الفرق في الجودة ملحوظ، والتدريب يصبح أسرع بكثير.

## 5.4 GloVe: نهج مختلف، نفس الهدف

### الفكرة

**GloVe** (Global Vectors) لا تستخدم شبكة عصبية، بل تستخدم **مصفوفة التكرار المشترك** (Co-occurrence Matrix). الفكرة: بدلًا من توقع الكلمات واحدًا واحدًا، انظر إلى **الإحصاءات العالمية** لكيفية ظهور الكلمات معًا.

### كيف تعمل؟

1. ابنِ مصفوفة X حيث $X_{ij}$ هو عدد المرات التي تظهر فيها الكلمة j في سياق الكلمة i.
2. عرّف $P_{ij} = X_{ij} / \Sigma_{k} X_{ik}$ (احتمال ظهور j في سياق i).
3. تعلم متجهات بحيث يكون حاصل الضرب النقطي بين متجهين قريبًا من لوغاريتم التكرار المشترك:

$w_{i}^{\mathsf{T}} \tilde{w}_{j} + b_{i} + \tilde{b}_{j} \approx \log X_{ij}$

1. دالة الخسارة تزن الأخطاء بناءً على تكرار $X_{ij}$، لأن الأزواج النادرة لا يجب أن تهيمن.

### مقارنة: Word2Vec أم GloVe؟

|  | Word2Vec | GloVe |
| --- | --- | --- |
| النهج | تنبؤي (Predictive) | إحصائي (Count-based) |
| التدريب | شبكة عصبية | تحلل مصفوفة |
| البيانات | تحتاج إلى corpus كبير | نفس الشيء |
| السرعة | أسرع في التدريب | أبطأ قليلًا |
| الجودة | ممتازة للكلمات النادرة (Skip-gram) | ممتازة للتمثيلات العامة |
| التحديث | سهل (تدريب مستمر) | صعب (يحتاج إعادة بناء المصفوفة) |

> **الحقيقة المهمة**: في الممارسة، الفرق بين Word2Vec وGloVe غالبًا **صغير**، ويعتمد على البيانات والمهمة. لا يوجد "أفضل" مطلق. جرّب الاثنين وقس.

### GloVe في الواقع

GloVe يتوفر بنماذج مدربة مسبقًا (50d، 100d، 200d، 300d) على corpora ضخمة (Wikipedia، Common Crawl). هذا يجعله سهل الاستخدام:

````python
# باستخدام gensim
import gensim.downloader as api

# تحميل GloVe مدرب مسبقًا (100 بُعد)
glove = api.load("glove-wiki-gigaword-100")
print(glove.most_similar("king", topn=5))
# [('prince', 0.77), ('monarch', 0.73), ('throne', 0.72), ...]

# العملية الشهيرة
result = glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)
print(result)  # [('queen', 0.71)]
````

> **تلميح**: إذا كنت تبني نظامًا عربيًا، فـ GloVe النموذج الجاهز لن يفيدك. تحتاج إلى تدريب GloVe على corpus عربي، أو استخدام Word2Vec العربية المدربة مسبقًا (مثل `aravec`). تأكد من أن التطبيع والترميز متسقان.

## 5.5 تقييم التضمينات: كيف نعرف أنها "جيدة"؟

### التقييم الداخلي (Intrinsic)

يقيس جودة التضمينات **بمعزل عن أي مهمة**، عبر اختبارات لغوية:

1. **التشابه الدلالي (Similarity)**: هل الكلمات المتشابهة قريبة؟ تُقاس عادةً على مجموعات مثل WordSim-353.
2. **القياس التناظري (Analogy)**: "king" - "man" + "woman" = "queen". تُقاس على مجموعات مثل Google Analogies.
3. **التصنيف (Categorization)**: هل الكلمات من نفس الفئة متجمعة؟

### التقييم الخارجي (Extrinsic)

يقيس جودة التضمينات **من خلال مهمة حقيقية**: تصنيف مشاعر، ترجمة، NER. تُدرّب نموذجًا بسيطًا على التضمينات، وتقيس الأداء. هذا هو التقييم **الأهم** عمليًا.

> **تحذير**: التقييم الداخلي قد يكون مضللًا. تضمينات تتفوق على Analogy قد تكون أسوأ في مهمة حقيقية. لا تختار التضمينات بناءً على Analogy فقط. اختبر على مهمتك.

### كود: تقييم التشابه الدلالي

````python
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr

def evaluate_similarity(embeddings, vocab, test_pairs):
    """test_pairs: list of (word1, word2, human_score)"""
    human_scores, model_scores = [], []
    for w1, w2, score in test_pairs:
        if w1 in vocab and w2 in vocab:
            v1 = embeddings[vocab[w1]].reshape(1, -1)
            v2 = embeddings[vocab[w2]].reshape(1, -1)
            model_scores.append(cosine_similarity(v1, v2)[0][0])
            human_scores.append(score)
    return spearmanr(human_scores, model_scores).correlation
````

> **لماذا Spearman وليس Pearson؟** لأننا نهتم بـ **ترتيب** التشابهات، وليس قيمها المطلقة. إذا كانت التضمينات تقول إن "قطة-كلب" أكثر تشابهًا من "قطة-سيارة"، فهذا صحيح حتى لو كانت القيم المطلقة مختلفة عن تقييم البشر.

### كود: تقييم Analogy

````python
def evaluate_analogy(embeddings, vocab, id2word, analogies):
    """analogies: list of (a, b, c, expected_d)"""
    correct, total = 0, 0
    for a, b, c, expected in analogies:
        if not all(w in vocab for w in [a, b, c]):
            continue
        target = embeddings[vocab[a]] - embeddings[vocab[b]] + embeddings[vocab[c]]
        sims = cosine_similarity([target], embeddings)[0]
        # استبعد الكلمات المدخلة
        for w in [a, b, c]:
            sims[vocab[w]] = -1
        pred_idx = sims.argmax()
        total += 1
        if id2word[pred_idx] == expected:
            correct += 1
    return correct / total if total > 0 else 0
````

> **نصيحة**: عند تقييم Analogy، **استبعد الكلمات المدخلة** من البحث. وإلا، قد تحصل على الكلمة المدخلة نفسها (خاصة "a") كنتيجة، وهذا خطأ شائع.

## 5.6 حدود التضمينات الثابتة: لماذا جاءت المحوّلات؟

### المشكلة الأولى: الكلمة الواحدة، متجه واحد

في Word2Vec وGloVe، كل كلمة لها **متجه واحد ثابت**، بغض النظر عن السياق. لكن "بنك" في "جلست على ضفة البنك" تختلف تمامًا عن "ذهبت إلى البنك لأسحب المال". التضمين الثابت يعطي نفس المتجه للاثنين، فيخلط المعاني.

هذه المشكلة تسمى **Polysemy** (تعدد المعاني). وهي ليست هامشية. معظم الكلمات الشائعة لها معانٍ متعددة. التضمينات الثابتة تعاني منها.

### المشكلة الثانية: الكلمات الجديدة

Word2Vec وGloVe تتعلم من corpus محدد. أي كلمة جديدة (مصطلح تقني، اسم علم، كلمة عامية جديدة) لا تكون في المفردات، فتُعامل كـ `<UNK>`. حتى مع الترميز الفرعي (Subword)، التضمين الناتج قد لا يكون مثاليًا.

### المشكلة الثالثة: لا يوجد تمثيل للجملة

Word2Vec تعطي متجهًا لكل كلمة، لا لكل جملة. لتضمين جملة، كنا نأخذ متوسط متجهات الكلمات (Mean Pooling). هذا يفقد الترتيب النحوي والعلاقات بين الكلمات. جملة "الكلب عض الرجل" و"الرجل عض الكلب" لهما نفس المتوسط تقريبًا، رغم أن معناهما مختلف تمامًا.

### الحل: التضمينات السياقية

هذه المشاكل أدت إلى ظهور **ELMo** (2018)، ثم **BERT** و**GPT** (2018–2019). هذه النماذج تعطي **متجهًا مختلفًا للكلمة حسب سياقها**. "بنك" في سياق مالي لها متجه مختلف عن "بنك" في سياق نهري. الكلمة الجديدة يمكن تمثيلها من أجزائها (subwords). والجملة كلها يمكن تمثيلها عبر متجهات سياقية لكل كلمة، أو عبر تجميع خاص.

> **سؤال يستحق التفكير**: هل التضمينات الثابتة أصبحت عديمة الفائدة؟ لا. ما زالت تستخدم في: (1) أنظمة التوصية، (2) البحث الدلالي السريع، (3) التمثيلات الأولية في بعض المهام، (4) كأداة تعليمية لفهم التمثيلات. لكنها لم تعد الخيار الأول للنماذج اللغوية. المحوّلات تفوقت عليها.

## 5.7 التضمينات في العالم العربي: تحديات وفرص

### التحدي: الصرف الغني

العربية لغة صرفية غنية. الكلمة الواحدة قد تحمل معنى جملة. "فاستقبلناها" = "ف" + "استقبل" + "نا" + "ها". هذا يعني أن عدد الصيغ الممكنة هائل، وأن Word2Vec على مستوى الكلمة ستعاني من تناثر البيانات (data sparsity). كل صيغة تحتاج إلى عينات كافية لتعلم تمثيل جيد، وهذا غير ممكن للصيغ النادرة.

### الحل: الترميز الفرعي أو التطبيع

1. **الترميز الفرعي (Subword)**: بدلًا من كلمة كاملة، استخدم BPE/SentencePiece. الكلمة النادرة تُقسّم إلى جذع ولواحق معروفة، فيتعلم النموذج من الأجزاء.
2. **التطبيع (Normalization)**: إزالة التشكيل، توحيد الهمزات، إزالة التطويل. هذا يقلل التنوع، ويزيد تكرار كل صيغة.
3. **التجذيع (Stemming) أو الاشتقاق (Lemmatization)**: تحويل الكلمة إلى جذرها أو أصلها المعجمي. "يكتب"، "كاتب"، "مكتوب"، "كتابة" كلها تعود إلى "كتب". هذا يقلل المفردات بشكل كبير، لكنه قد يفقد معلومات صرفية.

> **مقارنة**: Stemming سريع لكنه خشن (قد يخطئ). Lemmatization دقيق لكنه يحتاج إلى محالل صرفي (مثل Farasa أو MADAMIRA). في الممارسة، الترميز الفرعي غالبًا يكفي، ولا تحتاج إلى تجذيع صريح.

### نماذج عربية مدربة مسبقًا

- **AraVec**: تضمينات Word2Vec وGloVe مدربة على corpora عربية كبيرة (تويتر، ويكيبيديا، نصوص حديثة).
- **FastText العربية**: يستخدم الترميز الفرعي (n-grams)، فيتعامل مع الصيغ النادرة أفضل من Word2Vec.
- **BERT العربية** (AraBERT، MARBERT، CAMeLBERT): تضمينات سياقية.

> **نصيحة**: إذا كنت تبني نظامًا عربيًا، فابدأ بـ **FastText** أو **BERT**، وليس Word2Vec. FastText يتعامل مع الصرف الغني بشكل أفضل، وBERT يعطي تمثيلات سياقية. Word2Vec قد يكون مفيدًا كخط أساس بسيط، لكنه ليس الخيار الأمثل.

### كود: استخدام FastText للعربية

````python
from gensim.models import FastText

# تدريب
sentences = [line.split() for line in open("arabic_corpus.txt", encoding="utf-8")]
model = FastText(sentences, vector_size=100, window=5, min_count=5, epochs=10, sg=1)

# الكلمات المتشابهة
model.wv.most_similar("البرمجة", topn=5)

# كلمة غير موجودة في المفردات: FastText يمثلها من n-grams
model.wv["برمجه"]  # حتى لو لم تكن في corpus، لها متجه
````

## 5.8 الأخطاء الشائعة: القائمة السوداء

### 1. استخدام Word2Vec على corpus صغير

**العرض**: التضمينات لا معنى لها، والجيران عشوائيون.

**الحل**: Word2Vec تحتاج إلى **ملايين** الكلمات لتعطي تمثيلات جيدة. إذا كان corpus صغيرًا، استخدم نموذجًا مدربًا مسبقًا، أو FastText، أو BERT.

### 2. تجاهل التطبيع قبل التدريب

**العرض**: "القطة" و"قطة" و"القطه" لها متجهات مختلفة، والجودة متدهورة.

**الحل**: طبّق تطبيعًا متسقًا (إزالة التشكيل، توحيد الهمزات) قبل التدريب.

### 3. عدم استخدام Subsampling

**العرض**: التدريب بطيء، والكلمات الشائعة تطغى على التمثيل.

**الحل**: استخدم subsampling للكلمات الشائعة (كما في الورقة الأصلية).

### 4. تجاهل Negative Sampling distribution

**العرض**: التضمينات ضعيفة للكلمات المتوسطة.

**الحل**: استخدم توزيع 0.75 (وليس توزيعًا متساويًا) لاختيار العينات السالبة.

### 5. استخدام `model.wv[word]` لكلمة غير موجودة

**العرض**: `KeyError`.

**الحل**: استخدم `model.wv.key_to_index` للتحقق، أو `model.wv.most_similar` التي تتعامل مع الأخطاء. مع FastText، يمكنك استخدام `model.wv[word]` حتى لو لم تكن الكلمة في المفردات (بفضل n-grams).

### 6. تقييم على Analogy فقط

**العرض**: التضمينات تتفوق على Analogy، لكنها تفشل في مهمتك الحقيقية.

**الحل**: قيّم على **مهمتك** (تصنيف، ترجمة، NER) وليس فقط على Analogy.

### 7. عدم تطبيع المتجهات قبل حساب التشابه

**العرض**: المسافات لا تعكس التشابه بشكل صحيح.

**الحل**: استخدم `cosine_similarity` (التي تطبع داخليًا)، أو `sklearn.preprocessing.normalize`.

### 8. استخدام Embedding ثابت مع نموذج يستخدم التضمينات السياقية

**العرض**: النموذج يعطي نتائج سيئة رغم أن التضمينات "جيدة".

**الحل**: لا تخلط. BERT يحتاج إلى tokenizer وتضمينات خاصة به. Word2Vec لا تعمل مع BERT.

### 9. نسيان أن Word2Vec ليست حتمية

**العرض**: نتائج مختلفة في كل تشغيل.

**الحل**: اضبط البذرة (`seed=42`)، ولكن تذكر أن التوازي في التدريب قد يسبب اختلافات طفيفة.

### 10. تجاهل معالجة الكلمات النادرة

**العرض**: الكلمات التي تظهر مرة واحدة لها تمثيل عشوائي.

**الحل**: استخدم `min_count` (عادة 5 أو 10) لحذف الكلمات النادرة جدًا، أو استخدم FastText (n-grams) لتمثيلها من أجزائها.

## 5.9 أفضل الممارسات: قائمة المهندس المحترف

1. **نظّف النص أولًا**: تطبيع، إزالة تشكيل، إزالة رموز غريبة. التضمينات تعكس جودة البيانات.
2. **استخدم نموذجًا مدربًا مسبقًا** إن أمكن. تدريب Word2Vec من الصفر يحتاج إلى corpus ضخم.
3. **استخدم FastText للعربية** بدلًا من Word2Vec، لأنه يتعامل مع الصرف الغني والكلمات النادرة.
4. **لا تقيّم على Analogy فقط**. اختبر على مهمتك.
5. **استخدم Subsample + Negative Sampling** إذا كنت تدرب من الصفر.
6. **تطبيع المتجهات** قبل حساب التشابه (cosine).
7. **احفظ النموذج والمفردات** معًا. لا تفصل بينهما.
8. **راقب الكلمات غير الموجودة (OOV)**. إذا كانت النسبة عالية، فأنت بحاجة إلى FastText أو Subword.
9. **لا تخلط بين Word2Vec وBERT**. لكل منهما tokenizer وتضمينات خاصة.
10. **فكر في التكلفة**: Word2Vec رخيص وسريع. BERT أغلى. اختر بناءً على المهمة.

## 5.10 تمرين شامل: مختبر التضمينات

### السيناريو

لديك corpus عربي (يمكنك استخدام أي مجموعة نصوص عربية). تريد بناء تضمينات، ومقارنة نماذج مختلفة.

### المطلوب

1. **نظّف النص**: إزالة التشكيل، توحيد الهمزات، إزالة التطويل. احفظ نسخة نظيفة.
2. **درّب Word2Vec** (Skip-gram، بُعد 100، نافذة 5، min_count=5) باستخدام `gensim`.
3. **درّب FastText** بنفس الإعدادات.
4. **حمّل AraVec** أو أي نموذج عربي مدرب مسبقًا.
5. **قيّم**: لكل نموذج، احسب:

- متوسط التشابه بين 50 زوجًا من الكلمات المتشابهة (يدويًا أو من مجموعة تقييم).
- أداء على مهمة تصنيف مشاعر صغيرة (درّب logistic regression على متوسط التضمينات).

1. **قارن**: أي نموذج أفضل؟ لماذا؟ هل الفرق يستحق التعقيد؟
2. **اختبر OOV**: أعطِ كل نموذج 20 كلمة جديدة (مصطلحات تقنية، أسماء). أي نموذج يمثلها أفضل؟
3. **اكتب تقريرًا**: ما التطبيع الذي استخدمته؟ ما الإعدادات؟ ما النتائج؟ ما القيود؟

### تمرين إضافي (متقدم)

قارن بين Word2Vec وBERT على مهمة **Word Sense Disambiguation** (تمييز معاني الكلمات). اختر 10 كلمات متعددة المعاني (مثل "بنك"، "عين"، "سوق")، واجمع 5 جمل لكل معنى. قس: هل Word2Vec تعطي نفس المتجه لكل الجمل؟ هل BERT تعطي متجهات مختلفة حسب السياق؟ أي منهما يميز المعاني بشكل أفضل؟

### تمرين بحثي

ابحث عن **"bias in word embeddings"**. كيف تعكس Word2Vec وGloVe تحيزات اجتماعية (مثلًا، "طبيب" أقرب إلى "رجل" و"ممرضة" أقرب إلى "امرأة")؟ ما التقنيات المقترحة لإزالة هذا التحيز؟ اقرأ عن **"Debiasing Word Embeddings"** (Bolukbasi et al., 2016).

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **One-Hot ضخم ولا يمثل التشابه**. التضمينات تحل هذه المشكلة.
2. **فرضية التوزيع**: الكلمة تُعرف بجيرانها. Word2Vec وGloVe يترجمان هذه الفكرة إلى خوارزميات.
3. **CBOW أسرع، Skip-gram أفضل للكلمات النادرة**. كلاهما يحتاج إلى Negative Sampling لتسريع التدريب.
4. **GloVe نهج إحصائي**، وليس تنبؤيًا. النتائج غالبًا متقاربة مع Word2Vec.
5. **التقييم الخارجي أهم من الداخلي**. اختبر على مهمتك، وليس فقط على Analogy.
6. **التضمينات الثابتة لها حدود**: تعدد المعاني، الكلمات الجديدة، لا تمثيل للجملة. المحوّلات حلت هذه المشاكل.
7. **العربية صعبة**: الصرف الغني، التشكيل، الهمزات. استخدم FastText أو BERT، وليس Word2Vec الأصلي.
8. **لا تنسَ التطبيع**، **ولا Subsample**، **ولا Negative Sampling Distribution**.
9. **الأخطاء الشائعة قاتلة**: corpus صغير، تجاهل التطبيع، تقييم على Analogy فقط. احفظ القائمة.
10. **التضمينات ليست مجرد أرقام**. إنها خريطة للمعنى. تعلم قراءتها، وستفهم النماذج اللغوية أعمق.

## افتتاحية الفصل القادم: "تضمينات الجُمل — RNN وLSTM وGRU"

في الفصل التالي، سنغادر عالم الكلمات المفردة، وندخل عالم **التسلسلات**. كيف نمثل جملة كاملة؟ كيف يتذكر النموذج بداية الجملة عند الوصول إلى نهايتها؟ لماذا RNN البسيطة تفشل في الجمل الطويلة، وكيف حلت LSTM ذلك؟ وما هي GRU التي قدمت حلا أبسط؟

سنتعلم كيف نبني RNN وLSTM من الصفر، وكيف ندربها، ولماذا كانت هي الحدث الكبير قبل المحوّلات. وسنجيب على سؤال عميق: **هل يمكن للشبكة العصبية أن "تتذكر"؟** الإجابة ستأخذنا إلى قلب مشكلة الاعتماد طويل المدى، التي أدت مباشرة إلى اختراع الانتباه.

> **سؤال يفتح الشهية**: هل تعلم أن LSTM صُممت في 1997، لكنها لم تنتشر إلا بعد 2013؟ ولماذا؟ ما الذي تغير؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![فضاء التضمينات: الهندسة تحمل المعنى](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f07_w2v.png)
*شكل 5.1: فضاء التضمينات: الهندسة تحمل المعنى*
