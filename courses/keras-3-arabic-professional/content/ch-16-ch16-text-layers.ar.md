# الفصل 16: الطبقات النصية: من الجملة إلى المتجه

> **قصة مفتاحية:** أرسلت شركة تجارة إلكترونية 50 ألف مراجعة عملاء مصنّفة يدويًا: 4,500 إيجابية و45,500 سلبية. الفريق بنى شبكة بسيطة وحصل على دقّة تحقّق 96%... وحصل أيضًا على 4,500 مراجعة إيجابية صحيحة. لكن المراجعة التي تعترض على تغيّر حجم الطلب وصلت **إيجابية** رغم أنها سلبية تمامًا. السبب: طبقة التقطيع قطّعت الجملة عند كل مسافة، ففقدت العلاقة بين الكلمات، وصار النموذج يتعلّم تكرار الكلمة «أبدًا» بدل معنى الرفض.

## أهداف الفصل
- [ ] تشرح لماذا تحتاج النص إلى تمثيل رقمي قبل أن يدخل الشبكة
- [ ] تميّز بين أنماط إخراج `TextVectorization`: `int`, `multi_hot`, `count`, `tf_idf`, `float_multi_hot`
- [ ] تفهم دور `StringLookup` و`IntegerLookup` و`Hashing` في بناء vocabulary
- [ ] تشرح لماذا `Embedding` متعلّمة أفضل من `one-hot` و`multi_hot`
- [ ] تبني خطّ معالجة نصية كامل داخل النموذج
- [ ] تتعامل مع النصوص العربية: التشكيل، الرموز، RTL
- [ ] تختار نموذجًا مناسبًا لحجم المفردات ولغة المهمة

## 16.1 لماذا لا يدخل النص الشبكة مباشرةً؟

الشبكة العصبية تقبل أرقامًا لا NaWords. أكثر من ذلك: كل عدد يدخل الشبكة يجب أن يكون **متجهًا ثابت الطول**، لأن الأوزان لها أشكال ثابتة.

لذلك تتحوّل عملية معالجة النص إلى **سلسلة تحويلات**:

$$
\text{نص خام} \;\xrightarrow{\text{تقطيع}}\; \text{كلمات} \;\xrightarrow{\text{ترميز}}\; \text{أعداد صحيحة} \;\xrightarrow{\text{تضمين}}\; \text{متجهات}
$$

لكل مرحلة قرار:
- **أين تُقطَّع الكلمات؟** بالمسافات فقط (الافتراضي `split="whitespace"`) أم بفواصل (مثلاً `split=","` أو $split=char$)؟ العربي يتّصل بغيار فواصل، فالتقطيع بالمسافات يعطي كلمات مثل «بخير» و«الله» ملتصقتين بـ«و».
- **كيف تُرقَّم الكلمات؟** بترتيب تكرارها (`StringLookup`) أم بالهاش (`Hashing`)؟
- **بأي متجه تُمثَّل؟** رقم صحيح (input for `Embedding`) أم متجه one-hot ضخم (multi_hot)؟

> **ملاحظة:** `TextVectorization` في Keras 3 مدمجة: تتعلّم الـvocabulary أثناء `fit` (بمرّ على البيانات)، ثم تثبّتها. هذا يعني أن `TextVectorization` **يجب أن تسبق** أي طبقة تعتمد على الـvocabulary داخل الرسم البياني.


## 16.2 الرياضيات: من الكلمة إلى المتجه

### الترقيم (Vocabulary)

الفكرة: كل كلمة فريدة تأخذ رقمًا صحيحًا. أشهر الكلمات (بعد حذف stop words) تأخذ الأرقام الصغيرة:

| الكلمة | معرّف |
|---|---|
| «الممتاز» | 1 |
| «جيد» | 2 |
| «سيّئ» | 3 |
| `[UNK]` | 0 |

رمز `[UNK]` (كلمة غير معروفة) يُعطى لكل كلمة لم تظهر في التدريب. بدونه، ستتعطّل الشبكة عند encountering كلمة جديدة.

### One-hot مقابل التضمين

التمثيل one-hot لثلاث كلمات:

$$
\text{«ممتاز»} = [1,0,0],\quad \text{«جيد»} = [0,1,0],\quad \text{«سيّئ»} = [0,0,1]
$$

المشكلة: المسافة بين أيّ متجهين متساوية، ولا تعلّم الشبكة أيّ علاقة دلالية. كما أن حجم المتجه يساوي حجم الـvocabulary (40,000 كلمة تعني 40,000 بعد).

**التضمين (Embedding)** يربط كل كلمة بمتجه كثيف $e_i \in \mathbb{R}^d$ (مثلًا $d = 64$ أو $128$):

$$
E \in \mathbb{R}^{|V| \times d}, \qquad \text{«ممتاز»} \mapsto E[1]
$$

مزايا التضمين:
1. **أبعاد ثابتة وصغيرة**: 128 عددًا بدل 40,000.
2. **علاقات دلالية متعلَّمة**: الكلمات المتشابهة في السياق تقترب في فضاء المتجهات.
3. **تعلّم من النص**: أوزان التضمين تُحدَّث مع الشبكة.

### TF-IDF

عند تمثيل النص كbag-of-words نweighted نحتاج وزنًا لكل كلمة:

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\left(\frac{N}{\text{df}(t)}\right)
$$

حيث $\text{tf}$ تكرار الكلمة في المستند، و$\text{df}$ عدد المستندات التي تحتويها، و$N$ عدد المستندات. الكلمة الشائعة في كل المستندات تحصل وزنًا صغيرًا (لأن $\log(N/\text{df}) \approx 0$).

### أقنعة (Masking)

النصوص متغيّرة الطول. عند التحويل إلى تسلسل بأطوال مختلفة، نحتاج تعليم الشبكة أيّ المواضع حقيقية وأيّها حشو:

$$
\text{mask} = [1, 1, 1, 0, 0, 0]
$$

تُنتجها `keras.layers.Masking` (القيمة `0` تُعتبر حشوًا) أو تلقائيًا `TextVectorization` مع `pad_to_max_tokens=True` في وضع `int`.

## 16.3 التنفيذ في Keras

### `TextVectorization`: الطبقة المركزية

```python
import keras
import numpy as np

# نصوص عربية مصغّرة
texts = np.array([
    "المنتج ممتاز وجودة عالية",
    "جودة المنتج ممتازة وسعر مناسب",
    "منتج سيئ لا أنصح به",
    "سيء جدا وباهظ الثمن",
])

vec = keras.layers.TextVectorization(
    max_tokens=5000,                       # سقف حجم القاموس
    standardize="lower_and_strip_punctuation",
    split="whitespace",
    output_mode="multi_hot",               # متجه presence/absence
)
vec.adapt(texts)                          # تعلّم القاموس من البيانات
print(vec.get_vocabulary())               # النتيجة المتوقعة: {'[UNK]': 0, 'منتج': 1, ...}

out = vec(texts)
print(out.shape)                          # النتيجة المتوقعة: (4, size_vocab)
```

**أنماط الإخراج المتاحة:**

| `output_mode` | الناتج | حجم المتجه | متى تستخدمه |
|---|---|---|---|
| `"int"` | تسلسل معرّفات عددية | `output_sequence_length` | مع `Embedding` |
| `"multi_hot"` | 0/1 لكل كلمة | `size_vocab` | نماذج خطية بسيطة، تصنيف أقسام |
| `"count"` | عدد التكرارات | `size_vocab` | bag-of-words مع}\;TF-IDF لا |
| `"float_multi_hot"` | 0/1 ك أعداد عشرية | `size_vocab` | مع `weighted` |
| `"tf_idf"` | أوزان TF-IDF | `size_vocab` | تصنيف نصوص تقليدي |

> **تحذير مهم:** وضع `"multi_hot"` ينتج متجهًا بحجم القاموس كامل (40,000 على الأقل). إدخال ذلك إلى طبقة `Dense` يعني $40,000\times 128 = 5.12$ مليون معامل في الطبقة الأولى. استخدمه للنماذج الخطية (Logistic Regression) أو مع `Embedding` لا بعده.

### من `int` إلى `Embedding`: المسار الكامل

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

texts = np.array([
    "المنتج ممتاز وجودة عالية",
    "جودة المنتج ممتازة وسعر مناسب",
    "منتج سيئ لا أنصح به",
    "سيء جدا وباهظ الثمن",
    "رائع جدا وأعجبني",
    "سريع التوصيل وسعره جيد",
    "منتج ممتاز وسريع",
    "لا ينصح به أبدا",
] * 8)

labels = np.array([1, 1, 0, 0, 1, 1, 1, 0] * 8)

model = keras.Sequential([
    keras.layers.Input(shape=(1,), dtype="string"),
    keras.layers.TextVectorization(
        max_tokens=1000,
        output_mode="int",
        output_sequence_length=12,     # تثبيت الطول
        pad_to_max_tokens=True,
    ),
    keras.layers.Embedding(input_dim=1000, output_dim=64, mask_zero=True),
    keras.layers.GlobalAveragePooling1D(),     # يطبّق القناع تلقائيًا
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.fit(texts, labels, epochs=5, batch_size=8, verbose=0)

print(model.evaluate(texts, labels, verbose=0))
# النتيجة المتوقعة: loss وaccuracy على مجموعة صغيرة
```

> **ملاحظة:** `mask_zero=True` في `Embedding` يجعل القيمة 0 (مخصّصة للحشو) تُنتج قناعًا؛ و`GlobalAveragePooling1D` يحترم هذا القناع فلا يحتسب الحشو في المتوسّط.

### `StringLookup` و`IntegerLookup`: القواميس صراحةً

`StringLookup` يحوّل **نصًا** إلى معرّفات، و`IntegerLookup` يحوّل **أعدادًا** إلى معرّفات (مثل رموز مخزّنة مسبقًا).

```python
import keras
import numpy as np

# قاموس فئات: نوع المنتج
lookup = keras.layers.StringLookup(
    num_oov_indices=1,          # فهرس مخصّص لكل قيمة خارج القاموس
    oov_token="[UNK]",
    vocabulary=["electronics", "books", "clothing"],
)
print(lookup(["electronics", "unknown-item"]))
# النتيجة المتوقعة: [3, 0]   (0 هو [UNK])
```

**لماذا نستخدم `StringLookup` منفصلًا عن `TextVectorization`؟** لأننا نحتاج تحكّمًا أدقّ: قوائم vocabulary مختلفة (مثلًا أسماء العملاء)، أو أوزان `idf_weights`، أو `invert=True` للترميز العكسي.

### `Hashing`: قاموس بلا ذاكرة

```python
hash_layer = keras.layers.Hashing(
    num_bins=1024,               # حجم فضاء الهاش
    salt=1,                       # يغيّر توزيع الهاش
    output_mode="multi_hot",
)
out = hash_layer(["منتج", "جودة"])
print(out.shape)                 # النتيجة المتوقعة: (2, 1024)
```

**الميزة:** لا vocabulary ولا حالة تُحفظ، حجم ثابت لا ينمو مع البيانات، ويعمل بشكل ممتاز مع التوزيع (streaming).

**العيب:** التصادم (collision) — كلمتان مختلفتان قدتُصادِمنفس الهاش. والـvocabulary غير قابلة للمراجعة (لا يمكنك معرفة ما إذا كانت كلمة نادرة ضاعت).

> **نصيحة:** استخدم `Hashing` عندما يكون القاموس غير محدود (سجلّات، معرّفات) أو عندما تحتاج حجمًا ثابتًا مضمونًا. استخدم `StringLookup` عندما تحتاج_control جودة الـvocabulary.

### `CategoryEncoding` و`Discretization`

```python
import keras
import numpy as np

# ترميز الفئات
cat = keras.layers.CategoryEncoding(num_tokens=5, output_mode="one_hot")
print(cat([1, 3]))               # النتيجة المتوقعة: [[0,1,0,0,0],[0,0,0,1,0]]

# تقسيم الأعداد إلى شرائح
disc = keras.layers.Discretization(bin_boundaries=[0, 10, 20, 30], output_mode="one_hot")
print(disc([5, 15, 25]))         # النتيجة المتوقعة: one-hot لكل شريحة
```

`Discretization` مفيد لتحويل الأعداد المستمرة (السن، السعر، عدد الطلبات) إلى فئات — وهي طريقة فعّالة لالتقاط العلاقات غير الخطية.

### معالجة العربية عمليًا

```python
import keras
import re
import numpy as np


def normalize_arabic(text):
    """توحيد النص العربي: إزالة التشكيل، توحيد الألف والياء والتاء المربوطة."""
    text = re.sub(r"[\u064B-\u0652\u0670]", "", text)   # حذف التشكيل
    text = re.sub(r"[أإآ]", "ا", text)                     # توحيد الألف
    text = re.sub(r"ى", "ي", text)                        # توحيد الياء
    text = re.sub(r"ؤ", "و", text)                        # واو همزة
    text = re.sub(r"ئ", "ي", text)                        # ياء همزة
    text = re.sub(r"ة", "ه", text)                        # تاء مربوطة
    text = re.sub(r"\s+", " ", text).strip()
    return text


samples = np.array([normalize_arabic(t) for t in [
    "الطَّلَبُ ممتازٌ",
    "الطلب ممتاز",
]])
vec = keras.layers.TextVectorization(output_mode="multi_hot")
vec.adapt(samples)
print(vec.get_vocabulary())
# النتيجة المتوقعة: {'[UNK]': 0, 'الطلب': 1, 'ممتاز': 2}
```

> **قاعدة:** طبّع النص العربي **قبل** إدخاله إلى `TextVectorization`، واحفظ دالّة التنظيف في الكود المصدري (وليس يدويًا لكل دفعة). إن استخدمتَ `TextVectorization` مع `standardize="lower_and_strip_punctuation"` فقط، فالتشكيل سيبقى فيُنتج كلمات مختلفة ("ممتاز" و"ممتازٌ".token مختلفان).

## 16.4 مقارنة طبقات المعالجة النصية

| الطبقة | المدخل | يعلّم vocabulary؟ | حجم الناتج | مزايا | عيوب |
|---|---|---|---|---|---|
| `TextVectorization` | نص | نعم (في `adapt`/`fit`) | حسب النمط | كل الأدوات في طبقة واحدة | `adapt` يحتاج مرورًا على البيانات |
| `StringLookup` | نص | نعم | `num_tokens` | تحكّم دقيق، يدعم `invert` | يجب تزويده بالقاموس |
| `IntegerLookup` | أعداد | نعم | `num_tokens` | يصلح للرموز المسبقة الرمزة | لا يحوّل نصًا |
| `Hashing` | نص أو أعداد | **لا** | `num_bins` ثابت | لا حالة، حجم مضمون | تصادم، لا مراجعة للقاموس |
| `CategoryEncoding` | أعداد | لا | `num_tokens` | بسيط جدًا | لا يحوّل نصًا |
| `Discretization` | أعداد | لا | `num_bins` | يلتقط غير الخطية | يحتاج اختيار حدود |
| `Embedding` | أعداد | الأوزان فقط | `output_dim` | متجهات كثيفة تعلّم دلالات | يحتاج vocabulary |

**معيار الاختيار:**
- قاموس محدود ومرئي ⇒ `StringLookup` / `IntegerLookup`.
- قاموس مفتوح أو تدفّق بيانات ⇒ `Hashing`.
- راحة في البداية ⇒ `TextVectorization` مع `output_mode="int"` ثم `Embedding`.
- نموذج خطي أو سريع ⇒ `TextVectorization` مع `output_mode="tf_idf"`.

## 16.5 مثال محلول: تحليل مشاعر مراجعات

متجر إلكتروني يريد تصنيف 30,000 مراجعة إلى إيجابية/سلبية/محايدة.

**الخطوة 1 — اختر تمثيلًا.** البيانات: 30,000 مراجعة، متوسط 25 كلمة، قاموس متوقّع 60,000 كلمة. مع `multi_hot` + `Dense`، الطبقة الأولى ستكون $60,000\times 128 = 7.68$ مليون معامل — أكثر من اللازم. القرار: `output_mode="int"` + `Embedding(64)`.

**الخطوة 2 — ابنِ خطّ المعالجة.**

```python
import keras
import numpy as np

keras.utils.set_random_seed(7)

MAX_TOKENS = 20000
SEQ_LEN = 40

model = keras.Sequential([
    keras.layers.Input(shape=(1,), dtype="string"),
    keras.layers.TextVectorization(
        name="vec",
        max_tokens=MAX_TOKENS,
        standardize="lower_and_strip_punctuation",
        output_mode="int",
        output_sequence_length=SEQ_LEN,
        pad_to_max_tokens=True,
    ),
    keras.layers.Embedding(MAX_TOKENS, 64, mask_zero=True),
    keras.layers.Bidirectional(keras.layers.GRU(32, return_sequences=False)),
    keras.layers.Dropout(0.4),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(3, activation="softmax"),
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

**الخطوة 3 — انتبه لحجم الـvocabulary.** `MAX_TOKENS = 20000` مع `Embedding(MAX_TOKENS, 64)` يُنشئ مصفوفة $20,000\times 64 = 1.28$ مليون معامل — حتى لو كان القاموس الفعلي 8,000 كلمة. الحل: بعد التدريب، قصّ المصفوفة، أو استخدم `input_dim` مطابقًا للقاموس الحقيقي بعد `adapt`.

```python
# بعد التدريب: اعرف الحجم الحقيقي
vocab = model.get_layer(name="vec").get_vocabulary()
real_size = len(vocab)
print("حجم القاموس:", real_size)     # النتيجة المتوقعة: عدد أصغر من 20000
```

**الخطوة 4 — قِس على مقاييس كل صنف** (الفصل 10):

```python
metrics = [
    keras.metrics.SparseCategoricalAccuracy(name="acc"),
    keras.metrics.F1Score(average="macro", name="f1_macro"),
    keras.metrics.Precision(class_id=0, name="p_neg"),
    keras.metrics.Recall(class_id=0, name="r_neg"),
]
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=metrics,
)
```

**الخطوة 5 — استعمل `EarlyStopping` على المقياس الصحيح** (وليس الخسارة):

```python
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_f1_macro",     # المقياس الذي يهمّ العمل
        mode="max",
        patience=4,
        restore_best_weights=True,
    ),
]
```

**الخطوة 6 — الدروس المستفادة.**
1. `multi_hot` كان سيضيف 7.68 مليون معامل زائدة.
2. `GRU` ثنائي الاتجاه يلتقط نفي الجملة («لم يكن **ممتازًا**») الذي يفشل فيه `GlobalAveragePooling` على التضمين.
3. `mask_zero=True` + `Bidirectional(GRU)` يتعاملان مع الحشو بشكل صحيح.
4. الفهرس 0 محجوز لـ`[UNK]` (و للقناع في `Embedding`)، فتأكّد أن `mask_zero=True` يتوافق مع `output_mode="int"` حيث 0 = `[UNK]`… وهنا **تنبيه مهم**: إن استخدمتَ `mask_zero=True` مع قاموس يبدأ من 1، فالقيمة 0 يجب ألّا تكون كلمة حقيقية.

## 16.6 أخطاء شائعة في هذا الفصل

> **إنذار:** نسيان `adapt` أو `fit` قبل الاستدعاء. `TextVectorization` يبدأ بقاموس فارغ، فكل الكلمات تصبح `[UNK]`، وستتدرّب الشبكة على أرقام بلا معنى. symptom: دقّة التدريب عالية ودقّة التحقّق عشوائية.

> **تحذير:** خلط `output_mode="int"` مع `Dense` مباشرة. الأعداد الصحيحة ليست متجهات؛ إدخالها إلى `Dense` يعني أن 30,000 معرّفًا موجبة الرقم تُعامَل كقيم عددية (المعرّف 5000 أكبر من 300!).. العرِض:: تدريب بطيء وغير مستقرّ. الحل: `Embedding` بعد `int` دائمًا.

> **تنبيه:** `pad_to_max_tokens=True` مع `output_sequence_length=None` في وضع `int` — يعطي تسلسلًا بطول متغيّر، فيرفض `Dense` قبوله. حُدّد `output_sequence_length` دائمًا.

> **قاعدة:** لا تستخدم `multi_hot` مع قاموس كبير ثم `Dense` كبيرة. الحساب: $vocab \times units$ معامل. بـ60,000×128 وحدها 7.68 مليون. استخدم `Embedding`.

> **ملاحظة:** `TextVectorization` داخل `Sequential` يُكيف عبر `adapt` تلقائيًا عند أول استدعاء، لكن **داخل نموذج Keras 3Functional** يجب أن تستدعيَ `vec.adapt(texts)` صراحةً أو أن يمرّ `fit` على البيانات.

> **تحذير:** التشكيل العربي. «ممتاز» و«ممتازٌ» كلمتان مختلفتان في القاموس، فتُضعف كل واحدة نصف قوّتها. طبّع النص قبل.

## 16.7 تمارين

1. **حساب.** ما حجم متجّه `multi_hot` لقاموس 25,000 كلمة؟ وكم معاملًا في `Dense(64)` بعده؟ (المتوقع: 25,000 متجه؛ $25,000\times 64 = 1,600,000$ معامل.)
2. **حساب.** في `tf-idf`، كلمة تظهر في 900 مستند من 1000. كم قيمتها تقريبًا لو $\text{tf}=1$؟ (المتوقع: $\log(1000/900) \approx 0.105$.)
3. **حساب.** كلّما زاد $\text{df}$ (تكرار الكلمة في المستندات)، هل يزيد وزن TF-IDF أم ينقص؟ (المتوقع: ينقص، لأن $\log(N/\text{df})$ ينقص.)
4. **برمجة.** أنشئ `TextVectorization(output_mode="count")` على ثلاث جمل واطبع المتجهات. (المتوقع: عدّادات تكرار الكلمات.)
5. **برمجة.** قارن `StringLookup` مع `Hashing(num_bins=8)` على 20 كلمة، ولاحظ التصادم. (المتوقع: `Hashing` يُنتج معرّفات متكرّرة لكلمات مختلفة لأن 8 سلال صغيرة.)
6. **برمجة.** ابنِ `TextVectorization` بـ`output_mode="tf_idf"` على 100 جملة وأظهر أن الكلمة الشائعة لها وزن أصغر. (المتوقع: وزن «الطلب» في كل الجمل أصغر من وزن كلمة نادرة.)
7. **برمجة.** اكتب دالة `normalize_arabic` وأظهر أن «الطَّلَبُ» و«الطلب» يصبحان متطابقين بعدها. (المتوقع: نعم.)
8. **تحليل.** لماذا `mask_zero=True` مهمّ عند استخدام `GlobalAveragePooling1D`؟ (المتوقع: بدونه يُحسب الحشو في المتوسّط فيُضعف الإشارة.)
9. **تصميم.** صمّم خطًا نصيًا لمراجعات بلغة غير معرَّفة (مثل الاسم_SLUG). (المتوقع: `Hashing` بقاموس ثابت + `Embedding`.)
10. **أخطئ عمدًا.** استخدم `output_mode="int"` ثم `Dense(64)` مباشرة. اشرح سلوك التدريب. (المتوقع: أرقام كم/features بلا دلالة؛ تدريب غير مستقرّ ونتائج أسوأ من `Embedding`.)
11. **تحليل.** لماذا لا يصلح `TextVectorization` مع `output_mode="int"`+a`Embedding` إن كان القاموس يتضمّن `[UNK]` في الفهرس 0 و`mask_zero=True`؟ (المتوقع: القيمة 0 ستُعامَل كحشو، فكل الكلمات غير المعروفة ستُخفي.)
12. **تصميم.** صمّم نموذجًا لتصنيف عناوين عقارات بثلاث فئات، مع تحديد `output_mode` والمقاييس. (المتوقع: `int` + `Embedding(64)` + `GlobalAveragePooling1D` + `Dense`، مع `F1Score(average="macro")`.)

## 16.8 ملخص
- النص يحتاج تحويلًا إلى أرقام: تقطيع ← ترقيم ← تمثيل متجهي.
- `TextVectorization` تعلّم القاموس عبر `adapt`/`fit` وتثبّته؛ نسيان ذلك يعني كل شيء `[UNK]`.
- `output_mode="int"` + `Embedding` هو المسار القياسي؛ `multi_hot` يصلح للنماذج الخطية فقط.
- `Embedding` متعلّم يعطي متجهات كثيفة وأبعادًا ثابتة وعلاقات دلالية.
- `StringLookup` للقواميس المراقَبة، و`Hashing` للقواميس المفتوحة بثبات حجم وبلا حالة.
- `Discretization` و`CategoryEncoding` أدوات مفيدة لتحويل الأعداد إلى فئات.
- عالج التشكيل والتطبيع العربي قبل التقطيع.
- انتبه لتضخيم المعاملات: $vocab \times units$ يكلّف كثيرًا.
