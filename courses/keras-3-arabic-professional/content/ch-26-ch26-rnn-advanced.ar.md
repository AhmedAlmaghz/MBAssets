# الفصل 26: الشبكات التكرارية المتقدّمة

> **قصة مفتاحية:** نظام تحليل مشاعر يقرأ تقييمًا من 200 كلمة. طبقة LSTM واحدة «ترى» الكلمات من اليسار إلى اليمين فقط — لكنّ كلمة «ليس» في بداية الجملة تغيّر معنى كلّ ما بعدها. الشبكة التكرارية المتقدّمة تحلّ هذه المشكلة بعدّة أدوات: قراءة في الاتجاهين، التفاف زمني محليّ، انتباه على الخطوات، وقناع يُخفي الحشو. كلّ أداة تعالج نقصًا محدّدًا في RNN الكلاسيكية.

## أهداف الفصل
- [ ] تبني `Bidirectional` وتفهم مضاعفة الذاكرة والأوزان
- [ ] تستخدم `Conv1D` لتقطيع النافذة الزمنية قبل LSTM
- [ ] تُضيف طبقة انتباه على مُخرَج LSTM لالتقاط الاعتماد البعيد
- [ ] تستخدم `Masking` لتجنّب تلوّث الحالة بالحشو
- [ ] تُقارن الطرق الأربع على مهمّة حقيقية بالمعايير
- [ ] تبني نموذجًا يجمع أدوات اثنين أو ثلاثة منها

## 26.1 أربع مشاكل وحلّ لكلّ واحدة


| المشكلة | الأثر العملي | الحلّ في Keras 3 |
|---|---|---|
| النسيان بعيدًا | فقدان السياق من 200 خطوة | LSTM / GRU |
| قراءة باتّجاه واحد | لا يستفيد من ما بعد | `Bidirectional` |
| نافذة زمنية محدودة | لا يلاحظ نمطًا قصيرًا | `Conv1D` قبل LSTM |
| حساسية للحشو | تلوّث الحالة بالأصفار | `Masking` |

كلّ أداة من هؤلاء تُعالج مشكلة محدّدة، ولا يوجد منها بديل شامل. فيما يلي شرح كلّ واحدة وحالة استخدامها.

## 26.2 Bidirectional: قراءة في الاتجاهين

الشبكة التكرارية الكلاسيكية تقرأ التسلسل من اليسار إلى اليمين. لكنّ اللغة الطبيعية (والعربية على الأخصّ) لديها اعتماد **باتّجاهين**: كلمة «ليس» في بداية الجملة تُغيّر معنى نهايتها، وكلمة «أهمّ» في نهاية الجملة تُغيّر معنى بدايتها.

`Bidirectional` تُنشئ نسختين من الطبقة التكرارية: واحدة تقرأ إلى الأمام وأخرى إلى الخلف، ثم تُدمج مُخرَجاتهما:

$$
h_t = \text{Merge}(\overrightarrow{h_t},\ \overleftarrow{h_t})
$$

حيث $\overrightarrow{h_t}$ الحالة في الاتجاه الأمامي، و$\overleftarrow{h_t}$ الحالة في الاتجاه الخلفي، و$\text{Merge}$ إمّا جمع أو دمج (concatenation) — والافتراضيّ في Keras هو الدمج.

**النقطة الحسّاسة:** الدمج يضاعف حجم المُخرَج. إذا كان LSTM بـ 64 وحدة، ف`Bidirectional(LSTM(64))` يعطي مُخرَجًا بحجم 128. وهذا يعني أنّ الطبقة التالية تحتاج أن تكون بحجم مناسب.

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بيانات مُصنّعة: 500 تسلسل، 30 خطوة، 6 ميزات
n, T, d = 500, 30, 6
x = np.random.rand(n, T, d).astype("float32")
y = np.random.randint(0, 2, size=(n,)).astype("int32")

# ─── 2. نموذج ثنائيّ الاتجاه
inp = keras.Input(shape=(T, d))
# Bidirectional يُنشئ نسختين من LSTM ويُدمج مُخرَجاتهما (الافتراضيّ: دمج)
h = keras.layers.Bidirectional(keras.layers.LSTM(32))(inp)
# حجم المُخرَج = 32 × 2 = 64
h = keras.layers.Dropout(0.3)(h)
out = keras.layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(inp, out)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x, y, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
# النتيجة المتوقعة: دقّة ≈ 0.55–0.65 على بيانات عشوائية.
```

> **تنبيه:** `Bidirectional` يضاعف عدد المعاملات في الطبقة الداخلية. إن كان LSTM بـ 64 وحدة، فستحصل على 128 وحدة فعليًّا — راقب `model.summary()` لا الوحدات المُمرَّرة.

## 26.3 Conv1D: نافذة زمنية محليّة

في كثير من البيانات التسلسلية (الصوت، المستشعرات، النصوص)، النمط القصير مهمّ أكثر من الاعتماد البعيد. `Conv1D` تُطبّق التفافًا على نافذة زمنية (مثل 3 أو 5 خطوات)، فتُستخرج الميزات المحليّة قبل أن تُدخل إلى LSTM. هذه التقنية هي أساس WaveNet وأشباهها.

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

n, T, d = 500, 40, 8
x = np.random.rand(n, T, d).astype("float32")
y = (np.random.rand(n) < 0.4).astype("int32")

inp = keras.Input(shape=(T, d))
h = keras.layers.Conv1D(32, 3, padding="same", activation="relu")(inp)   # نافذة 3
h = keras.layers.MaxPooling1D(2)(h)                                       # 40 → 20
h = keras.layers.LSTM(32)(h)
out = keras.layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(inp, out)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x, y, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
# النتيجة المتوقعة: دقّة ≈ 0.55–0.65 على بيانات عشوائية.
```

**متى تستخدم `Conv1D` قبل LSTM؟** عندما تكون التسلسلات طويلة (> 200 خطوة) والنمط القصير مهمّ — فالتفاف 3 خطوات يُخفض التسلسل إلى نصف طوله فيُقلّص زمن LSTM إلى النصف.

## 26.4 Attention على مُخرَج LSTM

LSTM تُمثّل التسلسل في الحالة الأخيرة، وهذا يُفقد معلومة الخطوات الأخرى. طبقة الانتباه تُعطي وزنًا لكلّ خطوة ثم تُجمّع المعلومات موزونة:

$$
\alpha_t = \frac{\exp(w^T \tanh(W_h h_t))}{\sum_{t'} \exp(w^T \tanh(W_h h_{t'}))}, \qquad c = \sum_t \alpha_t h_t
$$

حيث $w$ متجه الانتباه، و$W_h$ مصفوفة، و$\alpha_t$ وزن الخطوة $t$، و$c$ السياق المُجمَّع. المجموع على الخطوات $\sum_t \alpha_t = 1$.

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

n, T, d = 500, 30, 8
x = np.random.rand(n, T, d).astype("float32")
y = (np.random.rand(n) < 0.4).astype("int32")

inp = keras.Input(shape=(T, d))
# نحتاج مُخرَج كلّ خطوة لا الحالة الأخيرة فقط
h = keras.layers.LSTM(32, return_sequences=True)(inp)
# انتباه على مُخرَجات كلّ الخطوات
attn = keras.layers.MultiHeadAttention(num_heads=2, key_dim=16)(h, h)
h = keras.layers.GlobalAveragePooling1D()(attn)
out = keras.layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(inp, out)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x, y, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
# النتيجة المتوقعة: دقّة ≈ 0.55–0.65 على بيانات عشوائية.
```

> **نصيحة:** `MultiHeadAttention` في Keras 3 تُقبل مُدخلًا واحدًا للسؤال والمفتاح والقيمة — وهذا ما يُسمّى **الانتباه الذاتيّ**. إن أردت انتباهًا بين تسلسلين مختلفين، فمرّر مُدخلين.

## 26.5 Masking: تجنّب تلوّث الحالة

في تسلسلات ذات أطوال مختلفة، نُحشوها بأصفار حتى تصل إلى طول موحّد. بلا `Masking`، تُعالج الأصفار كأنّها بيانات حقيقية، فتُلوّث الحالة المخفية وتُفسد التنبّؤ.

`Masking` تُخبر النموذج: «هذه الخطوات أصفار — تجاهلها».

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بيانات بأطوال مختلفة، مُحشوّة إلى 40 خطوة
n, T, d = 500, 40, 6
x = np.random.rand(n, T, d).astype("float32")
# نُصفّر الخطوات الأخيرة في بعض التسلسلات (محاكاة تسلسلات قصيرة)
lengths = np.random.randint(10, T, size=(n,))
for i, L in enumerate(lengths):
    x[i, L:, :] = 0.0
y = (np.random.rand(n) < 0.4).astype("int32")

# ─── 2. Masking كأول طبقة
inp = keras.Input(shape=(T, d))
h = keras.layers.Masking(mask_value=0.0)(inp)
h = keras.layers.LSTM(32)(h)
out = keras.layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(inp, out)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x, y, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
# النتيجة المتوقعة: أداء أفضل مقارنة بـ LSTM بلا Masking
# لأنّ الحالة لم تتلوّث بالأصفار.
```

> **قاعدة:** إذا كان التسلسل له أطوال مختلفة، `Masking` شرطٌ لا تحسين اختياريّ. النموذج بلا Masking يعلّم أنّ الأصفار معلومة — وهو خطأ منهجيّ.

## 26.6 مثال محلول: تصنيف مشاعر مراجعات العملاء

**المهمة:** تصنيف مراجعات العملاء إلى إيجابية/سلبية. لديك 4000 مراجعة بأطوال مختلفة (من 20 إلى 400 كلمة).

**الخطوة 1 — LSTM واحدة.** `TextVectorization` → `Embedding` → `LSTM(64)`. دقّة التحقّق $= 81\%$.

**الخطوة 2 — Bidirectional.** `Bidirectional(LSTM(64))`. دقّة $= 84\%$. **مكسب +3%** — لأنّ كلمة «ليس» في بداية الجملة تُقرأ الآن في الاتجاهين.

**الخطوة 3 — Masking.** إضافة `Masking` قبل LSTM. دقّة $= 85\%$. **مكسب +1%** — لأنّ المراجعات القصيرة كانت تُلوّث الحالة بالأصفار.

**الخطوة 4 — Conv1D قبل LSTM.** `Conv1D(32, 3)` + `MaxPooling1D(2)` + LSTM(64). دقّة $= 86\%$. **مكسب +1%** مع تسريع التدريب 40%.

**الخطوة 5 — الانتباه.** إضافة `MultiHeadAttention` على مُخرَج LSTM. دقّة $= 87\%$.

**الخطوة 6 — القرار.** احتفظنا بـ Bidirectional + Masking + Conv1D: أداء جيّد وزمن تدريب مقبول. الانتباه مكسب إضافي صغير لكنه يرفع الكلفة الحسابية بمرّات — قرار مقايضة.

## 26.7 جدول القرار

| الأداة | مكسب نموذجي | كلفة حسابية | متى تستخدمها |
|---|---|---|---|
| `Bidirectional` | +2–4% دقّة | 2× في المعاملات | النصوص واللغة الطبيعية |
| `Conv1D` قبل LSTM | +1–2% + تسريع | منخفضة | تسلسلات طويلة + نمط قصير مهمّ |
| `Masking` | +0.5–1.5% | صفر | تسلسلات بأطوال مختلفة |
| `MultiHeadAttention` | +1–2% | مرتفعة | تسلسلات طويلة جدًا + مهمّات معقّدة |

> **قاعدة القرار:** كلّ أداة تكسب 1–4% وتكلّف زمنًا. لا تُضِف أداةً إلّا إذا كان مكسبها مُقاسًا على بياناتك لا على أرقام من ورقة.

### مقارنة الأدوات الأربع على نفس البيانات

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بيانات بأطوال مختلفة (مُحشوّة)
n, T, d = 600, 30, 6
x = np.random.randn(n, T, d).astype("float32")
lengths = np.random.randint(10, T, size=(n,))
for i, L in enumerate(lengths):
    x[i, L:, :] = 0.0
y = (x[:, :, 0].mean(axis=1) > 0.1).astype("int32")

def make_model(with_mask=False, bidir=False, conv=False):
    """يبني نموذجًا بأدوات محدّدة."""
    layers = [keras.Input(shape=(T, d))]
    if with_mask:
        layers.append(keras.layers.Masking(mask_value=0.0))
    if conv:
        layers += [keras.layers.Conv1D(16, 3, padding="same",
                                       activation="relu"),
                   keras.layers.MaxPooling1D(2)]
    core = keras.layers.LSTM(32)
    layers.append(keras.layers.Bidirectional(core) if bidir else core)
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    m = keras.Sequential(layers)
    m.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=[keras.metrics.BinaryAccuracy(name="acc")])
    return m

configs = [
    ("LSTM فقط", dict()),
    ("+ Masking", dict(with_mask=True)),
    ("+ Masking + Bidir", dict(with_mask=True, bidir=True)),
    ("+ Masking + Conv + Bidir", dict(with_mask=True, bidir=True, conv=True)),
]
for name, kw in configs:
    m = make_model(**kw)
    m.fit(x, y, epochs=5, batch_size=32, validation_split=0.2, verbose=0)
    acc = m.evaluate(x[:150], y[:150], verbose=0)[1]
    params = m.count_params()
    print(f"{name:28s} acc={acc:.3f} params={params}")
# النتيجة المتوقعة: الدقّة تتحسّن تدريجيًّا، وعدد المعاملات يتصاعد
# مع Bidirectional (×2) ويقلّ مع Conv (تقليص الطول).
```

> **ملاحظة:** هذه المقارنة هي نموذج الـ ablation الذي ناقشته الفصل 20: أداة واحدة في كلّ تدريب، وبذرة ثابتة، والنتيجة تُسجَّل في جدول — لا قرار بناءً على «شعور» أنّ الأداة مفيدة.

## 26.8 أخطاء شائعة في هذا الفصل

> **إنذار:** استخدام `Bidirectional` مع `stateful=True`. لا تُدعم — أو تُعطي سلوكًا غير متوقّع لأنّ الاتجاهين يتطلّبان حالتين منفصلتين.

> **تحذير:** `Bidirectional` مع طبقة تنبّؤ زمنيّ (توقّع الخطوة التالية). في هذا النمط، الاتجاه الخلفي «يرى» المستقبل — وهذا تسريب. استخدم Bidirectional في التصنيف فقط، لا في التنبّؤ.

> **تنبيه:** `Conv1D` بلا `padding="same"` يُقلّص الأبعاد الزمنية، فلا يُطابق LSTM ما بعده. راجع الأبعاد في `summary()` قبل التدريب.

> **ملاحظة:** `Masking` تعمل على قيمة واحدة (`mask_value=0.0`). إن كان مقياس بياناتك يُحيّد حول الصفر، فالصفر ليس «قيمة مفقودة» — راجع مقياسك قبل التطبيق.

> **قاعدة:** `Bidirectional` بلا `return_sequences=True` يعطي مُخرَجًا واحدًا. إن أردت أن تُمرّره إلى LSTM أخرى أو انتباه، فأضِفها.

> **تحذير:** `MultiHeadAttention` بحجم `key_dim` يساوي `projection_dim` كاملًا يضاعف المعاملات بلا فائدة. القاعدة: `key_dim = projection_dim // num_heads`.

## 26.9 تمارين

1. **حساب.** طبقة `LSTM(64)` على مُدخل 32 ميزة. كم معاملًا؟ (المتوقع: $4(32+64) \cdot 64 + 4 \cdot 64 = 24{,}704$.)
2. **حساب.** `Bidirectional(LSTM(64))` على نفس الإعدادات. كم معاملًا؟ (المتوقع: ضعف الطبقة الأمامية = $49{,}408$.)
3. **حساب.** `Conv1D(32, 3)` على تسلسل بطول 40. كم طول المُخرَج مع `padding="same"`؟ (المتوقع: 40 — لأنّ الحشو يحفظ الطول.)
4. **حساب.** نفس الإعداد مع `padding="valid"`. كم طول المُخرَج؟ (المتوقع: $40 - 3 + 1 = 38$.)
5. **برمجة.** ابنِ نموذجًا بـ `Bidirectional(LSTM(64, return_sequences=True))` واطبع الشكل. (المتوقع: `(batch, T, 128)` — لأنّ الدمج يضاعف بعد الوحدة.)
6. **برمجة.** قارن زمن دورة تدريب بين `LSTM(64)` و `Bidirectional(LSTM(64))` على نفس البيانات. (المتوقع: 2× تقريبًا.)
7. **برمجة.** ابنِ نموذجًا بـ `Masking` ونموذجًا بلا، ودرّبهما على بيانات ذات أطوال مختلفة. (المتوقع: النموذج مع Masking أداءً أفضل بـ 1–2%.)
8. **إصلاح خطأ.** الكود التالي يعطي خطأ:
   ```python
   inp = keras.Input(shape=(T, d))
   x = keras.layers.Bidirectional(keras.layers.LSTM(64))(inp)
   x = keras.layers.LSTM(32)(x)
   ```
   (المتوقع: الطبقة الأولى تحتاج `return_sequences=True` لأنّها لا تعطي سوى الحالة الأخيرة، فلا يُقبل LSTM ثانية.)
9. **برمجة.** قارن `Bidirectional(LSTM(32))` مع `LSTM(64)` من حيث الدقّة وعدد المعاملات. (المتوقع: نفس عدد الوحدات تقريبًا، لكنّ Bidirectional أفضل دقّة على النصوص.)
10. **تحليل.** لماذا `Bidirectional` غير مناسب في التنبّؤ بالسلاسل الزمنية؟ (المتوقع: لأنّ الاتجاه الخلفي يرى المستقبل — وهذا تسريب؛ النموذج في الإنتاج لا يملك المستقبل.)
11. **تصميم.** نظام تصنيف تسلسلات صوتية بطول 200 خطوة. أيّ أدوات تُضيف، وبأيّ ترتيب؟ (المتوقع: Conv1D للنمط القصير → MaxPooling لتقليص الطول → LSTM → Bidirectional؛ Masking إن كانت الأطوال متفاوتة.)
12. **برمجة.** طبّق `MultiHeadAttention` على مُخرَج LSTM بـ `return_sequences=True`، واطبع الشكل. (المتوقع: `(batch, T, projection_dim)` — بلا تغيير في الأبعاد الزمنية.)

## 26.10 ملخص
- `Bidirectional` يقرأ التسلسل في الاتجاهين ويُدمج المُخرَجات — يضاعف المعاملات.
- `Conv1D` قبل LSTM يُستخرج النمط القصير ويُقلّص زمن LSTM.
- `Masking` شرطٌ لا تحسين اختياريّ عندما تكون الأطوال متفاوتة.
- `MultiHeadAttention` على مُخرَج LSTM يُلتقط الاعتماد البعيد، لكنه يكلّف حسابًا مرتفعًا.
- كلّ أداة تعالج نقصًا محدّدًا — لا بديل شامل.
- قِس مكسب كلّ أداة على بياناتك لا على أرقام من الأوراق.
