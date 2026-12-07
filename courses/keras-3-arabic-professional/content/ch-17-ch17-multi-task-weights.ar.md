# الفصل 17: الأوزان والمهام المتعدّدة: كيف توازن النموذج وتشقّه

> **قصة مفتاحية:** شركة تأمين بنت نموذج تصنيف للمطالبات: «مطالبة عادية» و«مطالبة مشبوهة». في بيانات التدريب كانت 97% عادية. النموذج تعلّم أن يقول «عادية» لكل شيء، وحقّق دقّةً 97%... وسمّى 2 من كل 50 مطالبة مشبوهة. الفريق اكتشف المشكلة من لوحة المراقبة: نسبة التنبيه للمخاطر انخفضت إلى الصفر. المشكلة لم تكن في الشبكة، بل في أن **الخسارة التي دُرِّب عليها النموذج لم تعاقب الخطأ الذي يكلّفه العميل**.

## أهداف الفصل
- [ ] تميّز بين `class_weight` و`sample_weight` و`weighted_metrics` ومتى تستخدم كلًا منها
- [ ] تعرف كيف تعيد الخسارة الموزونة (weighted loss) ترجيح سعة الخطأ في بيانات غير متوازنة
- [ ] تبني نموذجًا متعدّد المداخل (multi-input) في Keras
- [ ] تبني نموذجًا متعدّد المخارج (multi-output) وتوازن بين الخسائر
- [ ] تفهم متى يكون التعلّم متعدّد المهام (multi-task) أفضل من نموذجين منفصلين
- [ ] تعالج عدم التوازن بخمس أدوات مختلفة وتختار بينها بمعيار
- [ ] تصمّم مجموعة مقاييس مناسبة لمهمة غير متوازنة

## 17.1 الرياضيات: كيف يغيّر الوزن الخسارة؟

في الحالة العادية، الخسارة المتوسّطة:

$$
\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} \ell(y_i, \hat{y}_i)
$$

كل عيّنة تحظى بنفس الأهمية. عند **الوزن**، تصبح:

$$
\mathcal{L}_w = \frac{1}{\sum_i w_i}\sum_{i=1}^{N} w_i \,\ell(y_i, \hat{y}_i)
$$

حيث $w_i$ وزن العيّنة $i$. لاحظ ثلاثة أشياء مهمّة:

1. **الأثر مضاعَف**: العيّنة النادرة بوزن 10 تُسهم بعشرة أضعاف في التدرّج.
2. **التطبيع**: القسمة على $\sum w_i$ تمنع تضخيم الخسارة الكلّية مع زيادة الأوزان.
3. **الانحياز**: الشبكة ستُعطي تنبّؤاتها ترجيحًا أعلى للأصناف النادرة — وهذا بالضبط المطلوب في المهام التي تكلّف فيها حالة الفوت inexpensive.

### `class_weight`: وزن حسب الصنف

يُعطى ك قاموس `{class_index: weight}` في `fit`:

$$
w_i = w_{y_i}
$$

الحساب القياسي (العكسي للتكرار):

$$
w_c = \frac{N}{C \cdot n_c}
$$

حيث $N$ إجمالي العيّنات، $C$ عدد الأصناف، و$n_c$ عدد عيّنات الصنف $c$. مثال: أصناف 900/100 ⇒ $w_0 = 1/9 = 0.111$ و$w_1 = 9$.

### `sample_weight`: وزن حسب العيّنة

متجه بطول $N$، يعطي لكل عيّنة وزنها الخاص. مفيد عندما تكون الجودة متفاوتة: صورة ضبابية تُوزن 0.5، وصورة حادّة تُوزن 1.5. وقد يُحسب من **ثقة annotator** أو من درجة العام الماضي.

### `weighted_metrics`: قياس مرجّح

```python
import keras

model = keras.Sequential([
    keras.layers.Input((32,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(2),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(),
        keras.metrics.F1Score(average="macro"),
    ],
    weighted_metrics=[keras.metrics.TruePositives(), keras.metrics.FalsePositives()],
)
```

`weighted_metrics` تُقيَّم بوزن كل عيّنة، فتُعطي صورة أوضح عن الأداء على المجموعات المهمّة.

> **قاعدة:** `class_weight` و`sample_weight` يؤثّران في **الخسارة** (أي في التدرّجات والتعلّم)، و`weighted_metrics` تؤثّر في **القياس فقط**. عالج الخلل في مكانه الصحيح.


## 17.2 التصنيف المتعدّد: مخرج واحد أو متعدّد؟

| النوع | شكل المخرج | شكل التسمية | الخسارة المناسبة |
|---|---|---|---|
| ثنائي | `(batch, 1)` مع sigmoid | `(batch, 1)` | `BinaryCrossentropy` |
| ثنائي متعدّد التسميات | `(batch, 1)` مع sigmoid | `(batch, C)` | `BinaryCrossentropy` |
| متعدّد الصنف | `(batch, C)` مع softmax | `(batch, C)` one-hot | `CategoricalCrossentropy` |
| متعدّد الصنف المُفهرس | `(batch, C)` مع softmax | `(batch,)` أرقام | `SparseCategoricalCrossentropy` |

> **نصيحة:** `SparseCategoricalCrossentropy` أرخص من `CategoricalCrossentropy` لأن الأولى لا تحتاج تحويل التسميات إلى one-hot. استخدمها كلّما كانت التسميات أرقامًا.

> **تحذير:** `from_logits=True` يعني أن الخسارة تتوقّع **لوغاريتمات** (بلا softmax). إن مرّرتَ `from_logits=True` مع طبقة softmax، ستطبّق softmax مرّتين فتُنتج احتمالات مشوّهة. إن اخترت `from_logits=True`، فاجعل الطبقة الأخيرة **بلا تفعيل**:
> ```python
> keras.layers.Dense(C)   # بلا activation
> loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
> ```

## 17.3 المهام المتعدّدة: ثلاثة أنماط

### النمط الأول: مدخلات متعدّدة

When كل عيّنة تحمل أكثر من نوع من الخصائص. مثال: تصنيف منتج من (صورة + وصف نصّي + السعر).

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# مدخلات متعدّدة: صورة + متجه خصائص
img_input = keras.Input(shape=(32, 32, 3), name="image")
feat_input = keras.Input(shape=(10,), name="features")

x = keras.layers.Conv2D(32, 3, activation="relu")(img_input)
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dense(64, activation="relu")(x)

y = keras.layers.Dense(32, activation="relu")(feat_input)

merged = keras.layers.Concatenate()([x, y])
out = keras.layers.Dense(4, activation="softmax")(merged)

model = keras.Model(inputs=[img_input, feat_input], outputs=out)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",   # التسميات أعداد صحيحة
    metrics=["accuracy"],
)
model.summary()

# بيانات تجريبية
imgs = np.random.rand(64, 32, 32, 3).astype("float32")
feats = np.random.rand(64, 10).astype("float32")
labels = np.random.randint(0, 4, size=64)

history = model.fit(
    {"image": imgs, "features": feats},
    labels,
    epochs=3,
    batch_size=8,
    verbose=0,
)
```

**شرط أساسي:** يجب أن يطابق ترتيب القواميس في `fit` ترتيب المدخلات في $Model(inputs=...)$. انتبه: القواميس في `fit` تمرّ بالترتيب **ال أبجدي**Sometimes في Keras 3؟ لا — Keras 3 يطابق بالاسم إذا كان `inputs` dict، وبالترتيب إذا كان list. استخدم **dict** دائمًا لتجنّب الالتباس.

### النمط الثاني: مخرجات متعدّدة

Network واحدة تخرج عدة تنبّؤات. مثال: كشف العيوب (صنف +_boxes).

```python
import keras
import numpy as np

# مخرجان: تصنيف العيّنة + انحدار العيب
class_out = keras.Input(shape=(1,), name="y_class")
reg_out = keras.Input(shape=(1,), name="y_reg")

inp = keras.Input(shape=(20,), name="features")
h = keras.layers.Dense(64, activation="relu")(inp)
h = keras.layers.Dense(32, activation="relu")(h)

pred_class = keras.layers.Dense(3, activation="softmax", name="class")(h)
pred_reg = keras.layers.Dense(1, name="reg")(h)

multi = keras.Model(inputs=inp, outputs=[pred_class, pred_reg])
multi.compile(
    optimizer="adam",
    loss={
        "class": "sparse_categorical_crossentropy",
        "reg": "mse",
    },
    loss_weights={
        "class": 1.0,
        "reg": 0.1,     # وازن بين المخرجين
    },
    metrics={
        "class": ["accuracy"],
        "reg": ["mae"],
    },
)
```

**`loss_weights` هي معادلة الموازنة.** بدونها، ستسيطر الخسارة الأكبر (مثلاً MSE على قيم كبيرة) على التدرّجات، ويتجاهل النموذج الخسارة الأصغر. القيمة 0.1 تعني «كل وحدة خطأ في الانحدار تساوي 0.1 من وحدة خطأ التصنيف».

### النمط الثالث: تعلّم متعدّد المهام (Multi-task)

بدل نموذجين منفصلين (واحد للعيّنات وواحد للعيب)، نموذج واحد يتعلّم مهمّتين تتشاركان.jet representation.

```python
import keras

inp = keras.Input(shape=(20,))
shared = keras.layers.Dense(64, activation="relu")(inp)
shared = keras.layers.BatchNormalization()(shared)
shared = keras.layers.Dense(32, activation="relu")(shared)

out_a = keras.layers.Dense(1, activation="sigmoid", name="task_a")(shared)
out_b = keras.layers.Dense(1, activation="sigmoid", name="task_b")(shared)

mtl = keras.Model(inputs=inp, outputs=[out_a, out_b])
mtl.compile(
    optimizer="adam",
    loss={"task_a": "binary_crossentropy", "task_b": "binary_crossentropy"},
    loss_weights={"task_a": 1.0, "task_b": 0.5},
)
```

**متى يتفوّق على نموذجين منفصلين؟**
- المهام **مرتبطة** (تشترك في بنية تمثيل مفيدة).
- البيانات **محدودة** (المهمة النادرة تستفيد من بيانات المهمة الغزيرة عبر التمثيل المشترك).
- تحتاج **حجم نموذج** أصغر في الإنتاج (شبكة واحدة).

**متى يكون أسوأ؟**
- المهام **متنافسة** أو غير مرتبطة؛ عندها يتضارب التدرّجان.
- كل مهمة تحتاج **سعة** مختلفة كثيرًا.

> **نصيحة:** وزّع الخسائر بحيث تعكس تكرار المهام. المهمة النادرة تحتاج وزنًا أكبر عادةً، لا أصغر.

## 17.4 خمس أدوات لعدم التوازن

| الأداة | المبدأ | متى تختارها | الكلفة |
|---|---|---|---|
| `class_weight` | وزن في الخسارة | أسرع حل، فعّال عادةً | قد يخفض الدقّة العامة |
| `sample_weight` | وزن لكل عيّنة | جودة متفاوتة للعيّنات | تحتاج حساب الأوزان |
| `Data augmentation` | توليد تنوّع | أمثلة نادرة قليلة | تحتاج عمليات مناسبة |
| `Focal loss` | تركيز على الصعب | تشبّه extreme imbalance | تتطلّب `BinaryFocalCrossentropy` |
| `Resampling` | أكثر/أقلّ عيّنات | تحكّم كامل | خطر تسرّب أو تشويه التوزيع |

### Focal Loss: لماذا يعمل؟

الخسارة المتقاطعة العادية تعاقب التنبّؤ **السهل** بنفس القدر الذي تعاقب به التنبّؤ **الصعب**:

$$
\mathcal{L}_{CE} = -\alpha_t (1 - p_t)^{\gamma} \log(p_t)
$$

حيث $p_t$ احتمال الصنف الحقيقي، و$\gamma \ge 0$ «معامل التركيز». عند $\gamma = 2$ تُقلَّص خسارة الأمثلة السهلة (منخفضة $p_t$ بعد التصحيح) إلى الربع تقريبًا، بينما تبقى خسارة الأمثلة الصعبة شبه كما هي. النتيجة: الشبكة **تتركّز** على النادرة.

Keras 3 يوفّرها جاهزة: `keras.losses.BinaryFocalCrossentropy` و`keras.losses.CategoricalFocalCrossentropy` (مع `alpha` و`gamma`).

```python
import keras

loss = keras.losses.BinaryFocalCrossentropy(
    from_logits=False,
    alpha=0.25,     # وزن الصنف النادر
    gamma=2.0,      # معامل التركيز
)
model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
```

## 17.5 مثال محلول: تصنيف معاملات مشبوهة

**الخطوة 1 — قِس الفجوة.** النموذج: دقّة 0.985، استدعاء على الصنف المشبوه 0.09. مرفوض تمامًا: 91% من الاحتيال يمرّ.

**الخطوة 2 — جرّب `class_weight` أولًا** (أسرع وأقلّ تعقيدًا):

```python
import keras
import numpy as np

counts = np.array([98000, 2000])           # 98% / 2%
n = counts.sum()
weights = n / (len(counts) * counts)       # [0.510, 25.0]
class_weight = {0: float(weights[0]), 1: float(weights[1])}
print(class_weight)   # النتيجة المتوقعة: {0: 0.5102, 1: 25.0}

model.fit(x_train, y_train, class_weight=class_weight, epochs=5, verbose=0)
```

**النتيجة:** الاستدعاء ارتفع إلى 0.61، والدقّة انخفضت إلى 0.958. تحسّن كبير لكن الاستدعاء ما زال غير كافٍ (Fortune: 39% من الاحتيال يمرّ).

**الخطوة 3 — ضَع Focal Loss** فوق ذلك:

```python
loss = keras.losses.BinaryFocalCrossentropy(
    from_logits=True,
    alpha=0.75,     # أنزّل وزن الصنف الشائع
    gamma=2.0,
)
model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss=loss,
    metrics=[
        keras.metrics.BinaryAccuracy(),
        keras.metrics.Precision(),
        keras.metrics.Recall(),
        keras.metrics.AUC(),
    ],
)
```

**النتيجة:** الاستدعاء 0.87، والدقّة 0.941، والـPrecision 0.62.

**الخطوة 4 — ضَع العتبة، لا النموذج.** مع `from_logits=True` لا يمكنك تمرير `threshold` إلى `BinaryAccuracy` مباشرة (لأنه يعمل على الاحتمالات). الحل: طبقة sigmoid في الاستدلال، أو تمرير العتبة يدويًا:

```python
# بعد التدريب: جرّب عتبات مختلفة على الاحتمالات
probs = model.predict(x_val).ravel()
y_true = y_val.ravel()
for thr in (0.3, 0.5, 0.7):
    pred = (probs >= thr).astype("float32")
    tp = float(np.sum((pred == 1) & (y_true == 1)))
    fp = float(np.sum((pred == 1) & (y_true == 0)))
    fn = float(np.sum((pred == 0) & (y_true == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    print(f"thr={thr}: P={precision:.3f} R={recall:.3f}")
```

> **ملاحظة:** اختيار العتبة قرار **تشغيلي** لا رياضي: حدّد من تحلّة الفريق «كم تنبيهًا خاطئًا يمكن تحمّله أسبوعيًا؟» ثم اختر العتبة التي تحقّق ذلك. أداة `keras.metrics.RecallAtPrecision` تساعد في البحث الآلي.

**الخطوة 5 — راقب المقاييس الصحيحة.** مع 2% إيجابيات، لا يصحّ مراقبة `accuracy`. راقب `val_auc` و`val_recall` مع `mode="max"`.

```python
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_recall", mode="max", patience=5,
                                   restore_best_weights=True),
]
```

**الخطوة 6 — الخاتمة.** الحل النهائي: `class_weight` + Focal Loss + اختيار عتبة + مراقبة مقاييس الندرة = استدعاء 0.87 مع precision 0.62. بدقّة 94% لكنّها الآن ذات معنى تشغيلي: من بين كل 100 تنبيه، 62 صحيحة.

## 17.6 أخطاء شائعة في هذا الفصل

> **إنذار:** تمرير `class_weight` إلى `evaluate` أو `predict`. هذه المعاملات تعمل في `fit` فقط. عند التقييم، احسب المقاييس على البيانات كما هي (غير موزونة) حتى تحصل على الأداء الحقيقي.

> **تحذير:** `class_weight` مع `from_logits=True` وخسارة `CategoricalCrossentropy`: تأكّد أن `alpha` في Focal Loss و`class_weight` لا يتضاعفان بلا داعٍ — جرّب واحدًا ثم الآخر.

> **تنبيه:** `loss_weights` في مخرج متعدّد forgotten. الخسارة الأكبر (MSE على قيم كبيرة) ستُطغى على الخسارة الأصغر. عيّن `loss_weights` consciously.

> **قاعدة:** `sample_weight` يجب أن يكون **مصفوفة ذات بعد واحد** بطول عدد العيّنات (أو بعدًا إضافيًا يطابق batch). تمرير مصفوفة ثنائية (batch, 1) يُنتج أخطاء أو نتائج خاطئة بصمت في بعض المسارات.

> **ملاحظة:** `class_weight` بــقيم كبيرة جدًا (مثل 100) قد يجعل الشبكة **تتنبّأ بالصنف النادر دائمًا**. راقب الـPrecision: إذا انخفضت تحت 0.3 فالموازنة مفرطة.

> **تحذير:** خلط `SparseCategoricalCrossentropy` مع تسميات one-hot. إن كانت تسمياتك one-hot استخدم `CategoricalCrossentropy`؛ وإلا ستتوقّع الأولى أرقامًا (0,1,2) وتفسّر 1.0 على أنها الصنف 1 لا « prob 1.0».

## 17.7 تمارين

1. **حساب.** صنفان: 900 و100 عيّنة. احسب `class_weight` بالصيغة $N/(C n_c)$. (المتوقع: $\{0: 0.556,\ 1: 5.0\}$.)
2. **حساب.** ثلاثة أصناف: 700، 250، 50. احسب الأوزان. (المتوقع: $\{0: 0.476,\ 1: 1.333,\ 2: 6.667\}$.)
3. **حساب.** عيّنة وزنها 3 في دفعة من 4 عيّنات. ما نصيبها من الخسارة الموزونة (قبل التطبيع)؟ (المتوقع: $3/(3+1+1+1) = 50\%$.)
4. **تحليل.** لماذا تعطي `class_weight` النادرة وزنًا أكبر **وتنقص** الدقّة العامة؟ (المتوقع: لأنها تعاقب أخطاء الصنف النادر أكثر، فتنزلق حدود القرار لصالحه وتُخطئ الصنف الشائع أكثر.)
5. **برمجة.** ابنِ نموذجًا تصنيف ثنائي ودرّبه مع `class_weight` ثم بدونه، وقارن الـRecall. (المتوقع: ارتفاع ملحوظ في الـRecall مع `class_weight`.)
6. **برمجة.** أضف `keras.metrics.F1Score(average="macro")` إلى `metrics` وراقب `val_f1_macro` في `EarlyStopping`. (المتوقع: توقّف مبكّر على أفضل F1.)
7. **برمجة.** أنشئ نموذجًا بمخرجين (تصنيف + انحدار) مع `loss_weights` واضبط `history.history` بقراءة الخسائرتين. (المتوقع: مفتاحان في `history.history` لكل خسارة.)
8. **برمجة.** ابنِ نموذجًا بمدخلين (صورة + نص) ودرّبه بقاموس `{"image": ..., "text": ...}`. (المتوقع: تدريب يعمل؛ استخدام قائمة بدل القاموس قد يُبدّل ترتيب المدخلات.)
9. **تحليل.** متى يكون نموذجان منفصلان أفضل من نموذج متعدّد المهام؟ (المتوقع: حين تكون المهام غير مرتبطة، أو تحتاج كلٌّ منها سعة مختلفة، أو حين تكون إحدى المهام نادرة جدًا لدرجة أن التدرّج المشترك يفسدها.)
10. **أخطئ عمدًا.** أضف $alpha=0.25$ في Focal Loss مع `class_weight` معًا، وراقب: هل يتضاعف التأثير؟ (المتوقع: نعم، عمليًا يتضاعف تركيز الشبكة على النادرة؛ اضبط أحدهما فقط.)
11. **تحليل.** لماذا يبقى الـAUC مؤشرًا جيدًا مع بيانات 2% إيجابيات، بينما الـAccuracy لا تصلح؟ (المتوقع: AUC يقيس الترتيب ويقاوم الانحياز، أما Accuracy فمفيدة فقط عند توازن الأصناف.)
12. **تصميم.** صمّم نموذجًا لمهمة: تصنيف المعاملة + التنبّؤ بمبلغها. (المتوقع: مخرجان، خسارة `sparse_categorical_crossentropy` + `mse`، مع `loss_weights` متوازنة تناسب مقياسَي المخرجين.)

## 17.8 ملخص
- `class_weight` يوازن **الخسارة**، و`weighted_metrics` يوازن **القياس**، و`sample_weight` يعطي وزنًا لكل عيّنة.
- الوزن يضاعف مساهمة العيّنة في التدرّج، مع تطبيع by مجموع الأوزان.
- `loss_weights` ضرورية في المخرجات المتعدّدة، وإلا طغت الخسارة الأكبر.
- `SparseCategoricalCrossentropy` أرخص من `CategoricalCrossentropy` للملصقات الرقمية.
- `from_logits=True` تعني مخرجات بلا softmax.
- أدوات عدم التوازن: `class_weight`، `sample_weight`، التعزيز، Focal Loss، إعادة التشكيل — اختر بحسب طبيعة الخلل.
- العتبة قرار تشغيلي؛ عايِن المقياس النادر لا الدقّة.
- التعلّم المتعدّد المهام يفيد حين ترتبط المهام وتتندر البيانات؛ ويضرّ حين تتنافس.
