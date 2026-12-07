# الفصل 5: أول نموذج كامل: شرح سطر بسطر

> **قصة مفتاحية:** أول نموذج لك سيبدو ساذجًا: أربع طبقات، ومئة ألف عيّنة، وست دقائق تدريب. ثم ستفهم، سطرًا سطرًا، لماذا كل واحد من هذه السطور موجود. لأن النموذج الأول ليس غاية، بل **أداة تشخيص**: كل ما تعلّمته فيه ينطبق على كل ما يأتي بعده.

## أهداف الفصل
- [ ] تجهيز بيانات MNIST من الصفر إلى tensors جاهزة
- [ ] بناء نموذج تصنيف كامل في Functional
- [ ] شرح كل معامل في `compile` و`fit` و`evaluate` و`predict`
- [ ] التمييز بين logits والاحتمالات
- [ ] قراءة مخرجات `fit` وفهم `History`

## 5.1 المتطلّبات قبل أن نبدأ

لا حاجة لأي أداة خارج `numpy` و`keras`. سنبني كل شيء من الصفر:

```python
import numpy as np
import keras

keras.utils.set_random_seed(42)   # تكرار النتائج
```

> **ملاحظة:** `set_random_seed` يثبّت مولّد الأعداد العشوائية في Keras وNumPy وPython معًا. بدونه، كل تشغيل يعطي دقّة مختلفة قليلًا — وهو ما يجعل المقارنات بين تجارب مُضلِّلة.

## 5.2 جلب البيانات

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("x_train:", x_train.shape, x_train.dtype)   # (60000, 28, 28) uint8
print("y_train:", y_train.shape, y_train.dtype)     # (60000,) uint8
print("y_train[:10]:", y_train[:10])                # [5 0 1 1 ...]
```

### ماذا نرى هنا؟

| الملاحظة | الدلالة |
|---|---|
| الشكل `(60000, 28, 28)` | 60 ألف صورة رمادية 28×28 — **بلا بُعد القنوات** |
| النوع `uint8` | قيم من 0 إلى 255 — تحتاج تحويلًا |
| الأشكال بلا `None` | لا يوجد بُعد دفعة؛ سنضيفه عند الإدخال |

> **نصيحة:** البيانات في Keras تأتي منcante مجلد `~/.keras/datasets`، فيُحمَّل مرّة واحدة ويُخزَّن محليًا. في اتصال إنترنت محدود أو بيئة إنتاج، نزّلها مسبقًا وانسخ المجلّد.

### تقسيم بيانات التحقق

```python
# تقسيم عشوائي 80/20 من التدريب
idx = np.random.permutation(len(x_train))
split = int(0.8 * len(x_train))
x_tr, x_val = x_train[idx[:split]], x_train[idx[split:]]
y_tr, y_val = y_train[idx[:split]], y_train[idx[split:]]
```

### التحويل إلى Float

```python
x_tr = x_tr.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
```

**لماذا القسمة على 255؟** لأن قيم البكسل الأصلية في `[0, 255]`. التحويل إلى `[0, 1]` يضع كل الخصائص على المقياس نفسه، ويمنح التدرّجات نطاقًا معقولًا. القسمة على 255 تحافظ على هذه النسبة.

> **تحذير:** لا تنسَ القسمة. تدريب على قيم `uint8`Treat كمصفوفة بدون؟ يعمل، لكن التدرّجات تتضخّم ألف مرّة والنتائج أسوأ بكثير.

## 5.3 بناء النموذج

```python
inputs = keras.Input(shape=(28, 28), name="image")

# التسطيح: من (28, 28) إلى (784,)
x = keras.layers.Flatten(name="flatten")(inputs)

# الطبقة الكثيفة الأولى: مستخرج الميزات
x = keras.layers.Dense(128, activation="relu", name="dense_1")(x)

# الإسقاط: لا_connections عشوائية 20% من الوحدات
x = keras.layers.Dropout(0.2, name="dropout")(x)

# الطبقة الأخيرة: logits (بلا تنشيط)
outputs = keras.layers.Dense(10, name="logits")(x)

model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_mlp")
model.summary()
```

المخرجات المتوقّعة:

```
Model: mnist_mlp
┌────────────────────────────────────┬────────────────────────┬───────────┐
│ Layer (type)                       │ Output Shape           │ Param #   │
├────────────────────────────────────┼────────────────────────┼───────────┤
│ image (InputLayer)                 │ (None, 28, 28)         │ 0         │
├────────────────────────────────────┼────────────────────────┼───────────┤
│ flatten (Flatten)                  │ (None, 784)            │ 0         │
├────────────────────────────────────┼────────────────────────┼───────────┤
│ dense_1 (Dense)                    │ (None, 128)            │ 100,480   │
├────────────────────────────────────┼────────────────────────┼───────────┤
│ dropout (Dropout)                  │ (None, 128)            │ 0         │
├────────────────────────────────────┼────────────────────────┼───────────┤
│ logits (Dense)                     │ (None, 10)             │ 1,290     │
└────────────────────────────────────┴────────────────────────┴───────────┘
Total params: 101,770
```

### لماذا الطبقة الأخيرة بلا `softmax`؟

هذا قرارٌ مقصود وله ثلاثة أسباب:

1. **الاستقرار العددي**: حساب softmax ثم logarithm مباشرة قد يوصل `p` إلى الصفر، فيصبح `log(0)`. مع `from_logits=True` تتكفّل Keras بالتحويل الآمن.
2. **السرعة**: softmax واحدة داخل دالة الخسارة بدل softmax ثم خسارة.
3. **المرونة**: في الاستدلال يمكنك اختيار softmax أو لا، حسب ما يحتاجه المستهلِك.

> **نصيحة:** في الإنتاج، إذا كان المستهلك يحتاج احتمالات، طبّق softmax **عند الاستدلال** لا عند التدريب.

## 5.4 التجميع: `compile`

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
)
```

### شرح كل معامل

| المعامل | القيمة هنا | لماذا |
|---|---|---|
| `optimizer` | `Adam(1e-3)` |AdamAdaptivo معلّم تعلّم معقول |
| `loss` | `SparseCategoricalCrossentropy(from_logits=True)` | تسميات فردية + مخرجات logits |
| `metrics` | `SparseCategoricalAccuracy()` | قياس الأداء لا تحسينه |

### لماذا `Sparse`؟

تسميات MNIST أرقام: `[7, 2, 1, ...]`. هذا **تمثيل متفرّق**.shoppingالمقابل هو `Categorical` الذي يتوقّع متجهًا `[0,0,...,1,...,0]`.

||format|شكل التسمية|ملاحظة |
|---|---|---|
| `SparseCategoricalCrossentropy` | `(batch,)` أرقام | الأسرع، الافتراضي لMNIST |
| `CategoricalCrossentropy` | `(batch, 10)` one-hot | يحتاج `to_categorical` |

> **ملاحظة:** `metrics=["accuracy"]` (نصّي) ما زال يعمل في Keras 3، لكنه لا يتتبّع حالة `compile` على نحو مفصّل. استخدم كائنات `keras.metrics.*` الصريحة — فهي تُعيد الحالة الصحيحة عبر `evaluate` وتُصدَّر مع النموذج.

## 5.5 التدريب: `fit`

```python
history = model.fit(
    x_tr, y_tr,
    epochs=20,
    batch_size=64,
    validation_data=(x_val, y_val),
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ],
)
```

### شرح كل معامل

| المعامل | الأثر الدقيق |
|---|---|
| `epochs` | عدد المرّات الكاملة على بيانات التدريب |
| `batch_size` | عدد العيّنات في خطوة تحديث واحدة |
| `validation_data` | تُقيَّم بعد كل حقبة، ولا تُدرَّب عليها |
| `callbacks` | إجراءات تُنفَّذ أثناء التدريب |
| `shuffle` | خلط البيانات قبل كل حقبة (افتراضي `True`) |
| `verbose` | `0` صامت، `1` شريط تقدّم، `2` سطر لكل حقبة |
| `steps_per_epoch` | مطلوب فقط مع مولّدات لا لها طول معروف |

### ما الذي يحدث داخل `fit`؟

لكل حقبة:
1. خلط بيانات التدريب.
2. تقسيمها إلى دفعات بحجم `batch_size`.
3. لكل دفعة: تمرير أمامي ← حساب الخسارة ← تمرير عكسي ← تحديث الأوزان.
4. بعد الحقبة: تقييم على بيانات التحقق.

### قراءة ناتج `fit`

```python
print(history.history.keys())
# dict_keys(['loss', 'compile_metrics', 'val_loss', 'val_compile_metrics'])

print("أدنى خسارة تدريب :", min(history.history["loss"]))
print("أدنى خسارة تحقق :", min(history.history["val_loss"]))
```

في Keras 3، المقاييس تُجمَّع في مفتاح واحد باسم `compile_metrics`، وتُقسَّم داخليًا بحسب اسم المقياس. إن أردت مفاتيح منفصلة لكل مقياس، مرّر المقياس باسم صريح:

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)
```

### كم يستغرق؟

على معالج حديث: أقل من دقيقة لعشر حقبات على 48 ألف عيّنة. زمن التدريب **نادرًا** ما يكون عنق الزجاجة في النماذج المتوسطة.


## 5.6 التقييم والتنبّؤ

### `evaluate`: قياس على بيانات لم يرها النموذج

```python
results = model.evaluate(x_test, y_test, return_dict=True)
print(results)
# {'loss': 0.0352, 'compile_metrics': 0.9891}
```

| الدالة | الغرض | تدرّج؟ |
|---|---|---|
| `evaluate` | قياس الأداء على بيانات تقييم | لا |
| `predict` | إنتاج تنبّؤات | لا |

### `predict`: إنتاج المخرجات

```python
logits = model.predict(x_test[:5], verbose=0)
print("شكل المخرجات:", logits.shape)   # (5, 10)

probs = keras.ops.softmax(logits, axis=-1)
classes = keras.ops.argmax(probs, axis=-1)

for i in range(5):
    print(f"الصورة {i}: logits={np.round(logits[i], 2)}")
    print(f"          argmax={int(classes[i])} · الثقة={float(probs[i].max()):.4f}")
```

### الفرق الدقيق بين `evaluate` و`predict`

- `evaluate` يحسب **الخسارة والمقاييس** على دفعات، ويطبّع `Dropout` (لأنه يمرّ بـ `training=False`).
- `predict` يعيد **المخرجات الخام** (logits في حالتنا) بصيغة `numpy`.
- `predict` لا يقارن شيئًا بالتسميات الحقيقية.

> **تحذير:** `model.predict(x_test)` على 10 آلاف عيّنة تستهلك ذاكرة كبيرة لتخزين المخرجات. في الإنتاج، استخدم `model(x, training=False)` في حلقة، أو `predict` على دفعات.

## 5.7 النموذج الكامل في ملف واحد

```python
"""mnist_mlp.py — أول نموذج كامل، قابل للتشغيل من أعلى إلى أسفل."""
import numpy as np
import keras


def main():
    keras.utils.set_random_seed(42)

    # 1) البيانات
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0

    idx = np.random.permutation(len(x_train))
    cut = int(0.8 * len(x_train))
    x_tr, x_val = x_train[idx[:cut]], x_train[idx[cut:]]
    y_tr, y_val = y_train[idx[:cut]], y_train[idx[cut:]]
    x_tr = x_tr.astype("float32") / 255.0
    x_val = x_val.astype("float32") / 255.0

    # 2) النموذج
    inputs = keras.Input(shape=(28, 28), name="image")
    x = keras.layers.Flatten(name="flatten")(inputs)
    x = keras.layers.Dense(128, activation="relu", name="dense_1")(x)
    x = keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = keras.layers.Dense(10, name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_mlp")

    # 3) التجميع
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    # 4) التدريب
    history = model.fit(
        x_tr, y_tr,
        epochs=20, batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True)],
    )

    # 5) التقييم
    print("\n=== التقييم على مجموعة الاختبار ===")
    results = model.evaluate(x_test, y_test, return_dict=True)
    print("الخسارة :", round(float(results["loss"]), 4))
    print("الدقّة  :", round(float(results["accuracy"]), 4))

    # 6) تنبّؤ نموذجي
    logits = model.predict(x_test[:3], verbose=0)
    probs = keras.ops.softmax(logits, axis=-1)
    print("\n=== أمثلة على التنبّؤ ===")
    for i in range(3):
        print(f"الحقيقة={y_test[i]}  التنبّؤ={int(keras.ops.argmax(probs[i]))}  "
              f"الثقة={float(keras.ops.max(probs[i])):.3f}")

    # 7) الحفظ
    model.save("mnist_mlp.keras")
    print("\n✓ حُفظ النموذج في mnist_mlp.keras")


if __name__ == "__main__":
    main()
```

**الناتج المتوقّع** (تقريبي، يختلف قليلًا بحسب البذرة):

```
=== التقييم على مجموعة الاختبار ===
الخسارة : 0.0311
الدقّة  : 0.9904

=== أمثلة على التنبّؤ ===
الحقيقة=7  التنبّؤ=7  الثقة=0.998
الحقيقة=2  التنبّؤ=2  الثقة=0.999
الحقيقة=1  التنبّؤ=1  الثقة=0.997
```

## 5.8 لماذا MNIST لم تعد كافية؟

نموذج MLP بسيط يحقق 99% على MNIST. يبدو رائعًا — حتى تفهم السياق:

- MNIST **أبيض وأسود فقط** (28×28، رمادي).
- الكتابة **موضّعة مركزيًا** ولا يوجد تشويش.
- الفئات **مفصولة بصريًا** (الرقم 7 لا يشبه 2).
- لا يوجد الخلفية، ولا الإضاءة، ولا التشويه.

القصور ليس في النموذج، بل في المهمة. أي نظام رؤية إنتاجي اليوم (سيارات ذاتية القيادة، فحص طبي، تحقّق من الهوية) يختبر TN البعيدة: إضاءة متغيّرة، زوايا مختلفة، ضباب، خدوش، أجزام جزئية.

> **قاعدة:** حين تحصل على دقّة عالية جدًا على مجموعة معروفة، لا تفرح — اسأل: ما الذي في هذه المجموعة لا يشبه العالم الحقيقي؟

## 5.9 الأخطاء الشائعة

> **خطأ 1 — نسيان التحويل إلى float.** العرض: الخسارة تصبح `nan` أو التدريب لا يتقارب. الحل: `x.astype("float32") / 255.0`.

> **خطأ 2 — softmax مع `from_logits=True`.** العرض: الخسارة صغيرة جدًا وغير منطقية، والدقّة عشوائية. السبب: softmax مطبَّقة مرّتين. الحل: اختر أحدهما.

> **خطأ 3 — `CategoricalCrossentropy` مع تسميات فردية.** العرض: `ValueError: y_true and y_pred have different shapes`. الحل: `SparseCategoricalCrossentropy`.

> **خطأ 4 — `validation_split` مع بيانات مُرتّبة زمنيًا.** في MNIST غير ضار (الترتيب عشوائي)، لكنه كارثي في السلاسل الزمنية. الحل: قسّم يدويًا.

> **خطأ 5 — خلط `metrics` مع `loss`.** الـ loss يُحلَّل، والـ metric يُقاس. الدقّة لا يمكن أن تكون خسارة.

> **خطأ 6 — قراءة `predict` كاحتمالات.** الحل: طبّق softmax يدويًا عند الحاجة.

> **خطأ 7 — `accuracy` كمقياس نصّي.** استخدم `keras.metrics.SparseCategoricalAccuracy()`.

## 5.10 تمارين

1. **عدد المعاملات.** احسب يدويًا عدد معاملات النموذج أعلاه، ثم أكّدها بـ `model.count_params()`. (المتوقع: 100,480 + 1,290 = 101,770.)

2. **غيّر شيئًا واحدًا.** بدّل `Dense(128)` بـ `Dense(32)`، دُرّب 10 حقبات، وقارن زمن الحقبة ودقّة التحقق. (المتوقع: تدريب أسرع، ودقّة أدنى قليلًا.)

3. **أزل `Dropout`.** قِس الفارق في دقّة التحقق. (المتوقع: فرق صغير على MNIST لأن المهمة سهلة؛ الفارق يظهر على بيانات أصعب.)

4. **أضف `BatchNormalization`.** قِس أثره في سرعة التقارب. (المتوقع: تقارب أسرع في الحقبات الأولى.)

5. **غيّر الخسارة.** استبدل `SparseCategoricalCrossentropy` بـ `CategoricalCrossentropy` مع `keras.utils.to_categorical(y, 10)`. (المتوقع: نفس النتائج تقريبًا، وبطء طفيف في التدريب.)

6. **كسر السكربت ثلاث ways.** (أ) `loss="sparse_categorical_crossentropy"` مع softmax في الإخراج؛ (ب) `x_tr` بلا قسمة على 255؛ (ج) `metrics=["categorical_accuracy"]` مع تسميات فردية. اشرح عرض كل خطأ وأصلحه. (المتوقع: (أ) `nan` أو دقّة عشوائية، (ب) تقارب بطيء أو `nan`، (ج) خطأ شكل أو دقّة صفرية.)

7. **طبقة softmax يدويًا.** احسب softmax على logits نموذجك وتحقّق أن المجموع = 1. (المتوقع: `keras.ops.softmax` مع `axis=-1` يعطي صفوفًا مجموعها 1.)

8. **صورة واحدة.** احصل على تنبّؤ النموذج لصورة واحدة: كيف تُدخلها؟ (المتوقع: `x[None, ...]` لإضافة بُعد الدفعة، أو `model(x[np.newaxis, ...])`.)

9. **خطأ في الاستدلال.** احسب `model.predict(x_test[:10])` ثم `model(x_test[:10], training=False)`. قارن القيمتين. (المتوقع: متطابقتان؛ لكن `predict` أخفّ ذاكرةً لأنه لا يبني سجلات التدريب.)

10. **هل تكفي MNIST؟** اقترح ثلاث مهام رؤية أصعب واذكر ما الذي تختبرهMNIST ولا تختبره. (المتوقع: مثل recognition في مشاهد طبيعية، كشف العيوب الصناعية، تصنيف الأشعة — بإضاءة وت backgrounds متغيّرة.)

## 5.11 ملخص

- حمّل البيانات، اقسّمها **أنت**، ثم حوّلها إلى `float32` مقسومة على 255.
- ابنِ بـ Functional، واجعل الطبقة الأخيرة **بلا تنشيط** مع `from_logits=True`.
- `compile` يحدّد كيف يُحلَّل، و`fit` ينفّذ، و`evaluate` يقيس، و`predict` ينتج.
- `history.history` يخزّن الخسارة والمقاييس لكل حقبة.
- `Dropout` معطّل أثناء `evaluate` و`predict` تلقائيًا.
- دقّة 99% على MNIST تعني أن **المهمة سهلة**، لا أنك ممتاز.
