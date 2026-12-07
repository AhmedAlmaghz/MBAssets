# ملحق B — مرجع Keras 3 السريع

> ورقة مرجعية للاستخدام اليومي: كل ما تحتاجه في صفحة واحدة. الأسماء مستخرَجة من تثبيت Keras 3.15.1 الفعلي.

## 1. دورة حياة النموذج

```python
import keras

model = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy()],
)

history = model.fit(x_train, y_train, epochs=20, batch_size=64,
                    validation_data=(x_val, y_val),
                    callbacks=[keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=3, restore_best_weights=True)])

results = model.evaluate(x_test, y_test, return_dict=True)
probs = model.predict(x_test, verbose=0)
model.save("model.keras")
loaded = keras.saving.load_model("model.keras")
```

| المهمة | الأمر |
|---|---|
| تعريف | `keras.Model(inputs=..., outputs=...)` |
| تجميع | `model.compile(optimizer, loss, metrics)` |
| تدريب | `model.fit(x, y, epochs, batch_size, validation_data, callbacks)` |
| تقييم | `model.evaluate(x, y, return_dict=True)` |
| تنبّؤ | `model.predict(x)` |
| حفظ | `model.save("m.keras")` |
| تحميل | `keras.saving.load_model("m.keras")` |
| ملخّص | `model.summary()` |
| تصدير | `model.export("m.tflite")` |

## 2. الطبقات الأكثر استخدامًا

| الطبقة | الغرض | مثال |
|---|---|---|
| `keras.layers.Input(shape=...)` | تصريح شكل المُدخل | `Input((28, 28))` |
| `keras.layers.Dense(units, activation=...)` | طبقة كثيفة | `Dense(128, activation="relu")` |
| `keras.layers.Flatten()` | تسطيح الأبعاد | `Flatten()` |
| `keras.layers.Reshape(target_shape)` | إعادة تشكيل | `Reshape((7, 7, 4))` |
| `keras.layers.Dropout(rate)` | إسقاط | `Dropout(0.3)` |
| `keras.layers.SpatialDropout2D(rate)` | إسقاط مكاني | `SpatialDropout2D(0.2)` |
| `keras.layers.BatchNormalization()` | تطبيع دفعة | `BatchNormalization()` |
| `keras.layers.LayerNormalization()` | تطبيع طبقة | `LayerNormalization()` |
| `keras.layers.Dropout` | إسقاط | `Dropout(0.3)` |
| `keras.layers.Conv2D(filters, kernel_size, ...)` | التفاف ثنائي | `Conv2D(32, 3, padding="same")` |
| `keras.layers.MaxPooling2D()` | تجميع أقصى | `MaxPooling2D(2)` |
| `keras.layers.GlobalAveragePooling2D()` | تجميع عام | `GlobalAveragePooling2D()` |
| `keras.layers.Embedding(input_dim, output_dim)` | تضمين | `Embedding(10000, 128)` |
| `keras.layers.LSTM(units, return_sequences)` | ذاكرة طويلة | `LSTM(64, return_sequences=True)` |
| `keras.layers.GRU(units)` | ذاكرة بوابات | `GRU(64)` |
| `keras.layers.Bidirectional(layer)` | ثنائي الاتجاه | `Bidirectional(LSTM(64))` |
| `keras.layers.MultiHeadAttention(num_heads, key_dim)` | انتباه | `MultiHeadAttention(4, 64)` |
| `keras.layers.Concatenate()` | دمج | `Concatenate()()` |
| `keras.layers.Add()` | جمع | `Add()` |
| `keras.layers.TextVectorization(...)` | معالجة نص | `TextVectorization(max_tokens=10_000)` |
| `keras.layers.StringLookup()` | بحث نصي | `StringLookup()` |
| `keras.layers.Normalization()` | تطبيع | `Normalization()` |
| `keras.layers.Rescaling(scale)` | تحجيم | `Rescaling(1/255)` |
| `keras.layers.RandomFlip()` | قلب عشوائي | `RandomFlip("horizontal")` |
| `keras.layers.RandomZoom()` | تكبير عشوائي | `RandomZoom(0.2)` |
| `keras.layers.MixUp(...)` | تعزيز مركّب | `MixUp(alpha=0.2)` |
| `keras.layers.RandAugment(...)` | تعزيز عشوائي | `RandAugment(num_layers=2, magnitude=10)` |
| `keras.layers.Masking()` | قناع | `Masking()` |

## 3. دوال الخسارة

| الخسارة | الاستخدام | ملاحظة |
|---|---|---|
| `MeanSquaredError()` | انحدار | يعاقب الأخطاء الكبيرة بشدّة |
| `MeanAbsoluteError()` | انحدار | أكثر متانة مع القيم الشاذّة |
| `MeanAbsolutePercentageError()` | انحدار نسبي | نسبة مئوية |
| `Huber(delta=1.0)` | انحدار | وسط MSE/MAE |
| `LogCosh()` | انحدار | بديل Huber ناعم |
| `BinaryCrossentropy(from_logits=...)` | ثنائي | `from_logits=True` مع مخرجات خام |
| `CategoricalCrossentropy(from_logits=...)` | متعدّد (one-hot) | استخدم softmax |
| `SparseCategoricalCrossentropy(from_logits=...)` | متعدّد (أرقام) | الأسرع |
| `Hinge()` / `SquaredHinge()` | SVM | |
| `KLDivergence()` | تقارب | |

> **قاعدة:** إن كان مخرج النموذج يمرّ عبر `softmax`، اضبط `from_logits=False`. إن كانت المخرجات خام (بلا تنشيط)، اضبط `from_logits=True` — وهي الأدقّ.

## 4. المقاييس

| المقياس | الغرض |
|---|---|
| `MeanSquaredError()` | انحدار |
| `MeanAbsoluteError()` | انحدار |
| `RootMeanSquaredError()` | انحدار (بنفس وحدة الهدف) |
| `BinaryAccuracy()` | ثنائي |
| `CategoricalAccuracy()` | متعدّد (one-hot) |
| `SparseCategoricalAccuracy()` | متعدّد (أرقام) |
| `TopKCategoricalAccuracy(k=5)` | متعدّد |
| `Precision()` | الدقّة |
| `Recall()` | الاستدعاء |
| `F1Score(average="macro")` | F1 |
| `AUC(from_logits=...)` | جودة الترتيب |
| `FalsePositives()` / `FalseNegatives()` | تحليل الأخطاء |

## 5. المُحسّنات وجداول التعلّم

```python
keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0, weight_decay=1e-4)
keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)
keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
keras.optimizers.RMSprop(learning_rate=1e-3, rho=0.9)
keras.optimizers.MultiOptimizer(
    optimizer_map={"encoder": enc_opt, "decoder": dec_opt})   # جديد في 3.15
```

```python
from keras.optimizers.schedules import (
    ExponentialDecay, PolynomialDecay, CosineDecay,
    PiecewiseConstantDecay, InverseTimeDecay,
)

schedule = ExponentialDecay(
    initial_learning_rate=1e-3,
    decay_steps=10000,
    decay_rate=0.9,
)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=schedule),
    loss="categorical_crossentropy", metrics=["accuracy"])
```

> **تنبيه:** الجداول تحتسب الخطوات بـ**خطوات المُحسّن** لا الحقبات. مع 1000 عيّنة و`batch_size=32` و10 حقبات تكون الخطوات 320، لا 10.

## 6. الاستدعاءات

| الاستدعاء | الغرض |
|---|---|
| `EarlyStopping(monitor, patience, restore_best_weights=True)` | إيقاف مبكر |
| `ModelCheckpoint(filepath, save_best_only=True)` | حفظ الأفضل |
| `ReduceLROnPlateau(factor=0.5, patience=3)` | خفض LR عند الركود |
| `TensorBoard(log_dir="logs")` | المراقبة (يتطلّب TensorFlow) |
| `CSVLogger(filename)` | سجل CSV |
| `LambdaCallback(on_epoch_end=...)` | إجراءات مخصّصة |
| `LearningRateScheduler(schedule)` | جدول LR مخصّص |
| `TerminateOnNaN()` | إيقاف عند NaN |
| `BackupAndRestore(backup_dir)` | استئناف بعد الانهيار |

## 7. الطبقات المخصّصة

```python
class MyLayer(keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.w = self.add_weight(
            shape=(units,), initializer="zeros", trainable=True, name="w"
        )

    def call(self, inputs):
        return inputs * self.w

    def get_config(self):
        return {"units": self.units}
```

## 8. أخطاء شائعة في الاستدعاء

| الخطأ | الصحيح |
|---|---|
| `from tensorflow import keras` | `import keras` |
| `model.save("m.h5")` | `model.save("m.keras")` |
| `model.save("saved_model")` | `model.export("saved_model")` |
| `loss="mse"` مع `from_logits=True` | اختر خسارة تدعم logits |
| `metrics=["accuracy"]` | `metrics=[keras.metrics.SparseCategoricalAccuracy()]` |
| `model.fit(x, y, validation_split=0.2, shuffle=True)` | قسّم يدويًا لتجنّب التسرّب |
| `Dense(10, activation="softmax")` + `from_logits=True` | اختر أحدهما |
| `Dropout` بعد كل `Conv2D` | `SpatialDropout2D` |
| `model.fit` على `tf.data` مع `shuffle=True` في السلاسل الزمنية | `shuffle=False` |

## 9. مراجع سريعة داخل بايثون

```python
keras.__version__          # إصدار Keras
keras.backend.backend()    # الواجهة الخلفية الحالية
keras.config.set_backend("jax")
keras.utils.set_random_seed(42)
model.count_params()
model.layers[i].get_config()
keras.saving.load_model("m.keras", compile=False)
```

## 10. جدول تحويل سريع

| أريد… | الحل |
|---|---|
| مخرجات احتمالية | `Dense(n, activation="softmax")` + `CategoricalCrossentropy(from_logits=False)` |
| مخرجات احتمالية مستقرة عدديًا | `Dense(n)` بلا تنشيط + `from_logits=True` |
| تسلسل ثابت الطول | `Masking()` + `padding="post"` |
| تحجيم الصور | `Rescaling(1/255)` داخل النموذج |
| تطبيع الخصائص (features) | `Normalization()` مع `adapt()` |
| استدعاء دالة مخصّصة | طبقة ترث من `keras.layers.Layer` (آمنة في `safe_mode`) |
| دمج مدخلين | `keras.layers.Concatenate()` |
| إيقاف مبكر | `EarlyStopping(..., restore_best_weights=True)` |
| حفظ أفضل نموذج | `ModelCheckpoint("best.keras", save_best_only=True)` |
| تصدير للهاتف | `model.export("m.tflite")` |
| تصدير متعدد المحرّكات | `tf2onnx` → `m.onnx` (راجع الفصل 37) |
| دقّة مختلطة | `keras.mixed_precision.set_global_policy("mixed_float16")` |
| تجميع XLA | `model.compile(..., jit_compile=True)` |
| توزيع متعدد الأجهزة | `keras.distribution.DeviceMesh` (راجع الفصل 36) |
| انتباه متعدد الرؤوس | `keras.layers.MultiHeadAttention(num_heads, key_dim)` |
| انتباه سببيّ (توليد) | `MultiHeadAttention(..., use_causal_mask=True)` |
| ترميز موضعيّ | `keras.layers.Embedding(seq_len, d_model)` |
| تضمين نصّ | `TextVectorization` + `Embedding` (راجع الفصل 27) |
| نوافذ زمنيّة | `keras.utils.timeseries_dataset_from_array` |
| معايرة خسارة متوازنة | `CategoricalFocalCrossentropy(gamma=2)` |
| تدرّج يدويّ | `keras.GradientTape` (راجع الفصل 34) |
| طبقة قابلة للقناع | `self.supports_masking = True` + `call(inputs, mask=None)` |
