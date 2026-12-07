# الملحق D: مرجع TensorFlow/Keras السريع

## التنسورات والتدرج

```python
import tensorflow as tf

x = tf.constant([[1., 2.], [3., 4.]])
v = tf.Variable(2.)
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(x * v)
grad = tape.gradient(loss, v)
```

- `tf.shape(x)` شكل ديناميكي؛ `x.shape` شكل معروف أثناء البناء.
- `tf.reshape`, `tf.transpose`, `tf.concat`, `tf.stack` لتحويل الأبعاد.
- `tf.data.AUTOTUNE` يختار توازيًا تلقائيًا لعمليات خط البيانات.
- `@tf.function` يحول دالة إلى رسم عند أول استدعاء متوافق.

## نموذج Keras

```python
import keras
from keras import layers

model = keras.Sequential([
    layers.Input((20,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
```

| المهمة | واجهة شائعة |
|---|---|
| تدريب | `model.fit(x, y, validation_data=...)` |
| تقييم | `model.evaluate(x_test, y_test)` |
| توقع | `model.predict(x_new)` |
| حفظ/تحميل | `model.save("m.keras")`, `keras.models.load_model(...)` |
| تصدير استدلال | `model.export("saved_model")` |
| إيقاف مبكر | `keras.callbacks.EarlyStopping(...)` |
| ضبط البذرة | `keras.utils.set_random_seed(42)` |

## خسائر ومقاييس

- تصنيف ثنائي بمخرج sigmoid: `BinaryCrossentropy`.
- تصنيف ثنائي بـ logits: `BinaryCrossentropy(from_logits=True)`.
- متعدد الفئات بأعداد فئات صحيحة: `SparseCategoricalCrossentropy`.
- انحدار: `MeanSquaredError` أو `MeanAbsoluteError`.
- عدم التوازن: افحص `Precision`, `Recall`, `AUC` ومقاييس كل شريحة.

## خطوط البيانات والنشر

`from_tensor_slices → shuffle → map → batch → prefetch` نمط شائع للتدريب، ويتغير ترتيبه بحسب المصدر والمعالجة. لا تستخدم الخلط على مجموعة اختبار زمنية. استخدم TFLite Converter لإنشاء نموذج LiteRT، ثم افحص المخرجات على بيانات تحقق بعد التحويل.

## تذكير
- سجّل نسخة البيانات والمعالجة مع النموذج.
- افصل التدريب والتحقق والاختبار قبل ضبط الإعدادات.
- لا تخلط `.keras` مع SavedModel.
- تحقق من توافق إصدارات TensorFlow وPython والمسرع.
