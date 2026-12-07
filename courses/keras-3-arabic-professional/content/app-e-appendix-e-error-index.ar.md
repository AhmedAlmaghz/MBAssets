# ملحق E — فهرس الأخطاء الشائعة

> مرتّب حسب **الأعراض** لا حسب الأسماء: ابدأ من ما تراه على الشاشة، لا من ما تظنّ أنه السبب. كل صف: العرض ← السبب ← الحل.

## 1. أخطاء الاستيراد والبيئة

| العرض | السبب | الحل |
|---|---|---|
| `ModuleNotFoundError: No module named 'tensorflow'` | `KERAS_BACKEND=tensorflow` ولم تُثبّت TF | `pip install "keras[tensorflow]"` أو بدّل الواجهة |
| `No module named 'optree'` | تبعية ناقصة في Keras 3 | `pip install optree` |
| `ImportError: cannot import name 'keras'` من tensorflow | محاولة `from tensorflow import keras` | استخدم `import keras` |
| `keras.backend.backend()` يعطي محرّكًا لا تريده | متغيّر بيئة قديم | `setx KERAS_BACKEND jax` أو `keras.config.set_backend("jax")` |
| النموذج يعمل في دفتر لكن يفشل في سكربت | أسبقية الاستيراد | استورد `keras` أولًا في الملف |

## 2. أخطاء الشكل (Shape)

| العرض | السبب | الحل |
|---|---|---|
| `operands could not be broadcast together` | تعارض أبعاد | اطبع `x.shape` قبل الطبقة |
| `expected axis -1 of input with shape ... to have dimension 784` | `Flatten` على مُدخل مسطّح أصلًا | احذف `Flatten` أو عدّل `input_shape` |
| `Input 0 of layer is incompatible with output` | شكل `Input` لا يطابق البيانات | اجعل `Input` بلا `batch_size` implied |
| `(None, 28, 28)` و`(None, 784)` معًا | خلط تنسيق `channels_last` و`channels_first` | ثبّت `data_format="channels_last"` |
| `KeyError: 'conv1'` | لا توجد طبقة بهذا الاسم | `model.layers` لعرض الأسماء الحقيقية |

## 3. أخطاء التدريب

| العرض | السبب | الحل |
|---|---|---|
| الخسارة `nan` من أول حقبة | `log(0)` أو `softmax` بلا `from_logits` | `from_logits=True` |
| الخسارة `nan` بعد حقبة | انفجار تدرّجات | `clipnorm=1.0` أو خفّض `lr` |
| الخسارة لا تتحسّن | `lr` كبير/صغير، أو شبكة بلا تنشيط | جرّب `lr=1e-3` ثم `1e-4` |
| الدقّة 50% بالضبط في تصنيف ثنائي | النموذج يتوقّع فئة واحدة | افحص توازن الأصناف |
| `OverwriteError: Can't save the model` | الملف موجود | `overwrite=True` أو احذف الملف |
| التدريب يتوقف مبكرًا بلا سبب | `EarlyStopping` بـ `patience=0` | اضبط `patience=3` أو أكثر |
| `AttributeError: 'NoneType' object has no attribute 'shape'` | طبقة لم تُبنَ بعد | مرّر `input_shape` أو `Input` |

## 4. أخطاء التقييم والتنبّؤ

| العرض | السبب | الحل |
|---|---|---|
| `predict` يعطي logits لا احتمالات | نموذج بلا `softmax` | `keras.ops.softmax(logits)` |
| الدقّة في `evaluate` لا تطابق يدويًا | `accuracy` على one-hot مقابل sparse | وحّد صيغة التسميات |
| نتائج عشوائية بين التشغيلات | لا بذرة عشوائية | `keras.utils.set_random_seed(42)` |
| `predict` يعطي شكل `(N, 10)` مع تصنيف ثنائي | عدد المخرجات خاطئ | استخدم `Dense(1, activation="sigmoid")` |

## 5. أخطاء التوفّر والذاكرة

| العرض | السبب | الحل |
|---|---|---|
| `ResourceExhaustedError: OOM` | دفعة أو نموذج كبير | قلّل `batch_size`، استخدم `mixed_float16` |
| `CUDA out of memory` أثناء `fit` | تسريب ذاكرة من `predict` | استدعِ `keras.backend.clear_session()` |
| بطء شديد رغم وجود GPU | البيانات على المعالج | انقل `x` و`y` إلى الذاكرة (`device` أو `.numpy()` بمصفوفات) |
| انقطاع العملية بلا رسالة | نفاد ذاكرة المضيف | راقب استهلاك RAM للبيانات |

## 6. أخطاء الحفظ والتصدير

| العرض | السبب | الحل |
|---|---|---|
| `ValueError: Invalid filepath extension` | امتداد غير مدعوم | استخدم `.keras` |
| `OSError: Unable to open file` | مسار غير موجود | أنشئ المجلد |
| الملف المحفوظ لا يُحمَّل | `custom_objects` ناقص | `keras.saving.load_model("m.keras", custom_objects={...})` |
| `NotImplementedError: TensorFlow is required for export` | التصدير يحتاج TF | ثبّت `tensorflow` أو صدّر `.onnx`/`.torch` |
| نموذج محفوظ بصيغة `.h5` لا يحمل المعالجة المسبقة | `.h5` لا يحفظ الطبقات غير Weighs | استخدم `.keras` |

## 7. أخطاء الدقة والمعالجة

| العرض | السبب | الحل |
|---|---|---|
| دقّة.train عالية جدًا وval منخفضة | فرط تخصيص | Dropout + augmentation + بيانات أكثر |
| الدقّة لا تتجاوز 60% في تصنيف صور |معالجة مسبقة ناقصة | `Rescaling(1/255)` + تطبيع |
|-train عالية وval متساوية |-invariant | تحقق من الـ batch norm والتهيئة |
|التسميات تختلف في الشكل | خلط `one-hot` و`sparse` | اختر خسارة تطابق التسمية |
| النصوص لا تُرمَّز | `TextVectorization` بلا `adapt()` | نادِ `adapt()` أولًا |

## 8. أخطاء السلاسل الزمنية

| العرض | السبب | الحل |
|---|---|---|
| دقّة ممتازة على val وغيبوبة على test | تسرّب زمني | `shuffle=False` + تقسيم زمني |
| تنبّؤات ثابتة | الشبكة تعلّمت المتوسط | أضف features إضافية، تحقّق من النافذة |
| RMSE كبير على سلاسل متوسّطة | عدم التطبيع | `StandardScaler` على التدريب فقط |

## 9. أخطاء شائعة في Keras 3 تحديدًا

| العرض | السبب | الحل |
|---|---|---|
| `from tensorflow import keras` يفشل | Keras 3 مستقل | `import keras` |
| `model.save("saved_model")` يفشل | Keras 3 لا يحفظ SavedModel | `model.export("saved_model")` |
| `set_model` غير موجود | تغيير في دورة الـ callbacks | استخدم `self.model` مباشرة |
| `set_params` غير موجود | تغيير في دورة الـ callbacks | لا حاجة إليه |
| `ImageDataGenerator` محذوف | حُلّ من Keras 3 | استخدم `keras.layers.RandomFlip` و`keras.layers.RandomRotation` |
| `keras.preprocessing.text` غير موجود | حُلّ من Keras 3 | `keras.layers.TextVectorization` |

## 10. أخطاء «الأداء الرهيب»

| العرض | السبب | الحل |
|---|---|---|
| التدريب بطيء والـ GPU خامل | خط أنابيب البيانات هو عنق الزجاجة | `prefetch` + `map` متوازٍ + `cache` |
| كل حقبة تستغرق ثوانٍ | `batch_size` صغير جدًا | ارفعه إلى 64–256 |
| أول حقبة بطيئة جدًا | تهيئة/تجميع | طبيعي في Keras 3 |
| ذاكرة المعالج ممتلئة | بيانات محمّلة كلها | `tf.data.Dataset` مع `cache` |
| التعلّم غير مستقر | `lr` كبير | `ReduceLROnPlateau` أو `CosineDecay` |

## 11. فحص سريع

قبل أن تبحث طويلًا، شغّل هذا:

```python
import numpy as np
import keras

print("keras:", keras.__version__)
print("backend:", keras.backend.backend())

x = np.random.rand(8, 4).astype("float32")
y = np.random.randint(0, 2, size=8)

model = keras.Sequential([
    keras.layers.Input((4,)),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(2),
])
model.compile(optimizer="adam",
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=[keras.metrics.SparseCategoricalAccuracy()])
model.fit(x, y, epochs=1, verbose=0)
print("shape:", model.predict(x, verbose=0).shape)
print("params:", model.count_params())
print("OK ✓")
```

إن نجح هذا، فالمشكلة في بياناتك أو بنية نموذجك — لا في البيئة.
