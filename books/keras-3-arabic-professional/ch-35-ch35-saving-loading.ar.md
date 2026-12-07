# الفصل 35: الحفظ والتحميل

> **قصة مفتاحية:** باحث درّب نموذجًا لمدّة يومين على GPU، وحين انقطع الكهرباء فقد كلّ شيء — لأنّه لم يُحفظ أيّ شيء على القرص. الحفظ ليس إجراءً اختياريًّا: هو ما يحوّل التجربة من «عمل على جهازي» إلى «أثاث يمكن إعادة استخدامه ونشره». هذا الفصل يشرح صيغ الحفظ، ومتى تُستخدم كلًّا منها، وكيف تُحمَّل الطبقات المخصّصة، وكيف تُستأنف التدريب من نقطة حفظ.

## أهداف الفصل
- [ ] تُميّز بين صيغ الحفظ الأربع في Keras 3
- [ ] تبني `ModelCheckpoint` لتوفير النموذج أثناء التدريب
- [ ] تُحمّل نموذجًا فيه طبقات مخصّصة
- [ ] تُستأنف التدريب من نقطة حفظ
- [ ] تُميّز الحفظ الكامل عن الحفظ بلا حالة المحسّن
- [ ] تعرف مخاطر الحفظ ومتى يُفشل

## 35.1 صيغ الحفظ الأربع


Keras 3 تُقدّم أربع طرق للحفظ، لكلّ واحدة استخدام مختلف:

| الصيغة | الأمر | ماذا تحتوي | الاستخدام |
|---|---|---|---|
| `.keras` | `model.save()` | أوزان + إعدادات + حالة المحسّن | الافتراضيّ، الخيار الآمن |
| `.weights.h5` | `model.save_weights()` | الأوزان فقط | استئناف التدريب، تبادل |
| `SavedModel` | `model.export(format="tf_saved_model")` | رسم بيانيّ قابل للتنفيذ | خادم TF Serving |
| `.tflite` | `model.export("m.tflite")` | نسخة مضغوطة | جوال، مدمج |

> **قاعدة جوهرية:** `.keras` هو الصيغة الافتراضيّة في Keras 3. إن لم تكن متأكّدًا، استخدمها.

## 35.2 الحفظ الكامل

الحفظ الكامل يعني حفظ **كلّ شيء** — الأوزان، والبنية، وحالة المحسّن (مثل عدّاد الخطوات في Adam):

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بناء نموذج بسيط
model = keras.Sequential([
    keras.Input(shape=(16,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

# ─── 2. تدريب سريع
x = np.random.rand(200, 16).astype("float32")
y = np.random.rand(200, 1).astype("float32")
model.fit(x, y, epochs=3, verbose=0)

# ─── 3. حفظ كامل
model.save("model_full.keras")

# ─── 4. تحميل
loaded = keras.saving.load_model("model_full.keras")
# النتيجة المتوقعة: نموذج مُحمَّل، جاهز للاستدلال أو الاستئناف.
```

## 35.3 الحفظ بلا حالة المحسّن

الحفظ بلا حالة المحسّن (weights only) يُحفظ الأوزان فقط. الفرق: عند التحميل، حالة المحسّن (مثل عزم Adam) مفقودة.

```python
# حفظ الأوزان فقط
model.save_weights("model.weights.h5")

# إنشاء نموذج بنفس البنية ثم تحميل الأوزان
new_model = keras.Sequential([
    keras.Input(shape=(16,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1),
])
new_model.load_weights("model.weights.h5")
# النتيجة المتوقعة: الأوزان مُحمَّلة، وحالة المحسّن مفقودة.
```

> **قاعدة:** `.keras` يحفظ حالة المحسّن؛ `.weights.h5` لا يحفظها. إن كنت تريد الاستئناف، استخدم `.keras`.

## 35.4 نقطة الحفظ (ModelCheckpoint)

`ModelCheckpoint` تُحفظ النموذج أثناء التدريب — على كلّ دورة، أو عند تحسّن المقياس المُراقَب:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

model = keras.Sequential([
    keras.Input(shape=(16,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")

# نقطة حفظ عند تحسّن خسارة التحقّق
checkpoint = keras.callbacks.ModelCheckpoint(
    filepath="best_model.keras",        # المسار
    monitor="val_loss",                 # المقياس المُراقَب
    save_best_only=True,                # حفظ الأفضل فقط
    verbose=1,
)

x = np.random.rand(200, 16).astype("float32")
y = np.random.rand(200, 1).astype("float32")
model.fit(x, y, epochs=5, batch_size=32,
          validation_split=0.2, callbacks=[checkpoint], verbose=0)
# النتيجة المتوقعة: ملفّ best_model.keras فيه الأفضل.
```

> **ملاحظة:** `save_best_only=True` يُحفظ فقط عند تحسّن المقياس — وهذا يمنع الكتابة في كلّ دورة.

## 35.5 قاعدة المسار والصيغة

Keras 3 تفرض قاعدة صارمة: **الامتداد يحدّد الصيغة.**

- `.keras` → حفظ كامل.
- `.weights.h5` → أوزان فقط.

إذا مرّرت `save_weights_only=True` ومسارًا ينتهي بـ `.keras`، يرفع Keras `ValueError`.

## 35.6 الطبقات المخصّصة في الحفظ

الطبقات المخصّصة تُحمَّل عبر `custom_objects`:

```python
import keras

class MyDense(keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, inputs):
        return inputs @ self.w

    def get_config(self):
        return {**super().get_config(), "units": self.units}

# الحفظ
m = keras.Sequential([keras.Input(shape=(8,)), MyDense(4)])
m.save("custom_model.keras")

# التحميل
m_loaded = keras.saving.load_model("custom_model.keras",
                                   custom_objects={"MyDense": MyDense})
# النتيجة المتوقعة: الطبقة المخصّصة مُحمَّلة بنجاح.
```

## 35.7 استئناف التدريب

الاستئناف يعني: تحميل النموذج، وربط `ModelCheckpoint`، ومتابعة التدريب:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# نموذج مدَّبَب مُسبقًا (محاكاة)
model = keras.Sequential([
    keras.Input(shape=(16,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")
x = np.random.rand(200, 16).astype("float32")
y = np.random.rand(200, 1).astype("float32")
model.fit(x, y, epochs=2, verbose=0)

# حفظ
model.save("checkpoint.keras")

# استئناف
resumed = keras.saving.load_model("checkpoint.keras")
resumed.fit(x, y, epochs=2, verbose=0)   # متابعة
# النتيجة المتوقعة: خسارة تنخفض أكثر مقارنة بالنموذج المُحمَّل.
```

> **ملاحظة:** الاستئناف يعمل جيّدًا إن كان `optimizer` حالةً قابلةً للحفظ — وهذا صحيح في `.keras`.

## 35.8 مخاطر الحفظ

| المخاطر | السبب | الحلّ |
|---|---|---|
| نموذج لا يُحفظ | مسار بامتداد خاطئ | استخدم `.keras` |
| نموذج مُحمَّل يُعطي نتائج مختلفة | طبقة مخصّصة بلا `custom_objects` | مرّر `custom_objects` |
| حفظ كلّ دورة يستهلك مساحة | بلا `save_best_only` | فعّلها، أو استخدم عدّة ملفّات |
| الطبقة المخصّصة بلا `get_config` | إسقاط الإعدادات | أضِفها |

## 35.9 مثال محلول: حفظ واستئناف نموذج تجزئة

**المهمة:** تدريب نموذج تجزئة U-Net على 5000 صورة، والتدريب يحتاج 30 دورة.

**الخطوة 1 — نقطة حفظ.** `ModelCheckpoint` بحفظ الأفضل فقط.

**الخطوة 2 — انقطاع.** بعد الدورة 12، انقطع التدريب.

**الخطوة 3 — استئناف.** تحميل `best_model.keras` ومتابعة التدريب. الخسارة تستمرّ في الانخفاض — لا يبدأ من صفر.

**الخطوة 4 — الحفظ النهائي.** بعد الدورة 30، حفظ النموذج النهائيّ في `final.keras`.

**الخطوة 5 — القرار.** `.keras` هو الصيغة الصحيحة — تحتوي كلّ شيء وتُستأنف مباشرةً.

## 35.10 وضع الأمان (Safe Mode)

عند التحميل، Keras 3 يُفعّل **وضع الأمان** افتراضيًّا: لا يُنفّذ أيّ كود مضمّن في الملفّ. هذا يحميك من ملفّ `.keras` مُزوَّر:

```python
import keras

# التحميل الآمن (الافتراضيّ)
m = keras.saving.load_model("model_full.keras", safe_mode=True)

# إن كان الملفّ يُنشيئ كائنات مخصّصة (مثل Lambda)، يجب تعطيل الوضع:
# m = keras.saving.load_model("m.keras", safe_mode=False)
# النتيجة المتوقعة: التحميل الآمن ينجح بلا تنفيذ أيّ كود.
```

> **تحذير:** `safe_mode=False` يُنفّذ أيّ كود في الملفّ — لا تستخدمه إلّا مع ملفّات وثيقة المصدر. طبقة `Lambda` مثال على ما يُرفض في الوضع الآمن.

**لماذا يُرفض `Lambda`؟** لأنّها تُخزّن الشيفرة المصدريّة للدالّة في الملفّ، وتُنفّذها عند التحميل. الطبقة المخصّصة (مع `get_config`) هي البديل الآمن:

```python
import keras

class DoubleLayer(keras.layers.Layer):
    """طبقة تُضاعف المُدخل — بديل آمن عن Lambda(lambda x: x * 2)."""

    def call(self, inputs):
        return inputs * 2.0

    def get_config(self):
        return super().get_config()

m = keras.Sequential([keras.Input(shape=(8,)), DoubleLayer()])
m.save("safe.keras")
m2 = keras.saving.load_model("safe.keras",
                             custom_objects={"DoubleLayer": DoubleLayer})
# النتيجة المتوقعة: الطبقة تُحمَّل في الوضع الآمن — لأنّها لا تُنفّذ كودًا مضمّنًا.
```

## 35.11 تنظيم نقاط الحفظ

في تدريب طويل، تنظيم نقاط الحفظ يوفّر مساحة ويسهّل الاستئناف:

| النمط | المسار | الاستخدام |
|---|---|---|
| الأفضل فقط | `best.keras` | النموذج النهائيّ |
| كلّ N دورة | `epoch_{epoch:03d}.keras` | استئناف من أيّ نقطة |
| دوريّ + الأفضل | الاثنان معًا | تدريب طويل مع انقطاعات |

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)
model = keras.Sequential([keras.Input(shape=(16,)),
                          keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(1)])
model.compile(optimizer="adam", loss="mse")

# نقطة حفظ دوريّة (كلّ دورة، بمُعرّف رقميّ)
periodic = keras.callbacks.ModelCheckpoint(
    filepath="ckpts/epoch_{epoch:03d}.keras",
    save_best_only=False, verbose=0)
# نقطة حفظ للأفضل
best = keras.callbacks.ModelCheckpoint(
    filepath="best.keras", monitor="val_loss",
    save_best_only=True, verbose=0)

x = np.random.rand(200, 16).astype("float32")
y = np.random.rand(200, 1).astype("float32")
model.fit(x, y, epochs=3, batch_size=32, validation_split=0.2,
          callbacks=[periodic, best], verbose=0)
# النتيجة المتوقعة: ملفّات مرقّمة + ملفّ الأفضل.
```

> **نصيحة:** في تدريب طويل، احتفظ بآخر 3 نقاط دوريّة فقط (احذف الأقدم عبر سكربت) — هذا يوازن بين المساحة وقابلية الاستئناف.

## 35.12 مثال: حفظ الأوزان لنقلها بين بنيتين

الحفظ بلا حالة المحسّن مفيد عند نقل الأوزان بين بنيتين متوافقتين:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. نموذج مصدر
src = keras.Sequential([keras.Input(shape=(16,)),
                        keras.layers.Dense(32, activation="relu"),
                        keras.layers.Dense(1)])
src.compile(optimizer="adam", loss="mse")
src.save_weights("src.weights.h5")

# ─── 2. نموذج هدف بنفس البنية (بنية جديدة في الشيفرة)
dst = keras.Sequential([keras.Input(shape=(16,)),
                        keras.layers.Dense(32, activation="relu"),
                        keras.layers.Dense(1)])
dst.load_weights("src.weights.h5")

# ─── 3. تحقّق: الأوزان متطابقة
w_src = src.get_weights()
w_dst = dst.get_weights()
assert all(np.array_equal(a, b) for a, b in zip(w_src, w_dst))
# النتيجة المتوقعة: الأوزان منقولة بالكامل.
```

## 35.13 أخطاء شائعة في هذا الفصل

> **إنذار:** استخدام `model.save("m.h5")` في Keras 3. صيغة `.h5` ليست الصيغة الافتراضيّة، وقد تُفقد الميزات الجديدة. استخدم `.keras`.

> **تحذير:** `model.save_weights("m.keras")` — وهذا خطأ: `save_weights` يتطلّب `.weights.h5`.

> **تنبيه:** تمرير `custom_objects` بلا الصنف المخصّص. النتيجة: خطأ تحميل. مرّر كلّ صنف مخصّص.

> **ملاحظة:** `model.save("m")` بلا امتداد. Keras 3 يتطلّب امتدادًا صريحًا — استخدم `.keras`.

> **قاعدة:** `.keras` يحفظ كلّ شيء؛ `.weights.h5` يحفظ الأوزان فقط. إن أردت استئناف تدريب، استخدم `.keras`.

> **تحذير:** `save_best_only=True` على مقياس لا يتحسّن دائمًا (مثل `loss` على بيانات مُضخّمة بالضجيج). راجع المقياس قبل اعتماد النموذج.

## 35.14 تمارين

1. **برمجة.** ابنِ نموذجًا بسيطًا واحفظه في `.keras`، ثم حمّله واطبع `summary()`. (المتوقع: نفس البنية.)
2. **برمجة.** احفظ الأوزان فقط في `.weights.h5`، ثم أنشئ نموذجًا بنفس البنية وحمّل الأوزان. (المتوقع: الأوزان مُحمَّلة، وحالة المحسّن مفقودة.)
3. **برمجة.** طبّق `ModelCheckpoint` بحفظ الأفضل فقط على خسارة التحقّق. (المتوقع: ملفّ واحد يُحدَّث عند تحسّن المقياس.)
4. **إصلاح خطأ.** الكود التالي يُفشل:
   ```python
   model.save_weights("m.keras")
   ```
   (المتوقع: `save_weights` يتطلّب `.weights.h5` — استخدم `model.save("m.keras")` للحفظ الكامل.)
5. **برمجة.** ابنِ طبقة مخصّصة واحفظ النموذج في `.keras`، ثم حمّله بـ `custom_objects`. (المتوقع: التحميل ينجح.)
6. **برمجة.** قارن زمن الحفظ بين `.keras` و`.weights.h5`. (المتوقع: `.weights.h5` أسرع لأنّه يحفظ الأوزان فقط.)
7. **تحليل.** لماذا `.keras` أفضل من `.h5` في Keras 3؟ (المتوقع: لأنّ `.keras` هو الصيغة الافتراضيّة، ويحفظ كلّ شيء ويُستأنف.)
8. **تصميم.** تدريب يستغرق 12 ساعة، والكهرباء قد تنقطع. صمّم خطّة حفظ. (المتوقع: `ModelCheckpoint` بحفظ الأفضل + حفظ دوريّ.)
9. **برمجة.** طبّق `keras.saving.load_model` على نموذج بطبقة مخصّصة، واطبع الشكل. (المتوقع: التحميل ينجح بـ `custom_objects`.)
10. **تصميم.** نظام نشر على جوال. أيّ صيغة تختار؟ (المتوقع: `.tflite` عبر `model.export("m.tflite")` — راجع الفصل 37.)
11. **برمجة.** استأنف تدريبًا من نقطة حفظ وقارن الخسارة مع النموذج المُحمَّل. (المتوقع: الاستئناف يُعطي خسارة أدنى.)
12. **تحليل.** لماذا `save_best_only=True` لا يعمل على مقياس لا يتحسّن دائمًا؟ (المتوقع: لأنّ الكتابة تحدث فقط عند التحسّن؛ إن لم يتحسّن المقياس، لن يُحدَّث الملفّ.)

## 35.15 ملخص
- أربع صيغ: `.keras` (كلّ شيء)، `.weights.h5` (أوزان)، `SavedModel`، `.tflite`.
- `.keras` هو الافتراضيّ في Keras 3 — يحفظ حالة المحسّن ويُستأنف.
- `ModelCheckpoint` يُحفظ أثناء التدريب، و`save_best_only=True` يُحفظ عند تحسّن المقياس.
- الطبقات المخصّصة تُحمَّل عبر `custom_objects`.
- الامتداد يحدّد الصيغة — لا تخلط بينها.
- الاستئناف من `.keras` يعمل مباشرةً.
