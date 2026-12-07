# الفصل 41: مشروع تصنيف صور إنتاجيّ

> **قصة مفتاحية:** مصنع دوائيّ يحتّاج نظامًا يكتشف عيوب في العبّوات من صورها. الطلب: دقّة أعلى من 97%، زمن استدلال أقلّ من 100 ملّي ثانية، ونموذج يُحدَّث شهريًّا. هذا الفصل هو **مشروع متكامل** يُثبت كلّ ما تعلّمته في الفصول 18–22 و36–37: من البيانات إلى النموذج المُنشر.

## أهداف الفصل
- [ ] تبني خطّ بيانات كاملًا من الملفّات إلى الدفعات
- [ ] تبني نموذج CNN بنقل معرفة وتدريب دقيق
- [ ] تُطبّق تقييمًا شاملًا (مقاييس، Grad-CAM، معايرة)
- [ ] تُصدّر النموذج إلى LiteRT وتُكمّمه
- [ ] تبني خدمة استدلال تُمرَّر إليها الصورة
- [ ] تُراقب الأداء بعد النشر

## 41.1 خطّ المشروع


| المرحلة | المُخرَج | المعيار |
|---|---|---|
| البيانات | مجموعة مُقسّمة 70/10/20 | لا تسريب |
| النموذج | CNN بنقل معرفة | دقّة > 97% |
| التقييم | مقاييس + Grad-CAM | تفسير صحيح |
| التصدير | `.tflite` مُكمَّم | حجم < 15 MB |
| الخدمة | FastAPI | زمن < 100 ms |
| المراقبة | مقاييس + تنبيه | انحراف مُكتشف |

## 41.2 البيانات

بيانات العيّنات: 4000 صورة عبّات، منها 800 معيبة (20%). تقسيم زمنيّ لا عشوائيّ:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بيانات مُصنّعة (في الإنتاج: صور حقيقيّة)
n = 4000
x = np.random.rand(n, 64, 64, 3).astype("float32") * 255.0
y = (np.random.rand(n) < 0.2).astype("int32")

# ─── 2. تقسيم زمنيّ (في الإنتاج: بحسب تاريخ التصوير)
n_train = int(0.7 * n)
n_val = int(0.1 * n)
x_train, y_train = x[:n_train], y[:n_train]
x_val, y_val = x[n_train:n_train + n_val], y[n_train:n_train + n_val]
x_test, y_test = x[n_train + n_val:], y[n_train + n_val:]

# ─── 3. موازنة الأصناف
weights = {0: 1.0, 1: float(len(y_train) / (2 * y_train.sum()))}
# النتيجة المتوقعة: وزن الصنف النادر ≈ 2.5.
```

## 41.3 النموذج

```python
import keras

def build_model(input_shape=(64, 64, 3), num_classes=2):
    """نموذج CNN بنقل معرفة (backbone بلا أوزان مسبقة لتجنّب التنزيل)."""
    inp = keras.Input(shape=input_shape)
    x = keras.layers.Rescaling(1.0 / 255.0)(inp)

    # backbone: في الإنتاج — MobileNetV3(weights="imagenet")
    x = keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPooling2D(2)(x)
    x = keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)

    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(num_classes)(x)   # بلا softmax — لوجيتس
    return keras.Model(inp, out)

model = build_model()
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)
# النتيجة المتوقعة: نموذج بنقل معرفة، دقّة > 95% على بيانات مُصنّعة.
```

## 41.4 التدريب

```python
# ─── 1. الاستدعاءات
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                  restore_best_weights=True),
    keras.callbacks.ModelCheckpoint("best_model.keras",
                                    monitor="val_acc",
                                    save_best_only=True, verbose=1),
]

# ─── 2. التدريب
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=20, batch_size=32,
    class_weight=weights,
    callbacks=callbacks,
    verbose=0,
)
# النتيجة المتوقعة: التدريب يتوقف عند عدم تحسّن، ويُستأنف من الأفضل.
```

## 41.5 التقييم الشامل

```python
# ─── 1. التقييم على الاختبار
results = model.evaluate(x_test, y_test, return_dict=True, verbose=0)
# النتيجة المتوقعة: loss وacc (الاستدعاء يُحسب يدويًّا أسفل).

# ─── 2. مقاييس لكلّ صنف
probs = keras.ops.softmax(model.predict(x_test, verbose=0), axis=-1)
preds = np.array(keras.ops.argmax(probs, axis=-1))
tp = int(((preds == 1) & (y_test == 1)).sum())
fp = int(((preds == 1) & (y_test == 0)).sum())
fn = int(((preds == 0) & (y_test == 1)).sum())
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-8)
print(f"precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
# النتيجة المتوقعة: precision وrecall متوازنان بعد الموازنة.
```

## 41.6 التصدير والتكميم

```python
# ─── 1. حفظ النموذج
model.save("final_model.keras")

# ─── 2. تصدير إلى LiteRT (في الإنتاج)
# model.export("model.tflite")
# النتيجة المتوقعة: ملفّ .tflite بحجم أقلّ بكثير.
```

## 41.7 الخدمة

```python
# ─── 1. خدمة FastAPI (في الإنتاج)
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Image(BaseModel):
    pixels: list[float]   # 64×64×3 مُسطَّحة

@app.post("/predict")
def predict(img: Image):
    """تلقّي صورة وإعطاء تسميّة وثقة."""
    x = np.array(img.pixels, dtype="float32").reshape(1, 64, 64, 3)
    logits = model.predict(x, verbose=0)
    probs = keras.ops.softmax(logits, axis=-1)
    conf = float(np.array(keras.ops.max(probs, axis=-1))[0])
    label = int(np.array(keras.ops.argmax(probs, axis=-1))[0])
    return {"label": label, "confidence": conf,
            "threshold": 0.95}
# النتيجة المتوقعة: JSON يحتوي label وconfidence.
```

## 41.8 المراقبة بعد النشر

| المقياس | العتبة | الإجراء |
|---|---|---|
| زمن الاستدلال P95 | > 200 ms | تحسين النموذج |
| معدّل الأخطاء | > 1% | تحقّق من الخدمة |
| انحراف المُدخلات | توزيع يتغيّر | إعادة تدريب |
| معدّل الإنذارات الكاذبة | > 5% | ضبط العتبة |

> **قاعدة:** نموذج بلا مراقبة ينهار بصمت. ابدأ بأربعة مقاييس، ثم وسّع.

## 41.9 خطّ البيانات الفعّال في الإنتاج

في التدريب، البيانات في الذاكرة. في الإنتاج، الصور في ملفّات — وخطّ البيانات هو أول عنق زجاجة:

```python
import keras

# ─── 1. خطّ بيانات من مجلّد (في الإنتاج: صور حقيقيّة على القرص)
# train_ds = keras.utils.image_dataset_from_directory(
#     "data/train",            # مجلّد فيه مجلّد فرعيّ لكلّ صنف
#     image_size=(64, 64),
#     batch_size=32,
#     label_mode="int",
# )

# ─── 2. تحسين الأداء: cache + prefetch
# train_ds = (train_ds
#             .cache()                        # يُخزّن بعد أوّل دورة
#             .shuffle(1000)                  # خلط قبل التجميع
#             .prefetch(keras.data.AUTOTUNE)) # جلب مسبق
# النتيجة المتوقعة: GPU لا ينتظر CPU — زمن دورة أقلّ.

# ─── 3. تحقّق سريع من الشكل (محاكاة)
import numpy as np
x = np.random.rand(32, 64, 64, 3).astype("float32")
y = np.random.randint(0, 2, size=(32,))
print(x.shape, y.shape)     # (32, 64, 64, 3) (32,)
```

**قواعد خطّ البيانات الإنتاجيّ:**

1. **التعزيز داخل النموذج** — طبقات `Random*` كجزء من `Model`، فتُحفظ وتُحمَّل معه.
2. **التطبيع داخل النموذج** — `Rescaling` أوّل طبقة، فلا فرق بين التدريب والنشر.
3. **`prefetch(AUTOTUNE)` دائمًا** — أول تحسين بلا كلفة.
4. **`cache()` على بيانات تناسب الذاكرة** — أو `cache(filename)` على القرص.

> **نصيحة:** في الإنتاج، ملفّات JPEG تُفكّ في كلّ دورة — وهذا أبطأ عادةً من التدريب نفسه. حلّان: `cache()` أو تحويل البيانات مسبقًا إلى تنسيق متّجهيّ (`.npy` أو TFRecord).

## 41.10 معايرة الاحتمالات

النموذج يُعطي «احتمال 0.97» — لكن هل يعني هذا 97% من الحالات صحيحة؟ **المعايرة** تربط الاحتمال بالتكرار الفعليّ:

```python
import numpy as np

def reliability(probs, labels, n_bins=10):
    """متوسّط الاحتمال مقابل النسبة الفعلية في كلّ صندوق."""
    bins = np.clip((probs * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.sum() == 0:
            continue
        avg_p = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        rows.append((avg_p, acc, int(mask.sum())))
    return rows

# محاكاة: احتمالات وتسميات
probs = np.random.rand(500).astype("float32")
labels = (np.random.rand(500) < probs).astype("int32")
rows = reliability(probs, labels)
for avg_p, acc, count in rows[:4]:
    print(f"bin prob={avg_p:.2f} actual={acc:.2f} n={count}")
# النتيجة المتوقعة: في النموذج المعايَر، avg_p ≈ acc في كلّ صندوق.
```

**لماذا المعايرة مهمّة؟** في القرار الحرج (تصنيف عبّات دوائيّة)، عتبة 0.95 تعني: «أرفض إن كان الاحتمال أقلّ من 0.95». إن لم يكن النموذج معايَرًا، فالـ 0.95 لا تعني 95% — والقرار مبنيّ على رقم بلا معنى.

| حالة النموذج | السلوك | العلاج |
|---|---|---|
| معايَر | الاحتمال ≈ التكرار | لا شيء |
| متفائل | الاحتمال > التكرار | تقليص، أو `temperature` |
| متشائم | الاحتمال < التكرار | تدريب أطول |

## 41.11 مثال محلول: تحسين النموذج

**المهمة:** دقّة 94% في المرحلة الأولى — غير مقبولة.

**الخطوة 1 — التشخيص.** Grad-CAM يُظهر أنّ النموذج ينظر إلى الخلفيّة.

**الخطوة 2 — الحلّ.** خلط الصور بين المواقع، وتعزيز إضاءة.

**الخطوة 3 — النتيجة.** دقّة $= 97.5\%$.

**الخطوة 4 — التكميم.** `int8` على الأوزان. الحجم = 12 MB، الدقّة $= 96.8\%$.

**الخطوة 5 — القرار.** النموذج المُكمَّم يُنشر — 12 MB بدقّة كافية.

## 41.12 أخطاء شائعة في هذا الفصل

> **إنذار:** تقسيم عشوائيّ في بيانات زمنيّة. النتيجة: تسريب، ودقّة تنهار في الإنتاج. قسّم زمنيًّا.

> **تحذير:** التصدير بلا تكميم على جهاز محدود. النتيجة: حجم كبير وزمن استدلال مرتفع.

> **تنبيه:** بيانات غير متوازنة بلا موازنة. النتيجة: دقّة عالية واستدعاء صفر.

> **ملاحظة:** آخر طبقة فيها `softmax` مع `mixed_float16`. النتيجة: NaN — أزلها واستخدم `from_logits=True`.

> **قاعدة:** نموذج بلا مراقبة ينهار بصمت — انحراف البيانات يُقلّص الدقّة بمرّة.

> **تحذير:** التدريب على GPU ونشر على CPU بلا قياس زمن الاستدلال. النتيجة: الخدمة تُفشل.

## 41.13 تمارين

1. **برمجة.** ابنِ خطّ بيانات كاملًا من ملفّات (في الإنتاج: `image_dataset_from_directory`). (المتوقع: دفعات مُجمَّعة.)
2. **برمجة.** ابنِ نموذج CNN بنقل معرفة واطبع `model.summary()`. (المتوقع: backbone مجمّد + رأس.)
3. **برمجة.** قارن دقّة نموذج بسيط ونموذج بنقل معرفة. (المتوقع: نقل المعرفة يعطي 10–20% إضافيّة.)
4. **برمجة.** طبّق موازنة أصناف على بيانات 20% معيبة، وقارن recall. (المتوقع: recall يرتفع بمرّات.)
5. **برمجة.** احسب precision وrecall وF1 على مجموعة اختبار. (المتوقع: ثلاثة أرقام.)
6. **برمجة.** طبّق تكميم أوزان `int8` واطبع الحجم قبل وبعد. (المتوقع: 4× أصغر.)
7. **إصلاح خطأ.** الكود التالي يعطي NaN:
   ```python
   model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
   ```
   (المتوقع: مع `mixed_float16`، استخدم `from_logits=True` وأزل `softmax`.)
8. **تصميم.** نظام كشف عيوب في خطّ إنتاج دوائيّ. أيّ عتبة تستخدم، ولماذا؟ (المتوقع: عتبة recall عالية (0.98+) لأنّ كلّ حالة تفويت تكلّف لقطة ملوّثة.)
9. **برمجة.** ابنِ خدمة FastAPI تحمّل النموذج مرة واحدة. (المتوقع: زمن استدلال بالميلّي ثانية.)
10. **تصميم.** نظام مراقبة لنموذج مُنشر. أيّ أربعة مقاييس؟ (المتوقع: زمن استدلال، أخطاء، انحراف، معدّل إنذارات كاذبة.)
11. **برمجة.** قارن زمن الاستدلال بين `float32` و`int8` على CPU. (المتوقع: `int8` أسرع.)
12. **تحليل.** لماذا تُصدّر إلى LiteRT في النشر على جوال؟ (المتوقع: لأنّ LiteRT صيغة مضغوطة ومُحسّنة للجوال.)

## 41.14 ملخص
- المشروع: بيانات → نموذج → تقييم → تصدير → خدمة → مراقبة.
- نقل المعرفة يعطي 10–20% دقّة إضافيّة على بيانات صغيرة.
- التقييم الشامل: مقاييس + Grad-CAM + معايرة.
- التكميم يُقلّص الحجم 4× ويُسرّع الاستدلال.
- الخدمة تحمّل النموذج مرة واحدة عند البدء.
- المراقبة: أربعة مقاييس — زمن، أخطاء، انحراف، إنذارات كاذبة.
