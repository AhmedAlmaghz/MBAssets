# الفصل 14: هندسة البيانات: من البايتات إلى الدفعات

> **قصة مفتاحية:** وصل فريق تدرّب مصنّفًا على 200 ألف صورة راديوغرافية. معالج الرسوميات كان مشغولًا 4% فقط من الوقت، بينما قضى معالج CPU 96% من عمره في فكّ ضغط ملفات JPEG وترميزها. زاد الفريق حجم الشبكة أربع مرّات، فزاد وقت الحقبة من 4 دقائق إلى 15 — بينما لم تتحسّن الدقّة ولم يقلّ الوقت. الدرس الذي تعلّمه الفريق: **النموذج لا ينتظر؛ خطّ البيانات هو الذي ينتظر.**

## أهداف الفصل
- [ ] تشرح مفهوم «إطعام المعالج» (input starvation) وتقيسه عمليًا
- [ ] تحسب إنتاجية خط البيانات (examples/second) وتربطها بزمن الحقبة
- [ ] تكتب `keras.utils.PyDataset` كمصدر بيانات محمول يعمل على كل المحرّكات
- [ ] تستعمل `keras.utils.image_dataset_from_directory` و`text_dataset_from_directory`
- [ ] تُعدّل بيانات كل حقبة عبر `on_epoch_begin` و`on_epoch_end`
- [ ] تختار بين الذاكرة والتدفّق (in-memory مقابل streaming) بمعيار كميّ
- [ ] تبني خط بيانات متدرّجًا يفصل التحميل عن المعالجة عن الإرسال

## 14.1 تشريح بطء خط البيانات

لنفترض أن لديك 200,000 صورة بدقة 1024×1024 بصيغة JPEG (متوسّط 150 كيلوبايت لكل صورة). ومُصنّف يستهلك 2,500 صورة في الثانية على وحدة معالجة الرسوميات.

كم يستغرق تحميل الصور من القرص وقرأها؟ قرص SSD نموذجي يقرأ 500 ميغابايت/ثانية $\Rightarrow 200,000 \times 150KB = 30$ غيغابايت $\Rightarrow 60$ ثانية فقط لنقل البايتات. لكن **فكّ ضغط JPEG** أبطأ بكثير: نحو 100–200 صورة/ثانية لكل نواة. مع 8 أنوية، يصبح الإنتاج نحو 1,200 صورة/ثانية — وهو **أقلّ من نصف** ما يحتاجه المعالج.

هنا تتجمّد وحدة معالجة الرسوميات (GPU) في انتظار الدفعة. في التقارير، ترى المعالج الرسومي «منهمكًا» لكن نسبة استغلاله 40% فقط.

المعادلة التي يجب أن تسكن ذهنك:

$$
t_{epoch} = \max\left(t_{data},\ t_{compute}\right)
$$

وزمن الحقبة **لا يتحسّن** إلّا بتحسين المسار الأبطأ. هذه معادلة تُطبَّق في كل Decisions الأداء في هذا الفصل.

### من أين يأتي البطء؟

| مصدر البطء | العلامة | العلاج |
|---|---|---|
| فكّ ضغط الصور | CPU 100%، GPU 30% | فكّ الضغط مسبقًا (pre-decode) مرة واحدة إلى تنسيق أسرع |
| تحويلات NumPy لكل عيّنة | CPU 100% | استخدم `keras.layers` داخل الرسم البياني |
| حلقات Python لكل عيّنة | CPU 100% | استخدم عمليات متجهية أو `keras.ops` |
| قراءة من القرص/network | I/O wait | ذاكرة تخزين مؤقت (cache) |
| نقل بيانات_host ⇄ device | GPU متقطّع | أرسل tensors.device-native |
| حجم الدفعة الصغير جدًا | GPU idle | `batch_size` أكبر |

## 14.2 المفهوم: ثلاث مراحل لا مرحلتان

خطّ البيانات الفعّال يفصل ثلاثة محاور:

1. **التحميل (Load):** جلب البايتات من التخزين.
2. **المعالجة المسبقة (Transform):** فكّ الضغط، التحجيم، التطبيع.
3. **التجميع (Batch):** جمع العيّنات في دفعات.

القاعدة التي يعلّمها هذا الفصل:

> **افصل ما يمكن أن يكون متوازيًا عمّن لا يمكن.** العمليات التي تستهلك وحدة المعالجة (فكّ الضغط، التحجيم) تُوزَّع على عدة عمّال. العمليات التي تلمس وحدة معالجة الرسوميات (نقل الأوتورات، الحساب) تبقى على مسارها السريع.

**الفصل العملي:** لو فككتَ الضغط مرة واحدة وحفظت النتيجة في `.npy` أو `TFRecord`، ترفع إنتاجية_stage الاستيراد من 150 صورة/ثانية إلى أكثر من 10,000 صورة/ثانية. الفرق بين نموذج جيّد ونموذج رديء في الإنتاج غالبًا هو هذا الفارق بالضبط.


## 14.3 التنفيذ في Keras

### المسار الأول: بيانات في الذاكرة

للبيانات الصغيرة (أقل من بضع مئات من ميغابايت) لا تعقّد الأمر:

```python
import keras
import numpy as np

# بيانات اصطناعية صغيرة للتجربة
rng = np.random.default_rng(0)
x_train = rng.normal(size=(2000, 28, 28, 1)).astype("float32")
y_train = (x_train[:, 0, 0, 0] > 0).astype("float32")

model = keras.Sequential([
    keras.layers.Input(shape=(28, 28, 1)),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, batch_size=64, epochs=5, verbose=2)
```

### المسار الثاني: `PyDataset` — الطريق المحمول

`keras.utils.PyDataset` هو **الواجهة الرسمية في Keras 3 لخطّ بيانات مكتوب بايثون**. ما يميّزه: يعمل على كل المحرّكات (TensorFlow وJAX وPyTorch)، ويدعم التوازي عبر `workers`، ويضمن تكرارًا صحيحًا: **كل عيّنة تُمرَّر مرة واحدة بالضبط في كل حقبة** (بعكس المولّدات بايثون التي قد تكرّر أو تُسقط).

القواعد الثلاث غير القابلة للتفاوض:
- `__getitem__(i)` تُعيد **دفعة كاملة** لا عيّنة واحدة.
- `__len__()` يُعيد **عدد الدفعات** لا عدد العيّنات.
- (اختياري) `on_epoch_end()` لتعديل البيانات بين الحقبات.

```python
import keras
import numpy as np


class SignalDataset(keras.utils.PyDataset):
    """مجموعة إشارات: تولّد موجات جيبية مع ضجيج، وتعيد دفعات جاهزة."""

    def __init__(self, samples=4096, batch_size=64, length=256, noise=0.1, seed=0):
        super().__init__()
        self.samples = samples
        self.batch_size = batch_size
        self.length = length
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        # مدّة الإشارة لكل عيّنة (0..1) — يُعاد توليدها في كل حقبة
        self.freqs = self.rng.uniform(0.5, 3.0, size=samples).astype("float32")
        self.phases = self.rng.uniform(0, 2 * np.pi, size=samples).astype("float32")

    def __len__(self):
        # عدد الدفعات لا عدد العيّنات
        return self.samples // self.batch_size

    def __getitem__(self, index):
        lo = index * self.batch_size
        hi = lo + self.batch_size
        t = np.linspace(0, 1, self.length, dtype="float32")[None, :]
        # يبثّ (broadcast) ترددات العيّنات على المحور الزمني
        sig = np.sin(2 * np.pi * self.freqs[lo:hi, None] * t + self.phases[lo:hi, None])
        sig = sig + self.noise * self.rng.normal(size=sig.shape).astype("float32")
        x = sig[:, :, None]          # (batch, length, 1)
        y = (self.freqs[lo:hi] > 1.5).astype("float32").reshape(-1, 1)  # (batch, 1) لمطابقة مخرَج النموذج
        return x.astype("float32"), y

    def on_epoch_end(self):
        # إعادة توليد الضجيج بين الحقبات: تعزيز بيانات implicit
        self.rng = np.random.default_rng(self.rng.integers(0, 2**31 - 1))


train = SignalDataset(samples=2048, batch_size=64)
val = SignalDataset(samples=512, batch_size=64, seed=7)

model = keras.Sequential([
    keras.layers.Input(shape=(256, 1)),
    keras.layers.Flatten(),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(
    train,
    validation_data=val,
    epochs=5,
    verbose=2,
)
```

> **نصيحة:** `workers=4` يعني أربعة خيوط تعالج الدفعات بالتوازي. `use_multiprocessing=True` يفيد فقط إذا كانت عملياتك (processes) قابلة للـpickling — وهذا نادر مع ملفات ضخمة في الذاكرة. ابدأ بـ`workers` وخيوط.

### المسار الثالث: مجلدات صور

`keras.utils.image_dataset_from_directory` تبني خط بيانات من بنية مجلدات:

```
data/
├── train/
│   ├── cat/    (2000 *.jpg)
│   └── dog/    (2000 *.jpg)
└── validation/
    ├── cat/
    └── dog/
```

```python
import keras

train_ds = keras.utils.image_dataset_from_directory(
    "data/train",
    image_size=(224, 224),     # تحجيم موحّد
    batch_size=32,
    labels="inferred",         # أسماء المجلدات = التسميات
    label_mode="categorical",  # one-hot
    shuffle=True,
    seed=42,
)

val_ds = keras.utils.image_dataset_from_directory(
    "data/validation",
    image_size=(224, 224),
    batch_size=32,
    labels="inferred",
    label_mode="categorical",
    shuffle=False,
)

model = keras.Sequential([
    keras.layers.Rescaling(1.0 / 255.0),
    keras.layers.Conv2D(32, 3, activation="relu"),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(2, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)
```

> **ملاحظة:** هذه الدالة تُعيد `tf.data.Dataset`، فهي تتطلّب TensorFlow مثبَّتًا. إن كان محرّكك JAX أو PyTorch، ابنِ خطّك فوق `PyDataset` — وهو الطريق المحمول تمامًا.

### المسار الرابع: النصوص

```python
train_ds = keras.utils.text_dataset_from_directory(
    "data/train_text",
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
)
```

## 14.4 مقارنة مصادر البيانات

| المصدر | يعمل مع كل المحرّكات | يدعم توازي العمّال | مناسب لـ | العيب |
|---|---|---|---|---|
| Arrays في الذاكرة | ✅ | ❌ (Keras يقسّمها) | بيانات صغيرة | يستهلك RAM كاملًا |
| `keras.utils.PyDataset` | ✅ | ✅ | كل الحالات | تكتب بايثون |
| `keras.utils.Sequence` | ✅ | ✅ | توافق مع كود Keras 2 | اسم قديم (اسم بديل لـ`PyDataset`) |
| `image_dataset_from_directory` | ❌ (TF فقط) | ✅ داخليًّا | تصنيف صور | يتطلّب TensorFlow |
| `tf.data.Dataset` | ❌ (TF فقط) | ✅ بأداء أعلى | إنتاجية قصوى | يعتمد على TF |
| مولّد بايثون (`yield`) | ✅ | ❌ | تدفّق لا يتكرّر | قد يكرّر عيّنات |

**معيار الاختيار المعتدل:**
- عيّنات أقل من 50,000 وصور بصيغة `.npy` ⇒ **arrays**.
- أي شيء أكبر ⇒ **`PyDataset`** كخيار افتراضي محمول.
- إنتاجية قصوى على منصة TensorFlow ⇒ **`tf.data`** مع `prefetch` و`map`.

## 14.5 مثال محلول: خطّ بيانات بطيء

فريق يدرّب مصنّفًا على 120,000 صورة من قرص شبكة. القياس: 380 عيّنة/ثانية. المعالج الرسومي يستطيع 2,000 عيّنة/ثانية.

**الخطوة 1 — احسب الحدّ النظري.**

$$
t_{data} = \frac{120000}{380} = 316\ \text{ثانية} \approx 5.3\ \text{دقائق لكل حقبة}
$$

ومتوقّع الفريق 60 ثانية ⇒ **الفجوة 5 أضعاف**.

**الخطوة 2 — شخّص.** أين ينفق الوقت؟ قِس مراحل خطّك منفردة:

```python
import time
import numpy as np

# محاكاة: كم يستغرق فكّ ضغط وتحجيم عيّنة واحدة؟
import io
import keras

t0 = time.perf_counter()
raw = np.random.randint(0, 255, size=(1024, 1024, 3), dtype=np.uint8)
t_decode = time.perf_counter() - t0

t0 = time.perf_counter()
small = keras.ops.image.resize(keras.ops.convert_to_tensor(raw), (224, 224))
t_resize = time.perf_counter() - t0

print(f"decode={t_decode*1e3:.2f}ms  resize={t_resize*1e3:.2f}ms")
print(f"الإنتاجية المتوقعة بـ8 أنوية: {8/max(t_decode+t_resize,1e-9):.0f} عيّنة/ثانية")
```

**الخطوة 3 — طبّق الحل.** بدل فكّ الضغط في كل حقبة، فُكّ مرة واحدة إلى مخزن سريع:

```python
import numpy as np
import os

def predecode_to_memmap(src_dir, out_prefix, size=(224, 224), limit=None):
    """يقرأ الصور مرّة واحدة ويحفظها في ملف .npy (تحميل شبه فوري لاحقًا)."""
    from PIL import Image

    files = sorted(os.listdir(src_dir))[:limit]
    out = np.zeros((len(files), size[0], size[1], 3), dtype="uint8")
    for i, fn in enumerate(files):
        img = Image.open(os.path.join(src_dir, fn)).convert("RGB").resize(size)
        out[i] = np.asarray(img)
    path = f"{out_prefix}.npy"
    np.save(path, out)
    print(f"حُفظ {len(files)} صورة في {path}")
    return path


# ثم التدريب يصبح:
# x = np.load("train_224.npy", mmap_mode="r")  ← قراءة شبه فورية
```

**الخطوة 4 — قِس.** بعد التحضير المسبق: 25,000 عيّنة/ثانية (قراءة `mmap` + تحويل dtype). الآن $t_{data} = 120000/25000 = 4.8$ ثانية، والم computing became للنموذج هو الحدّ الجديد.

**الخطوة 5 — طبّق الحيلة الثانية: `prefetch`.** في `PyDataset` مع محرّك TensorFlow يمكنك زيادة `max_queue_size`؛ وفي `tf.data` استخدم `prefetch(tf.data.AUTOTUNE)`. المعنى: دائمًا احتفظ بـk دفعات جاهزة في الطابور بينما يحسب المعالج الرسومي الدفعة الحالية.

**الخطوة 6 — النتيجة.** زمن الحقبة من 5.3 دقيقة إلى 60 ثانية. **لم يتغيّر النموذج ولا البيانات ولا الدقّة — فقط طريقة تقديمها.**

> **قاعدة عملية:** قبل أن تعقّد النموذج، قِس زمن الدفعة الواحدة في خطّ البيانات وزمن الدفعة في معالج الرسوميات. أيّهما كان أبطأ هو حدّك الحقيقي.

## 14.6 أخطاء شائعة في هذا الفصل

> **إنذار:** الخلط بين `__len__` و`__getitem__` في `PyDataset`. إن كان `__len__` يُعيد عدد **العيّنات** بينما `__getitem__` يُعيد **دفعة**، ستتدرّب الشبكة على بيانات مشوّهة بصمت (س Batch حجمه عشوائي ومحتواه مكرَّر). القاعدة: `__len__` = عدد الدفعات.

> **تحذير:** تمرير `shuffle=True` إلى `image_dataset_from_directory` مع `seed` ثابت، ثم توقّع ترتيبًا مختلفًا في كل حقبة. في `PyDataset`، استخدم `on_epoch_begin` لتبديل ترتيب الفهارس صراحةً.

> **تنبيه:** نسخ بيانات ضخمة إلى الذاكرة ثم تعديلها في `on_epoch_end` يستهلك ذاكرة مضاعفة. إن كانت مجموعتك أكبر من RAM، استخدم مخزنًا على القرص (`mmap`) أو اجعل التعديل محليًا داخل `__getitem__`.

> **قاعدة:** لا تستخدم `use_multiprocessing=True` مع كائنات غير قابلة للـpickling (lambdas، معالجات ملفات مفتوحة). ستنهار بصمت في worker child. ابدأ بـ`workers=2` و`use_multiprocessing=False`.

> **ملاحظة:** `image_dataset_from_directory` تفترض أسماء الفئات بالترتيب **المعجمي**. أسماء مثل «cat» و«dog» ليست مشكلة، لكن «Class10» و«Class2» تعطي ترتيبًا غير متوقّع — فراجع `class_names` المطبوعة دائمًا.

## 14.7 تمارين

1. **حساب.** خطّ بيانات ينتج 500 عيّنة/ثانية، ومعالج الرسوميات يستهلك 2,000 عيّنة/ثانية. ما زمن الحقبة لـ50,000 عيّنة؟ (المتوقع: الحدّ الأبطأ هو البيانات $\Rightarrow 100$ ثانية؛ وقت المعالج 25 ثانية فقط.)
2. **حساب.** ضاعفت إنتاجية خطّ البيانات من 300 إلى 1,200 عيّنة/ثانية، والحدّ الجديد صار 1,800. احسب التحسّن الكليّ في زمن الحقبة لـ100,000 عيّنة. (المتوقع: من 333 ثانية (بيانات) إلى 55.6 ثانية (بيانات) مقابل 55.6 ثانية (حساب) ⇒ ما زال الحدّ 55.6 ثانية؛ أي لم يتحسّن الزمن بعد 1,200/ثانية لأن الحساب صار هو الأبطأ.)
3. **تصميم.** صمّم `PyDataset` لمجموعة ملفات صوتية من مجلد. (المتوقع: `__len__` ⇒ عدد الدفعات = `ceil(n_files / batch_size)`، و`__getitem__` ⇒ يفتح الملفات ويحوّلها ويعيد دفعة.)
4. **برمجة.** اكتب `PyDataset` يولّد أرقامًا عشوائية ويُعيدها مع تسمياتها. (المتوقع: `__getitem__` يعيد `(x[lo:hi], y[lo:hi])`.)
5. **تحليل.** لماذا `PyDataset` أفضل من مولّد بايثون (`yield`) في ضمان عدم تكرار العيّنات؟ (المتوقع: المولّد قد يُستهلك مرّتين أو يُسقط ذيله؛ `PyDataset` له `__len__` معلوم وعدد دفعات محدّد.)
6. **برمجة.** اجعل `__len__` يُعيد عدد العيّنات بدل الدفعات في تمرين 4، ولاحظ الخلل. (المتوقع: تدريب مكرَّر على نفس الدفعة الأولى لأن `__getitem__(i)` شرطه `i * batch < n`.)
7. **تصميم.** خطّ إنتاج يستخدم Python لكن يلزمه throughput لا يقلّ عن 5,000 عيّنة/ثانية. ما خيارك؟ (المتوقع: `PyDataset` مع `workers=8` + تحضير مسبق للبيانات + `max_queue_size` مناسب.)
8. **أخطئ عمدًا.** مرّر `use_multiprocessing=True` مع lambda في دالة المعالجة. (المتوقع: خطأ pickling في العملية الفرعية.)
9. **حساب.** `max_queue_size=10` و`batch_size=64` بحجم 1 ميغابايت لكل دفعة. كم ميغابايتًا تحتفظ بها الذاكرة؟ (المتوقع: 640 ميغابايت كحدّ أقصى؛ خفّضه إلى 4 لتوفير 240 ميغابايت.)
10. **برمجة.** قِس إنتاجية `PyDataset` بمقارنة `workers=1` و`workers=4`. (المتوقع: تحسّن يقارب 2–3 أضعاف إن كانت العملية محسوبة بالـCPU؛ لا تحسّن إن كانت I/O فقط.)

> **ملاحظة:** في هذا التمرين نحسب الإنتاجية العمليّة:

11. **تحليل.** لماذا لا يُنصح بفكّ ضغط صور JPEG داخل `__getitem__`؟ (المتوقع: لأن فكّ الضغط يكرّر كل حقبة؛ الحل فكّ مسبق أو تخزين بصيغة أسرع.)
12. **تصميم.** صمّم خطّ بيانات لمشروع يُدرَّب مرّة كل أسبوع على 2 مليون صورة، مع حدّ ذاكرة 16 غيغابايت. (المتوقع: تخزين بصيغة غير مضغوطة/محوّرة مسبقًا، `mmap`، تجزئة إلى ملفات `shard`، و`PyDataset` مع `workers`.)

## 14.8 ملخص
- معادلة زمن الحقبة هي `max(t_data, t_compute)`؛ حسّن الأبطأ أولًا.
- قِس إنتاجية خطّ البيانات (عيّنات/ثانية) قبل أي تحسين في النموذج.
- `keras.utils.PyDataset` هو الطريق المحمول: `__getitem__` يعيد **دفعة**، و`__len__` يعيد **عدد الدفعات**.
- `workers` يسرّع العمليات الحاسوبية (فكّ الضغط، التحجيم)؛ و`use_multiprocessing` يتطلّب قابلية الـpickling.
- `on_epoch_end` و`on_epoch_begin` تمنحانك تحكّمًا في البيانات بين الحقبات.
- `image_dataset_from_directory` عملية لكن TensorFlow فقط.
- التحضير المسبق (pre-decoding) هو أسرع تحسّن متاح: من 150 عيّنة/ثانية إلى آلاف.
- لا تنسَ `prefetch`: طابور جاهز دائمًا هو أرخص تسريع على الإطلاق.
