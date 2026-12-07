# الفصل 19: طبقات الشبكة التلافيفية في Keras

> **قصة مفتاحية:** مهندس افترض أن طبقة `Conv2D` تشبه `Dense` مع صورة. فكتب `Conv2D(64, 3)` ثم `Dense(64)` ثم `Dense(10)`، ووجد أن أبعاد المدخلات لا تتوافق. ما لم يكن يعرفه: `Dense` يعمل على **متجّه مسطّح** بينما `Conv2D` يعمل على **مكعّب مكاني** يحافظ على البنية المكانية. هذا الفرق البسيط — بين «مصفوفة أرقام» و«شبكة أرقام ذات موقع» — هو الفرق بين نموذج تلافيفي يفهم الصورة، ونموذج يتعلّم متوسّط ألوانها.

## أهداف الفصل
- [ ] تميّز بين `Dense` و`Conv2D` في `shape`والسلوك
- [ ] تتحكّم في `padding` و`strides` و`dilation_rate` و`groups`
- [ ] تفهم متى تستخدم `DepthwiseConv2D` و`SeparableConv2D`
- [ ] تختار بين `MaxPooling` و`AveragePooling` و`GlobalPooling`
- [ ] تعرف متى تضيف `BatchNormalization` في كتلة CNN
- [ ] تبني كتلة CNN معيارية قابلة لإعادة الاستخدام
- [ ] تحسب حجم المُخرَج (output shape) يدويًا لأي طبقة

## 19.1 الفرق الجوهري: متّجه مقابل شبكة

`Dense` يflatten مدخلاته قبل كل شيء:

$$
\text{Dense}: \mathbb{R}^{B \times N} \to \mathbb{R}^{B \times M}
$$

حيث $N$ هو عدد العناصر المسطّحة. صورة $224 \times 224 \times 3$ مسطّحة = 150,528 عنصرًا؛ وطبقة `Dense(512)` عليها تحتاج 77 مليون معامل.

`Conv2D` يحافظ على البنية المكانية:

$$
\text{Conv2D}: \mathbb{R}^{B \times H \times W \times C_{\text{in}}} \to \mathbb{R}^{B \times H' \times W' \times C_{\text{out}}}
$$

وكل مرشّح (kernel) يشترك في **كل المواقع** — هذا هو مصدر كفاءة المعاملات: مرشّح $3\times3\times3\times32$ يحتاج 864 معاملًا فقط مهما كانت مساحة الصورة.

### حساب حجم المُخرَج

المعادلة العامة (وضع `channels_last`):

$$
H' = \left\lfloor \frac{H + 2P - D(K-1) - 1}{S} \right\rfloor + 1
$$

حيث:
- $H$: حجم المدخل، \$K\$: حجم المرشّح، $P$: الحشو، $S$: الخطوة، $D$: معدّل التمدّد.

**مثال 1:** `Conv2D(32, 3, padding="same")` على 224×224 ⇒ $H' = 224$ (الحشو يبقي الحجم).
**مثال 2:** $Conv2D(32, 3, strides=2)$ على 224×224 ⇒ $H' = \lfloor(224 - 3)/2\rfloor + 1 = 111$.
**مثال 3:** `Conv2D(32, 3, padding="same", dilation_rate=2)` ⇒ $H' = 224$، لكن المرشّح يرى هذا $5\times5$ (ويسمى «معدّل التمدّد»).

> **قاعدة الحشو:**
> - `padding="valid"` ⇒ لا حشو، والحجم ينكمش. يُستخدم حين تريد خفض الدقّة أو رسم انتباه للحواف.
> - `padding="same"` ⇒ حشو متساوٍ، والحجم يبقى ثابتًا (مع $strides=1$). يُستخدم في أغلب البنى الحديثة.
>
> ملاحظة: `padding="same"` مع $strides > 1$ في Keras يحقّق التقريب لأسفل (`floor`).

## 19.2 المعاملات الأربعة

### `padding`

يحدّد كيف يتعامل المرشّح مع الحدود. `same` يحافظ على الحجم و`valid` يقصّ.

### `strides`

خطوة تحرّك المرشّح. $strides=1$ يحافظ على الدقّة، $strides=2$ يخفضها إلى النصف (اختزال).

> **نصيحة معمارية:** الاختزال بالخطوة داخل الالتفاف ($Conv2D(strides=2)$) أفضل من الاختزال بالتجميع (`MaxPooling2D`) في كثير من البنى الحديثة، لأن الالتفاف **يتعلّم** عملية الاختزال بدل تثبيتها. وهذا ما فعلته EfficientNet وConvNeXt.

### `dilation_rate`

يوسّع المرشّح دون زيادة معاملاته. مرشّح $3\times3$ بمعدّل تمدّد $d$ يرى مساحة $d\cdot(3-1)+1$:

| `dilation_rate` | المساحة الفعلية | الاستخدام |
|---|---|---|
| 1 | 3×3 | عادي |
| 2 | 5×5 | توسيع مجال الرؤية |
| 4 | 9×9 | شبكات تجزئة (segmentation) |

### `groups`

يقسّم قنوات المدخل إلى مجموعات وتطبّق مرشّحًا مستقلًا على كل مجموعة. `groups=C_in` يعني **الالتفاف العميق** (depthwise): كل قناة تُعالَج بمرشّح مستقل.

## 19.3 الالتفاف العميق والفاصل

### `DepthwiseConv2D`

لكل قناة مرشّح خاص بها:

$$
\text{معاملات} = K^2 \times C_{\text{in}} \times C_{\text{out}} / \text{depth\_multiplier}
$$

### `SeparableConv2D`

يجمع الالتفاف العميق مع الالتفاف النقطي (1×1):

$$
\text{معاملات Depthwise} + \text{معاملات Pointwise} = K^2 C_{\text{in}} d + C_{\text{in}} d C_{\text{out}}
$$

**مثال عددي:** `Conv2D(64, 3)` على 32 قناة:
- عادي: $3^2 \times 32 \times 64 = 18{,}432$ معامل.
- Depthwise: $3^2 \times 32 = 288$ (بمُضاعِف 1).
- Separable: $288 + 32\times64 = 2336$ معامل.

الفرق: **8 أضعاف** أقلّ في المعاملات، مع فقد بسيط في التعبير (لأن الالتفاف النقطي لا يجمع information بين القنوات في نفس الوقت).

> **معيار اختيار صريح:** `SeparableConv2D` أفضل من `Conv2D` عندما تكون القنوات كثيرة (64+) والمهمة مشابهة لـMobileNet (الأجهزة، الجوال). لكنها أقلّ تعبيرًا قليلًا، وقد تخسر 1–2% في الدقّة على مهام تصنيف دقيقة جدًّا.

## 19.4 التجميع (Pooling)

| الطبقة | ما تفعله | الأثر |
|---|---|---|
| `MaxPooling2D` | يأخذ أكبر قيمة في النافذة | يحفظ الميزة الأقوى |
| `AveragePooling2D` | متوسّط النافذة | يحفظ المعلومة العامّة |
| `GlobalAveragePooling2D` | متوسّط كامل المساحة | يلغي الأبعاد المكانية |

**حساب الحجم:** `MaxPooling2D(2)` يقسّم الأبعاد إلى النصف: $112 \to 56 \to 28 \to 14 \to 7$.

**لماذا `GlobalAveragePooling2D` مهمّ؟** هو ما ينقل CNN من «مستخرِج ميزات» إلى «مصنّف»:

- بعد 4 كتل تجميع: خريطة 7×7×512.
- `Flatten()` $\Rightarrow 25,088$ عنصرًا ⇒ `Dense(1000)` = 25 مليون معامل.
- `GlobalAveragePooling2D()` $\Rightarrow 512$ عنصرًا ⇒ `Dense(1000)` = 513 ألف معامل فقط.

**40 ضعفًا** فرق في المعاملات، مع فقدان طفيف في الدقّة.

## 19.5 التنفيذ في Keras: كتلة CNN معيارية

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)


def conv_block(x, filters, kernel_size=3, stride=1, use_norm=True, drop=0.0):
    """كتلة تلافيفية: الالتفاف ← (BatchNorm) ← التفعيل ← (Dropout)."""
    x = keras.layers.Conv2D(
        filters,
        kernel_size,
        strides=stride,
        padding="same",
        use_bias=not use_norm,      # مع BN لا نحتاج تحيزًا (BN له إزاحة خاصة)
    )(x)
    if use_norm:
        x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    if drop > 0:
        x = keras.layers.Dropout(drop)(x)
    return x


def build_cnn(input_shape=(96, 96, 3), num_classes=10, width=32, depth=4):
    """بنية CNN بسيطة مع تدهور المساحة تدريجيًا."""
    x = keras.layers.Input(shape=input_shape)
    x = keras.layers.Rescaling(1.0 / 255.0)(x)

    for i in range(depth):
        filters = width * (2 ** i)
        x = conv_block(x, filters, stride=2 if i > 0 else 1, drop=0.1)

    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.4)(x)
    out = keras.layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=x, outputs=out)
    return model


model = build_cnn()
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# تحقّق من الأبعاد
probe = keras.Sequential([
    keras.layers.Input(shape=(96, 96, 3)),
    keras.layers.Conv2D(32, 3, padding="same"),
    keras.layers.MaxPooling2D(2),
])
print(probe.output_shape)   # النتيجة المتوقعة: (None, 48, 48, 32)
```

### توثيق الأبعاد في `summary()`

`model.summary()` يعرض شكل كل مُخرَج — استخدمه كمرجع دائم:

```
Model: "functional"
┌────────────────────────────────────┬───────────────────────────┬─────────┐
│ Layer (type)                       │ Output Shape              │ Param # │
├────────────────────────────────────┼───────────────────────────┼─────────┤
│ InputLayer                         │ (None, 96, 96, 3)         │       0 │
│ Rescaling                          │ (None, 96, 96, 3)         │       0 │
│ Conv2D                             │ (None, 96, 96, 32)        │   8,864 │
│ BatchNormalization                 │ (None, 96, 96, 32)        │     128 │
│ Activation                         │ (None, 96, 96, 32)        │       0 │
│ Dropout                            │ (None, 96, 96, 32)        │       0 │
│ Conv2D                             │ (None, 48, 48, 64)        │  18,496 │
└────────────────────────────────────┴───────────────────────────┴─────────┘
```

> **ملاحظة مهمة:** `BatchNormalization` يضيف معاملين **غير قابلين للتدريب** لكل قناة ($2C$). هذا هو السبب في ظهور 128 معاملًا لـ32 قناة. وقد شوهدت أخطاء تُحسب «معلمات» النموذج على هذا الأساس — لا تنسَ أن هذه لا تُحدَّث.


## 19.6 مقارنة معايير اختيار الطبقات

| القرار | الخيار A | الخيار B | معيار الاختيار |
|---|---|---|---|
| شكل الإخراج | `Flatten` | `GlobalAveragePooling2D` | الأولى: دقّة أعلى (مليونات معامل)، الثانية: خفيفة (آلاف) |
| الاختزال | `MaxPooling2D` | $Conv2D(strides=2)$ | الثانية تتعلّم الاختزال؛ الأولى أسرع |
| عمق المرشّح | 3×3 | 5×5 | 3×3 أوسع في الشبكة المكانية بنفس عدد المعاملات (بعمقين) |
| التمدّد | `dilation_rate=1` | `dilation_rate=2` | الثانية توسيع поле الرؤية في التجزئة |
| الالتفاف | `Conv2D` | `SeparableConv2D` | الثانية إذا كان عدد القنوات كبيرًا والقيود على الحواف ضيّقة |
| التطبيع | `BatchNormalization` | `GroupNormalization` | الثانية إذا كانت الدفعة صغيرة (< 16) |
| التحيز | `use_bias=True` | `use_bias=False` مع BN | الثانية مع BN (إزاحة BN تكفي) |

> **قاعدة:** في أيّ مقارنة، اسأل: «ما المعيار؟». «أدقّ» ليست معيارًا؛ «أدقّ بـ10 أضعاف معاملات أقلّ» هي معيار.

## 19.7 مثال محلول: تصنيف قطع المعدّات

مصنّف يميّز 4 أنواع من قطع المعدّات من صور 128×128. الدقّة على التحقّق 61% — ضعيفة.

**الخطوة 1 — احسب حجم الشبكة.** النموذج الأول: أربع طبقات `Conv2D(64, 3)` ثم `Flatten` ثم `Dense(128)`.
بعد أربع طبقات بـ`padding="same"` و`MaxPooling2D(2)`: $128\to 64\to 32\to 16\to 8$. إذًا $8\times 8\times 64 = 4,096$ عنصرًا ⇒ `Dense(128)` = 524 ألف معامل. ليست سيئة.

**الخطوة 2 — لكن هل البنية كافية؟** `Flatten` بعد خريطة 8×8 يحتفظ بمعلومات الموقع المكاني، بينما `GlobalAveragePooling2D` يلغيها.الخلاصة: المشكلة الحقيقية ليست في الطبقة الأخيرة.

**الخطوة 3 — القفزة إلى BN.** النموذج لم يحتوِ على `BatchNormalization`. الإضافات للقنوات (64 قناة، قيم مختلفة) تسبّب تدرّجات غير مستقرة.

**الخطوة 4 — البنية الجديدة.**

```python
import keras

def make_model():
    x = keras.Input(shape=(128, 128, 3))
    x = keras.layers.Rescaling(1.0 / 255.0)(x)

    # كتلة 1: استخراج الحواف
    x = keras.layers.Conv2D(32, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPooling2D(2)(x)          # 64

    # كتلة 2
    x = keras.layers.Conv2D(64, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPooling2D(2)(x)          # 32

    # كتلة 3
    x = keras.layers.Conv2D(128, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPooling2D(2)(x)          # 16

    x = keras.layers.GlobalAveragePooling2D()(x)  # 128
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.4)(x)
    out = keras.layers.Dense(4, activation="softmax")(x)
    return keras.Model(x, out)


model = make_model()
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

**الخطوة 5 — النتيجة.** الدقّة $61\% \to 84\%$. المعاملات انخفضت من 1.2 مليون إلى 320 ألف.

**الخطوة 6 — الفحص الأعمق.** بعد إضافة `BatchNormalization` وحده ارتفعت الدقّة إلى 78% — أي أنّ **75% من التحسّن جاء من BN**، و25% من `GlobalAveragePooling` والتسلسل.

> **الدرس المنهجي:** عند تشخيص ضعف نموذج، غيّر **عاملًا واحدًا في كل مرّة** واقرأ الأثر. تغيير ثلاثة عوامل دفعة واحدة يخبرك بالنتيجة ولا يخبرك بالسبب.

**الخطوة 7 — الخطوة التالية.** الآن وقد عولج الفرط، انتقل إلى **نقل المعرفة** (الفصل 21): `ResNet50` مدربة على ImageNet ستتجاوز الـ84% فورًا.

### حساب البارامترات يدويًّا والتحقّق

```python
import keras

# ─── 1. طبقة Conv2D واحدة: k²·C_in·C_out + C_out
inp = keras.Input((32, 32, 3))
conv = keras.layers.Conv2D(64, 3, padding="same", use_bias=False)
m1 = keras.Model(inp, conv(inp))
manual = 3 * 3 * 3 * 64
actual = m1.layers[-1].count_params()
print(f"manual = {manual}, actual = {actual}, equal = {manual == actual}")
# النتيجة المتوقعة: 1728 == 1728 -> True

# ─── 2. SeparableConv2D: depthwise + pointwise
sep = keras.layers.SeparableConv2D(64, 3, padding="same", use_bias=False)
m2 = keras.Model(inp, sep(inp))
depthwise = 3 * 3 * 3            # مرشّح لكل قناة مدخل
pointwise = 3 * 64               # 1×1 يخلط القنوات
manual_sep = depthwise + pointwise
actual_sep = m2.layers[-1].count_params()
print(f"manual_sep = {manual_sep}, actual = {actual_sep}")
# النتيجة المتوقعة: 219 == 219 (أقلّ من 1728 بـ 7.9×)

# ─── 3. DepthwiseConv2D
dw = keras.layers.DepthwiseConv2D(3, padding="same", use_bias=False)
m3 = keras.Model(inp, dw(inp))
manual_dw = 3 * 3 * 3
print(f"manual_dw = {manual_dw}, actual = {m3.layers[-1].count_params()}")
# النتيجة المتوقعة: 27 == 27 — رخيص جدًّا لكنه لا يخلط القنوات.
```

> **ملاحظة:** `SeparableConv2D` في Keras = `DepthwiseConv2D` ثم $Conv2D(1\times 1)$ — ولهذا معاملاته 219 لا 27. الالتفاف العميق وحده (27 معاملًا) لا يخلط القنوات أبدًا، فلا يُستخدم وحده إلا في حالات نادرة.

## 19.8 أخطاء شائعة في هذا الفصل

> **إنذار:** الخلط بين `padding="same"` و`"valid"` مع $strides=2$. مع `same` وخطوة 2، Keras يقسّم لأسفل $\Rightarrow 111$ لا 112. هذا الفرق الصغير يتراكم عبر الطبقات فينتج شكلًا غير متوقّع.

> **تحذير:** `Flatten` بعد شبكة عميقة. `Flatten` على خريطة $32\times 32\times 512 = 524,288$ عنصرًا ⇒ `Dense(1000)` = 524 مليون معامل. استخدم `GlobalAveragePooling2D`.

> **تنبيه:** `use_bias=True` مع `BatchNormalization`. طبقة BN تطبّع وتُزيح، فالتحيز الإضافي يصبح بلا فائدة (بل ضرر بسيط). اجعل `use_bias=False`.

> **قاعدة:** `DepthwiseConv2D` بأكثر من قناة واحدة بلا طبقة pointwise بعدها يعني أن **لا يمكن** خلط المعلومات بين القنوات. نماذج MobileNet دائمًا تضع $Conv2D(1\times 1)$ بعدها.

> **ملاحظة:** `SeparableConv2D` بديل لـ`Conv2D` وليس إضافة: لا تضعهما معًا ولا تتوقّع تحسّنًا.

> **تحذير:** `dilation_rate` مع `padding="same"` في Keras يحسب الحشو على أساس حجم المرشّح **الممدّد**، فيحافظ على الحجم. لكن مع $strides>1$ تنطبق القاعدة نفسها: التقريب لأسفل.

> **خطأ شائع:** الخلط بين `filters` و`kernel_size`: `Conv2D(32, 3)` يعني 32 مرشّحًا بحجم 3×3، وليس حجم 32.

## 19.9 تمارين

1. **حساب.** `Conv2D(64, 3, padding="valid")` على $64\times 64 \Rightarrow$ ما حجم المُخرَج؟ (المتوقع: 62×62×64.)
2. **حساب.** `Conv2D(64, 3, strides=2, padding="valid")` على 64×64؟ (المتوقع: 31×31×64.)
3. **حساب.** `Conv2D(32, 3, padding="same", dilation_rate=2)` على 56×56؟ (المتوقع: 56×56×32، والمرشّح يرى 5×5.)
4. **حساب.** `Conv2D(64, 5, padding="valid")` مقابل طبقتين `Conv2D(64, 3, padding="same")`: كم معاملًا وكم حقل رؤية؟ (المتوقع: $64\times 5\times 5\times 3 = 4,800$ معادل بـ5×5؛ مقابل طبقتين $64\times 3\times 3\times 3\times 2 = 3,456$ مع حقل رؤية 7×7 — أرخص وأوسع.)
5. **حساب.** `DepthwiseConv2D(3, depth_multiplier=2)` على 64 قناة: كم معاملًا؟ (المتوقع: $3\times3\times64\times2 = 1{,}152$.)
6. **حساب.** نفس الحالة بـ`SeparableConv2D(32, 3)`: كم معاملًا؟ (المتوقع: Depthwise $3\times3\times64 = 576$ + Pointwise $64\times32 = 2{,}048$ ⇒ 2,624.)
7. **برمجة.** ابنِ `Sequential` بـ`Conv2D` و`MaxPooling2D` وطباعة `output_shape` لكل طبقة. (المتوقع: تنصيف الأبعاد في كل مرّة.)
8. **برمجة.** قارن `Flatten` + `Dense(256)` مع `GlobalAveragePooling2D` + `Dense(256)` من حيث عدد المعاملات على خريطة 16×16×128. (المتوقع: 8.39 مليون مقابل 32,896 — أي 255 ضعفًا.)
9. **برمجة.** ابنِ كتلة `conv_block` مع خيار `use_norm` بال.True/False وقارن سرعة التقارب. (المتوقع: `BatchNormalization` يسرّع التقارب.)

> **ملاحظة:** في Keras 3 يمكن استخدام `keras.layers.BatchNormalization(synchronized=True)` عند التدريب على عدة GPUs:

10. **تحليل.** لماذا `GlobalAveragePooling2D` أفضل من `Flatten` عند النشر على الجوال؟ (المتوقع: عدد معاملات أقلّ بكثير ⇒ ذاكرة أقلّ واستدلال أسرع.)
11. **أخطئ عمدًا.** اجعل `Conv2D(64, 32, padding="same")` (بقي-size 32 لا 3). اشرح الناتج. (المتوقع: مرشّح $32\times 32 \Rightarrow$ معاملات هائلة: $64\times 32\times 32\times 3 = 196,608$ لكل طبقة، وحقل رؤية هائل.)
12. **تصميم.** صمّم بنية CNN لمصنّف 10 أصناف على صور 64×64، مع ذكر شكل كل طبقة وعدد المعاملات التقريبي. (المتوقع: ثلاث كتل مع تدهور $64\to 32\to 16\to 8$، ثم `GlobalAveragePooling2D` و`Dense`.)

## 19.10 ملخص
- `Dense` يسطّح مدخلاته؛ `Conv2D` يحافظ على البنية المكانية — وهذا مصدر كفاءته.
- المعادلة $\lfloor (H+2P-D(K-1)-1)/S \rfloor + 1$ تصف كل تحويل، واحسبها يدويًا لتتحقّق.
- `padding="same"` يحافظ على الحجم، `strides` يخفضه، `dilation_rate` يوسّع المجال، `groups` يقسّم القنوات.
- `DepthwiseConv2D` و`SeparableConv2D` يخفّضان المعاملات 8 أضعاف، مقابل فقد طفيف في التعبير.
- `GlobalAveragePooling2D` يختصر CNN بمعاملات أقلّ 40 ضعفًا من `Flatten`.
- `BatchNormalization` مع `use_bias=False` هو النمط القياسي في CNN.
- غيّر عاملًا واحدًا في كل تجربة لتعرف السبب لا النتيجة فقط.
- بعد معالجة الفرط، الخطوة التالية هي نقل المعرفة (الفصل 21).
