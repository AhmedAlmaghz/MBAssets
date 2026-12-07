# الفصل 6: الطبقات الأساسية: Dense والتنشيط والتسطيح

> **قصة مفتاحية:** طبقة `Dense(128)` تبدو بسيطة: «128 وحدة». لكن هذه العبارة تخفي مصفوفة وزن من 100,480 عددًا، ومتّجه تحيز من 128، وقرارًا حول دقّة عشرية. في هذا الفصل نفكّ الطبقة simplest جزءًا، ونكتشف أن «بسيط» و«ساذج» ليسا الشيء نفسه.

## أهداف الفصل
- [ ] تشريح `Dense` رياضيًا وحساب عدد معاملاتها
- [ ] فهم دور التحييز ولماذا لا يُحذف
- [ ] التمييز بين `Flatten` و`Reshape` و`GlobalAveragePooling`
- [ ] فهم آلية `Dropout` بالضبط ولماذا يُطبَّق بعد `Activation`
- [ ] اختيار `Dropout` أو `SpatialDropout` بالأساس
- [ ] بناء نموذج MLP كامل ومعلومة معاملاته

## 6.1 تشريح `Dense`

الطبقة الكثيفة تنفّذ التحويل الخطي:

$$z = Wx + b, \qquad a = f(z)$$

حيث:
- $W$ مصفوفة أوزان بشكل $(n_{in}, n_{out})$.
- $b$ متّجه تحيز بشكل $(n_{out},)$.
- $f$ دالة التنشيط (اختيارية).

### حساب عدد المعاملات

$$\#params = n_{in} \times n_{out} + n_{out}$$

مثال: `Dense(128)` على مُدخل من 784 خاصية:
$784 \times 128 + 128 = 100{,}480 + 128 = 100{,}608$... لا: $100{,}480$ وزنًا و$128$ تحيزًا = **100,608**؟ تصحيح: $784\times128 = 100{,}352$، فالمجموع $100{,}352 + 128 = 100{,}480$ معاملًا.

### لماذا التحييز ضروري؟

بدون $b$، تمرّ كل النقط عبر **نقطة الأصل**. عمليًا: لو كان classificateur يعتمد على "مجموع الخصائص أكبر من 5"، فلا يمكنه تصنيف نقطة bernilai 6 و-1 (مجموعها 5) على أنها مختلفة عن (3، 2) (مجموعها 5) — مع التحييز تصبح العتبة قابلة للنقل.

> **ملاحظة:** `use_bias=False` موجود في Keras لكنه نادر الاستخدام. إنه مفيد في طبقات واسعة داخل بنى مثل ResNet حيث يُطبَّق التطبيع لاحقًا، أو في الحسابات التي يجب أن تكون متمركزة على الصفر.


## 6.2 `Input` و`InputLayer`

```python
import keras

# الطريقة المستحسنة: Input
inputs = keras.Input(shape=(28, 28), name="image")

# المكافئ: InputLayer
model = keras.Sequential([
    keras.layers.InputLayer(shape=(28, 28), name="image"),
    keras.layers.Dense(10),
])
print(model.input_shape)   # (None, 28, 28)
```

| المعامل | المعنى |
|---|---|
| `shape` | شكل **عينة واحدة** (بلا بُعد الدفعة) |
| `batch_size` | إن حدّدته، ثبّت بُعد الدفعة |
| `dtype` | نوع البيانات المتوقّع |

> **نصيحة:** إن كنت ستُعطي `batch_size` ثابتًا، فكّر مرّتين: الح inflexible نموذج يقبل دفعة واحدة فقط، ويصعب معه الاختبار بـ batch=1. اتركه `None`.

## 6.3 التسطيح وإعادة التشكيل

### `Flatten`

```python
x = keras.layers.Flatten()(keras.Input((28, 28)))
print(x.shape)   # (None, 784)
```

`Flatten` يحوّل كل الأبعاد بعد بُعد الدفعة إلى بُعد واحد. **لا يضيف معلومات ولا يغيّرها** — ترتيب مسطّح فقط.

### `Reshape`

```python
x = keras.layers.Reshape((7, 7, 4))(keras.Input((196,)))
print(x.shape)   # (None, 7, 7, 4)
```

`Reshape`_changes البنية دون تغيير عدد العناصر. Unlike `Flatten`، يمكن أن يعيد ترتيب الأبعاد.

### `GlobalAveragePooling1D`

```python
x = keras.layers.GlobalAveragePooling1D()(keras.Input((100, 64)))
print(x.shape)   # (None, 64)
```

يحسب **متوسط كل محور زمني** لكل خاصية. الفرق الجوهري عن `Flatten`:

| الخاصية | `Flatten` | `GlobalAveragePooling1D` |
|---|---|---|
| المخرجات لكل عيّنة | 6400 قيمة | 64 قيمة |
| Losing positional info | يفقدها | يفقدها (لكن بتلخيص) |
| المعاملات في الطبقة التالية | كثير جدًا | قليل جدًا |
|Shield against overfitting | ضعيف | أقوى |

> **نصيحة:** في الشبكات العميقة، `GlobalAveragePooling` بدل `Flatten` يقلّل عدد المعاملات بأ orders of magnitude ويقلّل فرط التخصيص. كثير من البنى الحديثة (MobileNet، EfficientNet) تفعل ذلك عمدًا.

## 6.4 دوال التنشيط كطبقات

```python
import keras

# الطريقة المختصرة (مفضّلة)
x = keras.layers.Dense(64, activation="relu")(x)

# الطريقة الصريحة
x = keras.layers.Dense(64)(x)
x = keras.layers.Activation("relu")(x)
```

**لماذا نفضّل المختصرة؟** لأنها تجعل Network أضيق، وتُبقيDfGypi تطبيع التهيئة في مكان واحد. كما أن Keras يدمجها في الخلية نفسها، فلا تكلفة إضافية.

> **ملاحظة:** `keras.activations.get("relu")` تسترجع الدالة من اسمها، و`keras.activations.serialize` تفعل العكس — وهما مفيدتان عند بناء دوال خسارة أو طبقات مخصّصة تقبل اسم تنشيط كمعامل.

## 6.5 `Dropout`: ماذا يفعل بالضبط؟

### الآلية

أثناء التدريب، لكل وحدة في الطبقة، يُحذف **عنصرًا عشوائيًا** (العنصر يُصفر)Independently لكل عيّنة.

$$h_i' = \begin{cases} 0 & \text{باحتمال } p \\ \frac{h_i}{1-p} & \text{باحتمال } 1-p \end{cases}$$

**لماذا القسمة على $(1-p)$؟** للحفاظ على **المتوقّع** للناتج كما هو. بدونها لانكمش الخرج بنسبة $1-p$ في كل طبقة، وتراكميًا ينهار.

### لماذا بعد التنشيط وليس قبله؟

| الترتيب | النتيجة |
|---|---|
| `Dense` ← `Dropout` ← `Activation` | ينصح به Keras: الإسقاط يعمل على نواتج **بعد** التنشيط |
| `Dense` ← `Activation` ← `Dropout` | يماثل الأول عمليًا لأن ReLU  يقطع السالب |

القاعدة العملية في Keras: **ضع `Dropout` بعد التنشيط**.

### أثناء الاستدلال

الإسقاط **معطّل تمامًا** في `evaluate` و`predict`. Keras يستدعي الطبقات بـ `training=False` تلقائيًا في هاتين الحالتين. لهذا السبب:

- `model.evaluate` يعطي نتيجة **مستقرّة**.
- `model.predict` يعطي نفس النتيجة في كل مرة.

> **تحذير:** إن استدعيتَ الطبقات يدويًا داخل `training=True` فستحصل على مخرجات عشوائية. هذا سلوك صحيح، لكنه يربك من اعتاد على `predict`.

### `SpatialDropout`: الخطأ الشائع

```python
# أبعاد مربّعة (4D)
x = keras.layers.SpatialDropout2D(0.2)(x)

# أبعاد تسلسلية (3D)
x = keras.layers.SpatialDropout1D(0.2)(x)

# أبعاد مكانية (5D)
x = keras.layers.SpatialDropout3D(0.2)(x)
```

| | `Dropout` | `SpatialDropout2D` |
|---|---|---|
| ما يُسقَط | بكسلات متفرّقة | قنوات **كاملة** |
| الشكل `(B, H, W, C)` | عنصر عشوائي | قناة C كاملة لكل موضع |
| النتيجة | يكسر بنية الفضاء | يحذف خاصية بصرية كاملة |
| الاستخدام الصحيح | MLP (أبعاد متجهة) | CNN (أبعاد مكانية) |

> **نصيحة:** في CNN استخدم `SpatialDropout2D`، وضعه بعد كتلة الالتفاف والتجميع. `Dropout` العادي في CNN يُنتج "ثقب" في الصورة — أظهرت الأبحاث أنه يضرّ الأداء بدل أن ينفعه.

## 6.6 `Masking`: تعليم الشبكة ما يهمّ

```python
x = keras.layers.Masking(mask_value=0.0)(keras.Input((100, 64)))
```

`Masking` تعلّم الطبقات التالية أي المواضع صالحة. حين تدخل في LSTM أو Attention، تتجاهل المواضع المقنّعة بدل معالجتها كأنها بيانات حقيقية.

الفصل 16 و25 يتعمّقان في هذا. لكن الفكرة هنا: **بيانات متغيّرة الطول تحتاج قناعًا**.

## 6.7 الطبقات المخصّصة: الأساس

```python
import keras

class Scale(keras.layers.Layer):
    """يضرب الخرج في معامل قابل للتعلّم."""

    def __init__(self, init_scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.init_scale = init_scale

    def build(self, input_shape):
        self.scale = self.add_weight(
            name="scale",
            shape=(),
            initializer=keras.initializers.Constant(self.init_scale),
            trainable=True,
        )

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        return {**super().get_config(), "init_scale": self.init_scale}
```

### ثلاث قواعد في `keras.layers.Layer`

1. **أنشئ المتغيّرات في `build`** (أو `__init__` عبر `add_weight`).
2. **لا تنشئ متغيّرات في `call`** — ستُفقد عند الحفظ.
3. **نفّذ `get_config`** — بدونه لا يُحفظ النموذج.

> **نصيحة:** `keras.layers.Layer` هي نقطة التوسّع الحقيقية في Keras 3. حين تنتهي حدود المكتبة، لا تحتاج أن تكتب «إطار عمل» — تحتاج طبقات قليلة.

## 6.8 جدول حساب المعاملات

| البنية | الوصف | المعاملات |
|---|---|---|
| $Dense(784\to 128)$ | طبقة أولى على 784 | $100{,}480$ |
| $Dense(128\to 64)$ | طبقة ثانية | $8{,}256$ |
| $Dense(64\to 10)$ | رأس التصنيف | $650$ |
| **المجموع** | | **$109{,}386$** |
| `Dropout(0.2)` | إسقاط | $0$ |
| `Flatten` | تسطيح | $0$ |
| `BatchNormalization(128)` | تطبيع دفعة | $256$ (مقياس + انزياح) |

> **ملاحظة:** `BatchNormalization` يضيف معاملين لكل قناة: $\gamma$ و$\beta$. تُحسب على المحور الذي لا يشمل الدفعة.

## 6.9 مثال محلول: شبكة MLP بثلاث طبقات

```python
import keras
import numpy as np

def build_mlp(input_dim=784, hidden=(256, 128), n_classes=10, dropout=0.3):
    inputs = keras.Input(shape=(input_dim,), name="input")
    x = inputs
    for i, units in enumerate(hidden):
        x = keras.layers.Dense(units, activation="relu", name=f"dense_{i + 1}")(x)
        x = keras.layers.Dropout(dropout, name=f"drop_{i + 1}")(x)
    outputs = keras.layers.Dense(n_classes, name="logits")(x)
    model = keras.Model(inputs, outputs, name="mlp")
    return model


model = build_mlp()
model.summary(line_length=76)

# التحقّق اليدوي من المعاملات
expected = 784 * 256 + 256 + 256 * 128 + 128 + 128 * 10 + 10
print("المتوقّع يدويًا:", expected)
print("فعليًا          :", model.count_params())
assert expected == model.count_params()
```

**الناتج المتوقّع:**

```
Expected         : 217,226
Actual           : 217,226
```

## 6.10 الأخطاء الشائعة

> **خطأ 1 — `Flatten` على مُدخل مسطّح أصلًا.** العرض: $Input(shape=(784,))$ ثم `Flatten`. النتيجة: شكل `(None, 784)` بعد التسطيح (لا يضرّ)، لكن إن كان $Input(shape=(28,28))$ و`Flatten` مرّتين، فالمشكلة الحقيقية في مكان آخر. احسب Shapes دائمًا.

> **خطأ 2 — `Dropout` في CNN.** العرض: تدهور الأداء رغم «التنظيم». الحل: `SpatialDropout2D`.

> **خطأ 3 — إسقاط مفرط.** `Dropout(0.5)` على طبقة صغيرة يُبطئ التعلّم بشدّة دون فائدة. القاعدة: 0.1–0.3 للطبقات المخفيّة، 0.5 كحد أقصى قبل رأس التصنيف.

> **خطأ 4 — تطبيعيizing في `call`.** الحل: `build` أو `add_weight` في `__init__`.

> **خطأ 5 — نسيان `get_config`.** العرض: `Could not locate class 'Scale'` عند التحميل. الحل: نفّذ `get_config` وسجّل الطبقة.

> **خطأ 6 — توقّع أن `Dropout` يقلّل المعاملات.** لا: `Dropout` لا معاملات له إطلاقًا. `Dense` هو الذي يملك المعاملات.

> **خطأ 7 — `Flatten` قبل `Dense` في نموذج تصنيف صور كبير.** `Dense(1024)` على 150,528 مدخلًا = 154 مليون معامل. الحل: `GlobalAveragePooling2D` أو CNN.

## 6.11 تمارين

1. **احسب المعاملات.** احسب يدويًا معاملات: `Dense(50)` على 30 مدخلًا، `Dense(20)` على 50، `Dense(3)` على 20. (المتوقع: 1550 + 1020 + 63 = 2633.)

2. **اذكر `Dense` بلا تحيز.** كم معاملًا في `Dense(10)` على 5 مدخلات مع `use_bias=False`؟ وماذا يخسر النموذج؟ (المتوقع: 50 معاملًا فقط؛ يفقد القدرة على نقل حدّ القرار.)

3. **`Flatten` مقابل `GlobalAveragePooling`.** مُدخل `(None, 32, 32, 64)`. كم قيمة تُنتج كل عملية، وكم معاملًا تحتاج `Dense(10)` بعد كلٍّ منهما؟ (المتوقع: 65,536 قيمة $\to 655,370$ معاملًا؛ أو 64 قيمة $\to 650$ معاملًا.)

4. **قاعدة الإسقاط.** احسب التوقّع nomadic لخروج وحدة واحدة بعد `Dropout(0.25)`: كم احتمال أن تبقى؟ وما قيمتها المتوقّعة بعد القسمة على $1-p$؟ (المتوقع: 75% بقاء، ومتوقّع 1.0.)

5. **أين `Dropout`؟** أيّ ترتيب تختار بين $Dense\to Dropout\to Activation$ و$Dense\to Activation\to Dropout$؟ اشرح. (المتوقع: $Dense\to Activation\to Dropout$ هو الموصى به في Keras.)

6. **اختر الإسقاط.** ثلاثة طرائق: (أ) شبكة MLP على بيانات جدولية، (ب) CNN على صور، (ج) شبكة على تسلسلات زمنية. اختر نوع الإسقاط مع التبرير. (المتوقع: (أ) `Dropout`، (ب) `SpatialDropout2D`، (ج) `Dropout` أو `SpatialDropout1D`.)

7. **طبقة مخصّصة.** اكتب `keras.layers.Layer` اسمها `Shift` تُضيف متغيّرًا قابلًا للتعلّم إلى المُدخل. ثم احفظ النموذج وأعد تحميله. (المتوقع: `build` + `add_weight` + `get_config`؛ التحميل ينجح والقيم تُستعاد.)

8. **أين المتغيّر؟** عدّل `Shift` لتُنشئ المتغيّر داخل `call` بدل `build`، ثم أعد تشغيل التدريب. (المتوقع: المتغيّر يُستبدل في كل استدعاء، فلا يتعلّم — وهذا يوضّح أهمية `build`.)

9. **وسّع الشبكة.** أضف `BatchNormalization` بعد كل `Dense`، وأعد حساب المعاملات. (المتوقع: إضافة $2\times 256 + 2\times 128 = 768$ معاملًا.)

10. **قرار تصميم.** صمّم طبقة `Flatten` بديلة «محوّطة» تحتفظ بالمعلومات المكانية (مثل `Reshape` إلى (7,7,4)). أيّهما تختار ولماذا؟ (المتوقع: `Reshape`؛ `Flatten` يمحو الترتيب المكاني بينما `Reshape` يحافظ على بنيته.)

## 6.12 ملخص

- `Dense` = $Wx + b$، ومعاملاتها $n_{in}n_{out} + n_{out}$.
- `Flatten` يعيد ترتيبًا، `Reshape` يغيّر بنية، `GlobalAveragePooling` يلخّص ويقلّل المعاملات.
- `Dropout` يقسم على $1-p$ ليحافظ على التوقّع، وهو معطّل عند الاستدلال.
- في CNN استخدم `SpatialDropout2D` لا `Dropout`.
- `Masking` يعلّم الشبكة ما يهمّ في التسلسلات.
- الطبقات المخصّصة تحتاج `build` و`get_config` لتُحفظ.
