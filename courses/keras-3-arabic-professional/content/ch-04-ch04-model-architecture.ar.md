# الفصل 4: بنية النموذج: ثلاث طرق لتحديد الشبكة

> **قصة مفتاحية:** نموذج يعمل في دفتر Jupyter، لكن حفظه يفشل. السبب لم يكن خطأً في الشيفرة، بل في **البنية**: بُني النموذج بطريقة لا تحفظ نفسها. في هذا الفصل نختار طريقة البناء بعناية، لأن الطريقة نفسها تحدّد ما يمكنك فعله لاحقًا: الحفظ، والتصدير، وإعادة الاستخدام.

## أهداف الفصل
- [ ] التمييز بين الواجهات الثلاث: Functional وSequential وSubclassing
- [ ] اختيار الواجهة المناسبة لكل موقف
- [ ] إتقان بناء النماذج متعددة المدخلات والمخرجات
- [ ] فهم مشاركة الأوزان والفخّ الذي يحملها
- [ ] معرفة الثمن الذي تدفعه عند الوراثة الصريحة

## 4.1 ثلاث طرق، ثلاث قدرات

حين كتب François Chollet الفصل الأول من كتاب *Deep Learning with Python*، كان أمامه خيار: أن يقدّم Keras كواجهة واحدة أم كثلاث واجهات مختلفة. اختار الثانية — بحجّة أن القيود المفروضة على المستخدم يجب أن تعكس قيود ما يمكن فعله حقًا.

### المسح السريع

| المعيار | Sequential | Functional | Subclassing |
|---|---|---|---|
| سهولة الكتابة | الأعلى | متوسطة | الأدنى |
| مدخلات متعدّدة | ✗ | ✓ | ✓ |
| مخرجات متعدّدة | ✗ | ✓ | ✓ |
| فروع وتفرّعات | ✗ | ✓ | ✓ |
| مشاركة الأوزان | ✗ | ✓ | ✓ |
| حلقة تدريب مخصّصة | محدود | محدود | ✓ |
| حفظ `.keras` كاملًا | ✓ | ✓ | يحتاج `get_config` |
| تصدير سهل | ✓ | ✓ | يحتاج عملًا إضافيًّا |
| مناسب للبحث | ✗ | ✗ | ✓ |


## 4.2 الواجهة الأولى: Sequential

المتّسلسل يعني: طبقة بعد طبقة، دون فروع.

```python
import keras

model = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10),
])

model.summary()
```

**متى تستخدمه؟** حين تكون الشبكة خطّية سلسلة: طبقة تلي طبقة. هذا يغطّي Majority من شبكات الـ MLP البسيطة.

> **ملاحظة:** لا يمكن لـ Sequential إضافة مدخلين. إن حاولت تمرير قائمتين، ستحصل على خطأ. وهذا مقصود: الـ Sequential يجبرك على البساطة، وهي ميزة في المرحلة الأولى.

## 4.3 الواجهة الثانية: Functional — الأصل الحقيقي

في الـ Functional، كل طبقة **تُعطى مدخلات صريحة** وتُنتج **مخرجات مسمّاة**. ثم تجمع هذه المخرجات في `keras.Model`.

```python
import keras

inputs = keras.Input(shape=(784,), name="input_layer")
x = keras.layers.Dense(128, activation="relu")(inputs)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.Dense(64, activation="relu")(x)
outputs = keras.layers.Dense(10, name="output_layer")(x)

model = keras.Model(inputs=inputs, outputs=outputs)
```

لاحظ الفرق الجوهري: `(inputs)` بعد تعريف الطبقة. هذه هي **استدعاء الطبقة على مُدخل**. كل نداء يُنتج "عقدة" في الرسم البياني.

### لماذا هذه الواجهة هي «الأصل»؟

لأن Keras 3 نفسه مبني عليها. حين ترى `model.summary()` يعرض طبقات فيها `Connected to: ['input_layer']`، فأنت ترى لغة الرسم البياني مباشرة.

### الفرعين: حالة لا يستطيع Sequential التعبير عنها

```python
import keras

# مدخلان
img_in = keras.Input(shape=(32, 32, 3), name="image")
meta_in = keras.Input(shape=(5,), name="metadata")

# معالجة كل فرع
img_feat = keras.layers.Conv2D(16, 3, activation="relu")(img_in)
img_feat = keras.layers.GlobalAveragePooling2D()(img_feat)
meta_feat = keras.layers.Dense(16, activation="relu")(meta_in)

# الدمج
merged = keras.layers.Concatenate()([img_feat, meta_feat])
out = keras.layers.Dense(1, activation="sigmoid")(merged)

model = keras.Model(inputs=[img_in, meta_in], outputs=out)
```

### فرع واحد بمخرجين

```python
import keras

inputs = keras.Input(shape=(100,))
shared = keras.layers.Dense(64, activation="relu")(inputs)

head_a = keras.layers.Dense(3, activation="softmax", name="task_a")(shared)
head_b = keras.layers.Dense(1, activation="sigmoid", name="task_b")(shared)

model = keras.Model(inputs=inputs, outputs=[head_a, head_b])
```

### فخّ مشاركة الأوزان

هذا هو الفخّ الذي يوقع المبتدئين، وهو **مقصود** في التصميم:

```python
import keras

inputs = keras.Input(shape=(10,))
layer = keras.layers.Dense(8, activation="relu")

a = layer(inputs)   # نداء أول
b = layer(inputs)   # نداء ثانٍ — نفس الطبقة!

print(layer.weights[0].shape)   # (10, 8) — مصفوفة واحدة فقط
```

> **تحذير:** النداءان لطبقة واحدة **لا ينشئان طبقتين**. تتحمّل الطبقة نفسها الأوزان، وتُشارَك في المسارين. هذا هو معنى «مشاركة الأوزان» (weight sharing) — وهو بالضبط ما تحتاجه في الشبكات مثل Siamese. وإن أردت طبقتَين مستقلّتين، فعّل `layer_a = Dense(8)` و`layer_b = Dense(8)` منفصلتين.


## 4.4 الواجهة الثالثة: Subclassing

حين تحتاج منطقًا لا يمكن أن يصفه الرسم البياني — مثل حلقة تكرارية بمتغيّر، أو تمرير إضافي، أو تحكّم داخلي في التدرّج — Careersرث الصريح هو الحل.

```python
import keras

class MyModel(keras.Model):
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = keras.layers.Dense(units, activation="relu")
        self.dense2 = keras.layers.Dense(units, activation="relu")
        self.out = keras.layers.Dense(1)

    def call(self, x, training=False):
        # منطق مخصّص: Residual connection على مرحلتين
        h = self.dense1(x)
        h = self.dense2(h)
        return self.out(x + h)
```

### القاعدة الذهبية: أنشئ الطبقات في `__init__` لا في `call`

```python
# ✗ خطأ: إنشاء طبقة داخل call
def call(self, x):
    d = keras.layers.Dense(64)   # خطأ: طبقة جديدة في كل استدعاء!
    return d(x)

# ✓ صح: أنشئها مرة واحدة في __init__
def __init__(self):
    super().__init__()
    self.d = keras.layers.Dense(64)
```

لماذا؟ لأن الطبقات المنشأة في `call` **لا تُسجَّل** في النموذج: لا تظهر في `summary`، ولا تُحفظ مع الأوزان، ولا يعرف المُحسّن أن يحدّثها. النتيجة نموذج «يشتغل» ولا يتعلّم.

### بنية النموذج: `build` و`compute_output_shape`

```python
class ScaledDense(keras.layers.Layer):
    def __init__(self, units, scale=2.0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.scale = scale

    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer="glorot_uniform",
            trainable=True,
            name="kernel",
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs @ self.kernel * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units, "scale": self.scale})
        return config
```

> **ملاحظة:** `build()` تُستدعى مرّة واحدة عند أول تمرير، وتُنشئ الأوزان. و`get_config()` هي ما يسمح لـ Keras بإعادة بناء الطبقة عند التحميل — بدونها لا يمكن حفظ النموذج.

## 4.5 مقارنة تفصيلية: أيّهما تختار؟

| السؤال | إن كان جوابك «نعم» | اختر |
|---|---|---|
| هل أحتاج مدخلات متعدّدة أو مخرجات متعدّدة؟ | ✓ | Functional |
| هل أحتاج فروعًا أو مسارات متعدّدة؟ | ✓ | Functional |
| هل أريد أن أحفظ النموذج وأعيد تحميله بسهولة؟ | ✓ | Functional |
| هل أحتاج مشاركة أوزان عبر فروع؟ | ✓ | Functional |
| هل أحتاج حلقة تدريب مخصّصة أو خسرًا غير قياسي يتعلّم؟ | ✓ | Subclassing |
| هل أحتاج تمرير معلومات إضافية داخل `call`؟ | ✓ | Subclassing |
| هل هي شبكة خطّية بسيطة للتجربة السريعة؟ | ✓ | Sequential |

### التسلسل العملي الموصى به

1. **ابدأ بـ Sequential** للنموذج الأول: تعلّم الحركة بلا تعقيد.
2. **انتقل إلى Functional** فور حاجتك لتفرّع أو مدخلات متعدّدة — وهي الحالة الغالبة في المشاريع الحقيقية.
3. **لا تلجأ إلى Subclassing** إلا حين يعجز الرسم البياني عن تمثيل فكرتك، وعندها كافئ نفسك: هل تحقّقت من قابلية الحفظ والتسلسل (serialization)؟

> **قاعدة:** نموذج يمكن حفظه واستخدامه بعد عام أفضل من نموذج أدقّ بنصف نقطة مئوية ولا يمكن حفظه.

## 4.6 مثال محلول: نموذج متعدّد المهام

المطلوب: تصنيف المنتج إلى ثلاث فئات **و** تقدير سعره. المخرجان يتفرّعان من م مشترك.

```python
import keras

def build_model(input_dim=784, hidden=128):
    # ── الجذع المشترك
    inputs = keras.Input(shape=(input_dim,), name="input")
    x = keras.layers.Dense(hidden, activation="relu", name="shared_1")(inputs)
    x = keras.layers.BatchNormalization(name="bn_1")(x)
    x = keras.layers.Dropout(0.3, name="drop_1")(x)
    x = keras.layers.Dense(hidden // 2, activation="relu", name="shared_2")(x)

    # ── الرأسان
    cls = keras.layers.Dense(3, activation="softmax", name="category")(x)
    reg = keras.layers.Dense(1, name="price")(x)

    model = keras.Model(inputs=inputs, outputs=[cls, reg], name="multi_task")
    return model


model = build_model()
model.summary(line_length=78)
```

**التدريب:** كل مخرج يحتاج خسارته ومقياسه:

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss={
        "category": keras.losses.CategoricalCrossentropy(),
        "price": keras.losses.MeanSquaredError(),
    },
    metrics={
        "category": [keras.metrics.CategoricalAccuracy()],
        "price": [keras.metrics.MeanAbsoluteError()],
    },
)

history = model.fit(
    x_train, {"category": y_category, "price": y_price},
    epochs=10, batch_size=64, validation_split=0.2,
)
```

**ملاحظة مهمة:** عندما يكون المخرجان قاموسًا، يجب أن تكون مفاتيح القاموس **أسماء المخرجات** كما في `keras.Model(outputs=[cls, reg])` — وإلا أخطأ Keras في مطابقة الخسائر.

## 4.7 الأخطاء الشائعة

> **خطأ 1 — تمرير قائمة إلى Sequential.** العرض: `ValueError: The model expects a single input`. الحل: انتقل إلى Functional.

> **خطأ 2 — إنشاء طبقة داخل `call`.** العرض: النموذج لا يتعلّم؛ الخسارة ثابتة. الحل: أنشئ الطبقات في `__init__`.

> **خطأ 3 — توقّع مستقلّية النداء.** العرض: طبقتان seemed مستقلّتان لكنهما تتشاركان الأوزان. الحل: أنشئ كائنَي Dense منفصلين.

> **خطأ 4 — نسيان `get_config`.** العرض: `ValueError: Could not locate class 'MyLayer'`. الحل: نفّذ `get_config` وسجّل الطبقة بـ `@keras.saving.register_keras_serializable(package="MyPkg")`.

> **خطأ 5 — خلط المفتاح والقيمة في `fit` مع مخرجات قائمة.** العرض: `KeyError: 'category'`. الحل: استخدم قاموسًا بمفاتيح تطابق أسماء المخرجات.

> **خطأ 6 — بناء النموذج قبل ضبط الواجهة الخلفية.** الحل: اضبط `KERAS_BACKEND` قبل استيراد وبناء أي نموذج.

## 4.8 تمارين

1. **أيّ واجهة؟** صف ثلاث مهام: (أ) مصنّف بايثون بسيط على جدول، (ب) شبكة تحلّل صورًا مع بيانات وصفية، (ج) نموذج يتعلّم عمق الشبكة يدويًا. اختر الواجهة مع التبرير. (المتوقع: (أ) Sequential أو Functional مع Dense، (ب) Functional، (ج) Subclassing.)

2. **Sequential إلى Functional.** أعد كتابة النموذج التالي بـ Functional، ثم أضف طبقة `Dense(32)` بعد الإخراج مباشرةً ( rama جديدة ). (المتوقع: تقسيم الشبكة إلى فرعين ثم `Concatenate`؛ لا يمكن وضع طبقة بعد الإخراج في Sequential.)

3. **فخّ المشاركة.** شغّل:
   ```python
   inputs = keras.Input(shape=(10,))
   d = keras.layers.Dense(8)
   a = d(inputs); b = d(inputs)
   print(len(d.weights))
   ```
   اشرح لماذا النتيجة واحدة، ثم اصنع نسختين مستقلّتين. (المتوقع: مصفوفة واحدة؛ استدعاء `Dense(8)` مرّتين ينتج كائنين منفصلين.)

4. **معلومة إضافية.** اكتب طبقة تأخذ `call(self, x, extra=None)` وتُضيف `extra` إلى الناتج. ثم اربطها بنموذج Functional يمرّر `extra` من `fit`. (المتوقع: `call` بمعاملين إضافيين؛ مرّر عبر `call` مخصّص أو اربطها داخل `Model` بتمرير القيم.)

5. **مخرجان.** ابنِ نموذجًا يخرج (أ) احتمالات 4 فئات، (ب) قيمة انحدار واحدة، من جذع مشترك، ثم اكتب `compile` المناسب. (المتوقع: `loss` و`metrics` قاموسان بمفتاحين.)

6. **معلموذج مخصّص.** اكتب `keras.layers.Layer` تحسب متوسط آخر محور بمعامل `axis`، مع `get_config` صحيح. ثم احفظ النموذج وأعد تحميله وتأكّد تطابق المخرجات. (المتوقع: `get_config` يعيد `axis`؛ بعد التحميل تعطي المخرجات نفسها.)

7. **تشخيص.** هذا النموذج لا تتغيّر أوزانه:
   ```python
   class Bad(keras.Model):
       def __init__(self):
           super().__init__()
       def call(self, x):
           x = keras.layers.Dense(64, activation="relu")(x)
           return keras.layers.Dense(1)(x)
   ```
   اشرح الخطأ وصحّحه. (المتوقع: الطبقات تُنشأ في `call` فتُستبدل كل استدعاء؛ الحل: نقلها إلى `__init__`.)

8. **قرار معماري.** صمّم بنية لنموذج يقبل: صورة (224×224×3)، وسجلّ مشتريات متغيّر الطول، وسمات المستخدم. صف المداخل والمخرجات وطريقة الدمج. (المتوقع: ثلاثة `Input`، مسار لكل فرع، `Concatenate`، ورأسان.)

9. **جدول مقارنة خاص.** أنشئ جدولًا يقارن الواجهات الثلاث من حيث: هل يمكن حفظه ثم إعادة استخدامه في تطبيق آخر؟ (المتوقع: Functional الأسهل، Sequential مقبول، Subclassing يحتاج تسجيل الطبقة و`get_config`.)

10. **تدريب مخصّص.** اشرح لماذا قد تحتاج Subclassing لتدريب نموذج بأوزان مقيّدة (مثل `constraint`): أين تكتب القيد؟ (المتوقع: في `call` بعد الحساب، قبل الإخراج، بقصّ التدرّجات بـ `keras.ops.clip` أو تطبيق القيد على المتغيّر.)

## 4.9 ملخص

- ثلاث واجهات: Sequential للبساطة، Functional للقوة والوضوح، Subclassing للحرية القصوى.
- الـ Functional هو جوهر Keras 3: كل طبقة نداء على مُدخل، والمخرجات تُجمَع.
- نداء الطبقة مرّتين = مشاركة الأوزان، لا طبقتان.
- في Subclassing: الطبقات في `__init__`، و`get_config` شرط الحفظ.
- ابدأ بـ Functional ما لم تكن هناك حاجة حقيقية لحرية غير مقيّدة.
