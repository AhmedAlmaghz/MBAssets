# الفصل 34: الطبقات والنماذج المخصّصة

> **قصة مفتاحية:** باحث يبني بنية جديدة تُطبّق على الميزات تحويلًا لم يُسبق له مثيل. `Dense` و`Conv2D` لا تكفي. في Keras 3، الحلّ ليس نسخ الشيفرة وتعديلها، بل **بناء طبقة مخصّصة** — صنف يرث من `keras.layers.Layer` ويُعرّف أوزانه وحسابه. هذا الفصل هو دليل بناء الطبقات والنماذج المخصّصة، وهو ما يفصل بين من يستخدم Keras ومن يبني عليه.

## أهداف الفصل
- [ ] تبني طبقة مخصّصة ترث من `keras.layers.Layer`
- [ ] تفهم دور `build()` و`call()` و`get_config()`
- [ ] تبني نموذجًا مخصّصًا يرث من `keras.Model`
- [ ] تُطبّق تدرّجًا مخصّصًا في `train_step`
- [ ] تُحفظ وتُحمّل طبقة مخصّصة في ملف `.keras`
- [ ] تعرف حدود الطبقات المخصّصة ومتى تُستخدم

## 34.1 دورة حياة الطبقة المخصّصة


كلّ طبقة مخصّصة تمرّ بخمس مراحل:

1. **`__init__(...)`** — يُخزّن الإعدادات (لا يُنشئ الأوزان بعد).
2. **`build(input_shape)`** — يُنشئ الأوزان مرة واحدة.
3. **`call(inputs)`** — الحساب الفعليّ (المسار الأماميّ).
4. **`get_config()`** — يُعيد قاموسًا يصف الطبقة (للحفظ).
5. **`from_config(config)`** — يُعيد بناء الطبقة من القاموس (للتحميل).

> **قاعدة جوهرية:** الأوزان تُنشأ في `build()` لا في `__init__()`. السبب: الشكل النهائيّ للمُدخل لا يُعرف في `__init__`، وبناء الأوزان مبكّرًا يُفشل الحفظ والتحميل.

## 34.2 طبقة مخصّصة بسيطة

فيما يلي طبقة تُطبّق تحويلًا خطّيًّا مخصّصًا:

```python
import keras

@keras.saving.register_keras_serializable(package="book")
class MyDense(keras.layers.Layer):
    """طبقة خطّيّة مخصّصة: out = activation(W @ x + b)."""

    def __init__(self, units, activation=None, **kwargs):
        # نُخزّن الإعدادات فقط — لا أوزان هنا
        super().__init__(**kwargs)
        self.units = units
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        # يُنشئ الأوزان مرة واحدة، بحسب شكل المُدخل
        last_dim = input_shape[-1]
        self.w = self.add_weight(
            name="kernel",
            shape=(last_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)   # يُخبر Keras أنّ الطبقة بُنيت

    def call(self, inputs):
        # المسار الأماميّ
        return self.activation(inputs @ self.w + self.b)

    def get_config(self):
        # يُصفّ الطبقة للحفظ
        config = super().get_config()
        config.update({"units": self.units,
                       "activation": keras.activations.serialize(self.activation)})
        return config

# استخدامها
layer = MyDense(32, activation="relu")
out = layer(keras.ops.ones((4, 16)))
# النتيجة المتوقعة: شكل (4, 32).
```

## 34.3 نموذج مخصّص بخطوة تدريب مخصّصة

فيما يلي نموذج VAE مبسّط بخطوة تدريب مخصّصة:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

@keras.saving.register_keras_serializable(package="book")
class MyModel(keras.Model):
    """نموذج بخطوة تدريب مخصّصة (تدرّج يدويّ)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = keras.layers.Dense(32, activation="relu")
        self.dense2 = keras.layers.Dense(1)

    def call(self, inputs):
        x = self.dense1(inputs)
        return self.dense2(x)

    def train_step(self, data):
        x, y = data
        # Keras 3 لا يوحّد شريط التدرّج بين المحرّكات: نأخذه من المحرّك النشط.
        # (TensorFlow: tf.GradientTape · PyTorch: torch.enable_grad + backward)
        import tensorflow as tf
        with keras.name_scope("custom_train"):
            with tf.GradientTape() as tape:
                y_pred = self(x, training=True)
                loss = self.compute_loss(x=x, y=y, y_pred=y_pred)
            grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        # تحديث المقاييس وبناؤها قبل قراءة النتائج (تتجنّب «لم تُبنَ بعد»)
        self.update_metrics(y, y_pred)
        return {m.name: m.result() for m in self.metrics}

# استخدامها
model = MyModel()
x = np.random.rand(200, 8).astype("float32")
y = np.random.rand(200, 1).astype("float32")
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse",
              metrics=["mae"])
model.fit(x, y, epochs=5, batch_size=32, verbose=0)
# النتيجة المتوقعة: خسارة MSE تنخفض بمرور الدورات.
```

> **تحذير مهم:** Keras 3 **لا** يوحّد شريط التدرّج. لا وجود لـ`keras.GradientTape`؛ كل محرّك له آلية: `tf.GradientTape` في TensorFlow، و`torch.enable_grad` مع `loss.backward()` في PyTorch، و`jax.grad` في JAX. لذلك أي حلقة تدريب يدوية تلزمها أسطر خاصة بالمحرّك — وهذا سبب كافٍ لتفضيل `model.fit()` ما لم تكن تحتاج تحكّمًا فعليًّا.

## 34.4 الحفظ والتحميل

الطبقة المخصّصة تُحفظ في ملف `.keras` مع النموذج. عند التحميل، نُمرّرها في `custom_objects`:

```python
import keras
import numpy as np

# نموذج بسيط يحوي الطبقة المخصّصة MyDense
model = keras.Sequential([
    keras.Input(shape=(16,)),
    MyDense(32, activation="relu"),
    MyDense(1),
])
model.compile(optimizer="adam", loss="mse")
model.fit(np.random.rand(64, 16).astype("float32"),
          np.random.rand(64, 1).astype("float32"),
          epochs=1, batch_size=16, verbose=0)

# الحفظ
model.save("my_model.keras")

# التحميل — نُمرّر الطبقة المخصّصة في custom_objects
loaded = keras.saving.load_model("my_model.keras",
                                 custom_objects={"MyDense": MyDense})
print(type(loaded.layers[1]).__name__)   # النتيجة المتوقعة: MyDense
```

> **تنبيه:** بلا `custom_objects`، التحميل يُفشل بالطبقة المخصّصة. راجع الفصل 35 لشرح الحفظ.

## 34.5 مثال محلول: طبقة انتباه مخصّصة

**المهمة:** طبقة تُطبّق انتباهًا بسيطًا على تسلسل، وهي غير موجودة في Keras القياسيّة بهذا الشكل.

**الخطوة 1 — التصميم.** الطبقة تأخذ تسلسلًا `(batch, T, d)` وتُعطي `(batch, d)` — تجميع موزون.

**الخطوة 2 — البناء.**

```python
import keras

class AttentionPooling(keras.layers.Layer):
    """تجميع موزون على تسلسل: (batch, T, d) → (batch, d)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        # وزن واحد لكلّ بُعد ميزة
        self.w = self.add_weight(
            name="attn_weights",
            shape=(input_shape[-1],),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        # مُعاملات الانتباه: (batch, T)
        scores = keras.ops.sum(inputs * self.w, axis=-1)
        attn = keras.ops.softmax(scores, axis=-1)
        # التجميع: (batch, d)
        return keras.ops.sum(inputs * attn[..., None], axis=1)

    def get_config(self):
        return super().get_config()

# استخدامها
x = keras.ops.ones((4, 10, 16))
out = AttentionPooling()(x)
# النتيجة المتوقعة: شكل (4, 16).
```

**الخطوة 3 — الحفظ والتحميل.** الطبقة تُحفظ وتُحمَّل مع النموذج.

**الخطوة 4 — التحقّق.** طباعة الشكل والتأكّد من أنّ الطبقة قابلة للتدريب.

## 34.6 الطبقات المخصّصة: متى تستخدمها

| الحالة | الحلّ |
|---|---|
| تحويل جديد على الميزات | طبقة مخصّصة |
| خطوة تدريب بخسارة مركّبة | نموذج مخصّص مع `train_step` |
| تضمين شكل مُدخل ديناميكيّ | طبقة مخصّصة مع `compute_output_shape` |
| تحويل قياسيّ (تطبيع، تضمين) | الطبقات الجاهزة |
| تجميع بسيط | `GlobalAveragePooling1D` |

> **قاعدة:** لا تبنِ طبقة مخصّصة إن وُجدت طبقة جاهزة تعطي نفس النتيجة — الطبقات الجاهزة مُختبرة ومُحسَّنة.

## 34.7 الطبقات التي تُدعم القناع (Masking)

عندما تعمل طبقتك على تسلسلات ذات أطوال مختلفة، يجب أن تُدعم القناع — وإلّا تُعالج الأصفار كأنّها بيانات. Keras 3 تُمرّر القناع عبر `mask` في `call()`:

```python
import keras

class MaskedPooling(keras.layers.Layer):
    """تجميع موزون يتجاهل الخطوات المُموّهة."""

    def build(self, input_shape):
        self.w = self.add_weight(
            name="pool_weights",
            shape=(input_shape[-1],),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.supports_masking = True      # يُخبر Keras أنّ الطبقة تُدعم القناع

    def call(self, inputs, mask=None):
        scores = keras.ops.sum(inputs * self.w, axis=-1)   # (B, T)
        if mask is not None:
            # القناع: False للخطوات المُموّهة — نُخفيها
            scores = keras.ops.where(mask, scores,
                                     keras.ops.full(keras.ops.shape(scores), -1e9))
        attn = keras.ops.softmax(scores, axis=-1)
        return keras.ops.sum(inputs * attn[..., None], axis=1)

    def get_config(self):
        return super().get_config()

# استخدامها بعد Masking
inp = keras.Input(shape=(20, 16))
x = keras.layers.Masking(mask_value=0.0)(inp)
out = MaskedPooling()(x)
model = keras.Model(inp, out)
# النتيجة المتوقعة: التجميع يتجاهل الخطوات المُحشوّة بالأصفار.
```

> **قاعدة:** `supports_masking = True` لا يُنفّذ القناع — بل يُخبر Keras أنّ الطبقة **تقبل** قناعًا. التنفيذ الفعليّ في `call()`.

## 34.8 حساب شكل المُخرَج

`compute_output_shape` يُخبر Keras كيف يُحسب شكل المُخرَج قبل التنفيذ — وهو ضروريّ عند بناء الرسم البيانيّ:

```python
import keras

class MyReshape(keras.layers.Layer):
    """إعادة تشكيل بحجم مُحدَّد."""

    def __init__(self, target_shape, **kwargs):
        super().__init__(**kwargs)
        self.target_shape = tuple(target_shape)

    def call(self, inputs):
        return keras.ops.reshape(inputs, (-1,) + self.target_shape)

    def compute_output_shape(self, input_shape):
        return (input_shape[0],) + self.target_shape

    def get_config(self):
        return {**super().get_config(), "target_shape": self.target_shape}

layer = MyReshape((4, 4))
out = layer(keras.ops.ones((2, 16)))
# النتيجة المتوقعة: شكل (2, 4, 4).
```

## 34.9 اختبار الطبقة المخصّصة

الطبقة المخصّصة تُختبر مثل أيّ شيفرة — بثلاثة اختبارات: الشكل، التدرّج، والحفظ:

```python
import keras
import numpy as np

def test_shape():
    """الطبقة تُعطي شكلًا صحيحًا."""
    layer = MyDense(32, activation="relu")
    out = layer(keras.ops.ones((4, 16)))
    assert out.shape == (4, 32)

def test_gradient_flows():
    """التدرّج يمرّ عبر الأوزان."""
    layer = MyDense(8)
    x = keras.ops.ones((4, 16))
    import tensorflow as tf          # شريط التدرّج من المحرّك النشط
    with tf.GradientTape() as tape:
        layer.build(x.shape)
        y = layer(x)
        loss = keras.ops.mean(keras.ops.square(y))
    grads = tape.gradient(loss, layer.trainable_weights)
    assert all(g is not None for g in grads)

def test_save_load():
    """الطبقة تُحفَظ وتُحمَّل."""
    model = keras.Sequential([keras.Input(shape=(16,)), MyDense(8)])
    model.save("test_layer.keras")
    m2 = keras.saving.load_model("test_layer.keras",
                                 custom_objects={"MyDense": MyDense})
    n_custom = sum(isinstance(l, MyDense) for l in m2.layers)
    assert n_custom == 1

test_shape()
test_gradient_flows()
test_save_load()
# النتيجة المتوقعة: الاختبارات الثلاثة تنجح.
```

> **نصيحة:** اختبار `test_gradient_flows` هو أوّل دفاع ضدّ الخطأ الصامت: طبقة بلا تدرّج لا تُدرَّب ولا تُعطي خطأ.

## 34.10 أخطاء شائعة في هذا الفصل

> **إنذار:** إنشاء الأوزان في `__init__`. النتيجة: الطبقة تُفشل في الحفظ والتحميل. الأوزان تُنشأ في `build()`.

> **تحذير:** إسقاط `get_config()`. النتيجة: الطبقة لا تُحفظ في ملف `.keras`، أو تُحمَّل بالإعدادات الافتراضيّة.

> **تنبيه:** نسيان نداء `super().build(input_shape)`. النتيجة: Keras لا يعرف أنّ الطبقة بُنيت، فلا يُنشئ الأوزان في الوقت المناسب.

> **ملاحظة:** استخدام `tf.*` في طبقة مخصّصة. هذا يربط الكود بمحرّك واحد — استخدم `keras.ops` للعمل على المحرّكات الثلاثة.

> **قاعدة:** الطبقة المخصّصة يجب أن تُدرَّب — راجع `model.summary(show_trainable=True)` بعد البناء.

> **تحذير:** استخدام `keras.layers.Layer` لنموذج له خطوة تدريب. نموذج بخطوة تدريب يرث من `keras.Model`.

## 34.11 تمارين

1. **برمجة.** ابنِ طبقة `MyDense` وطبّقها على أوتور `(4, 16)` واطبع الشكل. (المتوقع: `(4, 32)` مع `units=32`.)
2. **برمجة.** طبّق `get_config()` على طبقة `MyDense` واطبع القاموس. (المتوقع: قاموس يحتوي `units` و`activation`.)
3. **برمجة.** احفظ نموذجًا بطبقة `MyDense` في `.keras` ثم حمّله بـ `custom_objects`. (المتوقع: التحميل ينجح.)
4. **إصلاح خطأ.** الكود التالي يُفشل في الحفظ:
   ```python
   class MyLayer(keras.layers.Layer):
       def __init__(self, units):
           super().__init__()
           self.w = self.add_weight(shape=(units, units), initializer="ones")
   ```
   (المتوقع: الأوزان تُنشأ في `__init__` — يجب نقلها إلى `build`.)
5. **برمجة.** ابنِ طبقة تجميع موزون وطبّقها على تسلسل `(4, 10, 16)`. (المتوقع: `(4, 16)`.)
6. **برمجة.** قارن زمن الحساب بين طبقة جاهزة وطبقة مخصّصة تعطي نفس النتيجة. (المتوقع: الطبقة الجاهزة أسرع — لأنّها مُحسَّنة.)
7. **تحليل.** لماذا `build()` يُستدعى مرة واحدة لا في كلّ نداء `call()`؟ (المتوقع: لأنّ الأوزان تُنشأ مرة واحدة، وإنشاء كلّ نداء يُفشل الحفظ والتدريب.)
8. **تصميم.** طبقة تُطبّق تحويلًا على تسلسل مع قناع. أيّ توقيع `call()`؟ (المتوقع: `call(self, inputs, mask=None)` — وتفحص القناع إذا وُجد.)
9. **برمجة.** طبّق `compute_output_shape` على طبقة `MyDense`. (المتوقع: الشكل المُخرَج يُحسب من شكل المُدخل.)
10. **تصميم.** طبقة تُطبّق انتباهًا على تسلسل ببنية متعدّدة الرؤوس. أيّ بنية؟ (المتوقع: طابق `MultiHeadAttention` من Keras، أو ابنِ نسخة مخصّصة.)
11. **برمجة.** طبّق نموذجًا بخطوة تدريب مخصّصة على بيانات مُصنّعة. (المتوقع: خسارة تنخفض.)
12. **تحليل.** لماذا `keras.ops` بدل `tf.*` في طبقة مخصّصة؟ (المتوقع: للعمل على المحرّكات الثلاثة — والكود ينقل بين TensorFlow وJAX وPyTorch.)

## 34.12 ملخص
- الطبقة المخصّصة ترث من `keras.layers.Layer` وتُعرّف `build()` و`call()` و`get_config()`.
- الأوزان تُنشأ في `build()` لا في `__init__`.
- `get_config()` يُصفّ الطبقة للحفظ، و`from_config()` يُعيد بناءها.
- النموذج المخصّص يرث من `keras.Model` ويُعيد تعريف `train_step` للخسارة المركّبة.
- `keras.ops` تُستخدم في الطبقات المخصّصة للعمل على المحرّكات الثلاثة.
- `custom_objects` تُمرَّر في التحميل للطبقات المخصّصة.
