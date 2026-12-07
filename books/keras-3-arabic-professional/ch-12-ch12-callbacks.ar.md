# الفصل 12: الـ Callbacks: أتمتة دورة التدريب

> **قصة مفتاحية:** كانت هناك سبع حقبات متبقّية في تجربة نموذج كشف الاحتيال، وكان فريق التعلّم العميق قد أغلق أجهزةه وذهب لينام. استيقظوا على الإشعار بأن "الخسارة صارت `NaN` في الحقبة الرابعة" — لكن الملف الذي أعدّوه لتسلّمه للعملاء في الصباح لم يكن موجودًا أصلًا. الفكرة التي خلّصت الفريق لاحقًا: التدرّج الذي يمرّ به نموذجك خلال ساعات من التدريب هو **بيانات**، لا مجرّد أرقام تمرّ في الذاكرة. ولمن يقرأ هذه البيانات ويقرّر بناءً عليها، تحتاج آلية. هذه الآلية اسمها `Callback`.

## أهداف الفصل

- [ ] استيعاب دورة حياة الـ`Callback` في Keras 3 وترتيب نداءات الخطّافات بدقّة، بما في ذلك مفارقة التحقّق الذي يستدعي خطّافات `on_test_*`.
- [ ] استخدام `EarlyStopping` بإتقان: اختيار `monitor` و`patience` و`min_delta` و`mode` و`baseline` و`start_from_epoch` و`restore_best_weights`.
- [ ] التمييز بين ملف `.keras` (نموذج كامل) وملف `.weights.h5` (أوزان فقط)، ومتى يكون كلٌّ منهما هو الأداة الصحيحة.
- [ ] ضبط `ReduceLROnPlateau` وفهم تعارضه مع جداول معدّل التعلّم الساكنة.
- [ ] قراءة مخرجات `TensorBoard` وربطها بما تعنيه عمليًّا.
- [ ] كتابة صنف `keras.callbacks.Callback` مخصّص، والتحكّم في معدّل التعلّم والحفظ من داخله.
- [ ] فهم ترتيب تنفيذ الاستدعاءات المتعدّدة، وإدارة حالة الـcallback وإعادة الإنتاج.

## 12.1 دورة حياة الـCallback: من `on_train_begin` إلى `on_train_end`

الـ`Callback` في Keras 3 ليس واجهة واحدة بل **شبكة خطّافات** (hooks) تُستدعى في مواضع محدّدة من دورة الحياة. القائمة الكاملة:

| الخطّاف | متى يُستدعى | ماذا يحمل `logs` |
|---|---|---|
| `on_train_begin` | مرّة واحدة قبل أول حقبة | لا شيء |
| `on_epoch_begin` | قبل بدء كل حقبة | لا شيء (فارغ عمليًّا) |
| `on_train_batch_begin` | قبل كل دفعة تدريب | لا شيء |
| `on_train_batch_end` | بعد كل دفعة تدريب | مقاييس مجمَّعة حتى هذه اللحظة |
| `on_test_begin` | قبل التحقّق (أو `evaluate`) | لا شيء |
| `on_test_batch_begin` / `on_test_batch_end` | قبل/بعد كل دفعة تحقّق | مقاييس مجمَّعة |
| `on_test_end` | بعد انتهاء التحقّق | ناتج آخر دفعة |
| `on_epoch_end` | **بعد** الحقبة وبعد التحقّق | `loss`, `accuracy`, `val_loss`, `val_accuracy` ... |
| `on_train_end` | بعد آخر حقبة | ناتج `on_epoch_end` الأخير |
| `on_predict_begin` / `on_predict_batch_begin` / `on_predict_batch_end` / `on_predict_end` | في `predict()` | حسب السياق |

### الترتيب الفعلي — وهو أدقّ ممّا يبدو

هذا هو التسلسل الذي ينفّذه حلقة التدريب في Keras 3.15.1 (تحقّقنا منه عمليًّا):

```
on_train_begin
└── لكل حقبة:
    ├── on_epoch_begin(epoch)
    │   └── لكل دفعة: on_train_batch_begin(b) → on_train_batch_end(b)
    ├── on_test_begin → on_test_batch_begin/end → on_test_end   ← التحقّق داخل fit
    └── on_epoch_end(epoch, logs)      ← تحوي val_* لأن التحقّق انتهى قبلها
on_train_end
```


ثلاث ملاحظات مهمّة هنا:

1. **التحقّق داخل `fit` يستدعي خطّافات `on_test_*`، لا `on_epoch_*`.** هذا وقائع بصريّ: حين تمرّ `on_test_begin` أثناء التدريب فأنت في مرحلة تحقّق لا في مرحلة حقبة جديدة.
2. **`on_epoch_end` يُستدعى بعد التحقّق.** لهذا يحتوي `logs` على `val_loss` و`val_accuracy` إلى جانب `loss` و`accuracy`. لو استُدعي قبل التحقّق لما وجد `val_*` أصلًا.
3. **`on_train_end` هو الأخير دائمًا**، وهو المكان الذي تستعيد فيه `EarlyStopping` أفضل الأوزان.

> **ملاحظة:** `logs` في `on_epoch_begin` **فارغ**. كثير من المبتدئين يكتبون `logs["loss"]` هناك فيتسبّب `KeyError`. القيمة لا تُعرف إلا في `on_epoch_end`.

### كيف تصل إلى النموذج؟ `self.model`

في Keras 3، `self.model` في داخل الـcallback هو **خاصية** (property) تُعيد النموذج الذي أرفقته Keras بك. الخاصية ليست مجرّد اختصار: هي تتولّى فكّ غلاف `DistributedDataParallel` في PyTorch، وفي واجهة JAX تُجبر مزامنة حالة النموذج (`jax_state_sync`) قبل أن تقرأ أي وزن — وهو ما يمنع قراءة أوزان قديمة في وسط الحقبة.

التقليدان القديمان `set_model(model)` و`set_params(params)` ما زالا موجودين في Keras 3.15.1 كأنابيب داخلية تستدعيهما `CallbackList` على كل استدعاء، لكن عقدك مع الكود هو ببساطة: **اقرأ `self.model`، ولا تستدعِ `set_model` بنفسك أبدًا**. الاستدعاء اليدوي يستبدل مرجع النموذج داخل الـcallback بلا سبب مشروع، ويكسر ما هو مخصّص لـTensorBoard و`ModelCheckpoint`.

### مثال أول: تتبع بسيط

```python
import numpy as np
import keras

# نجمع سجلًا لكل دفعة، لنرى متى تُستدعى الخطّافات فعليًّا
class BatchLogger(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.records = []

    def on_train_batch_end(self, batch, logs=None):
        # logs هنا يحمل المقاييس المجمَّعة حتى الدفعة الحالية
        self.records.append((batch, float(logs["loss"])))
        if batch == 0:
            print("دفعة 0: الخسارة =", float(logs["loss"]))


model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")

x = np.random.default_rng(0).standard_normal((64, 8)).astype("float32")
y = (x[:, 0] * 2.0).astype("float32")

logger = BatchLogger()
history = model.fit(x, y, epochs=2, batch_size=16, callbacks=[logger], verbose=0)

print("عدد الدفعات المسجّلة =", len(logger.records))
print("مفاتيح السجل =", sorted(history.history.keys()))
# النتيجة المتوقعة: عدد الدفعات المسجّلة = 8
# النتيجة المتوقعة: مفاتيح السجل = ['loss']
```

## 12.2 `EarlyStopping`: متى تتوقّف، ولماذا يهمّ استعادة أفضل الأوزان

### منطق التحسين

في كل حقبة، يقارن `EarlyStopping` القيمة المراقَبة `$v_t$` بأفضل قيمة وصل إليها `$v_{best}$`. الحقبة تُعدّ **تحسينًا** إذا تجاوزت الفارق حدًّا معيّنًا. في وضع `min` (وهو الافتراضي لكل مقاييس الخسارة):

$$
v_t < v_{best} - \delta
$$

حيث $v_t$ القيمة المراقَبة في الحقبة الحالية، و$v_{best}$ أفضل قيمة سابقة، و$\delta$ هو `min_delta` (افتراضيًا $0$). والعدّاد `wait` يزيد واحدًا في كل حقبة غير محسِّنة، ويُصفَّر إلى الصفر عند كل تحسين. يتوقّف التدريب عندما:

$$
wait \geq patience
$$

حيث `patience` عدد الحقبات المتتالية غير المحسِّنة المسموح بها. القيمة الافتراضية $patience=0$ تعني عمليًّا **توقّفًا عند أول حقبة بلا تحسين** — وهي قيمة قاسية جدًا، وقليل جدًا ما تكون مقصودة.

### الوضع `auto` يُحلّ من اتجاه المقياس نفسه

لا تخمّن `mode`: تمرير `mode="auto"` (الافتراضي) يجعل Keras يستنتج الاتجاه. في Keras 3.15.1 يعمل الاستنتاج كالتالي: إن كان اسم المقياس بعد تجريد بادئة `val_` هو `loss` تمامًا، فالاتجاه هو `min`. وإلا فإن Keras يبحث عن مقياس بنفس الاسم في `model.metrics` ويقرأ اتّجاهه الداخلي (`_direction`): `"up"` يعني `max` (مثل `accuracy` و`auc`)، وأي شيء آخر يعني `min`. إن تعذّر الاستنتاج، يرفع Keras خطأً صريحًا يطلب منك تمرير `mode="max"` أو `mode="min"` يدويًّا.

> **نصيحة:** مقياس `accuracy` يُراقَب في وضع `max` تلقائيًّا، لكن `loss` لا يمكن تمييزه عن `mae` بالاسم وحده. فإذا كان اسم مقياسك `val_error` مثلًا، مرّر `mode="min"` صراحةً بدل الاعتماد على الاستنتاج.

### `restore_best_weights=True`: لماذا لا يستغني عنه أحد

بدون هذا الخيار، النموذج الذي بين يديك بعد التوقّف هو أوزان **آخر** حقبة، لا أفضل حقبة. وبما أن التوقّف يحدث بالضبط بعد انحسار الأداء، فآخر حقبة هي غالبًا الأسوأ قليلًا — لا-good بالضرورة، لكن أسوأ من الأفضل. مع `restore_best_weights=True` يلتقط Keras نسخة الأوزان عند كل تحسّن (`self.model.get_weights()`)، ثم يستعيدها في `on_train_end` عبر `self.model.set_weights(...)`.

الفرق عمليّ: في نموذج بسقف 92% دقّة، قد تكون الفجوة بين آخر حقبة وأفضل حقبة نصف نقطة مئوية — وهي فجوة تكفي لتفشل في تقييم الإنتاج.

### كيف تختار `patience`؟

القاعدة العملية: **`patience` بين 10% و25% من ميزانية الحقبات، وبحدّ أدنى 3**. الميزانية هنا هي عدد الحقبات الكليّ المخطّط له (`epochs`).

- ميزانية 20 حقبة → $patience=3$ (15%).
- ميزانية 100 حقبة → $patience=10$ (10%).
- ميزانية 500 حقبة (تدريب على بيانات ضخمة) → $patience=25$ إلى `50`.

القاعدة الثانية: `patience` لا يعني "كم حقبة أنت مستعدّ للانتظار"، بل "كم حقبة متتالية بلا تحسّن تُعتبر دليلًا على بلوغ plateau". إذا كانت منحنى الخسارة لديك شديد التذبذب (ن batch صغير)، فـ`patience` صغير يُوقفك مبكّرًا جدًا.

### `start_from_epoch` و`baseline`

`start_from_epoch` تسمح بتجاهل الحقبات الأولى: حين تعرف أنّ الشبكة تحتاج 5 حقبات لتستقرّ (مثلًا مع جدول إحماء `warmup`)، فمرّر `start_from_epoch=5` فلا يُراقب الأداء قبل ذلك ولا يُحسب ضد صبر الـcallback.

`baseline` هو عتبة تُقارَن بها النتائج: مرّر $baseline=0.85$ لمقياس دقّة، فيتوقّف التدريب إذا لم يتجاوز النموذج هذه القيمة. الشرط أدقّ من مجرّد "لم تتحسّن": يجب أن يتجاوز التحسين **الأساس** أيضًا، وإلا فلا يُصفَّر عدّاد `wait`.

```python
import numpy as np
import keras

# بذرة ثابتة تجعل النتيجة قابلة للتكرار حرفيًّا
keras.utils.set_random_seed(0)

model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss="mse",
    metrics=["mae"],
)

# بيانات لها حدّأدنى للخطأ (ضوضاء غير قابلة للاختزال): النموذج سيبلغها ثم يتذبذب
rng = np.random.default_rng(0)
x = rng.standard_normal((128, 8)).astype("float32")
y = (x[:, 0] * 2.0 + rng.normal(0, 1.0, size=128)).astype("float32")

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",      # ما الذي نراقبه
    patience=2,              # كم حقبة بلا تحسّن نتحمّلها
    min_delta=1e-4,          # أقل تحسّن يُعدّ تحسّنًا
    mode="min",              # تصريحٌ بالاتجاه: لا تعتمد على الاستنتاج
    restore_best_weights=True,  # أعد أفضل الأوزان لا آخرها
    start_from_epoch=2,      # تجاهل الحقبتين الأولى
    verbose=1,
)

history = model.fit(
    x, y,
    epochs=12,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0,
)
print("عدد الحقبات المنفَّذة =", len(history.history["loss"]))
# النتيجة المتوقعة: عدد الحقبات المنفَّذة = 11
# النتيجة المتوقعة (رسالة Keras): Epoch 11: early stopping
# النتيجة المتوقعة (رسالة Keras): Restoring model weights from the end of the best epoch: 9.
```

## 12.3 `ModelCheckpoint`: نقطة الحفظ، وأي ملفٍّ تحفظ

`ModelCheckpoint` يحفظ النموذج تلقائيًّا أثناء التدريب. المعاملات الأساسية:

- `filepath`: مسار الحفظ. يدعم قوالب تنسيق: `"{epoch:02d}-{val_loss:.4f}.keras"`.
- `monitor`: القيمة التي يُقارَن بها الحفظ (`"val_loss"` افتراضيًّا).
- `save_best_only=True`: لا تحفظ إلّا عند تحسّن القيمة المراقَبة.
- `save_weights_only=True`: احفظ الأوزان فقط (يلزم أن ينتهي المسار بـ `.weights.h5`).
- `mode`: `"auto"` أو `"min"` أو `"max"` — نفس منطق `EarlyStopping`.
- `save_freq`: `"epoch"` (افتراضيًّا) أو عدد صحيح يعني "احفظ كلّ N دفعة".

### `.keras` مقابل `.weights.h5`: فرق جوهري

| المعيار | ملف `.keras` | ملف `.weights.h5` |
|---|---|---|
| ماذا يحتوي | البنية + الأوزان + حالة المُحسّن + المقاييس | الأوزان فقط |
| كيف يُحمَّل | `keras.saving.load_model("m.keras")` | `model.load_weights("m.weights.h5")` |
| هل يحتاج بنية معروفة مسبقًا؟ | لا | نعم، يجب بناء النموذج أولًا |
| الحجم | أكبر | أصغر بكثير |
| شرط Keras على المسار | ينتهي بـ `.keras` أو `.h5` | **يجب** أن ينتهي بـ `.weights.h5` |
| الاستخدام النموذجي | تسليم نموذج جاهز للإنتاج | الضبط الدقيق (fine-tuning) ونقل المعرفة |

القاعدة الحاسمة التي يفرضها Keras 3: إذا مرّرت `save_weights_only=True` ومسارًا ينتهي بـ `.keras`، فـKeras **يرفع `ValueError`**. والعكس صحيح: مع `save_weights_only=False` يجب أن ينتهي المسار بـ `.keras` أو `.h5`.

```python
import numpy as np
import keras
import tempfile
import os

model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")

x = np.random.default_rng(0).standard_normal((64, 8)).astype("float32")
y = (x[:, 0] * 2.0).astype("float32")

tmpdir = tempfile.mkdtemp()

# 1) حفظ النموذج كاملًا (أرشيف .keras)
full_path = os.path.join(tmpdir, "model.keras")
ckpt_full = keras.callbacks.ModelCheckpoint(
    filepath=full_path,
    monitor="val_loss",
    save_best_only=True,
)
model.fit(x, y, epochs=3, batch_size=16, validation_split=0.2,
          callbacks=[ckpt_full], verbose=0)
print("حجم ملف .keras:", os.path.getsize(full_path), "بايت")
# النتيجة المتوقعة: حجم ملف .keras أكبر من حجم ملف .weights.h5

# 2) حفظ الأوزان فقط (.weights.h5)
weights_path = os.path.join(tmpdir, "model.weights.h5")
ckpt_weights = keras.callbacks.ModelCheckpoint(
    filepath=weights_path,
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=True,
)
model.fit(x, y, epochs=3, batch_size=16, validation_split=0.2,
          callbacks=[ckpt_weights], verbose=0)
print("حجم ملف .weights.h5:", os.path.getsize(weights_path), "بايت")
# النتيجة المتوقعة: حجم ملف .weights.h5 أصغر من ملف .keras

# 3) إعادة تحميل النموذج كاملًا بلا إعادة بناء البنية
reloaded = keras.saving.load_model(full_path)
print("أبعاد المخرجات:", reloaded.output_shape)
# النتيجة المتوقعة: أبعاد المخرجات: (None, 1)

# 4) إعادة تحميل الأوزان فقط: تتطلّب بنية مطابقة مسبقًا
fresh = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
fresh.load_weights(weights_path)
print("تم تحميل الأوزان فقط بنجاح")
# النتيجة المتوقعة: تم تحميل الأوزان فقط بنجاح
```

## 12.4 `ReduceLROnPlateau` وجداول معدّل التعلّم

### خفض معدّل التعلّم عند الهضبة

حين يتوقّف تحسّن `val_loss`، فإن أفضل ردّ فعل هو **تقليص معدّل التعلّم** بدل التوقّف. الخوارزمية بسيطة:

$$lr_{new} = \max\bigl(lr \cdot f,\; lr_{\min}\bigr)$$

حيث $lr$ معدّل التعلّم الحالي، و$f$ معامل التقليص (`factor`، افتراضيًا $0.1$)، و$lr_{\min}$ الحدّ الأدنى (`min_lr`، افتراضيًا $0.0$).

معاملات أخرى مهمّة: `patience` (كم حقبة بلا تحسّن قبل التقليص، افتراضيًا $10$ — وهي هنا أوسع من صبر `EarlyStopping`)، و`cooldown` (عدد الحقبات التي تتوقّف فيها المراقبة بعد كل تخفيض، لمنع التخفيض المتكرّر)، و`mode` (نفس منطق الاتجاه).

### التعارض مع الجداول الساكنة — تحذير جوهري

حين تمرّر `optimizer=keras.optimizers.Adam(learning_rate=keras.optimizers.schedules.ExponentialDecay(...))` **و** `ReduceLROnPlateau` معًا، تنشأ مسابقة: الجدول الساكن يعيد حساب معدّل التعلّم من `step` في كل خطوة، بينما `ReduceLROnPlateau` يكتب قيمة جديدة في `optimizer.learning_rate`. النتيجة أن كتابة `ReduceLROnPlateau` تُلغى عمليًّا في الخطوة التالية، أو تنتهي بتخفيضات متضاربة.

**القاعدة: اختر أحدهما لا كلاهما.** استخدم الجدول الساكن حين يكون مسار التحسّن واضحًا، واستخدم `ReduceLROnPlateau` حين يكون تحسين الأداء متقطّعًا وغير متوقّع.

### `LearningRateScheduler`: الجدولة من داخل الحلقة

`LearningRateScheduler` هو المكمل النظيف: دالة `schedule(epoch, lr)` تعيد معدّل التعلّم الجديد في بداية كل حقبة. لاحظ أن الدالة في Keras 3 تستقبل وسيطين (رقم الحقبة ومعدّل التعلّم الحالي)، مع دعم تلقائيّ للتوقيع القديم `schedule(epoch)` فقط.

```python
import numpy as np
import keras

keras.utils.set_random_seed(0)

model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")

x = np.random.default_rng(0).standard_normal((64, 8)).astype("float32")
y = (x[:, 0] * 2.0).astype("float32")

# معدّل التعلّم الأساسي: نحتفظ به في ثابت لأن الـcallback يعيد الحساب كل حقبة
BASE_LR = 1e-3
WARMUP_EPOCHS = 5


def warmup_schedule(epoch, lr):
    """إحماء خطّي تصاعدي في أول 5 حقبات ثم تخفيض أُسّي بمعامل 0.7."""
    if epoch < WARMUP_EPOCHS:
        # تصاعد خطّي من base_lr/WARMUP_EPOCHS حتى base_lr
        return BASE_LR * (epoch + 1) / WARMUP_EPOCHS
    # بعد الإحماء: نضرب في كل حقبة فتتراكم بنسبة 0.7^epoch
    return lr * 0.7


scheduler = keras.callbacks.LearningRateScheduler(warmup_schedule, verbose=1)
history = model.fit(x, y, epochs=10, batch_size=16,
                    callbacks=[scheduler], verbose=0)
print("سجل معدّل التعلّم =", [round(v, 7) for v in history.history["learning_rate"]])
# النتيجة المتوقعة:
# [0.0002, 0.0004, 0.0006, 0.0008, 0.001, 0.0007, 0.00049, 0.000343, 0.0002401, 0.0001681]
```

لاحظ أن `LearningRateScheduler` يضيف مفتاح `"learning_rate"` إلى `logs` في `on_epoch_end`، فتظهر سلسلة معدّل التعلّم كاملةً في `history.history`. ولاحظ أيضًا **أين** يُطبَّق الجدول: في `on_epoch_begin` لا في `on_epoch_end` — أي أن معدّل التعلّم المستخدم في الحقبة $t$ هو ناتج $schedule(t-1)$، لا $schedule(t)$. وهذا سبب شائع للت/off-by-one في الجداول المكتوبة يدويًّا.

### بقية الأدوات المدمجة

| الأداة | وظيفتها | ملاحظات |
|---|---|---|
| `History` | يسجّل المقاييس في `model.history.history` | يُضاف تلقائيًّا في `fit` |
| `ProgbarLogger` | شريط التقدّم في الطرفية | يُضاف تلقائيًّا في `fit` |
| `CSVLogger(filename, separator=',', append=False)` | يكتب السجل إلى ملف CSV | `append=True` يضيف إلى الموجود بدل استبداله |
| `TerminateOnNaN(raise_error=False)` | يوقف التدريب فور ظهور `NaN` في الخسارة | `raise_error=True` يرفع استثناء بدل التوقّف الهادئ |
| `LambdaCallback(on_epoch_begin=..., on_epoch_end=...)` | لاصق سريع دون وراثة صنف | للسلوك البسيط فقط |
| `BackupAndRestore(backup_dir, save_freq='epoch', double_checkpoint=False, delete_checkpoint=True)` | يحفظ حالة النموذج والمُحسّن ليُستأنف التدريب بعد انقطاع | `save_freq` يقبل `'epoch'` أو عدد دفعات |

### `TensorBoard`: كيف تقرأ ما سجّله

`TensorBoard` يكتب سجلّات التدريب إلى `log_dir` (افتراضيًا `logs`):

> **تنبيه:** في Keras 3.15.1 يتطلّب `keras.callbacks.TensorBoard` **تثبيت TensorFlow**، لأنّ الكتابة تتمّ عبر `tensorflow.summary` وليس عبر واجهة مستقلّة. إن كانت بيئة العمل لديك تعمل بـJAX أو PyTorch وحدهما، فثبّت TensorFlow لتفعيل هذه الأداة (وحزمة `tensorboard` تأتي معه). بدون ذلك يرفع الـcallback خطأ `ModuleNotFoundError` عند إنشاء كاتب السجلّات.

```python
import numpy as np
import keras

model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

x = np.random.default_rng(0).standard_normal((64, 8)).astype("float32")
y = (x[:, 0] * 2.0).astype("float32")

tb = keras.callbacks.TensorBoard(
    log_dir="./logs",           # مجلد السجلّات
    write_graph=True,          # ارسم رسم بياني للبنية
    histogram_freq=1,          # سجّل توزيع أوزان كل حقبة
    embeddings_freq=0,         # لا حاجة لتضمينات في هذا المثال
    update_freq="epoch",       # حدّث السجلّات في نهاية كل حقبة
)

model.fit(x, y, epochs=5, batch_size=16, validation_split=0.2,
          callbacks=[tb], verbose=0)
print("اكتمل الكتابة في ./logs")
```

لقراءتها: شغّل `tensorboard --logdir logs` وافتح `http://localhost:6006` (أداة القراءة `tensorboard` مثبَّتة ضمن TensorFlow). اللوحات التي تستحق المتابعة: منحنى `loss`/`val_loss` (فجوة بينهما تعني فرط تخصيص)، لوحة **Histograms** (توزّع الأوزان: إن انكمش مركز التوزيع انكمشت التعلّم)، ولوحة **Graph** (البنية).

> **ملاحظة:** `write_graph=True` صار معيارًا في Keras 3 والسجلّات تُكتب بصيغة TensorBoard مباشرة دون حاجة إلى `SummaryWriter` يدوي.

## 12.5 كتابة `Callback` مخصّص

عندما تخرج الحاجة عن حدود الأدوات المدمجة، ترث من `keras.callbacks.Callback` وتنفّذ ما تحتاجه من الخطّافات.

```python
import numpy as np
import keras

# بذرة ثابتة: بدونها يختلف مسار التدريب بين التشغيلات وتختلف الأرقام المطبوعة
keras.utils.set_random_seed(0)


class PlateauDetector(keras.callbacks.Callback):
    """يكشف الهضبة ويخفّض معدّل التعلّم، ويوقف التدريب بعد مهلة."""

    def __init__(self, patience=3, factor=0.5, min_lr=1e-6, max_wait=6):
        super().__init__()
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        self.max_wait = max_wait
        # أعد ضبط الحالة في on_train_begin لتصبح الحالة قابلة لإعادة الاستخدام
        self.best = None
        self.wait = 0
        self.plateau_count = 0

    def on_train_begin(self, logs=None):
        # تصفير الحالة عند كل تشغيل جديد
        self.best = None
        self.wait = 0
        self.plateau_count = 0

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get("val_loss")
        if val_loss is None:
            return  # لا يوجد تحقّق: لا معنى للحديث عن الهضبة

        if self.best is None or val_loss < self.best - 1e-4:
            # تحسّن: سجّل أفضل قيمة وأعد ضبط العدّادات
            self.best = val_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                # بلغنا الهضبة: خفّض معدّل التعلّم
                current_lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                new_lr = max(current_lr * self.factor, self.min_lr)
                self.model.optimizer.learning_rate = new_lr
                self.plateau_count += 1
                self.wait = 0
                print(f"هضبة عند الحقبة {epoch}: lr {current_lr:.6f} -> {new_lr:.6f}")

                if self.plateau_count >= self.max_wait:
                    # فشلت كل المحاولات: أوقف التدريب
                    self.model.stop_training = True


model = keras.Sequential([
    keras.layers.Input(shape=(8,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss="mse")

# بيانات ذات خطأ غير قابل للاختزال: النموذج يبلغ الحدّ الأدنى ثم يتذبذب حوله
rng = np.random.default_rng(0)
x = rng.standard_normal((128, 8)).astype("float32")
y = (x[:, 0] * 2.0 + rng.normal(0, 1.0, size=128)).astype("float32")

detector = PlateauDetector(patience=2, factor=0.5, max_wait=1)
history = model.fit(x, y, epochs=12, batch_size=16, validation_split=0.2,
                    callbacks=[detector], verbose=0)
print("عدد الحقبات المنفَّذة =", len(history.history["loss"]))
print("عدد مرّات اكتشاف الهضبة =", detector.plateau_count)
# النتيجة المتوقعة: عدد الحقبات المنفَّذة = 11 (توقّف بعد أول هضبة)
# النتيجة المتوقعة: عدد مرّات اكتشاف الهضبة = 1
```

### جدولة معدّل التعلّم من داخل الـcallback

لاحظ السطرَين الحاسمين في المثال أعلاه:

```python
# شطر من المثال أعلاه: قراءة معدّل التعلّم الحالي ثم كتابته
current_lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
self.model.optimizer.learning_rate = new_lr
```

`self.model.optimizer.learning_rate` قد يكون رقمًا أو جدولًا (`LearningRateSchedule`). Assignment المباشر يمحو الجدول الساكن ويتركه رقمًا — وهو ما يعني أن `ReduceLROnPlateau` و`LearningRateScheduler` لا يصلحان معًا. تعامل مع ذلك بوعي: إن كان لديك جدول ساكن فلا تكتب فيه من الـcallback.

### ترتيب الاستدعاءات وتفاعل الاستدعاءات

الاستدعاءات تُنفَّذ **بالترتيب الذي تعطيها به في القائمة**. هذه هي القاعدة العملية التي تحكم كل سلوك مركّب:

- ضع `ModelCheckpoint` **قبل** `EarlyStopping` في القائمة. السبب هو: `EarlyStopping` يستعيد أفضل الأوزان في `on_train_end`؛ فإن حُفظ الملف بعد الاستعادة يكون الملف أفضل من الأوزان التي كان النموذج يحملها أثناء التدريب. وإن حُفظ قبل الاستعادة، فإن الملف يحتوي أفضل أوزان محفوظة أصلًا — وهو السلوك المرغوب عادةً.
- ضع `ReduceLROnPlateau` **قبل** أي callback مخصّص يقرأ `optimizer.learning_rate` في `on_epoch_end`، وإلا قرأ القيمة قبل تخفيضها.
- عند تفعيل EarlyStopping، لا تتوقّف بقية الاستدعاءات عن العمل في تلك الحقبة: `CallbackList` يمرّ على كل الاستدعاءات ويُنجز `on_epoch_end` للجميع، ثم تتحقّق حلقة التدريب من `model.stop_training`. أي أن الـcallback الذي يأتي بعد `EarlyStopping` في القائمة **سيُستدعى فعلًا** في الحقبة الأخيرة.
- `History` و`ProgbarLogger` يُضافان تلقائيًّا إلى القائمة إن لم يكونا موجودين.

### الحالة وإعادة الإنتاج

كل الـcallbacks كائنات **ذات حالة**: `EarlyStopping` يحمل `wait` و`best`، و`ReduceLROnPlateau` يحمل `best` و`wait`، والـcallback المخصّص أعلاه يحمل `best` و`plateau_count`. عند إعادة استخدام نفس النسخة في تدريب جديد، يجب تصفير الحالة. `EarlyStopping` و`ReduceLROnPlateau` يفعلان ذلك تلقائيًّا في `on_train_begin` — من هنا جاءت الجملة `self.best = None` في المثال أعلاه: **أنت مسؤولّ عن نسختك**.

أمّا **إعادة الإنتاج** فتتطلّب ثلاثة أشياء منفصلة: بذرة عشوائية ثابتة (`keras.utils.set_random_seed`)، و`shuffle` حتميّ، وعدم قراءة من مصادر متغيّرة داخل الـcallback (مثل `datetime.now()` في اسم ملف). اجعل أي حالة عشوائية في الـcallback مشتقّة من `epoch` و`batch` لا من مولّد عشوائي عام.

### تطبيق واقعي: خطّ إنتاج تدريب لا يُترك للمصادفة

في فريق طبّ يشخّص اعتلال الشبكية من صور قاع العين، كان التدريب يجري لثلاث ليالٍ متواصلة على خوادم مشتركة. كان كل شيء يدويًّا: سكرتير يراقب لوحة TensorBoard، ويكتب رقم الحقبة في جدول Excel، ويحكم بنفسه متى تكون الخسارة "ثابتة" فيوقف التشغيل. النتيجة أن نسختين من النموذج بقيا في الخادم دون أيّ أثر يوضّح أيّهما أفضل، وأسبوعًا كاملًا ضاع في إعادة التدريب.

استبدل الفريق المراقبة اليدوية بمكدّس استدعاءات واحد:

```python
callbacks = [
    keras.callbacks.TensorBoard(log_dir="./logs", histogram_freq=1),
    keras.callbacks.CSVLogger("training_log.csv", append=True),
    keras.callbacks.ModelCheckpoint(
        filepath="best.keras", monitor="val_loss", save_best_only=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    ),
]
```

الفرق الجوهري ليس في عدد السجلّات، بل في أن **قرار الإيقاف صار جزءًا من الشيفرة**: كل نتيجة قابلة للتكرار، وكل نموذج محفوظ يحمل اسمًا ومسارًا محدّدين، ولا وجود لتقدير بشريّ في حلقة. والأهمّ: `CSVLogger` مع `append=True` بنى سجلًّا تراكميًّا عبر التجارب المتتالية، فأصبح بالإمكان مقارنة عشرة تجارب في جدول واحد. ومن المخرجات ذلك they'd learned that `val_loss` كان يهبط تحت 0.18 ثم يبدأ بالارتفاع عند الحقبة 14 دائمًا — أي أنّ النموذج كان يت.overfit ابتداءً من الحقبة الثامنة، وأنّ `start_from_epoch=8` كان سيوفّر نصف وقت كل تجربة.

الدرس العام: الاستدعاءات ليست زينة تُضاف في نهاية المشروع، بل هي **طبقة قرار** فوق حلقة التدريب، وهي الطبقة التي تجعل تجربة تعلّم عميق قابلة للتكرار والمراجعة والتشغيل الآلي.


## 12.6 أخطاء شائعة

> **إنذار 1: قراءة `logs["loss"]` في `on_epoch_begin`.** `logs` فارغ هناك. اقرأ المقاييس في `on_epoch_end` فقط.

> **إنذار 2: `monitor="val_loss"` بلا بيانات تحقّق.** إن لم تمرّر `validation_split` ولا `validation_data`، سيرفع Keras تحذيرًا ويتجاهل الدالة. الإصلاح: أضف `validation_split=0.2` أو بدّل `monitor="loss"`.

> **إنذار 3: `ModelCheckpoint` بـ`save_weights_only=True` ومسار ينتهي بـ `.keras`.** Keras يرفع `ValueError`. القاعدة: `save_weights_only=True` ⇔ المسار ينتهي بـ `.weights.h5`.

> **إنذار 4: `ReduceLROnPlateau` مع جدول تعلّم ساكن معًا.** يكتب كلٌّ منهما فوق الآخر. اختر واحدًا.

> **إنذار 5: توقّع "أفضل نموذج" من `EarlyStopping` بلا `restore_best_weights=True`.** ستحصل على آخر حقبة. اجعل `restore_best_weights=True` دائمًا إلا إذا كانت لديك سبب محدّد.

> **إنذار 6: $patience=0$.** القيمة الافتراضية تعني "توقّف عند أول حقبة بلا تحسّن". إن كتبت `EarlyStopping()` بلا معاملات فأنت تطلب توقّفًا فوريًّا تقريبًا.

> **إنذار 7: تعديل أوزان النموذج داخل `on_train_batch_end`.** حين تكتب في `self.model` وأنت داخل حلقة التدريب، تكسر ما يفعله المُحسّن من تجميع التدرّجات (مثلاً `ema` في AdamW أو عدّاد الخطوات). عدّل في `on_epoch_end` أو في `on_train_begin` حيث الحالة نظيفة.

> **إنذار 8: إعادة استخدام نسخة callback دون تصفير حالتها.** النتيجة سلوك غير متوقّع في التشغيل الثاني: `best` القديمة تمنع أي تحسين في القياس الأول.

## 12.7 تمارين

1. **برمجة:** اكتب callback يوقف التدريب عند بلوغ `val_loss` حدًّا ثابتًا ($target=0.05$). (المتوقع: يتوقّف التدريب عند أول حقبة تصبح فيها `val_loss <= 0.05`، وتظهر رسالة تذكر الحقبة.)
2. **برمجة:** اكتب callback يجدول معدّل التعلّم بحيث يكون `1/sqrt(epoch+1)` داخل الـcallback نفسه، لا عبر `LearningRateScheduler`. (المتوقع: `self.model.optimizer.learning_rate` يساوي $0.01/\sqrt{epoch+1}$ في بداية كل حقبة.)
3. **حفظ واستئناف:** احفظ نموذجًا كاملًا بـ`ModelCheckpoint` إلى `m.keras`، أعد بناء النموذج، ثم استأنف التدريب من نقطة الحفظ. (المتوقع: الملف يُحمَّل بـ`keras.saving.load_model` دون إعادة بناء البنية، ومحتواه يشمل حالة المُحسّن إن حُفظ بعد `compile`.)
4. **تنبّؤ بالترتيب:** أعطِ قائمة $callbacks=[EarlyStopping, ModelCheckpoint, MyLogger]$ وحدّد ترتيب استدعاء `on_epoch_end` لها في الحقبة الأخيرة التي يقع فيها التوقّف. (المتوقع: يُستدعى الثلاثة بالترتيب المذكور داخل الحقبة نفسها؛ ثم يمرّر `CallbackList` الباقي، ثم تتحقّق حلقة التدريب من `stop_training`.)
5. **اكتشاف خطأ:** هذا الـcallback فيه خطأ منطقي:
```python
import keras

class BadStopper(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        if logs["val_loss"] > 0.5:
            self.model.stop_training = True
```
اذكر الخطأين وأصلحهما. (المتوقع: أولًا `logs` فارغ في `on_epoch_begin` فيرفع `KeyError`؛ ثانيًا القيمة المراقَبة لا تُعرف إلا في `on_epoch_end`، فالحل هو نقل الشرط إلى `on_epoch_end`.)
6. **تصميم:** ميزانية تدريب 60 حقبة. ما قيمة `patience` التي تختارها لـ`EarlyStopping` ولماذا؟ (المتوقع: بين 6 و15، أي 10%–25% من الميزانية، وبحدّ أدنى 3؛ القيمة 60 نفسها تعني عمليًّا "لا توقّف تلقائي".)
7. **تحليل:** ما الفرق العمليّ بين `model.save("m.keras")` و`model.save_weights("m.weights.h5")`؟ ومتى تختار كلًّا منهما؟ (المتوقع: الأول يُنتج نموذجًا جاهزًا للتحميل بـ`load_model` ويحوي البنية والأوزان وحالة المُحسّن؛ الثاني يحوي الأوزان فقط ويشترط بنية مطابقة مسبقًا، وهو الأنسب للضبط الدقيق وتبديل البنية.)
8. **برمجة:** اكتب callback يسجّل في كل حقبة الزمن المنقضي باستخدام `time.perf_counter()` ويكتبه إلى ملف CSV. (المتوقع: ملف يحتوي عمودًا بالزمن لكل حقبة، ومجموعه مساوٍ تقريبًا لزمن التدريب الكلّي.)
9. **تشخيص:** `ReduceLROnPlateau` لا يخفّض معدّل التعلّم أبدًا في تجربتك. اذكر ثلاثة أسباب محتملة مرتّبة بالأرجحية. (المتوقع: وجود جدول تعلّم ساكن يكتب فوقه؛ أو `min_lr` أعلى من المعدّل الحالي؛ أو `mode` خاطئ فيقارن الخسارة كأنها دقّة.)
10. **تصميم:** صمّم تسلسل استدعاءات لمشروع فيه: `EarlyStopping` و`ModelCheckpoint` و`TensorBoard` وcallback مخصّص يعدّل LearningRate. في أي ترتيب تضعها ولماذا؟ (المتوقع: `ModelCheckpoint` أولًا ليحفظ أفضل الأوزان قبل استعادة `EarlyStopping`، ثم `TensorBoard`، ثم `ReduceLROnPlateau`، ثم الـcallback المخصّص ليقرأ آخر قيمة، و`EarlyStopping` أخيرًا لأن دوره هو القرار النهائي.)
11. **تحليل:** لماذا يُستدعى `on_epoch_end` **بعد** التحقّق لا قبله، وماذا يعني ذلك لمن يريد مراقبة `val_loss`؟ (المتوقع: لأنه يسمح بدمج نتائج التحقّق في `logs` تحت مفاتيح `val_*`، ويمنح monitor_callbacks قيمةَ تحقّق نهائية لكل حقبة.)
12. **إصلاح خطأ:** أعطِ الكود التالي الذي يهدف إلى حفظ أفضل نموذج:
```python
import keras

ckpt = keras.callbacks.ModelCheckpoint(
    filepath="best.weights.h5", save_best_only=True, save_weights_only=True
)
```
وأعطِ الخطأ والنسخة الصحيحة. (المتوقع: Keras يرفع `ValueError` لأن `save_weights_only=True` يفرض أن ينتهي المسار بـ `.weights.h5`؛ التصحيح إمّا تغيير المسار إلى `best.weights.h5` أو جعل `save_weights_only=False`.)

## 12.8 ملخص

- الـ`Callback` هو خطّافات تُستدعى في مواضع محدّدة: `on_train_begin`، `on_epoch_begin`، `on_train_batch_begin/end`، `on_test_*`، `on_epoch_end`، `on_train_end`، `on_predict_*`.
- التحقّق داخل `fit` يُطلق خطّافات `on_test_*`، و`on_epoch_end` يأتي بعد التحقّق، فتتوفّر مفاتيح `val_*` في `logs`.
- `self.model` في Keras 3 خاصية تُعيد النموذج مع مراعاة DDP في PyTorch ومزامنة الحالة في JAX؛ لا تستدعِ `set_model` يدويًّا.
- `EarlyStopping` يجمع `monitor` و`patience` و`min_delta` و`mode` و`baseline` و`start_from_epoch` و`restore_best_weights`؛ و`restore_best_weights=True` هو ما يحوّل "توقّف مبكّر" إلى "نموذج أفضل".
- `patience` بين 10% و25% من ميزانية الحقبات، وبحدّ أدنى 3.
- ملف `.keras` نموذج كامل يُحمَّل بـ`load_model`، وملف `.weights.h5` أوزان فقط تتطلّب بنية مطابقة مسبقًا؛ وKeras يفرض ذلك على امتداد المسار.
- `ReduceLROnPlateau` يخفّض المعدّل عند الهضبة بمعادلة $lr_{new}=\max(lr\cdot f, lr_{\min})$، وهو **يتعارض** مع الجداول الساكنة.
- `LearningRateScheduler` يستدعي `schedule(epoch, lr)` في بداية كل حقبة ويضيف `learning_rate` إلى `logs`.
- الاستدعاءات تُنفَّذ بترتيب القائمة، و`History` و`ProgbarLogger` يُضافان تلقائيًّا.
- كل الـcallbacks ذات حالة: صِر حالتك في `on_train_begin` لتبقى قابلة لإعادة الاستخدام.
