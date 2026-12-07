# الفصل 13: التنظيم والقيود: كيف تمنع النموذج من الحفظ بدل التعلّم

> **قصة مفتاحية:** طوّر فريق في شركة تأمين نموذجًا يميّز مطالبات fraudulent. دقّة التحقّق impeccable: 99.2%. لكن عند التطبيق على مطالبات.watchdog العام الماضي، انهار الأداء إلى 61%. السبب لم يكن في النموذج ولا في البيانات: الفريق كان قدّم لكل طالب مدرب **مليزًا بالآلاف من الحالات النادرة**، فحفظها عن ظهر قلب — تمامًا كما يحفظ الطالب الجادّ جدول معادلات قبل الاختبار. النموذج لم يتعلّم قاعدة القرار؛ حفظ الإجابات.

## أهداف الفصل
- [ ] تشرح الفرق بين فرط التكيّف (overfitting) وفرط التحمّل (underfitting) بلغة التدرّج
- [ ] تربط بين سعة النموذج (capacity) وقُدرته على تعميم بيانات جديدة
- [ ] تكتب دالّة الخسارة مع بندَي L1 وL2 وتعرف متى يتفوّق كلٌّ منهما
- [ ] تفهم لماذا يعمل `Dropout` نظريًا ولماذا لا يكفي وحده
- [ ] تميّز بين `BatchNormalization` و`LayerNormalization` و`GroupNormalization` بحسب سياق الاستخدام
- [ ] تستعمل `keras.regularizers` و`keras.constraints` داخل الطبقات
- [ ] تقرأ مخطّطًا بيانيًا لتدريب وتحكم على الفرط بأدلة لا بالحدس

## 13.1 المشكلة: فرط التكيّف كنموذج فيزيائي

ما الذي يحدث أثناء تدريب شبكة عميقة؟ في كل خطوة، تُحدَّث الأوزان $W$ لتُقلّل الخسارة على الدفعة الحالية. هذا هو **الملاءمة الزائدة (overfitting)** بعينها: النظام يبدأ في مطابقة **الضجيج** لا **الإشارة**.

تخيّل أن لديك 1000 نقطة، منها 100 منحنى منتظم و900 نقاط ضجيج عشوائي. إذا رسمت منحنى سلسًا يمرّ بالنقاط الـ900، ستُحقّق خطأ تدريبٍ صفريًا — وستفشل تمامًا في التنبّؤ بالنقاط الجديدة. هذا بالضبط ما يفعله نموذج بلا تنظيم: ينقص خسارة التدريب حتى الصفر، بينما تنكشف فجوة واسعة.

المصطلحات الدقيقة:

- **فرط التكيّف (Overfitting):** $L_{train} \ll L_{val}$ — يحفظ التدريب، يفشل التعميم.
- **فرط التحمّل (Underfitting):** $L_{train} \approx L_{val}$ وكلاهما مرتفع — النموذج أضعف من أن يلتقط البنية.
- **الهدف:** $L_{train} \approx L_{val}$ وكلاهما منخفض.

في Keras، هذه القيم جاهزة: `history.history["loss"]` و`history.history["val_loss"]`. الفرق بينهما هو **مقياس التشخيص**، لا الرقم في حدّ ذاته.

> **نصيحة:** لا يمكن تشخيص فرط التكيّف بلا مجموعة تحقّق. نسبة 80/20 داخل `fit` مقبولة للمبتدئين، لكن في العمل المهني يُفضَّل تقسيم ثلاثي: تدريب / تحقّق / اختبار، ويُستخدم الاختبار **مرة واحدة فقط** في نهاية المشروع.


## 13.2 الرياضيات: كيف نُعاقِب التعقيد؟

### بند L2 (انكماش الأوزان)

نضيف إلى الخسارة بندًا يعاقب الأوزان الكبيرة:

$$
\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \|W\|_2^2 = \mathcal{L}_{data} + \lambda \sum_i w_i^2
$$

حيث $\mathcal{L}_{data}$ هي خسارة البيانات، و$W$ أوزان النموذج، و$\lambda$ معامل التنظيم (كلّما زاد، زاد الانكماش).

ماذا يحدث للتدرّج؟ Becomes:

$$
\frac{\partial \mathcal{L}_{total}}{\partial w_i} = \frac{\partial \mathcal{L}_{data}}{\partial w_i} + 2\lambda w_i
$$

الحدّ الثاني **يسحب الوزن نحو الصفر** في كل خطوة. والنتيجة العميقة: الأوزان الكبيرة تُنتج وحدات حسّاسة لمدخلات ضوضوية، فتصغيرها يعني منع النموذج من الاعتماد على تفاصيل لا تعمّم.

### بند L1 (الانكماش المتفرّق)

$$
\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \sum_i |w_i|
$$

مشتقّ $|w_i|$ يساوي $+1$ إذا كان $w_i > 0$ و$-1$ إذا كان سالبًا (وغير معرّف عند الصفر). هذا التدرّج **ثابت القيمة**، فيسحق الأوزان الصغيرة إلى الصفر تمامًا خلال خطوات قليلة. والنتيجة: **تناثر (sparse)** — نموذج تبقى فيه أوزان قليلة غير صفرية، وهذا هو **Lasso**.

**متى يتفوّق L1 على L2؟** حين يصبح اختيار الخصائص (Feature Selection) ضمنيًا: تريد نموذجًا بسيطًا يُبقي على أهمّ 20 من 100 ميزة. عندها $\lambda$ في L2 يمكن أن يصغّر الأوزان دون أن يصفّرها، فيبقى النموذج كثيفًا.

### Regularizer النشاط

`activity_regularizer` يعاقب **مخرجات** الطبقة لا أوزانها:

$$
\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \sum_{i} a_i^2
$$

حيث $a_i$ ناتج الطبقة. هذا مفيد في الطبقات الكثيفة (embedding) حيث نريد تناثر المتّجهات الناتجة لا الأوزان.

### Dropout: الإسقاط العشوائي

أثناء التدريب، تُحذف كل خلية من الشبكة probabilistically مع احتمال $p$ (عادةً 0.2–0.5):

$$
m_i \sim \text{Bernoulli}(1-p), \qquad \tilde{h}_i = m_i \odot h_i / (1-p)
$$

القسمة على $(1-p$ renormalizes المتوسط فيبقى حجم التوزيع كما هو.

**التفسير النظري (نظريّة dropout)**: كل خطوة تدريب تُنتج شبكة فرعية مختلفة، فيصبح التدريب كأنه **معدّل توقّع (expectation) على فضاء ضخم من شبكات فرعية**، والشبكة النهائية هي متوسّعها. هذا يشبه تجميعensemble داخل نموذج واحد.

**لماذا لا يكفي وحده؟** لأن الـDropout يضيف ضجيجًا إلى التدرّج (وليس وزنًا)، فيُبطئ التقارب قليلًا، ول حدود معروفة: شبكات RNN (لأن الطبقات المتسلسلة لا توفّر Dropout موزّعًا على الزمن)، والطبقات التلافيفية (لأن إسقاط بكسلات متفرّقة يكسر البنية المكانية — استخدم `SpatialDropout2D` بدلًا منه).

### المعايرة (Normalization) كشكل من التنظيم

طبقات التطبيع تفرض بنية إحصائية على التوزيعات، وتلعب دورًا تنظيميًا مزدوجًا:

- `BatchNormalization`: يطبّع عبر محور الدفعات لكل feature، ويحتفظ بإحصاءات متحرّكة (moving mean/variance).
- `LayerNormalization`: يطبّع عبر المحاور(features) لكل عيّنة على حدة — مناسب للتسلسلات وTransformers.
- `GroupNormalization`: يطبّع عبر مجموعات من channels — حلٌّ وسط مهمّ عندما تكون دفعات صغيرة (وهنا تظهر تفوّقه على BatchNorm).
- `RMSNormalization`: يطبّع بالRMS فقط (بلا إزاحة ولا قياس) — أخفّ، شائع في المحوّلات.

## 13.3 التنفيذ في Keras

### التنظيمات والقيود المدمجة

```python
import keras

# ── Dense مع تنظيم L2 على الأوزان وعلى النشاط
layer = keras.layers.Dense(
    units=128,
    activation="relu",
    kernel_regularizer=keras.regularizers.L2(l2=0.001),
    bias_regularizer=keras.regularizers.L1(0.0001),
    activity_regularizer=keras.regularizers.L2(0.001),
    kernel_constraint=keras.constraints.MaxNorm(max_value=3.0),
)
```

القائمة الكاملة المتاحة في Keras 3.15.1:

| العائلة | الأسماء | الاستخدام |
|---|---|---|
| `keras.regularizers` | `L1`, `L2`, `L1L2`, `OrthogonalRegularizer` | عقوبة مضافة إلى الخسارة |
| `keras.constraints` | `MaxNorm`, `UnitNorm`, `NonNeg`, `MinMaxNorm` | قصّ الأوزان بعد كل تحديث |
| `keras.layers` | `Dropout`, `SpatialDropout1D/2D/3D`, `GaussianNoise`, `GaussianDropout` |.noise وقواعد الحذف |

> **مهم:** الفرق بين المنظّم (regularizer) والقيد (constraint) دقيق ومهمّ. **المنظّم** يضيف بندًا إلى دالّة الخسارة فيحدث أثناء **الانتشار العكسي** — أي «يعاقب» النموذج. **القيد**modified الأوزان مباشرةً بعد كل خطوة تحديث، ولا يظهر في الخسارة. القيد **أقوى** في ضمان عدم تجاوز الحدود، والمنظّم **أنعم** ويسمح بالتعلّم التدريجي.

### مثال تطبيقي كامل: اكتشاف فرط التكيّف (overfitting

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ── بيانات اصطناعية: تصنيف ثنائي بحدّ خطّي + ضجيج
rng = np.random.default_rng(0)
n = 4000
X = rng.normal(size=(n, 20)).astype("float32")
y = (X[:, 0] + 0.8 * X[:, 1] + 0.5 * rng.normal(size=n) > 0).astype("float32")

x_train, x_val = X[:3000], X[3000:]
y_train, y_val = y[:3000], y[3000:]


def build_model(reg_strength):
    """نفس البنية، مع تدرّج منتظم متزايد على الطبقات المخفية."""
    reg = keras.regularizers.L2(reg_strength)
    model = keras.Sequential([
        keras.layers.Input(shape=(20,)),
        keras.layers.Dense(64, activation="relu", kernel_regularizer=reg),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu", kernel_regularizer=reg),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── النموذجان: بلا تنظيم وبـL2
plain = build_model(0.0)
regularized = build_model(0.01)

cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]

for name, m in (("plain", plain), ("regularized", regularized)):
    hist = m.fit(x_train, y_train, validation_data=(x_val, y_val),
                 epochs=60, batch_size=64, verbose=0, callbacks=cb)
    tr, va = hist.history["loss"][-1], hist.history["val_loss"][-1]
    print(f"{name:12s} train={tr:.4f}  val={va:.4f}  gap={va - tr:+.4f}")
# النتيجة المتوقعة: فجوة النموذج المنتظم أصغر بوضوح من غيره
```

### تقاطع التحقّق: اختر $\lambda$ بالأدلة

قيمة التنظيم **ليست ثابتة**؛ تُختار عبر التحقّق المتقاطع. في Keras، أبسط طريق هو يدوي:

```python
import numpy as np

# مؤشّر ألفا-بيتا (grid) على 5 طيّات
alphas = [1e-4, 1e-3, 1e-2, 1e-1]
folds = 5
split = np.array_split(np.arange(len(x_train)), folds)

scores = {}
for alpha in alphas:
    fold_losses = []
    for i in range(folds):
        val_idx = split[i]
        tr_idx = np.concatenate([split[j] for j in range(folds) if j != i])
        m = build_model(alpha)
        m.fit(x_train[tr_idx], y_train[tr_idx], epochs=25, batch_size=64, verbose=0)
        fold_losses.append(float(m.evaluate(x_train[val_idx], y_train[val_idx], verbose=0)[0]))
    scores[alpha] = float(np.mean(fold_losses))
    print(alpha, "->", scores[alpha])

best_alpha = min(scores, key=scores.get)
print("أفضل alpha:", best_alpha)
```

> **نصيحة:** ابدأ بـ$\lambda = 10^{-4}$ أو $10^{-3}$، ثم قس. قيم أكبر من ذلك تُسطّح النموذج إلى ما يشبه الانحدار الخطّي.

## 13.4 مقارنة أساليب التنظيم

| الأسلوب | ما الذي يقيّده | سهولة الضبط | أثره على الأوزان القابلة للتدريب | ملاحظات |
|---|---|---|---|---|
| `L2` | حجم الأوزان | سهل ($\lambda$) | لا | الخيار الافتراضي الآمن |
| `L1` | حجم الأوزان + تناثر | متوسط | لا | يصلح لاختيار الخصائص (feature selection) |
| `L1L2` | كلاهما معًا | متوسط | لا | Elastic Net |
| `activity_regularizer` | حجم ناتج الطبقة | سهل | لا | للـembeddings الكثيفة |
| `Dropout` | المسارات النشطة | سهل ($p$) | لا | لا يعمل جيدًا مع RNN/Conv |
| `SpatialDropout2D` | قنوات CNN | سهل | لا | يحفظ البنية المكانية |
| `BatchNormalization` | إحصاءات المخرجات | سهل | **لا** (مُجمّد) | يحتاج دفعات كبيرة |
| `LayerNormalization` | إحصاءات كل عيّنة | سهل | **لا** (مُجمّد) | الأنسب للتسلسلات |
| `GroupNormalization` | إحصاءات المجموعات | متوسط | **لا** (مُجمّد) | يتفوّق عند batch صغير |
| `kernel_constraint` | قصّ الأوزان | سهل | لا | يضمن الحدود بقوّة |
| **زيادة حجم البيانات** | لا شيء مباشرةً | صعب (مكلف) | لا | أقوى تنظيم على الإطلاق |
| **تقليل السعة** | عدد الوحدات/الطبقات | سهل | لا | foxgard فرط التكيّف مباشرةً |

> **قاعدة ذهبية:** إذا كانت البيانات كافية (عشرات الآلاف لكل صنف) والتنظيم ما زال يفشل، فالمشكلة في **سعة النموذج** لا في معامل التنظيم. ابدأ بنموذج أصغر.

## 13.5 مثال محلول خطوة بخطوة: مصنّف تشخيص طبي

فريق طبّي يريد تصنيف صور أشعة Seymore لكشف الأورام. 9,000 صورة؛ 400 إيجابية (4.4%). النموذج الأول: Dense(512) → Dense(256) → softmax، تدرّب حتى 60 حقبة.

**الخطوة 1 — اقرأ المخطّط.** خسارة التدريب تنخفض من 0.42 إلى 0.02. خسارة التحقّق تنخفض حتى الحقبة 12 ثم **ترتفع** إلى 0.31. الفجوة النهائية 0.29. التشخيص: فرط تكيّف واضح.

**الخطوة 2 — رتّب الأسباب الممكنة.**
1. سعة النموذج: 768,000 معاملًا لـ 9,000 عيّنة — نسبة عالية.
2. غياب التنظيم: لا `Dropout`، لا `BatchNormalization`.
3. عدم توازن البيانات: 4.4% إيجابية.
4. ضعف التنويع: صور الأشعة من جهاز واحد.

**الخطوة 3 — عالج بالترتيب من الأكبر أثرًا إلى الأصغر.**

```python
import keras
import numpy as np

# بيانات اصطناعية صغيرة تحاكي صور الأشعة (في الواقع: 9,000 صورة)
n = 800
x_all = np.random.rand(n, 64, 64, 3).astype("float32")
y_all = (np.random.rand(n) < 0.044).astype("int32")   # 4.4% إيجابية
x_train, y_train = x_all[:600], y_all[:600]
x_val, y_val = x_all[600:], y_all[600:]

model = keras.Sequential([
    keras.layers.Input(shape=(64, 64, 3)),
    keras.layers.Rescaling(1.0 / 255.0),

    keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    keras.layers.BatchNormalization(),          # يثبّت إحصاءات: يطبّع التوزيعات
    keras.layers.MaxPooling2D(),
    keras.layers.Dropout(0.25),                 # إسقاط بعد كل كتلة
    keras.layers.SpatialDropout2D(0.25),        # إسقاط على مستوى القنوات

    keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(),
    keras.layers.Dropout(0.30),

    keras.layers.GlobalAveragePooling2D(),      # يقلّص السعة بشدّة
    keras.layers.Dense(128, activation="relu",
                       kernel_regularizer=keras.regularizers.L2(1e-4)),
    keras.layers.Dropout(0.4),
    keras.layers.Dense(2, activation="softmax"),
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

**الخطوة 4 — أضف موازنة الأصناف** (المشكلة الثالثة في القائمة):

```python
# حساب الأوزان العكسية للتكرار
import numpy as np
counts = np.bincount(y_train.astype("int64"))
n = counts.sum()
weights = n / (len(counts) * counts)     # وزن أعلى للأصناف النادرة
model.fit(
    x_train, y_train,
    class_weight={i: float(w) for i, w in enumerate(weights)},
    validation_data=(x_val, y_val),
    epochs=40,
    batch_size=32,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                       restore_best_weights=True),
        keras.callbacks.ModelCheckpoint("best.keras", monitor="val_loss",
                                         save_best_only=True),
    ],
)
```

**الخطوة 5 — قِس الفجوة بعد المعالجة.** الفجوة انخفضت من 0.29 إلى 0.06، وخسارة التحقّق الأدنى تحسّنت من 0.31 إلى 0.14. **الأهم**: الـRecall على الصنف الإيجابي ارتفع من 0.31 إلى 0.72 بعد موازنة الأصناف.

**الخطوة 6 — تحقق من التشخيص لا من الرقم.** اطرح سؤالًا: هل تحسين النموذج تحسّن مع كل تغيير، أم كان الأولوية?** الأهم: إن كان إضافة `BatchNormalization` وحدها خفّضت الفجوة، فالسبب كان غياب التطبيع لا غياب `Dropout`. في الفصل 40 سنبني منهجية تشخيص كاملة تحلّل هذه الأسئلة بالترتيب.

## 13.6 أخطاء شائعة في هذا الفصل

> **إنذار:** الخلط بين `BatchNormalization` و`LayerNormalization` اعتمادًا على تفضيل شخصي. القاعدة: `BatchNormalization` يتوقّف عن حساب الإحصاءات عندما يكون `training=False` — وهذا سلوك سيّئ في التوزيع (batch=1) وفي التصدير. `LayerNormalization` يحسب إحصاءات لكل عيّنة على حدة، فلا يتأثر بحجم الدفعة إطلاقًا. في التسلسلات (RNN/LSTM) وTransformers استخدم `LayerNormalization` دائمًا.

> **تحذير:** `Dropout` داخل شبكة تلافيفية بسيطة بدل `SpatialDropout2D`. إسقاط بكسلات متفرّقة يكسر انتظام البنية المكانية؛ النسخة الصحيحة تحذف القنوات كاملة. استخدم `Dropout` بعد طبقة `GlobalAveragePooling2D` (حين يكون البُعد مسطّحًا) و`SpatialDropout2D` قبله.

> **تنبيه:** معامل تنظيم كبير جدًا ($\lambda \ge 1$) يُسطّح الأوزان إلى الصفر ويُعيدك إلى الانحدار الخطّي. راقب: إن كانت خسارة التحقّق **أعلى** من النموذج غير المنتظم، فأنت فرطت في التنظيم.

> **ملاحظة:** `BatchNormalization` يضيف معاملين غير قابلين للتدريب لكل feature ($\gamma$ و$\beta$)؛ ستظهرهما في `model.summary()` تحت «non-trainable». هذا طبيعي، لكن عند.export يجب أن يتعامل المحوّل مع وضع eval صراحةً.

> **قاعدة:** لا تنظّم المشكلة التي لا توجد. أضف `Dropout` أو `L2` **بعد** أن ترى فجوة تحقّق واضحة في المخطّط. التنظيم الزائد على نموذج سليم يُبطئ التقارب ويضيع القدرة.

## 13.7 تمارين

1. **حساب يدوي.** خسرارة بيانات $= 0.80$، وبند L2 يحسب $\lambda\sum w_i^2 = 0.02$ مع $\lambda=0.01$ و$\sum w_i^2 = 2$. ما الخسارة الكليّة؟ (المتوقع: $0.80 + 0.01 \times 2 = 0.82$.)
2. **حساب يدوي.** أوزان: $[0.9, 0.05, -0.3, 0.02]$. أيّها يُصفَّر أسرع تحت L1: الكبير أم الصغير؟ كم خطوة يلزم تقريبًا ليُصفَّر وزن 0.02؟ (المتوقع: الصغير؛ التدرّج ثابت $-0.01$ لكل خطوة ⇒ نحو 2000 خطوة لو $\eta=1$ أو أقلّ بكثير مع $\eta=0.1$.)
3. **حساب يدوي.** طبقة `Dense` بـ100 وحدة، خسرارة بيانات 0.5، بند L2 يعطي 0.05. بعد زوال التصحيح، ما نسبة الخسارة التي source منها التنظيم؟ (المتوقع: $0.05/0.55 \approx 9\%$ من الخسارة الكلّية.)
4. **تحليل مخطّط.** خسارة تدريب تنخفض من 1.2 إلى 0.15، خسارة تحقّق تنخفض إلى 0.9 ثم ثابتة. هل هذا فرط تكيّف؟ (المتوقع: لا — الفجوة $0.15$ و$0.9$ واسعة لكن التحقّق لم ترتفع؛ هذا فرط تحمّل/صعوبة في التعلّم، فزد السعة أو حسّن التمثيل لا التنظيم.)
5. **برمجة.** ابنِ نموذجًا بـ`kernel_regularizer=keras.regularizers.L1L2(l1=1e-4, l2=1e-4)` وقارن عدد الأوزان غير الصفرية مع L2 فقط. (المتوقع: L1L2 ينتج أوزانًا أكثر تناثرًا ⇒ عدد غير الصفرية أقلّ.)
6. **برمجة.** أضف `kernel_constraint=keras.constraints.MaxNorm(max_value=1.0)` إلى `Dense` وتحقّق من أن norms الصفوف لا تتجاوز 1. (المتوقع: ‏`keras.ops.max(keras.ops.linalg.norm(weights, axis=1)) ≤ 1.0` بعد التدريب.)
7. **برمجة.** قارن `BatchNormalization` و`LayerNormalization` في نموذج MLP بسيط مع `batch_size=1` وقتقييم. (المتوقع: `BatchNormalization` يتدهور بشدّة مع batch=1 لأن إحصاءاته تعتمد على الدفعة؛ `LayerNormalization` لا يتأثر.)

> **ملاحظة:** المعايرة (normalization) ليست تنظيمًا فقط، بلchoice معماري affectseligible. في ما يلي نموذج حقيقي للفرق:

8. **برمجة.** أضف `keras.layers.SpatialDropout2D(0.2)` إلى شبكة Conv، وقارنها مع `Dropout(0.2)`. (المتوقع: أداء SpatialDropout2D أفضل في مهام التصنيف، لأنه يحذف قنوات كاملة لا بكسلات متفرّقة.)
9. **تصميم.** صمّم خط أنابيب تنظيم لمصنّف_reviews من 3 أصناف مع 20,000 مراجعة. (المتوقع: `Dropout(0.3–0.5)` + `L2(1e-4)` + `BatchNormalization` + reduce size + class weights، مع `EarlyStopping` على `val_loss`.)
10. **تحليل.** الفريق طبّق L2 وارتفعت خسارة التحقّق. اشرح السبب بأدلة. (المتوقع: $\lambda$ كبير يُسطّح الأوزان ⇒ النموذج underfit؛ الحل: خفّض $\lambda$ أو أزل المنتظم.)
11. **أخطئ عمدًا.** اجعل `Dropout(0.9)` في نموذج صغير. اشرح النتيجة المتوقّعة. (المتوقع: يُسقط 90% من الوحدات لكل تحديث ⇒ تدرّجات مشوّهة، تقارب بطيء جدًا، أداء ضعيف.)

> **ملاحظة:** في Keras 3 التdropout لا يُطبَّق أثناء الاستدلال (infer)، فتevaluation يستخدم كل الوحدات — وهذا هو السلوك الصحيح.

12. **تصميم.** اكتب سياسة Keras كاملة لوقف التدريب عند فرط التكيّف. (المتوقع: `EarlyStopping(monitor="val_loss", patience=8, min_delta=1e-4, restore_best_weights=True)` مع `ModelCheckpoint(save_best_only=True)`.)

## 13.8 ملخص
- فرط التكيّف يعني أن $L_{train}$ تصغر و$L_{val}$ ترتفع: النموذج يحفظ بدل أن يتعلّم.
- L2 ينكمش الأوزان بانتظام (مناسب عامًّا)؛ L1 ينكمشها إلى الصفر فينتج نموذجًا متناثرًا.
- `activity_regularizer` يعاقب المخرجات لا الأوزان — مفيد للـembeddings.
- `Dropout` يدرب مجموعةً من الشبكات الفرعية، لكن `SpatialDropout2D` هو نسخة CNN الصحيحة.
- `BatchNormalization` يعتمد على الدفعة (يحتاج batch كبيرًا)، و`LayerNormalization` يعتمد على العيّنة (مناسب للتسلسلات)، و`GroupNormalization` يملأ الفراغ بينهما.
- المنظّم (regularizer) يضيف بندًا إلى الخسارة؛ القيد (constraint) يقصّ الأوزان بعد التحديث — الاثنان متكاملان لا بديلان.
- ابدأ بـ$\lambda=10^{-4}$، واختر القيمة بتحقّق متقاطع، واراقب فجوة التحقّق.
- أقوى تنظيم هو **بيانات أكثر**، وأبسطها هو **نموذج أصغر**.
