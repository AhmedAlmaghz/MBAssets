# الفصل 8: دوال الخسارة: كيف نترجم الخطأ إلى رقم؟

> **قصة مفتاحية:** نموذجك دقّته 92%... لكن أخطاءه كلّها في الفئة الحرجة التي تكلّف الشركة نصف مليون في الشهر. الدقّة الإجمالية لم تخبرك بشيء. في هذا الفصل نفهم أن الخسارة ليست مجرّد مقياس، بل **قرارٌ بشأن ما يهمّ**.

## أهداف الفصل
- [ ] فهم الخسارة كدالة تُقاس بها جودة التقدير
- [ ] التمييز بين دوال الانحدار ودوال التصنيف
- [ ] فهم `from_logits` ولماذا يغيّر كل شيء
- [ ] كتابة دالة خسارة مخصّصة
- [ ] فهم `sample_weight` و`class_weight` و`reduction`

## 8.1 الخسارة: من «خطأ» إلى «رقم»

كل دالة خسارة تجيب عن سؤال واحد: **كيف أُحوّل خطأ التنبّؤ إلى رقم يمكن تصغيره؟**

النموذج يخرج رقمًا واحدًا لكل عيّنة (أو متّجهًا). الخسارة تقارنه بالتسمية الحقيقية وتنتج رقمًا واحدًا **لكل الدفعة**. ثم يخفّض هذا الرقم المعامل عبر التدرّج.

الشكل العام:

$$L = \mathbb{E}_{(x,y)\sim D}\left[\ell(y, \hat{y})\right]$$

حيث $D$ توزيع البيانات، و$\ell$ خسارة العيّنة الواحدة، و$\mathbb{E}$ متوسط على العيّنات.

### أنواع الدوال وممتى تكون مناسبة

| النوع | المشكلة | مثال |
|---|---|---|
| **الانحدار** | رقم مستمر | سعر عقار، ضغط دم، طلب مستقبلي |
| **التصنيف الثنائي** | واحد من اثنين | مع sick / سليم، احتيال / طبيعي |
| **التصنيف متعدّد** | واحد من K | نوع المنتج، نوعirus |
| **التصنيف متعدّد التسميات** | متعدّد مع ترتيب | درجات 1–5 |

## 8.2 دوال الانحدار

### MSE — متوسط مربّع الخطأ

$$L_{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$$

| الخاصية | التفصيل |
|---|---|
| الحساسية للقيم الشاذّة | **عالية جدًا** (الأس $2$) |
| المشتقّ عند $\hat{y}=y$ | $0$ — ممتاز عدديًا |
| التوزيع الأمثل للضجيج | غاوسي |
| الاستخدام | بيانات ناعمة، قياسات مستقرّة |

### MAE — متوسط الخطأ المطلق

$$L_{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$$

| الخاصية | التفصيل |
|---|---|
| الحساسية للقيم الشاذّة | منخفضة (خطي) |
| المشتقّ عند $\hat{y}=y$ | غير معرّف — يحتاج $\epsilon$ |
| التوزيع الأمثل للضجيج | ثقيل الذيل |
| الاستخدام | بيانات فيها أخطاء قياس كبيرة |

### Huber — الوسيط العملي

$$L_\delta(y,\hat{y}) = \begin{cases} \frac{1}{2}(y-\hat{y})^2 & \text{if } |y-\hat{y}| \le \delta \\[6pt] \delta\left(|y-\hat{y}| - \frac{1}{2}\delta\right) & \text{otherwise} \end{cases}$$

تحصل على MSE قرب الصفر وMAE بعيدًا عنه — بأفضل مزايا الاثنين.

### LogCosh

$$L = \frac{1}{N}\sum \log(\cosh(y_i - \hat{y}_i))$$

بديل ناعم لـ Huber، بلا معامل $\delta$ صراحةً.

> **نصيحة:** ابدأ بـ `Huber` في أي انحدار حقيقي. فهو الخيار الذي "لا يفاجئك" مع بيانات غير نظيفة.


## 8.3 دوال التصنيف

### الانتروبيا المتقاطعة الثنائية

$$L_{BCE} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right]$$

هذه هي الدالة الحقيقية التي نريدها في التصنيف. لماذا؟ لأنها **الحدّ الأدنى لـ Log-Likelihood**ERM؟ — أي أنها تعطي التوزيع الاحتمالي الذي يجعل البيانات **الأرجح**، وهو تعريف التعلّم الاحتمالي.

### الانتروبيا المتقاطعة الفئوية

$$L_{CCE} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{K} y_{i,c}\log\hat{y}_{i,c}$$

### النسخة المتفرّقة

نفس الفكرة، لكن التسميات أرقام لا متجهات:

```python
keras.losses.SparseCategoricalCrossentropy(from_logits=True)
```

**الفرق العملي:** النسخة المتفرّقة أسرع (لا تحتاج بناء متجه one-hot) وتستهلك ذاكرة أقل.

### معامل تنعيم التسميات (Label Smoothing)

بدل أن يكون التسليم متجهًا قاطعًا $[0, 0, 1, 0, ...]$، نوزّعه قليلًا:

$$\tilde{y} = (1-\epsilon)y + \frac{\epsilon}{K}$$

هذا يمنع النموذج من الثقة المطلقة ويقلّل فرط التخصيص.

```python
keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
```

## 8.4 `from_logits`: القرار الذي يخلط الجميع

### الفكرة

مخرجات الشبكة الأخيرة (المسمّاة **logits**) هي أرقام غير مقيّدة: $[-12.3, 0.5, 8.1, ...]$. لتحويلها لاحتمالات نحتاج softmax:

$$\hat{y}_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

### الخياران

| | `from_logits=True` | `from_logits=False` |
|---|---|---|
| مخرجات الشبكة | logits خام | احتمالات (softmax في الشبكة) |
| الخسارة | تطبّق softmax داخليًا | تتوقّع احتمالات |
| الاستقرار العددي | **ممتاز** | خطر عند $\hat{y}\to 0$ |
| السرعة | أسرع (softmax واحدة) | أبطأ (softmax + log) |

### لماذا `from_logits=True` أكثر استقرارًا؟

احسب $-p\log p$ حيث $p = e^{-1000} \approx 0$ بالطفرة العشرية. النتيجة: $\log(0) = -\infty$ → `NaN`.

مع `from_logits=True`، تحسب Keras:

$$\log \text{softmax}(z)_i = z_i - \log\sum_j e^{z_j}$$

وهذه **مستقرة عدديًا** لأن `logsumexp` يُحسب بتقنية «طرح أكبر قيمة قبل الأُسّ».

> **قاعدة:** إذا كانت الطبقة الأخيرة بلا تنشيط (logits) — وهي الممارسة الصحيحة — فاجعل `from_logits=True`. لا تضع softmax في الشبكة.

## 8.5 خسارة مخصّصة

```python
import keras

class FocalLoss(keras.losses.Loss):
    """خسارة بتركيز على الأمثلة الصعبة (من المفيد مع البيانات غير المتوازنة)."""

    def __init__(self, gamma=2.0, alpha=0.25, from_logits=True, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        y_pred = keras.ops.convert_to_tensor(y_pred)
        y_true = keras.ops.convert_to_tensor(y_true)

        if self.from_logits:
            # احسب log-probabilities بطريقة مستقرة
            log_p = keras.ops.log_softmax(y_pred, axis=-1)
            ce = -y_true * log_p
        else:
            p = keras.ops.clip(y_pred, 1e-7, 1.0)
            ce = -y_true * keras.ops.log(p)

        # p_t: احتمال الصنف الحقيقي
        p_t = keras.ops.sum(y_true * keras.ops.exp(log_p), axis=-1) if self.from_logits \
            else keras.ops.sum(y_true * y_pred, axis=-1)

        # (1 - p_t)^gamma يقلّل وزن الأمثلة السهلة
        loss = self.alpha * ((1 - p_t) ** self.gamma) * keras.ops.sum(ce, axis=-1)
        return keras.ops.mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({"gamma": self.gamma, "alpha": self.alpha,
                       "from_logits": self.from_logits})
        return config


# الاستخدام
model.compile(
    optimizer="adam",
    loss=FocalLoss(gamma=2.0, alpha=0.25, from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy()],
)
```

> **ملاحظة:** `call(self, y_true, y_pred)` هي التوقيع المطلوب في Keras 3. و`get_config` ضرورية لحفظ النموذج مع خسارته المخصّصة.

## 8.6 الأوزان والتطبيع

### `sample_weight`: وزن لكل عيّنة

$$L = \frac{1}{\sum_{i} w_i}\sum_{i=1}^{N} w_i\,\ell_i$$

مثال: في نظام كشف الاحتيال، عيّنات أقلّ تأكيدًا (مُبلَّغ عنها آليًا) تستحق وزنًا أقلّ:

```python
weights = np.where(y_train == 1, 0.3, 1.0).astype("float32")
model.fit(x_train, y_train, sample_weight=weights, epochs=5, verbose=0)
```

### `class_weight`: وزن لكل صنف

$$w_c = \frac{N}{K \cdot n_c}$$

حيث $N$ إجمالي العيّنات، \$K\$ عدد الأصناف، $n_c$ عدد عيّنات الصنف $c$.

```python
class_weight = {0: 0.56, 1: 1.11, 2: 3.33}
model.fit(x_train, y_train, class_weight=class_weight, epochs=5, verbose=0)
```

> **تحذير:** `class_weight` يُغيّر **الاحتمالات** التي يخرجها النموذج. نموذج مدرَّب بأوزان أصناف سيعطي احتمالًا أقلّ للصنف النادر (لأنه تعلّم أنه نادر). إن كان المستهلك يحتاج احتمالات معايَرة، استخدم `sample_weight` على مستوى العيّنة بدلًا منه، أو عايِر الاحتمالات بعد التدريب (recalibration).

### `reduction`: كيف نجمع

| القيمة | المعنى |
|---|---|
| `sum_over_batch_size` | متوسط على الدفعة (افتراضي) |
| `sum` | مجموع كل العناصر |
| `auto` | حسب حجم الخسارة |

## 8.7 لماذا لا يمكن أن تكون الدقّة خسارة؟

الدقّة دالة **غير قابلة للاشتقاق** عند العتبة: تغيير تصنيف واحد من 1000 يغيّر الدقّة بمقدار 0.001، لكن التدرّج wrt ليس معرّفًا في تلك النقاط. أمّا الخسارة فدالة ناعمة قابلة للاشتقاق في كل مكان.

لهذا نستخدم:
- **الخسارة** للتحسين (المشتقّ هم مهم).
- **المقاييس** للقياس (حيث المعنى الحقيقي مهم).

## 8.8 جدول اختيار الخسارة

| الخسارة | المشكلة | شكل التسمية | `from_logits` |_note_ |
|---|---|---|---|---|
| `MeanSquaredError` | انحدار | (N,) | غير ذات صلة | تتحمّل الأخطاء الكبيرة |
| `MeanAbsoluteError` | انحدار | (N,) | غير ذات صلة | متانة مع الشواذ |
| `Huber` | انحدار | (N,) | غير ذات صلة | الخيار الافتراضي الآمن |
| `BinaryCrossentropy` | ثنائي | (N,) أو (N,1) | `True` مع logits | |
| `CategoricalCrossentropy` | متعدّد | (N,K) | `True` مع logits | يدعم `label_smoothing` |
| `SparseCategoricalCrossentropy` | متعدّد | (N,) | `True` مع logits | الأسرع |
| `Hinge` | SVM | (N,) | — | أقلّ استخدامًا |
| `KLDivergence` | تقارب | (N,) | — | لتدريب المولّدات |

## 8.9 مثال محلول: اختيار الخسارة لكل حالة

```python
import keras
import numpy as np

# الحالة 1: انحدار على أسعار مع outliers
reg = keras.Sequential([
    keras.layers.Input((20,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(1),
])
reg.compile(optimizer=keras.optimizers.Adam(1e-3),
            loss=keras.losses.Huber(delta=1.0),
            metrics=[keras.metrics.MeanAbsoluteError()])

# الحالة 2: تصنيف متعدّد مع one-hot
clf = keras.Sequential([
    keras.layers.Input((100,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(5),                       # logits
])
clf.compile(optimizer=keras.optimizers.Adam(1e-3),
            loss=keras.losses.CategoricalCrossentropy(from_logits=True),
            metrics=[keras.metrics.CategoricalAccuracy()])

# الحالة 3: تصنيف ثنائي
bin_clf = keras.Sequential([
    keras.layers.Input((30,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),                       # logit واحد
])
bin_clf.compile(optimizer=keras.optimizers.Adam(1e-3),
                loss=keras.losses.BinaryCrossentropy(from_logits=True),
                metrics=[keras.metrics.BinaryAccuracy()])
```

## 8.10 الأخطاء الشائعة

> **خطأ 1 — softmax + `from_logits=True`.** العرض: خسارة $\approx 0.02$ ودقّة عشوائية. السبب: softmax مطبَّقة مرّتين. الحل: أزل softmax أو اجعل `from_logits=False`.

> **خطأ 2 — `CategoricalCrossentropy` مع تسميات فردية.** العرض: خطأ شكل. الحل: `SparseCategoricalCrossentropy`.

> **خطأ 3 — `BinaryCrossentropy` مع مخرج واحد وتسميات 0/1.** هذه صحيحة. لكن إن مرّرت one-hot لثلاث فئات، فأنت تحتاج `Categorical`.

> **خطأ 4 — MSE لتصنيف.** العرض: تدريب بطيء ودقّة رديئة. السبب: MSE لا تكافئ الاحتمالات. الحل: `CategoricalCrossentropy` أو `BinaryCrossentropy`.

> **خطأ 5 — MAE في التصنيف.** الدرجة: الدالة غير قابلة للاشتقاق عند الصفر، فتتوقف الشبكة عن التعلّم. الحل: انتروبيا متقاطعة.

> **خطأ 6 — نسيان `get_config` في خسارة مخصّصة.** العرض: `Could not locate class 'FocalLoss'` عند التحميل. الحل: نفّذ `get_config` وسجّل الخسارة.

> **خطأ 7 — `class_weight` ثم توقّع احتمالات معايَرة.** الحل: عايِر الاحتمالات بعد ذلك.

## 8.11 تمارين

1. **احسب BCE.** لـ $y=(1,0,1)$ و$\hat{y}=(0.9,0.2,0.7)$، احسب الخسارة المتوسّطة. (المتوقع: $0.154$.)

2. **أوجد المسار().** $\hat{y}=(0.1, 0.9)$ مع $y=(0, 1)$. احسب $-y\log\hat{y}$. (المتوقع: $0.105$.)

3. **حساسية.** أيّ دالة من MSE وMAE وHuber تتأثّر أكثر بخطأ واحد ضخم؟ اشرح رياضيًا. (المتوقع: MSE، لأن مساهمته $\propto e^2$.)

4. **اكتب Huber.** نفّذ Huber بـ `keras.ops` في ثلاث شرائح. (المتوقع: `where` لـ $|e| \le \delta$، `where` لـ $e^2/2$، و$\delta(|e|-\delta/2)$.)

5. **مقارنة.** الشبكة نفسها مع MSE وHuber على بيانات فيها 5% قيم شاذّة. أيّهما يتفوّق؟ (المتوقع: Huber.)

6. **Why `from_logits`؟** اشرح بالرياضيات لماذا $\log\text{softmax}(z)$ مستقرّة عدديًا. (المتوقع: تُحسب كـ $z_i - \text{logsumexp}(z)$، و`logsumexp` يطرح أكبر قيمة قبل الأُسّ.)

7. **خسارة مخصّصة.** اكتب `keras.losses.Loss` اسمها `AsymmetricLoss` تعطي وزنًا أكبر للأخطاء السالبة. (المتوقع: `call` + `get_config` + `super().__init__()`.)

8. **أوزان الأصناف.** 1000 عيّنة، 3 أصناف بأعداد {700, 250, 50}. احسب `class_weight`. (المتوقع: {0: 0.476, 1: 1.333, 2: 6.667}.)

9. **ضبط العتبة.** لماذا قد يظهر نموذج مدرَّب بـ `class_weight` مع دقّة أقلّ على الصنف الشائع؟ (المتوقع: الأوزان زادت تكلفة الخطأ في الصنف النادر، فنموذج the trade-off favors the rare class.)

10. **اختيار الخسارة.** ثلاث مهام: (أ) توقّع كمية المبطرح في مستودع، (ب) كشف المعيب من صورة أشعة، (ج) ترتيب منتجات حسب ملاءمة. اختر الخسارة مع التبرير. (المتوقع: (أ) Huber/MAE، (ب) BCE مع logits، (ج) losses ranking أو MSE بعد تحويل.)

11. **مراجعة.** لماذا `metrics` لا تُستعمل كخسائر؟ اشرح_checkpoint الفرق التقني.

12. **تدريب متوازن.** ابنِ نموذجًا على بيانات ذات توزيع {950, 50} واستعمل `class_weight`. ثم قارن دقّتَي الصنفين مع نموذج بلا أوزان. (المتوقع: النموذج الموزون يرفع استدعاء النادر ويخفض الدقّة الإجمالية قليلًا.)

## 8.12 ملخص

- الخسارة تُترجم خطأ التنبّؤ إلى رقم قابل للتصغير.
- MSE وMAE وHuber للانحدار؛ الانتروبيا المتقاطعة للتصنيف.
- `from_logits=True` مع مخرجات خام: أكثر استقرارًا وأسرع.
- الخسارة المخصّصة تحتاج `call` و`get_config`.
- `sample_weight` و`class_weight` تغيّر شكل الخسارة — والأخير يغيّر معايرة الاحتمالات.
- الدقّة مقياس، والخسارة هي ما يُحلَّل.
