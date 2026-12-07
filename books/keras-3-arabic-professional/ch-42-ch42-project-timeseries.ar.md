# الفصل 42: مشروع التنبّؤ بالسلاسل الزمنيّة

> **قصة مفتاحية:** سلسلة متاجر تحتّاج تنبّؤًا بمبيعات 500 منتج في كلّ أسبوع من الأسابيع الـ 12 القادمة. القرار يعتمد على المخزون: تنبّؤ أقلّ من الحقيقة يعني نفاد البضاعة؛ أكبر من الحقيقة يعني تخزينًا زائدًا. هذا الفصل هو **مشروع متكامل** يُثبت كلّ ما تعلّمته في الفصل 28: من البيانات إلى النموذج المُنشر — مع الاختبار العكسيّ الذي يُفرّق بين نموذج يعمل ونموذج «شبه يعمل».

## أهداف الفصل
- [ ] تبني خطّ بيانات كاملًا: تنظيف → تبويع → تطبيع
- [ ] تبني خطّ أساس (naive) وتقارن عليه
- [ ] تبني نموذج LSTM للتنبّؤ
- [ ] تُطبّق الاختبار العكسيّ (walk-forward)
- [ ] تُقدّر فاصل التنبّؤ (prediction interval)
- [ ] تبني خدمة تنبّؤ تُمرَّر إليها النافذة

## 42.1 خطّ المشروع


| المرحلة | المُخرَج | المعيار |
|---|---|---|
| التنظيف | سلسلة بلا فجوات | لا قيم مفقودة |
| التبويع | نوافذ 26 أسبوعًا | لا تسريب |
| خطّ الأساس | naive forecast | مرجع إلزاميّ |
| النموذج | LSTM للانحدار | MAE < خطّ الأساس |
| Walk-forward | أداء عبر 4 فترات | مستقرّ |
| الخدمة | تنبّؤ أسبوعيّ | أفق 12 أسبوعًا |

## 42.2 البيانات

بيانات مبيعات أسبوعيّة: 5 سنوات (260 أسبوعًا) لمنتج واحد.

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. سلسلة مبيعات مُصنّعة (في الإنتاج: بيانات حقيقيّة)
T = 260
t = np.arange(T)
sales = (100.0
         + 20.0 * np.sin(2 * np.pi * t / 52)     # دوريّ سنويّ
         + np.linspace(0, 15, T)                  # اتجاه صاعد
         + np.random.randn(T) * 5.0).astype("float32")

# ─── 2. تنظيف: إزالة قيم شاذّة (في الإنتاج: من مصدر بيانات)
q1, q3 = np.percentile(sales, [25, 75])
iqr = q3 - q1
sales = np.clip(sales, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
# النتيجة المتوقعة: سلسلة بلا قيم شاذّة.
```

## 42.3 التبويع والتقسيم الزمنيّ

```python
WINDOW = 26

def make_windows(arr, window):
    """يحوّل السلسلة إلى نوافذ (X, y) بترتيب زمنيّ."""
    xs, ys = [], []
    for i in range(len(arr) - window):
        xs.append(arr[i:i + window])
        ys.append(arr[i + window])
    return np.array(xs)[..., None], np.array(ys)

# ─── 1. تقسيم زمنيّ (70/10/20)
n_train = int(0.7 * T)
n_val = int(0.1 * T)
train = sales[:n_train]
val = sales[n_train - WINDOW:n_train + n_val]
test = sales[n_train + n_val - WINDOW:]

# ─── 2. التبويع على كلّ فترة (بعد التقسيم)
x_train, y_train = make_windows(train, WINDOW)
x_val, y_val = make_windows(val, WINDOW)
x_test, y_test = make_windows(test, WINDOW)

# ─── 3. تطبيع بحسب التدريب فقط
mean, std = x_train.mean(), x_train.std()
x_train = (x_train - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std
y_train = (y_train - mean) / std
y_val = (y_val - mean) / std
y_test = (y_test - mean) / std
# النتيجة المتوقعة: نوافذ مُطبَّعة بلا تسريب.
```

> **إنذار:** التبويع قبل التقسيم يُسرّب المعلومات: نافذة على الحدّ تحتوي بيانات من الفترتين. قسّم أوّلًا، ثم بُنِ نوافذ على كلّ فترة.

## 42.4 خطّ الأساس

```python
# ─── 1. خطّ الأساس: التكرار السابق (naive forecast)
naive_pred = x_test[:, -1, 0]
naive_mae = np.mean(np.abs(naive_pred - y_test))
print(f"naive MAE = {naive_mae:.4f}")

# ─── 2. خطّ الأساس الثاني: متوسّط النافذة
avg_pred = x_test.mean(axis=1)[:, 0]
avg_mae = np.mean(np.abs(avg_pred - y_test))
print(f"moving-avg MAE = {avg_mae:.4f}")
# النتيجة المتوقعة: خطّا أساس بقيم MAE قابلة للمقارنة.
```

## 42.5 نموذج LSTM

```python
import keras

# ─── 1. نموذج LSTM للانحدار
inp = keras.Input(shape=(WINDOW, 1))
x = keras.layers.LSTM(32)(inp)
x = keras.layers.Dropout(0.2)(x)
out = keras.layers.Dense(1)(x)          # بلا تنشيط: انحدار
model = keras.Model(inp, out)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="mse",
              metrics=[keras.metrics.MeanAbsoluteError(name="mae")])

# ─── 2. التدريب
model.fit(x_train, y_train, validation_data=(x_val, y_val),
          epochs=20, batch_size=32, verbose=0)

# ─── 3. التقييم على الاختبار
model_mae = model.evaluate(x_test, y_test, verbose=0)[1]
print(f"model MAE = {model_mae:.4f}, naive MAE = {naive_mae:.4f}")
# النتيجة المتوقعة: model MAE أقلّ من naive MAE (شرط التقبّل).
```

## 42.6 الاختبار العكسيّ (Walk-Forward)

```python
def walk_forward(series, window, model_fn, n_folds=4):
    """تقييم عبر عدّة نوافذ زمنيّة متتالية."""
    maes = []
    n = len(series)
    fold_size = (n - window) // (n_folds + 1)
    for i in range(n_folds):
        end_train = window + fold_size * (i + 1)
        train = series[:end_train]
        test = series[end_train:end_train + fold_size]
        if len(test) < window + 1:
            break
        x_tr, y_tr = make_windows(train, window)
        x_te, y_te = make_windows(test, window)
        m, s = x_tr.mean(), x_tr.std()
        x_tr_n = (x_tr - m) / s
        y_tr_n = (y_tr - m) / s
        x_te_n = (x_te - m) / s
        y_te_n = (y_te - m) / s
        m_ = model_fn()
        m_.fit(x_tr_n, y_tr_n, epochs=10, batch_size=32, verbose=0)
        mae = m_.evaluate(x_te_n, y_te_n, verbose=0)[1]
        maes.append(mae)
        print(f"fold {i+1}: MAE = {mae:.4f}")
    return np.mean(maes)

def build():
    m = keras.Sequential([keras.Input(shape=(WINDOW, 1)),
                          keras.layers.LSTM(32),
                          keras.layers.Dense(1)])
    m.compile(optimizer="adam", loss="mse",
              metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return m

avg_mae = walk_forward(sales, WINDOW, build, n_folds=4)
# النتيجة المتوقعة: متوسّط MAE عبر أربع فترات.
```

## 42.7 فاصل التنبّؤ

التنبّؤ النقطيّ لا يُكفي — قرار المخزون يحتاج **فاصلًا**:

```python
# ─── 1. حساب فاصل التنبّؤ على مجموعة تحقّق
val_pred = model.predict(x_val, verbose=0)[:, 0]
residuals = y_val - val_pred
sigma = np.std(residuals)
# النتيجة المتوقعة: انحراف معياريّ للأخطاء.

# ─── 2. فاصل 90% (بافتراض توزيع غاوسيّ)
lower = val_pred - 1.64 * sigma
upper = val_pred + 1.64 * sigma
# النتيجة المتوقعة: 90% من القيم الحقيقيّة داخل الفاصل.
```

### تحقّق تغطية الفاصل

الفاصل لا يُصدَّق إلا إذا قِيست **التغطية** الفعلية:

```python
import numpy as np

def coverage(y_true, lower, upper):
    """نسبة القيم داخل الفاصل."""
    inside = (y_true >= lower) & (y_true <= upper)
    return float(inside.mean())

# محاكاة
y_val_true = np.array(keras.ops.array(val_pred + residuals))
cov = coverage(y_val_true, lower, upper)
print(f"coverage = {cov:.2%} (target = 90%)")
# النتيجة المتوقعة: تغطية قريبة من 90% إن كان الفاصل صحيحًا.
```

| التغطية الفعلية | المعنى | العلاج |
|---|---|---|
| ≈ الهدف | الفاصل صحيح | لا شيء |
| أقلّ من الهدف | الفاصل ضيّق جدًّا — تفاؤل زائد | وسّع بضاعفة σ |
| أعلى بكثير | الفاصل واسع — لا يُميّز | ضيّق بضرب σ في معامل أقلّ |

## 42.8 الميزات الإضافيّة (Feature Engineering)

الميزات الخارجيّة تُحسّن التنبّؤ أكثر من تعميق الشبكة:

| الميزة | لماذا تفيد | مثال |
|---|---|---|
| اليوم من الأسبوع | نمط أسبوعيّ | 0–6 |
| الشهر | نمط موسميّ | 1–12 |
| عطلة | قفزة/انخفاض | 0/1 |
| قيمة الأسبوع السابق | قرب قصير | $x_{t-1}$ |
| متوسّط 4 أسابيع | اتجاه | $\frac{1}{4}\sum x_{t-i}$ |

```python
import numpy as np

def add_features(series):
    """يُضيف ميزات زمنيّة إلى السلسلة."""
    n = len(series)
    t = np.arange(n)
    dow = (t % 52) % 7                       # يوم أسبوعيّ مبسّط
    month = (t % 52) // 4.33                 # شهر مبسّط
    lag1 = np.roll(series, 1)
    avg4 = np.convolve(series, np.ones(4) / 4, mode="same")
    feats = np.stack([series, dow, month, lag1, avg4], axis=-1)
    return feats.astype("float32")

feats = add_features(np.arange(100, dtype="float32"))
print(feats.shape)   # (100, 5)
# النتيجة المتوقعة: 5 ميزات لكلّ خطوة زمنيّة.
```

> **نصيحة:** ميزة «عطلة» وحدها قد تعطي تحسّنًا أكبر من ضعف عدد وحدات LSTM — لأنّها معلومة لا يستطيع النموذج اكتشافها من السلسلة وحدها.

## 42.9 الانحراف وإعادة التدريب

في الإنتاج، توزيع المبيعات يتغيّر — والنموذج المدرَّب على الفترة القديمة يضعف:

```python
import numpy as np

def drift_score(train_residuals, recent_residuals):
    """نسبة تغيّر متوسّط الخطأ — مؤشّر انحراف."""
    base = float(np.mean(np.abs(train_residuals)))
    recent = float(np.mean(np.abs(recent_residuals)))
    return (recent - base) / max(base, 1e-8)

# محاكاة
base_res = np.random.randn(100).astype("float32")
recent_res = np.random.randn(100).astype("float32") * 1.4
score = drift_score(base_res, recent_res)
print(f"drift = {score:+.2%}")
if score > 0.20:
    print("تنبيه: انحراف — أعد التدريب على البيانات الأحدث")
# النتيجة المتوقعة: درجة انحراف إيجابيّة تُطلق تنبيهًا.
```

**سياسة إعادة التدريب:**

| مؤشّر الانحراف | الإجراء |
|---|---|
| $< 10\%$ | لا شيء — مراقبة |
| 10–20% | مراجعة يدويّة |
| > 20% | إعادة تدريب على البيانات الأحدث |

## 42.10 مثال محلول: تنبّؤ بالمبيعات

**المهمة:** تنبّؤ بمبيعات أسبوعيّة من 26 أسبوعًا، وأفق 12 أسبوعًا.

**الخطوة 1 — خطّ الأساس.** naive MAE = 5.2 وحدة.

**الخطوة 2 — LSTM.** MAE = 4.3. **تحسّن 17%.**

**الخطوة 3 — ميزات إضافيّة.** اليوم من الأسبوع، الشهر، عطلات. MAE = 3.9. **تحسّن 9%.**

**الخطوة 4 — Walk-forward.** متوسّط MAE عبر 4 فترات = 4.1 — مستقرّ.

**الخطوة 5 — القرار.** النموذج يتفوّق على خطّ الأساس في كلّ الفترات، ويُعتمد. تحديث شهريّ لأنّ التوزيع يتغيّر.

## 42.11 مقارنة البنى

| البنية | MAE نموذجيّ | زمن التدريب | متى تستخدمها |
|---|---|---|---|
| naive forecast | مرجع | صفر | دائمًا أوّلًا |
| متوسّط النافذة | قريب من naive | صفر | سلسلة مستقرّة |
| LSTM | أقلّ 10–20% | متوسّط | نمط معقّد |
| LSTM + ميزات | أقلّ 20–30% | متوسّط | ميزات متاحة |
| Transformer | أقلّ 20–30% | مرتفع | بيانات كثيرة |

## 42.12 أخطاء شائعة في هذا الفصل

> **إنذار:** تقسيم عشوائيّ في السلاسل الزمنيّة. النتيجة: تسريب مباشر — النموذج يرى المستقبل. قسّم زمنيًّا.

> **تحذير:** التطبيع على كلّ البيانات. النتيجة: تسريب — المعدّل يحتوي معلومة من المستقبل. التطبيع يُحسب على التدريب فقط.

> **تنبيه:** التبويع قبل التقسيم. النتيجة: نافذة على الحدّ تحتوي بيانات من الفترتين. قسّم أوّلًا.

> **ملاحظة:** نموذج لا يتفوّق على خطّ الأساس. النتيجة: نموذج لا قيمة له — خطّ الأساس مرجع إلزاميّ.

> **قاعدة:** التنبّؤ بأفق أطول يعطي أخطاء أكبر — راجع الأفق قبل قرار التقبّل.

> **تحذير:** تنبّؤ نقطيّ بلا فاصل. النتيجة: قرار مخزون بلا هامش أمان — نفاد أو تخزين زائد.

## 42.13 تمارين

1. **حساب.** سلسلة بطول 260 أسبوعًا، ونافذة 26. كم نافذة تُنتَج؟ (المتوقع: $260 - 26 = 234$.)
2. **حساب.** تقسيم زمنيّ 70/10/20 على 260 أسبوعًا. كم أسبوعًا في كلّ فترة؟ (المتوقع: تدريب 182، تحقّق 26، اختبار 52.)
3. **حساب.** سلسلة القيم [100, 105, 110, 108, 112]. ما تنبّؤ naive للخطوة السادسة؟ (المتوقع: 112.)
4. **برمجة.** اكتب `make_windows(arr, window)` واطبع الشكل على سلسلة 200 خطوة ونافذة 30. (المتوقع: `(170, 30, 1)` و`(170,)`.)
5. **برمجة.** قسّم سلسلة زمنيّة إلى تدريب/تحقّق/اختبار بترتيب زمنيّ، واحسب `mean` و`std` على التدريب فقط. (المتوقع: لا تسريب.)
6. **برمجة.** قارن MAE بين LSTM وخطّ الأساس naive. (المتوقع: LSTM أقلّ.)
7. **إصلاح خطأ.** الكود التالي يُسرّب:
   ```python
   x_all, y_all = make_windows(series, 26)
   x_train, x_test = x_all[:180], x_all[180:]
   mean, std = x_all.mean(), x_all.std()
   ```
   (المتوقع: التطبيع على كلّ البيانات + التبويع قبل التقسيم — كلاهما تسريب.)
8. **برمجة.** طبّق walk-forward على 4 نوافذ واطبع MAE لكلّ فترة. (المتوقع: متوسّط مستقرّ.)
9. **تصميم.** نظام تنبّؤ بأفق 12 أسبوعًا. هل تستخدم نموذجًا واحدًا أو 12؟ (المتوقع: نموذج واحد بتكرار أو 12 نموذجًا — الأوّل أبسط.)
10. **برمجة.** احسب فاصل تنبّؤ 90% على مجموعة تحقّق. (المتوقع: فاصل يعتمد على انحراف الأخطاء.)
11. **تصميم.** نظام تنبّؤ مبيعات 500 منتج. صمّم خطّ التدريب الكامل. (المتوقع: تنظيف → تبويع → خطّ أساس → LSTM → walk-forward → خدمة.)
12. **تحليل.** لماذا تُحدَّث النماذج شهريًّا؟ (المتوقع: لأنّ توزيع البيانات يتغيّر — النموذج المدرَّب على الفترة القديمة يضعف.)

## 42.14 ملخص
- المشروع: تنظيف → تبويع → خطّ أساس → نموذج → walk-forward → خدمة.
- التقسيم زمنيّ، والتبويع بعد التقسيم، والتطبيع على التدريب فقط.
- خطّ الأساس مرجع إلزاميّ — نموذج لا يتفوّق عليه لا قيمة له.
- Walk-forward يُقدّر الأداء على عدّة فترات زمنيّة.
- فاصل التنبّؤ ضروريّ لقرار المخزون.
- النموذج يُحدَّث دوريًّا لأنّ التوزيع يتغيّر.
