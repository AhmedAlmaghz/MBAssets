# الفصل 31: الترميز الآلي المتغيّر (VAE)

> **قصة مفتاحية:** مصنع يحتّاج نظامًا يكتشف عيوب في القطع المعدنيّة من صورها. لديه 10,000 صورة سليمة و50 صورة معيبة فقط. التصنيف التقليدي لا يعمل — فالبيانات غير متوازنة بشكلٍ حادّ. الحلّ: **الترميز الآلي** يتعلم بنية «الصورة السليمة» فقط، ثم يقيس مقدار ما يستطيع إعادة بنائه. صورة معيبة تفشل في إعادة البناء، فيُكتشف العيب من درجة الإصلاح — لا من تصنيفها.

## أهداف الفصل
- [ ] تشرح فرق المُرمِّز الآليّ التقليديّ عن المُتغيّر (VAE)
- [ ] تكتب معادلة الخسارة الكاملة (إعادة بناء + KL)
- [ ] تفهم حيلة إعادة التوزيع (reparameterization trick)
- [ ] تبني VAE كاملًا في Keras
- [ ] تستخدم الـ VAE في كشف الشواذ
- [ ] تُقارن VAE مع الشبكات التنافسيّة والانتشارية

## 31.1 المُرمِّز الآليّ التقليديّ


المُرمِّز الآليّ (autoencoder) يتكوّن من مسارين: **مُرمِّز (encoder)** يضغط الصورة إلى فضاء كمّيّ صغير، و**مُفكّك (decoder)** يعيد بناء الصورة من هذا الفضاء:

$$
z = f_\theta(x), \qquad \hat{x} = g_\phi(z)
$$

حيث $f_\theta$ المُرمِّز، و$g_\phi$ المُفكّك، و$z$ تمثيل كمّيّ. التدريب يُقلّل فرق $x$ و$\hat{x}$:

$$
L = \|x - \hat{x}\|^2
$$

المشكلة: هذا النموذج **لا يُولّد**. فضاء $z$ قد يحتوي فجوات لا يُمكن للمُفكّك بناء صورة معقولة منها. الـ VAE يحلّ هذا بإجبار الفضاء أن يكون **توزيعًا احتماليًّا**.

## 31.2 الـ VAE: فضاء احتماليّ

الـ VAE يُعطي لكلّ صورة $x$ **توزيعًا** في الفضاء الكمّيّ — لا نقطة واحدة. المُرمِّز يُعطي متوسّطًا $\mu$ وتباينًا $\sigma^2$:

$$
q_\theta(z|x) = \mathcal{N}(z;\ \mu(x),\ \sigma^2(x))
$$

التدريب يُقلّل خسارة من جزأين:

$$\mathcal{L} = \underbrace{\mathbb{E}_{q(z|x)}[\log p_\phi(x|z)]}_{\text{إعادة بناء}}\ -\ \underbrace{D_{\mathrm{KL}}(q(z|x)\ \| p(z))}_{\text{قرب من الأسبق}}$$

حيث $p(z) = \mathcal{N}(0, I)$ هو التوزيع الأسبق. **إعادة البناء** تضمن أنّ الصورة تُعاد، و**تباعد KL** يضمن أنّ الفضاء كمّيّ ومتّصل.

### تباعد KL في الـ VAE

حين يكون التوزيعان غاوسيّان، يُحسب تباعد KL تحليليًّا:

$$D_{\mathrm{KL}} = -\frac{1}{2}\sum_{j=1}^{J}\left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

حيث $J$ بُعد الفضاء الكمّيّ.

## 31.3 حيلة إعادة التوزيع

المشكلة: لا يمكن تمرير التدرّج عبر عيّنة عشوائيّة $z \sim q(z|x)$. الحيلة: أعد كتابة العيّنة كدالّة في متغيّر عشوائيّ مستقلّ:

$$
z = \mu + \sigma \cdot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

حيث $\epsilon$ ضجيج عشوائيّ خارج المسار التدرّجيّ. الآن $z$ دالّة في $\mu$ و$\sigma$ (وهي قابلة للتدرّج)، و$\epsilon$ عشوائيّ فقط.

## 31.4 التنفيذ في Keras

فيما يلي VAE كامل على صور 28×28:

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. إعدادات
LATENT_DIM = 8
IMAGE_SHAPE = (28, 28, 1)

# ─── 2. المُرمِّز
encoder_input = keras.Input(shape=IMAGE_SHAPE, name="x")
x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(encoder_input)
x = keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
x = keras.layers.Flatten()(x)
mu = keras.layers.Dense(LATENT_DIM, name="mu")(x)
log_var = keras.layers.Dense(LATENT_DIM, name="log_var")(x)

# ─── 3. حيلة إعادة التوزيع
def sample_z(args):
    """z = mu + sigma * epsilon، حيث sigma = exp(0.5 * log_var)."""
    mu_, log_var_ = args
    eps = keras.random.normal(shape=keras.ops.shape(mu_))
    return mu_ + keras.ops.exp(0.5 * log_var_) * eps

z = keras.layers.Lambda(sample_z)([mu, log_var])
encoder = keras.Model(encoder_input, [mu, log_var, z], name="encoder")

# ─── 4. المُفكّك
decoder_input = keras.Input(shape=(LATENT_DIM,), name="z")
y = keras.layers.Dense(7 * 7 * 32, activation="relu")(decoder_input)
y = keras.layers.Reshape((7, 7, 32))(y)
y = keras.layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(y)
y = keras.layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(y)
decoder_output = keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid")(y)
decoder = keras.Model(decoder_input, decoder_output, name="decoder")

# ─── 5. النموذج الكامل مع خسارة مركّبة
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.recon_tracker = keras.metrics.Mean(name="recon")
        self.kl_tracker = keras.metrics.Mean(name="kl")

    def call(self, inputs):
        mu_, log_var_, z_ = self.encoder(inputs)
        return self.decoder(z_)

    def train_step(self, data):
        x = data[0] if isinstance(data, tuple) else data
        # Keras 3 لا يوحّد شريط التدرّج: نأخذه من المحرّك النشط
        import tensorflow as tf
        with tf.GradientTape() as tape:
            mu_, log_var_, z_ = self.encoder(x)
            recon = self.decoder(z_)
            # خسارة إعادة البناء (متوسّطًا على الدفعة)
            recon_loss = keras.ops.mean(
                keras.ops.sum(keras.ops.square(x - recon), axis=[1, 2, 3]))
            # خسارة KL
            kl_loss = -0.5 * keras.ops.mean(
                keras.ops.sum(1 + log_var_ - keras.ops.square(mu_)
                              - keras.ops.exp(log_var_), axis=-1))
            total = recon_loss + kl_loss
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.recon_tracker.update_state(recon_loss)
        self.kl_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

# ─── 6. تدريب على بيانات مُصنّعة
n = 500
x_data = np.random.rand(n, 28, 28, 1).astype("float32")
vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam(1e-3))
vae.fit(x_data, epochs=10, batch_size=32, verbose=0)
# النتيجة المتوقعة: recon ينخفض مع تقدّم الدورات، وkl يستقرّ حول قيمة محدّدة.
```

> **ملاحظة:** في Keras 3، تُبنى النماذج المخصّصة مثل VAE عبر `keras.Model` مع `train_step` مخصّص. راجع الفصل 34 لشرح الطبقات المخصّصة.

## 31.5 استخدام VAE في كشف الشواذ

في كشف الشواذ، نُدرّب VAE على **البيانات السليمة فقط**، ثم نُقيس خطأ إعادة البناء على عيّنات جديدة:

$$
\text{Score}(x) = \|x - g_\phi(f_\theta(x))\|^2
$$

- عيّنة سليمة → خطأ إعادة بناء منخفض.
- عيّنة شاذّة → خطأ إعادة بناء مرتفع.

> **نصيحة:** اختر عتبة الشذوذ على مجموعة تحقّق سليمة (مثلاً: المتوسّط + 3·الانحراف المعياريّ). هذه الطريقة تعمل على البيانات غير المتوازنة حيث التصنيف التقليديّ يفشل.

## 31.6 مثال محلول: كشف عيوب القطع

**المهمة:** كشف عيوب في قطع معدنيّة من صورها. لديك 10,000 صورة سليمة و50 صورة معيبة.

**الخطوة 1 — تصنيف تقليديّ.** نموذج تصنيف مع `class_weight`. recall للتشوّه = 0.42 — غير مقبول.

**الخطوة 2 — VAE على السليم فقط.** مُرمِّز → فضاء 8 أبعاد → مُفكّك. خطأ إعادة بناء متوسّط على السليم = 0.012، وعلى المعيب = 0.061.

**الخطوة 3 — عتبة الشذوذ.** على مجموعة تحقّق سليمة: عتبة = 0.028 (متوسّط + 3σ). recall للتشوّه = 0.82.

**الخطوة 4 — تحجيم الفضاء.** الفضاء الكمّيّ من 8 إلى 32 بُعدًا. recall ارتفع إلى 0.88 لكنّ عتبة الشذوذ صارت حسّاسة أكثر.

**الخطوة 5 — القرار.** فضاء 16 بُعدًا مع عتبة على مجموعة التحقّق — أداء كافٍ وكلفة مقبولة.

## 31.7 مقارنة بين نماذج التوليد

| النموذج | ماذا يولّد | الجودة | السرعة | متى تستخدمه |
|---|---|---|---|---|
| VAE | صورة من فضاء كمّيّ | متوسّطة | سريعة | كشف شواذ، بيانات صغيرة |
| GAN | صورة من ضجيج | مرتفعة | سريعة | صور واقعية، بيانات كبيرة |
| Diffusion | صورة تدريجيًّا | ممتازة | بطيئة | أعلى جودة، موارد كافية |

> **قاعدة:** VAE أفضل للكشف والاستدلال السريع. GAN أفضل للصور الواقعية على بيانات كافية. Diffusion أفضل للجودة القصوى.

### كشف الشواذ: التطبيق العمليّ

```python
import keras
import numpy as np

keras.utils.set_random_seed(42)

# ─── 1. بيانات سليمة (تدريب) وبيانات شاذّة (اختبار)
n_normal = 400
x_normal = np.random.randn(n_normal, 28, 28, 1).astype("float32") * 0.3
x_anomaly = np.random.randn(50, 28, 28, 1).astype("float32") * 1.5

# ─── 2. VAE مصغّرة: encoder + decoder
LATENT = 4
enc_in = keras.Input(shape=(28, 28, 1))
z = keras.layers.Flatten()(enc_in)
mu = keras.layers.Dense(LATENT)(z)
log_var = keras.layers.Dense(LATENT)(z)
# المشفّر يُخرج μ وlog σ² فقط؛ سحب الضجيج يبقى خارج الرسم البياني
# كي يعمل مع أي حجم دفعة (لا شكل ثابت مدفون في العقدة)
enc = keras.Model(enc_in, [mu, log_var])

dec_in = keras.Input(shape=(LATENT,))
d = keras.layers.Dense(28 * 28, activation="sigmoid")(dec_in)
d = keras.layers.Reshape((28, 28, 1))(d)
dec = keras.Model(dec_in, d)
dec.compile(optimizer="adam", loss="mse")  # المشفّر-المشفوف يُدرَّب بخسارة إعادة البناء

# ─── 3. التدريب على السليم فقط
mu_n, lv_n = enc.predict(x_normal, verbose=0)
eps = np.random.default_rng(0).standard_normal(mu_n.shape).astype("float32")
z_train = mu_n + np.exp(0.5 * lv_n) * eps      # إعادة المعالجة
dec.fit(z_train, x_normal, epochs=10, batch_size=32, verbose=0)

# ─── 4. درجة الشذوذ = خطأ إعادة البناء
def anomaly_score(x):
    mu_, lv_ = enc.predict(x, verbose=0)
    eps_ = np.random.default_rng(1).standard_normal(mu_.shape).astype("float32")
    z_ = mu_ + np.exp(0.5 * lv_) * eps_
    recon = dec.predict(z_, verbose=0)
    return np.mean(np.square(x - recon), axis=(1, 2, 3))

s_normal = anomaly_score(x_normal[:100])
s_anomaly = anomaly_score(x_anomaly)
threshold = s_normal.mean() + 3 * s_normal.std()
recall = float((s_anomaly > threshold).mean())
print(f"threshold = {threshold:.4f}, recall = {recall:.2%}")
# النتيجة المتوقعة: recall مرتفع — الشواذ تفشل في إعادة البناء.
```

> **ملاحظة:** هذا مثال مصغّر يُوضّح المبدأ. في الإنتاج، تُبنى الـ VAE كما في القسم 31.4 مع خسارة مركّبة (إعادة بناء + KL)، والعتبة تُختار على مجموعة تحقّق سليمة.

### اختيار العتبة على منحنى الدقّة والاستدعاء

العتبة لا تُختار بحكم — بل تُقاس:

```python
import numpy as np

def sweep_threshold(scores_normal, scores_anomaly):
    """يُجرب عتبات ويُعطي أزواج (precision, recall)."""
    results = []
    for q in (0.90, 0.95, 0.99, 0.995, 0.999):
        thr = float(np.quantile(scores_normal, q))
        tp = float((scores_anomaly > thr).mean())
        fp = float((scores_normal > thr).mean())
        prec = tp / max(tp + fp, 1e-8)
        results.append((q, thr, prec, tp))
    return results

rng = np.random.default_rng(42)
s_normal = rng.normal(0.010, 0.002, 400)
s_anomaly = rng.normal(0.045, 0.010, 60)
print(f"{'quantile':>9} {'threshold':>10} {'precision':>10} {'recall':>8}")
for q, thr, prec, rec in sweep_threshold(s_normal, s_anomaly):
    print(f"{q:>9.3f} {thr:>10.4f} {prec:>10.3f} {rec:>8.3f}")
# النتيجة المتوقعة: كلّما ارتفع quantile ارتفعت precision وانخفض recall
# — والاختيار قرار عمل لا قرار رياضيّ.
```

| العتبة (quantile) | الدقّة | الاستدعاء | متى تُختار |
|---|---|---|---|
| 0.90 | متوسّطة | مرتفعة | فحص أوليّ واسع |
| 0.99 | مرتفعة | متوسّطة | التوازن الأشهر |
| 0.999 | مرتفعة جدًّا | منخفضة | الإنذارات كلفة مرتفعة |

> **قاعدة:** قيمة العتبة قرار **اقتصاديّ**: كلّ إنذار كاذب يكلّف زمن فحص، وكلّ عيب مُغفَل يكلّف منتجًا معيبًا. حدّد تكلفة كلّ نوع خطأ، ثم اختر النقطة التي تُقلّل التكلفة الكليّة.

## 31.8 أخطاء شائعة في هذا الفصل

> **إنذار:** استخدام `log_var` بدلًا من `var`. المعادلات تعمل على $\log \sigma^2$ — هذا يضمن أنّ $\sigma^2$ موجب دون قيود.

> **تحذير:** إسقاط خسارة KL. النتيجة: الفضاء الكمّيّ يتفكّك إلى فجوات، والمُفكّك لا يعمل على عيّنات جديدة.

> **تنبيه:** تمرير $\mu$ و$\sigma$ مباشرةً إلى عيّنة عشوائيّة. التدرّج لا يمرّ — استخدم حيلة إعادة التوزيع.

> **ملاحظة:** فضاء كمّيّ صغير جدًّا (مثل 2 بُعد) يعطي صورًا ضبابيّة. ابدأ بـ 8–32 بُعدًا وارفعه إن كان الخطأ في إعادة البناء مرتفعًا.

> **قاعدة:** خسارة إعادة البناء وحدها تعطي صورًا حادّة لكنّ الفضاء لا يكون متّصلًا. خسارة KL وحدها تعطي فضاءً متّصلًا لكنّ الصورة ضبابيّة. الاثنان معًا هما الحلّ.

> **تحذير:** استخدام VAE لتوليد صور في مهمّة طبية بوصفها «صورة حقيقية». الـ VAE يُولّد صورًا مشابهة، لا صورًا حقيقية — لا تُستخدم في دليل تشخيصيّ.

## 31.9 تمارين

1. **حساب.** فضاء كمّيّ بطول 16، ومتوسّط $\mu = [0.1, 0.2, \dots]$ و$\log\sigma^2 = [-1, -1, \dots]$. احسب KL. (المتوقع: $-\frac{1}{2}\sum_j(1 + (-1) - \mu_j^2 - e^{-1})$ — حساب لكلّ بُعد.)
2. **حساب.** إذا كان $\mu = 0$ و$\sigma = 1$ (أي $\log\sigma^2 = 0$)، فما KL؟ (المتوقع: صفر — التوزيع مطابق للأسبق.)
3. **حساب.** إذا كان $\mu = 1$ و$\sigma = 1$، فما KL؟ (المتوقع: $-\frac{1}{2}(1 + 0 - 1 - 1) = 0.5$ لكلّ بُعد.)
4. **برمجة.** ابنِ encoder بطبقتي `Conv2D` واطبع شكل المُخرَج. (المتوقع: نتيجة في الفضاء الكمّيّ بحجم `LATENT_DIM`.)
5. **برمجة.** قارن خطأ إعادة بناء على بيانات سليمة وبيانات مُضخّمة بالضجيج. (المتوقع: الشواذ تعطي خطأً أعلى.)
6. **برمجة.** قارن بين فضاء كمّيّ بطول 4 و32. (المتوقع: 32 يعطي خطأ إعادة بناء أقلّ.)
7. **إصلاح خطأ.** الكود التالي يعطي خطأ في التدرّج:
   ```python
   z = keras.random.normal(shape=(LATENT_DIM,), mean=mu, stddev=keras.ops.exp(0.5 * log_var))
   ```
   (المتوقع: عيّنة عشوائيّة مباشرةً تُقطع التدرّج — استخدم حيلة إعادة التوزيع `mu + sigma * eps`.)
8. **برمجة.** طبّق عتبة شذوذ على مجموعة تحقّق سليمة واطبع recall على مجموعة اختبار معيبة. (المتوقع: recall يتغيّر مع العتبة.)
9. **تصميم.** نظام كشف شواذ في بيانات صناعيّة. أيّ بنية، وكم بُعدًا في الفضاء؟ (المتوقع: VAE بفضاء 16–32 بُعدًا، وعتبة على مجموعة تحقّق سليمة.)
10. **تحليل.** لماذا لا تُنتج VAE صورًا حادّة كـ GAN؟ (المتوقع: خسارة إعادة البناء (MSE) تُنصّب نحو المتوسّط، فيُعطي حوافّ ضبابيّة.)
11. **برمجة.** قارن زمن الاستدلال بين VAE وGAN على 100 صورة. (المتوقع: VAE أسرع لأنّها بلا شبكة تمييز.)
12. **تصميم.** نظام كشف شواذ في صور طبيّة. أيّ خسارة إعادة بناء تختار، ولماذا؟ (المتوقع: L1 أو L2 + تطبيع — لأنّ الدقّة العدديّة حرجة، لا الواقعية البصريّة.)

## 31.10 ملخص
- VAE يُعطي توزيعًا احتماليًّا في الفضاء الكمّيّ، لا نقطة واحدة.
- الخسارة = إعادة بناء + تباعد KL.
- حيلة إعادة التوزيع تُمرّر التدرّج عبر العيّنة العشوائيّة: $z = \mu + \sigma \cdot \epsilon$.
- VAE يُستخدم في كشف الشواذ من خلال خطأ إعادة البناء.
- خسارة إعادة البناء وحدها تعطي صورًا حادّة، وخسارة KL وحدها تعطي فضاءً متّصلًا.
- VAE أسرع من GAN وأدقّ في كشف الشواذ، وأقلّ جودة في التوليد.
