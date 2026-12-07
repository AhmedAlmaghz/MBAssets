هذا الملحق هو **قاموس الترجمة** بين المكتبتين: كل مفهوم في PyTorch مقابله في Keras 3، بصيغة عملية جاهزة للاستخدام. احفظه على بُعد يدك؛ ستنتقل بين المكتبين كثيراً في مشاريعك الحقيقية، وكل دقيقة توفّرها في البحث عن الاسم الصحيح هي دقيقة توفّرها في التطوير.


### خريطة سريعة: من المفهوم إلى شيفرة


**المقابلة الرئيسية بين PyTorch و Keras 3**

| المفهوم | PyTorch 2.14 | Keras 3.15 | ملاحظة |
|---|---|---|---|
| النموذج | `nn.Module` مع `forward` | `keras.Model` / `Sequential` | Keras Functional يقابل `nn.Sequential`تماماً |
| الطبقة الخطية | `nn.Linear(in, out)` | `Dense(units)` | نفس الرياضيات |
| الطبقة التلافيفية | `nn.Conv2d(in, out, k, stride, padding)` | `Conv2D(filters, k, strides, padding)` | ترتيب المعاملات معكوس |
| التطبيع (دفعة) | `nn.BatchNorm1d/2d` | `BatchNormalization` | Keras: axis=-1 افتراضياً |
| التطبيع (طبقة) | `nn.LayerNorm` | `LayerNormalization` | مهمّ في NLP |
| Dropout | `nn.Dropout(p)` | `Dropout(rate)` | نفس الدلالة |
| التسوية | `nn.Flatten()` | `Flatten()` |  |
| الخسارة (تصنيف) | `nn.CrossEntropyLoss()` | `keras.losses.SparseCategoricalCrossentropy()` | يعملان على logits مباشرة |
| الخسارة (انحدار) | `nn.MSELoss()` | `keras.losses.MeanSquaredError()` |  |
| المحسّن | `torch.optim.AdamW(params, lr=…)` | `keras.optimizers.AdamW(learning_rate=…)` | الكود بنفسه |
| جدول التعلّم | `CosineAnnealingLR`، `OneCycleLR` | `ReduceLROnPlateau`، `CosineDecay` | Keras 3 في `compile` أو `scheduler` |
| مقياس | `torchmetrics` (حزمة خارجية) | `keras.metrics.*` (مدمجة) | ميزة Keras |
| مجموعة البيانات | `torch.utils.data.Dataset` | `keras.utils.PyDataset` / `numpy` |  |
| محمّل الدفعات | `DataLoader` | `tf.data.Dataset` (نواة TF فقط) | لاحظ الفرق الجوهري |
| حلقة التدريب | تكتبها بنفسك | `model.fit()` | جوهر الفرق بين المكتبتين |
| التقييم | تكتب دالّة `evaluate` | `model.evaluate()` |  |
| التنبّؤ | `torch.no_grad()` + `inference` | `model.predict()` |  |
| التحقّق من الأشكال | `torchinfo.summary` | `model.summary()` |  |
| الحفظ | `torch.save(state_dict, path)` | `keras.saving.save_model(model, path)` | ``.keras`` ملف واحد |
| التحميل | `torch.load(path, weights_only=True)` | `keras.saving.load_model(path)` |  |
| التصدير | `torch.onnx.export`، `torch.jit.trace` | `model.export(path)` (Keras 3.9+) |  |
| الخلط العشوائي | `torch.manual_seed` | `keras.utils.set_random_seed` | الأخيرة تضبط كل المصادر |
| التسريع | `torch.compile(model)` | `model.compile(jit_compile=True)` | يعتمد على النواة |
| الدقة المختلطة | `torch.amp.autocast` + `GradScaler` | `keras.mixed_precision.set_global_policy` |  |
| التوزيع | `DistributedDataParallel` | `keras.distribute` |  |
| التفسير | `torchinfo`، `torchsummary` | `model.summary()`، `keras.utils` |  |


### نفس النموذج بالمكتبتين

النموذج التالي (MLP من طبقتين) هو نقطة المقارنة العملية. لاحظ أن **العدد نفسه من المعاملات والنتيجة نفسها** — الاختلاف في مقدار ما تكتبه أنت.


```python
# ---------- PyTorch ----------
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=256, out_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

model_pt = MLP()
opt_pt = torch.optim.AdamW(model_pt.parameters(), lr=1e-3, weight_decay=1e-2)
loss_pt = nn.CrossEntropyLoss()
```


```python
# ---------- Keras 3 ----------
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
import keras

model_ks = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Flatten(),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10),
])

model_ks.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-2),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy()],
)
```


> **ملاحظة:** ثلاث فروق تُحفظ **from_logits**: Keras يحتاج أن تُخبره أنّ المخرجات logits، وPyTorch يفترض ذلك افتراضياً في `CrossEntropyLoss`. **Dropout**: في PyTorch يجب استدعاء `model.eval()` لتعطيله؛ في Keras يتم ذلك تلقائياً داخل `evaluate()` و`predict()`. **الحفظ**: PyTorch يحفظ `state_dict` (الأوزان فقط) أو النموذج كاملاً بـ`torch.save(model)` (وهذا يحتاج `weights_only=False` عند التحميل — خطر أمني، فاحذر)؛ وKeras يحفظ ملف `.keras` واحداً يحتوي كل شيء.


### التحويل من PyTorch إلى Keras

أحياناً يكون لديك نموذج معمّى في PyTorch وتحتاج تشغيله داخل حزمة Keras (مثلاً في نظام إنتاجي موحّد). في هذه الحالة يسير عملياً كالتالي:


```python
# الحالة 1: إعادة بناء البنية في Keras ثم نسخ الأوزان
import torch
import keras

# على افتراض وجود model_pt (nn.Module)
weights = {k: v.detach().numpy() for k, v in model_pt.state_dict().items()}

# keras Dense Lovel: kernel (in, out)  vs  torch Linear.weight (out, in)
model_ks = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(256, activation="relu", name="dense_0"),
    keras.layers.Dense(10, name="dense_1"),
])

model_ks.get_layer("dense_0").set_weights([
    weights["net.0.weight"].T, weights["net.0.bias"]
])
model_ks.get_layer("dense_1").set_weights([
    weights["net.4.weight"].T, weights["net.4.bias"]
])
print("تم نقل الأوزان بنجاح")
```


> **ملاحظة:** انتبه لفخّ التبديل (transpose) في PyTorch، `nn.Linear.weight` شكله `(out, in)`، بينما في Keras، `Dense.kernel` شكله `(in, out)`. نقل الأوزان بلا تبديل (transpose) يعطي أرقاماً عشوائية بلا خطأ — أخطر أنواع الأخطاء لأن النموذج «يُدرَّب» لكنّه لا يتحسّن. لذلك: **تحقّق دائماً بمقارنة مخرجات النموذجين على نفس المدخل قبل المتابعة**.


### متى تختار ماذا: قرار سريع


**قرار اختيار المكتبة في الحالات العملية**

| الموقف | اختر | لماذا |
|---|---|---|
| نموذج جديد، ومهلة قصير | Keras | `fit` يختصر الحلقة كاملة |
| بحث في ورقة أو تعديل بنية غير قياسية | PyTorch | تحكّم كامل في كل خطوة |
| نقل نموذج PyTorch إلى نظام قائم على Keras | تحويل يدوي | انظر القسم السابق |
| خدمة استدلال فقط | أيّهما + ONNX | صدّر ONNX وشغّله بـonnxruntime |
| تدريب على TPU | Keras (نواة TF) | دعم TPU ناضج |
| تدريب على Apple Silicon | PyTorch أو Keras (نواة jax) | أداء MPS جيد |
| فريق مختلط المكتبتين | معيار واجهة + ONNX | تبادل النماذج عبر معيار مفتوح |


### قائمة تحقّق سريعة قبل الالتزام بمكتبة

في نهاية هذا الملحق، إليك قائمة أسئلة تُطرح في أول اجتماع تقني. ليست قائمة فضول، بل قائمة قرار: لكلّ سؤال إجابة تُغيّر الخيار.


**أسئلة تختار بها بين المكتبتين**

| السؤال | إن كانت إجابة «Keras» | إن كانت إجابة «PyTorch» |
|---|---|---|
| من سيقرأ الشيفرة بعدك؟ | فريق غير متخصّص | فريق بحثي |
| هل ستعدّل البنية أثناء التدريب؟ | لا | نعم |
| ما شكل التسليم؟ | خدمة أو ملفّ | نموذج مخصّص |
| هل تحتاج تصديراً إلى جهاز مدمج؟ | نعم | لا |
| ما إصدارك من Python؟ | ٣٫١٣ فأعلى | أيّ إصدار |


أمّا القاعدة الأخيرة في هذا الملحق، وهي التي تحلّ ٩٠٪ من الحالات: **ابدأ بـKeras إن كان أمامك مهامّ واضحة، وانتقل إلى PyTorch حين تكتشف أنّك تحتاج أن تلمس الشبكة نفسها**. هذا الانتقال ليس تراجعاً، بل تخصّص: كلّ مكتبة مُنشأة كي تُستخدم في مكانها.


### خريطة الطريق للمبتدئ: من الصفر إلى المشروع الأول

إن كنت تبدأ من الصفر، فالخريطة أدناه هي المسار الذي نصحّي به. الفكرة المحورية: **لا تتعلّم المكتبة قبل أن تفهم ما تفعله**.


**خطة الانتقال من الصفر إلى أول مشروع**

| الأسابيع | الهدف | الناتج |
|---|---|---|
| ١–٢ | Python و NumPy | مصفوفات وتدرّجات يدوية |
| ٣–٤ | المصفوفة والاشتقاق | فهم التدرّج من الصفر |
| ٥–٦ | خطّ أوّلي في PyTorch | مصنّف بسيط من الصفر |
| ٧–٨ | CNN والأوزان المدرَّبة | تصنيف صور |
| ٩–١٠ | Keras ونمذجة نفس المشروع | مقارنة المكتبتين |
| ١١–١٢ | مشروع كامل منشور | أول مشروع في المحفظة |


والسبب لإكمال خطّ أوّلي *يدوياً* قبل استعمال المكتبات: من كتب `backward` بنفسه مرة واحدة يفهم لماذا يتلاشى التدرّج، ولماذا يحتاج التطبيع، ولماذا معدّل التعلّم الصغير ضروري. بعد ذلك تصبح `loss.backward()` استدعاءً مألوفاً لا صندوقاً أسود.


### قاعدة التحويل: ما الذي ينجو من الرحلة؟

التحويل بين المكتبتين ليس عملية ميكانيكية. هناك أربعة أشياء يجب أن تنجو من الرحلة، وأربعة تفقد قيمتها بطبيعتها.


**ما ينجو وما لا ينجو عند التحويل من PyTorch إلى Keras**

| العنصر | الحالة | ملاحظة |
|---|---|---|
| قيم الأوزان | تنجو | مع مراعاة ترتيب الأبعاد |
| بنية الشبكة | تنجو | إن كانت الطبقات مدعومة |
| دالّة الخسارة | تُعاد صياغتها | ليست نفس الواجهة |
| معدّل التعلّم | يُعاد ضبطه | المجدولات مختلفة |
| حلقة التدريب | لا تنجو | تُكتب من جديد |
| منطق المعالجة المسبقة | لا ينجو | يُعاد كتابته كطبقات |
| سجلّ التدرّج | لا ينجو | يُعاد بناؤه |
| الاستدلال | ينجو | هو الهدف من التحويل |


والعمود الأهمّ في هذا الجدول هو العمود الأوسط. التحويل الذي يدّعي نقل «النموذج كاملاً» هو في الغالب كذبة: ما ينتقل فعلاً هو الأوزان والبنية، أمّا القراار التدريب فتبقى معك.


### أسرع طريقة للبدء: مشروع واحد باثنتين

أسرع طريقة لفهم الفرق بين المكتبتين هي كتابة النموذج نفسه مرّتين. لا تُطل مشروعاً كاملاً: يكفي مصنّف بسيط على ٣٠٠ صورة.


```python
# النسخة الأولى: PyTorch
import torch
import torch.nn as nn

torch_net = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

# النسخة الثانية: Keras — البنية نفسها، أربع أسطر
import keras
from keras import layers

keras_net = keras.Sequential([
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10),
])
```

**ماذا يحدث هنا؟** نفس البنية بالضبط؛ الفرق في التعبير: في PyTorch تسمّي الطبقات بمعاملاتها، وفي Keras تسمّيها بوظيفتها. **لماذا هذه القيمة؟** لأنّ مقارنة الكود بهذه الطريقة تكشف الفكرة `None` في مخرجات `PyTorch` يعني «هذه طبقة كثيفة بهذا الوزن»، بينما يقول `Keras` «هذه طبقة كثيفة بهذا العدد من الوحدات» — **النتيجة نفسها**.


### ملاحظتان أخريان توفّران وقتاً

**الأولى:** لا تقارن أداء المكتبتين على نفس المشكلة تماماً، بل قارن على نفس *البيانات* وبنفس الميزانية: نفس عدد الحقبات، ونفس حجم النموذج. وإلّا قارنت شبكتين لا نموذجين.

**الثانية:** Keras 3 يوفّر `keras.saving` لتصدير النموذج بصيغ `SavedModel` و`ONNX`، و`model.export` للعمل مع أطر أخرى. استعمل هذه الأدوات بدل كتابة كود تصدير يدوي، فهي تُعالج التفاصيل الدقيقة (توحيد الأبعاد، تثبيت النسخة، تضمين المعالجة المسبقة).

وقاعدة عملية أخيرة: **اختر مكتبة واحدة للمشروع**. المشاريع التي تستخدم المكتبتين بالتناوب تُضعف الفريق وتُضاعف أخطاء التحويل. إن اضطررت إلى الاثنين — بحث بـ`PyTorch` ونشر بـ`Keras` — فاجعل التحويل عند الحدّ واضح ومُختبَر.


##### ملخّص الملحق A

- كل مفهوم في PyTorch له مقابل في Keras 3 — استعمل الجدول كقاموس سريع.

- الفرق الجوهري: PyTorch يعطيك الحلقة، Keras يعطيك النتيجة.

- انتبه لترتيب معاملات الالتفاف ولtranspose الأوزان عند النقل.

- ONNX هو الجسر العملي بين المنصّات.

- وهذا ما سنغطّيه في الفصل السابع والعشرين.
