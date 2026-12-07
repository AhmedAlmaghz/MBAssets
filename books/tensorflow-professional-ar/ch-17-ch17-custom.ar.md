# الطبقات والنماذج المخصصة والتدريب المتقدم

> [!STORY] طلب فريق بحث أن تحتفظ طبقةٌ مخصصة بحالة داخلية وتحسب خسارة إضافية. عملت الطبقة على دفعة واحدة، ثم فشل تحميل النموذج على جهاز زميل. كان الحساب صحيحًا لكن واجهة البناء والحفظ ناقصة. كيف نصمم امتدادًا يشارك دورة حياة Keras؟

## أهداف الفصل
- [ ] تنفيذ Layer عبر `build` و`call` و`get_config`.
- [ ] إنشاء Model مخصص وتسلسله.
- [ ] كتابة `train_step` يتعامل مع المقاييس والأوزان.
- [ ] فصل السلوك المخصص القابل للاختبار عن واجهات Keras.


## وزن ينشأ مرة واحدة

يهيئ `__init__` الإعدادات، وينشئ `build(input_shape)` الأوزان المعتمدة على شكل الإدخال، ثم يصف `call` الحساب الأمامي. ينشئ `add_weight` متغيرًا تتبعه Keras وتحفظه. أعد الإعدادات القابلة للتسلسل من `get_config`، وسجل الفئة باسم واضح عند الحاجة إلى إعادة تحميلها.


```python
import keras
from keras import ops

@keras.saving.register_keras_serializable(package="Book")
class ScaledResidual(keras.layers.Layer):
    def __init__(self, initial_scale=0.1, **kwargs):
        super().__init__(**kwargs)
        self.initial_scale = initial_scale

    def build(self, input_shape):
        self.scale = self.add_weight(name="scale", shape=(), initializer="ones")
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.initial_scale * self.scale * inputs

    def get_config(self):
        return {**super().get_config(), "initial_scale": self.initial_scale}
```

هذا المثال يوضح دورة الطبقة، لا يضيف قدرة جديدة إلى تحويل الهوية. عند تحميل نموذج من ملف غير موثوق، لا تسمح باستيراد شيفرة مخصصة عشوائيًا؛ سجل الفئات وراجع مصدرها.

## خسائر ومقاييس وسلوك تدريب خاص

تجمع الخسارة الكلية أهداف المخرجات بوزن معلوم:

$$L_{total}=\sum_{k=1}^{K}\lambda_k L_k$$

`L_k` خسارة المخرج `k` و`λ_k` أهميته النسبية. اختلاف مقياس الخسائر قد يجعل الوزن العددي غير ممثل للأهمية دون تطبيع.

اختر خسارة مخصصة حين لا تمثل الخسارة القياسية الهدف بدقة، واحتفظ بحساباتها قابلة للاختبار على مصفوفات صغيرة. يحتاج `train_step` إلى حساب التوقع والخسارة، واستخراج التدرج وتحديث المحسن، ثم تحديث المقاييس وإرجاع قيمها. عند وجود `sample_weight` أو مخرجات متعددة يجب تمرير الأوزان لكل خسارة ومقياس كما هو متوقع؛ إغفالها يغيّر معنى التدريب بصمت.

| الامتداد | الواجهة الأساسية | مسؤولية الكاتب |
|---|---|---|
| Layer | `build`, `call`, `get_config` | أشكال وأوزان قابلة للحفظ |
| Model | `call` | تدفق النموذج |
| Custom train step | `train_step` | الخسارة والتدرج والمقاييس |
| Custom metric | `update_state`, `result` | تجميع صحيح عبر الدفعات |

## حالة واقعية: خسارة موزونة لعدة مخرجات

يتنبأ نموذج مصنع بنوع العيب وموقعه. مخرج التصنيف يستخدم خسارة فئوية، ومخرج القناع يستخدم Dice أو خسارة بكسلية. يختار الفريق أوزان الخسائر على التحقق، ويتابع كل مقياس على حدة. إذا طغى مخرج على الآخر، يفحص مقاييس الوحدات وتوزيع الأهداف قبل تغيير البنية.

## أمثلة تنفيذية إضافية

### طبقة قابلة للتسلسل

```python
@keras.saving.register_keras_serializable(package="Book")
class Scale(keras.layers.Layer):
    def build(self, input_shape):
        self.weight = self.add_weight(shape=(), initializer="ones")
    def call(self, inputs):
        return self.weight * inputs
```

### تحميل النموذج

```python
model.save("custom.keras")
restored = keras.models.load_model("custom.keras")
```


## تعديل `train_step` دون كسر Keras

عند تجاوز `train_step`, حافظ على صيغة Keras للبيانات: الزوج `(x,y)` أو الثلاثي `(x,y,sample_weight)`. استخدم `keras.utils.unpack_x_y_sample_weight`، وحسب إصدار Keras الحالي استخدم `compute_loss` لمعالجة خسائر compile وregularization. حدّث كل مقياس على بيانات الدفعة وأعد قاموسًا بأسماء ثابتة لتظهر القيم في السجل.

```python
class Trainer(keras.Model):
    def train_step(self, data):
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred,
                                     sample_weight=sample_weight)
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss)
            else:
                metric.update_state(y, y_pred, sample_weight=sample_weight)
        return {metric.name: metric.result() for metric in self.metrics}
```

اعتبر المثال قالبًا يراجع وفق إصدار Keras، وعرّف `test_step` إن كان evaluate يجب أن يعكس السلوك نفسه. اختبر sample weights يدويًا على أمثلة قليلة، لأن المتوسط الموزون يختلف عن متوسط المتوسطات عند تفاوت حجم الدفعات. في المخرجات المتعددة افصل الخسائر والمقاييس بأسماء واضحة.

## الأقنعة والحالة في call

قد يستقبل `call(inputs, training=None, mask=None)` وضع التدريب والقناع. مرر `training` إلى Dropout وBatchNorm عند بناء طبقة ملتفة، ومرر mask إلى طبقة الانتباه. تجاهل القناع لا يسبب دائمًا استثناءً؛ قد يكون الخلل صامتًا ويجعل النموذج يتعلم من padding. اختبر مدخلًا بطول قصير مع حشو إضافي وتأكد من ثبات النتيجة.

## التهيئة والتسلسل والتحميل

أنشئ الأوزان مرة واحدة في `build` عبر `add_weight`، ثم نفذ `super().build(input_shape)`. أعد كل إعدادات الطبقة من `get_config`، وسجل الكلاس باستخدام `register_keras_serializable`. صيغة `.keras` تحفظ التهيئة والأوزان لكنها لا تضمن وجود تعريف Python المخصص عند التحميل. افتح الملف في عملية جديدة بعد استيراد الحزمة المسجلة وقارن التنبؤات؛ هذا يختبر العقد الحقيقي للنشر.

اترك `safe_mode=True` عند التحميل الطبيعي. لا تحمل ملفات نموذج غير موثوقة تعطّل فحوص التسلسل؛ استخدام كائنات مخصصة يعني أن الشيفرة المرتبطة بها جزء من سطح الثقة. دوّن مصدر الملف وبصمته واعتمادات التشغيل.

## عزل أخطاء التدرج

إذا لم تتغير الأوزان، تحقق أن `trainable_variables` غير فارغة وأن التدرجات ليست `None`. افحص هل عملية الحساب داخل `GradientTape`، وهل تحولت Tensor إلى NumPy، وهل الطبقة أنشأت وزنًا جديدًا عند كل استدعاء. جرّب أن تفرط على دفعة واحدة أولًا؛ نجاح هذا الاختبار يثبت أن مسار النموذج والخسارة يمكنهما حفظ مثال صغير.

## مقاييس مخصصة ذات حالة

المقياس الذي يحسب المتوسط يجب أن يحتفظ بمجموع القيم وعددها بدل متوسط كل batch ثم متوسط الدفعات. عند وجود sample weights، عرّف هل المقام مجموع الأوزان أم عدد الأمثلة. Keras Metric يتيح `update_state`, `result`, و`reset_state`; اسم المقياس يصبح مفتاحًا في logs. اختبر حالتين دفعة غير متساويتين يدويًا، ثم تأكد من reset بين التدريب والتقييم.

## `add_loss` وقيود الطبقة

يمكن لطبقة مخصصة إضافة عقوبة تعتمد تفعيلاتها باستخدام `self.add_loss`, فتدخل في خسارة النموذج. هذا مناسب لنشاط latent أو قيود تمثيل، لكن يجب أن تعرف هل تتجمع مرة لكل استدعاء أو لكل batch. سجل قيمة العقوبة منفصلة أثناء التطوير. في Keras الحديثة، لا تعتمد على واجهة `add_metric` القديمة في call بلا مراجعة الوثائق؛ مقاييس Model وMetric أكثر صراحة.

## دعم أكثر من مخرج وsample weights

نموذج multi-output قد يرجع قاموسًا للمخرجات. اجعل أسماء outputs ثابتة، واربط losses وmetrics بالأسماء بدل ترتيب قائمة يصعب تذكره. `sample_weight` قد يكون لكل مثال أو لكل خطوة زمنية أو لكل بكسل؛ شكل الوزن يجب أن يبث فقط على المحاور المقصودة. أضف اختبارًا يغير وزن مثال واحد ويتأكد من أثره في الخسارة المتوقعة.

## `tf.function` والتوافق مع التصدير

الطبقة التي تستخدم Python side effects أو شكلًا يتغير اعتمادًا على قيمة Tensor قد لا تتصرف كما تتوقع عند التتبع. اختبر eager وgraph. العمليات المخصصة باستخدام `keras.ops` قد تكون أكثر قابلية للعمل عبر backends من استخدام TensorFlow مباشرة، لكن إذا اخترت TensorFlow-specific API فاكتب ذلك في عقد الطبقة. ليعمل export، يجب أن تكون المدخلات والموارد والتوقيع قابلة للتتبع ضمن runtime المستهدف.

## خطة اختبار طبقة احترافية

- تحقق من `compute_output_shape` أو مواصفات الخرج تلقائيًا.
- اختبر dtype float32 وmixed precision إن كانت مدعومة.
- افحص gradient على كل وزن قابل للتعلم.
- احفظ النموذج ثم أعد تحميله وقارن المخرجات.
- جرب batch size متغيرًا ومدخلًا مع mask.
- شغل `train_step` على batch واحدة ثم قارن loss مع الحساب اليدوي.

اختبارات الطبقة لا تضمن صحة علمية للهدف، لكنها تمنع أن يصبح خطأ plumbing جزءًا من ورقة أو خدمة.

## طبقة Attention مصغرة

طبقة الانتباه المخصصة تحتاج Q/K/V projections وقناعًا وسلوك dropout اختياريًا. قبل إعادة تنفيذها يدويًا، جرّب `keras.layers.MultiHeadAttention`؛ إذا كان الهدف تعليمًا أو متطلبًا بحثيًا خاصًا، قارن مخرجات الطبقة المخصصة بالمرجع على أبعاد صغيرة، ثم قارن gradients. احتفظ بمعادلة لكل محور وحجم Tensor لتجنب تبديل sequence وhead بالخطأ.

## حساب الخسارة لعدة أهداف

عند multi-output، قيمة `self.compute_loss` تشمل خسائر compile وإضافات add_loss. لا تضف هذه الخسارة مرتين في loop. إذا استعملت `sample_weight` لكل output، مرر dict مطابقًا لمفاتيح المخرجات. اختبر الحالات: بدون أوزان، وزن موحد يعادل baseline، ووزن يضاعف مساهمة مثال واحد. افحص أن custom metric يأخذ الحقيقة والتوقع من المخرج الصحيح.

## توزيع الطبقة المخصصة

تأكد أن `get_config` يعيد إعدادات primitive serializable، وأن `from_config` لا يحتاج معلومات خارجية مؤقتة. إذا كانت الطبقة تعتمد lookup table أو asset ملف، سجله بآلية assets. استخدم symbolic shape بدل قراءة قيمة Tensor في Python وقت بناء الرسم. جرّب save/load ثم `model.export`; بعض الوظائف تدعم `.keras` لكنها لا تحول تلقائيًا إلى LiteRT.

## التوافق بين backends

Keras 3 متعدد backend. طبقة مكتوبة حصريًا بـ `tf.*` قد تعمل على TensorFlow فقط. إذا أردت دعم JAX/Torch، استخدم `keras.ops` وواجهات Keras abstract. وثق backend المطلوب واكتب CI لكل backend تدعمه. لا تدع ادعاء «Keras layer» يعني تلقائيًا توافقًا عامًا.

## فشل مختبر التدريب المخصص

اختبر أولًا layer forward، ثم gradient، ثم optimizer update، ثم metrics، ثم checkpoint. إذا اختلفت loss عن `fit` القياسي، افحص regularization وsample weight وdistributed reduction. في تعدد الأجهزة، يجب أن تقلل losses بالمقياس العالمي المقصود. هذا التدرج يعزل العطل بدل تصحيح train_step كامل دفعة واحدة.

## دورة تدريب مخصصة عند الضرورة

استخدم `train_step` إذا احتجت حسابات لا يعبر عنها compile، مثل تحديثات متعددة أو adversarial objective. custom loop الكامل يجعلك مسؤولًا عن callbacks والتوزيع وcheckpointing وresume وmetrics. ابدأ بمقارنة نتيجته مع `fit` القياسي على نفس batch، ثم أضف سلوكًا واحدًا. فشل loop لا يعني أن Keras `fit` محدود بالضرورة.

## اختبار الطبقة عبر الأشكال والأنواع

اختبر batch dimension متغيرًا وdtype معلومًا، وgradient لكل وزن، وmask على تسلسل يحوي padding. احفظ نموذجًا يحوي الطبقة وأعد تحميله في process نظيفة بعد استيراد package. اختبر `.export` إذا كان الاستدلال يحتاج LiteRT أو SavedModel؛ نجاح `.keras` لا يضمن أن العملية قابلة للتحويل.

## دعم backend ومراجعة الشفرة

استخدام `keras.ops` يحافظ على توافق أوسع في Keras متعددة backend، أما `tf.*` فيربط الطبقة بـ TensorFlow. صرح بذلك في التوثيق والـ dependency. راجع API الحالية بدل كود قديم يستخدم loss/metric methods تمت إعادة تشكيلها. ثبّت إصدار Keras في CI وشغل tests صغيرة على save/load وgradient.

## واجهة عامة وصيانة طويلة الأجل

استخدم أسماء متغيرات وconfig مستقرة، واكتب migration إذا تغير شكل الوزن. الطبقة المنشورة تدخل في checkpoints ومكتبات أخرى؛ لا تغير ترتيب القنوات أو serialization بصمت. سجل نسخة الـ package التي تعرّف الكائن وقت الحفظ والتحميل.

## قراءة سجل التدرجات

أثناء التطوير، سجل norm للتدرجات وعدد المتغيرات التي وصلها gradient. إذا كانت `None`، افحص tape وقطع graph أو متغيرًا غير trainable. أزل التسجيل المكلف قبل benchmark النهائي.

## دورة مراجعة على دفعة واحدة

اختبر المدخل والخرج والخسارة والتدرج ووزن العينة على batch صغيرة ذات أرقام يمكن حسابها. لا تبدأ بتشغيل مجموعة كاملة حين تكون الطبقة جديدة؛ فالفحص العددي يكشف أخطاء reduction والمحاور قبل أن تصبح مكلفة.

## أخطاء شائعة
> [!WARNING] إنشاء وزن داخل `call` يعيد إنشاء الحالة أو يفشل تتبعها؛ أنشئه في `build` عبر `add_weight`.
> [!DANGER] كائن مخصص بلا `get_config` أو تسجيل قد يمنع التحميل في بيئة جديدة.

## تمارين
1. اكتب طبقة تضيف انحيازًا قابلًا للتعلم. (المتوقع: وزن في `build`.)
2. أعد بناء طبقتك من config. (المتوقع: إعدادات متطابقة.)
3. أضف metric لمتوسط خطأ مطلق. (المتوقع: تجميع عبر الدفعات لا متوسط المتوسطات.)
4. اشرح موضع تطبيق `sample_weight`. (المتوقع: قبل تجميع الخسارة.)
5. صمم `train_step` لمخرجين. (المتوقع: خسارتان وتدرجات ومقاييس.)
6. أعد تحميل `.keras` في عملية جديدة. (المتوقع: تسجيل أو توفير الطبقة.)

## ملخص
- افصل تهيئة الأوزان عن الحساب الأمامي.
- قابلية التسلسل جزء من تصميم الطبقة، لا خطوة نشر لاحقة.
- التدريب المخصص يجب أن يحافظ على الأوزان والمقاييس وعقد البيانات.
