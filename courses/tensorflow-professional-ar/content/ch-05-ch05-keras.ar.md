# Keras: من الفكرة إلى النموذج

> [!STORY] احتاج فريقٌ إلى تقدير زمن توصيل الطلب. بدأت الفكرة بثلاث طبقات، ثم ظهرت حاجة إلى فرع يتعامل مع نوع المركبة وآخر مع المسافة. تحوّل السؤال من «كيف أكتب طبقة؟» إلى «كيف أنظم النموذج وأقيسه وأحفظه؟». هنا تصبح Keras واجهة دورة العمل كاملة.

## أهداف الفصل
- [ ] اختيار Sequential أو Functional أو subclassing وفق شكل الحساب.
- [ ] ربط طبقات النموذج بالأشكال والخسارة والمقياس.
- [ ] تنفيذ compile وfit وevaluate والحفظ.
- [ ] التمييز بين ملف `.keras` وواجهة export.


## أي بنية تناسب الحساب؟

تسلسل خطي من المدخل إلى المخرج يناسبه `Sequential`. إذا كان هناك مدخلان أو تخطٍّ بين الطبقات أو أكثر من مخرج، يصف Functional API الرسم صراحة. أما subclassing فيفيد حين يحتاج النموذج سلوكًا مخصصًا، لكنه يزيد مسؤولية البناء والتسلسل والتصحيح.


| الأسلوب | نقاط القوة | الكلفة |
|---|---|---|
| Sequential | قصير وواضح للتتابع | لا يصف تفرعًا عامًا |
| Functional | رسم صريح متعدد المدخلات والمخرجات | يتطلب فهم تدفق الأشكال |
| Subclassing | تحكم كامل في السلوك | يتطلب عناية بالبناء والحفظ |

```python
import keras
from keras import layers

inputs = keras.Input(shape=(8,), name="order_features")
x = layers.Dense(32, activation="relu")(inputs)
x = layers.Dropout(0.1)(x)
outputs = layers.Dense(1, name="delivery_minutes")(x)
model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="mse", metrics=[keras.metrics.MeanAbsoluteError()])
model.summary()
```

## الخسارة والمقياس يجيبان عن سؤالين مختلفين

في الانحدار البسيط، متوسط مربع الخطأ يكتب على الصورة التالية:

$$MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2$$

`N` عدد الأمثلة، و`y_i` الهدف الحقيقي، و`ŷ_i` التنبؤ. تضاعف العقوبة عند تضاعف مقدار الخطأ.

الخسارة توجه التحسين بالتدرج، أما المقياس فيلخص جودة نحتاج إلى قراءتها. في الانحدار، متوسط مربع الخطأ يعاقب الخطأ الكبير أكثر من متوسط الخطأ المطلق. في تصنيف متعدد الفئات مع logits، استخدم خسارة تقبل `from_logits=True` بدل تطبيق softmax مرتين. شكل المخرج وعدد الوحدات جزء من العقد بين البيانات والخسارة.

```python
import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(42)
x = np.random.default_rng(42).normal(size=(256, 8)).astype("float32")
y = (2 * x[:, :1] - x[:, 1:2]).astype("float32")
model = keras.Sequential([layers.Input((8,)), layers.Dense(16, activation="relu"), layers.Dense(1)])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
history = model.fit(x, y, validation_split=0.2, epochs=5, batch_size=32, verbose=0)
print(model.evaluate(x[:32], y[:32], verbose=0))
# المتوقع: خسارة وMAE عدديان، وتتغير القيم مع التدريب.
```

يفصل `validation_split` جزءًا من البيانات التي مررتها، لكنه لا يصنع تقسيمًا زمنيًا أو طبقيًا مناسبًا تلقائيًا. جهّز `validation_data` صراحة عندما يعتمد تصميم المسألة على ترتيب زمني أو مجموعات متشابهة.

## دورة الحفظ والنشر

احفظ النموذج القابل لإعادة التحميل بصيغة `.keras`. في Keras 3، `model.export(path)` ينشئ SavedModel للاستدلال؛ لا تخلط الملفين. احتفظ أيضًا بإعداد المعالجة المسبقة، وإصدارات الحزم، وعتبة القرار، لأن وزن النموذج وحده لا يحدد سلوك النظام.

```python
model.save("delivery.keras")
loaded = keras.models.load_model("delivery.keras")
loaded.export("delivery_savedmodel")
```

## حالة واقعية: الطلبات بفرعين

قد يستخدم تقدير التوصيل مدخلًا عدديًا للمسافة ومدخلًا فئويًا لنوع المركبة. يبني Functional API فرعين، ثم يدمجهما قبل المخرج. يحفظ الفريق النموذج مع عقد المدخلات، ويرفض في الخدمة قيمًا غير محددة بدل تمريرها بصمت.

## خط أساس كامل من البيانات إلى القياس

النموذج الذي يصنف قيمة لا يصبح تجربة قابلة للتكرار لمجرد أن `fit` انتهى. يجب تعريف تقسيم يطابق شكل الاستخدام، واختيار baseline واضح، وتسجيل معيار قبول قبل البحث في الطبقات. في تصنيف غير متوازن، قد يضلل `accuracy`؛ أضف precision وrecall أو AUC، واحسبها على التحقق لا على بيانات التدريب فقط. عند استخدام `validation_split`، تذكر أن Keras يأخذ جزءًا من المصفوفات المقدمة ولا يضمن تقسيمًا طبقيًا أو زمنيًا.

الـ callbacks تنظم أحداث التدريب. `EarlyStopping` يوقف عندما يتوقف المقياس عن التحسن، و`ModelCheckpoint` يحفظ أفضل حالة، و`TensorBoard` يسجل المنحنيات. راقب المقياس في الاتجاه الصحيح؛ `val_auc` يحتاج تعظيمًا بينما `val_loss` يحتاج تقليلًا. لا تحفظ «آخر نموذج» فقط إن كنت ستختار على أفضل حقبة، ولا تستخدم الاختبار لاختيار عدد epochs.

## مدخلان ومخرجان في Functional API

عندما يكون تدفق الحساب رسمًا لا سلسلة، سمّ المدخلات والمخرجات. هذا يجعل توقع الخدمة أوضح ويقلل أخطاء تبديل القيم:

```python
import keras
from keras import layers

distance = keras.Input(shape=(1,), name="distance_km")
vehicle = keras.Input(shape=(), dtype="string", name="vehicle_type")
lookup = layers.StringLookup(output_mode="one_hot")
lookup.adapt(["bike", "car", "van"])
category = lookup(vehicle)
x = layers.Concatenate()([distance, category])
x = layers.Dense(32, activation="relu")(x)
minutes = layers.Dense(1, name="minutes")(x)
late_probability = layers.Dense(1, activation="sigmoid", name="late")(x)
model = keras.Model({"distance_km": distance, "vehicle_type": vehicle},
                    {"minutes": minutes, "late": late_probability})
```

في التطبيق الفعلي يجب تكييف `StringLookup` على قيم التدريب أو توفير مفرداته الثابتة، وتحديد معالجة قيم OOV. إذا كان هناك مخرجان، اكتب خسارة ومقياسًا لكل واحد، وافحص مساهمة كل هدف. أوزان الخسائر ليست مجرد معاملات تجميل؛ قد تجعل التحسين يركز على مهمة على حساب الأخرى.

## الحفظ الآمن ودورة النشر

صيغة `.keras` تحفظ إعداد النموذج والأوزان وحالة المحسن عند توفرها. لا تحتوي شيفرة Python لتعريف الكائنات المخصصة؛ سجل الطبقات أو مرر `custom_objects` من شيفرة موثوقة عند التحميل. Keras الحديثة تستخدم وضع تحميل آمن افتراضيًا لرفض deserialization غير الموثوق لبعض الكائنات. لا تعطّل `safe_mode` لمجرد إسكات خطأ ملف مجهول.

افصل ملف إعادة التدريب عن artifact الاستدلال، وسجل بصمة النموذج ونسخة المعالجة. قبل إتاحة الإصدار، أعد تحميله في عملية جديدة وتحقق من أن مدخلات حقيقية تعطي نتائج مناظرة. النموذج المحفوظ دون أداة تحويل السمات أو ترتيب الفئات ليس منتجًا قابلًا للتشغيل.

## عقود التدريب: خسارة، مقياس، ووزن عينة

حدد ما إذا كانت labels فهارس صحيحة أو متجهات one-hot، ثم اجعل شكل المخرج وخسارته مطابقين. Sparse categorical loss تقبل رقم فئة واحدًا لكل مثال، أما categorical loss فتتوقع توزيعًا على الفئات. عند تمرير logits أوقف softmax في المخرج واستعمل `from_logits=True`; وعند إخراج احتمالات استخدم خسارة متوافقة معها. هذا الاختيار يؤثر في الاستقرار العددي ويمنع تكرار softmax.

`sample_weight` يغير مساهمة الأمثلة في loss وmetrics إذا كانت المقاييس تدعمه. استخدمه لأهمية موثقة أو سياسة وزن، لا كحل آلي لكل عدم توازن. راقب مؤشرات الفئة النادرة منفصلة؛ متوسط الدقة قد يخفي collapse إلى الأغلبية. لو عندك عدة مخرجات، حدد `loss_weights` علنًا وسجل خسارة كل مخرج كي تعرف أي هدف لم يعد يتعلم.

## بناء input pipeline مع Keras

`fit` يقبل NumPy arrays و`tf.data.Dataset` وPyDataset وغيرها. عند ملف بيانات كبير أو معالجة متوازية، Dataset يعطيك تحكمًا في القراءة والخلط والدفعة. حدد `steps_per_epoch` فقط عند حاجة معروفة؛ الخطأ فيه قد يوقف التدريب قبل مرور البيانات أو يعيد أمثلة غير محدودة. callback لا يحل محل تقسيم validation؛ جهز تحققًا مستقلاً يتوافق مع توزيع الاستخدام.

## اكشف انهيار التعلم بالتشخيص

ارسم loss وmetric للتدريب والتحقق. إذا كان كلاهما سيئًا، افحص labels، شكل المخرج، learning rate، وfeature scale. إذا كان التدريب ممتازًا والتحقق ضعيفًا، افحص overfitting والتسرب واختلاف المجموعتين. إذا ظلت loss ثابتة، جرّب overfit على 16 مثالًا؛ يفترض أن يستطيع نموذج مرن تقليل خسارتها. فشل هذا الاختبار غالبًا خلل في تدفق gradients أو target mapping.

## قابلية إعادة الإنتاج

ثبت البذور عبر `keras.utils.set_random_seed`, لكن وثق أن التكرارية قد تظل متأثرة بنوع الجهاز والعمليات غير الحتمية. احفظ config لكل تجربة: بنية النموذج، optimizer وlearning rate، batch size، تقسيم البيانات، seed، preprocessing، ومقياس الاختيار. لا تخزن history بلا ربطه بإصدار الكود. الباحث يحتاج مقارنة عادلة؛ المطور يحتاج rollback وإعادة إنشاء.

## Model subclassing ومتى تحتاجه

ابدأ بـ Sequential أو Functional لأنهما يقدمان config ورسمًا يسهل فحصه. انتقل إلى subclassing عندما تحتاج تدفقًا يعتمد حالة أو سلوكًا متكررًا لا يعبر عنه الرسم المعتاد. نفذ `get_config` إذا أمكن، وابنِ جميع المتغيرات مرة واحدة، واختبر serialization. المرونة الزائدة تجعل الرسم والتحويل إلى LiteRT أو Serving أصعب؛ لا تستخدم subclassing لمجرد أنه يبدو أكثر احترافًا.

## فصل البحث عن التقييم النهائي

استخدم train لتعلم الأوزان، وvalidation لاختيار حجم الشبكة والعتبة والحقبة، وtest للتقدير النهائي مرة بعد تثبيت الخطة. إذا جربت عشرات إعدادات النموذج على test، فهو لم يعد test مستقلًا. في بيانات زمنية أو طبية، قد يكون تقسيم الأمثلة عشوائيًا غير صالح؛ استخدم تاريخًا مستقبليًا أو GroupKFold بحسب وحدة الاستقلال. اذكر عدد الأمثلة والأشخاص والمصادر، لا نسبة التقسيم فقط.

## Keras callbacks تعاقد وليست سحرًا

يحتاج EarlyStopping إلى اسم مقياس موجود في logs؛ خطأ `monitor="val_accuracy"` مع عدم تعريف metric قد يمنع الإيقاف المقصود. استخدم `mode="max"` لمقياس أعلى أفضل، و`restore_best_weights=True` كي لا تستعيد آخر أوزان بعد تدهور. ModelCheckpoint يحفظ الملف وفق save format المطلوب. TensorBoard callback يكتب event logs؛ منذ TensorFlow 2.21 لم يعد TensorBoard اعتمادًا ضمنيًا في الحزمة، فثبته مباشرة في بيئة المشروع عند استعماله.

## فحص قبل الإنتاج

اختبر inference على حالات حدية: دفعة من مثال واحد، دفعة كبيرة، قيمة OOV، عنصر مفقود، وطول تسلسل عند الحد. تحقق أن ترتيب أسماء المخرجات ثابت. قارن الأصل والمحمّل من `.keras`، ثم صدّر inference وقارن النتائج بعد التحويل ضمن tolerance مسجل. احفظ أيضًا tokenizer أو lookup vocabulary، feature schema، threshold، ونسخة preprocessing. الأثر الصحيح هو «نموذج + عقد + معالجة + إعداد قرار».

## دورة تعلم بحسب المستوى

المبتدئ يطبق `fit` ويتعلم شكل البيانات والخسارة. المتوسط يقارن Functional/Sequential وcallbacks وmetrics على مشكلة معلومة. المحترف يخصص data pipeline وserialization وCI. الخبير يفحص contract عبر backend أو runtime ويحدد دلالات القياس وتكلفته. لا تنتقل إلى custom loop قبل أن تفسر سلوك `fit` على baseline.

## أمثلة تنفيذية إضافية

### إدارة التدريب عبر callbacks

```python
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint("best.keras", save_best_only=True),
]
# مرّر callbacks=callbacks إلى model.fit(...)
```

### توقع دفعة

```python
predictions = model.predict(x[:4], verbose=0)
print(predictions.shape)
```


## مواصفات التشغيل والتسليم

أرفق model summary واسم المدخل وشكل الدفعة والتحويلات وthreshold وmapping الفئات ونسخ الحزم ومقاييس validation. أنشئ smoke inference بمدخل اصطناعي وfixture منزوع الحساسية. عند تحديث النموذج، قارن الإصدارات على مجموعة ثبات. المستهلك يحتاج عقدًا صغيرًا واضحًا لا دفتر التدريب كاملًا.

## تحقق من التسمية والتوزيع

اطبع label وتوقعًا واحدًا بجانب المدخل قبل تشغيل fit. عند sparse labels، تأكد أن المعرفات تبدأ من المجال المتوقع ولا تحتوي قيمة خارج عدد الوحدات. اختبر mapping الفئات بعد reload، لأن ترتيب القائمة قد يتغير بين train وAPI.

## استدلال بدفعات صغيرة

خدمة التنبؤ قد ترسل مثالًا أو مجموعة؛ اختبر الحالتين، وراقب إن كانت المخرجات تحتفظ بمحور batch. لا تستخدم `squeeze` بلا محور محدد، فقد يزيل بعدًا صحيحًا عند batch size=1.

## اختيار metric مرتبط بالتكلفة

قد يكون false negative أغلى من false positive. عرّف مصفوفة تكلفة القرار، ثم اختر threshold على validation مع إبقاء test لتقدير نهائي. إذا تغيرت prevalence في الإنتاج، أعد تقييم calibration والعتبة عبر إجراء مراقب، لا تعديلها آليًا على مجموعة test.

## احتفظ بعقد الخدمة مع النموذج

عند إصدار endpoint جديد، وثق ما إذا كانت الدرجات logits أو احتمالات، وترتيب الفئات ووحداتها. عميل يفسر logit على أنه probability قد يتخذ قرارًا خاطئًا دون استثناء برمجي. أضف versioned schema ومثال request/response إلى بطاقة التسليم.

## أخطاء شائعة
> [!WARNING] `model.compile()` لا يدرّب النموذج؛ هو يحدد طريقة التحديث والمقاييس، ويبدأ التدريب مع `fit()`.
> [!DANGER] `save()` و`export()` يخدمان غرضين مختلفين في Keras 3. اختبر التحميل والتوقيع الفعلي قبل تسليم النموذج.

## تمارين
1. مثّل مصنفًا خطيًا بـ Sequential. (المتوقع: طبقات مرتبة ومخرج بعدد الفئات.)
2. صمّم Functional API بمدخلين. (المتوقع: فرعان ودمج موثق.)
3. اختر خسارة لمخرج logits ثنائي. (المتوقع: BinaryCrossentropy مع `from_logits=True`.)
4. أضف EarlyStopping لمراقبة `val_loss`. (المتوقع: إيقاف واستعادة أفضل أوزان.)
5. احفظ `.keras` ثم أعد التحميل. (المتوقع: تنبؤ متقارب على المدخل نفسه.)
6. فسّر متى تصدّر SavedModel. (المتوقع: عند تجهيز مسار الاستدلال والتكامل.)

## ملخص
- اختر بنية النموذج وفق تدفق البيانات.
- اربط شكل المخرج بنوع الخسارة، وافصل مقياس التحسين عن مقياس القراءة.
- وثّق المعالجة والعتبة، واحفظ بصيغة توافق غرض الاستخدام.
