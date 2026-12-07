# ملحق F — المراجع والمصادر

> مصادر رُوجعت لصدقة 2026. الروابط التي لا تتطلّب حسابًا مُقيَّدًا قُرئت مباشرة؛ والمصادر التي تتطلّب تسجيلًا مُشار إليها بوضوح.

## 1. التوثيق الرسمي

| المصدر | الرابط | لماذا تفتحه |
|---|---|---|
| توثيق Keras 3 الكامل | `https://keras.io/api/` | مرجع كل الأصناف والدوال |
| أدلة Keras (Guides) | `https://keras.io/guides/` | أمثلة رسمية مُختبَرة لكل موضوع |
| صفحة Keras 3.0 | `https://keras.io/keras_3/` | شرح تغييرات الإصدار الثالث |
| مرجع Keras 3 على ReadTheDocs | `https://keras.io/api/` | بديل سريع |
| إصدارات Keras على GitHub | `https://github.com/keras-team/keras/releases` | سجلّ ما تغيّر في كل إصدار |
| شيفرة Keras المصدرية | `https://github.com/keras-team/keras` | حين تبحث عن سلوك غامض |

## 2. التثبيت والواجهات الخلفية

| المصدر | الرابط |
|---|---|
| PyPI — Keras | `https://pypi.org/project/keras/` |
| TensorFlow | `https://www.tensorflow.org/install` |
| JAX | `https://docs.jax.dev/en/latest/installation.html` |
| PyTorch | `https://pytorch.org/get-started/locally/` |
| OpenVINO | `https://docs.openvino.ai/` |
| KerasHub | `https://keras.io/keras_hub/` |

## 3. المراجع العلمية الأساسية

| المرجع |MLA | ماذا يشرح |
|---|---|---|
| Chollet, F. (2015) | *Deep Learning with Python*, Manning | الطريق إلى Keras وTensorFlow |
| Goodfellow, I., Bengio, Y. & Courville, A. (2016) | *Deep Learning*, MIT Press | الأساس النظري (الفصلان 3 و7) |
| Géron, A. (2022) | *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed., O'Reilly | أقوى كتاب تطبيقي مرجعي |
| He, K. et al. (2015) | *Delving Deep into Rectifiers*, ICCV | تهيئة He سبب نجاح ReLU (الفصل 11) |
| Hochreiter, S. & Schmidhuber, J. (1997) | *Long Short-Term Memory*, Neural Computation | بنية LSTM (الفصل 25) |
| Vaswani, A. et al. (2017) | *Attention Is All You Need*, NeurIPS | بنية المحوّل (الفصل 29) |
| He, K. et al. (2016) | *Deep Residual Learning for Image Recognition*, CVPR | الوصلات المتبقّية (الفصل 21) |
| Dosovitskiy, A. et al. (2021) | *An Image Is Worth 16x16 Words*, ICLR | محوّل الرؤية (الفصل 23) |
| Kingma, D. & Welling, M. (2014) | *Auto-Encoding Variational Bayes*, ICLR | VAE (الفصل 31) |
| Goodfellow, I. et al. (2014) | *Generative Adversarial Nets*, NeurIPS | GAN (الفصل 32) |
| Ho, J. et al. (2020) | *Denoising Diffusion Probabilistic Models*, NeurIPS | الانتشار (الفصل 33) |
| Srivastava, N. et al. (2014) | *Dropout*, JMLR | Dropout (الفصل 13) |
| Lin et al. (2017) | *Batch Normalization*, ICML | تطبيع الدفعة (الفصل 13) |
| Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization*, ICLR | لماذا AdamW (الفصل 9) |
| Devlin et al. (2019) | *BERT*, NAACL | BERT (الفصل 29) |
| Redmon et al. (2016) | *You Only Look Once*, CVPR | YOLO (الفصل 22) |
| Ronneberger et al. (2015) | *U-Net*, MICCAI | U-Net (الفصل 22) |
| Howard et al. (2019) | *Searching for MobileNetV3*, ICCV | EfficientNet/MobileNet (الفصل 21) |

## 4. أدوات مفيدة

| الأداة | الاستخدام | الرابط |
|---|---|---|
| TensorBoard | مراقبة التدريب | `pip install tensorboard` |
| Weights & Biases | تتبّع التجارب | `https://wandb.ai` |
| MLflow | إدارة النماذج | `https://mlflow.org` |
| ONNX Runtime | استدلال ONNX | `https://onnxruntime.ai` |
| Netron | معاينة نماذج ONNX | `https://netron.app` |
| Excalidraw | رسم المخططات | `https://excalidraw.com` |
| fast.ai | دروس عملية مجانية | `https://course.fast.ai` |

## 5. مجتمعات

| المجتمع | الرابط | الطبيعة |
|---|---|---|
| GitHub Discussions (Keras) | `https://github.com/keras-team/keras/discussions` | أسئلة وأجوبة رسمية |
| Keras Slack / Discord | عبر `https://keras.io` | نقاشات مباشرة |
| Stack Overflow — [keras] | `https://stackoverflow.com/questions/tagged/keras` | أسئلة مُتراكمة |
| r/MachineLearning | `https://reddit.com/r/MachineLearning` | نقاشات عامة |
| Papers with Code | `https://paperswithcode.com` | تنفيذ مرجعي لكل ورقة |

## 6. مجموعات البيانات

| المجموعة | الوصف | Keras API |
|---|---|---|
| MNIST | أرقام مكتوبة 28×28 | `keras.datasets.mnist` |
| Fashion-MNIST | أزياء 28×28 | `keras.datasets.fashion_mnist` |
| CIFAR-10 | 10 فئات 32×32 | `keras.datasets.cifar10` |
| CIFAR-100 | 100 فئة | `keras.datasets.cifar100` |
| IMDB | مراجعات أفلام نصية | `keras.datasets.imdb` |
| Reuters | أخبار نصية | `keras.datasets.reuters` |
| California Housing | أسعار المنازل | `keras.datasets.california_housing` |

> **ملاحظة:** بعض مجموعات `keras.datasets` القديمة (مثل `boston_housing`) أُزيلت أو وُضعت تحت إشعار إهمال لأن مصدرها لم يعد متاحًا قانونيًا. عند اختيار مجموعة تحقّق من مصدرها وحالتها.

## 7. كيف Staying محدثًا

1. **راجع سجلّ الإصدارات** في `github.com/keras-team/keras/releases` كل بضعة أشهر.
2. **تابع KerasHub** للنماذج الجاهزة الجديدة.
3. **اختبر الترقيات** على نسخة صغيرة من مشروعك قبل الترقية الكاملة.
4. **ثبّت الإصدارات** في بيئة الإنتاج، واقرأ «ما الجديد» قبل الترقية.
5. **تابع Issue Tracker** للكتبات التي تعتمد عليها.

## 8. اقتباسات مفيدة

> «الشبكة العصبية ليست معجزة؛ إنها ملفوفات خطّية متكرّرة مع دالة غير خطية بينها. كل ما تعلّمته في هذا الكتاب هو تفاصيل هذا الملفوف.»
>
> — خلاصة الفصل 7

> «المصفوفة التي لا تستطيع تفسيرها، لا تستطيع تصحيحها.»
>
> — مبدأ grads debugging في الفصل 39

> «النموذج الذي لا تستطيع قياسه، لا تستطيع تحسينه — تحسّن القياس قبل التحسين.»
>
> — الفصل 10

## 9. شكر وتقدير

شكر لكل من راجع المسودات، ولكل من سأل سؤالًا صعبًا في المنتدى: **الأسئلة الجيدة هي التي تصنع المراجع الجيدة.** وأهدي هذا العمل لكل من يقضي سهرات في debugger — لأن هذه السهرات هي التي علّمتني ما بين السطور.
