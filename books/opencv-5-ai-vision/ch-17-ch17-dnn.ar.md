### قصة الفصل: النموذج الجاهز الذي لم نبنه

!!! story "قصة من الواقع"
    وصل البريد من سارة بعد أسبوع: «مطلوب كشف الأجسام المعروفة الآن — علبة، كأس، كرة، وتلميع الشاحنة؛ لا وقت لدينا لبناء نموذج تدريب من الصفر، فاستعير نموذجاً جاهزاً مدرباً على أجسام معروفة». هنا تفتح الباب على التعلم العميق: OpenCV تقدم وحدة `cv2.dnn` (Deep Neural Networks) — تحميل نموذج مدرب مسبقاً، وتشغيل الاستدلال (Inference)، واستخراج نتائج الكشف — دون الحاجة إلى مكتبات تعلم عميق خارجية.

    في هذا الفصل نغطي: تحميل ONNX، إعداد المدخل (blob)، وتحليل المخرجات، ثم حالةYOLO كاملة للكشف.

## 1.=cv2.dnn وONNX: الأداء المستوفي

**سؤال:** كيف نحمّل «نموذجاً مدرّباً» لتشغيله داخل OpenCV؟

وحدة `cv2.dnn` تدعم عائلات النماذج الشائعة، أغلبها يُصدَّر إلى ONNX. خطوات العمل: تحميل النموذج → إعداد المدخل → الاستدلال → فك النتائج.


```python
import cv2
import numpy as np

net = cv2.dnn.readNetFromONNX("models/yolov8n.onnx")
input_size = (640, 640)
```

أهم دوائل التحميل في جدول واحد:

| الدالة | المدخلات | ملاحظات |
|---|---|---|
| readNetFromONNX | ملف onnx | الأكثر مرونة وانفتاحاً |
| readNetFromCaffe | net + prototxt | النماذج الكلاسيكية القديمة |
| readNetFromDarknet | أوزان YOLO القديمة (v3/v4) | مطابقة الأوزان المحمولة |
| readNet (تلقائي) | اكتشاف النوع من الملف | خيار عام عند التنوع |
## 2. إعداد المدخل: من الصورة إلى blob
**سؤال:** كيف نحضّر الصورة «بطريقة النموذج» قبل تسليمها له؟
الخطوة الموحدة تُسمى «التحويل إلى blob» — مصفوفة بعديّة معدة بمواصفات النموذج (الحجم، المقياس، ترتيب القنوات):

```python
blob = cv2.dnn.blobFromImage(img, 1/255.0, input_size, swapRB=True, crop=False)
net.setInput(blob)
outputs = net.forward()
print("شكل المخرجات:", outputs.shape)
```


> **خلاصة**: «blob» مجرد مصفوفة (1, 3, H, W) تسري على النموذج من مدخل واحد؛ كل الإعداد السابق (مقياس، تبديل قنوات، حجم) هو «ترجمة الصورة إلى لغة النموذج».

## 3. يولو: من مصفوفة إلى صندوق كاشف

**سؤال:** كيف نحول «صفاً من المخرجات» إلى «صندوق على الصورة»؟

مخرجات YOLO (تنسيق_ONNX) مصفوفة تحوي لكل تنبؤ: إحداثيات الوسط، العرض، الارتفاع، درجة الثقة، ودرجات الأصناف:

```python
def postprocess(output, img, conf_thr=0.45):
    h, w = img.shape[:2]
    x_factor, y_factor = w / input_size[0], h / input_size[1]

    boxes, scores, class_ids = [], [], []
    rows = output.reshape(-1, output.shape[-1])
    for row in rows:
        conf = row[4]
        if conf < conf_thr:
            continue

        class_id = int(np.argmax(row[5:]))
        cx, cy, bw, bh = row[:4]
        x1 = int((cx - bw/2) * x_factor)
        y1 = int((cy - bh/2) * y_factor)
        boxes.append([x1, y1, int(bw*x_factor), int(bh*y_factor)])
        scores.append(float(conf))
        class_ids.append(class_id)

    # NMS: إزالة الصناديق المتراكبة
    idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_thr, 0.25)
    return [(boxes[i], class_ids[i], scores[i]) for i in np.array(idxs).flatten()]
```

**المراحل الثلاث**: قراءة الصف → تصفية بالثقة (conf > 0.45) → إزالة التكرار المكاني (NMS).

- `NMSBoxes` دالة جاهزة في `cv2.dnn` تنفذ إزالة التكرار المكاني بحدّي ثقة وIoU.
- `class_ids` الإفصول: «الفهات نماذج إنترنت درخاوي على «في 80 بوابة YOLO الصغيرة، والاختيارات الترادة في المورث المضاعف («نشرات الرسائل» متعددة).

## 4. حالة كاملة: كشف بالكاميرا

```python
LABELS = open("models/coco.names").read().strip().split("\n")

cap = cv2.VideoCapture(0)
while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break

    blob = cv2.dnn.blobFromImage(frame, 1/255.0, input_size,
                                 swapRB=True, crop=False)
    net.setInput(blob)
    out = net.forward()

    for (box, cid, sc) in postprocess(out, frame):
        x, y, bw, bh = box
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.putText(frame, f"{LABELS[cid]} {sc:.2f}", (x, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow("YOLO with OpenCV", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()
```

**الأثر الزمني**: التشغيل الحي على YOLOv8n (نموذج صغير) عبر OpenCV يصل نحو 30 fps على معالج حديث — وهذا كافٍ لأغلب أنظمة المراقبة الصناعية.

> **ملاحظة «yolo + cv2.dnn»**: النموذج يتدرب على «مراكز الإحداثيات» (center_x, center_y) لا على الزوايا — لذلك نحسب (x1, y1) بطرح نصف العرض والارتفاع ثم ضرب معاملات التكبير.

## 5. الأخطاء الشائعة

!!! danger "خطأ شائع — الفصل 17"
    1. نسيان `swapRB=True`: النموذج تدرب على RGB بينما OpenCV بترتيب BGR — تنهار الدقة بصمت دون رسالة خطأ.
    2. حاولة «output.shape» دون فهم البعد: مخرجات YOLO-v8 هي (1, 84, 8400) لا (8400, 84) — reshape حاسم التدفق للفصول.
    3. تصفية $conf < 0.45$ قبل الإزالة (NMS): كانت النتائج تسميات كثيرة متكررة للجسم نفسه — لا تفوت NMS في الحصول عليها.
    4. إيقاف typing «label.conf» في وضع التوضيحات الصرف: حارف أزواجالأ هنا تميّز مع `conf`.
    5. قلب ألوان كاميرا الرمادية في `blobFromImage`: النموذج الجاهز يظل يطلب RGB — لا تعظم (swap) وتنيدل إغلاقات: النتائج، والقرار، وأع	NdrFcShort «نام».

## 6. نصائح ميدانية

!!! tip "نصائح محترف — الفصل 17"
    1. استعمل «النسخة الصغيرة» (yolov8n) في الاختبار، والنسخة (yolov8s/m) لنتيجة أدق في الإنتاج — سرّ الجودة: الحجم والوقت.
    2. لاحظ «عدد مخرجات reshaped» قبل الفك: كل نموذج يخالف الآخر في ترتيب المحاور؛ اطبع output.shape اولاً ثم اكتب الفك.
    3. احفظ نسخة موثقة من كل نموذج تستعمله مع «شكل المدخل» (input shape) في ملف README — تغيير سطر التحويل الواحد يكسر التوافق كله.

## 7. تمارين

!!! quiz "تمرين — مستوى الفهم"
    1. ما وظائف blobFromImage من «scale/size/swapRB»؟ وكيف يترجمة كل واحدة في النموذج؟
    2. لماذا «NMS» ضرورية بعد تمديد العتبة؟ وهل تعمل قبل العملية بدلاً؟
    3. ماذا يعني شكل المخرجات (1, 84, 8400) في YOLOv8؟ ولماذا نحتاج reshape قبل المرور على الصفوف؟

!!! quiz "تطبيق"
    4. حمّل نموذج YOLO ONNX، وقارن دقة الكشف بين تغيير الحجم المباشر إلى 640 وركن «حفظ النسبة» (crop=False) — وسجّل الفروق في النتائج.
    5. عدّل conf_thr في postprocess إلى 0.3 ثم 0.7 على نفس الصورة، وقارن عدد الصناديق وجودتها في كل حالة.

!!! quiz "تحدٍ"
    6. «سرعة الإنتاج»: قس زمن forward على نفس المقطع بين مقاسين للمدخل (640 و416)، وسجّل الفرق في FPS ودقة الكشف.

!!! summary "ملخص 60 ثانية — الفصل 17"
    - `cv2.dnn` يشغل النماذج المدرَّبة بلا مكتبات تدريب: تحميل ONNX → blob → forward → postprocess.
    - `blobFromImage` يجهز الصورة بالنموذج: مقياس + حجم + ترتيب قنوات، وهو أصل خطأ الدقة الصامتة الأولى.
    - فك ترميز YOLO: صف المخرجات (cx, cy, w, h, conf, class scores) → تصفية الثقة → `NMSBoxes`.
    - YOLOv8n على CPU يعمل ~15-30 fps عبر OpenCV — غلافاً لأغلب المراقبة الصناعية العملية.
    - الأخطاء المرتبطة: ترتيب البعد (channels)، مقايم conf، والستكرار على DNN بلا قياس: لا تبدأ إلا بصنف المعاير 640.
