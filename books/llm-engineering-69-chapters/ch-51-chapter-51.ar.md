# <span class="chapter-number">51 / 69</span> الفصل 51: تحليل المشاعر واستخراج المعلومات (Sentiment Analysis & NER) {#chapter-51 .chapter-title}

![خريطة الفصل 51: الفصل 51: تحليل المشاعر واستخراج المعلومات (Sentiment Analysis & NER)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-51.svg){.mind-map}

![مخطط مفاهيم الفصل 51: الفصل 51: تحليل المشاعر واستخراج المعلومات (Sentiment Analysis & NER)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-51.svg){.concept-diagram}

## الجزء 10: التطبيقات العملية والوكلاء

---

> *"نحن الآن ننتقل من عالم النظرية الصرفة إلى أرض المعركة الحقيقية: أين يلتقي النموذج بالمشكلة التجارية الفعلية؟"*

---

## 1️⃣ لماذا يهمّك هذا؟ 🎯

تخيّل أنك مهندس ML في شركة تدير منصة تجارة إلكترونية ضخمة. يصل إلى فريقك يوميًا **50,000 مراجعة عميل**. مديرك يسألك سؤالين بسيطين ظاهريًا، لكنهما معقّدان جوهريًا:

1. "هل العملاء راضون عن المنتج الجديد؟" ← هذا **تصنيف** (Classification).
2. "ما هي بالضبط المنتجات والمشاكل التي يذكرونها؟" ← هذا **استخراج** (Extraction).

السؤال الأول يحتاج **تحليل المشاعر (Sentiment Analysis)** — مهمة تصنيف على مستوى الجملة/الوثيقة بأكملها.

السؤال الثاني يحتاج **التعرف على الكيانات المسمّاة (Named Entity Recognition - NER)** — مهمة تصنيف على مستوى **كل كلمة (Token)** على حدة.

لماذا نضعهما في فصل واحد؟ لأنهما **الوجهان التوأمان** لمهمة NLP الكلاسيكية الأهم: **فهم النص المنظّم وغير المنظّم**. وكلاهما يشتركان في نفس القاعدة التقنية: **Fine-tuning نموذج Encoder مُدرَّب مسبقًا (BERT-family)** — لكن بـ"رأس" (Head) مختلف فوق الـ Backbone.

في مقابلات العمل، هذا الفصل هو أحد أكثر الأسئلة شيوعًا: *"كيف تفرّق معماريًا بين مهمة Text Classification ومهمة Token Classification؟"* — إذا لم تستطع الإجابة بدقة، فأنت لم تفهم بعد كيف تُستخدم تمثيلات BERT السياقية بشكل عملي.

---


**الفكرة الجوهرية التي يجب أن تُحفر في ذهنك:**

> كلا المهمتين تستخدمان **نفس الـ Backbone**، والفرق الوحيد هو: **أين نضع رأس التصنيف؟** على تمثيل واحد يمثّل الجملة كلها (`[CLS]`)، أم على تمثيل كل كلمة على حدة؟

---

## 3️⃣ الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 طبقة الحدس (Intuition Layer)

تخيّل BERT كمترجم خبير جالسًا في غرفة، يقرأ الجملة كاملة أولًا، ثم يُعطيك **بطاقة ملخّصة** عن معنى كل كلمة **في سياقها**. كلمة "بنك" في "جلست على بنك النهر" ستحمل تمثيلًا مختلفًا تمامًا عن "بنك" في "ذهبت إلى البنك لسحب المال" — لأن BERT **ثنائي الاتجاه (Bidirectional)**، يرى الكلمات قبل وبعد الكلمة المستهدفة.

- **لتحليل المشاعر:** نحتاج "ملخصًا واحدًا" للجملة كلها → نستخدم تمثيل رمز خاص اسمه `[CLS]` يوضع في بداية كل جملة، ويُدرَّب النموذج ليجعل هذا الرمز "يمتص" معنى الجملة بأكملها.

- **لـ NER:** نحتاج قرارًا **لكل كلمة على حدة**: هل هذه الكلمة اسم شخص؟ منظمة؟ مكان؟ أم لا شيء؟ → نأخذ تمثيل كل Token ونمرره عبر نفس رأس التصنيف.

### 🟡 طبقة الآلية (Mechanics Layer)

#### أ) رياضيات تحليل المشاعر (Sequence Classification)

ليكن الإدخال جملة بطول n توكن: $x = [CLS], t_{1}, t_{2}, ..., t_{n}, [SEP]$

بعد المرور عبر BERT، نحصل على:


> **$H = BERT(x)\in\mathbb{R}^{(n + 2) \times d_{model}}$**


نأخذ فقط تمثيل `[CLS]`:


> **$h_{[CLS]} = H_{0}\in\mathbb{R}^{d_{model}}$**


ثم نمرره عبر طبقة خطية + Softmax:


> **$p(y|x) = \mathrm{softmax}(W \cdot h_{[CLS]} + b), W\in\mathbb{R}^{C \times d_{model}}$**


حيث C عدد الفئات (مثلًا 3: سلبي/محايد/إيجابي). دالة الخسارة هي **Cross-Entropy** القياسية:


> **$\mathcal{L} = - \sum_{i=1}^{C}y_{i}\log(p_{i})$**


#### ب) رياضيات NER (Token Classification + مخطط BIO)

هنا الاختلاف الجوهري: بدلًا من استخدام تمثيل واحد، نستخدم **كل** تمثيلات الـ Tokens:


> **$p(y_{i}|x) = \mathrm{softmax}(W \cdot h_{i} + b), \forall i\in{1, ..., n}$**


والخسارة الكلية هي **متوسط** خسارة Cross-Entropy عبر كل Token:


> **ℒ = − (1) / (n)∑ᵢ₌₁ⁿ∑₍c=1₎⁽C⁾y₍i, c₎log(p₍i, c₎)**


**🟪 صندوق التعمّق: لماذا نحتاج مخطط BIO أصلًا؟**

> المشكلة: كلمة "نيويورك مدينة" تحتوي كيانًا واحدًا مكوّنًا من كلمتين. إذا أعطينا كل كلمة فقط تصنيف "LOC"، كيف نعرف أن "نيويورك" و"مدينة نيويورك" كيانان منفصلان أم كيان واحد متعدد الكلمات؟
>
> الحل: مخطط **BIO** (Beginning-Inside-Outside):
> - **B-TAG**: بداية كيان جديد (Beginning)
> - **I-TAG**: استمرار كيان بدأ سابقًا (Inside)
> - **O**: ليس جزءًا من أي كيان (Outside)
>
> مثال: "ذهب محمد أحمد إلى نيويورك"
>
> | ذهب | محمد | أحمد | إلى | نيويورك |
> |---|---|---|---|---|
> | O | B-PER | I-PER | O | B-LOC |
>
> هناك أيضًا مخطط **BIOES** (يضيف E=End و S=Single) يُحسّن الدقة قليلًا في بعض الحالات لكنه أكثر تعقيدًا.

**⚠️ تحدٍ رياضي خفي: Subword Tokenization وNER**

> BERT يستخدم WordPiece/BPE، فكلمة "نيويورك" قد تُقسَّم إلى `ني` + `##يو` + `##رك`. فكيف نُسقط تصنيف BIO (الذي يُعرَّف على مستوى الكلمة) على مستوى الـ Subword؟
>
> **القاعدة المتفق عليها:** نُعطي التصنيف الحقيقي (B-LOC مثلًا) فقط للـ Subword **الأول**، ونُعطي باقي الأجزاء إما نفس التصنيف I- أو تصنيفًا خاصًا `-100` يُستبعد من حساب الخسارة (هذا ما نفعله عمليًا في PyTorch لأن `-100` هو `ignore_index` الافتراضي في `CrossEntropyLoss`).

### 🔴 كود كامل: من الصفر إلى الإنتاج

#### الإعداد الأساسي (Python 3.13 + PyTorch 2.x + Transformers)

```python
# requirements.txt
# torch>=2.4.0
# transformers>=4.44.0
# datasets>=2.20.0
# seqeval>=1.2.2
# accelerate>=0.33.0

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification
)
from datasets import load_dataset, Dataset
import numpy as np
from seqeval.metrics import classification_report, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ الجهاز المستخدم: {device}")
```

---

#### 🟦 الجزء الأول: تحليل المشاعر (Sentiment Analysis) — مثال عربي كامل

سنستخدم **AraBERT** (نموذج BERT مُدرَّب خصيصًا على العربية) ونُجري Fine-tuning عليه لتصنيف المراجعات.

```python
MODEL_NAME = "aubmindlab/bert-base-arabertv2"

# --- الخطوة 1: تحميل الـ Tokenizer والبيانات ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# بيانات تجريبية (في الواقع تُحمَّل من ملف/قاعدة بيانات حقيقية)
raw_data = {
    "text": [
        "هذا المنتج رائع جدًا وأنصح الجميع بشرائه",
        "جودة سيئة للغاية ولا أنصح بهذا المنتج إطلاقًا",
        "المنتج عادي، لا بأس به لكن ليس استثنائيًا",
        "تجربة ممتازة والتوصيل كان سريعًا جدًا",
        "خدمة العملاء سيئة والمنتج وصل تالفًا",
    ],
    "label": [2, 0, 1, 2, 0]  # 0: سلبي, 1: محايد, 2: إيجابي
}

dataset = Dataset.from_dict(raw_data)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

# --- الخطوة 2: دالة الترميز (Tokenization) ---
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,   # الـ padding سيُنفَّذ ديناميكيًا عبر Collator
        max_length=128
    )

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# --- الخطوة 3: تحميل النموذج مع رأس تصنيف ---
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"},
    label2id={"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
).to(device)

# --- الخطوة 4: Data Collator للـ Padding الديناميكي ---
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# --- الخطوة 5: دالة حساب المقاييس ---
def compute_metrics_sentiment(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

# --- الخطوة 6: إعدادات التدريب ---
training_args = TrainingArguments(
    output_dir="./sentiment_arabert",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_dir="./logs",
    logging_steps=10,
    report_to="none",   # عطّل WandB إن لم يكن مُعدًّا
    fp16=torch.cuda.is_available(),  # Mixed Precision إن توفّر GPU
)

# --- الخطوة 7: التدريب ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics_sentiment,
)

trainer.train()

# --- الخطوة 8: الاستدلال (Inference) على نص جديد ---
def predict_sentiment(text: str) -> dict:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_id = int(np.argmax(probs))
    return {
        "label": model.config.id2label[pred_id],
        "confidence": float(probs[pred_id]),
        "all_probs": {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}
    }

result = predict_sentiment("التطبيق بطيء جدًا ويتعطل باستمرار")
print(result)
# المخرج المتوقع: {'label': 'NEGATIVE', 'confidence': 0.91, ...}
```

**💡 ملاحظة مهمة حول `[CLS]` داخليًا:** عند استدعاء `AutoModelForSequenceClassification`، المكتبة تُضيف تلقائيًا رأس التصنيف (`BertForSequenceClassification` يحتوي على `self.classifier = nn.Linear(hidden_size, num_labels)`) فوق تمثيل `pooler_output` (الذي هو نسخة معالجة من `[CLS]` عبر طبقة `Dense + Tanh`). هذا يحدث **تلقائيًا خلف الكواليس** — لكن يجب أن تفهم أنه يحدث.

---

#### 🟨 الجزء الثاني: استخراج المعلومات عبر NER — بناء كامل من الصفر

الآن ننتقل للمهمة الأصعب هندسيًا: **Token Classification**.

```python
# --- الخطوة 1: تجهيز بيانات NER بمخطط BIO ---
# كل جملة = قائمة كلمات، وكل جملة تقابلها قائمة بنفس الطول من الوسوم

ner_label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
label2id_ner = {label: idx for idx, label in enumerate(ner_label_list)}
id2label_ner = {idx: label for idx, label in enumerate(ner_label_list)}

raw_ner_data = {
    "tokens": [
        ["ذهب", "محمد", "أحمد", "إلى", "القاهرة"],
        ["تعمل", "سارة", "في", "شركة", "جوجل"],
        ["زار", "الرئيس", "باريس", "الأسبوع", "الماضي"],
    ],
    "ner_tags": [
        [0, 1, 2, 0, 5],    # O B-PER I-PER O B-LOC
        [0, 1, 0, 3, 4],    # O B-PER O B-ORG I-ORG
        [0, 0, 5, 0, 0],    # O O B-LOC O O
    ]
}

ner_dataset = Dataset.from_dict(raw_ner_data)
ner_dataset = ner_dataset.train_test_split(test_size=0.33, seed=42)

tokenizer_ner = AutoTokenizer.from_pretrained(MODEL_NAME)

# --- الخطوة 2: محاذاة الوسوم مع الـ Subword Tokens (الجزء الأكثر دقة في NER) ---
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer_ner(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,  # مهم جدًا: الإدخال كلمات مُقسَّمة مسبقًا
        padding=False,
        max_length=128
    )

    all_labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)  # يربط كل Subword بكلمته الأصلية
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                # رموز خاصة مثل [CLS], [SEP], [PAD]
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # أول Subword من الكلمة → يأخذ الوسم الحقيقي
                label_ids.append(label[word_idx])
            else:
                # باقي الـ Subwords لنفس الكلمة → نتجاهلها في حساب الخسارة
                label_ids.append(-100)
            previous_word_idx = word_idx
        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs

tokenized_ner_datasets = ner_dataset.map(tokenize_and_align_labels, batched=True)

# --- الخطوة 3: تحميل النموذج لمهمة Token Classification ---
ner_model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(ner_label_list),
    id2label=id2label_ner,
    label2id=label2id_ner
).to(device)

# --- الخطوة 4: Collator خاص بـ Token Classification ---
ner_data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer_ner)

# --- الخطوة 5: دالة المقاييس باستخدام seqeval (المعيار الصناعي لـ NER) ---
def compute_metrics_ner(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    # إزالة التنبؤات الخاصة بـ -100 (الـ Subwords الفرعية والـ Padding)
    true_predictions = [
        [id2label_ner[p] for p, l in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]
    true_labels = [
        [id2label_ner[l] for p, l in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]

    f1 = f1_score(true_labels, true_predictions)
    report = classification_report(true_labels, true_predictions, output_dict=True)

    return {
        "f1": f1,
        "precision": report["micro avg"]["precision"],
        "recall": report["micro avg"]["recall"],
    }

# --- الخطوة 6: إعدادات وتشغيل التدريب ---
ner_training_args = TrainingArguments(
    output_dir="./ner_arabert",
    learning_rate=3e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=10,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=5,
    report_to="none",
    fp16=torch.cuda.is_available(),
)

ner_trainer = Trainer(
    model=ner_model,
    args=ner_training_args,
    train_dataset=tokenized_ner_datasets["train"],
    eval_dataset=tokenized_ner_datasets["test"],
    data_collator=ner_data_collator,
    compute_metrics=compute_metrics_ner,
)

ner_trainer.train()

# --- الخطوة 7: Inference كامل مع إعادة تجميع الكيانات متعددة الكلمات ---
def extract_entities(text: str) -> list[dict]:
    tokens = text.split()  # تقسيم بسيط بالمسافات (في الإنتاج: استخدم أداة تجزئة أدق)
    inputs = tokenizer_ner(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True
    ).to(device)

    ner_model.eval()
    with torch.no_grad():
        logits = ner_model(**inputs).logits
    predictions = torch.argmax(logits, dim=-1)[0].cpu().numpy()

    word_ids = inputs.word_ids(batch_index=0)
    entities = []
    current_entity = None

    for idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        # نأخذ فقط أول Subword من كل كلمة (لتجنب التكرار)
        if idx > 0 and word_ids[idx-1] == word_idx:
            continue

        tag = id2label_ner[predictions[idx]]
        word = tokens[word_idx]

        if tag.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            current_entity = {"text": word, "type": tag[2:], "start_word": word_idx}
        elif tag.startswith("I-") and current_entity and current_entity["type"] == tag[2:]:
            current_entity["text"] += " " + word
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    if current_entity:
        entities.append(current_entity)

    return entities

result = extract_entities("التقى أحمد علي بوزير الخارجية في دبي")
print(result)
# المخرج المتوقع: [{'text': 'أحمد علي', 'type': 'PER', ...}, {'text': 'دبي', 'type': 'LOC', ...}]
```

---

## 4️⃣ مثال محلول End-to-End: نظام تحليل مراجعات متكامل

لنبنِ الآن **Pipeline إنتاجي حقيقي** يجمع المهمتين معًا — سيناريو واقعي: تحليل مراجعة منتج واستخراج اسم المنتج والعلامة التجارية في نفس الوقت.

```python
class ReviewAnalyzer:
    """نظام متكامل يجمع تحليل المشاعر واستخراج الكيانات من مراجعات المنتجات"""

    def __init__(self, sentiment_model_path: str, ner_model_path: str):
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_path)
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            sentiment_model_path
        ).to(device).eval()

        self.ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_path)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(
            ner_model_path
        ).to(device).eval()

    @torch.no_grad()
    def analyze(self, review_text: str) -> dict:
        # 1. تحليل المشاعر
        sent_inputs = self.sentiment_tokenizer(
            review_text, return_tensors="pt", truncation=True
        ).to(device)
        sent_logits = self.sentiment_model(**sent_inputs).logits
        sent_probs = torch.softmax(sent_logits, dim=-1)[0]
        sent_label = self.sentiment_model.config.id2label[int(sent_probs.argmax())]

        # 2. استخراج الكيانات
        tokens = review_text.split()
        ner_inputs = self.ner_tokenizer(
            tokens, is_split_into_words=True, return_tensors="pt", truncation=True
        ).to(device)
        ner_logits = self.ner_model(**ner_inputs).logits
        ner_preds = torch.argmax(ner_logits, dim=-1)[0].cpu().numpy()

        word_ids = ner_inputs.word_ids(batch_index=0)
        entities = self._aggregate_entities(tokens, word_ids, ner_preds)

        return {
            "text": review_text,
            "sentiment": {
                "label": sent_label,
                "confidence": round(float(sent_probs.max()), 3)
            },
            "entities": entities,
            "actionable_insight": self._generate_insight(sent_label, entities)
        }

    def _aggregate_entities(self, tokens, word_ids, predictions):
        id2label = self.ner_model.config.id2label
        entities, current = [], None
        for idx, wid in enumerate(word_ids):
            if wid is None or (idx > 0 and word_ids[idx-1] == wid):
                continue
            tag = id2label[predictions[idx]]
            if tag.startswith("B-"):
                if current: entities.append(current)
                current = {"text": tokens[wid], "type": tag[2:]}
            elif tag.startswith("I-") and current and current["type"] == tag[2:]:
                current["text"] += " " + tokens[wid]
            else:
                if current: entities.append(current); current = None
        if current: entities.append(current)
        return entities

    def _generate_insight(self, sentiment, entities):
        if sentiment == "NEGATIVE" and entities:
            products = [e["text"] for e in entities if e["type"] in ("ORG", "PRODUCT")]
            if products:
                return f"⚠️ تنبيه: شكوى سلبية متعلقة بـ {', '.join(products)} — يُنصح بالمتابعة الفورية"
        return "✅ لا حاجة لإجراء عاجل"


# --- التشغيل الفعلي ---
analyzer = ReviewAnalyzer("./sentiment_arabert", "./ner_arabert")
report = analyzer.analyze("خدمة العملاء في شركة جوجل كانت سيئة جدًا")
print(report)
```

هذا بالضبط ما يحدث في أنظمة **Social Listening** و **Customer Feedback Analytics** الحقيقية التي تستخدمها شركات مثل Brandwatch وSprinklr.

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

1. **لا تبدأ أبدًا من الصفر في NER إن لم تكن مضطرًا:** استخدم نماذج مُدرَّبة مسبقًا على مهام مشابهة (مثل `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`) وأجرِ عليها Fine-tuning خفيفًا — توفّر وقتًا وبيانات هائلة.

2. **توازن الفئات في NER كارثة صامتة:** في معظم الجمل، 90%+ من الـ Tokens هي `O` (ليست كيانات). هذا يُسبب **Class Imbalance** حادًا. الحل: استخدم `class_weights` في دالة الخسارة أو `Focal Loss` بدلًا من Cross-Entropy العادية.

3. **احذر من `truncation=True` بدون `max_length` واضح:** في النصوص الطويلة، القطع العشوائي قد يُقطّع كيانًا في المنتصف ويُفسد البيانات التدريبية.

4. **لتحليل المشاعر متعدد الدقات (Fine-grained):** بدلًا من 3 فئات فقط، فكّر في **Aspect-Based Sentiment Analysis (ABSA)** حيث تُحلَّل المشاعر تجاه كل جانب من المنتج (السعر، الجودة، التوصيل) على حدة — هذا امتداد طبيعي لما تعلمناه.

5. **استخدم `seqeval` وليس `sklearn.metrics` لتقييم NER:** مقاييس sklearn العادية تحسب الدقة على مستوى Token، بينما seqeval يحسب على مستوى **الكيان الكامل** (entity-level) وهو المعيار الصحيح عمليًا — كيان جزئي الصحة = كيان خاطئ بالكامل.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **نسيان `is_split_into_words=True`** في NER | الـ Tokenizer يُعيد تقسيم النص من جديد فتضيع محاذاة الوسوم | دائمًا تأكد من تمرير قائمة كلمات مُقسَّمة مسبقًا |
| **عدم التعامل مع `-100`** | يُسبب أخطاء شكل (shape mismatch) أو حساب خسارة خاطئ على Padding | استخدم `DataCollatorForTokenClassification` الذي يتعامل معها تلقائيًا |
| **خلط تصنيفات BIO بين كيانات متجاورة من نفس النوع** | "باريس لندن" (مدينتان متتاليتان) قد تُدمَجان كيانًا واحدًا إذا كانت I-LOC تتبع B-LOC خطأً | تحقّق من أن منطق التجميع (aggregation) يفصل عند نوع كيان مختلف أو B- جديدة |
| **تقييم الدقة فقط دون F1 في Sentiment غير متوازن** | دقة 85% قد تخفي فشلًا كاملًا في اكتشاف الفئة السلبية النادرة | استخدم دائمًا `classification_report` مع Precision/Recall/F1 لكل فئة |
| **استخدام BERT متعدد اللغات بدل نموذج عربي مخصص** | mBERT أضعف بكثير في فهم الصرف العربي المعقد | استخدم AraBERT/CAMeLBERT/MARBERT دائمًا للمهام العربية |

---

## 7️⃣ ⚖️ جدول المقارنة: مناهج بناء أنظمة NER وتحليل المشاعر

| المنهج | الدقة | سرعة التطوير | يحتاج بيانات موسومة | الكلفة الحسابية | الأنسب لـ |
|---|---|---|---|---|---|
| **Rule-based (Regex/Gazetteer)** | منخفضة-متوسطة | سريع جدًا | لا | شبه معدومة | نماذج أولية سريعة، نطاقات ضيقة جدًا |
| **Fine-tuning BERT/AraBERT** | عالية جدًا | متوسط | نعم (مئات-آلاف أمثلة) | متوسطة | معظم التطبيقات الإنتاجية |
| **Zero-shot مع LLM (GPT-4/Claude)** | عالية (متغيرة) | سريع جدًا | لا | عالية لكل طلب | نماذج أولية، حجم بيانات قليل |
| **Few-shot Prompting مع LLM** | عالية | سريع | لا (بضع أمثلة) | عالية لكل طلب | حالات نادرة التكرار |
| **spaCy النماذج الجاهزة** | متوسطة-عالية | سريع جدًا | لا | منخفضة | نماذج إنتاج سريعة بدون تخصيص عالٍ |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] تحقّقت من توازن الفئات في بياناتي (Class Distribution) قبل التدريب
- [ ] استخدمت نموذج Backbone مناسب للغة (AraBERT للعربية، ليس BERT الإنجليزي)
- [ ] محاذاة وسوم BIO مع Subword tokens صحيحة ومُختبَرة يدويًا على عينة
- [ ] استخدمت `-100` لتجاهل الـ Subwords الفرعية والـ Padding في الخسارة
- [ ] قيّمت NER بـ `seqeval` على مستوى الكيان الكامل وليس Token فقط
- [ ] اختبرت النموذج على جمل خارج التوزيع (Out-of-Distribution) قبل النشر
- [ ] بنيت دالة تجميع (aggregation) تتعامل بشكل صحيح مع حدود الكيانات المتجاورة
- [ ] وثّقت أداء النموذج لكل فئة على حدة وليس فقط المتوسط العام

---

## 9️⃣ 🎯 أسئلة مقابلات + إجابات نموذجية

**س1: ما الفرق المعماري الجوهري بين Sequence Classification وToken Classification في BERT؟**

> **الإجابة النموذجية:** كلاهما يستخدم نفس الـ Backbone (BERT Encoder)، والفرق هو في "الرأس" (Head) فوقه. Sequence Classification يستخدم تمثيل `[CLS]` فقط (تمثيل واحد يُفترض أنه يلخّص الجملة كاملة) ويمرره عبر طبقة خطية واحدة لإنتاج توزيع احتمالي على عدد ثابت من الفئات. أما Token Classification فيطبّق نفس الطبقة الخطية (بأوزان مشتركة) على **كل** تمثيل Token في التسلسل بشكل مستقل، منتجًا تنبؤًا منفصلًا لكل كلمة.

**س2: لماذا نستخدم مخطط BIO بدلًا من تصنيف بسيط (PER/ORG/LOC/O)؟**

> **الإجابة النموذجية:** لأن الكيانات غالبًا تتكوّن من عدة كلمات متتالية (مثل "نيويورك سيتي")، والتصنيف البسيط لا يميّز بين كيانين متجاورين من نفس النوع وكيان واحد متعدد الكلمات. BIO يحل هذا بوضع علامة B- لبداية كل كيان جديد، مما يسمح بالتمييز الدقيق أثناء إعادة تجميع الكيانات بعد التنبؤ.

**س3: كيف تتعامل مع مشكلة Subword Tokenization في NER؟**

> **الإجابة النموذجية:** نستخدم `word_ids()` من الـ Tokenizer لمعرفة أي Subword ينتمي لأي كلمة أصلية. نُعطي الوسم الحقيقي فقط لأول Subword من كل كلمة، ونضع `-100` لباقي الأجزاء الفرعية ولرموز `[CLS]`/`[SEP]`/`[PAD]`، لأن `CrossEntropyLoss` في PyTorch يتجاهل هذه القيمة تلقائيًا (`ignore_index=-100`).

**س4: لماذا تُفضّل F1-Score على الدقة (Accuracy) في مهام NER؟**

> **الإجابة النموذجية:** لأن أغلب Tokens في أي جملة هي من فئة `O` (ليست كيانات)، مما يجعل Class Imbalance شديدًا. نموذج يتنبأ بـ `O` دائمًا قد يحقق دقة 90%+ دون أن يتعلم شيئًا مفيدًا فعليًا. F1-Score (توازن Precision وRecall) يعكس الأداء الحقيقي على الفئات النادرة المهمة (الكيانات).

**س5: متى تختار Fine-tuning BERT بدلًا من استخدام LLM بـ Zero-shot Prompting لمهمة NER؟**

> **الإجابة النموذجية:** Fine-tuning أفضل عندما: (1) لديك حجم بيانات معقول (مئات-آلاف الأمثلة الموسومة)، (2) تحتاج زمن استجابة منخفض جدًا وتكلفة تشغيل ثابتة منخفضة في الإنتاج على نطاق واسع، (3) تحتاج دقة عالية جدًا ومتسقة في نطاق ضيق محدد. أما Zero-shot LLM فأفضل للنماذج الأولية السريعة، التعامل مع أنواع كيانات متغيرة باستمرار، أو حجم طلبات منخفض لا يبرر تكلفة جمع البيانات والتدريب.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة:** ابنِ نظام **Aspect-Based Sentiment Analysis (ABSA)** بسيطًا لمراجعات المطاعم.

**المتطلبات:**
1. اجمع/أنشئ 50 مراجعة مطعم عربية تحتوي على آراء متعددة (الطعام، الخدمة، السعر، الديكور).
2. صمّم مخطط وسم BIO مخصص للجوانب: `B-FOOD, I-FOOD, B-SERVICE, I-SERVICE, B-PRICE, I-PRICE, O`
3. درّب نموذج NER لاستخراج كل جانب مذكور.
4. لكل جانب مستخرَج، درّب (أو استخدم) نموذج تحليل مشاعر محلي يُحدد المشاعر تجاه **ذلك الجانب تحديدًا** (ليس الجملة كلها).
5. أخرِج تقريرًا بصيغة: `{"aspect": "الطعام", "sentiment": "POSITIVE"}, {"aspect": "الخدمة", "sentiment": "NEGATIVE"}`

**تحدٍّ إضافي (Bonus):** استخدم مكتبة `Ragas` أو `DeepEval` (ستتعرف عليها في الجزء 9) لتقييم جودة نظامك تلقائيًا.

---

## 1️⃣1️⃣ 🔗 الجسر للفصل التالي

لقد تعلمنا كيف "نفهم" النص على مستوى التصنيف والاستخراج — لكن ماذا لو أردنا أن يتحدث نموذجنا **بلغة أخرى بالكامل**؟ في الفصل القادم، سننتقل إلى **الترجمة الآلية (Machine Translation)**، حيث سنكتشف كيف تطوّرت المعماريات من Encoder-Decoder الكلاسيكي إلى أنظمة الترجمة الحديثة، ونتعلّم كيف نقيس جودة الترجمة رقميًا عبر مقاييس **BLEU وchrF وCOMET** — وهي نفس المقاييس التي ستحتاجها لاحقًا عند تقييم أي نموذج توليدي متعدد اللغات.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الورقة البحثية الأساسية:**
- Devlin, J., et al. (2019). *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"*. NAACL. [الورقة التي أسّست استخدام `[CLS]` وToken Classification]

**مصادر إضافية:**
- Antoun, W., et al. (2020). *"AraBERT: Transformer-based Model for Arabic Language Understanding"* — الورقة الرسمية لنموذج AraBERT المستخدم في هذا الفصل.
- Sang, E. F., & De Meulder, F. (2003). *"Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition"* — المرجع الكلاسيكي لمخطط BIO ومعايير تقييم NER.
- مكتبة `seqeval`: [https://github.com/chakki-works/seqeval](https://github.com/chakki-works/seqeval) — المعيار الصناعي لتقييم NER.
- HuggingFace Course - Token Classification Chapter: شرح تفاعلي ممتاز بأمثلة Colab جاهزة.

---

✅ **انتهى الفصل 51.** أخبرني متى تريد المتابعة إلى **الفصل 52: الترجمة الآلية (BLEU/chrF/COMET)**.

==================================================================================================================

---

- **تجربة Python:** [`chapter_51.py`](../../../book_code/examples/chapters/chapter_51.py)
- **دفتر تفاعلي:** [`chapter_51.ipynb`](../../../book_code/notebooks/chapters/chapter_51.ipynb)
