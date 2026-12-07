# <span class="chapter-number">54 / 69</span> الفصل 54: التلخيص والإجابة على الأسئلة {#chapter-54 .chapter-title}

![خريطة الفصل 54: الفصل 54: التلخيص والإجابة على الأسئلة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-54.svg){.mind-map}

![مخطط مفاهيم الفصل 54: الفصل 54: التلخيص والإجابة على الأسئلة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-54.svg){.concept-diagram}

## الجزء 10: التطبيقات العملية والوكلاء

---

> *"تخيّل أنك تملك تقريرًا ماليًا من 80 صفحة، ولديك 90 ثانية فقط قبل اجتماع مجلس الإدارة. هل تريد آلة 'تقتطع' لك أهم الجمل حرفيًا، أم آلة 'تفهم' التقرير وتُعيد صياغته بإيجاز بأسلوبها الخاص؟ هذا السؤال بالذات هو ما يُقسّم عالم التلخيص الآلي إلى معسكرين متنافسين منذ عقود."*

---

## 1️⃣ لماذا يهمّك هذا؟ 🎯

تخيّل أنك مهندس ML في منصة أخبار رقمية ضخمة. فريق التحرير يستقبل يوميًا 500 مقال وكالات أنباء، ويحتاج **ملخصًا من 3 أسطر** لكل مقال ليظهر في الإشعارات الفورية. في نفس الوقت، فريق خدمة العملاء يحتاج نظامًا يُجيب على أسئلة المستخدمين مباشرة من دليل المستخدم الطويل (500 صفحة) دون أن يضطر المستخدم لقراءته كاملًا.

هاتان المهمتان — **التلخيص (Summarization)** و**الإجابة على الأسئلة (Question Answering)** — تبدوان مختلفتين ظاهريًا، لكنهما في جوهرهما الرياضي **نفس المهمة بالضبط**: ضغط معلومة طويلة إلى معلومة قصيرة ذات صلة. الفرق الوحيد: التلخيص يُجيب على سؤال ضمني ("ما أهم ما في هذا النص؟")، بينما QA يُجيب على سؤال صريح محدد.

والأهم: هذا الفصل سيُكمل منظومة مقاييس التقييم التي بنيناها معًا — بعد أن أتقنت BLEU وchrF وCOMET للترجمة (الفصل 52)، ستتعلم الآن **ROUGE**، أخ BLEU التوأم لكن بفلسفة معكوسة تمامًا، وستفهم لماذا هذا الانعكاس **ليس صدفة** بل نتيجة منطقية لطبيعة كل مهمة.

---


**الفكرة الجوهرية:**

> **ROUGE هو "BLEU بالمقلوب" رياضيًا:** BLEU يقيس **Precision** بشكل أساسي (كم من الترجمة المولَّدة صحيح؟) لأن الترجمة الزائدة الطول عقوبتها واضحة (Brevity Penalty). ROUGE يقيس **Recall** بشكل أساسي (كم من الملخص المرجعي تمّ تغطيته؟) لأن التلخيص الجيد يجب أن "يُغطي" النقاط الأساسية، وليس فقط أن يكون دقيقًا فيما يقوله.

---

## 3️⃣ الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 طبقة الحدس (Intuition Layer)

تخيّل معلّمًا يُصحّح ملخصًا كتبه طالبان عن نفس المقال:

- **الطالب أ** كتب جملة واحدة قصيرة جدًا، لكنها دقيقة 100%: "تدهورت العلاقات التجارية."
- **الطالب ب** كتب فقرة كاملة تُغطّي كل تفاصيل المقال المهمة، لكنها أطول وتحتوي بعض الحشو.

في **الترجمة**، نُفضّل الدقة (كل كلمة يجب أن تكون صحيحة) — هذا سبب تركيز BLEU على Precision. لكن في **التلخيص**، نُفضّل **التغطية الشاملة** للنقاط المهمة أكثر من الدقة اللفظية الحرفية — هذا سبب تركيز ROUGE على Recall. الطالب أ، رغم دقته، **فشل** في التلخيص لأنه لم "يُغطِّ" المعلومة الكافية. الطالب ب نجح رغم أنه أقل "اقتصادًا" في الكلمات.

### 🟡 طبقة الآلية (Mechanics Layer)

#### أ) ROUGE — الرياضيات الكاملة

**ROUGE-N** (تطابق n-grams، مشابه لـ BLEU لكن مع تركيز الاتجاه على Recall):


> **ROUGE-N₍recall₎ = (∑₍S∈Refs₎∑₍gramₙ∈S₎Count₍match₎(gramₙ)) / (∑₍S∈Refs₎∑₍gramₙ∈S₎Count(gramₙ))**


أي: من بين كل n-grams **الموجودة في المرجع**، كم نسبة منها ظهرت أيضًا في الملخص المُولَّد؟ (عكس BLEU تمامًا الذي يسأل: من بين n-grams **المُولَّدة**، كم نسبة صحيحة؟)

في التطبيق العملي الحديث، نحسب أيضًا **Precision** و**F1-Score** لكل من ROUGE-1 وROUGE-2:


> **$\mathrm{ROUGE}-N_{F1} = (2 \times P \times R) / (P + R)$**


**ROUGE-L** (أطول تسلسل فرعي مشترك — Longest Common Subsequence):


> **$\mathrm{ROUGE}-L = ((1 + \beta^{2}) \cdot R_{lcs} \cdot P_{lcs}) / (R_{lcs} + \beta^{2} \cdot P_{lcs})$**


حيث R₍lcs₎ = (LCS(X, Y)) / (|Ref|) و P₍lcs₎ = (LCS(X, Y)) / (|Generated|)، وLCS هو طول أطول تسلسل فرعي مشترك بين الملخصين (ليس بالضرورة متتاليًا، بل بنفس الترتيب).

**🟪 صندوق التعمّق: لماذا ROUGE-L أفضل من ROUGE-N في بعض الحالات؟**

> ROUGE-N يتطلب تطابقًا **متتاليًا تمامًا** لـ n كلمات. لكن إذا كتب الملخص "الاقتصاد شهد تراجعًا حادًا" بينما المرجع يقول "شهد الاقتصاد تراجعًا حادًا جدًا"، فإن ROUGE-2 سيُعاقب هذا الاختلاف البسيط في ترتيب الكلمات بشدة رغم التطابق الدلالي شبه الكامل. ROUGE-L أكثر مرونة لأنه يسمح بـ"فجوات" في التسلسل المشترك، فيلتقط التشابه الهيكلي حتى مع اختلافات طفيفة في الترتيب.

#### ب) حدود ROUGE — ولماذا BERTScore ظهر كبديل حديث

تمامًا كما رأينا مع BLEU، ROUGE يعاني من نفس المشكلة الجذرية: **التطابق السطحي اللفظي لا يفهم الترادفات**. "ارتفعت الأسعار" و"شهدت الأسعار زيادة" متطابقتان معنويًا لكن ROUGE سيُعاقب الاختلاف اللفظي.

**BERTScore** يحل هذا عبر استخدام تمثيلات BERT السياقية لحساب تشابه **دلالي** بين كل كلمة في الملخص المولَّد وأقرب كلمة مُطابقة دلاليًا في المرجع:


> **BERTScore₍recall₎ = (1) / (|Ref|)∑₍x∈Ref₎max₍x^∈Generated₎x → · x^ →**


حيث x → و x^ → هما تمثيلات BERT السياقية (Contextual Embeddings) لكل Token.

#### ج) معمارية QA الاستخراجي (Extractive QA) — مراجعة من منظور جديد

كما رأينا في الفصل 3 (BERT)، نموذج QA الاستخراجي **لا يُولّد** نصًا، بل **يُحدد موقعين** ضمن النص المصدر: بداية الإجابة ونهايتها.


> **P(start = i) = softmax(W₍s₎ · hᵢ), P(end = j) = softmax(W₍e₎ · hᵢ)**


حيث $h_{i}$ تمثيل Token رقم i من مخرجات BERT، و$W_{s}, W_{e}\in\mathbb{R}^{1 \times d_{model}}$ أوزان مُتعلَّمة منفصلة لبداية ونهاية الإجابة. الخسارة هي مجموع Cross-Entropy لكلا الموقعين:


> **ℒ = − logP(start = i₍true₎) − logP(end = j₍true₎)**


### 🔴 كود كامل: من التلخيص إلى QA الإنتاجي

#### الإعداد الأساسي

```python
# requirements.txt
# torch>=2.4.0
# transformers>=4.44.0
# rouge-score>=0.1.2
# bert-score>=0.3.13
# datasets>=2.20.0

import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    AutoModelForQuestionAnswering, pipeline,
    Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
)
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

#### 🟦 الجزء الأول: التلخيص الاستخراجي من الصفر (TextRank)

```python
import networkx as nx
from sentence_transformers import SentenceTransformer
import re

class ExtractiveSummarizer:
    """
    خوارزمية TextRank: تبني رسمًا بيانيًا حيث كل جملة = عقدة،
    والوزن بين عقدتين = تشابههما الدلالي، ثم تُطبّق PageRank
    لإيجاد الجمل "الأكثر مركزية" (الأهم) في النص.
    """
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        self.embedder = SentenceTransformer(model_name)

    def summarize(self, text: str, num_sentences: int = 3) -> str:
        sentences = re.split(r'(?<=[.!?؟])\s+', text.strip())
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        if len(sentences) <= num_sentences:
            return text

        # 1. تضمين كل جملة
        embeddings = self.embedder.encode(sentences, convert_to_numpy=True)

        # 2. بناء مصفوفة التشابه (Similarity Matrix)
        similarity_matrix = np.zeros((len(sentences), len(sentences)))
        for i in range(len(sentences)):
            for j in range(len(sentences)):
                if i != j:
                    sim = np.dot(embeddings[i], embeddings[j]) / (
                        np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-8
                    )
                    similarity_matrix[i][j] = sim

        # 3. بناء رسم بياني وتطبيق PageRank
        graph = nx.from_numpy_array(similarity_matrix)
        scores = nx.pagerank(graph)

        # 4. اختيار أعلى الجمل مرتبة ثم إعادة ترتيبها بترتيبها الأصلي في النص
        ranked_indices = sorted(scores, key=scores.get, reverse=True)[:num_sentences]
        ranked_indices.sort()  # الحفاظ على التسلسل المنطقي الأصلي

        return " ".join([sentences[i] for i in ranked_indices])


# --- الاستخدام ---
extractive_summarizer = ExtractiveSummarizer()

long_text = """
يشهد قطاع الذكاء الاصطناعي نموًا متسارعًا غير مسبوق خلال السنوات الأخيرة.
الشركات الكبرى تستثمر مليارات الدولارات في تطوير نماذج لغوية ضخمة.
هذا التطور يطرح تحديات أخلاقية وتنظيمية جديدة لم تكن موجودة من قبل.
في المقابل، يرى الخبراء أن هذه التقنية ستُحدث تحولًا جذريًا في سوق العمل.
العديد من الوظائف التقليدية مهددة بالاستبدال، بينما تظهر وظائف جديدة كليًا.
الحكومات حول العالم تحاول وضع أطر تنظيمية لمواكبة هذا التسارع.
"""

summary = extractive_summarizer.summarize(long_text, num_sentences=2)
print(f"📝 الملخص الاستخراجي: {summary}")
```

---

#### 🟨 الجزء الثاني: التلخيص التوليدي عبر Fine-tuning (Abstractive)

```python
# --- الخطوة 1: تجهيز بيانات التلخيص ---
from datasets import Dataset

summarization_data = {
    "document": [
        "ارتفعت أسعار النفط العالمية بنسبة 5% اليوم بعد إعلان أوبك خفض الإنتاج. "
        "المحللون يتوقعون استمرار هذا الاتجاه الصعودي خلال الأسابيع القادمة بسبب "
        "التوترات الجيوسياسية المستمرة في منطقة الشرق الأوسط وتراجع المخزونات العالمية.",

        "أعلنت الشركة عن نتائج مالية قوية للربع الثالث، محققة أرباحًا تجاوزت توقعات "
        "المحللين بنسبة 15%. يُعزى هذا النمو إلى زيادة الطلب على منتجاتها الرقمية "
        "الجديدة وتوسعها في الأسواق الآسيوية الناشئة.",
    ],
    "summary": [
        "ارتفاع أسعار النفط 5% بعد قرار أوبك خفض الإنتاج وسط توترات جيوسياسية.",
        "الشركة تحقق أرباحًا تفوق التوقعات بـ15% مدفوعة بالمنتجات الرقمية والتوسع الآسيوي.",
    ]
}

dataset = Dataset.from_dict(summarization_data)
dataset = dataset.train_test_split(test_size=0.5, seed=42)

# --- الخطوة 2: استخدام نموذج mT5 (متعدد اللغات، يدعم العربية) ---
MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"  # مُدرَّب مسبقًا على التلخيص متعدد اللغات!

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 100

def preprocess_function(examples):
    inputs = tokenizer(
        examples["document"], max_length=MAX_INPUT_LENGTH, truncation=True, padding=False
    )
    labels = tokenizer(
        text_target=examples["summary"], max_length=MAX_TARGET_LENGTH, truncation=True, padding=False
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

tokenized_dataset = dataset.map(preprocess_function, batched=True)
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

# --- الخطوة 3: دالة المقاييس باستخدام ROUGE ---
rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []
    for pred, label in zip(decoded_preds, decoded_labels):
        scores = rouge.score(label, pred)  # ترتيب: (reference, hypothesis)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": np.mean(rouge1_scores),
        "rouge2": np.mean(rouge2_scores),
        "rougeL": np.mean(rougeL_scores),
    }

# --- الخطوة 4: التدريب ---
training_args = Seq2SeqTrainingArguments(
    output_dir="./mt5_arabic_summarizer",
    learning_rate=3e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LENGTH,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    logging_steps=1,
    report_to="none",
    fp16=torch.cuda.is_available(),
)

trainer = Seq2SeqTrainer(
    model=model, args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# --- الخطوة 5: الاستدلال على نص جديد ---
def generate_summary(text: str, max_length: int = 100) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=MAX_INPUT_LENGTH).to(device)
    with torch.no_grad():
        summary_ids = model.generate(
            **inputs, max_length=max_length, num_beams=4,
            length_penalty=2.0,  # يُشجّع ملخصات أطول قليلًا (قيمة > 1)
            early_stopping=True
        )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
```

---

#### 🟥 الجزء الثالث: QA الاستخراجي (Extractive QA) — بناء كامل

```python
# --- استخدام نموذج AraBERT مُدرَّب مسبقًا على SQuAD-style QA ---

QA_MODEL_NAME = "wissamantoun/araelectra-base-artydiqa"  # نموذج QA عربي جاهز

qa_pipeline = pipeline(
    "question-answering",
    model=QA_MODEL_NAME,
    tokenizer=QA_MODEL_NAME,
    device=0 if torch.cuda.is_available() else -1
)

context = """
تأسست المملكة العربية السعودية الحديثة في عام 1932 على يد الملك عبدالعزيز آل سعود،
بعد توحيد عدة مناطق ومدن تحت راية واحدة. تُعد الرياض عاصمة المملكة ومركزها السياسي
والإداري، بينما تُعتبر جدة البوابة الاقتصادية الرئيسية للبلاد على ساحل البحر الأحمر.
"""

question = "من أسس المملكة العربية السعودية الحديثة؟"

result = qa_pipeline(question=question, context=context)
print(f"❓ السؤال: {question}")
print(f"💬 الإجابة: {result['answer']}")
print(f"📊 درجة الثقة: {result['score']:.3f}")
print(f"📍 الموقع في النص: [{result['start']}:{result['end']}]")
```

---

#### 🔧 بناء نموذج QA من الصفر (فهم الآلية الداخلية)

```python
import torch.nn as nn
from transformers import AutoModel

class CustomQAModel(nn.Module):
    """
    بناء يدوي لرأس QA فوق BERT، لفهم الآلية الداخلية بعمق
    (ما يحدث فعليًا خلف `AutoModelForQuestionAnswering`)
    """
    def __init__(self, backbone_name: str):
        super().__init__()
        self.bert = AutoModel.from_pretrained(backbone_name)
        hidden_size = self.bert.config.hidden_size
        # طبقة خطية واحدة تُنتج قيمتين لكل Token: (start_logit, end_logit)
        self.qa_outputs = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, start_positions=None, end_positions=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # [batch, seq_len, hidden]

        logits = self.qa_outputs(sequence_output)  # [batch, seq_len, 2]
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)  # [batch, seq_len]
        end_logits = end_logits.squeeze(-1)

        loss = None
        if start_positions is not None and end_positions is not None:
            loss_fn = nn.CrossEntropyLoss()
            start_loss = loss_fn(start_logits, start_positions)
            end_loss = loss_fn(end_logits, end_positions)
            loss = (start_loss + end_loss) / 2

        return {"loss": loss, "start_logits": start_logits, "end_logits": end_logits}

    def predict_answer(self, input_ids, attention_mask, tokenizer) -> str:
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)

        start_idx = torch.argmax(outputs["start_logits"], dim=-1).item()
        end_idx = torch.argmax(outputs["end_logits"], dim=-1).item()

        if end_idx < start_idx:  # حماية من تنبؤات غير منطقية
            end_idx = start_idx

        answer_tokens = input_ids[0][start_idx:end_idx+1]
        return tokenizer.decode(answer_tokens, skip_special_tokens=True)
```

**🟪 صندوق التعمّق: ماذا لو كانت الإجابة غير موجودة في النص أصلًا؟**

> هذا سيناريو شائع جدًا في الإنتاج (مثل SQuAD 2.0 الذي أضاف أسئلة "بلا إجابة" عمدًا). الحل المعماري الشائع: إضافة رمز `[CLS]` كـ"إجابة افتراضية" تمثل "لا توجد إجابة"، بحيث إذا كانت درجة `start_logit` و`end_logit` عند موقع `[CLS]` أعلى من أي موقع آخر، يُعلن النموذج "لا توجد إجابة في هذا السياق" بدلًا من إجبار نفسه على اختيار نص خاطئ.

---

## 4️⃣ مثال محلول End-to-End: نظام تقييم شامل يقارن ROUGE وBERTScore

```python
def comprehensive_summary_evaluation(
    generated_summaries: list[str], reference_summaries: list[str]
) -> dict:
    """يقارن ROUGE التقليدي مقابل BERTScore الدلالي الحديث"""

    # --- ROUGE ---
    rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    rouge1_f, rouge2_f, rougeL_f = [], [], []

    for gen, ref in zip(generated_summaries, reference_summaries):
        scores = rouge.score(ref, gen)
        rouge1_f.append(scores["rouge1"].fmeasure)
        rouge2_f.append(scores["rouge2"].fmeasure)
        rougeL_f.append(scores["rougeL"].fmeasure)

    # --- BERTScore ---
    P, R, F1 = bert_score(
        generated_summaries, reference_summaries,
        lang="ar", model_type="bert-base-multilingual-cased"
    )

    return {
        "ROUGE-1": round(np.mean(rouge1_f), 3),
        "ROUGE-2": round(np.mean(rouge2_f), 3),
        "ROUGE-L": round(np.mean(rougeL_f), 3),
        "BERTScore-F1": round(F1.mean().item(), 3),
    }


# --- مثال يكشف الفرق بين المقياسين ---
generated = ["شهدت أسعار النفط ارتفاعًا ملحوظًا بسبب قرارات أوبك."]
reference = ["ارتفعت أسعار النفط العالمية نتيجة خفض أوبك للإنتاج."]

report = comprehensive_summary_evaluation(generated, reference)
print("📊 تقرير التقييم المقارن:")
for metric, value in report.items():
    print(f"  {metric}: {value}")

# النتيجة النمطية: ROUGE منخفض نسبيًا (كلمات مختلفة)،
# لكن BERTScore مرتفع جدًا (المعنى متطابق تقريبًا)
```

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

1. **ابدأ دائمًا بـ Extractive كخط أساس (Baseline):** حتى لو كان هدفك النهائي Abstractive، قِس أداء TextRank البسيط أولًا — إذا كان Abstractive لا يتفوق عليه بوضوح، فقد تكون المشكلة في جودة بياناتك وليس في اختيار المعمارية.

2. **احذر من "الهلوسة الملخَّصة" (Summarization Hallucination):** التلخيص التوليدي عرضة لإضافة حقائق غير موجودة في النص الأصلي إطلاقًا — خاصة الأرقام والتواريخ. استخدم فحص Faithfulness (من Ragas، الفصل 50) حتى على مهام التلخيص وليس فقط RAG.

3. **اضبط `length_penalty` بعناية في `.generate()`:** قيمة > 1.0 تُشجّع ملخصات أطول، < 1.0 تُشجّع ملخصات أقصر. اختبرها تجريبيًا حسب طول الملخص المطلوب في منتجك.

4. **لـ QA، استخدم `max_answer_length` كحد أقصى:** بدون هذا القيد، النموذج قد يُعيد نطاقًا طويلًا جدًا بشكل غير منطقي. القيمة الشائعة: 30-50 توكن للإجابات القصيرة النمطية.

5. **في الإنتاج، ادمج Extractive وAbstractive:** استخدم Extractive أولًا لاختيار أهم 3-5 جمل (تقليل حجم النص)، ثم مرّرها لنموذج Abstractive لإعادة الصياغة بسلاسة — هذا يُقلّل الهلوسة لأن مساحة "الاختراع" محدودة بالجمل المُستخرَجة فعليًا.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **الاعتماد فقط على ROUGE لتقييم جودة الملخص** | ROUGE لا يفهم الترادفات، ويُعاقب إعادة الصياغة الصحيحة | أضف BERTScore أو LLM-as-Judge كمقياس مكمّل |
| **ترتيب (reference, hypothesis) خاطئ في `rouge_scorer.score()`** | يُعطي درجات مختلفة قليلًا بسبب عدم تماثل Precision/Recall | تأكد دائمًا: `rouge.score(reference, hypothesis)` وليس العكس |
| **تجاهل حدود طول المدخل (Max Input Length)** | نماذج Seq2Seq التقليدية (T5, BART) محدودة بـ512-1024 توكن | للوثائق الطويلة، استخدم Chunking + تلخيص هرمي (تلخيص الملخصات) |
| **عدم التعامل مع حالة "لا توجد إجابة" في QA** | النموذج يُجبر نفسه على اختيار نص خاطئ عندما لا توجد إجابة فعلية | درّب/استخدم نموذجًا يدعم SQuAD 2.0-style "no answer" |
| **استخدام `use_stemmer=True` في ROUGE بدون داعٍ للعربية** | الـ Stemmer الافتراضي مصمم للإنجليزية وقد يُفسد الكلمات العربية | عطّل `use_stemmer` أو استخدم أداة تجذيع عربية متخصصة |

---

## 7️⃣ ⚖️ جدول المقارنة: Extractive مقابل Abstractive

| المعيار | Extractive | Abstractive |
|---|---|---|
| **الطريقة** | اقتطاف جمل حرفية من النص الأصلي | إعادة صياغة كاملة بكلمات جديدة |
| **خطر الهلوسة** | معدوم تقريبًا (كل كلمة من النص الأصلي) | موجود وملموس (قد يُختلَق محتوى) |
| **الطلاقة والتماسك** | أقل طبيعية (قد تبدو جملًا منفصلة) | طبيعية جدًا، تشبه كتابة إنسان |
| **الحاجة لبيانات تدريب** | لا تحتاج (خوارزميات غير مُشرَفة مثل TextRank) | تحتاج أزواج (نص، ملخص) موسومة |
| **السرعة** | سريعة جدًا | أبطأ (تتطلب Generation خطوة بخطوة) |
| **الأنسب لـ** | مجالات حسّاسة (طبي/قانوني) حيث الدقة الحرفية ضرورية | محتوى عام، تطبيقات استهلاكية، تجربة مستخدم سلسة |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] قِست أداء Extractive كخط أساس قبل الانتقال لـ Abstractive
- [ ] استخدمت ROUGE وBERTScore معًا وليس ROUGE فقط
- [ ] تحققت من ترتيب الوسائط الصحيح في `rouge_scorer.score(reference, hypothesis)`
- [ ] أضفت فحص Faithfulness للتلخيص التوليدي لرصد الهلوسة
- [ ] عالجت الوثائق الطويلة جدًا عبر Chunking أو تلخيص هرمي
- [ ] اختبرت نموذج QA على حالات "لا توجد إجابة" إن كان ذلك سيناريو متوقعًا
- [ ] ضبطت `length_penalty` و`max_length` تجريبيًا حسب احتياج منتجك
- [ ] فكّرت في دمج Extractive + Abstractive للحصول على أفضل ما في العالمين

---

## 9️⃣ 🎯 أسئلة مقابلات + إجابات نموذجية

**س1: ما الفرق الجوهري بين التلخيص الاستخراجي والتوليدي، ومتى تختار كلًا منهما؟**

> **الإجابة النموذجية:** التلخيص الاستخراجي يختار ويرتّب جملًا حرفية موجودة فعليًا في النص الأصلي (عبر خوارزميات مثل TextRank المبنية على PageRank)، فهو آمن تمامًا من الهلوسة لكنه أقل طلاقة. التلخيص التوليدي (عبر نماذج Seq2Seq مثل BART/T5/mT5) يُعيد صياغة المعنى بكلمات جديدة، منتجًا نصًا طبيعيًا أكثر لكنه عرضة لاختلاق معلومات غير موجودة أصلًا. أختار الاستخراجي للمجالات الحساسة (طبي، قانوني، مالي) حيث الدقة الحرفية أولوية قصوى، وأختار التوليدي للتطبيقات الاستهلاكية العامة حيث تجربة القراءة السلسة أهم.

**س2: لماذا يُعتبر ROUGE "معكوس" BLEU من حيث التركيز على Precision أم Recall؟**

> **الإجابة النموذجية:** BLEU يركّز أساسًا على Precision لأن مهمة الترجمة تتطلب أن تكون **كل كلمة مُولَّدة** صحيحة ودقيقة (مع Brevity Penalty لمنع الغش بترجمات قصيرة جدًا). ROUGE يركّز أساسًا على Recall لأن مهمة التلخيص تتطلب **تغطية** أكبر قدر ممكن من المعلومات المهمة الموجودة في المرجع، حتى لو كان الملخص المُولَّد يحتوي كلمات إضافية طفيفة. هذا الاختلاف الفلسفي ينبع من طبيعة كل مهمة: الترجمة تُعاقَب على الإضافة الخاطئة، والتلخيص يُعاقَب على الإغفال.

**س3: كيف تتعامل مع نموذج QA استخراجي عندما يكون النص طويلًا جدًا (يتجاوز حد Context Window)؟**

> **الإجابة النموذجية:** أستخدم استراتيجية "Sliding Window": أُقسّم النص الطويل إلى نوافذ متداخلة (مثلًا 384 توكن بتداخل 128 توكن)، أُشغّل نموذج QA على كل نافذة منفصلة، ثم أختار الإجابة ذات أعلى درجة ثقة (`start_logit + end_logit`) عبر كل النوافذ. التداخل ضروري لتجنّب قطع الإجابة الصحيحة عند حدود نافذتين متجاورتين.

**س4: ما هي "الهلوسة في التلخيص" وكيف تختلف عن الهلوسة في RAG؟**

> **الإجابة النموذجية:** في كلا السياقين، الهلوسة تعني توليد محتوى غير مدعوم بالمصدر. في RAG، المصدر هو السياق المُسترجَع من قاعدة بيانات خارجية. في التلخيص، المصدر هو النص الأصلي نفسه المُراد تلخيصه. التحدي الخاص بالتلخيص هو أن النموذج التوليدي، بحكم تدريبه على "إعادة الصياغة"، قد يُقحم تفاصيل منطقية تبدو معقولة (مثل استنتاج رقم تقريبي أو تاريخ) لم تُذكَر صراحة في النص الأصلي — وهذا خطر خاص بالأرقام والتواريخ في التلخيص المالي/الإخباري تحديدًا.

**س5: لماذا نحتاج BERTScore إذا كان لدينا ROUGE بالفعل؟**

> **الإجابة النموذجية:** ROUGE يعتمد على التطابق السطحي اللفظي لـ n-grams، فيُعاقب إعادة الصياغة الصحيحة دلاليًا بكلمات مختلفة (مثل "ارتفع" مقابل "زاد"). BERTScore يستخدم تمثيلات BERT السياقية لحساب التشابه الدلالي الفعلي بين كل Token في الملخص المُولَّد وأقرب Token مطابق معنويًا في المرجع، فيلتقط الترادفات وإعادة الصياغة الصحيحة التي يُخطئ ROUGE في تقييمها. الأفضل عمليًا هو استخدام كليهما معًا: ROUGE للسرعة والتوافق مع الأدبيات البحثية التاريخية، وBERTScore للدقة الدلالية الحديثة.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة:** ابنِ نظام تلخيص هرمي (Hierarchical Summarization) لمستند طويل جدًا.

**المتطلبات:**
1. خذ مستندًا طويلًا (أكثر من 2000 كلمة) — مقالة ويكيبيديا طويلة مثلًا.
2. قسّمه إلى أقسام (Chunks) بحجم 400-500 كلمة.
3. لخّص كل قسم على حدة باستخدام mT5 أو نموذج تلخيص آخر.
4. ادمج كل الملخصات الفرعية في نص واحد، ثم لخّصه **مرة أخرى** للحصول على ملخص نهائي موجز (تلخيص الملخصات).
5. قيّم الملخص النهائي بـ ROUGE وBERTScore مقابل ملخص مرجعي بشري تكتبه بنفسك.
6. **تحدٍّ إضافي:** قارن هذا الأسلوب الهرمي بمحاولة تلخيص المستند كاملًا دفعة واحدة (إن سمح طول النموذج)، ووثّق أيهما أفضل وأي المشاكل ظهرت في كل أسلوب.

---

## 1️⃣1️⃣ 🔗 الجسر للفصل التالي

لقد أتقنّا الآن كيف "نقرأ ونُلخّص" وكيف "نُجيب على سؤال محدد" من نص معطى. لكن ماذا لو أردنا نظامًا لا يكتفي بالإجابة من نص ثابت، بل **يتخذ قرارات**، **يستخدم أدوات خارجية** (مثل حاسبة، أو محرك بحث، أو API طقس)، و**يخطط لسلسلة من الخطوات** لحل مشكلة معقدة؟

في الفصل القادم، سندخل أحد أكثر المجالات إثارة في LLM اليوم: **بناء الوكلاء الأذكياء (AI Agents)**. سنتعرّف على نمط **ReAct** (Reasoning + Acting)، وكيفية تمكين LLM من **استدعاء الدوال (Function Calling)**، وسنبني وكيلًا حقيقيًا باستخدام أطر مثل **LangChain وLangGraph وCrewAI** — نقلة نوعية من "نموذج يُجيب" إلى "نظام يتصرّف".

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية الأساسية:**
- Lin, C. Y. (2004). *"ROUGE: A Package for Automatic Evaluation of Summaries"*. [الورقة التأسيسية لمقياس ROUGE]
- Zhang, T., et al. (2020). *"BERTScore: Evaluating Text Generation with BERT"*. ICLR. [الورقة الأساسية لـ BERTScore]
- Rajpurkar, P., et al. (2018). *"Know What You Don't Know: Unanswerable Questions for SQuAD"* — الورقة التي قدّمت SQuAD 2.0 ومفهوم "لا توجد إجابة"

**مصادر إضافية:**
- Mihalcea, R., & Tarau, P. (2004). *"TextRank: Bringing Order into Text"* — الورقة الأصلية لخوارزمية TextRank.
- Lewis, M., et al. (2020). *"BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation"* — الورقة الأساسية لمعمارية BART المستخدمة على نطاق واسع في التلخيص.
- Hasan, T., et al. (2021). *"XL-Sum: Large-Scale Multilingual Abstractive Summarization"* — الورقة الخاصة بنموذج mT5_XLSum المستخدم في هذا الفصل، يدعم 44 لغة بينها العربية.
- مكتبة `rouge-score` الرسمية من Google: [https://github.com/google-research/google-research/tree/master/rouge](https://github.com/google-research/google-research/tree/master/rouge)

---

✅ **انتهى الفصل 54.** أخبرني متى تريد المتابعة إلى **الفصل 55: بناء وكلاء ذكيين (AI Agents) — ReAct، Function Calling، LangChain/LangGraph/CrewAI** — أحد أكثر الفصول إثارة وحداثة في الكتاب كله! 🚀

===============================================================================================================================================================================

---

- **تجربة Python:** [`chapter_54.py`](../../../book_code/examples/chapters/chapter_54.py)
- **دفتر تفاعلي:** [`chapter_54.ipynb`](../../../book_code/notebooks/chapters/chapter_54.ipynb)
