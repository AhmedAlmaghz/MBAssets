# <span class="chapter-number">52 / 69</span> الفصل 52: الترجمة الآلية (Machine Translation) {#chapter-52 .chapter-title}

![خريطة الفصل 52: الفصل 52: الترجمة الآلية (Machine Translation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-52.svg){.mind-map}

![مخطط مفاهيم الفصل 52: الفصل 52: الترجمة الآلية (Machine Translation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-52.svg){.concept-diagram}

## الجزء 10: التطبيقات العملية والوكلاء

---

> *"منذ أن حلم الإنسان بـ'برج بابل' المعكوس — آلة تهدم حاجز اللغات بدلًا من أن تبنيه — ظلّت الترجمة الآلية الحلم الأول والأصعب في معالجة اللغة الطبيعية. فكيف تطوّرت من قواميس بدائية إلى أنظمة تترجم بطلاقة تنافس المترجمين البشر؟"*

---

## 1️⃣ لماذا يهمّك هذا؟ 🎯

تخيّل أنك مهندس ML في شركة تجارة إلكترونية عالمية. مديرك يطلب منك: "نريد ترجمة وصف 2 مليون منتج من الإنجليزية إلى 15 لغة، بجودة كافية لعدم إحراج الشركة، وبتكلفة معقولة." هذا سؤال يبدو بسيطًا، لكنه يفتح صندوقًا مليئًا بالقرارات الهندسية الدقيقة:

- هل أستخدم نموذجًا متخصصًا في الترجمة (مثل NLLB أو MarianMT) أم LLM عام (مثل GPT-4)؟
- كيف أقيس "الجودة الكافية" رقميًا دون أن أوظّف 15 مترجمًا بشريًا لكل لغة؟
- ماذا لو كانت اللغة الهدف نادرة (Low-Resource) وليس لديها بيانات تدريب كافية؟

هذا الفصل يُجيب عن هذه الأسئلة الثلاثة بالضبط. والأهم من ذلك: الترجمة الآلية هي **المختبر التاريخي** الذي وُلدت فيه فكرة Attention نفسها — فورقة Bahdanau (2014) التي تحدثنا عنها في الفصل 9 كانت بالأساس محاولة لحل مشكلة ترجمة الجمل الطويلة. لذا فهم هذا الفصل هو إغلاق دائرة كاملة: من أين بدأ كل شيء، وكيف أصبح اليوم.

وفي المقابلات التقنية، سؤال "كيف تقيس جودة الترجمة الآلية؟" هو اختبار كاشف — لأن الإجابة السطحية ("BLEU") تكشف قلة الخبرة، بينما الإجابة العميقة (التي ستتعلمها هنا) تُظهر فهمًا حقيقيًا لحدود المقاييس الإحصائية مقابل المقاييس القائمة على التعلم العميق.

---


**الفكرة الجوهرية:**

> **الترجمة الآلية الحديثة = نفس معمارية Transformer (Encoder-Decoder) التي تعلمتها في الفصل 11، لكن مُدرَّبة على أزواج جمل متوازية (Parallel Corpora) بدلًا من نص أحادي اللغة. والتحدي الحقيقي ليس في البناء، بل في القياس الصحيح للجودة.**

---

## 3️⃣ الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 طبقة الحدس (Intuition Layer)

تخيّل مترجمًا بشريًا يقرأ جملة كاملة بالإنجليزية، يفهم معناها الكامل في رأسه (وليس كلمة بكلمة)، ثم يُعيد التعبير عنها بالعربية بأسلوب طبيعي. هذا بالضبط ما تفعله معمارية **Encoder-Decoder**:

- **الـ Encoder**: "يقرأ ويفهم" الجملة المصدر بالكامل، وينتج تمثيلًا سياقيًا غنيًا لكل كلمة فيها.
- **الـ Decoder**: "يكتب" الجملة الهدف كلمة كلمة، معتمدًا في كل خطوة على فهمه للجملة المصدر (عبر Cross-Attention) وعلى ما كتبه هو نفسه سابقًا (عبر Self-Attention السببي).

والسؤال الأصعب: كيف نعرف أن الترجمة الناتجة "جيدة"؟ لو ترجم النموذج "The cat sat on the mat" إلى "جلست القطة على السجادة" بينما المرجع البشري كتب "القطة جلست فوق البساط" — كلاهما صحيح معنويًا، لكنهما مختلفان لفظيًا تمامًا. هنا تكمن المعضلة الحقيقية لتقييم الترجمة.

### 🟡 طبقة الآلية (Mechanics Layer)

#### أ) معمارية الترجمة: Encoder-Decoder Transformer (مراجعة وتطبيق)

كما رأينا في الفصل 11، الفرق الجوهري بين الترجمة ومهام أخرى هو استخدام **Cross-Attention**:


> **CrossAttention(Q₍decoder₎, K₍encoder₎, V₍encoder₎) = softmax((Q₍dec₎K₍enc₎ᵀ) / (√(dₖ)))V₍enc₎**


حيث Q يأتي من حالة الـ Decoder الحالية، بينما K و V يأتيان من مخرجات الـ Encoder الكاملة. هذا يسمح لكل كلمة يُولّدها الـ Decoder بـ"النظر" إلى كامل الجملة المصدر وتحديد أي أجزاء منها أكثر صلة بالكلمة الحالية.

#### ب) مقاييس التقييم — الجزء الأهم في الفصل

**1. BLEU (Bilingual Evaluation Understudy) — المعيار الكلاسيكي**

BLEU يقيس **تطابق الـ n-grams** بين الترجمة المُولَّدة والمرجع البشري:


> **$\mathrm{BLEU} = BP \times \exp(\sum_{n=1}^{N}w_{n}logp_{n})$**


حيث:
- pₙ = دقة n-gram (نسبة n-grams في الترجمة المولَّدة الموجودة أيضًا في المرجع)
- wₙ = وزن عادة (1) / (N) (متساوٍ لكل n من 1 إلى 4)
- BP = عقوبة الإيجاز (Brevity Penalty) لمنع الغش بترجمات قصيرة جدًا عالية الدقة:


> **BP = {1if c>re⁽(1 − r/c)⁾if c ≤ r**


حيث c طول الترجمة المولَّدة و r طول المرجع.

**🟪 صندوق التعمّق: لماذا BLEU ضعيف تحديدًا مع العربية؟**

> BLEU يعتمد على التطابق **الحرفي السطحي** للكلمات. العربية لغة **مورفولوجية غنية جدًا** (Highly Inflectional) — كلمة واحدة مثل "سيكتبونها" تحمل معنى جملة كاملة بالإنجليزية ("they will write it"). كما أن تعدد الصيغ الصحيحة لنفس المعنى (مثل "الطالب ذهب" مقابل "ذهب الطالب") يُعاقَب ظلمًا من BLEU رغم تساوي الصحة المعنوية. هذا بالضبط سبب ظهور **chrF**.

**2. chrF (Character n-gram F-score) — أفضل للغات المورفولوجية**

بدلًا من مقارنة الكلمات كاملة، chrF يقارن **n-grams على مستوى الأحرف**:


> **chrF = (1 + β²) · (chrP · chrR) / (β² · chrP + chrR)**


حيث chrP و chrR هما الدقة والاستدعاء المحسوبان على مستوى n-grams الحرفية، وβ عادة = 2 (يُعطي وزنًا أكبر للاستدعاء).

**لماذا هذا أفضل للعربية؟** لأن "سيكتبونها" و"سوف يكتبونها" يتشاركان معظم الأحرف المتتالية حتى لو اختلف تقسيم الكلمات، فيحصلان على درجة تشابه عالية رغم الاختلاف اللفظي الظاهري.

**3. COMET — الجيل الحديث القائم على التعلم العميق**

COMET يستخدم نموذج Encoder مُدرَّب مسبقًا (مبني على XLM-RoBERTa) لإنتاج **تضمين دلالي** للجملة المصدر، الترجمة المولَّدة، والمرجع، ثم يتنبأ بدرجة جودة عبر شبكة Regression مُدرَّبة على تقييمات بشرية حقيقية:


> **COMET(s, h^, h) = f₍θ₎(embed(s), embed(h^), embed(h))**


حيث s = الجملة المصدر، h^ = الترجمة المولَّدة، h = المرجع البشري، و $f_{\theta}$ شبكة مُدرَّبة لتوقّع درجة التقييم البشري (من Direct Assessment scores). الميزة الجوهرية: COMET **يفهم الدلالة** وليس فقط التطابق السطحي، فيستطيع التعرّف على ترادفات مثل "جلست" و"استقرت" كمعنى متقارب.

**⚠️ تحذير منهجي مهم:** دراسات متعددة (بما فيها WMT Metrics Shared Task) أثبتت أن **ترتيب COMET للأنظمة المتنافسة يتطابق مع تقييم البشر بدرجة أعلى بكثير من BLEU**. هذا يعني أن الاعتماد فقط على BLEU في 2024+ هو ممارسة قديمة يجب تجنّبها في أي تقييم جاد.

### 🔴 كود كامل: من البناء إلى التقييم الشامل

#### الإعداد الأساسي

```python
# requirements.txt
# torch>=2.4.0
# transformers>=4.44.0
# datasets>=2.20.0
# sacrebleu>=2.4.0
# unbabel-comet>=2.2.0
# sentencepiece>=0.2.0

import torch
from transformers import (
    MarianMTModel, MarianTokenizer,
    AutoModelForSeq2SeqLM, AutoTokenizer,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
import sacrebleu
from comet import download_model, load_from_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

#### 🟦 الجزء الأول: استخدام نموذج ترجمة جاهز (Pretrained) للترجمة الفورية

```python
# --- استخدام MarianMT للترجمة من الإنجليزية إلى العربية ---

MODEL_NAME = "Helsinki-NLP/opus-mt-en-ar"

tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME).to(device)

def translate(texts: list[str], max_length: int = 128) -> list[str]:
    """ترجمة دفعة من الجمل من الإنجليزية إلى العربية"""
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(device)

    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,          # Beam Search لجودة أفضل (سنتعمق به في الفصل 38)
            early_stopping=True,
            no_repeat_ngram_size=3,  # تجنّب تكرار نفس العبارة
        )

    return [tokenizer.decode(t, skip_special_tokens=True) for t in translated_tokens]


# --- الاستخدام ---
source_sentences = [
    "The weather is beautiful today.",
    "I would like to order a cup of coffee, please.",
    "Artificial intelligence is transforming the world rapidly."
]

translations = translate(source_sentences)
for src, trans in zip(source_sentences, translations):
    print(f"EN: {src}\nAR: {trans}\n")
```

---

#### 🟨 الجزء الثاني: Fine-tuning نموذج ترجمة على نطاق مخصص

ماذا لو أردنا تخصيص نموذج الترجمة لنطاق معيّن (مثل الترجمة الطبية أو القانونية)؟ هنا يأتي دور Fine-tuning باستخدام بيانات متوازية (Parallel Corpus).

```python
# --- الخطوة 1: تجهيز بيانات موازية مخصصة (مثال: نطاق طبي) ---
# في الواقع: تُحمَّل من مصادر مثل OPUS, ParaCrawl, أو بيانات داخلية

medical_parallel_data = {
    "en": [
        "The patient should take two tablets daily after meals.",
        "Symptoms include fever, headache, and fatigue.",
        "This medication may cause drowsiness.",
    ],
    "ar": [
        "يجب أن يتناول المريض قرصين يوميًا بعد الوجبات.",
        "تشمل الأعراض الحمى والصداع والإرهاق.",
        "قد يسبب هذا الدواء النعاس.",
    ]
}

from datasets import Dataset
raw_dataset = Dataset.from_dict(medical_parallel_data)
raw_dataset = raw_dataset.train_test_split(test_size=0.33, seed=42)

# --- الخطوة 2: دالة الترميز للترجمة (Seq2Seq) ---
MODEL_NAME = "Helsinki-NLP/opus-mt-en-ar"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

MAX_LENGTH = 128

def preprocess_function(examples):
    inputs = examples["en"]
    targets = examples["ar"]

    model_inputs = tokenizer(
        inputs, max_length=MAX_LENGTH, truncation=True, padding=False
    )

    # لترميز الهدف، نستخدم text_target في الإصدارات الحديثة من transformers
    labels = tokenizer(
        text_target=targets, max_length=MAX_LENGTH, truncation=True, padding=False
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = raw_dataset.map(preprocess_function, batched=True)

# --- الخطوة 3: Data Collator خاص بـ Seq2Seq ---
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer, model=model, padding=True
)

# --- الخطوة 4: دالة المقاييس (BLEU + chrF أثناء التدريب) ---
import numpy as np

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    # استبدال -100 بـ pad_token_id قبل فك الترميز
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # sacrebleu يتوقع المراجع كقائمة من القوائم (مرجع واحد أو أكثر لكل جملة)
    bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
    chrf = sacrebleu.corpus_chrf(decoded_preds, [decoded_labels])

    return {
        "bleu": bleu.score,
        "chrf": chrf.score,
    }

# --- الخطوة 5: إعدادات التدريب ---
training_args = Seq2SeqTrainingArguments(
    output_dir="./marian_medical_ar",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    num_train_epochs=10,
    predict_with_generate=True,   # مهم جدًا: يُولّد نصوصًا فعلية للتقييم وليس logits فقط
    generation_max_length=MAX_LENGTH,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    logging_steps=1,
    report_to="none",
    fp16=torch.cuda.is_available(),
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
```

---

#### 🟥 الجزء الثالث: التقييم الشامل الصحيح — BLEU vs chrF vs COMET جنبًا إلى جنب

هذا هو قلب الفصل: دالة تقييم موحّدة تُظهر الفروقات العملية بين المقاييس الثلاثة.

```python
# comprehensive_mt_evaluation.py
"""
نظام تقييم شامل للترجمة الآلية يقارن BLEU, chrF, وCOMET جنبًا إلى جنب،
ويُظهر كيف يمكن أن تختلف النتائج بين المقاييس لنفس الترجمة.
"""

import sacrebleu
from comet import download_model, load_from_checkpoint

class MTEvaluator:
    def __init__(self, comet_model_name: str = "Unbabel/wmt22-comet-da"):
        print("📥 تحميل نموذج COMET (قد يستغرق بعض الوقت أول مرة)...")
        comet_path = download_model(comet_model_name)
        self.comet_model = load_from_checkpoint(comet_path)

    def evaluate_bleu(self, hypotheses: list[str], references: list[list[str]]) -> float:
        """BLEU: يتوقع مراجع متعددة محتملة لكل جملة (قائمة من القوائم)"""
        result = sacrebleu.corpus_bleu(hypotheses, references)
        return result.score

    def evaluate_chrf(self, hypotheses: list[str], references: list[list[str]]) -> float:
        result = sacrebleu.corpus_chrf(hypotheses, references, word_order=2)  # chrF++
        return result.score

    def evaluate_comet(
        self, sources: list[str], hypotheses: list[str], references: list[str]
    ) -> dict:
        """COMET يحتاج Source أيضًا، وليس فقط Reference — لأنه يفهم الدلالة الكاملة"""
        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources, hypotheses, references)
        ]
        model_output = self.comet_model.predict(data, batch_size=8, gpus=0)
        return {
            "system_score": model_output.system_score,
            "segment_scores": model_output.scores,  # درجة لكل جملة على حدة
        }

    def full_report(
        self, sources: list[str], hypotheses: list[str], references: list[str]
    ) -> dict:
        """تقرير شامل بالمقاييس الثلاثة معًا"""
        refs_for_sacrebleu = [references]  # sacrebleu يتوقع هذا الشكل

        bleu_score = self.evaluate_bleu(hypotheses, refs_for_sacrebleu)
        chrf_score = self.evaluate_chrf(hypotheses, refs_for_sacrebleu)
        comet_result = self.evaluate_comet(sources, hypotheses, references)

        return {
            "BLEU": round(bleu_score, 2),
            "chrF++": round(chrf_score, 2),
            "COMET": round(comet_result["system_score"] * 100, 2),  # تطبيع لنفس المقياس 0-100
            "comet_segment_scores": comet_result["segment_scores"],
        }


# --- مثال توضيحي: حالة تكشف الفرق بين المقاييس ---
if __name__ == "__main__":
    evaluator = MTEvaluator()

    sources = [
        "The cat sat on the mat.",
        "She quickly finished her homework.",
    ]

    # ترجمة "صحيحة معنويًا" لكن بصياغة مختلفة عن المرجع
    hypotheses = [
        "استقرت القطة فوق البساط.",      # مرادفات: استقرت≈جلست, فوق≈على, البساط≈السجادة
        "أنهت واجباتها بسرعة.",
    ]

    references = [
        "جلست القطة على السجادة.",
        "هي أنهت واجبها المنزلي بسرعة.",
    ]

    report = evaluator.full_report(sources, hypotheses, references)

    print("📊 تقرير التقييم الشامل:")
    print(f"  BLEU   : {report['BLEU']}   ← سيكون منخفضًا نسبيًا (تطابق لفظي ضعيف)")
    print(f"  chrF++ : {report['chrF++']} ← أعلى من BLEU (تشابه حرفي جزئي)")
    print(f"  COMET  : {report['COMET']}  ← الأعلى والأكثر واقعية (يفهم أن المعنى متطابق)")
```

**🟪 صندوق التعمّق: ماذا يحدث فعليًا في المثال أعلاه؟**

> عند تشغيل هذا الكود، ستلاحظ نمطًا متكررًا في أبحاث تقييم الترجمة: **BLEU سيُعاقب** الترجمة الأولى بشدة لأن "استقرت" ≠ "جلست" و"البساط" ≠ "السجادة" حرفيًا، رغم أن المعنى متطابق تمامًا. **COMET سيُعطي درجة عالية** لأنه يفهم أن هذه مرادفات دلالية صحيحة عبر تمثيلاته السياقية المُدرَّبة على XLM-RoBERTa. هذا بالضبط الفرق الجوهري الذي يجب أن تشرحه في أي مقابلة عمل.

---

## 4️⃣ مثال محلول End-to-End: نظام ترجمة إنتاجي مع بوابة جودة

لنبنِ نظامًا متكاملًا: يترجم، يُقيّم تلقائيًا، ويرفض الترجمات ذات الجودة المنخفضة (Quality Gating) — ربط مباشر بما تعلمناه في الفصل 50!

```python
class ProductionTranslationSystem:
    """نظام ترجمة إنتاجي يدمج الترجمة مع بوابة جودة تلقائية"""

    def __init__(self, model_name: str, comet_qe_model: str = "Unbabel/wmt22-cometkiwi-da"):
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).to(device)

        # نستخدم نسخة "Quality Estimation" من COMET التي لا تحتاج مرجعًا بشريًا!
        # هذا حاسم للإنتاج: لا نملك ترجمة مرجعية لكل طلب حقيقي من المستخدم
        print("📥 تحميل نموذج COMET-QE (Reference-free)...")
        comet_path = download_model(comet_qe_model)
        self.qe_model = load_from_checkpoint(comet_path)

        self.quality_threshold = 0.70  # عتبة دنيا مقبولة (0-1)

    def translate_with_quality_check(self, source_text: str) -> dict:
        # 1. الترجمة
        inputs = self.tokenizer(source_text, return_tensors="pt",
                                  truncation=True, max_length=128).to(device)
        with torch.no_grad():
            output_tokens = self.model.generate(
                **inputs, max_length=128, num_beams=4, early_stopping=True
            )
        translation = self.tokenizer.decode(output_tokens[0], skip_special_tokens=True)

        # 2. تقييم الجودة بدون مرجع (Quality Estimation - QE)
        qe_data = [{"src": source_text, "mt": translation}]
        qe_result = self.qe_model.predict(qe_data, batch_size=1, gpus=0)
        quality_score = qe_result.system_score

        # 3. بوابة الجودة
        passed_quality_gate = quality_score >= self.quality_threshold

        return {
            "source": source_text,
            "translation": translation,
            "quality_score": round(quality_score, 3),
            "passed_quality_gate": passed_quality_gate,
            "action": (
                "✅ نشر مباشر" if passed_quality_gate
                else "⚠️ إرسال لمراجعة بشرية (Human-in-the-loop)"
            )
        }


# --- الاستخدام الفعلي ---
system = ProductionTranslationSystem("Helsinki-NLP/opus-mt-en-ar")

test_cases = [
    "Please contact customer support for further assistance.",
    "The quantum entanglement phenomenon violates classical intuitions about locality.",  # جملة تقنية صعبة
]

for text in test_cases:
    result = system.translate_with_quality_check(text)
    print(f"📝 المصدر: {result['source']}")
    print(f"🔄 الترجمة: {result['translation']}")
    print(f"📊 درجة الجودة: {result['quality_score']}")
    print(f"🚦 القرار: {result['action']}\n")
```

**💡 لاحظ هذا التصميم الذكي:** استخدمنا **COMET-QE** (Quality Estimation) وليس COMET العادي، لأن في الإنتاج الحقيقي **لا نملك ترجمة مرجعية بشرية** لكل طلب يصل من المستخدم! هذا نموذج "Reference-free" مُدرَّب للتنبؤ بالجودة من Source وTranslation فقط — وهذا بالضبط ما يُستخدم في أنظمة الترجمة الصناعية الحقيقية (Google Translate، DeepL) لفلترة الترجمات السيئة تلقائيًا قبل عرضها.

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

1. **لا تعتمد على BLEU وحده أبدًا في 2024+:** الإجماع البحثي الحالي (من WMT Metrics Shared Tasks) واضح: COMET وmetrics القائمة على Neural Networks تتفوق بشكل كبير في الارتباط مع الحكم البشري. استخدم BLEU فقط للمقارنة التاريخية مع أوراق بحثية قديمة.

2. **استخدم COMET-QE للإنتاج، وCOMET العادي للتقييم البحثي/offline:** القاعدة البسيطة: إن كان لديك مرجع بشري (كما في Benchmark)، استخدم COMET العادي. إن كنت تُقيّم طلبات حيّة من مستخدمين حقيقيين بدون مرجع، استخدم نسخة QE.

3. **راقب Beam Size بعناية:** زيادة `num_beams` تحسّن الجودة لكنها تُبطئ الاستدلال خطيًا تقريبًا. القيمة الشائعة في الإنتاج هي 4-5؛ أكثر من ذلك نادرًا ما يستحق التكلفة الإضافية.

4. **احذر "Hallucination" في الترجمة تحديدًا:** الترجمة الآلية عرضة لمشكلة توليد محتوى غير موجود في المصدر إطلاقًا، خاصة مع الجمل الغامضة أو القصيرة جدًا. استخدم COMET-QE كطبقة حماية فعلية ضد هذا.

5. **للغات نادرة الموارد (Low-Resource)، فكّر في Pivot Translation:** إذا لم يوجد نموذج مباشر من اللغة A إلى اللغة B، تُرجَم عبر لغة وسيطة C (عادة الإنجليزية): $A\to C\to B$. هذا يُضاعف الخطأ لكنه أفضل من عدم وجود حل إطلاقًا.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **الاعتماد على BLEU فقط لمقارنة نماذج** | قد يُفضّل BLEU نموذجًا أسوأ فعليًا في الطلاقة والدلالة | استخدم دائمًا COMET كمعيار أساسي، وBLEU/chrF كمعايير مساندة |
| **استخدام مرجع بشري واحد فقط لـ BLEU** | BLEU حساس جدًا لعدد المراجع؛ مرجع واحد يُعاقب الصياغات البديلة الصحيحة | استخدم عدة مراجع بشرية لكل جملة عند الإمكان (multi-reference) |
| **نسيان `predict_with_generate=True`** عند Fine-tuning | بدونها، `compute_metrics` يستقبل logits خامة وليس نصًا مُولَّدًا فعليًا | تأكد دائمًا من تفعيلها في `Seq2SeqTrainingArguments` |
| **استخدام COMET العادي في الإنتاج الحي** | يتطلب مرجعًا بشريًا غير متوفر لطلبات المستخدمين الحقيقية | استخدم إصدار QE (Quality Estimation) المصمم للعمل بدون مرجع |
| **تجاهل الفروقات المورفولوجية العربية عند التجزئة** | تقسيم كلمات خاطئ (مثل فصل "ال" التعريف) يُفسد حساب chrF/BLEU | استخدم أدوات تطبيع نص عربي متخصصة (مثل `camel-tools`) قبل التقييم |

---

## 7️⃣ ⚖️ جدول المقارنة الشامل: مقاييس تقييم الترجمة

| المقياس | يحتاج مرجع بشري؟ | يفهم الدلالة؟ | السرعة | الارتباط بالحكم البشري | الأنسب لـ |
|---|---|---|---|---|---|
| **BLEU** | نعم | لا (سطحي n-gram) | سريع جدًا | متوسط-ضعيف | مقارنات تاريخية سريعة، أبحاث قديمة |
| **chrF/chrF++** | نعم | لا (لكن أفضل مورفولوجيًا) | سريع جدًا | متوسط-جيد | لغات مورفولوجية معقدة (عربية، فنلندية، تركية) |
| **COMET** | نعم | نعم (Neural) | متوسط (يحتاج GPU) | عالٍ جدًا | التقييم البحثي والمقارنة الدقيقة بين الأنظمة |
| **COMET-QE** | لا | نعم (Neural) | متوسط | جيد جدًا | بوابات جودة في الإنتاج الحي بدون مراجع |
| **تقييم بشري مباشر (DA)** | - | نعم (الأصل) | بطيء جدًا، مكلف | المعيار الذهبي نفسه | التحقق النهائي قبل إطلاق نظام كبير |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] استخدمت COMET كمقياس أساسي وليس BLEU فقط
- [ ] استخدمت chrF++ بدلًا من BLEU الخام عند التعامل مع العربية أو لغات مورفولوجية معقدة
- [ ] فعّلت `predict_with_generate=True` عند Fine-tuning نماذج Seq2Seq
- [ ] استخدمت نسخة Quality Estimation (QE) من COMET في أي سيناريو إنتاجي بدون مرجع
- [ ] طبّقت بوابة جودة تلقائية (Quality Gate) ترفض/تُحوّل الترجمات الضعيفة لمراجعة بشرية
- [ ] اختبرت النموذج على جمل تقنية/نادرة وليس فقط جمل عامة سهلة
- [ ] طبّعت النص العربي بأداة متخصصة قبل حساب أي مقياس
- [ ] وثّقت أي استخدام لـ Pivot Translation عند التعامل مع لغات نادرة الموارد

---

## 9️⃣ 🎯 أسئلة مقابلات + إجابات نموذجية

**س1: لماذا يُعتبر BLEU مقياسًا غير كافٍ لتقييم الترجمة الآلية الحديثة؟**

> **الإجابة النموذجية:** BLEU يعتمد على التطابق السطحي لـ n-grams بين الترجمة والمرجع، دون فهم الدلالة. هذا يعني أنه يُعاقب الترجمات الصحيحة معنويًا لكن بصياغة مختلفة لفظيًا (مرادفات، إعادة ترتيب الجملة)، بينما قد يُعطي درجة عالية لترجمة ركيكة نحويًا لكنها تتشارك كلمات سطحية مع المرجع. دراسات WMT Metrics أثبتت أن ارتباط BLEU بالحكم البشري أضعف بكثير من المقاييس العصبية مثل COMET.

**س2: ما الفرق بين COMET وCOMET-QE، ومتى تستخدم كل واحد؟**

> **الإجابة النموذجية:** COMET العادي يحتاج ثلاثة مدخلات: الجملة المصدر، الترجمة المُولَّدة، والمرجع البشري — مناسب للتقييم البحثي/offline حيث نملك بيانات اختبار موسومة. COMET-QE (Quality Estimation) يحتاج فقط المصدر والترجمة، دون مرجع، مما يجعله الخيار الوحيد العملي للإنتاج الحي حيث نُترجم طلبات مستخدمين حقيقيين لا نملك لها ترجمات مرجعية مسبقة.

**س3: كيف تتعامل مع الترجمة بين لغتين لا يوجد بينهما بيانات متوازية (Parallel Corpus) كافية؟**

> **الإجابة النموذجية:** عدة استراتيجيات: (1) **Pivot Translation** عبر لغة وسيطة غنية بالموارد (عادة الإنجليزية)، (2) **Back-Translation** لتوليد بيانات تدريب اصطناعية عبر ترجمة نص أحادي اللغة ذهابًا وإيابًا، (3) استخدام نماذج **Multilingual** ضخمة مُدرَّبة مسبقًا على عشرات اللغات معًا مثل NLLB-200 من Meta، التي تستفيد من التعلم المشترك عبر اللغات (Cross-lingual Transfer) حتى للأزواج النادرة.

**س4: ما هي عقوبة الإيجاز (Brevity Penalty) في BLEU ولماذا هي ضرورية؟**

> **الإجابة النموذجية:** دقة n-gram وحدها قد تُخدَع بترجمات قصيرة جدًا تحتوي فقط على الكلمات الأكثر ثقة والمؤكد تطابقها مع المرجع، محققة دقة عالية مصطنعة. عقوبة الإيجاز تُخفّض درجة BLEU عندما تكون الترجمة المُولَّدة أقصر بكثير من المرجع، لمنع هذا "الغش" وإجبار النموذج على إنتاج ترجمات بطول واقعي مكتمل المعنى.

**س5: صمّم بوابة جودة (Quality Gate) لنظام ترجمة في الإنتاج — ما العناصر الأساسية؟**

> **الإجابة النموذجية:** أستخدم COMET-QE لتقييم كل ترجمة فور توليدها دون الحاجة لمرجع بشري، مع عتبة دنيا محددة مسبقًا بناءً على تحليل تاريخي لعلاقة درجات QE بالجودة الفعلية المقبولة. الترجمات التي تجتاز العتبة تُنشر مباشرة؛ أما التي تقع تحتها فتُحوَّل لمراجعة بشرية (Human-in-the-loop) بدلًا من رفضها بالكامل. أضيف أيضًا طبقة مراقبة مستمرة (كما في الفصل 50) لرصد أي انحدار في متوسط درجات الجودة عبر الزمن، خاصة بعد أي تحديث للنموذج.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة:** ابنِ نظام ترجمة ثنائي الاتجاه (عربي↔إنجليزي) مع لوحة تقييم مقارنة شاملة.

**المتطلبات:**
1. حمّل نموذجين مختلفين: `Helsinki-NLP/opus-mt-en-ar` و نموذجًا آخر (جرّب `facebook/nllb-200-distilled-600M`).
2. جهّز مجموعة اختبار من 20 جملة متنوعة (عامة، تقنية، محادثة يومية).
3. احسب BLEU وchrF++ وCOMET لكلا النموذجين على نفس المجموعة.
4. ابنِ جدولًا مقارنًا يوضح أي نموذج أفضل لأي نوع من الجمل.
5. **تحدٍّ إضافي:** طبّق بوابة جودة باستخدام COMET-QE، وقِس نسبة الجمل التي "تفشل" بكل نموذج — أيهما أكثر موثوقية للإنتاج؟

---

## 1️⃣1️⃣ 🔗 الجسر للفصل التالي

لقد أتقنّا الآن كيف "نُترجم" المعنى من لغة إلى أخرى بدقة قابلة للقياس. لكن ماذا لو أردنا أمرًا أكثر طموحًا: أن نأخذ **وثيقة كاملة طويلة** ونُلخّصها في بضعة أسطر، أو أن نُجيب على **سؤال محدد** مستخرَجين الإجابة من بحر من النصوص؟

في الفصل القادم، سننتقل إلى **التلخيص والإجابة على الأسئلة (Summarization & Question Answering)**، حيث سنتعرّف على الفرق الجوهري بين التلخيص **الاستخراجي (Extractive)** والتلخيص **التوليدي (Abstractive)**، ومقياس **ROUGE** الذي سيذكّرك كثيرًا بـ BLEU لكن بفلسفة معكوسة — وهذا التشابه والاختلاف بالذات سيعمّق فهمك لكلا المقياسين معًا.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية الأساسية:**
- Papineni, K., et al. (2002). *"BLEU: a Method for Automatic Evaluation of Machine Translation"*. ACL. [الورقة التأسيسية التي عرّفت BLEU]
- Popović, M. (2015). *"chrF: character n-gram F-score for automatic MT evaluation"*. WMT. [الورقة الأساسية لـ chrF]
- Rei, R., et al. (2020). *"COMET: A Neural Framework for MT Evaluation"*. EMNLP. [الورقة الرسمية لإطار COMET]

**مصادر إضافية:**
- NLLB Team (2022). *"No Language Left Behind: Scaling Human-Centered Machine Translation"* — ورقة Meta حول نموذج NLLB-200 الذي يدعم 200+ لغة بما فيها لغات عربية نادرة اللهجات.
- Freitag, M., et al. (2022). *"Results of WMT22 Metrics Shared Task"* — المرجع السنوي الأهم لمقارنة أداء مقاييس تقييم الترجمة المختلفة مقابل الحكم البشري.
- مكتبة `sacrebleu`: [https://github.com/mjpost/sacrebleu](https://github.com/mjpost/sacrebleu) — المعيار الصناعي الموحّد لحساب BLEU/chrF بطريقة قابلة للمقارنة عبر الأبحاث.
- مكتبة `COMET` من Unbabel: [https://github.com/Unbabel/COMET](https://github.com/Unbabel/COMET)

---

✅ **انتهى الفصل 52.** أخبرني متى تريد المتابعة إلى **الفصل 53: RAG الكامل (Dense Retrieval، FAISS/Chroma، Hybrid Search، Re-ranking)** — أحد أهم الفصول العملية في الكتاب كله! 🚀

===========================================================================================================================================================================

---

- **تجربة Python:** [`chapter_52.py`](../../../book_code/examples/chapters/chapter_52.py)
- **دفتر تفاعلي:** [`chapter_52.ipynb`](../../../book_code/notebooks/chapters/chapter_52.ipynb)
