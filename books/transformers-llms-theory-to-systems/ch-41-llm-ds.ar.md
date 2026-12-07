## الفصل 41: تحليل المشاعر بالعربية — عندما تصبح "ما شاء الله" سخرية

## افتتاحية: حكاية التاجر الذي فهم "الله يعطيك العافية" خطأ

في سوق قديم، كان هناك تاجر أقمشة اسمه “أبو سالم”. اشترى نظامًا لتحليل مشاعر العملاء، ليعرف من الراضي ومن الغاضب. جاءته رسالة من عميل: “الله يعطيك العافية، القماش وصل بعد ثلاثة أسابيع”. النظام قرأ “الله يعطيك العافية” (دعاء إيجابي)، وصنّف الرسالة **إيجابية**. لكن أبو سالم، بخبرته، عرف أن العميل **غاضب**: “الله يعطيك العافية” هنا **سخرية**، لأن القماش تأخر ثلاثة أسابيع.

هذه هي مشكلة **تحليل المشاعر بالعربية**. اللغة العربية ليست مجرد كلمات. إنها **سياق**، **نبرة**، **لهجة**، **دين**، **ثقافة**. “ما شاء الله” قد تكون إعجابًا، أو سخرية. “يا سلام” قد تكون مدحًا، أو استنكارًا. “حلو” قد تكون رضًا، أو تهكمًا. النموذج الذي يتعلم من الكلمات فقط، سيفشل. النموذج الذي يتعلم من **السياق**، قد ينجح.

هذا الفصل هو دليل بناء مصنف مشاعر عربي **يفهم**، وليس فقط **يقرأ**. سنبدأ من البيانات، مرورًا بالنماذج، إلى النشر. وسنكتشف أن **اللهجات** و**التهكم** و**الرموز التعبيرية** ليست تحديات هامشية. إنها **جوهر المشكلة**.

## 41.1 لماذا تحليل المشاعر بالعربية صعب؟

### 41.1.1 التحديات الخمسة

| التحدي | الوصف | مثال |
| --- | --- | --- |
| **اللهجات** | فصحى، خليجية، مصرية، شامية، مغربية | “مبسوط” (خليجي) = “سعيد” (فصحى) |
| **التهكم** | الكلمات إيجابية، المعنى سلبي | “ما شاء الله، وصل بعد شهر!” |
| **الرموز التعبيرية** | قد تغير المعنى | “الخدمة سيئة 😍” (سخرية) |
| **الاختلاط** | عربي + إنجليزي + أرقام | “المنتج حلو بس overpriced” |
| **التطبيع** | همزات، تشكيل، تطويل | “إيه”، “ايه”، “إية” |

### 41.1.2 لماذا التهكم خطير؟

لأن النموذج يتعلم من **الكلمات**، والتهكم يقلب المعنى **دون تغيير الكلمات**. “خدمة ممتازة” قد تكون مدحًا، أو سخرية، حسب السياق والنبرة. النموذج الذي لا يفهم التهكم، سيعطي إجابات **خاطئة بثقة**.

> **نصيحة**: لا تحاول حل التهكم بالكلمات. ابحث عن **إشارات سياقية**: علامات تعجب، إيموجي، تناقض بين الكلمات والموقف. أحيانًا تحتاج إلى **نموذج أكبر** (مثل GPT-4) للتعامل مع التهكم.

### 41.1.3 لماذا اللهجات صعبة؟

لأن النموذج قد يتدرب على الفصحى، ويختبر على الخليجية. الكلمات مختلفة، والنحو مختلف، وحتى **المشاعر** قد تُعبَّر عنها بشكل مختلف. “زين” (خليجي) = “جيد” (فصحى). “مش بطال” (مصري) = “ليس سيئًا” (فصحى).

> **نصيحة 2026**: إذا كان تطبيقك يستهدف لهجة محددة، فدرّب على تلك اللهجة. إذا كان يستهدف كل اللهجات، فاستخدم نموذجًا متعدد اللغات/اللهجات (مثل Qwen2.5 أو Aya)، وأضف بيانات من كل اللهجات.

## 41.2 البيانات: من أين نبدأ؟

### 41.2.1 المصادر

| المصدر | الحجم | اللهجة | الترخيص |
| --- | --- | --- | --- |
| **ASTD** (Arabic Sentiment Tweets Dataset) | 10K | فصحى/خليجي | مفتوح |
| **ArSAS** | 20K | فصحى/خليجي | مفتوح |
| **LABR** | 63K | فصحى | مفتوح |
| **Arabic Twitter** | ملايين | مختلط | يحتاج تنظيف |
| **مراجعات Google Play** | آلاف | مختلط | علني |
| **بياناتك الخاصة** | حسب | حسب | حسب |

> **نصيحة**: ابدأ بمجموعة مفتوحة (مثل ASTD أو ArSAS). أضف بياناتك الخاصة لاحقًا. لا تبدأ من الصفر.

### 41.2.2 كود: تحميل وتنظيف البيانات

````python
import pandas as pd
import re
import unicodedata

def normalize_arabic(text: str) -> str:
    """تطبيع عربي بسيط."""
    if not isinstance(text, str):
        return ""
    # إزالة التطويل
    text = re.sub(r"\u0640", "", text)
    # إزالة التشكيل
    text = re.sub(r"[\u064B-\u0652]", "", text)
    # توحيد الهمزات
    text = re.sub(r"[إأآٱ]", "ا", text)
    # توحيد التاء المربوطة
    text = text.replace("ة", "ه")
    # توحيد الأرقام العربية
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    # إزالة الروابط
    text = re.sub(r"http\S+|www\S+", "", text)
    # إزالة الإشارات (@mentions)
    text = re.sub(r"@\w+", "", text)
    # توحيد المسافات
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_dataset(path: str) -> pd.DataFrame:
    """يحمل بيانات ويطبع إحصاءات."""
    df = pd.read_csv(path)
    # افترض أن الأعمدة: text, label (positive/negative/neutral)
    df["text"] = df["text"].apply(normalize_arabic)
    df = df[df["text"].str.len() > 3]  # إزالة النصوص القصيرة جدًا
    df = df.drop_duplicates(subset=["text"])
    print(f"Loaded {len(df)} samples")
    print(df["label"].value_counts())
    return df

# مثال
# df = load_dataset("astd.csv")
````

> **تحذير**: **لا تحذف الإيموجي**. في تحليل المشاعر، الإيموجي (😍، 😡، 😢) إشارة قوية. إذا أزلتها، فقدت معلومة. إما احتفظ بها، أو حوّلها إلى رموز نصية (مثل `[SMILE]`، `[ANGRY]`).

### 41.2.3 كود: تحويل الإيموجي إلى نص

````python
import emoji

def emoji_to_text(text: str) -> str:
    """يحول الإيموجي إلى وصف نصي."""
    return emoji.demojize(text, language="ar")

# مثال
print(emoji_to_text("الخدمة سيئة 😡"))  # "الخدمة سيئة :وجه_غاضب:"
````

> **نصيحة**: استخدم `emoji.demojize` بدلًا من حذف الإيموجي. هذا يحافظ على المعلومة، ويجعلها قابلة للتحليل.

## 41.3 خط الأساس: TF-IDF + Logistic Regression

### 41.3.1 لماذا نبدأ بسيطًا؟

قبل استخدام نموذج كبير (7B معامل)، جرّب **TF-IDF + Logistic Regression**. إنه:

- **سريع**: يتدرب في ثوانٍ.
- **رخيص**: لا يحتاج إلى GPU.
- **قابل للتفسير**: يمكنك رؤية الكلمات المؤثرة.
- **خط أساس قوي**: أحيانًا يتفوق على النماذج الكبيرة في المهام البسيطة.

### 41.3.2 كود: TF-IDF + LR

````python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

def train_tfidf_baseline(df: pd.DataFrame):
    """يدرب خط أساس TF-IDF + LR."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2,
            analyzer="word",
        )),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(classification_report(y_test, y_pred))
    print(f"F1 (macro): {f1_score(y_test, y_pred, average='macro'):.4f}")
    return pipeline, X_test, y_test
````

> **نصيحة**: `class_weight="balanced"` مهم إذا كانت الفئات غير متوازنة. بدونه، النموذج قد يتجاهل الفئة النادرة.

> **توقع**: TF-IDF + LR عادة يعطي **F1 (macro) 0.70–0.80** على بيانات عربية. إذا كان أقل، فالمشكلة في البيانات، وليس في النموذج.

## 41.4 الضبط الدقيق: نموذج صغير مضبوط

### 41.4.1 لماذا نموذج صغير؟

- **أسرع** من 7B (10× أسرع في الاستدلال).
- **أرخص** (يمكن تشغيله على GPU صغيرة).
- **دقيق** بما يكفي (غالبًا يتفوق على TF-IDF بـ 5–10 نقاط).

### 41.4.2 كود: ضبط نموذج صغير

````python
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
import torch

def prepare_dataset(df: pd.DataFrame, tokenizer, label2id: dict, max_length: int = 128):
    """يحول DataFrame إلى Dataset."""
    ds = Dataset.from_pandas(df[["text", "label"]])

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    ds = ds.map(tokenize, batched=True)
    ds = ds.map(lambda x: {"labels": label2id[x["label"]]})
    ds = ds.remove_columns(["text", "label"])
    return ds

def train_small_model(
    df: pd.DataFrame,
    model_name: str = "aubmindlab/bert-base-arabertv02",
    output_dir: str = "./sentiment_model",
):
    """يدرب نموذج تصنيف مشاعر عربي."""
    labels = sorted(df["label"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    # تقسيم
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    train_ds = prepare_dataset(train_df, tokenizer, label2id)
    val_ds = prepare_dataset(val_df, tokenizer, label2id)

    # إعدادات التدريب
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=50,
    )

    def compute_metrics(eval_pred):
        from sklearn.metrics import f1_score
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        return {"f1": f1_score(labels, preds, average="macro")}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return model, tokenizer
````

> **نصيحة**: `aubmindlab/bert-base-arabertv02` هو نموذج BERT عربي قوي. بديل جيد: `CAMeL-Lab/bert-base-arabic-camelbert-mix`، أو `UBC-NLP/MARBERT`. جرّب أكثر من واحد.

> **توقع**: AraBERT عادة يعطي **F1 (macro) 0.80–0.88** على بيانات عربية. إذا كان أقل، فتحقق من التطبيع، أو جرب نموذجًا آخر.

## 41.5 الضبط الدقيق: LoRA على نموذج أكبر

### 41.5.1 متى نستخدم LoRA؟

إذا كان النموذج الصغير لا يكفي (F1 < 0.80)، أو إذا كنت تريد استخدام نموذج أكبر (7B) دون تدريب كامل. LoRA يعطيك جودة نموذج كبير، بتكلفة نموذج صغير.

### 41.5.2 كود: LoRA على Qwen2.5

````python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

def prepare_chat_dataset(df: pd.DataFrame, tokenizer):
    """يحول البيانات إلى صيغة محادثة."""
    def format_example(row):
        return {
            "messages": [
                {"role": "system", "content": "أنت مصنف مشاعر. صنّف النص إلى: إيجابي، سلبي، محايد. أعد كلمة واحدة فقط."},
                {"role": "user", "content": row["text"]},
                {"role": "assistant", "content": row["label"]},
            ]
        }

    ds = Dataset.from_pandas(df)
    ds = ds.map(format_example, remove_columns=ds.column_names)
    return ds

def train_lora_sentiment(df: pd.DataFrame):
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    train_ds = prepare_chat_dataset(df, tokenizer)

    args = SFTConfig(
        output_dir="./sentiment_lora",
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=20,
        save_strategy="epoch",
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model("./sentiment_lora_final")
    return model, tokenizer
````

> **نصيحة**: استخدم `messages` بدلًا من نص مسطح. `SFTTrainer` سيطبق `chat_template` تلقائيًا، مما يضمن التنسيق الصحيح.

## 41.6 المقارنة: صغير مضبوط أم كبير بـ Prompting؟

### 41.6.1 جدول المقارنة

|  | **BERT صغير مضبوط** | **LoRA على 7B** | **GPT-4o-mini (Prompt)** |
| --- | --- | --- | --- |
| **F1 (متوقع)** | 0.82–0.88 | 0.85–0.90 | 0.80–0.88 |
| **زمن الاستجابة** | < 50ms | 200–500ms | 500–1500ms |
| **التكلفة / 1M طلب** | ~\$5 (GPU) | ~\$50 (GPU) | ~\$500 (API) |
| **التهكم** | ضعيف | متوسط | **جيد** |
| **اللهجات** | متوسط (حسب البيانات) | جيد | جيد |
| **التحكم** | كامل | كامل | محدود |
| **الخصوصية** | كامل | كامل | يعتمد على API |

> **قاعدة 2026**: ابدأ بـ **BERT صغير مضبوط**. إذا كان التهكم أو اللهجات مشكلة، فانتقل إلى **LoRA على 7B**. استخدم **GPT-4o-mini** فقط إذا كنت تحتاج إلى مرونة عالية، أو بيانات قليلة جدًا.

### 41.6.2 كود: Prompting مع GPT-4o-mini

````python
from openai import OpenAI
client = OpenAI()

def classify_with_gpt(text: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """أنت مصنف مشاعر عربي خبير. صنّف النص إلى: إيجابي، سلبي، محايد.
انتبه للتهكم: "ما شاء الله، وصل بعد شهر" هي سلبية.
انتبه للهجات: "مبسوط" = إيجابي، "مش بطال" = محايد/إيجابي.
أعد كلمة واحدة فقط."""},
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=10,
    )
    return response.choices[0].message.content.strip()
````

> **تحذير**: Prompting مع نموذج عام قد يعطي **إجابات غير متسقة**. استخدم `temperature=0`، واختبر على 50 عينة قبل النشر.

## 41.7 التعامل مع التهكم واللهجات

### 41.7.1 كشف التهكم

التهكم صعب. لكن هناك **إشارات**:

- تناقض بين الكلمات والموقف (“خدمة ممتازة” + “انتظرت 3 ساعات”).
- إيموجي متناقض (😍 مع كلام سلبي).
- علامات تعجب متعددة (!!!!).
- كلمات مثل “ما شاء الله”، “الله يعطيك العافية” في سياق شكوى.

````python
def detect_sarcasm_heuristic(text: str) -> bool:
    """كشف تهكم بسيط ( heuristic)."""
    sarcasm_markers = [
        r"ما\s+شاء\s+الله.*(?:بعد|تأخر|انتظر)",
        r"الله\s+يعطيك\s+العافية.*(?:بعد|تأخر|انتظر)",
        r"(?:ممتاز|رائع|جميل).*!!!!",
        r"😍.*(?:سيء|سيئه|تأخر|فاشل)",
        r"(?:سيء|فاشل).*😍",
    ]
    for pattern in sarcasm_markers:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False
````

> **نصيحة**: هذه الـ heuristics **ليست كاملة**. استخدمها كـ **إشارة**، وليس حكمًا نهائيًا. النموذج (إذا دُرِّب على التهكم) قد يكون أفضل.

### 41.7.2 التعامل مع اللهجات

````python
dialect_mapping = {
    # خليجي
    "مبسوط": "سعيد",
    "زين": "جيد",
    "ما يخالف": "لا مشكلة",
    "الله يعافيك": "شكرًا",
    # مصري
    "مش بطال": "ليس سيئًا",
    "تحفة": "رائع",
    "زي الفل": "ممتاز",
    # شامي
    "منيح": "جيد",
    "كتير حلو": "جميل جدًا",
}

def normalize_dialect(text: str) -> str:
    """يحول بعض كلمات اللهجة إلى الفصحى."""
    for dialect, fusha in dialect_mapping.items():
        text = text.replace(dialect, fusha)
    return text
````

> **تحذير**: **لا تحوّل كل اللهجات إلى الفصحى**. بعض الكلمات اللهجية لها معنى عاطفي أقوى (“تحفة” أقوى من “رائع”). استخدم التطبيع **بحذر**، واختبر على مجموعة تحقق.

## 41.8 النشر

### 41.8.1 كود: خدمة النموذج بـ FastAPI

````python
from fastapi import FastAPI
from pydantic import BaseModel
import torch

app = FastAPI()

# تحميل النموذج
model = AutoModelForSequenceClassification.from_pretrained("./sentiment_model")
tokenizer = AutoTokenizer.from_pretrained("./sentiment_model")
model.eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")

class Request(BaseModel):
    text: str

class Response(BaseModel):
    label: str
    confidence: float

@app.post("/classify", response_model=Response)
def classify(req: Request):
    text = normalize_arabic(req.text)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred = probs.argmax().item()
    return Response(
        label=model.config.id2label[pred],
        confidence=probs[pred].item(),
    )

@app.get("/health")
def health():
    return {"status": "ok"}
````

> **نصيحة**: أضف **حدًا أقصى لطول النص** (مثل 512 حرفًا). النصوص الطويلة جدًا تبطئ النموذج، وقد تسبب OOM.

## 41.9 الأخطاء الشائعة: القائمة السوداء

### 1. حذف الإيموجي

**العرض**: فقدان إشارة قوية، ودقة أقل.

**الحل**: احتفظ بها، أو حوّلها إلى نص.

### 2. تجاهل التهكم

**العرض**: تصنيف خاطئ بثقة.

**الحل**: أضف أمثلة تهكم في التدريب، أو استخدم نموذجًا أكبر.

### 3. عدم التطبيع

**العرض**: نفس الكلمة بتمثيلات مختلفة.

**الحل**: طبّق تطبيعًا متسقًا.

### 4. بيانات غير متوازنة

**العرض**: النموذج يتجاهل الفئة النادرة.

**الحل**: `class_weight="balanced"`، أو إعادة عينات.

### 5. تقييم على الفصحى فقط

**العرض**: النموذج يفشل على اللهجات.

**الحل**: قيّم على لهجات متعددة.

### 6. عدم استخدام `temperature=0` في Prompting

**العرض**: نتائج غير متسقة.

**الحل**: `temperature=0`.

### 7. تجاهل الثقة (Confidence)

**العرض**: النموذج يعطي إجابة خاطئة بثقة عالية.

**الحل**: استخدم `confidence` كإشارة. إذا كانت منخفضة، أعد التوجيه إلى نموذج أكبر.

### 8. عدم اختبار على بيانات جديدة

**العرض**: النموذج يعمل في التدريب، ويفشل في الإنتاج.

**الحل**: قسّم بياناتك، واختبر على مجموعة لم يرها النموذج.

### 9. استخدام لهجة واحدة في التدريب

**العرض**: النموذج يفشل على لهجات أخرى.

**الحل**: أضف بيانات من لهجات متعددة.

### 10. عدم توثيق النموذج

**العرض**: لا تعرف لماذا هذا النموذج أفضل.

**الحل**: وثّق البيانات، النموذج، الإعدادات، النتائج.

## 41.10 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ TF-IDF + LR** كخط أساس.
2. **ثم جرّب BERT عربي** (AraBERT، MARBERT).
3. **إذا لم يكفِ، جرّب LoRA على 7B**.
4. **احتفظ بالإيموجي** (أو حوّلها).
5. **أضف أمثلة تهكم** في التدريب.
6. **قيّم على لهجات متعددة**.
7. **استخدم `class_weight`** للبيانات غير المتوازنة.
8. **`temperature=0`** في Prompting.
9. **استخدم `confidence`** كإشارة.
10. **وثّق كل قرار**: البيانات، النموذج، الإعدادات. “لماذا هذا النموذج أفضل؟” سؤال ستحتاج الإجابة عليه.
11. **القياس هو الحكم**. اختبر، قارن، ووثّق.
12. **لا تنسَ التهكم**. إنه العدو الخفي.

## 41.11 تمرين شامل: بناء مصنف مشاعر عربي

### السيناريو

لديك 10,000 تغريدة عربية (فصحى + خليجية + مصرية)، مصنفة (إيجابي/سلبي/محايد). تريد بناء مصنف، ونشره.

### المطلوب

1. **نظّف البيانات** (تطبيع، إيموجي، إزالة تكرار).
2. **قسّم** إلى تدريب/تحقق/اختبار (70/15/15).
3. **درّب TF-IDF + LR**. قس F1.
4. **درّب AraBERT**. قس F1.
5. **درّب LoRA على Qwen2.5-1.5B**. قس F1.
6. **قارن** الثلاثة. أيهم أفضل؟ لماذا؟
7. **اختبر التهكم**: 20 مثالًا. هل يخطئ النموذج؟
8. **انشر** الأفضل بـ FastAPI.
9. **اكتب تقريرًا**: ما النموذج الأفضل؟ ما التحديات؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

أضف **كشف التهكم** كـ heuristics. هل يحسن الدقة؟ ما نسبة الإنذارات الكاذبة؟

### تمرين بحثي

اقرأ ورقة **"Arabic Sentiment Analysis: A Survey"** (2023). ما التقنيات التي لم نغطها؟ جرّب واحدة منها (مثل Multilingual BERT) وقارن.

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **تحليل المشاعر بالعربية صعب**: لهجات، تهكم، إيموجي، اختلاط.
2. **ابدأ بسيطًا**: TF-IDF + LR.
3. **ثم BERT عربي**: AraBERT، MARBERT.
4. **LoRA على 7B** إذا لم يكفِ.
5. **احتفظ بالإيموجي**، أو حوّلها.
6. **التهكم عدو خفي**. أضف أمثلة، أو استخدم نموذجًا أكبر.
7. **اللهجات تحتاج بيانات متنوعة**. لا تتدرب على الفصحى فقط.
8. **`class_weight`** للبيانات غير المتوازنة.
9. **`temperature=0`** في Prompting.
10. **الأخطاء الشائعة قاتلة**: حذف الإيموجي، تجاهل التهكم، عدم التطبيع، عدم اختبار اللهجات.
11. **القياس هو الحكم**. اختبر، قارن، ووثّق.

## افتتاحية الفصل الثاني والأربعين: “الترجمة الآلية”

في الفصل التالي، سنغادر تحليل المشاعر، وندخل عالم **الترجمة الآلية**: كيف نترجم من العربية وإليها؟ ما الفرق بين **NMT** و**LLM**؟ كيف نتعامل مع **اللهجات** و**المصطلحات**؟ كيف نقيس جودة الترجمة (BLEU، COMET)؟ وما التحديات الخاصة بالعربية (اتجاه النص، التشكيل، الصرف)؟

> **سؤال يفتح الشهية**: هل تعلم أن الترجمة الآلية من العربية قد تخطئ في **الجنس** (مذكر/مؤنث) و**العدد** (مفرد/جمع) و**الزمن** (ماضٍ/مضارع) دون أن تلاحظ؟ كيف نتعامل مع ذلك؟ سنكتشف في الفصل القادم.
