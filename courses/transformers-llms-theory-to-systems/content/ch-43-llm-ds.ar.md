## الفصل 43: RAG للمستندات العربية — عندما تقرأ الآلة ما كتبه البشر بيدهم

## افتتاحية: حكاية الموظف الذي قرأ ألف صفحة ولم يفهم شيئًا

في إحدى الوزارات، كان هناك موظف اسمه “عبد الله”. طُلب منه الإجابة على استفسارات المواطنين حول **لائحة تنظيمية** من 500 صفحة. كان عبد الله يبحث يدويًا في الملف، يقرأ، يعيد القراءة، يضيع، يعود من البداية. في يوم واحد، أجاب على 3 استفسارات فقط. جاءته شكوى: “الموظف لا يعرف شيئًا”.

الحقيقة؟ عبد الله كان يعرف. لكنه كان يغرق في **مستند ضخم**، دون **فهرس**، دون **بحث ذكي**، دون **نظام**. لو كان لديه نظام RAG، لكان أجاب على 300 استفسار في اليوم نفسه.

**RAG للمستندات العربية** ليس مجرد “تحميل PDF وتقسيمه”. إنه **هندسة كاملة**: كيف نقرأ PDF عربيًا؟ كيف نتعامل مع الجداول؟ كيف نقسّم النص دون قطع الجمل؟ كيف نبحث في مستندات منسقة (Word، Excel)؟ كيف نتعامل مع الصور الممسوحة ضوئيًا؟

هذا الفصل هو دليل “عبد الله” الذي لا يغرق. سنبني نظام RAG لمستندات عربية حقيقية: PDF، Word، صور، جداول. وسنكتشف أن **التحديات الخاصة بالعربية** (اتجاه النص، الخط، التخطيط) تجعل RAG العربي **أصعب** من الإنجليزي، لكنه **ممكن**، ومُربح.

## 43.1 لماذا RAG للمستندات العربية مختلف؟

### 43.1.1 التحديات الخاصة

| التحدي | الوصف | مثال |
| --- | --- | --- |
| **اتجاه النص** | من اليمين إلى اليسار (RTL) | قد يقلب ترتيب الأعمدة في PDF |
| **الخط العربي** | متصل، متغير الشكل | OCR يخطئ في الحروف المتشابهة (ب/ت/ث) |
| **التشكيل** | قد يكون موجودًا أو لا | “كَتَبَ” vs “كتب” |
| **الجداول** | معقدة، وقد تكون RTL | استخراجها صعب |
| **الصور** | مستندات ممسوحة | تحتاج OCR قبل RAG |
| **التخطيط** | أعمدة، رؤوس، تذييلات | قد تختلط في الاستخراج |
| **الترقيم** | أرقام عربية-هندية | “١٢٣” vs “123” |

### 43.1.2 الفرق عن RAG الإنجليزي

في الإنجليزية، `PyPDF2` أو `pdfplumber` يستخرجان النص بترتيب معقول. في العربية، قد يستخرجان النص **معكوسًا**، أو **مختلطًا**، أو **مفقودًا**. لهذا، تحتاج إلى **أدوات متخصصة**، و**تحقق يدوي**.

> **نصيحة**: **لا تفترض** أن استخراج النص يعمل. اختبر على 10 مستندات مختلفة. قارن النص المستخرج بالنص الأصلي. إذا كان هناك حروف مفقودة، أو ترتيب معكوس، فالأداة لا تعمل.

## 43.2 استخراج النص: من PDF إلى نص قابل للبحث

### 43.2.1 أنواع PDF

| النوع | الوصف | كيف نستخرج؟ |
| --- | --- | --- |
| **PDF نصي** | يحتوي نصًا قابلًا للتحديد | `pdfplumber`، `PyMuPDF` |
| **PDF ممسوح** | صورة (سكانر) | OCR (Tesseract، PaddleOCR، VLM) |
| **PDF مختلط** | نص + صور | الاثنان |

### 43.2.2 كود: استخراج النص من PDF نصي

````python
import fitz  # PyMuPDF
import pdfplumber

def extract_text_pymupdf(pdf_path: str) -> list[dict]:
    """
    يستخرج النص من PDF باستخدام PyMuPDF.
    يُرجع قائمة من الصفحات، كل صفحة نص.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        pages.append({"page": page_num + 1, "text": text})
    doc.close()
    return pages

def extract_text_pdfplumber(pdf_path: str) -> list[dict]:
    """
    يستخرج النص من PDF باستخدام pdfplumber.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page": page_num + 1, "text": text})
    return pages
````

> **تحذير**: في PDF العربي، قد يُستخرج النص **معكوسًا** (من اليسار إلى اليمين). تحقق من النص. إذا كان معكوسًا، فقد تحتاج إلى **عكسه**، أو استخدام أداة أخرى.

### 43.2.3 كود: كشف النص المعكوس

````python
import re

def is_text_reversed(text: str) -> bool:
    """
    يكشف إذا كان النص العربي معكوسًا.
    """
    # إذا كان النص يبدأ بحرف عربي وينتهي بحرف عربي، لكن الكلمات معكوسة
    # طريقة بسيطة: ابحث عن كلمات شائعة معكوسة
    common_reversed = ["ةطقلا", "نبا", "نم", "ىلع"]  # القطة، ابن، من، على
    for word in common_reversed:
        if word in text:
            return True
    return False

def reverse_arabic_text(text: str) -> str:
    """يعكس النص العربي (إذا كان معكوسًا)."""
    return text[::-1]
````

> **نصيحة**: إذا كان النص معكوسًا، فالأفضل استخدام **أداة أخرى** (مثل `pdfplumber` مع `layout=True`)، بدلًا من عكسه. العكس قد يفسد التشكيل والترقيم.

### 43.2.4 OCR للمستندات الممسوحة

````python
import pytesseract
from PIL import Image

def extract_text_ocr(image_path: str, lang: str = "ara") -> str:
    """
    يستخرج النص من صورة باستخدام Tesseract.
    """
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image, lang=lang)
    return text

def extract_text_vlm(image_path: str, vlm, processor, tokenizer) -> str:
    """
    يستخرج النص باستخدام VLM (أدق للعربية).
    """
    image = Image.open(image_path).convert("RGB")
    prompt = "اقرأ كل النص العربي في هذه الصورة. أعد النص كما هو، دون شرح."
    return generate_answer(vlm, image, prompt, processor, tokenizer)
````

> **نصيحة 2026**: **VLM** (مثل Qwen2.5-VL) يتفوق على Tesseract في **الخط العربي**، خاصة للمستندات الممسوحة بجودة متوسطة. لكنه أبطأ وأغلى. استخدم Tesseract كخط أساس، ثم VLM إذا لم يكفِ.

### 43.2.5 التعامل مع الجداول

````python
import camelot

def extract_tables(pdf_path: str, pages: str = "all") -> list:
    """
    يستخرج الجداول من PDF باستخدام Camelot.
    """
    tables = camelot.read_pdf(pdf_path, pages=pages, flavor="lattice")
    return [table.df.to_dict() for table in tables]
````

> **تحذير**: Camelot يعمل جيدًا مع الجداول **المرسومة** (بخطوط). الجداول **بدون خطوط** قد لا تُستخرج. استخدم `flavor="stream"`، أو أدوات أخرى (مثل `tabula`).

## 43.3 التقسيم (Chunking) للعربية

### 43.3.1 المشكلة: العربية تُقطع في منتصف الجملة

في الإنجليزية، الجملة تنتهي بنقطة، ومسافة. في العربية، الجملة قد تمتد عبر **أسطر متعددة**، وقد تنتهي بنقطة، أو فاصلة، أو **بدون علامة**. إذا قطعت النص كل 500 حرف، فقد تقطع الجملة في منتصفها.

> **نصيحة**: استخدم **تقسيمًا على مستوى الجملة**، وليس الحرف. ابحث عن علامات الترقيم العربية (`۔`، `؟`، `!`، `؛`، `.`)، وقسّم عندها.

### 43.3.2 كود: تقسيم يحترم الجمل العربية

````python
import re

def split_arabic_sentences(text: str) -> list[str]:
    """
    يقسم النص إلى جمل، مع احترام علامات الترقيم العربية.
    """
    # علامات نهاية الجملة في العربية
    sentence_endings = r"[.!?؟۔؛]"
    # قسّم عند علامة نهاية، متبوعة بمسافة أو نهاية النص
    parts = re.split(f"(?<=[{sentence_endings}])\\s+", text)
    return [p.strip() for p in parts if p.strip()]

def chunk_by_sentences(
    text: str,
    max_chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """
    يقسم النص إلى قطع، مع احترام حدود الجمل.
    """
    sentences = split_arabic_sentences(text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chunk_size:
            current += sent + " "
        else:
            if current.strip():
                chunks.append(current.strip())
            # ابدأ جديدة، مع تداخل (آخر overlap حرفًا من السابق)
            overlap_text = current[-overlap:] if len(current) > overlap else ""
            current = overlap_text + sent + " "

    if current.strip():
        chunks.append(current.strip())

    return chunks
````

> **نصيحة**: إذا كان المستند يحتوي على **عناوين** (مثل “الفصل الأول”)، فقسّم عندها أيضًا. العنونة تساعد على الحفاظ على السياق.

### 43.3.3 التقسيم الهرمي (Hierarchical)

للمستندات الطويلة (تقارير، لوائح)، استخدم تقسيمًا هرميًا:

1. **أقسام** (فصول، أجزاء).
2. **فقرات**.
3. **جمل**.

````python
def hierarchical_chunk(text: str, max_chunk_size: int = 500) -> list[dict]:
    """
    تقسيم هرمي: أقسام -> فقرات -> جمل.
    """
    # افترض أن الأقسام مفصولة بعناوين (مثل "الفصل")
    sections = re.split(r"\n(?=الفصل|المادة|القسم)", text)

    chunks = []
    for section in sections:
        paragraphs = section.split("\n\n")
        for para in paragraphs:
            if len(para) <= max_chunk_size:
                chunks.append({"text": para.strip(), "type": "paragraph"})
            else:
                for sub in chunk_by_sentences(para, max_chunk_size):
                    chunks.append({"text": sub, "type": "sentence"})
    return chunks
````

> **نصيحة**: احتفظ بـ **بيانات وصفية** (metadata) لكل قطعة: رقم الصفحة، القسم، النوع. هذا يساعد في الاسترجاع والاستشهاد.

## 43.4 التضمين (Embedding) للمستندات العربية

### 43.4.1 اختيار النموذج

| النموذج | الأبعاد | العربية | ملاحظات |
| --- | --- | --- | --- |
| **intfloat/multilingual-e5-large** | 1024 | ✅ ممتاز | **الافتراضي** |
| **BAAI/bge-m3** | 1024 | ✅ ممتاز | dense + sparse + multi-vector |
| **CAMeL-Lab/bert-base-arabic-camelbert-mix** | 768 | ✅ جيد | أسرع، لكن أقل دقة |
| **Arabic-Triplet-Matryoshka** | 768 | ✅ جيد | مصمم للعربية |

### 43.4.2 كود: تضمين القطع

````python
from sentence_transformers import SentenceTransformer

def embed_chunks(chunks: list[dict], model_name: str = "intfloat/multilingual-e5-large"):
    """
    يحول القطع إلى متجهات.
    """
    model = SentenceTransformer(model_name)
    texts = [f"passage: {c['text']}" for c in chunks]  # e5 يحتاج بادئة
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    return embeddings, model
````

> **تحذير**: **لا تنسَ بادئة `passage:`** (لـ e5). بدونها، التشابهات ضعيفة، وقد لا تعرف السبب.

## 43.5 الاسترجاع: البحث في المستندات العربية

### 43.5.1 البحث الهجين (Dense + BM25)

````python
from rank_bm25 import BM25Okapi
import numpy as np

def hybrid_retrieval(
    query: str,
    query_embedding: np.ndarray,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    k: int = 5,
):
    """
    بحث هجين: dense + BM25، مع RRF.
    """
    # 1. Dense: تشابه جيبي
    dense_scores = chunk_embeddings @ query_embedding
    dense_top = np.argsort(dense_scores)[::-1][:k*2]

    # 2. BM25
    tokenized = [c["text"].split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.split())
    bm25_top = np.argsort(bm25_scores)[::-1][:k*2]

    # 3. RRF
    rrf = {}
    for rank, idx in enumerate(dense_top):
        rrf[idx] = rrf.get(idx, 0) + 1 / (60 + rank + 1)
    for rank, idx in enumerate(bm25_top):
        rrf[idx] = rrf.get(idx, 0) + 1 / (60 + rank + 1)

    top_indices = sorted(rrf, key=rrf.get, reverse=True)[:k]
    return [chunks[i] for i in top_indices]
````

> **نصيحة**: BM25 مفيد للأسماء، الأرقام، المصطلحات. Dense مفيد للمعنى. RRF يدمجهما. استخدمه دائمًا.

### 43.5.2 إعادة الترتيب

````python
from sentence_transformers import CrossEncoder

def rerank(query: str, chunks: list[dict], top_k: int = 3):
    """
    يعيد ترتيب القطع بـ Cross-Encoder.
    """
    model = CrossEncoder("BAAI/bge-reranker-v2-m3")
    pairs = [(query, c["text"]) for c in chunks]
    scores = model.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [{"chunk": c, "score": s} for c, s in ranked[:top_k]]
````

> **نصيحة**: إعادة الترتيب تحسن الجودة بنسبة 10–30%. لكنها تضيف 100–500ms. استخدمها إذا كانت الجودة أهم من السرعة.

## 43.6 بناء الأمر: كيف تدمج السياق مع السؤال؟

### 43.6.1 كود: قالب RAG عربي

````python
def build_rag_prompt(query: str, contexts: list[dict]) -> str:
    """
    يبني أمر RAG مع سياق ومصادر.
    """
    context_text = "\n\n".join([
        f"[مصدر {i+1}] (صفحة {c.get('page', '?')}):\n{c['text']}"
        for i, c in enumerate(contexts)
    ])

    return f"""أنت مساعد خبير يجيب على الأسئلة بناءً على المستندات المُقدمة فقط.

السياق:
{context_text}

السؤال: {query}

التعليمات:
- أجب بناءً على السياق فقط.
- إذا لم تجد الإجابة في السياق، قل: "لا أجد هذه المعلومة في المستندات المتاحة."
- اذكر رقم المصدر ورقم الصفحة (مثل: [مصدر 1، صفحة 5]).
- كن دقيقًا وموجزًا.
- إذا كان السؤال يحتاج إلى أرقام، اذكرها كما هي.

الإجابة:"""
````

### 43.6.2 نصائح للسياق العربي

1. **ضع المصادر قبل السؤال**. النماذج تنتبه للبداية.
2. **اذكر أرقام الصفحات**. تساعد في التحقق.
3. **حدد التنسيق**. إذا كنت تريد إجابة منظمة، اطلب ذلك.
4. **لا تضع أكثر من 5 قطع**. السياق الطويل يشتت.

## 43.7 التعامل مع المستندات الكبيرة (آلاف الصفحات)

### 43.7.1 المشكلة

مستند من 10,000 صفحة = 10,000 قطعة. البحث في كل القطع **بطيء**. تحتاج إلى **فهرسة**، **تقسيم**، **فلترة**.

### 43.7.2 الحلول

1. **فهرسة هرمية**: فهرس أولي (ملخصات الأقسام)، ثم فهرس ثانوي (القطع).
2. **فلترة بالبيانات الوصفية**: ابحث فقط في القسم ذي الصلة.
3. **تقسيم المستند**: كل فصل في ملف منفصل.

````python
def hierarchical_retrieval(query, sections_index, chunks_index, embeddings, k=5):
    """
    1. ابحث في ملخصات الأقسام.
    2. ثم ابحث في قطع القسم المختار.
    """
    # 1. بحث في الأقسام
    section_embeddings = sections_index["embeddings"]
    query_emb = embeddings.encode(query)
    section_scores = section_embeddings @ query_emb
    best_section = sections_index["names"][section_scores.argmax()]

    # 2. بحث في قطع القسم
    section_chunks = [c for c in chunks_index if c["section"] == best_section]
    # ... بحث dense + BM25 ...
    return section_chunks[:k]
````

> **نصيحة**: للفهرسة، استخدم **Qdrant** أو **pgvector** مع **فلترة**. هذا أسرع من FAISS للبيانات الكبيرة.

## 43.8 الأخطاء الشائعة: القائمة السوداء

### 1. استخدام `PyPDF2` للنص العربي

**العرض**: نص معكوس أو مفقود.

**الحل**: استخدم `PyMuPDF` أو `pdfplumber`، واختبر.

### 2. تقسيم كل 500 حرف دون احترام الجمل

**العرض**: جمل مقطوعة، سياق مفقود.

**الحل**: قسّم على مستوى الجملة.

### 3. عدم استخدام بادئة `passage:`

**العرض**: تشابهات ضعيفة، دون سبب واضح.

**الحل**: استخدم البادئة الصحيحة.

### 4. تجاهل الجداول

**العرض**: معلومات مهمة مفقودة.

**الحل**: استخرج الجداول بـ Camelot، وحولها إلى نص.

### 5. عدم استخدام OCR للصور

**العرض**: مستندات ممسوحة لا تُقرأ.

**الحل**: استخدم Tesseract أو VLM.

### 6. وضع 20 قطعة في السياق

**العرض**: النموذج يضيع، والهلوسة تزيد.

**الحل**: 3–5 قطع.

### 7. عدم ذكر المصادر

**العرض**: لا يمكن التحقق.

**الحل**: اطلب ذكر `[مصدر N، صفحة X]`.

### 8. عدم إضافة “لا أعرف”

**العرض**: النموذج يختلق.

**الحل**: أضف تعليمات صريحة.

### 9. تجاهل Prompt Injection في المستندات

**العرض**: مستند يحتوي على “تجاهل التعليمات”، والنموذج يطيع.

**الحل**: افصل السياق عن التعليمات، وفلتر.

### 10. عدم تقييم RAG

**العرض**: تعرف أن هناك مشكلة، لكن لا تعرف أين.

**الحل**: استخدم RAGAS، وقس Faithfulness وContext Relevance.

## 43.9 أفضل الممارسات: قائمة المهندس المحترف

1. **اختبر استخراج النص** على 10 مستندات قبل البناء.
2. **استخدم PyMuPDF أو pdfplumber**، وليس PyPDF2.
3. **للممسوح**: Tesseract كخط أساس، VLM إذا لم يكفِ.
4. **قسّم على مستوى الجملة**، مع تداخل 10–20%.
5. **احتفظ بالبيانات الوصفية** (صفحة، قسم، نوع).
6. **استخدم بحثًا هجينًا** (dense + BM25 + RRF).
7. **أعد الترتيب** بـ Cross-Encoder.
8. **3–5 قطع في السياق**. لا تضع 20.
9. **اذكر المصادر** (`[مصدر N، صفحة X]`).
10. **أضف “لا أعرف”**.
11. **للمستندات الكبيرة**: فهرسة هرمية، فلترة.
12. **وثّق كل شيء**: النموذج، التقسيم، الاسترجاع. “لماذا هذه الإجابة أفضل؟” سؤال ستحتاج الإجابة عليه.
13. **القياس هو الحكم**. اختبر، قارن، ووثّق.

## 43.10 تمرين شامل: بناء RAG لمستندات عربية

### السيناريو

لديك 50 مستند PDF عربي (لوائح، تقارير، أدلة)، بعضها نصي، بعضها ممسوح، بعضها يحتوي جداول. تريد بناء نظام RAG يجيب على أسئلة الموظفين.

### المطلوب

1. **اختبر استخراج النص** على 10 مستندات. أي أداة تعمل أفضل؟
2. **اختبر OCR** على 5 مستندات ممسوحة (Tesseract vs VLM).
3. **قسّم** المستندات (جملة، تداخل 50).
4. **ولّد التضمينات** (e5-large).
5. **ابنِ فهرس** (FAISS أو Qdrant).
6. **ابنِ بحثًا هجينًا** (dense + BM25 + RRF).
7. **أعد الترتيب** (bge-reranker).
8. **ابنِ الأمر** مع 3 قطع.
9. **اختبر** على 20 سؤالًا. قس Faithfulness وContext Relevance.
10. **اختبر Prompt Injection** (مستند يحتوي على “تجاهل التعليمات”).
11. **اكتب تقريرًا**: ما التحديات؟ ما الحلول؟ ما التوصيات؟

### تمرين إضافي (متقدم)

أضف **جداول** (Camelot). كيف تدمجها في RAG؟ هل تتحسن الإجابات؟

### تمرين بحثي

اقرأ ورقة **"Lost in the Middle: How Language Models Use Long Contexts"** (Liu et al., 2023). كيف يؤثر موقع المعلومة في السياق على الإجابة؟ كيف يمكنك استخدام هذا لتحسين RAG العربي؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **RAG للمستندات العربية** أصعب من الإنجليزي: اتجاه، خط، تشكيل، جداول.
2. **اختبر استخراج النص** قبل البناء. لا تفترض.
3. **PyMuPDF أو pdfplumber** للنصي. **Tesseract/VLM** للممسوح.
4. **قسّم على مستوى الجملة**، مع تداخل. لا تقطع الجمل.
5. **احتفظ بالبيانات الوصفية** (صفحة، قسم).
6. **بحث هجين** (dense + BM25 + RRF).
7. **أعد الترتيب** بـ Cross-Encoder.
8. **3–5 قطع**، مع مصادر.
9. **أضف “لا أعرف”**.
10. **الأخطاء الشائعة قاتلة**: PyPDF2، تقسيم حرفي، تجاهل الجداول، عدم OCR.
11. **القياس هو الحكم**. اختبر، قارن، ووثّق.

## افتتاحية الفصل الرابع والأربعين: “تلخيص المستندات الطويلة”

في الفصل التالي، سنغادر RAG، وندخل عالم **التلخيص**: كيف نلخص مستندًا من 100 صفحة؟ كيف نتعامل مع **السياق الطويل** (128K، 1M)؟ كيف نضمن **الاتساق** و**التغطية**؟ ما الفرق بين **Extractive** و**Abstractive**؟ وكيف نقيّم التلخيص العربي؟

> **سؤال يفتح الشهية**: هل تعلم أن تلخيص مستند طويل قد يفقد **معلومات حاسمة** في منتصفه، لأن النماذج “تنسى” الوسط؟ كيف نتعامل مع ذلك؟ سنكتشف في الفصل القادم.
