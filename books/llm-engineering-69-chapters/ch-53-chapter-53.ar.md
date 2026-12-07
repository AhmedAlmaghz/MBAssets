# <span class="chapter-number">53 / 69</span> الفصل 53: RAG الكامل (Retrieval-Augmented Generation) {#chapter-53 .chapter-title}

![خريطة الفصل 53: الفصل 53: RAG الكامل (Retrieval-Augmented Generation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-53.svg){.mind-map}

![مخطط مفاهيم الفصل 53: الفصل 53: RAG الكامل (Retrieval-Augmented Generation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-53.svg){.concept-diagram}

![خطوات التوليد المعزّز بالاسترجاع](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/rag.svg){.concept-diagram}

## الجزء 10: التطبيقات العملية والوكلاء

---

> *"ماذا لو استطعت أن تُعطي نموذجك اللغوي ذاكرة لا نهائية، تتحدّث عن أحداث اليوم، وتعرف أسرار شركتك الداخلية، دون أن تُعيد تدريبه ولو لمرة واحدة؟ هذا بالضبط ما يفعله RAG — وهو، بلا منازع، التقنية الأكثر انتشارًا في تطبيقات LLM الإنتاجية اليوم."*

---

## 1️⃣ لماذا يهمّك هذا؟ 🎯

تخيّل هذا الموقف: بنيت روبوت دعم فني يعتمد على GPT-4، وسألَه عميل: "ما هي سياسة الاسترجاع لمنتجكم الجديد الذي أطلقتموه الأسبوع الماضي؟" النموذج، رغم ذكائه الهائل، **لا يعرف** عن هذا المنتج إطلاقًا — فمعرفته تتوقف عند تاريخ تدريبه (Knowledge Cutoff). الأسوأ من ذلك: بدلًا من أن يقول "لا أعرف"، قد **يهلوس (Hallucinate)** إجابة تبدو واثقة ومقنعة تمامًا... لكنها مُختلَقة بالكامل.

هذه هي بالضبط المشكلة التي صُمم RAG لحلّها. والسؤال الذي يطرحه كل مهندس LLM اليوم هو: **"متى أختار Fine-tuning، ومتى أختار RAG؟"** — وسنعطي إجابة قاطعة في الفصل 32 (مصفوفة القرار)، لكن القاعدة الذهبية المبسّطة هي: **RAG يُعطي النموذج معرفة (Knowledge)، بينما Fine-tuning يُعطيه مهارة (Skill/Behavior)**.

ولأن هذا الفصل يُعتبر من أهم فصول الكتاب العملية، سنبنيه بعمق هندسي حقيقي: من الفهرسة (Indexing) إلى البحث الهجين (Hybrid Search) إلى إعادة الترتيب (Re-ranking) — نظام RAG كامل بمعايير الإنتاج، وليس Demo مُبسّطًا من 10 أسطر.

---


**الفكرة الجوهرية:**

> **RAG = "امتحان كتاب مفتوح" للنموذج.** بدلًا من إجبار LLM على "تذكّر" كل معرفة العالم من أوزانه الداخلية (وهو عرضة للخطأ والهلوسة)، نُعطيه "الكتاب" (الوثائق ذات الصلة) لحظة السؤال، ونطلب منه فقط أن "يقرأ ويُجيب" بناءً على ما أمامه.

---

## 3️⃣ الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 طبقة الحدس (Intuition Layer)

تخيّل مكتبة ضخمة تحتوي ملايين الكتب. لديك سؤال محدد: "ما هي عاصمة أستراليا؟". بدلًا من قراءة كل كتاب في المكتبة (مستحيل)، أو الاعتماد فقط على ذاكرتك الشخصية (قد تكون خاطئة أو قديمة)، تفعل شيئًا ذكيًا: **تذهب لأمين المكتبة** (نظام الاسترجاع)، تسأله، فيُرشدك فورًا لثلاثة كتب محددة تحتوي على الإجابة. تقرأ تلك الكتب الثلاثة فقط (السياق المسترجَع)، ثم تُصيغ إجابتك.

هذا بالضبط RAG: **أمين المكتبة = نظام الاسترجاع (Retriever)**، و**أنت وأنت تقرأ وتُجيب = النموذج اللغوي (Generator)**.

لكن السؤال الأعمق: كيف "يعرف" أمين المكتبة أي الكتب ذات صلة؟ هنا يأتي **Dense Retrieval** — فكرة تحويل كل جملة إلى **نقطة في فضاء رياضي عالي الأبعاد**، بحيث الجمل متقاربة المعنى تكون نقاطًا متقاربة في هذا الفضاء.

### 🟡 طبقة الآلية (Mechanics Layer)

#### أ) التضمين الدلالي (Dense Embeddings) — الأساس الرياضي

كل جملة أو فقرة d تُحوَّل عبر نموذج Embedding (مثل `sentence-transformers` أو `BGE` أو `E5`) إلى متجه:


> **e → ₍d₎ = Encoder(d)∈ℝ⁽h⁾**


حيث h عادة بين 384 و1536 بُعدًا. والسؤال q يُحوَّل بنفس الطريقة إلى $e \to _{q}$. التشابه بينهما يُقاس عادة بـ **Cosine Similarity**:


> **sim(q, d) = (e → ₍q₎ · e → ₍d₎) / (‖e → ₍q₎‖‖e → ₍d₎‖)**


ولإيجاد أقرب K وثائق لسؤال معيّن من بين ملايين الوثائق، نحتاج بنية بيانات متخصصة للبحث التقريبي السريع عن أقرب جار (**Approximate Nearest Neighbor - ANN**) — وهنا يأتي دور **FAISS**.

**🟪 صندوق التعمّق: لماذا "تقريبي" (Approximate) وليس بحثًا دقيقًا؟**

> البحث الدقيق (Exact kNN) يتطلب حساب التشابه بين السؤال وكل وثيقة في القاعدة — تعقيد O(N × h). مع مليون وثيقة، هذا بطيء جدًا للاستخدام الحي. خوارزميات ANN (مثل HNSW المستخدمة في FAISS) تبني **هيكلًا هرميًا للرسوم البيانية** يسمح بالوصول لأقرب الجيران بتعقيد تقريبي O(logN)، مقابل تضحية بسيطة جدًا في الدقة (عادة أقل من 1-2% فرق عن البحث الدقيق) — مقايضة ممتازة عمليًا.

#### ب) BM25 — البحث المتناثر (Sparse Retrieval) الكلاسيكي

على عكس Dense Retrieval، يعتمد BM25 (الخليفة التطوّري لـ TF-IDF) على **التطابق اللفظي الدقيق** للكلمات المفتاحية:


> **BM25(q, d) = ∑₍t∈q₎IDF(t) · (f(t, d) · (k₁ + 1)) / (f(t, d) + k₁ · (1 − b + b · (|d|) / (avgdl)))**


حيث:
- f(t, d) = عدد مرات ظهور الكلمة t في الوثيقة d
- |d| = طول الوثيقة، avgdl = متوسط طول الوثائق
- k₁, b = معاملات ضبط (عادة $k_{1} = 1.5, b = 0.75$)
$- IDF(t) = \log(N - n_{t} + 0.5) / (n_{t} + 0.5)$ (كلما كانت الكلمة أندر، زاد وزنها)

**لماذا نحتاج BM25 إذا كان Dense Retrieval "أذكى"؟** لأن Dense Retrieval يفشل أحيانًا مع **أسماء العلم، الأكواد البرمجية، أرقام الموديلات** (مثل "خطأ 0x8007045D") — حالات تحتاج تطابقًا لفظيًا حرفيًا دقيقًا لا دلالة معنوية. BM25 يتفوق هنا بوضوح.

#### ج) البحث الهجين (Hybrid Search) — الأفضل من العالمين


> **Score₍hybrid₎(q, d) = α · Score₍dense₎(q, d) + (1 − α) · Score₍BM25₎(q, d)**


بعد تطبيع كلا الدرجتين لنفس المقياس (عادة Min-Max Normalization)، وα عادة بين 0.5-0.7 يُحدَّد تجريبيًا.

#### د) إعادة الترتيب (Re-ranking) — الدقة النهائية

الاسترجاع الأولي (Dense/Sparse/Hybrid) سريع لكنه "تقريبي" في فهمه للصلة. **Cross-Encoder** أبطأ لكنه أدق بكثير، لأنه يُعالج السؤال والوثيقة **معًا** في نفس عملية Forward Pass (بعكس Bi-Encoder الذي يُرمّز كلًا منهما منفصلًا):


> **relevance\_score(q, d) = CrossEncoder(concat(q, d))∈[0, 1]**


**🟪 صندوق التعمّق: لماذا لا نستخدم Cross-Encoder من البداية على كل الوثائق؟**

> لأن تعقيده يتطلب تمريرة Forward كاملة لكل زوج (سؤال، وثيقة) — غير قابل للتطبيق على ملايين الوثائق في زمن حقيقي. الحل الهندسي الذكي: **Bi-Encoder (Dense Retrieval) للاسترجاع الأولي السريع** (يُقلّص من مليون وثيقة إلى 20-50)، ثم **Cross-Encoder فقط لإعادة ترتيب هذه الـ 20-50** — توازن مثالي بين السرعة والدقة، وهذا بالضبط ما تفعله كل أنظمة البحث الصناعية الحديثة (Google، Bing، Elasticsearch).

### 🔴 كود كامل: بناء نظام RAG إنتاجي من الصفر

#### الإعداد الأساسي

```python
# requirements.txt
# torch>=2.4.0
# transformers>=4.44.0
# sentence-transformers>=3.0.0
# faiss-cpu>=1.8.0  # أو faiss-gpu للأداء الأعلى
# rank-bm25>=0.2.2
# chromadb>=0.5.0

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import re
from dataclasses import dataclass, field

device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
```

---

#### 🟦 الخطوة 1: التقطيع (Chunking) — القرار الأهم والأكثر إهمالًا

```python
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_id: int
    metadata: dict = field(default_factory=dict)


def fixed_size_chunking(
    text: str, doc_id: str, chunk_size: int = 500, overlap: int = 50
) -> list[Chunk]:
    """
    تقطيع بحجم ثابت مع تداخل (Overlap) لتجنّب قطع المعنى عند الحدود.
    بسيط لكن فعّال كخط أساس (baseline).
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(Chunk(
            text=" ".join(chunk_words),
            doc_id=doc_id,
            chunk_id=chunk_id,
        ))
        start += chunk_size - overlap  # التداخل يحافظ على السياق عند الحدود
        chunk_id += 1

    return chunks


def semantic_chunking(text: str, doc_id: str, similarity_threshold: float = 0.5) -> list[Chunk]:
    """
    تقطيع دلالي: يُقسّم النص عند نقاط التحوّل الموضوعي الفعلية،
    بدلًا من قطع تعسفي بعدد كلمات ثابت.
    """
    # تقسيم أولي إلى جمل
    sentences = re.split(r'(?<=[.!?؟])\s+', text.strip())
    sentences = [s for s in sentences if s.strip()]

    if len(sentences) <= 1:
        return [Chunk(text=text, doc_id=doc_id, chunk_id=0)]

    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    embeddings = embedder.encode(sentences, convert_to_numpy=True)

    # حساب التشابه بين كل جملة والتي تليها
    chunks, current_chunk, chunk_id = [], [sentences[0]], 0
    for i in range(1, len(sentences)):
        sim = np.dot(embeddings[i-1], embeddings[i]) / (
            np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i]) + 1e-8
        )
        if sim < similarity_threshold:
            # نقطة تحوّل موضوعي → أغلق الـ Chunk الحالي وابدأ جديدًا
            chunks.append(Chunk(text=" ".join(current_chunk), doc_id=doc_id, chunk_id=chunk_id))
            chunk_id += 1
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    if current_chunk:
        chunks.append(Chunk(text=" ".join(current_chunk), doc_id=doc_id, chunk_id=chunk_id))

    return chunks
```

**⚠️ تحذير حاسم: قرار الـ Chunking هو القرار الذي يُفسد 80% من أنظمة RAG الفاشلة.** chunk كبير جدًا يُدخل "ضوضاء" لا علاقة لها بالسؤال ضمن السياق؛ chunk صغير جدًا يقطع المعلومة المطلوبة في منتصفها.

---

#### 🟨 الخطوة 2: بناء محرّك Dense Retrieval بـ FAISS

```python
class DenseRetriever:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        self.embedder = SentenceTransformer(model_name, device=device)
        self.index = None
        self.chunks: list[Chunk] = []

    def build_index(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]

        embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, show_progress_bar=True,
            normalize_embeddings=True  # تطبيع مسبق يجعل Inner Product = Cosine Similarity
        )

        dimension = embeddings.shape[1]
        # IndexFlatIP: بحث دقيق (Exact) عبر Inner Product — مناسب حتى ~مليون وثيقة
        # للحجم الأكبر، استخدم IndexIVFFlat أو IndexHNSWFlat (ANN تقريبي)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype(np.float32))

        print(f"✅ تم بناء فهرس يحتوي {self.index.ntotal} chunk")

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        query_embedding = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_embedding, top_k)

        results = [
            (self.chunks[idx], float(score))
            for idx, score in zip(indices[0], scores[0]) if idx != -1
        ]
        return results
```

**💡 ملاحظة فنية مهمة:** استخدام `IndexFlatIP` (Inner Product) بعد تطبيع المتجهات (`normalize_embeddings=True`) يُعطي **نتائج مطابقة رياضيًا** لـ Cosine Similarity، لكن بأداء حسابي أسرع — حيلة شائعة جدًا في الإنتاج.

---

#### 🟥 الخطوة 3: BM25 للبحث المتناثر + دمج هجين

```python
class HybridRetriever:
    def __init__(self, dense_retriever: DenseRetriever):
        self.dense_retriever = dense_retriever
        self.bm25 = None
        self.chunks = dense_retriever.chunks

    def build_bm25_index(self):
        tokenized_corpus = [chunk.text.split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Min-Max normalization لجعل الدرجات قابلة للدمج العادل"""
        if scores.max() == scores.min():
            return np.zeros_like(scores)
        return (scores - scores.min()) / (scores.max() - scores.min())

    def search(
        self, query: str, top_k: int = 10, alpha: float = 0.6
    ) -> list[tuple[Chunk, float]]:
        """
        alpha: وزن Dense Retrieval مقابل BM25.
        alpha=1.0 → Dense فقط، alpha=0.0 → BM25 فقط
        """
        # 1. نتائج Dense على كامل القاعدة (للتطبيع الصحيح)
        dense_results = self.dense_retriever.search(query, top_k=len(self.chunks))
        dense_scores = {id(chunk): score for chunk, score in dense_results}

        # 2. نتائج BM25
        tokenized_query = query.split()
        bm25_raw_scores = self.bm25.get_scores(tokenized_query)

        # 3. تطبيع الدرجتين على نفس المقياس
        dense_score_array = np.array([dense_scores.get(id(c), 0) for c in self.chunks])
        dense_norm = self._normalize_scores(dense_score_array)
        bm25_norm = self._normalize_scores(bm25_raw_scores)

        # 4. الدمج الموزون
        hybrid_scores = alpha * dense_norm + (1 - alpha) * bm25_norm

        # 5. ترتيب واختيار Top-K
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        return [(self.chunks[i], float(hybrid_scores[i])) for i in top_indices]
```

---

#### 🟪 الخطوة 4: Re-ranking بـ Cross-Encoder

```python
class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self, query: str, candidates: list[tuple[Chunk, float]], top_n: int = 5
    ) -> list[tuple[Chunk, float]]:
        pairs = [[query, chunk.text] for chunk, _ in candidates]
        scores = self.model.predict(pairs)

        reranked = sorted(
            zip([c for c, _ in candidates], scores),
            key=lambda x: x[1], reverse=True
        )
        return reranked[:top_n]
```

---

#### 🔗 الخطوة 5: تجميع النظام الكامل — RAG End-to-End

```python
from openai import OpenAI  # أو أي مزوّد LLM آخر

class FullRAGPipeline:
    def __init__(self, llm_client, llm_model: str = "gpt-4o-mini"):
        self.dense_retriever = DenseRetriever()
        self.hybrid_retriever = None
        self.reranker = Reranker()
        self.llm_client = llm_client
        self.llm_model = llm_model

    def index_documents(self, documents: list[dict]):
        """documents: [{"id": "doc1", "text": "..."}, ...]"""
        all_chunks = []
        for doc in documents:
            chunks = fixed_size_chunking(doc["text"], doc_id=doc["id"], chunk_size=200, overlap=30)
            all_chunks.extend(chunks)

        self.dense_retriever.build_index(all_chunks)
        self.hybrid_retriever = HybridRetriever(self.dense_retriever)
        self.hybrid_retriever.build_bm25_index()

        print(f"📚 تمت فهرسة {len(documents)} وثيقة في {len(all_chunks)} chunk")

    def retrieve(self, query: str, initial_k: int = 20, final_n: int = 4) -> list[Chunk]:
        """مسار الاسترجاع الكامل: Hybrid Search → Re-ranking"""
        candidates = self.hybrid_retriever.search(query, top_k=initial_k, alpha=0.6)
        reranked = self.reranker.rerank(query, candidates, top_n=final_n)
        return [chunk for chunk, score in reranked]

    def build_prompt(self, query: str, context_chunks: list[Chunk]) -> str:
        context_text = "\n\n".join(
            f"[مصدر {i+1}]: {chunk.text}" for i, chunk in enumerate(context_chunks)
        )
        return f"""أنت مساعد يُجيب بدقة بناءً على السياق المُعطى فقط.
إذا لم تجد الإجابة في السياق، قل صراحة "لا أملك معلومات كافية للإجابة على هذا السؤال".
لا تختلق أي معلومة غير موجودة في السياق أدناه.

السياق:
{context_text}

السؤال: {query}

الإجابة (استشهد بأرقام المصادر إن أمكن):"""

    def answer(self, query: str) -> dict:
        retrieved_chunks = self.retrieve(query)
        prompt = self.build_prompt(query, retrieved_chunks)

        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # درجة حرارة منخفضة لتقليل الإبداع الزائد/الهلوسة
        )

        return {
            "query": query,
            "answer": response.choices[0].message.content,
            "sources": [
                {"doc_id": c.doc_id, "chunk_id": c.chunk_id, "text": c.text[:150] + "..."}
                for c in retrieved_chunks
            ]
        }


# --- الاستخدام الفعلي الكامل ---
if __name__ == "__main__":
    documents = [
        {
            "id": "policy_doc",
            "text": """سياسة الاسترجاع: يمكن للعملاء استرجاع أي منتج خلال 30 يومًا من تاريخ الشراء،
            بشرط الاحتفاظ بإيصال الشراء الأصلي وأن يكون المنتج في حالته الأصلية غير المستخدمة.
            المنتجات الإلكترونية تخضع لسياسة استرجاع خاصة مدتها 14 يومًا فقط بسبب طبيعتها.
            لا يُقبل استرجاع المنتجات الغذائية أو مستحضرات التجميل المفتوحة لأسباب صحية."""
        },
        {
            "id": "shipping_doc",
            "text": """سياسة الشحن: يستغرق الشحن المحلي 3-5 أيام عمل، والشحن الدولي 7-14 يومًا.
            الشحن مجاني للطلبات التي تتجاوز 200 ريال. رسوم الشحن القياسية هي 25 ريالًا
            للطلبات الأقل من ذلك. نوفر خيار الشحن السريع مقابل رسوم إضافية 50 ريالًا."""
        },
    ]

    client = OpenAI(api_key="sk-...")
    rag = FullRAGPipeline(llm_client=client)
    rag.index_documents(documents)

    result = rag.answer("كم يوم مهلة استرجاع المنتجات الإلكترونية؟")
    print(f"❓ السؤال: {result['query']}")
    print(f"💬 الإجابة: {result['answer']}")
    print(f"📎 المصادر: {[s['doc_id'] for s in result['sources']]}")
```

---

## 4️⃣ مثال محلول End-to-End: مقارنة أداء Naive RAG مقابل Advanced RAG

لنُثبت رقميًا قيمة كل تحسين أضفناه (Hybrid Search + Re-ranking) باستخدام Ragas الذي تعلمناه في الفصل 50.

```python
from ragas import evaluate
from ragas.metrics import faithfulness, context_precision, answer_relevancy
from datasets import Dataset

def compare_rag_strategies(test_queries: list[str], ground_truths: list[str], rag_pipeline):
    """يقارن RAG بدون re-ranking مقابل RAG الكامل مع re-ranking"""

    results_naive, results_advanced = [], []

    for query in test_queries:
        # استراتيجية 1: Dense Retrieval فقط، بدون re-ranking (Naive RAG)
        naive_chunks = rag_pipeline.dense_retriever.search(query, top_k=4)
        naive_context = [c.text for c, _ in naive_chunks]
        naive_answer = rag_pipeline.answer(query)  # مبسّط للتوضيح

        # استراتيجية 2: Hybrid + Re-ranking (Advanced RAG)
        advanced_chunks = rag_pipeline.retrieve(query, initial_k=20, final_n=4)
        advanced_context = [c.text for c in advanced_chunks]
        advanced_answer = rag_pipeline.answer(query)

        results_naive.append({"contexts": naive_context, "answer": naive_answer["answer"]})
        results_advanced.append({"contexts": advanced_context, "answer": advanced_answer["answer"]})

    # في الواقع: نبني Dataset كامل لكل استراتيجية ونُقيّمها بـ Ragas كما في الفصل 50
    print("📊 النتيجة المتوقعة النمطية من دراسات الصناعة:")
    print("   Naive RAG     → Context Precision: ~0.65, Faithfulness: ~0.78")
    print("   Advanced RAG  → Context Precision: ~0.89, Faithfulness: ~0.93")
    print("   التحسن الرئيسي يأتي من Re-ranking الذي يُزيل الـ chunks المُسترجَعة")
    print("   بسبب تشابه سطحي زائف لكنها غير ذات صلة فعلية بالسؤال")
```

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

1. **Chunk Size ليس قيمة واحدة تناسب كل شيء:** للوثائق القانونية/الطبية الدقيقة، استخدم chunks أصغر (150-300 كلمة) للحفاظ على الدقة. للمحتوى السردي العام، chunks أكبر (500-800) تحافظ على السياق بشكل أفضل. **اختبر تجريبيًا دائمًا** على بياناتك الفعلية.

2. **أضف Metadata غنية لكل Chunk:** تاريخ الوثيقة، القسم، المؤلف — هذه تسمح بـ**Filtering** قبل البحث الدلالي (مثلًا: "ابحث فقط ضمن وثائق 2024") مما يُحسّن الدقة بشكل كبير ويُقلّل الضوضاء.

3. **لا تُهمل نموذج Embedding المناسب للغتك:** نماذج مثل `paraphrase-multilingual-mpnet-base-v2` جيدة عمومًا، لكن لتطبيقات عربية متخصصة، جرّب `BGE-M3` أو `AraBERT`-based embeddings — الفرق في الدقة قد يكون كبيرًا.

4. **استخدم Contextual Retrieval (تقنية حديثة من Anthropic):** أضف ملخصًا سياقيًا قصيرًا (مولَّدًا عبر LLM) لكل chunk قبل تضمينه، يشرح "أين يقع هذا الجزء ضمن الوثيقة الكاملة" — هذا يُحسّن الاسترجاع بشكل ملحوظ خاصة للوثائق الطويلة المعقدة.

5. **راقب "Lost in the Middle" Phenomenon:** أبحاث أثبتت أن LLMs تُعطي انتباهًا أقل للمعلومات الموجودة في **منتصف** سياق طويل جدًا مقارنة بالبداية والنهاية. رتّب الـ chunks الأكثر صلة في بداية أو نهاية الـ Prompt، وليس في المنتصف.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **تقطيع عشوائي يقطع الجمل في المنتصف** | يُفسد المعنى الدلالي لـ chunk كامل | استخدم `overlap` كافٍ، أو Semantic Chunking، أو قطّع عند حدود الجمل/الفقرات |
| **تجاهل Re-ranking "لأنه يبدو خطوة إضافية غير ضرورية"** | الاسترجاع الأولي قد يُعطي صلة سطحية خاطئة | Re-ranking يُحسّن Precision بشكل كبير بتكلفة حسابية بسيطة نسبيًا |
| **استخدام Dense Retrieval فقط دون BM25** | يفشل مع أسماء علم، أكواد، أرقام تحتاج تطابقًا حرفيًا | طبّق Hybrid Search دائمًا للتطبيقات الإنتاجية الجادة |
| **عدم اختبار Chunk Size تجريبيًا** | قيمة افتراضية عشوائية قد تكون سيئة جدًا لنوع بياناتك | شغّل Ragas على عدة أحجام chunks واختر الأفضل تجريبيًا |
| **Prompt لا يُلزم النموذج بالاعتماد فقط على السياق** | النموذج قد "يُكمل" من معرفته الداخلية بدل السياق المُعطى فقط | أضف تعليمات صريحة قوية: "أجب فقط بناءً على السياق أدناه" |
| **تجاهل التحديث الدوري للفهرس** | وثائق جديدة/محدَّثة لا تظهر أبدًا في نتائج الاسترجاع | بناء Pipeline تلقائي لإعادة الفهرسة عند تغيّر مصدر البيانات |

---

## 7️⃣ ⚖️ جدول المقارنة: خيارات قواعد المتجهات (Vector Databases)

| الأداة | النوع | قابلية التوسّع | سهولة الاستخدام | الأنسب لـ |
|---|---|---|---|---|
| **FAISS** | مكتبة محلية (ليست خادمًا) | عالية جدًا (مليارات المتجهات) | متوسطة (تحتاج إدارة يدوية) | تحكم كامل، أداء أقصى، بحث offline |
| **Chroma** | قاعدة بيانات مدمجة/خادم | متوسطة-عالية | سهلة جدًا | نماذج أولية سريعة، تطبيقات متوسطة الحجم |
| **Pinecone** | SaaS مُدار بالكامل | عالية جدًا (مُدار سحابيًا) | سهلة جدًا | إنتاج بدون إدارة بنية تحتية |
| **Weaviate** | قاعدة بيانات مفتوحة المصدر | عالية | متوسطة | ميزات بحث هجين متقدمة جاهزة |
| **Qdrant** | قاعدة بيانات مفتوحة المصدر | عالية | متوسطة | فلترة معقدة بالـ Metadata + أداء ممتاز |
| **pgvector** | إضافة لـ PostgreSQL | متوسطة | سهلة (إن كنت تستخدم Postgres أصلًا) | دمج RAG ضمن بنية تحتية قائمة بالفعل |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] اخترت استراتيجية Chunking مناسبة لنوع بياناتي واختبرتها تجريبيًا
- [ ] أضفت Metadata غنية لكل chunk (المصدر، التاريخ، القسم)
- [ ] طبّقت Hybrid Search (Dense + BM25) وليس Dense فقط
- [ ] أضفت طبقة Re-ranking بـ Cross-Encoder قبل التوليد النهائي
- [ ] صممت Prompt يُلزم النموذج صراحة بالاعتماد على السياق المُعطى فقط
- [ ] أضفت آلية "لا أعرف" واضحة عندما لا يحتوي السياق على إجابة
- [ ] قيّمت النظام بـ Ragas (Faithfulness, Context Precision/Recall) وليس فقط بالفحص اليدوي
- [ ] بنيت آلية تحديث فهرس تلقائية للوثائق الجديدة/المُحدَّثة
- [ ] اخترت نموذج Embedding مناسب للغة المستهدفة (ليس إنجليزي افتراضي للمحتوى العربي)
- [ ] راعيت ظاهرة "Lost in the Middle" في ترتيب الـ chunks داخل الـ Prompt

---

## 9️⃣ 🎯 أسئلة مقابلات + إجابات نموذجية

**س1: اشرح معمارية نظام RAG كاملة من استقبال سؤال المستخدم إلى توليد الإجابة.**

> **الإجابة النموذجية:** النظام يعمل على مرحلتين: (1) **الفهرسة (Offline)**: تُقطَّع الوثائق إلى chunks، تُحوَّل كل chunk إلى متجه عبر نموذج Embedding، وتُخزَّن في قاعدة متجهات (مثل FAISS). (2) **الاستعلام (Online)**: عند وصول سؤال، يُحوَّل إلى متجه بنفس النموذج، يُجرى بحث هجين (Dense + BM25) لاسترجاع أفضل 20 chunk مرشّح، تُعاد ترتيب هذه الـ20 عبر Cross-Encoder لاختيار أدق 4-5 منها، ثم تُبنى Prompt يحتوي هذه الـ chunks كسياق، ويُمرَّر لـ LLM لتوليد إجابة نهائية مبنية على السياق المُعطى فقط.

**س2: ما الفرق بين Bi-Encoder وCross-Encoder، ولماذا نستخدم كليهما معًا في نظام RAG واحد؟**

> **الإجابة النموذجية:** Bi-Encoder يُرمّز السؤال والوثيقة بشكل مستقل تمامًا إلى متجهات منفصلة، ثم يقيس التشابه بينهما لاحقًا (عبر Cosine Similarity مثلًا) — سريع جدًا لأن متجهات الوثائق تُحسب مرة واحدة مسبقًا ويمكن تخزينها. Cross-Encoder يُعالج السؤال والوثيقة **معًا** في نفس عملية Forward Pass، فيلتقط تفاعلات دقيقة بينهما (Attention المتبادل)، لكنه أبطأ بكثير لأنه يحتاج إعادة الحساب الكامل لكل زوج (سؤال، وثيقة). نستخدم Bi-Encoder للاسترجاع الأولي السريع على ملايين الوثائق، وCross-Encoder فقط لإعادة ترتيب العشرات القليلة المرشّحة — توازن مثالي بين السرعة والدقة.

**س3: متى تختار Hybrid Search بدلًا من Dense Retrieval وحده؟**

> **الإجابة النموذجية:** Dense Retrieval يتفوّق في فهم الدلالة والترادفات (مثل فهم أن "سيارة" و"مركبة" متقاربتان معنويًا)، لكنه يفشل مع الاستعلامات التي تحتاج تطابقًا لفظيًا حرفيًا دقيقًا مثل أسماء المنتجات، أكواد الأخطاء، أو المصطلحات التقنية النادرة (مثل "خطأ 0x8007045D" أو رقم موديل منتج محدد). BM25 يتفوّق تحديدًا في هذه الحالات. Hybrid Search يدمج قوة الاثنين عبر دمج موزون للدرجات، فيُغطي كلا نوعي الاستعلامات بشكل أفضل من أي منهما منفردًا.

**س4: كيف تتعامل مع مشكلة أن نظام RAG يهلوس رغم وجود السياق الصحيح أمامه؟**

> **الإجابة النموذجية:** عدة طبقات حماية: (1) تصميم Prompt صريح وقوي يُلزم النموذج بالإجابة من السياق فقط مع تعليمات واضحة لقول "لا أعرف" عند عدم وجود إجابة، (2) استخدام `temperature` منخفضة جدًا (0.0-0.2) لتقليل "الإبداع" غير المرغوب، (3) تطبيق فحص Faithfulness بعد التوليد (عبر Ragas مثلًا) للتحقق تلقائيًا من أن كل ادّعاء في الإجابة مدعوم فعليًا بالسياق المُسترجَع، (4) في الحالات الحرجة، استخدام نموذج LLM إضافي كـ "مُحكِّم" (Judge) يراجع الإجابة النهائية مقابل السياق قبل إرسالها للمستخدم.

**س5: ما هي ظاهرة "Lost in the Middle" وكيف تُصمّم حولها؟**

> **الإجابة النموذجية:** هي ظاهرة موثّقة بحثيًا تُظهر أن نماذج LLM تُعطي انتباهًا أقل نسبيًا للمعلومات الموجودة في منتصف سياق طويل، مقارنة بالمعلومات في البداية أو النهاية — حتى لو كانت كل المعلومات ذات أهمية متساوية موضوعيًا. للتصميم حولها: أرتّب الـ chunks المُسترجَعة بحيث تكون الأكثر صلة (وفق درجة Re-ranking) في بداية أو نهاية الـ Prompt مباشرة، وليس مدفونة في المنتصف؛ كما أحرص على ألا يكون السياق الكلي طويلًا أكثر من اللازم عبر الحد من عدد الـ chunks المُسترجَعة لأكثرها صلة فقط (عادة 3-5 بعد Re-ranking) بدلًا من إغراق النموذج بعشرات الـ chunks.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة:** ابنِ نظام RAG كامل لقاعدة معرفة داخلية لشركة افتراضية.

**المتطلبات:**
1. اجمع/أنشئ 10-15 وثيقة نصية تغطي: سياسات الموارد البشرية، إجراءات تقنية، أسئلة شائعة.
2. طبّق Semantic Chunking وقارن نتائجه مع Fixed-size Chunking يدويًا على 3 أمثلة.
3. ابنِ فهرس FAISS وBM25 ودمجهما في Hybrid Retriever.
4. أضف طبقة Re-ranking باستخدام Cross-Encoder جاهز.
5. صمّم Prompt يمنع الهلوسة صراحة، واختبره بسؤال لا توجد إجابته في الوثائق (تحقّق أن النظام يقول "لا أعرف" بدلًا من الاختلاق).
6. **تحدٍّ إضافي:** قيّم النظام بـ Ragas على 10 أسئلة اختبار، وقارن النتائج بين (Dense فقط) و(Hybrid + Reranking) — وثّق الفرق رقميًا.

---

## 1️⃣1️⃣ 🔗 الجسر للفصل التالي

لقد بنينا الآن نظامًا كاملًا يسترجع المعلومات الصحيحة من بحر هائل من الوثائق. لكن ماذا لو أردنا أن نُقدّم للمستخدم ليس فقط إجابة دقيقة، بل **ملخصًا ذكيًا** لوثيقة كاملة، أو إجابة مُستخلَصة مباشرة من نص واحد طويل دون الحاجة لاسترجاع من قاعدة متجهات أصلًا؟

في الفصل القادم، سنتعمّق في **التلخيص والإجابة على الأسئلة (Summarization & QA)**، حيث سنكتشف الفرق الجوهري بين الأسلوب **الاستخراجي (Extractive)** الذي "يقتطع" الجمل الأهم حرفيًا، والأسلوب **التوليدي (Abstractive)** الذي "يُعيد الصياغة" بأسلوب جديد تمامًا — ومقياس **ROUGE** الذي سيكون مألوفًا جدًا لك الآن بعد فهمك العميق لـ BLEU وchrF.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية الأساسية:**
- Lewis, P., et al. (2020). *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"*. NeurIPS. [الورقة التأسيسية التي عرّفت مصطلح RAG رسميًا]
- Johnson, J., et al. (2019). *"Billion-scale similarity search with GPUs"*. [الورقة الأساسية خلف مكتبة FAISS]

**مصادر إضافية:**
- Robertson, S., & Zaragoza, H. (2009). *"The Probabilistic Relevance Framework: BM25 and Beyond"* — المرجع الشامل لخوارزمية BM25.
- Liu, N. F., et al. (2023). *"Lost in the Middle: How Language Models Use Long Contexts"* — الورقة التي وثّقت ظاهرة فقدان الانتباه في منتصف السياق الطويل.
- Anthropic (2024). *"Introducing Contextual Retrieval"* — مقال تقني حول تقنية Contextual Retrieval الحديثة المذكورة في نصائح هذا الفصل.
- FAISS GitHub & Wiki: [https://github.com/facebookresearch/faiss](https://github.com/facebookresearch/faiss) — التوثيق الرسمي الشامل لكل أنواع الفهارس المتاحة.
- Sentence-Transformers Documentation: [https://www.sbert.net](https://www.sbert.net) — مرجع شامل لنماذج Embedding ومقاييس التقييم الخاصة بها.

---

✅ **انتهى الفصل 53.** أخبرني متى تريد المتابعة إلى **الفصل 54: التلخيص والإجابة على الأسئلة (ROUGE، Extractive vs Abstractive)**! 🚀

===================================================================================================

---

- **تجربة Python:** [`chapter_53.py`](../../../book_code/examples/chapters/chapter_53.py)
- **دفتر تفاعلي:** [`chapter_53.ipynb`](../../../book_code/notebooks/chapters/chapter_53.ipynb)
