# <span class="chapter-number">48 / 69</span> الفصل 48: تقييم أنظمة RAG (RAG Evaluation) {#chapter-48 .chapter-title}

![خريطة الفصل 48: الفصل 48: تقييم أنظمة RAG (RAG Evaluation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-48.svg){.mind-map}

![مخطط مفاهيم الفصل 48: الفصل 48: تقييم أنظمة RAG (RAG Evaluation)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-48.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل أنك بنيت نظام RAG (Retrieval-Augmented Generation) لشركتك: قاعدة معرفة ضخمة من وثائق الدعم الفني، مسترجِع (Retriever) يبحث فيها بالتضمينات الدلالية، ونموذج لغوي يولّد إجابة بناءً على ما يُسترجَع. أطلقته، وبعد أسبوع يصلك تقرير: "النظام يهلوس في 15% من الحالات". ممتاز. والآن، السؤال الذي يجب أن يُبقيك مستيقظًا الليلة: **هل الخلل في المسترجِع أم في المولّد؟**

هل المشكلة أن قاعدة المعرفة لا تحتوي أصلًا على المعلومة الصحيحة (فشل تغطية)؟ أم أن المعلومة موجودة لكن المسترجِع لم يجدها (فشل بحث)؟ أم أن المسترجِع وجدها بنجاح، لكن النموذج التوليدي تجاهلها واخترع إجابة من "ذاكرته" الپارامترية (فشل إخلاص)؟ أم أن الإجابة مخلصة تمامًا للسياق، لكنها ببساطة لا تجيب على السؤال الذي طرحه المستخدم (انحراف عن الموضوع)؟

هذه أربعة أعطال مختلفة تمامًا، تتطلب أربعة حلول مختلفة تمامًا: توسيع قاعدة المعرفة، تحسين نموذج التضمين، ضبط الـ Prompt ليكون أكثر التزامًا بالسياق، أو إعادة صياغة التعليمات. ومع ذلك، فإن كل المقاييس التي تعلّمناها حتى الآن — BLEU وROUGE (الفصل 45)، المعايير الكبرى (الفصل 46)، حتى LLM-as-a-Judge الكلاسيكي (الفصل 47) — تقيس **الإجابة النهائية ككتلة واحدة**. تُخبرك "الإجابة سيئة" لكنها صامتة تمامًا عن *أين* ولماذا.

هذا بالضبط ما يحله إطار **RAGAS** (Retrieval-Augmented Generation Assessment): بدلًا من تقييم RAG كصندوق أسود واحد، يفكك الحلقة إلى مكوّنيها القابلين للفشل المستقل — **الاسترجاع (Retrieval)** و**التوليد (Generation)** — ويقيس كل مكوّن بمقاييسه الخاصة. وهذا سؤال مقابلة كلاسيكي بات لا غنى عنه لأي مهندس LLM في 2024-2025: *"لديك نظام RAG يهلوس أحيانًا، كيف تُشخّص السبب الجذري بشكل منهجي؟"* — من يجيب "أجرّب أشياء مختلفة" يخسر المقابلة. من يجيب "أحسب Context Precision وContext Recall وFaithfulness وAnswer Relevancy بشكل منفصل، ثم أقرأ مصفوفة النتائج" يكسبها.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

لنبدأ بسؤال بسيط: إذا سألتَ صديقًا سؤالًا، وذهب للبحث عنه في مكتبة، ماذا يمكن أن يحدث خطأً؟

1. **أحضر كتبًا لا علاقة لها بسؤالك** (مثل أن يحضر كتابًا عن الطبخ حين سألته عن تاريخ الفيزياء) → هذا فشل في **الدقة (Precision)**: ما أحضره "متسخ" وغير ذي صلة.
2. **أحضر كتابًا واحدًا ذا صلة، لكنه نسي كتابًا آخر ضروريًا** يحتوي نصف الإجابة → هذا فشل في **الاستذكار (Recall)**: ما أحضره غير كافٍ.
3. **أحضر الكتب الصحيحة تمامًا**، لكنه عندما أجابك، تجاهلها واخترع إجابة من ذاكرته الشخصية غير الدقيقة → هذا فشل في **الإخلاص (Faithfulness)**: المصدر صحيح، لكن الإجابة غير مبنية عليه.
4. **أحضر الكتب الصحيحة وقرأها بأمانة**، لكن إجابته لم تُجب فعليًا على سؤالك المحدد، بل تحدثت عن موضوع مجاور → هذا فشل في **الصلة بالسؤال (Relevancy)**: الإجابة "صادقة" لكنها لا تخدم السؤال.

هذه الأعطال الأربعة مستقلة تمامًا عن بعضها البعض — يمكن أن يحدث أي منها دون الآخر. RAGAS يبني مقياسًا رقميًا منفصلًا لكل واحد منها، تمامًا كما قد يقيّم أستاذٌ ورقة بحثية بأربع درجات منفصلة: جودة المراجع، شمولية المراجع، أمانة الاقتباس، ووضوح الإجابة عن سؤال البحث.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### Context Precision: هل القطع المسترجَعة "نظيفة"؟

لكل قطعة مسترجَعة في المرتبة k، نسأل حكمًا (LLM): "هل هذه القطعة ضرورية للإجابة على هذا السؤال، بالنظر إلى الإجابة المرجعية الصحيحة؟" نحصل على مؤشر ثنائي $v_{k}\in{0, 1}$. لكن لا نكتفي بمتوسط بسيط — لأن **الترتيب يهم**: قطعة ذات صلة في المرتبة الأولى أكثر قيمة من نفس القطعة في المرتبة الخامسة (لو كان المسترجِع يُرتّب حسب الصلة بشكل صحيح). لذلك نستخدم صيغة شبيهة بـ Average Precision المستخدمة في استرجاع المعلومات:


> **Context Precision@K = (∑ₖ₌₁⁽K⁾(Precision@k × vₖ)) / (عدد القطع ذات الصلة في أعلى K)**


حيث Precision@k = (عدد القطع ذات الصلة حتى الرتبة k) / (k).

**مثال عددي سريع**: استُرجعت 3 قطع، والحكم عليها هو [1, 0, 1] (الأولى والثالثة ذات صلة، الثانية لا).
- عند k = 1: Precision@1 = 1/1 = 1.0، و v₁ = 1 → المساهمة = 1.0
- عند k = 2: Precision@2 = 1/2 = 0.5، لكن v₂ = 0 → المساهمة = 0
- عند k = 3: Precision@3 = 2/3 ≈ 0.667، و v₃ = 1 → المساهمة $\approx 0.667$

المجموع = 1.667، مقسومًا على عدد القطع ذات الصلة (2) = **0.83**. لاحظ أن القطعة غير ذات الصلة في المنتصف "عاقبت" النتيجة أكثر مما لو كانت في آخر الترتيب — وهذا هو بالضبط السلوك المطلوب لأن مسترجِعًا جيدًا يجب أن يضع الأفضل أولًا.

#### Context Recall: هل استُرجع كل ما يلزم؟

نأخذ الإجابة المرجعية (ground truth) — التي قد تكون مكتوبة يدويًا أو مُستخرجة من قاعدة بيانات أسئلة وأجوبة — ونفكّكها إلى **ادعاءات ذرية** (Atomic Claims): كل جملة فرعية تحمل معلومة واحدة قابلة للتحقق بمفردها. ثم لكل ادعاء، نسأل: "هل يمكن استنتاج هذا الادعاء من القطع المسترجَعة مجتمعة؟"


> **Context Recall = (|{ادعاءات مدعومة بالسياق المسترجَع}|) / (|{إجمالي ادعاءات الإجابة المرجعية}|)**


إن كانت الإجابة المرجعية تحتوي 4 حقائق، واستطاع المسترجِع "تغطية" 3 منها فقط عبر القطع التي أحضرها، فـ Context Recall = 0.75 — بصرف النظر عما إذا كانت تلك القطع نظيفة أو ملوّثة بمعلومات زائدة (ذلك شأن Precision).

#### Faithfulness: هل الإجابة المولَّدة مخلصة للسياق؟

نفس آلية التفكيك إلى ادعاءات، لكن هذه المرة نُفكّك **إجابة النموذج** (وليس الإجابة المرجعية)، ونتحقق من كل ادعاء مقابل السياق **المسترجَع فعليًا** (وليس مقابل الحقيقة المطلقة):


> **Faithfulness = (|{ادعاءات الإجابة المدعومة بالسياق}|) / (|{إجمالي ادعاءات الإجابة}|)**


🔴 **نقطة دقيقة يجب عدم تفويتها**: Faithfulness مرتفع **لا يعني** أن الإجابة صحيحة واقعيًا! إنه يقيس فقط الاتساق الداخلي بين ما قاله النموذج وما ورد في السياق. لو كانت قاعدة المعرفة نفسها تحتوي معلومة قديمة أو خاطئة (مثلًا: وثيقة داخلية لم تُحدَّث منذ عامين تذكر سعرًا قديمًا)، فسيحصل النموذج على Faithfulness = 1.0 بينما إجابته خاطئة واقعيًا تمامًا. هذا هو الفرق الجوهري بين **Faithfulness** (الاتساق مع المصدر) و**Factual Correctness** (الاتساق مع الحقيقة) — الأول من مسؤولية RAG evaluation، والثاني مرتبط بجودة قاعدة المعرفة نفسها (موضوع يخص إدارة البيانات أكثر من تقييم النموذج).

#### Answer Relevancy: هل الإجابة ذات صلة بالسؤال؟

هنا تأتي حيلة ذكية جدًا ومعكوسة الاتجاه: بدلًا من مقارنة الإجابة بالسؤال مباشرة (وهو أمر صعب لأن الإجابة والسؤال لهما "شكل" مختلف لغويًا)، نطلب من LLM أن **يُعيد توليد أسئلة اصطناعية** انطلاقًا من الإجابة فقط — "ما الأسئلة التي يمكن أن تكون هذه إجابة مباشرة عليها؟" — ثم نقيس التشابه التضميني (Cosine Similarity) بين السؤال الأصلي وهذه الأسئلة المُستنبَطة عكسيًا:


> **Answer Relevancy = (1) / (N)∑ᵢ₌₁⁽N⁾cos(E(q), E(qᵢ⁽′⁾))**


حيث q هو السؤال الأصلي، و $q_{i}^{′}$ هي الأسئلة الاصطناعية الـ N المولَّدة من الإجابة، و E( · ) دالة التضمين. الحدس: لو أجابت إجابتك فعليًا على السؤال الأصلي، فإن الأسئلة التي "تستنتجها" من تلك الإجابة ستكون قريبة جدًا من السؤال الأصلي. أما لو انحرفت الإجابة عن الموضوع، فستولّد أسئلة بعيدة عن السؤال الأصلي، وينخفض متوسط التشابه.

### 🔴 طبقة التعمّق: لماذا الحكم الثنائي (0/1) أفضل من تقييم مباشر بدرجة؟

قد تتساءل: لماذا لا نطلب من LLM مباشرة أن يُعطي درجة Faithfulness من 1 إلى 10 للإجابة كاملة؟ السبب هو نفس الدرس الذي تعلمناه في الفصل 47 عن G-Eval: **التفكيك إلى وحدات ذرية يقلل تباين الحكم (Judge Variance) بشكل كبير**. حين تطلب درجة واحدة لإجابة طويلة معقدة، يصعب على الحكم أن يزن كل جزء بعدالة، وتصبح الدرجة حساسة لأسلوب الصياغة (Verbosity Bias) أكثر من المحتوى الفعلي. أما حين تُفكك الإجابة إلى 5 ادعاءات وتحكم على كل واحد بشكل ثنائي بسيط (مدعوم/غير مدعوم)، فإن كل قرار فردي أسهل وأكثر اتساقًا، والدرجة النهائية (نسبة الادعاءات المدعومة) تصبح تجميعًا إحصائيًا لقرارات بسيطة موثوقة بدلًا من حكم شمولي واحد غامض. هذا بالضبط نفس منطق "فرّق تسُد" الذي رأيناه يتكرر عبر الكتاب — من Chain-of-Thought إلى تفكيك المهام المعقدة في الوكلاء لاحقًا.

## 4. مثال محلول End-to-End

لنبنِ نظام RAG كاملًا حول قاعدة معرفة صغيرة عن تاريخ نماذج اللغة الكبيرة، ثم نطبّق مقاييس RAGAS الأربعة من الصفر، وأخيرًا نُشخّص سيناريوهين متعمَّدين (فشل مسترجِع، وفشل مولّد) لنرى قوة هذا التفكيك التشخيصي عمليًا.

```python
"""
الفصل 48: تقييم أنظمة RAG (RAG Evaluation)
تنفيذ كامل لإطار RAGAS: Context Precision, Context Recall,
Faithfulness, Answer Relevancy — من الصفر، بدون أي مكتبة جاهزة للمقاييس.

المتطلبات:
    pip install torch transformers openai numpy

يتطلب التشغيل الفعلي: OPENAI_API_KEY في متغيرات البيئة.
"""

import os
import re
import json
import numpy as np
import torch
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from openai import OpenAI
from dataclasses import dataclass
from typing import List, Dict, Optional


# ============================================================
# الجزء 1: محرك التضمين (Embeddings) من الصفر باستخدام PyTorch
# ============================================================

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
_embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
_embed_model.eval()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_embed_model.to(DEVICE)


def mean_pooling(model_output, attention_mask: Tensor) -> Tensor:
    """تجميع متوسط الرموز مع استبعاد رموز الحشو عبر قناع الانتباه."""
    token_embeddings = model_output[0]  # [batch, seq_len, hidden]
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """يحوّل قائمة نصوص إلى مصفوفة تضمينات (N, 384) مُطبّعة L2."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        encoded = _tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(DEVICE)
        output = _embed_model(**encoded)
        pooled = mean_pooling(output, encoded["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        all_embeddings.append(normalized.cpu().numpy())
    return np.vstack(all_embeddings)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ============================================================
# الجزء 2: مخزن متجهات بسيط (Vector Store) للمسترجِع
# ============================================================

class SimpleVectorStore:
    """مخزن متجهات بسيط في الذاكرة، يكفي للتوضيح التعليمي."""

    def __init__(self):
        self.documents: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def add_documents(self, docs: List[str]) -> None:
        self.documents.extend(docs)
        self.embeddings = embed_texts(self.documents)

    def retrieve(self, query: str, k: int = 3) -> List[str]:
        q_emb = embed_texts([query])[0]
        sims = self.embeddings @ q_emb  # مُطبّع مسبقًا → الضرب = جيب التمام
        top_k_idx = np.argsort(-sims)[:k]
        return [self.documents[i] for i in top_k_idx]


# ============================================================
# الجزء 3: عميل LLM (للتوليد وللحكم)
# ============================================================

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
JUDGE_MODEL = "gpt-4o-mini"
GENERATOR_MODEL = "gpt-4o-mini"


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0,
             model: str = JUDGE_MODEL) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def generate_rag_answer(question: str, contexts: List[str]) -> str:
    """مولّد الإجابة: يعتمد فقط على السياق المُعطى له، لا أكثر."""
    context_block = "\n\n".join(f"[مصدر {i+1}]: {c}" for i, c in enumerate(contexts))
    system = (
        "أنت مساعد يجيب فقط بالاعتماد على المصادر المُعطاة أدناه. "
        "إن لم تجد الإجابة الكافية فيها، قل ذلك صراحة ولا تخترع معلومات."
    )
    user = f"المصادر:\n{context_block}\n\nالسؤال: {question}\n\nالإجابة:"
    return call_llm(system, user, temperature=0.0, model=GENERATOR_MODEL)


def rag_pipeline(question: str, store: SimpleVectorStore, k: int = 3) -> Dict:
    contexts = store.retrieve(question, k=k)
    answer = generate_rag_answer(question, contexts)
    return {"question": question, "contexts": contexts, "answer": answer}


# ============================================================
# الجزء 4: أدوات مشتركة — تفكيك الادعاءات والحكم عليها
# ============================================================

def _split_into_claims(text: str) -> List[str]:
    """
    يفكك نصًا إلى ادعاءات ذرية (Atomic Claims) عبر LLM.
    أدق من التقسيم بالنقطة لأن الجملة الواحدة قد تحمل أكثر من ادعاء مستقل.
    """
    system = (
        "فكك النص التالي إلى قائمة من الادعاءات الذرية (Atomic Claims) المستقلة، "
        "كل ادعاء يحمل معلومة واحدة فقط قابلة للتحقق بمفردها. "
        "أعد النتيجة كـ JSON array من النصوص فقط، دون أي شرح إضافي."
    )
    user = f"النص: {text}"
    raw = call_llm(system, user)
    try:
        claims = json.loads(raw)
        if isinstance(claims, list):
            return [str(c).strip() for c in claims if str(c).strip()]
    except json.JSONDecodeError:
        pass
    return [s.strip() for s in re.split(r"[.؟!]", text) if s.strip()]


def _judge_claim_attributable(claim: str, context_block: str) -> int:
    """هل يمكن استنتاج الادعاء من السياق المرجعي المُعطى فقط؟"""
    system = (
        "أنت مُقيّم دقيق. هل يمكن استنتاج الادعاء التالي من النص المرجعي المُعطى فقط؟ "
        "أجب 1 إن كان مدعومًا بالكامل بالنص، أو 0 إن لم يكن مذكورًا أو مدعومًا فيه. "
        "أعد فقط الرقم 0 أو 1 دون أي شرح."
    )
    user = f"النص المرجعي:\n{context_block}\n\nالادعاء: {claim}"
    verdict = call_llm(system, user)
    match = re.search(r"[01]", verdict)
    return int(match.group()) if match else 0


def _judge_context_relevance(question: str, ground_truth: str, context: str) -> int:
    """هل هذه القطعة المحددة ضرورية/مفيدة للإجابة على السؤال؟"""
    system = (
        "أنت مُقيّم دقيق. احكم هل القطعة النصية (context) ضرورية أو مفيدة "
        "للإجابة على السؤال، بالنظر إلى الإجابة المرجعية الصحيحة (ground truth). "
        "أجب 1 إن كانت ذات صلة ومفيدة، أو 0 إن كانت غير ذات صلة. "
        "أعد فقط الرقم 0 أو 1."
    )
    user = f"السؤال: {question}\nالإجابة المرجعية: {ground_truth}\nالقطعة: {context}"
    verdict = call_llm(system, user)
    match = re.search(r"[01]", verdict)
    return int(match.group()) if match else 0


# ============================================================
# الجزء 5: المقاييس الأربعة لـ RAGAS
# ============================================================

def context_precision_at_k(question: str, ground_truth: str,
                            ranked_contexts: List[str]) -> float:
    """
    Context Precision@K: دقة الاسترجاع المرجّحة بالرتبة.
    يعاقب القطع غير ذات الصلة بشدة أكبر كلما ظهرت في رتب مبكرة.
    """
    K = len(ranked_contexts)
    relevance = [_judge_context_relevance(question, ground_truth, c)
                 for c in ranked_contexts]
    total_relevant = sum(relevance)
    if total_relevant == 0:
        return 0.0

    weighted_sum = 0.0
    running_relevant = 0
    for k in range(1, K + 1):
        v_k = relevance[k - 1]
        running_relevant += v_k
        precision_at_k = running_relevant / k
        weighted_sum += precision_at_k * v_k

    return weighted_sum / total_relevant


def context_recall(ground_truth: str, retrieved_contexts: List[str]) -> float:
    """
    Context Recall: نسبة ادعاءات الإجابة المرجعية التي يمكن إيجاد
    سند لها داخل السياق المسترجَع مجتمعًا.
    """
    claims = _split_into_claims(ground_truth)
    if not claims:
        return 1.0
    context_block = "\n\n".join(retrieved_contexts)
    verdicts = [_judge_claim_attributable(c, context_block) for c in claims]
    return sum(verdicts) / len(claims)


def faithfulness(answer: str, retrieved_contexts: List[str]) -> float:
    """
    Faithfulness: نسبة ادعاءات الإجابة المولَّدة المدعومة بالسياق المسترجَع.
    يقيس الاتساق مع المصدر، وليس الصحة الواقعية المطلقة.
    """
    claims = _split_into_claims(answer)
    if not claims:
        return 1.0
    context_block = "\n\n".join(retrieved_contexts)
    verdicts = [_judge_claim_attributable(c, context_block) for c in claims]
    return sum(verdicts) / len(claims)


def _generate_synthetic_questions(answer: str, n: int = 3) -> List[str]:
    system = (
        f"اقترح {n} أسئلة مختلفة يمكن أن تكون هذه الإجابة ردًا مباشرًا ومحددًا عليها. "
        "أعد النتيجة كـ JSON array من النصوص فقط."
    )
    user = f"الإجابة: {answer}"
    raw = call_llm(system, user, temperature=0.3)
    try:
        questions = json.loads(raw)
        if isinstance(questions, list):
            return [str(q).strip() for q in questions][:n]
    except json.JSONDecodeError:
        pass
    return [answer]


def answer_relevancy(question: str, answer: str, n: int = 3) -> float:
    """
    Answer Relevancy: متوسط تشابه جيب التمام بين السؤال الأصلي وأسئلة
    اصطناعية مُستنبَطة عكسيًا من الإجابة.
    """
    synthetic_questions = _generate_synthetic_questions(answer, n=n)
    q_emb = embed_texts([question])[0]
    sq_embs = embed_texts(synthetic_questions)
    sims = [cosine_sim(q_emb, sq) for sq in sq_embs]
    return float(np.mean(sims))


# ============================================================
# الجزء 6: تجميع النتائج والتشخيص الآلي
# ============================================================

@dataclass
class RAGEvalResult:
    question: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float

    def ragas_score(self) -> float:
        """الدرجة الإجمالية = المتوسط التوافقي للمقاييس الأربعة (يعاقب أي قيمة منخفضة بشدة)."""
        scores = [self.context_precision, self.context_recall,
                  self.faithfulness, self.answer_relevancy]
        if min(scores) == 0:
            return 0.0
        return len(scores) / sum(1.0 / s for s in scores)

    def diagnosis(self) -> str:
        """تشخيص آلي مبسّط لتحديد مكوّن الفشل الأرجح."""
        retrieval_ok = self.context_precision >= 0.7 and self.context_recall >= 0.7
        generation_ok = self.faithfulness >= 0.7 and self.answer_relevancy >= 0.7

        if retrieval_ok and generation_ok:
            return "✅ سليم: الاسترجاع والتوليد كلاهما يعملان بشكل جيد."
        if not retrieval_ok and generation_ok:
            return "🔴 فشل في Retriever: السياق المسترجَع غير كافٍ أو غير دقيق."
        if retrieval_ok and not generation_ok:
            return "🔴 فشل في Generator: السياق جيد لكن النموذج لا يستخدمه بأمانة أو ينحرف عن السؤال."
        return "🔴 فشل مزدوج: مشاكل في كل من الاسترجاع والتوليد."

    def __repr__(self) -> str:
        return (
            f"RAGEvalResult(\n"
            f"  Context Precision = {self.context_precision:.2f}\n"
            f"  Context Recall    = {self.context_recall:.2f}\n"
            f"  Faithfulness      = {self.faithfulness:.2f}\n"
            f"  Answer Relevancy  = {self.answer_relevancy:.2f}\n"
            f"  RAGAS Score       = {self.ragas_score():.2f}\n"
            f")"
        )


def evaluate_rag_sample(question: str, ground_truth: str,
                         contexts: List[str], answer: str) -> RAGEvalResult:
    return RAGEvalResult(
        question=question,
        context_precision=context_precision_at_k(question, ground_truth, contexts),
        context_recall=context_recall(ground_truth, contexts),
        faithfulness=faithfulness(answer, contexts),
        answer_relevancy=answer_relevancy(question, answer),
    )


# ============================================================
# الجزء 7: التشغيل الكامل — قاعدة معرفة + تقييم حي + سيناريوهات تشخيصية
# ============================================================

if __name__ == "__main__":
    knowledge_base = [
        "نُشرت ورقة \"Attention Is All You Need\" عام 2017 من قبل فريق بحثي في Google، "
        "وقدّمت معمارية Transformer القائمة بالكامل على آلية الانتباه الذاتي دون الحاجة "
        "لشبكات تكرارية.",

        "نموذج BERT الذي طوّرته جوجل نُشر في أواخر عام 2018، ويعتمد على هدف تدريبي "
        "يُسمى Masked Language Modeling، حيث تُخفى نسبة من الكلمات ويُطلب من النموذج "
        "التنبؤ بها باستخدام السياق من الاتجاهين معًا.",

        "نموذج GPT-2 الذي طوّرته OpenAI نُشر عام 2019، ويعتمد على التنبؤ بالكلمة التالية "
        "بشكل أحادي الاتجاه (Autoregressive)، عكس BERT الذي يرى السياق كاملًا.",

        "تقنية RLHF (التعلم المعزز من تغذية راجعة بشرية) استُخدمت بشكل بارز لمحاذاة "
        "النماذج اللغوية مع تفضيلات البشر في نموذج InstructGPT عام 2022.",

        "معمارية Vision Transformer (ViT) طبّقت فكرة تقسيم الصورة إلى رقع صغيرة "
        "(Patches) ومعاملتها كرموز نصية تُغذّى لمحوّل قياسي.",

        "نموذج T5 طوّرته جوجل عام 2019 ووحّد كل مهام معالجة اللغة الطبيعية "
        "في صيغة واحدة: تحويل نص إلى نص (Text-to-Text).",
    ]

    store = SimpleVectorStore()
    store.add_documents(knowledge_base)

    # ---------- التشغيل الحي الكامل ----------
    question = "متى نُشر نموذج BERT وما هو هدفه التدريبي الأساسي؟"
    ground_truth = (
        "نُشر نموذج BERT في أواخر عام 2018 من قبل جوجل، "
        "ويعتمد على هدف Masked Language Modeling للتنبؤ بالكلمات المخفية "
        "باستخدام السياق الثنائي الاتجاه."
    )

    result = rag_pipeline(question, store, k=3)
    print("=== التشغيل الحي الكامل ===")
    print("السياقات المسترجَعة:")
    for c in result["contexts"]:
        print("  -", c[:80], "...")
    print("\nالإجابة المولَّدة:", result["answer"])

    live_scores = evaluate_rag_sample(
        question=question, ground_truth=ground_truth,
        contexts=result["contexts"], answer=result["answer"],
    )
    print("\n", live_scores)
    print(live_scores.diagnosis())

    # ---------- سيناريوهات تشخيصية موجَّهة ----------
    # نثبّت السياق والإجابة يدويًا لنعزل كل نوع فشل بمعزل عن عشوائية الاسترجاع الحي
    scenarios = {
        "استرجاع ضعيف (Retriever Failure)": {
            "contexts": [knowledge_base[2], knowledge_base[4]],  # عن GPT-2 وViT، لا علاقة بـ BERT
            "answer": "لا تحتوي المصادر المتاحة على معلومات كافية للإجابة بدقة على هذا السؤال.",
        },
        "هلوسة رغم استرجاع ممتاز (Generator Failure)": {
            "contexts": [knowledge_base[1]],  # القطعة الصحيحة تمامًا عن BERT
            "answer": "نُشر نموذج BERT عام 2020 من قبل OpenAI، ويعتمد فقط على "
                      "التنبؤ بالكلمة التالية بشكل أحادي الاتجاه.",
        },
    }

    print("\n\n=== سيناريوهات تشخيصية موجَّهة ===")
    for name, s in scenarios.items():
        r = evaluate_rag_sample(question, ground_truth, s["contexts"], s["answer"])
        print(f"\n--- {name} ---")
        print(r)
        print(r.diagnosis())
```

**ماذا نتوقع أن نرى عند التشغيل الفعلي؟**

في **التشغيل الحي**: المسترجِع سيجد على الأرجح القطعة الصحيحة عن BERT ضمن أعلى 3 نتائج (التضمين الدلالي يميّز "BERT" و"2018" و"Masked Language Modeling" بوضوح عن بقية الوثائق)، فتكون Context Precision وContext Recall مرتفعتين، والمولّد (مقيَّد بتعليمة صارمة بالاعتماد على المصادر فقط) سينتج إجابة مخلصة، فترتفع Faithfulness وAnswer Relevancy أيضًا، والتشخيص النهائي: **سليم**.

أما السيناريوهان الموجَّهان، فالنتائج متوقعة ومصمَّمة تربويًا:

| المقياس | استرجاع ضعيف | هلوسة رغم استرجاع ممتاز |
|---|---|---|
| Context Precision | منخفضة (قطع غير ذات صلة) | **مرتفعة (1.0)** |
| Context Recall | منخفضة جدًا (لا تغطي شيئًا من GT) | **مرتفعة (1.0)** |
| Faithfulness | مرتفعة نسبيًا (النموذج اعترف بعدم كفاية المعلومات، فلم "يهلوس" خارج السياق) | **منخفضة جدًا** (كل التفاصيل — السنة، الشركة، الهدف التدريبي — مخالفة للسياق المسترجَع) |
| التشخيص | 🔴 فشل Retriever | 🔴 فشل Generator |

هذا هو جوهر القيمة الهندسية لـ RAGAS: **الرقم الواحد "الإجابة سيئة" تحوّل إلى أربعة أرقام تخبرك بالضبط أين تضع جهد الهندسة التالي.**

## 5. 💡 نصائح وحيل عملية

- **استخدم judge model قويًا** للتفكيك إلى ادعاءات وللحكم عليها — جودة RAGAS بأكملها مرتبطة بقدرة الحكم على التفكيك المنطقي السليم؛ نموذج ضعيف سينتج ادعاءات مُجتزأة أو أحكامًا متذبذبة.
- **ثبّت $temperature=0$** في كل استدعاءات الحكم (وليس بالضرورة في توليد الأسئلة الاصطناعية لـ Answer Relevancy، حيث قليل من التنويع مفيد) لضمان قابلية إعادة الإنتاج.
- **لا تكتفِ بالمتوسط العام**: احسب المقاييس الأربعة لكل سؤال على حدة واحتفظ بالتوزيع الكامل. متوسط Faithfulness = 0.95 عبر 1000 سؤال قد يخفي 50 حالة هلوسة خطيرة بدرجة 0.0 مموَّهة بـ 950 حالة مثالية.
- **في الإنتاج بدون إجابات مرجعية (ground truth)**: استخدم فقط المقاييس الخالية من المرجع (Reference-Free) — Context Precision (بحاجة لمرجع أيضًا في بعض الصيغ، لكن يمكن تبسيطه ليعتمد فقط على السؤال)، Faithfulness، وAnswer Relevancy. Context Recall وحده يتطلب إجابة مرجعية صريحة.
- **اربط هذه المقاييس بتنبيهات في الإنتاج**: انخفاض مفاجئ في Context Precision/Recall على عينة ثابتة من الأسئلة هو مؤشر مبكر ممتاز على انحراف (Drift) في قاعدة المعرفة أو تلف في خط أنابيب الفهرسة، قبل أن يشتكي المستخدمون.
- **راقب عدد الادعاءات لكل إجابة**: إجابة من ادعاء واحد فقط تجعل Faithfulness ثنائيًا تمامًا (0 أو 1) بدون دقة متدرجة — فكّر في فرض حد أدنى من التفصيل أو دمج نتائج على مستوى الدفعة بدلًا من مستوى السؤال الواحد.

## 6. ⚠️ أخطاء شائعة ومصائد

- **الخلط بين Precision وRecall**: دقة عالية واستذكار منخفض يعنيان "ما أحضرناه نظيف لكنه غير كافٍ" — سيناريو شائع جدًا حين يكون k صغيرًا جدًا (مثلًا k = 1) مع سؤال يحتاج تركيب معلومات من عدة مصادر.
- **افتراض أن Faithfulness = Factual Correctness**: كما شرحنا، قد يكون النموذج "مخلصًا" تمامًا لسياق خاطئ من الأساس. لا يعوّض ارتفاع Faithfulness عن تدقيق جودة قاعدة المعرفة نفسها.
- **استخدام نفس LLM كمولّد وكحكم دون وعي**: قد يُظهر تحيز تحسين ذاتي (Self-Enhancement Bias، كما رأينا في الفصل 47) حين يقيّم النموذج أسلوبه الخاص بتساهل زائد. يُفضَّل استخدام نموذج حكم مختلف عن نموذج التوليد كلما أمكن.
- **تجاهل تأثير k**: رفع عدد القطع المسترجَعة يرفع Context Recall غالبًا (مزيد من الفرص لتغطية المعلومة)، لكنه يخفض Context Precision (مزيد من الضوضاء)، وقد يُربك المولّد بسياق طويل متناقض. لا يوجد k "صحيح" عالميًا — يجب ضبطه تجريبيًا وفق هذه المفاضلة.
- **نسيان وزن الرتبة في Context Precision**: حساب متوسط بسيط للملاءمة عبر كل القطع المسترجَعة دون ترجيح الرتبة يُخفي فروقًا جوهرية في جودة ترتيب المسترجِع.
- **عدم التحقق من استقرار حكم LLM**: استدعِ نفس دالة الحكم 3 مرات على نفس المدخل وقارن التباين، خصوصًا إذا اضطُررت لاستخدام $temperature > 0$ لأي سبب.

## 7. ⚖️ جدول مقارنة: أطر تقييم RAG

| الإطار | يحتاج Ground Truth؟ | المكوّنات المقاسة | التكلفة (استدعاءات LLM) | الأنسب لـ |
|---|---|---|---|---|
| **RAGAS** | جزئيًا (Context Recall فقط) | Precision/Recall/Faithfulness/Relevancy منفصلة | متوسطة-عالية (استدعاء لكل ادعاء) | التشخيص الدقيق لمكوّن الفشل |
| **ARES** | نعم (لتدريب مصنّف خفيف) | نفس أبعاد RAGAS لكن عبر مُصنِّف مُدرَّب محليًا بدل استدعاء LLM لكل حكم | منخفضة بعد التدريب الأولي | تقييم بحجم إنتاجي ضخم بتكلفة أقل |
| **TruLens / DeepEval** (أدوات مفتوحة المصدر) | اختياري | مقاييس مشابهة + تكامل تتبّع (tracing) وربط بخطوط الإنتاج | متوسطة | المراقبة المستمرة Observability في الإنتاج |
| **BLEU/ROUGE على الإجابة النهائية** | نعم | جودة النص السطحية فقط | منخفضة جدًا | أساس سريع فقط، غير كافٍ وحده لـ RAG |
| **تقييم بشري كامل** | لا (يُنشئه المقيّم) | كل الأبعاد + الحكم السياقي الدقيق | عالية جدًا (وقت وتكلفة بشرية) | معيار ذهبي للمعايرة الدورية |

**القاعدة العملية**: استخدم RAGAS كخط أساس تشخيصي أثناء التطوير، وARES أو مصنّف محلي مشابه إذا احتجت تشغيل التقييم على ملايين الاستعلامات يوميًا في الإنتاج بتكلفة معقولة، واحتفظ بعينة بشرية صغيرة دورية (Human-in-the-loop) كمرجعية معايرة لكليهما.

## 8. ✅ Checklist أفضل الممارسات

- [ ] حدِّد مسبقًا ما إذا كانت لديك إجابات مرجعية (ground truth) → إن لم توجد، اقتصر على المقاييس الخالية من المرجع (Faithfulness وAnswer Relevancy، مع نسخة مبسّطة من Precision).
- [ ] استخدم نموذج حكم (Judge) قويًا ومنفصلًا قدر الإمكان عن نموذج التوليد.
- [ ] ثبّت $temperature=0$ في جميع استدعاءات الحكم لضمان الاستقرار.
- [ ] احسب المقاييس الأربعة على مستوى كل سؤال فرديًا، واحتفظ بالتوزيع الكامل وليس فقط المتوسط العام.
- [ ] اقرأ النتائج معًا كمصفوفة تشخيصية (Precision/Recall مقابل Faithfulness/Relevancy) قبل اتخاذ أي قرار هندسي.
- [ ] أعد تشغيل التقييم دوريًا على نفس مجموعة أسئلة ثابتة (Golden Set) لرصد أي انحراف (Regression) بعد كل تحديث للمسترجِع أو المولّد أو قاعدة المعرفة.
- [ ] وثّق نسخة (version) قاعدة المعرفة المستخدمة في كل تشغيل تقييم لضمان القابلية الكاملة لإعادة الإنتاج.
- [ ] ادمج عينة مراجعة بشرية دورية كخط معايرة لحكم LLM، تمامًا كما فعلنا بـ Cohen's Kappa في الفصل 47.

## 9. 🎯 أسئلة مقابلات

**1. ما الفرق بين Context Precision وContext Recall؟ ولماذا نحتاج كليهما معًا في تقييم RAG؟**

> Context Precision تقيس "نظافة" القطع المسترجَعة — نسبة القطع ذات الصلة الفعلية من بين كل ما استُرجع، مرجّحة بالرتبة. Context Recall تقيس "شمولية" الاسترجاع — هل تمت تغطية كل المعلومات اللازمة للإجابة الكاملة الصحيحة، بصرف النظر عن وجود ضوضاء إضافية معها. نحتاج كليهما لأنهما مستقلان تمامًا: يمكن استرجاع قطعة واحدة نظيفة تمامًا (Precision=1) لكنها لا تكفي وحدها لتغطية الإجابة (Recall منخفض)، والعكس صحيح أيضًا — استرجاع 10 قطع تحتوي كل المعلومات اللازمة ضمنها (Recall=1) لكن مغمورة بقطع غير ذات صلة (Precision منخفضة) مما قد يُربك المولّد لاحقًا.

**2. كيف يقيس RAGAS "Faithfulness"؟ وما الفرق الجوهري بينه وبين "Factual Correctness"؟**

> يُفكَّك نص الإجابة المولَّدة إلى ادعاءات ذرية مستقلة، ثم يُحكَم على كل ادعاء بشكل ثنائي: هل يمكن استنتاجه من السياق المسترجَع فعليًا؟ النسبة النهائية هي عدد الادعاءات المدعومة مقسومًا على الإجمالي. الفرق الجوهري: Faithfulness يقيس الاتساق مع *المصدر المسترجَع في هذه الجلسة المحددة*، وليس مع الحقيقة الموضوعية المطلقة. لو كان السياق المسترجَع نفسه يحتوي معلومة خاطئة أو قديمة، فسيحصل النموذج على Faithfulness مرتفع رغم أن إجابته خاطئة واقعيًا — المشكلة هنا تكمن في جودة قاعدة المعرفة لا في أمانة المولّد.

**3. نظامك في RAG يُظهر Faithfulness منخفضًا بينما Context Precision وContext Recall مرتفعان جدًا. أين تبحث عن المشكلة أولًا، ولماذا؟**

> هذا نمط تشخيصي واضح: السياق المسترجَع جيد وكافٍ (المسترجِع يعمل بشكل صحيح)، لكن النموذج التوليدي لا يستخدمه بأمانة — إما يهلوس خارج السياق المُعطى، أو يعتمد على معرفته الپارامترية الداخلية المتناقضة معه. أبحث أولًا في: (1) صياغة الـ Prompt — هل تُلزم النموذج صراحة بالاعتماد على السياق فقط؟ (2) حجم النموذج وقدرته على اتباع التعليمات (Instruction Following)، (3) طول السياق المُعطى — هل تجاوز حدًا يجعل النموذج "ينسى" أجزاء منه (ظاهرة Lost in the Middle)، و(4) درجة الحرارة (temperature) المستخدمة في التوليد.

**4. كيف تحسب Answer Relevancy بدون الحاجة لإجابة مرجعية (ground truth)؟**

> بطريقة عكسية ذكية: نطلب من LLM توليد عدة أسئلة اصطناعية انطلاقًا من الإجابة المولَّدة فقط ("ما الأسئلة التي تجيب عليها هذه الإجابة مباشرة؟")، ثم نحسب متوسط التشابه التضميني (Cosine Similarity) بين السؤال الأصلي وهذه الأسئلة المُستنبَطة. لا حاجة هنا لأي إجابة مرجعية بشرية — فقط السؤال الأصلي والإجابة المولَّدة، مما يجعل هذا المقياس قابلًا للتطبيق على أي استعلام حي في الإنتاج دون الحاجة لمجموعة بيانات معلَّقة مسبقًا.

**5. لماذا يُعدّ استخدام نفس LLM كمولّد للإجابات وكحكم (Judge) في تقييم RAG مشكلة محتملة؟ كيف تخفف منها؟**

> لأن النموذج قد يُظهر تحيز تحسين ذاتي (Self-Enhancement Bias، كما رأيناه في الفصل 47): ميل لتقييم مخرجاته الخاصة — أو مخرجات نماذج من نفس العائلة/أسلوب التدريب — بتساهل أكبر، لأن أنماط الصياغة والمنطق الداخلي تبدو "مألوفة" له. للتخفيف: استخدم نموذج حكم من عائلة أو مزوّد مختلف عن نموذج التوليد، وقارن دوريًا نتائج الحكم الآلي بعينة من التقييم البشري عبر Cohen's Kappa للتحقق من عدم وجود انحياز منهجي، وفكّر في استخدام Judge Ensemble (تصويت أغلبية من عدة حكّام مختلفين) للحالات الحرجة.

## 10. 🧪 تمرين عملي

**المطلوب**:
1. اجمع 15-20 وثيقة حقيقية (فقرات من مقالات ويكيبيديا بالعربية حول موضوع تقني تختاره) وابنِ عليها `SimpleVectorStore`.
2. اكتب يدويًا 10 أسئلة مع إجاباتها المرجعية (ground truth) الدقيقة المستخرجة من تلك الوثائق.
3. شغّل `rag_pipeline` على الأسئلة العشرة، واحسب المقاييس الأربعة لكل سؤال، ثم اطبع جدولًا يلخص متوسط كل مقياس والتشخيص الآلي لكل سؤال.
4. **تجربة تخريب متعمدة**: احذف عشوائيًا نصف الوثائق من قاعدة المعرفة، وأعد تشغيل نفس الأسئلة العشرة. أي مقياس تأثر أولًا وبأكبر حدة؟ (من المتوقع أن يكون Context Recall هو الأكثر حساسية لأن المعلومات أصبحت غائبة فعليًا، بينما قد تبقى Faithfulness مرتفعة نسبيًا إن كان النموذج صادقًا في الاعتراف بعدم كفاية المعلومات المتبقية).

**تحدٍّ إضافي للمتقدمين**: نفّذ نسخة خفيفة الوزن على طراز ARES — درّب مصنّفًا صغيرًا (مثلًا: Logistic Regression أو شبكة صغيرة فوق تضمينات الجملة) على مجموعة من أحكام LLM المُولَّدة مسبقًا (claim, context) → (0/1)، ثم استبدل استدعاءات `_judge_claim_attributable` باستدعاء هذا المصنّف المحلي. قارن: (أ) زمن التشغيل الكلي، (ب) التكلفة التقديرية بالدولار لكل 1000 سؤال، (ج) مدى اتفاق نتائج المصنّف مع نتائج LLM الأصلية عبر Cohen's Kappa (الفصل 47). هذه بالضبط المفاضلة الهندسية الحقيقية بين الدقة والتكلفة التي تواجهها فرق LLMOps في الإنتاج.

## 11. 🔗 جسر صريح للفصل التالي

لقد بنينا الآن ترسانة تشخيصية كاملة: نعرف كيف نقيس جودة التوليد العامة (الفصل 45)، كيف نقيس القدرات المعرفية الكبرى (الفصل 46)، كيف نستخدم LLM كحكم موثوق (الفصل 47)، وكيف نفكك حلقة RAG بالكامل إلى مسترجِع ومولّد قابلين للتشخيص المستقل (هذا الفصل). لكن تخيّل الآن أن كل هذه المقاييس أعطتك نتائج ممتازة: Faithfulness مرتفع، Context Recall مرتفع، الإجابة ذات صلة تمامًا بالسؤال ومبنية بأمانة على مصادر دقيقة... لكنها، رغم كل ذلك، تحمل تحيزًا خفيًا تجاه فئة معينة من الناس، أو تُفصح عن معلومة حساسة لم يكن ينبغي الإفصاح عنها، أو تستخدم لغة قد تُعتبر غير آمنة في سياق معين؟ لا شيء مما قِسناه حتى الآن كان سيلتقط هذا الخلل، لأنه ببساطة لا يتعلق بـ"جودة" الإجابة التقنية، بل بـ**سلامتها الأخلاقية والاجتماعية**. هذا هو موضوع الفصل القادم: **تقييم السلامة والتحيّز (Safety & Bias Evaluation)** — حيث سنتعرف على معايير قياس السمّية (Toxicity) مثل RealToxicityPrompts، ومعايير قياس التحيّز الديموغرافي مثل BBQ، وتقنيات الفحص العدائي (Red-Teaming) المنهجي لأنظمة LLM قبل إطلاقها على نطاق واسع.

## 12. 📚 مراجع للتعمّق

- **المرجع الأساسي**: Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *"RAGAS: Automated Evaluation of Retrieval Augmented Generation."* arXiv:2309.15217 — الورقة التي قدّمت المقاييس الأربعة بالتفصيل الرياضي الكامل المستخدم في هذا الفصل.
- Lewis, P., et al. (2020). *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."* NeurIPS — الورقة التأسيسية لمعمارية RAG نفسها، ضرورية لفهم السياق الذي نشأت منه حاجة التقييم المتخصص.
- Saad-Falcon, J., Khattab, O., Potts, C., & Zaharia, M. (2023). *"ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems."* arXiv:2311.09476 — بديل يستخدم مصنّفات مُدرَّبة محليًا بدل استدعاءات LLM المتكررة، مرجع ممتاز لتمرين التحدي الإضافي أعلاه.

======================================================================================================

---

- **تجربة Python:** [`chapter_48.py`](../../../book_code/examples/chapters/chapter_48.py)
- **دفتر تفاعلي:** [`chapter_48.ipynb`](../../../book_code/notebooks/chapters/chapter_48.ipynb)
