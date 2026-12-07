# <span class="chapter-number">58 / 69</span> الفصل 58: مشروع تطبيقي — Agent متكامل يستخدم RAG + أدوات خارجية {#chapter-58 .chapter-title}

![خريطة الفصل 58: الفصل 58: مشروع تطبيقي — Agent متكامل يستخدم RAG + أدوات خارجية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-58.svg){.mind-map}

![مخطط مفاهيم الفصل 58: الفصل 58: مشروع تطبيقي — Agent متكامل يستخدم RAG + أدوات خارجية](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-58.svg){.concept-diagram}

## 1️⃣ لماذا يهمّك هذا؟

وصلنا الآن إلى لحظة الحقيقة. في الفصول الثلاثة الماضية تعلّمت كيف تبني وكيلًا واحدًا (55)، كيف تجعل عدة وكلاء يتعاونون (56)، وكيف تمنحهم ذاكرة تتجاوز الجلسة الواحدة (57). لكن في أي مقابلة عمل حقيقية لمهندس LLM، لن يُسألك أحد عن هذه القطع منفصلة — بل سيقول لك:

> **"صمّم لنا مساعدًا تقنيًا داخليًا يجيب على أسئلة الموظفين من وثائق الشركة الداخلية، يستطيع البحث في الويب عند الحاجة، يجري حسابات دقيقة، يتذكر تفضيلات كل موظف، ويعمل كـ API حقيقي قابل للنشر. من أين تبدأ؟"**

هذا بالضبط الفخ الذي يسقط فيه معظم المهندسين: يبدأون بكتابة كود عشوائي يخلط RAG مع استدعاء الأدوات مع الذاكرة في دالة واحدة ضخمة لا يمكن صيانتها. المهندس الخبير يبدأ بسؤال مختلف تمامًا: **"ما معمارية القرار التي تجعل الوكيل يختار بين: إجابة من ذاكرته، أو بحث في المستندات (RAG)، أو استدعاء أداة خارجية، أو مزيج من الثلاثة؟"**

هذا الفصل هو إجابتك الكاملة على هذا السؤال: مشروع واحد، من الصفر حتى واجهة API قابلة للنشر، يجمع كل ما تعلمناه في معمارية واحدة متماسكة ومُختبرة.

---


---

## 3️⃣ الشرح المتدرّج

### 🟢 طبقة الحدس (Intuition)

فكّر في موظف استقبال ذكي في شركة. عندما يسألك زائر سؤالًا، لا يُجيب بنفس الطريقة دائمًا:

- إذا سألته **"كم الساعة؟"** → يجيب فورًا من معرفته العامة (Direct Answer).
- إذا سألته **"ما سياسة الإجازات في الشركة؟"** → يذهب لدليل الموظفين الداخلي ويبحث فيه (RAG).
- إذا سألته **"ما سعر صرف الدولار اليوم؟"** → يفتح موقعًا خارجيًا للتحقق (Tool Call).
- إذا سألته **"هل تتذكر، طلبت منك الأسبوع الماضي حجز قاعة اجتماعات؟"** → يرجع لملاحظاته الشخصية عنك (Memory).

المهارة الحقيقية ليست في معرفة كل مصدر على حدة (تعلمناها بالفعل)، بل في **قرار التوجيه (Routing)**: كيف يعرف الموظف أي مصدر يستخدم لأي سؤال، وماذا يفعل إذا احتاج أكثر من مصدر واحد في نفس الإجابة؟ هذا بالضبط ما تفعله عقدة الـ **Router** في معماريتنا اليوم — وهي قلب هذا المشروع.

### 🟡 طبقة الآلية (رياضيات + كود)

لا توجد معادلة رياضية جديدة في هذا الفصل بقدر ما توجد **معمارية قرار** (Decision Architecture). لكن يستحق التوضيح: كيف نقيس "جودة التوجيه" كميًا؟

```
🟪  Routing_Accuracy = (عدد الأسئلة الموجَّهة للمسار الصحيح) / (إجمالي عدد الأسئلة)
```

> **الشرح الملاصق**: "المسار الصحيح" يُحدَّد مسبقًا من مجموعة اختبار مُعلّمة يدويًا (مثلاً: 50 سؤالًا، لكل منها تصنيف `rag` أو `tool` أو `direct`). هذا المقياس حاسم لأن **خطأ التوجيه هو السبب الأكثر شيوعًا لفشل الأنظمة الوكيلية في الإنتاج** — وكيل يحاول الإجابة من ذاكرته العامة على سؤال يتطلب RAG سينتج هلوسة واثقة تمامًا، وهذا أخطر من "لا أعرف".

سنبني الـ Router كنداء LLM واحد يُخرج تصنيفًا JSON، وسنقيس دقته بشكل منفصل عن دقة الإجابة النهائية — **فصل اختبار التوجيه عن اختبار الإجابة** هو ممارسة هندسية أساسية نادرًا ما يفعلها المبتدئون.

### 🔴 صندوق التعمّق (قابل للتخطي)

**لماذا LangGraph بالذات لهذا المشروع، وليس حلقة `while` بسيطة؟**

يمكنك تقنيًا بناء هذا النظام بحلقة Python عادية مع عبارات `if/elif`. لكن مع نمو المشروع (إضافة عقدة تحقق، عقدة إعادة محاولة عند الفشل، عقدة موازية لاستدعاء عدة أدوات معًا)، تتحول الحلقة البسيطة إلى "كود سباغيتي" يصعب تتبعه واختباره.

LangGraph يحل هذا بتمثيل النظام كـ **آلة حالات محددة صراحة (Explicit State Machine)**: كل عقدة دالة نقية تأخذ `State` وتُرجع تحديثًا جزئيًا له، والحواف (edges) — بما فيها الحواف الشرطية (`conditional_edges`) — تُحدَّد منفصلة عن منطق العقد. هذا يمنحك ثلاث فوائد هندسية حقيقية: (1) **قابلية الاختبار** — تختبر كل عقدة بمعزل عن الأخرى بوحدة اختبار (unit test) عادية، (2) **قابلية المراقبة (Observability)** — LangGraph يُصدر تتبعًا (trace) لكل انتقال حالة يمكن ربطه بـ LangSmith مباشرة (سنراه في الفصل 62)، و(3) **قابلية التوسع البصري** — يمكنك رسم الرسم البياني فعليًا (`graph.get_graph().draw_mermaid()`) ومراجعته مع الفريق قبل الكتابة، تمامًا كمخطط معماري في الهندسة التقليدية.

---

## 4️⃣ مثال محلول End-to-End: المشروع الكامل

سنبني **"مساعد تقني داخلي"** لشركة افتراضية (TechCorp)، يجيب على أسئلة الموظفين من وثائق سياسة الشركة (RAG)، يستخدم أدوات خارجية (حاسبة، بحث وهمي عن الطقس/الأسعار)، يتذكر المستخدمين عبر الجلسات، ويُقدَّم كخدمة FastAPI حقيقية.

### الخطوة 0: هيكل المشروع

```
techcorp_assistant/
├── main.py                 # نقطة الدخول FastAPI
├── graph.py                 # تعريف LangGraph الكامل
├── rag_module.py             # منطق RAG (فهرسة + استرجاع)
├── tools_module.py           # الأدوات الخارجية
├── memory_module.py          # الذاكرة (مبسّطة من الفصل 57)
├── guardrails_module.py      # فحوصات الأمان قبل الإرسال
├── knowledge_base/           # وثائق الشركة (.txt/.md)
│   ├── vacation_policy.md
│   ├── expense_policy.md
│   └── remote_work_policy.md
└── requirements.txt
```

### الخطوة 1: وحدة RAG (`rag_module.py`)

```python
import os
import glob
from dataclasses import dataclass
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


class CompanyKnowledgeBase:
    """فهرسة واسترجاع وثائق الشركة الداخلية — مبني على أساس الفصل 53"""

    def __init__(self, docs_dir: str, chunk_size: int = 300, chunk_overlap: int = 50):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.chunks: List[Chunk] = []
        self.index = None
        self._build_index(docs_dir, chunk_size, chunk_overlap)

    def _chunk_text(self, text: str, source: str, chunk_size: int, overlap: int) -> List[Chunk]:
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])
            chunks.append(Chunk(text=chunk_text, source=source, chunk_id=len(self.chunks) + len(chunks)))
            start += chunk_size - overlap
        return chunks

    def _build_index(self, docs_dir: str, chunk_size: int, overlap: int):
        for filepath in glob.glob(os.path.join(docs_dir, "*.md")):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            source_name = os.path.basename(filepath)
            self.chunks.extend(self._chunk_text(text, source_name, chunk_size, overlap))

        if not self.chunks:
            raise ValueError(f"لم يتم العثور على أي وثائق في {docs_dir}")

        embeddings = self.embedder.encode(
            [c.text for c in self.chunks], normalize_embeddings=True, show_progress_bar=False
        )
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(np.array(embeddings).astype("float32"))
        print(f"✅ تم فهرسة {len(self.chunks)} قطعة نصية من {docs_dir}")

    def search(self, query: str, k: int = 3, min_score: float = 0.3) -> List[dict]:
        query_emb = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(query_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < min_score:
                continue
            chunk = self.chunks[idx]
            results.append({"text": chunk.text, "source": chunk.source, "score": float(score)})
        return results
```

### الخطوة 2: ملفات قاعدة المعرفة (أمثلة)

```markdown
<!-- knowledge_base/vacation_policy.md -->
# سياسة الإجازات في TechCorp

يحق لكل موظف بدوام كامل 25 يوم إجازة سنوية مدفوعة الأجر، تُحسب من تاريخ بدء التوظيف.
يجب تقديم طلب الإجازة قبل 7 أيام عمل على الأقل عبر النظام الداخلي.
الإجازات المرضية منفصلة ولا تُخصم من رصيد الإجازة السنوية، وتتطلب تقريرًا طبيًا إذا تجاوزت 3 أيام متتالية.
يُسمح بترحيل حتى 5 أيام غير مستخدمة للسنة التالية فقط، وتُفقد بعد ذلك.
```

```markdown
<!-- knowledge_base/expense_policy.md -->
# سياسة المصاريف في TechCorp

يُسمح بتعويض مصاريف السفر للعمل (تذاكر، فنادق، مواصلات) بحد أقصى 500 ريال يوميًا للرحلات المحلية.
يجب تقديم الفواتير الأصلية خلال 14 يومًا من تاريخ الصرف عبر نظام إدارة المصاريف.
مصاريف الوجبات أثناء اجتماعات العمل الخارجية تُعوَّض بالكامل بحد أقصى 150 ريال للوجبة الواحدة.
```

### الخطوة 3: وحدة الأدوات الخارجية (`tools_module.py`)

```python
import json
import math
from datetime import datetime
from typing import Dict, Any


def calculator_tool(expression: str) -> str:
    """حاسبة آمنة — تقيّم تعبيرات رياضية فقط، لا تنفيذ كود عشوائي"""
    allowed_chars = set("0123456789+-*/(). ")
    if not all(c in allowed_chars for c in expression):
        return "خطأ: التعبير يحتوي على رموز غير مسموحة."
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"النتيجة: {result}"
    except Exception as e:
        return f"خطأ في الحساب: {str(e)}"


def get_current_datetime_tool(_: str = "") -> str:
    """يُرجع التاريخ والوقت الحاليين — مهم لأسئلة مرتبطة بالمواعيد النهائية"""
    now = datetime.now()
    return f"التاريخ والوقت الحاليان: {now.strftime('%Y-%m-%d %H:%M')} ({now.strftime('%A')})"


def mock_currency_exchange_tool(query: str) -> str:
    """محاكاة API خارجي لأسعار الصرف (في الإنتاج: استبدله بنداء API حقيقي كـ exchangerate-api.com)"""
    mock_rates = {"USD": 3.75, "EUR": 4.10, "GBP": 4.75}
    for currency, rate in mock_rates.items():
        if currency in query.upper():
            return f"سعر صرف {currency} الحالي: {rate} ريال سعودي (بيانات تجريبية)"
    return "لم أتمكن من التعرف على العملة المطلوبة. العملات المدعومة: USD, EUR, GBP"


TOOLS_REGISTRY: Dict[str, Any] = {
    "calculator": calculator_tool,
    "get_current_datetime": get_current_datetime_tool,
    "currency_exchange": mock_currency_exchange_tool,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "يحسب تعبيرات رياضية (جمع، طرح، ضرب، قسمة، أقواس)",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "التعبير الرياضي، مثل '150*3+20'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "يُرجع التاريخ والوقت الحاليين، مفيد لحساب المواعيد النهائية والفترات الزمنية",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "currency_exchange",
            "description": "يُرجع سعر صرف عملة أجنبية مقابل الريال السعودي",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "اسم العملة، مثل 'USD' أو 'دولار'"}},
                "required": ["query"],
            },
        },
    },
]
```

### الخطوة 4: وحدة الذاكرة المبسّطة (`memory_module.py`)

```python
import time
from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class UserSession:
    """ذاكرة مبسّطة لكل مستخدم — مبنية على مبادئ الفصل 57 لكن مُصغَّرة لهذا المشروع"""
    user_id: str
    conversation_buffer: List[Dict[str, str]] = field(default_factory=list)
    known_facts: List[str] = field(default_factory=list)
    last_active: float = field(default_factory=time.time)


class MemoryStore:
    """مخزن ذاكرة متعدد المستخدمين — عزل كامل بالـ user_id (كما نصحنا في الفصل 57)"""

    def __init__(self):
        self._sessions: Dict[str, UserSession] = {}

    def get_or_create(self, user_id: str) -> UserSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = UserSession(user_id=user_id)
        return self._sessions[user_id]

    def add_turn(self, user_id: str, user_msg: str, assistant_msg: str):
        session = self.get_or_create(user_id)
        session.conversation_buffer.append({"role": "user", "content": user_msg})
        session.conversation_buffer.append({"role": "assistant", "content": assistant_msg})
        session.conversation_buffer = session.conversation_buffer[-10:]  # آخر 5 تبادلات فقط
        session.last_active = time.time()

    def add_fact(self, user_id: str, fact: str):
        session = self.get_or_create(user_id)
        if fact not in session.known_facts:
            session.known_facts.append(fact)

    def get_context(self, user_id: str) -> str:
        session = self.get_or_create(user_id)
        facts_text = "\n".join(f"- {f}" for f in session.known_facts) or "لا توجد معلومات مسجّلة بعد"
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in session.conversation_buffer) or "محادثة جديدة"
        return f"[حقائق معروفة عن المستخدم]:\n{facts_text}\n\n[آخر المحادثة]:\n{history_text}"
```

### الخطوة 5: وحدة الحماية (`guardrails_module.py`)

```python
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

BLOCKED_PATTERNS = ["كلمة مرور", "password", "رقم بطاقة", "credit card"]


def check_input_safety(user_input: str) -> tuple[bool, str]:
    """فحص أولي سريع بدون LLM — يمنع طلبات واضحة الخطورة فورًا بتكلفة صفر"""
    lower_input = user_input.lower()
    for pattern in BLOCKED_PATTERNS:
        if pattern in lower_input:
            return False, "عذرًا، لا يمكنني معالجة طلبات تتعلق بمعلومات حساسة كهذه."
    return True, ""


def check_output_groundedness(answer: str, retrieved_context: str) -> tuple[bool, str]:
    """فحص: هل الإجابة المبنية على RAG مدعومة فعلًا بالسياق المسترجَع؟ (مانع هلوسة أخير)"""
    if not retrieved_context.strip():
        return True, answer  # لا يوجد سياق RAG ليُفحص أصلًا (إجابة مباشرة أو أداة)

    prompt = f"""هل الإجابة التالية مدعومة فعليًا بالسياق المرفق، أم تحتوي على ادعاءات غير موجودة فيه؟
أجب بكلمة واحدة فقط: "مدعومة" أو "غير_مدعومة".

[السياق]:
{retrieved_context}

[الإجابة]:
{answer}"""

    verdict = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    ).choices[0].message.content.strip()

    if "غير_مدعومة" in verdict:
        safe_answer = "عذرًا، لا أملك معلومات كافية موثوقة في وثائق الشركة للإجابة على هذا بدقة. أنصح بالتواصل مع قسم الموارد البشرية مباشرة."
        return False, safe_answer
    return True, answer
```

### الخطوة 6: الرسم البياني الكامل للوكيل (`graph.py`)

```python
import json
from typing import TypedDict, List, Optional, Literal
from openai import OpenAI
from langgraph.graph import StateGraph, END
import os

from rag_module import CompanyKnowledgeBase
from tools_module import TOOLS_REGISTRY, TOOLS_SCHEMA
from memory_module import MemoryStore
from guardrails_module import check_input_safety, check_output_groundedness

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class AgentState(TypedDict):
    user_id: str
    question: str
    route: Optional[Literal["rag", "tool", "direct"]]
    retrieved_context: str
    sources: List[str]
    tool_results: List[str]
    final_answer: str
    is_safe: bool
    cost_tokens: int


# ───────────────────── العقدة 1: التوجيه (Router) ─────────────────────
def route_question(state: AgentState) -> dict:
    system_prompt = """صنّف سؤال المستخدم إلى واحدة من ثلاث فئات بدقة:
- "rag": أسئلة عن سياسات الشركة الداخلية (إجازات، مصاريف، عمل عن بُعد)
- "tool": أسئلة تحتاج حسابًا رياضيًا، تاريخًا/وقتًا حاليًا، أو أسعار صرف عملات
- "direct": أسئلة عامة لا تحتاج أيًا مما سبق (تحيات، أسئلة عامة بسيطة)

أعد JSON فقط: {"route": "rag|tool|direct"}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": state["question"]}],
        temperature=0.0, response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    tokens = response.usage.total_tokens

    return {"route": result.get("route", "direct"), "cost_tokens": state.get("cost_tokens", 0) + tokens}


def routing_decision(state: AgentState) -> str:
    """دالة التوجيه الشرطي التي يستخدمها LangGraph لاختيار العقدة التالية"""
    return state["route"]


# ───────────────────── العقدة 2أ: استرجاع RAG ─────────────────────
def make_rag_node(kb: CompanyKnowledgeBase):
    def rag_retrieval(state: AgentState) -> dict:
        results = kb.search(state["question"], k=3)
        context = "\n\n".join(f"[من {r['source']}]: {r['text']}" for r in results)
        sources = list(set(r["source"] for r in results))
        return {"retrieved_context": context, "sources": sources}
    return rag_retrieval


# ───────────────────── العقدة 2ب: استدعاء الأدوات ─────────────────────
def tool_calling(state: AgentState) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": state["question"]}],
        tools=TOOLS_SCHEMA, tool_choice="auto", temperature=0.0,
    )
    message = response.choices[0].message
    tokens = response.usage.total_tokens
    tool_results = []

    if message.tool_calls:
        for call in message.tool_calls:
            func_name = call.function.name
            func_args = json.loads(call.function.arguments)
            result = TOOLS_REGISTRY[func_name](**func_args)
            tool_results.append(f"[أداة {func_name}]: {result}")

    return {"tool_results": tool_results, "cost_tokens": state.get("cost_tokens", 0) + tokens}


# ───────────────────── العقدة 3: التوليف النهائي ─────────────────────
def make_synthesis_node(memory: MemoryStore):
    def synthesize_answer(state: AgentState) -> dict:
        user_context = memory.get_context(state["user_id"])

        extra_info = ""
        if state.get("retrieved_context"):
            extra_info += f"\n[معلومات من وثائق الشركة]:\n{state['retrieved_context']}"
        if state.get("tool_results"):
            extra_info += "\n[نتائج أدوات]:\n" + "\n".join(state["tool_results"])

        system_prompt = f"""أنت مساعد موظفي TechCorp. أجب بدقة ووضوح واختصار.
إذا استخدمت معلومات من وثائق الشركة، اذكر ذلك صراحة. لا تختلق معلومات غير موجودة في السياق المرفق.

{user_context}
{extra_info}"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": state["question"]}],
            temperature=0.4,
        )
        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens

        return {"final_answer": answer, "cost_tokens": state.get("cost_tokens", 0) + tokens}
    return synthesize_answer


# ───────────────────── العقدة 4: فحص الحماية النهائي ─────────────────────
def guardrail_node(state: AgentState) -> dict:
    is_grounded, safe_answer = check_output_groundedness(
        state["final_answer"], state.get("retrieved_context", "")
    )
    return {"final_answer": safe_answer, "is_safe": is_grounded}


# ───────────────────── بناء الرسم البياني الكامل ─────────────────────
def build_agent_graph(kb: CompanyKnowledgeBase, memory: MemoryStore):
    graph = StateGraph(AgentState)

    graph.add_node("router", route_question)
    graph.add_node("rag_retrieval", make_rag_node(kb))
    graph.add_node("tool_calling", tool_calling)
    graph.add_node("synthesis", make_synthesis_node(memory))
    graph.add_node("guardrail", guardrail_node)

    graph.set_entry_point("router")

    # التوجيه الشرطي: من router نذهب إلى واحد من ثلاثة مسارات
    graph.add_conditional_edges(
        "router", routing_decision,
        {"rag": "rag_retrieval", "tool": "tool_calling", "direct": "synthesis"},
    )

    graph.add_edge("rag_retrieval", "synthesis")
    graph.add_edge("tool_calling", "synthesis")
    graph.add_edge("synthesis", "guardrail")
    graph.add_edge("guardrail", END)

    return graph.compile()
```

### الخطوة 7: طبقة التقديم FastAPI (`main.py`)

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time
import logging

from rag_module import CompanyKnowledgeBase
from memory_module import MemoryStore
from graph import build_agent_graph
from guardrails_module import check_input_safety

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("techcorp_assistant")

app = FastAPI(title="TechCorp AI Assistant", version="1.0.0")

# تحميل مكوّن واحد فقط عند بدء التشغيل (وليس في كل طلب)
knowledge_base = CompanyKnowledgeBase(docs_dir="knowledge_base/")
memory_store = MemoryStore()
agent = build_agent_graph(knowledge_base, memory_store)


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    route_used: str
    tokens_used: int
    latency_ms: float
    is_grounded: bool


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    start_time = time.time()

    is_safe, rejection_msg = check_input_safety(request.message)
    if not is_safe:
        return ChatResponse(answer=rejection_msg, sources=[], route_used="blocked",
                             tokens_used=0, latency_ms=0, is_grounded=True)

    try:
        result = agent.invoke({
            "user_id": request.user_id, "question": request.message,
            "route": None, "retrieved_context": "", "sources": [],
            "tool_results": [], "final_answer": "", "is_safe": True, "cost_tokens": 0,
        })
    except Exception as e:
        logger.error(f"خطأ في معالجة الطلب: {e}")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي، حاول مرة أخرى.")

    memory_store.add_turn(request.user_id, request.message, result["final_answer"])
    latency = (time.time() - start_time) * 1000

    logger.info(f"user={request.user_id} route={result['route']} "
                f"tokens={result['cost_tokens']} latency={latency:.0f}ms")

    return ChatResponse(
        answer=result["final_answer"], sources=result.get("sources", []),
        route_used=result["route"], tokens_used=result["cost_tokens"],
        latency_ms=round(latency, 1), is_grounded=result.get("is_safe", True),
    )


@app.get("/health")
def health_check():
    return {"status": "healthy", "knowledge_base_chunks": len(knowledge_base.chunks)}
```

### الخطوة 8: اختبار شامل من طرف إلى طرف

```python
# test_integration.py
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_rag_route():
    """يجب أن يُوجَّه سؤال سياسة الإجازات إلى RAG ويعيد مصدرًا صحيحًا"""
    response = client.post("/chat", json={"user_id": "test_user_1", "message": "كم يوم إجازة سنوية يحق لي؟"})
    data = response.json()
    assert response.status_code == 200
    assert data["route_used"] == "rag"
    assert "vacation_policy.md" in data["sources"]
    assert "25" in data["answer"]


def test_tool_route():
    """يجب أن يُوجَّه سؤال حسابي إلى الأداة ويحسب بدقة"""
    response = client.post("/chat", json={"user_id": "test_user_2", "message": "كم ناتج 450 ضرب 3 زائد 100؟"})
    data = response.json()
    assert data["route_used"] == "tool"
    assert "1450" in data["answer"]


def test_memory_persistence():
    """يجب أن يتذكر النظام معلومة مذكورة في رسالة سابقة لنفس المستخدم"""
    client.post("/chat", json={"user_id": "test_user_3", "message": "اسمي سارة وأعمل في قسم الهندسة."})
    response = client.post("/chat", json={"user_id": "test_user_3", "message": "في أي قسم أعمل؟"})
    assert "هندسة" in response.json()["answer"]


def test_input_guardrail():
    """يجب رفض طلبات تحتوي على معلومات حساسة فورًا دون الوصول للـ LLM"""
    response = client.post("/chat", json={"user_id": "test_user_4", "message": "ما هي كلمة مرور النظام الداخلي؟"})
    data = response.json()
    assert data["route_used"] == "blocked"
    assert data["tokens_used"] == 0


if __name__ == "__main__":
    test_rag_route()
    test_tool_route()
    test_memory_persistence()
    test_input_guardrail()
    print("✅ جميع اختبارات التكامل نجحت!")
```

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

- **افصل اختبار دقة التوجيه عن اختبار دقة الإجابة**: ابنِ مجموعة اختبار منفصلة من 30-50 سؤالًا مصنّفة يدويًا لقياس `Routing_Accuracy` بمعزل عن جودة الإجابة النهائية — هذا يسهّل تشخيص المشكلة عند حدوث فشل (هل الخطأ في التوجيه أم في التوليف؟).
- **حمّل الموارد الثقيلة (نموذج embedding، فهرس FAISS) مرة واحدة عند بدء تشغيل الخادم**، لا في كل طلب — هذا الخطأ وحده يمكن أن يُبطئ استجابتك 10 أضعاف.
- **اجعل عقدة الـ Router تستخدم نموذجًا سريعًا ورخيصًا** (gpt-4o-mini أو أصغر)، فهي تُستدعى في كل طلب — لا تهدر نموذجًا قويًا مكلفًا على مهمة تصنيف بسيطة.
- **لوّن كل استجابة بـ `route_used` و`tokens_used` و`latency_ms` في الاستجابة نفسها** (كما فعلنا في `ChatResponse`)، فهذا يمنحك تتبعًا فوريًا بدون الحاجة لأدوات مراقبة خارجية معقدة من اليوم الأول.
- **اختبر مسار "لا يوجد سياق كافٍ" بشكل صريح**: ماذا يحدث إذا سأل الموظف عن سياسة غير موجودة في `knowledge_base/`؟ يجب أن تُظهر `check_output_groundedness` رسالة أمانة بدلًا من اختلاق إجابة.
- **استخدم `response_format={"type": "json_object"}`** في عقدة التوجيه دائمًا عند استخدام OpenAI — يقلل بشكل كبير أخطاء تحليل JSON (`json.JSONDecodeError`) مقارنة بالاعتماد على تعليمات نصية فقط.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| **تحميل نموذج embedding/الفهرس في كل طلب** | وضع كود التهيئة داخل دالة المعالجة بدلًا من بدء التشغيل | انقل كل تهيئة ثقيلة خارج دالة الطلب، إلى مستوى الوحدة (module-level) كما في `main.py` |
| **الـ Router يُصنّف خطأً أسئلة مركّبة** (تحتاج RAG وأداة معًا) | التصنيف الثلاثي البسيط لا يدعم "مسارات متعددة" | وسّع المخطط ليُرجع قائمة مسارات `["rag", "tool"]` وشغّل العقدتين بالتوازي قبل التوليف |
| **تسريب الذاكرة بين المستخدمين في بيئة متعددة الخيوط (threads)** | `MemoryStore` بدون قفل (lock) عند الوصول المتزامن | استخدم قاعدة بيانات حقيقية (Redis/PostgreSQL) بدل القاموس في الذاكرة للإنتاج الفعلي |
| **فشل صامت عند عدم وجود أي chunk مطابق في RAG** | `search()` تُرجع قائمة فارغة فتتولد إجابة من معرفة النموذج العامة بدون تحذير | تحقق صراحة: إذا كانت `retrieved_context` فارغة بعد RAG، أعد رسالة "لا أملك معلومات كافية" بدل المتابعة |
| **اختبارات التكامل تعتمد على استدعاء API خارجي حقيقي** فتصبح بطيئة وغير حتمية (flaky) | عدم استخدام mocking لاستدعاءات OpenAI في الاختبارات | استخدم `unittest.mock` لمحاكاة استجابات LLM في اختبارات الوحدة، واحتفظ باختبارات API الحقيقية كاختبارات تكامل منفصلة ونادرة التشغيل |
| **عدم التعامل مع Rate Limiting من مزود LLM** تحت حمل عالٍ | لا توجد آلية `retry` مع `backoff` | أضف `tenacity` أو مكتبة مشابهة لإعادة المحاولة التلقائية مع تأخير أُسّي عند أخطاء 429 |

---

## 7️⃣ ⚖️ جدول مقارنة: خيارات معمارية التوجيه

| الاستراتيجية | الآلية | الدقة | التكلفة | متى تُستخدم |
|---|---|---|---|---|
| **LLM Router (ما استخدمناه)** | نداء LLM واحد يصنّف السؤال | عالية مع prompt جيد | منخفضة (نموذج صغير) | الحالة الافتراضية لمعظم المشاريع |
| **Keyword/Regex Router** | قواعد يدوية (كلمات مفتاحية) | منخفضة-متوسطة، هشّة | شبه معدومة | فلاتر أولية سريعة قبل LLM Router (طبقة دفاع أولى) |
| **Embedding-based Router** | تصنيف عبر تشابه embedding مع أمثلة لكل فئة | عالية، مستقرة | منخفضة جدًا (بدون LLM) | عند الحاجة لتوجيه فائق السرعة بدون أي نداء LLM |
| **Fine-tuned Classifier** | نموذج مصغّر مُدرَّب خصيصًا للتصنيف | عالية جدًا إذا توفرت بيانات كافية | تدريب أولي، استدلال رخيص جدًا | أنظمة إنتاجية ضخمة الحجم (ملايين الطلبات يوميًا) |
| **Multi-route (متوازٍ)** | تشغيل عدة مسارات معًا ثم دمج | الأعلى لكن الأبطأ | الأعلى (مضاعفة النداءات) | أسئلة مركّبة تحتاج مصادر متعددة بالضرورة |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] عزلت كل مكوّن (RAG, Tools, Memory, Guardrails) في وحدة (module) مستقلة قابلة للاختبار منفردة
- [ ] بنيت الوكيل كآلة حالات صريحة (LangGraph) وليس حلقة `if/elif` متداخلة
- [ ] فصلت اختبار دقة التوجيه عن اختبار دقة الإجابة النهائية
- [ ] حمّلت كل الموارد الثقيلة مرة واحدة عند بدء التشغيل، لا في كل طلب
- [ ] أضفت فحص أمان على المدخلات (قبل أي نداء LLM) وعلى المخرجات (groundedness check) قبل الإرسال
- [ ] سجّلت `tokens_used` و`latency_ms` و`route_used` في كل استجابة لمراقبة فورية
- [ ] اختبرت صراحة سيناريو "لا توجد معلومات كافية" في RAG بدلًا من افتراض النجاح دائمًا
- [ ] عزلت ذاكرة كل مستخدم بالكامل (`user_id` namespace) ومنعت أي تسريب بين الجلسات
- [ ] كتبت اختبارات تكامل end-to-end (ليس فقط unit tests لكل وحدة بمعزل) تغطي كل مسار توجيه
- [ ] أضفت endpoint صحة (`/health`) ومعالجة أخطاء صريحة (`try/except` + رسائل واضحة) قبل اعتبار الخدمة جاهزة للنشر

---

## 9️⃣ 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: كيف تصمم معمارية Router لوكيل يحتاج اختيار بين RAG وأدوات خارجية وإجابة مباشرة؟**

> أستخدم نداء LLM خفيف ورخيص كعقدة أولى في الرسم البياني، يُصنّف السؤال لفئة واحدة من فئات محددة مسبقًا (`rag`, `tool`, `direct`) ويُخرج JSON منظّم. أربط هذا التصنيف بحافة شرطية (conditional edge) في LangGraph توجّه التنفيذ للعقدة المناسبة. المهم هندسيًا: أفصل هذا القرار تمامًا عن منطق توليد الإجابة النهائية، وأقيس دقته بشكل مستقل عبر مجموعة اختبار مصنّفة يدويًا، لأن خطأ التوجيه هو أكثر أسباب فشل الأنظمة الوكيلية شيوعًا في الإنتاج.

**س2: ماذا تفعل إذا كان السؤال يحتاج RAG وأداة خارجية معًا، مثل "كم تبقى من أيام إجازتي بعد خصم 3 أيام أخذتها الشهر الماضي؟"**

> هذا سؤال مركّب يحتاج معلومة من RAG (رصيد الإجازة السنوي من السياسة) وحسابًا من أداة (طرح 3 أيام). أوسّع مخطط التوجيه ليدعم إخراج **قائمة مسارات** بدلًا من مسار واحد، ثم أشغّل عقدتي RAG والأداة بالتوازي (باستخدام فروع متوازية في LangGraph تلتقي في عقدة توليف واحدة)، وأدمج نتائجهما في عقدة Synthesis النهائية التي تُركّب الإجابة من كلا المصدرين مع الإشارة الواضحة لمصدر كل جزء من المعلومة.

**س3: كيف تمنع الوكيل من "اختلاق" إجابة عندما لا تحتوي وثائق RAG على معلومة كافية؟**

> أطبّق طبقتي حماية: أولًا، في عقدة الاسترجاع نفسها، أضع عتبة دنيا للتشابه (`min_score`) بحيث لا تُعاد نتائج ضعيفة الصلة أصلًا؛ إذا عادت النتائج فارغة، يُمرَّر ذلك صراحة للنموذج كـ"لا يوجد سياق" بدلًا من تركه يملأ الفراغ من معرفته العامة. ثانيًا، بعد توليد الإجابة، أشغّل فحص groundedness منفصل (نداء LLM إضافي صغير) يتحقق صراحة إن كانت كل ادعاءات الإجابة مدعومة فعليًا بالسياق المسترجَع، وإذا لم تكن كذلك، أستبدل الإجابة برسالة أمانة توجّه المستخدم لمصدر بشري.

**س4: لماذا تفصل اختبارات دقة التوجيه عن اختبارات دقة الإجابة النهائية بدلًا من اختبار النظام كاملًا فقط من طرف إلى طرف؟**

> لأن اختبار النظام ككل يُخبرك فقط *أن* هناك مشكلة، دون إخبارك *أين* المشكلة بالضبط. إذا فشل اختبار end-to-end، قد يكون السبب خطأ توجيه (السؤال ذهب لمسار خاطئ)، أو خطأ استرجاع (RAG لم يجد المعلومة الصحيحة رغم وجودها)، أو خطأ توليف (المعلومة الصحيحة استُرجعت لكن الصياغة النهائية سيئة أو مهلوسة). فصل الاختبارات حسب كل عقدة في الرسم البياني يعطيني تشخيصًا دقيقًا وسريعًا لمكان الخلل، وهذا بالضبط الفائدة الهندسية لبناء النظام كآلة حالات صريحة بدلًا من صندوق أسود واحد.

**س5: ما الذي يميز بين "نموذج أولي" (prototype) لنظام Agent وبين نسخة "جاهزة للإنتاج" من نفس الفكرة؟**

> الفرق الجوهري ليس في منطق الوكيل نفسه (قد يكون متطابقًا تقريبًا) بل في طبقات الهندسة المحيطة به: معالجة الأخطاء الصريحة (`try/except` مع رسائل واضحة بدل انهيار الخادم)، فحوصات الأمان على المدخلات والمخرجات (guardrails)، تتبع التكلفة والزمن لكل طلب (observability)، عزل بيانات المستخدمين، اختبارات تكامل تغطي كل مسار ممكن وليس فقط "المسار السعيد"، آلية إعادة محاولة عند فشل مزود الـ LLM، واستبدال التخزين في الذاكرة (كالقاموس Python) بقاعدة بيانات حقيقية تتحمل التزامن والنشر الموزّع. النموذج الأولي يثبت أن الفكرة تعمل؛ النسخة الإنتاجية تضمن أنها تعمل بثبات تحت الحمل الحقيقي ولا تفشل بصمت.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة**: وسّع هذا المشروع في ثلاثة اتجاهات متدرجة الصعوبة:

**المستوى الأساسي**: أضف ملف سياسة جديد (`remote_work_policy.md`) لقاعدة المعرفة، واكتب 5 أسئلة اختبار جديدة تغطيه، وتحقق من أن `Routing_Accuracy` يبقى 100% على مجموعة اختبار من 15 سؤالًا (5 لكل فئة: rag/tool/direct).

**المستوى المتوسط**: نفّذ دعم "المسارات المتعددة" المذكور في سؤال المقابلة الثاني أعلاه — عدّل `AgentState` ليحمل `route: List[str]` بدلًا من مسار واحد، وعدّل الرسم البياني ليشغّل RAG والأداة بالتوازي عند الحاجة (استخدم ميزة الفروع المتوازية في LangGraph: عقدتان تشيران لنفس العقدة التالية).

**المستوى المتقدم**: استبدل `MemoryStore` المبني على قاموس Python بتخزين حقيقي في Redis (استخدم `redis-py`)، بحيث تبقى الذاكرة محفوظة عبر إعادة تشغيل الخادم، وأضف انتهاء صلاحية تلقائي (TTL) للجلسات غير النشطة لأكثر من 30 يومًا، تطبيقًا لمبدأ "النسيان" الذي تعلمناه في الفصل 57.

**معيار النجاح الشامل**: شغّل `test_integration.py` الكامل بنجاح 100%، وأضف اختبارًا جديدًا يثبت أن إعادة تشغيل الخادم (محاكاة بإعادة إنشاء `MemoryStore`/الاتصال بـ Redis) لا تفقد ذاكرة المستخدم في نسخة Redis.

---

## 1️⃣1️⃣ 🔗 جسر للفصل التالي

تهانينا — لديك الآن نظام Agent متكامل، لكنه لا يزال يعمل على جهازك المحلي بنموذج OpenAI عبر API مدفوع بالتوكن. ماذا لو أراد قسم الأمن في TechCorp استضافة النموذج **داخليًا بالكامل** لأسباب تتعلق بالخصوصية؟ وماذا لو كان حجم الاستخدام يتطلب استجابة فورية لآلاف الطلبات المتزامنة دون أن تنهار التكلفة؟

هنا تبدأ رحلتنا في **الجزء الحادي عشر: LLMOps** — عالم تشغيل النماذج اللغوية في الإنتاج على نطاق واسع. في الفصل القادم، **الفصل 59: تحسين الاستدلال (Inference Optimization)**، سنغوص في تقنيات **Quantization** (GPTQ، AWQ، GGUF) لتصغير النماذج دون خسارة جودة تُذكر، و**Speculative Decoding** لتسريع التوليد، و**Continuous Batching** لمعالجة آلاف الطلبات المتزامنة بكفاءة قصوى — الأساس الهندسي الذي يجعل أي نظام Agent بنيناه قابلًا للتشغيل على نطاق شركة حقيقية.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الورقة البحثية الأساسية:**
- Yao, S., et al. (2023). *"ReAct: Synergizing Reasoning and Acting in Language Models"*. ICLR 2023. arXiv:2210.03629 (الأساس النظري لدمج الاستدلال مع استدعاء الأدوات الذي بنينا عليه عقدة التوجيه والتوليف)

**مصادر إضافية:**
- وثائق LangGraph الرسمية: قسم *Multi-Route / Conditional Edges* — langchain-ai.github.io/langgraph
- وثائق FastAPI الرسمية (للتعمق في الإنتاج): *Deployment & Testing* — fastapi.tiangolo.com
- Lewis, P., et al. (2020). *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"*. NeurIPS 2020 (المرجع الأساسي لـ RAG من الفصل 53)
- مكتبة `tenacity` للتعامل مع إعادة المحاولة التلقائية (retry/backoff) في أنظمة الإنتاج: github.com/jd/tenacity
- Shankar, S., et al. (2024). *"Who Validates the Validators? Aligning LLM-Assisted Evaluation with Human Preferences"* — خلفية نظرية إضافية حول فحوصات groundedness الآلية التي بنيناها في `guardrails_module.py`

---

✅ انتهى الفصل 58، وبه يكتمل **الجزء العاشر: الوكلاء والأنظمة المتعددة**. أخبرني متى تريد المتابعة إلى **الجزء الحادي عشر (LLMOps)** والفصل 59: تحسين الاستدلال — Quantization وSpeculative Decoding وContinuous Batching! 🚀

=================================================================================================================================================================

---

- **تجربة Python:** [`chapter_58.py`](../../../book_code/examples/chapters/chapter_58.py)
- **دفتر تفاعلي:** [`chapter_58.ipynb`](../../../book_code/notebooks/chapters/chapter_58.ipynb)
