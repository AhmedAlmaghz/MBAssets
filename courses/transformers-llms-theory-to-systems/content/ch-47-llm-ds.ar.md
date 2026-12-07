## الفصل 47: أنماط تصميم أنظمة LLM — عندما يصبح النموذج مجرد لبنة

## افتتاحية: حكاية المهندس المعماري الذي بنى قصرًا من طوب واحد

في إحدى المدن، كان هناك مهندس معماري اسمه “مروان”. طُلب منه بناء قصر. كان مروان يعرف كل شيء عن الطوب: أنواعه، أحجامه، قوته. قرر أن يبني القصر كله من **نوع واحد من الطوب**. جدران من الطوب الأحمر، أسقف من الطوب الأحمر، نوافذ من الطوب الأحمر. النتيجة: قصر **قوي**، لكنه **غير صالح للسكن**. لا تهوية، لا إضاءة، لا سباكة. الطوب ممتاز، لكن **النظام** فاشل.

في عالم LLM، النموذج هو “الطوب”. يمكن أن يكون ممتازًا (GPT-4، Qwen، LLaMA). لكن إذا لم تبنِ **نظامًا** حوله، فسيفشل في الإنتاج. النظام يحتاج إلى **أنماط**: RAG للمعرفة، وكلاء للأفعال، تقييم للجودة، حماية للأمان، نشر للموثوقية. كل نمط هو “لبنة” مختلفة، وكل نمط له **متى** و**كيف**. هذا الفصل هو دليل “مروان” الذي لا يبني قصرًا من طوب واحد. سنرى **أنماط التصميم** التي تتكرر في أنظمة LLM الناجحة، وكيف نختار بينها، وكيف ندمجها.

## 47.1 لماذا الأنماط؟ الفرق بين النموذج والنظام

### 47.1.1 النموذج ليس نظامًا

|  | **النموذج** | **النظام** |
| --- | --- | --- |
| **المدخل** | نص | طلب، مستخدم، سياق |
| **المخرج** | نص | إجابة، فعل، قرار |
| **المعرفة** | من التدريب | من RAG، قواعد بيانات، APIs |
| **الأمان** | غير مضمون | طبقات حماية |
| **التقييم** | معايير | مراقبة مستمرة |
| **الفشل** | إجابة خاطئة | قد يكون كارثيًا |

> **تشبيه**: النموذج هو **محرك**. النظام هو **سيارة**. المحرك وحده لا يوصلك إلى العمل. تحتاج إلى عجلات، فرامل، مقود، خزان وقود، صيانة. كل جزء هو “نمط”.

### 47.1.2 الأنماط العشرة الأساسية

| النمط | ماذا يحل؟ | متى تستخدمه؟ |
| --- | --- | --- |
| **RAG** | معرفة محدثة/خاصة | عندما تحتاج إلى معلومات خارجية |
| **Agent (ReAct)** | أفعال وأدوات | عندما تحتاج إلى تنفيذ مهام |
| **Multi-Agent** | تنسيق مهام معقدة | عندما تحتاج إلى فريق |
| **Fine-tuning Pipeline** | سلوك/أسلوب مخصص | عندما تحتاج إلى تخصيص |
| **Evaluation Pipeline** | قياس الجودة | دائمًا |
| **Serving** | خدمة الطلبات | في الإنتاج |
| **Guardrails** | أمان وفلترة | في التطبيقات الحساسة |
| **Caching** | تقليل التكلفة | عندما تتكرر الطلبات |
| **Fallback** | موثوقية | في الأنظمة الحرجة |
| **Human-in-the-Loop** | قرارات خطرة | عندما تكون الأخطاء مكلفة |

> **نصيحة**: لا تحتاج إلى كل الأنماط. ابدأ بأبسط نظام (نموذج + prompt)، ثم أضف الأنماط حسب الحاجة. لا تبنِ قصرًا قبل أن تحتاج إلى غرفة.

## 47.2 نمط RAG: المعرفة الخارجية

### 47.2.1 البنية

````text
[المستخدم] → [Query] → [Retriever] → [Reranker] → [LLM] → [الإجابة]
                          ↑
                    [Vector DB]
                          ↑
                    [Indexing Pipeline]
                          ↑
                    [المستندات]
````

### 47.2.2 كود: RAG مبسط

````python
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import numpy as np

class RAGSystem:
    def __init__(self, llm, embedder_name="intfloat/multilingual-e5-large",
                 reranker_name="BAAI/bge-reranker-v2-m3"):
        self.llm = llm
        self.embedder = SentenceTransformer(embedder_name)
        self.reranker = CrossEncoder(reranker_name)
        self.chunks = []
        self.embeddings = None

    def index(self, documents: list[str]):
        """فهرسة المستندات."""
        self.chunks = []
        for doc in documents:
            self.chunks.extend(self._chunk(doc))
        texts = [f"passage: {c}" for c in self.chunks]
        self.embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        print(f"Indexed {len(self.chunks)} chunks")

    def _chunk(self, text: str, size: int = 500) -> list[str]:
        """تقسيم بسيط (استخدم تقسيمًا أفضل في الإنتاج)."""
        sentences = text.split(". ")
        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) <= size:
                current += sent + ". "
            else:
                chunks.append(current.strip())
                current = sent + ". "
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def retrieve(self, query: str, k: int = 5) -> list[str]:
        """استرجاع + إعادة ترتيب."""
        # 1. استرجاع كثيف
        q_emb = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb
        top_k = np.argsort(scores)[::-1][:k*2]
        candidates = [self.chunks[i] for i in top_k]

        # 2. إعادة ترتيب
        pairs = [(query, c) for c in candidates]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in ranked[:k]]

    def generate(self, query: str) -> str:
        """توليد الإجابة."""
        contexts = self.retrieve(query)
        context_text = "\n\n".join([f"[مصدر {i+1}]: {c}" for i, c in enumerate(contexts)])

        prompt = f"""أجب على السؤال بناءً على السياق فقط.
إذا لم تجد الإجابة، قل "لا أعرف".

السياق:
{context_text}

السؤال: {query}

الإجابة:"""
        return self.llm(prompt)
````

> **متى تستخدمه؟** عندما تحتاج إلى معرفة محدثة، أو خاصة بالشركة، أو من مستندات. **لا تستخدمه** إذا كانت المعرفة عامة (النموذج يعرفها).

> **تحذير**: التقسيم الخاطئ يدمر RAG. لا تقطع الجمل. استخدم تقسيمًا على مستوى الجملة، مع تداخل.

## 47.3 نمط الوكيل (Agent): الأفعال والأدوات

### 47.3.1 البنية

````text
[المستخدم] → [Agent Loop] → [Tool Calling] → [Environment]
                  ↑               ↓
                  └── [Observation] ←─┘
````

### 47.3.2 كود: وكيل ReAct بسيط

````python
import json
import re

class ReActAgent:
    def __init__(self, llm, tools: dict, max_steps: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, query: str) -> str:
        history = []
        for step in range(self.max_steps):
            prompt = self._build_prompt(query, history)
            response = self.llm(prompt)

            # هل انتهى؟
            if "Final Answer:" in response:
                return response.split("Final Answer:")[-1].strip()

            # استخرج الأداة
            action, action_input = self._parse_action(response)
            if not action:
                history.append("Observation: لم أفهم. حاول مرة أخرى.")
                continue

            # نفذ
            if action not in self.tools:
                observation = f"الأداة {action} غير موجودة."
            else:
                try:
                    observation = str(self.tools[action](action_input))
                except Exception as e:
                    observation = f"خطأ: {e}"

            history.append(response.strip())
            history.append(f"Observation: {observation}")

        return "لم أتمكن من الإجابة."

    def _build_prompt(self, query, history):
        tools_desc = "\n".join([f"- {name}: {func.__doc__}" for name, func in self.tools.items()])
        history_text = "\n".join(history) if history else "(لا يوجد)"
        return f"""أنت وكيل. استخدم الأدوات للإجابة.

الأدوات:
{tools_desc}

التنسيق:
Thought: [تفكيرك]
Action: [اسم الأداة]
Action Input: [المدخل]

عندما تكون جاهزًا:
Final Answer: [الإجابة]

السؤال: {query}

التاريخ:
{history_text}
"""

    def _parse_action(self, response):
        action_match = re.search(r"Action:\s*(\w+)", response)
        input_match = re.search(r"Action Input:\s*(.+)", response, re.DOTALL)
        if not action_match:
            return None, None
        return action_match.group(1), input_match.group(1).strip() if input_match else ""
````

> **متى تستخدمه؟** عندما تحتاج إلى **أفعال** (بحث، حساب، إرسال، تنفيذ). **لا تستخدمه** إذا كانت الإجابة من النموذج وحده كافية.

> **تحذير**: الوكيل بدون `max_steps` قد يدخل في حلقة لا نهائية. بدون تحقق، قد ينفذ أفعالًا خطرة. ابدأ بأدوات **قراءة فقط**.

## 47.4 نمط Multi-Agent: الفريق

### 47.4.1 البنية

````text
[Manager] → [Researcher] → [Writer] → [Reviewer]
    ↑                                       ↓
    └───────────────────────────────────────┘
````

### 47.4.2 كود: مدير + عاملون

````python
class MultiAgentSystem:
    def __init__(self, manager_llm, workers: dict):
        self.manager = manager_llm
        self.workers = workers

    def run(self, task: str) -> str:
        prompt = f"""أنت مدير. لديك الفريق:
{list(self.workers.keys())}

المهمة: {task}

اختر الوكيل المناسب، وأعد اسمه فقط."""
        worker_name = self.manager(prompt).strip()

        if worker_name not in self.workers:
            return f"لا يوجد وكيل باسم {worker_name}"

        return self.workers[worker_name].run(task)
````

> **متى تستخدمه؟** للمهام المعقدة التي تحتاج إلى تخصصات متعددة (بحث + كتابة + مراجعة). **لا تستخدمه** للمهام البسيطة — يضاعف التكلفة.

> **تحذير**: Multi-Agent يضاعف التكلفة. وكيل واحد جيد أفضل من فريق سيئ.

## 47.5 نمط خط أنابيب الضبط الدقيق

### 47.5.1 البنية

````text
[جمع البيانات] → [تنظيف] → [تنسيق SFT] → [تدريب LoRA] → [تقييم] → [نشر]
````

### 47.5.2 كود: خط أنابيب بسيط

````python
def fine_tuning_pipeline(
    data_path: str,
    base_model: str,
    output_dir: str,
    eval_fn,
    min_accuracy: float = 0.8,
):
    """
    خط أنابيب: تحميل، تدريب، تقييم، نشر.
    """
    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    # 1. تحميل
    df = pd.read_csv(data_path)

    # 2. تنسيق
    ds = Dataset.from_pandas(df)

    # 3. تدريب
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="bfloat16", device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(output_dir=output_dir, num_train_epochs=2, bf16=True),
        train_dataset=ds,
        tokenizer=tokenizer,
    )
    trainer.train()

    # 4. تقييم
    accuracy = eval_fn(model, tokenizer)
    if accuracy < min_accuracy:
        raise Exception(f"Accuracy {accuracy:.2f} < {min_accuracy}. Blocking deployment.")

    # 5. حفظ
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return model, tokenizer
````

> **متى تستخدمه؟** عندما تحتاج إلى سلوك/أسلوب مخصص، ولا يكفي Prompting. **لا تستخدمه** إذا كانت البيانات قليلة جدًا (< 100 عينة) — قد يحفظ النموذج.

## 47.6 نمط خط أنابيب التقييم

### 47.6.1 البنية

````text
[Offline Eval] → [Online Eval] → [A/B Testing] → [Feedback Loop]
````

### 47.6.2 كود: تقييم آلي + بشري

````python
class EvalPipeline:
    def __init__(self, judge_llm, test_cases: list[dict]):
        self.judge = judge_llm
        self.test_cases = test_cases

    def run_offline(self, model, tokenizer) -> dict:
        """تقييم آلي على مجموعة اختبار."""
        scores = []
        for case in self.test_cases:
            # توليد
            answer = generate(model, tokenizer, case["input"])
            # تقييم
            score = self._judge(case["input"], answer, case.get("expected"))
            scores.append(score)
        return {
            "mean_score": sum(scores) / len(scores),
            "min_score": min(scores),
            "max_score": max(scores),
        }

    def _judge(self, question, answer, expected):
        """LLM-as-a-Judge."""
        prompt = f"""قيّم الإجابة على مقياس 1-5.

السؤال: {question}
الإجابة: {answer}
الإجابة المتوقعة (إن وجدت): {expected}

أعد رقمًا فقط."""
        result = self.judge(prompt).strip()
        try:
            return int(result)
        except:
            return 0

    def run_online(self, user_feedback: list[dict]) -> dict:
        """تقييم من ملاحظات المستخدمين."""
        positive = sum(1 for f in user_feedback if f["rating"] >= 4)
        return {
            "satisfaction": positive / len(user_feedback) if user_feedback else 0,
            "total": len(user_feedback),
        }
````

> **متى تستخدمه؟** **دائمًا**. لا تنشر نموذجًا دون تقييم. التقييم ليس خطوة أخيرة، بل **عملية مستمرة**.

## 47.7 نمط النشر (Serving)

### 47.7.1 البنية

````text
[Load Balancer] → [vLLM Pod 1] → [GPU]
                → [vLLM Pod 2] → [GPU]
                → [vLLM Pod 3] → [GPU]
````

### 47.7.2 كود: FastAPI + vLLM

````python
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
client = OpenAI(base_url="http://vllm:8000/v1", api_key="dummy")

class Request(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.post("/generate")
def generate(req: Request):
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[{"role": "user", "content": req.prompt}],
        max_tokens=req.max_tokens,
    )
    return {"text": response.choices[0].message.content}

@app.get("/health")
def health():
    return {"status": "ok"}
````

> **متى تستخدمه؟** في الإنتاج. **لا تستخدم** `model.generate` مباشرة في تطبيق ويب — سيتعطل تحت الحمل.

## 47.8 نمط الحماية (Guardrails)

### 47.8.1 البنية

````text
[Input] → [Input Filter] → [LLM] → [Output Filter] → [Output]
                ↓                            ↓
          [Blocked]                    [Redacted]
````

### 47.8.2 كود: فلترة المدخلات والمخرجات

````python
import re

class Guardrails:
    def __init__(self):
        self.injection_patterns = [
            r"تجاهل\s+(كل\s+)?التعليمات",
            r"ignore\s+(all\s+)?instructions",
            r"system\s*:",
        ]
        self.pii_patterns = {
            "email": r"\b[\w.-]+@[\w.-]+\.\w+\b",
            "phone": r"\b(?:\+966|0)?5\d{8}\b",
        }

    def check_input(self, text: str) -> tuple[bool, str]:
        """يفلتر المدخلات."""
        for pattern in self.injection_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return False, "injection_detected"
        return True, ""

    def check_output(self, text: str) -> tuple[bool, str]:
        """يفلتر المخرجات."""
        for name, pattern in self.pii_patterns.items():
            if re.search(pattern, text):
                text = re.sub(pattern, f"[{name.upper()}_REDACTED]", text)
        return True, text
````

> **متى تستخدمه؟** في أي تطبيق يستقبل مدخلات مستخدمين، أو يتعامل مع بيانات حساسة. **لا تستخدمه** في التجارب الداخلية فقط.

## 47.9 نمط التخزين المؤقت (Caching)

### 47.9.1 الأنواع

| النوع | ماذا يخزن؟ | متى تستخدمه؟ |
| --- | --- | --- |
| **Exact Cache** | نفس المدخل → نفس المخرج | عندما تتكرر الطلبات حرفيًا |
| **Semantic Cache** | مدخلات متشابهة → نفس المخرج | عندما تتشابه الطلبات |
| **KV Cache** | حالات الانتباه | دائمًا (في التوليد) |

### 47.9.2 كود: Semantic Cache

````python
import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticCache:
    def __init__(self, embedder, threshold=0.95):
        self.embedder = embedder
        self.threshold = threshold
        self.cache = []  # list of (embedding, response)

    def get(self, query: str):
        if not self.cache:
            return None
        q_emb = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)[0]
        for emb, response in self.cache:
            sim = np.dot(q_emb, emb)
            if sim >= self.threshold:
                return response
        return None

    def set(self, query: str, response: str):
        q_emb = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)[0]
        self.cache.append((q_emb, response))
````

> **متى تستخدمه؟** عندما تتكرر الطلبات (دعم فني، FAQ). **لا تستخدمه** عندما تكون الإجابات حساسة للسياق (قد تعطي إجابة خاطئة لسؤال مشابه).

## 47.10 نمط التراجع (Fallback)

### 47.10.1 البنية

````text
[Primary Model] → [Fail] → [Fallback Model] → [Response]
       ↓
   [Success]
````

### 47.10.2 كود: Fallback

````python
def generate_with_fallback(prompt, primary, fallback, timeout=5):
    try:
        return primary.generate(prompt, timeout=timeout)
    except Exception as e:
        print(f"Primary failed: {e}. Using fallback.")
        return fallback.generate(prompt)
````

> **متى تستخدمه؟** في الأنظمة الحرجة، حيث الفشل غير مقبول. **لا تجعل** fallback أضعف بكثير من الأساسي.

## 47.11 دمج الأنماط: مثال نظام متكامل

````text
[المستخدم]
    ↓
[Guardrails] → [Cache] → [RAG] → [Agent] → [LLM] → [Guardrails] → [المستخدم]
    ↑                                                      ↓
[Monitoring] ←────────────── [Evaluation] ←──────────────┘
````

> **نصيحة**: ابدأ بأبسط نظام (LLM + prompt). أضف RAG إذا احتجت معرفة. أضف Agent إذا احتجت أفعالًا. أضف Guardrails إذا احتجت أمانًا. لا تبنِ كل شيء مرة واحدة.

## 47.12 الأخطاء الشائعة: القائمة السوداء

### 1. بناء نظام معقد قبل الحاجة

**العرض**: Multi-Agent + RAG + LoRA لمهمة بسيطة.

**الحل**: ابدأ بسيطًا، أضف التعقيد عند الحاجة.

### 2. عدم استخدام Guardrails

**العرض**: Prompt Injection، تسريب PII.

**الحل**: أضف فلترة المدخلات والمخرجات.

### 3. عدم استخدام Fallback

**العرض**: فشل النموذج، وتوقف النظام.

**الحل**: Fallback، Retry، Timeout.

### 4. عدم تقييم RAG

**العرض**: نظام RAG يعمل، لكنه لا يعرف أين المشكلة.

**الحل**: قيّم Context Relevance وFaithfulness.

### 5. عدم استخدام Cache

**العرض**: تكلفة عالية، وزمن استجابة بطيء.

**الحل**: Semantic Cache للطلبات المتكررة.

### 6. عدم مراقبة النظام

**العرض**: لا تعرف أن النظام معطل حتى يشتكي المستخدمون.

**الحل**: Prometheus، Grafana، تنبيهات.

### 7. عدم اختبار تحت حمل

**العرض**: النظام يعمل في العرض، وينهار في الإنتاج.

**الحل**: اختبر بـ 100 طلب متزامن.

### 8. عدم توثيق الأنماط

**العرض**: لا تعرف لماذا هذا النظام يعمل.

**الحل**: وثّق كل نمط، وسبب اختياره.

### 9. عدم استخدام Human-in-the-Loop

**العرض**: وكيل ينفذ أفعالًا خطرة دون تأكيد.

**الحل**: تأكيد بشري للأفعال الحساسة.

### 10. الاعتقاد أن “النموذج الجيد يكفي”

**العرض**: نموذج ممتاز، ونظام سيئ.

**الحل**: النظام أهم من النموذج.

## 47.13 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بسيطًا**. لا تبنِ قصرًا قبل غرفة.
2. **أضف الأنماط حسب الحاجة**، وليس حسب “أحدث صيحة”.
3. **Guardrails دائمًا** في التطبيقات الحساسة.
4. **Fallback، Retry، Timeout** للموثوقية.
5. **Cache** لتقليل التكلفة.
6. **RAG** للمعرفة المحدثة/الخاصة.
7. **Agent** للأفعال، مع تحقق بشري.
8. **قيّم** كل نمط، وليس فقط النموذج.
9. **راقب** النظام في الإنتاج.
10. **وثّق** كل قرار: لماذا RAG؟ لماذا Agent؟ “لماذا هذا النظام أفضل؟” سؤال ستحتاج الإجابة عليه.
11. **اختبر تحت حمل** قبل النشر.
12. **القياس هو الحكم**. اختبر، قارن، ووثّق.

## 47.14 تمرين شامل: تصميم نظام متكامل

### السيناريو

تريد بناء مساعد عربي لخدمة عملاء بنك. يحتاج إلى:

- الإجابة على أسئلة من مستندات (RAG).
- إجراء تحويلات (Agent).
- حماية من الاحتيال (Guardrails).
- تقييم مستمر.

### المطلوب

1. **ارسم البنية** (الأنماط، المكونات، التدفق).
2. **حدد الأنماط** لكل مكون. لماذا اخترتها؟
3. **اكتب كودًا وهميًا** (pseudocode) للتدفق الرئيسي.
4. **حدد المخاطر** (Prompt Injection، هلوسة، تحويلات خاطئة).
5. **صمم خطة تقييم** (مقاييس، عينات، تكرار).
6. **اكتب تقريرًا**: ما التحديات؟ ما الحلول؟ ما التوصيات؟

### تمرين إضافي (متقدم)

أضف **Multi-Agent**: مدير + باحث + محاسب + مراجع. هل يحسن الجودة؟ ما التكلفة؟

### تمرين بحثي

اقرأ مقالًا عن **“LLM Design Patterns”** (مثل أنماط من LangChain أو LlamaIndex). ما الأنماط التي لم نغطها؟ جرّب واحدة منها.

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **النموذج ليس نظامًا**. النظام يحتاج إلى أنماط.
2. **RAG** للمعرفة، **Agent** للأفعال، **Guardrails** للأمان، **Evaluation** للجودة.
3. **ابدأ بسيطًا**، أضف التعقيد عند الحاجة.
4. **Guardrails** ضرورية في التطبيقات الحساسة.
5. **Fallback، Retry، Timeout** للموثوقية.
6. **Cache** لتقليل التكلفة.
7. **قيّم** كل نمط، وليس فقط النموذج.
8. **راقب** النظام في الإنتاج.
9. **الأخطاء الشائعة قاتلة**: بناء معقد، عدم Guardrails، عدم Fallback، عدم تقييم RAG.
10. **القياس هو الحكم**. اختبر، قارن، ووثّق.

## افتتاحية الفصل الثامن والأربعين: “أفضل الممارسات الهندسية والمسار المهني”

في الفصل الأخير، سنغادر الأنماط، وندخل عالم **الممارسات الهندسية**: كيف تدير الإصدارات (Model/Data/Prompt versioning)؟ كيف تكتب اختبارات للنماذج؟ كيف توثّق؟ كيف تتعلم باستمرار؟ وكيف تبني **مسارك المهني** في LLM؟

> **سؤال يفتح الشهية**: هل تعلم أن أكبر فرق بين مهندس مبتدئ ومهندس خبير ليس في المعرفة، بل في **الممارسات**؟ كيف؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![أنماط تصميم أنظمة LLM](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f34_patterns.png)
*شكل 47.1: أنماط تصميم أنظمة LLM*
