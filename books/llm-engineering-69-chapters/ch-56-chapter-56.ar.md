# <span class="chapter-number">56 / 69</span> الفصل 56: أنظمة Multi-Agent المتعاونة {#chapter-56 .chapter-title}

![خريطة الفصل 56: الفصل 56: أنظمة Multi-Agent المتعاونة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-56.svg){.mind-map}

![مخطط مفاهيم الفصل 56: الفصل 56: أنظمة Multi-Agent المتعاونة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-56.svg){.concept-diagram}

## 1️⃣ لماذا يهمّك هذا؟

تخيّل أنك بنيت وكيلًا ذكيًا واحدًا (كما فعلنا في الفصل 55) وطلبت منه: *"ابحث عن أحدث اتجاهات السوق، اكتب تقريرًا تحليليًا، تأكد من دقة الأرقام، ثم راجع التقرير نقديًا قبل تسليمه"*.

ماذا سيحدث؟ الوكيل سيحاول أن يكون **باحثًا وكاتبًا ومراجعًا في آنٍ واحد** باستخدام نفس الـ prompt ونفس "عقلية" النموذج. والنتيجة المعتادة: يراجع نفسه بتساهل (لأنه هو من كتب النص أصلاً)، ويخلط بين مرحلة البحث ومرحلة الكتابة، ويتوه في مهمة طويلة التسلسل.

هذه هي المشكلة التي تحلّها **أنظمة Multi-Agent**: بدلاً من عقل واحد يرتدي قبعات متعددة، نبني فريقًا من الوكلاء المتخصصين يتعاونون — تمامًا كما تدير فريق عمل بشري حقيقي.

لكن هنا يبدأ سؤال المقابلة الحقيقي الذي يُفرّق بين مهندس مبتدئ وخبير:

> **"بنيت نظام multi-agent بخمسة وكلاء يتناقشون لحل مسألة. التكلفة انفجرت والنتيجة لم تتحسن. ما الذي حدث، وكيف تصلحه؟"**

الجواب يكمن في فهم عميق لثلاثة أشياء: **أنماط التنسيق** (Debate vs Hierarchical)، **آلية حل التعارض** بين قرارات الوكلاء، و**رياضيات تكلفة التنسيق** التي تتصاعد أسرع مما تتوقع. هذا هو موضوع فصلنا.

---


---

## 3️⃣ الشرح المتدرّج

### 🟢 طبقة الحدس (Intuition)

في عالم البشر، لدينا طريقتان أساسيتان للعمل الجماعي:

**الطريقة الأولى: النقاش (Debate)** — تجمع عدة خبراء متساوين في المكانة، كل واحد يقترح حلًا، ثم يسمعون آراء بعضهم البعض، ويعدّلون مواقفهم، وتتكرر الجولة حتى يتقاربوا على إجابة أو يحتكموا لحَكَم. هذا يشبه اجتماع "مراجعة الأقران" (Peer Review) في الأبحاث العلمية. الميزة: يكشف الأخطاء المنطقية لأن كل عقل يرى زاوية مختلفة. المشكلة: إذا تحدث الجميع مع الجميع، فعدد "الخطوط الحوارية" ينفجر رياضيًا.

**الطريقة الثانية: التفويض الهرمي (Hierarchical Delegation)** — مدير واحد يُقسّم المهمة الكبيرة إلى مهام فرعية صغيرة ومحددة، ويرسل كل جزء إلى المتخصص المناسب (كما يفعل مدير مشروع برمجي حقيقي)، ثم يجمع النتائج. هذا أرخص وأسرع، لكنه يعتمد كليًا على جودة "التفكيك" الذي يقوم به المدير — إذا أخطأ المدير في التخطيط، يفشل كل شيء تحته.

السؤال الذي يحدد أيهما تختار ليس "أيهما أفضل؟" بل: **"هل مهمتي تحتاج تدقيقًا متعدد الزوايا (استخدم Debate)، أم تحتاج تقسيمًا واضحًا لعمل متوازٍ (استخدم Hierarchical)؟"**

### 🟡 طبقة الآلية (رياضيات + كود)

#### أ) رياضيات تكلفة التنسيق

في **Debate الكامل (Full Mesh)**، كل وكيل من بين N وكلاء يجب أن يقرأ رسائل كل الوكلاء الآخرين (N-1) في كل جولة من R جولات. إذا كان متوسط طول الرسالة L توكن:

```
🟪  Cost_debate = R × N × (N-1) × L
```

> **الشرح الملاصق**: الحد $N \times (N-1)$ هو عدد "خطوط الاتصال" في شبكة مكتملة (Full Mesh) — كل وكيل يرسل لكل وكيل آخر. هذا ينمو **تربيعيًا (Quadratic)** مع عدد الوكلاء. إضافة وكيل رابع لنظام من 3 وكلاء لا تزيد التكلفة بمقدار الثلث، بل تضاعفها تقريبًا.

في المقابل، **Hierarchical (Star Topology)** يتواصل فيه المدير مع كل وكيل مرة واحدة فقط (وليس الوكلاء مع بعضهم):

```
🟪  Cost_hierarchical = R × N × L
```

> **الشرح الملاصق**: النمو هنا **خطي (Linear)** في N، لأن المدير هو المحور الوحيد. هذا الفرق — تربيعي مقابل خطي — هو جوهر سؤال المقابلة عن "لماذا انفجرت التكلفة".

#### ب) نظرية Condorcet Jury — لماذا النقاش قد يحسّن الدقة فعلًا

إذا كان كل وكيل بمفرده يصيب الإجابة الصحيحة باحتمال $p > 0.5$ (أفضل من العشوائية)، وكانت أخطاؤهم **مستقلة إحصائيًا**، فإن احتمال أن يكون **قرار الأغلبية** صحيحًا يرتفع مع زيادة عدد الوكلاء N:

```
🟪  P(majority correct) = Σ_{k=⌈N/2⌉+1}^{N} C(N,k) × p^k × (1-p)^(N-k)
```

> **الشرح الملاصق**: هذه هي نفس الصيغة الثنائية (Binomial) المستخدمة في حساب احتمال نجاح أغلبية في انتخابات. الشرط الحرج هو $p > 0.5$ و"استقلالية الأخطاء" — إذا كان كل الوكلاء هو **نفس النموذج** بنفس الـ prompt تقريبًا، فأخطاؤهم **لن تكون مستقلة**، وستتكرر نفس الهلوسة في كل الوكلاء (هذا ما نسميه **Echo Chamber**)، فتنهار الفائدة الرياضية للنظرية بالكامل.

#### ج) تصويت مرجّح لحل التعارض

عندما يختلف وكيلان على إجابة، لا نستخدم تصويتًا بسيطًا دائمًا، بل تصويتًا مرجّحًا بثقة كل وكيل:

```
🟪  Score(answer_i) = Σ_{agents proposing i} confidence_agent
```

الفائز هو الإجابة ذات أعلى مجموع ثقة، وليس أعلى عدد أصوات فقط — وكيل واحد واثق بنسبة 0.95 قد يتغلب على وكيلين بثقة 0.3 لكل منهما.

### 🔴 صندوق التعمّق (قابل للتخطي)

**لماذا يفشل Debate أحيانًا رغم الرياضيات الجميلة؟**

ورقة Du et al. (2023) *"Improving Factuality and Reasoning in Language Models through Multiagent Debate"* أثبتت تجريبيًا أن تشغيل عدة نسخ من **نفس النموذج** في نقاش يحسّن الدقة في مهام الاستدلال الرياضي والحقائقي — لكن بشرط أساسي: **تنويع نقطة البداية** (عبر temperature مختلف أو personas مختلفة)، وإلا يتقارب الوكلاء بسرعة على نفس الإجابة الأولى (صحيحة كانت أم خاطئة) لأنهم يرون أنفسهم في المرآة.

هذا يشبه **مشكلة Byzantine Generals** في الأنظمة الموزعة: إذا كان لديك عقد (nodes) قد تكون "معطوبة" (هنا: تهلوس)، تحتاج نسبة كافية من العقد السليمة لضمان قرار صحيح. الفرق أن الهلوسة هنا **ليست عشوائية بل منهجية** (نفس النموذج يرتكب نفس نوع الخطأ في كل مرة)، لذا حل Byzantine الكلاسيكي (3f+1 عقدة) لا ينطبق حرفيًا — الحل العملي هو **تنويع النماذج نفسها** (مثلاً GPT-4 + Claude + Gemini في نفس النقاش)، وهو ما تفعله فرق البحث الجادة لرفع استقلالية الأخطاء فعليًا.

أما في **AutoGen** (Wu et al., 2023)، فإن نمط `GroupChat` يضيف طبقة أذكى: بدلاً من أن يتحدث الجميع بالتسلسل الثابت، هناك "مدير محادثة" (Speaker Selector) يقرر ديناميكيًا أي وكيل يتحدث بعد كل رسالة بناءً على السياق — وهذا تهجين بين Debate وHierarchical يقلل التكلفة دون خسارة فائدة النقاش.

---

## 4️⃣ مثال محلول End-to-End

سنبني نظامين متكاملين: **نظام Debate** لحل مسائل تحتاج تدقيقًا متعدد الزوايا، و**نظام Hierarchical** لإنتاج تقرير بحثي كامل. كلاهما يتضمن تتبع تكلفة حقيقي.

### الإعداد المشترك

```python
import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, TypedDict, Annotated
import operator

from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def call_llm(system_prompt: str, user_prompt: str,
             model: str = "gpt-4o-mini", temperature: float = 0.7) -> Dict:
    """نداء موحّد لأي نموذج لغوي، يُرجع النص + عدد التوكنز لتتبّع التكلفة بدقة"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return {
        "text": response.choices[0].message.content,
        "tokens": response.usage.total_tokens,
    }


@dataclass
class CostTracker:
    """يتتبع تكلفة كل وكيل على حدة — ضروري لتشخيص انفجار التكلفة لاحقًا"""
    total_tokens: int = 0
    total_calls: int = 0
    history: List[Dict] = field(default_factory=list)

    def log(self, agent_name: str, tokens: int):
        self.total_tokens += tokens
        self.total_calls += 1
        self.history.append({"agent": agent_name, "tokens": tokens})

    def report(self):
        print(f"\n📊 إجمالي النداءات: {self.total_calls} | إجمالي التوكنز: {self.total_tokens}")
        by_agent: Dict[str, int] = {}
        for h in self.history:
            by_agent[h["agent"]] = by_agent.get(h["agent"], 0) + h["tokens"]
        for agent, tok in sorted(by_agent.items(), key=lambda x: -x[1]):
            pct = tok / self.total_tokens * 100 if self.total_tokens else 0
            print(f"  - {agent:<15}: {tok:>6} توكن ({pct:5.1f}%)")
```

### النظام الأول: Debate Pattern مع حكم محايد

```python
class DebateAgent:
    """وكيل يشارك في نقاش متعدد الجولات، يحتفظ بذاكرة مواقفه السابقة"""

    def __init__(self, name: str, persona: str, model: str, cost_tracker: CostTracker):
        self.name = name
        self.persona = persona
        self.model = model
        self.cost_tracker = cost_tracker
        self.memory: List[str] = []

    def respond(self, question: str, other_responses: List[str], round_num: int) -> str:
        system_prompt = f"""أنت {self.name}. شخصيتك ومنهجك: {self.persona}
أنت تشارك في نقاش علمي لحل مسألة بأعلى دقة ممكنة.

قواعد صارمة:
1. اقرأ إجابات الوكلاء الآخرين بعناية وابحث عن أخطاء منطقية أو حسابية فعلية.
2. لا تغيّر رأيك إلا إذا رأيت دليلًا أو منطقًا مقنعًا — لا تتقارب لمجرد المجاملة.
3. إن وجدت خطأً، اذكره صراحة بالأرقام أو الخطوات.
4. اختصر: لا تتجاوز 150 كلمة."""

        if round_num == 0:
            user_prompt = f"السؤال: {question}\n\nقدّم إجابتك الأولية مع التفكير خطوة بخطوة، واذكر درجة ثقتك (0-1)."
        else:
            others_text = "\n\n".join(f"[رأي آخر {i+1}]: {r}" for i, r in enumerate(other_responses))
            user_prompt = f"""السؤال: {question}

موقفك في الجولة السابقة: {self.memory[-1] if self.memory else 'لا يوجد'}

آراء الوكلاء الآخرين في الجولة السابقة:
{others_text}

راجع موقفك بدقة: هل تتمسك بإجابتك أم تعدّلها؟ قدّم إجابتك النهائية المحدّثة مع درجة ثقتك الجديدة."""

        result = call_llm(system_prompt, user_prompt, model=self.model)
        self.cost_tracker.log(self.name, result["tokens"])
        self.memory.append(result["text"])
        return result["text"]


class JudgeAgent:
    """حَكَم محايد يستخرج الإجابة الأصح بناءً على قوة الحجة لا على الأغلبية فقط"""

    def __init__(self, model: str, cost_tracker: CostTracker):
        self.model = model
        self.cost_tracker = cost_tracker

    def adjudicate(self, question: str, final_responses: Dict[str, str]) -> Dict:
        system_prompt = """أنت حَكَم خبير محايد تمامًا. اقرأ آراء عدة خبراء متنافسين
واستخرج الإجابة الأصح بناءً على قوة الأدلة والمنطق الرياضي/الحقائقي، وليس الأغلبية العددية.
أعد الناتج بصيغة JSON فقط دون أي نص إضافي."""

        responses_text = "\n\n".join(f"رأي {name}:\n{resp}" for name, resp in final_responses.items())
        user_prompt = f"""السؤال الأصلي: {question}

{responses_text}

أعد JSON بالشكل التالي حصرًا:
{{"final_answer": "...", "confidence": 0.0, "reasoning": "...", "agreement_level": "high/medium/low"}}"""

        result = call_llm(system_prompt, user_prompt, model=self.model, temperature=0.0)
        self.cost_tracker.log("Judge", result["tokens"])
        try:
            return json.loads(result["text"])
        except json.JSONDecodeError:
            return {"final_answer": result["text"], "confidence": 0.5,
                     "reasoning": "تعذر تحليل JSON", "agreement_level": "unknown"}


class DebateOrchestrator:
    """المنسّق: يدير الجولات، يفحص التقارب، ويستدعي الحَكَم عند الحاجة"""

    def __init__(self, agents: List[DebateAgent], judge: JudgeAgent,
                 max_rounds: int = 3, convergence_threshold: float = 0.90):
        self.agents = agents
        self.judge = judge
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold
        self._embedder = None  # تحميل كسول (lazy loading)

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
        return self._embedder

    def _has_converged(self, responses: List[str]) -> bool:
        """يقيس التشابه الدلالي بين إجابات الوكلاء — تقارب حقيقي وليس تطابق نصي"""
        if len(responses) < 2:
            return False
        from sklearn.metrics.pairwise import cosine_similarity
        embeddings = self.embedder.encode(responses)
        sim_matrix = cosine_similarity(embeddings)
        n = len(responses)
        avg_sim = (sim_matrix.sum() - n) / (n * (n - 1))  # استبعاد القطر (تشابه الوكيل مع نفسه = 1)
        return avg_sim >= self.convergence_threshold

    def run(self, question: str) -> Dict:
        previous_round: List[str] = []
        round_num = 0

        for round_num in range(self.max_rounds):
            current_round: List[str] = []
            for i, agent in enumerate(self.agents):
                others = [r for j, r in enumerate(previous_round) if j != i] if previous_round else []
                response = agent.respond(question, other_responses=others, round_num=round_num)
                current_round.append(response)

            previous_round = current_round
            print(f"--- الجولة {round_num + 1}/{self.max_rounds} اكتملت ---")

            if self._has_converged(current_round):
                print(f"✅ تقارب الوكلاء دلاليًا عند الجولة {round_num + 1}")
                break

        final_map = {agent.name: resp for agent, resp in zip(self.agents, previous_round)}
        verdict = self.judge.adjudicate(question, final_map)

        return {"rounds_used": round_num + 1, "final_responses": final_map, "verdict": verdict}


# ───────────── تشغيل تجريبي: مسألة استدلال منطقي مفخّخة ─────────────
if __name__ == "__main__":
    cost_tracker = CostTracker()

    # ملاحظة مهمة: نستخدم نماذج/شخصيات مختلفة لتفادي Echo Chamber
    agents = [
        DebateAgent("المحلل_الرياضي", "تحلل المسائل خطوة بخطوة بدقة حسابية صارمة", "gpt-4o-mini", cost_tracker),
        DebateAgent("المدقق_المنطقي", "تبحث عن مغالطات منطقية وافتراضات خاطئة", "gpt-4o-mini", cost_tracker),
        DebateAgent("المحامي_الناقد", "تتحدى كل إجابة وتطلب دليلًا دامغًا قبل القبول", "gpt-4o-mini", cost_tracker),
    ]
    judge = JudgeAgent("gpt-4o", cost_tracker)
    orchestrator = DebateOrchestrator(agents, judge, max_rounds=3, convergence_threshold=0.90)

    question = """متجر يبيع قميصًا بسعر 100 ريال. في عرض خاص، يُخفّض السعر 20% ثم يُرفع
السعر الناتج 20% مرة أخرى. هل السعر النهائي يساوي السعر الأصلي (100 ريال)؟ برّر إجابتك رياضيًا."""

    result = orchestrator.run(question)
    print("\n=== الحكم النهائي ===")
    print(json.dumps(result["verdict"], ensure_ascii=False, indent=2))
    cost_tracker.report()
```

> **لماذا هذه المسألة بالذات؟** لأنها مصممة لتُظهر خطأ شائعًا (الافتراض الخاطئ أن -20% ثم $+20\% = 0\%$ تغيير، بينما الحقيقة الرياضية: $100 \times 0.8 \times 1.2 = 96$). هذا نوع المسائل التي يستفيد فيها Debate الحقيقي: وكيل واحد قد يقع في الفخ، لكن المدقق المنطقي سيكتشفه عند مراجعة حساب الآخرين.

### النظام الثاني: Hierarchical Delegation عبر LangGraph

```python
from langgraph.graph import StateGraph, END


class SupervisorState(TypedDict):
    task: str
    subtasks: List[Dict]
    results: Annotated[List[Dict], operator.add]
    final_report: str


SPECIALIST_PERSONAS = {
    "researcher": "خبير أبحاث يجمع الحقائق والبيانات بدقة ويذكر الافتراضات بوضوح.",
    "coder": "مهندس برمجيات يكتب كودًا نظيفًا وقابلًا للتشغيل فعليًا مع تعليقات.",
    "critic": "مراجع صارم يبحث عن الثغرات المنطقية والأخطاء التقنية قبل النشر.",
}


def make_supervisor_node(cost_tracker: CostTracker):
    def supervisor_node(state: SupervisorState) -> Dict:
        system_prompt = """أنت مدير مشروع تدير فريقًا من 3 متخصصين:
- researcher: يجمع المعلومات والحقائق
- coder: يكتب كودًا وينفّذ حسابات
- critic: يراجع وينتقد العمل المنجز

قسّم المهمة إلى مهام فرعية واضحة ومحددة (2-4 مهام)، وحدد المتخصص المناسب لكل منها.
أعد الناتج بصيغة JSON فقط: {"subtasks": [{"agent": "researcher|coder|critic", "instruction": "..."}]}"""

        result = call_llm(system_prompt, f"المهمة: {state['task']}", model="gpt-4o", temperature=0.3)
        cost_tracker.log("Supervisor", result["tokens"])

        try:
            subtasks = json.loads(result["text"])["subtasks"]
        except (json.JSONDecodeError, KeyError):
            subtasks = [{"agent": "researcher", "instruction": state["task"]}]

        return {"subtasks": subtasks}
    return supervisor_node


def make_specialist_node(cost_tracker: CostTracker):
    def specialist_node(state: SupervisorState) -> Dict:
        results = []
        for subtask in state["subtasks"]:
            role = subtask["agent"]
            persona = SPECIALIST_PERSONAS.get(role, "متخصص عام")
            system_prompt = f"أنت {role}. {persona}"
            result = call_llm(system_prompt, subtask["instruction"], model="gpt-4o-mini")
            cost_tracker.log(role, result["tokens"])
            results.append({"agent": role, "instruction": subtask["instruction"], "output": result["text"]})
        return {"results": results}
    return specialist_node


def make_aggregator_node(cost_tracker: CostTracker):
    def aggregator_node(state: SupervisorState) -> Dict:
        system_prompt = "أنت كاتب تقارير محترف تجمّع مخرجات فريق متخصصين في تقرير نهائي متماسك وخالٍ من التكرار."
        combined = "\n\n".join(f"[{r['agent']}] {r['output']}" for r in state["results"])
        prompt = f"المهمة الأصلية: {state['task']}\n\nمخرجات الفريق:\n{combined}\n\nاكتب تقريرًا نهائيًا موحدًا."
        result = call_llm(system_prompt, prompt, model="gpt-4o-mini")
        cost_tracker.log("Aggregator", result["tokens"])
        return {"final_report": result["text"]}
    return aggregator_node


def build_hierarchical_system(cost_tracker: CostTracker):
    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", make_supervisor_node(cost_tracker))
    graph.add_node("specialists", make_specialist_node(cost_tracker))
    graph.add_node("aggregator", make_aggregator_node(cost_tracker))

    graph.set_entry_point("supervisor")
    graph.add_edge("supervisor", "specialists")
    graph.add_edge("specialists", "aggregator")
    graph.add_edge("aggregator", END)

    return graph.compile()


# ───────────── تشغيل تجريبي ─────────────
if __name__ == "__main__":
    cost_tracker_h = CostTracker()
    app = build_hierarchical_system(cost_tracker_h)

    final_state = app.invoke({
        "task": "حلّل أداء خوارزمية فرز سريع (Quick Sort) من ناحية التعقيد الزمني، "
                "اكتب تطبيقًا بسيطًا بلغة Python، ثم انتقد التطبيق واقترح تحسينات.",
        "subtasks": [], "results": [], "final_report": "",
    })

    print(final_state["final_report"])
    cost_tracker_h.report()
```

### حل التعارض عبر التصويت المرجّح

```python
from math import comb


class ConflictResolver:
    """يحل التعارض بين قرارات الوكلاء بطريقتين: تصويت مرجّح + رياضيات Condorcet"""

    @staticmethod
    def weighted_vote(proposals: List[Dict]) -> Dict:
        """proposals: [{"agent": "a1", "answer": "X", "confidence": 0.8}, ...]"""
        scores: Dict[str, float] = {}
        for p in proposals:
            scores[p["answer"]] = scores.get(p["answer"], 0.0) + p["confidence"]

        winner = max(scores, key=scores.get)
        total = sum(scores.values())
        return {
            "winning_answer": winner,
            "vote_share": scores[winner] / total if total else 0,
            "all_scores": scores,
        }

    @staticmethod
    def condorcet_probability(n_agents: int, individual_accuracy: float) -> float:
        """احتمال صحة قرار الأغلبية — يفترض استقلالية الأخطاء (شرط حرج غالبًا مكسور فعليًا)"""
        if individual_accuracy <= 0.5:
            return individual_accuracy
        majority_needed = n_agents // 2 + 1
        return sum(
            comb(n_agents, k) * (individual_accuracy ** k) * ((1 - individual_accuracy) ** (n_agents - k))
            for k in range(majority_needed, n_agents + 1)
        )


# توضيح عملي: كم يضيف كل وكيل إضافي من دقة؟ (بافتراض استقلالية مثالية - نادرة في الواقع)
for n in [1, 3, 5, 7, 9]:
    p = ConflictResolver.condorcet_probability(n, individual_accuracy=0.65)
    print(f"N={n} وكلاء (دقة فردية 65%) → دقة الأغلبية: {p*100:.1f}%")
```

### قياس تصاعد تكلفة التنسيق فعليًا

```python
def coordination_cost(n_agents: int, rounds: int, avg_tokens: int = 300) -> int:
    """Debate الكامل (Full Mesh): كل وكيل يقرأ رسائل كل الآخرين في كل جولة"""
    return rounds * n_agents * (n_agents - 1) * avg_tokens


def hierarchical_cost(n_agents: int, rounds: int, avg_tokens: int = 300) -> int:
    """Hierarchical (Star): المدير فقط يتواصل مع كل وكيل"""
    return rounds * n_agents * avg_tokens


print(f"{'N':>3} | {'Debate (Mesh)':>15} | {'Hierarchical (Star)':>20} | {'نسبة الانفجار':>15}")
print("-" * 65)
for n in [2, 3, 5, 8, 10, 15]:
    mesh = coordination_cost(n, rounds=3)
    star = hierarchical_cost(n, rounds=3)
    print(f"{n:>3} | {mesh:>15,} | {star:>20,} | {mesh/star:>14.1f}x")
```

**الناتج المتوقع** يُظهر بوضوح أن نظام Debate بـ 10 وكلاء يستهلك حوالي 9 أضعاف تكلفة نظام Hierarchical بنفس العدد — وهذا الفارق يتسع كلما زاد N، وهو جوهر الإجابة على سؤال المقابلة المطروح في بداية الفصل.

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

- **لا تستخدم Debate إلا عند الحاجة الفعلية للتدقيق المتعدد**: إذا كانت المهمة تحتاج تنفيذًا متوازيًا بسيطًا (ترجمة 10 فقرات مثلاً)، استخدم Hierarchical أو حتى تنفيذًا متوازيًا بسيطًا بدون أي تنسيق بينها.
- **نوّع النماذج في Debate**، لا الـ persona فقط: استخدام GPT-4o + Claude + Gemini في نفس النقاش يقلل Echo Chamber أكثر بكثير من استخدام نفس النموذج بثلاث شخصيات مختلفة.
- **استخدم نموذجًا رخيصًا للعمال ونموذجًا أقوى للمدير/الحَكَم فقط**: المدير يتخذ قرارات تخطيط حرجة قليلة العدد، بينما العمال ينفذون مهامًا محددة كثيرة التكرار — هذا يوازن الجودة بالتكلفة.
- **ضع سقفًا صارمًا لعدد الجولات (`max_rounds`) دائمًا**، ولا تعتمد فقط على معيار التقارب — النظام قد لا يتقارب أبدًا في حالات نادرة (Oscillation).
- **سجّل كل محادثة بين الوكلاء (Audit Trail)**: عند حدوث قرار خاطئ في الإنتاج، ستحتاج لمعرفة أي وكيل قال ماذا ومتى لتشخيص السبب الجذري.
- **استخدم Circuit Breaker على مستوى التكلفة**: أوقف النظام تلقائيًا إذا تجاوزت تكلفة معالجة طلب واحد حدًا معينًا (مثلاً 5000 توكن)، بدلاً من انتظار اكتشاف الفاتورة الشهرية.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| **Echo Chamber** — كل الوكلاء يتقاربون بسرعة على نفس الإجابة (صحيحة أو خاطئة) | نفس النموذج، نفس الـ temperature المنخفض، نفس الـ prompt تقريبًا | نوّع النماذج/الـ temperature/الـ personas فعليًا، وتحقق من التقارب دلاليًا لا شكليًا |
| **حلقة لا نهائية (Infinite Loop)** في Hierarchical عندما يرفض Critic كل مخرجات Coder | لا يوجد سقف لعدد محاولات إعادة العمل | ضع `max_iterations` صريحًا وخطة بديلة (fallback) عند تجاوزه |
| **انفجار التكلفة الصامت** في Debate الكامل مع زيادة N | سوء فهم أن التكلفة تنمو تربيعيًا وليس خطيًا | احسب التكلفة المتوقعة مسبقًا بالصيغة $O(N^{2}\times R)$ قبل اختيار N |
| **المدير يفوّض مهامًا غامضة** فتنتج مخرجات غير متجانسة يصعب دمجها | Supervisor prompt لا يفرض بنية مخرجات موحّدة | أجبر كل متخصص على إخراج JSON بصيغة ثابتة قابلة للدمج آليًا |
| **فقدان السياق بين الجولات** في Debate الطويل | كل جولة تُرسل للوكيل كمحادثة جديدة بدون الذاكرة الكاملة | احتفظ بـ `self.memory` كاملة أو استخدم تلخيصًا تراكميًا (rolling summary) |
| **الحَكَم (Judge) متحيّز لترتيب العرض** (Position Bias) | LLMs تميل لتفضيل أول أو آخر رأي معروض | بدّل ترتيب عرض آراء الوكلاء عشوائيًا عبر تكرارات متعددة وخذ المتوسط |

---

## 7️⃣ ⚖️ جدول مقارنة أنماط التنسيق

| النمط | تعقيد التنسيق | التكلفة | زمن الاستجابة | الاستخدام الأمثل | نقطة الفشل الرئيسية | أطر عمل تدعمه |
|---|---|---|---|---|---|---|
| **Debate** | عالٍ (Full Mesh) | $O(N^{2}\times R)$ | بطيء (جولات متتالية) | مهام تحتاج تدقيقًا/تصحيحًا متعدد الزوايا (استدلال، حقائق حرجة) | Echo Chamber، عدم تقارب | AutoGen GroupChat، تطبيق مخصص |
| **Hierarchical Delegation** | منخفض (Star) | $O(N\times R)$ | أسرع (تفويض متوازٍ) | مهام قابلة للتفكيك الواضح (بحث+كتابة+مراجعة) | فشل تخطيط المدير = فشل شامل | LangGraph Supervisor، CrewAI Hierarchical |
| **Blackboard (سبورة مشتركة)** | متوسط | $O(N\times R)$ تقريبًا | مرن (غير متزامن) | مهام استكشافية طويلة الأمد بمشاركين غير معروفين مسبقًا | تلوث الحالة المشتركة بمعلومات متضاربة | أنظمة بحثية مخصصة |
| **Market-based (قائم على المزاد)** | منخفض-متوسط | يعتمد على آلية التسعير | متغير | تخصيص موارد/مهام بين وكلاء متنافسين على "عطاءات" | تعقيد تصميم دالة التسعير | أنظمة بحثية تجريبية (نادر في الإنتاج) |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] حدّدت بوضوح: هل مهمتي تحتاج Debate (تدقيق) أم Hierarchical (تفكيك وتنفيذ)؟
- [ ] وضعت سقفًا صارمًا لعدد الجولات/التكرارات (`max_rounds` / `max_iterations`)
- [ ] قمت بتنويع فعلي (نماذج مختلفة وليس فقط personas) إذا استخدمت Debate لتفادي Echo Chamber
- [ ] بنيت `CostTracker` يسجل تكلفة كل وكيل على حدة قبل الإنتاج
- [ ] حسبت التكلفة المتوقعة نظريًا ($O(N^{2}\times R)$ أو $O(N\times R)$) قبل اختيار عدد الوكلاء
- [ ] صممت آلية حل تعارض واضحة (تصويت مرجّح أو حَكَم) وليس "آخر وكيل يتحدث يفوز"
- [ ] أضفت Circuit Breaker على مستوى التكلفة أو الزمن لكل طلب
- [ ] سجّلت Audit Trail كامل لكل تفاعل بين الوكلاء لأغراض التشخيص
- [ ] اختبرت النظام على حالات فشل متعمّدة (مهمة غامضة، وكيل يرفض باستمرار)
- [ ] قارنت أداء النظام multi-agent مع baseline وكيل واحد للتأكد من وجود تحسّن فعلي يبرر التكلفة الإضافية

---

## 9️⃣ 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: ما الفرق الجوهري بين Debate Pattern و Hierarchical Delegation، ومتى تختار كل منهما؟**

> الفرق الجوهري هو **طوبولوجيا التواصل**: Debate يستخدم شبكة مكتملة (Full Mesh) حيث يتحدث كل وكيل مع كل وكيل آخر بهدف التدقيق المتبادل والتقارب على إجابة أصح، بينما Hierarchical يستخدم نجمة (Star) حيث مدير واحد يفكّك المهمة ويوزعها على متخصصين يعملون بشكل شبه مستقل. أختار Debate عندما تكون المهمة عرضة للخطأ المنطقي وأحتاج "عيونًا متعددة" (كالاستدلال الرياضي أو التحقق من حقائق حرجة)، وأختار Hierarchical عندما تكون المهمة قابلة للتفكيك الواضح لأجزاء متخصصة (بحث، كتابة، برمجة) وأريد تنفيذًا أسرع وأرخص.

**س2: لماذا تتصاعد تكلفة التنسيق في Debate الكامل بشكل تربيعي، وكيف تخفّضها عمليًا؟**

> لأن كل وكيل من بين N وكلاء يحتاج قراءة رسائل الـ (N-1) الآخرين في كل جولة، فعدد خطوط الاتصال هو $N\times(N-1)$ الذي ينمو تربيعيًا. لتخفيضها: (1) أحدّ عدد الوكلاء المشاركين فعليًا (3 غالبًا كافية)، (2) أستخدم "ملخصًا" لآراء الآخرين بدلًا من النص الكامل، (3) أحوّل الطوبولوجيا جزئيًا لنجمة عبر "مدير محادثة" يختار من يتحدث (كما في AutoGen GroupChat) بدلاً من إرسال كل شيء للجميع.

**س3: نظام multi-agent لديك اختلفت فيه آراء الوكلاء، كيف تحسم القرار النهائي بشكل موثوق؟**

> لا أعتمد على "آخر وكيل تحدث" أو تصويت بسيط بالأغلبية العددية فقط. أستخدم إما تصويتًا مرجّحًا بثقة كل وكيل (`Σ confidence` لكل إجابة مقترحة)، أو وكيل حَكَم مستقل (Judge Agent) يقرأ كل الآراء ويحكم بناءً على قوة الحجة والدليل المنطقي، مع تدوير ترتيب عرض الآراء لتجنب Position Bias. كما أتحقق من شرط استقلالية الأخطاء قبل الاعتماد على نظرية Condorcet Jury، لأن الوكلاء المبنية على نفس النموذج غالبًا ترتكب نفس الخطأ معًا.

**س4: ما هي ظاهرة Echo Chamber في أنظمة multi-agent، وكيف تكتشفها وتمنعها؟**

> هي ظاهرة تقارب الوكلاء بسرعة على نفس الإجابة (صحيحة كانت أم خاطئة) دون تدقيق حقيقي، بسبب استخدام نفس النموذج الأساسي بنفس إعدادات الأخذ بالعينة تقريبًا، فتتشابه "عقلياتهم" وتتكرر أخطاؤهم معًا بدلاً من تصحيحها. أكتشفها بقياس التشابه الدلالي بين الإجابات عبر الجولات (إذا تقاربت فورًا في الجولة الأولى بدون أي نقاش حقيقي، هذا مؤشر خطر). أمنعها بتنويع النماذج فعليًا (GPT-4 + Claude + Gemini) وليس فقط الـ persona، ورفع الـ temperature قليلًا في الجولة الأولى لضمان تنوع حقيقي في الإجابات الأولية.

**س5: كيف تصمم آلية توقف آمنة (Termination Condition) لنظام multi-agent لتفادي الحلقات اللانهائية والتكلفة غير المحدودة؟**

> أستخدم ثلاث طبقات حماية متزامنة: (1) سقف صريح لعدد الجولات/التكرارات لا يمكن تجاوزه مهما كانت النتيجة، (2) معيار تقارب دلالي (قياس تشابه الإجابات عبر embeddings) للخروج المبكر عند الاتفاق الحقيقي، (3) Circuit Breaker على مستوى التكلفة الكلية (مثلاً أوقف إذا تجاوزت 5000 توكن لكل طلب واحد). عند الوصول لأي حد من هذه الحدود دون حل نهائي، يُرجع النظام أفضل إجابة متاحة مع علامة "غير مؤكد" بدلًا من الاستمرار إلى ما لا نهاية، مع تسجيل الحالة للمراجعة البشرية لاحقًا.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة**: ابنِ تجربة مقارنة كمية بين Single-Agent وDebate (3 وكلاء) على مجموعة من 20 مسألة استدلال منطقي/رياضي مفخّخة (مشابهة لمسألة الخصم في المثال أعلاه)، وقِس:

1. **الدقة**: نسبة الإجابات الصحيحة لكل نظام (استخدم إجابات مرجعية معروفة).
2. **التكلفة**: متوسط التوكنز المستهلكة لكل سؤال في كل نظام.
3. **نسبة الكفاءة**: `(تحسّن الدقة %) ÷ (زيادة التكلفة %)` — هل يستحق النقاش تكلفته الإضافية؟

**الهيكل المتوقع للكود**:

```python
BENCHMARK_QUESTIONS = [
    {"question": "...", "correct_answer": "96 ريال (ليس 100)"},
    # ... 19 سؤالًا آخر بنفس الطراز (نسب مئوية متتالية، احتمالات شرطية، مغالطات شائعة)
]

def run_single_agent(question: str, cost_tracker: CostTracker) -> str:
    result = call_llm("حل المسألة بدقة خطوة بخطوة.", question, model="gpt-4o-mini")
    cost_tracker.log("SingleAgent", result["tokens"])
    return result["text"]

def evaluate_benchmark():
    single_tracker, debate_tracker = CostTracker(), CostTracker()
    single_correct, debate_correct = 0, 0

    for item in BENCHMARK_QUESTIONS:
        # شغّل single-agent وقيّم الإجابة (يدويًا أو عبر LLM-as-judge)
        # شغّل DebateOrchestrator وقيّم verdict["final_answer"]
        pass

    # اطبع جدول مقارنة نهائي: الدقة، التكلفة، نسبة الكفاءة
```

أكمل المنطق، واستنتج: **في أي نوع من الأسئلة كان Debate يستحق تكلفته الإضافية فعلًا؟** (الفرضية المتوقعة: الأسئلة المفخّخة التي تحتاج تدقيقًا متعدد الخطوات تستفيد أكثر، بينما الأسئلة البسيطة لا تستفيد وتهدر التكلفة فقط).

---

## 1️⃣1️⃣ 🔗 جسر للفصل التالي

أنظمة Multi-Agent التي بنيناها اليوم رائعة... لكنها جميعًا **فاقدة للذاكرة بين الجلسات**. إذا أغلقت التطبيق وعاد المستخدم غدًا، سينسى نظامك الهرمي كل ما تعلّمه عن تفضيلات هذا المستخدم، وسينسى نظام Debate كل القرارات السابقة التي اتخذها بشأن مواضيع مشابهة.

في الفصل القادم، **الفصل 57: الذاكرة طويلة المدى للمحادثات (Long-term Memory)**، سنحل هذه المشكلة بالضبط: كيف تبني ذاكرة تتجاوز نافذة السياق (Context Window)، باستخدام Vector Store Memory، وSummary Memory التراكمي، وEpisodic Memory التي تسمح لوكيلك — سواء كان مفردًا أو جزءًا من فريق متعدد الوكلاء — أن "يتذكر" عبر أسابيع من التفاعل، لا ثوانٍ فقط.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الورقة البحثية الأساسية:**
- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2023). *"Improving Factuality and Reasoning in Language Models through Multiagent Debate"*. arXiv:2305.14325

**مصادر إضافية:**
- Wu, Q., et al. (2023). *"AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation"*. Microsoft Research. arXiv:2308.08155
- Li, G., et al. (2023). *"CAMEL: Communicative Agents for 'Mind' Exploration of Large Language Model Society"*. arXiv:2303.17760
- Hong, S., et al. (2023). *"MetaGPT: Meta Programming for Multi-Agent Collaborative Framework"*. arXiv:2308.00352
- Qian, C., et al. (2024). *"ChatDev: Communicative Agents for Software Development"*. ACL 2024
- وثائق LangGraph الرسمية: قسم *Multi-Agent Supervisor Patterns* — langchain-ai.github.io/langgraph
- وثائق CrewAI الرسمية: قسم *Hierarchical Process* — docs.crewai.com
- خلفية رياضية: *Condorcet's Jury Theorem* — مرجع كلاسيكي في نظرية القرار الجماعي (Marquis de Condorcet, 1785، مع تحليلات حديثة في أدبيات Ensemble Learning)

---

✅ انتهى الفصل 56. أخبرني متى تريد المتابعة إلى الفصل 57: الذاكرة طويلة المدى للمحادثات (Long-term Memory)! 🚀

=========================================================================================================

---

- **تجربة Python:** [`chapter_56.py`](../../../book_code/examples/chapters/chapter_56.py)
- **دفتر تفاعلي:** [`chapter_56.ipynb`](../../../book_code/notebooks/chapters/chapter_56.ipynb)
