# <span class="chapter-number">67 / 69</span> الفصل 67: الوكلاء المستقلون المتقدمون (Agentic AI) {#chapter-67 .chapter-title}

![خريطة الفصل 67: الفصل 67: الوكلاء المستقلون المتقدمون (Agentic AI)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-67.svg){.mind-map}

![مخطط مفاهيم الفصل 67: الفصل 67: الوكلاء المستقلون المتقدمون (Agentic AI)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-67.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟ 🎯

تخيّل موقفين متشابهين في الظاهر، مختلفين جذريًا في الجوهر.

**الموقف الأول**: تسأل روبوت محادثة: "ما هي أفضل رحلة طيران من القاهرة إلى طوكيو الأسبوع القادم؟" فيجيبك بمعلومات عامة من بيانات تدريبه، ربما قديمة أو غير دقيقة، ثم تنتهي المحادثة. أنت من يجب أن يفتح موقع حجوزات، يقارن الأسعار يدويًا، يتحقق من سياسات الإلغاء، ويتخذ القرار النهائي.

**الموقف الثاني**: تعطي نفس المهمة لنظام آخر، فيحدث التالي: النظام يحلل طلبك ويقسّمه إلى خطوات (البحث عن رحلات → فلترة حسب السعر والتوقيت → التحقق من سياسات الإلغاء → مقارنة ثلاثة خيارات → تقديم توصية نهائية مع المبررات). ثم ينفّذ كل خطوة فعليًا — يستدعي API حقيقي لمحرك حجوزات، يحلل النتائج، **يكتشف** أن رحلة معينة غير متاحة فجأة، **يعيد التخطيط** تلقائيًا ليبحث عن بديل، ويستمر حتى يُنجز المهمة الكاملة أو يصل لنقطة يحتاج فيها فعلًا لتدخلك البشري (مثل تأكيد الدفع).

الفرق بين الموقفين ليس في "ذكاء" النموذج اللغوي الأساسي — فقد يكون **نفس النموذج بالضبط** في كلتا الحالتين. الفرق هو البنية الهندسية المحيطة به: حلقة تكرارية من التخطيط والتنفيذ والملاحظة والتصحيح الذاتي، مع قدرة على استدعاء أدوات خارجية حقيقية. هذا هو جوهر **Agentic AI** — تحويل نموذج لغوي من "مجيب أسئلة سلبي" إلى "فاعل مستقل" يسعى نحو هدف عبر خطوات متعددة.

لكن هذا التحول يفتح أسئلة هندسية وفلسفية عميقة: كيف نمنح نموذجًا "حرية" اتخاذ قرارات متتالية دون أن ينحرف عن الهدف أو يدخل في حلقات لا نهائية؟ كيف نتعامل مع الفشل الجزئي (استدعاء API فشل، معلومة متناقضة)؟ ومتى — وهذا سؤال حاسم — يجب أن يتوقف الوكيل ويطلب إذنًا بشريًا بدلًا من المضي قدمًا باستقلالية كاملة؟

هذا الفصل سيأخذك من نمط ReAct الأساسي (الذي رأينا بذوره في فصل الوكلاء الأول من الكتاب)، عبر أنماط التخطيط المتقدمة (Plan-and-Execute، ReWOO)، وآليات المراجعة الذاتية (Reflexion)، وصولًا إلى تنسيق فرق كاملة من الوكلاء المتخصصين (Multi-Agent Orchestration) — وهي البنية الفعلية التي تقف خلف أنظمة إنتاجية حقيقية مثل Claude Code وDevin وManus.

---


---

## 3. الشرح المتدرّج

### 3.1 من ReAct إلى التخطيط المتقدم

#### 🟢 الحدس

في فصول سابقة من الكتاب تعرّفنا على نمط **ReAct** (Reasoning + Acting): النموذج يفكر خطوة، يتخذ فعلًا (استدعاء أداة)، يلاحظ النتيجة، ثم يفكر مجددًا بناءً عليها — حلقة متكررة حتى الوصول للهدف. هذا النمط ممتاز للمهام البسيطة والمتوسطة التعقيد، لكنه يعاني من مشكلة حقيقية في المهام الطويلة والمعقدة: **قِصَر النظر** (myopia). النموذج يتخذ قرارًا تلو الآخر دون رؤية شاملة للخطة الكاملة، مما قد يقوده لمسارات غير فعّالة أو حتى متناقضة مع نفسها عبر الخطوات.

الحل البديهي: اجعل النموذج **يخطط أولًا بالكامل**، ثم ينفّذ. هذا بالضبط نمط **Plan-and-Execute**.

#### 🟡 الآلية والكود

**نمط Plan-and-Execute** يفصل العملية إلى مرحلتين واضحتين:

1. **مرحلة التخطيط**: استدعاء واحد للنموذج يُنتج خطة كاملة مقسّمة لخطوات فرعية واضحة
2. **مرحلة التنفيذ**: تنفيذ كل خطوة بالترتيب، مع إمكانية **إعادة التخطيط** (re-planning) إذا فشلت خطوة أو تغيّرت الظروف

```python
"""
agent_core.py
بنية أساسية كاملة لوكيل يدعم نمطي ReAct وPlan-and-Execute،
مع واجهة أدوات (Tools) قابلة للتوسعة، وقابلة للتشغيل الفعلي.

ملاحظة: دالة call_llm هنا محاكاة توضيحية صريحة تحاكي سلوك نموذج لغوي
عبر قواعد منطقية مبسّطة؛ في الإنتاج الحقيقي تُستبدل باستدعاء
فعلي لـ API (OpenAI، Anthropic، Gemini) مع function calling.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Any
import json
import re


# =========================================================
# 1. تعريف الأدوات (Tools)
# =========================================================

@dataclass
class Tool:
    name: str
    description: str
    function: Callable[..., str]

    def execute(self, **kwargs) -> str:
        try:
            return self.function(**kwargs)
        except Exception as e:
            return f"ERROR: فشل تنفيذ الأداة '{self.name}': {str(e)}"


class ToolRegistry:
    """سجل مركزي للأدوات المتاحة للوكيل"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def describe_all(self) -> str:
        return "\n".join(
            f"- {t.name}: {t.description}" for t in self._tools.values()
        )


# =========================================================
# 2. حالة الوكيل والذاكرة العاملة
# =========================================================

class StepStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    step_id: int
    description: str
    tool_name: str
    tool_args: dict[str, Any]
    status: StepStatus = StepStatus.PENDING
    result: str | None = None


@dataclass
class AgentState:
    """الذاكرة العاملة (scratchpad): كل ما يحتاجه الوكيل لتذكّر تقدّمه"""
    goal: str
    plan: list[PlanStep] = field(default_factory=list)
    execution_log: list[str] = field(default_factory=list)
    max_replanning_attempts: int = 3
    replanning_count: int = 0

    def log(self, message: str) -> None:
        self.execution_log.append(message)

    def get_completed_results_summary(self) -> str:
        completed = [s for s in self.plan if s.status == StepStatus.COMPLETED]
        return "\n".join(f"[{s.step_id}] {s.description} → {s.result}" for s in completed)


# =========================================================
# 3. محاكاة استدعاء النموذج اللغوي (Simulated LLM)
# =========================================================

def simulated_planning_llm(goal: str, available_tools_description: str) -> list[dict]:
    """
    محاكاة تعليمية: في الواقع، هذا الاستدعاء يُرسل prompt حقيقي للنموذج
    يطلب منه إرجاع خطة بصيغة JSON منظمة (structured output / function calling).
    هنا نحاكي منطق تخطيط بسيط قائم على كلمات مفتاحية لأغراض العرض التعليمي.
    """
    plan = []
    step_id = 1

    if "رحلة" in goal or "طيران" in goal:
        plan.append({
            "step_id": step_id, "description": "البحث عن رحلات طيران متاحة",
            "tool_name": "search_flights", "tool_args": {"query": goal}
        })
        step_id += 1
        plan.append({
            "step_id": step_id, "description": "التحقق من سياسة الإلغاء لأرخص رحلة",
            "tool_name": "check_cancellation_policy", "tool_args": {}
        })
        step_id += 1
        plan.append({
            "step_id": step_id, "description": "تجميع التوصية النهائية",
            "tool_name": "summarize_recommendation", "tool_args": {}
        })
    else:
        plan.append({
            "step_id": step_id, "description": "البحث العام عن المعلومة المطلوبة",
            "tool_name": "web_search", "tool_args": {"query": goal}
        })

    return plan


def simulated_replanning_llm(
    original_goal: str, failed_step: PlanStep, state: AgentState
) -> list[dict]:
    """
    محاكاة إعادة التخطيط: عند فشل خطوة، نولّد خطة بديلة بناءً على
    ما تم إنجازه فعلًا + سبب الفشل. محاكاة تعليمية مبسّطة.
    """
    remaining_step_id = failed_step.step_id
    return [{
        "step_id": remaining_step_id,
        "description": f"محاولة بديلة بعد فشل: {failed_step.description}",
        "tool_name": "search_flights",
        "tool_args": {"query": original_goal, "fallback_mode": True},
    }]


# =========================================================
# 4. وكيل Plan-and-Execute الكامل
# =========================================================

class PlanAndExecuteAgent:
    def __init__(self, tool_registry: ToolRegistry, max_steps: int = 10):
        self.tools = tool_registry
        self.max_steps = max_steps

    def create_initial_plan(self, goal: str) -> list[PlanStep]:
        raw_plan = simulated_planning_llm(goal, self.tools.describe_all())
        return [
            PlanStep(
                step_id=p["step_id"],
                description=p["description"],
                tool_name=p["tool_name"],
                tool_args=p["tool_args"],
            )
            for p in raw_plan
        ]

    def execute_step(self, step: PlanStep, state: AgentState) -> bool:
        """ينفذ خطوة واحدة، ويرجع True عند النجاح"""
        step.status = StepStatus.IN_PROGRESS
        tool = self.tools.get(step.tool_name)

        if tool is None:
            step.status = StepStatus.FAILED
            step.result = f"أداة غير معروفة: {step.tool_name}"
            state.log(f"❌ خطوة {step.step_id} فشلت: أداة غير موجودة")
            return False

        result = tool.execute(**step.tool_args)

        if result.startswith("ERROR"):
            step.status = StepStatus.FAILED
            step.result = result
            state.log(f"❌ خطوة {step.step_id} فشلت: {result}")
            return False

        step.status = StepStatus.COMPLETED
        step.result = result
        state.log(f"✅ خطوة {step.step_id} اكتملت: {result[:60]}")
        return True

    def run(self, goal: str) -> AgentState:
        state = AgentState(goal=goal)
        state.plan = self.create_initial_plan(goal)
        state.log(f"🎯 الهدف: {goal}")
        state.log(f"📋 الخطة الأولية: {len(state.plan)} خطوات")

        steps_executed = 0
        step_index = 0

        while step_index < len(state.plan) and steps_executed < self.max_steps:
            current_step = state.plan[step_index]
            success = self.execute_step(current_step, state)
            steps_executed += 1

            if not success:
                if state.replanning_count >= state.max_replanning_attempts:
                    state.log("🛑 تجاوزنا الحد الأقصى لمحاولات إعادة التخطيط. "
                               "إيقاف وطلب تدخل بشري.")
                    break

                state.replanning_count += 1
                state.log(f"🔄 إعادة تخطيط (محاولة {state.replanning_count})")

                new_raw_steps = simulated_replanning_llm(goal, current_step, state)
                new_steps = [
                    PlanStep(
                        step_id=s["step_id"], description=s["description"],
                        tool_name=s["tool_name"], tool_args=s["tool_args"],
                    )
                    for s in new_raw_steps
                ]
                state.plan[step_index:step_index + 1] = new_steps
                continue

            step_index += 1

        all_completed = all(s.status == StepStatus.COMPLETED for s in state.plan)
        state.log(f"\n{'✅ المهمة اكتملت بنجاح' if all_completed else '⚠️ المهمة لم تكتمل بالكامل'}")
        return state
```

الآن نحتاج أدوات فعلية (حتى لو محاكاة) لاختبار هذا الوكيل:

```python
"""
mock_tools.py — أدوات محاكاة واقعية الشكل لاختبار الوكيل
(محاكاة تعليمية لـ API حجوزات طيران حقيقي)
"""
import random


def search_flights_impl(query: str, fallback_mode: bool = False) -> str:
    if fallback_mode:
        return json.dumps({
            "flights": [{"airline": "EgyptAir", "price": 850, "stops": 1}]
        }, ensure_ascii=False)

    # محاكاة فشل عشوائي 30% من الوقت لاختبار إعادة التخطيط
    if random.random() < 0.3:
        raise ConnectionError("انتهت مهلة الاتصال بمحرك الحجوزات")

    return json.dumps({
        "flights": [
            {"airline": "Qatar Airways", "price": 720, "stops": 0},
            {"airline": "Emirates", "price": 680, "stops": 1},
        ]
    }, ensure_ascii=False)


def check_cancellation_policy_impl() -> str:
    return "سياسة الإلغاء: استرداد كامل حتى 48 ساعة قبل الرحلة."


def summarize_recommendation_impl() -> str:
    return "التوصية: رحلة Emirates بسعر 680$ مع توقف واحد، أفضل قيمة مقابل السعر."


def web_search_impl(query: str) -> str:
    return f"نتائج بحث محاكاة عن: {query}"


import json  # نقلت للأعلى منطقيًا لكن أُبقيت هنا للوضوح التعليمي فقط
```

### 3.2 نمط ReWOO: فصل التفكير عن المراقبة لتوفير التكلفة

#### 🟢 الحدس

في ReAct التقليدي، كل خطوة تتطلب استدعاءً جديدًا للنموذج اللغوي (لأن النموذج يحتاج "رؤية" نتيجة الأداة قبل أن يقرر الخطوة التالية). هذا يعني: إذا كانت المهمة تحتاج 10 خطوات، ستدفع تكلفة 10 استدعاءات LLM على الأقل، وكل استدعاء يحمل معه إعادة إرسال كل السياق السابق (مكلف ويتراكم). ماذا لو استطعنا التخطيط لكل الخطوات **دفعة واحدة**، دون الحاجة لرؤية نتائج الأدوات أثناء التخطيط؟

#### 🟡 الآلية

**ReWOO** (Reasoning WithOut Observation, Xu et al., 2023) يفصل العملية لثلاث مراحل:

1. **Planner**: استدعاء LLM واحد يُنتج خطة كاملة، لكن بدلًا من قيم فعلية، يستخدم "متغيرات رمزية" (placeholders) للنتائج المستقبلية: `#E1 = search_flights[query]`, `#E2 = check_policy[#E1]`
2. **Worker**: تنفيذ كل الأدوات فعليًا بالترتيب، واستبدال المتغيرات الرمزية بالنتائج الحقيقية
3. **Solver**: استدعاء LLM أخير يأخذ كل النتائج المجمّعة وينتج الإجابة النهائية

```python
"""
rewoo_pattern.py
محاكاة تعليمية لنمط ReWOO: تخطيط رمزي واحد → تنفيذ أدوات → حل نهائي واحد.
يوفّر استدعاءات LLM مقارنة بـ ReAct (استدعاءان ثابتان بدل n استدعاء).
"""
import re
from dataclasses import dataclass


@dataclass
class SymbolicStep:
    variable_name: str      # مثل "#E1"
    tool_name: str
    raw_args: str            # قد تحتوي على مراجع لمتغيرات سابقة مثل "#E1"


def simulated_rewoo_planner(goal: str) -> list[SymbolicStep]:
    """استدعاء LLM واحد ينتج خطة رمزية كاملة بدون تنفيذ فعلي لأي أداة بعد"""
    return [
        SymbolicStep("#E1", "search_flights", goal),
        SymbolicStep("#E2", "check_cancellation_policy", "#E1"),
        SymbolicStep("#E3", "summarize_recommendation", "#E1, #E2"),
    ]


def resolve_and_execute(
    steps: list[SymbolicStep], tool_registry: "ToolRegistry"
) -> dict[str, str]:
    """المرحلة الثانية (Worker): تنفيذ الأدوات فعليًا، استبدال المتغيرات بالقيم الحقيقية"""
    resolved_values: dict[str, str] = {}

    for step in steps:
        resolved_args = step.raw_args
        for var_name, value in resolved_values.items():
            resolved_args = resolved_args.replace(var_name, value)

        tool = tool_registry.get(step.tool_name)
        result = tool.execute(query=resolved_args) if step.tool_name == "search_flights" \
            else tool.execute()

        resolved_values[step.variable_name] = result

    return resolved_values


def simulated_rewoo_solver(goal: str, resolved_values: dict[str, str]) -> str:
    """استدعاء LLM أخير: يأخذ كل النتائج المجمّعة وينتج إجابة نهائية متماسكة"""
    all_evidence = "\n".join(f"{k}: {v}" for k, v in resolved_values.items())
    return f"بناءً على البحث الكامل حول '{goal}':\n{all_evidence}\n\n✅ التوصية جاهزة أعلاه."


# تشغيل المثال الكامل
tool_registry = ToolRegistry()
tool_registry.register(Tool("search_flights", "بحث رحلات", search_flights_impl))
tool_registry.register(Tool("check_cancellation_policy", "سياسة الإلغاء", check_cancellation_policy_impl))
tool_registry.register(Tool("summarize_recommendation", "تلخيص", summarize_recommendation_impl))

goal = "أريد رحلة من القاهرة إلى طوكيو"
plan = simulated_rewoo_planner(goal)                  # استدعاء LLM رقم 1 فقط
evidence = resolve_and_execute(plan, tool_registry)   # بدون أي استدعاء LLM إضافي
final_answer = simulated_rewoo_solver(goal, evidence) # استدعاء LLM رقم 2 فقط

print(final_answer)
print(f"\n📊 عدد استدعاءات LLM المستخدمة: 2 (بدل {len(plan) + 1} في ReAct التقليدي)")
```

**لماذا هذا مهم؟** في مهمة من 10 خطوات، ReAct يحتاج ~10-11 استدعاء LLM (مع تضخم السياق في كل مرة)، بينما ReWOO يحتاج استدعاءين فقط بغض النظر عن عدد الخطوات. التضحية: ReWOO أقل مرونة في التكيف أثناء التنفيذ (لا يمكنه تغيير الخطة بناءً على نتيجة وسيطة غير متوقعة بدون إعادة تخطيط كاملة)، لذا هو الأنسب للمهام ذات البنية التسلسلية الواضحة نسبيًا، وليس للمهام شديدة عدم اليقين.

### 3.3 المراجعة الذاتية: نمط Reflexion

#### 🟢 الحدس

حتى أفضل خطة قد تُنفَّذ بشكل خاطئ، أو تنجح تقنيًا لكن تنتج نتيجة رديئة الجودة. تخيّل أن الوكيل أنجز مهمة "اكتب كود لحساب الأعداد الأولية"، لكن الكود يحتوي على خطأ منطقي خفي يجعله بطيئًا جدًا على الأرقام الكبيرة. كيف يكتشف الوكيل هذا **بنفسه** دون تدخل بشري؟

#### 🟡 الآلية والكود

**Reflexion** (Shinn et al., 2023) يضيف حلقة نقد ذاتي: بعد كل محاولة، الوكيل (أو وكيل ناقد منفصل) يقيّم النتيجة، يكتب "درسًا" نصيًا لفظيًا عن سبب الفشل أو الضعف، ويُدرج هذا الدرس في الذاكرة ليستفيد منه في المحاولة التالية — دون الحاجة لإعادة تدريب أي أوزان، فقط عبر النص المُضاف للسياق (verbal reinforcement learning).

```python
"""
reflection_agent.py
تطبيق كامل لنمط Reflexion: توليد محاولة → تقييم → نقد ذاتي → محاولة محسّنة.
"""
from dataclasses import dataclass, field


@dataclass
class Attempt:
    attempt_number: int
    output: str
    passed_evaluation: bool
    critique: str | None = None


@dataclass
class ReflexionState:
    task: str
    attempts: list[Attempt] = field(default_factory=list)
    lessons_learned: list[str] = field(default_factory=list)


def simulated_generator_llm(task: str, lessons: list[str]) -> str:
    """
    محاكاة: توليد محاولة حل للمهمة، مع الاستفادة من الدروس السابقة
    إن وُجدت (تُضاف كجزء من الـ prompt في التطبيق الحقيقي).
    """
    if not lessons:
        return "def is_prime(n):\n    for i in range(2, n):\n        if n % i == 0:\n            return False\n    return True"

    if "بطيء" in " ".join(lessons):
        return (
            "def is_prime(n):\n"
            "    if n < 2:\n        return False\n"
            "    for i in range(2, int(n ** 0.5) + 1):\n"
            "        if n % i == 0:\n            return False\n"
            "    return True"
        )
    return "def is_prime(n): return n > 1"


def simulated_evaluator(output: str) -> tuple[bool, str | None]:
    """
    محاكاة تقييم: تحقق هل الحل يحتوي على تحسين الجذر التربيعي
    (معيار بسيط لأغراض العرض التعليمي فقط؛ في الواقع هذا يكون
    اختبار وحدات فعلي + تحليل أداء حقيقي).
    """
    if "** 0.5" in output or "sqrt" in output:
        return True, None
    return False, (
        "الحل يفحص كل الأعداد حتى n بدلاً من التوقف عند الجذر التربيعي، "
        "مما يجعله بطيء جدًا للأعداد الكبيرة (تعقيد O(n) بدل O(√n))."
    )


class ReflexionAgent:
    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts

    def run(self, task: str) -> ReflexionState:
        state = ReflexionState(task=task)

        for attempt_num in range(1, self.max_attempts + 1):
            output = simulated_generator_llm(task, state.lessons_learned)
            passed, critique = simulated_evaluator(output)

            attempt = Attempt(
                attempt_number=attempt_num,
                output=output,
                passed_evaluation=passed,
                critique=critique,
            )
            state.attempts.append(attempt)

            print(f"\n--- المحاولة {attempt_num} ---")
            print(f"الناتج:\n{output}")
            print(f"النتيجة: {'✅ نجح' if passed else '❌ يحتاج تحسين'}")

            if passed:
                print("🎉 تم الوصول لحل مُرضٍ، إيقاف الحلقة.")
                break

            if critique:
                state.lessons_learned.append(critique)
                print(f"📝 درس مُستخلص: {critique}")

        return state


# تشغيل المثال
agent = ReflexionAgent(max_attempts=3)
final_state = agent.run("اكتب دالة بايثون فعّالة للتحقق من كون العدد أوليًا")
```

**الناتج المتوقع**: المحاولة الأولى تفشل التقييم (حل بطيء)، يُستخلص درس، المحاولة الثانية تنجح لأنها تستفيد من الدرس النصي المُضاف للسياق. هذا بالضبط جوهر Reflexion: **تعلّم فوري عبر اللغة الطبيعية، بدون أي تحديث لأوزان النموذج**.

#### 🟪 صندوق تعمّق: LATS — دمج البحث الشجري مع Reflexion

تطوير متقدم يجمع بين أفكار MCTS (Monte Carlo Tree Search، الذي رأيناه في فصل الاستدلال) ونمط Reflexion، يُسمى **LATS** (Language Agent Tree Search, Zhou et al., 2023). بدلًا من محاولة واحدة تلو الأخرى بشكل خطي، LATS يستكشف **عدة مسارات محتملة بالتوازي** على شكل شجرة، يقيّم كل مسار بواسطة نموذج تقييم (value function مبنية على LLM)، يوسّع أكثر المسارات الواعدة (مثل UCB في MCTS الكلاسيكي)، ويطبّق Reflexion على الفروع الفاشلة لتوجيه الاستكشاف بعيدًا عنها في المرات القادمة. هذا النمط حقق نتائج قوية جدًا على معايير مثل WebShop وHotPotQA، لكنه أكثر تكلفة بكثير من Reflexion الخطي البسيط — مثال كلاسيكي على المقايضة بين الجودة والتكلفة في تصميم الوكلاء.

### 3.4 تنسيق متعدد الوكلاء (Multi-Agent Orchestration)

#### 🟢 الحدس

عندما تكبر المهمة (مثلًا: "ابحث عن شركة معينة، حلل تقاريرها المالية، قارنها بمنافسيها، واكتب تقريرًا استثماريًا")، تصبح محاولة جعل **وكيل واحد** يفعل كل شيء مرهقة ومُعرَّضة للخطأ — تمامًا كما أن شركة واحدة بموظف واحد "يفعل كل شيء" أقل كفاءة من فريق متخصصين. الحل: **فرّق المهمة على وكلاء متخصصين**، كل واحد له دور ضيق ومُحسَّن (prompt مخصص، أدوات مخصصة، وربما حتى نموذج لغوي مختلف الحجم حسب تعقيد مهمته الفرعية)، مع وكيل "مدير" (supervisor) ينسّق بينهم.

#### 🟡 الآلية والكود

```python
"""
multi_agent_orchestrator.py
نمط Supervisor: وكيل مدير يحلل المهمة، يوزّعها على وكلاء متخصصين،
يجمع النتائج، ويقرر إن كانت هناك حاجة لجولة تنسيق إضافية.
"""
from dataclasses import dataclass, field
from enum import Enum


class AgentRole(Enum):
    RESEARCHER = "researcher"
    FINANCIAL_ANALYST = "financial_analyst"
    WRITER = "writer"
    SUPERVISOR = "supervisor"


@dataclass
class SubTask:
    assigned_role: AgentRole
    instruction: str
    result: str | None = None


class SpecialistAgent:
    """وكيل متخصص بدور واحد ضيق ومحدد جيدًا"""

    def __init__(self, role: AgentRole, system_prompt: str):
        self.role = role
        self.system_prompt = system_prompt

    def execute(self, instruction: str, shared_context: str = "") -> str:
        """
        محاكاة تنفيذ المهمة الفرعية. في الواقع هذا استدعاء LLM حقيقي
        مع self.system_prompt كتوجيه ثابت للدور المتخصص.
        """
        if self.role == AgentRole.RESEARCHER:
            return (f"[بحث] تم جمع بيانات عن: {instruction}. "
                    f"الشركة تعمل في قطاع التكنولوجيا، إيرادات 2024: 4.2 مليار دولار.")
        elif self.role == AgentRole.FINANCIAL_ANALYST:
            return (f"[تحليل مالي] بناءً على السياق: {shared_context[:50]}... "
                    f"هامش الربح 18%، نمو سنوي 12%، أعلى من متوسط القطاع (8%).")
        elif self.role == AgentRole.WRITER:
            return (f"[تقرير نهائي] بناءً على كل التحليلات المُجمَّعة:\n"
                    f"الشركة تُظهر أداءً ماليًا قويًا يفوق متوسط القطاع، "
                    f"نوصي بمتابعة الاستثمار مع مراقبة ربع سنوية.")
        return "مهمة غير معروفة."


class SupervisorAgent:
    """الوكيل المنسّق: يحلل الهدف الكلي، يبني خطة توزيع المهام، يجمع النتائج"""

    def __init__(self, specialists: dict[AgentRole, SpecialistAgent]):
        self.specialists = specialists

    def decompose_goal(self, goal: str) -> list[SubTask]:
        """
        محاكاة: في الواقع، استدعاء LLM يحلل الهدف الكلي
        ويقرر أي الأدوار المتخصصة مطلوبة وبأي ترتيب.
        """
        return [
            SubTask(AgentRole.RESEARCHER, f"اجمع بيانات أساسية عن: {goal}"),
            SubTask(AgentRole.FINANCIAL_ANALYST, "حلل الأداء المالي بناءً على البيانات المجمّعة"),
            SubTask(AgentRole.WRITER, "اكتب تقريرًا استثماريًا نهائيًا متماسكًا"),
        ]

    def run(self, goal: str) -> str:
        subtasks = self.decompose_goal(goal)
        shared_context = ""

        print(f"🎯 الهدف الكلي: {goal}")
        print(f"📋 تم توزيع المهمة على {len(subtasks)} وكلاء متخصصين\n")

        for task in subtasks:
            specialist = self.specialists[task.assigned_role]
            print(f"▶️  تفعيل الوكيل: {task.assigned_role.value}")

            result = specialist.execute(task.instruction, shared_context)
            task.result = result
            shared_context += f"\n{result}"

            print(f"   الناتج: {result}\n")

        final_report = subtasks[-1].result
        return final_report


# تشغيل المثال الكامل
specialists = {
    AgentRole.RESEARCHER: SpecialistAgent(
        AgentRole.RESEARCHER, "أنت باحث متخصص في جمع البيانات الأولية بدقة."
    ),
    AgentRole.FINANCIAL_ANALYST: SpecialistAgent(
        AgentRole.FINANCIAL_ANALYST, "أنت محلل مالي متخصص في تقييم الأداء المالي للشركات."
    ),
    AgentRole.WRITER: SpecialistAgent(
        AgentRole.WRITER, "أنت كاتب تقارير استثمارية محترف وموجز."
    ),
}

supervisor = SupervisorAgent(specialists)
final_output = supervisor.run("شركة تقنية ناشئة في قطاع الذكاء الاصطناعي")

print("=" * 60)
print("التقرير النهائي:")
print(final_output)
```

**لماذا هذا النمط فعّال؟** كل وكيل متخصص لديه system prompt ضيق ومحسّن تمامًا لمهمته (أقل غموضًا، أقل احتمالية للانحراف)، ويمكن استخدام نماذج مختلفة الحجم حسب التعقيد (مثلًا: وكيل البحث يستخدم نموذجًا سريعًا ورخيصًا، بينما وكيل الكتابة النهائية يستخدم نموذجًا أقوى وأغلى) — وهو تطبيق مباشر لمفهوم **Model Cascading** الذي رأيناه في فصل هندسة التكلفة (الفصل 64).

---

## 4. مثال محلول End-to-End: وكيل بحث أكاديمي مستقل كامل

لنبني نظامًا متكاملاً يجمع كل الأنماط السابقة: تخطيط، تنفيذ أدوات، مراجعة ذاتية، وتنسيق متعدد الوكلاء — لمهمة واقعية: **إعداد ملخص بحثي حول موضوع تقني معين**، مع التحقق من جودة المخرجات قبل التسليم.

```python
"""
research_agent_system.py
نظام متكامل End-to-End: وكيل بحثي مستقل يجمع
Plan-and-Execute + أدوات + Reflexion + تقرير نهائي منظم.

جميع استدعاءات "النموذج اللغوي" والأدوات هنا محاكاة تعليمية واضحة؛
البنية والمنطق قابلان للتوصيل المباشر بأي LLM API حقيقي.
"""
from dataclasses import dataclass, field
from enum import Enum
import json


# ---------- طبقة الأدوات ----------

def search_papers_tool(topic: str) -> str:
    """محاكاة بحث في قاعدة بيانات أوراق بحثية (مثل arXiv API)"""
    fake_db = {
        "ring attention": [
            "Liu et al. 2023 - Ring Attention with Blockwise Transformers",
            "Brandon et al. 2023 - Striped Attention",
        ],
        "test-time compute": [
            "Snell et al. 2024 - Scaling LLM Test-Time Compute Optimally",
            "DeepSeek-AI 2025 - DeepSeek-R1",
        ],
    }
    results = fake_db.get(topic.lower(), ["لا توجد نتائج مباشرة لهذا الموضوع"])
    return json.dumps(results, ensure_ascii=False)


def extract_key_findings_tool(papers_json: str) -> str:
    """محاكاة استخلاص النقاط الرئيسية من قائمة أوراق بحثية"""
    papers = json.loads(papers_json)
    if not papers or papers[0] == "لا توجد نتائج مباشرة لهذا الموضوع":
        return "لا توجد نتائج كافية لاستخلاص نتائج رئيسية."
    return f"تم استخلاص {len(papers)} نتيجة رئيسية من الأوراق المُسترجعة بنجاح."


def draft_summary_tool(findings: str, topic: str, include_citations: bool = False) -> str:
    """محاكاة صياغة ملخص نهائي، مع خيار تضمين الاستشهادات أو عدمه"""
    base = f"ملخص حول '{topic}': {findings}"
    if include_citations:
        base += " [تتضمن النسخة هذه استشهادات مرجعية كاملة لكل نتيجة.]"
    return base


# ---------- طبقة التقييم الذاتي (Reflexion) ----------

@dataclass
class QualityCheckResult:
    passed: bool
    issues: list[str] = field(default_factory=list)


def evaluate_summary_quality(summary: str) -> QualityCheckResult:
    """
    محاكاة تقييم جودة: نتحقق من معيارين بسيطين
    (في الواقع، هذا قد يكون استدعاء LLM-as-judge كما في فصل التقييم).
    """
    issues = []
    if "استشهادات" not in summary:
        issues.append("الملخص لا يتضمن استشهادات مرجعية، وهو مطلوب لملخص أكاديمي.")
    if len(summary) < 30:
        issues.append("الملخص قصير جدًا وغير كافٍ.")

    return QualityCheckResult(passed=len(issues) == 0, issues=issues)


# ---------- الوكيل المتكامل ----------

class AutonomousResearchAgent:
    def __init__(self, max_reflection_attempts: int = 2):
        self.max_reflection_attempts = max_reflection_attempts
        self.execution_trace: list[str] = []

    def _log(self, message: str):
        self.execution_trace.append(message)
        print(message)

    def run(self, topic: str) -> str:
        self._log(f"🎯 بدء مهمة البحث حول: '{topic}'")

        # ----- المرحلة 1: التخطيط (مُبسَّط لثلاث خطوات ثابتة لهذا المثال) -----
        self._log("📋 الخطة: (1) بحث الأوراق (2) استخلاص النتائج (3) صياغة ملخص")

        # ----- المرحلة 2: التنفيذ -----
        papers_json = search_papers_tool(topic)
        self._log(f"🔍 نتائج البحث: {papers_json}")

        findings = extract_key_findings_tool(papers_json)
        self._log(f"🧩 النتائج المُستخلصة: {findings}")

        include_citations = False
        attempt = 0
        final_summary = ""

        # ----- المرحلة 3: التنفيذ + المراجعة الذاتية (Reflexion Loop) -----
        while attempt <= self.max_reflection_attempts:
            summary = draft_summary_tool(findings, topic, include_citations=include_citations)
            self._log(f"\n--- محاولة صياغة رقم {attempt + 1} ---")
            self._log(f"📝 المسودة: {summary}")

            quality = evaluate_summary_quality(summary)

            if quality.passed:
                self._log("✅ اجتاز الملخص فحص الجودة.")
                final_summary = summary
                break

            self._log(f"⚠️ مشاكل اكتُشفت: {quality.issues}")

            # تطبيق "الدرس المستفاد" على المحاولة القادمة
            if any("استشهادات" in issue for issue in quality.issues):
                include_citations = True
                self._log("📝 درس مُستخلص: سيُضاف دعم استشهادات في المحاولة القادمة.")

            attempt += 1
            final_summary = summary  # الاحتفاظ بآخر مسودة حتى لو لم تجتز الفحص بالكامل

        if attempt > self.max_reflection_attempts:
            self._log("🛑 تجاوزنا الحد الأقصى لمحاولات التحسين الذاتي. "
                       "تسليم أفضل نسخة متاحة مع تنبيه بوجود قيود.")

        self._log(f"\n🎉 التسليم النهائي:\n{final_summary}")
        return final_summary


# تشغيل النظام الكامل
agent = AutonomousResearchAgent(max_reflection_attempts=2)
result = agent.run("test-time compute")
```

**ماذا تعلّمنا من هذا المثال المتكامل؟** الوكيل مرّ بدورة كاملة: خطط → نفّذ أدوات → قيّم مخرجاته ذاتيًا → اكتشف نقصًا (غياب الاستشهادات) → صحّح نفسه دون أي تدخل بشري → سلّم نتيجة أفضل. هذه بالضبط البنية التي تفصل بين "chatbot يستدعي أداة مرة واحدة" وبين "وكيل مستقل حقيقي".

---

## 5. 💡 نصائح وحيل من خبرة عملية

- **ابدأ بأضيق استقلالية ممكنة ووسّعها تدريجيًا**: لا تمنح الوكيل صلاحية "افعل أي شيء" من اليوم الأول. ابدأ بقائمة أدوات محدودة جدًا وآمنة (بحث للقراءة فقط)، راقب سلوكه، ثم وسّع الصلاحيات (كتابة، دفع، إرسال) فقط بعد ثقة مُثبتة بالبيانات.

- **ضع "ميزانية استقلالية" صارمة**: حدّد عدد خطوات أقصى (max_steps)، عدد محاولات إعادة تخطيط أقصى، وميزانية تكلفة بالدولار لكل مهمة. بدون هذه الحدود، وكيل عالق في حلقة فشل متكرر قد يستهلك آلاف الدولارات قبل أن يلاحظ أحد.

- **صمّم نقاط Human-in-the-Loop عند الأفعال التي لا يمكن التراجع عنها**: أي فعل بحجم "إرسال بريد"، "تنفيذ دفعة مالية"، "حذف بيانات" يجب أن يتوقف الوكيل قبله وينتظر تأكيدًا بشريًا صريحًا، بغض النظر عن مدى "ثقته" في قراره.

- **سجّل كل شيء (execution trace)**: كل قرار، كل استدعاء أداة، كل نتيجة — سجّلها بالكامل. عندما يفشل وكيل مستقل، السجل الكامل هو الطريقة الوحيدة لفهم "أين انحرف" (نفس فلسفة Observability من الفصل 62، لكن أكثر إلحاحًا هنا لأن القرارات متسلسلة ومعقدة).

- **اختر النمط حسب شكل المهمة وليس "لأنه الأحدث"**: مهمة ذات بنية تسلسلية واضحة (ثابتة الخطوات) $\to ReWOO$ (أرخص). مهمة غامضة تحتاج تكيفًا مستمرًا $\to ReAct$ أو Plan-and-Execute مع إعادة تخطيط. مهمة كبيرة متعددة التخصصات → Multi-Agent.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| # | الخطأ | لماذا يحدث | كيف تتجنبه |
|---|-------|-------------|------------|
| 1 | حلقات لا نهائية (infinite loops) | الوكيل يحاول نفس الفعل الفاشل مرارًا دون تغيير الاستراتيجية | ضع حدًا أقصى صارمًا لعدد المحاولات/الخطوات، واكتشف الأنماط المتكررة (نفس الفعل بنفس المعطيات) لإيقافها فورًا |
| 2 | منح صلاحيات واسعة جدًا من البداية | الرغبة في "تجربة كل شيء" دون تدرج | ابدأ بأدوات للقراءة فقط، وسّع بعد اختبار موثوق |
| 3 | تجاهل تكلفة إعادة إرسال السياق في ReAct الطويل | عدم إدراك أن كل استدعاء LLM يُعيد إرسال كامل التاريخ | استخدم تلخيص دوري للسياق أو انتقل لنمط ReWOO للمهام التسلسلية |
| 4 | الثقة الكاملة في النتيجة النهائية للوكيل بدون تحقق | الافتراض أن "الوكيل أكمل الخطوات = النتيجة صحيحة" | أضف دائمًا خطوة تحقق (verification step) منفصلة، أو مراجعة بشرية للمخرجات الحرجة |
| 5 | عدم التعامل مع فشل الأدوات الجزئي | افتراض أن كل استدعاء API سينجح دائمًا | صمّم معالجة أخطاء صريحة لكل أداة، مع استراتيجية إعادة محاولة أو تخطيط بديل |

---

## 7. ⚖️ جدول مقارنة: أنماط الوكلاء المستقلين

| المعيار | ReAct | Plan-and-Execute | ReWOO | Multi-Agent (Supervisor) |
|---|---|---|---|---|
| **عدد استدعاءات LLM** | مرتفع (≈ عدد الخطوات) | متوسط (تخطيط + تنفيذ لكل خطوة) | منخفض ثابت (2 عادة) | مرتفع (استدعاء لكل وكيل متخصص) |
| **المرونة أثناء التنفيذ** | عالية جدًا | متوسطة (إعادة تخطيط عند الحاجة) | منخفضة (خطة ثابتة) | عالية (كل وكيل يتكيف ضمن نطاقه) |
| **مناسب لمهام غامضة/غير مؤكدة** | ✅ ممتاز | ✅ جيد | ❌ ضعيف | ✅ جيد |
| **مناسب لمهام تسلسلية واضحة** | متوسط (مكلف) | ✅ جيد | ✅ ممتاز (الأرخص) | عادة مبالغ فيه |
| **سهولة التصحيح والتتبع** | متوسطة | ✅ عالية (خطة واضحة منفصلة) | ✅ عالية | متوسطة (تتبع عبر وكلاء متعددين) |
| **مناسب لمهام متعددة التخصصات** | ❌ ضعيف | متوسط | ❌ ضعيف | ✅ ممتاز |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل حددت حدًا أقصى صارمًا لعدد الخطوات ومحاولات إعادة التخطيط لكل مهمة؟
- [ ] هل حددت ميزانية تكلفة قصوى (بالدولار أو بعدد التوكنز) لكل مهمة مستقلة؟
- [ ] هل صممت نقاط Human-in-the-Loop واضحة لأي فعل لا يمكن التراجع عنه؟
- [ ] هل تُسجَّل كل خطوة واستدعاء أداة في سجل تتبّع كامل (execution trace)؟
- [ ] هل تختبر أدوات الوكيل لفشل جزئي (timeout، خطأ API) وليس فقط المسار السعيد؟
- [ ] هل اخترت نمط التنسيق (ReAct/Plan-and-Execute/ReWOO/Multi-Agent) بناءً على شكل المهمة الفعلي؟
- [ ] هل هناك خطوة تحقق (verification) منفصلة قبل تسليم أي نتيجة حرجة؟
- [ ] هل قِستَ معدل إنجاز المهمة (task success rate) على معيار واقعي قبل الإطلاق في الإنتاج؟

---

## 9. 🎯 أسئلة مقابلات

**السؤال 1: ما الفرق الجوهري بين ReAct وPlan-and-Execute، ومتى تختار كلًا منهما؟**

الإجابة النموذجية: في ReAct، النموذج يفكر في خطوة واحدة فقط في كل مرة، ينفذها، يلاحظ النتيجة، ثم يقرر الخطوة التالية بناءً على تلك الملاحظة — وهذا يمنحه مرونة عالية جدًا للتكيف مع مفاجآت أثناء التنفيذ، لكنه قد يعاني من "قصر النظر" في المهام الطويلة لأن النموذج لا يرى صورة شاملة للخطة الكاملة في كل مرة. في Plan-and-Execute، يُنشئ النموذج خطة كاملة مسبقًا بكل خطواتها، ثم تُنفَّذ الخطوات تباعًا، مع إمكانية إعادة التخطيط فقط عند فشل خطوة. أختار ReAct للمهام شديدة الغموض وعدم اليقين حيث كل نتيجة تغيّر المسار جوهريًا (مثل تصفح ويب استكشافي)، وأختار Plan-and-Execute للمهام ذات بنية أوضح نسبيًا حيث رؤية الخطة الكاملة مسبقًا تحسّن الاتساق وتقلل تكلفة إعادة إرسال السياق في كل خطوة.

**السؤال 2: اشرح نمط ReWOO ولماذا هو أرخص من ReAct، وما هي قيوده؟**

الإجابة النموذجية: ReWOO يفصل العملية لثلاث مراحل منفصلة: Planner يُنتج خطة رمزية كاملة مرة واحدة (باستخدام متغيرات placeholder للنتائج المستقبلية مثل #E1، #E2)، Worker ينفّذ كل الأدوات فعليًا ويستبدل المتغيرات بالقيم الحقيقية بدون أي استدعاء LLM إضافي، وSolver يأخذ كل النتائج المُجمَّعة في استدعاء LLM أخير واحد لإنتاج الإجابة النهائية. هذا يعني أن عدد استدعاءات LLM ثابت تقريبًا (استدعاءان) بغض النظر عن عدد خطوات التنفيذ، بعكس ReAct حيث كل خطوة تتطلب استدعاء LLM جديدًا مع سياق متراكم. القيد الأساسي: لأن الخطة تُبنى مسبقًا بدون رؤية أي نتيجة فعلية، فإن ReWOO لا يستطيع التكيف بمرونة إذا جاءت نتيجة وسيطة غير متوقعة تتطلب تغيير المسار بالكامل — وهو مناسب فقط للمهام ذات بنية تسلسلية يمكن التنبؤ بها نسبيًا.

**السؤال 3: ما هو نمط Reflexion، وكيف "يتعلم" الوكيل بدون تحديث أي أوزان؟**

الإجابة النموذجية: Reflexion يضيف حلقة مراجعة ذاتية بعد كل محاولة فاشلة أو غير مُرضية: نموذج تقييم (قد يكون نفس النموذج أو نموذج ناقد منفصل) يحلّل سبب الفشل ويولّد "درسًا" نصيًا واضحًا بلغة طبيعية يصف ما حدث خطأً ولماذا. هذا الدرس يُضاف إلى السياق (الذاكرة العاملة) للمحاولة التالية، بحيث يرى النموذج في مرته القادمة هذا الدرس ضمن الـ prompt ويُعدّل سلوكه بناءً عليه. لا يحدث أي تحديث فعلي لأوزان النموذج — التعلّم بالكامل يحدث عبر إضافة نص توجيهي للسياق، وهو ما يُسمى أحيانًا "verbal reinforcement learning"، وهو فعّال جدًا لأنه فوري (لا يتطلب بيانات تدريب أو GPU إضافية) لكنه محدود بحجم نافذة السياق ولا يُراكم المعرفة عبر جلسات مختلفة ما لم تُخزَّن الدروس في ذاكرة طويلة المدى خارجية.

**السؤال 4: لماذا نحتاج أحيانًا لتصميم نظام متعدد الوكلاء بدلًا من وكيل واحد قوي؟**

الإجابة النموذجية: وكيل واحد "يفعل كل شيء" يواجه عدة مشاكل عند تعقّد المهمة: أولًا، الـ system prompt يصبح طويلًا ومتناقض الأهداف (محاولة تغطية أدوار بحث وتحليل وكتابة معًا تُضعف الأداء في كل دور مقارنة بـ prompt متخصص). ثانيًا، صعوبة استخدام نماذج بأحجام مختلفة حسب تعقيد كل مهمة فرعية (مثلًا استخدام نموذج صغير رخيص للبحث البسيط، ونموذج كبير للتحليل المعقد) — وهو أمر طبيعي في نظام متعدد الوكلاء لكن مستحيل في وكيل واحد. ثالثًا، صعوبة التتبع والتصحيح: عندما يفشل وكيل واحد ضخم، يصعب تحديد "أي جزء من تفكيره" كان المشكلة، بينما في نظام متعدد الوكلاء، فشل وكيل متخصص واحد يُحدَّد ويُصحَّح بمعزل عن البقية. المقايضة: تكلفة تنسيق أعلى (استدعاءات LLM أكثر) وتعقيد هندسي أكبر في بناء آلية التواصل بين الوكلاء.

**السؤال 5: ما هي أهم اعتبارات الأمان عند منح وكيل مستقل صلاحية تنفيذ أفعال حقيقية (مثل الدفع أو إرسال بريد)؟**

الإجابة النموذجية: أهم اعتبار هو مبدأ **عدم القابلية للتراجع** (irreversibility): أي فعل لا يمكن التراجع عنه بسهولة (دفعة مالية، حذف بيانات، إرسال رسالة لعميل) يجب أن يتضمن نقطة توقف إلزامية (Human-in-the-Loop) ينتظر فيها الوكيل تأكيدًا بشريًا صريحًا قبل المتابعة، بغض النظر عن مستوى "ثقة" النموذج في قراره. ثانيًا، يجب وضع حدود صارمة وقابلة للقياس (guardrails) على نطاق الصلاحيات — مثلًا سقف مالي أقصى لكل معاملة يمكن للوكيل تنفيذها بدون موافقة. ثالثًا، سجل تتبع كامل (audit trail) لكل قرار وفعل، ضروري للمساءلة والتصحيح اللاحق. رابعًا، اختبار الوكيل على سيناريوهات "خصومية" (adversarial) تحاول خداعه لتنفيذ أفعال غير مقصودة (نفس مفهوم Prompt Injection من فصل الأمان)، خاصة إذا كان الوكيل يتفاعل مع محتوى خارجي غير موثوق (صفحات ويب، بريد إلكتروني).

---

## 10. 🧪 تمرين عملي

**المشروع المصغّر: وكيل مستقل لإدارة قائمة مهام ديناميكية**

**الهدف**: بناء وكيل يأخذ هدفًا عامًا من المستخدم (مثلًا: "جهّز خطة لإطلاق منتج تقني جديد خلال شهر")، يفكّكه لمهام فرعية، ينفذها باستخدام أدوات محاكاة (تقويم، قائمة مهام، تذكيرات)، ويتعامل مع تغييرات ديناميكية (مثلًا: مهمة فجأة تتطلب موافقة طرف ثالث غير متاح، فيحتاج الوكيل لإعادة الجدولة).

**المتطلبات**:
1. استخدم بنية `PlanAndExecuteAgent` المُقدَّمة كأساس.
2. أضف أداتين جديدتين: `add_calendar_event` و`check_team_availability` (محاكاة بسيطة تُرجع توفرًا عشوائيًا).
3. نفّذ منطق إعادة تخطيط فعلي: إذا كانت `check_team_availability` تُرجع "غير متاح"، يجب أن يبحث الوكيل عن موعد بديل تلقائيًا (وليس التوقف فقط).
4. أضف خطوة تحقق نهائية (verification step) تراجع أن كل المهام الفرعية مجدولة فعليًا قبل الإعلان عن اكتمال الخطة.

**تحدٍّ إضافي**:
- حوّل النظام لنمط Multi-Agent: وكيل "منسّق المشروع" (Supervisor) يوزّع المهام على وكيل "مسؤول الجدولة" ووكيل "مسؤول الموارد" ووكيل "كاتب التقرير النهائي"، وقارن عدد استدعاءات LLM والتعقيد الهندسي بين النسختين (وكيل واحد مقابل متعدد الوكلاء) لنفس المهمة بالضبط. هل التعقيد الإضافي يستحق ذلك لهذا الحجم من المهمة تحديدًا؟ لماذا؟

---

## 11. 🔗 الجسر للفصل التالي

رأينا في هذا الفصل كيف تُبنى الاستقلالية عبر التخطيط، الأدوات، المراجعة الذاتية، وتنسيق فرق من الوكلاء — لكن كل هذه القوة تأتي بثمن حسابي: كل خطوة تفكير، كل استدعاء أداة، كل وكيل متخصص إضافي يعني استدعاءً آخر لنموذج لغوي ضخم، وبالتالي تكلفة وزمن استجابة أعلى. هذا يطرح سؤالًا عمليًا ملحًا: هل تحتاج فعلًا نموذجًا بمليارات المعاملات لتنفيذ مهمة فرعية بسيطة مثل "استخرج التاريخ من هذا النص" ضمن سلسلة الوكيل؟ الإجابة غالبًا لا — وهنا يبرز اتجاه بحثي متنامٍ بسرعة: النماذج اللغوية الصغيرة (Small Language Models - SLMs) المُحسَّنة بعناية فائقة لتؤدي مهامًا محددة بكفاءة عالية وتكلفة زهيدة، أحيانًا منافِسة لنماذج أكبر بعشرات المرات. هذا بالضبط موضوع الفصل القادم: **الفصل 68 — الكفاءة كاتجاه بحثي: SLMs (Phi, Gemma, Qwen-Small)**.

---

## 12. 📚 مراجع للتعمّق

1. Yao, S. et al. — "ReAct: Synergizing Reasoning and Acting in Language Models" (arXiv:2210.03629, 2022)
2. Xu, B. et al. — "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models" (arXiv:2305.18323, 2023)
3. Shinn, N. et al. — "Reflexion: Language Agents with Verbal Reinforcement Learning" (arXiv:2303.11366, 2023)
4. Zhou, A. et al. — "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models" (arXiv:2310.04406, 2023)
5. Wang, L. et al. — "A Survey on Large Language Model based Autonomous Agents" (arXiv:2308.11432, 2023)
6. Wu, Q. et al. (Microsoft) — "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (arXiv:2308.08155, 2023)
7. LangChain Documentation — "LangGraph: Building Stateful Multi-Actor Applications" (https://langchain-ai.github.io/langgraph/)
8. Zhou, S. et al. — "WebArena: A Realistic Web Environment for Building Autonomous Agents" (arXiv:2307.13854, 2023)

================================================================================================================================================

---

- **تجربة Python:** [`chapter_67.py`](../../../book_code/examples/chapters/chapter_67.py)
- **دفتر تفاعلي:** [`chapter_67.ipynb`](../../../book_code/notebooks/chapters/chapter_67.ipynb)
