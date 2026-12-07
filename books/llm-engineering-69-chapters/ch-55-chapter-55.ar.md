# <span class="chapter-number">55 / 69</span> الفصل 55: بناء وكلاء ذكيين (AI Agents) {#chapter-55 .chapter-title}

![خريطة الفصل 55: الفصل 55: بناء وكلاء ذكيين (AI Agents)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-55.svg){.mind-map}

![مخطط مفاهيم الفصل 55: الفصل 55: بناء وكلاء ذكيين (AI Agents)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-55.svg){.concept-diagram}

## الجزء 10: التطبيقات العملية والوكلاء

---

> *"ماذا لو توقّف LLM عن كونه مجرد 'صندوق يُجيب على الأسئلة'، وأصبح كيانًا يُفكّر، يُخطّط، يستخدم أدوات حقيقية، ويُصحّح أخطاءه بنفسه؟ هذا بالضبط هو الانتقال من 'نموذج لغوي' إلى 'وكيل ذكي' — وهو، وفق كل التوقعات الصناعية الحالية، الاتجاه الأهم في هندسة LLM للسنوات القادمة."*

---

## 1️⃣ لماذا يهمّك هذا؟ 🎯

تخيّل أنك تسأل مساعدك الذكي: "احجز لي رحلة طيران إلى دبي الأسبوع القادم بسعر أقل من 2000 ريال، وأرسل لي تأكيد الحجز على الإيميل." هذا الطلب البسيط ظاهريًا يتطلب من النظام أن:

1. **يفهم** الطلب ويُفكّك إلى خطوات فرعية (متى بالضبط "الأسبوع القادم"؟).
2. **يبحث** فعليًا في مواقع حجز الطيران (استدعاء API خارجي).
3. **يُقارن** الأسعار ويُطبّق شرط "أقل من 2000 ريال" (منطق واستنتاج).
4. **يتخذ قرار** الحجز الفعلي (تنفيذ إجراء له أثر حقيقي في العالم).
5. **يُرسل إيميلًا** (استدعاء أداة أخرى مختلفة تمامًا).

لا يوجد LLM واحد، مهما كان ذكيًا، يستطيع فعل هذا من مجرد "توليد نص". ما نحتاجه هو **بنية هندسية** تُحوّل LLM من "مولّد نصوص" إلى "منفّذ مهام" قادر على التفاعل مع العالم الخارجي عبر حلقة من التفكير والفعل. هذه البنية اسمها **AI Agent**.

هذا الفصل هو نقطة التحوّل الكبرى في الكتاب: من هنا فصاعدًا، لم نعد نتحدث عن "نموذج يُجيب على سؤال"، بل عن **نظام متكامل يتخذ قرارات ويُنفّذها**. وفي سوق العمل اليوم، مصطلح **"Agentic AI"** أصبح من أكثر المصطلحات طلبًا في إعلانات الوظائف التقنية — لأن كل شركة تريد الانتقال من "Chatbot يُجيب" إلى "Agent يُنجز".

---


**الفكرة الجوهرية:**

> **Agent = LLM + حلقة تكرارية + أدوات خارجية + ذاكرة.** الفرق الجوهري بين "LLM عادي" و"Agent" هو أن الـ Agent **لا يُجيب مرة واحدة**، بل **يُفكّر، يتصرّف، يُلاحظ النتيجة، ويُكرر** حتى يحل المشكلة بالكامل — تمامًا كما يفعل الإنسان عند حل مهمة معقدة متعددة الخطوات.

---

## 3️⃣ الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 طبقة الحدس (Intuition Layer)

تخيّل محققًا بوليسيًا يحل قضية غامضة. هو لا يُصدر حكمًا فوريًا من معلوماته الحالية فقط. بدلًا من ذلك، يمرّ بحلقة متكررة:

1. **يُفكّر**: "أحتاج معرفة أين كان المشتبه به الليلة الماضية."
2. **يتصرّف**: يذهب ويستجوب شاهدًا، أو يفحص كاميرات المراقبة.
3. **يُلاحظ**: يحصل على معلومة جديدة ("كان في المقهى الساعة 9").
4. **يُفكّر مجددًا**: "إذن أحتاج التحقق من سجلات المقهى."
5... وهكذا حتى تكتمل الصورة ويصل لحل القضية.

هذا بالضبط نمط **ReAct (Reasoning + Acting)** الذي اقترحته Google Research عام 2022 — وهو الأساس الذي تُبنى عليه كل أطر الـ Agents الحديثة (LangChain، LangGraph، CrewAI). الفكرة الثورية البسيطة: **اجعل LLM "يُفكّر بصوت عالٍ" (Chain-of-Thought) قبل كل فعل، ثم يُنفّذ الفعل، ثم يقرأ النتيجة، ثم يُكرر.**

### 🟡 طبقة الآلية (Mechanics Layer)

#### أ) نمط ReAct — الصياغة الرياضية والمنطقية

في كل خطوة t من الحلقة، النموذج يُولّد ثلاثيّة:


> **(Thought₍t₎, Action₍t₎, Action\_Input₍t₎) = LLM(Task, History₍1:t − 1₎)**


حيث History تتراكم عبر الخطوات:


> **History₍t₎ = History₍t − 1₎⊕(Thought₍t₎, Action₍t₎, Observation₍t₎)**


و Observation₍t₎ هي نتيجة تنفيذ Action₍t₎ فعليًا (استدعاء دالة، بحث ويب، حساب رياضي...). الحلقة تتوقف عندما يُولّد النموذج إجراء خاصًا اسمه `Finish` أو `Final Answer`.

**🟪 صندوق التعمّق: لماذا "التفكير بصوت عالٍ" (Thought) يُحسّن الأداء فعليًا؟**

> هذا ليس مجرد "زخرفة" نصية. أثبتت أبحاث Chain-of-Thought (التي سنتعمّق بها أكثر في الفصل 65 عن نماذج الاستدلال) أن إجبار النموذج على توليد خطوات تفكير **صريحة ومكتوبة** قبل اتخاذ القرار يُحسّن جودة القرار نفسه بشكل كبير، لأن النموذج "يُخصص" المزيد من حسابات الـ Forward Pass (ضمنيًا عبر توليد المزيد من الـ Tokens) للمشكلة، بدلًا من القفز مباشرة لإجابة قد تكون متسرّعة. هذا ما يُسمى أحيانًا **"Test-Time Compute"** — سنتعمّق في هذا المفهوم بشكل كامل في الفصل 65.

#### ب) Function Calling — الآلية التقنية الفعلية

السؤال العملي: كيف "يستدعي" LLM فعليًا دالة Python حقيقية؟ الجواب: **لا يستدعيها مباشرة**. بدلًا من ذلك، يُولّد **نصًا منظّمًا بصيغة JSON** يصف أي دالة يريد استدعاءها وبأي معاملات، ثم **كودك أنت** (وليس النموذج) يقرأ هذا الـ JSON وينفّذ الاستدعاء الفعلي.

الآلية الكاملة:


> **LLM(query, available\_tools) → {"function":name, "arguments":{…}}**


```
المستخدم: "كم درجة الحرارة في الرياض الآن؟"
                    │
                    ▼
النموذج يُولّد: {"function": "get_weather", "arguments": {"city": "الرياض"}}
                    │
                    ▼
كودك يُنفّذ: get_weather(city="الرياض") → "32°C"
                    │
                    ▼
النتيجة تُعاد للنموذج كـ Observation
                    │
                    ▼
النموذج يُولّد الإجابة النهائية: "درجة الحرارة في الرياض حاليًا 32 درجة مئوية"
```

**هذا يعني أن "Function Calling" هو في جوهره مهارة تصنيف وتوليد JSON مُقيَّد**، يتعلمها النموذج عبر Fine-tuning خاص (كما في GPT-4، Claude، وLlama 3) ليُنتج دائمًا مخرجات بصيغة JSON صالحة قابلة للتحليل البرمجي (Parsing).

### 🔴 كود كامل: من ReAct يدويًا إلى أطر الإنتاج الكاملة

#### الإعداد الأساسي

```python
# requirements.txt
# openai>=1.40.0
# langchain>=0.3.0
# langchain-openai>=0.2.0
# langgraph>=0.2.0
# crewai>=0.70.0
# duckduckgo-search>=6.0.0

import json
import re
from openai import OpenAI
from typing import Callable

client = OpenAI(api_key="sk-...")
```

---

#### 🟦 الجزء الأول: بناء حلقة ReAct يدويًا من الصفر (لفهم الآلية الحقيقية)

قبل استخدام أي إطار جاهز، من الضروري أن تفهم **ماذا يحدث خلف الكواليس فعليًا**.

```python
class SimpleReActAgent:
    """
    تطبيق ReAct يدوي بالكامل، بدون أي إطار خارجي،
    لفهم الآلية الداخلية الحقيقية قبل استخدام LangChain/CrewAI.
    """

    def __init__(self, llm_client: OpenAI, tools: dict[str, Callable], max_iterations: int = 5):
        self.client = llm_client
        self.tools = tools  # {"tool_name": callable_function}
        self.max_iterations = max_iterations

    def _build_system_prompt(self) -> str:
        tool_descriptions = "\n".join(
            f"- {name}: {func.__doc__}" for name, func in self.tools.items()
        )
        return f"""أنت وكيل ذكي يحل المهام عبر التفكير المتسلسل واستخدام الأدوات.

الأدوات المتاحة لك:
{tool_descriptions}

يجب أن تتبع الصيغة التالية بدقة في كل خطوة:
Thought: [تفكيرك في الخطوة التالية المطلوبة]
Action: [اسم الأداة المطلوب استخدامها، أو "Finish" إذا انتهيت]
Action Input: [المدخل المطلوب للأداة بصيغة JSON]

بعد كل Action، ستحصل على Observation تحتوي النتيجة الفعلية.
عندما تصل لإجابة نهائية كافية، استخدم Action: Finish مع الإجابة في Action Input.
"""

    def _parse_llm_output(self, text: str) -> dict:
        """تحليل مخرجات LLM لاستخراج Thought/Action/Action Input"""
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.+?)(?=Action Input:|$)", text, re.DOTALL)
        input_match = re.search(r"Action Input:\s*(.+?)$", text, re.DOTALL)

        return {
            "thought": thought_match.group(1).strip() if thought_match else "",
            "action": action_match.group(1).strip() if action_match else "",
            "action_input": input_match.group(1).strip() if input_match else "",
        }

    def run(self, task: str) -> str:
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": f"المهمة: {task}"}
        ]

        for iteration in range(self.max_iterations):
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.2,
            )
            llm_output = response.choices[0].message.content
            print(f"\n--- التكرار {iteration + 1} ---\n{llm_output}")

            parsed = self._parse_llm_output(llm_output)

            if parsed["action"].strip().lower() == "finish":
                return parsed["action_input"]

            # تنفيذ الأداة الفعلية
            tool_name = parsed["action"].strip()
            if tool_name not in self.tools:
                observation = f"خطأ: الأداة '{tool_name}' غير موجودة."
            else:
                try:
                    tool_args = json.loads(parsed["action_input"])
                    observation = str(self.tools[tool_name](**tool_args))
                except Exception as e:
                    observation = f"خطأ في تنفيذ الأداة: {str(e)}"

            print(f"🔍 Observation: {observation}")

            # إضافة السياق التراكمي للمحادثة
            messages.append({"role": "assistant", "content": llm_output})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return "⚠️ تجاوز الوكيل الحد الأقصى للتكرارات دون الوصول لإجابة نهائية."


# --- تعريف الأدوات ---
def search_flight_price(destination: str, date: str) -> str:
    """يبحث عن سعر رحلة طيران لوجهة معيّنة وتاريخ محدد"""
    # في الواقع: استدعاء API حقيقي لموقع حجز طيران
    mock_prices = {"دبي": 1850, "القاهرة": 950, "اسطنبول": 1200}
    price = mock_prices.get(destination, 2500)
    return f"سعر الرحلة إلى {destination} بتاريخ {date}: {price} ريال"

def calculator(expression: str) -> str:
    """يُجري عملية حسابية رياضية بسيطة"""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception:
        return "تعبير رياضي غير صالح"


# --- التشغيل ---
agent = SimpleReActAgent(
    llm_client=client,
    tools={"search_flight_price": search_flight_price, "calculator": calculator}
)

result = agent.run("ما هو سعر رحلة الطيران إلى دبي بتاريخ 2024-12-15، وإذا أضفنا رسوم مطار 150 ريال كم يصبح المجموع؟")
print(f"\n✅ الإجابة النهائية: {result}")
```

---

#### 🟨 الجزء الثاني: Function Calling الحقيقي عبر OpenAI API (الطريقة الإنتاجية الصحيحة)

في الإنتاج الفعلي، لا نعتمد على `regex parsing` هش كما فعلنا أعلاه، بل نستخدم **Function Calling API المدمج** الذي يُضمن إخراج JSON صالح دائمًا.

```python
import json

def get_weather(city: str) -> str:
    """دالة حقيقية تُستدعى فعليًا"""
    mock_weather = {"الرياض": "32°C، مشمس", "جدة": "35°C، رطب", "دبي": "38°C، حار جدًا"}
    return mock_weather.get(city, "بيانات الطقس غير متوفرة لهذه المدينة")


# تعريف الأداة بصيغة JSON Schema التي يفهمها النموذج
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "يُرجع حالة الطقس الحالية لمدينة معيّنة",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "اسم المدينة بالعربية"}
                },
                "required": ["city"]
            }
        }
    }
]

available_functions = {"get_weather": get_weather}


def run_function_calling_agent(user_query: str) -> str:
    messages = [{"role": "user", "content": user_query}]

    # الخطوة 1: النموذج يقرر إن كان يحتاج استدعاء دالة أم لا
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools_schema,
        tool_choice="auto",  # يُترك للنموذج القرار (أو "required" لإجباره)
    )

    response_message = response.choices[0].message
    tool_calls = response_message.tool_calls

    if not tool_calls:
        return response_message.content  # لم يحتج استدعاء أي أداة

    # الخطوة 2: تنفيذ كل استدعاء دالة طلبه النموذج فعليًا
    messages.append(response_message)

    for tool_call in tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)

        function_to_call = available_functions[function_name]
        function_result = function_to_call(**function_args)

        # إضافة نتيجة التنفيذ الفعلي إلى سياق المحادثة
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": function_name,
            "content": function_result,
        })

    # الخطوة 3: النموذج يُولّد إجابة نهائية بناءً على نتائج الأدوات
    final_response = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages
    )
    return final_response.choices[0].message.content


result = run_function_calling_agent("كيف الطقس في جدة اليوم؟")
print(result)
```

**💡 لاحظ الفرق الجوهري:** في النهج اليدوي (ReAct)، نعتمد على regex هشّ لاستخراج القرار من نص حر. في Function Calling API، النموذج **مُدرَّب خصيصًا** (عبر Fine-tuning من المزوّد) لإخراج JSON مُهيكَل مضمون الصحة — هذا أكثر موثوقية بكثير في الإنتاج.

---

#### 🟥 الجزء الثالث: LangGraph — تحكّم دقيق بتدفق القرار

LangChain's ReAct agents بسيطة لكن محدودة المرونة. **LangGraph** يُعامل الـ Agent كـ **رسم بياني للحالة (State Graph)**، مما يُتيح تحكمًا دقيقًا جدًا بمسار اتخاذ القرار — مفيد جدًا للوكلاء المعقدين.

```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from typing import TypedDict, Annotated
import operator

# --- تعريف حالة الـ Graph ---
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # تتراكم الرسائل عبر كل خطوة

# --- تعريف الأدوات بصيغة LangChain ---
@tool
def search_product_price(product_name: str) -> str:
    """يبحث عن سعر منتج معيّن في قاعدة بيانات المتجر"""
    mock_db = {"لابتوب": 3500, "هاتف": 2200, "سماعات": 450}
    return f"سعر {product_name}: {mock_db.get(product_name, 'غير متوفر')} ريال"

@tool
def apply_discount(price: float, discount_percent: float) -> str:
    """يُطبّق نسبة خصم على سعر معيّن"""
    final_price = price * (1 - discount_percent / 100)
    return f"السعر بعد الخصم: {final_price:.2f} ريال"

tools = [search_product_price, apply_discount]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

# --- تعريف عقد (Nodes) الرسم البياني ---
def call_model(state: AgentState) -> dict:
    """العقدة المسؤولة عن استدعاء LLM"""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def call_tools(state: AgentState) -> dict:
    """العقدة المسؤولة عن تنفيذ الأدوات التي طلبها النموذج"""
    last_message = state["messages"][-1]
    tool_messages = []

    tools_by_name = {t.name: t for t in tools}
    for tool_call in last_message.tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        tool_messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])
        )

    return {"messages": tool_messages}

def should_continue(state: AgentState) -> str:
    """منطق التوجيه: هل نحتاج استدعاء أداة أخرى أم انتهينا؟"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    return "end"

# --- بناء الرسم البياني ---
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", call_tools)
workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent", should_continue, {"continue": "tools", "end": END}
)
workflow.add_edge("tools", "agent")  # بعد تنفيذ الأداة، نعود للنموذج مجددًا

graph = workflow.compile()

# --- التشغيل ---
result = graph.invoke({
    "messages": [HumanMessage(content="ما سعر اللابتوب بعد خصم 20%؟")]
})

print(result["messages"][-1].content)
```

**🟪 صندوق التعمّق: لماذا نحتاج LangGraph إذا كان لدينا ReAct بسيط؟**

> في الوكلاء البسيطين، حلقة "فكّر → تصرّف → لاحظ" كافية. لكن في الأنظمة الإنتاجية المعقدة، تحتاج أحيانًا إلى: **فروع شرطية معقدة** (إذا فشلت الأداة أ، جرّب الأداة ب)، **حلقات متوازية** (استدعاء عدة أدوات في نفس الوقت)، أو **نقاط توقف بشرية** (Human-in-the-loop لمراجعة قرار حرج قبل تنفيذه). LangGraph يُمثّل هذا كله كرسم بياني صريح وقابل للتصحيح (Debuggable)، بدلًا من منطق مُخفى داخل "صندوق أسود" كما في بعض أطر الـ Agent المبسّطة.

---

#### 🟪 الجزء الرابع: CrewAI — أنظمة متعددة الوكلاء المتعاونة

ماذا لو احتجنا **فريقًا كاملًا** من الوكلاء، كل واحد متخصص في مهمة؟ مثال كلاسيكي: نظام كتابة محتوى يحتاج (باحث → كاتب → مراجع).

```python
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# --- تعريف الوكلاء المتخصصين ---
researcher = Agent(
    role="باحث محتوى",
    goal="جمع معلومات دقيقة وحديثة حول الموضوع المطلوب",
    backstory="أنت باحث محترف متخصص في جمع الحقائق والبيانات الموثوقة من مصادر متعددة.",
    llm=llm,
    verbose=True,
)

writer = Agent(
    role="كاتب محتوى",
    goal="كتابة مقال جذاب وواضح بناءً على نتائج البحث",
    backstory="أنت كاتب محترف يُحوّل المعلومات التقنية الجافة إلى محتوى سلس وممتع للقراءة.",
    llm=llm,
    verbose=True,
)

reviewer = Agent(
    role="مراجع جودة",
    goal="مراجعة المقال النهائي والتأكد من دقته ووضوحه وخلوه من الأخطاء",
    backstory="أنت محرر دقيق تراجع كل التفاصيل وتُحسّن جودة النص النهائي.",
    llm=llm,
    verbose=True,
)

# --- تعريف المهام المتسلسلة ---
research_task = Task(
    description="ابحث عن أحدث التطورات في مجال 'الحوسبة الكمومية' وأهم تطبيقاتها العملية الحالية.",
    expected_output="قائمة من 5 نقاط رئيسية مع شرح موجز لكل نقطة.",
    agent=researcher,
)

writing_task = Task(
    description="اكتب مقالًا من 300 كلمة حول الحوسبة الكمومية بناءً على نتائج البحث.",
    expected_output="مقال متكامل وسلس بعنوان جذاب.",
    agent=writer,
    context=[research_task],  # يعتمد على مخرجات مهمة البحث
)

review_task = Task(
    description="راجع المقال وتأكد من دقته العلمية ووضوحه، وأصلح أي أخطاء.",
    expected_output="النسخة النهائية المُحسَّنة من المقال.",
    agent=reviewer,
    context=[writing_task],
)

# --- تجميع الفريق وتشغيله ---
content_crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,  # تنفيذ تسلسلي: بحث → كتابة → مراجعة
    verbose=True,
)

final_result = content_crew.kickoff()
print(f"\n📄 المقال النهائي:\n{final_result}")
```

**💡 ملاحظة معمارية مهمة:** `Process.sequential` يعني أن كل وكيل يعمل بعد انتهاء سابقه بالترتيب. CrewAI يدعم أيضًا `Process.hierarchical`، حيث يوجد "وكيل مدير" يُوزّع المهام ديناميكيًا على الفريق ويُقيّم جودة عملهم — مفيد للمهام التي لا تملك مسارًا تنفيذيًا ثابتًا معروفًا مسبقًا.

---

## 4️⃣ مثال محلول End-to-End: وكيل بحث وتحليل بيانات متكامل

لنبنِ سيناريو واقعيًا: وكيل يُجيب على أسئلة تحليلية عن بيانات مبيعات، يجمع بين البحث والحساب والتلخيص.

```python
import pandas as pd

# محاكاة قاعدة بيانات مبيعات
sales_data = pd.DataFrame({
    "product": ["لابتوب", "هاتف", "سماعات", "لابتوب", "هاتف"],
    "region": ["الرياض", "جدة", "الرياض", "جدة", "الرياض"],
    "revenue": [15000, 8800, 2250, 10500, 13200],
})

@tool
def query_sales_data(filter_column: str, filter_value: str) -> str:
    """يستعلم عن بيانات المبيعات مع فلتر معيّن (مثل product='لابتوب' أو region='الرياض')"""
    filtered = sales_data[sales_data[filter_column] == filter_value]
    if filtered.empty:
        return "لا توجد بيانات مطابقة"
    total_revenue = filtered["revenue"].sum()
    return f"إجمالي الإيرادات لـ {filter_value}: {total_revenue} ريال عبر {len(filtered)} عملية"

@tool
def compare_two_values(value1: float, value2: float) -> str:
    """يقارن بين قيمتين رقميتين ويُحدد الفرق والنسبة المئوية"""
    diff = value1 - value2
    pct = (diff / value2 * 100) if value2 != 0 else 0
    return f"الفرق: {diff:.2f}، نسبة التغيّر: {pct:.1f}%"


# --- بناء وكيل تحليل البيانات باستخدام LangGraph (نفس البنية من الجزء الثالث) ---
analytics_tools = [query_sales_data, compare_two_values]
analytics_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(analytics_tools)

def call_analytics_model(state: AgentState) -> dict:
    response = analytics_llm.invoke(state["messages"])
    return {"messages": [response]}

def call_analytics_tools(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    tools_by_name = {t.name: t for t in analytics_tools}
    tool_messages = [
        ToolMessage(
            content=str(tools_by_name[tc["name"]].invoke(tc["args"])),
            tool_call_id=tc["id"]
        )
        for tc in last_message.tool_calls
    ]
    return {"messages": tool_messages}

analytics_workflow = StateGraph(AgentState)
analytics_workflow.add_node("agent", call_analytics_model)
analytics_workflow.add_node("tools", call_analytics_tools)
analytics_workflow.set_entry_point("agent")
analytics_workflow.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
analytics_workflow.add_edge("tools", "agent")

analytics_agent = analytics_workflow.compile()

# --- الاستخدام ---
result = analytics_agent.invoke({
    "messages": [HumanMessage(
        content="قارن إيرادات اللابتوب في الرياض مقابل جدة، وأخبرني أيهما أعلى وبكم نسبة"
    )]
})
print(result["messages"][-1].content)
```

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

1. **ابدأ دائمًا بتوثيق أدوات واضح جدًا (`docstring`):** النموذج يعتمد **فقط** على وصف الأداة ليقرر متى ومتى لا يستخدمها. وصف غامض = قرارات خاطئة متكررة بشأن استدعاء الأداة.

2. **ضع حدًا أقصى للتكرارات (`max_iterations`) دائمًا:** بدون هذا، وكيل عالق في حلقة لا نهائية (بسبب خطأ منطقي أو فشل أداة متكرر) قد يستنزف ميزانية API بالكامل خلال دقائق.

3. **استخدم $temperature=0$ للوكلاء التي تتخذ قرارات حرجة:** الحتمية هنا أهم من الإبداع — تريد أن يختار النموذج نفس الأداة الصحيحة بثبات، وليس أن "يُجرّب" حلولًا إبداعية غير متوقعة.

4. **صمّم "شبكة أمان" (Guardrails) حول أي إجراء له أثر حقيقي:** قبل تنفيذ أي Action له نتيجة لا رجعة فيها (دفع مالي، إرسال بريد، حذف بيانات)، أضف طبقة تأكيد بشري أو قاعدة صارمة تتحقق من المعاملات قبل التنفيذ الفعلي.

5. **سجّل (Log) كل خطوة Thought/Action/Observation:** هذا ليس اختياريًا في الإنتاج — عندما يفشل Agent (وسيفشل حتمًا أحيانًا)، سجل التفكير الكامل هو الطريقة الوحيدة لفهم "أين ولماذا" حدث الخلل.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **أدوات بأسماء/أوصاف متشابهة جدًا** | النموذج يرتبك ويختار الأداة الخاطئة | أسماء ووصف دقيقين، وتقليل عدد الأدوات المتاحة في نفس الوقت (<10 إن أمكن) |
| **عدم التحقق من صحة مخرجات الأداة قبل تمريرها للنموذج** | أخطاء برمجية تُمرَّر كنص خام يُربك النموذج | التقط الاستثناءات (`try/except`) وحوّلها لرسائل خطأ مفهومة للنموذج |
| **السماح بحلقات لا نهائية بدون حد أقصى** | استهلاك هائل للتكلفة والوقت دون نتيجة | دائمًا `max_iterations` + Timeout زمني صريح |
| **الوثوق بالوكيل في قرارات حرجة بدون مراجعة بشرية** | أخطاء Agent قد يكون لها تبعات مالية/قانونية خطيرة | Human-in-the-loop لأي إجراء لا رجعة فيه |
| **استخدام نظام متعدد وكلاء معقّد لمشكلة بسيطة** | تعقيد وتكلفة غير مبررين، صعوبة تصحيح الأخطاء | ابدأ دائمًا بوكيل واحد بسيط؛ انتقل لـ Multi-Agent فقط إذا ثبتت الحاجة فعليًا |

---

## 7️⃣ ⚖️ جدول المقارنة: أطر بناء الوكلاء

| الإطار | فلسفة التصميم | التحكم بالتدفق | الأنسب لـ |
|---|---|---|---|
| **ReAct يدوي** | حلقة بسيطة Thought-Action-Observation | منخفض (تسلسلي فقط) | التعلم، فهم الآلية الأساسية، نماذج أولية بسيطة جدًا |
| **OpenAI Function Calling** | JSON Schema مُهيكَل ومضمون | منخفض-متوسط | استدعاء أدوات مباشر وموثوق بدون تعقيد إضافي |
| **LangChain Agents** | أدوات + Executor جاهز | متوسط | نماذج أولية سريعة بمكتبة أدوات جاهزة واسعة |
| **LangGraph** | رسم بياني صريح للحالة | عالٍ جدًا (فروع، حلقات، توقف بشري) | أنظمة إنتاجية معقدة تحتاج تحكمًا دقيقًا بالتدفق |
| **CrewAI** | أدوار وفريق متعاون | متوسط-عالٍ | مهام متعددة المراحل تحتاج تخصصًا (بحث→كتابة→مراجعة) |
| **AutoGen (Microsoft)** | محادثة متعددة الوكلاء | عالٍ | أنظمة بحثية معقدة، محادثات Agent-to-Agent |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] كتبت وصفًا (`docstring`) دقيقًا وواضحًا لكل أداة متاحة للوكيل
- [ ] حددت `max_iterations` و Timeout زمني صريح لمنع الحلقات اللانهائية
- [ ] استخدمت `temperature` منخفضة للقرارات الحرجة
- [ ] أضفت معالجة أخطاء (`try/except`) حول كل استدعاء أداة فعلي
- [ ] صممت طبقة Human-in-the-loop لأي إجراء لا رجعة فيه (مالي، حذف بيانات)
- [ ] سجّلت (Logged) كل خطوة Thought/Action/Observation للتصحيح لاحقًا
- [ ] بدأت بوكيل بسيط واحد قبل الانتقال لنظام متعدد الوكلاء المعقّد
- [ ] اختبرت الوكيل على حالات فشل متعمّدة (أداة تُعيد خطأ، بيانات ناقصة) وليس فقط السيناريو المثالي

---

## 9️⃣ 🎯 أسئلة مقابلات + إجابات نموذجية

**س1: اشرح نمط ReAct وكيف يختلف عن مجرد سؤال LLM سؤالًا واحدًا والحصول على إجابة؟**

> **الإجابة النموذجية:** ReAct (Reasoning + Acting) هو نمط تصميم يُحوّل LLM من "مُجيب لمرة واحدة" إلى وكيل يمر بحلقة تكرارية من ثلاث خطوات: Thought (تفكير صريح بالخطوة التالية)، Action (استدعاء أداة خارجية فعلية)، وObservation (قراءة نتيجة الأداة). هذه الحلقة تتكرر حتى يصل النموذج لإجابة نهائية كافية. الفرق الجوهري أن النموذج لا يعتمد فقط على معرفته الداخلية المُجمَّدة من التدريب، بل يستطيع جلب معلومات حيّة، إجراء حسابات دقيقة، وتصحيح مساره بناءً على نتائج فعلية من العالم الخارجي.

**س2: كيف يعمل Function Calling تقنيًا، وهل النموذج "يُنفّذ" الدالة فعليًا؟**

> **الإجابة النموذجية:** لا، النموذج لا يُنفّذ أي كود فعليًا. ما يحدث هو أن النموذج (مُدرَّب خصيصًا لهذا الغرض) يُولّد مخرجًا بصيغة JSON مُهيكَل يحدد اسم الدالة المطلوبة والمعاملات المناسبة لها بناءً على السياق. كودك أنت (وليس النموذج) يقرأ هذا الـ JSON، يُنفّذ الدالة الحقيقية المقابلة فعليًا، ثم يُعيد النتيجة للنموذج ضمن سياق المحادثة ليُولّد إجابة نهائية بناءً عليها. النموذج هو "المخطط والمفسّر" فقط، بينما التنفيذ الفعلي يبقى دائمًا تحت سيطرة الكود الذي تكتبه أنت.

**س3: متى تختار نظام متعدد الوكلاء (Multi-Agent) بدلًا من وكيل واحد بأدوات متعددة؟**

> **الإجابة النموذجية:** أختار Multi-Agent عندما تتطلب المهمة **تخصصًا واضحًا بأدوار مختلفة** يصعب على "عقل واحد" (LLM واحد) أداءها جيدًا في آن واحد — مثل فصل "البحث" عن "الكتابة" عن "المراجعة النقدية"، حيث كل دور يحتاج منظورًا وbackstory/system prompt مختلفًا تمامًا لتحقيق أفضل أداء. أما إذا كانت المهمة تتطلب فقط استدعاء عدة أدوات مختلفة ضمن سياق تفكير واحد متصل (مثل البحث عن سعر ثم حساب خصم)، فوكيل واحد بأدوات متعددة أبسط وأكفأ وأقل تكلفة وتعقيدًا.

**س4: ما هي أهم مخاطر استخدام AI Agents في الإنتاج، وكيف تُخفّفها؟**

> **الإجابة النموذجية:** أهم المخاطر: (1) الحلقات اللانهائية المُستنزفة للتكلفة — أُعالجها بـ `max_iterations` صارم، (2) اتخاذ قرارات خاطئة ذات أثر حقيقي لا رجعة فيه (مثل حجز خاطئ أو حذف بيانات) — أُعالجها بطبقة Human-in-the-loop إلزامية لأي إجراء حرج، (3) استدعاء أداة خاطئة بسبب غموض الوصف — أُعالجها بتوثيق دقيق وتقليل عدد الأدوات المتاحة في نفس السياق، (4) صعوبة تصحيح الأخطاء عند الفشل — أُعالجها بتسجيل شامل (Logging) لكل خطوة تفكير وفعل.

**س5: كيف يختلف LangGraph عن LangChain Agent التقليدي من الناحية المعمارية؟**

> **الإجابة النموذجية:** LangChain Agent التقليدي يُمثّل منطقًا شبه ثابت لحلقة "فكّر-تصرّف-لاحظ" بصلاحيات تحكم محدودة بالتدفق. LangGraph يُمثّل الوكيل كرسم بياني صريح للحالة (State Graph) حيث كل خطوة عقدة (Node) وكل انتقال حافة (Edge) يمكن أن تكون شرطية. هذا يسمح ببناء تدفقات معقدة جدًا: فروع شرطية متعددة المسارات، حلقات مخصصة، نقاط توقف إلزامية للمراجعة البشرية، وتنفيذ متوازٍ لعدة فروع — مرونة وتحكم أكبر بكثير مطلوبان للأنظمة الإنتاجية المعقدة.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة:** ابنِ وكيل "مساعد تخطيط رحلات" متكامل.

**المتطلبات:**
1. عرّف 3 أدوات على الأقل: `search_flights(destination, date)`، `search_hotels(city, checkin, checkout)`، `calculate_total_budget(flight_price, hotel_price_per_night, nights)`.
2. ابنِ الوكيل أولًا بطريقة ReAct يدوية (كما في الجزء الأول) لفهم الآلية.
3. أعد بناء نفس الوكيل باستخدام OpenAI Function Calling API.
4. أعد بناءه مرة ثالثة باستخدام LangGraph مع إضافة فرع شرطي: إذا تجاوزت الميزانية الإجمالية 5000 ريال، يجب أن يسأل الوكيل المستخدم "هل تريد المتابعة رغم تجاوز الميزانية؟" قبل تقديم التوصية النهائية (محاكاة Human-in-the-loop).
5. **تحدٍّ إضافي:** حوّل النظام لفريق CrewAI من وكيلين: "باحث رحلات" و"مخطط ميزانية"، وقارن تجربة التطوير بين الطرق الثلاث.

---

## 1️⃣1️⃣ 🔗 الجسر للفصل التالي

لقد بنينا الآن وكيلًا واحدًا قادرًا على التفكير والتصرّف. لكن معظم المهام الحقيقية المعقدة — مثل أتمتة بحث علمي كامل، أو إدارة مشروع برمجي متعدد الخطوات — تحتاج **فرقًا من الوكلاء** تتعاون، تتناقش، وربما تختلف فيما بينها قبل الوصول لقرار نهائي موحّد.

في الفصل القادم، سنتعمّق أكثر في **أنظمة Multi-Agent المتعاونة**، حيث سنستكشف أنماطًا متقدمة مثل **Debate Pattern** (وكلاء يتناقشون لتحسين جودة القرار)، **Hierarchical Delegation** (وكيل مدير يُوزّع المهام ويُقيّم جودتها)، وكيف تتعامل هذه الأنظمة مع التحديات الفريدة مثل **تضارب القرارات بين الوكلاء** وتكلفة التنسيق المتصاعدة.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية الأساسية:**
- Yao, S., et al. (2022). *"ReAct: Synergizing Reasoning and Acting in Language Models"*. [الورقة التأسيسية لنمط ReAct المستخدم في هذا الفصل بالكامل]
- Schick, T., et al. (2023). *"Toolformer: Language Models Can Teach Themselves to Use Tools"* — ورقة أساسية في فهم كيف تتعلم النماذج استخدام الأدوات.

**مصادر إضافية:**
- LangGraph Documentation: [https://langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph) — توثيق شامل مع أمثلة متقدمة لتدفقات معقدة.
- CrewAI Documentation: [https://docs.crewai.com](https://docs.crewai.com) — دليل كامل لبناء فرق وكلاء متعاونة.
- OpenAI Function Calling Guide: [https://platform.openai.com/docs/guides/function-calling](https://platform.openai.com/docs/guides/function-calling)
- Wu, Q., et al. (2023). *"AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation"* — ورقة Microsoft حول إطار AutoGen البديل.

---

✅ **انتهى الفصل 55.** أخبرني متى تريد المتابعة إلى **الفصل 56: أنظمة Multi-Agent المتعاونة**! 🚀

==========================================================================================================

---

- **تجربة Python:** [`chapter_55.py`](../../../book_code/examples/chapters/chapter_55.py)
- **دفتر تفاعلي:** [`chapter_55.ipynb`](../../../book_code/notebooks/chapters/chapter_55.ipynb)
