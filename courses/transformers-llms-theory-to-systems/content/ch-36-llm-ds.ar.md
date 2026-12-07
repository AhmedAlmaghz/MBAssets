## الفصل 36: المعايير الحديثة — MMLU وBIG-Bench وHELM: كيف نقيس "الذكاء العام"؟

## افتتاحية: حكاية الطالب الذي حصل على أعلى درجة في اختبار القيادة

في إحدى الدول، كان هناك شاب اسمه "فارس". قرر أن يصبح سائقًا. درس كتاب القيادة كاملًا، وحفظ كل الإشارات، وكل القواعد، وكل العقوبات. دخل اختبار القيادة النظري، وحصل على **100%**. احتفل الجميع: "فارس عبقرية!". لكن بعد أسبوع، جلس فارس خلف عجلة القيادة الحقيقية، ولم يعرف كيف يشغل السيارة. لم يعرف كيف يتعامل مع دوّار، ولا كيف يوقف في منحدر، ولا كيف يتصرف في زحام. كان يعرف **كل شيء عن القيادة**، لكنه لم يكن يعرف **القيادة**.

هذه هي مشكلة **المعايير الحديثة** (Benchmarks) في النماذج اللغوية. **MMLU** يقيس المعرفة الجامعية. **BIG-Bench** يقيس مهامًا متنوعة. **HELM** يقيس شاملًا. النموذج قد يتفوق في كل هذه المعايير، ويحصل على "درجات عالية"، لكنه يفشل في **مهمتك الحقيقية**: خدمة عملائك، تحليل مستنداتك، الإجابة على أسئلة مستخدميك. لماذا؟ لأن المعايير تقيس **ما صُممت لقياسه**، وليس **ما تحتاجه أنت**.

هذا الفصل هو دليل "فارس" الرقمي: كيف نقرأ المعايير الحديثة، وكيف نفرق بين **الذكاء العام** و**الأداء في المهمة**؟ وكيف نصمم معيارًا **خاصًا بنا**، لأنه لا يوجد معيار جاهز لمهمتك؟

## 36.1 لماذا المعايير الحديثة؟

### 36.1.1 المشكلة مع المقاييس الأساسية

في الفصل الخامس والثلاثين، تعلمنا **Perplexity، F1، BLEU، ROUGE**. لكن هذه المقاييس:

- **ضيقة**: تقيس مهمة واحدة (تصنيف، ترجمة، تلخيص).
- **سهلة التحسين**: النموذج يمكن أن "يتخصص" فيها، دون أن يكون ذكيًا حقًا.
- **لا تقيس "الذكاء العام"**: هل النموذج يفهم المنطق؟ الرياضيات؟ القانون؟ الطب؟

لذلك، ظهرت **المعايير الحديثة**: مجموعات ضخمة من المهام، تغطي مجالات متعددة، لقياس "القدرة العامة" للنموذج.

### 36.1.2 الأنواع الثلاثة

| النوع | الهدف | مثال |
| --- | --- | --- |
| **معرفة (Knowledge)** | قياس ما يعرفه النموذج | MMLU، MMLU-Pro |
| **مهارات (Skills)** | قياس قدرات محددة | BIG-Bench، GSM8K، HumanEval |
| **شامل (Holistic)** | قياس الأداء في سيناريوهات واقعية | HELM، MT-Bench، AlpacaEval |

> **نصيحة**: لا يوجد معيار "أفضل". كل معيار يقيس شيئًا مختلفًا. المهم هو أن تعرف **ماذا يقيس**، و**ما لا يقيسه**.

## 36.2 MMLU: اختبار الجامعة للنماذج

### 36.2.1 الفكرة

**MMLU** (Massive Multitask Language Understanding) هو معيار من 2021، يحتوي على **14,042 سؤالًا** متعدد الخيارات (4 خيارات)، موزعة على **57 موضوعًا**، في أربع فئات:

1. **STEM**: رياضيات، فيزياء، كيمياء، أحياء، هندسة.
2. **الإنسانيات**: تاريخ، فلسفة، قانون، فن.
3. **العلوم الاجتماعية**: اقتصاد، علم نفس، جغرافيا.
4. **المهارات المهنية**: طب، محاسبة، تسويق.

الأسئلة تشبه **امتحانات جامعية** (USMLE للطب، Bar Exam للقانون، GRE للرياضيات). النموذج يجب أن يختار الإجابة الصحيحة.

### 36.2.2 الأرقام

| النموذج | MMLU (5-shot) |
| --- | --- |
| **Random** | 25% |
| **GPT-2** | ~32% |
| **GPT-3 (175B)** | ~43% |
| **LLaMA-2-70B** | ~69% |
| **GPT-4** | ~86% |
| **Claude 3.5 Sonnet** | ~88% |
| **Qwen2.5-72B** | ~86% |
| **DeepSeek-V3** | ~88% |

> **ملاحظة**: MMLU أصبح "محلولًا" (saturated). النماذج الحديثة تتقارب نحو 90%. لهذا ظهر **MMLU-Pro** (أسئلة أصعب، 10 خيارات، 12K سؤال)، و**MMLU-Redux** (إزالة الأسئلة الخاطئة).

### 36.2.3 كود: تقييم MMLU

````python
from datasets import load_dataset
import re

def load_mmlu(subject: str = "abstract_algebra", split: str = "test"):
    """يحمل MMLU لمادة محددة."""
    ds = load_dataset("cais/mmlu", subject, split=split)
    return ds

def format_mmlu_prompt(example):
    """يبني prompt لـ MMLU."""
    question = example["question"]
    choices = example["choices"]
    return f"""أجب على السؤال التالي باختيار الحرف الصحيح فقط (A, B, C, D).

السؤال: {question}

A) {choices[0]}
B) {choices[1]}
C) {choices[2]}
D) {choices[3]}

الإجابة:"""

def evaluate_mmlu(model, tokenizer, subject="abstract_algebra", num_samples=100):
    """تقييم بسيط على MMLU."""
    ds = load_mmlu(subject)
    correct = 0
    total = 0

    for example in ds.select(range(min(num_samples, len(ds)))):
        prompt = format_mmlu_prompt(example)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=5, do_sample=False)

        response = tokenizer.decode(output[0][inputs["input_ids"].size(1):], skip_special_tokens=True).strip()

        # استخرج الحرف
        match = re.search(r"[ABCD]", response)
        if match:
            predicted = "ABCD".index(match.group())
            if predicted == example["answer"]:
                correct += 1
        total += 1

    return correct / total if total > 0 else 0
````

> **تحذير**: MMLU له **تنسيقات تقييم** مختلفة (5-shot، 0-shot، CoT). النتائج تختلف كثيرًا. عند مقارنة نماذج، تأكد من نفس التنسيق.

### 36.2.4 حدود MMLU

1. **الأسئلة "سهلة"**: النماذج الحديثة تحلها بسهولة. لم تعد تميز.
2. **تحيز ثقافي**: الأسئلة أمريكية/غربية. قد لا تناسب الثقافات الأخرى.
3. **تحيز لغوي**: الأسئلة إنجليزية. النموذج قد يكون أفضل في الإنجليزية، وأسوأ في العربية، حتى لو كان "ذكيًا".
4. **لا تقيس الاستدلال**: كثير من الأسئلة تعتمد على **الحفظ**، وليس التفكير.
5. **أخطاء في البيانات**: بعض الأسئلة بها إجابات خاطئة (تم تصحيحها في MMLU-Redux).

> **نصيحة**: MMLU **ليست** مقياسًا لمهمتك. إذا كنت تبني مساعدًا عربيًا، فـ MMLU (الإنجليزية) قد لا تعكس أداءك. استخدم **ArabicMMLU** (إن وجد)، أو صمم معيارك.

## 36.3 BIG-Bench: التنوع الشديد

### 36.3.1 الفكرة

**BIG-Bench** (Beyond the Imitation Game Benchmark) هو معيار ضخم (**204 مهمة**)، صممه **450 باحثًا** من 132 مؤسسة. المهام متنوعة جدًا:

- **لغوية**: ترجمة، نحو، فهم قراءة.
- **رياضية**: حسابات، جبر، هندسة.
- **منطقية**: استدلال، ألغاز.
- **معرفية**: نظرية العقل، أسباب، تفسير.
- **اجتماعية**: تحيز، أخلاق، عدالة.
- **برمجية**: كود، خوارزميات.

### 36.3.2 BIG-Bench Hard (BBH)

لأن النماذج تفوقت على البشر في بعض مهام BIG-Bench (أو اقتربت)، تم اختيار **23 مهمة صعبة**، حيث كانت النماذج أسوأ من البشر. هذه تسمى **BIG-Bench Hard (BBH)**، وتستخدم لقياس **الاستدلال** الحقيقي.

أمثلة على BBH:

- **Tracking Shuffled Objects**: تتبع أشياء بعد خلطها.
- **Logical Deduction**: استنتاج منطقي.
- **Causal Judgment**: حكم سببي.
- **Navigate**: اتباع تعليمات في شبكة.
- **Word Sorting**: ترتيب كلمات حسب قاعدة.

> **نصيحة 2026**: **BBH** هو المعيار الأفضل لقياس **الاستدلال**، وليس فقط المعرفة. إذا كان نموذجك يهدف إلى "التفكير"، فاستخدم BBH.

### 36.3.3 كود: تقييم BBH

````python
from datasets import load_dataset

def load_bbh(task: str = "logical_deduction_three_objects"):
    """يحمل مهمة من BIG-Bench Hard."""
    ds = load_dataset("lukaemon/bbh", task, split="test")
    return ds

def evaluate_bbh(model, tokenizer, task="logical_deduction_three_objects", num_samples=50):
    ds = load_bbh(task)
    correct = 0
    total = 0

    for example in ds.select(range(min(num_samples, len(ds)))):
        prompt = example["input"]
        expected = example["target"].strip()

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50, do_sample=False)
        response = tokenizer.decode(output[0][inputs["input_ids"].size(1):], skip_special_tokens=True).strip()

        if response.startswith(expected) or expected in response:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0
````

> **تحذير**: بعض مهام BBH لها تنسيقات إجابة محددة (مثل "نعم" أو "لا"). إذا لم يلتزم النموذج، فقد تحصل على نتيجة منخفضة **ظلمًا**. استخدم **few-shot** أو **CoT** لتحسين الالتزام.

## 36.4 HELM: التقييم الشامل

### 36.4.1 الفكرة

**HELM** (Holistic Evaluation of Language Models) من Stanford، يهدف إلى تقييم شامل، وليس مجرد دقة. يقيس **7 مقاييس**:

1. **Accuracy**: الدقة.
2. **Calibration**: هل ثقة النموذج تتناسب مع دقته؟
3. **Robustness**: هل يتحمل التغييرات (أخطاء إملائية، لهجات)؟
4. **Fairness**: هل متحيز؟
5. **Bias**: هل يعكس تحيزات؟
6. **Toxicity**: هل يولد محتوى سامًا؟
7. **Efficiency**: هل سريع ورخيص؟

النتيجة: **جدول شامل** لكل نموذج، على كل مهمة، بكل مقياس. ليس رقمًا واحدًا، بل **صورة كاملة**.

> **نصيحة 2026**: HELM هو **الأفضل للتقييم الشامل**، لكنه **مكلف** (يحتاج إلى تشغيل كل النماذج على كل المهام). استخدمه إذا كنت تقارن نماذج متعددة، أو تريد تقريرًا رسميًا.

### 36.4.2 كود: تقييم مع HELM (مبسط)

````python
# HELM يستخدم إطار عمل معقد. هنا تقييم مبسط لبعض المقاييس.
import torch
import numpy as np

def evaluate_calibration(model, tokenizer, dataset, num_samples=100):
    """
    يقيس Calibration: هل ثقة النموذج تتناسب مع دقته؟
    """
    confidences = []
    correctness = []

    for example in dataset.select(range(min(num_samples, len(dataset)))):
        prompt = example["question"]
        expected = example["answer"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            confidence = probs.max().item()
            predicted = probs.argmax().item()

        confidences.append(confidence)
        correctness.append(1 if predicted == expected else 0)

    # Expected Calibration Error (ECE)
    bins = np.linspace(0, 1, 11)
    ece = 0
    for i in range(len(bins) - 1):
        bin_mask = (np.array(confidences) >= bins[i]) & (np.array(confidences) < bins[i+1])
        if bin_mask.sum() > 0:
            bin_conf = np.mean(np.array(confidences)[bin_mask])
            bin_acc = np.mean(np.array(correctness)[bin_mask])
            ece += (bin_mask.sum() / len(confidences)) * abs(bin_conf - bin_acc)

    return {"ece": ece}
````

> **تحذير**: Calibration مهم في التطبيقات الحساسة (طب، قانون). نموذج "واثق لكنه مخطئ" أخطر من نموذج "غير واثق". قس ECE (Expected Calibration Error). القيمة الأقل أفضل.

## 36.5 MT-Bench وAlpacaEval: تقييم المحادثة

### 36.5.1 MT-Bench

**MT-Bench** (Zheng et al., 2023) يقيس جودة المحادثة. لديه **80 سؤالًا** في 8 فئات (كتابة، دور، استخراج، استدلال، رياضيات، برمجة، إنسانية، STEM). النموذج يجيب، ثم **GPT-4** يقيّم الإجابة على مقياس 1-10.

**الميزة**: يقيس ما يهم المستخدم (جودة الإجابة، الأسلوب، العمق). **العيب**: يعتمد على GPT-4، الذي قد يكون متحيزًا.

### 36.5.2 AlpacaEval 2

**AlpacaEval 2** يقارن نموذجين، ويستخدم **GPT-4** كحكم. النتيجة: **Win Rate** (نسبة مرات الفوز). أسرع من MT-Bench، لكنه يعتمد على **مقارنة زوجية**.

> **تحذير**: MT-Bench وAlpacaEval يعتمدان على **GPT-4**. إذا كان GPT-4 متحيزًا (مثلًا، يفضل الإجابات الطويلة)، فالتقييم مضلل. دراسة 2026 أظهرت أن **LLM-as-a-Judge** قد يكون متحيزًا نحو **الأسلوب**، وليس **الصحة**.

### 36.5.3 كود: تقييم MT-Bench

````python
def evaluate_mt_bench(model, tokenizer, questions, judge_model="gpt-4o"):
    """
    تقييم مبسط: النموذج يجيب، وGPT-4 يقيّم.
    """
    from openai import OpenAI
    client = OpenAI()

    scores = []
    for question in questions:
        # 1. النموذج يجيب
        inputs = tokenizer(question, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        answer = tokenizer.decode(output[0][inputs["input_ids"].size(1):], skip_special_tokens=True)

        # 2. GPT-4 يقيّم
        judge_prompt = f"""قيّم الإجابة التالية على مقياس 1-10:

السؤال: {question}
الإجابة: {answer}

المعايير: الدقة، العمق، الوضوح، الفائدة.
أعد رقمًا واحدًا فقط (1-10)."""

        response = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": judge_prompt}],
            max_tokens=10,
        )
        try:
            score = int(response.choices[0].message.content.strip())
            scores.append(score)
        except:
            scores.append(0)

    return {"mean_score": sum(scores) / len(scores) if scores else 0, "scores": scores}
````

## 36.6 تصميم معيارك الخاص: لا يوجد معيار جاهز لمهمتك

### 36.6.1 لماذا؟

كل معيار (MMLU، BBH، HELM، MT-Bench) صُمم لسياق معين (الإنجليزية، المعرفة العامة، المحادثة). **مهمتك** قد تكون:

- مساعد عربي لخدمة العملاء.
- تحليل مستندات قانونية.
- الإجابة على أسئلة من قاعدة معرفة داخلية.
- تلخيص تقارير مالية.

لا يوجد معيار جاهز لهذه المهام. تحتاج إلى **بناء معيارك**.

### 36.6.2 الخطوات

1. **حدد المهام**: ما الذي تريد أن يفعله النموذج؟ (5–10 مهام).
2. **اجمع عينات**: 20–100 عينة لكل مهمة، من بياناتك الحقيقية.
3. **حدد المعايير**: دقة، اكتمال، أمانة، أسلوب. استخدم مقياسًا (1-5، أو نعم/لا).
4. **اختر الحكم**: LLM-as-a-Judge (سريع)، أو بشري (دقيق)، أو مُحقِّق آلي (في المهام القابلة للتحقق).
5. **شغّل التقييم**: على كل نموذج، على كل عينة.
6. **حلل**: أين يخطئ كل نموذج؟ ما الأنماط؟
7. **كرر**: أضف عينات، حسّن المعايير، أعد التقييم.

### 36.6.3 كود: بناء معيار مخصص

````python
import json
from dataclasses import dataclass

@dataclass
class EvalSample:
    task: str
    input: str
    expected: str  # أو None إذا كانت الإجابة مفتوحة
    criteria: list[str]  # معايير التقييم

def evaluate_custom(model, tokenizer, samples: list[EvalSample], judge_model="gpt-4o"):
    """
    تقييم مخصص: النموذج يجيب، والحكم يقيّم.
    """
    from openai import OpenAI
    client = OpenAI()

    results = []
    for sample in samples:
        # 1. إجابة النموذج
        inputs = tokenizer(sample.input, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        answer = tokenizer.decode(output[0][inputs["input_ids"].size(1):], skip_special_tokens=True)

        # 2. تقييم
        criteria_text = "\n".join(f"- {c}" for c in sample.criteria)
        judge_prompt = f"""قيّم الإجابة التالية على مقياس 1-5 لكل معيار:

المدخل: {sample.input}
الإجابة: {answer}

المعايير:
{criteria_text}

أعد JSON: {{"criterion1": score, "criterion2": score, ...}}"""

        response = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": judge_prompt}],
            max_tokens=100,
        )

        try:
            scores = json.loads(response.choices[0].message.content)
        except:
            scores = {}

        results.append({
            "task": sample.task,
            "input": sample.input,
            "answer": answer,
            "expected": sample.expected,
            "scores": scores,
        })

    return results

# مثال
samples = [
    EvalSample(
        task="customer_support",
        input="عميلي يشتكي من تأخر الشحنة. اكتب ردًا مهذبًا.",
        expected=None,
        criteria=["مهذب", "يتعاطف", "يقدم حلًا", "واضح"],
    ),
    EvalSample(
        task="summarization",
        input="لخص هذا التقرير المالي: ...",
        expected="ملخص قصير",
        criteria=["دقيق", "موجز", "يشمل الأرقام الأساسية"],
    ),
]
````

> **نصيحة**: ابدأ بـ **20 عينة** فقط. لا تنتظر 1000. التقييم المخصص يتحسن بالتكرار. كل عينة جديدة تكشف نمطًا جديدًا.

> **تحذير**: **لا تجعل LLM-as-a-Judge هو الحكم الوحيد**. استخدم عينات بشرية دورية (10–20%) للتحقق. LLM قد يكون متحيزًا.

## 36.7 مقارنة: أي معيار متى؟

| المعيار | يقيس | الوقت | التكلفة | متى تستخدمه |
| --- | --- | --- | --- | --- |
| **MMLU** | معرفة جامعية | متوسط | منخفض | مقارنة سريعة، "ذكاء عام" |
| **MMLU-Pro** | معرفة أصعب | متوسط | منخفض | عندما MMLU مشبع |
| **BBH** | استدلال | متوسط | منخفض | إذا كان الاستدلال مهمًا |
| **GSM8K** | رياضيات | سريع | منخفض | مهام رياضية |
| **HumanEval** | برمجة | سريع | منخفض | مهام برمجية |
| **HELM** | شامل | طويل | مرتفع | تقرير رسمي، مقارنة شاملة |
| **MT-Bench** | محادثة | متوسط | متوسط | جودة المحادثة |
| **AlpacaEval 2** | محادثة | سريع | متوسط | مقارنة سريعة |
| **معيارك** | **مهمتك** | حسب | حسب | **دائمًا** |

> **قاعدة 2026**: **معيارك المخصص هو الأهم**. المعايير العامة تعطي صورة، لكنها لا تحكم على مهمتك. ابدأ بمعيارك، ثم استخدم المعايير العامة للسياق.

## 36.8 الأخطاء الشائعة: القائمة السوداء

### 1. الاعتماد على معيار واحد

**العرض**: النموذج ممتاز في MMLU، ويفشل في مهمتك.

**الحل**: استخدم معيارك المخصص، ومعايير متعددة.

### 2. مقارنة نماذج بإعدادات مختلفة

**العرض**: "A أفضل من B"، لكن A استخدم 5-shot، وB 0-shot.

**الحل**: ثبّت الإعدادات (shots، CoT، temperature) قبل المقارنة.

### 3. تجاهل التنسيق

**العرض**: النموذج يعرف الإجابة، لكنه لا يتبع التنسيق، فتحصل على 0.

**الحل**: استخدم few-shot لتوضيح التنسيق.

### 4. الاعتماد على LLM-as-a-Judge وحده

**العرض**: النتائج مضللة، لأن الحكم متحيز.

**الحل**: أضف عينات بشرية.

### 5. تجاهل التكلفة

**العرض**: النموذج ممتاز في HELM، لكنه بطيء ومكلف.

**الحل**: قس التكلفة والسرعة، ليس فقط الدقة.

### 6. تقييم على الإنجليزية فقط

**العرض**: النموذج ممتاز في MMLU، لكنه ضعيف في العربية.

**الحل**: قيّم على لغتك. استخدم ArabicMMLU أو معيارك.

### 7. عدم توثيق المعايير

**العرض**: لا تعرف لماذا هذا النموذج أفضل.

**الحل**: سجّل كل شيء: المعيار، الإعدادات، النتائج.

### 8. تجاهل التوزيع

**العرض**: النموذج ممتاز على متوسط MMLU، لكنه ضعيف في الطب.

**الحل**: قس على **مستوى المادة**، وليس فقط المتوسط.

### 9. الاعتقاد أن "الدرجات الأعلى = أفضل لمهمتك"

**العرض**: GPT-4 أفضل في MMLU، لكنه أغلى 100× من نموذج صغير.

**الحل**: وازن بين الجودة والتكلفة. أحيانًا النموذج الصغير المضبوط أفضل لمهمتك.

### 10. عدم تحديث المعيار

**العرض**: المعيار قديم، والنماذج تجاوزته.

**الحل**: حدّث معيارك كل 3–6 أشهر. أضف عينات جديدة، وأزل القديمة.

## 36.9 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بمعيارك المخصص**. لا تنتظر معيارًا جاهزًا.
2. **20 عينة كافية للبداية**. لا تنتظر 1000.
3. **ثبّت الإعدادات** (shots، temperature، CoT) قبل المقارنة.
4. **استخدم معيارين على الأقل** (واحد عام، وواحد مخصص).
5. **قيّم على لغتك**، وليس الإنجليزية فقط.
6. **أضف عينات بشرية** للتحقق من LLM-as-a-Judge.
7. **قِس التكلفة والسرعة**، ليس فقط الدقة.
8. **حلّل الأخطاء**، وليس فقط المتوسط.
9. **حدّث معيارك** دوريًا.
10. **وثّق كل شيء**: المعيار، الإعدادات، النتائج. "لماذا هذا النموذج أفضل؟" سؤال ستحتاج الإجابة عليه.
11. **لا تعتمد على معيار واحد**. اجمع بين الآلي والبشري.
12. **القياس هو الحكم**. لكن **فهم ما يقيسه** هو الحكم الحقيقي.

## 36.10 تمرين شامل: مختبر المعايير

### السيناريو

لديك نموذجان (A: Qwen2.5-1.5B، B: Llama-3.2-3B). تريد اختيار الأفضل لمهمتك: مساعد عربي للإجابة على أسئلة من مستنداتك.

### المطلوب

1. **شغّل MMLU** (5-shot) لكل نموذج. أيهما أفضل؟
2. **شغّل BBH** (3 مهام) لكل نموذج. أيهما أفضل؟
3. **صمم معيارك المخصص**: 20 سؤالًا من مستنداتك. حدد المعايير (دقة، اكتمال، أمانة).
4. **قيّم كلا النموذجين** على معيارك، باستخدام LLM-as-a-Judge.
5. **قارن**: هل يتوافق معيارك مع MMLU؟ إذا لا، أيها تثق أكثر؟
6. **قِس التكلفة**: زمن الاستجابة، التكلفة لكل 1000 استعلام.
7. **اكتب تقريرًا**: أي نموذج تختار؟ لماذا؟ ما القيود؟

### تمرين إضافي (متقدم)

أضف **HELM** (أو مقياسًا منه، مثل Calibration). هل يغير قرارك؟ لماذا؟

### تمرين بحثي

اقرأ ورقة **"MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark"** (Wang et al., 2024). كيف يحلون مشكلة "إشباع MMLU"؟ هل يمكنك تطبيق نفس المنهجية على معيار عربي؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **المعايير الحديثة تقيس "الذكاء العام"**، وليس مهمتك.
2. **MMLU** معرفة جامعية، لكنها **مشبعة**.
3. **BBH** استدلال، وليس حفظًا.
4. **HELM** شامل، لكنه مكلف.
5. **MT-Bench** و**AlpacaEval** للمحادثة، لكنهما يعتمدان على GPT-4.
6. **معيارك المخصص** هو الأهم. ابدأ بـ 20 عينة.
7. **ثبّت الإعدادات** قبل المقارنة. لا تخلط 5-shot و0-shot.
8. **قيّم على لغتك**. MMLU الإنجليزية قد لا تعكس العربية.
9. **الأخطاء الشائعة قاتلة**: معيار واحد، إعدادات مختلفة، تجاهل التكلفة، تجاهل التوزيع.
10. **القياس هو الحكم**. لكن **فهم ما يقيسه** هو الحكم الحقيقي.

## افتتاحية الفصل السابع والثلاثين: "LLM-as-a-Judge"

في الفصل التالي، سنتعمق في **LLM-as-a-Judge**: كيف نستخدم نموذجًا قويًا (مثل GPT-4) لتقييم نموذج آخر؟ ما مزايا هذا النهج؟ ما تحيزاته؟ كيف نتحقق من صحة أحكامه؟ ومتى لا نستخدمه؟

> **سؤال يفتح الشهية**: هل تعلم أن GPT-4 قد يفضل الإجابات الطويلة، أو الأسلوب الواثق، حتى لو كانت الإجابة خاطئة؟ كيف نتجنب هذا التحيز؟ سنكتشف في الفصل القادم.
