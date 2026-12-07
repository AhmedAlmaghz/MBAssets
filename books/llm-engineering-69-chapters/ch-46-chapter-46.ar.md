# <span class="chapter-number">46 / 69</span> الفصل 46: معايير القياس الكبرى (Major Benchmarks: MMLU, HellaSwag, GSM8K, HumanEval) {#chapter-46 .chapter-title}

![خريطة الفصل 46: الفصل 46: معايير القياس الكبرى (Major Benchmarks: MMLU, HellaSwag, GSM8K, HumanEval)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-46.svg){.mind-map}

![مخطط مفاهيم الفصل 46: الفصل 46: معايير القياس الكبرى (Major Benchmarks: MMLU, HellaSwag, GSM8K, HumanEval)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-46.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

افتح أي تقرير تقني (Technical Report) لنموذج لغوي جديد — سواء كان Llama 3 أو Gemini أو Claude أو Mistral — وستجد في الصفحات الأولى جدولًا شبه موحّد: MMLU: 82.0%، HellaSwag: 87.3%، GSM8K: 92.1%، HumanEval: 76.5%. هذه الأرقام الأربعة أصبحت تقريبًا "بطاقة الهوية الرسمية" لأي نموذج لغوي جديد في العالم، يتسابق عليها OpenAI وGoogle وMeta وAnthropic وMistral علنًا أمام الجميع.

لكن توقف وتساءل: **ماذا تقيس هذه الأرقام فعليًا؟ ولماذا هذه المعايير الأربعة تحديدًا بالذات، من بين آلاف المعايير الممكنة؟** هل MMLU تقيس "الذكاء العام"؟ هل HellaSwag تقيس "الفهم العميق للسياق"؟ وإن حصل نموذجك الذي بنيته بيديك (في الفصول السابقة) على 45% في MMLU، فهل هذا جيد أم سيء؟ مقارنة بماذا بالضبط؟

والأهم من ذلك، في مقابلة عمل تقنية حقيقية، قد يسألك المحاور: **"فسّر لي كيف تُحسَب درجة MMLU فعليًا — ما صيغة الـ Prompt المستخدمة؟ ولماذا قد يحصل نفس النموذج بالضبط على درجتين مختلفتين جدًا على نفس المعيار عند تغيير تنسيق السؤال بشكل طفيف؟"** هذا بالضبط ما حدث فعليًا في الصناعة: فروق تصل لعشرات النقاط المئوية بين تقارير مختلفة لنفس النموذج، بسبب اختلافات دقيقة في طريقة "طرح السؤال" (Prompt Format) وطريقة استخراج الإجابة من الناتج. من لا يفهم آلية هذه المعايير من الداخل سيقع في فخّ **تصديق الأرقام دون فهم ما تعنيه فعلًا** — وهذا خطأ مهني فادح في عالم مليء بإعلانات تسويقية تستغل هذا الغموض.

في هذا الفصل، سنفتح "الصندوق الأسود" لأربعة معايير أصبحت معيارًا صناعيًا عالميًا: **MMLU** (المعرفة العامة الواسعة)، **HellaSwag** (الفهم المنطقي للسياق واستكمال الأحداث)، **GSM8K** (التفكير الرياضي متعدد الخطوات)، و**HumanEval** (توليد كود يعمل فعليًا). سنبني أداة تقييم كاملة لكل منها من الصفر، لنفهم بالضبط ما وراء كل رقم تراه في كل تقرير تقني.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

فكّر في هذه المعايير الأربعة كأربعة اختبارات مختلفة تمامًا تُقاس بها "ذكاء" طالب جامعي افتراضي:

- **MMLU** أشبه بامتحان شامل من 57 مادة جامعية مختلفة (طب، قانون، فيزياء، تاريخ، فلسفة...) بصيغة اختيار من متعدد. لا يقيس "التفكير" بل **سعة المعرفة المخزّنة**: هل يعرف النموذج أن عاصمة أستراليا كانبيرا وليست سيدني؟ هل يعرف قانون نيوتن الثاني؟
- **HellaSwag** أشبه باختبار "فطرة سليمة": تُعطى موقفًا يوميًا بسيطًا ("امرأة تمسك مضرب تنس وتقف أمام الشبكة...") وأربعة استكمالات محتملة، واحد منطقي منطقيًا والبقية سخيفة أو غير متماسكة. هذا الاختبار **لا يحتاج معرفة موسوعية**، بل فهمًا حدسيًا لكيف "تسير الأمور" في العالم الحقيقي.
- **GSM8K** أشبه بمسائل الرياضيات الكلامية التي تحلّها في المدرسة الابتدائية: "اشترى أحمد 3 صناديق، كل صندوق فيه 12 تفاحة، وأكل 5 تفاحات، كم تفاحة تبقّت؟" المهمة هنا ليست المعرفة، بل **التفكير المتسلسل خطوة بخطوة** دون أخطاء حسابية أو منطقية تتراكم.
- **HumanEval** أشبه باختبار برمجة عملي حقيقي: تُعطى توقيع دالة ووصفها، ويجب أن تكتب كودًا **يعمل فعلًا** حين يُنفَّذ على حالات اختبار حقيقية — لا "يبدو صحيحًا" بل **يمرّ الاختبار فعليًا**.

السؤال الأهم الذي يجب أن تسأله دائمًا عن أي معيار: **"كيف بالضبط تُستخرج 'الإجابة' من ناتج النموذج، وكيف تُقارَن بالإجابة الصحيحة؟"** لأن الإجابة على هذا السؤال بالذات هي ما يصنع الفرق بين تقريرين مختلفين لنفس النموذج بالضبط.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ. MMLU وHellaSwag: القياس عبر log-likelihood وليس التوليد الحر

هنا تكمن نقطة غالبًا ما تفاجئ المهندسين الجدد: **الطريقة "القياسية" الأكاديمية لتقييم MMLU لا تجعل النموذج "يكتب" الإجابة A أو B أو C أو D كنص حر**، بل تحسب مباشرة **احتمال النموذج (log-likelihood) لكل خيار من الخيارات الأربعة**، وتختار الخيار ذا الاحتمال الأعلى. لماذا؟ لأن هذا يزيل تمامًا مشاكل "فك الشفرة" (كيف نستخرج الحرف من نص حر قد يكتب "أعتقد أن الإجابة هي ج" بدل "C" مباشرة)، ويجعل المقارنة بين النماذج أنظف.

الصيغة الرسمية (من ورقة MMLU الأصلية):


> **y^ = \argmax₍c∈{A, B, C, D}₎logP₍θ₎(answer₍c₎∣prompt, question)**


حيث `prompt` يحتوي عادة 5 أمثلة محلولة (5-shot) من نفس المادة، متبوعة بالسؤال الفعلي:

```
The following are multiple choice questions about anatomy.

Question: What is the function of the mitochondria?
A) Protein synthesis
B) Energy production
C) Waste removal
D) Cell division
Answer: B

[... 4 أمثلة أخرى محلولة ...]

Question: {السؤال الفعلي}
A) {...}
B) {...}
C) {...}
D) {...}
Answer:
```

ثم نحسب logP₍θ₎("A"), logP₍θ₎("B"), ... مباشرة من توزيع احتمال الرمز التالي بعد `Answer:`، ونختار الأعلى. **هذا يختلف جوهريًا عن** إعطاء النموذج حرية توليد النص كاملًا ثم البحث نصيًا عن "A" أو "B" في الناتج — وهذا الفرق بالذات هو مصدر معظم التناقضات بين تقارير التقييم المختلفة لنفس النموذج.

أما **HellaSwag**، فتستخدم نفس مبدأ log-likelihood، لكن مع تطبيع إضافي مهم: **طول كل خيار من الخيارات الأربعة قد يختلف**، والخيار الأطول يحصل طبيعيًا على log-likelihood إجمالي أقل (لأنه مجموع لوغاريتمات أكثر، وكل لوغاريتم سالب). الحل: نُطبِّع بطول الخيار بالأحرف (Byte-length Normalization):


> **y^ = \argmax₍c₎(logP₍θ₎(continuation₍c₎∣context)) / (|continuation₍c₎|)**


هذا التطبيع ضروري وإلا سيميل النموذج دائمًا نحو اختيار أقصر الخيارات بغض النظر عن صحتها المنطقية.

#### ب. GSM8K: Chain-of-Thought والاستخراج الرقمي

على عكس MMLU وHellaSwag، تُقيَّم GSM8K عبر **التوليد الحر الكامل**، لأن الهدف هو رؤية "سلسلة التفكير" الكاملة وليس اختيارًا من قائمة محدودة. الصيغة القياسية (من ورقة Wei et al., 2022 عن CoT التي درسناها في الفصل 33) تتضمن أمثلة Few-Shot تُظهر خطوات الحل كاملة:

```
Question: Natalia sold clips to 48 of her friends in April, and then she sold
half as many clips in May. How many clips did Natalia sell altogether in April and May?
Answer: Natalia sold 48/2 = 24 clips in May.
Natalia sold 48+24 = 72 clips altogether in April and May.
#### 72

Question: {السؤال الفعلي}
Answer:
```

لاحظ العلامة `####` التي تسبق الإجابة النهائية في كل مثال — هذا اتفاق تنسيقي قياسي في GSM8K يسهّل استخراج الرقم النهائي برمجيًا عبر تعبير نمطي (Regex) بسيط:


> **Score = (1) / (N)∑ᵢ₌₁⁽N⁾1[extract\_number(y^ᵢ) = gold\_answerᵢ]**


هذا **Exact Match صارم** على الرقم النهائي فقط — لا يهم مدى جمال أو صحة الخطوات الوسيطة، فقط الرقم الأخير. هذا تفصيل دقيق مهم: نموذج قد يصل للرقم الصحيح بالحظ رغم خطوات منطقية خاطئة (نادر لكن ممكن)، أو يصل لخطوات صحيحة تمامًا لكن يخطئ في آخر عملية جمع فيُحسب عليه خطأً كاملًا.

#### ج. HumanEval وpass@k: التقييم عبر التنفيذ الفعلي

HumanEval مختلف جوهريًا عن كل ما سبق: **الإجابة الصحيحة ليست نصًا نقارنه، بل برنامجًا يجب أن يُنفَّذ فعليًا وينجح في اختبارات وحدة مخفية.** كل عينة تحتوي:

```python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ تحقق مما إذا كان هناك رقمان في القائمة أقرب من threshold لبعضهما """
    # <-- النموذج يُكمِّل من هنا

METADATA = {...}
def check(candidate):
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False
    # ... المزيد من الاختبارات الخفية
```

نولّد n إكمالات مختلفة للدالة (عبر Temperature Sampling من الفصل 38)، وننفّذ كلًا منها ضد الاختبارات. المقياس الرسمي هو **pass@k**: احتمال أن يحتوي k عينة مُختارة عشوائيًا من بين n عينة مولَّدة على حل ناجح واحد على الأقل. المشكلة: الحساب الساذج (ولِّد k عينة فقط وتحقق) له تباين إحصائي عالٍ. الحل الأنيق من ورقة Codex الأصلية (Chen et al., 2021) هو **مُقدِّر غير متحيّز** يستخدم n≫k عينة محسوبة مسبقًا:


> **pass@k = 𝔼₍problems₎[1 − (((n − c) / (k))) / (((n) / (k)))]**


حيث n العدد الكلي للعينات المولَّدة لكل مسألة، c عدد العينات الناجحة منها. هذه الصيغة تحسب احتمال "عدم اختيار أي عينة ناجحة" (((n − c) / (k))/((n) / (k))) عند اختيار k عينة عشوائية من n، ثم تطرحه من 1. ميزتها: **تقدير دقيق إحصائيًا دون الحاجة لتوليد k عينة فعليًا في كل مرة** — يمكن توليد n = 200 عينة مرة واحدة، ثم حساب pass@1 وpass@10 وpass@100 كلها من نفس البيانات.

### 🔴 الطبقة الثالثة: التعمّق (قابل للتخطي)

**لماذا تحصل نماذج مختلفة على فروق تصل 10+ نقاط مئوية في MMLU بين تقارير مختلفة لنفس الوزن بالضبط؟** الأسباب الموثّقة في أبحاث حديثة (مثل "Chatbot Arena" وتحليلات Eleuther AI's `lm-evaluation-harness`):

1. **عدد الأمثلة Few-Shot** (0-shot مقابل 5-shot): يغيّر الأداء بشكل كبير، خصوصًا للنماذج الأصغر.
2. **تنسيق الـ Prompt الدقيق**: وجود سطر فارغ إضافي، ترتيب الخيارات، استخدام "Answer:" مقابل "The answer is:" — كلها تُغيّر log-likelihood المحسوبة فعليًا.
3. **طريقة الاستخراج**: log-likelihood للحرف المفرد (الطريقة الأكاديمية الصارمة) مقابل توليد نص حر ثم البحث عن الحرف (طريقة بعض لوحات القيادة الحديثة الأكثر "واقعية" لتطبيقات الدردشة الفعلية).

هذا بالضبط سبب ظهور مكتبات معيارية موحّدة مثل **`lm-evaluation-harness`** من EleutherAI — محاولة لتوحيد بروتوكول التقييم عبر كل المختبرات، بحيث يصبح الرقم 82.0% قابلًا للمقارنة فعليًا بين التقارير المختلفة، لا مجرد "رقم تسويقي" يعتمد على اختيارات تنسيقية مريحة لكل شركة.

**ظاهرة التشبّع (Saturation):** بحلول 2024، تجاوزت أفضل النماذج 90% في MMLU و95%+ في HumanEval، مما يعني أن هذه المعايير **فقدت قدرتها التمييزية** — الفرق بين نموذجين ممتازين أصبح ضمن هامش الخطأ الإحصائي. هذا دفع المجتمع البحثي لتصميم معايير أصعب وأحدث: **MMLU-Pro** (خيارات أصعب، 10 بدل 4، مع تركيز أكبر على الاستدلال)، **GPQA** (أسئلة بمستوى الدكتوراه لا يستطيع خبير غير متخصص حلها حتى ببحث جوجل)، و**ARC-AGI** (مصمم خصيصًا ليكون صعبًا جدًا على النماذج اللغوية الحالية رغم سهولته النسبية للبشر، لاختبار التعميم الحقيقي لا الحفظ النمطي).

## 4. مثال محلول End-to-End: بناء Evaluation Harness للمعايير الأربعة

```python
"""
Benchmark Evaluation Harness: MMLU + HellaSwag + GSM8K + HumanEval
يستخدم: PyTorch, transformers, datasets (Hugging Face)
تنبيه أمان: تنفيذ كود HumanEval يتطلب عزلًا (sandboxing) في الإنتاج الحقيقي.
"""

import re
import signal
import math
import itertools
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_NAME = "gpt2"  # للتوضيح فقط؛ في الواقع تُستخدم نماذج أكبر بكثير (7B+)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
model.eval()


# ============================================================
# الجزء 1: أداة مساعدة لحساب log-likelihood لأي استكمال نصي
# ============================================================

@torch.no_grad()
def compute_log_likelihood(context: str, continuation: str) -> float:
    """
    يحسب مجموع log P(continuation | context) تحت النموذج.
    هذا هو حجر الأساس لتقييم MMLU وHellaSwag (الاختيار من متعدد عبر الاحتمال).
    """
    full_text = context + continuation
    context_ids = tokenizer(context, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)

    context_len = context_ids.size(1)
    continuation_len = full_ids.size(1) - context_len
    if continuation_len <= 0:
        return float("-inf")

    outputs = model(full_ids)
    logits = outputs.logits[0]  # (seq_len, vocab_size)

    log_probs = F.log_softmax(logits, dim=-1)

    total_log_prob = 0.0
    for i in range(context_len, full_ids.size(1)):
        token_id = full_ids[0, i]
        # logits[i-1] يتنبأ بالرمز رقم i (إزاحة نموذج اللغة المعتادة)
        total_log_prob += log_probs[i - 1, token_id].item()

    return total_log_prob


# ============================================================
# الجزء 2: MMLU — الاختيار من متعدد عبر log-likelihood (5-shot)
# ============================================================

MMLU_FEWSHOT_EXAMPLES = """The following are multiple choice questions about elementary mathematics.

Question: What is 15% of 200?
A) 20
B) 30
C) 40
D) 50
Answer: B

Question: If x + 5 = 12, what is x?
A) 5
B) 6
C) 7
D) 8
Answer: C

"""


def evaluate_mmlu_sample(question: str, choices: list[str], correct_idx: int) -> bool:
    """
    يُقيّم سؤال MMLU واحد: يحسب log-likelihood لكل خيار (A/B/C/D)
    ويختار الأعلى، تطبيقًا للصيغة الرياضية في القسم 🟡 أعلاه.
    """
    letters = ["A", "B", "C", "D"]
    prompt = MMLU_FEWSHOT_EXAMPLES + f"Question: {question}\n"
    for letter, choice in zip(letters, choices):
        prompt += f"{letter}) {choice}\n"
    prompt += "Answer:"

    log_likelihoods = []
    for letter in letters:
        ll = compute_log_likelihood(prompt, f" {letter}")
        log_likelihoods.append(ll)

    predicted_idx = log_likelihoods.index(max(log_likelihoods))
    return predicted_idx == correct_idx


def run_mmlu_eval(n_samples: int = 20) -> float:
    """يحمّل عينة من MMLU (مادة الفيزياء التشريحية كمثال) ويحسب الدقة."""
    dataset = load_dataset("cais/mmlu", "anatomy", split="test")
    dataset = dataset.select(range(min(n_samples, len(dataset))))

    correct = 0
    for example in dataset:
        is_correct = evaluate_mmlu_sample(
            question=example["question"],
            choices=example["choices"],
            correct_idx=example["answer"],
        )
        correct += int(is_correct)

    accuracy = correct / len(dataset)
    print(f"[MMLU - anatomy] الدقة على {len(dataset)} عينة: {accuracy:.2%}")
    return accuracy


# ============================================================
# الجزء 3: HellaSwag — log-likelihood مُطبَّع بالطول
# ============================================================

def evaluate_hellaswag_sample(context: str, endings: list[str], correct_idx: int) -> bool:
    """
    يُقيّم مثال HellaSwag واحد: log-likelihood مُطبَّع بطول كل خيار
    (الصيغة الرياضية في القسم 🟡: القسمة على |continuation|).
    """
    normalized_scores = []
    for ending in endings:
        ll = compute_log_likelihood(context, " " + ending)
        normalized_score = ll / max(len(ending), 1)  # تطبيع بطول الخيار بالأحرف
        normalized_scores.append(normalized_score)

    predicted_idx = normalized_scores.index(max(normalized_scores))
    return predicted_idx == correct_idx


def run_hellaswag_eval(n_samples: int = 20) -> float:
    dataset = load_dataset("Rowan/hellaswag", split="validation")
    dataset = dataset.select(range(min(n_samples, len(dataset))))

    correct = 0
    for example in dataset:
        is_correct = evaluate_hellaswag_sample(
            context=example["ctx"],
            endings=example["endings"],
            correct_idx=int(example["label"]),
        )
        correct += int(is_correct)

    accuracy = correct / len(dataset)
    print(f"[HellaSwag] الدقة على {len(dataset)} عينة: {accuracy:.2%}")
    return accuracy


# ============================================================
# الجزء 4: GSM8K — توليد حر + Chain-of-Thought + استخراج رقمي
# ============================================================

GSM8K_FEWSHOT_EXAMPLES = """Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Answer: Natalia sold 48/2 = 24 clips in May.
Natalia sold 48+24 = 72 clips altogether in April and May.
#### 72

Question: A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?
Answer: It takes 2/2 = 1 bolt of white fiber.
So the total amount of fabric is 2+1 = 3 bolts.
#### 3

"""


def extract_final_number(text: str) -> str | None:
    """يستخرج الرقم النهائي بعد علامة '####' القياسية في GSM8K، أو آخر رقم في النص كبديل."""
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    return numbers[-1].replace(",", "") if numbers else None


@torch.no_grad()
def generate_gsm8k_answer(question: str, max_new_tokens: int = 256) -> str:
    prompt = GSM8K_FEWSHOT_EXAMPLES + f"Question: {question}\nAnswer:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # Greedy للحصول على نتائج قابلة لإعادة الإنتاج
        pad_token_id=tokenizer.eos_token_id,
    )
    generated_text = tokenizer.decode(output_ids[0, input_ids.size(1):], skip_special_tokens=True)
    # نقف عند أول "Question:" جديد (بداية مثال تالٍ وهمي قد يولّده النموذج)
    generated_text = generated_text.split("Question:")[0]
    return generated_text


def run_gsm8k_eval(n_samples: int = 10) -> float:
    dataset = load_dataset("gsm8k", "main", split="test")
    dataset = dataset.select(range(min(n_samples, len(dataset))))

    correct = 0
    for example in dataset:
        generated = generate_gsm8k_answer(example["question"])
        predicted_number = extract_final_number(generated)
        gold_number = extract_final_number(example["answer"])

        is_correct = (predicted_number is not None and
                      gold_number is not None and
                      float(predicted_number) == float(gold_number))
        correct += int(is_correct)

    accuracy = correct / len(dataset)
    print(f"[GSM8K] الدقة (Exact Match) على {len(dataset)} عينة: {accuracy:.2%}")
    return accuracy


# ============================================================
# الجزء 5: HumanEval — تنفيذ فعلي للكود وحساب pass@k
# ============================================================

class TimeoutException(Exception):
    pass


@contextmanager
def time_limit(seconds: float):
    """حارس زمني لمنع الكود المولَّد من التعليق في حلقة لا نهائية."""
    def signal_handler(signum, frame):
        raise TimeoutException("انتهى الوقت المحدد لتنفيذ الكود")

    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)


def execute_code_safely(code: str, test_code: str, timeout: float = 5.0) -> bool:
    """
    ⚠️ تحذير أمني: هذا تنفيذ توضيحي مبسّط فقط.
    في الإنتاج الحقيقي، يجب تنفيذ الكود داخل حاوية Docker معزولة تمامًا
    (sandbox) بدون وصول للشبكة أو نظام الملفات، أبدًا exec() مباشرة
    على كود غير موثوق في بيئة الإنتاج.
    """
    full_program = code + "\n" + test_code
    try:
        with time_limit(timeout):
            exec_globals: dict = {}
            exec(full_program, exec_globals)
        return True
    except Exception:
        return False


@torch.no_grad()
def generate_code_completions(prompt: str, n_samples: int = 5,
                                temperature: float = 0.8) -> list[str]:
    """يولّد n إكمالات مختلفة لنفس مسألة البرمجة عبر Temperature Sampling (فصل 38)."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    completions = []
    for _ in range(n_samples):
        output_ids = model.generate(
            input_ids,
            max_new_tokens=128,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
        completion = tokenizer.decode(output_ids[0, input_ids.size(1):], skip_special_tokens=True)
        completions.append(completion)

    return completions


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    المُقدِّر غير المتحيّز الرسمي من ورقة Codex (Chen et al., 2021).
    n: إجمالي العينات المولَّدة، c: عدد العينات الناجحة، k: حجم العينة الفرعية المُفترضة.
    """
    if n - c < k:
        return 1.0  # يستحيل اختيار k عينة فاشلة بالكامل
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def run_humaneval_eval(n_problems: int = 5, n_samples_per_problem: int = 5) -> dict:
    """يقيّم عددًا من مسائل HumanEval ويحسب pass@1 وpass@5."""
    dataset = load_dataset("openai_humaneval", split="test")
    dataset = dataset.select(range(min(n_problems, len(dataset))))

    results = []
    for problem in dataset:
        prompt = problem["prompt"]
        test_code = problem["test"] + f"\ncheck({problem['entry_point']})"

        completions = generate_code_completions(prompt, n_samples=n_samples_per_problem)

        n_correct = 0
        for completion in completions:
            full_code = prompt + completion
            if execute_code_safely(full_code, test_code):
                n_correct += 1

        results.append({"n": n_samples_per_problem, "c": n_correct})
        print(f"  المسألة '{problem['entry_point']}': {n_correct}/{n_samples_per_problem} نجحت")

    pass_1 = sum(pass_at_k(r["n"], r["c"], 1) for r in results) / len(results)
    pass_5 = sum(pass_at_k(r["n"], r["c"], min(5, r["n"])) for r in results) / len(results)

    print(f"[HumanEval] pass@1: {pass_1:.2%} | pass@5: {pass_5:.2%}")
    return {"pass@1": pass_1, "pass@5": pass_5}


# ============================================================
# الجزء 6: تشغيل كل المعايير وإنتاج تقرير موحّد
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print(f"تقييم النموذج '{MODEL_NAME}' على المعايير الأربعة الكبرى")
    print("(ملاحظة: gpt2 صغير جدًا؛ الدرجات ستكون متواضعة جدًا كمثال توضيحي)")
    print("=" * 70)

    report = {}

    print("\n--- MMLU ---")
    report["MMLU (anatomy)"] = run_mmlu_eval(n_samples=10)

    print("\n--- HellaSwag ---")
    report["HellaSwag"] = run_hellaswag_eval(n_samples=10)

    print("\n--- GSM8K ---")
    report["GSM8K"] = run_gsm8k_eval(n_samples=5)

    print("\n--- HumanEval ---")
    humaneval_results = run_humaneval_eval(n_problems=3, n_samples_per_problem=5)
    report["HumanEval pass@1"] = humaneval_results["pass@1"]

    print("\n" + "=" * 70)
    print("التقرير النهائي الموحّد")
    print("=" * 70)
    for metric_name, score in report.items():
        print(f"  {metric_name:25s}: {score:.2%}")
```

لاحظ الفروق الجوهرية بين الدوال الأربع: `evaluate_mmlu_sample` و`evaluate_hellaswag_sample` **لا تستدعيان `model.generate()` إطلاقًا** — فقط `compute_log_likelihood`، بينما `generate_gsm8k_answer` و`generate_code_completions` تستدعيان التوليد الفعلي. هذا الفرق المعماري بين "القياس عبر الاحتمال" و"القياس عبر التوليد والتحقق" هو بالضبط ما يجب أن تفهمه بعمق قبل الثقة بأي رقم معيار تراه.

## 5. 💡 نصائح وحيل عملية

- **استخدم `lm-evaluation-harness` من EleutherAI في الإنتاج الحقيقي**، لا كودًا مخصصًا مثل أعلاه (المفيد فقط لفهم الآلية). هذه المكتبة موحّدة ومُحكَّمة من المجتمع البحثي العالمي، وتضمن إمكانية مقارنة نتائجك بآلاف النتائج المنشورة بنفس البروتوكول بالضبط.
- **نفّذ كود HumanEval دائمًا داخل حاوية معزولة (Docker/gVisor/Firecracker)** في أي بيئة إنتاج حقيقية — الكود المولَّد من نموذج لغوي **غير موثوق بطبيعته** ويمكن أن يحتوي استدعاءات نظام خطيرة (`os.system`, `open` لحذف ملفات، إلخ).
- **احسب pass@1 وpass@10 وpass@100 معًا عند الإمكان**، فهي تكشف جوانب مختلفة: pass@1 يقيس "الدقة عند أول محاولة" (مهم لتطبيقات تفاعلية فورية)، بينما pass@100 يقيس "هل الحل موجود في مساحة البحث أصلًا" (مهم لأنظمة مع إعادة محاولة Best-of-N).
- **عند الإبلاغ عن أي نتيجة معيار، اذكر دائمًا: عدد الـ shots، طريقة الاستخراج (likelihood أم توليد)، ونسخة مجموعة البيانات بالضبط.** هذا هو الحد الأدنى من الشفافية العلمية المطلوبة لجعل رقمك قابلًا للتحقق منه من الآخرين.
- **لا تثق بـ MMLU وحده كمقياس "ذكاء عام".** نموذج ممتاز في MMLU (معرفة محفوظة) قد يكون ضعيفًا جدًا في GSM8K (استدلال فعلي) — استخدم دائمًا مجموعة متنوعة من المعايير تغطي أبعادًا مختلفة قبل إصدار أي حكم شامل.

## 6. ⚠️ أخطاء شائعة ومصائد

1. **الخلط بين "0-shot" و"5-shot" عند مقارنة الأرقام.** نفس النموذج بالضبط قد يحصل على 45% في MMLU بصيغة 0-shot و62% بصيغة 5-shot. مقارنة رقمين دون التأكد من تطابق عدد الـ shots مقارنة باطلة تمامًا.
2. **تنفيذ كود HumanEval المولَّد مباشرة بـ `exec()` في بيئة إنتاج دون عزل.** هذا ثغرة أمنية خطيرة جدًا — نموذج لغوي (أو مستخدم خبيث يتلاعب بالمُدخلات) قد يولّد كودًا يحذف ملفات أو يسرّب بيانات أو يستنزف الموارد. القاعدة الذهبية: **كل كود مولَّد = غير موثوق بشكل افتراضي**.
3. **الحكم على pass@1 من عدد عينات قليل جدًا (n=1 أو 2).** المُقدِّر pass@k يحتاج n أكبر بكثير من k ليكون دقيقًا إحصائيًا (عادة $n \ge 20$ لـ pass@1، و$n \ge 200$ في الأبحاث الرسمية)؛ تقديرات مبنية على عينات قليلة جدًا تحمل تباينًا إحصائيًا عاليًا جدًا وغير موثوقة.
4. **نسيان تطبيع الطول في HellaSwag.** إغفال القسمة على طول الخيار (`continuation_len`) يُحيّز النتائج بشكل منهجي نحو الخيارات الأقصر، ويُنتج دقة مُضلِّلة تمامًا لا علاقة لها بالفهم المنطقي الفعلي.
5. **افتراض أن ارتفاع نتيجة معيار يعني تحسّنًا شاملًا في كل الاستخدامات.** نموذج مُحسَّن خصيصًا (عبر Fine-Tuning مباشر أو غير مباشر) على بيانات شبيهة بـ GSM8K قد يُظهر قفزة في هذا المعيار تحديدًا دون أي تحسّن حقيقي في القدرة الرياضية العامة — تذكّر قانون Goodhart من الفصل السابق.

## 7. ⚖️ جدول مقارنة: المعايير الأربعة جنبًا إلى جنب

| المعيار | البُعد المُقاس | طريقة التقييم | المقياس الرسمي | نقطة ضعف رئيسية |
|---|---|---|---|---|
| **MMLU** | معرفة موسوعية عبر 57 مادة | log-likelihood للاختيار من 4 | دقة بسيطة (Accuracy) | حساس جدًا لصيغة الـ Prompt وعدد الـ shots |
| **HellaSwag** | الفطرة السليمة / فهم السياق اليومي | log-likelihood مُطبَّع بالطول | دقة بسيطة (Accuracy) | قابل للتشبّع؛ بعض الأنماط الأدبية للمُلهيات يمكن اكتشافها إحصائيًا دون فهم حقيقي |
| **GSM8K** | التفكير الرياضي متعدد الخطوات | توليد حر + CoT + استخراج رقمي | Exact Match على الرقم النهائي | حساس جدًا لوجود CoT في الـ Prompt؛ لا يقيّم جودة الخطوات الوسيطة |
| **HumanEval** | توليد كود يعمل فعليًا | تنفيذ فعلي ضد اختبارات مخفية | pass@k | يتطلب عزلًا أمنيًا؛ يغطي مسائل خوارزمية قصيرة فقط، لا هندسة برمجيات حقيقية معقّدة |

## 8. ✅ Checklist أفضل الممارسات

- [ ] استخدمت مكتبة تقييم موحّدة معتمدة (`lm-evaluation-harness`) بدل كود مخصص عند نشر نتائج رسمية.
- [ ] وثّقت بوضوح: عدد الـ shots، طريقة الاستخراج (likelihood/generation)، ونسخة مجموعة البيانات لكل رقم أبلغ عنه.
- [ ] نفّذت أي كود مولَّد من نموذج (HumanEval وما شابه) داخل بيئة معزولة تمامًا (Docker/VM)، أبدًا مباشرة على الجهاز المضيف.
- [ ] استخدمت n كافٍ من العينات ($\ge 20$ على الأقل) قبل حساب pass@k لتفادي تقديرات عالية التباين.
- [ ] طبّعت طول الخيارات في أي معيار يعتمد log-likelihood بين خيارات متفاوتة الطول (كـ HellaSwag).
- [ ] قيّمت النموذج على **أكثر من معيار** يغطي أبعادًا مختلفة (معرفة + منطق + رياضيات + برمجة) قبل أي حكم شامل على "الجودة".
- [ ] تحققت من عدم تشبّع المعيار (نتائج قريبة جدًا من 100% لعدة نماذج) قبل الاعتماد عليه للتمييز بين مرشحين متقاربين.
- [ ] راجعت احتمال تلوّث البيانات (الفصل السابق) خصوصًا لمعايير قديمة ومنتشرة جدًا على الإنترنت مثل GSM8K وHumanEval.

## 9. 🎯 أسئلة مقابلات

**س1: اشرح الفرق الجوهري في آلية التقييم بين MMLU من جهة، وGSM8K من جهة أخرى.**

> MMLU يُقيَّم عبر **log-likelihood**: نحسب احتمال النموذج لكل خيار من الأربعة مباشرة من توزيع الرمز التالي، دون توليد نص حر، ونختار الخيار صاحب الاحتمال الأعلى. GSM8K يُقيَّم عبر **التوليد الحر الكامل**: نسمح للنموذج بكتابة سلسلة تفكير كاملة (Chain-of-Thought) بعدد غير محدود من الرموز، ثم نستخرج الرقم النهائي برمجيًا (عادة بعد علامة `####`) ونقارنه بالإجابة الصحيحة عبر Exact Match. الفرق الجوهري: الأول يقيس "أي خيار أكثر احتمالًا إحصائيًا؟"، بينما الثاني يقيس "هل يستطيع النموذج الوصول للإجابة الصحيحة فعليًا عبر استدلال متسلسل؟"

**س2: نموذجك حصل على pass@1 = 40% وpass@10 = 75% في HumanEval. ماذا يخبرك هذا الفرق الكبير عمليًا؟**

> هذا الفرق يخبرنا أن النموذج **يملك المعرفة اللازمة لحل معظم المسائل في مساحة البحث الخاصة به**، لكن احتمال وصوله للحل الصحيح في أول محاولة منخفض نسبيًا — أي أن تنوّع العينات (عبر Temperature Sampling) مفيد جدًا هنا. عمليًا، هذا يدعم بقوة استخدام استراتيجية "ولّد عدة حلول واختر الأفضل" (Best-of-N أو Self-Consistency من الفصل 33) في تطبيق إنتاجي، بدلًا من الاعتماد على إجابة واحدة فقط (Greedy)، خصوصًا إن كان بإمكاننا التحقق آليًا من صحة الحل (مثل تشغيل اختبارات الوحدة) قبل عرضه للمستخدم النهائي.

**س3: لماذا نحتاج مُقدِّرًا رياضيًا خاصًا (صيغة pass@k) بدل توليد k عينة فقط وحساب نسبة النجاح مباشرة؟**

> لأن توليد k عينة فقط في كل مرة ثم حساب نسبة النجاح له **تباين إحصائي عالٍ جدًا**، خصوصًا عند k صغير (كـ pass@1) — قد تحصل بالحظ على عينة ناجحة أو فاشلة بغض النظر عن القدرة الحقيقية للنموذج. الحل الأنيق هو توليد عدد أكبر بكثير من العينات n≫k مرة واحدة، ثم استخدام الصيغة التوافقية (Combinatorial) 1 − ((n − c) / (k))/((n) / (k)) لحساب **التقدير غير المتحيّز الدقيق** لاحتمال النجاح عند اختيار k عينة عشوائيًا من بين الـ n — وهذا يُعطينا pass@1 وpass@10 وpass@100 كلها من نفس مجموعة العينات المولَّدة، دون الحاجة لإعادة التوليد لكل قيمة k.

**س4: شركتان أعلنتا عن نفس النموذج مفتوح المصدر بنتيجتين مختلفتين جدًا في MMLU (65% مقابل 78%). كمهندس تقييم، كيف تفسّر هذا التناقض الظاهري؟**

> الاحتمالات الأكثر شيوعًا مرتبة حسب الانتشار الفعلي في الصناعة: (1) **اختلاف عدد الـ shots** (0-shot مقابل 5-shot) — فرق شائع جدًا يصل لعشرات النقاط. (2) **اختلاف طريقة الاستخراج**: log-likelihood الصارم مقابل توليد حر ثم Regex للبحث عن الحرف. (3) **اختلاف تنسيق الـ Prompt** بتفاصيل دقيقة (ترتيب الخيارات، صياغة السؤال التمهيدي). (4) احتمال أقل شيوعًا لكنه وارد: استخدام نسخة مختلفة من أوزان النموذج (checkpoint مختلف أثناء التدريب) أو إعدادات quantization مختلفة تؤثر على الدقة العددية. الخطوة العملية الأولى عند مواجهة هذا التناقض: التحقق من استخدام كلا الطرفين لنفس بروتوكول `lm-evaluation-harness` بنفس الإعدادات تمامًا.

**س5: ما العيب الأساسي في استخدام HumanEval وحده للحكم على "قدرة نموذج على البرمجة" في بيئة عمل حقيقية؟**

> HumanEval يحتوي مسائل خوارزمية **قصيرة ومعزولة** (دالة واحدة، بضعة أسطر، بدون اعتماديات خارجية معقّدة) — وهذا بعيد جدًا عن واقع هندسة البرمجيات الحقيقي الذي يتضمن: فهم قاعدة كود ضخمة موجودة مسبقًا، التعامل مع اعتماديات ومكتبات متعددة، تصحيح أخطاء (Debugging) في كود موجود بدل كتابته من الصفر، فهم متطلبات غامضة وغير مكتملة، والتنسيق بين عدة ملفات. لذلك ظهرت معايير أحدث وأكثر واقعية مثل **SWE-bench** الذي يطلب من النموذج حل مشاكل GitHub حقيقية (Issues) ضمن مستودعات برمجية كاملة فعلية، وهو تمييز أدق بكثير لقدرة النموذج كمساعد برمجي عملي.

## 10. 🧪 تمرين عملي

**المشروع الأساسي:** باستخدام الكود أعلاه:
1. شغّل التقييم الكامل على نموذج أكبر متاح لك محليًا (مثل `gpt2-medium` أو نموذج من عائلة `Qwen2.5-0.5B` عبر transformers) وقارن النتائج مع `gpt2` الأساسي على نفس 4 المعايير.
2. جرّب تغيير عدد الـ few-shot examples في MMLU من 2 إلى 5 إلى 0 (بدون أمثلة إطلاقًا)، وارصد كيف تتغيّر الدقة — وثّق الفرق بالأرقام.
3. لاختبار حساسية الصيغة: غيّر `"Answer:"` إلى `"The correct answer is:"` في برومبت MMLU وأعد القياس — هل تغيّرت النتيجة؟ بكم؟

**تحدٍّ للمتقدمين:** نفّذ كشف تلوّث بسيط (Contamination Detection) لمعيار GSM8K: خذ 10 أسئلة من مجموعة اختبار GSM8K، واطلب من النموذج **إكمال** السؤال نفسه (أعطِه أول نصف الجملة فقط واطلب إكمال الباقي حرفيًا، وليس حل المسألة). احسب نسبة التطابق الحرفي (عبر `compute_bleu` من الفصل السابق) بين الإكمال المولَّد والنص الأصلي الحقيقي. نسبة تطابق مرتفعة بشكل غير متوقَّع (أعلى من نص عشوائي مشابه) قد تكون مؤشرًا على أن النموذج "رأى" هذه الأسئلة بالضبط أثناء التدريب المسبق.

## 11. 🔗 جسر صريح للفصل التالي

حتى الآن، كل ما قسناه (من BLEU إلى MMLU إلى pass@k) يعتمد على **إجابة صحيحة محدّدة سلفًا** يمكن مقارنتها آليًا — رقم نهائي في GSM8K، اختبار وحدة في HumanEval، حرف صحيح في MMLU. لكن ماذا نفعل حين نقيّم شيئًا **ليس له إجابة واحدة صحيحة إطلاقًا**؟ كيف نقيّم: "هل هذا الرد ودود ومتعاطف بما يكفي؟"، "هل هذا الشرح واضح تربويًا؟"، "هل هذا الرد الإبداعي أفضل من ذاك؟" — أسئلة يطرحها ملايين المستخدمين يوميًا على ChatGPT وClaude وGemini، ولا يوجد لها "الرقم #### الصحيح" أو "اختبار وحدة ناجح" نقيسه آليًا.

هنا تبرز فكرة ثورية غيّرت صناعة تقييم النماذج اللغوية بالكامل في العامين الأخيرين: **ماذا لو استخدمنا نموذجًا لغويًا قويًا آخر (كـ GPT-4) كـ"حَكَم" بشري اصطناعي يقيّم جودة الإجابات بدلًا من البشر المكلفين والبطيئين؟** هذا بالضبط موضوع الفصل القادم — **الفصل 47: LLM-as-a-Judge: التقييم بواسطة النماذج اللغوية** — حيث سنتعلم كيف تُبنى أنظمة تقييم آلية قابلة للتوسّع لمهام لا تملك "إجابة صحيحة واحدة"، وكيف نتجنّب فخاخها ومصائدها الكثيرة (التحيّز الذاتي، تحيّز الطول، تحيّز الترتيب).

## 12. 📚 مراجع للتعمّق

- **Hendrycks, D., et al. (2021).** *"Measuring Massive Multitask Language Understanding."* ICLR — الورقة الأصلية لمعيار MMLU.
- **Zellers, R., et al. (2019).** *"HellaSwag: Can a Machine Really Finish Your Sentence?"* ACL — الورقة الأصلية لـ HellaSwag وفكرة Adversarial Filtering.
- **Cobbe, K., et al. (2021).** *"Training Verifiers to Solve Math Word Problems."* OpenAI — الورقة الأصلية لمعيار GSM8K.
- **Chen, M., et al. (2021).** *"Evaluating Large Language Models Trained on Code."* OpenAI — ورقة Codex الأصلية، مصدر معيار HumanEval وصيغة pass@k.
- **Gao, L., et al. (2021).** *"A Framework for Few-Shot Language Model Evaluation."* EleutherAI — مستودع ووثائق `lm-evaluation-harness`.
- **Wang, Y., et al. (2024).** *"MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark."* — المعيار الأحدث الذي يعالج تشبّع MMLU الأصلي.
- **Rein, D., et al. (2023).** *"GPQA: A Graduate-Level Google-Proof Q&A Benchmark."* — معيار بمستوى الدكتوراه لمواجهة تشبّع المعايير القديمة.
- **Jimenez, C. E., et al. (2023).** *"SWE-bench: Can Language Models Resolve Real-World GitHub Issues?"* — معيار برمجي أكثر واقعية من HumanEval.

🎬 **والآن، بعد أن أتقنت قياس ما له إجابة صحيحة واحدة، حان وقت مواجهة التحدي الأصعب: كيف تُحكِّم نموذجًا لغويًا على نموذج لغوي آخر، فيما لا توجد فيه "إجابة صحيحة" واحدة على الإطلاق؟**

====================================================================================================================================================

---

- **تجربة Python:** [`chapter_46.py`](../../../book_code/examples/chapters/chapter_46.py)
- **دفتر تفاعلي:** [`chapter_46.ipynb`](../../../book_code/notebooks/chapters/chapter_46.ipynb)
