# <span class="chapter-number">45 / 69</span> الفصل 45: أسس قياس أداء النماذج اللغوية (Foundations of LLM Evaluation) — نسخة مُعاد صياغتها {#chapter-45 .chapter-title}

![خريطة الفصل 45: الفصل 45: أسس قياس أداء النماذج اللغوية (Foundations of LLM Evaluation) — نسخة مُعاد صياغتها](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-45.svg){.mind-map}

![مخطط مفاهيم الفصل 45: الفصل 45: أسس قياس أداء النماذج اللغوية (Foundations of LLM Evaluation) — نسخة مُعاد صياغتها](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-45.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل المشهد التالي: فريقان في نفس الشركة يعملان على تحسين نفس روبوت الدردشة. الفريق أ يستخدم LoRA (فصل 34) لضبط النموذج على بيانات دعم العملاء. الفريق ب يستخدم DPO (فصل 36) على نفس البيانات تقريبًا. بعد أسبوعين، يجتمع الفريقان في اجتماع واحد، وكل فريق يرفع شريحة عرض تقول: **"نموذجنا أفضل."**

الفريق أ يقول: "جرّبنا النموذج على 50 محادثة، وكانت الإجابات ممتازة." الفريق ب يقول: "نحن أيضًا جرّبناه يدويًا، وبدا رائعًا." يسألهم مديرهم التقني سؤالًا واحدًا بسيطًا سيُسقط كلا العرضين فورًا: **"أفضل بأي مقياس؟ على أي عينة اختبار؟ وهل الفرق الذي تدّعونه حقيقي إحصائيًا أم قد يختفي لو اخترنا 50 محادثة أخرى؟"**

هذا بالضبط المشهد الذي يتكرر يوميًا في شركات الذكاء الاصطناعي حول العالم، ويكشف عن حقيقة مزعجة: **"التقييم بالعين" (Vibe Check) ليس هندسة، بل انطباعًا شخصيًا قابلًا للتحيّز الكامل.** من يُعجبك أسلوبه في الكتابة؟ من اختبرتَ نموذجه أولًا فظلّ "الانطباع الأول" عالقًا في ذهنك؟ هذه كلها تحيّزات بشرية حقيقية موثّقة في أبحاث علم النفس المعرفي، ولا مكان لها في قرار هندسي يُبنى عليه إنفاق ملايين الدولارات على استضافة نموذج في الإنتاج.

والسؤال الذي يجب أن يسكن عقل أي مهندس LLM محترف هو: **ما الذي يجعل رقمًا تقييميًا "رقمًا هندسيًا موثوقًا" بدل كونه مجرد ادّعاء تسويقي؟** الإجابة تتطلب ثلاثة أشياء لا رابع لها: **مقياس محدّد بدقة رياضية، عينة اختبار كافية الحجم، واختبار إحصائي يثبت أن الفرق المُلاحَظ ليس ضجيجًا عشوائيًا.** هذا الفصل هو بوابتك لفهم هذه الثلاثة بعمق — بدءًا من أبسط مقياس ممكن (Perplexity) ووصولًا إلى الصرامة الإحصائية التي تفصل بين "ادّعاء" و"برهان هندسي".


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

لنبدأ بسؤال مختلف هذه المرة: لماذا لا نكتفي بقراءة إجابات النموذج والحكم عليها؟ تخيّل أنك تحكم على مدى "لياقة" عدّاء بمراقبته يجري 100 متر أمامك وتقول "يبدو سريعًا". هذا انطباع، وليس قياسًا. القياس الحقيقي يحتاج **ساعة توقيت** (مقياس محدّد بدقة)، **عدة أشواط** (عينة كافية)، و**مقارنة بزمن سابق مسجَّل بنفس الطريقة** (خط أساس Baseline قابل للمقارنة).

**Perplexity** هي "ساعة التوقيت" الأبسط في عالم اللغة: لا تسأل "هل الإجابة جيدة؟" بل تسأل سؤالًا أضيق وأكثر قابلية للقياس الموضوعي: **"عندما يرى النموذج نصًا حقيقيًا كتبه إنسان، إلى أي درجة كان 'متوقِّعًا' هذا النص مسبقًا؟"** نموذج جيد يقرأ جملة "القطة تشرب..." ويتوقع "الحليب" أو "الماء" بثقة عالية (PPL منخفضة)؛ نموذج ضعيف يتوزّع احتماله على خيارات غريبة كثيرة ("القطة تشرب السيارة؟") فيُفاجأ أكثر (PPL مرتفعة).

لكن "التوقّع الإحصائي الجيد" ليس بالضرورة "الفائدة الفعلية" — وهنا يأتي الفرق الحاسم بين **Intrinsic** (يقيس النموذج بمعزل عن أي مهمة، كـ Perplexity) و**Extrinsic** (يقيس أداءه الفعلي على مخرج حقيقي مقارنةً بما كتبه إنسان، كـ BLEU وROUGE وBERTScore). وبينهما جميعًا تقف **الصرامة الإحصائية**، التي بدونها كل رقم — مهما كان دقيقًا رياضيًا — عديم القيمة إن لم نعرف: هل هذا الفرق حقيقي، أم أننا ببساطة اخترنا عينة اختبار "محظوظة" لصالح أحد النموذجين؟

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ. Perplexity: من الخسارة التي تعرفها جيدًا إلى رقم بديهي

كل نموذج لغوي بنيناه في هذا الكتاب يُدرَّب بتصغير متوسط الانتروبيا المتقاطعة:


> **$\mathcal{L} = - (1) / (N)\sum_{i=1}^{N}logp_{\theta}(x_{i}\mid x_{<i})$**


هذا الرقم بوحدة "نَت" غير بديهي البتة — خسارة 3.1 لا تعني شيئًا مباشرًا لمعظمنا. Perplexity تحوّله بدالة أسّية إلى مقياس له تفسير ملموس:


> **$\mathrm{PPL} = \exp(\mathcal{L})$**


لفهم لماذا هذا التفسير منطقي، تخيّل الحالة المتطرفة: نموذج "أعمى" يوزّع احتمالًا متساويًا 1/K على كل كلمات القاموس البالغ حجمه K دون أي تمييز. عندها:


> **$\mathrm{PPL}_{random} = \exp( - (1) / (N)\sum_{i=1}^{N}\log(1) / (K)) = \exp(logK) = K$**


أي أن Perplexity هذا النموذج الأعمى تساوي **بالضبط** حجم القاموس. فإذا حصل نموذجك الحقيقي على $\mathrm{PPL}=18$ بينما القاموس يحوي 50,000 كلمة، فهذا يعني أن النموذج ضيّق نطاق "حيرته" الفعلية إلى ما يعادل الاختيار بين 18 كلمة متساوية الاحتمال فقط — إنجاز كبير مقارنة بالعشوائية الكاملة، رغم أن الرقم "18" بحدّ ذاته قد يبدو تافهًا للوهلة الأولى.

**تفصيل عملي حاسم:** عند تقييم نص أطول من نافذة سياق النموذج (Context Window)، لا يمكن ببساطة تقطيعه إلى قطع منفصلة تمامًا (كل قطعة تفقد سياق ما قبلها)، لأن هذا يُضخِّم PPL ظلمًا (النموذج "يُفاجأ" في بداية كل قطعة بسبب غياب السياق). الحل المعياري هو **النافذة المنزلقة المتداخلة (Overlapping Sliding Window)**: نُحرِّك نافذة التقييم بخطوة (Stride) أصغر من طول النافذة الكاملة، ونحسب خسارة الرموز "الجديدة" فقط في كل نافذة (تلك التي رأت سياقًا كافيًا من النافذة السابقة)، متجاهلين إعادة حساب خسارة الرموز التي سبق تقييمها.

#### ب. BLEU وROUGE: ركيزتان من عصر ما قبل التضمينات السياقية

كلا المقياسين يقيس **التداخل اللفظي الحرفي بين n-grams**، لكن من زاويتين متعاكستين:

**BLEU** (أصلها الترجمة الآلية) تسأل: "من بين كل n-gram ظهر في **ناتج** النموذج، كم منه موجود فعلًا في المرجع؟" — أي **دقّة (Precision)**:


> **pₙ = (∑₍g∈y^₎min(count₍y^₎(g), count₍y₎(g))) / (∑₍g∈y^₎count₍y^₎(g)), BLEU = BP · exp((1) / (4)∑ₙ₌₁⁴logpₙ)**


مع عقوبة الإيجاز $BP = \min(1, \exp(1 - r/c))$ التي تمنع الغش عبر إنتاج جمل قصيرة جدًا شديدة التحفّظ (جملة من كلمتين فقط قد تحصل على دقّة 100% بسهولة لكنها غير مفيدة).

**ROUGE** (أصلها التلخيص) تسأل السؤال المعاكس: "من بين كل n-gram في **المرجع** (ما كتبه الإنسان)، كم منه التقطه ناتج النموذج؟" — أي **استذكار (Recall)**:


> **ROUGE-N = (∑₍g∈y₎min(count₍y^₎(g), count₍y₎(g))) / (∑₍g∈y₎count₍y₎(g))**


هذا منطقي جدًا للتلخيص: نريد التأكد أن الملخص **غطّى** النقاط المهمة في المرجع، لا فقط أنه لم يقل شيئًا خاطئًا. و**ROUGE-L** تستبدل n-grams الثابتة الطول بأطول تتابع فرعي مشترك (LCS)، فتتسامح مع إعادة ترتيب الكلمات طالما حافظت على تسلسلها النسبي:


> **F₍LCS₎ = ((1 + β²)R₍lcs₎P₍lcs₎) / (R₍lcs₎ + β²P₍lcs₎), R₍lcs₎ = (LCS(y^, y)) / (|y|), P₍lcs₎ = (LCS(y^, y)) / (|y^|)**


**العيب المشترك القاتل لكليهما:** كلاهما **أعمى تمامًا عن المعنى**. "ألغى الموظف الاجتماع" و"أجّل العامل اللقاء" متطابقتان دلاليًا تقريبًا لكن لا تتشاركان كلمة واحدة — BLEU وROUGE ستمنحانهما درجة قريبة من الصفر.

#### ج. BERTScore: الانتقال من "تطابق الحروف" إلى "تطابق المعنى"

الفكرة الجوهرية: استبدل مطابقة النص الخام بمطابقة **التضمينات السياقية** (Contextual Embeddings) الناتجة من نموذج مُدرَّب مسبقًا مثل BERT أو RoBERTa. لكل رمز $x^{i}$ في الناتج نبحث عن أقرب رمز $x_{j}$ في المرجع عبر تشابه جيب التمام:


> **R₍BERT₎ = (1) / (|y|)∑₍xⱼ∈y₎max₍x^ᵢ∈y^₎cos(𝐱ⱼ, x^ᵢ), P₍BERT₎ = (1) / (|y^|)∑₍x^ᵢ∈y^₎max₍xⱼ∈y₎cos(𝐱ⱼ, x^ᵢ)**


> **$F_{BERT} = (2P_{BERT}R_{BERT}) / (P_{BERT} + R_{BERT})$**


لأن BERT يُنتج تضمينات **سياقية** (تختلف قيمة تضمين كلمة "ألغى" حسب الجملة)، فإن "ألغى" و"أجّل" في سياق "اجتماع" تحصلان على تشابه جيب تمام مرتفع رغم اختلافهما حرفيًا بالكامل — وهذا بالضبط ما تعجز BLEU وROUGE عن التقاطه.

#### د. الصرامة الإحصائية: من "رقم واحد" إلى "برهان هندسي"

هذه هي النقطة التي يتجاهلها معظم التقارير الهندسية غير الناضجة. افترض أن نموذجك الجديد (ب) حصل على متوسط $\mathrm{ROUGE}-L = 0.41$ على 200 عينة اختبار، والنموذج القديم (أ) حصل على 0.39. فرق 0.02 — هل هو حقيقي؟

**الحل: Paired Bootstrap Resampling.** بما أن كلا النموذجين قُيِّما على **نفس** عينات الاختبار بالضبط (مقارنة مزدوجة/Paired)، نحسب الفرق **لكل عيّنة على حدة** أولًا:


> **dᵢ = score₍B₎(xᵢ) − score₍A₎(xᵢ), i = 1, …, n**


ثم نُعيد أخذ عينات (بالإحلال) من هذه الفروق ${d_{i}}$ آلاف المرات، ونحسب متوسط كل إعادة أخذ عيّنة:


> **$d¯^{(b)} = (1) / (n)\sum_{i=1}^{n}d_{\sigma_{b}(i)}, b = 1, \dots, B$**


حيث $\sigma_{b}$ اختيار عشوائي بالإحلال من المؤشرات {1, ..., n}. إذا كان 95% من قيم d¯⁽(b)⁾ فوق الصفر (فاصل الثقة لا يحتوي صفرًا)، فالفرق **ذو دلالة إحصائية**. لكن هذا وحده لا يكفي — يجب أيضًا حساب **حجم الأثر (Effect Size)** عبر Cohen's d:


> **$d_{Cohen} = (d¯) / (s_{d}), s_{d} = \sqrt{(1) / (n - 1)\sum_{i}(d_{i} - d¯)^{2}}$**


لأن فرقًا دالًّا إحصائيًا (بفضل عينة اختبار ضخمة جدًا) قد يكون **ضئيلًا عمليًا** (Cohen's d < 0.2) ولا يستحق تعقيد نشر نموذج جديد في الإنتاج من أجله.

### 🔴 الطبقة الثالثة: التعمّق (قابل للتخطي)

**لماذا Bootstrap مُزدوَج (Paired) أدقّ بكثير من Bootstrap غير مُزدوَج هنا؟** لو عاملنا درجات النموذجين كمجموعتين مستقلتين تمامًا (Unpaired)، نُهدر معلومة ثمينة: أن كلا النموذجين واجها **نفس** صعوبة كل عيّنة بالضبط. بعض الأسئلة صعبة جوهريًا على أي نموذج، وبعضها سهل على الجميع — هذا "التباين المشترك" بين النموذجين على كل عيّنة يُلغى تمامًا حين نحسب الفرق على مستوى العيّنة أولًا (Paired)، فيُقلّل التباين الكلي ويمنحنا قوة إحصائية (Statistical Power) أعلى بكثير لاكتشاف فروق حقيقية صغيرة بعينة اختبار بنفس الحجم — وهذا بالضبط سبب كون Paired Bootstrap المعيار الذهبي في أدبيات معالجة اللغة الطبيعية (NLP) لمقارنة الأنظمة.

**ملاحظة منهجية دقيقة حول BERTScore:** اختيار نموذج BERT الأساسي (Backbone) يؤثر بشكل ملموس على النتائج — BERTScore المحسوبة بـ `roberta-large` تختلف رقميًا عن تلك المحسوبة بـ `bert-base-multilingual`. المعيار الصناعي (ورقة Zhang et al. الأصلية) يوصي بنماذج محدّدة لكل لغة، وأي مقارنة بين تقريرين تستخدمان backbones مختلفة غير صالحة منهجيًا — تمامًا كمشكلة اختلاف الـ Tokenizer في Perplexity.

## 4. مثال محلول End-to-End: مقارنة نموذجين على تلخيص تذاكر دعم العملاء

لنبنِ سيناريو واقعيًا بالكامل: فريقك يريد معرفة هل نموذج "مُحسَّن بـ Fine-Tuning" (نحاكيه هنا بإضافة ضجيج بسيط لمحاكاة اختلاف الجودة) أفضل فعلًا من نموذج "أساسي" في تلخيص تذاكر دعم عملاء — بأرقام، وبدلالة إحصائية مُثبَتة.

```python
"""
EvalHarness متكامل: Perplexity + BLEU + ROUGE-L + BERTScore + Paired Bootstrap + Cohen's d
سيناريو واقعي: مقارنة نموذجين لتلخيص تذاكر دعم العملاء.
المكتبات: torch, transformers, numpy
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import Counter

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# الجزء 1: Perplexity بنافذة منزلقة متداخلة
# ============================================================

class PerplexityEvaluator:
    """يحسب PPL على نص طويل عبر نافذة منزلقة، مع تفادي ازدواج حساب الرموز المتداخلة."""

    def __init__(self, model_name: str = "gpt2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.max_length = self.model.config.n_positions

    @torch.no_grad()
    def compute(self, text: str, stride: int = 512) -> float:
        ids = self.tokenizer(text, return_tensors="pt").input_ids
        seq_len = ids.size(1)

        nll_sum, n_tokens, prev_end = 0.0, 0, 0
        for begin in range(0, seq_len, stride):
            end = min(begin + self.max_length, seq_len)
            trg_len = end - prev_end

            input_ids = ids[:, begin:end].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100  # لا نُعيد حساب الرموز المحسوبة سابقًا

            loss = self.model(input_ids, labels=target_ids).loss
            n_valid = (target_ids != -100).sum().item()
            if n_valid > 0:
                nll_sum += loss.item() * n_valid
                n_tokens += n_valid

            prev_end = end
            if end == seq_len:
                break

        return math.exp(nll_sum / n_tokens)


# ============================================================
# الجزء 2: BLEU وROUGE-L من الصفر
# ============================================================

def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(candidate: str, reference: str, max_n: int = 4) -> float:
    cand, ref = candidate.lower().split(), reference.lower().split()
    if not cand:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        c_ng, r_ng = _ngrams(cand, n), _ngrams(ref, n)
        total = sum(c_ng.values())
        if total == 0:
            precisions.append(1e-10)
            continue
        overlap = sum(min(cnt, r_ng.get(g, 0)) for g, cnt in c_ng.items())
        precisions.append(max(overlap / total, 1e-10))

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    c, r = len(cand), len(ref)
    bp = 1.0 if c > r else (math.exp(1 - r / c) if c > 0 else 0.0)
    return bp * geo_mean


def _lcs_length(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]


def compute_rouge_l(candidate: str, reference: str, beta: float = 1.2) -> float:
    cand, ref = candidate.lower().split(), reference.lower().split()
    if not cand or not ref:
        return 0.0
    lcs = _lcs_length(cand, ref)
    recall, precision = lcs / len(ref), lcs / len(cand)
    if recall == 0 and precision == 0:
        return 0.0
    return ((1 + beta**2) * precision * recall) / (recall + beta**2 * precision)


# ============================================================
# الجزء 3: BERTScore (مُبسَّط، عبر تضمينات نموذج محلي لتوضيح الآلية)
# ============================================================

def compute_bertscore_batch(candidates: list[str], references: list[str],
                             lang: str = "en") -> list[float]:
    """
    يستخدم مكتبة bert-score الرسمية (Zhang et al., 2020) إن كانت متوفرة،
    وإلا يعود لتقريب مبسّط عبر تشابه متوسط التضمينات (لأغراض العرض فقط).
    """
    try:
        from bert_score import score as bert_score_fn
        _, _, f1 = bert_score_fn(candidates, references, lang=lang, verbose=False)
        return f1.tolist()
    except ImportError:
        print("⚠️ bert-score غير مثبتة (pip install bert-score)؛ استخدام تقريب مبسّط بديل.")
        from transformers import AutoTokenizer as AT, AutoModel as AM
        tok = AT.from_pretrained("bert-base-uncased")
        mdl = AM.from_pretrained("bert-base-uncased").to(device).eval()

        def embed(text: str) -> torch.Tensor:
            inputs = tok(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            with torch.no_grad():
                out = mdl(**inputs).last_hidden_state.mean(dim=1)
            return F.normalize(out, dim=-1)

        scores = []
        for c, r in zip(candidates, references):
            sim = (embed(c) @ embed(r).T).item()
            scores.append(sim)
        return scores


# ============================================================
# الجزء 4: الصرامة الإحصائية — Paired Bootstrap + Cohen's d
# ============================================================

def paired_bootstrap_test(scores_a: list[float], scores_b: list[float],
                            n_bootstrap: int = 10_000, confidence: float = 0.95,
                            seed: int = 42) -> dict:
    """
    اختبار Bootstrap مُزدوَج: يفترض أن scores_a[i] وscores_b[i] قُيِّما
    على نفس العيّنة i بالضبط (مقارنة مزدوجة، أقوى إحصائيًا من المقارنة المستقلة).
    """
    rng = np.random.default_rng(seed)
    diffs = np.array(scores_b) - np.array(scores_a)
    n = len(diffs)

    observed_mean_diff = diffs.mean()
    bootstrap_means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        bootstrap_means[b] = diffs[idx].mean()

    alpha = 1 - confidence
    lower, upper = np.percentile(bootstrap_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    is_significant = not (lower <= 0 <= upper)

    cohens_d = observed_mean_diff / (diffs.std(ddof=1) + 1e-12)

    return {
        "mean_diff": observed_mean_diff,
        "ci_95": (lower, upper),
        "is_significant": is_significant,
        "cohens_d": cohens_d,
        "effect_size_label": _interpret_cohens_d(cohens_d),
    }


def _interpret_cohens_d(d: float) -> str:
    d = abs(d)
    if d < 0.2:
        return "ضئيل جدًا (قد لا يستحق التعقيد الهندسي للنشر)"
    elif d < 0.5:
        return "صغير"
    elif d < 0.8:
        return "متوسط"
    return "كبير"


# ============================================================
# الجزء 5: السيناريو الكامل — تلخيص تذاكر دعم العملاء
# ============================================================

if __name__ == "__main__":
    # تذاكر دعم عملاء حقيقية (مُصغّرة) + ملخصات مرجعية كتبها موظفو الدعم
    reference_summaries = [
        "Customer requested a refund due to a damaged product received last week.",
        "User cannot log in after resetting their password twice.",
        "Subscription renewal failed because the credit card expired.",
        "Customer asked how to export their data before closing the account.",
        "Shipping was delayed by five days and the customer wants compensation.",
    ]

    # محاكاة ناتج "النموذج الأساسي" (Model A) — أقل دقة، صياغة أبسط
    model_a_outputs = [
        "Customer wants money back, product was broken.",
        "Login problem after password reset.",
        "Card expired so renewal did not work.",
        "Customer wants data before deleting account.",
        "Package was late, customer unhappy.",
    ]

    # محاكاة ناتج "النموذج المُحسَّن" (Model B) — أقرب دلاليًا وتفصيلًا للمرجع
    model_b_outputs = [
        "Customer requested a refund for a damaged item delivered last week.",
        "User is unable to log in after resetting their password two times.",
        "Subscription renewal failed due to an expired credit card.",
        "Customer wants to export their data before account closure.",
        "Delivery was delayed by five days; customer is requesting compensation.",
    ]

    print("=" * 75)
    print("القسم 1: المقاييس اللفظية والدلالية لكل عيّنة")
    print("=" * 75)

    bleu_a = [compute_bleu(o, r) for o, r in zip(model_a_outputs, reference_summaries)]
    bleu_b = [compute_bleu(o, r) for o, r in zip(model_b_outputs, reference_summaries)]
    rouge_a = [compute_rouge_l(o, r) for o, r in zip(model_a_outputs, reference_summaries)]
    rouge_b = [compute_rouge_l(o, r) for o, r in zip(model_b_outputs, reference_summaries)]
    bert_a = compute_bertscore_batch(model_a_outputs, reference_summaries)
    bert_b = compute_bertscore_batch(model_b_outputs, reference_summaries)

    print(f"{'عينة':<6}{'BLEU-A':<10}{'BLEU-B':<10}{'ROUGE-A':<10}{'ROUGE-B':<10}"
          f"{'BERT-A':<10}{'BERT-B':<10}")
    for i in range(len(reference_summaries)):
        print(f"{i+1:<6}{bleu_a[i]:<10.3f}{bleu_b[i]:<10.3f}{rouge_a[i]:<10.3f}"
              f"{rouge_b[i]:<10.3f}{bert_a[i]:<10.3f}{bert_b[i]:<10.3f}")

    print(f"\nمتوسط BLEU    : A={np.mean(bleu_a):.3f} | B={np.mean(bleu_b):.3f}")
    print(f"متوسط ROUGE-L : A={np.mean(rouge_a):.3f} | B={np.mean(rouge_b):.3f}")
    print(f"متوسط BERTScore: A={np.mean(bert_a):.3f} | B={np.mean(bert_b):.3f}")

    print("\n" + "=" * 75)
    print("القسم 2: هل الفرق حقيقي إحصائيًا؟ (Paired Bootstrap على BERTScore)")
    print("=" * 75)

    # ملاحظة منهجية: 5 عينات فقط للتوضيح؛ في الواقع نحتاج مئات العينات
    # لنتائج Bootstrap موثوقة إحصائيًا (انظر قسم الأخطاء الشائعة أدناه)
    result = paired_bootstrap_test(bert_a, bert_b, n_bootstrap=10_000)

    print(f"الفرق المُلاحَظ (B - A)   : {result['mean_diff']:.4f}")
    print(f"فاصل الثقة 95%           : [{result['ci_95'][0]:.4f}, {result['ci_95'][1]:.4f}]")
    print(f"ذو دلالة إحصائية؟       : {'نعم ✅' if result['is_significant'] else 'لا ❌ (عينة صغيرة جدًا هنا)'}")
    print(f"Cohen's d (حجم الأثر)   : {result['cohens_d']:.3f} ({result['effect_size_label']})")

    print("\n" + "=" * 75)
    print("القسم 3: Perplexity كمقياس جوهري مستقل عن المهمة")
    print("=" * 75)

    ppl_eval = PerplexityEvaluator("gpt2")
    sample_text = (
        "The customer service team resolved the issue within 24 hours and "
        "issued a full refund after confirming the product defect through photos."
    )
    ppl = ppl_eval.compute(sample_text)
    print(f"Perplexity (GPT-2) على نص دعم العملاء: {ppl:.2f}")
    print("تذكير: PPL تقيس الطلاقة الإحصائية فقط، وليست مؤشرًا على دقّة التلخيص"
          " أو فائدته — لهذا احتجنا الأقسام 1 و2 أعلاه لتقييم المهمة الفعلية.")
```

لاحظ البنية المنهجية للتقرير الناتج: بدأنا بالمقاييس الخام لكل عيّنة (شفافية كاملة، لا نُخفي التفاصيل خلف متوسط واحد)، ثم انتقلنا للسؤال الأهم إحصائيًا (هل الفرق حقيقي؟ وما حجمه العملي؟)، وأخيرًا وضعنا Perplexity في مكانها الصحيح: مقياس جوهري مفيد لكنه **لا يُغني إطلاقًا** عن تقييم المهمة الفعلية.

## 5. 💡 نصائح وحيل عملية

- **لا تنشر أبدًا رقم مقارنة دون فاصل ثقة أو اختبار دلالة مرافق له.** رقم مجرد مثل "تحسّن ROUGE-L بـ 2%" عديم القيمة الهندسية دون معرفة ما إذا كان هذا الفرق قد يتبخّر مع عينة اختبار مختلفة.
- **استخدم دائمًا Paired Bootstrap، لا Unpaired، عند مقارنة نموذجين على نفس مجموعة الاختبار.** كما شرحنا في 🔴، هذا يمنحك قوة إحصائية أعلى بكثير لاكتشاف فروق حقيقية صغيرة.
- **اجمع بين مقياس حجم الأثر (Cohen's d) ونتيجة الدلالة الإحصائية معًا دائمًا.** فرق دالّ إحصائيًا بحجم أثر "ضئيل جدًا" قد لا يستحق تعقيد وتكلفة نشر نموذج جديد في الإنتاج.
- **لا تقارن Perplexity بين مُرمِّزات مختلفة؛ استخدم Bits-per-Byte كبديل مستقل عن الـ Tokenizer** عند الحاجة لمقارنة عائلات نماذج مختلفة تمامًا.
- **خزّن دائمًا المخرجات الخام (raw outputs) لكل تقييم، وليس فقط الأرقام المجمَّعة النهائية** — ستحتاجها حتمًا لفهم سبب أي نتيجة غير متوقَّعة لاحقًا.

## 6. ⚠️ أخطاء شائعة ومصائد

1. **تشغيل Bootstrap على عينة اختبار صغيرة جدًا (كما في المثال التوضيحي أعلاه بـ 5 عينات فقط) والوثوق بالنتيجة.** Bootstrap يحتاج عشرات أو مئات العينات الأصلية على الأقل ليعطي فاصل ثقة موثوقًا؛ على 5 عينات فقط، فاصل الثقة سيكون واسعًا جدًا وغير حاسم عمليًا (وهذا بالضبط ما ستلاحظه إن شغّلت الكود أعلاه).
2. **الخلط بين "لا دلالة إحصائية" و"لا فرق في الأداء".** عدم وجود دلالة إحصائية قد يعني ببساطة أن حجم العيّنة غير كافٍ لاكتشاف فرق حقيقي صغير، وليس بالضرورة أن النموذجين متطابقان فعليًا في الأداء.
3. **مقارنة Perplexity محسوبة بنوافذ سياق مختلفة الطول دون تنويه.** نموذج بنافذة سياق أطول قد يحصل على PPL أفضل طبيعيًا لأنه يرى سياقًا أوسع، وهذا ليس بالضرورة دليلًا على "نموذج أفضل" بالمعنى المعماري.
4. **استخدام BLEU لتقييم مهمة إبداعية أو محادثة مفتوحة.** كما ناقشنا، BLEU صُمِّمت للترجمة؛ استخدامها لتقييم تنوّع إبداعي مشروع يعاقب أي إجابة لا تطابق صياغة مرجع واحد حرفيًا، حتى لو كانت ممتازة.
5. **اختيار نموذج BERT backbone مختلف بين تجربتين عند حساب BERTScore ثم مقارنة الأرقام مباشرة.** كما نوّهنا في 🔴، هذا يُنتج أرقامًا غير قابلة للمقارنة منهجيًا رغم تطابق اسم المقياس.

## 7. ⚖️ جدول مقارنة: الأدوات الإحصائية والمقاييس معًا

| الأداة/المقياس | يجيب على السؤال | متى تستخدمه | القيد الرئيسي |
|---|---|---|---|
| **Perplexity** | "ما مدى طلاقة النموذج إحصائيًا؟" | مقارنة نماذج لغة أساسية بنفس الـ Tokenizer | لا يقيس فائدة المهمة الفعلية |
| **BLEU/ROUGE** | "كم يتطابق الناتج حرفيًا مع المرجع؟" | ترجمة/تلخيص بمرجع ضيق التنوّع | يعاقب الترادف وإعادة الصياغة الصحيحة |
| **BERTScore** | "كم يتشابه الناتج دلاليًا مع المرجع؟" | أي مهمة توليد مفتوحة نسبيًا | حساس لاختيار backbone؛ أبطأ حسابيًا |
| **Paired Bootstrap** | "هل الفرق المُلاحَظ حقيقي أم ضجيج؟" | أي مقارنة بين نموذجين على نفس بيانات الاختبار | يحتاج عينة اختبار كافية الحجم ليكون حاسمًا |
| **Cohen's d** | "هل الفرق كبير بما يكفي ليكون مهمًا عمليًا؟" | دائمًا، كمكمّل لاختبار الدلالة الإحصائية | لا يُغني عن اختبار الدلالة، بل يكمّله |

## 8. ✅ Checklist أفضل الممارسات

- [ ] لم أعتمد على "التقييم بالعين" وحده في أي قرار هندسي يتعلق بالنشر أو المقارنة بين نموذجين.
- [ ] استخدمت مزيجًا من مقياس لفظي (BLEU/ROUGE) ومقياس دلالي (BERTScore)، لا أحدهما فقط.
- [ ] أرفقت فاصل ثقة أو نتيجة اختبار Paired Bootstrap مع كل رقم مقارنة أنشره في تقرير.
- [ ] حسبت حجم الأثر (Cohen's d) إلى جانب الدلالة الإحصائية لتمييز "الفرق الحقيقي" عن "الفرق المهم عمليًا".
- [ ] تأكدت من أن حجم عينة الاختبار كافٍ (عشرات/مئات العينات على الأقل) قبل الوثوق بنتيجة Bootstrap.
- [ ] لم أقارن قيم Perplexity بين نماذج بمُرمِّزات مختلفة دون تطبيع.
- [ ] وثّقت نموذج BERT الأساسي (backbone) المستخدم في أي حساب BERTScore لضمان قابلية إعادة الإنتاج.
- [ ] احتفظت بالمخرجات الخام لكل تقييم، لا فقط الأرقام المجمَّعة.

## 9. 🎯 أسئلة مقابلات

**س1: فريقك يدّعي أن النموذج الجديد "أفضل" بناءً على تجربة يدوية لعشر محادثات. ما أول ثلاثة أسئلة تطرحها لتقييم مصداقية هذا الادّعاء؟**

> (1) هل العشر محادثات مُختارة عشوائيًا أم مُنتقاة يدويًا (مما قد يُدخل تحيّز اختيار)؟ (2) هل جُرِّب النموذجان على **نفس** المحادثات بالضبط (مقارنة مزدوجة) أم على عيّنات مختلفة؟ (3) هل استُخدم أي مقياس كمّي (BLEU/ROUGE/BERTScore) أو كان الحكم انطباعيًا بحتًا؟ بدون إجابات واضحة ومقنعة على هذه الأسئلة، وبدون اختبار دلالة إحصائية على عيّنة أكبر بكثير من 10، هذا الادّعاء غير كافٍ لاتخاذ قرار هندسي.

**س2: ما الفرق الجوهري بين BLEU وROUGE من ناحية الاتجاه الرياضي للقياس (Precision مقابل Recall)، ولماذا يناسب كل منهما مهمة مختلفة؟**

> BLEU تحسب **دقّة (Precision)**: من بين كل n-gram في ناتج النموذج، كم منه موجود في المرجع — تناسب الترجمة حيث نريد التأكد أن كل ما قاله النموذج **صحيح ومطابق**. ROUGE تحسب **استذكار (Recall)**: من بين كل n-gram في المرجع، كم منه التقطه الناتج — تناسب التلخيص حيث نريد التأكد أن الناتج **غطّى** النقاط المهمة في النص الأصلي، حتى لو لم يستخدم نفس الصياغة الحرفية بالضبط.

**س3: لماذا نفضّل Paired Bootstrap على Unpaired Bootstrap عند مقارنة نموذجين على نفس مجموعة بيانات الاختبار؟**

> لأن Paired Bootstrap يحسب الفرق على مستوى **كل عيّنة فردية** أولًا (حيث كلا النموذجين واجها بالضبط نفس صعوبة تلك العيّنة)، مما يُلغي التباين المشترك الناتج عن تفاوت صعوبة العينات نفسها، ويُبقي فقط التباين الناتج عن الفرق الفعلي بين النموذجين. هذا يمنح الاختبار **قوة إحصائية أعلى** (قدرة أكبر على اكتشاف فروق حقيقية صغيرة) مقارنة بمعاملة درجات النموذجين كمجموعتين مستقلتين تمامًا، وهو ما تتطلبه حالة الاختبار المزدوج هنا أصلًا لأنه نفس عينة الاختبار بالضبط.

**س4: ما تفسيرك لنموذج يحصل على Perplexity ممتازة (منخفضة جدًا) لكنه يُنتج ملخصات تلخيص رديئة الجودة فعليًا حسب تقييم المستخدمين؟**

> هذا يوضّح الفرق الجوهري بين Intrinsic وExtrinsic evaluation. Perplexity المنخفضة تعني فقط أن النموذج "طليق" إحصائيًا — يتوقع الكلمة التالية بثقة عالية استنادًا لأنماط اللغة الشائعة، وربما حتى ينتج نصًا نحويًا سليمًا تمامًا. لكن هذا لا يضمن إطلاقًا أن المحتوى **صحيح واقعيًا، أو مفيد للمهمة المحددة (التلخيص)، أو خالٍ من الهلوسة**. يمكن لنموذج أن يكون طليقًا جدًا في توليد جمل متماسكة نحويًا لكنها عديمة الفائدة أو حتى خاطئة في محتواها — لهذا نحتاج دائمًا مقاييس Extrinsic (مرتبطة بالمهمة الفعلية) إلى جانب أي مقياس Intrinsic.

**س5: متى يكون حجم الأثر (Cohen's d) أكثر أهمية من اختبار الدلالة الإحصائية نفسه في قرار هندسي عملي؟**

> عندما تكون عينة الاختبار ضخمة جدًا (آلاف أو عشرات آلاف العينات)، يصبح من السهل جدًا الحصول على دلالة إحصائية (p-value صغيرة جدًا) حتى لفروق ضئيلة جدًا عمليًا (مثلًا تحسّن 0.1% في ROUGE-L)، لأن الاختبارات الإحصائية تزداد حساسية مع زيادة حجم العيّنة. في هذه الحالة، حجم الأثر (Cohen's d) هو من يخبرنا فعليًا "هل هذا الفرق **يستحق** تكلفة إعادة تدريب، إعادة نشر، واختبار نموذج جديد في الإنتاج؟" — فرق دالّ إحصائيًا لكن بحجم أثر "ضئيل جدًا" غالبًا لا يبرر هذه التكلفة الهندسية والتشغيلية.

## 10. 🧪 تمرين عملي

**المشروع الأساسي:** وسّع كود `EvalHarness` أعلاه ليعمل على مجموعة بيانات تلخيص حقيقية أكبر (مثل `cnn_dailymail` من مكتبة `datasets`، خذ 100-200 عيّنة على الأقل):
1. ولِّد ملخصات من نموذجين مختلفين فعليًا (مثل `facebook/bart-large-cnn` مقابل `t5-small` المضبوط بدقة أقل).
2. احسب BLEU وROUGE-L وBERTScore لكل عيّنة من النموذجين.
3. طبّق `paired_bootstrap_test` على كل مقياس من الثلاثة، وقارن: هل تتفق المقاييس الثلاثة على وجود فرق دالّ إحصائيًا؟ أم يختلف الاستنتاج باختلاف المقياس؟
4. احسب Cohen's d لكل مقياس وفسّر: هل الفروق التي وجدتها "دالة لكن ضئيلة"، أم "دالة وذات أهمية عملية حقيقية"؟

**تحدٍّ للمتقدمين:** نفّذ **اختبار التبديل (Permutation Test)** كبديل لـ Bootstrap: بدلاً من إعادة أخذ عينة بالإحلال، اخلط عشوائيًا (دون إحلال) تسميات "نموذج أ/نموذج ب" لكل زوج من الدرجات آلاف المرات، واحسب توزيع الفروق تحت فرضية العدم الصريحة (لا فرق حقيقي بين النموذجين). قارن فاصل الثقة والدلالة الناتجة من الطريقتين (Bootstrap وPermutation) على نفس البيانات — هل تتفقان؟ في أي الحالات تتوقع أن تختلف الطريقتان؟

## 11. 🔗 جسر صريح للفصل التالي

لقد بنينا الآن صندوق أدوات إحصائي ورياضي متين: نعرف كيف نقيس الطلاقة (Perplexity)، كيف نقارن ناتجًا بمرجع (BLEU/ROUGE/BERTScore)، وكيف نثبت أن فرقًا بين نموذجين حقيقي لا وهمي (Paired Bootstrap وCohen's d). لكن كل هذا يفترض وجود **مرجع** نقارن به — إجابة بشرية مكتوبة مسبقًا نقيس التطابق معها.

فماذا لو أردنا الإجابة على سؤال مختلف تمامًا: **"هل يملك هذا النموذج معرفة موسوعية واسعة بالفيزياء والقانون والطب؟"** أو **"هل يستطيع حل مسألة رياضية متعددة الخطوات بنفسه؟"** أو **"هل يستطيع كتابة دالة برمجية تعمل فعليًا عند تنفيذها؟"** — هذه ليست أسئلة "قارن بمرجع نصي"، بل أسئلة تحتاج **معايير قياس معيارية (Standardized Benchmarks)** صُمِّمت بعناية من مجتمع البحث العالمي ليقيس بها الجميع نماذجهم بنفس المسطرة بالضبط.

هذا بالضبط ما يفتحه الفصل القادم — **الفصل 46: معايير القياس الكبرى (MMLU, HellaSwag, GSM8K, HumanEval)** — حيث سننتقل من "كيف نحسب مقياسًا بأنفسنا؟" إلى "ما الأرقام الأربعة التي يتسابق عليها OpenAI وGoogle وMeta في كل تقرير تقني، وماذا تعني فعلًا خلف الكواليس؟"

## 12. 📚 مراجع للتعمّق

- **Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002).** *"BLEU: a Method for Automatic Evaluation of Machine Translation."* ACL.
- **Lin, C.-Y. (2004).** *"ROUGE: A Package for Automatic Evaluation of Summaries."* ACL Workshop.
- **Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020).** *"BERTScore: Evaluating Text Generation with BERT."* ICLR.
- **Jelinek, F., Mercer, R. L., Bahl, L. R., & Baker, J. K. (1977).** *"Perplexity—a measure of the difficulty of speech recognition tasks."*
- **Efron, B., & Tibshirani, R. J. (1994).** *"An Introduction to the Bootstrap."* Chapman & Hall — المرجع الإحصائي الأساسي لتقنيات Bootstrap المُستخدمة هنا.
- **Koehn, P. (2004).** *"Statistical Significance Tests for Machine Translation Evaluation."* EMNLP — ورقة تطبيقية محورية في استخدام Bootstrap Resampling لمقارنة أنظمة NLP تحديدًا.
- **Cohen, J. (1988).** *"Statistical Power Analysis for the Behavioral Sciences."* — المرجع الأصلي لمفهوم Cohen's d وحجم الأثر.
- توثيق مكتبة `evaluate` من Hugging Face، ومكتبة `bert-score` الرسمية على GitHub.

🎬 **والآن، بعد أن أتقنت أدوات القياس والصرامة الإحصائية، حان وقت استخدامها على أرض الاختبار الحقيقية العالمية: المعايير القياسية الكبرى التي تحدّد مكانة كل نموذج في سباق الذكاء الاصطناعي.**


================================================================================================================================================

---

- **تجربة Python:** [`chapter_45.py`](../../../book_code/examples/chapters/chapter_45.py)
- **دفتر تفاعلي:** [`chapter_45.ipynb`](../../../book_code/notebooks/chapters/chapter_45.ipynb)
