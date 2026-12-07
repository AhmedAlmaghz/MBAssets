# <span class="chapter-number">38 / 69</span> الفصل 38: استراتيجيات التوليد (Decoding Strategies) {#chapter-38 .chapter-title}

![خريطة الفصل 38: الفصل 38: استراتيجيات التوليد (Decoding Strategies)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-38.svg){.mind-map}

![مخطط مفاهيم الفصل 38: الفصل 38: استراتيجيات التوليد (Decoding Strategies)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-38.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل أنك دربت نموذجًا لغويًا رائعًا. الخسارة انخفضت كما يجب، الـ Perplexity ممتاز، وكل المقاييس على مجموعة التحقق تقول لك: "عمل رائع!". تنشر النموذج في الإنتاج، تكتب له أول Prompt... ويخرج لك هذا:

> "أنا أحب أنا أحب أنا أحب البرمجة البرمجة البرمجة..."

أو في الطرف الآخر، تجرّب إعدادًا مختلفًا فيخرج لك:

> "القطة الحاسوب يطير البرتقالي لأن الديناصور يحسب 7 ضرب أخضر..."

ما الذي حدث؟ النموذج نفسه، الأوزان نفسها، الـ Prompt نفسه تقريبًا — لكن النتيجة تراوحت بين **الملل القاتل** و**الهذيان التام**. السر لا يكمن في النموذج، بل في **كيف تحوّل توزيعًا احتماليًا فوق 50000 أو 100000 كلمة إلى كلمة واحدة فعلية تُكتب على الشاشة**. هذه هي مهمة **استراتيجية التوليد (Decoding Strategy)**، وهي واحدة من أكثر القرارات الهندسية التي يُستهان بها، رغم أنها تحدد الفرق بين منتج يبدو ذكيًا ومنتج يبدو معطوبًا.

هذا سؤال كلاسيكي في مقابلات هندسة الـ LLMs: *"ما الفرق بين Top-k وTop-p؟ ولماذا لا نستخدم Beam Search دائمًا بما أنه يبحث عن "الأفضل"؟"* إذا لم تفهم الرياضيات والحدس خلف كل استراتيجية، ستجيب إجابة سطحية. أما إذا فهمتها، فستستطيع أن تشرح لماذا ChatGPT لا يكرر نفسه أبدًا تقريبًا، ولماذا الكود المُولَّد يجب أن يكون شبه حتمي بينما القصة الإبداعية يجب أن تتنفس عشوائية مضبوطة.

هذا الفصل هو خاتمة الجزء السابع (الضبط والمحاذاة). بعد أن أمضينا فصولًا كاملة في **تعليم** النموذج ماذا يقول (SFT، RLHF، DPO، KTO، ORPO)، حان وقت السؤال الأخير والمكمِّل: بعد أن يُنتج النموذج توزيعه الاحتمالي، **كيف نقرر فعليًا ما الذي يُكتب؟**

---


---

## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الأولى: الحدس

في كل خطوة توليد، النموذج لا يعطيك كلمة — بل يعطيك **رأيًا احتماليًا** حول كل كلمة ممكنة في قاموسه. لو كان القاموس 50000 كلمة، فأنت تحصل على 50000 رقم (logits) يمكن تحويلها عبر softmax إلى توزيع احتمالي يجمع إلى 1.

السؤال الذي يبدو بديهيًا: "لماذا لا نأخذ الكلمة الأعلى احتمالًا دائمًا؟" هذا بالضبط ما يفعله **Greedy Decoding**. المشكلة؟ تخيّل أنك تكتب جملة وفي كل كلمة تختار الخيار "الأكثر توقّعًا إحصائيًا" — ستحصل على نص يشبه متوسط كل ما قرأه النموذج: مملّ، متكرر، يفتقر للمفاجأة. الباحثون لاحظوا ظاهرة غريبة اسمها **Neural Text Degeneration**: النص المُولَّد بـ Greedy أو Beam Search عالي الاحتمالية يدخل في حلقات تكرار لا نهائية، لأن النموذج بمجرد أن "يقول" شيئًا، يصبح احتمال إعادته مرتفعًا جدًا (التكرار الذاتي يعزز نفسه).

في المقابل، الكلام البشري الحقيقي **ليس** الخيار الأعلى احتمالًا في كل مرة! نحن نتفاجأ، نُدخل كلمات أقل توقّعًا، نغيّر المسار. هذا ما تحاول **استراتيجيات العيّنة العشوائية (Sampling)** محاكاته: بدلًا من أخذ القمة دائمًا، نأخذ عيّنة عشوائية من التوزيع، لكن بذكاء — لا نريد عشوائية كاملة (ستنتج هذيانًا)، بل عشوائية **مُقيَّدة بمنطقة معقولة** من التوزيع.

وبين الحتمية الكاملة والعشوائية الكاملة، تقع كل الأدوات التي سنتعلمها: Temperature تتحكم بـ"حدة" التوزيع، Top-k وTop-p يحددان "أين تقف منطقة الاختيار المعقولة"، وBeam Search يحاول أن يكون أذكى من Greedy بالبحث عن عدة مسارات بدلًا من واحد.

### 🟡 الطبقة الثانية: الآلية والرياضيات

#### أ) Greedy Decoding

في كل خطوة زمنية t:


> **y^₍t₎ = \argmax₍w∈V₎P(w∣y₍<t₎, x)**


بسيط، سريع (لا يحتاج أي حسابات إضافية)، لكنه **جشع محليًا وليس أمثل عالميًا**: اختيار الكلمة الأعلى احتمالًا الآن قد يقودك إلى مسار أسوأ لاحقًا، بينما كلمة أقل احتمالًا الآن كانت ستفتح الباب لمسار أفضل إجمالًا.

#### ب) Beam Search

بدلًا من الاحتفاظ بمسار واحد، نحتفظ بـ B مسارات (Beams) في كل خطوة. في كل توسعة، نحسب لكل مسار من الـ B احتمالات كل الكلمات الممكنة، ثم نختار أفضل B مسارات جديدة إجمالًا من بين B × |V| احتمال:


> **score(y₍1:t₎) = ∑ᵢ₌₁ᵗlogP(yᵢ∣y₍<i₎, x)**


لاحظ استخدام **log-probability** بدلًا من الاحتمال المباشر — لأن ضرب احتمالات صغيرة جدًا كثيرًا يسبب Underflow رقميًا، بينما الجمع في فضاء اللوغاريتم مستقر عدديًا.

مشكلة مهمة: جمع log-probabilities يُحابي **المسارات الأقصر** (لأن كل حد جديد سالب، فكل كلمة إضافية تُنقص المجموع). الحل: **Length Penalty**:


> **score₍norm₎(y₍1:t₎) = (∑ᵢ₌₁ᵗlogP(yᵢ∣y₍<i₎, x)) / (t⁽α⁾)**


حيث $\alpha\in[0, 1]$ عادة. عند $\alpha = 0$ لا تطبيع، وعند $\alpha = 1$ تطبيع كامل بطول التسلسل (متوسط log-prob).

**لماذا لا نستخدم Beam Search دائمًا؟** لأنه رغم أنه "يبحث عن الأفضل إحصائيًا"، إلا أن النص الأعلى احتمالية **ليس بالضرورة الأكثر طبيعية بشرية**. ورقة Holtzman et al. (2019) أظهرت تجريبيًا أن زيادة عدد الـ Beams في التوليد المفتوح (قصص، محادثات) تجعل النص **أسوأ**: يدخل في تكرارات واضحة لأن أعلى مسار احتمالي غالبًا يحتوي على عبارات متكررة بذاتها معزِّزة.

#### ج) Temperature Scaling

قبل تطبيق softmax، نقسم الـ logits على معامل حرارة T:


> **$P_{T}(w) = (\exp(z_{w}/T)) / (\sum_{i}\exp(z_{i}/T))$**


$- T \to 0$: التوزيع يقترب من One-hot على الـ argmax (يصبح Greedy فعليًا).
- T = 1: التوزيع الأصلي كما خرج من النموذج.
- T>1: التوزيع "يُسطَّح" — الفروقات بين الاحتمالات تتقلص، فتزيد فرصة اختيار كلمات أقل احتمالًا (تنوّع أكبر، لكن خطر الهذيان أكبر).

الحدس الفيزيائي (من ميكانيكا الإحصاء التي استُعير منها المصطلح): درجة حرارة منخفضة = جزيئات "منظمة" قريبة من حالة الطاقة الدنيا (حتمية)، درجة حرارة مرتفعة = فوضى واحتمالات متقاربة.

#### د) Top-k Sampling

بدلًا من أخذ عيّنة من كامل التوزيع (50000 احتمال، معظمها ضئيل جدًا لكنه غير صفري)، نقتصر على أعلى k رمزًا فقط، نعيد تطبيع احتمالاتها لتجمع إلى 1، ثم نأخذ عيّنة من هذه المجموعة المصغّرة:


> **Vₖ = {w:w من أعلى k احتمالًا}, P₍top-k₎(w) = {(P(w)) / (∑₍w⁽′⁾∈Vₖ₎P(w⁽′⁾))w∈Vₖ0غير ذلك**


المشكلة؟ k **ثابت** لكل خطوة، بينما شكل التوزيع يتغيّر جذريًا من خطوة لأخرى! أحيانًا يكون النموذج شديد الثقة (احتمال 0.95 لكلمة واحدة، والباقي ضئيل جدًا) — هنا أخذ أعلى 50 كلمة قد يُدخل كلمات سيئة جدًا بالخطأ. وأحيانًا يكون التوزيع مسطحًا جدًا (لا توجد كلمة واضحة، عدة خيارات متقاربة) — هنا تقييده بـ 50 فقط قد يكون قاسيًا أكثر من اللازم.

#### هـ) Top-p (Nucleus) Sampling — الحل الديناميكي

هذا ما اقترحه Holtzman et al. (2019): بدلًا من عدد ثابت من الكلمات، نأخذ **أصغر مجموعة من الكلمات (مرتّبة تنازليًا) التي يصل مجموع احتمالاتها إلى عتبة p**:


> **V₍p₎ = أصغر مجموعة$\subseteq V$ بحيث $\sum_{w\in V_{p}}P(w) \ge p$**


ثم نعيد التطبيع ونأخذ عيّنة من $V_{p}$ فقط. ميزته الجوهرية: **الحجم يتكيّف تلقائيًا مع شكل التوزيع**. إذا كان النموذج واثقًا جدًا (كلمة واحدة تحمل 0.9)، فـ $V_{p}$ عند p = 0.9 قد تحتوي على كلمة أو كلمتين فقط. إذا كان التوزيع مسطحًا، $V_{p}$ قد تحتوي على مئات الكلمات. هذا بالضبط ما يحاكي الطبيعة البشرية: أحيانًا الجواب شبه مؤكد، وأحيانًا هناك احتمالات كثيرة معقولة.

القيم الشائعة عمليًا: $p\in[0.9, 0.95]$.

#### و) Min-p Sampling (تقنية حديثة)

بديل أبسط حسابيًا ظهر لاحقًا: بدلًا من عتبة تراكمية، نضع عتبة **نسبية لأعلى احتمال**:


> **$V_{\min-p} = {w:P(w) \ge p_{\min} \cdot P_{\max}}$**


حيث $P_{\max}$ هو أعلى احتمال في التوزيع. هذا يتكيّف أيضًا ديناميكيًا لكنه أرخص حسابيًا (لا حاجة للترتيب الكامل والتراكم).

#### ز) أدوات مساعدة: Repetition Penalty وNo-Repeat N-gram

**Repetition Penalty** (من Keskar et al., CTRL): نُعاقب logits الرموز التي ظهرت سابقًا في التسلسل المولَّد:


> **z₍w₎⁽′⁾ = {z₍w₎/θz₍w₎>0z₍w₎ · θz₍w₎ ≤ 0إذا كان w ظهر سابقًا**


حيث $\theta>1$ (عادة 1.1–1.3). هذا يُضعف احتمال إعادة رموز ظهرت سابقًا، بغض النظر عن استراتيجية أخذ العينة المستخدمة.

**No-Repeat N-gram Blocking**: قاعدة صارمة أكثر — امنع تمامًا أي رمز من شأنه أن يُنتج تكرار n-gram (مثلًا 3 كلمات متتالية) ظهر مسبقًا في النص.

### 🔴 الطبقة الثالثة: تعمّق قابل للتخطي — Mirostat

كل ما سبق يتحكم بـ"**شكل**" التوزيع المسموح به، لكن لا شيء منه يضمن أن **جودة النص** (مقاسة بالحيرة/Perplexity) تبقى مستقرة عبر طول النص الطويل. **Mirostat** (Basu et al., 2020) يقترح حلقة تحكم (Control Loop) تستهدف قيمة حيرة ثابتة τ مباشرة: يراقب الانحراف بين الحيرة الفعلية للرمز المُختار وبين τ المستهدفة، ويُعدّل عتبة Top-k ديناميكيًا في كل خطوة بناءً على تقدير أسّي لمعامل زپف (Zipf) للتوزيع. هذا يحل مشكلة ظهرت تجريبيًا: النصوص الطويلة المولَّدة بـ Top-p/Top-k ثابتين تميل إما للتكرار الممل (حيرة منخفضة جدًا) أو للتشتت (حيرة مرتفعة جدًا) مع تقدّم الطول، بينما Mirostat يحافظ على "منطقة حيرة" مستهدفة طوال التوليد. لن نغوص في اشتقاقه الكامل هنا، لكن سنطبّق نسخة مبسطة في تمرين التحدي.

---

## 4. مثال محلول End-to-End

لنبنِ محرّك توليد كامل من الصفر، يطبّق كل الاستراتيجيات يدويًا فوق نموذج حقيقي، ثم نقارن النتائج جنبًا إلى جنب.

```python
"""
محرك استراتيجيات التوليد (Decoding Engine) من الصفر
يعمل فوق أي نموذج Causal LM من Hugging Face
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# يمكن استبدال الاسم بـ "gpt2" أو أي نموذج عربي آخر متوافق
MODEL_NAME = "aubmindlab/aragpt2-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ---------------------------------------------------------------------
# 1) إعدادات التوليد الموحّدة
# ---------------------------------------------------------------------
@dataclass
class GenerationConfig:
    max_new_tokens: int = 40
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    min_p: Optional[float] = None
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    do_sample: bool = False
    seed: Optional[int] = None


# ---------------------------------------------------------------------
# 2) الأدوات المساعدة: عقوبة التكرار، حجب n-grams، الفلاتر
# ---------------------------------------------------------------------
def apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    """يعاقب الرموز التي ظهرت سابقًا في التسلسل."""
    if penalty == 1.0:
        return logits
    logits = logits.clone()
    seen_tokens = torch.unique(generated_ids)
    seen_logits = logits[seen_tokens]
    penalized = torch.where(seen_logits > 0, seen_logits / penalty, seen_logits * penalty)
    logits[seen_tokens] = penalized
    return logits


def block_repeated_ngrams(
    logits: torch.Tensor, generated_ids: torch.Tensor, n: int
) -> torch.Tensor:
    """يمنع تمامًا أي رمز يُنتج تكرار n-gram ظهر مسبقًا."""
    if n <= 0 or generated_ids.size(0) < n - 1:
        return logits
    ids = generated_ids.tolist()
    ngram_to_next = {}
    for i in range(len(ids) - n + 1):
        prefix = tuple(ids[i : i + n - 1])
        next_token = ids[i + n - 1]
        ngram_to_next.setdefault(prefix, set()).add(next_token)

    current_prefix = tuple(ids[-(n - 1):]) if n > 1 else tuple()
    banned_tokens = ngram_to_next.get(current_prefix, set())
    if banned_tokens:
        logits = logits.clone()
        for tok in banned_tokens:
            logits[tok] = float("-inf")
    return logits


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """يُبقي فقط أعلى k رمزًا، ويحوّل الباقي إلى -inf."""
    if not k or k <= 0:
        return logits
    k = min(k, logits.size(-1))
    top_values, _ = torch.topk(logits, k)
    min_keep_value = top_values[-1]
    return torch.where(
        logits < min_keep_value, torch.full_like(logits, float("-inf")), logits
    )


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus Sampling: يُبقي أصغر مجموعة تجمع احتمالها >= p."""
    if not p or p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # نريد إبقاء أول رمز يتجاوز العتبة p أيضًا (لذا نزيح القناع يمينًا)
    sorted_mask_to_remove = cumulative_probs > p
    sorted_mask_to_remove[..., 1:] = sorted_mask_to_remove[..., :-1].clone()
    sorted_mask_to_remove[..., 0] = False

    mask_to_remove = torch.zeros_like(logits, dtype=torch.bool)
    mask_to_remove.scatter_(0, sorted_indices, sorted_mask_to_remove)
    return logits.masked_fill(mask_to_remove, float("-inf"))


def min_p_filter(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """Min-p Sampling: عتبة نسبية لأعلى احتمال في التوزيع."""
    if not min_p or min_p <= 0.0:
        return logits
    probs = F.softmax(logits, dim=-1)
    threshold = min_p * probs.max()
    return logits.masked_fill(probs < threshold, float("-inf"))


# ---------------------------------------------------------------------
# 3) حلقة التوليد الموحّدة (Greedy + Sampling)
# ---------------------------------------------------------------------
@torch.no_grad()
def generate(prompt: str, config: GenerationConfig) -> str:
    if config.seed is not None:
        torch.manual_seed(config.seed)

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated = input_ids[0]
    past_key_values = None
    eos_id = tokenizer.eos_token_id

    for _ in range(config.max_new_tokens):
        if past_key_values is None:
            model_inputs = generated.unsqueeze(0)
        else:
            model_inputs = generated[-1:].unsqueeze(0)

        outputs = model(
            input_ids=model_inputs, past_key_values=past_key_values, use_cache=True
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[0, -1, :]

        logits = apply_repetition_penalty(logits, generated, config.repetition_penalty)
        logits = block_repeated_ngrams(logits, generated, config.no_repeat_ngram_size)

        if config.do_sample:
            logits = logits / max(config.temperature, 1e-5)
            logits = top_k_filter(logits, config.top_k)
            logits = top_p_filter(logits, config.top_p)
            logits = min_p_filter(logits, config.min_p)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=0)
        if eos_id is not None and next_token.item() == eos_id:
            break

    return tokenizer.decode(generated, skip_special_tokens=True)


# ---------------------------------------------------------------------
# 4) Beam Search من الصفر (تعليمي — بدون تحسين الأداء الإنتاجي)
# ---------------------------------------------------------------------
@dataclass
class Beam:
    tokens: torch.Tensor
    log_prob: float
    finished: bool = False


@torch.no_grad()
def beam_search_decode(
    prompt: str,
    num_beams: int = 4,
    max_new_tokens: int = 40,
    length_penalty: float = 0.8,
) -> str:
    eos_id = tokenizer.eos_token_id
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)[0]
    beams = [Beam(tokens=input_ids, log_prob=0.0)]

    def normalized_score(beam: Beam) -> float:
        length = beam.tokens.size(0)
        return beam.log_prob / (length ** length_penalty)

    for _ in range(max_new_tokens):
        candidates = []
        for beam in beams:
            if beam.finished:
                candidates.append(beam)
                continue
            outputs = model(input_ids=beam.tokens.unsqueeze(0))
            log_probs = F.log_softmax(outputs.logits[0, -1, :], dim=-1)
            topk_log_probs, topk_ids = torch.topk(log_probs, num_beams)
            for lp, tok_id in zip(topk_log_probs.tolist(), topk_ids.tolist()):
                new_tokens = torch.cat(
                    [beam.tokens, torch.tensor([tok_id], device=device)]
                )
                candidates.append(
                    Beam(
                        tokens=new_tokens,
                        log_prob=beam.log_prob + lp,
                        finished=(tok_id == eos_id),
                    )
                )

        candidates.sort(key=normalized_score, reverse=True)
        beams = candidates[:num_beams]

        if all(b.finished for b in beams):
            break

    best_beam = max(beams, key=normalized_score)
    return tokenizer.decode(best_beam.tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------
# 5) التجربة المقارنة: نفس الـ Prompt، استراتيجيات مختلفة
# ---------------------------------------------------------------------
if __name__ == "__main__":
    prompt = "في يوم من الأيام، كان هناك مهندس يحاول بناء نموذج لغوي، وفجأة"

    experiments = {
        "Greedy": GenerationConfig(do_sample=False),
        "Temperature=1.5 (عشوائية عالية)": GenerationConfig(
            do_sample=True, temperature=1.5, seed=42
        ),
        "Top-k=50": GenerationConfig(
            do_sample=True, temperature=1.0, top_k=50, seed=42
        ),
        "Top-p=0.9": GenerationConfig(
            do_sample=True, temperature=1.0, top_p=0.9, seed=42
        ),
        "متوازن (top_k=50, top_p=0.9, temp=0.8, rep_penalty=1.2)": GenerationConfig(
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            seed=42,
        ),
    }

    for name, cfg in experiments.items():
        text = generate(prompt, cfg)
        print(f"\n=== {name} ===\n{text}")

    beam_text = beam_search_decode(prompt, num_beams=5, max_new_tokens=40)
    print(f"\n=== Beam Search (B=5) ===\n{beam_text}")
```

**الاستخدام الإنتاجي**: في الواقع العملي، نادرًا ما نكتب حلقة التوليد يدويًا (فعلنا ذلك هنا للتعلّم). في الإنتاج، نستخدم `model.generate()` المُحسَّن من Hugging Face، الذي يطبّق المنطق نفسه لكن بكفاءة أعلى (Cache محسّن، دعم Batch، GPU Kernels مُحسَّنة):

```python
inputs = tokenizer(prompt, return_tensors="pt").to(device)

output_ids = model.generate(
    **inputs,
    max_new_tokens=40,
    do_sample=True,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    num_beams=1,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))

# مكافئ Beam Search الإنتاجي:
output_ids_beam = model.generate(
    **inputs,
    max_new_tokens=40,
    num_beams=5,
    length_penalty=0.8,
    early_stopping=True,
    no_repeat_ngram_size=3,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(output_ids_beam[0], skip_special_tokens=True))
```

لاحظ التطابق المعماري بين كودنا اليدوي ومعاملات `generate()` — فهمك لما يحدث "تحت الغطاء" يجعلك تضبط هذه المعاملات بثقة بدلًا من التخمين العشوائي.

---

## 5. 💡 نصائح وحيل عملية

- **الترتيب مهم**: طبّق Repetition Penalty ثم Temperature ثم Top-k ثم Top-p (أو min-p) بهذا التسلسل تقريبًا. تطبيق Temperature بعد التقييد بـ Top-k/Top-p يُغيّر التوزيع النسبي داخل المجموعة المختارة فقط.
- **ادمج Top-k وTop-p معًا**: تطبيق Top-k أولًا (مثلًا 50) كحماية ضد الذيل الطويل جدًا، ثم Top-p (مثلًا 0.9) للتكيّف الديناميكي، يُعطي غالبًا أفضل النتائج عمليًا — هذا تمامًا ما يفعله GPT الافتراضي تقريبًا.
- **للكود والرياضيات والاستخراج المنظّم (JSON)**: استخدم `temperature` منخفضة جدًا (0.0–0.3) أو حتى Greedy الصِرف. العشوائية هنا عدوّك — صيغة كود صحيحة واحدة أفضل من عشر احتمالات "مبدعة".
- **للمحادثة العامة**: $temperature=0.7$, `top_p=0.9` نقطة انطلاق ممتازة شبه معيارية في الصناعة.
- **للكتابة الإبداعية/الشعر**: ارفع `temperature` إلى 1.0–1.3 مع `top_p=0.95` للسماح بمفاجآت لغوية.
- **استخدم seed ثابتًا** عند تصحيح الأخطاء (Debugging) أو كتابة اختبارات (Unit Tests) للتوليد — وإلا ستطارد نتائج غير قابلة لإعادة الإنتاج.
- **انتبه للـ Batch Generation**: عند توليد عدة تسلسلات معًا، تأكد أن الـ padding من جهة اليسار (`tokenizer.padding_side = "left"`) للنماذج Causal، وإلا ستُفسد الـ Attention Mask حسابات المواضع.
- **Beam Search + Sampling معًا ممكن**: `num_beams > 1` مع `do_sample=True` يُنتج ما يُعرف بـ **Beam Sampling**، مفيد أحيانًا في الترجمة الآلية للتوازن بين الجودة والتنوع.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| ضبط `top_p=1.0` ظنًا أنها "القيمة الآمنة القصوى" | عند p = 1.0 تُؤخذ كل المفردات — الفلتر لا يفعل شيئًا فعليًا | استخدم قيمة فعلية بين 0.85–0.95 |
| استخدام Beam Search في Chatbot مفتوح | يُنتج تكرارات واضحة وجملًا "متحذلقة" غير طبيعية (Degeneration) | استخدم Top-p/Top-k للتوليد المفتوح، احفظ Beam Search للترجمة/التلخيص |
| نسيان `repetition_penalty` في توليد نص طويل | النموذج يدخل حلقة تكرار ذاتي معزِّز خاصة عند `temperature` منخفضة | طبّق `repetition_penalty≈1.1–1.3` أو `no_repeat_ngram_size=3` |
| تطبيق Temperature = 0 حرفيًا في القسمة | قسمة على صفر → `inf`/`nan` في الـ logits | استخدم `max(temperature, 1e-5)` أو حوّل تلقائيًا إلى Greedy عند T=0 |
| الخلط بين `do_sample=False` ومعاملات Top-k/Top-p | هذه المعاملات تُهمَل تمامًا إن كان `do_sample=False` — الناتج يبقى Greedy رغم ضبطها | تأكد من `do_sample=True` عند استخدام أي عيّنة عشوائية |
| مقارنة جودة النماذج باستخدام إعدادات توليد مختلفة | الفروقات الملحوظة قد تكون بسبب استراتيجية التوليد لا جودة النموذج الفعلية | ثبّت إعدادات التوليد (نفس seed، نفس temperature/top_p) عند المقارنة بين نماذج |
| تجاهل EOS Token في حلقة توليد مخصصة | النموذج يستمر في التوليد حتى `max_new_tokens` حتى بعد انتهاء الإجابة منطقيًا | تحقّق من `next_token == eos_token_id` وأوقف الحلقة فورًا |

---

## 7. ⚖️ جدول مقارنة

| الاستراتيجية | حتمية؟ | التنوع | جودة النص الطويل | التكلفة الحسابية | أفضل استخدام |
|---|---|---|---|---|---|
| **Greedy** | نعم | منعدم | سيّئة (تكرار) | الأدنى (1× forward/خطوة) | كود، استخراج بيانات منظّمة، إجابات قصيرة محددة |
| **Beam Search** | نعم | منخفض | جيدة للنصوص القصيرة، سيّئة للطويلة (تكرار) | عالية (B× forward/خطوة) | ترجمة آلية، تلخيص، وصف صور |
| **Temperature Sampling** | لا | قابل للضبط | متوسطة (قد تهذي عند T مرتفعة) | مماثلة لـ Greedy | أساس تُبنى عليه بقية الاستراتيجيات |
| **Top-k Sampling** | لا | ثابت نسبيًا | جيدة | مماثلة لـ Greedy + ترتيب جزئي | محادثة عامة، توليد نص متوسط الطول |
| **Top-p (Nucleus)** | لا | ديناميكي يتكيّف مع التوزيع | الأفضل عمومًا للتوليد المفتوح | مماثلة + ترتيب كامل | المعيار الصناعي الافتراضي (ChatGPT وغيره) |
| **Min-p** | لا | ديناميكي، أرخص من Top-p | جيدة جدًا، بديل حديث واعد | أقل من Top-p (بدون ترتيب كامل) | بديل سريع لـ Top-p في أنظمة حساسة للزمن |
| **Mirostat** 🔴 | لا | مضبوط بدقة حول هدف Perplexity | ممتازة للنصوص الطويلة جدًا | أعلى قليلًا (حلقة تحكم) | توليد نصوص طويلة متّسقة الجودة (روايات، مقالات) |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] حدّدت نوع المهمة أولًا (استخراج/كود = حتمي، محادثة = متوازن، إبداع = عشوائي أعلى) قبل اختيار الاستراتيجية.
- [ ] لا أستخدم Beam Search للتوليد المفتوح (محادثة، قصص) إلا بعد اختبار فعلي للتأكد من عدم وجود تكرار.
- [ ] طبّقت `repetition_penalty` و/أو `no_repeat_ngram_size` في أي توليد نص أطول من بضع جمل.
- [ ] دمجت Top-k مع Top-p (أو min-p) بدلًا من الاعتماد على أحدهما فقط.
- [ ] ثبّتّ `seed` عند كتابة اختبارات أو تصحيح الأخطاء.
- [ ] تحققت من اتجاه الـ Padding (يسار) عند التوليد بالدفعات (Batch).
- [ ] قِست جودة التوليد فعليًا (بشريًا أو عبر مقاييس مثل Self-BLEU للتنوع، Perplexity للطلاقة) بدل الاعتماد على الحدس فقط.
- [ ] وثّقت إعدادات التوليد (temperature, top_p, إلخ) في أي تقرير مقارنة بين نماذج — فهي متغيّر خفي يؤثر بشدة على التقييم.
- [ ] تحققت من معالجة `eos_token_id` بشكل صحيح لتفادي توليد نص زائد بلا فائدة.

---

## 9. 🎯 أسئلة مقابلات

**س1: ما الفرق الجوهري بين Top-k وTop-p؟ ولماذا قد نفضّل أحدهما على الآخر؟**

> Top-k يقتطع عددًا **ثابتًا** من أعلى الرموز احتمالًا بغض النظر عن شكل التوزيع، بينما Top-p (Nucleus) يقتطع **ديناميكيًا** أصغر مجموعة تجمع احتمالها التراكمي إلى عتبة p. الفائدة العملية لـ Top-p أنه يتكيّف تلقائيًا: عند ثقة عالية من النموذج (توزيع حاد)، تتقلص المجموعة المسموح بها تلقائيًا؛ وعند عدم اليقين (توزيع مسطح)، تتسع المجموعة. هذا يجعل Top-p الخيار الافتراضي الأكثر أمانًا في معظم التطبيقات، بينما Top-k قد يكون إما مقيّدًا جدًا أو فضفاضًا جدًا حسب السياق.

**س2: لماذا يُنتج Beam Search نصوصًا متكررة في التوليد المفتوح رغم أنه "يبحث عن الأفضل"؟**

> لأن "الأفضل" هنا يعني **الأعلى احتمالية تراكمية إحصائيًا**، وليس بالضرورة الأكثر طبيعية أو تنوعًا من منظور بشري. أظهرت دراسة Holtzman et al. (2019) أن توزيع الاحتمالات للنص البشري الحقيقي يتضمن تذبذبًا وانخفاضات متكررة عن القمة (مفاجآت لغوية طبيعية)، بينما Beam Search يُفضّل مسارات تبقى قريبة من القمة باستمرار. وبما أن تكرار عبارة سبق ظهورها يرفع احتمالها (النموذج "متأكد" أكثر من تكرار نمط رآه للتو)، يدخل البحث في حلقة تعزيز ذاتي نحو التكرار.

**س3: كيف تؤثر Temperature على الإنتروبيا (Entropy) للتوزيع الاحتمالي؟**

> رفع T يزيد إنتروبيا التوزيع (يُقرّب الاحتمالات من بعضها، فيزداد عدم اليقين)، وخفضه يُنقص الإنتروبيا (يُركّز الاحتمال على عدد أقل من الخيارات، ليقترب من التوزيع الحتمي عند $T \to 0$). رياضيًا، $H(P_{T})$ دالة متزايدة في T لأن القسمة على T أكبر تُقلّص الفروقات النسبية بين الـ logits، فيقترب التوزيع بعد softmax من التوزيع المنتظم (أقصى إنتروبيا ممكنة).

**س4: متى تفضّل استخدام Greedy Decoding رغم معرفتك بعيوبه؟**

> عندما تكون المهمة **تحتاج لإجابة واحدة صحيحة قابلة للتكرار** وليس تنوّعًا إبداعيًا: توليد كود برمجي، استخراج بيانات منظّمة (JSON/SQL)، إجابة أسئلة رياضية محددة، أو أي سياق Deterministic-by-design حيث التنوع عيب لا ميزة (مثل اختبارات الانحدار Regression Tests على مخرجات النموذج). الحتمية هنا أهم من الطبيعية اللغوية.

**س5: ما مشكلة استخدام log-probability بدلًا من الاحتمال المباشر في Beam Search، وكيف نحلّها؟**

> المشكلة ليست باستخدام اللوغاريتم نفسه (بل هو الحل لمشكلة Underflow الرقمي)، بل أن جمع لوغاريتمات سالبة يُحابي المسارات **الأقصر** لأن كل حد إضافي يُنقص المجموع الكلي. الحل هو **Length Normalization**: تقسيم مجموع log-probabilities على $t^{α}$ حيث t طول التسلسل وα معامل ضبط (عادة بين 0.6 و1.0)، مما يُحيّد الانحياز نحو القِصَر ويسمح بمقارنة عادلة بين مسارات بأطوال مختلفة.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المشروع**: ابنِ أداة سطر أوامر (CLI) باسم `decode_lab.py` تقارن استراتيجيات التوليد المختلفة على نفس الـ Prompt، وتحسب لكل استراتيجية:

1. **Perplexity** النص المُولَّد (باستخدام نفس النموذج لتقييم نفسه).
2. **Distinct-n** (نسبة n-grams الفريدة إلى الإجمالي) كمقياس كمّي للتنوّع والتكرار.
3. وقت التنفيذ لكل استراتيجية.

**البنية المطلوبة**:

```python
def compute_perplexity(text: str, model, tokenizer) -> float:
    """احسب Perplexity النص عبر إعادة تمريره للنموذج نفسه."""
    # تلميح: استخدم CrossEntropyLoss على logits مقابل input_ids المُزاحة
    ...

def compute_distinct_n(text: str, n: int = 2) -> float:
    """نسبة n-grams الفريدة إلى الإجمالي — مقياس تنوع كلاسيكي."""
    ...

def run_comparison(prompt: str, strategies: dict) -> None:
    """شغّل كل استراتيجية، اطبع النص + Perplexity + Distinct-2 + الزمن في جدول."""
    ...
```

اختبر فرضيتك: هل Top-p=0.9 يُعطي فعلًا أفضل توازن بين Perplexity منخفضة نسبيًا (طلاقة) وDistinct-n مرتفع (تنوع) مقارنة بـ Greedy (طلاقة عالية جدًا، تنوع منعدم) وTemperature=1.5 (تنوع عالٍ، طلاقة رديئة)؟

**تحدٍّ إضافي للمتقدمين**: نفّذ نسخة مبسطة من **Mirostat** من الصفر:

```python
@torch.no_grad()
def mirostat_sample(logits: torch.Tensor, target_surprise: float, mu: float, learning_rate: float = 0.1):
    """
    نسخة مبسطة من Mirostat v2:
    - رتّب الاحتمالات تنازليًا
    - احسب قيمة المفاجأة (surprise) = -log2(p) لكل رمز
    - اقتطع عند أول رمز تتجاوز مفاجأته mu
    - اعيّن من المجموعة المتبقية
    - حدّث mu بناءً على الفرق بين المفاجأة الفعلية والمستهدفة
    """
    ...
    # أعد (next_token, updated_mu)
```

قارن استقرار Perplexity عبر توليد نص طويل (300+ كلمة) بين Top-p الثابت وMirostat الديناميكي — هل يحافظ Mirostat فعلًا على جودة أكثر اتساقًا مع طول النص؟

---

## 11. 🔗 الجسر إلى الفصل التالي

لقد أنهينا الآن رحلة كاملة عبر **الجزء السابع: الضبط والمحاذاة** — من Prompt Engineering إلى PEFT/LoRA، من RLHF إلى DPO وKTO وORPO، وأخيرًا كيف نحوّل توزيعًا احتماليًا إلى كلمات فعلية عبر استراتيجيات التوليد. النموذج الذي بنيناه الآن يفهم النصوص، يتبع التعليمات، يُحاذي مع تفضيلاتنا، ويُولّد كلامًا طبيعيًا بذكاء.

لكن سؤالًا أكبر ينتظرنا: **ماذا لو لم يكن العالم كله نصًّا؟**

الإنسان لا يتواصل بالكلمات فقط — بل يرى صورًا، يسمع أصواتًا، يفهم فيديوهات. النموذج الذي يستطيع "قراءة" صورة ووصفها، أو "سماع" صوت وفهم محتواه، أو حتى توليد صورة من وصف نصي، يفتح أبوابًا تطبيقية هائلة لم نكن لنصل إليها بالنص وحده.

في **الجزء الثامن: Multimodal**، سنبدأ بالفصل 39 الذي يطرح السؤال الجوهري: كيف نُدخل صورة كاملة إلى معمارية Transformer صُمّمت أصلًا للنصوص؟ سنكتشف أن الإجابة تبدأ بفكرة بسيطة وعبقرية في آنٍ معًا: **قسّم الصورة إلى رقع (Patches)، وعامل كل رقعة كأنها "رمز" (Token)** — هذه هي معمارية **Vision Transformer (ViT)**، وهي حجر الأساس لكل نظام Multimodal حديث بدءًا من CLIP ووصولًا إلى GPT-4V وGemini.

🎬 استعد إذًا، فالكلمات لم تعد كافية — الفصل القادم يُعلّم نموذجنا كيف "يرى".

---

## 12. 📚 مراجع للتعمّق

- **Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). "The Curious Case of Neural Text Degeneration."** *ICLR*. — الورقة الأساسية التي قدّمت Top-p (Nucleus) Sampling وشرحت ظاهرة Degeneration في Beam Search والتوليد عالي الاحتمالية.
- **Fan, A., Lewis, M., & Dauphin, Y. (2018). "Hierarchical Neural Story Generation."** *ACL*. — الورقة التي قدّمت Top-k Sampling كبديل عملي للعيّنة العشوائية الكاملة في توليد النصوص الطويلة.
- **Basu, S., Ramachandran, G. S., Keskar, N. S., & Varshney, L. R. (2020). "Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity."** *ICLR*. — للتعمّق في التحكم الديناميكي بجودة النص عبر طول التوليد.
- **Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., & Socher, R. (2019). "CTRL: A Conditional Transformer Language Model for Controllable Generation."** — مصدر فكرة Repetition Penalty المستخدمة على نطاق واسع في مكتبات التوليد الحديثة.
- **مصدر إضافي عملي**: توثيق Hugging Face الرسمي لدالة `generate()` ووثيقة "How to generate text" (Patrick von Platen، مدونة Hugging Face) — شرح تطبيقي ممتاز مع أمثلة تفاعلية لكل استراتيجية مغطاة في هذا الفصل.

=============================================================================================================================================================================================================================================

---

- **تجربة Python:** [`chapter_38.py`](../../../book_code/examples/chapters/chapter_38.py)
- **دفتر تفاعلي:** [`chapter_38.ipynb`](../../../book_code/notebooks/chapters/chapter_38.ipynb)
