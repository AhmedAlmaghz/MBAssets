## الفصل 18: الاستدلال والتوليد — كيف يختار النموذج كلمته التالية؟

## افتتاحية: حكاية الشاعر الذي كان يختار الكلمات من قائمة

في إحدى الأمسيات الشعرية، وقف شاعر أمام جمهور. كان لديه **قائمة** بكل الكلمات الممكنة، مع **احتمالات** استخدامها. في كل سطر، كان ينظر إلى القائمة، ويختار كلمة. لكنه كان يواجه معضلة: هل يختار الكلمة **الأكثر احتمالًا** دائمًا؟ إذا فعل، فستكون قصيدته صحيحة نحويًا، لكنها مملة ومتوقعة. أم يختار كلمة **أقل احتمالًا** أحيانًا، فيضيف مفاجأة وإبداعًا، لكنه يخاطر بفقدان التماسك؟

هذا بالضبط ما يفعله النموذج اللغوي في كل خطوة توليد. بعد أن يمرر السياق عبر الطبقات، ينتج **توزيعًا احتماليًا** على كل المفردات. ثم تأتي **استراتيجية فك التشفير (Decoding Strategy)** لتقرر: أي كلمة نختار؟ وكيف نحوّل هذا التوزيع إلى نص؟

الاستراتيجية ليست تفصيلًا تقنيًا. إنها الفرق بين إجابة **مملة لكن دقيقة**، وإجابة **إبداعية لكن غير متماسكة**، وإجابة **مكررة بلا نهاية**. هذا الفصل هو دليل الشاعر: كيف نختار الكلمة التالية، ومتى نختار الأكثر احتمالًا، ومتى نترك مجالًا للمفاجأة.

## 18.1 من التوزيع الاحتمالي إلى الكلمة: المشكلة الأساسية

### 18.1.1 ماذا ينتج النموذج؟

في كل خطوة t، النموذج يأخذ السياق $x_{<t}$، وينتج **logits** لكل رمز في المفردات:

$z = f_{\theta}(x_{<t}) \in \mathbb{R}^{V}$

ثم يحولها إلى احتمالات عبر Softmax:

$P(x_{t} = w | x_{<t}) = (e^{z_{w}})/(Σ_{w'} e^{z_{w'}})$

هذا التوزيع هو “كل ما يعرفه النموذج” عن الكلمة التالية. لكن **كيف نختار** منها؟ هنا يأتي دور استراتيجية فك التشفير.

### 18.1.2 المشكلة: “انحطاط النص العصبي” (Neural Text Degeneration)

إذا اخترنا دائمًا الكلمة الأكثر احتمالًا (Greedy)، فسنحصل على نص **متكرر، ممل، ومليء بالحلقات**. ورقة “The Curious Case of Neural Text Degeneration” (Holtzman et al., 2019) وثقت هذه الظاهرة: النماذج الجيدة، عندما تُجبر على اختيار الأكثر احتمالًا، تنتج نصًا أسوأ من النماذج الأصغر. السبب: التوزيع الاحتمالي الحقيقي للغة ليس “ذروة واحدة”، بل **ذيل طويل** من الخيارات المعقولة. Greedy يتجاهل الذيل تمامًا.

> **تشبيه**: تخيل أنك في مطعم، وتطلب دائمًا “الطبق الأكثر مبيعًا”. قد يكون لذيذًا في البداية، لكنك ستشتاق للتنوع. Greedy هو ذلك الزبون. Sampling هو الزبون الذي يجرب أطباقًا مختلفة، أحيانًا يخطئ، لكنه يكتشف أشياء رائعة.

## 18.2 الاستراتيجيات الحتمية: Greedy وBeam Search

### 18.2.1 Greedy Search: الأسرع والأكثر مللًا

**الفكرة**: في كل خطوة، اختر الرمز ذا أعلى احتمال.

$x_{t} = \mathrm{argmax}_{w} P(w | x_{<t})$

**الميزة**: سريع جدًا، وحتمي (نفس المدخل → نفس المخرج).

**العيب**: لا يعود للخلف. إذا اختار خطأً في خطوة، لا يمكنه تصحيحه. ينتج نصًا متكررًا، ومملًا، وأحيانًا يقع في حلقات لا نهائية.

````python
import torch
import torch.nn.functional as F

def greedy_decode(model, input_ids, max_new_tokens=50, eos_token_id=None):
    """
    Greedy decoding: اختر الرمز الأعلى احتمالًا في كل خطوة.
    """
    model.eval()
    generated = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(generated).logits[:, -1, :]  # (batch, vocab)
            next_token = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)
            generated = torch.cat([generated, next_token], dim=-1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

    return generated
````

> **متى تستخدمه؟** في المهام التي يكون فيها الإبداع غير مرغوب: استخراج المعلومات، الإجابة على أسئلة محددة، ملء الفراغات. وأيضًا كخط أساس للمقارنة.

### 18.2.2 Beam Search: استكشاف عدة مسارات

**الفكرة**: بدلًا من مسار واحد، احتفظ بـ K مسارًا (beam) في كل خطوة. في كل خطوة، وسّع كل المسارات، واحتفظ بأفضل K بناءً على **مجموع اللوغاريتمات** (وليس الاحتمال التراكمي، لتجنب التدفق).

score(y_(1:t)) = Σᵢ₌₁ᵗ log P(yᵢ | y_(<i))

**الميزة**: يجد تسلسلات ذات احتمال إجمالي أعلى من Greedy.

**العيب**: مكلف (K أضعاف الحساب)، ويميل إلى “الملل” أيضًا، لأن الهدف لا يزال تعظيم الاحتمال. وأصبح **مهجورًا في أنظمة الدردشة والإبداع بحلول 2026**، لأن الدراسات أظهرت أن العائد لا يستحق التكلفة في التوليد المفتوح.

````python
def beam_search(model, input_ids, beam_size=4, max_new_tokens=50, eos_token_id=None):
    """
    Beam search مبسط (batch=1).
    """
    model.eval()
    device = input_ids.device

    # كل عنصر: (sequence_ids, score)
    beams = [(input_ids, 0.0)]
    finished = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            candidates = []

            for seq, score in beams:
                logits = model(seq).logits[:, -1, :]  # (1, vocab)
                log_probs = F.log_softmax(logits, dim=-1)

                # احصل على أعلى beam_size رموز
                topk_log_probs, topk_ids = torch.topk(log_probs, beam_size, dim=-1)

                for i in range(beam_size):
                    token = topk_ids[0, i].unsqueeze(0).unsqueeze(0)  # (1,1)
                    new_seq = torch.cat([seq, token], dim=-1)
                    new_score = score + topk_log_probs[0, i].item()

                    if eos_token_id is not None and token.item() == eos_token_id:
                        finished.append((new_seq, new_score))
                    else:
                        candidates.append((new_seq, new_score))

            if not candidates:
                break

            # احتفظ بأفضل beam_size
            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_size]

    # اختر أفضل مسار منتهي أو غير منتهٍ
    all_seqs = finished + beams
    all_seqs.sort(key=lambda x: x[1], reverse=True)
    return all_seqs[0][0]
````

> **تحذير**: Beam Search مع `length_penalty` ضروري في الترجمة، وإلا فسيفضل الجمل القصيرة (احتمالها الإجمالي أعلى). لكن في التوليد المفتوح، حتى مع length penalty، يظل الناتج مملًا.

> **مقارنة 2026**: دراسة استقصائية صنفت Beam Search كـ“مهجورة” في أنظمة الدردشة والإبداع. لا تستخدمها إلا في الترجمة، التلخيص، أو المهام التي يكون فيها “الاحتمال الأعلى” هو المطلوب فعلًا.

## 18.3 استراتيجيات أخذ العينات (Sampling): إدخال العشوائية

### 18.3.1 Temperature: مفتاح “الإبداع”

Temperature T تعيد تشكيل التوزيع قبل Softmax:

$P_{T}(w) = (e^{z_{w} / T})/(Σ_{w'} e^{z_{w'} / T})$

- **T < 1**: التوزيع يصبح أكثر حدة (الرموز ذات الاحتمال العالي تهيمن). النص يصبح أكثر تحفظًا، وأقل تنوعًا.
- **T = 1**: التوزيع الأصلي.
- **T > 1**: التوزيع يصبح أكثر نعومة (الرموز الأقل احتمالًا تحصل على فرصة أكبر). النص يصبح أكثر إبداعًا، لكن قد يفقد التماسك.

````python
def apply_temperature(logits, temperature=1.0):
    if temperature == 0:
        return logits  # Greedy
    return logits / temperature
````

> **تحذير**: $T = 0$ تعني Greedy (قسمة على صفر). تعامل معها كحالة خاصة. و`T` العالية جدًا (مثل 2.0) مع Top-p قد تنتج نصًا غير متماسك. القيم الشائعة: 0.2–0.3 للكود، 0.7–1.0 للإبداع.

### 18.3.2 Top-k: احتفظ بأفضل k

**الفكرة**: احتفظ فقط بأعلى k رمزًا احتمالًا، وأعد توزيع الاحتمالات بينهم، ثم اسحب عينة.

````python
def top_k_filtering(logits, top_k=50):
    if top_k <= 0:
        return logits
    top_k = min(top_k, logits.size(-1))
    # احصل على قيم top-k
    values, _ = torch.topk(logits, top_k, dim=-1)
    # احتفظ فقط بالقيم >= أصغر قيمة في top-k
    threshold = values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
````

**الميزة**: يمنع الرموز “الغريبة” تمامًا. **العيب**: k ثابت، بغض النظر عن شكل التوزيع. إذا كان النموذج واثقًا جدًا (توزيع حاد)، فقد يسمح k=50 برموز سيئة. إذا كان غير واثق، فقد يقطع رموزًا جيدة.

### 18.3.3 Top-p (Nucleus Sampling): احتفظ بالكتلة الاحتمالية

**الفكرة** (Holtzman et al., 2019): بدلًا من عدد ثابت، احتفظ بأصغر مجموعة من الرموز التي **مجموع احتمالاتها $\ge p$**. ثم أعد التوزيع بينهم.

V⁽ᵖ⁾ = أصغر مجموعة بحيث $Σ_{w \in V^{p}} P(w) \ge p$

````python
def top_p_filtering(logits, top_p=0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # ابحث عن أول موضع يتجاوز p
    sorted_mask = cumulative_probs > top_p
    # أزح القناع لليمين، حتى نحتفظ بالرمز الذي تجاوز p
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False

    # ضع -inf على الرموز المقنعة
    indices_to_remove = sorted_mask.scatter(1, sorted_indices, sorted_mask)
    logits = logits.masked_fill(indices_to_remove, float("-inf"))
    return logits
````

**الميزة**: ديناميكي. عندما يكون النموذج واثقًا، يحتفظ بعدد قليل من الرموز. عندما يكون غير واثق، يحتفظ بعدد أكبر. هذا يحل مشكلة Top-k.

> **نصيحة 2026**: Top-p هو الافتراضي في معظم الأنظمة. $p=0.9$ أو `0.95` هي القيم الشائعة. لا تستخدم Top-k وTop-p معًا عادةً (اختر واحدًا).

### 18.3.4 Min-p: البديل الأحدث والأكثر ذكاءً

**Min-p** (Nguyen et al., 2025، ICLR) يحل مشكلة Top-p في درجات الحرارة العالية. الفكرة: بدلًا من عتبة احتمالية مطلقة، استخدم **احتمال الرمز الأعلى** كمرجع:

العتبة $= p_{\min} \times P_{\max}$

حيث $P_{\max}$ هو احتمال أفضل رمز. احتفظ فقط بالرموز التي $P(w) \ge$ العتبة.

````python
def min_p_filtering(logits, min_p=0.05):
    probs = F.softmax(logits, dim=-1)
    max_prob = probs.max(dim=-1, keepdim=True).values
    threshold = min_p * max_prob
    return logits.masked_fill(probs < threshold, float("-inf"))
````

**لماذا هو أفضل؟** في Top-p، عندما تكون T عالية، التوزيع يصبح مسطحًا، وقد يحتفظ Top-p برموز كثيرة جدًا (لأن مجموع الاحتمالات يصل إلى p ببطء). Min-p يتكيف: إذا كان النموذج واثقًا، يحتفظ بقليل. إذا لم يكن، يحتفظ بأكثر، لكن دائمًا نسبة إلى أفضل رمز.

> **نتائج 2026**: Min-p تفوق على Top-p في **الجودة والتنوع** عبر أحجام نماذج مختلفة (1B–123B)، خاصة عند درجات حرارة عالية. تم تبنيه في Hugging Face Transformers وvLLM. دراسة أخرى (Top-H) تدعي تفوقًا إضافيًا بنسبة تصل إلى 25.63% على Min-p في الكتابة الإبداعية، لكن Min-p لا يزال الخيار العملي الأوسع دعمًا.

### 18.3.5 Repetition Penalty: منع الحلقات

**الفكرة**: قلل احتمال الرموز التي ظهرت مؤخرًا.

$z_{w} \leftarrow z_{w} / \theta if z_{w} > 0 ; z_{w} \times \theta if z_{w} \le 0$

حيث $\theta > 1$ هو معامل العقوبة.

````python
def apply_repetition_penalty(logits, input_ids, penalty=1.2):
    if penalty == 1.0:
        return logits
    for i in range(logits.size(0)):
        for token_id in set(input_ids[i].tolist()):
            if logits[i, token_id] > 0:
                logits[i, token_id] /= penalty
            else:
                logits[i, token_id] *= penalty
    return logits
````

> **تحذير**: `penalty` عالية جدًا (مثل 2.0) قد تجعل النموذج يتجنب كلمات أساسية (مثل “ال”، “في”)， فينتج نصًا غير نحوي. القيمة الشائعة: 1.1–1.3.

## 18.4 خط أنابيب التوليد الكامل: دمج كل شيء

### 18.4.1 دالة توليد شاملة

````python
@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens=50,
    temperature=1.0,
    top_k=None,
    top_p=None,
    min_p=None,
    repetition_penalty=1.0,
    eos_token_id=None,
):
    """
    توليد متسلسل مع دعم: greedy, temperature, top-k, top-p, min-p, repetition penalty.
    """
    model.eval()
    generated = input_ids.clone()
    device = input_ids.device

    for _ in range(max_new_tokens):
        logits = model(generated).logits[:, -1, :]  # (batch, vocab)

        # 1. Repetition Penalty
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(logits, generated, repetition_penalty)

        # 2. Greedy (temperature = 0)
        if temperature == 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
            continue

        # 3. Temperature
        logits = logits / temperature

        # 4. Min-p (قبل Top-p، لأن كلاهما قد يُطبق)
        if min_p is not None and min_p > 0:
            logits = min_p_filtering(logits, min_p)

        # 5. Top-k
        if top_k is not None and top_k > 0:
            logits = top_k_filtering(logits, top_k)

        # 6. Top-p
        if top_p is not None and top_p < 1.0:
            logits = top_p_filtering(logits, top_p)

        # 7. أعد Softmax، واسحب عينة
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # (batch, 1)
        generated = torch.cat([generated, next_token], dim=-1)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return generated
````

> **ترتيب التطبيق مهم**: Repetition penalty → Temperature → Min-p → Top-k → Top-p → Softmax → Sample. إذا غيرت الترتيب، فقد تحصل على سلوك مختلف (وأحيانًا غير متوقع).

### 18.4.2 اختبار سريع: مقارنة الاستراتيجيات

````python
# افترض أن لدينا model و tokenizer
prompt = "كان يا ما كان"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids

configs = [
    {"name": "Greedy", "temperature": 0, "top_k": None, "top_p": None},
    {"name": "Top-k", "temperature": 0.8, "top_k": 50, "top_p": None},
    {"name": "Top-p", "temperature": 0.8, "top_p": 0.9, "top_k": None},
    {"name": "Min-p", "temperature": 0.8, "min_p": 0.05, "top_k": None, "top_p": None},
]

for cfg in configs:
    output = generate(model, input_ids, max_new_tokens=30, **cfg)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n[{cfg['name']}] {text}")
````

## 18.5 KV Cache: كيف نتجنب إعادة حساب كل شيء

### 18.5.1 المشكلة

في التوليد المتسلسل، في كل خطوة، نحتاج إلى الانتباه إلى **كل الرموز السابقة**. بدون cache، سنعيد حساب K وV لكل الرموز السابقة في كل خطوة. هذا $O(n^{2})$ حساب، ومكلف جدًا.

### 18.5.2 الحل

**KV Cache** يخزن K وV لكل الرموز السابقة. في كل خطوة جديدة، نحسب K وV للرمز الجديد فقط، ونضيفهما إلى الـ cache. ثم نستخدم الـ cache كاملًا في الانتباه.

> **تشبيه**: تخيل أنك تترجم كتابًا. بدلًا من إعادة قراءة كل الصفحات السابقة في كل مرة، تحتفظ بملاحظات (cache). كل صفحة جديدة، تضيف ملاحظاتها إلى ما لديك. هذا أسرع بكثير.

### 18.5.3 كود: توليد مع KV Cache

````python
@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens=50, eos_token_id=None):
    """
    توليد مع KV Cache (يستخدم past_key_values في HuggingFace).
    """
    model.eval()
    generated = input_ids.clone()

    # الخطوة الأولى: prefill (معالجة كل الـ prompt)
    outputs = model(input_ids, use_cache=True)
    past_key_values = outputs.past_key_values
    logits = outputs.logits[:, -1, :]

    for _ in range(max_new_tokens):
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

        # الخطوات التالية: decode (رمز واحد فقط في كل مرة)
        outputs = model(
            next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]

    return generated
````

> **تحذير**: إذا نسيت `past_key_values`، فسيتم إعادة حساب كل شيء. إذا مررت `past_key_values` ولكن `use_cache=False`، فلن يتم تحديث الـ cache. تأكد من تمرير كلاهما.

> **نصيحة 2026**: في الإنتاج، استخدم `vLLM` أو `SGLang` أو `TensorRT-LLM`. هذه المحركات تدير KV Cache بكفاءة (PagedAttention, continuous batching)، وتتفوق على الحلول اليدوية بمرات.

## 18.6 فك التشفير التخميني (Speculative Decoding): تسريع التوليد

### 18.6.1 الفكرة

التوليد المتسلسل **بطيء** لأنه يولد رمزًا واحدًا في كل خطوة. **Speculative Decoding** يحاول تسريعه: استخدم **نموذج مسودة (draft)** صغير وسريع لتوليد عدة رموز، ثم استخدم **النموذج الهدف (target)** الكبير للتحقق منها **دفعة واحدة**. إذا قبل النموذج الهدف بعض الرموز، فقد أنتجنا عدة رموز في خطوة واحدة.

> **تشبيه**: تخيل أن لديك مساعدًا سريعًا يكتب مسودة، ثم محررًا خبيرًا يراجعها. إذا وافق المحرر على المسودة، فقد أنجزت العمل بسرعة. إذا رفض، فالمحرر يكتب بنفسه.

### 18.6.2 Prompt Lookup Decoding (PLD): بدون نموذج مسودة

**PLD** (Saxena, 2023) لا يحتاج إلى نموذج مسودة منفصل. بدلًا من ذلك، يبحث عن **تطابقات n-gram** في الـ prompt نفسه. إذا وجد تسلسلًا مشابهًا، يقترح استمراره كرموز مسودة.

````python
def prompt_lookup_proposal(input_ids, n=3, num_pred_tokens=3):
    """
    يقترح رموزًا بناءً على تطابق n-gram في الـ prompt.
    """
    input_list = input_ids[0].tolist()
    if len(input_list) < n:
        return []

    # آخر n رموز
    last_n = tuple(input_list[-n:])

    # ابحث عن تطابق في الـ prompt
    for i in range(len(input_list) - n, 0, -1):
        if tuple(input_list[i - n : i]) == last_n:
            # اقترح الرموز التالية
            proposal = input_list[i : i + num_pred_tokens]
            if proposal:
                return proposal
    return []
````

> **ملاحظة**: PLD يعمل جيدًا عندما **ينسخ النموذج النص** (مثل التلخيص، الترجمة، الإجابة على أسئلة من مستند). لكنه لا يفيد كثيرًا في التوليد الإبداعي، حيث لا يوجد تطابق مسبق. دراسة 2026 وجدت أن PLD قد يحقق **~2× تسريع** في نماذج تكرر الـ prompt، لكن **لا فائدة تُذكر** في النماذج التي تكتب نصًا جديدًا.

> **نصيحة**: vLLM يدعم speculative decoding مدمجًا. إذا كنت تستخدمه، فجرّب `--speculative-model` أو PLD، وقس على حملك الحقيقي. لا تفترض تسريعًا من معيار آخر.

## 18.7 الأخطاء الشائعة: القائمة السوداء

### 1. استخدام Greedy للتوليد الإبداعي

**العرض**: نص متكرر، ممل، وحلقات لا نهائية.

**الحل**: استخدم sampling مع temperature وtop-p/min-p.

### 2. Temperature = 0 مع Sampling

**العرض**: قسمة على صفر، أو سلوك غير متوقع.

**الحل**: تعامل مع $temperature == 0$ كـ Greedy (حالة خاصة).

### 3. استخدام Top-k وTop-p معًا

**العرض**: تقييد مزدوج قد يقطع رموزًا جيدة.

**الحل**: اختر واحدًا. Top-p (أو Min-p) عادة أفضل.

### 4. عدم استخدام `model.eval()`

**العرض**: Dropout نشط، والنتائج متقلبة.

**الحل**: `model.eval()` قبل التوليد.

### 5. نسيان `torch.no_grad()`

**العرض**: بناء رسم بياني حسابي، ونفاد الذاكرة.

**الحل**: `@torch.no_grad()` أو `with torch.no_grad():`.

### 6. نسيان KV Cache

**العرض**: توليد بطيء جدًا، خصوصًا في السياقات الطويلة.

**الحل**: استخدم `use_cache=True` و`past_key_values`.

### 7. Repetition Penalty عالية جدًا

**العرض**: النموذج يتجنب كلمات أساسية، والنص يصبح غير نحوي.

**الحل**: استخدم $penalty=1.1–1.3$، وليس 2.0.

### 8. عدم ضبط `max_new_tokens`

**العرض**: التوليد يستمر إلى ما لا نهاية، أو يتوقف مبكرًا.

**الحل**: اضبط `max_new_tokens`، واستخدم `eos_token_id` للإيقاف.

### 9. استخدام Beam Search في الدردشة

**العرض**: إجابات مملة، ومتكررة، وأقل إبداعًا.

**الحل**: استخدم sampling. Beam Search للترجمة والتلخيص فقط.

### 10. عدم قياس `TTFT` و`ITL` بشكل منفصل

**العرض**: “التوليد بطيء”، دون معرفة أين البطء.

**الحل**: قس **Time to First Token** (prefill) و**Inter-Token Latency** (decode) بشكل منفصل.

## 18.8 أفضل الممارسات: قائمة المهندس المحترف

1. **Greedy للاستخراج والتصنيف**. **Sampling للإبداع والدردشة**.
2. **Top-p (0.9–0.95) أو Min-p (0.05)**، وليس Top-k.
3. **Temperature 0.2–0.3 للكود**، **0.7–1.0 للإبداع**.
4. **لا تستخدم Temperature وTop-p معًا بقيم متطرفة**. اضبط واحدًا في كل مرة.
5. **استخدم Repetition Penalty (1.1–1.3)** إذا رأيت حلقات.
6. **استخدم KV Cache** دائمًا في الإنتاج.
7. **استخدم `eos_token_id`** لإيقاف التوليد بشكل صحيح.
8. **قس TTFT وITL** بشكل منفصل. prefill وdecode لهما مقايضات مختلفة.
9. **جرّب Speculative Decoding** إذا كان حملك يحتوي على نسخ نصي، وقس على بياناتك.
10. **لا تفترض أن “أحدث استراتيجية” هي الأفضل**. اختبر على مهمتك.
11. **وثّق إعدادات التوليد**: temperature، top_p، repetition_penalty، max_tokens. “لماذا هذا الناتج أفضل؟” سؤال ستحتاج الإجابة عليه.
12. **استخدم vLLM/SGLang** في الإنتاج. لا تبنِ حلقة توليد يدوية إلا للتعلم.

## 18.9 تمرين شامل: مختبر التوليد

### السيناريو

لديك نموذج MiniGPT (من الفصل الرابع عشر) مدرب على نصوص عربية. تريد استكشاف كيف تتغير جودة النص مع استراتيجيات التوليد المختلفة.

### المطلوب

1. **ولّد 10 عينات** باستخدام Greedy. لاحظ التكرار والملل.
2. **ولّد 10 عينات** باستخدام Temperature (0.8) + Top-p (0.9). قارن التنوع.
3. **ولّد 10 عينات** باستخدام Min-p (0.05). قارن مع Top-p.
4. **جرّب Repetition Penalty** (1.0، 1.2، 1.5). ماذا يحدث؟
5. **قس زمن التوليد** مع/بدون KV Cache.
6. **اكتب تقريرًا**: أي استراتيجية أعطت أفضل نص؟ لماذا؟ ما المقايضات؟

### تمرين إضافي (متقدم)

طبّق **Prompt Lookup Decoding** على مهمة نسخ نص. قس التسريع مقابل التوليد العادي. هل يستحق التعقيد؟

### تمرين بحثي

اقرأ ورقة **“The Curious Case of Neural Text Degeneration”** (Holtzman et al., 2019). ما الحجة التي تقدمها ضد Greedy وBeam Search؟ كيف يقيسون “الانحطاط”؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **النموذج ينتج توزيعًا احتماليًا، واستراتيجية التوليد تختار منه**.
2. **Greedy سريع لكنه ممل**. **Beam Search أفضل لكنه مكلف وممل أيضًا**، وأصبح مهجورًا في التوليد المفتوح.
3. **Sampling (Temperature + Top-p/Min-p)** هو الافتراضي للإبداع والدردشة.
4. **Top-p ديناميكي**، و**Min-p أكثر ذكاءً** في درجات الحرارة العالية.
5. **Repetition Penalty** يمنع الحلقات، لكنه قد يضر إذا كان مرتفعًا جدًا.
6. **KV Cache** ضروري للسرعة. بدونه، التوليد بطيء جدًا.
7. **Speculative Decoding** يسرع التوليد، لكن الفائدة تعتمد على الحمل. PLD مفيد للنسخ، وليس للإبداع.
8. **الأخطاء الشائعة قاتلة**: نسيان `model.eval()`، نسيان `no_grad`، Temperature=0 مع Sampling، Repetition Penalty عالية.
9. **القياس هو الحكم**. قس TTFT وITL، وجرّب على حملك الحقيقي.
10. **لا تتبع الصيحات دون فهم**. كل استراتيجية لها حالة استخدام.

## افتتاحية الفصل التاسع عشر: “التكميم والتقطير للنماذج المبنية”

في الفصل التالي، سنغادر مرحلة التوليد، وندخل مرحلة **ضغط النموذج**. كيف نجعل النموذج **أصغر** و**أسرع** دون أن نخسره؟ سنرى **التكميم** (INT8/FP8/INT4)، و**التقطير** (Knowledge Distillation)، وكيف نختار بينهما. وسنجيب على سؤال يبدو بسيطًا: **هل يمكن أن يكون النموذج الصغير أفضل من الكبير؟** الإجابة ستكشف أن “الحجم” ليس كل شيء.

> **سؤال يفتح الشهية**: هل تعلم أن التقطير يمكن أن ينتج نموذجًا بحجم 1B يتفوق على نموذج 7B في مهمة محددة؟ كيف؟ سنكتشف في الفصل القادم.
