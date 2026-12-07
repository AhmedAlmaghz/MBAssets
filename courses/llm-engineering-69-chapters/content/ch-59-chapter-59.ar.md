# <span class="chapter-number">59 / 69</span> الفصل 59: تحسين الاستدلال — Quantization وSpeculative Decoding وContinuous Batching {#chapter-59 .chapter-title}

![خريطة الفصل 59: الفصل 59: تحسين الاستدلال — Quantization وSpeculative Decoding وContinuous Batching](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-59.svg){.mind-map}

![مخطط مفاهيم الفصل 59: الفصل 59: تحسين الاستدلال — Quantization وSpeculative Decoding وContinuous Batching](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-59.svg){.concept-diagram}

## 1️⃣ لماذا يهمّك هذا؟

تخيّل أنك نجحت في بناء نظام الـ Agent الرائع من الفصل الماضي، وأقنعت الإدارة بتشغيله محليًا بنموذج مفتوح المصدر بحجم 70 مليار معامل بدلًا من الاعتماد على API خارجي. وصلت الموافقة، اشتريت GPU بقيمة آلاف الدولارات، وشغّلت النموذج... لتكتشف أمرين صادمين:

**الأول**: النموذج بصيغته الأصلية (FP16) يحتاج أكثر من 140 جيجابايت من ذاكرة GPU فقط لتحميل الأوزان — وهذا يتجاوز سعة معظم كروت GPU الفردية المتاحة تجاريًا.

**الثاني**: حتى لو نجحت في تشغيله، فإن معالجة طلب واحد تستغرق ثوانٍ طويلة، وعندما يصل 50 مستخدمًا في نفس اللحظة، ينهار زمن الاستجابة بالكامل.

هذا هو جوهر سؤال المقابلة الذي يُميّز مهندس LLMOps الحقيقي عن مهندس النماذج فقط:

> **"لديك نموذج 70B تريد نشره لخدمة 1000 مستخدم متزامن بأقل تكلفة GPU ممكنة، وأقصى زمن استجابة مقبول 2 ثانية. ما الاستراتيجيات الهندسية الثلاث أو الأربع التي ستطبّقها، ولماذا بهذا الترتيب تحديدًا؟"**

الإجابة الكاملة تحتاج فهم ثلاث ركائز مترابطة: **Quantization** (تصغير حجم النموذج في الذاكرة)، **Speculative Decoding** (تسريع توليد كل طلب فردي)، و**Continuous Batching** (استغلال GPU بكفاءة عبر طلبات متعددة متزامنة). هذا الفصل هو خريطتك الكاملة لهذه الركائز الثلاث.

---


---

## 3️⃣ الشرح المتدرّج

### 🟢 طبقة الحدس (Intuition)

لنفهم المشاكل الثلاث بأمثلة من الحياة اليومية:

**Quantization** يشبه ضغط صورة رقمية: الصورة الأصلية (RAW) عالية الدقة جدًا وثقيلة، لكن عندما تحوّلها إلى JPEG بجودة 90%، تبدو متطابقة تقريبًا للعين البشرية رغم أن حجمها أصبح جزءًا صغيرًا من الأصل. نفس الفكرة: أوزان النموذج مخزّنة أصلًا بدقة عالية جدًا (أرقام عشرية 16 أو 32 بت)، لكن تجربة عملية طويلة أثبتت أن تقريب هذه الأرقام لدقة أقل (8 بت أو حتى 4 بت) **لا يُفقد جودة النموذج كثيرًا**، بينما يقلّص حجمه في الذاكرة بشكل كبير.

**Speculative Decoding** يشبه كيف تكتب أنت رسالة نصية بمساعدة الإكمال التلقائي الذكي على هاتفك: الهاتف (نموذج صغير سريع) يقترح عليك الكلمة التالية فورًا، وأنت (المُحكِّم النهائي) إما تقبلها بضغطة واحدة أو ترفضها وتكتب كلمتك الخاصة. إذا كان اقتراح الهاتف صحيحًا في 70% من الحالات، فأنت تكتب الرسالة بسرعة أكبر بكثير من كتابة كل حرف بنفسك — رغم أن "المُحكِّم النهائي" (أنت) هو من يقرر الكلمة الصحيحة في النهاية دائمًا.

**Continuous Batching** يشبه مطعمًا سريعًا ذكيًا: بدلًا من انتظار أن ينتهي كل الزبائن في الطابور الحالي من طلباتهم قبل استقبال زبون جديد (Static Batching — هدر فظيع للوقت)، يبدأ الطاهي بتحضير طلب الزبون الجديد فور انتهاء أي طلب سابق، فتبقى المطبخ (GPU) يعمل بأقصى طاقته دون لحظة توقف فارغة.

### 🟡 طبقة الآلية (رياضيات + كود)

#### أ) رياضيات Quantization

التحويل الأساسي من FP16 إلى INT8 يعتمد على **Linear Quantization**:

```
🟪  q = round(x / scale) + zero_point
    x̂ = (q - zero_point) × scale
```

> **الشرح الملاصق**: `x` هو الوزن الأصلي بدقة عالية، `scale` هو عامل القياس (يُحسب من أقصى وأدنى قيمة في التنسور: `scale = (max(x) - min(x)) / (2^bits - 1)`)، و`zero_point` هو إزاحة تضمن تمثيل الصفر بدقة. `q` هو العدد الصحيح المُخزَّن (موفّر الذاكرة)، و`x̂` هو القيمة المُستعادة التقريبية عند الاستخدام الفعلي. الفرق `|x - x̂|` هو "خطأ التكميم" — كلما قلّ عدد البتات، زاد هذا الخطأ المحتمل.

الفرق الجوهري بين الطرق الثلاث الشهيرة:

- **GPTQ** (Frantar et al., 2022): يُكمِّم الأوزان طبقة تلو طبقة، ويستخدم **معلومات من مصفوفة Hessian التقريبية** لتحديد كيفية تعديل الأوزان المتبقية لتعويض خطأ تكميم كل وزن، بحيث يُقلَّل **تراكم الخطأ** عبر الطبقات المتتالية. هذا يجعله دقيقًا جدًا لكنه يحتاج عملية معايرة (calibration) بمجموعة بيانات صغيرة.

- **AWQ** (Lin et al., 2023, Activation-aware Weight Quantization): يلاحظ أن **ليست كل الأوزان متساوية الأهمية** — حوالي 1% من الأوزان (تلك المرتبطة بتنشيطات (activations) ذات قيم كبيرة) لها تأثير غير متناسب على جودة المخرجات. فبدلًا من تكميم كل الأوزان بنفس الطريقة، يحافظ AWQ على هذه الأوزان الحرجة بدقة أعلى (أو يُحجّمها بعناية) ويُكمِّم الباقي بقوة أكبر. النتيجة: دقة أعلى من GPTQ في كثير من المقاييس، مع سرعة معايرة أفضل.

- **GGUF**: ليست خوارزمية تكميم بحد ذاتها بل **صيغة ملف** (خليفة GGML) مصمَّمة لمكتبة `llama.cpp`، تدعم عدة مستويات تكميم (`Q4_K_M`, `Q5_K_S`, `Q8_0`, إلخ) وتُمكِّن تشغيل النموذج بكفاءة على **CPU بالإضافة إلى GPU**، وهذا مهم جدًا للنشر على أجهزة محدودة الموارد أو حتى الأجهزة المحلية للمستخدمين.

#### ب) رياضيات Speculative Decoding

الفكرة الأساسية (Leviathan et al., 2023 و Chen et al., 2023): بدلًا من توليد توكن واحد في كل خطوة بنداء كامل للنموذج الكبير، نستخدم نموذجًا صغيرًا (`q`) لتوليد `K` توكن مقترحة دفعة واحدة، ثم نموذجًا كبيرًا (`p`) للتحقق من كل هذه التوكنات **بنداء واحد موازٍ** (وليس K نداء منفصل):

```
🟪  accept(token_i) if r ≤ min(1, p(token_i) / q(token_i))   حيث r ~ Uniform(0,1)
```

> **الشرح الملاصق**: لكل توكن اقترحه النموذج الصغير، نقارن احتمال النموذج الكبير `p(token_i)` مع احتمال النموذج الصغير `q(token_i)` لنفس التوكن. إذا كان النموذج الكبير "موافقًا" بقوة (نسبة `p/q` كبيرة)، نقبل التوكن فورًا. إذا رفض النموذج الكبير توكنًا في موضع معين، **نرفض كل التوكنات بعده** (لأنها اعتمدت على توكن خاطئ)، ونولّد توكنًا بديلًا من توزيع تصحيحي خاص يضمن **تطابق التوزيع الاحتمالي النهائي تمامًا مع ما كان سيُنتجه النموذج الكبير بمفرده** — وهذه هي الخاصية الرياضية الأهم: **Speculative Decoding لا يُضحّي بالجودة إطلاقًا**، فقط يُسرّع العملية الحسابية.

```
🟪  Expected Speedup ≈ (1 - α^(K+1)) / ((1-α) × (c×K + 1))
```

> **الشرح الملاصق**: `α` هو احتمال قبول توكن واحد من النموذج الصغير (كلما كان النموذج الصغير "أذكى" وأقرب في التوزيع للكبير، زاد `α`)، `K` هو عدد التوكنات المقترحة في كل دورة، و`c` هي نسبة تكلفة تشغيل النموذج الصغير مقارنة بالكبير (عادة صغيرة جدًا، مثل 0.05-0.1). كلما زاد `α` (نموذج صغير جيد التطابق) وكانت `c` صغيرة (نموذج صغير فعلًا سريع)، زادت نسبة التسريع المتوقعة، وقد تصل عمليًا إلى 2-3 أضعاف في التطبيقات الواقعية.

### 🔴 صندوق التعمّق (قابل للتخطي)

**PagedAttention — كيف يحل Continuous Batching مشكلة تجزئة الذاكرة؟**

المشكلة التقنية العميقة وراء Continuous Batching هي: كل طلب نشط يحتاج الاحتفاظ بـ **KV-Cache** (ذاكرة المفاتيح والقيم من كل طبقة Attention للتوكنات السابقة) طوال مدة توليده، وحجم هذا الـ Cache يكبر مع كل توكن جديد ومع طول كل طلب على حدة. في الأنظمة البدائية، يُحجز Cache بحجم ثابت أقصى لكل طلب مسبقًا (مثل "افترض أن أطول رد ممكن هو 2048 توكن") — وهذا يُهدر ذاكرة GPU ضخمة لأن معظم الطلبات لا تصل فعليًا لهذا الطول.

ورقة **vLLM** (Kwon et al., 2023) قدّمت **PagedAttention**: بدلًا من حجز كتلة ذاكرة متصلة (contiguous) ضخمة لكل طلب، تُقسَّم ذاكرة KV-Cache إلى "صفحات" (blocks) ثابتة الحجم صغيرة، تُحجز ديناميكيًا عند الحاجة فقط — تمامًا مثل **الذاكرة الافتراضية (Virtual Memory) في أنظمة التشغيل**. هذا يلغي تقريبًا كل الهدر الناتج عن "التجزئة الداخلية" (internal fragmentation)، ويسمح بزيادة عدد الطلبات المتزامنة القابلة للمعالجة على نفس GPU بشكل كبير (التجربة الأصلية أظهرت زيادة في معدل الإنتاجية Throughput تصل 2-4x مقارنة بأنظمة serving سابقة كـ FasterTransformer وOrca).

هذا المفهوم بالذات هو حجر الأساس الذي سنبني عليه الفصل القادم بالكامل عندما نناقش خوادم الاستدلال الحقيقية (vLLM, TGI, TensorRT-LLM).

---

## 4️⃣ مثال محلول End-to-End

سنطبّق الثلاث تقنيات عمليًا: تكميم نموذج حقيقي بـ GPTQ، قياس الفرق في الذاكرة والسرعة، ثم بناء محاكاة Speculative Decoding وContinuous Batching من الصفر لفهم الآلية الداخلية بعمق.

### الجزء 1: تكميم نموذج حقيقي بـ GPTQ وقياس الأثر

```python
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from optimum.gptq import GPTQQuantizer

MODEL_NAME = "facebook/opt-1.3b"  # نموذج صغير لأغراض العرض؛ المبدأ ينطبق على 70B بنفس الطريقة

def load_fp16_model():
    """تحميل النموذج بالدقة الكاملة (baseline) لقياس الذاكرة والسرعة الأصلية"""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="cuda"
    )
    return model, tokenizer


def quantize_with_gptq(model_name: str, bits: int = 4):
    """تكميم GPTQ حقيقي باستخدام مكتبة optimum من Hugging Face"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # GPTQ يحتاج بيانات معايرة (calibration dataset) صغيرة لحساب Hessian التقريبية
    calibration_dataset = [
        "الذكاء الاصطناعي يُغيّر طريقة عملنا في كل القطاعات.",
        "تحسين الاستدلال أمر حيوي لتشغيل النماذج الكبيرة بكفاءة.",
        "الحوسبة السحابية توفر مرونة كبيرة للشركات الناشئة.",
    ] * 20  # يُستحسن عمليًا 128-512 عينة متنوعة من بيانات حقيقية مشابهة لتوزيع الاستخدام الفعلي

    quantizer = GPTQQuantizer(
        bits=bits,
        dataset=calibration_dataset,
        tokenizer=tokenizer,
        group_size=128,          # حجم المجموعة لمشاركة نفس scale/zero_point (دقة أعلى مع تجميع أصغر)
        desc_act=False,          # ترتيب الأعمدة حسب الأهمية (دقة أعلى لكن أبطأ قليلًا في الاستدلال)
    )

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
    quantized_model = quantizer.quantize_model(model, tokenizer)
    return quantized_model, tokenizer


def measure_memory_and_speed(model, tokenizer, prompt: str, label: str, n_runs: int = 5):
    """قياس موحّد: ذاكرة GPU المستخدمة + زمن توليد 50 توكن"""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # تشغيل تمهيدي (warmup) لا يُحتسب في القياس
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10)

    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(n_runs):
            output = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / n_runs

    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tokens_per_second = 50 / elapsed

    print(f"\n📊 {label}")
    print(f"  ذروة ذاكرة GPU: {peak_memory_gb:.2f} GB")
    print(f"  زمن توليد 50 توكن: {elapsed:.3f} ثانية")
    print(f"  السرعة: {tokens_per_second:.1f} توكن/ثانية")

    return {"memory_gb": peak_memory_gb, "tokens_per_sec": tokens_per_second}


if __name__ == "__main__":
    prompt = "الذكاء الاصطناعي في المستقبل سوف"

    print("=== تحميل النموذج الأصلي (FP16) ===")
    fp16_model, tokenizer = load_fp16_model()
    fp16_stats = measure_memory_and_speed(fp16_model, tokenizer, prompt, "FP16 (الأصلي)")
    del fp16_model
    torch.cuda.empty_cache()

    print("\n=== تكميم النموذج بـ GPTQ (4-bit) ===")
    gptq_model, tokenizer = quantize_with_gptq(MODEL_NAME, bits=4)
    gptq_stats = measure_memory_and_speed(gptq_model, tokenizer, prompt, "GPTQ INT4")

    print(f"\n✅ تقليل الذاكرة: {fp16_stats['memory_gb'] / gptq_stats['memory_gb']:.2f}x")
    print(f"✅ تغيّر السرعة: {gptq_stats['tokens_per_sec'] / fp16_stats['tokens_per_sec']:.2f}x")
```

> **ملاحظة واقعية مهمة**: على GPU حديث بدعم جيد لعمليات INT4 (kernel مُحسَّن)، ستلاحظ أن GPTQ يقلل الذاكرة بشكل كبير (~4x) لكن السرعة قد **لا تتحسن بنفس النسبة** أو حتى تتباطأ قليلًا أحيانًا مع نماذج صغيرة جدًا، لأن عمليات فك التكميم (dequantization) أثناء الاستدلال تضيف حمل حسابيًا إضافيًا. الفائدة الحقيقية لـ Quantization تظهر بوضوح أكبر عند: (1) النماذج الكبيرة جدًا حيث توفير الذاكرة يُمكّن التشغيل أصلًا على GPU واحد بدل عدة، و(2) استخدام مكتبات استدلال مُحسَّنة مثل vLLM التي تدعم kernels مخصصة لعمليات INT4/INT8 بكفاءة عالية.

### الجزء 2: محاكاة Speculative Decoding من الصفر

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class SpeculativeDecoder:
    """
    تطبيق تعليمي كامل لـ Speculative Decoding يوضح الآلية الرياضية خطوة بخطوة
    (في الإنتاج: استخدم دعم vLLM/TGI المدمج، لكن فهم الآلية الداخلية ضروري للمقابلات)
    """

    def __init__(self, draft_model_name: str, target_model_name: str, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        self.draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_name, torch_dtype=torch.float16
        ).to(device).eval()
        self.target_model = AutoModelForCausalLM.from_pretrained(
            target_model_name, torch_dtype=torch.float16
        ).to(device).eval()
        self.device = device

    @torch.no_grad()
    def _get_next_token_probs(self, model, input_ids: torch.Tensor) -> torch.Tensor:
        """يُرجع توزيع الاحتمالات الكامل (softmax) للتوكن التالي فقط"""
        logits = model(input_ids).logits[:, -1, :]
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 50, K: int = 4) -> dict:
        """
        الخوارزمية الكاملة: K توكن مقترحة من draft model، تحقق موازٍ من target model
        """
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        generated_tokens = 0
        accepted_total, proposed_total = 0, 0

        while generated_tokens < max_new_tokens:
            # ─── المرحلة 1: النموذج الصغير يقترح K توكن بتوليد تسلسلي سريع ───
            draft_input = input_ids.clone()
            draft_probs_list = []
            draft_tokens = []

            for _ in range(K):
                probs = self._get_next_token_probs(self.draft_model, draft_input)
                next_token = torch.multinomial(probs, num_samples=1)
                draft_probs_list.append(probs.gather(-1, next_token))
                draft_tokens.append(next_token)
                draft_input = torch.cat([draft_input, next_token], dim=1)

            draft_tokens_tensor = torch.cat(draft_tokens, dim=1)  # [1, K]
            candidate_sequence = torch.cat([input_ids, draft_tokens_tensor], dim=1)

            # ─── المرحلة 2: النموذج الكبير يتحقق من كل K توكن بنداء واحد موازٍ ───
            target_logits = self.target_model(candidate_sequence).logits
            # نحتاج احتمالات target عند كل موضع اقترح فيه draft توكنًا
            target_probs_at_positions = F.softmax(
                target_logits[:, input_ids.shape[1] - 1: -1, :], dim=-1
            )  # [1, K, vocab_size]

            # ─── المرحلة 3: قرار القبول/الرفض لكل توكن بالترتيب ───
            n_accepted = 0
            for i in range(K):
                token_id = draft_tokens[i]
                p_target = target_probs_at_positions[:, i, :].gather(-1, token_id).item()
                q_draft = draft_probs_list[i].item()

                acceptance_ratio = min(1.0, p_target / (q_draft + 1e-10))
                r = torch.rand(1).item()

                proposed_total += 1
                if r <= acceptance_ratio:
                    n_accepted += 1
                    accepted_total += 1
                else:
                    break  # نرفض هذا التوكن وكل ما بعده (اعتمدوا على توكن مرفوض)

            # إضافة التوكنات المقبولة فعليًا للتسلسل النهائي
            if n_accepted > 0:
                input_ids = torch.cat([input_ids, draft_tokens_tensor[:, :n_accepted]], dim=1)
                generated_tokens += n_accepted

            # إذا رُفض توكن، نولّد توكنًا تصحيحيًا من توزيع معدَّل (يضمن صحة التوزيع النهائي رياضيًا)
            if n_accepted < K:
                p_target_rejected = target_probs_at_positions[:, n_accepted, :]
                q_draft_rejected = self._get_next_token_probs(
                    self.draft_model, torch.cat([input_ids], dim=1)
                )
                corrected_dist = torch.clamp(p_target_rejected - q_draft_rejected, min=0)
                corrected_dist = corrected_dist / (corrected_dist.sum() + 1e-10)
                correction_token = torch.multinomial(corrected_dist, num_samples=1)
                input_ids = torch.cat([input_ids, correction_token], dim=1)
                generated_tokens += 1

        acceptance_rate = accepted_total / proposed_total if proposed_total > 0 else 0
        generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)

        return {
            "text": generated_text,
            "acceptance_rate": acceptance_rate,
            "tokens_generated": generated_tokens,
        }


# ───────────── تشغيل تجريبي: نموذج صغير كـ draft، نموذج أكبر كـ target ─────────────
if __name__ == "__main__":
    decoder = SpeculativeDecoder(
        draft_model_name="facebook/opt-125m",   # نموذج صغير سريع جدًا
        target_model_name="facebook/opt-1.3b",  # نموذج أكبر وأدق
    )

    result = decoder.generate("الذكاء الاصطناعي سيُغيّر", max_new_tokens=40, K=4)
    print(f"النص المُولَّد: {result['text']}")
    print(f"نسبة قبول اقتراحات النموذج الصغير: {result['acceptance_rate']*100:.1f}%")
```

### الجزء 3: محاكاة Continuous Batching من الصفر

```python
import time
import random
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class InferenceRequest:
    request_id: int
    prompt_tokens: int
    max_new_tokens: int
    generated_tokens: int = 0
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)
    finish_time: Optional[float] = None


class StaticBatchingSimulator:
    """المحاكي التقليدي: ينتظر الكل حتى ينتهي أطول طلب في الدفعة قبل قبول دفعة جديدة"""

    def __init__(self, batch_size: int, time_per_token: float = 0.02):
        self.batch_size = batch_size
        self.time_per_token = time_per_token

    def run(self, requests: List[InferenceRequest]) -> float:
        total_time = 0.0
        for i in range(0, len(requests), self.batch_size):
            batch = requests[i:i + self.batch_size]
            max_tokens_in_batch = max(r.max_new_tokens for r in batch)
            # الجميع ينتظر حتى ينتهي أطول طلب، حتى لو انتهى هو بعد توكن واحد فقط!
            batch_time = max_tokens_in_batch * self.time_per_token
            total_time += batch_time
            for r in batch:
                r.finish_time = total_time
        return total_time


class ContinuousBatchingSimulator:
    """
    محاكاة مبسّطة لـ Continuous Batching: في كل "خطوة" (step) نولّد توكنًا واحدًا
    لكل الطلبات النشطة، وفور انتهاء طلب، يحل محله فورًا طلب جديد من قائمة الانتظار
    """

    def __init__(self, max_batch_size: int, time_per_step: float = 0.02):
        self.max_batch_size = max_batch_size
        self.time_per_step = time_per_step

    def run(self, requests: List[InferenceRequest]) -> float:
        queue = sorted(requests, key=lambda r: r.arrival_time)
        active: List[InferenceRequest] = []
        current_time = 0.0

        while queue or active:
            # املأ الدفعة النشطة بطلبات جديدة من قائمة الانتظار حتى السقف الأقصى
            while len(active) < self.max_batch_size and queue:
                new_request = queue.pop(0)
                new_request.status = RequestStatus.RUNNING
                active.append(new_request)

            if not active:
                break

            # خطوة واحدة: كل الطلبات النشطة تتقدم بتوكن واحد في نفس "النداء" الموازي
            current_time += self.time_per_step
            still_active = []
            for r in active:
                r.generated_tokens += 1
                if r.generated_tokens >= r.max_new_tokens:
                    r.status = RequestStatus.FINISHED
                    r.finish_time = current_time
                    # ✨ فور انتهاء هذا الطلب، تتحرر "فتحة" يملؤها طلب جديد فورًا في الخطوة القادمة
                else:
                    still_active.append(r)
            active = still_active

        return current_time


def compare_batching_strategies():
    """مقارنة كمية: طلبات متنوعة الطول (بعضها قصير جدًا وبعضها طويل) - الحالة الواقعية الشائعة"""
    random.seed(42)
    requests_static = [
        InferenceRequest(request_id=i, prompt_tokens=50, max_new_tokens=random.choice([10, 20, 100, 150]))
        for i in range(20)
    ]
    requests_continuous = [
        InferenceRequest(request_id=r.request_id, prompt_tokens=r.prompt_tokens, max_new_tokens=r.max_new_tokens)
        for r in requests_static
    ]  # نفس الطلبات بالضبط لمقارنة عادلة

    static_sim = StaticBatchingSimulator(batch_size=4, time_per_token=0.02)
    continuous_sim = ContinuousBatchingSimulator(max_batch_size=4, time_per_step=0.02)

    static_total_time = static_sim.run(requests_static)
    continuous_total_time = continuous_sim.run(requests_continuous)

    print(f"⏱️  Static Batching:     {static_total_time:.2f} ثانية لمعالجة 20 طلبًا")
    print(f"⏱️  Continuous Batching: {continuous_total_time:.2f} ثانية لمعالجة 20 طلبًا")
    print(f"🚀 التسريع: {static_total_time / continuous_total_time:.2f}x")

    avg_wait_static = sum(r.finish_time for r in requests_static) / len(requests_static)
    avg_wait_continuous = sum(r.finish_time for r in requests_continuous) / len(requests_continuous)
    print(f"\n📊 متوسط زمن الانتظار (Static):     {avg_wait_static:.2f} ثانية")
    print(f"📊 متوسط زمن الانتظار (Continuous): {avg_wait_continuous:.2f} ثانية")


if __name__ == "__main__":
    compare_batching_strategies()
```

> **الناتج المتوقع**: ستلاحظ أن Continuous Batching يحقق تسريعًا واضحًا خصوصًا عندما يكون هناك **تباين كبير** في أطوال الطلبات (طلبات قصيرة جدًا تنتظر طلبات طويلة في Static Batching — وهذا بالضبط واقع أي نظام إنتاجي حقيقي حيث لا يعرف أحد مسبقًا طول رد كل مستخدم).

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

- **لا تُكمِّم دون قياس فعلي لتدهور الجودة**: استخدم benchmark داخلي (حتى لو بسيط، 50-100 سؤال من نطاق استخدامك الفعلي) لمقارنة إجابات النموذج قبل وبعد التكميم — فقدان بضع نقاط في MMLU العام قد يكون مقبولًا، لكن فقدان الدقة في مهمة تصنيف طبي حرجة قد لا يكون كذلك.
- **AWQ عادة الخيار الأول العملي اليوم** لمعظم الحالات: دقة أعلى من GPTQ في أغلب المعايير، ومعايرة أسرع، ودعم واسع من vLLM وTGI.
- **استخدم GGUF فقط عندما تحتاج CPU inference أو نشرًا محليًا على أجهزة المستخدمين** (كتطبيقات سطح المكتب)؛ للخوادم الإنتاجية على GPU، GPTQ/AWQ عادة أفضل أداءً.
- **Speculative Decoding يحتاج نموذج draft "متوافقًا" مع النموذج الكبير** (نفس عائلة النماذج أو مُدرَّب بنفس البيانات تقريبًا) — استخدام نموذج draft عشوائي غير مرتبط يُنتج نسبة قبول منخفضة جدًا فتفقد كل الفائدة.
- **لا تطبّق الثلاث تقنيات يدويًا من الصفر في الإنتاج** كما فعلنا تعليميًا هنا — استخدم خادم استدلال جاهز (vLLM يدعم الثلاثة مدمجة) الذي نغطيه بالتفصيل في الفصل القادم.
- **راقب `acceptance_rate` في Speculative Decoding باستمرار في الإنتاج**: انخفاضها المفاجئ يعني أن توزيع المدخلات تغيّر (domain shift) وأن النموذج الصغير لم يعد يتطابق جيدًا، وقد يستدعي ذلك إعادة اختيار أو إعادة تدريب نموذج الـ draft.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| **التكميم بدون بيانات معايرة ممثّلة** | استخدام بيانات معايرة عامة (إنجليزية مثلاً) لنموذج سيُستخدم بالعربية | استخدم بيانات معايرة من نفس توزيع لغة/مجال الاستخدام الفعلي |
| **توقع تسريع تلقائي من التكميم وحده** | الخلط بين "توفير الذاكرة" و"زيادة السرعة" — ليسا نفس الشيء دائمًا | تحقق أن مكتبة الاستدلال تدعم kernels محسّنة لـ INT4/INT8 فعليًا (vLLM, ExLlama) |
| **استخدام نموذج draft كبير جدًا نسبيًا في Speculative Decoding** | تكلفة تشغيل draft تلتهم مكاسب التسريع (`c` كبيرة في المعادلة) | اختر draft أصغر بـ 10-20x على الأقل من target model |
| **تجاهل زمن انتظار الطلبات القصيرة خلف الطويلة** في Static Batching | تجميع طلبات بأطوال متباينة جدًا في نفس الدفعة الثابتة | انتقل لـ Continuous Batching أو فرز الطلبات حسب الطول المتوقع قبل التجميع |
| **عدم اختبار Edge Cases بعد التكميم** (نصوص طويلة جدًا، لغات نادرة، رموز خاصة) | الاختبار فقط على أمثلة "سهلة" نموذجية | ابنِ مجموعة اختبار تشمل الحالات الحدية الفعلية لنطاق استخدامك |
| **الخلط بين group_size الصغير والكبير في GPTQ/AWQ دون فهم الأثر** | group_size أصغر = دقة أعلى لكن overhead أكبر (عدد scale/zero_point أكثر) | جرّب `group_size=128` كنقطة بداية قياسية، واضبط حسب نتائج القياس الفعلي |

---

## 7️⃣ ⚖️ جدول مقارنة طرق Quantization

| الطريقة | الآلية | الدقة المحافَظ عليها | سرعة المعايرة | أفضل استخدام |
|---|---|---|---|---|
| **GPTQ** | تصحيح تسلسلي يعتمد Hessian تقريبية طبقة-بطبقة | جيدة جدًا | متوسطة (دقائق لساعات حسب حجم النموذج) | خوادم GPU، دعم واسع من المكتبات |
| **AWQ** | حماية الأوزان "المهمة" وفق التنشيطات (activation-aware) | ممتازة، غالبًا الأفضل حاليًا | سريعة نسبيًا | الخيار الافتراضي الموصى به لمعظم حالات GPU serving اليوم |
| **GGUF (llama.cpp)** | صيغة تخزين مرنة بمستويات تكميم متعددة (Q4_K_M، إلخ) | جيدة إلى ممتازة حسب المستوى المختار | سريعة | تشغيل محلي على CPU/أجهزة محدودة الموارد، تطبيقات سطح المكتب |
| **bitsandbytes (NF4/INT8)** | تكميم ديناميكي أثناء التحميل، بدون معايرة مسبقة | جيدة | فورية (لا معايرة) | تجارب سريعة وFine-tuning (QLoRA) أكثر من serving إنتاجي |
| **FP8 (نماذج حديثة مثل H100)** | دقة عشرية مباشرة بـ 8 بت (أعلى من INT8 تقليديًا) | ممتازة، قريبة من FP16 | تحتاج دعم عتاد خاص (Hopper+) | أحدث أجيال GPU، تدريب واستدلال معًا |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] قِست الذاكرة والسرعة والجودة **قبل وبعد** أي تكميم على benchmark يمثّل استخدامك الفعلي
- [ ] اخترت طريقة التكميم بناءً على بيئة النشر ($GPU\to AWQ/GPTQ$، CPU/محلي$\to GGUF$)
- [ ] استخدمت بيانات معايرة ممثّلة فعليًا للغة ونطاق استخدامك (وليست بيانات عامة إنجليزية فقط)
- [ ] تحققت أن نموذج draft في Speculative Decoding متوافق فعليًا مع target model (نفس العائلة/التدريب المشابه)
- [ ] راقبت `acceptance_rate` بشكل مستمر في الإنتاج كمؤشر صحة لـ Speculative Decoding
- [ ] اخترت Continuous Batching بدل Static عندما تتوقع تباينًا كبيرًا في أطوال الطلبات
- [ ] اختبرت Edge Cases بعد التكميم (نصوص طويلة، رموز نادرة، لغات متعددة إن وُجدت)
- [ ] استخدمت مكتبة استدلال جاهزة ومُختبرة (vLLM/TGI) بدلًا من تطبيق هذه التقنيات يدويًا في الإنتاج
- [ ] وثّقت نسبة تدهور الجودة المقبولة رسميًا (threshold) قبل اعتماد أي نموذج مُكمَّم للإنتاج
- [ ] خططت لإعادة تقييم دورية (الجودة تتغير مع تحديثات بيانات الاستخدام الفعلي بمرور الوقت)

---

## 9️⃣ 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: اشرح الفرق بين GPTQ وAWQ، ومتى تفضّل أحدهما على الآخر؟**

> كلاهما تقنيتا تكميم بعد التدريب (Post-Training Quantization) تستهدفان تقليل دقة الأوزان من FP16 إلى 4 بت. GPTQ يُصحّح الأوزان طبقة بطبقة بالاعتماد على تقريب مصفوفة Hessian لتقليل تراكم خطأ التكميم عبر الشبكة. AWQ يلاحظ أن نسبة صغيرة من الأوزان (المرتبطة بتنشيطات كبيرة القيمة) لها تأثير غير متناسب على الجودة، فيحميها بدقة أعلى بناءً على إحصائيات التنشيطات الفعلية، ويُكمِّم الباقي بقوة. عمليًا، AWQ يُظهر غالبًا دقة أعلى قليلًا ومعايرة أسرع، لذا أفضّله كخيار افتراضي أولي، لكن أختبر كلاهما على benchmark خاص بمهمتي قبل القرار النهائي لأن الفروق تتفاوت حسب النموذج والمهمة.

**س2: كيف يضمن Speculative Decoding نفس جودة النموذج الأصلي رغم استخدام نموذج أصغر في العملية؟**

> المفتاح هو آلية القبول/الرفض الاحتمالية: لكل توكن يقترحه النموذج الصغير، نقارن احتمال النموذج الكبير به مع احتمال النموذج الصغير، ونقبله باحتمال `min(1, p_target/q_draft)`. إذا رُفض توكن، نولّد بديلًا من توزيع تصحيحي مُصمَّم رياضيًا (الفرق المُطبَّع بين توزيعي target وdraft) بدلًا من توزيع target وحده. هذه الآلية مُثبَتة رياضيًا (في ورقتي Leviathan وChen 2023) لإنتاج **نفس التوزيع الاحتمالي الدقيق** الذي كان سيُنتجه النموذج الكبير بمفرده، لذا لا نضحي بالجودة إطلاقًا — فقط نقلل عدد النداءات الكاملة للنموذج الكبير.

**س3: ما الفرق بين Static Batching وContinuous Batching، ولماذا يُعتبر الثاني ضروريًا في الإنتاج؟**

> Static Batching يُجمِّع عددًا ثابتًا من الطلبات في دفعة واحدة وينتظر حتى ينتهي **أطول طلب** في الدفعة قبل قبول أي طلبات جديدة، مما يُهدر GPU بشكل كبير إذا تفاوتت أطوال الطلبات (وهو الوضع الطبيعي في أي إنتاج حقيقي). Continuous Batching (أو in-flight batching) يعمل على مستوى كل خطوة توليد توكن واحد: فور انتهاء أي طلب في الدفعة، يُستبدل فورًا بطلب جديد من قائمة الانتظار في الخطوة التالية مباشرة، دون انتظار بقية الدفعة. هذا يُبقي GPU مشغولًا بأقصى طاقته باستمرار، ويرفع معدل الإنتاجية (throughput) الكلي بشكل كبير، وهو ما تطبّقه أنظمة serving الحديثة مثل vLLM وTGI.

**س4: لديك ميزانية GPU محدودة لنموذج 70B. صف استراتيجيتك الكاملة لتحسين الاستدلال بالترتيب.**

> أبدأ بـ Quantization (AWQ أو GPTQ إلى 4-bit) لتقليل الذاكرة اللازمة من ~140GB إلى ~35-40GB، مما قد يُمكّن التشغيل على عدد أقل من الـ GPUs أو حتى GPU واحد قوي بدل عدة. ثانيًا، أنشر النموذج عبر خادم استدلال يدعم Continuous Batching وPagedAttention (مثل vLLM) لضمان استغلال كامل لسعة GPU المتاحة عبر طلبات متزامنة. ثالثًا، إذا كانت زمن الاستجابة لكل طلب فردي لا يزال عاليًا (مهم في تطبيقات تفاعلية حساسة للزمن)، أضيف Speculative Decoding بنموذج draft أصغر من نفس العائلة لتسريع كل طلب على حدة. الترتيب يهم: التكميم يحل مشكلة "هل يمكن التشغيل أصلًا؟"، والـ batching يحل "كم طلبًا متزامنًا يمكن خدمته؟"، وSpeculative Decoding يحل "كم يستغرق كل طلب فردي؟" — وهي أبعاد مختلفة تتكامل ولا تتنافس.

**س5: ما هي PagedAttention، وأي مشكلة بالضبط تحلّها في أنظمة serving الحديثة؟**

> تحل مشكلة تجزئة ذاكرة GPU الناتجة عن إدارة KV-Cache بشكل ساذج. في الأنظمة التقليدية، يُحجز لكل طلب نشط كتلة ذاكرة متصلة بحجم أقصى افتراضي (مثلاً 2048 توكن)، حتى لو انتهى الطلب الفعلي بعد 50 توكن فقط — مما يُهدر ذاكرة GPU هائلة. PagedAttention، المُقدَّمة في ورقة vLLM، تُقسِّم ذاكرة KV-Cache لصفحات صغيرة ثابتة الحجم تُحجز ديناميكيًا فقط عند الحاجة الفعلية، بنفس فلسفة الذاكرة الافتراضية في أنظمة التشغيل. هذا يُلغي الهدر الناتج عن التجزئة الداخلية، ويسمح بزيادة كبيرة في عدد الطلبات المتزامنة القابلة للخدمة على نفس كمية ذاكرة GPU، وهو ما مكّن vLLM من تحقيق زيادات كبيرة في الإنتاجية مقارنة بالأنظمة السابقة.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة**: ابنِ تجربة مقارنة شاملة لنموذج مفتوح المصدر صغير (مثل `Qwen2.5-0.5B-Instruct` أو `facebook/opt-1.3b`) عبر أربع إعدادات:

1. **Baseline**: FP16 بدون أي تحسين.
2. **Quantized فقط**: نفس النموذج بعد تكميم AWQ أو GPTQ إلى 4-bit.
3. **Quantized + Speculative Decoding**: أضف نموذج draft أصغر بكثير من نفس العائلة.
4. **قياس تحت الحمل**: شغّل 20 طلبًا "وهميًا" متزامنًا (بأطوال متفاوتة عشوائيًا بين 10-150 توكن) عبر محاكاة Continuous Batching من الكود أعلاه، وقارن الإنتاجية الكلية مع Static Batching.

لكل إعداد، سجّل في جدول نهائي: **ذروة ذاكرة GPU، متوسط زمن الاستجابة لكل طلب، الإنتاجية الكلية (توكن/ثانية عبر كل الطلبات)، ودرجة جودة تقريبية** (قارن 10 إجابات يدويًا بين Baseline وQuantized للتأكد من عدم وجود تدهور ملحوظ).

**سؤال تحليلي ختامي**: في أي سيناريو استخدام (دردشة تفاعلية فورية؟ معالجة دفعية ضخمة offline؟ API عام بحمل متغير؟) يكون الاستثمار في كل تقنية من الثلاث أكثر أهمية نسبيًا من الأخرى؟ برّر إجابتك بالأرقام التي جمعتها.

---

## 1️⃣1️⃣ 🔗 جسر للفصل التالي

بنينا اليوم فهمًا عميقًا لـ **آليات** تحسين الاستدلال من الداخل — لكن في الإنتاج الفعلي، نادرًا ما تُطبّق هذه الخوارزميات يدويًا من الصفر كما فعلنا تعليميًا. بدلًا من ذلك، تعتمد على **خوادم استدلال جاهزة ومُحسَّنة بعناية فائقة** من فرق هندسية متخصصة طوّرت هذه التقنيات (وأكثر) في أنظمة إنتاجية مُختبرة على نطاق ضخم.

في الفصل القادم، **الفصل 60: خوادم الاستدلال — vLLM وTGI وTensorRT-LLM وllama.cpp**، سننتقل من "كيف تعمل هذه التقنيات داخليًا؟" إلى "كيف تنشر نموذجك فعليًا في دقائق باستخدام أفضل أداة لحالتك؟" — مع مقارنة عملية مباشرة بين الأدوات الأربعة الأكثر استخدامًا في الصناعة اليوم، ومتى تختار كل واحدة منها بالضبط.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية الأساسية:**
- Frantar, E., et al. (2022). *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*. arXiv:2210.17323
- Lin, J., et al. (2023). *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*. arXiv:2306.00978
- Leviathan, Y., Kalman, M., & Matias, Y. (2023). *"Fast Inference from Transformers via Speculative Decoding"*. ICML 2023. arXiv:2211.17192
- Kwon, W., et al. (2023). *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023 (ورقة vLLM الأساسية). arXiv:2309.06180

**مصادر إضافية:**
- Chen, C., et al. (2023). *"Accelerating Large Language Model Decoding with Speculative Sampling"*. DeepMind. arXiv:2302.01318
- Dettmers, T., et al. (2023). *"QLoRA: Efficient Finetuning of Quantized LLMs"*. arXiv:2305.14314 (خلفية إضافية حول NF4 وbitsandbytes)
- وثائق مكتبة `AutoGPTQ` وOptimum من Hugging Face: huggingface.co/docs/optimum
- وثائق `llama.cpp` ومستويات تكميم GGUF: github.com/ggerganov/llama.cpp
- Yu, G.-I., et al. (2022). *"Orca: A Distributed Serving System for Transformer-Based Generative Models"*. OSDI 2022 (الورقة التي قدّمت فكرة iteration-level/continuous batching لأول مرة)

---

✅ انتهى الفصل 59. أخبرني متى تريد المتابعة إلى الفصل 60: خوادم الاستدلال — vLLM وTGI وTensorRT-LLM وllama.cpp! 🚀

==========================================================================================================================

---

- **تجربة Python:** [`chapter_59.py`](../../../book_code/examples/chapters/chapter_59.py)
- **دفتر تفاعلي:** [`chapter_59.ipynb`](../../../book_code/notebooks/chapters/chapter_59.ipynb)
