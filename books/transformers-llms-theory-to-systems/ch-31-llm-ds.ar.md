## الفصل 31: الدمج (Model Merging) — عندما يصبح 1+1 أكبر من 2

## افتتاحية: حكاية الطباخين الثلاثة والطبق الواحد

في مطعم صغير، كان هناك ثلاثة طهاة، كل واحد بارع في مطبخ مختلف. الأول كان **معلمًا في المأكولات الإيطالية**: الباستا، الريزوتو، التيراميسو. الثاني كان **معلمًا في المأكولات اليابانية**: السوشي، الرامن، التمبورا. الثالث كان **معلمًا في المأكولات الهندية**: الكاري، البيرياني، التندوري.

جاء صاحب المطعم وقال: “أريد قائمة واحدة تناسب الجميع. لكنني لا أملك وقتًا لتدريب طهاة جدد، ولا مالًا لفتح ثلاثة مطاعم”. جلس الطهاة يفكرون. ثم اقترح أحدهم فكرة جنونية: **لماذا لا ندمج وصفاتنا؟** ليس بخلط عشوائي، بل بأخذ **أفضل ما في كل مطبخ**: بهارات إيطالية، تقنيات يابانية، توابل هندية. النتيجة: طبق **لم يصنعه أحد من قبل**، لكنه يجمع مهارات الثلاثة. لم يكن أفضل من أي منهم في تخصصه، لكنه كان **جيدًا في الكل**، وبتكلفة **طبق واحد**.

هذا هو **دمج النماذج (Model Merging)**. لديك نموذج متخصص في الرياضيات، وآخر في البرمجة، وثالث في العربية. بدلًا من تدريب نموذج رابع (مكلف، بطيء، يحتاج بيانات)، **تدمج أوزانهم** بطريقة ذكية، فتحصل على نموذج يجمع مهاراتهم. لا تدريب. لا بيانات. فقط **رياضيات على الأوزان**.

لكن، كما سنرى، الدمج ليس “متوسطًا بسيطًا”. المتوسط البسيط قد **يدمر** النماذج. الدمج الناجح يحتاج إلى فهم **ما الذي ندمجه**، و**كيف نتداخل**، و**متى يكون الدمج مناسبًا**. هذا الفصل هو دليل الطباخين الثلاثة: كيف تدمج مهاراتهم دون أن تفسد الطبق.

## 31.1 لماذا الدمج؟ ومتى لا تستخدمه؟

### 31.1.1 المزايا

| الميزة | الوصف |
| --- | --- |
| **صفر تدريب** | لا GPU، لا بيانات، لا وقت تدريب |
| **سرعة** | دقائق (مقابل أيام/أسابيع للتدريب) |
| **توفير** | لا تكلفة حوسبة |
| **مرونة** | يمكن دمج عدة نماذج، بطرق مختلفة |
| **جودة** | غالبًا يحافظ على مهارات النماذج الأصلية، وأحيانًا يحسنها |

> **دراسة**: نموذج مدموج من نماذج متخصصة يمكن أن يتفوق على **كل** النماذج الأصلية في مهام لم يتدرب عليها أي منها. هذا يسمى **“الانبثاق” (Emergence)** من الدمج.

### 31.1.2 متى لا تستخدم الدمج؟

1. **النماذج مختلفة المعمارية**: لا يمكن دمج LLaMA مع Qwen (أبعاد مختلفة، طبقات مختلفة). الدمج يحتاج إلى **نفس المعمارية** (أو على الأقل نفس الأشكال).
2. **النماذج مختلفة في الأساس**: إذا كان نموذج مدرب على العربية، وآخر على الصينية، فالدمج قد ينتج **تشويشًا**، وليس مهارة مشتركة.
3. **تحتاج إلى سلوك محدد جدًا**: الدمج لا يضيف معرفة **جديدة**. إنه يجمع ما تعلمته النماذج. إذا كنت تريد معرفة جديدة، استخدم Fine-tuning أو RAG.
4. **النماذج متباعدة جدًا**: إذا كانت النماذج مختلفة في التوزيع (مثلًا، واحد مدرب على بيانات طبية، وآخر على بيانات قانونية)، فالدمج قد يضعف **الاثنين**.

> **نصيحة 2026**: الدمج ممتاز عندما يكون لديك **عدة نماذج متخصصة** (LoRA، أو نماذج كاملة)، وتريد **نموذجًا واحدًا** يجمع مهاراتها. إنه “الخيار الثالث” بعد “النموذج الواحد الكبير” و“عدة نماذج منفصلة”.

## 31.2 المتوسط البسيط: لماذا يفشل غالبًا؟

### 31.2.1 الفكرة

أبسط دمج: متوسط الأوزان.

W_(merged) = 1/N Σᵢ₌₁ᴺ Wᵢ

إذا كان لديك نموذجان، فكل وزن في النموذج المدموج هو متوسط الوزنين المتقابلين.

### 31.2.2 لماذا يفشل؟

تخيل أن نموذج A تعلم أن “القطة” مرتبطة بـ“مياو”، ونموذج B تعلم أن “القطة” مرتبطة بـ“مواء”. عند المتوسط، قد يصبح الوزن **صفرًا** (يلغي كل منهما الآخر)، فتفقد “القطة” ارتباطها بأي منهما. هذا يسمى **“تداخل الأوزان” (Weight Interference)**.

> **تشبيه**: تخيل أنك تريد دمج وصفات شوربة عدس وشوربة طماطم. إذا خلطتهما بالتساوي، فقد تحصل على **ماء أحمر بلا طعم**. الأفضل: احتفظ بالتوابل الأساسية لكل منهما، وامزج الباقي.

### 31.2.3 متى يعمل المتوسط البسيط؟

- عندما تكون النماذج **قريبة جدًا** (نفس النموذج، تدريب مختلف، نفس البيانات تقريبًا).
- عندما تكون النماذج **نفس البذرة**، وتدربت على نفس المهمة.
- في **Model Soups** (أدناه)، حيث النماذج هي نسخ من نفس التدريب.

## 31.3 Model Soups: متوسط نماذج نفس التدريب

### 31.3.1 الفكرة

**Model Soups** (Wortsman et al., 2022) هو أبسط أشكال الدمج: تأخذ **عدة نسخ** من نفس النموذج، دربتها بنفس الإعدادات لكن ببذور مختلفة (أو تحقق مختلف)، وتأخذ متوسط أوزانها. النتيجة: نموذج **أكثر استقرارًا**، وأفضل تعميمًا.

**لماذا يعمل؟** لأن النماذج المختلفة تلتقط “حلولًا” مختلفة قليلًا، والمتوسط يقترب من “الحل الأمثل” في وسط “وادي الخسارة” (loss valley).

### 31.3.2 كود: Model Soup

````python
import torch
from transformers import AutoModelForCausalLM

def model_soup(model_paths: list[str], output_path: str):
    """
    يدمج عدة نماذج (نفس المعمارية) بمتوسط الأوزان.
    """
    # حمل النماذج
    models = [AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16) for p in model_paths]

    # تحقق من التطابق
    state_dicts = [m.state_dict() for m in models]
    keys = state_dicts[0].keys()
    for sd in state_dicts[1:]:
        assert set(sd.keys()) == set(keys), "State dicts must have the same keys"

    # متوسط
    merged_sd = {}
    for key in keys:
        tensors = [sd[key] for sd in state_dicts]
        # للطبقات العددية (int)، لا نأخذ متوسطًا (مثل num_batches_tracked)
        if tensors[0].dtype in [torch.int64, torch.int32, torch.bool]:
            merged_sd[key] = tensors[0]
        else:
            merged_sd[key] = torch.stack(tensors).mean(dim=0)

    # حمل في نموذج جديد
    merged_model = AutoModelForCausalLM.from_pretrained(model_paths[0], torch_dtype=torch.bfloat16)
    merged_model.load_state_dict(merged_sd)
    merged_model.save_pretrained(output_path)
    print(f"Merged model saved to {output_path}")

# مثال
model_soup(["./model_seed1", "./model_seed2", "./model_seed3"], "./soup_model")
````

> **نصيحة**: Model Soups يعمل بشكل أفضل عندما تكون النماذج **قريبة** (مثلًا، نفس التدريب، بذور مختلفة). لا تستخدمه لدمج نماذج متخصصة (مثل الرياضيات والبرمجة). استخدم TIES أو DARE بدلًا من ذلك.

### 31.3.3 Model Soups مع LoRA

يمكنك أيضًا دمج **عدة LoRAs** على نفس النموذج الأساسي. هذا شائع جدًا، لأن LoRA صغيرة، والدمج سريع.

````python
from peft import PeftModel

def merge_loras(base_model, lora_paths: list[str], weights: list[float] = None):
    """
    يدمج عدة LoRAs بأوزان محددة.
    """
    if weights is None:
        weights = [1.0 / len(lora_paths)] * len(lora_paths)

    base_sd = base_model.state_dict()
    merged_sd = {k: v.clone() for k, v in base_sd.items()}

    for path, w in zip(lora_paths, weights):
        lora = PeftModel.from_pretrained(base_model, path)
        lora_sd = lora.state_dict()
        for k in lora_sd:
            if "lora" in k:
                # أضف المساهمة المرجحة
                if k in merged_sd:
                    merged_sd[k] = merged_sd[k] + w * (lora_sd[k] - base_sd.get(k, 0))
                else:
                    merged_sd[k] = w * lora_sd[k]

    merged_model = AutoModelForCausalLM.from_pretrained(base_model.config._name_or_path)
    merged_model.load_state_dict(merged_sd)
    return merged_model
````

> **تحذير**: دمج LoRA ليس دمجًا بسيطًا للأوزان. LoRA تعدل **المصفوفات**، والدمج الصحيح يتطلب **دمج المساهمات** (وليس الأوزان نفسها). استخدم `peft` library، التي توفر `merge_and_unload` لـ LoRA واحدة. لدمج عدة LoRAs، استخدم مكتبات متخصصة (مثل `mergekit`).

## 31.4 TIES-Merging: حل التداخل

### 31.4.1 المشكلة

عندما تدمج نماذج متخصصة، قد **تتداخل** الأوزان: بعض الأوزان تريد أن تكون كبيرة (للمهمة A)، وبعضها صغيرة (للمهمة B). المتوسط البسيط يلغيها.

### 31.4.2 الفكرة

**TIES-Merging** (Yadav et al., 2023) يحل ذلك بثلاث خطوات:

1. **Trim**: لكل معامل، احتفظ فقط بأكبر k% من التغييرات (delta عن النموذج الأساسي). الباقي يصبح صفرًا. هذا يزيل “الضجيج” (التغييرات الصغيرة غير المهمة).
2. **Elect Sign**: لكل معامل، حدد **الإشارة** (موجب/سالب) بناءً على التصويت المرجح. إذا تعارضت الإشارات، فاختر الإشارة الأكثر “وزنًا”.
3. **Disjoint Merge**: ادمج فقط التغييرات التي **تتفق** مع الإشارة المختارة. الباقي يصبح صفرًا.

النتيجة: دمج **أنظف**، مع احتفاظ بمهارات متعددة، دون تداخل.

### 31.4.3 كود: TIES-Merging (مبسط)

````python
def ties_merge(
    base_state_dict: dict,
    finetuned_state_dicts: list[dict],
    k: float = 0.2,  # احتفظ بأعلى 20% من التغييرات
    weights: list[float] = None,
):
    """
    TIES-Merging: Trim, Elect Sign, Disjoint Merge.
    """
    if weights is None:
        weights = [1.0] * len(finetuned_state_dicts)
    assert len(weights) == len(finetuned_state_dicts)

    merged = {}
    for key in base_state_dict:
        base = base_state_dict[key]
        if base.dtype in [torch.int64, torch.int32, torch.bool]:
            merged[key] = base
            continue

        # 1. Trim: احتفظ بأكبر k% من |delta|
        deltas = []
        for sd in finetuned_state_dicts:
            delta = sd[key] - base
            # احتفظ بأكبر k% فقط
            flat = delta.flatten()
            kth = int(len(flat) * k)
            if kth > 0:
                threshold = flat.abs().topk(kth).values.min()
                delta = torch.where(delta.abs() >= threshold, delta, torch.zeros_like(delta))
            deltas.append(delta)

        # 2. Elect Sign: التصويت المرجح
        stacked = torch.stack(deltas)  # (N, ...)
        weighted = stacked * torch.tensor(weights).view(-1, *([1] * (stacked.dim() - 1)))
        sign = torch.sign(weighted.sum(dim=0))

        # 3. Disjoint Merge: ادمج فقط ما يتفق مع الإشارة
        merged_delta = torch.zeros_like(base)
        count = torch.zeros_like(base)
        for delta, w in zip(deltas, weights):
            agree = (torch.sign(delta) == sign) & (delta != 0)
            merged_delta += torch.where(agree, delta * w, torch.zeros_like(delta))
            count += agree.float() * w
        merged_delta = merged_delta / count.clamp(min=1e-8)

        merged[key] = base + merged_delta

    return merged
````

> **نصيحة**: $k=0.2$ (20%) هو الافتراضي الشائع. إذا كانت النماذج متباعدة جدًا، فخفّض k (10%). إذا كانت متقاربة، فارفعها (30–50%).

> **تحذير**: TIES-Merging يفترض أن النماذج **مبنية على نفس النموذج الأساسي**. إذا كانت النماذج مدربة من الصفر (لا أساس مشترك)، فالدمج سيفشل. تأكد من أن لديك `base_state_dict` (النموذج الأصلي قبل Fine-tuning).

### 31.4.4 متى تستخدم TIES؟

| الحالة | TIES؟ |
| --- | --- |
| دمج نماذج متخصصة (رياضيات + برمجة) | ✅ نعم |
| النماذج متقاربة (نفس المهمة) | ❌ Model Soups أبسط |
| النماذج متباعدة جدًا | ⚠️ TIES قد لا يكفي (استخدم DARE أو Task Arithmetic) |
| لديك نموذج أساس مشترك | ✅ نعم (ضروري) |

## 31.5 DARE: إسقاط التغييرات الصغيرة

### 31.5.1 الفكرة

**DARE** (Drop And REscale) (Yu et al., 2024) يسأل: هل كل التغييرات في Fine-tuning مهمة؟ وجدوا أن **معظم التغييرات صغيرة** (قريبة من الصفر)، ويمكن **إسقاطها** دون خسارة كبيرة. التغييرات الكبيرة فقط هي التي تحمل “المهارة”.

### 31.5.2 كيف يعمل؟

1. **Drop**: لكل معامل، أسقط التغييرات الصغيرة (اجعلها صفرًا)، باحتمال p.
2. **Rescale**: اضرب التغييرات الباقية في 1/(1-p) للحفاظ على التوقع.
3. **Merge**: ادمج التغييرات الباقية (بمتوسط، أو TIES).

````python
def dare_merge(
    base_state_dict: dict,
    finetuned_state_dicts: list[dict],
    drop_rate: float = 0.9,  # أسقط 90% من التغييرات الصغيرة
    weights: list[float] = None,
):
    """
    DARE-Merge: Drop, Rescale, ثم دمج.
    """
    if weights is None:
        weights = [1.0] * len(finetuned_state_dicts)

    merged = {}
    for key in base_state_dict:
        base = base_state_dict[key]
        if base.dtype in [torch.int64, torch.int32, torch.bool]:
            merged[key] = base
            continue

        total_delta = torch.zeros_like(base)
        for sd, w in zip(finetuned_state_dicts, weights):
            delta = sd[key] - base
            # Drop: قناع عشوائي
            mask = (torch.rand_like(delta) > drop_rate).float()
            # Rescale
            delta = delta * mask / (1 - drop_rate)
            total_delta += w * delta

        merged[key] = base + total_delta / sum(weights)

    return merged
````

> **نصيحة**: `drop_rate=0.9` (أسقط 90%) هو الافتراضي. هذا يبدو جريئًا، لكن التغييرات الصغيرة **فعلاً** لا تحمل معلومة. جرّب `0.5`–`0.95`، وقس.

> **مقارنة**: DARE أبسط من TIES، لكنه **عشوائي**. TIES أكثر تحديدًا (يستخدم الإشارة). في الممارسة، DARE + TIES (معًا) يعملان بشكل جيد: DARE يسقط الضجيج، TIES يحل التداخل.

## 31.6 Task Arithmetic: الجمع والطرح

### 31.6.1 الفكرة

**Task Arithmetic** (Ilharco et al., 2023) يعامل “المهارة” كـ**متجه** يمكن جمعه وطرحه:

W_(merged) = W_(base) + λ Σᵢ (Wᵢ - W_(base))

حيث Wᵢ - W_(base) هو “متجه المهمة” (task vector). إذا كان لديك نموذج متخصص في الرياضيات، فمتجه المهمة هو “اتجاه الرياضيات”. إذا جمعت متجه الرياضيات مع متجه البرمجة، فتحصل على نموذج **يجمع المهارتين**. وإذا **طرحت** متجه “الوقاحة” من نموذج مهذب، فقد تحصل على نموذج **أكثر تهذيبًا**.

### 31.6.2 كود: Task Arithmetic

````python
def task_arithmetic(
    base_state_dict: dict,
    task_state_dicts: list[dict],
    lambdas: list[float] = None,
):
    """
    Task Arithmetic: ادمج متجهات المهام.
    """
    if lambdas is None:
        lambdas = [1.0] * len(task_state_dicts)

    merged = {}
    for key in base_state_dict:
        base = base_state_dict[key]
        if base.dtype in [torch.int64, torch.int32, torch.bool]:
            merged[key] = base
            continue

        delta = torch.zeros_like(base)
        for sd, lam in zip(task_state_dicts, lambdas):
            delta += lam * (sd[key] - base)

        merged[key] = base + delta

    return merged
````

### 31.6.3 كود: طرح مهمة (Task Negation)

````python
def task_negation(
    base_state_dict: dict,
    positive_state_dict: dict,   # النموذج الذي نريد "إضافته"
    negative_state_dict: dict,   # النموذج الذي نريد "طرحه"
    lambda_pos: float = 1.0,
    lambda_neg: float = 1.0,
):
    """
    Task Arithmetic: أضف مهمة، واطرح أخرى.
    """
    merged = {}
    for key in base_state_dict:
        base = base_state_dict[key]
        if base.dtype in [torch.int64, torch.int32, torch.bool]:
            merged[key] = base
            continue

        pos_delta = positive_state_dict[key] - base
        neg_delta = negative_state_dict[key] - base
        merged[key] = base + lambda_pos * pos_delta - lambda_neg * neg_delta

    return merged
````

> **متى تستخدم Task Arithmetic؟** عندما تريد **إضافة مهارة** (مثل تعليم النموذج أسلوبًا جديدًا)، أو **إزالة سلوك** (مثل تقليل الوقاحة). إنه بسيط وفعال، لكنه قد يسبب **تداخلًا** إذا كانت المهارات متباعدة. ادمجه مع TIES أو DARE.

## 31.7 SLERP: الدمج الكروي

### 31.7.1 الفكرة

**SLERP** (Spherical Linear Interpolation) هو دمج **بين نموذجين فقط**، يأخذ في الاعتبار **الانحناء** في فضاء الأوزان. بدلًا من الخط المستقيم (متوسط)، يتحرك على **سطح كروي** بين النموذجين.

W_(merged) = (sin((1-t)Ω))/(sinΩ) W₁ + (sin(tΩ))/(sinΩ) W₂

حيث Ω هي الزاوية بين المتجهين.

### 31.7.2 كود: SLERP

````python
def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float = 0.5, eps: float = 1e-8):
    """
    SLERP بين متجهين.
    """
    # تطبيع
    v0_norm = v0 / (v0.norm() + eps)
    v1_norm = v1 / (v1.norm() + eps)

    # زاوية
    dot = (v0_norm * v1_norm).sum()
    dot = dot.clamp(-1 + eps, 1 - eps)
    omega = torch.acos(dot)

    # إذا كانت الزاوية صغيرة، استخدم الاستيفاء الخطي
    if omega.abs() < 1e-3:
        return (1 - t) * v0 + t * v1

    sin_omega = torch.sin(omega)
    return (torch.sin((1 - t) * omega) / sin_omega) * v0 + (torch.sin(t * omega) / sin_omega) * v1

def slerp_merge(sd1: dict, sd2: dict, t: float = 0.5):
    """
    SLERP على كل المعاملات.
    """
    merged = {}
    for key in sd1:
        if sd1[key].dtype in [torch.int64, torch.int32, torch.bool]:
            merged[key] = sd1[key]
        else:
            merged[key] = slerp(sd1[key].float(), sd2[key].float(), t).to(sd1[key].dtype)
    return merged
````

> **نصيحة**: SLERP يعمل بشكل أفضل لـ **نموذجين**، وليس أكثر. لعدة نماذج، استخدم TIES أو DARE. SLERP شائع جدًا في دمج **نماذج Stable Diffusion** (لأنه يحافظ على “الانسجام” البصري).

## 31.8 المقارنة: أي طريقة تختار؟

| الطريقة | عدد النماذج | متى تختارها | تعقيد |
| --- | --- | --- | --- |
| **Model Soups** | 2+ (نفس التدريب) | بذور مختلفة، نفس المهمة | منخفض |
| **SLERP** | 2 | نموذجان، تريد انسيابية | منخفض |
| **Task Arithmetic** | 2+ | إضافة/طرح مهارة | منخفض |
| **TIES** | 2+ | تداخل في الأوزان | متوسط |
| **DARE** | 2+ | تريد إسقاط الضجيج | منخفض |
| **DARE + TIES** | 2+ | **الأفضل عمومًا** | متوسط |
| **Linear (متوسط)** | 2+ | النماذج متقاربة جدًا | منخفض |

> **قاعدة 2026**: ابدأ بـ **DARE + TIES** إذا كنت تدمج نماذج متخصصة. استخدم **Model Soups** إذا كانت النماذج من نفس التدريب. استخدم **Task Arithmetic** إذا كنت تريد إضافة/طرح مهارة محددة.

### 31.8.1 استخدام `mergekit`

بدلًا من كتابة الكود يدويًا، استخدم **mergekit** (مكتبة مفتوحة المصدر)، التي تدعم كل هذه الطرق:

````bash
pip install mergekit
````

````yaml
# config.yaml
models:
  - model: ./math_model
  - model: ./code_model
merge_method: ties
base_model: ./base_model
parameters:
  density: 0.2
  weight: [0.5, 0.5]
dtype: bfloat16
````

````bash
mergekit-yaml config.yaml ./merged_model
````

> **نصيحة**: `mergekit` هي الأداة القياسية في 2026. لا تعد كتابة الكود يدويًا إلا للتعلم. تدعم كل الطرق (TIES، DARE، SLERP، Task Arithmetic، وغيرها)، وتتعامل مع الحالات الحدية.

## 31.9 الأخطاء الشائعة: القائمة السوداء

### 1. دمج نماذج بمعماريات مختلفة

**العرض**: خطأ في تحميل `state_dict`، أو نتائج عشوائية.

**الحل**: تحقق من تطابق المفاتيح والأشكال قبل الدمج.

### 2. دمج نماذج بدون نموذج أساس مشترك

**العرض**: النموذج المدموج يفقد كل مهارة.

**الحل**: TIES وDARE وTask Arithmetic تحتاج إلى `base_state_dict`.

### 3. متوسط بسيط لنماذج متباعدة

**العرض**: النموذج المدموج أسوأ من أي منهما.

**الحل**: استخدم TIES أو DARE.

### 4. نسيان `dtype` الصحيح

**Opening**: خطأ في `torch.stack` (بعضها BF16، بعضها FP32).

**الحل**: وحّد `dtype` قبل الدمج.

### 5. دمج `num_batches_tracked` أو `position_ids`

**العرض**: خطأ في التحميل.

**الحل**: لا تدمج المعاملات العددية (int/bool)، استخدم قيم النموذج الأساسي.

### 6. `density` عالية جدًا في TIES

**العرض**: تداخل يفسد الدمج.

**الحل**: ابدأ بـ `0.2`، وعدّل.

### 7. `drop_rate` منخفض جدًا في DARE

**العرض**: لا فائدة، النموذج المدموج مشابه للمتوسط.

**الحل**: ابدأ بـ `0.9`.

### 8. دمج LoRAs كأنها أوزان كاملة

**العرض**: نتائج غير صحيحة.

**الحل**: استخدم `mergekit` أو `peft`، التي تتعامل مع LoRA بشكل صحيح.

### 9. عدم تقييم بعد الدمج

**العرض**: النموذج يبدو جيدًا في التحميل، ويفشل في المهام.

**الحل**: قس على مهامك، وقارن مع النماذج الأصلية.

### 10. الاعتقاد أن الدمج “سحر”

**العرض**: توقعات غير واقعية، وإحباط.

**الحل**: الدمج ليس سحرًا. قد لا يفيد، أو قد يضر. اختبر، قارن، ووثّق.

## 31.10 أفضل الممارسات: قائمة المهندس المحترف

1. **استخدم `mergekit`**. لا تعد كتابة الكود يدويًا.
2. **تأكد من نفس المعمارية** قبل الدمج.
3. **استخدم نموذجًا أساسًا مشتركًا** (TIES، DARE، Task Arithmetic).
4. **ابدأ بـ DARE + TIES** لدمج النماذج المتخصصة.
5. **Model Soups** للنماذج من نفس التدريب.
6. **SLERP** لنموذجين فقط.
7. **Task Arithmetic** لإضافة/طرح مهارة.
8. **وحّد `dtype`** قبل الدمج.
9. **لا تدمج المعاملات العددية** (int/bool).
10. **قيّم بعد الدمج** على مهامك، وقارن مع النماذج الأصلية.
11. **وثّق كل قرار**: الطريقة، `density`، `drop_rate`، الأوزان. “لماذا هذا النموذج المدموج أفضل؟” سؤال ستحتاج الإجابة عليه.
12. **القياس هو الحكم**. لا تفترض. اختبر، قارن، ووثّق.

## 31.11 تمرين شامل: مختبر الدمج

### السيناريو

لديك ثلاثة نماذج LoRA على `Qwen2.5-1.5B`:

- `math_lora`: متخصص في الرياضيات.
- `code_lora`: متخصص في البرمجة.
- `arabic_lora`: متخصص في العربية.

تريد دمجها في نموذج واحد.

### المطلوب

1. **ادمج بمتوسط بسيط**. قس الأداء على مهام الرياضيات، البرمجة، العربية.
2. **ادمج بـ TIES** ($density=0.2$). قارن.
3. **ادمج بـ DARE** (`drop_rate=0.9`). قارن.
4. **ادمج بـ DARE + TIES**. قارن.
5. **ادمج بـ Task Arithmetic** (وزن 1.0 لكل مهمة). قارن.
6. **قارن مع كل LoRA منفصلة**. أيها أفضل؟
7. **اكتب تقريرًا**: أي طريقة كانت الأفضل؟ لماذا؟ ما المقايضات؟

### تمرين إضافي (متقدم)

جرّب **Task Negation**: اطرح `rude_lora` (نموذج وقح) من `polite_lora` (نموذج مهذب). هل يصبح النموذج **أكثر تهذيبًا**؟

### تمرين بحثي

اقرأ ورقة **"TIES-Merging: Resolving Interference When Merging Models"**. كيف يقيسون “التداخل”؟ هل يمكنك تطبيق فكرة مماثلة على دمج LoRAs عربية؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **الدمج يجمع مهارات نماذج متعددة**، دون تدريب.
2. **المتوسط البسيط يفشل** في النماذج المتباعدة (تداخل الأوزان).
3. **Model Soups** للنماذج من نفس التدريب. **TIES/DARE** للنماذج المتخصصة.
4. **TIES**: Trim، Elect Sign، Disjoint Merge. يحل التداخل.
5. **DARE**: Drop، Rescale، Merge. يسقط الضجيج.
6. **Task Arithmetic**: متجهات المهام، جمع وطرح.
7. **SLERP**: لنموذجين فقط، مع انحناء.
8. **DARE + TIES** هو الأفضل عمومًا في 2026.
9. **استخدم `mergekit`**. لا تعد كتابة الكود يدويًا.
10. **الأخطاء الشائعة قاتلة**: معماريات مختلفة، عدم وجود أساس، `dtype` خاطئ، نسيان تقييم.
11. **القياس هو الحكم**. لا تفترض. اختبر، قارن، ووثّق.

## افتتاحية الفصل الثاني والثلاثين: "التشذيب (Pruning) واستعادة الجودة"

في الفصل التالي، سنغادر الدمج، وندخل عالم **التشذيب**: كيف نحذف أجزاء من النموذج (طبقات، رؤوس، معاملات) دون أن نخسره؟ ما الفرق بين **Structured** و**Unstructured**؟ كيف نستخدم **Self-Data Distillation** لاستعادة الجودة؟ وما الأخطاء التي تجعل التشذيب “يدمر” النموذج بدلًا من “ضغطه”؟

> **سؤال يفتح الشهية**: هل تعلم أن تشذيب 6 طبقات من Llama-3.1-8B، ثم استخدام Self-Data Distillation، يمكن أن يحافظ على **97%** من الجودة، مع نموذج أصغر بنسبة **25%**؟ كيف؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![دمج النماذج: مزج الأقدار دون تدريب](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f25_merge.png)
*شكل 31.1: دمج النماذج: مزج الأقدار دون تدريب*
