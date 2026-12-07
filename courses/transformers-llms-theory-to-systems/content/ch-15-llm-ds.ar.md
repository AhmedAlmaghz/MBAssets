## الفصل 15: حلقة التدريب (Pre-training) — حيث يتحول النموذج من ورق إلى عقل

## افتتاحية: حكاية النحات الذي كسر تمثاله في الليلة الأخيرة

في أحد المعارض، كان هناك نحات موهوب اسمه “مراد”. قضى ثلاثة أشهر في نحت تمثال من الرخام. كان العمل ساحرًا: تفاصيل دقيقة، توازن مثالي، تعبير حي. في الليلة التي سبقت المعرض، قرر أن يضيف “لمسة أخيرة”: مطرقة صغيرة لتلميع الحافة. ضرب بحماس، فانشقت الحافة، ثم امتد الصدع إلى الكتف، ثم انهار التمثال. ثلاثة أشهر من العمل، ضاعت في ثانية.

حلقة التدريب (Training Loop) هي تلك الليلة الأخيرة. يمكنك أن تبني نموذجًا رائعًا (كما فعلنا في الفصل الرابع عشر)، وبيانات نظيفة (كما في الفصل الثالث عشر)، وبنية تحتية سليمة (كما في الفصل الثالث). لكن إذا كانت حلقة التدريب خاطئة — معامل واحد، سطر واحد، أو ترتيب خطوة واحدة — فسيتحول النموذج إلى ركام من `NaN`، أو يدور في حلقة لا تنتهي من عدم التعلم. هذا الفصل هو دليل النحات الذي لا يكسر تمثاله. سنتعلم كيف نضبط كل مطرقة، وكل خطوة، وكل لحظة، ليتقارب النموذج دون انهيار.

## 15.1 حلقة التدريب: الفكرة البسيطة والتفاصيل القاتلة

### 15.1.1 الأنماط الخمسة التي يجب أن تعرفها

قبل أن نكتب أي كود، لنفهم الحلقة. كل حلقة تدريب، مهما بدت معقدة، هي مجرد تكرار لهذه الخطوات:

````text
for batch in dataloader:
    1. انقل البيانات إلى الجهاز
    2. صفّر التدرجات
    3. مرر أماميًا (forward)
    4. احسب الخسارة
    5. مرر عكسيًا (backward)
    6. قص التدرجات (clip)
    7. حدّث الأوزان
    8. صفّر التدرجات (مرة أخرى، للدفعة التالية)
````

هذا كل شيء. لكن التفاصيل القاتلة تكمن في **متى**، و**كيف**، و**بأي ترتيب**. دعنا نستعرض الأخطاء التي تقتل النماذج:

| الخطأ | ماذا يحدث؟ | كيف تتجنبه؟ |
| --- | --- | --- |
| نسيان `zero_grad` | التدرجات تتراكم، التدريب ينفجر | `optimizer.zero_grad(set_to_none=True)` في البداية |
| نسيان `loss / accum_steps` | معدل التعلم الفعلي يتضاعف | اقسم دائمًا |
| `clip_grad_norm_` بعد `step` | لا فائدة، التدرجات تنفجر | استدعها **بين** `backward` و`step` |
| `loss.backward()` بدون `retain_graph` | خطأ إذا كنت تستخدم الرسم البياني مرتين | `retain_graph=True` (نادرًا) |
| `model.train()` ناقص | Dropout/BatchNorm لا يعملان | `model.train()` قبل الحلقة |
| `model.eval()` ناقص | نتائج تقييم غير صحيحة | `model.eval()` قبل التقييم |

> **نصيحة**: اطبع الحلقة على ورقة، وعلّقها أمامك. كل سطر له سبب. إذا لم تعرف سبب سطر، اسأل. سؤال “لماذا هذا السطر؟” هو أول خطوة في التشخيص.

## 15.2 دالة الخسارة: ماذا نطلب من النموذج أن يتعلم؟

### 15.2.1 Cross-Entropy: الخيار الافتراضي

في نمذجة اللغة، الهدف هو توقع الرمز التالي. دالة الخسارة القياسية هي **Cross-Entropy**:

$𝓛 = -1/N \Sigma_{i=1}^{N} \log P_{\theta}(y_{i} | x_{<i})$

حيث N عدد الرموز، و$y_{i}$ هو الرمز الصحيح في الموضع i.

### 15.2.2 كود: Cross-Entropy مع تجاهل الحشو

````python
import torch
import torch.nn.functional as F

def compute_loss(logits, targets, ignore_index=-100):
    """
    logits: (batch, seq_len, vocab_size)
    targets: (batch, seq_len)
    ignore_index: قيمة تُستبعد من حساب الخسارة (عادة -100 أو pad_id)
    """
    # نسطح الأبعاد
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = targets.view(-1)

    loss = F.cross_entropy(
        logits_flat,
        targets_flat,
        ignore_index=ignore_index,
        reduction="mean",
    )
    return loss
````

> **تحذير**: إذا لم تستخدم `ignore_index` مع الحشو، فسيتعلم النموذج توقع رموز الحشو. هذا خطأ شائع جدًا. تحقق دائمًا من أن `targets` يحتوي على `ignore_index` في مواقع الحشو.

### 15.2.3 Z-Loss (اختياري): تثبيت إضافي

في نماذج MoE والنماذج الكبيرة جدًا، تُستخدم أحيانًا **Z-Loss** لتثبيت `logsumexp` للـ logits:

$𝓛_{z} = \lambda ( \log Z )^{2}$

حيث $Z = \Sigma_{j} e^{z_{j}}$. الهدف: تقليل حجم الـ logits، وتقليل عدم الاستقرار.

````python
def compute_loss_with_z(logits, targets, z_coef=1e-4, ignore_index=-100):
    ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=ignore_index,
    )
    log_z = torch.logsumexp(logits, dim=-1)
    z_loss = (log_z ** 2).mean()
    return ce + z_coef * z_loss
````

> **متى تستخدمها؟** في النماذج الكبيرة (7B+) أو MoE، حيث logits قد تنفجر. في النماذج الصغيرة (<1B)، Cross-Entropy العادية كافية.

## 15.3 المُحسِّن (Optimizer): AdamW هو الافتراضي

### 15.3.1 لماذا AdamW وليس Adam؟

**Adam** التقليدي يضيف `weight_decay` إلى التدرج، فيتداخل مع تحديث الزخم. **AdamW** يفصل تسوس الوزن عن تحديث التدرج، وهو الأصح نظريًا. النتيجة: تحسن ملحوظ في النماذج الكبيرة.

````python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),      # 0.95 هو الافتراضي في LLaMA/GPT-3
    eps=1e-8,
    weight_decay=0.1,        # 0.1 شائع في المحوّلات
)
````

### 15.3.2 لماذا `betas=(0.9, 0.95)` وليس `(0.9, 0.999)`؟

في NLP، التدرجات صاخبة. `beta2` الأعلى (0.999) يجعل متوسط التدرجات التربيعية يتحرك ببطء، فيصبح التحديث أقل استجابة. `0.95` يستجيب أسرع للتغيرات، ويستقر بشكل أفضل في المحوّلات. هذا اختيار تجريبي من GPT-3 وLLaMA.

> **مقارنة**: - `(0.9, 0.999)`: الافتراضي في PyTorch، يعمل جيدًا في الرؤية. - `(0.9, 0.95)`: أفضل في NLP والنماذج اللغوية. - `(0.9, 0.98)`: بديل شائع في بعض النماذج.

### 15.3.3 مجموعات المعاملات: أوزان مختلفة

في النماذج الحديثة، غالبًا **لا تُطبَّق `weight_decay` على LayerNorm/Bias/Embedding**. هذا يتطلب مجموعات معاملات:

````python
def create_optimizer(model, lr=3e-4, weight_decay=0.1):
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # لا تطبق weight_decay على الأبعاد 1D (LayerNorm, bias)
        if param.ndim <= 1:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-8)

    return optimizer
````

> **نصيحة**: هذا التفصيل يبدو صغيرًا، لكنه يؤثر على الاستقرار. LLaMA وGPT-3 يستخدمان هذا الفصل.

## 15.4 جدولة معدل التعلم: Warmup + Cosine

### 15.4.1 لماذا Warmup؟

في بداية التدريب، الأوزان عشوائية، والتدرجات قد تكون كبيرة. إذا بدأت بمعدل تعلم مرتفع، فقد تنفجر. **Warmup** يبدأ بمعدل صغير، ويرفعه تدريجيًا. هذا يسمح للنموذج بـ“الاستقرار” قبل “الانطلاق”.

> **تشبيه**: تخيل أنك تدفع سيارة من السكون. لا تضغط البنزين بقوة فورًا، لأنك ستفقد السيطرة. اضغط برفق، وارفع الضغط تدريجيًا حتى تصل إلى السرعة القصوى. Warmup هو ذلك الضغط التدريجي.

### 15.4.2 لماذا Cosine Decay؟

بعد الوصول إلى الذروة، **Cosine Decay** ينزل بالمعدل بسلاسة حتى النهاية. هذا يسمح للنموذج بـ“الاستقرار” في منطقة أفضل (local minimum)، بدلًا من التذبذب حولها.

### 15.4.3 كود: الجدولة

````python
import math

def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float = 1e-5,
) -> float:
    """Warmup + Cosine Decay."""
    if step < warmup_steps:
        # خطي من 0 إلى max_lr
        return max_lr * step / max(1, warmup_steps)

    if step > max_steps:
        return min_lr

    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine
````

### 15.4.4 كود: تطبيق الجدولة في الحلقة

````python
def update_lr(optimizer, step, config):
    lr = get_lr(
        step,
        warmup_steps=config["warmup_steps"],
        max_steps=config["max_steps"],
        max_lr=config["max_lr"],
        min_lr=config["min_lr"],
    )
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr
````

> **تحذير**: إذا استخدمت `Gradient Accumulation`، فتأكد من أن `step` هو عدد **دورات التراكم**، وليس عدد الدفعات الصغيرة. وإلا، ستنتهي الجدولة قبل نهاية التدريب.

### 15.4.5 قيم مقترحة

| المعامل | القيمة (نموذج صغير <1B) | القيمة (نموذج كبير 7B+) |
| --- | --- | --- |
| `max_lr` | 3e-4 – 6e-4 | 1e-4 – 3e-4 |
| `min_lr` | `max_lr / 10` | `max_lr / 10` |
| `warmup_steps` | 100 – 500 | 2000 |
| `max_steps` | 5,000 – 50,000 | 100,000+ |

> **نصيحة**: إذا لم تكن متأكدًا، ابدأ بـ `max_lr=3e-4`، `warmup_steps=200`، `min_lr=1e-5`. هذه قيم آمنة.

## 15.5 Gradient Clipping: صمام الأمان

### 15.5.1 لماذا نحتاج قص التدرجات؟

حتى مع Warmup، قد تنفجر التدرجات أحيانًا (بيانات شاذة، دفعة صعبة، تهيئة سيئة). **قص التدرجات** يمنع الانفجار قبل أن يحدث:

g ← g · min(1, (maxₙorm)/(‖g‖))

النتيجة: معيار التدرج لا يتجاوز `max_norm` أبدًا.

### 15.5.2 كود: القص والمراقبة

````python
def clip_gradients(model, max_norm=1.0):
    """يقص التدرجات ويعيد المعيار الأصلي (للمراقبة)."""
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_norm,
        error_if_nonfinite=True,  # يرفع خطأ إذا كان هناك NaN/Inf
    )
    return total_norm
````

> **تحذير**: `error_if_nonfinite=True` سيرفع خطأ إذا كان أي تدرج `NaN` أو `inf`. هذا **جيد** لأنه يكشف المشكلة مبكرًا، بدلًا من أن تنتشر بصمت. في الإنتاج، قد ترغب في `False` لتجنب إيقاف التدريب، لكن في التطوير، `True` أفضل.

> **نصيحة**: راقب `total_norm` قبل القص، وليس بعده. القيمة بعد القص دائمًا ≤ `max_norm`، فلا تخبرك بشيء. القيمة قبل القص هي المؤشر الحقيقي.

## 15.6 Mixed Precision: السرعة دون خسارة

### 15.6.1 BF16 أم FP16؟

تذكر من الفصل الثالث: **BF16 هو الافتراضي** في النماذج الحديثة، لأنه لا يحتاج إلى `GradScaler`، وأكثر استقرارًا. FP16 يحتاج إلى `GradScaler`، وهو عرضة للتلاشي.

````python
use_bf16 = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
use_fp16 = not use_bf16 and torch.cuda.is_available()
````

### 15.6.2 كود: الحلقة مع Mixed Precision

````python
from torch.amp import autocast, GradScaler

def train_step(model, batch, optimizer, scaler, config, step):
    device = config["device"]
    input_ids = batch[0].to(device, non_blocking=True)
    targets = batch[1].to(device, non_blocking=True)

    # 1. صفّر التدرجات
    optimizer.zero_grad(set_to_none=True)

    # 2. Forward مع Mixed Precision
    dtype = torch.bfloat16 if config["use_bf16"] else torch.float16
    with autocast(device_type="cuda", dtype=dtype, enabled=config["use_amp"]):
        logits, loss = model(input_ids, targets)

    # 3. Backward مع Scaler (FP16 فقط)
    if config["use_fp16"]:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = clip_gradients(model, config["max_grad_norm"])
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = clip_gradients(model, config["max_grad_norm"])
        optimizer.step()

    return loss.item(), grad_norm.item()
````

> **خطأ شائع قاتل**: نسيان `scaler.unscale_(optimizer)` قبل `clip_gradients` مع FP16. بدونها، التدرجات لا تزال مضروبة في `scale`، والقص سيحدث عند قيمة خاطئة. **دائمًا** استدعِ `unscale_` قبل القص.

## 15.7 الحلقة الكاملة: من البداية إلى النهاية

### 15.7.1 الحلقة الرئيسية

````python
import os
from tqdm import tqdm

def train(model, train_loader, val_loader, config):
    device = config["device"]
    model = model.to(device)

    # المحسّن
    optimizer = create_optimizer(
        model,
        lr=config["max_lr"],
        weight_decay=config["weight_decay"],
    )

    # Scaler (FP16 فقط)
    scaler = GradScaler(enabled=config["use_fp16"])

    # إنشاء مجلد الحفظ
    os.makedirs(config["output_dir"], exist_ok=True)

    # استئناف إذا لزم
    start_step = 0
    start_epoch = 0
    if config.get("resume_from") and os.path.exists(config["resume_from"]):
        start_step, start_epoch = load_checkpoint(
            config["resume_from"], model, optimizer, scaler
        )
        print(f"Resumed from step {start_step}, epoch {start_epoch}")

    model.train()
    global_step = start_step
    best_val_loss = float("inf")

    for epoch in range(start_epoch, config["epochs"]):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for micro_step, batch in enumerate(pbar):
            # ضبط معدل التعلم
            lr = update_lr(optimizer, global_step, config)

            # خطوة تدريب
            loss, grad_norm = train_step(
                model, batch, optimizer, scaler, config, global_step
            )

            # هل حان وقت تحديث الأوزان؟
            if (micro_step + 1) % config["accum_steps"] == 0:
                global_step += 1

                # تسجيل
                if global_step % config["log_every"] == 0:
                    pbar.set_postfix({
                        "loss": f"{loss:.4f}",
                        "lr": f"{lr:.2e}",
                        "gnorm": f"{grad_norm:.2f}",
                        "step": global_step,
                    })

                # تقييم
                if global_step % config["eval_every"] == 0:
                    val_loss = evaluate(model, val_loader, config)
                    print(f"\nStep {global_step} | Val Loss: {val_loss:.4f} | PPL: {math.exp(val_loss):.2f}")
                    model.train()

                    # حفظ أفضل نموذج
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            os.path.join(config["output_dir"], "best.pt"),
                            model, optimizer, scaler, global_step, epoch, config,
                        )

                # حفظ دوري
                if global_step % config["save_every"] == 0:
                    save_checkpoint(
                        os.path.join(config["output_dir"], f"step_{global_step}.pt"),
                        model, optimizer, scaler, global_step, epoch, config,
                    )

                # إيقاف
                if global_step >= config["max_steps"]:
                    print(f"Reached max_steps ({config['max_steps']}). Stopping.")
                    break

        if global_step >= config["max_steps"]:
            break

    # حفظ نهائي
    save_checkpoint(
        os.path.join(config["output_dir"], "final.pt"),
        model, optimizer, scaler, global_step, config["epochs"], config,
    )
    print("Training complete.")
````

> **ملاحظة دقيقة**: لاحظ أن `global_step` يزداد **فقط** عند `(micro_step + 1) % accum_steps == 0`. هذا يعني أن `global_step` يمثل **عدد دورات التراكم**، وليس عدد الدفعات الصغيرة. هذا مهم لجدولة LR، والحفظ، والتقييم.

> **تحذير**: إذا انتهت الحقبة (epoch) قبل `accum_steps`، فإن التدرجات المتبقية تُهمل. هذا مقبول في معظم الحالات، لكن في البيانات الصغيرة جدًا، قد ترغب في تحديث الأوزان في نهاية الحقبة:

````python
# في نهاية الحقبة، إذا كانت هناك تدرجات متراكمة
if (micro_step + 1) % config["accum_steps"] != 0:
    if config["use_fp16"]:
        scaler.unscale_(optimizer)
        clip_gradients(model, config["max_grad_norm"])
        scaler.step(optimizer)
        scaler.update()
    else:
        clip_gradients(model, config["max_grad_norm"])
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
````

### 15.7.2 دالة التقييم

````python
@torch.no_grad()
def evaluate(model, dataloader, config):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        input_ids = batch[0].to(config["device"], non_blocking=True)
        targets = batch[1].to(config["device"], non_blocking=True)

        dtype = torch.bfloat16 if config["use_bf16"] else torch.float16
        with autocast(device_type="cuda", dtype=dtype, enabled=config["use_amp"]):
            logits, loss = model(input_ids, targets)

        # تراكم الخسارة
        n_tokens = (targets != -100).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss
````

> **نصيحة**: `model.eval()` و`torch.no_grad()` ضروريتان. الأولى توقف Dropout، والثانية توقف بناء الرسم البياني. بدون `model.eval()`، ستكون النتائج متقلبة. بدون `no_grad()`، ستنفد ذاكرتك.

## 15.8 الحفظ والاستئناف: تأمينك ضد الكوارث

### 15.8.1 ماذا يجب أن يُحفظ؟

**كل شيء**:

- أوزان النموذج.
- حالة المحسّن (زخم Adam).
- حالة `GradScaler` (إذا FP16).
- حالة `scheduler` (إذا استخدمت كائن scheduler).
- رقم الخطوة.
- رقم الحقبة.
- حالة RNG (لإعادة إنتاج Dropout).
- إعدادات التدريب.

### 15.8.2 كود الحفظ والاستئناف

````python
def save_checkpoint(path, model, optimizer, scaler, step, epoch, config):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "step": step,
        "epoch": epoch,
        "config": config,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    # حفظ آمن: احفظ إلى ملف مؤقت، ثم أعد التسمية
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    print(f"Saved checkpoint: {path}")

def load_checkpoint(path, model, optimizer=None, scaler=None):
    checkpoint = torch.load(path, map_location="cpu")

    model.load_state_dict(checkpoint["model"])
    if optimizer and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler and checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])

    if "rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["rng_state"])
    if checkpoint.get("cuda_rng_state") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    return checkpoint["step"], checkpoint["epoch"]
````

> **نصيحة**: الحفظ الآمن (tmp + replace) يمنع تلف الملف إذا انهار التدريب أثناء الحفظ. هذا تفصيل صغير، لكنه ينقذك من كابوس “لا يمكن استئناف التدريب”.

> **تحذير**: لا تحفظ فقط `model.state_dict()`. بدون حالة المحسّن، سيتصرف النموذج بشكل مختلف عند الاستئناف، وقد يرتفع `loss` فجأة. هذا ليس خطأً، بل لأن Adam يفقد زخمه.

## 15.9 المراقبة والتشخيص: كيف تعرف أن كل شيء على ما يرام؟

### 15.9.1 المؤشرات الحيوية

| المؤشر | القيمة المتوقعة | ماذا يعني الارتفاع/الانخفاض؟ |
| --- | --- | --- |
| **Loss** | ينخفض بثبات | إذا ارتفع فجأة: مشكلة في البيانات أو LR |
| **Grad Norm** | < 10 (عادة 0.5–2) | إذا انفجر: LR مرتفع، أو بيانات شاذة |
| **Learning Rate** | يتبع الجدولة | إذا كان ثابتًا: الجدولة لا تعمل |
| **Throughput** | ثابت | إذا انخفض: عنق زجاجة في DataLoader |
| **Val Loss** | ينخفض ثم يستقر | إذا ارتفع بينما التدريب ينخفض: Overfitting |

### 15.9.2 كود: تسجيل المؤشرات

````python
class MetricsLogger:
    def __init__(self, log_file="metrics.csv"):
        self.log_file = log_file
        self.history = []
        with open(log_file, "w") as f:
            f.write("step,epoch,train_loss,val_loss,lr,grad_norm,tokens_per_sec\n")

    def log(self, step, epoch, train_loss, val_loss, lr, grad_norm, tokens_per_sec):
        row = f"{step},{epoch},{train_loss},{val_loss},{lr},{grad_norm},{tokens_per_sec}\n"
        with open(self.log_file, "a") as f:
            f.write(row)
        self.history.append({
            "step": step, "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "lr": lr, "grad_norm": grad_norm,
            "tokens_per_sec": tokens_per_sec,
        })

    def plot(self):
        import matplotlib.pyplot as plt
        steps = [h["step"] for h in self.history]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].plot(steps, [h["train_loss"] for h in self.history], label="Train")
        axes[0, 0].plot(steps, [h["val_loss"] for h in self.history], label="Val")
        axes[0, 0].set_xlabel("Step"); axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend(); axes[0, 0].set_title("Loss Curves")

        axes[0, 1].plot(steps, [h["lr"] for h in self.history])
        axes[0, 1].set_xlabel("Step"); axes[0, 1].set_ylabel("LR")
        axes[0, 1].set_title("Learning Rate Schedule")

        axes[1, 0].plot(steps, [h["grad_norm"] for h in self.history])
        axes[1, 0].set_xlabel("Step"); axes[1, 0].set_ylabel("Grad Norm")
        axes[1, 0].set_title("Gradient Norm")
        axes[1, 0].axhline(y=10, color="r", linestyle="--", label="Threshold")
        axes[1, 0].legend()

        axes[1, 1].plot(steps, [h["tokens_per_sec"] for h in self.history])
        axes[1, 1].set_xlabel("Step"); axes[1, 1].set_ylabel("Tokens/sec")
        axes[1, 1].set_title("Throughput")

        plt.tight_layout()
        plt.savefig("training_metrics.png", dpi=150)
        print("Saved training_metrics.png")
````

> **نصيحة**: لا تكتف بالطباعة. احفظ في CSV، وارسم المنحنيات. “الرقم على الشاشة” يختفي، “المنحنى” يبقى. وسيساعدك لاحقًا عندما تسأل: “لماذا هذا النموذج أفضل؟”

## 15.10 التشخيص: عندما تسوء الأمور

### 15.10.1 `NaN` في الخسارة

**الأعراض**: خسارة تصبح `NaN` بعد بضع خطوات.

**الأسباب المحتملة**:

1. معدل تعلم مرتفع جدًا.
2. FP16 بدون `GradScaler` صحيح.
3. `log(0)` في Cross-Entropy (احتمال صفري لرمز صحيح).
4. تدرجات تنفجر بسبب بيانات شاذة.
5. `RMSNorm` في دقة منخفضة دون `.float()`.

**التشخيص**:

````python
# تحقق من المدخلات
assert not torch.isnan(input_ids).any()
assert not torch.isinf(input_ids).any()

# تحقق من الخسارة نفسها
if torch.isnan(loss):
    print("Loss is NaN!")
    print(f"Logits min/max: {logits.min().item()}, {logits.max().item()}")
    print(f"Targets range: {targets.min().item()}, {targets.max().item()}")
````

**الحل**: ابدأ بمعدل تعلم أقل (1e-5)، واستخدم BF16، وأضف `clip_grad_norm_`.

### 15.10.2 الخسارة لا تنخفض

**الأعراض**: الخسارة تبقى ثابتة عند ~`log(V)`.

**الأسباب المحتملة**:

1. نسيان `optimizer.zero_grad()` — لا، هذا سيجعلها تنفجر.
2. معدل تعلم صغير جدًا (1e-8).
3. `targets` غير مُزاحة (النموذج يتعلم نسخ المدخل).
4. `weight tying` خاطئ، أو `lm_head` غير متصل.
5. البيانات كلها نفس الشيء (لا تنوع).
6. `model.train()` ناقص، أو Dropout عالٍ جدًا.

**التشخيص**:

````python
# اختبر Overfit a single batch
single_batch = next(iter(train_loader))
for i in range(100):
    loss, _ = train_step(model, single_batch, optimizer, scaler, config, i)
    if i % 10 == 0:
        print(f"Step {i}: loss = {loss:.4f}")
# يجب أن تنخفض الخسارة إلى قريب من 0 خلال 100 خطوة
````

**الحل**: إذا لم تنخفض، فالمشكلة في الكود، وليس في البيانات.

### 15.10.3 الخسارة تنخفض ثم ترتفع

**الأعراض**: بعد فترة جيدة، الخسارة تبدأ في الارتفاع.

**الأسباب المحتملة**:

1. Overfitting (إذا ارتفعت `val_loss` بينما `train_loss` ينخفض).
2. معدل تعلم مرتفع جدًا في نهاية الجدولة.
3. مشكلة في البيانات (دفعة شاذة).
4. عدم استقرار رقمي.

**الحل**: راقب `val_loss` بشكل منفصل. إذا كان Overfitting، أضف تنظيمًا أو توقف مبكرًا. إذا كان عدم استقرار، خفّض `max_lr`.

### 15.10.4 Grad Norm ينفجر

**الأعراض**: `grad_norm` يقفز من 1 إلى 1000 فجأة.

**الأسباب**:

1. معدل تعلم مرتفع جدًا.
2. بيانات شاذة (نص طويل جدًا، رموز غريبة).
3. تهيئة سيئة.
4. FP16 دون Scaler صحيح.

**الحل**: `clip_grad_norm_`، وخفّض LR، وافحص البيانات.

## 15.11 مقارنة: إعدادات تدريب شائعة

| النموذج | الحجم | LR | Warmup | Betas | WD | Clip | الدقة |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **GPT-2 small** | 124M | 6e-4 | 2000 | (0.9, 0.95) | 0.1 | 1.0 | FP16 |
| **GPT-3** | 175B | 0.6e-4 | 375M tokens | (0.9, 0.95) | 0.1 | 1.0 | FP16 |
| **LLaMA 7B** | 7B | 3e-4 | 2000 | (0.9, 0.95) | 0.1 | 1.0 | BF16 |
| **MiniGPT (تعليمي)** | 40M | 3e-4 | 200 | (0.9, 0.95) | 0.1 | 1.0 | BF16 |

> **ملاحظة**: القيم تختلف حسب حجم الدفعة والبيانات. هذه نقطة بداية، وليست “القيمة الصحيحة”. جرّب، وقس، واضبط.

## 15.12 الأخطاء الشائعة: القائمة السوداء

### 1. `zero_grad` في المكان الخطأ

**العرض**: التدرجات تتراكم، أو تُمسح قبل أن تُستخدم.

**الحل**: `zero_grad` في **بداية** كل دورة تراكم، وليس في نهايتها.

### 2. نسيان قسمة الخسارة في التراكم

**العرض**: `grad_norm` ضخم، و`NaN`.

**الحل**: `loss = loss / accum_steps` قبل `backward()`.

### 3. `clip_grad_norm_` بعد `step`

**العرض**: لا فائدة، التدرجات تنفجر.

**الحل**: استدعها **بين** `backward` و`step`.

### 4. `scaler.unscale_` بعد `clip`

**العرض**: القص يحدث على تدرجات مضروبة في `scale`، فيكون خاطئًا.

**الحل**: `unscale_` **قبل** القص.

### 5. `model.eval()` ناقص

**العرض**: `val_loss` متقلب، أو أسوأ من المتوقع.

**الحل**: `model.eval()` قبل التقييم.

### 6. `torch.no_grad()` ناقص في التقييم

**العرض**: نفاد الذاكرة.

**الحل**: `@torch.no_grad()` أو `with torch.no_grad():`.

### 7. جدولة LR على “خطوات” خاطئة

**العرض**: LR يصل إلى الحد الأدنى قبل نهاية التدريب.

**الحل**: احسب `global_step` بناءً على دورات التراكم.

### 8. نسيان `set_to_none=True`

**العرض**: استهلاك ذاكرة إضافي (PyTorch يخصص أصفارًا).

**الحل**: `optimizer.zero_grad(set_to_none=True)`.

### 9. `error_if_nonfinite=False` في التطوير

**العرض**: `NaN` ينتشر بصمت لساعات.

**الحل**: `True` في التطوير، و`False` في الإنتاج (مع مراقبة).

### 10. حفظ Checkpoint دون حالة المحسّن

**العرض**: عند الاستئناف، `loss` يقفز.

**الحل**: احفظ `optimizer.state_dict()`، `scaler`، `rng_state`.

### 11. عدم استخدام `non_blocking=True`

**العرض**: نقل البيانات يبطئ GPU.

**الحل**: `.to(device, non_blocking=True)` مع `pin_memory=True` في DataLoader.

### 12. عدم قياس `tokens_per_sec`

**العرض**: لا تعرف إذا كان التدريب بطيئًا أم لا.

**الحل**: احسب `tokens_per_sec = batch_size * seq_len / time`، وراقبه.

## 15.13 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ Overfit a single batch**. إذا لم يستطع النموذج حفظ 8 عينات، فهناك خطأ.
2. **راقب `grad_norm`** قبل القص. الانفجار المفاجئ إشارة حمراء.
3. **استخدم `clip_grad_norm_`** دائمًا. `max_norm=1.0` آمن.
4. **اقسم الخسارة** في التراكم. لا تنسَ.
5. **اضبط `total_steps`** لجدولة LR بناءً على دورات التراكم.
6. **استخدم BF16** إن كان مدعومًا. FP16 فقط عند الضرورة.
7. **احفظ Checkpoint دوريًا** مع كل الحالة.
8. **احفظ الحفظ الآمن** (tmp + replace).
9. **راقب `val_loss` منفصلًا**. `train_loss` وحده لا يكفي.
10. **ولّد عينات** بعد كل فترة تقييم. الأرقام لا تكفي.
11. **وثّق كل تجربة**: الإعدادات، البيانات، النتائج. “لماذا هذا النموذج أفضل؟” سؤال ستحتاج الإجابة عليه.
12. **استخدم `tqdm`** لمراقبة التقدم. سيساعدك على اكتشاف البطء مبكرًا.
13. **لا تستخدم `error_if_nonfinite=False` في التطوير**. دع الأخطاء تظهر.
14. **احسب `tokens_per_sec`** لتعرف كفاءة العتاد.
15. **لا تبدأ من الصفر** إذا كان لديك نموذج صغير يعمل. كبّر تدريجيًا.

## 15.14 تمرين شامل: تدريب MiniGPT

### السيناريو

لديك GPU واحدة (16–24GB). تريد تدريب MiniGPT (40M–124M) على بيانات عربية. تريد أن ترى الخسارة تنخفض، وأن تنتج عينات معقولة.

### المطلوب

1. **جهّز البيانات**: 50,000 مستند عربي، نظّفها، درّب tokenizer (32K)، أنشئ DataLoader.
2. **ابنِ MiniGPT** بحجم 40M (d_model=512, n_layers=8, n_heads=8).
3. **اختبر Overfit a single batch**: 8 عينات، 100 خطوة. هل تنخفض الخسارة إلى < 0.1؟
4. **أعد التهيئة**، وابدأ التدريب الكامل:

- `max_lr=3e-4`، `warmup_steps=200`، `max_steps=5000`، `accum_steps=4`.
- `eval_every=250`، `save_every=500`.

1. **راقب**: Loss، Val Loss، Grad Norm، LR، Tokens/sec.
2. **بعد 5000 خطوة**، احسب Perplexity على مجموعة التحقق.
3. **ولّد 5 عينات** من prompts مختلفة. هل هي معقولة؟
4. **جرّب** `max_lr=1e-3` و`1e-5`. ماذا يحدث؟ أيهما أفضل؟
5. **اكتب تقريرًا**: ما الإعدادات؟ ما PPL؟ ما المشاكل؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

أضف **Z-Loss** (بمعامل 1e-4). قارن `grad_norm` و`val_loss` مع/بدون. هل يتحسن الاستقرار؟

### تمرين بحثي

اقرأ ورقة **“Chinchilla Scaling Laws”**. احسب العدد الأمثل من الرموز لنموذجك (40M). هل دربت على العدد الكافي؟ إذا لا، فما التوصية؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **الحلقة بسيطة، لكن التفاصيل قاتلة**. الترتيب، القسمة، القص، كلها مهمة.
2. **Cross-Entropy مع `ignore_index`** هي الخسارة الافتراضية. لا تحسب الخسارة على الحشو.
3. **AdamW مع `betas=(0.9, 0.95)`** هو الافتراضي في NLP.
4. **Warmup + Cosine** هو جدول LR القياسي. لا تبدأ بمعدل مرتفع.
5. **`clip_grad_norm_` بين `backward` و`step`**. لا تأجيل.
6. **BF16 هو الافتراضي**. FP16 فقط عند الضرورة، مع `GradScaler` و`unscale_` قبل القص.
7. **Checkpoint كامل** (نموذج + محسّن + scaler + RNG) ضروري للاستئناف.
8. **راقب المؤشرات**: Loss، Val Loss، Grad Norm، LR، Tokens/sec.
9. **`NaN` ليس “حظًا سيئًا”**. له سبب. ابحث عنه.
10. **Overfit a single batch** يكشف الأخطاء قبل التدريب الطويل.
11. **الأخطاء الشائعة قاتلة**: نسيان `zero_grad`، قسمة الخسارة، `unscale_` بعد القص، جدولة على خطوات خاطئة.
12. **القياس هو الحكم**. لا تفترض. سجّل، ارسم، وحسّن.

## افتتاحية الفصل السادس عشر: “الضبط الدقيق (SFT) والضبط الفعّال (LoRA/QLoRA)”

في الفصل التالي، سنغادر مرحلة **Pre-training** (حيث يتعلم النموذج اللغة من الصفر)، وندخل مرحلة **SFT** (حيث يتعلم اتباع التعليمات). سنرى كيف نحول نموذجًا “يكمل النص” إلى نموذج “يجيب على الأسئلة”، وكيف نجعل هذا التدريب **فعّالًا من حيث المعاملات** باستخدام LoRA وQLoRA، دون تدريب النموذج كاملًا.

> **سؤال يفتح الشهية**: هل تعلم أن تدريب LoRA يمكن أن يضبط نموذجًا بحجم 7B باستخدام **1% فقط** من المعاملات، وذاكرة **أقل من 10 غيغابايت**، وجودة تقارب الضبط الكامل؟ كيف يعمل؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![حلقة التدريب: تجميع تدرّجات + تقصير + استئناف](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f16_trainloop.png)
*شكل 15.1: حلقة التدريب: تجميع تدرّجات + تقصير + استئناف*
