# <span class="chapter-number">24 / 69</span> الفصل 24: حلقة Pretraining عمليًا — إدارة نقاط الحفظ، تشخيص Loss Spikes، وGradient Checkpointing {#chapter-24 .chapter-title}

![خريطة الفصل 24: الفصل 24: حلقة Pretraining عمليًا — إدارة نقاط الحفظ، تشخيص Loss Spikes، وGradient Checkpointing](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-24.svg){.mind-map}

![مخطط مفاهيم الفصل 24: الفصل 24: حلقة Pretraining عمليًا — إدارة نقاط الحفظ، تشخيص Loss Spikes، وGradient Checkpointing](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-24.svg){.concept-diagram}

---

## 1. 🟢 لماذا يهمّك هذا؟

تخيّل المشهد التالي: لقد صممت بنية التوازي الموزّع بإتقان في الفصل الثالث والعشرين — 3D Parallelism محسوبة بعناية، FSDP مُهيّأ بشكل صحيح، وMFU يسجّل 42% وهو رقم ممتاز. أطلقت التدريب على 512 جهاز GPU، وستستمر هذه العملية — إذا سارت الأمور على ما يرام — لمدة 30 يومًا متواصلة. بعد 11 يومًا من التقدّم المستقر، حيث انخفضت دالة الخسارة بسلاسة من 11.2 إلى 2.8، تستيقظ صباحًا لتجد في سجلات المراقبة (Logs) ما يلي:

```
Step 145,230 | Loss: 2.81
Step 145,231 | Loss: 2.79
Step 145,232 | Loss: 847.3    ← ماذا حدث هنا؟!
Step 145,233 | Loss: NaN
Step 145,234 | Loss: NaN
Step 145,235 | Loss: NaN
```

النموذج بأكمله "انفجر". أحد عشر يومًا من حوسبة بقيمة مئات الآلاف من الدولارات، وفجأة تحوّلت كل الأوزان إلى قيم غير محدودة (NaN) لا يمكن التعافي منها. السؤال الذي يطارد كل مهندس تدريب نماذج ضخمة في هذه اللحظة بالضبط هو: **هل فقدنا كل التقدّم؟ أم أن هناك طريقة للعودة إلى نقطة سابقة سليمة ومتابعة العمل من هناك؟**

هذا بالضبط هو جوهر هذا الفصل. فبناء البنية التحتية للتوازي (الفصل 23) هو الشرط الضروري لكن غير الكافي لنجاح التدريب. ما ينقصنا الآن هو **الانضباط التشغيلي (Operational Discipline)**: نظام Checkpointing موثوق يحفظ حالة التدريب الكاملة بشكل دوري ليُمكّن الاستعادة الفورية، نظام مراقبة يرصد العلامات التحذيرية *قبل* وقوع الكارثة، فهم عميق لأسباب Loss Spikes الشائعة وكيفية الوقاية منها، وأخيرًا تقنية Gradient Checkpointing التي تسمح لنا أصلاً بتشغيل دفعات أكبر وسياقات أطول ضمن قيود الذاكرة المتاحة.

بدون هذه الممارسات، فإن كل الهندسة المعمارية الرائعة التي بنيناها في الفصول السابقة تبقى عرضة للانهيار الكامل من مجرد نتوء إحصائي عابر أو خلل عتادي في جهاز واحد من بين آلاف الأجهزة. هذا الفصل هو خط الدفاع العملي الذي يحوّل التدريب من مغامرة محفوفة بالمخاطر إلى عملية هندسية يمكن التنبؤ بها والتحكم فيها.

---


---

## 3. 🟡 الشرح المتدرّج

### 3.1 Checkpointing: أكثر من مجرد `torch.save(model.state_dict())`

في تدريب نموذج صغير على جهاز واحد، حفظ نقطة تفتيش هو عملية بسيطة: `torch.save(model.state_dict(), "ckpt.pt")`. لكن في بيئة تدريب موزّعة بـFSDP على مئات الأجهزة، يتحول هذا الأمر إلى مشكلة هندسية متعددة الأبعاد. دعنا نطرح الأسئلة الصحيحة واحدًا تلو الآخر.

**السؤال الأول: ماذا بالضبط يجب أن نحفظ؟** الإجابة الحدسية "أوزان النموذج" غير كافية إطلاقًا. إذا توقف التدريب واستُؤنف لاحقًا، نحتاج لاستعادة **الحالة الكاملة** التي تجعل الاستئناف مطابقًا تمامًا (أو قريبًا جدًا) لما كان سيحدث لو لم ينقطع التدريب أصلاً:

| المكوّن | لماذا هو ضروري؟ |
|---|---|
| أوزان النموذج (Model State Dict) | البديهي — بدونها لا يوجد نموذج |
| حالة المُحسِّن (Optimizer State Dict) | Adam يحتفظ بـMomentum وVariance لكل معامل — فقدانها يعني "صدمة" مفاجئة في ديناميكية التحسين عند الاستئناف |
| حالة جدولة معدل التعلّم (LR Scheduler State) | بدونها، قد يُعاد ضبط Warmup من الصفر خطأً، مما يُفسد استقرار التدريب |
| رقم الخطوة الحالية (Global Step) | ضروري لمعرفة أين نتوقف بالضبط في جدول البيانات ومعدل التعلّم |
| حالة مولّد الأرقام العشوائية (RNG State) | لضمان قابلية إعادة الإنتاج الدقيقة (Dropout، ترتيب البيانات، إلخ) |
| مؤشر موضع القراءة في مجموعة البيانات (Data Loader State) | لتجنّب إعادة معالجة نفس البيانات أو تخطي بيانات أخرى عن طريق الخطأ |

**السؤال الثاني: كيف نحفظ حالة مُقسَّمة (Sharded) عبر مئات الأجهزة بكفاءة؟** هنا بالضبط يظهر التحدي الحقيقي. مع FSDP، كل جهاز لا يملك سوى شريحة (Shard) من الأوزان الكاملة. إذا حاول كل جهاز حفظ ملف `.pt` منفصل بشريحته، نحصل على مئات الملفات الصغيرة التي يصعب التعامل معها عند استئناف التدريب بعدد أجهزة مختلف (مثلاً: التدريب توقف على 512 جهاز، لكن نريد استئنافه على 256 جهاز فقط بسبب صيانة طارئة). الحل الحديث هو **Distributed Checkpointing** المدمج في PyTorch (`torch.distributed.checkpoint`)، الذي يحفظ الـShards بتنسيق موحّد (عادة مبني على مفهوم "Sharded Tensor") يسمح بإعادة التوزيع (Resharding) التلقائي عند الاستعادة بعدد أجهزة مختلف تمامًا عن وقت الحفظ.

```python
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_cp
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    set_state_dict,
    StateDictOptions,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


class TrainingState:
    """حاوية موحّدة لكل ما يُشكّل "حالة التدريب الكاملة" القابلة للاستئناف.
    تجميع هذه الحقول في مكان واحد يمنع نسيان أي مكوّن ضروري عند الحفظ."""

    def __init__(
        self,
        model: FSDP,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        global_step: int = 0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.global_step = global_step

    def to_dict(self) -> dict:
        # get_state_dict الحديثة في PyTorch 2.x تتعامل تلقائيًا مع تعقيدات
        # FSDP Sharding دون الحاجة لكتابة منطق تجميع يدوي معقّد
        model_sd, optim_sd = get_state_dict(
            self.model,
            self.optimizer,
            options=StateDictOptions(full_state_dict=False, cpu_offload=True),
        )
        return {
            "model": model_sd,
            "optimizer": optim_sd,
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "rng_state_cuda": torch.cuda.get_rng_state_all(),
            "rng_state_cpu": torch.get_rng_state(),
        }

    def load_from_dict(self, state: dict) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state["model"],
            optim_state_dict=state["optimizer"],
        )
        self.scheduler.load_state_dict(state["scheduler"])
        self.global_step = state["global_step"]
        torch.cuda.set_rng_state_all(state["rng_state_cuda"])
        torch.set_rng_state(state["rng_state_cpu"])


def save_checkpoint(training_state: TrainingState, checkpoint_dir: Path) -> None:
    """حفظ موزّع: كل جهاز يحفظ شريحته فقط، بالتوازي، إلى مجلد مشترك
    (عادة على نظام ملفات موزّع مثل Lustre أو S3-compatible storage)."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_dict = training_state.to_dict()

    dist_cp.save(
        state_dict=state_dict,
        storage_writer=dist_cp.FileSystemWriter(str(checkpoint_dir)),
    )

    if dist.get_rank() == 0:
        print(f"✅ تم حفظ نقطة تفتيش عند الخطوة {training_state.global_step} في {checkpoint_dir}")


def load_checkpoint(training_state: TrainingState, checkpoint_dir: Path) -> int:
    """استعادة موزّعة: يمكن أن تتم بعدد أجهزة مختلف تمامًا عن وقت الحفظ
    بفضل آلية Resharding التلقائية في torch.distributed.checkpoint."""
    state_dict = training_state.to_dict()  # هيكل فارغ تُملأ قيمه من الملفات

    dist_cp.load(
        state_dict=state_dict,
        storage_reader=dist_cp.FileSystemReader(str(checkpoint_dir)),
    )
    training_state.load_from_dict(state_dict)

    if dist.get_rank() == 0:
        print(f"✅ تم استئناف التدريب من الخطوة {training_state.global_step}")
    return training_state.global_step
```

**السؤال الثالث: بأي تردد نحفظ؟** هذا قرار موازنة واضح: الحفظ المتكرر جدًا (كل 10 خطوات مثلاً) يُهدر وقتًا حسابيًا ثمينًا في عمليات I/O بطيئة، بينما الحفظ النادر جدًا (كل 10,000 خطوة) يعني خسارة ساعات أو أيام من العمل عند حدوث عطل. القاعدة العملية الشائعة في الصناعة: احفظ بتردد يجعل **الوقت المتوقع ضائعًا عند الفشل ≈ تكلفة عملية حفظ واحدة × عدد مرات الحفظ الإضافية**. عمليًا، فرق مثل Meta وEleutherAI تحفظ عادة كل 30-60 دقيقة من وقت التدريب الفعلي، وهو ما يترجم إلى آلاف الخطوات حسب سرعة النموذج.

> 💡 **نصيحة استراتيجية: Checkpoint Rotation.** لا تحتفظ بكل نقاط التفتيش إلى الأبد — فهذا سيستنزف مساحة التخزين بسرعة (نموذج 70B بصيغة FP32 الكاملة للاستئناف قد يتجاوز 1 تيرابايت لكل نقطة حفظ واحدة!). الممارسة القياسية: احتفظ بآخر K نسخة فقط (عادة K=3-5) بشكل دوار (Rotation)، بالإضافة إلى نسخة "الأفضل حتى الآن" (Best Checkpoint حسب قيمة Validation Loss) محفوظة بشكل منفصل ودائم، ونسخ "معالم" (Milestone Checkpoints) كل عدد كبير من الخطوات (كل 10% من إجمالي خطوات التدريب مثلاً) لأغراض البحث والتحليل اللاحق.

### 3.2 Loss Spikes: تشريح الكارثة

الآن نصل إلى السؤال الأكثر إثارة للقلق: لماذا تنفجر دالة الخسارة فجأة بعد تدريب مستقر لأيام؟ الفهم العميق لهذه الظاهرة يتطلب أن نفكك الأسباب الجذرية واحدًا تلو الآخر.

**السبب الأول: بيانات شاذة (Data Outliers).** تذكّر الفصل العشرين: حتى بعد خطوط أنابيب التصفية الصارمة، قد تتسرب وثائق شاذة بشكل نادر — مثل جدول أرقام مُكرَّر آلاف المرات، أو نص مُشفّر بطريقة غريبة، أو تسلسل رموز غير طبيعي إحصائيًا. عندما يرى النموذج مثل هذه العيّنة، قد ينتج تدرّجًا (Gradient) ضخمًا بشكل غير متناسب، يدفع الأوزان بعيدًا جدًا عن منطقة الاستقرار في خطوة واحدة.

**السبب الثاني: عدم استقرار الدقة العددية (Numerical Precision Instability).** هذا سبب تقني بحت، لكنه الأكثر شيوعًا عمليًا. عند استخدام FP16 (النطاق الديناميكي محدود جدًا: من حوالي $6\times 10^{-5}$ إلى 65504 فقط)، يمكن لقيمة تفعيل واحدة أن "تفيض" (Overflow) إلى ما لا نهاية (Inf) ببساطة لأنها تجاوزت الحد الأقصى القابل للتمثيل. بمجرد ظهور Inf واحدة، فإنها تنتشر كالعدوى عبر كل عملية ضرب أو جمع لاحقة، وتتحول سريعًا إلى NaN. هذا بالضبط هو السبب الذي يجعل **BF16** (الذي يملك نفس المدى الديناميكي لـFP32 رغم دقة أقل) الخيار المهيمن اليوم في تدريب LLMs الكبيرة، رغم أن FP16 يملك دقة أعلى نظريًا ضمن نطاقه المحدود.

**السبب الثالث: معدل تعلّم مرتفع جدًا نسبيًا لمرحلة معينة من التدريب.** في بداية التدريب (أثناء Warmup)، تكون الأوزان عشوائية والتدرّجات كبيرة نسبيًا بطبيعتها — معدل تعلّم مرتفع هنا قد يكون غير مستقر. لكن المفاجئ أن Loss Spikes تحدث أيضًا في منتصف التدريب أو حتى قريبًا من نهايته، عندما تكون الأوزان قد "استقرّت" نسبيًا في منطقة حساسة من فضاء الخسارة (Loss Landscape) — خطوة واحدة كبيرة جدًا هنا قد تدفع النموذج خارج "الوادي" المستقر الذي وجده.

**آلية الوقاية الأولى: Gradient Clipping.** الفكرة بسيطة وفعّالة: بعد حساب كل التدرّجات، نحسب معيارها الإجمالي (Global Norm) عبر كل معاملات النموذج:


> **$\parallel g\parallel_{2} = \sqrt{\sum_{i}g_{i}^{2}}$**


إذا تجاوز هذا المعيار عتبة معينة (عادة 1.0 في تدريب LLMs)، نُعيد قياس (Rescale) كل التدرّجات بحيث يصبح معيارها الإجمالي مساويًا تمامًا للعتبة:


> **g⁽′⁾ = g × min(1, (threshold) / (‖g‖₂))**


هذا يمنع أي خطوة تحديث واحدة من أن تكون "عملاقة" بشكل غير متناسب، بغض النظر عن حجم التدرّج الخام الذي أنتجته عيّنة شاذة معينة.

**آلية الوقاية الثانية: Learning Rate Warmup.** بدلاً من البدء بمعدل التعلّم الأقصى مباشرة، نزيده تدريجيًا (خطيًا عادة) من صفر إلى القيمة المستهدفة عبر الآلاف الأولى من الخطوات. هذا يعطي النموذج فرصة "للاستقرار" في منطقة معقولة من فضاء الأوزان قبل تطبيق خطوات تحديث كبيرة.

```python
from __future__ import annotations

import math

import torch
import torch.nn as nn


def clip_gradients_and_report(
    model: nn.Module, max_norm: float = 1.0
) -> float:
    """تقليم التدرّجات وإرجاع المعيار الفعلي قبل التقليم — هذا الرقم
    هو أحد أهم المقاييس للمراقبة، لأن قفزاته المفاجئة تُنذر بالخطر مبكرًا."""
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=max_norm
    )
    return total_norm.item()


class WarmupCosineScheduler(torch.optim.lr_scheduler.LambdaLR):
    """جدولة شائعة جدًا في تدريب LLMs: Warmup خطي ثم تناقص جيبي-تجيبي (Cosine Decay).
    هذا هو النمط المستخدم فعليًا في GPT-3، LLaMA، وأغلب النماذج الحديثة."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.1,
    ) -> None:
        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                # نمو خطي من قيمة قريبة من الصفر حتى 1.0
                return current_step / max(1, warmup_steps)

            # بعد الـWarmup: تناقص جيبي-تجيبي نحو min_lr_ratio
            progress = (current_step - warmup_steps) / max(
                1, total_steps - warmup_steps
            )
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        super().__init__(optimizer, lr_lambda=lr_lambda)
```

**بروتوكول الاستجابة عند حدوث Spike فعلي:** رغم كل آليات الوقاية، قد تحدث Spikes في بعض الأحيان خصوصًا على نطاق التريليونات من الرموز التدريبية. استراتيجية "Checkpoint Rollback" الشائعة (استُخدمت موثّقة في تدريب نماذج مثل PaLM وGLM-130B) تعمل كالتالي: عند رصد قفزة غير طبيعية في الخسارة (مثلاً تتجاوز 3 أضعاف المتوسط المتحرك الأخير)، يُوقَف التدريب تلقائيًا، تُستعاد آخر نقطة تفتيش سليمة قبل الـSpike، **ويُعاد التدريب من تلك النقطة لكن مع تخطي (Skip) الدفعة أو مجموعة الدفعات التي سبّبت المشكلة مباشرة** (أو إعادة خلط ترتيب البيانات في تلك المنطقة بالذات).

```python
from __future__ import annotations

from collections import deque


class LossSpikeDetector:
    """كاشف قفزات الخسارة المفاجئة بناءً على متوسط متحرك وانحراف معياري،
    مع آلية لإصدار إشارة "توقف واستعادة" عند الحاجة."""

    def __init__(self, window_size: int = 100, spike_threshold_std: float = 6.0) -> None:
        self.window: deque[float] = deque(maxlen=window_size)
        self.spike_threshold_std = spike_threshold_std

    def update_and_check(self, current_loss: float) -> bool:
        """يرجع True إذا كانت الخسارة الحالية "قفزة شاذة" تستدعي تدخلاً."""
        if len(self.window) < 20:  # لا نحكم إلا بعد تجميع عيّنات كافية
            self.window.append(current_loss)
            return False

        mean_loss = sum(self.window) / len(self.window)
        variance = sum((x - mean_loss) ** 2 for x in self.window) / len(self.window)
        std_loss = variance ** 0.5

        is_spike = (
            current_loss > mean_loss + self.spike_threshold_std * std_loss
            or current_loss != current_loss  # فحص NaN (NaN != NaN دائمًا True)
        )

        if not is_spike:
            self.window.append(current_loss)  # لا نُلوّث النافذة بقيم شاذة

        return is_spike
```

### 3.3 المراقبة الاستباقية: رؤية ما لا تراه العين المجرّدة

مراقبة `Loss` وحدها غير كافية للتنبؤ بالمشاكل قبل حدوثها — فعندما ترى القفزة في الـLoss، تكون الكارثة قد وقعت بالفعل. المقاييس الأكثر فائدة للكشف المبكر (Early Warning) هي:

- **Gradient Norm عبر الزمن:** ارتفاع تدريجي في معيار التدرّجات عبر عدة مئات من الخطوات، حتى لو لم تنفجر الخسارة بعد، هو مؤشر تحذيري مبكر قوي جدًا على عدم استقرار وشيك.
- **Activation Norms (معايير التفعيلات) لكل طبقة:** إذا بدأت تفعيلات طبقة معينة في النمو بشكل أُسّي عبر خطوات التدريب، فهذا يُشير عادة لمشكلة في تلك الطبقة بالذات (غالبًا مرتبطة بعدم استقرار Normalization).
- **نسبة المعاملات "الميتة" (Dead Neurons):** في طبقات مثل ReLU، نسبة عالية من التفعيلات الصفرية باستمرار تعني أن جزءًا من سعة النموذج (Capacity) أصبح غير فعّال.
- **MFU (Model FLOPs Utilization):** انخفاض مفاجئ في MFU دون تغيير في الإعداد يُشير غالبًا لمشكلة عتادية (جهاز بطيء، مشكلة شبكة) تستحق التحقيق فورًا قبل أن تتحول لمشكلة تدريب حقيقية.

```python
from __future__ import annotations

import torch
import torch.nn as nn


class TrainingMonitor:
    """جامع مقاييس مبسّط يمكن ربطه بـ Weights & Biases أو TensorBoard
    في بيئة إنتاجية حقيقية. هنا نُبقيه مستقلاً لتوضيح المنطق الأساسي."""

    def __init__(self) -> None:
        self.history: dict[str, list[float]] = {
            "loss": [],
            "grad_norm": [],
            "learning_rate": [],
        }

    def log_step(
        self,
        loss: float,
        grad_norm: float,
        learning_rate: float,
        model: nn.Module | None = None,
    ) -> dict[str, float]:
        self.history["loss"].append(loss)
        self.history["grad_norm"].append(grad_norm)
        self.history["learning_rate"].append(learning_rate)

        metrics = {
            "loss": loss,
            "grad_norm": grad_norm,
            "learning_rate": learning_rate,
        }

        # مقاييس اختيارية أعمق: معايير التفعيلات لكل طبقة (مكلفة حسابيًا
        # نسبيًا، لذا تُحسب أحيانًا فقط كل N خطوة وليس كل خطوة)
        if model is not None:
            param_norms = {
                f"param_norm/{name}": param.detach().norm().item()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
            # في بيئة حقيقية: نُرسل هذا لنظام مراقبة بدل طباعته فقط
            metrics.update(
                {k: v for k, v in list(param_norms.items())[:3]}  # عيّنة توضيحية فقط
            )

        return metrics
```

### 3.4 Gradient (Activation) Checkpointing: شراء الذاكرة بثمن الحساب

نعود الآن لمفهوم ذكرناه في الفصل السابق دون تفصيل كافٍ: **Activation Checkpointing** (يُسمى أحيانًا خطأً "Gradient Checkpointing"، رغم أن التدرّجات ليست ما يُعاد حسابه، بل التفعيلات).

**المشكلة التي يحلها:** في Backpropagation العادي، يحتاج PyTorch لتخزين *كل* التفعيلات الوسيطة من التمريرة الأمامية (Forward) في الذاكرة، لأنها ضرورية لحساب التدرّجات في التمريرة الخلفية (Backward) عبر قاعدة السلسلة (Chain Rule). لنموذج عميق بعشرات الطبقات، هذا يعني تخزين عشرات التنسورات الضخمة في وقت واحد — وغالبًا ما تكون التفعيلات هي **المستهلك الأكبر للذاكرة** بعد حجم الدفعة وطول السياق، أكبر حتى من الأوزان نفسها في بعض الحالات.

**الحل الذكي:** بدلاً من تخزين كل التفعيلات، نُخزّن فقط تفعيلات "نقاط تفتيش" متباعدة (مثلاً عند حدود كل كتلة Transformer)، **ونتخلص من التفعيلات الداخلية بينها**. عند الحاجة لحساب Backward عبر تلك المنطقة المحذوفة، **نُعيد حساب التمريرة الأمامية لتلك المنطقة فقط من جديد**، بدءًا من آخر نقطة تفتيش محفوظة، للحصول على التفعيلات اللازمة مؤقتًا، ثم نحسب Backward، ثم نتخلص منها مجددًا.

المقايضة الرياضية هنا واضحة: إذا كان لدينا L طبقة، والـCheckpointing يُطبَّق عند كل طبقة واحدة (Full Checkpointing)، فإن الذاكرة المطلوبة للتفعيلات تنخفض من O(L) إلى $O(\sqrt{L})$ تقريبًا (بالاختيار الأمثل لمواضع نقاط التفتيش)، لكن الحساب الإجمالي يزيد بحوالي 30-40% بسبب إعادة حساب التمريرات الأمامية الجزئية.

```python
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class CheckpointedTransformerBlock(nn.Module):
    """كتلة Transformer تستخدم Activation Checkpointing: التفعيلات الداخلية
    للكتلة لا تُخزَّن، بل تُعاد حسابها عند الحاجة أثناء Backward."""

    def __init__(self, d_model: int, n_heads: int, use_checkpoint: bool = True) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.use_checkpoint = use_checkpoint

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """المنطق الفعلي للكتلة، مفصول في دالة مستقلة ليسهل تمريره
        إلى torch.utils.checkpoint.checkpoint."""
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            # use_reentrant=False هو الخيار الموصى به حديثًا في PyTorch
            # (أكثر توافقًا مع الميزات الحديثة مثل torch.compile وDDP/FSDP)
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class SelectiveCheckpointing:
    """استراتيجية حديثة أكثر دقة: بدلاً من تطبيق Checkpointing على كل
    الكتل بشكل متساوٍ، نُطبّقه فقط على العمليات "الرخيصة لإعادة الحساب
    لكن المكلفة في الذاكرة" (مثل الـMatmul)، ونتجنّبه على العمليات
    "المكلفة لإعادة حسابها" (مثل Attention نفسها في بعض التطبيقات).
    هذا هو النمط المستخدم في torch.compile + torch.utils.checkpoint الحديثة
    عبر context managers متخصصة مثل create_selective_checkpoint_contexts."""

    @staticmethod
    def estimate_memory_savings(
        num_layers: int, seq_len: int, d_model: int, batch_size: int, bytes_per_elem: int = 2
    ) -> dict[str, float]:
        """تقدير تقريبي لتوفير الذاكرة الناتج عن Full Checkpointing."""
        activation_size_per_layer = seq_len * d_model * batch_size * bytes_per_elem

        without_checkpointing = num_layers * activation_size_per_layer
        # تقريب شائع: فقط sqrt(L) من نقاط التفتيش تُحفَظ فعليًا
        with_checkpointing = (num_layers ** 0.5) * activation_size_per_layer

        return {
            "بدون_checkpointing_GB": without_checkpointing / 1e9,
            "مع_checkpointing_GB": with_checkpointing / 1e9,
            "نسبة_التوفير": 1 - (with_checkpointing / without_checkpointing),
        }


if __name__ == "__main__":
    savings = SelectiveCheckpointing.estimate_memory_savings(
        num_layers=80, seq_len=4096, d_model=8192, batch_size=4
    )
    for key, value in savings.items():
        print(f"{key}: {value:.2f}")
```

> 💡 **نصيحة:** `use_reentrant=False` في `torch.utils.checkpoint.checkpoint` أصبح الخيار الافتراضي الموصى به في إصدارات PyTorch الحديثة (2.x فما فوق)، لأنه يتعامل بشكل أفضل مع حالات حافة مثل الدوال التي تستخدم `**kwargs`، ويتكامل بسلاسة أكبر مع `torch.compile` وFSDP. تجنّب `use_reentrant=True` إلا إذا كان لديك سبب تاريخي محدد (توافق مع كود قديم) يتطلبه.

### 3.5 تجميع كل شيء: حلقة تدريب إنتاجية متكاملة

الآن لنجمع كل العناصر التي ناقشناها في حلقة تدريب واحدة متماسكة تُحاكي ما يحدث فعليًا في تدريب نموذج إنتاجي حقيقي.

```python
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def production_pretraining_loop(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    train_loader: DataLoader,
    total_steps: int,
    checkpoint_dir: Path,
    checkpoint_every: int = 500,
    grad_clip_norm: float = 1.0,
    rank: int = 0,
) -> None:
    """حلقة تدريب تجمع: Checkpointing دوري + كشف Loss Spikes + Gradient
    Clipping + مراقبة شاملة — هيكل مطابق لما يُستخدم فعليًا في تدريب LLMs
    على نطاق واسع، مع تبسيط بعض التفاصيل الموزّعة لأغراض التوضيح."""

    monitor = TrainingMonitor()
    spike_detector = LossSpikeDetector(window_size=100, spike_threshold_std=6.0)
    global_step = 0

    # محاولة استئناف تلقائي إن وُجدت نقطة تفتيش سابقة
    latest_ckpt = checkpoint_dir / "latest"
    if latest_ckpt.exists():
        training_state = TrainingState(model, optimizer, scheduler, global_step)
        global_step = load_checkpoint(training_state, latest_ckpt)

    data_iterator = iter(train_loader)

    while global_step < total_steps:
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(train_loader)
            batch = next(data_iterator)

        input_ids, labels = batch
        input_ids, labels = input_ids.cuda(), labels.cuda()

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1)
        )
        loss.backward()

        # تقليم التدرّجات قبل الخطوة — خط الدفاع الأول ضد الانفجار
        grad_norm = clip_gradients_and_report(model, max_norm=grad_clip_norm)

        current_loss = loss.item()

        # كشف القفزات — خط الدفاع الثاني: التدخل عند الحاجة
        if spike_detector.update_and_check(current_loss):
            if rank == 0:
                print(
                    f"⚠️ تم رصد Loss Spike عند الخطوة {global_step}: "
                    f"loss={current_loss:.4f}. إيقاف الخطوة واستعادة آخر نقطة سليمة."
                )
            # تخطّي هذه الخطوة كليًا (لا نطبّق optimizer.step() على تدرّج مسمم)
            # في نظام إنتاجي حقيقي: نستعيد هنا آخر checkpoint ونتخطى هذه الدفعة بعينها
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.step()
        scheduler.step()
        global_step += 1

        if rank == 0 and global_step % 10 == 0:
            metrics = monitor.log_step(
                loss=current_loss,
                grad_norm=grad_norm,
                learning_rate=scheduler.get_last_lr()[0],
            )
            print(
                f"Step {global_step}/{total_steps} | "
                f"Loss: {metrics['loss']:.4f} | "
                f"GradNorm: {metrics['grad_norm']:.4f} | "
                f"LR: {metrics['learning_rate']:.2e}"
            )

        if global_step % checkpoint_every == 0:
            training_state = TrainingState(model, optimizer, scheduler, global_step)
            step_ckpt_dir = checkpoint_dir / f"step_{global_step}"
            save_checkpoint(training_state, step_ckpt_dir)
            # تحديث "آخر نقطة" دون الحاجة لإعادة الحفظ الكامل (رابط رمزي مثلاً)
            # في نظام ملفات حقيقي: يُفضَّل استخدام symlink أو نسخ خفيف الوزن
```

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنُحاكِ سيناريو واقعيًا كاملاً بالأرقام: نموذج بتردد حفظ كل 500 خطوة، ونفترض أن متوسط وقت كل خطوة هو 4 ثوانٍ (نموذج متوسط الحجم على عدد معقول من الأجهزة).

**الخطوة 1 — حساب تكلفة الحفظ الدوري:** إذا كانت عملية حفظ نقطة تفتيش واحدة تستغرق 45 ثانية (بما في ذلك تجميد التدريب، كتابة البيانات، والتأكد من اكتمالها)، وتحدث كل 500 خطوة ($= 500\times 4 = 2000$ ثانية من التدريب الفعلي)، فإن النسبة المئوية للوقت "الضائع" في الحفظ هي:


> **$(45) / (2000 + 45)\approx 2.2\%$**


هذا هامش مقبول جدًا — عادة نستهدف أن تكون تكلفة الحفظ أقل من 5% من إجمالي وقت التدريب.

**الخطوة 2 — محاكاة سيناريو الكارثة:** افترض أن Loss Spike حدث عند الخطوة 145,232 (كما في المثال الافتتاحي). بفضل نظام Checkpointing بتردد كل 500 خطوة، فإن آخر نقطة تفتيش سليمة محفوظة كانت عند الخطوة 145,000. الخسارة الفعلية من هذه الكارثة هي فقط 232 خطوة من التدريب ($= 232\times 4$ ثانية $\approx 15$ دقيقة)، **وليس** 11 يومًا كاملة كما كان يُخشى في البداية! هذا بالضبط هو الفرق العملي الهائل الذي يصنعه نظام Checkpointing منضبط.

**الخطوة 3 — حساب توفير الذاكرة من Activation Checkpointing لحالة واقعية:** لنموذج بـ80 طبقة (حجم 70B تقريبًا)، طول سياق 4096، أبعاد d_model=8192، ودفعة محلية حجمها 4، باستخدام الدالة `estimate_memory_savings` المعرّفة أعلاه:

- بدون Checkpointing: 80 × (4096×8192×4×2 بايت) / 10⁹ ≈ **1,717 جيجابايت!** (رقم مستحيل تمامًا على أي إعداد عملي)
- مع Full Checkpointing: √80 × نفس الوحدة ≈ **192 جيجابايت**

هذا الفرق الهائل (توفير يقارب 89%) يوضّح لماذا يُعتبر Activation Checkpointing تقنية **إلزامية تقريبًا** وليست اختيارية في تدريب أي نموذج بحجم عشرات المليارات من المعاملات فما فوق.

---

## 5. 💡 نصائح وحيل

- **احفظ بثقة، لكن تحقق من سلامة الملفات دوريًا:** نقطة تفتيش "تالفة" (Corrupted) أسوأ من عدم وجود نقطة تفتيش أصلاً، لأنها تمنحك ثقة زائفة. أضف خطوة تحقق (Checksum/Validation Load) دورية على نقاط التفتيش المحفوظة حديثًا.
- **افصل بين "نقطة تفتيش الاستئناف الكاملة" و"نقطة تفتيش النشر":** نقطة الاستئناف تحتاج كل شيء (محسِّن، RNG، إلخ) وتكون ضخمة. نقطة النشر (Inference Checkpoint) تحتاج فقط الأوزان بصيغة أخف (BF16 أو حتى مُكمَّمة)، ويجب إنتاجها بشكل منفصل.
- **استخدم تخزينًا سحابيًا موزّعًا موثوقًا للـCheckpoints الحرجة:** لا تعتمد فقط على القرص المحلي للعقدة؛ استخدم أنظمة مثل S3 أو أنظمة ملفات موزّعة (Lustre, GPFS) تتحمل فشل عقدة واحدة.
- **راقب Gradient Norm كمؤشر مبكر، وليس فقط Loss:** في كثير من الحالات الموثقة (مثل تدريب نماذج Meta وGoogle)، يرتفع Gradient Norm تدريجيًا لعدة مئات من الخطوات *قبل* أن تنفجر الخسارة فعليًا — وهذه نافذة ثمينة للتدخل الاستباقي.
- **فعِّل Activation Checkpointing تدريجيًا وليس دفعة واحدة:** ابدأ بتطبيقه على كل كتلة Transformer (Full)، وإذا احتجت أداءً أعلى لاحقًا، جرّب Selective Checkpointing (تطبيقه فقط على عمليات معينة مكلفة ذاكريًا ورخيصة حسابيًا).

---

## 6. ⚠️ أخطاء شائعة ومصائد

**الخطأ الأول: نسيان حفظ حالة Data Loader، مما يسبب تكرار أو تخطي بيانات عند الاستئناف**

```python
# ❌ خطأ: عند الاستئناف، يبدأ Data Loader من الصفر دائمًا،
# مما يعني أن النموذج سيرى نفس البيانات المبكرة مرة أخرى بشكل غير مقصود
for epoch in range(epochs):
    for batch in train_loader:
        ...

# ✅ صحيح: تتبّع صريح لعدد الدفعات المُعالَجة واستئناف منطقي
# (في الممارسة العملية: تُستخدم أدوات متخصصة مثل StatefulDataLoader
# من TorchData، أو تُحسَب العيّنات المتخطّاة يدويًا عند الاستئناف)
batches_to_skip = global_step % len(train_loader)
for i, batch in enumerate(train_loader):
    if i < batches_to_skip:
        continue
    ...
```

**الخطأ الثاني: تطبيق Gradient Clipping بعد All-Reduce في DP بدلاً من قبله بشكل غير متسق**

```python
# ❌ خطأ شائع عند الانتقال من جهاز واحد إلى موزّع: حساب grad_norm
# محليًا فقط دون اعتبار أن DDP يُجري All-Reduce تلقائيًا بعد backward()،
# مما قد يؤدي لقص غير متسق إذا تم استدعاء clip_grad_norm_ في توقيت خاطئ
loss.backward()
# بعض الأكواد الخاطئة تستدعي clip هنا قبل اكتمال المزامنة الفعلية

# ✅ صحيح: clip_grad_norm_ يجب أن يُستدعى دائمًا بعد backward() الكامل
# (الذي يتضمن المزامنة عبر DDP/FSDP تلقائيًا) وقبل optimizer.step() مباشرة
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

**الخطأ الثالث: استخدام FP16 بدل BF16 بدون GradScaler محكم الضبط**

```python
# ❌ خطير: FP16 بدون GradScaler يؤدي لـUnderflow/Overflow متكرر وOnan
scaler = None
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = model(x)
loss.backward()  # قد ينتج تدرّجات صفرية أو NaN بصمت!

# ✅ أفضل: استخدم BF16 إن كان العتاد يدعمه (A100+) — لا حاجة حتى لـGradScaler
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = model(x)
loss.backward()  # BF16 لديه نفس المدى الديناميكي لـ FP32، استقرار أعلى بكثير
```

**الخطأ الرابع: حذف نقاط التفتيش القديمة يدويًا دون تحقق من وجود نسخة سليمة حديثة**

سكربت تنظيف تلقائي ساذج قد يحذف آخر نقطة سليمة قبل التأكد من أن النقطة الأحدث منها سليمة فعلاً (غير تالفة بسبب انقطاع مفاجئ في الكتابة). القاعدة الذهبية: لا تحذف نقطة تفتيش N إلا بعد التحقق الناجح من قابلية تحميل نقطة التفتيش N+1 بالكامل.

---

## 7. ⚖️ جدول مقارنة: استراتيجيات Checkpointing

| الاستراتيجية | التردد | الحجم | الاستخدام الأمثل |
|---|---|---|---|
| **Full State Checkpoint** (أوزان + محسِّن + جدولة + RNG) | كل 30-60 دقيقة | كبير جدًا (قد يتجاوز حجم النموذج بـ3-4 مرات) | الاستئناف الكامل بعد عطل |
| **Weights-Only Checkpoint** | كل عدد ساعات، أو بعد كل Epoch | صغير نسبيًا (حجم النموذج فقط) | التقييم الدوري، النشر، المشاركة الخارجية |
| **Milestone Checkpoint** | كل 5-10% من إجمالي خطوات التدريب | يُحتفظ به بشكل دائم | البحث اللاحق، تحليل تطور النموذج عبر التدريب |
| **Best-So-Far Checkpoint** | عند تحسّن Validation Loss | متوسط | ضمان عدم فقدان أفضل نسخة حتى لو تدهور التدريب لاحقًا |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] هل تحفظ حالة التدريب الكاملة (أوزان + محسِّن + جدولة + RNG + موضع البيانات)، وليس الأوزان فقط؟
- [ ] هل اختبرت عملية الاستعادة (Restore) فعليًا قبل الإطلاق على نطاق واسع، وليس فقط عملية الحفظ؟
- [ ] هل طبّقت Gradient Clipping بشكل منهجي، بعد backward() الكامل وقبل optimizer.step() مباشرة؟
- [ ] هل تستخدم BF16 بدلاً من FP16 إن كان العتاد يدعمه، لتفادي مشاكل النطاق الديناميكي؟
- [ ] هل لديك نظام رصد لـGradient Norm وليس فقط Loss كمؤشر مبكر للمشاكل؟
- [ ] هل لديك كاشف Loss Spikes آلي مع بروتوكول استجابة واضح (تخطي الدفعة/الاستعادة)؟
- [ ] هل طبّقت Activation Checkpointing للنماذج التي تتجاوز بضعة مليارات من المعاملات؟
- [ ] هل لديك استراتيجية Checkpoint Rotation واضحة تمنع استنزاف مساحة التخزين؟
- [ ] هل تحققت من سلامة (Integrity) نقاط التفتيش المحفوظة دوريًا قبل الاعتماد عليها؟

---

## 9. 🎯 أسئلة مقابلات شخصية

**السؤال 1: ما المكوّنات الضرورية التي يجب حفظها في نقطة تفتيش "قابلة للاستئناف الكامل"، ولماذا لا تكفي أوزان النموذج وحدها؟**

الإجابة النموذجية: أوزان النموذج وحدها غير كافية لأن استئناف التدريب يتطلب إعادة بناء *ديناميكية* التحسين بالكامل، وليس فقط نقطة البداية. نحتاج أيضًا: حالة المُحسِّن (في Adam، هذا يعني Momentum وVariance لكل معامل، وفقدانها يخلق "صدمة" في مسار التحسين)، حالة جدولة معدل التعلّم (لمعرفة أين نقف بالضبط في منحنى Warmup/Decay)، رقم الخطوة العالمي (Global Step) لمزامنة كل شيء بدقة، حالة مولّد الأرقام العشوائية (لضمان قابلية إعادة الإنتاج)، وموضع القراءة في مجموعة البيانات (لتجنب تكرار أو تخطي بيانات بشكل غير مقصود).

**السؤال 2: اذكر ثلاثة أسباب شائعة لحدوث Loss Spikes في تدريب LLM، واشرح آلية وقاية واحدة محددة لكل سبب.**

الإجابة النموذجية: أولاً، بيانات شاذة (نصوص متكررة بشكل غير طبيعي أو تسلسلات رموز غريبة إحصائيًا) تنتج تدرّجات ضخمة بشكل غير متناسب — الوقاية الأساسية هنا هي Gradient Clipping الذي يحد من معيار أي تحديث واحد بغض النظر عن حجم التدرّج الخام. ثانيًا، عدم استقرار عددي بسبب استخدام FP16 ذي النطاق الديناميكي المحدود، حيث يمكن لقيمة واحدة أن تفيض (Overflow) وتتحول العدوى بسرعة إلى NaN — الوقاية هي استخدام BF16 الذي يملك نفس المدى الديناميكي لـFP32. ثالثًا، معدل تعلّم مرتفع جدًا نسبيًا لمرحلة حساسة من فضاء الخسارة — الوقاية هي Learning Rate Warmup التدريجي الذي يمنح النموذج فرصة للاستقرار قبل تطبيق خطوات تحديث كبيرة.

**السؤال 3: ما الفرق بين "Full Checkpointing" و"Selective Checkpointing" في سياق Activation Checkpointing، ومتى تختار كلاً منهما؟**

الإجابة النموذجية: Full Checkpointing يُطبّق إعادة الحساب (بدلاً من التخزين) على كل كتلة في النموذج بشكل متساوٍ — يحقق أقصى توفير ممكن للذاكرة (من O(L) إلى تقريبًا $O(\sqrt{L})$)، لكن بثمن زيادة الحساب الإجمالي بنحو 30-40%. Selective Checkpointing أكثر دقة: يُطبَّق فقط على العمليات "الرخيصة لإعادة حسابها لكن المكلفة ذاكريًا" (مثل عمليات Matmul الكبيرة في FFN)، بينما يتجنّب تطبيقه على عمليات "مكلفة لإعادة حسابها" مثل Attention المُحسَّن (FlashAttention). يُختار Full Checkpointing عندما تكون الذاكرة هي القيد الحاد والأولوية القصوى، بينما يُفضَّل Selective عندما نريد موازنة أدق بين الذاكرة والسرعة، خاصة مع نماذج ضخمة جدًا حيث حتى 30% حساب إضافي يعني أيامًا من وقت التدريب الإضافي.

**السؤال 4: فريقك يحفظ نقطة تفتيش كل 500 خطوة، لكن عملية الحفظ تستغرق دقيقتين كاملتين وتوقف التدريب تمامًا أثناءها (Blocking). ما المشكلة في هذا الإعداد، وكيف تُحسّنه؟**

الإجابة النموذجية: المشكلة الأساسية هي أن الحفظ Blocking، أي أن كل أجهزة GPU تبقى خاملة تمامًا أثناء عملية I/O البطيئة نسبيًا، مما يُهدر وقت حوسبة ثمين جدًا (2 دقيقة كل 500 خطوة قد تمثل نسبة كبيرة من وقت التدريب الكلي حسب سرعة النموذج). الحل الهندسي الأمثل هو **Asynchronous Checkpointing**: بدلاً من حظر التدريب، تُنسخ حالة النموذج أولاً إلى ذاكرة CPU (عملية سريعة نسبيًا)، ثم يُستأنف التدريب على GPU فورًا، بينما تجري عملية الكتابة الفعلية إلى القرص/التخزين السحابي في خيط (Thread) أو عملية منفصلة بالتوازي مع التدريب المستمر. هذا يحوّل تكلفة I/O البطيئة من "وقت ضائع بالكامل" إلى "عملية خلفية متداخلة تقريبًا بلا تكلفة على التدريب الفعلي".

**السؤال 5: لماذا يُعتبر مراقبة Gradient Norm عبر الزمن مؤشرًا "استباقيًا" أفضل من مجرد مراقبة قيمة Loss نفسها للكشف المبكر عن مشاكل التدريب؟**

الإجابة النموذجية: الـLoss هو نتيجة نهائية تتأثر بعوامل كثيرة ويمكن أن تبدو مستقرة ظاهريًا حتى اللحظة الأخيرة قبل الانهيار — فبمجرد أن تنفجر الخسارة، تكون الأوزان قد تضررت بالفعل. أما Gradient Norm فهو مقياس لـ"قوة" الإشارة التي يحاول النموذج استخدامها لتحديث نفسه في كل خطوة، وغالبًا ما يبدأ بالارتفاع التدريجي (نمو ملحوظ لكن غير كارثي بعد) عبر عشرات أو مئات الخطوات **قبل** أن يتسبب في قفزة فعلية في الخسارة. هذا يمنح فريق الهندسة نافذة زمنية ثمينة للتدخل الاستباقي (تقليل معدل التعلّم مؤقتًا، فحص البيانات القادمة، أو حتى إيقاف التدريب يدويًا) قبل وقوع الضرر الفعلي الذي قد يستلزم التراجع لساعات من العمل.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**الهدف:** بناء نظام تدريب صغير يُحاكي بشكل متعمّد سيناريو Loss Spike، ثم تطبيق كل آليات الحماية المذكورة في هذا الفصل لرصده والتعافي منه تلقائيًا.

```python
"""
مشروع تطبيقي: محاكاة ومعالجة Loss Spike في حلقة تدريب حقيقية

المطلوب إكماله:
1. بناء نموذج صغير (MLP أو Transformer صغير) وبيانات تدريب اصطناعية طبيعية
2. حقن "عيّنات سامة" بشكل متعمّد كل عدد معين من الخطوات (قيم متطرفة إحصائيًا)
   يمكنك ضرب بعض عيّنات الإدخال في عامل كبير جدًا (مثلاً × 1000) لمحاكاة شذوذ البيانات
3. تشغيل حلقتين تدريب متوازيتين للمقارنة:
   أ) حلقة "ساذجة" بدون أي حماية (بدون Clipping، بدون كاشف Spikes)
   ب) حلقة "محمية" بكل الآليات المذكورة في هذا الفصل
4. رسم بياني لمنحنى الخسارة لكلتا الحلقتين على نفس الرسم البياني
5. قياس: هل انهارت الحلقة الساذجة فعلاً إلى NaN؟ هل نجت الحلقة المحمية؟
"""

from __future__ import annotations

import torch
import torch.nn as nn


def inject_poisoned_batch(
    clean_batch: torch.Tensor, poison_scale: float = 1000.0
) -> torch.Tensor:
    """TODO: أرجع نسخة من الدفعة بعد ضرب عيّنة واحدة عشوائية فيها
    بعامل poison_scale، لمحاكاة بيانات شاذة إحصائيًا من خط أنابيب حقيقي."""
    raise NotImplementedError


def run_naive_training_loop(
    model: nn.Module, data: torch.Tensor, poison_every: int = 50, steps: int = 300
) -> list[float]:
    """TODO: حلقة تدريب بلا أي حماية — يجب أن تُظهر انهيارًا فعليًا (NaN)
    عند نقاط حقن السموم. أرجع قائمة بقيم الخسارة عبر الزمن."""
    raise NotImplementedError


def run_protected_training_loop(
    model: nn.Module, data: torch.Tensor, poison_every: int = 50, steps: int = 300
) -> list[float]:
    """TODO: نفس السيناريو، لكن استخدم:
    - clip_gradients_and_report لتقليم التدرّجات
    - LossSpikeDetector لرصد القفزات وتخطي الخطوات المسمومة
    يجب أن تنجو هذه الحلقة من الانهيار رغم نفس البيانات المسمومة بالضبط."""
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: قارن المسارين بصريًا ورقميًا، واستخلص استنتاجك الخاص
    # حول فعالية كل آلية حماية على حدة (جرّب تعطيل Clipping فقط،
    # ثم تعطيل Spike Detection فقط، لمعرفة مساهمة كل منهما بمفرده)
    pass
```

---

## 11. 🔗 جسر للفصل التالي

لقد أصبح لدينا الآن كل ما نحتاجه هندسيًا: بنية توازي موزّعة محكمة (الفصل 23)، وحلقة تدريب صامدة قادرة على التعافي من الكوارث (هذا الفصل). لكن ماذا نحصل عليه في نهاية كل هذه العملية الطويلة؟ نموذج أساسي (**Base Model**) قادر فقط على إكمال النص إحصائيًا — نموذج تنبأ بآلاف المليارات من الرموز، لكنه لا يعرف بعد كيف "يتبع تعليمات"، أو "يجيب كمساعد محادثة"، أو حتى يميّز أن سؤالاً ما يستحق إجابة مباشرة بدلاً من مجرد إكمال نص عشوائي.

كيف نتحوّل من هذا النموذج الأساسي الخام إلى نموذج قابل للاستخدام فعليًا، يتبع التعليمات بشكل موثوق كما نراه في ChatGPT أو Claude؟ هذا بالضبط هو موضوع **الفصل الخامس والعشرين: من Base إلى نموذج قابل للاستخدام**، حيث سنستكشف عالم Supervised Fine-Tuning (SFT)، وكيفية بناء بيانات تدريب اصطناعية عالية الجودة لهذه المرحلة الحاسمة من دورة حياة النموذج.

---

## 12. 📚 مراجع للتعمّق

| المرجع | الموضوع |
|---|---|
| Chowdhery et al., 2022 — *PaLM: Scaling Language Modeling with Pathways* | توثيق تجربة Loss Spikes وRollback على نطاق واسع |
| Zeng et al., 2022 — *GLM-130B: An Open Bilingual Pre-trained Model* | استراتيجيات استقرار التدريب واستجابة الفرق للـSpikes |
| Chen et al., 2016 — *Training Deep Nets with Sublinear Memory Cost* | الأساس النظري لـGradient/Activation Checkpointing |
| Korthikanti et al., 2022 — *Reducing Activation Recomputation in Large Transformer Models* | Selective Activation Checkpointing |
| Micikevicius et al., 2017 — *Mixed Precision Training* | أساس FP16/BF16 وGradScaler |
| وثائق PyTorch الرسمية — `torch.distributed.checkpoint` | Checkpointing موزّع قابل لإعادة التوزيع (Resharding) |
| Weights & Biases Documentation — *Monitoring Large-Scale Training Runs* | أدوات مراقبة عملية تطبيقية |

=============================================================================================================================

---

- **تجربة Python:** [`chapter_24.py`](../../../book_code/examples/chapters/chapter_24.py)
- **دفتر تفاعلي:** [`chapter_24.ipynb`](../../../book_code/notebooks/chapters/chapter_24.ipynb)
