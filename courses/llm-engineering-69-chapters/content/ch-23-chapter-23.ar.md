# <span class="chapter-number">23 / 69</span> الفصل 23: التدريب الموزّع — Data/Tensor/Pipeline Parallelism، 3D Parallelism، ZeRO وFSDP {#chapter-23 .chapter-title}

![خريطة الفصل 23: الفصل 23: التدريب الموزّع — Data/Tensor/Pipeline Parallelism، 3D Parallelism، ZeRO وFSDP](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-23.svg){.mind-map}

![مخطط مفاهيم الفصل 23: الفصل 23: التدريب الموزّع — Data/Tensor/Pipeline Parallelism، 3D Parallelism، ZeRO وFSDP](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-23.svg){.concept-diagram}

---

## 1. 🟢 لماذا يهمّك هذا؟

تخيّل أنك وصلت أخيرًا إلى اللحظة التي طال انتظارها: لقد جمعت بياناتك في الفصل العشرين، دربت Tokenizer مخصصًا في الفصل الحادي والعشرين، وحسبت بدقة متناهية في الفصل الثاني والعشرين أن النموذج الأمثل لميزانيتك الحاسوبية هو نموذج بحجم 37 مليار معامل يحتاج إلى 743 مليار رمز تدريبي. كل شيء جاهز نظريًا. تفتح محرر الأكواد، تكتب `model = GPT(config)`، ثم تكتب `model.to("cuda")`... وتتجمّد الشاشة. رسالة الخطأ تقول ببساطة: `CUDA out of memory`.

ماذا حدث؟ لنحسب معًا. نموذج بـ37 مليار معامل، إذا خزّناه بدقة FP32 فقط (4 بايت لكل معامل)، يحتاج إلى $37\times 10^{9}\times 4$ بايت $\approx 148$ جيجابايت فقط لتخزين الأوزان. لكن هذا ليس كل شيء — فالفصل الرابع عشر علّمنا أن التدريب يحتاج أيضًا إلى: تدرّجات (Gradients) بنفس حجم الأوزان تقريبًا، وحالات المُحسِّن (Optimizer States) في Adam التي تضاعف الحاجة مرتين إضافيتين (Momentum وVariance)، وتفعيلات وسيطة (Activations) لإعادة الحساب في Backpropagation. بجمع كل هذا بتقنية "قاعدة الـ16N" من الفصل الرابع عشر، نحتاج إلى ما يقارب $16\times 37\times 10^{9}$ بايت $\approx 592$ جيجابايت فقط لحالة التدريب الأساسية، قبل حتى احتساب التفعيلات!

أكبر بطاقة GPU تجارية واحدة متاحة اليوم — مثل NVIDIA H100 — تملك 80 جيجابايت من ذاكرة HBM. حتى لو امتلكت 8 منها على خادم واحد (640 جيجابايت إجمالاً)، فإن مجرد توزيع الحالة الأساسية للتدريب على هذا الخادم بالكاد يكفي، ناهيك عن التفعيلات والدفعات الكبيرة اللازمة للتدريب المستقر والسريع.

هذا هو جوهر التحدي الذي يحل هذا الفصل مشكلته: **كيف نُدرّب نموذجًا لا يمكن أن يتسع في ذاكرة جهاز واحد، باستخدام مئات أو آلاف الأجهزة معًا، بكفاءة وبدون أن تتحول الشبكة (Network) إلى عنق زجاجة يُبطئ كل شيء؟** هذا هو السؤال الذي أجابت عنه فرق الهندسة في Google وMeta وMicrosoft وNVIDIA عبر سنوات من البحث، والذي ننقل خلاصته إليك في هذا الفصل: من التوازي البسيط للبيانات (Data Parallelism)، مرورًا بتقسيم النموذج نفسه أفقيًا (Tensor Parallelism) وعموديًا (Pipeline Parallelism)، وصولًا إلى التقنيات الثورية مثل ZeRO التي تُمكّن تدريب نماذج ضخمة بكفاءة ذاكرة تقارب المستحيل.

---


---

## 3. 🟡 الشرح المتدرّج

### 3.1 لماذا نبدأ من حدود جهاز واحد؟

في الفصل الرابع عشر تعلّمنا قاعدة تقريبية: تدريب نموذج بـ N معامل بدقة مختلطة (Mixed Precision) مع محسِّن Adam يحتاج تقريبًا:


> **الذاكرة الإجمالية$\approx 16N$ بايت (بدون التفعيلات)**


لكن من أين يأتي الرقم 16 بالتحديد؟ دعنا نحلله مكوّنًا مكوّنًا، لأن هذا التحليل هو مفتاح فهم *ماذا* تحل كل تقنية من تقنيات التوازي:

| المكوّن | الدقة | الحجم لكل معامل |
|---|---|---|
| الأوزان (نسخة FP16/BF16 للحساب الأمامي) | FP16 | 2 بايت |
| التدرّجات (Gradients، FP16) | FP16 | 2 بايت |
| نسخة الأوزان الرئيسية (Master Weights، FP32 لتحديث مستقر) | FP32 | 4 بايت |
| Momentum (الحالة الأولى لـ Adam، FP32) | FP32 | 4 بايت |
| Variance (الحالة الثانية لـ Adam، FP32) | FP32 | 4 بايت |
| **المجموع** | | **16 بايت** |

> 🧠 **صندوق تعمّق (قابل للتخطي):** لاحظ أن حالتيّ Adam (Momentum وVariance) تمثلان وحدهما 8 من أصل 16 بايت — أي نصف استهلاك الذاكرة بالكامل! هذا تحديدًا هو سبب شعبية محسّنات بديلة موفِّرة للذاكرة مثل **Adafactor** أو **8-bit Adam** (من مكتبة `bitsandbytes`) في أنظمة التدريب الموزّع الحديثة، إذ يمكنها خفض هذا الرقم من 16 إلى نحو 10-12 بايت لكل معامل، وهو فرق هائل على نطاق عشرات المليارات من المعاملات.

والآن، السؤال الجوهري: إذا كانت الذاكرة الإجمالية المطلوبة هي 16N، وذاكرة جهاز GPU واحد هي M بايت، فإن أقصى نموذج يمكن تدريبه على جهاز واحد هو N_max = M/16 تقريبًا. لجهاز H100 بذاكرة 80 جيجابايت: $N_max \approx 5$ مليار معامل فقط (وهذا **بدون حتى احتساب التفعيلات** التي قد تستهلك عشرات الجيجابايتات الإضافية حسب طول السياق وحجم الدفعة!).

هذا يفسّر رقميًا لماذا أي نموذج بحجم LLaMA (8B، 70B) أو DeepSeek (671B) **يستحيل تدريبه على جهاز واحد مهما كان قويًا**. المشكلة ليست في سرعة الحساب فقط، بل في الذاكرة بالأساس. وهذا بالضبط ما يدفعنا لتوزيع *حالة التدريب نفسها* — وليس فقط الحسابات — عبر أجهزة متعددة.

### 3.2 التوازي الأول: Data Parallelism (DP)

هذا هو أبسط أشكال التوازي وأقدمها، وربما الشكل الوحيد الذي تعرفه مسبقًا إذا استخدمت `torch.nn.DataParallel` أو `DistributedDataParallel` (DDP).

**الفكرة الحدسية:** إذا كان النموذج يتسع بالكامل على جهاز واحد، لكن المشكلة هي أن التدريب بطيء جدًا لأن حجم البيانات ضخم، فالحل البديهي هو: انسخ النموذج بالكامل على كل جهاز، وزِّع البيانات (الدفعات) على الأجهزة المختلفة بحيث يعالج كل جهاز جزءًا مختلفًا، ثم اجمع التدرّجات من الجميع ومتوسطها قبل تحديث الأوزان.

رياضيًا، إذا كانت لدينا K جهاز، ودفعة عالمية (Global Batch) حجمها B، فإن كل جهاز k يعالج دفعة فرعية (Micro-batch) حجمها B/K، ويحسب تدرّجه المحلي:


> **$g_{k} = \nabla_{\theta}\mathcal{L}(\theta;x_{k})$**


ثم عملية **All-Reduce** (جمع موزّع) تحسب متوسط كل التدرّجات وتوزّعه على جميع الأجهزة بحيث يحصل كل جهاز على نفس التدرّج النهائي المطابق تمامًا لو دُرِّب على الدفعة الكاملة B:


> **$g = (1) / (K)\sum_{k=1}^{K}g_{k}$**


لاحظ الخاصية الجميلة هنا: **كل الأجهزة تحدّث أوزانها بنفس التدرّج تمامًا**، لذلك تبقى النسخ متطابقة عبر كل خطوة تدريب — لا حاجة لمزامنة الأوزان نفسها، فقط التدرّجات.

```python
from __future__ import annotations

import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def setup_distributed(rank: int, world_size: int) -> None:
    """تهيئة مجموعة العمليات الموزّعة باستخدام backend NCCL (الأمثل لـ GPU)."""
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)


def cleanup_distributed() -> None:
    dist.destroy_process_group()


def train_ddp_worker(rank: int, world_size: int, epochs: int = 3) -> None:
    """دالة التدريب التي تُشغَّل بشكل مستقل على كل عملية/GPU."""
    torch.manual_seed(42)
    setup_distributed(rank, world_size)

    device = torch.device(f"cuda:{rank}")

    # نموذج توضيحي بسيط — في الواقع سيكون هذا LLM ضخمًا
    model = nn.Sequential(
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    ).to(device)

    # لفّ النموذج بـ DDP — هذا يتولى تلقائيًا:
    # 1) توزيع التدرّجات عبر All-Reduce بعد backward()
    # 2) Bucketing للتدرّجات لتقليل عدد عمليات الاتصال الشبكي
    ddp_model = DDP(model, device_ids=[rank])

    # بيانات توضيحية موزّعة بـ DistributedSampler
    # الضامن الأساسي بأن كل GPU يرى جزءًا مختلفًا من البيانات دون تداخل
    dataset = TensorDataset(
        torch.randn(10_000, 1024),
        torch.randn(10_000, 1024),
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42
    )
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)  # ضروري لإعادة خلط البيانات بشكل مختلف كل حقبة
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = ddp_model(x)
            loss = loss_fn(out, y)
            loss.backward()  # هنا يحدث All-Reduce تلقائيًا خلف الكواليس
            optimizer.step()

            if rank == 0 and step % 50 == 0:
                print(f"[Epoch {epoch}] Step {step} | Loss: {loss.item():.4f}")

    cleanup_distributed()


if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(
        train_ddp_worker, args=(world_size,), nprocs=world_size, join=True
    )
```

> 💡 **ملاحظة مهمة:** `DistributedDataParallel` يُنفّذ خدعة هندسية ذكية تُسمى **Gradient Bucketing**. بدلاً من انتظار اكتمال حساب *كل* التدرّجات قبل بدء All-Reduce، يبدأ DDP بتجميع التدرّجات على دفعات (Buckets) من الخلف إلى الأمام (بما يتوافق مع ترتيب حساب Backpropagation)، ويطلق All-Reduce على كل Bucket بمجرد اكتماله، **متداخلاً هذا الاتصال الشبكي مع استمرار الحساب** على الطبقات السابقة. هذا يخفي زمن الاتصال الشبكي خلف زمن الحساب، وهو أحد أهم أسرار كفاءة DDP.

**لكن ماذا عن المشكلة الأساسية؟** DP يحل مشكلة *سرعة* التدريب (توازي البيانات)، لكنه **لا يحل إطلاقًا** مشكلة الذاكرة، لأن كل جهاز ما زال يحتاج لتخزين نسخة كاملة من النموذج وحالاته. هذا بالضبط ما يقودنا للحاجة إلى أشكال أعمق من التوازي.

### 3.3 التوازي الثاني: Tensor Parallelism (TP) — تقطيع الطبقة نفسها

إذا كانت المشكلة أن النموذج نفسه لا يتسع على جهاز واحد، فلماذا لا نُقسّم *مصفوفات الأوزان ذاتها* أفقيًا عبر الأجهزة؟ هذه هي فكرة Tensor Parallelism، التي قدّمها بشكل منهجي فريق NVIDIA في ورقة **Megatron-LM** (Narayanan et al., 2021).

لنأخذ طبقة Linear بسيطة: Y = XW، حيث X له شكل $(b, d_{in})$ وW له شكل $(d_{in}, d_{out})$. هناك طريقتان أساسيتان لتقسيم W:

**التقسيم العمودي (Column Parallelism):** نُقسّم W على طول البعد الثاني (الأعمدة) إلى $W = [W_{1}, W_{2}]$ موزّعة على جهازين. كل جهاز يحسب $Y_{k} = XW_{k}$ محليًا، دون أي حاجة لاتصال شبكي أثناء الضرب نفسه! النتيجة النهائية هي ببساطة دمج (Concatenate) للمخرجات: $Y = [Y_{1}, Y_{2}]$.

**التقسيم الأفقي (Row Parallelism):** نُقسّم W على طول البعد الأول (الصفوف)، لكن هذا يتطلب أيضًا تقسيم X بنفس الطريقة على طول بعده الأخير. كل جهاز يحسب جزءًا من حاصل الضرب، لكن النتيجة النهائية تحتاج إلى **جمع** (Sum) النتائج الجزئية عبر All-Reduce: Y = Y₁ + Y₂.

الذكاء الحقيقي في Megatron-LM هو كيفية **تسلسل** هذين النوعين داخل كتلة Transformer الواحدة لتقليل عدد عمليات الاتصال الشبكي إلى الحد الأدنى. في طبقة MLP (التي تتكون من طبقتين: توسيع ثم تضييق)، نستخدم Column Parallel للطبقة الأولى وRow Parallel للطبقة الثانية، بحيث لا نحتاج All-Reduce إلا **مرة واحدة** في نهاية الكتلة بأكملها، بدلاً من بعد كل طبقة خطية على حدة.

```python
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class ColumnParallelLinear(nn.Module):
    """طبقة خطية مُقسّمة عموديًا: كل جهاز يملك جزءًا من الأعمدة (المخرجات).
    لا يحتاج اتصال شبكي أثناء forward — فقط عند الحاجة لدمج النتيجة لاحقًا."""

    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int) -> None:
        super().__init__()
        assert out_features % world_size == 0, "يجب أن يكون out_features قابلاً للقسمة على عدد الأجهزة"
        self.out_features_per_partition = out_features // world_size
        self.rank = rank
        self.world_size = world_size

        # كل جهاز يملك فقط شريحته من مصفوفة الأوزان
        self.weight = nn.Parameter(
            torch.empty(self.out_features_per_partition, in_features)
        )
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # كل جهاز يحسب جزءه المحلي فقط — بدون أي اتصال شبكي هنا
        return F.linear(x, self.weight)


class RowParallelLinear(nn.Module):
    """طبقة خطية مُقسّمة أفقيًا: كل جهاز يملك جزءًا من الصفوف (المدخلات).
    يحتاج All-Reduce في نهاية forward لجمع المساهمات الجزئية من كل الأجهزة."""

    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int) -> None:
        super().__init__()
        assert in_features % world_size == 0, "يجب أن يكون in_features قابلاً للقسمة على عدد الأجهزة"
        self.in_features_per_partition = in_features // world_size
        self.rank = rank
        self.world_size = world_size

        self.weight = nn.Parameter(
            torch.empty(out_features, self.in_features_per_partition)
        )
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_output = F.linear(x, self.weight)
        # All-Reduce: كل جهاز يحصل على مجموع المساهمات الجزئية من كل الأجهزة
        if dist.is_initialized() and self.world_size > 1:
            dist.all_reduce(local_output, op=dist.ReduceOp.SUM)
        return local_output


class TensorParallelMLP(nn.Module):
    """كتلة MLP موزّعة بـ Tensor Parallelism على نمط Megatron-LM:
    Column Parallel ثم Row Parallel، مع All-Reduce واحد فقط في النهاية."""

    def __init__(self, d_model: int, d_ff: int, world_size: int, rank: int) -> None:
        super().__init__()
        # التوسيع: تقسيم عمودي — بلا اتصال شبكي
        self.fc1 = ColumnParallelLinear(d_model, d_ff, world_size, rank)
        self.activation = nn.GELU()
        # التضييق: تقسيم أفقي — اتصال شبكي واحد فقط هنا
        self.fc2 = RowParallelLinear(d_ff, d_model, world_size, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.fc1(x))   # محلي بالكامل، بلا اتصال
        out = self.fc2(h)                  # All-Reduce واحد هنا فقط
        return out
```

> ⚠️ **أخطأ شائع:** يظن الكثيرون أن Tensor Parallelism يمكن استخدامه عبر عقد (Nodes) متعددة متصلة بشبكة Ethernet عادية. هذا خطأ مُكلف جدًا من حيث الأداء! بما أن TP يتطلب All-Reduce **داخل كل كتلة Transformer** (أي آلاف المرات في التمريرة الواحدة)، فإن أي زمن استجابة إضافي في الشبكة يتراكم بشكل كارثي. **القاعدة الذهبية:** استخدم TP فقط ضمن العقدة الواحدة المتصلة بـ NVLink/NVSwitch فائق السرعة (900+ جيجابايت/ثانية)، ولا تمدّه أبدًا عبر عقد متصلة بشبكة InfiniBand أو Ethernet العادية إلا في حالات استثنائية جدًا.

### 3.4 التوازي الثالث: Pipeline Parallelism (PP) — تقطيع النموذج عموديًا

بدلاً من تقسيم كل طبقة أفقيًا (كما في TP)، يمكننا تقسيم **النموذج كاملاً إلى مراحل متتالية (Stages)**، بحيث يحمل كل جهاز مجموعة طبقات كاملة. مثلاً، نموذج بـ32 طبقة مُوزَّع على 4 أجهزة: الجهاز الأول يحمل الطبقات 1-8، الثاني 9-16، وهكذا.

**المشكلة الفورية:** إذا كان الجهاز الثاني يحتاج انتظار مخرجات الجهاز الأول قبل أن يبدأ، والجهاز الثالث ينتظر الثاني، فإننا نحصل على تسلسل صارم حيث **ثلاثة من أربعة أجهزة خاملة تمامًا** في أي لحظة معينة! هذه الظاهرة تُسمى **فقاعة الأنبوب (Pipeline Bubble)**، وهي العدو الأول لكفاءة PP.

**حل GPipe (Huang et al., 2019):** بدلاً من تمرير الدفعة كاملة دفعة واحدة عبر الأنبوب، نُقسّمها إلى دفعات مصغّرة جدًا (Micro-batches). بهذه الطريقة، بمجرد أن ينتهي الجهاز الأول من معالجة Micro-batch الأول، يبدأ فورًا بمعالجة Micro-batch الثاني بينما الجهاز الثاني يعالج الأول بالتوازي — تمامًا مثل خط تجميع في مصنع.

```
بدون Micro-batching (فقاعة ضخمة):
GPU0: [======== Batch كامل ========]
GPU1:                                [======== Batch كامل ========]
GPU2:                                                                [===]

مع Micro-batching (GPipe):
GPU0: [m1][m2][m3][m4]
GPU1:      [m1][m2][m3][m4]
GPU2:           [m1][m2][m3][m4]
GPU3:                [m1][m2][m3][m4]
```

رياضيًا، إذا كان لدينا P مرحلة (Stage) وM دفعة مصغّرة، فإن نسبة وقت الفقاعة إلى الوقت الكلي هي تقريبًا:


> **نسبة الفقاعة $= (P - 1) / (M)$**


هذا يعني أن زيادة عدد الدفعات المصغّرة M تقلل نسبة الهدر بشكل مباشر — لكن مع تكلفة: دفعات مصغّرة جدًا تعني تفعيلات أصغر لكل خطوة، مما قد يقلل كفاءة استغلال الـGPU الحسابية (Utilization).

**تحسين 1F1B (One-Forward-One-Backward، من PipeDream):** بدلاً من إكمال كل التمريرات الأمامية (Forward) لكل الـMicro-batches قبل البدء بالتمريرات الخلفية (Backward) كما في GPipe البسيط — مما يتطلب تخزين تفعيلات كل الدفعات المصغّرة في الذاكرة — يتبنى 1F1B جدولة متداخلة: تمريرة أمامية، ثم خلفية، ثم أمامية، وهكذا، مما يُقلّل بشكل كبير ذروة استهلاك الذاكرة للتفعيلات مع الحفاظ على نفس نسبة الفقاعة تقريبًا.

```python
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PipelineStageConfig:
    stage_id: int
    num_stages: int
    num_microbatches: int


class PipelineStage(nn.Module):
    """مرحلة واحدة من الأنبوب — تحمل مجموعة فرعية من طبقات النموذج الكامل."""

    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def split_model_into_stages(
    all_layers: list[nn.Module], num_stages: int
) -> list[PipelineStage]:
    """تقسيم قائمة طبقات متتالية إلى مراحل متوازنة تقريبًا للأنبوب."""
    n = len(all_layers)
    base_size = n // num_stages
    remainder = n % num_stages

    stages: list[PipelineStage] = []
    start = 0
    for stage_idx in range(num_stages):
        # توزيع الطبقات الإضافية على المراحل الأولى لموازنة الحمل
        size = base_size + (1 if stage_idx < remainder else 0)
        stages.append(PipelineStage(all_layers[start : start + size]))
        start += size
    return stages


def simulate_gpipe_schedule(num_stages: int, num_microbatches: int) -> list[list[str]]:
    """محاكاة جدول زمني مبسّط لـ GPipe لتوضيح متى يعمل كل جهاز
    وفي أي مرحلة زمنية (time slot)، بما يكشف بصريًا حجم الفقاعة."""
    total_slots = num_stages + num_microbatches - 1
    schedule: list[list[str]] = [["idle"] * total_slots for _ in range(num_stages)]

    for mb in range(num_microbatches):
        for stage in range(num_stages):
            time_slot = stage + mb
            schedule[stage][time_slot] = f"F(mb={mb})"

    bubble_slots = sum(row.count("idle") for row in schedule)
    total_cells = num_stages * total_slots
    print(f"نسبة الفقاعة التقريبية: {bubble_slots / total_cells:.2%}")
    return schedule


if __name__ == "__main__":
    # مثال: 4 مراحل، 8 دفعات مصغّرة -> فقاعة أقل بكثير من 4 مراحل و 1 دفعة فقط
    schedule = simulate_gpipe_schedule(num_stages=4, num_microbatches=8)
    for stage_idx, row in enumerate(schedule):
        print(f"GPU{stage_idx}: {row}")
```

### 3.5 الدمج الذكي: 3D Parallelism

في التدريب الواقعي على نماذج بحجم مئات المليارات من المعاملات (مثل GPT-3 أو Megatron-Turing NLG)، لا يُستخدم نوع واحد من التوازي منفردًا، بل تُدمج الأنواع الثلاثة معًا بشكل هرمي ذكي يُسمى **3D Parallelism**:

```
مستوى 1 (الأسرع، الأقرب شبكيًا): Tensor Parallelism
        → داخل العقدة الواحدة (8 GPU متصلة بـ NVLink)

مستوى 2 (أبطأ قليلاً): Pipeline Parallelism
        → عبر مجموعات من العقد (متصلة بـ InfiniBand)

مستوى 3 (الأبطأ، لكن الأقل تواترًا): Data Parallelism
        → عبر مجموعات كاملة من "خطوط الأنابيب" المتوازية
```

لماذا هذا الترتيب تحديدًا؟ لأن **تكرار الاتصال الشبكي** يختلف جذريًا بين الأنواع الثلاثة: TP يحتاج اتصالاً في كل طبقة (آلاف المرات)، PP يحتاج اتصالاً بين المراحل فقط (مرات أقل بكثير)، وDP يحتاج اتصالاً مرة واحدة لكل خطوة تدريب كاملة (الأقل تواترًا على الإطلاق). لذلك نضع الأكثر تكرارًا (TP) على أسرع رابط شبكي متاح (NVLink)، والأقل تكرارًا (DP) على أبطأ رابط (شبكة بين الـRacks).

مثال عملي من ورقة Megatron-LM: لتدريب نموذج بـ530 مليار معامل على 2240 جهاز GPU، استُخدم التوازي الآتي: TP=8 (داخل كل عقدة)، PP=35 (عبر مجموعات العقد)، DP=8 (عبر نسخ كاملة من الأنبوب) — بحيث $8\times 35\times 8 = 2240$ جهاز بالضبط.

### 3.6 ZeRO: حل جذري لمشكلة تكرار الذاكرة في DP

والآن نصل إلى واحدة من أكثر الأفكار أناقة في تاريخ هندسة التدريب الموزّع: **ZeRO (Zero Redundancy Optimizer)** من فريق Microsoft DeepSpeed (Rajbhandari et al., 2020).

تذكّر مشكلة DP الأساسية: كل جهاز يحتفظ بنسخة **كاملة ومُكرَّرة** من الأوزان، والتدرّجات، وحالات المُحسِّن. إذا كان لدينا K جهاز، فإن هذا التكرار يعني أننا نهدر (K-1)/K من الذاكرة الإجمالية المتاحة على مجرد تخزين نسخ متطابقة من نفس البيانات!

**الفكرة الثورية لـZeRO:** لماذا لا نُقسّم (Shard) حالة التدريب نفسها عبر الأجهزة K، تمامًا مثلما قسّمنا البيانات في DP؟ كل جهاز يحتفظ فقط بـ 1/K من حالة التدريب، ويحصل على الأجزاء المفقودة **عند الحاجة فقط** عبر اتصال شبكي ذكي، ثم يتخلص منها فورًا بعد الاستخدام.

يُقسَّم ZeRO إلى ثلاث مراحل تدريجية:

| المرحلة | ما يُقسَّم | توفير الذاكرة (K=64 جهاز) |
|---|---|---|
| **بلا ZeRO (DP عادي)** | لا شيء | 1x (أساس المقارنة، 16N بايت كاملة) |
| **ZeRO Stage 1** | حالات المُحسِّن فقط (Momentum + Variance + Master Weights، أي 12 من أصل 16 بايت) | يُقسّم 12/16 من الذاكرة على K، توفير يقارب 4x |
| **ZeRO Stage 2** | + التدرّجات أيضًا (2 بايت إضافية) | يُقسّم 14/16، توفير يقارب 8x |
| **ZeRO Stage 3** | + الأوزان نفسها (2 بايت المتبقية) | يُقسّم كل الـ16 بايت على K، توفير يقارب Kx (خطي تمامًا!) |

> 🧠 **صندوق تعمّق:** كيف يعمل ZeRO Stage 3 في الممارسة دون أن "يفقد" النموذج أثناء التمريرة الأمامية؟ الحيلة هي **All-Gather عند الطلب (Just-In-Time)**: قبل حساب أي طبقة معينة، يجمع كل جهاز الشريحة المفقودة من الأوزان من بقية الأجهزة (All-Gather)، يستخدمها لحظيًا في الحساب، ثم **يتخلص منها فورًا** (Discard) بعد الانتهاء من تلك الطبقة، محتفظًا فقط بشريحته الدائمة. هذا يعني أن الذاكرة الذروية المطلوبة لتخزين الأوزان الكاملة لحظيًا هي فقط حجم طبقة واحدة في كل مرة، وليس النموذج كاملاً أبدًا!

**لكن أين الثمن؟** كل هذا التوفير في الذاكرة لا يأتي مجانًا — فهو يتطلب اتصالاً شبكيًا إضافيًا (All-Gather وReduce-Scatter) أكثر من DP العادي. في الممارسة العملية، ZeRO Stage 1 وStage 2 يضيفان حمل اتصال شبكي ضئيلاً نسبيًا (قابل للتداخل مع الحساب)، بينما Stage 3 يضيف حملاً أكبر بوضوح، خاصة إذا كانت الشبكة بين الأجهزة بطيئة.

**ZeRO-Infinity** يأخذ الفكرة خطوة أبعد: بدلاً من تقسيم الحالة بين أجهزة GPU فقط، يمكن **تفريغ (Offload)** الأجزاء غير المستخدمة حاليًا إلى ذاكرة CPU بل وحتى إلى أقراص NVMe السريعة، مما يسمح نظريًا بتدريب نماذج بحجم تريليونات المعاملات على عدد محدود نسبيًا من أجهزة GPU، على حساب سرعة أبطأ بسبب زمن الوصول لتلك الذواكر الأبطأ.

### 3.7 FSDP: تطبيق PyTorch الأصلي لفكرة ZeRO

بينما ZeRO وُلِد ضمن مكتبة DeepSpeed، قدّم فريق PyTorch تطبيقه الأصلي والمدمج لنفس الفكرة الأساسية (المطابقة لـZeRO Stage 3) تحت اسم **FSDP — Fully Sharded Data Parallel**. الميزة الأساسية لـFSDP أنه مدمج في PyTorch نفسه (`torch.distributed.fsdp`)، بلا حاجة لمكتبة خارجية، ومُحسَّن بعمق للعمل بسلاسة مع باقي نظام PyTorch البيئي (AMP، torch.compile، إلخ).

```python
from __future__ import annotations

import functools

import torch
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy


class TransformerBlock(nn.Module):
    """كتلة Transformer توضيحية مبسّطة — في الواقع هذه ستكون
    كتلة كاملة بـ Self-Attention و FFN كما في الفصل الحادي عشر."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class MiniTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(x)


def wrap_model_with_fsdp(model: nn.Module, device: torch.device) -> FSDP:
    """تغليف النموذج بـ FSDP بسياسة تقسيم تلقائية على مستوى كل كتلة Transformer،
    مع تفعيل الدقة المختلطة BF16 لتسريع الحساب وتقليل حجم الاتصال الشبكي."""

    # سياسة Auto-Wrap: تُحدَّد وحدة التقسيم (Sharding Unit) عند كل TransformerBlock
    # بدلاً من النموذج كاملاً كوحدة واحدة — هذا يسمح بتداخل الاتصال مع الحساب
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock},
    )

    mixed_precision_policy = MixedPrecision(
        param_dtype=torch.bfloat16,     # الأوزان أثناء الحساب بـ BF16
        reduce_dtype=torch.bfloat16,    # تخفيض التدرّجات بـ BF16 (اتصال أسرع)
        buffer_dtype=torch.bfloat16,
    )

    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,  # مطابق لـ ZeRO Stage 3
        device_id=device,
        use_orig_params=True,  # يسمح بالتوافق السلس مع torch.compile ومُحسِّنات PyTorch الحديثة
    )
    return fsdp_model


def train_step_fsdp(
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.view(-1)
    )
    loss.backward()  # Reduce-Scatter يحدث هنا تلقائيًا خلف الكواليس
    optimizer.step()
    return loss.item()
```

> 💡 **نصيحة عملية:** اختيار `ShardingStrategy` في FSDP هو قرار استراتيجي: `FULL_SHARD` يُطابق ZeRO Stage 3 (أقصى توفير للذاكرة، أكبر حمل اتصال)، بينما `SHARD_GRAD_OP` يُطابق ZeRO Stage 2 (يُقسّم التدرّجات وحالات المُحسِّن لكن يحتفظ بالأوزان كاملة أثناء الحساب، توفير ذاكرة أقل لكن اتصال أقل أيضًا)، و`NO_SHARD` يُطابق DDP التقليدي تمامًا. القاعدة العملية: ابدأ بـ`FULL_SHARD` دائمًا إذا كانت الذاكرة هي القيد الأساسي، وانتقل إلى استراتيجية أخف فقط إذا أثبتت القياسات أن الشبكة هي عنق الزجاجة الفعلي لديك.

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنحسب بالأرقام الفعلية سيناريو واقعي: نريد تدريب نموذج بحجم **13 مليار معامل** (مشابه لحجم LLaMA 2 13B)، ولدينا **16 جهاز GPU من نوع A100 بذاكرة 40 جيجابايت لكل منها** (إجمالي 640 جيجابايت).

**الخطوة 1 — حساب الذاكرة الأساسية المطلوبة بدون أي توازي:**


> **$16 \times 13 \times 10^{9}$ بايت = 208 جيجابايت**


هذا الرقم وحده (بدون تفعيلات) يتجاوز بالفعل سعة أي جهاز A100 منفرد (40 جيجابايت) بعامل 5.2x، لذا DP وحده مستحيل منطقيًا هنا (كل جهاز سيحاول تخزين 208GB في 40GB).

**الخطوة 2 — تجربة ZeRO Stage 3 (مُطابق لـFSDP بـ FULL_SHARD) عبر الـ16 جهاز:**


> **(208 جيجابايت) / (16) = 13 جيجابايت لكل جهاز**


هذا يتسع بسهولة الآن! نتبقى مع 40 - 13 = 27 جيجابايت متاحة لكل جهاز للتفعيلات (Activations) ومساحة إضافية للـAll-Gather المؤقت أثناء الحساب.

**الخطوة 3 — حساب حجم دفعة عملية ممكنة:**

لنفترض أن طول السياق (Sequence Length) هو 2048 رمز، وd_model = 5120 (نموذج 13B نموذجي). التفعيلات التقريبية لكل عيّنة واحدة في كل طبقة ≈ (Seq × d_model × bytes) × عدد عوامل Activation Checkpointing، فلنقدّرها تقريبيًا بـ 2048×5120×2 بايت $\approx 21$ ميجابايت لكل طبقة لكل عيّنة (مع BF16). لنموذج بـ40 طبقة (نموذجي لحجم 13B)، وبافتراض استخدام **Activation (Gradient) Checkpointing** الذي يقلل الذاكرة المطلوبة إلى تخزين تفعيلات حدود الطبقات فقط بدلاً من كل التفعيلات الداخلية:


> **40 × 21 ميجابايت$\approx 840$ ميجابايت لكل عيّنة**


مع 27 جيجابايت متاحة، يمكننا نظريًا استيعاب دفعة فرعية محلية (Micro-batch) تقارب $27000/840 \approx 32$ عيّنة لكل جهاز، وهو رقم عملي جدًا يسمح أيضًا بهامش أمان كبير للذاكرة المتقطعة (Fragmentation) والـAll-Gather المؤقت.

**الخطوة 4 — القرار المعماري النهائي لهذا السيناريو:**

نظرًا لأن 16 جهاز GPU على الأغلب موزّعة على عقدتين (8 لكل عقدة متصلة بـNVLink)، فإن الإعداد الأمثل عمليًا هو:
- **TP = 8** (داخل كل عقدة، على رابط NVLink السريع)
- **DP (عبر FSDP) = 2** (بين العقدتين، أو ببساطة FSDP وحده بلا TP إذا كانت الشبكة بين العقد سريعة بما يكفي — InfiniBand 200+ جيجابت/ثانية)

وهذا بالضبط نوع القرار الهندسي الذي سنُفصّله في جدول المقارنة القادم.

---

## 5. 💡 نصائح وحيل

- **ابدأ دائمًا بأبسط حل كافٍ:** إذا كان نموذجك يتسع في جهاز واحد (مع حالة Adam الكاملة)، فلا تستخدم TP أو PP إطلاقًا — فقط DDP العادي. التعقيد الإضافي له تكلفة هندسية وتصحيح أخطاء (Debugging) باهظة.
- **قِس قبل أن تُحسِّن:** استخدم `torch.cuda.memory_summary()` و NVIDIA `nsys`/`nvidia-smi` لقياس الاستخدام الفعلي للذاكرة والـGPU Utilization قبل اتخاذ أي قرار توزيع. القرارات المبنية على الحدس وحده غالبًا خاطئة.
- **Gradient Accumulation رفيق دائم:** إذا كانت الدفعة العالمية المطلوبة للاستقرار (من حسابات Scaling Laws في الفصل 22) أكبر مما يسمح به عدد أجهزتك، استخدم تراكم التدرّجات (`loss = loss / accumulation_steps` ثم استدعاء `backward()` عدة مرات قبل `optimizer.step()`) لمحاكاة دفعة أكبر افتراضيًا.
- **فعِّل Activation Checkpointing دائمًا للنماذج الكبيرة:** `torch.utils.checkpoint` (أو `transformer_engine` من NVIDIA) يقايض حسابًا إضافيًا (إعادة حساب التفعيلات أثناء Backward بدلاً من تخزينها) مقابل توفير هائل في الذاكرة، غالبًا يسمح بمضاعفة حجم الدفعة الممكنة.
- **راقب نسبة MFU (Model FLOPs Utilization):** من الفصل 22، هذا المقياس (نسبة الحوسبة الفعلية المستغلة إلى الذروة النظرية) هو أفضل مؤشر وحيد لصحة إعداد التوازي لديك. MFU جيد يقع بين 35%-55%؛ إذا كان أقل من 20%، فهناك خلل في التوازن بين أنواع التوازي أو عنق زجاجة في الشبكة.

---

## 6. ⚠️ أخطاء شائعة ومصائد

**الخطأ الأول: نسيان `sampler.set_epoch()` في DDP**

```python
# ❌ خطأ: نفس ترتيب البيانات بالضبط يتكرر كل حقبة لكل جهاز
for epoch in range(epochs):
    for x, y in loader:
        ...

# ✅ صحيح: ضروري لإعادة خلط فعّال عبر الحقبات
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for x, y in loader:
        ...
```

بدون `set_epoch()`، يستخدم `DistributedSampler` نفس بذرة العشوائية (seed) في كل حقبة، مما يعني أن كل جهاز سيرى *بالضبط* نفس ترتيب العيّنات في كل حقبة، مما يقلل تنوع التدريب الفعلي ويضر بالتعميم.

**الخطأ الثاني: خلط `batch_size` المحلي بالعالمي**

```python
# ❌ خطأ: هذا يجعل "Global Batch Size" يتغير تلقائيًا مع عدد الأجهزة!
batch_size = 32  # نفس القيمة بغض النظر عن world_size
loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
# مع 8 أجهزة: Global Batch = 32 × 8 = 256 (قد يكون هذا غير مقصود!)

# ✅ صحيح: حدّد Global Batch بوضوح، واشتق منه الحجم المحلي
global_batch_size = 512
local_batch_size = global_batch_size // world_size
loader = DataLoader(dataset, batch_size=local_batch_size, sampler=sampler)
```

هذا الخطأ شائع جدًا ويؤدي إلى تجارب غير قابلة للمقارنة أو إعادة الإنتاج عند تغيير عدد الأجهزة، لأن معدل التعلّم الفعّال (Effective Learning Rate) يتأثر مباشرة بحجم الدفعة العالمية.

**الخطأ الثالث: استخدام FSDP مع `use_orig_params=False` ثم محاولة استخدام `torch.compile`**

```python
# ❌ خطأ: قد يسبب تعارضات غير متوقعة أو فشل صامت في تحسينات الـ compiler
fsdp_model = FSDP(model, use_orig_params=False)
compiled_model = torch.compile(fsdp_model)

# ✅ صحيح: use_orig_params=True ضروري للتوافق السلس الحديث
fsdp_model = FSDP(model, use_orig_params=True)
compiled_model = torch.compile(fsdp_model)
```

**الخطأ الرابع: تجاهل التوازن بين حجم Micro-batch وعدد المراحل في PP**

عدد صغير جدًا من Micro-batches (مثلاً M=2 مع P=8 مراحل) يعني نسبة فقاعة مرتفعة جدًا $(P-1)/M = 7/2 = 350\%$ تقريبًا من وقت معالجة دفعة واحدة — غير عملي إطلاقًا. القاعدة العملية: اجعل $M \ge 4\times P$ على الأقل لتبقي نسبة الفقاعة أقل من 25%.

---

## 7. ⚖️ جدول مقارنة: أنواع التوازي

| البُعد | Data Parallelism (DP) | Tensor Parallelism (TP) | Pipeline Parallelism (PP) | ZeRO / FSDP |
|---|---|---|---|---|
| **ما يُقسَّم** | البيانات فقط | أوزان الطبقة الواحدة | طبقات النموذج (مراحل) | حالة التدريب (أوزان/تدرّجات/محسِّن) |
| **توفير الذاكرة للنموذج** | ❌ لا يوفّر شيئًا (تكرار كامل) | ✅ يوفّر (مقسّم على TP degree) | ✅ يوفّر (مقسّم على عدد المراحل) | ✅✅ الأعلى (مقسّم على كل الأجهزة) |
| **حمل الاتصال الشبكي** | منخفض (مرة لكل خطوة) | مرتفع جدًا (كل طبقة) | متوسط (بين المراحل فقط) | متوسط إلى مرتفع (حسب Stage) |
| **أفضل رابط شبكي** | أي شبكة | NVLink إلزامي تقريبًا | InfiniBand كافٍ | InfiniBand جيد، NVLink أفضل |
| **تعقيد الكود** | منخفض جدًا (`DDP`) | مرتفع (إعادة كتابة الطبقات) | مرتفع (جدولة Micro-batches) | منخفض نسبيًا (`FSDP` شفّاف) |
| **مشكلة الفقاعة؟** | لا توجد | لا توجد | نعم (تُدار بـ Micro-batching) | لا توجد |
| **الاستخدام الأمثل** | نماذج تتسع في جهاز واحد | داخل العقدة الواحدة | عبر عقد متعددة | أي حجم نموذج، أي عدد أجهزة |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] هل تحققت أولاً إن كان النموذج يتسع في جهاز واحد مع DDP البسيط قبل اللجوء لتعقيدات إضافية؟
- [ ] هل استخدمت `sampler.set_epoch(epoch)` في كل حقبة عند استخدام `DistributedSampler`؟
- [ ] هل فصلت بوضوح بين `global_batch_size` و`local_batch_size` واشتققت الثاني من الأول رياضيًا؟
- [ ] هل فعّلت Activation (Gradient) Checkpointing للنماذج التي تتجاوز بضعة مليارات من المعاملات؟
- [ ] هل وضعت Tensor Parallelism حصرًا ضمن حدود العقدة الواحدة المتصلة بـNVLink؟
- [ ] هل تحققت من أن عدد Micro-batches في Pipeline Parallelism أكبر بما يكفي $(M \ge 4\times P)$ لتقليل نسبة الفقاعة؟
- [ ] هل قِستَ MFU (Model FLOPs Utilization) للتأكد من كفاءة الإعداد الموزّع الفعلية؟
- [ ] هل اخترت استراتيجية ZeRO/FSDP المناسبة (Stage 1/2/3) بناءً على القيد الفعلي (ذاكرة أم شبكة)؟
- [ ] هل اختبرت إعداد التوازي على نطاق صغير (Smoke Test بـ GPUs قليلة) قبل الإطلاق الكامل على مئات الأجهزة؟

---

## 9. 🎯 أسئلة مقابلات شخصية

**السؤال 1: ما الفرق الجوهري بين Data Parallelism وTensor Parallelism من حيث ما يُقسَّم بالضبط؟**

الإجابة النموذجية: في Data Parallelism، يُقسَّم *تدفق البيانات* فقط — كل جهاز يملك نسخة كاملة ومتطابقة من النموذج بأكمله، لكنه يعالج جزءًا مختلفًا من دفعة البيانات، ثم تُزامن التدرّجات عبر All-Reduce. أما في Tensor Parallelism، فيُقسَّم *النموذج نفسه* داخليًا — مصفوفة أوزان طبقة واحدة تُقسَّم حرفيًا (أعمدة أو صفوف) بين الأجهزة، بحيث لا يملك أي جهاز منفرد النموذج كاملاً حتى لطبقة واحدة. هذا يعني أن DP يحل مشكلة سرعة التدريب لكن لا يحل مشكلة حجم النموذج، بينما TP يحل مشكلة حجم النموذج مباشرة على حساب حمل اتصال شبكي أعلى بكثير.

**السؤال 2: اشرح مشكلة "فقاعة الأنبوب" (Pipeline Bubble) وكيف تحلها تقنية Micro-batching؟**

الإجابة النموذجية: في Pipeline Parallelism، كل جهاز يحمل مجموعة طبقات متتالية، وتنفيذها متسلسل بطبيعته — الجهاز الثاني يحتاج مخرجات الجهاز الأول قبل أن يبدأ. إذا مررنا الدفعة كاملة دفعة واحدة، فإن معظم الأجهزة تبقى خاملة تمامًا في معظم الوقت (فقاعة ضخمة). حل Micro-batching يقسّم الدفعة الكبيرة إلى دفعات مصغّرة صغيرة جدًا، بحيث بمجرد أن ينتهي الجهاز الأول من أول Micro-batch، يبدأ فورًا بالثاني بينما الجهاز الثاني يبدأ بمعالجة الأول — مما يخلق تداخلاً زمنيًا (Overlap) يُشبه خط تجميع في مصنع ويُقلّل نسبة الفقاعة إلى (P-1)/M حيث P عدد المراحل وM عدد الدفعات المصغّرة.

**السؤال 3: ما الذي يميّز ZeRO Stage 3 عن DDP التقليدي من حيث استهلاك الذاكرة، وما الثمن الذي ندفعه مقابل هذا التوفير؟**

الإجابة النموذجية: في DDP التقليدي، كل جهاز يحتفظ بنسخة كاملة ومُكرَّرة من الأوزان والتدرّجات وحالات المُحسِّن (16N بايت على كل جهاز بغض النظر عن عدد الأجهزة). في ZeRO Stage 3، تُقسَّم جميع هذه المكونات الثلاثة عبر K جهاز، بحيث يحتفظ كل جهاز بـ16N/K بايت فقط — توفير خطي تمامًا مع عدد الأجهزة. الثمن هو حمل اتصال شبكي إضافي: قبل معالجة أي طبقة، يجب جمع (All-Gather) الشريحة المفقودة من الأوزان من بقية الأجهزة مؤقتًا، ثم التخلص منها فورًا بعد الاستخدام، وبعد Backward يحدث Reduce-Scatter للتدرّجات. هذا يزيد من حركة الشبكة مقارنة بـDP العادي، لذا تبرز أهميته القصوى فقط عندما تكون الذاكرة هي القيد الفعلي وليس الشبكة.

**السؤال 4: لماذا نضع Tensor Parallelism داخل العقدة الواحدة دائمًا تقريبًا، بينما Data Parallelism يمكن أن يمتد بسهولة عبر مراكز بيانات متعددة؟**

الإجابة النموذجية: يتعلق الأمر بتكرار الاتصال الشبكي اللازم لكل نوع. TP يتطلب عملية All-Reduce أو مكافئها **عند كل طبقة تقريبًا** داخل كل تمريرة أمامية وخلفية — أي آلاف المرات في الثانية الواحدة لنموذج عميق. أي زمن استجابة إضافي ولو بسيط (ميلي ثانية واحدة) في الشبكة يتراكم بسرعة كارثية عبر هذا التكرار الهائل، لذا يُستخدم فقط عبر NVLink فائق السرعة ومنخفض زمن الاستجابة ضمن العقدة الواحدة. أما DP، فيحتاج اتصالاً (All-Reduce للتدرّجات) **مرة واحدة فقط لكل خطوة تدريب كاملة**، وهذا التكرار المنخفض يجعله يتحمّل شبكات أبطأ نسبيًا (حتى عبر مراكز بيانات مرتبطة بشبكة واسعة) دون أن يصبح عنق زجاجة خانقًا.

**السؤال 5: نموذج يتسع تقنيًا في ذاكرة جهاز واحد (مثلاً 7 مليار معامل على H100 بـ80GB)، لكن فريقك يملك 64 جهاز GPU. ما استراتيجية التوازي التي تقترحها ولماذا؟**

الإجابة النموذجية: بما أن النموذج يتسع في جهاز واحد من حيث الذاكرة، فلا حاجة إطلاقًا لـTP أو PP المعقدة. الاستراتيجية المثلى هي ببساطة Data Parallelism (عبر DDP أو FSDP بإعداد `NO_SHARD` أو `SHARD_GRAD_OP` خفيف) عبر الـ64 جهاز كاملة، مما يعطي دفعة عالمية ضخمة (Global Batch) تُسرّع التدريب بشكل شبه خطي مع عدد الأجهزة (مع تعديل مناسب لمعدل التعلم حسب قواعد Linear Scaling من Goyal et al. 2017). قد يُفضَّل استخدام FSDP بـ`SHARD_GRAD_OP` بدلاً من DDP الخام للاستفادة من بعض توفير الذاكرة الإضافي الذي يسمح بزيادة حجم الدفعة المحلية أو طول السياق، دون تحمّل التكلفة الكاملة لـ`FULL_SHARD` التي لا حاجة فعلية لها هنا.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**الهدف:** بناء محاكاة عملية صغيرة (قابلة للتشغيل على GPU واحد أو عدة GPUs محليًا) تقارن بين DDP العادي وFSDP من حيث استهلاك الذاكرة الفعلي، لتُلاحظ بنفسك الفرق الكمي الذي ناقشناه نظريًا.

```python
"""
مشروع تطبيقي: قياس ومقارنة استهلاك الذاكرة بين DDP وFSDP
على نموذج Transformer صغير قابل للتوسيع.

المطلوب إكماله:
1. بناء نموذج Transformer بحجم قابل للضبط (استخدم عدة إعدادات: صغير/متوسط/كبير)
2. تشغيل تدريب قصير (عدة خطوات) بكل من DDP وFSDP
3. تسجيل torch.cuda.max_memory_allocated() لكل إعداد
4. رسم بياني يقارن استهلاك الذاكرة مقابل حجم النموذج للطريقتين
5. تحقق تجريبيًا: عند أي حجم نموذج يصبح FSDP ضروريًا (لا يعمل DDP إطلاقًا)؟
"""

from __future__ import annotations

import torch
import torch.nn as nn


def build_scalable_transformer(
    vocab_size: int = 32_000,
    d_model: int = 1024,
    n_layers: int = 12,
    n_heads: int = 16,
) -> nn.Module:
    """TODO: استخدم MiniTransformerLM المعرّف سابقًا في هذا الفصل،
    لكن اجعل الأبعاد قابلة للضبط عبر المعاملات لتجربة أحجام مختلفة."""
    raise NotImplementedError


def measure_peak_memory_ddp(model_config: dict, world_size: int) -> float:
    """TODO: شغّل خطوة تدريب واحدة باستخدام DDP وأرجع ذروة الذاكرة بالجيجابايت.
    استخدم torch.multiprocessing.spawn كما في مثال train_ddp_worker.
    تذكّر: torch.cuda.reset_peak_memory_stats() قبل البدء،
    و torch.cuda.max_memory_allocated() بعد الانتهاء."""
    raise NotImplementedError


def measure_peak_memory_fsdp(model_config: dict, world_size: int) -> float:
    """TODO: نفس الفكرة لكن باستخدام wrap_model_with_fsdp المعرّفة سابقًا."""
    raise NotImplementedError


def run_comparison_experiment() -> None:
    """TODO: جرّب 3-4 أحجام نموذج مختلفة (مثلاً: 50M، 200M، 500M، 1B معامل)
    وسجّل ذروة الذاكرة لكل من DDP وFSDP، ثم اطبع جدول مقارنة نصي.
    سؤال تأملي: هل الفرق بين DDP وFSDP يتسع أم يضيق كلما كبر النموذج؟ لماذا؟"""
    raise NotImplementedError


if __name__ == "__main__":
    run_comparison_experiment()
```

> 🎯 **تحدٍّ إضافي (اختياري للمتقدّمين):** عدّل المشروع لإضافة محاكاة Pipeline Parallelism يدوية بسيطة (باستخدام `torch.distributed.send`/`recv` مباشرة بين عمليتين)، وقِس تجريبيًا نسبة الفقاعة الفعلية عند استخدام 1، 2، 4، 8 Micro-batches، وقارنها بالصيغة النظرية (P-1)/M التي اشتققناها في هذا الفصل.

---

## 11. 🔗 جسر للفصل التالي

لقد حللنا في هذا الفصل مشكلة **كيف** نوزّع الحسابات والذاكرة عبر مئات أو آلاف الأجهزة — لكن معرفة الأدوات الهندسية وحدها لا تكفي لإطلاق تدريب ناجح يستمر لأسابيع كاملة. ماذا لو تعطّل أحد الـ2240 جهاز GPU في اليوم الخامس عشر من تدريب استمر 30 يومًا؟ ماذا تفعل عندما تلاحظ أن دالة الخسارة (Loss) قفزت فجأة إلى قيمة NaN بعد مئة ألف خطوة من التقدّم المستقر؟ كيف تحفظ وتستعيد حالة تدريب موزّعة معقدة بكفاءة دون فقدان ساعات من العمل؟

هذه الأسئلة العملية البحتة — إدارة نقاط الحفظ (Checkpointing) على نطاق واسع، تشخيص ومعالجة Loss Spikes، واستراتيجيات Gradient Checkpointing المتقدمة للموازنة بين الذاكرة والحساب — هي بالضبط موضوع **الفصل الرابع والعشرين: حلقة Pretraining عمليًا**، حيث ننتقل من "كيف نبني البنية التحتية للتوازي" إلى "كيف نُشغّلها فعليًا بنجاح من البداية حتى النهاية دون كارثة".

---

## 12. 📚 مراجع للتعمّق

| المرجع | الموضوع |
|---|---|
| Narayanan et al., 2021 — *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* | Tensor Parallelism و3D Parallelism |
| Huang et al., 2019 — *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* | أساس Pipeline Parallelism وMicro-batching |
| Narayanan et al., 2019 — *PipeDream: Generalized Pipeline Parallelism for DNN Training* | جدولة 1F1B |
| Rajbhandari et al., 2020 — *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | ZeRO Stages 1/2/3 |
| Rajbhandari et al., 2021 — *ZeRO-Infinity: Breaking the GPU Memory Wall* | Offloading إلى CPU/NVMe |
| Zhao et al., 2023 — *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* | تطبيق FSDP في PyTorch |
| Goyal et al., 2017 — *Accurate, Large Minibatch SGD* | قواعد Linear LR Scaling مع DP |
| وثائق PyTorch الرسمية — `torch.distributed` و`torch.distributed.fsdp` | مرجع برمجي تطبيقي مباشر |

========================================================================================================

---

- **تجربة Python:** [`chapter_23.py`](../../../book_code/examples/chapters/chapter_23.py)
- **دفتر تفاعلي:** [`chapter_23.ipynb`](../../../book_code/notebooks/chapters/chapter_23.ipynb)
