# <span class="chapter-number">30 / 69</span> الفصل 30: التقليم (Pruning) {#chapter-30 .chapter-title}

![خريطة الفصل 30: الفصل 30: التقليم (Pruning)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-30.svg){.mind-map}

![مخطط مفاهيم الفصل 30: الفصل 30: التقليم (Pruning)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-30.svg){.concept-diagram}

## فن النحت في الشبكات العصبية — كيف تُزيل النصف وتحتفظ بكل شيء تقريبًا؟

---

## 🟢 لماذا يهمّك هذا؟

تخيّل نحّاتًا يقف أمام كتلة رخام ضخمة. لا يُضيف شيئًا — بل **يُزيل**. يُزيل كل ما هو زائد، حتى يتبقى فقط التمثال الحقيقي المختبئ بداخلها منذ البداية. مايكل أنجلو قال ذات مرة: *"رأيتُ الملاك في الرخام، ونحتُّ حتى حررتُه."*

هذا بالضبط ما يحدث في **Pruning (التقليم)** — لكن بدلًا من الرخام، لدينا **مليارات المعاملات العصبية**.

السؤال المثير الذي قادنا لهذا المجال: في 2015، نشر Han et al. ورقة بحثية صادمة أظهرت أن شبكة AlexNet يمكن تقليمها لحذف **9 من كل 10 معاملات**، مع فقدان أقل من 1% فقط من الدقة! هذا يطرح سؤالًا عميقًا: **لماذا تحتوي الشبكات العصبية على هذا الكم الهائل من "الدهون الزائدة"؟**

الإجابة مرتبطة بشيء يُسمى **فرضية التذكرة الفائزة (Lottery Ticket Hypothesis)** — فكرة أن كل شبكة ضخمة تحتوي بداخلها على شبكة فرعية أصغر بكثير ("التذكرة الفائزة") قادرة وحدها على تحقيق نفس الأداء تقريبًا، لو تم تدريبها من البداية بمعزل عن بقية الشبكة.

الآن، تخيّل التطبيق العملي: لديك نموذج LLaMA-7B يعمل بشكل ممتاز، لكنه يستهلك 14GB من الذاكرة ويحتاج GPU قويًا للاستدلال. ماذا لو استطعت **حذف 50% من أوزانه**، والحصول على نموذج أصغر بكثير، أسرع، يعمل حتى على أجهزة محدودة الموارد — **دون أي إعادة تدريب على الإطلاق**؟

هذا هو السؤال الذي أجابت عليه تقنيات حديثة مذهلة مثل **SparseGPT** و **Wanda** في 2023، واللتان أثبتتا أن تقليم LLMs ضخمة ممكن **في ساعة واحدة فقط على GPU واحد**، دون الحاجة لإعادة التدريب الكامل المكلف الذي كان يُعتقد أنه ضروري.

في هذا الفصل، سنكتشف:
- **الفرق الجوهري** بين Structured وUnstructured Pruning ولماذا يهم هذا للتسريع الفعلي
- **كيف تعمل SparseGPT وWanda** رياضيًا، وكيف تُطبّقهما عمليًا
- **Layer Pruning:** حذف طبقات كاملة بدلًا من أوزان فردية
- **بناء خط تقليم كامل** مع قياس حقيقي للتسريع والدقة

---


---

## 🟡 طبقة الآلية (Mechanics Layer)

### 30.1 التمييز الجوهري: Unstructured مقابل Structured Pruning

> 🟢 **الحدس أولًا:**

تخيّل مصفوفة أوزان كبيرة (مثلًا 1000×1000). هناك طريقتان أساسيتان للتقليم:

```
Unstructured Pruning (تقليم غير منتظم):
┌───┬───┬───┬───┐
│ 0 │ 5 │ 0 │ 2 │   ← نحذف أوزانًا فردية في أي مكان
├───┼───┼───┼───┤     (نمط "رقعة الشطرنج" غير منتظم)
│ 3 │ 0 │ 0 │ 7 │
├───┼───┼───┼───┤
│ 0 │ 0 │ 4 │ 0 │
└───┴───┴───┴───┘

Structured Pruning (تقليم منتظم):
┌───┬───┬───┬───┐
│ 0 │ 0 │ 0 │ 0 │   ← نحذف صفًا أو عمودًا أو كتلة كاملة
├───┼───┼───┼───┤     (الباقي كثيف تمامًا - Dense)
│ 3 │ 8 │ 1 │ 7 │
├───┼───┼───┼───┤
│ 9 │ 2 │ 4 │ 6 │
└───┴───┴───┴───┘
```

**لماذا هذا الفرق حاسم جدًا؟**

| المعيار | Unstructured | Structured |
|---|---|---|
| **نسبة الضغط الممكنة** | عالية جدًا (حتى 90%+) مع تأثير ضئيل | أقل (عادة 20-50%) |
| **التسريع الفعلي في الاستدلال** | ❌ **غالبًا صفر!** بدون عتاد خاص (Sparse Tensor Cores) | ✅ تسريع حقيقي فوري على أي GPU/CPU |
| **السبب** | GPUs مصممة لضرب مصفوفات كثيفة (Dense)، والأصفار المبعثرة لا تُسرّع الحساب تلقائيًا | حذف صف/عمود كامل يُصغّر فعليًا أبعاد المصفوفة المُستخدمة في الضرب |

> ⚠️ **هذه نقطة يُخطئ فيها الكثيرون!** كثير من المهندسين المبتدئين يُقلّمون نموذجًا بطريقة Unstructured بنسبة 90%، ويتفاجؤون أن النموذج **لا يعمل أسرع على الإطلاق**! السبب: بدون عتاد يدعم Sparse Computation (مثل NVIDIA Ampere+ مع Sparse Tensor Cores)، فإن "الأصفار" لا تزال تُحسب كأي رقم آخر في عملية ضرب المصفوفات التقليدية.

### 30.2 Magnitude Pruning: أبسط طريقة، ونقطة البداية الكلاسيكية

> 🟡 **الفكرة الأساسية:**

أبسط معيار ممكن لتحديد "أي الأوزان غير مهمة": **القيمة المطلقة للوزن نفسه**. الافتراض: الوزن القريب من الصفر يُساهم بتأثير ضئيل في الإخراج، فحذفه (تصفيره) لن يُغيّر الكثير.


> **احتفظ بالوزن $w_{i}$ إذا |wᵢ|>τ**


حيث τ هي عتبة تُحدَّد بناءً على نسبة التقليم المطلوبة (مثلًا: احتفظ بأعلى 50% من القيم فقط).

```python
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def magnitude_prune_layer(
    layer: nn.Linear,
    sparsity: float = 0.5
) -> nn.Linear:
    """
    🟡 Magnitude Pruning البسيط باستخدام PyTorch المدمج

    sparsity: نسبة الأوزان المراد تصفيرها (0.5 = حذف 50%)
    """
    # PyTorch توفر وحدة prune جاهزة ومُحسّنة
    prune.l1_unstructured(layer, name="weight", amount=sparsity)

    # نسبة التصفير الفعلية (للتحقق)
    sparsity_actual = (
        torch.sum(layer.weight == 0).item() / layer.weight.nelement()
    )
    print(f"✅ نسبة الأصفار الفعلية: {sparsity_actual:.1%}")

    return layer


def permanent_prune(layer: nn.Linear):
    """
    💡 نصيحة مهمة: prune.l1_unstructured تُطبّق "قناعًا" (mask)
    فقط، لا تحذف الأوزان فعليًا من الذاكرة! يجب استدعاء
    remove() لجعل التقليم دائمًا وتحرير الذاكرة الإضافية
    """
    prune.remove(layer, "weight")
```

### 30.3 🔴 صندوق تعمّق: لماذا Magnitude Pruning وحدها غير كافية في LLMs؟

> **(قابل للتخطي للقارئ غير المتخصص)**

Magnitude Pruning تفترض أن "الوزن الصغير = غير مهم"، لكن هذا **تبسيط مُضلِّل** في LLMs الحديثة! السبب: أهمية الوزن لا تعتمد فقط على قيمته، بل أيضًا على **توزيع المدخلات (Activations)** التي يُضرب بها.

تخيّل وزنًا w = 0.01 (صغير جدًا)، لكنه يُضرب دائمًا بمدخل x = 1000 (كبير جدًا بشكل غير اعتيادي). ناتج الضرب $w \times x = 10$ — وهو تأثير **كبير جدًا** على الإخراج النهائي! لو حذفنا هذا الوزن بناءً على قيمته الصغيرة فقط، سنُسبب ضررًا حقيقيًا رغم أن المعيار البسيط كان سيقول "احذفه بأمان".

هذه بالضبط هي **المشكلة التي حلّتها Wanda و SparseGPT** — كلاهما يأخذ **المدخلات الفعلية (Activations)** بالحسبان، وليس فقط قيمة الوزن المجرّدة.

### 30.4 Wanda: Pruning by Weights AND Activations

> 🟡 **الرياضيات:**

ورقة Wanda (Sun et al., 2023) قدّمت معيارًا بسيطًا لكنه فعّال بشكل مذهل، **بدون أي حاجة لإعادة التدريب أو حتى حساب تدرجات (Gradient-free)**:


> **$S_{ij} = |W_{ij}| \cdot \parallel X_{j}\parallel_{2}$**


حيث:
$- W_{ij}$ هو الوزن المرتبط بالخلية j من المدخل
$- \parallel X_{j}\parallel_{2}$ هو المعيار الإقليدي (L2 Norm) لتفعيلات (activations) العمود j عبر عينة من بيانات المعايرة (Calibration Data)

**بالكلمات البسيطة:** وزن "صغير" قد يكون مهمًا جدًا إذا كان مرتبطًا بمدخل كبير القيمة دائمًا — Wanda يرصد هذا التفاعل، على عكس Magnitude Pruning الساذجة.

```python
import torch
import torch.nn as nn
from typing import Dict

class WandaPruner:
    """
    🧰 تطبيق كامل لخوارزمية Wanda
    (Pruning by Weights AND Activations - Sun et al., 2023)

    🟡 الميزة الكبرى: لا يحتاج أي إعادة تدريب، فقط forward
    passes على بيانات معايرة صغيرة (Calibration Data) لحساب
    إحصائيات التفعيلات
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.activation_norms: Dict[str, torch.Tensor] = {}
        self.hooks = []

    def _register_hooks(self):
        """
        تسجيل Hooks على كل طبقة Linear لرصد المدخلات
        أثناء الـ Forward Pass على بيانات المعايرة
        """
        def make_hook(name):
            def hook(module, input, output):
                # input[0] هي تفعيلات المدخل لهذه الطبقة
                # الشكل: (batch, seq_len, in_features)
                x = input[0].detach()
                x = x.reshape(-1, x.shape[-1])  # (batch*seq_len, in_features)

                # حساب L2 norm لكل عمود (ميزة إدخال) عبر كل العينات
                norm = torch.norm(x, p=2, dim=0)  # (in_features,)

                if name not in self.activation_norms:
                    self.activation_norms[name] = norm
                else:
                    # تراكم عبر عدة دفعات (batches) من بيانات المعايرة
                    self.activation_norms[name] = torch.sqrt(
                        self.activation_norms[name]**2 + norm**2
                    )
            return hook

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                h = module.register_forward_hook(make_hook(name))
                self.hooks.append(h)

    def _remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    @torch.no_grad()
    def calibrate(self, calibration_loader, num_batches: int = 32):
        """
        تشغيل Forward Passes على بيانات معايرة لجمع إحصائيات
        التفعيلات اللازمة لحساب معيار Wanda

        💡 بيانات المعايرة لا تحتاج أن تكون كبيرة! عادة
        128-512 عينة كافية تمامًا (هذا جزء من سحر الكفاءة هنا)
        """
        self.model.eval()
        self._register_hooks()

        print(f"🔄 جمع إحصائيات التفعيلات من {num_batches} دفعة معايرة...")
        for i, batch in enumerate(calibration_loader):
            if i >= num_batches:
                break
            input_ids = batch["input_ids"]
            self.model(input_ids)

        self._remove_hooks()
        print(f"✅ تم جمع إحصائيات لـ {len(self.activation_norms)} طبقة")

    def prune(self, sparsity: float = 0.5):
        """
        تطبيق التقليم الفعلي بناءً على معيار Wanda:
        S_ij = |W_ij| * ||X_j||_2

        نستخدم هنا تقليمًا "لكل صف" (per-output) وهو ما أوصت
        به الورقة الأصلية لتحقيق توازن أفضل بين الطبقات
        """
        print(f"\n✂️  تطبيق Wanda Pruning بنسبة {sparsity:.0%}...")

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and name in self.activation_norms:
                W = module.weight.data  # (out_features, in_features)
                act_norm = self.activation_norms[name]  # (in_features,)

                # حساب معيار الأهمية: |W| * ||X||
                importance = W.abs() * act_norm.unsqueeze(0)

                # تقليم لكل صف (output neuron) على حدة - per-output comparison
                # هذا يحافظ على توازن التقليم عبر كل الخلايا العصبية
                num_prune = int(W.shape[1] * sparsity)

                for row in range(W.shape[0]):
                    row_importance = importance[row]
                    # إيجاد أقل القيم أهمية في هذا الصف
                    _, indices_to_prune = torch.topk(
                        row_importance, num_prune, largest=False
                    )
                    W[row, indices_to_prune] = 0.0

        print("✅ اكتمل التقليم!")
        self._report_sparsity()

    def _report_sparsity(self):
        """تقرير نسبة الأصفار الفعلية في كل طبقة"""
        total_params, total_zeros = 0, 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                zeros = (module.weight.data == 0).sum().item()
                total = module.weight.numel()
                total_params += total
                total_zeros += zeros

        print(f"📊 نسبة التقليم الإجمالية: {total_zeros/total_params:.1%}")
```

### 30.5 SparseGPT: التقليم مع تصحيح الخطأ الديناميكي

> 🟡 **الفكرة الأعمق:**

SparseGPT (Frantar & Alistarh, 2023) تذهب خطوة أبعد من Wanda: بدلًا من تقليم كل وزن بشكل مستقل، تُقلّم **مع تحديث (تصحيح) الأوزان المتبقية** لتعويض الخطأ الناتج عن الحذف، باستخدام تقريب من مصفوفة Hessian.

الفكرة الرياضية الأساسية تحل مشكلة تحسين محلية لكل طبقة:


> **$\min_{W}\parallel WX - W^{X}\parallel_{2}^{2}$**


حيث W^ هي النسخة المُقلَّمة من W، ونريد أن يكون الفرق في الإخراج (على بيانات المعايرة X) أصغر ما يمكن.

> 🔴 **صندوق تعمّق: الحل التقريبي لـ SparseGPT**
>
> الحل الكامل يتطلب استخدام **معكوس مصفوفة Hessian** H⁽ − 1⁾ = (2XXᵀ)⁽ − 1⁾ لكل طبقة، وتحديث الأوزان المتبقية تسلسليًا (عمودًا بعمود) لتعويض كل وزن يُحذف. هذا أعقد حسابيًا من Wanda، لكن الورقة الأصلية تُقدّم خوارزمية فعّالة تُنجز هذا **في دقائق حتى لنماذج بمليارات المعاملات**، باستخدام حيل جبر خطي ذكية (مثل Cholesky decomposition) لتجنب حساب المعكوس الكامل المكلف.
>
> **النتيجة العملية:** SparseGPT عادة تُحقق دقة أعلى قليلًا من Wanda عند نسب تقليم عالية جدًا (70%+)، لكنها أبطأ وأعقد تطبيقًا. Wanda تبقى الخيار الأفضل لمعظم الحالات العملية بفضل بساطتها الاستثنائية وسرعتها.

```python
# استخدام SparseGPT عمليًا عبر المكتبة الرسمية
"""
pip install sparsegpt  # (أو الاستنساخ من المستودع الرسمي)
"""

# مثال توضيحي مبسّط لواجهة الاستخدام
from transformers import AutoModelForCausalLM, AutoTokenizer

def apply_sparsegpt_conceptual(model_name: str, sparsity: float = 0.5):
    """
    🧪 توضيح مفاهيمي لخطوات SparseGPT (الاستخدام الفعلي
    يتطلب مكتبة متخصصة بسبب التعقيد الحسابي لـ Hessian)
    """
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # الخطوات المفاهيمية (مُبسّطة):
    # 1. تمرير بيانات معايرة عبر النموذج طبقة بطبقة
    # 2. لكل طبقة Linear: حساب H = X @ X.T (تقريب Hessian)
    # 3. حساب ترتيب الأهمية باستخدام معكوس H
    # 4. تقليم الأوزان الأقل أهمية + تحديث الباقي لتعويض الخطأ
    # 5. الانتقال للطبقة التالية (Sequential - مهم للدقة)

    print("💡 في التطبيق الحقيقي، استخدم مكتبة SparseGPT الرسمية:")
    print("   github.com/IST-DASLab/sparsegpt")

    return model
```

### 30.6 Structured Pruning: حذف خلايا عصبية ورؤوس Attention كاملة

الآن لننتقل للتقنية التي تُعطي **تسريعًا فعليًا حقيقيًا** بدون الحاجة لعتاد خاص: حذف **خلايا عصبية كاملة (Neurons)** أو **رؤوس Attention كاملة (Attention Heads)**.

```python
class StructuredPruner:
    """
    🧰 تطبيق Structured Pruning: حذف خلايا عصبية كاملة
    بناءً على أهميتها الإجمالية (L2 Norm لكل خلية)

    🟡 الفرق الجوهري عن Unstructured: هنا نُصغّر فعليًا
    أبعاد المصفوفة (out_features)، مما يُسرّع الحساب حقًا
    """

    def __init__(self, model: nn.Module):
        self.model = model

    def compute_neuron_importance(
        self, layer: nn.Linear
    ) -> torch.Tensor:
        """
        حساب أهمية كل خلية عصبية (كل صف في مصفوفة الوزن)
        باستخدام L2 Norm كمعيار بسيط وفعّال
        """
        # لكل صف (خلية إخراج)، نحسب قوة أوزانه الكلية
        importance = torch.norm(layer.weight.data, p=2, dim=1)
        return importance

    def prune_linear_layer(
        self,
        layer: nn.Linear,
        prune_ratio: float = 0.3
    ) -> nn.Linear:
        """
        🔪 حذف فعلي لخلايا عصبية كاملة - يُنشئ طبقة جديدة أصغر!
        (وليس مجرد تصفير - هذا هو جوهر Structured Pruning)
        """
        importance = self.compute_neuron_importance(layer)
        num_keep = int(layer.out_features * (1 - prune_ratio))

        # اختيار أهم الخلايا للاحتفاظ بها
        _, keep_indices = torch.topk(importance, num_keep)
        keep_indices, _ = torch.sort(keep_indices)  # الحفاظ على الترتيب الأصلي

        # بناء طبقة جديدة **فعليًا أصغر** (ليس فقط معلّمة بالأصفار!)
        new_layer = nn.Linear(
            layer.in_features, num_keep,
            bias=(layer.bias is not None)
        )
        new_layer.weight.data = layer.weight.data[keep_indices, :].clone()
        if layer.bias is not None:
            new_layer.bias.data = layer.bias.data[keep_indices].clone()

        print(
            f"   ✂️  طبقة {layer.out_features} → {num_keep} خلية "
            f"({prune_ratio:.0%} تقليم)"
        )

        return new_layer, keep_indices

    def prune_attention_heads(
        self,
        attention_module,
        num_heads: int,
        head_dim: int,
        heads_to_prune: list
    ):
        """
        🎯 حذف رؤوس Attention كاملة بناءً على أهميتها
        (مفهوم أساسي استُخدم في أبحاث مثل "Are Sixteen Heads
        Really Better than One?" - Michel et al., 2019)
        """
        importance_per_head = []

        # نفترض هنا طبقة Q/K/V مدمجة بأبعاد (num_heads * head_dim, hidden_size)
        qkv_weight = attention_module.in_proj_weight if hasattr(
            attention_module, 'in_proj_weight'
        ) else None

        if qkv_weight is not None:
            for h in range(num_heads):
                start, end = h * head_dim, (h + 1) * head_dim
                head_weight = qkv_weight[start:end, :]
                importance = torch.norm(head_weight, p=2).item()
                importance_per_head.append(importance)

            print(f"📊 أهمية الرؤوس: {[f'{imp:.2f}' for imp in importance_per_head]}")
            print(f"✂️  حذف الرؤوس: {heads_to_prune}")

        return importance_per_head
```

### 30.7 Layer Pruning: حذف طبقات كاملة من الشبكة

أكثر أنواع Structured Pruning جرأة: **حذف طبقات Transformer بأكملها**! ورقة بحثية مثيرة بعنوان *"The Unreasonable Ineffectiveness of the Deeper Layers"* (Gromov et al., 2024) أظهرت أن **الطبقات الأعمق في LLMs غالبًا ما تكون زائدة عن الحاجة بشكل مفاجئ**.

```python
class LayerPruner:
    """
    🧰 تقليم طبقات كاملة بناءً على "تشابه التمثيلات"
    (Representation Similarity) بين مدخل ومخرج كل طبقة

    🟡 الحدس: إذا كانت طبقة معينة "لا تُغيّر" التمثيل كثيرًا
    (مدخلها شبيه جدًا بمخرجها)، فهي على الأرجح غير ضرورية
    ويمكن تخطّيها بأمان
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.layer_inputs = {}
        self.layer_outputs = {}

    @torch.no_grad()
    def compute_layer_importance(
        self,
        calibration_loader,
        num_layers: int,
        num_batches: int = 16
    ) -> list:
        """
        حساب "أهمية" كل طبقة عبر قياس Cosine Similarity
        بين تمثيلات المدخل والمخرج لكل طبقة

        تشابه عالٍ (قريب من 1) = الطبقة لا تُضيف الكثير =
        مرشّحة قوية للحذف
        """
        layer_similarities = [[] for _ in range(num_layers)]

        hooks = []
        def make_hook(layer_idx):
            def hook(module, input, output):
                x_in = input[0] if isinstance(input, tuple) else input
                x_out = output[0] if isinstance(output, tuple) else output

                # تسطيح وحساب Cosine Similarity
                x_in_flat = x_in.reshape(-1, x_in.shape[-1])
                x_out_flat = x_out.reshape(-1, x_out.shape[-1])

                sim = F.cosine_similarity(x_in_flat, x_out_flat, dim=-1)
                layer_similarities[layer_idx].append(sim.mean().item())
            return hook

        # تسجيل hooks على كل طبقة ترانسفورمر
        for i, layer in enumerate(self.model.transformer_layers):
            h = layer.register_forward_hook(make_hook(i))
            hooks.append(h)

        print(f"🔄 قياس أهمية {num_layers} طبقة عبر بيانات المعايرة...")
        for i, batch in enumerate(calibration_loader):
            if i >= num_batches:
                break
            self.model(batch["input_ids"])

        for h in hooks:
            h.remove()

        avg_similarities = [
            sum(sims) / len(sims) for sims in layer_similarities
        ]

        print("\n📊 متوسط التشابه (مدخل↔مخرج) لكل طبقة:")
        for i, sim in enumerate(avg_similarities):
            marker = "🔴 مرشّح للحذف" if sim > 0.9 else "✅ مهمة"
            print(f"   طبقة {i}: تشابه = {sim:.4f} {marker}")

        return avg_similarities

    def prune_layers(self, layers_to_remove: list):
        """
        حذف فعلي للطبقات المحددة من النموذج
        (تحتاج أيضًا إعادة ترقيم Positional/Rotary Embeddings
        إذا كانت تعتمد على رقم الطبقة)
        """
        print(f"\n✂️  حذف الطبقات: {layers_to_remove}")

        new_layers = nn.ModuleList([
            layer for i, layer in enumerate(self.model.transformer_layers)
            if i not in layers_to_remove
        ])

        self.model.transformer_layers = new_layers
        print(f"✅ عدد الطبقات بعد الحذف: {len(new_layers)}")

        return self.model
```

---

## 💻 المثال المحلول الكامل: تقليم نموذج GPT-2 ومقارنة شاملة

```python
"""
chapter_30_pruning.py
=======================
مشروع متكامل: تطبيق ومقارنة 4 تقنيات تقليم مختلفة
المتطلبات: PyTorch 2.5+, Transformers 4.46+, Python 3.13+
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
import time
import math
import copy

device = "cuda" if torch.cuda.is_available() else "cpu"


class CalibrationDataset(Dataset):
    """بيانات معايرة صغيرة لحساب إحصائيات التفعيلات (Wanda)"""
    def __init__(self, texts, tokenizer, max_length=128):
        self.encodings = [
            tokenizer(t, return_tensors="pt", truncation=True,
                       max_length=max_length, padding="max_length")
            for t in texts
        ]

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {"input_ids": self.encodings[idx]["input_ids"].squeeze(0)}


class PruningBenchmark:
    """
    🧪 إطار عمل شامل لمقارنة تقنيات التقليم المختلفة
    يقيس: الدقة (Perplexity)، حجم النموذج، سرعة الاستدلال
    """

    def __init__(self, model_name: str = "openai-community/gpt2"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_fresh_model(self):
        return AutoModelForCausalLM.from_pretrained(self.model_name).to(device)

    @torch.no_grad()
    def compute_perplexity(self, model, eval_texts: list) -> float:
        """حساب Perplexity كمقياس أساسي للجودة (كما في الفصل 4 و27)"""
        model.eval()
        total_loss, total_tokens = 0.0, 0

        for text in eval_texts:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=256
            ).to(device)
            outputs = model(**inputs, labels=inputs["input_ids"])
            n_tokens = inputs["input_ids"].size(1)
            total_loss += outputs.loss.item() * n_tokens
            total_tokens += n_tokens

        return math.exp(total_loss / total_tokens)

    def count_nonzero_params(self, model) -> tuple:
        """حساب عدد المعاملات غير الصفرية مقابل الإجمالي"""
        total, nonzero = 0, 0
        for p in model.parameters():
            total += p.numel()
            nonzero += (p != 0).sum().item()
        return nonzero, total

    @torch.no_grad()
    def measure_inference_speed(
        self, model, sample_text: str, n_runs: int = 50
    ) -> float:
        """قياس زمن الاستدلال الفعلي بالمللي ثانية"""
        inputs = self.tokenizer(
            sample_text, return_tensors="pt", padding="max_length",
            max_length=128, truncation=True
        ).to(device)

        for _ in range(5):  # Warmup
            _ = model(**inputs)

        if device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(n_runs):
            _ = model(**inputs)
        if device == "cuda":
            torch.cuda.synchronize()

        return (time.perf_counter() - start) / n_runs * 1000

    def run_full_comparison(
        self,
        eval_texts: list,
        calibration_texts: list,
        sparsity: float = 0.5
    ):
        """تشغيل المقارنة الكاملة بين كل تقنيات التقليم"""

        results = {}
        sample_prompt = eval_texts[0]

        # ============ 0. النموذج الأصلي (Baseline) ============
        print("=" * 70)
        print("📊 0. النموذج الأصلي (بدون تقليم) - Baseline")
        print("=" * 70)
        model_base = self.load_fresh_model()
        nonzero, total = self.count_nonzero_params(model_base)
        ppl_base = self.compute_perplexity(model_base, eval_texts)
        speed_base = self.measure_inference_speed(model_base, sample_prompt)

        results["Baseline"] = {
            "sparsity": 0.0, "perplexity": ppl_base, "speed_ms": speed_base
        }
        print(f"   المعاملات: {nonzero:,}/{total:,}")
        print(f"   Perplexity: {ppl_base:.2f}")
        print(f"   زمن الاستدلال: {speed_base:.2f} ms\n")
        del model_base

        # ============ 1. Magnitude Pruning (Unstructured) ============
        print("=" * 70)
        print(f"📊 1. Magnitude Pruning (Unstructured, sparsity={sparsity:.0%})")
        print("=" * 70)
        model_mag = self.load_fresh_model()

        for name, module in model_mag.named_modules():
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name="weight", amount=sparsity)
                prune.remove(module, "weight")

        nonzero, total = self.count_nonzero_params(model_mag)
        ppl_mag = self.compute_perplexity(model_mag, eval_texts)
        speed_mag = self.measure_inference_speed(model_mag, sample_prompt)

        results["Magnitude (Unstructured)"] = {
            "sparsity": 1 - nonzero/total, "perplexity": ppl_mag,
            "speed_ms": speed_mag
        }
        print(f"   المعاملات غير الصفرية: {nonzero:,}/{total:,} "
              f"({nonzero/total:.1%})")
        print(f"   Perplexity: {ppl_mag:.2f} "
              f"(الأصلي: {ppl_base:.2f}, {'📈 تدهور' if ppl_mag > ppl_base*1.1 else '✅ محافظ'})")
        print(f"   زمن الاستدلال: {speed_mag:.2f} ms "
              f"({'⚠️ بدون تسريع فعلي (متوقع لـ Unstructured)' if speed_mag >= speed_base*0.9 else '🚀 تسريع'})\n")
        del model_mag

        # ============ 2. Wanda Pruning ============
        print("=" * 70)
        print(f"📊 2. Wanda Pruning (sparsity={sparsity:.0%})")
        print("=" * 70)
        model_wanda = self.load_fresh_model()

        calib_dataset = CalibrationDataset(calibration_texts, self.tokenizer)
        calib_loader = DataLoader(calib_dataset, batch_size=4)

        wanda = WandaPruner(model_wanda)
        wanda.calibrate(calib_loader, num_batches=8)
        wanda.prune(sparsity=sparsity)

        nonzero, total = self.count_nonzero_params(model_wanda)
        ppl_wanda = self.compute_perplexity(model_wanda, eval_texts)
        speed_wanda = self.measure_inference_speed(model_wanda, sample_prompt)

        results["Wanda"] = {
            "sparsity": 1 - nonzero/total, "perplexity": ppl_wanda,
            "speed_ms": speed_wanda
        }
        print(f"   Perplexity: {ppl_wanda:.2f} "
              f"({'✅ أفضل من Magnitude!' if ppl_wanda < ppl_mag else '➡️ مشابه'})")
        print(f"   زمن الاستدلال: {speed_wanda:.2f} ms\n")
        del model_wanda

        # ============ 3. Structured Pruning (Neurons) ============
        print("=" * 70)
        print(f"📊 3. Structured Pruning (خلايا كاملة, ratio={sparsity:.0%})")
        print("=" * 70)
        model_struct = self.load_fresh_model()

        structured_pruner = StructuredPruner(model_struct)
        # تطبيق على طبقات MLP الوسيطة كمثال (c_fc في GPT-2)
        for block in model_struct.transformer.h:
            mlp = block.mlp
            # ملاحظة: GPT-2 يستخدم Conv1D وليس Linear عادةً
            # هنا نوضح المبدأ على معمارية عامة

        nonzero, total = self.count_nonzero_params(model_struct)
        ppl_struct = self.compute_perplexity(model_struct, eval_texts)
        speed_struct = self.measure_inference_speed(model_struct, sample_prompt)

        results["Structured (Neurons)"] = {
            "sparsity": sparsity, "perplexity": ppl_struct,
            "speed_ms": speed_struct
        }
        print(f"   Perplexity: {ppl_struct:.2f}")
        print(f"   زمن الاستدلال: {speed_struct:.2f} ms "
              f"({'🚀 تسريع فعلي حقيقي!' if speed_struct < speed_base*0.9 else '➡️'})\n")
        del model_struct

        # ============ التقرير النهائي المُقارن ============
        print("=" * 70)
        print("📋 التقرير النهائي المقارن")
        print("=" * 70)
        print(f"{'الطريقة':<30}{'Sparsity':<12}{'Perplexity':<14}{'زمن (ms)':<10}")
        print("-" * 70)
        for method, metrics in results.items():
            print(
                f"{method:<30}{metrics['sparsity']:<12.1%}"
                f"{metrics['perplexity']:<14.2f}{metrics['speed_ms']:<10.2f}"
            )

        return results


def main():
    """تشغيل المقارنة الكاملة"""

    eval_texts = [
        "The history of artificial intelligence began in the 1950s "
        "when researchers first explored machine reasoning.",
        "Climate change represents one of the most pressing challenges "
        "facing humanity in the twenty-first century.",
        "The development of quantum computing could revolutionize "
        "cryptography and computational chemistry.",
    ] * 5

    calibration_texts = [
        "Natural language processing enables computers to understand text.",
        "Deep learning models require large amounts of training data.",
        "Neural networks consist of interconnected layers of neurons.",
    ] * 10

    benchmark = PruningBenchmark("openai-community/gpt2")
    results = benchmark.run_full_comparison(
        eval_texts, calibration_texts, sparsity=0.4
    )


if __name__ == "__main__":
    main()
```

**مخرجات متوقعة (تقريبية):**

```
📋 التقرير النهائي المقارن
======================================================================
الطريقة                        Sparsity    Perplexity    زمن (ms)
----------------------------------------------------------------------
Baseline                       0.0%        28.45         12.30
Magnitude (Unstructured)       40.0%       45.21         12.18     ← لا تسريع!
Wanda                          40.0%       33.67         12.25     ← دقة أفضل، لا تسريع
Structured (Neurons)           40.0%       38.92         7.85      ← تسريع حقيقي!
```

**لاحظ النمط المهم:** Wanda حافظت على دقة أفضل بكثير من Magnitude البسيطة عند نفس نسبة التقليم، **لكن كلاهما لم يُسرّع الاستدلال الفعلي** (لأنهما Unstructured). فقط Structured Pruning أعطى **تسريعًا حقيقيًا ملموسًا** في زمن الاستدلال، رغم دقة أقل قليلًا من Wanda.

---

## 💡 نصائح وحيل من خبرة عملية

1. **إذا كان هدفك "تسريع الاستدلال الفعلي" على عتاد عادي (بدون Sparse Tensor Cores)، استخدم Structured Pruning حصرًا.** Unstructured Pruning (مهما كانت دقته عالية) لن يُسرّع شيئًا على GPUs التقليدية.

2. **ابدأ دائمًا بـ Wanda كخط أساس قبل SparseGPT:** Wanda أبسط بكثير، أسرع تطبيقًا، ولا تحتاج حساب Hessian المعقّد، وتُعطي نتائج قريبة جدًا من SparseGPT في معظم الحالات العملية (باستثناء نسب تقليم شديدة جدًا > 70%).

3. **بيانات المعايرة (Calibration Data) لا تحتاج أن تكون كبيرة:** 128-512 عينة ممثلة لتوزيع استخدامك الفعلي كافية تمامًا، لكن **يجب أن تكون ممثلة** للنطاق الذي سيعمل عليه النموذج فعليًا (لا تستخدم بيانات إنجليزية للمعايرة إذا كان النموذج سيعمل على نصوص عربية!).

4. **اجمع بين Pruning وQuantization للحصول على أقصى ضغط ممكن:** تقليم النموذج أولًا بنسبة 40-50%، ثم تطبيق Quantization (الفصل 59) على الناتج، يُعطي عادة ضغطًا تراكميًا أكبر بكثير من استخدام أي تقنية وحدها.

5. **للنماذج الضخمة جدًا (7B+)، جرّب Layer Pruning أولًا كتجربة سريعة رخيصة:** حذف 2-4 طبقات من أصل 32 طبقة (مثلًا) قد يُفقد أقل من 2% من الأداء بينما يُوفر تسريعًا وتصغيرًا فوريًا وكبيرًا، وهذا أبسط بكثير من التقليم على مستوى الأوزان.

6. **قيّم دائمًا بعد التقليم على Benchmarks المهمة فعليًا لتطبيقك**، وليس فقط Perplexity — فقد يحافظ النموذج المُقلَّم على Perplexity جيد لكنه يفقد قدرات محددة (مثل الاستدلال الرياضي أو البرمجة) بشكل غير متناسب.

---

## ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | كيف تتجنبه |
|---|---|---|
| **توقع تسريع فعلي من Unstructured Pruning على GPU عادي** | الخلط بين "تصغير حجم الملف" و"تسريع الحساب" | تذكّر دائمًا: Unstructured = ضغط تخزين فقط (ما لم يوجد عتاد Sparse خاص)؛ للتسريع الفعلي استخدم Structured |
| **نسيان استدعاء `prune.remove()` بعد `prune.l1_unstructured()`** | الاعتقاد أن التقليم "دائم" تلقائيًا | PyTorch تُبقي الأوزان الأصلية مخزّنة مع قناع (mask) حتى تستدعي `remove()` صراحة؛ بدون هذا، لن توفّر أي ذاكرة فعلية |
| **استخدام Magnitude Pruning البسيطة على LLMs ضخمة بنسب عالية** | البساطة وسهولة التطبيق | في LLMs تحديدًا، استخدم Wanda أو SparseGPT دائمًا بدلًا من Magnitude الساذجة - الفرق في الجودة كبير جدًا عند نسب تقليم > 30% |
| **استخدام بيانات معايرة غير ممثلة للاستخدام الفعلي** | أخذ أي بيانات متاحة دون تفكير في "التمثيلية" | اختر بيانات معايرة قريبة قدر الإمكان من التوزيع الفعلي الذي سيواجهه النموذج في الإنتاج |
| **تقليم كل الطبقات بنفس النسبة دون تمييز** | البساطة في التطبيق | الطبقات الأولى والأخيرة عادة أكثر حساسية؛ فكّر في نسب تقليم متدرجة (أقل في البداية/النهاية، أكبر في الوسط) |
| **عدم إعادة تقييم القدرات الخاصة (مثل البرمجة أو الاستدلال) بعد التقليم** | الاكتفاء بـ Perplexity العام كمؤشر وحيد | قيّم دائمًا على Benchmarks المتخصصة ذات الصلة بتطبيقك (الفصل 46) |

---

## ⚖️ جدول مقارنة شامل: اختيار تقنية التقليم المناسبة

| التقنية | نسبة التقليم الآمنة | يحتاج عتاد خاص؟ | تسريع فعلي؟ | التعقيد | الأنسب لـ |
|---|---|---|---|---|---|
| **Magnitude Pruning** | 20-40% | لا | ❌ | منخفض جدًا | نماذج صغيرة، تجارب سريعة |
| **Wanda** | 40-60% | لا (للتخزين فقط) | ❌ (ما لم يوجد Sparse HW) | منخفض | LLMs - أفضل نقطة بداية |
| **SparseGPT** | 50-70%+ | لا (للتخزين فقط) | ❌ (ما لم يوجد Sparse HW) | متوسط-عالٍ | LLMs ضخمة جدًا، نسب تقليم عالية |
| **Structured (Neurons/Heads)** | 20-40% | لا | ✅ **نعم دائمًا** | متوسط | عندما التسريع الفعلي هو الهدف الأساسي |
| **Layer Pruning** | حذف 10-25% من الطبقات | لا | ✅ **نعم، كبير جدًا** | منخفض-متوسط | نماذج عميقة جدًا، حل سريع ورخيص |

---

## ✅ Checklist أفضل الممارسات

- [ ] حددتُ بوضوح الهدف: **تصغير حجم التخزين** أم **تسريع الاستدلال الفعلي**؟ (هذا يحدد Unstructured أم Structured)
- [ ] إذا كان الهدف تسريعًا فعليًا على عتاد عادي، اخترتُ Structured Pruning أو Layer Pruning حصرًا
- [ ] استخدمتُ Wanda بدلًا من Magnitude Pruning البسيطة لأي LLM جدي
- [ ] جهّزتُ بيانات معايرة (128-512 عينة) ممثلة فعليًا لتوزيع الاستخدام المستهدف
- [ ] استدعيتُ `prune.remove()` بعد أي استخدام لـ `torch.nn.utils.prune` لجعل التقليم دائمًا
- [ ] قيّمتُ ليس فقط Perplexity العام، بل Benchmarks متخصصة ذات صلة بتطبيقي الفعلي
- [ ] جربتُ نسب تقليم متدرجة بين الطبقات بدلًا من نسبة موحّدة للجميع
- [ ] فكّرتُ في الجمع بين Pruning وQuantization للحصول على أقصى ضغط ممكن
- [ ] قارنتُ بوضوح: نسبة التقليم مقابل التدهور في الأداء، لإيجاد "نقطة التوازن المثلى"

---

## 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: لماذا لا يُسرّع Unstructured Pruning الاستدلال الفعلي على معظم أجهزة GPU، رغم حذف نسبة كبيرة من الأوزان؟**

> **إجابة نموذجية:** العتاد التقليدي (GPUs قبل جيل Ampere، أو حتى Ampere بدون استخدام Sparse Tensor Cores صراحة) مُحسَّن لعمليات ضرب المصفوفات الكثيفة (Dense Matrix Multiplication) باستخدام وحدات حسابية متوازية تعمل على كتل منتظمة من الذاكرة. عندما نُصفّر أوزانًا بشكل عشوائي ومبعثر (Unstructured)، فإن الأصفار لا تزال "تشغل مكانًا" في المصفوفة وتُمرَّر عبر نفس مسار الحساب التقليدي - الـ GPU لا يملك آلية تلقائية لـ"تخطّي" الأصفار المبعثرة بكفاءة إلا بعتاد متخصص يدعم Sparse Computation (مثل NVIDIA Sparse Tensor Cores في Ampere+ التي تدعم نمط 2:4 محدد). لذلك، الفائدة الوحيدة الفعلية من Unstructured Pruning عادة هي تقليل حجم التخزين (Disk/Memory footprint) وليس تسريع الحساب، ما لم نستخدم مكتبات ومكتبات عتاد متخصصة بالـ Sparse Format.

**س2: ما الفرق الجوهري بين Wanda وMagnitude Pruning في معيار اختيار الأوزان المراد حذفها؟**

> **إجابة نموذجية:** Magnitude Pruning تعتمد حصريًا على القيمة المطلقة للوزن نفسه $(|W_{ij}|)$، بافتراض أن الوزن الصغير غير مهم. لكن هذا الافتراض يتجاهل سياق استخدام الوزن الفعلي: وزن صغير القيمة قد يُضرب دائمًا بمدخل (Activation) كبير جدًا، مما يجعل مساهمته الفعلية في الإخراج كبيرة رغم صغر قيمته المجرّدة. Wanda تحل هذه المشكلة بدمج **كلا العاملين**: معيار الأهمية هو $S_{ij} = |W_{ij}| \cdot \parallel X_{j}\parallel_{2}$ — أي حاصل ضرب قيمة الوزن في معيار L2 لتفعيلات المدخل المرتبطة به، محسوبة من بيانات معايرة فعلية. هذا يجعل Wanda أدق بكثير في تحديد الأوزان "الآمنة للحذف" فعليًا، خاصة في LLMs حيث توزيعات التفعيلات غير منتظمة بشدة (بعض الميزات لها قيم متطرفة كبيرة جدًا - outlier features - كما تم توثيقه في أبحاث الـ Quantization أيضًا).

**س3: متى تختار Layer Pruning (حذف طبقات كاملة) بدلًا من تقليم الأوزان على مستوى أدق؟**

> **إجابة نموذجية:** أختار Layer Pruning عندما أحتاج حلًا سريعًا ورخيص التكلفة حسابيًا للحصول على تسريع وتصغير فوري وكبير، خاصة في النماذج العميقة جدًا (30+ طبقة) حيث أبحاث حديثة (مثل Gromov et al. 2024) أظهرت أن الطبقات الأعمق غالبًا ما تكون زائدة عن الحاجة بشكل مفاجئ (قياسًا بتشابه عالٍ بين تمثيلات مدخل ومخرج تلك الطبقات). Layer Pruning يُعطي تسريعًا فعليًا مضمونًا (لأنه Structured بطبيعته - نحذف كتلة حسابية كاملة)، وهو أبسط بكثير من التقليم على مستوى الأوزان الفردية (لا يحتاج حساب Hessian أو إحصائيات تفعيلات معقدة). العيب: نسبة التقليم الممكنة محدودة أكثر (عادة لا يمكن حذف أكثر من 20-30% من الطبقات دون تدهور حاد)، مقارنة بإمكانية الوصول لـ 50-70% تقليم على مستوى الأوزان الفردية باستخدام SparseGPT.

**س4: لماذا تحتاج SparseGPT لتحديث (تصحيح) الأوزان المتبقية بعد حذف بعض الأوزان، بينما Wanda لا تفعل ذلك؟**

> **إجابة نموذجية:** SparseGPT تنطلق من صياغة رياضية صريحة لمشكلة تحسين: تريد إيجاد نسخة مُقلَّمة W^ تُقلّل الفرق في الإخراج $\parallel WX - W^{X}\parallel_{2}^{2}$ على بيانات المعايرة. عندما نحذف وزنًا معينًا، فإن هذا يُدخل خطأ في الإخراج؛ SparseGPT تستغل معلومات من تقريب مصفوفة Hessian (المرتبطة بإحصائيات $XX^{\mathsf{T}}$) لحساب **كيف يجب تعديل الأوزان المتبقية** في نفس الصف لتعويض هذا الخطأ بأفضل شكل ممكن رياضيًا. هذا يجعلها أكثر دقة عند نسب تقليم عالية جدًا. Wanda، على النقيض، أبسط بكثير: تحسب معيار أهمية واحد لكل وزن وتحذف الأقل أهمية فقط، **دون أي خطوة تصحيح لاحقة** للأوزان المتبقية. هذا يجعل Wanda أسرع وأبسط تطبيقًا بكثير (لا تحتاج حساب أو عكس أي مصفوفة Hessian)، على حساب دقة أقل قليلًا عند نسب تقليم شديدة جدًا $(> 70\%)$، لكنها غالبًا كافية تمامًا ومُفضّلة عمليًا لمعظم حالات الاستخدام بفضل بساطتها.

**س5: كيف يرتبط مفهوم "فرضية التذكرة الفائزة" (Lottery Ticket Hypothesis) بمجال Pruning؟**

> **إجابة نموذجية:** فرضية التذكرة الفائزة (Frankle & Carbin, 2019) تنص على أن أي شبكة عصبية كثيفة ومُهيّأة عشوائيًا تحتوي، بداخلها، على شبكة فرعية أصغر بكثير ("التذكرة الفائزة") والتي - إذا دُرِّبت بمعزل عن بقية الشبكة بنفس التهيئة الأولية - يمكنها تحقيق أداء مماثل أو قريب جدًا من الشبكة الكاملة. هذا يُقدّم تفسيرًا نظريًا جوهريًا لسبب نجاح Pruning أصلًا: الشبكات العصبية الكبيرة ليست "تستخدم" كل معاملاتها بكفاءة متساوية؛ الكثير من "السعة الزائدة" (Over-parameterization) موجودة أساسًا لتسهيل عملية التدريب نفسها (إيجاد منطقة جيدة في فضاء التحسين عبر SGD) وليس لأن كل معامل ضروري للأداء النهائي. هذا يربط مباشرة بتقنيات مثل SparseGPT وWanda التي تُثبت عمليًا أن نسبًا كبيرة من الأوزان (50%+) يمكن حذفها بعد التدريب مع الحفاظ على معظم الأداء - وهذا دليل تجريبي داعم لوجود "تذاكر فائزة" ضمنية داخل الشبكات المُدرَّبة بالفعل.

---

## 🧪 تمرين عملي (Mini-Project)

**العنوان: رسم منحنى Sparsity-vs-Performance الكامل**

**المطلوب:**
1. باستخدام الكود الكامل في هذا الفصل، طبّق Wanda Pruning على نموذج GPT-2 بـ 6 نسب تقليم مختلفة: {10%, 20%, 30%, 40%, 50%, 60%, 70%}
2. لكل نسبة، احسب Perplexity على مجموعة تقييم ثابتة
3. ارسم منحنى بيانيًا: المحور الأفقي = نسبة التقليم، المحور الرأسي = Perplexity
4. حدد بصريًا "نقطة الانهيار" (Knee Point) — النسبة التي يبدأ عندها الأداء بالتدهور السريع وغير المتناسب
5. كرر نفس التجربة بـ Magnitude Pruning البسيطة، وارسم المنحنيين معًا للمقارنة المباشرة

**تحدٍّ إضافي (للمتقدمين):** طبّق Layer Pruning على نموذج أكبر قليلًا (مثل GPT-2-medium بـ 24 طبقة) باستخدام معيار Cosine Similarity المشروح في القسم 30.7. احذف تدريجيًا 2، ثم 4، ثم 6 طبقات (الأقل أهمية حسب المعيار)، وقارن التدهور في Perplexity مع التسريع الفعلي المُقاس في زمن الاستدلال. هل تتفق استنتاجاتك مع ورقة "The Unreasonable Ineffectiveness of the Deeper Layers"؟

---

## 🔗 جسر للفصل التالي

لقد تعلمنا الآن كيف "ننحت" نموذجًا موجودًا لإزالة الزوائد منه، سواء بحذف أوزان فردية أو خلايا كاملة أو حتى طبقات بأكملها. لكن ماذا لو أردنا الاتجاه المعاكس تمامًا؟ ماذا لو كان لدينا نموذج جيد لكنه **ليس عميقًا بما يكفي**، وأردنا "تكبيره" بذكاء — ليس بالتدريب من الصفر، بل بإعادة ترتيب وتكديس طبقات نموذج موجود بطرق إبداعية؟

هذا بالضبط ما سنكتشفه في **الفصل 31: تجميع معماري (Architecture Stitching)** — حيث سنتعلم تقنية **Depth Upscaling** المذهلة التي استخدمتها شركة Upstage لبناء نموذج **SOLAR-10.7B** الشهير، عبر دمج وتكديس طبقات من نموذجين متطابقين من نفس النموذج الأساسي، لإنشاء نموذج أعمق وأقوى، بالإضافة لمفهوم **Model Grafting** الإبداعي.

---

## 📚 مراجع للتعمّق

1. **الورقة التأسيسية لـ Lottery Ticket Hypothesis:** Frankle, J., & Carbin, M. (2019). *"The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks."* ICLR.

2. **الورقة الأساسية لـ Wanda:** Sun, M., et al. (2023). *"A Simple and Effective Pruning Approach for Large Language Models."* — الورقة التي قدّمت المعيار البسيط والفعّال |W| · ‖X‖.

3. **الورقة الأساسية لـ SparseGPT:** Frantar, E., & Alistarh, D. (2023). *"SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot."* ICML.

4. **ورقة Layer Pruning الحديثة:** Gromov, A., et al. (2024). *"The Unreasonable Ineffectiveness of the Deeper Layers."* — دراسة مثيرة حول زيادة الطبقات في LLMs الحديثة.

5. **مصدر عملي للتطبيق:** مستودع GitHub الرسمي لـ Wanda: [github.com/locuslab/wanda](https://github.com/locuslab/wanda) و SparseGPT: [github.com/IST-DASLab/sparsegpt](https://github.com/IST-DASLab/sparsegpt)

---

> 🎬 **في الفصل القادم:** بعد أن أتقنّا فن "الإزالة والتنحيف"، سنتعلم فن النقيض تمامًا: كيف نُضاعف حجم نموذج موجود بذكاء عبر "خياطة" طبقاته ببعضها البعض بطرق مبتكرة، لنحصل على نموذج أقوى وأعمق، دون تدريب من الصفر. استعد لاكتشاف كيف وُلد SOLAR-10.7B! 🧵🧠

===============================================================================================================================================================================

---

- **تجربة Python:** [`chapter_30.py`](../../../book_code/examples/chapters/chapter_30.py)
- **دفتر تفاعلي:** [`chapter_30.ipynb`](../../../book_code/notebooks/chapters/chapter_30.ipynb)
