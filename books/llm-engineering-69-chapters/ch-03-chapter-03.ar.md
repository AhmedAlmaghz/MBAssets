# <span class="chapter-number">03 / 69</span> الفصل الثالث: Backpropagation والتحسين (Optimization) {#chapter-03 .chapter-title}

![خريطة الفصل 03: الفصل الثالث: Backpropagation والتحسين (Optimization)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-03.svg){.mind-map}

![مخطط مفاهيم الفصل 03: الفصل الثالث: Backpropagation والتحسين (Optimization)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-03.svg){.concept-diagram}

## من "الشبكة تتعلم" إلى "كيف بالضبط تتعلم؟"

---

## 1. 🟢 لماذا يهمّك هذا؟

في الفصل السابق بنينا شبكة MLP حلّت مسألة XOR، وقلنا بشكل عابر: "الشبكة تتدرب عبر تعديل الأوزان بالتدريج حتى يقل الخطأ". لكن توقّف لحظة واسأل نفسك بصدق:

> عندما تكتب `loss.backward()` في PyTorch، **ماذا يحدث فعليًا داخل تلك الخطوة الواحدة؟**

ثم اسأل سؤالًا أعمق:

> لماذا لا نستخدم ببساطة *أكبر خطوة ممكنة* نحو الانحدار لنصل إلى الحل أسرع؟ ولماذا تفشل بعض الشبكات في التعلّم كليًا رغم أن الكود "صحيح" ولا يحتوي أخطاء برمجية؟

هذان السؤالان هما جوهر هذا الفصل. ستكتشف أن:

- **Backpropagation** ليست خوارزمية تعلّم بحد ذاتها، بل هي ببساطة **تطبيق ذكي ومنظّم لقاعدة السلسلة (Chain Rule)** على رسم حسابي ضخم، بحيث نحسب كل التدرجات (Gradients) بعملية واحدة بدل ملايين العمليات المكررة.
- **التحسين (Optimization)** هو فن اختيار *حجم واتجاه* كل خطوة تعلّم، وفشل 90% من مشاكل "النموذج لا يتعلم" يعود لاختيارات خاطئة هنا: معدل تعلم غير مناسب، تدرجات متفجرة، أو عدم جدولة صحيحة لمعدل التعلم.

بدون إتقان هذا الفصل، ستبقى تتعامل مع PyTorch كـ"صندوق أسود سحري". وبعد هذا الفصل، ستكون قادرًا على **تصحيح أعطال التدريب (Debugging Training)** باحترافية — وهي من أهم المهارات التي تُميّز مهندس LLM محترف عن مستخدم عادي لمكتبة.

---


---

## 3. 🟡 الشرح المتدرّج: من الحدس إلى الكود

### 3.1 الحدس أولًا: لماذا نحتاج Backpropagation أصلًا؟

تخيّل شبكة بها مليون وزن (Weight). لكل وزن، نحتاج أن نعرف: **"إذا غيّرت هذا الوزن بمقدار صغير جدًا، كم سيتغيّر الخطأ (Loss)؟"** هذا هو بالضبط تعريف المشتقة الجزئية $\partial L/\partial w$.

السؤال الحقيقي هو: هل نحسب هذا السؤال مليون مرة بشكل منفصل (بطيء جدًا، O(مليون × تكلفة Forward Pass))، أم نجد طريقة أذكى؟

الجواب: **نعم توجد طريقة أذكى**، وهي الملاحظة التالية — الأوزان القريبة من المخرجات (الطبقات الأخيرة) "تشارك" في حساباتها مع الأوزان الأعمق (الطبقات الأولى) عبر نفس المسار الحسابي. فبدلًا من إعادة حساب كل شيء من الصفر لكل وزن، يمكننا **حساب التدرج مرة واحدة من المخرجات إلى المدخلات**، ونعيد استخدام النتائج الوسيطة. هذه هي الفكرة الكاملة وراء Backpropagation: **ديناميكية برمجية (Dynamic Programming) مطبّقة على قاعدة السلسلة**.

### 3.2 قاعدة السلسلة (Chain Rule) — حجر الأساس

إذا كان $y = f(g(x))$، فإن:

```
dy/dx = dy/dg · dg/dx
```

في شبكة عصبية، لدينا سلسلة طويلة من التراكيب: $L = Loss(Output(...(Layer2(Layer1(x)))))$. قاعدة السلسلة تمتد بشكل طبيعي:

```
∂L/∂W1 = ∂L/∂Output · ∂Output/∂Layer2 · ∂Layer2/∂Layer1 · ∂Layer1/∂W1
```

لاحظ أن الحد الأول `∂L/∂Output` نحسبه أولًا (من الأمام)، ثم "نمرره للخلف" مضروبًا في كل حد تالٍ. هذا بالضبط معنى كلمة **Back**-propagation: ننتشر بالتدرج من نهاية الشبكة إلى بدايتها.

### 3.3 الرسم الحسابي (Computational Graph)

كل عملية حسابية (جمع، ضرب، `matmul`، `sigmoid`...) هي **عقدة (Node)** في رسم بياني موجّه بلا دورات (DAG). PyTorch يبني هذا الرسم تلقائيًا أثناء الـ Forward Pass (يُسمى هذا **Define-by-Run** أو **Tape-based Autograd**)، ثم يمشي عكسيًا فوقه لحساب كل التدرجات.

```
x ──┐
    ├─[matmul]── z1 ──[+ b1]── a1 ──[ReLU]── h1 ──[matmul]── z2 ──[+ b2]── ŷ ──[CE Loss]── L
W1 ─┘                    │                              │
                        b1 (param)                    W2, b2 (params)
```

عند استدعاء `L.backward()`، يمشي PyTorch من `L` يسارًا، محسوبًا `∂L/∂node` لكل عقدة، مستخدمًا قاعدة السلسلة محليًا في كل عقدة (كل عملية "تعرف" كيف تفاضل نفسها — تسمى `grad_fn`).

### 3.4 دعنا نشتق Backprop يدويًا لشبكة بطبقتين (كما في الفصل 2)

لنفترض شبكة بسيطة:

```
z1 = X·W1 + b1
a1 = ReLU(z1)
z2 = a1·W2 + b2
ŷ  = softmax(z2)
L  = CrossEntropy(ŷ, y)
```

**الخطوة 1 — تدرج طبقة الخرج (مجتمعة بشكل جميل رياضيًا):**

من أجمل النتائج في Deep Learning: عندما نجمع بين Softmax و Cross-Entropy، فإن التدرج بالنسبة لمدخلات Softmax (أي z2) يُبسَّط إلى معادلة أنيقة جدًا:

```
∂L/∂z2 = ŷ - y_onehot
```

هذا تبسيط هائل — بدل اشتقاق Softmax ثم Cross-Entropy بشكل منفصل (وهو معقّد لأن Softmax تعتمد على كل العناصر)، نحصل على الفرق البسيط بين التوقع والحقيقة مباشرة.

**الخطوة 2 — الانتشار للخلف عبر الطبقة الثانية:**

```
∂L/∂W2 = a1ᵀ · ∂L/∂z2
∂L/∂b2 = Σ ∂L/∂z2   (على محور الدفعة Batch)
∂L/∂a1 = ∂L/∂z2 · W2ᵀ
```

**الخطوة 3 — عبور دالة ReLU:**

```
∂L/∂z1 = ∂L/∂a1 ⊙ 1[z1 > 0]
```

(رمز ⊙ يعني الضرب عنصرًا بعنصر، و $1[z1>0]$ قناع ثنائي: 1 حيث z1 موجب، 0 حيث سالب أو صفر — هذا الاشتقاق البسيط لـ ReLU هو أحد أسباب شهرتها).

**الخطوة 4 — الطبقة الأولى:**

```
∂L/∂W1 = Xᵀ · ∂L/∂z1
∂L/∂b1 = Σ ∂L/∂z1
```

والآن دعنا نُترجم هذا حرفيًا إلى كود — أولًا **يدويًا بدون autograd** لنفهم الآلية تمامًا، ثم نقارنها بـ PyTorch autograd للتأكد من تطابق النتائج.

```python
"""
backprop_manual.py
تطبيق يدوي كامل لـ Forward + Backward Pass لشبكة MLP بطبقتين،
ثم التحقق من صحته مقابل torch.autograd.
Python 3.13+ | NumPy فقط للجزء اليدوي، ثم PyTorch للمقارنة.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

rng = np.random.default_rng(seed=42)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def softmax(z: np.ndarray) -> np.ndarray:
    z_shifted = z - z.max(axis=1, keepdims=True)  # استقرار عددي
    exp_z = np.exp(z_shifted)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def cross_entropy(y_pred: np.ndarray, y_true_idx: np.ndarray) -> float:
    n = y_pred.shape[0]
    log_likelihood = -np.log(y_pred[np.arange(n), y_true_idx] + 1e-12)
    return float(log_likelihood.mean())


def manual_forward_backward(
    x: np.ndarray,
    y_idx: np.ndarray,
    w1: np.ndarray, b1: np.ndarray,
    w2: np.ndarray, b2: np.ndarray,
) -> dict[str, np.ndarray]:
    n = x.shape[0]
    num_classes = w2.shape[1]

    # ---------- Forward Pass ----------
    z1 = x @ w1 + b1
    a1 = relu(z1)
    z2 = a1 @ w2 + b2
    y_hat = softmax(z2)
    loss = cross_entropy(y_hat, y_idx)

    # ---------- Backward Pass (يدويًا، بقاعدة السلسلة) ----------
    y_onehot = np.zeros_like(y_hat)
    y_onehot[np.arange(n), y_idx] = 1.0

    d_z2 = (y_hat - y_onehot) / n          # الصيغة الأنيقة Softmax+CE
    d_w2 = a1.T @ d_z2
    d_b2 = d_z2.sum(axis=0)
    d_a1 = d_z2 @ w2.T
    d_z1 = d_a1 * (z1 > 0).astype(np.float64)   # اشتقاق ReLU
    d_w1 = x.T @ d_z1
    d_b1 = d_z1.sum(axis=0)

    return {
        "loss": np.array(loss),
        "d_w1": d_w1, "d_b1": d_b1,
        "d_w2": d_w2, "d_b2": d_b2,
    }


def torch_forward_backward(
    x: np.ndarray, y_idx: np.ndarray,
    w1: np.ndarray, b1: np.ndarray,
    w2: np.ndarray, b2: np.ndarray,
) -> dict[str, torch.Tensor]:
    x_t = torch.tensor(x, dtype=torch.float64)
    y_t = torch.tensor(y_idx, dtype=torch.long)
    w1_t = torch.tensor(w1, dtype=torch.float64, requires_grad=True)
    b1_t = torch.tensor(b1, dtype=torch.float64, requires_grad=True)
    w2_t = torch.tensor(w2, dtype=torch.float64, requires_grad=True)
    b2_t = torch.tensor(b2, dtype=torch.float64, requires_grad=True)

    z1 = x_t @ w1_t + b1_t
    a1 = torch.relu(z1)
    z2 = a1 @ w2_t + b2_t
    loss = F.cross_entropy(z2, y_t)   # يطبّق log-softmax + NLL داخليًا
    loss.backward()

    return {
        "loss": loss.detach(),
        "d_w1": w1_t.grad, "d_b1": b1_t.grad,
        "d_w2": w2_t.grad, "d_b2": b2_t.grad,
    }


if __name__ == "__main__":
    n_samples, in_dim, hidden_dim, out_dim = 8, 4, 5, 3
    x = rng.normal(size=(n_samples, in_dim))
    y_idx = rng.integers(0, out_dim, size=n_samples)
    w1 = rng.normal(scale=0.1, size=(in_dim, hidden_dim))
    b1 = np.zeros(hidden_dim)
    w2 = rng.normal(scale=0.1, size=(hidden_dim, out_dim))
    b2 = np.zeros(out_dim)

    manual = manual_forward_backward(x, y_idx, w1, b1, w2, b2)
    auto = torch_forward_backward(x, y_idx, w1, b1, w2, b2)

    print(f"Loss (يدوي)   : {manual['loss']:.6f}")
    print(f"Loss (PyTorch): {auto['loss'].item():.6f}")

    for name in ["d_w1", "d_b1", "d_w2", "d_b2"]:
        diff = np.abs(manual[name] - auto[name].numpy()).max()
        print(f"أقصى فرق في {name}: {diff:.2e}")
```

**الناتج المتوقع:** الخسارة متطابقة، وأقصى فرق في كل تدرج أقل من `1e-10` (فروقات عددية فقط بسبب الدقة العائمة). هذا **تمرين تحقّق (Gradient Check)** حقيقي — وهي تقنية أساسية سنعود إليها في صندوق التعمّق.

> 🔴 **صندوق التعمّق: Gradient Checking بالطريقة العددية**
>
> كيف تتأكد أن اشتقاقك التحليلي (Analytical Gradient) صحيح دون مقارنته بـ PyTorch؟ تستخدم **الفرق المركزي المحدود (Centered Finite Difference)**:
> ```
> ∂L/∂w ≈ [L(w + ε) − L(w − ε)] / (2ε)
> ```
> مع $\varepsilon \approx 1e-5$ عادة. إذا كان الفرق النسبي بين القيمة التحليلية والعددية أقل من `1e-7`، فاشتقاقك صحيح على الأرجح. هذه الطريقة بطيئة جدًا (تحتاج تمريرتين Forward لكل وزن) لذا **لا تُستخدم في التدريب الفعلي أبدًا**، لكنها أداة تصحيح أخطاء لا تُقدّر بثمن عند بناء طبقات مخصصة (Custom Layers) جديدة.

### 3.5 الآن: التحسين (Optimization) — ماذا نفعل بالتدرج بعد حسابه؟

بعد حساب `∂L/∂w` لكل وزن، السؤال التالي: **كيف نُحدّث الوزن؟** هذا هو دور الـ **Optimizer**. دعنا نبني فهمنا تصاعديًا.

#### أ) Gradient Descent البسيط (Vanilla SGD)

```
w ← w − η · ∂L/∂w
```

حيث `η` (إيتا) هو **معدل التعلم (Learning Rate)**. تخيّل نفسك تنزل جبلًا في الضباب الكثيف، لا ترى القمة ولا القاع، فقط تشعر بميل الأرض تحت قدميك (التدرج) وتخطو خطوة في اتجاه الانحدار الأشد. حجم الخطوة هو `η`.

**لماذا تفشل هذه الطريقة البسيطة أحيانًا؟**
- إذا كان `η` كبيرًا جدًا: تتخطى القاع ذهابًا وإيابًا (Oscillation) وقد تتباعد (Diverge).
- إذا كان `η` صغيرًا جدًا: التقارب بطيء جدًا، وقد تعلق في **سهل مستوٍ (Plateau)** أو **نقطة سرج (Saddle Point)** لفترة طويلة جدًا.
- في الأسطح غير المتناظرة (التي تنحدر بشدة في اتجاه وبلطف في اتجاه آخر — شائعة جدًا في الشبكات العميقة)، SGD البسيط "يتذبذب" بشدة بدل التحرك بسلاسة نحو الحل.

#### ب) إضافة الزخم (Momentum)

الفكرة: بدل الاعتماد فقط على التدرج الحالي، نحتفظ بـ"سرعة" تراكمية (كرة تتدحرج، تكتسب زخمًا، ولا تتوقف فجأة عند كل تعرّج صغير):

```
v ← β·v + ∂L/∂w         (β عادة 0.9)
w ← w − η·v
```

هذا يُخمّد التذبذبات العمودية (حيث يتغير اتجاه التدرج باستمرار) بينما يُسرّع الحركة في الاتجاه المتسق (حيث التدرج يشير دائمًا لنفس الجهة تقريبًا).

**Nesterov Accelerated Gradient (NAG)** هو تحسين ذكي: بدل حساب التدرج عند الموقع الحالي `w`، نحسبه عند الموقع "المتوقّع" بعد تطبيق الزخم `w - β·v` (أي ننظر قليلًا إلى الأمام قبل أن نأخذ القرار النهائي — كأنك "تستطلع" الطريق قبل أن تندفع فيه بكامل سرعتك).

#### ج) معدلات تعلّم تكيّفية (Adaptive Learning Rates)

السؤال التالي: لماذا نستخدم *نفس* معدل التعلم `η` لكل وزن في الشبكة، رغم أن بعض الأوزان تحتاج تحديثات كبيرة وأخرى تحتاج تحديثات دقيقة جدًا؟

**AdaGrad** كانت أول محاولة: تقسم `η` على الجذر التربيعي لمجموع مربعات التدرجات التاريخية لكل وزن على حدة:

```
G ← G + (∂L/∂w)²
w ← w − η/√(G + ε) · ∂L/∂w
```

المشكلة: `G` يتراكم بلا توقف فيصبح معدل التعلم الفعّال صغيرًا جدًا مع الوقت حتى يتوقف التعلم تمامًا — مشكلة قاتلة في التدريب الطويل.

**RMSProp** حلّ هذه المشكلة بمتوسط متحرك أسّي (Exponential Moving Average) بدل التراكم المطلق:

```
G ← γ·G + (1−γ)·(∂L/∂w)²        (γ عادة 0.99)
w ← w − η/√(G + ε) · ∂L/∂w
```

#### د) Adam — دمج الزخم مع المعدلات التكيّفية

**Adam (Adaptive Moment Estimation)**، المعيار الفعلي اليوم في تدريب الشبكات العميقة واللغوية، يدمج فكرتي Momentum و RMSProp معًا، مع تصحيح تحيّز (Bias Correction) ذكي:

```
m ← β1·m + (1−β1)·g              # متوسط متحرك للتدرج (العزم الأول)
v ← β2·v + (1−β2)·g²             # متوسط متحرك لمربع التدرج (العزم الثاني)

m̂ ← m / (1 − β1^t)               # تصحيح التحيّز
v̂ ← v / (1 − β2^t)

w ← w − η · m̂ / (√v̂ + ε)
```

حيث $g = \partial L/\partial w$، و`t` هو رقم الخطوة الحالية (يبدأ من 1)، والقيم الافتراضية الشائعة: `β1=0.9, β2=0.999, ε=1e-8`.

**لماذا تصحيح التحيّز ضروري؟** في البداية `m` و `v` يبدآن من صفر، مما يجعلهما منحازين نحو الصفر في الخطوات الأولى. القسمة على `(1−β1^t)` و `(1−β2^t)` تُصحّح هذا الانحياز — خاصة حين `t` صغير (في بداية التدريب تحديدًا، حيث يكون التصحيح الأكبر، ثم يتلاشى أثره تدريجيًا مع زيادة `t`).

#### هـ) AdamW — الإصلاح الحاسم لـ L2 Regularization

هنا نصل لنقطة دقيقة جدًا غالبًا ما تُفهم خطأ. في Adam الأصلي، إذا أضفت **Weight Decay** (تثبيط الأوزان، وهو شكل من L2 Regularization يمنع الأوزان من النمو الكبير) عبر إضافته لدالة الخسارة:

```
L_total = L + λ/2 · ||w||²
```

فإن هذا يُترجم إلى تدرج إضافي $\lambda\cdot w$ يُضاف إلى `g` **قبل** حساب `m` و `v`. المشكلة: هذا يجعل تأثير الـ Weight Decay "يتشابك" مع المعدلات التكيّفية بطريقة غير مقصودة وغير فعّالة — الأوزان ذات التدرجات الكبيرة تتلقى تثبيطًا نسبيًا أقل من المفترض، والعكس صحيح.

**Loshchilov & Hutter (2017)** في ورقتهم الشهيرة "Decoupled Weight Decay Regularization" اقترحوا **AdamW**: افصل تطبيق Weight Decay عن حساب العزوم تمامًا، وطبّقه مباشرة على الوزن في خطوة التحديث النهائية:

```
m ← β1·m + (1−β1)·g
v ← β2·v + (1−β2)·g²
m̂ ← m / (1 − β1^t)
v̂ ← v / (1 − β2^t)

w ← w − η · ( m̂/(√v̂+ε) + λ·w )      # لاحظ: λ·w مُضافة هنا مباشرة، منفصلة عن m,v
```

هذا الفرق البسيط ظاهريًا يحسّن التعميم (Generalization) بشكل ملحوظ، ولهذا **AdamW هو الخيار الافتراضي عمليًا في كل عمليات تدريب الـ LLM الحديثة تقريبًا** (GPT، LLaMA، Mistral، جميعها تستخدم AdamW).

```python
"""
optimizers_from_scratch.py
تطبيق SGD+Momentum و Adam و AdamW يدويًا بـ PyTorch Tensors الخام،
لفهم الآلية الداخلية، ثم مقارنتها بتطبيقات torch.optim الرسمية.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SGDMomentum:
    params: list[torch.Tensor]
    lr: float = 0.01
    momentum: float = 0.9
    velocities: list[torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        self.velocities = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self) -> None:
        for p, v in zip(self.params, self.velocities):
            if p.grad is None:
                continue
            v.mul_(self.momentum).add_(p.grad)
            p.sub_(self.lr * v)

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()


@dataclass
class AdamW:
    params: list[torch.Tensor]
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    t: int = field(default=0, init=False)
    m: list[torch.Tensor] = field(init=False)
    v: list[torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1
        beta1, beta2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(beta1).add_(g, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)

            # تحديث AdamW: الفصل الكامل بين weight decay والعزوم التكيّفية
            p.sub_(self.lr * (m_hat / (v_hat.sqrt() + self.eps)))
            p.sub_(self.lr * self.weight_decay * p)

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()


if __name__ == "__main__":
    torch.manual_seed(0)

    # مشكلة تصغير تربيعية بسيطة لاختبار الـ optimizers: f(w) = (w - 3)^2
    def toy_loss(w: torch.Tensor) -> torch.Tensor:
        return ((w - 3.0) ** 2).sum()

    for OptClass, kwargs in [
        (SGDMomentum, {"lr": 0.1, "momentum": 0.9}),
        (AdamW, {"lr": 0.3, "weight_decay": 0.0}),
    ]:
        w = torch.tensor([0.0], requires_grad=True)
        opt = OptClass(params=[w], **kwargs)
        for step in range(30):
            opt.zero_grad()
            loss = toy_loss(w)
            loss.backward()
            opt.step()
        print(f"{OptClass.__name__}: w النهائي = {w.item():.4f} (الهدف = 3.0)")
```

### 3.6 جدولة معدل التعلم (Learning Rate Scheduling)

سؤال طبيعي الآن: هل يجب أن يبقى `η` ثابتًا طوال التدريب؟ الجواب: **لا أبدًا**. الحدس: في بداية التدريب (حيث الأوزان عشوائية والتدرجات قد تكون كبيرة وغير مستقرة)، نريد خطوات أصغر وحذرة (**Warmup**)؛ وفي منتصف التدريب نريد خطوات أكبر للتقدم السريع؛ وفي نهاية التدريب، نريد خطوات أصغر فأصغر للاستقرار الدقيق قرب الحل الأمثل (**Decay**).

أشهر الاستراتيجيات:

**1) Warmup الخطي ثم Cosine Decay** — المعيار الذهبي الحالي لتدريب LLM:

```
إذا step < warmup_steps:
    lr = max_lr × (step / warmup_steps)
وإلا:
    progress = (step − warmup_steps) / (total_steps − warmup_steps)
    lr = min_lr + 0.5 × (max_lr − min_lr) × (1 + cos(π × progress))
```

**2) Step Decay**: تقليل `lr` بعامل ثابت كل عدد معيّن من الخطوات (مثال: ÷10 كل 30 Epoch) — بسيطة لكنها أقل سلاسة.

**3) OneCycle (Leslie Smith, 2018)**: يرفع `lr` من قيمة منخفضة إلى قيمة ذروة ثم يخفضه إلى ما دون القيمة الأولية — أظهر تقاربًا أسرع بشكل ملحوظ ("Super-Convergence") في كثير من المسائل.

```python
"""
lr_schedulers.py
جدولة معدل التعلم: Warmup + Cosine Decay، تطبيق يدوي ومطابقته
بـ torch.optim.lr_scheduler.
"""
from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup_lambda(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """يُعيد معامل ضرب (Multiplier) يُطبَّق على base_lr. متوافق مع LambdaLR."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(progress, 1.0)
    cosine_term = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_term


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    fn = lambda step: cosine_warmup_lambda(  # noqa: E731
        step, warmup_steps=warmup_steps, total_steps=total_steps
    )
    return LambdaLR(optimizer, lr_lambda=fn)


if __name__ == "__main__":
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([dummy_param], lr=3e-4)
    scheduler = build_scheduler(optimizer, warmup_steps=100, total_steps=1000)

    lrs = []
    for step in range(1000):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    print(f"lr عند step=0    : {lrs[0]:.6f}")
    print(f"lr عند step=100  : {lrs[100]:.6f}  (ذروة Warmup)")
    print(f"lr عند step=550  : {lrs[550]:.6f}  (منتصف الانحدار الجيبي)")
    print(f"lr عند step=999  : {lrs[999]:.6f}  (قرب النهاية)")
```

### 3.7 قصّ التدرجات (Gradient Clipping)

السؤال الأخير في معادلة الاستقرار: ماذا لو كان التدرج نفسه **ضخمًا بشكل غير طبيعي** في خطوة معيّنة (بسبب دفعة بيانات شاذة، أو تراكمات رقمية في شبكة عميقة جدًا)؟ تحديث واحد بتدرج هائل قد "يُفجّر" الأوزان ويدمّر تدريبًا استغرق ساعات (ظاهرة تُعرف بـ **Exploding Gradients**، شائعة جدًا في الشبكات العميقة والمتكررة RNN، ولا تزال تحدث أحيانًا حتى في المحوّلات الكبيرة).

**الحل: Gradient Clipping بنوعيه:**

**أ) Clipping بالقيمة (Value Clipping):** كل عنصر في التدرج يُقصّ إلى مجال `[-c, c]`:
```python
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
```

**ب) Clipping بالمعيار (Norm Clipping)** — الأكثر استخدامًا في تدريب LLM: إذا تجاوز **المعيار الإقليدي الكلي** لكل التدرجات مجتمعة قيمة حدّية `max_norm`، نُقلّص **كل** التدرجات بنفس النسبة للحفاظ على اتجاهها النسبي:

```
total_norm = √(Σ ||g_i||²)     لكل التدرجات g_i في النموذج
إذا total_norm > max_norm:
    لكل g_i: g_i ← g_i × (max_norm / total_norm)
```

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

لماذا Norm Clipping أفضل من Value Clipping عادة؟ لأنه يحافظ على **اتجاه (Direction)** التدرج الكلي سليمًا (فقط يُقلّص الحجم)، بينما Value Clipping يُشوّه الاتجاه النسبي بين العناصر المختلفة للتدرج.

---

## 4. 🧪 مثال محلول خطوة بخطوة: حلقة تدريب كاملة احترافية

لنجمع كل ما تعلمناه في مثال End-to-End كامل: تدريب شبكة MLP بسيطة على بيانات تصنيف اصطناعية، باستخدام AdamW + Warmup/Cosine Scheduling + Gradient Clipping، مع طباعة كل الإحصائيات المهمة.

```python
"""
full_training_loop.py
مثال متكامل: تدريب MLP للتصنيف مع AdamW + LR Scheduling + Gradient Clipping.
يوضح حلقة تدريب احترافية جاهزة للتوسعة نحو نماذج أكبر.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainConfig:
    hidden_dim: int = 128
    num_classes: int = 4
    batch_size: int = 64
    num_epochs: int = 20
    max_lr: float = 3e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_synthetic_dataset(
    n_samples: int, in_dim: int, num_classes: int, seed: int
) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed)
    centers = torch.randn(num_classes, in_dim, generator=gen) * 4.0
    labels = torch.randint(0, num_classes, (n_samples,), generator=gen)
    noise = torch.randn(n_samples, in_dim, generator=gen)
    features = centers[labels] + noise
    return TensorDataset(features, labels)


def cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train(cfg: TrainConfig) -> MLPClassifier:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_dim = 16
    train_ds = make_synthetic_dataset(2_000, in_dim, cfg.num_classes, cfg.seed)
    val_ds = make_synthetic_dataset(400, in_dim, cfg.num_classes, cfg.seed + 1)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = MLPClassifier(in_dim, cfg.hidden_dim, cfg.num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.max_lr, weight_decay=cfg.weight_decay
    )

    total_steps = cfg.num_epochs * len(train_loader)
    warmup_steps = max(1, int(cfg.warmup_ratio * total_steps))
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_warmup_lambda(s, warmup_steps, total_steps),
    )

    global_step = 0
    for epoch in range(cfg.num_epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()

            # --- قصّ التدرجات قبل خطوة التحديث مباشرة ---
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=cfg.max_grad_norm
            )

            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * xb.size(0)
            global_step += 1

        train_loss = running_loss / len(train_ds)
        val_acc = evaluate(model, val_loader, device)
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch+1:02d}/{cfg.num_epochs} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.3f} | "
            f"lr={current_lr:.5f} | grad_norm={grad_norm:.3f}"
        )

    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb).argmax(dim=-1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    return correct / total


if __name__ == "__main__":
    trained_model = train(TrainConfig())
```

**لاحظ هذه التفاصيل الاحترافية في الكود أعلاه، فكل واحدة منها "أفضل ممارسة" حقيقية:**
- `optimizer.zero_grad(set_to_none=True)` أسرع من `zero_grad()` العادية (يُحرّر الذاكرة بدل تصفيرها).
- ترتيب العمليات: `backward()` ← `clip_grad_norm_()` ← `optimizer.step()` ← `scheduler.step()` — هذا الترتيب **إلزامي** ولا يجوز تبديله.
- `scheduler.step()` يُستدعى **بعد** كل `optimizer.step()` (بمستوى الـ Step وليس الـ Epoch) عند استخدام Warmup/Cosine.
- طباعة `grad_norm` في كل Epoch هي أداة تشخيصية بسيطة لكنها قوية جدًا لرصد مشاكل التدريب مبكرًا.

---

## 5. 💡 نصائح وحيل (Tips & Tricks)

- **قاعدة ذهبية لمعدل التعلم:** عند مضاعفة حجم الدفعة (Batch Size)، يمكن تقريبًا مضاعفة معدل التعلم أيضًا (Linear Scaling Rule من ورقة Goyal et al. 2017)، لكن يجب إضافة Warmup أطول لتعويض عدم الاستقرار الأولي.
- **ابدأ دائمًا بـ AdamW** كخيار افتراضي آمن لتدريب الشبكات العميقة والمحوّلات، إلا إذا كان لديك سبب محدد (كـ SGD+Momentum في بعض نماذج الرؤية الكلاسيكية التي تحقق تعميمًا أفضل أحيانًا).
- **راقب نسبة `grad_norm / max_norm`:** إذا كانت القيمة تتجاوز الحد الأقصى في أغلب الخطوات (أي أن القص يحدث دائمًا)، هذا مؤشر خطر — قد يعني معدل تعلم مرتفع جدًا أو مشكلة في تهيئة الأوزان (Initialization).
- **Gradient Accumulation:** إذا كانت الذاكرة لا تكفي لدفعة كبيرة، اجمع التدرجات عبر عدة دفعات صغيرة قبل استدعاء `optimizer.step()` — هذا يُحاكي تأثير دفعة أكبر دون الحاجة لذاكرة أكبر (أساسي في تدريب LLM).
- **قيمة β2 الافتراضية 0.999 قد لا تناسب كل الحالات:** في تدريب الـ LLM الكبيرة أحيانًا يُستخدم $\beta 2=0.95$ بدل `0.999` (كما في بعض إعدادات LLaMA) لاستجابة أسرع للتغيرات، خاصة مع معدلات تعلم مرتفعة نسبيًا.
- **استخدم `torch.compile()`** (المتاح من PyTorch 2.0+) لتسريع حلقة التدريب تلقائيًا دون تغيير منطق الكود، عبر دمج العمليات (Kernel Fusion) خلف الكواليس.

---

## 6. ⚠️ أخطاء شائعة ومصائد (Common Pitfalls)

### الخطأ 1: نسيان `optimizer.zero_grad()`

```python
# ❌ خطأ: التدرجات تتراكم بين الدفعات دون قصد!
for xb, yb in loader:
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    optimizer.step()
```

```python
# ✅ صحيح: تصفير التدرجات قبل كل backward جديد
for xb, yb in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    optimizer.step()
```

في PyTorch، `.grad` يتراكم (Accumulate) افتراضيًا بدل أن يُستبدل في كل استدعاء لـ `backward()`. هذا السلوك *مفيد* عمدًا (يُستخدم في Gradient Accumulation)، لكنه فخ قاتل إن نسيته.

### الخطأ 2: استدعاء `scheduler.step()` قبل `optimizer.step()`

```python
# ❌ خطأ شائع جدًا (وسيُطلق PyTorch تحذيرًا بشأنه)
scheduler.step()
optimizer.step()
```

```python
# ✅ الترتيب الصحيح دائمًا
optimizer.step()
scheduler.step()
```

### الخطأ 3: استخدام نفس `learning rate` كبير مع Fine-tuning

```python
# ❌ استخدام lr تدريب من الصفر على نموذج مُدرّب مسبقًا يُدمّر أوزانه المُتعلّمة
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
```

```python
# ✅ معدلات تعلم أصغر بكثير (عادة 10x-100x أقل) عند ضبط نموذج مُدرّب مسبقًا
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
```

### الخطأ 4: تطبيق Weight Decay على جميع المعاملات بلا تمييز

```python
# ❌ تطبيق weight decay على LayerNorm/Bias يضر بالأداء دون فائدة تُذكر
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)
```

```python
# ✅ الممارسة المعيارية: استثناء Bias وLayerNorm/Embeddings من Weight Decay
def get_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "bias" in name or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

optimizer = torch.optim.AdamW(get_param_groups(model, weight_decay=0.1), lr=3e-4)
```

### الخطأ 5: تجاهل انفجار/تلاشي التدرجات (Exploding/Vanishing Gradients)

إذا لاحظت `loss` يصبح `NaN` فجأة، فمن أشيع الأسباب: تدرجات متفجرة بلا Clipping، أو معدل تعلم مرتفع جدًا، أو عدم استقرار عددي في `log`/`exp` (مثل حساب Softmax بدون طرح القيمة العظمى أولًا — راجع الفصل الأول).

```python
# ✅ فحص دفاعي بسيط يُضاف في حلقة التدريب لاكتشاف المشكلة فورًا
if torch.isnan(loss) or torch.isinf(loss):
    raise RuntimeError(f"قيمة Loss غير صالحة عند step={global_step}: {loss.item()}")
```

---

## 7. ⚖️ جدول مقارنة: خوارزميات التحسين

| الخوارزمية | الفكرة الأساسية | المزايا | العيوب | أين تُستخدم عادة |
|---|---|---|---|---|
| **SGD** | خطوة ثابتة بالتدرج الخام | بسيط، ذاكرة أقل، تعميم جيد أحيانًا | بطيء، حساس جدًا لـ `lr`، يتذبذب | بعض نماذج الرؤية الكلاسيكية |
| **SGD + Momentum** | تراكم "سرعة" بين الخطوات | يُخمّد التذبذب، تقارب أسرع من SGD | لا يزال يحتاج ضبط `lr` يدويًا بدقة | ResNet وشبكات CNN كلاسيكية |
| **RMSProp** | معدل تعلم تكيّفي لكل وزن | يتعامل جيدًا مع المشاهد غير المتجانسة | لا يستخدم Momentum بشكل كامل | RNN قديمًا، بعض نماذج RL |
| **Adam** | يدمج Momentum + معدل تكيّفي | تقارب سريع، يحتاج ضبط أقل، معيار شائع | استهلاك ذاكرة أعلى (عزمان لكل وزن) | شبكات عميقة متنوعة |
| **AdamW** | Adam + فصل Weight Decay | تعميم أفضل من Adam، معيار LLM الحالي | نفس استهلاك ذاكرة Adam | **كل نماذج اللغة الحديثة تقريبًا** |
| **Lion** (حديث) | يستخدم فقط إشارة التدرج (`sign`) | ذاكرة أقل من Adam (عزم واحد فقط) | يحتاج `lr` أصغر و`weight_decay` أكبر عادة | بعض تجارب Google الحديثة |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] استخدمت `AdamW` كخيار افتراضي، وليس `Adam` أو `SGD` بدون سبب وجيه.
- [ ] طبّقت Learning Rate Warmup في بداية التدريب (خصوصًا للمحوّلات والنماذج العميقة).
- [ ] استخدمت جدولة Cosine Decay أو ما يعادلها بدل `lr` ثابت طوال التدريب.
- [ ] طبّقت `clip_grad_norm_` قبل كل `optimizer.step()` مباشرة.
- [ ] تحققت من الترتيب الصحيح: `backward()` → `clip`→ `optimizer.step()` → `scheduler.step()`.
- [ ] استثنيت Bias وLayerNorm من Weight Decay عبر Param Groups.
- [ ] تستخدم `optimizer.zero_grad(set_to_none=True)` بدل الافتراضي.
- [ ] تراقب `grad_norm` و`loss` في كل خطوة/حقبة لاكتشاف NaN أو الانفجار مبكرًا.
- [ ] عند Fine-tuning، تستخدم معدل تعلم أصغر بكثير من التدريب من الصفر.
- [ ] كتبت Gradient Check يدوي عند بناء أي طبقة مخصصة جديدة (Custom Autograd Function).

---

## 9. 🎯 أسئلة مقابلات شخصية

**س1: ما الفرق الجوهري بين Adam و AdamW؟ ولماذا يُفضَّل الثاني في تدريب LLM؟**

> الفرق أن Adam يُضيف Weight Decay كجزء من التدرج ($g += \lambda w$) قبل حساب العزوم المتحركة `m` و`v`، مما يجعل تأثيره يتشابك مع معدل التعلم التكيّفي بطريقة غير مقصودة. AdamW يفصل Weight Decay تمامًا ويطبّقه مباشرة على الوزن في خطوة التحديث ($w -= lr\cdot\lambda\cdot w$)، مما يحافظ على معناه الأصلي كمُنظّم (Regularizer) حقيقي. هذا الفصل يُحسّن التعميم بشكل ملحوظ تجريبيًا، ولهذا تتبناه كل نماذج اللغة الحديثة تقريبًا.

**س2: لماذا نحتاج Learning Rate Warmup في بداية تدريب المحوّلات تحديدًا؟**

> في بداية التدريب، الأوزان عشوائية والتدرجات (خصوصًا في طبقات Attention وLayerNorm) قد تكون كبيرة وغير مستقرة إحصائيًا. معدل تعلم كبير منذ الخطوة الأولى قد يدفع الأوزان بعيدًا جدًا بسرعة فتصبح دالة الخسارة غير مستقرة (أو حتى NaN). Warmup يبدأ بمعدل تعلم صغير جدًا ويرفعه تدريجيًا، مما يسمح للنموذج "بالاستقرار" إحصائيًا أولًا (خصوصًا عزوم Adam `m` و`v` التي تحتاج خطوات كافية لتعطي تقديرات موثوقة) قبل اتخاذ خطوات كبيرة.

**س3: ما الفرق بين Gradient Clipping بالقيمة (Value) وبالمعيار (Norm)؟ أيّهما تُفضّل ولماذا؟**

> Value Clipping يقصّ كل عنصر من التدرج بشكل مستقل إلى مجال `[-c, c]`، وهذا قد يُشوّه الاتجاه النسبي بين عناصر التدرج المختلفة. Norm Clipping يحسب المعيار الإقليدي الكلي لكل التدرجات، وإن تجاوز حدًا معينًا، يُقلّص **كل** العناصر بنفس النسبة، فيحافظ على الاتجاه الأصلي للتدرج ويُقلّل فقط من حجمه. لهذا السبب Norm Clipping هو المعيار الشائع في تدريب الشبكات العميقة والمحوّلات.

**س4: ماذا يحدث فعليًا عند استدعاء `loss.backward()` في PyTorch؟**

> PyTorch يكون قد بنى رسمًا حسابيًا ديناميكيًا (Dynamic Computational Graph / Tape) أثناء الـ Forward Pass، حيث كل عملية (tensor operation) تُسجّل نفسها مع دالة `grad_fn` تعرف كيف تحسب تدرجها المحلي. عند استدعاء `backward()`، يبدأ PyTorch من عقدة الخسارة (gradient = 1) ويمشي عكسيًا عبر الرسم، مطبّقًا قاعدة السلسلة في كل عقدة، ويُراكم النتيجة النهائية في خاصية `.grad` لكل Tensor له `requires_grad=True`.

**س5: لماذا نستثني عادة Bias وLayerNorm من Weight Decay؟**

> Weight Decay يهدف لمنع الأوزان من اتخاذ قيم كبيرة جدًا تؤدي للـ Overfitting، وهذا منطقي لأوزان المصفوفات الكبيرة (Linear/Attention weights) التي تُحدّد "اتجاهات" التمثيل. لكن معاملات Bias وLayerNorm (scale/shift) هي قيم عددية بسيطة وظيفتها معايرة الإخراج (Calibration) وليست تمثيل أنماط معقدة، وتطبيق تثبيط عليها لا يفيد التعميم بل قد يضر بقدرة النموذج على المعايرة الدقيقة. التجربة العملية عبر عشرات الأوراق البحثية أكّدت أن استثناءها يُحسّن الأداء بشكل متسق.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المهمة: "مختبر مقارنة المُحسِّنات" — Optimizer Showdown**

قارن أداء 4 إعدادات تدريب مختلفة على نفس البيانات والنموذج، وارسم منحنيات الخسارة لكل منها:

1. `SGD` بدون Momentum، `lr` ثابت.
2. $SGD + Momentum=0.9$، `lr` ثابت.
3. `AdamW`، `lr` ثابت (بدون Scheduling).
4. `AdamW` + `Warmup/Cosine Scheduling` + `Gradient Clipping`.

```python
"""
optimizer_showdown.py — هيكل بداية للتمرين
أكمل الأجزاء المُعلَّمة بـ TODO.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# أعد استخدام MLPClassifier و make_synthetic_dataset من full_training_loop.py


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    loss_history: list[float]
    final_val_acc: float


def run_experiment(
    name: str,
    build_optimizer_and_scheduler: callable,  # TODO: حدّد التوقيع المناسب بدقة
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 20,
) -> ExperimentResult:
    """
    TODO:
    1. أنشئ نموذج MLPClassifier جديد بنفس البذرة العشوائية في كل تجربة
       (torch.manual_seed قبل إنشاء النموذج) لضمان مقارنة عادلة.
    2. استخدم build_optimizer_and_scheduler لإنشاء optimizer (وscheduler إن وُجد).
    3. درّب لعدد num_epochs حقبة، واحفظ loss في كل خطوة ضمن loss_history.
    4. قيّم الدقة النهائية على val_loader.
    5. أعد ExperimentResult.
    """
    raise NotImplementedError


def plot_results(results: list[ExperimentResult]) -> None:
    """
    TODO: استخدم matplotlib لرسم loss_history لكل تجربة على نفس الرسم البياني،
    مع legend يوضح اسم كل تجربة، ومحور X = خطوة التدريب، محور Y = الخسارة
    (يُفضّل مقياس لوغاريتمي log-scale لمحور Y لتوضيح الفروقات بدقة).
    """
    raise NotImplementedError


# أسئلة يجب أن تُجيب عنها بعد تشغيل التجربة في تقرير قصير:
# 1. أي الإعدادات تقاربت أسرع في أول 5 حقبات؟ ولماذا برأيك؟
# 2. هل ظهر أي تذبذب (Oscillation) في منحنى SGD بدون Momentum؟
# 3. هل أحدث Gradient Clipping فرقًا ملحوظًا في استقرار هذه المسألة البسيطة تحديدًا؟
#    ولماذا قد يكون التأثير أوضح بكثير في شبكات أعمق (مثل LLM بعشرات الطبقات)؟
# 4. جرّب رفع lr الخاص بـ SGD البسيط تدريجيًا حتى يتباعد (diverge) — عند أي قيمة يحدث هذا؟
```

---

## 11. 🔗 جسر للفصل التالي

لقد أتقنت الآن **كيف** تتعلم الشبكة (Backpropagation) و**كيف نُحدّث أوزانها بذكاء** (Optimization). لكن بقي سؤال جوهري لم نُجبه بعد: إذا درّبنا شبكتنا لفترة طويلة كافية، هل ستتعلم **الأنماط الحقيقية في البيانات**، أم ستحفظ أمثلة التدريب حرفيًا (**Overfitting**) دون أن تعمّم على بيانات جديدة لم ترها من قبل؟

وكيف نقيس أصلًا "هل نموذجي جيد؟" بمقياس أعمق من مجرد قيمة الخسارة النهائية؟ في الفصل القادم، **"التقييم والتعميم"**، سنتعرف على مفهوم **Perplexity** (المقياس الأهم لتقييم نماذج اللغة تحديدًا)، وتقنيات **Regularization** (مثل Dropout وEarly Stopping) التي تحمي نموذجك من الحفظ الأعمى، وكيف تُصمّم تجربة تدريب علمية سليمة باستخدام مجموعات Train/Validation/Test بشكل صحيح.

---

## 12. 📚 مراجع للتعمّق

| المرجع | النوع | الرابط/المصدر |
|---|---|---|
| Rumelhart, Hinton & Williams (1986), *"Learning representations by back-propagating errors"* | ورقة تأسيسية | Nature, أول صياغة رسمية لـ Backpropagation |
| Kingma & Ba (2014), *"Adam: A Method for Stochastic Optimization"* | ورقة بحثية | arXiv:1412.6980 |
| Loshchilov & Hutter (2017), *"Decoupled Weight Decay Regularization"* | ورقة بحثية (AdamW) | arXiv:1711.05101 |
| Smith (2018), *"A Disciplined Approach to Neural Network Hyper-Parameters"* (OneCycle) | ورقة بحثية | arXiv:1803.09820 |
| Goyal et al. (2017), *"Accurate, Large Minibatch SGD"* (Linear Scaling Rule) | ورقة بحثية | arXiv:1706.02677 |
| Sutskever et al. (2013), *"On the importance of initialization and momentum in deep learning"* | ورقة بحثية | ICML 2013 |
| PyTorch Autograd — الدليل الرسمي | توثيق تقني | pytorch.org/docs/stable/autograd.html |
| CS231n — Stanford, *"Optimization: Stochastic Gradient Descent"* | محاضرة/ملاحظات | cs231n.github.io |

================================================================================

---

- **تجربة Python:** [`chapter_03.py`](../../../book_code/examples/chapters/chapter_03.py)
- **دفتر تفاعلي:** [`chapter_03.ipynb`](../../../book_code/notebooks/chapters/chapter_03.ipynb)
