# <span class="chapter-number">04 / 69</span> الفصل الرابع: التقييم والتعميم — Overfitting وRegularization وPerplexity {#chapter-04 .chapter-title}

![خريطة الفصل 04: الفصل الرابع: التقييم والتعميم — Overfitting وRegularization وPerplexity](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-04.svg){.mind-map}

![مخطط مفاهيم الفصل 04: الفصل الرابع: التقييم والتعميم — Overfitting وRegularization وPerplexity](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-04.svg){.concept-diagram}

## عندما يحفظ النموذج الإجابة بدل أن يفهم السؤال

---

## 1. 🟢 لماذا يهمّك هذا؟

تخيّل طبيبًا تدرّب فقط على حفظ 500 حالة مرضية بالضبط كما وردت في كتابه الدراسي — نفس الأعراض، نفس الترتيب، نفس الصياغة. يأتيه مريض حقيقي بأعراض *مشابهة* لكن ليست مطابقة حرفيًا، فيُصاب هذا "الطبيب" بالحيرة التامة لأنه لم يتعلّم المنطق الطبي العام، بل حفظ حالات بعينها. هل تثق في هذا الطبيب؟ بالتأكيد لا.

هذا بالضبط ما قد يحدث لشبكتك العصبية. في الفصلين السابقين، تعلّمنا كيف تُحدَّث الأوزان (Backpropagation) وكيف نختار حجم واتجاه كل خطوة تحديث (Optimization). لكن لنتوقف ونطرح سؤالًا أكثر جوهرية من كل ما سبق:

> إذا واصلنا تدريب الشبكة حتى أصبحت قيمة الخسارة (Loss) على بيانات التدريب تقترب من الصفر تمامًا — هل هذا **إنجاز** يستحق الاحتفال، أم **إنذار خطر** يستوجب التوقف فورًا؟

الجواب المُفاجئ: **قد يكون الاثنين معًا**، وهذا الفصل بالكامل مُخصّص لتعليمك كيف تُفرّق بين الحالتين. وسؤال ملازم له لا يقل أهمية:

> عندما نقول "هذا النموذج اللغوي جيد"، ما الرقم المحدد الذي ننظر إليه؟ هل Accuracy كافية لتقييم نموذج يتنبأ بالكلمة التالية بين عشرات الآلاف من الاحتمالات؟

في نهاية هذا الفصل، لن تكتفي بفهم المفاهيم نظريًا، بل ستمتلك أدوات برمجية فعلية لتشخيص "صحة" أي تدريب خلال ثوانٍ من النظر لمنحنى واحد، ولحساب **Perplexity** — المقياس الذي سيُلازمك طوال بقية هذا الكتاب كلما تعاملنا مع نماذج اللغة.

---


---

## 3. 🟡 الشرح المتدرّج: من الحدس إلى الكود

### 3.1 لماذا تقسيم بياناتنا إلى ثلاث مجموعات هو قرار إحصائي، لا تنظيمي فقط؟

دعنا نبدأ بسؤال يبدو بديهيًا لكنه عميق: لماذا لا نُدرّب نموذجنا على **كل** البيانات المتاحة، ثم نقيس أداءه على نفس البيانات التي رآها؟

المشكلة إحصائية بحتة: أي نموذج بمرونة كافية (وهذا تحديدًا وصف الشبكات العصبية العميقة) يمكنه، نظريًا، أن "يحفظ" أي مجموعة بيانات منتهية تمامًا، بغض النظر عن وجود نمط حقيقي فيها أم لا. فإذا قِستَ الأداء على نفس بيانات التدريب، ستحصل دائمًا تقريبًا على نتيجة ممتازة **حتى لو لم يتعلّم النموذج أي شيء قابل للتعميم**. هذا يُسمى في الإحصاء **"الخطأ الظاهري" (Apparent Error)** مقابل **"خطأ التعميم الحقيقي" (True Generalization Error)**، والفجوة بينهما هي بالضبط ما نحاول قياسه والتحكم فيه طوال هذا الفصل.

لهذا نُقسّم البيانات إلى ثلاث مجموعات، لكل منها **دور مختلف تمامًا وغير قابل للتبادل**:

| المجموعة | السؤال الذي تُجيب عنه | من يراها وكم مرة |
|---|---|---|
| **Train** | "كيف أُحدّث الأوزان؟" | النموذج يراها ملايين المرات، تُستخدم في `backward()` |
| **Validation** | "هل قراراتي التطويرية (معمارية، lr، نقطة توقف) صحيحة؟" | تُفحص بشكل متكرر، **بدون** تحديث أوزان مباشرة |
| **Test** | "ما الأداء الحقيقي الصادق لنموذجي النهائي؟" | **مرة واحدة فقط**، بعد تجميد كل القرارات |

> ⚠️ **القاعدة الذهبية غير القابلة للتفاوض:** بمجرد أن تستخدم نتيجة من Test Set لاتخاذ **أي** قرار — تغيير معمارية، تجربة lr مختلف، حتى اختيار checkpoint معيّن — فإن Test Set يفقد قيمته كمقياس نزيه، ويتحوّل فعليًا إلى مجموعة Validation إضافية. النتيجة النهائية التي تُبلّغ عنها تُصبح **متفائلة بشكل مُضلِّل**. هذا الخطأ، المعروف بـ "Test Set Leakage"، ارتكبته أوراق بحثية منشورة في مؤتمرات مرموقة دون انتباه كافٍ.

### 3.2 أداة التشخيص الأقوى: منحنيات التعلّم (Learning Curves)

كيف نكتشف المشكلة عمليًا، بأقل جهد ممكن؟ الإجابة: **ارسم Train Loss وVal Loss معًا عبر الزمن (Epochs أو Steps) على نفس الرسم البياني**. هذا الرسم البسيط، في تجربتي، يكشف أكثر من 80% من مشاكل التدريب الشائعة بنظرة واحدة.

```
الخسارة
  │
  │╲
  │ ╲       Train Loss
  │  ╲___
  │      ╲________________________________  ← منخفضة، تستمر بالانخفاض ببطء
  │
  │ ╲
  │  ╲___       Val Loss
  │       ╲___╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾   ← تنخفض ثم تستقر/ترتفع
  │              ↑
  │      نقطة بداية الانفصال (Overfitting يبدأ هنا)
  └────────────────────────────────────────→ الخطوات/الحقبات
```

الأنماط الأربعة الأساسية التي يجب أن تتعرّف عليها فورًا:

| النمط | Train Loss | Val Loss | التشخيص | الإجراء المناسب |
|---|---|---|---|---|
| كلاهما مرتفع ومتقارب | مرتفع | مرتفع | **Underfitting** | زد تعقيد النموذج، درّب أطول، قلّل Regularization |
| كلاهما منخفض ومتقارب | منخفض | منخفض | **صحي** | واصل المراقبة فقط |
| فجوة متزايدة بوضوح | منخفض جدًا | مرتفع ومتباعد | **Overfitting** | زد Regularization، أضف بيانات، بسّط النموذج |
| كلاهما يرتفع بمرور الوقت | مرتفع ومتصاعد | مرتفع ومتصاعد | **Divergence** | خفّض lr، تحقق من Gradient Clipping |

### 3.3 الأساس النظري: تفكيك الخطأ إلى Bias و Variance

لماذا يحدث Overfitting أصلًا من الناحية الرياضية؟ يوجد تحليل كلاسيكي أنيق في الإحصاء يُفكّك **خطأ التعميم المتوقع** لأي نموذج إلى ثلاثة حدود منفصلة تمامًا:

```
E[(y − ŷ)²] = Bias(ŷ)² + Var(ŷ) + σ²_noise
```

دعنا نُفكّك هذا بصبر:

- **Bias² (مربع التحيّز):** يقيس مدى ابتعاد *متوسط* تنبؤات نموذجك (عبر عينات تدريب مختلفة افتراضية) عن القيمة الحقيقية. نموذج بسيط جدًا (مثل خط مستقيم يحاول ملاءمة علاقة منحنية معقدة) له Bias عالٍ بنيويًا — مهما غيّرت بيانات التدريب، سيبقى "مخطئًا بانتظام" بنفس الطريقة التقريبية.
- **Variance (التباين):** يقيس مدى "اهتزاز" تنبؤات نموذجك إذا بدّلنا عينة بيانات التدريب بعينة أخرى من نفس التوزيع. نموذج معقّد جدًا (ملايين البارامترات على بيانات محدودة) حساس جدًا لتفاصيل عينة التدريب المحددة التي رآها — هذا بالضبط **Overfitting**.
- **σ²_noise (الضوضاء المتأصلة):** خطأ لا يمكن لأي نموذج إزالته، لأنه جزء من عشوائية البيانات نفسها (قياسات غير دقيقة، غموض لغوي طبيعي...).

**النقطة الجوهرية:** Bias وVariance في مقايضة دائمة تقريبًا — تقليل أحدهما غالبًا يزيد الآخر، إلا إذا غيّرنا شيئًا أساسيًا (بيانات أكثر، معمارية أفضل). مهمة Regularization هي إيجاد **نقطة التوازن المثلى** على هذا الطيف، وليس تعظيم جانب واحد.

```
   Bias عالٍ جدًا                                    Variance عالٍ جدًا
  (نموذج بسيط جدًا)         نقطة التوازن المثلى      (نموذج معقّد جدًا
                                     ↓                 على بيانات قليلة)
  ─────────────────────────────────●──────────────────────────────────→
        Underfitting          التعميم الأفضل              Overfitting
```

### 3.4 السلاح الأول: L1/L2 Regularization — لماذا "الأوزان الكبيرة" مشبوهة؟

لنبنِ الحدس أولًا: لماذا نظن أن الأوزان الكبيرة علامة على Overfitting؟ تخيّل دالة تنبؤ بسيطة جدًا $y = w\cdot x$. إذا كان `w` كبيرًا جدًا، فإن تغييرًا طفيفًا جدًا في `x` (مثل ضوضاء القياس، أو اختلاف بسيط بين عينة تدريب وعينة اختبار) يُنتج تغييرًا **ضخمًا** في `y`. هذه الحساسية المفرطة هي بالضبط تعريف Variance العالي. النموذج الذي "يحفظ" تفاصيل دقيقة من بيانات التدريب يحتاج عادة أوزانًا كبيرة ودقيقة لإعادة إنتاج تلك التفاصيل حرفيًا.

**الحل:** نُضيف عقوبة مباشرة على حجم الأوزان في دالة الخسارة:

```
L2 (Ridge):   L_total = L_original + (λ/2) · Σ wᵢ²
L1 (Lasso):   L_total = L_original + λ · Σ |wᵢ|
```

**الفرق الهندسي بينهما** (وهذا سؤال مقابلات كلاسيكي): تخيّل منطقة القيود كدائرة (L2) مقابل معيّن/مُعين Diamond (L1) حول نقطة الأصل في فضاء الأوزان. حل المسألة المقيّدة يقع عند أول نقطة تماس بين "محيط دالة الخسارة الأصلية" وهذه المنطقة. بسبب الزوايا الحادة للمعيّن في L1، نقطة التماس غالبًا ما تقع **بالضبط على أحد المحاور** (أي أن بعض الأوزان تُصبح صفرًا تمامًا)، بينما الدائرة الملساء في L2 نادرًا ما تُنتج هذا التصفير التام، بل تُقلّص كل الأوزان بنسب متفاوتة صغيرة.

في عالم الشبكات العصبية الحديثة، كما رأينا في الفصل الثالث، لا نُضيف L2 يدويًا لدالة الخسارة عادة، بل نستخدم **Weight Decay المُدمج ومُطبَّق بشكل منفصل وصحيح في AdamW**.

### 3.5 السلاح الثاني: Dropout — الفريق الذي لا يعتمد على نجم واحد

لنبدأ بقصة: فريق كرة قدم يعتمد بالكامل على لاعب نجم واحد سيُهزم بشدة إن أُصيب ذلك اللاعب. الفريق الأفضل هو من يُدرّب كل لاعبيه ليكونوا قادرين على سد أي فراغ. **Dropout (Srivastava et al., 2014)** يُطبّق هذه الفلسفة حرفيًا على الشبكة العصبية: في كل خطوة تدريب، نُطفئ عصبونات عشوائية مؤقتًا، مما يُجبر الشبكة على عدم "الاعتماد المفرط" على أي مجموعة فرعية محددة من العصبونات (ظاهرة تُسمى **Co-adaptation**).

**الآلية الدقيقة (Inverted Dropout — المعيار الحالي):**

```
أثناء التدريب:
    mask ~ Bernoulli(1 − p)              لكل عنصر، باحتمال إبقاء (1−p)
    h_out = (h ⊙ mask) / (1 − p)         القسمة ضرورية — انظر الشرح أدناه

أثناء الاستدلال:
    h_out = h                             لا تعديل إطلاقًا، نستخدم الشبكة كاملة
```

**لماذا القسمة على `(1-p)` تحديدًا؟** لنفترض $p=0.5$. في المتوسط، نصف العصبونات تُطفأ، فيصبح مجموع المخرجات تقريبًا نصف قيمته الأصلية. إن لم نُصحّح هذا، فإن **التوقع الرياضي (Expected Value)** لمخرجات الطبقة سيختلف جوهريًا بين زمن التدريب (حيث Dropout نشط) وزمن الاستدلال (حيث لا Dropout). القسمة على `(1-p)` تجعل `E[h_out] = h` في كلتا الحالتين، فلا نحتاج أي تصحيح إضافي عند التحويل للاستدلال — ببساطة نُعطّل Dropout ونستمر.

**الحدس الإحصائي الأعمق:** يمكن اعتبار Dropout تقريبًا مكافئًا لتدريب **عدد هائل من الشبكات الفرعية المختلفة** بشكل ضمني ومتزامن (كل Forward Pass "يُفعّل" بنية فرعية عشوائية مختلفة من نفس الشبكة الأم)، ثم عند الاستدلال نُقارب تقريبيًا **متوسط تنبؤات** كل هذه الشبكات الفرعية مجتمعة — وهذا تفسير جزئي لفعاليته الكبيرة رغم بساطته الشديدة.

```python
"""
dropout_and_weight_decay.py
تطبيق Inverted Dropout يدويًا من الصفر مقارنة بـ nn.Dropout الرسمي،
وتوضيح تجريبي لأثر Weight Decay على حجم الأوزان عبر الزمن.
Python 3.13+ | PyTorch
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ManualDropout(nn.Module):
    """تطبيق Inverted Dropout يدويًا؛ سلوكه مطابق لـ nn.Dropout الرسمي."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"p يجب أن تقع في المجال [0, 1)، وردت القيمة: {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = torch.bernoulli(torch.full_like(x, keep_prob))
        return x * mask / keep_prob


def compare_dropout_implementations() -> None:
    torch.manual_seed(0)
    x = torch.ones(3, 10)

    manual = ManualDropout(p=0.4)
    official = nn.Dropout(p=0.4)

    manual.train(); official.train()
    print("=== أثناء training (قيم متوقَّعة: صفر أو 1/(1-p)=1.667) ===")
    print("يدوي :", manual(x)[0])
    print("رسمي :", official(x)[0])

    manual.eval(); official.eval()
    print("\n=== أثناء eval (يجب أن تكون مطابقة تمامًا لـ x) ===")
    print("يدوي :", manual(x)[0])
    print("رسمي :", official(x)[0])


def demonstrate_weight_decay_effect(num_steps: int = 200) -> None:
    """يُظهر تجريبيًا كيف يُقلّص weight_decay حجم الأوزان مع ثبات كل شيء آخر."""
    torch.manual_seed(1)

    model_a = nn.Linear(20, 20)
    model_b = nn.Linear(20, 20)
    model_b.load_state_dict(model_a.state_dict())  # ابدأ من نفس الأوزان تمامًا

    opt_a = torch.optim.AdamW(model_a.parameters(), lr=0.05, weight_decay=0.0)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=0.05, weight_decay=0.3)

    dummy_x = torch.randn(16, 20)
    initial_norm = model_a.weight.norm().item()

    for _ in range(num_steps):
        for model, opt in [(model_a, opt_a), (model_b, opt_b)]:
            opt.zero_grad(set_to_none=True)
            # خسارة تعسفية بسيطة فقط لإظهار أثر الـ decay على حجم الأوزان
            loss = model(dummy_x).pow(2).mean()
            loss.backward()
            opt.step()

    print(f"\nمعيار الأوزان الابتدائي       : {initial_norm:.4f}")
    print(f"بدون weight_decay (النهائي)   : {model_a.weight.norm().item():.4f}")
    print(f"مع weight_decay=0.3 (النهائي) : {model_b.weight.norm().item():.4f}  ← أصغر بوضوح")


if __name__ == "__main__":
    compare_dropout_implementations()
    demonstrate_weight_decay_effect()
```

### 3.6 السلاح الثالث: Early Stopping — أرخص علاج وأكثره فعالية

ربما أبسط تقنية في هذا الفصل، لكنها غالبًا ما تُغفل في تطبيقها الصحيح. الفكرة: راقب `Val Loss` باستمرار، وإذا لم يتحسن لعدد معيّن من الحقبات المتتالية (**Patience**)، أوقف التدريب **وارجع لأفضل نقطة تحقق سُجّلت سابقًا** — وليس فقط آخر نقطة.

```python
"""
early_stopping.py
تطبيق Early Stopping احترافي مع حفظ واسترجاع أفضل حالة للنموذج تلقائيًا.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch.nn as nn


@dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 1e-4
    best_loss: float = field(default=float("inf"), init=False)
    counter: int = field(default=0, init=False)
    best_state_dict: dict | None = field(default=None, init=False)
    should_stop: bool = field(default=False, init=False)
    best_epoch: int = field(default=-1, init=False)

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> None:
        improved = val_loss < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            print(f"✅ تمت استعادة أفضل نسخة من epoch={self.best_epoch} "
                  f"(val_loss={self.best_loss:.4f})")


if __name__ == "__main__":
    # محاكاة سريعة لتوضيح السلوك دون تدريب فعلي
    simulated_val_losses = [2.1, 1.8, 1.5, 1.4, 1.42, 1.45, 1.5, 1.6]
    stopper = EarlyStopping(patience=3, min_delta=1e-3)
    dummy_model = nn.Linear(4, 4)

    for epoch, vloss in enumerate(simulated_val_losses):
        stopper.step(vloss, dummy_model, epoch)
        print(f"epoch={epoch} val_loss={vloss} counter={stopper.counter} "
              f"should_stop={stopper.should_stop}")
        if stopper.should_stop:
            print(f"\n⏹️ توقف عند epoch={epoch}، لكن أفضل نتيجة كانت في epoch={stopper.best_epoch}")
            break
```

> 💡 لاحظ الدرس الضمني هنا: التدريب استمر 5 حقبات بعد أفضل نقطة فعلية (epoch 3) قبل أن يُقرر التوقف (بسبب $patience=3$). لو اكتفينا بأخذ "آخر نموذج" بدل "أفضل نموذج محفوظ"، لكنا استخدمنا نموذجًا أسوأ بوضوح من المتاح فعليًا.

### 3.7 أسلحة إضافية سريعة: Label Smoothing و Data Augmentation

**Label Smoothing:** بدل استخدام هدف One-Hot صارم تمامًا (`[0, 0, 1, 0]`)، نُستخدم نسخة "مُلطَّفة" توزّع جزءًا صغيرًا من الاحتمال على بقية الفئات:

```
y_smooth = (1 − ε) · y_onehot + ε / K          حيث K = عدد الفئات، ε صغيرة (مثلًا 0.1)
```

لماذا هذا مفيد؟ لأن الهدف الصارم (احتمال 1.0 بالضبط) يدفع النموذج نحو إنتاج logits ضخمة جدًا بثقة مفرطة (Overconfidence)، مما قد يضر بالتعميم ويجعل تقديرات الاحتمال غير معايرة جيدًا (Miscalibrated). Label Smoothing يُخفّف هذا الاتجاه بلطف.

**Data Augmentation للنصوص:** توليد نسخ متنوعة اصطناعيًا من نفس بيانات التدريب دون تغيير معناها الجوهري: الترجمة ذهابًا وإيابًا (Back-Translation)، استبدال كلمات بمرادفات (Synonym Replacement)، أو الحذف/الإدراج العشوائي لكلمات قليلة. هذا يُضاعف تنوّع ما يراه النموذج فعليًا دون حاجة لجمع بيانات حقيقية إضافية.

### 3.8 من "الحفظ مقابل الفهم" إلى "كيف نقيس الفهم رقميًا؟"

وصلنا الآن للجزء الثاني من الفصل: بعد أن نُدرّب نموذجًا بشكل صحي (بدون Overfitting خطير)، كيف **نقيس** جودته رقميًا، خاصة لنماذج اللغة؟

في مسائل التصنيف البسيطة، **Accuracy** (نسبة التنبؤات الصحيحة) منطقية: إما توقعت الفئة الصحيحة أو لا. لكن نموذج اللغة لا "يُصنّف" فئة واحدة، بل **يُخرج توزيعًا احتماليًا كاملًا** على كامل المفردات (قد تكون عشرات الآلاف من التوكنز) لكل موضع في النص. السؤال الطبيعي: كيف نُقيّم جودة **توزيع احتمالي كامل**، وليس مجرد قرار واحد صحيح/خاطئ؟

### 3.9 Perplexity: الحيرة كمقياس كمّي

#### الحدس أولًا

تخيّل نموذجين يتنبآن بالكلمة التالية في جملة: "اشتريتُ من السوق تفاحًا و___".

- **النموذج أ** يُعطي احتمال 0.85 لكلمة "موزًا" (منطقية جدًا)، وتوزيع صغير جدًا على بقية الكلمات.
- **النموذج ب** "تائه": يُعطي احتمال 0.05 فقط لكلمة "موزًا"، موزّعًا الباقي بشكل شبه عشوائي على مئات الكلمات.

النموذج أ "أقل حيرة" (Less Perplexed) تجاه الكلمة التالية، والنموذج ب أكثر حيرة بوضوح. **Perplexity** تُترجم هذا الحدس لرقم محدد: **كلما قلّت قيمتها، زادت ثقة النموذج الصحيحة وجودته**.

#### الصيغة الرياضية ولماذا هي ببساطة "Loss مُعاد تلوينه"

الخبر الجيد: أنت تعرف هذه الصيغة فعلًا من الفصل الثاني — إنها ببساطة الأس الطبيعي (exponential) لمتوسط Cross-Entropy Loss:

```
PPL = exp( −1/N · Σᵢ ln P(wᵢ | السياق السابق) )
    = exp(Cross-Entropy Loss بوحدة nats)
```

بمعنى آخر: **Perplexity ليست مقياسًا جديدًا مستقلًا، بل إعادة تفسير لنفس قيمة الخسارة التي تُدرّب عليها نموذجك أصلًا**، بعد تمريرها بدالة أسّية لتُصبح أكثر قابلية للتفسير الحدسي.

#### كيف نُفسّر الرقم الناتج؟

تفسير أنيق: إذا كانت $\mathrm{PPL} = 10$، فهذا يعني تقريبًا أن النموذج "يتصرف كأنه يختار بشكل عشوائي ومتساوي الاحتمال من بين 10 كلمات محتملة" عند كل خطوة تنبؤ. كلما اقتربت PPL من 1 (الحد الأدنى النظري)، كان النموذج أكثر ثقة ودقة ($\mathrm{PPL}=1$ يعني تنبؤًا مؤكدًا بنسبة 100% في كل خطوة — حالة مثالية غير واقعية عمليًا). كمرجع تقريبي: نماذج اللغة الإنجليزية الجيدة على نصوص عامة تُحقق عادة PPL بين 10 و30، بينما النماذج الضعيفة قد تصل لمئات أو آلاف.

```python
"""
perplexity_metrics.py
حساب Perplexity بدقة من Cross-Entropy Loss، مع معالجة صحيحة لرموز الحشو (Padding)،
ومقارنة Perplexity على جمل "متوقَّعة" مقابل جمل "عشوائية".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def perplexity_from_loss(cross_entropy_nats: float) -> float:
    """العلاقة الجوهرية: PPL = e^(loss)، بشرط أن تكون loss بوحدة nats (ln الطبيعي)."""
    return math.exp(cross_entropy_nats)


@torch.no_grad()
def corpus_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor,     # (batch, seq_len)
    pad_token_id: int = 0,
) -> float:
    """
    حساب Perplexity على كامل مجموعة بيانات، مع تجاهل توكنز الحشو تمامًا
    عبر ignore_index — خطوة حرجة: تجاهلها يُحرّف النتيجة بشكل كبير إحصائيًا
    إذا كانت نسبة الحشو عالية (شائع جدًا مع تسلسلات متغيّرة الطول).
    """
    model.eval()
    inputs, targets = token_ids[:, :-1], token_ids[:, 1:]
    logits = model(inputs)  # (batch, seq_len-1, vocab_size)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_token_id,
        reduction="mean",
    )
    return perplexity_from_loss(loss.item())


if __name__ == "__main__":
    vocab_size, seq_len, batch_size = 500, 15, 4

    class TinyLM(nn.Module):
        def __init__(self, vocab_size: int, confident: bool) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, 16)
            self.proj = nn.Linear(16, vocab_size)
            self.confident = confident  # لمحاكاة نموذج "واثق" اصطناعيًا للتوضيح فقط

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.proj(self.embed(x))
            if self.confident:
                logits = logits * 10.0  # تضخيم الفروقات = ثقة أعلى بمن توقعه النموذج
            return logits

    tokens = torch.randint(1, vocab_size, (batch_size, seq_len))

    random_model = TinyLM(vocab_size, confident=False)
    confident_model = TinyLM(vocab_size, confident=True)
    # نسخ نفس الأوزان الابتدائية لضمان مقارنة عادلة لتأثير "الثقة" فقط
    confident_model.load_state_dict(
        {k: v.clone() for k, v in random_model.state_dict().items()}
    )

    ppl_random = corpus_perplexity(random_model, tokens)
    ppl_confident = corpus_perplexity(confident_model, tokens)

    print(f"Perplexity (نموذج عشوائي التنبؤ): {ppl_random:.2f}")
    print(f"Perplexity (نفس الأوزان لكن logits مُضخَّمة): {ppl_confident:.2f}")
    print(f"\n(ملاحظة تعليمية: تضخيم logits عشوائيًا دون تدريب حقيقي "
          f"لا يعني بالضرورة تحسنًا — فقط يُغيّر حدة التوزيع، "
          f"وقد يُسيء للـ PPL إن كانت الثقة في غير محلّها!)")

    # تذكير مباشر بالعلاقة الأساسية
    example_loss = 2.3
    print(f"\nمثال مباشر: Cross-Entropy Loss = {example_loss} nats")
    print(f"=> Perplexity = exp({example_loss}) = {perplexity_from_loss(example_loss):.3f}")
```

> 🔴 **صندوق التعمّق: وحدة القياس — nats مقابل bits**
>
> إن استخدمت `log` الطبيعي (الأساس `e`) كما في `F.cross_entropy` الافتراضية، فالوحدة هي **nats**، والعلاقة `PPL = exp(loss)`. لكن بعض الأدبيات القديمة (المتجذرة في نظرية المعلومات لشانون) تستخدم `log2`، فتكون الوحدة **bits**، والعلاقة تصبح `PPL = 2^loss`. **لا تقارن أبدًا قيم Perplexity من مصادر مختلفة دون التأكد من توحيد القاعدة اللوغاريتمية** — هذا خطأ شائع جدًا عند مقارنة نتائج من أوراق بحثية أو مكتبات مختلفة.

> 🔴 **صندوق التعمّق: لماذا Perplexity "غير قابلة للمقارنة" بين Tokenizers مختلفة؟**
>
> لو قارنّا PPL لنموذجين يستخدمان Tokenizer مختلفًا (أحدهما على مستوى الكلمة، والآخر BPE على مستوى الأجزاء الفرعية Subwords)، فإن "التوكن" نفسه يحمل معنى مختلفًا تمامًا من حيث الكمية المعلوماتية التي يمثّلها. نموذج بتوكنز أصغر (مثل الأحرف) سيُظهر غالبًا PPL لكل توكن أقل ظاهريًا (لأن التنبؤ بحرف واحد تالٍ أسهل من التنبؤ بكلمة كاملة)، لكن هذا لا يعني أنه "أفضل" فعليًا. المقارنة العادلة تتطلب تطبيع PPL بالنسبة لعدد **البايتات أو الأحرف** الفعلية، وليس عدد التوكنز الخام — تقنية تُعرف أحيانًا بـ **Bits-Per-Character (BPC)** أو **Bits-Per-Byte**.

---

## 4. 🧪 مثال محلول خطوة بخطوة

لنبنِ تجربة متكاملة End-to-End: نُدرّب نموذج لغة بسيط على نص قصير (مما يجعل Overfitting شبه مؤكد الحدوث بسرعة بسبب صغر البيانات)، نُلاحظ المشكلة فعليًا عبر منحنيات PPL، ثم نُعالجها، ونُقارن النتيجتين رقميًا وبصريًا.

```python
"""
overfitting_end_to_end.py
تجربة كاملة: توليد Overfitting متعمّد، تشخيصه عبر Perplexity،
ثم علاجه بـ Dropout + Weight Decay + Early Stopping.
نموذج لغة بسيط على مستوى الحرف (character-level) لتسريع التجربة وتوضيحها.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


@dataclass(frozen=True)
class CharLMConfig:
    vocab_size: int
    embed_dim: int = 48
    hidden_dim: int = 96
    dropout: float = 0.0


class CharLM(nn.Module):
    """نموذج لغة بسيط: Embedding -> GRU -> Linear، لغرض توضيحي تعليمي."""

    def __init__(self, cfg: CharLMConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.drop_in = nn.Dropout(cfg.dropout)
        self.gru = nn.GRU(cfg.embed_dim, cfg.hidden_dim, batch_first=True)
        self.drop_out = nn.Dropout(cfg.dropout)
        self.proj = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop_in(self.embed(x))
        out, _ = self.gru(h)
        out = self.drop_out(out)
        return self.proj(out)


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> torch.Tensor:
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def batchify(data: torch.Tensor, seq_len: int, batch_size: int) -> torch.Tensor:
    n_chunks = (len(data) - 1) // (seq_len * batch_size)
    usable = n_chunks * seq_len * batch_size
    return data[:usable].view(batch_size, -1)


@torch.no_grad()
def eval_perplexity(model: nn.Module, data: torch.Tensor, seq_len: int) -> float:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, data.size(1) - seq_len - 1, seq_len):
        xb = data[:, i : i + seq_len]
        yb = data[:, i + 1 : i + seq_len + 1]
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        total_loss += loss.item() * yb.numel()
        total_tokens += yb.numel()
    return math.exp(total_loss / total_tokens)


def run_training(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    seq_len: int,
    num_epochs: int,
    weight_decay: float = 0.0,
) -> tuple[list[float], list[float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
    train_hist, val_hist = [], []

    for epoch in range(num_epochs):
        model.train()
        for i in range(0, train_data.size(1) - seq_len - 1, seq_len):
            xb = train_data[:, i : i + seq_len]
            yb = train_data[:, i + 1 : i + seq_len + 1]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_ppl = eval_perplexity(model, train_data, seq_len)
        val_ppl = eval_perplexity(model, val_data, seq_len)
        train_hist.append(train_ppl)
        val_hist.append(val_ppl)
        gap_marker = "⚠️" if (val_ppl - train_ppl) > train_ppl else ""
        print(f"Epoch {epoch+1:02d} | Train PPL={train_ppl:7.2f} | Val PPL={val_ppl:7.2f} {gap_marker}")

    return train_hist, val_hist


if __name__ == "__main__":
    text = (
        "في مدينة قديمة جدا كان هناك حكيم يجلس كل يوم تحت شجرة كبيرة "
        "يستمع الى اسئلة الناس ويجيب عليها بحكمة عميقة وبساطة شديدة "
    ) * 25
    split = int(0.8 * len(text))
    train_text, val_text = text[:split], text[split:]

    stoi, itos = build_vocab(text)
    train_ids = encode(train_text, stoi)
    val_ids = encode(val_text, stoi)

    seq_len, batch_size = 32, 8
    train_batches = batchify(train_ids, seq_len, batch_size)
    val_batches = batchify(val_ids, seq_len, batch_size)

    print("=== تجربة 1: بدون Regularization (Overfitting متوقَّع بقوة) ===")
    model_plain = CharLM(CharLMConfig(vocab_size=len(stoi), dropout=0.0))
    train_hist_plain, val_hist_plain = run_training(
        model_plain, train_batches, val_batches, seq_len, num_epochs=20
    )

    print("\n=== تجربة 2: مع Dropout=0.3 + Weight Decay=0.1 ===")
    model_reg = CharLM(CharLMConfig(vocab_size=len(stoi), dropout=0.3))
    train_hist_reg, val_hist_reg = run_training(
        model_reg, train_batches, val_batches, seq_len,
        num_epochs=20, weight_decay=0.1,
    )

    print("\n=== الخلاصة المقارنة ===")
    gap_plain = val_hist_plain[-1] - train_hist_plain[-1]
    gap_reg = val_hist_reg[-1] - train_hist_reg[-1]
    print(f"بدون Regularization: فجوة PPL النهائية = {gap_plain:.2f}")
    print(f"مع Regularization  : فجوة PPL النهائية = {gap_reg:.2f}")
    print(f"\n(الهدف ليس أقل Train PPL، بل أصغر فجوة مع أفضل Val PPL ممكن)")
```

**ما الذي يجب أن تلاحظه عمليًا عند التشغيل؟** في التجربة الأولى، ستجد `Train PPL` ينخفض بسرعة ملحوظة (ربما لقيم منخفضة جدًا بسبب تكرار النص)، بينما `Val PPL` يتوقف عن التحسن أو يبدأ بالتذبذب صعودًا بعد عدة حقبات — الفجوة تكبر بوضوح. في التجربة الثانية، رغم أن `Train PPL` قد لا ينخفض بنفس الحدة، فإن الفجوة النهائية بين Train وVal يجب أن تكون أصغر بوضوح — وهذا بالضبط المؤشر الذي يهمّنا فعليًا.

---

## 5. 💡 نصائح وحيل (Tips & Tricks)

- **احكم دائمًا بـ"الفجوة" لا بـ"القيمة المطلقة":** نموذج بـ $Train \mathrm{PPL}=15, Val \mathrm{PPL}=16$ أفضل عمليًا بكثير من نموذج بـ $Train \mathrm{PPL}=3, Val \mathrm{PPL}=40$ — رغم أن الأول له Train PPL أسوأ ظاهريًا.
- **في LLM الحديثة جدًا، Underfitting أشيع من Overfitting الكلاسيكي:** بفضل كميات بيانات التدريب الهائلة (تريليونات التوكنز) مقارنة بعدد البارامترات، كثير من النماذج الكبيرة اليوم لم "تحفظ" بياناتها، بل لا تزال "تتعلم" منها — هذا جوهر Scaling Laws التي سنتعمّق فيها لاحقًا (الفصل 22).
- **قارن Perplexity فقط ضمن نفس الـ Tokenizer ونفس مجموعة الاختبار** — المقارنات عبر Tokenizers مختلفة مُضلِّلة كما شرحنا في صندوق التعمّق.
- **لا تُفرط في Dropout على البيانات الضخمة:** إن كانت بياناتك أكبر من قدرة النموذج على حفظها أصلًا، فإن Dropout قد يُبطئ التقارب دون فائدة حقيقية في التعميم.
- **استخدم `ignore_index` دائمًا** عند حساب Loss/PPL على بيانات تحتوي Padding — نسيان هذا يُحرّف الأرقام بشكل كبير خاصة مع تسلسلات متفاوتة الطول بشدة.

---

## 6. ⚠️ أخطاء شائعة ومصائد (Common Pitfalls)

### الخطأ 1: نسيان التبديل بين `model.eval()` و`model.train()`

```python
# ❌ خطأ: التقييم يحدث بينما Dropout/BatchNorm لا يزالان في وضع "تدريب"
def evaluate(model, loader):
    for xb, yb in loader:
        preds = model(xb)   # Dropout يُطفئ عصبونات هنا أيضًا بالخطأ، نتيجة غير موثوقة!
```

```python
# ✅ صحيح
def evaluate(model, loader):
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb)
    model.train()  # أعده لوضع train قبل متابعة حلقة التدريب
```

### الخطأ 2: تسريب بيانات عبر حساب إحصائيات التطبيع قبل التقسيم

```python
# ❌ خطأ: حساب mean/std على كل البيانات، بما فيها val/test، قبل التقسيم
mean, std = all_data.mean(), all_data.std()
normalized = (all_data - mean) / std
train, val, test = split(normalized)
```

```python
# ✅ صحيح: قسّم أولًا، ثم احسب الإحصائيات من Train فقط
train, val, test = split(all_data)
mean, std = train.mean(), train.std()
train = (train - mean) / std
val = (val - mean) / std      # يستخدم mean/std من train حصرًا
test = (test - mean) / std
```

### الخطأ 3: استخدام Test Set لاختيار Hyperparameters

```python
# ❌ خطأ منهجي خطير جدًا
for lr in [1e-3, 3e-4, 1e-4]:
    model = train(lr=lr)
    test_acc = evaluate(model, test_loader)    # تسريب! قرار مبني على test
    if test_acc > best_acc:
        best_lr = lr
```

```python
# ✅ صحيح: Validation لاتخاذ القرار، Test فقط للتقرير النهائي مرة واحدة
for lr in [1e-3, 3e-4, 1e-4]:
    model = train(lr=lr)
    val_acc = evaluate(model, val_loader)
    if val_acc > best_acc:
        best_lr = lr

final_model = train(lr=best_lr)
final_test_acc = evaluate(final_model, test_loader)  # مرة واحدة، في النهاية فقط
```

### الخطأ 4: الاعتماد فقط على Accuracy لتقييم نموذج لغوي توليدي

```python
# ❌ غير كافٍ ومُضلِّل لنماذج اللغة
accuracy = (predictions == targets).float().mean()
```

```python
# ✅ أفضل: Perplexity كمقياس أساسي، مع مقاييس تكميلية حسب المهمة لاحقًا
ppl = corpus_perplexity(model, val_tokens, pad_token_id=PAD_ID)
```

### الخطأ 5: مقارنة Perplexity محسوبة بقواعد لوغاريتمية مختلفة

```python
# ❌ خطأ خفي وشائع: افتراض أن كل PPL محسوبة بنفس الطريقة
# بعض المكتبات تستخدم log2 بدل ln دون توضيح كافٍ في التوثيق!
ppl_from_source_a = 2 ** loss_in_bits   # bits
ppl_from_source_b = math.exp(loss_in_nats)  # nats
# مقارنة هذين الرقمين مباشرة = خطأ منهجي!
```

```python
# ✅ صحيح: وحّد القاعدة اللوغاريتمية أولًا قبل أي مقارنة
# nats -> bits: bits_loss = nats_loss / ln(2)
# bits -> nats: nats_loss = bits_loss * ln(2)
nats_loss_from_b = loss_in_bits * math.log(2)
ppl_unified = math.exp(nats_loss_from_b)   # الآن قابلة للمقارنة مع ppl_from_source_b أعلاه
```

---

## 7. ⚖️ جدول مقارنة: تقنيات Regularization

| التقنية | متى تُستخدم | التكلفة الحاسوبية | الأثر الرئيسي | ملاحظة |
|---|---|---|---|---|
| **L2 / Weight Decay** | شبه دائم، افتراضي خفيف | شبه معدومة | يُقلّص حجم الأوزان تدريجيًا | طبّقها عبر AdamW المنفصل، لا الطريقة القديمة |
| **L1** | عند الحاجة لتخفيف فعلي (Sparsity) | شبه معدومة | يُصفّر أوزانًا بالكامل | أقل شيوعًا في الشبكات العميقة الحديثة |
| **Dropout** | شبكات متوسطة/كبيرة، بيانات محدودة | يُبطئ التقارب قليلًا | يمنع Co-adaptation | أقل أهمية مع بيانات هائلة جدًا |
| **Early Stopping** | شبه دائم | شبه معدومة (حفظ Checkpoint فقط) | يختار أفضل نقطة توقف | يتطلب الاحتفاظ بنسخ من الأوزان |
| **Data Augmentation** | بيانات محدودة | وقت تحضير إضافي | يزيد التنوّع الفعّال للبيانات | يتطلب جهدًا هندسيًا لكل نوع بيانات |
| **Label Smoothing** | تصنيف، ترجمة، توليد | شبه معدومة | يمنع الثقة المفرطة | تأثير خفيف لكنه متّسق تجريبيًا |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] قسّمت البيانات إلى Train/Val/Test **قبل** أي معالجة مسبقة أو حساب إحصائيات.
- [ ] لم تلمس Test Set إطلاقًا حتى اكتمال كل القرارات التطويرية.
- [ ] رسمت Train وVal Loss/PPL معًا، وتفقدت الفجوة بينهما وليس القيم المطلقة فقط.
- [ ] استدعيت `model.eval()`/`model.train()` بشكل متسق عند التبديل بين التدريب والتقييم.
- [ ] طبّقت Early Stopping مع حفظ **أفضل** Checkpoint، لا مجرد إيقاف التدريب.
- [ ] تستخدم Perplexity لتقييم نماذج اللغة، وتتحقق من قاعدتها اللوغاريتمية عند أي مقارنة.
- [ ] استخدمت `ignore_index` لرموز الحشو عند حساب Loss/PPL.
- [ ] لم تُقارن Perplexity بين نماذج بـ Tokenizers مختلفة دون تطبيع مناسب (BPC مثلًا).
- [ ] ضبطت شدة Regularization (Dropout/Weight Decay) بما يتناسب مع حجم بياناتك الفعلي.
- [ ] تحققت أن أي تحسّن في Train Loss يصاحبه تحسّن (أو ثبات) في Val Loss، لا تدهور.

---

## 9. 🎯 أسئلة مقابلات شخصية

**س1: اشرح تفكيك الخطأ إلى Bias وVariance، وكيف يرتبط هذا بظاهرتي Underfitting وOverfitting؟**

> خطأ التعميم المتوقع لأي نموذج يُمكن تفكيكه إلى `Bias² + Variance + Noise المتأصل`. Bias العالي يعني أن النموذج بسيط جدًا بنيويًا بحيث لا يستطيع التقاط الأنماط الحقيقية حتى لو رأى بيانات تدريب كافية — وهذا هو جوهر Underfitting. Variance العالي يعني أن النموذج حساس جدًا لتفاصيل عينة التدريب المحددة التي رآها، لدرجة أن تغيير العينة (أو استخدام بيانات اختبار جديدة) يُنتج تنبؤات مختلفة جدًا — وهذا هو جوهر Overfitting. المقايضة بينهما تعني أن تقليل أحدهما عادة يزيد الآخر، ومهمتنا كمهندسين هي إيجاد التوازن الأمثل عبر أدوات مثل Regularization.

**س2: لماذا تُقسّم على `(1-p)` في Inverted Dropout تحديدًا أثناء التدريب وليس الاستدلال؟**

> لأن الهدف هو الحفاظ على **التوقع الرياضي** لمخرجات الطبقة ثابتًا بين مرحلتي التدريب والاستدلال. أثناء التدريب، إطفاء نسبة `p` من العصبونات عشوائيًا يُقلّص مجموع المخرجات بمعامل `(1-p)` تقريبًا في المتوسط. القسمة الفورية على `(1-p)` تُعوّض هذا التقليص داخل مرحلة التدريب نفسها، بحيث عند الاستدلال — حيث لا يوجد أي Dropout ونستخدم الشبكة بكامل طاقتها — لا نحتاج لأي معامل تصحيح إضافي. هذا يُبسّط كود الاستدلال بشكل كبير ويضمن اتساقًا إحصائيًا بين الحالتين.

**س3: ما العلاقة الدقيقة بين Cross-Entropy Loss وPerplexity؟ ولماذا نحتاج مقياسًا منفصلاً أصلًا إن كانا مرتبطين رياضيًا بهذا الشكل المباشر؟**

> Perplexity = exp(Cross-Entropy Loss) عند استخدام اللوغاريتم الطبيعي. رغم أن العلاقة مباشرة رياضيًا (إعادة تحويل أُسّي بسيط)، فإن Perplexity تمنحنا **تفسيرًا حدسيًا** أوضح بكثير من رقم Loss الخام: فهي تُقارب "العدد الفعّال من الخيارات المتساوية الاحتمال" التي يتردد النموذج بينها عند كل تنبؤ، وهذا أسهل للفهم والمقارنة بين النماذج من قيمة لوغاريتمية مجردة. كما أن Perplexity هي المقياس المعياري تاريخيًا في أدبيات نمذجة اللغة، مما يجعلها ضرورية للتواصل والمقارنة مع الأبحاث المنشورة.

**س4: لماذا يُعتبر "تسريب بيانات الاختبار" (Test Set Leakage) خطأً منهجيًا خطيرًا حتى لو كان غير مقصود؟**

> لأن قيمة Test Set الأساسية تكمن في كونها **لم تؤثر على أي قرار تطويري إطلاقًا** — وهذا ما يجعل النتيجة عليها تقديرًا نزيهًا وغير متحيّز للأداء الحقيقي على بيانات جديدة تمامًا. بمجرد استخدام أي معلومة من Test Set (حتى بشكل غير مباشر، كحساب إحصائيات تطبيع عليها، أو اختيار Hyperparameter بناءً على أدائها)، يتسرب "علم" عن توزيع تلك البيانات إلى عملية التطوير، فيصبح النموذج مُحسَّنًا (ولو جزئيًا) تجاهها تحديدًا. النتيجة: تقدير متفائل بشكل مُضلِّل لن يتكرر فعليًا عند النشر على بيانات حقيقية جديدة لم يرها أحد من قبل.

**س5: في أي الظروف يصبح Overfitting التقليدي أقل أهمية، وما البديل الذي يحل محله كمصدر قلق رئيسي؟**

> عندما يكون حجم بيانات التدريب (بالتوكنز الفريدة) أكبر بكثير نسبيًا من عدد بارامترات النموذج — وهو واقع تدريب معظم LLM الحديثة المتوافقة مع مبادئ Chinchilla Scaling Laws. في هذه الحالة يرى النموذج كل نمط لغوي مرة واحدة أو قليلًا جدًا، فيصعب عليه "حفظ" أمثلة بعينها حرفيًا، وتُصبح المشكلة الأكبر عادة **Underfitting** — أي أن النموذج لم يُدرَّب بما يكفي بالنسبة لقدرته الاستيعابية (سعته)، وبالتالي الحل يكون في مزيد من البيانات أو التدريب الأطول أو زيادة حجم النموذج، وليس في تطبيق المزيد من Regularization.

---

## 10. 🧪 تمرين عملي (Mini-Project)

**المهمة: "محقق Overfitting الآلي" — أداة تشخيص تلقائية لمنحنيات التدريب**

ابنِ دالة تُحلّل منحنيات Train/Val Loss تلقائيًا وتُصدر تشخيصًا وتوصية عملية، دون تدخل بشري.

```python
"""
overfitting_detector.py — هيكل بداية للتمرين
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class DiagnosisResult(Enum):
    HEALTHY = auto()
    UNDERFITTING = auto()
    OVERFITTING = auto()
    DIVERGING = auto()


@dataclass(frozen=True)
class DiagnosisReport:
    result: DiagnosisResult
    final_train_loss: float
    final_val_loss: float
    gap: float
    recommendation: str


def diagnose_training(
    train_losses: list[float],
    val_losses: list[float],
    *,
    gap_ratio_threshold: float = 0.3,   # نسبة الفجوة إلى train_loss لاعتبارها Overfitting
    high_loss_threshold: float = 1.0,
) -> DiagnosisReport:
    """
    TODO: اكتب منطق التشخيص بالخطوات التالية:

    1. gap = val_losses[-1] - train_losses[-1]
    2. gap_ratio = gap / max(train_losses[-1], 1e-8)
    3. تحقق من DIVERGING أولًا: هل train_losses[-1] أكبر من train_losses في منتصف
       التدريب تقريبًا (مثلًا train_losses[len(train_losses)//2])؟
    4. تحقق من UNDERFITTING: train_losses[-1] مرتفع (> high_loss_threshold)
       و gap_ratio صغيرة نسبيًا (النموذج سيء على الطرفين بالتساوي تقريبًا)
    5. تحقق من OVERFITTING: gap_ratio > gap_ratio_threshold
    6. إن لم تنطبق أي حالة أعلاه: HEALTHY

    لكل حالة، أنشئ توصية نصية دقيقة وعملية (انظر الأمثلة في نص الفصل أعلاه
    كمرجع لصياغة التوصيات).
    """
    raise NotImplementedError


def plot_diagnosis(
    train_losses: list[float], val_losses: list[float], report: DiagnosisReport
) -> None:
    """
    TODO: استخدم matplotlib لرسم المنحنيين معًا، مع:
    - عنوان يتضمن نتيجة التشخيص (report.result.name)
    - تظليل خلفية بلون يعكس الحالة (أخضر فاتح=HEALTHY، أحمر فاتح=OVERFITTING،
      برتقالي فاتح=UNDERFITTING، أحمر غامق=DIVERGING)
    - نص التوصية كعنوان فرعي (subtitle) أسفل العنوان الرئيسي
    """
    raise NotImplementedError


if __name__ == "__main__":
    scenarios = {
        "healthy":      ([2.5, 1.8, 1.2, 0.9, 0.7], [2.6, 1.9, 1.3, 1.0, 0.75]),
        "overfitting":  ([2.5, 1.5, 0.8, 0.3, 0.1], [2.6, 1.8, 1.5, 1.7, 2.0]),
        "underfitting": ([2.5, 2.3, 2.2, 2.15, 2.1], [2.6, 2.4, 2.3, 2.25, 2.2]),
        "diverging":    ([2.5, 3.0, 4.5, 6.0, 9.0], [2.6, 3.1, 4.6, 6.2, 9.5]),
    }

    for name, (train_l, val_l) in scenarios.items():
        report = diagnose_training(train_l, val_l)
        status = "✅" if report.result == DiagnosisResult.HEALTHY else "⚠️"
        print(f"{status} [{name}] → {report.result.name}: {report.recommendation}")

    # تحدٍّ إضافي: جرّب تصميم سيناريو "حدّي" يقع بين Healthy وOverfitting،
    # واختبر حساسية عتبة gap_ratio_threshold — هل 0.3 عتبة مناسبة دائمًا؟
    # متى قد تحتاج لتعديلها حسب طبيعة المهمة (تصنيف بسيط vs نموذج لغة ضخم)؟
```

---

## 11. 🔗 جسر للفصل التالي

بهذا نكون قد أتممنا ثلاثية متكاملة: **كيف تتعلم الشبكة** (Backpropagation)، **كيف تُحسَّن بذكاء** (Optimizers)، و**كيف نتأكد أنها تتعلم بصدق لا تحفظ، وكيف نقيس ذلك رقميًا** (Regularization وPerplexity). لكن كل هذا بقي حتى الآن في عالم نظري مُبسّط: شبكات صغيرة، بيانات اصطناعية أو نصوص قصيرة جدًا، تدريب في ثوانٍ معدودة.

نماذج اللغة الحقيقية تحتوي مليارات البارامترات، وتتطلب تدريبًا على آلاف الساعات من حوسبة GPU/TPU موزّعة. قبل الانتقال لعالم التضمينات (Embeddings) والمحوّلات (Transformers)، نحتاج أولًا أن نُتقن **الأدوات العملية والبنية التحتية الحسابية**: كيف نُدير الذاكرة بكفاءة على GPU، كيف نُقدّر حجم الذاكرة وتكلفة FLOPs *قبل* بدء أي تجربة كبيرة، وكيف نستخدم أدوات PyTorch الحديثة (Mixed Precision، `torch.compile`) لتسريع كل شيء دون التضحية بالدقة — موضوع الفصل الخامس القادم والأخير في الجزء الأول: **"أساسيات PyTorch العملية والبنية التحتية الحسابية"**.

---

## 12. 📚 مراجع للتعمّق

| المرجع | النوع | الرابط/المصدر |
|---|---|---|
| Srivastava et al. (2014), *"Dropout: A Simple Way to Prevent Neural Networks from Overfitting"* | ورقة تأسيسية | JMLR, الورقة الأصلية لـ Dropout |
| Krogh & Hertz (1992), *"A Simple Weight Decay Can Improve Generalization"* | ورقة كلاسيكية | NeurIPS 1992 |
| Szegedy et al. (2016), *"Rethinking the Inception Architecture"* (Label Smoothing) | ورقة بحثية | CVPR 2016 |
| Geman, Bienenstock & Doursat (1992), *"Neural Networks and the Bias/Variance Dilemma"* | ورقة تأسيسية نظرية | Neural Computation |
| Jurafsky & Martin, *"Speech and Language Processing"*, فصل Language Modeling | كتاب مرجعي | متاح مجانًا عبر موقع المؤلفين |
| Goodfellow, Bengio, Courville, *"Deep Learning"*, Chapter 7: Regularization | كتاب مرجعي | deeplearningbook.org (مجاني) |
| CS224n — Stanford, *"Language Modeling and Perplexity"* | محاضرة/ملاحظات | web.stanford.edu/class/cs224n |

==================================================================================

---

- **تجربة Python:** [`chapter_04.py`](../../../book_code/examples/chapters/chapter_04.py)
- **دفتر تفاعلي:** [`chapter_04.ipynb`](../../../book_code/notebooks/chapters/chapter_04.ipynb)
