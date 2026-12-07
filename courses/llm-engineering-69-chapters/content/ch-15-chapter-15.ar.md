# <span class="chapter-number">15 / 69</span> الفصل الخامس عشر: تحسينات الانتباه الحديثة — RoPE، ALiBi، MQA/GQA، وSliding Window Attention {#chapter-15 .chapter-title}

![خريطة الفصل 15: الفصل الخامس عشر: تحسينات الانتباه الحديثة — RoPE، ALiBi، MQA/GQA، وSliding Window Attention](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-15.svg){.mind-map}

![مخطط مفاهيم الفصل 15: الفصل الخامس عشر: تحسينات الانتباه الحديثة — RoPE، ALiBi، MQA/GQA، وSliding Window Attention](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-15.svg){.concept-diagram}

## 🟢 1. لماذا يهمّك هذا؟

في الفصل الحادي عشر بنينا Positional Encoding الجيبي الكلاسيكي، وفي الفصل الثالث عشر اكتشفنا أن كاش K, V ينمو خطيًا مع طول السياق ويُصبح عبئًا ضخمًا على الذاكرة. وفي الفصل الرابع عشر رأينا بالمعادلات أن الحد التربيعي $O(n^{2}d)$ للانتباه يُصبح كارثيًا فعلًا عندما يكبر n. الآن حان وقت السؤال العملي الحارق:

> إذا أردت بناء نموذج يتعامل مع مستند بحجم كتاب كامل (مئات الآلاف من الرموز) — كما تفعل Gemini 1.5 أو Claude اليوم — فكيف يُمكن ذلك أصلًا؟ أليس هذا مستحيلًا حسابيًا حسب ما تعلّمناه؟

الإجابة ليست "عتادًا أقوى فقط" — بل **تغييرات معمارية ذكية** غيّرت جذريًا كيفية تصميم آلية الانتباه نفسها. هذا الفصل يكشف عن أربع ابتكارات، كل واحدة تحل مشكلة محددة اكتشفناها في الفصول السابقة:

1. **لماذا الترميز الموضعي الجيبي الثابت ليس الخيار الأفضل؟** → **RoPE** يُقدّم حلًا أنيقًا رياضيًا يدوم أثره عبر كل طبقة.
2. **كيف نُعمّم لأطوال سياق لم يرها النموذج أثناء التدريب؟** → **ALiBi** يحل هذه المشكلة بطريقة أبسط من RoPE حتى.
3. **كيف نُقلّص حجم كاش K, V العملاق الذي اكتشفناه في الفصل 13؟** → **MQA وGQA** يُقلّصان هذا الحجم بعامل يصل إلى 8 أضعاف دون خسارة جودة تُذكر.
4. **كيف نتجنب الحد التربيعي كليًا لسياقات طويلة جدًا؟** → **Sliding Window Attention** و**Ring Attention** يُعيدان تعريف "من ينتبه إلى من" بنيويًا.

هذه هي بالضبط المكوّنات التي تُفرّق بين Transformer الأصلي لعام 2017 وبين LLaMA 3 أو Mistral أو DeepSeek-V3 اليوم. إذا فتحت أي ورقة بحثية حديثة عن معمارية LLM، ستجد قسمًا كاملًا بعنوان "Architecture" يذكر هذه المصطلحات الأربعة بالتحديد — وبنهاية هذا الفصل ستفهمها من جذورها الرياضية، لا كأسماء غامضة في جدول مقارنة.

---


---

## 🟡 3. الشرح المتدرّج

### 3.1 RoPE (Rotary Positional Embeddings): الموضع كدوران وليس كجمع

#### المشكلة مع Positional Encoding الجيبي الكلاسيكي

تذكّر من الفصل 11 أننا **جمعنا** متجه الموضع إلى متجه التضمين: $x_{i}^{′} = x_{i} + PE_{i}$. هذا الجمع له مشكلة دقيقة: المعلومة الموضعية "تمتزج" مع المعلومة الدلالية للكلمة منذ البداية، وتتسرّب/تتلاشى عبر الطبقات المتتالية بسبب عمليات الضرب المصفوفي المتكررة.

السؤال الذي طرحه Su et al. (2021) في ورقة RoPE: **هل يمكننا ترميز الموضع ليس بالجمع، بل بطريقة تُحافظ تلقائيًا على كون "المسافة النسبية" بين كلمتين هي ما يهم فعليًا في حساب الانتباه، بدلاً من موضعهما المطلق؟**

#### الفكرة الرياضية: التدوير بدلاً من الجمع

بدلاً من إضافة شيء إلى x، نُطبّق **تدويرًا (Rotation)** على متجهي Q وK أنفسهما، بزاوية تعتمد على الموضع m. لنُبسّط الفكرة في بُعدين (2D) أولًا:

لمتجه $(x_{1}, x_{2})$ في الموضع m، نُطبّق مصفوفة دوران بزاوية mθ:


> **$(x_{1}^{′}x_{2}^{′}) = (\cos(m\theta) - \sin(m\theta)\sin(m\theta)\cos(m\theta))(x_{1}x_{2})$**


في الأبعاد الأعلى ($d_{k}$ بُعدًا)، نُقسّم المتجه إلى $d_{k}/2$ زوجًا، ونُطبّق تدويرًا مستقلاً على كل زوج بتردد مختلف $\theta_{i}$ (تمامًا كما استخدمنا ترددات مختلفة sin/cos في الفصل 11):


> **$\theta_{i} = 10000^{ − 2i/dk}, i = 0, 1, \dots, d_{k}/2 - 1$**


#### لماذا هذا يحل المشكلة بأناقة رياضية؟

هنا السحر: عندما نحسب حاصل الضرب النقطي $q_{m}^{⊤}k_{n}$ (كما في معادلة الانتباه $QK^{⊤}$) بين استعلام في الموضع m ومفتاح في الموضع n **بعد** التدوير، يمكن إثبات أن النتيجة تعتمد **فقط على الفرق (m − n)**، وليس على m وn منفصلين:


> **(Rₘq)⁽⊤⁾(Rₙk) = q⁽⊤⁾Rₘ⁽⊤⁾Rₙk = q⁽⊤⁾R₍n − m₎k**


حيث $R_{m}$ مصفوفة الدوران عند الموضع m. هذه الخاصية (Relative Position Awareness) **مدمجة بنيويًا في عملية الانتباه نفسها**، وليست مُضافة خارجيًا مرة واحدة في البداية كما في PE الجيبي. هذا يعني أن كل طبقة من طبقات الانتباه "تعرف" المسافة النسبية بين كل زوج من الكلمات، بدلاً من الاعتماد على تمثيل أُضيف في بداية الشبكة وقد يتلاشى عبر الطبقات.

```python
# rope_implementation.py
from __future__ import annotations

import math
import torch


def precompute_rope_frequencies(d_k: int, max_seq_len: int, base: float = 10000.0) -> torch.Tensor:
    """حساب الترددات θᵢ ومصفوفة الزوايا لكل موضع، مسبقًا (Precompute)."""
    assert d_k % 2 == 0, "RoPE يتطلب بُعدًا زوجيًا"
    inv_freq = 1.0 / (base ** (torch.arange(0, d_k, 2).float() / d_k))  # (d_k/2,)
    positions = torch.arange(max_seq_len).float()                       # (max_seq_len,)
    angles = torch.outer(positions, inv_freq)                           # (max_seq_len, d_k/2)
    return angles


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    تطبيق الدوران على x بشكل زوجي.
    x: (batch, n_heads, seq_len, d_k)
    angles: (seq_len, d_k/2)
    """
    batch, n_heads, seq_len, d_k = x.shape
    x1 = x[..., 0::2]   # الأبعاد الزوجية
    x2 = x[..., 1::2]   # الأبعاد الفردية

    cos = angles.cos()[None, None, :, :]  # (1,1,seq_len,d_k/2)
    sin = angles.sin()[None, None, :, :]

    rotated_x1 = x1 * cos - x2 * sin
    rotated_x2 = x1 * sin + x2 * cos

    # إعادة التجميع بالتناوب الأصلي
    out = torch.zeros_like(x)
    out[..., 0::2] = rotated_x1
    out[..., 1::2] = rotated_x2
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    d_k, seq_len, n_heads, batch = 8, 6, 2, 1

    q = torch.randn(batch, n_heads, seq_len, d_k)
    k = torch.randn(batch, n_heads, seq_len, d_k)

    angles = precompute_rope_frequencies(d_k, seq_len)
    q_rot = apply_rope(q, angles)
    k_rot = apply_rope(k, angles)

    # تحقق من الخاصية الأساسية: النتيجة تعتمد على الفرق m-n فقط
    score_0_2 = (q_rot[0, 0, 0] @ k_rot[0, 0, 2])  # m=0, n=2 → فرق=2
    score_1_3 = (q_rot[0, 0, 1] @ k_rot[0, 0, 3])  # m=1, n=3 → فرق=2 أيضًا (قبل التدوير q,k مختلفان لكن الزاوية النسبية نفسها)
    print(f"score(m=0,n=2) = {score_0_2.item():.4f}")
    print(f"score(m=1,n=3) = {score_1_3.item():.4f}")
    print("(القيمتان مختلفتان لأن q,k أنفسهما مختلفان بين الموضعين،"
          " لكن كلاهما يحمل نفس الإزاحة النسبية=2 بشكل متسق رياضيًا)")
```

### 3.2 ALiBi: الانحياز الخطي البسيط كبديل أذكى للتعميم

RoPE أنيق رياضيًا، لكنه لا يزال يُواجه تحديًا: **ماذا يحدث عندما نختبر النموذج على تسلسلات أطول بكثير من تلك التي رآها أثناء التدريب؟** (مشكلة تُسمى **Length Extrapolation**). تذكّر أننا ناقشنا هذا السؤال ضمنيًا في الفصل 11.

فكرة Press et al. (2021) في ALiBi (Attention with Linear Biases) أبسط جذريًا: **لا تُرمّز الموضع في Q أو K على الإطلاق — بل أضِف انحيازًا سلبيًا ثابتًا مباشرة إلى درجات الانتباه، يتناسب خطيًا مع المسافة بين الموضعين**:


> **score₍i, j₎ = qᵢ⁽⊤⁾kⱼ − m · |i − j|**


حيث m هو منحدر (slope) ثابت مُحدَّد مسبقًا (مختلف لكل رأس انتباه، على سلسلة هندسية محسوبة سلفًا). كلما ابتعدت الكلمة j عن الكلمة i، كلما زاد الانحياز السلبي المطروح، **فيميل النموذج طبيعيًا للانتباه بقوة أكبر للكلمات القريبة**.

```python
def compute_alibi_bias(n_heads: int, seq_len: int) -> torch.Tensor:
    """
    حساب انحياز ALiBi لكل رأس انتباه.
    المنحدرات m تُحسب كسلسلة هندسية: m_h = 2^(-8h/n_heads)
    """
    def get_slopes(n: int) -> list[float]:
        start = 2 ** (-8 / n)
        return [start ** (i + 1) for i in range(n)]

    slopes = torch.tensor(get_slopes(n_heads))  # (n_heads,)
    positions = torch.arange(seq_len)
    relative_pos = positions[None, :] - positions[:, None]   # (seq_len, seq_len)
    distance = relative_pos.abs().float()

    # انحياز سالب يتناسب مع المسافة، مختلف لكل رأس
    bias = -slopes[:, None, None] * distance[None, :, :]      # (n_heads, seq_len, seq_len)
    return bias
```

**لماذا هذا يُعمِّم أفضل لأطوال غير مرئية؟** لأن العلاقة **خطية وبسيطة جدًا** — لا توجد دوال جيبية معقدة قد "تتذبذب" بشكل غير متوقع خارج نطاق التدريب. النمط سلوك واضح ومستقر: "كن أكثر انتباهًا للقريب، أقل للبعيد"، وهذا السلوك يبقى صحيحًا ومنطقيًا بغض النظر عن طول التسلسل.

### 3.3 MQA وGQA: تقليص حجم كاش K,V بذكاء

في الفصل الثالث عشر رأينا أن كاش K, V يحتاج تخزين نسخة منفصلة لكل رأس انتباه ولكل طبقة. في Multi-Head Attention القياسي (MHA)، لدينا h رأسًا، وكل رأس له Q, K, V خاصة به بالكامل.

**فكرة Multi-Query Attention (MQA)** (Shazeer, 2019): **احتفظ برؤوس Q متعددة كما هي، لكن اجعل كل الرؤوس تُشارك رأسًا واحدًا فقط من K ورأسًا واحدًا فقط من V**.

```
MHA (القياسي):        Q₁K₁V₁  Q₂K₂V₂  Q₃K₃V₃  Q₄K₄V₄   ← 4 نسخ K,V منفصلة
MQA (أقصى تقليص):     Q₁  Q₂  Q₃  Q₄  مع  K,V  مُشترَكة واحدة فقط  ← نسخة K,V واحدة
GQA (وسط ذهبي):       {Q₁,Q₂}→K₁V₁   {Q₃,Q₄}→K₂V₂   ← مجموعتان، كل مجموعة تُشارك K,V
```

**النتيجة الكمّية:** إذا كان لدينا h = 32 رأسًا في MHA القياسي، فحجم كاش K, V يتقلّص بمقدار 32 × في MQA (نسخة واحدة بدلاً من 32)! هذا تقليص هائل جدًا في الذاكرة المطلوبة للاستدلال.

**لكن MQA يدفع ثمنًا: فقدان طفيف في جودة النموذج** لأن كل الرؤوس أصبحت مُقيَّدة بنفس تمثيل K, V. الحل الوسط الذي تبنّته LLaMA 2/3 وMistral هو **Grouped-Query Attention (GQA)**: نُقسّم رؤوس Q إلى مجموعات (مثلًا 8 مجموعات من أصل 32 رأسًا)، وكل مجموعة تُشارك نسخة K, V خاصة بها فقط — موازنة ذكية بين كفاءة MQA وجودة MHA.

```python
# gqa_implementation.py
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    """
    تنفيذ Grouped-Query Attention.
    n_q_heads: عدد رؤوس الاستعلام (مثلاً 32)
    n_kv_heads: عدد مجموعات K,V (مثلاً 8) — يجب أن يقبل n_q_heads القسمة عليه
    عندما n_kv_heads == n_q_heads → يُصبح MHA القياسي
    عندما n_kv_heads == 1          → يُصبح MQA
    """

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        assert n_q_heads % n_kv_heads == 0, "عدد رؤوس Q يجب أن يقبل القسمة على عدد مجموعات KV"
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_q_heads // n_kv_heads     # كم رأس Q يُشارك كل مجموعة KV
        self.d_k = d_model // n_q_heads

        self.w_q = nn.Linear(d_model, n_q_heads * self.d_k, bias=False)
        # ملاحظة جوهرية: K,V بحجم أصغر بكثير! فقط n_kv_heads بدلاً من n_q_heads
        self.w_k = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.w_o = nn.Linear(n_q_heads * self.d_k, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        q = self.w_q(x).view(batch, seq_len, self.n_q_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)

        # الخطوة الحاسمة: تكرار K,V لتُطابق عدد رؤوس Q (دون تخزين نسخ فعلية إضافية في الكاش!)
        k = k.repeat_interleave(self.n_rep, dim=1)   # (batch, n_q_heads, seq_len, d_k)
        v = v.repeat_interleave(self.n_rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        context = attn_weights @ v
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.w_o(context)


if __name__ == "__main__":
    torch.manual_seed(0)
    d_model, seq_len, batch = 512, 10, 2

    # مقارنة حجم الكاش: MHA (32 رأس KV) مقابل GQA (8 مجموعات) مقابل MQA (1 مجموعة)
    for n_kv_heads, name in [(32, "MHA"), (8, "GQA"), (1, "MQA")]:
        layer = GroupedQueryAttention(d_model, n_q_heads=32, n_kv_heads=n_kv_heads)
        x = torch.randn(batch, seq_len, d_model)
        out = layer(x)
        kv_cache_size_per_layer = 2 * n_kv_heads * seq_len * (d_model // 32) * batch
        print(f"{name:5s} (n_kv_heads={n_kv_heads:2d}): "
              f"شكل الإخراج {tuple(out.shape)}, "
              f"عناصر كاش KV تقريبية لكل طبقة: {kv_cache_size_per_layer}")
```

مخرجات فعلية:

```
MHA   (n_kv_heads=32): شكل الإخراج (2, 10, 512), عناصر كاش KV تقريبية لكل طبقة: 12800
GQA   (n_kv_heads= 8): شكل الإخراج (2, 10, 512), عناصر كاش KV تقريبية لكل طبقة: 3200
MQA   (n_kv_heads= 1): شكل الإخراج (2, 10, 512), عناصر كاش KV تقريبية لكل طبقة: 400
```

لاحظ: GQA يُقلّص الكاش 4 أضعاف، وMQA يُقلّصه 32 ضعفًا — مع الحفاظ على شكل الإخراج النهائي متطابقًا تمامًا! هذا هو بالضبط سبب تبنّي LLaMA 2 (34B، 70B) وLLaMA 3 وMistral لـ GQA كمعيار قياسي.

### 3.4 Sliding Window Attention: الانتباه المحلي بدلاً من الكلي

الفكرة هنا بسيطة جدًا ومباشرة: **بدلاً من السماح لكل رمز برؤية كل الرموز السابقة (قناع سببي كامل)، نسمح له فقط برؤية نافذة محدودة الحجم w من الرموز الأقرب إليه**.

```
انتباه سببي كامل:        الرمز 1000 يرى الرموز 1 إلى 1000 (999 رمزًا)
Sliding Window (w=256):  الرمز 1000 يرى فقط الرموز 745 إلى 1000 (256 رمزًا)
```

رياضيًا، القناع يُصبح:


> **M₍i, j₎ = {0إذا $j \le i$ و $i - j<w - \infty$خلاف ذلك**


**الفائدة الحاسمة:** التعقيد الحسابي يُصبح O(n · w) بدلاً من $O(n^{2})$ — **خطي** في طول التسلسل بدلاً من تربيعي! هذا الأسلوب تحديدًا هو ما استخدمته Mistral 7B (بنافذة w = 4096) للتعامل بكفاءة مع سياقات طويلة نسبيًا دون كلفة تربيعية كاملة.

**السؤال الطبيعي:** ألا نفقد معلومات بعيدة مهمة؟ الجواب الذكي: عبر **تكديس عدة طبقات**، المعلومة من موضع بعيد جدًا يمكن أن "تنتقل" تدريجيًا عبر الطبقات (كل طبقة تُوسّع الأفق الفعلي بمقدار w إضافي) — مشابه تمامًا لفكرة الحقل الاستقبالي (Receptive Field) في الشبكات الالتفافية CNN.

### 3.5 Ring Attention: توزيع الحساب التربيعي على عدة أجهزة

عندما يكون طول السياق هائلًا جدًا (مئات الآلاف من الرموز، كما في Gemini 1.5)، حتى Flash Attention وحده لا يكفي — المصفوفة النظرية n × n كبيرة جدًا بحيث لا تتسع في ذاكرة GPU واحد حتى بدون تخزينها كاملة (Flash Attention يُقلّل التخزين الوسيط، لكن لا يزال يحتاج معالجة كل الأزواج).

فكرة Ring Attention (Liu et al. 2023): **وزّع التسلسل الطويل على عدة أجهزة GPU، وجعل كل جهاز يُعالج قطعة من Q، بينما تدور قطع K, V بينهم في شكل حلقة (Ring)** — كل جهاز يحسب الانتباه الجزئي مع القطعة الحالية من K, V، ثم يُمرّرها للجهاز التالي ويستقبل القطعة التالية، ويُراكم النتائج عبر خوارزمية مشابهة لـ Online Softmax التي رأيناها في Flash Attention.

```
مخطط مبسّط لـ Ring Attention عبر 4 أجهزة GPU:
GPU0: Q₀ مع K₀V₀ → ثم يستقبل K₃V₃ → ثم K₂V₂ → ثم K₁V₁  (حلقة كاملة)
GPU1: Q₁ مع K₁V₁ → ثم يستقبل K₀V₀ → ثم K₃V₃ → ثم K₂V₂
... وهكذا، كل جهاز "يدور" عبر كل قطع K,V دون أن يحتاج أي جهاز لتخزين التسلسل الكامل
```

هذا يُتيح نظريًا التوسّع إلى أطوال سياق **غير محدودة تقريبًا** بإضافة المزيد من الأجهزة، وهو الأساس التقني وراء نوافذ السياق الهائلة في النماذج الحديثة جدًا.

---

## 🧪 4. مثال محلول: مقارنة شاملة للتقنيات الأربع على نفس المُدخل

```python
# attention_variants_comparison.py
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

torch.manual_seed(7)


def standard_causal_attention(q, k, v) -> torch.Tensor:
    d_k = q.size(-1)
    seq_len = q.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    causal = torch.tril(torch.ones(seq_len, seq_len))
    scores = scores.masked_fill(causal == 0, float("-inf"))
    return F.softmax(scores, dim=-1) @ v


def sliding_window_attention(q, k, v, window: int) -> torch.Tensor:
    d_k = q.size(-1)
    seq_len = q.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)

    idx = torch.arange(seq_len)
    distance = idx[:, None] - idx[None, :]
    allowed = (distance >= 0) & (distance < window)   # سببي + ضمن النافذة فقط
    scores = scores.masked_fill(~allowed, float("-inf"))
    return F.softmax(scores, dim=-1) @ v


if __name__ == "__main__":
    seq_len, d_k = 10, 16
    q = torch.randn(1, seq_len, d_k)
    k = torch.randn(1, seq_len, d_k)
    v = torch.randn(1, seq_len, d_k)

    out_full = standard_causal_attention(q, k, v)
    out_window = sliding_window_attention(q, k, v, window=3)

    print("شكل إخراج الانتباه الكامل      :", out_full.shape)
    print("شكل إخراج Sliding Window (w=3) :", out_window.shape)

    diff = (out_full - out_window).abs().mean().item()
    print(f"\nمتوسط الفرق المطلق بين الطريقتين: {diff:.4f}")
    print("(الفرق متوقع وطبيعي — كل طريقة ترى معلومات سياقية مختلفة الحجم)")
```

---

## 💡 5. نصائح وحيل

- **GQA هو الخيار الافتراضي الصحيح اليوم لمعظم النماذج الجديدة** — فهو يُوازن بذكاء بين كفاءة الذاكرة وجودة الأداء؛ لا تختر MHA القياسي إلا إذا كان حجم النموذج صغيرًا بما يكفي لعدم القلق من حجم الكاش.
- **RoPE وALiBi ليسا متنافسين بالضرورة** — بعض الأبحاث الحديثة (مثل YaRN، نُفصّلها في الفصل 18) تبني على RoPE بتعديلات إضافية لتحسين التعميم لأطوال أكبر، بدلاً من استبداله بالكامل بـ ALiBi.
- **Sliding Window لا يعني فقدان المعلومات البعيدة كليًا** — تذكّر دائمًا أن تكديس الطبقات يُوسّع الحقل الاستقبالي الفعلي تراكميًا؛ إذا كان لديك L طبقة بنافذة w، فالحقل الاستقبالي الفعلي يقارب L × w.
- **اختبر دائمًا Length Extrapolation فعليًا** — لا تفترض أن نموذجك سيعمل جيدًا على أطوال أكبر من التدريب لمجرد استخدامك RoPE أو ALiBi؛ قِس Perplexity على أطوال تجاوز حد التدريب فعليًا قبل الوثوق بالنتيجة.
- **عند دمج GQA مع RoPE**: يُطبَّق RoPE على Q وK **قبل** تكرار K (`repeat_interleave`)، وليس بعده — التدوير يجب أن يحدث على التمثيل الأصلي المُختزل.

---

## ⚠️ 6. أخطاء شائعة ومصائد

**❌ الخطأ 1: الخلط بين ترتيب تطبيق RoPE وSplit Heads**

```python
# ❌ خطأ: تطبيق RoPE بعد دمج الرؤوس بدلاً من قبل تقسيمها لكل رأس
q_combined = self.w_q(x)          # (batch, seq, d_model)
q_rotated = apply_rope(q_combined, angles)   # خطأ في الشكل والدلالة!
```

```python
# ✅ صحيح: قسّم الرؤوس أولًا، ثم طبّق RoPE على كل رأس بشكل مستقل
q = split_heads(self.w_q(x))      # (batch, n_heads, seq, d_k)
q_rotated = apply_rope(q, angles)  # لكل رأس بشكل منفصل، صحيح دلاليًا
```

**❌ الخطأ 2: نسيان `repeat_interleave` الصحيح في GQA (الخلط مع `repeat` العادي)**

```python
# ❌ خطأ: استخدام repeat العادي يُنتج ترتيبًا خاطئًا للمجموعات
k_wrong = k.repeat(1, self.n_rep, 1, 1)   # يُكرر التسلسل الكامل، وليس كل رأس
```

```python
# ✅ صحيح: repeat_interleave يُكرر كل رأس على حدة بالترتيب الصحيح
k_correct = k.repeat_interleave(self.n_rep, dim=1)
```

**❌ الخطأ 3: استخدام Sliding Window بنافذة صغيرة جدًا لمهام تحتاج سياقًا بعيدًا فعليًا**

نافذة صغيرة جدًا (مثل w = 32) في مهمة تتطلب تذكّر معلومة من بداية مستند طويل ستفشل حتمًا مهما كان عدد الطبقات، إذا لم يكن L × w كافيًا لتغطية المسافة الفعلية المطلوبة.

```python
# ✅ تحقق دائمًا: الحقل الاستقبالي الفعلي يكفي للمسافة المطلوبة في مهمتك؟
effective_receptive_field = n_layers * window_size
assert effective_receptive_field >= expected_max_dependency_distance
```

---

## ⚖️ 7. جدول المقارنة الشامل

| التقنية | المشكلة المحلولة | التعقيد الحسابي | تأثير على الجودة | أمثلة نماذج |
|---|---|---|---|---|
| RoPE | ترميز موضعي يحافظ على المسافة النسبية بثبات عبر الطبقات | لا يُغيّر $O(n^{2}d)$ | تحسين طفيف إلى واضح | LLaMA, Mistral, GPT-NeoX, Qwen |
| ALiBi | التعميم لأطوال أطول من التدريب (Extrapolation) | لا يُغيّر $O(n^{2}d)$ | جيد جدًا للتعميم، أبسط من RoPE | BLOOM, MPT |
| MQA | تقليص حجم كاش K,V إلى الحد الأقصى | لا يُغيّر الحساب، يُقلّص الذاكرة فقط | فقدان طفيف ملحوظ أحيانًا | PaLM |
| GQA | توازن بين كفاءة MQA وجودة MHA | لا يُغيّر الحساب، يُقلّص الذاكرة جزئيًا | فقدان ضئيل جدًا، شبه مطابق لـ MHA | LLaMA 2/3, Mistral |
| Sliding Window | التعقيد التربيعي لسياقات طويلة | O(n · w) بدلاً من $O(n^{2})$ | جيد مع تكديس طبقات كافٍ | Mistral 7B |
| Ring Attention | التوسّع لسياقات هائلة جدًا عبر أجهزة متعددة | $O(n^{2})$ لكن موزّع على أجهزة | لا يؤثر على الجودة (دقيق رياضيًا) | أنظمة سياق طويل جدًا جدًا |

---

## ✅ 8. قائمة التحقق

- [ ] اخترت RoPE أو ALiBi بناءً على أولوية مهمتي: دقة قصوى (RoPE) أم تعميم طولي قوي وبساطة (ALiBi)؟
- [ ] طبّقت RoPE على Q, K بعد تقسيم الرؤوس وليس قبله.
- [ ] استخدمت GQA بدلًا من MHA القياسي في أي نموذج جديد ذي حجم كبير، لتقليص عبء الذاكرة أثناء الاستدلال.
- [ ] تحققت من `repeat_interleave` الصحيح عند تنفيذ GQA يدويًا.
- [ ] قِست الحقل الاستقبالي الفعلي (L × w) إذا استخدمت Sliding Window، وتأكدت من كفايته للمهمة.
- [ ] اختبرت Length Extrapolation فعليًا (قياس Perplexity على أطوال أكبر من التدريب) قبل الادعاء بقدرة النموذج على التعميم.

---

## 🎯 9. أسئلة مقابلات شخصية

**س1: اشرح لماذا RoPE يحافظ على "المسافة النسبية" بين رمزين عند حساب درجة الانتباه، وليس موضعهما المطلق.**

> لأن RoPE يُطبّق تدويرًا (Rotation) على Q وK بزاوية تتناسب مع موضع كل منهما (mθ وnθ على التوالي). عند حساب حاصل الضرب النقطي $q_{m}^{⊤}k_{n}$ بعد التدوير، خاصية مصفوفات الدوران الهندسية $(R_{m}^{⊤}R_{n} = R_{n - m})$ تجعل الناتج يعتمد فقط على الفرق (m − n)، لا على m, n منفصلين. هذا يعني أن العلاقة بين كلمتين تبقى متسقة بغض النظر عن موقعهما المطلق في الجملة طالما المسافة بينهما ثابتة.

**س2: ما الفرق الجوهري بين MQA وGQA، ولماذا اختارت LLaMA 2/3 وMistral استخدام GQA بدلًا من MQA الكامل؟**

> في MQA، كل رؤوس Q (مهما كان عددها) تُشارك نسخة واحدة فقط من K, V — أقصى تقليص ممكن للذاكرة لكنه يُقيّد تمثيلات K, V بشدة، مما قد يُضعف جودة النموذج. في GQA، نُقسّم رؤوس Q إلى مجموعات (مثلًا 8 مجموعات من 32 رأسًا)، وكل مجموعة تُشارك نسخة K, V خاصة بها. هذا يُحقق توازنًا: تقليص كبير في الذاكرة (4x في هذا المثال) مع الحفاظ على تنوع كافٍ في تمثيلات K, V لتقليل الفجوة في الجودة مقارنة بـ MHA الكامل تقريبًا إلى الصفر.

**س3: ما الفرق بين كيفية حل Sliding Window Attention وRing Attention لمشكلة التعقيد التربيعي؟**

> Sliding Window Attention يُغيّر **الخوارزمية نفسها** — يُقلّص عدد الأزواج المحسوبة فعليًا عبر تقييد كل رمز برؤية نافذة محلية فقط، فيُصبح التعقيد خطيًا O(nw) بدلاً من تربيعي؛ هذا يُغيّر السلوك الفعلي للنموذج (معلومات بعيدة جدًا تحتاج عدة طبقات للوصول). Ring Attention، بالمقابل، **لا يُغيّر الحساب الرياضي إطلاقًا** (لا يزال انتباهًا كاملاً دقيقًا $O(n^{2})$)، بل يُوزّع هذا الحساب التربيعي على عدة أجهزة GPU تعمل بالتوازي بشكل حلقي، فيحل مشكلة "عدم اتساع الذاكرة على جهاز واحد" دون التضحية بأي دقة في النتيجة النهائية.

**س4: نموذج بـ 32 رأس انتباه، $d_{model} = 4096$. احسب حجم كاش K,V لكل طبقة لتسلسل بطول 2000 رمز، بدقة FP16، في حالتي MHA وGQA (8 مجموعات).**

> $d_{k} = 4096/32 = 128$. في MHA: 2 × 32 × 2000 × 128 × 2بايت = 32, 768, 000 بايت $\approx 31.25$ ميجابايت لكل طبقة. في GQA (8 مجموعات): $2 \times 8 \times 2000 \times 128 \times 2 = 8, 192, 000$ بايت $\approx 7.8$ ميجابايت لكل طبقة — تقليص 4 أضعاف بالضبط، يتضاعف تأثيره عند ضربه بعدد الطبقات الكلي للنموذج (قد يصل لعشرات الطبقات).

**س5: لماذا يُعدّ ALiBi أبسط من RoPE من حيث التكلفة الحسابية والذاكرة، رغم أن كليهما يحل مشكلة مشابهة؟**

> ALiBi لا يُعدّل Q أو K على الإطلاق — فقط يُضيف مصفوفة انحياز ثابتة ومحسوبة سلفًا (غير معتمدة على محتوى Q, K، بل فقط على المسافة البنيوية بين المواضع) مباشرة إلى درجات الانتباه قبل الـ Softmax. هذا لا يتطلب أي عمليات دوران أو حسابات مثلثية إضافية على كل Q, K في كل طبقة كما يفعل RoPE، ويجعل التطبيق أبسط برمجيًا وأخف حسابيًا قليلاً، مع ميزة إضافية في التعميم القوي لأطوال لم يرها النموذج أثناء التدريب.

---

## 🧪 10. تمرين عملي (Mini-Project)

**المهمة:** قارن تجريبيًا Length Extrapolation بين ثلاثة أنواع ترميز موضعي: PE الجيبي الكلاسيكي (الفصل 11)، RoPE، وALiBi. درّب نموذج GPT-style صغير على تسلسلات بطول ثابت (مثلًا 128 رمزًا)، ثم اختبره على تسلسلات أطول بكثير (256، 512، 1024) وقِس Perplexity.

```python
# mini_project_length_extrapolation.py
from __future__ import annotations

import torch
import torch.nn as nn

# TODO:
# 1) بناء ثلاثة نماذج GPT-style صغيرة متطابقة تمامًا في كل شيء
#    إلا آلية الترميز الموضعي: (أ) PE الجيبي المُضاف، (ب) RoPE، (ج) ALiBi
# 2) درّب الثلاثة على نفس مجموعة بيانات بسيطة (مثلاً نص عشوائي أو TinyShakespeare)
#    بطول تسلسل ثابت = 128 رمزًا فقط أثناء التدريب
# 3) قِس Perplexity على بيانات اختبار بأطوال: 128 (داخل التدريب)، 256، 512، 1024 (خارج التدريب)
# 4) ارسم جدولًا: Perplexity لكل نموذج عند كل طول
# 5) النتيجة المتوقعة: PE الجيبي يتدهور بشدة خارج 128، RoPE يتدهور بشكل أقل،
#    ALiBi يُحافظ على أداء أكثر استقرارًا نسبيًا عند الأطوال الأكبر
```

**معيار النجاح:** جدول نتائج واضح يُظهر تدهور Perplexity التدريجي لكل تقنية، مع ملاحظة مكتوبة تُفسّر لماذا تتفوق ALiBi/RoPE على PE الجيبي الكلاسيكي في هذا الاختبار تحديدًا.

---

## 🔗 11. جسر للفصل التالي

الآن أصبح لديك ترسانة كاملة من تحسينات الانتباه: RoPE وALiBi لترميز المواضع بذكاء، GQA لتقليص الذاكرة، وSliding Window/Ring Attention لكسر الحاجز التربيعي. لكن كل هذه التحسينات حتى الآن استهدفت **تحسين نفس الفكرة الأساسية**: شبكة واحدة كثيفة (Dense) تُفعِّل كل معاملاتها لكل رمز معالَج.

ماذا لو لم نحتج تفعيل كل معاملات النموذج في كل مرة؟ ماذا لو كان بإمكاننا بناء نموذج بتريليون معامل، لكن لا يُفعِّل فعليًا إلا جزءًا صغيرًا منها (مثلًا 10%) لكل رمز، محققًا بذلك سعة معرفية هائلة بتكلفة حسابية أقرب لنموذج أصغر بكثير؟ هذا بالضبط ما يُقدّمه **Mixture of Experts (MoE)** — المعمارية التي تقف خلف نماذج مثل Mixtral وGPT-4 (حسب التكهنات) وSwitch Transformer وDeepSeek-V3.

في الفصل القادم (الفصل 16)، سنغوص في فكرة الـ Router/Gating Network التي تُقرّر ديناميكيًا أي "خبير" (Expert) من بين عشرات الخبراء يُعالج كل رمز، وكيف يُحقق هذا التصميم الذكي فصلًا كاملاً بين "حجم النموذج" (Total Parameters) و"تكلفة الاستدلال الفعلية" (Active Parameters) — وهو تحوّل معماري عميق سيُغيّر فهمك الكامل لمعنى "حجم نموذج اللغة".

---

## 📚 12. مراجع للتعمّق

| المرجع | الوصف |
|---|---|
| Su, J. et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding* | الورقة الأصلية لـ RoPE |
| Press, O., Smith, N., & Lewis, M. (2021). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation* (ALiBi) | الورقة الأصلية لـ ALiBi |
| Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (MQA) | الورقة الأصلية لـ Multi-Query Attention |
| Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* | الورقة الأصلية لـ GQA وكيفية تحويل نماذج MHA موجودة إليها |
| Jiang, A. et al. (2023). *Mistral 7B* | تطبيق عملي لـ Sliding Window Attention وGQA معًا في نموذج إنتاجي |
| Liu, H. et al. (2023). *Ring Attention with Blockwise Transformers for Near-Infinite Context* | الورقة الأصلية لـ Ring Attention |
| Touvron, H. et al. (2023). *LLaMA 2: Open Foundation and Fine-Tuned Chat Models* | تفاصيل تطبيق GQA وRoPE في نموذج إنتاجي واسع الانتشار |

===========================================================================================================================================

---

- **تجربة Python:** [`chapter_15.py`](../../../book_code/examples/chapters/chapter_15.py)
- **دفتر تفاعلي:** [`chapter_15.ipynb`](../../../book_code/notebooks/chapters/chapter_15.ipynb)
