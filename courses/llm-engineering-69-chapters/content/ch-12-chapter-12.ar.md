# <span class="chapter-number">12 / 69</span> الفصل الثاني عشر: التنويعات المعمارية — Encoder-Only، Decoder-Only، Encoder-Decoder {#chapter-12 .chapter-title}

![خريطة الفصل 12: الفصل الثاني عشر: التنويعات المعمارية — Encoder-Only، Decoder-Only، Encoder-Decoder](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-12.svg){.mind-map}

![مخطط مفاهيم الفصل 12: الفصل الثاني عشر: التنويعات المعمارية — Encoder-Only، Decoder-Only، Encoder-Decoder](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-12.svg){.concept-diagram}

## 🟢 1. لماذا يهمّك هذا؟

في الفصل السابق بنينا `TransformerBlockPreLN` كاملًا: Self-Attention + FFN + Residuals + LayerNorm. كتلة واحدة، أنيقة، قابلة للتكديس. والسؤال الذي يجب أن يُقلقك الآن هو التالي:

> إذا كانت نفس الكتلة بالضبط هي أساس BERT وأساس GPT وأساس T5 — فلماذا تتصرف هذه النماذج الثلاثة بطرق مختلفة جذريًا؟ لماذا BERT لا يستطيع توليد نص متماسك رغم أنه "ترانسفورمر"؟ ولماذا GPT لا يُستخدم لملء الفراغات بينما BERT ممتاز في ذلك؟ ولماذا T5 يحتاج إلى معمارية بها **طبقتان من الانتباه** في كل كتلة وليس طبقة واحدة؟

الإجابة ليست في الكتلة نفسها، بل في **تفصيلين دقيقين جدًا** يتحكمان في كل شيء:

1. **قناع الانتباه (Attention Mask)**: من يُسمح له أن "يرى" مَن؟
2. **هدف التدريب (Pretraining Objective)**: ما السؤال الذي يتدرّب النموذج على الإجابة عليه؟

غيّر هذين العنصرين فقط، وستحصل من نفس اللبنات بالضبط على ثلاثة كائنات مختلفة تمامًا في السلوك والاستخدام. هذا الفصل هو حيث تتحول معرفتك من "أعرف كيف تعمل كتلة Transformer" إلى "أعرف كيف أُصمم نموذجًا كاملًا لمهمة معينة". هذه هي اللحظة التي ستفهم فيها لماذا تقول الأوراق البحثية "نستخدم بنية Encoder-only" وكأنها جملة ذات معنى مكتمل.

سؤال يستحق التوقف عنده: لو أردت بناء نظام يُجري **بحثًا دلاليًا (semantic search)**، فهل تحتاج BERT أم GPT؟ ولو أردت بناء **chatbot**، أيّهما تختار؟ ولو أردت نظام **ترجمة آلية**، هل يكفيك واحد من الاثنين أم تحتاج الثالث؟ بنهاية هذا الفصل ستُجيب على هذه الأسئلة بثقة تامة ومن أساسها الرياضي، لا من الحفظ.

---


الفكرة المركزية التي يجب أن تستقر في ذهنك: **القناع يحدد "من يمكنه رؤية ماذا"، والهدف يحدد "ما الذي يتعلمه النموذج من هذه الرؤية"**. كل شيء آخر — الرؤوس المتعددة، الـ FFN، الـ LayerNorm — متماثل تقريبًا بين الثلاثة.

---

## 🟡 3. الشرح المتدرّج

### 3.1 حجر الأساس: قناع الانتباه (Attention Mask) كمتحكم في اتجاه المعلومة

تذكّر من الفصل العاشر أن معادلة الانتباه هي:


> **$Attention(Q, K, V) = \mathrm{softmax}((QK^{⊤}) / (\sqrt{d_{k}}) + M)V$**


حيث M هو قناع يُضاف قبل الـ Softmax. القيم التي نريد "إخفاءها" تُعيَّن لها − ∞ (عمليًا نستخدم رقمًا سالبًا كبيرًا جدًا مثل `-1e9` حتى لا نُنتج `NaN`)، بينما القيم المسموح برؤيتها تبقى `0`.

هذا القناع البسيط جدًا هو الفارق الجوهري الوحيد بين الـ Encoder والـ Decoder في بنية Transformer الأصلية.

**سؤال: ماذا يحدث فعليًا عندما نضع − ∞ في خانة؟**

بعد الـ Softmax، أي قيمة دخلت كـ − ∞ تتحول إلى $e^{ − ∞} = 0$. أي أن الكلمة المقابلة لهذه الخانة **تحصل على وزن انتباه صفر تمامًا** — كأنها غير موجودة في الجملة من منظور هذا الموضع. هذه هي الآلية الكاملة؛ لا شيء أكثر غموضًا من ذلك.

### 3.2 Encoder-Only (BERT): "شاهد كل شيء، ثم افهم"

في BERT، لا يوجد أي قناع إضافي (باستثناء إخفاء الـ Padding). كل رمز (token) في الجملة يرى **كل** الرموز الأخرى — التي قبله والتي بعده — في كل طبقة. لذلك يُسمى **ثنائي الاتجاه (Bidirectional)**.

```
الجملة: "القطة  جلست  على  [MASK]"
عند حساب تمثيل "جلست": يرى → القطة ✅ جلست(نفسه) ✅ على ✅ [MASK] ✅
```

مصفوفة القناع لجملة من 4 رموز بلا حشو تكون ببساطة مصفوفة أصفار بالكامل:


> **$M_{BERT} = [0000000000000000]$**


**لماذا هذا مفيد للفهم وليس للتوليد؟** لأن النموذج يستفيد من كل السياق المستقبلي عند بناء تمثيله — وهذا بالضبط ما تحتاجه عند **تصنيف جملة** أو **تحديد الكيانات المسمّاة (NER)** أو **استخراج إجابة من فقرة**، حيث الجملة كاملة متاحة أمامك دفعة واحدة.

لكن هذا بالضبط ما يجعله **غير صالح للتوليد التسلسلي**: فلو سمحنا لكل كلمة برؤية الكلمات التي "بعدها" أثناء التوليد، لكان النموذج "يغش" — يرى الإجابة قبل أن يُنتجها.

#### هدف التدريب: Masked Language Modeling (MLM)

بما أن BERT يرى كل الجملة في آن واحد، لا يمكن تدريبه بمهمة "توقّع الكلمة التالية" (سيكون الحل تافهًا، فهو يرى الكلمة التالية فعليًا في مدخلاته). الحل الذي اقترحه Devlin et al. (2018): **إخفِ 15% من الرموز عشوائيًا، واطلب من النموذج استعادتها**.

قاعدة الإخفاء الدقيقة (وهي تفصيل كثيرًا ما يُغفَل):

من بين الـ 15% المختارة للتنبؤ:
- **80%** منها تُستبدل فعليًا برمز `[MASK]`
- **10%** منها تُستبدل برمز عشوائي آخر من المفردات
- **10%** منها تبقى كما هي دون تغيير

**لماذا هذا التعقيد الظاهري؟** لو استبدلنا دائمًا بـ `[MASK]`، فسيتعلم النموذج أن يتجاهل تمامًا أي تمثيل لرمز لا يرى `[MASK]` فوقه أثناء الضبط الدقيق لاحقًا (حيث لا وجود لـ `[MASK]` إطلاقًا في بيانات حقيقية). بإبقاء 10% سليمة و10% عشوائية، نجبر النموذج على بناء تمثيل سياقي **قوي لكل رمز دائمًا**، وليس فقط عند رؤية `[MASK]`.

مهمة ثانوية في BERT الأصلي اسمها **Next Sentence Prediction (NSP)**: إعطاء جملتين A و B، والتنبؤ هل B تتبع A فعليًا في النص الأصلي أم أنها جملة عشوائية. أثبتت أبحاث لاحقة (RoBERTa، Liu et al. 2019) أن NSP لا يضيف قيمة تُذكر، وتم التخلي عنها في معظم الخلفاء.

### 3.3 Decoder-Only (GPT): "شاهد الماضي فقط، وتنبّأ بالمستقبل"

هنا القناع ليس صفرًا؛ هو **قناع سببي (Causal Mask)** يمنع أي موضع من رؤية أي موضع يليه:

```
الجملة: "القطة  جلست  على  السجادة"
عند حساب تمثيل "على": يرى → القطة ✅ جلست ✅ على(نفسه) ✅ السجادة ❌
```

مصفوفة القناع (مثلث سفلي مسموح، مثلث علوي ممنوع):


> **$M_{GPT} = [0 - \infty - \infty - \infty 00 - \infty - \infty 000 - \infty 0000]$**


#### هدف التدريب: Causal Language Modeling (Next-Token Prediction)

الهدف بسيط ومباشر وأنيق: بالنظر إلى $x_{1}, \dots, x_{t - 1}$، تنبّأ بـ $x_{t}$. وهذا يتحقق مع تطبيق القناع السببي **تلقائيًا ومجانًا** عبر كامل الجملة في تمريرة أمامية واحدة (Teacher Forcing): كل موضع t يحاول التنبؤ بالرمز رقم t + 1، بينما قناع السببية يضمن أنه لا يغش برؤيته.


> **$\mathcal{L} = - \sum_{t=1}^{\mathsf{T}}logP(x_{t}\mid x_{<t};\theta)$**


هذا الهدف هو بالضبط ما يجعل النموذج **مولّدًا طبيعيًا**: بما أنه تدرّب دومًا على التنبؤ بالتالي اعتمادًا على الماضي فقط، يمكنك عند الاستدلال أن تُطعمه بادئة ثم تطلب منه توليد الكلمة التالية، ثم تُلحقها وتُعيد الكرّة (Autoregressive Generation) — وهذا بالضبط آلية عمل ChatGPT وكل نموذج توليدي حديث.

**لماذا لا يصلح GPT جيدًا كمستخرج تمثيلات ثنائية الاتجاه (مثل BERT embeddings)؟** لأن تمثيل الكلمة الأولى في الجملة لا "يرى" إطلاقًا بقية الجملة — معلوماته محدودة بنيويًا، بغض النظر عن حجم النموذج.

### 3.4 Encoder-Decoder (T5 / BART): "افهم كل شيء، ثم ولّد بالاعتماد على ما فهمته"

هذه البنية هي الأصل التاريخي (Vaswani et al. 2017 صُممت أصلًا للترجمة)، وتجمع بين الاثنين عبر **ثلاثة أنواع انتباه** لا نوعين:

1. **Self-Attention في الـ Encoder**: ثنائي الاتجاه بلا قناع (تمامًا مثل BERT) — يبني تمثيلًا غنيًا لجملة المصدر.
2. **Self-Attention في الـ Decoder (Masked)**: سببي بقناع (تمامًا مثل GPT) — يمنع التوليد من الغش برؤية المستقبل.
3. **Cross-Attention في الـ Decoder**: هنا الجديد كليًا — الاستعلامات Q تأتي من الـ Decoder، لكن المفاتيح K والقيم V تأتي من **مخرجات الـ Encoder**.


> **CrossAttn(Q₍dec₎, K₍enc₎, V₍enc₎) = softmax((Q₍dec₎K₍enc₎⁽⊤⁾) / (√(dₖ)))V₍enc₎**


هذه هي بالضبط الفكرة التي رأيناها في الفصل التاسع مع Bahdanau Attention، لكنها الآن مُعممة بصيغة QKV الكاملة ومُدمجة كطبقة كاملة داخل كل كتلة Decoder.

```
ترتيب الطبقات داخل كتلة Decoder في T5:
  x → Masked Self-Attention → Add&Norm
    → Cross-Attention (Q من x، K,V من Encoder) → Add&Norm
    → FFN → Add&Norm
```

#### هدف التدريب: Span Corruption (T5) أو Denoising (BART)

في T5 تحديدًا (Raffel et al. 2020)، الهدف ليس MLM الكلاسيكي ولا Next-Token البسيط، بل **إتلاف نطاقات متتالية (Spans)** من النص المُدخل للـ Encoder، واستعادتها بالكامل عبر الـ Decoder:

```
النص الأصلي:  "اذهب إلى المتجر واشترِ خمسة تفاحات"
مدخل Encoder: "اذهب إلى <X> واشترِ <Y> تفاحات"
مخرج Decoder المستهدف: "<X> المتجر <Y> خمسة <Z>"
```

لاحظ الفرق الجوهري عن BERT: BERT يستبدل رمزًا واحدًا بـ `[MASK]`، بينما T5 يستبدل **نطاقًا كاملًا متجاورًا** برمز واحد (`<X>`)، ويُطلب من الـ Decoder توليد محتوى هذا النطاق بالكامل بشكل تسلسلي. هذا يجعل الهدف أقرب لمهام التوليد الحقيقية (تلخيص، ترجمة) بدلًا من مجرد ملء فراغ واحد.

الفكرة الفلسفية الكبرى وراء T5 هي **"Text-to-Text"**: كل مهمة NLP — تصنيف، ترجمة، تلخيص، سؤال وجواب — تُصاغ كتحويل نص إلى نص:

```
"translate English to German: That is good"   → "Das ist gut"
"summarize: <مقال طويل>"                        → "<ملخص قصير>"
"cola sentence: The cat sit on mat"             → "unacceptable"
```

### 3.5 جدول موحَّد للقناع عبر الأنواع الثلاثة

| النوع | Self-Attn في Encoder | Self-Attn في Decoder | Cross-Attn |
|---|---|---|---|
| BERT | ثنائي الاتجاه (بلا قناع) | لا يوجد Decoder | لا يوجد |
| GPT | لا يوجد Encoder | سببي (Causal Mask) | لا يوجد |
| T5/BART | ثنائي الاتجاه (بلا قناع) | سببي (Causal Mask) | Q من Decoder، K,V من Encoder |

---

## 🧪 4. مثال محلول خطوة بخطوة: بناء الأنواع الثلاثة بالكود الكامل

سنبني في مثال واحد متكامل: دالة قناع سببي، كتلة GPT-style، كتلة BERT-style (معاد استخدامها من الفصل 11 عمليًا)، كتلة Encoder-Decoder كاملة بها Cross-Attention، ثم سنُظهر فعليًا شكل أهداف التدريب الثلاثة على نفس الجملة.

```python
# architecture_variants.py
"""
تنفيذ كامل للتنويعات المعمارية الثلاث على Transformer:
Encoder-Only (BERT-style), Decoder-Only (GPT-style), Encoder-Decoder (T5-style)
Python 3.13+, PyTorch 2.x
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


# ---------------------------------------------------------------------------
# 1) اللبنات المشتركة (معاد استخدامها من الفصل 10/11 مع توسيع للـ Cross-Attention)
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    انتباه متعدد الرؤوس عام يدعم:
      - Self-Attention (عندما kv_input is None)
      - Cross-Attention (عندما kv_input يأتي من مصدر آخر، مثل مخرجات Encoder)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model يجب أن يقبل القسمة على n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.n_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, n_heads, seq_len, d_k)

    def forward(
        self,
        query_input: torch.Tensor,
        kv_input: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kv_input is None:
            kv_input = query_input  # Self-Attention

        batch, q_len, _ = query_input.shape
        q = self._split_heads(self.w_q(query_input))
        k = self._split_heads(self.w_k(kv_input))
        v = self._split_heads(self.w_v(kv_input))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        context = attn_weights @ v  # (batch, n_heads, q_len, d_k)

        context = context.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        return self.w_o(context)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """قناع سببي: مثلث سفلي = 1 (مسموح)، مثلث علوي = 0 (ممنوع)."""
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len) للبث على batch/heads


def make_padding_mask(pad_mask_1d: torch.Tensor) -> torch.Tensor:
    """
    pad_mask_1d: (batch, seq_len) حيث 1 = رمز حقيقي، 0 = حشو (padding)
    نعيد (batch, 1, 1, seq_len) للبث على رؤوس الانتباه وكل استعلام.
    """
    return pad_mask_1d.unsqueeze(1).unsqueeze(2)


# ---------------------------------------------------------------------------
# 2) BERT-style Block (Encoder-Only): بلا قناع سببي إطلاقًا
# ---------------------------------------------------------------------------

class BERTBlock(nn.Module):
    """كتلة ثنائية الاتجاه بالكامل — Pre-LN كما اتفقنا في الفصل 11."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # ملاحظة جوهرية: لا يوجد أي causal mask هنا — فقط padding_mask إن وُجد
        attn_out = self.self_attn(self.ln1(x), mask=padding_mask)
        x = x + self.dropout(attn_out)
        ffn_out = self.ffn(self.ln2(x))
        x = x + self.dropout(ffn_out)
        return x


# ---------------------------------------------------------------------------
# 3) GPT-style Block (Decoder-Only): قناع سببي إلزامي
# ---------------------------------------------------------------------------

class GPTBlock(nn.Module):
    """كتلة أحادية الاتجاه — القناع السببي هو الفارق الوحيد بنيويًا عن BERTBlock."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.causal_self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        attn_out = self.causal_self_attn(self.ln1(x), mask=causal_mask)
        x = x + self.dropout(attn_out)
        ffn_out = self.ffn(self.ln2(x))
        x = x + self.dropout(ffn_out)
        return x


# ---------------------------------------------------------------------------
# 4) T5-style Block (Encoder-Decoder): ثلاث طبقات انتباه فعليًا في الـ Decoder
# ---------------------------------------------------------------------------

class T5EncoderBlock(nn.Module):
    """مطابقة تمامًا لـ BERTBlock — الـ Encoder في T5 ثنائي الاتجاه كذلك."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = BERTBlock(d_model, n_heads, d_ff, dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.block(x, padding_mask)


class T5DecoderBlock(nn.Module):
    """
    ثلاث طبقات فرعية:
      1. Masked Self-Attention (سببي، على مخرجات الـ Decoder حتى الآن)
      2. Cross-Attention (Q من الـ Decoder، K/V من مخرجات الـ Encoder)
      3. Feed-Forward
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.masked_self_attn = MultiHeadAttention(d_model, n_heads, dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)

        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        causal_mask: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1) Masked self-attention داخل الـ decoder فقط
        self_attn_out = self.masked_self_attn(self.ln1(x), mask=causal_mask)
        x = x + self.dropout(self_attn_out)

        # 2) Cross-attention: الاستعلامات من x (decoder)، K/V من الـ encoder
        cross_attn_out = self.cross_attn(
            query_input=self.ln2(x), kv_input=encoder_output, mask=cross_mask
        )
        x = x + self.dropout(cross_attn_out)

        # 3) FFN كالمعتاد
        ffn_out = self.ffn(self.ln3(x))
        x = x + self.dropout(ffn_out)
        return x


# ---------------------------------------------------------------------------
# 5) تحقّق سريع: هل القناع فعليًا يمنع رؤية المستقبل؟
# ---------------------------------------------------------------------------

def sanity_check_masks() -> None:
    device = torch.device("cpu")
    seq_len = 5
    causal = make_causal_mask(seq_len, device).squeeze()
    print("قناع GPT السببي (1=مسموح، 0=ممنوع):")
    print(causal.int())
    # تحقق: العنصر [0, 4] يجب أن يكون 0 (الرمز الأول لا يرى الرمز الخامس)
    assert causal[0, 4].item() == 0, "خطأ: الرمز الأول يرى المستقبل!"
    assert causal[4, 0].item() == 1, "خطأ: الرمز الأخير يجب أن يرى الماضي كله"
    print("✅ القناع السببي يعمل بشكل صحيح: لا تسريب من المستقبل.\n")


if __name__ == "__main__":
    sanity_check_masks()
```

المخرجات المتوقعة فعليًا عند التشغيل:

```
قناع GPT السببي (1=مسموح، 0=ممنوع):
tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1]], dtype=torch.int32)
✅ القناع السببي يعمل بشكل صحيح: لا تسريب من المستقبل.
```

### الآن: أهداف التدريب الثلاثة على نفس الجملة فعليًا

```python
# training_objectives_demo.py
from __future__ import annotations

import numpy as np

rng = np.random.default_rng(seed=7)

sentence = ["اذهب", "إلى", "المتجر", "واشترِ", "خمسة", "تفاحات"]


def bert_mlm_example(tokens: list[str]) -> None:
    """محاكاة MLM: اختر 15% من الرموز، طبّق قاعدة 80/10/10."""
    n_to_mask = max(1, round(0.15 * len(tokens)))
    mask_indices = rng.choice(len(tokens), size=n_to_mask, replace=False)

    masked_tokens = tokens.copy()
    for idx in mask_indices:
        roll = rng.random()
        if roll < 0.8:
            masked_tokens[idx] = "[MASK]"
        elif roll < 0.9:
            masked_tokens[idx] = rng.choice(tokens)  # استبدال عشوائي
        # وإلا: يبقى كما هو (10% المتبقية)

    print("BERT — مدخل MLM     :", " ".join(masked_tokens))
    print("BERT — الهدف (كامل) :", " ".join(tokens), "\n")


def gpt_causal_lm_example(tokens: list[str]) -> None:
    """محاكاة Next-Token Prediction: كل موضع يتنبأ بالتالي مباشرة."""
    print("GPT — تسلسل التدريب (مدخل → هدف لكل خطوة):")
    for t in range(len(tokens) - 1):
        context = " ".join(tokens[: t + 1])
        target = tokens[t + 1]
        print(f"   السياق: '{context}'  →  الهدف التالي: '{target}'")
    print()


def t5_span_corruption_example(tokens: list[str]) -> None:
    """محاكاة Span Corruption: إتلاف نطاق متجاور واحد أو أكثر."""
    span_start, span_len = 2, 2  # إتلاف "المتجر واشترِ"
    sentinel = "<X>"

    corrupted_input = (
        tokens[:span_start] + [sentinel] + tokens[span_start + span_len :]
    )
    target_output = [sentinel] + tokens[span_start : span_start + span_len] + ["<Z>"]

    print("T5 — مدخل Encoder (مُتلَف):", " ".join(corrupted_input))
    print("T5 — هدف Decoder (للاستعادة):", " ".join(target_output), "\n")


if __name__ == "__main__":
    bert_mlm_example(sentence)
    gpt_causal_lm_example(sentence)
    t5_span_corruption_example(sentence)
```

مخرجات تقريبية (تعتمد على البذرة العشوائية):

```
BERT — مدخل MLM     : اذهب إلى [MASK] واشترِ خمسة تفاحات
BERT — الهدف (كامل) : اذهب إلى المتجر واشترِ خمسة تفاحات

GPT — تسلسل التدريب (مدخل → هدف لكل خطوة):
   السياق: 'اذهب'  →  الهدف التالي: 'إلى'
   السياق: 'اذهب إلى'  →  الهدف التالي: 'المتجر'
   السياق: 'اذهب إلى المتجر'  →  الهدف التالي: 'واشترِ'
   السياق: 'اذهب إلى المتجر واشترِ'  →  الهدف التالي: 'خمسة'
   السياق: 'اذهب إلى المتجر واشترِ خمسة'  →  الهدف التالي: 'تفاحات'

T5 — مدخل Encoder (مُتلَف): اذهب إلى <X> خمسة تفاحات
T5 — هدف Decoder (للاستعادة): <X> المتجر واشترِ <Z>
```

هذا المثال الواحد يُلخّص الفصل بأكمله: نفس الجملة، ثلاث طرق مختلفة جذريًا للتعلّم منها، وكل طريقة تُنتج نموذجًا بشخصية مختلفة تمامًا.

---

## 💡 5. نصائح وحيل

- **اختر حسب شكل المهمة لا حسب شهرة النموذج**: إن كانت مهمتك "مدخل ثابت → تصنيف/درجة/تمثيل"، فكّر BERT-style أولًا. إن كانت "بادئة → إكمال حر"، فكّر GPT-style. إن كانت "نص مصدر كامل → نص هدف مختلف البنية" (ترجمة، تلخيص بصياغة جديدة)، فكّر Encoder-Decoder.
- **لا تخف من Decoder-Only للمهام الكلاسيكية لـ T5**: الاتجاه الصناعي الحديث (منذ GPT-3 فصاعدًا) يميل لاستخدام Decoder-Only حتى للترجمة والتلخيص، عبر صياغة المهمة كـ Prompt ("Translate to French: ..."). السبب: الكفاءة التدريبية على نطاق هائل من البيانات، وتوحيد معمارية واحدة لكل المهام. لكن Encoder-Decoder يبقى أكثر كفاءة حسابيًا عندما يكون طول المدخل (document) أطول بكثير من طول المُخرَج (summary)، لأن الـ Encoder يُشفّر مرة واحدة فقط.
- **لا تنسَ الـ Padding Mask حتى في BERT**: غياب القناع السببي لا يعني غياب كل الأقنعة؛ يجب دائمًا إخفاء رموز الحشو (`[PAD]`) حتى لا تُلوّث التمثيلات.
- **[CLS] في BERT ليس سحرًا، بل تصميم تدريبي**: تمثيل الرمز الخاص `[CLS]` يُصبح مفيدًا للتصنيف لأن NSP (والمهام اللاحقة للضبط الدقيق) دربته تحديدًا على تلخيص الجملة بأكملها في ذلك الموضع — وليس لأن موضعه الأول "سحري" بحد ذاته.
- **عند بناء Encoder-Decoder من الصفر، تحقق من قناع الـ Cross-Attention**: عادة لا نحتاج قناعًا سببيًا في الـ Cross-Attention (الـ Decoder يُسمح له برؤية كل كلمات المصدر)، لكن نحتاج padding mask لإخفاء حشو جملة المصدر.

---

## ⚠️ 6. أخطاء شائعة ومصائد

**❌ الخطأ 1: استخدام BERT للتوليد النصي التسلسلي**

```python
# ❌ خطأ مفاهيمي: BERT غير مُصمم للتوليد التسلسلي الحر
output = bert_model.generate(prompt)  # لا توجد دالة generate منطقية هنا أصلاً
```

BERT لا يملك آلية Autoregressive طبيعية؛ تمثيلاته تعتمد على رؤية الجملة كاملة. محاولات "توليد" باستخدام BERT (مثل BERT كـ Masked LM تكراري) موجودة بحثيًا لكنها بطيئة وغير طبيعية مقارنة بـ GPT.

```python
# ✅ صحيح: استخدم GPT-style أو T5-style decoder للتوليد
output_ids = gpt_model.generate(input_ids, max_new_tokens=50)
```

**❌ الخطأ 2: نسيان القناع السببي عند بناء Decoder من الصفر**

```python
# ❌ خطأ خطير جدًا وصامت: لا قناع إطلاقًا
attn_out = self.self_attn(x)  # بلا mask — تسريب كامل من المستقبل!
```

هذا الخطأ **لا يُسبب أي خطأ في وقت التشغيل** — الكود يعمل بسلاسة تامة، والخسارة أثناء التدريب تنخفض بسرعة خيالية ومثيرة للريبة (لأن النموذج ببساطة "ينسخ" الكلمة التالية من مدخلاته). لكن عند الاستدلال الفعلي (حيث لا توجد كلمات مستقبلية لتُرى) ستنهار جودة التوليد بالكامل. **قاعدة ذهبية: إذا انخفضت خسارة تدريب نموذج توليدي بسرعة غير منطقية، تحقق فورًا من قناع السببية.**

```python
# ✅ صحيح
causal_mask = make_causal_mask(seq_len, x.device)
attn_out = self.causal_self_attn(x, mask=causal_mask)
```

**❌ الخطأ 3: الخلط بين K/V في الـ Cross-Attention**

```python
# ❌ خطأ: استخدام الـ decoder نفسه كمصدر K/V بدلاً من مخرجات الـ encoder
cross_attn_out = self.cross_attn(query_input=x, kv_input=x)  # هذا Self-Attention وليس Cross!
```

```python
# ✅ صحيح
cross_attn_out = self.cross_attn(query_input=x, kv_input=encoder_output)
```

**❌ الخطأ 4: تطبيق قاعدة 80/10/10 بشكل مُبسَّط خاطئ (إخفاء كل الرموز المختارة دائمًا بـ [MASK])**

هذا لا يُسبب خطأ برمجيًا، لكنه يُضعف أداء النموذج في الضبط الدقيق لاحقًا كما شُرح في القسم 3.2 — فجوة التوزيع بين زمن ما قبل التدريب وزمن الاستخدام الفعلي.

---

## ⚖️ 7. جدول المقارنة الشامل

| المعيار | Encoder-Only (BERT) | Decoder-Only (GPT) | Encoder-Decoder (T5/BART) |
|---|---|---|---|
| اتجاه الانتباه | ثنائي (Bidirectional) | أحادي (Causal) | Encoder ثنائي + Decoder أحادي |
| هدف ما قبل التدريب | MLM (+NSP تاريخيًا) | Next-Token Prediction | Span Corruption / Denoising |
| عدد أنواع الانتباه لكل كتلة Decoder | — | 1 (self) | 2 (masked self + cross) |
| التوليد التسلسلي الحر | ضعيف/غير طبيعي | ممتاز (أصلي) | ممتاز |
| فهم سياقي ثنائي الاتجاه | ممتاز | ضعيف نسبيًا | ممتاز (في الـ Encoder) |
| أمثلة أمثلة شهيرة | BERT, RoBERTa, ALBERT, DeBERTa | GPT-2/3/4, LLaMA, Mistral | T5, BART, Flan-T5, mT5 |
| أفضل الاستخدامات | تصنيف، NER، بحث دلالي، Embeddings | توليد حر، محادثة، إكمال كود | ترجمة، تلخيص موجّه، Seq2Seq |
| الكفاءة الحسابية عند طول مدخل ≫ طول مُخرَج | غير قابل للمقارنة مباشرة | يُعيد معالجة كل البادئة | كفؤ (Encoder مرة واحدة) |
| هل يحتاج Causal Mask؟ | لا | نعم (إلزامي) | نعم في الـ Decoder فقط |
| الاتجاه الصناعي الحديث (2023+) | لا يزال قياسيًا لـ Embeddings | المهيمن للمهام العامة | متخصص في مهام محددة/أصغر |

---

## ✅ 8. قائمة التحقق (Checklist)

- [ ] حدّدت شكل مهمتي: فهم/تصنيف ثابت، أم توليد حر، أم تحويل نص إلى نص مختلف البنية؟
- [ ] إذا بنيت Decoder من الصفر، تحقّقت فعليًا (بكود `assert` كما في `sanity_check_masks`) أن القناع السببي يمنع رؤية المستقبل.
- [ ] إذا بنيت Encoder-Decoder، تأكدت من الفصل الصحيح بين Masked Self-Attention و Cross-Attention، وأن K/V في الـ Cross-Attention تأتي من الـ Encoder فعلًا.
- [ ] طبّقت Padding Mask في كل الحالات الثلاث بغض النظر عن وجود Causal Mask أم لا.
- [ ] إن استخدمت MLM، طبّقت قاعدة 80/10/10 وليس إخفاءً كاملاً بسيطًا.
- [ ] تحققت من انخفاض الخسارة بمعدل منطقي (لا انهيار سريع غير مفسَّر يُشير لتسريب من القناع).
- [ ] قارنت تكلفة الاستدلال: هل تحتاج إعادة تشفير كامل السياق في كل مرة (مشكلة ستُحل بـ KV Caching في الفصل القادم)؟

---

## 🎯 9. أسئلة مقابلات شخصية

**س1: ما الفرق البنيوي الدقيق الوحيد بين كتلة Encoder في BERT وكتلة Decoder في GPT (بافتراض تجاهل Cross-Attention)؟**

> الفرق الوحيد هو قناع الانتباه (Attention Mask) المُضاف قبل الـ Softmax. في BERT لا يوجد قناع سببي إطلاقًا (فقط padding mask اختياري)، بينما في GPT يُضاف قناع مثلثي يمنع أي موضع من رؤية المواضع المستقبلية. بقية المكونات (الأوزان الخطية، FFN، LayerNorm، Residual) متماثلة بنيويًا تمامًا.

**س2: لماذا لا نستخدم ببساطة "إخفِ [MASK]" دائمًا في MLM بدلًا من قاعدة 80/10/10؟**

> لأن رمز `[MASK]` لا يظهر إطلاقًا في بيانات الاستخدام الفعلي بعد الضبط الدقيق (Fine-tuning) أو الاستدلال. لو تدرّب النموذج فقط على رؤية `[MASK]` كإشارة للتنبؤ، فسيتعلم الاعتماد على وجوده، ولن يبني تمثيلات سياقية قوية للرموز العادية. القاعدة 80/10/10 تجبره على بناء تمثيل جيد لكل رمز بصرف النظر عن كونه محل سؤال أم لا، وتُقلّص الفجوة بين توزيع التدريب والاستخدام.

**س3: لماذا تحتاج بنية Encoder-Decoder إلى Cross-Attention، وما الفرق الرياضي بينها وبين Self-Attention؟**

> Cross-Attention ضرورية لأن الـ Decoder يحتاج آلية "للنظر إلى" تمثيلات جملة المصدر كاملة أثناء التوليد، تمامًا كما كان آلية Bahdanau/Luong Attention تفعل في نماذج RNN. الفرق الرياضي: في Self-Attention، تُشتق Q, K, V الثلاثة من نفس المدخل x. في Cross-Attention، تُشتق Q من تمثيلات الـ Decoder الحالية، بينما تُشتق K وV من مخرجات الـ Encoder النهائية الثابتة (تُحسب مرة واحدة فقط وتُعاد استخدامها عبر كل خطوات التوليد).

**س4: متى تفضّل بنية Encoder-Decoder (T5) على Decoder-Only (GPT) لمهمة تلخيص نصوص طويلة جدًا؟**

> عندما يكون طول المستند المصدري كبيرًا جدًا نسبة لطول الملخص المطلوب. في Encoder-Decoder، نُشفّر المستند **مرة واحدة فقط** عبر الـ Encoder، ثم الـ Decoder يُعيد استخدام هذا التمثيل الثابت طوال عملية التوليد (عبر Cross-Attention)، وهذا أكفأ حسابيًا من معالجة كل البادئة الطويلة مرارًا وتكرارًا في بنية Decoder-Only الخالصة (رغم أن تقنيات مثل KV Caching تُخفف هذه التكلفة جزئيًا كما سنرى في الفصل القادم).

**س5: لماذا يصلح BERT تحديدًا لبناء أنظمة البحث الدلالي (Semantic Search) أكثر من GPT؟**

> لأن تمثيلات BERT ثنائية الاتجاه: تمثيل أي كلمة أو جملة يُبنى من خلال رؤية السياق بالكامل (قبل وبعد)، مما يُنتج تمثيلات دلالية أكثر اكتمالًا للجملة ككل (خصوصًا عبر `[CLS]` أو Mean Pooling). في GPT، تمثيل أول كلمة في الجملة لا "يرى" بقية الجملة إطلاقًا بسبب القناع السببي، لذا تمثيل الجملة الكامل (عادة من آخر موضع) يكون متحيزًا بنيويًا نحو المعلومات اللاحقة أكثر من كونه تمثيلًا متوازنًا للجملة بأكملها. هذا بالضبط سبب شهرة نماذج مثل Sentence-BERT المبنية على Encoder-Only.

---

## 🧪 10. تمرين عملي (Mini-Project)

**المهمة:** ابنِ نموذج Encoder-Decoder مُصغَّرًا كاملاً (Toy T5) لمهمة "عكس الأرقام" — المدخل: تسلسل أرقام، المُخرَج: نفس الأرقام معكوسة الترتيب. هذا تمرين مثالي لأنه يُجبرك على تطبيق كل مكونات هذا الفصل من الصفر فعليًا.

```python
# mini_project_toy_t5.py
from __future__ import annotations

import torch
import torch.nn as nn

from architecture_variants import (
    T5EncoderBlock,
    T5DecoderBlock,
    make_causal_mask,
)

VOCAB_SIZE = 12          # أرقام 0-9 + <BOS> + <EOS>
D_MODEL = 32
N_HEADS = 4
D_FF = 64
N_LAYERS = 2
MAX_LEN = 8


class ToyT5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_emb = nn.Embedding(MAX_LEN, D_MODEL)

        self.encoder_blocks = nn.ModuleList(
            [T5EncoderBlock(D_MODEL, N_HEADS, D_FF) for _ in range(N_LAYERS)]
        )
        self.decoder_blocks = nn.ModuleList(
            [T5DecoderBlock(D_MODEL, N_HEADS, D_FF) for _ in range(N_LAYERS)]
        )
        self.output_head = nn.Linear(D_MODEL, VOCAB_SIZE)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.token_emb(ids) + self.pos_emb(positions)

    def encode(self, src_ids: torch.Tensor) -> torch.Tensor:
        x = self._embed(src_ids)
        for block in self.encoder_blocks:
            x = block(x)
        return x

    def decode(self, tgt_ids: torch.Tensor, encoder_output: torch.Tensor) -> torch.Tensor:
        x = self._embed(tgt_ids)
        causal_mask = make_causal_mask(tgt_ids.size(1), tgt_ids.device)
        for block in self.decoder_blocks:
            x = block(x, encoder_output, causal_mask)
        return self.output_head(x)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        encoder_output = self.encode(src_ids)
        return self.decode(tgt_ids, encoder_output)


# --- TODO لإكمال التمرين ---
# 1) اكتب دالة توليد بيانات: تسلسل عشوائي من الأرقام 0-9 وعكسه (أضف <BOS>=10, <EOS>=11)
# 2) اكتب حلقة تدريب باستخدام CrossEntropyLoss (تجاهل الحشو إن وُجد)
# 3) اكتب دالة استدلال Autoregressive: ابدأ بـ <BOS>، وَلِّد رمزًا رمزًا حتى <EOS>
# 4) قيّم الدقة: هل ينجح النموذج في عكس تسلسلات لم يرها أثناء التدريب؟
# 5) تجربة إضافية: احذف Cross-Attention بالكامل (استبدلها بتمرير صفري) وشاهد كيف ينهار الأداء تمامًا
```

**معيار النجاح:** دقة عكس $\ge 95\%$ على تسلسلات اختبار جديدة بطول حتى 6 أرقام، مع فهم واضح لماذا حذف Cross-Attention في الخطوة 5 يُدمّر الأداء (لأن الـ Decoder يفقد الوصول الكامل لمعلومات التسلسل المصدري).

---

## 🔗 11. جسر للفصل التالي

بنينا الآن الأنواع الثلاثة من المعماريات وفهمنا جذورها الرياضية. لكن هناك مشكلة عملية ملحّة ستواجهها فور محاولة تشغيل أي من هذه النماذج (خصوصًا GPT-style) في بيئة إنتاجية حقيقية: **التوليد التسلسلي بطيء جدًا**. كل خطوة توليد جديدة تتطلب إعادة حساب Self-Attention على كامل التسلسل من جديد — بما في ذلك كل الرموز التي حسبناها بالفعل في الخطوات السابقة!

في الفصل القادم (الفصل 13: نصائح تسريع الحسابات) سنغوص في الحل الهندسي الأهم لهذه المشكلة بالذات: **KV Caching** — كيف نُخزّن مفاتيح وقيم الرموز السابقة بدلاً من إعادة حسابها، وكيف يُختصر هذا التعقيد الحسابي للتوليد من $O(n^{2})$ إلى O(n) تقريبًا لكل خطوة جديدة. سننتقل بعدها إلى **Flash Attention** وكيف يُعيد تنظيم نفس المعادلة الرياضية بالضبط $(\mathrm{softmax}(QK^{\mathsf{T}}/\sqrt{d})V)$ لتوفير ذاكرة GPU هائلة دون أي تقريب في النتيجة، ثم نلمس مقدمة لمفهوم **Quantization** الذي سيُفصَّل لاحقًا في الجزء الحادي عشر.

---

## 📚 12. مراجع للتعمّق

| المرجع | الوصف |
|---|---|
| Devlin, J. et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | الورقة الأصلية لـ BERT، وتفصيل MLM و NSP |
| Radford, A. et al. (2018, 2019). *Improving Language Understanding by Generative Pre-Training* (GPT-1, GPT-2) | الأوراق التأسيسية لـ Decoder-Only Pretraining |
| Raffel, C. et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5) | ورقة T5 وفلسفة Text-to-Text وSpan Corruption |
| Lewis, M. et al. (2019). *BART: Denoising Sequence-to-Sequence Pre-training* | بديل T5 بأهداف Denoising متنوعة (حذف، تبديل ترتيب الجمل) |
| Liu, Y. et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach* | إثبات تجريبي بأن NSP غير ضروري وتحسينات أخرى على BERT |
| Vaswani, A. et al. (2017). *Attention Is All You Need* | المصدر الأصلي لبنية Encoder-Decoder الكاملة |
| Reimers, N. & Gurevych, I. (2019). *Sentence-BERT* | توضيح عملي لماذا Encoder-Only مثالي لتمثيلات الجمل والبحث الدلالي |
| The Illustrated BERT / GPT-2 / Transformer — Jay Alammar | شروحات بصرية تكميلية ممتازة للمبتدئين والمتقدمين |

============================================================================================================

---

- **تجربة Python:** [`chapter_12.py`](../../../book_code/examples/chapters/chapter_12.py)
- **دفتر تفاعلي:** [`chapter_12.ipynb`](../../../book_code/notebooks/chapters/chapter_12.ipynb)
