## الفصل 21: الضبط الدقيق الفعّال (PEFT) المتقدم — عندما يكون "الأقل" أكثر

## افتتاحية: حكاية النجار الذي غيّر مقبض الباب فقط

في ورشة نجارة، كان هناك نجار ماهر اسمه “حسن”. طُلب منه أن يجعل بابًا قديمًا يفتح بسلاسة. جلس يفكر: هل يغير الباب كاملًا؟ أم يغير الإطار؟ أم يزيت المفصلات؟ قرر أن **يغير المفصلات فقط**. كانت رخيصة، سريعة، ولم تغير شكل الباب. الباب أصبح يعمل بشكل مثالي.

بعد أسبوع، طُلب منه تعديل باب آخر. لكن هذا الباب كان **مختلفًا تمامًا**. المفصلات لم تكن كافية. فغيّر **المقبض**. ثم باب ثالث: غيّر **القفل**. وهكذا اكتشف حسن أن لكل باب “نقطة تعديل” مختلفة. **لا توجد أداة واحدة لكل الأبواب**.

هذا هو عالم **PEFT المتقدم**. في الفصل السادس عشر، تعلمنا **LoRA**، وهي “المفصلة” الشائعة. لكن هناك طرق أخرى: **Adapters** (تغيير الطبقات)، **Prefix Tuning** (تغيير السياق)، **Prompt Tuning** (تغيير المدخل)، **IA3** (تغيير التنشيط). كل طريقة تعدل “مكانًا مختلفًا” في النموذج. وكل طريقة لها حالة استخدام مختلفة. هذا الفصل هو دليل النجار الذي يعرف أي أداة يستخدم لأي باب.

## 21.1 لماذا لا يكفي LoRA؟

### 21.1.1 حدود LoRA

LoRA ممتازة، لكنها ليست مثالية لكل شيء:

1. **تضيف معاملات**: حتى لو كانت قليلة، فهي **معاملات إضافية** يجب تحميلها. في الأنظمة التي تخدم آلاف المحولات (multi-LoRA)، قد تصبح الذاكرة مشكلة.
2. **تحتاج إلى دمج**: إذا أردت نشر النموذج، فإما تدمج (وتفقد مرونة التبديل)، أو تخدم المحولات منفصلة (وتضيف تأخيرًا طفيفًا).
3. **تعدل الأوزان**: LoRA تعدل **مصفوفات الأوزان**. هذا قد لا يكون الأمثل إذا كنت تريد تعديل **السلوك** دون تغيير “المعرفة”.
4. **في بعض المهام**: LoRA قد لا تتفوق على طرق أبسط، أو قد تستهلك ذاكرة أكثر مما تحتاج.

### 21.1.2 الطرق الأخرى: نظرة عامة

| الطريقة | ماذا تعدل؟ | عدد المعاملات | النموذج المرجعي | متى تختارها |
| --- | --- | --- | --- | --- |
| **LoRA** | أوزان الطبقات الخطية | ~0.1–1% | لا | **الافتراضي**. أفضل توازن |
| **Adapters** | طبقات إضافية صغيرة | ~1–5% | لا | عندما تريد تعديلًا هيكليًا |
| **Prefix Tuning** | بادئة KV | ~0.1% | لا | عندما تريد تعديل السياق |
| **Prompt Tuning** | متجهات المدخل | ~0.01% | لا | عندما تكون الذاكرة محدودة جدًا |
| **IA3** | تنشيطات | ~0.01% | لا | عندما تريد أقل معاملات ممكنة |

> **نصيحة 2026**: LoRA لا تزال **الافتراضي**، لكن معرفة البدائل يساعدك على الاختيار عندما لا تعمل LoRA. لا تتبع “أحدث صيحة”، بل اختر حسب المهمة والقيود.

## 21.2 Adapters: طبقات صغيرة، تأثير كبير

### 21.2.1 الفكرة

**Adapters** (Houlsby et al., 2019) تضيف **طبقات صغيرة** بين الطبقات الموجودة، وتدربها فقط. البنية:

````text
Input → LayerNorm → Adapter → Residual → Output
````

حيث **Adapter** هو:

````text
Input → Down-projection (d → r) → Activation → Up-projection (r → d) → Output
````

مع r ≪ d (مثل d=768, r=64).

### 21.2.2 الفرق بين Houlsby وPfeiffer

|  | **Houlsby Adapter** | **Pfeiffer Adapter** |
| --- | --- | --- |
| **الموقع** | بعد الانتباه، وبعد FFN | بعد الانتباه فقط، أو بعد FFN فقط |
| **عدد الطبقات** | 2 لكل كتلة | 1 لكل كتلة |
| **المعاملات** | أكثر (~3–5%) | أقل (~1–2%) |
| **الأداء** | ممتاز | ممتاز، وأخف |
| **الاستخدام** | الأصلي | **الأكثر شيوعًا** |

### 21.2.3 كود: Pfeiffer Adapter

````python
import torch
import torch.nn as nn

class PfeifferAdapter(nn.Module):
    """
    Adapter بسيط: LayerNorm + Down + Up + Residual.
    """
    def __init__(self, d_model: int, bottleneck: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, d_model)

        # تهيئة: up بأصفار، حتى يكون التعديل صفرًا في البداية
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        # x: (batch, seq, d_model)
        residual = x
        h = self.norm(x)
        h = self.down(h)
        h = self.act(h)
        h = self.up(h)
        return residual + h
````

> **نصيحة**: تهيئة `up` بأصفار تضمن أن النموذج يبدأ **مطابقًا** للنموذج الأساسي. هذا مهم للاستقرار، ويسمح بالتدريب من نقطة معروفة.

### 21.2.4 إضافة Adapter إلى MiniGPT

````python
class TransformerBlockWithAdapter(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, adapter_bottleneck=64):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.adapter1 = PfeifferAdapter(d_model, adapter_bottleneck)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.adapter2 = PfeifferAdapter(d_model, adapter_bottleneck)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = self.adapter1(x)
        x = x + self.ffn(self.norm2(x))
        x = self.adapter2(x)
        return x
````

> **ملاحظة**: في الممارسة، يمكنك إضافة Adapter **فقط** بعد الانتباه (Pfeiffer) أو **بعد الانتباه وFFN** (Houlsby). الاختيار يعتمد على الميزانية. Pfeiffer أخف، وأداؤه ممتاز.

### 21.2.5 Adapters في 2026

Adapters لا تزال مستخدمة، لكنها **تراجعت** لصالح LoRA في معظم الحالات. لماذا؟

- LoRA أسهل في الدمج (يمكن دمجها في الأوزان).
- LoRA لا تضيف تأخيرًا في الاستدلال (إذا دُمجت).
- Adapters تضيف **تأخيرًا** (طبقات إضافية في كل forward).

لكن، Adapters لها مكان:

- **عندما تريد تعديلًا هيكليًا** (وليس مجرد تعديل أوزان).
- **في المهام متعددة المهام** (كل مهمة لها Adapter، ويتم التبديل).
- **في الأنظمة التي لا تدعم LoRA** (بعض الأطر القديمة).

> **نصيحة**: إذا كنت تبدأ مشروعًا جديدًا، فاستخدم LoRA. إذا كنت تعمل على نظام موجود يستخدم Adapters، فلا تغيره دون سبب.

## 21.3 Prefix Tuning: عندما تعدل "السياق" لا "الأوزان"

### 21.3.1 الفكرة

**Prefix Tuning** (Li & Liang, 2021) لا تعدل أوزان النموذج. بدلًا من ذلك، تضيف **بادئة (prefix)** من المتجهات القابلة للتعلم إلى **K وV** في كل طبقة انتباه. النموذج “يعتقد” أن هذه البادئة جزء من السياق، فيتأثر بها.

````txt
عادي:     [K_1, K_2, ..., K_n]  [V_1, V_2, ..., V_n]
Prefix:   [P_k1, P_k2, ..., P_kL, K_1, K_2, ..., K_n]  [P_v1, ..., P_vL, V_1, ..., V_n]
````

حيث L هو طول البادئة (عادة 10–100).

### 21.3.2 لماذا هذا فعال؟

لأن الانتباه هو **آلية السياق**. إذا أضفت بادئة، فكل رمز في النص “يرى” هذه البادئة، ويتأثر بها. النتيجة: يمكن للبادئة أن تتحكم في **سلوك** النموذج، دون تغيير أوزانه.

> **تشبيه**: تخيل أنك تقرأ كتابًا، وفي كل صفحة هناك **ملاحظة صغيرة** في الهامش. الملاحظة ليست جزءًا من النص، لكنها **توجه فهمك** له. Prefix Tuning هي تلك الملاحظات.

### 21.3.3 كود: Prefix Tuning

````python
class PrefixTuning(nn.Module):
    """
    Prefix Tuning: تضيف بادئة قابلة للتعلم إلى K و V.
    """
    def __init__(self, n_layers: int, n_heads: int, head_dim: int, prefix_len: int = 10):
        super().__init__()
        self.prefix_len = prefix_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim

        # بادئة K و V لكل طبقة
        # الشكل: (n_layers, 2, n_heads, prefix_len, head_dim)
        self.prefix = nn.Parameter(
            torch.randn(n_layers, 2, n_heads, prefix_len, head_dim) * 0.02
        )

    def get_prefix(self, layer_idx: int):
        # (2, n_heads, prefix_len, head_dim)
        return self.prefix[layer_idx]

class CausalSelfAttentionWithPrefix(nn.Module):
    def __init__(self, d_model, n_heads, layer_idx, prefix_tuning):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.layer_idx = layer_idx
        self.prefix_tuning = prefix_tuning

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        # أضف البادئة
        prefix = self.prefix_tuning.get_prefix(self.layer_idx)  # (2, n_heads, prefix_len, head_dim)
        prefix_k = prefix[0].unsqueeze(0).expand(B, -1, -1, -1)  # (B, n_heads, prefix_len, head_dim)
        prefix_v = prefix[1].unsqueeze(0).expand(B, -1, -1, -1)

        k = torch.cat([prefix_k, k], dim=2)  # (B, n_heads, prefix_len + L, head_dim)
        v = torch.cat([prefix_v, v], dim=2)

        # قناع سببي: يجب أن يسمح للبادئة دائمًا
        # نستخدم is_causal=False مع قناع صريح
        attn_mask = self._build_mask(L, self.prefix_len, x.device)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.o_proj(out)

    def _build_mask(self, seq_len, prefix_len, device):
        # (1, 1, seq_len, prefix_len + seq_len)
        # البادئة مسموحة دائمًا
        mask = torch.ones(seq_len, prefix_len + seq_len, device=device, dtype=torch.bool)
        # المواقع المستقبلية في النص الأصلي ممنوعة
        causal = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
        mask[:, prefix_len:] = causal
        return mask.unsqueeze(0).unsqueeze(0)
````

> **تحذير**: تطبيق Prefix Tuning **صحيح** يتطلب تعديل القناع السببي. البادئة **لا** يجب أن تكون مقنعة (لأنها “تعليمات”، وليست “رموز مستقبلية”). إذا نسيت ذلك، فستقوم البادئة بتسريب معلومات، أو لن تعمل بشكل صحيح.

> **نصيحة**: في الممارسة، استخدم `peft` library، التي تدعم Prefix Tuning بشكل صحيح. الكود أعلاه تعليمي، لكنه يوضح التحديات.

### 21.3.4 كود: Prefix Tuning باستخدام PEFT

````python
from peft import PrefixTuningConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")

config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20,      # طول البادئة
    prefix_projection=True,      # استخدم MLP للإسقاط (أفضل)
    encoder_hidden_size=512,
)

model = get_peft_model(model, config)
model.print_trainable_parameters()
# trainable params: ~1M || all params: ~1.2B || trainable%: ~0.08%
````

## 21.4 Prompt Tuning: أقل من 0.01% من المعاملات

### 21.4.1 الفكرة

**Prompt Tuning** (Lester et al., 2021) لا تعدل الأوزان، ولا تضيف بادئة KV. إنها تضيف **متجهات قابلة للتعلم** إلى **المدخل** فقط (في طبقة التضمين). النموذج “يرى” هذه المتجهات كأنها رموز إضافية، ويتأثر بها.

````txt
عادي:     [Embedding(w_1), Embedding(w_2), ..., Embedding(w_n)]
Prompt:   [P_1, P_2, ..., P_L, Embedding(w_1), ..., Embedding(w_n)]
````

حيث $P_{i}$ هي متجهات قابلة للتعلم، L طول البرومبت (عادة 10–100).

### 21.4.2 الفرق بين Prompt Tuning وPrefix Tuning

|  | **Prompt Tuning** | **Prefix Tuning** |
| --- | --- | --- |
| **أين يضيف؟** | في المدخل (Embedding) فقط | في K وV لكل طبقة |
| **عدد المعاملات** | L × d (صغير جدًا) | L × 2 × n_(layers) × d |
| **القوة** | محدودة (يؤثر على الطبقة الأولى فقط) | أكبر (يؤثر على كل الطبقات) |
| **الأداء** | جيد للنماذج الكبيرة (11B+) | جيد للنماذج المتوسطة |
| **الاستخدام** | عندما تكون الذاكرة محدودة جدًا | عندما تحتاج إلى قدرة أكبر |

### 21.4.3 كود: Prompt Tuning

````python
class PromptTuning(nn.Module):
    """
    Prompt Tuning: يضيف متجهات قابلة للتعلم إلى المدخل.
    """
    def __init__(self, d_model: int, prompt_len: int = 20):
        super().__init__()
        self.prompt_len = prompt_len
        # متجهات البرومبت (قابلة للتعلم)
        self.prompt_embeddings = nn.Parameter(
            torch.randn(prompt_len, d_model) * 0.02
        )

    def forward(self, input_embeds):
        """
        input_embeds: (batch, seq, d_model)
        """
        B = input_embeds.size(0)
        # كرر البرومبت لكل عينة في الدفعة
        prompt = self.prompt_embeddings.unsqueeze(0).expand(B, -1, -1)
        return torch.cat([prompt, input_embeds], dim=1)  # (B, prompt_len + seq, d_model)

class MiniGPTWithPromptTuning(nn.Module):
    def __init__(self, base_model, prompt_len=20):
        super().__init__()
        self.base_model = base_model
        self.prompt_tuning = PromptTuning(base_model.d_model, prompt_len)

        # جمّد كل معاملات النموذج الأساسي
        for param in self.base_model.parameters():
            param.requires_grad = False

    def forward(self, input_ids, targets=None):
        # احصل على التضمينات
        x = self.base_model.token_embedding(input_ids)
        # أضف البرومبت
        x = self.prompt_tuning(x)
        # مرر عبر الكتل
        for block in self.base_model.blocks:
            x = block(x)
        x = self.base_model.norm_f(x)
        logits = self.base_model.lm_head(x)

        loss = None
        if targets is not None:
            # انتبه: البرومبت يزيح المواقع!
            # نحتاج إلى إضافة -100 للبرومبت في labels
            prompt_len = self.prompt_tuning.prompt_len
            extended_targets = torch.cat([
                torch.full((targets.size(0), prompt_len), -100, device=targets.device),
                targets,
            ], dim=1)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                extended_targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss
````

> **تحذير قاتل**: عند إضافة Prompt Tuning، **يجب** إضافة `-100` في `labels` للبرومبت. وإلا، سيحاول النموذج التنبؤ بالبرومبت، وهذا خطأ. هذا أحد أخطر الأخطاء في تطبيق Prompt Tuning يدويًا.

### 21.4.4 متى يعمل Prompt Tuning؟

دراسة Lester et al. وجدت أن Prompt Tuning يعمل جيدًا **عندما يكون النموذج كبيرًا** (11B+). مع النماذج الصغيرة (تحت 1B)، قد لا يتفوق على الضبط الكامل، أو حتى على Zero-shot.

> **نصيحة 2026**: لا تستخدم Prompt Tuning على نموذج صغير (مثل 1B). استخدم LoRA. Prompt Tuning مفيد عندما يكون لديك نموذج ضخم (70B+)، وتريد ضبطًا خفيفًا جدًا.

## 21.5 IA3: أقل من 0.01%، وأداء مذهل

### 21.5.1 الفكرة

**IA3** (Infused Adapter by Inhibiting and Amplifying Inner Activations) (Liu et al., 2022) لا تضيف طبقات، ولا بادئات. إنها تضرب التنشيطات في **متجهات قابلة للتعلم**، وتعدل K وV في الانتباه.

النتيجة: **عدد معاملات أقل بـ 100× من LoRA** (0.01%)، مع أداء يقارب الضبط الكامل في بعض المهام.

### 21.5.2 كيف يعمل؟

IA3 يضيف **ثلاثة متجهات** لكل طبقة:

$- l_{k}$: يضرب K.
- lᵥ: يضرب V.
- l_(ffn): يضرب التنشيط في FFN.

K' = K ⊙ lₖ, V' = V ⊙ lᵥ, FFN'(x) = FFN(x) ⊙ l_(ffn)

حيث ⊙ هو الضرب العنصري (broadcast).

### 21.5.3 كود: IA3

````python
class IA3Linear(nn.Module):
    """
    طبقة خطية مع IA3: تضرب المخرج في متجه قابل للتعلم.
    """
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base = base_linear
        # متجه قابل للتعلم، مهيأ بـ 1 (لا تغيير في البداية)
        self.ia3_vector = nn.Parameter(torch.ones(base_linear.out_features))

        # جمّد الأوزان الأساسية
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.base(x) * self.ia3_vector

def apply_ia3_to_model(model):
    """
    يستبدل K وV وFFN down بـ IA3Linear.
    """
    for name, module in model.named_modules():
        # K و V في الانتباه
        if name.endswith("k_proj") or name.endswith("v_proj"):
            parent_name, _, attr_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, IA3Linear(module))
        # FFN down
        elif name.endswith("down_proj"):
            parent_name, _, attr_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, IA3Linear(module))
    return model
````

> **نصيحة**: استخدم `peft` library، التي تدعم IA3 بشكل صحيح (`IA3Config`). الكود أعلاه تعليمي.

### 21.5.4 مقارنة: IA3 أم LoRA؟

|  | **IA3** | **LoRA** |
| --- | --- | --- |
| **المعاملات** | ~0.01% | ~0.1–1% |
| **الأداء** | ممتاز في بعض المهام | ممتاز عمومًا |
| **الدمج** | ممكن (ضرب بسيط) | ممكن (جمع مصفوفات) |
| **المرونة** | محدودة (متجهات فقط) | أكبر (مصفوفات منخفضة الرتبة) |
| **الاستخدام** | عندما تريد أقل معاملات ممكنة | الافتراضي |

> **متى تختار IA3؟** عندما تكون الذاكرة **شديدة** المحدودية، أو عندما تريد نشر **آلاف المحولات** على نفس النموذج الأساسي. IA3 أخف بكثير من LoRA في هذه الحالة.

## 21.6 الجمع بين الطرق: هل يمكن؟

نعم، يمكن الجمع بين الطرق. مثلًا:

- **LoRA + Prefix Tuning**: تعديل الأوزان + تعديل السياق.
- **LoRA + IA3**: قدرة أكبر + كفاءة أعلى.
- **Adapters + Prompt Tuning**: تعديل هيكلي + تعديل مدخل.

> **تحذير**: الجمع يزيد التعقيد، وقد يسبب تداخلًا. لا تجمع إلا إذا كنت تعرف **لماذا**. اختبر كل طريقة منفصلة أولًا، ثم اجمع إذا لزم.

### 21.6.1 كود: LoRA + Prompt Tuning (نظريًا)

````python
# في الممارسة، هذا معقد وقد لا يعمل بشكل جيد
# لكن الفكرة: أضف LoRA للأوزان، وأضف Prompt Tuning للمدخل
from peft import LoraConfig, get_peft_model, PromptTuningConfig

# لا يمكن دمجها بسهولة في peft مباشرة
# تحتاج إلى تطبيق يدوي، أو استخدام حلول مخصصة
````

> **نصيحة**: في 2026، معظم الأدوات (peft، TRL) تدعم طريقة واحدة في كل مرة. الجمع ممكن، لكنه ليس قياسيًا. استخدمه فقط إذا كنت خبيرًا، ولديك سبب واضح.

## 21.7 مقارنة شاملة: أي طريقة تختار؟

| الطريقة | المعاملات | الذاكرة | الأداء | الدمج | متى تختارها |
| --- | --- | --- | --- | --- | --- |
| **Full Fine-tuning** | 100% | عالية جدًا | الأفضل (مع بيانات كافية) | — | عندما تكون البيانات كبيرة، والذاكرة غير محدودة |
| **LoRA** | ~0.1–1% | متوسطة | ممتاز | سهل | **الافتراضي** |
| **QLoRA** | ~0.1–1% | منخفضة | ممتاز | سهل (بعد الدمج) | عندما تكون الذاكرة محدودة |
| **Adapters** | ~1–5% | متوسطة | ممتاز | متوسط (طبقات إضافية) | تعديل هيكلي |
| **Prefix Tuning** | ~0.1% | منخفضة | جيد | صعب (بادئة KV) | تعديل السياق |
| **Prompt Tuning** | ~0.01% | منخفضة جدًا | جيد للنماذج الكبيرة | سهل (متجهات) | ذاكرة محدودة جدًا، نموذج كبير |
| **IA3** | ~0.01% | منخفضة جدًا | جيد | سهل (ضرب) | آلاف المحولات، ذاكرة محدودة |

> **قاعدة عملية 2026**: 1. ابدأ بـ **LoRA** ($r=16$, `all-linear`). 2. إذا كانت الذاكرة محدودة، انتقل إلى **QLoRA**. 3. إذا كنت تخدم آلاف المحولات، فكر في **IA3**. 4. إذا كان النموذج ضخمًا (70B+)، وذاكرتك محدودة، فكر في **Prompt Tuning**. 5. **لا تجمع** الطرق إلا إذا كنت خبيرًا.

## 21.8 الأخطاء الشائعة: القائمة السوداء

### 1. نسيان `-100` في Prompt Tuning

**العرض**: النموذج يتعلم التنبؤ بالبرومبت، أو الخسارة غريبة.

**الحل**: أضف `-100` للبرومبت في `labels`.

### 2. تطبيق Prefix Tuning دون تعديل القناع

**العرض**: البادئة لا تعمل، أو تسرب معلومات.

**الحل**: استخدم `peft`، أو عدّل القناع يدويًا.

### 3. استخدام Prompt Tuning على نموذج صغير

**العرض**: أداء أسوأ من Zero-shot.

**الحل**: استخدم LoRA. Prompt Tuning يحتاج إلى نماذج 11B+.

### 4. Adapters تضيف تأخيرًا

**العرض**: الاستدلال أبطأ بعد الدمج (لأنها طبقات إضافية).

**الحل**: استخدم LoRA إذا كان التأخير مهمًا. أو ادمج Adapters في الأوزان (صعب).

### 5. عدم تجميد النموذج الأساسي

**العرض**: كل المعاملات تتحدث، والذاكرة تنفجر.

**الحل**: `requires_grad = False` لكل معاملات النموذج الأساسي.

### 6. اختيار `bottleneck` خاطئ في Adapters

**العرض**: كبير جدًا (بطيء)، أو صغير جدًا (لا يتعلم).

**الحل**: ابدأ بـ $bottleneck=64$، وعدّل حسب الحاجة.

### 7. IA3 دون تهيئة بـ 1

**العرض**: النموذج يتدهور في البداية.

**الحل**: `torch.ones`، وليس `torch.randn`.

### 8. الجمع بين الطرق دون اختبار

**العرض**: تداخل، أو عدم استقرار.

**الحل**: اختبر كل طريقة منفصلة أولًا.

### 9. عدم قياس `eval_loss`

**العرض**: النموذج يحفظ، ويفشل في الإنتاج.

**الحل**: قسّم البيانات، وراقب `eval_loss`.

### 10. الاعتقاد أن “أقل معاملات = أفضل”

**العرض**: استخدام Prompt Tuning في مهمة معقدة، والأداء ضعيف.

**الحل**: اختر الطريقة بناءً على المهمة، وليس على “عدد المعاملات”.

## 21.9 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ LoRA**. إنه الافتراضي في 2026.
2. **إذا كانت الذاكرة محدودة، انتقل إلى QLoRA**.
3. **إذا كنت تخدم آلاف المحولات، فكر في IA3**.
4. **Prompt Tuning للنماذج 11B+ فقط**. لا تستخدمه على نماذج صغيرة.
5. **Adapters للتعديل الهيكلي**، وليس كبديل افتراضي لـ LoRA.
6. **Prefix Tuning نادرًا ما يكون الأفضل**. استخدمه فقط إذا كنت تعرف لماذا.
7. **جمّد النموذج الأساسي دائمًا**. `requires_grad = False`.
8. **أضف `-100` في Prompt Tuning**. لا تنسَ.
9. **لا تجمع الطرق دون سبب**. التعقيد ليس فضيلة.
10. **قارن مع خط أساس**: Zero-shot، Few-shot، LoRA. هل الطريقة الجديدة أفضل فعلًا؟
11. **وثّق كل قرار**: الطريقة، `r`، `bottleneck`، `prefix_len`. “لماذا هذه الطريقة أفضل؟” سؤال ستحتاج الإجابة عليه.
12. **القياس هو الحكم**. قس `eval_loss`، والجودة على مهمتك، والتكلفة.

## 21.10 تمرين شامل: مختبر PEFT المتقدم

### السيناريو

لديك نموذج `Llama-3.2-1B`، ومجموعة بيانات عربية لتصنيف المشاعر (10,000 عينة). تريد مقارنة طرق PEFT المختلفة.

### المطلوب

1. **خط الأساس**: Zero-shot، ثم Few-shot (3 أمثلة). كم دقة؟
2. **LoRA** ($r=16$, `all-linear`, `lr=2e-4`). درّب 3 حقب. قس الدقة، والذاكرة، والوقت.
3. **QLoRA** (نفس الإعدادات). قارن الذاكرة والسرعة.
4. **IA3**. قارن المعاملات والدقة.
5. **Prefix Tuning** (`num_virtual_tokens=20`). قارن.
6. **Prompt Tuning** (`prompt_len=20`). قارن. (توقع: قد يكون ضعيفًا على 1B.)
7. **Adapters** ($bottleneck=64$). قارن.
8. **اكتب تقريرًا**: أي طريقة كانت الأفضل؟ لماذا؟ ما المقايضات؟

### تمرين إضافي (متقدم)

جرّب **LoRA + IA3** معًا (إذا أمكن). هل يتحسن الأداء؟ هل التعقيد يستحق؟

### تمرين بحثي

اقرأ ورقة **“Towards a Unified View of Parameter-Efficient Transfer Learning”** (He et al., 2022). كيف توحد LoRA، Prefix Tuning، وAdapters في إطار واحد؟ ما التوصية النهائية؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **LoRA هي الافتراضي**، لكنها ليست الوحيدة. لكل طريقة حالة استخدام.
2. **Adapters** تعدل الطبقات. **Prefix Tuning** تعدل السياق. **Prompt Tuning** تعدل المدخل. **IA3** تعدل التنشيطات.
3. **Prompt Tuning** يعمل فقط على النماذج الكبيرة (11B+).
4. **IA3** أقل معاملات (0.01%)، وأداء جيد في بعض المهام.
5. **Adapters** تضيف تأخيرًا، لكنها مفيدة للتعديل الهيكلي.
6. **Prefix Tuning** نادرًا ما يكون الأفضل، لكنه مفيد في حالات محددة.
7. **الأخطاء الشائعة قاتلة**: نسيان `-100`، عدم تجميد النموذج، تطبيق Prefix دون تعديل القناع.
8. **لا تجمع الطرق دون سبب**. التعقيد ليس فضيلة.
9. **القياس هو الحكم**. قارن مع خط أساس، وليس مع “أحدث صيحة”.
10. **اختر الطريقة بناءً على المهمة**، وليس على “عدد المعاملات”.

## افتتاحية الفصل الثاني والعشرين: “ضبط التفضيلات المتقدم — ORPO، KTO، SimPO، GRPO”

في الفصل التالي، سنعود إلى **ضبط التفضيلات**، لكن بعمق أكبر. سنرى **ORPO** (بدون مرجع)، **KTO** (بيانات غير مقترنة)، **SimPO** (تحيز الطول)، **GRPO** (الاستدلال القابل للتحقق)، ومتى يكون كل منها أفضل من DPO. وسنجيب على سؤال: **هل DPO هو النهاية؟** الإجابة ستكشف أن “العائلة” أكبر بكثير.

> **سؤال يفتح الشهية**: هل تعلم أن GRPO يمكن أن يتفوق على DPO في مهام الرياضيات، دون نموذج مكافأة، باستخدام **مُحقِّق برمجي** فقط؟ كيف؟ سنكتشف في الفصل القادم.
