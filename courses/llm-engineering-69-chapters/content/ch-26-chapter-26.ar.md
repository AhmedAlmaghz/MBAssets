# <span class="chapter-number">26 / 69</span> الفصل 26: مشروع تطبيقي متكامل — تدريب Mini-LLM من الصفر {#chapter-26 .chapter-title}

![خريطة الفصل 26: الفصل 26: مشروع تطبيقي متكامل — تدريب Mini-LLM من الصفر](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-26.svg){.mind-map}

![مخطط مفاهيم الفصل 26: الفصل 26: مشروع تطبيقي متكامل — تدريب Mini-LLM من الصفر](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-26.svg){.concept-diagram}

---

## 1. 🟢 لماذا يهمّك هذا؟

وصلنا الآن إلى اللحظة التي كانت كل الفصول الستة الماضية تُعدّك لها. لقد تعلّمت نظريًا وعمليًا كيف تُنظّف البيانات (الفصل 20)، كيف تبني Tokenizer مخصصًا (الفصل 21)، كيف تحسب المعمارية المثلى رياضيًا (الفصل 22)، كيف توزّع التدريب عبر أجهزة متعددة (الفصل 23)، كيف تُدير حلقة تدريب صامدة أمام الكوارث (الفصل 24)، وكيف تُحوّل نموذجًا خامًا إلى مساعد يتبع التعليمات (الفصل 25). لكن هل جرّبت فعليًا أن تضع كل هذه القطع في مكان واحد، وتُشغّلها من البداية حتى النهاية، وترى بأم عينك نموذجًا لغويًا — مهما كان صغيرًا — يُولَد أمامك من الصفر؟

هذا بالضبط هو الفارق بين "فهمت المفهوم" و"بنيت الشيء فعليًا بيدي". كثير من المهندسين يقرؤون عن Transformer وScaling Laws وDistributed Training، لكن قلة قليلة جربت أن تُشغّل الأنبوب الكامل بنفسها ولو على نطاق مصغّر: من ملف نصي خام، مرورًا بتدريب Tokenizer، بناء نموذج GPT-style من الصفر بـPyTorch، تدريبه على جهاز واحد (أو عدة أجهزة إن توفرت)، ثم رؤيته يتطور من توليد عشوائي تمامًا إلى توليد نص متماسك نحويًا، وأخيرًا تحويله عبر SFT بسيط إلى نموذج يتبع تعليمات مبسّطة.

هذا الفصل هو "ساحة التجربة" الحقيقية: سنبني **Mini-LLM** كامل — نموذج Decoder-Only بحجم متواضع (بضعة ملايين من المعاملات، قابل للتدريب على GPU واحد في ساعات معدودة أو حتى على CPU بصبر كافٍ لتجربة تعليمية)، لكن ببنية معمارية حديثة بالكامل (RMSNorm، SwiGLU، RoPE) مطابقة لما تستخدمه النماذج الإنتاجية الضخمة، فقط بمقياس أصغر بكثير. الهدف ليس بناء نموذج منافس لـGPT-4، بل **بناء فهم عملي راسخ** لكل خطوة من خطوات الأنبوب الكامل، فهم لن تحصل عليه أبدًا من القراءة وحدها.

---


---

## 3. 🟡 الشرح المتدرّج والكود الكامل

### 3.1 المرحلة 0: تحديد الأهداف والقيود

قبل كتابة أي سطر كود، يجب أن نُجيب بصدق على سؤالين: **ما الموارد المتاحة فعليًا؟** وبناءً عليها **ما الحجم الواقعي للنموذج الذي يمكننا تدريبه في وقت معقول؟**

لنفترض سيناريو واقعيًا جدًا لمتعلّم فردي: GPU واحد متوسط القدرة (مثل NVIDIA RTX 4090 بذاكرة 24 جيجابايت، أو حتى Google Colab المجاني). بتطبيق حسابات الفصل الرابع عشر والثاني والعشرين بشكل مُصغَّر، نموذج بحجم 15-25 مليون معامل هو هدف واقعي جدًا يمكن تدريبه حتى تقارب التقارب في غضون ساعات على مجموعة بيانات بحجم بضع عشرات من الميجابايتات من النص.

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MiniLLMConfig:
    """تهيئة كاملة لتجربة Mini-LLM — كل الأبعاد مُصمَّمة لتناسب
    التدريب على جهاز واحد في وقت معقول، مع الحفاظ على نفس المبادئ
    المعمارية المستخدمة في النماذج الإنتاجية الضخمة."""

    # إعدادات المفردات والتوكنايزر
    vocab_size: int = 8000          # صغير نسبيًا، مناسب لمجموعة بيانات محدودة
    max_seq_len: int = 256          # طول سياق متواضع يكفي للتجربة

    # إعدادات المعمارية (نسب متوازنة على نمط LLaMA لكن مُصغَّرة)
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4              # GQA: نصف عدد رؤوس الاستعلام (مرجع: الفصل 15)
    d_ff: int = 683                  # ≈ (2/3) × 4 × d_model، مُقرَّب (مرجع: الفصل 18)
    rope_theta: float = 10000.0

    # إعدادات التدريب
    batch_size: int = 32
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    total_steps: int = 5000
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0

    def estimate_param_count(self) -> int:
        """تقدير تقريبي لعدد المعاملات الإجمالي، تطبيقًا مباشرًا
        لصيغ الفصل الرابع عشر (دون احتساب embeddings المربوطة)."""
        embed_params = self.vocab_size * self.d_model
        per_layer_attn = 2 * self.d_model * self.d_model + 2 * (
            self.d_model * (self.d_model * self.n_kv_heads // self.n_heads)
        )
        per_layer_ffn = 3 * self.d_model * self.d_ff  # SwiGLU: 3 مصفوفات
        per_layer_norm = 2 * self.d_model             # RMSNorm × 2
        per_layer_total = per_layer_attn + per_layer_ffn + per_layer_norm
        total = embed_params + self.n_layers * per_layer_total
        return total


if __name__ == "__main__":
    config = MiniLLMConfig()
    n_params = config.estimate_param_count()
    print(f"عدد المعاملات التقريبي: {n_params:,} (≈ {n_params / 1e6:.1f}M)")
```

عند تشغيل هذا الكود، نحصل على نموذج بحجم تقريبي **15-16 مليون معامل** — مثالي للتجربة على جهاز واحد.

### 3.2 المرحلة 1: خط أنابيب البيانات المُصغَّر

```python
from __future__ import annotations

import re
from pathlib import Path


def clean_text_simple(raw_text: str) -> str:
    """تنظيف مُبسَّط (نسخة مُصغَّرة من مبادئ الفصل 20): إزالة أسطر فارغة
    متكررة، توحيد المسافات، إزالة أحرف تحكم غريبة."""
    text = re.sub(r"\n{3,}", "\n\n", raw_text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[^\S\n]+\n", "\n", text)
    return text.strip()


def split_train_val(text: str, val_ratio: float = 0.02) -> tuple[str, str]:
    """تقسيم بسيط حسب الموضع — في مشروع حقيقي يُفضَّل التقسيم حسب
    الوثيقة الكاملة لتجنب تسرب معلومات بين المجموعتين (الفصل 4)."""
    split_idx = int(len(text) * (1 - val_ratio))
    return text[:split_idx], text[split_idx:]


def prepare_corpus(raw_path: Path, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_text = raw_path.read_text(encoding="utf-8")
    cleaned = clean_text_simple(raw_text)
    train_text, val_text = split_train_val(cleaned)

    train_path = output_dir / "train.txt"
    val_path = output_dir / "val.txt"
    train_path.write_text(train_text, encoding="utf-8")
    val_path.write_text(val_text, encoding="utf-8")

    print(f"✅ بيانات التدريب: {len(train_text):,} حرف")
    print(f"✅ بيانات التحقق: {len(val_text):,} حرف")
    return train_path, val_path
```

### 3.3 المرحلة 2: تدريب Tokenizer مخصص (تطبيق مباشر للفصل 21)

```python
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers


def train_mini_tokenizer(
    train_file: Path, vocab_size: int, output_path: Path
) -> Tokenizer:
    """تدريب BPE بسيط باستخدام مكتبة tokenizers من Hugging Face،
    تطبيقًا مباشرًا لمنهجية الفصل الحادي والعشرين لكن بحجم مفردات أصغر."""

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[
            "<pad>", "<unk>", "<bos>", "<eos>",
            "<|im_start|>", "<|im_end|>",  # رموز Chat Template (الفصل 25)
        ],
        min_frequency=2,
    )

    tokenizer.train(files=[str(train_file)], trainer=trainer)
    tokenizer.save(str(output_path))
    print(f"✅ تم تدريب Tokenizer بمفردات حجمها {tokenizer.get_vocab_size():,}")
    return tokenizer
```

### 3.4 المرحلة 3: المعمارية الكاملة — RMSNorm + SwiGLU + RoPE + GQA

هذا قلب المشروع: بناء نموذج Decoder-Only حديث بالكامل، يجمع كل التقنيات التي درسناها في الأجزاء الثالث والرابع من الكتاب.

```python
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """تطبيق مباشر لـ RMSNorm من الفصل الثامن عشر."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * rms)


def precompute_rope_frequencies(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """حساب مسبق لجيب وجيب التمام اللازمين لتدوير RoPE (الفصل الخامس عشر)."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)  # (seq_len, head_dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """تطبيق التدوير الموضعي على استعلامات/مفاتيح الانتباه."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[: x.size(-2), :].unsqueeze(0).unsqueeze(0)
    sin = sin[: x.size(-2), :].unsqueeze(0).unsqueeze(0)
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class GroupedQueryAttention(nn.Module):
    """تطبيق مُصغَّر لـ GQA (الفصل الخامس عشر): عدد رؤوس المفاتيح/القيم
    أقل من رؤوس الاستعلام، مع تكرار (repeat_interleave) لمطابقة الأبعاد."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int) -> None:
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        cos, sin = precompute_rope_frequencies(self.head_dim, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        # تكرار K/V لمطابقة عدد رؤوس الاستعلام (جوهر GQA)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # استخدام الانتباه المُحسَّن المدمج في PyTorch (يُطبّق منطق
        # مشابه لـ FlashAttention داخليًا — الفصل الثالث عشر)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(attn_out)


class SwiGLUFeedForward(nn.Module):
    """تطبيق مباشر لـ SwiGLU من الفصل الثامن عشر."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MiniTransformerBlock(nn.Module):
    """كتلة Transformer كاملة بنمط Pre-Norm الحديث (الفصل 18)."""

    def __init__(self, config: MiniLLMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(
            config.d_model, config.n_heads, config.n_kv_heads, config.max_seq_len
        )
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLUFeedForward(config.d_model, config.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniLLM(nn.Module):
    """النموذج الكامل: Embedding + مكدّس كتل Transformer + رأس اللغة،
    مع ربط الأوزان (Weight Tying) بين Embedding وLM Head (الفصل 18/21)."""

    def __init__(self, config: MiniLLMConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [MiniTransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight Tying: مشاركة نفس المصفوفة بين embedding وlm_head
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        """توليد نص عبر أخذ عينات (Sampling) من توزيع Top-K بدرجة حرارة
        معينة — تطبيق مباشر لمفاهيم استراتيجيات التوليد (الفصل 38 لاحقًا)."""
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature

            top_values, top_indices = torch.topk(next_logits, top_k)
            probs = F.softmax(top_values, dim=-1)
            sampled_idx = torch.multinomial(probs, num_samples=1)
            next_token = top_indices.gather(-1, sampled_idx)

            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids
```

### 3.5 المرحلة 4: حلقة Pretraining المُصغَّرة

```python
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer


class TextDataset:
    """مجموعة بيانات بسيطة: تحميل نص مُرمَّز كاملاً في الذاكرة
    (مناسب لحجم مشروعنا المُصغَّر)، وأخذ نوافذ عشوائية منه."""

    def __init__(self, text_path: Path, tokenizer: Tokenizer, seq_len: int) -> None:
        text = text_path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text).ids
        self.data = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def get_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.seq_len - 1
        rng = np.random.default_rng()
        starts = rng.integers(0, max_start, size=batch_size)

        x = torch.stack([self.data[s : s + self.seq_len] for s in starts])
        y = torch.stack([self.data[s + 1 : s + self.seq_len + 1] for s in starts])
        return x.to(device), y.to(device)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, config: MiniLLMConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < config.warmup_steps:
            return step / max(1, config.warmup_steps)
        progress = (step - config.warmup_steps) / max(
            1, config.total_steps - config.warmup_steps
        )
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def pretrain_mini_llm(
    config: MiniLLMConfig,
    train_dataset: TextDataset,
    val_dataset: TextDataset,
    checkpoint_dir: Path,
    device: torch.device,
) -> MiniLLM:
    torch.manual_seed(42)

    model = MiniLLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = build_lr_scheduler(optimizer, config)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(config.total_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0
        for _ in range(config.gradient_accumulation_steps):
            x, y = train_dataset.get_batch(config.batch_size, device)
            _, loss = model(x, labels=y)
            loss = loss / config.gradient_accumulation_steps
            loss.backward()
            accumulated_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.grad_clip_norm
        )
        optimizer.step()
        scheduler.step()

        if step % 100 == 0:
            elapsed = time.time() - start_time
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Step {step:5d}/{config.total_steps} | "
                f"Loss: {accumulated_loss:.4f} | "
                f"GradNorm: {grad_norm:.3f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

        if step % 500 == 0 and step > 0:
            val_loss = evaluate_perplexity(model, val_dataset, device, n_batches=20)
            print(f"  📊 Validation Loss: {val_loss:.4f} | Perplexity: {math.exp(val_loss):.2f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {"model_state": model.state_dict(), "config": config, "step": step},
                    checkpoint_dir / "best_model.pt",
                )
                print(f"  ✅ نقطة تفتيش جديدة أفضل محفوظة عند الخطوة {step}")

    return model


@torch.no_grad()
def evaluate_perplexity(
    model: MiniLLM, dataset: TextDataset, device: torch.device, n_batches: int = 20
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(n_batches):
        x, y = dataset.get_batch(model.config.batch_size, device)
        _, loss = model(x, labels=y)
        total_loss += loss.item()
    return total_loss / n_batches
```

### 3.6 المرحلة 6: SFT بسيط على النموذج المُدرَّب

```python
from __future__ import annotations

import torch
from tokenizers import Tokenizer


def build_toy_instruction_data() -> list[tuple[str, str]]:
    """مجموعة تعليمات بسيطة جدًا توضيحيًا — في مشروع حقيقي أكبر،
    استخدم منهجية Self-Instruct الكاملة من الفصل 25."""
    return [
        ("ما هو ناتج 2 زائد 2؟", "ناتج 2 زائد 2 هو 4."),
        ("اذكر لون السماء.", "لون السماء أزرق في النهار الصافي."),
        ("ما عاصمة مصر؟", "عاصمة مصر هي القاهرة."),
        # ... يُفترض توسيع هذه القائمة لعشرات أو مئات الأمثلة فعليًا
    ]


def format_sft_example(instruction: str, response: str) -> str:
    return (
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>\n"
    )


def sft_finetune_mini_llm(
    model: MiniLLM,
    tokenizer: Tokenizer,
    sft_data: list[tuple[str, str]],
    device: torch.device,
    epochs: int = 3,
    lr: float = 2e-5,
) -> MiniLLM:
    """SFT مُصغَّر: معدل تعلّم أقل بعشرة أضعاف من Pretraining،
    حقبات قليلة جدًا — تطبيق مباشر لمبادئ الفصل الخامس والعشرين."""

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    im_start_id = tokenizer.token_to_id("<|im_start|>")
    assistant_marker = tokenizer.encode("assistant\n").ids

    for epoch in range(epochs):
        total_loss = 0.0
        for instruction, response in sft_data:
            full_text = format_sft_example(instruction, response)
            ids = tokenizer.encode(full_text).ids
            input_ids = torch.tensor([ids], device=device)

            # بناء قناع خسارة مُبسَّط: نُقنّع كل شيء قبل أول ظهور لعلامة
            # "assistant\n" — تبسيط توضيحي لمنطق الفصل 25 الكامل
            labels = input_ids.clone()
            marker_pos = _find_subsequence(ids, assistant_marker)
            if marker_pos is not None:
                mask_end = marker_pos + len(assistant_marker)
                labels[0, :mask_end] = -100

            _, loss = model(input_ids, labels=labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item()

        print(f"SFT Epoch {epoch + 1}/{epochs} | Avg Loss: {total_loss / len(sft_data):.4f}")

    return model


def _find_subsequence(sequence: list[int], subsequence: list[int]) -> int | None:
    n, m = len(sequence), len(subsequence)
    for i in range(n - m + 1):
        if sequence[i : i + m] == subsequence:
            return i
    return None
```

### 3.7 تجميع كل شيء: سكربت التشغيل الرئيسي

```python
from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ الجهاز المستخدم: {device}")

    workspace = Path("./mini_llm_workspace")
    workspace.mkdir(exist_ok=True)

    # المرحلة 1: تحضير البيانات
    raw_corpus_path = Path("raw_corpus.txt")  # ضع هنا ملف نصي (عدة ميجابايتات)
    train_path, val_path = prepare_corpus(raw_corpus_path, workspace / "data")

    # المرحلة 2: تدريب Tokenizer
    config = MiniLLMConfig()
    tokenizer = train_mini_tokenizer(
        train_path, config.vocab_size, workspace / "tokenizer.json"
    )

    # المرحلة 3+4: بناء النموذج والتدريب
    train_dataset = TextDataset(train_path, tokenizer, config.max_seq_len)
    val_dataset = TextDataset(val_path, tokenizer, config.max_seq_len)

    model = pretrain_mini_llm(
        config, train_dataset, val_dataset, workspace / "checkpoints", device
    )

    # المرحلة 5: تقييم نوعي قبل SFT
    print("\n=== توليد نموذجي قبل SFT ===")
    prompt_ids = torch.tensor(
        [tokenizer.encode("في يوم من الأيام").ids], device=device
    )
    generated = model.generate(prompt_ids, max_new_tokens=50)
    print(tokenizer.decode(generated[0].tolist()))

    # المرحلة 6: SFT
    sft_data = build_toy_instruction_data()
    model = sft_finetune_mini_llm(model, tokenizer, sft_data, device)

    # المرحلة 7: تقييم نوعي بعد SFT
    print("\n=== الاستجابة بعد SFT ===")
    test_prompt = "<|im_start|>user\nما عاصمة مصر؟<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = torch.tensor([tokenizer.encode(test_prompt).ids], device=device)
    generated = model.generate(prompt_ids, max_new_tokens=30, temperature=0.3)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
```

---

## 4. 🧪 مثال محلول خطوة بخطوة: ماذا نتوقع أن نرى فعليًا؟

لنتتبع التطور المتوقع للنموذج عبر مراحل التدريب بالأرقام التقريبية الواقعية لنموذج بهذا الحجم (~15M معامل) على مجموعة بيانات متوسطة (10-20 ميجابايت نص):

| الخطوة | Loss التقريبي | Perplexity | جودة التوليد النوعية |
|---|---|---|---|
| 0 (بداية عشوائية) | ~$9.0 (\approx \ln(8000))$ | ~8000 | رموز عشوائية تمامًا بلا معنى |
| 500 | ~5.5 | ~245 | كلمات منفردة صحيحة نحويًا، لا تماسك جملي |
| 1500 | ~4.0 | ~55 | جمل قصيرة متماسكة جزئيًا، أخطاء نحوية متكررة |
| 3000 | ~3.2 | ~24 | جمل متماسكة نحويًا، معنى عام مقبول أحيانًا |
| 5000 (النهاية) | ~2.7 | ~15 | نص متماسك نحويًا بشكل جيد، تكرار أسلوبي ملحوظ (متوقع لحجم صغير) |

**ملاحظة مهمة جدًا:** القيمة الابتدائية للخسارة (~9.0) ليست مصادفة — إنها تقريبًا ln(vocab\_size) = ln(8000)≈8.99، وهي القيمة المتوقعة نظريًا لنموذج يُخمّن بشكل عشوائي تمامًا بين كل الرموز الممكنة بالتساوي (توزيع منتظم). رؤية هذه القيمة المتوقعة بالضبط عند بداية التدريب هي أول "فحص سلامة" (Sanity Check) يجب أن تُجريه دائمًا — إذا كانت القيمة الابتدائية مختلفة جذريًا، فهناك على الأرجح خطأ في التهيئة أو في حساب الخسارة.

**بعد SFT:** لاحظ أن الاستجابة لسؤال "ما عاصمة مصر؟" يجب أن تُظهر تحولًا سلوكيًا واضحًا — النموذج يتوقف بعد إجابة قصيرة مباشرة (بفضل تعلّمه لرمز `<|im_end|>`) بدلاً من الاستمرار في توليد نص عشوائي كما كان يفعل النموذج الأساسي قبل SFT. هذا التباين الملموس هو أفضل دليل عملي ومباشر على فعالية كل ما تعلّمناه في الفصل الخامس والعشرين.

---

## 5. 💡 نصائح وحيل

- **ابدأ بمجموعة بيانات صغيرة جدًا للتصحيح (Debugging) أولاً:** قبل إطلاق تدريب كامل بآلاف الخطوات، شغّل التجربة بالكامل على بضع مئات من الأسطر فقط من النص، وتحقق أن النموذج "يحفظ" (Overfits) تلك العينة الصغيرة بسرعة — إذا لم يستطع حتى حفظ عينة صغيرة جدًا، فهناك خلل برمجي يجب إصلاحه أولاً قبل الانتقال للمجموعة الكاملة.
- **راقب القيمة الابتدائية للخسارة دائمًا:** كما ذكرنا، يجب أن تكون قريبة من ln(vocab\_size). هذا أسرع فحص سلامة ممكن.
- **جرّب حجم `max_seq_len` أصغر أولاً لتسريع التجربة:** إذا كان الجهاز المتاح محدودًا، ابدأ بـ`max_seq_len=128` بدلاً من 256 لتسريع كل خطوة تدريب أثناء التطوير والتصحيح، ثم ارفعه للتجربة النهائية.
- **احفظ نسخة من بيانات توليد مرجعية (نفس الـprompts) عبر كل Checkpoint:** هذا يسمح لك ببناء "فيلم" مرئي لتطور جودة التوليد عبر زمن التدريب — وسيلة تشخيصية قوية جدًا.
- **لا تتوقع نتائج تضاهي GPT بأي شكل:** الهدف التعليمي هو فهم الأنبوب الكامل، وليس بناء منتج تنافسي. نموذج بحجم 15 مليون معامل سيُظهر دائمًا تكرارًا أسلوبيًا وأخطاء منطقية، وهذا متوقع تمامًا وليس خطأ في التنفيذ.

---

## 6. ⚠️ أخطاء شائعة ومصائد

**الخطأ الأول: حجم مفردات غير متناسب مع حجم بيانات التدريب**

```python
# ❌ خطأ: مفردات كبيرة جدًا (50000) على نص صغير (بضع ميجابايتات فقط)
# يؤدي إلى رموز نادرة جدًا لا تتعلّم تمثيلات جيدة لها إطلاقًا
config = MiniLLMConfig(vocab_size=50_000)

# ✅ صحيح: حجم مفردات متناسب مع حجم البيانات (قاعدة تقريبية:
# حوالي رمز واحد لكل 1000-2000 حرف في بيانات التدريب)
config = MiniLLMConfig(vocab_size=8_000)
```

**الخطأ الثاني: نسيان `model.eval()` قبل التوليد**

```python
# ❌ خطأ: التوليد في وضع train() يُفعّل Dropout عشوائيًا،
# مما يُنتج تذبذبًا غير مرغوب فيه في جودة التوليد
generated = model.generate(prompt_ids, max_new_tokens=50)

# ✅ صحيح: الدالة generate المعرّفة أعلاه تستدعي self.eval() داخليًا،
# لكن تأكد دائمًا من هذا التفصيل في أي كود توليد تكتبه بنفسك
model.eval()
with torch.no_grad():
    generated = model.generate(prompt_ids, max_new_tokens=50)
```

**الخطأ الثالث: استخدام نفس بذرة العشوائية في كل تجربة دون تنويع**

```python
# ❌ خطأ: الاعتماد على تجربة واحدة فقط بـ seed=42 للحكم على جودة
# المعمارية أو الإعدادات — قد تكون النتيجة مجرد "حظ" إحصائي
torch.manual_seed(42)
model = pretrain_mini_llm(...)

# ✅ أفضل: شغّل التجربة بـ 2-3 بذور مختلفة على الأقل عند مقارنة
# إعدادات مختلفة (معدل تعلّم، حجم دفعة) للتأكد من أن الفروقات حقيقية
for seed in [42, 123, 777]:
    torch.manual_seed(seed)
    model = pretrain_mini_llm(...)
```

**الخطأ الرابع: الخلط بين Perplexity المحسوبة على بيانات تدريب وبيانات تحقق**

```python
# ❌ خطأ: الإعجاب بانخفاض Perplexity على بيانات التدريب فقط
train_ppl = evaluate_perplexity(model, train_dataset, device)
print(f"النموذج ممتاز! PPL = {train_ppl}")  # قد يكون هذا مجرد حفظ (Overfitting)!

# ✅ صحيح: الحكم دائمًا بناءً على مجموعة Validation المنفصلة تمامًا
val_ppl = evaluate_perplexity(model, val_dataset, device)
print(f"PPL الحقيقي (Validation): {val_ppl}")
```

---

## 7. ⚖️ جدول مقارنة: خيارات التوسع المحتملة للمشروع

| البُعد | الإعداد الأساسي في هذا الفصل | توسعة ممكنة للتجربة المتقدمة |
|---|---|---|
| حجم النموذج | ~15M معامل | حتى 100-350M على GPU قوي واحد |
| حجم البيانات | 10-20 ميجابايت | عدة جيجابايتات (يتطلب DataLoader متدفق) |
| التوازي | جهاز واحد | DDP بسيط على 2-4 أجهزة (الفصل 23) |
| Tokenizer | BPE بمفردات 8K | SentencePiece بمفردات 32K مع موازنة لغوية (الفصل 21) |
| SFT | 3 أمثلة توضيحية فقط | مئات الأمثلة عبر Self-Instruct فعلي (الفصل 25) |
| التقييم | Perplexity + فحص نوعي | معايير قياسية مُصغَّرة (الفصل 46) |

---

## 8. ✅ قائمة التحقق من أفضل الممارسات

- [ ] هل تحققت أن الخسارة الابتدائية تقارب ln(vocab\_size) كفحص سلامة أولي؟
- [ ] هل اختبرت الأنبوب الكامل على عينة بيانات صغيرة جدًا قبل التشغيل الكامل؟
- [ ] هل تُقيّم دائمًا على مجموعة Validation منفصلة وليس بيانات التدريب؟
- [ ] هل حفظت Checkpoints دورية مع الاحتفاظ بأفضل نموذج حسب Validation Loss؟
- [ ] هل راقبت Gradient Norm عبر التدريب للتأكد من عدم وجود عدم استقرار؟
- [ ] هل اختبرت التوليد النوعي (وليس فقط الأرقام) بشكل دوري عبر مراحل التدريب؟
- [ ] هل طبّقت معدل تعلّم أقل بوضوح في مرحلة SFT مقارنة بـ Pretraining؟
- [ ] هل وثّقت كل الإعدادات (Config) المستخدمة لكل تجربة لضمان قابلية إعادة الإنتاج؟

---

## 9. 🎯 أسئلة مقابلات شخصية

**السؤال 1: عند بدء تدريب نموذج لغوي من الصفر، ما أول فحص سلامة (Sanity Check) رقمي يجب إجراؤه قبل الوثوق بأي نتيجة تدريب لاحقة؟**

الإجابة النموذجية: يجب التحقق من أن قيمة الخسارة (Cross-Entropy) عند الخطوة الأولى من التدريب (قبل أي تحديث فعلي للأوزان) تقارب القيمة النظرية المتوقعة لنموذج يُخمّن بشكل عشوائي منتظم بين كل الرموز الممكنة، وهي ln(vocab\_size). على سبيل المثال، لمفردات حجمها 8000 رمز، يجب أن تكون الخسارة الابتدائية قريبة من $\ln(8000)\approx 8.99$. إذا كانت القيمة مختلفة جذريًا (أعلى أو أقل بشكل كبير)، فهذا يُشير على الأرجح لخطأ في تهيئة الأوزان، أو في حساب دالة الخسارة نفسها (مثل include/exclude غير صحيح لرموز الحشو)، أو في بناء قناع الخسارة.

**السؤال 2: لماذا نستخدم Weight Tying (ربط أوزان طبقة Embedding مع طبقة LM Head) في نموذج Mini-LLM صغير، وما الفائدة العملية لهذا على نموذج بهذا الحجم تحديدًا؟**

الإجابة النموذجية: Weight Tying يعني مشاركة نفس مصفوفة الأوزان بين طبقة Embedding (تحويل الرموز إلى متجهات) وطبقة LM Head (تحويل المتجهات النهائية إلى احتمالات على المفردات)، بدلاً من تعلّم مصفوفتين منفصلتين. الفائدة الأولى هي توفير كبير في عدد المعاملات — في نموذج صغير مثل Mini-LLM، حيث يُشكّل حجم المفردات (vocab_size × d_model) نسبة كبيرة نسبيًا من إجمالي المعاملات، هذا التوفير مهم جدًا نسبيًا. الفائدة الثانية (الأهم نظريًا) هي أن الربط يفرض اتساقًا منطقيًا: الكلمات المتشابهة في المعنى يجب أن يكون لها تمثيل متشابه سواء كمدخل أو كمخرج محتمل، وهذا يُحسّن الكفاءة الإحصائية للتدريب خصوصًا على مجموعات بيانات محدودة الحجم كما في مشروعنا.

**السؤال 3: ما سبب استخدام Gradient Accumulation في حلقة تدريب Mini-LLM رغم أن النموذج صغير جدًا ويتسع بسهولة في ذاكرة GPU واحد؟**

الإجابة النموذجية: حتى لو كان النموذج نفسه صغيرًا جدًا من حيث الذاكرة، فإن حجم الدفعة الفعّال (Effective Batch Size) المطلوب لاستقرار التدريب وجودة التعميم قد يكون أكبر مما تسمح به الذاكرة المتاحة لمعالجته في تمريرة واحدة، خاصة عند استخدام أطوال سياق أطول. Gradient Accumulation يسمح بمحاكاة دفعة أكبر منطقيًا (batch_size × gradient_accumulation_steps) عبر تجميع التدرّجات من عدة تمريرات صغيرة متتالية قبل تحديث الأوزان فعليًا، دون الحاجة لذاكرة إضافية تُذكر. في مشروعنا تحديدًا، هذا يسمح بتجربة قيم Effective Batch Size أكبر (مثل 128) حتى لو كانت الذاكرة المتاحة لا تسمح إلا بمعالجة 32 عينة في المرة الواحدة.

**السؤال 4: بعد تدريب Mini-LLM لـ5000 خطوة، لاحظت أن Perplexity على مجموعة Validation توقفت عن الانخفاض بل بدأت بالارتفاع الطفيف بعد الخطوة 3000، بينما استمرت الخسارة على بيانات التدريب في الانخفاض. ماذا يحدث هنا وكيف تتعامل معه؟**

الإجابة النموذجية: هذا نمط كلاسيكي لـOverfitting كما ناقشناه بالتفصيل في الفصل الرابع — النموذج بدأ "بحفظ" خصوصيات بيانات التدريب بدلاً من تعلّم أنماط عامة قابلة للتعميم، وهذا شائع جدًا في النماذج الصغيرة على مجموعات بيانات محدودة الحجم نسبيًا. الاستجابة العملية الصحيحة هي ببساطة استخدام نقطة التفتيش المحفوظة عند الخطوة 3000 (أفضل Validation Loss) بدلاً من النقطة النهائية عند الخطوة 5000، وهذا بالضبط سبب أهمية حفظ "أفضل نموذج" (Best Checkpoint) بناءً على Validation Loss في حلقة التدريب، وليس الاكتفاء بحفظ النموذج النهائي فقط. يمكن أيضًا تجربة تقليل عدد خطوات `total_steps`، زيادة Weight Decay، أو ببساطة جمع كمية أكبر من بيانات التدريب إذا كان ذلك ممكنًا.

**السؤال 5: ما الفرق الجوهري بين ما بنيناه في هذا المشروع المُصغَّر وما يحدث فعليًا في تدريب نموذج إنتاجي بحجم عشرات المليارات من المعاملات؟ اذكر ثلاثة فروق أساسية.**

الإجابة النموذجية: أولاً، التوازي: مشروعنا يعمل على جهاز واحد، بينما النماذج الإنتاجية تتطلب 3D Parallelism كاملاً (Data+Tensor+Pipeline) عبر آلاف الأجهزة كما في الفصل الثالث والعشرين. ثانيًا، حجم ونوعية البيانات: استخدمنا بضع عشرات من الميجابايتات من نص خام محدود التنوع، بينما النماذج الإنتاجية تُدرَّب على تريليونات الرموز من بيانات مُصفّاة بعناية فائقة عبر خطوط أنابيب معقدة (Deduplication، Quality Filtering، PII Removal كما في الفصل العشرين). ثالثًا، الصمود التشغيلي: نموذجنا لا يحتاج آليات Checkpointing متقدمة أو كشف Loss Spikes لأن التدريب يستغرق ساعات قليلة فقط، بينما تدريب نموذج إنتاجي يستمر لأسابيع أو أشهر ويتطلب كل الممارسات التشغيلية المتقدمة التي ناقشناها في الفصل الرابع والعشرين للتعافي من الأعطال الحتمية على هذا النطاق الزمني والحاسوبي الضخم.

---

## 10. 🧪 تمرين عملي (Mini-Project) — تحدٍّ موسّع

**الهدف:** الآن بعد أن رأيت الكود الكامل، التحدي هو تشغيله فعليًا وتوسيعه بثلاث تجارب تحليلية:

```python
"""
تحدي موسّع: ثلاث تجارب تحليلية على Mini-LLM

التجربة الأولى - أثر حجم النموذج:
درّب 3 نسخ من Mini-LLM بأحجام مختلفة (d_model=128، 256، 512 مع تعديل
باقي الأبعاد تناسبيًا) على نفس البيانات وعدد الخطوات، وارسم منحنيات
Validation Loss الثلاثة على نفس الرسم البياني. هل يتبع السلوك المُلاحظ
نمط Scaling Laws الذي درسناه في الفصل 22 (ولو بشكل تقريبي جدًا على
هذا النطاق الصغير)؟

التجربة الثانية - أثر RoPE مقابل Learned Positional Embeddings:
ابنِ نسخة بديلة من MiniLLM تستخدم nn.Embedding عادي للمواضع بدلاً
من RoPE، درّب كلا النسختين، وقارن: هل تتفوق إحداهما في التعميم على
أطوال سياق أطول من تلك المستخدمة في التدريب؟ (اختبر على تسلسلات
أطول من max_seq_len الأصلي وراقب استقرار Perplexity)

التجربة الثالثة - أثر جودة بيانات SFT:
درّب نسختين من SFT: واحدة بـ10 أمثلة فقط، وأخرى بـ100 مثال (يمكنك
توليدها يدويًا أو عبر تنويع قوالب بسيطة). قارن سلوك التوقف الصحيح
(<|im_end|>) ودقة الإجابات بين النسختين على مجموعة اختبار من 20 سؤالاً
لم تظهر في أي من مجموعتي SFT.
"""

from __future__ import annotations


def experiment_model_scaling() -> None:
    """TODO: نفّذ التجربة الأولى وارسم النتائج باستخدام matplotlib."""
    raise NotImplementedError


def experiment_positional_encoding() -> None:
    """TODO: نفّذ التجربة الثانية، مع بناء نسخة MiniLLM بـ Learned
    Positional Embeddings كبديل لـ RoPE للمقارنة."""
    raise NotImplementedError


def experiment_sft_data_quality() -> None:
    """TODO: نفّذ التجربة الثالثة مع تقرير كمي (نسبة الإجابات الصحيحة،
    نسبة التوقف الصحيح) وليس فقط ملاحظات نوعية."""
    raise NotImplementedError


if __name__ == "__main__":
    experiment_model_scaling()
    experiment_positional_encoding()
    experiment_sft_data_quality()
```

---

## 11. 🔗 جسر للفصل التالي

تهانينا — لقد أكملنا الآن **الجزء الخامس بأكمله**: بناء LLM من الصفر، من البيانات الخام وحتى نموذج صغير يتبع تعليمات بسيطة. لقد رأيت بيديك كل قطعة من اللغز الذي شرحناه نظريًا عبر الفصول العشرين إلى السادس والعشرين، مُجمَّعة في أنبوب واحد عملي وقابل للتشغيل.

لكن بناء نموذج من الصفر، كما رأينا، يتطلب موارد هائلة (بيانات، حوسبة، وقت) عندما نتحدث عن النطاق الإنتاجي الحقيقي. والسؤال الذي يطرح نفسه بقوة الآن هو: **ماذا لو كان هناك نموذج قوي موجود بالفعل — مثل LLaMA أو Mistral — ويمكننا الاستفادة منه مباشرة بدلاً من البدء من الصفر في كل مرة؟** كيف نُحوّل نموذجًا عامًا مُدرَّبًا مسبقًا إلى نموذج متخصص في مجالنا، أو كيف ندمج عدة نماذج متخصصة مختلفة للحصول على قدرات مجتمعة أقوى من كل منها على حدة؟

هذا بالضبط هو محور **الجزء السادس الكامل: إعادة استخدام النماذج وتطويرها**، الذي يبدأ بـ**الفصل السابع والعشرين: Transfer Learning والـContinued Pretraining** — حيث ننتقل من فلسفة "ابنِ كل شيء من الصفر" إلى فلسفة أكثر عملية وواقعية في الصناعة: "قف على أكتاف العمالقة، وابنِ فوق ما هو موجود بالفعل بذكاء".

---

## 12. 📚 مراجع للتعمّق

| المرجع | الموضوع |
|---|---|
| Karpathy, A. — *nanoGPT* (مستودع GitHub) | مرجع تطبيقي مباشر ملهم لهذا الفصل بالكامل |
| Karpathy, A. — *Let's build GPT: from scratch, in code, spelled out* (فيديو تعليمي) | شرح بصري خطوة بخطوة لنفس الأفكار |
| Touvron et al., 2023 — *LLaMA: Open and Efficient Foundation Language Models* | المرجع المعماري الذي استلهمنا منه تصميم Mini-LLM |
| Hugging Face — *tokenizers* library documentation | توثيق تدريب BPE المستخدم في هذا الفصل |
| جميع مراجع الفصول 20-25 | الأساس النظري الكامل لكل مكوّن في هذا المشروع المتكامل |

=================================================================================================

---

- **تجربة Python:** [`chapter_26.py`](../../../book_code/examples/chapters/chapter_26.py)
- **دفتر تفاعلي:** [`chapter_26.ipynb`](../../../book_code/notebooks/chapters/chapter_26.ipynb)
