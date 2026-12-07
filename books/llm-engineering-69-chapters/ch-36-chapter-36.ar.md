# <span class="chapter-number">36 / 69</span> الفصل 36: التحسين المباشر للتفضيلات (DPO) {#chapter-36 .chapter-title}

![خريطة الفصل 36: الفصل 36: التحسين المباشر للتفضيلات (DPO)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-36.svg){.mind-map}

![مخطط مفاهيم الفصل 36: الفصل 36: التحسين المباشر للتفضيلات (DPO)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-36.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

في نهاية الفصل الماضي، تركتك أمام سؤال مُحيّر: هل يمكن فعلًا التخلّص من كل هذا التعقيد — نموذج مكافأة منفصل، خوارزمية PPO الحسّاسة، أربعة نماذج متزامنة، وAdvantage Estimation المعقَّد — والوصول لنفس الهدف بطريقة أبسط؟

في مايو 2023، نشر فريق من جامعة ستانفورد (Rafailov et al.) ورقة بعنوان جريء: *"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"*. الفكرة المركزية فيها أشبه بخدعة رياضية أنيقة: بدل حلّ مسألة التعلّم المعزَّز الكاملة (تدريب Reward Model ثم تحسين سياسة عبره بـ PPO)، اكتشف الباحثون أنه يمكن **اشتقاق الحل الأمثل النظري لهذه المسألة تحليليًا (Analytically)**، ثم إعادة صياغته كدالة خسارة واحدة بسيطة، تُشبه تدريب تصنيف ثنائي عاديًا تقريبًا — **بدون أي نموذج مكافأة منفصل، وبدون أي خطوة تعلّم معزَّز على الإطلاق**.

هذا ليس تبسيطًا تقريبيًا أو حيلة هندسية؛ إنه **إعادة صياغة رياضية مكافئة تمامًا** (Mathematically Equivalent) لنفس الهدف الذي تسعى إليه RLHF، لكن بمسار حسابي مختلف جذريًا وأبسط بكثير هندسيًا. السطر الواحد الذي يُلخّص جوهر الورقة: **"نموذجك اللغوي نفسه هو بالفعل نموذج مكافأة ضمني — لا تحتاج تدريب واحد منفصل."**

هذا الاكتشاف أحدث ثورة عملية حقيقية: معظم النماذج مفتوحة المصدر المُحاذاة جيدًا التي تراها اليوم (Zephyr، Llama 3 Instruct في مراحله، Mistral Instruct، وعشرات غيرها) تستخدم DPO أو أحد مشتقاتها بدل RLHF الكلاسيكي الكامل، لأن التكلفة الهندسية أقل بكثير والنتائج غالبًا مماثلة أو قريبة جدًا. هذا الفصل سيأخذك عبر الاشتقاق الرياضي الكامل خطوة بخطوة — وهو من أرقى وأجمل الاشتقاقات في كامل هذا الكتاب — ثم لتطبيقه عمليًا بكود كامل.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الحدسية: لماذا السياسة المثلى "تعرف" المكافأة ضمنيًا؟

تذكّر هدف RLHF من الفصل الماضي: نريد سياسة $\pi_{\theta}$ تُعظّم المكافأة المتوقَّعة، لكن دون الابتعاد كثيرًا عن $\pi_{ref}$. هذا في جوهره **مسألة تحسين مقيَّدة (Constrained Optimization)** — ولمسائل كهذه بصيغة معينة (كما سنرى)، يوجد أحيانًا **حل مغلق الصيغة (Closed-Form Solution)** لا يحتاج خوارزمية تكرارية معقّدة مثل PPO للوصول إليه؛ يمكن كتابته مباشرة كمعادلة رياضية.

الحدس الأعمق: إذا كانت السياسة المثلى $\pi^{*}$ لها علاقة رياضية واضحة ومباشرة بدالة المكافأة r ونموذج الإشارة $\pi_{ref}$، فيمكننا **عكس** هذه العلاقة: بدل حساب $\pi^{*}$ من r (كما تفعل PPO تدريجيًا)، يمكننا التعبير عن r بدلالة $\pi^{*}$ و $\pi_{ref}$ مباشرة. وبما أن ما نهتم به فعليًا في بيانات التفضيل هو **الفرق** بين مكافأتين ($r(y_{w}) - r(y_{l})$ في معادلة Bradley-Terry)، فإن أي حدود غير معروفة في هذه العلاقة (كثابت التطبيع Z(x)) **تُلغى تلقائيًا بالطرح**! هذا بالضبط ما يجعل DPO ممكنة.

### 🟡 الطبقة الآلية: الاشتقاق الرياضي الكامل

#### الخطوة 1: هدف RLHF والحل التحليلي المغلق

نبدأ من نفس الهدف الذي رأيناه في الفصل الماضي:


> **max₍π₍θ₎₎𝔼₍x~𝒟, y~π₍θ₎(y|x)₎[r(x, y)] − βKL(π₍θ₎(y|$x)\parallel\pi_{ref}(y$|x))**


هذه الصيغة معروفة في أدبيات التعلّم المعزَّز بأنها **مسألة تعظيم مكافأة مع تنظيم بالإنتروبيا النسبية (KL-regularized reward maximization)**، ولها حل مغلق الصيغة معروف (يُشتَق عبر Lagrangian أو مباشرة بحساب التغاير):


> **π⁽*⁾(y|$x) = (1) / (Z(x))\pi_{ref}(y$|x)exp((1) / (β)r(x, y))**


حيث Z(x) = ∑₍y₎π₍ref₎(y|x)exp((1) / (β)r(x, y)) هو **ثابت تطبيع (Partition Function)** يعتمد فقط على x (لا على y)، ولسوء الحظ **غير قابل للحساب عمليًا** لأنه يتطلب الجمع على كل الاستجابات الممكنة y — وهذا تحديدًا ما جعل الباحثين سابقًا يتجنبون استخدام هذه الصيغة مباشرة ويلجؤون لـ PPO بدلًا من ذلك.

**دعنا نتحقق بالحدس لماذا هذا الحل منطقي:** لاحظ أن الاستجابات ذات المكافأة العالية r(x, y) تحصل على وزن أسّي أكبر exp(r/β)، بينما β يتحكّم "بحدّة" هذا التفضيل — β صغير يعني تفضيل شديد للمكافأة العالية (حتى لو ابتعدنا كثيرًا عن $\pi_{ref}$)، و β كبير يعني البقاء قريبًا جدًا من $\pi_{ref}$ بغض النظر عن المكافأة.

#### الخطوة 2: عزل دالة المكافأة

الخطوة الذكية الآن: نأخذ المعادلة أعلاه ونحلّها جبريًا من أجل r(x, y) بدلًا من $\pi^{*}$:


> **π⁽*⁾(y|$x) \cdot Z(x) = \pi_{ref}(y$|x) · exp((1) / (β)r(x, y))**


> **exp((1) / (β)r(x, y)) = (π⁽*⁾(y|$x) \cdot Z(x)) / (\pi_{ref}(y$|x))**


بأخذ ln للطرفين وضرب بـ β:


> **r(x, y) = βlog(π⁽*⁾(y|$x)) / (\pi_{ref}(y$|x)) + βlogZ(x)**


هذه معادلة مذهلة: تقول إن دالة المكافأة r(x, y) يمكن التعبير عنها **تمامًا** بدلالة السياسة المثلى $\pi^{*}$ ونموذج الإشارة $\pi_{ref}$، زائد حدٍّ إضافي βlogZ(x) لا يعتمد على y إطلاقًا — فقط على x.

#### الخطوة 3: التعويض في Bradley-Terry — هنا تحدث المعجزة

تذكّر دالة Bradley-Terry من الفصل الماضي:


> **$P(y_{w}≻y_{l}\mid x) = \sigma(r(x, y_{w}) - r(x, y_{l}))$**


الآن نُعوّض بالصيغة التي اشتققناها لـ r(x, y):


> **r(x, y₍w₎) − r(x, yₗ) = [βlog(π⁽*⁾(y₍w₎|$x)) / (\pi_{ref}(y_{w}$|$x)) + \beta logZ(x)] - [\beta \log(\pi^{*}(y_{l}$|$x)) / (\pi_{ref}(y_{l}$|x)) + βlogZ(x)]**


لاحظ هذا السطر بعناية — حدّ βlogZ(x) **يظهر مرتين بنفس القيمة بالضبط (لأنه يعتمد على x فقط، لا على $y_{w}$ أو $y_{l}$)، ويُحذَف تمامًا بالطرح!**


> **r(x, y₍w₎) − r(x, yₗ) = βlog(π⁽*⁾(y₍w₎|$x)) / (\pi_{ref}(y_{w}$|$x)) - \beta \log(\pi^{*}(y_{l}$|$x)) / (\pi_{ref}(y_{l}$|x))**


هذا بالضبط سرّ عبقرية DPO: **الثابت الذي جعل الحل المغلق "غير قابل للحساب عمليًا" يختفي تلقائيًا** في اللحظة التي نحتاج فيها فقط الفرق بين مكافأتين، وهو بالضبط ما تحتاجه معادلة Bradley-Terry!

#### الخطوة 4: دالة خسارة DPO النهائية

بالتعويض في معادلة Bradley-Terry، واستبدال $\pi^{*}$ بالسياسة القابلة للتدريب $\pi_{\theta}$ التي نريد الوصول بها لهذا المثالي:


> **P₍θ₎(y₍w₎≻yₗ∣x) = σ(βlog(π₍θ₎(y₍w₎|$x)) / (\pi_{ref}(y_{w}$|$x)) - \beta \log(\pi_{\theta}(y_{l}$|$x)) / (\pi_{ref}(y_{l}$|x)))**


والآن، بدل تدريب نموذج مكافأة منفصل بخسارة Bradley-Terry ثم استخدامه في PPO، نُدرّب **السياسة $\pi_{\theta}$ نفسها مباشرة** لتعظيم احتمالية هذا التفضيل، عبر دالة الخسارة:


> **ℒ₍DPO₎(θ) = − 𝔼₍(x, y₍w₎, yₗ)~𝒟₎[logσ(βlog(π₍θ₎(y₍w₎|$x)) / (\pi_{ref}(y_{w}$|$x)) - \beta \log(\pi_{\theta}(y_{l}$|$x)) / (\pi_{ref}(y_{l}$|x)))]**


هذه هي معادلة DPO الكاملة. لاحظ ما **لا نحتاجه** هنا مقارنة بـ RLHF الكامل:
- ❌ لا نموذج مكافأة منفصل يُدرَّب بشكل مستقل
- ❌ لا خطوة توليد (Rollout/Sampling) أثناء التدريب
- ❌ لا خوارزمية PPO أو Advantage Estimation أو GAE
- ❌ لا Value Model / Critic رابع

كل ما نحتاجه: **نموذجان فقط** ($\pi_{\theta}$ القابل للتدريب و$\pi_{ref}$ المجمَّد)، ودالة خسارة واحدة تُحسَب مباشرة على بيانات تفضيل ثابتة (Offline)، تمامًا كما نفعل في Supervised Fine-tuning العادي.

### 🔴 التعمّق: فهم "المكافأة الضمنية" ولماذا العنوان ليس مبالغة تسويقية

عنوان الورقة "Your Language Model is Secretly a Reward Model" ليس استعارة شعرية، بل حقيقة رياضية دقيقة. من اشتقاقنا، يمكننا تعريف:


> **r^₍θ₎(x, y) = βlog(π₍θ₎(y|$x)) / (\pi_{ref}(y$|x))**


هذه هي **المكافأة الضمنية (Implicit Reward)** التي يُمثّلها النموذج $\pi_{\theta}$ نفسه بعد تدريبه بـ DPO — دون أن ندرّب شبكة منفصلة لها إطلاقًا! بعد التدريب، يمكنك فعليًا استخدام $\pi_{\theta}$ المُدرَّب كنموذج مكافأة لتقييم أي استجابة جديدة، لأن العلاقة الرياضية بين "احتمال توليد استجابة ما" و"جودتها المُقدَّرة" أصبحت مُضمَّنة مباشرة في فرق احتمالات log بين النموذج المُدرَّب ونموذج الإشارة.

هذا يُفسّر أيضًا **لماذا نحتاج $\pi_{ref}$ طوال عملية التدريب** في DPO (وليس فقط كمرجع نظري): لأن "المكافأة الضمنية" مُعرَّفة **نسبةً** إلى $\pi_{ref}$، تمامًا كما كانت عقوبة KL في RLHF مُعرَّفة بالنسبة لنفس النموذج المرجعي.

#### تحليل سلوك التدرّج (Gradient) لفهم ديناميكية التدريب

من المفيد جدًا فهم شكل التدرّج لدالة خسارة DPO لفهم ما "تفعله" الخوارزمية فعليًا أثناء كل خطوة تحديث:


> **∇₍θ₎ℒ₍DPO₎ = − β𝔼₍(x, y₍w₎, yₗ)₎[σ(r^₍θ₎(x, yₗ) − r^₍θ₎(x, y₍w₎))₍⏟₎₍"وزن" الخطأ الحالي₎ · [∇₍θ₎logπ₍θ₎(y₍w₎|$x) - \nabla_{\theta}\log\pi_{\theta}(y_{l}$|x)]]**


هذا يكشف آلية بديهية جدًا: التدرّج **يزيد** احتمالية $y_{w}$ (الاستجابة المفضَّلة) و**يُقلّل** احتمالية $y_{l}$ (المرفوضة)، بوزن يتناسب مع مدى "خطأ" النموذج الحالي (إذا كان النموذج يُقيّم $y_{l}$ أعلى من $y_{w}$ خطأً، فإن معامل σ( · ) يكون قريبًا من 1، فيُطبَّق تصحيح قوي؛ إذا كان النموذج مصيبًا بالفعل، التصحيح يكون ضئيلًا). هذا بالضبط سلوك مرغوب لأي خوارزمية تعلّم فعّالة — تركيز الجهد على الأخطاء الفعلية.

## 4. مثال محلول End-to-End

### الخطوة 1: بناء دالة خسارة DPO من الصفر

```python
"""
بناء DPO من الصفر لفهم الآلية الداخلية بالكامل
Python 3.13+ | PyTorch 2.x
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


def compute_sequence_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels_mask: torch.Tensor,
) -> torch.Tensor:
    """
    يحسب مجموع log-probabilities للتوكنز الفعلية في الاستجابة فقط
    (نتجاهل توكنز الـ prompt عبر labels_mask).
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]           # إزاحة بمقدار واحد (توقّع التوكن التالي)
    targets = input_ids[:, 1:]
    mask = labels_mask[:, 1:]                     # نفس الإزاحة لقناع التسميات

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(log_probs, 2, targets.unsqueeze(-1)).squeeze(-1)

    # مجموع log-probs فقط على توكنز الاستجابة (ليس الـ prompt)
    sequence_log_prob = (token_log_probs * mask).sum(dim=-1)
    return sequence_log_prob


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    دالة خسارة DPO الكاملة كما اشتققناها رياضيًا:

    L = -log(sigmoid(β * [(log π_θ(y_w) - log π_ref(y_w)) - (log π_θ(y_l) - log π_ref(y_l))]))
    """
    # الفرق بين السياسة والـ Reference لكل من الاستجابة المفضَّلة والمرفوضة
    policy_log_ratio = policy_chosen_logps - policy_rejected_logps
    reference_log_ratio = reference_chosen_logps - reference_rejected_logps

    # هذا هو المقياس الداخلي لمعادلة DPO: الفرق بين الفروق
    logits = beta * (policy_log_ratio - reference_log_ratio)

    loss = -F.logsigmoid(logits).mean()

    # إحصائيات مفيدة للمراقبة أثناء التدريب
    with torch.no_grad():
        implicit_reward_chosen = beta * (policy_chosen_logps - reference_chosen_logps)
        implicit_reward_rejected = beta * (policy_rejected_logps - reference_rejected_logps)
        reward_accuracy = (implicit_reward_chosen > implicit_reward_rejected).float().mean()
        reward_margin = (implicit_reward_chosen - implicit_reward_rejected).mean()

    stats = {
        "loss": loss.item(),
        "reward_accuracy": reward_accuracy.item(),
        "reward_margin": reward_margin.item(),
        "implicit_reward_chosen_mean": implicit_reward_chosen.mean().item(),
        "implicit_reward_rejected_mean": implicit_reward_rejected.mean().item(),
    }

    return loss, stats
```

### الخطوة 2: حلقة تدريب DPO كاملة من الصفر

```python
"""
حلقة تدريب DPO كاملة — نموذجان فقط، بلا PPO وبلا Reward Model منفصل
"""

import copy
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class DPOExample:
    prompt: str
    chosen: str
    rejected: str


class DPODataset(Dataset):
    def __init__(self, examples: list[DPOExample], tokenizer, max_length: int = 512):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def _tokenize_with_mask(self, prompt: str, response: str) -> dict:
        """يُرجع input_ids كاملة + قناع يُفعَّل فقط على توكنز الاستجابة (لا الـ prompt)."""
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        response_ids = self.tokenizer(response, add_special_tokens=False).input_ids + [self.tokenizer.eos_token_id]

        input_ids = prompt_ids + response_ids
        labels_mask = [0] * len(prompt_ids) + [1] * len(response_ids)

        input_ids = input_ids[: self.max_length]
        labels_mask = labels_mask[: self.max_length]

        padding_len = self.max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * padding_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_len
        labels_mask = labels_mask + [0] * padding_len

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels_mask": torch.tensor(labels_mask),
        }

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        chosen_enc = self._tokenize_with_mask(ex.prompt, ex.chosen)
        rejected_enc = self._tokenize_with_mask(ex.prompt, ex.rejected)
        return {
            "chosen_input_ids": chosen_enc["input_ids"],
            "chosen_attention_mask": chosen_enc["attention_mask"],
            "chosen_labels_mask": chosen_enc["labels_mask"],
            "rejected_input_ids": rejected_enc["input_ids"],
            "rejected_attention_mask": rejected_enc["attention_mask"],
            "rejected_labels_mask": rejected_enc["labels_mask"],
        }


def train_dpo(
    model_name: str,
    train_examples: list[DPOExample],
    beta: float = 0.1,
    num_epochs: int = 3,
    learning_rate: float = 5e-7,
    device: str = "cuda",
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # السياسة القابلة للتدريب (نبدأ من نموذج SFT)
    policy_model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    policy_model.train()

    # Reference Model: نسخة مجمَّدة تمامًا — لاحظ: نموذجان فقط، لا أربعة!
    reference_model = copy.deepcopy(policy_model).to(device)
    reference_model.eval()
    for p in reference_model.parameters():
        p.requires_grad = False

    dataset = DPODataset(train_examples, tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        epoch_stats = {"loss": [], "reward_accuracy": [], "reward_margin": []}

        for batch in dataloader:
            chosen_ids = batch["chosen_input_ids"].to(device)
            chosen_mask = batch["chosen_attention_mask"].to(device)
            chosen_labels_mask = batch["chosen_labels_mask"].to(device)
            rejected_ids = batch["rejected_input_ids"].to(device)
            rejected_mask = batch["rejected_attention_mask"].to(device)
            rejected_labels_mask = batch["rejected_labels_mask"].to(device)

            # log-probs من السياسة الحالية (قابلة للتدريب)
            policy_chosen_logps = compute_sequence_log_probs(
                policy_model, chosen_ids, chosen_mask, chosen_labels_mask
            )
            policy_rejected_logps = compute_sequence_log_probs(
                policy_model, rejected_ids, rejected_mask, rejected_labels_mask
            )

            # log-probs من Reference Model (بدون تدرّجات)
            with torch.no_grad():
                reference_chosen_logps = compute_sequence_log_probs(
                    reference_model, chosen_ids, chosen_mask, chosen_labels_mask
                )
                reference_rejected_logps = compute_sequence_log_probs(
                    reference_model, rejected_ids, rejected_mask, rejected_labels_mask
                )

            loss, stats = dpo_loss(
                policy_chosen_logps, policy_rejected_logps,
                reference_chosen_logps, reference_rejected_logps,
                beta=beta,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
            optimizer.step()

            for k in epoch_stats:
                epoch_stats[k].append(stats[k])

        avg_loss = sum(epoch_stats["loss"]) / len(epoch_stats["loss"])
        avg_acc = sum(epoch_stats["reward_accuracy"]) / len(epoch_stats["reward_accuracy"])
        avg_margin = sum(epoch_stats["reward_margin"]) / len(epoch_stats["reward_margin"])
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, "
              f"Reward Accuracy={avg_acc:.2%}, Reward Margin={avg_margin:.4f}")

    return policy_model
```

**ملاحظة جوهرية حول "Reward Accuracy" هنا:** رغم أننا لم ندرّب أي Reward Model صريح، إلا أننا قادرون على حساب "دقة المكافأة الضمنية" — نسبة الحالات التي يُقدّر فيها النموذج المكافأة الضمنية للاستجابة المفضَّلة أعلى من المرفوضة. هذا مؤشر تدريب أساسي يجب أن يرتفع تدريجيًا نحو 100% مع تقدّم التدريب الناجح، تمامًا كما كانت "دقة التفضيل" مؤشرًا أساسيًا لتدريب Reward Model في RLHF.

### الخطوة 3: الاستخدام الإنتاجي عبر مكتبة `trl`

```python
"""
استخدام DPOTrainer من مكتبة trl للتطبيق الإنتاجي المُحسَّن
pip install trl transformers datasets peft
"""

from trl import DPOConfig, DPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
from peft import LoraConfig  # يمكن دمج DPO مع LoRA مباشرة لكفاءة أكبر!


MODEL_NAME = "./sft-model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

policy_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
# ملاحظة: إذا لم تُمرَّر ref_model، تستنتج المكتبة تلقائيًا نسخة مجمَّدة من نفس النموذج
# أو تستخدم نفس النموذج مع تعطيل محولات LoRA (إذا استُخدم PEFT) لتوفير الذاكرة

# تنسيق البيانات المطلوب من DPOTrainer: أعمدة prompt, chosen, rejected
raw_data = [
    {
        "prompt": "اشرح لي ما هو الذكاء الاصطناعي",
        "chosen": "الذكاء الاصطناعي هو فرع من علوم الحاسوب يهدف لبناء أنظمة قادرة على أداء مهام تتطلب عادة ذكاءً بشريًا، مثل التعلّم واتخاذ القرار وفهم اللغة.",
        "rejected": "الذكاء الاصطناعي شيء معقد جدًا ولا أحد يفهمه بشكل كامل، إنه مستقبل كل شيء تقريبًا.",
    },
    {
        "prompt": "كيف أتعلم البرمجة من الصفر؟",
        "chosen": "ابدأ بلغة سهلة مثل Python، تعلّم الأساسيات (المتغيرات، الحلقات، الدوال)، ثم مارس عبر مشاريع صغيرة تدريجية الصعوبة.",
        "rejected": "البرمجة صعبة جدًا، تحتاج سنوات طويلة، ومعظم الناس يفشلون فيها، لذا فكّر جيدًا قبل البدء.",
    },
    # في مشروع حقيقي: آلاف الأمثلة من بيانات تفضيل حقيقية
]

train_dataset = Dataset.from_list(raw_data)

dpo_config = DPOConfig(
    output_dir="./dpo-model",
    beta=0.1,                        # β في معادلة DPO — يتحكّم بقوة الانحراف المسموح
    learning_rate=5e-7,              # DPO يحتاج معدلات تعلّم منخفضة جدًا، أقل حتى من RLHF
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    max_length=512,
    max_prompt_length=256,
    logging_steps=1,
    report_to="none",
)

# يمكن دمج LoRA مباشرة — "QDPO" فعليًا، كفاءة ذاكرة مذهلة
peft_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

dpo_trainer = DPOTrainer(
    model=policy_model,
    args=dpo_config,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
    peft_config=peft_config,  # إضافة هذا السطر وحده تُحوّل DPO العادي إلى نسخة فعّالة بالذاكرة
)

dpo_trainer.train()
dpo_trainer.save_model("./dpo-model-final")
```

لاحظ هنا نقطة عملية رائعة: تمرير `peft_config` إلى `DPOTrainer` يُدمج LoRA مباشرة داخل عملية DPO. وفي هذه الحالة، المكتبة تستخدم **حيلة ذكية جدًا لتوفير الذاكرة**: بدل تحميل نسختين كاملتين من النموذج (Policy وReference)، تُحمّل نسخة واحدة فقط، وتحسب $\log\pi_{ref}$ عبر **تعطيل محولات LoRA مؤقتًا** (`model.disable_adapter()`) ثم إعادة تفعيلها — لأن النموذج الأساسي بدون LoRA هو بالضبط $\pi_{ref}!$ هذه حيلة هندسية بالغة الذكاء توفّر تقريبًا نصف الذاكرة المطلوبة مقارنة بتحميل نموذجين منفصلين كاملين.

## 5. 💡 نصائح وحيل عملية

- **استخدم معدل تعلّم منخفض جدًا** ($5 \times 10^{ − 7}$ إلى 1 × 10⁽ − 6⁾) — DPO حسّاس جدًا لمعدلات التعلّم العالية، وقد يتسبب تجاوزها بانهيار سريع في جودة النموذج (Degenerate outputs).
- **راقب "Reward Margin" (الفرق بين المكافأة الضمنية للمفضَّل والمرفوض) لا الخسارة فقط.** هامش متزايد تدريجيًا هو إشارة صحية؛ هامش يقفز فجأة لقيم كبيرة جدًا قد يشير لـ Overfitting على أزواج تفضيل معينة.
- **ادمج DPO مع LoRA دائمًا تقريبًا في الممارسة العملية** — الحيلة المذكورة أعلاه (تعطيل Adapter بدل نموذج Reference منفصل) توفّر ذاكرة هائلة بلا أي تضحية في جودة النتيجة.
- **اختبر قيمًا متعددة لـ β** (عادة بين 0.01 و0.5) — β أصغر يسمح بانحراف أكبر عن $\pi_{ref}$ (تعلّم أقوى لكن خطر أعلى للانحراف)، β أكبر يُقيّد السياسة بقرب أكبر من السلوك الأصلي.
- **تأكد أن بيانات SFT السابقة و بيانات DPO من نفس التوزيع تقريبًا** (نفس نوع الأسئلة/المهام) — DPO يُحسّن سلوكًا موجودًا، فجوة كبيرة بين توزيعَي البيانات تُضعف فعاليته.

## 6. ⚠️ أخطاء شائعة ومصائد

- **الخلط بين DPO وSFT العادي في طريقة إعداد البيانات.** DPO يحتاج **أزواج** (مفضَّل، مرفوض) لنفس الـ prompt، لا أمثلة فردية موسومة فقط.
- **نسيان أن حساب log-probabilities يجب أن يكون على توكنز الاستجابة فقط، لا على الـ prompt.** تضمين توكنز الـ prompt في الحساب يُدخل ضوضاء غير مرتبطة بجودة الاستجابة ذاتها.
- **ظاهرة Overfitting السريع المعروفة في DPO:** بعكس RLHF التي تُولّد عيّنات جديدة باستمرار (On-policy)، DPO تتدرّب على بيانات ثابتة (Offline) — هذا يجعلها عرضة أكثر للـ Overfitting السريع على بيانات التدريب المحدودة، خصوصًا مع عدد قليل من حقب التدريب (Epochs) المفرط.
- **تجاهل أن جودة بيانات التفضيل تحدّد سقف الأداء تمامًا كما في Reward Model من RLHF.** DPO لا يُخفف من حساسية النتيجة لجودة بيانات التفضيل — فقط يُبسّط الطريق التقني لاستخدامها.
- **افتراض أن DPO يُحقق دائمًا نفس جودة RLHF الكامل.** دراسات تجريبية متعددة تُظهر أن DPO يُطابق أو يقترب كثيرًا من RLHF في معظم الحالات، لكن RLHF الكامل (مع PPO On-policy) قد يتفوّق في سيناريوهات معينة تتطلب استكشافًا أوسع (Exploration) لم تغطّه بيانات التفضيل الثابتة أصلًا.

## 7. ⚖️ جدول مقارنة: RLHF مقابل DPO

| المعيار | RLHF (PPO) | DPO |
|---|---|---|
| **عدد النماذج النشطة أثناء التدريب** | 4 (Policy, Reference, Reward, Value) | 2 (Policy, Reference) |
| **خطوة توليد أثناء التدريب (Online Sampling)؟** | نعم (Rollout في كل تكرار) | لا (بيانات ثابتة Offline) |
| **الاستقرار أثناء التدريب** | هش نسبيًا، يحتاج معايرة دقيقة | أكثر استقرارًا بكثير (أقرب لـ SFT عاديًا) |
| **التعقيد الهندسي للتطبيق** | عالٍ جدًا | منخفض نسبيًا |
| **الحاجة لنموذج مكافأة منفصل صريح** | نعم، يُدرَّب بشكل مستقل أولًا | لا، "ضمني" في النموذج نفسه |
| **استهلاك الذاكرة** | ضخم (4 نماذج) | متوسط (نموذجان، قابل للتخفيض أكثر بـ LoRA) |
| **القدرة على استكشاف استجابات جديدة تمامًا** | أعلى (On-policy exploration) | محدودة بتوزيع بيانات التفضيل الموجودة |
| **خطر Reward Hacking** | موجود وموثّق جيدًا | أقل وضوحًا (لا يوجد نموذج مكافأة منفصل "يُخدَع" صراحة) |
| **خطر Overfitting على بيانات التدريب** | أقل (بيانات متجدّدة عبر Rollouts) | أعلى (بيانات ثابتة محدودة) |
| **الانتشار العملي الحالي (2024-2025)** | أقل شيوعًا للتطبيقات الجديدة | الخيار الافتراضي الشائع لمعظم النماذج المفتوحة |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل بدأت من نموذج SFT عالي الجودة قبل تطبيق DPO؟
- [ ] هل بيانات التفضيل بصيغة أزواج (prompt, chosen, rejected) صحيحة ومتسقة؟
- [ ] هل استخدمت معدل تعلّم منخفضًا جدًا ($~10^{ − 7}$ إلى $10^{ − 6}$)؟
- [ ] هل راقبت Reward Accuracy وReward Margin أثناء التدريب لا الخسارة فقط؟
- [ ] هل جرّبت قيمًا متعددة لـ β للعثور على التوازن الأمثل؟
- [ ] هل دمجت DPO مع LoRA لتوفير الذاكرة إن كانت الموارد محدودة؟
- [ ] هل اختبرت على عدد حقب تدريب محدود جدًا لتجنّب Overfitting السريع المعروف؟
- [ ] هل قارنت النموذج النهائي مع نموذج SFT الأصلي على عيّنة تقييم بشرية مستقلة؟
- [ ] هل تأكدت أن توزيع بيانات DPO قريب من توزيع بيانات SFT السابقة؟

## 9. 🎯 أسئلة مقابلات

**س1: اشتق (أو اشرح الخطوات الأساسية) لكيفية الوصول من هدف RLHF المقيَّد بـ KL إلى دالة خسارة DPO.**
> نبدأ من هدف RLHF: تعظيم المكافأة المتوقَّعة مطروحًا منها عقوبة KL عن $\pi_{ref}$. هذه المسألة لها حل تحليلي مغلق الصيغة: π⁽*⁾(y|$x)\propto\pi_{ref}(y$|x)exp(r(x, y)/β). بحل هذه المعادلة من أجل r(x, y)، نحصل على $r(x, y) = \beta \log(\pi^{*}/\pi_{ref}) + \beta logZ(x)$. عند التعويض في معادلة Bradley-Terry التي تحتاج فقط الفرق $r(y_{w}) - r(y_{l})$، فإن حدّ βlogZ(x) (المستقل عن y) يُحذف تلقائيًا بالطرح، مُنتجًا دالة خسارة تعتمد فقط على فروق log-probabilities بين السياسة ونموذج الإشارة لكل من الاستجابتين، دون الحاجة لحساب Z(x) المستحيل عمليًا أصلًا.

**س2: لماذا يُسمّى DPO بأن النموذج اللغوي "نموذج مكافأة سرّي"؟**
> لأن الاشتقاق الرياضي يُظهر أن دالة المكافأة r(x, y) يمكن التعبير عنها تمامًا بدلالة فرق log-probabilities بين السياسة المدرَّبة ونموذج الإشارة: r^₍θ₎(x, y) = βlog(π₍θ₎(y|$x)/\pi_{ref}(y$|x)). هذا يعني أن أي نموذج لغوي مُدرَّب بـ DPO "يحتوي" فعليًا على نموذج مكافأة ضمني داخل أوزانه نفسها، يمكن استخراجه واستخدامه للتقييم، دون أن نكون قد درّبنا شبكة منفصلة لهذا الغرض مطلقًا.

**س3: ما سبب كون DPO أكثر عرضة للـ Overfitting مقارنة بـ RLHF الكلاسيكي رغم بساطته؟**
> RLHF تُولّد عيّنات جديدة من السياسة الحالية في كل تكرار تدريب (On-policy Sampling)، مما يُعرّض النموذج باستمرار لتنويعات جديدة تمنع الحفظ المفرط لأمثلة محددة. أما DPO فتتدرّب على مجموعة بيانات تفضيل **ثابتة** (Offline) حُدِّدت مسبقًا، فإذا تدرّب النموذج عليها لعدد حقب كبير جدًا، يمكن أن "يحفظ" أنماط هذه البيانات المحددة بدل تعميم المبدأ الأعمق وراء التفضيل، خصوصًا إذا كانت مجموعة البيانات صغيرة نسبيًا.

**س4: هل يمكن استخدام DPO وRLHF معًا في نفس خط أنابيب (Pipeline) تدريب واحد؟**
> نعم، وهذا نمط شائع عمليًا: يمكن استخدام DPO كخطوة أولى سريعة وفعّالة من حيث التكلفة لتحقيق معظم المحاذاة المطلوبة انطلاقًا من بيانات تفضيل موجودة مسبقًا، ثم (اختياريًا) تطبيق جولة إضافية خفيفة من RLHF الكامل مع نموذج مكافأة مُدرَّب حديثًا لصقل سلوكيات دقيقة إضافية تتطلب استكشافًا On-policy لم تغطّه بيانات DPO الثابتة. بعض الأنظمة الإنتاجية الحديثة تستخدم بالفعل تسلسلًا هجينًا مشابهًا لهذا.

**س5: ما تأثير قيمة β في DPO عمليًا، وكيف تختارها؟**
> β يتحكّم بشدّة "القيد" على الانحراف عن $\pi_{ref}$ — رياضيًا، هو نفس β في عقوبة KL من هدف RLHF الأصلي. قيمة β صغيرة (مثل 0.01) تسمح للنموذج بالانحراف بقوة أكبر نحو تعظيم التفضيل حتى لو ابتعد كثيرًا عن السلوك الأصلي (خطر فقدان قدرات عامة)، بينما β كبيرة (مثل 0.5) تُقيّد النموذج بقرب شديد من $\pi_{ref}$ (تعلّم أبطأ وأكثر تحفظًا). عمليًا، القيمة الشائعة المُستخدَمة في معظم التطبيقات الناجحة تتراوح بين 0.1 و0.3، وتُختار بالتجربة على عيّنة تحقق (Validation set) صغيرة قبل التدريب الكامل.

## 10. 🧪 تمرين عملي

**Mini-project: مقارنة تجريبية مباشرة بين RLHF وDPO**

1. استخدم نفس بيانات التفضيل التي بنيتها في تمرين الفصل الماضي (RLHF)، وطبّق DPO عليها باستخدام الكود المبني من الصفر في هذا الفصل.

2. قارن النتائج النهائية على نفس مجموعة تقييم: (أ) جودة الاستجابات (تقييم بشري أو عبر نموذج قوي كحكم، LLM-as-a-Judge — سنتعمّق في هذا بالجزء التاسع)، (ب) زمن التدريب الكلي، (ج) استهلاك الذاكرة الأقصى (Peak GPU Memory)، (د) استقرار منحنى الخسارة عبر خطوات التدريب.

3. **تحدٍّ للمتقدمين:** نفّذ نسخة من DPO مع عدد حقب تدريب متزايدة (1, 3, 5, 10) على نفس مجموعة بيانات صغيرة نسبيًا (50-100 مثال)، وارصد تجريبيًا نقطة ظهور Overfitting (حيث تستمر الخسارة بالانخفاض على بيانات التدريب لكن جودة الاستجابات الفعلية على أمثلة جديدة تبدأ بالتدهور) — وثّق هذه النقطة بأمثلة ملموسة من مخرجات النموذج.

## 11. 🔗 جسر إلى الفصل القادم

لقد رأيت الآن كيف تحوّلت معادلة RLHF المعقّدة إلى خسارة أنيقة واحدة عبر اشتقاق رياضي بارع. لكن DPO نفسه ليس "الكلمة الأخيرة" في هذا المجال — فقط شهرين بعد نشرها، بدأ الباحثون يكتشفون قيودًا دقيقة فيها: ماذا لو لم تملك أصلًا **أزواج تفضيل** (مفضَّل مقابل مرفوض لنفس السؤال)، بل فقط تقييمات فردية منفصلة (هذه الاستجابة "جيدة" أو "سيئة" بدون مقارنة مباشرة)؟ وماذا لو أردت تبسيط العملية أكثر، بدمج خطوتَي SFT وDPO في **خطوة تدريب واحدة فقط**، موفّرًا الحاجة حتى لنموذج Reference المنفصل؟

هذه الأسئلة بالضبط قادت لظهور موجة من التقنيات الأحدث في 2024: **KTO** (التي تعمل ببيانات غير مُزاوجة)، **ORPO** (التي تدمج SFT والمحاذاة في خطوة واحدة دون أي نموذج Reference على الإطلاق)، وأطر أكثر طموحًا مثل **Constitutional AI** من Anthropic التي تسعى لمحاذاة ذاتية شبه كاملة بأقل تدخل بشري مباشر ممكن. في الفصل القادم، سنستكشف هذه الجبهة المتطوّرة بسرعة من تقنيات المحاذاة الحديثة، ونفهم بالضبط أي مشكلة محدَّدة من قيود DPO تحلّها كل واحدة منها.

## 12. 📚 مراجع للتعمّق

- Rafailov, R., et al. (2023). *"Direct Preference Optimization: Your Language Model is Secretly a Reward Model."* NeurIPS — الورقة التأسيسية لـ DPO والاشتقاق الكامل.
- Azar, M. G., et al. (2023). *"A General Theoretical Paradigm to Understand Learning from Human Preferences."* — تحليل نظري أعمق يُفسّر DPO ضمن إطار أعم، ويُمهّد لـ IPO.
- Tunstall, L., et al. (2023). *"Zephyr: Direct Distillation of LM Alignment."* Hugging Face — دراسة حالة تطبيقية ناجحة لـ DPO على نطاق واسع.
- مكتبة `trl` من Hugging Face: github.com/huggingface/trl — يحتوي `DPOTrainer` الجاهز للإنتاج مع كل التحسينات (دمج LoRA، إلخ).
- Rafailov, R., et al. — ملاحظات المؤلفين التقنية على GitHub حول تفاصيل التطبيق العملي: github.com/eric-mitchell/direct-preference-optimization

---

🎬 **في الفصل القادم، سنكتشف ماذا يحدث حين يقرر الباحثون أن حتى DPO لا يزال "معقّدًا أكثر من اللازم".**
=================================================================================================================

---

- **تجربة Python:** [`chapter_36.py`](../../../book_code/examples/chapters/chapter_36.py)
- **دفتر تفاعلي:** [`chapter_36.ipynb`](../../../book_code/notebooks/chapters/chapter_36.ipynb)
