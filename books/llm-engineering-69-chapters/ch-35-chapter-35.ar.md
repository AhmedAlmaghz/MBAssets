# <span class="chapter-number">35 / 69</span> الفصل 35: التعلّم المعزَّز من التغذية الراجعة البشرية (RLHF) {#chapter-35 .chapter-title}

![خريطة الفصل 35: الفصل 35: التعلّم المعزَّز من التغذية الراجعة البشرية (RLHF)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-35.svg){.mind-map}

![مخطط مفاهيم الفصل 35: الفصل 35: التعلّم المعزَّز من التغذية الراجعة البشرية (RLHF)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-35.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

في نهاية عام 2022، كان لدى OpenAI نموذج GPT-3.5 قادر فعليًا على توليد نصوص متماسكة ومعلومات صحيحة غالبًا. لكن حين تسأله سؤالًا بسيطًا، كانت الإجابات أحيانًا مطوّلة بلا داعٍ، أو تتجاهل جزءًا من السؤال، أو تتبنى نبرة غير مناسبة، أو — في أسوأ الحالات — تُقدّم معلومات ضارة بثقة تامة. النموذج كان "يعرف" الكثير، لكنه لم يكن "يعرف كيف يتصرّف بما يعرفه" بالطريقة التي يريدها البشر فعليًا.

المشكلة الجوهرية هنا ليست مشكلة معرفة (التي حللناها في الفصل 32)، وليست مشكلة أسلوب بسيط يمكن حلّه بـ LoRA على بيانات موسومة (الفصل 34). المشكلة أعمق: **كيف تُعلّم نموذجًا مفهومًا غامضًا مثل "مفيد" و"غير ضار" و"صادق"**، حين لا توجد "إجابة واحدة صحيحة" يمكن وسمها في بيانات تدريب تقليدية؟ لا يوجد دفتر إجابات لسؤال "ما هي أفضل إجابة ممكنة لهذا السؤال؟" — توجد فقط **تفضيلات نسبية**: هذه الإجابة أفضل من تلك، لأسباب قد لا نستطيع حتى صياغتها بوضوح كقاعدة صريحة.

هذا بالضبط ما دفع فريق OpenAI (مستلهمين من عمل سابق في Christiano et al. 2017) لابتكار حلٍّ هندسي بالغ الذكاء والتعقيد في آنٍ واحد: **بدل تعليم النموذج "الإجابة الصحيحة" مباشرة، علّمه أولًا "كيف يبدو التفضيل البشري" عبر نموذج منفصل (Reward Model)، ثم استخدم هذا النموذج كبوصلة لتوجيه سلوك النموذج الأصلي عبر التعلّم المعزَّز.**

هذا هو RLHF — التقنية التي حوّلت GPT-3 الخام إلى ChatGPT، وأصبحت لعقود (حتى ظهور بدائل أبسط سنناقشها في الفصل القادم) حجر الزاوية في كل عملية محاذاة (Alignment) جادة لنموذج لغوي كبير. وهي أيضًا واحدة من أكثر الموضوعات تعقيدًا وتطلّبًا للفهم العميق في مقابلات هندسة LLM — لأنها تتطلب منك إدارة **أربعة نماذج مختلفة في آنٍ واحد**، كل واحد له دور مختلف تمامًا.


## 3. الشرح المتدرّج: حدس → رياضيات → كود

### 🟢 الطبقة الحدسية: ثلاث مراحل، كل واحدة تبني على سابقتها

تخيّل أنك تدرّب طالبًا ليكتب مقالات ممتازة. العملية الطبيعية تمرّ بثلاث مراحل:

**المرحلة 1 (SFT - من الفصل 34):** تُعطيه أمثلة كثيرة من "مقالات جيدة مكتوبة بأسلوب الكتابة المطلوب" ليُقلّدها. هذا يُعطيه أساسًا جيدًا، لكنه لا يزال يُقلّد فقط — لم يتعلّم بعد "لماذا" مقال أفضل من آخر.

**المرحلة 2 (تدريب Reward Model):** بدل أن تكتب له "القاعدة الذهبية" لتقييم جودة المقال (مستحيل عمليًا لأنها معقدة وغامضة)، تُعطيه زوجين من المقالات وتقول: "هذا أفضل من ذاك". بعد مئات الأمثلة من هذا النوع، يتعلّم الطالب (أو في حالتنا، نموذج منفصل) **نمطًا ضمنيًا للتفضيل** — دالة تُقيّم أي مقال جديد برقم يعكس "كم سيعجب بشريًا محكِّمًا؟"

**المرحلة 3 (تحسين السياسة بـ PPO):** الآن، وبدل الاعتماد فقط على التقليد الساذج، يبدأ الطالب (النموذج الأصلي) بكتابة مقالات تجريبية، يُرسلها للمُقيِّم (Reward Model) الذي درّبناه، يحصل على درجة، ويُعدّل أسلوبه تدريجيًا ليزيد هذه الدرجة — **مع قيد صارم مهم جدًا: لا تبتعد كثيرًا عن أسلوبك الأصلي الجيد الذي تعلّمته في SFT**، كي لا "يهرطق" (Reward Hacking) ويكتشف ثغرة في نموذج التقييم تُعطيه درجات عالية بلا معنى فعلي.

هذا القيد الأخير — "حسّن لكن لا تبتعد كثيرًا" — هو جوهر خوارزمية PPO، وسنراه رياضيًا بدقة بعد قليل.

### 🟡 الطبقة الآلية: المرحلة 1 — تدريب نموذج المكافأة

#### لماذا مقارنات زوجية لا تقييمات مطلقة؟

لماذا لا نطلب من المُقيّمين البشريين ببساطة إعطاء كل إجابة درجة من 1 إلى 10؟ المشكلة أن البشر **غير متسقين** في إصدار أحكام مطلقة (شخص قد يعطي 7، آخر يعطي 9 لنفس الإجابة)، لكنهم **متسقون جدًا** في الأحكام النسبية ("أيهما أفضل، A أم B؟"). هذا مبدأ معروف في علم النفس القياسي (Psychometrics) ويُستخدم في نموذج **Bradley-Terry** الكلاسيكي لتحويل مقارنات زوجية إلى درجات قابلة للترتيب (Scalar Scores).

#### دالة خسارة Bradley-Terry

نفترض أن لكل استجابة y على مُدخَل x درجة مكافأة حقيقية كامنة $r^{*}(x, y)$ لا نراها مباشرة، لكننا نرى فقط تفضيلات البشر. نموذج Bradley-Terry يفترض أن احتمال تفضيل الاستجابة $y_{w}$ (الفائزة، Winner) على $y_{l}$ (الخاسرة، Loser) هو:


> **P(y₍w₎≻yₗ∣x) = (exp(r⁽*⁾(x, y₍w₎))) / (exp(r⁽*⁾(x, y₍w₎)) + exp(r⁽*⁾(x, yₗ))) = σ(r⁽*⁾(x, y₍w₎) − r⁽*⁾(x, yₗ))**


حيث σ هي دالة Sigmoid. نُدرّب شبكة عصبية $r_{\phi}(x, y)$ (عادة نفس بنية النموذج اللغوي، لكن برأس إخراج (Head) واحد يُنتج رقمًا واحدًا بدل توزيع احتمالي على المفردات) لتُقارب $r^{*}$، عبر تعظيم احتمالية البيانات المُلاحَظة، أي تصغير دالة الخسارة:


> **$\mathcal{L}_{RM}(\phi) = - \mathbb{E}_{(x, y_{w}, y_{l})~𝒟}[\log\sigma(r_{\phi}(x, y_{w}) - r_{\phi}(x, y_{l}))]$**


هذه الدالة بسيطة جدًا مفاهيميًا: إذا كان r₍ϕ₎(x, y₍w₎)≫r₍ϕ₎(x, yₗ) (النموذج واثق أن الفائزة أفضل بفارق كبير)، فإن σ( · ) تقترب من 1، و − $\log(1) = 0$ (خسارة منخفضة، جيد). إذا كان النموذج مخطئًا (يُعطي الخاسرة درجة أعلى)، الخسارة تكون عالية، مما يدفع التدريب لتصحيح هذا.

### 🟡 الطبقة الآلية: المرحلة 2 — PPO والهدف الرياضي الكامل

الآن وقد حصلنا على $r_{\phi}$ قادر على تقييم أي استجابة، نريد تحسين **السياسة** (Policy) π₍θ₎ — أي النموذج اللغوي نفسه، حيث θ أوزانه القابلة للتدريب — بحيث تُنتج استجابات ذات مكافأة أعلى. هذه مسألة تعلّم معزَّز كلاسيكية، والخوارزمية المُستخدَمة هي **PPO** (Schulman et al., 2017).

#### لماذا لا نُعظّم المكافأة مباشرة بأقصى جشع؟

لو حسّنّا 𝔼[r₍ϕ₎(x, y)] بدون أي قيود، فسيجد النموذج بسرعة **"ثغرات" في نموذج المكافأة** لم يُدرَّب عليها جيدًا — نصوصًا غريبة، أو متكررة، أو بلا معنى فعليًا لكنها تخدع $r_{\phi}$ لإعطائها درجة عالية (ظاهرة **Reward Hacking**). لمنع هذا، نحتاج قيدين:

1. **عقوبة KL Divergence:** لا تسمح لـ $\pi_{\theta}$ (السياسة الحالية) بالابتعاد كثيرًا عن $\pi_{ref}$ (نسخة مجمَّدة من نموذج SFT الأصلي، تُسمى **Reference Model**).

2. **Clipping في PPO نفسها:** لا تسمح بخطوات تحديث كبيرة جدًا دفعة واحدة، حتى ضمن حدود الـ KL.

#### الهدف الكامل للمكافأة المُعدَّلة

الهدف الحقيقي الذي نُعظّمه عمليًا ليس المكافأة الخام، بل مكافأة مُعدَّلة بعقوبة الانحراف:


> **$R(x, y) = r_{\phi}(x, y) - \beta \cdot \mathrm{KL}(\pi_{\theta}( \cdot |x)\parallel\pi_{ref}( \cdot |x))$**


حيث β معامل يتحكّم بقوة العقوبة. عمليًا، الـ KL تُقدَّر لكل توكن مُولَّد عبر الفرق بين احتمالات log الاثنين:


> **$\mathrm{KL}_{t}\approx \log\pi_{\theta}(y_{t}|x, y_{<t}) - \log\pi_{ref}(y_{t}|x, y_{<t})$**


#### الدالة الهدف المُقتَصَّة (Clipped Surrogate Objective)

هذا هو قلب PPO رياضيًا. نُعرّف أولًا **نسبة الاحتمال (Probability Ratio)** بين السياسة الجديدة والقديمة (قبل هذه الخطوة التحديثية تحديدًا، وليس Reference Model):


> **$r_{t}(\theta) = (\pi_{\theta}(y_{t}|x, y_{<t})) / (\pi_{\theta_{old}}(y_{t}|x, y_{<t}))$**


ثم نُعرّف **Advantage** A^₍t₎ — مقياس "كم كانت هذه الخطوة أفضل من المتوسط المتوقَّع؟" (سنشرحها أدناه عبر GAE). الدالة الهدف لـ PPO هي:


> **$\mathcal{L}^{CLIP}(\theta) = \mathbb{E}_{t}[\min(r_{t}(\theta)A^{t}, clip(r_{t}(\theta), 1 - \epsilon, 1 + \epsilon)A^{t})]$**


حيث ϵ عادة قيمة صغيرة مثل 0.2. الفكرة: إذا كانت $A^{t}>0$ (خطوة جيدة)، فنريد زيادة احتمالها، لكن **حتى 1 + ϵ ضعف فقط** لمنع تحديث جشع مفرط دفعة واحدة؛ إذا كانت $A^{t}<0$، نريد تقليل الاحتمال لكن أيضًا بقيد مماثل. دالة `min` مع `clip` تضمن أن أي تحديث يتجاوز الحدود المسموحة **لا يُحسب له فضل إضافي** في الدالة الهدف، فعليًا "يُطفئ" الحافز للتحديثات الجذرية.

### 🔴 التعمّق: Generalized Advantage Estimation (GAE)

كيف نحسب $A^{t}$ فعليًا؟ نحتاج نموذجًا رابعًا: **Value Model (Critic)** V₍ψ₎(x, y₍<t₎)، يُقدّر "المكافأة المستقبلية المتوقَّعة" من هذه النقطة فصاعدًا. الـ Advantage الأساسي هو الفرق بين المكافأة الفعلية والمتوقَّعة (TD Error):


> **$\delta_{t} = R_{t} + \gamma V_{\psi}(s_{t + 1}) - V_{\psi}(s_{t})$**


لكن استخدام $\delta_{t}$ وحده مُضطرب إحصائيًا (High Variance)، بينما استخدام المكافأة الكلية التراكمية وحدها متحيّز (High Bias، خصوصًا لتسلسلات طويلة). GAE (Schulman et al., 2016) يُقدّم حلًا وسطًا عبر متوسط مرجَّح أسّيًا لـ TD Errors عبر خطوات مستقبلية:


> **A^₍t₎⁽GAE(γ, λ)⁾ = ∑ₗ₌₀⁽∞⁾(γλ)⁽l⁾δ₍t + l₎**


حيث $\lambda\in[0, 1]$ يتحكّم بالمقايضة بين التحيّز (Bias) والتباين $(Variance): \lambda = 0$ يعطي TD Error الأساسي (تباين منخفض، تحيّز أعلى)، $\lambda = 1$ يعطي عائد مونت كارلو الكامل (تحيّز منخفض، تباين أعلى).

## 4. مثال محلول End-to-End

### الخطوة 1: تدريب نموذج المكافأة (Reward Model)

```python
"""
تدريب نموذج المكافأة (Reward Model) من بيانات تفضيل بشرية
Python 3.13+ | PyTorch 2.x | transformers
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader


class RewardModel(nn.Module):
    """
    نموذج مكافأة: يُغلّف نموذجًا لغويًا أساسيًا ويستبدل رأس توليد
    اللغة برأس Scalar واحد يُنتج درجة تقييم واحدة لكل تسلسل.
    """

    def __init__(self, base_model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.backbone.config.hidden_size
        # رأس المكافأة: يُسقط التمثيل المخفي النهائي إلى رقم واحد
        self.reward_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden)

        # نأخذ تمثيل آخر توكن فعلي (غير Padding) لكل تسلسل
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        last_hidden = hidden_states[batch_indices, sequence_lengths]  # (batch, hidden)

        reward = self.reward_head(last_hidden).squeeze(-1)  # (batch,)
        return reward


@dataclass
class PreferencePair:
    prompt: str
    chosen: str      # الاستجابة المفضَّلة (y_w)
    rejected: str     # الاستجابة المرفوضة (y_l)


class PreferenceDataset(Dataset):
    def __init__(self, pairs: list[PreferencePair], tokenizer, max_length: int = 512):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        pair = self.pairs[idx]
        chosen_text = f"{pair.prompt}\n{pair.chosen}"
        rejected_text = f"{pair.prompt}\n{pair.rejected}"

        chosen_enc = self.tokenizer(
            chosen_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        rejected_enc = self.tokenizer(
            rejected_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )

        return {
            "chosen_input_ids": chosen_enc.input_ids.squeeze(0),
            "chosen_attention_mask": chosen_enc.attention_mask.squeeze(0),
            "rejected_input_ids": rejected_enc.input_ids.squeeze(0),
            "rejected_attention_mask": rejected_enc.attention_mask.squeeze(0),
        }


def reward_model_loss(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> torch.Tensor:
    """
    دالة خسارة Bradley-Terry:
    L = -log(sigmoid(r_chosen - r_rejected))
    """
    return -F.logsigmoid(chosen_rewards - rejected_rewards).mean()


def train_reward_model(
    model: RewardModel,
    dataloader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 1e-5,
    device: str = "cuda",
) -> RewardModel:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(num_epochs):
        total_loss, correct_predictions, total_samples = 0.0, 0, 0

        for batch in dataloader:
            chosen_rewards = model(
                batch["chosen_input_ids"].to(device),
                batch["chosen_attention_mask"].to(device),
            )
            rejected_rewards = model(
                batch["rejected_input_ids"].to(device),
                batch["rejected_attention_mask"].to(device),
            )

            loss = reward_model_loss(chosen_rewards, rejected_rewards)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            # دقة: كم مرة r_chosen > r_rejected فعليًا (مؤشر صحة مباشر)
            correct_predictions += (chosen_rewards > rejected_rewards).sum().item()
            total_samples += chosen_rewards.size(0)

        accuracy = correct_predictions / total_samples
        print(f"Epoch {epoch+1}: Loss={total_loss/len(dataloader):.4f}, "
              f"Preference Accuracy={accuracy:.2%}")

    return model
```

**ملاحظة جوهرية حول "دقة التفضيل" (Preference Accuracy):** هذا المقياس — نسبة الحالات التي يُعطي فيها نموذج المكافأة درجة أعلى فعليًا للاستجابة المفضَّلة بشريًا — هو المؤشر الأهم لتقييم جودة Reward Model قبل الانتقال لمرحلة PPO. إذا كانت هذه الدقة منخفضة (قرب 50%، أي عشوائية)، فإن PPO ستُحسّن السياسة باتجاه **مكافأة لا معنى لها فعليًا**، ومهما بلغت جودة خوارزمية PPO نفسها، ستفشل العملية كاملة. هذا مثال واضح على مبدأ "القمامة تدخل، قمامة تخرج" (Garbage In, Garbage Out) في سياق RLHF تحديدًا.

### الخطوة 2: حلقة PPO المبسَّطة (لفهم الآلية الداخلية)

```python
"""
تطبيق مبسّط لحلقة PPO لتحسين سياسة نموذج لغوي
يُظهر الآلية الكاملة: 4 نماذج تعمل معًا
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer
import copy


@dataclass
class PPOConfig:
    kl_coef: float = 0.1          # β في معادلة المكافأة المُعدَّلة
    clip_epsilon: float = 0.2     # ε في Clipped Objective
    gamma: float = 1.0            # عامل الخصم (عادة 1.0 لمهام توليد النص القصيرة)
    gae_lambda: float = 0.95      # λ في GAE
    ppo_epochs: int = 4           # عدد تكرارات التحديث على نفس الدفعة
    learning_rate: float = 1e-6
    value_loss_coef: float = 0.5


class PPOTrainerFromScratch:
    """
    تطبيق تعليمي مبسّط لـ PPO يُظهر الأربعة نماذج والعلاقة بينها.
    (في الإنتاج الفعلي، استخدم مكتبة trl.PPOTrainer المُحسَّنة والمُختبَرة جيدًا)
    """

    def __init__(
        self,
        policy_model: AutoModelForCausalLM,   # السياسة القابلة للتدريب π_θ
        reward_model,                          # نموذج المكافأة r_φ (مجمَّد)
        tokenizer,
        config: PPOConfig,
        device: str = "cuda",
    ):
        self.device = device
        self.config = config
        self.tokenizer = tokenizer

        self.policy = policy_model.to(device)

        # Reference Model: نسخة مجمَّدة تمامًا من السياسة الأصلية (بعد SFT)
        self.reference_model = copy.deepcopy(policy_model).to(device)
        for p in self.reference_model.parameters():
            p.requires_grad = False
        self.reference_model.eval()

        self.reward_model = reward_model.to(device)
        for p in self.reward_model.parameters():
            p.requires_grad = False
        self.reward_model.eval()

        # Value Head: رأس إضافي بسيط فوق نفس backbone السياسة لتقدير V(s)
        hidden_size = self.policy.config.hidden_size
        self.value_head = torch.nn.Linear(hidden_size, 1).to(device)

        self.optimizer = torch.optim.AdamW(
            list(self.policy.parameters()) + list(self.value_head.parameters()),
            lr=config.learning_rate,
        )

    def generate_rollouts(self, prompts: list[str], max_new_tokens: int = 64) -> dict:
        """المرحلة 1 من كل تكرار: توليد استجابات من السياسة الحالية."""
        self.policy.eval()
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            generated = self.policy.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=1.0, top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        full_texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return {"input_ids": generated, "attention_mask": (generated != self.tokenizer.pad_token_id).long(),
                "texts": full_texts}

    def compute_rewards_and_kl(self, rollout: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """المرحلة 2: حساب المكافأة الخام من Reward Model + عقوبة KL من Reference Model."""
        input_ids = rollout["input_ids"]
        attention_mask = rollout["attention_mask"]

        with torch.no_grad():
            # مكافأة سكالر واحدة لكل تسلسل كامل من Reward Model
            raw_rewards = self.reward_model(input_ids, attention_mask)

            # احتمالات log لكل توكن من السياسة الحالية والـ Reference
            policy_logits = self.policy(input_ids, attention_mask=attention_mask).logits
            ref_logits = self.reference_model(input_ids, attention_mask=attention_mask).logits

            policy_log_probs = F.log_softmax(policy_logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

            # نأخذ log-prob للتوكن الفعلي المُولَّد في كل موضع
            token_policy_lp = torch.gather(
                policy_log_probs[:, :-1], 2, input_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            token_ref_lp = torch.gather(
                ref_log_probs[:, :-1], 2, input_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)

            # تقدير KL لكل توكن (Schulman's k1 approximation)
            per_token_kl = token_policy_lp - token_ref_lp

        return raw_rewards, per_token_kl

    def compute_advantages_gae(
        self, rewards: torch.Tensor, values: torch.Tensor, per_token_kl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """المرحلة 3: دمج المكافأة مع عقوبة KL، ثم حساب Advantage عبر GAE."""
        # المكافأة النهائية: فقط على آخر توكن + عقوبة KL موزَّعة على كل التوكنز
        seq_len = per_token_kl.size(1)
        token_rewards = -self.config.kl_coef * per_token_kl
        token_rewards[:, -1] += rewards  # المكافأة الكلية تُضاف فقط عند نهاية التسلسل

        advantages = torch.zeros_like(token_rewards)
        last_advantage = 0.0
        last_value = 0.0

        for t in reversed(range(seq_len)):
            next_value = values[:, t + 1] if t < seq_len - 1 else last_value
            delta = token_rewards[:, t] + self.config.gamma * next_value - values[:, t]
            last_advantage = delta + self.config.gamma * self.config.gae_lambda * last_advantage
            advantages[:, t] = last_advantage

        returns = advantages + values
        # تطبيع Advantage (ممارسة قياسية لتحسين استقرار التدريب)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def ppo_update_step(
        self, rollout: dict, old_log_probs: torch.Tensor,
        advantages: torch.Tensor, returns: torch.Tensor,
    ) -> dict:
        """المرحلة 4: التحديث الفعلي بالدالة الهدف المُقتَصَّة (Clipped Objective)."""
        self.policy.train()
        input_ids = rollout["input_ids"]
        attention_mask = rollout["attention_mask"]

        for _ in range(self.config.ppo_epochs):
            outputs = self.policy(input_ids, attention_mask=attention_mask, output_hidden_states=True)
            logits = outputs.logits
            log_probs = F.log_softmax(logits, dim=-1)
            new_log_probs = torch.gather(
                log_probs[:, :-1], 2, input_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)

            # القيمة المُقدَّرة الجديدة من Value Head
            hidden = outputs.hidden_states[-1][:, :-1]
            new_values = self.value_head(hidden).squeeze(-1)

            # نسبة الاحتمال r_t(θ)
            ratio = torch.exp(new_log_probs - old_log_probs)

            # الدالة الهدف المُقتَصَّة
            surr1 = ratio * advantages
            surr2 = torch.clamp(
                ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon
            ) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # خسارة Value Head (تدريب Critic ليُقدّر العوائد بدقة)
            value_loss = F.mse_loss(new_values, returns)

            total_loss = policy_loss + self.config.value_loss_coef * value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.value_head.parameters()), max_norm=1.0
            )
            self.optimizer.step()

        return {"policy_loss": policy_loss.item(), "value_loss": value_loss.item()}

    def train_step(self, prompts: list[str]) -> dict:
        """تكرار كامل واحد من RLHF: Rollout → Reward → Advantage → Update."""
        rollout = self.generate_rollouts(prompts)
        rewards, per_token_kl = self.compute_rewards_and_kl(rollout)

        with torch.no_grad():
            outputs = self.policy(rollout["input_ids"], output_hidden_states=True)
            old_log_probs_full = F.log_softmax(outputs.logits, dim=-1)
            old_log_probs = torch.gather(
                old_log_probs_full[:, :-1], 2, rollout["input_ids"][:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            old_values = self.value_head(outputs.hidden_states[-1][:, :-1]).squeeze(-1)

        advantages, returns = self.compute_advantages_gae(rewards, old_values, per_token_kl)
        stats = self.ppo_update_step(rollout, old_log_probs, advantages, returns)
        stats["mean_reward"] = rewards.mean().item()
        stats["mean_kl"] = per_token_kl.mean().item()
        return stats
```

### الخطوة 3: استخدام مكتبة `trl` في الإنتاج الفعلي

البناء من الصفر أعلاه ضروري للفهم العميق، لكن في الممارسة الإنتاجية الفعلية، نستخدم مكتبة `trl` (من Hugging Face) التي تُدير كل هذا التعقيد (التزامن بين النماذج الأربعة، GAE، إدارة الذاكرة، Batching الفعّال) بشكل مُختبَر ومُحسَّن:

```python
"""
استخدام مكتبة trl لتطبيق RLHF كامل في الإنتاج
pip install trl transformers peft
"""

from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from transformers import AutoTokenizer
import torch


MODEL_NAME = "./sft-model"  # نموذج تم ضبطه بـ SFT مسبقًا (الفصل 34)

# النموذج مع Value Head مدمج تلقائيًا (بدل بنائه يدويًا كما فعلنا أعلاه)
policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(MODEL_NAME)
reference_model = AutoModelForCausalLMWithValueHead.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

ppo_config = PPOConfig(
    learning_rate=1.41e-5,
    batch_size=64,
    mini_batch_size=8,
    ppo_epochs=4,
    kl_penalty="kl",       # نوع تقدير الـ KL
    init_kl_coef=0.2,      # β الأولي، يُعدَّل تلقائيًا (Adaptive KL Controller)
    target_kl=6.0,         # القيمة المستهدفة لـ KL — يُضبط β تلقائيًا للبقاء قربها
    gamma=1.0,
    lam=0.95,              # λ في GAE
)

ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=policy_model,
    ref_model=reference_model,
    tokenizer=tokenizer,
)

# حلقة تدريب مبسّطة (في الإنتاج: آلاف التكرارات على بيانات prompts متنوعة)
prompts = ["اشرح لي أهمية الذكاء الاصطناعي", "كيف أتعلم البرمجة بسرعة؟"]

for epoch in range(10):
    query_tensors = [tokenizer(p, return_tensors="pt").input_ids[0] for p in prompts]

    # 1) توليد استجابات
    response_tensors = ppo_trainer.generate(
        query_tensors, max_new_tokens=64, do_sample=True, top_p=0.9,
    )
    responses = [tokenizer.decode(r, skip_special_tokens=True) for r in response_tensors]

    # 2) حساب المكافآت من Reward Model المدرَّب مسبقًا (دالة خارجية في مشروع حقيقي)
    rewards = [compute_reward_from_model(q, r) for q, r in zip(prompts, responses)]
    reward_tensors = [torch.tensor(r) for r in rewards]

    # 3) خطوة PPO واحدة — المكتبة تُدير GAE، Clipping، KL Control داخليًا
    stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
    ppo_trainer.log_stats(stats, {"query": prompts, "response": responses}, rewards)

    print(f"Epoch {epoch}: mean_reward={sum(rewards)/len(rewards):.3f}, "
          f"kl={stats.get('objective/kl', 0):.3f}")
```

لاحظ هنا **Adaptive KL Controller** (`target_kl`): بدل تثبيت β كقيمة ثابتة طوال التدريب، تُدير المكتبة β ديناميكيًا — إذا تجاوزت الـ KL الفعلية القيمة المستهدفة، يُزاد β (عقوبة أقوى)، والعكس صحيح. هذا يُحافظ على توازن مستقر بين "التحسين نحو المكافأة" و"عدم الانحراف المفرط عن السلوك الأصلي الآمن".

## 5. 💡 نصائح وحيل عملية

- **لا تبدأ RLHF أبدًا من نموذج Pretrained خام.** يجب دائمًا البدء من نموذج مُضبَط بـ SFT جيد أولًا (الفصل 34) — RLHF يُحسّن سلوكًا موجودًا بالفعل، لا يبنيه من الصفر.
- **راقب الـ KL Divergence باستمرار أثناء التدريب.** إذا ارتفعت بسرعة كبيرة جدًا، فالسياسة تنحرف بخطورة عن السلوك الآمن المعروف — علامة مبكرة على Reward Hacking الوشيك.
- **استخدم عيّنة بشرية للتحقق الدوري (Human Eval Spot-Checks)** أثناء التدريب، لا فقط مؤشر المكافأة الرقمي — نموذج المكافأة نفسه قد يكون معيبًا دون أن يظهر ذلك في أرقامه الخاصة.
- **ابدأ بمعدل تعلّم منخفض جدًا** ($10^{ − 6}$ تقريبًا) — PPO على نماذج لغوية ضخمة حسّاس جدًا لمعدلات التعلّم العالية، وقد يتسبب بانهيار كامل للسياسة (Policy Collapse) بسرعة.
- **درّب Reward Model على بيانات تفضيل متنوعة ومتوازنة** (ليست كلها من نفس نوع الأسئلة) لتجنّب تحيّز Reward Model نحو أنماط ضيقة لا تعمّم جيدًا.
- **فكّر جديًا في البدائل الأبسط (DPO، الفصل القادم) قبل الالتزام بـ RLHF الكامل** — التعقيد التشغيلي الهائل لإدارة أربعة نماذج متزامنة له تكلفة حقيقية يجب تبريرها.

## 6. ⚠️ أخطاء شائعة ومصائد

- **نسيان تجميد Reference Model تمامًا.** إذا تدرّب بطريق الخطأ، يفقد القيد الأساسي معناه — "الانحراف عن ماذا بالضبط؟"
- **تجاهل Reward Hacking كمخاطرة حقيقية لا نظرية.** أمثلة موثّقة: نماذج تعلّمت توليد استجابات طويلة جدًا بلا فائدة لأن Reward Model كان متحيّزًا (بدون قصد) نحو تفضيل الطول كمؤشر زائف على "الشمولية".
- **استخدام دفعات (Batch) صغيرة جدًا في PPO.** التعلّم المعزَّز حسّاس للغاية للتباين (Variance) في تقدير Advantage؛ دفعات صغيرة تُنتج تقديرات مضطربة تُبطئ أو تُعطّل التقارب.
- **عدم التحقق من دقة Reward Model على مجموعة اختبار محجوزة قبل الاستخدام في PPO.** إذا كانت دقة التفضيل أقل من ~65-70%، فإن استخدامه كبوصلة توجيه سيُنتج سياسة محسَّنة لمعيار غير موثوق.
- **الخلط بين β (معامل KL) كقيمة ثابتة واحدة مناسبة لكل السياقات.** القيمة المثلى تختلف جذريًا حسب حجم النموذج وطبيعة المهمة؛ استخدام Adaptive KL Controller أكثر أمانًا من قيمة ثابتة مُخمَّنة.
- **تقدير حجم الموارد المطلوبة بشكل متفائل جدًا.** تذكّر: أربعة نماذج (اثنان منها على الأقل بحجم النموذج الكامل: Policy وReference) يجب أن تكون محمَّلة في الذاكرة في آنٍ واحد أثناء RLHF — هذا تحدٍّ هندسي حقيقي حتى مع تقنيات التوفير من الفصل 34.

## 7. ⚖️ جدول مقارنة: مراحل تدريب نموذج محاذى كاملة

| المرحلة | الهدف | نوع البيانات المطلوبة | التعقيد الهندسي | عدد النماذج النشطة |
|---|---|---|---|---|
| **Pretraining** | تعلّم اللغة والمعرفة العامة | نصوص خام غير موسومة (تيرابايتات) | عالٍ جدًا (بنية تحتية ضخمة) | 1 |
| **SFT** | تعلّم اتباع التعليمات بأسلوب محدَّد | أزواج (تعليمة، استجابة مثالية) موسومة | متوسط | 1 |
| **Reward Modeling** | تعلّم تقييم جودة الاستجابات | مقارنات تفضيل بشرية (زوجية) | متوسط | 1 (يُستخدم لاحقًا كمجمَّد) |
| **RLHF (PPO)** | تحسين السياسة لتعظيم المكافأة ضمن قيود | Prompts فقط (بلا إجابات موسومة!) | عالٍ جدًا (4 نماذج متزامنة) | 4 |

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل بدأت من نموذج SFT عالي الجودة قبل أي خطوة RLHF؟
- [ ] هل تحقّقت من دقة تفضيل Reward Model على مجموعة اختبار محجوزة ($> 70\%$ على الأقل)؟
- [ ] هل بيانات التفضيل متنوعة وتغطي أنواع مهام وحالات حافة متعددة؟
- [ ] هل فعّلت Adaptive KL Controller بدل قيمة β ثابتة؟
- [ ] هل تُراقب KL Divergence وتوزيع المكافآت باستمرار أثناء التدريب، لا فقط في النهاية؟
- [ ] هل أجريت تقييمًا بشريًا دوريًا (Human Eval) موازيًا للمؤشرات الرقمية؟
- [ ] هل حسبت متطلبات الذاكرة الكاملة لأربعة نماذج قبل البدء (أو استخدمت PEFT لتقليلها)؟
- [ ] هل اختبرت النموذج النهائي على حالات تحاول استدراج Reward Hacking عمدًا؟
- [ ] هل قارنت نتائج RLHF مقابل بديل أبسط (DPO) لتبرير التعقيد الإضافي فعليًا؟

## 9. 🎯 أسئلة مقابلات

**س1: لماذا نستخدم Reference Model منفصل في RLHF، وما الذي يحدث إذا حذفناه؟**
> Reference Model (نسخة مجمَّدة من نموذج SFT قبل بدء RLHF) يُستخدَم لحساب عقوبة KL Divergence، التي تمنع السياسة من الانحراف المفرط بحثًا عن ثغرات في نموذج المكافأة (Reward Hacking). بدون هذا القيد، النموذج قد يكتشف بسرعة أنماطًا غريبة تخدع Reward Model لإعطاء درجات عالية دون أن تعكس فعليًا استجابات مفيدة أو متماسكة لغويًا — انهيار كامل لجودة النموذج رغم ارتفاع مؤشر "المكافأة" الرقمي.

**س2: اشرح الفرق بين دالة الخسارة العادية في Policy Gradient والدالة المُقتَصَّة في PPO.**
> في Policy Gradient الكلاسيكي، نُعظّم مباشرة $\mathbb{E}[\log\pi_{\theta}(a|s) \cdot A(s, a)]$، وهذا يسمح بخطوات تحديث كبيرة جدًا قد تُزعزع استقرار التدريب بشكل كارثي إذا كانت نسبة الاحتمال الجديد/القديم كبيرة جدًا. PPO تحلّ هذا بتقديم `clip(ratio, 1-ε, 1+ε)` الذي يحدّ من الفائدة القصوى الممكن اكتسابها من أي تحديث واحد، فعليًا يُطبّق "منطقة ثقة" (Trust Region) ضمنية دون التعقيد الحسابي الكامل لخوارزمية TRPO السابقة التي كانت تتطلب حساب Hessian.

**س3: ما هي ظاهرة Reward Hacking، وكيف تكتشفها عمليًا أثناء التدريب؟**
> هي ظاهرة يتعلّم فيها النموذج استغلال ثغرات أو تحيّزات غير مقصودة في نموذج المكافأة للحصول على درجات عالية دون تحسين فعلي في الجودة الحقيقية المرجوّة — مثل توليد استجابات طويلة جدًا بلا فائدة إذا كان Reward Model منحازًا (بغير قصد) نحو تفضيل الطول. تُكتشف عمليًا عبر: (1) مراقبة ارتفاع حاد في المكافأة الرقمية مصحوبًا بـ KL Divergence مرتفع جدًا في نفس الوقت، (2) تقييم بشري دوري يكشف تدهور الجودة الفعلية رغم ارتفاع المؤشر الرقمي، (3) فحص عيّنات من الاستجابات بحثًا عن أنماط غير طبيعية متكررة.

**س4: لماذا نحتاج نموذج Value/Critic منفصل في RLHF، وما دوره بالضبط مقارنة بـ Reward Model؟**
> Reward Model يُقيّم الاستجابة **الكاملة** في النهاية (مكافأة واحدة للتسلسل كله)، بينما Value Model يُقدّر، عند كل توكن أثناء التوليد، "المكافأة الإجمالية المتوقَّعة من هذه النقطة فصاعدًا" — وهذا ضروري لحساب Advantage عبر GAE الذي يحتاج تقديرات على مستوى كل خطوة زمنية لا فقط النتيجة النهائية. بدون Value Model، سيكون تقدير Advantage إما عالي التباين جدًا (الاعتماد على المكافأة الخام فقط) أو مستحيل الحساب بالشكل التدريجي المطلوب لـ PPO.

**س5: ما التحديات الهندسية (Infrastructure) الفريدة لـ RLHF مقارنة بـ SFT العادي؟**
> أولًا، يجب تحميل وتشغيل أربعة نماذج في آنٍ واحد (Policy، Reference، Reward، Value) بدل نموذج واحد، مما يُضاعف متطلبات الذاكرة بشكل كبير — غالبًا يُستخدَم PEFT/LoRA على Policy لتخفيف هذا العبء. ثانيًا، خطوة التوليد (Generation/Rollout) داخل حلقة التدريب نفسها بطيئة نسبيًا (Autoregressive) وتُشكّل عنق زجاجة حقيقي للسرعة الكلية، بعكس SFT حيث لا توجد خطوة توليد أثناء التدريب إطلاقًا. ثالثًا، عدم الاستقرار المتأصل في التعلّم المعزَّز (حساسية لمعدل التعلّم، احتمال الانهيار الكارثي) يتطلب مراقبة ومعايرة أدق بكثير من التدريب الخاضع للإشراف التقليدي.

## 10. 🧪 تمرين عملي

**Mini-project: بناء دورة RLHF مصغّرة كاملة**

1. ابنِ مجموعة بيانات تفضيل صغيرة يدويًا (30-50 زوجًا) لمهمة بسيطة: "التلخيص الموجز مقابل المطوّل" أو "الأسلوب المهذب مقابل الفظ"، ودرّب `RewardModel` من الكود أعلاه عليها، وتحقّق من دقة التفضيل على مجموعة اختبار محجوزة.

2. استخدم مكتبة `trl` لتشغيل حلقة PPO كاملة (10-20 خطوة) على نموذج صغير (مثل GPT-2 أو Qwen2.5-0.5B) باستخدام Reward Model المدرَّب في الخطوة 1، وراقب منحنيَي المكافأة المتوسطة وKL Divergence عبر الخطوات.

3. **تحدٍّ للمتقدمين:** صمّم Reward Model **معيبًا عمدًا** (مثلًا: يُعطي درجة أعلى فقط بناءً على طول النص بغض النظر عن المحتوى)، ثم شغّل PPO عليه وراقب كيف تتطور استجابات السياسة عبر التدريب — وثّق بالأمثلة الملموسة كيف تظهر ظاهرة Reward Hacking فعليًا أمام عينيك، ثم اقترح تعديلًا على تصميم Reward Model لمنع هذا الاستغلال.

## 11. 🔗 جسر إلى الفصل القادم

لقد رأيت الآن التعقيد الهندسي الهائل لـ RLHF: أربعة نماذج، خوارزمية تعلّم معزَّز حسّاسة، موارد حوسبة ضخمة، واستقرار تدريب هشّ يتطلب مراقبة دقيقة مستمرة. وهذا يطرح سؤالًا مشروعًا جدًا طرحه باحثون كُثر في 2023: **هل نحتاج فعليًا كل هذا التعقيد؟**

ماذا لو استطعنا تحقيق نفس الهدف — محاذاة النموذج مع التفضيلات البشرية — **دون تدريب نموذج مكافأة منفصل، ودون خوارزمية تعلّم معزَّز معقّدة، ودون أربعة نماذج متزامنة على الإطلاق**؟ ماذا لو كان بإمكاننا اشتقاق دالة خسارة واحدة بسيطة، تُشبه Supervised Fine-tuning العادي تقريبًا، لكنها تُحقق رياضيًا **نفس الهدف المثالي النظري** الذي تسعى إليه RLHF؟

هذا بالضبط ما قدّمته ورقة بحثية أحدثت ضجة كبيرة في نهاية 2023، بعنوان يلخّص جرأتها: *"Your Language Model is Secretly a Reward Model"*. في الفصل القادم، سنكتشف **DPO — التحسين المباشر للتفضيلات**، ونشتق سويًا كيف تحوّلت معادلة RLHF المعقّدة التي قضينا هذا الفصل كاملًا في فهمها، إلى دالة خسارة واحدة أنيقة يمكن تطبيقها بنفس بساطة SFT.

## 12. 📚 مراجع للتعمّق

- Christiano, P., et al. (2017). *"Deep Reinforcement Learning from Human Preferences."* NeurIPS — الورقة التأسيسية لفكرة RLHF.
- Ouyang, L., et al. (2022). *"Training Language Models to Follow Instructions with Human Feedback."* (ورقة InstructGPT من OpenAI) — التطبيق الذي أسّس لـ ChatGPT.
- Schulman, J., et al. (2017). *"Proximal Policy Optimization Algorithms."* — الورقة التأسيسية لـ PPO.
- Schulman, J., et al. (2016). *"High-Dimensional Continuous Control Using Generalized Advantage Estimation."* — أساس GAE.
- Bradley, R. A., & Terry, M. E. (1952). *"Rank Analysis of Incomplete Block Designs."* — الأساس الإحصائي الكلاسيكي لنموذج Bradley-Terry.
- مكتبة `trl` من Hugging Face: github.com/huggingface/trl — التطبيق المرجعي الأكثر استخدامًا لـ RLHF وPPO وDPO.

---

🎬 **في الفصل القادم، سنكتشف كيف أن النموذج الذي تدرّبه فعليًا كان دائمًا — دون أن تعلم — نموذج مكافأة مُقنَّع.**

=============================================================================================================

---

- **تجربة Python:** [`chapter_35.py`](../../../book_code/examples/chapters/chapter_35.py)
- **دفتر تفاعلي:** [`chapter_35.ipynb`](../../../book_code/notebooks/chapters/chapter_35.ipynb)
