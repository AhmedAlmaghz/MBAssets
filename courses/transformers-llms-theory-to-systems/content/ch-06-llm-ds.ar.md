## الفصل 6: تضمينات الجُمل — RNN وLSTM وGRU: كيف تتذكر الشبكة ما نسيته؟

## افتتاحية: حكاية القارئ الذي نسي بداية الجملة

تخيل أنك تقرأ رواية بوليسية. في الصفحة الأولى، يظهر شخص اسمه “سامي”، ويُوصف بأنه “رجل هادئ، يعمل في مكتبة، ويكره العنف”. في الصفحة الثلاثمئة، يُقتل شخص في ظروف غامضة، ويظهر سامي في المشهد. أنت فورًا تشك فيه. لماذا؟ لأنك **تتذكر** ما قرأته منذ ثلاثمئة صفحة، وتربطه بالحاضر.

الآن تخيل أنك تقرأ نفس الرواية، لكن ذاكرتك **تُمسح كل عشر صفحات**. في الصفحة الثلاثمئة، سترى سامي كشخص غريب، ولن تشك فيه. ستفقد الخيط. ستفقد المعنى.

هذه بالضبط مشكلة **الشبكات العصبية التغذوية (Feedforward Networks)** التي استخدمناها في الفصول السابقة. كل مدخل يُعالج **بمعزل** عن الآخر. لا ذاكرة. لا سياق. لا ترابط. إذا أردنا أن نفهم جملة، أو نصًا، أو محادثة، فنحن بحاجة إلى شيء **يتذكر**.

هذا الفصل هو رحلة إلى **الذاكرة في الشبكات العصبية**. سنبدأ من RNN البسيطة، التي وعدت بالذاكرة لكنها نسيت بسرعة، ثم ننتقل إلى LSTM التي حلت المشكلة ببوابات ذكية، ثم GRU التي بسّطت الحل. وفي النهاية، سنكتشف لماذا **كل هذه المحاولات لم تكن كافية**، ولماذا كان لا بد من اختراع المحوّلات.

## 6.1 لماذا لا تكفي الشبكات التغذوية؟

### المشكلة الأولى: الطول المتغير

في التصنيف التقليدي، كل مدخل له **حجم ثابت** (مثل صورة 224×224). لكن الجمل تختلف في الطول. جملة من 3 كلمات وجملة من 50 كلمة. كيف نمررها إلى شبكة تتوقع حجمًا ثابتًا؟

الحل الساذج: الحشو (Padding) إلى طول أقصى. لكن هذا يهدر الحساب، وقد يربك النموذج (كلمات الحشو ليست كلمات حقيقية).

### المشكلة الثانية: الترتيب مهم

جملة “الكلب عض الرجل” و“الرجل عض الكلب” لهما نفس الكلمات، لكن معنى مختلف تمامًا. إذا مررنا الكلمات إلى شبكة تغذوية (حتى مع متوسط التضمينات)، فسنحصل على نفس الناتج تقريبًا. **الترتيب يضيع**.

### المشكلة الثالثة: لا سياق تراكمي

عندما نقرأ “أعطى الكتابَ للفتاة التي قابلها في المكتبة”، نفهم أن “ها” تعود إلى “الفتاة”، وأن “ها” الثانية (في “قابلها”) تعود إلى “الفتاة” أيضًا، وأن “هو” في “قابلها” يعود إلى الشخص الذي أعطى. هذا الفهم **تراكمي**: كل كلمة تعتمد على ما قبلها.

الشبكات التغذوية لا تستطيع ذلك. تحتاج إلى **حالة (state)** تنتقل من خطوة إلى خطوة. وهذا ما تقدمه **الشبكات العصبية المتكررة (Recurrent Neural Networks)**.

## 6.2 RNN: الفكرة البسيطة التي فتحت الباب

### الفكرة في سطر واحد

بدلًا من معالجة الجملة كوحدة، عالجها **كلمة كلمة**، واحتفظ بـ **حالة مخفية (hidden state)** تتحدث مع كل كلمة جديدة، وتُمرر إلى الخطوة التالية.

### المعادلة

في كل خطوة t:

$h_{t} = \tanh(W_{hh} h_{t-1} + W_{xh} x_{t} + b_{h}) y_{t} = W_{hy} h_{t} + b_{y}$

حيث:

$- x_{t}$: مدخل الخطوة t (تضمين الكلمة).
$- h_{t-1}$: الحالة المخفية من الخطوة السابقة (ذاكرة).
$- h_{t}$: الحالة المخفية الجديدة.
$- y_{t}$: المخرج (اختياري، حسب المهمة).

### تشبيه: قراءة رواية

تخيل أنك تقرأ رواية. في كل صفحة، تتذكر ما حدث سابقًا $(h_{t-1})$، وتدمجه مع ما تقرأه الآن $(x_{t})$، لتكوّن فهمًا محدثًا $(h_{t})$. هذا الفهم المحدث هو ما تحمله إلى الصفحة التالية.

### RNN من الصفر

````python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_xh = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_hh = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_hy = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, h0=None):
        # x: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.size()
        if h0 is None:
            h0 = torch.zeros(batch_size, self.hidden_dim, device=x.device)

        h = h0
        outputs = []
        for t in range(seq_len):
            h = torch.tanh(self.W_xh(x[:, t, :]) + self.W_hh(h))
            outputs.append(h)

        outputs = torch.stack(outputs, dim=1)  # (batch, seq_len, hidden)
        logits = self.W_hy(outputs)             # (batch, seq_len, output_dim)
        return logits, h
````

> **ملاحظة**: في PyTorch، هناك `nn.RNN` جاهزة تستخدم `cuDNN` على GPU، وهي أسرع بكثير من الحلقة اليدوية. لكن كتابة الحلقة مرة واحدة تساعدك على فهم ما يحدث تحت الغطاء. استخدم `nn.RNN` في الإنتاج.

### تدريب RNN: Backpropagation Through Time (BPTT)

كيف ندرّب RNN؟ نمرر التسلسل كاملًا، نحسب الخسارة، ثم ننتشر عكسيًا **عبر الزمن**. هذا يسمى **BPTT**. المشكلة: كل خطوة زمنية تضيف طبقة إلى الرسم البياني الحسابي، فالتسلسلات الطويلة تستهلك ذاكرة هائلة.

الحل: **Truncated BPTT**. نقسم التسلسل إلى أجزاء (مثلًا 35 خطوة)، ونحسب التدرج على كل جزء، مع الاحتفاظ بالحالة المخفية بين الأجزاء (لكن دون تدرج عبرها).

````python
def train_rnn(model, data, epochs=10, seq_len=35, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        h = None
        total_loss = 0
        for batch in data:
            optimizer.zero_grad()
            logits, h = model(batch["input"], h0=h.detach() if h is not None else None)
            loss = criterion(logits.view(-1, logits.size(-1)), batch["target"].view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss / len(data):.4f}")
````

> **تحذير**: `h.detach()` ضرورية. بدونها، ستحتفظ بالرسم البياني الحسابي عبر كل الدفعات، وستنفد الذاكرة. هذا خطأ شائع جدًا.

## 6.3 مشكلة الاعتماد طويل المدى: عندما تنسى RNN

### المشكلة

RNN البسيطة **تنسى** المعلومات القديمة. إذا كانت الجملة “القطة التي كانت تجلس على السجادة الحمراء في غرفة المعيشة **كانت** متعبة”، فإن RNN قد تنسى “القطة” بحلول الوقت الذي تصل فيه إلى “كانت”. والسبب: التدرج يتلاشى.

### لماذا يتلاشى التدرج؟

تذكر من الفصل الأول: الانتشار العكسي يستخدم قاعدة السلسلة. في RNN، التدرج عبر T خطوة يتضمن حاصل ضرب T مشتقة. إذا كانت المشتقات أقل من 1، فحاصل الضرب يتلاشى أسيًا. إذا كانت أكبر من 1، ينفجر.

رياضيًا: $\partial L/\partial h_{0} = (\partial L)/(\partial h_{T}) \Pi_{t=1}^{\mathsf{T}} (\partial h_{t})/(\partial h_{t-1})$

إذا كان |$(\partial h_{t})/(\partial h_{t-1})$| < 1، فبعد 50 خطوة، يصبح التدرج ~ $10^{-10}$، أي صفر تقريبًا. النموذج لا يتعلم من البداية.

### مشكلة الانفجار

إذا كانت المشتقات أكبر من 1، ينفجر التدرج، وتصبح الأوزان `NaN`. الحل البسيط: `clip_grad_norm_` (كما فعلنا). الحل الجذري: LSTM.

> **نصيحة**: `clip_grad_norm_` ضرورية في كل تدريب RNN/LSTM/GRU. لا تتجاهلها. القيمة الشائعة 1.0 أو 5.0.

### تجربة فكرية

تخيل أنك تحاول تعلم قاعدة: “الفاعل في بداية الجملة يحدد جنس الفعل في نهايتها”. إذا كانت الجملة من 5 كلمات، فقد تنجح RNN. إذا كانت من 50 كلمة، تفشل. هذا بالضبط ما أظهرته الأبحاث: RNN تتعلم الاعتماديات القصيرة (حتى 10–20 خطوة)، لكنها تفشل في الطويلة.

## 6.4 LSTM: البوابات التي أنقذت الذاكرة

### الفكرة الثورية

في 1997، اقترح هوخريتر وشميدهوبر (Hochreiter & Schmidhuber) **Long Short-Term Memory (LSTM)**. الفكرة: بدلًا من حالة مخفية واحدة، احتفظ بـ **حالة خلوية (cell state)** تعمل كـ “طريق سريع للمعلومات”، مع **بوابات** تتحكم في ما يدخل ويخرج ويُنسى.

### البوابات الثلاث

1. **بوابة النسيان (Forget Gate)**: ماذا نتجاهل من الحالة السابقة؟

$f_{t} = \sigma(W_{f} [h_{t-1}, x_{t}] + b_{f})$

1. **بوابة الإدخال (Input Gate)**: ماذا نضيف من المعلومات الجديدة؟

$i_{t} = \sigma(W_{i} [h_{t-1}, x_{t}] + b_{i}) \tilde{C}_{t} = \tanh(W_{C} [h_{t-1}, x_{t}] + b_{C})$

1. **بوابة الإخراج (Output Gate)**: ماذا نكشف من الحالة الخلوية؟

$o_{t} = \sigma(W_{o} [h_{t-1}, x_{t}] + b_{o})$

### تحديث الحالة

$C_{t} = f_{t} ⊙ C_{t-1} + i_{t} ⊙ \tilde{C}_{t} h_{t} = o_{t} ⊙ \tanh(C_{t})$

حيث ⊙ هو الضرب العنصري (element-wise).

### لماذا تحل LSTM مشكلة التلاشي؟

لأن الحالة الخلوية $C_{t}$ تُحدّث عبر **جمع**، وليس ضربًا متسلسلًا. إذا كانت $f_{t} \approx 1$، فالمعلومات القديمة تمر دون تغيير. التدرج لا يتلاشى بنفس السرعة. هذا “الطريق السريع” هو ما يجعل LSTM قادرة على تعلم اعتماديات تصل إلى مئات الخطوات.

> **تشبيه**: تخيل أن RNN البسيطة مثل شخص يهمس برسالة من شخص لآخر في صف طويل. بعد 50 شخصًا، الرسالة أصبحت مشوهة. LSTM مثل شخص يكتب الرسالة على ورقة ويمررها. الورقة تصل كما هي، لأنها لا تعتمد على الذاكرة البشرية.

### LSTM من الصفر

````python
class LSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # نجمع كل الأوزان في مصفوفة واحدة للكفاءة
        self.W = nn.Linear(input_dim + hidden_dim, 4 * hidden_dim)

    def forward(self, x, state):
        h_prev, c_prev = state
        combined = torch.cat([x, h_prev], dim=-1)
        gates = self.W(combined)
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, (h, c)

class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            LSTMCell(input_dim if l == 0 else hidden_dim, hidden_dim)
            for l in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None):
        # x: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.size()
        if state is None:
            h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            c = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            state = [(h, c) for _ in range(self.num_layers)]

        outputs = []
        for t in range(seq_len):
            inp = x[:, t, :]
            new_state = []
            for l, cell in enumerate(self.cells):
                h, c = cell(inp, state[l])
                inp = self.dropout(h) if l < self.num_layers - 1 else h
                new_state.append((h, c))
            state = new_state
            outputs.append(inp)

        outputs = torch.stack(outputs, dim=1)
        return outputs, state
````

> **نصيحة**: في الإنتاج، استخدم `nn.LSTM`، التي تستخدم `cuDNN` وتدعم `pack_padded_sequence` للتعامل مع التسلسلات متغيرة الطول بكفاءة. الحلقة اليدوية تعليمية فقط.

### استخدام nn.LSTM مع الحشو

````python
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# lengths: (batch,) طول كل تسلسل قبل الحشو
packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
output_packed, (h_n, c_n) = lstm(packed)
output, _ = pad_packed_sequence(output_packed, batch_first=True)
````

> **تحذير**: `enforce_sorted=False` مهمة إذا كانت التسلسلات غير مرتبة. بدونها، `pack_padded_sequence` ستعطي نتائج خاطئة بصمت. هذا خطأ شائع يقع فيه الكثيرون.

## 6.5 GRU: تبسيط LSTM دون خسارة كبيرة

### الفكرة

في 2014، اقترح شو (Cho) وآخرون **Gated Recurrent Unit (GRU)**. الفكرة: LSTM رائعة، لكنها معقدة (4 مجموعات أوزان). هل يمكن تبسيطها؟

GRU تدمج بوابة النسيان والإدخال في **بوابة تحديث (update gate)** واحدة، وتضيف **بوابة إعادة تعيين (reset gate)**:

zₜ = σ(W_(z) [hₜ₋₁, xₜ]) rₜ = σ(Wᵣ [hₜ₋₁, xₜ]) h̃ₜ = tanh(Wₕ [rₜ ⊙ hₜ₋₁, xₜ]) hₜ = (1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ

### مقارنة: LSTM أم GRU؟

|  | LSTM | GRU |
| --- | --- | --- |
| البوابات | 3 (نسيان، إدخال، إخراج) | 2 (تحديث، إعادة تعيين) |
| الحالة | $h_{t}$ و$C_{t}$ | $h_{t}$ فقط |
| عدد المعاملات | أكثر | أقل (~25%) |
| السرعة | أبطأ قليلًا | أسرع |
| الأداء | ممتاز في التسلسلات الطويلة جدًا | ممتاز في معظم المهام، وأحيانًا أفضل |
| متى تختاره | مهام معقدة، تسلسلات طويلة | مهام عامة، بيانات محدودة |

> **حقيقة**: في كثير من المهام، GRU تتفوق على LSTM رغم بساطتها. لا يوجد “أفضل” مطلق. جرّب الاثنين.

### GRU من الصفر (مختصر)

````python
class GRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=-1)
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        combined_r = torch.cat([x, r * h], dim=-1)
        h_tilde = torch.tanh(self.W_h(combined_r))
        h_new = (1 - z) * h + z * h_tilde
        return h_new
````

## 6.6 RNN ثنائية الاتجاه (Bidirectional)

### الفكرة

في جملة “أعطى الكتابَ للفتاة التي قابلها”، الكلمة “ها” تعتمد على “الفتاة” التي **قبلها**. لكن في “قابلها في المكتبة”، “ها” تعتمد على “الفتاة” التي **قبلها بعدة كلمات**، وقد تحتاج إلى معلومات من **بعدها** أيضًا.

RNN أحادية الاتجاه ترى الماضي فقط. **BiRNN** تشغل RNN في اتجاهين: من البداية إلى النهاية، ومن النهاية إلى البداية، ثم تدمج الحالتين.

````python
class BiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        out, _ = self.lstm(x)  # (batch, seq, hidden*2)
        return self.fc(out)
````

### متى تستخدم BiRNN؟

- **تصنيف النصوص**: نعم، لأن لديك الجملة كاملة.
- **NER**: نعم.
- **الترجمة**: لا (أو بحذر)، لأن التوليد يحدث من اليسار إلى اليمين، ولا يمكنك رؤية المستقبل أثناء التوليد.
- **توليد النصوص**: لا، لنفس السبب.

> **تحذير**: لا تستخدم BiRNN في مهام التوليد المتسلسل (مثل GPT). سترى المستقبل، وهذا “تسريب” (leakage) في التدريب، وسلوك غير صحيح في الاستدلال.

## 6.7 Encoder-Decoder: الجد الذي مهد للمحوّلات

### الفكرة

لحل مشكلة الترجمة (مدخل ومخرج بتسلسلين مختلفين)، اقترح سوتسكفر (Sutskever) وآخرون في 2014 معمارية **Encoder-Decoder**:

1. **Encoder**: يقرأ الجملة المصدر كاملة، وينتج **متجه سياق (context vector)** يمثل المعنى.
2. **Decoder**: يأخذ متجه السياق، ويولّد الجملة الهدف كلمة كلمة.

````text
"القطة تجلس" → [Encoder LSTM] → [c] → [Decoder LSTM] → "The cat is sitting"
````

### المشكلة: عنق الزجاجة

كل المعلومات يجب أن تُضغط في **متجه واحد** (c). الجمل الطويلة تفقد معلومات. هذا “عنق الزجاجة” أدى إلى **آلية الانتباه** (Bahdanau et al., 2014)، حيث يرى Decoder **كل** حالات Encoder، وليس فقط الأخيرة.

وهذه الآلية هي الجد المباشر لـ **Self-Attention** في المحوّلات. سنراها بالتفصيل في الفصل القادم.

> **درس تاريخي**: المحوّلات لم تأتِ من العدم. جاءت من رحم مشاكل RNN. فهم RNN يجعل فهم المحوّلات أعمق بكثير.

### كود مبسّط لـ Encoder-Decoder

````python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        emb = self.embed(x)
        outputs, (h, c) = self.lstm(emb)
        return outputs, (h, c)

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, state):
        emb = self.embed(x)
        outputs, state = self.lstm(emb, state)
        logits = self.fc(outputs)
        return logits, state
````

## 6.8 التضمينات التسلسلية للجمل: كيف نحصل على متجه واحد؟

بعد تدريب RNN/LSTM، كيف نحصل على **متجه واحد** يمثل الجملة؟

### الطرق الشائعة

1. **آخر حالة مخفية (h_(T))**: بسيط، لكنه يفقد المعلومات المبكرة.
2. **متوسط الحالات المخفية**: يحافظ على المعلومات، لكنه يوزع الوزن بالتساوي.
3. **Max Pooling**: يأخذ أقصى قيمة في كل بُعد. يفيد في التقاط الميزات البارزة.
4. **Attention Pooling**: يتعلم أوزانًا لكل خطوة. الأفضل، لكنه أكثر تعقيدًا.
5. **حالة LSTM الخلوية**: في بعض المهام، C_(T) أفضل من h_(T).

> **نصيحة**: لا تفترض أن h_(T) هو الأفضل. جرّب المتوسط وMax Pooling. في مهام التصنيف، المتوسط غالبًا يتفوق. في مهام التسلسل، قد تحتاج إلى الحالات كلها.

### كود: Average Pooling مع الحشو

````python
def mean_pooling(hidden_states, attention_mask):
    """
    hidden_states: (batch, seq, hidden)
    attention_mask: (batch, seq) - 1 للكلمات الحقيقية، 0 للحشو
    """
    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts
````

> **تحذير**: بدون `attention_mask`، الحشو سيؤثر على المتوسط. هذا خطأ شائع جدًا ويؤدي إلى تمثيلات مشوهة.

## 6.9 تقييم نماذج التسلسل

### المقاييس

- **تصنيف الجملة**: Accuracy، F1.
- **NER**: F1 على مستوى الكيان (entity-level)، وليس الرمز (token-level).
- **الترجمة**: BLEU، ROUGE، METEOR، COMET.
- **توليد النص**: Perplexity، BLEU، وتقييم بشري.

> **تحذير**: BLEU لها حدود معروفة (لا تلتقط المعنى، تعتمد على n-grams). لا تعتمد عليها وحدها في الترجمة. استخدم COMET أو BERTScore أو تقييمًا بشريًا.

### كود: تقييم NER بـ seqeval

````python
from seqeval.metrics import classification_report, f1_score

y_true = [["B-PER", "I-PER", "O", "B-LOC"]]
y_pred = [["B-PER", "I-PER", "O", "B-LOC"]]
print(classification_report(y_true, y_pred))
````

## 6.10 الأخطاء الشائعة: القائمة السوداء

### 1. نسيان `h.detach()` في Truncated BPTT

**العرض**: نفاد الذاكرة بعد عدة دفعات.

**الحل**: `h.detach()` عند تمرير الحالة بين الدفعات.

### 2. عدم استخدام `pack_padded_sequence`

**العرض**: الحشو يؤثر على الحالة النهائية، والنتائج غير دقيقة.

**الحل**: استخدم `pack_padded_sequence` مع `enforce_sorted=False`.

### 3. تجاهل `clip_grad_norm_`

**العرض**: انفجار التدرج و`NaN`.

**الحل**: `clip_grad_norm_(model.parameters(), 1.0)` في كل خطوة.

### 4. استخدام RNN البسيطة للتسلسلات الطويلة

**العرض**: النموذج يفشل في تعلم الاعتماديات البعيدة.

**الحل**: استخدم LSTM/GRU، أو الأفضل: المحوّلات.

### 5. BiRNN في مهام التوليد

**العرض**: النموذج “يرى المستقبل”، والتدريب يبدو ممتازًا، لكن الاستدلال يفشل.

**الحل**: استخدم RNN أحادية الاتجاه للتوليد.

### 6. نسيان `attention_mask` في Pooling

**العرض**: الحشو يشوه التمثيل النهائي.

**الحل**: اضرب في `attention_mask` قبل التجميع.

### 7. تهيئة الحالة المخفية بشكل خاطئ

**العرض**: سلوك غير مستقر في البداية.

**الحل**: استخدم أصفارًا (افتراضي)، أو حالة قابلة للتعلم (أفضل في بعض الحالات).

### 8. عدم ترتيب التسلسلات حسب الطول

**العرض**: `pack_padded_sequence` يعطي نتائج خاطئة أو أخطاء.

**الحل**: رتب حسب الطول تنازليًا، أو استخدم `enforce_sorted=False`.

### 9. استخدام Dropout في RNN دون `DropoutWrapper`

**العرض**: Dropout على المدخلات فقط، وليس على الحالة المتكررة.

**الحل**: استخدم `nn.LSTM(..., dropout=0.3)` (يطبق على الطبقات، وليس الحالة)، أو `DropoutWrapper` المخصص (variational dropout) لتطبيق نفس القناع على كل الخطوات.

### 10. تجاهل مشكلة “النسيان” في RNN

**العرض**: النموذج يعمل جيدًا في التدريب، لكنه يفشل في الجمل الطويلة.

**الحل**: لا تستخدم RNN البسيطة في المهام التي تحتاج إلى ذاكرة طويلة. استخدم LSTM/GRU، أو انتقل إلى المحوّلات.

## 6.11 أفضل الممارسات: قائمة المهندس المحترف

1. **استخدم `nn.LSTM`/`nn.GRU`** في الإنتاج، وليس الحلقة اليدوية.
2. **`clip_grad_norm_` دائمًا**. لا استثناء.
3. **`pack_padded_sequence`** مع `enforce_sorted=False` للتعامل مع الحشو.
4. **`h.detach()`** في Truncated BPTT.
5. **اختر LSTM أو GRU** بناءً على التجربة، وليس الافتراض. GRU أسرع وأحيانًا أفضل.
6. **BiRNN للتصنيف**، **UniRNN للتوليد**. لا تخلط.
7. **متوسط الحالات مع `attention_mask`** أفضل من h_(T) في معظم مهام التصنيف.
8. **راقب `grad_norm`**. الانفجار المفاجئ إشارة إلى مشكلة.
9. **لا تستخدم RNN للتسلسلات الطويلة جدًا** (> 500 خطوة). المحوّلات أفضل.
10. **وثّق اختياراتك**: LSTM أم GRU؟ لماذا؟ ما الإعدادات؟ “لماذا هذا النموذج أفضل؟” سؤال ستحتاج الإجابة عليه.

## 6.12 تمرين شامل: مختبر التسلسلات

### السيناريو

لديك مجموعة بيانات لتصنيف مشاعر الجمل العربية (إيجابي/سلبي). تريد بناء نموذج تسلسلي، ومقارنة معماريات مختلفة.

### المطلوب

1. **جهّز البيانات**: ترميز، حشو، `attention_mask`.
2. **ابنِ نموذجًا بـ RNN بسيطة**: بُعد 128، طبقة واحدة. درّب 10 حقب.
3. **ابنِ نموذجًا بـ LSTM**: نفس الإعدادات. قارن.
4. **ابنِ نموذجًا بـ GRU**: نفس الإعدادات. قارن.
5. **ابنِ نموذجًا بـ BiLSTM**: قارن.
6. **جرّب Pooling مختلفًا**: آخر حالة، متوسط، Max. أيها أفضل؟
7. **اختبر على جمل طويلة** (أكثر من 50 كلمة). أي نموذج يحافظ على الأداء؟
8. **اكتب تقريرًا**: ما الأسرع؟ الأفضل دقة؟ الأكثر استقرارًا؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

أضف **آلية انتباه بسيطة** (Bahdanau) فوق LSTM. قارن أداءها مع LSTM بدون انتباه. هل تحسنت النتائج على الجمل الطويلة؟ (تلميح: هذا تمهيد لفصل المحوّلات.)

### تمرين بحثي

اقرأ ورقة **“An Empirical Exploration of Recurrent Network Architectures”** (Jozefowicz et al., 2015). جرّب 3 معماريات مختلفة (مثلًا: LSTM مع/بدون peephole connections، GRU مع تعديلات). قارن على مهمة صغيرة. ماذا تلاحظ؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **RNN قدمت الذاكرة**، لكنها نسيت بسرعة بسبب تلاشي التدرج.
2. **LSTM حلت المشكلة بالبوابات**، وفتحت الباب للتسلسلات الطويلة.
3. **GRU بسّطت LSTM**، وأحيانًا تتفوق عليها. لا تفترض، جرّب.
4. **BiRNN للتصنيف**، **UniRNN للتوليد**. لا تخلط.
5. **Encoder-Decoder** مهدت للمحوّلات. عنق الزجاجة أدى إلى الانتباه.
6. **`pack_padded_sequence`** ضرورية للحشو. بدونها، النتائج مشوهة.
7. **`clip_grad_norm_`** ضرورية. الانفجار قاتل.
8. **Pooling** ليس تفصيلًا. جرّب آخر حالة، متوسط، Max.
9. **الأخطاء الشائعة قاتلة**: نسيان `detach`، BiRNN في التوليد، تجاهل الحشو. احفظ القائمة.
10. **RNN ليست النهاية**. المحوّلات جاءت لحل مشاكلها. لكن فهم RNN يجعل فهم المحوّلات أعمق.

## افتتاحية الفصل القادم: “الدافع وراء آلية الانتباه الذاتي”

في الفصل التالي، سنغادر عالم التكرار، وندخل عالم **الانتباه**. كيف يمكن لشبكة أن تنظر إلى كل الكلمات في وقت واحد، دون حلقة؟ ما هي المعادلة التي غيّرت كل شيء؟ ولماذا كانت “Attention is All You Need” نقطة تحول في تاريخ الذكاء الاصطناعي؟

سنتعلم كيف يعمل **Scaled Dot-Product Attention** من الصفر، وكيف نبني **Multi-Head Attention**، وكيف نتجنب الأخطاء الشائعة (مثل نسيان القناع السببي). وسنجيب على سؤال بسيط: **إذا كانت RNN تتذكر، فماذا يفعل الانتباه؟** الإجابة ستغير فهمك للنماذج اللغوية.

> **سؤال يفتح الشهية**: هل تعلم أن ورقة “Attention is All You Need” (2017) لم تكن الأولى التي استخدمت الانتباه؟ سبقتها Bahdanau (2014) وLuong (2015). فما الجديد فيها؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![LSTM: بوابة إدارة الذاكرة](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f08_lstm.png)
*شكل 6.1: LSTM: بوابة إدارة الذاكرة*

# الجزء الثالث: المحوّلات — القلب النابض للنماذج اللغوية
