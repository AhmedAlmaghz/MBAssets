# <span class="chapter-number">66 / 69</span> الفصل 66: السياق الطويل جدًا (Very Long Context) {#chapter-66 .chapter-title}

![خريطة الفصل 66: الفصل 66: السياق الطويل جدًا (Very Long Context)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-66.svg){.mind-map}

![مخطط مفاهيم الفصل 66: الفصل 66: السياق الطويل جدًا (Very Long Context)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-66.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟ 🎯

تخيّل أنك محامٍ تعمل على قضية معقدة، ولديك 50 ملفًا قانونيًا، كل ملف يحتوي على مئات الصفحات من العقود والمراسلات والسوابق القضائية. تحتاج أن تسأل: "هل هناك أي تناقض بين البند 14 في عقد 2019 والبند 7 في ملحق 2023؟" — سؤال يتطلب من القارئ (أو النموذج) أن "يتذكر" تفصيلة دقيقة مدفونة في صفحة 340 من أصل 2000 صفحة، ثم يربطها بتفصيلة أخرى في صفحة 15.

قبل عام 2024، كان الجواب التقني الوحيد هو: "قسّم المستندات، استخدم RAG، ونفّذ استرجاعًا دلاليًا". هذا الحل يعمل، لكنه يفشل بصمت في حالة محددة وخطيرة: عندما يكون السؤال يتطلب **التفكير عبر كامل الوثيقة** وليس استرجاع مقطع واحد منها — مثل "لخّص كل التغييرات التي طرأت على سياسة الإرجاع عبر خمس سنوات من التقارير السنوية" أو "ابحث عن كل شخصية ثانوية ذُكرت مرة واحدة فقط في هذه الرواية التي يبلغ طولها 800 صفحة".

في مايو 2024، أعلنت Google عن Gemini 1.5 Pro بنافذة سياق تصل إلى **مليون توكن** (ثم 2 مليون لاحقًا)، أي ما يعادل حوالي 1500 صفحة من النص، أو ساعة من الفيديو، أو 11 ساعة من الصوت — **دفعة واحدة، بدون تقسيم، بدون RAG**. هذا لم يكن مجرد تحسين تدريجي؛ كان قفزة معمارية وهندسية غيّرت السؤال من "كيف أسترجع الجزء الصحيح؟" إلى "ماذا لو استطاع النموذج ببساطة أن يرى كل شيء؟"

لكن هذا يطرح أسئلة عميقة: كيف يمكن لآلية Self-Attention، التي تتطلب تكلفة حسابية $O(n^{2})$ مع طول التسلسل n، أن تتعامل مع مليون توكن دون أن تنهار الذاكرة والحوسبة؟ وهل "القدرة على القراءة" تعني "القدرة على الفهم والاستدلال"؟ وكيف نختبر ذلك بصدق بدلًا من الانخداع بأرقام تسويقية؟

هذا الفصل سيأخذك من المشكلة الرياضية الأساسية (تضخّم $O(n^{2})$)، عبر الحل الهندسي الثوري (Ring Attention)، وصولًا إلى منهجية التقييم الذهبية (Needle-in-a-Haystack) التي تكشف الفرق بين "نافذة سياق كبيرة" و"فهم سياق كبير حقًا".

---


---

## 3. الشرح المتدرّج

### 3.1 لماذا هذا صعب أصلاً؟

#### 🟢 الحدس

تذكّر من الفصل 11 أن آلية Self-Attention تحسب علاقة بين **كل زوج** من التوكنز في التسلسل. إذا كان لديك جملة من 10 كلمات، فهذا يعني 100 علاقة محتملة (10×10). لا بأس. لكن ماذا لو كان لديك مليون توكن؟ ستحتاج لحساب **ترليون علاقة** $(10^{12})$ لكل طبقة، ولكل رأس انتباه (attention head). هذا ليس "أبطأ قليلاً" — إنه جدار حسابي وذاكري حقيقي.

تخيّل أنك تحاول تنظيم اجتماع حيث كل شخص يجب أن يتحدث مع كل شخص آخر على حدة قبل اتخاذ القرار. مع 10 أشخاص، هذا مُدار. مع مليون شخص، الأمر مستحيل فعليًا بنفس الطريقة — تحتاج إستراتيجية مختلفة تمامًا في التنظيم.

#### 🟡 الآلية والرياضيات

تكلفة Self-Attention القياسية لتسلسل بطول n وبُعد تضمين d:

- **الزمن**: $O(n^{2} \cdot d)$ — بسبب مصفوفة `QKᵀ` بحجم n×n
- **الذاكرة**: $O(n^{2})$ لتخزين مصفوفة الانتباه (قبل softmax وبعده)، بالإضافة إلى O(n·d) لـ KV Cache أثناء الاستدلال

لنحسب رقمًا ملموسًا. لنموذج ببُعد d=4096 و n=1,000,000 توكن:

```python
# حساب تقريبي لحجم مصفوفة الانتباه لطبقة واحدة، رأس واحد
n = 1_000_000
bytes_per_element = 2  # FP16

attention_matrix_elements = n * n
attention_matrix_bytes = attention_matrix_elements * bytes_per_element
attention_matrix_gb = attention_matrix_bytes / (1024**3)

print(f"عدد عناصر مصفوفة الانتباه: {attention_matrix_elements:,}")
print(f"الحجم بالذاكرة لطبقة واحدة رأس واحد: {attention_matrix_gb:,.2f} GB")
```

**الناتج**: مصفوفة انتباه واحدة فقط (لرأس واحد، طبقة واحدة) تحتاج إلى **~1,863 جيجابايت** من الذاكرة. ونماذج حقيقية لديها عشرات الطبقات ومئات رؤوس الانتباه! من الواضح أن حساب مصفوفة الانتباه الكاملة أمر مستحيل فيزيائيًا على أي جهاز حالي.

هذا بالضبط ما حلّته تقنية **FlashAttention** (التي درسناها سابقًا) جزئيًا — عبر عدم تخزين المصفوفة الكاملة أبدًا، بل حسابها على شكل كتل (tiles) صغيرة والاحتفاظ فقط بالمجاميع الجزئية. لكن FlashAttention يحل مشكلة **جهاز واحد**. ماذا لو كان التسلسل نفسه أكبر من أن يناسب ذاكرة جهاز واحد حتى بدون تخزين مصفوفة الانتباه؟ هنا يأتي **Ring Attention**.

#### 🟪 صندوق تعمّق: ظاهرة "Lost in the Middle"

حتى لو حللنا المشكلة الحسابية، تبقى مشكلة إحصائية خفية اكتشفتها دراسة Liu et al. (2023) "Lost in the Middle: How Language Models Use Long Contexts": النماذج تُظهر أداءً أفضل بكثير عندما تكون المعلومة المطلوبة في **بداية** أو **نهاية** السياق، وأداءً أضعف بشكل ملحوظ عندما تكون في **المنتصف** — حتى مع نماذج تدّعي "دعم سياق طويل". السبب مرتبط جزئيًا بتوزيع بيانات التدريب (الأنماط اللغوية الطبيعية تضع المعلومات المهمة في البدايات والخواتيم) وجزئيًا بخصائص الـ Positional Encoding نفسها. هذا يعني أن "عرض نافذة السياق" رقم تسويقي، لكن "الاستخدام الفعّال لذلك السياق" مسألة تجريبية يجب قياسها بأدوات مثل NIAH التي سنغطيها لاحقًا.

---

### 3.2 تمديد الـ Positional Encoding: RoPE Scaling وYaRN

#### 🟢 الحدس

تذكّر من الفصل 10 أن RoPE (Rotary Position Embedding) يُرمّز الموقع عبر تدوير متجهات Q وK بزاوية تتناسب مع الموقع. المشكلة: إذا دُرّب النموذج على سياق أقصاه 8K توكن، فإن الزوايا التي "رآها" النموذج أثناء التدريب محدودة بنطاق معين. عندما تمدّ السياق فجأة إلى 128K، تصبح بعض الزوايا "غريبة تمامًا" عن النموذج — كأنك تطلب من شخص تعلّم قراءة ساعة تقليدية (12 ساعة) أن يقرأ فجأة ساعة بها 100 رقم.

#### 🟡 الآلية والرياضيات

في RoPE الأصلي، للموقع `m` والبُعد `i`، زاوية الدوران هي:

```
θ_i = base^(-2i/d)
angle(m, i) = m · θ_i
```

**NTK-aware Scaling** (الفكرة المستخدمة في العديد من تمديدات RoPE الحديثة) تعدّل الـ `base` نفسه بدلًا من تمديد `m` خطيًا، بحيث تتمدد الترددات المنخفضة (معلومات بعيدة المدى) أكثر من الترددات العالية (معلومات قريبة المدى) — محافظة بذلك على دقة العلاقات المحلية القصيرة مع تمكين رؤية أبعد:

```python
import numpy as np

def rope_frequencies(dim: int, base: float = 10000.0) -> np.ndarray:
    """حساب الترددات الأساسية لـ RoPE القياسي"""
    i = np.arange(0, dim, 2)
    return 1.0 / (base ** (i / dim))

def ntk_aware_scaled_frequencies(
    dim: int,
    base: float = 10000.0,
    scale_factor: float = 8.0,   # مثال: تمديد من 8K إلى 64K
) -> np.ndarray:
    """
    NTK-aware scaling: نرفع الـ base نفسه بدلاً من تمديد المواقع خطيًا.
    هذا يحافظ على دقة الترددات العالية (العلاقات القريبة)
    بينما يمدد الترددات المنخفضة (العلاقات البعيدة).
    """
    adjusted_base = base * (scale_factor ** (dim / (dim - 2)))
    i = np.arange(0, dim, 2)
    return 1.0 / (adjusted_base ** (i / dim))

dim = 128
original_freqs = rope_frequencies(dim)
scaled_freqs = ntk_aware_scaled_frequencies(dim, scale_factor=8.0)

print("أول 5 ترددات أصلية :", original_freqs[:5])
print("أول 5 ترددات بعد NTK scaling:", scaled_freqs[:5])
print("آخر 5 ترددات أصلية :", original_freqs[-5:])
print("آخر 5 ترددات بعد NTK scaling:", scaled_freqs[-5:])
```

لاحظ كيف أن الترددات العالية (الأعمدة الأولى) تتغير قليلًا جدًا، بينما الترددات المنخفضة (الأعمدة الأخيرة) تتغير بشكل كبير — هذا بالضبط التأثير الانتقائي المطلوب.

**YaRN** (Peng et al., 2023) يذهب خطوة أبعد: يقسّم أبعاد RoPE إلى ثلاث مجموعات (ترددات عالية لا تُمدَّد، ترددات منخفضة تُمدَّد خطيًا بالكامل، ومنطقة وسطى بإنترپولیشن تدريجي)، ويضيف عامل "تصحيح درجة الحرارة" (temperature) لـ softmax لتعويض تشتّت الانتباه الناتج عن طول السياق الأكبر. هذه التقنية هي الأكثر استخدامًا عمليًا لتمديد نماذج مفتوحة المصدر (مثل Llama) إلى سياقات أطول بكثير مما دُرّبت عليه أصلًا، **دون إعادة تدريب كامل** — فقط بضبط دقيق (fine-tuning) قصير على عينات طويلة.

---

### 3.3 Ring Attention: الحل الهندسي الثوري

#### 🟢 الحدس

تخيّل أن لديك كتابًا ضخمًا جدًا بحيث لا تستطيع حتى فتحه بالكامل على طاولة واحدة. الحل: تدعو مجموعة من الأصدقاء، كل واحد يأخذ فصلًا من الكتاب ويضعه أمامه. الآن، لكي يفهم كل صديق كيف يرتبط فصله بباقي الكتاب، يحتاج أن "يرى" أجزاء من الفصول الأخرى. بدلًا من أن يجمع الجميع فصولهم في مكان مركزي واحد (عنق زجاجة)، يتفقون على تمرير ملخصات فصولهم في **حلقة** (ring) — الصديق رقم 1 يمرر ملخصه إلى رقم 2، ورقم 2 يمرره لرقم 3، وهكذا حتى تدور المعلومة على الجميع. المهم: بينما تدور الملخصات، كل صديق لا يتوقف عن العمل على فصله — يستمر في التحليل بمعلومات أكثر كل مرة تصله فيها حلقة جديدة.

هذا بالضبط جوهر **Ring Attention** (Liu, Zaharia & Abbeel, 2023, UC Berkeley): توزيع تسلسل طويل جدًا عبر عدة أجهزة (GPU/TPU)، كل جهاز يحمل **شريحة** (block) من التسلسل، ثم تمرير كتل K و V بين الأجهزة في بنية حلقية، بينما يُحسب الانتباه الجزئي محليًا **بالتوازي** مع عملية النقل.

#### 🟡 الآلية والرياضيات

لنفترض أن لدينا `D` أجهزة، وتسلسلًا بطول `N` موزّعًا بحيث كل جهاز `d` يحمل شريحة بطول `N/D` من Q وK وV.

الخطوات:

1. كل جهاز `d` يحسب Q_d, K_d, V_d الخاصة بشريحته فقط.
2. يبدأ كل جهاز بحساب الانتباه الجزئي لـ Q_d مقابل K_d المحلية (نفس الجهاز).
3. **بالتوازي** مع هذا الحساب، يبدأ تمرير K_d, V_d إلى الجهاز التالي في الحلقة، واستقبال K, V من الجهاز السابق.
4. يُحسب الانتباه الجزئي لـ Q_d مقابل الـ K, V المُستلمة حديثًا، وتُدمج النتائج (باستخدام نفس خوارزمية Online Softmax المستخدمة في FlashAttention — تذكّر حساب max وmجاميع jالتراكمية بشكل مطّرد).
5. تتكرر هذه العملية `D` مرة (دورة كاملة من الحلقة)، حتى يكون كل جهاز قد "رأى" K, V الخاصة بجميع الأجهزة الأخرى، دون أن يحتاج أي جهاز في أي لحظة لتخزين أكثر من شريحته + شريحة واحدة واردة.

الفكرة الرياضية الأساسية المُعاد استخدامها هنا هي **Online Softmax** (دمج تدريجي صحيح لمخرجات الانتباه الجزئية):

```python
import numpy as np

class OnlineSoftmaxAccumulator:
    """
    محاكاة تعليمية مبسّطة لآلية دمج نتائج الانتباه الجزئية
    (نفس الفكرة المستخدمة داخل FlashAttention وRing Attention).

    بدلاً من حساب softmax على كل التسلسل دفعة واحدة،
    ندمج الكتل الجزئية تدريجيًا مع الحفاظ على الصحة الرياضية الكاملة.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.running_max = -np.inf          # أعلى قيمة score رأيناها حتى الآن
        self.running_sum = 0.0              # مجموع exp(score - max) المُصحّح
        self.running_output = np.zeros(dim) # مجموع V المرجّح، مُصحّح

    def update(self, scores_block: np.ndarray, values_block: np.ndarray):
        """
        دمج كتلة جديدة من scores (QK^T لشريحة واردة) وvalues المقابلة لها.
        scores_block: شكل (block_len,)
        values_block: شكل (block_len, dim)
        """
        block_max = scores_block.max()
        new_max = max(self.running_max, block_max)

        # إعادة معايرة (rescale) المجاميع القديمة بالنسبة للـ max الجديد
        correction_old = np.exp(self.running_max - new_max) if self.running_max != -np.inf else 0.0
        correction_new = np.exp(scores_block - new_max)

        self.running_output = (
            self.running_output * correction_old
            + (correction_new[:, None] * values_block).sum(axis=0)
        )
        self.running_sum = self.running_sum * correction_old + correction_new.sum()
        self.running_max = new_max

    def finalize(self) -> np.ndarray:
        """الحصول على ناتج الانتباه النهائي بعد دمج كل الكتل"""
        return self.running_output / self.running_sum


# ---------- تجربة: مقارنة الدمج التدريجي بالحساب المباشر ----------
np.random.seed(42)
total_len, dim = 12, 4
full_scores = np.random.randn(total_len)
full_values = np.random.randn(total_len, dim)

# الطريقة المباشرة (كأن كل شيء في جهاز واحد)
direct_softmax = np.exp(full_scores - full_scores.max())
direct_softmax /= direct_softmax.sum()
direct_output = (direct_softmax[:, None] * full_values).sum(axis=0)

# الطريقة التراكمية (محاكاة وصول الكتل من "أجهزة" مختلفة عبر الحلقة)
accumulator = OnlineSoftmaxAccumulator(dim=dim)
block_size = 4
for start in range(0, total_len, block_size):
    block_scores = full_scores[start:start + block_size]
    block_values = full_values[start:start + block_size]
    accumulator.update(block_scores, block_values)

ring_style_output = accumulator.finalize()

print("الناتج المباشر      :", np.round(direct_output, 6))
print("الناتج بالدمج التراكمي:", np.round(ring_style_output, 6))
print("الفرق الأقصى         :", np.max(np.abs(direct_output - ring_style_output)))
```

**الناتج المتوقع**: الفرق الأقصى بين الطريقتين يجب أن يكون قريبًا جدًا من الصفر (ضمن دقة الفاصلة العائمة) — وهذا هو الدليل الرياضي على أن Ring Attention **لا يُضحّي بأي دقة**؛ إنه يعيد ترتيب نفس الحساب الرياضي الدقيق عبر أجهزة متعددة مع تداخل الاتصال والحوسبة.

**لماذا هذا مهم اقتصاديًا؟** لأن تكلفة الاتصال بين الأجهزة (communication) غالبًا ما تكون عنق الزجاجة الحقيقي في الأنظمة الموزعة، وليس الحوسبة نفسها. بما أن تمرير K, V يحدث **بالتوازي** مع حساب الانتباه الجزئي (وليس بالتتابع)، فإن Ring Attention يُخفي زمن الاتصال خلف زمن الحوسبة — وهذا ما يجعله يتوسع (scale) بشكل شبه خطي مع عدد الأجهزة، بدلًا من التدهور الحاد الذي نراه في استراتيجيات التوازي الساذجة.

#### 🟪 صندوق تعمّق: Blockwise Parallel Transformer وStriped Attention

الورقة الأصلية لـ Ring Attention بُنيت على عمل سابق اسمه **Blockwise Parallel Transformer** (Liu & Abbeel, 2023)، الذي أظهر أنه يمكن حساب كل من الانتباه و Feed-Forward Network على شكل كتل دون تخزين التنشيطات الكاملة. تطوير لاحق اسمه **Striped Attention** (Brandon et al., 2023) عالج مشكلة في Ring Attention الأصلي: عدم توازن الحمل (load imbalance) الناتج عن القناع السببي (causal mask) — فالأجهزة التي تحمل توكنز مبكرة في التسلسل تنتهي من حساباتها أسرع (لأن القناع السببي يمنعها من رؤية المستقبل)، بينما الأجهزة التي تحمل توكنز متأخرة يكون لديها عمل أكثر. الحل: توزيع التوكنز بنمط "مخطط" (striped) بدلًا من كتل متتالية، بحيث يحمل كل جهاز مزيجًا من توكنز مبكرة ومتأخرة، مما يوازن الحمل الحسابي عبر كل الأجهزة.

---

### 3.4 Gemini 1.5/2.0: التطبيق الصناعي

#### 🟢 الحدس

كيف استطاعت Google أن تطبّق هذه الأفكار على نطاق صناعي بمليون توكن؟ التقرير التقني لـ Gemini 1.5 (Google DeepMind, 2024) لا يكشف كل التفاصيل المعمارية (أسرار صناعية)، لكنه يؤكد استخدام بنية **Mixture-of-Experts (MoE)** مدمجة مع تحسينات في التوازي على مستوى التسلسل (sequence parallelism) تستند إلى نفس عائلة أفكار Ring Attention، بالإضافة إلى تحسينات هندسية في البنية التحتية لـ TPU (الشرائح المخصصة من Google) التي تسمح باتصال عالي النطاق الترددي بين آلاف الرقائق.

#### 🟡 الآلية

من الناحية العملية، ثلاثة عناصر تتكامل لجعل السياق الطويل جدًا ممكنًا وعمليًا:

1. **MoE لتقليل التكلفة الحسابية الفعلية لكل توكن**: فقط جزء من معاملات النموذج (الخبراء النشطون) يُفعَّل لكل توكن، مما يقلل الحوسبة الفعلية رغم ضخامة النموذج الكلي.
2. **Sequence Parallelism (مبني على أفكار Ring Attention)**: لتوزيع السياق الهائل عبر آلاف الرقائق.
3. **Context Caching**: ميزة أُطلقت رسميًا في Gemini API تسمح بـ "تخزين مؤقت" لجزء كبير وثابت من السياق (مثلًا: كتاب كامل أو قاعدة كود كاملة) بحيث لا تُعاد معالجته (وتكلفته) في كل استدعاء لاحق — فقط السؤال الجديد يُضاف ويُعالج.

Gemini 2.0 (أواخر 2024) ركّز بشكل أكبر على **الكفاءة** (latency وcost) بدلًا من تمديد النافذة أكثر، مع الحفاظ على نفس نطاق 1-2 مليون توكن، مدمجًا هذه القدرات مع إمكانيات متعددة الوسائط (فيديو، صوت، صور) بشكل أصيل (native) ضمن نفس نافذة السياق — أي يمكنك "إلقاء" ساعة كاملة من الفيديو كسياق خام والسؤال عنها مباشرة.

```python
# مثال تعليمي: حساب تكلفة استخدام Context Caching مقابل عدم استخدامه
# (محاكاة تبسيطية لتوضيح الفكرة الاقتصادية، وليست أرقام تسعير رسمية)

def cost_without_caching(
    context_tokens: int,
    num_queries: int,
    price_per_million_input_tokens: float,
) -> float:
    """في كل استعلام، يُعاد إرسال ومعالجة السياق الكامل من الصفر"""
    total_input_tokens = context_tokens * num_queries
    return (total_input_tokens / 1_000_000) * price_per_million_input_tokens


def cost_with_caching(
    context_tokens: int,
    num_queries: int,
    price_per_million_input_tokens: float,
    cached_price_discount: float = 0.25,  # مثال: السياق المخزن أرخص بنسبة 75%
    cache_storage_price_per_hour: float = 1.0,
    hours_cached: float = 1.0,
) -> float:
    """السياق يُعالج مرة واحدة ويُعاد استخدامه؛ فقط استعلامات جديدة قصيرة تُضاف"""
    one_time_full_cost = (context_tokens / 1_000_000) * price_per_million_input_tokens
    cached_reuse_cost = (
        (context_tokens / 1_000_000)
        * price_per_million_input_tokens
        * cached_price_discount
        * (num_queries - 1)
    )
    storage_cost = cache_storage_price_per_hour * hours_cached
    return one_time_full_cost + cached_reuse_cost + storage_cost


context_tokens = 1_000_000   # كتاب كامل كسياق ثابت
num_queries = 20             # 20 سؤالًا مختلفًا عن نفس الكتاب
price = 1.25                 # دولار لكل مليون توكن إدخال (رقم توضيحي)

no_cache = cost_without_caching(context_tokens, num_queries, price)
with_cache = cost_with_caching(context_tokens, num_queries, price)

print(f"التكلفة بدون Context Caching: ${no_cache:,.2f}")
print(f"التكلفة مع Context Caching  : ${with_cache:,.2f}")
print(f"نسبة التوفير               : {(1 - with_cache/no_cache) * 100:.1f}%")
```

هذا يوضّح لماذا Context Caching ليس مجرد تحسين تقني هامشي، بل ضرورة اقتصادية مطلقة لجعل تطبيقات السياق الطويل جدًا عملية التكلفة في الإنتاج.

---

### 3.5 Needle-in-a-Haystack: قياس الفهم الحقيقي

#### 🟢 الحدس

الآن لدينا النموذج الذي "يستطيع" استيعاب مليون توكن. لكن هل هذا يعني أنه **يستخدمها فعليًا** بكفاءة؟ تخيّل أنك تضع جملة واحدة غريبة وفريدة — مثلًا "الرقم السري لفتح الخزنة هو 8847" — في مكان عشوائي داخل كومة هائلة من نص غير مرتبط (لنقل، نسخة من كتاب "الحرب والسلام" أو مقالات تقنية عشوائية)، ثم تسأل النموذج في نهاية المحادثة: "ما هو الرقم السري المذكور؟" هذا بالضبط اختبار **Needle in a Haystack (NIAH)** الذي ابتكره الباحث Greg Kamradt في 2023، وأصبح المعيار شبه الرسمي لتقييم ادعاءات السياق الطويل.

#### 🟡 الآلية والكود

منهجية الاختبار:

1. اختر طول سياق `L` (مثلًا: من 1K إلى 1M توكن، بزيادات لوغاريتمية)
2. اختر موقع نسبي `p` للإبرة داخل السياق (مثلًا: 0%, 10%, 20%, ..., 100%)
3. أدخل جملة "إبرة" فريدة وغير قابلة للاستنتاج من السياق المحيط
4. اسأل النموذج عن محتوى تلك الإبرة
5. كرر لكل تركيبة (L, p) عدة مرات، واحسب معدل الدقة
6. ارسم خريطة حرارية: محور x = طول السياق الكلي، محور y = الموقع النسبي للإبرة، اللون = الدقة

```python
import random
import string
from dataclasses import dataclass
from typing import Callable


@dataclass
class NeedleTestResult:
    context_length: int
    needle_depth_percent: int
    found_correctly: bool
    model_response: str


class NeedleInHaystackBenchmark:
    """
    تطبيق مبسّط ولكن كامل وقابل للتشغيل لمنهجية Needle-in-a-Haystack.
    يستخدم نصًا حشويًا اصطناعيًا بدلاً من استدعاء نموذج حقيقي،
    مع واجهة (query_function) تسمح بتوصيله بأي LLM فعلي لاحقًا.
    """

    def __init__(self, filler_corpus: str):
        self.filler_corpus = filler_corpus

    def _generate_unique_needle(self) -> tuple[str, str]:
        """توليد حقيقة فريدة غير قابلة للتخمين من السياق"""
        secret_code = "".join(random.choices(string.digits, k=6))
        needle_sentence = (
            f"ملاحظة سرّية هامة: الرمز التعريفي الخاص بالمشروع "
            f"في هذا الاجتماع هو {secret_code}. يُرجى عدم مشاركته."
        )
        return needle_sentence, secret_code

    def _build_context(
        self, target_length_tokens: int, needle: str, depth_percent: int
    ) -> str:
        """بناء سياق بطول معين مع إدخال الإبرة في عمق نسبي محدد"""
        words = self.filler_corpus.split()
        # تكرار النص الحشو حتى الوصول للطول المطلوب (تقريب: كلمة ≈ توكن)
        repeats = (target_length_tokens // len(words)) + 1
        full_filler = (words * repeats)[:target_length_tokens]

        insert_position = int(len(full_filler) * (depth_percent / 100))
        needle_words = needle.split()

        context_words = (
            full_filler[:insert_position]
            + needle_words
            + full_filler[insert_position:]
        )
        return " ".join(context_words)

    def run_single_test(
        self,
        context_length: int,
        depth_percent: int,
        query_function: Callable[[str, str], str],
    ) -> NeedleTestResult:
        """
        query_function: دالة تأخذ (context, question) وترجع إجابة النموذج.
        في الإنتاج الحقيقي، هذه تستدعي Gemini/Claude/GPT API فعليًا.
        """
        needle, secret_code = self._generate_unique_needle()
        context = self._build_context(context_length, needle, depth_percent)
        question = "ما هو الرمز التعريفي السري المذكور في النص؟ أجب بالرقم فقط."

        response = query_function(context, question)
        found_correctly = secret_code in response

        return NeedleTestResult(
            context_length=context_length,
            needle_depth_percent=depth_percent,
            found_correctly=found_correctly,
            model_response=response,
        )

    def run_full_benchmark(
        self,
        context_lengths: list[int],
        depth_percentages: list[int],
        query_function: Callable[[str, str], str],
    ) -> list[NeedleTestResult]:
        """تشغيل كل التركيبات الممكنة من الطول × العمق"""
        results = []
        for length in context_lengths:
            for depth in depth_percentages:
                result = self.run_single_test(length, depth, query_function)
                results.append(result)
        return results

    def render_heatmap_data(
        self, results: list[NeedleTestResult]
    ) -> dict[tuple[int, int], bool]:
        """تجهيز بيانات جاهزة للرسم كخريطة حرارية"""
        return {
            (r.context_length, r.needle_depth_percent): r.found_correctly
            for r in results
        }


# ---------- محاكاة نموذج "ضعيف" لتوضيح ظاهرة Lost in the Middle ----------
def simulated_weak_model(context: str, question: str) -> str:
    """
    محاكاة تعليمية: نموذج يفشل في استرجاع المعلومات من منتصف
    السياق الطويل، لكنه ينجح في البداية والنهاية.
    هذا تبسيط تعليمي بحت وليس استدعاءً لنموذج حقيقي.
    """
    words = context.split()
    needle_index = next(
        (i for i, w in enumerate(words) if w.isdigit() and len(w) == 6), None
    )
    if needle_index is None:
        return "لم أجد معلومة كهذه."

    relative_position = needle_index / len(words)
    # محاكاة: الفشل يزداد كلما اقتربت الإبرة من المنتصف (0.5)
    distance_from_middle = abs(relative_position - 0.5)
    success_probability = min(1.0, distance_from_middle * 2.2)

    if random.random() < success_probability:
        return words[needle_index]
    return "عذرًا، لم أتمكن من تحديد الرمز بدقة."


# تشغيل التجربة
filler_text = (
    "في عالم هندسة النماذج اللغوية الكبيرة تتطور الأبحاث باستمرار "
    "ويعمل الباحثون على تحسين الكفاءة والدقة عبر تقنيات متعددة "
) * 50

benchmark = NeedleInHaystackBenchmark(filler_corpus=filler_text)

results = benchmark.run_full_benchmark(
    context_lengths=[500, 2000, 8000],
    depth_percentages=[0, 25, 50, 75, 100],
    query_function=simulated_weak_model,
)

print(f"{'طول السياق':<12}{'العمق %':<10}{'النتيجة':<10}")
print("-" * 32)
for r in results:
    status = "✅ نجح" if r.found_correctly else "❌ فشل"
    print(f"{r.context_length:<12}{r.needle_depth_percent:<10}{status:<10}")
```

لاحظ من الناتج كيف تنخفض معدلات النجاح بوضوح عند `depth_percent=50` مقارنة بـ `0` أو `100` — هذا بالضبط النمط الذي لاحظته الأبحاث الحقيقية، وما يجعل NIAH أداة تشخيصية قوية، وليس مجرد اختبار ثنائي "ينجح/يفشل".

#### 🟪 صندوق تعمّق: ما بعد NIAH البسيط

نقد شائع لاختبار NIAH الأساسي هو أنه **سهل جدًا نسبيًا** — فالنموذج يحتاج فقط لمطابقة نمط لغوي بسيط (جملة مميزة تمامًا عن سياقها). لذلك ظهرت نسخ أصعب وأشمل:

- **Multi-Needle NIAH**: زرع عدة إبر مختلفة، والسؤال عن استرجاعها كلها أو ربطها ببعضها
- **RULER** (Hsieh et al., NVIDIA, 2024): مجموعة معايير أشمل تتضمن مهام تتطلب تتبّع متغيرات (variable tracking)، تجميع (aggregation)، واستدلال متعدد القفزات (multi-hop reasoning) عبر السياق الطويل — وليس مجرد استرجاع حرفي
- **LongBench / InfiniteBench**: معايير تغطي مهامًا واقعية حقيقية (تلخيص وثائق طويلة، أسئلة وأجوبة على كتب كاملة، فهم أكواد برمجية ضخمة)

النتيجة المهمة من هذه الأبحاث: معظم النماذج تحصل على دقة شبه مثالية (~99%) في NIAH البسيط حتى بسياقات طويلة جدًا، لكن دقتها **تنخفض بشكل حاد** في معايير مثل RULER التي تتطلب استدلالًا فعليًا عبر السياق وليس مجرد مطابقة نمط. هذا يُذكّرنا بدرس مهم: **القدرة على "القراءة" ليست نفسها القدرة على "الفهم والربط"**.

---

## 4. مثال محلول End-to-End: نظام مقارنة استراتيجيات السياق الطويل

لنبني نظامًا متكاملاً يقارن بين ثلاث استراتيجيات للتعامل مع سؤال يحتاج معلومات من وثيقة طويلة جدًا: (أ) **RAG التقليدي** (استرجاع ثم توليد)، (ب) **السياق الكامل** (حشو الوثيقة بأكملها)، (ج) **هجين** (RAG موسّع بنوافذ أكبر حول كل نتيجة).

```python
"""
نظام متكامل لمقارنة استراتيجيات التعامل مع السياق الطويل جدًا.
يحاكي بيئة واقعية: وثيقة قانونية طويلة، وسؤال يتطلب ربط معلومتين متباعدتين.

ملاحظة: هذا المثال يستخدم دوال محاكاة (simulate_llm_call) بدلًا من
استدعاء API حقيقي، مع توضيح صريح أن هذا تبسيط تعليمي.
في الإنتاج الفعلي، استبدل simulate_llm_call باستدعاء حقيقي
لـ Gemini/Claude/GPT عبر SDK الرسمي.
"""

import time
import random
from dataclasses import dataclass, field
from enum import Enum


class Strategy(Enum):
    RAG_TRADITIONAL = "rag_traditional"
    FULL_CONTEXT = "full_context"
    HYBRID_EXPANDED_RAG = "hybrid_expanded_rag"


@dataclass
class DocumentChunk:
    chunk_id: int
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class StrategyResult:
    strategy: Strategy
    answer: str
    correct: bool
    latency_seconds: float
    estimated_cost_usd: float
    tokens_processed: int


class LongDocumentSystem:
    """نظام محاكاة لمعالجة وثيقة طويلة بثلاث استراتيجيات مختلفة"""

    PRICE_PER_MILLION_TOKENS = 1.25  # دولار / مليون توكن، رقم توضيحي

    def __init__(self, full_document: str, chunk_size: int = 500):
        self.full_document = full_document
        self.chunk_size = chunk_size
        self.chunks = self._split_into_chunks()

    def _split_into_chunks(self) -> list[DocumentChunk]:
        words = self.full_document.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size):
            chunk_text = " ".join(words[i:i + self.chunk_size])
            chunks.append(DocumentChunk(chunk_id=len(chunks), text=chunk_text))
        return chunks

    def _simulate_embedding_retrieval(
        self, query: str, top_k: int = 3
    ) -> list[DocumentChunk]:
        """
        محاكاة استرجاع دلالي: في الواقع نستخدم نموذج تضمين حقيقي
        (مثل text-embedding-3 أو Gemini Embedding) + فهرس متجهي (FAISS/Pinecone).
        هنا نحاكي بإرجاع كتل عشوائية مع تحيّز بسيط نحو الكتل ذات الكلمات المشتركة.
        """
        query_words = set(query.split())
        scored_chunks = []
        for chunk in self.chunks:
            overlap = len(query_words & set(chunk.text.split()))
            # إضافة ضوضاء لمحاكاة عدم كمال الاسترجاع الدلالي الحقيقي
            noise = random.uniform(0, 2)
            scored_chunks.append((overlap + noise, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored_chunks[:top_k]]

    def _simulate_llm_call(
        self, context: str, question: str, ground_truth_fact: str
    ) -> tuple[str, float]:
        """
        محاكاة استدعاء LLM: نتحقق هل الحقيقة المطلوبة موجودة فعليًا
        داخل السياق المُمرَّر، ونعيد إجابة بناءً على ذلك، مع زمن استجابة
        يتناسب تقريبيًا مع طول السياق (محاكاة واقعية لتأخر المعالجة).
        """
        processing_delay = len(context.split()) / 50_000  # محاكاة تناسب تقريبي
        time.sleep(min(processing_delay, 0.05))  # محدود لأغراض العرض فقط

        if ground_truth_fact in context:
            return f"وفقًا للوثيقة: {ground_truth_fact}", processing_delay
        return "لم أجد معلومات كافية في السياق المتاح للإجابة بدقة.", processing_delay

    def answer_with_rag(
        self, question: str, ground_truth_fact: str, top_k: int = 3
    ) -> StrategyResult:
        start = time.perf_counter()
        retrieved_chunks = self._simulate_embedding_retrieval(question, top_k=top_k)
        context = "\n".join(c.text for c in retrieved_chunks)

        answer, _ = self._simulate_llm_call(context, question, ground_truth_fact)
        latency = time.perf_counter() - start

        tokens = len(context.split())
        cost = (tokens / 1_000_000) * self.PRICE_PER_MILLION_TOKENS

        return StrategyResult(
            strategy=Strategy.RAG_TRADITIONAL,
            answer=answer,
            correct=ground_truth_fact in answer,
            latency_seconds=latency,
            estimated_cost_usd=cost,
            tokens_processed=tokens,
        )

    def answer_with_full_context(
        self, question: str, ground_truth_fact: str
    ) -> StrategyResult:
        start = time.perf_counter()
        context = self.full_document

        answer, _ = self._simulate_llm_call(context, question, ground_truth_fact)
        latency = time.perf_counter() - start

        tokens = len(context.split())
        cost = (tokens / 1_000_000) * self.PRICE_PER_MILLION_TOKENS

        return StrategyResult(
            strategy=Strategy.FULL_CONTEXT,
            answer=answer,
            correct=ground_truth_fact in answer,
            latency_seconds=latency,
            estimated_cost_usd=cost,
            tokens_processed=tokens,
        )

    def answer_with_hybrid_expanded_rag(
        self, question: str, ground_truth_fact: str, top_k: int = 3, expansion: int = 2
    ) -> StrategyResult:
        """استرجاع الكتل الأعلى تطابقًا + الكتل المجاورة لها (قبل وبعد)"""
        start = time.perf_counter()
        retrieved_chunks = self._simulate_embedding_retrieval(question, top_k=top_k)
        expanded_ids = set()
        for chunk in retrieved_chunks:
            for offset in range(-expansion, expansion + 1):
                expanded_ids.add(chunk.chunk_id + offset)

        valid_ids = sorted(
            cid for cid in expanded_ids if 0 <= cid < len(self.chunks)
        )
        context = "\n".join(self.chunks[cid].text for cid in valid_ids)

        answer, _ = self._simulate_llm_call(context, question, ground_truth_fact)
        latency = time.perf_counter() - start

        tokens = len(context.split())
        cost = (tokens / 1_000_000) * self.PRICE_PER_MILLION_TOKENS

        return StrategyResult(
            strategy=Strategy.HYBRID_EXPANDED_RAG,
            answer=answer,
            correct=ground_truth_fact in answer,
            latency_seconds=latency,
            estimated_cost_usd=cost,
            tokens_processed=tokens,
        )


def build_synthetic_legal_document() -> tuple[str, str]:
    """
    بناء وثيقة قانونية اصطناعية طويلة تحتوي على حقيقة واحدة محددة
    مدفونة في منتصفها تقريبًا — تحاكي سيناريو واقعي.
    """
    filler_paragraph = (
        "تنص هذه الفقرة على الشروط العامة للتعاقد بين الطرفين "
        "وتشمل الالتزامات المتبادلة وآليات فض النزاعات المحتملة. "
    )
    critical_fact = (
        "البند الاستثنائي رقم 47 ينص على أن مدة الإشعار المسبق "
        "لإنهاء العقد هي 90 يومًا وليس 30 يومًا كما في البنود الأخرى."
    )

    paragraphs = [filler_paragraph] * 300
    insertion_point = len(paragraphs) // 2
    paragraphs.insert(insertion_point, critical_fact)

    return " ".join(paragraphs), critical_fact


# ---------- تشغيل المقارنة الكاملة ----------
document, critical_fact = build_synthetic_legal_document()
system = LongDocumentSystem(full_document=document, chunk_size=200)

question = "ما هي مدة الإشعار المسبق المطلوبة لإنهاء العقد وفقًا للبند الاستثنائي؟"

rag_result = system.answer_with_rag(question, critical_fact)
full_context_result = system.answer_with_full_context(question, critical_fact)
hybrid_result = system.answer_with_hybrid_expanded_rag(question, critical_fact)

print("=" * 70)
print(f"عدد كتل الوثيقة الكلي: {len(system.chunks)}")
print("=" * 70)

for result in [rag_result, hybrid_result, full_context_result]:
    print(f"\n📌 الاستراتيجية: {result.strategy.value}")
    print(f"   صحيح؟            : {'✅ نعم' if result.correct else '❌ لا'}")
    print(f"   الإجابة           : {result.answer[:80]}...")
    print(f"   التوكنز المُعالجة  : {result.tokens_processed:,}")
    print(f"   التكلفة التقديرية : ${result.estimated_cost_usd:.6f}")
```

**ماذا يُظهر هذا المثال؟** في هذا السيناريو البسيط نسبيًا (حقيقة واحدة واضحة)، قد ينجح RAG التقليدي بتكلفة أقل بكثير. لكن إذا غيّرنا السؤال ليكون "قارن بين جميع البنود التي تذكر مددًا زمنية في هذه الوثيقة" (مهمة تتطلب تجميعًا عبر الوثيقة بأكملها)، فإن RAG سيفشل حتمًا لأنه يسترجع فقط أعلى-k نتيجة، بينما السياق الكامل هو الاستراتيجية الوحيدة القادرة على الإجابة بشكل موثوق — **بتكلفة أعلى بكثير**. هذا بالضبط القرار الهندسي الذي يجب أن تتخذه عند التصميم.

---

## 5. 💡 نصائح وحيل من خبرة عملية

- **ضع السؤال المهم في النهاية وليس البداية**: حتى مع نماذج "سياق طويل" ممتازة، وضع التعليمات والسؤال الفعلي **بعد** السياق الطويل (وليس قبله) يحسّن الدقة بشكل ملموس في التجربة العملية، لأن النموذج "يقرأ" السؤال وهو في حالة انتباه طازجة بدلًا من محاولة تذكره عبر آلاف التوكنز.

- **كرر التعليمات الحرجة في النهاية**: إذا كان لديك قيد صارم (مثل "أجب بصيغة JSON فقط")، كرره في بداية ونهاية الـ prompt الطويل — هذا يقلل احتمال "نسيان" النموذج له بسبب تمييع الانتباه عبر السياق الضخم.

- **استخدم Context Caching بذكاء**: إذا كنت تستعلم نفس الوثيقة الضخمة مرات متعددة (تحليل عقد، مراجعة كود)، صمّم تطبيقك ليفصل "السياق الثابت" (يُخزَّن مرة) عن "السؤال المتغير" (يُرسل في كل مرة) — هذا يوفر تكلفة هائلة كما أظهرنا في القسم 3.4.

- **لا تثق بـ NIAH وحده**: اختبر نموذجك على معيار مثل RULER أو ابنِ اختبار "استدلال متعدد القفزات" خاصًا بحالتك قبل الاعتماد على ادعاءات "مليون توكن" في قرارات الإنتاج.

- **السياق الطويل ليس بديلاً دائمًا عن RAG**: للأسئلة التي تحتاج استرجاع دقيق من **مليارات** المستندات (قاعدة معرفة شركة كاملة)، السياق الطويل جدًا غير عملي اقتصاديًا؛ RAG يبقى الخيار الأمثل. السياق الطويل يتفوق عندما تحتاج **فهم شمولي مترابط** لمجموعة محدودة من الوثائق (كتاب، قاعدة كود مشروع واحد، سجل محادثة طويل).

---

## 6. ⚠️ أخطاء شائعة ومصائد

| # | الخطأ | لماذا يحدث | كيف تتجنبه |
|---|-------|-------------|------------|
| 1 | افتراض أن "نافذة سياق = فهم مثالي" | الخلط بين قدرة النموذج التقنية على استقبال توكنز وقدرته الفعلية على الاستدلال عبرها | اختبر دائمًا بـ NIAH/RULER على بياناتك الخاصة قبل الإطلاق |
| 2 | وضع المعلومة الأهم في منتصف سياق طويل جدًا | عدم الوعي بظاهرة "Lost in the Middle" | أعد ترتيب المعلومات الحرجة لتكون في البداية أو (الأفضل) النهاية قرب السؤال |
| 3 | استخدام السياق الكامل لكل استعلام متكرر دون تخزين مؤقت | تجاهل تكلفة إعادة معالجة نفس التوكنز مرارًا | فعّل Context Caching لأي سياق ثابت يُستخدم أكثر من مرة |
| 4 | تمديد RoPE خطيًا بدون ضبط دقيق (fine-tuning) لاحق | الاعتقاد بأن تمديد النافذة رياضيًا كافٍ وحده | استخدم YaRN أو NTK-aware scaling متبوعًا بضبط دقيق قصير على عينات طويلة فعلية |
| 5 | الخلط بين طول السياق "الأقصى المُعلَن" والطول "الموثوق عمليًا" | التسويق يذكر الحد الأقصى النظري، وليس نقطة تدهور الأداء الفعلية | ابحث عن منحنى أداء NIAH/RULER الفعلي للنموذج المحدد بدلًا من الرقم التسويقي فقط |

---

## 7. ⚖️ جدول مقارنة: استراتيجيات التعامل مع السياق الطويل

| المعيار | RAG التقليدي | سياق طويل جدًا كامل | هجين (Hybrid) |
|---|---|---|---|
| **الدقة في استرجاع حقيقة واحدة** | عالية إذا كان الاسترجاع دقيقًا | عالية جدًا (إذا تجاوز اختبار NIAH) | عالية |
| **الدقة في مهام تجميع/ربط عبر الوثيقة** | ضعيفة (يرى جزءًا فقط) | عالية | متوسطة إلى عالية |
| **التكلفة لكل استعلام** | منخفضة جدًا | عالية (إلا مع Caching) | متوسطة |
| **زمن الاستجابة (latency)** | منخفض | أعلى (معالجة توكنز أكثر) | متوسط |
| **التوسع لقواعد معرفة ضخمة (ملايين الوثائق)** | ممتاز | غير عملي | جيد مع فهرسة ذكية |
| **تعقيد الهندسة (engineering)** | يتطلب بنية تحتية للاسترجاع (vector DB) | أبسط هندسيًا (لا فهرسة) | الأعقد (يجمع الاثنين) |
| **الحالة المثالية للاستخدام** | قواعد معرفة كبيرة، إجابات محددة | تحليل وثيقة/كتاب/مشروع واحد بعمق | توازن بين الدقة والتكلفة |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل حددت نوع المهمة فعليًا (استرجاع حقيقة واحدة أم استدلال/تجميع عبر الوثيقة)؟ هذا يحدد الاستراتيجية الصحيحة من الأساس.
- [ ] هل اختبرت النموذج المُختار بمعيار NIAH على بياناتك الفعلية، وليس فقط على الادعاء التسويقي؟
- [ ] هل اختبرت أيضًا بمعيار أصعب (RULER أو مكافئ) للتأكد من قدرة الاستدلال وليس المطابقة الحرفية فقط؟
- [ ] هل وضعت الأسئلة/التعليمات الحرجة في نهاية الـ prompt قرب السياق المُقدَّم؟
- [ ] هل فعّلت Context Caching لأي سياق ثابت يُعاد استخدامه؟
- [ ] هل حسبت التكلفة الفعلية لكل استراتيجية مقابل دقتها قبل اتخاذ قرار الإنتاج؟
- [ ] إذا كنت تمدّد نموذجًا مفتوح المصدر بـ RoPE scaling، هل أجريت ضبطًا دقيقًا لاحقًا على عينات طويلة فعلية؟
- [ ] هل راقبت أداء السياق الطويل عبر مواقع مختلفة للمعلومة (بداية/وسط/نهاية) وليس موقعًا واحدًا فقط؟

---

## 9. 🎯 أسئلة مقابلات

**السؤال 1: لماذا لا يمكن ببساطة زيادة طول السياق بتعديل إعداد واحد في النموذج؟ ما العوائق التقنية الحقيقية؟**

الإجابة النموذجية: هناك ثلاثة عوائق مترابطة. أولًا، **التعقيد الحسابي** لـ Self-Attention هو $O(n^{2})$ بالنسبة لطول التسلسل n، لذا مضاعفة السياق تُربّع تقريبًا الحوسبة والذاكرة المطلوبة لمصفوفة الانتباه (رغم أن FlashAttention يتجنب تخزين المصفوفة الكاملة، التكلفة الحسابية تبقى تربيعية). ثانيًا، **Positional Encoding** (مثل RoPE) عادة ما يُدرَّب على نطاق مواقع محدود؛ تمديد النافضة فجأة يعرّض النموذج لمواقع "لم يرها" أثناء التدريب، مما يتطلب تقنيات مثل NTK-aware scaling أو YaRN مع ضبط دقيق لاحق. ثالثًا، **توزيع البيانات التدريبية**: حتى لو حللنا المشكلتين السابقتين، النموذج يحتاج فعليًا لأمثلة تدريب طويلة تُعلّمه كيفية الاستفادة من السياق البعيد، وإلا سيعاني من ظاهرة "Lost in the Middle" حتى لو كانت بنيته التحتية تدعم السياق تقنيًا.

**السؤال 2: اشرح فكرة Ring Attention وكيف تختلف عن مجرد "تقسيم التسلسل على عدة أجهزة" بطريقة ساذجة؟**

الإجابة النموذجية: التقسيم الساذج (مثلًا، إرسال نصف التسلسل لجهاز ونصفه الآخر لجهاز ثانٍ ثم تجميع النتائج مركزيًا) يُنشئ عنق زجاجة اتصال حاد، لأن كل جهاز يحتاج أن "يرى" بيانات K وV من **كل** الأجهزة الأخرى لحساب الانتباه الكامل والصحيح، وإذا تم ذلك بشكل متتابع (تبادل ثم انتظار ثم حساب)، فإن زمن الاتصال يُضاف بشكل صريح لزمن الحوسبة الكلي. Ring Attention يحل هذا عبر ترتيب الأجهزة في حلقة منطقية، وتمرير كتل K, V بين الجهاز المجاور والتالي **بالتوازي** مع حساب الانتباه الجزئي الجاري بالفعل على الجهاز، باستخدام تقنية Online Softmax لدمج النتائج الجزئية بشكل رياضي دقيق تمامًا كما لو كانت حُسبت دفعة واحدة. النتيجة: الاتصال "مُخفي" خلف الحوسبة، مما يجعل التوسع شبه خطي مع عدد الأجهزة بدلًا من التدهور الحاد.

**السؤال 3: ما هو اختبار Needle-in-a-Haystack، ولماذا لا يكفي وحده للحكم على جودة نموذج في السياق الطويل؟**

الإجابة النموذجية: NIAH يزرع جملة "إبرة" فريدة ومميزة لغويًا في موقع عشوائي داخل سياق طويل، ثم يسأل النموذج عنها، لقياس قدرته على استرجاع معلومة محددة من أي عمق في السياق. المشكلة أن هذا الاختبار **سهل نسبيًا** لأن الإبرة غالبًا مميزة بوضوح لغويًا عن محيطها (مثل رقم أو جملة غريبة)، فيمكن للنموذج "اكتشافها" عبر مطابقة نمط سطحية دون حاجة لفهم عميق أو استدلال فعلي عبر السياق. لذلك نحتاج معايير أصعب مثل RULER التي تتطلب تتبع متغيرات متعددة، تجميع معلومات متناثرة، أو استدلال متعدد القفزات — وهي مهام تكشف أن النماذج قد تحصل على دقة شبه مثالية (99%+) في NIAH البسيط بينما تنخفض دقتها بشكل كبير في مهام تتطلب فهمًا فعليًا عبر السياق الكامل.

**السؤال 4: متى تختار RAG التقليدي على سياق طويل جدًا كامل، والعكس؟ أعطِ مثالين واقعيين.**

الإجابة النموذجية: اختر **RAG** عندما تكون قاعدة المعرفة ضخمة جدًا (ملايين أو مليارات الوثائق) بحيث لا يمكن تحميلها جميعًا في أي نافذة سياق مهما كبرت، وعندما تكون معظم الأسئلة تحتاج استرجاع معلومة محددة من مصدر واحد أو قليل من المصادر — مثال: نظام دعم فني لشركة لديه آلاف مقالات المساعدة، حيث كل سؤال عميل يحتاج عادة مقالًا واحدًا أو اثنين فقط. اختر **سياق طويل جدًا كامل** عندما تحتاج فهمًا شموليًا ومترابطًا لمجموعة محدودة من الوثائق، خاصة في مهام التجميع أو الاستدلال متعدد القفزات أو كشف التناقضات عبر النص كاملًا — مثال: محامٍ يحلل عقدًا من 300 صفحة ويحتاج "هل يوجد أي تعارض بين أي بندين في هذا العقد بأكمله؟"، حيث RAG سيفشل لأنه يسترجع فقط أجزاء محدودة ولن "يرى" العلاقة الكاملة بين كل الأقسام.

**السؤال 5: ما هو الفرق بين Linear RoPE Scaling وNTK-aware Scaling وYaRN؟**

الإجابة النموذجية: **Linear RoPE Scaling** يمدد نطاق المواقع ببساطة عبر قسمة الموقع الفعلي على عامل تمديد (مثلًا، الموقع 100000 يُعامل كأنه الموقع 12500 إذا كان عامل التمديد 8)، لكنه يُطبَّق بالتساوي على كل الترددات، مما يقلل الدقة في العلاقات القصيرة المدى (الترددات العالية) بشكل غير ضروري. **NTK-aware Scaling** يعدّل الـ `base` في معادلة RoPE بدلًا من المواقع نفسها، بحيث تتمدد الترددات المنخفضة (علاقات بعيدة المدى) أكثر بكثير من الترددات العالية (علاقات قريبة المدى)، محافظًا على دقة التفاصيل المحلية. **YaRN** يذهب أبعد بتقسيم أبعاد RoPE إلى ثلاث مناطق مختلفة المعاملة (ترددات عالية بدون تمديد، منخفضة بتمديد كامل، ومنطقة انتقالية)، مع إضافة تصحيح "درجة حرارة" لـ softmax لتعويض تشتت الانتباه الناتج عن السياق الأطول — مما يجعله عمومًا الأكثر فعالية من حيث الحفاظ على الأداء بعد التمديد، وهو الأكثر استخدامًا عمليًا لتمديد النماذج مفتوحة المصدر.

---

## 10. 🧪 تمرين عملي

**المشروع المصغّر: بناء أداة تشخيص "سياق طويل" خاصة بك**

**الهدف**: بناء أداة سطر أوامر (CLI) تأخذ نموذج LLM حقيقي (عبر أي API متاح لديك — OpenAI، Gemini، Claude، أو حتى نموذج محلي عبر Ollama) وتختبره بمنهجية Needle-in-a-Haystack كاملة، ثم تنتج تقريرًا وخريطة حرارية.

**المتطلبات**:
1. استخدم كود `NeedleInHaystackBenchmark` المُقدَّم في هذا الفصل كأساس، واستبدل `simulated_weak_model` باستدعاء حقيقي لـ API اختياري (مثلًا عبر مكتبة `openai` أو `google-generativeai`).
2. اختبر على 3 أطوال سياق مختلفة (مثلًا 2K، 16K، 64K توكن) و5 مواقع عمق (0%, 25%, 50%, 75%, 100%).
3. استخدم مكتبة `matplotlib` لرسم خريطة حرارية فعلية (heatmap) من نتائج `render_heatmap_data`.
4. احسب تكلفة إجراء التجربة الكاملة (عدد الاستدعاءات × متوسط التوكنز × سعر API).

**تحدٍّ إضافي**:
- نفّذ نسخة "Multi-Needle" حيث تزرع 3 حقائق مختلفة في مواقع مختلفة، واسأل النموذج عن استرجاعها جميعًا في إجابة واحدة منظّمة (JSON)، ثم قس دقة الاسترجاع لكل حقيقة على حدة مقابل دقة استرجاع "المجموعة الكاملة". هل تلاحظ أن دقة استرجاع إبرة واحدة أعلى من دقة استرجاع الثلاث معًا؟ ما الذي يخبرك به هذا عن قيود الانتباه المتزامن عبر عدة نقاط في سياق طويل؟

---

## 11. 🔗 الجسر للفصل التالي

لقد رأينا في هذا الفصل كيف يمكن للنماذج أن "ترى" كميات هائلة من المعلومات دفعة واحدة — لكن الرؤية وحدها لا تكفي؛ فالنموذج الحقيقي القيّم في الإنتاج يحتاج أن **يتصرف** بناءً على ما يراه: أن يتخذ قرارات، يستدعي أدوات، وينفّذ خطوات متعددة بشكل مستقل لتحقيق هدف معقد. إذا كان الفصل 65 قد علّمنا كيف "يفكر" النموذج أعمق (test-time compute)، وهذا الفصل علّمنا كيف "يرى" أكثر (سياق طويل جدًا)، فإن السؤال الطبيعي التالي هو: كيف نجمع هذا كله في نظام **يعمل باستقلالية** عبر خطوات متعددة، يخطط ويراجع نفسه ويتعامل مع الفشل؟ هذا بالضبط موضوع الفصل القادم: **الفصل 67 — الوكلاء المستقلون المتقدمون (Agentic AI)**.

---

## 12. 📚 مراجع للتعمّق

1. Liu, H., Zaharia, M., & Abbeel, P. — "Ring Attention with Blockwise Transformers for Near-Infinite Context" (arXiv:2310.01889, 2023)
2. Google DeepMind — "Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context" (Technical Report, 2024)
3. Liu, N. F. et al. — "Lost in the Middle: How Language Models Use Long Contexts" (arXiv:2307.03172, 2023)
4. Peng, B. et al. — "YaRN: Efficient Context Window Extension of Large Language Models" (arXiv:2309.00071, 2023)
5. Kamradt, G. — "Needle In A Haystack - Pressure Testing LLMs" (GitHub, 2023) (https://github.com/gkamradt/LLMTest_NeedleInAHaystack)
6. Hsieh, C.-P. et al. (NVIDIA) — "RULER: What's the Real Context Size of Your Long-Context Language Models?" (arXiv:2404.06654, 2024)
7. Brandon, W. et al. — "Striped Attention: Faster Ring Attention for Causal Transformers" (arXiv:2311.09431, 2023)
8. Dao, T. et al. — "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (arXiv:2307.08691, 2023)

=========================================================================================================================================

---

- **تجربة Python:** [`chapter_66.py`](../../../book_code/examples/chapters/chapter_66.py)
- **دفتر تفاعلي:** [`chapter_66.ipynb`](../../../book_code/notebooks/chapters/chapter_66.ipynb)
