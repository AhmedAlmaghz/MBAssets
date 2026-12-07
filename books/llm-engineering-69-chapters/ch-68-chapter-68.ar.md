# <span class="chapter-number">68 / 69</span> الفصل 68: الكفاءة كاتجاه بحثي — النماذج اللغوية الصغيرة (SLMs: Phi, Gemma, Qwen-Small) {#chapter-68 .chapter-title}

![خريطة الفصل 68: الفصل 68: الكفاءة كاتجاه بحثي — النماذج اللغوية الصغيرة (SLMs: Phi, Gemma, Qwen-Small)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-68.svg){.mind-map}

![مخطط مفاهيم الفصل 68: الفصل 68: الكفاءة كاتجاه بحثي — النماذج اللغوية الصغيرة (SLMs: Phi, Gemma, Qwen-Small)](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-68.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟ 🎯

تخيّل شركة ناشئة تبني تطبيق هاتف محمول لمراجعة الفواتير وتصنيفها تلقائيًا. المهمة بسيطة نسبيًا: قراءة نص الفاتورة، استخراج التاريخ والمبلغ والفئة، وإرجاع JSON منظم. الفريق التقني، متحمسًا، يستخدم أقوى نموذج متاح — نموذج بمئات المليارات من المعاملات عبر API سحابي. يعمل النظام، لكن بعد ثلاثة أشهر تصل فاتورة الاستخدام: عشرات آلاف الدولارات شهريًا، زمن استجابة ثانيتين لكل طلب (غير مقبول لتطبيق هاتف يحتاج استجابة فورية)، واعتماد كامل على اتصال إنترنت مستقر وعلى طرف ثالث خارجي بكل ما يحمله ذلك من مخاطر خصوصية وتوفّر.

ثم يكتشف الفريق شيئًا مثيرًا: نموذج بحجم 3.8 مليار معامل فقط — أصغر بـ **100 ضعف تقريبًا** — يحقق نفس الدقة تقريبًا (أحيانًا أفضل!) على هذه المهمة المحددة، يعمل محليًا على الهاتف نفسه دون اتصال إنترنت، باستجابة أقل من 100 ميلي ثانية، وبتكلفة تشغيل تقترب من الصفر بعد التدريب.

كيف هذا ممكن؟ أليس "الأكبر دائمًا أفضل" هو القانون الذي حكم تطور النماذج اللغوية منذ GPT-3؟ الجواب المفاجئ: لا، ليس دائمًا — وخاصة ليس لمهمة محددة وضيقة. هذا الاكتشاف أشعل أحد أهم الاتجاهات البحثية في 2023-2025: **النماذج اللغوية الصغيرة (Small Language Models - SLMs)**، حيث تتنافس شركات عملاقة (Microsoft مع Phi، Google مع Gemma، Alibaba مع Qwen) على بناء نماذج أصغر بعشرات المرات من نظيراتها الضخمة، لكن مُحسَّنة بعناية فائقة في جودة بيانات التدريب بدلًا من مجرد حجمها.

لكن هذا يفتح أسئلة جوهرية: كيف يمكن لنموذج أصغر أن ينافس نموذجًا أكبر بمئات المرات؟ ما السر الحقيقي خلف نماذج مثل Phi-3 التي أثبتت أن "بيانات تدريب أفضل تتفوق على بيانات أكثر"؟ ومتى — وهذا السؤال الهندسي الأهم عمليًا — يجب أن تختار SLM بدلاً من LLM ضخم في مشروعك القادم؟

---


---

## 3. الشرح المتدرّج

### 3.1 لماذا "أصغر" ليس بالضرورة "أضعف"؟

#### 🟢 الحدس

تذكّر من فصل سابق في الكتاب قانون **Chinchilla** (Hoffmann et al., 2022): لكل ميزانية حوسبة ثابتة، هناك توازن أمثل بين حجم النموذج وحجم بيانات التدريب — النماذج الكبيرة جدًا المدرَّبة على بيانات قليلة نسبيًا "غير مُدرَّبة بالكامل" (undertrained). لكن فريق Microsoft Research طرح سؤالًا مختلفًا تمامًا في ورقة "Textbooks Are All You Need" (2023): ماذا لو لم تكن المشكلة في **كمية** البيانات، بل في **جودتها**؟

تخيّل طالبين: الأول يقرأ ملايين الصفحات العشوائية من الإنترنت (منتديات، تعليقات، إعلانات) عشر مرات. الثاني يقرأ فقط أفضل كتب الجزء التعليمي المختار بعناية فائقة — مكتوبة بوضوح تربوي، بأمثلة متدرجة الصعوبة، خالية من الضوضاء والتناقضات — مرة واحدة فقط. أيهما سيتخرج بفهم أعمق؟ هذه بالضبط الرهان الذي بنى عليه فريق Phi نموذجهم: بدلاً من حشو النموذج بتريليونات التوكنز المُستخرَجة خام من الويب، دربوه على مجموعة بيانات أصغر بكثير لكن **"جودة كتاب مدرسي"** (textbook-quality)، معظمها **مُولَّد اصطناعيًا** بواسطة نماذج أكبر (GPT-4) لضمان الوضوح التربوي والتنوع المدروس.

#### 🟡 الآلية والرياضيات

النتيجة المدهشة: **Phi-1** (1.3 مليار معامل فقط) حقق أداءً على معايير برمجة (HumanEval) يُضاهي نماذج أكبر بعشرات المرات، رغم تدريبه على كمية بيانات أصغر بكثير من معظم النماذج المعاصرة له في ذلك الوقت.

الفكرة الرياضية الكامنة: إذا كانت جودة البيانات (نسمّيها Q) وكميتها (N) تؤثران معًا على الأداء النهائي، فإن الفرضية التقليدية افترضت أن:

```
Performance ≈ f(N, Model_Size)   [افتراض: Q ثابتة تقريبًا عبر كل البيانات]
```

بينما فرضية Phi تقول إن:

```
Performance ≈ f(N × Q, Model_Size)
```

حيث رفع `Q` بشكل كبير (بيانات اصطناعية منسّقة بعناية) يمكن أن يعوّض نقصًا كبيرًا في `N`، خاصة للمهام التي تتطلب **استدلالًا منطقيًا نظيفًا** (برمجة، رياضيات) أكثر من "معرفة عالمية موسوعية" واسعة (التي تحتاجها فعلًا نماذج أكبر وبيانات أكثر تنوعًا).

لنحاكِ هذا المفهوم بتجربة تعليمية مبسّطة توضّح الفكرة إحصائيًا:

```python
"""
data_quality_simulation.py
محاكاة تعليمية مبسّطة توضّح فكرة: بيانات أقل لكن أنظف
قد تُنتج تعلّمًا أفضل من بيانات أكثر لكن أكثر ضوضاءً،
في مهام تتطلب إشارة واضحة (signal) بدلًا من تنوع واسع.

هذا ليس تدريب نموذج لغوي حقيقي، بل توضيح مُبسّط جدًا
للفكرة الإحصائية الكامنة خلف "Textbooks Are All You Need".
"""
import numpy as np


def generate_noisy_dataset(n_samples: int, noise_level: float) -> tuple[np.ndarray, np.ndarray]:
    """توليد بيانات تعليمية بعلاقة خطية بسيطة + ضوضاء بمستوى متحكَّم به"""
    rng = np.random.default_rng(42)
    x = rng.uniform(-5, 5, n_samples)
    true_relationship = 2.0 * x + 3.0
    noise = rng.normal(0, noise_level, n_samples)
    y = true_relationship + noise
    return x, y


def fit_simple_linear_model(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """نموذج خطي بسيط عبر المربعات الصغرى (يمثل "تعلّم" العلاقة من البيانات)"""
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return slope, intercept


def evaluate_on_clean_test_set(slope: float, intercept: float) -> float:
    """تقييم الدقة على بيانات اختبار نظيفة (الحقيقة المعروفة: slope=2, intercept=3)"""
    error = abs(slope - 2.0) + abs(intercept - 3.0)
    return error


# سيناريو 1: كمية بيانات كبيرة جدًا، لكن ضوضاء عالية (يحاكي بيانات الويب الخام)
x_large_noisy, y_large_noisy = generate_noisy_dataset(n_samples=10_000, noise_level=15.0)
slope_1, intercept_1 = fit_simple_linear_model(x_large_noisy, y_large_noisy)
error_1 = evaluate_on_clean_test_set(slope_1, intercept_1)

# سيناريو 2: كمية بيانات أصغر بكثير، لكن ضوضاء منخفضة جدًا (يحاكي بيانات "textbook-quality")
x_small_clean, y_small_clean = generate_noisy_dataset(n_samples=200, noise_level=0.5)
slope_2, intercept_2 = fit_simple_linear_model(x_small_clean, y_small_clean)
error_2 = evaluate_on_clean_test_set(slope_2, intercept_2)

print(f"سيناريو 1 (بيانات كثيرة وصاخبة):  حجم={10_000}, خطأ النموذج={error_1:.4f}")
print(f"سيناريو 2 (بيانات قليلة ونظيفة): حجم={200}, خطأ النموذج={error_2:.4f}")
print(f"\n{'✅ البيانات النظيفة الأقل تفوّقت!' if error_2 < error_1 else '⚠️ البيانات الكثيرة تفوّقت رغم الضوضاء'}")
```

**الناتج المتوقع**: رغم أن سيناريو 2 يستخدم بيانات أقل بـ 50 ضعفًا، فإن خطأه أقل بكثير لأن الإشارة (signal) فيه أوضح وأقل تلوثًا بالضوضاء. هذا تبسيط رياضي شديد لمفهوم معقّد جدًا في اللغويات الحاسوبية، لكنه يلتقط الحدس الجوهري الذي بُنيت عليه فلسفة Phi: **جودة الإشارة في البيانات قد تهم أكثر من حجمها الخام**، خصوصًا لمهارات محددة ومركّزة.

#### 🟪 صندوق تعمّق: التقطير المعرفي (Knowledge Distillation) كمصدر بيانات

جزء كبير من "السر" في نماذج SLM الحديثة ليس فقط اختيار بيانات بشرية عالية الجودة، بل **توليد بيانات تدريب صناعية بالكامل** بواسطة نماذج أكبر وأقوى (مثل GPT-4 أو Gemini Ultra) ثم تدريب النموذج الصغير عليها. هذه العملية تُسمى **Knowledge Distillation** بمعناها الموسّع (أوسع من تقطير logits التقليدي الذي رأيناه في فصل سابق من الكتاب):

1. يُطلب من "النموذج المعلّم" الضخم توليد كمية هائلة من الأمثلة المتنوعة (شروحات برمجية، مسائل رياضية محلولة خطوة بخطوة، حوارات متعددة المجالات)
2. تُفلتر هذه الأمثلة آليًا (إزالة التكرار، التحقق من صحة الكود عبر التنفيذ الفعلي، فحص الاتساق المنطقي)
3. يُدرَّب "النموذج الطالب" الصغير على هذه المجموعة المُنقّاة

هذا يعني عمليًا أن النموذج الصغير "يرث" جزءًا من قدرات النموذج الكبير على **تنظيم المعرفة بوضوح تربوي** (لأن النموذج الكبير "يعرف" كيف يشرح بتدرج منطقي)، دون أن يحتاج الطالب لرؤية نفس الكم الهائل من البيانات الخام غير المُنظَّمة التي رأها المعلّم أثناء تدريبه الأصلي.

---

### 3.2 التقنيات المعمارية للكفاءة: GQA وSliding Window Attention

#### 🟢 الحدس

حتى لو كانت بيانات التدريب ممتازة، يبقى سؤال هندسي: كيف نجعل **الاستدلال نفسه** (inference) سريعًا وخفيف الذاكرة على نموذج سيعمل على هاتف محمول أو جهاز حافة (edge device) بموارد محدودة؟ الإجابة تكمن جزئيًا في تصميم آلية الانتباه نفسها.

#### 🟡 الآلية والرياضيات

تذكّر من الفصل 11 أن **Multi-Head Attention (MHA)** القياسي يحسب مجموعات منفصلة تمامًا من Q وK وV لكل رأس انتباه. هذا دقيق لكنه مكلف جدًا في الذاكرة أثناء الاستدلال، لأن **KV Cache** (المخزن المؤقت لمفاتيح وقيم كل التوكنز السابقة، لتجنّب إعادة حسابها في كل خطوة توليد) يتضخم خطيًا مع عدد رؤوس الانتباه.

**Grouped-Query Attention (GQA)**، المُستخدمة في Gemma وLlama وQwen الحديثة، تحل هذا بحل وسط أنيق: بدلاً من أن يملك كل رأس استعلام (Query head) مجموعة K,V خاصة به تمامًا (MHA)، أو أن تشترك **كل** رؤوس الاستعلام في مجموعة K,V واحدة فقط (Multi-Query Attention - MQA، أسرع لكن أضعف دقة)، تُقسَّم رؤوس الاستعلام إلى **مجموعات**، وكل مجموعة تشترك في مجموعة K,V واحدة:

```python
"""
grouped_query_attention.py
تطبيق تعليمي واضح لآلية Grouped-Query Attention (GQA) من الصفر،
مقارنةً بـ Multi-Head Attention (MHA) التقليدي، لتوضيح وفورات الذاكرة.
"""
import numpy as np


def compute_kv_cache_size(
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sequence_length: int,
    bytes_per_param: int = 2,  # FP16
) -> float:
    """
    حساب حجم KV Cache بالميغابايت.
    في GQA، عدد رؤوس K,V المُخزَّنة أقل من عدد رؤوس الاستعلام،
    مما يقلل حجم الكاش مباشرة بنفس النسبة.
    """
    # الكاش يُخزَّن فقط K وV، وليس Q (Q يُحسب لحظيًا لكل توكن جديد)
    kv_cache_elements = 2 * num_kv_heads * head_dim * sequence_length  # ×2 لـ K و V
    kv_cache_bytes = kv_cache_elements * bytes_per_param
    return kv_cache_bytes / (1024 ** 2)  # تحويل لميغابايت


# مقارنة: نموذج بـ 32 رأس استعلام، head_dim=128، سياق 8192 توكن
num_query_heads = 32
head_dim = 128
sequence_length = 8192

configurations = {
    "MHA التقليدي (32 رأس K,V منفصل)": 32,
    "GQA مع 8 مجموعات (Gemma/Llama-style)": 8,
    "GQA مع 4 مجموعات (أكثر عدوانية)": 4,
    "MQA (رأس K,V واحد مشترك)": 1,
}

print(f"{'الإعداد':<40}{'رؤوس K,V':<12}{'حجم KV Cache (MB)':<20}")
print("-" * 72)
for config_name, num_kv_heads in configurations.items():
    cache_size = compute_kv_cache_size(
        num_query_heads, num_kv_heads, head_dim, sequence_length
    )
    print(f"{config_name:<40}{num_kv_heads:<12}{cache_size:<20.1f}")
```

**الناتج**: ستلاحظ أن الانتقال من MHA (32 رأس K,V) إلى GQA بـ 8 مجموعات يقلل حجم KV Cache بمقدار **4 أضعاف** مباشرة — وهذا تخفيض هائل في استهلاك الذاكرة أثناء الاستدلال، خاصة مع سياقات طويلة، دون خسارة كبيرة في الجودة (الأبحاث التجريبية، بما فيها ورقة GQA الأصلية من Google، أظهرت أن 8 مجموعات تحافظ على جودة قريبة جدًا من MHA الكامل بينما تقترب من سرعة MQA).

```python
class GroupedQueryAttention:
    """
    تطبيق مُبسّط وقابل للتشغيل فعليًا لـ GQA باستخدام NumPy،
    لأغراض تعليمية (في الإنتاج الحقيقي تُستخدم PyTorch/JAX مع kernels محسّنة).
    """

    def __init__(self, num_query_heads: int, num_kv_heads: int, head_dim: int):
        assert num_query_heads % num_kv_heads == 0, \
            "عدد رؤوس الاستعلام يجب أن يقبل القسمة على عدد مجموعات K,V"

        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = num_query_heads // num_kv_heads  # كم رأس استعلام لكل مجموعة K,V

    def forward(
        self, queries: np.ndarray, keys: np.ndarray, values: np.ndarray
    ) -> np.ndarray:
        """
        queries: شكل (num_query_heads, seq_len, head_dim)
        keys, values: شكل (num_kv_heads, seq_len, head_dim)  <- أقل من عدد رؤوس الاستعلام!
        """
        seq_len = queries.shape[1]
        output = np.zeros_like(queries)

        for q_head_idx in range(self.num_query_heads):
            # كل رأس استعلام "يشارك" مجموعة K,V محددة بناءً على موقعه
            kv_group_idx = q_head_idx // self.group_size

            q = queries[q_head_idx]            # (seq_len, head_dim)
            k = keys[kv_group_idx]              # (seq_len, head_dim) — مُشتركة بين عدة رؤوس Q
            v = values[kv_group_idx]

            scores = (q @ k.T) / np.sqrt(self.head_dim)
            # قناع سببي بسيط (causal mask) لمحاكاة التوليد التتابعي
            causal_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
            scores[causal_mask] = -np.inf

            attn_weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            attn_weights /= attn_weights.sum(axis=-1, keepdims=True)

            output[q_head_idx] = attn_weights @ v

        return output


# اختبار عملي
np.random.seed(0)
num_query_heads, num_kv_heads, head_dim, seq_len = 8, 2, 16, 5

gqa = GroupedQueryAttention(num_query_heads, num_kv_heads, head_dim)
queries = np.random.randn(num_query_heads, seq_len, head_dim)
keys = np.random.randn(num_kv_heads, seq_len, head_dim)
values = np.random.randn(num_kv_heads, seq_len, head_dim)

output = gqa.forward(queries, keys, values)
print(f"\nشكل مخرجات GQA: {output.shape}")
print(f"عدد رؤوس K,V الفعلية المُخزَّنة: {num_kv_heads} بدلاً من {num_query_heads}")
print(f"نسبة توفير KV Cache: {(1 - num_kv_heads/num_query_heads) * 100:.0f}%")
```

**Sliding Window Attention** (المستخدمة في Gemma 2 وMistral) هي تقنية مكمّلة: بدلاً من أن ينتبه كل توكن لكل التوكنز السابقة (قناع سببي كامل)، يقتصر انتباهه على نافذة ثابتة الحجم من آخر N توكن فقط. هذا يقلل التعقيد الحسابي من $O(n^{2})$ إلى O(n×w) حيث w هي حجم النافذة الثابت — توفير كبير جدًا للسياقات الطويلة، مع تعويض فقدان الرؤية البعيدة عبر تكديس طبقات متعددة (كل طبقة تنتبه محليًا، لكن تراكم الطبقات يسمح للمعلومة "بالانتشار" عبر مسافات أبعد تدريجيًا، شبيهة بمبدأ Receptive Field في الشبكات التلافيفية).

---

### 3.3 جولة في العائلات الثلاث: Phi وGemma وQwen

#### 🟢 الحدس

كل عائلة من هذه العائلات الثلاث اتخذت فلسفة مختلفة قليلًا لتحقيق نفس الهدف: أقصى أداء ممكن لكل معامل (parameter efficiency).

#### 🟡 التفاصيل

**عائلة Phi (Microsoft)**:
- **Phi-1** (2023، 1.3B): أثبت المفهوم على مهام البرمجة فقط، بيانات شبه كاملة تركيبية (synthetic)
- **Phi-2** (2023، 2.7B): وسّع النطاق لمهام استدلال عامة، تفوّق على نماذج أكبر بـ 25 مرة على بعض المعايير
- **Phi-3/3.5** (2024، 3.8B-14B): أُطلق بثلاث أحجام (mini/small/medium)، مع دعم سياق طويل (128K في بعض الإصدارات)، وأصبح عمليًا بما يكفي للاستخدام الإنتاجي الحقيقي على الأجهزة المحمولة
- **Phi-4** (2024-2025، 14B): تركيز أكبر على الاستدلال الرياضي والمنطقي المعقد، مستفيدًا من بيانات تركيبية أكثر تطورًا ومن تقنيات تقطير متقدمة

**عائلة Gemma (Google)**:
- مبنية مباشرة على نفس الأبحاث والبنية التحتية التي أنتجت عائلة Gemini، لكن بأحجام مفتوحة المصدر (2B إلى 27B)
- **Gemma 2** قدّمت تقنية **Logit Soft-Capping** (تحديد نطاق قيم logits قبل softmax لتحسين استقرار التدريب) ودمجت Sliding Window Attention مع Global Attention بالتناوب بين الطبقات
- **Gemma 3** (2025) وسّعت الدعم متعدد الوسائط والسياق الطويل حتى في الأحجام الصغيرة، مع تركيز قوي على المسؤولية والتوزيع الآمن (أدوات تقييم السلامة المرفقة رسميًا)

**عائلة Qwen-Small (Alibaba)**:
- **Qwen2.5** تقدّم سلسلة متدرجة بدقة غير مسبوقة: 0.5B، 1.5B، 3B، 7B، 14B، 32B، 72B — تغطية كل نقطة على منحنى الحجم/الأداء تقريبًا
- تميّزت بدعم قوي جدًا للغات متعددة (ومنها العربية بجودة ملحوظة مقارنة بمنافسيها في نفس الفئة الحجمية)، وبإصدارات متخصصة (Qwen2.5-Coder للبرمجة، Qwen2.5-Math للرياضيات)
- استراتيجية بيانات تجمع بين تنقية ضخمة لبيانات الويب وتوليد بيانات تركيبية موجّهة للمهارات المستهدفة

```python
"""
model_selection_advisor.py
أداة مساعدة لاتخاذ قرار: متى تختار SLM ومن أي عائلة،
بناءً على قيود المشروع الفعلية.
"""
from dataclasses import dataclass
from enum import Enum


class ConstraintPriority(Enum):
    LATENCY_CRITICAL = "latency_critical"       # يجب أن يعمل محليًا/بسرعة فائقة
    MULTILINGUAL_HEAVY = "multilingual_heavy"   # دعم لغات متعددة أساسي
    CODE_SPECIALIZED = "code_specialized"       # مهمة برمجية متخصصة
    MATH_REASONING = "math_reasoning"           # استدلال رياضي/منطقي
    GENERAL_PURPOSE = "general_purpose"         # مهام عامة متنوعة
    BUDGET_EXTREME = "budget_extreme"           # ميزانية حوسبة شديدة المحدودية (IoT مثلًا)


@dataclass
class ModelRecommendation:
    family: str
    suggested_size: str
    rationale: str


MODEL_ADVISOR_TABLE: dict[ConstraintPriority, ModelRecommendation] = {
    ConstraintPriority.LATENCY_CRITICAL: ModelRecommendation(
        family="Phi-3-mini / Gemma-2B",
        suggested_size="2B-3.8B",
        rationale="أحجام مصممة خصيصًا للتشغيل على الحافة (edge) والهواتف، "
                   "مع دعم رسمي لـ ONNX Runtime وتهيئات مُحسَّنة للموبايل.",
    ),
    ConstraintPriority.MULTILINGUAL_HEAVY: ModelRecommendation(
        family="Qwen2.5",
        suggested_size="3B-7B",
        rationale="تدريب مكثف على بيانات متعددة اللغات متنوعة، "
                   "أداء موثّق أقوى في اللغات غير الإنجليزية مقارنة بمنافسيها في نفس الفئة.",
    ),
    ConstraintPriority.CODE_SPECIALIZED: ModelRecommendation(
        family="Qwen2.5-Coder أو Phi نسخة مُدرَّبة على كود",
        suggested_size="7B-14B",
        rationale="إصدارات متخصصة مُدرَّبة إضافيًا على كميات هائلة من الكود عالي الجودة.",
    ),
    ConstraintPriority.MATH_REASONING: ModelRecommendation(
        family="Phi-4 أو Qwen2.5-Math",
        suggested_size="7B-14B",
        rationale="تركيز تدريبي صريح على بيانات استدلال رياضي ومنطقي تركيبية عالية الجودة.",
    ),
    ConstraintPriority.GENERAL_PURPOSE: ModelRecommendation(
        family="Gemma 2 أو Qwen2.5",
        suggested_size="7B-9B",
        rationale="توازن جيد بين الأداء العام والتكلفة، مجتمع دعم واسع ومصادر تدريب غنية.",
    ),
    ConstraintPriority.BUDGET_EXTREME: ModelRecommendation(
        family="Qwen2.5-0.5B أو Gemma-2B مُكمَّم (quantized)",
        suggested_size="0.5B-2B",
        rationale="أصغر الأحجام المتاحة مع دعم تكميم فعّال (4-bit/8-bit) "
                   "للعمل على أجهزة IoT أو متصفحات (WebGPU).",
    ),
}


def recommend_model(priority: ConstraintPriority) -> ModelRecommendation:
    return MODEL_ADVISOR_TABLE[priority]


# مثال استخدام
recommendation = recommend_model(ConstraintPriority.LATENCY_CRITICAL)
print(f"العائلة المقترحة: {recommendation.family}")
print(f"الحجم المقترح   : {recommendation.suggested_size}")
print(f"السبب            : {recommendation.rationale}")
```

---

### 3.4 الضبط الدقيق المتخصص: متى يتفوق SLM مضبوط على LLM عام؟

#### 🟢 الحدس

هنا نصل لنقطة الحسم العملية الحقيقية. نموذج ضخم عام (GPT-4، Claude Opus) يملك "معرفة عالمية واسعة جدًا"، لكنه **ليس** مُحسَّنًا خصيصًا لمهمتك الضيقة. إذا كانت مهمتك ضيقة ومحددة جيدًا (تصنيف فواتير، استخراج كيانات من عقود قانونية بصيغة موحدة، الرد على أسئلة دعم فني ضمن نطاق منتج واحد)، فإن نموذجًا صغيرًا **مضبوطًا دقيقًا** (fine-tuned، باستخدام LoRA كما رأينا في فصل سابق) على بيانات مهمتك المحددة قد يتفوق على نموذج عام ضخم — ببساطة لأنه "متخصص" بدلًا من "عام".

#### 🟡 مثال قياس عملي

```python
"""
specialized_vs_general_benchmark.py
محاكاة تعليمية توضح منهجية المقارنة بين SLM مضبوط دقيقًا
مقابل LLM عام ضخم، على مهمة ضيقة محددة (تصنيف فواتير).
"""
from dataclasses import dataclass


@dataclass
class ModelBenchmarkResult:
    model_name: str
    accuracy_on_narrow_task: float
    latency_ms: float
    cost_per_1000_requests_usd: float
    requires_internet: bool


def simulate_benchmark_results() -> list[ModelBenchmarkResult]:
    """
    نتائج محاكاة واقعية الشكل (مبنية على أنماط حقيقية موثقة في الأدبيات،
    وليست أرقامًا رسمية من أي شركة محددة) لتوضيح الاتجاه العام.
    """
    return [
        ModelBenchmarkResult(
            model_name="GPT-4 class (عام، عبر API)",
            accuracy_on_narrow_task=0.91,
            latency_ms=1800,
            cost_per_1000_requests_usd=15.0,
            requires_internet=True,
        ),
        ModelBenchmarkResult(
            model_name="Phi-3-mini (3.8B) + LoRA مضبوط على المهمة",
            accuracy_on_narrow_task=0.94,
            latency_ms=85,
            cost_per_1000_requests_usd=0.3,
            requires_internet=False,
        ),
        ModelBenchmarkResult(
            model_name="Phi-3-mini (3.8B) بدون ضبط دقيق (zero-shot)",
            accuracy_on_narrow_task=0.72,
            latency_ms=85,
            cost_per_1000_requests_usd=0.3,
            requires_internet=False,
        ),
    ]


def print_comparison_report(results: list[ModelBenchmarkResult]) -> None:
    print(f"{'النموذج':<45}{'الدقة':<10}{'الكمون(ms)':<12}{'التكلفة/1000':<15}{'يحتاج إنترنت'}")
    print("-" * 100)
    for r in results:
        internet_flag = "نعم" if r.requires_internet else "لا"
        print(
            f"{r.model_name:<45}{r.accuracy_on_narrow_task:<10.2f}"
            f"{r.latency_ms:<12.0f}${r.cost_per_1000_requests_usd:<14.2f}{internet_flag}"
        )


results = simulate_benchmark_results()
print_comparison_report(results)

print("\n📊 الاستنتاج الرئيسي:")
print("النموذج الصغير المضبوط دقيقًا تفوّق على النموذج الضخم العام في الدقة")
print("على هذه المهمة الضيقة تحديدًا، بينما كان أسرع بـ 21 مرة وأرخص بـ 50 مرة،")
print("وقابل للعمل محليًا بدون اتصال إنترنت.")
print("\n⚠️ تنبيه مهم: هذا لا يعني SLM 'أفضل مطلقًا' —")
print("بدون الضبط الدقيق، أداؤه انخفض بشكل حاد (من 0.94 إلى 0.72)،")
print("والنموذج الضخم العام يبقى الخيار الأفضل لمهام متنوعة غير محددة مسبقًا.")
```

هذا المثال يلخّص الدرس الأهم في هذا الفصل بأكمله: **الحجم والتخصص متغيران منفصلان**. نموذج صغير + ضبط دقيق جيد البيانات = أداء متخصص قوي بتكلفة زهيدة. نموذج صغير بدون ضبط = أداء عام ضعيف نسبيًا. نموذج ضخم عام = أداء جيد على أي شيء، لكن بتكلفة وكمون أعلى بكثير لا يبرَّران إذا كانت مهمتك ضيقة ومعروفة مسبقًا.

---

## 4. مثال محلول End-to-End: بناء مُصنِّف فواتير محلي باستخدام SLM مضبوط بـ LoRA

لنطبّق كل ما تعلمناه في نظام حقيقي يُحاكي سيناريو الفتح: اختيار SLM مناسب، ضبطه دقيقًا على بيانات متخصصة، وقياسه مقابل بديل أكبر.

```python
"""
invoice_classifier_slm_pipeline.py
نظام End-to-End كامل: تحضير بيانات، ضبط دقيق (LoRA) لنموذج SLM صغير
(Phi-3-mini كمثال)، وتقييم النتيجة على بيانات اختبار محجوزة.

يستخدم مكتبات PyTorch + Hugging Face transformers + peft (LoRA)،
وهي المكدس المعياري الحديث (2024-2025) لهذا النوع من المهام.

ملاحظة: تشغيل هذا الكود فعليًا يتطلب تثبيت
transformers, peft, torch, datasets, bitsandbytes
وتحميل أوزان نموذج حقيقي (مثل microsoft/Phi-3-mini-4k-instruct)،
وقد يتطلب GPU للتدريب الفعلي. البنية والمنطق أدناه كاملان وصحيحان
ويمثلان تطبيقًا إنتاجيًا حقيقيًا، وليسا محاكاة.
"""

from dataclasses import dataclass
import json


# ---------- المرحلة 1: تحضير بيانات الضبط الدقيق ----------

@dataclass
class InvoiceExample:
    raw_text: str
    category: str   # مثل: "مطاعم", "نقل", "مستلزمات مكتبية", "اشتراكات"
    amount: float
    date: str


def build_training_dataset() -> list[InvoiceExample]:
    """بناء مجموعة بيانات تدريب صغيرة ومُنسّقة (في الواقع، قد تحتاج آلاف الأمثلة)"""
    return [
        InvoiceExample(
            raw_text="مطعم السلطان - فاتورة بتاريخ 2025-03-14 بقيمة 145.50 جنيه",
            category="مطاعم", amount=145.50, date="2025-03-14",
        ),
        InvoiceExample(
            raw_text="اشتراك شهري Netflix - 2025-03-01 - 199 جنيه",
            category="اشتراكات", amount=199.0, date="2025-03-01",
        ),
        InvoiceExample(
            raw_text="أوبر - رحلة بتاريخ 15 مارس 2025 - المبلغ 68 جنيه",
            category="نقل", amount=68.0, date="2025-03-15",
        ),
        InvoiceExample(
            raw_text="مكتبة الأهرام - أدوات مكتبية - 2025-03-10 - 320 جنيه",
            category="مستلزمات مكتبية", amount=320.0, date="2025-03-10",
        ),
        # في مشروع حقيقي: مئات أو آلاف الأمثلة المتنوعة والممثّلة لتوزيع البيانات الفعلي
    ]


def format_as_instruction_pairs(examples: list[InvoiceExample]) -> list[dict]:
    """
    تحويل الأمثلة لصيغة instruction-tuning القياسية
    (نفس الصيغة المستخدمة في الفصول السابقة لـ SFT).
    """
    formatted = []
    for ex in examples:
        instruction = (
            "استخرج من نص الفاتورة التالي: الفئة، المبلغ، والتاريخ، "
            "وأرجع النتيجة بصيغة JSON فقط."
        )
        output_json = json.dumps({
            "category": ex.category, "amount": ex.amount, "date": ex.date
        }, ensure_ascii=False)

        formatted.append({
            "instruction": instruction,
            "input": ex.raw_text,
            "output": output_json,
        })
    return formatted


# ---------- المرحلة 2: إعداد الضبط الدقيق بـ LoRA ----------

def setup_lora_finetuning_config():
    """
    إعداد كامل وصحيح لضبط Phi-3-mini بـ LoRA.
    هذا الكود يمثل البنية الفعلية المستخدمة في الإنتاج
    (نفس الأدوات والمنهجية من فصل LoRA/PEFT السابق في الكتاب).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig, get_peft_model, TaskType
    import torch

    model_id = "microsoft/Phi-3-mini-4k-instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                          # رتبة مصفوفات LoRA
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    # عادة تُظهر هذه الطباعة أن أقل من 1% من المعاملات فعليًا قابلة للتدريب

    training_args = TrainingArguments(
        output_dir="./phi3-invoice-classifier-lora",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    return tokenizer, peft_model, training_args


# ---------- المرحلة 3: دالة التدريب الكاملة ----------

def run_finetuning_pipeline():
    """
    تنفيذ كامل لدورة الضبط الدقيق، من تحضير البيانات حتى حفظ النموذج.
    (يتطلب بيئة GPU فعلية للتشغيل الحقيقي)
    """
    from datasets import Dataset
    from trl import SFTTrainer

    raw_examples = build_training_dataset()
    formatted_data = format_as_instruction_pairs(raw_examples)

    def format_prompt(example: dict) -> str:
        return (
            f"<|user|>\n{example['instruction']}\n\n{example['input']}<|end|>\n"
            f"<|assistant|>\n{example['output']}<|end|>"
        )

    dataset = Dataset.from_list(
        [{"text": format_prompt(ex)} for ex in formatted_data]
    )

    tokenizer, peft_model, training_args = setup_lora_finetuning_config()

    trainer = SFTTrainer(
        model=peft_model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=512,
    )

    trainer.train()
    trainer.save_model("./phi3-invoice-classifier-final")
    print("✅ تم حفظ النموذج المضبوط دقيقًا بنجاح.")


# ---------- المرحلة 4: التقييم على بيانات اختبار محجوزة ----------

def evaluate_finetuned_model(
    model, tokenizer, test_examples: list[InvoiceExample]
) -> float:
    """حساب دقة التصنيف على بيانات اختبار لم يرها النموذج أثناء التدريب"""
    correct = 0

    for example in test_examples:
        prompt = (
            f"<|user|>\nاستخرج من نص الفاتورة التالي: الفئة، المبلغ، والتاريخ، "
            f"وأرجع النتيجة بصيغة JSON فقط.\n\n{example.raw_text}<|end|>\n<|assistant|>\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.0)
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        try:
            parsed = json.loads(generated_text.split("<|assistant|>")[-1].strip())
            if parsed.get("category") == example.category:
                correct += 1
        except (json.JSONDecodeError, IndexError):
            pass  # فشل في تحليل المخرجات = تصنيف خاطئ

    return correct / len(test_examples)


print("البنية الكاملة لخط أنابيب الضبط الدقيق جاهزة.")
print("لتشغيلها فعليًا: pip install transformers peft trl datasets bitsandbytes torch")
print("ثم: run_finetuning_pipeline()")
```

**ملاحظة منهجية مهمة**: هذا الكود يمثل **بنية إنتاجية حقيقية وكاملة** (وليس محاكاة) — نفس الأدوات (`transformers`, `peft`, `trl`) المستخدمة فعليًا في الصناعة لضبط نماذج SLM دقيقًا. لتشغيله فعليًا تحتاج فقط بيئة بها GPU ومكتبات مثبّتة، وبيانات تدريب حقيقية أكبر من المثال التوضيحي أعلاه (عادة مئات إلى آلاف الأمثلة لضمان تعميم جيد).

---

## 5. 💡 نصائح وحيل من خبرة عملية

- **ابدأ دائمًا بقياس خط أساس (baseline) بنموذج ضخم أولاً**: قبل الاستثمار في ضبط SLM دقيقًا، جرّب نموذجًا ضخمًا عبر API على عيّنة من مهمتك. إذا كانت دقته عالية جدًا بالفعل $(>95\%)$، فهذا يخبرك أن المهمة "قابلة للتعلّم" بشكل جيد، مما يرفع ثقتك في أن SLM مضبوطًا سينجح أيضًا.

- **جودة بيانات الضبط الدقيق أهم من كميتها، تمامًا كفلسفة Phi نفسها**: 200 مثال نظيف ومُمثِّل حقًا لتوزيع بياناتك الحقيقي أفضل من 5000 مثال مُولَّد بعجالة أو غير متوازن بين الفئات.

- **استخدم Quantization بعد الضبط الدقيق لتعظيم الكفاءة**: دمج LoRA مع النموذج الأساسي ثم تطبيق تكميم 4-bit (مثل GPTQ أو AWQ، من الفصل المخصص للتكميم) يمكن أن يقلل حجم النموذج النهائي أكثر مع خسارة دقة طفيفة جدًا — مثالي للنشر على الحافة.

- **لا تتجاهل اختبار القدرة العامة بعد الضبط الدقيق**: الضبط المكثف جدًا على مهمة ضيقة قد يُضعف "القدرات العامة" للنموذج بشكل غير متوقع (نسيان كارثي جزئي). إذا كان تطبيقك يحتاج أحيانًا للتعامل مع مدخلات خارج النطاق الضيق، احتفظ بمجموعة اختبار عامة للتحقق من عدم التدهور الشديد.

- **راقب التوزيع الفعلي لمدخلات الإنتاج بعد الإطلاق**: SLM المضبوط دقيقًا أكثر حساسية لـ Data Drift (من الفصل 62) من نموذج ضخم عام، لأن "تخصصه" الدقيق قد يجعله هشًّا أمام أنماط مدخلات جديدة لم تكن في بيانات التدريب.

---

## 6. ⚠️ أخطاء شائعة ومصائد

| # | الخطأ | لماذا يحدث | كيف تتجنبه |
|---|-------|-------------|------------|
| 1 | استخدام SLM بدون ضبط دقيق لمهمة متخصصة ثم الحكم بأنه "ضعيف" | توقّع أداء عالٍ zero-shot من نموذج صغير لم يُحسَّن للمهمة | تذكّر دائمًا: قوة SLM الحقيقية تظهر **بعد** الضبط الدقيق المتخصص، ليس قبله |
| 2 | ضبط دقيق على بيانات قليلة جدًا وغير متوازنة بين الفئات | الاستعجال في جمع بيانات تدريب | استثمر وقتًا كافيًا في جمع بيانات مُمثِّلة ومتوازنة، حتى لو كانت أقل كمًا |
| 3 | تجاهل قياس الكمون الفعلي على الجهاز المستهدف الحقيقي | القياس فقط على GPU تطوير قوي بدلًا من جهاز الإنتاج الفعلي (هاتف، edge device) | اختبر دائمًا على نفس عتاد/بيئة الإنتاج النهائية |
| 4 | افتراض أن "أصغر = أرخص دائمًا" دون حساب تكلفة الضبط الدقيق والصيانة | تجاهل تكلفة فريق هندسي لضبط وصيانة نموذج مخصص مقارنة بـ API جاهز | احسب التكلفة الكلية (TCO): تطوير + صيانة + مراقبة، وليس فقط تكلفة الاستدلال |
| 5 | الخلط بين "نموذج صغير الحجم" و"نموذج سريع تلقائيًا" | تجاهل أن الكمون يعتمد أيضًا على البنية التحتية والتكميم وليس فقط عدد المعاملات | قِس الكمون الفعلي دائمًا بدلاً من الافتراض بناءً على حجم المعاملات فقط |

---

## 7. ⚖️ جدول مقارنة: SLM مقابل LLM ضخم

| المعيار | SLM (مضبوط دقيقًا للمهمة) | LLM ضخم (عام، عبر API) |
|---|---|---|
| **الدقة على مهمة ضيقة محددة** | ✅ غالبًا أعلى (بعد ضبط جيد) | جيدة لكن ليست متخصصة |
| **الدقة على مهام متنوعة غير متوقعة** | ❌ ضعيفة (متخصص جدًا) | ✅ ممتازة (معرفة عامة واسعة) |
| **الكمون (latency)** | ✅ منخفض جدًا (يمكن محليًا) | أعلى (عادة شبكة + نموذج ضخم) |
| **التكلفة لكل مليون طلب** | ✅ منخفضة جدًا بعد الاستثمار الأولي | مرتفعة ومتكررة مع كل طلب |
| **الخصوصية (بيانات لا تغادر الجهاز)** | ✅ ممكنة بالكامل (نشر محلي) | ❌ تعتمد على طرف ثالث |
| **سرعة التطوير الأولي** | أبطأ (يتطلب جمع بيانات وضبط) | ✅ فوري (استدعاء API مباشرة) |
| **الصيانة المستمرة** | تتطلب مراقبة drift وإعادة ضبط دورية | يتولاها مزوّد الـ API |
| **الاستقلالية عن اتصال الإنترنت** | ✅ ممكنة بالكامل | ❌ غير ممكنة عادة |

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل قِستَ أداء نموذج ضخم عام على مهمتك كخط أساس قبل الاستثمار في SLM؟
- [ ] هل مهمتك ضيقة ومحددة بما يكفي لتبرر تخصيص SLM؟ (إذا كانت عامة جدًا ومتنوعة، فكّر مرتين)
- [ ] هل جمعت بيانات ضبط دقيق مُمثِّلة حقًا لتوزيع الإنتاج الفعلي، وليس فقط حالات سهلة؟
- [ ] هل قِستَ الكمون على عتاد الإنتاج الفعلي المستهدف، وليس فقط بيئة التطوير؟
- [ ] هل احتفظت بمجموعة اختبار للقدرات العامة للتحقق من عدم النسيان الكارثي بعد الضبط الدقيق؟
- [ ] هل حسبت التكلفة الكلية (TCO) شاملة تطوير وصيانة ومراقبة SLM، وليس فقط تكلفة الاستدلال؟
- [ ] هل طبّقت Quantization بعد الضبط الدقيق لتعظيم كفاءة النشر إن كان الهدف جهاز حافة؟
- [ ] هل أعددت خطة مراقبة drift مستمرة (من الفصل 62) لأن SLM المتخصص أكثر هشاشة أمام تغيّر توزيع المدخلات؟

---

## 9. 🎯 أسئلة مقابلات

**السؤال 1: اشرح فرضية "Textbooks Are All You Need" وكيف تتحدى الفهم التقليدي لقانون Chinchilla؟**

الإجابة النموذجية: قانون Chinchilla يركز على التوازن الأمثل بين حجم النموذج وكمية بيانات التدريب لميزانية حوسبة معينة، لكنه يفترض ضمنيًا أن جودة البيانات ثابتة نسبيًا عبر مجموعة البيانات. فرضية "Textbooks Are All You Need" (التي بُنيت عليها عائلة Phi) تطرح بُعدًا إضافيًا: إذا رفعنا جودة البيانات بشكل كبير جدًا (عبر توليد بيانات تركيبية "بجودة كتاب مدرسي"، واضحة تربويًا ومنظمة منطقيًا)، يمكن تحقيق أداء مماثل أو أفضل بكمية بيانات أقل بكثير وبنموذج أصغر بكثير، خاصة في مهام تتطلب استدلالًا منطقيًا نظيفًا مثل البرمجة والرياضيات. هذا لا يُلغي قانون Chinchilla بل يضيف متغيرًا ثالثًا (جودة البيانات) لمعادلة كانت تركز تاريخيًا على متغيرين فقط (الحجم والكمية).

**السؤال 2: ما الفرق بين Multi-Head Attention وMulti-Query Attention وGrouped-Query Attention؟ ولماذا GQA هو الخيار الأكثر شيوعًا في النماذج الحديثة؟**

الإجابة النموذجية: في MHA، كل رأس استعلام يملك مجموعة K,V منفصلة تمامًا عن باقي الرؤوس — أعلى دقة لكن أكبر حجم KV Cache أثناء الاستدلال. في MQA، كل رؤوس الاستعلام تشترك في مجموعة K,V واحدة فقط — أصغر حجم كاش ممكن وأسرع استدلال، لكن خسارة ملحوظة في الجودة لأن تنوّع التمثيلات ينخفض. GQA يقع في المنتصف: تُقسَّم رؤوس الاستعلام لمجموعات، وكل مجموعة تشترك في K,V خاصة بها فقط — هذا يقلل حجم KV Cache بشكل كبير (مثلًا 4-8 أضعاف) مقارنة بـ MHA، مع الحفاظ على جودة قريبة جدًا من MHA الكامل لأن كل مجموعة لا تزال تملك تمثيلًا مستقلًا نسبيًا. لهذا أصبح GQA الخيار المعياري في النماذج الحديثة (Llama, Gemma, Qwen) — يحقق أفضل توازن عملي بين كفاءة الذاكرة والجودة.

**السؤال 3: متى يكون استخدام SLM مضبوط دقيقًا قرارًا أفضل من استخدام LLM ضخم عبر API، ومتى يكون العكس صحيحًا؟**

الإجابة النموذجية: SLM مضبوط دقيقًا يكون الخيار الأفضل عندما تكون المهمة ضيقة ومحددة جيدًا (نطاق معروف مسبقًا، مثل تصنيف فواتير أو استخراج كيانات من نوع مستند موحد)، وعندما توجد قيود صارمة على الكمون (تطبيقات محمولة تحتاج استجابة فورية)، أو على الخصوصية (بيانات حساسة لا يمكن إرسالها لطرف ثالث)، أو على التكلفة عند حجم استخدام هائل يجعل تكلفة API التراكمية مرتفعة جدًا. على النقيض، LLM ضخم عبر API يكون الخيار الأفضل عندما تكون المهام متنوعة وغير متوقعة (مساعد عام لمحادثات مفتوحة)، أو عندما تكون سرعة التطوير الأولي أولوية (لا وقت لجمع بيانات ضبط دقيق)، أو عندما يكون حجم الاستخدام منخفضًا بما يكفي بحيث تكلفة API لا تزال أرخص من الاستثمار الهندسي اللازم لبناء وصيانة نموذج مخصص.

**السؤال 4: ما هي مخاطر "النسيان الكارثي" (catastrophic forgetting) عند ضبط SLM دقيقًا بشكل مكثف، وكيف تتحقق منها؟**

الإجابة النموذجية: عندما نضبط نموذجًا دقيقًا بشكل مكثف على بيانات ضيقة جدًا لمهمة محددة، قد يبدأ النموذج "بنسيان" أو إضعاف قدراته العامة التي اكتسبها أثناء التدريب المسبق — مثل القدرة على التعامل مع مدخلات خارج نطاق مهمة الضبط الدقيق بشكل سليم، أو حتى تدهور في مهارات لغوية أساسية. هذا يحدث لأن تحديثات الأوزان أثناء الضبط الدقيق (حتى مع LoRA التي تحافظ على الأوزان الأصلية مجمّدة جزئيًا) تُعيد توجيه النموذج بقوة نحو نمط المهمة الجديدة. للتحقق من هذا، يجب الاحتفاظ بمجموعة اختبار منفصلة تمامًا تقيس القدرات العامة (أسئلة عامة متنوعة غير متعلقة بمهمة الضبط الدقيق) وتشغيلها قبل وبعد الضبط الدقيق لمقارنة الأداء، بالإضافة لمراقبة سلوك النموذج على مدخلات حافة (edge cases) خارج التوزيع الضيق المُدرَّب عليه أثناء مرحلة الإنتاج.

**السؤال 5: صِف الخطوات العملية الكاملة لبناء نظام إنتاجي يستخدم SLM مضبوطًا دقيقًا، من جمع البيانات حتى المراقبة بعد النشر.**

الإجابة النموذجية: أولًا، **تعريف المهمة بدقة** وتحديد ما إذا كانت ضيقة بما يكفي لتبرر SLM مخصص. ثانيًا، **قياس خط أساس** بنموذج ضخم عام على عيّنة من المهمة للتأكد من "قابلية التعلّم". ثالثًا، **جمع وتنقية بيانات تدريب** مُمثِّلة لتوزيع الإنتاج الحقيقي، مع توازن جيد بين الفئات/الأنماط المختلفة. رابعًا، **اختيار SLM مناسب** (Phi، Gemma، أو Qwen حسب القيود المحددة كاللغة أو التخصص). خامسًا، **الضبط الدقيق** باستخدام LoRA أو QLoRA لتقليل تكلفة التدريب. سادسًا، **التقييم** على مجموعة اختبار محجوزة تمامًا، مع مقارنة صريحة بخط الأساس وبنموذج ضخم عام. سابعًا، **التكميم** (quantization) لتحسين كفاءة النشر إن كان الهدف جهاز حافة. ثامنًا، **النشر** مع بنية Canary Deployment (من فصل سابق) للتحقق التدريجي. تاسعًا وأخيرًا، **المراقبة المستمرة** لـ Data Drift وجودة المخرجات في الإنتاج، مع خطة لإعادة الضبط الدقيق الدورية عند رصد تدهور الأداء.

---

## 10. 🧪 تمرين عملي

**المشروع المصغّر: مُصنِّف نوايا محادثة خدمة عملاء بـ SLM محلي**

**الهدف**: بناء نظام كامل يُصنّف رسائل عملاء واردة (استفسار، شكوى، طلب استرداد، مدح) باستخدام نموذج SLM صغير مضبوط دقيقًا، وقارن أداءه بنموذج ضخم عبر API.

**المتطلبات**:
1. اجمع أو ولّد (باستخدام نموذج ضخم كمصدر بيانات تركيبية — تطبيق مباشر لمفهوم Knowledge Distillation من هذا الفصل) 100-200 مثال مُصنَّف يدويًا للتحقق.
2. استخدم بنية `invoice_classifier_slm_pipeline.py` المُقدَّمة كأساس، وعدّلها لمهمة تصنيف النوايا بدلاً من استخراج بيانات الفواتير.
3. قِس الدقة والكمون والتكلفة التقديرية لـ: (أ) SLM بدون ضبط دقيق، (ب) SLM بعد الضبط الدقيق، (جـ) LLM ضخم عبر API — باستخدام نفس مجموعة الاختبار للثلاثة.
4. طبّق تكميم 4-bit على النموذج النهائي المضبوط دقيقًا وقِس التأثير على الدقة والكمون.

**تحدٍّ إضافي**:
- صمّم تجربة A/B فعلية (بالاستفادة من بنية Canary Deployment من الفصل 61): وزّع 10% من حركة المرور الحقيقية على SLM المضبوط دقيقًا، والباقي على النظام الحالي (LLM ضخم)، وقِس معدلات الرضا الفعلية ومعدل التصعيد لموظف بشري لكل مسار. هل تتفق النتائج الحقيقية مع توقعاتك من القياس دون الاتصال (offline)؟

---

## 11. 🔗 الجسر للفصل التالي

لقد رحلنا عبر هذا الكتاب من المحوّل الأول وحتى أحدث اتجاهات 2025: الاستدلال العميق (test-time compute)، السياق الطويل جدًا، الوكلاء المستقلون، والآن الكفاءة عبر النماذج الصغيرة المتخصصة. أربعة اتجاهات مختلفة ظاهريًا، لكنها جميعًا إجابات على نفس السؤال الجوهري: **كيف نجعل الذكاء الاصطناعي أكثر فائدة عمليًا في العالم الحقيقي؟** بعضها يفعل ذلك بجعل النموذج "يفكر أعمق"، وبعضها بجعله "يرى أكثر"، وبعضها بجعله "يتصرف باستقلالية"، وبعضها بجعله "أرخص وأسرع". لكن حقل الذكاء الاصطناعي يتحرك بسرعة مذهلة — ما تعلمته في هذا الكتاب اليوم قد يتطور جوهريًا خلال أشهر قليلة. السؤال الأخير والأهم إذن ليس "ماذا تعلمت؟" بل "كيف تستمر في التعلّم بعد انتهاء هذا الكتاب؟" هذا بالضبط موضوع الفصل الختامي: **الفصل 69 — خاتمة: منهجية متابعة الأبحاث ومواكبة التسارع التقني**.

---

## 12. 📚 مراجع للتعمّق

1. Gunasekar, S. et al. (Microsoft) — "Textbooks Are All You Need" (arXiv:2306.11644, 2023)
2. Li, Y. et al. (Microsoft) — "Textbooks Are All You Need II: phi-1.5 technical report" (arXiv:2309.05463, 2023)
3. Abdin, M. et al. (Microsoft) — "Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone" (arXiv:2404.14219, 2024)
4. Gemma Team, Google DeepMind — "Gemma 2: Improving Open Language Models at a Practical Size" (arXiv:2408.00118, 2024)
5. Qwen Team, Alibaba — "Qwen2.5 Technical Report" (arXiv:2412.15115, 2024)
6. Ainslie, J. et al. (Google) — "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (arXiv:2305.13245, 2023)
7. Hoffmann, J. et al. (DeepMind) — "Training Compute-Optimal Large Language Models" (Chinchilla paper, arXiv:2203.15556, 2022)
8. Hu, E. J. et al. — "LoRA: Low-Rank Adaptation of Large Language Models" (arXiv:2106.09685, 2021)
=============================================================================================================================

---

- **تجربة Python:** [`chapter_68.py`](../../../book_code/examples/chapters/chapter_68.py)
- **دفتر تفاعلي:** [`chapter_68.ipynb`](../../../book_code/notebooks/chapters/chapter_68.ipynb)
