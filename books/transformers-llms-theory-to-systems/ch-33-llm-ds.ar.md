## الفصل 33: التخصيص السريع (Adapters وLoRA) كنمط بناء — كيف تخدم مئة عميل بنموذج واحد

## افتتاحية: حكاية الخياط الذي صنع بدلة واحدة ومئة ربطة عنق

في شارع تجاري، كان هناك خياط اسمه “أنيس”. جاءه مئة عميل، كل واحد يريد بدلة **تناسبه هو**: لون مختلف، قصة مختلفة، مناسبة مختلفة. جلس أنيس يفكر: هل يصنع مئة بدلة من الصفر؟ هذا سيستغرق سنوات. أم يصنع **بدلة أساسية واحدة**، ممتازة، ثم لكل عميل يضيف **لمسة صغيرة**: ربطة عنق، وشاح، جيب مختلف، زر مختلف؟

اختار الثاني. صنع بدلة أساسية واحدة، عالية الجودة. ثم لكل عميل، أضاف **قطعة صغيرة** (ربطة عنق، وشاح) تكفي لتغيير “الهوية” دون تغيير “البدلة”. النتيجة: مئة عميل راضون، وتكلفة **بدلة واحدة** + مئة قطعة صغيرة. لم يكن أقل مهارة. كان فقط **أذكى**.

هذا هو **LoRA كنمط بناء**. في الفصل السادس عشر، تعلمنا LoRA كتقنية **ضبط**. في هذا الفصل، نراها كـ**نمط معماري**: نموذج أساسي واحد (البدلة)، ومئات المحولات (ربطات العنق)، كل واحد لعميل أو مهمة. النتيجة: **خدمة متعددة** (multi-tenancy) بكفاءة، بدلًا من نسخة كاملة لكل عميل.

لكن، كما سنرى، هذا النمط ليس مجرد “تحميل محولات”. إنه **هندسة**: كيف تدير الذاكرة؟ كيف توجه الطلبات؟ كيف تدمج محولات متعددة؟ كيف تتعامل مع التحديثات؟ هذا الفصل هو دليل الخياط الذي يخدم مئة عميل، دون أن يفقد عقله.

## 33.1 لماذا LoRA كنمط بناء؟

### 33.1.1 المشكلة: نموذج لكل عميل

تخيل شركة تخدم 100 عميل، كل واحد يريد نموذجًا مضبوطًا على بياناته. الخيارات التقليدية:

| الخيار | الذاكرة | التكلفة | المرونة |
| --- | --- | --- | --- |
| **100 نموذج كامل** | $100 \times 7GB = 700GB$ | \$50K+/شهر | عالية (كل عميل مستقل) |
| **نموذج واحد مشترك** | 7GB | \$500/شهر | منخفضة (لا تخصيص) |
| **نموذج أساسي + 100 LoRA** | $7GB + 100 \times 50MB = 12GB$ | \$2K/شهر | عالية (كل عميل له LoRA) |

> **الفرق**: 700GB مقابل 12GB. 58× أقل ذاكرة. وتكلفة أقل بـ 25×. هذا ليس تحسينًا. إنه **تغيير في قواعد اللعبة**.

### 33.1.2 لماذا يعمل هذا؟

لأن LoRA **صغيرة** (عادة 1–100MB)، ويمكن **تحميلها وتبديلها** بسرعة. النموذج الأساسي يبقى في الذاكرة، والمحولات تُحمّل عند الطلب. هذا يسمح بخدمة **مئات العملاء** على نفس GPU.

> **تشبيه**: النموذج الأساسي هو “المطبخ”. كل LoRA هو “وصفة”. لا تحتاج إلى مطبخ لكل وصفة. تحتاج إلى مطبخ واحد، وكتاب وصفات.

### 33.1.3 متى لا تستخدم هذا النمط؟

1. **العملاء متباعدون جدًا**: إذا كان كل عميل يحتاج إلى **لغة مختلفة** أو **مجال مختلف تمامًا**، فقد يكون LoRA غير كافٍ. تحتاج إلى نموذج أساسي مختلف.
2. **العملاء قليلون**: إذا كان لديك 3 عملاء، فقد يكون 3 نماذج كاملة أبسط.
3. **الأداء الحرج**: إذا كان زمن الاستجابة حرجًا، فتبديل المحولات قد يضيف تأخيرًا (وإن كان صغيرًا).
4. **العملاء يحتاجون إلى تخصيص عميق**: LoRA يعدل **السلوك**، لكنه لا يضيف **معرفة جديدة**. إذا كان العميل يحتاج إلى معرفة جديدة، فـ RAG أو Fine-tuning كامل قد يكون ضروريًا.

## 33.2 المعمارية: كيف تخدم عدة LoRAs على نموذج واحد؟

### 33.2.1 الخيارات الثلاثة

| النمط | الوصف | متى تختاره |
| --- | --- | --- |
| **Adapter Serving** | تحميل LoRA عند الطلب، وتبديلها | عدد قليل من المحولات، أو تبديل نادر |
| **Multi-LoRA Serving** | تحميل عدة LoRAs في نفس الوقت، وتوجيه الطلبات | عدد كبير من المحولات، تبديل متكرر |
| **Merged** | دمج LoRA في النموذج الأساسي | محول واحد فقط، أو أداء أقصى |

> **نصيحة 2026**: **Multi-LoRA Serving** هو الافتراضي للإنتاج. محركات مثل vLLM وSGLang تدعمه أصليًا. لا تبنِ حلًا يدويًا إلا إذا كنت تختبر شيئًا محددًا.

### 33.2.2 كيف يعمل Multi-LoRA Serving؟

````text
طلب من العميل A
    ↓
[Router] ← يعرف أي LoRA لكل عميل
    ↓
[Base Model + LoRA A] ← النموذج الأساسي في الذاكرة، LoRA A محمّل
    ↓
إجابة
````

عندما يأتي طلب من العميل B، يبدل الـ Router إلى LoRA B. النموذج الأساسي لا يتغير. فقط المحول يتغير.

### 33.2.3 كود: Multi-LoRA بسيط (بدون vLLM)

````python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

class MultiLoRAServer:
    def __init__(self, base_model_name: str, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, torch_dtype=torch.bfloat16, device_map=device
        )
        self.adapters = {}  # name -> PeftModel

    def load_adapter(self, name: str, adapter_path: str):
        """تحميل LoRA وتخزينها."""
        if name in self.adapters:
            return
        model = PeftModel.from_pretrained(
            self.base_model, adapter_path, adapter_name=name
        )
        self.adapters[name] = model
        print(f"Loaded adapter: {name}")

    def switch_adapter(self, name: str):
        """تبديل المحول النشط."""
        if name not in self.adapters:
            raise ValueError(f"Adapter {name} not loaded")
        self.base_model.set_adapter(name)

    def generate(self, prompt: str, adapter_name: str, **kwargs):
        """توليد باستخدام محول محدد."""
        if adapter_name not in self.adapters:
            self.load_adapter(adapter_name, f"./adapters/{adapter_name}")

        self.switch_adapter(adapter_name)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.base_model.generate(**inputs, **kwargs)

        return self.tokenizer.decode(output[0], skip_special_tokens=True)

# مثال
server = MultiLoRAServer("Qwen/Qwen2.5-1.5B")
server.load_adapter("customer_a", "./adapters/customer_a")
server.load_adapter("customer_b", "./adapters/customer_b")

print(server.generate("مرحبًا، كيف حالك؟", adapter_name="customer_a"))
print(server.generate("مرحبًا، كيف حالك؟", adapter_name="customer_b"))
````

> **تحذير**: هذا الكود **تعليمي**. في الإنتاج، تحتاج إلى: - **إدارة الذاكرة**: تحميل/إفراغ المحولات ديناميكيًا (LRU cache). - **التزامن**: عدة طلبات في نفس الوقت، بمحولات مختلفة. - **Batching**: تجميع الطلبات التي تستخدم نفس المحول. - **المراقبة**: تتبع أي محول يُستخدم، وكم مرة.

> **نصيحة**: استخدم **vLLM**، الذي يدعم كل هذا. لا تبنِ حلًا يدويًا إلا للتعلم.

## 33.3 vLLM مع Multi-LoRA: الطريقة الصحيحة

### 33.3.1 تشغيل vLLM مع Multi-LoRA

````bash
# تشغيل vLLM مع دعم multi-LoRA
vllm serve Qwen/Qwen2.5-1.5B \
    --enable-lora \
    --lora-modules customer_a=./adapters/customer_a customer_b=./adapters/customer_b \
    --max-loras 4 \
    --max-lora-rank 16 \
    --gpu-memory-utilization 0.9
````

**المعاملات**:

- `--enable-lora`: تفعيل دعم LoRA.
- `--lora-modules`: قائمة المحولات (اسم=مسار).
- `--max-loras`: أقصى عدد محولات نشطة في نفس الوقت (في الذاكرة).
- `--max-lora-rank`: أقصى رتبة LoRA (لتحسين الذاكرة).

### 33.3.2 استخدام API

````python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

# استخدم LoRA محدد عبر model
response = client.chat.completions.create(
    model="customer_a",  # اسم LoRA
    messages=[{"role": "user", "content": "مرحبًا"}],
)
print(response.choices[0].message.content)
````

> **نصيحة**: vLLM يتعامل مع **كل شيء**: تحميل المحولات، التبديل، التجميع، الذاكرة. أنت فقط تمرر اسم المحول في `model`. هذا هو النمط القياسي في 2026.

### 33.3.3 كيف يدير vLLM الذاكرة؟

vLLM يستخدم **LRU cache** للمحولات:

- `--max-loras`: أقصى عدد محولات في الذاكرة (مثلًا 4).
- عندما يأتي طلب لمحول غير محمّل، يُحمّل. إذا امتلأ الـ cache، يُفرغ أقدم محول (LRU).
- النتيجة: يمكنك خدمة **مئات** المحولات، مع **4 فقط** في الذاكرة في أي وقت.

> **تحذير**: إذا كان `--max-loras` صغيرًا جدًا، فسيتكرر تحميل/إفراغ المحولات، مما يزيد زمن الاستجابة. إذا كان كبيرًا جدًا، فستستهلك الذاكرة. جرّب `4`–`8`، وقس.

## 33.4 تركيب المحولات (Adapter Composition): أكثر من مجرد تبديل

### 33.4.1 لماذا التركيب؟

أحيانًا، لا تريد **تبديل** المحولات، بل **دمجها**. مثال: عميل يريد LoRA “العربية” + LoRA “الأسلوب الرسمي”. كيف تجمع بينهما؟

### 33.4.2 طرق التركيب

| الطريقة | الوصف | متى تستخدمها |
| --- | --- | --- |
| **Sequential** | تطبيق LoRA A، ثم LoRA B | مهام متسلسلة (ترجمة ثم تلخيص) |
| **Weighted Sum** | دمج أوزان LoRA بأوزان | مهارات متعددة (عربية + رسمي) |
| **Stacking** | تكديس LoRAs في طبقات مختلفة | تخصيص معقد |
| **Mixture of Adapters** | Router يختار LoRA لكل رمز | تخصيص ديناميكي |

### 33.4.3 كود: Weighted Sum of LoRAs

````python
def weighted_sum_loras(base_model, lora_paths: list[str], weights: list[float]):
    """
    دمج عدة LoRAs بأوزان محددة.
    """
    from peft import PeftModel
    import torch

    base_sd = base_model.state_dict()
    merged = {k: v.clone() for k, v in base_sd.items()}

    for path, w in zip(lora_paths, weights):
        lora = PeftModel.from_pretrained(base_model, path)
        lora_sd = lora.state_dict()

        for k in lora_sd:
            if "lora_A" in k or "lora_B" in k:
                # أوزان LoRA: أضف المساهمة المرجحة
                if k in merged:
                    merged[k] = merged[k] + w * lora_sd[k]
                else:
                    merged[k] = w * lora_sd[k]

    merged_model = AutoModelForCausalLM.from_pretrained(base_model.config._name_or_path)
    merged_model.load_state_dict(merged)
    return merged_model
````

> **تحذير**: دمج LoRA **ليس** مجرد جمع الأوزان. LoRA تعدل **المصفوفات**، والدمج الصحيح يتطلب فهم كيفية تفاعل `lora_A` و`lora_B`. استخدم `mergekit` أو `peft`، التي تتعامل مع ذلك بشكل صحيح.

### 33.4.4 كود: Stacking (تكديس LoRAs)

````python
from peft import PeftModel

def stack_loras(base_model, lora_paths: list[str]):
    """
    تكديس LoRAs: كل واحد يعدل النموذج بشكل متسلسل.
    """
    model = base_model
    for path in lora_paths:
        model = PeftModel.from_pretrained(model, path)
    return model
````

> **نصيحة**: Stacking يعمل بشكل أفضل عندما تكون LoRAs **متوافقة** (نفس النموذج الأساسي، نفس `target_modules`). إذا كانت مختلفة، فقد يحدث تداخل.

## 33.5 التوجيه (Routing): كيف نعرف أي LoRA نستخدم؟

### 33.5.1 الأنماط

| النمط | الوصف | متى تستخدمه |
| --- | --- | --- |
| **Static** | لكل عميل LoRA ثابت | عملاء معروفون |
| **Dynamic (Classifier)** | نموذج صغير يصنف الطلب $\to LoRA$ | مهام متعددة، بدون معرفة العميل |
| **Semantic** | تشابه الطلب مع وصف LoRA | LoRAs كثيرة، بدون تصنيف مسبق |
| **Hierarchical** | Router أولي، ثم Router ثانوي | مئات LoRAs |

### 33.5.2 كود: Router بسيط

````python
class LoRARouter:
    def __init__(self, adapter_descriptions: dict[str, str], embedder):
        """
        adapter_descriptions: {name: description}
        embedder: نموذج تضمين
        """
        self.names = list(adapter_descriptions.keys())
        self.descriptions = list(adapter_descriptions.values())
        self.embeddings = embedder.encode(self.descriptions, normalize_embeddings=True)
        self.embedder = embedder

    def route(self, query: str) -> str:
        """يختار LoRA بناءً على تشابه الطلب مع الوصف."""
        query_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ query_emb
        best_idx = scores.argmax()
        return self.names[best_idx]

# مثال
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("intfloat/multilingual-e5-small")

router = LoRARouter(
    {
        "math": "أسئلة رياضية، حسابات، معادلات",
        "code": "برمجة، كود، خوارزميات",
        "arabic": "أسئلة بالعربية الفصحى",
        "customer_a": "أسئلة عن منتجات شركة A",
    },
    embedder,
)

print(router.route("كيف أحل معادلة من الدرجة الثانية؟"))  # math
print(router.route("اكتب دالة بايثون لجمع رقمين"))  # code
````

> **نصيحة**: Router بالتشابه **بسيط**، لكنه قد يخطئ. إذا كانت LoRAs كثيرة (100+)، فاستخدم **تصنيفًا هرميًا** (فئة أولى، ثم LoRA داخل الفئة). أو استخدم **LLM** كـ router (أغلى، لكن أدق).

## 33.6 إدارة المحولات: التحديات العملية

### 33.6.1 التحديات

| التحدي | الوصف | الحل |
| --- | --- | --- |
| **تحميل/إفراغ** | تحميل LoRA يستغرق وقتًا | LRU cache، تحميل مسبق للمحولات الشائعة |
| **التزامن** | عدة طلبات بمحولات مختلفة | batching حسب المحول |
| **التحديث** | تحديث LoRA دون توقف | hot-swap، إصدارات |
| **المراقبة** | أي LoRA يُستخدم؟ | تسجيل كل طلب |
| **الأمان** | عزل العملاء | تحقق من الصلاحيات |

### 33.6.2 كود: LRU Cache للمحولات

````python
from collections import OrderedDict
import torch

class LoRACache:
    def __init__(self, max_size: int = 4):
        self.max_size = max_size
        self.cache = OrderedDict()  # name -> PeftModel

    def get(self, name: str):
        if name in self.cache:
            self.cache.move_to_end(name)  # اجعله الأحدث
            return self.cache[name]
        return None

    def put(self, name: str, model):
        if name in self.cache:
            self.cache.move_to_end(name)
        else:
            if len(self.cache) >= self.max_size:
                # أفرغ الأقدم (LRU)
                oldest, _ = self.cache.popitem(last=False)
                print(f"Evicted: {oldest}")
            self.cache[name] = model

    def __contains__(self, name):
        return name in self.cache
````

> **نصيحة**: vLLM يستخدم LRU cache داخليًا. لا تحتاج إلى كتابته بنفسك. لكن فهمه يساعدك على ضبط `--max-loras`.

## 33.7 التخصيص للعربية: تحديات خاصة

### 33.7.1 لماذا العربية صعبة في Multi-LoRA؟

1. **قلة البيانات**: LoRA يحتاج إلى بيانات كافية. إذا كان العميل عربيًا، فقد تكون بياناته قليلة.
2. **اللهجات**: كل عميل قد يستخدم لهجة مختلفة. LoRA واحد قد لا يكفي.
3. **التقييم**: لا توجد معايير عربية موحدة. تحتاج إلى تقييم مخصص لكل عميل.
4. **الخط**: إذا كان التطبيق يشمل OCR، فـ LoRA قد لا يكفي. تحتاج إلى Vision Encoder.

### 33.7.2 نصائح للعربية

1. **استخدم نموذجًا أساسيًا عربيًا** (مثل `Qwen2.5-1.5B` أو `Aya-23-8B`). لا تستخدم نموذجًا إنجليزيًا وتتوقع أن LoRA ستحل المشكلة.
2. **درّب LoRA على بيانات كل عميل**، مع **تطبيع موحد** (نفس التطبيع للجميع).
3. **قيّم على بيانات كل عميل**، وليس على معيار عام.
4. **فكر في LoRA متعدد اللهجات** (واحد للفصحى، وآخر للخليجي، وهكذا).

## 33.8 الأخطاء الشائعة: القائمة السوداء

### 1. تحميل كل LoRAs في الذاكرة

**العرض**: OOM عند 100 عميل.

**الحل**: استخدم LRU cache، أو vLLM مع `--max-loras`.

### 2. عدم استخدام `adapter_name`

**العرض**: كل المحولات تتداخل، والنموذج يتصرف بشكل غريب.

**الحل**: استخدم `adapter_name` في `PeftModel`، و`set_adapter` للتبديل.

### 3. دمج LoRAs كأنها أوزان كاملة

**العرض**: نتائج غير صحيحة.

**الحل**: استخدم `mergekit` أو `peft`، التي تتعامل مع LoRA بشكل صحيح.

### 4. Router بسيط جدًا

**العرض**: يختار LoRA خاطئ، والجودة تنهار.

**الحل**: استخدم router أدق (LLM، أو تصنيف هرمي).

### 5. عدم عزل العملاء

**العرض**: عميل A يرى بيانات عميل B.

**الحل**: تحقق من الصلاحيات، وعزل المحولات.

### 6. عدم مراقبة استخدام المحولات

**العرض**: لا تعرف أي LoRA يُستخدم، ولا أيها بطيء.

**الحل**: سجّل كل طلب (اسم LoRA، الزمن، النجاح).

### 7. تحميل LoRA عند كل طلب

**العرض**: زمن استجابة عالٍ (100ms+ لكل طلب).

**الحل**: استخدم cache، أو تحميل مسبق للمحولات الشائعة.

### 8. عدم اختبار التزامن

**العرض**: vLLM يتعطل عند 10 طلبات متزامنة بمحولات مختلفة.

**الحل**: اختبر تحت حمل حقيقي. vLLM يدعم ذلك، لكن اختبر.

### 9. تجاهل التحديثات

**العرض**: عميل يحدّث LoRA، والنظام لا يعكس التحديث.

**الحل**: hot-swap، أو إعادة تشغيل vLLM، أو إدارة إصدارات.

### 10. عدم تقييم على بيانات العميل

**العرض**: LoRA يعمل على بيانات عامة، ويفشل على بيانات العميل.

**الحل**: قيّم دائمًا على بيانات كل عميل.

## 33.9 أفضل الممارسات: قائمة المهندس المحترف

1. **استخدم vLLM Multi-LoRA**. لا تبنِ حلًا يدويًا.
2. **`--max-loras=4`–`8`** نقطة بداية. اضبط حسب الذاكرة والاستخدام.
3. **استخدم LRU cache** للمحولات الشائعة.
4. **Router بسيط** (تشابه) للبداية. **LLM router** إذا زادت LoRAs.
5. **قيّم على بيانات كل عميل**، وليس على معيار عام.
6. **عزل العملاء**: تحقق من الصلاحيات قبل تحميل LoRA.
7. **سجّل كل طلب**: اسم LoRA، الزمن، النجاح. للمراقبة.
8. **اختبر التزامن** تحت حمل حقيقي.
9. **فكر في hot-swap** للتحديثات.
10. **لا تدمج LoRAs يدويًا**. استخدم `mergekit` أو `peft`.
11. **وثّق كل قرار**: عدد المحولات، `max_loras`، Router. "لماذا هذا النمط أفضل؟" سؤال ستحتاج الإجابة عليه.
12. **القياس هو الحكم**. قس زمن الاستجابة، التكلفة، الجودة. لا تفترض.

## 33.10 تمرين شامل: مختبر Multi-LoRA

### السيناريو

لديك 10 عملاء، كل واحد يريد مساعدًا عربيًا مخصصًا (أسلوب، منتجات، لهجة). لديك GPU واحدة (24GB)، ونموذج `Qwen2.5-1.5B`.

### المطلوب

1. **درّب 10 LoRAs** (واحد لكل عميل) على بيانات صغيرة (100–500 عينة لكل عميل).
2. **شغّل vLLM Multi-LoRA** مع `--max-loras=4`.
3. **اختبر**: 10 طلبات (واحد لكل عميل). قس زمن الاستجابة.
4. **اختبر التزامن**: 10 طلبات متزامنة (كل واحد لعميل مختلف). هل يعمل؟
5. **اختبر LRU eviction**: أرسل طلبات بالتناوب بين 10 عملاء. راقب التحميل/الإفراغ.
6. **جرّب Router بسيط** (تشابه) بدلًا من التوجيه الثابت.
7. **اكتب تقريرًا**: ما التكوين الأمثل؟ ما التحديات؟ ماذا تعلمت؟

### تمرين إضافي (متقدم)

جرّب **تركيب LoRAs**: LoRA "عربي" + LoRA "رسمي". هل يعمل؟ ما الطريقة الأفضل (Weighted Sum، Stacking)؟

### تمرين بحثي

اقرأ ورقة **"S-LoRA: Serving Thousands of Concurrent LoRA Adapters"** (Sheng et al., 2024). كيف يديرون آلاف المحولات على GPU واحدة؟ ما التقنيات التي يستخدمونها؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **LoRA ليس مجرد ضبط**. إنه **نمط بناء** لخدمة عدة عملاء/مهام.
2. **نموذج أساسي واحد + مئات LoRAs** = 58× أقل ذاكرة، 25× أقل تكلفة.
3. **Multi-LoRA Serving** (vLLM) هو الافتراضي في 2026.
4. **`--max-loras`** يتحكم في عدد المحولات النشطة. LRU cache يدير الباقي.
5. **التركيب** (Weighted Sum، Stacking) يسمح بدمج مهارات متعددة.
6. **Router** (تشابه، LLM) يختار LoRA المناسب.
7. **التحديات**: تحميل/إفراغ، تزامن، تحديث، مراقبة، أمان.
8. **الأخطاء الشائعة قاتلة**: تحميل كل شيء، عدم `adapter_name`، router بسيط، عدم عزل.
9. **العربية تحتاج إلى تقييم مخصص** لكل عميل.
10. **القياس هو الحكم**. قس زمن الاستجابة، التكلفة، الجودة.

## افتتاحية الفصل الرابع والثلاثين: "Self-Improvement وSynthetic Data"

في الفصل التالي، سنغادر Multi-LoRA، وندخل عالم **التحسين الذاتي**: كيف يمكن للنموذج أن **يحسّن نفسه** دون بيانات بشرية جديدة؟ سنرى **Self-Data Distillation**، **Semantic Soft Bootstrapping**، وكيف نولّد بيانات اصطناعية عالية الجودة دون أن ينهار النموذج (mode collapse). وسنجيب على سؤال: **هل يمكن للنموذج أن يتفوق على نفسه؟** الإجابة ستكشف أن "التحسين الذاتي" ممكن، لكنه يحتاج إلى **فلترة صارمة**، وإلا فإنه يدمر النموذج.

> **سؤال يفتح الشهية**: هل تعلم أن DeepSeek-R1 استخدم بيانات مولدة ذاتيًا لتحسين نفسه، وتفوق على نماذج دربت على بيانات بشرية أكثر؟ كيف؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![نموذج أساس واحد + مئة عميل: LoRA-as-a-Service](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f27_loraserve.png)
*شكل 33.1: نموذج أساس واحد + مئة عميل: LoRA-as-a-Service*
