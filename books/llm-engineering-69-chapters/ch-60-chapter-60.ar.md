# <span class="chapter-number">60 / 69</span> الفصل 60: خوادم الاستدلال — vLLM وTGI وTensorRT-LLM وllama.cpp {#chapter-60 .chapter-title}

![خريطة الفصل 60: الفصل 60: خوادم الاستدلال — vLLM وTGI وTensorRT-LLM وllama.cpp](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-60.svg){.mind-map}

![مخطط مفاهيم الفصل 60: الفصل 60: خوادم الاستدلال — vLLM وTGI وTensorRT-LLM وllama.cpp](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-60.svg){.concept-diagram}

## 1️⃣ لماذا يهمّك هذا؟

انتهيت للتو من فهم آليات Quantization وSpeculative Decoding وContinuous Batching من الداخل. أنت الآن تعرف **لماذا** تعمل هذه التقنيات. لكن يوم الاثنين القادم، سيأتيك مديرك التقني بسؤال مختلف تمامًا:

> **"لدينا نموذج Llama-3-70B مُكمَّم، وعلينا نشره للإنتاج خلال 48 ساعة ليخدم تطبيق دردشة بـ 5000 مستخدم نشط يوميًا. لا وقت لكتابة محرك استدلال من الصفر. أي أداة نستخدم، ولماذا؟"**

هنا تحديدًا يسقط كثير من المهندسين في فخّين متضادّين: الأول هو "إعادة اختراع العجلة" (كتابة حلقة توليد بسيطة بـ `transformers.generate()` مباشرة، التي ستنهار تحت أي حمل حقيقي لأنها لا تملك Continuous Batching ولا PagedAttention). والثاني هو اختيار أداة عشوائية "لأن الجميع يستخدمها" دون فهم أن كل أداة من الأربع الكبرى (vLLM، TGI، TensorRT-LLM، llama.cpp) **مُحسَّنة لسيناريو مختلف تمامًا** من حيث العتاد، حجم الحمل، ونوع النشر.

هذا الفصل هو دليلك العملي لاتخاذ هذا القرار بثقة، مع نشر فعلي لكل أداة وقياس حقيقي للفروق بينها.

---


---

## 3️⃣ الشرح المتدرّج

### 🟢 طبقة الحدس (Intuition)

فكّر في الأمر كاختيار وسيلة نقل لمهمة توصيل:

- **vLLM** يشبه شركة شحن لوجستية حديثة ومرنة: تتعامل مع كميات ضخمة من الطلبات المتنوعة بكفاءة عالية، سهلة التكامل (واجهة قياسية)، ومناسبة لمعظم الشركات التي تحتاج حلاً سريع النشر وقويًا دون تخصيص عميق للعتاد.

- **TGI** يشبه نفس فكرة vLLM لكن من داخل "متجر" Hugging Face — إذا كان كل نموذجك ومجتمعك وأدواتك مبنية على نظام HF البيئي، فهذا الخيار الطبيعي لأنه يتكامل بسلاسة مع كل ما تعرفه مسبقًا (نفس أسلوب تحميل النماذج، نفس التنسيقات، مراقبة جاهزة).

- **TensorRT-LLM** يشبه سيارة سباق مُصمَّمة خصيصًا لمضمار واحد (NVIDIA GPU حصرًا): أسرع ما يمكن تقنيًا، لكنها تحتاج فريق ميكانيكيين متخصصين (مهندسين يفهمون عملية الترجمة/compile) لضبطها، وهي غير مرنة للتبديل لعتاد آخر لاحقًا.

- **llama.cpp** يشبه دراجة هوائية موثوقة تعمل في أي مكان — لا تحتاج طريقًا معبّدًا خاصًا (GPU قوي)، تعمل على لابتوبك، هاتفك، أو خادم بدون GPU إطلاقًا، لكنها ببساطة لن تنافس سيارة السباق في نقل آلاف الركاب دفعة واحدة.

السؤال الذي يحدد اختيارك ليس "أيها أسرع تقنيًا بالمطلق؟" بل: **"ما قيود عتادي، وما حجم الحمل المتوقع، وكم من الوقت الهندسي أملك لضبط الأداة؟"**

### 🟡 طبقة الآلية (رياضيات + كود)

#### أ) معيار المقارنة الكمي: Throughput مقابل Latency

عند مقارنة خوادم الاستدلال، يجب التمييز بدقة بين مقياسين مختلفين تمامًا:

```
🟪  Throughput = إجمالي التوكنات المُولَّدة لكل الطلبات / الزمن الكلي
🟪  Latency (TTFT) = الزمن من إرسال الطلب حتى استلام أول توكن (Time To First Token)
🟪  Latency (TPOT) = متوسط الزمن بين كل توكن والذي يليه (Time Per Output Token)
```

> **الشرح الملاصق**: Throughput يهمّك عندما تخدم آلاف المستخدمين المتزامنين وتريد أقصى استغلال لـ GPU (مقياس تكلفة البنية التحتية). أما TTFT وTPOT يهمّان المستخدم الفردي مباشرة — تطبيق دردشة تفاعلي يحتاج TTFT منخفضًا جدًا (يشعر المستخدم أن النظام "يستجيب فورًا")، بينما معالجة دفعية ضخمة (batch processing offline) تهتم بـ Throughput فقط ولا تبالي بـ TTFT إطلاقًا. **أداة قد تتفوق في Throughput وتتأخر في TTFT، والعكس صحيح** — هذا هو بالضبط سبب عدم وجود "أفضل أداة مطلقة".

#### ب) معادلة Tensor Parallelism

عند تشغيل نموذج أكبر من أن تحمله ذاكرة GPU واحدة، نوزّع الأوزان عبر عدة GPUs:

```
🟪  Memory_per_GPU ≈ Total_Model_Memory / N_gpus + Overhead_communication
```

> **الشرح الملاصق**: `N_gpus` هو عدد البطاقات المستخدمة في التوازي، لكن التقسيم ليس مجانيًا — كل طبقة Attention تحتاج **تواصلًا (All-Reduce)** بين الـ GPUs بعد كل عملية ضرب مصفوفات لدمج النتائج الجزئية، وهذا التواصل يستهلك وقتًا إضافيًا (`Overhead_communication`) يعتمد على سرعة الرابط بين البطاقات (NVLink أسرع بكثير من PCIe). هذا يعني أن **مضاعفة عدد GPUs لا تُنصّف زمن الاستجابة دائمًا بشكل مثالي** — هناك قانون تناقص عوائد (diminishing returns) بسبب هذا الـ overhead، وكل من vLLM وTGI وTensorRT-LLM يطبّقون Tensor Parallelism لكن بكفاءة تواصل مختلفة قليلًا.

### 🔴 صندوق التعمّق (قابل للتخطي)

**كيف تُترجم TensorRT-LLM الرسم البياني لتحقيق هذا الأداء الفائق؟**

على عكس vLLM وTGI اللتين تُشغِّلان النموذج عبر PyTorch مباشرة (مع إضافات تحسين)، تتبع TensorRT-LLM مسارًا مختلفًا جوهريًا: **تُترجم (compile)** الرسم البياني الحسابي للنموذج بالكامل إلى "محرك" (engine) ثنائي مُحسَّن خصيصًا لمعمارية GPU المستهدفة (مثلاً H100 تحديدًا بكل تفاصيل SM count وmemory bandwidth الخاصة بها). هذه العملية تشبه الفرق بين **لغة مُفسَّرة (Python)** و**لغة مُترجَمة (C++)**: PyTorch Eager Mode (المستخدم في vLLM/TGI) يُفسّر كل عملية حسابية في وقت التشغيل، بينما TensorRT يدمج (fuse) عمليات متعددة في kernel واحد مُحسَّن مسبقًا وقت البناء، مُزيلًا حمل (overhead) الانتقال المتكرر بين Python وCUDA.

الثمن: عملية البناء (build) هذه تستغرق وقتًا (دقائق إلى ساعات حسب حجم النموذج)، ومُقيَّدة بمعمارية GPU المحدَّدة وقت البناء (محرك مبني لـ A100 لن يعمل مباشرة على H100 دون إعادة بناء)، ولا تدعم تغيير النموذج ديناميكيًا دون إعادة الترجمة الكاملة — وهذا هو بالضبط سبب كون TensorRT-LLM خيارًا "لفرق هندسية متخصصة بموارد كافية" أكثر منه حلًا سريع النشر للجميع.

**لماذا تدعم بعض هذه الأدوات Speculative Decoding وQuantization من الفصل الماضي "مدمجة"؟**

كل من vLLM وTGI وTensorRT-LLM طبّقت تقنيات الفصل 59 (PagedAttention، Continuous Batching، دعم GPTQ/AWQ، وSpeculative Decoding) **كميزات مدمجة جاهزة للتفعيل بسطر إعداد واحد**، بدلًا من أن تطبّقها أنت يدويًا كما فعلنا تعليميًا في الفصل الماضي. هذا هو بالضبط الفرق بين "الفهم العميق" (ما تعلمته سابقًا، وستُسأل عنه في المقابلات) و"الاستخدام العملي اليومي" (ما ستفعله فعليًا في عملك — ضبط إعدادات أداة جاهزة ومُختبرة على نطاق واسع من قِبل فرق هندسية متخصصة).

---

## 4️⃣ مثال محلول End-to-End

سننشر نفس النموذج عبر الأدوات الأربع (أو ما يمكن تشغيله فعليًا ضمن بيئة تعليمية)، ونبني نظام قياس موحّد يقارنها بإنصاف.

### الجزء 1: نشر vLLM مع واجهة OpenAI-Compatible

```python
# vllm_server_setup.py
"""
نشر vLLM كخادم كامل متوافق مع OpenAI API — يمكن تشغيله بسطر واحد من CLI أيضًا:
    vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization awq --max-model-len 4096
لكن هنا نوضح الإعداد البرمجي الكامل للتحكم الدقيق بكل معامل
"""

from vllm import LLM, SamplingParams
from vllm.entrypoints.openai.api_server import run_server
import argparse


def build_vllm_engine(model_path: str, quantization: str = "awq", tensor_parallel_size: int = 1):
    """
    إعداد محرك vLLM مع كل التحسينات التي تعلمناها في الفصل الماضي مُفعَّلة ضمنيًا:
    - PagedAttention: مُفعَّل افتراضيًا دائمًا (جوهر التصميم)
    - Continuous Batching: مُفعَّل افتراضيًا دائمًا
    - Quantization: نحدده صراحة هنا (awq / gptq / None)
    """
    llm = LLM(
        model=model_path,
        quantization=quantization,              # "awq", "gptq", أو None للنموذج الأصلي
        tensor_parallel_size=tensor_parallel_size,  # توزيع على عدة GPUs إذا لزم
        gpu_memory_utilization=0.90,             # نسبة ذاكرة GPU المحجوزة لـ KV-Cache
        max_model_len=4096,                      # أقصى طول سياق مدعوم
        enforce_eager=False,                     # False = يسمح بـ CUDA graphs لتسريع إضافي
    )
    return llm


def run_batch_inference_example(llm: LLM):
    """مثال على استدلال دفعي مباشر (بدون خادم HTTP) — مفيد لمعالجة offline ضخمة"""
    prompts = [
        "اشرح مفهوم PagedAttention في جملتين.",
        "ما الفرق بين vLLM وTGI؟",
        "اكتب دالة Python لحساب متوسط قائمة أرقام.",
    ]

    sampling_params = SamplingParams(
        temperature=0.7, top_p=0.9, max_tokens=200,
    )

    # هذا النداء الواحد يستفيد تلقائيًا من Continuous Batching لمعالجة الثلاثة بالتوازي
    outputs = llm.generate(prompts, sampling_params)

    for output in outputs:
        print(f"\nالسؤال: {output.prompt}")
        print(f"الإجابة: {output.outputs[0].text}")
        print(f"عدد التوكنات المُولَّدة: {len(output.outputs[0].token_ids)}")


if __name__ == "__main__":
    # للتشغيل كخادم HTTP كامل متوافق مع OpenAI، استخدم بدلًا من ذلك من سطر الأوامر:
    #   python -m vllm.entrypoints.openai.api_server \
    #       --model meta-llama/Llama-3.1-8B-Instruct \
    #       --quantization awq --tensor-parallel-size 1 --port 8000

    engine = build_vllm_engine("meta-llama/Llama-3.1-8B-Instruct", quantization="awq")
    run_batch_inference_example(engine)
```

### الجزء 2: استدعاء خادم vLLM عبر واجهة OpenAI القياسية

```python
# client_vllm.py
"""بمجرد تشغيل خادم vLLM (عبر الأمر CLI أعلاه)، يصبح استدعاؤه مطابقًا تمامًا لاستدعاء OpenAI"""

from openai import OpenAI

# النقطة الأساسية: نفس عميل OpenAI، فقط نغيّر base_url للإشارة لخادمنا المحلي
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed-for-local-server",  # vLLM لا يتطلب مفتاحًا حقيقيًا افتراضيًا
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "اشرح لي PagedAttention بجملة واحدة بسيطة."}],
    temperature=0.5, max_tokens=150,
)

print(response.choices[0].message.content)
print(f"\nتوكنات مُستخدمة: {response.usage.total_tokens}")
```

### الجزء 3: نشر TGI (Text Generation Inference)

```bash
# tgi_deploy.sh
#!/bin/bash
# نشر TGI عبر Docker — الطريقة الرسمية الموصى بها من Hugging Face

docker run --gpus all --shm-size 1g -p 8080:80 \
    -v "$PWD/data":/data \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --quantize awq \
    --max-input-length 2048 \
    --max-total-tokens 4096 \
    --max-batch-prefill-tokens 4096 \
    --num-shard 1
    # num-shard > 1 لتوزيع النموذج عبر عدة GPUs (Tensor Parallelism)
```

```python
# client_tgi.py
"""TGI يوفر واجهته الخاصة (text-generation API) بالإضافة لواجهة OpenAI-compatible"""

from huggingface_hub import InferenceClient

client = InferenceClient(model="http://localhost:8080")

response = client.text_generation(
    prompt="اشرح لي الفرق بين TGI وvLLM بإيجاز.",
    max_new_tokens=150,
    temperature=0.5,
    stream=False,
)
print(response)

# ─── أو عبر واجهة OpenAI-compatible المدمجة في TGI الحديث ───
from openai import OpenAI

client_openai_style = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")
response2 = client_openai_style.chat.completions.create(
    model="tgi",
    messages=[{"role": "user", "content": "اشرح PagedAttention بجملة واحدة."}],
    max_tokens=100,
)
print(response2.choices[0].message.content)
```

### الجزء 4: نشر llama.cpp للتشغيل المحلي (CPU/GPU هجين)

```python
# llama_cpp_setup.py
"""
llama.cpp عبر مكتبة llama-cpp-python — الخيار الأمثل للتشغيل المحلي
بدون الحاجة لـ GPU قوي، أو حتى بدون GPU إطلاقًا
"""

from llama_cpp import Llama

# تحميل نموذج بصيغة GGUF مُكمَّم مسبقًا (يمكن تحميله من Hugging Face Hub مباشرة)
llm = Llama.from_pretrained(
    repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
    filename="*q4_k_m.gguf",       # مستوى التكميم: Q4_K_M = توازن جيد بين الحجم والجودة
    n_gpu_layers=-1,                # -1 = حمّل كل الطبقات الممكنة على GPU إن توفر، 0 = CPU بالكامل
    n_ctx=4096,                     # طول السياق الأقصى
    n_threads=8,                    # عدد أنوية CPU المستخدمة (مهم جدًا عند التشغيل بدون GPU)
    verbose=False,
)

def chat_with_local_model(prompt: str) -> str:
    response = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200, temperature=0.6,
    )
    return response["choices"][0]["message"]["content"]


if __name__ == "__main__":
    result = chat_with_local_model("ما ميزة llama.cpp الأساسية مقارنة بـ vLLM؟")
    print(result)

    # llama.cpp يدعم أيضًا تشغيل خادم HTTP متوافق مع OpenAI مباشرة من CLI:
    #   python -m llama_cpp.server --model model.gguf --n_gpu_layers -1 --port 8000
```

### الجزء 5: بنية قياس موحّدة للمقارنة العادلة بين الأدوات

```python
# benchmark_inference_servers.py
"""
نظام قياس موحّد يقيس Throughput وTTFT وTPOT عبر أي خادم متوافق مع OpenAI API
(يعمل مع vLLM, TGI, llama.cpp server بنفس الكود تمامًا — هذا بالضبط جمال المعيار الموحّد)
"""

import time
import asyncio
import statistics
from dataclasses import dataclass, field
from typing import List
from openai import AsyncOpenAI


@dataclass
class BenchmarkResult:
    server_name: str
    ttft_list: List[float] = field(default_factory=list)      # Time To First Token لكل طلب
    total_time_list: List[float] = field(default_factory=list)
    tokens_generated_list: List[int] = field(default_factory=list)

    def summary(self) -> dict:
        total_tokens = sum(self.tokens_generated_list)
        total_time = max(self.total_time_list) if self.total_time_list else 1
        return {
            "server": self.server_name,
            "avg_ttft_ms": round(statistics.mean(self.ttft_list) * 1000, 1) if self.ttft_list else 0,
            "p95_ttft_ms": round(statistics.quantiles(self.ttft_list, n=20)[18] * 1000, 1) if len(self.ttft_list) > 1 else 0,
            "throughput_tokens_per_sec": round(total_tokens / total_time, 1),
            "total_requests": len(self.total_time_list),
        }


async def single_streaming_request(client: AsyncOpenAI, model: str, prompt: str) -> dict:
    """نقيس TTFT عبر وضع streaming: الزمن من الإرسال حتى أول chunk فعلي"""
    start = time.time()
    first_token_time = None
    token_count = 0

    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        max_tokens=150, temperature=0.5, stream=True,
    )

    async for chunk in stream:
        if chunk.choices[0].delta.content:
            if first_token_time is None:
                first_token_time = time.time()
            token_count += 1

    total_time = time.time() - start
    ttft = (first_token_time - start) if first_token_time else total_time

    return {"ttft": ttft, "total_time": total_time, "tokens": token_count}


async def run_concurrent_benchmark(base_url: str, model: str, server_name: str,
                                     n_concurrent: int = 10, prompts: List[str] = None) -> BenchmarkResult:
    """يُشغّل n_concurrent طلبًا متزامنًا — هذا بالضبط ما يكشف الفرق الحقيقي بين Continuous
    Batching (vLLM/TGI) وMicro-batching البسيط (llama.cpp الافتراضي)"""
    client = AsyncOpenAI(base_url=base_url, api_key="not-needed")
    prompts = prompts or ["اشرح مفهوم تقني بسيط بجملتين."] * n_concurrent

    result = BenchmarkResult(server_name=server_name)
    tasks = [single_streaming_request(client, model, p) for p in prompts]
    responses = await asyncio.gather(*tasks)

    for r in responses:
        result.ttft_list.append(r["ttft"])
        result.total_time_list.append(r["total_time"])
        result.tokens_generated_list.append(r["tokens"])

    return result


async def compare_all_servers():
    """شغّل هذا بعد تشغيل كل خادم على منفذ منفصل محليًا"""
    configs = [
        {"base_url": "http://localhost:8000/v1", "model": "meta-llama/Llama-3.1-8B-Instruct", "name": "vLLM"},
        {"base_url": "http://localhost:8080/v1", "model": "tgi", "name": "TGI"},
        {"base_url": "http://localhost:8001/v1", "model": "local-model", "name": "llama.cpp"},
    ]

    print(f"{'الخادم':<12} | {'متوسط TTFT (ms)':<18} | {'P95 TTFT (ms)':<15} | {'Throughput (tok/s)':<20}")
    print("-" * 75)

    for config in configs:
        try:
            result = await run_concurrent_benchmark(
                config["base_url"], config["model"], config["name"], n_concurrent=10
            )
            s = result.summary()
            print(f"{s['server']:<12} | {s['avg_ttft_ms']:<18} | {s['p95_ttft_ms']:<15} | {s['throughput_tokens_per_sec']:<20}")
        except Exception as e:
            print(f"{config['name']:<12} | فشل الاتصال: {e}")


if __name__ == "__main__":
    asyncio.run(compare_all_servers())
```

> **ما تتوقع رؤيته في نتائج حقيقية**: مع 10 طلبات متزامنة على نفس GPU، ستلاحظ أن vLLM وTGI يحافظان على TTFT منخفض نسبيًا ومستقر حتى مع زيادة التزامن (بفضل Continuous Batching)، بينما llama.cpp قد يُظهر تدهورًا أوضح في TTFT عند زيادة عدد الطلبات المتزامنة (خصوصًا في إعدادات CPU)، لكنه يبقى الخيار الوحيد العملي إذا لم يكن لديك GPU إطلاقًا.

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

- **ابدأ دائمًا بـ vLLM كخيار افتراضي** ما لم يكن لديك سبب قوي محدد (تكامل HF عميق جدًا $\to TGI$، أو موارد هندسية مخصصة لأقصى أداء → TensorRT-LLM، أو لا GPU إطلاقًا → llama.cpp). vLLM يوازن بين السهولة والأداء بشكل ممتاز لمعظم الحالات.
- **استخدم `gpu_memory_utilization` بحذر**: رفعه قريبًا من 1.0 يزيد سعة KV-Cache المتاحة (طلبات متزامنة أكثر) لكنه يزيد خطر نفاد الذاكرة (OOM) إذا كان هناك عمليات أخرى تستخدم نفس GPU.
- **قِس على حمل حقيقي يحاكي إنتاجك فعليًا**، لا على طلب واحد فقط — الفروق الحقيقية بين الأدوات تظهر فقط تحت التزامن (10+ طلبات في نفس اللحظة)، وليس في اختبار "Hello World" بطلب واحد.
- **فعّل streaming دائمًا في التطبيقات التفاعلية**: حتى لو كان الـ Throughput الكلي للأداة أقل قليلًا، فإن ظهور النص تدريجيًا للمستخدم يُحسّن تجربة الاستخدام المُدرَكة (Perceived Latency) بشكل كبير جدًا مقارنة بالانتظار للإجابة كاملة.
- **راقب استخدام الذاكرة بمرور الوقت وليس لحظيًا فقط**: بعض التسريبات (memory leaks) في إعدادات خاطئة لا تظهر إلا بعد ساعات من التشغيل المستمر تحت حمل متغير.
- **لا تُقارن الأدوات على عتاد مختلف وتستنتج نتائج عامة**: اختبر دائمًا على نفس الـ GPU بالضبط ونفس النموذج ونفس مستوى التكميم لضمان مقارنة عادلة.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| **استخدام `transformers.generate()` مباشرة في الإنتاج** | يبدو "أبسط" في مرحلة النموذج الأولي | انتقل فورًا لخادم استدلال حقيقي (vLLM/TGI) قبل أي نشر إنتاجي، حتى لو بسيط |
| **تجاهل فرق TTFT بين الأدوات عند بناء تطبيق تفاعلي** | التركيز فقط على Throughput الكلي | قِس TTFT صراحة إذا كان تطبيقك تفاعليًا (دردشة) وليس دفعيًا (batch) |
| **بناء محرك TensorRT-LLM لـ GPU ثم محاولة تشغيله على GPU مختلف** | عدم فهم أن المحرك مُترجم خصيصًا لمعمارية محددة | أعد البناء (rebuild) لكل معمارية GPU مستهدفة، أو استخدم أداة أكثر مرونة |
| **تجاهل `n_gpu_layers` في llama.cpp فيعمل النموذج بالكامل على CPU ببطء شديد** | الإعداد الافتراضي أحيانًا لا يستغل GPU المتاح تلقائيًا | اضبط `n_gpu_layers=-1` صراحة للاستفادة القصوى من أي GPU متاح |
| **عدم مراقبة `gpu_memory_utilization` فيؤدي لأخطاء OOM عشوائية تحت حمل متغير** | ضبط القيمة قريبة جدًا من 1.0 دون هامش أمان | اترك هامشًا (0.85-0.90) لاستيعاب تقلبات الحمل الحقيقي |
| **نشر Tensor Parallelism عبر GPUs متصلة بـ PCIe بطيء بدلًا من NVLink** | عدم فهم أثر سرعة الرابط بين البطاقات | تحقق من نوع الاتصال الفعلي بين GPUs قبل الاعتماد على Tensor Parallelism لتحسين الأداء |

---

## 7️⃣ ⚖️ جدول مقارنة شامل

| المعيار | vLLM | TGI | TensorRT-LLM | llama.cpp |
|---|---|---|---|---|
| **سهولة النشر** | عالية جدًا (pip install + سطر أمر) | عالية (Docker جاهز) | منخفضة (بناء معقد) | عالية جدًا |
| **أقصى أداء خام (GPU قوي)** | ممتاز | ممتاز | الأفضل مطلقًا | جيد فقط |
| **المرونة (تبديل نماذج بسرعة)** | عالية | عالية | منخفضة (إعادة بناء مطلوبة) | عالية جدًا |
| **دعم CPU** | محدود جدًا | محدود | لا يوجد | ممتاز (نقطة قوته الأساسية) |
| **التكامل مع OpenAI API** | مدمج افتراضيًا | مدمج (إضافة حديثة) | يحتاج طبقة إضافية (Triton) | مدمج (خادم مبسّط) |
| **Tensor Parallelism** | مدمج وسهل الإعداد | مدمج وسهل الإعداد | مدمج ومُحسَّن جدًا | محدود |
| **مجتمع الدعم وسرعة التحديثات** | نشط جدًا وسريع النمو | مدعوم رسميًا من HF | مدعوم رسميًا من NVIDIA | نشط جدًا، مجتمع مفتوح واسع |
| **الاستخدام الأمثل** | إنتاج سحابي عام متوسط-كبير الحجم | بيئات مبنية على HF ecosystem | شركات كبرى بموارد هندسية NVIDIA مخصصة | تطبيقات محلية، Edge، لا GPU |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] حدّدت أولًا قيود العتاد الفعلية (GPU متوفر؟ أي نوع؟ CPU فقط؟) قبل اختيار الأداة
- [ ] حدّدت ما يهمك أكثر: Throughput (معالجة دفعية) أم Latency/TTFT (تفاعلي مباشر)
- [ ] اخترت vLLM كخيار افتراضي أولي ما لم يكن هناك سبب واضح للانحراف عنه
- [ ] اختبرت الأداة المختارة تحت حمل متزامن حقيقي (10+ طلبات)، وليس طلبًا واحدًا فقط
- [ ] فعّلت streaming للتطبيقات التفاعلية لتحسين التجربة المُدرَكة للمستخدم
- [ ] ضبطت `gpu_memory_utilization`/إعدادات الذاكرة بهامش أمان وليس أقصى استخدام نظري
- [ ] تحققت من نوع الرابط بين GPUs (NVLink/PCIe) قبل الاعتماد على Tensor Parallelism لتحسين الأداء
- [ ] بنيت نظام قياس موحّد (Throughput + TTFT + TPOT) قبل اتخاذ قرار نهائي بين الأدوات
- [ ] وثّقت عملية النشر بالكامل (Dockerfile/سكريبت) لضمان قابلية إعادة الإنتاج
- [ ] خططت لمراقبة طويلة الأمد (ساعات/أيام) للذاكرة والأداء قبل اعتبار النشر "مستقرًا"

---

## 9️⃣ 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: متى تختار vLLM على TensorRT-LLM رغم أن الأخير أسرع تقنيًا على نفس العتاد؟**

> أختار vLLM عندما: (1) أحتاج نشرًا سريعًا دون وقت هندسي طويل لعملية البناء (compile) المعقدة لـ TensorRT-LLM، (2) أتوقع تغيير النموذج أو إعداداته بشكل متكرر (كل تغيير في TensorRT-LLM يتطلب إعادة بناء المحرك بالكامل، قد يستغرق ساعات)، (3) أعمل على عتاد متنوع وليس فقط أحدث أجيال NVIDIA GPU المدعومة جيدًا من TensorRT-LLM، أو (4) فريقي لا يملك خبرة متخصصة عميقة في NVIDIA toolchain. الفارق في الأداء الخام بين الأداتين عادة ليس كبيرًا جدًا لمعظم الحالات العملية (10-20% تقريبًا)، بينما الفارق في سرعة التطوير والمرونة التشغيلية كبير جدًا لصالح vLLM.

**س2: ما الفرق الجوهري بين Throughput وLatency (TTFT تحديدًا)، ولماذا قد تُحسِّن أحدهما على حساب الآخر؟**

> Throughput يقيس إجمالي التوكنات المُولَّدة عبر كل الطلبات مقسومة على الزمن الكلي — يهم عند تعظيم استغلال GPU لخدمة أكبر عدد من المستخدمين بأقل تكلفة بنية تحتية. TTFT يقيس الزمن حتى ظهور أول توكن لمستخدم واحد فرديًا — يهم في تطبيقات تفاعلية حيث الإحساس بالاستجابة الفورية أساسي لتجربة المستخدم. التوتر بينهما ينشأ لأن زيادة حجم الدفعة (batch size) لتحسين Throughput قد تزيد زمن انتظار طلبات معينة قبل معالجتها (تزاحم على موارد GPU)، مما يرفع TTFT لبعض المستخدمين. الحل العملي هو ضبط حجم الدفعة الأقصى (`max_num_seqs` في vLLM مثلاً) بتوازن يناسب طبيعة تطبيقك المحددة بدلًا من تعظيم أحد المقياسين بشكل أعمى.

**س3: لماذا لا يمكن استخدام `transformers.generate()` العادي مباشرة في إنتاج يخدم آلاف المستخدمين؟**

> لأنه يفتقر لثلاث قدرات أساسية بنيناها فهمها في الفصل الماضي: أولًا، لا يدعم Continuous Batching أصلًا — كل استدعاء يعالج دفعة واحدة ثابتة حتى تنتهي بالكامل قبل قبول طلبات جديدة. ثانيًا، لا يستخدم PagedAttention لإدارة ذاكرة KV-Cache بكفاءة، فيُهدر ذاكرة GPU بسرعة تحت الحمل المتزامن. ثالثًا، لا يوفر واجهة HTTP قياسية متوافقة مع معايير الصناعة (OpenAI API)، ولا آليات مراقبة أو تسجيل مدمجة ضرورية للتشغيل الإنتاجي. استخدامه المباشر في الإنتاج يعني إعادة بناء كل هذه القدرات يدويًا من الصفر، بينما خوادم مثل vLLM وTGI توفرها جاهزة ومُختبرة على نطاق صناعي واسع.

**س4: كيف تقيس بإنصاف أداء خادمي استدلال مختلفين (مثلاً vLLM وTGI) لاتخاذ قرار اختيار؟**

> أضمن أولًا تطابق كامل الشروط: نفس النموذج بالضبط، نفس مستوى التكميم، نفس GPU ونفس عدد البطاقات، ونفس إعدادات أقصى طول سياق. ثم أقيس تحت حمل متزامن حقيقي (ليس طلبًا واحدًا) يحاكي توزيع الاستخدام الفعلي المتوقع (أطوال طلبات متنوعة، نمط وصول متدفق وليس دفعة واحدة ضخمة فجأة). أسجّل ثلاثة مقاييس منفصلة: متوسط وP95 لـ TTFT (تجربة المستخدم الفردية)، Throughput الكلي (كفاءة البنية التحتية)، واستخدام الذاكرة بمرور الوقت (استقرار طويل الأمد). القرار النهائي يعتمد على أي هذه المقاييس أكثر أهمية لحالة استخدامي المحددة، وليس على رقم واحد معزول من بنچمارك عام منشور لا يعكس بالضرورة سيناريو استخدامي الفعلي.

**س5: فريقك يستخدم حاليًا vLLM لكنه يواجه مشاكل OOM متقطعة تحت الحمل العالي. كيف تشخّص المشكلة وتحلها؟**

> أبدأ بفحص `gpu_memory_utilization` — إذا كانت قريبة جدًا من 1.0، أخفضها لترك هامش أمان أكبر لتقلبات الحمل. ثانيًا، أتحقق من `max_model_len` و`max_num_seqs` — قيم مرتفعة جدًا تسمح بحجز KV-Cache لطلبات طويلة جدًا متزامنة قد تتجاوز السعة الفعلية تحت الذروة. ثالثًا، أراقب توزيع أطوال الطلبات الفعلية في الإنتاج — إذا كانت أطول بكثير من افتراضاتي الأولية عند الضبط، أحتاج تعديل الإعدادات أو إضافة تكميم أعمق (4-bit بدل 8-bit) لتوفير مساحة إضافية. أخيرًا، أتحقق من عدم وجود عمليات أخرى (نماذج embedding، خدمات أخرى) تتشارك نفس GPU دون تنسيق واضح في تخصيص الذاكرة، لأن هذا سبب شائع جدًا لمشاكل OOM المتقطعة التي يصعب إعادة إنتاجها في بيئة الاختبار.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة**: انشر نموذجًا مفتوح المصدر صغيرًا (مثل `Qwen2.5-1.5B-Instruct`) عبر **أداتين على الأقل** من الأربع (الأسهل عمليًا للتجربة المحلية: vLLM وllama.cpp)، ثم:

1. استخدم نظام القياس الموحّد (`benchmark_inference_servers.py`) لمقارنة TTFT وThroughput بين الأداتين عند مستويات تزامن مختلفة: 1، 5، 10، 20 طلبًا متزامنًا.
2. ارسم (أو اطبع جدول) العلاقة بين عدد الطلبات المتزامنة وTTFT لكل أداة — هل التدهور خطي أم أسّي أم شبه ثابت (plateau) بفضل Continuous Batching؟
3. جرّب تفعيل/تعطيل التكميم (AWQ مقابل FP16) على نفس الأداة وقِس أثره على الذاكرة والسرعة فعليًا، وقارن نتيجتك بما توقعته نظريًا من الفصل الماضي.
4. اكتب تقريرًا قصيرًا (نصف صفحة) يوصي بأي أداة تختار **لسيناريو عمل افتراضي محدد** تصفه بنفسك (مثلًا: "تطبيق دردشة طبية داخلية لمستشفى بـ 200 طبيب، يحتاج دقة عالية وخصوصية كاملة (لا سحابة خارجية)، وGPU واحد من نوع RTX 4090 متاح").

---

## 1️⃣1️⃣ 🔗 جسر للفصل التالي

لديك الآن نموذج مُحسَّن (الفصل 59) ومنشور عبر خادم استدلال احترافي (هذا الفصل). لكن النشر الأول ليس نهاية القصة — بل بدايتها. ماذا يحدث عندما تحتاج تحديث النموذج لنسخة أحدث دون توقف الخدمة؟ كيف تضمن أن النسخة الجديدة لا تُسبّب تراجعًا (regression) قبل أن يراها كل المستخدمين؟ وكيف تُسرّع الاستجابة لأسئلة مُكرَّرة دون حتى الحاجة لاستدعاء النموذج من الأساس؟

في الفصل القادم، **الفصل 61: بنية LLMOps — Versioning وCanary Deployment وSemantic Caching**، ننتقل من "كيف أُشغّل نموذجًا واحدًا بكفاءة؟" إلى "كيف أُدير دورة حياة كاملة لنماذج متعددة متغيرة باستمرار في بيئة إنتاجية حية؟" — وهو صلب عمل أي مهندس LLMOps محترف.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**المراجع الأساسية (وثائق رسمية، لأن هذه أدوات هندسية حية تتغير بسرعة):**
- Kwon, W., et al. (2023). *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023 (ورقة vLLM) — arXiv:2309.06180
- وثائق vLLM الرسمية: docs.vllm.ai (قسم *Engine Arguments* و*OpenAI-Compatible Server*)

**مصادر إضافية:**
- وثائق Hugging Face TGI: huggingface.co/docs/text-generation-inference
- وثائق NVIDIA TensorRT-LLM: github.com/NVIDIA/TensorRT-LLM
- وثائق llama.cpp ومكتبة llama-cpp-python: github.com/ggerganov/llama.cpp و github.com/abetlen/llama-cpp-python
- Yu, G.-I., et al. (2022). *"Orca: A Distributed Serving System for Transformer-Based Generative Models"*. OSDI 2022 (الأساس النظري لـ Continuous Batching الذي تبنته كل هذه الأدوات)
- مدونة Anyscale التقنية (فريق vLLM الأصلي): مقالات مقارنة أداء دورية بين خوادم الاستدلال المختلفة

---

✅ انتهى الفصل 60. أخبرني متى تريد المتابعة إلى الفصل 61: بنية LLMOps — Versioning وCanary Deployment وSemantic Caching! 🚀
====================================================================================================================

---

- **تجربة Python:** [`chapter_60.py`](../../../book_code/examples/chapters/chapter_60.py)
- **دفتر تفاعلي:** [`chapter_60.ipynb`](../../../book_code/notebooks/chapters/chapter_60.ipynb)
