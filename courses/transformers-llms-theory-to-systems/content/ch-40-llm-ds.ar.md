## الفصل 40: النشر (Deployment) — من المختبر إلى الإنتاج: كيف تبني نظامًا لا ينهار

## افتتاحية: حكاية الطاهي الذي فتح مطعمًا في يوم واحد

في إحدى المدن، كان هناك طاهٍ موهوب اسمه “الشيف سمير”. كان طعامه رائعًا، وزبائنه في المطعم الصغير يعشقونه. قرر أن يفتح **فرعًا كبيرًا** في وسط المدينة. استأجر مكانًا فاخرًا، واشترى معدات حديثة، ووظّف 20 طاهيًا. في يوم الافتتاح، جاء 500 زبون. الطهاة لم يكونوا مدربين على العمل الجماعي. المعدات لم تكن مجهزة للضغط. الطلبات تتراكم، والطعام يبرد، والزبائن يغضبون. بعد أسبوع، أُغلق الفرع.

سمير لم يكن طاهيًا سيئًا. كان **نظامه** سيئًا. المطعم الصغير يعمل لأن سمير يدير كل شيء بنفسه. الفرع الكبير يحتاج إلى **نظام**: أدوار، تدفق، جودة، مراقبة. النموذج اللغوي مثل الطعام. يمكن أن يكون ممتازًا في المختبر، لكن إذا كان **نظام النشر** سيئًا، فسيفشل في الإنتاج. هذا الفصل هو دليل “سمير” الذي لا يفتح فرعًا دون نظام. سنرى كيف نأخذ النموذج من المختبر إلى الإنتاج: كيف نخدمه (Serving)، كيف نوزعه (Scaling)، كيف نراقبه (Monitoring)، وكيف نتعامل مع الفشل (Reliability). وسنكتشف أن **النشر** ليس خطوة أخيرة. إنه **عملية هندسية** كاملة، تحدد نجاح النموذج أو فشله.

## 40.1 أنماط النشر: Serving أم Batch؟

### 40.1.1 الفرق الجوهري

|  | **Online Serving** | **Batch Inference** |
| --- | --- | --- |
| **الاستخدام** | تفاعل مباشر (دردشة، API) | معالجة دفعات (تقارير، تحليل) |
| **زمن الاستجابة** | مللي ثانية إلى ثوانٍ | دقائق إلى ساعات |
| **حجم الدفعة** | 1 (أو صغير) | آلاف إلى ملايين |
| **التكلفة** | عالية (GPU دائمًا مشغولة) | منخفضة (GPU تعمل على دفعات) |
| **التعقيد** | عالٍ (توازي، جدولة) | منخفض (تشغيل متسلسل) |
| **متى تختاره** | تطبيقات تفاعلية | تحليلات، تدريب، تقييم |

> **نصيحة 2026**: ابدأ بـ **Batch** إذا كان تطبيقك لا يحتاج إلى استجابة فورية. إنه أبسط وأرخص. انتقل إلى **Online** فقط عندما تحتاج إلى تفاعل.

### 40.1.2 كود: Batch Inference بسيط

````python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

def batch_inference(model_name: str, prompts: list[str], batch_size: int = 8, max_new_tokens: int = 256):
    """
    معالجة دفعات: أبسط وأرخص.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    results = []
    for i in tqdm(range(0, len(prompts), batch_size)):
        batch = prompts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(decoded)

    return results
````

> **تحذير**: لا تنسَ `padding=True` و`pad_token_id` في `generate`. بدونهما، قد تحصل على أخطاء أو نتائج غير صحيحة مع الدفعات.

### 40.1.3 كود: Online Serving باستخدام vLLM

````bash
# تشغيل vLLM كخادم OpenAI-compatible
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9 \
    --port 8000
````

````python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "مرحبًا، كيف حالك؟"}],
    max_tokens=100,
    temperature=0.7,
)
print(response.choices[0].message.content)
````

> **نصيحة**: vLLM هو الخيار الافتراضي في 2026. يدعم PagedAttention، Continuous Batching، التكميم (FP8، AWQ)، والتوازي. لا تبنِ خادمًا يدويًا إلا إذا كنت تختبر شيئًا محددًا.

## 40.2 اختيار محرك الاستدلال: vLLM، TGI، TensorRT-LLM، SGLang

### 40.2.1 المقارنة

| المحرك | الميزة | العيب | متى تختاره |
| --- | --- | --- | --- |
| **vLLM** | شامل، سهل، مجتمع كبير | ليس الأسرع | **الافتراضي** |
| **TGI** (HuggingFace) | تكامل مع HF، سهل | أقل مرونة | إذا كنت في نظام HF |
| **TensorRT-LLM** | أسرع على NVIDIA | معقد، أقل مرونة | أقصى أداء على NVIDIA |
| **SGLang** | ممتاز للوكلاء والتوليد المنظم | مجتمع أصغر | وكلاء، JSON، أدوات |

> **نصيحة 2026**: ابدأ بـ **vLLM**. إذا كنت بحاجة إلى أقصى أداء على NVIDIA، فجرّب **TensorRT-LLM**. إذا كنت تبني وكلاء، فجرّب **SGLang**.

### 40.2.2 كود: قياس الأداء (Benchmark)

````python
import time
import requests
from concurrent.futures import ThreadPoolExecutor

def benchmark_vllm(url: str, prompt: str, num_requests: int = 100, concurrency: int = 10):
    """
    يقيس TTFT وITL وThroughput.
    """
    def send_request(_):
        start = time.time()
        response = requests.post(
            f"{url}/v1/chat/completions",
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 100,
            },
        )
        return time.time() - start

    start = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        latencies = list(executor.map(send_request, range(num_requests)))
    total_time = time.time() - start

    return {
        "total_time": total_time,
        "throughput_rps": num_requests / total_time,
        "avg_latency": sum(latencies) / len(latencies),
        "p95_latency": sorted(latencies)[int(len(latencies) * 0.95)],
        "p99_latency": sorted(latencies)[int(len(latencies) * 0.99)],
    }
````

> **تحذير**: **لا تعتمد على طلب واحد**. قِس تحت حمل حقيقي (10–100 طلب متزامن). النتائج على طلب واحد لا تعكس أداء الإنتاج.

## 40.3 المراقبة (Monitoring): كيف تعرف أن النظام يعمل؟

### 40.3.1 المؤشرات الحيوية

| المؤشر | ماذا يقيس؟ | الحد الطبيعي |
| --- | --- | --- |
| **TTFT** | Time to First Token | < 500ms |
| **ITL** | Inter-Token Latency | < 50ms |
| **Throughput** | طلبات في الثانية | حسب العتاد |
| **Error Rate** | نسبة الأخطاء | $< 1\%$ |
| **GPU Utilization** | استخدام GPU | 70–90% |
| **KV Cache Usage** | استخدام ذاكرة KV | $< 90\%$ |
| **Queue Length** | طول قائمة الانتظار | < 10 |

### 40.3.2 كود: مراقبة مع Prometheus

````python
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time

# تعريف المقاييس
REQUEST_COUNT = Counter("llm_requests_total", "Total requests", ["model", "status"])
REQUEST_LATENCY = Histogram("llm_request_latency_seconds", "Request latency", ["model"])
TTFT = Histogram("llm_ttft_seconds", "Time to first token", ["model"])
ACTIVE_REQUESTS = Gauge("llm_active_requests", "Active requests")

def monitored_generate(model, tokenizer, prompt: str):
    ACTIVE_REQUESTS.inc()
    start = time.time()
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # قياس TTFT
        ttft_start = time.time()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=1)
        TTFT.labels(model=model.name_or_path).observe(time.time() - ttft_start)

        # التوليد الكامل
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=100)

        REQUEST_COUNT.labels(model=model.name_or_path, status="success").inc()
        return tokenizer.decode(output[0], skip_special_tokens=True)
    except Exception as e:
        REQUEST_COUNT.labels(model=model.name_or_path, status="error").inc()
        raise e
    finally:
        REQUEST_LATENCY.labels(model=model.name_or_path).observe(time.time() - start)
        ACTIVE_REQUESTS.dec()

# تشغيل خادم المقاييس
start_http_server(9090)  # prometheus يقرأ من :9090/metrics
````

> **نصيحة**: استخدم **Grafana** لعرض المقاييس. لوحة بسيطة (TTFT، ITL، Error Rate، GPU) تكشف المشاكل قبل أن تتفاقم.

### 40.3.3 كود: Health Check

````python
from fastapi import FastAPI, HTTPException

app = FastAPI()

@app.get("/health")
def health():
    """فحص صحي بسيط."""
    try:
        # تحقق من النموذج
        result = model.generate("test", max_new_tokens=1)
        return {"status": "ok", "model": "loaded"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

@app.get("/ready")
def ready():
    """هل النظام جاهز لاستقبال الطلبات؟"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}
````

> **تحذير**: **لا تستخدم `/health` كـ `/ready`**. `/health` يعني “أنا حي”، و`/ready` يعني “أنا جاهز لاستقبال الطلبات”. Kubernetes يستخدمهما بشكل مختلف. الخلط بينهما يسبب أخطاء في النشر.

## 40.4 التعامل مع الانحدار (Regression)

### 40.4.1 ما هو؟

**الانحدار** هو تدهور أداء النموذج بعد النشر. قد يكون بسبب:

- تغير في توزيع البيانات (Distribution Shift).
- تحديث النموذج (إصدار جديد أسوأ).
- تغير في سلوك المستخدمين.
- مشكلة في البنية التحتية (ذاكرة، شبكة).

### 40.4.2 كيف نكتشفه؟

1. **مراقبة المقاييس**: إذا ارتفع Error Rate، أو زاد TTFT، فهناك مشكلة.
2. **عينات بشرية دورية**: قيّم 50–100 عينة يدويًا كل أسبوع.
3. **A/B Testing**: قارن الإصدار الجديد بالقديم.
4. **تسجيل الشكاوى**: راقب شكاوى المستخدمين.

### 40.4.3 كود: A/B Testing بسيط

````python
import random

def ab_test_router(user_id: str, model_a, model_b, traffic_split: float = 0.1):
    """
    يوجه 10% من المستخدمين إلى النموذج B، و90% إلى A.
    """
    # استخدم hash لتوجيه ثابت (نفس المستخدم يحصل على نفس النموذج)
    hash_val = hash(user_id) % 100
    if hash_val < traffic_split * 100:
        return model_b, "B"
    return model_a, "A"

def track_ab_result(user_id, model_version, success, latency):
    """سجّل النتائج للمقارنة."""
    import json, datetime
    with open("ab_results.jsonl", "a") as f:
        f.write(json.dumps({
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": user_id,
            "model": model_version,
            "success": success,
            "latency": latency,
        }) + "\n")
````

> **نصيحة**: ابدأ بـ **5%** فقط للنموذج الجديد. راقب المقاييس. إذا تحسنت، زد النسبة تدريجيًا (10%، 25%، 50%، 100%). إذا تدهورت، أوقف فورًا.

## 40.5 التوسع (Scaling): كيف تخدم آلاف المستخدمين؟

### 40.5.1 التوازي (Parallelism)

| النوع | ماذا يقسم؟ | متى تستخدمه؟ |
| --- | --- | --- |
| **Tensor Parallelism (TP)** | كل طبقة | داخل العقدة (NVLink) |
| **Pipeline Parallelism (PP)** | الطبقات | عبر العقد (شبكة) |
| **Data Parallelism (DP)** | البيانات | نسخ متعددة من النموذج |

> **نصيحة 2026**: ابدأ بـ **TP داخل العقدة** (مثلًا 2–8 GPUs). أضف **PP عبر العقد** إذا كان النموذج أكبر من ذاكرة العقدة. استخدم **DP** لزيادة الإنتاجية (نسخ متعددة).

### 40.5.2 كود: تشغيل vLLM مع TP

````bash
# 4 GPUs، TP=4
vllm serve Qwen/Qwen2.5-72B-Instruct \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9
````

> **تحذير**: TP يتطلب اتصالًا عالي النطاق (NVLink). لا تستخدم TP عبر الشبكة (سيكون أبطأ من GPU واحدة). استخدم PP عبر الشبكة بدلًا من ذلك.

### 40.5.3 Autoscaling

````yaml
# Kubernetes HPA (Horizontal Pod Autoscaler)
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-server
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-server
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Pods
    pods:
      metric:
        name: llm_active_requests
      target:
        type: AverageValue
        averageValue: "10"  # 10 طلبات نشطة لكل pod
````

> **نصيحة**: **لا تعتمد على CPU** كمعيار للتوسع. استخدم **عدد الطلبات النشطة**، أو **طول قائمة الانتظار**، أو **زمن الاستجابة**. CPU قد يكون منخفضًا بينما GPU مشغولة.

## 40.6 موثوقية النظام (Reliability)

### 40.6.1 المبادئ

1. **إعادة المحاولة (Retry)**: مع تراجع أسي (exponential backoff).
2. **قاطع الدائرة (Circuit Breaker)**: أوقف الطلبات إذا كان النظام معطلًا.
3. **مهلة (Timeout)**: لا تنتظر إلى الأبد.
4. **التراجع (Fallback)**: إذا فشل النموذج، استخدم بديلًا (نموذج أصغر، أو رسالة خطأ).

### 40.6.2 كود: Retry + Circuit Breaker

````python
import time
from functools import wraps

def retry_with_backoff(max_retries=3, base_delay=1.0):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    delay = base_delay * (2 ** attempt)
                    time.sleep(delay)
            return None
        return wrapper
    return decorator

class CircuitBreaker:
    def __init__(self, failure_threshold=5, recovery_timeout=60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN

    def call(self, func, *args, **kwargs):
        if self.state == "OPEN":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "HALF_OPEN"
            else:
                raise Exception("Circuit is OPEN")

        try:
            result = func(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                self.failures = 0
            return result
        except Exception as e:
            self.failures += 1
            self.last_failure_time = time.time()
            if self.failures >= self.failure_threshold:
                self.state = "OPEN"
            raise
````

> **نصيحة**: استخدم مكتبات جاهزة مثل `tenacity` (للـ retry) و`pybreaker` (للـ circuit breaker). لا تعد كتابتها يدويًا إلا للتعلم.

### 40.6.3 Fallback

````python
def generate_with_fallback(prompt, primary_model, fallback_model):
    try:
        return primary_model.generate(prompt, timeout=5)
    except Exception as e:
        print(f"Primary failed: {e}. Using fallback.")
        return fallback_model.generate(prompt)
````

> **تحذير**: **لا تجعل Fallback أضعف بكثير** من النموذج الأساسي. إذا كان النموذج الأساسي 70B، والـ fallback 1B، فالجودة تنهار. استخدم fallback بنفس الحجم تقريبًا، أو أبلغ المستخدم.

## 40.7 CI/CD للنماذج: كيف تنشر بأمان؟

### 40.7.1 المبادئ

1. **اختبار آلي**: قبل كل نشر، اختبر النموذج على مجموعة تحقق.
2. **إصدارات**: كل نموذج له إصدار (version). لا تنشر “latest” دون تحديد.
3. **Canary Deployment**: انشر 5% أولًا، راقب، ثم 100%.
4. **Rollback**: إذا فشل، ارجع للإصدار السابق فورًا.
5. **توثيق**: كل نشر له سجل (من، ماذا، متى، لماذا).

### 40.7.2 كود: اختبار قبل النشر

````python
def pre_deployment_check(model_path: str, test_cases: list[dict], min_accuracy: float = 0.8):
    """
    يختبر النموذج قبل النشر.
    """
    model, tokenizer = load_model(model_path)
    correct = 0

    for case in test_cases:
        pred = generate_answer(model, tokenizer, case["input"])
        if case["expected"].lower() in pred.lower():
            correct += 1

    accuracy = correct / len(test_cases)
    if accuracy < min_accuracy:
        raise Exception(f"Accuracy {accuracy:.2f} < {min_accuracy}. Blocking deployment.")
    return {"accuracy": accuracy, "passed": True}
````

> **نصيحة**: **لا تنشر يدويًا**. استخدم GitHub Actions، GitLab CI، أو Jenkins. كل commit يمر باختبارات، ثم نشر تلقائي (مع موافقة بشرية للإنتاج).

### 40.7.3 Canary Deployment

````python
def canary_deploy(new_model, old_model, traffic_percent=5, duration_minutes=30):
    """
    ينشر النموذج الجديد لـ 5% من الطلبات، ويراقب.
    """
    import time
    start = time.time()
    metrics = {"new": [], "old": []}

    while time.time() - start < duration_minutes * 60:
        # توجيه 5% إلى الجديد
        model, version = ab_test_router("user", new_model, old_model, traffic_percent)
        # ... قس النتائج ...
        time.sleep(60)

    # قارن
    if metrics["new"]["error_rate"] > metrics["old"]["error_rate"] * 1.1:
        rollback()
    else:
        promote(new_model)
````

> **تحذير**: **لا تنشر 100% دفعة واحدة**. Canary يكشف المشاكل قبل أن تؤثر على كل المستخدمين.

## 40.8 الأخطاء الشائعة: القائمة السوداء

### 1. عدم اختبار تحت حمل

**العرض**: النظام يعمل في العرض، وينهار في الإنتاج.

**الحل**: اختبر بـ 10–100 طلب متزامن.

### 2. عدم مراقبة TTFT وITL

**العرض**: “النظام بطيء”، دون معرفة أين البطء.

**الحل**: قِس prefill وdecode بشكل منفصل.

### 3. استخدام `/health` كـ `/ready`

**العرض**: Kubernetes يوجه طلبات إلى pod غير جاهز.

**الحل**: استخدم `/health` (حي) و`/ready` (جاهز) بشكل منفصل.

### 4. عدم استخدام Retry

**العرض**: فشل عابر يسبب خطأ للمستخدم.

**الحل**: Retry مع exponential backoff.

### 5. عدم استخدام Timeout

**العرض**: طلب يعلق إلى الأبد.

**الحل**: Timeout لكل طلب (مثلًا 30 ثانية).

### 6. عدم استخدام Circuit Breaker

**العرض**: النظام يغرق في الطلبات الفاشلة.

**الحل**: Circuit Breaker يوقف الطلبات عند الفشل.

### 7. عدم وجود Fallback

**العرض**: فشل النموذج الأساسي، ولا بديل.

**الحل**: Fallback (نموذج أصغر، أو رسالة خطأ).

### 8. النشر دون اختبار

**العرض**: نموذج جديد أسوأ، والمستخدمون يشتكون.

**الحل**: Pre-deployment check، Canary.

### 9. عدم توثيق الإصدارات

**العرض**: لا تعرف أي إصدار يعمل.

**الحل**: كل نموذج له version، وسجل نشر.

### 10. عدم التخطيط للتراجع

**العرض**: النشر فشل، ولا تعرف كيف ترجع.

**الحل**: Rollback جاهز، ومختبر.

## 40.9 أفضل الممارسات: قائمة المهندس المحترف

1. **ابدأ بـ Batch** إذا لم تكن بحاجة إلى تفاعل. إنه أبسط وأرخص.
2. **استخدم vLLM** كخيار افتراضي. لا تبنِ خادمًا يدويًا.
3. **قِس TTFT وITL** تحت حمل حقيقي.
4. **راقب** Error Rate، GPU، KV Cache.
5. **استخدم `/health` و`/ready`** بشكل منفصل.
6. **أضف Retry، Timeout، Circuit Breaker، Fallback**.
7. **اختبر قبل النشر**، على مجموعة تحقق.
8. **استخدم Canary Deployment** (5% ثم 100%).
9. **وثّق الإصدارات**، وسجّل كل نشر.
10. **خطط للتراجع** (Rollback) قبل النشر.
11. **لا تنشر يدويًا**. استخدم CI/CD.
12. **القياس هو الحكم**. اختبر، قِس، ووثّق. لا تفترض.

## 40.10 تمرين شامل: مختبر النشر

### السيناريو

لديك نموذج `Qwen2.5-7B`، وتريد نشره لخدمة 100 مستخدم متزامن، بزمن استجابة < 2 ثانية (p95). لديك GPU واحدة (24GB).

### المطلوب

1. **شغّل vLLM** مع `--max-model-len 4096` و`--gpu-memory-utilization 0.9`.
2. **قِس** TTFT وITL على 10 طلبات.
3. **قِس** تحت حمل: 50 طلبًا متزامنًا. ماذا يحدث؟
4. **أضف مراقبة** (Prometheus + Grafana). ما المؤشرات؟
5. **اختبر Health Check** (`/health` و`/ready`).
6. **اختبر Retry** (أوقف vLLM، ثم أعد تشغيله).
7. **اختبر Fallback** (أضف نموذجًا أصغر).
8. **اكتب تقريرًا**: هل النظام يلبي SLO؟ ما التوصيات؟

### تمرين إضافي (متقدم)

جرّب **Tensor Parallelism=2** (إذا كان لديك GPUان). قارن الأداء مع GPU واحدة. هل يستحق؟

### تمرين بحثي

اقرأ ورقة **"Efficient Memory Management for Large Language Model Serving with PagedAttention"** (Kwon et al., 2023). كيف يحل PagedAttention مشكلة تجزئة الذاكرة؟ هل يمكنك تطبيق فكرة مماثلة على نظامك؟

## خلاصة الفصل: ما يجب أن يبقى في ذهنك

1. **النشر ليس خطوة أخيرة**. إنه **عملية هندسية** كاملة.
2. **Batch vs Online**: Batch أبسط وأرخص. Online للتفاعل.
3. **vLLM** هو الافتراضي. يدعم PagedAttention، Continuous Batching، التكميم.
4. **قِس TTFT وITL**، وليس فقط “السرعة”.
5. **راقب** Error Rate، GPU، KV Cache.
6. **Retry، Timeout، Circuit Breaker، Fallback** ضرورية للموثوقية.
7. **Canary Deployment** (5% ثم 100%) يقلل المخاطر.
8. **CI/CD** يمنع النشر اليدوي الخاطئ.
9. **Rollback** يجب أن يكون جاهزًا قبل النشر.
10. **الأخطاء الشائعة قاتلة**: عدم اختبار الحمل، `/health` كـ `/ready`، عدم Retry.
11. **القياس هو الحكم**. اختبر، قِس، ووثّق.
12. **النظام** أهم من **النموذج**. نموذج ممتاز في نظام سيئ = فشل.

## افتتاحية الفصل الحادي والأربعين: “التطبيقات — تحليل المشاعر بالعربية”

في الفصل التالي، سنبدأ **الجزء التاسع** من الكتاب: التطبيقات والمشاريع العملية. سنبدأ بـ **تحليل المشاعر بالعربية**: كيف نبني مصنفًا قويًا؟ كيف نتعامل مع اللهجات؟ كيف نقارن بين النماذج الكبيرة والصغيرة؟ وكيف ننشر النظام؟ سنبني المشروع خطوة بخطوة، بكود كامل، من البيانات إلى الإنتاج.

> **سؤال يفتح الشهية**: هل تعلم أن تحليل المشاعر بالعربية أصعب من الإنجليزية، ليس فقط بسبب اللغة، بل بسبب **التهكم** و**اللهجات** و**الرموز التعبيرية**؟ كيف نتعامل معها؟ سنكتشف في الفصل القادم.

## المخطط التوضيحي

![من المختبر إلى الإنتاج: مخطط النشر](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f31_deploy.png)
*شكل 40.1: من المختبر إلى الإنتاج: مخطط النشر*

# الجزء التاسع: التطبيقات والمشاريع العملية

![خمسة مشاريع متكاملة — من وصفية إلى توظيف](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Lit-Book/main/dist/images/f33_projects.png)
*شكل ج9: خمسة مشاريع متكاملة — من وصفية إلى توظيف*
