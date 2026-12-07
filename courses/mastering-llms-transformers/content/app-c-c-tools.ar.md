# الملحق ج: المكتبات والأدوات

> **قاعدة ذهبية:** لا تختر الأداة لأنها مشهورة، بل لأنها تحل مشكلتك بأقل تعقيد تشغيلي. ابدأ بأبسط شيء يعمل، وقِس قبل أن تضيف طبقة جديدة.

## 1. البيئة الأساسية

### 1.1 Python والمديريات

| الأداة | الاستخدام | ملاحظة |
|---|---|---|
| **Python 3.11/3.12** | لغة العمل | تجنّب 3.13 إن كانت بعض المكتبات لم تدعمه بعد |
| **uv** | تثبيت سريع وإدارة بيئات | بديل حديث لـ pip/venv |
| **venv** | بيئة افتراضية | مدمج مع Python |
| **conda/mamba** | بيئات علمية | مفيد لتعارضات CUDA |
| **pip-tools** | تثبيتات قابلة للتكرار | `pip-compile` + `pip-sync` |

```bash
# إنشاء بيئة وتثبيت أساسيات
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

> تحقق من صفحة PyTorch الرسمية لاختيار إصدار CUDA المناسب لعتادك. لا تنسخ أمر تثبيت قديمًا دون التحقق.

### 1.2 دفتر الملاحظات والتجارب

| الأداة | الاستخدام |
|---|---|
| **JupyterLab** | استكشاف وتجارب تفاعلية |
| **VS Code + Jupyter** | بيئة متكاملة للكود والدفاتر |
| **Marimo** | دفاتر قابلة لإعادة الإنتاج (Python) |
| **Weights & Biases** | تتبع التجارب والمنحنيات |
| **MLflow** | تتبع ونماذج وسجل |
| **TensorBoard** | مراقبة التدريب محليًا |

## 2. التعلم العميق والتدريب

| المكتبة | الاستخدام | متى تختارها |
|---|---|---|
| **PyTorch** | إطار عام للتدريب | المرونة والبحث |
| **TensorFlow/Keras** | إطار عام | فرق تعتمد TF أو نشر معين |
| **JAX/Flax** | حوسبة متسارعة | بحث وتجميع/TPU |
| **Hugging Face Transformers** | نماذج ومحلّلات جاهزة | بداية سريعة |
| **Datasets** | تحميل ومعالجة البيانات | خطوط بيانات قابلة للتكرار |
| **Tokenizers** | تقطيع سريع | تدريب Tokenizer |
| **Accelerate** | تشغيل موزّع مبسّط | تدريب متعدد GPUs |
| **DeepSpeed** | ZeRO وتدريب كبير | نماذج تتجاوز ذاكرة GPU |
| **Megatron-LM** | توازي متقدم | تدريب على نطاق كبير |
| **FSDP** (PyTorch) | تقسيم النموذج | بديل مدمج لـ ZeRO |
| **Ray Train** | تنسيق تدريب موزّع | عناقيد مرنة |
| **Axolotl** | إعداد تدريب جاهز | ضبط دقيق بسرعة |
| **Unsloth** | تدريب LoRA/QLoRA سريع | ذاكرة أقل وسرعة أعلى |
| **TRL** | SFT/DPO/PPO/GRPO | محاذاة وتفضيلات |
| **PEFT** | LoRA/QLoRA/Adapters | تخصيص فعّال |
| **bitsandbytes** | تكميم 8/4-bit | QLoRA وتوفير الذاكرة |
| **MergeKit** | دمج النماذج | SLERP/TIES/DARE |
| **llm-compressor** | تكميم/تقليم | ضغط النماذج |

### 2.1 تثبيت حزمة تدريب نموذجية

```bash
pip install torch transformers datasets tokenizers accelerate peft trl bitsandbytes
pip install wandb          # اختياري للتتبع
pip install deepspeed      # للتدريب الكبير
```

```text
# requirements-train.txt (مثال)
torch>=2.3
transformers>=4.44
datasets>=2.20
tokenizers>=0.19
accelerate>=0.33
peft>=0.12
trl>=0.10
bitsandbytes>=0.43
```

> ثبّت إصدارات محددة في المشاريع الإنتاجية. `>=` مناسب للتجارب، لكنه قد يكسر التكرار لاحقًا.

## 3. الاستدلال والتقديم

| الأداة | الاستخدام | ملاحظة |
|---|---|---|
| **vLLM** | خدمة عالية الإنتاجية | PagedAttention، دعم OpenAI API |
| **SGLang** | استدلال سريع | تحسين التوجيه والذاكرة |
| **TGI** | خدمة من Hugging Face | تكامل جيد مع HF |
| **TensorRT-LLM** | أداء أعلى على NVIDIA | يحتاج بناء/تحسين |
| **llama.cpp** | CPU/GPU خفيف | GGUF، مناسب للحافة |
| **Ollama** | تشغيل محلي بسيط | تجارب وتطوير |
| **LM Studio** | واجهة سطح مكتب | تجربة نماذج محلية |
| **NVIDIA NIM** | حاويات استدلال | نشر مؤسسي |
| **BentoML** | تغليف خدمة | مرونة النشر |
| **KServe** | خدمة على Kubernetes | مؤسسي |
| **FastAPI** | واجهة API | بسيط ومرن |
| **Celery/RQ** | مهام خلفية | طلبات طويلة |
| **Redis** | تخزين مؤقت/طوابير | Cache وRate limiting |

```bash
# تشغيل خدمة vLLM متوافقة مع OpenAI
pip install vllm
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "اشرح الانتباه في جملتين."}],
    temperature=0.2,
)
print(resp.choices[0].message.content)
```

## 4. RAG والبحث

| الأداة | الاستخدام | ملاحظة |
|---|---|---|
| **sentence-transformers** | تضمينات نصية | نماذج متعددة اللغات |
| **FAISS** | بحث متجهي محلي | سريع، مكتبة فقط |
| **Qdrant** | قاعدة متجهات | تصفية وبيانات وصفية |
| **Chroma** | قاعدة متجهات خفيفة | بداية سريعة |
| **Milvus** | قاعدة متجهات كبيرة | نطاق مؤسسي |
| **pgvector** | متجهات داخل PostgreSQL | إن كنت تستخدم Postgres |
| **Weaviate** | قاعدة متجهات | بحث هجين |
| **Elasticsearch/OpenSearch** | بحث لفظي وهجين | BM25 + متجهات |
| **LlamaIndex** | إطار RAG | مكونات استرجاع |
| **LangChain** | إطار تطبيقات LLM | واسع لكنه ثقيل أحيانًا |
| **DSPy** | تحسين الأوامر برمجيًا | تجارب منظمة |
| **Ragas** | تقييم RAG | مقاييس استرجاع/توليد |
| **Unstructured** | تحليل مستندات | PDF/Word/HTML |
| **Docling** | تحويل مستندات | بنية وجودة عالية |

```bash
pip install sentence-transformers faiss-cpu qdrant-client
# أو: pip install chromadb
```

```python
from sentence_transformers import SentenceTransformer
import faiss

model = SentenceTransformer("intfloat/multilingual-e5-small")
docs = ["الانتباه يحسب أوزانًا لكل رمز.", "RAG يسترجع وثائق قبل التوليد."]
emb = model.encode(docs, normalize_embeddings=True)
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)
scores, ids = index.search(model.encode(["ما هو RAG؟"], normalize_embeddings=True), k=1)
print(scores, ids)
```

> اختر نموذج تضمين يدعم العربية. اختبره على أسئلتك، لا على قائمة عامة. أعد الترتيب (Reranking) غالبًا يحسّن الجودة أكثر من تغيير قاعدة المتجهات.

## 5. الوكلاء والتنسيق

| الأداة | الاستخدام | ملاحظة |
|---|---|---|
| **OpenAI Agents SDK** | وكلاء وأدوات | واجهة بسيطة |
| **LangGraph** | رسوم حالة للوكلاء | تحكم دقيق في التدفق |
| **CrewAI** | فرق وكلاء | أدوار وتعاون |
| **AutoGen** | محادثات متعددة الوكلاء | بحث وتجارب |
| **Semantic Kernel** | تنسيق LLM في التطبيقات | تكامل مؤسسي |
| **MCP** | بروتوكول أدوات/موارد | ربط موحد |
| **Guardrails** | قيود المخرجات | تحقق بنيوي |
| **NeMo Guardrails** | سياسات محادثة | أمان وحوكمة |

> لا تبدأ بنظام متعدد الوكلاء. ابدأ بوكيل واحد + أدوات واضحة + سجل تتبع. أضف وكيلًا ثانيًا فقط إذا كان لديك تقسيم عمل حقيقي وحدود مسؤولية.

## 6. التقييم والمراقبة

| الأداة | الاستخدام |
|---|---|
| **lm-evaluation-harness** | تقييم معايير أكاديمية |
| **LightEval** | تقييم خفيف وقابل للتخصيص |
| **OpenAI Evals** | تقييم مخصص |
| **promptfoo** | اختبار الأوامر والمقارنة |
| **Ragas** | تقييم RAG |
| **DeepEval** | اختبارات LLM |
| **Inspect** | تقييم أنظمة الوكلاء |
| **Weights & Biases Weave** | تتبع LLM |
| **LangSmith** | تتبع وتقييم تطبيقات LLM |
| **Arize Phoenix** | مراقبة LLM |
| **OpenTelemetry** | تتبع/مقاييس موحدة |
| **Prometheus + Grafana** | مراقبة تشغيلية |
| **Sentry** | تتبع الأخطاء |

```bash
pip install lm-eval
lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B \
  --tasks hellaswag,arc_easy \
  --batch_size 8
```

> لا تثق برقم واحد. سجّل إصدار النموذج، الأوامر، درجة الحرارة، عدد العينات، والفاصل الثقة. قارن نفس الإعدادات.

## 7. البنية التحتية

| الأداة | الاستخدام |
|---|---|
| **Docker** | تغليف التطبيقات |
| **Kubernetes** | تنسيق الحاويات |
| **Helm** | حزم K8s |
| **Terraform** | بنية تحتية ككود |
| **Argo CD** | نشر GitOps |
| **GitHub Actions** | CI/CD |
| **NVIDIA Container Toolkit** | GPU داخل Docker |
| **NVIDIA DCGM** | مراقبة GPU |
| **Ray** | عنقود حوسبة |
| **SkyPilot** | تشغيل على سحابات متعددة |
| **Modal/RunPod** | GPU عند الطلب |

## 8. اختيار سريع حسب المهمة

| إذا كنت تريد… | ابدأ بـ |
|---|---|
| تجربة نموذج على جهازك | Ollama أو llama.cpp |
| خدمة API عالية الإنتاجية | vLLM |
| ضبط LoRA على GPU واحدة | PEFT + TRL + bitsandbytes |
| تدريب موزّع كبير | DeepSpeed/FSDP + Accelerate |
| بناء RAG عربي | sentence-transformers + Qdrant/FAISS + LlamaIndex |
| وكيل بأدوات | OpenAI Agents SDK أو LangGraph |
| تقييم نموذج | lm-evaluation-harness + Golden Set |
| مراقبة إنتاج | OpenTelemetry + Prometheus/Grafana |
| نشر على K8s | vLLM + Helm + HPA |
| تقليل التكلفة | التكميم + التخزين المؤقت + نموذج أصغر |

## 9. نصائح لاختيار الأدوات

1. **ابدأ من القيد، لا من الأداة.** ما الميزانية؟ ما الكمون؟ ما حجم البيانات؟ ما فريق التشغيل؟
2. **قِس تكلفة التبني.** كل أداة تضيف تبعية، ترقية، مراقبة، ومراقبة أمنية.
3. **فضّل الحلول الأقل عددًا.** خدمة واحدة + قاعدة بيانات + مراقبة قد تكفي.
4. **لا تخلط إطارين لحل المشكلة نفسها.** اختر طبقة تنسيق واحدة.
5. **ثبّت الإصدارات** في الإنتاج، واختبر الترقية في بيئة منفصلة.
6. **اقرأ الترخيص.** بعض الأدوات مجانية للبحث ومقيّدة للاستخدام التجاري.
7. **خطط للخروج.** لا تعتمد على واجهة مغلقة دون طبقة تجريد بسيطة.

---

**السابق:** [الملحق ب: مرجع المعادلات](b-equations.md) · **التالي:** [الملحق د: بيئة GPU والسحابة](d-gpu-cloud.md) · [الفهرس](../front-matter/toc.md)
