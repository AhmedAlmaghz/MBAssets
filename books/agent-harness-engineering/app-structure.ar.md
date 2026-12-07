# الملحق (أ): الهيكل المعياري للمشروع وحاوية الإنتاج

### Reference Project Structure & Rootless Container

---

عند بناء إطار التحكم (`The Agent Harness`) كحزمة داخلية معتمدة في مؤسستك، افصل دائماً بين **نواة الإطار (`harness_core/`)** وبين **تطبيقات الوكلاء الخاصة بالأعمال (`agents/`)**:

```text
enterprise-agent-platform/
├── pyproject.toml                  # إعدادات uv و Ruff و Pyright Strict (الفصل 2)
├── Dockerfile                      # حاوية إنتاج معزولة بلا صلاحيات جذر (Rootless)
├── src/
│   ├── harness_core/               # نواة الـ Agent Harness المستقلة والقابلة لإعادة الاستخدام
│   │   ├── __init__.py
│   │   ├── loop.py                 # الحلقة الأساسية وكاشف الدوران اللانهائي (الفصل 1)
│   │   ├── prompts.py              # العقود النصية وحلقة التصحيح الذاتي (الفصل 3)
│   │   ├── tools.py                # حقن السياق Injected[T] وفلترة RBAC (الفصل 4)
│   │   ├── memory.py               # الذرات الحوارية وضغط السياق وحماية الكاش (الفصل 5)
│   │   ├── graph.py                # آلة الحالة الدورية StateGraph ولقطات التراجع (الفصل 6)
│   │   ├── resilience.py           # قواطع الدائرة وإعادة المحاولة والتوجيه التكيفي (الفصل 7)
│   │   ├── sandbox.py              # بوابة AST والعزل متعدد الطبقات (الفصل 8)
│   │   ├── checkpoint.py           # التخزين المتين الموقع بـ HMAC وبوابات HITL (الفصل 9)
│   │   ├── reasoning.py            # محرك ReWOO DAG والتأمل الذاتي الموزون (الفصل 10)
│   │   ├── orchestration.py        # التسليم المحدود والمشرف المتوازي والإجماع (الفصل 11)
│   │   └── telemetry.py            # التتبع الموزع OTel، تطهير PII، وبث SSE (الفصل 13)
│   │
│   └── agents/                     # تطبيقات الوكلاء المبنية فوق النواة
│       ├── swe_agent/              # وكيل الهندسة البرمجية المستقل (الفصل 14)
│       └── financial_swarm/        # منظومة البحث المالي المؤسسية (الفصل 15)
│
└── tests/
    ├── cassettes/                  # أشرطة المحاكاة الحتمية VCR (الفصل 12)
    ├── golden_datasets/            # مجموعات البيانات الذهبية المرجعية
    └── test_regression_gate.py     # بوابة CI/CD لحساب pass^k ودقة المسار (الفصل 12)
```

### ملف `Dockerfile` الإنتاجي المعياري لـ Python 3.14+ مع مدير الحزم `uv`

يضمن هذا الملف بناء صورة حاوية سريعة، حتمية، وتعمل بمستخدم غير جذري (`non-root UID 10001`) مع تفعيل وضع بايثون المعزول:

```dockerfile
# المرحلة 1: بناء الاعتماديات باستخدام uv بسرعة فائقة
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# نسخ ملفات القفل أولاً للاستفادة القصوى من Docker Layer Caching
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# نسخ الكود المصدري وتثبيت المشروع
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# المرحلة 2: صورة التشغيل النهائية المعزولة (Hardened Runtime Image)
FROM python:3.14-slim-bookworm AS runtime

# إنشاء مستخدم غير جذري (Rootless User) لمنع تصعيد الصلاحيات
RUN groupadd --gid 10001 agentgrp && \
    useradd --uid 10001 --gid agentgrp --shell /sbin/nologin --no-create-home agentuser

WORKDIR /app

# نسخ البيئة الافتراضية الجاهزة من مرحلة البناء
COPY --from=builder --chown=agentuser:agentgrp /app/.venv /app/.venv
COPY --from=builder --chown=agentuser:agentgrp /app/src /app/src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1

USER agentuser:agentgrp

EXPOSE 8080

# تشغيل خادم الإنتاج مع ترويسات البث المتوافقة مع SSE
CMD ["python", "-I", "-m", "uvicorn", "agents.financial_swarm.api:app", "--host", "0.0.0.0", "--port", "8080", "--no-server-header"]
```
