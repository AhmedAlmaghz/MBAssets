# الملحق (ج): التكوين المعياري للأدوات وخط أنابيب CI/CD

### Tooling Configuration & CI/CD Pipeline

---

لضمان عدم تسرب أي خطأ في الأنواع (`Type Error`) أو انحدار في مسارات الوكيل (`Trajectory Regression`) إلى فرع الإنتاج الرئيسي (`main`)، اعتمد هذين الملفين في جذر مستودعك البرمجي.

### 1. ملف `pyproject.toml` القياسي لـ Python 3.14+ (Strict Engineering Mode)

```toml
[project]
name = "enterprise-agent-harness"
version = "1.0.0"
description = "Production-Grade AI Agent Harness built from scratch on Python 3.14+"
readme = "README.md"
requires-python = ">=3.14"
dependencies = [
    "pydantic>=2.11.0",
    "httpx>=0.28.1",
    "structlog>=25.1.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.34.0",
    "opentelemetry-api>=1.30.0",
    "opentelemetry-sdk>=1.30.0",
]

[dependency-groups]
dev = [
    "pytest>=8.3.4",
    "pytest-asyncio>=0.25.3",
    "ruff>=0.9.6",
    "pyright>=1.1.394",
]

[tool.ruff]
target-version = "py314"
line-length = 88

[tool.ruff.lint]
select = [
    "E",   # pycodestyle errors
    "F",   # Pyflakes
    "I",   # isort imports
    "B",   # flake8-bugbear
    "UP",  # pyupgrade (enforces PEP 695 modern generics!)
    "S",   # flake8-bandit security checks
    "ASYNC", # flake8-async best practices (catches blocking calls in async!)
]

[tool.pyright]
pythonVersion = "3.14"
typeCheckingMode = "strict"
reportMissingTypeStubs = false
reportUnknownMemberType = true
reportUnusedCoroutine = "error"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
addopts = "-ra -q --strict-markers"
```

### 2. ملف خط أنابيب `.github/workflows/agent-ci-gate.yml`

```yaml
name: Agent Harness CI & Regression Gate

on:
  pull_request:
    branches: [ "main" ]
  push:
    branches: [ "main" ]

jobs:
  static-analysis-and-unit-tests:
    name: 1. Static Type Check (Pyright Strict) & VCR Unit Tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv & Python 3.14
        uses: astral-sh/setup-uv@v5
        with:
          enable-cache: true
          python-version: "3.14"

      - name: Sync Locked Dependencies
        run: uv sync --frozen

      - name: Lint & Security Audit (Ruff + Async/Bandit Rules)
        run: uv run ruff check src/ tests/

      - name: Strict Type Verification (Pyright)
        run: uv run pyright src/ tests/

      - name: Run Deterministic VCR Cassette Tests (Zero Network Cost)
        run: uv run pytest tests/unit -m "not live_eval"

  agent-trajectory-regression-gate:
    name: 2. Golden Dataset Trajectory & pass^k Evaluation Gate
    needs: static-analysis-and-unit-tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv & Python 3.14
        uses: astral-sh/setup-uv@v5
        with:
          enable-cache: true
          python-version: "3.14"

      - name: Sync Dependencies
        run: uv sync --frozen

      - name: Execute Multi-Trial Evaluation Harness (pass^3 >= 0.85, Trajectory F1 >= 0.90)
        run: uv run python -m tests.run_ci_evaluation_gate
```
