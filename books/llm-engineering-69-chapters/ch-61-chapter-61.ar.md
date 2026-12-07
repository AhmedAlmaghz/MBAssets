# <span class="chapter-number">61 / 69</span> الفصل 61: بنية LLMOps — Versioning وCanary Deployment وSemantic Caching {#chapter-61 .chapter-title}

![خريطة الفصل 61: الفصل 61: بنية LLMOps — Versioning وCanary Deployment وSemantic Caching](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-61.svg){.mind-map}

![مخطط مفاهيم الفصل 61: الفصل 61: بنية LLMOps — Versioning وCanary Deployment وSemantic Caching](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-61.svg){.concept-diagram}

## 1️⃣ لماذا يهمّك هذا؟

تخيّل هذا السيناريو: نشرت نموذجك المُحسَّن (الفصل 59) عبر vLLM (الفصل 60)، وكل شيء يعمل بسلاسة منذ أسبوعين. يأتيك فريق البحث بنموذج جديد "أفضل" وفق كل المقاييس الأكاديمية (MMLU أعلى بـ 3 نقاط!). تحمّسُ وتستبدل النموذج القديم بالكامل فورًا في الإنتاج يوم الجمعة مساءً...

صباح السبت، تنهال الشكاوى: النموذج الجديد يرفض بأدب مفرط أسئلة طبية بسيطة كان القديم يُجيب عنها بدقة، ويميل لإجابات أطول بثلاثة أضعاف مما يُبطئ النظام ويُضاعف التكلفة. لا يوجد طريق عودة سريع لأنك استبدلت النسخة القديمة بالكامل، ولا أحد يعرف بالضبط متى "كسرت" الأمور لأنك لم تُوثّق أي شيء بشكل منظم.

هذا بالضبط ما يحدث عندما تتعامل مع نموذج LLM مثل "سكريبت Python عادي تُحدّثه وتنسى"، بدلًا من التعامل معه كـ **أصل إنتاجي حرج (critical production asset)** يحتاج انضباطًا هندسيًا صارمًا. سؤال المقابلة الذي يكشف هذا الفارق:

> **"كيف تنشر تحديثًا لنموذج LLM في الإنتاج بحيث لو ظهرت مشكلة، تكتشفها خلال دقائق وتتراجع (rollback) خلال ثوانٍ، دون أن يتأثر أغلب المستخدمين إطلاقًا؟"**

الإجابة تجمع ثلاثة مفاهيم مترابطة: **Versioning** (تتبّع كل نسخة من النموذج والـ prompts كأصل منفصل قابل للمقارنة)، **Canary/Shadow Deployment** (اختبار التغيير على شريحة صغيرة قبل التعميم)، و**Semantic Caching** (تقليل الحمل والتكلفة والزمن عبر إعادة استخدام إجابات سابقة لأسئلة مشابهة دلاليًا). هذا الفصل هو خارطة طريقك الكاملة لبناء خط نشر LLMOps احترافي.

---


---

## 3️⃣ الشرح المتدرّج

### 🟢 طبقة الحدس (Intuition)

فكّر في كيفية إطلاق شركات الطيران تحديثًا جديدًا لنظام الطيار الآلي: لا يستبدلون النظام في كل طائرات الأسطول دفعة واحدة مساء الجمعة. بدلًا من ذلك:

1. **يُسجّلون كل تفصيلة** عن النسخة الجديدة (أي برمجية، أي إعدادات، متى، من وافق) — هذا هو **Versioning**.
2. **يختبرون في بيئة محاكاة أولًا** (Shadow) — النظام الجديد "يطير افتراضيًا" بالتوازي مع الطيار الحقيقي، دون أن يتحكم فعليًا، ونقارن قراراته.
3. **يُفعّلونه في طائرة واحدة تجريبية** (Canary) قبل الأسطول بالكامل، ويراقبون عن كثب.
4. **يحتفظون بالنظام القديم جاهزًا للعودة فورًا** (Blue-Green) إذا ظهرت أي مشكلة.

في عالم LLM، "الطائرة" هي نسبة من طلبات المستخدمين، و"الطيار الآلي" هو نموذجك. نفس الانضباط بالضبط، لأن الأخطاء هنا — رغم أنها أقل دراماتيكية من الطيران — تؤثر مباشرة على ثقة المستخدم وسمعة المنتج والتكلفة التشغيلية.

أما **Semantic Caching**، ففكّر فيه كموظف دعم فني ذكي يتذكر أنه أجاب قبل قليل على سؤال "كيف أُعيد ضبط كلمة المرور؟" بإجابة ممتازة. عندما يأتي سؤال جديد "نسيت الباسورد، كيف أرجّعها؟" — رغم اختلاف الصياغة تمامًا — يتعرّف الموظف الذكي أن **المعنى واحد** ويُعيد نفس الإجابة فورًا دون أن "يُفكّر" من جديد.

### 🟡 طبقة الآلية (رياضيات + كود)

#### أ) معادلة قرار Canary Rollout

عملية زيادة نسبة الحركة للنسخة الجديدة ليست عشوائية، بل تتبع معيار قرار صريح في كل مرحلة:

```
🟪  Promote_to_next_stage = True  if  ∀m ∈ Metrics: |Δm| ≤ threshold_m  AND  n_samples ≥ min_samples
```

> **الشرح الملاصق**: `Δm` هو الفرق بين قيمة المقياس `m` (مثل معدل الرفض، متوسط طول الإجابة، تقييم المستخدم، معدل الأخطاء) في النسخة الجديدة مقابل القديمة. لا نرفع النسبة إلى المرحلة التالية (مثلاً من 5% إلى 25%) إلا إذا كانت **كل** المقاييس المُراقَبة ضمن الحد المقبول، **وكان حجم العينة كافيًا إحصائيًا** (`n_samples ≥ min_samples`) لنثق أن الفرق ليس مجرد ضجيج عشوائي. هذا الشرط الثاني يُغفله كثيرون: الحكم على 20 طلبًا فقط قد يُعطي انطباعًا خاطئًا تمامًا.

#### ب) معادلة اختبار دلالي في Semantic Caching

```
🟪  cache_hit(query) = True  if  max_i cos_sim(embed(query), embed(cached_query_i)) ≥ τ_cache
```

> **الشرح الملاصق**: نحسب embedding للسؤال الجديد، ونقارنه بجيب التمام (cosine similarity) مع كل الأسئلة المخزَّنة سابقًا في الكاش (أو نبحث عبر فهرس متجهي بدل المقارنة الخطية الكاملة لكفاءة أعلى). إذا تجاوز أعلى تشابه عتبة `τ_cache` (تُضبط عادة بين 0.92-0.97 — عتبة عالية جدًا متعمَّدة)، نُعيد الإجابة المخزَّنة مباشرة دون أي نداء LLM. **لماذا عتبة عالية جدًا؟** لأن "التشابه الدلالي العالي لكن غير المتطابق" قد يُخفي فروقًا جوهرية في المعنى (مثل "كيف ألغي اشتراكي؟" مقابل "كيف أُجدِّد اشتراكي؟" — متشابهان دلاليًا جدًا لكن الإجابة الصحيحة متضادة تمامًا!). هذا بالضبط الخطر الذي يجب الحذر منه، ونناقشه في صندوق التعمّق.

### 🔴 صندوق التعمّق (قابل للتخطي)

**لماذا Shadow Deployment أكثر أمانًا من Canary في المرحلة الأولى، رغم أنه لا "يختبر" تفاعل المستخدم الحقيقي؟**

Canary يُعرِّض نسبة حقيقية من المستخدمين (ولو صغيرة) لمخاطر النسخة الجديدة — إذا كانت كارثية (مثل توليد محتوى ضار)، فإن حتى 1% من آلاف الطلبات يعني عشرات المستخدمين المتأثرين فعليًا. Shadow Deployment يحل هذا بالكامل: النسخة الجديدة تستقبل **نسخة طبق الأصل من كل طلب حقيقي** (أو عيّنة منه) وتُولّد إجابتها بالتوازي الكامل، لكن **هذه الإجابة لا تُرسَل للمستخدم إطلاقًا** — تُسجَّل فقط للمقارنة اللاحقة (آليًا عبر LLM-as-judge، أو بشريًا لعينة صغيرة). هذا يمنحك بيانات حقيقية 100% تمثيلية لحركة الإنتاج الفعلية، دون أي مخاطرة إطلاقًا على تجربة المستخدم. التكلفة: تُضاعف استهلاك حوسبة الاستدلال مؤقتًا (تُشغّل نموذجين لكل طلب)، وهذا سبب كونها مرحلة أولى قصيرة الأمد عادة (أيام قليلة) قبل الانتقال لـ Canary الحقيقي بنسب صغيرة متصاعدة.

**لماذا لا يكفي "معدل القبول البشري" وحده كمقياس في Canary، وما علاقة هذا بـ Multi-Armed Bandit؟**

في الأنظمة الأكثر تطورًا، بدلًا من قرار Canary الثنائي البسيط (إما 5% أو 25% أو 100%)، تُستخدم خوارزميات **Multi-Armed Bandit** (مثل Thompson Sampling) لتخصيص حركة المرور **ديناميكيًا** بين عدة نسخ من النموذج بناءً على أدائها المُلاحَظ في الوقت الفعلي — كل نسخة "ذراع" في آلة القمار، والنظام يتعلّم تلقائيًا تحويل المزيد من الحركة للذراع الأفضل أداءً دون الحاجة لقرار بشري يدوي في كل مرحلة. هذا يُسرّع عملية "اكتشاف الفائز" إحصائيًا بكفاءة أعلى من A/B Testing الثابت التقليدي، لكنه يتطلب بنية تحتية أكثر تعقيدًا (تتبع مكافآت فورية، تحديث توزيعات احتمالية باستمرار) — عادة ما يُؤجَّل هذا المستوى من التعقيد حتى يثبت الفريق نضجًا كافيًا في الأساسيات (Versioning + Canary اليدوي البسيط) أولًا.

---

## 4️⃣ مثال محلول End-to-End

سنبني نظام LLMOps متكاملًا: Model Registry للتتبع، Router يُقسِّم الحركة بين نسختين (Canary)، Shadow Logger للمقارنة الصامتة، ونظام Semantic Caching كامل.

### الجزء 1: Model Registry — تتبع النُسخ بشكل منظّم

```python
import hashlib
import json
import sqlite3
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, Dict
from enum import Enum


class DeploymentStage(Enum):
    SHADOW = "shadow"
    CANARY_5 = "canary_5pct"
    CANARY_25 = "canary_25pct"
    CANARY_50 = "canary_50pct"
    FULL = "full_100pct"
    ROLLED_BACK = "rolled_back"


@dataclass
class ModelVersion:
    """وحدة النشر الكاملة — ليست فقط أوزان النموذج بل كل ما يؤثر على المخرجات"""
    deployment_id: str
    model_checkpoint: str          # مثلاً: "llama-3.1-8b-instruct-ft-v3"
    prompt_template_hash: str      # hash لمحتوى system prompt — يكشف أي تغيير ولو بسيط
    config: Dict                   # temperature, max_tokens, top_p, إلخ
    retrieval_index_version: Optional[str] = None  # إصدار فهرس RAG إن وُجد
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    stage: str = DeploymentStage.SHADOW.value
    approved_by: Optional[str] = None


class ModelRegistry:
    """سجل مركزي لكل نسخة تم نشرها، مع تاريخ كامل للمراجعة والتدقيق"""

    def __init__(self, db_path: str = "model_registry.db"):
        self.conn = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS model_versions (
                deployment_id TEXT PRIMARY KEY,
                model_checkpoint TEXT, prompt_template_hash TEXT,
                config TEXT, retrieval_index_version TEXT,
                created_at TEXT, stage TEXT, approved_by TEXT
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS stage_transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT, from_stage TEXT, to_stage TEXT,
                timestamp TEXT, metrics_snapshot TEXT
            )
        """)
        self.conn.commit()

    @staticmethod
    def compute_prompt_hash(prompt_template: str) -> str:
        """أي تغيير ولو حرف واحد في الـ prompt ينتج hash مختلف — يمنع الأخطاء الصامتة"""
        return hashlib.sha256(prompt_template.encode()).hexdigest()[:12]

    def register_version(self, model_checkpoint: str, prompt_template: str,
                          config: Dict, retrieval_index_version: Optional[str] = None) -> ModelVersion:
        prompt_hash = self.compute_prompt_hash(prompt_template)
        deployment_id = f"{model_checkpoint}_{prompt_hash}_{int(datetime.utcnow().timestamp())}"

        version = ModelVersion(
            deployment_id=deployment_id, model_checkpoint=model_checkpoint,
            prompt_template_hash=prompt_hash, config=config,
            retrieval_index_version=retrieval_index_version,
        )

        self.conn.execute(
            "INSERT INTO model_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (version.deployment_id, version.model_checkpoint, version.prompt_template_hash,
             json.dumps(version.config), version.retrieval_index_version,
             version.created_at, version.stage, version.approved_by)
        )
        self.conn.commit()
        print(f"📋 نسخة جديدة مُسجَّلة: {deployment_id}")
        return version

    def transition_stage(self, deployment_id: str, new_stage: DeploymentStage, metrics: Dict):
        """الانتقال بين مراحل النشر، مع تسجيل اللقطة الكاملة للمقاييس وقت القرار"""
        cursor = self.conn.execute(
            "SELECT stage FROM model_versions WHERE deployment_id = ?", (deployment_id,)
        )
        row = cursor.fetchone()
        old_stage = row[0] if row else "unknown"

        self.conn.execute(
            "UPDATE model_versions SET stage = ? WHERE deployment_id = ?",
            (new_stage.value, deployment_id)
        )
        self.conn.execute(
            "INSERT INTO stage_transitions (deployment_id, from_stage, to_stage, timestamp, metrics_snapshot) "
            "VALUES (?, ?, ?, ?, ?)",
            (deployment_id, old_stage, new_stage.value, datetime.utcnow().isoformat(), json.dumps(metrics))
        )
        self.conn.commit()
        print(f"🔄 {deployment_id}: {old_stage} → {new_stage.value} | المقاييس: {metrics}")

    def get_audit_trail(self, deployment_id: str) -> list:
        """سجل تدقيق كامل - ضروري عند التحقيق في مشكلة إنتاجية لاحقًا"""
        cursor = self.conn.execute(
            "SELECT from_stage, to_stage, timestamp, metrics_snapshot FROM stage_transitions "
            "WHERE deployment_id = ? ORDER BY timestamp", (deployment_id,)
        )
        return [{"from": r[0], "to": r[1], "time": r[2], "metrics": json.loads(r[3])} for r in cursor.fetchall()]
```

### الجزء 2: Canary Router — توزيع الحركة بين نسختين

```python
import random
import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List
import time


@dataclass
class RequestMetrics:
    """المقاييس المُسجَّلة لكل طلب — أساس قرار الترقية أو التراجع"""
    deployment_id: str
    latency_ms: float
    error_occurred: bool
    response_length: int
    user_feedback: int = None  # 1 = إيجابي، -1 = سلبي، None = لم يُقيَّم


class CanaryRouter:
    """
    يوزّع الحركة بين نسخة stable ونسخة canary وفق نسبة مُعدَّة، ويسجّل مقاييس كل مسار
    بشكل حتمي (نفس المستخدم → نفس النسخة دائمًا) لضمان تجربة متّسقة لكل مستخدم
    """

    def __init__(self, stable_handler: Callable, canary_handler: Callable, canary_percentage: float = 0.05):
        self.stable_handler = stable_handler
        self.canary_handler = canary_handler
        self.canary_percentage = canary_percentage
        self.metrics_log: List[RequestMetrics] = []

    def _should_route_to_canary(self, user_id: str) -> bool:
        """
        توزيع حتمي (deterministic) بناءً على hash الـ user_id، وليس عشوائيًا بالكامل في كل طلب —
        هذا يضمن أن نفس المستخدم يبقى في نفس المجموعة طوال فترة التجربة (consistency)
        """
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        bucket = (hash_value % 10000) / 10000.0
        return bucket < self.canary_percentage

    def route(self, user_id: str, query: str, deployment_id_stable: str, deployment_id_canary: str) -> Dict:
        use_canary = self._should_route_to_canary(user_id)
        handler = self.canary_handler if use_canary else self.stable_handler
        deployment_id = deployment_id_canary if use_canary else deployment_id_stable

        start = time.time()
        error_occurred = False
        try:
            response = handler(query)
        except Exception as e:
            response = f"حدث خطأ: {str(e)}"
            error_occurred = True

        latency_ms = (time.time() - start) * 1000

        metric = RequestMetrics(
            deployment_id=deployment_id, latency_ms=latency_ms,
            error_occurred=error_occurred, response_length=len(response),
        )
        self.metrics_log.append(metric)

        return {"response": response, "deployment_id": deployment_id, "is_canary": use_canary}

    def compute_comparison_report(self) -> Dict:
        """تقرير مقارنة إحصائي بين stable وcanary — أساس قرار الترقية للمرحلة التالية"""
        stable_metrics = [m for m in self.metrics_log if not self._is_canary_metric(m)]
        canary_metrics = [m for m in self.metrics_log if self._is_canary_metric(m)]

        def summarize(metrics: List[RequestMetrics]) -> Dict:
            if not metrics:
                return {"count": 0}
            return {
                "count": len(metrics),
                "avg_latency_ms": sum(m.latency_ms for m in metrics) / len(metrics),
                "error_rate": sum(m.error_occurred for m in metrics) / len(metrics),
                "avg_response_length": sum(m.response_length for m in metrics) / len(metrics),
            }

        return {"stable": summarize(stable_metrics), "canary": summarize(canary_metrics)}

    def _is_canary_metric(self, metric: RequestMetrics) -> bool:
        return "canary" in metric.deployment_id.lower()


def should_promote_canary(report: Dict, min_samples: int = 100,
                            max_latency_increase_pct: float = 20.0,
                            max_error_rate_increase: float = 0.02) -> tuple[bool, str]:
    """
    تطبيق معادلة القرار من القسم الرياضي: كل الشروط يجب أن تتحقق معًا
    """
    stable, canary = report["stable"], report["canary"]

    if canary.get("count", 0) < min_samples:
        return False, f"عينة غير كافية ({canary.get('count', 0)} < {min_samples})"

    if stable.get("count", 0) == 0:
        return False, "لا توجد بيانات stable للمقارنة"

    latency_increase_pct = ((canary["avg_latency_ms"] - stable["avg_latency_ms"]) / stable["avg_latency_ms"]) * 100
    if latency_increase_pct > max_latency_increase_pct:
        return False, f"زيادة زمن استجابة مفرطة: {latency_increase_pct:.1f}%"

    error_rate_increase = canary["error_rate"] - stable["error_rate"]
    if error_rate_increase > max_error_rate_increase:
        return False, f"زيادة معدل أخطاء مفرطة: {error_rate_increase*100:.1f} نقطة مئوية"

    return True, "كل المقاييس ضمن الحدود المقبولة ✅"
```

### الجزء 3: Semantic Cache كامل

```python
import numpy as np
import faiss
import time
import json
from dataclasses import dataclass
from typing import Optional, List
from sentence_transformers import SentenceTransformer


@dataclass
class CacheEntry:
    query: str
    response: str
    embedding: np.ndarray
    hit_count: int = 0
    created_at: float = 0.0


class SemanticCache:
    """
    كاش دلالي: يعيد إجابات لأسئلة مشابهة دلاليًا دون نداء LLM جديد
    عتبة التشابه عالية جدًا متعمَّدة لتجنّب إجابات خاطئة لأسئلة مختلفة المعنى
    """

    def __init__(self, similarity_threshold: float = 0.95, max_cache_size: int = 10000):
        self.embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.threshold = similarity_threshold
        self.max_cache_size = max_cache_size
        self.entries: List[CacheEntry] = []
        self.index = None
        self._dim = self.embedder.get_sentence_embedding_dimension()
        self._rebuild_index()

        # إحصائيات لمراقبة فعالية الكاش (ضرورية لإثبات قيمته أو اكتشاف مشاكله)
        self.total_queries = 0
        self.cache_hits = 0

    def _rebuild_index(self):
        self.index = faiss.IndexFlatIP(self._dim)
        if self.entries:
            embeddings = np.stack([e.embedding for e in self.entries]).astype("float32")
            self.index.add(embeddings)

    def lookup(self, query: str) -> Optional[Dict]:
        """البحث عن سؤال مشابه دلاليًا في الكاش قبل اللجوء لـ LLM"""
        self.total_queries += 1
        if not self.entries:
            return None

        query_embedding = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(query_embedding, k=1)

        top_score, top_idx = scores[0][0], indices[0][0]
        if top_idx != -1 and top_score >= self.threshold:
            matched_entry = self.entries[top_idx]
            matched_entry.hit_count += 1
            self.cache_hits += 1
            return {
                "response": matched_entry.response,
                "matched_query": matched_entry.query,
                "similarity": float(top_score),
                "from_cache": True,
            }
        return None

    def store(self, query: str, response: str):
        """تخزين زوج (سؤال، إجابة) جديد بعد نداء LLM حقيقي"""
        embedding = self.embedder.encode([query], normalize_embeddings=True)[0].astype("float32")
        entry = CacheEntry(query=query, response=response, embedding=embedding, created_at=time.time())
        self.entries.append(entry)

        if len(self.entries) > self.max_cache_size:
            # إزالة الأقل استخدامًا (LFU مبسّط) عند امتلاء الكاش
            self.entries.sort(key=lambda e: e.hit_count)
            self.entries.pop(0)

        self._rebuild_index()

    def get_hit_rate(self) -> float:
        return self.cache_hits / self.total_queries if self.total_queries > 0 else 0.0


class CachedLLMService:
    """تغليف كامل: يتحقق من الكاش أولًا، ويستدعي LLM فقط عند الحاجة الفعلية"""

    def __init__(self, llm_call_fn, cache: SemanticCache):
        self.llm_call_fn = llm_call_fn
        self.cache = cache
        self.total_cost_saved_calls = 0

    def answer(self, query: str) -> Dict:
        cached = self.cache.lookup(query)
        if cached:
            self.total_cost_saved_calls += 1
            print(f"⚡ Cache HIT (تشابه={cached['similarity']:.3f}) مع: '{cached['matched_query']}'")
            return {"answer": cached["response"], "source": "cache", "latency_ms": 2}  # الكاش شبه فوري

        start = time.time()
        response = self.llm_call_fn(query)
        latency_ms = (time.time() - start) * 1000

        self.cache.store(query, response)
        print(f"🔵 Cache MISS → نداء LLM جديد ({latency_ms:.0f}ms)")
        return {"answer": response, "source": "llm", "latency_ms": latency_ms}


# ───────────── تشغيل تجريبي متكامل ─────────────
if __name__ == "__main__":
    def mock_llm_call(query: str) -> str:
        """محاكاة نداء LLM بطيء ومكلف لأغراض العرض"""
        time.sleep(0.5)
        return f"إجابة مُولَّدة فعليًا لسؤال: '{query}'"

    cache = SemanticCache(similarity_threshold=0.90)
    service = CachedLLMService(mock_llm_call, cache)

    queries = [
        "كيف أُعيد ضبط كلمة المرور؟",
        "كيف أرجّع الباسورد تاعي؟",          # إعادة صياغة دلالية قريبة جدًا - يجب أن تضرب الكاش
        "ما هي سياسة استرجاع الأموال؟",      # سؤال مختلف تمامًا - cache miss
        "نسيت كلمة السر، كيف أستعيدها؟",     # قريبة جدًا من السؤال الأول أيضًا
    ]

    for q in queries:
        result = service.answer(q)
        print(f"  → {result['answer'][:50]}... (المصدر: {result['source']})\n")

    print(f"📊 معدل إصابة الكاش الإجمالي: {cache.get_hit_rate()*100:.1f}%")
    print(f"💰 عدد نداءات LLM الموفَّرة: {service.total_cost_saved_calls}")
```

### الجزء 4: التكامل الكامل — سيناريو نشر واقعي من البداية للنهاية

```python
# deployment_workflow.py
"""محاكاة سير عمل كامل: من تسجيل نسخة جديدة حتى الترقية الكاملة أو التراجع"""

registry = ModelRegistry()

# 1. تسجيل النسخة الحالية المستقرة (stable) والنسخة الجديدة (candidate)
stable_version = registry.register_version(
    model_checkpoint="llama-3.1-8b-v2",
    prompt_template="أنت مساعد مفيد ودقيق...",
    config={"temperature": 0.3, "max_tokens": 300},
)

candidate_version = registry.register_version(
    model_checkpoint="llama-3.1-8b-v3-finetuned",
    prompt_template="أنت مساعد مفيد ودقيق ومختصر...",  # تغيير طفيف → hash مختلف تلقائيًا
    config={"temperature": 0.3, "max_tokens": 300},
)

# 2. بدء بمرحلة Canary 5%
router = CanaryRouter(
    stable_handler=lambda q: f"[stable] رد على: {q}",
    canary_handler=lambda q: f"[canary] رد على: {q}",
    canary_percentage=0.05,
)
registry.transition_stage(candidate_version.deployment_id, DeploymentStage.CANARY_5, {"initial": True})

# 3. محاكاة حركة مرور حقيقية (في الإنتاج: هذا يأتي من طلبات المستخدمين الفعلية)
import random
for i in range(500):
    user_id = f"user_{random.randint(1, 200)}"
    router.route(user_id, f"سؤال رقم {i}", stable_version.deployment_id, candidate_version.deployment_id)

# 4. تقييم القرار: هل نرقّي للمرحلة التالية؟
report = router.compute_comparison_report()
can_promote, reason = should_promote_canary(report, min_samples=20)

print(f"\n📊 تقرير المقارنة: {json.dumps(report, indent=2, ensure_ascii=False)}")
print(f"🎯 قرار الترقية: {'✅ تُرقَّى' if can_promote else '❌ لا تُرقَّى'} — السبب: {reason}")

if can_promote:
    registry.transition_stage(candidate_version.deployment_id, DeploymentStage.CANARY_25, report)
else:
    registry.transition_stage(candidate_version.deployment_id, DeploymentStage.ROLLED_BACK, report)
```

---

## 5️⃣ 💡 نصائح وحيل من خبرة عملية

- **سجّل hash الـ prompt دائمًا، ولو كان التغيير "بسيطًا"**: تجربة ميدانية شائعة جدًا هي أن تعديل كلمة واحدة في system prompt يُغيّر سلوك النموذج بشكل جوهري وغير متوقع — بدون versioning صريح للـ prompt، ستبحث عن السبب في المكان الخطأ لساعات.
- **استخدم توزيعًا حتميًا (deterministic) للمستخدمين بين stable/canary وليس عشوائيًا بالكامل**: هذا يضمن تجربة متّسقة لنفس المستخدم طوال فترة الاختبار، ويجعل تحليل ملاحظات المستخدمين (feedback) أكثر دقة لأنها ليست "مختلطة" بين النسختين لنفس الشخص.
- **ابدأ دائمًا بـ Shadow قبل Canary** للتغييرات الجوهرية (نموذج جديد كليًا، وليس مجرد ضبط معامل صغير) — التكلفة الإضافية المؤقتة تستحق تمامًا تجنّب مخاطرة حقيقية على المستخدمين.
- **اضبط عتبة Semantic Cache بعناية فائقة واختبرها على أسئلة "فخ" متعمَّدة**: أسئلة متشابهة لفظيًا لكن متضادة معنى (مثل الاشتراك/الإلغاء) يجب أن تُثبت أنها **لا** تضرب الكاش خطأً قبل تفعيله في الإنتاج.
- **لا تخزّن إجابات تحتوي معلومات خاصة بمستخدم معين في Semantic Cache المشترك**: "ما رصيد حسابي؟" إجابتها تختلف لكل مستخدم، فتخزينها كإجابة عامة قابلة للاسترجاع لمستخدمين آخرين كارثة أمنية وخصوصية محتملة.
- **اجعل معيار التراجع (rollback criteria) مُوثَّقًا ومُتفقًا عليه *قبل* بدء Canary**، وليس نقاشًا مرتجلًا أثناء أزمة حقيقية تحت ضغط الوقت.

---

## 6️⃣ ⚠️ أخطاء شائعة ومصائد

| الخطأ | لماذا يحدث | الحل |
|---|---|---|
| **نشر "الكل أو لا شيء" دون مرحلة Canary** | ضغط الوقت أو ثقة زائدة في نتائج الاختبار الأوفلاين | التزم بمراحل تدريجية حتى لو بدت بطيئة، خصوصًا للتغييرات الجوهرية |
| **الحكم على نجاح Canary من عينة صغيرة جدًا** | تسرّع في الترقية دون انتظار دلالة إحصائية كافية | طبّق `min_samples` صريح في معادلة القرار، لا تعتمد على "الشعور" |
| **عتبة Semantic Cache منخفضة جدًا** (مثل 0.80) | محاولة "زيادة معدل الإصابة" لتوفير تكلفة أكبر | اختبر العتبة على أزواج أسئلة متضادة المعنى لكن متشابهة لفظيًا قبل أي تخفيض |
| **عدم تتبّع hash الـ prompt بجانب checkpoint النموذج** | التركيز فقط على "إصدار النموذج" كوحدة النشر الوحيدة | اعتبر (نموذج + prompt + config) وحدة نشر واحدة غير قابلة للفصل |
| **توزيع عشوائي غير حتمي بين stable/canary** | استخدام `random.random()` مباشرة لكل طلب | استخدم hashing حتمي بناءً على `user_id` لضمان اتساق تجربة كل مستخدم |
| **تخزين إجابات خاصة بالمستخدم في كاش دلالي مشترك** | عدم التمييز بين أسئلة عامة وأسئلة شخصية | افصل الكاش: عام (قابل للمشاركة) وخاص بكل مستخدم (معزول تمامًا) |

---

## 7️⃣ ⚖️ جدول مقارنة استراتيجيات النشر

| الاستراتيجية | مستوى المخاطرة | سرعة الاكتشاف | التكلفة الإضافية | الاستخدام الأمثل |
|---|---|---|---|---|
| **Shadow Deployment** | شبه معدومة (لا يرى المستخدم المخرجات) | بطيئة نسبيًا (تحتاج مقارنة لاحقة) | عالية (تشغيل مزدوج) | تغييرات جوهرية عالية الخطورة (نموذج جديد كليًا) |
| **Canary (تدريجي)** | منخفضة، متصاعدة بعناية | سريعة إلى متوسطة | منخفضة | معظم التحديثات الروتينية (fine-tuning جديد، تعديل prompt) |
| **Blue-Green** | منخفضة (rollback فوري) | فورية عند الاكتشاف | عالية (نسختان كاملتان جاهزتان دائمًا) | تحديثات حرجة تتطلب ضمان توقف صفري (zero-downtime) |
| **Multi-Armed Bandit** | منخفضة، تتكيف ديناميكيًا | سريعة جدًا (تعلّم مستمر) | تعقيد هندسي عالٍ | فرق ناضجة تختبر عدة نسخ (A/B/C/D) باستمرار |
| **"الكل أو لا شيء" (غير مُوصى به)** | عالية جدًا | بطيئة (بعد وقوع الضرر) | منخفضة ظاهريًا، عالية فعليًا | لا يُنصح به إطلاقًا في إنتاج جدي |

---

## 8️⃣ ✅ Checklist أفضل الممارسات

- [ ] سجّلت كل نسخة منشورة في Model Registry مع hash للـ prompt وconfig كامل، وليس فقط اسم checkpoint النموذج
- [ ] حدّدت معيار التراجع (rollback criteria) الكمي **قبل** بدء أي مرحلة Canary، موثّقًا ومتفقًا عليه مسبقًا
- [ ] بدأت بـ Shadow Deployment للتغييرات الجوهرية قبل تعريض أي مستخدم حقيقي للنسخة الجديدة
- [ ] استخدمت توزيعًا حتميًا (بناءً على user_id) بين stable وcanary لضمان تجربة متّسقة لكل مستخدم
- [ ] فرضت حدًا أدنى لحجم العينة (`min_samples`) قبل اتخاذ أي قرار ترقية إحصائيًا
- [ ] اختبرت عتبة Semantic Cache على أزواج أسئلة متضادة المعنى لكن متشابهة لفظيًا
- [ ] فصلت الكاش الدلالي العام عن أي معلومات خاصة بمستخدم فردي
- [ ] راقبت `cache_hit_rate` باستمرار كمؤشر لفعالية الكاش وليس "ضبطه ونسيانه"
- [ ] وثّقت سجل تدقيق كامل (audit trail) لكل انتقال بين مراحل النشر
- [ ] اختبرت فعليًا سيناريو التراجع (rollback) قبل الحاجة الفعلية له تحت ضغط أزمة حقيقية

---

## 9️⃣ 🎯 أسئلة مقابلات وإجابات نموذجية

**س1: ما الفرق بين Shadow Deployment وCanary Deployment، ومتى تستخدم كل منهما؟**

> في Shadow Deployment، النسخة الجديدة تُشغَّل بالتوازي الكامل مع كل (أو عيّنة من) حركة المرور الحقيقية، لكن إجاباتها **لا تُرسَل للمستخدم إطلاقًا** — تُسجَّل فقط للمقارنة اللاحقة، فالمخاطرة على تجربة المستخدم شبه معدومة. في Canary، نسبة صغيرة حقيقية من المستخدمين **تتفاعل فعليًا** مع النسخة الجديدة وترى مخرجاتها، مما يعني مخاطرة محدودة لكن حقيقية. أستخدم Shadow أولًا للتغييرات عالية الخطورة (نموذج جديد كليًا، تغيير معماري جوهري) للحصول على بيانات مقارنة آمنة تمامًا، ثم أنتقل لـ Canary التدريجي بمجرد الثقة الأولية، لأن Canary يكشف أيضًا جوانب لا يكشفها Shadow مثل رضا المستخدم الفعلي وسلوكه التفاعلي الحقيقي مع الإجابات.

**س2: صمّم معيار كمي تستخدمه لتقرير ترقية Canary من 5% إلى 25% من حركة المرور.**

> المعيار يجب أن يجمع شرطين إلزاميين معًا: أولًا، كفاية العينة الإحصائية — لا أتخذ قرارًا قبل الوصول لحد أدنى من عدد الطلبات المُعالَجة عبر النسخة الجديدة (مثلًا 100-500 طلب حسب حساسية التطبيق) لتجنّب الحكم على ضجيج عشوائي. ثانيًا، أن تكون كل المقاييس المُراقَبة (معدل الأخطاء، متوسط زمن الاستجابة، مقاييس جودة مُحدَّدة مثل معدل الرفض أو طول الإجابة) ضمن حدود مقبولة محدَّدة مسبقًا مقارنة بالنسخة المستقرة — وليس مقياسًا واحدًا فقط، لأن تحسّن مقياس وتدهور آخر بشكل خفي قد يمر دون ملاحظة إذا اعتمدت على معيار واحد معزول.

**س3: كيف تصمم Semantic Cache آمنًا يتجنب إرجاع إجابة خاطئة لسؤال مختلف المعنى رغم تشابهه اللفظي؟**

> أستخدم عتبة تشابه دلالي عالية جدًا ومتحفظة (عادة 0.93 فأعلى، أعلى بكثير من العتبات المستخدمة في RAG العادي)، وأختبرها صراحة على مجموعة "أزواج فخ" مُعدَّة يدويًا — أسئلة متشابهة لفظيًا لكن متضادة أو مختلفة جوهريًا في المعنى المطلوب (كالاشتراك مقابل الإلغاء، أو الاسترداد مقابل عدم الاسترداد). بالإضافة لذلك، أفصل تمامًا بين الكاش العام (أسئلة سياسات/معلومات ثابتة لا تتعلق بمستخدم معين، قابلة للمشاركة بأمان) والكاش الخاص بكل مستخدم (معلومات شخصية، لا تُشارك إطلاقًا بين المستخدمين)، وأراقب معدل الإصابة باستمرار مع مراجعة دورية عشوائية لعينة من "الإصابات" (cache hits) للتأكد من صحتها الفعلية وليس فقط تشابهها الرقمي.

**س4: ما أهمية ربط hash الـ prompt template بإصدار النموذج في Model Registry، وليس الاكتفاء بتتبع أوزان النموذج فقط؟**

> لأن مخرجات نظام LLM في الإنتاج تتحدد بثلاثة عوامل مجتمعة: أوزان النموذج، نص الـ prompt (system prompt والقوالب المستخدمة)، وإعدادات التوليد (temperature, max_tokens, إلخ). تغيير أي واحد منها — حتى بدون تغيير النموذج نفسه إطلاقًا — يُغيّر سلوك النظام بشكل قد يكون جوهريًا. إذا تتبعت فقط إصدار النموذج، فعند ظهور مشكلة لاحقًا، ستفترض خطأً أن "النموذج هو نفسه لم يتغيّر" بينما المشكلة فعليًا في تعديل بسيط نسيه أحدهم في الـ prompt دون توثيق. اعتبار (نموذج + prompt + config) كوحدة نشر واحدة غير قابلة للفصل، مع hash صريح يكشف أي تغيير ولو طفيف، هو ما يمنحك قدرة تشخيص وتدقيق دقيقة وموثوقة.

**س5: فريقك يستخدم A/B testing تقليديًا ثابت النسب (50/50) لمقارنة نموذجين. لماذا قد تقترح Multi-Armed Bandit بدلًا من ذلك، وما التكلفة الهندسية لهذا القرار؟**

> A/B Testing الثابت يُخصص نسبة متساوية للنسختين طوال فترة التجربة الكاملة حتى الوصول لدلالة إحصائية كافية، مما يعني أنك "تُضحّي" بتجربة نصف المستخدمين على نسخة قد تكون أسوأ طوال كامل فترة الاختبار. Multi-Armed Bandit (كـ Thompson Sampling) يُعدِّل توزيع الحركة ديناميكيًا وباستمرار بناءً على الأداء المُلاحَظ فعليًا، موجّهًا حركة مرور أكبر تدريجيًا نحو النسخة الأفضل أداءً أثناء التجربة نفسها، مما يقلل "الندم التراكمي" (cumulative regret) الناتج عن تعريض مستخدمين لنسخة أسوأ لفترة أطول من اللازم. التكلفة الهندسية: يتطلب بنية تحتية لتتبع المكافآت (rewards) في الوقت الفعلي، تحديث مستمر لتوزيعات احتمالية لكل "ذراع"، ومراقبة أكثر تعقيدًا من قرار Canary الثنائي البسيط — لذا أوصي به فقط بعد أن يُثبت الفريق نضجًا تشغيليًا كافيًا في أساسيات Versioning وCanary اليدوي أولًا.

---

## 🔟 🧪 تمرين عملي (Mini-Project)

**المهمة**: وسّع نظام `deployment_workflow.py` ليشمل سيناريو فشل حقيقي وتراجعًا كاملاً:

1. عدّل محاكاة `canary_handler` لتُنتج معدل أخطاء مرتفعًا عمدًا (10% من الطلبات تفشل) بعد أول 100 طلب، لمحاكاة مشكلة تظهر تدريجيًا أثناء مرحلة Canary (وليس فورًا من البداية — هذا أكثر واقعية).
2. أضف دالة `monitor_and_auto_rollback()` تفحص التقرير كل N طلب (مثلاً كل 50 طلبًا)، وتستدعي `registry.transition_stage(..., DeploymentStage.ROLLED_BACK, ...)` تلقائيًا بمجرد تجاوز معدل الأخطاء الحد المسموح، **دون انتظار اكتمال كل الطلبات الخمسمئة**.
3. اطبع سجل التدقيق الكامل (`get_audit_trail`) في النهاية، وتحقق أنه يُظهر بوضوح: متى بدأت المرحلة، متى اكتُشفت المشكلة، ومتى حدث التراجع — كأنك تُحضّر تقريرًا لفريقك يشرح "ماذا حدث بالضبط ومتى".
4. **تحدٍ إضافي**: أضف إلى `SemanticCache` آلية "إبطال تلقائي" (invalidation) تحذف كل الإدخالات المرتبطة بنسخة `deployment_id` معينة عند حدوث rollback لها — لأن إجابات مُخزَّنة من نسخة مُتراجَع عنها قد تكون غير موثوقة أيضًا.

---

## 1️⃣1️⃣ 🔗 جسر للفصل التالي

بنينا نظامًا للنشر الآمن والتراجع السريع، لكن كل هذا يعتمد على افتراض ضمني: **أننا نملك مقاييس موثوقة نراقبها في الوقت الفعلي**. لكن كيف نعرف أصلًا أن جودة النموذج "تنحرف" (drift) بصمت مع مرور الأسابيع، حتى لو لم ننشر أي تحديث جديد؟ وكيف نُنشئ لوحة مراقبة (dashboard) حقيقية تُنبّهنا تلقائيًا قبل أن يشتكي المستخدمون؟

في الفصل القادم، **الفصل 62: المراقبة — Drift Detection وLangSmith/Langfuse/Arize Phoenix**، سنغوص في عالم مراقبة أنظمة LLM الإنتاجية: كيف نكتشف انحراف توزيع المدخلات أو جودة المخرجات بمرور الوقت، وكيف نستخدم أدوات المراقبة المتخصصة الحديثة لبناء رؤية شاملة ومستمرة لصحة نظامنا على مدار الساعة.

---

## 1️⃣2️⃣ 📚 مراجع للتعمّق

**الأوراق البحثية والمصادر الأساسية:**
- Sculley, D., et al. (2015). *"Hidden Technical Debt in Machine Learning Systems"*. NeurIPS 2015 — الورقة الكلاسيكية التي أسّست لفهم مخاطر "الديون التقنية" في أنظمة ML الإنتاجية، بما فيها نقص الـ versioning الصارم
- Google Cloud Architecture Center: *"MLOps: Continuous delivery and automation pipelines in machine learning"* — إطار مرجعي شامل لمراحل النشر التدريجي

**مصادر إضافية:**
- Russo, D., et al. (2018). *"A Tutorial on Thompson Sampling"*. Foundations and Trends in Machine Learning — الخلفية الرياضية الكاملة لـ Multi-Armed Bandit المذكورة في صندوق التعمّق
- GPTCache (مشروع مفتوح المصدر لـ Semantic Caching جاهز للإنتاج): github.com/zilliztech/GPTCache
- Bahri, D., et al. (2022). *"Shadow Testing for Machine Learning Systems"* — دراسات حالة عملية لتطبيق Shadow Deployment في أنظمة ML كبيرة
- وثائق MLflow Model Registry (أداة عامة قابلة للتكيّف مع LLMs): mlflow.org/docs/latest/model-registry.html
- Martin Fowler's Blog: *"BlueGreenDeployment"* و*"CanaryRelease"* — المراجع الهندسية الكلاسيكية لهذه الأنماط في سياق الهندسة البرمجية العامة قبل تطبيقها على LLMs تحديدًا

---

✅ انتهى الفصل 61. أخبرني متى تريد المتابعة إلى الفصل 62: المراقبة — Drift Detection وLangSmith/Langfuse/Arize Phoenix! 🚀

=======================================================================================

---

- **تجربة Python:** [`chapter_61.py`](../../../book_code/examples/chapters/chapter_61.py)
- **دفتر تفاعلي:** [`chapter_61.ipynb`](../../../book_code/notebooks/chapters/chapter_61.ipynb)
