# <span class="chapter-number">62 / 69</span> الفصل 62: كشف انحراف البيانات والمفهوم — الحارس الصامت لجودة النموذج في الإنتاج {#chapter-62 .chapter-title}

![خريطة الفصل 62: الفصل 62: كشف انحراف البيانات والمفهوم — الحارس الصامت لجودة النموذج في الإنتاج](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/mindmaps/chapter-62.svg){.mind-map}

![مخطط مفاهيم الفصل 62: الفصل 62: كشف انحراف البيانات والمفهوم — الحارس الصامت لجودة النموذج في الإنتاج](https://raw.githubusercontent.com/AhmedAlmaghz/LLM-Pro-Book/main/book/assets/concepts/chapter-62.svg){.concept-diagram}

## 1. لماذا يهمّك هذا؟

تخيّل أنك تُدير فريق هندسة LLM في شركة تجارة إلكترونية. قبل ستة أشهر، أطلقتم مساعدًا ذكيًا للرد على استفسارات العملاء، وكانت النتائج ممتازة: معدل حل المشكلات من أول تفاعل (first-contact resolution) تجاوز 85%، ولوحة المراقبة (Grafana) تُظهر خطأ خادم صفرًا تقريبًا، وزمن استجابة ثابتًا تحت 400 مللي ثانية. كل مؤشر تقني "أخضر".

لكن الأسبوع الماضي، وصلتك شكوى من مدير خدمة العملاء: "عدد التذاكر المُصعَّدة لموظفين بشريين تضاعف خلال الشهرين الماضيين، والعملاء يشتكون أن المساعد 'لا يفهم' أسئلتهم." تفحصت لوحات المراقبة التقنية فورًا — لا شيء غير طبيعي. الخادم يعمل، زمن الاستجابة ثابت، معدل الأخطاء صفر تقريبًا. **النموذج نفسه لم يتغيّر سطر كود واحد فيه منذ الإطلاق.** فكيف تدهور أداؤه؟

الإجابة، كما ستكتشف بالتحقيق، هي أن الشركة أطلقت خط منتجات جديدًا تمامًا (قبل شهرين) بمصطلحات ومشكلات وأنماط استفسار لم يرها المساعد إطلاقًا أثناء تطويره أو تقييمه — توزيع المُدخلات تغيّر جذريًا، لكن لا شيء في البنية التحتية "أعلن" عن هذا التغيير. هذه هي **المشكلة الأخطر في أنظمة ML/LLM الإنتاجية**: الفشل الصامت (silent failure) — نموذج يستمر في العمل تقنيًا بلا أي عطل ظاهر، بينما تتدهور جودته الفعلية تدريجيًا وبلا صوت، حتى يكتشفها البشر متأخرين جدًا عبر شكاوى تراكمية. هذا الفصل يُعلِّمك كيف تبني "جهاز إنذار مبكر" رياضي يكتشف هذا التدهور **قبل** أن يصل لمكتب مدير خدمة العملاء غاضبًا.

---


---

## 3. الشرح المتدرّج

### 🟢 المستوى الحدسي: ثلاثة أنواع من "التغيّر الصامت"

قبل الدخول في الرياضيات، لنُفرِّق بوضوح بين ثلاثة مفاهيم كثيرًا ما تُخلَط ببعضها:

**Data Drift (انحراف البيانات):** توزيع **المُدخلات** نفسها يتغيّر، لكن العلاقة بين المُدخل والمخرج الصحيح تبقى كما هي. مثال: عملاؤك بدؤوا يكتبون استفسارات أطول وأكثر تفصيلاً (ربما بسبب تغيير في واجهة الموقع)، لكن "الإجابة الصحيحة" لنفس نوع المشكلة لم تتغيّر.

**Concept Drift (انحراف المفهوم):** **العلاقة نفسها** بين المُدخل والمخرج الصحيح تتغيّر، حتى لو بقي توزيع المُدخلات ثابتًا تمامًا. مثال: نفس السؤال بالضبط "هل يمكنني إرجاع هذا المنتج؟" — لكن سياسة الإرجاع تغيّرت الشهر الماضي، فالإجابة "الصحيحة" اليوم مختلفة عن الإجابة الصحيحة قبل شهرين.

**Prediction Drift (انحراف التنبؤات):** توزيع **مخرجات النموذج نفسها** يتغيّر بمرور الوقت. هذا أحيانًا عرَض لأحد النوعين أعلاه، وأحيانًا إشارة مبكرة مفيدة حتى قبل أن تتمكن من تأكيد سببه الجذري.

لماذا هذا التمييز مهم عمليًا؟ لأن **الحل يختلف جذريًا** حسب النوع: Data Drift غالبًا يُعالَج بتوسيع بيانات التقييم/التدريب لتغطية الأنماط الجديدة؛ Concept Drift يحتاج تحديث المعرفة الأساسية نفسها (قاعدة معرفة RAG محدَّثة، أو إعادة ضبط دقيق على حقائق جديدة) — إعادة تدريب النموذج على نفس البيانات القديمة لن يحل Concept Drift لأن المشكلة ليست في النموذج بل في أن "الحقيقة" الخارجية تغيّرت.

### 🟡 الآلية والرياضيات: كيف نقيس الانحراف رقميًا؟

#### أ) الطرق الإحصائية الكلاسيكية

**مؤشر استقرار التوزيع (PSI — Population Stability Index):**

```
PSI = Σᵢ (Actual_i - Expected_i) · ln(Actual_i / Expected_i)
```

حيث `Actual_i` و`Expected_i` هما النسبة المئوية للعينات ضمن الحاوية (bin) رقم `i` في بيانات الإنتاج الحالية مقابل بيانات مرجعية (baseline). قاعدة التفسير العملية المُتَّبعة صناعيًا:

| قيمة PSI | التفسير |
|---|---|
| < 0.1 | استقرار جيد، لا حاجة لقلق |
| $0.1 \le PSI < 0.25$ | انحراف متوسط، يستحق المراقبة الدقيقة |
| $\ge 0.25$ | انحراف كبير، يستوجب تدخلاً |

**تباعد Kullback-Leibler (KL Divergence):** `D_KL(P‖Q) = Σ P(x)·log(P(x)/Q(x))` — مشابه لـPSI لكنه غير متماثل رياضيًا، ومُفضَّل أحيانًا لأنه مرتبط نظريًا بالإنتروبيا (وبالتالي بخسارة النموذج نفسها عبر cross-entropy).

**اختبار كولموغوروف-سميرنوف (KS-test):** لمتغيّرات مستمرة (مثل طول الاستعلام بالرموز، زمن الاستجابة)، يقيس أقصى مسافة بين دالتي التوزيع التراكمي (CDF) لعيّنتين، مع قيمة p-value تُحدِّد الدلالة الإحصائية للفرق.

**المشكلة الجوهرية لهذه الطرق الثلاث مع بيانات LLM:** كلها مُصمَّمة أصلًا لبيانات **عددية منخفضة الأبعاد** (feature واحد أو بضعة features). لكن مُدخلات LLM هي **نصوص** — لا يوجد "feature" واحد واضح لحساب PSI عليه مباشرة. الحل: تطبيقها إما على **خصائص مُشتقَّة** من النص (طول الاستعلام، عدد الأسئلة في الجملة، درجة شعور (sentiment)، توزيع المواضيع)، أو — وهذا الأهم لأنظمة LLM — على **الأبعاد المُختزَلة لتضمينات (embeddings)** النص عبر PCA أولاً.

#### ب) الكشف القائم على التصنيف (Classifier-Based Drift Detection)

هذه التقنية، الموصوفة بتفصيل في ورقة Rabanser et al. "Failing Loudly" (2019)، أنيقة جدًا وفعّالة بشكل خاص لبيانات عالية الأبعاد مثل تضمينات النص:

**الفكرة:** دع عيّنة من بيانات الفترة المرجعية (Reference) تحمل تسمية `0`، وعيّنة من بيانات الإنتاج الحالية (Production) تحمل تسمية `1`. درّب مُصنِّفًا ثنائيًا بسيطًا (Logistic Regression أو Random Forest) للتمييز بين المجموعتين. ثم احسب دقة (أو AUC) هذا المُصنِّف على بيانات اختبار محجوزة:

- إذا كانت **$AUC \approx 0.5$** (أداء مُصنِّف عشوائي تمامًا) ⇒ المُصنِّف **لا يستطيع التمييز** بين الفترتين ⇒ لا يوجد انحراف ذو دلالة.
- إذا كانت **AUC بعيدة جدًا عن 0.5** (مثلاً 0.85) ⇒ المُصنِّف يستطيع بسهولة معرفة "هذه العيّنة من الإنتاج الحالي" ⇒ يوجد انحراف واضح وقابل للتمييز إحصائيًا.

ميزة هذه الطريقة: تعمل مباشرة على أي تمثيل عددي عالي الأبعاد (مثل تضمينات 768 أو 1536 بُعدًا) دون الحاجة لاختزاله يدويًا، وتُعطيك أيضًا **تفسيرًا** (عبر أهمية الميزات/الأبعاد في المُصنِّف) حول *أي أبعاد* تحديدًا تغيّرت أكثر.

#### 🟦 كود: نظام كشف انحراف شامل

```python
"""
الفصل 62: كشف انحراف البيانات والمفهوم
الحالة: 🟢 كود تعليمي مُحاكٍ (educational simulation) — يُحاكي خط أنابيب كشف
         انحراف واقعي، ومناسب للتشغيل الفعلي على بيانات حقيقية بعد استبدال
         دالة توليد التضمينات بنموذج embedding حقيقي.
يتطلب: numpy, scipy, scikit-learn, pandas
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA


class DriftSeverity(Enum):
    NONE = "لا يوجد انحراف"
    MODERATE = "انحراف متوسط - يستحق المراقبة"
    SEVERE = "انحراف كبير - يستوجب تدخلاً"


@dataclass
class DriftReport:
    """تقرير انحراف موحّد يُنتج من كل طريقة كشف."""
    method_name: str
    score: float
    severity: DriftSeverity
    details: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"[{self.method_name}] الدرجة={self.score:.4f} "
                f"الخطورة={self.severity.value}")


class DriftDetector:
    """
    كاشف انحراف متعدد الطرق لمراقبة أنظمة LLM الإنتاجية.

    يُطبِّق ثلاث استراتيجيات مكمّلة:
    1. PSI على الخصائص العددية المُشتقّة من النص.
    2. اختبار كولموغوروف-سميرنوف للمتغيرات المستمرة.
    3. كشف قائم على التصنيف (Domain Classifier) على التضمينات.
    """

    def __init__(
        self,
        psi_moderate_threshold: float = 0.1,
        psi_severe_threshold: float = 0.25,
        classifier_auc_moderate_threshold: float = 0.60,
        classifier_auc_severe_threshold: float = 0.75,
    ):
        self.psi_moderate = psi_moderate_threshold
        self.psi_severe = psi_severe_threshold
        self.clf_moderate = classifier_auc_moderate_threshold
        self.clf_severe = classifier_auc_severe_threshold

    # ------------------------------------------------------------------
    # 1) PSI على خاصية عددية (مثلاً: طول الاستعلام، عدد الرموز، إلخ)
    # ------------------------------------------------------------------
    def compute_psi(
        self,
        reference: np.ndarray,
        production: np.ndarray,
        n_bins: int = 10,
    ) -> DriftReport:
        """
        يحسب PSI لخاصية عددية واحدة بين توزيعين.
        reference: عيّنة من الفترة المرجعية (baseline).
        production: عيّنة من فترة الإنتاج الحالية.
        """
        # بناء الحاويات (bins) اعتمادًا على توزيع المرجع فقط
        bin_edges = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
        bin_edges[0], bin_edges[-1] = -np.inf, np.inf  # لتغطية القيم المتطرفة

        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        prod_counts, _ = np.histogram(production, bins=bin_edges)

        # تحويل إلى نسب مع حماية من القسمة على صفر
        epsilon = 1e-6
        ref_pct = ref_counts / len(reference) + epsilon
        prod_pct = prod_counts / len(production) + epsilon

        psi_value = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))

        if psi_value < self.psi_moderate:
            severity = DriftSeverity.NONE
        elif psi_value < self.psi_severe:
            severity = DriftSeverity.MODERATE
        else:
            severity = DriftSeverity.SEVERE

        return DriftReport(
            method_name="PSI",
            score=psi_value,
            severity=severity,
            details={"n_bins": n_bins, "ref_size": len(reference), "prod_size": len(production)},
        )

    # ------------------------------------------------------------------
    # 2) اختبار كولموغوروف-سميرنوف لمتغيّر مستمر
    # ------------------------------------------------------------------
    def compute_ks_test(
        self,
        reference: np.ndarray,
        production: np.ndarray,
        alpha: float = 0.01,
    ) -> DriftReport:
        """يكتشف الفرق بين توزيعين مستمرين عبر اختبار KS الإحصائي."""
        ks_statistic, p_value = stats.ks_2samp(reference, production)

        if p_value >= alpha:
            severity = DriftSeverity.NONE
        elif p_value >= alpha / 10:
            severity = DriftSeverity.MODERATE
        else:
            severity = DriftSeverity.SEVERE

        return DriftReport(
            method_name="KS-Test",
            score=float(ks_statistic),
            severity=severity,
            details={"p_value": float(p_value), "alpha": alpha},
        )

    # ------------------------------------------------------------------
    # 3) الكشف القائم على التصنيف (Classifier-Based / Domain Classifier)
    #    مُستوحى من Rabanser et al. "Failing Loudly" (NeurIPS 2019)
    # ------------------------------------------------------------------
    def compute_embedding_drift(
        self,
        reference_embeddings: np.ndarray,
        production_embeddings: np.ndarray,
        use_pca: bool = True,
        pca_components: int = 20,
        random_state: int = 42,
    ) -> DriftReport:
        """
        يدرّب مُصنِّفًا للتمييز بين تضمينات الفترتين؛ AUC قريب من 0.5
        يعني عدم وجود انحراف قابل للتمييز، وAUC مرتفع يعني انحرافًا واضحًا.
        """
        if use_pca:
            n_components = min(pca_components, reference_embeddings.shape[1])
            pca = PCA(n_components=n_components, random_state=random_state)
            combined = np.vstack([reference_embeddings, production_embeddings])
            combined_reduced = pca.fit_transform(combined)
            n_ref = len(reference_embeddings)
            reference_embeddings = combined_reduced[:n_ref]
            production_embeddings = combined_reduced[n_ref:]

        X = np.vstack([reference_embeddings, production_embeddings])
        y = np.concatenate([
            np.zeros(len(reference_embeddings)),
            np.ones(len(production_embeddings)),
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=random_state
        )

        clf = LogisticRegression(max_iter=1000, random_state=random_state)
        clf.fit(X_train, y_train)
        y_proba = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)

        if auc < self.clf_moderate:
            severity = DriftSeverity.NONE
        elif auc < self.clf_severe:
            severity = DriftSeverity.MODERATE
        else:
            severity = DriftSeverity.SEVERE

        # أكثر الأبعاد تمييزًا بين الفترتين (للتفسير)
        top_dims = np.argsort(np.abs(clf.coef_[0]))[::-1][:5]

        return DriftReport(
            method_name="Classifier-Based (Domain Classifier)",
            score=float(auc),
            severity=severity,
            details={"top_discriminative_dims": top_dims.tolist(), "used_pca": use_pca},
        )

    # ------------------------------------------------------------------
    # تقرير شامل يُجمِّع كل الطرق معًا
    # ------------------------------------------------------------------
    def full_report(
        self,
        reference_embeddings: np.ndarray,
        production_embeddings: np.ndarray,
        reference_query_lengths: np.ndarray,
        production_query_lengths: np.ndarray,
    ) -> list[DriftReport]:
        reports = [
            self.compute_psi(reference_query_lengths, production_query_lengths),
            self.compute_ks_test(reference_query_lengths, production_query_lengths),
            self.compute_embedding_drift(reference_embeddings, production_embeddings),
        ]
        return reports


def simulate_text_embedding(texts: list[str], base_dim: int = 50, seed: int = 0) -> np.ndarray:
    """
    🟢 دالة محاكاة فقط (EDUCATIONAL SIMULATION): تُولِّد تضمينات اصطناعية
    متّسقة مع محتوى النص (hashing بسيط) بدل استدعاء نموذج embedding حقيقي،
    لأغراض هذا المثال التعليمي فقط. في الإنتاج الفعلي، استبدل هذه الدالة
    بنموذج تضمين حقيقي (مثل sentence-transformers أو OpenAI embeddings API).
    """
    rng = np.random.default_rng(seed)
    embeddings = []
    for text in texts:
        text_hash = hash(text) % (2**32)
        local_rng = np.random.default_rng(text_hash)
        embeddings.append(local_rng.normal(0, 1, base_dim))
    return np.array(embeddings)


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # سيناريو محاكاة: إطلاق خط منتجات جديد يُسبب انحرافًا تدريجيًا
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)

    # الفترة المرجعية: استفسارات عن منتجات "إلكترونيات" نمطية
    reference_lengths = rng.normal(loc=45, scale=12, size=2000).clip(5, None)
    reference_texts = [f"سؤال عن شاحن أو سماعة رقم {i}" for i in range(2000)]
    reference_embeddings = simulate_text_embedding(reference_texts, seed=1)

    # فترة الإنتاج: بعد إطلاق خط منتجات "أجهزة منزلية ذكية" جديد تمامًا
    production_lengths = rng.normal(loc=68, scale=20, size=800).clip(5, None)
    production_texts = [f"سؤال عن ربط جهاز منزلي ذكي بالتطبيق رقم {i}" for i in range(800)]
    production_embeddings = simulate_text_embedding(production_texts, seed=2)

    detector = DriftDetector()
    reports = detector.full_report(
        reference_embeddings=reference_embeddings,
        production_embeddings=production_embeddings,
        reference_query_lengths=reference_lengths,
        production_query_lengths=production_lengths,
    )

    print("=== تقرير كشف الانحراف الشامل ===\n")
    for report in reports:
        print(report)
        if report.details:
            print(f"   تفاصيل إضافية: {report.details}")
        print()
```

**ما الذي يُثبته هذا الكود؟** لأن النصوص المُحاكاة في فترة الإنتاج مختلفة موضوعيًا تمامًا (منتجات ذكية جديدة بدل إلكترونيات تقليدية)، ستُظهر كل من PSI وKS-test وAUC المُصنِّف انحرافًا واضحًا — وهذا بالضبط السيناريو الذي عاشته شركتنا الافتراضية في القصة الافتتاحية.

### 🟪 تعمّق قابل للتخطي: مسافة التباين الأعظمي (MMD) والتحدي الخاص بـLLM

للقارئ الراغب بالتعمّق الرياضي: هناك طريقة أقوى إحصائيًا من الكشف القائم على التصنيف تُسمى **Maximum Mean Discrepancy (MMD)** — اختبار من عائلة "اختبارات العيّنتين النوَوية" (kernel two-sample tests) يقيس المسافة بين متوسطي تضمين العيّنتين في فضاء هيلبرت نوَوي (RKHS):

```
MMD²(P, Q) = E[k(x,x')] - 2E[k(x,y)] + E[k(y,y')]
```

حيث `k` دالة نواة (kernel، عادة RBF)، `x,x'~P` (المرجع)، `y,y'~Q` (الإنتاج). ميزتها أنها لا تحتاج تدريب مُصنِّف إطلاقًا (حساب مباشر) وحساسة إحصائيًا لفروق دقيقة حتى في أبعاد عالية جدًا، لكنها أثقل حسابيًا (`O(n²)`) وأصعب تفسيرًا للمهندس غير المتخصص إحصائيًا من AUC بسيط.

**التحدي الخاص بـLLM الذي يجب أن تعيه:** على عكس نماذج التصنيف الكلاسيكية حيث "الإجابة الصحيحة" معروفة فورًا (label متاح في نفس اللحظة)، أنظمة المحادثة بـLLM نادرًا ما تملك "تغذية راجعة فورية" واضحة عن صحة كل استجابة — المستخدم لا يُصنِّف كل رد بـ"صحيح/خاطئ". هذا يعني أن **Concept Drift تحديدًا** (حيث تحتاج نظريًا لمقارنة `P(Y|X)`) يصعب كشفه مباشرة، ويُستبدَل عمليًا بمقاييس وكيلة (proxy metrics): معدل إعادة الصياغة، معدل التصعيد لبشري، معدل استخدام "لم يساعدني هذا الرد"، ومقارنات دورية يدوية على عيّنة صغيرة بمعايير بشرية — كما سنرى في المثال التطبيقي القادم.

---

## 4. مثال محلول: نظام مراقبة انحراف متكامل لمساعد دعم عملاء

لنبنِ سيناريو واقعيًا كاملاً: مساعد دعم عملاء يعمل منذ 6 أشهر، نراقبه أسبوعيًا عبر نافذة متحركة (rolling window)، ونُحاكي انحرافًا تدريجيًا يبدأ في الأسبوع العاشر (تزامنًا مع إطلاق منتج جديد).

```python
"""
مثال E2E: مراقبة انحراف أسبوعية على مدى 20 أسبوعًا
الحالة: 🟢 كود تعليمي يُحاكي سيناريو إنتاجيًا متكاملاً
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class WeeklyMonitoringResult:
    week: int
    psi_score: float
    embedding_auc: float
    escalation_rate: float  # مقياس وكيل (proxy) لـ Concept Drift
    overall_alert: bool


def simulate_weekly_monitoring(n_weeks: int = 20, drift_start_week: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    detector = DriftDetector()

    # الأسبوع صفر يُعرَّف كمرجع (baseline) ثابت طوال التجربة
    reference_lengths = rng.normal(45, 12, 1500).clip(5, None)
    reference_texts = [f"استفسار إلكترونيات نمطي {i}" for i in range(1500)]
    reference_embeddings = simulate_text_embedding(reference_texts, seed=100)

    results = []
    for week in range(1, n_weeks + 1):
        # محاكاة انحراف تدريجي يبدأ من drift_start_week
        drift_intensity = max(0, (week - drift_start_week) / (n_weeks - drift_start_week))

        prod_lengths = rng.normal(
            45 + drift_intensity * 25,   # الطول يزداد تدريجيًا
            12 + drift_intensity * 8,
            400,
        ).clip(5, None)

        n_new_topic = int(400 * drift_intensity)
        n_old_topic = 400 - n_new_topic
        prod_texts = (
            [f"استفسار إلكترونيات نمطي {i}" for i in range(n_old_topic)]
            + [f"استفسار منتج ذكي جديد {i}" for i in range(n_new_topic)]
        )
        prod_embeddings = simulate_text_embedding(prod_texts, seed=200 + week)

        psi_report = detector.compute_psi(reference_lengths, prod_lengths)
        emb_report = detector.compute_embedding_drift(reference_embeddings, prod_embeddings)

        # مقياس وكيل لـ Concept Drift: معدل التصعيد يرتفع مع الانحراف
        escalation_rate = 0.05 + drift_intensity * 0.25 + rng.normal(0, 0.01)
        escalation_rate = max(0, min(1, escalation_rate))

        overall_alert = (
            psi_report.severity != DriftSeverity.NONE
            or emb_report.severity != DriftSeverity.NONE
            or escalation_rate > 0.20
        )

        results.append(WeeklyMonitoringResult(
            week=week,
            psi_score=psi_report.score,
            embedding_auc=emb_report.score,
            escalation_rate=round(escalation_rate, 3),
            overall_alert=overall_alert,
        ))

    return pd.DataFrame([r.__dict__ for r in results])


if __name__ == "__main__":
    df = simulate_weekly_monitoring()
    print(df.to_string(index=False))

    first_alert_week = df[df["overall_alert"]]["week"].min()
    print(f"\n🚨 أول أسبوع يُطلق فيه إنذار انحراف: الأسبوع {first_alert_week}")
    print("   (بينما الشكوى البشرية الفعلية في قصتنا الافتتاحية لم تصل إلا بعد أسابيع إضافية كثيرة)")
```

**النتيجة المتوقعة:** ستلاحظ أن `embedding_auc` و`escalation_rate` يبدآن بالارتفاع تدريجيًا من الأسبوع 10 فصاعدًا، ويتجاوز الإنذار العتبة قبل عدة أسابيع من أن يُصبح الموضوع "شكوى رسمية" من مدير خدمة العملاء — هذا بالضبط الفارق العملي بين نظام مراقبة استباقي (proactive) ونظام رد فعل (reactive) على الشكاوى.

---

## 5. 💡 نصائح وحيل

- **راقب على مستويات متعددة الحبيبية (granularity):** انحراف إجمالي قد يكون صغيرًا بينما انحراف داخل مجموعة فرعية محدَّدة من المستخدمين (مثلاً عملاء لغة معيّنة، أو قناة دعم معيّنة) كبير جدًا ويختفي في المتوسط العام — قسِّم تقاريرك حسب شرائح (segments) منطقية.
- **استخدم نوافذ متحركة (sliding windows) لا تراكمية:** مقارنة الأسبوع الحالي بكل البيانات التاريخية منذ الإطلاق تُخفي انحرافًا حديثًا ضمن حجم بيانات تاريخي ضخم. قارن دائمًا بفترة مرجعية حديثة نسبيًا ومُحدَّثة دوريًا.
- **ادمج دائمًا مقياسًا إحصائيًا (PSI/KS) مع مقياس تصنيفي (Domain Classifier):** الأول رخيص وسريع للمراقبة اللحظية المستمرة، والثاني أدق لتأكيد انحراف مشتبه به قبل إطلاق إنذار رسمي يستهلك وقت فريق هندسي.
- **عايِر عتباتك على فترة "مستقرة" معروفة (A/A testing):** قسِّم بيانات فترة مستقرة تاريخيًا لنصفين عشوائيًا، واحسب PSI/AUC بينهما — القيم الناتجة هي "ضجيج الخلفية الطبيعي" (natural noise floor)، واضبط عتباتك فوقها لا عند الصفر المثالي نظريًا.
- **اربط كل إنذار انحراف بإجراء محدد مسبقًا:** إنذار بلا خطة استجابة واضحة (من يُراجع؟ ما الحد الزمني؟ متى تُصعَّد لإعادة تدريب؟) يتحوّل سريعًا لضجيج يتجاهله الفريق.

---

## 6. ⚠️ أخطاء شائعة

| الخطأ | لماذا يحدث | النتيجة | كيف تتجنّبه |
|---|---|---|---|
| الاعتماد فقط على مقاييس البنية التحتية (uptime, latency) | افتراض أن "لا أخطاء تقنية" يعني "جودة جيدة" | فشل صامت يستمر أشهرًا دون اكتشاف | أضف طبقة مراقبة دلالية/إحصائية منفصلة تمامًا عن مراقبة البنية التحتية |
| عتبات حساسة جدًا بلا معايرة مسبقة | نسخ عتبات (مثل PSI<0.1) من مصدر آخر دون التحقق من ملاءمتها لبياناتك | إنذارات كاذبة متكررة (alert fatigue) يتجاهلها الفريق لاحقًا حتى عند انحراف حقيقي | عايِر العتبات على بياناتك الخاصة عبر A/A testing كما ذُكِر أعلاه |
| الخلط بين Data Drift وConcept Drift في الاستجابة | عدم فهم الفرق الجوهري بين تغيّر `P(X)` و`P(Y|X)` | إعادة تدريب نموذج بنفس البيانات القديمة لا يحل مشكلة جذرها تغيّر سياسة خارجية | شخِّص نوع الانحراف أولًا (عبر مقاييس وكيلة لجودة الاستجابات) قبل اختيار الاستجابة |
| مقارنة طول النص فقط دون المحتوى الدلالي | التبسيط المفرط لتوفير وقت التطوير | انحراف دلالي عميق (موضوع جديد كليًا) بنفس طول النص تقريبًا يمر دون اكتشاف | ادمج دائمًا كشف انحراف على التضمينات (embeddings) لا فقط إحصاءات سطحية |
| مرجعية ثابتة منذ يوم الإطلاق بلا تحديث أبدًا | الاعتقاد الخاطئ أن "المرجع الأصلي" يجب أن يبقى ثابتًا للأبد | انحراف موسمي طبيعي ومتكرر (مثل زيادة استفسارات الشحن قبل الأعياد) يُطلِق إنذارات كاذبة متكررة كل عام | حدِّث المرجعية دوريًا (مثلاً كل ربع سنة) بعد تأكيد أن الأداء الفعلي لا يزال مقبولًا |

---

## 7. ⚖️ جدول مقارنة: طرق كشف الانحراف

| الطريقة | نوع البيانات المناسبة | التكلفة الحسابية | قابلية التفسير | الحساسية لأبعاد عالية | الحاجة لتدريب نموذج |
|---|---|---|---|---|---|
| **PSI** | عددية/تصنيفية منخفضة الأبعاد | منخفضة جدًا | عالية (قيمة واحدة بعتبات معروفة) | ضعيفة (يحتاج تقسيم لحاويات يدويًا) | لا |
| **KL Divergence** | توزيعات احتمالية معروفة | منخفضة | متوسطة (غير متماثل، أصعب تفسيرًا من PSI) | ضعيفة | لا |
| **KS-Test** | متغيرات مستمرة أحادية البُعد | منخفضة | عالية (p-value واضح) | ضعيفة جدًا (أحادي البُعد فقط) | لا |
| **Classifier-Based (Domain Classifier)** | أي بيانات عددية عالية الأبعاد (تضمينات) | متوسطة | عالية (AUC + أهمية الأبعاد) | ممتازة | نعم (مُصنِّف بسيط وسريع) |
| **MMD (Kernel Two-Sample Test)** | أي بيانات عددية، خاصة تضمينات | عالية (`O(n²)`) | منخفضة لغير المتخصصين إحصائيًا | ممتازة | لا (لكن يحتاج اختيار نواة kernel) |
| **مقاييس وكيلة (Proxy Metrics)** مثل معدل التصعيد | سلوك المستخدم الفعلي | منخفضة جدًا (إحصاء بسيط) | عالية جدًا (مرتبطة مباشرة بتجربة المستخدم) | لا ينطبق | لا |

**القاعدة العملية:** ابدأ بـPSI/KS-test كخط دفاع أول رخيص يعمل باستمرار على كل استعلام تقريبًا، فعِّل Classifier-Based أسبوعيًا كتأكيد أعمق، وتتبّع مقاييس وكيلة سلوكية باستمرار كجرس إنذار مكمِّل لا يعتمد على افتراضات إحصائية إطلاقًا.

---

## 8. ✅ Checklist أفضل الممارسات

- [ ] هل لديك طبقة مراقبة دلالية/إحصائية منفصلة تمامًا عن مراقبة البنية التحتية (uptime/latency)؟
- [ ] هل عايرت عتبات الإنذار على بياناتك الفعلية (A/A testing) بدل استخدام قيم افتراضية عامة؟
- [ ] هل تراقب على مستوى شرائح فرعية (قنوات، لغات، فئات منتجات) لا المتوسط العام فقط؟
- [ ] هل تستخدم نافذة متحركة حديثة للمقارنة بدل مقارنة تراكمية منذ يوم الإطلاق؟
- [ ] هل لديك كاشف انحراف دلالي (classifier-based أو MMD) على التضمينات، لا إحصاءات سطحية فقط؟
- [ ] هل لديك مقاييس وكيلة لجودة الاستجابات (معدل تصعيد، إعادة صياغة) تُعوِّض غياب تسميات فورية؟
- [ ] هل كل إنذار انحراف مربوط بإجراء استجابة محدد مسبقًا (من يراجع، متى يُصعَّد)؟
- [ ] هل تُفرِّق صراحة بين استجابتك لـData Drift (توسيع بيانات) وConcept Drift (تحديث معرفة/RAG)؟
- [ ] هل تُحدِّث مرجعية المقارنة (baseline) دوريًا بعد التأكد من استقرار الأداء الفعلي؟
- [ ] هل وثّقت تقرير انحراف تاريخي (dashboard) يسمح لك بربط حوادث جودة سابقة بإنذارات مرّت دون تحرك فعلي؟

---

## 9. 🎯 أسئلة مقابلات

**1. ما الفرق بين Data Drift وConcept Drift، ولماذا يتطلب كل منهما استجابة هندسية مختلفة؟**
Data Drift هو تغيّر في توزيع المُدخلات `P(X)` دون تغيّر العلاقة الصحيحة بين المُدخل والمخرج؛ Concept Drift هو تغيّر في العلاقة نفسها `P(Y|X)` حتى لو بقي توزيع المُدخلات ثابتًا. الاستجابة تختلف جذريًا: Data Drift يُعالَج بتوسيع تغطية بيانات التدريب/التقييم لتشمل الأنماط الجديدة في المُدخلات؛ Concept Drift يحتاج تحديث **المعرفة الأساسية** نفسها (RAG محدَّث، إعادة ضبط على حقائق جديدة) لأن المشكلة ليست في قدرة النموذج على الفهم بل في أن الإجابة "الصحيحة" الفعلية تغيّرت خارجيًا (مثل تغيّر سياسة شركة).

**2. لماذا لا تكفي مراقبة uptime/latency وحدها لضمان جودة نظام LLM في الإنتاج؟**
لأن هذه المقاييس تقيس **الصحة التقنية للبنية التحتية** (هل الخادم يستجيب؟ بأي سرعة؟) ولا تقيس إطلاقًا **جودة المحتوى** الذي يُنتجه النموذج. نظام يمكن أن يعمل بكفاءة تقنية مثالية (استجابة سريعة، صفر أخطاء خادم) بينما يُنتج إجابات خاطئة أو غير ملائمة بسبب انحراف صامت في توزيع المُدخلات أو تغيّر في المعرفة المطلوبة — وهذا بالضبط سبب حاجتنا لطبقة مراقبة دلالية/إحصائية منفصلة ومكمِّلة.

**3. اشرح طريقة Rabanser "Failing Loudly" القائمة على التصنيف (Classifier-Based Drift Detection)، ولماذا تناسب بيانات LLM عالية الأبعاد تحديدًا؟**
الفكرة: دمج عيّنة من البيانات المرجعية (تُوسَم 0) وعيّنة من بيانات الإنتاج الحالية (تُوسَم 1)، وتدريب مُصنِّف ثنائي بسيط للتمييز بينهما، ثم قياس AUC على بيانات اختبار محجوزة. AUC قريب من 0.5 يعني عدم وجود انحراف قابل للتمييز إحصائيًا؛ AUC مرتفع يعني انحرافًا واضحًا. هذه الطريقة تناسب بيانات LLM عالية الأبعاد (تضمينات بمئات أو آلاف الأبعاد) تحديدًا لأن الطرق الإحصائية الكلاسيكية (PSI/KS-test) مُصمَّمة أصلًا لمتغيّر واحد أو بضعة متغيّرات منخفضة الأبعاد، بينما نموذج التصنيف يستطيع التقاط أنماط انحراف مُعقَّدة ومُتعدِّدة الأبعاد يصعب اكتشافها بأي اختبار إحصائي أحادي البُعد بسيط.

**4. كيف تتعامل مع غياب "تسميات فورية" (immediate ground truth labels) عند محاولة كشف Concept Drift في نظام محادثة LLM؟**
بما أن المستخدم نادرًا ما يُصنِّف كل استجابة فورًا بـ"صحيحة/خاطئة"، نعتمد على **مقاييس وكيلة (proxy metrics)** ترتبط إحصائيًا بجودة الاستجابة الفعلية: معدل التصعيد لموظف بشري، معدل إعادة صياغة السؤال من المستخدم (إشارة لعدم فهمه/رضاه)، معدل استخدام أزرار تقييم صريحة إن وُجدت ("لم يساعدني هذا")، وتقييم دوري يدوي (بشري أو LLM-as-a-Judge) على عيّنة عشوائية صغيرة من المحادثات الفعلية. لا بديل كامل عن هذه المقاييس الوكيلة في غياب تسميات فورية حقيقية.

**5. لماذا يجب تحديث "المرجعية" (baseline) الخاصة بكشف الانحراف دوريًا بدل تثبيتها عند يوم الإطلاق للأبد؟**
لأن بعض أنماط التغيّر طبيعية ومتوقعة وليست انحرافًا "ضارًا" يستوجب تدخلاً — مثل تغيّرات موسمية متكررة (زيادة استفسارات الشحن قبل الأعياد كل عام) أو تطور طبيعي تدريجي في قاعدة المستخدمين. تثبيت المرجعية منذ يوم الإطلاق بلا تحديث يعني أن النظام سيُطلق إنذارات كاذبة متكررة عند كل تغيّر موسمي طبيعي، مما يُنتج "إرهاق الإنذارات" (alert fatigue) يدفع الفريق لتجاهل التنبيهات لاحقًا حتى عند حدوث انحراف حقيقي وضار. الحل: تحديث المرجعية دوريًا (مثلاً كل ربع سنة) بعد التأكد الصريح من أن الأداء الفعلي خلال الفترة المرجعية الجديدة كان مقبولًا فعلاً.

---

## 10. 🧪 تمرين عملي

**المطلوب الأساسي:**
1. استخدم كود `DriftDetector` المُقدَّم أعلاه، وولِّد بيانات مُحاكاة لفترتين: فترة مرجعية (2000 عيّنة) وفترة إنتاج (500 عيّنة) **بلا أي انحراف متعمَّد** (نفس توزيع التوليد). تحقّق أن كل من PSI وAUC المُصنِّف يُعطيان نتائج تقع ضمن `DriftSeverity.NONE`.
2. عدِّل البيانات لإدخال انحراف تدريجي خفيف جدًا (10% فقط من عيّنات الإنتاج من "نمط جديد")، ثم 50%، ثم 90%. ارسم منحنى `PSI` و`AUC` مقابل نسبة الانحراف المُدخَلة، ولاحظ عند أي نسبة تقريبًا يتجاوز كل مقياس عتبة `MODERATE` ثم `SEVERE`.
3. اكتب دالة `generate_alert_message(reports: list[DriftReport]) -> str` تُنتج رسالة تنبيه نصية واضحة بالعربية تُحدِّد: أي الطرق اكتشفت الانحراف، درجة الخطورة، والإجراء المُقترَح (Data Drift مقابل Concept Drift) بناءً على نوع المقاييس المُتأثرة.

**🔥 التحدي الإضافي:**
طبِّق اختبار **MMD** (Maximum Mean Discrepancy) بنواة RBF من الصفر باستخدام numpy فقط (بلا مكتبات جاهزة)، وقارن حساسيته مع طريقة Classifier-Based على نفس بيانات الانحراف التدريجي من الخطوة 2 — عند أي نسبة انحراف يكتشف كل منهما الفرق أولاً؟ وثِّق الفرق في الزمن الحسابي بين الطريقتين عند حجم عيّنة 5000.

---

## 11. 🔗 جسر للفصل التالي

لقد بنيت الآن "حاسة شم" إحصائية ودلالية تكتشف متى يبدأ نموذجك بالانحراف بصمت عن الواقع المتغيّر. لكن هناك نوع مختلف تمامًا من "الصمت الخطير" يهدد أنظمة LLM الإنتاجية — ليس انحرافًا عضويًا تدريجيًا، بل **هجومًا متعمدًا ومقصودًا** من طرف خبيث يحاول خداع نموذجك ليتصرف بطريقة لم تُصمَّم لها إطلاقًا: حقن تعليمات خفية داخل محتوى يبدو بريئًا، محاولات كسر القيود الأخلاقية (jailbreaking)، أو استخراج معلومات حساسة من الـprompt النظامي. الفصل القادم، **الفصل 63: أمان أنظمة LLM والتحديات الأخلاقية**، يأخذك إلى هذا الخط الدفاعي الثاني الحيوي — حيث لن تكفي مراقبة التوزيعات الإحصائية وحدها، بل ستحتاج فهمًا عميقًا لتكتيكات الخصوم الفعلية وكيفية بناء حواجز حماية (guardrails) صارمة ضدها.

---

## 12. 📚 مراجع للتعمّق

- Rabanser, S., Günnemann, S., & Lipton, Z. — "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift" (NeurIPS, 2019)
- Klaise, J. et al. — "Monitoring and Explainability of Models in Production" (arXiv:2007.06299, 2020)
- Arize AI — "Drift Metrics: A Practical Guide" (التوثيق الرسمي)
- Langfuse Documentation — "Tracing and Evaluation for LLM Applications"
- Gretton, A. et al. — "A Kernel Two-Sample Test" (Journal of Machine Learning Research, 2012) — الأساس النظري لـMMD


========================================================================================

---

- **تجربة Python:** [`chapter_62.py`](../../../book_code/examples/chapters/chapter_62.py)
- **دفتر تفاعلي:** [`chapter_62.ipynb`](../../../book_code/notebooks/chapters/chapter_62.ipynb)
