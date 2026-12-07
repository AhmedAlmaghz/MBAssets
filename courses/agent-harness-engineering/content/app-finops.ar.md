# الملحق (هـ): المعادلات الهندسية وحاسبة اقتصاديات التوكنات

### FinOps & Capacity Planning

---

يفشل كثير من مشاريع الوكلاء مالياً لأن المهندسين يحسبون تكلفة "استدعاء واحد" وينسون أن الوكيل يعمل في **حلقة تراكمية متعدّدة الدورات ($S$ turns)**. يقدم هذا الملحق النماذج الرياضية الدقيقة مع أداة حساب برمجية جاهزة.

### 1. معادلة النمو التربيعي للسياق مقابل الضغط والـ KV-Cache

لنفترض أن:

- $P_{sys}$: حجم بادئة النظام الثابتة وتعريفات الأدوات (توكن).
- $O_{turn}$: متوسط حجم الملاحظة الجديدة (مخرجات الأداة + تفكير الوكيل) في كل دورة.
- $S$: عدد الدورات (Turns) في التشغيل الواحد.

في الحلقة الساذجة (بدون ضغط سياق)، يكون إجمالي توكنات الإدخال المستهلكة عبر $S$ دورات هو مجموع متسلسلة حسابية (نمو تربيعي $\mathcal{O}(S^2)$ بالنسبة لعدد الدورات):

$$
\text{Total Input Tokens} = \sum_{i=1}^{S} \left( P_{sys} + (i - 1) \cdot O_{turn} \right) = S \cdot P_{sys} + \frac{S(S - 1)}{2} \cdot O_{turn}
$$

أما عند تفعيل **هندسة بادئة الكاش (Prefix KV-Cache)** مع نسبة إصابة كاش $r_{cache} \in [0, 1]$ وخصم سعر الكاش $\delta_{disc}$ (غالباً $0.90$ أي خصم 90% من سعر الإدخال $C_{in}$)، فإن التكلفة الفعلية لتوكنات الإدخال تصبح:

$$
\text{Effective Input Cost} = \text{Total Input Tokens} \times C_{in} \times \left( (1 - r_{cache}) + r_{cache} \cdot (1 - \delta_{disc}) \right)
$$

### 2. معادلة تخطيط السعة ومعدل الطلبات في الدقيقة (TPM / RPM Sizing)

إذا كان لديك $U_{conc}$ مستخدمين متزامنين، وكل تشغيل وكيل يستغرق زمن $T_{run}$ ثانية ويستهلك $Tok_{total}$ توكن عبر $S$ دورات، فإن الحد الأدنى المطلوب لحصة المزود في الدقيقة (**TPM — Tokens Per Minute** و **RPM — Requests Per Minute**) هو:

$$
\text{Required RPM} = U_{conc} \times \left(\frac{60}{T_{run}}\right) \times S \times \gamma_{safety}
$$

$$
\text{Required TPM} = U_{conc} \times \left(\frac{60}{T_{run}}\right) \times Tok_{total} \times \gamma_{safety}
$$

*(حيث $\gamma_{safety} = 1.3$ هو معامل الأمان لاستيعاب ذروات إعادة المحاولة).*

### 3. الكود المرجعي لحاسبة اقتصاديات الوكلاء وتخطيط السعة (`AgentFinOpsCalculator`)

```python
from pydantic import BaseModel, ConfigDict, Field


class AgentWorkloadProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prefix_tokens: int = Field(default=2500, ge=100)
    avg_observation_tokens_per_turn: int = Field(default=800, ge=50)
    avg_output_tokens_per_turn: int = Field(default=220, ge=10)
    avg_turns_per_run: int = Field(default=5, ge=1)
    concurrent_users: int = Field(default=50, ge=1)
    avg_run_duration_sec: float = Field(default=12.0, gt=0.5)
    daily_total_runs: int = Field(default=10_000, ge=1)

    # التسعير لكل مليون توكن (مثال: نموذج رائد متوسط التكلفة)
    input_price_per_1m_usd: float = Field(default=3.00, gt=0.0)
    output_price_per_1m_usd: float = Field(default=15.00, gt=0.0)
    cache_discount_ratio: float = Field(default=0.90, ge=0.0, le=1.0)


class FinOpsCapacityReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_input_tokens_per_run: int
    total_output_tokens_per_run: int
    cost_per_run_no_cache_usd: float
    cost_per_run_with_80pct_cache_usd: float
    monthly_cost_no_cache_usd: float
    monthly_cost_with_cache_usd: float
    monthly_savings_usd: float
    required_provider_rpm_quota: int
    required_provider_tpm_quota: int


def calculate_finops_and_capacity(
    profile: AgentWorkloadProfile,
    expected_cache_hit_ratio: float = 0.80,
    safety_headroom: float = 1.30,
) -> FinOpsCapacityReport:
    s = profile.avg_turns_per_run
    # حساب التوكنات التراكمية عبر S دورات
    total_in = (s * profile.system_prefix_tokens) + (
        (s * (s - 1)) // 2
    ) * profile.avg_observation_tokens_per_turn
    total_out = s * profile.avg_output_tokens_per_turn

    in_unit = profile.input_price_per_1m_usd / 1_000_000
    out_unit = profile.output_price_per_1m_usd / 1_000_000

    # التكلفة بدون KV-Cache
    cost_no_cache = (total_in * in_unit) + (total_out * out_unit)

    # التكلفة مع KV-Cache (Chapter 5 Prefix Engineering)
    effective_in_multiplier = (1.0 - expected_cache_hit_ratio) + (
        expected_cache_hit_ratio * (1.0 - profile.cache_discount_ratio)
    )
    cost_with_cache = (total_in * in_unit * effective_in_multiplier) + (
        total_out * out_unit
    )

    monthly_runs = profile.daily_total_runs * 30
    monthly_no_cache = cost_no_cache * monthly_runs
    monthly_with_cache = cost_with_cache * monthly_runs

    # حساب السعة المطلوبة من المزود في الدقيقة (RPM & TPM)
    runs_per_minute_at_peak = profile.concurrent_users * (
        60.0 / profile.avg_run_duration_sec
    )
    req_rpm = int(runs_per_minute_at_peak * s * safety_headroom)
    req_tpm = int(
        runs_per_minute_at_peak * (total_in + total_out) * safety_headroom
    )

    return FinOpsCapacityReport(
        total_input_tokens_per_run=total_in,
        total_output_tokens_per_run=total_out,
        cost_per_run_no_cache_usd=round(cost_no_cache, 5),
        cost_per_run_with_80pct_cache_usd=round(cost_with_cache, 5),
        monthly_cost_no_cache_usd=round(monthly_no_cache, 2),
        monthly_cost_with_cache_usd=round(monthly_with_cache, 2),
        monthly_savings_usd=round(monthly_no_cache - monthly_with_cache, 2),
        required_provider_rpm_quota=req_rpm,
        required_provider_tpm_quota=req_tpm,
    )


if __name__ == "__main__":
    workload = AgentWorkloadProfile()
    report = calculate_finops_and_capacity(workload)
    print("=" * 75)
    print("📊 تقرير حاسبة FinOps وتخطيط السعة (10,000 تشغيل يومياً / 5 دورات للتشغيل)")
    print("=" * 75)
    print(f"• إجمالي توكنات الإدخال للتشغيل الواحد : {report.total_input_tokens_per_run:,} tokens")
    print(f"• التكلفة الشهرية (بدون هندسة الكاش)   : ${report.monthly_cost_no_cache_usd:,.2f} / month")
    print(f"• التكلفة الشهرية (مع 80% KV-Cache)    : ${report.monthly_cost_with_cache_usd:,.2f} / month")
    print(f"💰 الوفر المالي الشهري المباشر         : ${report.monthly_savings_usd:,.2f} / month!")
    print(f"⚡ حصة المزود المطلوبة في الذروة       : {report.required_provider_rpm_quota:,} RPM | {report.required_provider_tpm_quota:,} TPM")
```
