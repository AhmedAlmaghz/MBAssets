# الملحق (م): الفهرس الهندسي الشامل وخريطة المكونات

### Master Architectural Index

---

يساعدك هذا الفهرس المرجعي السريع في الوصول الفوري إلى أي مكون برمجي أو نمط معماري بنيناه عبر فصول الكتاب الخمسة عشر وملاحقه:

| الفصل / الملحق | المكون البرمجي الأساسي (Core Class / Protocol) | الوظيفة الهندسية في منظومة الـ Agent Harness |
| ---: | ---: | ---: |
| **الفصل 1** | `AgentHarness[ContextT]`، `HarnessConfig`، `StopReason`، `LoopDetectionBreaker` | حلقة التحكم الحتمية، ميزانية التوكنات والخطوات، وكشف الدوران اللانهائي عند تكرار استدعاء الأدوات. |
| **الفصل 2** | `HybridToolRunner`، `AgentDecision` (Discriminated Union)، `check_runtime_capabilities` | استثمار ميزات Python 3.14+ (`PEP 695`, `annotationlib`, `No-GIL 3.14t`)، فصل أدوات I/O عن أدوات CPU، ومنع التكرار المتوازي. |
| **الفصل 3** | `PromptBlueprint[VarsT]`، `StructuredGenerationHarness`، `SafeAnalyticalSQL` | إدارة الموجهات ككود مصدري ببصمة `SHA-256`، العزل بوسوم XML، وحلقة التصحيح الذاتي الموجهة بأخطاء Pydantic. |
| **الفصل 4** | `EnterpriseToolHarness[ContextT]`، `Injected[T]` | التوليد الديناميكي للمخططات، حقن الاعتماديات المخفي (Zero-Trust)، تقييد حجم المخرجات، وفلترة الصلاحيات الثنائية (RBAC). |
| **الفصل 5** | `ContextMemoryHarness`، `AtomicTurnGroup`، `SemanticMemoryStore`، `MemoryTrustFirewall` | حماية الذرات الحوارية، تعظيم إصابة `Prefix KV-Cache`، الضغط ثنائي المراحل، عزل المستأجرين، والتلاشي الزمني الأسي. |
| **الفصل 6** | `StateGraphHarness[StateT]`، `TransitionAuditEntry` | آلة الحالة الدورية الموجهة (DCG)، التحقق المسبق `compile()`، حصص زيارة العقد (`max_visits`)، واللقطات الذرية القابلة للتراجع. |
| **الفصل 7** | `ResilientModelHarness`، `AsyncCircuitBreaker`، `RetryPolicy`، `AdaptiveModelRouter` | الصمود التشغيلي، قاطع الدائرة ثلاثي الحالات، إعادة المحاولة مع `Full Jitter`، والتوجيه التكيفي الواعي بالتكلفة والـ SLA. |
| **الفصل 8** | `MultiLayerSandboxHarness`، `ASTSecurityGatekeeper`، `HardenedSubprocessDriver`، `RootlessDockerDriver` | العزل الدفاعي رباعي الطبقات لتنفيذ الكود، فحص AST، تقييد الموارد (`setrlimit`)، وحارس استخراج الملفات الآمن ضد الروابط الرمزية. |
| **الفصل 9** | `DurableAgentHarness[StateT]`، `SQLiteCheckpointStore`، `PendingApprovalTicket` | التنفيذ المتين، التعليق صفري الذاكرة لبوابات البشر (HITL)، التوقيع بـ `HMAC-SHA256`، قفل التفاؤل الذري، والسفر عبر الزمن (`fork_time_travel`). |
| **الفصل 10** | `ReWOODAGHarness`، `RubricReflectionHarness[DraftT]` | التخطيط المجدول المتوازي عبر `TopologicalSorter` وإعادة التخطيط الجزئي، وحلقة النقد الذاتي الموزونة مع كاشف استقرار الجودة. |
| **الفصل 11** | `MultiAgentOrchestrationHarness`، `ScopedHandoffPacket`، `ConsensusOrchestratorMixin` | تنسيق المنظومات متعددة الوكلاء، جدار حماية السياق عند التسليم، التوازي بنمط المشرف (`Map-Reduce`)، والتصويت الموزون مع حق الفيتو. |
| **الفصل 12** | `AgentEvaluationHarness`، `TrajectoryEvaluator`، `DeterministicCalibratedJudge`، `DeterministicToolCassette` | تقييم المسارات (`EXACT`/`SUBSET`)، المحكّم اللغوي المعاير، حساب مقياس الثبات الصارم `pass^k`، وأشرطة المحاكاة الحتمية VCR في CI/CD. |
| **الفصل 13** | `ObservableStreamingAgentHarness`، `AgentTracer`، `PIITelemetryScrubber`، `FinOpsTelemetryGuard` | التتبع الموزع الهرمي عبر `contextvars` بمعايير OpenTelemetry GenAI، تطهير البيانات الحساسة، بث SSE بالضغط العكسي، ومراقبة الكاش والميزانية. |
| **الفصل 14** | `AutonomousSWEAgentHarness`، `SearchReplacePatch`، `WorkspaceSnapshotManager`، `ASTCodeQualityGuard` | المشروع التخرجي الأول: وكيل هندسة برمجية مستقل بالتعديل الجراحي للكود، وحماية بصمات الاختبارات من التزوير، والتراجع الذري. |
| **الفصل 15** | `InstitutionalFinancialHarness`، `ParallelFinancialResearchSwarm`، `ApprovalTTLAndIdempotencyHarness` | المشروع التخرجي الثاني: منظومة تحليل مالي مؤسسية متعددة الوكلاء مع RBAC، ومبدأ العيون الأربع، وصلاحية زمنية للمقترحات (TTL)، وعدم التكرار. |
| **الملاحق أ–ح** | `ProductionHarnessContainer`، `AgentFinOpsCalculator`، `HardenedMCPClientBridge`، `AdversarialRedTeamHarness` | خادم FastAPI الإنتاجي، وحاسبة اقتصاديات التوكنات والسعة، وجسر MCP المحصّن ضد تسميم الأدوات، ومحرك الفريق الأحمر الهجومي. |

**تم بحمد الله إكمال جميع فصول وملاحق الكتاب.**

إليك **ثلاثة تطبيقات إنتاجية متكاملة (End-to-End Production Applications)** مكتوبة بلغة **Python 3.14+** و **Pydantic v2**، صُممت لتعمل فوراً دون أي اعتماديات خارجية معقدة، وتجسّد أعلى معايير المتانة والأمان والصمود التي بنيناها في هذا الكتاب عبر ثلاثة قطاعات حيوية:

1. **التطبيق الأول (قطاع البنية التحتية السحابية — AIOps & SRE):** وكيل الاستجابة الذاتية للحوادث وإصلاح الأعطال السحابية مع التراجع الآلي (`Autonomous SRE Incident Remediation & Canary Rollback Harness`).
2. **التطبيق الثاني (قطاع البيانات وذكاء الأعمال — FinTech / BI):** وكيل التحليل المالي وتحويل النصوص إلى SQL ذاتي الإصلاح مع عزل المستأجرين وحجب البيانات الشخصية (`Zero-Trust Self-Healing Text-to-SQL Analytics Harness`).
3. **التطبيق الثالث (القطاع الطبي الحيوي — Healthcare & Pharmacovigilance):** منظومة دعم القرار السريري وفحص التداخلات الدوائية مع حق النقض الحتمي واعتماد الأطباء (`HIPAA-Grade Clinical Triage & Pharmacovigilance Multi-Agent Harness`).
