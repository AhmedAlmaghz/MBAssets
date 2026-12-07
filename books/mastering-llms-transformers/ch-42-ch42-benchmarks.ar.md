# الفصل 42: معايير القياس المرجعية: Benchmarks

<div class="notebook-actions" dir="rtl"><span class="notebook-actions__label">شغّل الدفتر:</span><a class="nb-action nb-action--colab" href="https://colab.research.google.com/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-09-evaluation/ch42-benchmarks.ipynb" target="_blank" rel="noopener" title="افتح في Google Colab — GPU مجاني">Google Colab</a><a class="nb-action nb-action--kaggle" href="https://www.kaggle.com/kernels/welcome?src=https%3A%2F%2Fgithub.com%2FAhmedAlmaghz%2FMLLBook%2Fblob%2Fmain%2Fnotebooks%2Fpart-09-evaluation%2Fch42-benchmarks.ipynb" target="_blank" rel="noopener" title="افتح في Kaggle — GPU/TPU مجاني">Kaggle</a><a class="nb-action nb-action--binder" href="https://mybinder.org/v2/gh/AhmedAlmaghz/MLLBook/main?labpath=notebooks/part-09-evaluation/ch42-benchmarks.ipynb" target="_blank" rel="noopener" title="افتح في Binder — بيئة Jupyter مجانية">Binder</a><a class="nb-action nb-action--gradient" href="https://console.paperspace.com/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-09-evaluation/ch42-benchmarks.ipynb" target="_blank" rel="noopener" title="افتح في Paperspace Gradient — GPU مجاني محدود">Gradient</a><a class="nb-action nb-action--nbviewer" href="https://nbviewer.org/github/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-09-evaluation/ch42-benchmarks.ipynb" target="_blank" rel="noopener" title="اعرض الدفتر دون تنفيذ">nbviewer</a><a class="nb-action nb-action--github" href="https://github.com/AhmedAlmaghz/MLLBook/blob/main/notebooks/part-09-evaluation/ch42-benchmarks.ipynb" target="_blank" rel="noopener" title="اعرض الملف المصدر على GitHub">GitHub</a></div>

!!! abstract "ملخص الفصل"
    عندما تقرأ "النموذج X حقّق 85% على MMLU"، يجب أن تفهم بالضبط ماذا يعني هذا، وما حدوده، ولماذا رقم واحد لا يكفي أبدًا للحكم على نموذج شامل.

!!! info "بيانات الفصل"
    - **الجزء:** 9 — التقييم الشامل
    - **المستوى:** متقدم
    - **زمن القراءة:** 15 دقيقة
    - **المتطلبات:** الفصل 41: أسس القياس الكمّي

## مخرجات التعلم

بنهاية هذا الفصل ستكون قادرًا على:

- فهم MMLU — المعيار الأكثر استشهادًا (ولماذا يجب الحذر منه)
- فهم مشكلة تلوث البيانات (Benchmark Contamination) بالتفصيل العملي
- فهم MMLU


## 1. لماذا يهمّك هذا الموضوع؟

عندما تقرأ "النموذج X حقّق 85% على MMLU"، يجب أن تفهم **بالضبط** ماذا يعني هذا، وما حدوده، ولماذا رقم واحد لا يكفي أبدًا للحكم على نموذج شامل.

## 2. الخريطة الذهنية

```text
Benchmarks الشاملة
    │
    ├── المعرفة العامة والاستدلال
    │   ├── MMLU (57 مادة أكاديمية)
    │   ├── MMLU-Pro (نسخة أصعب، مشتتات أكثر)
    │   └── BIG-Bench Hard (BBH)
    │
    ├── الاستدلال الرياضي والمنطقي
    │   ├── GSM8K (رياضيات ابتدائية-متوسطة)
    │   ├── MATH (رياضيات متقدمة)
    │   └── ARC (استدلال علمي)
    │
    ├── البرمجة
    │   ├── HumanEval
    │   ├── MBPP
    │   └── SWE-bench (مهام هندسة برمجيات حقيقية)
    │
    ├── المحادثة والتفضيل البشري
    │   ├── Chatbot Arena (Elo تنافسي)
    │   ├── MT-Bench
    │   └── AlpacaEval
    │
    └── الأمان والمحاذاة
        ├── TruthfulQA
        └── ToxiGen
```

## 3. الشرح المتدرج

### 🟢 أ) MMLU — المعيار الأكثر استشهادًا (ولماذا يجب الحذر منه)

MMLU (Massive Multitask Language Understanding) يختبر 57 مادة (من القانون للطب للفيزياء) بأسئلة اختيار من متعدد.

```python
def evaluate_mmlu_style(model, tokenizer, questions: list, choices_list: list, answers: list):
    """
    التقييم القياسي لأسئلة الاختيار من متعدد:
    نقارن log-likelihood لكل خيار، ونختار الأعلى (وليس التوليد الحر!)
    """
    correct = 0
    for question, choices, correct_answer_idx in zip(questions, choices_list, answers):
        choice_scores = []
        for choice in choices:
            prompt = f"{question}\nالإجابة: {choice}"
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids
            with torch.no_grad():
                outputs = model(input_ids, labels=input_ids)
            # نستخدم negative loss كـ score (أعلى = احتمال أعلى)
            choice_scores.append(-outputs.loss.item())

        predicted_idx = choice_scores.index(max(choice_scores))
        if predicted_idx == correct_answer_idx:
            correct += 1

    return correct / len(questions)
```

> ⚠️ **مصيدة منهجية مهمة**: الطريقة أعلاه (مقارنة log-likelihood) تُعطي نتائج مختلفة جوهريًا عن توليد حر ثم مطابقة الحرف (A/B/C/D). **كن حذرًا جدًا دومًا من مقارنة أرقام MMLU بين أوراق بحثية مختلفة** إذا لم تستخدم نفس البروتوكول بالضبط (0-shot مقابل 5-shot، log-likelihood مقابل generation matching) — هذا سبب شائع جدًا لتضارب الأرقام المُعلنة لنفس النموذج بين مصادر مختلفة.

### 🟡 ب) مشكلة تلوث البيانات (Benchmark Contamination) بالتفصيل العملي

راجعنا هذا بإيجاز في الفصل 18 أثناء تنظيف البيانات. الآن نتعمّق في **كشفه بعد التدريب**:

```python
def detect_contamination_via_perplexity_outlier(model, tokenizer, benchmark_samples: list,
                                                   reference_corpus_samples: list):
    """
    فكرة: إذا كان نموذج قد "حفظ" عيّنات benchmark أثناء التدريب،
    فإن perplexity عليها ستكون أقل بشكل غير طبيعي مقارنة بنصوص مشابهة لم يرها
    """
    def avg_ppl(samples):
        ppls = []
        for text in samples:
            input_ids = tokenizer(text, return_tensors="pt").input_ids
            with torch.no_grad():
                loss = model(input_ids, labels=input_ids).loss
            ppls.append(torch.exp(loss).item())
        return sum(ppls) / len(ppls)

    benchmark_ppl = avg_ppl(benchmark_samples)
    reference_ppl = avg_ppl(reference_corpus_samples)

    contamination_ratio = reference_ppl / benchmark_ppl
    # إذا كانت > 1.5-2x، هذا مؤشر قوي على احتمال التلوث (حفظ، وليس تعميم حقيقي)
    return {
        "benchmark_ppl": benchmark_ppl,
        "reference_ppl": reference_ppl,
        "contamination_suspicion_ratio": contamination_ratio
    }

def ngram_overlap_contamination_check(training_corpus_sample: list, benchmark_texts: list, n=13):
    """
    الطريقة الأكثر شيوعًا في التقارير الرسمية (مثل GPT-4 technical report):
    فحص تطابق n-grams طويلة (13 كلمة فأكثر) بين بيانات التدريب والـ benchmark
    """
    def get_ngrams(text, n):
        tokens = text.split()
        return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

    contaminated_count = 0
    for benchmark_text in benchmark_texts:
        benchmark_ngrams = get_ngrams(benchmark_text, n)
        for train_text in training_corpus_sample:
            train_ngrams = get_ngrams(train_text, n)
            if benchmark_ngrams & train_ngrams:   # أي تقاطع يُعتبر تلوثًا محتملًا
                contaminated_count += 1
                break

    return contaminated_count / len(benchmark_texts)
```

> 💡 **نصيحة عملية**: الممارسة الأفضل في الصناعة اليوم هي **إصدار نسخ جديدة** من Benchmarks بشكل دوري (مثل LiveCodeBench الذي يضيف مسائل برمجية جديدة باستمرار من مسابقات حديثة) لتفادي مشكلة التلوث التراكمي مع مرور الوقت وتسرّب البيانات عبر الإنترنت.

### 🔴 ج) طبقة التعمّق: Benchmarks الاستدلال المتقدم ونماذج o1/DeepSeek-R1

مع ظهور **نماذج الاستدلال** (o1, o3, DeepSeek-R1, QwQ) التي تُنفق "وقت تفكير" إضافي أثناء الاستدلال (Test-Time Compute)، ظهرت حاجة لـ Benchmarks تتحدى **الاستدلال العميق متعدد الخطوات** وليس فقط الاسترجاع المعرفي:

| Benchmark | ما يختبره | لماذا يتحدّى نماذج الاستدلال |
|---|---|---|
| **GPQA (Diamond)** | أسئلة فيزياء/كيمياء/أحياء بمستوى دكتوراه | حتى خبراء غير متخصصين يفشلون؛ يتطلب استدلالًا علميًا عميقًا |
| **ARC-AGI** | ألغاز بصرية-منطقية مجردة | يختبر التعميم الحقيقي وليس الحفظ النمطي |
| **FrontierMath** | مسائل رياضية بحثية صعبة جدًا | حتى أفضل النماذج تحقق نسب نجاح منخفضة جدًا $(<5\%) |$
| **AIME** | مسائل مسابقة رياضية أمريكية | قياس معياري قوي لتحسّن الاستدلال خطوة بخطوة |

```python
def evaluate_with_chain_of_thought(model, tokenizer, question: str, use_reasoning_tokens=True):
    """
    تقييم أسلوب نماذج الاستدلال الحديثة: السماح بـ "مساحة تفكير" قبل الإجابة النهائية
    """
    if use_reasoning_tokens:
        prompt = f"""السؤال: {question}
فكّر خطوة بخطوة بعناية شديدة قبل الإجابة النهائية.
<تفكير>"""
    else:
        prompt = f"السؤال: {question}\nالإجابة المباشرة:"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    output_ids = model.generate(
        input_ids, max_new_tokens=2048,   # مساحة أكبر بكثير لنماذج الاستدلال
        temperature=0.0, do_sample=False
    )
    full_response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # استخراج الإجابة النهائية بعد علامة الانتقال (حسب تنسيق النموذج)
    if "<إجابة_نهائية>" in full_response:
        final_answer = full_response.split("<إجابة_نهائية>")[-1].strip()
    else:
        final_answer = full_response.strip()
    return full_response, final_answer
```

> 💡 **ملاحظة محورية**: تقييم نماذج الاستدلال يتطلب **ميزانية حسابية متغيرة** (variable compute budget) — بعض الأسئلة تحتاج آلاف الـ tokens من "التفكير الداخلي" قبل الوصول لإجابة صحيحة. هذا يُدخل بُعدًا جديدًا في التقييم: **منحنى الأداء مقابل ميزانية الاستدلال** (Performance vs. Test-Time Compute curve)، وليس فقط دقة واحدة ثابتة.

## 4. مثال محلول خطوة بخطوة

لنقارن بروتوكولين على نفس السؤال:

**السؤال:** ما عاصمة أستراليا؟ (A) سيدني (B) ملبورن (C) كانبرا (D) بيرث.

**البروتوكول 1 — log-likelihood:** نمرّر `السؤال + الخيار` ونقارن loss لكل خيار. النموذج قد يفضّل `سيدني` لأنها الأشهر في النصوص، حتى لو كان يعرف أن الإجابة كانبرا.

**البروتوكول 2 — توليد حر:** نطلب `أجب بالحرف فقط` ونقرأ أول رمز. النموذج قد يُخرج `C` صحيحة، لكنه قد يُخرج شرحًا طويلًا يبدأ بـ`العاصمة هي...` فيفشل الاستخراج.

**النتيجة:** نفس النموذج قد يحصل على 78% في الأول و84% في الثاني. هذا ليس تحسّنًا حقيقيًا؛ إنه اختلاف بروتوكول.

**القاعدة:** عند نشر نتيجة MMLU، وثّق: عدد الأمثلة (0-shot/5-shot)، طريقة حساب الاحتمال، prompt template، وطريقة استخراج الحرف. بدون هذه التفاصيل، الرقم غير قابل للتكرار.

## 5. نصائح وحيل

> 💡 **ثبّت prompt template**: تغيير صياغة السؤال يغيّر النتيجة بعدة نقاط. استخدم قالبًا واحدًا لكل التجارب.

> 💡 **استخدم 5-shot عند المقارنة بنتائج منشورة**: معظم أرقام MMLU الرسمية 5-shot. المقارنة بـ0-shot غير عادلة.

> 💡 **أبلغ عن فترات ثقة**: 1000 سؤال يعطي هامش خطأ ~±1.5%. لا تفرح بفرق 0.5%.

> 💡 **افحص التلوث**: قارن perplexity على benchmark مقابل corpus مرجعي، وابحث عن 13-gram overlap.

> 💡 **أضف benchmark عربيًا**: MMLU إنجليزي؛ أضف ArabicMMLU أو مجموعة داخلية لقياس اللغة.

> 💡 **اختبر نماذج الاستدلال بميزانية متغيرة**: لا تختبر o1/R1 بـmax_tokens صغير؛ أعطها مساحة تفكير.

## 6. أخطاء شائعة ومصائد

> ⚠️ **مقارنة أرقام من بروتوكولات مختلفة**: 0-shot log-likelihood مقابل 5-shot generation ليست نفس المقياس. وثّق دائمًا.

> ⚠️ **تلوث benchmark**: إذا كان جزء من بيانات الاختبار في التدريب، النتيجة منتفخة. افحص n-gram overlap ولا تعتمد على رقم واحد.

> ⚠️ **الاعتماد على MMLU وحده**: MMLU يقيس المعرفة الأكاديمية، لا البرمجة أو السلامة أو العربية. استخدم مجموعة متنوعة.

> ⚠️ **إهمال صعوبة الأسئلة**: متوسط 85% قد يخفي فشلًا كاملًا في فئة معينة. حلّل حسب المادة/اللغة.

> ⚠️ **اختيار النموذج حسب benchmark واحد**: هذا يخلق Goodhart's Law. اربط التقييم بحالة الاستخدام.

## 7. جدول مقارنة

| الهدف من التقييم | Benchmark المناسب |
|---|---|
| معرفة عامة واسعة | MMLU-Pro |
| استدلال رياضي أساسي | GSM8K |
| استدلال رياضي متقدم جدًا | AIME, FrontierMath |
| قدرات برمجية عملية | SWE-bench, HumanEval |
| جودة محادثة عامة من منظور بشري | Chatbot Arena, MT-Bench |
| الصدق وتجنّب المعلومات المضلّلة | TruthfulQA |
| أمان ومحتوى ضار | ToxiGen, SafetyBench |

## 8. ملخص أفضل الممارسات

- [ ] استخدم مجموعة متنوعة من Benchmarks تغطي أبعادًا مختلفة (معرفة، استدلال، أمان، محادثة)
- [ ] وثّق بدقة إعدادات التقييم (n-shot، طريقة الاستخراج، درجة الحرارة)
- [ ] افحص التلوث المحتمل قبل نشر أي نتيجة رسمية
- [ ] لا تعتمد على Benchmark واحد مهما كان مشهورًا (مصيدة "Goodhart's Law": عندما يصبح المقياس هدفًا، يتوقف عن كونه مقياسًا جيدًا)
- [ ] أضف دائمًا Benchmark خاص بمجالك/لغتك (Domain-specific/Arabic-specific)

---

## 9. أسئلة مقابلات

**س1: ما هي Goodhart's Law وكيف تنطبق على تقييم LLMs؟**

**الإجابة النموذجية:** "عندما يصبح المقياس هدفًا، يتوقف عن كونه مقياسًا جيدًا". إذا حسّنت الفرق نماذجها خصيصًا لـMMLU (حتى عبر بيانات مسربة)، تفقد الدرجة دلالتها كدليل على الذكاء العام. الحل: تنويع المقاييس، تحديثها، وقياس out-of-distribution.

**س2: كيف تكشف تلوث benchmark بعد التدريب؟**

**الإجابة النموذجية:** عبر فحص n-gram overlap (13-gram) بين بيانات التدريب والاختبار، ومقارنة perplexity على benchmark مقابل corpus مرجعي مشابه. إذا كانت perplexity منخفضة بشكل غير طبيعي، فهناك اشتباه. الأفضل: benchmarks متجددة مثل LiveCodeBench.

**س3: لماذا لا يكفي MMLU للحكم على نموذج عربي؟**

**الإجابة النموذجية:** MMLU إنجليزي في معظمه ويقيس معرفة أكاديمية. نموذج قد يتفوق فيه لكنه ضعيف في اللهجات أو النحو العربي أو المهام المحلية. تحتاج ArabicMMLU واختبارات لهجية ومهام مجال عربي.

## 10. تمرين عملي

1. قيّم نموذجًا صغيرًا (Qwen2.5-0.5B) على 20 سؤال GSM8K بطريقتين: إجابة مباشرة وCoT. قارن الدقة.
2. كرّر التقييم بـ3 صيغ prompt مختلفة، ولاحظ التباين.
3. افحص 13-gram overlap بين 100 نص تدريبي و20 سؤال benchmark.
4. حلّل نتائج MMLU حسب المادة (إن توفرت) وابحث عن فئات ضعيفة.
5. اكتب بروتوكول تقييم من صفحة واحدة يمكن لفريقك تكراره.

## 11. مراجع للتعمّق

- Hendrycks, D., et al. (2021). *Measuring Massive Multitask Language Understanding* (MMLU).
- Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K).
- Rein, D., et al. (2023). *GPQA: A Graduate-Level Google-Proof Q&A Benchmark*.
- Chollet, F. (2019). *On the Measure of Intelligence* (ARC).
- Srivastava, A., et al. (2023). *Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models* (BIG-Bench).

---

**السابق:** [الفصل 41: أسس القياس الكمّي](ch41-evaluation-metrics.md)
**الفهرس:** [فهرس الكتاب](../index.md)
**التالي:** [الفصل 43: LLM-as-a-Judge والتقييم البشري](ch43-llm-as-judge.md)

> 📅 آخر تحديث: 2026-10-29 · ✍️ كتاب *إتقان المحوّلات والنماذج اللغوية الكبيرة*
