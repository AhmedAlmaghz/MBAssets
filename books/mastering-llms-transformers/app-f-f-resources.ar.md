# الملحق و: مصادر ومسارات تعلّم

> **لا تحاول قراءة كل شيء.** اختر مصدرًا أساسيًا واحدًا لكل موضوع، وورقة أصلية واحدة، وطبّق شيئًا صغيرًا. التطبيق يثبّت المعرفة أكثر من عشرة مقالات.

## 1. كتب أساسية

| الكتاب | المؤلف | لماذا تقرأه |
|---|---|---|
| **Deep Learning** | Goodfellow, Bengio, Courville | مرجع نظري شامل (2016، مجاني أونلاين) |
| **Dive into Deep Learning** | Zhang et al. | كتاب تفاعلي بالكود |
| **Speech and Language Processing** | Jurafsky & Martin | مرجع NLP الكلاسيكي والحديث |
| **Natural Language Processing with Transformers** | Tunstall et al. | تطبيق عملي بـ Hugging Face |
| **Build a Large Language Model (From Scratch)** | Sebastian Raschka | بناء GPT خطوة بخطوة |
| **Hands-On Large Language Models** | Alammar & Grootendorst | شرح بصري وتطبيقي |
| **AI Engineering** | Chip Huyen | بناء أنظمة LLM في الإنتاج |
| **Designing Machine Learning Systems** | Chip Huyen | أنظمة ML والإنتاج |
| **Understanding Deep Learning** | Simon Prince | شرح حديث بالرسوم |
| **The Little Book of Deep Learning** | François Fleuret | مقدمة مكثفة مجانية |

## 2. دورات ومساقات

| المصدر | المحتوى | ملاحظة |
|---|---|---|
| **Stanford CS224N** | NLP والتعلم العميق | محاضرات وواجبات |
| **Stanford CS231N** | الرؤية الحاسوبية | أساس ViT/CNN |
| **Stanford CS336** | Language Modeling from Scratch | بناء LLM من الصفر |
| **MIT 6.S191** | مقدمة التعلم العميق | سريعة ومكثفة |
| **fast.ai** | التعلم العملي | من الأعلى إلى الأسفل |
| **Hugging Face NLP Course** | Transformers وDatasets | مجاني وتفاعلي |
| **DeepLearning.AI** | دورات قصيرة | تطبيقات LLM/RAG |
| **Karpathy: Zero to Hero** | بناء الشبكات وGPT | فيديوهات عملية ممتازة |
| **Princeton COS 597R** | موضوعات LLM | أبحاث حديثة |
| **Full Stack Deep Learning** | هندسة ونشر | إنتاج |

## 3. أوراق أساسية

### 3.1 المحوّلات واللغة

| الورقة | الرابط | لماذا |
|---|---|---|
| Attention Is All You Need | https://arxiv.org/abs/1706.03762 | أصل المحوّل |
| BERT | https://arxiv.org/abs/1810.04805 | المشفّر ثنائي الاتجاه |
| GPT-3 | https://arxiv.org/abs/2005.14165 | التعلم بالسياق |
| T5 | https://arxiv.org/abs/1910.10683 | إطار نص-إلى-نص |
| LLaMA | https://arxiv.org/abs/2302.13971 | معمارية مفتوحة |
| Llama 2 | https://arxiv.org/abs/2307.09288 | تدريب ومحاذاة |
| Mistral 7B | https://arxiv.org/abs/2310.06825 | GQA/Sliding Window |
| Mixtral | https://arxiv.org/abs/2401.04088 | MoE مفتوح |
| DeepSeek-V3 | https://arxiv.org/abs/2412.19437 | MoE/MLA حديث |

### 3.2 الكفاءة والمعماريات

| الورقة | الرابط | لماذا |
|---|---|---|
| Scaling Laws | https://arxiv.org/abs/2001.08361 | علاقة الحجم/البيانات |
| Chinchilla | https://arxiv.org/abs/2203.15556 | Compute-optimal |
| LoRA | https://arxiv.org/abs/2106.09685 | تخصيص فعّال |
| QLoRA | https://arxiv.org/abs/2305.14314 | تكميم 4-bit |
| FlashAttention | https://arxiv.org/abs/2205.14135 | انتباه موفّر للذاكرة |
| RoPE | https://arxiv.org/abs/2104.09864 | ترميز دوّار |
| ALiBi | https://arxiv.org/abs/2108.12409 | انحياز خطي |
| GQA | https://arxiv.org/abs/2305.13245 | مشاركة K/V |
| Switch Transformer | https://arxiv.org/abs/2101.03961 | MoE بسيط |
| Mamba | https://arxiv.org/abs/2312.00752 | SSM انتقائي |
| RWKV | https://arxiv.org/abs/2305.13048 | بديل RNN/Transformer |
| RetNet | https://arxiv.org/abs/2307.08621 | Retention |
| BitNet | https://arxiv.org/abs/2402.17764 | 1-bit LLM |

### 3.3 التدريب والتخصيص

| الورقة | الرابط | لماذا |
|---|---|---|
| ZeRO | https://arxiv.org/abs/1910.02054 | تقسيم حالة المحسّن |
| Megatron-LM | https://arxiv.org/abs/1909.08053 | توازي تنسوري |
| Distilling Knowledge | https://arxiv.org/abs/1503.02531 | أصل التقطير |
| TIES-Merging | https://arxiv.org/abs/2306.01708 | دمج النماذج |
| DARE | https://arxiv.org/abs/2311.03099 | دمج الفروق |
| SparseGPT | https://arxiv.org/abs/2301.00774 | تقليم كبير |
| Wanda | https://arxiv.org/abs/2306.11695 | تقليم بالتفعيل |
| PPO | https://arxiv.org/abs/1707.06347 | خوارزمية RL |
| InstructGPT | https://arxiv.org/abs/2203.02155 | RLHF عملي |
| DPO | https://arxiv.org/abs/2305.18290 | تفضيل مباشر |
| KTO | https://arxiv.org/abs/2402.01306 | تفضيل ثنائي |
| ORPO | https://arxiv.org/abs/2403.07691 | SFT+تفضيل |

### 3.4 الوسائط والتطبيقات

| الورقة | الرابط | لماذا |
|---|---|---|
| ViT | https://arxiv.org/abs/2010.11929 | محوّل الرؤية |
| CLIP | https://arxiv.org/abs/2103.00020 | صورة-نص |
| SigLIP | https://arxiv.org/abs/2303.15343 | بديل CLIP |
| BLIP-2 | https://arxiv.org/abs/2301.12597 | ربط الرؤية باللغة |
| LLaVA | https://arxiv.org/abs/2304.08485 | تعليمات مرئية |
| Flamingo | https://arxiv.org/abs/2204.14198 | few-shot متعدد الوسائط |
| DDPM | https://arxiv.org/abs/2006.11239 | الانتشار |
| Latent Diffusion | https://arxiv.org/abs/2112.10752 | Stable Diffusion |
| Whisper | https://arxiv.org/abs/2212.04356 | كلام متعدد اللغات |
| Chameleon | https://arxiv.org/abs/2405.09818 | نموذج موحّد |
| RAG | https://arxiv.org/abs/2005.11401 | استرجاع+توليد |
| GraphRAG | https://arxiv.org/abs/2404.16130 | RAG على الرسوم |
| ReAct | https://arxiv.org/abs/2210.03629 | وكيل تفكير/عمل |
| Toolformer | https://arxiv.org/abs/2302.04761 | تعلم استخدام الأدوات |
| MemGPT | https://arxiv.org/abs/2310.08560 | ذاكرة طويلة المدى |
| Chain-of-Thought | https://arxiv.org/abs/2201.11903 | تفكير متسلسل |
| Self-Consistency | https://arxiv.org/abs/2203.11171 | تصويت مسارات |
| Tree of Thoughts | https://arxiv.org/abs/2305.10601 | شجرة أفكار |
| Lost in the Middle | https://arxiv.org/abs/2307.03172 | حدود السياق الطويل |
| LLM-as-a-Judge | https://arxiv.org/abs/2306.05685 | تقييم بالنموذج |
| RAGAS | https://arxiv.org/abs/2309.15217 | تقييم RAG |
| DeepSeek-R1 | https://arxiv.org/abs/2501.12948 | نماذج استدلال |
| Constitutional AI | https://arxiv.org/abs/2212.08073 | محاذاة بالمبادئ |
| Weak-to-Strong | https://arxiv.org/abs/2312.09390 | إشراف قابل للتوسّع |

## 4. بيانات وكوربص

| المصدر | النوع | ملاحظة |
|---|---|---|
| **Arabic Wikipedia** | موسوعة | نص عربي عالي الجودة نسبيًا |
| **OSCAR** | ويب متعدد اللغات | نظّف وأزل التكرار |
| **CulturaX** | ويب متعدد اللغات | جودة متفاوتة |
| **FineWeb** | ويب إنجليزي | مرجع لخطوط التنظيف |
| **The Pile** | متنوع | بحثي |
| **Dolma** | مفتوح | تدريب LLM |
| **RedPajama** | مفتوح | بديل مفتوح |
| **Aya Dataset** | تعليمات متعددة اللغات | يشمل العربية |
| **Anthropic HH-RLHF** | تفضيلات | مرجع لـ RLHF/DPO |
| **UltraFeedback** | تفضيلات | تقييمات متنوعة |
| **OpenAssistant** | محادثات | متعدد اللغات |
| **Alpaca/Dolly** | تعليمات | أساس SFT |
| **ArabicMMLU** | تقييم عربي | أسئلة متعددة المجالات |
| **AlGhafa** | تقييم عربي | مهام لغوية |
| **GSM8K** | رياضيات | استدلال |
| **HumanEval/MBPP** | كود | توليد برمجيات |

> تحقق من ترخيص كل مجموعة بيانات قبل الاستخدام التجاري. بعض المجموعات مقيّدة أو تحتوي محتوى حساسًا.

## 5. أدوات ومجتمعات

| المصدر | الاستخدام |
|---|---|
| **Hugging Face Hub** | نماذج/بيانات/مساحات |
| **Papers with Code** | أوراق + تنفيذ |
| **arXiv** | أبحاث أولية |
| **Semantic Scholar** | بحث واستشهادات |
| **Connected Papers** | خريطة أوراق |
| **Kaggle** | بيانات ومسابقات |
| **EleutherAI** | نماذج مفتوحة وأبحاث |
| **LAION** | بيانات متعددة الوسائط |
| **r/MachineLearning** | نقاشات |
| **Hugging Face Forums** | دعم عملي |
| **GitHub** | كود ومشاريع |
| **Weights & Biases Reports** | تجارب موثقة |

## 6. مصادر عربية

| المصدر | المحتوى |
|---|---|
| **CAMeL Tools** | أدوات معالجة عربية (تقطيع، صرف، لهجات) |
| **AraBERT** | نموذج BERT عربي |
| **MARBERT** | نموذج للهجات العربية |
| **AraGPT2** | نموذج توليدي عربي |
| **Jais** | نماذج عربية من Inception/G42 |
| **ALLaM** | نموذج عربي من SDAIA |
| **Fanar** | نماذج عربية من QCRI |
| **Arabic Wikipedia dumps** | كوربص عربي |
| **ArabicMMLU** | تقييم عربي |
| **AlGhafa** | تقييم عربي |
| **Aya** | تعليمات متعددة اللغات |

> النماذج العربية تتطور بسرعة. تحقق من بطاقة النموذج (Model Card) والترخيص والحدود قبل الاستخدام.

## 7. مسارات تعلّم مقترحة

### 7.1 مسار 12 أسبوعًا (مكثف)

| الأسبوع | الموضوع | المخرج |
|---|---|---|
| 1 | البيئة والرياضيات | بيئة تعمل + ملخص معادلات |
| 2 | MLP والانتشار العكسي | MLP من الصفر |
| 3 | التحسين والمقاييس | تجربة AdamW + تقرير |
| 4 | التقطيع والتضمينات | Tokenizer + Word2Vec |
| 5 | RNN/LSTM | مصنّف مشاعر |
| 6 | الانتباه | Seq2Seq صغير |
| 7 | المحوّل | MiniGPT |
| 8 | المعماريات الحديثة | RoPE/GQA/MoE تجارب |
| 9 | البيانات والتوسّع | خطة بيانات + حساب |
| 10 | PEFT | LoRA/QLoRA |
| 11 | التقييم | Golden Set + تقرير |
| 12 | النشر | خدمة vLLM + مراقبة |

### 7.2 مسار 6 أشهر (متوازن)

- **الشهر 1:** الأجزاء 1–2.
- **الشهر 2:** الأجزاء 3–4.
- **الشهر 3:** الجزء 5 + مشروع.
- **الشهر 4:** الأجزاء 6–7.
- **الشهر 5:** الأجزاء 8–9.
- **الشهر 6:** الأجزاء 10–12 + مشروع التخرج.

### 7.3 مسار البحث

1. اقرأ ورقة أصلية لكل مفهوم.
2. أعد تنفيذ نتيجة صغيرة.
3. قارن مع تنفيذ مفتوح.
4. اكتب ملخصًا من صفحة: المشكلة، الطريقة، النتائج، القيود.
5. حاول توسيعًا بسيطًا (بيانات عربية، مهمة مختلفة).

## 8. كيف تقرأ ورقة بحثية؟

1. **العنوان والملخص:** ما المشكلة؟ ما الادعاء؟
2. **المقدمة:** لماذا الطرق السابقة غير كافية؟
3. **الطريقة:** ما الابتكار؟ ما الافتراضات؟
4. **التجارب:** ما البيانات؟ ما المقاييس؟ ما خط الأساس؟
5. **النتائج:** هل الفرق معنوي؟ ما التباين؟
6. **القيود:** ماذا لا تغطيه الورقة؟
7. **الملاحق:** غالبًا تحتوي التفاصيل المهمة.
8. **الكود:** هل يمكن إعادة إنتاج النتيجة؟

> اقرأ الورقة ثلاث مرات: مرة للمشكلة، مرة للطريقة، ومرة للتفاصيل. لا تتوقف عند أول معادلة.

## 9. نصائح للتعلم المستمر

- **تابع 3 مصادر فقط** بدل عشرات النشرات.
- **خصّص وقتًا للتنفيذ** أكبر من وقت القراءة.
- **احتفظ بدفتر أخطاء** ومكتبة snippets.
- **شارك ما تتعلمه** في منشور/شرح؛ الشرح يكشف الفجوات.
- **أعد زيارة الأساسيات** كل بضعة أشهر.
- **لا تطارد كل نموذج جديد**؛ افهم المبادئ التي تدوم.
- **ابحث عن مشكلة حقيقية**؛ المشاريع الواقعية تعلّم أكثر من البيانات الاصطناعية.

---

**السابق:** [الملحق هـ: حلول مختارة للتمارين](e-exercise-solutions.md) · **التالي:** [الملحق ز: بنك أسئلة المقابلات](g-interview-bank.md) · [الفهرس](../front-matter/toc.md)
