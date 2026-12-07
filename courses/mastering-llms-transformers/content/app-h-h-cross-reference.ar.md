# الملحق ح: الفهرس التفاعلي

> **كيف تستخدمه:** ابحث عن الموضوع (Ctrl+F)، ثم اذهب إلى الفصل. إذا لم تجد المصطلح العربي، جرّب الإنجليزي في [المسرد](a-glossary.md). أرقام الفصول تشير إلى الشرح الأساسي، وقد تجد المعالجة في أكثر من فصل.

## 1. فهرس الفصول

| # | الفصل | موضوعات مفتاحية |
|---|---|---|
| 1 | إعداد البيئة | Python، venv، PyTorch، CUDA، GPU، بنية المشروع، reproducibility |
| 2 | الأسس الرياضية | متجهات، مصفوفات، ضرب نقطي، Softmax، Cross-Entropy، KL، تدرّج |
| 3 | MLP والانتشار العكسي | طبقات، أوزان، تفعيلات، ReLU، GELU، Backprop، XOR |
| 4 | التحسين | SGD، Momentum، Adam، AdamW، Weight Decay، Warmup، Clipping |
| 5 | المقاييس | Accuracy، Precision، Recall، F1، Confusion Matrix، PPL |
| 6 | التقطيع | BPE، WordPiece، SentencePiece، Unigram، Fertility، Special Tokens |
| 7 | التضمينات | Word2Vec، Skip-Gram، CBOW، Negative Sampling، GloVe، Cosine |
| 8 | الشبكات المتكررة | RNN، LSTM، GRU، BPTT، Vanishing Gradient، Seq2Seq |
| 9 | الانتباه التاريخي | Bahdanau، Luong، Additive، Dot-Product، Seq2Seq، Alignment |
| 10 | الانتباه الذاتي | QKV، Scaled Dot-Product، Multi-Head، Causal Mask، Padding Mask |
| 11 | بنية المحوّل | Sinusoidal PE، LayerNorm، Residual، Encoder، Decoder، FFN |
| 12 | عائلات المحوّلات | BERT، GPT، T5، MLM، NSP، Next-Token، Encoder-Decoder |
| 13 | حدود المحوّل | $O(T^2)$، KV Cache، الذاكرة، السياق الطويل، التجزئة |
| 14 | الانتباه الحديث | RoPE، ALiBi، GQA، MQA، FlashAttention، Sliding Window |
| 15 | خليط الخبراء | Router، Top-k، Load Balancing، Capacity، Mixtral، Sparse MoE |
| 16 | نماذج الفضاء الحالة | SSM، Mamba، Selectivity، Recurrence، Jamba، Linear Attention |
| 17 | المكوّنات الحديثة | RMSNorm، SwiGLU، GLU، Pre-Norm، LLaMA Block |
| 18 | البيانات | Common Crawl، OSCAR، Dedup، MinHash، Quality، PII، Licensing |
| 19 | Tokenizer مخصص | SentencePiece، Vocab Size، Fertility، Arabic Normalization، Coverage |
| 20 | قوانين التوسّع | Scaling Laws، Chinchilla، Compute-Optimal، Over-training، Extrapolation |
| 21 | التوازي | DP، TP، PP، ZeRO، FSDP، NVLink، Communication، 3D Parallelism |
| 22 | المراقبة والاستئناف | Checkpoint، Atomic Save، Observability، Fault Tolerance، Cost |
| 23 | ما بعد التدريب | SFT، Reward Model، RLHF، PPO، DPO، Data Quality |
| 24 | CPT | Continued Pretraining، DAPT، Forgetting، Replay، EWC، LR |
| 25 | التقطير | Teacher/Student، KL، Temperature، Feature Distillation، Reasoning |
| 26 | دمج النماذج | Task Arithmetic، SLERP، TIES، DARE، MergeKit، Interference |
| 27 | التقليم | Unstructured، Structured، SparseGPT، Wanda، LLM-Pruner، Recovery |
| 28 | توسيع العمق | Depth Upscaling، SOLAR، Frankenmerging، Layer Duplication، CPT |
| 29 | إطار إعادة الاستخدام | Decision Matrix، Budget، Data، Risk، Case Studies |
| 30 | PEFT | Adapters، Prompt Tuning، Prefix Tuning، BitFit، IA3 |
| 31 | LoRA | Low-Rank، A/B، Rank، Alpha، Dropout، Merge، Serving |
| 32 | QLoRA | NF4، Double Quant، Paged Optimizer، Bitsandbytes، VRAM |
| 33 | RLHF/PPO | Reward Model، Policy، Value، Advantage، KL، Clip، Rollout |
| 34 | DPO وعائلته | DPO، IPO، KTO، ORPO، Beta، Reference Model، Preference Data |
| 35 | أساسيات الوسائط | Modality Gap، Alignment، Fusion، Any-to-Any، Contrastive |
| 36 | مشفّرات الرؤية | ViT، Patch، CLS، CLIP، SigLIP، Contrastive، Zero-shot |
| 37 | الرؤية واللغة | LLaVA، BLIP-2، Flamingo، Projector، Visual Instructions، Resampler |
| 38 | الانتشار | DDPM، DDIM، Latent Diffusion، UNet، CFG، VAE، Scheduler |
| 39 | الصوت | Whisper، ASR، TTS، EnCodec، Codec Tokens، WER، Streaming |
| 40 | النماذج الموحّدة | Chameleon، GPT-4o، Gemini، Unified Tokens، Modality Mixing |
| 41 | مقاييس التقييم | PPL، BLEU، ROUGE، BERTScore، COMET، BPC، Human Eval |
| 42 | المعايير | MMLU، GSM8K، HellaSwag، ARC، HumanEval، Contamination، Variance |
| 43 | LLM-as-a-Judge | Pairwise، Rubric، Elo، Position Bias، Length Bias، Agreement |
| 44 | السلامة | Red Teaming، Injection، Jailbreak، Refusal، Harm، Policy |
| 45 | التقييم النوعي | Error Taxonomy، Slices، Severity، Root Cause، Sampling |
| 46 | التقييم المستمر | Golden Set، CI/CD، Regression، Canary، Drift، Thresholds |
| 47 | RAG | Chunking، Embedding، ANN، Vector DB، Recall، Faithfulness |
| 48 | RAG المتقدم | Hybrid، BM25، Rerank، GraphRAG، Agentic RAG، Multi-hop |
| 49 | الوكلاء | ReAct، Tools، Function Calling، Planning، State، Guardrails |
| 50 | تعدد الوكلاء | Roles، Orchestration، Communication، Handoff، Budget، Failure |
| 51 | الذاكرة | Episodic، Semantic، Summarization، Retrieval، Forgetting، Contradiction |
| 52 | الأوامر المتقدمة | CoT، Self-Consistency، ToT، ReAct، Prompt Injection، Evaluation |
| 53 | المجالات | Code، Healthcare، Legal، Finance، Arabic NLP، Compliance |
| 54 | التقديم | vLLM، TGI، PagedAttention، KV Cache، Continuous Batching، API |
| 55 | تحسين الاستدلال | Quantization، Speculative، TensorRT-LLM، SGLang، Batching |
| 56 | البنية التحتية | Docker، K8s، HPA، Probes، GPU Operator، Autoscaling، Cost |
| 57 | المراقبة | Metrics، Logs، Traces، OpenTelemetry، Prometheus، Grafana، SLO |
| 58 | الأمان والحوكمة | PII، RBAC، Secrets، Compliance، Audit، Injection، DLP |
| 59 | التكلفة | Cost per Token، Caching، Routing، ROI، Chargeback، LLMOps |
| 60 | الاستدلال | Test-Time Compute، R1، PRM، GRPO، Search، Verification |
| 61 | المحاذاة المتقدمة | Scalable Oversight، Debate، Constitutional AI، Weak-to-Strong |
| 62 | ما بعد المحوّل | RWKV، RetNet، Mamba، MoD، World Models، Hybrid |
| 63 | الحافة | GGUF، llama.cpp، BitNet، Distillation، Quantization، On-device |
| 64 | المهنة | Portfolio، Research، Ethics، Learning Plan، Capstone |

## 2. فهرس الموضوعات

### 2.1 الأساسيات والرياضيات

| الموضوع | الفصول |
|---|---|
| الجبر الخطي التطبيقي | 2 |
| الاحتمالات والتوزيعات | 2 |
| Softmax والاستقرار العددي | 2، 10 |
| Cross-Entropy | 2، 5 |
| KL Divergence | 2، 25، 33 |
| التدرّج وقاعدة السلسلة | 2، 3 |
| الانتشار العكسي | 3 |
| دوال التفعيل | 3، 17 |
| الإفراط في التخصيص | 4، 18 |
| المحسّنات | 4 |
| معدل التعلم والجدولة | 4، 21 |
| المقاييس | 5، 41 |
| الحيرة | 5، 41 |

### 2.2 اللغة والتقطيع

| الموضوع | الفصول |
|---|---|
| BPE | 6، 19 |
| WordPiece | 6، 12 |
| SentencePiece | 6، 19 |
| Fertility | 6، 19 |
| التطبيع العربي | 6، 19، 41 |
| Word2Vec | 7 |
| Negative Sampling | 7 |
| GloVe | 7 |
| التضمينات السياقية | 7، 12 |
| RNN/LSTM/GRU | 8 |
| BPTT | 8 |
| Seq2Seq | 9 |
| الانتباه | 9، 10 |
| الترجمة الآلية | 9، 41 |

### 2.3 المحوّلات

| الموضوع | الفصول |
|---|---|
| Self-Attention | 10 |
| QKV | 10 |
| Multi-Head | 10 |
| الأقنعة | 10، 12 |
| Positional Encoding | 11 |
| LayerNorm | 11، 17 |
| Residual | 11 |
| Encoder/Decoder | 11، 12 |
| BERT | 12 |
| GPT | 12 |
| T5 | 12 |
| MLM | 12 |
| KV Cache | 13، 14، 54 |
| التعقيد التربيعي | 13 |
| RoPE | 14 |
| ALiBi | 14 |
| GQA/MQA | 14، 54 |
| FlashAttention | 14، 55 |
| MoE | 15 |
| SSM/Mamba | 16، 62 |
| RMSNorm | 17 |
| SwiGLU | 17 |

### 2.4 التدريب والتخصيص

| الموضوع | الفصول |
|---|---|
| تنظيف البيانات | 18 |
| إزالة التكرار | 18 |
| PII | 18، 58 |
| Tokenizer مخصص | 19 |
| Scaling Laws | 20 |
| Chinchilla | 20 |
| Data/Tensor/Pipeline Parallel | 21 |
| ZeRO/FSDP | 21 |
| Checkpointing | 22 |
| المراقبة | 22، 57 |
| SFT | 23، 30 |
| RLHF | 23، 33 |
| PPO | 33 |
| DPO | 23، 34 |
| KTO/ORPO/IPO | 34 |
| CPT | 24 |
| Catastrophic Forgetting | 24 |
| التقطير | 25 |
| دمج النماذج | 26 |
| التقليم | 27 |
| توسيع العمق | 28 |
| PEFT | 30 |
| LoRA | 31 |
| QLoRA | 32 |
| NF4 | 32 |
| Full Fine-Tuning | 30، 35 |

### 2.5 الوسائط المتعددة

| الموضوع | الفصول |
|---|---|
| ViT | 36 |
| CLIP/SigLIP | 36 |
| LLaVA | 37 |
| BLIP-2/Flamingo | 37 |
| Projector/Resampler | 37 |
| Diffusion | 38 |
| Latent Diffusion | 38 |
| CFG | 38 |
| Whisper | 39 |
| EnCodec | 39 |
| Any-to-Any | 40 |
| Chameleon/GPT-4o/Gemini | 40 |

### 2.6 التقييم والأمان

| الموضوع | الفصول |
|---|---|
| BLEU/ROUGE | 41 |
| BERTScore | 41 |
| MMLU/GSM8K | 42 |
| Contamination | 42 |
| LLM-as-a-Judge | 43 |
| Elo | 43 |
| Position Bias | 43 |
| Red Teaming | 44 |
| Prompt Injection | 44، 58 |
| Jailbreak | 44 |
| Error Analysis | 45 |
| Slice-based Evaluation | 45 |
| Continuous Evaluation | 46 |
| Drift | 46، 57 |
| Safety/Alignment | 44، 61 |

### 2.7 التطبيقات

| الموضوع | الفصول |
|---|---|
| RAG | 47 |
| Chunking | 47 |
| Vector Search | 47 |
| Hybrid Search | 48 |
| Reranking | 48 |
| GraphRAG | 48 |
| Agentic RAG | 48 |
| ReAct | 49 |
| Function Calling | 49 |
| Multi-Agent | 50 |
| Memory | 51 |
| CoT/Self-Consistency | 52 |
| Tree-of-Thoughts | 52 |
| Code Generation | 53 |
| Healthcare/Legal | 53 |
| Arabic NLP | 53 |

### 2.8 النشر والاتجاهات

| الموضوع | الفصول |
|---|---|
| vLLM/TGI | 54 |
| PagedAttention | 54 |
| Continuous Batching | 54، 55 |
| Quantization | 55، 63 |
| Speculative Decoding | 55 |
| Docker/K8s | 56 |
| Autoscaling | 56 |
| Observability | 57 |
| OpenTelemetry | 57 |
| Security/Governance | 58 |
| PII/Compliance | 58 |
| Cost Optimization | 59 |
| Caching | 59 |
| Test-Time Compute | 60 |
| DeepSeek-R1 | 60 |
| Scalable Oversight | 61 |
| Constitutional AI | 61 |
| RWKV/RetNet | 62 |
| BitNet/Edge | 63 |
| Career/Portfolio | 64 |

## 3. مسارات وصول سريعة

| إذا كنت تريد… | ابدأ بـ | ثم |
|---|---|---|
| فهم معادلة الانتباه | 10 | 11، 14 |
| بناء محوّل صغير | 10–11 | 12، مشروع 3 |
| تقليل ذاكرة الاستدلال | 13، 14 | 54، 55 |
| تدريب على بيانات عربية | 18، 19 | 20، 23 |
| ضبط نموذج 7B على GPU واحدة | 30، 31 | 32، مشروع 7 |
| محاذاة نموذج | 23، 33 | 34 |
| بناء RAG عربي | 47 | 48، 46 |
| بناء وكيل | 49 | 50، 51، 58 |
| تقييم نموذج | 41، 42 | 43، 45، 46 |
| نشر خدمة | 54 | 55، 56، 57، 59 |
| تقليل التكلفة | 59 | 55، 63 |
| فهم نماذج الاستدلال | 60 | 61، 52 |
| متابعة الأبحاث | 62، 63 | الملحق و |

## 4. مصفوفة الاعتماديات المختصرة

| تحتاج أولًا | قبل أن تقرأ |
|---|---|
| 2 | 3، 4، 5 |
| 3 | 4، 8، 9 |
| 6، 7 | 8، 9، 12 |
| 9، 10 | 11، 12 |
| 11، 12 | 13، 14، 17 |
| 13–17 | 18–23 |
| 18–23 | 24–29 |
| 30–32 | 33، 34 |
| 35–40 | 41–46 (للتقييم) |
| 41–46 | 47–53 (للتطبيقات) |
| 47–53 | 54–59 (للنشر) |
| 54–59 | 60–64 (للاتجاهات) |

## 5. البحث في الموقع

- استخدم مربع البحث أعلى الصفحة (MkDocs Material).
- ابحث بالمصطلح الإنجليزي إذا لم تظهر النتائج العربية.
- جرّب جذر الكلمة: «تقطيع» و«Token» و«BPE».
- ابحث عن رقم الفصل: `الفصل 31` أو `ch31`.
- استخدم `Ctrl+F` داخل الصفحة للعناوين الفرعية.
- إذا لم تجد موضوعًا، راجع [المسرد](a-glossary.md) أو [خريطة الكتاب](../front-matter/book-map.md).

## 6. اختصارات الوصول

| الاختصار | الوجهة |
|---|---|
| `ch01` … `ch64` | ملفات الفصول |
| `part-01` … `part-12` | مجلدات الأجزاء |
| `a-glossary` | المسرد |
| `b-equations` | المعادلات |
| `c-tools` | الأدوات |
| `d-gpu-cloud` | GPU/السحابة |
| `e-exercise-solutions` | الحلول |
| `f-resources` | المصادر |
| `g-interview-bank` | المقابلات |
| `h-cross-reference` | هذا الفهرس |

---

**السابق:** [الملحق ز: بنك أسئلة المقابلات](g-interview-bank.md) · **الفهرس:** [فهرس الكتاب](../front-matter/toc.md) · [الرئيسية](../index.md)
