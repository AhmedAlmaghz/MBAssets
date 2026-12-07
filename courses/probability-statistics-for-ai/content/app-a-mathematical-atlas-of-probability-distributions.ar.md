# الملحق (أ): الأطلس الرياضي الشامل للتوزيعات الاحتمالية

*(Atlas of Probability Distributions)*

يُوثِّق هذا الأطلس الخصائص الجبرية والتحليلية الدقيقة للتوزيعات الاحتمالية المنفصلة، والمتصلة، ومتعددة المتغيرات، متضمنةً دالة الكتلة أو الكثافة الاحتمالية، والفضاء العيني (Support)، والمعالم، والتوقع الرياضي $\mathbb{E}[X]$، والتباين $\text{Var}(X)$، والدالة المولدة للعزوم $M_X(t) = \mathbb{E}[e^{tX}]$، وإنتروبي شانون $H(X)$ أو $h(X)$ (بوحدة الـ Nats)، وأهم التطبيقات في الإحصاء والذكاء الاصطناعي.

---

### أولاً: التوزيعات الاحتمالية المنفصلة (Discrete Probability Distributions)

| التوزيع والرمز | دالة الكتلة الاحتمالية $P(X=x)$ والفضاء (Support) | التوقع $\mathbb{E}[X]$ والتباين $\text{Var}(X)$ | الدالة المولدة للعزوم $M_X(t)$ والإنتروبي $H(X)$ | التطبيقات المحورية في الإحصاء والذكاء الاصطناعي |
| :--- | :--- | :--- | :--- | :--- |
| **1. برنولي**<br>$\text{Bernoulli}(p)$<br>$0 < p < 1$<br>$(q = 1-p)$ | $$p^x (1-p)^{1-x}$$<br>$x \in \{0, 1\}$ | $$\mathbb{E}[X] = p$$<br>$$\text{Var}(X) = pq$$ | $$M_X(t) = q + p e^t$$<br>$$H(X) = -p\ln p - q\ln q$$ | التصنيف الثنائي (Binary Classification)، مخرجات دالة السيغمويد في الانحدار اللوجستي، وإسقاط الوحدات (Dropout) في الشبكات العصبية. |
| **2. ذو الحدين**<br>$\text{Binomial}(n, p)$<br>$n \in \mathbb{N}^+, 0 < p < 1$ | $$\binom{n}{x} p^x (1-p)^{n-x}$$<br>$x \in \{0, 1, \dots, n\}$ | $$\mathbb{E}[X] = np$$<br>$$\text{Var}(X) = npq$$ | $$M_X(t) = (q + p e^t)^n$$<br>$$H(X) = \frac{1}{2}\ln(2\pi e npq) + \mathcal{O}\left(\frac{1}{n}\right)$$ | نمذجة عدد النجاحات في $n$ محاولة مستقلة، تقييم دقة المصنفات على عينات الاختبار، واختبارات النسب الإحصائية. |
| **3. بواسون**<br>$\text{Poisson}(\lambda)$<br>$\lambda > 0$ | $$\frac{e^{-\lambda}\lambda^x}{x!}$$<br>$x \in \{0, 1, 2, \dots\}$ | $$\mathbb{E}[X] = \lambda$$<br>$$\text{Var}(X) = \lambda$$ | $$M_X(t) = \exp\left(\lambda(e^t - 1)\right)$$<br>$$H(X) \approx \frac{1}{2}\ln(2\pi e \lambda) - \frac{1}{12\lambda}$$ | نمذجة الأحداث النادرة في الزمن أو المكان، عدد الطلبات الواردة لخوادم الشبكة، وانحدار بواسون لبيانات العد (GLM). |
| **4. الهندسي (عدد المحاولات)**<br>$\text{Geometric}(p)$<br>$0 < p \le 1$ | $$(1-p)^{x-1}p$$<br>$x \in \{1, 2, 3, \dots\}$ | $$\mathbb{E}[X] = \frac{1}{p}$$<br>$$\text{Var}(X) = \frac{1-p}{p^2}$$ | $$M_X(t) = \frac{pe^t}{1 - qe^t}$$<br>($t < -\ln q$)<br>$$H(X) = \frac{-q\ln q - p\ln p}{p}$$ | التوزيع المنفصل الوحيد عديم الذاكرة (Memoryless)؛ يُستخدم لنمذجة زمن الانتظار المنفصل حتى أول نجاح أو أول عطل في الأنظمة. |
| **5. ذو الحدين السالب**<br>$\text{NegBin}(r, p)$<br>$r \in \mathbb{N}^+, 0 < p \le 1$<br>*(عدد الفشل قبل $r$ نجاح)* | $$\binom{x+r-1}{x} p^r (1-p)^x$$<br>$x \in \{0, 1, 2, \dots\}$ | $$\mathbb{E}[X] = \frac{r(1-p)}{p}$$<br>$$\text{Var}(X) = \frac{r(1-p)}{p^2}$$ | $$M_X(t) = \left(\frac{p}{1 - qe^t}\right)^r$$<br>($t < -\ln q$) | بديل لتوزيع بواسون عند وجود **فرط التشتت (Overdispersion)** حيث $\text{Var}(X) > \mathbb{E}[X]$، كما في بيانات التعبير الجيني (RNA-Seq). |
| **6. فوق الهندسي**<br>$\text{Hypergeom}(N, K, n)$ | $$\frac{\binom{K}{x}\binom{N-K}{n-x}}{\binom{N}{n}}$$<br>$\max(0, n+K-N) \le x \le \min(n, K)$ | $$\mathbb{E}[X] = n\frac{K}{N}$$<br>$$\text{Var}(X) = n\frac{K}{N}\frac{N-K}{N}\frac{N-n}{N-1}$$ | لا توجد صيغة مغلقة بسيطة (تُكتب بدلالة الدوال فوق الهندسية المعممة ${}_2F_1$) | المعاينة **بدون إرجاع** من مجتمع محدود حجمه $N$؛ رقابة الجودة الصناعية، واختبار فيشر الدقيق (Fisher's Exact Test). |
| **7. المنتظم المنفصل**<br>$\text{Unif}\{1, \dots, K\}$ | $$\frac{1}{K}$$<br>$x \in \{1, 2, \dots, K\}$ | $$\mathbb{E}[X] = \frac{K+1}{2}$$<br>$$\text{Var}(X) = \frac{K^2 - 1}{12}$$ | $$M_X(t) = \frac{e^t(1 - e^{Kt})}{K(1 - e^t)}$$<br>$$H(X) = \ln K$$ | يُحقق **الإنتروبي الأقصى** على فضاء منتهٍ غير مقيد؛ التوزيع القبلي غير المعلوماتي، وحالة $T \to \infty$ في دالة Softmax. |
| **8. متعدد الحدود**<br>$\text{Multinomial}(n, \mathbf{p})$<br>$\sum_{i=1}^K p_i = 1$ | $$\frac{n!}{x_1!\cdots x_K!} \prod_{i=1}^K p_i^{x_i}$$<br>$\sum_{i=1}^K x_i = n$ | $$\mathbb{E}[X_i] = np_i$$<br>$$\text{Var}(X_i) = np_i(1-p_i)$$<br>$$\text{Cov}(X_i, X_j) = -np_ip_j$$ | $$M_{\mathbf{X}}(\mathbf{t}) = \left(\sum_{i=1}^K p_i e^{t_i}\right)^n$$ | التصنيف متعدد الفئات (Multi-class Classification)، نماذج حقيبة الكلمات (Bag-of-Words)، ومخرجات طبقة Softmax في النماذج اللغوية. |

---

### ثانياً: التوزيعات الاحتمالية المتصلة (Continuous Probability Distributions)

| التوزيع والرمز | دالة الكثافة الاحتمالية $f_X(x)$ والفضاء (Support) | التوقع $\mathbb{E}[X]$ والتباين $\text{Var}(X)$ | الدالة المولدة للعزوم $M_X(t)$ والإنتروبي التفاضلي $h(X)$ | التطبيقات المحورية في الإحصاء والذكاء الاصطناعي |
| :--- | :--- | :--- | :--- | :--- |
| **1. المنتظم المتصل**<br>$\text{Unif}(a, b)$<br>$-\infty < a < b < \infty$ | $$\frac{1}{b-a}$$<br>$x \in [a, b]$ | $$\mathbb{E}[X] = \frac{a+b}{2}$$<br>$$\text{Var}(X) = \frac{(b-a)^2}{12}$$ | $$M_X(t) = \frac{e^{tb} - e^{ta}}{t(b-a)}$$<br>$$h(X) = \ln(b-a)$$ | توليد الأرقام العشوائية الزائفة، تحويل التكامل الاحتمالي العكسي ($U = F_X(X) \sim \text{Unif}(0,1)$)، والتوزيع القبلي على فترة محدودة. |
| **2. الطبيعي (الغاوسي)**<br>$\mathcal{N}(\mu, \sigma^2)$<br>$\mu \in \mathbb{R}, \sigma > 0$ | $$\frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$<br>$x \in (-\infty, \infty)$ | $$\mathbb{E}[X] = \mu$$<br>$$\text{Var}(X) = \sigma^2$$ | $$M_X(t) = \exp\left(\mu t + \frac{1}{2}\sigma^2 t^2\right)$$<br>$$h(X) = \frac{1}{2}\ln(2\pi e \sigma^2)$$ | حجر الزاوية في مبرهنة النهاية المركزية (CLT)، نموذج الضجيج في الانحدار الخطي، الفضاء الكامن في VAEs، ونماذج الانتشار (DDPMs). |
| **3. الأسي**<br>$\text{Exp}(\lambda)$<br>$\lambda > 0$ (المعدل) | $$\lambda e^{-\lambda x}$$<br>$x \in [0, \infty)$ | $$\mathbb{E}[X] = \frac{1}{\lambda}$$<br>$$\text{Var}(X) = \frac{1}{\lambda^2}$$ | $$M_X(t) = \frac{\lambda}{\lambda - t} \quad (t < \lambda)$$<br>$$h(X) = 1 - \ln \lambda$$ | التوزيع المتصل الوحيد عديم الذاكرة؛ نمذجة الزمن بين الأحداث في عمليات بواسون، وهندسة الموثوقية وتحليل البقاء (Survival Analysis). |
| **4. غاما**<br>$\text{Gamma}(\alpha, \beta)$<br>$\alpha, \beta > 0$ *(الشكل والمعدل)* | $$\frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\beta x}$$<br>$x \in (0, \infty)$ | $$\mathbb{E}[X] = \frac{\alpha}{\beta}$$<br>$$\text{Var}(X) = \frac{\alpha}{\beta^2}$$ | $$M_X(t) = \left(\frac{\beta}{\beta - t}\right)^\alpha \quad (t < \beta)$$<br>$$h(X) = \alpha - \ln\beta + \ln\Gamma(\alpha) + (1-\alpha)\psi(\alpha)$$ | زمن الانتظار حتى وقوع الحدث رقم $\alpha$ في عملية بواسون، التوزيع القبلي المرافق لمعدل بواسون ولدقة التوزيع الطبيعي ($\tau = 1/\sigma^2$). |
| **5. بيتا**<br>$\text{Beta}(\alpha, \beta)$<br>$\alpha, \beta > 0$ | $$\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} x^{\alpha-1}(1-x)^{\beta-1}$$<br>$x \in (0, 1)$ | $$\mathbb{E}[X] = \frac{\alpha}{\alpha+\beta}$$<br>$$\text{Var}(X) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$$ | لا توجد صيغة ابتدائية لـ $M_X(t)$<br>$$h(X) = \ln B(\alpha,\beta) - (\alpha-1)\psi(\alpha) - (\beta-1)\psi(\beta) + (\alpha+\beta-2)\psi(\alpha+\beta)$$ | نمذجة الاحتمالات والنسب المئوية عشوائياً، التوزيع القبلي المرافق لتوزيعي برنولي وذي الحدين، وخوارزمية Thompson Sampling في التعلم المعزز. |
| **6. كاي-تربيع**<br>$\chi^2_\nu$<br>$\nu \in \mathbb{N}^+$ *(درجات الحرية)* | $$\frac{1}{2^{\nu/2}\Gamma(\nu/2)} x^{\nu/2 - 1} e^{-x/2}$$<br>$x \in (0, \infty)$<br>*(حالة خاصة: $\text{Gamma}(\frac{\nu}{2}, \frac{1}{2})$)* | $$\mathbb{E}[X] = \nu$$<br>$$\text{Var}(X) = 2\nu$$ | $$M_X(t) = (1 - 2t)^{-\nu/2} \quad \left(t < \frac{1}{2}\right)$$ | توزيع مجموع مربعات $\nu$ متغيرات طبيعية قياسية مستقلة؛ توزيع تباين العينة $\frac{(n-1)S^2}{\sigma^2}$، واختبارات جودة المطابقة والاستقلالية. |
| **7. توزيع $t$ لستودنت**<br>$t_\nu$<br>$\nu > 0$ | $$\frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,\Gamma\left(\frac{\nu}{2}\right)} \left(1 + \frac{x^2}{\nu}\right)^{-\frac{\nu+1}{2}}$$<br>$x \in (-\infty, \infty)$ | $$\mathbb{E}[X] = 0 \quad (\nu > 1)$$<br>$$\text{Var}(X) = \frac{\nu}{\nu - 2} \quad (\nu > 2)$$ | غير معرفة لأن العزوم من الرتبة $k \ge \nu$ غير منتهية (توزيع ثقيل الذيل Heavy-tailed). | الاستدلال حول متوسط المجتمع عندما يكون التباين $\sigma^2$ مجهولاً، والنمذجة المتينة (Robust Regression) المقاومة للقيم الشاذة، وخوارزمية $t$-SNE. |
| **8. توزيع $F$ لفيشر**<br>$F_{\nu_1, \nu_2}$<br>$\nu_1, \nu_2 \in \mathbb{N}^+$ | $$\frac{\sqrt{\frac{(\nu_1 x)^{\nu_1}\nu_2^{\nu_2}}{(\nu_1 x + \nu_2)^{\nu_1+\nu_2}}}}{x\, B\left(\frac{\nu_1}{2}, \frac{\nu_2}{2}\right)}$$<br>$x \in (0, \infty)$ | $$\mathbb{E}[X] = \frac{\nu_2}{\nu_2 - 2} \quad (\nu_2 > 2)$$<br>$$\text{Var}(X) = \frac{2\nu_2^2(\nu_1+\nu_2-2)}{\nu_1(\nu_2-2)^2(\nu_2-4)}$$<br>$(\nu_2 > 4)$ | غير معرفة | توزيع نسبة متغيري كاي-تربيع مستقلين مقسومين على درجات حريتهما؛ الأساس الرياضي لتحليل التباين (ANOVA) واختبار المعنوية الكلية للانحدار. |
| **9. لابلاس (الأسي المزدوج)**<br>$\text{Laplace}(\mu, b)$<br>$\mu \in \mathbb{R}, b > 0$ | $$\frac{1}{2b}\exp\left(-\frac{|x-\mu|}{b}\right)$$<br>$x \in (-\infty, \infty)$ | $$\mathbb{E}[X] = \mu$$<br>$$\text{Var}(X) = 2b^2$$ | $$M_X(t) = \frac{e^{\mu t}}{1 - b^2 t^2} \quad (|t| < 1/b)$$<br>$$h(X) = 1 + \ln(2b)$$ | التوزيع القبلي المولِّد لتنظيم **LASSO ($L_1$ Regularization)** الذي يفرض التناثر (Sparsity)، وآلية لابلاس في الخصوصية التفاضلية (Differential Privacy). |
| **10. كوشي**<br>$\text{Cauchy}(x_0, \gamma)$ | $$\frac{1}{\pi\gamma\left[1 + \left(\frac{x-x_0}{\gamma}\right)^2\right]}$$<br>$x \in (-\infty, \infty)$ | **غير معرَّف** (التكامل لا يتقارب مطلقاً)<br>$\text{Var}(X)$: **غير معرَّف** | غير معرفة؛ الدالة المميزة:<br>$$\varphi_X(t) = \exp(i x_0 t - \gamma|t|)$$<br>$$h(X) = \ln(4\pi\gamma)$$ | حالة خاصة لتوزيع $t$ عند $\nu=1$؛ المثال الكلاسيكي لتوزيع يفشل فيه قانون الأعداد الكبيرة (LLN) ومبرهنة النهاية المركزية (CLT) لعدم وجود توقع. |

---

### ثالثاً: التوزيعات متعددة المتغيرات وجدول المرافقات القبلية (Multivariate Distributions & Conjugate Priors)

1. **التوزيع الطبيعي متعدد المتغيرات $\mathbf{X} \sim \mathcal{N}_d(\boldsymbol{\mu}, \boldsymbol{\Sigma})$:**
   $$f_{\mathbf{X}}(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right), \qquad h(\mathbf{X}) = \frac{1}{2}\ln\left((2\pi e)^d |\boldsymbol{\Sigma}|\right)$$
2. **توزيع ديريشليه $\mathbf{p} \sim \text{Dirichlet}(\boldsymbol{\alpha})$ على المبسط الاحتمالي $\Delta_{K-1}$:**
   $$f(\mathbf{p}; \boldsymbol{\alpha}) = \frac{\Gamma\left(\sum_{k=1}^K \alpha_k\right)}{\prod_{k=1}^K \Gamma(\alpha_k)} \prod_{k=1}^K p_k^{\alpha_k - 1}, \qquad \mathbb{E}[p_k] = \frac{\alpha_k}{\alpha_0}, \quad \text{Var}(p_k) = \frac{\alpha_k(\alpha_0 - \alpha_k)}{\alpha_0^2(\alpha_0 + 1)} \quad \left(\alpha_0 = \sum_{j=1}^K \alpha_j\right)$$

#### جدول التحديث البايزي الفوري للمرافقات القبلية القياسية (Master Conjugate Prior Table)

| دالة المعقولية (Likelihood) | المعلمة المجهولة | التوزيع القبلي المرافق (Conjugate Prior) | التوزيع البعدي الدقيق (Posterior Distribution) | التوقع البعدي (Posterior Mean / Bayes Estimator) |
| :--- | :--- | :--- | :--- | :--- |
| **برنولي / ذو الحدين**<br>$x \sim \text{Bin}(n, \theta)$ | احتمالية النجاح<br>$\theta \in (0, 1)$ | $$\text{Beta}(\alpha, \beta)$$ | $$\text{Beta}(\alpha + x,\; \beta + n - x)$$ | $$\frac{\alpha + x}{\alpha + \beta + n}$$ |
| **بواسون**<br>$x_1,\dots,x_n \stackrel{\text{i.i.d}}{\sim} \text{Pois}(\lambda)$ | معدل الحدوث<br>$\lambda > 0$ | $$\text{Gamma}(\alpha, \beta)$$ | $$\text{Gamma}\left(\alpha + \sum_{i=1}^n x_i,\; \beta + n\right)$$ | $$\frac{\alpha + \sum_{i=1}^n x_i}{\beta + n}$$ |
| **الأسي**<br>$x_1,\dots,x_n \stackrel{\text{i.i.d}}{\sim} \text{Exp}(\lambda)$ | معدل الفشل<br>$\lambda > 0$ | $$\text{Gamma}(\alpha, \beta)$$ | $$\text{Gamma}\left(\alpha + n,\; \beta + \sum_{i=1}^n x_i\right)$$ | $$\frac{\alpha + n}{\beta + \sum_{i=1}^n x_i}$$ |
| **متعدد الحدود**<br>$\mathbf{x} \sim \text{Mult}(n, \mathbf{p})$ | متجه الاحتمالات<br>$\mathbf{p} \in \Delta_{K-1}$ | $$\text{Dirichlet}(\boldsymbol{\alpha})$$ | $$\text{Dirichlet}(\boldsymbol{\alpha} + \mathbf{x})$$ | $$\mathbb{E}[p_k\mid\mathbf{x}] = \frac{\alpha_k + x_k}{\sum_{j=1}^K \alpha_j + n}$$ |
| **الطبيعي (تباين معلوم $\sigma^2$)**<br>$x_1,\dots,x_n \stackrel{\text{i.i.d}}{\sim} \mathcal{N}(\mu, \sigma^2)$ | المتوسط<br>$\mu \in \mathbb{R}$ | $$\mathcal{N}(\mu_0, \sigma_0^2)$$ | $$\mathcal{N}(\mu_n, \sigma_n^2)$$<br>$$\frac{1}{\sigma_n^2} = \frac{1}{\sigma_0^2} + \frac{n}{\sigma^2}$$ | $$\mu_n = \sigma_n^2\left(\frac{\mu_0}{\sigma_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$$ |
| **الطبيعي (متوسط معلوم $\mu$)**<br>$x_1,\dots,x_n \stackrel{\text{i.i.d}}{\sim} \mathcal{N}(\mu, \tau^{-1})$ | الدقة (Precision)<br>$\tau = \frac{1}{\sigma^2} > 0$ | $$\text{Gamma}(\alpha, \beta)$$ | $$\text{Gamma}\left(\alpha + \frac{n}{2},\; \beta + \frac{1}{2}\sum_{i=1}^n (x_i-\mu)^2\right)$$ | $$\frac{\alpha + n/2}{\beta + \frac{1}{2}\sum_{i=1}^n (x_i-\mu)^2}$$ |

---

### رابعاً: الشبكة الكونية للعلاقات والتحولات الحدية بين التوزيعات

لا تعيش التوزيعات الاحتمالية في جزر منعزلة، بل ترتبط بشبكة رياضية مدهشة من التحولات الجبرية والنهايات التقاربية:

1. **من فوق الهندسي إلى ذي الحدين (حد المجتمع اللانهائي):**
   $$\text{Hypergeom}(N, K, n) \xrightarrow{N \to \infty,\; K/N \to p} \text{Binomial}(n, p)$$
2. **من ذي الحدين إلى بواسون (قانون الأحداث النادرة):**
   $$\text{Binomial}(n, p) \xrightarrow{n \to \infty,\; p \to 0,\; np \to \lambda} \text{Poisson}(\lambda)$$
3. **من ذي الحدين وبواسون إلى الطبيعي (مبرهنة دي موافر-لابلاس و CLT):**
   $$\frac{\text{Bin}(n,p) - np}{\sqrt{np(1-p)}} \xrightarrow{d} \mathcal{N}(0, 1) \quad (n \to \infty), \qquad \frac{\text{Pois}(\lambda) - \lambda}{\sqrt{\lambda}} \xrightarrow{d} \mathcal{N}(0, 1) \quad (\lambda \to \infty)$$
4. **من الأسي إلى غاما وإيرلانغ وكاي-تربيع:**
   - إذا كانت $X_1, \dots, X_k \stackrel{\text{i.i.d}}{\sim} \text{Exp}(\lambda)$، فإن $\sum_{i=1}^k X_i \sim \text{Gamma}(k, \lambda) = \text{Erlang}(k, \lambda)$.
   - إذا كانت $Z_1, \dots, Z_\nu \stackrel{\text{i.i.d}}{\sim} \mathcal{N}(0, 1)$، فإن $Z_i^2 \sim \chi^2_1 = \text{Gamma}\left(\frac{1}{2}, \frac{1}{2}\right)$، ومجموعها $\sum_{i=1}^\nu Z_i^2 \sim \chi^2_\nu = \text{Gamma}\left(\frac{\nu}{2}, \frac{1}{2}\right)$.
   - في حالة خاصة عند $\nu = 2$: $\chi^2_2 = \text{Exp}\left(\frac{1}{2}\right)$.
5. **من غاما إلى بيتا:**
   - إذا كان $U \sim \text{Gamma}(\alpha, \lambda)$ و $V \sim \text{Gamma}(\beta, \lambda)$ مستقلين، فإن $\frac{U}{U+V} \sim \text{Beta}(\alpha, \beta)$.
6. **من الطبيعي وكاي-تربيع إلى $t$ و $F$ وكوشي:**
   - إذا كان $Z \sim \mathcal{N}(0, 1)$ و $W \sim \chi^2_\nu$ مستقلين، فإن $T = \frac{Z}{\sqrt{W/\nu}} \sim t_\nu$.
   - عند $\nu = 1$: $t_1 = \frac{Z_1}{|Z_2|} \sim \text{Cauchy}(0, 1)$؛ وعند $\nu \to \infty$: $t_\nu \xrightarrow{d} \mathcal{N}(0, 1)$.
   - إذا كان $T \sim t_\nu$، فإن $T^2 \sim F_{1, \nu}$.

---
