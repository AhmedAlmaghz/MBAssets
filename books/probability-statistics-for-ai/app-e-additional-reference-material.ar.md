# الملحق (ه): ملحق

*(Appendix)*

تُمثِّل هذه المسائل الثلاث تتويجاً عملياً للموسوعة؛ إذ لا تقتصر كل مسألة على فصل واحد، بل تربط بين عدة أبواب (الاحتمالات، الاستدلال المعلمي والبايزي، الانحدار، سلاسل ماركوف، نظرية المعلومات، والذكاء الاصطناعي التوليدي) في منظومة واحدة متكاملة.

---

### المسألة التكاملية الأولى (Capstone Problem 1): من نظرية الموثوقية والتقدير إلى الإحصاء البايزي ونظرية المعلومات
**(تربط الفصول: 7، 10، 11، 22، 26)**

تُصنِّع شركة تقنية معالجات كمومية للتعلم العميق. يعتمد زمن بقاء المعالج قبل أول عطل حراري $X$ (بآلاف الساعات) على معلمة معدل الفشل $\lambda > 0$ وفق التوزيع الأسي $f(x \mid \lambda) = \lambda e^{-\lambda x}$ لـ $x > 0$.
1. **(التقدير التكراري ومعلومات فيشر - الفصل 10):** إذا رُصِدت عينة عشوائية مستقلة $X_1, \dots, X_n$ بمتوسط حسابي $\bar{X}$، فاشتق مقدر الإمكان الأعظم $\hat{\lambda}_{\text{MLE}}$، واحسب معلومات فيشر $I_n(\lambda)$، وأثبت أن المقدر $T = \bar{X}$ يحقق الحد الأدنى لكرامر-راو (CRLB) لتقدير متوسط العمر $\theta = \frac{1}{\lambda}$.
2. **(فترات الثقة الدقيقة - الفصل 11):** باستخدام حقيقة أن $2\lambda \sum_{i=1}^n X_i \sim \chi^2_{2n}$، اشتق فترة ثقة دقيقة بنسبة $(1-\alpha)100\%$ للمعلمة $\lambda$، واحسبها عددياً إذا كان $n = 10$ معالجات ومجموع أعمارها $\sum_{i=1}^{10} x_i = 50$ ألف ساعة عند $\alpha = 0.05$.
3. **(الاستدلال البايزي وتقدير MAP - الفصل 22):** يفترض كبير المهندسين توزيعاً قبلياً لمعدل الفشل $\lambda \sim \text{Gamma}(\alpha_0 = 2, \beta_0 = 10)$. أوجد التوزيع البعدي $p(\lambda \mid \mathbf{x})$، واحسب التوقع البعدي $\hat{\lambda}_{\text{Bayes}}$ ومقدر الاحتمال البعدي الأعظم $\hat{\lambda}_{\text{MAP}}$ للبيانات السابقة ($n=10, \sum x_i = 50$).
4. **(نظرية المعلومات وتباعد كولباك-ليبلر - الفصل 26):** إذا كان التوزيع الحقيقي لأعمار المعالجات هو $P = \text{Exp}(\lambda_1)$، بينما استخدم مهندس الذكاء الاصطناعي نموذجاً تقريبياً $Q = \text{Exp}(\lambda_2)$، فأثبت أن تباعد كولباك-ليبلر يُعطى بالصيغة المغلقة:
   $$D_{\text{KL}}(P \parallel Q) = \ln\left(\frac{\lambda_1}{\lambda_2}\right) + \frac{\lambda_2}{\lambda_1} - 1$$
   ثم احسب مقدار فقدان المعلومات (بالـ Nats) إذا استخدمنا $\lambda_1 = \hat{\lambda}_{\text{MLE}}$ و $\lambda_2 = \hat{\lambda}_{\text{Bayes}}$.

#### الحل التفصيلي الكامل للمسألة التكاملية الأولى:

**1. اشتقاق MLE ومعلومات فيشر وحد كرامر-راو:**
- دالة لوغاريتم الإمكان (Log-Likelihood):
  $$\ell(\lambda) = \sum_{i=1}^n \ln\left(\lambda e^{-\lambda x_i}\right) = n\ln \lambda - \lambda \sum_{i=1}^n x_i$$
- بالاشتقاق بالنسبة لـ $\lambda$ والمساواة بالصفر:
  $$\frac{\partial \ell}{\partial \lambda} = \frac{n}{\lambda} - \sum_{i=1}^n x_i = 0 \implies \hat{\lambda}_{\text{MLE}} = \frac{n}{\sum_{i=1}^n X_i} = \frac{1}{\bar{X}}$$
- معلومات فيشر في العينة حول $\lambda$:
  $$I_n(\lambda) = -\mathbb{E}\left[\frac{\partial^2 \ell}{\partial \lambda^2}\right] = -\mathbb{E}\left[-\frac{n}{\lambda^2}\right] = \frac{n}{\lambda^2}$$
- لتقدير متوسط العمر $\theta = g(\lambda) = \frac{1}{\lambda}$، لدينا المقدر $T = \bar{X}$. بما أن $\mathbb{E}[\bar{X}] = \frac{1}{\lambda} = \theta$، فإن $T$ غير متحيز، وتباينه الفعلي هو:
  $$\text{Var}(\bar{X}) = \frac{\text{Var}(X_1)}{n} = \frac{1/\lambda^2}{n} = \frac{\theta^2}{n}$$
- وبما أن الحد الأدنى لكرامر-راو لتقدير $g(\lambda) = \lambda^{-1}$ هو:
  $$\text{CRLB} = \frac{[g'(\lambda)]^2}{I_n(\lambda)} = \frac{(-\lambda^{-2})^2}{n / \lambda^2} = \frac{\lambda^{-4}}{n\lambda^{-2}} = \frac{1}{n\lambda^2} = \frac{\theta^2}{n}$$
  فإن $\text{Var}(\bar{X}) = \text{CRLB}$، أي أن $\bar{X}$ هو المقدر غير المتحيز ذو التباين الأصغر بانتظام (UMVUE).

**2. فترة الثقة الدقيقة باستخدام الكمية المحورية $\chi^2_{2n}$:**
- الكمية المحورية هي $Q = 2\lambda \sum_{i=1}^n X_i \sim \chi^2_{2n}$. عند مستوى ثقة $1-\alpha$:
  $$P\left(\chi^2_{1-\alpha/2,\; 2n} \le 2\lambda \sum_{i=1}^n X_i \le \chi^2_{\alpha/2,\; 2n}\right) = 1 - \alpha$$
  $$\implies \text{CI}_{1-\alpha}(\lambda) = \left[\frac{\chi^2_{1-\alpha/2,\; 2n}}{2\sum_{i=1}^n x_i},\; \frac{\chi^2_{\alpha/2,\; 2n}}{2\sum_{i=1}^n x_i}\right]$$
- بالتعويض العددي ($n=10 \implies df = 20$، $\sum x_i = 50 \implies 2\sum x_i = 100$، $\alpha = 0.05$):
  من جدول كاي-تربيع (الملحق د) عند $\nu = 20$: $\chi^2_{0.975, 20} = 9.5908$ و $\chi^2_{0.025, 20} = 34.1696$.
  $$\text{CI}_{95\%}(\lambda) = \left[\frac{9.5908}{100},\; \frac{34.1696}{100}\right] = [0.0959,\; 0.3417] \text{ عطل لكل ألف ساعة}$$
  (لاحظ أن $\hat{\lambda}_{\text{MLE}} = \frac{10}{50} = 0.20$ يقع داخل الفترة).

**3. التحديث البايزي وتقدير MAP:**
- بما أن توزيع غاما مرافق للتوزيع الأسي (الملحق أ)، فإن التوزيع البعدي لـ $\lambda \mid \mathbf{x}$ هو:
  $$\lambda \mid \mathbf{x} \sim \text{Gamma}\left(\alpha_n = \alpha_0 + n,\; \beta_n = \beta_0 + \sum_{i=1}^n x_i\right) = \text{Gamma}(2 + 10,\; 10 + 50) = \text{Gamma}(12,\; 60)$$
- التوقع البعدي (مقدر بايز تحت دالة الخسارة التربيعية):
  $$\hat{\lambda}_{\text{Bayes}} = \mathbb{E}[\lambda \mid \mathbf{x}] = \frac{\alpha_n}{\beta_n} = \frac{12}{60} = 0.2000$$
- منوال التوزيع البعدي (مقدر MAP) لتوزيع $\text{Gamma}(\alpha_n, \beta_n)$ هو $\frac{\alpha_n - 1}{\beta_n}$:
  $$\hat{\lambda}_{\text{MAP}} = \frac{12 - 1}{60} = \frac{11}{60} \approx 0.1833$$

**4. برهان وحساب تباعد كولباك-ليبلر $D_{\text{KL}}(P \parallel Q)$:**
- من تعريف تباعد كولباك-ليبلر المتصل:
  $$D_{\text{KL}}(P \parallel Q) = \int_0^\infty \lambda_1 e^{-\lambda_1 x} \ln\left(\frac{\lambda_1 e^{-\lambda_1 x}}{\lambda_2 e^{-\lambda_2 x}}\right) dx = \int_0^\infty \lambda_1 e^{-\lambda_1 x} \left[\ln\left(\frac{\lambda_1}{\lambda_2}\right) - (\lambda_1 - \lambda_2)x\right] dx$$
- بما أن $\int_0^\infty \lambda_1 e^{-\lambda_1 x} dx = 1$ والتوقع $\mathbb{E}_P[X] = \int_0^\infty x \lambda_1 e^{-\lambda_1 x} dx = \frac{1}{\lambda_1}$:
  $$D_{\text{KL}}(P \parallel Q) = \ln\left(\frac{\lambda_1}{\lambda_2}\right) - (\lambda_1 - \lambda_2)\left(\frac{1}{\lambda_1}\right) = \ln\left(\frac{\lambda_1}{\lambda_2}\right) + \frac{\lambda_2}{\lambda_1} - 1 \quad \blacksquare$$
- إذا قارنّا $\lambda_1 = \hat{\lambda}_{\text{MLE}} = 0.20$ مع $\lambda_2 = \hat{\lambda}_{\text{MAP}} = \frac{11}{60}$:
  $$D_{\text{KL}}(P \parallel Q) = \ln\left(\frac{12/60}{11/60}\right) + \frac{11/60}{12/60} - 1 = \ln\left(\frac{12}{11}\right) + \frac{11}{12} - 1 \approx 0.08701 - 0.08333 = 0.00368 \text{ Nats}$$

---

### المسألة التكاملية الثانية (Capstone Problem 2): من سلاسل ماركوف إلى النماذج اللغوية الكبيرة (LLMs) ودرجة الحرارة وتوجيه RLHF
**(تربط الفصول: 23، 26، 28)**

لنفترض نموذجاً لغوياً مصغراً يولِّد تسلسلات من الرموز البرمجية ضمن قاموس مكوَّن من $3$ رموز فقط: $V = \{\texttt{IF}, \texttt{THEN}, \texttt{END}\}$.
1. **(سلاسل ماركوف - الفصل 23):** في الجيل الأول من النموذج (نموذج Bigram ماركوفي)، كانت مصفوفة الانتقال بين الرموز هي:
   $$\mathbf{P} = \begin{pmatrix} 0.0 & 0.8 & 0.2 \\ 0.3 & 0.2 & 0.5 \\ 0.6 & 0.4 & 0.0 \end{pmatrix}$$
   أوجد التوزيع المستقر $\boldsymbol{\pi} = (\pi_1, \pi_2, \pi_3)$ لهذه السلسلة، واحسب معدل الإنتروبي (Entropy Rate) للسلسلة بالـ Bits: $H(\mathcal{X}) = -\sum_{i=1}^3 \pi_i \sum_{j=1}^3 P_{ij}\log_2 P_{ij}$.
2. **(النماذج اللغوية الكبيرة ودرجة الحرارة - الفصل 28):** في الجيل الحديث (Transformer LLM)، وعند سياق معين $x$، أخرجت الطبقة الخطية الأخيرة درجات اللوجيت الخام (Logits) للرموز الثلاثة: $\mathbf{z} = (z_1, z_2, z_3) = (2.0,\; 1.0,\; 0.0)$.
   احسب التوزيع الاحتمالي المولَّد $\pi_{\text{ref}}(y \mid x)$ عند درجة حرارة $T = 1$، ثم عند $T = 0.5$.
3. **(التوجيه البشري RLHF - الفصل 28):** لتقليل الأخطاء البرمجية، تم تدريب نموذج مكافأة (Reward Model) أعطى المكافآت التالية للرموز الثلاثة في هذا السياق: $r(x, \texttt{IF}) = 1.0$، $r(x, \texttt{THEN}) = 3.0$، $r(x, \texttt{END}) = 0.0$.
   إذا كان معامل عقوبة كولباك-ليبلر هو $\beta = 1.0$، فأوجد السياسة المثلى الموجهة $\pi^*(y \mid x)$، واحسب مقدار التباعد $D_{\text{KL}}\left(\pi^*(\cdot \mid x) \parallel \pi_{\text{ref}}(\cdot \mid x)\right)$.

#### الحل التفصيلي الكامل للمسألة التكاملية الثانية:

**1. التوزيع المستقر ومعدل إنتروبي سلسلة ماركوف:**
- نحل النظام الخطي $\boldsymbol{\pi}\mathbf{P} = \boldsymbol{\pi}$ مع $\pi_1 + \pi_2 + \pi_3 = 1$:
  $$\begin{cases} 0.3\pi_2 + 0.6\pi_3 = \pi_1 \\ 0.8\pi_1 + 0.2\pi_2 + 0.4\pi_3 = \pi_2 \\ 0.2\pi_1 + 0.5\pi_2 = \pi_3 \end{cases}$$
- من المعادلة الثالثة: $\pi_3 = 0.2\pi_1 + 0.5\pi_2$. نعوضها في المعادلة الأولى:
  $$0.3\pi_2 + 0.6(0.2\pi_1 + 0.5\pi_2) = \pi_1 \implies 0.12\pi_1 + 0.6\pi_2 = \pi_1 \implies 0.6\pi_2 = 0.88\pi_1 \implies \pi_2 = \frac{22}{15}\pi_1$$
- نعوض في معادلة $\pi_3$:
  $$\pi_3 = \frac{3}{15}\pi_1 + \frac{11}{15}\pi_1 = \frac{14}{15}\pi_1$$
- من شرط المعايرة $\pi_1 + \frac{22}{15}\pi_1 + \frac{14}{15}\pi_1 = \frac{51}{15}\pi_1 = 1$:
  $$\pi_1 = \frac{15}{51} = \frac{5}{17} \approx 0.2941, \qquad \pi_2 = \frac{22}{51} \approx 0.4314, \qquad \pi_3 = \frac{14}{51} \approx 0.2745$$
- حساب إنتروبي كل صف $H(\mathbf{P}_{i,\cdot})$ بالـ Bits:
  - الصف 1 $(0, 0.8, 0.2)$: $H_1 = -(0.8\log_2 0.8 + 0.2\log_2 0.2) = 0.7219 \text{ bits}$.
  - الصف 2 $(0.3, 0.2, 0.5)$: $H_2 = -(0.3\log_2 0.3 + 0.2\log_2 0.2 + 0.5\log_2 0.5) = 1.4855 \text{ bits}$.
  - الصف 3 $(0.6, 0.4, 0)$: $H_3 = -(0.6\log_2 0.6 + 0.4\log_2 0.4) = 0.9710 \text{ bits}$.
- معدل الإنتروبي للسلسلة:
  $$H(\mathcal{X}) = \sum_{i=1}^3 \pi_i H_i = \frac{15}{51}(0.7219) + \frac{22}{51}(1.4855) + \frac{14}{51}(0.9710) \approx 0.2123 + 0.6408 + 0.2665 = 1.1196 \text{ bits/symbol}$$

**2. احتمالات دالة Softmax عند درجات حرارة مختلفة:**
- عند $T = 1$: اللوجيتات هي $\mathbf{z} = (2, 1, 0)$. الأسيات هي $(e^2, e^1, e^0) \approx (7.3891, 2.7183, 1.0000)$، ومجموعها $Z_1 \approx 11.1073$:
  $$\pi_{\text{ref}}(\cdot \mid x) = \left(\frac{e^2}{e^2+e+1},\; \frac{e}{e^2+e+1},\; \frac{1}{e^2+e+1}\right) \approx (0.6652,\; 0.2447,\; 0.0900)$$
- عند $T = 0.5$: اللوجيتات المقسومة على $T$ تصبح $\mathbf{z}/0.5 = (4, 2, 0)$. الأسيات هي $(e^4, e^2, 1) \approx (54.5982, 7.3891, 1.0000)$، ومجموعها $Z_{0.5} \approx 62.9872$:
  $$P_{T=0.5}(\cdot \mid x) \approx (0.8668,\; 0.1173,\; 0.0159)$$
  (نلاحظ كيف أدى خفض الحرارة إلى تركيز الاحتمال بقوة نحو الرمز الأول $\texttt{IF}$).

**3. السياسة المثلى في RLHF وتباعد كولباك-ليبلر:**
- من المبرهنة 28.4، السياسة المثلى المقيدة بتباعد KL عند $\beta = 1$ هي:
  $$\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right) \propto \exp(z_y) \exp(r(x, y)) = \exp\left(z_y + r(x, y)\right)$$
  (نتيجة رياضية بالغة الأناقة: إضافة مكافأة RLHF عند $\beta=1$ وتوزيع مرجعي عند $T=1$ تكافئ تماماً جمع متجه المكافآت $\mathbf{r}$ مباشرةً مع متجه اللوجيتات المرجعية $\mathbf{z}$!).
- اللوجيتات المعدَّلة بعد التوجيه البشري هي:
  $$\mathbf{z}^* = \mathbf{z} + \mathbf{r} = (2.0 + 1.0,\; 1.0 + 3.0,\; 0.0 + 0.0) = (3.0,\; 4.0,\; 0.0)$$
- الأسيات الجديدة هي $(e^3, e^4, e^0) \approx (20.0855,\; 54.5982,\; 1.0000)$، ومجموعها $75.6837$:
  $$\pi^*(\cdot \mid x) \approx \left(\frac{20.0855}{75.6837},\; \frac{54.5982}{75.6837},\; \frac{1.0000}{75.6837}\right) \approx (0.2654,\; 0.7214,\; 0.0132)$$
  نلاحظ أن التوجيه البشري نجح في نقل الرمز المفضل بشرياً $\texttt{THEN}$ من احتمال $24.47\%$ إلى الصدارة باحتمال $72.14\%$.
- تباعد كولباك-ليبلر المدفوع كضريبة لهذا التغيير:
  $$D_{\text{KL}}(\pi^* \parallel \pi_{\text{ref}}) = 0.2654\ln\left(\frac{0.2654}{0.6652}\right) + 0.7214\ln\left(\frac{0.7214}{0.2447}\right) + 0.0132\ln\left(\frac{0.0132}{0.0900}\right)$$
  $$= 0.2654(-0.9188) + 0.7214(1.0812) + 0.0132(-1.9196) \approx -0.2439 + 0.7800 - 0.0253 = 0.5108 \text{ Nats}$$

---

### المسألة التكاملية الثالثة (Capstone Problem 3): من الانحدار والتنظيم ($L_2$) إلى نماذج الانتشار التوليدية (Diffusion Models)
**(تربط الفصول: 18، 21، 25، 27)**

1. **(تنظيم Ridge وتفسير بايزي - الفصول 18، 21، 25):** في مسألة انحدار خطي أحادي البعد بدون قاطع $y_i = \beta x_i + \epsilon_i$ حيث $\epsilon_i \stackrel{\text{i.i.d}}{\sim} \mathcal{N}(0, \sigma^2)$، نفترض توزيعاً قبلياً غاوسياً للمعلمة $\beta \sim \mathcal{N}(0, \tau^2)$. أثبت أن مقدر الاحتمال البعدي الأعظم $\hat{\beta}_{\text{MAP}}$ يتطابق مع مقدر انحدار ريدج (Ridge Regression) مع معامل تنظيم $\lambda = \frac{\sigma^2}{\tau^2}$، واحسب مقدار التحيز (Bias) والتباين (Variance) للمقدر $\hat{\beta}_{\text{Ridge}}$ بدلالة المعلمة الحقيقية $\beta^*$.
2. **(نماذج الانتشار التوليدية وصيغة تويدي - الفصل 27):** في نموذج انتشار احتمالي لإزالة الضجيج (DDPM)، يُولَّد المتغير المشوَّه عند الخطوة $t$ وفق الهامش المغلق:
   $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
   إذا كانت الشبكة العصبية تتنبأ بالضجيج $\hat{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$، فاشتق صيغة التقدير المباشر للصورة النظيفة $\hat{\mathbf{x}}_0(\mathbf{x}_t, t)$، ثم عوضها في معادلة المتوسط البعدي العكسي:
   $$\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t}\mathbf{x}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\mathbf{x}_t$$
   لتثبت الصيغة الشهيرة لمتوسط التوليد العكسي في خوارزمية هـو وزملائه (Ho et al., 2020):
   $$\boldsymbol{\mu}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right)$$

#### الحل التفصيلي الكامل للمسألة التكاملية الثالثة:

**1. إثبات تكافؤ MAP مع Ridge وحساب التحيز والتباين:**
- سالب لوغاريتم الكثافة البعدية (مع إهمال الثوابت التي لا تعتمد على $\beta$):
  $$-\ln p(\beta \mid \mathbf{y}) \propto \frac{1}{2\sigma^2}\sum_{i=1}^n (y_i - \beta x_i)^2 + \frac{1}{2\tau^2}\beta^2 \propto \sum_{i=1}^n (y_i - \beta x_i)^2 + \underbrace{\frac{\sigma^2}{\tau^2}}_{\lambda}\beta^2$$
- بالاشتقاق بالنسبة لـ $\beta$ والمساواة بالصفر:
  $$-2\sum_{i=1}^n x_i(y_i - \beta x_i) + 2\lambda\beta = 0 \implies \left(\sum_{i=1}^n x_i^2 + \lambda\right)\beta = \sum_{i=1}^n x_i y_i$$
  $$\implies \hat{\beta}_{\text{Ridge}} = \frac{\sum_{i=1}^n x_i y_i}{S_{xx} + \lambda} = \left(\frac{S_{xx}}{S_{xx} + \lambda}\right)\hat{\beta}_{\text{OLS}}, \qquad \text{حيث } S_{xx} = \sum_{i=1}^n x_i^2$$
- بما أن $\mathbb{E}[\hat{\beta}_{\text{OLS}}] = \beta^*$ و $\text{Var}(\hat{\beta}_{\text{OLS}}) = \frac{\sigma^2}{S_{xx}}$، فإن:
  $$\text{Bias}(\hat{\beta}_{\text{Ridge}}) = \mathbb{E}[\hat{\beta}_{\text{Ridge}}] - \beta^* = \left(\frac{S_{xx}}{S_{xx} + \lambda} - 1\right)\beta^* = -\frac{\lambda}{S_{xx} + \lambda}\beta^*$$
  $$\text{Var}(\hat{\beta}_{\text{Ridge}}) = \left(\frac{S_{xx}}{S_{xx} + \lambda}\right)^2 \frac{\sigma^2}{S_{xx}} = \frac{\sigma^2 S_{xx}}{(S_{xx} + \lambda)^2}$$
  (وهذا يبرهن جبرياً كيف نقبل تحيزاً صغيراً مقابل تقليص التباين بمربع عامل الانكماش!).

**2. البرهان الجبري لمعادلة التوليد العكسي في نماذج الانتشار (DDPM):**
- من معادلة الانتشار الأمامي $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$، نحل من أجل $\mathbf{x}_0$ باستبدال $\boldsymbol{\epsilon}$ بتنبؤ الشبكة $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$:
  $$\hat{\mathbf{x}}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}\left(\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right)$$
- نعوض $\hat{\mathbf{x}}_0$ في معادلة المتوسط العكسي $\tilde{\boldsymbol{\mu}}_t$:
  $$\boldsymbol{\mu}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t}\left[\frac{1}{\sqrt{\bar{\alpha}_t}}\left(\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_{\boldsymbol{\theta}}\right)\right] + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\mathbf{x}_t$$
- بما أن $\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$، فإن $\frac{\sqrt{\bar{\alpha}_{t-1}}}{\sqrt{\bar{\alpha}_t}} = \frac{1}{\sqrt{\alpha_t}}$. نجمع الحدود المضروبة في $\mathbf{x}_t$:
  $$\text{معامل } \mathbf{x}_t = \frac{\frac{\beta_t}{\sqrt{\alpha_t}} + \sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} = \frac{\beta_t + \alpha_t(1 - \bar{\alpha}_{t-1})}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)}$$
- وبما أن $\beta_t = 1 - \alpha_t$، فإن البسط يُبسط كالتالي:
  $$\beta_t + \alpha_t - \alpha_t\bar{\alpha}_{t-1} = (1 - \alpha_t) + \alpha_t - \bar{\alpha}_t = 1 - \bar{\alpha}_t$$
- بالتالي يصبح معامل $\mathbf{x}_t$ مساوياً تماماً لـ $\frac{1 - \bar{\alpha}_t}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)} = \frac{1}{\sqrt{\alpha_t}}$!
- أما الحد المضروب في $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ فهو:
  $$-\frac{\beta_t}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)}\sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = -\frac{1}{\sqrt{\alpha_t}}\frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$$
- بأخذ $\frac{1}{\sqrt{\alpha_t}}$ عاملاً مشتركاً نحصل على المعادلة المطلوبة بالضبط:
  $$\boldsymbol{\mu}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) \quad \blacksquare$$

---
