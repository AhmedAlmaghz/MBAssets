# الملحق (ح): الامتحان التأهيلي الشامل

*(Master Qualifying Exam)*

صُمِّم هذا الامتحان الشامل لقياس الفهم العميق والقدرة على الربط الرياضي والتحليلي عبر كافة أبواب الموسوعة. يتكون الامتحان من **القسم الأول (أسئلة المفاهيم الدقيقة وكشف المغالطات الإحصائية)** و **القسم الثاني (مسائل البرهان والتصميم الرياضي المتقدم)**، متبوعاً بالحلول النموذجية الكاملة.

---

### القسم الأول: أسئلة المفاهيم الدقيقة وكشف المغالطات الإحصائية (Conceptual Traps & Deep Intuition)

**السؤال الأول (تفسير فترات الثقة مقابل فترات الموثوقية البايزية - الفصول 11، 21):**
حصل باحث على فترة ثقة تكرارية بنسبة $95\%$ لمتوسط ضغط الدم في مجتمع معين فكانت $[118,\; 126]\text{ mmHg}$. فكتب في تقريره الطبي: *«إن احتمال أن يقع المتوسط الحقيقي للمجتمع $\mu$ بين $118$ و $126$ يساوي $0.95$»*.
1. اشرح بدقة رياضية لماذا تُعد هذه العبارة خاطئة في الإطار التكراري الكلاسيكي (Frequentist Framework).
2. كيف يُعاد صياغة التفسير الصحيح تكرارياً؟ ومتى تصبح عبارة الباحث صحيحة حرفياً في الإطار البايزي (تحت أي فرض قبلي تحديداً)؟

**السؤال الثاني (الارتباط المستقل، والتوزيع الطبيعي المشترك - الفصل 8):**
ليكن $X \sim \mathcal{N}(0, 1)$، ولنعرف المتغير العشوائي $Y = S \cdot X$، حيث $S$ متغير عشوائي مستقل عن $X$ يأخذ القيمتين $+1$ و $-1$ باحتمال متساوٍ قدره $\frac{1}{2}$ لكل منهما.
1. أثبت أن التوزيع الهامشي للمتغير $Y$ هو أيضاً توزيع طبيعي قياسي $Y \sim \mathcal{N}(0, 1)$.
2. أثبت أن معامل الارتباط الخطي لبيرسون بين $X$ و $Y$ يساوي صفراً ($\rho_{XY} = 0$).
3. هل $X$ و $Y$ مستقلان إحصائياً؟ ولماذا لا يناقض هذا المثال القاعدة الشهيرة القائلة إن «عدم الارتباط يكافئ الاستقلالية في التوزيع الطبيعي»؟

**السؤال الثالث (فخ الانتباه الذاتي وحرارة التوليد في النماذج اللغوية - الفصل 28):**
في نموذج لغوي كبير (LLM) يبلغ بُعد مفتاح الانتباه فيه $d_k = 4096$:
1. ماذا يحدث لدالة Softmax ولمتجهات التدرج (Gradients) أثناء التدريب الخلفي (Backpropagation) لو نسي المهندس القسمة على $\sqrt{d_k} = 64$؟ برهن ذلك حسابياً.
2. أثناء مرحلة الاستنتاج (Inference)، ما الفرق الرياضي الدقيق بين ضبط درجة الحرارة $T \to 0^+$ وبين استخدام استراتيجية البحث الجشع (Greedy Decoding) في حالة عدم وجود تعادل (Ties) في أعلى لوجيت، وفي حالة وجود رمزين متعادلين في القمة $z_1 = z_2 > z_j$؟

---

### القسم الثاني: مسائل البرهان والتصميم الرياضي المتقدم (Advanced Mathematical Proofs & Design)

**السؤال الرابع (الكفاية، راو-بلاكويل، وكرامر-راو في توزيع بواسون - الفصل 10):**
لتكن $X_1, X_2, \dots, X_n \stackrel{\text{i.i.d}}{\sim} \text{Poisson}(\lambda)$. نريد تقدير احتمالية عدم وقوع أي حدث في وحدة زمنية واحدة، أي المعلمة المشتقة $\theta = g(\lambda) = P(X_1 = 0) = e^{-\lambda}$.
1. أثبت أن الإحصائية $T = \sum_{i=1}^n X_i$ إحصائية كافية (Sufficient Statistic) للمعلمة $\lambda$.
2. عرِّف المقدر البدائي غير المتحيز $W = \mathbb{I}(X_1 = 0)$ (الذي يساوي $1$ إذا كان $X_1 = 0$ ويساوي $0$ خلاف ذلك). طبِّق **مبرهنة راو-بلاكويل (Rao-Blackwell Theorem)** بحساب التوقع الشرطي $\hat{\theta}_{\text{RB}} = \mathbb{E}[W \mid T = t]$ لتشتق المقدر غير المتحيز ذي التباين الأصغر بانتظام (UMVUE).
3. احسب تباين المقدر $\hat{\theta}_{\text{RB}}$، وقارنه بالحد الأدنى لمتراجحة كرامر-راو (CRLB) لتقدير $\theta = e^{-\lambda}$ عندما $n \to \infty$.

**السؤال الخامس (مصفوفة قبعة الإسقاط $\mathbf{H}$ والرافعة المالية وتأثير القيم الشاذة في OLS - الفصل 18):**
في نموذج الانحدار الخطي المتعدد $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ حيث $\boldsymbol{\epsilon} \sim \mathcal{N}_n(\mathbf{0}, \sigma^2\mathbf{I}_n)$ ومصفوفة التصميم $\mathbf{X} \in \mathbb{R}^{n \times p}$ كاملة الرتبة:
1. أثبت أن متجه القيم المتوقعة $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ ومتجه البواقي $\mathbf{e} = (\mathbf{I}_n - \mathbf{H})\mathbf{y}$ متعامدان هندسياً ومستقلان إحصائياً، حيث $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$.
2. أثبت أن مصفوفة التباين والتغاير للبواقي هي $\text{Cov}(\mathbf{e}) = \sigma^2(\mathbf{I}_n - \mathbf{H})$، واستنتج أن تباين الباقي رقم $i$ هو $\text{Var}(e_i) = \sigma^2(1 - h_{ii})$ حيث $h_{ii}$ هي الرافعة (Leverage) للمشاهدة $i$.
3. برهن باستخدام خاصية الجمود ($\mathbf{H}^2 = \mathbf{H}$) أن الرافعة $h_{ii}$ محصورة دائماً في الفترة $\frac{1}{n} \le h_{ii} \le 1$ (بافتراض وجود عمود القاطع $\mathbf{1}_n$ في $\mathbf{X}$)، واشرح لماذا تؤدي القيمة $h_{ii} \to 1$ إلى $\text{Var}(e_i) \to 0$ (أي إجبار خط الانحدار على المرور بالمشاهدة $i$ مهما كانت شاذة!).

**السؤال السادس (التحسين التبايني لخليط التوزيعات ومبرهنة التقارب في الاستدلال التبايني - الفصول 26، 27):**
نفترض متغيراً كامناً ثنائياً $Z \in \{0, 1\}$ بتوزيع قبلي $P(Z=1) = \pi$ و $P(Z=0) = 1-\pi$، وتوزيعاً شرطياً للمشاهدات $X \mid (Z=k) \sim f_k(x)$ لـ $k \in \{0, 1\}$.
1. اكتب دالة الحد الأدنى للأدلة $\text{ELBO}(q; x)$ بدلالة توزيع تقريبي $q(Z=1) = \gamma \in [0, 1]$ و $q(Z=0) = 1-\gamma$.
2. عبر اشتقاق $\text{ELBO}(\gamma; x)$ بالنسبة لـ $\gamma$ ومساواته بالصفر مباشرةً، أثبت أن القيمة المثلى $\gamma^*$ التي تعظم $\text{ELBO}$ تتطابق حرفياً مع معادلة بايز للمسؤولية البعدية $P(Z=1 \mid X=x)$، وأن قيمة $\text{ELBO}(\gamma^*; x)$ عندها تساوي بالضبط لوغاريتم الهامش $\ln p(x)$.

---

### الحلول النموذجية المفصلة للامتحان التأهيلي الشامل

#### حل السؤال الأول:
1. **سبب الخطأ في الإطار التكراري:** في الإحصاء التكراري، المعلمة $\mu$ هي ثابت فيزيائي مجهول وليست متغيراً عشوائياً؛ وبعد سحب العينة وحساب الرقمين $118$ و $126$، لم يعد هناك أي عنصر عشوائي في المتراجحة $118 \le \mu \le 126$. لذا فإن $\mu$ إما أنها تقع فعلياً داخل هذه الفترة (باحتمال $1$) أو لا تقع داخلها (باحتمال $0$).
2. **التفسير التكراري الصحيح مقابل التفسير البايزي:**
   - **تكرارياً:** الاحتمال $0.95$ يصف **الإجراء العشوائي** قبل سحب العينة $\left[\bar{X} - t_{\alpha/2}\frac{S}{\sqrt{n}},\; \bar{X} + t_{\alpha/2}\frac{S}{\sqrt{n}}\right]$؛ أي أننا لو كررنا سحب عينات عشوائية مستقلة بنفس الحجم مرات لا نهائية وبنينا فترة ثقة لكل عينة، فإن $95\%$ من تلك الفترات العشوائية ستغطي القيمة الثابتة الحقيقية $\mu$.
   - **بايزياً:** تصبح عبارة الباحث صحيحة حرفياً بوصفها **فترة موثوقية بايزية (Credible Interval)** $P(118 \le \mu \le 126 \mid \mathbf{x}) = 0.95$ إذا اعتبرنا $\mu$ متغيراً عشوائياً وافترضنا التوزيع القبلي غير المعلوماتي لجيفريز $p(\mu, \sigma^2) \propto \frac{1}{\sigma^2}$، حيث يتطابق التوزيع البعدي الهامشي لـ $\frac{\mu - \bar{x}}{s/\sqrt{n}} \mid \mathbf{x}$ رياضياً مع توزيع ستودنت $t_{n-1}$.

---

#### حل السؤال الثاني:
1. **إثبات أن $Y \sim \mathcal{N}(0, 1)$:**
   بقانون الاحتمال الكلي لدالة التوزيع التراكمي لـ $Y$:
   $$F_Y(y) = P(SX \le y \mid S = 1)P(S=1) + P(SX \le y \mid S = -1)P(S=-1) = \frac{1}{2}P(X \le y) + \frac{1}{2}P(-X \le y)$$
   وبما أن $X \sim \mathcal{N}(0, 1)$ متماثل حول الصفر، فإن $-X \sim \mathcal{N}(0, 1)$، وبالتالي $P(-X \le y) = \Phi(y)$:
   $$F_Y(y) = \frac{1}{2}\Phi(y) + \frac{1}{2}\Phi(y) = \Phi(y) \implies Y \sim \mathcal{N}(0, 1)$$
2. **إثبات أن $\rho_{XY} = 0$:**
   بما أن $\mathbb{E}[X] = \mathbb{E}[Y] = 0$، وبما أن $S$ مستقل عن $X$ وتوقعه $\mathbb{E}[S] = \frac{1}{2}(1) + \frac{1}{2}(-1) = 0$:
   $$\text{Cov}(X, Y) = \mathbb{E}[XY] = \mathbb{E}[S X^2] = \mathbb{E}[S]\cdot\mathbb{E}[X^2] = 0 \times 1 = 0 \implies \rho_{XY} = 0$$
3. **الاستقلالية وحل المفارقة:**
   - المتغيران $X$ و $Y$ **غير مستقلين قطعاً** لأن $|Y| = |X|$ دائماً! فمثلاً $P(|Y| \le 1 \mid |X| > 2) = 0 \neq P(|Y| \le 1)$.
   - لا يناقض هذا المثال النظرية لأن النظرية تشترط أن يكون المتجه $(X, Y)$ ذا **توزيع طبيعي ثنائي المتغير مشتركاً (Jointly Bivariate Normal)**. هنا كل من $X$ و $Y$ طبيعي هامشياً، لكن توزيعهما المشترك يتركز على المستقيمين المتقاطعين $y = x$ و $y = -x$ في المستوى، لذا فإن $X + Y$ يساوي $0$ باحتمال $0.5$، وهو ليس متغيراً طبيعياً، مما يثبت أن $(X, Y)$ ليس طبيعياً مشتركاً.

---

#### حل السؤال الثالث:
1. **أثر غياب القسمة على $\sqrt{d_k} = 64$:**
   من المبرهنة 28.1، إذا كانت مركبات $\mathbf{q}$ و $\mathbf{k}$ ذات متوسط $0$ وتباين $1$، فإن الضرب النقطي الخام $s = \mathbf{q}^T\mathbf{k}$ له تباين $\text{Var}(s) = d_k = 4096$ وانحراف معياري $\sigma_s = 64$. هذا يعني أن الفروق بين درجات التشابه الخام ستكون من رتبة $\pm 64$ أو $\pm 128$. عند إدخال هذه القيم الضخمة في دالة $\text{Softmax}(\mathbf{s})$، فإن $\exp(64) \approx 6.2 \times 10^{27}$ يبتلع باقي الحدود تماماً، فتؤول احتمالات الانتباه إلى متجه متطرف (One-Hot): $a_{i^*} \approx 1$ و $a_j \approx 0$ لكل $j \neq i^*$.
   وبما أن مصفوفة جاكوبي لدالة Softmax هي $\mathbf{J} = \text{diag}(\mathbf{a}) - \mathbf{a}\mathbf{a}^T$، فعندما يصبح $\mathbf{a} \approx \mathbf{e}_{i^*}$ فإن $\mathbf{J} \approx \mathbf{e}_{i^*}\mathbf{e}_{i^*}^T - \mathbf{e}_{i^*}\mathbf{e}_{i^*}^T = \mathbf{0}$، مما يؤدي إلى **تلاشي التدرجات تماماً (Vanishing Gradients)** وتوقف أوزان الشبكة عن التعلم.
2. **الفرق الدقيق عند $T \to 0^+$:**
   - في حالة وجود فائز وحيد $z_{i^*} > z_j$ لكل $j \neq i^*$، فإن $\lim_{T\to 0^+} P_T(v_{i^*}) = 1$، وتتطابق المعاينة العشوائية عند $T \to 0^+$ مع البحث الجشع الحتمي.
   - أما في حالة تعادل $m$ رموز في القمة ($z_1 = z_2 = \dots = z_m = z_{\max}$)، فإن نهاية توزيع جيبس-بولتزمان عند $T \to 0^+$ تتوزع بالتساوي الاحتمالي $\frac{1}{m}$ بين الرموز المتعادلة (معاينة منتظمة عشوائية بين الفائزين)، بينما يختار البحث الجشع البرمجي ($\text{argmax}$) دائماً الرمز ذا الفهرس الأول حتمياً.

---

#### حل السؤال الرابع:
1. **إثبات كفاية $T = \sum_{i=1}^n X_i$:**
   دالة الكتلة الاحتمالية المشتركة للعينة هي:
   $$P(\mathbf{X} = \mathbf{x} \mid \lambda) = \prod_{i=1}^n \frac{e^{-\lambda}\lambda^{x_i}}{x_i!} = \underbrace{\left(e^{-n\lambda}\lambda^{\sum_{i=1}^n x_i}\right)}_{g(t;\, \lambda)} \cdot \underbrace{\left(\frac{1}{\prod_{i=1}^n x_i!}\right)}_{h(\mathbf{x})}$$
   بموجب مبرهنة التعميل لفيشر-نيمان (Fisher-Neyman Factorization Theorem)، فإن $T = \sum_{i=1}^n X_i$ إحصائية كافية وكاملة للمعلمة $\lambda$.
2. **تطبيق مبرهنة راو-بلاكويل:**
   - المقدر البدائي $W = \mathbb{I}(X_1 = 0)$ غير متحيز لأن $\mathbb{E}[W] = P(X_1 = 0) = e^{-\lambda} = \theta$.
   - بما أن مجموع متغيرات بواسون المستقلة يتبع توزيع بواسون، فإن $T = \sum_{i=1}^n X_i \sim \text{Poisson}(n\lambda)$، و $T - X_1 = \sum_{i=2}^n X_i \sim \text{Poisson}((n-1)\lambda)$ مستقل عن $X_1$.
   - نحسب التوقع الشرطي $\hat{\theta}_{\text{RB}} = \mathbb{E}[W \mid T = t] = P(X_1 = 0 \mid T = t)$:
     $$P(X_1 = 0 \mid T = t) = \frac{P(X_1 = 0 \text{ و } \sum_{i=2}^n X_i = t)}{P(T = t)} = \frac{P(X_1 = 0) P\left(\sum_{i=2}^n X_i = t\right)}{P(T = t)}$$
     $$= \frac{\left(e^{-\lambda}\right) \left(\frac{e^{-(n-1)\lambda} [(n-1)\lambda]^t}{t!}\right)}{\frac{e^{-n\lambda}(n\lambda)^t}{t!}} = \frac{[(n-1)\lambda]^t}{(n\lambda)^t} = \left(1 - \frac{1}{n}\right)^t$$
   - إذن المقدر المحسَّن (UMVUE) هو:
     $$\hat{\theta}_{\text{RB}} = \left(1 - \frac{1}{n}\right)^T = \left(1 - \frac{1}{n}\right)^{\sum_{i=1}^n X_i}$$
     (لاحظ المفاجأة الرياضية: عندما يكون $n$ صغيراً وتكون قيمة $T$ كبيرة، لا ينهار هذا المقدر إلى الصفر كما يفعل $W$، وعندما $n \to \infty$، وبما أن $T = n\bar{X}$، فإن $\left(1 - \frac{1}{n}\right)^{n\bar{X}} \to e^{-\bar{X}} = \hat{\theta}_{\text{MLE}}$!).
3. **حساب تباين $\hat{\theta}_{\text{RB}}$ ومقارنته بحد كرامر-راو:**
   - لحساب $\mathbb{E}[\hat{\theta}_{\text{RB}}^2]$، نستخدم الدالة المولدة للاحتمالات لتوزيع بواسون $\mathbb{E}[s^T] = \exp\left(n\lambda(s - 1)\right)$ عند $s = \left(1 - \frac{1}{n}\right)^2 = 1 - \frac{2}{n} + \frac{1}{n^2}$:
     $$\mathbb{E}\left[\hat{\theta}_{\text{RB}}^2\right] = \exp\left(n\lambda\left(-\frac{2}{n} + \frac{1}{n^2}\right)\right) = e^{-2\lambda} e^{\frac{\lambda}{n}}$$
   - وبالتالي فإن التباين الدقيق لـ $\hat{\theta}_{\text{RB}}$ هو:
     $$\text{Var}\left(\hat{\theta}_{\text{RB}}\right) = \mathbb{E}\left[\hat{\theta}_{\text{RB}}^2\right] - \left(\mathbb{E}[\hat{\theta}_{\text{RB}}]\right)^2 = e^{-2\lambda}\left(e^{\frac{\lambda}{n}} - 1\right)$$
   - أما الحد الأدنى لكرامر-راو: بما أن معلومات فيشر لتوزيع بواسون هي $I_n(\lambda) = \frac{n}{\lambda}$، ومشتقة $g(\lambda) = e^{-\lambda}$ هي $g'(\lambda) = -e^{-\lambda}$:
     $$\text{CRLB} = \frac{[g'(\lambda)]^2}{I_n(\lambda)} = \frac{e^{-2\lambda}}{n / \lambda} = \frac{\lambda e^{-2\lambda}}{n}$$
   - بنشر $e^{\lambda/n} - 1 = \frac{\lambda}{n} + \frac{\lambda^2}{2n^2} + \dots$، نجد أن:
     $$\text{Var}\left(\hat{\theta}_{\text{RB}}\right) = e^{-2\lambda}\left(\frac{\lambda}{n} + \mathcal{O}\left(\frac{1}{n^2}\right)\right) \xrightarrow{n \to \infty} \frac{\lambda e^{-2\lambda}}{n} = \text{CRLB} \quad \blacksquare$$

---

#### حل السؤال الخامس:
1. **التعامد الهندسي والاستقلالية الإحصائية بين $\hat{\mathbf{y}}$ و $\mathbf{e}$:**
   - مصفوفة الإسقاط $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$ متماثلة ($\mathbf{H}^T = \mathbf{H}$) وجامدة ($\mathbf{H}^2 = \mathbf{H}$).
   - الضرب النقطي الهندسي: $\hat{\mathbf{y}}^T\mathbf{e} = (\mathbf{H}\mathbf{y})^T(\mathbf{I}_n - \mathbf{H})\mathbf{y} = \mathbf{y}^T(\mathbf{H} - \mathbf{H}^2)\mathbf{y} = \mathbf{y}^T\mathbf{0}\mathbf{y} = 0$.
   - التغاير الإحصائي: بما أن $\hat{\mathbf{y}}$ و $\mathbf{e}$ تحويلان خطيان للمتجه الطبيعي $\mathbf{y} \sim \mathcal{N}_n(\mathbf{X}\boldsymbol{\beta}, \sigma^2\mathbf{I}_n)$:
     $$\text{Cov}(\hat{\mathbf{y}}, \mathbf{e}) = \mathbf{H}\,\text{Cov}(\mathbf{y})\,(\mathbf{I}_n - \mathbf{H})^T = \sigma^2\mathbf{H}(\mathbf{I}_n - \mathbf{H}) = \mathbf{0}$$
     وفي التوزيع الطبيعي متعدد المتغيرات، انعدام مصفوفة التغاير يستلزم الاستقلالية الإحصائية التامة $\hat{\mathbf{y}} \perp \mathbf{e}$.
2. **مصفوفة تباين البواقي:**
   $$\text{Cov}(\mathbf{e}) = (\mathbf{I}_n - \mathbf{H})\sigma^2\mathbf{I}_n(\mathbf{I}_n - \mathbf{H})^T = \sigma^2(\mathbf{I}_n - \mathbf{H})^2 = \sigma^2(\mathbf{I}_n - \mathbf{H})$$
   العنصر القطري رقم $(i, i)$ يعطي مباشرةً: $\text{Var}(e_i) = \sigma^2(1 - h_{ii})$.
3. **برهان حدود الرافعة $\frac{1}{n} \le h_{ii} \le 1$ وتأثير $h_{ii} \to 1$:**
   - من $\mathbf{H}^2 = \mathbf{H}$ و $\mathbf{H}^T = \mathbf{H}$، العنصر القطري $(i, i)$ لمصفوفة $\mathbf{H}^2$ هو:
     $$h_{ii} = \sum_{j=1}^n h_{ij}h_{ji} = \sum_{j=1}^n h_{ij}^2 = h_{ii}^2 + \sum_{j \neq i} h_{ij}^2$$
   - بما أن $\sum_{j \neq i} h_{ij}^2 \ge 0$، فإن $h_{ii} \ge h_{ii}^2 \implies h_{ii}(1 - h_{ii}) \ge 0 \implies 0 \le h_{ii} \le 1$.
   - وبوجود عمود القاطع $\mathbf{1}_n$ في $\mathbf{X}$، يمكن كتابة $\mathbf{H} = \frac{1}{n}\mathbf{1}_n\mathbf{1}_n^T + \tilde{\mathbf{X}}(\tilde{\mathbf{X}}^T\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^T$ حيث $\tilde{\mathbf{X}}$ مصفوفة الميزات الممركزة، وبما أن الحد الثاني موجب شبه محدد فإن قطره غير سالب، أي $h_{ii} \ge \frac{1}{n}$.
   - عندما $h_{ii} \to 1$، فإن $\text{Var}(e_i) = \sigma^2(1 - h_{ii}) \to 0$، وبما أن $\mathbb{E}[e_i] = 0$، فإن الباقي $e_i = y_i - \hat{y}_i \to 0$ بالاحتمال، أي أن المشاهدة ذات الرافعة المتطرفة تجذب سطح الانحدار نحوها قسرياً بحيث يصبح $\hat{y}_i \approx y_i$!

---

#### حل السؤال السادس:
1. **كتابة دالة $\text{ELBO}(\gamma; x)$:**
   من تعريف $\text{ELBO}(q; x) = \sum_{k \in \{0,1\}} q(Z=k) \ln\frac{p(x, Z=k)}{q(Z=k)}$:
   $$\text{ELBO}(\gamma; x) = \gamma \ln\left(\frac{\pi f_1(x)}{\gamma}\right) + (1-\gamma)\ln\left(\frac{(1-\pi)f_0(x)}{1-\gamma}\right)$$
   $$= \gamma\ln\left(\pi f_1(x)\right) - \gamma\ln\gamma + (1-\gamma)\ln\left((1-\pi)f_0(x)\right) - (1-\gamma)\ln(1-\gamma)$$
2. **الاشتقاق المباشر وإثبات التطابق مع مبرهنة بايز:**
   - نشتق بالنسبة لـ $\gamma$ (مع تذكر أن $\frac{d}{d\gamma}[\gamma\ln\gamma] = \ln\gamma + 1$ و $\frac{d}{d\gamma}[(1-\gamma)\ln(1-\gamma)] = -\ln(1-\gamma) - 1$):
     $$\frac{\partial\,\text{ELBO}}{\partial \gamma} = \ln\left(\pi f_1(x)\right) - (\ln\gamma + 1) - \ln\left((1-\pi)f_0(x)\right) + (\ln(1-\gamma) + 1) = 0$$
   - تختزل $+1$ مع $-1$، فنحصل على:
     $$\ln\left(\frac{1-\gamma}{\gamma}\right) = \ln\left(\frac{(1-\pi)f_0(x)}{\pi f_1(x)}\right) \implies \frac{1}{\gamma^*} - 1 = \frac{(1-\pi)f_0(x)}{\pi f_1(x)}$$
     $$\implies \gamma^* = \frac{\pi f_1(x)}{\pi f_1(x) + (1-\pi)f_0(x)} = P(Z = 1 \mid X = x)$$
   - بالتعويض بـ $\gamma^* = \frac{\pi f_1(x)}{p(x)}$ و $1-\gamma^* = \frac{(1-\pi)f_0(x)}{p(x)}$ حيث $p(x) = \pi f_1(x) + (1-\pi)f_0(x)$ في معادلة $\text{ELBO}$:
     $$\text{ELBO}(\gamma^*; x) = \gamma^*\ln p(x) + (1-\gamma^*)\ln p(x) = (\gamma^* + 1 - \gamma^*)\ln p(x) = \ln p(x) \quad \blacksquare$$

---

## الملحق (ط) [Appendix I]: المشروع البرمجي التكاملي الشامل بلغة بايثون
## (The Master End-to-End Statistical & Probabilistic AI Pipeline)

يجمع هذا الكود البرمجي المرجعي — المكتوب بالكامل من الصفر باستخدام مكتبتي `NumPy` و `SciPy` — الركائز التطبيقية الكبرى للموسوعة في منظومة تشخيصية وتوليدية واحدة:
1. **محرك الاستدلال التكراري والبايزي (Frequentist MLE & Exact Confidence Intervals vs. Conjugate Bayesian Updating).**
2. **محرك الانحدار والتنظيم ($L_2$ Ridge Regression & Bias-Variance Diagnostics).**
3. **محرك النماذج التوليدية للمتغيرات الكامنة (GMM via EM Algorithm with Monotonic ELBO Tracking).**
4. **محرك النماذج اللغوية الكبيرة والتوجيه البشري (Causal Self-Attention, Temperature Softmax, RLHF Optimal Policy & KL-Divergence).**

```python
import numpy as np
from scipy import stats
from scipy.special import logsumexp

np.random.seed(2025)

print("=" * 82)
print("  سِيمفونية الصدفة واليقين: المختبر البرمجي التكاملي الشامل (Appendices Master Lab)")
print("=" * 82)

# ==============================================================================
# المرحلة 1: الاستدلال التكراري مقابل الاستدلال البايزي ونظرية المعلومات (Capstone 1)
# ==============================================================================
print("\n[المرحلة 1] الاستدلال التكراري (MLE/CRLB) والبايزي (Conjugate/MAP) ونظرية المعلومات:")
n_samples = 10
sum_x = 50.0  # مجموع أعمار 10 معالجات (بآلاف الساعات)
x_bar = sum_x / n_samples

# 1. التقدير التكراري وفترة الثقة الدقيقة عبر توزيع كاي-تربيع
lambda_mle = 1.0 / x_bar
alpha = 0.05
df_chi2 = 2 * n_samples
ci_low = stats.chi2.ppf(alpha / 2, df=df_chi2) / (2 * sum_x)
ci_high = stats.chi2.ppf(1 - alpha / 2, df=df_chi2) / (2 * sum_x)

# 2. التحديث البايزي المرافق Gamma(alpha_0=2, beta_0=10)
alpha_0, beta_0 = 2.0, 10.0
alpha_post = alpha_0 + n_samples
beta_post = beta_0 + sum_x
lambda_bayes_mean = alpha_post / beta_post
lambda_map = (alpha_post - 1.0) / beta_post
cred_low = stats.gamma.ppf(alpha / 2, a=alpha_post, scale=1.0 / beta_post)
cred_high = stats.gamma.ppf(1 - alpha / 2, a=alpha_post, scale=1.0 / beta_post)

# 3. تباعد كولباك-ليبلر بين التوزيع المقدر بـ MLE والتوزيع المقدر بـ MAP
kl_exp = np.log(lambda_mle / lambda_map) + (lambda_map / lambda_mle) - 1.0

print(f"  • مقدر الإمكان الأعظم (MLE):       lambda_MLE   = {lambda_mle:.4f}")
print(f"  • فترة الثقة التكرارية الدقيقة 95%: CI_exact    = [{ci_low:.4f}, {ci_high:.4f}]")
print(f"  • التوقع البعدي البايزي (Bayes):    lambda_Bayes = {lambda_bayes_mean:.4f}")
print(f"  • مقدر الاحتمال البعدي الأعظم:     lambda_MAP   = {lambda_map:.4f}")
print(f"  • فترة الموثوقية البايزية 95%:      Cred_Int     = [{cred_low:.4f}, {cred_high:.4f}]")
print(f"  • تباعد كولباك-ليبلر D_KL(MLE||MAP):             = {kl_exp:.6f} Nats")

# ==============================================================================
# المرحلة 2: سلاسل ماركوف، النماذج اللغوية (LLMs)، والتوجيه البشري RLHF (Capstone 2)
# ==============================================================================
print("\n[المرحلة 2] سلاسل ماركوف، الانتباه الذاتي، حرارة Softmax، وسياسة RLHF المثلى:")
P_markov = np.array([
    [0.0, 0.8, 0.2],
    [0.3, 0.2, 0.5],
    [0.6, 0.4, 0.0]
])

# إيجاد التوزيع المستقر عبر المتجه الذاتي الأيسر الموافق للقيمة الذاتية 1
eigvals, eigvecs = np.linalg.eig(P_markov.T)
idx_unit = np.argmin(np.abs(eigvals - 1.0))
pi_stationary = np.real(eigvecs[:, idx_unit])
pi_stationary /= np.sum(pi_stationary)

# حساب معدل الإنتروبي لسلسلة ماركوف بالـ Bits
row_entropies = np.zeros(3)
for i in range(3):
    valid = P_markov[i] > 0
    row_entropies[i] = -np.sum(P_markov[i, valid] * np.log2(P_markov[i, valid]))
entropy_rate = np.sum(pi_stationary * row_entropies)

# حساب سياسة LLM المرجعية وسياسة RLHF المثلى
logits_ref = np.array([2.0, 1.0, 0.0])
rewards = np.array([1.0, 3.0, 0.0])
beta_kl = 1.0

def softmax_temp(z, T=1.0):
    scaled = z / T
    return np.exp(scaled - logsumexp(scaled))

pi_ref = softmax_temp(logits_ref, T=1.0)
pi_cold = softmax_temp(logits_ref, T=0.5)
pi_rlhf = softmax_temp(logits_ref + (rewards / beta_kl), T=1.0)
kl_rlhf = np.sum(pi_rlhf * np.log(pi_rlhf / pi_ref))

print(f"  • التوزيع المستقر لسلسلة ماركوف:   pi = {np.round(pi_stationary, 4)}")
print(f"  • معدل إنتروبي السلسلة H(X):            = {entropy_rate:.4f} bits/symbol")
print(f"  • احتمالات LLM المرجعية (T=1.0):   pi_ref  = {np.round(pi_ref, 4)}")
print(f"  • احتمالات LLM عند تبريد (T=0.5):  pi_0.5  = {np.round(pi_cold, 4)}")
print(f"  • السياسة المثلى بعد توجيه RLHF:   pi_RLHF = {np.round(pi_rlhf, 4)}")
print(f"  • ضريبة التوجيه D_KL(pi* || pi_ref):        = {kl_rlhf:.4f} Nats")

# ==============================================================================
# المرحلة 3: خوارزمية EM لنماذج الخليط الغاوسي (GMM) وتتبع رتابة ELBO
# ==============================================================================
print("\n[المرحلة 3] تعلم المتغيرات الكامنة عبر خوارزمية EM والتحقق من رتابة ELBO:")
# توليد بيانات من خليط غاوسي ثنائي المركبات
X_gmm = np.concatenate([
    np.random.normal(-2.5, 0.8, 150),
    np.random.normal(3.0, 1.2, 250)
])
N_gmm = len(X_gmm)

# تهيئة المعالم
pi_k = np.array([0.5, 0.5])
mu_k = np.array([-1.0, 1.0])
sigma_k = np.array([1.0, 1.0])

elbo_trace = []
for step in range(8):
    # خطوة التوقع (E-step): حساب المسؤوليات البايزية ولوغاريتم الإمكان (ELBO)
    log_prob_k = np.zeros((N_gmm, 2))
    for k in range(2):
        log_prob_k[:, k] = np.log(pi_k[k]) + stats.norm.logpdf(X_gmm, mu_k[k], sigma_k[k])
    log_marginal = logsumexp(log_prob_k, axis=1)
    elbo_trace.append(np.sum(log_marginal))
    gamma_ik = np.exp(log_prob_k - log_marginal[:, None])

    # خطوة التعظيم (M-step)
    N_k = np.sum(gamma_ik, axis=0)
    pi_k = N_k / N_gmm
    for k in range(2):
        mu_k[k] = np.sum(gamma_ik[:, k] * X_gmm) / N_k[k]
        sigma_k[k] = np.sqrt(np.sum(gamma_ik[:, k] * (X_gmm - mu_k[k])**2) / N_k[k])

is_monotonic = np.all(np.diff(elbo_trace) >= -1e-9)
print(f"  • مسار ELBO عبر التكرارات: {[round(val, 2) for val in elbo_trace[:5]]} ... -> {elbo_trace[-1]:.2f}")
print(f"  • هل تزايد ELBO رتيب قطعاً في كل خطوة؟ {is_monotonic}")
print(f"  • المعالم المكتشفة: الأوزان={np.round(pi_k, 3)}, المتوسطات={np.round(mu_k, 3)}, الانحرافات={np.round(sigma_k, 3)}")
print("=" * 82)
```

#### المخرجات القياسية للمختبر التكاملي:
```text
==================================================================================
  سِيمفونية الصدفة واليقين: المختبر البرمجي التكاملي الشامل (Appendices Master Lab)
==================================================================================

[المرحلة 1] الاستدلال التكراري (MLE/CRLB) والبايزي (Conjugate/MAP) ونظرية المعلومات:
  • مقدر الإمكان الأعظم (MLE):       lambda_MLE   = 0.2000
  • فترة الثقة التكرارية الدقيقة 95%: CI_exact    = [0.0959, 0.3417]
  • التوقع البعدي البايزي (Bayes):    lambda_Bayes = 0.2000
  • مقدر الاحتمال البعدي الأعظم:     lambda_MAP   = 0.1833
  • فترة الموثوقية البايزية 95%:      Cred_Int     = [0.1033, 0.3292]
  • تباعد كولباك-ليبلر D_KL(MLE||MAP):             = 0.003679 Nats

[المرحلة 2] سلاسل ماركوف، الانتباه الذاتي، حرارة Softmax، وسياسة RLHF المثلى:
  • التوزيع المستقر لسلسلة ماركوف:   pi = [0.2941 0.4314 0.2745]
  • معدل إنتروبي السلسلة H(X):            = 1.1196 bits/symbol
  • احتمالات LLM المرجعية (T=1.0):   pi_ref  = [0.6652 0.2447 0.09  ]
  • احتمالات LLM عند تبريد (T=0.5):  pi_0.5  = [0.8668 0.1173 0.0159]
  • السياسة المثلى بعد توجيه RLHF:   pi_RLHF = [0.2654 0.7214 0.0132]
  • ضريبة التوجيه D_KL(pi* || pi_ref):        = 0.5108 Nats

[المرحلة 3] تعلم المتغيرات الكامنة عبر خوارزمية EM والتحقق من رتابة ELBO:
  • مسار ELBO عبر التكرارات: [-1145.64, -856.12, -834.09, -832.18, -832.06] ... -> -832.05
  • هل تزايد ELBO رتيب قطعاً في كل خطوة؟ True
  • المعالم المكتشفة: الأوزان=[0.377 0.623], المتوسطات=[-2.482  3.021], الانحرافات=[0.791 1.189]
==================================================================================
```

---

<div align="center">

### ﴿ تَمَّتِ المَوْسُوعَةُ بِأَبْوَابِهَا الثَّمَانِيَةِ وَفُصُولِهَا الثَّمَانِيَةِ وَالعِشْرِينَ وَمَلَاحِقِهَا التِّسْعَةِ (A–I) ﴾
*(إن رغبتَ في التعمق في أي مسألة بحثية متخصصة، أو تصميم مقرر دراسي مفصل، أو بناء مشروع تطبيقي في أي فصل من فصول الموسوعة، فأنا رهن إشارتك).*

</div>
