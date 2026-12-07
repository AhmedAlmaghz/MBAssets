# الملحق (ج): الدستور الرياضي السريع

*(The Mathematical Constitution)*

للمراجعة الرياضية المكثفة، نُجمِل هنا أهم المعادلات والمبرهنات الجوهرية مرتبةً حسب أبواب الموسوعة:

1. **الباب الأول والثاني (الاحتمالات والمتغيرات العشوائية):**
   - **مبرهنة بايز الشاملة:** $P(A_i \mid B) = \frac{P(B \mid A_i)P(A_i)}{\sum_{j} P(B \mid A_j)P(A_j)}$.
   - **قانون التوقع الكلي وقانون التباين الكلي (Eve's Law):**
     $$\mathbb{E}[Y] = \mathbb{E}[\mathbb{E}[Y \mid X]], \qquad \text{Var}(Y) = \mathbb{E}[\text{Var}(Y \mid X)] + \text{Var}(\mathbb{E}[Y \mid X])$$
   - **تحويل المتغيرات العشوائية (محدد جاكوبي):** إذا كان $\mathbf{Y} = g(\mathbf{X})$ تحويلاً تقابلياً قابلاً للاشتقاق، فإن:
     $$f_{\mathbf{Y}}(\mathbf{y}) = f_{\mathbf{X}}\left(g^{-1}(\mathbf{y})\right) \left|\det \mathbf{J}_{g^{-1}}(\mathbf{y})\right|$$

2. **الباب الثالث والرابع (النظريات الحدية والتقدير الإحصائي):**
   - **متراجحتا ماركوف وتشيبشيف:**
     $$P(X \ge a) \le \frac{\mathbb{E}[X]}{a} \quad (X \ge 0), \qquad P(|X - \mu| \ge k\sigma) \le \frac{1}{k^2}$$
   - **مبرهنة النهاية المركزية (CLT):** $\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} = \frac{\sum_{i=1}^n X_i - n\mu}{\sqrt{n}\sigma} \xrightarrow{d} \mathcal{N}(0, 1)$ عندما $n \to \infty$.
   - **معلومات فيشر ومتراجحة كرامر-راو (Cramér-Rao Lower Bound):** لكل مقدر غير متحيز $\hat{\theta}$:
     $$I_n(\theta) = n\,\mathbb{E}\left[\left(\frac{\partial \ln f(X;\theta)}{\partial \theta}\right)^2\right] = -n\,\mathbb{E}\left[\frac{\partial^2 \ln f(X;\theta)}{\partial \theta^2}\right], \qquad \text{Var}(\hat{\theta}) \ge \frac{1}{I_n(\theta)}$$
   - **التوزيع التقاربي لمقدر الإمكان الأعظم (MLE):** $\sqrt{n}(\hat{\theta}_{\text{MLE}} - \theta_0) \xrightarrow{d} \mathcal{N}\left(0, I_1(\theta_0)^{-1}\right)$.

3. **الباب الخامس والسادس (اختبارات الفروض والانحدار):**
   - **ليما نيمان-بيرسون (Neyman-Pearson Lemma):** الاختبار الأكثر قوة (UMP) عند مستوى معنوية $\alpha$ لفحص $H_0: \theta = \theta_0$ ضد $H_1: \theta = \theta_1$ يرفض $H_0$ إذا وفقط إذا كان $\Lambda(\mathbf{x}) = \frac{L(\theta_1 \mid \mathbf{x})}{L(\theta_0 \mid \mathbf{x})} > k_\alpha$.
   - **اختبار نسبة الإمكان المعمم (Wilks' Theorem):** تحت $H_0$، الإحصائية $-2\ln \Lambda \xrightarrow{d} \chi^2_{df}$ حيث $df = \dim(\Theta) - \dim(\Theta_0)$.
   - **مقدر المربعات الصغرى العادية (OLS) ومصفوفة التباين:**
     $$\hat{\boldsymbol{\beta}}_{\text{OLS}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}, \qquad \text{Cov}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) = \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}$$
   - **تفكيك مجموع المربعات الكلي:** $\text{SST} = \text{SSR} + \text{SSE}$، ومعامل التحديد $R^2 = \frac{\text{SSR}}{\text{SST}} = 1 - \frac{\text{SSE}}{\text{SST}}$.

4. **الباب السابع والثامن (العمليات العشوائية، البايزية، نظرية المعلومات، والذكاء الاصطناعي):**
   - **التوزيع المستقر لسلسلة ماركوف:** $\boldsymbol{\pi} = \boldsymbol{\pi}\mathbf{P}$ مع $\sum_i \pi_i = 1$، وشرط التوازن التفصيلي (Detailed Balance) في MCMC: $\pi(x)P(x \to x') = \pi(x')P(x' \to x)$.
   - **تفكيك مقايضة التحيز والتباين (Bias-Variance Decomposition):**
     $$\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat{f}_{\mathcal{D}}(\mathbf{x}_0))^2\right] = \left(\text{Bias}[\hat{f}_{\mathcal{D}}(\mathbf{x}_0)]\right)^2 + \text{Var}_{\mathcal{D}}\left(\hat{f}_{\mathcal{D}}(\mathbf{x}_0)\right) + \sigma_\epsilon^2$$
   - **هويات نظرية المعلومات الأساسية:**
     $$H(P, Q) = H(P) + D_{\text{KL}}(P \parallel Q), \qquad I(X; Y) = H(X) - H(X \mid Y) = D_{\text{KL}}\left(P_{XY} \parallel P_X P_Y\right) \ge 0$$
   - **تفكيك الحد الأدنى للأدلة (ELBO):**
     $$\ln p_{\boldsymbol{\theta}}(\mathbf{x}) = \underbrace{\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\left[\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z})\right] - D_{\text{KL}}\left(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z})\right)}_{\text{ELBO}(\boldsymbol{\theta}, \boldsymbol{\phi}; \mathbf{x})} + D_{\text{KL}}\left(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \parallel p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})\right)$$
   - **معادلة الانتباه الذاتي وتوزيع جيبس-بولتزمان (Temperature-Scaled Softmax):**
     $$\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T + \mathbf{M}}{\sqrt{d_k}}\right)\mathbf{V}, \qquad P_T(v_i) = \frac{\exp(z_i/T)}{\sum_{j=1}^{|V|}\exp(z_j/T)}$$

---
