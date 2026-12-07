# ملحق C — ورقة المعادلات

> كل المعادلات الأساسية في الكتاب في صفحة واحدة. مرجع سريع للمراجعة قبل الاختبار أو المقابلة.

## 1. التحسين

### النزول التدرّجي
$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)$$
حيث $\theta$ متجه المعاملات، و$t$ الخطوة، و$\eta$ معدل التعلّم، و$\nabla_\theta L$ تدرّج الخسارة بالنسبة للمعاملات.

### SGD مع الزخم
$$v_t = \beta v_{t-1} + (1-\beta) g_t, \qquad \theta_{t+1} = \theta_t - \eta v_t$$

### RMSProp
$$s_t = \rho s_{t-1} + (1-\rho) g_t^2, \qquad \theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{s_t} + \epsilon}$$

### Adam
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

## 2. التهيئة

### Xavier (Glorot)
$$W \sim U\!\left(-\sqrt{\tfrac{6}{n_{in}+n_{out}}},\ \sqrt{\tfrac{6}{n_{in}+n_{out}}}\right)$$

### He (Kaiming)
$$W \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{in}}\right)$$

## 3. دوال التنشيط

$$\text{ReLU}(z) = \max(0, z)$$
$$\sigma(z) = \frac{1}{1+e^{-z}}$$
$$\text{GELU}(z) = z\,\Phi(z) \approx \frac{z}{2}\left(1 + \tanh\!\left[\sqrt{\frac{2}{\pi}}\left(z+0.044715 z^3\right)\right]\right)$$
$$\text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

## 4. دوال الخسارة

### مربع الخطأ
$$L_{MSE} = \frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

### الخطأ المطلق
$$L_{MAE} = \frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|$$

### Huber
$$L_\delta = \begin{cases} \frac{1}{2}y^2 & |y| \le \delta \\[4pt] \delta\left(|y| - \tfrac{1}{2}\delta\right) & |y| > \delta\end{cases}$$

### الانتروبيا المتقاطعة الثنائية
$$L_{BCE} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right]$$

### الانتروبيا المتقاطعة الفئوية
$$L_{CCE} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c} y_{i,c}\log\hat{y}_{i,c}$$

## 5. التنظيم

$$\|W\|_1 = \sum_j |W_j|, \qquad \|W\|_2^2 = \sum_j W_j^2$$
$$J = L + \lambda R(W)$$

## 6. الالتفاف

$$y_{i,j,k} = b_k + \sum_{u}\sum_{v}\sum_{c} K_{u,v,c,k}\, X_{i+u,\ j+v,\ c}$$

$$n_{out} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

$$k_{eff} = k + (k-1)(d-1)$$

$$N_{params} = k_h \times k_w \times C_{in} \times C_{out} + C_{out}$$

## 7. الانتباه

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$$
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

### الترميز الموضعي الجيبي
$$PE_{(pos,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

## 8. الشبكات التكرارية

### RNN
$$h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h), \qquad y_t = W_{hy}h_t + b_y$$

### LSTM
$$i_t = \sigma(W_i[x_t,h_{t-1}] + b_i) \quad \text{(إدخال)}$$
$$f_t = \sigma(W_f[x_t,h_{t-1}] + b_f) \quad \text{(نسيان)}$$
$$o_t = \sigma(W_o[x_t,h_{t-1}] + b_o) \quad \text{(إخراج)}$$
$$\tilde{c}_t = \tanh(W_c[x_t,h_{t-1}] + b_c)$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
$$h_t = o_t \odot \tanh(c_t)$$

### GRU
$$z_t = \sigma(W_z[x_t,h_{t-1}]), \qquad r_t = \sigma(W_r[x_t,h_{t-1}])$$
$$h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tanh(W_h[x_t, r_t \odot h_{t-1}])$$

## 9. التطبيع

### تطبيع الدفعة
$$\mu_B = \frac{1}{m}\sum_{i=1}^{m} x_i, \qquad \sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i-\mu_B)^2$$
$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$

### تطبيع الطبقة
$$\mu = \frac{1}{d}\sum_j x_j, \qquad \sigma^2 = \frac{1}{d}\sum_j (x_j-\mu)^2$$

## 10. مقاييس التصنيف

$$\text{Precision} = \frac{TP}{TP+FP}, \qquad \text{Recall} = \frac{TP}{TP+FN}$$
$$F1 = \frac{2 \cdot P \cdot R}{P + R}$$
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

## 11. التقسيم والكشف

$$\text{IoU} = \frac{|A \cap B|}{|A \cup B|}, \qquad \text{Dice} = \frac{2|A\cap B|}{|A| + |B|}$$

## 12. التوليد

### VAE — حدّ الـ KL
$$D_{\mathrm{KL}}(q \| p) = \sum_x q(x)\log\frac{q(x)}{p(x)}$$

### VAE — الخسارة
$$\mathcal{L} = \mathbb{E}_{q(z|x)}\left[\log p(x|z)\right] - D_{\mathrm{KL}}(q(z|x) \| p(z))$$

### GAN
$$\min_G \max_D \; \mathbb{E}_{x\sim data}\log D(x) + \mathbb{E}_{z\sim p(z)}\log(1-D(G(z)))$$

### الانتشار — العملية السابقة
$$q(x_t|x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)$$
$$q(x_t|x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\right)$$

## 13. سلاسل زمنية

### النافذة
$$X = [x_{t-w}, \dots, x_{t-1}], \qquad y = x_t$$

## 14. التطبيع الموزون

$$L = \frac{1}{\sum_i w_i}\sum_{i=1}^{N} w_i \ell_i$$

## 15. أوزان الأصناف

$$w_c = \frac{N}{K\,n_c}$$

## 16. الخسارة البؤرية

$$FL(p_t) = -\alpha_t (1-p_t)^{\gamma}\log(p_t)$$

## 17. جداول التعلّم

### أُسّي
$$\eta_t = \eta_0 \cdot \gamma^{\lfloor t / s \rfloor}$$

### جيبي
$$\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max}-\eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)$$

## 18. دقة مختلطة

$$\text{loss} = \frac{1}{N}\sum_i \frac{L_i}{\max(1, |\nabla L_i|)}$$

## 19. مقياس PSNR

$$\text{PSNR} = 10\log_{10}\!\left(\frac{MAX^2}{MSE}\right)$$
