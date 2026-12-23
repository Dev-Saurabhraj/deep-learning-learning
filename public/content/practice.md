# Exam practice
Formula sheet, model answers for the ESE sample paper, the 25-question bank and the mock numericals. Try each question first, then open the answer.

## formulas | Formula sheet
@source MSE-1 revision package, part 1; Unit 3, 4 and 5 notes.
### Unit 1
| Topic | Formula |
|---|---|
| Neuron | $z=\sum w_ix_i+b,\;a=\sigma(z)$ |
| Sigmoid and slope | $\frac{1}{1+e^{-z}},\;\;a(1-a)\le0.25$ |
| MSE, half MSE | $\frac1N\sum(y-\hat y)^2,\;\;\frac12(y-\hat y)^2$ with slope $\hat y-y$ |
| MAE | $\frac1N\sum\lvert y-\hat y\rvert$ |
| BCE | $-[y\ln\hat y+(1-y)\ln(1-\hat y)]$ |
| CCE | $-\sum_c y_c\ln\hat y_c$ |
| Gradient descent | $w-\eta\,\partial L/\partial w$ |
| Output δ | $-(y-a)\,a(1-a)$ |
| Hidden δ | $(\sum\delta_kw_k)\,a(1-a)$ |
| Weight and bias update | $w-\eta\,\delta\,a_{prev},\;\;b-\eta\,\delta$ |
| L2 update | $(1-\frac{\eta\lambda}{m})w-\eta\frac{\partial L_0}{\partial w}$ |
| L1 update | $w-\eta\frac{\partial L_0}{\partial w}-\frac{\eta\lambda}{m}\text{sign}(w)$ |
| Inverted dropout | $\frac{a\odot m}{1-p}$ |
| Momentum | $v=\beta v+(1-\beta)g,\;\;\theta-\eta v$ |
| Precision, recall, F1 | $\frac{TP}{TP+FP},\;\frac{TP}{TP+FN},\;\frac{2PR}{P+R}$ |

### Unit 2
| Topic | Formula |
|---|---|
| Output size | $\lfloor\frac{W-K+2P}{S}\rfloor+1$ |
| Same padding | $P=\frac{K-1}{2}$ |
| Conv parameters | $[(K\times K\times C_{in})+1]\times C_{out}$ |
| Dense parameters | $(N_{in}+1)\times N_{out}$ |
| Residual block | $H(x)=F(x)+x$ |
| RNN | $h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$ |
| LSTM memory | $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$ |
| LSTM output | $h_t=o_t\odot\tanh(c_t)$ |
| Autoencoder | $\lVert x-g(f(x))\rVert^2$ |

### Units 3, 4 and 5
| Topic | Formula |
|---|---|
| GAN | $\min_G\max_D E[\log D(x)]+E[\log(1-D(G(z)))]$ |
| Generator loss used | $-\frac1m\sum\log D(G(z))$ |
| CGAN | $E[\log D(x\mid y)]+E[\log(1-D(G(z\mid y)\mid y))]$ |
| Gradient penalty | $\lambda E[(\lVert\nabla D(\hat x)\rVert_2-1)^2],\;\lambda=10$ |
| Cycle loss | $\lVert F(G(x))-x\rVert_1+\lVert G(F(y))-y\rVert_1$ |
| Attention | $\text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$ |
| Position code | $\sin,\cos\left(\frac{pos}{10000^{2i/d}}\right)$ |
| LoRA | $W_0+\frac{\alpha}{r}BA$ |
| Cosine similarity | $\frac{q\cdot d}{\lVert q\rVert\lVert d\rVert}$ |
| Chunk stride | $S=C-O$ |
| Precision@k, Recall@k | $\frac{rel_k}{k},\;\frac{rel_k}{rel_{all}}$ |

## paper1 | Sample paper Q1: Unit 1
@source CS312B ESE sample paper, question 1; Unit 1 and 2 notes.
### a) MSE and MAE with outliers, BCE and CCE (5 marks)
A housing dataset has extreme outliers. Compare MSE and MAE, and write the BCE and CCE formulas.
:::answer
$$L_{MSE}=\frac1N\sum(y_i-\hat y_i)^2\qquad L_{MAE}=\frac1N\sum\lvert y_i-\hat y_i\rvert$$
- **MSE** squares the error. An error of 10 counts 100. A few luxury houses then dominate the loss, and the model moves toward them.
- **MAE** counts an error of 10 as 10. Outliers have limited effect. The slope is always ±1.
- **Conclusion:** use **MAE** for this dataset (or Huber as a middle way). MAE has a corner at 0, so the last steps of training are less smooth. MSE is better when there are no outliers and large errors must be punished.

For classification:
$$L_{BCE}=-[y\ln\hat y+(1-y)\ln(1-\hat y)]\qquad L_{CCE}=-\sum_{c=1}^Cy_c\ln\hat y_c$$
BCE goes with sigmoid and two classes. CCE goes with softmax and many classes.
:::
### b) L2 and L1 updates, inverted dropout (5 marks)
:::answer
**Ridge (L2):** $L=L_0+\frac{\lambda}{2m}\sum w^2$. The derivative is $\frac{\partial L}{\partial w}=\frac{\partial L_0}{\partial w}+\frac{\lambda}{m}w$. Put it into $w_{new}=w-\eta\frac{\partial L}{\partial w}$:
$$w_{new}=\left(1-\frac{\eta\lambda}{m}\right)w_{old}-\eta\frac{\partial L_0}{\partial w}$$
The weight is multiplied by a number below 1, so it shrinks (weight decay) but does not become exactly 0.

**Lasso (L1):** $L=L_0+\frac{\lambda}{m}\sum\lvert w\rvert$. The derivative of $\lvert w\rvert$ is $\text{sign}(w)$:
$$w_{new}=w_{old}-\eta\frac{\partial L_0}{\partial w}-\frac{\eta\lambda}{m}\text{sign}(w_{old})$$
A constant amount is removed, so weak weights become exactly 0 (feature selection).

**Inverted dropout:** in training each neuron is dropped with probability $p$ and the rest are divided by $1-p$:
$$a_{drop}=\frac{a\odot m}{1-p},\quad m\sim\text{Bernoulli}(1-p),\quad E[a_{drop}]=\frac{(1-p)a}{1-p}=a$$
Neurons cannot depend on each other, so the network learns stronger features and overfits less. The average activation stays the same, so dropout is simply switched off in testing.
:::
### c) One forward and one backward pass, 2-2-1 (5 marks)
$x_1=0.50,\;x_2=0.80,\;y=0.85,\;\eta=0.8$. $w_{1.1}=0.15,\;w_{2.1}=0.40,\;w_{1.2}=0.25,\;w_{2.2}=0.35,\;w_{1.3}=0.45,\;w_{2.3}=0.75$. $b_1=0.20,\;b_2=0.10,\;b_3=0.30$.
:::answer
**Forward**
- $z_{h1}=0.075+0.320+0.20=0.5950,\quad Y_3=0.6445$
- $z_{h2}=0.125+0.280+0.10=0.5050,\quad Y_4=0.6236$
- $z_{out}=0.2900+0.4677+0.30=1.0577,\quad Y_5=0.7422$
- $L=\frac12(0.85-0.7422)^2=0.0058$

**Backward**
- $\delta_5=-(0.85-0.7422)(0.7422)(0.2578)=-0.0206$

**Updates**
- $w_{1.3}^{new}=0.45-(0.8)(-0.0206)(0.6445)=\mathbf{0.4606}$
- $w_{2.3}^{new}=0.75-(0.8)(-0.0206)(0.6236)=\mathbf{0.7603}$
- $b_3^{new}=0.30-(0.8)(-0.0206)=\mathbf{0.3165}$

The prediction was too low, so all three go up. See each step in the [backpropagation lab](#/lab/backprop).
:::

## paper2 | Sample paper Q2: Unit 2
@source CS312B ESE sample paper, question 2; Unit 1 and 2 notes.
### a) CNN shapes and parameters (5 marks)
:::answer
| Layer | Output | Calculation | Parameters |
|---|---|---|---|
| Input | 32 × 32 × 3 | | 0 |
| Conv 16 (3×3, S=1, P=1) | 32 × 32 × 16 | (3·3·3+1)·16 | 448 |
| MaxPool | 16 × 16 × 16 | | 0 |
| Conv 32 (3×3, S=1, P=0) | 14 × 14 × 32 | (3·3·16+1)·32 | 4,640 |
| MaxPool | 7 × 7 × 32 | | 0 |
| Flatten | 1,568 | 7·7·32 | 0 |
| Dense 64 | 64 | 1568·64+64 | 100,416 |
| Output 10 | 10 | 64·10+10 | 650 |
| **Total** | | | **106,154** |

Write the size formula once: $\lfloor\frac{W-K+2P}{S}\rfloor+1$. Example: $\frac{32-3+2}{1}+1=32$.
:::
### b) 200 MRI scans with ResNet-50 (5 marks)
:::answer
| | Fixed feature extractor | Fine-tuning |
|---|---|---|
| Old layers | Frozen | Top layers unfrozen |
| Trains | New head only | Head + unfrozen layers |
| Learning rate | Normal | $10^{-4}$ to $10^{-5}$ |
| With 200 scans | Safe | High risk of overfitting |

**Choice:** start with the fixed feature extractor. ResNet-50 has 25.6 million weights, and 200 scans are far too few to train them. Replace the 1000-class head with a 2-class head, add augmentation and dropout. MRI pictures differ from ImageNet, so if needed unfreeze only the last block with a tiny learning rate and check on validation data.

**Skip connection:** $H(x)=F(x)+x$. In backpropagation
$$\frac{\partial E}{\partial x}=\frac{\partial E}{\partial H}\left(\frac{\partial F}{\partial x}+I\right)$$
The identity $I$ always lets the gradient pass, even if $\frac{\partial F}{\partial x}$ is almost 0. So early layers keep learning. Draw the block: 1×1 (64), 3×3 (64), 1×1 (256), and the shortcut to the plus sign.
:::
### c) LSTM cell (5 marks)
:::answer
Draw the cell from the [LSTM lab](#/lab/lstm): cell state on top, × for forget, + for add, output gate on the right.
- Forget: $f_t=\sigma(W_f[h_{t-1},x_t]+b_f)$, what to keep
- Input: $i_t=\sigma(W_i[h_{t-1},x_t]+b_i)$, how much to add
- Candidate: $\tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c)$, the new information
- Cell state: $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$
- Output: $o_t=\sigma(W_o[h_{t-1},x_t]+b_o)$ and $h_t=o_t\odot\tanh(c_t)$

**Why it beats an RNN:** in an RNN the gradient is multiplied by $W^T\text{diag}(1-h^2)$ at every step, so it shrinks ($0.8^{50}\approx10^{-5}$). In an LSTM the cell state is updated by **addition**. The gradient along it is about $f_t$, which can stay near 1. So information survives over many steps.
:::

## paper3 | Sample paper Q3: Unit 3
@source CS312B ESE sample paper, question 3; Unit 3 notes.
### a) Vanilla GAN and the generator loss (5 marks)
:::answer
**Two networks:** G turns noise $z$ into a fake $G(z)$. D gives the probability that its input is real.

**Training loop**
1. Freeze G. Take real samples (label 1) and fakes (label 0). Update D to maximize $\log D(x)+\log(1-D(G(z)))$.
2. Freeze D. Make new fakes. Update G to fool D.
3. Repeat until $D\approx0.5$ everywhere.

$$\min_G\max_DV=E_x[\log D(x)]+E_z[\log(1-D(G(z)))]$$

**Problem:** at the start fakes are poor and $D(G(z))\approx0$. The curve $\log(1-D(G(z)))$ is flat there, so the gradient for G is almost zero. It vanishes.

**Fix (non-saturating):** G maximizes $\log D(G(z))$, which means minimizing $-\frac1m\sum\log D(G(z))$. This is steep when $D(G(z))$ is near 0, so G gets a strong gradient. The best solution stays the same. In code: give the fakes the label 1.
:::
### b) CGAN for a fashion shop (5 marks)
:::answer
A normal GAN gives random items. A **CGAN** adds the label $y$ (shoe, shirt) as one-hot or embedding vector.
- **Generator:** input $[z,y]$. It must draw the wanted class.
- **Discriminator:** input $[x,y]$. It says real only if the picture is real **and** matches $y$. A perfect shirt with the label “shoe” is rejected.

$$\min_G\max_DE_{x,y}[\log D(x\mid y)]+E_{z,y}[\log(1-D(G(z\mid y)\mid y))]$$
To use it: choose $y$ = shoe, sample different $z$, and get many different shoes.
:::
### c) SRGAN and StyleGAN3 (5 marks)
:::answer
**SRGAN.** Many sharp pictures could belong to one small picture. MSE makes the network give their average, which is blurry (high PSNR, but smooth). SRGAN uses a **perceptual loss**:
$$L_{SR}=L_{VGG}+10^{-3}L_{adv}$$
- $L_{VGG}$ compares VGG-19 feature maps, so texture and shape matter, not single pixels.
- $L_{adv}$ pushes the output to look like a real photo.
- G has 16 residual blocks and PixelShuffle for 4× upsampling.

**StyleGAN3.** In older versions, fine details stay fixed to screen pixels while the face moves (**texture sticking**). The reason is **aliasing**: ReLU and upsampling create frequencies above the Nyquist limit. StyleGAN3 treats features as continuous signals and applies low-pass (Kaiser-windowed sinc) filters around these operations. The details now move and turn with the object.
:::

## paper4 | Sample paper Q4: Unit 4
@source CS312B ESE sample paper, question 4; Unit 4 notes.
### a) Scaled dot-product attention (5 marks)
:::answer
1. Project: $Q=XW^Q,\;K=XW^K,\;V=XW^V$.
2. Compare: $QK^T$. Entry $(i,j)$ says how related word $i$ and word $j$ are.
3. Scale: divide by $\sqrt{d_k}$.
4. Mask (optional): add $-\infty$ to padding or future words.
5. Softmax on each row: weights that add up to 1.
6. Multiply by $V$: each word becomes a weighted mix.
$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$
**Why scale:** the variance of a dot product grows with $d_k$. Large values push softmax to almost 0 or 1, where gradients vanish. Dividing by $\sqrt{d_k}$ keeps the variance near 1.
:::
### b) BERT and GPT (5 marks)
:::answer
| Point | BERT | GPT |
|---|---|---|
| Backbone | Encoder only | Decoder only (no cross-attention) |
| Attention | Both directions | Causal, only the left side |
| Input | Token + segment + position, `[CLS]`, `[SEP]` | Token + position |
| Pretraining | MLM (15% masked) + NSP | Next-word prediction |
| Best for | Classification, NER, extractive QA | Text and code generation |

BERT sees the whole sentence, so its vectors are good for understanding. GPT learned to continue text, so it generates naturally.
:::
### c) The LLM pipeline (5 marks)
:::answer
1. **Data preparation:** collect, clean HTML, filter low quality, remove duplicates (MinHash LSH), remove personal data.
2. **Subword tokenization:** BPE merges the most frequent neighbour pairs. WordPiece merges by likelihood. No unknown words, moderate vocabulary.
3. **Fine-tuning:**
   - **SFT:** instruction and answer pairs, loss only on the answer.
   - **LoRA:** freeze $W_0$, train small $A$ and $B$: $W=W_0+\frac{\alpha}{r}BA$.
   - **RLHF:** people rank answers → reward model → PPO. **DPO:** learns directly from preferred and rejected answers, no reward model.
:::
### d) Causal masking (5 marks)
:::answer
In training, the whole sentence “Your journey starts with one step” enters at once. The model must predict each next word. Without a mask, “Your” could look at “journey” and simply copy it. The loss would be tiny, but in real use the future does not exist, so the model would fail.

**Mask:** $M_{ij}=0$ if $j\le i$, and $-\infty$ if $j>i$. It is added to $\frac{QK^T}{\sqrt{d_k}}$ **before** softmax. Because $e^{-\infty}=0$, the upper triangle becomes 0 and each row still adds up to 1.
- Row 1 (“Your”): [1.0, 0, 0, 0, 0, 0]
- Row 2 (“journey”): [0.55, 0.44, 0, 0, 0, 0]
- Row 6 (“step”): all six positions are visible

So all positions train in parallel, and no position can cheat.
:::
### e) LoRA for a 70B model (5 marks)
:::answer
Full fine-tuning stores gradients and optimizer values for all 70 billion weights. That does not fit in limited GPU memory.

**LoRA:** $W=W_0+\frac{\alpha}{r}BA$, with $B\in R^{d\times r}$ (starts at 0) and $A\in R^{r\times k}$ (random start), $r\ll\min(d,k)$.
- $W_0$ is frozen. Only $A$ and $B$ get gradients.
- Count: $r(d+k)$ instead of $dk$. For $d=k=4096$, $r=8$: 65,536 instead of 16,777,216, about **0.4%**.
- $B=0$ means that training starts from the original behaviour.
- After training, $\frac{\alpha}{r}BA$ is a small file. You can keep one for each task and use the same base model.
:::

## paper5 | Sample paper Q5 and Q6: Unit 5
@source CS312B ESE sample paper, questions 5 and 6; Unit 5 notes.
### 5a) RAG workflow and retrieval types (5 marks)
:::answer
**Indexing:** documents → extract and clean → chunk with overlap → embed → store vector, text and metadata.
**Query:** question → embed → find top-k chunks → build prompt → LLM → answer with sources.
(Draw these as two rows. An arrow goes from the vector index to “find top-k”.)

- **Sparse:** matches words (TF–IDF, BM25). Best for names, codes and rare words.
- **Dense:** matches meaning with embeddings. Finds text that uses other words.
- **Hybrid:** uses both, often followed by a reranker.
:::
### 5b) MCP server for student grades (5 marks)
:::answer
**JSON-RPC:** each request has `jsonrpc`, `id`, `method` and `params`. The reply has the same `id` and a `result` or `error`. A local server uses **stdio**.

**Steps**
1. The host starts the client. `initialize` agrees on version and features.
2. `tools/list` finds the tool `get_grade(student_id, subject)`.
3. The host gives the tool description to the LLM.
4. The user asks for a grade. The LLM proposes `get_grade` with arguments.
5. The host checks it. The client sends `tools/call`.
6. The server checks the input, reads the database and returns the grade.
7. The LLM writes the answer.

**Two precautions:** (1) login and permission: a student may see only their own grades, and the tool is read-only. (2) Check every input, never build database queries from raw text, and keep secrets out of prompts and logs.
:::
### 5c) Bias, privacy, transparency (5 marks)
:::answer
**How bias enters:** old hiring decisions, groups missing from the data, labels made by people, a goal that measures only accuracy, or use in the wrong situation. The resume model can repeat old unfairness.

| Privacy | Transparency |
|---|---|
| Protects people’s data | Explains the system |
| Collect little, encrypt, limit access, delete in time | Tell purpose, data, limits, show sources |
| Resume data is seen only by HR | The candidate learns that AI is used and why |

**Two checks:** (1) Are error rates tested for each group? (2) Is there a human who can review and correct a decision?
:::
### 6) Hospital assistant (15 bonus marks)
:::answer
**1. Model and RAG.** Use a **GPT-type** model to write the answers, because it is made for generation. A BERT-type encoder is useful for embeddings and reranking.
- Index only approved protocols, with metadata: department, version, date, page.
- Hybrid search: BM25 for drug names and codes, dense for meaning. Then rerank and keep the best few.
- Prompt: answer only from the context, cite document and page for each statement, and say “not in the approved protocols” if it is missing.

**2. MCP for the lab ranges.** One server with one **read-only** tool, for example `get_reference_range(test, age_group)`.
- It connects only to the reference table, not to patient records.
- Input check, login for doctors, logs without patient data.
- The host accepts only this tool. There is no write tool. Text from documents is treated as data, not as orders.

**3. Checks before use.**
- **Precision@k** (few wrong passages) and **Recall@k** (no important passage missed), on questions prepared by doctors.
- **Faithfulness:** every statement is supported by a cited passage. This is the most important one here.
- Also test questions with no answer: does it refuse?
- **People:** a doctor makes the final decision, users can report errors, protocols are updated regularly, and one named person is responsible.
:::

## bank | Question bank: 25 questions
@source MSE-1 revision package, part 3 (Practice_for_MSE1.pdf). Questions are shortened.
### Unit 1
**Q1.** Can one perceptron do AND, OR, XOR?
:::answer
AND and OR: yes. XOR: no, because one straight line cannot separate its classes. Add a hidden layer with a non-linear activation.
:::
**Q2.** Three reasons why deep networks replaced simple MLPs for images and text.
:::answer
1. They learn features by themselves, layer by layer. 2. A flat MLP needs too many weights and overfits. 3. An MLP loses the picture layout and the word order.
:::
**Q3.** Derivative of sigmoid, its maximum, and vanishing gradients.
:::answer
$\sigma'(z)=\sigma(z)(1-\sigma(z))$, maximum 0.25 at $z=0$. In deep networks many such factors are multiplied, so the gradient goes to 0 in early layers.
:::
**Q4.** House prices: (a) outliers, (b) punish large errors.
:::answer
(a) MAE, because it does not square the errors. (b) MSE, because squaring makes large errors very costly.
:::
**Q5.** $y=12$, $\hat y=9$. MAE, half MSE and its derivative.
:::answer
MAE = 3. Half MSE = 4.5. Derivative = $-(12-9)=-3$.
:::
**Q6.** Why not MSE for classification?
:::answer
With sigmoid the MSE gradient contains $\hat y(1-\hat y)$, which is almost 0 when the network is sure but wrong. Use binary cross-entropy: $-[y\ln\hat y+(1-y)\ln(1-\hat y)]$.
:::
**Q7.** $w=2.40$, gradient 0.35, $\eta=0.1$.
:::answer
$2.40-0.035=\mathbf{2.365}$
:::
**Q8.** Compare batch, stochastic and mini-batch GD.
:::answer
Batch: all samples, slow, smooth. SGD: 1 sample, fast steps, noisy. Mini-batch: 32–128 samples, fast on a GPU and fairly stable.
:::
**Q9.** Idea of momentum.
:::answer
A heavy ball rolling downhill. It remembers its direction. In ravines the side-to-side movement cancels. On plateaus it keeps moving.
:::
**Q10.** AdaGrad, RMSProp, Adam.
:::answer
(a) AdaGrad adds all squared gradients, so its step size shrinks to almost 0. (b) RMSProp uses a moving average, so old gradients are forgotten. (c) Adam = Momentum + RMSProp.
:::
**Q11.** Regularization.
:::answer
(a) To reduce overfitting. (b) L1. (c) Because each update multiplies the weight by $(1-\eta\lambda/m)$, so it decays.
:::
**Q12.** Dropout with 100 neurons and $p=0.2$.
:::answer
Neurons are switched off at random in each step. On average **80** are active. It is not applied in testing.
:::
### Unit 2
**Q13.** 28 × 28, $K=3$, $S=1$, $P=0$.
:::answer
$(28-3)/1+1=\mathbf{26\times26}$
:::
**Q14.** 64 × 64, $K=5$, $S=1$, same size. Padding?
:::answer
$P=(5-1)/2=\mathbf{2}$
:::
**Q15.** 32 × 32 × 3, 16 filters of 3 × 3.
:::answer
Weights 432, biases 16, total **448**.
:::
**Q16.** Convolution of a 3 × 3 patch, $b=1$.
:::answer
Row 1: $1-2=-1$. Row 2: $0-1=-1$. Row 3: $2-0=2$. Sum 0, plus bias 1 = **1**. Load it in the [convolution lab](#/lab/conv).
:::
**Q17.** Pool the patch [4 8; 2 6].
:::answer
Max = **8**. Average = **5**. Trainable parameters = **0**.
:::
**Q18.** Flatten 7 × 7 × 64, then a dense layer with 10 neurons.
:::answer
(a) **3136**. (b) 31,360 weights + 10 biases = **31,370**.
:::
**Q19.** Transfer learning.
:::answer
(a) The backbone weights are not updated. (b) It predicts the old 1000 classes, not ours. (c) Feature extraction trains only the new head. Fine-tuning also trains some or all old layers with a very small learning rate.
:::
**Q20.** VGG-16 and ResNet-50.
:::answer
(a) The number of layers with weights: 13 conv + 3 dense, and $1+48+1$. (b) The skip connection $H(x)=F(x)+x$.
:::
**Q21.** Why are MLPs bad for sequences?
:::answer
They need a fixed input length, and they have no memory of the order.
:::
**Q22.** RNN basics.
:::answer
(a) $h_t$ is the memory of everything read so far. (b) The weights are shared by all time steps.
:::
**Q23.** LSTM gates.
:::answer
(a) Forget gate. (b) Input gate. (c) Sigmoid gives 0 to 1, so it works like a tap. ReLU has no upper limit.
:::
**Q24.** Autoencoder basics.
:::answer
(a) Encoder, bottleneck, decoder. (b) Undercomplete: $d<D$. Overcomplete: $d\ge D$ and needs regularization. (c) Mean squared error.
:::
**Q25.** Autoencoder types.
:::answer
Denoising: rebuilds the clean input from a noisy one. Sparse: only a few neurons active. Contractive: small input changes barely change the code.
:::

## mocks | Mock numericals with solutions
@source MSE-1 revision package, part 2. The solutions are not in your files. They were calculated for these notes.
### Mock 1: 2-2-1 backpropagation
$x_1=0.40,\;x_2=0.60,\;y=0.80,\;\eta=0.50$. $w_{1.1}=0.10,\;w_{2.1}=0.40,\;w_{1.2}=0.50,\;w_{2.2}=0.20,\;w_{1.3}=0.60,\;w_{2.3}=0.70$. $b_1=0.25,\;b_2=0.35,\;b_3=0.40$. Find all outputs, the loss, all δ and all new values.
:::answer
**(a) Forward**
- $z_{h1}=0.04+0.24+0.25=0.5300,\quad Y_3=0.6295$
- $z_{h2}=0.20+0.12+0.35=0.6700,\quad Y_4=0.6615$
- $z_{out}=0.3777+0.4630+0.40=1.2407,\quad Y_5=0.7757$

**(b) Loss:** $\frac12(0.80-0.7757)^2=0.0003$

**(c) Errors**
- $\delta_5=-(0.0243)(0.7757)(0.2243)=-0.0042$
- $\delta_3=(0.6295)(0.3705)(0.60)(-0.0042)=-0.0006$
- $\delta_4=(0.6615)(0.3385)(0.70)(-0.0042)=-0.0007$

**(d) New values**
| Parameter | Old | New |
|---|---|---|
| $w_{1.3}$ | 0.6000 | 0.6013 |
| $w_{2.3}$ | 0.7000 | 0.7014 |
| $b_3$ | 0.4000 | 0.4021 |
| $w_{1.1}$ | 0.1000 | 0.1001 |
| $w_{2.1}$ | 0.4000 | 0.4002 |
| $b_1$ | 0.2500 | 0.2503 |
| $w_{1.2}$ | 0.5000 | 0.5001 |
| $w_{2.2}$ | 0.2000 | 0.2002 |
| $b_2$ | 0.3500 | 0.3503 |

The changes are tiny, because the prediction was already close to the target. Last digits can differ if you round early.
:::
### Mock 2: CNN shapes and parameters
Input 128 × 128 × 4. Conv 32 (5×5, S=1, P=2), MaxPool 2×2, Conv 64 (3×3, S=2, P=1), Conv 128 (3×3, S=1, P=0), MaxPool 2×2, Flatten, Dense 128, Dense 4.
:::answer
| Layer | Output | Weights | Biases | Total |
|---|---|---|---|---|
| Conv 32 | 128 × 128 × 32 | 5·5·4·32 = 3,200 | 32 | 3,232 |
| MaxPool | 64 × 64 × 32 | 0 | 0 | 0 |
| Conv 64 | 32 × 32 × 64 | 3·3·32·64 = 18,432 | 64 | 18,496 |
| Conv 128 | 30 × 30 × 128 | 3·3·64·128 = 73,728 | 128 | 73,856 |
| MaxPool | 15 × 15 × 128 | 0 | 0 | 0 |
| Flatten | **28,800** | 0 | 0 | 0 |
| Dense 128 | 128 | 3,686,400 | 128 | 3,686,528 |
| Dense 4 | 4 | 512 | 4 | 516 |

- Conv 64: $\lfloor(64-3+2)/2\rfloor+1=31+1=32$
- Feature extractor: **95,584**. Classification head: **3,687,044**. Total: **3,782,628**.
- About 97% of all parameters are in the dense head.
:::
Check any network in the [CNN calculator](#/lab/cnn3d).
