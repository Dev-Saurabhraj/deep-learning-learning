# Basics of Generative AI
Models that create new data. You will learn how a GAN works as a game between two networks, and the main types of GANs.

## generative | Generative and discriminative models
@source Unit 3 notes, section 1.1; Unit-3 PDF slides 2–10.
:::idea
A **discriminative** model answers “what is this?”. A **generative** model answers “can you make a new one?”.
:::
:::like
One student can look at a painting and say “this is Van Gogh”. Another student can **paint a new picture** in Van Gogh’s style. The second one is generative.
:::
| Point | Discriminative | Generative |
|---|---|---|
| Learns | $P(y\mid x)$: the label for given data | $P(x)$ or $P(x,y)$: how the data itself looks |
| Job | Draw a line between classes | Learn the pattern and create new samples |
| Direction | Big input → small label | Small noise → big output |
| Can create new data? | No | Yes |
| Strange input | Often too confident | Can notice it, because $P(x)\approx0$ |
| Examples | Logistic regression, SVM, ResNet, BERT | GAN, VAE, diffusion, GPT |
| X-ray example | “Is this pneumonia?” | “Draw a new pneumonia X-ray” |

### Four families of generative models
1. **GAN:** two networks compete. Fast and sharp pictures, but hard to train.
2. **Diffusion model:** adds noise step by step, then learns to remove it. Used for pictures and video today (Stable Diffusion, DALL·E).
3. **VAE:** an autoencoder whose code is a range (mean and variance) instead of one point. You sample from it.
4. **Autoregressive model:** makes one piece at a time, each based on the ones before. GPT works like this.

### Where are they used?
Pictures and video, music and speech, more training data, removing noise, new medicines, synthetic medical images, chatbots. They are also misused for deepfakes.
@cards
What does a discriminative model learn? :: $P(y\mid x)$, the label for a given input.
What does a generative model learn? :: $P(x)$ or $P(x,y)$, how the data looks, so it can create new samples.
Name four generative model families. :: GAN, diffusion, VAE, autoregressive (GPT).
Is BERT used as a classifier discriminative or generative? :: Discriminative.
@quiz
? Which task needs a generative model?
- Spam detection
+ Creating new face pictures
- Reading a number plate
> Creating new data needs a model of the data itself.
? Which one is discriminative?
- GAN
- Diffusion model
+ Logistic regression
> Logistic regression only predicts a label.

## noise | Random noise and latent space
@source Unit 3 notes, sections 1.2.1 and 1.7 (lab 1); GAN.pdf (handwritten notes); syllabus, Unit 3 hands-on 1.
:::idea
A generator needs a starting point that is different each time. That starting point is a list of **random numbers** called $z$, the noise vector or latent vector.
:::
- Usual choices: normal noise $z\sim N(0,I)$ or uniform noise $U(-1,1)$.
- Usual size: 100 numbers for a simple GAN, 512 for StyleGAN.
- Different $z$ gives a different picture. The same $z$ gives the same picture.
- The space of all possible $z$ is the **latent space**. Points close together give similar pictures.

{{lab:noise}}

```python
import numpy as np
z = np.random.randn(64, 100)              # 64 noise vectors, 100 numbers each
u = np.random.uniform(-1, 1, (64, 100))
print(z.shape, z.mean().round(2), z.std().round(2))

def slerp(a, b, t):                       # smooth walk between two noise vectors
    w = np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w)
path = [slerp(z[0], z[1], t) for t in np.linspace(0, 1, 5)]
```
:::extra Vector arithmetic (from the DCGAN slides)
“man with glasses” − “man without glasses” + “woman without glasses” ≈ “woman with glasses”. So directions in latent space have meaning.
:::
@cards
What is $z$ in a GAN? :: A random noise vector, the starting point for the generator.
Common noise distributions? :: Normal $N(0,I)$ or uniform $U(-1,1)$.
What is the latent space? :: The space of all noise vectors. Nearby points give similar outputs.
@quiz
? You give a trained generator the same z twice. What do you get?
+ The same output both times
- Two different pictures
- Only noise
> A trained generator is a fixed function. New z gives a new picture.

## gan | How a GAN works
@source Unit 3 notes, sections 1.2–1.4; Unit 5 slides 3–4; Unit-3 PDF slides 11–17; sample paper question 3a.
:::idea
Two networks play a game. The **generator G** makes fakes. The **discriminator D** tries to catch them. Both get better, until the fakes look real.
:::
:::like
G is a person printing fake money. D is the police. Each time the police learn a new trick, the printer must improve. In the end the fakes are so good that the police can only guess.
:::
GANs were introduced by **Ian Goodfellow in 2014**.

{{flow: Noise z | Generator G | Fake G(z) | Discriminator D ~ also sees real data | Score 0 to 1 ~ 1 = real, 0 = fake}}

- **G** turns noise into a fake sample $G(z)$. It never sees the real data directly. It learns only from the feedback of D.
- **D** is a yes/no classifier with a sigmoid output. $D(x)$ is the chance that $x$ is real.

{{lab:gan}}

### The objective: one formula, two players
$$\min_G\max_D V(D,G)=E_{x\sim p_{data}}[\log D(x)]+E_{z\sim p_z}[\log(1-D(G(z)))]$$
In simple words:
- $\log D(x)$: D wants this high, so real data should score near **1**.
- $\log(1-D(G(z)))$: D wants this high too, so fakes should score near **0**. G wants the opposite.
- $E$ means the average over many samples.

### Where does it come from?
It is just binary cross-entropy:
- Real sample, label 1: $\;-[1\cdot\log D(x)+0]=-\log D(x)$
- Fake sample, label 0: $\;-[0+1\cdot\log(1-D(G(z)))]=-\log(1-D(G(z)))$

Add both to get the discriminator loss:
$$L_D=-\frac1m\sum\log D(x)-\frac1m\sum\log(1-D(G(z)))$$

### The training loop
**Phase 1: train D (G is frozen)**
1. Take real samples. Label them 1.
2. Make fakes from noise. Label them 0.
3. Update D to tell them apart.

**Phase 2: train G (D is frozen)**
1. Make new fakes.
2. Ask D for the scores.
3. Update G so that the scores go up.

Repeat. At the end, $p_g\approx p_{data}$ and ==D(x) ≈ 0.5==: the police can only guess.

```python
# Phase 1: discriminator
loss_real = criterion(D(real_images), torch.ones(batch, 1))
loss_fake = criterion(D(fake_images.detach()), torch.zeros(batch, 1))  # detach: do not touch G
loss_D = loss_real + loss_fake

# Phase 2: generator. Label the fakes as 1, because G wants to fool D
loss_G = criterion(D(fake_images), torch.ones(batch, 1))
```
@cards
Who are the two players in a GAN? :: The **generator** makes fakes. The **discriminator** tells real from fake.
GAN objective? :: $\min_G\max_D\;E[\log D(x)]+E[\log(1-D(G(z)))]$
What does $D(x)=0.5$ mean at the end of training? :: D can only guess. The fakes look like real data.
Which loss does the GAN objective come from? :: Binary cross-entropy with label 1 for real and 0 for fake.
Why `.detach()` when training D? :: It stops gradients from flowing into G, so only D is updated.
Does the generator see real images? :: No. It learns only from the gradients that come through D.
@quiz
? While G is being trained, what happens to D?
+ It is frozen
- It is trained too
- It is deleted
> The networks take turns. One learns while the other stays fixed.
? D gives a score of 0.95 to a fake image. Who is happy?
+ The generator
- The discriminator
- Nobody
> G fooled D into thinking the fake is real.

## ganproblems | GAN loss, numericals and training problems
@source Unit 3 notes, section 1.3.4; GAN unit PDF questions 1–5; Unit-3 PDF slide 18; sample paper question 3a.
:::idea
The original generator loss is too weak at the start. A small change, the **non-saturating loss**, fixes it.
:::
### Why the original loss fails early
At the start the fakes are terrible, so $D(G(z))\approx0$. The original loss for G is $\log(1-D(G(z)))$. This curve is ==almost flat near 0==. Flat means a tiny gradient, so G does not learn.

**Fix:** instead of making $\log(1-D(G(z)))$ small, make $\log D(G(z))$ large:
$$L_G=-\frac1m\sum_{i=1}^m\log D(G(z_i))$$
This curve is steep near 0. So G gets a strong push exactly when it is bad. The final goal is the same.

{{lab:ganloss}}

:::work Question 1: fake currency
D gives four fake notes the scores 0.18, 0.52, 0.67, 0.88.
- $\ln$ values: −1.715, −0.654, −0.400, −0.128. Sum = −2.897.
- $J_G=2.897/4=\mathbf{0.724}$
- The note with **0.18** adds the most, because it was caught easily.
- The generator is medium: some fakes are good, some are bad.
:::
:::work Question 2: deepfake images
Scores 0.05, 0.22, 0.49, 0.71, 0.93. $J_G=\mathbf{1.128}$. The worst image is 0.05 ($-\ln0.05=2.996$).

If every score rises by 0.1 (maximum 1): 0.15, 0.32, 0.59, 0.81, 1.0. New $J_G=\mathbf{0.755}$. Lower loss = better generator.
:::
:::work Questions 3 and 4
- **Voice cloning:** before (0.92, 0.81, 0.14): $J_G=0.753$. After (0.89, 0.84, 0.28): $J_G=0.521$. Almost all of the change comes from 0.14 → 0.28.
- **Medical images** (0.11, 0.39, 0.77, 0.96): $J_G=0.863$. If the worst one improves to 0.30: $J_G=0.612$. Improving the ==worst== sample helps most, because $-\log$ is very steep near 0.
:::

### Problems in GAN training
- **Mode collapse:** G finds one output that fools D and makes only that. For example only the digit “1”.
- **Vanishing gradient:** D becomes too strong, so G gets no useful signal.
- **Unstable training:** the two networks never settle. If one becomes too strong, the other stops learning.
- **Sensitive** to settings such as the learning rate.

### How do we measure a GAN?
There is no simple accuracy.
- **FID** compares real and generated pictures using features. ==Lower is better.==
- **Inception Score (IS)** checks if pictures are clear and varied. ==Higher is better.==

:::exam Question 3a
1. Two networks and their jobs. 2. The training loop in two phases. 3. The minimax formula. 4. Early in training $D(G(z))\approx0$, so $\log(1-D)$ is flat and gradients vanish. 5. Fix: maximize $\log D(G(z))$, which has a strong gradient there.
:::
@cards
Why does $\log(1-D(G(z)))$ give weak gradients early? :: Early fakes are bad, so $D(G(z))\approx0$, and the curve is flat there.
Non-saturating generator loss? :: $-\frac1m\sum\log D(G(z_i))$
What is mode collapse? :: The generator makes only a few kinds of output, because they already fool the discriminator.
FID: high or low is better? :: **Low** FID is better.
Inception Score: high or low is better? :: **High** is better.
Which sample adds most to the generator loss? :: The one with the lowest $D(G(z))$, the worst fake.
@quiz
? A GAN trained on all digits only produces “1”. This is…
- Overfitting
+ Mode collapse
- Vanishing gradient
> G repeats one output that fools D.
? D(G(z)) = 0.5. What is −ln D(G(z))?
+ 0.693
- 0.5
- 0
> −ln(0.5) = 0.693.

## gantypes | Types of GANs
@source Unit 3 notes, section 1.5 and tables 1.3–1.4; Unit 5 slides 5–11; Unit-3 PDF slides 19–42; sample paper questions 3b and 3c.
:::idea
All GANs use the same game. Each type changes **one thing** to solve one problem.
:::
{{lab:ganzoo}}

### 1. Vanilla GAN (2014)
Both networks are dense layers. For MNIST: noise (100) → 128 → 256 → 512 → 784 pixels. Simple, but it loses the picture layout and often collapses.

### 2. DCGAN (2015)
Uses convolution layers. The rules:
- No pooling. D shrinks with **strided conv**. G grows with **transposed conv**.
- **Batch norm** in both, but not in G’s output layer and not in D’s input layer.
- No dense hidden layers.
- G: ReLU, and tanh at the end. D: LeakyReLU with slope 0.2.

{{lab:cnn3d dg}}

### 3. Conditional GAN, CGAN (2014)
You give a **label** $y$, such as “shoe”, to both networks.
- Generator input: $[z,y]$. Discriminator input: $[x,y]$.
- D says “real” only if the picture is real **and** matches the label. A perfect 7 with the label “3” is rejected.
$$\min_G\max_D\;E[\log D(x\mid y)]+E[\log(1-D(G(z\mid y)\mid y))]$$
Uses: a chosen type of product picture, text to image, Pix2Pix (sketch → photo).

### 4. WGAN and WGAN-GP (2017)
**Problem:** a normal GAN compares two distributions with JS divergence. If they do not overlap, JS is stuck at $\log2$. No slope, no learning.
**Fix:** use the **Earth Mover (Wasserstein-1) distance**: how much sand must be moved, and how far.

{{lab:wdist}}

- D becomes a **critic**. It gives any score, so there is ==no sigmoid==.
- The critic must not change too fast (1-Lipschitz). WGAN did this by cutting the weights to $[-c,c]$, which caused problems. **WGAN-GP** adds a gradient penalty instead:
$$L=E[D(\tilde x)]-E[D(x)]+\lambda\,E\big[(\lVert\nabla_{\hat x}D(\hat x)\rVert_2-1)^2\big],\qquad\lambda=10$$
- $\hat x$ is a random mix of a real and a fake sample. No batch norm in the critic.

### 5. CycleGAN (2017)
Changes one style into another **without paired pictures**: horse ↔ zebra, summer ↔ winter, photo ↔ Monet.
- Two generators: $G:X\to Y$ and $F:Y\to X$. Two discriminators.
- **Cycle consistency:** go there and back, and you must get the same picture:
$$L_{cyc}=\lVert F(G(x))-x\rVert_1+\lVert G(F(y))-y\rVert_1$$
- Total loss = two GAN losses + $10\times$ cycle loss + $5\times$ identity loss (keeps the colours).

### 6. SRGAN (2017)
Makes small, blurry pictures large and sharp (4×).
- With **MSE**, the network gives the ==average of all possible answers==. An average is blurry.
- SRGAN uses **perceptual loss**: it compares VGG-19 *features*, not pixels, and adds a GAN loss for realistic texture:
$$L_{SR}=L_{VGG}+10^{-3}L_{adv}$$
- Parts: 16 residual blocks and PixelShuffle upsampling.

### 7. StyleGAN3 (2021)
- **Problem, texture sticking:** in older versions, when a face moves, hair and skin details stay stuck to the screen.
- **Cause:** aliasing. ReLU and upsampling create very fine details that the pixel grid cannot hold.
- **Fix:** a low-pass (**sinc**) filter around each such step. Details now move with the face.
- Other parts: a mapping network (8 layers) turns $z$ into a style code $w$, and AdaIN applies the style to each layer.

### All in one table
| GAN | Key change | Loss | Use |
|---|---|---|---|
| Vanilla | Dense layers | BCE | Learning, small data |
| DCGAN | Conv + batch norm | BCE | Pictures up to 128 × 128 |
| CGAN | Label $y$ in both | Conditional BCE | Choose the class |
| WGAN-GP | Critic + gradient penalty | Earth Mover | Stable training |
| CycleGAN | Two GANs in a circle | GAN + cycle | Style change, no pairs |
| SRGAN | VGG features | Perceptual + GAN | Sharper pictures |
| StyleGAN3 | Sinc filters | Logistic + R1 | Faces, animation |
@cards
What does a CGAN add? :: A label $y$, given to **both** generator and discriminator, so you choose what is generated.
Three DCGAN rules? :: No pooling (strided/transposed conv), batch norm, ReLU in G and LeakyReLU in D (tanh at G output).
Why does WGAN use Earth Mover distance? :: It still gives a useful slope when real and fake data do not overlap. JS is stuck at $\log 2$.
Critic or discriminator? :: A critic gives any real number (no sigmoid). A discriminator gives a probability.
What is cycle consistency? :: Translate there and back and you must get the original: $F(G(x))\approx x$.
Why are MSE upscaled images blurry? :: MSE gives the average of all possible sharp images.
What is perceptual loss in SRGAN? :: Difference between VGG-19 **features** of the real and generated images, plus a small GAN loss.
What is texture sticking, and who fixes it? :: Details stay glued to the pixel grid when an object moves. **StyleGAN3** fixes it with low-pass sinc filters.
Which GAN needs no paired pictures? :: CycleGAN
@quiz
? A shop wants pictures of only “shoes” from a GAN. Which type?
+ CGAN
- Vanilla GAN
- SRGAN
> The label “shoe” is given to both networks.
? Which GAN has no sigmoid at the end of D?
- DCGAN
+ WGAN-GP
- CGAN
> The critic gives an unlimited score.
? You have horse photos and zebra photos, but no matching pairs. You use…
- Pix2Pix
+ CycleGAN
- SRGAN
> CycleGAN learns from unpaired collections.

## handson3 | Unit 3 hands-on work
@source Syllabus, Unit 3 hands-on list; Unit 3 notes, section 1.7; Unit-3 PDF slide 17.
### 1. Random noise samples
See the code in [Random noise and latent space](#/u3/noise).

### 2. Mini GAN on MNIST
```python
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(0.5, 0.5)])  # -1 to 1
loader = DataLoader(datasets.MNIST(".", download=True, transform=tf), 128, shuffle=True)

G = nn.Sequential(nn.Linear(100, 256), nn.LeakyReLU(0.2), nn.Linear(256, 512),
                  nn.LeakyReLU(0.2), nn.Linear(512, 784), nn.Tanh())
D = nn.Sequential(nn.Linear(784, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                  nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1), nn.Sigmoid())
oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
bce = nn.BCELoss()

for epoch in range(5):
    for real, _ in loader:
        n = real.size(0); real = real.view(n, 784)
        one, zero = torch.ones(n, 1), torch.zeros(n, 1)
        fake = G(torch.randn(n, 100))

        loss_D = bce(D(real), one) + bce(D(fake.detach()), zero)   # phase 1
        oD.zero_grad(); loss_D.backward(); oD.step()

        loss_G = bce(D(fake), one)                                 # phase 2
        oG.zero_grad(); loss_G.backward(); oG.step()
    print(epoch, loss_D.item(), loss_G.item())
```
See it live on simple data: [Train a GAN live](#/lab/gan)

### 3. Bias and hallucination experiment
Explained in Unit 5: [AI ethics](#/u5/ethics)

### 4. MCP: connect an LLM and an app
Explained in Unit 5: [Model Context Protocol](#/u5/mcp)
@cards
Why scale MNIST to −1…1 for a GAN? :: The generator ends with **tanh**, which gives −1 to 1. Real and fake data must have the same range.
