# Training Neural Networks
What a neural network is, how it makes a prediction, how we measure its mistake, and how it learns from that mistake.

## intro | What is deep learning?
@source Unit 1 slides 4–10; Unit 1 and 2 notes, section 1.1; practice question 2.
:::idea
Deep learning means using a neural network with **many layers**. Each layer learns something a little more complex than the layer before it. Nobody writes the rules by hand. The network finds them from examples.
:::
The book definition (Goodfellow, Bengio, Courville): deep learning is a class of machine learning techniques that use ==many layers of non-linear processing== to learn representations of data with several levels of abstraction.

:::like
You want to recognize a cat in a photo. The first layer notices edges. The next layer joins edges into shapes such as ears. A later layer says “ears + whiskers + tail = cat”.
:::

### Machine learning and deep learning
| Point | Machine learning | Deep learning |
|---|---|---|
| Features | You choose them by hand | The network finds them itself |
| Data needed | Small to medium | Large |
| Algorithms | Linear regression, SVM, decision tree, KNN | CNN, RNN, LSTM, Transformer |
| Computer | A CPU is enough | Needs a GPU or TPU |
| Training time | Short | Long |
| Easy to explain? | Easier | Hard (a “black box”) |
| Example | Spam detection, price prediction | Face and speech recognition |

### A short history
- **1943:** McCulloch and Pitts make the first artificial neuron model.
- **1958:** Rosenblatt makes the **perceptron**. It can learn, but only problems that one straight line can solve.
- **1986:** Rumelhart, Hinton and Williams make **backpropagation** popular. Networks with many layers can now be trained.
- **2006:** Hinton and others show Deep Belief Networks, trained layer by layer.
- **2012:** **AlexNet** wins the ImageNet contest. Large data and GPUs start the deep learning boom.

### From perceptron to deep network
{{flow: Perceptron ~ one neuron, one straight line | MLP ~ a few hidden layers, curved boundaries | Deep neural network ~ many layers, complex patterns}}

Why did simple MLPs give way to deep networks for pictures and text?
1. Deep networks learn features by themselves, step by step (edges, then shapes, then objects).
2. A flat MLP on pictures needs far too many weights and overfits.
3. Special deep layers keep the structure of the data: CNNs keep the picture layout, RNNs keep the word order.

:::exam
Definition + the ML and DL table + one line on “automatic feature extraction”. This covers most short questions on this topic.
:::
@cards
What is deep learning in one line? :: Machine learning with neural networks that have **many layers**. The layers learn features by themselves.
What is the biggest difference between ML and DL? :: In ML you usually pick the features by hand. In DL the network learns the features.
What happened in 2012? :: **AlexNet** won ImageNet and started the deep learning boom, helped by large data and GPUs.
What did backpropagation (1986) make possible? :: Training networks that have hidden layers.
@quiz
? Which one is a reason to use deep learning instead of classic ML?
- You have only 50 rows of data
+ You have a lot of image data and do not want to design features by hand
- You need a model that is very easy to explain
> Deep learning finds features by itself but needs a lot of data and is hard to explain.
? Who made the perceptron?
- Geoffrey Hinton
+ Frank Rosenblatt
- Yann LeCun
> Rosenblatt, in 1958. LeCun is known for LeNet.

## perceptron | The perceptron and why XOR breaks it
@source Unit 1 slides 14–19; Unit 1 and 2 notes, section 1.1; practice question 1.
:::idea
A perceptron is **one neuron that says yes or no**. It multiplies each input by a weight, adds everything, adds a bias, and checks: is the result 0 or more?
:::
$$z = w_1x_1 + w_2x_2 + \dots + w_nx_n + b, \qquad \hat y = \begin{cases}1 & z \ge 0\\ 0 & z < 0\end{cases}$$
- **Input** $x$: the information, such as marks.
- **Weight** $w$: how important that input is.
- **Bias** $b$: moves the pass line up or down. The neuron fires only when $\sum w_ix_i \ge -b$, so $-b$ is the ==minimum score needed==.
- **Step function**: gives 1 or 0.

:::like
A college gives pass or fail. Each subject has credits (weights). You need at least 800 weighted marks, so the bias is −800. Without a bias, almost everyone would pass, because marks are always positive.
:::

### How it learns
$$\text{error} = y - \hat y, \qquad w_{new} = w_{old} + \eta \times \text{error} \times x, \qquad b_{new} = b_{old} + \eta \times \text{error}$$
If the answer was right, the error is 0 and nothing changes.

:::work Worked example: the perceptron learns from one mistake
Marks $x = (75, 65, 80)$, weights $w = (4, 3, 5)$, bias $b = -1000$, $\eta = 0.01$. The student should pass, so $y = 1$.

1. $z = 300 + 195 + 400 - 1000 = -105$. This is below 0, so the output is 0 (fail). Wrong.
2. error $= 1 - 0 = 1$.
3. $w_1 = 4 + 0.01(75) = 4.75$, $\;w_2 = 3 + 0.01(65) = 3.65$, $\;w_3 = 5 + 0.01(80) = 5.80$.
4. $b = -1000 + 0.01 = -999.99$.
5. Check again: $z = 356.25 + 237.25 + 464 - 999.99 = 57.51$. Now it is above 0, so the output is **pass**. It learned.
:::
:::fix A slip in the slide
Slide 17 updates the bias from −800 and gets −799.99, but the example started with −1000. With −999.99 the answer is 57.51, which matches the slide’s own final table.
:::

### Why it cannot solve XOR
One perceptron draws ==one straight line==. AND and OR can be split by one line. XOR cannot: its two “1” points sit on opposite corners. Try it:

{{lab:perceptron}}

:::exam
A single-layer perceptron can do **AND** and **OR**, because they are linearly separable. It fails on **XOR**, because no single straight line separates the classes. Fix: add **at least one hidden layer with a non-linear activation**. That makes it an MLP.
:::
@cards
What does a perceptron calculate? :: $z=\sum w_ix_i+b$, then a step function: 1 if $z\ge0$, otherwise 0.
What is the job of the bias? :: It shifts the decision line. $-b$ is the minimum weighted sum needed to fire.
Perceptron update rule? :: $w_{new}=w_{old}+\eta\,(y-\hat y)\,x$ and $b_{new}=b_{old}+\eta\,(y-\hat y)$
Why does a perceptron fail on XOR? :: XOR is **not linearly separable**. One straight line cannot separate its classes.
How do you solve XOR? :: Add a hidden layer with a non-linear activation (an MLP).
@quiz
? The perceptron output is correct. What happens to the weights?
+ Nothing, because the error is 0
- They all grow a little
- They are reset
> The update is η × error × x. If error = 0, the change is 0.
? Which gate cannot be solved by one perceptron?
- AND
- OR
+ XOR
> XOR needs two lines, so it needs a hidden layer.

## mlp | Multi-layer perceptron and deep networks
@source Unit 1 slides 26–33; Unit 1 and 2 notes, figure 1.1.
:::idea
An MLP is many neurons arranged in layers: an **input layer**, one or more **hidden layers**, and an **output layer**. Every neuron connects to every neuron in the next layer.
:::
- Information goes only forward, so it is called a **feedforward** network. There are no loops.
- Each layer does a matrix multiplication, adds a bias, then applies an activation: $\;Z = WX + b,\quad H = \sigma(Z)$.
- Without activation functions, many layers would act like ==one single linear layer==. The activation gives the network its power.
- If there are many hidden layers, we call it a **deep neural network (DNN)**.

:::like
Think of an office. Junior staff look at raw facts. Managers combine their reports. The director makes the final decision. Each level sees a more useful summary than the level below.
:::

Build your own network. Click a neuron to open it and change its weights.

{{lab:nn3d}}

### Counting the parameters
A dense layer with $N_{in}$ inputs and $N_{out}$ neurons has $\;(N_{in}+1)\times N_{out}$ parameters. The +1 is the bias of each neuron. A 2-2-1 network has $(2+1)\times2 + (2+1)\times1 = 9$ parameters. These are the nine values you update in the backpropagation numericals.

:::trap
“More layers is always better” is false. More layers mean more weights, more data needed, and a higher chance of vanishing gradients and overfitting.
:::
@cards
Name the three kinds of layers in an MLP. :: Input layer, hidden layer(s), output layer.
Why do we need non-linear activations between layers? :: Without them, many linear layers collapse into **one** linear layer and cannot learn curves.
How many parameters does a dense layer have? :: $(N_{in}+1)\times N_{out}$. The +1 is for the bias.
What does feedforward mean? :: Data moves only from input to output. There are no loops.
@quiz
? How many parameters does a 2-2-1 network with biases have?
- 6
- 8
+ 9
> (2+1)×2 = 6, plus (2+1)×1 = 3. Total 9.
? You remove all activation functions from a 10-layer MLP. What is it now?
+ The same as a single linear layer
- A stronger network
- A CNN
> A chain of linear steps is just one linear step.

## activation | Activation functions
@source Unit 1 slides 20–23; Deep Learning PDF pages 54–55; practice question 3. The formulas for ELU and Leaky ReLU follow the names on slide 23 and the GAN notes.
:::idea
An activation function decides **how strongly a neuron passes its signal on**. It also bends the straight line, so the network can learn curves.
:::
| Function | Formula | Output range | Main use | Problem |
|---|---|---|---|---|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | 0 to 1 | Yes/no output, gates | Vanishing gradient |
| Tanh | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | −1 to 1 | RNN, LSTM | Vanishing gradient |
| ReLU | $\max(0,z)$ | 0 and up | Hidden layers | Dying neurons |
| Leaky ReLU | $\max(\alpha z,z)$ | All numbers | GAN discriminator | α must be chosen |
| ELU | $z$ if $z>0$, else $\alpha(e^z-1)$ | $-\alpha$ and up | Hidden layers | Slower than ReLU |
| GELU | $z\,\Phi(z)$ | about −0.17 and up | BERT, GPT | Slower than ReLU |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | 0 to 1, sum is 1 | Many-class output | Output layer only |

Change the input and watch the output and the slope:

{{lab:activations}}

### Why sigmoid makes gradients vanish
The slope of sigmoid is $\sigma'(z)=\sigma(z)(1-\sigma(z))$. Its largest value is ==0.25, at $z = 0$==. In backpropagation we multiply one slope for each layer. With 10 layers, even in the best case, $0.25^{10} \approx 0.00000095$. So the first layers get almost no signal and stop learning.

ReLU has slope exactly 1 for positive inputs, so it does not shrink the gradient.

:::trap
**Dying ReLU:** if a neuron always gets negative input, its output is 0 and its slope is 0. It never changes again. Leaky ReLU and ELU fix this by keeping a small slope for negative inputs.
:::

### Which one should I choose?
1. Hidden layers: start with **ReLU**.
2. Yes/no output: **sigmoid**.
3. One class out of many: **softmax**.
4. A number (regression): no activation.

:::exam
For “sigmoid and vanishing gradients”: write the formula, the derivative, the maximum 0.25, and then say that multiplying many values ≤ 0.25 makes the gradient go to zero in early layers.
:::
@cards
Derivative of sigmoid and its maximum? :: $\sigma(z)(1-\sigma(z))$, maximum **0.25** at $z=0$.
Why is ReLU popular in hidden layers? :: It is fast, and its slope is 1 for positive inputs, so gradients do not shrink.
What is a dying ReLU? :: A neuron that always gets negative input. Output 0, slope 0, so it stops learning.
Sigmoid or softmax? :: Sigmoid for yes/no. Softmax for one class out of many (probabilities add up to 1).
Which activation do BERT and GPT use? :: **GELU**, a smooth version of ReLU.
Range of tanh? :: −1 to 1, centred on 0.
@quiz
? What is ReLU(−2)?
- −2
+ 0
- 0.119
> ReLU blocks negative numbers. 0.119 is sigmoid(−2).
? You classify photos into 10 animals. Which output activation?
- ReLU
- Sigmoid
+ Softmax
> Softmax gives 10 probabilities that add up to 1.
? Which function can suffer from dying neurons?
+ ReLU
- Leaky ReLU
- ELU
> Leaky ReLU and ELU keep some slope for negative inputs.

## forward | Forward propagation
@source Unit 1 slides 33–37; Unit 1 and 2 notes, section 1.4 and Numerical 2.
:::idea
Forward propagation is the network **making a guess**. The input goes in, each layer does its sum and activation, and a prediction comes out.
:::
Every neuron does the same two things:
1. Weighted sum plus bias: $\;z = \sum w_i a_i + b$
2. Activation: $\;a = \sigma(z)$

{{flow: Input | Weighted sum | Add bias | Activation | Output}}

{{lab:neuron}}

### The full learning cycle
{{flow: Forward ~ make a guess | Loss ~ how wrong? | Backward ~ who is to blame? | Update ~ change weights | Repeat}}

| Point | Forward propagation | Backward propagation |
|---|---|---|
| Direction | Input to output | Output to input |
| Purpose | Make a prediction | Reduce the error |
| Weights | Only used | Get updated |
| Main maths | Matrix multiplication + activation | Chain rule |

:::work Worked example: forward pass (Solved Numerical 2)
$x_1=0.50,\;x_2=0.80$ in a 2-2-1 network with sigmoid.

- $z_{h1}=(0.50)(0.15)+(0.80)(0.40)+0.20=0.5950 \;\Rightarrow\; Y_3=\sigma(0.5950)=0.6445$
- $z_{h2}=(0.50)(0.25)+(0.80)(0.35)+0.10=0.5050 \;\Rightarrow\; Y_4=0.6236$
- $z_{out}=(0.6445)(0.45)+(0.6236)(0.75)+0.30=1.0577 \;\Rightarrow\; Y_5=0.7422$

The network predicts 0.7422. The target is 0.85, so it is a little too low.
:::
@cards
What two steps does every neuron do? :: 1. $z=\sum w_ia_i+b$. 2. $a=\sigma(z)$.
Order of the training cycle? :: Forward, loss, backward, update, repeat.
Do weights change during the forward pass? :: No. They change only in the update step.
@quiz
? A neuron has inputs (1, 2), weights (0.5, −0.5) and bias 0.5. What is z?
+ 0
- 1
- −0.5
> 0.5 − 1 + 0.5 = 0.

## loss | Loss functions
@source Unit 1 slides 24–25; Unit 1 and 2 notes, section 1.2; formula sheet part 1; practice questions 4–6. Hinge and Huber come from the table on slide 25.
:::idea
The loss is **one number that says how wrong the network is**. Training means making this number small.
:::
Keep three words apart:
- **Target** $y$: the correct answer.
- **Prediction** $\hat y$: what the network said.
- **Error** $y-\hat y$: the difference. The **loss** turns the error into a penalty.

### For numbers (regression)
**Mean Squared Error (MSE)** squares each error:
$$L_{MSE}=\frac1N\sum_{i=1}^{N}(y_i-\hat y_i)^2$$
**Mean Absolute Error (MAE)** takes only the size of each error:
$$L_{MAE}=\frac1N\sum_{i=1}^{N}\lvert y_i-\hat y_i\rvert$$
Here $N$ is the number of examples and $\sum$ means “add them all up”. In backpropagation we often use **half MSE**, $L=\frac12(y-\hat y)^2$, because its slope is simply $\hat y-y$.

### For classes (classification)
**Binary Cross-Entropy (BCE)**, for yes/no:
$$L_{BCE}=-\big[\,y\ln\hat y+(1-y)\ln(1-\hat y)\,\big]$$
**Categorical Cross-Entropy (CCE)**, for many classes:
$$L_{CCE}=-\sum_{c=1}^{C}y_c\ln\hat y_c$$

{{lab:losses}}

### MSE or MAE? The outlier test
{{lab:outlier}}

| Loss | Task | Outliers | Slope |
|---|---|---|---|
| MSE | Regression | Very sensitive | Grows with the error |
| MAE | Regression | Robust | Always −1 or +1, corner at 0 |
| Huber | Regression | Robust | Smooth near 0, then constant |
| BCE | Yes/no | – | $\hat y-y$ at the score, with sigmoid |
| CCE | Many classes | – | $\hat y_i-y_i$ at the scores, with softmax |
| Hinge | Yes/no with a margin | – | 0 once the margin is reached |

:::work Worked example (practice question 5)
Target $y=12$, prediction $\hat y=9$.
- MAE $=\lvert12-9\rvert=3$
- Half MSE $=\frac12(3)^2=4.5$, and its slope is $-(12-9)=-3$. The negative slope means: raise the prediction.
:::

### Why not MSE for classification?
With sigmoid, the MSE slope has an extra factor $\hat y(1-\hat y)$. If the network is ==very sure and very wrong==, this factor is almost 0, so it learns almost nothing. Cross-entropy cancels this factor. Its slope is just $\hat y-y$, so a big mistake gives a big push.

:::exam
Housing data with extreme prices: choose **MAE**, because squaring makes an outlier dominate the loss. If big errors must be punished hard, choose **MSE**. Then write the BCE and CCE formulas.
:::
@cards
Formula for MSE? :: $\frac1N\sum(y_i-\hat y_i)^2$
Formula for MAE? :: $\frac1N\sum\lvert y_i-\hat y_i\rvert$
Formula for BCE? :: $-[y\ln\hat y+(1-y)\ln(1-\hat y)]$
Formula for CCE? :: $-\sum_c y_c\ln\hat y_c$
Data has outliers. MSE or MAE? :: **MAE**. MSE squares the error, so outliers dominate.
Why avoid MSE with sigmoid outputs? :: The slope contains $\hat y(1-\hat y)$, which is almost 0 when the network is sure but wrong. Learning becomes very slow.
Slope of BCE at the score $z$ (with sigmoid)? :: $\hat y-y$
What does hinge loss want? :: The right side **with a margin of at least 1**: $\max(0,1-y\,f(x))$.
@quiz
? Errors are 1 and 10. How many times bigger is the squared penalty of the second?
- 10 times
+ 100 times
- 20 times
> 10² = 100. That is why MSE is sensitive to outliers.
? True answer is 1 and the model says 0.01. The BCE loss is…
- close to 0
- exactly 0.99
+ large, about 4.6
> −ln(0.01) = 4.6. Being sure and wrong is very costly.
? Which loss fits an email spam filter?
- MSE
+ Binary cross-entropy
- MAE
> Spam or not spam is a yes/no problem.

## gd | Gradient descent
@source Unit 1 slides 46–48; Unit 2 slides 33–35; Unit 1 and 2 notes, section 1.3; practice questions 7–8.
:::idea
Imagine you are on a hill in thick fog and want to reach the lowest point. You feel the slope under your feet and **take a small step downhill**. Then you repeat. That is gradient descent.
:::
$$w_{new}=w_{old}-\eta\,\frac{\partial L}{\partial w}$$

### The words you need
- **Cost function (loss surface):** the hill. Height = loss.
- **Partial derivative** $\frac{\partial L}{\partial w}$: how much the loss changes if only $w$ changes a little.
- **Gradient:** all partial derivatives together. It points ==uphill==, so we go the opposite way.
- **Learning rate** $\eta$: the size of the step.
- **Convergence:** the gradient is almost 0, so the weights stop changing.
- **Global minimum:** the lowest point of all. **Local minimum:** the lowest point nearby, but not of all.
- **Saddle point:** flat in the middle, up in one direction and down in another.

Positive gradient: move left (decrease the weight). Negative gradient: move right (increase the weight).

{{lab:gd}}

### Things to try in the lab
1. Set η to 1.5 with the real data. The ball jumps out of the valley.
2. Set η to 0.002. It crawls and never arrives.
3. Choose “Two valleys” and start on the right side. It stops in the local minimum.
4. Choose “Saddle”. Batch GD gets stuck. SGD can escape because of its noise.
5. Press “Compare all”.

### Three types of gradient descent
| Type | Examples per step | Good | Bad |
|---|---|---|---|
| Batch GD | All $N$ | Smooth, steady | Slow, needs much memory |
| Stochastic GD (SGD) | 1 | Fast, can escape small dips | Noisy, jumps around |
| Mini-batch GD | 32 to 128 | Fast on a GPU, fairly stable | One more setting to choose |

==Mini-batch is the standard choice.==

:::work Worked example (practice question 7)
$w=2.40$, gradient $=0.35$, $\eta=0.1$.
$$w_{new}=2.40-0.1\times0.35=2.365$$
:::
:::work Worked example: SGD with one sample at a time (slide 35)
Data $x=[1,2,3]$, $y=[2,4,6]$. Start with $w=0.5$, $b=0$, $\eta=0.1$.
- Sample (1, 2): $\hat y=0.5$. Slopes: $(0.5-2)\times1=-1.5$ for both. So $w=0.65$, $b=0.15$.
- Sample (2, 4): $\hat y=1.45$. Slope for $w$: $(1.45-4)\times2=-5.1$. Slope for $b$: $-2.55$. So $w=1.16$, $b=0.405$.

The true rule is $y=2x$, and $w$ is moving toward 2.
:::
@cards
Gradient descent update rule? :: $w_{new}=w_{old}-\eta\,\frac{\partial L}{\partial w}$
Why is there a minus sign? :: The gradient points uphill. We want to go **down**.
Learning rate too high? Too low? :: Too high: jumps over the minimum, loss may grow. Too low: very slow.
Batch, SGD, mini-batch: samples per update? :: All $N$; 1; a small group such as 32–128.
What is a saddle point? :: A flat point that goes up in one direction and down in another. The gradient is about 0, but it is not a minimum.
How can SGD escape a local minimum? :: Its updates are noisy, so it can jump out of small dips.
@quiz
? The gradient is negative. What happens to the weight?
+ It increases
- It decreases
- It stays the same
> w − η × (negative number) makes w bigger.
? The loss grows at every step. What is the first thing to try?
- Train longer
+ Lower the learning rate
- Add more layers
> Growing loss is the typical sign of a learning rate that is too high.
? With N = 1000 examples and batch size 100, how many updates in one epoch?
- 1
+ 10
- 1000
> 1000 / 100 = 10.

## backprop | Backpropagation
@source Unit 1 and 2 notes, sections 1.4 and 1.6; Unit 2 slide 34; formula sheet part 3; mock problem 1.
:::idea
After a wrong guess, backpropagation asks each weight: **“how much of this mistake is your fault?”** It starts at the output and walks backward, using the chain rule.
:::
:::like
A cricket team loses. The coach first looks at the result, then at the bowling and batting, then at each player. The blame is passed back, and bigger influence means a bigger share.
:::

### The chain rule
$$\frac{\partial L}{\partial w}=\frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}=\delta\cdot a_{prev}$$
Read it as: (how the loss depends on the output) × (how the output depends on the sum) × (how the sum depends on this weight).

### The three formulas to remember
1. **Output neuron:** $\;\delta_{out}=-(y-a)\cdot a(1-a)$
2. **Hidden neuron:** $\;\delta_{hidden}=\Big(\sum_k\delta_{k}\,w_{k}\Big)\cdot a(1-a)$
3. **Update:** $\;w_{new}=w_{old}-\eta\,\delta\,a_{prev}$ and $\;b_{new}=b_{old}-\eta\,\delta$

==Gradient of a weight = δ of the neuron it goes into × the value that came through it.==

Watch every step with real numbers. Load any solved numerical from your notes:

{{lab:backprop}}

:::work Full solution: Solved Numerical 2 (this is question 1c of the sample paper)
$x_1=0.50,\;x_2=0.80,\;y=0.85,\;\eta=0.8$

**Forward**
- $Y_3=\sigma(0.5950)=0.6445$, $\;Y_4=\sigma(0.5050)=0.6236$, $\;Y_5=\sigma(1.0577)=0.7422$

**Backward**
- $\delta_5=-(0.85-0.7422)(0.7422)(0.2578)=-0.0206$
- $\delta_3=(0.6445)(0.3555)(0.45)(-0.0206)=-0.0021$
- $\delta_4=(0.6236)(0.3764)(0.75)(-0.0206)=-0.0036$

**Update**
- $w_{1.3}=0.45-0.8(-0.0206)(0.6445)=\mathbf{0.4606}$
- $w_{2.3}=0.75-0.8(-0.0206)(0.6236)=\mathbf{0.7603}$
- $b_3=0.30-0.8(-0.0206)=\mathbf{0.3165}$
:::
:::fix Watch the sign in Numerical 1
The notes first find $\delta_5=+0.0450$ and then write $-0.0450$ in the next lines and in the table. The new weights in the table are correct. With $\delta=+0.0450$ and the rule $w-\eta\,\delta\,a$, you get the same answer: $0.30-1(0.0450)(0.5769)=0.2740$. Pick one sign rule and keep it.
:::
:::exam
Always write in this order: forward pass (every $z$ and $a$), loss, $\delta_5$, $\delta_3$ and $\delta_4$, then updates. Use the **old** output weights when you calculate $\delta_3$ and $\delta_4$. Keep 4 decimals.
:::
:::trap
Do not update $w_{1.3}$ first and then use the new value to find $\delta_3$. Find all gradients first. Update at the end.
:::
@cards
What does backpropagation calculate? :: The gradient of the loss for every weight and bias, using the chain rule, from output to input.
$\delta$ for the output neuron (half MSE + sigmoid)? :: $\delta=-(y-a)\,a(1-a)$
$\delta$ for a hidden neuron? :: $\left(\sum_k\delta_kw_k\right)a(1-a)$
Gradient of a weight in terms of δ? :: $\delta\times a_{prev}$ (the value that came through the weight).
Gradient of a bias? :: $\delta\times1=\delta$
Which weights do you use to find hidden δ: old or new? :: The **old** weights.
@quiz
? δ of a neuron is 0.1 and the input to the weight was 0.5. The gradient of that weight is…
- 0.6
+ 0.05
- 0.2
> Gradient = δ × input = 0.1 × 0.5.
? Why is backpropagation efficient?
+ It reuses the δ of later layers to find the δ of earlier layers
- It trains only the last layer
- It tries random weights
> Each δ is computed once and reused going backward.

## compgraph | Computational graphs and the chain rule
@source Unit 2 slide 34 (worked neuron); Unit 1 and 2 notes, section 1.4.1. Your files only mention computational graphs by name, so the rules for each node are written out from the chain rule.
:::idea
A computational graph breaks a big formula into **small steps drawn as circles**. Values flow forward. Slopes flow backward.
:::
### Three rules that solve most graphs
- **Add node:** copies the gradient to both inputs.
- **Multiply node:** swaps. Each input gets the gradient × the *other* input.
- **Sigmoid node:** multiplies the gradient by $\sigma(1-\sigma)$.

The last node always starts with gradient ==1==.

{{lab:compgraph}}

:::work Worked example: the neuron on slide 34
$x=2,\;w=0.5,\;b=0.1,\;y=1,\;L=\frac12(\hat y-y)^2$
- Forward: $z=1.1$, $\hat y=0.7503$, $L=0.0312$
- $\frac{\partial L}{\partial\hat y}=0.7503-1=-0.2497$
- $\frac{\partial\hat y}{\partial z}=0.7503\times0.2497=0.1873$
- $\frac{\partial L}{\partial z}=-0.2497\times0.1873=-0.0468$
- $\frac{\partial L}{\partial w}=-0.0468\times2=-0.0936$, $\;\frac{\partial L}{\partial b}=-0.0468$
- With $\eta=0.1$: $w=0.50936$, $b=0.10468$. The new loss is about 0.0301, which is lower.
:::
:::fix Two small rounding slips on slide 34
$0.7503\times0.2497$ is 0.1873, not 0.1876. After the update, $z=1.1234$ gives $\hat y=0.7546$ and a loss of 0.0301, so the slide’s 0.7549 and 0.0302 are very close but rounded.
:::
@cards
Gradient through an add node? :: Copied unchanged to both inputs.
Gradient through a multiply node? :: Each input gets gradient × the **other** input.
What gradient does the final node start with? :: 1, because $\partial L/\partial L=1$.
@quiz
? f = a × b, a = 2, b = −3. What is ∂f/∂a?
- 2
+ −3
- 1
> For multiplication, the slope for a is b.

## optimizers | Optimizers: Momentum to Adam
@source Unit 2 slides 36–39; Deep Learning PDF page 58; practice questions 9–10.
:::idea
Plain gradient descent only looks at the slope right now. Better optimizers **remember past slopes** or **give each weight its own step size**.
:::
### Momentum
Remembers the direction of earlier steps, like a heavy ball rolling down.
$$v_t=\beta v_{t-1}+(1-\beta)\nabla L,\qquad \theta_t=\theta_{t-1}-\eta v_t\qquad(\beta=0.9)$$
In a narrow ravine the left-right shaking cancels out, and the forward speed builds up. On a flat plateau the stored speed keeps it moving.

### AdaGrad
Gives each weight its own step. Weights that often get big gradients take smaller steps.
$$G_t=G_{t-1}+g_t^2,\qquad \theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{G_t}}\,g_t$$
Problem: $G_t$ only grows. So the steps become ==smaller and smaller until learning stops==.

### RMSProp
Fixes AdaGrad by slowly forgetting old gradients.
$$s_t=\beta s_{t-1}+(1-\beta)g_t^2,\qquad \theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{s_t+\epsilon}}\,g_t$$

### Adam
Adam = ==Momentum + RMSProp==. It is a common first choice.
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$
Usual values: $\beta_1=0.9,\;\beta_2=0.999,\;\epsilon=10^{-8}$. The hats fix the fact that $m$ and $v$ start at 0 and are too small at first.

{{lab:optimizers}}

| Optimizer | Remembers | Fixes |
|---|---|---|
| SGD | Nothing | – |
| Momentum | Average gradient | Zig-zag, slow plateaus |
| AdaGrad | Sum of squared gradients | Rare features learn too slowly |
| RMSProp | Recent squared gradients | AdaGrad stopping early |
| Adam | Both averages | Combines Momentum and RMSProp |
@cards
What is the idea of momentum? :: Like a heavy ball: it keeps the average direction of past gradients. Less zig-zag, more speed.
Why does AdaGrad stop learning early? :: It adds up all squared gradients forever, so the step size keeps shrinking toward 0.
How does RMSProp fix AdaGrad? :: It uses a **moving average** of squared gradients, so old ones are forgotten.
Adam = ? :: Momentum + RMSProp (with bias correction).
Usual values for Adam? :: $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$
@quiz
? Which optimizer’s step size can only shrink?
+ AdaGrad
- RMSProp
- Momentum
> Its sum of squared gradients never gets smaller.
? In a narrow ravine, momentum helps because…
- it raises the learning rate
+ side-to-side gradients cancel and forward gradients add up
- it removes the bias
> Averaging cancels directions that keep changing sign.

## init | Weight initialization and batch normalization
@source Unit 2 slides 40–43. The exact Xavier and He formulas are not in your files; they are marked below.
:::idea
Where the weights **start** matters a lot. A bad start can kill the signal before training even begins.
:::
- **Too small:** signals shrink at each layer, and gradients vanish.
- **Too large:** signals grow at each layer, and gradients explode.
- **All the same (all 0 or all 1):** every neuron in a layer learns the same thing. This is the ==symmetry problem==.

The goal: keep the spread (variance) of the signals about the same in every layer.

{{lab:init}}

| Method | Idea | Best with |
|---|---|---|
| Zeros, ones, constant | No randomness | Not recommended |
| Uniform or normal | Random numbers | Small, shallow networks |
| Xavier (Glorot) | Scaled by inputs **and** outputs of the layer | Sigmoid, tanh |
| He | Scaled by the number of inputs | ReLU |
| LeCun | Scaled by the number of inputs | Sigmoid, tanh |
| Identity matrix | Passes the signal unchanged | Some RNNs |

:::extra
Variance of the weights: Xavier $\frac{2}{n_{in}+n_{out}}$, He $\frac{2}{n_{in}}$, LeCun $\frac{1}{n_{in}}$.
:::

### Batch normalization
During training the inputs of each layer keep changing, because the layers before it keep changing. This is called **internal covariate shift**. Batch norm brings each layer’s values back to a standard range:
1. Mean: $\mu=\frac1m\sum x$
2. Variance: $\sigma^2=\frac1m\sum(x-\mu)^2$
3. Normalize: $\hat x=\dfrac{x-\mu}{\sqrt{\sigma^2+\epsilon}}$
4. Scale and shift: $y=\gamma\hat x+\beta$, where $\gamma$ and $\beta$ are **learned**

Benefits: faster and more stable training, and you can use a higher learning rate.
@cards
Why can’t all weights start at zero? :: All neurons in a layer would get the same updates and stay identical (symmetry problem).
Xavier or He for ReLU? :: **He** for ReLU. **Xavier** for sigmoid and tanh.
Four steps of batch normalization? :: Mean, variance, normalize, then scale and shift with $\gamma$ and $\beta$.
What problem does batch norm reduce? :: Internal covariate shift: the inputs of each layer keep changing during training.
@quiz
? You use ReLU in a deep network. Which start is best?
- All zeros
+ He
- All ones
> He initialization is made for ReLU.

## regularization | Overfitting and regularization
@source Unit 1 slides 38–45; Unit 1 and 2 notes, section 1.5; practice questions 11–12.
:::idea
**Overfitting** is learning the answers by heart instead of understanding. The model is great on training data and bad on new data. **Regularization** stops it from memorizing.
:::
| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| Training error | High | Low | Very low |
| Test error | High | Low | High |
| Reason | Model too simple | – | Model too complex or too little data |
| In exam terms | Did not study | Understood the topic | Memorized last year’s paper |

{{lab:overfit}}

### L2 (Ridge, weight decay)
Add the squared weights to the loss:
$$L_{total}=L_0+\frac{\lambda}{2m}\sum w^2\quad\Rightarrow\quad\frac{\partial L_{total}}{\partial w}=\frac{\partial L_0}{\partial w}+\frac{\lambda}{m}w$$
Put this into gradient descent:
$$w_{new}=\Big(1-\frac{\eta\lambda}{m}\Big)w_{old}-\eta\frac{\partial L_0}{\partial w}$$
The factor $\left(1-\frac{\eta\lambda}{m}\right)$ is a little less than 1, so each step ==shrinks the weight==. That is why it is called **weight decay**.

### L1 (Lasso)
$$L_{total}=L_0+\frac{\lambda}{m}\sum\lvert w\rvert\quad\Rightarrow\quad w_{new}=w_{old}-\eta\frac{\partial L_0}{\partial w}-\frac{\eta\lambda}{m}\,\text{sign}(w_{old})$$
L1 takes away the same amount from every weight, so small weights reach **exactly zero**. It selects features for you.

### Dropout
In each training step, switch off each neuron with probability $p$. The network cannot depend on any one neuron.

**Inverted dropout** also scales the neurons that stay on:
$$a_{drop}=\frac{a\odot m}{1-p},\qquad m\sim\text{Bernoulli}(1-p)$$
Why divide by $1-p$? The average stays the same: $E[a_{drop}]=\frac{(1-p)\,a}{1-p}=a$. So at test time you simply ==turn dropout off==.

{{lab:regular}}

### More ways to fight overfitting
- **Early stopping:** stop when the validation loss starts to rise.
- **Data augmentation:** make more examples by flipping, rotating or cropping pictures.
- **More data**, or a smaller model.

| | L1 | L2 |
|---|---|---|
| Penalty | $\lambda\sum\lvert w\rvert$ | $\lambda\sum w^2$ |
| Pull on weights | Same for all | Stronger on big weights |
| Exactly zero weights? | Yes (sparse) | No |
| Use when | Many useless features | All features matter |

:::work Worked example (slides 43–45)
$x_1=75$, $w_1=4$, $\eta=0.01$, $\lambda=0.01$, error $=1$.
- No regularization: $4+0.75=4.75$
- L2: $4+0.75-0.01(2\times0.01\times4)=4.7492$
- L1: $4+0.75-0.01(0.01\times1)=4.7499$
:::
:::trap
The slides use $\lambda\sum w^2$ (gradient $2\lambda w$). The notes use $\frac{\lambda}{2m}\sum w^2$ (gradient $\frac{\lambda}{m}w$). Both are right. Only the size of λ differs. In the exam, state which form you use.
:::
:::work Practice question 12
100 neurons, $p=0.2$. On average $100\times0.8=80$ neurons are active in each training step. Dropout is not used in testing.
:::
@cards
How do you spot overfitting? :: Training loss is low, but validation loss is high or rising.
L2 update rule? :: $w_{new}=\left(1-\frac{\eta\lambda}{m}\right)w_{old}-\eta\frac{\partial L_0}{\partial w}$
Why is L2 called weight decay? :: Each update multiplies the weight by a number slightly below 1, so it decays.
Which one makes weights exactly zero, L1 or L2? :: **L1**. It gives sparse weights and selects features.
What does inverted dropout do? :: It divides active outputs by $(1-p)$ in training, so the average stays the same and nothing changes at test time.
What is early stopping? :: Stop training when the validation loss starts to go up.
@quiz
? Training accuracy 99%, test accuracy 70%. What is this?
- Underfitting
+ Overfitting
- Good fit
> A big gap between training and test means memorizing.
? Is dropout used at test time?
- Yes, with the same p
+ No
- Yes, with p = 1
> At test time all neurons are on.
? λ is set far too high. What happens?
+ Underfitting
- Overfitting
- Nothing
> The weights are forced too small, so the model cannot fit the data.

## metrics | Accuracy, precision, recall, F1 and AUC
@source Deep Learning PDF pages 26–27; Unit 5 notes, sections 1.1.9 and 1.4.2.
:::idea
Accuracy asks “how many answers are right?”. That is not enough. We also need to know **which kind of mistakes** the model makes.
:::
Every yes/no answer is one of four cases:

| | Model says yes | Model says no |
|---|---|---|
| **Really yes** | True Positive (TP) | False Negative (FN), missed |
| **Really no** | False Positive (FP), false alarm | True Negative (TN) |

$$\text{Accuracy}=\frac{TP+TN}{\text{all}}\qquad\text{Precision}=\frac{TP}{TP+FP}\qquad\text{Recall}=\frac{TP}{TP+FN}$$
$$F_1=\frac{2PR}{P+R}\qquad\text{Specificity}=\frac{TN}{TN+FP}$$
- **Precision:** when it says yes, can I trust it?
- **Recall:** how many of the real yes cases did it find?
- **F1:** one number for both. It is high only when both are high.
- **ROC curve:** recall against false positive rate, for every threshold.
- **AUC:** the area under the ROC curve. It is the chance that a random positive gets a higher score than a random negative. 1 is perfect. 0.5 is guessing.

{{lab:metrics}}

:::like
A fishing net. **Recall** = how many of the fish in the lake you caught. **Precision** = how much of what is in your net is fish and not rubbish.
:::
### Precision or recall?
- Disease screening: missing a sick person is dangerous, so ==recall== matters more.
- Spam filter: throwing away a real email is bad, so ==precision== matters more.

:::work Worked example (Deep Learning PDF, page 27)
TP = 90, FP = 60, FN = 10, TN = 840.
- Accuracy $=930/1000=0.93$
- Precision $=90/150=0.60$
- Recall $=90/100=0.90$
- Specificity $=840/900=0.933$
- $F_1=\frac{2(0.6)(0.9)}{1.5}=0.72$

Accuracy looks great, but 4 out of 10 alarms are false.
:::
:::trap
If only 1% of people are sick, a model that always says “healthy” has 99% accuracy and finds nobody. For unbalanced data, never report accuracy alone.
:::
@cards
Precision formula and meaning? :: $\frac{TP}{TP+FP}$. When the model says yes, how often is it right?
Recall formula and meaning? :: $\frac{TP}{TP+FN}$. Of all real yes cases, how many did it find?
F1 formula? :: $\frac{2PR}{P+R}$
What does AUC = 0.5 mean? :: The model is no better than guessing.
Cancer screening: precision or recall? :: **Recall**. Missing a sick person is the worse mistake.
When is accuracy misleading? :: When classes are unbalanced, for example 99% healthy and 1% sick.
@quiz
? TP = 8, FP = 2, FN = 8. What is the recall?
- 0.8
+ 0.5
- 0.62
> 8 / (8 + 8) = 0.5. Precision would be 0.8.
? You lower the threshold. What usually happens?
+ Recall goes up, precision goes down
- Both go up
- Recall goes down
> More cases are called yes, so you miss fewer but get more false alarms.

## tuning | Hyperparameter tuning
@source Deep Learning PDF pages 20 and 58–59; Unit 2 slides 33 and 40; Unit 1 slides 38 and 47.
:::idea
**Parameters** (weights and biases) are learned by the network. **Hyperparameters** are the settings ==you== choose before training, such as the learning rate or the number of layers.
:::
| Setting | Too low | Too high |
|---|---|---|
| Learning rate | Very slow | Loss jumps or explodes |
| Batch size | Noisy steps | Smooth, but fewer updates and more memory |
| Epochs | Underfitting | Overfitting |
| Hidden layers | Too simple | Harder to train, gradients vanish or explode |
| Neurons per layer | Underfitting | Overfitting |
| Dropout rate | Little protection | Underfitting |
| L2 strength λ | Little protection | Underfitting |

This lab trains a **real** network. Start with the seven situations:

{{lab:tuning}}

### How to read the curves
- Both losses high: **underfitting**. Use a bigger model or train longer.
- Both low and close: **good fit**.
- Training low, validation rising: **overfitting**. Regularize or stop earlier.
- Loss jumps up and down: learning rate **too high**.
- Loss falls like a snail: learning rate **too low**.
- First layers get tiny gradients: **vanishing**. Use ReLU, better initialization, batch norm, fewer layers.
- Loss becomes huge: **exploding**. Lower the learning rate, use smaller starting weights, clip gradients.

### A good order to tune
1. Learning rate first. Try 0.1, 0.01, 0.001.
2. Then the size of the network.
3. Then regularization, only if it overfits.
4. Change ==one thing at a time==.

### Rules for a fair test
- **Training data:** the network learns from it. **Validation data:** you choose settings with it. **Test data:** used once, at the very end.
- **K-fold cross-validation:** split the data into $k$ parts. Train on $k-1$ parts and check on the last. Repeat $k$ times and take the average.
- Comparing optimizers is only fair if each one gets its own good learning rate.

:::exam
Example from your PDF: if training loss keeps falling but validation loss rises after epoch 12, the best model is the one from **epoch 12**. That is early stopping.
:::
@cards
Parameter or hyperparameter: learning rate? :: Hyperparameter. You choose it. Weights and biases are parameters.
Which hyperparameter should you tune first? :: The **learning rate**.
Both training and validation loss are high. What is it? :: Underfitting.
What is validation data for? :: To choose settings and to know when to stop. The test data is used only once, at the end.
What is k-fold cross-validation? :: Split data into $k$ parts, each part is used once for checking, then average the $k$ scores.
Two fixes for vanishing gradients? :: ReLU instead of sigmoid, better initialization, batch norm, skip connections (any two).
@quiz
? Validation loss was lowest at epoch 12 and has risen since. Training loss still falls. Which model do you keep?
- The last one
+ The one from epoch 12
- The one from epoch 1
> After epoch 12 it only memorized the training data.
? Which of these is NOT a hyperparameter?
- Batch size
+ The weight w₁.₃
- Dropout rate
> Weights are learned, so they are parameters.

## handson1 | Unit 1 hands-on work
@source Syllabus, Unit 1 hands-on list; Unit 1 and 2 notes, section 1.7; Unit 1 slide 16.
Your syllabus has four practicals. Each one has a matching lab here, so you can see the result before you write the code.

### 1. Simple MLP: forward pass and loss
```python
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))

x = np.array([0.50, 0.80]);  y = 0.85
W1 = np.array([[0.15, 0.40],     # weights into h1
               [0.25, 0.35]])    # weights into h2
b1 = np.array([0.20, 0.10])
W2 = np.array([0.45, 0.75]);  b2 = 0.30

h = sigmoid(W1 @ x + b1)          # [0.6445 0.6236]
y_hat = sigmoid(W2 @ h + b2)      # 0.7423

mse = (y - y_hat) ** 2
bce = -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
print(y_hat, mse, bce)
```
See it move: [Inside one neuron](#/lab/neuron)

### 2. Backpropagation for a 2-2-1 network
Continue the code above:
```python
lr = 0.8
d5 = -(y - y_hat) * y_hat * (1 - y_hat)   # output error
d_h = h * (1 - h) * W2 * d5               # hidden errors, with OLD W2

W2 = W2 - lr * d5 * h          # [0.4606 0.7603]
b2 = b2 - lr * d5              # 0.3165
W1 = W1 - lr * np.outer(d_h, x)
b1 = b1 - lr * d_h
print(W2, b2, W1, b1)
```
See it move: [Backpropagation in 3D](#/lab/backprop)

### 3. SGD against Adam
```python
import torch, torch.nn as nn
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
Y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)

def train(name):
    torch.manual_seed(1)       # same start for a fair test
    net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = (torch.optim.SGD(net.parameters(), lr=0.5) if name == "SGD"
           else torch.optim.Adam(net.parameters(), lr=0.05))
    loss_fn = nn.BCEWithLogitsLoss();  log = []
    for epoch in range(300):
        loss = loss_fn(net(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        log.append(loss.item())
    return log

for name in ("SGD", "Adam"):
    print(name, train(name)[::60])
```
See it move: [Optimizer race](#/lab/optimizers) and [Tuning lab](#/lab/tuning)

### 4. MSE against MAE with outliers
```python
import numpy as np
x = np.linspace(0, 10, 20);  y = 2 * x + 1
y[18] = -20                               # one outlier

def fit(kind, steps=20000, lr=0.005):
    w = b = 0.0
    for _ in range(steps):
        e = w * x + b - y
        g = 2 * e if kind == "mse" else np.sign(e)
        w -= lr * np.mean(g * x);  b -= lr * np.mean(g)
    return round(w, 2), round(b, 2)

print("MSE:", fit("mse"), " MAE:", fit("mae"), " true: (2, 1)")
```
You will see that the MAE line stays near the true line and the MSE line is pulled away. See it move: [MSE against MAE](#/lab/outlier)
@cards
Name the four Unit 1 practicals. :: MLP forward pass + loss, backprop for 2-2-1, SGD against Adam, MSE against MAE.
