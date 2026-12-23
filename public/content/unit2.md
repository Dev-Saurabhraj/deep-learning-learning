# Deep Learning Architectures
Networks with a special shape: CNNs for pictures, RNNs and LSTMs for sequences, and autoencoders that compress data.

## cnn | Why pictures need CNNs
@source Unit 1 and 2 notes, section 2.1; Unit-2 PDF slides 2–6 and 29–33; Unit 2 slides 4–11.
:::idea
A CNN looks at a picture through a **small window** that slides over it. It uses the same few weights everywhere. So it needs far fewer weights and keeps the layout of the picture.
:::
A picture is a block of numbers: height × width × channels. Grayscale has 1 channel. Colour (RGB) has 3.

### Two reasons why MLPs fail on pictures
1. **Too many weights.** A 1000 × 1000 × 3 picture has 3,000,000 inputs. With only 1,000 hidden neurons that is ==3 billion weights==. It does not fit in memory and it overfits.
2. **The layout is lost.** An MLP flattens the picture into one long line. Pixels that were neighbours are now far apart.

:::work Compare the numbers (128 × 128 × 3 picture)
- MLP with 128 neurons: $49{,}152\times128=6{,}291{,}456$ weights in the first layer.
- CNN with 32 filters of 3 × 3: $3\times3\times3\times32=864$ weights + 32 biases.
:::

### Two ideas that make CNNs work
- **Local view:** each neuron looks only at a small area, called the **receptive field**.
- **Weight sharing:** the same filter is used at every position. An edge is an edge, wherever it is.

{{flow: Pixels | Edges | Textures | Shapes | Objects}}

### The usual pipeline
{{flow: Input | Conv + ReLU ~ find patterns | Pooling ~ make smaller | Conv + ReLU | Pooling | Flatten ~ one long line | Dense ~ decide | Softmax ~ probabilities}}

### Where CNNs are weak
- They can fail when the light or the angle changes.
- They do not really understand how objects relate to each other.
- **Adversarial attacks:** tiny changes to the pixels can fool them.
@cards
Two reasons MLPs fail on images? :: Too many weights, and flattening destroys the 2D layout.
What is weight sharing? :: The same filter (same weights) is used at every position of the picture.
What is the receptive field? :: The small area of the input that one neuron looks at.
Order of layers in a basic CNN? :: Conv, ReLU, Pool, (repeat), Flatten, Dense, Softmax.
@quiz
? How many inputs does a 32 × 32 RGB picture have?
- 1024
+ 3072
- 96
> 32 × 32 × 3 = 3072.

## conv | Kernels, feature maps, stride and padding
@source Unit 1 and 2 notes, sections 2.1.2–2.1.4 and Numerical 1; Unit 2 slides 12–17; Unit-2 PDF slides 6–11 and 17; practice questions 13, 14 and 16.
:::idea
A **kernel** (or filter) is a small grid of weights, for example 3 × 3. It slides over the picture. At each stop it multiplies, adds, and writes **one number**. All these numbers form the **feature map**.
:::
$$Y_{i,j}=\sum_{m}\sum_{n}X_{i+m,\,j+n}\cdot K_{m,n}+b$$

:::like
You search a big photo with a small transparent stencil. Where the photo matches the stencil well, you write a high number.
:::

{{lab:conv}}

- **Stride $S$:** how many pixels the window jumps. Stride 2 makes the output about half as wide.
- **Padding $P$:** a border of zeros around the picture.
  - **Valid:** $P=0$. The output shrinks.
  - **Same:** $P=\frac{K-1}{2}$ for odd $K$ and $S=1$. The output keeps its size.
- Why pad? Corner pixels are touched only once without padding, so their information is nearly lost.
- For a colour picture the filter is also 3 deep: $3\times3\times3$. ==One filter gives one feature map.== 16 filters give 16 maps.

### The size formula
$$W_{out}=\left\lfloor\frac{W_{in}-K+2P}{S}\right\rfloor+1$$

:::work Quick answers for the question bank
- **Q13:** 28 × 28, $K=3,S=1,P=0$: $\;(28-3)/1+1=26$, so **26 × 26**.
- **Q14:** 64 × 64, $K=5$, same size: $\;P=(5-1)/2=\mathbf{2}$.
- **Q16:** $(1-2)+(0-1)+(2-0)+1=-1-1+2+1=\mathbf{1}$.
:::

### What do filters find?
Draw something and look at the feature maps:

{{lab:features}}

:::extra Dilation (from your formula sheet)
A dilated kernel has gaps between its cells. With dilation $d$, replace $K$ by $K+(K-1)(d-1)$ in the size formula. With $d=1$ it is the normal formula.
:::
:::exam
The four CNN hyperparameters are **kernel size, number of filters, stride and padding**.
:::
@cards
What is a feature map? :: The output grid you get when one kernel slides over the input.
Output size formula? :: $\left\lfloor\frac{W-K+2P}{S}\right\rfloor+1$
Same padding formula? :: $P=\frac{K-1}{2}$ (odd $K$, stride 1)
What does stride 2 do? :: The window jumps 2 pixels, so the output is about half the size.
How many feature maps do 16 filters make? :: 16. One filter gives one map.
@quiz
? Input 32 × 32, kernel 3, stride 1, padding 1. Output size?
- 30 × 30
+ 32 × 32
- 34 × 34
> (32 − 3 + 2)/1 + 1 = 32. This is same padding.
? A filter for an RGB picture with a 5 × 5 kernel has how many weights?
- 25
+ 75
- 5
> 5 × 5 × 3 = 75, because the filter is as deep as the input.

## pooling | Pooling and flatten
@source Unit 1 and 2 notes, figure 2.3; Unit 2 slides 18–19; Unit-2 PDF slides 12–15; practice questions 17–18.
:::idea
Pooling makes the feature map **smaller** by keeping one number from each small window. There is nothing to learn here.
:::
- **Max pooling:** keeps the biggest value. It keeps strong signals such as edges. It is the most common choice.
- **Average pooling:** takes the average. It smooths.

{{lab:pool}}

### Why pool?
1. Less data, so faster.
2. Fewer weights in the dense layers later, so less overfitting.
3. If the object moves a little, the result stays almost the same (**translation invariance**).

The number of channels does not change. Trainable parameters: ==0==.

### Flatten
Dense layers need a line of numbers, not a block. Flatten turns $H\times W\times C$ into one vector of length $H\cdot W\cdot C$. Parameters: 0.

:::work Practice questions 17 and 18
- Window $\begin{bmatrix}4&8\\2&6\end{bmatrix}$: max = **8**, average = 20/4 = **5**.
- $7\times7\times64=\mathbf{3136}$ values after flatten. A dense layer with 10 neurons then has 31,360 weights + 10 biases = **31,370**.
:::
@cards
Max pooling or average pooling: which keeps edges? :: Max pooling. It keeps the strongest signal.
How many trainable parameters does pooling have? :: 0
What does flatten do? :: Turns $H\times W\times C$ into a vector of length $H\cdot W\cdot C$.
Does pooling change the number of channels? :: No. Only height and width.
@quiz
? 2 × 2 max pooling with stride 2 on a 16 × 16 × 32 block gives…
+ 8 × 8 × 32
- 8 × 8 × 16
- 16 × 16 × 16
> Height and width halve. Channels stay.

## cnnparams | Counting shapes and parameters
@source Unit 1 and 2 notes, Numericals 2 and 3; mock problem 2; practice question 15; Unit 2 slide 12; sample paper question 2a.
:::idea
Go layer by layer. For each layer write **the output shape** and **the number of parameters**. Only Conv and Dense layers have parameters.
:::
| Layer | Output shape | Parameters |
|---|---|---|
| Conv2D | size formula, channels = filters | $[(K\times K\times C_{in})+1]\times C_{out}$ |
| Pooling | size formula with the window size | 0 |
| Flatten | $H\cdot W\cdot C$ | 0 |
| Dense | number of neurons | $(N_{in}\times N_{out})+N_{out}$ |

The +1 is the bias of each filter.

{{lab:cnn3d n2}}

:::work Full solution: Numerical 2 (question 2a of the sample paper)
| Layer | Shape | Parameters |
|---|---|---|
| Input | 32 × 32 × 3 | 0 |
| Conv 16, 3×3, S=1, P=1 | 32 × 32 × 16 | (27+1)×16 = 448 |
| MaxPool 2×2 | 16 × 16 × 16 | 0 |
| Conv 32, 3×3, S=1, P=0 | 14 × 14 × 32 | (144+1)×32 = 4,640 |
| MaxPool 2×2 | 7 × 7 × 32 | 0 |
| Flatten | 1,568 | 0 |
| Dense 64 | 64 | 1,568×64 + 64 = 100,416 |
| Dense 10 | 10 | 64×10 + 10 = 650 |
| **Total** | | **106,154** |
:::
:::work Practice question 15
Input 32 × 32 × 3, 16 filters of 3 × 3. Weights: $3\times3\times3\times16=432$. Biases: 16. Total: **448**.
:::
:::trap
The parameters of a conv layer do **not** depend on the picture size. They depend only on kernel size, input channels and filters. Also, do not forget that the filter is as deep as its input.
:::

### A tiny CNN by hand (slide 12)
Input 5 × 5 with a vertical edge, kernel $\begin{bmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{bmatrix}$:
{{flow: 5×5 input | Feature map ~ every row is 0, 3, 3 | Max pool 2×2, S=1 ~ 3 3 / 3 3 | Flatten ~ 3, 3, 3, 3 | Dense ~ 6 and −2.4 | Softmax ~ 0.9998 and 0.0002}}
:::fix Softmax on slide 12
$e^{6}/(e^{6}+e^{-2.4})=0.99978$. So the second class gets about 0.02%, not 0.001%.
:::

### LeNet-5
The first famous CNN (Yann LeCun, 1989), made to read handwritten digits on post.
{{flow: 28×28 | Conv 6 | Pool | Conv 16 ~ 10×10×16 | Pool ~ 5×5×16 | Conv 120 ~ 1×1×120 | Dense 84 | 10 digits}}
:::fix LeNet first layer
The slide says C1 gives 24 × 24 × 6 and then pooling gives 14 × 14 × 6. Half of 24 is 12, so these do not fit together. With padding 2, C1 gives **28 × 28 × 6** and pooling gives 14 × 14 × 6. The lab uses this version.
:::
@cards
Parameters of a Conv2D layer? :: $[(K_h\times K_w\times C_{in})+1]\times C_{out}$
Parameters of a dense layer? :: $N_{in}\times N_{out}+N_{out}$
Conv: 3×3, input 3 channels, 16 filters. Parameters? :: $(27+1)\times16=448$
Which layers have 0 parameters? :: Pooling, Flatten, and activation layers like ReLU.
Total parameters in Numerical 2? :: 106,154
@quiz
? A conv layer has 32 filters of 3 × 3 and gets 16 channels. Parameters?
- 320
+ 4,640
- 4,608
> (3×3×16 + 1) × 32 = 145 × 32 = 4,640. Without biases it would be 4,608.
? You double the picture size. What happens to the parameters of the conv layers?
- They double
- They become 4 times larger
+ Nothing
> Conv parameters do not depend on picture size. The first dense layer after flatten would grow.

## transfer | Transfer learning
@source Unit 1 and 2 notes, sections 2.3.1–2.3.3; Unit 2 slides 25–32; Unit-2 PDF slides 22–24; practice question 19; sample paper question 2b.
:::idea
Do not start from zero. Take a network that already learned from millions of pictures and **adapt it to your small task**.
:::
:::like
If you can ride a bicycle, you learn a scooter quickly. You already know how to balance.
:::
Why does it work? Early layers learn things that are useful for ==every== picture:
- **Layers 1–2:** edges and colours
- **Layers 3–4:** textures and corners
- **Layers 5+:** parts such as eyes and wheels
- **Head:** the final 1000 ImageNet classes. We remove this and add our own.

### Two strategies
| | A. Fixed feature extractor | B. Fine-tuning |
|---|---|---|
| Pretrained layers | All **frozen** | Top layers (or all) **unfrozen** |
| What trains | Only the new head | New head + unfrozen layers |
| Learning rate | Normal | Very small: $10^{-4}$ or $10^{-5}$ |
| Data | Small, similar to ImageNet | Larger, or less similar |
| Risk | May not fit unusual pictures | Overfitting, forgetting |

**Freeze** means the weights do not change (`requires_grad = False` in PyTorch, `trainable = False` in Keras).

**Catastrophic forgetting:** a large learning rate destroys the useful pretrained weights. That is why fine-tuning uses a very small one.

{{lab:transfer}}

### Steps
1. Choose a pretrained model, such as ResNet-50.
2. Remove the old head and freeze the base.
3. Add a new head for your classes.
4. Train the head.
5. If needed, unfreeze the top layers and train with a very small learning rate.

```python
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models

base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False                      # freeze

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),  # two classes
])
model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
```
:::exam 200 MRI scans, two classes, ResNet-50
Start with the **fixed feature extractor**: freeze the base and train a small new head. With 200 scans, training 25 million weights would overfit. Add data augmentation and dropout. MRI scans look different from ImageNet, so if the result is weak, carefully unfreeze **only the last block** with $\eta\approx10^{-5}$ and check on validation data. Then explain the skip connection (next topic).
:::
@cards
What is transfer learning? :: Reusing a model trained on a big dataset as the starting point for a new, smaller task.
What does “freeze” mean? :: The weights of that layer do not change during training.
Why remove the last layer of a pretrained network? :: It outputs the old classes (1000 ImageNet classes). We need our own classes.
Feature extraction or fine-tuning? :: Extraction trains only the new head. Fine-tuning also trains some or all old layers with a tiny learning rate.
What is catastrophic forgetting? :: Large updates destroy the useful pretrained weights.
@quiz
? You have 200 similar-looking photos. What do you do first?
+ Freeze the base and train only the new head
- Unfreeze everything with a large learning rate
- Train ResNet-50 from zero
> With little data, train as few weights as possible.

## backbones | VGG-16, ResNet-50 and MobileNetV2
@source Unit 1 and 2 notes, section 2.3.4; practice question 20.
:::idea
Three famous pretrained networks. **VGG** is simple but heavy. **ResNet** is deep thanks to shortcuts. **MobileNet** is small enough for phones.
:::
### VGG-16 (2014)
- 16 layers with weights = ==13 conv + 3 dense==.
- Uses only small 3 × 3 filters. Three of them together see a 7 × 7 area, with fewer weights ($27C^2$ instead of $49C^2$) and more ReLUs.
- Problem: about 138 million parameters, most of them in the dense layers.

### ResNet-50 (2015)
- 50 layers = $1+(16\times3)+1$.
- Won ImageNet 2015 with 3.57% top-5 error. About 25.6 million parameters.
- **Skip connection:** the input jumps over the layers and is added at the end:
$$H(x)=F(x)+x$$
Why this helps, in one line of maths:
$$\frac{\partial E}{\partial x}=\frac{\partial E}{\partial H}\left(\frac{\partial F}{\partial x}+1\right)$$
Even if $\frac{\partial F}{\partial x}$ is almost 0, the ==+1 keeps the gradient alive==.

{{lab:residual}}

- **Bottleneck block:** 1 × 1 conv makes channels fewer (256 → 64), 3 × 3 conv works on the small block, 1 × 1 conv brings them back (64 → 256).
- **Global average pooling** replaces the heavy dense layers.

### MobileNetV2 (2018)
- Made for phones. Only about 3.4 million parameters.
- **Depthwise separable convolution:** split one conv into two cheap steps:
  1. Depthwise: one 3 × 3 filter for each channel.
  2. Pointwise: 1 × 1 filters mix the channels.
- Cost compared with a normal conv: $\frac{1}{D_{out}}+\frac{1}{K^2}\approx\frac19$.
- **Inverted residual:** first make channels wider (× 6), then filter, then make them narrow again. The skip connects the narrow ends. The last 1 × 1 has no ReLU, so no information is lost.

| | VGG-16 | ResNet-50 | MobileNetV2 |
|---|---|---|---|
| Parameters | 138 M | 25.6 M | 3.4 M |
| Main idea | Many 3×3 filters | Skip connections | Depthwise separable conv |
| Good for | Simple baseline | Strong general use | Phones |
@cards
What does 16 mean in VGG-16? :: 16 layers with weights: 13 conv + 3 dense.
What does 50 mean in ResNet-50? :: 50 weight layers: $1+16\times3+1$.
Formula of a residual block? :: $H(x)=F(x)+x$
Why do skip connections stop vanishing gradients? :: The derivative is $F'(x)+1$. The +1 always lets the gradient pass.
How does MobileNet save work? :: Depthwise + pointwise convolution. About 1/9 of the cost for 3×3 kernels.
@quiz
? Which network would you choose for a phone app?
- VGG-16
+ MobileNetV2
- ResNet-50
> It has only about 3.4 million parameters.

## rnn | Recurrent neural networks
@source Unit 1 and 2 notes, section 2.4; Unit 3 slides 6–13; Unit-2 PDF slides 34–40; practice questions 21–22.
:::idea
An RNN reads a sequence **one step at a time and keeps a memory**. The memory, called the hidden state, goes into the next step.
:::
:::like
You read a sentence word by word. You do not forget the first words when you read the last one, because you carry the meaning along.
:::
### Why MLPs fail on text
1. They need a fixed input size, but sentences have different lengths.
2. They have no memory. They do not know the order: “dog bites man” and “man bites dog” would look the same.

### The formula
$$h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b_h),\qquad \hat y_t=\text{softmax}(W_{hy}h_t+b_y)$$
- $x_t$: the word now. $h_{t-1}$: the old memory. $h_t$: the new memory.
- ==The same weights are used at every step.== This is parameter sharing over time.

{{lab:rnn}}

### Types of sequence tasks
| Type | Example |
|---|---|
| One to one | Classify one picture |
| One to many | Picture → caption |
| Many to one | Review → positive or negative |
| Many to many (same length) | A grammar tag for each word |
| Many to many (different length) | Translation, English → Hindi |

### The big problem
RNNs learn with **backpropagation through time (BPTT)**. The gradient is multiplied again and again, once for each step:
- Factor below 1: it **vanishes**. $0.8^{50}\approx1.4\times10^{-5}$. Early words are forgotten.
- Factor above 1: it **explodes**. $1.5^{10}\approx57.7$. Fix: **gradient clipping** (cut the gradient at a maximum).

:::work Example from the slides
“I hate this movie but the ending is good”, $W=0.5$, $U=0.8$. After “hate” the memory is −0.355. Two steps later it is only −0.056. The network has almost forgotten “hate”.
:::
@cards
What is the hidden state? :: The memory of an RNN. It carries information from earlier steps.
RNN formula? :: $h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$
Are the weights different for each word? :: No. The same weights are shared by all time steps.
Why do RNNs forget early words? :: Vanishing gradient: many factors below 1 are multiplied during BPTT.
How do you fix exploding gradients? :: Gradient clipping.
Sentiment analysis is which type? :: Many to one.
@quiz
? Image captioning is…
+ one to many
- many to one
- one to one
> One picture goes in, many words come out.
? Which fix is for exploding gradients?
- Longer sequences
+ Gradient clipping
- Sigmoid activation
> Clipping limits the size of the gradient.

## lstm | LSTM: memory with gates
@source Unit 1 and 2 notes, section 2.4.5; Unit 3 slides 14–19; Unit-2 PDF slides 41–51; practice question 23; sample paper question 2c.
:::idea
An LSTM has a **separate long-term memory** (the cell state) and three **gates** that decide what to forget, what to add, and what to show.
:::
:::like
A notebook. The forget gate is your eraser. The input gate decides what you write down. The output gate decides which part you read out when someone asks.
:::
### The gates
Each gate is a sigmoid, so it gives a number between 0 (closed) and 1 (open).

1. **Forget gate:** what to keep from the old memory.
$$f_t=\sigma(W_f[h_{t-1},x_t]+b_f)$$
2. **Input gate and new information:** what to add.
$$i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\qquad \tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c)$$
3. **Update the cell state:**
$$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$$
4. **Output gate:** what to show.
$$o_t=\sigma(W_o[h_{t-1},x_t]+b_o),\qquad h_t=o_t\odot\tanh(c_t)$$
$\odot$ means multiply element by element.

{{lab:lstm}}

### Why does it remember better?
Look at the update: old memory **plus** new information. It is an ==addition, not a repeated multiplication==. If the forget gate is near 1, the gradient flows back almost unchanged. So the vanishing gradient problem is much smaller.

:::work Small example
$c_{t-1}=10$ and $f_t=0.8$. The cell keeps $0.8\times10=8$, which is 80% of the old memory.
:::
### RNN, LSTM and GRU
| | RNN | LSTM | GRU |
|---|---|---|---|
| Memory | Hidden state only | Cell state + hidden state | Hidden state only |
| Gates | None | Forget, input, output | Reset, update |
| Long sentences | Weak | Strong | Good |
| Speed | Fast | Slowest | Faster than LSTM |
| Use | Short, simple sequences | Translation, speech | Phones, real-time apps |

:::exam LSTM answer in 5 parts
1. Problem of RNN (short memory). 2. Diagram of the cell. 3. The gate equations. 4. One line for each gate. 5. “The additive cell state lets gradients flow, so long-term memory is kept.”
:::
:::trap
Why sigmoid in the gates and not ReLU? A gate must be between 0 and 1, like a tap from closed to open. ReLU can give 5 or 100, which has no meaning for a gate. Also: LSTM reduces **vanishing** gradients. **Exploding** gradients still need clipping.
:::
@cards
Three gates of an LSTM? :: Forget, input, output.
Cell state update? :: $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$
Which gate throws information away? :: The forget gate. 0 = forget, 1 = keep.
Why do gates use sigmoid? :: It gives values between 0 and 1, like how far a tap is open.
Why does an LSTM remember longer than an RNN? :: The cell state is updated by **addition**, so gradients do not shrink at every step.
Hidden state formula? :: $h_t=o_t\odot\tanh(c_t)$
How is a GRU different? :: Two gates (reset, update) and no separate cell state. Fewer weights, faster.
@quiz
? f = 1 and i = 0. What happens to the cell state?
+ It stays exactly the same
- It becomes 0
- It doubles
> c = 1 × old + 0 × new = old.
? What is the long-term memory of an LSTM?
- The hidden state
+ The cell state
- The output gate
> The cell state carries long-term memory.

## autoencoder | Autoencoders
@source Unit 1 and 2 notes, sections 2.3.5 and 2.5; formula sheet part 6; practice questions 24–25.
:::idea
An autoencoder learns to **copy its input through a narrow door**. To get through, it must keep only the important information.
:::
{{flow: Input x | Encoder ~ squeeze | Code z ~ the bottleneck | Decoder ~ rebuild | Output x̂ ≈ x}}
- It needs **no labels**. The input is also the target.
- Loss: how different is the copy? $\;L=\lVert x-\hat x\rVert^2$ (MSE), or binary cross-entropy for pixels between 0 and 1.

:::like
You must describe a film in one short message, and a friend must retell the whole film from it. You will only write what matters.
:::

{{lab:autoencoder}}

### Two groups
- **Undercomplete** ($d\ll D$): the code is smaller than the input. It cannot just copy. With linear layers and MSE it finds the same space as **PCA**.
- **Overcomplete** ($d\ge D$): the code is as big or bigger. It could simply copy everything and learn nothing. So it ==needs an extra rule==.

### The variants
| Type | Extra rule | Loss | Use |
|---|---|---|---|
| Convolutional | Conv layers instead of dense | Reconstruction | Pictures |
| Denoising (DAE) | Input is noisy, target is clean | $\lVert x-g(f(\tilde x))\rVert^2$ | Remove noise |
| Sparse (SAE) | Only a few neurons may be active | $L_{rec}+\beta\sum_jKL(\rho\,\Vert\,\hat\rho_j)$ | Find clear features |
| Contractive | Small input change → small code change | $L_{rec}+\lambda\lVert J_f(x)\rVert_F^2$ | Stable codes |

- $\rho$ is the wanted average activity (for example 0.05) and $\hat\rho_j$ is the real one. KL measures how different they are: $\;\rho\ln\frac{\rho}{\hat\rho_j}+(1-\rho)\ln\frac{1-\rho}{1-\hat\rho_j}$.
- $J_f$ holds the slopes of the code with respect to the input. Small slopes mean a stable code.

:::trap
Two variants share the short name **CAE**: *convolutional* and *contractive*. Write the full name in the exam.
:::
@cards
Three parts of an autoencoder? :: Encoder, bottleneck code $z$, decoder.
Does an autoencoder need labels? :: No. The input itself is the target.
Undercomplete or overcomplete? :: Under: code smaller than input ($d\ll D$). Over: code equal or larger ($d\ge D$), needs regularization.
What does a denoising autoencoder do? :: Gets a noisy input and learns to rebuild the **clean** one.
What does a sparse autoencoder do? :: Allows only a few code neurons to be active (KL penalty).
What does a contractive autoencoder do? :: Punishes large slopes of the code, so small input changes barely change it.
@quiz
? What is the target of a denoising autoencoder?
- The noisy picture
+ The clean picture
- A class label
> It must remove the noise.
? Why is an overcomplete autoencoder without extra rules useless?
+ It can copy the input without learning anything
- It is too small
- It needs labels
> With enough space it can learn the identity function.

## handson2 | Unit 2 hands-on work
@source Syllabus, Unit 2 hands-on list; Unit 1 and 2 notes, section 2.6.
### 1. A basic CNN for MNIST
```python
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

data = datasets.MNIST(".", download=True, transform=transforms.ToTensor())
loader = DataLoader(data, batch_size=64, shuffle=True)

net = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 14 x 14
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 7 x 7
    nn.Flatten(), nn.Linear(32 * 7 * 7, 10))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()          # softmax is already inside

for x, y in loader:                      # one epoch
    loss = loss_fn(net(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
print("last loss", loss.item())
```
### 2. Look at the feature maps
```python
import matplotlib.pyplot as plt
maps = net[0](data[0][0].unsqueeze(0))[0].detach()
for i in range(8):
    plt.subplot(2, 4, i + 1); plt.imshow(maps[i], cmap="viridis"); plt.axis("off")
plt.show()
```
See it live: [Draw and see feature maps](#/lab/features)

### 3. Transfer learning
```python
from torchvision import models
net = models.resnet18(weights="IMAGENET1K_V1")
for p in net.parameters():
    p.requires_grad = False              # freeze the backbone
net.fc = nn.Linear(net.fc.in_features, 2)   # new head, trainable
opt = torch.optim.Adam(net.fc.parameters(), lr=1e-3)
```
### 4. LSTM for sentiment (IMDB)
{{flow: Sentence | Tokens | Embedding | LSTM | Last hidden state | Dense + sigmoid | Positive or negative}}
```python
class Sentiment(nn.Module):
    def __init__(self, vocab, dim=64, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
    def forward(self, x):
        _, (h, c) = self.lstm(self.emb(x))
        return self.out(h[-1])           # many to one
```
Swap `nn.LSTM` for `nn.RNN` to compare. `nn.RNN` returns only `h`, so write `_, h = self.rnn(...)`.

### 5. Denoising autoencoder
```python
enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 32))
dec = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 784), nn.Sigmoid())
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)

for x, _ in loader:                      # labels are not used
    noisy = (x + 0.3 * torch.randn_like(x)).clamp(0, 1)
    loss = nn.functional.mse_loss(dec(enc(noisy)), x.flatten(1))   # compare with CLEAN x
    opt.zero_grad(); loss.backward(); opt.step()
```
See it live: [Train an autoencoder](#/lab/autoencoder)
@cards
Why is there no softmax layer in the PyTorch CNN? :: `nn.CrossEntropyLoss` already includes softmax.
