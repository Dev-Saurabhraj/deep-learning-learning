# Transformers and Large Language Models
How attention works, how a Transformer is built, how BERT and GPT differ, and how a large language model is made.

## seq2seq | From sequences to attention
@source Unit 4 notes, sections 1.1–1.2; Unit 4 slides 4–24.
:::idea
An old translator reads the whole sentence, squeezes it into **one vector**, and then writes the translation from that vector. For long sentences, one vector is not enough. **Attention** lets it look back at every word.
:::
### Encoder and decoder
{{flow: “I love AI” | Encoder ~ reads | Context vector c ~ the summary | Decoder ~ writes | “J’aime AI”}}
- **Encoder:** an RNN or LSTM that reads the input. The last hidden state is the context vector $c$.
- **Decoder:** writes one word at a time. Each word depends on $c$ and on the words already written.

### Training and use are different
- **Teacher forcing (training):** the decoder gets the ==correct== previous word, even if it guessed wrong. This makes learning faster.
- **Inference (real use):** no correct answer exists. The decoder uses its own last word. It starts with `<BOS>` and stops at `<EOS>`.

### Four problems of the old way
1. **Bottleneck:** 5 words or 80 words, all must fit in one vector.
2. **Forgetting:** even LSTMs get weak after about 20–30 words.
3. **No focus:** every word counts the same. In “…brought up in Bengal, he is more comfortable in ___”, the word *Bengal* should matter most.
4. **Slow:** step 5 must wait for step 4. A GPU cannot work in parallel.

:::like
Old way: read a book once, close it, then write a summary from memory. Attention: write with the book open, and look at the right page for each sentence.
:::
### Attention in three steps
1. **Score:** compare the decoder state with every encoder state.
2. **Softmax:** turn scores into weights that add up to 1: $\;\alpha_{tj}=\frac{\exp(e_{tj})}{\sum_k\exp(e_{tk})}$
3. **Mix:** $\;c_t=\sum_j\alpha_{tj}h_j$. Every output word gets its ==own context vector==.

| | Bahdanau (additive) | Luong (multiplicative) |
|---|---|---|
| Score | $v_a^T\tanh(W_as_{t-1}+U_ah_j)$ | $h_t^T\bar h_s$ (dot) or $h_t^TW_a\bar h_s$ (general) |
| Uses decoder state | Previous, $s_{t-1}$ | Current, $h_t$ |
| Encoder | Reads both directions | One direction |
| Speed | Slower | Faster (matrix multiplication) |

**Global attention** looks at all words. **Local attention** looks only at a window around one position.
@cards
What is the bottleneck problem? :: The whole input must fit into one fixed-size context vector.
What is teacher forcing? :: In training, the decoder gets the correct previous word instead of its own guess.
Three steps of attention? :: Score, softmax, weighted sum.
Bahdanau or Luong: which is additive? :: **Bahdanau** is additive. **Luong** is multiplicative and faster.
Global or local attention? :: Global looks at all source words. Local looks at a small window.
@quiz
? Why are RNN translators hard to speed up on a GPU?
+ Each step must wait for the previous one
- They have too few weights
- They use softmax
> The hidden state of step t needs step t − 1.

## attention | Self-attention and the five attention types
@source Unit 4 notes, sections 1.3 and 1.5; Unit 4 slides 25–28; sample paper questions 4a and 4d.
:::idea
In self-attention **every word looks at all words in the same sentence** and decides which ones matter for its meaning.
:::
“The monkey ate that banana because **it** was too hungry.” What is “it”? Attention connects “it” with “monkey”. If the sentence ends with “too ripe”, it connects with “banana”.

### Query, Key, Value
:::like
A library. **Query**: what you are looking for. **Key**: the label on each book. **Value**: what is inside the book. You compare your query with all the labels and take most from the best matches.
:::
$$Q=XW^Q,\quad K=XW^K,\quad V=XW^V$$
$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

{{lab:attention}}

### The steps
1. $QK^T$: compare every query with every key.
2. Divide by $\sqrt{d_k}$.
3. Add a mask, if needed.
4. Softmax: each row adds up to 1.
5. Multiply by $V$.

:::exam Why divide by √dₖ?
With long vectors the dot products become very large. Then softmax gives almost 1 to one word and 0 to the rest. In that area the slope is almost zero, so gradients vanish. Dividing by $\sqrt{d_k}$ brings the variance back to about 1.
:::

### The five types
| Type | Q comes from | K and V come from | Job |
|---|---|---|---|
| Single-head | Input | Input | Basic attention |
| Multi-head | Input, $h$ projections | Input, $h$ projections | Several views at once |
| Self-attention | Same sentence | Same sentence | Links inside a sentence |
| Cross-attention | Decoder | **Encoder** | Links output to input |
| Masked | Decoder | Decoder, only earlier words | No looking ahead |

**Multi-head attention:** one head can follow only one kind of relation. So we use $h$ heads, each with size $d_k=d_{model}/h$. One head may follow grammar, another who “it” is. Then join them:
$$\text{MultiHead}=\text{Concat}(head_1,\dots,head_h)\,W^O$$

### Causal mask
In training, GPT sees the whole sentence at once. Without a mask it could simply copy the next word. So we add $-\infty$ to all future positions, the ==upper triangle==, before softmax. Since $e^{-\infty}=0$, they get weight 0.

:::work “Your journey starts with one step”
- Row 1 “Your”: sees only itself, weight 1.0
- Row 2 “journey”: “Your” 0.55, itself 0.44
- Row 3 “starts”: 0.38, 0.30, 0.31
- Row 6 “step”: sees everything

Turn on “Causal mask” in the lab to see the same effect.
:::
@cards
Attention formula? :: $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
What are Q, K and V? :: Query: what I look for. Key: what I offer as a label. Value: the information itself.
Why divide by $\sqrt{d_k}$? :: Large dot products push softmax to flat areas where gradients vanish. Scaling keeps variance near 1.
Why several heads? :: Each head can follow a different kind of relation between words.
Cross-attention: where do Q, K, V come from? :: Q from the decoder. K and V from the encoder.
What does a causal mask do? :: Adds $-\infty$ to future positions before softmax, so their weight is 0.
Size of each head? :: $d_k=d_{model}/h$
@quiz
? d_model = 512 and 8 heads. What is d_k?
+ 64
- 512
- 4096
> 512 / 8 = 64.
? In a causal mask, which part of the matrix is blocked?
- The lower triangle
+ The upper triangle
- The diagonal
> Positions j > i are in the future.
? After softmax, each row of the attention matrix adds up to…
+ 1
- d_k
- the number of words
> It is a set of weights, like percentages.

## transformer | The Transformer
@source Unit 4 notes, sections 1.4–1.5; Unit 4 slides 15–18 and 29–30; Transformer walk-through PDF.
:::idea
A Transformer has **no RNN and no convolution**. It uses only attention and small dense networks. All words are processed **at the same time**, so it is fast on a GPU.
:::
From the paper “Attention Is All You Need” (Vaswani and others, 2017).

{{lab:transformer3d}}

### The parts
1. **Embedding:** word → vector.
2. **Positional encoding:** adds the position, because attention alone does not know the order.
3. **Multi-head self-attention:** words exchange information.
4. **Add & Norm:** add the input back (skip connection), then normalize: $\text{LayerNorm}(x+\text{SubLayer}(x))$.
5. **Feed-forward network:** the same small network for each word: $\max(0,xW_1+b_1)W_2+b_2$. Size 512 → 2048 → 512.

The **decoder** has two extra things: its self-attention is **masked**, and it has **cross-attention** to the encoder.

### Positional encoding
$$PE_{(pos,2i)}=\sin\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE_{(pos,2i+1)}=\cos\left(\frac{pos}{10000^{2i/d}}\right)$$

{{lab:posenc}}

:::work “I Love AI” → “J’aime AI”, short version
$d_{model}=2$, one head, identity weights.
1. **Embeddings:** I = [1, 0], Love = [0, 1], AI = [1, 1]
2. **Add positions** [0, 1], [0.8415, 0.5403], [0.9093, −0.4161]: $X=\begin{bmatrix}1.0000&1.0000\\0.8415&1.5403\\1.9093&0.5839\end{bmatrix}$
3. **Scores** $XX^T/\sqrt2$. First row: 1.4142, 1.6842, 1.7629
4. **Softmax.** First row: 0.2683, 0.3515, 0.3802
5. **Output** for “I”: [1.2900, 1.0317]
6. **Decoder** starts with `<BOS>` = [0, 1]. Cross-attention weights: 0.3389, 0.3596, 0.3015. Result: [1.3204, 1.0121]
7. **Linear + softmax:** J’aime **35.68%**, `<EOS>` 26.21%, all others 9.53%

So the first output word is **J’aime**.
:::

| | RNN / LSTM | Transformer |
|---|---|---|
| Reads | One word after another | All words together |
| Long distance | Weak | Direct link between any two words |
| Training speed | Slow | Fast, parallel |
| Knows word order? | Yes, by design | Needs positional encoding |
| Memory for long texts | Less | Grows with $T^2$ |
@cards
Why does a Transformer need positional encoding? :: All words enter together, so the model does not know their order.
What does Add & Norm do? :: Adds the input back (skip connection), then applies layer normalization.
Two differences between decoder and encoder? :: Masked self-attention and cross-attention.
Usual size of the feed-forward layer? :: 512 → 2048 → 512
Which paper introduced the Transformer? :: “Attention Is All You Need”, 2017.
Batch norm or layer norm? :: Transformers use **layer norm**: it normalizes the features of each word separately.
@quiz
? What happens without positional encoding?
+ “dog bites man” and “man bites dog” give the same set of word vectors
- The model cannot use softmax
- Training becomes sequential
> Attention does not depend on the order of the words.
? Where do the keys in cross-attention come from?
- The decoder input
+ The encoder output
- The softmax layer
> The decoder asks, the encoder answers.

## bertgpt | BERT and GPT
@source Unit 4 notes, sections 1.6–1.7; Unit 4 slides 20 and 31; sample paper question 4b.
:::idea
**BERT reads. GPT writes.** BERT uses only the encoder and looks both ways. GPT uses only the decoder and looks only back.
:::
{{lab:masks}}

### BERT (2018)
**Input** = token + segment + position embeddings. Special tokens: `[CLS]` at the start (used for classification), `[SEP]` between sentences. Vocabulary of 30,000 WordPiece tokens, up to 512 positions.

**Two training tasks, no labels needed:**
1. **Masked language model (MLM):** hide 15% of the words and guess them. Of these: 80% become `[MASK]`, 10% a random word, 10% stay the same.
2. **Next sentence prediction (NSP):** does sentence B really follow sentence A? Half yes, half no.
$$L=L_{MLM}+L_{NSP}$$

:::like
MLM is a “fill in the blank” exercise from school. You read the words on both sides of the blank.
:::

### GPT
Trained on one task: **guess the next word**, from left to right.
$$\text{maximize}\;\sum_i\log P(u_i\mid u_{i-k},\dots,u_{i-1})$$

### Comparison
| Point | BERT | GPT |
|---|---|---|
| Part used | Encoder only | Decoder only, no cross-attention |
| Looks at | Both sides | Only the left side (causal mask) |
| Input | Token + segment + position | Token + position |
| Training | MLM + NSP | Next word |
| Writing text | Weak | Strong |
| Best for | Classification, NER, finding answers in a text | Chat, stories, code |

### Pretraining and fine-tuning
| | Pretraining | Fine-tuning |
|---|---|---|
| Data | Huge, no labels (Wikipedia, web) | Small, with labels |
| Goal | Learn the language in general | Learn one task |
| Example | BERT learns MLM | BERT learns sentiment |

Other models: DistilBERT and RoBERTa are encoder-only. T5 and BART use encoder + decoder.
@cards
BERT or GPT: which uses the encoder? :: BERT = encoder. GPT = decoder.
What are MLM and NSP? :: Masked language model (guess hidden words) and next sentence prediction. Both train BERT.
How many words does BERT mask, and how? :: 15%. Of those: 80% `[MASK]`, 10% random word, 10% unchanged.
What is `[CLS]` for? :: Its final vector represents the whole sentence, for classification.
How is GPT trained? :: To predict the next word from left to right.
Three embeddings in BERT? :: Token + segment + position.
@quiz
? You need to classify customer reviews. Which is the natural choice?
+ BERT
- GPT
- A GAN
> BERT reads both sides and is strong at classification.
? You need to write product descriptions. Which one?
- BERT
+ GPT
- LeNet
> GPT is made to generate text.

## llm | How a large language model is made
@source Unit 4 notes, section 1.8; sample paper questions 4c and 4e.
:::idea
Three stages: **clean the data, cut it into tokens, then train and fine-tune**.
:::
{{flow: Collect and clean text | Tokenize | Pretrain ~ guess the next word | Fine-tune ~ follow instructions | Align ~ helpful, honest, harmless}}

### Stage 1: prepare the data
1. **Collect and clean:** web pages, books, code. Remove HTML and broken characters.
2. **Filter quality:** remove spam and nonsense with small classifiers and simple rules.
3. **Remove duplicates:** MinHash LSH finds near copies. Otherwise the model memorizes them, and test data may leak into training.
4. **Protect privacy:** remove names, emails, phone numbers, ID numbers.

### Stage 2: tokenization
Whole words: the vocabulary is too large, and new words are unknown. Single letters: sequences are too long. ==Subwords== are the good middle.
- **BPE (byte-pair encoding):** start with letters and keep joining the most common neighbour pair. Used in GPT-2 and LLaMA.
- **Byte-level BPE:** starts with 256 bytes, so any character in any language works.
- **WordPiece:** like BPE, but joins the pair that most improves the likelihood of the training text. Used in BERT.

{{lab:bpe}}

### Stage 3: fine-tuning
**1. Supervised fine-tuning (SFT):** train on pairs of instruction and good answer. The loss is computed only on the answer.

**2. LoRA:** a cheap way to fine-tune. Freeze the big matrix $W_0$. Train only two thin matrices:
$$W=W_0+\frac{\alpha}{r}BA$$
$B$ is $d\times r$ and starts at zero. $A$ is $r\times k$ and starts random. The rank $r$ is very small, such as 8.

{{lab:lora}}

:::exam LoRA on a 70B model with little GPU memory
- Full fine-tuning changes all 70 billion weights. That needs far too much memory.
- LoRA keeps $W_0$ frozen, so no gradients are stored for it.
- It trains $r(d+k)$ values instead of $d\times k$. With $d=k=4096$ and $r=8$: 65,536 instead of 16,777,216, which is ==only 0.39%==.
- $B=0$ at the start, so the model begins exactly like the original.
:::

**3. Alignment:** teach the model what people prefer.
| | RLHF | DPO |
|---|---|---|
| Step 1 | People rank answers | People choose the better of two answers |
| Step 2 | Train a **reward model** | Train the LLM **directly** on these choices |
| Step 3 | Improve the LLM with PPO | – |
| Difficulty | Complex | Simpler |
@cards
Three stages of the LLM pipeline? :: Data preparation, subword tokenization, fine-tuning (after pretraining).
How does BPE work? :: Start with characters and keep merging the most frequent neighbour pair.
Why subword tokens? :: No unknown words, a small vocabulary, and short enough sequences.
LoRA formula? :: $W=W_0+\frac{\alpha}{r}BA$, with $W_0$ frozen.
How many weights does LoRA train per matrix? :: $r(d+k)$ instead of $d\times k$.
RLHF or DPO: which needs a reward model? :: RLHF. DPO learns directly from preference pairs.
Why remove duplicates from the data? :: Less memorizing, and no test data leaking into training.
What is SFT? :: Supervised fine-tuning on instruction and answer pairs.
@quiz
? In LoRA, which weights are trained?
- W₀ only
+ A and B only
- All of them
> The original weights stay frozen.
? The word “lowest” was never seen. What does a BPE tokenizer do?
- Gives an error
+ Splits it into known pieces such as “low” + “est”
- Ignores it
> That is the main benefit of subwords.

## handson4 | Unit 4 hands-on work
@source Syllabus, Unit 4 hands-on list; Unit 4 notes, section 1.9.
### 1. Transformer encoder block (forward pass)
```python
import torch, torch.nn as nn, math

class EncoderBlock(nn.Module):
    def __init__(self, d=64, ff=256):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, d) for _ in range(3))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
    def forward(self, x):                       # x: batch, words, d
        Q, K, V = self.q(x), self.k(x), self.v(x)
        A = (Q @ K.transpose(-2, -1) / math.sqrt(K.size(-1))).softmax(-1)
        x = self.n1(x + A @ V)                  # Add & Norm
        return self.n2(x + self.ff(x)), A       # Add & Norm

out, A = EncoderBlock()(torch.randn(1, 5, 64))
print(out.shape, A[0].sum(-1))                  # each row adds up to 1
```
Check the “I Love AI” numbers with identity weights:
```python
X = torch.tensor([[1, 1], [0.8415, 1.5403], [1.9093, 0.5839]])
A = (X @ X.T / math.sqrt(2)).softmax(-1)
print(A)        # first row 0.2683 0.3515 0.3802
print(A @ X)    # first row 1.2900 1.0317
```
### 2. Fine-tune GPT-2 on your own data
```python
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer,
                          TrainingArguments, DataCollatorForLanguageModeling)

tok = AutoTokenizer.from_pretrained("gpt2"); tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2")

rows = [{"text": "Question: What is dropout?\nAnswer: Switching off random neurons."}] * 50
data = Dataset.from_list(rows).map(lambda r: tok(r["text"], truncation=True, max_length=64),
                                   remove_columns=["text"])
trainer = Trainer(model=model, train_dataset=data,
    data_collator=DataCollatorForLanguageModeling(tok, mlm=False),   # mlm=False: next word
    args=TrainingArguments("out", num_train_epochs=2, per_device_train_batch_size=4))
trainer.train()
```
Library versions change. If a name is not found, check the current Hugging Face documentation.
@cards
`mlm=False` in the data collator means…? :: Train like GPT (next word), not like BERT (masked words).
