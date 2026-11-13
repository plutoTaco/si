# Sequence Models before Transformers

Understanding what came before transformers is the fastest way to understand *why* transformers look the way they do.

## 1. N-gram language models

Approximate $P(x_t \mid x_{<t})$ by conditioning on only the last $n-1$ tokens, estimated by counting:

```math
P(x_t \mid x_{t-n+1:t-1}) = \frac{\text{count}(x_{t-n+1:t})}{\text{count}(x_{t-n+1:t-1})}
```

Problems: the **curse of dimensionality** (most n-grams never appear, so you need smoothing) and **no generalization** ("cat sat" teaches nothing about "dog sat").

## 2. Neural language models and word embeddings

[Bengio et al. (2003)](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) replaced counts with a neural network over **learned word vectors**. Similar words get similar vectors, so knowledge transfers.

**word2vec** ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)) trained embeddings cheaply by predicting context words (skip-gram) or the center word (CBOW). Result: vector arithmetic captures relations,

```math
\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}
```

Limitation: one vector per word regardless of context ("bank" of a river vs. a bank). **Contextual** embeddings (ELMo, then transformers) fixed that.

## 3. Recurrent neural networks (RNNs)

Process tokens one at a time, carrying a hidden state:

```math
\mathbf{h}_t = \tanh(W_h \mathbf{h}_{t-1} + W_x \mathbf{x}_t + \mathbf{b}), \qquad \hat{\mathbf{y}}_t = W_y \mathbf{h}_t
```

```mermaid
flowchart LR
    x1["x₁"] --> h1["h₁"]
    x2["x₂"] --> h2["h₂"]
    x3["x₃"] --> h3["h₃"]
    x4["x₄"] --> h4["h₄"]
    h0["h₀"] --> h1 --> h2 --> h3 --> h4
    h1 --> y1["ŷ₁"]
    h2 --> y2["ŷ₂"]
    h3 --> y3["ŷ₃"]
    h4 --> y4["ŷ₄"]
```

Two fundamental problems:

1. **Vanishing/exploding gradients.** Backprop through time multiplies by $W_h$ (and tanh derivatives) at every step. Over 100 steps, gradients shrink or blow up exponentially (see eigenvalues in [00-math/01](../00-math/01-linear-algebra.md)). RNNs effectively couldn't learn dependencies more than ~10–20 steps back ([Bengio et al., 1994](https://ieeexplore.ieee.org/document/279181); [Pascanu et al., 2012](https://arxiv.org/abs/1211.5063)).
2. **Sequential computation.** $\mathbf{h}_t$ depends on $\mathbf{h}_{t-1}$, so you cannot parallelize across time during training. GPUs sit mostly idle.

## 4. LSTMs and GRUs

The **LSTM** ([Hochreiter & Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)) adds a **cell state** $\mathbf{c}_t$ updated *additively* and controlled by learned **gates**:

```math
\begin{aligned}
\mathbf{f}_t &= \sigma(W_f[\mathbf{h}_{t-1}, \mathbf{x}_t]) &&\text{forget gate}\\
\mathbf{i}_t &= \sigma(W_i[\mathbf{h}_{t-1}, \mathbf{x}_t]) &&\text{input gate}\\
\tilde{\mathbf{c}}_t &= \tanh(W_c[\mathbf{h}_{t-1}, \mathbf{x}_t]) &&\text{candidate}\\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t &&\text{additive update}\\
\mathbf{o}_t &= \sigma(W_o[\mathbf{h}_{t-1}, \mathbf{x}_t]), \quad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
```

The additive cell update is the same trick as a residual connection: gradients flow through time without repeated squashing. The **GRU** ([Cho et al., 2014](https://arxiv.org/abs/1406.1078)) is a simpler two-gate variant.

> **Full circle:** modern linear-attention and state-space models (Mamba, Gated DeltaNet) are essentially *parallelizable gated RNNs*. They are making a comeback inside hybrid LLMs because their state has a fixed size, unlike a transformer's growing KV cache. See [02-transformers/06](../02-transformers/06-architecture-variants.md).

## 5. Sequence-to-sequence

For translation, [Sutskever et al. (2014)](https://arxiv.org/abs/1409.3215) used an **encoder** LSTM to read the source into a vector and a **decoder** LSTM to generate the target from it.

```mermaid
flowchart LR
    subgraph ENC["Encoder"]
        e1["Le"] --> e2["chat"] --> e3["noir"]
    end
    e3 --> C["single context vector c<br/>(the bottleneck)"]
    C --> D1
    subgraph DEC["Decoder"]
        D1["The"] --> D2["black"] --> D3["cat"]
    end
```

The **bottleneck**: the entire source sentence must squeeze into one fixed-size vector. Performance collapsed on long sentences.

## 6. Attention: the fix that became everything

[Bahdanau, Cho & Bengio (2014)](https://arxiv.org/abs/1409.0473) let the decoder **look back at all encoder states** at every step and take a weighted average:

```math
e_{t,s} = \text{score}(\mathbf{h}^{dec}_{t-1}, \mathbf{h}^{enc}_s), \qquad \alpha_{t,s} = \frac{\exp(e_{t,s})}{\sum_{s'}\exp(e_{t,s'})}, \qquad \mathbf{c}_t = \sum_s \alpha_{t,s}\,\mathbf{h}^{enc}_s
```

```mermaid
flowchart BT
    h1["h₁ enc"] -- "α=0.1" --> c["context cₜ"]
    h2["h₂ enc"] -- "α=0.7" --> c
    h3["h₃ enc"] -- "α=0.2" --> c
    c --> d["decoder step t"]
```

[Luong et al. (2015)](https://arxiv.org/abs/1508.04025) simplified the score to a dot product. The key realization of 2017 was:

> If attention can connect any position to any other position directly, do we need the recurrence at all?

**Attention Is All You Need** ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)) answered no. Replace recurrence with **self-attention** (every token attends to every other token in the same sequence), and you get:

| | RNN/LSTM | Transformer |
|---|---------|-------------|
| Path length between distant tokens | $O(T)$ | $O(1)$ |
| Parallelism across sequence in training | None | Full |
| Compute per layer | $O(T d^2)$ | $O(T^2 d + T d^2)$ |
| Memory at inference | Fixed-size state | Grows with $T$ (KV cache) |

The last two rows are the transformer's costs, and most architecture research since 2017 (FlashAttention, sparse/linear attention, state-space models, hybrids) attacks them.

## 7. Pretrained transformers: the path to LLMs

```mermaid
flowchart LR
    T["Transformer<br/>2017"] --> G1["GPT-1, 2018<br/>decoder-only, generative pretraining"]
    T --> B["BERT, 2018<br/>encoder-only, masked LM"]
    T --> T5["T5, 2019<br/>encoder-decoder, text-to-text"]
    G1 --> G2["GPT-2, 2019<br/>1.5B, zero-shot"] --> G3["GPT-3, 2020<br/>175B, in-context learning"]
    G3 --> IG["InstructGPT / ChatGPT, 2022<br/>RLHF"]
    IG --> R["Reasoning models, 2024–25<br/>RL on verifiable rewards"]
```

- **ELMo** ([Peters et al., 2018](https://arxiv.org/abs/1802.05365)) and **ULMFiT** ([Howard & Ruder, 2018](https://arxiv.org/abs/1801.06146)): pretrain a language model, then fine-tune it. This is the transfer-learning recipe.
- **GPT-1** ([Radford et al., 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)): decoder-only transformer, generative pretraining
- **BERT** ([Devlin et al., 2018](https://arxiv.org/abs/1810.04805)): bidirectional encoder, masked-token objective; dominated NLP understanding tasks
- **T5** ([Raffel et al., 2019](https://arxiv.org/abs/1910.10683)): everything as text-to-text
- **GPT-3** ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)): scale alone produced in-context learning

Decoder-only won for generative AI because one simple objective (next-token prediction) scales cleanly, and generation *is* the product.

## Key resources

- ⭐ Karpathy, [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015)
- ⭐ Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (2015)
- ⭐ Bahdanau et al., [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014)
- Mikolov et al., [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (2013)
- Sutskever et al., [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) (2014)
- Jurafsky & Martin, [Speech and Language Processing, 3rd ed.](https://web.stanford.edu/~jurafsky/slp3/), ch. 3, 6–9

## Check yourself

1. Why can't an n-gram model generalize from "the cat sat" to "the dog sat"?
2. Why do vanilla RNNs struggle with long-range dependencies? Relate it to eigenvalues.
3. How is the LSTM's cell-state update similar to a residual connection?
4. What was the seq2seq bottleneck, and how did attention remove it?
5. What two properties of RNNs did the transformer give up, and what did it get in return?
