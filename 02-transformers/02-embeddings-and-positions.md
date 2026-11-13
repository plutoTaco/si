# Embeddings & Positional Encoding

## 1. Token embeddings

An embedding matrix $E \in \mathbb{R}^{V \times d}$ maps each token ID to a $d$-dimensional vector:

```
token IDs (B, T)  --lookup E-->  X (B, T, d)
```

Typical $d$ ("model width", `d_model`, "hidden size"): 768 (GPT-2 small), 4096 (7–8B models), 7168 (DeepSeek-V3), 12288+ (largest dense models).

**The unembedding / LM head** $W_U \in \mathbb{R}^{d \times V}$ maps the final hidden state back to vocabulary logits. **Weight tying** ($W_U = E^\top$) saves $V\cdot d$ parameters (≈ 0.5B for $V$=128K, $d$=4096) and is common in small models; large models usually untie them.

## 2. Why position information is needed

Self-attention is **permutation-equivariant**: shuffle the input tokens and the outputs shuffle the same way. On its own it sees a *bag* of tokens. "Dog bites man" and "man bites dog" would look identical. Position must be injected explicitly.

## 3. Approaches

### 3a. Sinusoidal (original Transformer)

Add a fixed vector to each embedding:

```math
PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
```

Each pair of dimensions is a sinusoid with a different wavelength (from $2\pi$ to $10000\cdot 2\pi$), like the hands of a clock running at different speeds.

### 3b. Learned absolute positions (GPT-2, BERT)

A trainable table $P \in \mathbb{R}^{T_{max}\times d}$, added to token embeddings. Simple, but it can't extrapolate beyond $T_{max}$.

### 3c. Rotary Position Embedding, RoPE (modern default)

RoPE ([Su et al., 2021](https://arxiv.org/abs/2104.09864)) doesn't add anything to the embeddings. Instead it **rotates the query and key vectors** inside every attention layer by an angle proportional to their position.

Split a $d$-dimensional vector into $d/2$ pairs. For pair $i$, with frequency $\theta_i = b^{-2i/d}$ (base $b$ = 10,000 classically; 500K–1M+ in long-context models):

```math
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}
```

where $m$ is the token position. The key property, since rotations compose ($R_m^\top R_n = R_{n-m}$):

```math
\langle R_m \mathbf{q},\; R_n \mathbf{k} \rangle = \langle \mathbf{q},\; R_{n-m}\,\mathbf{k}\rangle
```

**The attention score depends only on the relative distance $n - m$**, not on absolute positions. That is exactly the inductive bias language needs.

```mermaid
flowchart LR
    X["hidden state x at position m"] --> WQ["W_Q"] --> Q["q"] --> RQ["rotate by m·θ<br/>(per dim pair)"] --> DOT["q′ · k′"]
    X2["hidden state x at position n"] --> WK["W_K"] --> K["k"] --> RK["rotate by n·θ"] --> DOT
    DOT --> S["score depends on (n − m)"]
```

Properties:
- No extra parameters
- Applied only to Q and K (not V), at every layer
- Low-frequency pairs encode long-range position, high-frequency pairs local position
- Long-range attention decays naturally with distance

Used by: Llama, Qwen, Mistral, DeepSeek, Gemma, GPT-NeoX and most current open models.

### 3d. ALiBi

ALiBi ([Press et al., 2021](https://arxiv.org/abs/2108.12409)) adds a fixed linear penalty $-m_h \cdot |i - j|$ to attention scores (slope $m_h$ varies per head). It extrapolates to longer sequences than it was trained on, but has largely lost to RoPE in practice.

### 3e. No positional encoding (NoPE)

Causal decoders can infer position implicitly from the causal mask ([Kazemnejad et al., 2023](https://arxiv.org/abs/2305.19466)). Some recent hybrid models interleave NoPE layers with RoPE layers (e.g., using RoPE in local-attention layers and NoPE in global layers) to improve length generalization.

## 4. Extending context length

Models are pretrained at a fixed length (e.g., 8K) and then **extended** (to 128K–1M+) with a short continued-training phase on long documents. With RoPE, the trick is to change how positions map to angles so that unseen long positions look like familiar ones:

| Method | Idea |
|--------|------|
| **Position Interpolation** ([Chen et al., 2023](https://arxiv.org/abs/2306.15595)) | Scale positions down: $m \to m \cdot \frac{L_{train}}{L_{target}}$. Squeezes long sequences into the trained range. |
| **NTK-aware scaling** | Increase the RoPE base $b$ instead, stretching low frequencies more than high ones |
| **YaRN** ([Peng et al., 2023](https://arxiv.org/abs/2309.00071)) | Interpolate per frequency band (leave high-frequency dims alone, interpolate low-frequency ones) + temperature-scale attention. Widely used. |
| **Large base from the start** | Train with base 500K–10M (Llama 3 uses 500K) |

Context extension also needs **data** (long documents, synthetic long-range tasks) and **systems** support (ring attention / context parallelism; see [05-training/03](../05-training/03-distributed-training.md)). And a long context *window* is not the same as long context *ability*: see context rot in [08-context-engineering](../08-context-engineering/02-context-engineering.md).

## 5. What embeddings learn

- Embedding geometry encodes semantics and syntax: nearby vectors = similar usage.
- The residual stream in later layers holds **contextual** representations: the vector at the position of "bank" differs depending on whether the context is about rivers or money.
- Directions in representation space often correspond to interpretable features (sentiment, truthfulness, language). This is the "linear representation hypothesis" ([Park et al., 2023](https://arxiv.org/abs/2311.03658)) behind activation steering and sparse autoencoders ([12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md)).

## Key resources

- ⭐ Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021)
- ⭐ EleutherAI, [Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/) (blog)
- Press, Smith & Lewis, [Train Short, Test Long: ALiBi](https://arxiv.org/abs/2108.12409) (2021)
- Chen et al., [Extending Context Window via Positional Interpolation](https://arxiv.org/abs/2306.15595) (2023)
- Peng et al., [YaRN](https://arxiv.org/abs/2309.00071) (2023)
- Kazemnejad et al., [The Impact of Positional Encoding on Length Generalization](https://arxiv.org/abs/2305.19466) (2023)

## Check yourself

1. Why does self-attention need positional information at all?
2. Prove that with RoPE the dot product $\langle R_m q, R_n k\rangle$ depends only on $n - m$.
3. Why is RoPE applied to Q and K but not V?
4. What does Position Interpolation do, and why does it work better than naive extrapolation?
5. Why doesn't a 1M-token context window guarantee the model uses all 1M tokens well?
