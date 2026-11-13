# Attention

## 1. Intuition

Attention lets every token **gather information from other tokens**, choosing *which* tokens to listen to based on content. Think of it as a soft, differentiable dictionary lookup:

- Each token emits a **query** $\mathbf{q}$: "what am I looking for?"
- Each token emits a **key** $\mathbf{k}$: "what do I contain?"
- Each token emits a **value** $\mathbf{v}$: "what will I hand over if you pick me?"

A token's output is a weighted average of all values, weighted by how well its query matches each key.

## 2. Scaled dot-product attention

Given input $X \in \mathbb{R}^{T\times d}$:

```math
Q = XW_Q,\quad K = XW_K,\quad V = XW_V \qquad (W_Q, W_K \in \mathbb{R}^{d\times d_k},\; W_V \in \mathbb{R}^{d\times d_v})
```

```math
\boxed{\;\text{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V\;}
```

```mermaid
flowchart LR
    X["X (T, d)"] --> WQ["× W_Q"] --> Q["Q (T, d_k)"]
    X --> WK["× W_K"] --> K["K (T, d_k)"]
    X --> WV["× W_V"] --> V["V (T, d_v)"]
    Q --> MM["Q Kᵀ<br/>(T, T) scores"]
    K --> MM
    MM --> SC["÷ √d_k"] --> MK["+ causal mask M<br/>(−∞ above diagonal)"] --> SM["softmax per row<br/>(T, T) weights"]
    SM --> AV["× V"]
    V --> AV
    AV --> O["output (T, d_v)"]
```

Row $i$ of the weight matrix $A = \text{softmax}(\cdot)$ is a probability distribution over positions: how much token $i$ attends to each token $j$. Output row $i$ is $\sum_j A_{ij}\mathbf{v}_j$.

### Why divide by $\sqrt{d_k}$?

If the components of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1, then

```math
\text{Var}(\mathbf{q}\cdot\mathbf{k}) = \text{Var}\Big(\sum_{i=1}^{d_k} q_i k_i\Big) = d_k
```

So raw scores have standard deviation $\sqrt{d_k}$ (e.g., 11 for $d_k = 128$). Large scores push softmax into saturation: it becomes nearly one-hot, and its gradients vanish. Dividing by $\sqrt{d_k}$ restores unit variance.

### The causal mask

For a generative (decoder) model, token $i$ must not see tokens $j > i$ (that would be cheating: the future is what it is predicting). Set $M_{ij} = -\infty$ for $j > i$, else 0. After softmax those weights become exactly 0.

```
          k₁   k₂   k₃   k₄
   q₁  [  ✓    −∞   −∞   −∞ ]
   q₂  [  ✓    ✓    −∞   −∞ ]
   q₃  [  ✓    ✓    ✓    −∞ ]
   q₄  [  ✓    ✓    ✓    ✓  ]
```

This mask is what lets a transformer train on **all $T$ next-token predictions of a sequence in parallel** in one forward pass, the key efficiency advantage over RNNs.

### A tiny worked example

Three tokens, $d_k = 2$, causal. Suppose for token 3: $\mathbf{q}_3 = [1, 0]$, keys $\mathbf{k}_1 = [1, 0], \mathbf{k}_2 = [0, 1], \mathbf{k}_3 = [1, 1]$.

- Scores: $[1, 0, 1] / \sqrt{2} = [0.71, 0, 0.71]$
- Softmax: $[0.40, 0.20, 0.40]$
- Output: $0.40\,\mathbf{v}_1 + 0.20\,\mathbf{v}_2 + 0.40\,\mathbf{v}_3$

## 3. Multi-head attention

One attention operation computes one "kind" of relationship. **Multi-head attention** runs $H$ attentions in parallel on lower-dimensional projections ($d_{head} = d/H$), then concatenates and mixes them:

```math
\text{head}_h = \text{Attention}(XW_Q^{(h)}, XW_K^{(h)}, XW_V^{(h)}), \qquad \text{MHA}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_H)\,W_O
```

In practice it is implemented as one big projection, then reshaped:

```
X            (B, T, d)
Q = X @ W_Q  (B, T, d)  → view (B, T, H, d_head) → transpose → (B, H, T, d_head)
K, V         same
scores       (B, H, T, T)        = Q @ Kᵀ / √d_head  (+ mask)
weights      (B, H, T, T)        = softmax(scores, dim=-1)
out          (B, H, T, d_head)   = weights @ V
             → transpose → (B, T, H, d_head) → reshape → (B, T, d) → @ W_O → (B, T, d)
```

Different heads specialize in different patterns: previous-token heads, syntactic heads (verb→subject), coreference, and **induction heads** (copy what followed the last occurrence of the current token). Induction heads are a key mechanism behind in-context learning ([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)).

## 4. Complexity

| | Compute | Memory (naive) |
|---|---------|----------------|
| Projections Q, K, V, O | $O(T d^2)$ | $O(Td)$ |
| Scores and weighted sum | $O(T^2 d)$ | $O(T^2)$ per head |

For short sequences the projections (and MLPs) dominate. For long sequences, the $T^2$ term dominates. At 128K tokens a single head's score matrix has 16 billion entries. **FlashAttention** avoids materializing it by computing attention in tiles with an online softmax; it is exact, just IO-aware ([07-inference/01](../07-inference/01-kv-cache-and-attention-kernels.md)).

## 5. Self-attention vs cross-attention

- **Self-attention:** Q, K, V all come from the same sequence.
- **Cross-attention:** Q from one sequence (decoder), K and V from another (encoder output, image features). Used in encoder–decoder models (T5, Whisper) and some multimodal designs (Flamingo).

## 6. The KV cache

During generation we produce one token at a time. The new token's query must attend to the keys and values of **all previous tokens**. Those don't change, so we cache them:

```mermaid
sequenceDiagram
    participant M as Model
    participant C as KV cache
    Note over M: Prefill: process the whole prompt in parallel
    M->>C: store K, V for prompt tokens 1..P (every layer)
    loop Decode: one token per step
        M->>M: compute q, k, v for the new token only
        M->>C: append k, v
        C-->>M: all K, V so far
        M->>M: attend (1 query × t keys), MLP, sample next token
    end
```

KV-cache size per token = $2 \times L \times n_{kv} \times d_{head} \times$ bytes. For a Llama-2-70B-style config without GQA ($L$=80, 64 KV heads × 128 dims, fp16) that is **2.6 MB per token**: a single 128K-token sequence would need ≈ 340 GB. That is why KV-cache reduction is one of the central themes of modern architecture design ([05-transformer-arithmetic](05-transformer-arithmetic.md)).

## 7. MQA and GQA: sharing keys and values

```mermaid
flowchart TB
    subgraph MHA["Multi-Head (MHA)"]
        direction LR
        q1["Q1"] --- k1["KV1"]
        q2["Q2"] --- k2["KV2"]
        q3["Q3"] --- k3["KV3"]
        q4["Q4"] --- k4["KV4"]
    end
    subgraph GQA["Grouped-Query (GQA)"]
        direction LR
        g1["Q1"] --- gk1["KV1"]
        g2["Q2"] --- gk1
        g3["Q3"] --- gk2["KV2"]
        g4["Q4"] --- gk2
    end
    subgraph MQA["Multi-Query (MQA)"]
        direction LR
        m1["Q1"] --- mk["KV"]
        m2["Q2"] --- mk
        m3["Q3"] --- mk
        m4["Q4"] --- mk
    end
```

- **MQA** ([Shazeer, 2019](https://arxiv.org/abs/1911.02150)): all query heads share one K/V head. KV cache shrinks by $H\times$. Some quality loss.
- **GQA** ([Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)): groups of query heads share a K/V head (e.g., 64 query heads, 8 KV heads → 8× smaller cache). Near-MHA quality. **The default for most open models.**
- **MLA** (DeepSeek-V2/V3): compress K and V into a small shared latent vector per token and up-project on the fly. Even smaller cache with MHA-level quality. See [06-architecture-variants](06-architecture-variants.md).

## 8. Attention variants you'll see in the wild

| Variant | Idea | Used in |
|---------|------|---------|
| Sliding-window (local) attention | Attend only to the last $w$ tokens | Mistral 7B, Gemma 2/3 (interleaved local:global), gpt-oss |
| Attention sinks | First tokens absorb "unused" attention; keep them in the cache for streaming | StreamingLLM ([Xiao et al., 2023](https://arxiv.org/abs/2309.17453)); learned sink logits in some models |
| QK-norm | Normalize q and k before the dot product to prevent logit growth | OLMo 2, Gemma 3, Qwen3 |
| Logit soft-capping | $c\cdot\tanh(s/c)$ on scores | Gemma 2 |
| Gated attention | Elementwise sigmoid gate on attention output | Qwen3-Next and its successors |
| Sparse attention | Each query attends to a selected subset of tokens | DeepSeek Sparse Attention (V3.2), Native Sparse Attention ([2025](https://arxiv.org/abs/2502.11089)) |
| Linear attention | Replace softmax kernel to get $O(T)$ cost and fixed-size state | Gated DeltaNet, Mamba-style layers in hybrids |

## 9. What attention is *not*

- Attention weights are **not reliable explanations** of model decisions ([Jain & Wallace, 2019](https://arxiv.org/abs/1902.10186)). Information also flows through the residual stream, MLPs and values.
- Attention is not the whole model: roughly two-thirds of a dense model's parameters are in the MLPs.

## Key resources

- ⭐ Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017), §3.2
- ⭐ 3Blue1Brown, [Attention in transformers, visually explained](https://www.3blue1brown.com/lessons/attention)
- ⭐ Olsson et al., [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (2022)
- Shazeer, [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150) (2019)
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) (2023)
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022)
- Lilian Weng, [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/)

## Check yourself

1. Write scaled dot-product attention with shapes for multi-head, batched input.
2. Derive why the variance of $\mathbf{q}\cdot\mathbf{k}$ is $d_k$ and why that motivates $\sqrt{d_k}$.
3. How does the causal mask enable parallel training on all positions?
4. Compute the KV cache size for a model with 32 layers, 8 KV heads of dim 128, in bf16, at 32K context.
5. What is the difference between MHA, GQA, MQA and MLA in terms of what is cached?
