# Architecture Variants: MoE, MLA, Sparse & Linear Attention, Hybrids

The vanilla transformer has two scaling pain points:
1. **Compute and parameters are coupled.** Every token uses every weight.
2. **Attention cost grows with context.** $O(T^2)$ compute and an $O(T)$ KV cache per sequence.

Almost every architecture innovation since 2020 attacks one of these.

```mermaid
flowchart TB
    P1["Problem: every token uses every parameter"] --> MOE["Mixture-of-Experts<br/>(sparse FFN)"]
    P2["Problem: KV cache grows with context"] --> KV["GQA / MQA / MLA<br/>KV quantization"]
    P2 --> SW["Sliding-window +<br/>interleaved global layers"]
    P3["Problem: O(T²) attention compute"] --> SP["Sparse attention<br/>(NSA, DSA)"]
    P3 --> LIN["Linear attention / SSMs<br/>(Mamba, Gated DeltaNet)"]
    LIN --> HYB["Hybrids: mostly linear layers<br/>+ a few full-attention layers"]
    SW --> HYB
```

---

## 1. Mixture-of-Experts (MoE)

Replace the single FFN with $E$ expert FFNs and a **router** that sends each token to its top-$k$ experts.

```math
\mathbf{y} = \sum_{i \in \text{TopK}(\mathbf{g}(\mathbf{x}), k)} g_i(\mathbf{x})\, \text{FFN}_i(\mathbf{x}), \qquad \mathbf{g}(\mathbf{x}) = \text{softmax}(W_r\,\mathbf{x}) \;\text{(or sigmoid)}
```

```mermaid
flowchart LR
    X["token x"] --> R["Router<br/>scores for E experts"]
    R -->|"top-k (e.g., 8 of 256)"| E1["Expert 3"]
    R --> E2["Expert 17"]
    R --> E3["Expert ..."]
    X --> SH["Shared expert<br/>(always on)"]
    E1 --> SUM(("Σ weighted"))
    E2 --> SUM
    E3 --> SUM
    SH --> SUM
    SUM --> Y["y"]
```

**Why:** decouples *capacity* (total params, which store knowledge) from *compute* (active params per token). A 671B-total / 37B-active model (DeepSeek-V3) costs roughly what a 37B dense model costs per token, but knows far more.

**Key engineering problems:**
- **Load balancing**: routers collapse onto a few experts. Classic fix: an auxiliary loss $\alpha E \sum_i f_i P_i$ ($f_i$ = fraction of tokens sent to expert $i$, $P_i$ = mean router probability). DeepSeek-V3 uses **auxiliary-loss-free balancing**: a per-expert bias added to routing scores *for selection only*, nudged up or down depending on load ([Wang et al., 2024](https://arxiv.org/abs/2408.15664)).
- **Fine-grained experts + shared experts** (DeepSeekMoE): many small experts (more routing combinations) plus 1–2 always-active experts for common knowledge ([Dai et al., 2024](https://arxiv.org/abs/2401.06066)).
- **Communication**: experts live on different GPUs (expert parallelism), so each MoE layer needs two all-to-all exchanges. This is often the bottleneck.
- **Memory**: all experts must sit in memory even though few are used, so MoE is cheap in FLOPs but expensive in HBM.

**Trend (2024–26):** nearly all frontier open-weight models are MoE (DeepSeek-V3/R1 and successors, Qwen3 MoE and later, Llama 4, Kimi K2, gpt-oss, GLM, MiniMax), with sparsity rising (active fraction from ~25% in Mixtral to ~3–5%).

Papers: [Shazeer et al., 2017](https://arxiv.org/abs/1701.06538) · [GShard, 2020](https://arxiv.org/abs/2006.16668) · [Switch Transformer, 2021](https://arxiv.org/abs/2101.03961) · [Mixtral, 2024](https://arxiv.org/abs/2401.04088) · [DeepSeekMoE, 2024](https://arxiv.org/abs/2401.06066)

---

## 2. Multi-head Latent Attention (MLA)

From DeepSeek-V2 ([2024](https://arxiv.org/abs/2405.04434)). Instead of caching full K and V per head, cache a small **latent** $\mathbf{c}^{KV}_t = W^{DKV}\mathbf{x}_t$ (e.g., 512 dims) and reconstruct per-head keys/values with up-projections:

```math
\mathbf{k}^{(h)}_t = W^{UK}_h\,\mathbf{c}^{KV}_t, \qquad \mathbf{v}^{(h)}_t = W^{UV}_h\,\mathbf{c}^{KV}_t
```

At inference, $W^{UK}$ can be **absorbed** into the query projection and $W^{UV}$ into the output projection, so attention runs directly against the cached latent. RoPE is incompatible with this absorption, so MLA adds a small separate "decoupled" RoPE key shared across heads.

```mermaid
flowchart LR
    X["x_t (d=7168)"] --> DOWN["W_DKV<br/>down-project"] --> C["latent c_t (512)<br/>← this is cached"]
    C --> UK["W_UK per head"] --> K["keys"]
    C --> UV["W_UV per head"] --> V["values"]
    X --> RK["small RoPE key (64)<br/>← also cached"]
```

Result: KV cache comparable to MQA/GQA with few groups, quality comparable to or better than full MHA. Also adopted by Kimi K2 and others.

---

## 3. Local, sliding-window and interleaved attention

Restrict most layers to a window of the last $w$ tokens (e.g., 1K–4K). Compute becomes $O(Tw)$ and those layers' KV cache is capped at $w$. Keep some **global** layers for long-range retrieval.

- Mistral 7B: sliding window throughout ([Jiang et al., 2023](https://arxiv.org/abs/2310.06825))
- Gemma 2/3: interleave local and global layers (Gemma 3 uses 5 local : 1 global) ([Gemma 3, 2025](https://arxiv.org/abs/2503.19786))
- gpt-oss: alternates dense and banded-window attention

---

## 4. Sparse attention

Each query attends to a *selected subset* of keys, chosen by content rather than position.

- **Native Sparse Attention** ([Yuan et al., 2025](https://arxiv.org/abs/2502.11089)): three branches (compressed blocks, selected top blocks, sliding window), hardware-aligned and trainable end to end.
- **DeepSeek Sparse Attention** (DeepSeek-V3.2, 2025): a lightweight "lightning indexer" scores past tokens and each query attends to the top-$k$ (e.g., 2,048), making long-context attention roughly linear in practice.

---

## 5. Linear attention and state-space models

### Linear attention

Replace $\text{softmax}(\mathbf{q}^\top\mathbf{k})$ with a kernel $\phi(\mathbf{q})^\top\phi(\mathbf{k})$. Associativity lets you reorder the computation ([Katharopoulos et al., 2020](https://arxiv.org/abs/2006.16236)):

```math
\mathbf{o}_t = \frac{\sum_{s\le t} \mathbf{v}_s\,\phi(\mathbf{k}_s)^\top \phi(\mathbf{q}_t)}{\sum_{s\le t}\phi(\mathbf{k}_s)^\top\phi(\mathbf{q}_t)} = \frac{S_t\,\phi(\mathbf{q}_t)}{\mathbf{z}_t^\top \phi(\mathbf{q}_t)}, \qquad S_t = S_{t-1} + \mathbf{v}_t\phi(\mathbf{k}_t)^\top
```

The state $S_t$ is a fixed-size $d_v \times d_k$ matrix. This is an **RNN**: $O(1)$ memory per step at inference, and parallelizable "chunkwise" in training. The weakness is that a fixed-size state can't store arbitrarily many key→value associations, so naive linear attention is poor at precise recall.

### Gated & delta-rule linear attention

Modern variants fix the recall problem by adding **forgetting** (gates) and **error-correcting writes** (the delta rule):

```math
S_t = \alpha_t\, S_{t-1}\,(I - \beta_t\,\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\,\mathbf{v}_t\mathbf{k}_t^\top \qquad \text{(Gated DeltaNet)}
```

Read it as: decay old memory by gate $\alpha_t$, *erase* what was stored under key $\mathbf{k}_t$, then *write* the new value. The delta rule is online regression of values on keys ([Yang et al., 2024, Gated DeltaNet](https://arxiv.org/abs/2412.06464)). Kimi Delta Attention refines the gate to be per-channel ([Kimi Linear, 2025](https://arxiv.org/abs/2510.26692)).

### State-space models (Mamba)

**Mamba** ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) is a selective SSM: $\mathbf{h}_t = \bar A_t \mathbf{h}_{t-1} + \bar B_t x_t,\; y_t = C_t \mathbf{h}_t$, where $\bar A_t, \bar B_t, C_t$ depend on the input (that is the "selection"). **Mamba-2** ([Dao & Gu, 2024](https://arxiv.org/abs/2405.21060)) showed SSMs and linear attention are two views of the same structured matrix family ("state-space duality").

Others in the family: RWKV ([2023](https://arxiv.org/abs/2305.13048)), RetNet ([2023](https://arxiv.org/abs/2307.08621)), xLSTM ([2024](https://arxiv.org/abs/2405.04517)).

---

## 6. Hybrids: the 2025–26 direction

Pure linear models lag on retrieval-heavy tasks. Pure attention is expensive at long context. **Hybrids** use mostly linear/SSM layers plus a minority of full-attention layers:

```mermaid
flowchart LR
    subgraph REP["Repeated unit (× L/4)"]
        direction LR
        L1["Linear attn<br/>(Gated DeltaNet)"] --> L2["Linear attn"] --> L3["Linear attn"] --> F["Full attention<br/>(gated / MLA)"]
    end
```

| Model | Mix |
|-------|-----|
| Jamba ([AI21, 2024](https://arxiv.org/abs/2403.19887)) | Mamba + attention + MoE |
| MiniMax-01/M1 (2025) | Lightning (linear) attention + softmax attention (7:1) |
| Qwen3-Next (2025) and later Qwen releases | Gated DeltaNet : gated attention = 3:1, high-sparsity MoE |
| Kimi Linear (2025) | Kimi Delta Attention : MLA ≈ 3:1 |
| NVIDIA Nemotron-H (2025) | Mostly Mamba-2 with a few attention layers |

Payoff: KV cache (and long-context compute) shrinks roughly in proportion to the fraction of full-attention layers, giving several times higher decode throughput at long context. Whether hybrids match full-attention quality at the frontier is still being worked out; results vary by task, and long-context retrieval remains the main stress test.

---

## 7. Other ideas worth knowing

- **Multi-token prediction (MTP)**: extra heads predict tokens $t+2, t+3, \dots$ during training for a denser signal; at inference they can serve as a built-in draft for speculative decoding ([Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737); DeepSeek-V3).
- **Context parallelism / ring attention**: shard the sequence across GPUs and pass KV blocks in a ring to train million-token contexts ([Liu et al., 2023](https://arxiv.org/abs/2310.01889)).
- **Diffusion language models**: generate by iteratively denoising a whole sequence in parallel instead of left-to-right (e.g., LLaDA ([Nie et al., 2025](https://arxiv.org/abs/2502.09992)), Inception's Mercury, Gemini Diffusion). Promising for latency; not yet dominant.
- **Byte-level / tokenizer-free models**: [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (2024).

## How to read a new architecture paper

Ask four questions:
1. What does it do to **parameters vs. active compute**? (MoE-style)
2. What does it do to the **KV cache / state size**? (GQA/MLA/linear)
3. What does it do to **attention compute at long $T$**? (sparse/linear/windowed)
4. What does it cost in **quality, especially long-context retrieval**, and how was that measured?

## Key resources

- ⭐ DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024)
- ⭐ Fedus, Dean & Zoph, [A Review of Sparse Expert Models in Deep Learning](https://arxiv.org/abs/2209.01667) (2022)
- ⭐ Gu & Dao, [Mamba](https://arxiv.org/abs/2312.00752) (2023)
- Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024)
- Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025)
- Sebastian Raschka, [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/) and [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- Songlin Yang, [DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (blog series)

## Check yourself

1. Why does MoE reduce compute per token but not memory?
2. What problem does load balancing solve, and how does DeepSeek's auxiliary-loss-free method work?
3. How does MLA shrink the KV cache, and why does it need a decoupled RoPE key?
4. Show that linear attention can be computed as an RNN with a fixed-size state.
5. What does the delta rule add over plain linear attention?
6. Why do hybrid models keep some full-attention layers?
