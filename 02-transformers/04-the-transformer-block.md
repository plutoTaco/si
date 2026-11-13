# The Transformer Block

## 1. The original (2017): encoder–decoder

```mermaid
flowchart BT
    subgraph ENC["Encoder × N"]
        direction BT
        ei["source embeddings + sinusoidal positions"] --> esa["Multi-head self-attention<br/>(bidirectional)"] --> ean["Add & LayerNorm"] --> eff["Feed-forward (ReLU)"] --> efn["Add & LayerNorm"]
    end
    subgraph DEC["Decoder × N"]
        direction BT
        di["target embeddings (shifted right) + positions"] --> dsa["Masked multi-head self-attention<br/>(causal)"] --> dan["Add & LayerNorm"] --> dca["Cross-attention<br/>Q from decoder, K/V from encoder"] --> dcn["Add & LayerNorm"] --> dff["Feed-forward (ReLU)"] --> dfn["Add & LayerNorm"]
    end
    efn -- "encoder output → K, V" --> dca
    dfn --> lin["Linear → softmax → next target token"]
```

Built for machine translation: the encoder reads the source sentence with full bidirectional attention; the decoder generates the target autoregressively and *cross-attends* to the encoder.

## 2. Three families

| Family | Attention | Objective | Examples | Best at |
|--------|-----------|-----------|----------|---------|
| **Encoder-only** | Bidirectional | Masked-token prediction | BERT, RoBERTa, ModernBERT, most embedding & reranker models | Classification, retrieval embeddings, NER |
| **Decoder-only** | Causal | Next-token prediction | GPT series, Llama, Claude, Gemini, Qwen, DeepSeek, Mistral | Generation; everything, at scale |
| **Encoder–decoder** | Bidirectional enc + causal dec + cross | Span corruption / seq2seq | T5, BART, Whisper | Translation, summarization, speech-to-text |

Decoder-only won for general-purpose LLMs: one stack, one objective, trivially scalable, and every token of training data provides a training signal.

## 3. The modern decoder block

```mermaid
flowchart TB
    IN["x (B, T, d)<br/>residual stream in"] --> N1["RMSNorm"]
    N1 --> QKV["Linear → Q, K, V<br/>(GQA: fewer K/V heads)"]
    QKV --> ROPE["RoPE on Q and K"]
    ROPE --> ATT["Causal scaled-dot-product attention<br/>(FlashAttention kernel)"]
    ATT --> WO["Linear W_O"]
    WO --> ADD1(("+"))
    IN --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> UP["Linear W_gate and W_up<br/>(d → d_ff, two parallel)"]
    UP --> ACT["SiLU(gate) ⊙ up"]
    ACT --> DOWN["Linear W_down (d_ff → d)"]
    DOWN --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> OUT["x′ (B, T, d)<br/>residual stream out"]
```

In pseudocode:

```python
def block(x):                      # x: (B, T, d)
    h = x + attention(rmsnorm(x))  # tokens exchange information
    out = h + mlp(rmsnorm(h))      # each token processed independently
    return out

def mlp(x):                        # SwiGLU
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down
```

A useful mental model ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html)):
- The **residual stream** is a shared memory bus of width $d$.
- **Attention** *moves information between positions* ("communication").
- **The MLP** *transforms information within a position* ("computation", knowledge lookup).
- Each layer reads from the stream, computes, and **adds** its result back.

## 4. How the recipe evolved

| Component | Original (2017) | GPT-2 (2019) | Llama 2/3 (2023–24) | DeepSeek-V3 (2024) | Qwen3-Next-style hybrids (2025–26) |
|-----------|-----------------|--------------|---------------------|---------------------|-------------------------------------|
| Layout | Enc–dec | Decoder | Decoder | Decoder | Decoder |
| Norm | Post-LayerNorm | Pre-LayerNorm | Pre-RMSNorm | Pre-RMSNorm | Pre-RMSNorm (+ extras) |
| Positions | Sinusoidal, added | Learned absolute | RoPE | RoPE (decoupled in MLA) | RoPE on full-attention layers |
| Attention | MHA | MHA | GQA (70B; all Llama 3) | MLA | 3 linear-attention (Gated DeltaNet) : 1 gated full-attention |
| FFN | ReLU, 4d | GELU, 4d | SwiGLU, ~2.7d | Fine-grained MoE + shared expert | High-sparsity MoE |
| Biases | Yes | Yes | No | No | No |
| Extras | — | Tied embeddings | — | FP8 training, multi-token prediction | Multi-token prediction |

**Takeaway:** in eight years, the core idea did not change. Engineers made it (1) more stable to train at scale (pre-norm, RMSNorm, QK-norm), (2) better at position (RoPE), (3) cheaper to serve (GQA → MLA → hybrid linear attention), and (4) able to hold more knowledge per FLOP (MoE).

## 5. Why each modern choice won

- **Pre-norm**: gradients flow through a clean identity path, so deep models train without fragile warmup.
- **RMSNorm**: same quality as LayerNorm, cheaper, fewer parameters.
- **RoPE**: relative positions, no parameters, extendable context.
- **GQA**: 4–8× smaller KV cache with negligible quality loss, so you get more concurrent users per GPU.
- **SwiGLU**: consistently lower loss than GELU/ReLU at equal parameters. Hidden size is set to ~$\frac{8}{3}d$ so total params match a 4d non-gated MLP.
- **No biases**: no quality loss, slightly better stability.
- **MoE**: more parameters (knowledge capacity) for the same per-token compute.

## 6. Depth vs width

For a fixed parameter budget, performance is fairly insensitive to the exact depth/width ratio over a wide range ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). Practical considerations decide:
- **Width** maps to bigger matmuls: better GPU utilization, easier tensor parallelism.
- **Depth** means more sequential steps: higher latency, but more "serial computation" per token, which may help reasoning-like tasks.
- Typical aspect ratio $d/L$ ≈ 64–200 (e.g., 4096/32 = 128 for 7–8B models).

## 7. The full forward pass, end to end

```python
def gpt_forward(token_ids):                 # (B, T) integers
    x = embed[token_ids]                    # (B, T, d)
    for block in blocks:                    # L times
        x = block(x)                        # (B, T, d)
    x = rmsnorm(x)
    logits = x @ W_unembed                  # (B, T, V)
    return logits                           # logits[:, t] predicts token t+1
```

Training loss = cross-entropy between `logits[:, :-1]` and `token_ids[:, 1:]` (shift by one). See [03-llms](../03-llms/) for what happens next.

> Build it: [`code/04_mini_gpt.py`](../code/04_mini_gpt.py) implements exactly this modern block (RMSNorm, RoPE, causal attention, SwiGLU) and trains it.

## Key resources

- ⭐ Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- ⭐ Touvron et al., [LLaMA](https://arxiv.org/abs/2302.13971) (2023) §2.2: the modern-block changes in one paragraph
- ⭐ Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021)
- Devlin et al., [BERT](https://arxiv.org/abs/1810.04805) (2018); Raffel et al., [T5](https://arxiv.org/abs/1910.10683) (2019)
- Narang et al., [Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972) (2021): most "improvements" don't
- Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and [nanochat](https://github.com/karpathy/nanochat)

## Check yourself

1. Draw a modern decoder block from memory with all residual connections.
2. What is the "residual stream," and what do attention and MLP layers each do to it?
3. Why did decoder-only models win over encoder–decoder for general-purpose LLMs?
4. Why is SwiGLU's hidden dimension ~8/3·d instead of 4·d?
5. List four changes from the 2017 block to a 2024 Llama block and the reason for each.
