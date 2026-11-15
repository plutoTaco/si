# 02 · Transformers

> The transformer is the architecture behind essentially every frontier language, vision, audio and multimodal model. It is surprisingly simple: embeddings, a stack of identical blocks of **attention** + **MLP** connected by **residuals** and **normalization**, and an output projection.

## Learning objectives

By the end of this module you can:
- Trace text → tokens → vectors → logits through a decoder-only transformer, with tensor shapes at every step
- Write scaled dot-product attention and multi-head attention from memory
- Explain every component of a modern block (RMSNorm, RoPE, GQA, SwiGLU) and why it replaced the 2017 original
- Compute parameter counts, FLOPs, memory and KV-cache size from a model config
- Explain MoE, MLA, sliding-window, linear attention and hybrid architectures, and the trade-offs that motivate them

## The architecture at a glance (modern decoder-only LLM)

```mermaid
flowchart TB
    T["Input text"] --> TOK["Tokenizer<br/>text → token IDs (B, T)"]
    TOK --> EMB["Token embedding<br/>(B, T) → (B, T, d)"]
    EMB --> BLK

    subgraph BLK["Transformer block × L"]
        direction TB
        N1["RMSNorm"] --> ATT["Causal multi-head self-attention<br/>(RoPE on Q, K · GQA · KV cache)"]
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"] --> FFN["Feed-forward / MLP<br/>SwiGLU, or Mixture-of-Experts"]
        FFN --> R2(("+"))
    end

    BLK --> NF["Final RMSNorm"]
    NF --> HEAD["LM head (unembedding)<br/>(B, T, d) → (B, T, V) logits"]
    HEAD --> SM["Softmax → P(next token)"]
    SM --> S["Sample → next token → append → repeat"]
```

(Residual connections: the input to each norm also skips ahead to the following ⊕.)

## Reading order

1. [Tokenization](01-tokenization.md): BPE, byte-level BPE, vocabularies, why tokenization causes weird failures
2. [Embeddings & Positional Encoding](02-embeddings-and-positions.md): sinusoidal, learned, **RoPE**, ALiBi, context extension (PI, YaRN)
3. [Attention](03-attention.md): the math, the √d scaling, causal masking, multi-head, MQA/GQA, the KV cache
4. [The Transformer Block](04-the-transformer-block.md): original vs. modern block; encoder, decoder, encoder–decoder
5. [Transformer Arithmetic](05-transformer-arithmetic.md): parameters, FLOPs (6ND), memory, KV-cache size, arithmetic intensity
6. [Architecture Variants](06-architecture-variants.md): MoE, MLA, sliding-window & sparse attention, state-space models, linear attention, hybrids, long context

## Hands-on

- [`code/02_bpe_tokenizer.py`](../code/02_bpe_tokenizer.py): train a byte-level BPE tokenizer
- [`code/03_attention_numpy.py`](../code/03_attention_numpy.py): attention, multi-head attention, RoPE and a full block forward pass in NumPy
- [`code/04_mini_gpt.py`](../code/04_mini_gpt.py): a trainable GPT in ~250 lines of PyTorch (new to PyTorch? do the [PyTorch walkthrough](../15-frameworks/03-pytorch-walkthrough.md) first)

## Must-read papers

- ⭐ Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- ⭐ Radford et al., [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019)
- ⭐ Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021)
- ⭐ Touvron et al., [LLaMA](https://arxiv.org/abs/2302.13971) (2023): the "modern block" recipe in one paper
- ⭐ Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021)
- Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) (2023)
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024): MLA + fine-grained MoE + FP8 + MTP

## Best visual explainers

- ⭐ Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) and [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)
- ⭐ 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.3blue1brown.com/lessons/gpt) and [Attention in transformers](https://www.3blue1brown.com/lessons/attention)
- Harvard NLP, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the paper, line by line in code
- Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Brendan Bycroft, [LLM Visualization](https://bbycroft.net/llm): interactive 3D walkthrough of every operation
- Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison): how current open models differ
