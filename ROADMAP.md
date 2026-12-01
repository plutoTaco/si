# Learning Roadmap

This is the order to work through the repo, with a checkpoint at the end of each stage. Times assume ~10 focused hours a week; halve them if full-time.

Prefer to start with video? [VIDEOS.md](VIDEOS.md) has a 16-hour core path and the best videos for each module, each paired with the chapter to read next.

```mermaid
flowchart TB
    S1["Stage 1 · Foundations<br/>00 Math · 01 ML/DL<br/>≈6 weeks"]
    S2["Stage 2 · How models work<br/>02 Transformers · 03 LLMs · 04 Foundation Models<br/>≈6 weeks"]
    S3["Stage 3 · How models are made<br/>05 Training & Alignment · 06 Reasoning<br/>≈6 weeks"]
    S4["Stage 4 · How models are served<br/>07 Inference & Serving<br/>≈2 weeks"]
    S5["Stage 5 · Building systems<br/>08 Context · 09 RAG · 10 Agents · 11 Harness<br/>17 Agentic Eng. · 18 LangChain & LangGraph<br/>≈12 weeks"]
    S6["Stage 6 · Safe & good in production<br/>12 Guardrails · 13 Evaluation · 14 LLMOps<br/>≈5 weeks"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S2 -. "fast track for app engineers" .-> S5
```

---

## Stage 1: Foundations (≈6 weeks)

**Read:** [16-neural-networks](16-neural-networks/) (the complete A–Z guide; start here if neural networks are new to you), then [00-math](00-math/) and [01-ml-foundations](01-ml-foundations/)
**Build:** [`code/01_micrograd.py`](code/01_micrograd.py): a scalar autograd engine and a tiny MLP. Then [`code/19_nn_from_scratch.py`](code/19_nn_from_scratch.py) (a full neural-network library in NumPy), [`code/20_activation_functions.py`](code/20_activation_functions.py) (activation functions and initialization) and [`code/21_eigenvectors.py`](code/21_eigenvectors.py) (eigenvectors, SVD and PCA), then [`code/09_conv_numpy.py`](code/09_conv_numpy.py) (convolutions), [`code/10_vae_gan.py`](code/10_vae_gan.py) (generative models), [`code/11_gnn_numpy.py`](code/11_gnn_numpy.py) (graph neural networks) and [`code/14_rl_numpy.py`](code/14_rl_numpy.py) (reinforcement learning).

**Checkpoint: you can**
- [ ] Multiply matrices in your head by shape: know what `(B, T, C) @ (C, 4C)` produces
- [ ] Derive the gradient of softmax + cross-entropy and explain why it is `p − y`
- [ ] Explain backprop as reverse-mode automatic differentiation on a computational graph
- [ ] Write the four backpropagation equations, build a small neural-network library from scratch (layers, losses, optimizers, training loop) and verify it with gradient checks
- [ ] Explain why AdamW, warmup, residual connections and normalization exist
- [ ] Sketch ReLU, GELU and SiLU with their derivatives, write SwiGLU, and explain which initialization each activation needs
- [ ] Explain what an eigenvector is geometrically, why the largest Hessian eigenvalue caps the learning rate at 2/λmax, and how PCA and truncated SVD use eigenvectors
- [ ] Explain why RNNs struggled with long sequences and what attention fixed
- [ ] Compute a convolution's output size, parameter count and receptive field, and explain why weight sharing suits images
- [ ] Derive the VAE's ELBO, explain the reparameterization trick, and explain why GANs can mode-collapse
- [ ] Write the GCN update, explain message passing and permutation equivariance, and explain over-smoothing
- [ ] Write the Bellman equations and the Q-learning update, explain exploration vs exploitation, and derive the policy gradient with a baseline

## Stage 2: How models work (≈6 weeks)

**Read:** [02-transformers](02-transformers/), [03-llms](03-llms/), [04-foundation-models](04-foundation-models/), and [15-frameworks](15-frameworks/) alongside (start with the PyTorch walkthrough before building the mini-GPT)
**Build:** [`code/17_pytorch_walkthrough.py`](code/17_pytorch_walkthrough.py) (and optionally [`code/18_tensorflow_walkthrough.py`](code/18_tensorflow_walkthrough.py)), [`code/02_bpe_tokenizer.py`](code/02_bpe_tokenizer.py), [`code/03_attention_numpy.py`](code/03_attention_numpy.py), [`code/04_mini_gpt.py`](code/04_mini_gpt.py), [`code/05_sampling.py`](code/05_sampling.py), [`code/15_model_sizing.py`](code/15_model_sizing.py)

**Checkpoint: you can**
- [ ] Write scaled dot-product attention from memory, with shapes and the causal mask
- [ ] Explain why we divide by √d_k
- [ ] Count the parameters of a GPT-style model from its config (≈ 12·L·d²)
- [ ] Estimate training FLOPs (≈ 6·N·D) and KV-cache size for a given model and context length
- [ ] Explain RoPE, GQA and MoE and why modern models use them
- [ ] Explain temperature, top-p and why greedy decoding repeats itself
- [ ] State the Chinchilla result and why production models are "over-trained" anyway
- [ ] Explain open-weight vs open-source vs closed models, read a model license, and decide between an API and self-hosting for a given use case, including GPU sizing and the cost break-even
- [ ] Write a PyTorch training loop from memory (autocast, clipping, LR schedule, eval, checkpoint), explain eager vs graph execution, and explain what `torch.compile` and `tf.function` do and why they retrace

## Stage 3: How models are made (≈6 weeks)

**Read:** [05-training](05-training/), [06-reasoning](06-reasoning/)
**Build:** [`code/13_distillation.py`](code/13_distillation.py), then fine-tune a small open model with LoRA on a task you care about ([projects/02](projects/02-fine-tune-and-distill.md)).

**Checkpoint: you can**
- [ ] Draw the full lifecycle: data → pretraining → mid-training → SFT → preference optimization → RL
- [ ] Explain data, tensor, pipeline and FSDP/ZeRO parallelism and when each is used
- [ ] Derive why LoRA saves memory and what rank means
- [ ] Explain RLHF with PPO, then explain DPO and why it removes the reward model
- [ ] Write the distillation loss with temperature, explain forward vs reverse KL for a small student, and choose between token-level, sequence-level and on-policy distillation
- [ ] Explain GRPO and RL from verifiable rewards and why it produced reasoning models
- [ ] Explain "System 1 vs System 2" in LLMs and how test-time compute trades for parameters

## Stage 4: How models are served (≈2 weeks)

**Read:** [07-inference](07-inference/)

**Checkpoint: you can**
- [ ] Explain why decode is memory-bandwidth-bound and prefill is compute-bound
- [ ] Explain FlashAttention, PagedAttention, continuous batching and prefix caching
- [ ] Explain speculative decoding and why it is lossless
- [ ] Pick a quantization scheme for a deployment and justify it
- [ ] Define TTFT, TPOT/ITL, throughput and goodput and know what moves each

## Stage 5: Building systems (≈12 weeks)

**Read:** [08-context-engineering](08-context-engineering/), [09-rag](09-rag/), [10-agents](10-agents/), [11-harness-engineering](11-harness-engineering/), then [17-agentic-engineering](17-agentic-engineering/) (the complete path, from the raw loop to world-class practice; its chapters 07–08 overlap with Stage 6), then [18-langchain-and-langgraph](18-langchain-and-langgraph/) (the most widely used open-source agent stack, and how industry builds with it; follow its [six-week study guide](18-langchain-and-langgraph/11-study-guide.md))
**Build:** [`code/06_rag_from_scratch.py`](code/06_rag_from_scratch.py), [`code/12_knowledge_graph.py`](code/12_knowledge_graph.py), [`code/22_agent_from_scratch.py`](code/22_agent_from_scratch.py) (the raw tool-use loop), [`code/07_agent_harness.py`](code/07_agent_harness.py), [`code/23_agent_engineering_lab.py`](code/23_agent_engineering_lab.py) (reliability, cost, durability and eval math), [`code/24_langgraph_from_scratch.py`](code/24_langgraph_from_scratch.py) (LangGraph's execution model rebuilt), [`code/25_langchain_langgraph.py`](code/25_langchain_langgraph.py) (the real libraries: agents, middleware, graphs, checkpoints, interrupts)

**Checkpoint: you can**
- [ ] Explain context rot and the techniques for managing a finite context budget
- [ ] Build a hybrid (BM25 + dense) retriever with reranking and measure recall@k
- [ ] Explain when you need RAG, when long context is enough, and when an agent should search instead
- [ ] Explain when a knowledge graph beats vector search, write a multi-hop Cypher query, and describe how to build a KG from text with LLMs
- [ ] Pick the simplest agent pattern for a problem (chain, router, orchestrator, evaluator-optimizer, autonomous loop)
- [ ] Design tools an agent can use well, and expose them over MCP
- [ ] Build an agent harness with a tool registry, permission checks, hooks, compaction and subagents
- [ ] Write the tool-use loop from scratch against the raw API, handling parallel calls, errors and every stop reason
- [ ] Make an agent survive a crash without repeating side effects, and report pass^k and cost per success for it
- [ ] Ship real work with a coding agent at professional quality: plan, test, verify, review
- [ ] Explain LangGraph's super-step model, reducers, `Send`, `Command` and interrupts, and build a `create_agent` agent with custom middleware and human approval
- [ ] Take a LangGraph app to production: durable checkpoints, idempotent side effects, LangSmith evals in CI, streaming UI, and a reasoned choice of when *not* to use the framework

## Stage 6: Safe & good in production (≈5 weeks)

**Read:** [12-guardrails-and-safety](12-guardrails-and-safety/), [13-evaluation](13-evaluation/), [14-production](14-production/)
**Build:** [`code/08_guardrails.py`](code/08_guardrails.py), [`code/16_refusal_direction_toy.py`](code/16_refusal_direction_toy.py), plus a capstone from [projects/](projects/) (pick by target role with the [guide](projects/README.md#choose-three-or-four-by-target-role))

**Checkpoint: you can**
- [ ] Explain direct vs indirect prompt injection and the "lethal trifecta"
- [ ] Explain abliteration (refusal directions, ablation, weight orthogonalization) and why safety controls for open-weight deployments must live outside the model
- [ ] Design layered guardrails (input, model, tool/permission, output, monitoring) for an agent
- [ ] Build an eval set from real failures, write a calibrated LLM judge, and gate releases in CI
- [ ] Instrument an LLM app with traces, cost and latency metrics, and set SLOs

---

## Skills matrix

Rate yourself 0–3 on each row (0 = never heard of it, 1 = can explain it, 2 = have built it, 3 = can teach it and debug it in production).

| Area | Skill | Module |
|------|-------|--------|
| Math | Linear algebra, gradients, probability, entropy/KL | 00 |
| Deep learning | Backprop, optimizers, normalization, initialization, CNNs, VAEs/GANs, GNNs | 01 |
| Reinforcement learning | MDPs, Bellman equations, bandits, Q-learning, policy gradients, actor-critic, PPO | 01 |
| Architecture | Attention, transformer block, RoPE, GQA/MLA, MoE, hybrid attention | 02 |
| LLM behavior | Objective, sampling, scaling laws, ICL | 03 |
| Model selection | Knowing the landscape, open vs closed trade-offs and licenses, multimodal, embeddings | 04 |
| Training | Data, pretraining, distributed training, PEFT | 05 |
| Post-training | SFT, RLHF, DPO, GRPO/RLVR, distillation | 05 |
| Reasoning | CoT, test-time compute, reasoning models | 06 |
| Inference | KV cache, kernels, quantization, speculative decoding, serving | 07 |
| Context | Prompting, context engineering, structured outputs, tool calling | 08 |
| Retrieval | Indexing, hybrid search, reranking, knowledge graphs, RAG evaluation | 09 |
| Agents | Patterns, tools, MCP, memory, multi-agent | 10 |
| Harnesses | Agent loop, permissions, hooks, guides/sensors, long-running agents | 11 |
| Agent frameworks | LangChain agents and middleware, LangGraph state, checkpoints and interrupts, LangSmith tracing and evals, deployment | 18 |
| Security | Threat modeling, prompt injection, guardrails, sandboxing | 12 |
| Evaluation | Benchmarks, LLM-as-judge, eval-driven development | 13 |
| Operations | Observability, cost/latency, reliability | 14 |
| Frameworks | PyTorch internals and training loops, TensorFlow/Keras, compilers, export and deployment, JAX basics | 15 |

A "world-class AI engineer" is roughly a 2+ across the board and a 3 in at least three areas.

## Recommended companion courses and books

| Resource | Best for |
|----------|----------|
| [3Blue1Brown: Essence of Linear Algebra & Neural Networks](https://www.3blue1brown.com/) | Geometric intuition (Stage 1–2) |
| [Mathematics for Machine Learning](https://mml-book.github.io/) (Deisenroth, Faisal, Ong) | Free math textbook (Stage 1) |
| [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (Prince, 2023) | Free, modern DL textbook (Stage 1–2) |
| [Andrej Karpathy: Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | Building micrograd → GPT by hand (Stage 1–2) |
| [Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/) | Building and training LMs end to end (Stage 2–3) |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Google DeepMind) | Systems view of training and inference on accelerators (Stage 3–4) |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face) | Distributed training in practice (Stage 3) |
| *Build a Large Language Model (From Scratch)*, Raschka (2024) | Code-first LLM construction (Stage 2–3) |
| *AI Engineering*, Chip Huyen (O'Reilly, 2025) | Building applications on foundation models (Stage 5–6) |
| [Lilian Weng's blog](https://lilianweng.github.io/) | Deep, well-referenced surveys on every topic here |
