# AI Engineering from First Principles

A structured, from-scratch curriculum for becoming a world-class AI engineer. It starts with the math, builds up to how transformers and large language models actually work, and ends with how production AI systems are built: training pipelines, reasoning models, inference, RAG, agents, harnesses, guardrails, evaluation and operations.

Every module explains the **why**, derives the **math** where it matters, draws the **architecture**, and points to the **primary papers** that define the field. A small set of runnable, dependency-light implementations lives in [`code/`](code/).

> **Status:** content reflects the state of the field as of late 2026. The field moves fast. The fundamentals (modules 00–05) change slowly; the systems material (modules 07–14) changes every few months. Each module lists primary sources so you can check what has changed.

---

## The map

```mermaid
flowchart LR
    subgraph F["Foundations"]
        M0["00 Math"] --> M1["01 ML & Deep Learning"]
        M16["16 Neural Networks A–Z"] -.-> M1
        M1 -.-> M15["15 Frameworks:<br/>PyTorch & TensorFlow"]
    end
    subgraph C["How models work"]
        M2["02 Transformers"] --> M3["03 LLMs"] --> M4["04 Foundation Models"]
    end
    subgraph T["How models are made"]
        M5["05 Training & Alignment"] --> M6["06 Reasoning: System 1 → System 2"]
    end
    subgraph S["How models are served"]
        M7["07 Inference & Serving"]
    end
    subgraph A["How systems are built"]
        M8["08 Prompt & Context Engineering"] --> M9["09 RAG"] --> M10["10 Agents"] --> M11["11 Harness Engineering"]
        M11 -.-> M17["17 Agentic Engineering:<br/>the complete path"]
        M17 -.-> M18["18 LangChain &<br/>LangGraph"]
    end
    subgraph P["How systems stay safe & good"]
        M12["12 Guardrails & Safety"] --> M13["13 Evaluation"] --> M14["14 Production / LLMOps"]
    end
    F --> C --> T --> S --> A --> P
```

## Modules

| # | Module | What you will understand |
|---|--------|--------------------------|
| 00 | [Math Foundations](00-math/) | Linear algebra, calculus & autodiff, probability, information theory, optimization, eigenvectors & the SVD (PCA, low rank, stability): exactly the parts deep learning uses |
| 01 | [ML & Deep Learning Foundations](01-ml-foundations/) | Learning from data, neural networks, backprop, training deep nets, sequence models before transformers, CNNs, autoencoders, VAEs and GANs, graph neural networks, reinforcement learning (MDPs, Q-learning, policy gradients, PPO) |
| 02 | [Transformers](02-transformers/) | Tokenization, embeddings, positional encoding (RoPE), attention math, the transformer block, parameter/FLOP/memory arithmetic, MoE, GQA/MLA, hybrid linear attention |
| 03 | [Large Language Models](03-llms/) | How an LLM works end to end, the language-modeling objective, decoding & sampling, scaling laws, in-context learning |
| 04 | [Foundation Models](04-foundation-models/) | The foundation-model paradigm, model landscape, open vs closed models (licenses, economics, safety), multimodal models (ViT, CLIP, VLMs, diffusion), and a nine-chapter [embedding models deep dive](04-foundation-models/03-embedding-models.md): similarity geometry and anisotropy, contrastive training (InfoNCE, hard negatives), Matryoshka and binary quantization, instruction-tuned, LLM-based and long-context embedders, ColBERT and SPLADE, CLIP-style multimodal embeddings, MTEB and its pitfalls, choosing, fine-tuning and serving, and how embeddings power RAG |
| 05 | [Training & Alignment](05-training/) | Data pipelines, pretraining, distributed training, fine-tuning & PEFT (LoRA), RLHF/DPO, RL for reasoning (GRPO, RLVR), knowledge distillation, synthetic data |
| 06 | [Reasoning: System 1 → System 2](06-reasoning/) | Fast vs slow thinking in models, chain-of-thought, test-time compute scaling, how reasoning models are built and where they fail |
| 07 | [Inference & Serving](07-inference/) | Prefill vs decode, KV cache, FlashAttention, PagedAttention, quantization, speculative decoding, batching and disaggregated serving |
| 08 | [Prompt & Context Engineering](08-context-engineering/) | Prompting that works, context as a scarce resource, context rot, compaction, structured outputs, tool calling |
| 09 | [Retrieval-Augmented Generation](09-rag/) | Sparse/dense/hybrid retrieval, ANN indexes, chunking, contextual retrieval, reranking, GraphRAG, agentic RAG, RAG evaluation, knowledge graphs |
| 10 | [Agents](10-agents/) | Workflows vs agents, ReAct and agent patterns, tool design, MCP & A2A, memory, multi-agent systems |
| 11 | [Harness Engineering](11-harness-engineering/) | Agent = Model + Harness: agent loop, tools, permissions, hooks, guides & sensors, compaction, subagents, long-running agents, building one from scratch |
| 12 | [Guardrails & Safety](12-guardrails-and-safety/) | Threat models (OWASP LLM & Agentic Top 10), prompt injection, layered guardrail architecture, secure-by-design agents, alignment & interpretability, abliteration and refusal directions |
| 13 | [Evaluation](13-evaluation/) | Benchmarks and their pitfalls, LLM-as-judge, eval-driven development, agent evals |
| 14 | [Production & LLMOps](14-production/) | Observability, tracing, cost & latency engineering, caching, routing, reliability patterns |
| 15 | [Deep Learning Frameworks](15-frameworks/) | How frameworks work inside (tensors, dispatch, autodiff, compilers), PyTorch and TensorFlow/Keras deep dives with complete walkthroughs, and how they compare with JAX. Read alongside modules 01–02 |
| 16 | [Neural Networks: The Complete A–Z Guide](16-neural-networks/) | Everything about neural networks in one path: what they are, how they learn (backprop in matrix form), building a full library from scratch, the architecture zoo, every major framework and tool, a practical training/debugging/deployment guide, an A–Z reference, and a complete guide to activation functions (ReLU to SwiGLU). A good entry point if neural networks are new to you |
| 17 | [Agentic Engineering](17-agentic-engineering/) | Building agents and engineering *with* agents, from the raw tool-use loop to world-class practice: tool and interface design, planning and multi-agent architectures, context and memory over long runs, reliability and durable execution, evaluating agents (pass^k), securing agents (Rule of Two, OWASP agentic Top 10), agentic coding, training agentic models, frameworks and protocols, and a skills roadmap |
| 18 | [LangChain & LangGraph](18-langchain-and-langgraph/) | The most widely used open-source agent stack in depth: LangChain 1.x (models, tools, structured output, `create_agent` and middleware), LangGraph (super-steps, state and reducers, `Send`, `Command`, checkpoints, interrupts, time travel, memory), architectures from agentic RAG to supervisors and Deep Agents, LangSmith tracing and evals, deployment, and how Klarna, J.P. Morgan, BlackRock, LinkedIn, Uber, Cisco and others build with it |

Supporting material:

- [ROADMAP.md](ROADMAP.md): a staged learning path with checkpoints and a skills matrix
- [papers/](papers/): an annotated reading list of the papers that define the field, ordered by priority
- [VIDEOS.md](VIDEOS.md): the best free videos and lecture courses for every module, with a 16-hour core path to start with
- [code/](code/): from-scratch implementations (autograd, BPE tokenizer, attention, mini-GPT, sampling, RAG, agent harness, guardrails, convolutions, VAE vs GAN, graph neural network, knowledge graph, distillation, reinforcement learning, model sizing and cost, refusal directions, complete PyTorch and TensorFlow walkthroughs, a NumPy neural-network library, an activation-function lab, an eigenvector and SVD lab, an agent built from the raw API, an agent-engineering lab, LangGraph rebuilt from scratch, a LangChain and LangGraph walkthrough, an embedding-models lab)
- [projects/](projects/): twelve résumé-grade portfolio projects (GPT from scratch, fine-tuning and distillation, production RAG, coding-agent harness, agent security, RL for reasoning, eval platform, inference optimization, distributed training, a LangGraph research agent, document extraction, interpretability), each with an architecture, milestones, metrics, sample résumé bullets and interview questions, plus a guide to choosing projects by target role
- [GLOSSARY.md](GLOSSARY.md): terms you will see everywhere

## How each module is organized

```
NN-module-name/
├── README.md          # overview, architecture diagram, learning objectives, reading order
├── 01-topic.md        # deep dives: intuition → math → architecture → practice
├── 02-topic.md
└── ...
```

Each deep dive follows the same pattern:

1. **Intuition**: what problem this solves and why it exists
2. **Mechanics & math**: the actual equations, with shapes
3. **Architecture**: diagrams of how the pieces fit
4. **In practice**: what engineers really do, defaults, pitfalls
5. **Key papers & resources**: primary sources, marked ⭐ for must-read
6. **Check yourself**: questions you should be able to answer

## How to use this repo

- **Starting from scratch?** Follow [ROADMAP.md](ROADMAP.md) in order. Do the exercises and run the code.
- **Already a software engineer shipping LLM features?** Read 02 → 03 → 07 for the mechanics, then 08 → 14 for systems. Go back to 00/01 when the math bites.
- **Interviewing?** Each module ends with "Check yourself" questions. If you can answer them all from memory with derivations, you are in good shape.

Math renders on GitHub (`$...$` and ```` ```math ```` blocks). Diagrams are [Mermaid](https://mermaid.js.org/) and render natively on GitHub.

## Running the code

```bash
cd code
python 01_micrograd.py
```

Most scripts need only Python 3.10+ and NumPy. `04_mini_gpt.py`, `10_vae_gan.py` and `17_pytorch_walkthrough.py` need PyTorch; `18_tensorflow_walkthrough.py` needs TensorFlow; `25_langchain_langgraph.py` needs `langchain`, `langgraph` and `langgraph-checkpoint-sqlite`. See [code/README.md](code/README.md).

## Core references used throughout

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Bommasani et al., [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258) (2021)
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022)
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022)
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- Li et al., [From System 1 to System 2: A Survey of Reasoning LLMs](https://arxiv.org/abs/2502.17419) (2025)
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024) and [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)
- OpenAI, [Harness engineering](https://openai.com/index/harness-engineering/) (2026)
- Böckeler, [Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026)
- OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/) and [Top 10 for Agentic Applications 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)

Full list: [papers/README.md](papers/README.md).

## License

[MIT](LICENSE). Linked papers, posts and external resources remain under their authors' own licenses.
