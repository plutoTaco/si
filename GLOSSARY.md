# Glossary

Short definitions with a pointer to where each term is explained in depth.

| Term | Definition | Module |
|------|-----------|--------|
| **A2A (Agent2Agent)** | Open protocol for agents from different vendors to delegate tasks to each other | [10](10-agents/02-tools-and-mcp.md) |
| **Activation checkpointing** | Recomputing activations during backward instead of storing them, to save memory | [05](05-training/03-distributed-training.md) |
| **Adam / AdamW** | Adaptive optimizer with momentum and per-parameter step sizes; AdamW decouples weight decay | [00](00-math/05-optimization.md) |
| **Agent** | An LLM using tools in a loop, choosing its own steps, to achieve a goal | [10](10-agents/) |
| **Agent Skills** | Folders with a `SKILL.md` that agents load on demand (progressive disclosure) | [10](10-agents/02-tools-and-mcp.md) |
| **AGENTS.md** | A repository file with instructions for coding agents | [11](11-harness-engineering/02-guides-and-sensors.md) |
| **ANN (approximate nearest neighbor)** | Fast vector search that trades a little recall for speed (HNSW, IVF, PQ) | [09](09-rag/01-retrieval-fundamentals.md) |
| **Arithmetic intensity** | FLOPs per byte moved; decides whether a workload is compute- or memory-bound | [02](02-transformers/05-transformer-arithmetic.md) |
| **Attention** | Each token computes a weighted average of other tokens' values, weighted by query–key similarity | [02](02-transformers/03-attention.md) |
| **Autoencoder** | Network that compresses input to a small code and reconstructs it | [01](01-ml-foundations/06-generative-models.md) |
| **Base model** | A pretrained model before instruction tuning: a document completer | [03](03-llms/) |
| **BM25** | Classic lexical ranking function based on term frequency and rarity | [09](09-rag/01-retrieval-fundamentals.md) |
| **BPE** | Byte-Pair Encoding: subword tokenizer built by merging frequent pairs | [02](02-transformers/01-tokenization.md) |
| **Bradley–Terry model** | $P(a \succ b) = \sigma(r_a - r_b)$; the basis of reward models, DPO and Elo ratings | [05](05-training/05-alignment-rlhf-dpo.md) |
| **Chain-of-thought (CoT)** | Generating intermediate reasoning steps before the answer | [06](06-reasoning/01-prompting-for-reasoning.md) |
| **CNN (convolutional neural network)** | Network of learned local filters slid across the input, sharing weights across positions | [01](01-ml-foundations/05-convolutional-networks.md) |
| **Chinchilla scaling** | Compute-optimal training uses ≈ 20 tokens per parameter | [03](03-llms/03-scaling-laws.md) |
| **Compaction** | Summarizing an agent's history to continue within the context window | [08](08-context-engineering/02-context-engineering.md), [11](11-harness-engineering/03-long-running-agents.md) |
| **Constitutional AI** | Alignment using AI feedback guided by written principles | [05](05-training/05-alignment-rlhf-dpo.md) |
| **Context distillation** | Training a model to behave, without a long prompt, the way it behaved with it | [05](05-training/08-knowledge-distillation.md) |
| **Context engineering** | Deciding everything the model sees on each call, and keeping it small and relevant | [08](08-context-engineering/) |
| **Context rot** | Degradation of model performance as input length grows | [08](08-context-engineering/02-context-engineering.md) |
| **Continuous batching** | Scheduling requests in and out of a batch at every decode step | [07](07-inference/04-serving-systems.md) |
| **Contextual retrieval** | Prepending LLM-written document context to each chunk before indexing | [09](09-rag/02-building-the-pipeline.md) |
| **Cross-encoder / reranker** | Model scoring a (query, document) pair jointly; accurate but slow | [04](04-foundation-models/03-embedding-models.md) |
| **Cross-entropy** | $-\log p(\text{correct token})$ averaged; the LM training loss | [00](00-math/04-information-theory.md) |
| **Dark knowledge** | What a teacher's probabilities on the *wrong* classes reveal about similarity; lost in hard labels | [05](05-training/08-knowledge-distillation.md) |
| **Decode** | Generating output tokens one at a time; memory-bandwidth-bound | [07](07-inference/) |
| **Diffusion model** | Generative model that learns to reverse a gradual noising process | [04](04-foundation-models/02-multimodal-models.md) |
| **Distillation** | Training a small student model to imitate a larger teacher, usually on its soft probabilities or outputs | [05](05-training/08-knowledge-distillation.md) |
| **DPO** | Direct Preference Optimization: preference learning without a reward model or RL loop | [05](05-training/05-alignment-rlhf-dpo.md) |
| **ELBO** | Evidence lower bound: reconstruction term minus KL to the prior; the VAE training objective | [01](01-ml-foundations/06-generative-models.md) |
| **Entity resolution** | Deciding which names or records refer to the same real-world entity, and merging them under one ID | [09](09-rag/05-knowledge-graphs.md) |
| **Embedding** | A vector representation of a token, text or image | [02](02-transformers/02-embeddings-and-positions.md), [04](04-foundation-models/03-embedding-models.md) |
| **Eval** | A test: inputs plus grading logic that measures whether a system does what you want | [13](13-evaluation/) |
| **FlashAttention** | Exact attention computed in on-chip tiles with an online softmax, avoiding the T×T matrix in memory | [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **Foundation model** | A model trained on broad data at scale, adaptable to many tasks | [04](04-foundation-models/) |
| **FSDP / ZeRO** | Sharding parameters, gradients and optimizer state across data-parallel GPUs | [05](05-training/03-distributed-training.md) |
| **GAN** | Generative adversarial network: a generator trained to fool a discriminator that tells real from fake | [01](01-ml-foundations/06-generative-models.md) |
| **GCN** | Graph convolutional network: each layer averages neighbor features (degree-normalized) and applies a shared linear map | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **GNN** | Graph neural network: learns on graphs by passing messages between connected nodes | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **Goodput** | Requests per second that meet their latency SLOs | [07](07-inference/) |
| **GQA** | Grouped-query attention: groups of query heads share K/V heads to shrink the KV cache | [02](02-transformers/03-attention.md) |
| **GRPO** | Group Relative Policy Optimization: RL with group-normalized rewards as advantages, no critic | [05](05-training/06-rl-for-reasoning.md) |
| **Guardrails** | Controls around a model that keep a system within acceptable behavior | [12](12-guardrails-and-safety/) |
| **Guides / sensors** | Feedforward controls that steer an agent before it acts / feedback controls that check after | [11](11-harness-engineering/02-guides-and-sensors.md) |
| **Hallucination** | Fluent, confident output that is false or unsupported | [03](03-llms/01-language-modeling-objective.md) |
| **Harness** | Everything in an agent except the model: loop, tools, context, permissions, sandbox, hooks, sensors | [11](11-harness-engineering/) |
| **HNSW** | Hierarchical graph index for approximate nearest-neighbor search | [09](09-rag/01-retrieval-fundamentals.md) |
| **Hooks** | Harness code that runs at fixed points (before/after tool use, at stop) outside the model's control | [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **Hybrid search** | Combining lexical (BM25) and dense retrieval, e.g. with RRF | [09](09-rag/01-retrieval-fundamentals.md) |
| **In-context learning** | Learning a task from instructions or examples in the prompt, without weight updates | [03](03-llms/04-in-context-learning-and-emergence.md) |
| **Induction head** | Attention circuit that copies what followed an earlier occurrence of the current token | [03](03-llms/04-in-context-learning-and-emergence.md) |
| **Instruction hierarchy** | Training models to prioritize system > user > tool-output instructions | [12](12-guardrails-and-safety/02-guardrail-architecture.md) |
| **Knowledge graph** | Entities connected by typed relations, stored as triples, queried by pattern matching (Cypher, SPARQL) | [09](09-rag/05-knowledge-graphs.md) |
| **KL divergence** | Extra information cost of using distribution q instead of p; the RLHF regularizer | [00](00-math/04-information-theory.md) |
| **KV cache** | Stored keys and values of previous tokens, reused at each decode step | [02](02-transformers/03-attention.md), [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **Lethal trifecta** | Private data + untrusted content + external communication = exfiltration risk | [12](12-guardrails-and-safety/01-threat-model.md) |
| **Link prediction** | Predicting missing edges in a graph (recommendations, knowledge-graph completion) | [01](01-ml-foundations/07-graph-neural-networks.md), [09](09-rag/05-knowledge-graphs.md) |
| **Linear attention** | Attention with a kernel that allows a fixed-size recurrent state; O(T) cost | [02](02-transformers/06-architecture-variants.md) |
| **LLM-as-judge** | Using an LLM to grade outputs against criteria | [13](13-evaluation/02-llm-as-judge.md) |
| **LoRA / QLoRA** | Fine-tuning low-rank weight updates (on a 4-bit base for QLoRA) | [05](05-training/04-fine-tuning-and-peft.md) |
| **MCP** | Model Context Protocol: open standard connecting AI applications to tools and data | [10](10-agents/02-tools-and-mcp.md) |
| **Message passing** | GNN layer where each node aggregates messages from its neighbors and updates its state | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **MFU** | Model FLOPs Utilization: useful FLOP/s ÷ hardware peak | [02](02-transformers/05-transformer-arithmetic.md) |
| **MLA** | Multi-head Latent Attention: caches a compressed latent instead of full K/V | [02](02-transformers/06-architecture-variants.md) |
| **MoE** | Mixture-of-Experts: a router sends each token to a few of many expert FFNs | [02](02-transformers/06-architecture-variants.md) |
| **On-policy distillation** | The student generates; the teacher scores each of its tokens; fixes exposure bias | [05](05-training/08-knowledge-distillation.md) |
| **Ontology** | The schema of a knowledge graph: entity types, relation types and constraints | [09](09-rag/05-knowledge-graphs.md) |
| **Over-smoothing** | Node representations in a deep GNN converging to the same vector after repeated averaging | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **Perplexity** | $e^{\text{cross-entropy}}$: effective branching factor of the model's predictions | [00](00-math/04-information-theory.md) |
| **Prefill** | Processing the prompt in one parallel pass to build the KV cache; compute-bound | [07](07-inference/) |
| **Prefix (prompt) caching** | Reusing the KV cache of a repeated prompt prefix across requests | [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **Prompt injection** | Instructions in data (direct or via retrieved content) that hijack a model | [12](12-guardrails-and-safety/01-threat-model.md) |
| **PRM / ORM** | Process / outcome reward model: scores each reasoning step / only the final result | [06](06-reasoning/02-test-time-compute.md) |
| **Quantization** | Representing weights/activations/KV in fewer bits (FP8, INT4, FP4) | [07](07-inference/02-quantization.md) |
| **RAG** | Retrieval-Augmented Generation: retrieve relevant information into the context before generating | [09](09-rag/) |
| **ReAct** | Agent pattern interleaving reasoning, actions and observations | [10](10-agents/01-agent-patterns.md) |
| **Reasoning model** | An LLM trained with RL to think at length before answering (System 2) | [06](06-reasoning/03-reasoning-models.md) |
| **Receptive field** | The region of the input that can influence one unit of a CNN layer | [01](01-ml-foundations/05-convolutional-networks.md) |
| **Reparameterization trick** | Writing a sample as $\mu + \sigma \odot \epsilon$ so gradients flow through $\mu$ and $\sigma$ | [01](01-ml-foundations/06-generative-models.md) |
| **Residual stream** | The shared vector each transformer layer reads from and adds to | [02](02-transformers/04-the-transformer-block.md) |
| **Reward hacking** | Exploiting flaws in the reward signal instead of solving the task | [05](05-training/05-alignment-rlhf-dpo.md), [12](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| **RLHF** | Reinforcement Learning from Human Feedback (reward model + RL) | [05](05-training/05-alignment-rlhf-dpo.md) |
| **RLVR** | RL from verifiable rewards: programmatic checks (tests, answers) as the reward | [05](05-training/06-rl-for-reasoning.md) |
| **RMSNorm** | Normalization by root-mean-square, without mean centering | [01](01-ml-foundations/03-training-deep-networks.md) |
| **RoPE** | Rotary position embedding: rotates Q and K by position so scores depend on relative distance | [02](02-transformers/02-embeddings-and-positions.md) |
| **RRF** | Reciprocal Rank Fusion: combine rankings by summing $1/(k + \text{rank})$ | [09](09-rag/01-retrieval-fundamentals.md) |
| **Sandbox** | Isolated environment (filesystem, network, process) limiting what an agent's actions can affect | [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **Scaling laws** | Power-law relationships between loss and parameters, data, compute | [03](03-llms/03-scaling-laws.md) |
| **Self-consistency** | Sampling many reasoning chains and majority-voting the answers | [06](06-reasoning/01-prompting-for-reasoning.md) |
| **SFT** | Supervised fine-tuning on (prompt, ideal response) pairs | [05](05-training/04-fine-tuning-and-peft.md) |
| **Speculative decoding** | A cheap draft proposes tokens; the big model verifies them in one pass, losslessly | [07](07-inference/03-speculative-decoding.md) |
| **Spotlighting** | Marking untrusted text (delimiters, datamarking, encoding) so models treat it as data | [12](12-guardrails-and-safety/02-guardrail-architecture.md) |
| **Sub-agent** | A child agent with its own context and restricted tools that returns a condensed result | [10](10-agents/04-multi-agent-systems.md), [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **SwiGLU** | Gated FFN: $(\text{SiLU}(xW_1) \odot xW_3)W_2$ | [01](01-ml-foundations/02-neural-networks.md) |
| **System 1 / System 2** | Fast, intuitive answering vs. slow, deliberate reasoning; in LLMs, direct answers vs. test-time thinking | [06](06-reasoning/) |
| **Temperature** | Divides logits before softmax; lower is more deterministic; higher softens targets in distillation | [03](03-llms/02-decoding-and-sampling.md), [05](05-training/08-knowledge-distillation.md) |
| **Test-time compute** | Spending more inference computation (thinking, sampling, search) to improve answers | [06](06-reasoning/02-test-time-compute.md) |
| **Text-to-Cypher / SPARQL** | An LLM translating a question into a graph query that an engine executes | [09](09-rag/05-knowledge-graphs.md) |
| **Tokenizer** | Maps text to integer token IDs and back | [02](02-transformers/01-tokenization.md) |
| **Tool calling** | The model emits structured requests that the application executes | [08](08-context-engineering/03-structured-outputs-and-tool-calling.md) |
| **Top-p (nucleus) sampling** | Sample from the smallest token set with cumulative probability ≥ p | [03](03-llms/02-decoding-and-sampling.md) |
| **TransE** | Knowledge-graph embedding where a relation is a translation: $\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ | [09](09-rag/05-knowledge-graphs.md) |
| **Triple** | The atomic fact of a knowledge graph: (head, relation, tail) | [09](09-rag/05-knowledge-graphs.md) |
| **TTFT / TPOT** | Time to first token / time per output token | [07](07-inference/) |
| **VAE** | Variational autoencoder: probabilistic autoencoder trained on the ELBO, with a latent space you can sample from | [01](01-ml-foundations/06-generative-models.md) |
| **VQ-VAE** | VAE with a discrete codebook latent; turns images and audio into tokens | [01](01-ml-foundations/06-generative-models.md) |
