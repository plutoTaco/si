# Glossary

Short definitions with a pointer to where each term is explained in depth.

| Term | Definition | Module |
|------|-----------|--------|
| **A2A (Agent2Agent)** | Open protocol for agents from different vendors to delegate tasks to each other | [10](10-agents/02-tools-and-mcp.md) |
| **Abliteration** | Removing a model's refusals without training by projecting a single 'refusal direction' out of its weights | [12](12-guardrails-and-safety/05-abliteration.md) |
| **Activation checkpointing** | Recomputing activations during backward instead of storing them, to save memory | [05](05-training/03-distributed-training.md) |
| **Activation function** | The nonlinearity applied after each layer's weighted sum; ReLU, GELU and SwiGLU are the common ones | [16](16-neural-networks/08-activation-functions.md) |
| **Activation steering** | Adding or removing a direction in a model's internal activations to change its behavior at inference | [12](12-guardrails-and-safety/05-abliteration.md) |
| **Actor-critic** | RL method that learns a policy (actor) together with a value function (critic) that supplies low-variance advantage estimates | [01](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |
| **Adam / AdamW** | Adaptive optimizer with momentum and per-parameter step sizes; AdamW decouples weight decay | [00](00-math/05-optimization.md) |
| **Advantage** | $A(s,a) = Q(s,a) - V(s)$: how much better an action is than the policy's average in that state | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **AG-UI** | Open protocol for streaming an agent's messages, tool calls and state to a user interface | [17](17-agentic-engineering/11-frameworks-protocols-and-platforms.md) |
| **Agent** | An LLM using tools in a loop, choosing its own steps, to achieve a goal | [10](10-agents/) |
| **Agent Skills** | Folders with a `SKILL.md` that agents load on demand (progressive disclosure) | [10](10-agents/02-tools-and-mcp.md) |
| **Agentic AI Foundation (AAIF)** | Linux Foundation body (Dec 2025) that hosts MCP, goose and AGENTS.md | [17](17-agentic-engineering/11-frameworks-protocols-and-platforms.md) |
| **Agentic engineering** | Building agents, and building software with coding agents while specifying, verifying and owning the result (vs vibe coding) | [17](17-agentic-engineering/01-what-is-agentic-engineering.md) |
| **AGENTS.md** | A repository file with instructions for coding agents | [11](11-harness-engineering/02-guides-and-sensors.md) |
| **Agent–computer interface (ACI)** | The tools and outputs an agent works through; designing them well changes results as much as the model does | [17](17-agentic-engineering/03-tools-and-the-agent-computer-interface.md) |
| **Anisotropy (embeddings)** | Vectors crowded into a narrow cone, so even unrelated texts have high cosine; fixed by centering, whitening or contrastive training | [04](04-foundation-models/embeddings/01-geometry-and-similarity.md) |
| **ANN (approximate nearest neighbor)** | Fast vector search that trades a little recall for speed (HNSW, IVF, PQ) | [09](09-rag/01-retrieval-fundamentals.md) |
| **Arithmetic intensity** | FLOPs per byte moved; decides whether a workload is compute- or memory-bound | [02](02-transformers/05-transformer-arithmetic.md) |
| **Attention** | Each token computes a weighted average of other tokens' values, weighted by query–key similarity | [02](02-transformers/03-attention.md) |
| **Autoencoder** | Network that compresses input to a small code and reconstructs it | [01](01-ml-foundations/06-generative-models.md) |
| **Base model** | A pretrained model before instruction tuning: a document completer | [03](03-llms/) |
| **Bellman equation** | Recursive definition of value: immediate reward plus the discounted value of the next state | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Bi-encoder** | Embedding model that encodes query and document separately, so documents can be indexed offline and searched by vector similarity | [04](04-foundation-models/03-embedding-models.md) |
| **Binary quantization (embeddings)** | Keeping one sign bit per dimension and comparing with Hamming distance: 32x smaller than float32, usually followed by rescoring | [04](04-foundation-models/embeddings/03-matryoshka-and-quantization.md) |
| **BM25** | Classic lexical ranking function based on term frequency and rarity | [09](09-rag/01-retrieval-fundamentals.md) |
| **BPE** | Byte-Pair Encoding: subword tokenizer built by merging frequent pairs | [02](02-transformers/01-tokenization.md) |
| **Bradley–Terry model** | $P(a \succ b) = \sigma(r_a - r_b)$; the basis of reward models, DPO and Elo ratings | [05](05-training/05-alignment-rlhf-dpo.md) |
| **Chain-of-thought (CoT)** | Generating intermediate reasoning steps before the answer | [06](06-reasoning/01-prompting-for-reasoning.md) |
| **Checkpointer (LangGraph)** | Saves a graph's state after every super-step per thread, enabling resume after crashes, human-in-the-loop pauses and time travel | [18](18-langchain-and-langgraph/05-persistence-hitl-and-memory.md) |
| **Chinchilla scaling** | Compute-optimal training uses ≈ 20 tokens per parameter | [03](03-llms/03-scaling-laws.md) |
| **CLIP** | Image and text encoders trained with a symmetric contrastive loss into one space, enabling cross-modal search and zero-shot classification | [04](04-foundation-models/02-multimodal-models.md), [04](04-foundation-models/embeddings/06-multimodal-embeddings.md) |
| **Closed (proprietary) model** | A model available only through an API or app; weights and training data stay private | [04](04-foundation-models/04-open-vs-closed-models.md) |
| **CNN (convolutional neural network)** | Network of learned local filters slid across the input, sharing weights across positions | [01](01-ml-foundations/05-convolutional-networks.md) |
| **ColBERT (late interaction)** | Keeps one vector per token and scores a document by summing each query token's best match (MaxSim) | [04](04-foundation-models/embeddings/05-late-interaction-and-sparse.md) |
| **Compaction** | Summarizing an agent's history to continue within the context window | [08](08-context-engineering/02-context-engineering.md), [11](11-harness-engineering/03-long-running-agents.md) |
| **Condition number** | Ratio of the largest to the smallest singular value (or Hessian eigenvalue); large values mean slow, fragile optimization | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **Constitutional AI** | Alignment using AI feedback guided by written principles | [05](05-training/05-alignment-rlhf-dpo.md) |
| **Context distillation** | Training a model to behave, without a long prompt, the way it behaved with it | [05](05-training/08-knowledge-distillation.md) |
| **Context engineering** | Deciding everything the model sees on each call, and keeping it small and relevant | [08](08-context-engineering/) |
| **Context rot** | Degradation of model performance as input length grows | [08](08-context-engineering/02-context-engineering.md) |
| **Contextual retrieval** | Prepending LLM-written document context to each chunk before indexing | [09](09-rag/02-building-the-pipeline.md) |
| **Continuous batching** | Scheduling requests in and out of a batch at every decode step | [07](07-inference/04-serving-systems.md) |
| **Contrastive learning** | Learning embeddings by pulling matching pairs together and pushing non-matching ones apart, usually with InfoNCE | [04](04-foundation-models/embeddings/02-contrastive-training.md) |
| **Cosine similarity** | $a \cdot b / (\lVert a \rVert \lVert b \rVert)$; on unit vectors it equals the dot product and ranks like L2 distance | [04](04-foundation-models/embeddings/01-geometry-and-similarity.md) |
| **Cross-encoder / reranker** | Model scoring a (query, document) pair jointly; accurate but slow | [04](04-foundation-models/03-embedding-models.md) |
| **Cross-entropy** | $-\log p(\text{correct token})$ averaged; the LM training loss | [00](00-math/04-information-theory.md) |
| **Dark knowledge** | What a teacher's probabilities on the *wrong* classes reveal about similarity; lost in hard labels | [05](05-training/08-knowledge-distillation.md) |
| **Decode** | Generating output tokens one at a time; memory-bandwidth-bound | [07](07-inference/) |
| **Deep Agents** | LangChain's open-source agent harness: planning, a virtual filesystem, subagents and context management on top of LangGraph | [18](18-langchain-and-langgraph/06-patterns-and-architectures.md) |
| **Diffusion model** | Generative model that learns to reverse a gradual noising process | [04](04-foundation-models/02-multimodal-models.md) |
| **Discount factor (γ)** | Weight on future rewards in RL; sets an effective horizon of about 1/(1 − γ) steps | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Dispatcher** | The part of a framework that routes each operator call through layers (autograd, autocast) to the right device kernel | [15](15-frameworks/02-pytorch-deep-dive.md) |
| **Distillation** | Training a small student model to imitate a larger teacher, usually on its soft probabilities or outputs | [05](05-training/08-knowledge-distillation.md) |
| **DPO** | Direct Preference Optimization: preference learning without a reward model or RL loop | [05](05-training/05-alignment-rlhf-dpo.md) |
| **DQN** | Deep Q-network: Q-learning with a neural network, experience replay and a target network | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Durable execution** | Recording each completed step in an event log so a crashed run resumes instead of repeating side effects | [17](17-agentic-engineering/06-reliability-and-durable-execution.md) |
| **Eager execution** | Running each operation immediately as Python executes it (define-by-run), as opposed to building a graph first | [15](15-frameworks/01-how-frameworks-work.md) |
| **Eigenvector / eigenvalue** | A direction a matrix only stretches ($A\mathbf{v} = \lambda\mathbf{v}$), and the stretch factor | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **ELBO** | Evidence lower bound: reconstruction term minus KL to the prior; the VAE training objective | [01](01-ml-foundations/06-generative-models.md) |
| **Embedding** | A vector representation of a token, text or image | [02](02-transformers/02-embeddings-and-positions.md), [04](04-foundation-models/03-embedding-models.md) |
| **Entity resolution** | Deciding which names or records refer to the same real-world entity, and merging them under one ID | [09](09-rag/05-knowledge-graphs.md) |
| **Eval** | A test: inputs plus grading logic that measures whether a system does what you want | [13](13-evaluation/) |
| **ExecuTorch** | PyTorch's runtime for running exported models on phones, edge and embedded devices | [15](15-frameworks/02-pytorch-deep-dive.md) |
| **Exploration vs exploitation** | The RL trade-off between trying actions to learn more and using the best-known action | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **FlashAttention** | Exact attention computed in on-chip tiles with an online softmax, avoiding the T×T matrix in memory | [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **Foundation model** | A model trained on broad data at scale, adaptable to many tasks | [04](04-foundation-models/) |
| **FSDP / ZeRO** | Sharding parameters, gradients and optimizer state across data-parallel GPUs | [05](05-training/03-distributed-training.md) |
| **GAN** | Generative adversarial network: a generator trained to fool a discriminator that tells real from fake | [01](01-ml-foundations/06-generative-models.md) |
| **GCN** | Graph convolutional network: each layer averages neighbor features (degree-normalized) and applies a shared linear map | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **GELU** | Smooth ReLU, $x\,\Phi(x)$; the activation in BERT, GPT-2/3 and ViT | [16](16-neural-networks/08-activation-functions.md) |
| **GLU (gated linear unit)** | An activation of one linear projection multiplied elementwise by a second projection; SwiGLU and GeGLU are the LLM versions | [16](16-neural-networks/08-activation-functions.md) |
| **GNN** | Graph neural network: learns on graphs by passing messages between connected nodes | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **Goodput** | Requests per second that meet their latency SLOs | [07](07-inference/) |
| **GQA** | Grouped-query attention: groups of query heads share K/V heads to shrink the KV cache | [02](02-transformers/03-attention.md) |
| **Gradient checking** | Verifying a backward pass by comparing it with finite-difference estimates of the gradient | [16](16-neural-networks/03-build-one-from-scratch.md) |
| **Graph break** | A point where `torch.compile` can't capture code into its graph and falls back to Python | [15](15-frameworks/02-pytorch-deep-dive.md) |
| **GRPO** | Group Relative Policy Optimization: RL with group-normalized rewards as advantages, no critic | [05](05-training/06-rl-for-reasoning.md) |
| **Guardrails** | Controls around a model that keep a system within acceptable behavior | [12](12-guardrails-and-safety/) |
| **Guides / sensors** | Feedforward controls that steer an agent before it acts / feedback controls that check after | [11](11-harness-engineering/02-guides-and-sensors.md) |
| **Hallucination** | Fluent, confident output that is false or unsupported | [03](03-llms/01-language-modeling-objective.md) |
| **Hard negative** | A non-relevant document that looks relevant, used in contrastive training; must be filtered because many are unlabeled positives | [04](04-foundation-models/embeddings/02-contrastive-training.md) |
| **Harness** | Everything in an agent except the model: loop, tools, context, permissions, sandbox, hooks, sensors | [11](11-harness-engineering/) |
| **HNSW** | Hierarchical graph index for approximate nearest-neighbor search | [09](09-rag/01-retrieval-fundamentals.md) |
| **Hooks** | Harness code that runs at fixed points (before/after tool use, at stop) outside the model's control | [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **Hybrid search** | Combining lexical (BM25) and dense retrieval, e.g. with RRF | [09](09-rag/01-retrieval-fundamentals.md) |
| **Hyperparameter** | A setting you choose rather than learn (learning rate, batch size, depth); the learning rate matters most | [16](16-neural-networks/06-practical-guide.md) |
| **Idempotency key** | A unique key sent with a side-effecting request so retries are recognized and not applied twice | [17](17-agentic-engineering/06-reliability-and-durable-execution.md) |
| **In-context learning** | Learning a task from instructions or examples in the prompt, without weight updates | [03](03-llms/04-in-context-learning-and-emergence.md) |
| **Induction head** | Attention circuit that copies what followed an earlier occurrence of the current token | [03](03-llms/04-in-context-learning-and-emergence.md) |
| **InfoNCE** | Contrastive loss: softmax cross-entropy over one positive and many negatives, scaled by a temperature | [04](04-foundation-models/embeddings/02-contrastive-training.md) |
| **Instruction hierarchy** | Training models to prioritize system > user > tool-output instructions | [12](12-guardrails-and-safety/02-guardrail-architecture.md) |
| **Interrupt (LangGraph)** | `interrupt()` pauses a run and saves it so a human can answer; `Command(resume=...)` continues it, re-running the node from the top | [18](18-langchain-and-langgraph/05-persistence-hitl-and-memory.md) |
| **Keras 3** | High-level deep learning API whose models run on TensorFlow, JAX or PyTorch backends | [15](15-frameworks/04-tensorflow-deep-dive.md) |
| **Kernel (compute)** | A concrete implementation of an operator for a specific device and dtype, e.g. a cuBLAS matrix multiply | [15](15-frameworks/01-how-frameworks-work.md) |
| **KL divergence** | Extra information cost of using distribution q instead of p; the RLHF regularizer | [00](00-math/04-information-theory.md) |
| **Knowledge graph** | Entities connected by typed relations, stored as triples, queried by pattern matching (Cypher, SPARQL) | [09](09-rag/05-knowledge-graphs.md) |
| **KV cache** | Stored keys and values of previous tokens, reused at each decode step | [02](02-transformers/03-attention.md), [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **LangChain** | Open-source framework with a uniform interface to model providers, tools, structured output and `create_agent` with middleware | [18](18-langchain-and-langgraph/02-langchain-fundamentals.md) |
| **LangGraph** | Open-source runtime for stateful agents and workflows as graphs over typed state, with checkpoints, interrupts and streaming | [18](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| **LangSmith** | LangChain's commercial platform for tracing, evaluating, monitoring and deploying agents; works with or without LangChain | [18](18-langchain-and-langgraph/07-langsmith-observability-and-evals.md) |
| **Late chunking** | Embedding a whole document with a long-context model, then pooling token vectors per chunk so each chunk keeps document context | [04](04-foundation-models/embeddings/04-instruction-llm-and-long-context.md) |
| **LCEL (LangChain Expression Language)** | Composing runnables (prompt, model, parser) with the pipe operator into pipelines that support streaming, batching, retries and fallbacks | [18](18-langchain-and-langgraph/02-langchain-fundamentals.md) |
| **Lethal trifecta** | Private data + untrusted content + external communication = exfiltration risk | [12](12-guardrails-and-safety/01-threat-model.md) |
| **Linear attention** | Attention with a kernel that allows a fixed-size recurrent state; O(T) cost | [02](02-transformers/06-architecture-variants.md) |
| **Link prediction** | Predicting missing edges in a graph (recommendations, knowledge-graph completion) | [01](01-ml-foundations/07-graph-neural-networks.md), [09](09-rag/05-knowledge-graphs.md) |
| **LiteRT** | Google's on-device runtime (formerly TensorFlow Lite) for `.tflite` models | [15](15-frameworks/04-tensorflow-deep-dive.md) |
| **LLM-as-judge** | Using an LLM to grade outputs against criteria | [13](13-evaluation/02-llm-as-judge.md) |
| **LoRA / QLoRA** | Fine-tuning low-rank weight updates (on a 4-bit base for QLoRA) | [05](05-training/04-fine-tuning-and-peft.md) |
| **Marginal risk** | The extra risk a model release adds beyond what existing models and tools already allow; the main frame for open-weights safety | [04](04-foundation-models/04-open-vs-closed-models.md) |
| **Matryoshka embeddings (MRL)** | Embeddings trained so every prefix of the vector is itself a usable embedding, allowing truncation | [04](04-foundation-models/embeddings/03-matryoshka-and-quantization.md) |
| **MCP** | Model Context Protocol: open standard connecting AI applications to tools and data | [10](10-agents/02-tools-and-mcp.md) |
| **MDP** | Markov decision process: states, actions, transition probabilities, rewards and a discount factor | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Message passing** | GNN layer where each node aggregates messages from its neighbors and updates its state | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **MFU** | Model FLOPs Utilization: useful FLOP/s ÷ hardware peak | [02](02-transformers/05-transformer-arithmetic.md) |
| **Middleware (agents)** | Hooks that run before, after or around an agent's model and tool calls, used for context engineering, guardrails, approvals and budgets | [18](18-langchain-and-langgraph/03-agents-and-middleware.md) |
| **MLA** | Multi-head Latent Attention: caches a compressed latent instead of full K/V | [02](02-transformers/06-architecture-variants.md) |
| **Modality gap** | Image and text embeddings from contrastive models occupying separate regions of the shared space | [04](04-foundation-models/embeddings/06-multimodal-embeddings.md) |
| **MoE** | Mixture-of-Experts: a router sends each token to a few of many expert FFNs | [02](02-transformers/06-architecture-variants.md) |
| **MTEB** | Massive Text Embedding Benchmark: the standard embedding leaderboard across retrieval, STS, classification, clustering and more | [04](04-foundation-models/embeddings/07-benchmarking-and-mteb.md) |
| **Multi-armed bandit** | One-state RL problem of choosing among options with unknown payoffs; basis of adaptive A/B tests and routing | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Neural network** | A function built from layers of weighted sums and nonlinearities, trained by gradient descent | [16](16-neural-networks/) |
| **On-policy distillation** | The student generates; the teacher scores each of its tokens; fixes exposure bias | [05](05-training/08-knowledge-distillation.md) |
| **Ontology** | The schema of a knowledge graph: entity types, relation types and constraints | [09](09-rag/05-knowledge-graphs.md) |
| **Open-source AI (OSI definition)** | A model released with weights, full training and inference code, and detailed training-data information under terms that allow use, study, modification and sharing | [04](04-foundation-models/04-open-vs-closed-models.md) |
| **Open-weight model** | A model whose weights can be downloaded and run, under a license that may restrict some uses; usually without training data | [04](04-foundation-models/04-open-vs-closed-models.md) |
| **Operator fusion** | Combining several operations into one kernel so intermediates stay in fast on-chip memory | [15](15-frameworks/01-how-frameworks-work.md) |
| **Over-smoothing** | Node representations in a deep GNN converging to the same vector after repeated averaging | [01](01-ml-foundations/07-graph-neural-networks.md) |
| **pass@k / pass^k** | Probability that at least one of k attempts succeeds / that all k succeed; pass^k measures reliability | [17](17-agentic-engineering/07-evaluating-agents.md) |
| **PCA (principal component analysis)** | Projecting data onto the top eigenvectors of its covariance matrix, the directions of greatest variance | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **Perplexity** | $e^{\text{cross-entropy}}$: effective branching factor of the model's predictions | [00](00-math/04-information-theory.md) |
| **Policy gradient** | Optimizing a policy directly by raising the log-probability of actions in proportion to their advantage | [01](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |
| **Pooling (embeddings)** | Turning per-token vectors into one text vector: mean, [CLS], last token or a learned attention layer | [04](04-foundation-models/embeddings/01-geometry-and-similarity.md) |
| **Power iteration** | Finding a matrix's top eigenvector by repeatedly multiplying by the matrix and normalizing | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **PPO** | Proximal Policy Optimization: policy gradient with a clipped probability ratio so each update stays small | [01](01-ml-foundations/09-deep-rl-and-policy-gradients.md), [05](05-training/05-alignment-rlhf-dpo.md) |
| **Prefill** | Processing the prompt in one parallel pass to build the KV cache; compute-bound | [07](07-inference/) |
| **Prefix (prompt) caching** | Reusing the KV cache of a repeated prompt prefix across requests | [07](07-inference/01-kv-cache-and-attention-kernels.md) |
| **PRM / ORM** | Process / outcome reward model: scores each reasoning step / only the final result | [06](06-reasoning/02-test-time-compute.md) |
| **Programmatic tool calling** | The model writes code that calls tools in a sandbox, so intermediate results stay out of its context | [17](17-agentic-engineering/03-tools-and-the-agent-computer-interface.md) |
| **Prompt injection** | Instructions in data (direct or via retrieved content) that hijack a model | [12](12-guardrails-and-safety/01-threat-model.md) |
| **Q-learning** | Off-policy RL that learns optimal action values from experience: $Q \leftarrow Q + \alpha[r + \gamma \max Q' - Q]$ | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Quantization** | Representing weights/activations/KV in fewer bits (FP8, INT4, FP4) | [07](07-inference/02-quantization.md) |
| **RAG** | Retrieval-Augmented Generation: retrieve relevant information into the context before generating | [09](09-rag/) |
| **ReAct** | Agent pattern interleaving reasoning, actions and observations | [10](10-agents/01-agent-patterns.md) |
| **Reasoning model** | An LLM trained with RL to think at length before answering (System 2) | [06](06-reasoning/03-reasoning-models.md) |
| **Receptive field** | The region of the input that can influence one unit of a CNN layer | [01](01-ml-foundations/05-convolutional-networks.md) |
| **Reducer (LangGraph)** | Function that merges a state key's updates, e.g. appending messages; required when parallel nodes write the same key | [18](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| **Refusal direction** | The direction in the residual stream that largely controls whether a chat model refuses, found by a difference of means | [12](12-guardrails-and-safety/05-abliteration.md) |
| **ReLU** | $\max(0, x)$; the default hidden-layer activation in MLPs and CNNs | [16](16-neural-networks/08-activation-functions.md) |
| **Reparameterization trick** | Writing a sample as $\mu + \sigma \odot \epsilon$ so gradients flow through $\mu$ and $\sigma$ | [01](01-ml-foundations/06-generative-models.md) |
| **Residual stream** | The shared vector each transformer layer reads from and adds to | [02](02-transformers/04-the-transformer-block.md) |
| **Reward hacking** | Exploiting flaws in the reward signal instead of solving the task | [05](05-training/05-alignment-rlhf-dpo.md), [12](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| **RLHF** | Reinforcement Learning from Human Feedback (reward model + RL) | [05](05-training/05-alignment-rlhf-dpo.md) |
| **RLVR** | RL from verifiable rewards: programmatic checks (tests, answers) as the reward | [05](05-training/06-rl-for-reasoning.md) |
| **RMSNorm** | Normalization by root-mean-square, without mean centering | [01](01-ml-foundations/03-training-deep-networks.md) |
| **RoPE** | Rotary position embedding: rotates Q and K by position so scores depend on relative distance | [02](02-transformers/02-embeddings-and-positions.md) |
| **RRF** | Reciprocal Rank Fusion: combine rankings by summing $1/(k + \text{rank})$ | [09](09-rag/01-retrieval-fundamentals.md) |
| **Rule of Two (agents)** | Meta's guideline: in one session an agent should have at most two of untrusted input, sensitive access, external actions | [17](17-agentic-engineering/08-securing-agents.md) |
| **Safetensors** | A safe file format for model weights; unlike pickle-based checkpoints, loading it cannot execute code | [04](04-foundation-models/04-open-vs-closed-models.md) |
| **Sandbox** | Isolated environment (filesystem, network, process) limiting what an agent's actions can affect | [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **SavedModel** | TensorFlow's portable model format (graphs, weights, signatures) used by TF Serving and converters | [15](15-frameworks/04-tensorflow-deep-dive.md) |
| **Scaling laws** | Power-law relationships between loss and parameters, data, compute | [03](03-llms/03-scaling-laws.md) |
| **Self-consistency** | Sampling many reasoning chains and majority-voting the answers | [06](06-reasoning/01-prompting-for-reasoning.md) |
| **SFT** | Supervised fine-tuning on (prompt, ideal response) pairs | [05](05-training/04-fine-tuning-and-peft.md) |
| **SiLU / Swish** | $x\,\sigma(x)$; the gate inside SwiGLU, also used in EfficientNet, YOLO and Mamba | [16](16-neural-networks/08-activation-functions.md) |
| **Singular value decomposition (SVD)** | $M = U\Sigma V^\top$: any matrix as rotate, stretch, rotate; truncating it gives the best low-rank approximation | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **Softmax** | Turns a vector of scores into probabilities that sum to 1; used for outputs, attention and routing | [16](16-neural-networks/08-activation-functions.md) |
| **Spectral radius** | The largest absolute eigenvalue of a matrix; above 1, repeated multiplication explodes, below 1 it vanishes | [00](00-math/06-eigenvectors-and-the-svd.md) |
| **Speculative decoding** | A cheap draft proposes tokens; the big model verifies them in one pass, losslessly | [07](07-inference/03-speculative-decoding.md) |
| **SPLADE** | Learned sparse retrieval: weights over the vocabulary, with expansion terms, searched with an inverted index | [04](04-foundation-models/embeddings/05-late-interaction-and-sparse.md) |
| **Spotlighting** | Marking untrusted text (delimiters, datamarking, encoding) so models treat it as data | [12](12-guardrails-and-safety/02-guardrail-architecture.md) |
| **Squared ReLU** | $\max(0, x)^2$; a sparse activation used in Primer and Nemotron-H | [16](16-neural-networks/08-activation-functions.md) |
| **Strides** | How many elements to skip in memory per step along each tensor dimension; lets views and transposes avoid copies | [15](15-frameworks/01-how-frameworks-work.md) |
| **Sub-agent** | A child agent with its own context and restricted tools that returns a condensed result | [10](10-agents/04-multi-agent-systems.md), [11](11-harness-engineering/01-anatomy-of-a-harness.md) |
| **Super-step (Pregel)** | One round of LangGraph execution: triggered nodes run in parallel on the same snapshot, updates merge, a checkpoint is saved | [18](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| **SwiGLU** | Gated FFN: $(\text{SiLU}(xW_1) \odot xW_3)W_2$ | [01](01-ml-foundations/02-neural-networks.md) |
| **System 1 / System 2** | Fast, intuitive answering vs. slow, deliberate reasoning; in LLMs, direct answers vs. test-time thinking | [06](06-reasoning/) |
| **Taint tracking** | Labeling values with their source so untrusted data can't drive sensitive actions (as in CaMeL) | [17](17-agentic-engineering/08-securing-agents.md) |
| **Temperature** | Divides logits before softmax; lower is more deterministic; higher softens targets in distillation | [03](03-llms/02-decoding-and-sampling.md), [05](05-training/08-knowledge-distillation.md) |
| **Test-time compute** | Spending more inference computation (thinking, sampling, search) to improve answers | [06](06-reasoning/02-test-time-compute.md) |
| **Text-to-Cypher / SPARQL** | An LLM translating a question into a graph query that an engine executes | [09](09-rag/05-knowledge-graphs.md) |
| **tf.function** | TensorFlow decorator that traces Python into an optimized graph (with AutoGraph for control flow) | [15](15-frameworks/04-tensorflow-deep-dive.md) |
| **Tokenizer** | Maps text to integer token IDs and back | [02](02-transformers/01-tokenization.md) |
| **Tool calling** | The model emits structured requests that the application executes | [08](08-context-engineering/03-structured-outputs-and-tool-calling.md) |
| **Tool search** | Deferring most tool definitions and letting the agent search for and load the ones it needs | [17](17-agentic-engineering/03-tools-and-the-agent-computer-interface.md) |
| **Top-p (nucleus) sampling** | Sample from the smallest token set with cumulative probability ≥ p | [03](03-llms/02-decoding-and-sampling.md) |
| **torch.compile** | PyTorch's compiler: captures graphs from Python bytecode (Dynamo) and generates fused kernels (Inductor) | [15](15-frameworks/02-pytorch-deep-dive.md) |
| **TransE** | Knowledge-graph embedding where a relation is a translation: $\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ | [09](09-rag/05-knowledge-graphs.md) |
| **Triple** | The atomic fact of a knowledge graph: (head, relation, tail) | [09](09-rag/05-knowledge-graphs.md) |
| **TTFT / TPOT** | Time to first token / time per output token | [07](07-inference/) |
| **Universal approximation theorem** | A one-hidden-layer network can approximate any continuous function on a bounded domain, given enough units | [16](16-neural-networks/01-what-is-a-neural-network.md) |
| **VAE** | Variational autoencoder: probabilistic autoencoder trained on the ELBO, with a latent space you can sample from | [01](01-ml-foundations/06-generative-models.md) |
| **Value function** | Expected future return from a state ($V$) or a state–action pair ($Q$) under a policy | [01](01-ml-foundations/08-reinforcement-learning.md) |
| **Vibe coding** | Prompting an AI for code and accepting it without really reading or testing it; fine for throwaway prototypes | [17](17-agentic-engineering/01-what-is-agentic-engineering.md) |
| **VQ-VAE** | VAE with a discrete codebook latent; turns images and audio into tokens | [01](01-ml-foundations/06-generative-models.md) |
| **Weight initialization (He / Xavier)** | Choosing the scale of random starting weights so activations stay well-scaled through depth | [16](16-neural-networks/02-how-neural-networks-learn.md) |
| **XLA** | Google's compiler for linear algebra graphs; used by JAX, TensorFlow (`jit_compile`) and TPUs | [15](15-frameworks/04-tensorflow-deep-dive.md) |
