# Code: Build It to Understand It

Small, readable implementations of the core ideas in this curriculum. Each script is self-contained, prints what it's doing, and includes checks (`assert`s) that verify the math or the behavior.

| Script | Builds | Module | Needs |
|--------|--------|--------|-------|
| [`01_micrograd.py`](01_micrograd.py) | Reverse-mode autodiff (backprop) from scratch; gradient checks; an MLP trained with it | [00](../00-math/02-calculus-and-autodiff.md), [01](../01-ml-foundations/02-neural-networks.md) | stdlib |
| [`02_bpe_tokenizer.py`](02_bpe_tokenizer.py) | Byte-level BPE tokenizer trained on this repo; lossless round-trip; shows why non-English text costs more tokens | [02](../02-transformers/01-tokenization.md) | stdlib |
| [`03_attention_numpy.py`](03_attention_numpy.py) | Scaled dot-product attention, causal mask, the √d scaling, RoPE (relative-position check), GQA, RMSNorm, SwiGLU, a full block, and a KV cache that matches the full forward pass | [02](../02-transformers/03-attention.md) | numpy |
| [`04_mini_gpt.py`](04_mini_gpt.py) | A modern GPT (RMSNorm, RoPE, causal attention, SwiGLU, tied embeddings) trained on this repo's text with AdamW, warmup + cosine, clipping; then sampling | [02](../02-transformers/04-the-transformer-block.md), [05](../05-training/02-pretraining.md) | torch |
| [`05_sampling.py`](05_sampling.py) | Temperature, top-k, top-p, min-p, repetition penalty, entropy | [03](../03-llms/02-decoding-and-sampling.md) | numpy |
| [`06_rag_from_scratch.py`](06_rag_from_scratch.py) | BM25, a vector index, Reciprocal Rank Fusion, query rewriting, recall@k/MRR evaluation, a grounded prompt | [09](../09-rag/01-retrieval-fundamentals.md) | numpy |
| [`07_agent_harness.py`](07_agent_harness.py) | An agent harness: loop, tool registry, sandbox, permissions, hooks/sensors, stop checks, compaction, sub-agents, tracing. Offline scripted mode or live Claude | [11](../11-harness-engineering/04-build-a-harness.md) | stdlib (`anthropic` for `--live`) |
| [`08_guardrails.py`](08_guardrails.py) | Layered guardrails (input heuristics, spotlighting, action policy, output sanitization) evaluated on attack and benign cases | [12](../12-guardrails-and-safety/02-guardrail-architecture.md) | stdlib |
| [`09_conv_numpy.py`](09_conv_numpy.py) | Convolution forward (loops and im2col) and backward with gradient checks, pooling, receptive fields, parameter and FLOP counts, an edge detector | [01](../01-ml-foundations/05-convolutional-networks.md) | numpy |
| [`10_vae_gan.py`](10_vae_gan.py) | A VAE (ELBO, reparameterization) and a GAN (non-saturating loss) on the same data, measured for sharpness vs mode coverage | [01](../01-ml-foundations/06-generative-models.md) | torch |
| [`11_gnn_numpy.py`](11_gnn_numpy.py) | A 2-layer GCN with a hand-written backward pass; semi-supervised node classification vs an MLP; permutation equivariance; over-smoothing | [01](../01-ml-foundations/07-graph-neural-networks.md) | numpy |
| [`12_knowledge_graph.py`](12_knowledge_graph.py) | Entity resolution, a triple store with pattern queries, multi-hop paths, LLM-ready graph context, TransE link prediction | [09](../09-rag/05-knowledge-graphs.md) | numpy |
| [`13_distillation.py`](13_distillation.py) | Dark knowledge and temperature, the KD gradient (checked numerically), forward vs reverse KL, and a teacher → student comparison of hard labels, soft labels and a transfer set | [05](../05-training/08-knowledge-distillation.md) | numpy |
| [`14_rl_numpy.py`](14_rl_numpy.py) | Bandits (greedy, ε-greedy, UCB, Thompson sampling), value iteration, Q-learning and REINFORCE with a baseline on one slippery gridworld | [01](../01-ml-foundations/08-reinforcement-learning.md) | numpy |
| [`15_model_sizing.py`](15_model_sizing.py) | GPU memory for open models (weights + KV cache, by precision), GPUs needed, and self-hosting vs API cost break-even | [04](../04-foundation-models/04-open-vs-closed-models.md) | stdlib |
| [`16_refusal_direction_toy.py`](16_refusal_direction_toy.py) | The linear algebra of abliteration on synthetic activations: difference-of-means direction, ablation, weight orthogonalization (checked equivalent), activation addition. No real model | [12](../12-guardrails-and-safety/05-abliteration.md) | numpy |
| [`17_pytorch_walkthrough.py`](17_pytorch_walkthrough.py) | A complete PyTorch tour: tensors and views, autograd (custom Function, hooks), `nn.Module`, Dataset/DataLoader, a production training loop (AdamW groups, warmup + cosine, autocast, clipping, eval, checkpoint/resume), `torch.compile`, `torch.export`, the profiler | [15](../15-frameworks/03-pytorch-walkthrough.md) | torch |
| [`18_tensorflow_walkthrough.py`](18_tensorflow_walkthrough.py) | A complete TensorFlow + Keras 3 tour: tensors and variables, GradientTape, `tf.function` tracing and AutoGraph, `tf.data`, three ways to build Keras models, `fit` with callbacks, a custom training loop, mixed precision, `.keras`/SavedModel/LiteRT export | [15](../15-frameworks/05-tensorflow-walkthrough.md) | tensorflow |
| [`19_nn_from_scratch.py`](19_nn_from_scratch.py) | A complete neural-network library in NumPy: Linear, ReLU/Tanh/Sigmoid, Dropout, BatchNorm, Sequential, cross-entropy and MSE, SGD+momentum and AdamW, gradient checks, save/load; solves XOR, fits sin(x), classifies spirals | [16](../16-neural-networks/03-build-one-from-scratch.md) | numpy |
| [`20_activation_functions.py`](20_activation_functions.py) | 20 activations with gradient-checked derivatives; signal propagation through 50 layers per activation and init; dead ReLUs; SwiGLU and other GLUs vs plain MLPs at equal parameters; approximation errors; sparsity; stable softmax and soft-capping; SwiGLU outlier growth and gpt-oss clamping | [16](../16-neural-networks/08-activation-functions.md) | numpy |
| [`21_eigenvectors.py`](21_eigenvectors.py) | Eigenvectors and the SVD: geometry, power iteration, diagonalization, the spectral theorem, RoPE rotations, PageRank, PCA, Eckart–Young low rank, spectral radius, the 2/λmax learning-rate limit, graph Laplacians and over-smoothing, attention rank collapse | [00](../00-math/06-eigenvectors-and-the-svd.md) | numpy |
| [`22_agent_from_scratch.py`](22_agent_from_scratch.py) | The raw tool-use loop over the Claude Messages API: strict tool schemas, parallel read-only calls, errors returned as data, input validation, a path sandbox, an approval gate, every stop reason. Offline with a scripted model, or `--live` | [17](../17-agentic-engineering/02-the-agent-loop-from-scratch.md) | stdlib (`anthropic` for `--live`) |
| [`23_agent_engineering_lab.py`](23_agent_engineering_lab.py) | The engineering math of agents, simulated and checked: compounding errors and verification, pass@k vs pass^k, three architectures compared, caching and compaction cost, durable execution through a crash, taint tracking and the Rule of Two, loop detection, an eval harness with state-based graders | [17](../17-agentic-engineering/06-reliability-and-durable-execution.md) | stdlib |
| [`24_langgraph_from_scratch.py`](24_langgraph_from_scratch.py) | LangGraph's execution model in plain Python: typed state with reducers, nodes, conditional edges, Pregel-style super-steps, `Send` fan-out, `Command` routing, checkpoints, `interrupt()` and resume, history, time travel and forking, the recursion limit | [18](../18-langchain-and-langgraph/04-langgraph-fundamentals.md) | stdlib |
| [`25_langchain_langgraph.py`](25_langchain_langgraph.py) | The real libraries, offline with scripted models: LCEL, `@tool`, structured output, `create_agent` with middleware and human approval, a custom `StateGraph` (routing, `Send`, `Command`, retries, streaming), SQLite checkpoints surviving a restart, a memory store, the functional API. `--live` runs on Claude | [18](../18-langchain-and-langgraph/README.md) | `langchain`, `langgraph`, `langgraph-checkpoint-sqlite` |
| [`26_embeddings_from_scratch.py`](26_embeddings_from_scratch.py) | Embedding models with hand-derived gradients: cosine vs dot vs L2, anisotropy and whitening, a bi-encoder trained with InfoNCE (gradient-checked) against BM25, temperature and negatives sweeps, hard negatives and false-negative filtering, Matryoshka, int8 and binary quantization with rescoring, ColBERT MaxSim, SPLADE-style sparse vectors with an inverted index, a tiny CLIP with zero-shot classification, recall/MRR/nDCG and the winner's curse, the single-vector dimension limit, storage and embedding cost | [04](../04-foundation-models/03-embedding-models.md) | numpy |
| [`make_figures.py`](make_figures.py) | Regenerates the SVG figures used in [16/08](../16-neural-networks/08-activation-functions.md) and [00/06](../00-math/06-eigenvectors-and-the-svd.md), using NumPy only (no plotting library) | 00, 16 | numpy |

## Setup

```bash
python -m venv .venv
```

Activate it (`source .venv/bin/activate` on macOS/Linux, `.venv\Scripts\activate` on Windows), then:

```bash
pip install -r requirements.txt
```

`numpy` covers scripts 03, 05, 06, 09, 11, 12, 13, 14, 16, 19, 20, 21, 26 and `make_figures.py`. `torch` is only for `04_mini_gpt.py`, `10_vae_gan.py` and `17_pytorch_walkthrough.py` (CPU is fine). `tensorflow` is only for `18_tensorflow_walkthrough.py` (install it separately: `pip install tensorflow`). `anthropic` is only for `07_agent_harness.py --live` and `22_agent_from_scratch.py --live`; everything else in 22, 23 and 24 is standard library. `25_langchain_langgraph.py` needs the LangChain stack, installed separately: `pip install "langchain>=1.5" "langgraph>=1.2" langgraph-checkpoint-sqlite` (add `langchain-anthropic` for `--live`).

## Run

```bash
python 01_micrograd.py
python 02_bpe_tokenizer.py
python 03_attention_numpy.py
python 04_mini_gpt.py
python 05_sampling.py
python 06_rag_from_scratch.py
python 07_agent_harness.py
python 08_guardrails.py
python 09_conv_numpy.py
python 10_vae_gan.py
python 11_gnn_numpy.py
python 12_knowledge_graph.py
python 13_distillation.py
python 14_rl_numpy.py
python 15_model_sizing.py
python 16_refusal_direction_toy.py
python 17_pytorch_walkthrough.py
python 18_tensorflow_walkthrough.py
python 19_nn_from_scratch.py
python 20_activation_functions.py
python 21_eigenvectors.py
python 22_agent_from_scratch.py
python 23_agent_engineering_lab.py
python 24_langgraph_from_scratch.py
python 25_langchain_langgraph.py
python 26_embeddings_from_scratch.py
python make_figures.py
```

Typical results on a laptop CPU:

| Script | Takes | You should see |
|--------|-------|----------------|
| 01 | ~20 s | Autodiff matches finite differences; dL/dz = p − y; accuracy climbs to ~95% |
| 02 | ~30 s | Merges like `in`, ` the`, `ing`; lossless round-trips; Hindi and emoji fall back to bytes |
| 03 | < 1 s | Var(q·k) ≈ d, RoPE scores depend only on offset, KV-cache decode equals full forward |
| 04 | a few min | Loss from ~4.8 (= ln 128) to ~1.6, then Markdown-flavored generated text |
| 05 | < 1 s | Entropy rising with temperature; truncation removing the nonsense tail |
| 06 | < 1 s | BM25 50%, vector 75%, hybrid 83%, hybrid + rewriting 100% recall@3 |
| 07 | < 1 s | Deny rule blocks `.env`, sandbox blocks `../`, stop hook rejects early finish, compaction, sub-agent |
| 08 | < 1 s | 7 of 8 attacks blocked, 0 false positives; the paraphrased injection gets past the input filter, by design |
| 09 | < 1 s | Loops and im2col agree; gradients match finite differences; a depthwise separable conv is ~8× cheaper; edges detected |
| 10 | ~30 s | The VAE covers all 8 modes with blurrier samples; the GAN is sharper but can drop modes (exact numbers vary by run) |
| 11 | < 1 s | With 9 labeled nodes out of 180, the GCN reaches ~99% vs ~66% for the MLP; node representations collapse as averaging layers pile up |
| 12 | ~1 s | Five name variants resolve to three canonical entities; the 4-hop risk query finds Widget X; TransE ranks the held-out supplier in the top 10 for 9–10 of 10 test triples |
| 13 | ~30 s | A student with 7% of the teacher's parameters: ~88% accuracy from 80 hard labels, ~93% with soft labels, ~100% with a teacher-labeled transfer set; forward KL lands between two modes, reverse KL on one |
| 14 | ~10 s | Thompson sampling and UCB have less than half the regret of greedy and ε-greedy; value iteration converges in ~34 sweeps; Q-learning and REINFORCE reach within a few percent of the optimal return |
| 15 | < 1 s | At 16 users × 32K context, an 8B model's KV cache (64 GB) dwarfs its weights; break-even vs a cheap API needs ~84% utilization, vs a frontier API only ~6% (illustrative prices) |
| 16 | < 1 s | The recovered direction matches the planted one (cosine 0.99); ablation takes refusals from 100% to 0% with topic accuracy unchanged; weight edits match per-layer ablation to 1e-14 |
| 17 | ~40 s | Views share memory; gradients accumulate until cleared; 100% validation accuracy with checkpoint/resume; `torch.compile` runs (or explains that the CPU backend needs a C++ compiler); `torch.export` graph matches the model |
| 18 | ~15 s | One trace for same-shaped calls, retracing on new shapes; AutoGraph converts `if`/`for`; `fit` and a custom loop both reach ~100%; `.keras`, SavedModel and LiteRT exports all reproduce the model |
| 19 | ~3 s | Every layer's backward pass matches finite differences (≈1e-7); linear model 50% vs MLP 100% on XOR; sin(x) fit to MSE 0.00003; momentum and AdamW train far faster than plain SGD; reloaded weights reproduce predictions |
| 20 | ~15 s | All 20 derivatives pass finite-difference checks; sigmoid gradients vanish (3e-31 across 50 layers) while ReLU + He and SELU stay healthy; GELU/SiLU signals die or explode without normalization; a large learning rate kills 73 of 128 ReLUs for good; every GLU beats every plain MLP at equal parameters; SwiGLU grows like x², gpt-oss's clamp caps it at 56 |
| 21 | < 1 s | Power iteration error shrinks by λ₂/λ₁ = 0.6 per step; F₅₀ exact from the eigendecomposition; PCA recovers variances 9, 1, 0.04; truncated SVD meets the Eckart–Young bound; GD converges at 1.9/λmax and diverges at 2.1/λmax; the Fiedler vector splits two communities 100%; 12 pure attention layers collapse tokens to rank ≈1 |
| 22 | < 1 s | Six turns: two parallel file reads, a rejected `calculate` call the model corrects, an approved write; answer.txt holds 179.40; sandbox, schema and unknown-tool guards all return errors instead of running |
| 23 | ~1 s | 20 steps at 95%: 36% without checks, 90% with them; same pass@1 but pass^8 of 10% vs 53%; parallel calls 32 s → 6 s; caching cuts a 60-turn run from $17.15 to $1.83; a crash double-charges without idempotency and charges once with it; the injected recipient is blocked; the "fast" agent's 39% policy violations show up only when grading final state |
| 24 | < 1 s | Parallel searches run in one super-step and fail without a reducer; `Send` fans out 4 summaries; a refund pauses at `interrupt()`, resumes, and a fork from an earlier checkpoint takes the "no" branch; an endless loop stops at the recursion limit |
| 25 | ~5 s | A `create_agent` agent pauses before `issue_refund`, resumes on approval and remembers the thread; three searches stream in parallel and a billing API call succeeds on its third attempt; a SQLite-checkpointed run survives a "restart" and is forked from before approval; a store and the functional API work the same way |
| 26 | ~40 s | Cosine = dot = L2 ranking on unit vectors; whitening lifts anisotropic vectors from 15.7% to 95.8% recall@1; the trained bi-encoder reaches 89.6% recall@1 where BM25 gets 18.8%; naive hard negatives (27.5% secretly relevant) hurt, filtered ones help; Matryoshka keeps 55% at 16 dims vs 28%; binary + int8 rescoring recovers 89.0% from 51.4%; MaxSim 54.6% vs one vector 30.0% on multi-topic docs; a tiny CLIP classifies zero-shot at 99.8%; the winner's curse inflates a leaderboard winner by 12 points |
| figures | ~5 s | Writes 8 SVG figures into `16-neural-networks/images/` and `00-math/images/` |

## Live mode for the agents

```bash
pip install anthropic
python 22_agent_from_scratch.py --live
python 07_agent_harness.py --live --interactive
```

For `25_langchain_langgraph.py --live`, install `langchain-anthropic` and set `ANTHROPIC_API_KEY`; it runs parts 1 and 4 (the LCEL chain and the approval-gated agent) on `claude-opus-5-5` and skips the offline-only parts.

Both use the Anthropic SDK's default credential resolution (`ANTHROPIC_API_KEY`, or a profile from `ant auth login`). The live backends use `claude-opus-5-5` with automatic prompt caching and server-side refusal fallbacks enabled; see [17-agentic-engineering/02](../17-agentic-engineering/02-the-agent-loop-from-scratch.md) and [11-harness-engineering/04](../11-harness-engineering/04-build-a-harness.md). Live runs cost API credits.

## Exercises

Each module's "Check yourself" section and [`11-harness-engineering/04`](../11-harness-engineering/04-build-a-harness.md#6-exercises) list extensions. Good next steps:
1. Replace the character vocabulary in `04_mini_gpt.py` with the BPE tokenizer from `02`.
2. Add a KV cache to `GPT.generate` and measure the speedup.
3. Add a cross-encoder reranker (or an LLM reranker) to `06_rag_from_scratch.py` and measure MRR.
4. Port `08_guardrails.py`'s action rail into `07_agent_harness.py`'s `PermissionPolicy`.
