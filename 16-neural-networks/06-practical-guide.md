# The Practical Guide: Training Networks That Work

Knowing the theory is half the job. This chapter is the other half: the workflow, defaults, tuning strategy, debugging playbook, evaluation, interpretability, deployment and hardware decisions that separate a model that trains from a model that's useful.

## 1. The workflow

```mermaid
flowchart LR
    P["1 · Frame the problem<br/>input, output, metric,<br/>what 'good enough' means"] --> D["2 · Data<br/>collect, clean, split,<br/>look at it"]
    D --> B["3 · Baseline<br/>simplest model that<br/>could work"]
    B --> M["4 · Model<br/>architecture that fits<br/>the data's structure"]
    M --> T["5 · Train<br/>default recipe,<br/>overfit first"]
    T --> E["6 · Evaluate<br/>metrics, slices,<br/>error analysis"]
    E -- "iterate" --> D
    E --> S["7 · Ship<br/>compress, export,<br/>serve"]
    S --> MON["8 · Monitor<br/>drift, errors,<br/>retrain"]
    MON -.-> D
```

## 2. Data before models

- **Look at your data.** Plot it, read samples, check label quality. Most "model problems" are data problems.
- **Split correctly**: train / validation / test, with no leakage (no near-duplicates across splits, split by user or time when that's how the model will be used).
- **Normalize inputs**: zero mean, unit variance for numeric features; standard pixel normalization for images.
- **Handle imbalance**: class-weighted loss, resampling, or metrics that don't hide minority-class failure (F1, PR-AUC).
- **Augment** to teach invariances: crops, flips, color jitter (images); noise, time shifts (audio); mixup/cutmix; paraphrasing (text, carefully).

## 3. Baselines first

Before a neural network, try: majority class, logistic/linear regression, gradient-boosted trees (often the strongest on tabular data), or a pretrained model with a simple prompt or linear probe. A baseline tells you whether the network is earning its complexity.

## 4. Default recipes

| Setting | Small MLP / CNN from scratch | Fine-tuning a pretrained model | Training a transformer from scratch |
|---------|------------------------------|-------------------------------|-------------------------------------|
| Optimizer | AdamW | AdamW | AdamW (β₂ = 0.95) |
| Learning rate | 1e-3 to 3e-3 | 1e-5 to 5e-5 (full); 1e-4 to 2e-4 (LoRA) | ~3e-4, lower for bigger models |
| Schedule | Cosine or one-cycle | Warmup + linear/cosine decay | Warmup + cosine or WSD |
| Batch size | 32–256 | 8–64 (with gradient accumulation) | As large as memory allows |
| Weight decay | 1e-4 to 1e-2 | 0.01–0.1 | 0.1 |
| Regularization | Dropout 0.1–0.3, augmentation | Little; early stopping | Usually none (lots of data) |
| Normalization | BatchNorm (CNN) or LayerNorm | Whatever the model uses | Pre-norm RMSNorm |
| Precision | fp32 or bf16 | bf16 | bf16 |
| Gradient clipping | Optional (1.0) | 1.0 | 1.0 |
| Initialization | He (ReLU) / Xavier (tanh) | Pretrained weights | Small normal (~0.02), scaled residuals |

## 5. Hyperparameter tuning

**Order of importance:** learning rate ≫ batch size and schedule > model size > weight decay and dropout > everything else.

| Method | When |
|--------|------|
| **Learning-rate range test**: sweep the LR upward over a few hundred steps and pick a value just below where the loss explodes ([Smith, 2015](https://arxiv.org/abs/1506.01186)) | First thing, every new setup |
| **Random search** over sensible ranges (log scale for LR and weight decay) | Beats grid search for the same budget ([Bergstra & Bengio, 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)) |
| **Bayesian / TPE search** (Optuna) | When each run is expensive |
| **Early stopping of bad trials** (Hyperband / ASHA, [Li et al., 2016](https://arxiv.org/abs/1603.06560)) | Many trials, limited compute |
| **Scaling rules** (µP, batch-size/LR scaling) | Transferring settings from small to large models ([00-math/05](../00-math/05-optimization.md)) |

Change one thing at a time, compare runs on the same validation set, and track everything (§11).

## 6. The debugging playbook

```mermaid
flowchart TD
    S["Model isn't learning well"] --> A["1 · Check the data pipeline:<br/>visualize batches right before the model"]
    A --> B["2 · Check the initial loss:<br/>≈ ln(num classes) for classification"]
    B --> C["3 · Overfit ONE small batch to ~0 loss.<br/>Can't? It's a bug, not a hyperparameter"]
    C --> D["4 · Gradient-check custom layers;<br/>log gradient norms per layer"]
    D --> E["5 · Train on the full data with defaults;<br/>watch train AND validation curves"]
    E --> F["6 · Diagnose: underfit → bigger/longer;<br/>overfit → regularize/more data;<br/>unstable → lower LR, clip, normalize"]
```

| Symptom | Likely causes | Fixes |
|---------|--------------|-------|
| Loss is NaN or explodes | LR too high, log(0), fp16 overflow, bad inputs | Lower LR, clip gradients, bf16, check data for NaN/inf |
| Loss doesn't move | LR far too low, frozen parameters, wrong labels, detached graph, forgot `zero_grad` | Overfit one batch; print parameter updates |
| Accuracy stuck at chance | Labels shuffled independently of inputs, softmax applied twice, wrong loss | Inspect a batch; check `from_logits` |
| Training good, validation bad | Overfitting, leakage in train only, train/val distribution mismatch | Regularize, augment, check splits |
| Validation better than training | Dropout/augmentation active only in training; train metric averaged over the epoch | Usually fine; compare at the same point |
| Slow training | Data loading bottleneck, tiny batches, no GPU, Python in the hot loop | Profile; more loader workers; bigger batches; `torch.compile` |
| Results vary run to run | Seeds, nondeterministic kernels, small validation set | Fix seeds, average several runs, report error bars |

Detailed flowchart: [01-ml-foundations/03](../01-ml-foundations/03-training-deep-networks.md). Must-read: Karpathy's [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).

## 7. Evaluation

| Task | Metrics |
|------|---------|
| Classification | Accuracy, precision/recall/F1 (per class and macro), ROC-AUC, PR-AUC, confusion matrix |
| Imbalanced or high-stakes | PR-AUC, recall at fixed precision, cost-weighted metrics |
| Probabilities | Calibration (expected calibration error, reliability diagrams); fix with temperature scaling ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)) |
| Regression | MAE, RMSE, R², error vs target plots |
| Ranking / retrieval | Recall@k, MRR, nDCG ([09-rag/01](../09-rag/01-retrieval-fundamentals.md)) |
| Generative models | Task-specific evals, human or LLM judges ([13-evaluation](../13-evaluation/)), FID for images |

Beyond the headline number:
- **Error analysis**: read the mistakes and group them; they tell you what to fix next.
- **Slices**: performance per subgroup (class, region, device, demographic) to catch hidden failures.
- **Uncertainty**: report confidence intervals; a 1-point gain on a small test set is usually noise ([00-math/03](../00-math/03-probability-and-statistics.md)).

## 8. Interpretability

| Method | Answers | Reference |
|--------|---------|-----------|
| Saliency / gradient × input | Which input features most affect this output? | — |
| **Integrated Gradients** | Attribution with sound axioms, by integrating gradients from a baseline input | [Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365) |
| **SHAP** | Feature contributions based on Shapley values | [Lundberg & Lee, 2017](https://arxiv.org/abs/1705.07874) |
| **Grad-CAM** | Which image regions drove a CNN's decision? | [Selvaraju et al., 2016](https://arxiv.org/abs/1610.02391) |
| Probing | Does a hidden layer encode concept X? (train a small classifier on activations) | — |
| Mechanistic interpretability | Which internal circuits and features implement the behavior? | [12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md) |

Attribution maps can be misleading; sanity-check them (e.g., do they change if you randomize the weights?) before trusting them.

## 9. Compression and deployment

| Technique | Effect | Deep dive |
|-----------|--------|-----------|
| Quantization (FP8, INT8, INT4) | 2–8× smaller, faster on memory-bound workloads | [07-inference/02](../07-inference/02-quantization.md) |
| Pruning | Remove weights, channels or layers; usually needs fine-tuning after | [05-training/08](../05-training/08-knowledge-distillation.md) §6 |
| Knowledge distillation | Train a small student to imitate a large teacher | [05-training/08](../05-training/08-knowledge-distillation.md) |
| Export | `torch.export`, ONNX, SavedModel, LiteRT, ExecuTorch, Core ML | [15-frameworks](../15-frameworks/) |
| Serving | Batching, caching, autoscaling, monitoring | [07-inference/04](../07-inference/04-serving-systems.md), [14-production](../14-production/) |

## 10. Hardware and memory sizing

| Hardware | Good for |
|----------|----------|
| CPU | Small MLPs, classic ML, inference of small models, data preprocessing |
| Consumer GPU (8–24 GB) | Learning, small CNNs/transformers, LoRA fine-tuning of 7–8B models (quantized) |
| Data-center GPU (80–192 GB) | Large-model training and serving |
| TPU | Large-scale training with JAX or TensorFlow |
| Apple silicon (unified memory) | Local experimentation and inference with MLX or llama.cpp |
| NPUs (phones, laptops) | On-device inference |

Rules of thumb ([02-transformers/05](../02-transformers/05-transformer-arithmetic.md)):
- **Inference weights** ≈ parameters × bytes per parameter (2 for bf16, 0.5 for 4-bit).
- **Training** with Adam in mixed precision ≈ 16 bytes per parameter, plus activations (which grow with batch size, sequence length and depth).
- Use [`code/15_model_sizing.py`](../code/15_model_sizing.py) for transformer memory estimates.

## 11. Reproducibility and experiment hygiene

- Fix random seeds (Python, NumPy, framework) and record library versions.
- Version code, data and configs together; log every run's hyperparameters, metrics and checkpoints (TensorBoard, W&B, MLflow).
- Save complete checkpoints (model, optimizer, scheduler, step, RNG state) so runs can resume exactly.
- Keep the test set untouched until the end.

## 12. Practice ladder

| Project | Teaches |
|---------|---------|
| MLP on MNIST (from scratch, then PyTorch) | The full loop, backprop, overfitting |
| CNN on CIFAR-10 with augmentation | Convolutions, BatchNorm, data pipelines, tuning |
| Fine-tune a pretrained text classifier | Transfer learning, Hugging Face, evaluation |
| Small GPT on a text corpus ([`code/04`](../code/04_mini_gpt.py), nanoGPT) | Transformers, tokenization, sampling |
| GNN on a molecule dataset | Message passing, graph data loaders |
| VAE or diffusion model on small images | Generative modeling |
| RL agent on a Gymnasium environment | Policies, values, exploration |
| Deploy one model to a phone or the browser | Export, quantization, runtimes |

## Key resources

- ⭐ Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- ⭐ Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
- Stanford CS231n, [Neural Networks Part 3: learning and evaluation](https://cs231n.github.io/neural-networks-3/)
- Smith, [A disciplined approach to neural network hyper-parameters](https://arxiv.org/abs/1803.09820) (2018)
- Molnar, [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) (free book)

## Check yourself

1. Write the six-step debugging playbook from memory.
2. Why tune the learning rate before anything else, and how does a range test find it?
3. Your classifier has 98% accuracy on a dataset with 2% positives. Is it good? What metrics would you check?
4. Estimate the GPU memory to fine-tune a 7B model fully with Adam, and with QLoRA.
5. What must a checkpoint contain to resume training exactly?
