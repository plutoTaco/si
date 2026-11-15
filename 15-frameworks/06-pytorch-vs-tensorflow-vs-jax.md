# PyTorch vs TensorFlow vs JAX

## 1. The same model and training step in all three

A two-layer classifier with AdamW, cross-entropy and one training step, written idiomatically in each framework. (The PyTorch and Keras versions are tested in [`code/17`](../code/17_pytorch_walkthrough.py) and [`code/18`](../code/18_tensorflow_walkthrough.py); the JAX version is a minimal sketch of standard JAX + Optax usage.)

**PyTorch**: objects and explicit loops

```python
model = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 3))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05)

def train_step(x, y):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()       # gradients stored in .grad, optimizer mutates params
    return loss
```

**TensorFlow + Keras**: declarative model, tape for gradients

```python
model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(64, activation="gelu"), keras.layers.Dense(3)])
opt = keras.optimizers.AdamW(3e-3, weight_decay=0.05)
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
    grads = tape.gradient(loss, model.trainable_variables)
    opt.apply_gradients(zip(grads, model.trainable_variables))
    return loss
# or simply: model.compile(opt, loss_fn); model.fit(dataset)
```

**JAX + Optax**: pure functions, explicit state

```python
def model(params, x):
    (w1, b1), (w2, b2) = params
    return jax.nn.gelu(x @ w1 + b1) @ w2 + b2

def loss_fn(params, x, y):
    return optax.softmax_cross_entropy_with_integer_labels(model(params, x), y).mean()

opt = optax.adamw(3e-3, weight_decay=0.05)

@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)      # grad is a function transformation
    updates, opt_state = opt.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss  # returns NEW params; nothing is mutated
```

The differences in one sentence each: **PyTorch** mutates objects and records gradients as code runs; **TensorFlow/Keras** offers both a high-level `fit` and a tape-based loop compiled into graphs; **JAX** treats the model as a pure function of its parameters and transforms functions (`grad`, `jit`, `vmap`), so state is passed in and out explicitly.

## 2. Architecture side by side

```mermaid
flowchart TB
    subgraph PT["PyTorch"]
        direction TB
        p1["Eager Python (default)"] --> p2["Dispatcher → ATen kernels"]
        p1 -. "torch.compile" .-> p3["Dynamo → AOTAutograd → Inductor → Triton / C++"]
        p1 -. "torch.export" .-> p4["ExportedProgram → AOTInductor / ExecuTorch / ONNX"]
    end
    subgraph TF["TensorFlow + Keras"]
        direction TB
        t1["Eager (default) / Keras fit"] --> t2["Op kernels (Eigen, cuDNN)"]
        t1 -. "tf.function" .-> t3["tf.Graph → Grappler → executor<br/>(jit_compile → XLA)"]
        t3 -. "export" .-> t4["SavedModel → TF Serving / LiteRT / TF.js"]
    end
    subgraph JX["JAX"]
        direction TB
        j1["Python tracing of pure functions"] --> j2["jaxpr (JAX's IR)"]
        j2 --> j3["XLA via StableHLO → fused kernels<br/>(TPU, GPU, CPU)"]
        j2 -. "transformations" .-> j4["grad · vmap · jit · shard_map"]
    end
```

## 3. Comparison table

| Dimension | PyTorch | TensorFlow + Keras | JAX |
|-----------|---------|-------------------|-----|
| Programming model | Imperative, object-oriented | Keras layers/models; imperative core with graph functions | Functional; immutable arrays; explicit state |
| Default execution | Eager | Eager (Keras `fit` runs compiled graphs) | Traced and compiled (`jit`) |
| Autodiff | Define-by-run graph (`backward()`) | `GradientTape` | Function transformation (`grad`, `vjp`, `jvp`) |
| Compiler | `torch.compile` (Inductor → Triton) | Grappler; XLA optional | XLA always |
| Debugging | Easiest: plain Python | Easy in eager; harder inside `tf.function` | Harder inside `jit` (use `jax.debug.print`, disable jit) |
| Vectorization | `torch.func.vmap` | `tf.vectorized_map` | `vmap` (first-class) |
| Distributed | DDP, FSDP2, DTensor, pipelining, torchrun | `tf.distribute` strategies; Keras distribution API | Sharding annotations, `shard_map`, mesh-based, excellent on TPUs |
| Mobile / edge | ExecuTorch | LiteRT (most mature) | Convert to LiteRT |
| Browser | ONNX Runtime Web | TensorFlow.js | via conversion |
| Serving | vLLM, SGLang, TensorRT-LLM, AOTInductor, ONNX Runtime | TF Serving | Export to SavedModel / StableHLO; JetStream-style servers |
| LLM ecosystem | Dominant: Hugging Face Transformers (PyTorch-only since v5), PEFT, TRL, vLLM, most open models | KerasHub (Gemma and others), smaller ecosystem | MaxText, Flax, Gemma reference code; Google DeepMind's internal stack |
| Hardware | NVIDIA, AMD, Apple, Intel, many NPUs; TPUs via PyTorch/XLA | CPU, NVIDIA (Linux), TPUs | TPUs (best), NVIDIA, AMD, CPU |
| Governance | PyTorch Foundation (Linux Foundation) | Google | Google |

## 4. How to choose

```mermaid
flowchart TD
    A{"What are you doing?"} -- "LLMs, fine-tuning, research,<br/>most new deep learning work" --> PT["PyTorch<br/>(+ Hugging Face, vLLM)"]
    A -- "maintaining or extending an<br/>existing TensorFlow system" --> TF["TensorFlow / Keras"]
    A -- "on-device: Android, iOS,<br/>microcontrollers" --> EDGE{"Training framework?"}
    EDGE -- "PyTorch" --> ET["ExecuTorch (or convert to LiteRT)"]
    EDGE -- "TensorFlow / Keras" --> LR["LiteRT"]
    A -- "in the browser" --> JS["TensorFlow.js or ONNX Runtime Web"]
    A -- "massive-scale training on TPUs,<br/>or research needing vmap/grad transforms" --> JAX["JAX (+ Flax, Optax)"]
    A -- "want one model codebase that can<br/>switch backends" --> K3["Keras 3"]
```

Practical guidance for 2026:
- **Default to PyTorch** for new work. It's where the models, papers, tutorials, libraries and hiring are, and Hugging Face Transformers is now PyTorch-only.
- **Keep TensorFlow** where it already works in production, especially mobile (LiteRT), browser (TF.js) and TFX pipelines. There is rarely a reason to rewrite a stable system just to switch frameworks.
- **Learn JAX** if you'll work on large-scale training with TPUs, in Google's ecosystem, or on research that benefits from composable function transformations.
- **Keras 3** is useful when a team wants high-level ergonomics and the freedom to switch between backends.

## 5. Interoperability

| Need | Tool |
|------|------|
| Move a trained model between frameworks or into an optimized runtime | **ONNX** (PyTorch `torch.onnx.export`, TF `tf2onnx`) → ONNX Runtime, TensorRT |
| Share weights safely and quickly | **safetensors** (framework-neutral, memory-mapped, no code execution) |
| Write once, run on several backends | **Keras 3** (`KERAS_BACKEND=jax|tensorflow|torch`) |
| Run TensorFlow/JAX/PyTorch models on devices | **LiteRT** (accepts converted PyTorch and JAX models), **ExecuTorch** (PyTorch) |
| Use JAX functions from TensorFlow | `jax2tf`; StableHLO as a common compiler IR |
| Arrays across libraries without copying | **DLPack** (`torch.from_dlpack`, `tf.experimental.dlpack`, `jax.dlpack`) |

## 6. Migrating from TensorFlow to PyTorch (or back)

| TensorFlow / Keras | PyTorch |
|--------------------|---------|
| `keras.layers.Dense(n)` (infers input size) | `nn.Linear(in, n)` (needs input size) or `nn.LazyLinear(n)` |
| `model(x, training=True)` | `model.train(); model(x)` |
| `tf.GradientTape` + `apply_gradients` | `loss.backward()` + `optimizer.step()` + `zero_grad()` |
| `model.compile` + `fit` | Write the loop, or use Lightning / Hugging Face `Trainer` / Accelerate |
| `tf.data` | `Dataset` + `DataLoader` (or keep `tf.data` and convert batches) |
| Channels-last images `(N, H, W, C)` by default | Channels-first `(N, C, H, W)` by default |
| `SparseCategoricalCrossentropy(from_logits=True)` | `F.cross_entropy(logits, y)` (always expects logits) |
| `tf.function` | `torch.compile` |
| SavedModel / TF Serving | `torch.export`, ONNX, or an LLM server |
| `model.save("m.keras")` | `torch.save(model.state_dict(), "m.pt")` or safetensors |

Watch for: weight layout differences (dense kernels are stored `(in, out)` in Keras and `(out, in)` in PyTorch), different default initializations and epsilon values in normalization layers, and channels-first vs channels-last for convolutions. Compare outputs layer by layer on the same input when porting weights.

## Key resources

- ⭐ [PyTorch docs](https://docs.pytorch.org/docs/stable/), [TensorFlow guide](https://www.tensorflow.org/guide), [JAX docs](https://docs.jax.dev/)
- [Keras 3 multi-backend announcement and guides](https://keras.io/keras_3/)
- Hugging Face, [Transformers v5](https://huggingface.co/blog/transformers-v5) (PyTorch as the sole backend)
- [Flax](https://flax.readthedocs.io/) and [Optax](https://optax.readthedocs.io/) for neural networks and optimizers in JAX
- [ONNX](https://onnx.ai/) and [ONNX Runtime](https://onnxruntime.ai/)
- Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): systems thinking with JAX on TPUs

## Check yourself

1. Explain how each framework computes gradients for the training step in §1.
2. Why does JAX's `train_step` return new parameters instead of updating them?
3. Your team must ship a model to Android and the browser and also fine-tune open LLMs. Which frameworks and tools do you use for each part?
4. You're porting a Keras dense layer's weights to PyTorch. What must you transpose, and why?
5. When would Keras 3 be a better choice than picking a single backend directly?
