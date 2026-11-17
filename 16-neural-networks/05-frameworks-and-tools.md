# Frameworks & Tools for Neural Networks

Nobody writes production networks in raw NumPy. This chapter maps the whole tool landscape: what to train with, what to deploy with, and what to track, tune and inspect with. For how PyTorch and TensorFlow work internally and complete walkthroughs, see [15-frameworks](../15-frameworks/).

## 1. The landscape

```mermaid
flowchart TB
    subgraph TRAIN["Train"]
        direction LR
        PT["PyTorch"]
        TFK["TensorFlow + Keras"]
        JAX["JAX + Flax / Optax"]
        MLX["Apple MLX"]
        SK["scikit-learn<br/>(small MLPs)"]
    end
    subgraph HIGH["High-level layers"]
        direction LR
        HF["Hugging Face<br/>Transformers · Trainer · Accelerate · PEFT"]
        LIT["PyTorch Lightning"]
        FAI["fastai"]
        K3["Keras 3 (multi-backend)"]
    end
    subgraph DEPLOY["Deploy & run"]
        direction LR
        SRV["Servers: vLLM · SGLang · TensorRT ·<br/>ONNX Runtime · TF Serving · OpenVINO"]
        EDGE["Devices: ExecuTorch · LiteRT ·<br/>Core ML · llama.cpp / ggml"]
        WEB["Browser: TensorFlow.js ·<br/>ONNX Runtime Web · Transformers.js"]
    end
    subgraph OPS["Track, tune, inspect"]
        direction LR
        TRK["TensorBoard · W&B · MLflow"]
        TUNE["Optuna · Ray Tune · Keras Tuner"]
        VIS["Netron · torchinfo · profilers"]
    end
    HIGH --> TRAIN --> DEPLOY
    TRAIN --- OPS
```

## 2. Training frameworks

| Framework | Language | Best for | Notes |
|-----------|----------|----------|-------|
| **PyTorch** | Python (C++ core) | Almost all new deep learning, research, LLMs | The default; largest ecosystem ([15-frameworks/02](../15-frameworks/02-pytorch-deep-dive.md)) |
| **TensorFlow + Keras** | Python | Existing production systems, mobile (LiteRT), browser (TF.js) | Stable, mature deployment story ([15-frameworks/04](../15-frameworks/04-tensorflow-deep-dive.md)) |
| **Keras 3** | Python | High-level code that runs on TensorFlow, JAX or PyTorch | Good for teaching and portable models |
| **JAX** (+ Flax, Optax, Orbax, Equinox) | Python | Large-scale training on TPUs and GPUs, research needing `grad`/`vmap`/`jit` | Functional style ([15-frameworks/06](../15-frameworks/06-pytorch-vs-tensorflow-vs-jax.md)) |
| **Apple MLX** | Python, C++, Swift | Training and running models on Apple silicon (unified memory) | NumPy-like API, lazy evaluation |
| **scikit-learn** `MLPClassifier` / `MLPRegressor` | Python | Small tabular problems, baselines, teaching | CPU only, no GPUs, limited architectures |
| **PaddlePaddle**, **MindSpore** | Python | Ecosystems in China (Baidu, Huawei Ascend hardware) | Regional adoption |
| **Burn**, **candle** | Rust | Rust-native training (Burn) and lightweight inference (candle, from Hugging Face) | Small binaries, no Python |
| **libtorch** | C++ | PyTorch from C++ | Same kernels as PyTorch |

## 3. Higher-level libraries

| Library | What it adds |
|---------|-------------|
| **Hugging Face Transformers** | Thousands of pretrained models with tokenizers and one-line loading; `Trainer` for fine-tuning; PyTorch-only since v5 |
| **Hugging Face Accelerate / PEFT / TRL / Datasets** | Device and distributed setup; LoRA and other adapters; RLHF/DPO/GRPO trainers; dataset loading and processing |
| **PyTorch Lightning** | Organizes PyTorch code into a `LightningModule`; handles loops, logging, checkpointing, multi-GPU |
| **fastai** | Opinionated high-level API with strong defaults and teaching materials |
| **timm** | Hundreds of pretrained vision models with consistent APIs |
| **KerasHub** | Pretrained Keras models (Gemma and others) with presets |
| **torchtune, torchtitan** | Reference recipes for fine-tuning and large-scale pretraining in PyTorch |

## 4. The same network in five tools

A 2 → 64 → 64 → 3 classifier with ReLU and AdamW.

**PyTorch**

```python
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
```

**Keras 3**

```python
model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(64, activation="relu"),
                          keras.layers.Dense(64, activation="relu"), keras.layers.Dense(3)])
model.compile(keras.optimizers.AdamW(3e-3), keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit(x, y, epochs=60)
```

**scikit-learn**

```python
from sklearn.neural_network import MLPClassifier
clf = MLPClassifier(hidden_layer_sizes=(64, 64), activation="relu", solver="adam",
                    learning_rate_init=3e-3, max_iter=300).fit(x, y)
clf.score(x_test, y_test)
```

**Apple MLX**

```python
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(2, 64), nn.Linear(64, 64), nn.Linear(64, 3)
    def __call__(self, x):
        return self.l3(nn.relu(self.l2(nn.relu(self.l1(x)))))

def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")

model, opt = MLP(), optim.AdamW(learning_rate=3e-3)
loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
opt.update(model, grads); mx.eval(model.parameters(), opt.state)   # MLX is lazy: eval() runs the computation
```

**From scratch (NumPy)**: see [03-build-one-from-scratch](03-build-one-from-scratch.md) and [`code/19_nn_from_scratch.py`](../code/19_nn_from_scratch.py). **JAX**: see [15-frameworks/06](../15-frameworks/06-pytorch-vs-tensorflow-vs-jax.md).

The vocabulary is nearly identical everywhere: layers, a loss, an optimizer, a training step. Learn it once (ideally in PyTorch) and the others are a short translation away.

## 5. Deployment and inference engines

| Target | Tools |
|--------|-------|
| GPU servers (LLMs) | vLLM, SGLang, TensorRT-LLM ([07-inference](../07-inference/)) |
| GPU/CPU servers (general models) | ONNX Runtime, NVIDIA TensorRT and Triton Inference Server, TF Serving, TorchServe-style servers, OpenVINO (Intel) |
| Phones and edge devices | ExecuTorch (PyTorch), LiteRT (TensorFlow, also accepts converted PyTorch/JAX), Core ML (Apple), ONNX Runtime Mobile, TensorRT on Jetson |
| Laptops and desktops (local LLMs) | llama.cpp / ggml (GGUF files), Ollama, LM Studio, MLX |
| Browser | TensorFlow.js, ONNX Runtime Web, Transformers.js (WebGPU), WebLLM |
| Microcontrollers | LiteRT for Microcontrollers, vendor toolchains |
| Interchange formats | ONNX (graphs), safetensors (weights), GGUF (quantized LLM weights), SavedModel, `torch.export` programs |

## 6. Compilers and kernels

| Tool | Role |
|------|------|
| CUDA, cuDNN, cuBLAS | NVIDIA's GPU platform and libraries |
| ROCm | AMD's GPU platform |
| **Triton** | Python-like language for writing fast GPU kernels; used by `torch.compile` |
| **XLA** | Compiler for JAX, TensorFlow and TPUs |
| TVM / MLC | Open compiler stacks targeting many devices |
| TensorRT | NVIDIA's inference optimizer (fusion, precision calibration) |

## 7. Experiment tracking, tuning and inspection

| Need | Tools |
|------|-------|
| Log metrics, curves, configs, checkpoints | **TensorBoard**, **Weights & Biases**, **MLflow**, Comet, Aim |
| Hyperparameter search | **Optuna** ([Akiba et al., 2019](https://arxiv.org/abs/1907.10902)), Ray Tune, Keras Tuner, W&B Sweeps |
| View a model's graph | **Netron** (opens ONNX, SavedModel, `.pt2`, `.tflite`, GGUF and more) |
| Summarize layers and shapes | `torchinfo`, `model.summary()` in Keras |
| Profile speed and memory | PyTorch profiler, TensorBoard profiler, NVIDIA Nsight Systems |
| Build intuition interactively | [TensorFlow Playground](https://playground.tensorflow.org/), [CNN Explainer](https://poloclub.github.io/cnn-explainer/), [LLM Visualization](https://bbycroft.net/llm) |
| Datasets | Hugging Face Datasets, torchvision/torchaudio datasets, TensorFlow Datasets, Kaggle |
| Pretrained models | Hugging Face Hub, Kaggle Models (formerly TensorFlow Hub), PyTorch Hub, timm |
| Compute without your own GPU | Google Colab, Kaggle notebooks, cloud GPU providers |

## 8. Minimal and educational implementations

Reading small, complete implementations is one of the fastest ways to understand frameworks:

| Project | What it shows |
|---------|--------------|
| [micrograd](https://github.com/karpathy/micrograd) | Autodiff on scalars in ~150 lines |
| [tinygrad](https://github.com/tinygrad/tinygrad) | A full framework (lazy tensors, kernels, many backends) in a small codebase |
| [nanoGPT](https://github.com/karpathy/nanoGPT) / [nanochat](https://github.com/karpathy/nanochat) | Real GPT training (and a full ChatGPT-style pipeline) in compact PyTorch |
| [llm.c](https://github.com/karpathy/llm.c) | GPT-2 training in plain C and CUDA, with no framework at all |
| [`code/19_nn_from_scratch.py`](../code/19_nn_from_scratch.py) | This repo's NumPy library: layers, losses, optimizers, gradient checks |

## 9. Which should you learn?

```mermaid
flowchart TD
    A["Learning neural networks"] --> B["Build one from scratch once<br/>(this module, 03)"]
    B --> C["Learn PyTorch well<br/>(15-frameworks/03)"]
    C --> D{"Your direction"}
    D -- "LLMs, research, most jobs" --> E["Hugging Face, vLLM, Lightning"]
    D -- "mobile / web / existing TF systems" --> F["Keras 3, LiteRT, TF.js"]
    D -- "TPUs, large-scale research" --> G["JAX + Flax"]
    D -- "Apple-only local work" --> H["MLX"]
    D -- "deploying anywhere" --> I["ONNX, ExecuTorch, llama.cpp"]
```

## Key resources

- ⭐ [PyTorch tutorials](https://docs.pytorch.org/tutorials/), [Keras guides](https://keras.io/guides/), [JAX docs](https://docs.jax.dev/)
- [Hugging Face course](https://huggingface.co/learn) (LLMs, transformers, diffusion, RL)
- [MLX documentation](https://ml-explore.github.io/mlx/) and [examples](https://github.com/ml-explore/mlx-examples)
- [scikit-learn neural network models](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
- [ONNX](https://onnx.ai/) and [Netron](https://netron.app/)
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/)

## Check yourself

1. Which tools would you use to train a vision model, deploy it to an Android app, and track its experiments?
2. Translate the PyTorch snippet in §4 into Keras and MLX from memory.
3. When is scikit-learn's `MLPClassifier` the right choice, and when isn't it?
4. What do ONNX, safetensors and GGUF each store, and when would you use each?
5. Why is reading micrograd, tinygrad or llm.c worth your time?
