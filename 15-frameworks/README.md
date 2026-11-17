# 15 · Deep Learning Frameworks: PyTorch & TensorFlow

> Every model in this repo runs on a framework: a library that gives you tensors on accelerators, automatic differentiation, neural-network building blocks, optimizers, data pipelines, compilers, distributed training and deployment tools. **PyTorch** dominates research and the open LLM ecosystem; **TensorFlow** (with **Keras**) is still widely deployed in production, mobile and edge; **JAX** powers much of Google's frontier work. This module explains how they work inside, then walks through each one end to end.

## Where the framework sits

```mermaid
flowchart TB
    APP["Your code: models, training loops, inference services"] --> HL["High-level libraries<br/>Hugging Face Transformers · Lightning · Keras · Flax · torchtune · vLLM"]
    HL --> FW["Framework<br/>PyTorch · TensorFlow · JAX"]
    subgraph FW_INSIDE["What the framework provides"]
        direction LR
        T["Tensors &<br/>devices"] --- AD["Autodiff"] --- NN["Layers,<br/>losses,<br/>optimizers"] --- DATA["Data<br/>pipelines"] --- COMP["Graph capture<br/>& compilers"] --- DIST["Distributed<br/>training"] --- DEP["Export &<br/>deployment"]
    end
    FW --> FW_INSIDE
    FW_INSIDE --> K["Kernel libraries<br/>cuBLAS · cuDNN · oneDNN · Eigen · Triton-generated kernels · XLA"]
    K --> HW["Hardware<br/>NVIDIA / AMD GPUs · CPUs · TPUs · Apple silicon · NPUs"]
```

## The three frameworks in one table

| | **PyTorch** | **TensorFlow + Keras** | **JAX** |
|---|---|---|---|
| Origin | Meta AI (2016); governed by the PyTorch Foundation (Linux Foundation) since 2022 | Google Brain (open-sourced 2015); Keras became its high-level API | Google (2018) |
| Programming style | Imperative, object-oriented, "just Python" (eager by default) | Eager by default since TF 2; graphs via `tf.function`; Keras for most model code | Functional: pure functions + transformations (`grad`, `jit`, `vmap`) |
| Compilation | Optional: `torch.compile` (Dynamo → Inductor → Triton/C++) | `tf.function` graphs; optional XLA (`jit_compile=True`) | Always through XLA (`jax.jit`) |
| Strongest in | Research, open LLMs, fine-tuning, the Hugging Face ecosystem, GPU training and serving | Existing production systems, mobile/edge (LiteRT), browser (TF.js), TFX pipelines | Large-scale TPU/GPU training, research needing transformations |
| Status (2026) | The default for new deep learning work and nearly all open LLM tooling | Mature and stable; Google points new generative-AI work toward Keras 3, JAX and PyTorch | Growing; core of Google DeepMind's stack |

## Reading order

1. [How Frameworks Work](01-how-frameworks-work.md): tensors, memory layout, kernels and dispatch, autodiff engines, eager vs graph execution, compilers, data loading, distribution, deployment
2. [PyTorch Deep Dive](02-pytorch-deep-dive.md): architecture (ATen, dispatcher, autograd engine, caching allocator), tensors and views, `nn.Module`, data loading, mixed precision, `torch.compile` internals, DDP/FSDP2/DTensor, export and deployment, the ecosystem
3. [PyTorch Walkthrough](03-pytorch-walkthrough.md): a complete, hands-on guide from tensors to a production-style training loop, saving, compiling and debugging
4. [TensorFlow Deep Dive](04-tensorflow-deep-dive.md): architecture (eager runtime, `tf.function`, AutoGraph, Grappler, XLA), variables and `GradientTape`, `tf.data`, Keras 3, distribution strategies, SavedModel, Serving, LiteRT
5. [TensorFlow Walkthrough](05-tensorflow-walkthrough.md): a complete guide with Keras 3 and low-level TensorFlow, from tensors to custom training loops, data pipelines, export and TensorBoard
6. [PyTorch vs TensorFlow vs JAX](06-pytorch-vs-tensorflow-vs-jax.md): side-by-side code, architecture comparison, interoperability (ONNX, safetensors, Keras multi-backend), how to choose, migration tips

For the wider tool landscape (MLX, scikit-learn, Rust and C++ engines, mobile and browser runtimes, experiment tracking and tuning tools), see [16-neural-networks/05](../16-neural-networks/05-frameworks-and-tools.md).

## Hands-on

- [`code/17_pytorch_walkthrough.py`](../code/17_pytorch_walkthrough.py): every concept from the PyTorch walkthrough in one runnable script (CPU is fine)
- [`code/18_tensorflow_walkthrough.py`](../code/18_tensorflow_walkthrough.py): the same for TensorFlow and Keras 3

## A short history

```mermaid
timeline
    title Deep learning frameworks
    2007 : Theano (Montreal)
    2011 : Torch7 (Lua)
    2014 : Caffe (Berkeley)
    2015 : TensorFlow open-sourced (static graphs, sessions) · Keras released
    2016 : PyTorch released (define-by-run, eager)
    2018 : JAX · PyTorch 1.0 merges Caffe2
    2019 : TensorFlow 2.0 (eager by default, Keras integrated)
    2022 : PyTorch Foundation under the Linux Foundation
    2023 : PyTorch 2.0 with torch.compile · Keras 3 (multi-backend) · ExecuTorch preview
    2024 : TF Lite becomes LiteRT
    2026 : ExecuTorch joins PyTorch core · TF 2.21 focuses on stability; LiteRT is Google's on-device runtime
```

The big shift of the last decade: frameworks moved from **define-then-run** (build a static graph, then execute it, as in TensorFlow 1.x) to **define-by-run** (write ordinary Python that executes immediately, as in PyTorch), and then added **compilers** that capture graphs from eager code to get the speed back.

## Key resources

- ⭐ [PyTorch documentation](https://docs.pytorch.org/docs/stable/) and [tutorials](https://docs.pytorch.org/tutorials/)
- ⭐ [TensorFlow guides](https://www.tensorflow.org/guide) and [Keras 3 documentation](https://keras.io/)
- ⭐ Paszke et al., [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) (NeurIPS 2019)
- ⭐ Abadi et al., [TensorFlow: A System for Large-Scale Machine Learning](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi) (OSDI 2016)
- Ansel et al., [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://dl.acm.org/doi/10.1145/3620665.3640366) (ASPLOS 2024)
- Edward Yang, [PyTorch internals](http://blog.ezyang.com/2019/05/pytorch-internals/): the classic tour of tensors, strides and the dispatcher
- [JAX documentation](https://docs.jax.dev/) and Bradbury et al., [JAX](https://github.com/jax-ml/jax)
- Stevens, Antiga & Viehmann, *Deep Learning with PyTorch* (Manning); Chollet, *Deep Learning with Python, 3rd ed.* (Manning, Keras 3)
