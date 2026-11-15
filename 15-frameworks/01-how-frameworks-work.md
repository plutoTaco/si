# How Deep Learning Frameworks Work

PyTorch, TensorFlow and JAX look different on the surface, but under the hood they solve the same seven problems. Understand these, and every framework's documentation, error messages and performance advice start to make sense.

```mermaid
flowchart TB
    subgraph USER["Python you write"]
        U1["model = ...; loss = model(x); loss.backward()"]
    end
    USER --> FRONT["1 · Frontend API<br/>tensors, layers, losses, optimizers"]
    FRONT --> EXEC{"2 · Execution mode"}
    EXEC -- "eager: run each op now" --> DISP["3 · Dispatcher<br/>pick a kernel by device, dtype,<br/>and features (autograd, autocast)"]
    EXEC -- "graph: capture first" --> CAP["4 · Graph capture<br/>tracing / bytecode analysis"]
    CAP --> OPT["5 · Compiler<br/>fusion, layout, memory planning<br/>(XLA, TorchInductor, Grappler)"]
    OPT --> KERN
    DISP --> KERN["6 · Kernels<br/>cuBLAS GEMMs, cuDNN convolutions,<br/>generated Triton / C++ / XLA code"]
    KERN --> MEM["7 · Runtime<br/>memory allocator, streams,<br/>collectives across devices"]
    MEM --> HW["GPU / TPU / CPU"]
    DISP -. "records ops for backward" .-> AG["Autodiff engine"]
    AG -. "runs backward kernels" .-> KERN
```

## 1. Tensors: the core data structure

A tensor is an n-dimensional array plus metadata:

| Field | Meaning |
|-------|---------|
| **Storage** | A flat block of memory on some device (CPU RAM, GPU HBM) |
| **Shape** (sizes) | Extent of each dimension, e.g. `(32, 128, 768)` |
| **Strides** | How many elements to skip in storage to move one step along each dimension |
| **Offset** | Where in the storage this tensor starts |
| **dtype** | `float32`, `bfloat16`, `float16`, `int64`, `float8`... |
| **Device** | `cpu`, `cuda:0`, `mps`, a TPU core... |

**Strides make many operations free.** A transpose, slice or `view` creates a new tensor header pointing to the *same* storage with different strides; no data is copied.

```
storage (row-major):  [ a b c d e f ]
x  shape (2, 3) strides (3, 1)       x.T  shape (3, 2) strides (1, 3)
   a b c                                a d
   d e f                                b e
                                        c f      ← same memory, different strides
```

The catch: a transposed tensor is **non-contiguous**, and some kernels require contiguous memory, so frameworks sometimes copy implicitly (or ask you to call `.contiguous()`). Memory layout also matters for speed: GPUs read memory fastest when neighboring threads access neighboring addresses.

**Device placement:** data must live on the same device as the computation. Moving tensors between CPU and GPU crosses the PCIe/NVLink bus and is slow relative to compute, so frameworks encourage you to keep data on the GPU and to overlap transfers with compute (pinned memory, asynchronous copies).

## 2. Operators, kernels and dispatch

An **operator** (`matmul`, `conv2d`, `softmax`) is an abstract function. A **kernel** is a concrete implementation for a specific device and dtype. Frameworks ship thousands of operators, each with kernels for CPU, CUDA, ROCm, Apple MPS and others.

When you call an op, a **dispatcher** decides what runs. It handles cross-cutting features as layers in the same mechanism:

```mermaid
flowchart LR
    CALL["torch.matmul(a, b)"] --> AUTOGRAD["Autograd layer<br/>record a backward node"]
    AUTOGRAD --> AUTOCAST["Autocast layer<br/>cast inputs to bf16 if enabled"]
    AUTOCAST --> BACKEND{"Backend?"}
    BACKEND -- "CUDA" --> CUB["cuBLAS GEMM kernel"]
    BACKEND -- "CPU" --> CPUK["oneDNN / BLAS kernel"]
    BACKEND -- "MPS" --> MPSK["Metal kernel"]
```

Vendor libraries do the heavy lifting: **cuBLAS** (matrix multiplies), **cuDNN** (convolutions, attention), **NCCL** (multi-GPU communication), **oneDNN** and **Eigen** (CPU). Modern stacks increasingly **generate** kernels instead: PyTorch's Inductor writes Triton code, and XLA generates fused kernels for TPUs and GPUs.

**Asynchronous execution:** GPU kernels are queued on a **stream** and run asynchronously; Python returns immediately. That's why timing GPU code needs explicit synchronization, and why printing a GPU tensor's value (which forces a sync) can slow a training loop.

## 3. Automatic differentiation

All three frameworks implement **reverse-mode autodiff** ([00-math/02](../00-math/02-calculus-and-autodiff.md)): record the operations of the forward pass, then walk them backwards applying each op's derivative rule.

| | Tape-based / define-by-run | Graph transformation |
|---|---|---|
| How | Each op, as it runs, appends a node to a graph that records how to compute its gradient | The framework transforms a whole function into its derivative function before running it |
| Framework | **PyTorch** (`loss.backward()`), **TensorFlow eager** (`tf.GradientTape`) | **JAX** (`jax.grad(f)` returns a new function); TF graphs and PyTorch's AOTAutograd also derive backward graphs ahead of time |
| Flexibility | Any Python control flow; the graph is rebuilt every iteration | Requires functions to be traceable; enables powerful compilation |

Every op needs a derivative rule (a "VJP", vector–Jacobian product): for $Y = XW$, the backward rule returns $\partial L/\partial X = G W^\top$ and $\partial L/\partial W = X^\top G$. Frameworks keep the tensors these rules need (**saved activations**), which is why training uses much more memory than inference ([02-transformers/05](../02-transformers/05-transformer-arithmetic.md)). **Activation checkpointing** trades compute for memory by recomputing them during the backward pass.

## 4. Eager vs graph execution

```mermaid
flowchart LR
    subgraph EAGER["Eager (define-by-run)"]
        direction TB
        e1["Python executes op 1 → kernel runs"] --> e2["Python executes op 2 → kernel runs"] --> e3["..."]
    end
    subgraph GRAPH["Graph (define-then-run / compiled)"]
        direction TB
        g1["Capture the whole computation<br/>as a graph"] --> g2["Optimize: fuse ops, plan memory,<br/>pick layouts"] --> g3["Run the optimized program<br/>(little Python involved)"]
    end
```

| | Eager | Graph / compiled |
|---|---|---|
| Debugging | Easy: print, breakpoints, ordinary exceptions | Harder: errors refer to the graph; tracing pitfalls |
| Python control flow | Anything goes | Must be captured (tracing, AutoGraph, Dynamo) or expressed with special ops |
| Speed | Per-op Python and launch overhead; no cross-op fusion | Fused kernels, fewer memory round-trips, less overhead |
| Deployment | Needs Python | Portable artifacts (SavedModel, ExportedProgram, StableHLO) runnable without Python |

The modern answer is **both**: write eager code, then capture graphs from it for speed and deployment. TensorFlow does this with `tf.function`, PyTorch with `torch.compile` and `torch.export`, and JAX with `jax.jit`.

### Why compilation is faster: operator fusion

A sequence like `y = gelu(x @ W + b)` naively runs three kernels and writes two intermediate tensors to slow GPU memory. A compiler **fuses** the bias add and activation into the matmul's epilogue (or into one elementwise kernel), so intermediates never leave fast on-chip memory. Since many deep learning ops are **memory-bandwidth-bound** ([07-inference](../07-inference/)), fusion often gives large speedups. FlashAttention is the same idea written by hand ([07-inference/01](../07-inference/01-kv-cache-and-attention-kernels.md)).

## 5. Memory management

- GPU memory allocation (`cudaMalloc`) is slow, so frameworks keep a **caching allocator**: freed blocks go back to a pool for reuse. This is why GPU memory usage reported by `nvidia-smi` stays high after tensors are freed.
- **Fragmentation** can cause out-of-memory errors even when total free memory looks sufficient.
- Common OOM fixes: smaller batch or sequence length, mixed precision, activation checkpointing, gradient accumulation, sharding (FSDP/ZeRO), freeing references to tensors you no longer need.

## 6. Data pipelines

The GPU must never wait for data. Frameworks provide pipelines that read, decode, augment and batch data **in parallel** with training:

```mermaid
flowchart LR
    SRC["Files / object storage<br/>(images, text shards, TFRecord, Parquet)"] --> READ["Parallel readers"]
    READ --> PRE["Decode, tokenize, augment<br/>(worker processes / C++ threads)"]
    PRE --> BATCH["Shuffle + batch"]
    BATCH --> PIN["Pinned memory,<br/>prefetch next batches"]
    PIN --> GPU["GPU training step"]
```

PyTorch uses `Dataset` + `DataLoader` with worker processes; TensorFlow uses `tf.data` with a C++ threaded runtime; JAX users typically use Grain, `tf.data` or plain NumPy loaders. For LLM pretraining, data is usually pre-tokenized into shards so loading is just reading arrays.

## 7. Distributed training and deployment

Frameworks wrap collective communication (**all-reduce, all-gather, reduce-scatter**) and the parallelism strategies from [05-training/03](../05-training/03-distributed-training.md):

| Strategy | PyTorch | TensorFlow / Keras | JAX |
|----------|---------|-------------------|-----|
| Data parallel | `DistributedDataParallel` | `MirroredStrategy`, `MultiWorkerMirroredStrategy` | `jit` with sharded inputs |
| Sharded (FSDP/ZeRO) | FSDP2 `fully_shard` | Keras distribution API (JAX backend) | Sharding annotations |
| Tensor / model parallel | DTensor + `parallelize_module` | `DTensor` (experimental), Keras `ModelParallel` | `shard_map`, named shardings |
| TPUs | PyTorch/XLA | `TPUStrategy` | Native |

For **deployment**, frameworks export a self-contained artifact that runs without your training code:

| Target | PyTorch | TensorFlow | JAX |
|--------|---------|-----------|-----|
| Server | `torch.export` + AOTInductor; TorchServe-style servers; vLLM/SGLang for LLMs; ONNX Runtime | SavedModel + TF Serving | Export to StableHLO / SavedModel via `jax2tf` |
| Mobile / edge | ExecuTorch | LiteRT (formerly TF Lite) | LiteRT via conversion |
| Browser | ONNX Runtime Web | TensorFlow.js | via conversion |
| Interchange | ONNX, safetensors | ONNX (tf2onnx), SavedModel | StableHLO |

## Check yourself

1. What are strides, and why can a transpose be free while a later operation forces a copy?
2. Draw what happens between calling `matmul` in Python and a kernel running on the GPU.
3. Compare tape-based and transformation-based autodiff. Which framework uses which?
4. Why does operator fusion speed up memory-bound workloads?
5. Why does `nvidia-smi` show memory still in use after you delete a tensor?
6. Why must data loading run in parallel with training, and what tools does each framework provide?
