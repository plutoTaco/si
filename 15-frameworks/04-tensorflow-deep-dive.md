# TensorFlow Deep Dive

> TensorFlow was built at Google to train and deploy models across data centers, phones and browsers. Version 1 made you build a static graph and run it in a session; version 2 (2019) switched to eager execution with Keras as the main API and `tf.function` to recover graphs. Today it pairs with **Keras 3**, which runs on TensorFlow, JAX or PyTorch, and **LiteRT**, Google's on-device runtime. In 2026 TensorFlow focuses on stability for production, while Google points new generative-AI work toward Keras 3, JAX and PyTorch ([TensorFlow 2.21 release notes](https://developers.googleblog.com/whats-new-in-tensorflow-221/)).

## 1. Architecture

```mermaid
flowchart TB
    subgraph API["Python APIs"]
        KERAS["Keras 3<br/>layers, models, fit, callbacks"]
        TFAPI["tf.* core: tensors, tf.Variable,<br/>GradientTape, tf.data, tf.distribute"]
    end
    KERAS --> TFAPI
    TFAPI --> MODE{"Execution"}
    MODE -- "eager (default)" --> EAGER["Eager runtime<br/>runs each op immediately"]
    MODE -- "@tf.function" --> TRACE["Tracing + AutoGraph<br/>Python → tf.Graph (FuncGraph)"]
    TRACE --> GRAPPLER["Grappler graph optimizer<br/>constant folding, pruning,<br/>layout, op fusion (remapper)"]
    TRACE -- "jit_compile=True" --> XLA["XLA compiler<br/>HLO → fused kernels<br/>(GPU, CPU, TPU)"]
    GRAPPLER --> EXEC["Graph executor<br/>device placement, partitioning,<br/>parallel op scheduling"]
    EAGER --> KERNELS
    EXEC --> KERNELS["Op kernels<br/>Eigen, oneDNN (CPU), cuDNN / cuBLAS (GPU), TPU"]
    XLA --> HW
    KERNELS --> HW["CPU · GPU · TPU"]
    EXEC --> SM["SavedModel → TF Serving, LiteRT, TF.js"]
```

Core concepts:
- **Ops and kernels**: every operation is a registered op (with a C++ shape function and gradient) with kernels per device, much like PyTorch's ATen.
- **Graphs** (`tf.Graph`): nodes are ops, edges are tensors. Graphs can be optimized, serialized (GraphDef protobufs) and executed without Python, which is what powers SavedModel and TF Serving.
- **The runtime** places ops on devices, partitions graphs across devices and machines (inserting send/receive ops), and runs independent ops in parallel.
- **XLA** (Accelerated Linear Algebra) compiles graphs into fused kernels; it is also the compiler behind JAX and Google's TPUs.

## 2. TF 1 vs TF 2

| | TensorFlow 1.x (2015–2019) | TensorFlow 2.x (2019– ) |
|---|---|---|
| Execution | Build a graph, then `session.run(fetches, feed_dict)` | Eager by default; graphs via `@tf.function` |
| Inputs | `tf.placeholder` | Ordinary Python arguments |
| Variables | Global collections, initializers | Python objects (`tf.Variable`), tracked by Keras |
| High-level API | Several (Estimators, layers, slim) | Keras |
| Gradients | Symbolic `tf.gradients` | `tf.GradientTape` |

TF1-style code still runs through `tf.compat.v1`, but new code should use TF2 idioms.

## 3. Tensors and variables

- `tf.Tensor` is **immutable**. `tf.constant`, `tf.range`, `tf.random.normal`, and every op returns new tensors.
- `tf.Variable` holds **mutable state** (weights, counters) updated with `assign`, `assign_add`; gradients are taken with respect to variables.
- Placement is automatic (GPU if available) or explicit with `with tf.device("/GPU:0"):`.
- `tf.experimental.numpy` and `.numpy()` bridge to NumPy; ragged (`tf.RaggedTensor`) and sparse tensors handle variable-length data.

## 4. Automatic differentiation: `GradientTape`

```python
w = tf.Variable([2.0, -1.0])
with tf.GradientTape() as tape:          # records ops involving watched values
    loss = (tf.reduce_sum(w * x) - 1.0) ** 2
grad = tape.gradient(loss, w)            # reverse-mode pass over the tape
```

- Trainable variables are watched automatically; constants need `tape.watch(t)`.
- A tape is released after one `gradient()` call unless `persistent=True`.
- `tf.stop_gradient`, `@tf.custom_gradient`, `tape.jacobian` / `batch_jacobian`, and nested tapes for higher-order derivatives.

The tape is the TensorFlow counterpart of PyTorch's autograd graph ([01-how-frameworks-work](01-how-frameworks-work.md) §3): both are recorded during the forward pass.

## 5. `tf.function`: tracing, AutoGraph and retracing

```mermaid
sequenceDiagram
    participant P as Python call f(x)
    participant TF as tf.function
    participant G as Graph cache
    P->>TF: call with x (shape, dtype)
    TF->>G: is there a graph for this input signature?
    alt first time (or new signature)
        TF->>TF: TRACE: run the Python once with symbolic tensors
        Note over TF: AutoGraph rewrites if/for/while on tensors into tf.cond / tf.while_loop
        TF->>G: store the optimized concrete function
    end
    G-->>P: execute the graph (no Python per op)
```

- **Tracing** runs your Python function once with symbolic tensors to record a graph. Python side effects (`print`, appending to lists, incrementing counters) happen **only during tracing**; use `tf.print` for runtime printing.
- **AutoGraph** converts Python control flow that depends on tensor values into graph ops (`tf.cond`, `tf.while_loop`). Control flow on Python values is simply unrolled at trace time.
- **Retracing**: each new input shape, dtype, or *Python value* argument creates a new graph. Passing Python numbers in a loop can retrace on every call. Pass tensors, set `input_signature=[tf.TensorSpec(...)]`, or use `reduce_retracing=True`.
- **Variables** must be created once (on first trace), not on every call.
- `@tf.function(jit_compile=True)` compiles the function with XLA for further fusion.

Keras uses `tf.function` internally for `fit`, `evaluate` and `predict`, so most users get graph execution without writing it.

## 6. `tf.data`: input pipelines

```mermaid
flowchart LR
    SRC["Source<br/>from_tensor_slices · TFRecordDataset ·<br/>list_files + interleave · from_generator"] --> MAP["map(parse / augment,<br/>num_parallel_calls=AUTOTUNE)"]
    MAP --> CACHE["cache()<br/>(after expensive, deterministic steps)"]
    CACHE --> SH["shuffle(buffer_size)"]
    SH --> BATCH["batch(n) / padded_batch / bucket_by_sequence_length"]
    BATCH --> PRE["prefetch(AUTOTUNE)<br/>overlap with training"]
    PRE --> MODEL["model.fit / training loop"]
```

`tf.data` pipelines are graphs executed by a multithreaded C++ runtime, so preprocessing doesn't hold the Python GIL. Rules of thumb: parallelize `map`, `cache` after expensive deterministic steps, shuffle before batching with a large enough buffer, always end with `prefetch`, and use **TFRecord** shards (a simple record format of serialized `tf.train.Example` protobufs) for large datasets. The `tf.data` service can move preprocessing to separate workers. Use the TensorBoard profiler to see whether the pipeline is the bottleneck.

## 7. Keras 3

Keras 3 is a **multi-backend** framework: the same model code runs on TensorFlow, JAX or PyTorch (and OpenVINO for inference). Choose with the `KERAS_BACKEND` environment variable before importing Keras.

```mermaid
flowchart TB
    CODE["Keras model code<br/>layers · Model · fit · callbacks · keras.ops"] --> KOPS["keras.ops<br/>(NumPy-like, backend-agnostic)"]
    KOPS --> TFB["TensorFlow backend"]
    KOPS --> JAXB["JAX backend"]
    KOPS --> PTB["PyTorch backend"]
    KOPS --> OVB["OpenVINO (inference)"]
```

### Three ways to build a model

| API | Looks like | Best for |
|-----|-----------|----------|
| **Sequential** | `keras.Sequential([layer, layer, ...])` | Simple stacks |
| **Functional** | `outputs = layer(inputs)` wiring into `keras.Model(inputs, outputs)` | Multiple inputs/outputs, shared layers, skip connections; the graph is inspectable and serializable |
| **Subclassing** | `class M(keras.Model)` with `call()` | Arbitrary Python logic; most like PyTorch |

Layers create weights lazily in `build(input_shape)`, so the first call fixes their shapes. `training=True/False` switches dropout and normalization behavior.

### Training

```python
model.compile(optimizer=keras.optimizers.AdamW(1e-3), loss=..., metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=20,
          callbacks=[keras.callbacks.EarlyStopping(patience=3), keras.callbacks.ModelCheckpoint("best.keras")])
```

- **Callbacks** hook into the loop: checkpoints, early stopping, LR schedules, TensorBoard logging, custom logic.
- To customize the step but keep `fit`'s conveniences, override `train_step` in a subclassed model; for full control, write a custom loop with `GradientTape` ([05-tensorflow-walkthrough](05-tensorflow-walkthrough.md)).
- **KerasHub** provides pretrained models (LLMs such as Gemma, vision and audio models) with tokenizers and presets.

### Saving

- `model.save("model.keras")`: the native format (architecture, weights, optimizer state). Custom classes need `@keras.saving.register_keras_serializable` and `get_config`.
- `model.export("dir")`: an inference-only **SavedModel** for TF Serving; `model.export("model.tflite", format="litert")` for LiteRT (requires TensorFlow).
- Weights-only: `model.save_weights("w.weights.h5")`.

## 8. Mixed precision

```python
keras.mixed_precision.set_global_policy("mixed_bfloat16")   # or "mixed_float16" on older GPUs
```

Variables stay in float32 while computation runs in bfloat16/float16. With `mixed_float16`, Keras applies **loss scaling** automatically inside `fit` (use `LossScaleOptimizer` in custom loops). Keep the final layer's output in float32 for numerical stability.

## 9. Distributed training

| Strategy | Use |
|----------|-----|
| `MirroredStrategy` | Data parallelism across GPUs on one machine (synchronous all-reduce) |
| `MultiWorkerMirroredStrategy` | Data parallelism across machines |
| `TPUStrategy` | TPU pods |
| `ParameterServerStrategy` | Asynchronous training with parameter servers (large sparse/recommendation models) |

```python
strategy = tf.distribute.MirroredStrategy()
with strategy.scope():                      # create model and optimizer inside the scope
    model = build_model(); model.compile(...)
model.fit(dataset)                          # batches are split across replicas automatically
```

For model parallelism and sharding at LLM scale, the Google ecosystem uses **Keras 3's distribution API on the JAX backend** (`keras.distribution.DataParallel`, `ModelParallel` with a device mesh) or JAX directly.

## 10. Deployment

```mermaid
flowchart LR
    M["Trained model"] --> SMD["SavedModel<br/>(graph + weights + signatures)"]
    SMD --> SERV["TF Serving<br/>REST / gRPC, model versioning,<br/>batching"]
    SMD --> LITE["LiteRT converter<br/>→ .tflite flatbuffer<br/>(+ quantization)"]
    LITE --> DEV["Android · iOS · microcontrollers<br/>GPU / NPU acceleration"]
    SMD --> TFJS["TensorFlow.js converter<br/>→ browser / Node.js"]
    SMD --> TFX["TFX pipelines<br/>validate · transform · train ·<br/>evaluate · push"]
```

- **SavedModel**: the universal TF artifact: graphs with named **signatures** (input/output specs), variables and assets.
- **TF Serving**: a high-performance server for SavedModels with versioning and request batching.
- **LiteRT** (formerly TensorFlow Lite, renamed in 2024): the on-device runtime. Models are converted to the `.tflite` flatbuffer format, optionally quantized (int8, float16), and run with hardware acceleration. Google now positions LiteRT as its universal on-device framework, able to run models converted from PyTorch and JAX too; the converter is moving out of the core TensorFlow package.
- **TensorFlow.js**: run or train models in the browser and Node.js.
- **TFX**: end-to-end production ML pipelines (data validation, transformation, training, evaluation, deployment).
- **TensorBoard**: training curves, graphs, profiler, embeddings; also used by PyTorch and JAX projects.

## 11. Practical notes for 2026

- **Installing with GPUs**: on Linux, `pip install "tensorflow[and-cuda]"` pulls matching CUDA libraries. **Native Windows GPU support ended after TensorFlow 2.10**: use WSL2 for GPU work on Windows. CPU works natively everywhere.
- **Keras versions**: TensorFlow 2.16+ uses Keras 3 by default. Legacy `tf.keras` (Keras 2) code can use the `tf_keras` package while migrating.
- **When TensorFlow is the right choice**: you maintain existing TensorFlow systems, you deploy to mobile/edge with LiteRT or to the browser with TF.js, or your team runs TFX pipelines. For new LLM and generative work, most teams choose PyTorch, or Keras 3 / JAX in the Google ecosystem ([06-pytorch-vs-tensorflow-vs-jax](06-pytorch-vs-tensorflow-vs-jax.md)).

## Key resources

- ⭐ [TensorFlow guide](https://www.tensorflow.org/guide): especially "Introduction to graphs and tf.function", "Better performance with tf.function", "tf.data" and "Better performance with the tf.data API"
- ⭐ [Keras 3 documentation](https://keras.io/) and [developer guides](https://keras.io/guides/)
- ⭐ Abadi et al., [TensorFlow: A System for Large-Scale Machine Learning](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi) (OSDI 2016)
- Google, [What's new in TensorFlow 2.21](https://developers.googleblog.com/whats-new-in-tensorflow-221/) (2026)
- [LiteRT documentation](https://ai.google.dev/edge/litert)
- [TF Serving](https://www.tensorflow.org/tfx/guide/serving) and [TFX](https://www.tensorflow.org/tfx) guides
- Chollet, *Deep Learning with Python, 3rd ed.* (Manning): Keras 3 by its creator

## Check yourself

1. Draw what happens the first and second time you call a `tf.function` with the same input shapes.
2. Why does a `print` inside a `tf.function` run only once, and what should you use instead?
3. What causes retracing, and three ways to prevent it?
4. Order the steps of an efficient `tf.data` pipeline and explain why `prefetch` comes last.
5. Compare Sequential, Functional and subclassed Keras models. When does each fit?
6. Which artifact would you produce for (a) TF Serving, (b) an Android app, (c) a web page?
