# TensorFlow Walkthrough: Keras 3 and Low-Level TensorFlow

A complete, hands-on guide. Every snippet here comes from [`code/18_tensorflow_walkthrough.py`](../code/18_tensorflow_walkthrough.py), tested with TensorFlow 2.21 and Keras 3.15; the script runs on a laptop CPU in about 15 seconds. It trains the same spiral classifier as the [PyTorch walkthrough](03-pytorch-walkthrough.md), so you can compare the two frameworks line by line. The [deep dive](04-tensorflow-deep-dive.md) explains how each piece works inside.

```mermaid
flowchart LR
    S0["0 · Install"] --> S1["1 · Tensors &<br/>variables"] --> S2["2 · GradientTape"] --> S3["3 · tf.function"] --> S4["4 · tf.data"] --> S5["5 · Keras models"] --> S6["6 · fit"] --> S7["7 · Custom loop"] --> S8["8 · Mixed precision"] --> S9["9 · Save & export"]
```

## 0. Install

```bash
pip install tensorflow
```

Linux with an NVIDIA GPU: `pip install "tensorflow[and-cuda]"`. Windows: native installs are CPU-only since TF 2.10, so use WSL2 for GPU training. Check the setup:

```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"      # set before importing keras; "jax" and "torch" also work
import tensorflow as tf, keras
print(tf.__version__, keras.__version__, tf.config.list_physical_devices("GPU"))
```

## 1. Tensors and variables

```python
x = tf.reshape(tf.range(6, dtype=tf.float32), (2, 3))
x + tf.constant([1.0, 10.0, 100.0])          # broadcasting
tf.transpose(x)                              # returns a new tensor (tensors are immutable)
v = tf.Variable([1.0, 2.0, 3.0]); v.assign_add([1.0, 1.0, 1.0])   # mutable state
with tf.device("/CPU:0"):
    y = tf.matmul(x, tf.transpose(x))        # explicit placement
```

| Task | TensorFlow | PyTorch equivalent |
|------|-----------|--------------------|
| Create | `tf.zeros`, `tf.random.normal`, `tf.constant` | `torch.zeros`, `torch.randn`, `torch.tensor` |
| Reshape | `tf.reshape`, `tf.transpose`, `tf.expand_dims`, `tf.squeeze` | `reshape`, `permute`, `unsqueeze`, `squeeze` |
| Combine | `tf.concat`, `tf.stack` | `torch.cat`, `torch.stack` |
| Reduce | `tf.reduce_sum(x, axis=1)`, `tf.reduce_mean` | `x.sum(dim=1)`, `x.mean()` |
| Index | `x[:, 1]`, `tf.gather`, `tf.boolean_mask`, `tf.where` | `x[:, 1]`, `gather`, masks, `torch.where` |
| Update | `tf.Variable.assign`, `tf.tensor_scatter_nd_update` | in-place ops (`x[i] = v`, `add_`) |
| NumPy | `t.numpy()`, `tf.convert_to_tensor(arr)` | `t.numpy()`, `torch.from_numpy` |

## 2. Gradients with `GradientTape`

```python
w = tf.Variable([2.0, -1.0]); x = tf.constant([3.0, 4.0])
with tf.GradientTape() as tape:
    loss = (tf.reduce_sum(w * x) - 1.0) ** 2
tape.gradient(loss, w)                       # [6., 8.]
```

The script also shows a **persistent** tape (several `gradient()` calls), `tape.watch()` for constants, `tf.stop_gradient`, and `@tf.custom_gradient` (an identity op that clips its gradient to [−1, 1]).

## 3. Graphs with `tf.function`

```python
@tf.function
def scaled_relu_sum(x, scale):
    if tf.reduce_sum(x) > 0:                 # AutoGraph → tf.cond
        y = tf.nn.relu(x) * scale
    else:
        y = -x
    total = tf.constant(0.0)
    for i in tf.range(3):                    # AutoGraph → tf.while_loop
        total += tf.reduce_sum(y) * tf.cast(i, tf.float32)
    return total
```

What the script measures:
- Two calls with the same input shapes are **traced once**.
- A new shape and a Python-float argument trigger **two more traces**. Pass tensors or set an `input_signature` to avoid retracing.
- `tf.autograph.to_code(fn.python_function)` shows the generated graph code, including the converted `if` and `for`.
- A small loop of matmuls runs noticeably faster as a `tf.function` than eagerly (38 ms vs 64 ms in the test run).

## 4. Input pipelines with `tf.data`

```python
train = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
         .shuffle(2400, reshuffle_each_iteration=True)
         .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
         .batch(128, drop_remainder=True)
         .prefetch(tf.data.AUTOTUNE))
val = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(512).cache().prefetch(tf.data.AUTOTUNE)
```

For files: `tf.data.Dataset.list_files("shards/*.tfrecord").interleave(tf.data.TFRecordDataset, num_parallel_calls=tf.data.AUTOTUNE)`, then `map` a parse function. For images on disk: `keras.utils.image_dataset_from_directory`.

## 5. Keras models, three ways

```python
# Sequential: a plain stack
model = keras.Sequential([keras.Input(shape=(2,)), keras.layers.Dense(64), keras.layers.LayerNormalization(),
                          keras.layers.Activation("gelu"), keras.layers.Dropout(0.1), ..., keras.layers.Dense(3)])

# Functional: wire layers like a graph
inputs = keras.Input(shape=(2,))
h = keras.layers.Dense(64)(inputs); ...
model = keras.Model(inputs, keras.layers.Dense(3)(h))

# Subclassing: Python logic in call()
@keras.saving.register_keras_serializable(package="walkthrough")
class SubclassedModel(keras.Model):
    def __init__(self, d_hidden=64, n_classes=3, **kw): ...
    def call(self, x, training=False): ...
    def get_config(self): ...                # needed to save and reload the class
```

All three have exactly 4,803 parameters, the same as the PyTorch model in the [PyTorch walkthrough](03-pytorch-walkthrough.md).

## 6. Train with `compile` and `fit`

```python
schedule = keras.optimizers.schedules.CosineDecay(3e-3, decay_steps=steps, alpha=0.1)
model.compile(optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=0.05, clipnorm=1.0),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
history = model.fit(train, validation_data=val, epochs=30, shuffle=False, callbacks=[
    keras.callbacks.ModelCheckpoint("best.keras", monitor="val_accuracy", save_best_only=True),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
])
model.evaluate(val)
```

`from_logits=True` tells the loss the model outputs raw logits (no softmax layer), which is more numerically stable. In the test run validation accuracy reached 99.8% by epoch 5 and 100% later; early stopping ended training once validation loss stopped improving.

## 7. A custom training loop

When you need full control (unusual losses, multiple optimizers, RL, gradient tricks):

```python
@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = loss_fn(y, logits)
    grads = tape.gradient(loss, model.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 1.0)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    train_acc.update_state(y, logits)
    return loss

for epoch in range(epochs):
    train_acc.reset_state()
    for x, y in train:
        loss = train_step(x, y)
```

A middle ground is overriding `train_step(self, data)` in a `keras.Model` subclass: you write the step, and `fit` still handles epochs, callbacks, distribution and progress bars.

## 8. Mixed precision

```python
keras.mixed_precision.set_global_policy("mixed_bfloat16")
layer = keras.layers.Dense(4)            # kernel stored as float32, computation in bfloat16
keras.mixed_precision.set_global_policy("float32")   # restore
```

## 9. Save, export, reload

```python
model.save("model.keras")                              # full model: architecture, weights, optimizer
reloaded = keras.models.load_model("model.keras")

model.export("saved_model")                            # inference SavedModel (for TF Serving)
served = tf.saved_model.load("saved_model")            # loads without your Python model class
served.serve(x)                                        # signatures: 'serve', 'serving_default'

model.export("model.tflite", format="litert")          # LiteRT flatbuffer for mobile/edge
```

The script verifies that each reloaded artifact reproduces the original model's outputs. The LiteRT file for this model is about 26 KB.

**Serving it:** run TF Serving (for example its Docker image) pointed at the SavedModel directory, then send REST or gRPC requests; on devices, load the `.tflite` file with the LiteRT runtime for Android, iOS or embedded targets.

## 10. TensorBoard

```python
model.fit(..., callbacks=[keras.callbacks.TensorBoard(log_dir="logs", profile_batch=(10, 20))])
```

```bash
tensorboard --logdir logs
```

Training curves, the model graph, weight histograms and the **profiler**, which shows whether the input pipeline or the model is the bottleneck.

## 11. Common errors and what they mean

| Symptom | Usual cause | Fix |
|---------|-------------|-----|
| `print` inside a `tf.function` prints only once | Python code runs only during tracing | Use `tf.print` |
| Training slows down over time, warning about retracing | Python values or changing shapes passed to a `tf.function` | Pass tensors, set `input_signature`, pad to fixed shapes |
| `ValueError: tf.function only supports singleton tf.Variables created on the first call` | Creating variables inside the function on every call | Create layers and variables outside, or once in `build` |
| Loss stuck, accuracy at chance | Logits passed to a loss expecting probabilities (or the reverse) | Match `from_logits` to whether the model ends in softmax |
| `Unknown layer` when loading `.keras` | Custom class not registered | `@keras.saving.register_keras_serializable` + `get_config` |
| GPU not found on Windows | Native Windows GPU support ended after TF 2.10 | Use WSL2, or train on CPU |
| Input pipeline bottleneck (GPU idle) | Serial `map`, no `prefetch` | `num_parallel_calls=AUTOTUNE`, `prefetch(AUTOTUNE)`, `cache()` |

## Key resources

- ⭐ [Keras 3 getting started](https://keras.io/getting_started/) and the [developer guides](https://keras.io/guides/) (functional API, writing a training loop from scratch, customizing `fit`)
- ⭐ TensorFlow guides: [tf.function](https://www.tensorflow.org/guide/function), [tf.data](https://www.tensorflow.org/guide/data), [data performance](https://www.tensorflow.org/guide/data_performance)
- [Mixed precision guide](https://keras.io/api/mixed_precision/) and [distributed training with Keras](https://keras.io/guides/distribution/)
- [LiteRT documentation](https://ai.google.dev/edge/litert) and [TF Serving with Docker](https://www.tensorflow.org/tfx/serving/docker)

## Check yourself

1. Rewrite the PyTorch training loop from [03-pytorch-walkthrough](03-pytorch-walkthrough.md) as a TensorFlow custom loop.
2. Why does the script pass `shuffle=False` to `fit`?
3. What does `from_logits=True` change, and what goes wrong if it's set incorrectly?
4. What's the difference between `model.save("m.keras")` and `model.export("dir")`?
5. How would you switch this script's Keras code to the JAX or PyTorch backend, and which parts would *not* carry over?
