"""
18_tensorflow_walkthrough.py: a complete TensorFlow + Keras 3 walkthrough in one runnable script.

    1. tensors and variables, devices
    2. GradientTape: gradients, persistent tapes, stop_gradient, custom gradients
    3. tf.function: tracing, retracing, AutoGraph, eager vs graph speed
    4. tf.data: an input pipeline with shuffle, batch, map and prefetch
    5. Keras 3: the same model three ways (Sequential, Functional, subclassing)
    6. compile / fit / evaluate with callbacks
    7. a custom training loop with tf.function
    8. mixed precision policies
    9. saving (.keras), exporting a SavedModel, reloading it without the Python model code, LiteRT

Read alongside: 15-frameworks/05-tensorflow-walkthrough.md

Run:  pip install tensorflow
      python 18_tensorflow_walkthrough.py      (CPU is fine)
"""

from __future__ import annotations

import math
import os
import tempfile
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow's C++ info logs
os.environ.setdefault("KERAS_BACKEND", "tensorflow")    # Keras 3 can also run on "jax" or "torch"

import numpy as np
import tensorflow as tf
import keras

tf.random.set_seed(0)
np.random.seed(0)


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * (70 - len(title))}")


# ---------------------------------------------------------------------------
# 1. Tensors and variables
# ---------------------------------------------------------------------------


def tensors() -> None:
    section("1. tensors and variables")
    x = tf.reshape(tf.range(6, dtype=tf.float32), (2, 3))
    print(f"x = {x.numpy().tolist()}  shape {x.shape}  dtype {x.dtype.name}  device {x.device.split('/')[-1]}")
    print(f"broadcasting (2,3) + (3,) -> {(x + tf.constant([1.0, 10.0, 100.0])).shape};  "
          f"transpose -> {tf.transpose(x).shape}")
    v = tf.Variable([1.0, 2.0, 3.0])                       # tf.Tensor is immutable; tf.Variable holds state
    v.assign_add([1.0, 1.0, 1.0])
    print(f"tf.Variable after assign_add: {v.numpy().tolist()};  GPUs visible: "
          f"{len(tf.config.list_physical_devices('GPU'))}")
    with tf.device("/CPU:0"):                              # explicit placement
        y = tf.matmul(x, tf.transpose(x))
    print(f"matmul placed on {y.device.split('/')[-1]}: {y.numpy().tolist()}")


# ---------------------------------------------------------------------------
# 2. GradientTape
# ---------------------------------------------------------------------------


@tf.custom_gradient
def clip_gradient_identity(x):
    """Identity in the forward pass; clips the gradient to [-1, 1] in the backward pass."""
    def grad(dy):
        return tf.clip_by_value(dy, -1.0, 1.0)
    return tf.identity(x), grad


def gradient_tape() -> None:
    section("2. GradientTape")
    w = tf.Variable([2.0, -1.0])
    x = tf.constant([3.0, 4.0])
    with tf.GradientTape() as tape:                        # records operations on watched variables
        loss = (tf.reduce_sum(w * x) - 1.0) ** 2
    g = tape.gradient(loss, w)
    analytic = 2 * (tf.reduce_sum(w * x) - 1.0) * x
    print(f"dL/dw tape {g.numpy().tolist()}  analytic {analytic.numpy().tolist()}")
    assert np.allclose(g.numpy(), analytic.numpy())

    c = tf.constant(3.0)
    with tf.GradientTape(persistent=True) as tape:         # persistent: call gradient() more than once
        tape.watch(c)                                      # constants must be watched explicitly
        y1, y2 = c ** 2, c ** 3
    print(f"persistent tape: dy1/dc = {tape.gradient(y1, c).numpy()}, dy2/dc = {tape.gradient(y2, c).numpy()}")
    del tape

    with tf.GradientTape() as tape:
        tape.watch(c)
        y = c * tf.stop_gradient(c)                        # treat the second factor as a constant
    print(f"with stop_gradient: d(c * sg(c))/dc = {tape.gradient(y, c).numpy()} (not 6)")

    big = tf.constant(10.0)
    with tf.GradientTape() as tape:
        tape.watch(big)
        out = clip_gradient_identity(big) * 5.0
    print(f"custom gradient: upstream gradient 5.0 clipped to {tape.gradient(out, big).numpy()}")


# ---------------------------------------------------------------------------
# 3. tf.function
# ---------------------------------------------------------------------------

TRACE_COUNT = 0


@tf.function
def scaled_relu_sum(x, scale):
    global TRACE_COUNT
    TRACE_COUNT += 1                                       # Python side effect: runs only while TRACING
    if tf.reduce_sum(x) > 0:                               # AutoGraph turns this into tf.cond
        y = tf.nn.relu(x) * scale
    else:
        y = -x
    total = tf.constant(0.0)
    for i in tf.range(3):                                  # ... and this into tf.while_loop
        total += tf.reduce_sum(y) * tf.cast(i, tf.float32)
    return total


def tf_function_demo() -> None:
    section("3. tf.function, tracing and AutoGraph")
    a = tf.constant([1.0, -2.0, 3.0])
    scaled_relu_sum(a, tf.constant(2.0))
    scaled_relu_sum(tf.constant([4.0, 5.0, 6.0]), tf.constant(3.0))   # same shape/dtype: reuses the graph
    print(f"two calls with same-shaped tensors -> traced {TRACE_COUNT} time(s)")
    scaled_relu_sum(tf.constant([1.0, 2.0]), tf.constant(2.0))         # new shape -> retrace
    scaled_relu_sum(a, 2.0)                                            # Python float -> another trace
    print(f"after a new shape and a Python-float argument -> traced {TRACE_COUNT} times "
          f"(pass tensors, or set input_signature, to avoid retracing)")
    code = tf.autograph.to_code(scaled_relu_sum.python_function)
    print(f"AutoGraph rewrote the Python if/for into graph ops ({code.count('ag__.if_stmt')} if_stmt, "
          f"{code.count('ag__.for_stmt')} for_stmt)")

    w = tf.Variable(tf.random.normal((256, 256)))

    def step(x):
        for _ in range(20):
            x = tf.tanh(tf.matmul(x, w))
        return x

    graph_step = tf.function(step)
    xb = tf.random.normal((64, 256))
    graph_step(xb)                                          # warm up (trace)
    t0 = time.perf_counter(); [step(xb) for _ in range(20)]; eager = time.perf_counter() - t0
    t0 = time.perf_counter(); [graph_step(xb) for _ in range(20)]; graph = time.perf_counter() - t0
    print(f"20 calls: eager {eager * 1e3:.0f} ms vs tf.function {graph * 1e3:.0f} ms")


# ---------------------------------------------------------------------------
# 4. tf.data
# ---------------------------------------------------------------------------


def make_spirals(n: int = 3000, k: int = 3):
    rng = np.random.default_rng(0)
    y = rng.integers(0, k, n)
    r = rng.uniform(0.1, 1.0, n)
    theta = y * 2 * math.pi / k + r * 5 + rng.normal(0, 0.15, n)
    x = np.stack([r * np.cos(theta), r * np.sin(theta)], 1).astype("float32")
    return x, y.astype("int32")


def make_datasets(batch_size: int = 128):
    section("4. tf.data pipeline")
    x, y = make_spirals()
    x_tr, y_tr, x_va, y_va = x[:2400], y[:2400], x[2400:], y[2400:]

    def augment(features, label):                           # runs inside the C++ pipeline
        return features + tf.random.normal(tf.shape(features), stddev=0.01), label

    train = (tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
             .shuffle(2400, seed=0, reshuffle_each_iteration=True)
             .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size, drop_remainder=True)
             .prefetch(tf.data.AUTOTUNE))                   # overlap input processing with training
    val = tf.data.Dataset.from_tensor_slices((x_va, y_va)).batch(512).cache().prefetch(tf.data.AUTOTUNE)
    xb, yb = next(iter(train))
    print(f"train batches of x {xb.shape}, y {yb.shape}; element spec {train.element_spec[0]}")
    return train, val


# ---------------------------------------------------------------------------
# 5. Keras 3: three ways to define the same model
# ---------------------------------------------------------------------------


def sequential_model(d_hidden=64, n_classes=3):
    return keras.Sequential([
        keras.Input(shape=(2,)),
        keras.layers.Dense(d_hidden), keras.layers.LayerNormalization(), keras.layers.Activation("gelu"),
        keras.layers.Dropout(0.1),
        keras.layers.Dense(d_hidden), keras.layers.LayerNormalization(), keras.layers.Activation("gelu"),
        keras.layers.Dropout(0.1),
        keras.layers.Dense(n_classes),
    ], name="sequential")


def functional_model(d_hidden=64, n_classes=3):
    inputs = keras.Input(shape=(2,), name="xy")
    h = inputs
    for i in range(2):
        h = keras.layers.Dense(d_hidden, name=f"dense_{i}")(h)
        h = keras.layers.LayerNormalization()(h)
        h = keras.layers.Activation("gelu")(h)
        h = keras.layers.Dropout(0.1)(h)
    outputs = keras.layers.Dense(n_classes, name="logits")(h)
    return keras.Model(inputs, outputs, name="functional")


@keras.saving.register_keras_serializable(package="walkthrough")
class SubclassedModel(keras.Model):
    def __init__(self, d_hidden=64, n_classes=3, **kwargs):
        super().__init__(**kwargs)
        self.d_hidden, self.n_classes = d_hidden, n_classes
        self.blocks = [(keras.layers.Dense(d_hidden), keras.layers.LayerNormalization(),
                        keras.layers.Dropout(0.1)) for _ in range(2)]
        self.head = keras.layers.Dense(n_classes)

    def call(self, x, training=False):
        for dense, norm, drop in self.blocks:
            x = drop(keras.activations.gelu(norm(dense(x))), training=training)
        return self.head(x)

    def get_config(self):
        return {**super().get_config(), "d_hidden": self.d_hidden, "n_classes": self.n_classes}


def keras_models() -> None:
    section("5. Keras 3 models")
    print(f"Keras {keras.__version__} running on the '{keras.backend.backend()}' backend")
    sub = SubclassedModel()
    sub(np.zeros((1, 2), "float32"))                         # subclassed models build on first call
    for m in [sequential_model(), functional_model(), sub]:
        print(f"  {m.name:12} {m.count_params():,} parameters")


# ---------------------------------------------------------------------------
# 6. compile / fit
# ---------------------------------------------------------------------------


def fit_demo(train, val, ckpt_path):
    section("6. compile / fit / evaluate")
    model = functional_model()
    steps = 30 * 18
    schedule = keras.optimizers.schedules.CosineDecay(3e-3, decay_steps=steps, alpha=0.1)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=0.05, clipnorm=1.0),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    callbacks = [keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    t0 = time.time()
    history = model.fit(train, validation_data=val, epochs=30, callbacks=callbacks, verbose=0,
                        shuffle=False)                      # the tf.data pipeline already shuffles
    for e in [0, 4, 9, len(history.history["loss"]) - 1]:
        h = history.history
        print(f"  epoch {e + 1:3d}  loss {h['loss'][e]:.3f}  val loss {h['val_loss'][e]:.3f}  "
              f"val acc {h['val_accuracy'][e]:.1%}")
    loss, acc = model.evaluate(val, verbose=0)
    print(f"  stopped after {len(history.history['loss'])} epochs in {time.time() - t0:.1f}s; "
          f"evaluate(): val acc {acc:.1%}")
    return model, acc


# ---------------------------------------------------------------------------
# 7. A custom training loop
# ---------------------------------------------------------------------------


def custom_loop(train, val, epochs=15) -> float:
    section("7. custom training loop with tf.function")
    model = SubclassedModel()
    optimizer = keras.optimizers.AdamW(learning_rate=3e-3, weight_decay=0.05)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    train_acc, val_acc = keras.metrics.SparseCategoricalAccuracy(), keras.metrics.SparseCategoricalAccuracy()

    @tf.function                                           # one compiled graph for the whole step
    def train_step(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(y, logits)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        train_acc.update_state(y, logits)
        return loss

    @tf.function
    def val_step(x, y):
        val_acc.update_state(y, model(x, training=False))

    for epoch in range(1, epochs + 1):
        train_acc.reset_state(); val_acc.reset_state()
        for x, y in train:
            loss = train_step(x, y)
        for x, y in val:
            val_step(x, y)
        if epoch in (1, 5, 10, epochs):
            print(f"  epoch {epoch:3d}  loss {float(loss):.3f}  train acc {float(train_acc.result()):.1%}  "
                  f"val acc {float(val_acc.result()):.1%}")
    return float(val_acc.result())


# ---------------------------------------------------------------------------
# 8. Mixed precision
# ---------------------------------------------------------------------------


def mixed_precision() -> None:
    section("8. mixed precision")
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    layer = keras.layers.Dense(4)
    out = layer(np.ones((2, 3), "float32"))
    print(f"  policy mixed_bfloat16: variables stored as {layer.kernel.dtype}, computed in {out.dtype}")
    keras.mixed_precision.set_global_policy("float32")      # restore the default


# ---------------------------------------------------------------------------
# 9. Saving and exporting
# ---------------------------------------------------------------------------


def save_and_export(model, val, tmp) -> None:
    section("9. save, export, reload")
    keras_path = os.path.join(tmp, "model.keras")
    model.save(keras_path)                                   # architecture + weights + optimizer state
    reloaded = keras.models.load_model(keras_path)
    x = next(iter(val))[0][:8]
    print(f"  .keras round trip matches: {np.allclose(model.predict(x, verbose=0), reloaded.predict(x, verbose=0), atol=1e-5)}")

    export_dir = os.path.join(tmp, "saved_model")
    model.export(export_dir, verbose=False)                   # inference-only SavedModel (for TF Serving etc.)
    served = tf.saved_model.load(export_dir)                  # no Python model code needed
    print(f"  SavedModel signatures: {list(served.signatures.keys())}; "
          f"reloaded outputs match: {np.allclose(served.serve(x).numpy(), model.predict(x, verbose=0), atol=1e-5)}")

    try:
        lite_path = os.path.join(tmp, "model.tflite")
        model.export(lite_path, format="litert", verbose=False)
        print(f"  LiteRT flatbuffer for mobile/edge: {os.path.getsize(lite_path) / 1024:.0f} KB")
    except Exception as e:                                    # needs the LiteRT converter to be installed
        print(f"  LiteRT export not available in this environment ({type(e).__name__}); "
              f"see the walkthrough for the LiteRT tooling")


if __name__ == "__main__":
    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}")
    tensors()
    gradient_tape()
    tf_function_demo()
    train, val = make_datasets()
    keras_models()
    with tempfile.TemporaryDirectory() as tmp:
        model, acc = fit_demo(train, val, os.path.join(tmp, "best.keras"))
        assert acc > 0.9, "the classifier should learn the spirals"
        custom_acc = custom_loop(train, val)
        assert custom_acc > 0.9
        mixed_precision()
        save_and_export(model, val, tmp)
    print("\ndone.")
