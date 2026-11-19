# 16 · Neural Networks: The Complete A–Z Guide

> Everything about neural networks in one place: what they are, why they work, how they learn, how to **build one from scratch**, the major architectures, the **frameworks and tools** used to build them, and a practical guide to training, debugging and deploying them. It ends with an A–Z reference of the terms you'll meet.

This module is a self-contained path. Where another module already goes deeper (the math in [00](../00-math/), architectures in [01](../01-ml-foundations/) and [02](../02-transformers/), frameworks in [15](../15-frameworks/)), it links there instead of repeating it.

## The whole picture

```mermaid
flowchart LR
    subgraph WHAT["What"]
        A1["Neurons, layers,<br/>activations"] --> A2["Forward pass:<br/>matrix multiplies<br/>+ nonlinearities"]
    end
    subgraph HOW["How they learn"]
        B1["Loss function"] --> B2["Backpropagation<br/>(chain rule)"] --> B3["Optimizer<br/>(SGD, Adam)"]
    end
    subgraph BUILD["Build"]
        C1["From scratch<br/>in NumPy"] --> C2["With a framework<br/>(PyTorch, Keras, JAX)"]
    end
    subgraph ZOO["Architectures"]
        D1["MLP · CNN · RNN · Transformer ·<br/>GNN · Autoencoder · GAN · Diffusion · MoE"]
    end
    subgraph SHIP["Practice"]
        E1["Training recipe, tuning,<br/>debugging, interpretability,<br/>deployment"]
    end
    WHAT --> HOW --> BUILD --> ZOO --> SHIP
```

## Reading order

1. [What Is a Neural Network?](01-what-is-a-neural-network.md): biological inspiration, history, anatomy of neurons and layers, the forward pass with shapes, why depth and nonlinearity matter, what networks actually learn
2. [How Neural Networks Learn](02-how-neural-networks-learn.md): loss functions, gradient descent, backpropagation in matrix form for any number of layers, initialization, normalization, regularization, hyperparameters
3. [Build One from Scratch](03-build-one-from-scratch.md): a step-by-step guide to writing a small neural-network library in NumPy (layers, losses, optimizers, training loop, gradient checking, saving), then the same network in PyTorch and Keras
4. [The Architecture Zoo](04-architectures.md): every major family (MLP, CNN, RNN/LSTM, transformer, GNN, autoencoders, GANs, diffusion, MoE, state-space models, and more), when to use each, and where to go deeper
5. [Frameworks & Tools](05-frameworks-and-tools.md): the full landscape, from PyTorch, TensorFlow/Keras and JAX to scikit-learn, MLX, Rust and C++ engines, mobile and browser runtimes, plus experiment tracking, tuning and visualization tools
6. [The Practical Guide](06-practical-guide.md): a training recipe with defaults, hyperparameter tuning, a debugging playbook, evaluation, interpretability, compression and deployment, hardware sizing
7. [A–Z Reference](07-a-to-z.md): neural-network terms from Activation to Zero-shot, with one-line definitions and links
8. [Activation Functions: The Complete Guide](08-activation-functions.md): every activation in use today (sigmoid and tanh, the ReLU family, GELU/SiLU/Mish, the GLU family and SwiGLU, squared ReLU and xIELU, softmax and soft-capping, Snake and sine), plotted with derivatives, which models use which, and how activation, initialization and normalization fit together. Read it after 02

## Hands-on

- [`code/19_nn_from_scratch.py`](../code/19_nn_from_scratch.py): a complete NumPy neural-network library (Linear, ReLU, Tanh, Sigmoid, Dropout, BatchNorm, Sequential, cross-entropy and MSE losses, SGD with momentum and AdamW, gradient checking, save/load), used to solve XOR, fit sin(x) and classify spirals
- [`code/20_activation_functions.py`](../code/20_activation_functions.py): 20 activations with gradient-checked derivatives, signal propagation through 50 layers, dead ReLUs, SwiGLU vs plain MLPs at equal parameters, sparsity, stable softmax, and SwiGLU's outlier growth
- [`code/01_micrograd.py`](../code/01_micrograd.py): autodiff at the level of single numbers, to see backprop in its simplest form
- [`code/17_pytorch_walkthrough.py`](../code/17_pytorch_walkthrough.py) and [`code/18_tensorflow_walkthrough.py`](../code/18_tensorflow_walkthrough.py): the same ideas in real frameworks

## Learning path inside this module

```mermaid
flowchart TD
    S1["Read 01 and 02"] --> S2["Run code/01_micrograd.py:<br/>backprop on scalars"]
    S2 --> S3["Read 03, then run code/19:<br/>backprop on matrices, a real library"]
    S3 --> S4["Rebuild the same model in PyTorch<br/>(15-frameworks/03)"]
    S4 --> S5["Read 04: pick an architecture<br/>for a problem you care about"]
    S5 --> S6["Use 05 and 06 to train it properly:<br/>tune, debug, evaluate, deploy"]
    S6 --> S7["Test yourself with 07"]
```

## Must-read

- ⭐ 3Blue1Brown, [Neural Networks](https://www.3blue1brown.com/topics/neural-networks) video series: the best visual introduction
- ⭐ Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) (free online book): builds a network from scratch with clear math
- ⭐ Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): from micrograd to GPT by hand
- ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (free, 2023): the modern textbook
- Goodfellow, Bengio & Courville, [Deep Learning](https://www.deeplearningbook.org/) (2016): the classic reference
- Zhang et al., [Dive into Deep Learning](https://d2l.ai/): runnable notebooks in PyTorch, JAX and TensorFlow
- LeCun, Bengio & Hinton, [Deep learning](https://www.nature.com/articles/nature14539) (Nature, 2015): the field's own overview
