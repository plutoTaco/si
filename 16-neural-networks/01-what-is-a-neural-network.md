# What Is a Neural Network?

## 1. The idea in one paragraph

A neural network is a **function with millions or billions of adjustable numbers (weights)**, built by stacking many simple units. Each unit takes a weighted sum of its inputs and passes it through a simple nonlinear function. By adjusting the weights to reduce errors on examples, the network learns to map inputs (pixels, words, sensor readings) to outputs (labels, next words, actions) without anyone writing the rules. Despite the name, modern neural networks are best understood as **differentiable programs**: compositions of matrix multiplications and nonlinearities, trained by gradient descent.

## 2. Biological inspiration (and where the analogy stops)

```mermaid
flowchart LR
    subgraph BIO["Biological neuron"]
        D["Dendrites<br/>receive signals"] --> SOMA["Cell body<br/>integrates"] --> AX["Axon<br/>fires if above threshold"] --> SYN["Synapses<br/>(strengths change with learning)"]
    end
    subgraph ART["Artificial neuron"]
        X["Inputs x₁…xₙ"] --> SUM["Weighted sum<br/>Σ wᵢxᵢ + b"] --> ACT["Activation φ"] --> OUT["Output"]
    end
    BIO -. "loosely inspired" .-> ART
```

The analogy is historical, not literal. Real neurons spike in time, communicate chemically and learn with local rules; artificial ones pass real numbers and learn with backpropagation, which has no established biological counterpart. Think of neural networks as engineering, not brain simulation.

## 3. A short history

```mermaid
timeline
    title Neural networks: eighty years
    1943 : McCulloch & Pitts model neurons as logic units
    1958 : Rosenblatt's perceptron learns from examples
    1969 : Minsky & Papert show single-layer perceptrons can't learn XOR, first "AI winter" for neural nets
    1982 : Hopfield networks (associative memory)
    1986 : Backpropagation popularized (Rumelhart, Hinton, Williams)
    1989 : Universal approximation theorem · LeNet reads handwritten digits
    1997 : LSTM
    2006 : Deep belief networks revive "deep learning" (Hinton)
    2012 : AlexNet wins ImageNet on GPUs, the deep learning boom begins
    2014 : GANs, seq2seq, attention
    2016 : AlphaGo
    2017 : Transformer
    2018 : Turing Award to Bengio, Hinton and LeCun
    2020 : GPT-3, scaling laws
    2022 : ChatGPT
    2024 : Nobel Prize in Physics to Hopfield and Hinton for foundational work on artificial neural networks
```

Three things changed between the 1990s and the 2012 boom: **data** (the internet, ImageNet), **compute** (GPUs), and **engineering tricks** that made deep networks trainable (ReLU, better initialization, dropout, later normalization and residual connections).

## 4. Anatomy of a network

### The neuron

```math
y = \phi\Big(\sum_{i=1}^{n} w_i x_i + b\Big) = \phi(\mathbf{w}^\top \mathbf{x} + b)
```

- **Weights** $w_i$: how much each input matters (learned)
- **Bias** $b$: shifts the threshold (learned)
- **Activation** $\phi$: a nonlinearity such as ReLU, $\max(0, z)$

### The layer

Many neurons side by side, all reading the same inputs. Stacking their weight vectors as rows of a matrix turns the whole layer into **one matrix multiply**:

```math
\mathbf{h} = \phi(W\mathbf{x} + \mathbf{b}), \qquad W \in \mathbb{R}^{d_{out} \times d_{in}}
```

### The network

```mermaid
flowchart LR
    I["Input layer<br/>x ∈ ℝ⁷⁸⁴<br/>(a 28×28 image, flattened)"] -->|"W₁: 784×256"| H1["Hidden layer 1<br/>256 units, ReLU"]
    H1 -->|"W₂: 256×128"| H2["Hidden layer 2<br/>128 units, ReLU"]
    H2 -->|"W₃: 128×10"| O["Output layer<br/>10 logits → softmax<br/>P(digit = 0…9)"]
```

| Term | Meaning | In the diagram |
|------|---------|----------------|
| **Input layer** | The raw features (not really a layer; no weights) | 784 pixel values |
| **Hidden layers** | Intermediate representations the network invents | 256 and 128 units |
| **Output layer** | Produces the prediction | 10 class scores |
| **Width** | Units per layer | 256, 128 |
| **Depth** | Number of layers with weights | 3 |
| **Parameters** | All weights and biases | 784·256 + 256 + 256·128 + 128 + 128·10 + 10 = **235,146** |
| **Logits** | Raw output scores before softmax | 10 numbers |

## 5. The forward pass, with shapes

In practice we process a **batch** of $B$ examples at once, so every layer is a matrix–matrix multiply:

```
X   : (B, 784)
H1 = relu(X  @ W1 + b1)    (B, 784) @ (784, 256) -> (B, 256)
H2 = relu(H1 @ W2 + b2)    (B, 256) @ (256, 128) -> (B, 128)
Z  = H2 @ W3 + b3          (B, 128) @ (128, 10)  -> (B, 10)    logits
P  = softmax(Z)            (B, 10)                              probabilities, rows sum to 1
```

That's the entire computation. A transformer is the same idea with different layer types ([02-transformers](../02-transformers/)). Tracking shapes like this is the single most useful habit for reading and debugging networks ([00-math/01](../00-math/01-linear-algebra.md)).

## 6. Activation functions

| Function | Formula | Range | Use today |
|----------|---------|-------|-----------|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | (0, 1) | Binary outputs, gates in LSTMs; avoided in hidden layers (saturates) |
| Tanh | $\tanh z$ | (−1, 1) | RNNs, small networks |
| **ReLU** | $\max(0, z)$ | [0, ∞) | The default for hidden layers in MLPs and CNNs |
| Leaky ReLU | $\max(\alpha z, z)$ | ℝ | Avoids "dead" ReLUs |
| **GELU** | $z\,\Phi(z)$ | ≈ ℝ | Transformers (BERT, GPT) |
| SiLU / Swish | $z\,\sigma(z)$ | ≈ ℝ | Modern CNNs, inside SwiGLU |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | probabilities | Output layer for classification |

These are the essentials. For every activation in industry use (SwiGLU and the gated family, squared ReLU, hard-swish, SELU and more), with plots, derivatives, which models use what, and how activation and initialization interact, see [08 · Activation Functions](08-activation-functions.md).

**Why nonlinearity is essential:** without it, stacked layers collapse into one: $W_3 W_2 W_1 \mathbf{x} = W'\mathbf{x}$. A deep linear network is no more expressive than logistic regression. The XOR demo in [`code/19`](../code/19_nn_from_scratch.py) shows a linear model stuck at 50% while a network with one hidden tanh layer reaches 100%.

## 7. Why neural networks work

### Universal approximation
A network with one hidden layer and enough units can approximate any continuous function on a bounded domain as closely as you like ([Cybenko, 1989](https://link.springer.com/article/10.1007/BF02551274); [Hornik, 1991](https://www.sciencedirect.com/science/article/abs/pii/089360809190009T)). This guarantees the function *exists*, not that you can find it or that it will generalize.

### Why depth
Deep networks can represent many functions with **exponentially fewer units** than shallow ones, by reusing intermediate features. In practice, depth builds a **hierarchy of representations**:

```mermaid
flowchart LR
    P["Pixels"] --> E["Edges"] --> T["Textures,<br/>simple shapes"] --> PA["Parts<br/>(eyes, wheels)"] --> OB["Objects<br/>(faces, cars)"]
```

The same pattern appears in language models: early layers handle tokens and syntax, later ones meaning and task-specific features.

### Representation learning
The real power is that hidden layers **learn their own features** rather than relying on hand-engineered ones. The activations of a trained network's last hidden layer (its **embedding** of the input) are often useful for other tasks, which is the basis of transfer learning, fine-tuning and foundation models ([04-foundation-models](../04-foundation-models/)).

### Why they generalize (an open question)
Large networks can memorize random labels, yet generalize well on real data ([Zhang et al., 2016](https://arxiv.org/abs/1611.03530)). Explanations involve implicit biases of gradient descent, flat minima, and the structure of real data. It remains an active research area ([01-ml-foundations/01](../01-ml-foundations/01-learning-from-data.md)).

## 8. Matching the output layer to the task

| Task | Output layer | Loss | Example |
|------|-------------|------|---------|
| Binary classification | 1 unit + sigmoid | Binary cross-entropy | Spam or not |
| Multi-class classification | K units + softmax | Cross-entropy | Digit 0–9 |
| Multi-label classification | K units + sigmoid each | Binary cross-entropy per label | Tags on a photo |
| Regression | 1+ linear units | Mean squared error / Huber | House price |
| Sequence generation | Vocabulary-size softmax at each step | Cross-entropy on the next token | Language models |
| Embedding / similarity | Normalized vector | Contrastive (InfoNCE) | Search, recommendations |
| Policy (RL) | Action probabilities or values | Policy gradient / TD loss | Game playing ([01-ml-foundations/08](../01-ml-foundations/08-reinforcement-learning.md)) |

## Key resources

- ⭐ 3Blue1Brown, [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)
- ⭐ Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/), ch. 1 and 4 (a visual proof of universal approximation)
- LeCun, Bengio & Hinton, [Deep learning](https://www.nature.com/articles/nature14539) (Nature, 2015)
- Nobel Prize in Physics 2024, [scientific background on Hopfield and Hinton's work](https://www.nobelprize.org/prizes/physics/2024/advanced-information/)
- [TensorFlow Playground](https://playground.tensorflow.org/): train small networks in your browser and watch the decision boundary form

## Check yourself

1. Write the output of one neuron and of one layer in vector form.
2. Count the parameters of a 784–256–128–10 network.
3. Why does a stack of linear layers collapse into a single layer?
4. What does the universal approximation theorem promise, and what doesn't it?
5. Pick the output layer and loss for: predicting a temperature, tagging an image with multiple labels, and choosing one of 50,000 next words.
