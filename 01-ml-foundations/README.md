# 01 · Machine Learning & Deep Learning Foundations

> Before transformers, there were thirty years of ideas about how machines learn from data. Transformers kept almost all of them: losses, gradient descent, layers, nonlinearity, normalization, residuals, embeddings, attention. This module is those ideas.

## The big picture

```mermaid
flowchart TB
    D["Data (x, y)"] --> M["Model f_θ(x)"]
    M --> P["Prediction ŷ"]
    P --> L["Loss ℓ(ŷ, y)"]
    L --> G["Gradients ∇θ ℓ<br/>(backpropagation)"]
    G --> O["Optimizer update<br/>θ ← θ − η·step"]
    O --> M
```

Every learning system in this repo, from a 2-layer MLP to a trillion-parameter MoE trained with RL, is an instance of this loop. Only four things change: the **data**, the **model architecture**, the **loss/objective**, and the **optimizer**.

## Reading order

1. [Learning from Data](01-learning-from-data.md): supervised/self-supervised/RL, loss functions, generalization, bias–variance, data splits
2. [Neural Networks](02-neural-networks.md): neurons, MLPs, activations, universal approximation, backprop worked example
3. [Training Deep Networks](03-training-deep-networks.md): initialization, normalization, residuals, regularization, mixed precision, debugging
4. [Sequence Models before Transformers](04-sequence-models.md): n-grams, word embeddings, RNNs, LSTMs, seq2seq, the invention of attention

## Historical timeline

```mermaid
timeline
    title Ideas that transformers inherited
    1958 : Perceptron (Rosenblatt)
    1986 : Backpropagation popularized (Rumelhart, Hinton, Williams)
    1997 : LSTM (Hochreiter & Schmidhuber)
    2003 : Neural probabilistic language model (Bengio)
    2012 : AlexNet, deep learning on GPUs
    2013 : word2vec embeddings
    2014 : Seq2seq, Adam, Dropout, GANs
    2015 : Attention for translation (Bahdanau), BatchNorm, ResNet
    2016 : LayerNorm, GELU
    2017 : Transformer (Attention Is All You Need)
```

## Hands-on

- [`code/01_micrograd.py`](../code/01_micrograd.py): autograd + MLP trained on a toy dataset

## Best external resources

- ⭐ Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lectures 1–5 cover this whole module by building it
- ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (free PDF, 2023)
- Goodfellow, Bengio & Courville, [Deep Learning](https://www.deeplearningbook.org/) (2016): the classic reference
- Zhang et al., [Dive into Deep Learning](https://d2l.ai/): runnable notebooks
- Stanford [CS231n](https://cs231n.github.io/) notes: the clearest writing on backprop and training
