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
5. [Convolutional Neural Networks](05-convolutional-networks.md): the convolution operation, shapes and costs, receptive fields, backprop through convolutions, LeNet → AlexNet → ResNet → ConvNeXt, U-Nets, CNNs vs ViTs
6. [Generative Models: Autoencoders, VAEs and GANs](06-generative-models.md): autoencoders, the ELBO and reparameterization trick, the GAN minimax game, mode collapse, normalizing flows, and where each lives inside today's generative systems
7. [Graphs & Graph Neural Networks](07-graph-neural-networks.md): graph basics (adjacency, Laplacian), permutation symmetry, message passing, GCN, GraphSAGE, GAT, GIN and the Weisfeiler–Lehman limit, over-smoothing, graph transformers, applications from molecules to weather
8. [Reinforcement Learning Fundamentals](08-reinforcement-learning.md): MDPs, returns and discounting, value functions, Bellman equations, bandits and exploration, dynamic programming, Monte Carlo vs TD, SARSA and Q-learning, DQN, the deadly triad
9. [Policy Gradients & Deep RL](09-deep-rl-and-policy-gradients.md): the policy gradient theorem, REINFORCE, baselines and advantages, actor-critic and GAE, TRPO and PPO, SAC, model-based RL and AlphaZero, imitation and offline RL, reward design, and how it all maps onto RL for LLMs

## Historical timeline

```mermaid
timeline
    title Ideas that transformers inherited
    1958 : Perceptron (Rosenblatt)
    1986 : Backpropagation popularized (Rumelhart, Hinton, Williams)
    1992 : Q-learning convergence (Watkins & Dayan) · REINFORCE (Williams) · TD-Gammon
    1997 : LSTM (Hochreiter & Schmidhuber)
    1998 : LeNet-5 convolutional network (LeCun)
    2003 : Neural probabilistic language model (Bengio)
    2012 : AlexNet, deep learning on GPUs
    2013 : word2vec embeddings · Variational autoencoders · DQN plays Atari from pixels
    2014 : Seq2seq, Adam, Dropout, GANs
    2015 : Attention for translation (Bahdanau), BatchNorm, ResNet
    2016 : LayerNorm, GELU · Graph convolutional networks · AlphaGo
    2017 : Transformer (Attention Is All You Need) · PPO
```

## Hands-on

- [`code/01_micrograd.py`](../code/01_micrograd.py): autograd + MLP trained on a toy dataset
- [`code/09_conv_numpy.py`](../code/09_conv_numpy.py): convolution forward and backward from scratch, im2col, pooling, receptive fields
- [`code/10_vae_gan.py`](../code/10_vae_gan.py): a VAE and a GAN trained on the same data, measured for sharpness vs mode coverage
- [`code/11_gnn_numpy.py`](../code/11_gnn_numpy.py): a graph convolutional network from scratch, semi-supervised node classification, over-smoothing
- [`code/14_rl_numpy.py`](../code/14_rl_numpy.py): bandits, value iteration, Q-learning and REINFORCE on the same gridworld

For a single end-to-end path through neural networks (theory, a from-scratch library, the architecture zoo, tools and practical training advice), see [16-neural-networks](../16-neural-networks/). When you're ready to build these with a real framework instead of from scratch, see [15-frameworks](../15-frameworks/) for PyTorch and TensorFlow deep dives and walkthroughs.

## Best external resources

- ⭐ Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lectures 1–5 cover this whole module by building it
- ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (free PDF, 2023)
- ⭐ Sutton & Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) (free): the RL textbook
- Goodfellow, Bengio & Courville, [Deep Learning](https://www.deeplearningbook.org/) (2016): the classic reference
- Zhang et al., [Dive into Deep Learning](https://d2l.ai/): runnable notebooks
- Stanford [CS231n](https://cs231n.github.io/) notes: the clearest writing on backprop and training
