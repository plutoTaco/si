# Neural Networks A–Z

A reference for the terms you'll meet, one line each, with a link to where they're explained. For terms beyond neural networks (RAG, agents, inference, safety), see the repo-wide [GLOSSARY](../GLOSSARY.md).

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [X](#x) · [Y](#y) · [Z](#z)

## A
- **Activation function**: the nonlinearity applied after each layer's weighted sum (ReLU, GELU, SwiGLU, tanh, sigmoid). [08](08-activation-functions.md)
- **Adam / AdamW**: adaptive optimizers with per-parameter step sizes; AdamW decouples weight decay. [00-math/05](../00-math/05-optimization.md)
- **Attention**: weighting other positions by learned relevance, the core of transformers. [02-transformers/03](../02-transformers/03-attention.md)
- **Augmentation**: random transformations of training data that teach invariances. [06](06-practical-guide.md)
- **Autoencoder**: a network that compresses its input to a small code and reconstructs it. [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md)
- **Autograd / automatic differentiation**: computing gradients automatically by recording operations. [00-math/02](../00-math/02-calculus-and-autodiff.md)

## B
- **Backpropagation**: computing every weight's gradient by applying the chain rule backward through the network. [02](02-how-neural-networks-learn.md#3-backpropagation-in-matrix-form)
- **Batch / mini-batch**: the group of examples processed together in one training step.
- **Batch normalization**: normalizing each feature over the batch to stabilize training. [01-ml-foundations/03](../01-ml-foundations/03-training-deep-networks.md)
- **Bias (parameter)**: the learned offset added to a neuron's weighted sum.
- **Bias–variance trade-off**: the tension between underfitting and overfitting. [01-ml-foundations/01](../01-ml-foundations/01-learning-from-data.md)

## C
- **Checkpoint**: a saved snapshot of model (and optimizer) state. [15-frameworks/03](../15-frameworks/03-pytorch-walkthrough.md)
- **CNN (convolutional neural network)**: learned local filters slid across a grid, sharing weights. [01-ml-foundations/05](../01-ml-foundations/05-convolutional-networks.md)
- **Contrastive learning**: learning embeddings by pulling matching pairs together and pushing others apart. [04-foundation-models/03](../04-foundation-models/03-embedding-models.md)
- **Cross-entropy**: the standard classification loss, $-\log$ of the probability of the correct class. [00-math/04](../00-math/04-information-theory.md)

## D
- **Dead ReLU**: a ReLU unit that outputs 0 for every input, so it gets no gradient and never recovers. [08](08-activation-functions.md#4-rectifiers-relu-and-its-variants)
- **Deep learning**: machine learning with many-layered neural networks.
- **Diffusion model**: a generative model that learns to reverse a gradual noising process. [04-foundation-models/02](../04-foundation-models/02-multimodal-models.md)
- **Dropout**: randomly zeroing activations during training to prevent overfitting. [03](03-build-one-from-scratch.md)
- **Data splits**: train (fit weights), validation (choose settings), test (final, untouched evaluation).

## E
- **Early stopping**: halting training when validation performance stops improving.
- **Embedding**: a learned vector representation of a discrete item or an input. [02-transformers/02](../02-transformers/02-embeddings-and-positions.md)
- **Epoch**: one full pass over the training data.
- **Exploding gradient**: gradients growing uncontrollably through many layers; fixed by clipping and normalization. [02](02-how-neural-networks-learn.md#4-why-deep-networks-were-hard-to-train-and-the-fixes)

## F
- **Feature**: an input variable, or a pattern a hidden unit has learned to detect.
- **Fine-tuning**: continuing training of a pretrained model on new data. [05-training/04](../05-training/04-fine-tuning-and-peft.md)
- **Forward pass**: computing the output from the input, layer by layer. [01](01-what-is-a-neural-network.md#5-the-forward-pass-with-shapes)
- **Fully connected (dense) layer**: every input connected to every output: $\mathbf{y} = W\mathbf{x} + \mathbf{b}$.

## G
- **GAN**: a generator trained to fool a discriminator. [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md)
- **Gating**: multiplying by a learned 0–1 signal to control information flow (LSTM, SwiGLU).
- **GELU**: $x\,\Phi(x)$, a smooth ReLU used in BERT, GPT-2/3 and ViT. [08](08-activation-functions.md#5-smooth-self-gated-activations-gelu-silu-mish)
- **GLU (gated linear unit)**: an activation of one projection multiplied by another projection; SwiGLU and GeGLU are the LLM versions. [08](08-activation-functions.md#6-gated-linear-units-why-every-modern-llm-uses-swiglu)
- **GNN (graph neural network)**: a network that passes messages between connected nodes. [01-ml-foundations/07](../01-ml-foundations/07-graph-neural-networks.md)
- **Gradient**: the vector of partial derivatives of the loss with respect to every parameter.
- **Gradient clipping**: rescaling gradients whose norm exceeds a threshold.
- **Gradient descent**: repeatedly stepping parameters against the gradient. [02](02-how-neural-networks-learn.md#2-gradient-descent)

## H
- **Hidden layer**: any layer between input and output; where representations are learned.
- **Hyperparameter**: a setting chosen by you, not learned (learning rate, batch size, depth). [06](06-practical-guide.md#5-hyperparameter-tuning)

## I
- **Inductive bias**: assumptions an architecture builds in about the data (locality, order, symmetry). [04](04-architectures.md)
- **Inference**: using a trained model to make predictions. [07-inference](../07-inference/)
- **Initialization**: how weights start (He for ReLU, Xavier for tanh); crucial for trainability. [02](02-how-neural-networks-learn.md#initialization)

## J
- **Jacobian**: the matrix of partial derivatives of a vector function's outputs with respect to its inputs; backprop multiplies by Jacobians implicitly. [00-math/02](../00-math/02-calculus-and-autodiff.md)

## K
- **KAN (Kolmogorov–Arnold Network)**: a research architecture with learnable activation functions on edges. [04](04-architectures.md#14-other-families-worth-knowing)
- **Kernel (convolution filter)**: the small weight grid a CNN slides over its input. [01-ml-foundations/05](../01-ml-foundations/05-convolutional-networks.md)
- **KL divergence**: a measure of how one probability distribution differs from another; used in VAEs, RLHF and distillation. [00-math/04](../00-math/04-information-theory.md)

## L
- **Layer**: a group of neurons that transforms its input together, usually one matrix multiply plus a nonlinearity.
- **Layer normalization / RMSNorm**: normalizing over features within each example; standard in transformers.
- **Leaky ReLU**: $\max(\alpha z, z)$ with a small $\alpha$; a ReLU that cannot die. [08](08-activation-functions.md#4-rectifiers-relu-and-its-variants)
- **Learning rate**: the step size of gradient descent; the most important hyperparameter.
- **Logits**: raw output scores before softmax.
- **Loss function**: the number training minimizes. [02](02-how-neural-networks-learn.md#1-loss-functions-defining-wrong)
- **LSTM**: a gated recurrent network that preserves information over long sequences. [01-ml-foundations/04](../01-ml-foundations/04-sequence-models.md)

## M
- **MLP (multilayer perceptron)**: a stack of fully connected layers with nonlinearities.
- **Momentum**: accumulating past gradients to accelerate and smooth descent.
- **Mixture of Experts (MoE)**: a router sends each input to a few of many expert subnetworks. [02-transformers/06](../02-transformers/06-architecture-variants.md)

## N
- **Neuron (unit)**: computes a weighted sum of inputs plus a bias, then an activation.
- **Normalization**: rescaling activations to keep training stable (BatchNorm, LayerNorm, RMSNorm).

## O
- **One-hot encoding**: a vector of zeros with a single 1 marking a category.
- **Optimizer**: the algorithm that turns gradients into parameter updates (SGD, Adam). [03](03-build-one-from-scratch.md#step-5-optimizers)
- **Overfitting**: memorizing training data at the expense of new data.

## P
- **Parameter**: a learned number (weight or bias).
- **Perceptron**: Rosenblatt's 1958 single-layer learning unit; can't solve XOR. [01](01-what-is-a-neural-network.md#3-a-short-history)
- **Pooling**: downsampling by taking the max or average over a window (CNNs).
- **Pretraining**: training on a large, general dataset before adapting to a task. [05-training/02](../05-training/02-pretraining.md)

## Q
- **Quantization**: storing weights or activations in fewer bits to save memory and time. [07-inference/02](../07-inference/02-quantization.md)

## R
- **Receptive field**: the region of the input that can influence a unit. [01-ml-foundations/05](../01-ml-foundations/05-convolutional-networks.md)
- **Regularization**: any technique that improves generalization (weight decay, dropout, augmentation). [02](02-how-neural-networks-learn.md#5-generalization-and-regularization)
- **ReLU**: $\max(0, z)$, the default hidden-layer activation.
- **Residual connection**: $y = x + F(x)$; lets very deep networks train.
- **RNN (recurrent neural network)**: processes sequences step by step with a hidden state. [01-ml-foundations/04](../01-ml-foundations/04-sequence-models.md)

## S
- **Saturation**: an activation's flat region (sigmoid, tanh at large inputs) where gradients nearly vanish. [08](08-activation-functions.md#3-squashing-functions-sigmoid-and-tanh)
- **SELU**: a scaled ELU that keeps activations at zero mean and unit variance on its own. [08](08-activation-functions.md#4-rectifiers-relu-and-its-variants)
- **Sigmoid**: $1/(1+e^{-z})$, squashes to (0, 1); used for binary outputs and gates.
- **SiLU / Swish**: $z\,\sigma(z)$; the gate inside SwiGLU, and the activation in EfficientNet, YOLO and Mamba. [08](08-activation-functions.md#5-smooth-self-gated-activations-gelu-silu-mish)
- **Softmax**: turns logits into a probability distribution. [08](08-activation-functions.md#8-output-activations-and-normalizers)
- **Squared ReLU**: $\max(0, z)^2$; sparse and GLU-like, used in Primer and Nemotron-H. [08](08-activation-functions.md#7-power-and-sparse-activations)
- **Stochastic gradient descent (SGD)**: gradient descent on random mini-batches.
- **Stride**: how far a convolution filter moves between positions.
- **SwiGLU**: $(\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}})W_{\text{down}}$, the feed-forward block in most modern LLMs. [08](08-activation-functions.md#6-gated-linear-units-why-every-modern-llm-uses-swiglu)

## T
- **Tensor**: an n-dimensional array, the basic data structure of frameworks. [15-frameworks/01](../15-frameworks/01-how-frameworks-work.md)
- **Transfer learning**: reusing a model trained on one task for another.
- **Transformer**: the attention-based architecture behind modern LLMs. [02-transformers](../02-transformers/)

## U
- **Underfitting**: a model too simple (or undertrained) to capture the pattern.
- **Universal approximation theorem**: a one-hidden-layer network can approximate any continuous function on a bounded domain. [01](01-what-is-a-neural-network.md#7-why-neural-networks-work)
- **U-Net**: an encoder–decoder with skip connections at every resolution. [01-ml-foundations/05](../01-ml-foundations/05-convolutional-networks.md)

## V
- **Validation set**: held-out data for choosing hyperparameters and early stopping.
- **Vanishing gradient**: gradients shrinking toward zero in early layers of deep networks. [02](02-how-neural-networks-learn.md#4-why-deep-networks-were-hard-to-train-and-the-fixes)
- **VAE (variational autoencoder)**: an autoencoder with a sampleable latent space. [01-ml-foundations/06](../01-ml-foundations/06-generative-models.md)
- **Vision Transformer (ViT)**: a transformer applied to image patches. [04-foundation-models/02](../04-foundation-models/02-multimodal-models.md)

## W
- **Weight**: a learned connection strength.
- **Weight decay**: shrinking weights each step (L2-style regularization).
- **Weight sharing**: reusing the same weights in many places (convolutions, RNNs).

## X
- **Xavier (Glorot) initialization**: weight variance $2/(n_{in}+n_{out})$, suited to tanh and sigmoid.
- **XOR problem**: a pattern no single-layer perceptron can learn, which shows why hidden layers matter. [`code/19`](../code/19_nn_from_scratch.py)

## Y
- **YOLO (You Only Look Once)**: a family of fast single-pass CNN object detectors ([Redmon et al., 2015](https://arxiv.org/abs/1506.02640)).

## Z
- **Zero padding**: adding zeros around an input so convolutions keep its size.
- **Zero-shot learning**: performing a task without task-specific training examples, as large pretrained models often can. [03-llms/04](../03-llms/04-in-context-learning-and-emergence.md)
