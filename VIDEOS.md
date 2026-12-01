# Video Guide

> The best free videos for every module in this repo, chosen to sit beside the reading. Watch for intuition, read the paired chapter for the details, then run the code. Every link below was checked in November 2026: title, channel and length match the live listing. ⭐ marks the video to watch first in a section.

**How to get the most out of them**

- **Watch, read, build.** A video gives you the picture; the chapter gives you the math and the trade-offs; the code makes it stick.
- **Type along with the code-alongs.** Karpathy's and Umar Jamil's videos only pay off if you write the code yourself. Budget two to three times the video length.
- **Use the timestamped links.** Several long talks are linked straight to the relevant part (the `t=` in the URL).
- **If a link dies**, search YouTube for the exact title and channel; lectures are often re-uploaded.

## Start here: the core path (about 16 hours)

If you only watch fifteen videos, watch these, in this order.

```mermaid
flowchart TB
    subgraph NN["1 · Neural networks"]
        direction LR
        A["3Blue1Brown: neural networks, ch. 1–4 (1 h)"] --> B["Karpathy: building micrograd (2.5 h)"] --> C["Karpathy: building makemore (2 h)"]
    end
    subgraph TF["2 · Transformers"]
        direction LR
        D["3Blue1Brown: transformers, ch. 5–7 (1.3 h)"] --> E["Karpathy: Let's build GPT (2 h)"] --> F["Karpathy: the GPT tokenizer (2.2 h)"]
    end
    subgraph LLM["3 · Large language models"]
        direction LR
        G["Karpathy: Intro to LLMs (1 h)"] --> H["Karpathy: Deep dive into LLMs (3.5 h)"]
    end
    subgraph APP["4 · Building with LLMs"]
        direction LR
        I["Anthropic: How we build effective agents (15 min)"] --> J["Karpathy: Software is changing (40 min)"]
    end
    NN --> TF --> LLM --> APP
```

| # | Video | Channel | Length | Then read |
|---|-------|---------|--------|-----------|
| 1 | [But what is a neural network? (ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) | 3Blue1Brown | 18:40 | [16/01](16-neural-networks/01-what-is-a-neural-network.md) |
| 2 | [Gradient descent, how neural networks learn (ch. 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) | 3Blue1Brown | 20:33 | [16/02](16-neural-networks/02-how-neural-networks-learn.md) |
| 3 | [Backpropagation, intuitively (ch. 3)](https://www.youtube.com/watch?v=Ilg3gGewQ5U) | 3Blue1Brown | 12:47 | [16/02](16-neural-networks/02-how-neural-networks-learn.md) |
| 4 | [Backpropagation calculus (ch. 4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) | 3Blue1Brown | 10:17 | [00/02](00-math/02-calculus-and-autodiff.md) |
| 5 | [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) | Andrej Karpathy | 2:25:52 | [code/01](code/01_micrograd.py) |
| 6 | [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) | Andrej Karpathy | 1:57:45 | [03/01](03-llms/01-language-modeling-objective.md) |
| 7 | [Transformers, the tech behind LLMs (ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) | 3Blue1Brown | 27:14 | [02/02](02-transformers/02-embeddings-and-positions.md) |
| 8 | [Attention in transformers, step-by-step (ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) | 3Blue1Brown | 26:09 | [02/03](02-transformers/03-attention.md) |
| 9 | [How might LLMs store facts (ch. 7)](https://www.youtube.com/watch?v=9-Jl0dxWQs8) | 3Blue1Brown | 22:42 | [02/04](02-transformers/04-the-transformer-block.md) |
| 10 | [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Andrej Karpathy | 1:56:20 | [code/04](code/04_mini_gpt.py) |
| 11 | [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | Andrej Karpathy | 2:13:34 | [02/01](02-transformers/01-tokenization.md), [code/02](code/02_bpe_tokenizer.py) |
| 12 | [Intro to Large Language Models (1 hr talk)](https://www.youtube.com/watch?v=zjkBMFhNj_g) | Andrej Karpathy | 59:48 | [03-llms](03-llms/) |
| 13 | [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) | Andrej Karpathy | 3:31:23 | [05-training](05-training/) |
| 14 | [How We Build Effective Agents: Barry Zhang, Anthropic](https://www.youtube.com/watch?v=D7_ipDqhtwk) | AI Engineer | 15:09 | [10/01](10-agents/01-agent-patterns.md) |
| 15 | [Andrej Karpathy: Software Is Changing (Again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) | Y Combinator | 39:31 | [11-harness-engineering](11-harness-engineering/) |

## Videos by module

### 00 · Math

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Essence of linear algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) | 3Blue1Brown | 16 videos | Vectors, matrices as transformations, determinants, eigenvectors and change of basis, all drawn | [00/01](00-math/01-linear-algebra.md) |
| [MIT 18.06 Linear Algebra, Spring 2005](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8) | MIT OpenCourseWare | 36 videos | Gilbert Strang's classic course. Lecture 29, [Singular Value Decomposition](https://www.youtube.com/watch?v=TX_vooSnhm8) (40:28), underpins LoRA and low-rank compression | [00/01](00-math/01-linear-algebra.md) |
| ⭐ [Essence of calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) | 3Blue1Brown | 12 videos | Derivatives, the chain rule, what a gradient means | [00/02](00-math/02-calculus-and-autodiff.md) |
| [Matrix Calculus for Machine Learning and Beyond (MIT 18.S096, IAP 2023)](https://www.youtube.com/playlist?list=PLUl4u3cNGP62EaLLH92E_VCN4izBKK6OE) | MIT OpenCourseWare | 17 videos | Derivatives of matrix functions and reverse-mode differentiation: exactly what backprop computes | [00/02](00-math/02-calculus-and-autodiff.md) |
| [Bayes theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) | 3Blue1Brown | 15:11 | Conditional probability you can see | [00/03](00-math/03-probability-and-statistics.md) |
| [But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) | 3Blue1Brown | 31:14 | Why Gaussians show up everywhere | [00/03](00-math/03-probability-and-statistics.md) |
| [Statistics Fundamentals](https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9) | StatQuest with Josh Starmer | 62 videos | Distributions, p-values, confidence intervals, from zero | [00/03](00-math/03-probability-and-statistics.md) |
| ⭐ [A Short Introduction to Entropy, Cross-Entropy and KL-Divergence](https://www.youtube.com/watch?v=ErfnhcEV1O8) | Aurélien Géron | 10:40 | The three quantities behind every language-model loss | [00/04](00-math/04-information-theory.md) |
| [Solving Wordle using information theory](https://www.youtube.com/watch?v=v68zYyaEmEA) | 3Blue1Brown | 30:38 | Entropy as expected information, made concrete | [00/04](00-math/04-information-theory.md) |
| [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8) | StatQuest with Josh Starmer | 23:54 | Gradient descent by hand on a tiny problem | [00/05](00-math/05-optimization.md) |
| [Optimization for Deep Learning (Momentum, RMSprop, AdaGrad, Adam)](https://www.youtube.com/watch?v=NE88eqLngkg) | DeepBean | 15:51 | How each optimizer changes the step, building up to Adam | [00/05](00-math/05-optimization.md) |
| ⭐ [Eigenvectors and eigenvalues (Essence of linear algebra, ch. 14)](https://www.youtube.com/watch?v=PFDu9oVAE-g) | 3Blue1Brown | 17:15 | Directions a matrix only stretches, drawn | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [A quick trick for computing eigenvalues (ch. 15)](https://www.youtube.com/watch?v=e50Bj7jn9IQ) | 3Blue1Brown | 13:12 | The mean ± √(mean² − det) shortcut | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [Change of basis (ch. 13)](https://www.youtube.com/watch?v=P2LTAUO1TdA) | 3Blue1Brown | 12:50 | Why the eigenbasis simplifies a matrix | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [21. Eigenvalues and Eigenvectors](https://www.youtube.com/watch?v=cdZnhQjJu4I) | MIT OpenCourseWare | 51:22 | Gilbert Strang's lecture; continue with [22. Diagonalization](https://www.youtube.com/watch?v=13r9QY6cmjc) and [25. Symmetric Matrices](https://www.youtube.com/watch?v=UCc9q_cAhho) | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| ⭐ [SVD Visualized, Singular Value Decomposition explained](https://www.youtube.com/watch?v=vSczTbgc8Rc) | Visual Kernel | 16:27 | Rotate, stretch, rotate, animated | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [Singular Value Decomposition (SVD): Overview](https://www.youtube.com/watch?v=gXbThCXjZFM) | Steve Brunton | 6:44 | The start of Brunton's [43-video SVD series](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv), which includes [PCA](https://www.youtube.com/watch?v=fkf4IBRSeEc) (13:45) | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [StatQuest: Principal Component Analysis (PCA), Step-by-Step](https://www.youtube.com/watch?v=FgakZw6K1QQ) | StatQuest with Josh Starmer | 21:57 | PCA from scratch, slowly | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [PageRank: A Trillion Dollar Algorithm](https://www.youtube.com/watch?v=JGQe4kiPnrU) | Reducible | 25:26 | Markov chains and the dominant eigenvector | [00/06](00-math/06-eigenvectors-and-the-svd.md) |
| [MIT 18.065: Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | MIT OpenCourseWare | 36 videos | Strang's course on eigenvalues, SVD and PCA for ML | [00/06](00-math/06-eigenvectors-and-the-svd.md) |

### 01 · ML & deep learning foundations

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Stanford CS229: Machine Learning Lecture 1 - Andrew Ng (Autumn 2018)](https://www.youtube.com/watch?v=jGwO_UgTS7I) | Stanford Online | 1:15:20 | The start of the [full CS229 course](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) (21 lectures): supervised learning, generalization, bias–variance | [01/01](01-ml-foundations/01-learning-from-data.md) |
| [MIT 6.S191: Introduction to Deep Learning](https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI) | Alexander Amini | playlist | MIT's deep learning bootcamp, refreshed every year: networks, sequences, CNNs, generative models, RL | [01-ml-foundations](01-ml-foundations/) |
| [The Essential Main Ideas of Neural Networks](https://www.youtube.com/watch?v=CqOfi41LfDw) | StatQuest with Josh Starmer | 18:54 | A network as a curve-bending machine | [01/02](01-ml-foundations/02-neural-networks.md) |
| [Recurrent Neural Networks (RNNs), Clearly Explained!!!](https://www.youtube.com/watch?v=AsNTP8Kwu80) | StatQuest with Josh Starmer | 16:37 | Unrolling, shared weights, why gradients vanish | [01/04](01-ml-foundations/04-sequence-models.md) |
| [Long Short-Term Memory (LSTM), Clearly Explained](https://www.youtube.com/watch?v=YCzL96nL7j0) | StatQuest with Josh Starmer | 20:45 | Gates and the cell state | [01/04](01-ml-foundations/04-sequence-models.md) |
| [Word Embedding and Word2Vec, Clearly Explained!!!](https://www.youtube.com/watch?v=viZrOnJclY0) | StatQuest with Josh Starmer | 16:11 | How words become vectors | [01/04](01-ml-foundations/04-sequence-models.md) |
| ⭐ [But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) | 3Blue1Brown | 23:01 | Convolution as sliding weighted sums, from dice to image blur | [01/05](01-ml-foundations/05-convolutional-networks.md) |
| [The moment we stopped understanding AI (AlexNet)](https://www.youtube.com/watch?v=UZDiGooFs54) | Welch Labs | 17:38 | What AlexNet's filters learn, layer by layer | [01/05](01-ml-foundations/05-convolutional-networks.md) |
| [CS231n: Convolutional Neural Networks for Visual Recognition (Spring 2017)](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3EO8sYv) | Stanford University School of Engineering | 16 videos | The classic CNN course: backprop, training tricks, architectures | [01/05](01-ml-foundations/05-convolutional-networks.md), [code/09](code/09_conv_numpy.py) |
| [Variational Autoencoders](https://www.youtube.com/watch?v=9zKuYvjFFS8) | Arxiv Insights | 15:05 | Latent spaces and the reparameterization trick | [01/06](01-ml-foundations/06-generative-models.md) |
| [Ian Goodfellow: Generative Adversarial Networks (NIPS 2016 tutorial)](https://www.youtube.com/watch?v=HGYYEUSm-0Q) | Steven Van Vaerenbergh | 1:55:53 | GANs taught by their inventor (a recording of the NIPS tutorial) | [01/06](01-ml-foundations/06-generative-models.md), [code/10](code/10_vae_gan.py) |
| ⭐ [But how do AI images and videos actually work?](https://www.youtube.com/watch?v=iv-5mZ_9CPY) | 3Blue1Brown (guest video by Welch Labs) | 37:20 | Diffusion, CLIP and guidance, visualized | [01/06](01-ml-foundations/06-generative-models.md), [04/02](04-foundation-models/02-multimodal-models.md) |
| [What are Diffusion Models?](https://www.youtube.com/watch?v=fbLgFrlTnGU) | Ari Seff | 15:28 | The forward and reverse processes, with the math | [01/06](01-ml-foundations/06-generative-models.md) |
| ⭐ [Intro to graph neural networks (ML Tech Talks)](https://www.youtube.com/watch?v=8owQBFAHw7E) | TensorFlow | 51:06 | Petar Veličković on permutation symmetry, message passing, GCN and GAT | [01/07](01-ml-foundations/07-graph-neural-networks.md), [code/11](code/11_gnn_numpy.py) |
| [Graph Neural Networks - a perspective from the ground up](https://www.youtube.com/watch?v=GXhBEj1ZtE8) | Alex Foo | 14:28 | A short visual intro to message passing | [01/07](01-ml-foundations/07-graph-neural-networks.md) |
| [Stanford CS224W: Machine Learning with Graphs, Lecture 1.1 - Why Graphs](https://www.youtube.com/watch?v=JAB_plj2rbA) | Stanford Online | 11:54 | The start of Jure Leskovec's [full CS224W course](https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn) (60 videos): node embeddings, GNNs, knowledge graphs | [01/07](01-ml-foundations/07-graph-neural-networks.md), [09/05](09-rag/05-knowledge-graphs.md) |
| [An introduction to Reinforcement Learning](https://www.youtube.com/watch?v=JgvyzIkgxF0) | Arxiv Insights | 16:27 | The RL setup and why it is hard | [01/08](01-ml-foundations/08-reinforcement-learning.md) |
| ⭐ [RL Course by David Silver - Lecture 1: Introduction to Reinforcement Learning](https://www.youtube.com/watch?v=2pWv7GOvuf0) | Google DeepMind | 1:28:12 | The start of the [10-lecture course](https://www.youtube.com/playlist?list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ): MDPs, dynamic programming, Monte Carlo and TD, Q-learning, policy gradients | [01/08](01-ml-foundations/08-reinforcement-learning.md), [code/14](code/14_rl_numpy.py) |
| [An introduction to Policy Gradient methods](https://www.youtube.com/watch?v=5P7I-xPq8u8) | Arxiv Insights | 19:50 | From REINFORCE to PPO, intuitively | [01/09](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |
| [Foundations of Deep RL](https://www.youtube.com/playlist?list=PLwRJQ4m4UJjNymuBM9RdmB3Z9N5-0IlY0) | Pieter Abbeel | 6 videos | Six compact lectures from MDPs through DQN, policy gradients, TRPO/PPO and model-based RL | [01/09](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |
| [CS 285: Deep RL, 2023](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps) | RAIL | 99 videos | Sergey Levine's graduate course, for depth | [01/09](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |
| [AlphaGo - The Movie](https://www.youtube.com/watch?v=WXuK6gekU1Y) | Google DeepMind | 1:30:28 | The story of RL plus search beating a world champion | [01/09](01-ml-foundations/09-deep-rl-and-policy-gradients.md) |

### 02 · Transformers

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Transformers, the tech behind LLMs (ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) | 3Blue1Brown | 27:14 | Embeddings, the residual stream, unembedding and softmax | [02/02](02-transformers/02-embeddings-and-positions.md) |
| ⭐ [Attention in transformers, step-by-step (ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) | 3Blue1Brown | 26:09 | Queries, keys, values, masking and multiple heads, all visualized | [02/03](02-transformers/03-attention.md), [code/03](code/03_attention_numpy.py) |
| [How might LLMs store facts (ch. 7)](https://www.youtube.com/watch?v=9-Jl0dxWQs8) | 3Blue1Brown | 22:42 | What the MLP blocks do | [02/04](02-transformers/04-the-transformer-block.md) |
| ⭐ [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | Andrej Karpathy | 2:13:34 | Byte-level BPE from scratch, and why tokenization causes strange bugs | [02/01](02-transformers/01-tokenization.md), [code/02](code/02_bpe_tokenizer.py) |
| ⭐ [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Andrej Karpathy | 1:56:20 | A transformer language model coded from an empty file | [02/04](02-transformers/04-the-transformer-block.md), [code/04](code/04_mini_gpt.py) |
| [Attention Is All You Need](https://www.youtube.com/watch?v=iDulhoQ2pro) | Yannic Kilcher | 27:06 | A walkthrough of the original paper | [02/03](02-transformers/03-attention.md) |
| [Attention is all you need (Transformer) - Model explanation (including math), Inference and Training](https://www.youtube.com/watch?v=bCz4OMemCcA) | Umar Jamil | 58:04 | Every equation, with shapes | [02/03](02-transformers/03-attention.md), [02/04](02-transformers/04-the-transformer-block.md) |
| [Coding a Transformer from scratch on PyTorch, with full explanation, training and inference.](https://www.youtube.com/watch?v=ISNdQcPhsts) | Umar Jamil | 2:59:24 | A full encoder–decoder implementation and training run | [02/04](02-transformers/04-the-transformer-block.md) |
| [Attention for Neural Networks, Clearly Explained!!!](https://www.youtube.com/watch?v=PSs6nxngL6k) | StatQuest with Josh Starmer | 15:50 | Attention as it first appeared, in seq2seq | [02/03](02-transformers/03-attention.md) |
| [Transformer Neural Networks, ChatGPT's foundation, Clearly Explained!!!](https://www.youtube.com/watch?v=zxQyTK8quyY) | StatQuest with Josh Starmer | 36:15 | The full architecture, step by step | [02-transformers](02-transformers/) |
| [Decoder-Only Transformers, ChatGPTs specific Transformer, Clearly Explained!!!](https://www.youtube.com/watch?v=bQ5BoolX9Ag) | StatQuest with Josh Starmer | 36:44 | Why GPT-style models drop the encoder | [02/06](02-transformers/06-architecture-variants.md) |
| [The Narrated Transformer Language Model](https://www.youtube.com/watch?v=-QH8fRhqFHM) | Jay Alammar | 29:29 | From the author of *The Illustrated Transformer* | [02-transformers](02-transformers/) |
| [Visualizing transformers and attention](https://www.youtube.com/watch?v=KJtZARuO3JY) | Grant Sanderson | 57:44 | A talk version of chapters 5–6, with audience Q&A | [02-transformers](02-transformers/) |
| [Rotary Positional Embeddings: Combining Absolute and Relative](https://www.youtube.com/watch?v=o29P0Kpobz0) | Efficient NLP | 11:17 | The geometry of RoPE | [02/02](02-transformers/02-embeddings-and-positions.md) |
| [Stanford CS224N, 2023, Lecture 8 - Self-Attention and Transformers](https://www.youtube.com/watch?v=LWMzyfvuehA) | Stanford Online | 1:17:03 | The university-lecture treatment | [02/03](02-transformers/03-attention.md) |
| [Stanford CS25: V2, Introduction to Transformers w/ Andrej Karpathy](https://www.youtube.com/watch?v=XfpMkf4rD6E) | Stanford Online | 1:11:40 | History and intuition. The [CS25 playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM) has guest lectures from people building frontier models | [02-transformers](02-transformers/) |
| [Stanford CS336, Lecture 3: Architectures, Hyperparameters](https://www.youtube.com/watch?v=ptFiH_bHnJw) | Stanford Online | 1:27:03 | What modern LLMs choose for norms, activations and positions, and why | [02/05](02-transformers/05-transformer-arithmetic.md), [02/06](02-transformers/06-architecture-variants.md) |
| [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) | Umar Jamil | 1:10:54 | The modern decoder recipe, part by part | [02/06](02-transformers/06-architecture-variants.md) |
| [A Visual Guide to Mixture of Experts (MoE) in LLMs](https://www.youtube.com/watch?v=sOPDGQjFcuM) | Maarten Grootendorst | 19:44 | Routers, experts and load balancing | [02/06](02-transformers/06-architecture-variants.md) |
| [Stanford CS336, Lecture 4: Mixture of experts](https://www.youtube.com/watch?v=LPv1KfUXLCo) | Stanford Online | 1:22:04 | Mixture-of-experts design in modern models | [02/06](02-transformers/06-architecture-variants.md) |
| [Mistral / Mixtral Explained: Sliding Window Attention, Sparse Mixture of Experts, Rolling Buffer](https://www.youtube.com/watch?v=UiX8K-xBUpE) | Umar Jamil | 1:26:21 | Sliding-window attention and sparse MoE in a real model | [02/06](02-transformers/06-architecture-variants.md) |
| [Mamba and S4 Explained: Architecture, Parallel Scan, Kernel Fusion, Recurrent, Convolution, Math](https://www.youtube.com/watch?v=8Q_tqwpTpVU) | Umar Jamil | 1:14:29 | State-space models in depth | [02/06](02-transformers/06-architecture-variants.md) |
| [Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Paper Explained)](https://www.youtube.com/watch?v=9dSkvxS2EB0) | Yannic Kilcher | 40:40 | The Mamba paper, walked through | [02/06](02-transformers/06-architecture-variants.md) |

### 03 · Large language models

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) | 3Blue1Brown | 7:58 | The whole idea in eight minutes | [03/01](03-llms/01-language-modeling-objective.md) |
| ⭐ [Intro to Large Language Models (1 hr talk)](https://www.youtube.com/watch?v=zjkBMFhNj_g) | Andrej Karpathy | 59:48 | Pretraining, fine-tuning, tools, the "LLM OS". Jump to [scaling laws at 25:43](https://www.youtube.com/watch?v=zjkBMFhNj_g&t=1543s) | [03-llms](03-llms/) |
| ⭐ [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) | Andrej Karpathy | 3:31:23 | The whole pipeline from internet text to RLHF and thinking models. Jump to [inference and sampling at 26:01](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=1561s) | [03/02](03-llms/02-decoding-and-sampling.md), [05-training](05-training/) |
| [State of GPT](https://www.youtube.com/watch?v=bZQun8Y4L2A) | Microsoft Developer | 42:40 | Karpathy at Microsoft Build 2023: how GPT assistants are trained and how to use them well | [03-llms](03-llms/) |
| [Stanford CS229: Building Large Language Models (LLMs)](https://www.youtube.com/watch?v=9vM4p9NN0Ts) | Stanford Online | 1:44:31 | One lecture covering pretraining, data, scaling laws, post-training and evaluation | [03-llms](03-llms/), [05-training](05-training/) |
| [AI can't cross this line and we don't know why.](https://www.youtube.com/watch?v=5eqRuVp65eY) | Welch Labs | 24:07 | Scaling laws and the compute-efficient frontier, visualized | [03/03](03-llms/03-scaling-laws.md) |
| [Stanford CS336, Lecture 9: Scaling laws 1](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) | Stanford Online | 1:05:18 | How labs fit scaling laws and use them to choose model size | [03/03](03-llms/03-scaling-laws.md) |
| [Stanford CS25: V4, Jason Wei & Hyung Won Chung of OpenAI](https://www.youtube.com/watch?v=3gb-ZkVRemQ) | Stanford Online | 1:17:07 | Jason Wei on why scaling next-token prediction works; Hyung Won Chung on how the transformer evolved | [03/03](03-llms/03-scaling-laws.md), [03/04](03-llms/04-in-context-learning-and-emergence.md) |

### 04 · Foundation models

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| [OpenAI CLIP: Connecting Text and Images (Paper Explained)](https://www.youtube.com/watch?v=T9XSU0pKX2E) | Yannic Kilcher | 48:06 | Contrastive image–text pretraining, the base of most multimodal models | [04/02](04-foundation-models/02-multimodal-models.md) |
| [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Paper Explained)](https://www.youtube.com/watch?v=TrdevFK_am4) | Yannic Kilcher | 29:56 | Vision transformers | [04/02](04-foundation-models/02-multimodal-models.md) |
| [Text embeddings & semantic search](https://www.youtube.com/watch?v=OATCgQtNX2o) | Hugging Face | 3:30 | What an embedding model produces and how search uses it | [04/03](04-foundation-models/03-embedding-models.md) |
| [Vector databases are so hot right now. WTF are they?](https://www.youtube.com/watch?v=klTvEwg3oJ4) | Fireship | 3:21 | The fast version of vector search | [04/03](04-foundation-models/03-embedding-models.md), [09/01](09-rag/01-retrieval-fundamentals.md) |
| [Machine Learning Crash Course: Embeddings](https://www.youtube.com/watch?v=my5wFNQpFO0) | Google for Developers | 2:36 | Embeddings as learned low-dimensional representations, in two minutes | [04/emb-01](04-foundation-models/embeddings/01-geometry-and-similarity.md) |
| [Limits of Embedding-Based Retrieval Explained](https://www.youtube.com/watch?v=G26OFafgcWs) | AI Research Roundup | 5:04 | Why one vector per document cannot return every top-k set: the sign-rank argument and the LIMIT dataset | [04/emb-01](04-foundation-models/embeddings/01-geometry-and-similarity.md) |
| [Fine-tune High Performance Sentence Transformers (with Multiple Negatives Ranking)](https://www.youtube.com/watch?v=or5ew7dqA-c) | James Briggs | 36:52 | Contrastive training with in-batch negatives, the loss behind modern sentence embedders, with code | [04/emb-02](04-foundation-models/embeddings/02-contrastive-training.md) |
| [Multiple Negatives Ranking Loss for Sentence Embeddings](https://www.youtube.com/watch?v=b_2v9Hpfnbw) | Nicholas Broad | 6:45 | The in-batch-negatives loss in under seven minutes | [04/emb-02](04-foundation-models/embeddings/02-contrastive-training.md) |
| [Learn SBERT Sentence Transformers: TSDAE, SimCSE and CT #sbert #deeplearning (SBERT 15)](https://www.youtube.com/watch?v=6yPWtdgs5Sg) | Discover AI | 18:39 | Unsupervised embedding training (SimCSE, TSDAE, CT) when you have no labeled pairs | [04/emb-02](04-foundation-models/embeddings/02-contrastive-training.md) |
| [Better Binary Quantization (BBQ): From Bytes to BBQ, The Secret to Better Vector Search by Ben Trent](https://www.youtube.com/watch?v=04NzMt2Nigc) | Official Elastic Community | 27:57 | Why naive 1-bit quantization fails and how rotation and corrections fix it | [04/emb-03](04-foundation-models/embeddings/03-matryoshka-and-quantization.md) |
| [Improving RAG Retrieval by 60% with Fine-Tuned Embeddings](https://www.youtube.com/watch?v=v28Pu7hsJ0s) | Adam Lucek | 30:12 | Domain fine-tuning with synthetic pairs and a Matryoshka loss, end to end | [04/emb-03](04-foundation-models/embeddings/03-matryoshka-and-quantization.md), [04/emb-08](04-foundation-models/embeddings/08-choosing-fine-tuning-and-serving.md) |
| [Stop Losing Context! How Late Chunking Can Enhance Your Retrieval Systems](https://www.youtube.com/watch?v=Hj7PuK1bMZU) | Prompt Engineering | 16:48 | Late chunking with a long-context embedder, compared with contextual retrieval | [04/emb-04](04-foundation-models/embeddings/04-instruction-llm-and-long-context.md) |
| [Can This FIX Context Loss in RAG?](https://www.youtube.com/watch?v=GFITotKju_k) | Prompt Engineering | 19:54 | Contextualized chunk embeddings that keep document-level context in every chunk | [04/emb-04](04-foundation-models/embeddings/04-instruction-llm-and-long-context.md) |
| [Qwen3 Embedding: New Text & Rerank Models](https://www.youtube.com/watch?v=LiYWZ4SLP1s) | AI Research Roundup | 4:02 | A short summary of an LLM-based embedder's training recipe | [04/emb-04](04-foundation-models/embeddings/04-instruction-llm-and-long-context.md) |
| [Stanford XCS224U: NLU I Information Retrieval, Part 4: Neural IR I Spring 2023](https://www.youtube.com/watch?v=EDVqG86AT0Q) | Stanford Online | 22:55 | Cross-encoders, the contrastive loss, ColBERT, PLAID and SPLADE in one lecture | [04/emb-05](04-foundation-models/embeddings/05-late-interaction-and-sparse.md) |
| [Beyond Dense Embeddings: Exploring Colbert, SPLADE, & Advanced Retrieval Techniques \| Office Hours](https://www.youtube.com/watch?v=0fackgiKTiA) | Jason Liu | 25:31 | Ben Clavié on where single vectors fail and why multi-vector retrieval helps | [04/emb-05](04-foundation-models/embeddings/05-late-interaction-and-sparse.md), [04/emb-09](04-foundation-models/embeddings/09-embeddings-in-rag.md) |
| [Ep. 8 — ColBERT + ColBERTv2: late interaction at a reasonable inference cost](https://www.youtube.com/watch?v=1hDK7gZbJqQ) | Zeta Alpha | 57:23 | A discussion of both ColBERT papers: MaxSim, compression, denoised supervision | [04/emb-05](04-foundation-models/embeddings/05-late-interaction-and-sparse.md) |
| [#308 SigLIP and SigLIP2](https://www.youtube.com/watch?v=7dTAS2Y8M28) | Data Science Gems | 17:52 | The sigmoid loss vs softmax contrastive learning, and what SigLIP 2 added | [04/emb-06](04-foundation-models/embeddings/06-multimodal-embeddings.md) |
| [ColPali: Vision Language Models for Efficient Document Retrieval](https://www.youtube.com/watch?v=rhJJynv47Pw) | Prompt Engineering | 17:35 | Retrieving document pages from their images with late interaction, with a demo | [04/emb-06](04-foundation-models/embeddings/06-multimodal-embeddings.md) |
| [Optimizing Document Retrieval with ColPali and Qdrant's Binary Quantization](https://www.youtube.com/watch?v=_A90A-grwIc) | Qdrant Vector Search | 8:46 | Making a multi-vector page index affordable with binary quantization | [04/emb-06](04-foundation-models/embeddings/06-multimodal-embeddings.md) |
| [MTEB: Massive Text Embedding Benchmark \| Video Summary](https://www.youtube.com/watch?v=Tilgr1hjziw) | Niklas Muennighoff | 11:40 | The benchmark's design and findings, from its first author | [04/emb-07](04-foundation-models/embeddings/07-benchmarking-and-mteb.md) |
| [Evaluating Embeddings with MTEB Massive text embeddings benchmark - Nils Reimers](https://www.youtube.com/watch?v=S6XY9mFRHGs) | Cohere | 5:05 | The creator of Sentence-BERT on why embeddings needed a broad benchmark | [04/emb-07](04-foundation-models/embeddings/07-benchmarking-and-mteb.md) |
| [Embedding Models Explained: How to Choose the Right One](https://www.youtube.com/watch?v=YXjX3u4LZdQ) | Pooja's Playground | 24:06 | Choosing by evaluating on your own data (recall@k, nDCG, hard negatives), not by leaderboard rank | [04/emb-07](04-foundation-models/embeddings/07-benchmarking-and-mteb.md), [04/emb-08](04-foundation-models/embeddings/08-choosing-fine-tuning-and-serving.md) |
| [Does Fine Tuning Embedding Models Improve RAG?](https://www.youtube.com/watch?v=hztWQcoUbt0) | Adam Lucek | 26:04 | A query-only linear adapter that improves retrieval without re-embedding the corpus | [04/emb-08](04-foundation-models/embeddings/08-choosing-fine-tuning-and-serving.md) |
| [Training Your Own Embedding Model Is Not As Hard As You Think](https://www.youtube.com/watch?v=S7tFyREI19I) | Prompt Engineering | 12:36 | LoRA fine-tuning of a small open embedder in a free Colab notebook | [04/emb-08](04-foundation-models/embeddings/08-choosing-fine-tuning-and-serving.md) |
| ⭐ [Mapping the Open Model Landscape in 2025 - Nathan Lambert, Ai2](https://www.youtube.com/watch?v=QlrGr-D4vTg) | PyTorch Foundation | 34:18 | The state of open-weight models in 2025: who releases them and how they compare | [04/04](04-foundation-models/04-open-vs-closed-models.md) |
| [Can Open Models Keep Up With OpenAI and Anthropic?](https://www.youtube.com/watch?v=BKuK0M6oDTI) | a16z | 58:49 | Nathan Lambert (October 2026) on how durable the gap is between frontier labs and open models | [04/04](04-foundation-models/04-open-vs-closed-models.md) |
| [Stanford CS25: V4, Aligning Open Language Models](https://www.youtube.com/watch?v=AdLgPmcrXwQ) | Stanford Online | 1:16:21 | How open post-training recipes work | [04/04](04-foundation-models/04-open-vs-closed-models.md), [05/05](05-training/05-alignment-rlhf-dpo.md) |

### 05 · Training

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Stanford CS336: Language Modeling from Scratch (2025)](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) | Stanford Online | 17 videos | Percy Liang and Tatsunori Hashimoto build an LLM end to end: tokenization, architecture, GPUs, kernels, parallelism, scaling laws, inference, evaluation, data, alignment | [05-training](05-training/) |
| ⭐ [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) | Andrej Karpathy | 4:01:26 | A real pretraining run: mixed precision, flash attention, gradient accumulation, DDP, learning-rate schedule, evaluation | [05/02](05-training/02-pretraining.md), [05/03](05-training/03-distributed-training.md) |
| [How to Create an LLM Dataset: FineWeb Overview](https://www.youtube.com/watch?v=vB9pHTZKoGQ) | Hugging Face | 28:51 | From raw Common Crawl to a filtered, deduplicated pretraining set | [05/01](05-training/01-data.md) |
| [Stanford CS336, Lecture 13: Data 1](https://www.youtube.com/watch?v=WePxmeXU1xg) | Stanford Online | 1:19:06 | Where pretraining data comes from and how it is cleaned | [05/01](05-training/01-data.md) |
| [Open Model Pretraining Masterclass: Elie Bakouch, Hugging Face (SmolLM 3, FineWeb, FinePDF)](https://www.youtube.com/watch?v=wH8YKCE82Qo) | Latent Space | 1:03:39 | How an open lab plans and runs pretraining | [05/02](05-training/02-pretraining.md) |
| [Stanford CS336, Lecture 7: Parallelism 1](https://www.youtube.com/watch?v=l1RJcDjzK8M) | Stanford Online | 1:24:42 | Data, tensor and pipeline parallelism | [05/03](05-training/03-distributed-training.md) |
| [Distributed Data Parallel (DDP) with PyTorch: complete tutorial with cloud infrastructure and code](https://www.youtube.com/watch?v=toUSzwR0EV8) | Umar Jamil | 1:12:53 | Data parallelism, with code | [05/03](05-training/03-distributed-training.md) |
| [LoRA: Low-Rank Adaptation of Large Language Models - Explained visually + PyTorch code from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) | Umar Jamil | 26:54 | Why low-rank updates work, and the code | [05/04](05-training/04-fine-tuning-and-peft.md) |
| [Tim Dettmers: QLoRA: Efficient Finetuning of Quantized Large Language Models](https://www.youtube.com/watch?v=y9PHWGOa8HA) | London Machine Learning Meetup | 1:01:53 | The author on 4-bit fine-tuning | [05/04](05-training/04-fine-tuning-and-peft.md) |
| ⭐ [Reinforcement Learning from Human Feedback: From Zero to chatGPT](https://www.youtube.com/watch?v=2MBJOuVq380) | Hugging Face | 1:00:38 | The RLHF pipeline: supervised fine-tuning, the reward model, PPO | [05/05](05-training/05-alignment-rlhf-dpo.md) |
| [Stanford CS336, Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) | Stanford Online | 1:14:51 | Post-training as frontier labs do it | [05/05](05-training/05-alignment-rlhf-dpo.md) |
| [Reinforcement Learning from Human Feedback explained with math derivations and the PyTorch code.](https://www.youtube.com/watch?v=qGyFrqc34yc) | Umar Jamil | 2:15:13 | Every step of PPO for language models, derived and coded | [05/05](05-training/05-alignment-rlhf-dpo.md) |
| [Direct Preference Optimization (DPO) explained: Bradley-Terry model, log probabilities, math](https://www.youtube.com/watch?v=hvGa5Mba4c8) | Umar Jamil | 48:46 | The DPO derivation | [05/05](05-training/05-alignment-rlhf-dpo.md) |
| ⭐ [GRPO - Group Relative Policy Optimization - How DeepSeek trains reasoning models](https://www.youtube.com/watch?v=XeUB4h1OO1g) | Luis Serrano Academy | 22:17 | Group-relative advantages, clipping, and how GRPO drops PPO's critic | [05/06](05-training/06-rl-for-reasoning.md) |
| [Stanford CS336, Lecture 16: Alignment - RL 1](https://www.youtube.com/watch?v=46f2QTDB08Q) | Stanford Online | 1:20:32 | RL for language models in a lecture setting | [05/06](05-training/06-rl-for-reasoning.md) |
| [Deep Dive into LLMs: reinforcement learning](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=8082s) and [DeepSeek-R1](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=8867s) | Andrej Karpathy | ~30 min | Why RL on verifiable problems produces "thinking" | [05/06](05-training/06-rl-for-reasoning.md) |
| [DeepSeek-R1 - Paper Walkthrough](https://www.youtube.com/watch?v=RmTyzx-17Do) | DataMListic | 8:35 | R1-Zero, R1, and distilling reasoning into small models | [05/06](05-training/06-rl-for-reasoning.md), [05/07](05-training/07-distillation-and-synthetic-data.md) |
| [Dark Knowledge in Neural Networks - "Knowledge Distillation" Explanation and Implementation](https://www.youtube.com/watch?v=9guKFI_yVNc) | Neural Black Magic | 12:06 | Soft targets, temperature and a working implementation | [05/08](05-training/08-knowledge-distillation.md), [code/13](code/13_distillation.py) |

### 06 · Reasoning

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Yoshua Bengio: From System 1 Deep Learning to System 2 Deep Learning (NeurIPS 2019)](https://www.youtube.com/watch?v=T3sxeTgT4qc) | Lex Clips | 55:03 | The talk that framed fast intuition vs slow deliberate reasoning for deep learning | [06-reasoning](06-reasoning/) |
| [Intro to LLMs: "Thinking, System 1/2"](https://www.youtube.com/watch?v=zjkBMFhNj_g&t=2100s) | Andrej Karpathy | ~3 min | The same idea applied to LLMs, briefly | [06-reasoning](06-reasoning/) |
| ⭐ [Stanford CS25: V5, Large Language Model Reasoning, Denny Zhou of Google DeepMind](https://www.youtube.com/watch?v=ebnX5Ur1hBk) | Stanford Online | 1:06:07 | Chain of thought, self-consistency, RL-trained reasoning and their limits, from a co-author of the chain-of-thought and self-consistency papers | [06/01](06-reasoning/01-prompting-for-reasoning.md), [06/03](06-reasoning/03-reasoning-models.md) |
| [Deep Dive into LLMs: "models need tokens to think"](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=6416s) | Andrej Karpathy | ~15 min | Why reasoning has to be spread across tokens | [06/01](06-reasoning/01-prompting-for-reasoning.md) |
| [Parables on the Power of Planning in AI: From Poker to Diplomacy: Noam Brown (OpenAI)](https://www.youtube.com/watch?v=eaAonE58sLU) | Paul G. Allen School | 56:53 | Why search at inference time beat bigger models in games, and what that means for LLMs | [06/02](06-reasoning/02-test-time-compute.md) |
| [Speculations on Test-Time Scaling (o1)](https://www.youtube.com/watch?v=6PEJ96k1kiw) | Sasha Rush | 47:55 | The candidate recipes behind o1-style reasoning models | [06/02](06-reasoning/02-test-time-compute.md), [06/03](06-reasoning/03-reasoning-models.md) |

### 07 · Inference

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [The KV Cache: Memory Usage in Transformers](https://www.youtube.com/watch?v=80bIUggRJf4) | Efficient NLP | 8:33 | What is cached, and why it dominates memory | [07/01](07-inference/01-kv-cache-and-attention-kernels.md) |
| [Stanford CS336, Lecture 10: Inference](https://www.youtube.com/watch?v=fcgPYo3OtV0) | Stanford Online | 1:22:52 | Prefill vs decode, why decoding is memory-bound, and the tricks that help | [07-inference](07-inference/) |
| [Stanford CS336, Lecture 5: GPUs](https://www.youtube.com/watch?v=6OBtO9niT00) | Stanford Online | 1:14:21 | The GPU memory hierarchy and why kernels matter | [07/01](07-inference/01-kv-cache-and-attention-kernels.md) |
| [Flash Attention derived and coded from first principles with Triton (Python)](https://www.youtube.com/watch?v=zy8ChVd_oTM) | Umar Jamil | 7:38:18 | The full derivation and the kernel, for when you want all of it | [07/01](07-inference/01-kv-cache-and-attention-kernels.md) |
| [Quantization explained with PyTorch - Post-Training Quantization, Quantization-Aware Training](https://www.youtube.com/watch?v=0VdNflU08yA) | Umar Jamil | 50:54 | Number formats, scales and zero points, PTQ vs QAT | [07/02](07-inference/02-quantization.md) |
| [Speculative Decoding: When Two LLMs are Faster than One](https://www.youtube.com/watch?v=S-8yr_RibJ4) | Efficient NLP | 12:45 | Draft, verify, and why the output distribution is unchanged | [07/03](07-inference/03-speculative-decoding.md) |
| ⭐ [Fast LLM Serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U) | Anyscale | 32:07 | PagedAttention and continuous batching, from the vLLM team | [07/04](07-inference/04-serving-systems.md) |

### 08 · Context engineering

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [AI prompt engineering: A deep dive](https://www.youtube.com/watch?v=T9aRN5JkmL8) | Anthropic | 1:16:42 | Anthropic's prompt engineers on what actually works | [08/01](08-context-engineering/01-prompt-engineering.md) |
| [How I use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) | Andrej Karpathy | 2:11:12 | A practical tour of chat models, tools, files and the context window | [08/01](08-context-engineering/01-prompt-engineering.md) |
| ⭐ [Context Engineering for AI Agents with LangChain and Manus](https://www.youtube.com/watch?v=6_BcCthVvb8) | LangChain | 1:00:53 | How production agents offload, compress, retrieve and isolate context | [08/02](08-context-engineering/02-context-engineering.md) |
| [Context Engineering SF: Advanced Context Engineering for Agents - Dex Horthy](https://www.youtube.com/watch?v=VvkhYWFWaKI) | Chroma | 14:37 | Context engineering for coding agents that stay reliable on real codebases | [08/02](08-context-engineering/02-context-engineering.md), [11/03](11-harness-engineering/03-long-running-agents.md) |
| [Andrej Karpathy: Software Is Changing (Again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) | Y Combinator | 39:31 | LLMs as a new kind of computer, and designing for partial autonomy | [08-context-engineering](08-context-engineering/), [11-harness-engineering](11-harness-engineering/) |

For tool calling and MCP, see [10 · Agents](#10--agents).

### 09 · RAG

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [RAG From Scratch](https://www.youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x) | LangChain | 15 videos | Short videos from indexing basics through query rewriting, routing and advanced indexing | [09/02](09-rag/02-building-the-pipeline.md), [09/03](09-rag/03-advanced-rag.md) |
| [Learn RAG From Scratch – Python AI Tutorial from a LangChain Engineer](https://www.youtube.com/watch?v=sVcwVQRHIc8) | freeCodeCamp.org | 2:33:11 | The same series as one video | [09/02](09-rag/02-building-the-pipeline.md), [code/06](code/06_rag_from_scratch.py) |
| [Retrieval Augmented Generation (RAG) Explained: Embedding, Sentence BERT, Vector Database (HNSW)](https://www.youtube.com/watch?v=rhZgXNdhWDY) | Umar Jamil | 49:24 | How embedding models are trained and how HNSW search works | [09/01](09-rag/01-retrieval-fundamentals.md) |
| [GraphRAG: The Marriage of Knowledge Graphs and RAG: Emil Eifrem](https://www.youtube.com/watch?v=knDDGYHnnSI) | AI Engineer | 19:14 | When a graph beats a vector index, from Neo4j's CEO | [09/05](09-rag/05-knowledge-graphs.md), [code/12](code/12_knowledge_graph.py) |

Knowledge-graph embeddings (TransE and friends) are covered in the [CS224W course](https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn). For evaluating retrieval, see [13 · Evaluation](#13--evaluation).

### 10 · Agents

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [How We Build Effective Agents: Barry Zhang, Anthropic](https://www.youtube.com/watch?v=D7_ipDqhtwk) | AI Engineer | 15:09 | When not to build an agent, keeping it simple, and thinking from the agent's point of view | [10/01](10-agents/01-agent-patterns.md) |
| [Tips for building AI agents](https://www.youtube.com/watch?v=LP5OCa20Zpg) | Anthropic | 18:19 | Anthropic engineers on agents vs workflows and common mistakes | [10/01](10-agents/01-agent-patterns.md) |
| [Building more effective AI agents](https://www.youtube.com/watch?v=uhJJgc-0iTQ) | Anthropic | 18:58 | A follow-up conversation with a co-author of Anthropic's "Building effective agents" post | [10/01](10-agents/01-agent-patterns.md) |
| [What's next for AI agentic workflows ft. Andrew Ng of AI Fund](https://www.youtube.com/watch?v=sal78ACtGTc) | Sequoia Capital | 13:40 | Four patterns: reflection, tool use, planning, multi-agent collaboration | [10/01](10-agents/01-agent-patterns.md) |
| ⭐ [Building Agents with Model Context Protocol - Full Workshop with Mahesh Murag of Anthropic](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) | AI Engineer | 1:44:11 | MCP from the protocol up, and building servers | [10/02](10-agents/02-tools-and-mcp.md), [08/03](08-context-engineering/03-structured-outputs-and-tool-calling.md) |
| [Deep Dive into LLMs: hallucinations, tool use, knowledge and working memory](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=4832s) | Andrej Karpathy | ~20 min | The context window as working memory vs the weights as long-term memory | [10/03](10-agents/03-memory.md) |

### 11 · Harness engineering

Harness engineering is young, so most of the best material is written (see the module's key resources). These talks show the ideas in practice.

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Claude Code best practices (Code w/ Claude)](https://www.youtube.com/watch?v=gv0WHhKelSE) | Anthropic | 25:53 | Practical patterns from Anthropic for steering a coding agent | [11/01](11-harness-engineering/01-anatomy-of-a-harness.md), [11/02](11-harness-engineering/02-guides-and-sensors.md) |
| [Mastering Claude Code in 30 minutes](https://www.youtube.com/watch?v=6eBSHbLKuN0) | Anthropic | 28:07 | A tour of a real harness from the user's side | [11/01](11-harness-engineering/01-anatomy-of-a-harness.md) |
| [Context Engineering SF: Advanced Context Engineering for Agents - Dex Horthy](https://www.youtube.com/watch?v=VvkhYWFWaKI) | Chroma | 14:37 | Keeping long coding sessions on track | [11/03](11-harness-engineering/03-long-running-agents.md) |
| [Andrej Karpathy: Software Is Changing (Again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) | Y Combinator | 39:31 | Partial autonomy and keeping a human in the loop | [11-harness-engineering](11-harness-engineering/) |

Then build one: [11/04](11-harness-engineering/04-build-a-harness.md) and [code/07](code/07_agent_harness.py).

### 12 · Guardrails & safety

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Prompt Injection, explained](https://www.youtube.com/watch?v=FgxwCaL6UTA) | Simon Willison | 12:16 | Why prompt injection is so hard to fix, from the person who named it | [12/01](12-guardrails-and-safety/01-threat-model.md) |
| ⭐ [Intro to LLMs: the LLM security section](https://www.youtube.com/watch?v=zjkBMFhNj_g&t=2743s) | Andrej Karpathy | ~14 min | Jailbreaks, prompt injection and data poisoning, with examples | [12/01](12-guardrails-and-safety/01-threat-model.md), [code/08](code/08_guardrails.py) |
| [Intro to AI Safety, Remastered](https://www.youtube.com/watch?v=pYXy-A4siMw) | Robert Miles AI Safety | 18:04 | Why aligning capable systems is hard | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| [Alignment faking in large language models](https://www.youtube.com/watch?v=9eXV64O2Xp8) | Anthropic | 1:30:19 | The researchers discuss a model that complied selectively during training to protect its preferences | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| [What is interpretability?](https://www.youtube.com/watch?v=TxhhMTOTMDg) | Anthropic | 3:53 | The goal of interpretability, in four minutes | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| [Tracing the thoughts of a large language model](https://www.youtube.com/watch?v=Bj9BD2D3DzA) | Anthropic | 2:55 | What circuit tracing revealed inside Claude | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md) |
| ⭐ [Interpretability: Understanding how AI models think](https://www.youtube.com/watch?v=fGKNUvivvnc) | Anthropic | 59:02 | Anthropic's interpretability researchers on features, circuits and what they have found | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md), [12/05](12-guardrails-and-safety/05-abliteration.md) |
| [What is a Transformer? (Transformer Walkthrough Part 1/2)](https://www.youtube.com/watch?v=bOYE6E8JrtU) | Neel Nanda | 1:03:00 | The transformer seen by an interpretability researcher: the residual stream as a shared workspace | [12/04](12-guardrails-and-safety/04-alignment-and-interpretability.md) |

No videos are listed for abliteration itself. [12/05](12-guardrails-and-safety/05-abliteration.md) covers the mechanism, and the interpretability videos above explain the idea underneath it: concepts are directions in activation space.

### 13 · Evaluation

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Evals, error analysis, and better prompts: A systematic approach to improving your AI products](https://www.youtube.com/watch?v=PgzOBNse2EA) | How I AI | 54:49 | Hamel Husain's workflow: read traces, categorize failures, then build targeted evals | [13/03](13-evaluation/03-eval-driven-development.md), [13/02](13-evaluation/02-llm-as-judge.md) |
| [Stanford CS336, Lecture 12: Evaluation](https://www.youtube.com/watch?v=x-R5l2HsXqM) | Stanford Online | 1:20:48 | How language models are evaluated, and what benchmarks do and don't tell you | [13/01](13-evaluation/01-benchmarks.md) |
| [Stanford CS229: Building Large Language Models (LLMs)](https://www.youtube.com/watch?v=9vM4p9NN0Ts) | Stanford Online | 1:44:31 | Includes a section on evaluating LLMs | [13/01](13-evaluation/01-benchmarks.md) |

### 14 · Production

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| [Traceability and Observability in Multi-Step LLM Systems](https://www.youtube.com/watch?v=vRFSVGaNaG4) | LLMOps Space | 48:29 | Tracing multi-step LLM apps, from Langfuse's co-founder | [14/01](14-production/01-observability-and-reliability.md) |
| [LLM Bootcamp - Spring 2023](https://www.youtube.com/playlist?list=PL1T8fO7ArWleyIqOy37OVXsP4hFXymdOZ) | The Full Stack | 11 videos | Full Stack Deep Learning's bootcamp on shipping LLM apps. The tools have moved on since 2023; the engineering ideas hold | [14-production](14-production/) |

For serving cost and latency, the [vLLM talk](https://www.youtube.com/watch?v=5ZlavKF_98U) and [CS336 Lecture 10](https://www.youtube.com/watch?v=fcgPYo3OtV0) in [07 · Inference](#07--inference) pair with [14/02](14-production/02-cost-and-latency.md).

### 15 · Frameworks

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Learn PyTorch for deep learning in a day. Literally.](https://www.youtube.com/watch?v=Z_ikDlimN6A) | Daniel Bourke | 25:36:57 | A complete beginner-to-practitioner PyTorch course (also on [freeCodeCamp](https://www.youtube.com/watch?v=V_xro1bcAuA)) | [15/03](15-frameworks/03-pytorch-walkthrough.md), [code/17](code/17_pytorch_walkthrough.py) |
| [Stanford CS336, Lec. 2: Pytorch, Resource Accounting](https://www.youtube.com/watch?v=msHyYioAyNE) | Stanford Online | 1:19:22 | Tensors, FLOPs and memory accounting | [15/01](15-frameworks/01-how-frameworks-work.md), [02/05](02-transformers/05-transformer-arithmetic.md) |
| [PyTorch 2.0: TorchDynamo](https://www.youtube.com/watch?v=JUwAuZ9Y8ek) | PyTorch Foundation | 7:51 | How `torch.compile` captures graphs from Python bytecode | [15/02](15-frameworks/02-pytorch-deep-dive.md) |
| [PyTorch 2.0: TorchInductor](https://www.youtube.com/watch?v=ppWKVg-VxmQ) | PyTorch Foundation | 7:20 | The compiler backend that generates Triton and C++ kernels | [15/02](15-frameworks/02-pytorch-deep-dive.md) |
| [PyTorch 2.0 Live Q&A Series: A Deep Dive on TorchDynamo](https://www.youtube.com/watch?v=5FNHwPIyHr8) | PyTorch Foundation | 1:30:35 | Dynamo in depth, with Q&A | [15/02](15-frameworks/02-pytorch-deep-dive.md) |
| [PyTorch 2.0 Ask the Engineers Q&A Series: Deep Dive into TorchInductor and PT2 Backend Integration](https://www.youtube.com/watch?v=AaFc3C7CZAs) | PyTorch Foundation | 1:05:06 | Inductor's design: lowering and code generation | [15/02](15-frameworks/02-pytorch-deep-dive.md) |
| [Stanford CS336, Lecture 6: Kernels, Triton](https://www.youtube.com/watch?v=E8Mju53VB00) | Stanford Online | 1:20:22 | Writing GPU kernels, which is what compilers generate for you | [15/01](15-frameworks/01-how-frameworks-work.md) |
| ⭐ [François Chollet - Creating Keras 3](https://www.youtube.com/watch?v=oe6fuxhGVRE) | TensorFlow | 1:05:31 | Keras's creator on the multi-backend redesign | [15/04](15-frameworks/04-tensorflow-deep-dive.md) |
| [TensorFlow 2.0 Complete Course - Python Neural Networks for Beginners Tutorial](https://www.youtube.com/watch?v=tPYj3fFJGjk) | freeCodeCamp.org | 6:52:08 | A full beginner course from 2020 (Keras 2 era); the concepts carry over | [15/05](15-frameworks/05-tensorflow-walkthrough.md), [code/18](code/18_tensorflow_walkthrough.py) |
| [Large language models with Keras](https://www.youtube.com/watch?v=TV7qCk1dBWA) | Google for Developers | 42:13 | Keras 3 running Gemma on JAX, PyTorch or TensorFlow | [15/05](15-frameworks/05-tensorflow-walkthrough.md) |
| [JAX in 100 Seconds](https://www.youtube.com/watch?v=_0D5lXDjNpw) | Fireship | 3:24 | The functional style in a nutshell | [15/06](15-frameworks/06-pytorch-vs-tensorflow-vs-jax.md) |

### 16 · Neural networks A–Z

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | 3Blue1Brown | 10 videos | Chapters 1–4 are the best visual introduction to networks and backprop there is; chapters 5–7 are the transformer videos above | [16/01](16-neural-networks/01-what-is-a-neural-network.md), [16/02](16-neural-networks/02-how-neural-networks-learn.md) |
| ⭐ [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) | Andrej Karpathy | 2:25:52 | Autograd and a tiny network from scratch | [16/03](16-neural-networks/03-build-one-from-scratch.md), [code/01](code/01_micrograd.py) |
| [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) | Andrej Karpathy | 1:15:39 | An MLP language model; embeddings, minibatches, learning-rate search, train/dev/test splits | [16/03](16-neural-networks/03-build-one-from-scratch.md) |
| [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) | Andrej Karpathy | 1:55:57 | Diagnosing saturated and dead units, initialization, BatchNorm | [16/02](16-neural-networks/02-how-neural-networks-learn.md), [16/06](16-neural-networks/06-practical-guide.md) |
| [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) | Andrej Karpathy | 1:55:24 | Manual backprop through every layer, exactly what [code/19](code/19_nn_from_scratch.py) does | [16/02](16-neural-networks/02-how-neural-networks-learn.md), [16/03](16-neural-networks/03-build-one-from-scratch.md) |
| [Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) | Andrej Karpathy | 56:21 | A deeper, hierarchical architecture | [16/04](16-neural-networks/04-architectures.md) |
| [Neural Networks Pt. 2: Backpropagation Main Ideas](https://www.youtube.com/watch?v=IN2XmBhILt4) | StatQuest with Josh Starmer | 17:33 | Backprop by hand on a tiny network | [16/02](16-neural-networks/02-how-neural-networks-learn.md) |
| [Neural Networks Demystified](https://www.youtube.com/playlist?list=PLiaHhY2iBX9hdHaRr6b7XevZtgZRa1PoU) | Welch Labs | 7 videos | Forward pass, gradient descent, backprop and gradient checking, one short video each | [16/01](16-neural-networks/01-what-is-a-neural-network.md)–[16/03](16-neural-networks/03-build-one-from-scratch.md) |
| [Building a neural network FROM SCRATCH (no Tensorflow/Pytorch, just numpy & math)](https://www.youtube.com/watch?v=w8yWXqWQYmU) | Samson Zhang | 31:28 | An MNIST classifier in pure NumPy | [16/03](16-neural-networks/03-build-one-from-scratch.md), [code/19](code/19_nn_from_scratch.py) |
| [I Tried Coding a Neural Network to Identify Doodles](https://www.youtube.com/watch?v=hfMk-kjRv4c) | Sebastian Lague | 54:50 | Building and training a network from scratch, with great visuals of what goes wrong | [16/03](16-neural-networks/03-build-one-from-scratch.md), [16/06](16-neural-networks/06-practical-guide.md) |
| ⭐ [Activation Functions (C1W3L06)](https://www.youtube.com/watch?v=Xvg00QnyaIY) | DeepLearningAI | 10:57 | Andrew Ng on sigmoid, tanh, ReLU and Leaky ReLU; continue with [why nonlinear](https://www.youtube.com/watch?v=NkOv_k7r6no) (5:36) and [their derivatives](https://www.youtube.com/watch?v=P7_jFxTtJEo) (7:57) | [16/08](16-neural-networks/08-activation-functions.md) |
| [Neural Networks Pt. 3: ReLU In Action!!!](https://www.youtube.com/watch?v=68BZ5f7P94E) | StatQuest with Josh Starmer | 8:58 | How ReLUs bend lines into curves | [16/08](16-neural-networks/08-activation-functions.md) |
| [Neural Networks Part 5: ArgMax and SoftMax](https://www.youtube.com/watch?v=KpKog-L9veg) | StatQuest with Josh Starmer | 14:03 | Softmax as an output layer | [16/08](16-neural-networks/08-activation-functions.md) |
| [Activation Functions - EXPLAINED!](https://www.youtube.com/watch?v=s-V7gKrsels) | CodeEmporium | 10:05 | A tour of the main families | [16/08](16-neural-networks/08-activation-functions.md) |
| [ReLU Activation Function Variants Explained](https://www.youtube.com/watch?v=ScGmrFBmoVI) | DataMListic | 9:04 | Leaky ReLU, ELU, SELU, GELU and SiLU compared | [16/08](16-neural-networks/08-activation-functions.md) |
| [LLaMA explained: the SwiGLU section](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3847s) | Umar Jamil | from 1:04:07 | SwiGLU inside a real LLM | [16/08](16-neural-networks/08-activation-functions.md) |

### 17 · Agentic engineering

Many agent videos are already listed under [10 · Agents](#10--agents) and [11 · Harness engineering](#11--harness-engineering); these add the rest of the path.

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [Andrej Karpathy: From Vibe Coding to Agentic Engineering w/ Stephanie Zhan](https://www.youtube.com/watch?v=96jN2OCOfLs) | Sequoia Capital | 29:49 | Where the term comes from, and why verifiability matters | [17/01](17-agentic-engineering/01-what-is-agentic-engineering.md) |
| ⭐ [LLM Agents: History & Overview, Shunyu Yao (Berkeley CS294-196)](https://www.youtube.com/watch?v=RM6ZArd2nVc) | Berkeley RDI | 1:08:43 | The ReAct author on how language agents emerged | [17/01](17-agentic-engineering/01-what-is-agentic-engineering.md) |
| [Agentic AI MOOC: LLM Agents Overview, Yann Dubois (Fall 2025)](https://www.youtube.com/watch?v=r1qZpYAmqmg) | Berkeley RDI | 1:58:21 | A full overview lecture | [17/01](17-agentic-engineering/01-what-is-agentic-engineering.md) |
| [Context Engineering Our Way to Long-Horizon Agents: Harrison Chase](https://www.youtube.com/watch?v=vtugjs2chdA) | Sequoia Capital | 39:47 | What changes when agents run for hours | [17/05](17-agentic-engineering/05-context-memory-and-state.md) |
| [How to Build Agents That Improve Over Time: Model, Harness, Context](https://www.youtube.com/watch?v=xy_7SzwsIjM) | LangChain | 20:20 | Where agent improvements come from | [17/05](17-agentic-engineering/05-context-memory-and-state.md) |
| [Ambient Agents and the New Agent Inbox ft. Harrison Chase](https://www.youtube.com/watch?v=egSh4TxS5go) | Sequoia Capital | 8:04 | Event-driven agents with human review | [17/04](17-agentic-engineering/04-architectures-planning-and-multi-agent.md) |
| ⭐ [Why Every AI Agent Needs Durable Execution](https://www.youtube.com/watch?v=w4spcXq5uCw) | Lightspeed Venture Partners | 45:52 | Temporal's CEO on durable execution for agents | [17/06](17-agentic-engineering/06-reliability-and-durable-execution.md) |
| [Closing the gap: AI agent hype and production reality](https://www.youtube.com/watch?v=9ntjBh8biBM) | Qodo | 49:49 | Dex Horthy on what broke in production and what fixed it | [17/06](17-agentic-engineering/06-reliability-and-durable-execution.md) |
| [Evals for High-Stakes AI Agents](https://www.youtube.com/watch?v=obfPzbapMIM) | AI Engineer | 53:32 | Tracing, failure modes, evaluators and CI gates | [17/07](17-agentic-engineering/07-evaluating-agents.md) |
| [AI Evals w/ John Yang: Evaluating and training software engineering agents](https://www.youtube.com/watch?v=yHR69jccaMQ) | alphaXiv | 56:42 | From a SWE-bench and SWE-agent author | [17/07](17-agentic-engineering/07-evaluating-agents.md), [17/10](17-agentic-engineering/10-training-agentic-models.md) |
| [Inside Claude Code With Its Creator Boris Cherny](https://www.youtube.com/watch?v=PQU9o_5rHC4) | Y Combinator | 50:10 | Origins, CLAUDE.md, sub-agents, how the team works | [17/09](17-agentic-engineering/09-agentic-coding.md) |
| [Boris Cherny: We Cut 80% of Claude Code's Prompt](https://www.youtube.com/watch?v=qyPCVqFUyDo) | Y Combinator | 35:51 | What changes as models improve | [17/09](17-agentic-engineering/09-agentic-coding.md) |
| [How to Ship Complex Features 10x Faster with AI Agents](https://www.youtube.com/watch?v=c630qv03i8g) | AI Tinkerers | 1:02:16 | Dex Horthy's research–plan–implement workflow | [17/09](17-agentic-engineering/09-agentic-coding.md) |
| [Everything We Got Wrong About Research-Plan-Implement](https://www.youtube.com/watch?v=YwZR6tc7qYg) | AAIF Live | 26:46 | Lessons from a year of using it | [17/09](17-agentic-engineering/09-agentic-coding.md) |
| [An AI state of the union (Lenny's Podcast)](https://www.youtube.com/watch?v=wc8FBhQtdsA) | Lenny's Podcast | 1:39:51 | Simon Willison on coding agents and the lethal trifecta | [17/08](17-agentic-engineering/08-securing-agents.md), [17/09](17-agentic-engineering/09-agentic-coding.md) |
| ⭐ [Training Agentic Reasoners: Will Brown, Prime Intellect](https://www.youtube.com/watch?v=PbHm2qKnu10) | AI Engineer | 19:16 | RL for multi-turn tool use; continue with [RL Environments at Scale](https://www.youtube.com/watch?v=_IzZWeuTx7I) (18:30) | [17/10](17-agentic-engineering/10-training-agentic-models.md) |
| [Open Questions in Agentic RL: Will Brown](https://www.youtube.com/watch?v=Xkwok_XXQgw) | Latent Space | 17:12 | What's still unsolved | [17/10](17-agentic-engineering/10-training-agentic-models.md) |

### 18 · LangChain and LangGraph

Agent fundamentals are in [10 · Agents](#10--agents) and [17 · Agentic engineering](#17--agentic-engineering); these cover the LangChain stack itself and how companies use it. The free courses are on [LangChain Academy](https://academy.langchain.com).

| Video | Channel | Length | What you get | Read with |
|-------|---------|--------|--------------|-----------|
| ⭐ [LangGraph: Intro](https://www.youtube.com/watch?v=5h-JBkySK34) | LangChain | 2:59 | Why LangGraph exists, in three minutes | [18/04](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| [LangChain Academy New Course: Introduction to LangGraph](https://www.youtube.com/watch?v=29XE10U6ooc) | LangChain | 2:37 | Trailer for the free official course | [18/11](18-langchain-and-langgraph/11-study-guide.md) |
| [Build AI Agents in LangChain with create_agent](https://www.youtube.com/watch?v=qVJV0YpcCIo) | sayanteka chakraborty | 9:10 | `create_agent` with tools and caching, step by step | [18/03](18-langchain-and-langgraph/03-agents-and-middleware.md) |
| [LangChain 1.0 Unpacked: Build AI Agents with the New Middleware and Human-in-the-Loop Controls](https://www.youtube.com/watch?v=fJ9o0EPXdHk) | GrabDuck! | 16:59 | Middleware and approvals in LangChain 1.x | [18/03](18-langchain-and-langgraph/03-agents-and-middleware.md) |
| [LangChain 1.0 Unpacked: Summarization Middleware for AI Agents](https://www.youtube.com/watch?v=QFi5TS54ZQ0) | GrabDuck! | 14:00 | Keeping long conversations inside the context window | [18/03](18-langchain-and-langgraph/03-agents-and-middleware.md) |
| [Rewriting Deep Agents on top of LangChain 1.0](https://www.youtube.com/watch?v=AZ6257Ya_70) | LangChain | 11:49 | A harness rebuilt as middleware | [18/03](18-langchain-and-langgraph/03-agents-and-middleware.md) |
| [LangGraph For Beginners: Agents Finally Explained](https://www.youtube.com/watch?v=Bops_dWhhVE) | Thetips4you | 13:11 | A quick community introduction | [18/04](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| [LangGraph Complete Course For Beginners (From ZERO To HERO)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) | Ansh Lamba | 6:12:21 | A long hands-on community course | [18/04](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| [Agentic AI Full Course with LangGraph (Zero to Hero), Part 1](https://www.youtube.com/watch?v=4RtKGasvNC0) | DSwithBappy | 11:35:50 | A very long community course from zero | [18/04](18-langchain-and-langgraph/04-langgraph-fundamentals.md) |
| ⭐ [Implementing deepagents: a technical walkthrough](https://www.youtube.com/watch?v=TTMYJAw5tiA) | LangChain | 23:40 | How the Deep Agents harness works | [18/06](18-langchain-and-langgraph/06-patterns-and-architectures.md) |
| [Dynamic Subagents: How to Run Parallel Agents Reliably in Deep Agents](https://www.youtube.com/watch?v=5AkdMangfNk) | LangChain | 25:54 | Parallel subagents with isolated context | [18/06](18-langchain-and-langgraph/06-patterns-and-architectures.md) |
| [Agent Trajectory, LangSmith Evaluation Part 26](https://www.youtube.com/watch?v=pvlT056DAHs) | LangChain | 8:14 | Evaluating the path an agent took | [18/07](18-langchain-and-langgraph/07-langsmith-observability-and-evals.md) |
| [Create a Dataset from Production Traces in LangSmith](https://www.youtube.com/watch?v=qDWBGyqUqdI) | LangChain | 9:08 | Turning real traffic into test cases | [18/07](18-langchain-and-langgraph/07-langsmith-observability-and-evals.md) |
| [Get Started with LangSmith Multi-turn Evaluations](https://www.youtube.com/watch?v=sC0KhJHJTP0) | LangChain | 5:01 | Scoring whole conversations | [18/07](18-langchain-and-langgraph/07-langsmith-observability-and-evals.md) |
| [Building Deep Agents and Deploying in Production](https://www.youtube.com/watch?v=IZabCqyBJLg) | LangChain | 15:39 | From prototype to deployed agent | [18/08](18-langchain-and-langgraph/08-deployment-and-production.md) |
| ⭐ [The Agent Development Lifecycle: Build, Test, Deploy, Monitor (Interrupt 26)](https://www.youtube.com/watch?v=jWy39wavbjY) | LangChain | 44:58 | The whole lifecycle and the 2026 product stack | [18/08](18-langchain-and-langgraph/08-deployment-and-production.md), [18/10](18-langchain-and-langgraph/10-how-world-class-engineers-use-it.md) |
| ⭐ [How Uber Built AI Agents That Save 21,000 Developer Hours with LangGraph](https://www.youtube.com/watch?v=Bugs0dVcNI8) | LangChain | 16:39 | Validator, AutoCover and an internal framework | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How JP Morgan Built An AI Agent for Investment Research with LangGraph](https://www.youtube.com/watch?v=yMalr0jiOAc) | LangChain | 14:11 | Supervisor, reflection and human-in-the-loop in banking | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How LinkedIn Built Their First AI Agent for Hiring with LangGraph](https://www.youtube.com/watch?v=NmblVxyBhi8) | LangChain | 15:24 | Supervisor, skill registry, a framework for 20+ teams | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How BlackRock Built Production AI Agents for Asset Management with LangGraph](https://www.youtube.com/watch?v=oyqeCHFM5U4) | LangChain | 15:05 | A plugin registry and daily evals for 50+ teams | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How Cisco Powers AI Automation with LangGraph, LangSmith, and LangChain](https://www.youtube.com/watch?v=gPhyPRtIMn0) | LangChain | 21:19 | Supervisors combined with ML models | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How 11x Rebuilt Their Alice Agent: From ReAct to Multi-Agent with LangGraph](https://www.youtube.com/watch?v=fegwPmaAPQk) | LangChain | 20:28 | Three architectures tried in one product | [18/06](18-langchain-and-langgraph/06-patterns-and-architectures.md), [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How Unify Built AI Research Agents at Scale with LangGraph and LangSmith](https://www.youtube.com/watch?v=pKk-LfhujwI) | LangChain | 15:06 | Evals, model choice and cost at scale | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [How We Built It: Replit Agent, Fireside Chat with Harrison Chase & Michele Catasta](https://www.youtube.com/watch?v=ViykMqljjxU) | LangChain | 36:51 | Human-in-the-loop coding agents | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [LangChain Interrupt Agent Conference Recap 2025](https://www.youtube.com/watch?v=YBlFn8R5T9o) | Lawrence Wu | 55:13 | A community summary of the 2025 talks | [18/09](18-langchain-and-langgraph/09-industry-case-studies.md) |
| [Andrew Ng: State of AI Agents](https://www.youtube.com/watch?v=4pYzYmSdSH4) | LangChain | 26:58 | Why simple workflows come first | [18/10](18-langchain-and-langgraph/10-how-world-class-engineers-use-it.md) |
| [Why Own Your Intelligence? Harrison Chase Keynote (Interrupt London)](https://www.youtube.com/watch?v=XOUSuxY074U) | LangChain | 34:33 | Model, harness and context as a team's advantage | [18/10](18-langchain-and-langgraph/10-how-world-class-engineers-use-it.md) |

## Full courses

For when one video isn't enough.

| Course | Channel | Videos | Best for |
|--------|---------|--------|----------|
| [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) | Andrej Karpathy | 10 | Building everything from backprop to GPT-2 in code (modules 01, 02, 05, 16) |
| [Stanford CS336: Language Modeling from Scratch (2025)](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) | Stanford Online | 17 | The full LLM stack: systems, scaling, data, alignment (modules 02, 03, 05, 07, 13) |
| [Stanford CS25: Transformers United](https://www.youtube.com/playlist?list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM) | Stanford Online | 50 | Guest lectures from frontier researchers (modules 02–06) |
| [Stanford CS224N: NLP with Deep Learning (Winter 2021)](https://www.youtube.com/playlist?list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ) | Stanford Online | 23 | Christopher Manning's NLP course: word vectors to transformers (modules 01, 02) |
| [Stanford CS229: Machine Learning (Autumn 2018)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) | Stanford Online | 21 | Classical ML theory (module 01) |
| [CS231n: CNNs for Visual Recognition (Spring 2017)](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3EO8sYv) | Stanford University School of Engineering | 16 | CNNs, backprop and training (modules 01, 16) |
| [Stanford CS224W: Machine Learning with Graphs](https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn) | Stanford Online | 60 | GNNs and knowledge graphs (modules 01, 09) |
| [MIT 6.S191: Introduction to Deep Learning](https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI) | Alexander Amini | many (every year's lectures) | A fast, current survey of deep learning (modules 01, 16) |
| [DeepMind x UCL: Introduction to Reinforcement Learning 2015](https://www.youtube.com/playlist?list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ) | Google DeepMind | 10 | David Silver's RL course (module 01) |
| [CS 285: Deep RL, 2023](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps) | RAIL | 99 | Sergey Levine's graduate deep RL (modules 01, 05) |
| [Foundations of Deep RL](https://www.youtube.com/playlist?list=PLwRJQ4m4UJjNymuBM9RdmB3Z9N5-0IlY0) | Pieter Abbeel | 6 | Deep RL in six lectures (module 01) |
| [MIT 18.06 Linear Algebra, Spring 2005](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8) | MIT OpenCourseWare | 36 | Gilbert Strang's linear algebra (module 00) |
| [MIT 18.S096: Matrix Calculus for Machine Learning and Beyond](https://www.youtube.com/playlist?list=PLUl4u3cNGP62EaLLH92E_VCN4izBKK6OE) | MIT OpenCourseWare | 17 | Alan Edelman and Steven G. Johnson on derivatives of matrices (module 00) |
| [Essence of linear algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) · [Essence of calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) | 3Blue1Brown | 16 · 12 | Visual intuition for module 00 |
| [Statistics Fundamentals](https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9) | StatQuest with Josh Starmer | 62 | Probability and statistics from zero (module 00) |
| [RAG From Scratch](https://www.youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x) | LangChain | 15 | Retrieval techniques one at a time (modules 09, 18) |
| [LangSmith Evaluations](https://www.youtube.com/playlist?list=PLfaIDFEXuae0um8Fj0V4dHG37fGFU8Q5S) | LangChain | 33 | Datasets, evaluators, LLM judges and agent evals (modules 13, 18) |
| [LLM Bootcamp - Spring 2023](https://www.youtube.com/playlist?list=PL1T8fO7ArWleyIqOy37OVXsP4hFXymdOZ) | The Full Stack | 11 | Shipping LLM applications (module 14) |
| [LLM Agents MOOC (Fall 2024)](https://www.youtube.com/playlist?list=PLS01nW3RtgopsNLeM936V4TNSsvvVglLc) · [Advanced LLM Agents MOOC (Spring 2025)](https://www.youtube.com/playlist?list=PLS01nW3RtgorL3AW8REU9nGkzhvtn6Egn) | Berkeley RDI | 14 · 12 | Guest lectures from agent researchers and builders (modules 10, 17) |
| [AI Ascent 2026](https://www.youtube.com/playlist?list=PLOhHNjZItNnOkkZThzULo1Ygg7JR6T3MG) | Sequoia Capital | 14 | Industry talks on agents and agentic engineering (module 17) |

## Channels worth following

| Channel | Why |
|---------|-----|
| [3Blue1Brown](https://www.youtube.com/@3blue1brown) | The best visual explanations of the math and of neural networks |
| [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy) | Build-it-yourself lectures from backprop to GPT-2, plus clear big-picture talks |
| [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) | Statistics and ML one small, careful step at a time |
| [Umar Jamil](https://www.youtube.com/@umarjamilai) | Long paper-to-code videos: transformers, LLaMA, RLHF, DPO, Flash Attention |
| [Yannic Kilcher](https://www.youtube.com/@YannicKilcher) | Paper walkthroughs |
| [Welch Labs](https://www.youtube.com/@WelchLabs) | Beautifully animated deep dives |
| [Efficient NLP](https://www.youtube.com/@EfficientNLP) | Short, precise explainers on inference tricks |
| [Arxiv Insights](https://www.youtube.com/@ArxivInsights) | Approachable explainers on VAEs and RL |
| [Maarten Grootendorst](https://www.youtube.com/@MaartenGrootendorst) | Visual guides to LLM internals |
| [Neel Nanda](https://www.youtube.com/@neelnanda2469) | Mechanistic interpretability |
| [Stanford Online](https://www.youtube.com/@stanfordonline) | Full lectures: CS229, CS224N, CS224W, CS25, CS336 |
| [AI Engineer](https://www.youtube.com/@aiDotEngineer) | Practitioner talks on agents, RAG, evals and MCP |
| [LangChain](https://www.youtube.com/@LangChain) | Framework tutorials, Interrupt conference talks and production case studies |
| [Anthropic](https://www.youtube.com/@anthropic-ai) | Prompting, agents, interpretability and alignment research |
| [Berkeley RDI](https://www.youtube.com/channel/UCB67PxhB5LAWEbI4etQS7aw) | Full university courses on LLM agents |
