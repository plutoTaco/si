# The Reading List

An annotated list of the papers and posts that define modern AI engineering, grouped by topic and ordered by priority.

- ⭐ **Tier 1: must read.** Read the whole paper. You should be able to explain it to someone else.
- **Tier 2: important.** Read the abstract, intro, key figures and conclusion; go deeper when you need it.
- Links point to arXiv (or the official page). Each topic folder in this repo cites these in context.

> How to read a paper efficiently: (1) title, abstract, figures, conclusion; (2) intro and method; (3) experiments, asking "what would make this result wrong?"; (4) reimplement the core idea in a notebook. Keep notes in your own words.

---

## 1. Foundations of deep learning

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Rumelhart, Hinton & Williams, [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (1986) | Backpropagation |
| ⭐ | LeCun, Bengio & Hinton, [Deep learning](https://www.nature.com/articles/nature14539) (Nature, 2015) | The field's own overview |
| | Glorot & Bengio, [Understanding the difficulty of training deep feedforward networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010); He et al., [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) (2015) | Xavier and He initialization; PReLU |
| | Glorot, Bordes & Bengio, [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html) (2011) | Why ReLU made deep networks trainable |
| ⭐ | Hendrycks & Gimpel, [GELUs](https://arxiv.org/abs/1606.08415) (2016); Ramachandran et al., [Searching for Activation Functions (Swish)](https://arxiv.org/abs/1710.05941) (2017) | The smooth activations of transformers and modern CNNs |
| | Klambauer et al., [Self-Normalizing Neural Networks (SELU)](https://arxiv.org/abs/1706.02515) (2017) | An activation designed to keep unit variance |
| | Dauphin et al., [Gated Convolutional Networks (GLU)](https://arxiv.org/abs/1612.08083) (2016) | The gated linear unit |
| | So et al., [Primer](https://arxiv.org/abs/2109.08668) (2021); Mirzadeh et al., [ReLU Strikes Back](https://arxiv.org/abs/2310.04564) (2023) | Squared ReLU; activation sparsity for fast inference |
| | Fishman et al., [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517) (2024); Huang & Schlag, [xIELU](https://arxiv.org/abs/2411.13010) (2024) | SwiGLU's outlier problem (Smooth-SwiGLU); a trainable successor |
| | Saxe et al., [Exact solutions to the dynamics of deep linear networks](https://arxiv.org/abs/1312.6120) (2013); Pennington et al., [Dynamical isometry](https://arxiv.org/abs/1711.04735) (2017) | Orthogonal initialization; keeping Jacobian singular values near 1 |
| | Pascanu et al., [On the difficulty of training RNNs](https://arxiv.org/abs/1211.5063) (2012) | Vanishing and exploding gradients as an eigenvalue problem |
| | Cohen et al., [Edge of Stability](https://arxiv.org/abs/2103.00065) (2021); Ghorbani et al., [Hessian Eigenvalue Density](https://arxiv.org/abs/1901.10159) (2019) | Hessian eigenvalues during training; why $\eta < 2/\lambda_{\max}$ |
| | Dong et al., [Pure Attention Loses Rank Doubly Exponentially](https://arxiv.org/abs/2103.03404) (2021) | Why attention needs residual connections |
| | Miyato et al., [Spectral Normalization](https://arxiv.org/abs/1802.05957) (2018); von Luxburg, [A Tutorial on Spectral Clustering](https://arxiv.org/abs/0711.0189) (2007) | Controlling $\sigma_{\max}$; graph Laplacian eigenvectors |
| | Bergstra & Bengio, [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html) (2012) | Why random search beats grid search |
| | Sundararajan et al., [Integrated Gradients](https://arxiv.org/abs/1703.01365) (2017); Lundberg & Lee, [SHAP](https://arxiv.org/abs/1705.07874) (2017) | Explaining a network's predictions |
| ⭐ | Kingma & Ba, [Adam](https://arxiv.org/abs/1412.6980) (2014); Loshchilov & Hutter, [AdamW](https://arxiv.org/abs/1711.05101) (2017) | The optimizer behind every LLM |
| ⭐ | He et al., [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) (2015) | Residual connections make depth trainable |
| ⭐ | Krizhevsky et al., [ImageNet Classification with Deep CNNs (AlexNet)](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (2012) | The start of the deep learning era |
| ⭐ | Kingma & Welling, [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) (2013) | ELBO and the reparameterization trick |
| ⭐ | Goodfellow et al., [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014) | Adversarial training |
| | LeCun et al., [Gradient-Based Learning Applied to Document Recognition (LeNet)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) (1998) | The original practical CNN |
| | Simonyan & Zisserman, [VGG](https://arxiv.org/abs/1409.1556) (2014); Ronneberger et al., [U-Net](https://arxiv.org/abs/1505.04597) (2015) | Deep 3×3 stacks; encoder–decoder with skips |
| | Liu et al., [A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) (2022) | Modernized CNNs vs ViTs |
| | van den Oord et al., [VQ-VAE](https://arxiv.org/abs/1711.00937) (2017) | Discrete latents; image and audio tokenizers |
| | Arjovsky et al., [Wasserstein GAN](https://arxiv.org/abs/1701.07875) (2017); Karras et al., [StyleGAN](https://arxiv.org/abs/1812.04948) (2018) | Stabler GAN training; photorealism |
| ⭐ | Kipf & Welling, [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (2016) | The standard GNN baseline |
| | Gilmer et al., [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212) (2017) | The message-passing framework |
| | Hamilton et al., [GraphSAGE](https://arxiv.org/abs/1706.02216) (2017); Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (2017) | Inductive, scalable GNNs; attention over neighbors |
| | Xu et al., [How Powerful are Graph Neural Networks? (GIN)](https://arxiv.org/abs/1810.00826) (2018) | Expressivity and the Weisfeiler–Lehman limit |
| | Bronstein et al., [Geometric Deep Learning](https://arxiv.org/abs/2104.13478) (2021) | CNNs, GNNs and transformers as one family |
| ⭐ | Mnih et al., [Human-level control through deep RL (DQN)](https://www.nature.com/articles/nature14236) (Nature, 2015) | Deep Q-learning from pixels |
| ⭐ | Schulman et al., [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) (2017) | The default policy-gradient algorithm, and RLHF's |
| | Watkins & Dayan, [Q-learning](https://link.springer.com/article/10.1007/BF00992698) (1992); Williams, [REINFORCE](https://link.springer.com/article/10.1007/BF00992696) (1992) | The two foundational model-free algorithms |
| | Sutton et al., [Policy Gradient Methods with Function Approximation](https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) (2000) | The policy gradient theorem |
| | Schulman et al., [GAE](https://arxiv.org/abs/1506.02438) (2015); Haarnoja et al., [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) (2018) | Advantage estimation; maximum-entropy RL |
| | Silver et al., [AlphaGo Zero](https://www.nature.com/articles/nature24270) (2017); Schrittwieser et al., [MuZero](https://arxiv.org/abs/1911.08265) (2019) | Self-play, search and learned models |
| | Ba et al., [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016); Zhang & Sennrich, [RMSNorm](https://arxiv.org/abs/1910.07467) (2019) | Normalization in transformers |
| | Srivastava et al., [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) (2014) | Regularization |
| | Hochreiter & Schmidhuber, [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) (1997) | Gated recurrence; ancestor of modern linear RNNs |
| | Mikolov et al., [word2vec](https://arxiv.org/abs/1301.3781) (2013) | Learned word embeddings |
| | Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) (2019) | The philosophy behind scaling |
| ⭐ | Paszke et al., [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) (2019) | The design of PyTorch |
| | Abadi et al., [TensorFlow: A System for Large-Scale Machine Learning](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi) (OSDI 2016) | The design of TensorFlow |
| | Ansel et al., [PyTorch 2: TorchDynamo and TorchInductor](https://dl.acm.org/doi/10.1145/3620665.3640366) (ASPLOS 2024) | How `torch.compile` works |
| | Frostig, Johnson & Leary, [Compiling Machine Learning Programs via High-Level Tracing (JAX)](https://mlsys.org/Conferences/doc/2018/146.pdf) (SysML 2018) | The idea behind JAX |

## 2. Attention and transformers

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Bahdanau et al., [Neural MT by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014) | The invention of attention |
| ⭐ | Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | The transformer |
| ⭐ | Radford et al., [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019) | Decoder-only LMs as multitask learners |
| ⭐ | Su et al., [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) (2021) | The standard positional encoding |
| ⭐ | Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021) | The residual-stream mental model |
| | Devlin et al., [BERT](https://arxiv.org/abs/1810.04805) (2018) | Encoder-only pretraining |
| | Raffel et al., [T5](https://arxiv.org/abs/1910.10683) (2019) | Text-to-text, systematic ablations |
| | Shazeer, [GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) (2020) | The modern FFN |
| | Xiong et al., [Pre-LN Transformer](https://arxiv.org/abs/2002.04745) (2020) | Why pre-norm trains stably |
| | Shazeer, [MQA](https://arxiv.org/abs/1911.02150) (2019); Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) (2023) | KV-cache-efficient attention |
| | Press et al., [ALiBi](https://arxiv.org/abs/2108.12409) (2021); Peng et al., [YaRN](https://arxiv.org/abs/2309.00071) (2023) | Length extrapolation and context extension |
| | Sennrich et al., [BPE for NMT](https://arxiv.org/abs/1508.07909) (2015) | Subword tokenization |

## 3. Architecture frontiers: MoE, linear attention, hybrids

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | DeepSeek-AI, [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) | MLA, fine-grained MoE, aux-loss-free balancing, FP8, MTP at scale |
| ⭐ | Gu & Dao, [Mamba](https://arxiv.org/abs/2312.00752) (2023) | Selective state-space models |
| | Shazeer et al., [Outrageously Large Neural Networks (MoE)](https://arxiv.org/abs/1701.06538) (2017); Fedus et al., [Switch Transformer](https://arxiv.org/abs/2101.03961) (2021) | Sparse experts |
| | Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024); Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024) | Open MoE recipes |
| | DeepSeek-AI, [DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434) (2024) | Multi-head latent attention |
| | Katharopoulos et al., [Transformers are RNNs (linear attention)](https://arxiv.org/abs/2006.16236) (2020) | Linear attention as recurrence |
| | Dao & Gu, [Mamba-2 / State Space Duality](https://arxiv.org/abs/2405.21060) (2024) | SSMs ≈ linear attention |
| | Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024) | The linear layer in Qwen3-Next-style hybrids |
| | Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025) | Hybrid linear attention at scale |
| | Yuan et al., [Native Sparse Attention](https://arxiv.org/abs/2502.11089) (2025) | Trainable sparse attention |
| | Lieber et al., [Jamba](https://arxiv.org/abs/2403.19887) (2024) | Early SSM–attention–MoE hybrid |

## 4. LLMs, scaling and emergence

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Brown et al., [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020) | In-context learning from scale |
| ⭐ | Kaplan et al., [Scaling Laws for Neural LMs](https://arxiv.org/abs/2001.08361) (2020) | Power laws in N, D, C |
| ⭐ | Hoffmann et al., [Chinchilla](https://arxiv.org/abs/2203.15556) (2022) | Compute-optimal ≈ 20 tokens/param |
| ⭐ | Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024) | The most detailed open account of a frontier-class pipeline |
| | Olsson et al., [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (2022) | A mechanism for ICL |
| | Wei et al., [Emergent Abilities](https://arxiv.org/abs/2206.07682) (2022); Schaeffer et al., [Mirage?](https://arxiv.org/abs/2304.15004) (2023) | The emergence debate |
| | Sardana et al., [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) (2023) | Why models are over-trained for inference |
| | Muennighoff et al., [Scaling Data-Constrained LMs](https://arxiv.org/abs/2305.16264) (2023) | The data wall |
| | Delétang et al., [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (2023) | Prediction = compression |
| | Holtzman et al., [Neural Text Degeneration (nucleus sampling)](https://arxiv.org/abs/1904.09751) (2019) | Decoding |
| | Kalai et al., [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664) (2025) | Hallucination from training and eval incentives |

## 5. Foundation models and multimodality

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Bommasani et al., [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258) (2021) | Defines the paradigm |
| ⭐ | Dosovitskiy et al., [ViT](https://arxiv.org/abs/2010.11929) (2020) | Images as tokens |
| ⭐ | Radford et al., [CLIP](https://arxiv.org/abs/2103.00020) (2021) | Contrastive image–text alignment |
| | Liu et al., [LLaVA](https://arxiv.org/abs/2304.08485) (2023); Alayrac et al., [Flamingo](https://arxiv.org/abs/2204.14198) (2022) | Vision-language models |
| | Ho et al., [DDPM](https://arxiv.org/abs/2006.11239) (2020); Rombach et al., [Latent Diffusion](https://arxiv.org/abs/2112.10752) (2021) | Diffusion image generation |
| | Peebles & Xie, [DiT](https://arxiv.org/abs/2212.09748) (2022); Lipman et al., [Flow Matching](https://arxiv.org/abs/2210.02747) (2022) | Modern image/video generators |
| | Radford et al., [Whisper](https://arxiv.org/abs/2212.04356) (2022) | Speech recognition at scale |
| | Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019); Kusupati et al., [Matryoshka](https://arxiv.org/abs/2205.13147) (2022) | Embedding models |
| ⭐ | Kapoor et al., [On the Societal Impact of Open Foundation Models](https://arxiv.org/abs/2403.07918) (2024) | The marginal-risk framework for open weights |
| | Open Source Initiative, [Open Source AI Definition 1.0](https://opensource.org/ai/open-source-ai-definition) (2024) | What "open source" means for AI |
| | Solaiman, [The Gradient of Generative AI Release](https://arxiv.org/abs/2302.04844) (2023); White et al., [Model Openness Framework](https://arxiv.org/abs/2403.13784) (2024) | Openness as a spectrum |
| | Bommasani et al., [Foundation Model Transparency Index](https://arxiv.org/abs/2310.12941) (2023) | How much developers disclose |
| | Wallace et al., [Estimating Worst-Case Frontier Risks of Open-Weight LLMs](https://arxiv.org/abs/2508.03153) (2025) | Pre-release risk evaluation for open weights |

## 6. Training: data, systems, fine-tuning

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Penedo et al., [FineWeb](https://arxiv.org/abs/2406.17557) (2024) | Web data curation at scale |
| ⭐ | Rajbhandari et al., [ZeRO](https://arxiv.org/abs/1910.02054) (2019) | Sharded data parallelism (FSDP) |
| ⭐ | Hu et al., [LoRA](https://arxiv.org/abs/2106.09685) (2021); Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314) (2023) | Parameter-efficient fine-tuning |
| | Li et al., [DCLM](https://arxiv.org/abs/2406.11794) (2024); Lee et al., [Deduplication](https://arxiv.org/abs/2107.06499) (2021) | Data quality |
| | Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019); Narayanan et al., [3D parallelism](https://arxiv.org/abs/2104.04473) (2021) | Tensor and pipeline parallelism |
| | Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017) | BF16/FP16 training |
| | Liu et al., [Ring Attention](https://arxiv.org/abs/2310.01889) (2023) | Million-token training |
| | Yang et al., [µP / Tensor Programs V](https://arxiv.org/abs/2203.03466) (2022); Liu et al., [Muon is Scalable](https://arxiv.org/abs/2502.16982) (2025) | Hyperparameter transfer; new optimizers |
| | Zhou et al., [LIMA](https://arxiv.org/abs/2305.11206) (2023) | Quality over quantity in SFT |
| ⭐ | Hinton et al., [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015) | Knowledge distillation and dark knowledge |
| | Agarwal et al., [On-Policy Distillation (GKD)](https://arxiv.org/abs/2306.13649) (2023); Gu et al., [MiniLLM](https://arxiv.org/abs/2306.08543) (2023) | On-policy and reverse-KL distillation for LLMs |
| | Kim & Rush, [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947) (2016); Hsieh et al., [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301) (2023) | Distilling from teacher outputs and rationales |
| | Sanh et al., [DistilBERT](https://arxiv.org/abs/1910.01108) (2019); Gemma Team, [Gemma 2](https://arxiv.org/abs/2408.00118) (2024); Muralidharan et al., [Minitron](https://arxiv.org/abs/2407.14679) (2024) | Distillation for building small models |
| | Gudibande et al., [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) (2023) | Imitation copies style faster than capability |
| | Yu et al., [Distilling System 2 into System 1](https://arxiv.org/abs/2407.06023) (2024) | Making slow reasoning fast |
| | Shumailov et al., [Model Collapse](https://www.nature.com/articles/s41586-024-07566-y) (2024) | Risks of synthetic data |

## 7. Alignment and post-training

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (2022) | The RLHF recipe behind ChatGPT |
| ⭐ | Rafailov et al., [DPO](https://arxiv.org/abs/2305.18290) (2023) | Preference optimization without RL |
| ⭐ | Bai et al., [Constitutional AI](https://arxiv.org/abs/2212.08073) (2022) | RLAIF and principle-based training |
| | Christiano et al., [Deep RL from Human Preferences](https://arxiv.org/abs/1706.03741) (2017) | Origin of RLHF |
| | Schulman et al., [PPO](https://arxiv.org/abs/1707.06347) (2017) | The RL algorithm in classic RLHF |
| | Bai et al., [Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862) (2022) | HH training at scale |
| | Gao et al., [Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022) | Goodhart's law, measured |
| | Lambert et al., [Tülu 3](https://arxiv.org/abs/2411.15124) (2024) | Fully open post-training; RLVR |
| | Guan et al., [Deliberative Alignment](https://arxiv.org/abs/2412.16339) (2024) | Reasoning over safety specs |
| | Casper et al., [Open Problems of RLHF](https://arxiv.org/abs/2307.15217) (2023) | Limitations |

## 8. Reasoning and test-time compute (System 1 → System 2)

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Wei et al., [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) (2022) | Reasoning by generating steps |
| ⭐ | Wang et al., [Self-Consistency](https://arxiv.org/abs/2203.11171) (2022) | Parallel test-time compute |
| ⭐ | Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023) | Process supervision |
| ⭐ | Snell et al., [Scaling Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) (2024) | Inference compute vs parameters |
| ⭐ | DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) | Open reasoning-model recipe via RL |
| ⭐ | Shao et al., [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) (2024) | The RL algorithm behind open reasoning models |
| ⭐ | Li et al., [From System 1 to System 2: A Survey of Reasoning LLMs](https://arxiv.org/abs/2502.17419) (2025) | The landscape, framed as fast vs slow thinking |
| | OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024) | o1 and RL scaling |
| | Kojima et al., [Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) (2022) | "Let's think step by step" |
| | Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023) | Search over thoughts |
| | Zelikman et al., [STaR](https://arxiv.org/abs/2203.14465) (2022) | Bootstrapping reasoning |
| | Brown et al., [Large Language Monkeys](https://arxiv.org/abs/2407.21787) (2024) | Repeated sampling scales coverage |
| | Muennighoff et al., [s1](https://arxiv.org/abs/2501.19393) (2025) | Budget forcing |
| | Yu et al., [DAPO](https://arxiv.org/abs/2503.14476) (2025); Liu et al., [Dr. GRPO](https://arxiv.org/abs/2503.20783) (2025) | Fixes to GRPO |
| | Yue et al., [Does RL Really Incentivize Reasoning Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025) | The capability-vs-elicitation debate |
| | Merrill & Sabharwal, [Expressive Power of Transformers with CoT](https://arxiv.org/abs/2310.07923) (2023) | Why CoT adds computational power |
| | Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (2025) | CoT faithfulness |
| | Korbak et al., [CoT Monitorability](https://arxiv.org/abs/2507.11473) (2025) | CoT as a safety opportunity |
| | Bjorck et al. (NVIDIA), [GR00T N1](https://arxiv.org/abs/2503.14734) (2025) | Dual-system (System 1 / System 2) robot foundation model |

## 9. Inference and serving

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) | IO-aware exact attention |
| ⭐ | Kwon et al., [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) (2023) | KV-cache memory management |
| ⭐ | Leviathan et al., [Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022) | Lossless faster decoding |
| | Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (2022) | Inference systems analysis |
| | Yu et al., [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022) | Continuous batching |
| | Zheng et al., [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) (2023) | Prefix caching |
| | Zhong et al., [DistServe](https://arxiv.org/abs/2401.09670) (2024) | Prefill/decode disaggregation |
| | Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022); Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023) | Weight quantization |
| | Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022); Xiao et al., [SmoothQuant](https://arxiv.org/abs/2211.10438) (2022) | Outliers and activation quantization |
| | Li et al., [EAGLE](https://arxiv.org/abs/2401.15077) (2024) | Feature-level speculative drafting |

## 10. RAG and retrieval

| | Paper | Why it matters |
|---|-------|----------------|
| ⭐ | Lewis et al., [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) (2020) | Defines RAG |
| ⭐ | Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (2020) | Dense retrieval |
| ⭐ | Anthropic, [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024) | Practical chunk contextualization |
| ⭐ | Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023) | How models use long contexts |
| | Malkov & Yashunin, [HNSW](https://arxiv.org/abs/1603.09320) (2016) | The ANN index behind most vector DBs |
| | Khattab & Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) (2020) | Late interaction retrieval |
| | Gao et al., [RAG Survey](https://arxiv.org/abs/2312.10997) (2023) | Taxonomy of RAG techniques |
| | Asai et al., [Self-RAG](https://arxiv.org/abs/2310.11511) (2023); Yan et al., [CRAG](https://arxiv.org/abs/2401.15884) (2024) | Self-correcting retrieval |
| | Edge et al., [GraphRAG](https://arxiv.org/abs/2404.16130) (2024) | Global questions over corpora |
| | Gao et al., [HyDE](https://arxiv.org/abs/2212.10496) (2022) | Hypothetical-document query expansion |
| ⭐ | Hogan et al., [Knowledge Graphs](https://arxiv.org/abs/2003.02320) (2021) | The comprehensive KG survey |
| | Pan et al., [Unifying LLMs and Knowledge Graphs: A Roadmap](https://arxiv.org/abs/2306.08302) (2023) | How LLMs and KGs combine |
| | Bordes et al., [TransE](https://papers.nips.cc/paper/2013/hash/1cecc7a77928ca8133fa24c4dd3a2d21-Abstract.html) (2013); Sun et al., [RotatE](https://arxiv.org/abs/1902.10197) (2019) | Knowledge-graph embeddings and link prediction |
| | Peng et al., [Graph RAG Survey](https://arxiv.org/abs/2408.08921) (2024); Gutiérrez et al., [HippoRAG](https://arxiv.org/abs/2405.14831) (2024) | Graph-based retrieval for LLMs |
| | Barnett et al., [Seven Failure Points of RAG](https://arxiv.org/abs/2401.05856) (2024) | Error taxonomy |
| | Es et al., [RAGAS](https://arxiv.org/abs/2309.15217) (2023) | RAG evaluation |
| | Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021); Muennighoff et al., [MTEB](https://arxiv.org/abs/2210.07316) (2022) | Retrieval and embedding benchmarks |
| ⭐ | Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019) | The sentence embedding model that made bi-encoder search practical |
| ⭐ | van den Oord et al., [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (2018) | Introduces InfoNCE, the loss behind nearly every embedding model |
| | Wang & Isola, [Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242) (2020); Ethayarajh, [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) (2019) | What makes an embedding space good; why raw LM vectors are anisotropic |
| | Gao et al., [SimCSE](https://arxiv.org/abs/2104.08821) (2021); Xiong et al., [ANCE](https://arxiv.org/abs/2007.00808) (2020); Qu et al., [RocketQA](https://arxiv.org/abs/2010.08191) (2020) | Contrastive sentence embeddings; mined and denoised hard negatives |
| | Moreira et al., [NV-Retriever](https://arxiv.org/abs/2407.15831) (2024); Gao et al., [GradCache](https://arxiv.org/abs/2101.06983) (2021) | Positive-aware hard-negative mining; huge contrastive batches in limited memory |
| ⭐ | Wang et al., [E5](https://arxiv.org/abs/2212.03533) (2022); Li et al., [GTE](https://arxiv.org/abs/2308.03281) (2023) | Weakly supervised contrastive pretraining at scale: the modern embedder recipe |
| ⭐ | Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022) | Truncatable embeddings |
| | Yamada et al., [Binary Passage Retriever](https://arxiv.org/abs/2106.00882) (2021); Gao & Long, [RaBitQ](https://arxiv.org/abs/2405.12497) (2024) | Binary embeddings with rescoring; 1-bit quantization with error bounds |
| | Su et al., [INSTRUCTOR](https://arxiv.org/abs/2212.09741) (2022); Wang et al., [E5-Mistral](https://arxiv.org/abs/2401.00368) (2023) | Instruction-tuned embeddings; LLM-based embedders trained on synthetic data |
| | BehnamGhader et al., [LLM2Vec](https://arxiv.org/abs/2404.05961) (2024); Lee et al., [NV-Embed](https://arxiv.org/abs/2405.17428) (2024) | Turning decoder LLMs into encoders |
| | Zhang et al., [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) (2025); Lee et al., [Gemini Embedding](https://arxiv.org/abs/2503.07891) (2025); Vera et al., [EmbeddingGemma](https://arxiv.org/abs/2509.20354) (2025) | Current open, closed and on-device embedders |
| | Santhanam et al., [ColBERTv2](https://arxiv.org/abs/2112.01488) (2021); Santhanam et al., [PLAID](https://arxiv.org/abs/2205.09707) (2022); Dhulipala et al., [MUVERA](https://arxiv.org/abs/2405.19504) (2024) | Making late interaction compact and fast |
| | Formal et al., [SPLADE](https://arxiv.org/abs/2107.05720) (2021); Chen et al., [BGE M3](https://arxiv.org/abs/2402.03216) (2024) | Learned sparse retrieval; one model for dense, sparse and multi-vector |
| | Günther et al., [Late Chunking](https://arxiv.org/abs/2409.04701) (2024); Zhu et al., [LongEmbed](https://arxiv.org/abs/2404.12096) (2024) | Long-context embeddings and chunks that keep document context |
| | Faysse et al., [ColPali](https://arxiv.org/abs/2407.01449) (2024); Zhai et al., [SigLIP](https://arxiv.org/abs/2303.15343) (2023); Liang et al., [Mind the Gap](https://arxiv.org/abs/2203.02053) (2022) | Visual document retrieval; sigmoid image–text loss; the modality gap |
| | Enevoldsen et al., [MMTEB](https://arxiv.org/abs/2502.13595) (2025); Su et al., [BRIGHT](https://arxiv.org/abs/2407.12883) (2024) | The multilingual successor to MTEB; reasoning-intensive retrieval |
| ⭐ | Weller et al., [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025) | The capacity limit of single-vector retrieval (LIMIT) |
| | Morris et al., [Vec2Text: Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816) (2023) | Embeddings can be inverted: treat them as sensitive |

## 11. Agents, tools and context engineering

| | Paper / post | Why it matters |
|---|-------|----------------|
| ⭐ | Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (2022) | Reasoning + acting loop |
| ⭐ | Anthropic, [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) (2024) | Workflows vs agents; the five patterns |
| ⭐ | Anthropic, [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025) | Context as a finite resource |
| ⭐ | Yang et al., [SWE-agent: Agent-Computer Interfaces](https://arxiv.org/abs/2405.15793) (2024) | Interface design changes agent performance |
| ⭐ | Anthropic, [How We Built Our Multi-Agent Research System](https://www.anthropic.com/engineering/multi-agent-research-system) (2025) | Orchestrator–workers in production |
| | Schick et al., [Toolformer](https://arxiv.org/abs/2302.04761) (2023) | Self-taught tool use |
| | Shinn et al., [Reflexion](https://arxiv.org/abs/2303.11366) (2023) | Verbal reinforcement |
| | Wang et al., [CodeAct](https://arxiv.org/abs/2402.01030) (2024) | Code as the action space |
| | Packer et al., [MemGPT](https://arxiv.org/abs/2310.08560) (2023); Park et al., [Generative Agents](https://arxiv.org/abs/2304.03442) (2023) | Agent memory |
| | Sumers et al., [CoALA](https://arxiv.org/abs/2309.02427) (2023) | Cognitive architecture for language agents |
| | Cemri et al., [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) (2025) | Multi-agent failure taxonomy |
| | Cognition, [Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents) (2025) | The counterargument |
| | Anthropic, [Writing Effective Tools for Agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025) | Tool design |
| | Chroma, [Context Rot](https://research.trychroma.com/context-rot) (2025) | Degradation with input length |
| | [Model Context Protocol specification](https://modelcontextprotocol.io/specification/latest) | The tool/data integration standard |
| | Kwa et al., [Measuring AI Ability to Complete Long Tasks](https://arxiv.org/abs/2503.14499) (METR, 2025) | Time-horizon metric |
| ⭐ | Willison, [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) (2026, ongoing) | Engineering software with coding agents |
| | METR, [AI R&D-relevant capabilities are improving rapidly and getting harder to measure](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) (Nov 2026) | Time horizons doubling every ~3.6 months; judgment gaps |
| | Becker et al., [Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://arxiv.org/abs/2507.09089) (METR, 2025) | The RCT where developers were 19% slower but felt faster |
| | Anthropic, [Introducing advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use) and [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp) (2025) | Tool search, programmatic tool calling, code as the interface to tools |
| | Manus, [Context Engineering for AI Agents](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (2025) | KV-cache-aware agent design |
| | Xu et al., [ReWOO](https://arxiv.org/abs/2305.18323) (2023); Kim et al., [LLMCompiler](https://arxiv.org/abs/2312.04511) (2023); Zhou et al., [LATS](https://arxiv.org/abs/2310.04406) (2023) | Planning: plan-ahead, parallel DAGs, tree search |
| | Wu et al., [AutoGen](https://arxiv.org/abs/2308.08155) (2023); Fourney et al., [Magentic-One](https://arxiv.org/abs/2411.04468) (2024) | Multi-agent frameworks and generalist teams |
| | Wang et al., [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) (2024); Zhang et al., [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) (2025) | Procedural memory and evolving playbooks |
| | Wang et al., [OpenHands](https://arxiv.org/abs/2407.16741) (2024); Xia et al., [Agentless](https://arxiv.org/abs/2407.01489) (2024) | Open coding agents, and a strong non-agent baseline |
| | Kimi Team, [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) (2025) | Large-scale agentic data synthesis and RL |
| | Pan et al., [SWE-Gym](https://arxiv.org/abs/2412.21139) (2024); Wei et al., [SWE-RL](https://arxiv.org/abs/2502.18449) (2025); Jain et al., [R2E-Gym](https://arxiv.org/abs/2504.07164) (2025); Yang et al., [SWE-smith](https://arxiv.org/abs/2504.21798) (2025) | Environments and RL for software agents |
| | [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547) (2025); Luo et al., [Agent Lightning](https://arxiv.org/abs/2508.03680) (2025) | Agentic RL |
| | Malewicz et al., [Pregel: A System for Large-Scale Graph Processing](https://research.google/pubs/pregel-a-system-for-large-scale-graph-processing/) (SIGMOD 2010) | The super-step model LangGraph's runtime is based on ([18/04](../18-langchain-and-langgraph/04-langgraph-fundamentals.md)) |
| | LangChain, [LangChain and LangGraph 1.0](https://blog.langchain.com/langchain-langgraph-1dot0/) (2025) | `create_agent`, middleware and the stable 1.x APIs |
| | LinkedIn Engineering, [Practical Text-to-SQL for Data Analytics](https://www.linkedin.com/blog/engineering/ai/practical-text-to-sql-for-data-analytics) (2024) | A production multi-agent system on LangGraph ([18/09](../18-langchain-and-langgraph/09-industry-case-studies.md)) |
| | LangChain, [How Klarna's AI assistant redefined customer support](https://blog.langchain.dev/customers-klarna/) (2025) | Controllable agent architecture and test-driven development at scale |

## 12. Harness engineering

| | Post | Why it matters |
|---|------|----------------|
| ⭐ | OpenAI (Lopopolo), [Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/) (2026) | Engineering the environment instead of the code |
| ⭐ | Böckeler, [Harness Engineering for Coding Agent Users](https://martinfowler.com/articles/harness-engineering.html) (martinfowler.com, 2026) | Guides and sensors; computational vs inferential |
| ⭐ | Anthropic, [Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (2025) | Initializer + worker pattern, progress files |
| | Böckeler, [Maintainability Sensors for Coding Agents](https://martinfowler.com/articles/sensors-for-coding-agents.html) (2026) | Where and when sensors run |
| | Anthropic, [Claude Code Best Practices](https://www.anthropic.com/engineering/claude-code-best-practices) (2025) | Practical harness usage |
| | HumanLayer, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) | Principles for production agents |

## 13. Security, guardrails and safety

| | Paper / resource | Why it matters |
|---|-------|----------------|
| ⭐ | Greshake et al., [Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) (2023) | The core agent security threat |
| ⭐ | OWASP, [Top 10 for LLM Apps (2025)](https://genai.owasp.org/llm-top-10/) and [for Agentic Apps (2026)](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) | Industry threat taxonomies |
| ⭐ | Beurer-Kellner et al., [Design Patterns for Securing LLM Agents](https://arxiv.org/abs/2506.08837) (2025) | Architectural defenses |
| ⭐ | Debenedetti et al., [CaMeL: Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813) (2025) | Capability-based agent security |
| ⭐ | Amodei et al., [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (2016) | The safety research agenda |
| | Willison, [The Lethal Trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025) | A rule of thumb for exfiltration risk |
| | Meta, [Agents Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/) (2025) | At most two of untrusted input, sensitive access, external actions |
| | Debenedetti et al., [AgentDojo](https://arxiv.org/abs/2406.13352) (2024); Zhan et al., [InjecAgent](https://arxiv.org/abs/2403.02691) (2024) | Benchmarks for prompt injection against tool agents |
| | Wei et al., [Jailbroken](https://arxiv.org/abs/2307.02483) (2023); Zou et al., [GCG](https://arxiv.org/abs/2307.15043) (2023) | Why safety training fails |
| | Nasr et al., [The Attacker Moves Second](https://arxiv.org/abs/2510.09023) (2025) | Adaptive attacks break published defenses |
| | Wallace et al., [Instruction Hierarchy](https://arxiv.org/abs/2404.13208) (2024); Hines et al., [Spotlighting](https://arxiv.org/abs/2403.14720) (2024) | Model-level injection defenses |
| | Inan et al., [Llama Guard](https://arxiv.org/abs/2312.06674) (2023); Sharma et al., [Constitutional Classifiers](https://arxiv.org/abs/2501.18837) (2025) | Safety classifiers |
| | Hubinger et al., [Sleeper Agents](https://arxiv.org/abs/2401.05566) (2024); Greenblatt et al., [Alignment Faking](https://arxiv.org/abs/2412.14093) (2024) | Deception that survives training |
| ⭐ | Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (2024) | The finding behind abliteration |
| | Qi et al., [Safety Alignment Should Be Made More Than Just a Few Tokens Deep](https://arxiv.org/abs/2406.05946) (2024) | Why safety training is shallow |
| | O'Brien et al., [Deep Ignorance](https://arxiv.org/abs/2508.06601) (2025); Zou et al., [Circuit Breakers](https://arxiv.org/abs/2406.04313) (2024); Tamirisa et al., [Tamper-Resistant Safeguards](https://arxiv.org/abs/2408.00761) (2024) | Safeguards that survive weight tampering |
| | Meinke et al., [In-context Scheming](https://arxiv.org/abs/2412.04984) (2024) | Scheming capability evals |
| | Elhage et al., [Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (2022); [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (2024) | Mechanistic interpretability |
| | Greenblatt et al., [AI Control](https://arxiv.org/abs/2312.06942) (2023); Burns et al., [Weak-to-Strong](https://arxiv.org/abs/2312.09390) (2023) | Oversight of strong models |

## 14. Evaluation

| | Paper / resource | Why it matters |
|---|-------|----------------|
| ⭐ | Zheng et al., [LLM-as-a-Judge (MT-Bench, Chatbot Arena)](https://arxiv.org/abs/2306.05685) (2023) | Judges and their biases |
| ⭐ | Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023) | Real-world agent evaluation |
| ⭐ | Hamel Husain & Shreya Shankar, [LLM Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) | The practitioner's guide |
| | Liang et al., [HELM](https://arxiv.org/abs/2211.09110) (2022) | Holistic evaluation |
| | Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024) | Statistics for evals |
| | Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024) | Tool agents and pass^k |
| | Rein et al., [GPQA](https://arxiv.org/abs/2311.12022) (2023); Phan et al., [Humanity's Last Exam](https://arxiv.org/abs/2501.14249) (2025) | Frontier knowledge benchmarks |
| | Shankar et al., [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (2024) | Aligning judges with humans |
| | Singh et al., [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025) | Leaderboard pitfalls |
| | Anthropic, [Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (2026) | Agent eval practice |
| | Barres et al., [τ²-Bench](https://arxiv.org/abs/2506.07982) (2025) | Dual-control environments with simulated users |
| | Deng et al., [SWE-Bench Pro](https://arxiv.org/abs/2509.16941) (2025); [Terminal-Bench](https://arxiv.org/abs/2601.11868) (2026) | Harder, long-horizon coding and terminal benchmarks |
| | Kapoor et al., [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (2024) | Cost-controlled agent evaluation |
| | Xie et al., [OSWorld](https://arxiv.org/abs/2404.07972) (2024); Zhou et al., [WebArena](https://arxiv.org/abs/2307.13854) (2023); Wei et al., [BrowseComp](https://arxiv.org/abs/2504.12516) (2025) | Computer-use and web agents |
| | Mialon et al., [GAIA](https://arxiv.org/abs/2311.12983) (2023); Patwardhan et al., [GDPval](https://arxiv.org/abs/2510.04374) (2025) | General assistants; economically valuable tasks |

---

## Books and courses

| Resource | Covers |
|----------|--------|
| ⭐ Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (2023, free) | Modern deep learning, rigorous and visual |
| ⭐ Deisenroth et al., [Mathematics for Machine Learning](https://mml-book.github.io/) (free) | The math |
| ⭐ Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | Building micrograd → GPT |
| ⭐ Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) (free) | A neural network from scratch, with clear math |
| ⭐ Chip Huyen, *AI Engineering* (O'Reilly, 2025) | Building applications on foundation models |
| ⭐ Stanford [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/) | Building and training LMs end to end |
| Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Systems for training and inference |
| Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Distributed training |
| Nathan Lambert, [RLHF Book](https://rlhfbook.com/) | Post-training |
| Raschka, *Build a Large Language Model (From Scratch)* (2024) | Code-first LLMs |
| Goodfellow et al., [Deep Learning](https://www.deeplearningbook.org/) (2016) | Classic reference |
| Sutton & Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) | RL foundations |
| Jurafsky & Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) | NLP foundations |

## Blogs worth following

[Lilian Weng](https://lilianweng.github.io/) · [Sebastian Raschka](https://magazine.sebastianraschka.com/) · [Simon Willison](https://simonwillison.net/) · [Jay Alammar](https://jalammar.github.io/) · [Chip Huyen](https://huyenchip.com/blog/) · [Hamel Husain](https://hamel.dev/) · [Eugene Yan](https://eugeneyan.com/) · [Nathan Lambert (Interconnects)](https://www.interconnects.ai/) · [Transformer Circuits](https://transformer-circuits.pub/) · [Anthropic Engineering](https://www.anthropic.com/engineering) · [OpenAI Research](https://openai.com/research/) · [Google DeepMind Blog](https://deepmind.google/discover/blog/) · [Epoch AI](https://epoch.ai/)
