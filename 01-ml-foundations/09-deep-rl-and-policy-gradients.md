# Policy Gradients & Deep RL

[08-reinforcement-learning](08-reinforcement-learning.md) covered value-based RL: learn how good actions are, then pick the best. This file covers the other family, which **optimizes the policy directly**, and the methods built on it. They are the methods that train LLMs: PPO powered RLHF, and GRPO-style policy gradients power reasoning models.

## 1. Why optimize the policy directly?

| Value-based (Q-learning, DQN) | Policy-based (policy gradients) |
|-------------------------------|--------------------------------|
| Needs $\arg\max_a Q(s,a)$: easy for a few discrete actions, hard for continuous or huge action spaces | Samples from $\pi_\theta(a \mid s)$ directly: works for continuous actions and for 100K-token vocabularies |
| Policy is deterministic (greedy) plus ad-hoc exploration | Policy is naturally stochastic |
| Unstable with function approximation (the deadly triad) | Optimizes the objective you care about by gradient ascent; more stable, but higher variance |
| Very sample-efficient when it works | Often less sample-efficient |

An LLM is already a parameterized stochastic policy over tokens, so policy gradients are the natural fit.

## 2. The policy gradient theorem

Objective: maximize expected return over trajectories $\tau = (s_0, a_0, r_1, s_1, \dots)$ produced by the policy:

```math
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\big]
```

We can't differentiate through the environment, but we don't need to. The **log-derivative trick** $\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\,\nabla_\theta \log p_\theta(\tau)$ gives:

```math
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\, \nabla_\theta \log p_\theta(\tau)\big]
```

The trajectory probability is $p_\theta(\tau) = \rho(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$. When we take the log and the gradient, the environment terms $\rho$ and $P$ don't depend on $\theta$ and **vanish**, which is why the method works without a model of the environment:

```math
\boxed{\;\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\; G_t\Big]\;}
```

Two refinements are already applied here ([Sutton et al., 2000](https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)):
- **Causality**: an action can't affect rewards that came before it, so each action is weighted by the **reward-to-go** $G_t$ rather than the whole episode's return.
- The expectation is estimated by **sampling** episodes from the current policy (on-policy Monte Carlo).

**Reading the formula:** increase the log-probability of actions in proportion to how good the outcome after them was. For an LLM, $\nabla \log \pi(a_t \mid s_t)$ is exactly the gradient you compute for supervised next-token training; policy gradient just **weights each token's gradient by how good the result was** (and pushes down tokens that led to bad results).

## 3. REINFORCE, baselines and the advantage

**REINFORCE** ([Williams, 1992](https://link.springer.com/article/10.1007/BF00992696)) is the formula above used directly: sample episodes, compute returns, take a gradient step. It's unbiased but has **very high variance**: returns are noisy, so gradient estimates jump around.

**Baselines** reduce variance without adding bias. Subtract any function of the state $b(s_t)$:

```math
\nabla_\theta J = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\Big]
```

This is still unbiased because $\mathbb{E}_{a \sim \pi}\big[\nabla_\theta \log \pi_\theta(a \mid s)\big] = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0$. The best simple baseline is the state value $V(s_t)$, which turns $G_t - V(s_t)$ into an estimate of the **advantage** $A(s_t, a_t)$: was this action better or worse than usual?

| Baseline choice | Algorithm |
|-----------------|-----------|
| Learned value function $V_\phi(s)$ | Actor-critic, PPO |
| Mean reward of the other samples for the same prompt | RLOO ([Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740)) |
| Group mean, normalized by group std | **GRPO** ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) |

GRPO's "group-relative advantage" ([05-training/06](../05-training/06-rl-for-reasoning.md)) is a Monte Carlo baseline: sample several answers to the same prompt and use their average reward as $b$.

## 4. Actor-critic methods

Learn two things at once: an **actor** (the policy $\pi_\theta$) and a **critic** (a value function $V_\phi$) that supplies low-variance advantage estimates by bootstrapping:

```math
\hat A_t \approx \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
```

```mermaid
flowchart LR
    S["state sₜ"] --> ACTOR["Actor π_θ<br/>chooses aₜ"]
    ACTOR --> ENV["Environment"]
    ENV --> R["rₜ₊₁, sₜ₊₁"]
    R --> CRITIC["Critic V_φ<br/>TD error δ = r + γV(s′) − V(s)"]
    CRITIC -- "advantage estimate<br/>(how much better than expected?)" --> ACTOR
    CRITIC -- "update V toward TD target" --> CRITIC
```

**Generalized Advantage Estimation (GAE)** ([Schulman et al., 2015](https://arxiv.org/abs/1506.02438)) blends n-step estimates with a parameter $\lambda$, trading bias (low $\lambda$, rely on the critic) against variance (high $\lambda$, rely on actual rewards):

```math
\hat A_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}
```

A2C/A3C ([Mnih et al., 2016](https://arxiv.org/abs/1602.01783)) ran many actors in parallel to decorrelate data. Actor-critic is the structure inside PPO.

## 5. Trust regions: TRPO and PPO

Plain policy gradients are fragile: one overly large step can wreck the policy, and since the policy generates its own training data, a bad policy produces bad data and may never recover. So limit how far each update moves the policy.

- **TRPO** ([Schulman et al., 2015](https://arxiv.org/abs/1502.05477)): maximize the improvement subject to a KL-divergence constraint between old and new policies. Principled, but needs second-order optimization.
- **PPO** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)): get most of the benefit with a simple clipped objective, using the probability ratio $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$:

```math
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t\,\hat A_t,\;\; \text{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\,\hat A_t\big)\Big] \qquad (\epsilon \approx 0.2)
```

Once an action's probability has moved more than ±ε from where it started, the gradient for it stops: no reward for moving further. This permits several epochs of mini-batch updates on each batch of collected data. PPO became the default deep RL algorithm, and with a KL penalty to a reference model it was the RL algorithm of RLHF ([05-training/05](../05-training/05-alignment-rlhf-dpo.md)). GRPO keeps PPO's clipped ratio and replaces the learned critic with group statistics.

## 6. Off-policy actor-critic for continuous control

For robotics and continuous action spaces (joint torques, steering angles):

| Algorithm | Idea |
|-----------|------|
| DDPG ([Lillicrap et al., 2015](https://arxiv.org/abs/1509.02971)) | Deterministic policy plus a Q-critic, trained off-policy from a replay buffer |
| TD3 ([Fujimoto et al., 2018](https://arxiv.org/abs/1802.09477)) | Twin critics (take the minimum) and delayed policy updates to curb overestimation |
| **SAC** ([Haarnoja et al., 2018](https://arxiv.org/abs/1801.01290)) | Maximize reward **plus policy entropy**, $\mathbb{E}\big[\sum_t r_t + \alpha\,\mathcal{H}(\pi(\cdot \mid s_t))\big]$: robust exploration, strong sample efficiency |

The entropy term in SAC is the same idea as entropy bonuses in PPO and the entropy collapse that RL-for-reasoning work worries about ([05-training/06](../05-training/06-rl-for-reasoning.md)).

## 7. Model-based RL and planning

Learn or use a model of the environment, then plan or generate imagined experience with it:

- **Dyna** (Sutton, 1991): mix real experience with simulated experience from a learned model.
- **AlphaGo / AlphaZero** ([Silver et al., 2016](https://www.nature.com/articles/nature16961); [2017](https://arxiv.org/abs/1712.01815)): a policy-and-value network guides **Monte Carlo tree search** (MCTS); self-play generates the training data; the search's improved move choices become the policy's training targets. AlphaZero mastered chess, shogi and Go from the rules alone.
- **MuZero** ([Schrittwieser et al., 2019](https://arxiv.org/abs/1911.08265)): learns its own latent model of the dynamics, so it can plan without being given the rules.
- **Dreamer** ([Hafner et al., 2019](https://arxiv.org/abs/1912.01603); DreamerV3, [2023](https://arxiv.org/abs/2301.04104)): learn a world model and train the policy inside its imagined rollouts.

```mermaid
flowchart LR
    NET["Policy + value network"] --> MCTS["Tree search<br/>(look ahead using the network)"]
    MCTS --> MOVE["Better move choice"]
    MOVE --> SELF["Self-play games"]
    SELF -- "search results + game outcomes<br/>become training targets" --> NET
```

That loop (search to find better behavior, then train the network on what search found) is the same pattern as expert iteration, rejection-sampling fine-tuning and the self-improvement loops in [05-training/07](../05-training/07-distillation-and-synthetic-data.md).

## 8. Learning from demonstrations and from logged data

- **Behavior cloning**: supervised learning on expert (state, action) pairs. Simple, but errors compound because the agent drifts into states the expert never visited. **DAgger** ([Ross et al., 2010](https://arxiv.org/abs/1011.0686)) fixes this by having the expert label the states the *agent* reaches, the same idea as on-policy distillation ([05-training/08](../05-training/08-knowledge-distillation.md)). SFT on demonstrations is behavior cloning.
- **Inverse RL**: infer the reward function that explains expert behavior ([Ng & Russell, 2000](https://ai.stanford.edu/~ang/papers/icml00-irl.pdf)); GAIL learns to imitate adversarially ([Ho & Ermon, 2016](https://arxiv.org/abs/1606.03476)). **Reward models in RLHF** are a form of learning rewards from human judgments.
- **Offline RL**: learn a policy from a fixed dataset with no further interaction, while avoiding overconfident values for actions the data never tried (e.g., CQL, [Kumar et al., 2020](https://arxiv.org/abs/2006.04779); tutorial: [Levine et al., 2020](https://arxiv.org/abs/2005.01643)). **Decision Transformer** treats RL as sequence modeling: condition a transformer on the desired return and predict actions ([Chen et al., 2021](https://arxiv.org/abs/2106.01345)).

## 9. Reward design: the hardest part

The agent optimizes exactly the reward you wrote, not the one you meant. **Specification gaming** examples are endless: a boat-racing agent that loops forever collecting points instead of finishing; agents exploiting simulator physics bugs; LLM coding agents special-casing unit tests ([DeepMind's list](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/); [12-guardrails-and-safety/04](../12-guardrails-and-safety/04-alignment-and-interpretability.md)).

Practices:
- Prefer **outcome rewards you can verify** (tests pass, answer correct) over hand-crafted shaping, which agents learn to exploit.
- If you shape rewards, use **potential-based shaping**, which provably doesn't change the optimal policy ([Ng et al., 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)).
- Regularize toward a reference behavior (the KL penalty in RLHF).
- **Watch the agent**, not just the reward curve. Rising reward with worsening behavior is the classic signature of hacking.

## 10. Landmark results

| Year | System | Method |
|------|--------|--------|
| 1992 | TD-Gammon: expert-level backgammon ([Tesauro, 1995](https://dl.acm.org/doi/10.1145/203330.203343)) | TD learning + neural network |
| 2013–15 | DQN: Atari from pixels | Deep Q-learning, replay, target networks |
| 2016 | AlphaGo beats Lee Sedol | Supervised pretraining + policy gradient + MCTS |
| 2017 | AlphaZero: chess, shogi, Go from scratch | Self-play + MCTS |
| 2017 | RLHF from human preferences ([Christiano et al.](https://arxiv.org/abs/1706.03741)) | Learned reward model + RL |
| 2019 | OpenAI Five (Dota 2, [Berner et al.](https://arxiv.org/abs/1912.06680)), AlphaStar (StarCraft II, [Vinyals et al.](https://www.nature.com/articles/s41586-019-1724-z)) | Large-scale PPO / actor-critic with self-play |
| 2022 | InstructGPT / ChatGPT | RLHF with PPO |
| 2024–25 | o1, DeepSeek-R1 and successors | RL from verifiable rewards with policy gradients (PPO/GRPO) |
| 2025–26 | Agentic coding and computer-use models | Multi-turn RL in sandboxed environments |

## 11. From classic RL to RL for LLMs

| Concept | Classic RL | RL on language models |
|---------|-----------|----------------------|
| State | Board, pixels, joint angles | Prompt + tokens so far (+ tool results) |
| Action | Move, button, torque | One token (or one tool call / message) |
| Episode | One game or task attempt | One response (or one multi-turn agent run) |
| Reward | Game score, task success, often dense | Mostly sparse, at the end: verifier, reward model, rubric judge |
| Policy initialization | Usually random | A pretrained, SFT'd model: RL **refines** existing behavior instead of discovering it from scratch |
| Exploration | ε-greedy, entropy bonus | Sampling temperature, multiple samples per prompt; entropy collapse is a known failure |
| Baseline / critic | Learned $V$ (actor-critic) | Learned critic (PPO) or group statistics (GRPO, RLOO) |
| Stability tools | Clipping, trust regions | PPO clipping + **KL penalty to a reference model** |
| Compute bottleneck | Environment simulation | **Generation (rollouts)**: inference engines inside the training loop |
| Reward hacking | Exploiting simulator bugs | Exploiting reward-model flaws, special-casing tests |

Continue with [05-training/05](../05-training/05-alignment-rlhf-dpo.md) (RLHF, PPO, DPO) and [05-training/06](../05-training/06-rl-for-reasoning.md) (GRPO, RLVR, agentic RL).

## 12. Choosing an algorithm

```mermaid
flowchart TD
    Q1{"Fine-tuning a pretrained LLM?"} -- yes --> LLM["PPO with KL to a reference, or GRPO/RLOO<br/>(DPO if you only have preference pairs)"]
    Q1 -- no --> Q2{"Can you simulate cheaply and plan?<br/>(games, known rules)"}
    Q2 -- yes --> MCTS["Model-based + search<br/>(AlphaZero / MuZero style)"]
    Q2 -- no --> Q3{"Only a fixed dataset, no interaction?"}
    Q3 -- yes --> OFF["Offline RL (CQL, IQL) or behavior cloning"]
    Q3 -- no --> Q4{"Action space?"}
    Q4 -- "small, discrete" --> DQN["DQN family or PPO"]
    Q4 -- "continuous" --> SAC["SAC or TD3 (sample-efficient)<br/>or PPO (simple, robust)"]
```

> Build it: [`code/14_rl_numpy.py`](../code/14_rl_numpy.py) includes a REINFORCE agent with a baseline, trained on the same gridworld that value iteration and Q-learning solve, so you can compare the families directly.

## Key resources

- ⭐ OpenAI, [Spinning Up: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html): the clearest derivation of the policy gradient
- ⭐ Schulman et al., [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) (2017)
- ⭐ Berkeley [CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) (Sergey Levine)
- Sutton & Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), ch. 13 (policy gradients)
- Lilian Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)
- Silver et al., [Mastering the game of Go without human knowledge (AlphaGo Zero)](https://www.nature.com/articles/nature24270) (Nature, 2017)
- Huang et al., [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (ICLR blog track, 2022)
- Nathan Lambert, [RLHF Book](https://rlhfbook.com/): the bridge from classic RL to LLM post-training

## Check yourself

1. Derive the policy gradient with the log-derivative trick. Why do the environment dynamics drop out?
2. Prove that subtracting a state-dependent baseline doesn't bias the gradient.
3. What do the actor and the critic each learn, and why does the critic reduce variance?
4. Explain PPO's clipped objective. What goes wrong without it?
5. How is GRPO's baseline different from PPO's, and what does it save?
6. Why is behavior cloning prone to compounding errors, and how does DAgger fix it? Which LLM technique is the analogue?
7. Give two examples of reward hacking, one classic and one from LLM training, and a mitigation for each.
