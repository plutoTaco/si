"""
14_rl_numpy.py: reinforcement learning fundamentals from scratch in NumPy.

    1. multi-armed bandits: greedy vs epsilon-greedy vs UCB vs Thompson sampling (regret)
    2. a slippery gridworld MDP solved exactly with value iteration (Bellman optimality updates)
    3. the same gridworld learned from experience with tabular Q-learning (no model of the dynamics)
    4. the same gridworld learned with REINFORCE + a baseline (policy gradient)

Read alongside: 01-ml-foundations/08-reinforcement-learning.md and 09-deep-rl-and-policy-gradients.md

Run:  python 14_rl_numpy.py      (needs numpy; about 20 seconds)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# 1. Bandits (vectorized over many independent runs)
# ---------------------------------------------------------------------------


def run_bandits(k=10, steps=3000, runs=500, ucb_c=0.5):
    true_p = rng.uniform(0.1, 0.9, (runs, k))              # Bernoulli arms with unknown success rates
    best = true_p.max(1)
    rows = np.arange(runs)
    results = {}
    for name in ["greedy", "epsilon-greedy (0.1)", "UCB (c=0.5)", "Thompson sampling"]:
        n = np.zeros((runs, k))
        s = np.zeros((runs, k))                            # successes per arm
        regret = 0.0
        for t in range(1, steps + 1):
            mean = np.where(n > 0, s / np.maximum(n, 1), 1.0)   # untried arms look optimistic (try each once)
            if name == "greedy":
                a = mean.argmax(1)
            elif name.startswith("epsilon"):
                a = np.where(rng.random(runs) < 0.1, rng.integers(0, k, runs), mean.argmax(1))
            elif name.startswith("UCB"):                 # optimism: mean + uncertainty bonus
                bonus = ucb_c * np.sqrt(np.log(t) / np.maximum(n, 1e-9))
                a = np.where(n.min(1) == 0, n.argmin(1), (mean + bonus).argmax(1))
            else:                                          # Thompson: sample from Beta(1+s, 1+failures) posteriors
                a = rng.beta(1 + s, 1 + n - s).argmax(1)
            reward = rng.random(runs) < true_p[rows, a]
            n[rows, a] += 1
            s[rows, a] += reward
            regret += (best - true_p[rows, a]).mean()
        optimal = (n.argmax(1) == true_p.argmax(1)).mean()
        results[name] = (regret, optimal)
        print(f"  {name:22} total regret over {steps} pulls: {regret:6.1f}   most-pulled arm is the best: {optimal:.0%}")
    assert results["Thompson sampling"][0] < results["epsilon-greedy (0.1)"][0]
    assert results["UCB (c=0.5)"][0] < results["greedy"][0]
    print("  Greedy and epsilon-greedy keep paying for their mistakes (regret grows linearly); UCB and Thompson\n"
          "  sampling explore where it's informative, so their regret flattens out. (The textbook UCB constant\n"
          "  sqrt(2) is conservative and explores too much on short horizons; try it.)")


# ---------------------------------------------------------------------------
# 2. A slippery gridworld MDP
# ---------------------------------------------------------------------------

GRID = [
    "S...#....",
    ".##.#.##.",
    "....#..#.",
    ".#......P",
    ".#.##.#..",
    "...#....G",
]
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]           # up, right, down, left
ARROWS = "^>v<"
SLIP, STEP_COST, GAMMA = 0.1, -0.02, 0.97
H, W = len(GRID), len(GRID[0])
STATES = [(r, c) for r in range(H) for c in range(W) if GRID[r][c] != "#"]
IDX = {s: i for i, s in enumerate(STATES)}
TERMINAL = {IDX[(r, c)]: (1.0 if GRID[r][c] == "G" else -1.0)
            for r, c in STATES if GRID[r][c] in "GP"}
START = IDX[next((r, c) for r, c in STATES if GRID[r][c] == "S")]


def move(s, a):
    r, c = STATES[s]
    dr, dc = ACTIONS[a]
    nr, nc = r + dr, c + dc
    if 0 <= nr < H and 0 <= nc < W and GRID[nr][nc] != "#":
        return IDX[(nr, nc)]
    return s                                                # bumping into a wall: stay put


def transitions(s, a):
    """With prob. 1-SLIP the intended move; otherwise a random perpendicular move."""
    perp = [(a + 1) % 4, (a + 3) % 4]
    return [(1 - SLIP, move(s, a)), (SLIP / 2, move(s, perp[0])), (SLIP / 2, move(s, perp[1]))]


def reward(s_next):
    return TERMINAL.get(s_next, 0.0) + STEP_COST


def env_step(s, a):
    probs = [p for p, _ in transitions(s, a)]
    _, s_next = transitions(s, a)[rng.choice(3, p=probs)]
    return s_next, reward(s_next), s_next in TERMINAL


def value_iteration(tol=1e-8):
    V = np.zeros(len(STATES))
    for it in range(1000):
        Q = np.array([[sum(p * (reward(s2) + GAMMA * (0 if s2 in TERMINAL else V[s2])) for p, s2 in transitions(s, a))
                       for a in range(4)] for s in range(len(STATES))])
        Q[list(TERMINAL)] = 0.0
        V_new = Q.max(1)
        if np.abs(V_new - V).max() < tol:
            return V_new, Q.argmax(1), it
        V = V_new
    return V, Q.argmax(1), it


def show_policy(policy, title):
    print(f"  {title}")
    for r in range(H):
        row = ""
        for c in range(W):
            ch = GRID[r][c]
            row += ch if ch in "#GP" else ARROWS[policy[IDX[(r, c)]]]
        print("    " + row)


def evaluate(policy_fn, episodes=2000, max_steps=200):
    total = 0.0
    for _ in range(episodes):
        s, ret, disc = START, 0.0, 1.0
        for _ in range(max_steps):
            s, r, done = env_step(s, policy_fn(s))
            ret += disc * r
            disc *= GAMMA
            if done:
                break
        total += ret
    return total / episodes


# ---------------------------------------------------------------------------
# 3. Tabular Q-learning
# ---------------------------------------------------------------------------


def q_learning(episodes=4000, alpha=0.2, eps_start=1.0, eps_end=0.05, max_steps=200):
    Q = np.zeros((len(STATES), 4))
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.7 * episodes))   # decaying exploration
        s = START
        for _ in range(max_steps):
            a = rng.integers(4) if rng.random() < eps else int(Q[s].argmax())
            s2, r, done = env_step(s, a)
            target = r + (0.0 if done else GAMMA * Q[s2].max())      # off-policy: best next action
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if done:
                break
    return Q


# ---------------------------------------------------------------------------
# 4. REINFORCE with a baseline (tabular softmax policy)
# ---------------------------------------------------------------------------


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def reinforce(episodes=6000, lr=0.5, max_steps=200):
    theta = np.zeros((len(STATES), 4))                     # policy logits per state
    baseline = np.zeros(len(STATES))                       # running average return from each state
    history = []
    for ep in range(episodes):
        s, traj = START, []
        for _ in range(max_steps):
            a = rng.choice(4, p=softmax(theta[s]))
            s2, r, done = env_step(s, a)
            traj.append((s, a, r))
            s = s2
            if done:
                break
        G, returns = 0.0, []
        for _, _, r in reversed(traj):                     # reward-to-go
            G = r + GAMMA * G
            returns.append(G)
        returns.reverse()
        for (s_t, a_t, _), G_t in zip(traj, returns):
            adv = G_t - baseline[s_t]                      # advantage estimate
            grad_log_pi = -softmax(theta[s_t])
            grad_log_pi[a_t] += 1.0                        # d log softmax(a) / d logits = onehot(a) - pi
            theta[s_t] += lr * adv * grad_log_pi
            baseline[s_t] += 0.1 * (G_t - baseline[s_t])
        history.append(returns[0] if returns else 0.0)
    return theta, history


if __name__ == "__main__":
    print("1) multi-armed bandits: 10 arms, 500 independent runs")
    run_bandits()

    print("\n2) value iteration on a slippery gridworld (S start, G goal +1, P pit -1, # wall)")
    V, pi_star, iters = value_iteration()
    print(f"  converged in {iters} sweeps of the Bellman optimality update; V*(start) = {V[START]:.3f}")
    show_policy(pi_star, "optimal policy:")
    opt_return = evaluate(lambda s: pi_star[s])
    print(f"  average discounted return of the optimal policy: {opt_return:.3f}")

    print("\n3) Q-learning: learns from 4,000 episodes of experience, never sees the transition model")
    Q = q_learning()
    pi_q = Q.argmax(1)
    nonterminal = [s for s in range(len(STATES)) if s not in TERMINAL]
    on_path = {START}                                       # states the optimal policy actually visits
    for _ in range(300):
        s = START
        for _ in range(60):
            s, _, done = env_step(s, pi_star[s])
            on_path.add(s)
            if done:
                break
    on_path -= set(TERMINAL)
    agree_all = np.mean([pi_q[s] == pi_star[s] for s in nonterminal])
    agree_path = np.mean([pi_q[s] == pi_star[s] for s in on_path])
    q_return = evaluate(lambda s: pi_q[s])
    show_policy(pi_q, "Q-learning greedy policy:")
    print(f"  matches the optimal action in {agree_all:.0%} of all states and {agree_path:.0%} of states on the"
          f" optimal route; average return {q_return:.3f}")
    assert q_return > 0.9 * opt_return

    print("\n4) REINFORCE with a baseline: optimizes the policy directly from episode returns")
    theta, hist = reinforce()
    pg_return = evaluate(lambda s: int(theta[s].argmax()))
    print(f"  average return of sampled episodes: first 500 = {np.mean(hist[:500]):.3f}, "
          f"last 500 = {np.mean(hist[-500:]):.3f}")
    print(f"  greedy version of the learned policy: average return {pg_return:.3f}")
    assert np.mean(hist[-500:]) > np.mean(hist[:500]) + 0.2

    print(f"\nsummary (average discounted return): optimal {opt_return:.3f} | Q-learning {q_return:.3f} | "
          f"REINFORCE {pg_return:.3f}")
    print("Value iteration needs the model; Q-learning and REINFORCE learn from experience alone. Policy\n"
          "gradients are noisier and slower here, but they are what scales to LLM-sized action spaces.")
