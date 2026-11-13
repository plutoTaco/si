# 03 · Large Language Models: How an LLM Works

> An LLM is a transformer trained to predict the next token on a large fraction of the written internet, then shaped by post-training into a helpful assistant. Everything it "knows" and "does" comes out of one function: $P_\theta(\text{next token} \mid \text{all previous tokens})$.

## The whole thing in one diagram

```mermaid
flowchart TB
    subgraph TRAIN["How it was made (offline, once)"]
        direction LR
        D["~10–40T tokens<br/>web, code, books, papers,<br/>synthetic data"] --> PT["Pretraining<br/>next-token prediction"]
        PT --> BASE["Base model<br/>(document completer)"]
        BASE --> POST["Post-training<br/>SFT → preference optimization → RL"]
        POST --> CHAT["Assistant / reasoning model"]
    end

    subgraph RUN["How it runs (every request)"]
        direction LR
        P["Prompt<br/>(system + conversation + tools + retrieved docs)"] --> TK["Tokenize"]
        TK --> PF["Prefill: one parallel forward pass<br/>builds the KV cache"]
        PF --> LG["Logits over vocabulary"]
        LG --> SAMP["Sample next token<br/>(temperature, top-p)"]
        SAMP --> DEC["Decode: append token,<br/>one forward pass per new token"]
        DEC --> LG
        SAMP --> STOP{"Stop token or<br/>max length?"}
        STOP -- yes --> OUT["Detokenize → response"]
    end

    CHAT -. "weights" .-> PF
```

## The core ideas

1. **It's a conditional probability model.** Given a context, it outputs a distribution over ~100K possible next tokens. Generation is repeated sampling from that distribution.
2. **Knowledge lives in the weights; working memory lives in the context.** Facts learned in pretraining are stored (lossily) in parameters. Anything in the prompt is available precisely, but only for that request.
3. **There is no hidden state between requests.** Each API call is stateless; "memory" and "conversation" are the application re-sending context. (See [08-context-engineering](../08-context-engineering/).)
4. **Behavior is shaped, not programmed.** Pretraining gives capabilities. Post-training (SFT, RLHF, RL) shapes *which* capabilities show up and how. Prompting steers within that.
5. **Scale is the main lever.** Loss falls predictably as a power law in parameters, data and compute (scaling laws), and capabilities like in-context learning appear along the way.
6. **Thinking costs tokens.** A model gets more computation per answer only by generating more tokens. This is the basis of chain-of-thought and reasoning models ([06-reasoning](../06-reasoning/)).

## Base model vs. assistant

| | Base (pretrained) model | Assistant (post-trained) model |
|---|---|---|
| Behaves like | An autocomplete for documents | A helpful assistant following instructions |
| Prompt "What is the capital of France?" | Might continue with more quiz questions | "The capital of France is Paris." |
| Uses | Research, further fine-tuning, few-shot completion | Products, agents |
| Shaped by | Data distribution only | SFT + preference optimization + RL + safety training |

## Reading order

1. [The Language-Modeling Objective](01-language-modeling-objective.md): next-token prediction, teacher forcing, loss and perplexity, why prediction leads to understanding
2. [Decoding & Sampling](02-decoding-and-sampling.md): greedy, beam, temperature, top-k, top-p, min-p, repetition penalties, constrained decoding
3. [Scaling Laws](03-scaling-laws.md): Kaplan, Chinchilla, over-training for inference, data constraints, test-time scaling
4. [In-Context Learning & Emergent Abilities](04-in-context-learning-and-emergence.md): few-shot learning, induction heads, emergence debates, what LLMs can and can't do

## Hands-on

- [`code/04_mini_gpt.py`](../code/04_mini_gpt.py): train a tiny GPT and watch loss fall
- [`code/05_sampling.py`](../code/05_sampling.py): implement temperature, top-k, top-p and min-p and see how they reshape a distribution

## Must-read papers

- ⭐ Radford et al., [GPT-2: Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019)
- ⭐ Brown et al., [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
- ⭐ Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020)
- ⭐ Hoffmann et al., [Chinchilla: Training Compute-Optimal LLMs](https://arxiv.org/abs/2203.15556) (2022)
- ⭐ Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (2022)
- Holtzman et al., [The Curious Case of Neural Text Degeneration (nucleus sampling)](https://arxiv.org/abs/1904.09751) (2019)
- Wei et al., [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682) (2022) and Schaeffer et al., [Are Emergent Abilities a Mirage?](https://arxiv.org/abs/2304.15004) (2023)
- Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024): the most complete public description of a frontier-class training pipeline

## Best explainers

- ⭐ Karpathy, [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) (2025, 3.5 h): the best single overview
- Karpathy, [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) (2023, 1 h)
- 3Blue1Brown, [Large Language Models explained briefly](https://www.3blue1brown.com/lessons/mini-llm)
- Stephen Wolfram, [What Is ChatGPT Doing … and Why Does It Work?](https://writings.stephenwolfram.com/2023/02/what-is-chatgpt-doing-and-why-does-it-work/)
