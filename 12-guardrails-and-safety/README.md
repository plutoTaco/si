# 12 · Guardrails & Safety

> LLMs follow instructions, and they cannot reliably tell *your* instructions from instructions hidden in the data they read. Once a model can take actions, that becomes a security problem. **Guardrails** are the controls around a model that keep an AI system within acceptable behavior. **AI safety** more broadly asks how to make highly capable systems reliably do what we intend.

## Two related disciplines

| | AI security (application level) | AI safety / alignment (model level) |
|---|---|---|
| Question | Can an attacker make my system do something harmful? | Does the model itself reliably pursue intended goals? |
| Threats | Prompt injection, jailbreaks, data exfiltration, tool misuse, supply chain | Reward hacking, deception, misaligned goals, dangerous capabilities |
| Main tools | Threat modeling, least privilege, sandboxing, classifiers, monitoring | Alignment training, interpretability, evals, oversight, governance |
| Owner | Every AI engineer | Labs, researchers, and every engineer deploying agents |

## Defense in depth

No single guardrail is reliable. Adaptive attacks have broken essentially every published single-layer defense ([Nasr et al., 2025](https://arxiv.org/abs/2510.09023)), so we layer them, and above all we **limit what a compromised model can do**.

```mermaid
flowchart LR
    U["User / untrusted content"] --> L1
    subgraph L1["① Input layer"]
        a1["AuthN, rate limits, quotas"]
        a2["Injection / jailbreak classifiers"]
        a3["PII redaction, topic policy"]
    end
    L1 --> L2
    subgraph L2["② Model layer"]
        b1["Safety-trained model"]
        b2["System prompt + instruction hierarchy"]
        b3["Untrusted data clearly delimited"]
    end
    L2 --> L3
    subgraph L3["③ Action layer (most important for agents)"]
        c1["Least-privilege tools & credentials"]
        c2["Permission policy + human approval"]
        c3["Sandbox: filesystem + network egress"]
    end
    L3 --> L4
    subgraph L4["④ Output layer"]
        d1["Moderation classifiers"]
        d2["Secret / PII scanning"]
        d3["Schema validation, output encoding,<br/>grounding checks"]
    end
    L4 --> OUT["User / downstream system"]
    L1 & L2 & L3 & L4 -.-> L5["⑤ Monitoring: logs, traces, anomaly detection,<br/>red-teaming, incident response"]
```

## Reading order

1. [Threat Model](01-threat-model.md): OWASP Top 10 for LLM Applications (2025) and for Agentic Applications (2026), prompt injection, jailbreaks, exfiltration, the lethal trifecta
2. [Guardrail Architecture](02-guardrail-architecture.md): input/output classifiers, instruction hierarchy, spotlighting, frameworks, latency and false-positive trade-offs
3. [Secure Agent Design](03-secure-agent-design.md): design patterns that bound the damage (dual LLM, plan-then-execute, CaMeL), identity, permissions, sandboxing
4. [Alignment & Interpretability](04-alignment-and-interpretability.md): reward hacking, deception and scheming evals, scalable oversight, mechanistic interpretability, governance frameworks
5. [Abliteration](05-abliteration.md): how refusal is mediated by a single direction, how removing it (by ablation or weight orthogonalization) strips refusals from open weights, what that reveals about safety training, and the defenses being researched

## Hands-on

- [`code/08_guardrails.py`](../code/08_guardrails.py): a layered guardrail pipeline (input screening, spotlighting, tool policy, output scanning) with attack test cases
- [`code/16_refusal_direction_toy.py`](../code/16_refusal_direction_toy.py): the linear algebra of refusal directions and abliteration on synthetic activations (no real model)

## Must-read

- ⭐ OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/)
- ⭐ Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (2024)
- ⭐ OWASP, [Top 10 for Agentic Applications 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)
- ⭐ Greshake et al., [Not what you've signed up for: Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) (2023)
- ⭐ Simon Willison, [The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025)
- ⭐ Beurer-Kellner et al., [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837) (2025)
- Debenedetti et al., [Defeating Prompt Injections by Design (CaMeL)](https://arxiv.org/abs/2503.18813) (2025)
- Nasr et al., [The Attacker Moves Second](https://arxiv.org/abs/2510.09023) (2025)
- Wallace et al., [The Instruction Hierarchy](https://arxiv.org/abs/2404.13208) (2024)
- Sharma et al., [Constitutional Classifiers](https://arxiv.org/abs/2501.18837) (2025)
- Amodei et al., [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (2016)
- [MITRE ATLAS](https://atlas.mitre.org/): adversarial threat matrix for AI systems
- NIST, [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) and the [Generative AI Profile (NIST AI 600-1)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)
