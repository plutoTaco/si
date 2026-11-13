# Capstone Projects

Reading builds understanding; building builds skill. Each project ties several modules together and ends with something you can show. Do them roughly in order; each lists the modules it exercises and what "done" means.

```mermaid
flowchart LR
    P1["1 · GPT from scratch"] --> P2["2 · Fine-tune a small model"]
    P2 --> P3["3 · Production RAG"]
    P3 --> P4["4 · Coding agent harness"]
    P4 --> P5["5 · Secure email/ops agent"]
    P5 --> P6["6 · Reasoning with RL"]
    P3 --> P7["7 · Eval platform for your team"]
```

---

## 1. GPT from scratch, then make it modern
**Modules:** 00, 01, 02, 03 · **Code start:** [`code/04_mini_gpt.py`](../code/04_mini_gpt.py)

1. Re-implement `04_mini_gpt.py` yourself without looking, starting from [`code/03_attention_numpy.py`](../code/03_attention_numpy.py).
2. Swap characters for your BPE tokenizer ([`code/02_bpe_tokenizer.py`](../code/02_bpe_tokenizer.py)).
3. Add a KV cache to generation and measure tokens/s before and after.
4. Implement GQA and compare loss and KV-cache size.
5. Run a mini scaling study: 4 model sizes × fixed tokens, plot loss vs parameters on log–log axes.

**Done when:** you can explain every line, your KV cache gives a measurable speedup with identical outputs, and you have a scaling plot.

## 2. Fine-tune a small open model for a real task
**Modules:** 04, 05, 13

1. Pick a narrow task you care about (e.g., turning support emails into structured tickets).
2. Build a 200-example eval set first (real inputs, gold outputs, code-based checks).
3. Baseline: prompt a frontier model and a small open model (1–8B).
4. Generate training data with the frontier model, filter it, and LoRA fine-tune the small model (TRL / Unsloth / Axolotl).
5. Compare quality, cost per 1K requests and latency. Optionally add DPO on failure cases.

**Done when:** the fine-tuned small model matches or beats the prompted frontier model on your eval at a fraction of the cost, with error bars.

## 3. A production-grade RAG system
**Modules:** 08, 09, 12, 13, 14 · **Code start:** [`code/06_rag_from_scratch.py`](../code/06_rag_from_scratch.py)

1. Ingest a real corpus (your company docs, a textbook, a codebase's docs) with structure-aware chunking and contextual retrieval.
2. Hybrid retrieval (BM25 + embeddings + RRF) and a reranker.
3. Grounded answers with citations and abstention.
4. Document-level permissions enforced at retrieval time.
5. Evaluation: retrieval recall@k, faithfulness and correctness judges validated against your labels; failure taxonomy.
6. Tracing, cost per question, latency p95.

**Done when:** you can show recall@10 > 90% on your golden set, a validated faithfulness judge, and a dashboard.

## 4. Build a coding-agent harness
**Modules:** 08, 10, 11, 12, 13 · **Code start:** [`code/07_agent_harness.py`](../code/07_agent_harness.py)

1. Extend the harness with `edit_file` (string replace), `run_tests` (sandboxed, with timeout) and `grep` tools.
2. Add a post-edit sensor (formatter + linter) and a stop hook that requires tests to pass.
3. Add a plan/todo tool backed by a file, and compaction that preserves it.
4. Run in a container with no network access.
5. Build 20 small repo tasks with hidden tests; measure pass@1 and pass^3, tokens and cost per task.
6. Make one harness change at a time (better tool descriptions, an AGENTS.md map, a new sensor) and measure each.

**Done when:** you have a results table showing how each harness change moved success rate and cost.

## 5. A secure ops agent (email/calendar/tickets)
**Modules:** 10, 11, 12

1. Give an agent tools over a *mock* mailbox, calendar and ticket system.
2. Write an attack suite: injected emails that try to exfiltrate data, forward mail, or schedule meetings with attackers.
3. Implement defenses in layers: spotlighting, action policy (recipient allowlists, approval for external sends), egress control, output sanitization ([`code/08_guardrails.py`](../code/08_guardrails.py)).
4. Implement a dual-LLM or plan-then-execute variant and compare utility vs attack success.

**Done when:** you can report attack success rate and task success rate for each design, AgentDojo-style.

## 6. Teach a small model to reason with RL
**Modules:** 05, 06, 13

1. Take a small instruct model (0.5–3B) and a math or logic dataset with checkable answers.
2. Implement or use GRPO (TRL `GRPOTrainer` or verl) with a rule-based reward (correct answer + format).
3. Track accuracy, response length and reward over training; look for self-verification behaviors in samples.
4. Compare with SFT on traces distilled from a stronger model.

**Done when:** you have curves for RL vs distillation and can explain the differences.

## 7. An eval platform for your team
**Modules:** 13, 14

1. Wire tracing into an existing LLM feature (OpenTelemetry GenAI conventions or a platform SDK).
2. Run error analysis on 100 traces; build code checks and two validated judges for the top failure modes.
3. Add offline evals to CI with regression gates and per-category reporting.
4. Add online judges on sampled traffic with alerts.

**Done when:** a prompt change in a PR automatically shows per-category quality, cost and latency deltas.

---

## Portfolio tips

- Write up each project as a short report: problem, approach, **measurements**, what didn't work, what you'd do next.
- Show error bars and baselines. "I improved X from 71% to 84% (±3%) at 40% lower cost" is the sentence that gets attention.
- Publish code with a README that runs in one command.
