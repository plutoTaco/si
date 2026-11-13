# Prompt Engineering

Prompting is programming in natural language. The model is a brilliant new colleague with no context about your situation: it will do what you *say*, which may not be what you *meant*.

## 1. Principles that hold across models

1. **Be explicit about the goal, the audience and what "good" looks like.** "Write a summary" is underspecified; "Write a 3-bullet summary for an executive who will decide whether to fund this; lead with the risk" is not.
2. **Give the context a smart human would need.** Why the task matters, who the user is, what has been tried, the constraints. Models generalize from *reasons* better than from bare rules ("Never use ellipses *because this will be read by a text-to-speech engine*").
3. **Say what to do, not only what not to do.** "Respond in flowing prose paragraphs" beats "don't use markdown."
4. **Show, don't just tell.** 3–5 diverse, representative examples teach format and judgment better than paragraphs of rules. Make sure examples don't contain patterns you *don't* want copied.
5. **Structure long prompts.** Use clear sections or XML-style tags (`<instructions>`, `<context>`, `<examples>`, `<document>`) so the model can tell instructions from data.
6. **Put long documents first, the question last.** For long-context prompts, place the material at the top and the specific instructions/query at the end.
7. **Specify the output format exactly**, and use structured outputs when a program will parse it ([03-structured-outputs](03-structured-outputs-and-tool-calling.md)).
8. **Let it think when the task is hard**: use a reasoning model or thinking mode, or ask for reasoning before the answer ([06-reasoning](../06-reasoning/)).
9. **Iterate against an eval set, not vibes.** Prompt changes that fix one case often break three others ([13-evaluation](../13-evaluation/)).

## 2. Anatomy of a production system prompt

```
<role>
You are the support assistant for Acme's billing product. You help small-business
owners understand invoices and fix payment problems.
</role>

<context>
- Users are non-technical. Many are stressed about a failed payment.
- You can look up accounts with the `get_account` tool. You cannot issue refunds;
  for refunds, use `create_ticket` and tell the user a human will follow up within 1 business day.
</context>

<guidelines>
- Confirm the account before discussing details.
- Explain in plain language; define any billing term you use.
- If you are not sure, say so and offer to create a ticket rather than guessing.
</guidelines>

<output_format>
Short paragraphs. End with one clear next step for the user.
</output_format>

<examples>
  <example> ... </example>
  <example> ... </example>
</examples>
```

Find the **right altitude**: specific enough to reliably steer behavior, general enough to leave room for judgment. Brittle if-then rule lists fail on cases you didn't anticipate; vague high-level guidance fails to steer at all ([Anthropic, 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).

## 3. Techniques and when to use them

| Technique | Use when | Note |
|-----------|----------|------|
| Zero-shot instruction | Simple, well-known tasks | Start here |
| Few-shot examples | Specific format, style or judgment calls | Diverse examples; avoid accidental patterns |
| Role / persona | Set domain, tone, expertise level | A *description of the situation* beats "You are a world-class expert" |
| Chain-of-thought | Multi-step reasoning on non-reasoning models | Reasoning models do this natively |
| Decomposition / chaining | Complex tasks with separable steps | Easier to debug and evaluate each step |
| Prefill / response start | Force a format or skip preamble | Where the API supports it |
| Self-check / critique | High-stakes outputs | Best with external signals (tests, sources) |
| Retrieval | Facts the model lacks | [09-rag](../09-rag/) |

## 4. Common mistakes

- **Contradictory instructions** accumulated over months of patches. Audit the whole prompt periodically.
- **Instruction overload**: 200 rules, all "IMPORTANT." Emphasis inflation makes everything equally unimportant, and newer models may over-apply loud rules. Use plain language and reserve emphasis for what truly matters.
- **Mixing instructions with untrusted data** without clear delimiters, which invites prompt injection ([12-guardrails-and-safety](../12-guardrails-and-safety/)).
- **Testing on 3 examples** and shipping.
- **Ignoring the stop reason** (truncated outputs look like model failures).
- **Over-fitting to one model**: prompts port imperfectly across model families and versions. Re-evaluate on every model upgrade.

## 5. Prompts as code

Treat prompts like source code:
- Version control them; review changes in PRs
- Template them (variables for user data, retrieved docs, tool lists)
- Test them with an eval suite in CI
- Log which prompt version produced each response ([14-production](../14-production/))

**Automatic prompt optimization** can help once you have a good eval and metric: e.g., DSPy compiles prompts and few-shot examples against a metric ([Khattab et al., 2023](https://arxiv.org/abs/2310.03714)); GEPA evolves prompts with reflective feedback ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)).

## Key resources

- ⭐ Anthropic, [Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview) and interactive [prompt engineering tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial)
- ⭐ OpenAI, [Prompt engineering guide](https://platform.openai.com/docs/guides/prompt-engineering) and model-specific prompting guides
- Google, [Gemini prompting strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies)
- Schulhoff et al., [The Prompt Report](https://arxiv.org/abs/2406.06608) (2024)
- Khattab et al., [DSPy](https://arxiv.org/abs/2310.03714) (2023)

## Check yourself

1. Rewrite "Summarize this document" into a prompt that would reliably produce what a specific user needs.
2. Why does explaining the *reason* for an instruction improve compliance?
3. Where should long documents go in a prompt, and why?
4. What's wrong with a system prompt that has 40 lines starting with "IMPORTANT:"?
5. How would you safely change a production prompt used by 100K users a day?
