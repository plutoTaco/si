# Data

> "Data is the most important ingredient." Every serious lab says this, and every open technical report shows it: architecture tweaks give single-digit-percent gains; data quality and mixture changes give much larger ones.

## 1. Where pretraining data comes from

| Source | Share (typical) | Notes |
|--------|-----------------|-------|
| Web crawl (Common Crawl and proprietary crawls) | Majority | Huge, noisy; needs heavy filtering |
| Code (GitHub, Stack Overflow) | 10–30%+ | Improves reasoning even for non-code tasks; license filtering ([The Stack v2](https://arxiv.org/abs/2402.19173)) |
| Math & science (arXiv, textbooks, math web) | Few % (upweighted) | [OpenWebMath](https://arxiv.org/abs/2310.06786), proof data |
| Books, encyclopedias | Small, high quality | Long-range coherence; heavy copyright constraints |
| Multilingual web | Varies | Quality filters often biased toward English |
| Synthetic data | Growing | Rephrased web, textbook-style, reasoning traces ([07-distillation](07-distillation-and-synthetic-data.md)) |
| Licensed / proprietary | Varies | News, forums, partnerships |

Open datasets to study: [The Pile](https://arxiv.org/abs/2101.00027) (2020), [RefinedWeb](https://arxiv.org/abs/2306.01116) (2023), [Dolma](https://arxiv.org/abs/2402.00159) (2024), [FineWeb & FineWeb-Edu](https://arxiv.org/abs/2406.17557) (2024), [DCLM](https://arxiv.org/abs/2406.11794) (2024), [RedPajama](https://arxiv.org/abs/2411.12372).

## 2. The processing pipeline

```mermaid
flowchart TD
    A["Raw crawl (WARC / HTML)"] --> B["Text extraction<br/>(trafilatura, resiliparse);<br/>strip boilerplate, menus, ads"]
    B --> C["Language identification<br/>(fastText LID)"]
    C --> D["Heuristic quality filters<br/>length, symbol ratio, repetition,<br/>stop-word presence, 'lorem ipsum'"]
    D --> E["Model-based quality filters<br/>classifier trained to spot 'educational'<br/>or 'reference-like' text"]
    E --> F["Deduplication<br/>exact (hash) + near-dup (MinHash LSH);<br/>URL, document, paragraph level"]
    F --> G["Safety & privacy<br/>PII redaction, toxicity/CSAM filters,<br/>opt-out & robots.txt compliance"]
    G --> H["Decontamination<br/>remove n-gram overlaps with eval benchmarks"]
    H --> I["Mixing & upsampling<br/>by domain / quality bucket"]
    I --> J["Tokenize → shuffle → shard"]
```

### Key steps in more detail

**Model-based quality filtering.** Train a small classifier (fastText or a small transformer) to separate "high quality" text (e.g., Wikipedia-referenced pages, or text an LLM rated as educational) from random web text, then keep the top fraction. FineWeb-Edu used Llama-3-70B annotations to train an "educational value" classifier; models trained on the filtered subset beat those trained on 10× more unfiltered data on knowledge and reasoning benchmarks. DCLM found a simple fastText classifier was the single highest-leverage intervention.

**Deduplication.** Web data is massively redundant. Duplicates waste compute, increase memorization (privacy and copyright risk), and hurt quality ([Lee et al., 2021](https://arxiv.org/abs/2107.06499)).
- *Exact*: hash documents or lines.
- *Near-duplicate*: **MinHash + locality-sensitive hashing** over n-gram shingles approximates Jaccard similarity at web scale.
- *Semantic*: cluster embeddings and remove near-identical meaning (SemDeDup).

**Decontamination.** Remove documents that contain benchmark test items (e.g., 13-gram overlap). Imperfect: paraphrases and translations slip through, which is why fresh, private evals matter ([13-evaluation](../13-evaluation/)).

## 3. Data mixtures

The proportion of each domain strongly affects capabilities. Approaches:
- **Heuristic / ablation-driven**: train small proxy models on candidate mixes; pick the best (most labs).
- **Learned mixtures**: DoReMi optimizes domain weights with a small proxy model ([Xie et al., 2023](https://arxiv.org/abs/2305.10429)); RegMix fits a regression from mixture to performance ([Liu et al., 2024](https://arxiv.org/abs/2407.01492)).
- **Scaling-law-based**: fit per-domain loss curves and allocate tokens.

Upsampling high-quality sources (multiple epochs of Wikipedia, books, math) while seeing web data ~once is standard.

## 4. Curriculum and annealing

Mixtures change over training:

```mermaid
flowchart LR
    E["Early: broad web-heavy mix,<br/>maximize diversity"] --> M["Middle: increase code/math/<br/>multilingual share"]
    M --> A["Annealing (last ~5–10%):<br/>LR → 0 on highest-quality data,<br/>reasoning traces, instruction-like data"]
    A --> L["Long-context phase:<br/>long documents, synthetic<br/>long-range tasks"]
```

Annealing on a small, high-quality set gives a disproportionate boost, and is also used as a cheap way to *evaluate* candidate datasets (Llama 3 report, §3.1.3).

## 5. Data for post-training

| Stage | Data | Where it comes from |
|-------|------|---------------------|
| SFT | (prompt, ideal response) pairs; multi-turn chats; tool-use traces | Human writers, expert annotators, strong-model generations filtered by humans/judges |
| Preference | (prompt, chosen, rejected) | Human raters comparing model outputs; AI feedback |
| RL | Prompts + verifiers/rubrics/environments | Math problems with answers, coding problems with tests, tasks in sandboxed environments |

Lessons from open recipes ([LIMA](https://arxiv.org/abs/2305.11206), [Tülu 3](https://arxiv.org/abs/2411.15124)):
- **Quality and diversity beat volume** for SFT: 1,000 carefully curated examples can produce a strong chat model from a good base.
- Prompts should **cover the real distribution** of what users ask; skill gaps in data become skill gaps in the model.
- Decontaminate post-training data too.

## 6. Legal, ethical and practical issues

- **Copyright and licensing**: ongoing litigation and regulation worldwide; respect licenses, robots.txt and opt-outs; keep provenance records.
- **PII and memorization**: models can regurgitate training data ([Carlini et al., 2020](https://arxiv.org/abs/2012.07805)). Dedup and PII filtering reduce risk.
- **Bias**: quality classifiers can encode demographic and dialect biases ("quality" ≈ "looks like Wikipedia").
- **Data poisoning**: a small number of malicious documents can implant backdoors. Research suggests the number needed can stay roughly constant as models scale ([Souly et al., 2025](https://arxiv.org/abs/2510.07192)).

## Key resources

- ⭐ Penedo et al., [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) (2024) + [blog](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)
- ⭐ Li et al., [DataComp-LM (DCLM)](https://arxiv.org/abs/2406.11794) (2024)
- Soldaini et al., [Dolma](https://arxiv.org/abs/2402.00159) (2024)
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (2021)
- Longpre et al., [A Pretrainer's Guide to Training Data](https://arxiv.org/abs/2305.13169) (2023)
- Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) (2023)

## Check yourself

1. Sketch a web-data pipeline from raw HTML to training shards.
2. How does MinHash LSH detect near-duplicate documents at web scale?
3. Why does a quality classifier trained on "educational" text improve downstream benchmarks so much?
4. What is annealing and why does high-quality data at the end of training matter more?
5. Why does decontamination by n-gram overlap not fully solve benchmark contamination?
