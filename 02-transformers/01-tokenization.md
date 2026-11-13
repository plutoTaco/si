# Tokenization

## 1. Intuition

Neural networks consume numbers, not text. A **tokenizer** maps text to a sequence of integer IDs from a fixed **vocabulary**, and back. It is the one part of an LLM that is *not* learned by gradient descent, and it causes a surprising number of model failures.

```
"Tokenization isn't trivial!"  →  ["Token", "ization", " isn", "'t", " trivial", "!"]  →  [3404, 2065, 3982, 956, 35073, 0]
                                                                                          (IDs illustrative)
```

## 2. The design space

| Granularity | Vocab size | Sequence length | Problems |
|-------------|-----------|-----------------|----------|
| Characters / bytes | 256 | Very long | Wastes context and compute; model must learn spelling |
| Words | 1M+ | Short | Out-of-vocabulary words; huge embedding table; no sharing between "run"/"running" |
| **Subwords** | 32K–256K | Medium | **The standard compromise** |

Subword tokenizers keep frequent words whole and break rare words into reusable pieces. Typical English compression is ~3.5–4.5 characters (≈ 0.75 words) per token.

## 3. Byte-Pair Encoding (BPE)

Originally a compression algorithm, adapted for NMT by [Sennrich et al. (2015)](https://arxiv.org/abs/1508.07909). **Training**:

```mermaid
flowchart TD
    A["Start: vocabulary = all 256 bytes<br/>corpus = sequences of byte IDs"] --> B["Count every adjacent pair of tokens"]
    B --> C["Merge the most frequent pair (a, b)<br/>into a new token ab, record merge rule"]
    C --> D{"Vocab size reached?"}
    D -- no --> B
    D -- yes --> E["Output: ordered list of merge rules"]
```

**Encoding** new text: split into bytes, then apply merges in the order they were learned.

**Byte-level BPE** (GPT-2 onward) starts from UTF-8 bytes rather than Unicode characters, so *any* string (any language, emoji, code, binary garbage) is representable and there is no "unknown token."

**Pre-tokenization:** before BPE, text is split by a regex (e.g., on whitespace, punctuation, digit runs) so merges never cross word boundaries in weird ways. GPT-4's tokenizer (`cl100k_base`) splits digits into groups of up to 3; some tokenizers (Llama 3, Qwen) split digits individually, which helps arithmetic.

> Build it: [`code/02_bpe_tokenizer.py`](../code/02_bpe_tokenizer.py) trains and applies a byte-level BPE in ~120 lines.

## 4. Other algorithms

- **WordPiece** (BERT): like BPE, but picks merges that maximize training-data likelihood.
- **Unigram LM** ([Kudo, 2018](https://arxiv.org/abs/1804.10959)): start with a big vocabulary and prune tokens that least reduce likelihood; supports sampling multiple segmentations (subword regularization).
- **SentencePiece** ([Kudo & Richardson, 2018](https://arxiv.org/abs/1808.06226)): a library implementing BPE/Unigram that treats the input as a raw stream (spaces become `▁`), language-agnostic. Used by Llama 1/2, T5, Gemma.
- **tiktoken**: OpenAI's fast BPE implementation; Llama 3 moved to a tiktoken-style 128K vocab.

## 5. Vocabulary size trade-offs

| Larger vocab | Smaller vocab |
|-------------|---------------|
| Shorter sequences → more text per context window, faster inference | Longer sequences |
| Bigger embedding + LM-head matrices ($V \times d$ each) | Smaller matrices |
| Rare tokens get few training updates ("under-trained tokens") | Each token is well trained |
| Better multilingual coverage | Non-English text fragments badly |

Trend: vocabularies grew from 32K (Llama 2) to 128K–256K (Llama 3, Qwen, Gemma) for multilingual efficiency.

## 6. Special tokens and chat templates

Tokenizers reserve IDs for control tokens: `<|begin_of_text|>`, `<|end_of_text|>`, `<|im_start|>`, `<|im_end|>`, tool-call delimiters, and so on. A **chat template** serializes a conversation into one token sequence:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
4<|im_end|>
```

Using the wrong template for a model silently degrades it. Special tokens are also a **security boundary**: if user text can inject them, a user can forge system or tool messages. Production tokenizers refuse to encode special tokens from untrusted text.

## 7. Tokenization-caused failures

Many "LLMs are dumb" examples are tokenizer artifacts:
- **Spelling and counting letters** ("how many r's in strawberry"): the model sees `straw|berry`, not letters.
- **Arithmetic**: inconsistent digit chunking (`1234` vs `12|34`) makes place value hard to learn.
- **Non-English cost**: the same sentence can take 2–5× more tokens in Hindi or Burmese than in English. That is more cost and less effective context ([Petrov et al., 2023](https://arxiv.org/abs/2305.15425)).
- **Glitch tokens**: tokens present in the tokenizer's training data but almost absent in the model's (e.g., `SolidGoldMagikarp`) get nearly untrained embeddings and produce bizarre behavior.
- **Whitespace sensitivity**: `" hello"` and `"hello"` are different tokens; trailing spaces in prompts change outputs.
- **Code**: indentation handling matters a lot; good code tokenizers merge runs of spaces.

## 8. Beyond tokenizers

Research on removing tokenization altogether: byte-level models with learned dynamic patching, e.g. the **Byte Latent Transformer** ([Pagnoni et al., 2024](https://arxiv.org/abs/2412.09871)), which groups bytes into variable-length patches by entropy. Tokenizer-free models remain an active research direction as of 2026, but production models still use BPE.

## Key resources

- ⭐ Karpathy, [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) and [minbpe](https://github.com/karpathy/minbpe)
- ⭐ Sennrich, Haddow & Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2015)
- Kudo & Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226) (2018)
- Hugging Face, [Tokenizers summary](https://huggingface.co/docs/transformers/tokenizer_summary)
- [tiktokenizer](https://tiktokenizer.vercel.app/): see how real tokenizers split your text

## Check yourself

1. Walk through three BPE merge steps on the string `"aaabdaaabac"`.
2. Why does byte-level BPE never produce an unknown token?
3. What does increasing vocabulary size cost, and what does it buy?
4. Why do LLMs struggle to count letters in a word?
5. Why must production systems prevent user input from being encoded as special tokens?
