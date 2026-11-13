"""
02_bpe_tokenizer.py: a byte-level Byte-Pair-Encoding tokenizer, trained from scratch.

Training: start from the 256 byte values, repeatedly merge the most frequent adjacent pair.
Encoding: split text with a pre-tokenization regex, then apply merges in the order they were learned.
Byte-level means any string (any language, emoji, code) can be encoded: there is no "unknown token".

The training corpus is this repository's own Markdown files.
Read alongside: 02-transformers/01-tokenization.md

Run:  python 02_bpe_tokenizer.py      (standard library only)
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

# A simplified GPT-2-style pre-tokenizer: contractions, words with a leading space, digit groups of up to 3,
# punctuation runs (including _), and whitespace. Merges never cross these boundaries.
# The final [\s\S] alternative guarantees every character is matched, so encoding is always lossless.
PRETOKENIZE = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+|[\s\S]""")


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        assert vocab_size >= 256
        # Work on unique pre-tokenized chunks with counts: much faster than the raw stream.
        chunk_counts = Counter(PRETOKENIZE.findall(text))
        words = {tuple(c.encode("utf-8")): n for c, n in chunk_counts.items()}
        for new_id in range(256, vocab_size):
            pair_counts: Counter = Counter()
            for ids, n in words.items():
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += n
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = {tuple(merge(list(ids), best, new_id)): n for ids, n in words.items()}

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in PRETOKENIZE.findall(text):
            ids = list(chunk.encode("utf-8"))
            while len(ids) >= 2:
                # apply the earliest-learned merge available in this chunk
                pair = min(set(zip(ids, ids[1:])), key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = merge(ids, pair, self.merges[pair])
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def show(self, text: str) -> str:
        def fmt(b: bytes) -> str:
            try:
                return b.decode("utf-8")
            except UnicodeDecodeError:          # a token holding part of a multi-byte character
                return f"<{b.hex()}>"
        return "|".join(fmt(self.vocab[i]) for i in self.encode(text))


def load_corpus() -> str:
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.rglob("*.md"))
    text = "\n".join(p.read_text(encoding="utf-8") for p in files)
    return text or "the cat sat on the mat. " * 200


if __name__ == "__main__":
    corpus = load_corpus()
    print(f"corpus: {len(corpus):,} characters, {len(corpus.encode('utf-8')):,} bytes")

    tok = BPETokenizer()
    tok.train(corpus, vocab_size=768)
    print(f"learned {len(tok.merges)} merges -> vocab size {len(tok.vocab)}")

    print("\nfirst 15 merges (most frequent pairs first):")
    for (a, b), new_id in list(tok.merges.items())[:15]:
        print(f"  {new_id}: {tok.vocab[a]!r} + {tok.vocab[b]!r} -> {tok.vocab[new_id]!r}")
    longest = sorted(tok.vocab.values(), key=len, reverse=True)[:10]
    print("\nlongest learned tokens:", [t.decode("utf-8", errors="replace") for t in longest])

    ids = tok.encode(corpus)
    print(f"\ncompression: {len(corpus.encode('utf-8')) / len(ids):.2f} bytes per token on the training corpus")

    samples = [
        "Attention is all you need.",
        "The transformer computes softmax(QK^T / sqrt(d_k)) V",
        "strawberry",
        "Tokenization in Hindi: नमस्ते दुनिया",
        "emoji ok: 🤖🚀",
    ]
    print("\nhow sample strings are split:")
    for s in samples:
        enc = tok.encode(s)
        assert tok.decode(enc) == s, "round trip must be lossless"
        shown = tok.show(s)
        print(f"  {len(enc):3d} tokens  {shown.encode('ascii', 'backslashreplace').decode()}")
    print("\nNote how rare scripts and emoji fall back to raw bytes (many tokens), while frequent English words"
          "\nfrom the corpus become single tokens. Round-trip encode/decode is lossless for every input.")
