# marathi-tiny-lm design

Two tiny Marathi GPTs trained from scratch in MLX on one M4 Max (36 GB).
Same data, same architecture, same token budget, same seed. Only the tokenizer differs.

- A `bpe`: standard BPE. Base units are Unicode codepoints.
- B `akshara`: akshara-aware BPE. Base units are aksharas, so no token boundary falls inside an akshara.

Both tokenizers use the HF `tokenizers` BPE trainer with identical settings (vocab size, pre-tokenizer,
special tokens, normalizer). The only variable is the base unit. This isolates the effect of the akshara constraint.

## Definitions

- Akshara: one Unicode extended grapheme cluster, `regex.findall(r"\X", text)` with the `regex` package
  (Unicode 15.1+ rule GB9c keeps conjuncts such as क्ष, ज्ञ, ष्ट्र in one cluster). All text is NFC first.
- Bits per character (BPC): total model NLL in bits over the test text divided by the number of
  Unicode codepoints of that NFC test text. It does not depend on the tokenizer, so A and B compare directly.
- Broken-akshara rate (tokenizer): share of multi-codepoint aksharas in the test text that a token boundary cuts.
- Malformed-akshara rate (generation): share of aksharas in sampled text that are orthographically invalid
  (for example a dependent vowel sign or virama with no base consonant, or a stray nukta).

## Layout

```
data/            all downloads and artifacts (git-ignored). Nothing outside the project folder.
  hf_cache/      HF_HOME / HF_HUB_CACHE point here
  raw/           downloaded parquet files
  clean/         train.txt, val.txt, test.txt (NFC, documents separated by one blank line "\n\n")
  tokenizers/    bpe/ and akshara/ (tokenizer.json + meta.json)
  tokens/        {bpe,akshara}/{train,val,test}.bin  (uint16 token ids, EOS between documents)
runs/            {bpe,akshara}/ checkpoints, config.json, log.jsonl  (git-ignored except small json)
results/         metrics json, samples, plots for the README
src/marathi_tiny_lm/
  akshara.py     aksharas(), broken_akshara_rate(), malformed_akshara_rate()
  tok.py         Tok wrapper: load(name), encode, decode, encode_with_spans, vocab_size, eos_id
  model.py       GPT: RoPE, RMSNorm, SwiGLU, tied embeddings, mx.fast.scaled_dot_product_attention
scripts/         numbered CLI scripts, run as `uv run scripts/NN_name.py ...`
  01_download.py 02_clean.py 03_train_tokenizers.py 04_encode.py 05_train.py 06_eval.py 07_sample.py
tests/           pytest
```

## Interfaces

```python
# akshara.py
def aksharas(text: str) -> list[str]
def broken_akshara_rate(text: str, spans: list[tuple[int, int]]) -> dict   # spans = token char spans in `text`
def malformed_akshara_rate(text: str) -> dict

# tok.py
class Tok:
    @classmethod
    def load(cls, name: str) -> "Tok"               # name in {"bpe", "akshara"}, reads data/tokenizers/<name>
    vocab_size: int
    eos_id: int
    def encode(self, text: str) -> list[int]
    def decode(self, ids: list[int]) -> str          # decode(encode(t)) == NFC(t) for clean text
    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]  # spans index the input text
```

Token files: `np.uint16` flat arrays (vocab must be <= 65535), documents joined with `eos_id`.

## Measured facts (Sangraha data-0, 380M chars, NFC)

- 19,336 unique aksharas; 42% of akshara occurrences are multi-codepoint.
- Top 1,000 aksharas cover 99.32%, top 2,000 cover 99.89%, top 3,000 cover 99.96%. Freq >= 50: 3,326 aksharas.
- Corpus: Wikipedia mr 94k docs (some contain HTML/wiki markup). Sangraha verified/mar: 34 parquet files,
  columns doc_id, text, type; ~175k docs and ~380M chars per file.

## Experiment rules (hard requirements)

1. Vocab size 16384 for both. Both lossless: `decode(encode(t)) == t` for every test document and zero unk
   tokens. `06_eval.py` asserts this before computing BPC (an unk would give free bits).
2. B's base inventory: the most frequent aksharas in the train split (cap about 3,000, chosen by frequency
   threshold; recorded in meta.json). Aksharas outside the inventory fall back to their codepoints and may be
   split. B's broken-akshara rate is measured on test, never assumed to be 0.
3. The akshara unit must stay atomic through normalizer, pre-tokenizer and trainer. If placeholder symbols
   (e.g. Private Use Area codepoints) are used, assert the corpus contains none of them. A test checks that
   no B token boundary falls inside an in-inventory akshara.
4. Dedupe documents before splitting train/val/test. Tokenizers train on the train split only.
5. BPC scoring: every test token scored exactly once, with sliding overlapping windows so each scored token
   has context (stride < context length). EOS between documents is scored the same way in both runs and its
   bits count toward the total; characters counted are the document codepoints (EOS adds no characters).
6. Same token budget, same seed, same batch order logic for A and B. Training logs cumulative characters seen
   at each eval, so the README can plot BPC vs tokens and vs characters.
7. Malformed-akshara rate is also computed on the human test text (the floor). Both models are sampled with
   the same prompts, temperature, top-k and character count.
8. `05_train.py` is resumable: checkpoints hold weights, optimizer state and step; batch order and LR come
   from the global step. `--max-minutes` stops cleanly after saving, so long runs go in chunks under 2 h.

## Runtime notes

- MLX needs the Metal GPU. Inside the agent sandbox it fails with "No Metal device available",
  so MLX commands must run outside the sandbox.
- Python deps only via `uv add` / `uv add --dev`. Run scripts with `uv run scripts/x.py`.
- Lint: `uv run ruff check . && uv run ruff format .`
