# marathi-tiny-lm

Two tiny Marathi GPTs trained from scratch in MLX on one MacBook (Apple M4 Max, 36 GB).
The two models are identical except for the tokenizer:

- A, `bpe`: standard BPE. The smallest unit is one Unicode codepoint.
- B, `akshara`: akshara-aware BPE. The smallest unit is one akshara (written syllable), so a token
  boundary never falls inside a common akshara such as क्ष, ज्ञ or ष्ट्र.

The question: does keeping aksharas whole help a small Marathi language model?

## Results

<!-- RESULTS -->

## What an akshara is here

An akshara is one Unicode extended grapheme cluster, found with `regex.findall(r"\X", text)` after NFC
normalization. Since Unicode 15.1 (rule GB9c), conjuncts such as क्ष and ष्ट्र form one cluster:

```
महाराष्ट्र  ->  म | हा | रा | ष्ट्र
क्षत्रिय    ->  क्ष | त्रि | य
```

## Data

| Source | License | Used |
|---|---|---|
| [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) `verified/mar` | CC-BY-4.0 | 8 of 34 parquet files |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.mr` | CC-BY-SA-4.0 | all |

Cleaning (`scripts/02_clean.py`): NFC; HTML tags and wiki table lines removed; lines repeated 30 or
more times inside one source file removed (site boilerplate); documents under 200 characters or under
70% Devanagari removed; exact duplicates removed; split by a hash of the text.

| Split | Documents | Characters |
|---|---|---|
| train | 1,430,438 | 3.04 B |
| val | 1,464 | 3.19 M |
| test | 3,679 | 7.67 M |
| test, decontaminated | 3,149 | 6.67 M |

The decontaminated test set (`scripts/08_decontam.py`) drops every test document that shares any
64-character string with the training text (530 documents). Whole-document dedup misses a test
article that also appears inside a longer training article, and news sites often republish text.

## Tokenizers

Both tokenizers use the Hugging Face `tokenizers` BPE trainer with the same settings: vocabulary
16,384, the same 300 M-character training sample, the same GPT-style pre-tokenizer (a word keeps one
leading space), an `<eos>` token, and 256 byte-fallback tokens so any text round-trips exactly.

For B, the 3,000 most frequent multi-codepoint aksharas (99.96% of all akshara occurrences) are each
mapped to one Private Use Area symbol before BPE training and encoding, and mapped back on decode.
BPE cannot split a single symbol, so these aksharas stay whole. Rarer aksharas fall back to codepoints
and can still be split; that rate is measured, not assumed to be zero.

```
text ──NFC──> aksharas ──in inventory?──yes──> 1 PUA symbol ──┐
                              │                              ├──> BPE (16,384) ──> ids
                              └──no──> codepoints ───────────┘
```

## Model and training

| Setting | Value |
|---|---|
| Architecture | decoder-only GPT: RoPE, RMSNorm (pre-norm), SwiGLU, tied embeddings, no biases |
| Attention | `mx.fast.scaled_dot_product_attention`, causal |
| Size | d_model 512, 8 layers, 8 heads, context 512 tokens; 34.1 M parameters (25.7 M non-embedding) |
| Optimizer | AdamW (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| Schedule | lr 1e-3, 500 warmup steps, cosine decay to 1e-4 |
| Batch | 32 x 512 = 16,384 tokens per step |
| Budget | 300 M tokens (18,310 steps) per model, same seed and batch logic |
| Precision | fp32 weights and optimizer state, bf16 forward pass |

Both models get the same number of training tokens (same compute). B needs about 2.8% more tokens for
the same text, so it sees about 2.8% less text. The curves plot both views.

## Metrics

- Bits per character (BPC): total model loss in bits over the test text, divided by the number of
  codepoints. It does not depend on the tokenizer, so A and B compare directly. Every test token is
  scored exactly once with sliding windows (stride 256), and the EOS after each document is scored too.
  Before scoring, the eval asserts `decode(encode(doc)) == doc` for every test document.
- Broken-akshara rate (tokenizer): share of multi-codepoint aksharas in the test text that a token
  boundary cuts.
- Malformed-akshara rate (generation): share of aksharas in sampled text that break Devanagari rules,
  for example a vowel sign with no consonant (`ि` alone), a virama followed by a vowel sign, a repeated
  anusvara, or an invalid byte sequence (`�`). Both models use the same 10 prompts, temperature 0.8,
  top-k 50, seeds and length. Only generated text is scored. Human test text gives the floor.

## Reproduce

```bash
uv sync
uv run scripts/01_download.py --sangraha-files 8   # downloads into data/ only
uv run scripts/02_clean.py
uv run scripts/03_train_tokenizers.py
uv run scripts/04_encode.py
scripts/run_all.sh                                  # trains both models, evaluates, samples
uv run scripts/09_report.py                          # results/summary.md and results/curves.png
uv run pytest
```

MLX needs direct access to the Metal GPU. Everything downloaded or produced stays under `data/`,
`runs/` and `results/` inside this folder.

## Limitations

<!-- LIMITATIONS -->
