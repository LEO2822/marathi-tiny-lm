# marathi-tiny-lm

Tiny Marathi GPTs trained from scratch in MLX on one MacBook (Apple M4 Max, 36 GB).
The models are identical except for the tokenizer:

- A, `bpe`: standard BPE. The smallest unit is one Unicode codepoint.
- B, `akshara`: akshara-aware BPE. The smallest unit is one akshara (written syllable), so a token
  boundary does not fall inside a common akshara such as क्ष, ज्ञ or ष्ट्र. 3,000 aksharas are kept whole.
- C, `akshara_v2`: the same idea with a smaller list of 1,000 aksharas, Devanagari only. It was added
  after the first A vs B run to test whether a smaller list costs fewer tokens.

The question: does keeping aksharas whole help a small Marathi language model?

Trained weights: [huggingface.co/theemky/marathi-tiny-lm](https://huggingface.co/theemky/marathi-tiny-lm).

## The idea in one example

A standard BPE tokenizer can end a token in the middle of an akshara. The next token then starts
with a vowel sign that means nothing on its own:

```
A, standard BPE:  महाराष्ट्र | ातील |  क्षेत्रात |  शास्त्रज्ञ | ांनी |  संशोधन |  केले
C, akshara BPE:   महाराष्ट्रा | तील |  क्षेत्रात |  शास्त्रज्ञां | नी |  संशोधन |  केले
```

A cuts `ष्ट्रा` into `ष्ट्र` + `ा` and `ज्ञां` into `ज्ञ` + `ां`. C keeps both whole. Both use 7 tokens.

Model C continuing the prompt `महाराष्ट्र हे भारतातील` (temperature 0.8):

> महाराष्ट्र हे भारतातील सर्वात पहिले कुटुंब आहे. या काळात अनेक व्यक्ती या क्षेत्रावर आपले वर्चस्व
> निर्माण करतात. भारतात जन्मलेल्या किंवा जन्मलेल्या व्यक्तींचे प्रमाण जास्त आहे.

The Marathi is fluent and well formed. The facts are made up: this is a 34 M-parameter model.

## Results

Short answer: yes, a little, in one training run per model. C predicts text 0.4% better than A and cuts about 8 times fewer
aksharas. B cuts almost no aksharas, but its prediction gain is only 0.1%.

| metric | A: standard BPE | B: akshara BPE | C: akshara BPE v2 |
|---|---|---|---|
| Test BPC, full test set (lower is better) | 1.2369 | 1.2354 | **1.2318** |
| Test BPC, decontaminated test set | 1.2513 | 1.2499 | **1.2464** |
| C or B minus A, decontaminated, 95% CI | | -0.0014 [-0.0022, -0.0007] | -0.0049 [-0.0057, -0.0042] |
| Tokens per character (test) | **0.2291** | 0.2354 | 0.2310 |
| Broken-akshara rate, tokenizer (test) | 6.690% | **0.083%** | 0.849% |
| Malformed aksharas per 10k, temp 0.8, top-k 50 | 0.90 | 1.11 | 0.68 |
| Malformed aksharas per 10k, temp 1.0, no top-k | 6.96 | **2.66** | 4.53 |
| Training characters seen (est.) | 1310M | 1274M | 1299M |
| Training time (h) | 2.78 | 3.28 | 3.04 |

Human test text has 3.03 malformed aksharas per 10k (0.03%; Marathi news text has typos such as
`पाे` for `पो`).

![validation BPC curves](results/curves.png)

What the numbers say:

1. All three models end within 0.005 BPC of each other. The tokenizer is a small effect at this
   size.
2. C beats A by 0.0049 BPC on the decontaminated test set. The 95% interval (bootstrap over test
   documents) is [-0.0057, -0.0042], so the gain is not test-set noise. C was ahead at every
   validation point from step 2,000 on. Training luck is not covered: each model was trained once.
3. The gain sits where BPE cuts aksharas. On words where A cuts an akshara, C is 1.4% better and B
   is 2.3% better. On words never seen in a 100 M-character slice of the training text, C is 0.8%
   better and B is 1.6% better.
4. B pays for this elsewhere. Its 3,000-entry list takes vocabulary slots from whole words, it needs
   2.8% more tokens per character, and it is worse on very rare aksharas (+6.7%) and on whitespace
   and end-of-document tokens (+56% bits there, C +15%). On the words themselves B and C are about
   equal (both 0.5% better than A), so most of C's lead over B comes from whitespace and
   end-of-document tokens, not from better words.
5. At normal sampling settings (temperature 0.8, top-k 50), all three models write malformed
   aksharas at a rate below human text, and no model differs from A (every interval includes zero). At temperature 1.0 with no top-k, A writes 7.0 per 10k, more
   than human text, while B (2.7) and C (4.5) stay closer to it.

Full tables: [results/summary.md](results/summary.md) (per-word buckets with confidence intervals and
sampled examples), [results/samples.md](results/samples.md) (text from each model).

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

All tokenizers use the Hugging Face `tokenizers` BPE trainer with the same settings: vocabulary
16,384, the same 300 M-character training sample, the same GPT-style pre-tokenizer (a word keeps one
leading space), an `<eos>` token, and 256 byte-fallback tokens so any text round-trips exactly.

For B, the 3,000 most frequent multi-codepoint aksharas (99.96% of all akshara occurrences) are each
mapped to one Private Use Area symbol before BPE training and encoding, and mapped back on decode.
BPE cannot split a single symbol, so these aksharas stay whole. Rarer aksharas fall back to codepoints
and can still be split; that rate is measured, not assumed to be zero.

C works the same way with the 1,000 most frequent aksharas whose first codepoint is a Devanagari
consonant or independent vowel. This drops entries such as a space plus a vowel sign. The list covers
98.9% of multi-codepoint akshara occurrences. A sweep on validation text chose 1,000:

| list size | tokens per character | broken-akshara rate |
|---|---|---|
| none (A) | 0.2294 | 6.61% |
| 500 | 0.2309 | 1.64% |
| 1,000 (C) | 0.2315 | 0.89% |
| 2,000 | 0.2332 | 0.23% |
| 3,000 (B, no Devanagari filter) | 0.2359 | 0.09% |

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

All models get the same number of training tokens (same compute). B needs about 2.8% more tokens for
the same text, so it sees about 2.8% less text (C: about 0.8% less). The curves plot both views.

## Metrics

- Bits per character (BPC): total model loss in bits over the test text, divided by the number of
  codepoints. It does not depend on the tokenizer, so all models compare directly. Every test token is
  scored exactly once with sliding windows (stride 256), and the EOS after each document is scored too.
  Before scoring, the eval asserts `decode(encode(doc)) == doc` for every test document.
- Broken-akshara rate (tokenizer): share of multi-codepoint aksharas in the test text that a token
  boundary cuts.
- Malformed-akshara rate (generation): share of aksharas in sampled text that break Devanagari rules,
  for example a vowel sign with no consonant (`ि` alone), a virama followed by a vowel sign, a repeated
  anusvara, or an invalid byte sequence (`�`). Every model gets the same 1,000 prompts (starts of
  decontaminated test documents), seeds and length (300 characters), at two sampling settings. Only
  generated text is scored. The real continuations of the same prompts give the human rate.
- Per-word BPC (`scripts/10_buckets.py`): each token's bits go to the word that holds its last
  character, so models compare on the same words. Words are grouped by type (has a conjunct, BPE cuts
  one of its aksharas, has a rare akshara, how often it appears in training). The 95% intervals come
  from 1,000 paired bootstrap resamples over test documents.

## Reproduce

```bash
uv sync
uv run scripts/01_download.py --sangraha-files 8   # downloads into data/ only
uv run scripts/02_clean.py
uv run scripts/03_train_tokenizers.py
uv run scripts/03_train_tokenizers.py --name akshara_v2 --cap 1000
uv run scripts/04_encode.py
uv run scripts/04_encode.py --name akshara_v2
scripts/run_all.sh                                  # trains A and B, evaluates, decontaminates, samples
scripts/run_v2.sh                                   # trains C, then buckets, sampling, results/summary.md
uv run pytest
```

Continue your own text with a trained model:

```bash
uv run scripts/07_sample.py --prompt "महाराष्ट्रातील शेतकरी" --n-chars 300 --tok akshara_v2
```

## Try the trained models without training

Needs a Mac with Apple Silicon (MLX).

```bash
git clone https://github.com/LEO2822/marathi-tiny-lm && cd marathi-tiny-lm
uv sync
uv run hf download theemky/marathi-tiny-lm --include "runs/*" --include "data/*" --local-dir .
uv run scripts/07_sample.py --prompt "महाराष्ट्रातील शेतकरी" --n-chars 300 --tok akshara_v2 --samples 1
```

`--tok` takes `bpe`, `akshara` or `akshara_v2`. `scripts/11_export.py` builds the uploaded folder.

MLX needs direct access to the Metal GPU. Everything downloaded or produced stays under `data/`,
`runs/` and `results/` inside this folder.

## Limitations

- One training run per model, one seed. The confidence intervals cover the choice of test text, not
  training luck. A gap of 0.005 BPC could shrink or grow with other seeds.
- C was designed after seeing the A vs B results, using validation data only. It was not chosen on
  the test set, but it is still a second attempt.
- One small model (34 M parameters) and one budget (300 M tokens). The effect may differ for larger
  models or longer training.
- Same tokens, not same text: B and C see slightly less text than A. The characters-seen numbers are
  estimates from the average tokens per character.
- The decontamination is strict. Shared boilerplate sentences also remove a test document.
- The cleaning filter counts vowel signs as Devanagari, so the 70% Devanagari share is slightly
  generous. B's list also holds some entries that start with a space or a vowel sign; C filters them.
- The models write fluent news-style Marathi but repeat themselves and invent facts. They prove the
  point; they are not useful assistants.
- Other apps shared the GPU during training, so the training times are not clean speed numbers.

## License

- Code: MIT, see [LICENSE](LICENSE).
- Model weights: CC-BY-SA-4.0, because part of the training text is Wikipedia (CC-BY-SA-4.0).
- Training data: [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) (CC-BY-4.0)
  and [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (CC-BY-SA-4.0).
  The data itself is not in this repo.
