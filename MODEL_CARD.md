---
language:
- mr
license: cc-by-sa-4.0
library_name: mlx
pipeline_tag: text-generation
tags:
- marathi
- devanagari
- tokenizer
- gpt
- mlx
datasets:
- ai4bharat/sangraha
- wikimedia/wikipedia
---

# marathi-tiny-lm

Three tiny Marathi GPTs (34 M parameters each), trained from scratch in MLX on one MacBook.
They are identical except for the tokenizer. The experiment asks: does a tokenizer that keeps
aksharas (written syllables such as क्ष, ज्ञ, ष्ट्र) whole help a small Marathi language model?

Code, method and full results: [github.com/LEO2822/marathi-tiny-lm](https://github.com/LEO2822/marathi-tiny-lm).

## Models in this repo

| folder | tokenizer | test BPC, decontaminated (lower is better) | broken-akshara rate |
|---|---|---|---|
| `runs/bpe` | A: standard BPE | 1.2513 | 6.69% |
| `runs/akshara` | B: akshara BPE, 3,000 aksharas kept whole | 1.2499 | 0.08% |
| `runs/akshara_v2` | C: akshara BPE, 1,000 Devanagari aksharas kept whole | **1.2464** | 0.85% |

- BPC is bits per character. It does not depend on the tokenizer, so the three models compare
  directly.
- C minus A: -0.0049 BPC, 95% interval [-0.0057, -0.0042], from a bootstrap over test documents.
- Broken-akshara rate is the share of multi-codepoint aksharas that a token boundary cuts.
- Each model was trained once (one seed), so training luck is not in the interval.

Use `akshara_v2` (C) unless you want to compare tokenizers.

## How to use

The weights are MLX safetensors for the model code in the GitHub repo. They need a Mac with Apple
Silicon. They do not load with `transformers`.

```bash
git clone https://github.com/LEO2822/marathi-tiny-lm && cd marathi-tiny-lm
uv sync
uv run hf download theemky/marathi-tiny-lm --include "runs/*" --include "data/*" --local-dir .
uv run scripts/07_sample.py --prompt "महाराष्ट्रातील शेतकरी" --n-chars 300 --tok akshara_v2 --samples 1
```

Each `runs/<name>/` folder holds `config.json` and `ckpt.safetensors` (float32 weights, no optimizer
state). Each `data/tokenizers/<name>/` folder holds the Hugging Face `tokenizers` file and the
akshara list.

## Model details

| Setting | Value |
|---|---|
| Architecture | decoder-only GPT: RoPE, RMSNorm (pre-norm), SwiGLU, tied embeddings, no biases |
| Size | d_model 512, 8 layers, 8 heads; 34.1 M parameters (25.7 M non-embedding) |
| Context | 512 tokens (about 2,200 Marathi characters) |
| Vocabulary | 16,384 BPE tokens, 256 byte-fallback tokens, `<eos>` |
| Training | 300 M tokens (18,310 steps of 32 x 512), AdamW, lr 1e-3 cosine to 1e-4, bf16 forward pass |
| Hardware | Apple M4 Max (36 GB), about 3 hours per model |

## Training data

- [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) `verified/mar`, 8 of 34
  files (CC-BY-4.0).
- [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.mr`
  (CC-BY-SA-4.0).

After cleaning and exact deduplication: 1.43 M documents, 3.04 B characters. The text is mostly news
and encyclopedia articles.

## Intended use and limits

- Research and teaching: tokenizer comparisons, Marathi text generation demos.
- It continues text. It does not follow instructions or answer questions.
- It writes fluent news-style Marathi but repeats itself and makes up facts. Do not use its output as
  information.
- It can repeat biases and errors from web news text.

## License

The weights are CC-BY-SA-4.0 because part of the training text is Wikipedia (CC-BY-SA-4.0). The code
on GitHub is MIT.
