# slm-125m-sft

Supervised fine-tuning of a from-scratch 125M model (see [slm-125m-pretraining](https://github.com/roshith2003/slm-125m-pretraining)) for grounded question answering and summarization over legal and financial passages.

## Pipeline

1. **Build the dataset** (`sft_app.py`, `sft_prompts.py`)
   - Sample passages from the pretraining corpus.
   - An LLM writes QA and summary items for each passage, and an LLM judge grades each item against it.
   - Filter by judge score, evidence and length, then remove near-duplicates with embeddings.
   - Split train and val by passage: **13,809 examples** (13,128 train / 681 val).
2. **Fine-tune** (`sft_train_app.py`, `own_sft_app.py`)
   - Full fine-tuning on 1×H100. The loss is computed on assistant tokens only.
   - AdamW with warmup + cosine, and the best-validation checkpoint is kept.
   - Each run tracks both the SFT validation perplexity and the pretraining-validation perplexity, which shows how much the model forgets.

## LR sweep (2 epochs each; full numbers in `own_sft_sweep.json`)

| LR | SFT val ppl (base 10.82) | Pretraining ppl (base 10.08) |
|---|---|---|
| 2e-5 | 3.92 | 12.61 |
| **5e-5** | **3.86** | 14.89 |
| 1e-4 | 4.00 | 18.85 |

All of these lowered the SFT validation perplexity by about 2.8×. Higher learning rates traded away more pretraining knowledge. At 5e-5 the best checkpoint came at the end of epoch 1. Training it for 4 epochs, or continuing it at 2e-5 for 5 more, only overfit this 13K-example set.

## Run

Needs a Modal account and Modal secrets, with no keys stored in the code: `huggingface-token` (HF_TOKEN), plus `GEMINI_API_KEY` and `openai-secret` for dataset generation.

```bash
modal run sft_app.py::<step>            # fetch_tokenizer, sample, generate, judge, finalize, tokenize
modal run own_sft_app.py::prepare
modal run own_sft_app.py::sweep
```
