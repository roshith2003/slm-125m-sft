"""Phase 2 of fine-tuning: full SFT of thesreedath/slm-125m-base on the tokenized QA/summary set.

Data (built by sft_app.py, on the `slm-125m` volume):
  /data/sft/tokenized/{train,val}_{ids,mask,offsets}.npy   (ids uint16, mask 1 = loss token)
Output:
  /data/sft/model/best    (lowest val loss)   /data/sft/model/final   + metrics.jsonl

Usage (from D:\\SLM):
  .venv\\Scripts\\modal.exe run --detach sft_train_app.py::train
"""

from __future__ import annotations

import modal

import config

app = modal.App(f"{config.PROJECT}-sft-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4",
                 "huggingface_hub==0.26.2", "safetensors==0.4.5", "tokenizers==0.20.3")
    .add_local_python_source("config")
)
volume = modal.Volume.from_name(config.VOLUME_NAME)
VOLUMES = {config.DATA_ROOT: volume}

BASE_REPO = "thesreedath/slm-125m-base"
SFT_DIR = f"{config.DATA_ROOT}/sft"
TOK_DIR = f"{SFT_DIR}/tokenizer"
DATA_DIR = f"{SFT_DIR}/tokenized"
BASE_DIR = f"{SFT_DIR}/base_model"
OUT_DIR = f"{SFT_DIR}/model"
GPU = "H100"
GPU_USD_PER_HOUR = 3.95
SPECIAL = {"bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2}   # from tokenizer.json


def _load_split(split: str):
    import numpy as np
    ids = np.load(f"{DATA_DIR}/{split}_ids.npy")
    mask = np.load(f"{DATA_DIR}/{split}_mask.npy")
    off = np.load(f"{DATA_DIR}/{split}_offsets.npy")
    return ids, mask, off


def _batch(ids, mask, off, idx, dev):
    """Right-pad a list of examples; labels = -100 on prompt and padding."""
    import torch
    seqs = [(ids[off[i]:off[i + 1]], mask[off[i]:off[i + 1]]) for i in idx]
    T = max(len(s) for s, _ in seqs)
    x = torch.full((len(seqs), T), SPECIAL["pad_token_id"], dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for r, (s, m) in enumerate(seqs):
        s_t = torch.from_numpy(s.astype("int64"))
        x[r, :len(s)] = s_t
        att[r, :len(s)] = 1
        y[r, :len(s)] = torch.where(torch.from_numpy(m.astype(bool)), s_t, torch.tensor(-100))
    return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), att.to(dev, non_blocking=True)


def _prompt_ids(tok, system: str, user: str) -> list[int]:
    sid = {t: tok.token_to_id(t) for t in ("<|bos|>", "<|system|>", "<|user|>", "<|assistant|>")}
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    return ([sid["<|bos|>"], sid["<|system|>"]] + enc(system + "\n") + [sid["<|user|>"]]
            + enc(user + "\n") + [sid["<|assistant|>"]])


@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=3 * 3600, cpu=8.0, memory=32768)
def train_remote(epochs: int = 3, lr: float = 5e-5, batch_size: int = 32, warmup_frac: float = 0.03,
                 weight_decay: float = 0.01, eval_every: int = 100, n_samples: int = 6) -> dict:
    import json
    import math
    import os
    import random
    import shutil
    import time

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    torch.manual_seed(1337)
    random.seed(1337)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    snapshot_download(BASE_REPO, local_dir=BASE_DIR)
    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    for k, v in SPECIAL.items():                     # base config has bos=1/eos=2 (wrong for this tokenizer)
        setattr(model.config, k, v)
        setattr(model.generation_config, k, v)
    model.config.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    tok = Tokenizer.from_file(f"{TOK_DIR}/tokenizer.json")

    tr, va = _load_split("train"), _load_split("val")
    n_tr, n_va = len(tr[2]) - 1, len(va[2]) - 1
    steps_per_epoch = math.ceil(n_tr / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(total_steps * warmup_frac))
    print(f"params={n_params:,} train={n_tr} val={n_va} steps={total_steps} "
          f"(warmup {warmup}) lr={lr} bs={batch_size}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        order = np.argsort([va[2][i + 1] - va[2][i] for i in range(n_va)])   # length-sorted, less padding
        for b in range(0, n_va, 64):
            x, y, att = _batch(*va, order[b:b + 64], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=att).logits
            l = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                  y[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
            tot_loss += l.item()
            tot_tok += (y[:, 1:] != -100).sum().item()
        model.train()
        return tot_loss / max(1, tot_tok)

    def save(path):
        if os.path.exists(path):
            shutil.rmtree(path)
        model.config.use_cache = True
        model.save_pretrained(path, safe_serialization=True)
        model.config.use_cache = False
        for f in ("tokenizer.json", "special_tokens_map.json"):
            shutil.copy(f"{TOK_DIR}/{f}", f"{path}/{f}")
        tc = json.load(open(f"{TOK_DIR}/tokenizer_config.json"))
        tc["chat_template"] = open(f"{DATA_DIR}/chat_template.jinja").read()
        json.dump(tc, open(f"{path}/tokenizer_config.json", "w"), indent=2)

    @torch.no_grad()
    def samples(tag: str) -> list[dict]:
        model.eval()
        model.config.use_cache = True
        rows = [json.loads(l) for l in open(f"{SFT_DIR}/final/val.jsonl", encoding="utf-8")]
        rng = random.Random(7)
        by_task: dict[str, list] = {}
        for r in rows:
            by_task.setdefault(r["task"], []).append(r)
        pick = [x for t in ("qa", "summary", "unanswerable") for x in rng.sample(by_task.get(t, []), min(2, len(by_task.get(t, []))))][:n_samples]
        out = []
        for r in pick:
            m = {x["role"]: x["content"] for x in r["messages"]}
            ids = torch.tensor([_prompt_ids(tok, m["system"], m["user"])], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=200,
                                   do_sample=False, repetition_penalty=1.1,
                                   eos_token_id=SPECIAL["eos_token_id"], pad_token_id=SPECIAL["pad_token_id"])
            text = tok.decode(g[0, ids.shape[1]:].tolist(), skip_special_tokens=True).strip()
            q = m["user"].split("Question:")[-1].strip() if r["task"] != "summary" else m["user"].split("\n")[0]
            out.append({"task": r["task"], "question": q[:300], "reference": m["assistant"], tag: text})
        model.config.use_cache = False
        model.train()
        return out

    base_samples = samples("base_model")
    base_val = evaluate()
    print(f"[eval] step 0 (base model) val_loss={base_val:.4f}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    mlog = open(f"{OUT_DIR}/metrics.jsonl", "w")
    mlog.write(json.dumps({"step": 0, "val_loss": base_val}) + "\n")
    best, best_step, step = float("inf"), 0, 0
    tokens_seen = loss_tokens_seen = 0
    model.train()
    t_train = time.time()
    for ep in range(epochs):
        order = list(range(n_tr))
        random.shuffle(order)
        for b in range(0, n_tr, batch_size):
            x, y, att = _batch(*tr, order[b:b + batch_size], dev)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=att).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                     y[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += int(att.sum())
            loss_tokens_seen += int((y != -100).sum())
            if step % 20 == 0:
                el = time.time() - t_train
                print(f"[train] ep {ep + 1} step {step}/{total_steps} loss={loss.item():.4f} "
                      f"gnorm={gn.item():.2f} lr={lr_at(step):.2e} tok/s={tokens_seen / el:,.0f}", flush=True)
            if step % eval_every == 0 or step == total_steps or b + batch_size >= n_tr:
                vl = evaluate()
                rec = {"step": step, "epoch": ep + 1, "train_loss": loss.item(), "val_loss": vl,
                       "tokens_seen": tokens_seen, "elapsed_s": round(time.time() - t0)}
                mlog.write(json.dumps(rec) + "\n")
                mlog.flush()
                tag = ""
                if vl < best:
                    best, best_step = vl, step
                    save(f"{OUT_DIR}/best")
                    tag = " (new best, saved)"
                print(f"[eval] step {step} val_loss={vl:.4f}{tag}", flush=True)
    train_s = time.time() - t_train
    save(f"{OUT_DIR}/final")
    # reload best weights for the qualitative samples
    model.load_state_dict(AutoModelForCausalLM.from_pretrained(f"{OUT_DIR}/best").state_dict())
    model.to(dev)
    sft_samples = samples("fine_tuned")
    for a, b in zip(base_samples, sft_samples):
        print("=" * 90, f"\n[{a['task']}] {a['question']}\nREFERENCE : {a['reference']}\n"
              f"BASE      : {a['base_model'][:400]}\nFINE-TUNED: {b['fine_tuned']}", flush=True)
    wall = time.time() - t0
    rep = {"gpu": f"1x {GPU}", "params": n_params, "epochs": epochs, "steps": total_steps,
           "tokens_processed": tokens_seen, "loss_tokens": loss_tokens_seen,
           "base_val_loss": round(base_val, 4), "best_val_loss": round(best, 4), "best_step": best_step,
           "train_minutes": round(train_s / 60, 2), "wall_minutes": round(wall / 60, 2),
           "est_gpu_cost_usd": round(wall / 3600 * GPU_USD_PER_HOUR, 3)}
    json.dump({"report": rep, "samples": [{**a, **b} for a, b in zip(base_samples, sft_samples)]},
              open(f"{OUT_DIR}/report.json", "w"), indent=2, ensure_ascii=False)
    mlog.close()
    volume.commit()
    print("REPORT", json.dumps(rep, indent=2), flush=True)
    return rep


@app.local_entrypoint()
def train(epochs: int = 3, lr: float = 5e-5, batch_size: int = 32):
    train_remote.remote(epochs, lr, batch_size)


SFT_REPO = "roshith07/slm-125m-sft"

CARD = """---
license: other
license_name: same-as-base-model
license_link: https://huggingface.co/thesreedath/slm-125m-base
language: en
base_model: thesreedath/slm-125m-base
tags: [llama, sft, legal, finance, question-answering, summarization, small-language-model]
pipeline_tag: text-generation
---

# slm-125m-sft

A 125.8M-parameter Llama-architecture model, fully fine-tuned from
[thesreedath/slm-125m-base](https://huggingface.co/thesreedath/slm-125m-base) for **grounded
question answering and summarization** over legal and financial text (US court opinions, SEC
filings, educational web pages). It answers only from the passage it is given and says when the
passage does not contain the answer.

## Prompt format

```
<|bos|><|system|>{{system}}\\n<|user|>Context:\\n{{passage}}\\n\\nQuestion: {{question}}\\n<|assistant|>
```
For summaries the user turn is `{{instruction}}\\n\\n{{passage}}`. The model ends its answer with
`<|eos|>` (id 1). Trained system prompt:
"You are a careful legal and financial assistant. Use only the information in the provided text.
If the text does not contain the answer, say so."

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
msgs = [{{"role": "system", "content": "You are a careful legal and financial assistant. Use only the information in the provided text. If the text does not contain the answer, say so."}},
        {{"role": "user", "content": "Context:\\n<passage>\\n\\nQuestion: <question>"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=200, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Training data

13,809 synthetic examples (train 13,128 / val 681, split by passage) generated from 3,500 passages
of the pretraining corpus (40% case law, 40% SEC, 20% FineWeb-Edu):
9,726 grounded QA (10 question types, 3 difficulties), 3,000 summaries (5 formats),
1,083 "not in the text" questions. Generated by gpt-4o-mini / Gemini flash-lite, filtered by an
LLM judge (gpt-5-nano / Gemini) plus code checks (evidence-in-passage, format, cross-passage leak,
meta-references, exact and embedding near-duplicate removal).

## Training

Full fine-tune, 1x H100, bf16 autocast, AdamW (lr 5e-5, cosine to 10%, 3% warmup, wd 0.01),
batch 32 sequences, 3 epochs = 1,233 steps, {tokens:,} tokens processed
({loss_tokens:,} loss tokens; loss on assistant tokens only), {minutes} min of training.
This checkpoint is the lowest validation loss (step {best_step}, end of epoch 1); epochs 2-3 overfit.

| | val loss (answer tokens) | perplexity |
|---|---|---|
| base model | {base:.4f} | {base_ppl:.2f} |
| **this model** | **{best:.4f}** | **{best_ppl:.2f}** |

## License

Derived from thesreedath/slm-125m-base; use is subject to that model's license.

## Limitations

A 125M model: it follows the format well but still makes factual slips (wrong qualifiers,
occasionally an unsupported detail). Do not rely on it for legal or financial advice; verify answers
against the source text. English only, context length 1,024 tokens.
"""


@app.function(image=image, volumes=VOLUMES, timeout=1800,
              secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)])
def push_remote(repo: str = SFT_REPO, private: bool = False) -> str:
    import json
    import math
    import os
    import shutil

    from huggingface_hub import HfApi

    rep = json.load(open(f"{OUT_DIR}/report.json"))["report"]
    stage = "/tmp/push"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(f"{OUT_DIR}/best", stage)
    for f in ("metrics.jsonl", "report.json"):
        shutil.copy(f"{OUT_DIR}/{f}", f"{stage}/{f}")
    with open(f"{stage}/README.md", "w", encoding="utf-8") as fh:
        fh.write(CARD.format(repo=repo, tokens=rep["tokens_processed"], loss_tokens=rep["loss_tokens"],
                             minutes=rep["train_minutes"], best_step=rep["best_step"],
                             base=rep["base_val_loss"], base_ppl=math.exp(rep["base_val_loss"]),
                             best=rep["best_val_loss"], best_ppl=math.exp(rep["best_val_loss"])))
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=stage, repo_id=repo, commit_message="SFT model (best val checkpoint)")
    files = api.list_repo_files(repo)
    print(f"pushed to https://huggingface.co/{repo}: {files}", flush=True)
    return repo


@app.local_entrypoint()
def push(repo: str = SFT_REPO, private: bool = False):
    push_remote.remote(repo, private)
