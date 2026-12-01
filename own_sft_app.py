"""Full SFT of the user's own roshith07/slm-125m-base on the slm-125m-sft QA/summary data.

Same 13,809 examples as roshith07/slm-125m-sft (/data/sft/final/{train,val}.jsonl), re-tokenized
with roshith07/slm-125m-base's own tokenizer. Everything lives under /data/sft_own so the earlier
(lecture-model) outputs in /data/sft are untouched.

Metrics:
  * SFT val loss / perplexity on answer tokens (what fine-tuning should lower)
  * pretraining val perplexity (guard-rail for forgetting), on two window sets:
      first   = first 4,096 val windows (same start of file as the pretraining run's reported ~13.7)
      strided = 4,096 windows spread evenly over the whole val split (mix-representative)

Usage (from D:\\SLM):
  .venv\\Scripts\\modal.exe run own_sft_app.py::prepare          # CPU: download base + tokenize
  .venv\\Scripts\\modal.exe run own_sft_app.py::sweep            # 3 parallel 1xH100 runs (LR sweep)
"""

from __future__ import annotations

import modal

import config

app = modal.App(f"{config.PROJECT}-own-sft")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4",
                 "huggingface_hub==0.26.2", "safetensors==0.4.5", "tokenizers==0.20.3")
    .add_local_python_source("config")
)
volume = modal.Volume.from_name(config.VOLUME_NAME)
VOLUMES = {config.DATA_ROOT: volume}
HF_SECRETS = [modal.Secret.from_name(config.HF_SECRET_NAME)]

BASE_REPO = config.HF_REPO                       # roshith07/slm-125m-base (private)
FINAL_DIR = f"{config.DATA_ROOT}/sft/final"      # the slm-125m-sft examples (text)
OWN = f"{config.DATA_ROOT}/sft_own"
BASE_DIR = f"{OWN}/base_model"
DATA_DIR = f"{OWN}/tokenized"
RUNS_DIR = f"{OWN}/runs"
GPU = "H100"
GPU_USD_PER_HOUR = 3.95
SEQ_LEN = config.SEQ_LEN
CHAT = ("<|bos|>", "<|eos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>")
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'system' %}<|system|>{{ m['content'] }}\n"
    "{% elif m['role'] == 'user' %}<|user|>{{ m['content'] }}\n"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}{{ eos_token }}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def _read_jsonl(path):
    import json
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ====================================================================== prepare (CPU)
@app.function(image=image, volumes=VOLUMES, secrets=HF_SECRETS, timeout=1800, cpu=4.0, memory=8192)
def prepare_remote() -> dict:
    """Download the private base model and tokenize the SFT data with its tokenizer.

    Sequence: <|bos|><|system|>S\\n<|user|>U\\n<|assistant|>A<|eos|> ; loss only on A<|eos|>.
    """
    import json
    import os

    import numpy as np
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    snapshot_download(BASE_REPO, local_dir=BASE_DIR, token=os.environ["HF_TOKEN"])
    tok = Tokenizer.from_file(f"{BASE_DIR}/tokenizer.json")
    sid = {t: tok.token_to_id(t) for t in CHAT}
    missing = [t for t, i in sid.items() if i is None]
    assert not missing, f"base tokenizer lacks chat tokens: {missing}"
    cfg = json.load(open(f"{BASE_DIR}/config.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731

    os.makedirs(DATA_DIR, exist_ok=True)
    stats = {"special_ids": sid, "vocab": tok.get_vocab_size(),
             "base_config_ids": {k: cfg.get(k) for k in ("bos_token_id", "eos_token_id", "pad_token_id")}}
    for split in ("train", "val"):
        ids_all, mask_all, offsets = [], [], [0]
        n_tok = n_ans = longest = skipped = 0
        for r in _read_jsonl(f"{FINAL_DIR}/{split}.jsonl"):
            m = {x["role"]: x["content"] for x in r["messages"]}
            prompt = ([sid["<|bos|>"], sid["<|system|>"]] + enc(m["system"] + "\n")
                      + [sid["<|user|>"]] + enc(m["user"] + "\n") + [sid["<|assistant|>"]])
            target = enc(m["assistant"]) + [sid["<|eos|>"]]
            seq = prompt + target
            if len(seq) > SEQ_LEN:
                skipped += 1
                continue
            ids_all.extend(seq)
            mask_all.extend([0] * len(prompt) + [1] * len(target))
            offsets.append(len(ids_all))
            n_tok += len(seq)
            n_ans += len(target)
            longest = max(longest, len(seq))
        np.save(f"{DATA_DIR}/{split}_ids.npy", np.asarray(ids_all, dtype=np.uint16))
        np.save(f"{DATA_DIR}/{split}_mask.npy", np.asarray(mask_all, dtype=np.uint8))
        np.save(f"{DATA_DIR}/{split}_offsets.npy", np.asarray(offsets, dtype=np.int64))
        stats[split] = {"examples": len(offsets) - 1, "skipped_too_long": skipped, "tokens": n_tok,
                        "loss_tokens": n_ans, "max_len": longest,
                        "mean_len": round(n_tok / max(1, len(offsets) - 1), 1)}
    ids = np.load(f"{DATA_DIR}/train_ids.npy")
    off = np.load(f"{DATA_DIR}/train_offsets.npy")
    stats["decoded_example"] = tok.decode(ids[off[0]:off[1]].tolist(), skip_special_tokens=False)[:800]
    with open(f"{DATA_DIR}/stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    volume.commit()
    print(json.dumps(stats, indent=2))
    return stats


@app.local_entrypoint()
def prepare():
    prepare_remote.remote()


# ====================================================================== train (1x H100)
@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=15 * 60, cpu=8.0, memory=32768, secrets=HF_SECRETS)
def train_remote(lr: float, epochs: int = 2, batch_size: int = 32, warmup_frac: float = 0.03,
                 weight_decay: float = 0.01, eval_every: int = 50, max_usd: float = 0.45,
                 n_pre_windows: int = 4_096, tag: str = "",
                 init_from: str = "") -> dict:
    import glob
    import json
    import math
    import os
    import random
    import shutil
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    usd = lambda: (time.time() - t0) / 3600 * GPU_USD_PER_HOUR  # noqa: E731
    torch.manual_seed(1337)
    random.seed(1337)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    run_dir = f"{RUNS_DIR}/lr{lr:g}" + (f"_{tag}" if tag else "")
    os.makedirs(run_dir, exist_ok=True)

    tok = Tokenizer.from_file(f"{BASE_DIR}/tokenizer.json")
    sid = {t: tok.token_to_id(t) for t in CHAT}
    special = {"bos_token_id": sid["<|bos|>"], "eos_token_id": sid["<|eos|>"], "pad_token_id": sid["<|pad|>"]}
    src = BASE_DIR
    if init_from:                                    # continue from an HF checkpoint (e.g. own-sft)
        from huggingface_hub import snapshot_download
        src = f"{OWN}/init/{init_from.replace('/', '__')}"
        snapshot_download(init_from, local_dir=src, token=os.environ["HF_TOKEN"])
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    for k, v in special.items():
        setattr(model.config, k, v)
        setattr(model.generation_config, k, v)
    model.config.use_cache = False

    def load(split):
        return (np.load(f"{DATA_DIR}/{split}_ids.npy"), np.load(f"{DATA_DIR}/{split}_mask.npy"),
                np.load(f"{DATA_DIR}/{split}_offsets.npy"))

    tr, va = load("train"), load("val")
    n_tr, n_va = len(tr[2]) - 1, len(va[2]) - 1

    def batch(ids, mask, off, idx):
        seqs = [(ids[off[i]:off[i + 1]], mask[off[i]:off[i + 1]]) for i in idx]
        T = max(len(s) for s, _ in seqs)
        x = torch.full((len(seqs), T), special["pad_token_id"], dtype=torch.long)
        y = torch.full((len(seqs), T), -100, dtype=torch.long)
        att = torch.zeros((len(seqs), T), dtype=torch.long)
        for r, (s, m) in enumerate(seqs):
            s_t = torch.from_numpy(s.astype("int64"))
            x[r, :len(s)] = s_t
            att[r, :len(s)] = 1
            y[r, :len(s)] = torch.where(torch.from_numpy(m.astype(bool)), s_t, torch.tensor(-100))
        return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), att.to(dev, non_blocking=True)

    @torch.no_grad()
    def sft_eval() -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        order = np.argsort(np.diff(va[2]))                         # length-sorted, less padding
        for b in range(0, n_va, 64):
            x, y, att = batch(*va, order[b:b + 64])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=att).logits
            tot_loss += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                        y[:, 1:].reshape(-1), ignore_index=-100, reduction="sum").item()
            tot_tok += (y[:, 1:] != -100).sum().item()
        model.train()
        return tot_loss / max(1, tot_tok)

    # pretraining val windows (packed uint16, SEQ_LEN per window), as in train_loop.Windows
    maps, offs = [], [0]
    for p in sorted(glob.glob(f"{config.VAL_TOKENS_DIR}/*.bin")):
        m = np.memmap(p, dtype=np.uint16, mode="r")
        n = m.size // SEQ_LEN
        if n:
            maps.append(m[:n * SEQ_LEN].reshape(n, SEQ_LEN))
            offs.append(offs[-1] + n)
    offs = np.asarray(offs)
    n_win = int(offs[-1])
    pre_sets = {"first": np.arange(min(n_pre_windows, n_win)),
                "strided": np.linspace(0, n_win - 1, min(n_pre_windows, n_win)).astype(np.int64)}

    @torch.no_grad()
    def pre_eval() -> dict:
        model.eval()
        out = {}
        for name, idx in pre_sets.items():
            tot, cnt = 0.0, 0
            for b in range(0, len(idx), 64):
                sel = idx[b:b + 64]
                f = np.searchsorted(offs, sel, side="right") - 1
                arr = np.stack([maps[fi][g - offs[fi]] for fi, g in zip(f, sel)]).astype(np.int64)
                w = torch.from_numpy(arr).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=w[:, :-1]).logits
                tot += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), w[:, 1:].reshape(-1),
                                       reduction="sum").item()
                cnt += w[:, 1:].numel()
            out[name] = {"loss": round(tot / cnt, 4), "ppl": round(math.exp(tot / cnt), 3)}
        model.train()
        return out

    @torch.no_grad()
    def samples(n: int = 3) -> list[dict]:
        model.eval()
        model.config.use_cache = True
        rows = _read_jsonl(f"{FINAL_DIR}/val.jsonl")
        rng = random.Random(7)
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task"], []).append(r)
        pick = [rng.choice(by_task[t]) for t in ("qa", "summary", "unanswerable") if t in by_task][:n]
        enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
        out = []
        for r in pick:
            m = {x["role"]: x["content"] for x in r["messages"]}
            ids = ([sid["<|bos|>"], sid["<|system|>"]] + enc(m["system"] + "\n") + [sid["<|user|>"]]
                   + enc(m["user"] + "\n") + [sid["<|assistant|>"]])
            ids = torch.tensor([ids], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=160,
                                   do_sample=False, repetition_penalty=1.1, **{k: special[k] for k in
                                   ("eos_token_id", "pad_token_id")})
            out.append({"task": r["task"], "reference": m["assistant"][:400],
                        "output": tok.decode(g[0, ids.shape[1]:].tolist(), skip_special_tokens=True).strip()[:400]})
        model.config.use_cache = False
        model.train()
        return out

    def save(path):
        if os.path.exists(path):
            shutil.rmtree(path)
        model.config.use_cache = True
        model.save_pretrained(path, safe_serialization=True)
        model.config.use_cache = False
        for f in ("tokenizer.json", "special_tokens_map.json"):
            if os.path.exists(f"{BASE_DIR}/{f}"):
                shutil.copy(f"{BASE_DIR}/{f}", f"{path}/{f}")
        tc = json.load(open(f"{BASE_DIR}/tokenizer_config.json"))
        tc["chat_template"] = CHAT_TEMPLATE
        json.dump(tc, open(f"{path}/tokenizer_config.json", "w"), indent=2)

    steps_per_epoch = math.ceil(n_tr / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(total_steps * warmup_frac))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))     # cosine to 10% of peak

    print(f"[lr={lr:g}] train={n_tr} val={n_va} steps={total_steps} warmup={warmup} "
          f"pre-val windows={n_win:,}", flush=True)
    base_pre = pre_eval()
    base_sft = sft_eval()
    base_samples = samples()
    print(f"[lr={lr:g}] base: sft_val_loss={base_sft:.4f} (ppl {math.exp(base_sft):.2f}) pretrain={base_pre}",
          flush=True)
    mlog = open(f"{run_dir}/metrics.jsonl", "w")
    mlog.write(json.dumps({"step": 0, "val_loss": base_sft}) + "\n")
    best, best_step, step, stopped = float("inf"), 0, 0, None
    if init_from:                                    # the starting model is itself a candidate
        best = base_sft
        save(f"{run_dir}/best")
    tokens_seen = 0
    t_train = time.time()
    model.train()
    for ep in range(epochs):
        order = list(range(n_tr))
        random.shuffle(order)
        for b in range(0, n_tr, batch_size):
            x, y, att = batch(*tr, order[b:b + batch_size])
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=att).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   y[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += int(att.sum())
            if step % 50 == 0:
                print(f"[lr={lr:g}] ep {ep + 1} step {step}/{total_steps} loss={loss.item():.4f} "
                      f"gnorm={gn.item():.2f} lr={lr_at(step):.2e} ${usd():.3f}", flush=True)
            last_of_epoch = b + batch_size >= n_tr
            if step % eval_every == 0 or last_of_epoch:
                vl = sft_eval()
                rec = {"step": step, "epoch": ep + 1, "train_loss": round(loss.item(), 4),
                       "grad_norm": round(gn.item(), 3), "val_loss": round(vl, 4)}
                mlog.write(json.dumps(rec) + "\n")
                mlog.flush()
                if vl < best:
                    best, best_step = vl, step
                    save(f"{run_dir}/best")
                print(f"[lr={lr:g}] [eval] step {step} val_loss={vl:.4f} best={best:.4f}@{best_step}", flush=True)
            if usd() > max_usd:
                stopped = f"budget guard: ${usd():.3f} > ${max_usd} at step {step}"
                print(f"[lr={lr:g}] {stopped}", flush=True)
                break
        if stopped:
            break
    train_min = (time.time() - t_train) / 60
    mlog.close()

    model = AutoModelForCausalLM.from_pretrained(f"{run_dir}/best", torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    best_pre = pre_eval()
    ft_samples = samples()
    rep = {"init_from": init_from or BASE_REPO, "lr": lr, "epochs": epochs, "steps_done": step, "total_steps": total_steps, "stopped": stopped,
           "train_examples": n_tr, "val_examples": n_va, "tokens_processed": tokens_seen,
           "base_sft_val_loss": round(base_sft, 4), "base_sft_ppl": round(math.exp(base_sft), 3),
           "best_sft_val_loss": round(best, 4), "best_sft_ppl": round(math.exp(best), 3), "best_step": best_step,
           "base_pretrain": base_pre, "best_pretrain": best_pre,
           "train_minutes": round(train_min, 2), "wall_minutes": round((time.time() - t0) / 60, 2),
           "est_gpu_cost_usd": round(usd(), 3)}
    json.dump({"report": rep, "samples": [{"task": a["task"], "reference": a["reference"], "base": a["output"],
                                           "fine_tuned": b["output"]} for a, b in zip(base_samples, ft_samples)]},
              open(f"{run_dir}/report.json", "w"), indent=2, ensure_ascii=False)
    volume.commit()
    print(f"[lr={lr:g}] REPORT {json.dumps(rep)}", flush=True)
    return rep


@app.local_entrypoint()
def sweep(lrs: str = "2e-5,5e-5,1e-4", epochs: int = 2, max_usd_per_run: float = 0.45):
    import json
    import math
    values = [float(v) for v in lrs.split(",")]
    reps = list(train_remote.starmap([(v, epochs, 32, 0.03, 0.01, 50, max_usd_per_run) for v in values]))
    reps.sort(key=lambda r: r["best_sft_val_loss"])
    print("\n lr      | SFT val ppl base -> best (step) | pretrain ppl first: base -> ft | strided: base -> ft | $")
    for r in reps:
        print(f" {r['lr']:<7g} | {r['base_sft_ppl']:8.2f} -> {r['best_sft_ppl']:6.2f} ({r['best_step']:4d})   | "
              f"{r['base_pretrain']['first']['ppl']:7.2f} -> {r['best_pretrain']['first']['ppl']:6.2f}   | "
              f"{r['base_pretrain']['strided']['ppl']:7.2f} -> {r['best_pretrain']['strided']['ppl']:6.2f} | "
              f"{r['est_gpu_cost_usd']:.3f}")
    total = sum(r["est_gpu_cost_usd"] for r in reps)
    print(f"\nwinner: lr={reps[0]['lr']:g}  (best SFT val loss {reps[0]['best_sft_val_loss']}, "
          f"ppl {math.exp(reps[0]['best_sft_val_loss']):.2f}); total est GPU ${total:.3f}")
    with open("own_sft_sweep.json", "w", encoding="utf-8") as fh:
        json.dump(reps, fh, indent=2)


@app.local_entrypoint()
def run(lr: float = 5e-5, epochs: int = 4, max_usd: float = 0.45, tag: str = "", init_from: str = ""):
    """Single run; results go to runs/lr<lr>_<tag> (tag defaults to ep<epochs>)."""
    import json
    rep = train_remote.remote(lr, epochs, 32, 0.03, 0.01, 50, max_usd, 4_096, tag or f"ep{epochs}", init_from)
    print(json.dumps(rep, indent=2))


# ====================================================================== push to HF
OWN_SFT_REPO = "roshith07/slm-125m-own-sft"
CARD = """---
license: apache-2.0
language: en
base_model: roshith07/slm-125m-base
tags: [llama, sft, legal, finance, question-answering, summarization, small-language-model]
pipeline_tag: text-generation
---

# slm-125m-own-sft

A 125.8M-parameter Llama-architecture model, fully fine-tuned from
[roshith07/slm-125m-base](https://huggingface.co/roshith07/slm-125m-base) (with its own tokenizer)
for **grounded question answering and summarization** over legal and financial text. It answers
only from the passage it is given and says when the passage does not contain the answer.

## Prompt format

```
<|bos|><|system|>{{system}}\n<|user|>Context:\n{{passage}}\n\nQuestion: {{question}}\n<|assistant|>
```
For summaries the user turn is `{{instruction}}\n\n{{passage}}`. The answer ends with `<|eos|>` (id 1).
Trained system prompt: "You are a careful legal and financial assistant. Use only the information in
the provided text. If the text does not contain the answer, say so."

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
msgs = [{{"role": "system", "content": "You are a careful legal and financial assistant. Use only the information in the provided text. If the text does not contain the answer, say so."}},
        {{"role": "user", "content": "Context:\n<passage>\n\nQuestion: <question>"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=200, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Training data

The same 13,809 synthetic examples as roshith07/slm-125m-sft (train 13,128 / val 681, split by
passage): grounded QA, summaries and "not in the text" questions over case law, SEC filings and
FineWeb-Edu passages, LLM-generated and LLM-judge + code filtered. Re-tokenized with this model's
tokenizer: {tokens_train:,} train tokens, loss on assistant tokens only.

## Training

Full fine-tune, 1x H100, bf16 autocast, AdamW (betas 0.9/0.95, wd 0.01 on matrices), peak lr {lr:g}
(3% warmup, cosine to 10%), grad clip 1.0, batch 32 sequences, {epochs} epochs = {total_steps} steps.
This checkpoint is the lowest validation loss (step {best_step}, end of epoch 1). Chosen from an LR
sweep (2e-5 / 5e-5 / 1e-4).

| | SFT val loss (answer tokens) | SFT val perplexity | pretraining val perplexity* |
|---|---|---|---|
| base model | {base:.4f} | {base_ppl:.2f} | {pre_base:.2f} |
| **this model** | **{best:.4f}** | **{best_ppl:.2f}** | {pre_best:.2f} |

*4,096 windows of 1,024 tokens spread evenly over the base model's held-out pretraining split.
The rise is the usual forgetting from task fine-tuning.

## Limitations

A 125M model: it follows the format well but still makes factual slips. Do not rely on it for legal
or financial advice; verify answers against the source text. English only, context 1,024 tokens.
"""


@app.function(image=image, volumes=VOLUMES, secrets=HF_SECRETS, timeout=1800)
def push_remote(lr: str = "5e-05", repo: str = OWN_SFT_REPO, private: bool = True) -> str:
    import json
    import math
    import os
    import shutil

    from huggingface_hub import HfApi

    run_dir = f"{RUNS_DIR}/lr{lr}"
    rep = json.load(open(f"{run_dir}/report.json"))["report"]
    stats = json.load(open(f"{DATA_DIR}/stats.json"))
    stage = "/tmp/push"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(f"{run_dir}/best", stage)
    for f in ("metrics.jsonl", "report.json"):
        shutil.copy(f"{run_dir}/{f}", f"{stage}/{f}")
    with open(f"{stage}/README.md", "w", encoding="utf-8") as fh:
        fh.write(CARD.format(repo=repo, tokens_train=stats["train"]["tokens"], lr=rep["lr"], epochs=rep["epochs"],
                             total_steps=rep["total_steps"], best_step=rep["best_step"],
                             base=rep["base_sft_val_loss"], base_ppl=math.exp(rep["base_sft_val_loss"]),
                             best=rep["best_sft_val_loss"], best_ppl=math.exp(rep["best_sft_val_loss"]),
                             pre_base=rep["base_pretrain"]["strided"]["ppl"],
                             pre_best=rep["best_pretrain"]["strided"]["ppl"]))
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=stage, repo_id=repo, commit_message=f"SFT of slm-125m-base (lr {lr}, best val)")
    info = api.model_info(repo)
    print(f"pushed to https://huggingface.co/{repo} private={info.private}: {sorted(api.list_repo_files(repo))}",
          flush=True)
    return repo


@app.local_entrypoint()
def push(lr: str = "5e-05", repo: str = OWN_SFT_REPO, private: bool = True):
    push_remote.remote(lr, repo, private)
