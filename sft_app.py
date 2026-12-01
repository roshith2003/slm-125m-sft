"""Phase 1 of fine-tuning: build + tokenize the SFT dataset (grounded QA + summarization).

Pipeline (all on Modal, data on the `slm-125m` volume under /data/sft):
  fetch_tokenizer  -> download thesreedath/slm-125m-base tokenizer (the model we fine-tune)
  sample           -> one clean passage per sampled corpus doc (40% case-law / 40% SEC / 20% web)
  probe            -> which Gemini models the key can call (1 tiny request each)
  generate         -> Gemini writes 3 QA (+ sometimes 1 unanswerable) + 1 summary per passage,
                      several passages packed per request; resumable across daily quotas
  judge            -> Gemini grades every item against its passage (LLM-as-judge); resumable
  show             -> print sample judged items + running keep rate
  finalize         -> judge/evidence/length filters, embedding near-dup removal, train/val split by passage
  tokenize         -> chat template + assistant-only loss mask with the lecture tokenizer

Usage (from D:\\SLM):
  .venv\\Scripts\\modal.exe run sft_app.py::fetch_tokenizer
  .venv\\Scripts\\modal.exe run sft_app.py::sample
  .venv\\Scripts\\modal.exe run sft_app.py::probe
  .venv\\Scripts\\modal.exe run sft_app.py::generate --model gemini-2.5-flash --pack 5 --rpm 5 --rpd 20 --limit 10
  .venv\\Scripts\\modal.exe run sft_app.py::judge --model gemini-2.5-flash --pack 5 --rpm 5 --rpd 20 --limit 10
  .venv\\Scripts\\modal.exe run sft_app.py::show
  .venv\\Scripts\\modal.exe run sft_app.py::finalize
  .venv\\Scripts\\modal.exe run sft_app.py::tokenize
"""

from __future__ import annotations

import modal

import config
import sft_prompts as P

app = modal.App(f"{config.PROJECT}-sft")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "google-genai>=1.30",
        "tokenizers==0.21.1",
        "huggingface_hub==0.34.4",
        "numpy==2.1.3",
        "sentence-transformers==3.4.1",
        "torch==2.6.0",
    )
    .pip_install("openai>=1.99,<3")
    .add_local_python_source("config", "sft_prompts")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}
import os as _os

# Set SFT_NO_KEY=1 to run the API-free steps before the `gemini-api-key` secret exists.
GEMINI_SECRETS = ([] if _os.environ.get("SFT_NO_KEY")
                  else [modal.Secret.from_name("GEMINI_API_KEY")])
OPENAI_SECRETS = ([] if _os.environ.get("SFT_NO_KEY")
                  else [modal.Secret.from_name("openai-secret")])

BASE_REPO = "thesreedath/slm-125m-base"
SFT_DIR = f"{config.DATA_ROOT}/sft"
TOK_DIR = f"{SFT_DIR}/tokenizer"
PASSAGES = f"{SFT_DIR}/passages.jsonl"
GEN_OUT = f"{SFT_DIR}/gen_results.jsonl"
JUDGE_OUT = f"{SFT_DIR}/judge_results.jsonl"
JUDGE_CALIB = f"{SFT_DIR}/judge_calib.jsonl"   # gemini-3.5-flash-lite calibration run


def _calib_path(model: str) -> str:
    return JUDGE_CALIB if model == "gemini-3.5-flash-lite" else f"{SFT_DIR}/judge_calib_{model}.jsonl"
BATCH_DIR = f"{SFT_DIR}/batches"
FINAL_DIR = f"{SFT_DIR}/final"
TOKENIZED_DIR = f"{SFT_DIR}/tokenized"

# Passage budget: ~3,500 passages -> ~14K raw items -> ~10K kept after filtering.
N_PASSAGES = 3_500
SOURCE_SHARE = {"case-law": 0.40, "sec": 0.40, "fineweb-edu": 0.20}
SOURCE_DOCS = {"case-law": 206_684, "sec": 45_035, "fineweb-edu": 418_405}  # phase2_report
OVERSAMPLE = 2.5                      # draw extra docs; quality filters drop some
PASSAGE_TOKENS = (220, 480)           # lecture-tokenizer tokens per passage
SEQ_LEN = config.SEQ_LEN              # 1024
VAL_FRACTION = 0.05
SEED = 1337


def _read_jsonl(path: str) -> list[dict]:
    import json
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _write_jsonl(path: str, rows) -> int:
    import json
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _load_passages() -> list[dict]:
    """Passages with their diversity assignment rebuilt from the current sft_prompts (same seed)."""
    rows = _read_jsonl(PASSAGES)
    for p in rows:
        p["assignment"] = P.make_assignment(p["pid"], p["source"], SEED)
    return rows


def _tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(f"{TOK_DIR}/tokenizer.json")


# ====================================================================== tokenizer
@app.function(image=image, volumes=VOLUMES, timeout=600)
def fetch_tokenizer_remote() -> dict:
    import json
    from huggingface_hub import hf_hub_download

    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "config.json", "generation_config.json"):
        hf_hub_download(BASE_REPO, f, local_dir=TOK_DIR)
    tok = _tokenizer()
    specials = {t: tok.token_to_id(t) for t in
                ("<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>", "<|user|>", "<|assistant|>", "<|system|>")}
    cfg = json.load(open(f"{TOK_DIR}/config.json"))
    volume.commit()
    info = {"vocab": tok.get_vocab_size(), "special_ids": specials,
            "config_bos_eos": [cfg.get("bos_token_id"), cfg.get("eos_token_id")]}
    print(info)
    return info


@app.local_entrypoint()
def fetch_tokenizer():
    fetch_tokenizer_remote.remote()


# ====================================================================== sampling
_SENT_SPLIT = r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[A-Z0-9(\"'])"


_ABBREV_END = (r"(?:\b(?:Dr|Mr|Mrs|Ms|Jr|Sr|St|v|vs|No|Nos|Inc|Co|Corp|Ltd|Bros|Ct|App|Supp|Cir|"
               r"Cal|Ill|Mich|Tex|Fla|Ga|Pa|Mass|Ky|Ark|Ala|Okla|Wis|Minn|Neb|Kan|Colo|Ariz|Va|"
               r"Atty|Gen|Asst|Sp|Rev|Stat|Ann|art|sec|ch|cl|para|pp|seq|al|cf|e\.g|i\.e|U\.S|"
               r"S\.E|N\.E|N\.W|S\.W|F|P|A|So)\.|\b[A-Z]\.)$")


def _fix_text(text: str) -> str:
    """Repair the corpus' U+FFFD mojibake (lost curly quotes/apostrophes) and star-paging."""
    import re
    text = re.sub("��", '"', text)
    text = re.sub(r"(?<=\w)�(?=\w)", "'", text)          # didn?t -> didn't
    text = re.sub(r"(?<=[\s(])�|�(?=[\s.,;:)])", '"', text)
    text = text.replace("�", "")
    text = re.sub(r"\s\*\d+(?=\s)", "", text)                  # "the *81 trial" -> "the trial"
    return re.sub(r"\s{2,}", " ", text).strip()


def _passage_ok(text: str) -> bool:
    s = text.replace(" ", "")
    if not s:
        return False
    words0 = text.split()
    cap = sum(w[:1].isupper() for w in words0) / max(1, len(words0))
    if cap > 0.40:                       # counsel lists, captions, tables of names
        return False
    alpha = sum(c.isalpha() for c in s) / len(s)
    digit = sum(c.isdigit() for c in s) / len(s)
    upper = sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s))
    words = text.split()
    avg_w = sum(len(w) for w in words) / max(1, len(words))
    return (alpha >= 0.72 and digit <= 0.10 and upper <= 0.20 and 3.8 <= avg_w <= 7.5
            and text.rstrip()[-1:] in ".!?\"')" and "http" not in text)


@app.function(image=image, volumes=VOLUMES, timeout=1800, cpu=2.0, memory=4096)
def sample_shard(source: str, shard: str, p: float, seed: int) -> list[dict]:
    import random
    import re

    tok = _tokenizer()
    rng = random.Random(f"{seed}:{source}:{shard}")
    out: list[dict] = []
    lo, hi = PASSAGE_TOKENS
    with open(f"{config.CORPUS_DIR}/{source}/{shard}", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            if rng.random() >= p:
                continue
            doc = line.strip()
            if doc.count("�") > len(doc) / 200:      # heavily garbled document
                continue
            doc = _fix_text(doc)
            sents: list[str] = []
            for s in (x.strip() for x in re.split(_SENT_SPLIT, doc)):
                if not s:
                    continue
                if sents and re.search(_ABBREV_END, sents[-1]):
                    sents[-1] += " " + s           # "Dr." / "v." / "Inc." are not sentence ends
                else:
                    sents.append(s)
            if len(sents) < 5:
                continue
            target_chars = rng.randint(1300, 2300)
            # start somewhere in the first 60% of the doc, skipping obvious header sentences
            skip = 0.15 if source == "case-law" else 0.0     # opinion headers: dates, judges, counsel
            first = max(1, int(len(sents) * skip))
            start = rng.randint(min(first, len(sents) - 1), max(first, int(len(sents) * 0.6)))
            buf: list[str] = []
            for s in sents[start:]:
                if len(s) > 1200:      # run-on / table blob
                    break
                buf.append(s)
                if sum(len(b) + 1 for b in buf) >= target_chars:
                    break
            text = " ".join(buf)
            if len(buf) < 4 or not _passage_ok(text):
                continue
            n_tok = len(tok.encode(text, add_special_tokens=False).ids)
            if not (lo <= n_tok <= hi):
                continue
            out.append({"source": source, "shard": shard, "line": line_no,
                        "text": text, "n_tokens": n_tok})
    print(f"[sample {source}/{shard}] {len(out)} passages")
    return out


@app.function(image=image, volumes=VOLUMES, timeout=3600)
def sample_remote() -> dict:
    import collections
    import hashlib
    import os
    import random

    jobs = []
    for src, share in SOURCE_SHARE.items():
        shards = sorted(os.listdir(f"{config.CORPUS_DIR}/{src}"))
        p = min(1.0, N_PASSAGES * share * OVERSAMPLE / SOURCE_DOCS[src])
        jobs += [(src, sh, p, SEED) for sh in shards]
    pool: dict[str, list[dict]] = collections.defaultdict(list)
    for res in sample_shard.starmap(jobs):
        for r in res:
            pool[r["source"]].append(r)

    rng = random.Random(SEED)
    seen: set[str] = set()
    chosen: list[dict] = []
    for src, share in SOURCE_SHARE.items():
        cands = pool[src]
        rng.shuffle(cands)
        want = round(N_PASSAGES * share)
        got = 0
        for c in cands:
            h = hashlib.md5(c["text"][:200].lower().encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            chosen.append(c)
            got += 1
            if got >= want:
                break
        print(f"  {src}: candidates={len(cands)} chosen={got}/{want}")
    rng.shuffle(chosen)
    for i, c in enumerate(chosen):
        c["pid"] = f"p{i:05d}"
        c["assignment"] = P.make_assignment(c["pid"], c["source"], SEED)
    n = _write_jsonl(PASSAGES, chosen)
    volume.commit()
    toks = [c["n_tokens"] for c in chosen]
    stats = {"passages": n, "by_source": dict(collections.Counter(c["source"] for c in chosen)),
             "mean_tokens": sum(toks) / max(1, n),
             "unanswerable": sum(c["assignment"]["unanswerable"] for c in chosen)}
    print(stats)
    return stats


@app.local_entrypoint()
def sample():
    sample_remote.remote()


# ====================================================================== Gemini runner
# Several passages are packed into one request (cuts requests-per-day use), calls are
# throttled client-side to RPM/TPM, a per-day request budget is enforced, and results are
# appended after every request so a run stopped by a daily quota resumes where it left off.

def _strip_schema(s):
    """Gemini's schema dialect: drop additionalProperties."""
    if isinstance(s, dict):
        return {k: _strip_schema(v) for k, v in s.items() if k != "additionalProperties"}
    if isinstance(s, list):
        return [_strip_schema(x) for x in s]
    return s


def _packed_schema(inner: dict) -> dict:
    item = {"type": "object",
            "properties": {"pid": {"type": "string"}, **inner["properties"]},
            "required": ["pid", *inner["required"]]}
    return _strip_schema({"type": "object",
                          "properties": {"results": {"type": "array", "items": item}},
                          "required": ["results"]})


def _gen_prompt(group: list[dict]) -> str:
    parts = [f"There are {len(group)} passages below, each with its own instructions. Handle each "
             "passage independently (never mix information between passages). Return JSON "
             '{"results": [...]} with exactly one entry per passage, in the same order, each '
             'carrying its "pid".']
    for p in group:
        parts.append(f"\n########## pid={p['pid']}\n" + P.gen_user_prompt(p["text"], p["source"], p["assignment"]))
    return "\n".join(parts)


def _judge_prompt(group: list[tuple[dict, list[dict]]]) -> str:
    parts = [f"There are {len(group)} passages below, each followed by its items. Judge each passage's "
             "items only against that passage. Return JSON {\"results\": [...]} with one entry per "
             'passage, in the same order, each carrying its "pid" and one verdict per item.']
    for p, items in group:
        parts.append(f"\n########## pid={p['pid']}\n" + P.judge_user_prompt(p["text"], items))
    return "\n".join(parts)


def _gen_config(model: str, system: str, schema: dict, temperature: float, max_out: int,
                thinking: str = "low"):
    from google.genai import types

    kw = dict(temperature=temperature, max_output_tokens=max_out)
    if model.startswith("gemma"):
        return types.GenerateContentConfig(**kw), True       # no system/JSON mode on Gemma
    if model.startswith("gemini-2.5"):
        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif model.startswith("gemini-3"):
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=thinking)
    return types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json",
                                       response_json_schema=schema, **kw), False


def _parse_json(text: str):
    import json
    import re
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                return None
    return None


class _Limiter:
    """Sliding-window RPM + TPM limiter (60 s window)."""

    def __init__(self, rpm: int, tpm: int):
        import collections
        self.rpm, self.tpm = rpm, tpm
        self.events = collections.deque()      # (t, tokens)

    async def acquire(self, tokens: int):
        import asyncio
        import time
        while True:
            now = time.monotonic()
            while self.events and now - self.events[0][0] > 60:
                self.events.popleft()
            used = sum(t for _, t in self.events)
            if len(self.events) < self.rpm and used + tokens <= self.tpm:
                self.events.append((now, tokens))
                return
            await asyncio.sleep(0.5)


def _gemini_key() -> str:
    import os
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(k):
            return os.environ[k]
    cands = [v for k, v in os.environ.items() if "GEMINI" in k.upper() or "GOOGLE" in k.upper()]
    if len(cands) == 1:
        return cands[0]
    raise RuntimeError("Gemini key not found in secret env vars")


def _usage_state_path() -> str:
    return f"{SFT_DIR}/gemini_usage.json"


def _today_pt() -> str:
    import datetime
    import zoneinfo
    return datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).date().isoformat()


def _run_gemini(kind: str, groups: list, build_prompt, system: str, schema: dict, model: str,
                out_path: str, rpm: int, tpm: int, rpd: int, concurrency: int, temperature: float,
                max_out: int, thinking: str = "low") -> dict:
    """Run packed requests; append one row per pid to out_path; stop at the daily budget."""
    import asyncio
    import json
    import os

    from google import genai

    client = genai.Client(api_key=_gemini_key())
    state = json.load(open(_usage_state_path())) if os.path.exists(_usage_state_path()) else {}
    day_key = f"{_today_pt()}:{model}"
    used_today = state.get(day_key, 0)
    limiter = _Limiter(rpm, tpm)
    cfg, gemma = _gen_config(model, system, schema, temperature, max_out, thinking)
    stats = {"requests": 0, "ok_pids": 0, "bad_pids": 0, "errors": 0,
             "prompt_tokens": 0, "output_tokens": 0, "stopped": None}
    out_f = open(out_path, "a", encoding="utf-8")
    lock = asyncio.Lock()
    stop = asyncio.Event()

    async def one(group):
        nonlocal used_today
        if stop.is_set():
            return
        prompt = build_prompt(group)
        if gemma:
            prompt = system + "\n\n" + prompt + "\n\nRespond with JSON only."
        est = len(prompt) // 4 + max_out // 2
        for attempt in range(6):
            async with lock:
                if used_today >= rpd:
                    stats["stopped"] = f"daily budget {rpd} reached"
                    stop.set()
                    return
                used_today += 1
                state[day_key] = used_today
            await limiter.acquire(est)
            try:
                resp = await client.aio.models.generate_content(model=model, contents=prompt, config=cfg)
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                stats["errors"] += 1
                print(f"[{kind}] error (attempt {attempt + 1}): {msg[:400]}", flush=True)
                if "PerDay" in msg or "per day" in msg.lower():
                    stats["stopped"] = "provider daily quota exhausted"
                    stop.set()
                    return
                await asyncio.sleep(min(90, 10 * 2 ** attempt) if "429" in msg or "503" in msg else 5)
        else:
            return
        stats["requests"] += 1
        um = resp.usage_metadata
        stats["prompt_tokens"] += (um.prompt_token_count or 0) if um else 0
        stats["output_tokens"] += ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
        data = _parse_json(resp.text)
        by_pid = {r.get("pid"): r for r in (data or {}).get("results", []) if isinstance(r, dict)}
        async with lock:
            for g in group:
                pid = (g[0] if isinstance(g, tuple) else g)["pid"]
                r = by_pid.get(pid)
                ok = r is not None
                stats["ok_pids" if ok else "bad_pids"] += 1
                out_f.write(json.dumps({"custom_id": pid, "ok": ok, "data": r}, ensure_ascii=False) + "\n")
            out_f.flush()
            if stats["requests"] % 10 == 0:
                json.dump(state, open(_usage_state_path(), "w"))
                volume.commit()
                print(f"[{kind}] {stats}", flush=True)

    async def main():
        sem = asyncio.Semaphore(concurrency)

        async def guarded(g):
            async with sem:
                await one(g)
        await asyncio.gather(*[guarded(g) for g in groups])

    asyncio.run(main())
    out_f.close()
    json.dump(state, open(_usage_state_path(), "w"))
    volume.commit()
    stats["requests_used_today"] = used_today
    print(f"[{kind}] DONE {stats}", flush=True)
    return stats


def _done_pids(path: str) -> set[str]:
    import os
    if not os.path.exists(path):
        return set()
    return {r["custom_id"] for r in _read_jsonl(path) if r["ok"]}


def _latest_ok(path: str) -> dict[str, dict]:
    import os
    if not os.path.exists(path):
        return {}
    return {r["custom_id"]: r for r in _read_jsonl(path) if r["ok"]}


# ---------------------------------------------------------------- probe
PROBE_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite",
                "gemini-3.6-flash", "gemini-3.8-flash", "gemma-3-27b-it")


@app.function(image=image, secrets=GEMINI_SECRETS, timeout=600)
def probe_remote() -> dict:
    import os

    from google import genai

    client = genai.Client(api_key=_gemini_key())
    avail = sorted(m.name.split("/")[-1] for m in client.models.list()
                   if "generateContent" in (m.supported_actions or []))
    print("models with generateContent:", [m for m in avail if "flash" in m or "gemma" in m or "pro" in m])
    out = {}
    for m in PROBE_MODELS:
        try:
            r = client.models.generate_content(model=m, contents="Reply with the single word OK.")
            out[m] = f"OK -> {(r.text or '').strip()[:20]!r}"
        except Exception as e:  # noqa: BLE001
            out[m] = f"ERROR {str(e)[:500]}"
        print(f"{m}: {out[m]}", flush=True)
    return out


@app.local_entrypoint()
def probe():
    probe_remote.remote()


# ---------------------------------------------------------------- generate / judge
@app.function(image=image, volumes=VOLUMES, secrets=GEMINI_SECRETS, timeout=24 * 3600)
def generate_remote(model: str, pack: int, rpm: int, tpm: int, rpd: int, concurrency: int,
                    limit: int = 0) -> dict:
    done = _done_pids(GEN_OUT)
    todo = [p for p in _load_passages() if p["pid"] not in done]
    if limit:
        todo = todo[:limit]
    groups = [todo[i:i + pack] for i in range(0, len(todo), pack)]
    print(f"[gen] {len(done)} done, {len(todo)} to do in {len(groups)} requests (pack={pack})")
    return _run_gemini("gen", groups, _gen_prompt, P.GEN_SYSTEM, _packed_schema(P.GEN_SCHEMA), model,
                       GEN_OUT, rpm, tpm, rpd, concurrency, temperature=0.9, max_out=1200 * pack + 1000)


@app.local_entrypoint()
def generate(model: str = "gemini-2.5-flash", pack: int = 5, rpm: int = 5, tpm: int = 200_000,
             rpd: int = 20, concurrency: int = 2, limit: int = 0):
    generate_remote.remote(model, pack, rpm, tpm, rpd, concurrency, limit)


@app.function(image=image, volumes=VOLUMES, secrets=GEMINI_SECRETS, timeout=24 * 3600)
def judge_remote(model: str, pack: int, rpm: int, tpm: int, rpd: int, concurrency: int,
                 limit: int = 0, calib: bool = False) -> dict:
    """calib=True: re-judge passages already in JUDGE_OUT into JUDGE_CALIB (agreement check)."""
    import os
    passages = {p["pid"]: p for p in _load_passages()}
    out_path = _calib_path(model) if calib else JUDGE_OUT
    done = _done_pids(out_path)
    only = (set(_latest_ok(JUDGE_CALIB)) if os.path.exists(JUDGE_CALIB) else set(_latest_ok(JUDGE_OUT))) if calib else None  # the 50 passages judged by gemini-3.6-flash
    todo = []
    for pid, g in _latest_ok(GEN_OUT).items():
        if pid in done or (only is not None and pid not in only):
            continue
        items = P.items_from_generation(passages[pid], g["data"])
        if items:
            todo.append((passages[pid], items))
    if limit:
        todo = todo[:limit]
    groups = [todo[i:i + pack] for i in range(0, len(todo), pack)]
    print(f"[judge] {len(done)} done, {len(todo)} to do in {len(groups)} requests (pack={pack})")
    return _run_gemini("judge", groups, _judge_prompt, P.JUDGE_SYSTEM, _packed_schema(P.JUDGE_SCHEMA),
                       model, out_path, rpm, tpm, rpd, concurrency, temperature=0.0,
                       max_out=700 * pack + 4000, thinking="medium")


@app.local_entrypoint()
def judge(model: str = "gemini-3.5-flash-lite", pack: int = 5, rpm: int = 8, tpm: int = 200_000,
          rpd: int = 1000, concurrency: int = 3, limit: int = 0, calib: bool = False):
    judge_remote.remote(model, pack, rpm, tpm, rpd, concurrency, limit, calib)


@app.function(image=image, volumes=VOLUMES, timeout=600)
def agreement_remote(model: str = "gemini-3.5-flash-lite") -> dict:
    """Compare keep/drop decisions of the calibration judge vs the reference judge."""
    passages = {p["pid"]: p for p in _load_passages()}
    gens, cal = _latest_ok(GEN_OUT), _latest_ok(_calib_path(model))
    ref = {k: v for k, v in _latest_ok(JUDGE_OUT).items() if k in _latest_ok(JUDGE_CALIB)}  # 3.6-flash set
    tt = tf = ft = ff = 0
    disagree = []
    for pid in set(ref) & set(cal):
        rv = {x["id"]: x for x in ref[pid]["data"].get("verdicts", [])}
        cv = {x["id"]: x for x in cal[pid]["data"].get("verdicts", [])}
        for it in P.items_from_generation(passages[pid], gens[pid]["data"]):
            a = _passes_judge({**it, "verdict": rv.get(it["id"])})
            b = _passes_judge({**it, "verdict": cv.get(it["id"])})
            tt += a and b; tf += a and not b; ft += (not a) and b; ff += (not a) and (not b)
            if a != b and len(disagree) < 8:
                disagree.append({"task": it["task"], "q": it["question"][:150], "a": it["answer"][:250],
                                 "ref": (rv.get(it["id"]) or {}).get("reason"),
                                 "cal": (cv.get(it["id"]) or {}).get("reason"), "ref_keep": a})
    n = tt + tf + ft + ff
    rep = {"items": n, "both_keep": tt, "ref_keep_cal_drop": tf, "ref_drop_cal_keep": ft, "both_drop": ff,
           "agreement": (tt + ff) / max(1, n),
           "cal_keep_precision_vs_ref": tt / max(1, tt + ft)}
    import json
    print(json.dumps(rep, indent=2))
    for d in disagree:
        print(json.dumps(d, indent=1, ensure_ascii=False))
    return rep


@app.local_entrypoint()
def agreement(model: str = "gemini-3.5-flash-lite"):
    agreement_remote.remote(model)


@app.function(image=image, volumes=VOLUMES, timeout=600)
def show_remote(n: int = 3) -> dict:
    """Print a few generated+judged passages and running keep-rate."""
    passages = {p["pid"]: p for p in _load_passages()}
    gens, judges = _latest_ok(GEN_OUT), _latest_ok(JUDGE_OUT)
    n_items = n_keep = 0
    shown = 0
    for pid, g in gens.items():
        if pid not in judges:
            continue
        v = {x["id"]: x for x in judges[pid]["data"].get("verdicts", [])}
        items = P.items_from_generation(passages[pid], g["data"])
        for it in items:
            it["verdict"] = v.get(it["id"])
            n_items += 1
            n_keep += _passes_judge(it)
        if shown < n:
            shown += 1
            print("=" * 100, "\n", passages[pid]["source"], passages[pid]["text"][:600], "...")
            for it in items:
                vd = it.get("verdict") or {}
                print(f"--- [{it['task']}/{it['question_type']}/{it['difficulty']}] score={vd.get('score')} "
                      f"keep={_passes_judge(it)}\nQ: {it['question']}\nA: {it['answer']}\nJ: {vd.get('reason')}")
    rep = {"generated_passages": len(gens), "judged_passages": len(judges), "items": n_items,
           "kept": n_keep, "keep_rate": n_keep / max(1, n_items)}
    print(rep)
    return rep


@app.local_entrypoint()
def show(n: int = 3):
    show_remote.remote(n)


# ====================================================================== finalize
def _passes_judge(it: dict) -> bool:
    v = it.get("verdict")
    return bool(v and v.get("grounded") and v.get("correct") and v.get("complete")
                and v.get("well_formed") and (v.get("score") or 0) >= 4)


def _norm(s: str) -> str:
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _evidence_ok(evidence: str, passage: str) -> bool:
    e, p = _norm(evidence), _norm(passage)
    if not e:
        return False
    if e in p:
        return True
    ew = e.split()
    pw = set(p.split())
    return len(ew) > 0 and sum(w in pw for w in ew) / len(ew) >= 0.9


def _has_pasted_quote(answer: str) -> bool:
    """Answer contains a quoted span of 8+ words (copied evidence instead of an answer)."""
    import re
    return any(len(q.split()) >= 8 for q in re.findall(r'["“]([^"”]+)["”]', answer))


def _meta_reference(it: dict) -> bool:
    """Answer talks about the passage/questions instead of the content (weak-generator artefact)."""
    import re
    a = it["answer"].lower()
    if it["task"] == "summary":
        return bool(re.match(r"\s*(this|the) (passage|text|document|excerpt)\b", a)
                    or re.search(r"\b(the|these|three|two) (questions|items)\b|\bquestion[s]? (cover|ask|probe)", a))
    if it["task"] == "qa":
        return bool(re.search(r"\b(the|this) (passage|text|excerpt) (states|says|notes|explains|indicates|mentions|describes)", a))
    return False


def _sentences(text: str) -> int:
    import re
    parts = [x for x in re.split(_SENT_SPLIT, text.strip()) if x.strip()]
    merged: list[str] = []
    for x in parts:
        if merged and re.search(_ABBREV_END, merged[-1]):
            merged[-1] += " " + x
        else:
            merged.append(x)
    return len(merged)


def _summary_format_ok(style: str, text: str) -> bool:
    import re
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if style == "one_sentence":
        return len(lines) == 1 and _sentences(text) == 1 and len(text.split()) <= 50
    if style == "three_bullets":
        return len(lines) == 3 and all(l.startswith("- ") for l in lines)
    if style == "key_points_numbered":
        return 2 <= len(lines) <= 4 and all(re.match(rf"{i + 1}\. ", l) for i, l in enumerate(lines))
    # short_paragraph / plain_english
    return len(lines) == 1 and 2 <= _sentences(text) <= 3


_LEAK_WORDS = ("another passage", "other passage", "different passage", "previous passage",
               "next passage", "passage above", "passage below")


def _names(text: str) -> set[str]:
    """Capitalized non-initial words (proper-noun-ish), lowercased."""
    import re
    out = set()
    for sent in re.split(r"(?<=[.!?])\s+", text):
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]+", sent)
        for t in toks[1:]:
            if t[0].isupper() and len(t) > 2 and not t.isupper():
                out.add(t.lower())
    return out


def _leaks(it: dict, own: str, neighbours: list[str]) -> bool:
    """Item borrows from a neighbouring passage packed into the same request."""
    text = it["answer"] if it["task"] == "summary" else it["question"] + " " + it["answer"]
    if any(w in text.lower() for w in _LEAK_WORDS):
        return True
    own_l = own.lower()
    missing = {n.removesuffix("'s").removesuffix("’s") for n in _names(text)}
    missing = {n for n in missing if len(n) > 2 and n not in own_l}
    hits = {n for n in missing if any(n in nb.lower() for nb in neighbours)}
    return len(hits) >= 2


def _normalize_summary(style: str, text: str) -> str:
    """Put inline '1. a 2. b' / '- a - b' lists on separate lines."""
    import re
    t = text.strip()
    if style == "key_points_numbered" and "\n" not in t:
        t = "\n".join(x.strip() for x in re.split(r"\s+(?=\d+\.\s)", t) if x.strip())
    if style == "three_bullets" and "\n" not in t:
        t = "\n".join(x.strip() for x in re.split(r"\s+(?=- )", t) if x.strip())
    if style == "three_bullets":
        t = "\n".join("- " + l.strip()[2:].strip() if l.strip()[:2] in ("* ", "• ") else l.strip()
                      for l in t.splitlines() if l.strip())
    return t


def _sft_len(tok, user: str, answer: str) -> tuple[int, int]:
    pre = len(tok.encode(P.SFT_SYSTEM + "\n" + user + "\n", add_special_tokens=False).ids) + 4
    ans = len(tok.encode(answer, add_special_tokens=False).ids) + 1
    return pre + ans, ans


@app.function(image=image, volumes=VOLUMES, timeout=3600, cpu=8.0, memory=16384)
def finalize_remote(sim_threshold: float = 0.92) -> dict:
    import collections
    import json
    import random

    import numpy as np
    from sentence_transformers import SentenceTransformer

    tok = _tokenizer()
    passages = {p["pid"]: p for p in _load_passages()}
    gens = {g["custom_id"]: g for g in _read_jsonl(GEN_OUT) if g["ok"]}
    judges = {j["custom_id"]: j for j in _read_jsonl(JUDGE_OUT) if j["ok"]}
    drops = collections.Counter()
    items: list[dict] = []
    order = sorted(passages)
    pos = {pid: i for i, pid in enumerate(order)}
    for pid, g in gens.items():
        p = passages[pid]
        i0 = pos[pid]
        neighbours = [passages[q]["text"] for q in order[max(0, i0 - 10): i0 + 11] if q != pid]
        verdicts = {v["id"]: v for v in (judges.get(pid, {}).get("data") or {}).get("verdicts", [])}
        for it in P.items_from_generation(p, g["data"]):
            drops["raw"] += 1
            it["verdict"] = verdicts.get(it["id"])
            if not it["question"] or not it["answer"]:
                drops["empty"] += 1
                continue
            if not _passes_judge(it):
                drops["judge"] += 1
                continue
            if it["task"] == "summary":
                it["answer"] = _normalize_summary(it["summary_style"], it["answer"])
            if it["question_type"] not in P.QUESTION_TYPES and it["task"] == "qa":
                qt = it["question_type"].lower().replace("-", "").replace(" ", "_")
                it["question_type"] = next((t for t in P.QUESTION_TYPES if t.replace("_", "")[:5] == qt.replace("_", "")[:5]), "other")
            if it["difficulty"] not in P.DIFFICULTIES:
                it["difficulty"] = "medium"
            if it["task"] == "summary" and not _summary_format_ok(it["summary_style"], it["answer"]):
                drops["summary_format"] += 1
                continue
            if _leaks(it, p["text"], neighbours):
                drops["cross_passage_leak"] += 1
                continue
            if _meta_reference(it):
                drops["meta_reference"] += 1
                continue
            if _has_pasted_quote(it["answer"]):
                drops["quote_in_answer"] += 1
                continue
            if it["task"] == "qa" and not _evidence_ok(it["evidence"], p["text"]):
                drops["evidence_not_in_passage"] += 1
                continue
            user = P.sft_user_message(it["task"], p["text"], it["question"])
            total, ans = _sft_len(tok, user, it["answer"])
            min_ans = 15 if it["task"] == "summary" else 3
            if total > SEQ_LEN or not (min_ans <= ans <= 300):
                drops["length"] += 1
                continue
            it.update({"pid": pid, "source": p["source"], "user": user, "n_tokens": total,
                       "answer_tokens": ans})
            items.append(it)

    # exact duplicate questions (non-summary) across the whole set
    seen, uniq = set(), []
    for it in items:
        key = _norm(it["question"]) if it["task"] != "summary" else _norm(it["answer"])
        if key in seen:
            drops["exact_dup"] += 1
            continue
        seen.add(key)
        uniq.append(it)
    items = uniq

    # embedding near-dup removal: questions for QA, answers for summaries; keep higher judge score
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    for group in ("question", "summary"):
        idx = [i for i, it in enumerate(items) if (it["task"] == "summary") == (group == "summary")]
        texts = [items[i]["answer"] if group == "summary" else items[i]["question"] for i in idx]
        if not texts:
            continue
        emb = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        order = sorted(range(len(idx)), key=lambda k: -(items[idx[k]]["verdict"]["score"]))
        kept: list[int] = []
        kept_emb = np.zeros((0, emb.shape[1]), dtype=np.float32)
        removed = set()
        for k in order:
            if kept_emb.shape[0] and float((kept_emb @ emb[k]).max()) > sim_threshold:
                removed.add(idx[k])
                continue
            kept.append(k)
            kept_emb = np.vstack([kept_emb, emb[k:k + 1]])
        drops[f"near_dup_{group}"] += len(removed)
        items = [it for i, it in enumerate(items) if i not in removed] if removed else items

    # split by passage (no passage shared between train and val)
    rng = random.Random(SEED)
    pids = sorted({it["pid"] for it in items})
    rng.shuffle(pids)
    val_p = set(pids[: max(1, int(len(pids) * VAL_FRACTION))])
    splits = {"train": [], "val": []}
    for it in items:
        rec = {"id": f"{it['pid']}-{it['id']}", "task": it["task"], "source": it["source"],
               "question_type": it["question_type"], "difficulty": it["difficulty"],
               "judge_score": it["verdict"]["score"], "n_tokens": it["n_tokens"],
               "messages": [{"role": "system", "content": P.SFT_SYSTEM},
                            {"role": "user", "content": it["user"]},
                            {"role": "assistant", "content": it["answer"]}]}
        splits["val" if it["pid"] in val_p else "train"].append(rec)
    for name, rows in splits.items():
        rng.shuffle(rows)
        _write_jsonl(f"{FINAL_DIR}/{name}.jsonl", rows)

    allr = splits["train"] + splits["val"]
    first3 = collections.Counter(" ".join(_norm(r["messages"][1]["content"].split("Question:")[-1]).split()[:3])
                                 for r in allr if r["task"] != "summary")
    stats = {"drops": dict(drops), "train": len(splits["train"]), "val": len(splits["val"]),
             "by_task": dict(collections.Counter(r["task"] for r in allr)),
             "by_source": dict(collections.Counter(r["source"] for r in allr)),
             "by_question_type": dict(collections.Counter(r["question_type"] for r in allr)),
             "by_difficulty": dict(collections.Counter(r["difficulty"] for r in allr)),
             "top_question_openings": first3.most_common(15),
             "mean_tokens": sum(r["n_tokens"] for r in allr) / max(1, len(allr))}
    with open(f"{FINAL_DIR}/stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    volume.commit()
    print(json.dumps(stats, indent=2))
    return stats


@app.local_entrypoint()
def finalize(sim_threshold: float = 0.92):
    finalize_remote.remote(sim_threshold)


# ====================================================================== tokenize
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'system' %}<|system|>{{ m['content'] }}\n"
    "{% elif m['role'] == 'user' %}<|user|>{{ m['content'] }}\n"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}{{ eos_token }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@app.function(image=image, volumes=VOLUMES, timeout=1800, cpu=4.0, memory=8192)
def tokenize_remote() -> dict:
    """<|bos|><|system|>S\\n<|user|>U\\n<|assistant|>A<|eos|> ; loss only on A<|eos|>."""
    import json
    import os

    import numpy as np

    tok = _tokenizer()
    sid = {t: tok.token_to_id(t) for t in ("<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>")}
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    os.makedirs(TOKENIZED_DIR, exist_ok=True)
    stats = {"special_ids": sid}
    for split in ("train", "val"):
        ids_all, mask_all, offsets = [], [], [0]
        n_tok = n_ans = longest = 0
        for r in _read_jsonl(f"{FINAL_DIR}/{split}.jsonl"):
            m = {x["role"]: x["content"] for x in r["messages"]}
            prompt = ([sid["<|bos|>"], sid["<|system|>"]] + enc(m["system"] + "\n")
                      + [sid["<|user|>"]] + enc(m["user"] + "\n") + [sid["<|assistant|>"]])
            target = enc(m["assistant"]) + [sid["<|eos|>"]]
            seq = prompt + target
            assert len(seq) <= SEQ_LEN, (r["id"], len(seq))
            ids_all.extend(seq)
            mask_all.extend([0] * len(prompt) + [1] * len(target))
            offsets.append(len(ids_all))
            n_tok += len(seq)
            n_ans += len(target)
            longest = max(longest, len(seq))
        np.save(f"{TOKENIZED_DIR}/{split}_ids.npy", np.asarray(ids_all, dtype=np.uint16))
        np.save(f"{TOKENIZED_DIR}/{split}_mask.npy", np.asarray(mask_all, dtype=np.uint8))
        np.save(f"{TOKENIZED_DIR}/{split}_offsets.npy", np.asarray(offsets, dtype=np.int64))
        stats[split] = {"examples": len(offsets) - 1, "tokens": n_tok, "loss_tokens": n_ans,
                        "max_len": longest, "mean_len": n_tok / max(1, len(offsets) - 1)}
    # round-trip check on the first train example
    ids = np.load(f"{TOKENIZED_DIR}/train_ids.npy")
    off = np.load(f"{TOKENIZED_DIR}/train_offsets.npy")
    stats["decoded_example"] = tok.decode(ids[off[0]:off[1]].tolist(), skip_special_tokens=False)[:1500]
    with open(f"{TOKENIZED_DIR}/chat_template.jinja", "w") as fh:
        fh.write(CHAT_TEMPLATE)
    with open(f"{TOKENIZED_DIR}/stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    volume.commit()
    print(json.dumps(stats, indent=2))
    return stats


@app.local_entrypoint()
def tokenize():
    tokenize_remote.remote()


@app.function(image=image, secrets=GEMINI_SECRETS, timeout=300)
def quota_remote(model: str) -> str:
    """One tiny request; print the full error (incl. quota metric/limit) if it fails."""
    from google import genai
    client = genai.Client(api_key=_gemini_key())
    try:
        r = client.models.generate_content(model=model, contents="Reply OK.")
        msg = f"OK {r.text!r}"
    except Exception as e:  # noqa: BLE001
        msg = str(e)
    print(msg)
    return msg


@app.local_entrypoint()
def quota(model: str = "gemini-3.5-flash-lite"):
    quota_remote.remote(model)


# ====================================================================== OpenAI (Batch API)
# One passage per request (no packing -> no cross-passage leakage), strict JSON-schema output,
# submitted through the Batch API (50% cheaper, no RPM limits). Resumable: in-flight batch ids
# are stored on the volume, and only passages without an ok row are (re)submitted.
OA_PRICES = {"gpt-5-nano": (0.05, 0.40), "gpt-5-mini": (0.25, 2.00), "gpt-4o-mini": (0.15, 0.60),
             "gpt-4.1-mini": (0.40, 1.60)}   # $/1M (in, out), standard
OA_STATE = f"{SFT_DIR}/openai_batches.json"


def _openai_key() -> str:
    import os
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    cands = [v for k, v in os.environ.items() if "OPENAI" in k.upper()]
    if len(cands) == 1:
        return cands[0]
    raise RuntimeError("OpenAI key not found in the openai-secret env vars")


def _oa_body(model: str, system: str, user: str, name: str, schema: dict, effort: str,
             max_out: int) -> dict:
    return {"model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "schema": schema, "strict": True}},
            "max_completion_tokens": max_out,
            **({"reasoning_effort": effort} if model.startswith("gpt-5") else {"temperature": 0.8 if name == "sft_generation" else 0.0})}


def _oa_gen_requests(model: str, effort: str, limit: int) -> list[tuple[str, dict]]:
    done = _done_pids(GEN_OUT)
    todo = [p for p in _load_passages() if p["pid"] not in done]
    if limit:
        todo = todo[:limit]
    return [(p["pid"], _oa_body(model, P.GEN_SYSTEM, P.gen_user_prompt(p["text"], p["source"], p["assignment"]),
                                "sft_generation", P.GEN_SCHEMA, effort, 8000)) for p in todo]


def _oa_judge_requests(model: str, effort: str, limit: int) -> list[tuple[str, dict]]:
    passages = {p["pid"]: p for p in _load_passages()}
    done = _done_pids(JUDGE_OUT)
    out = []
    for pid, g in _latest_ok(GEN_OUT).items():
        if pid in done:
            continue
        items = P.items_from_generation(passages[pid], g["data"])
        if items:
            out.append((pid, _oa_body(model, P.JUDGE_SYSTEM, P.judge_user_prompt(passages[pid]["text"], items),
                                      "sft_judgement", P.JUDGE_SCHEMA, effort, 8000)))
    return out[:limit] if limit else out


def _oa_cost(model: str, tin: float, tout: float, batch: bool = True) -> float:
    pin, pout = OA_PRICES.get(model, OA_PRICES["gpt-5-mini"])
    return (tin * pin + tout * pout) / 1e6 * (0.5 if batch else 1.0)


def _oa_run(kind: str, reqs: list[tuple[str, dict]], out_path: str, model: str, chunk: int,
            inflight: int, poll: int = 30) -> dict:
    import io
    import json
    import os
    import time

    from openai import OpenAI

    client = OpenAI(api_key=_openai_key())
    state = json.load(open(OA_STATE)) if os.path.exists(OA_STATE) else {}
    running: list[str] = list(state.get(kind, []))       # resumed in-flight batches
    if running:   # their passages will be ingested from the resumed batches, don't resubmit them
        skip = set()
        for bid in running:
            b = client.batches.retrieve(bid)
            skip |= {json.loads(l)["custom_id"] for l in client.files.content(b.input_file_id).text.splitlines() if l.strip()}
        reqs = [r for r in reqs if r[0] not in skip]
        print(f"[{kind}] resuming {len(running)} in-flight batch(es)", flush=True)
    queue = [reqs[i:i + chunk] for i in range(0, len(reqs), chunk)]
    tot = {"batches": 0, "ok": 0, "bad": 0, "in_tokens": 0, "out_tokens": 0, "reasoning_tokens": 0}

    def save():
        state[kind] = running
        json.dump(state, open(OA_STATE, "w"))
        volume.commit()

    def ingest(b) -> None:
        rows = []
        for fid in (b.output_file_id, b.error_file_id):
            if fid:
                rows += [json.loads(l) for l in client.files.content(fid).text.splitlines() if l.strip()]
        with open(out_path, "a", encoding="utf-8") as fh:
            for r in rows:
                pid = r["custom_id"]
                body = ((r.get("response") or {}).get("body")) or {}
                u = body.get("usage") or {}
                tot["in_tokens"] += u.get("prompt_tokens", 0)
                tot["out_tokens"] += u.get("completion_tokens", 0)
                tot["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                ch = (body.get("choices") or [{}])[0]
                data = _parse_json((ch.get("message") or {}).get("content") or "")
                ok = bool(data) and ch.get("finish_reason") == "stop"
                tot["ok" if ok else "bad"] += 1
                fh.write(json.dumps({"custom_id": pid, "ok": ok, "data": data if ok else None,
                                     "err": None if ok else str(r.get("error") or ch.get("finish_reason"))},
                                    ensure_ascii=False) + "\n")
        tot["batches"] += 1

    while queue or running:
        while queue and len(running) < inflight:
            part = queue.pop(0)
            buf = io.BytesIO("".join(json.dumps({"custom_id": cid, "method": "POST",
                                                 "url": "/v1/chat/completions", "body": body}) + "\n"
                                     for cid, body in part).encode())
            buf.name = f"{kind}.jsonl"
            f = client.files.create(file=buf, purpose="batch")
            b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions",
                                      completion_window="24h", metadata={"kind": kind})
            running.append(b.id)
            save()
            print(f"[{kind}] submitted {b.id} ({len(part)} requests); {len(queue)} chunk(s) queued", flush=True)
        time.sleep(poll)
        for bid in list(running):
            b = client.batches.retrieve(bid)
            if b.status not in ("completed", "failed", "expired", "cancelled"):
                continue
            rc = b.request_counts
            print(f"[{kind}] {bid} {b.status} completed={rc.completed if rc else '?'} "
                  f"failed={rc.failed if rc else '?'} errors={b.errors}", flush=True)
            ingest(b)
            running.remove(bid)
            save()
            if b.status == "failed" and b.errors and "token_limit" in str(b.errors):
                print(f"[{kind}] queue token limit hit; waiting 5 min, inflight -> 1", flush=True)
                inflight = 1
                time.sleep(300)
            cost = _oa_cost(model, tot["in_tokens"], tot["out_tokens"])
            print(f"[{kind}] progress {tot} cost_so_far=${cost:.3f}", flush=True)
    tot["cost_usd"] = round(_oa_cost(model, tot["in_tokens"], tot["out_tokens"]), 4)
    print(f"[{kind}] DONE {tot}", flush=True)
    return tot


@app.function(image=image, volumes=VOLUMES, secrets=OPENAI_SECRETS, timeout=24 * 3600)
def oa_generate_remote(model: str, effort: str, chunk: int, inflight: int, limit: int) -> dict:
    reqs = _oa_gen_requests(model, effort, limit)
    print(f"[oa-gen] {len(reqs)} passages to generate with {model} (effort={effort})", flush=True)
    return _oa_run("gen", reqs, GEN_OUT, model, chunk, inflight)


@app.local_entrypoint()
def oa_generate(model: str = "gpt-5-nano", effort: str = "low", chunk: int = 400, inflight: int = 2,
                limit: int = 0):
    oa_generate_remote.remote(model, effort, chunk, inflight, limit)


@app.function(image=image, volumes=VOLUMES, secrets=OPENAI_SECRETS, timeout=24 * 3600)
def oa_judge_remote(model: str, effort: str, chunk: int, inflight: int, limit: int) -> dict:
    reqs = _oa_judge_requests(model, effort, limit)
    print(f"[oa-judge] {len(reqs)} passages to judge with {model} (effort={effort})", flush=True)
    return _oa_run("judge", reqs, JUDGE_OUT, model, chunk, inflight)


@app.local_entrypoint()
def oa_judge(model: str = "gpt-5-nano", effort: str = "low", chunk: int = 400, inflight: int = 2,
             limit: int = 0):
    oa_judge_remote.remote(model, effort, chunk, inflight, limit)


@app.function(image=image, volumes=VOLUMES, secrets=OPENAI_SECRETS, timeout=900)
def oa_pilot_remote(model: str = "gpt-5-nano", effort: str = "low", n: int = 4, gen_model: str = "") -> dict:
    """Synchronous (non-batch) pilot on n not-yet-generated passages: prints items, verdicts and the
    measured tokens per passage, and extrapolates the cost of the full remaining run. Writes nothing."""
    import json

    from openai import OpenAI

    client = OpenAI(api_key=_openai_key())
    names = sorted(m.id for m in client.models.list() if "nano" in m.id or "mini" in m.id)
    print("models (nano/mini) visible to key:", names, flush=True)
    passages = {p["pid"]: p for p in _load_passages()}
    gen_model = gen_model or model
    gen_reqs = _oa_gen_requests(gen_model, effort, 0)
    n_remaining = len(gen_reqs)
    use = {"gen": [0, 0, 0], "judge": [0, 0, 0]}

    def add(k, u):
        use[k][0] += u.prompt_tokens
        use[k][1] += u.completion_tokens
        d = u.completion_tokens_details
        use[k][2] += (d.reasoning_tokens or 0) if d else 0

    for pid, body in gen_reqs[:n]:
        r = client.chat.completions.create(**body)
        add("gen", r.usage)
        items = P.items_from_generation(passages[pid], json.loads(r.choices[0].message.content))
        jr = client.chat.completions.create(**_oa_body(
            model, P.JUDGE_SYSTEM, P.judge_user_prompt(passages[pid]["text"], items),
            "sft_judgement", P.JUDGE_SCHEMA, effort, 8000))
        add("judge", jr.usage)
        verdicts = {v["id"]: v for v in json.loads(jr.choices[0].message.content)["verdicts"]}
        print("=" * 90, f"\n{pid} [{passages[pid]['source']}] {passages[pid]['text'][:300]}...", flush=True)
        for it in items:
            v = verdicts.get(it["id"], {})
            print(f"--- [{it['task']}/{it['question_type']}] keep={_passes_judge({**it, 'verdict': v})} "
                  f"score={v.get('score')}\nQ: {it['question']}\nA: {it['answer']}\nJ: {v.get('reason')}",
                  flush=True)
    k = max(1, min(n, n_remaining))
    per = {key: [x / k for x in v] for key, v in use.items()}     # [in, out, of which reasoning]
    def proj(batch):
        return (_oa_cost(gen_model, per["gen"][0] * n_remaining, per["gen"][1] * n_remaining, batch)
                + _oa_cost(model, per["judge"][0] * n_remaining, per["judge"][1] * n_remaining, batch))
    rep = {"gen_model": gen_model, "judge_model": model, "remaining_passages": n_remaining,
           "tokens_per_passage_[in,out,reasoning]": per,
           "projected_in_tokens": int((per["gen"][0] + per["judge"][0]) * n_remaining),
           "projected_out_tokens": int((per["gen"][1] + per["judge"][1]) * n_remaining),
           "projected_cost_batch_usd": round(proj(True), 3),
           "projected_cost_standard_usd": round(proj(False), 3),
           "pilot_cost_usd": round(_oa_cost(gen_model, *use["gen"][:2], False) + _oa_cost(model, *use["judge"][:2], False), 4)}
    print(json.dumps(rep, indent=2), flush=True)
    return rep


@app.local_entrypoint()
def oa_pilot(model: str = "gpt-5-nano", effort: str = "low", n: int = 4, gen_model: str = ""):
    oa_pilot_remote.remote(model, effort, n, gen_model)
