"""Prompts, schemas and diversity knobs for the SFT (grounded QA + summarization) dataset.

Generator + judge: Gemini (model chosen at run time, see sft_app.py generate/judge).
Pure Python (no Modal / API imports) so it can be unit-checked locally.
"""

from __future__ import annotations

import json
import random

# System prompt baked into every SFT example (what the 125M model sees at train/inference).
SFT_SYSTEM = ("You are a careful legal and financial assistant. Use only the information "
              "in the provided text. If the text does not contain the answer, say so.")

# ---------------------------------------------------------------- diversity knobs
QUESTION_TYPES: dict[str, str] = {
    "factual_detail": "a specific fact stated in the text (what/which)",
    "numeric_or_date": "a number, amount, percentage, date or time period stated in the text",
    "entity_role": "who did something, or the role/relationship of a party, court, company or person",
    "definition_term": "what a term, concept, rule or provision means as used in the text",
    "cause_reason": "why something happened or why a decision/statement was made (reason given in the text)",
    "outcome_holding": "the result, decision, holding, conclusion or effect described in the text",
    "condition_requirement": "a condition, requirement, exception or circumstance under which something applies",
    "comparison_contrast": "how two things in the text differ or relate to each other",
    "multi_hop": "a question that needs combining two or more separate statements in the text",
    "implication": "what directly follows from the text (an inference fully supported by the text, no outside facts)",
}

QUESTION_STYLES: tuple[str, ...] = (
    "a direct wh-question",
    "an imperative request starting with a verb such as Explain / Identify / Describe / List",
    "a question phrased the way a busy lawyer or analyst would type it",
    "a yes/no question whose answer must also give the supporting reason",
    "a question that names the specific party, company or provision it is about",
    "a short, plain-English question from a non-expert",
)

DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")

SUMMARY_STYLES: dict[str, str] = {
    "one_sentence": "exactly one sentence (max ~40 words) capturing the main point",
    "three_bullets": "exactly three bullet points, each starting with '- ', each one sentence",
    "short_paragraph": "a 2-3 sentence paragraph",
    "plain_english": "2-3 sentences in plain English for a non-expert, avoiding jargon",
    "key_points_numbered": "a numbered list of 2-4 key points ('1. ', '2. ' ...)",
}

SUMMARY_INSTRUCTIONS: dict[str, tuple[str, ...]] = {
    "one_sentence": (
        "Summarize the following text in one sentence.",
        "Give me a one-sentence summary of this passage.",
        "In a single sentence, what is this text about?",
        "Condense this passage into one sentence.",
    ),
    "three_bullets": (
        "Summarize the following text in three bullet points.",
        "Give three bullet points covering the key information in this passage.",
        "What are the three main takeaways from this text? Use bullet points.",
        "Break this passage down into 3 short bullets.",
    ),
    "short_paragraph": (
        "Summarize the following passage in a short paragraph.",
        "Write a brief summary (2-3 sentences) of this text.",
        "Provide a concise summary of the passage below.",
        "What does this passage say? Summarize it briefly.",
    ),
    "plain_english": (
        "Explain this passage in plain English for someone without specialist knowledge.",
        "Summarize this text in simple, everyday language.",
        "Rewrite the gist of this passage so a non-expert can understand it.",
        "In plain terms, what is this text saying?",
    ),
    "key_points_numbered": (
        "List the key points of the following text as a numbered list.",
        "What are the main points of this passage? Number them.",
        "Summarize the passage below as a short numbered list of key points.",
        "Extract the key points from this text in a numbered list.",
    ),
}

# Source-specific question-type weights (legal opinions vs filings vs general web).
_TYPE_WEIGHTS: dict[str, dict[str, float]] = {
    "case-law": {"outcome_holding": 2.0, "cause_reason": 1.6, "entity_role": 1.4,
                 "condition_requirement": 1.3, "multi_hop": 1.2},
    "sec": {"numeric_or_date": 2.0, "factual_detail": 1.4, "condition_requirement": 1.3,
            "cause_reason": 1.2, "multi_hop": 1.2},
    "fineweb-edu": {"definition_term": 1.6, "cause_reason": 1.4, "comparison_contrast": 1.3},
}

UNANSWERABLE_RATE = 0.35   # fraction of passages that also get one "not in the text" question
N_QA = 3                   # answerable questions per passage


def make_assignment(passage_id: str, source: str, seed: int = 1337) -> dict:
    """Deterministic per-passage diversity assignment (types, styles, difficulty, summary style)."""
    rng = random.Random(f"{seed}:{passage_id}")
    weights = _TYPE_WEIGHTS.get(source, {})
    types = list(QUESTION_TYPES)
    chosen: list[str] = []
    while len(chosen) < N_QA:
        w = [weights.get(t, 1.0) if t not in chosen else 0.0 for t in types]
        chosen.append(rng.choices(types, weights=w, k=1)[0])
    diffs = list(DIFFICULTIES)
    rng.shuffle(diffs)
    styles = rng.sample(QUESTION_STYLES, k=N_QA)
    summary_style = rng.choice(list(SUMMARY_STYLES))
    return {
        "qa": [{"question_type": t, "difficulty": d, "style": s}
               for t, d, s in zip(chosen, diffs, styles)],
        "unanswerable": rng.random() < UNANSWERABLE_RATE,
        "summary_style": summary_style,
        "summary_instruction": rng.choice(SUMMARY_INSTRUCTIONS[summary_style]),
    }


# ---------------------------------------------------------------- generator
GEN_SYSTEM = """You write supervised fine-tuning data for a small legal/financial language model.
You are given one passage from a US court opinion, an SEC filing, or an educational web page.
Every answer you write must be fully supported by the passage alone. Never use outside knowledge,
never guess, never add facts, names, numbers or dates that are not in the passage.

Rules for questions:
- Each question must be answerable from the passage by a reader who only sees the passage.
- Make questions self-contained: name the party/company/provision instead of saying "it" or "this case".
- Do not quote long spans of the passage in the question. Do not start every question the same way.
- Avoid trivial questions about formatting, page numbers, citations-only or the document's title.

Rules for answers:
- 1-4 sentences, complete and specific, in fluent professional English.
- Lead with the answer itself. Do not begin with "According to the passage" or "The passage states".
- For yes/no questions, start with Yes or No and then give the supporting reason.
- "evidence" must be a short verbatim span (copied exactly) from the passage that supports the answer.
- NEVER put quotation marks, quoted passage text or the evidence inside "answer". The answer is written
  in your own words; the evidence goes ONLY in the "evidence" field.
- Do not overclaim: if the passage says "generally", "may", "approximately" or "some", the answer must
  keep that qualification. A yes/no answer must match the passage exactly (use "Not necessarily" if needed).

Rules for the unanswerable question (only when requested):
- A natural, on-topic question a user might plausibly ask, whose answer is NOT in the passage
  (e.g. a detail, amount, date, outcome or party that the passage does not mention).
- Its answer must clearly say the text does not provide that information, then in one sentence
  mention what the text does say that is closest to the question. "evidence" is an empty string.

- Never refer to "the passage", "the text" or "the document" in a QA answer; just state the facts.

Rules for the summary:
- Summarize the CONTENT of the passage itself (its facts, parties, numbers, decisions), as if the
  questions above did not exist. Never mention questions, items, answers or "the passage"/"the text".
- Faithful to the passage: no claims that are not in it. Cover the most important points.
- Follow the requested format exactly (sentence count, bullets or numbering).
- Start directly with the subject matter, e.g. "The Company's capital ratios exceeded..." -
  never with "This passage", "The passage", "The text" or "This document"."""

GEN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "qa": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question_type": {"type": "string"},
                    "difficulty": {"type": "string"},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["question_type", "difficulty", "question", "answer", "evidence"],
                "additionalProperties": False,
            },
        },
        "unanswerable": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
                "required": ["question", "answer"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["qa", "unanswerable", "summary"],
    "additionalProperties": False,
}


def gen_user_prompt(passage: str, source: str, a: dict) -> str:
    kind = {"case-law": "a US court opinion", "sec": "an SEC filing",
            "fineweb-edu": "an educational web page"}.get(source, "a document")
    lines = [f"Passage (from {kind}):", "<passage>", passage, "</passage>", "",
             f"Write exactly {len(a['qa'])} question-answer pairs in the \"qa\" array, in this order:"]
    for i, q in enumerate(a["qa"], 1):
        lines.append(f"{i}. type={q['question_type']} ({QUESTION_TYPES[q['question_type']]}); "
                     f"difficulty={q['difficulty']}; phrase it as {q['style']}.")
    lines.append("If the passage cannot support a requested type, pick a different type that it "
                 "does support and report the type you actually used. Each question must ask about "
                 "a different piece of information.")
    if a["unanswerable"]:
        lines.append('Also write exactly 1 item in the "unanswerable" array.')
    else:
        lines.append('Leave the "unanswerable" array empty.')
    lines.append(f"Finally write \"summary\" as {SUMMARY_STYLES[a['summary_style']]}.")
    return "\n".join(lines)


# ---------------------------------------------------------------- judge
JUDGE_SYSTEM = """You are a strict quality judge for fine-tuning data. You receive a source passage and
numbered items (question/answer pairs, possibly an "unanswerable" item, and a summary).
Judge each item ONLY against the passage. Outside knowledge does not count as support.

For a QA item:
- grounded: every claim in the answer is supported by the passage.
- correct: the answer actually and accurately answers the question.
- complete: nothing essential the passage says about the question is missing.
- well_formed: the question is clear and self-contained, the answer is fluent and not truncated.
For an UNANSWERABLE item:
- grounded/correct are true only if the passage genuinely does NOT answer the question AND the answer
  clearly says the information is not provided (without inventing it).
For a SUMMARY item:
- grounded: no claim beyond the passage; correct: captures the main point; complete: key points
  covered for its length; well_formed: follows the requested format.
score: 1-5 overall usefulness as training data (5 = excellent, 3 = usable but flawed, 1 = harmful).
Write "reason" (one or two sentences) before deciding the verdicts.
Be strict. Typical defects that must FAIL an item (grounded/correct false, score <= 2):
- the answer overclaims or drops a qualifier ("all" vs "generally", "will" vs "may", exact vs approximate);
- a yes/no answer whose yes/no does not match the passage exactly;
- any name, number, date or causal link not in the passage; mixing up parties or amounts.
Defects that make well_formed false: the answer pastes quoted passage text instead of answering in its own
words; the question is vague or not self-contained ("the case", "it"); the instruction does not fit the passage.
Score 5 only for a flawless item, 4 for a minor stylistic issue only. Do not give everything 5."""

JUDGE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string"},
                    "grounded": {"type": "boolean"},
                    "correct": {"type": "boolean"},
                    "complete": {"type": "boolean"},
                    "well_formed": {"type": "boolean"},
                    "score": {"type": "integer"},
                },
                "required": ["id", "reason", "grounded", "correct", "complete", "well_formed", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def judge_user_prompt(passage: str, items: list[dict]) -> str:
    out = ["<passage>", passage, "</passage>", "", "Items to judge:"]
    for it in items:
        if it["task"] == "summary":
            out.append(f"[{it['id']}] SUMMARY (requested format: {SUMMARY_STYLES[it['summary_style']]})\n"
                       f"Summary: {it['answer']}")
        else:
            kind = "UNANSWERABLE" if it["task"] == "unanswerable" else "QA"
            out.append(f"[{it['id']}] {kind}\nQ: {it['question']}\nA: {it['answer']}")
    out.append("")
    out.append(f"Return one verdict per item ({len(items)} total), using the item ids.")
    return "\n".join(out)


def items_from_generation(passage: dict, gen: dict) -> list[dict]:
    """Flatten a generator JSON response into per-item records (without judge fields)."""
    a = passage["assignment"]
    items: list[dict] = []
    for q in gen.get("qa", [])[: N_QA]:
        items.append({"task": "qa", "question_type": q.get("question_type", ""),
                      "difficulty": q.get("difficulty", ""), "question": q.get("question", "").strip(),
                      "answer": q.get("answer", "").strip(), "evidence": q.get("evidence", "").strip()})
    if a["unanswerable"]:
        for q in gen.get("unanswerable", [])[:1]:
            items.append({"task": "unanswerable", "question_type": "unanswerable", "difficulty": "medium",
                          "question": q.get("question", "").strip(), "answer": q.get("answer", "").strip(),
                          "evidence": ""})
    if gen.get("summary", "").strip():
        items.append({"task": "summary", "question_type": "summary", "difficulty": "medium",
                      "summary_style": a["summary_style"], "question": a["summary_instruction"],
                      "answer": gen["summary"].strip(), "evidence": ""})
    for i, it in enumerate(items, 1):
        it["id"] = i
    return items


def sft_user_message(task: str, passage: str, question: str) -> str:
    """The user turn the 125M model is trained on (passage + instruction)."""
    if task == "summary":
        return f"{question}\n\n{passage}"
    return f"Context:\n{passage}\n\nQuestion: {question}"


if __name__ == "__main__":
    a = make_assignment("sec-0001", "sec")
    print(json.dumps(a, indent=2))
    print(gen_user_prompt("Example passage text.", "sec", a))
