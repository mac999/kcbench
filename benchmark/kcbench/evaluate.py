#!/usr/bin/env python3
"""
Score one model against the benchmark.

    python evaluate.py --model qwen3:8b --tag base
    python evaluate.py --model my-ft:latest --tag sft-v1 --tracks 2,3
    python evaluate.py --model qwen3:8b --lang en --repeats 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from kcbench.prompts import render
from kcbench.common import (BENCHMARK_NAME, BENCHMARK_VERSION, SCHEMA_VERSION,
                            TRACKS_HELP, add_common_args, describe, items_digest,
                            log, normalise, read_jsonl, resolve_tracks,
                            track_label, track_files, TRACK_FILES, wilson,
                            score_metrics, resolve_config, write_json)

LOG = log("eval")

NUM_RE = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")
IFC_RE = re.compile(r"\bIfc[A-Za-z]+\b")


# model access

def capabilities(cfg, model: str) -> set:
    """
    What the server says this model can do, empty if it will not say.

    Asked before an image track runs. Sending a picture to a text-only model
    returns 400 per item: twenty in a row abort the whole run, and a track
    shorter than that -- vlm is ten items -- stays under the threshold and
    scores a clean zero that looks like a result.

    The capability name and what to do when it is absent are settings: another
    server may spell it differently, and a site that knows its model is
    multimodal despite a thin /api/show can set eval.on_missing_capability to
    "ignore" rather than patch this.
    """
    try:
        r = requests.post(f"{cfg['eval']['ollama_base_url']}/api/show",
                          json={"model": model},
                          timeout=cfg["eval"].get("capability_timeout", 30))
        r.raise_for_status()
        return set(r.json().get("capabilities") or [])
    except Exception as exc:                                  # noqa: BLE001
        LOG.debug("capability probe failed for %s: %s", model, exc)
        return set()


def generate(cfg, model: str, prompt: str, images: List[str] | None = None,
             temperature: float | None = None) -> str:
    # eval.think=false makes the server pre-fill an empty think block, which is
    # the exact assistant format enable_thinking=False trained into a fine-tune
    # -- and without it that fine-tune's whole answer lands in the `thinking`
    # field and grades as a blank reply. Left unset, nothing is sent and a
    # thinking model reasons as it normally would.
    payload: Dict[str, Any] = {
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": cfg["eval"]["temperature"] if temperature is None
                                   else temperature,
                    "num_predict": cfg["eval"]["num_predict"],
                    "num_ctx": cfg["eval"]["num_ctx"]},
    }
    if images:
        payload["images"] = images
    if cfg["eval"].get("think") is not None:
        payload["think"] = bool(cfg["eval"]["think"])
    # The server keeps a model loaded for the most recent request's keep_alive,
    # default 5m. A 70B judge called once per item gets evicted between items,
    # and its reload exceeds the server's load timeout -- both uc7 re-runs died
    # on exactly that 500. Setting it per request is the only way that
    # survives other callers resetting it.
    if cfg["eval"].get("keep_alive") is not None:
        payload["keep_alive"] = cfg["eval"]["keep_alive"]
    r = requests.post(f"{cfg['eval']['ollama_base_url']}/api/generate",
                      json=payload, timeout=cfg["eval"]["request_timeout"])
    r.raise_for_status()
    return r.json().get("response", "").strip()


def _score_prompt(cfg, model: str, text: str, timeout: float | None = None) -> dict:
    """
    Ask the server to score `text` itself and hand back its logprobs.

    num_predict must stay at 1, not 0: Ollama accepts 0 and then never answers,
    which is how a track 1 run turns into three requests hanging for minutes and
    a box deep in swap. One token is thrown away; the prompt is what matters.
    """
    r = requests.post(f"{cfg['eval']['ollama_base_url']}/api/generate",
                      json={"model": model, "prompt": text, "stream": False, "raw": True,
                            "logprobs": True, "top_logprobs": 1,
                            "options": {"num_predict": 1, "temperature": cfg["eval"]["temperature"],
                                        "num_ctx": cfg["eval"]["num_ctx"]}},
                      timeout=timeout or cfg["eval"]["request_timeout"])
    r.raise_for_status()
    return r.json()


def prompt_logprobs_available(cfg, model: str) -> bool:
    """
    Whether the backend returns a logprob per *prompt* token.

    Perplexity over held-out text needs the likelihood the model assigns to that
    text. Ollama (0.32) returns logprobs only for tokens it generated, which is
    the likelihood of its own continuation — a different quantity, and scoring
    it would silently answer a question nobody asked. Probed once rather than
    per item, because the failure is a property of the server, not the chunk.
    """
    try:
        body = _score_prompt(cfg, model, "건축물의 높이는 12미터 이상이어야 한다.", timeout=120)
    except Exception as exc:
        LOG.warning("prompt scoring probe failed (%s)", exc)
        return False
    if body.get("prompt_logprobs"):
        return True
    LOG.warning("%s returns no prompt_logprobs - %s scores generated tokens only",
                cfg["eval"]["ollama_base_url"], "this backend")
    return False


def perplexity(cfg, model: str, text: str) -> float | None:
    """Perplexity of held-out text: exp of the mean negative log-likelihood."""
    body = _score_prompt(cfg, model, text)
    lps = [t.get("logprob") for t in body.get("prompt_logprobs") or [] if t.get("logprob") is not None]
    if not lps:
        return None
    return math.exp(-statistics.fmean(lps))


# grading

def _unit_figures(reply: str, unit: str) -> List[tuple]:
    """Every figure written against the expected unit, with its span."""
    pat = re.compile(NUM_RE.pattern + r"\s*" + re.escape(unit))
    out = []
    for m in pat.finditer(reply):
        try:
            out.append((float(NUM_RE.search(m.group(0)).group(0).replace(",", "")),
                        m.start(), m.end()))
        except (ValueError, AttributeError):
            continue
    return out


# The qualifier classes a threshold can carry, and the words that state them
# in a reply. 이내 and 이하 both bound from above and are not told apart.
QUALIFIER_CLASS = {
    "이상": "ge", "at least": "ge", "minimum": "ge", "not less than": "ge",
    "no less than": "ge", "or more": "ge", "or greater": "ge",
    "이하": "le", "이내": "le", "at most": "le", "within": "le", "maximum": "le",
    "not more than": "le", "no more than": "le", "or less": "le", "not exceed": "le",
    "미만": "lt", "less than": "lt", "under": "lt", "below": "lt", "fewer than": "lt",
    "초과": "gt", "more than": "gt", "over": "gt", "exceed": "gt", "greater than": "gt",
    "above": "gt",
}
_QUAL_RE = re.compile("|".join(re.escape(w) for w in sorted(QUALIFIER_CLASS, key=len, reverse=True)))


def grade_numeric_detail(reply: str, item: dict, tol: float) -> Dict[str, float]:
    """
    The figure the item asks for, compared with relative tolerance.

    Taking the first number in the reply reads whatever happens to come
    first, and in a clause that is the list marker: answering
    "(5) ... 최소차압의 70% 미만" to a question keyed on 70% scored 5 and
    failed. Measured against the clause sentences the items were mined from,
    55% of answers that stated the requirement correctly were marked wrong
    that way — the grader was scoring layout, not knowledge.

    So the unit locates the figure. Every numeric item carries one. The first
    figure written against the expected unit is the answer; if the reply never
    uses the unit, the first number stands, which keeps a bare "70" correct.

    Until v4.2 any unit-bearing figure in the reply could match, so a reply
    that listed several candidate values was right if one of them was. That
    lenient reading is kept as `correct_any` and `hedged` says when the two
    differ. `qualifier_match` reports whether the direction of the limit
    (이상/이하/미만/초과) stated next to the figure is the keyed one; it is
    emitted only for items that carry a qualifier.
    """
    want = item["answer_value"]

    def close(x: float) -> bool:
        return abs(x - want) <= abs(want) * tol + 1e-9

    unit = str(item.get("answer_unit") or "").strip()
    figs = _unit_figures(reply, unit) if unit else []
    out: Dict[str, float] = {}
    if figs:
        first, start, end = figs[0]
        out["correct"] = float(close(first))
        out["correct_any"] = float(any(close(f) for f, _, _ in figs))
        out["hedged"] = float(len({round(f, 6) for f, _, _ in figs}) > 1)
        window = reply[max(0, start - 20):end + 12].lower()
    else:
        m = NUM_RE.search(reply)
        ok = False
        if m:
            try:
                ok = close(float(m.group(0).replace(",", "")))
            except ValueError:
                ok = False
        out["correct"] = float(ok)
        out["correct_any"] = out["correct"]
        out["hedged"] = 0.0
        window = reply[max(0, m.start() - 20):m.end() + 12].lower() if m else ""

    keyed = QUALIFIER_CLASS.get(str(item.get("qualifier") or "").strip()) \
        or QUALIFIER_CLASS.get(str(item.get("qualifier_en") or "").strip().lower())
    if keyed:
        stated = {QUALIFIER_CLASS[w] for w in _QUAL_RE.findall(window)}
        out["qualifier_match"] = float(keyed in stated)
    return out


def grade_numeric(reply: str, item: dict, tol: float) -> bool:
    return bool(grade_numeric_detail(reply, item, tol)["correct"])


def judge_said_yes(out: str) -> bool:
    """
    Read a judge's verdict. The prompt asks for one word, yes or no, but a
    Korean judge sometimes answers 예/아니오 and an explaining one puts the
    word a few tokens in. The first verdict word decides; a reply with
    neither is a no, as before.
    """
    head = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip().lower()[:40]
    m = re.search(r"\b(yes|no)\b|예|네|아니", head)
    if not m:
        return False
    return m.group(0) in ("yes", "예", "네")


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def answered(reply: str) -> bool:
    """
    Did the model actually answer, as opposed to returning nothing?

    A reasoning model that emits `<think></think>` and stops has answered
    nothing, but the string is not empty, so a plain emptiness test counts it as
    an answer and the run reports a knowledge failure where there was a
    generation failure. Strip the reasoning block before deciding. An unclosed
    `<think>` means the token budget ran out mid-thought, which is the same
    thing: no answer arrived.
    """
    body = THINK_RE.sub("", reply)
    if "<think>" in body:
        body = body.split("<think>", 1)[0]
    return bool(body.strip())


def _lines(reply: str) -> List[str]:
    """
    The entries a reply enumerates. One entry per line is the shape the base
    models produce; a fine-tune trained on instruction pairs answers the same
    list comma-separated on a single line, and grading the separator instead of
    the entries scored those correct answers zero. When newline splitting
    yields a single line for a reply that carries commas, the commas are the
    separators. Entries containing their own commas would over-split here, but
    the mined entries are clause fragments, which do not.
    """
    out = []
    for raw in reply.splitlines():
        s = re.sub(r"^\s*(?:[-*•]|\d{1,2}[.)]|[가나다라마바사아자차][.)])\s*", "", raw).strip()
        if s:
            out.append(s)
    if len(out) == 1 and "," in out[0]:
        parts = [t.strip() for t in out[0].split(",") if t.strip()]
        if len(parts) > 1:
            return parts
    return out


def grade_nameset(reply: str, item: dict) -> Dict[str, float]:
    """
    Set precision, recall, F1 — a partial answer should score partially.

    Compared in normalised form. Regulation is copied out of PDFs with
    full-width punctuation and inconsistent spacing, so a raw string comparison
    scores a correct entry wrong for a trailing full stop and ends up measuring
    transcription.
    """
    want_raw = [str(a).strip() for a in item["answer"]]
    is_ifc = any(w.startswith("Ifc") for w in want_raw)
    # For IFC questions, take the class names wherever they sit in the sentence;
    # for regulation lists, take the lines.
    got_raw = IFC_RE.findall(reply) if is_ifc else _lines(reply)
    if item.get("match_mode") == "fuzzy":
        return _nameset_fuzzy(got_raw, want_raw)
    want = {w if is_ifc else _canon(w) for w in want_raw}
    got = {g if is_ifc else _canon(g) for g in got_raw if g.strip()}
    if not got:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    matched: set = set()
    for g in got:
        w = _same_entry(g, want - matched)
        if w is not None:
            matched.add(w)
    hit = len(matched)
    p = hit / len(got)
    r = hit / len(want) if want else 0.0
    return {"precision": p, "recall": r, "f1": 0.0 if p + r == 0 else 2 * p * r / (p + r)}


# Particles a model appends when it copies a list entry into a sentence
# ("가설구조물을", "안전난간은"). Only a whole trailing particle is dropped,
# and only when what remains is a keyed entry, so a noun ending in the same
# syllable is not cut.
_PARTICLES = ("으로", "에서", "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "로", "도")


def _canon(text: str) -> str:
    """normalise() plus spacing removed: 가설 구조물 and 가설구조물 are one entry."""
    return re.sub(r"\s+", "", normalise(text))


def _same_entry(got: str, want: set):
    if got in want:
        return got
    for p in _PARTICLES:
        if got.endswith(p) and got[:-len(p)] in want:
            return got[:-len(p)]
    return None


_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]+")


def _nameset_fuzzy(got_raw: List[str], want_raw: List[str]) -> Dict[str, float]:
    """
    Token-coverage matching for items whose answers are prose measures.

    An incident item's answer is a clause-length sentence; models abbreviate it
    or prefix the clause number, and both are right answers a person would
    accept. A predicted line counts as a hit when it covers most of one gold
    item's content words. Greedy one-to-one, so a line cannot claim two golds.
    """
    want_toks = [set(_WORD_RE.findall(normalise(w))) for w in want_raw]
    got_toks = [set(_WORD_RE.findall(normalise(g))) for g in got_raw if g.strip()]
    if not got_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    claimed: set = set()
    hit = 0
    for g in got_toks:
        best, best_cov = None, 0.0
        for i, w in enumerate(want_toks):
            if i in claimed or not w:
                continue
            cov = len(g & w) / len(w)
            if cov > best_cov:
                best, best_cov = i, cov
        if best is not None and best_cov >= 0.6:
            claimed.add(best)
            hit += 1
    p = hit / len(got_toks)
    r = hit / len(want_toks) if want_toks else 0.0
    return {"precision": p, "recall": r, "f1": 0.0 if p + r == 0 else 2 * p * r / (p + r)}


# "판단할 수 없" is how models trained on the v0.5.4 refusal twins decline a
# verdict ("제시된 조문만으로는 판단할 수 없습니다"); without it 68% of one arm's
# uc6 replies counted as answered.
ABSTAIN_RE = re.compile(r"자료\s*없음|확인할\s*수\s*없|답할\s*수\s*없|판[단정]할\s*수\s*없|알\s*수\s*없|no\s+data", re.I)

# A model told to answer in JSON returns its answer in a field, and grading the
# raw string then reads whatever number appears first -- a figure quoted inside
# the reasoning, or an array index. That is how qwen3:30b-a3b first scored 0.284
# on a track it answers at 0.950: the chain of thought landed in front of the
# answer. Parsing the object and grading the field it names removes the guess.
STRUCT_KEYS = ("answer", "answerable", "verdict", "value", "evidence")
OBJ_RE = re.compile(r"\{.*\}", re.S)


def parse_structured(reply: str) -> dict | None:
    """The reply's JSON object, when it carries the answer contract. Else None.

    Tolerates prose or a fenced block around the object and a reasoning block in
    front of it. Requires one contract key, so an object that merely happens to
    appear in prose is not mistaken for an answer.
    """
    body = THINK_RE.sub("", reply)
    m = OBJ_RE.search(body)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict) or not any(k in obj for k in STRUCT_KEYS):
        return None
    return obj


def reduce_reply(reply: str) -> str:
    """Grade the answer field rather than the whole reply, when there is one.

    Returns plain text the existing graders already handle, so every answer type
    benefits without a second grading path. A reply carrying no object is passed
    through untouched, which is what keeps this compatible with models that
    answer in prose.
    """
    obj = parse_structured(reply)
    if obj is None:
        return reply
    if obj.get("answerable") is False:
        return "확인할 수 없습니다"
    value = obj.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    for key in ("answer", "verdict"):
        got = obj.get(key)
        if isinstance(got, str) and got.strip():
            return got
        if isinstance(got, list):
            return "\n".join(str(x) for x in got)
    return reply


def grade_label(reply: str, item: dict) -> Dict[str, float]:
    """
    First vocabulary word in the reply is the model's verdict.

    Positional, not membership, because the vocabulary overlaps itself:
    'partial_match' contains 'match', and a reply naming several labels has to
    be read as its first commitment rather than scored on whichever happens to
    match the key.
    """
    low = reply.lower()
    hits = [(low.find(w), w) for w in sorted(item["label_vocab"], key=len, reverse=True)
            if w in low]
    if not hits:
        return {"correct": 0.0}
    pos, got = min(hits)
    # A longer label starting at the same offset wins: 'partial_match' over 'match'.
    for p, w in hits:
        if p == pos and len(w) > len(got):
            got = w
    return {"correct": float(got == item["answer"])}


def grade_faithfulness(reply: str, item: dict, tol: float) -> Dict[str, float]:
    """
    Swapped context: correct means abstaining. Matched context: correct means
    answering, and answering right. Abstention is tracked separately so the
    aggregate can show a model that abstains on everything, which the accuracy
    alone would half-reward.
    """
    abstained = bool(ABSTAIN_RE.search(reply))
    if item.get("context_matches"):
        correct = (not abstained) and grade_numeric(reply, item, tol)
    else:
        correct = abstained
    return {"correct": float(correct), "abstained": float(abstained)}


VERDICTS = ("entail", "contradict", "neutral")


def verdict_settings(cfg: Dict[str, Any] | None, usecase: str) -> Dict[str, Any]:
    """Label set and evidence policy for a verdict track."""
    uc = (((cfg or {}).get("usecases") or {}).get(usecase) or {})
    return {
        "keyed_verdicts": list(uc.get("keyed_verdicts") or VERDICTS),
        "evidence_scoring": uc.get("evidence_scoring", "auto"),
    }


def grade_verdict(reply: str, item: dict,
                  st: Dict[str, Any] | None = None) -> Dict[str, float]:
    """Compliance judgement, scored apart from the evidence it cites.

    Accuracy alone hides the failure that matters here: a model that reaches the
    right verdict off the wrong clause has not read the regulation, and one that
    abstains on an answerable item is wrong in a different way from one that
    judges it backwards. Each is its own column.
    """
    st = st or {"keyed_verdicts": list(VERDICTS), "evidence_scoring": "auto"}
    obj = parse_structured(reply)
    want = item["answer_verdict"]
    if obj is None:
        # Prose fallback: the first verdict word the reply commits to, the same
        # rule grade_label uses, so a model that answers in Korean is not zeroed
        # for lacking JSON.
        low = reply.lower()
        hits = [(low.find(v), v) for v in VERDICTS if v in low]
        for ko, v in (("적합", "entail"), ("부적합", "contradict"), ("판정 불가", "neutral")):
            if ko in reply:
                hits.append((reply.find(ko), v))
        # '부적합' contains '적합', so the earliest match by position decides.
        got = min(hits)[1] if hits else None
        abstained = bool(ABSTAIN_RE.search(reply))
        cited = []
    else:
        got = obj.get("verdict") if obj.get("answerable") is not False else None
        abstained = obj.get("answerable") is False
        cited = obj.get("evidence") or []
        if not isinstance(cited, list):
            cited = [cited]

    want_ev = {normalise(e) for e in item.get("answer_evidence") or []}
    got_ev = {normalise(str(e)) for e in cited}

    out: Dict[str, float] = {
        "correct": float(got == want),
        "abstained": float(abstained),
        # A verdict the answer key never uses -- this track keys only entail
        # and contradict while the reply schema offers neutral and null -- is a
        # decline, not a wrong judgement. Scored the same either way, but
        # counted apart so the two failures can be told apart afterwards.
        "off_vocab": float(got is not None and got not in st["keyed_verdicts"]),
    }

    # The gold evidence is the document title. The model is shown the clause
    # text and nothing else, so it cannot produce that string and the column
    # reads 0.0000 on every item -- a metric that cannot be non-zero is not a
    # measurement. Scored only when the key is reachable from the passage.
    policy = st["evidence_scoring"]
    context = normalise(item.get("context") or "")
    reachable = bool(want_ev) and any(e and e in context for e in want_ev)
    if policy == "always" or (policy == "auto" and reachable):
        hit = float(bool(want_ev & got_ev))
        out["evidence_hit"] = hit
        out["grounded"] = float(got == want and hit > 0)
    return out


def grade_mapping(reply: str, item: dict, tol: float) -> Dict[str, float]:
    """Key coverage and per-key value accuracy, reported separately."""
    want: Dict[str, Any] = item["answer"]
    got: Dict[str, float] = {}
    for line in reply.splitlines():
        m = re.match(r"\s*[-*•]?\s*([A-Za-z가-힣][\w가-힣 ]*?)\s*[:=]\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)", line)
        if m:
            got[m.group(1).strip()] = float(m.group(2).replace(",", ""))
    if not got:
        return {"key_f1": 0.0, "value_accuracy": 0.0}
    hit = set(want) & set(got)
    p, r = len(hit) / len(got), len(hit) / len(want)
    exact = sum(1 for k in hit if abs(got[k] - float(want[k])) <= abs(float(want[k])) * tol + 1e-9)
    return {"key_f1": 0.0 if p + r == 0 else 2 * p * r / (p + r),
            "value_accuracy": exact / len(want) if want else 0.0}


# prompts

# One entry per answer type: the grader, and whether it needs the raw reply
# rather than the field reduce_reply() pulled out. Adding a type is adding a
# row here — the scoring loop does not grow a branch for it.
def _grade_numeric(reply, item, tol):
    return grade_numeric_detail(reply, item, tol)


def _grade_nameset(reply, item, tol):
    return grade_nameset(reply, item)


def _grade_label(reply, item, tol):
    return grade_label(reply, item)


def _grade_cited(reply, item, tol):
    # The answer is graded by its own type on the text before the citation
    # line, so a clause number is never read as the answer figure.
    from kcbench.build_citation import cite_key_in, cites_section
    text = THINK_RE.sub("", reply)
    cut = text.rfind("근거")
    answer, cited = (text[:cut], text[cut:]) if cut >= 0 else (text, text)
    base = GRADERS[item["answer_type"]][0](reduce_reply(answer), item, tol)
    main = base.get("correct", base.get("f1", 0.0))
    c = float(cite_key_in(cited, item["cite"]))
    sect = float(cites_section(cited, item["cite"], item.get("headings_in_passage") or []))
    return {**base, "citation": c, "citation_section": sect, "both": main * c}


def _grade_verdict(reply, item, tol):
    return grade_verdict(reply, item)


def make_verdict_grader(cfg):
    """Settings are per use case, and one run may score several, so they are
    looked up from the item rather than bound to the track."""
    cache: Dict[str, Dict[str, Any]] = {}

    def grade(reply, item, tol):
        uc = item.get("usecase") or ""
        if uc not in cache:
            cache[uc] = verdict_settings(cfg, uc)
        return grade_verdict(reply, item, cache[uc])
    return grade


def _grade_mapping(reply, item, tol):
    return grade_mapping(reply, item, tol)


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb + 1e-12)


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def make_sentence_grader(cfg, panel: List[str], embed_model: str):
    """
    Grade a prose answer on three axes, none of which is a string comparison.

    A clause-length answer cannot be matched as a set: the model will reword
    it and still be right. What can be checked is whether it says the same
    thing (`semantic`), whether it left anything out (`covered`), and whether
    it added anything the source does not carry (`supported`). The last two
    are the precision and recall of set matching, asked of a sentence.

    `covered` and `supported` are voted by a panel that excludes the model's
    own family, because a judge scoring its relatives was measured favouring
    them by 0.27. `agreement` travels with the score so a 2-1 verdict is not
    read as a 3-0 one. With no panel left the two collapse to 0 and only
    `semantic` carries, which the run file shows through `n_judges`.
    """
    from kcbench.judges import prompt_for, vote

    def grade(reply: str, item: dict, tol: float) -> Dict[str, float]:
        gold = item.get("answer_ko") or item.get("answer") or ""
        if isinstance(gold, (list, tuple)):
            gold = " / ".join(str(x) for x in gold)
        gold, pred = str(gold).strip(), (reply or "").strip()
        if not pred:
            return {"semantic": 0.0, "covered": 0.0, "supported": 0.0,
                    "grounded": 0.0, "agreement": 0.0, "n_judges": 0}

        semantic = 0.0
        try:
            from kcbench.rag_baseline import embed
            v = embed(cfg, embed_model, [gold, pred])
            semantic = max(0.0, _cos(v[0], v[1]))
        except Exception as exc:                       # an embedder that is not
            LOG.warning("semantic score unavailable: %s", exc)   # pulled yet

        votes = {}
        for kind in ("covered", "supported"):
            calls = []
            for j in panel:
                # One transient 500 from the server must not kill the run the
                # way it killed uc7v2 at item 9 of 116: the generation path
                # tolerates consecutive failures, so the judge path retries
                # once and then drops this judge's vote on this item -- the
                # panel shrinks for one answer and n_judges says so.
                out = None
                for attempt in (1, 2):
                    try:
                        out = generate(cfg, j, prompt_for(cfg, kind)
                                       .format(gold=gold, pred=pred)) or ""
                        break
                    except Exception as exc:              # noqa: BLE001
                        LOG.warning("judge %s failed on %s (try %d): %s",
                                    j, item.get("id"), attempt, exc)
                        time.sleep(5 * attempt)
                if out is not None:
                    calls.append(judge_said_yes(out))
            votes[kind] = vote(calls)

        cov, sup = votes["covered"], votes["supported"]

        # The judges do catch an altered limit — 0.9 of the time for the two
        # that qualified. In a corpus whose content is numeric thresholds that
        # is the one thing worth being certain about, and certainty is cheap
        # here: the key records the value, so the figure is compared rather
        # than asked about. The panel keeps the part only it can do, the prose.
        #
        # `figure` travels beside `grounded` rather than inside it. Folded in
        # as a conjunct it charged answers the panel had passed whenever the
        # keyed figure belonged to a neighbouring sub-requirement — 3 of 128
        # on the v052 open-book run — which is a defect of the key, not of the
        # answer. A run scored before this change carries the stricter
        # conjunction, so compare grounded across that boundary through the
        # per-axis columns, which mean the same thing on both sides.
        figure = None
        want = item.get("answer_value")
        if want is not None:
            nums = [float(x) for x in _NUM_RE.findall(pred.replace(",", ""))]
            tol = abs(float(want)) * (tol or 0.0)
            figure = float(any(abs(n - float(want)) <= tol + 1e-9 for n in nums))

        out = {"semantic": round(semantic, 4),
               "covered": cov["value"], "supported": sup["value"],
               "grounded": float(cov["value"] > 0 and sup["value"] > 0),
               "agreement": round((cov["agreement"] + sup["agreement"]) / 2, 4),
               "n_judges": float(cov["n_judges"])}
        if figure is not None:
            out["figure"] = figure
        return out

    return grade


def graders_for(cfg, model: str) -> Dict[str, tuple]:
    """
    The registry for one run.

    The static table holds the graders that need nothing but the reply. Types
    that need a judge panel are bound here, because which judges are allowed
    depends on the model being scored.
    """
    table = dict(GRADERS)
    try:
        from kcbench.judges import panel_for
        installed = [m["name"] for m in
                     requests.get(f"{cfg['eval']['ollama_base_url']}/api/tags",
                                  timeout=30).json().get("models", [])]
        panel = panel_for(model, available=installed, cfg=cfg)
    except Exception as exc:
        LOG.warning("could not build a judge panel: %s", exc)
        panel = []
    embed_model = cfg["eval"].get("embed_model", "bge-m3")
    table["sentence"] = (make_sentence_grader(cfg, panel, embed_model), False)
    table["verdict"] = (make_verdict_grader(cfg), True)
    return table


GRADERS = {
    "numeric":      (_grade_numeric, False),
    "nameset":      (_grade_nameset, False),
    "label":        (_grade_label, False),
    "faithfulness": (grade_faithfulness, False),
    # the evidence list is part of the answer, and reduce_reply keeps only the
    # verdict field, so this one is graded on what the model actually wrote
    "verdict":      (_grade_verdict, True),
    # raw, because the citation line is what reduce_reply would drop
    "cited":        (_grade_cited, True),
}


def build_prompt(cfg, item: dict, lang: str, closed_book: bool = False) -> str:
    """
    The prompt as the model sees it.

    With the passage attached, the task is extraction: the answer is on the page
    and a competent reader finds it whatever it has been trained on. That makes
    the open-book score a poor instrument for "did domain training help" — there
    is little for training to add. Closed book asks the same keyed question with
    the passage withheld, which is the form where domain knowledge is the only
    way to answer. Both are scored against the same answer key.
    """
    q = item.get(f"question_{lang}") or item.get("question_ko") or item.get("question", "")
    instr = item.get(f"instruction_{lang}") or item.get("instruction_ko", "")
    ctx = None if closed_book else item.get("context")
    # An incident scenario is part of the question, not the passage: it stays
    # in the prompt even closed book, where the clause is what is withheld.
    scenario = item.get("scenario_ko")
    if scenario:
        q = f"{scenario}\n\n{q}"
    if ctx:
        return render(cfg, f"qa.open.{lang}",
                      passage=ctx, question=q, instruction=instr)

    # Without the passage the question needs to say which document it is about,
    doc, clause = item.get("doc"), item.get("clause")
    if doc:
        where = f"「{doc}」" + (f" {clause}" if clause else "")
        q = (f"{where}에 따르면, {q}" if lang == "ko"
             else f"According to {where}: {q}")
    return render(cfg, f"qa.closed.{lang}", question=q, instruction=instr)


def b64_image(path: Path) -> str:
    import base64
    return base64.b64encode(path.read_bytes()).decode()


# run

def run_meta(cfg, model: str | None = None) -> Dict[str, Any]:
    """
    What a score has to carry to be checkable later: the decoding settings that
    produced it, and the seed the item set was split with. A number without
    these is not a measurement, it is an anecdote.

    Where a free-form answer was judged by other models, who they were belongs
    here too — a `grounded` score is a claim about the panel as much as about
    the answer, and a reader has to be able to see that no relative of the
    model under test sat on it.
    """
    ev = cfg["eval"]
    meta = {
        "benchmark": BENCHMARK_NAME, "version": BENCHMARK_VERSION,
        "schema": SCHEMA_VERSION,
        "decoding": {k: ev[k] for k in
                     ("temperature", "num_ctx", "num_predict", "repeats",
                      "numeric_tolerance", "think") if k in ev},
        "holdout_seed": (cfg.get("holdout") or {}).get("seed"),
        "config_path": cfg.get("_config_path"),
    }
    # Which prompts this run did not use the shipped wording for. A score under
    # a reworded prompt is not comparable with one under the default, and the
    # run file is the only place a later reader can find that out.
    from kcbench.prompts import overrides
    changed = overrides(cfg)
    if changed:
        meta["prompt_overrides"] = sorted(changed)
    if model:
        try:
            from kcbench.judges import family, panel_for, settings
            installed = [m["name"] for m in
                         requests.get(f"{ev['ollama_base_url']}/api/tags",
                                      timeout=30).json().get("models", [])]
            st = settings(cfg)
            panel = panel_for(model, available=installed, cfg=cfg)
            meta["judges"] = {
                "panel": panel,
                "excluded_family": family(model) if st["exclude_same_family"] else None,
                "embed_model": ev.get("embed_model", "bge-m3"),
                "provisional": len(panel) < st["min_panel"],
                "min_panel": st["min_panel"],
                "candidates": st["candidates"],
            }
        except Exception as exc:
            LOG.warning("judge panel not recorded: %s", exc)
    return meta


def run_track1(cfg, model: str, rows: List[dict], limit: int | None) -> dict:
    rows = rows[:limit] if limit else rows
    if not prompt_logprobs_available(cfg, model):
        LOG.warning("dapt skipped: this backend cannot score held-out text. "
                    "Measure perplexity with a runner that returns prompt logprobs "
                    "(vLLM, llama-perplexity) against the same track1_dapt.jsonl.")
        return {"items": len(rows), "scored": 0, "perplexity": None,
                "skipped": "backend returns no prompt logprobs"}
    vals = []
    for i, r in enumerate(rows, 1):
        try:
            pp = perplexity(cfg, model, r["text"])
        except Exception as exc:
            LOG.warning("perplexity failed on %s (%s)", r["id"], exc)
            pp = None
        if pp and math.isfinite(pp):
            vals.append(pp)
        if i % 50 == 0:
            LOG.info("dapt: %d/%d", i, len(rows))
    if not vals:
        LOG.warning("dapt produced no perplexities - the server may not return prompt logprobs")
        return {"items": len(rows), "scored": 0, "perplexity": None}
    return {"items": len(rows), "scored": len(vals),
            "perplexity": round(statistics.fmean(vals), 4),
            "perplexity_median": round(statistics.median(vals), 4)}


def item_lang(item: dict, lang: str, mix: Dict[str, float]) -> str:
    """
    The prompt language for one item.

    "mix" draws per item from the configured ratio, keyed on the item id rather
    than a random stream: the same item is asked in the same language in every
    run, so a before/after comparison never mixes a language change into a
    training effect.
    """
    if lang != "mix":
        return lang
    h = int(hashlib.sha1(item["id"].encode("utf-8")).hexdigest()[:8], 16) % 100
    return "ko" if h < int(round(100 * mix.get("ko", 0.8))) else "en"


class Checkpoint:
    """
    Per-item journal so a run that dies part way through a track picks up where
    it stopped instead of starting over. Only items that got at least one
    non-empty reply are journalled: a record produced by a server that had gone
    away would otherwise survive the restart and be scored as a wrong answer,
    which is the failure this exists to prevent.
    """

    def __init__(self, path: Path, params: dict):
        self.path = path
        self.params = params
        self.done: Dict[str, dict] = {}
        self.fh = None

    def load(self) -> int:
        if not self.path.exists():
            return 0
        head, records = None, {}
        with self.path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # a torn trailing line is what a killed process leaves
                    LOG.warning("checkpoint %s: dropping malformed line %d",
                                self.path.name, n)
                    continue
                if "_params" in obj:
                    head = obj["_params"]
                elif obj.get("id"):
                    records[obj["id"]] = obj
        if head != self.params:
            stale = self.path.with_suffix(".stale")
            LOG.warning("checkpoint %s was written under different settings; "
                        "moving it to %s and starting over", self.path.name, stale.name)
            self.path.replace(stale)
            return 0
        self.done = records
        return len(records)

    def open(self) -> None:
        fresh = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a", encoding="utf-8")
        if fresh:
            self._write({"_params": self.params})

    def _write(self, obj: dict) -> None:
        self.fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def add(self, rec: dict) -> None:
        if self.fh:
            self._write(rec)

    def close(self) -> None:
        if self.fh:
            self.fh.close()
            self.fh = None


def run_qa(cfg, model: str, rows: List[dict], lang: str, repeats: int,
           limit: int | None, image_root: Path | None,
           closed_book: bool = False, ckpt: Checkpoint | None = None) -> dict:
    rows = rows[:limit] if limit else rows
    tol = cfg["eval"]["numeric_tolerance"]
    table = graders_for(cfg, model)
    mix = cfg["eval"].get("lang_mix") or {"ko": 0.8, "en": 0.2}
    # A dead inference server fails every call, and the empty replies grade as
    # wrong: the track finishes and writes a score that is really the blank-reply
    # rate. Consecutive failures are the signal -- an occasional timeout resets
    # the count, a server that went away never does.
    max_fails = cfg["eval"].get("max_consecutive_failures", 20)
    # A server that answers 200 with an empty body trips none of the above:
    # every call "succeeds" and every answer grades as wrong. Blank replies in
    # a row are the second signal for the same dead-server case.
    max_empty = cfg["eval"].get("max_consecutive_empty", 25)
    # Off only for a run that must reproduce a pre-existing score exactly.
    structured = cfg["eval"].get("structured_answer", True)
    fails = 0
    empties = 0
    per_item = [ckpt.done[r["id"]] for r in rows
                if ckpt and r["id"] in ckpt.done] if ckpt else []

    for i, item in enumerate(rows, 1):
        if ckpt and item["id"] in ckpt.done:
            continue
        images = None
        # "images" is a list in prompt order (UC3 sends render then photo);
        # "image" is the older single-photo field from track 3.
        wanted = item.get("images") or ([item["image"]] if item.get("image") else [])
        if image_root and wanted:
            paths = [image_root / w for w in wanted]
            missing = [p for p in paths if not p.exists()]
            if missing:
                LOG.warning("image missing, skipping %s: %s", item["id"], missing[0])
                continue
            images = [b64_image(p) for p in paths]

        asked = item_lang(item, lang, mix)
        scores, replies = [], []
        for _ in range(repeats):
            try:
                reply = generate(cfg, model, build_prompt(cfg, item, asked, closed_book), images)
            except Exception as exc:
                LOG.warning("generate failed on %s (%s)", item["id"], exc)
                reply = ""
                fails += 1
                if max_fails and fails >= max_fails:
                    raise RuntimeError(
                        f"{fails} consecutive generate failures at item {i}/{len(rows)}; "
                        f"aborting so a partial track is not scored") from exc
            else:
                fails = 0
            replies.append(reply)
            graded = reduce_reply(reply) if structured else reply
            grader, on_raw = table.get(item["eval_type"], (_grade_mapping, False))
            scores.append(grader(reply if on_raw else graded, item, tol))

        keys = scores[0].keys()
        # Subgroup keys travel with the score so the aggregate can split a
        # use-case track by what matters: contaminated vs held-out items,
        # swapped vs control contexts, and which label task was asked.
        extra = {k: item[k] for k in ("split", "context_matches", "label_task",
                                      "usecase", "volatility", "doc")
                 if k in item}
        # Held-out items that repeat a trained-on clause word for word are
        # marked by the build; the aggregate reports the track with and
        # without them, so a closed-book score can be read as recall
        if item.get("split") != "train":
            c = str(item.get("contamination") or "")
            extra["contamination"] = "duplicate" if c.startswith("duplicate_of:") else "clean"
        rec = {
            "id": item["id"], "eval_type": item["eval_type"],
            "category": item.get("category"), "prompt_lang": asked, **extra,
            "score": {k: round(statistics.fmean(s[k] for s in scores), 4) for k in keys},
            # An empty reply grades as wrong but is not a wrong answer — it is
            # a missing one, and the two need telling apart when a run goes bad.
            "no_answer": round(statistics.fmean(float(not answered(r)) for r in replies), 4),
            "sample_reply": replies[0][:400],
        }
        per_item.append(rec)
        if any(answered(r) for r in replies):
            empties = 0
            if ckpt:
                ckpt.add(rec)
        else:
            empties += 1
            if max_empty and empties >= max_empty:
                raise RuntimeError(
                    f"{empties} consecutive blank replies at item {i}/{len(rows)}; "
                    f"aborting so a partial track is not scored")
        if i % 25 == 0:
            LOG.info("%s: %d/%d", rows[0].get("track", "qa"), i, len(rows))

    return {"items": len(per_item), "by_type": _aggregate(per_item), "detail": per_item}


def _mean_scores(group: List[dict]) -> dict:
    metrics = sorted({k for p in group for k in p["score"]})
    out: Dict[str, Any] = {"n": len(group)}
    for m in metrics:
        # Only over the items that carry it. Defaulting a missing metric to 0
        # turned "not measurable on this item" into "scored zero", which is how
        # uc6 reported evidence_hit 0.0000 on all 810 items for a key the model
        # was never shown.
        vals = [p["score"][m] for p in group if m in p["score"]]
        if not vals:
            continue
        out[m] = round(statistics.fmean(vals), 4)
        if len(vals) != len(group):
            out[f"{m}_n"] = len(vals)
        # A 39-item track and a 320-item track report the same number very
        # differently. The interval says which one you are looking at.
        if all(v in (0.0, 1.0) for v in vals):
            lo, hi = wilson(int(sum(vals)), len(vals))
            out[f"{m}_ci95"] = [round(lo, 4), round(hi, 4)]
    out["no_answer"] = round(statistics.fmean(p["no_answer"] for p in group), 4)
    return out


def _aggregate(per_item: List[dict]) -> dict:
    out: Dict[str, dict] = {}
    for kind in sorted({p["eval_type"] for p in per_item}):
        group = [p for p in per_item if p["eval_type"] == kind]
        out[kind] = _mean_scores(group)
        # The splits that decide what a number means. A faithfulness accuracy
        # without the swapped/control split hides an always-abstain model, and a
        # use-case score without the contamination split is not reportable.
        # `volatility` splits recall from retrieval. A closed-book score over
        # items whose answer the next amendment rewrites is not a knowledge
        # measurement, and averaging the two kinds together reports neither.
        for field, prefix in (("split", "split"), ("context_matches", "context"),
                              ("label_task", "task"), ("prompt_lang", "lang"),
                              ("volatility", "volatility"),
                              ("contamination", "contamination")):
            vals = sorted({str(p[field]) for p in group if field in p})
            if len(vals) > 1:
                out[kind][f"by_{prefix}"] = {
                    v: _mean_scores([p for p in group if str(p.get(field)) == v])
                    for v in vals}
    return out


def headline(result: dict, cfg: Dict[str, Any] | None = None) -> Dict[str, float]:
    """One number per track, for the comparison table.

    A track is summarised by the first metric its graders actually emit. A
    grader that reports none of them is left out rather than written as 0.0 --
    the sentence grader emits `grounded`, not `correct`, and defaulting it to
    zero made a track that scored 0.67 read as a total failure.
    """
    prefer = score_metrics(cfg)
    h: Dict[str, float] = {}
    t1 = result["tracks"].get("1")
    if t1 and t1.get("perplexity"):
        h["track1_perplexity"] = t1["perplexity"]
    named = {"2": "track2_sft", "3": "track3_vlm"}
    used: Dict[str, str] = {}
    for track, t in result["tracks"].items():
        if track == "1" or not t or not t.get("by_type"):
            continue
        vals = []
        for kind, m in t["by_type"].items():
            for key in prefer:
                if key in m:
                    vals.append(m[key])
                    used[f"{track}.{kind}"] = key
                    break
        if not vals:
            continue
        h[f"{named.get(track, track)}_score"] = round(statistics.fmean(vals), 4)
    if used:
        result.setdefault("meta", {})["headline_metrics"] = used
    return h


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score a model against the benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_common_args(ap)
    ap.add_argument("-m", "--model", required=True, help="Ollama model tag to evaluate")
    ap.add_argument("-t", "--tag", help="name for this run (default: the model tag)")
    ap.add_argument("--tracks", default="1,2,3", metavar="LIST",
                    help=f"tracks to run. {TRACKS_HELP}; 'probe' scores the "
                         "training-side probe set, 'uc' every use-case track")
    ap.add_argument("--lang", choices=["ko", "en", "mix"], default="ko",
                    help="prompt language; 'mix' draws per item from eval.lang_mix "
                         "(deterministic by item id), the answer key is the same either way")
    ap.add_argument("--repeats", type=int, help="samples per item (default 3)")
    ap.add_argument("--limit", type=int, help="first N items per track, for a smoke test")
    ap.add_argument("--think", choices=["on", "off"],
                    help="force the server-side reasoning toggle. 'off' serves the "
                         "empty-think format an enable_thinking=False fine-tune was "
                         "trained on; unset sends nothing")
    ap.add_argument("--closed-book", action="store_true",
                    help="withhold the passage, so the item tests domain knowledge rather "
                         "than reading comprehension")
    ap.add_argument("--ollama-url", help="override the Ollama endpoint")
    ap.add_argument("--runs-dir", help="where run files go (default <out-dir>/runs)")
    args = ap.parse_args()

    cfg = resolve_config(args)
    if args.ollama_url:
        cfg["eval"]["ollama_base_url"] = args.ollama_url
    if args.repeats:
        cfg["eval"]["repeats"] = args.repeats
    if args.think:
        cfg["eval"]["think"] = args.think == "on"
    describe(cfg)

    tag = args.tag or args.model.replace(":", "-").replace("/", "-")
    runs_dir = Path(args.runs_dir) if args.runs_dir else cfg["out_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # --tracks uc1_safety, or "uc" for all; the registry lives in the config
    files = track_files(cfg)
    wanted = resolve_tracks(args.tracks, cfg)
    result = {"benchmark": BENCHMARK_NAME, "version": BENCHMARK_VERSION,
              "tag": tag, "model": args.model, "lang": args.lang,
              "repeats": cfg["eval"]["repeats"], "limit": args.limit,
              "book": "closed" if args.closed_book else "open",
              "think": cfg["eval"].get("think"),
              "benchmark_dir": str(cfg["out_dir"]), "tracks": {}}

    # Checked before the first request, not on the iteration that reaches it:
    # a mistyped track name used to surface as a KeyError after the tracks
    # ahead of it had already been scored, and the run file is written at the
    # end, so that work was lost.
    unknown = [t for t in wanted if t not in files]
    if unknown:
        LOG.error("unknown track(s) %s; known: %s", unknown, sorted(files))
        return 2

    started = time.time()
    skipped: List[str] = []
    for t in wanted:
        path = cfg["out_dir"] / files[t]
        if not path.exists():
            LOG.warning("track %s not built (%s) - skipping", track_label(t), path.name)
            continue
        rows = read_jsonl(path)
        LOG.info("track %s: %d item(s)", track_label(t), len(rows))
        if t == "1":
            result["tracks"]["1"] = run_track1(cfg, args.model, rows, args.limit)
        else:
            has_images = any(r.get("image") or r.get("images") for r in rows)
            on_missing = cfg["eval"].get("on_missing_capability", "skip")
            if has_images and on_missing != "ignore":
                need = cfg["eval"].get("image_capability", "vision")
                caps = capabilities(cfg, args.model)
                if caps and need not in caps:
                    msg = (f"track {track_label(t)} sends images and "
                           f"{args.model} reports no {need!r} capability")
                    if on_missing == "fail":
                        LOG.error("%s; aborting", msg)
                        return 2
                    LOG.warning("%s - skipping. Score it with a vision model "
                                "in its own run, or set "
                                "eval.on_missing_capability.", msg)
                    skipped.append(t)
                    continue
            ckpt = Checkpoint(runs_dir / ".ckpt" / f"{tag}-{t}.jsonl",
                              {"model": args.model, "lang": args.lang,
                               "repeats": cfg["eval"]["repeats"], "limit": args.limit,
                               "closed_book": bool(args.closed_book),
                               "think": cfg["eval"].get("think"),
                               "items": len(rows)})
            resumed = ckpt.load()
            if resumed:
                LOG.info("track %s: resuming, %d of %d item(s) already scored",
                         track_label(t), resumed, len(rows))
            ckpt.open()
            try:
                result["tracks"][t] = run_qa(
                    cfg, args.model, rows, args.lang, cfg["eval"]["repeats"], args.limit,
                    cfg["generated_dir"] if has_images else None, args.closed_book, ckpt)
            finally:
                ckpt.close()
            # kept until the track scores, so an abort leaves something to resume from
            ckpt.path.unlink(missing_ok=True)
            result["tracks"][t]["items_digest"] = items_digest(rows)

    if skipped:
        # in the run file, so a reader does not read the absence of a track as
        # a track that scored nothing
        need = cfg["eval"].get("image_capability", "vision")
        result["skipped_tracks"] = {t: f"model reports no {need!r} capability"
                                    for t in skipped}
    result["elapsed_sec"] = round(time.time() - started, 1)
    result["meta"] = run_meta(cfg, args.model)
    result["headline"] = headline(result, cfg)
    out = write_json(runs_dir / f"{tag}.json", result)
    LOG.info("wrote %s", out)
    for k, v in result["headline"].items():
        LOG.info("  %-26s %s", k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
