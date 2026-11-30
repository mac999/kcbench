"""Derive a citation track from items already in the benchmark.

The specification scores citation apart from answer correctness: a right answer
with a fabricated clause number is a different failure from a wrong answer, and
71 % of the generated SFT answers cite a clause, so it is a large part of what
training teaches. No track measured it.

    python cb.py citation                        # from track2, uc1, uc2 and probe
    python cb.py citation --dry-run

Each item reuses a keyed question, keeping its split, and adds which clause
states the answer. The clause is read off the source chunk, not written by a model: the
nearest clause heading (제N조 / 제N조의M, or a numbered heading such as 2.5.1)
above the keyed span. The passage shown is the source chunk, preceded by the
chunk before it when the governing heading sits there, and an item is kept only
when the passage carries at least two distinct headings, so naming the right one
takes locating the answer rather than copying the only number on the page. An
item whose question already names the clause is dropped.

Graded with the `cited` type: the source type's grader on the answer, and
`citation` on whether the reply names the keyed clause. `both` is their product.
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from kcbench.common import (add_common_args, describe, item_id, log, read_jsonl,
                            resolve_config, write_jsonl)

LOG = log("citation")

# Held-out and trained-on items both, each keeping its split: whether training
# teaches a model to cite what it was trained on is half of the question.
DEFAULT_SOURCES = ("track2_sft.jsonl", "uc1_safety_qa.jsonl",
                   "uc2_spec_threshold.jsonl", "probe_trained.jsonl")
ANSWER_TYPES = ("numeric", "nameset")

# 제12조(목적), 제3조의2(정의) / a numbered heading followed by its title. A
# number followed by a unit or a qualifier is a figure, not a heading.
_ARTICLE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*[(（]")
_NUMBERED = re.compile(r"(?m)^\s*(\d+(?:\.\d+){1,4})\s+(?=[가-힣])(?!이상|이하|초과|미만|배|개|회|일|년|월|시간|분|층|명)")
# An appendix or addendum ends the article above it: a value in [별표 1] (제4조
# 관련) is not stated by the article heading that precedes the table.
_APPENDIX = re.compile(r"별\s*표\s*\d|별\s*지|부\s*칙|부\s*록")

# Placeholders, not real numbers: a model that copies the example must not
# land on a key.
CITE_INSTRUCTION = (" 답 다음 줄에 근거가 된 조문 번호를 '근거: 제N조' 또는 "
                    "'근거: N.N.N' 형식으로 쓰시오.")


def headings(text: str) -> List[Tuple[int, str]]:
    out = []
    for m in _ARTICLE.finditer(text):
        out.append((m.start(), f"제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")))
    for m in _NUMBERED.finditer(text):
        out.append((m.start(1), m.group(1)))
    return sorted(out)


def cite_key_in(text: str, key: str) -> bool:
    """Whether `key` is named in text as a whole clause number.

    제12조 must not match 제12조의2 or 제112조, and 2.5 must not match 2.5.1.
    """
    flat = re.sub(r"\s+", "", text)
    if key.startswith("제"):
        return re.search(rf"(?<!\d){re.escape(key)}(?!의\d|\d)", flat) is not None
    return re.search(rf"(?<![\d.]){re.escape(key)}(?![\d]|\.\d)", flat) is not None


def cites_section(text: str, key: str, named: List[str]) -> bool:
    """Whether the reply names the keyed clause or a heading on its path.

    Citing 2.1.1 for an answer under 2.1.1.4 points a reader to the right place
    one level up; strict `citation` does not credit it, this does.
    """
    return any(cite_key_in(text, h) for h in named
               if h == key or key.startswith(h + ".") or h.startswith(key + "."))


def _chunks(cfg, cache: Dict[str, List[dict]], rel: str) -> Optional[List[dict]]:
    if rel not in cache:
        p = Path(cfg["generated_dir"]) / rel
        cache[rel] = read_jsonl(p) if p.is_file() else None
    return cache[rel]


def build(rows: List[dict], cfg) -> Tuple[List[dict], collections.Counter]:
    why: collections.Counter = collections.Counter()
    out, seen, cache = [], set(), {}
    for r in rows:
        if r.get("eval_type") not in ANSWER_TYPES:
            why["answer type"] += 1
            continue
        q = r.get("question_ko", "")
        qkey = re.sub(r"\s+", "", q)
        if qkey in seen:
            why["duplicate question"] += 1
            continue
        pv = r.get("provenance") or {}
        rows_ = _chunks(cfg, cache, pv.get("dataset_file") or "")
        idx = pv.get("row_index")
        if not rows_ or idx is None or idx >= len(rows_):
            why["source chunk missing"] += 1
            continue
        text = rows_[idx].get("text", "")
        pos = pv.get("char_start") or 0
        hs = headings(text)
        above = [h for h in hs if h[0] <= pos]
        passage = text
        if above:
            hpos, key = above[-1]
        else:
            prev = rows_[idx - 1].get("text", "") if idx > 0 else ""
            hp = headings(prev)
            if not hp:
                why["no heading above the answer"] += 1
                continue
            hpos, key = hp[-1]
            passage = prev + "\n" + text
            pos += len(prev) + 1
            hs = hp + [(p + len(prev) + 1, h) for p, h in hs]
        if _APPENDIX.search(passage, hpos, pos):
            why["answer in an appendix"] += 1
            continue
        if len({h[1] for h in hs}) < 2:
            why["one heading only"] += 1
            continue
        if cite_key_in(q + (r.get("scenario_ko") or ""), key):
            why["question names the clause"] += 1
            continue
        seen.add(qkey)
        item = {k: v for k, v in r.items()
                # `clause` would be named in the closed-book and RAG hint; the
                # source miners' clause often disagrees with the heading above
                # the answer, and where it agrees it gives the citation away.
                if k not in ("id", "track", "usecase", "context", "clause", "instruction_en",
                             "question_en", "verified_en", "verified_ko")}
        item.update({
            "id": item_id("uc8_citation", r["id"], key),
            "track": "usecase", "usecase": "uc8_citation",
            "eval_type": "cited", "answer_type": r["eval_type"],
            "source_id": r["id"],
            "context": passage,
            "instruction_ko": (r.get("instruction_ko") or "").rstrip() + CITE_INSTRUCTION,
            "cite": key,
            "headings_in_passage": sorted({h[1] for h in hs}),
            "verified_ko": "정답은 원 문항의 키. 근거 조문은 원 청크에서 정답 위치 바로 위의 조문 제목.",
            "verified_en": "answer keyed by the source item; the clause is the nearest heading above the keyed span in the source chunk",
        })
        out.append(item)
        why["kept"] += 1
    return out, why


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="derive a citation track from keyed items",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_common_args(ap)
    ap.add_argument("--usecase", default="uc8_citation")
    ap.add_argument("--sources", default=None,
                    help="comma-separated item files (default: usecases.<usecase>.sources)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = resolve_config(args)
    describe(cfg)

    uc = (cfg.get("usecases") or {}).get(args.usecase) or {}
    names = ([x.strip() for x in args.sources.split(",") if x.strip()]
             if args.sources else list(uc.get("sources") or DEFAULT_SOURCES))
    data = Path(cfg["out_dir"])
    rows: List[dict] = []
    for name in names:
        p = data / name
        if p.is_file():
            rows.extend(read_jsonl(p))
        else:
            LOG.warning("no such source: %s", p.name)
    items, why = build(rows, cfg)
    print(f"from {len(rows)} source item(s):")
    for reason, n in why.most_common():
        print(f"  {reason:28s} {n:5d}")
    print("  by answer type:", dict(collections.Counter(i["answer_type"] for i in items)))
    if args.dry_run or not items:
        return 0 if items or args.dry_run else 1
    out = data / (args.out or uc.get("track_file", f"{args.usecase}.jsonl"))
    write_jsonl(out, items)
    LOG.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
