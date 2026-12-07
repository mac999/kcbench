"""Build the reference sets of a KCAX stack-alignment test from an answer key.

Each set is written in the m1_model dataset_instruct format, one file per track,
and corpus.jsonl holds every chunk of the generated corpus for a retrieval run.

    python tools_kcax_refsets.py -c config_kr_v054.json --out ../ref_sets_v054
    python tools_kcax_refsets.py -c config_kr_v054.json --out ../ref_sets_v054 --corpus

Only held-out items are written: an item whose question or answer overlaps the
training data carries split=train in the key and is left out. A later release
needs only its own config: out_dir names its key, generated_dir its corpus. --corpus reads
generated_dir (fetch it with ./download_dataset.sh <release> generated). When
the kcax m1 package is importable, every record is validated with its
InstructRecord contract.

The gold chunk of an item is the corpus row whose chunk_sha256 equals the
item's trace.chunk_sha256, so a retrieval run scores recall@k by digest.
corpus.jsonl has the doc_id, section_path and text fields of the m1 training
corpus, so the m1 Corpus reads it in place of dapt.jsonl (KCAX_DAPT_PATH for
the p1 model_io agent).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kcbench.common import log, resolve_config   # noqa: E402

LOG = log("refsets")

try:
    from kcax_m1_model.domain.contracts import InstructRecord
except ImportError:          # kcax is not a kcbench dependency
    InstructRecord = None

# answer-key file -> output name; uc6 uses the repaired key (v2). A config can
# replace it with "kcax_refsets": {"tracks": {...}} when a release renames a file.
TRACKS = {
    "uc1_safety_qa": "uc1",
    "uc4_faithfulness": "uc4",
    "uc6_verdict_v2": "uc6",
    "track2_sft": "track2",
    "uc8_citation": "uc8",
}

# a swapped uc4 passage belongs to an unrelated document, and a uc8 passage must
# not give the clause away in its id, so both get a neutral id
NEUTRAL_ID = "passage#1"


def source_id(item: dict) -> str:
    doc = item.get("doc") or item["id"]
    clause = item.get("clause")
    return f"{doc}#{clause}" if clause else doc


def answer_text(item: dict) -> str:
    a = item.get("answer")
    if isinstance(a, list):
        return "\n".join(str(x) for x in a)
    return str(a)


def convert(item: dict, short: str, key_file: str) -> dict:
    swapped = short == "uc4" and item.get("context_matches") is False
    sid = NEUTRAL_ID if swapped or short == "uc8" else source_id(item)
    question = item["question_ko"]
    if item.get("scenario_ko"):
        question = f"{item['scenario_ko']}\n\n{question}"

    if short == "uc6":
        task = "numeric_judgment"
        gold = {
            "answer": "적합" if item["answer_verdict"] == "entail" else "부적합",
            "answerable": True,
            "verdict": item["answer_verdict"],
            "value": item.get("answer_value"),
            "evidence": [sid],
        }
    elif swapped:
        task = "regulation_qa"
        gold = {"answer": "자료 없음", "answerable": False,
                "verdict": None, "value": None, "evidence": []}
    elif short == "uc8":
        # graded on the answer and, separately, on the clause it cites
        task = "regulation_qa"
        question = (f"{question}\n답 다음 줄에 근거가 된 조문 번호를 "
                    "'근거: 제N조' 또는 '근거: N.N.N' 형식으로 쓰시오.")
        gold = {
            "answer": f"{answer_text(item)}\n근거: {item['cite']}",
            "answerable": True,
            "verdict": None,
            "value": item.get("answer_value") if item.get("answer_type") == "numeric" else None,
            "evidence": [sid],
        }
    else:
        task = "regulation_qa"
        numeric = item.get("eval_type") == "numeric" or short == "uc4"
        gold = {
            "answer": answer_text(item),
            "answerable": True,
            "verdict": None,
            "value": item.get("answer_value") if numeric else None,
            "evidence": [sid],
        }

    prov = item.get("provenance") or {}
    rec = {
        "id": item["id"],
        "task_type": task,
        "split": "test",
        "domain_tags": [f"category:{item.get('category')}", f"kcbench:{short}",
                        f"eval_type:{item.get('eval_type')}"],
        "source_doc_ids": [item.get("doc")] if item.get("doc") else [],
        "source_element_ids": [],
        "input": {
            "instruction": question,
            "field_data": item.get("field_data"),
            "images": [],
            "context": [{"text": item["context"], "source_id": sid, "is_gold": not swapped}],
            "meta": {"lang": "ko"},
        },
        "gold": gold,
        "eval_meta": {
            "difficulty": "single_hop",
            "context_type": "unanswerable" if swapped else "gold_only",
            "labeler": "kcbench",
            "verified": True,
        },
    }
    if InstructRecord is not None:
        InstructRecord.model_validate(rec)
    # outside the contract: provenance back to the key, the generated row and the PDF
    rec["trace"] = {
        "kcbench_file": key_file,
        "kcbench_split": item.get("split"),
        "qualifier": item.get("qualifier"),
        "cite": item.get("cite"),
        "dataset_file": prov.get("dataset_file"),
        "row_index": prov.get("row_index"),
        "chunk_sha256": prov.get("chunk_sha256"),
        "source_pdf": prov.get("source_name"),
        "source_org": prov.get("source_org"),
        "source_date": prov.get("source_date"),
        "derived_from": prov.get("derived_from") or item.get("source_item"),
    }
    return rec


def write_corpus(base: Path, out: Path) -> set[str]:
    """Every chunk of the generated corpus, both chunkings, identical text kept once."""
    seen: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for name in ("rag_corpus.jsonl", "dapt_training_data.jsonl"):
            for path in sorted(base.rglob(name)):
                rel = path.relative_to(base)
                with path.open(encoding="utf-8") as fin:
                    for row in map(json.loads, fin):
                        text = row.get("text", "")
                        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                        if not text or sha in seen:
                            continue
                        seen.add(sha)
                        fout.write(json.dumps({
                            "id": f"c{len(seen):05d}", "doc_id": rel.parent.name,
                            "category": rel.parts[0], "source_file": rel.as_posix(),
                            "section_path": row.get("section_path") or "",
                            "chunk_sha256": sha, "text": text,
                        }, ensure_ascii=False) + "\n")
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--corpus", action="store_true",
                    help="also write corpus.jsonl from generated_dir")
    a = ap.parse_args()
    cfg = resolve_config(argparse.Namespace(config=a.config))
    key_dir = Path(cfg["out_dir"])
    a.out.mkdir(parents=True, exist_ok=True)
    if InstructRecord is None:
        LOG.warning("kcax_m1_model not importable: records are written unvalidated")

    gold: dict[str, list[str]] = {}
    tracks = cfg.get("kcax_refsets", {}).get("tracks") or TRACKS
    for key_file, short in tracks.items():
        src = key_dir / f"{key_file}.jsonl"
        if not src.is_file():
            LOG.warning("%s: missing, skipped", src)
            continue
        stats: Counter = Counter()
        with src.open(encoding="utf-8") as fin, \
                (a.out / f"{short}.jsonl").open("w", encoding="utf-8") as fout:
            for item in map(json.loads, fin):
                if item.get("split") != "holdout":
                    stats["train_overlap"] += 1
                    continue
                rec = convert(item, short, f"{key_dir.name}/{src.name}")
                stats["written"] += 1
                gold.setdefault(short, []).append(rec["trace"]["chunk_sha256"])
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        LOG.info("%-6s %s", short, dict(stats))

    if a.corpus:
        base = Path(cfg["generated_dir"])
        if not base.is_dir():
            raise SystemExit(f"generated_dir not found: {base}")
        shas = write_corpus(base, a.out / "corpus.jsonl")
        LOG.info("corpus %d chunks from %s", len(shas), base)
        for short, digests in gold.items():
            hit = sum(d in shas for d in digests)
            LOG.info("%-6s gold chunk in corpus %d/%d", short, hit, len(digests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
