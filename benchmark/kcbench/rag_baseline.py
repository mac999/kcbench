#!/usr/bin/env python3
"""
RAG baseline — score the retrieval a deployment would actually have.

    python cb.py rag -m qwen3:8b --tag base-rag --tracks sft
    python cb.py rag -m qwen3:8b --tag base-rag --top-k 5 --think off
    python cb.py rag -m qwen3:8b --corpus holdout --hint none --embed-model nomic-embed-text   # the earlier setting

The benchmark's two book settings are the ends of a scale, not the whole of it.
Closed book is a model answering from memory alone; open book hands it the exact
clause the item was mined from, which is what a *perfect* retriever would do.
A deployed system sits between them, and how far between is a property of the
retriever, not of the fine-tune.

This scores that middle. The held-out chunks are embedded once and searched per
item; the top-k are concatenated as the passage in place of the gold clause.
Everything downstream — prompt shape, graders, tolerances — is identical to an
open-book run, so the three numbers are directly comparable.

Retrieval quality is reported alongside accuracy. `gold_in_corpus` comes first:
the corpus is the held-out chunks and items are mined from both sides of the
contamination line, so for some tracks most gold chunks are not in it and raw
recall has a ceiling well below 1. `recall_given_present` is the retriever's
actual hit rate on the items it could possibly serve. `recall_at_k` is the share of
items whose gold chunk was actually retrieved. An accuracy drop with recall near
1.0 means the model failed; a drop with low recall means the retriever did.

Two settings make the retrieved run comparable with the other two. `--corpus
full` searches every chunk of the generated corpus, training side included, so
each item's gold chunk is present and has to be found among the distractors a
deployment would face; `holdout` keeps the earlier held-out-only corpus. `--hint
doc` puts the document name into the question exactly as closed book does, so
the three settings differ only in the passage.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import hashlib

import numpy as np
import requests

from kcbench.common import (BENCHMARK_NAME, BENCHMARK_VERSION, TRACKS_HELP,
                            add_common_args, describe, items_digest, log,
                            read_jsonl, resolve_config, resolve_tracks,
                            track_label, write_json, score_metrics)
from kcbench.prompts import render
from kcbench.evaluate import (_aggregate, answered, generate, grade_label,
                              graders_for, run_meta, track_files)

LOG = log("rag")


def embed(cfg, model: str, texts: List[str], batch: int = 32) -> List[List[float]]:
    out: List[List[float]] = []
    url = f"{cfg['eval']['ollama_base_url']}/api/embed"
    for i in range(0, len(texts), batch):
        r = requests.post(url, json={"model": model, "input": texts[i:i + batch]},
                          timeout=cfg["eval"]["request_timeout"])
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
        if (i // batch) % 20 == 0:
            LOG.info("embedded %d/%d", min(i + batch, len(texts)), len(texts))
    return out


def normalise_rows(vecs: List[List[float]]) -> List[List[float]]:
    out = []
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def top_k(qv: List[float], mat: np.ndarray, k: int) -> List[int]:
    sims = mat @ np.asarray(qv, dtype=np.float32)
    idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
    return [int(i) for i in idx[np.argsort(-sims[idx])]]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def full_corpus(cfg) -> List[dict]:
    # Items are mined from both chunkings the generator writes, so both are
    # searched; identical chunks are kept once.
    rows, seen = [], set()
    base = cfg["generated_dir"]
    for name in ("rag_corpus.jsonl", "dapt_training_data.jsonl"):
        for path in sorted(base.rglob(name)):
            for r in read_jsonl(path):
                text = r.get("text", "")
                if text and _sha(text) not in seen:
                    seen.add(_sha(text))
                    rows.append({"text": text})
    return rows


def corpus_matrix(cfg, model: str, texts: List[str]) -> np.ndarray:
    # A full-corpus embedding takes minutes; it is reused across runs keyed by
    # the embedder and the exact texts.
    h = hashlib.sha256(model.encode())
    for t in texts:
        h.update(t.encode("utf-8")); h.update(b"\0")
    cache = cfg["out_dir"] / "rag_cache" / f"{model.replace(':', '-')}-{h.hexdigest()[:16]}.npy"
    if cache.exists():
        return np.load(cache)
    mat = np.asarray(normalise_rows(embed(cfg, model, texts)), dtype=np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, mat)
    return mat


def with_hint(item: dict, q: str, lang: str) -> str:
    doc, clause = item.get("doc"), item.get("clause")
    if not doc:
        return q
    where = f"「{doc}」" + (f" {clause}" if clause else "")
    return f"{where}에 따르면, {q}" if lang == "ko" else f"According to {where}: {q}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score with retrieved context instead of the gold clause",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_common_args(ap)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-t", "--tag")
    ap.add_argument("--tracks", default="sft", metavar="LIST", help=f"{TRACKS_HELP}")
    # nomic-embed-text ranked a Korean gold chunk 50th of 26,706; bge-m3 is
    # multilingual and is the embedder the rest of the benchmark uses
    ap.add_argument("--embed-model", default=None,
                    help="default: eval.embed_model from the config (bge-m3)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--corpus", choices=["full", "holdout"], default="full",
                    help="search every generated chunk (default) or the held-out chunks only")
    ap.add_argument("--hint", choices=["doc", "none"], default="doc",
                    help="name the document in the question as closed book does (default)")
    ap.add_argument("--lang", choices=["ko", "en"], default="ko")
    ap.add_argument("--think", choices=["on", "off"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ollama-url")
    ap.add_argument("--runs-dir")
    args = ap.parse_args()

    cfg = resolve_config(args)
    if args.ollama_url:
        cfg["eval"]["ollama_base_url"] = args.ollama_url
    if args.think:
        cfg["eval"]["think"] = args.think == "on"
    describe(cfg)

    args.embed_model = args.embed_model or cfg["eval"].get("embed_model", "bge-m3")
    tag = args.tag or f"{args.model.replace(':', '-')}-rag"
    runs_dir = Path(args.runs_dir) if args.runs_dir else cfg["out_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    tol = cfg["eval"]["numeric_tolerance"]
    table = graders_for(cfg, args.model)

    corpus_rows = (full_corpus(cfg) if args.corpus == "full"
                   else read_jsonl(cfg["out_dir"] / "track1_dapt.jsonl"))
    texts = [r.get("text", "") for r in corpus_rows]
    LOG.info("corpus %d chunk(s), embedding with %s", len(texts), args.embed_model)
    # A hit is the chunk the item was mined from, matched by content digest so
    # the same chunk counts whichever file it was read from.
    corpus_keys = [_sha(t) for t in texts]
    mat = corpus_matrix(cfg, args.embed_model, texts)

    result = {"benchmark": BENCHMARK_NAME, "version": BENCHMARK_VERSION,
              "tag": tag, "model": args.model, "kind": "rag",
              "embed_model": args.embed_model, "top_k": args.top_k,
              "corpus": args.corpus, "corpus_chunks": len(texts), "hint": args.hint,
              "lang": args.lang, "limit": args.limit, "book": "retrieved",
              "think": cfg["eval"].get("think"), "tracks": {}}

    started = time.time()
    files = track_files(cfg)
    wanted = resolve_tracks(args.tracks, cfg)
    for t in wanted:
        path = cfg["out_dir"] / files.get(t, f"{t}.jsonl")
        if not path.exists():
            LOG.warning("track %s not built - skipping", track_label(t))
            continue
        rows = read_jsonl(path)
        rows = rows[:args.limit] if args.limit else rows
        LOG.info("track %s: %d item(s)", track_label(t), len(rows))

        def question(r):
            q = r.get(f"question_{args.lang}") or r.get("question_ko", "")
            if r.get("scenario_ko"):
                q = f"{r['scenario_ko']}\n\n{q}"
            return with_hint(r, q, args.lang) if args.hint == "doc" else q
        qs = [question(r) for r in rows]
        qvs = normalise_rows(embed(cfg, args.embed_model, qs))
        # With the held-out corpus, recall has a ceiling below 1: items are
        # mined from both sides of the contamination line, so uc2 had 7 of 150
        # gold chunks present. Coverage and recall-given-present keep a
        # retriever miss apart from a corpus that never held the answer; with
        # the full corpus coverage should be 1.
        corpus_key_set = set(corpus_keys)
        per_item, hits, reachable, hits_reachable = [], 0, 0, 0
        for i, (item, qv, q) in enumerate(zip(rows, qvs, qs), 1):
            idx = top_k(qv, mat, args.top_k)
            passage = "\n\n".join(texts[j] for j in idx)
            gold = (item.get("provenance") or {}).get("chunk_sha256")
            present = gold is not None and gold in corpus_key_set
            reachable += int(present)
            if gold is not None and gold in {corpus_keys[j] for j in idx}:
                hits += 1
                hits_reachable += int(present)
            instr = item.get(f"instruction_{args.lang}") or item.get("instruction_ko", "")
            prompt = render(cfg, f"rag.{args.lang}",
                             passage=passage, question=q, instruction=instr)
            try:
                reply = generate(cfg, args.model, prompt)
            except Exception as exc:
                LOG.warning("generate failed on %s (%s)", item["id"], exc)
                reply = ""
            kind = item["eval_type"]
            grader, on_raw = table.get(kind, (None, False))
            sc = grader(reply, item, tol) if grader else grade_label(reply, item)
            # the same subgroup fields the open/closed runs carry, so a rag score
            # can be read against them without a second convention. volatility
            # matters most here: retrieval is the mechanism for the volatile
            # class, so its subtotal is the point of the run.
            extra = {k: item[k] for k in ("split", "usecase", "volatility") if k in item}
            per_item.append({"id": item["id"], "eval_type": kind,
                             "category": item.get("category"), "prompt_lang": args.lang,
                             **extra,
                             "score": {k: round(v, 4) for k, v in sc.items()},
                             "no_answer": round(float(not answered(reply)), 4),
                             "retrieved": idx, "sample_reply": reply[:400]})
            if i % 25 == 0:
                LOG.info("%s: %d/%d", track_label(t), i, len(rows))

        agg = _aggregate(per_item)
        result["tracks"][t] = {"items": len(per_item), "by_type": agg,
                               "recall_at_k": round(hits / max(len(rows), 1), 4),
                               "gold_in_corpus": round(reachable / max(len(rows), 1), 4),
                               "recall_given_present": (round(hits_reachable / reachable, 4)
                                                        if reachable else None),
                               "items_digest": items_digest(rows), "detail": per_item}

    result["elapsed_sec"] = round(time.time() - started, 1)
    result["meta"] = run_meta(cfg, args.model)
    # One number per track, from the first metric its graders emit. A grader
    # that emits none of them is left out, not written as 0.0.
    _prefer = score_metrics(cfg)
    def _track_score(v):
        vals = [m[k] for m in v["by_type"].values()
                for k in _prefer if k in m][:len(v["by_type"])]
        return round(sum(vals) / len(vals), 4) if vals else None
    result["headline"] = {f"{track_label(t)}_rag_score": s
                          for t, v in result["tracks"].items()
                          if (s := _track_score(v)) is not None}
    out = write_json(runs_dir / f"{tag}.json", result)
    LOG.info("wrote %s", out)
    for t, v in result["tracks"].items():
        LOG.info("  %-10s recall@%d %.3f  (gold in corpus %.3f, "
                 "recall given present %s)", track_label(t), args.top_k,
                 v["recall_at_k"], v["gold_in_corpus"],
                 "n/a" if v["recall_given_present"] is None
                 else "%.3f" % v["recall_given_present"])
        for k, m in v["by_type"].items():
            LOG.info("     %-9s %s", k, {a: b for a, b in m.items() if a in ("n", "correct", "f1")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
