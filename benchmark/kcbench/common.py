"""
Shared plumbing for the benchmark pipeline.

Settings resolve in three layers, each overriding the one before: the defaults
below, then a config file, then the command line. So a user can keep one
config.json per dataset variant and still redirect a single run with a flag.

Everything is deterministic. Given the same corpus and seed, every builder
writes byte-identical output — which is the whole point when the number you
care about is the difference between two model checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

# Anchor for config.json and every relative path in it. The modules live in
# a package one level down, so this is the package's parent, not its own
# directory.
HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent

# Dataset identity, carried in every artefact and every item. A score is only
BENCHMARK_NAME = "kcbench"
BENCHMARK_VERSION = "v2"
SCHEMA_VERSION = "kcbench-item-v2"

# Track identity. Tracks are named for what they test, which is how every public
# benchmark names its tasks. Three of them were numbered first -- 1 pre-training,
# 2 instruction tuning, 3 vision -- and the numbers survive as the storage key:
# run files are written with "1"/"2"/"3", so a run scored as "sft" has to stay
# comparable with one scored as "2". Aliases resolve to the number on the way in
# and the name comes back out in the logs.
TRACK_NAMES: Dict[str, str] = {"1": "dapt", "2": "sft", "3": "vlm"}
TRACK_ALIASES: Dict[str, str] = {
    "dapt": "1", "track1": "1", "1": "1",
    "sft": "2", "track2": "2", "2": "2",
    "vlm": "3", "track3": "3", "3": "3",
}
TRACKS_HELP = ("comma-separated names: dapt, sft, vlm. The numbers 1, 2 and 3 "
               "still work for them")

TRACK_FILES = {"1": "track1_dapt.jsonl", "2": "track2_sft.jsonl",
               "3": "track3_vlm.jsonl", "probe": "probe_trained.jsonl"}


def track_files(cfg) -> Dict[str, str]:
    """
    Every track name the tools accept, mapped to its item file.

    The fixed tracks plus whatever use cases the config registers, so adding a
    use case stays a config entry. Lives here rather than in a command because
    three commands have now been shipped with a private copy of this list and
    each one silently skipped the tracks its copy predated -- rag resolved only
    the fixed four, verify checked three of ten, volatility left uc7 out of the
    default set.
    """
    files = dict(TRACK_FILES)
    for k, v in (cfg.get("usecases") or {}).items():
        if k.startswith("_") or not isinstance(v, dict) or not v.get("enabled", True):
            continue
        files[k] = v.get("track_file", f"{k}.jsonl")
    return files



# citation first: on the citation track it is the measurement and `correct` is
# the source item's own score, already counted on that item's track.
SCORE_METRICS = ["citation", "correct", "f1", "key_f1", "grounded"]


def score_metrics(cfg: Dict[str, Any] | None = None) -> List[str]:
    """Which per-item metric stands for a track's score, best first.

    One list, read by the summary and by the paired comparison. Keeping a
    private copy in each place is what let the sentence grader's `grounded` be
    scored as 0.0 in one and dropped from the other.
    """
    return list((((cfg or {}).get("eval") or {}).get("headline_metrics")
                 or SCORE_METRICS))


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """
    Wilson interval for a proportion.

    The textbook normal interval puts the lower bound below zero when the count
    is small, which is the regime most of these tracks sit in.
    """
    if not n:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def items_digest(rows: Sequence[dict]) -> str:
    """
    A digest of the item set a run scored, so two runs can be shown to have been
    scored on the same questions. Ids hash the question's content, so a reworded
    item changes the digest and a rebuild that changes nothing does not.
    """
    h = hashlib.sha256()
    for i in sorted(str(r.get("id", "")) for r in rows):
        h.update(i.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]

def resolve_tracks(spec: str, cfg: Dict[str, Any] | None = None) -> List[str]:
    """Split a --tracks value and turn every name into its canonical number.

    With a config, "uc" expands to every use case the registry enables. That
    expansion used to live in each command, and the copies disagreed -- one
    read the registry, another matched on the `uc` prefix, a third did not
    expand at all and silently reviewed two tracks of ten.
    """
    out: List[str] = []
    for raw in spec.split(","):
        t = raw.strip()
        if t:
            out.append(TRACK_ALIASES.get(t.lower(), t))
    if cfg is not None and "uc" in out:
        ucs = [k for k in track_files(cfg) if k.startswith("uc")]
        out = [t for t in out if t != "uc"] + ucs
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t); uniq.append(t)
    return uniq


def track_label(track: str) -> str:
    """How a track is named in logs and messages: by name, never by number."""
    return TRACK_NAMES.get(track, track)


DEFAULTS: Dict[str, Any] = {
    # Where the pipeline reads from. All four accept absolute paths, or paths
    # relative to this directory.
    "corpus_dir": "../train_data_v052/data",            # source PDFs and IFC models
    "generated_dir": "../train_data_v052/train_data",   # AI-ready training data being evaluated
    "metadata_dir": "../train_data_v052/metadata",      # collector catalogues
    "pipeline_dir": "../gen_aec_syn_data",  # supplies the chunker, so chunking matches
    "out_dir": "../ground_truth_v052",               # benchmark artefacts
    "holdout": {
        "chunk_fraction": 0.10,   # share of PDF chunks reserved, per category
        "ifc_fraction": 0.25,     # share of IFC models reserved for track 3
        "max_chunks_per_doc": 50,
        "seed": 20260814,
        # Parser regression fixtures — files named for the crash they reproduce
        "ifc_exclude_categories": ["06_reference_and_test"],
        "ifc_min_element_types": 2,
    },
    "track2_sft": {
        "target_items": 400,
        "max_items_per_doc": 4,
        # strict  — admit a threshold only when its unit and qualifier occur once
        "numeric_uniqueness": "strict",
        "min_subject_len": 4,
        "max_subject_len": 30,
        "nameset_min_items": 3,
        "nameset_max_item_len": 60,
        # An enumeration is only answerable if the text says what it enumerates.
        "nameset_require_lead_in": True,
    },
    "track3_vlm": {
        "whole_model_groups_only": True,
        "min_types_for_mapping": 3,
        # Counting is a fair question on a house and an unfair one on a model
        "mapping_max_total_elements": 60,
    },
    "probe": {
        # Items mined from the training side, to separate "did it learn what we
        # taught it" from track 2's "does it generalise to regulation it never
        # saw". Contamination is deliberate here and every row says so.
        "target_items": 400,
        "max_items_per_doc": 6,
        "nameset_share": 0.2,
        "seed": 20260814,
    },
    "export": {
        "lm_eval_harness": True,
        "dataset_card": True,
    },
    "eval": {
        "repeats": 3,
        "numeric_tolerance": 0.02,
        "ollama_base_url": "http://localhost:11434",
        "request_timeout": 600,
        # Without this the server sizes the KV cache from the model's maximum
        "num_ctx": 8192,
        # Generation budget. A reasoning model spends most of it thinking before
        "num_predict": 4096,
        "temperature": 0.0,
        # Models to score when run_matrix.py is given none on the command line.
        "models": [],
        "book": "both",
        # Prompt-language ratio for --lang mix. Korean is the operating language
        # of the agent; English keeps a regression check on instruction-following.
        "lang_mix": {"ko": 0.8, "en": 0.2},
    },
    "perplexity": {
        # Track 1 runs the weights directly, so these are the knobs that decide
        # whether it fits in memory and how long it takes.
        "max_length": 2048,
        "dtype": "bfloat16",
        "device": "cuda",
        "log_every": 200,
    },
    "calibration": {
        # Expected Calibration Error. self_consistency needs temperature > 0:
        # at 0 every sample is the same string and every confidence is 1.0.
        "method": "self_consistency",
        "samples": 8,
        "temperature": 0.7,
        "bins": 10,
    },
    "selfcheck": {
        # SelfCheckGPT-style consistency. Needs temperature > 0: at 0 every
        # sample is the same string and everything looks perfectly consistent.
        "samples": 5,
        "temperature": 0.7,
        "threshold": 0.5,
    },
    "compare": {
        "alpha": 0.05,
        "bootstrap_rounds": 10000,
        "bootstrap_seed": 20260814,
    },
    "triage": {
        "min_models": 2,
        "sample": 30,
        "sample_seed": 20260814,
        "no_answer_threshold": 0.5,
    },
}

PATH_KEYS = ("corpus_dir", "generated_dir", "metadata_dir", "pipeline_dir", "out_dir")

# A Windows console pipes and redirects through the locale code page (cp949
# here), which cannot encode the em dashes and Korean the reports print, and
# the print then raises instead of printing. Everything this project writes is
# UTF-8, so redirected output should be too; anything truly unencodable
# degrades to a replacement character rather than a crash.
for _stream in (sys.stdout, sys.stderr):
    if (getattr(_stream, "encoding", None) or "utf-8").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def log(name: str) -> logging.Logger:
    return logging.getLogger(name)


# CLI

def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Flags every stage of the pipeline understands."""
    g = parser.add_argument_group("paths (override config.json)")
    g.add_argument("-c", "--config", metavar="FILE",
                   help="settings file; defaults to ./config.json when present")
    g.add_argument("-i", "--generated-dir", metavar="DIR",
                   help="AI-ready training data to evaluate (default ../train_data_v052/train_data)")
    g.add_argument("--corpus-dir", metavar="DIR",
                   help="source corpus of PDFs and IFC models (default ../train_data_v052/data)")
    g.add_argument("--metadata-dir", metavar="DIR",
                   help="collector catalogues (default ../train_data_v052/metadata)")
    g.add_argument("--pipeline-dir", metavar="DIR",
                   help="gen_aec_syn_data checkout, used for its chunker")
    g.add_argument("-o", "--out-dir", metavar="DIR",
                   help="where benchmark artefacts are written (default ./data)")
    parser.add_argument("--seed", type=int, help="override the holdout seed")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def resolve_config(args: argparse.Namespace | None = None) -> Dict[str, Any]:
    """Defaults, then the config file, then anything given on the command line."""
    cfg = copy.deepcopy(DEFAULTS)

    # No implicit default between dataset variants. config_kr.json and
    # config_us.json are siblings, and picking one of them silently would make
    # a run's corpus depend on which file happens to be named config.json --
    # the one thing a reproduction must not guess. A plain config.json is still
    # honoured for a single-variant checkout; with several present, say which.
    if args and args.config:
        path = Path(args.config)
    else:
        plain = HERE / "config.json"
        # A file that declares "extends" is a variant of another config, not a
        # dataset of its own, so it is not offered as a choice here.
        variants = []
        for v in sorted(HERE.glob("config_*.json")):
            try:
                if "extends" in json.loads(v.read_text(encoding="utf-8")):
                    continue
            except (OSError, ValueError):
                pass
            variants.append(v)
        if plain.is_file():
            path = plain
        elif len(variants) == 1:
            path = variants[0]
        elif variants and os.environ.get("KCBENCH_CONFIG"):
            # a job the webview started: the config the webview itself runs on
            path = Path(os.environ["KCBENCH_CONFIG"])
        elif variants:
            raise SystemExit(
                "several dataset variants are present; pass -c to choose one:\n  "
                + "\n  ".join("-c %s" % v.name for v in variants))
        else:
            path = plain
    if path.is_file():
        # A variant may name a base with "extends" and carry only what it
        # changes. An experiment that has to hold one setting fixed then shows
        # that setting and nothing else, instead of a full copy that drifts
        # from the file it was copied from.
        chain, seen = [], set()
        here = path
        while True:
            doc = json.loads(here.read_text(encoding="utf-8"))
            chain.append(doc)
            parent = doc.get("extends")
            if not parent:
                break
            here = (here.parent / parent).resolve()
            if here in seen:
                raise SystemExit(f"config extends itself: {here}")
            seen.add(here)
            if not here.is_file():
                raise SystemExit(f"config extends a file that is missing: {here}")
        for doc in reversed(chain):
            cfg = _deep_merge(cfg, {k: v for k, v in doc.items()
                                    if not k.startswith("_") and k != "extends"})
        cfg["_config_path"] = str(path)
        if len(chain) > 1:
            cfg["_config_extends"] = [str(d.get("extends")) for d in chain[:-1]]
    elif args and args.config:
        raise SystemExit(f"config file not found: {path}")

    if args:
        for key in PATH_KEYS:
            val = getattr(args, key, None)
            if val:
                cfg[key] = val
        if getattr(args, "seed", None) is not None:
            cfg["holdout"]["seed"] = args.seed
        if getattr(args, "verbose", False):
            logging.getLogger().setLevel(logging.DEBUG)

    for key in PATH_KEYS:
        p = Path(cfg[key])
        cfg[key] = p.resolve() if p.is_absolute() else (HERE / p).resolve()
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)

    for key in ("corpus_dir", "generated_dir", "metadata_dir"):
        if not cfg[key].exists():
            log("config").warning("%s does not exist: %s", key, cfg[key])
    return cfg


def describe(cfg: Dict[str, Any]) -> None:
    lg = log("config")
    lg.info("config      %s", cfg.get("_config_path", "built-in defaults"))
    lg.info("corpus      %s", cfg["corpus_dir"])
    lg.info("generated   %s", cfg["generated_dir"])
    lg.info("out         %s", cfg["out_dir"])


# I/O

def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


# identity, hashing, normalisation

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def item_id(track: str, *parts: Any) -> str:
    """
    A stable id derived from what the item *is*, not from its position.

    Sequential ids renumber the whole file when one item is added upstream, and
    two runs then disagree about what `t2-0007` refers to. Hashing the content
    keeps an id attached to its question for as long as that question exists.
    """
    digest = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return f"{track}-{digest[:12]}"


_PUNCT = re.compile(r"[\s ]+")
_TRAILING = " \t.,;:·，、。()[]{}<>\"'“”‘’"


def normalise(text: str) -> str:
    """
    Comparison form for set-valued answers.

    Korean regulation is copied out of PDFs with full-width punctuation, hard
    spaces and inconsistent spacing around particles. Comparing raw strings
    scores a correct answer wrong for a trailing full stop, which measures
    transcription rather than knowledge.
    """
    s = unicodedata.normalize("NFKC", text)
    s = _PUNCT.sub(" ", s).strip(_TRAILING)
    return s.casefold()


# A set answer is graded exactly or by token coverage, and which one is right
# is a property of the answer, not of the track that produced it. Deciding it
# here means every builder gets the same call and a new track cannot forget it.
NAMESET_PROSE_CHARS = 12


def nameset_match_mode(items) -> str:
    """
    "exact" for short names, "fuzzy" for clause-length prose.

    A regulation's 각 호 is a sentence, and a model will legitimately abbreviate
    or renumber it; comparing those as strings measures transcription. A render's
    element names are two or three words with one right spelling, and loosening
    them would let a near-miss pass. Measured over the built sets the two are
    far apart — 7 characters for vlm names against 25-32 for clause text — so
    the boundary is not a close call.
    """
    lens = [len(str(x)) for x in (items or []) if str(x).strip()]
    if not lens:
        return "exact"
    return "fuzzy" if (sum(lens) / len(lens)) >= NAMESET_PROSE_CHARS else "exact"


# Units as they are written in Korean regulation, and the symbol an English
UNIT_EN = {
    "mm": "mm", "cm": "cm", "m": "m", "㎡": "m2", "㎥": "m3", "kg": "kg",
    "톤": "t", "kN": "kN", "MPa": "MPa", "%": "%", "일": "days", "개월": "months",
    "년": "years", "명": "persons", "회": "times", "배": "times", "층": "storeys",
    "시간": "hours", "분": "minutes", "원": "KRW",
}

QUALIFIER_EN = {"이상": "at least", "이하": "at most", "미만": "less than",
                "초과": "more than", "이내": "within"}


def mining_vocab(cfg: Dict[str, Any] | None = None) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    The units and qualifiers the threshold miner looks for, and their English
    labels.

    A threshold reads "<figure> <unit> <qualifier>" in Korean and
    "<qualifier> <figure> <unit>" in English, and neither the units nor the
    qualifier words carry over. Hard-coded here, an English corpus mined zero
    numeric items from 4,479 chunks -- the miner found nothing to match, which
    looks like a corpus with no thresholds and was a vocabulary with no
    English. `config.json` replaces either table under "mining".
    """
    m = (cfg or {}).get("mining") or {}
    units = dict(m.get("units") or UNIT_EN)
    quals = dict(m.get("qualifiers") or QUALIFIER_EN)
    return units, quals


def item_lang(cfg: Dict[str, Any] | None = None) -> str:
    """
    The language an item's keyed fields are written in.

    Every builder writes question_ko / instruction_ko / verified_ko and scores
    against them, so an English corpus produced items whose keyed question was
    Korean text wrapped around English units -- "6feet로 확인되었다". The field
    names stay as they are: they name the slot a grader reads, and renaming
    them would break every published answer key. What they hold is a setting.
    """
    return str(((cfg or {}).get("mining") or {}).get("item_lang", "ko"))


def clause_for(cfg, match, document: str | None = None) -> str | None:
    """The citation an item carries: from the passage, else from the document.

    A Korean standard repeats 제12조 in the body it governs, so mining the body
    finds the citation. A CFR section states its number in the heading and then
    refers to its neighbours, so the body alone left 79 of 93 English items
    with no citation and the rest citing the wrong thing. The fallback pattern
    reads the number off the document identifier and is a setting, because
    whether a corpus cites itself in the body is a property of the corpus.
    """
    if match:
        return clause_label(cfg, *match.groups()[:2])
    pat = ((cfg or {}).get("clause_format") or {}).get("from_document")
    if pat and document:
        m = re.search(pat, str(document))
        if m:
            return clause_label(cfg, *m.groups()[:2])
    return None


def clause_label(cfg, article: str, para: str | None = None,
                 title: str | None = None) -> str:
    """
    How this corpus cites a clause.

    Korean statute writes 제12조제3항 and heads a clause 제12조(제목); a federal
    rule writes § 1926.501(b) and heads it § 1926.501 Title. The strings are a
    citation convention, so they are settings -- without them an English item
    carried a Korean label wrapped around an English section number.
    """
    f = (cfg or {}).get("clause_format") or {}
    out = str(f.get("article", "제{n}조")).format(n=article)
    if para:
        out += str(f.get("paragraph", "제{n}항")).format(n=para)
    if title:
        out = str(f.get("titled", "{clause}({title})")).format(clause=out, title=title)
    return out


def verified_note(cfg, ko: str, en: str) -> str:
    """The provenance note in the item language -- it is read by a person."""
    return en if item_lang(cfg) == "en" else ko


def qualifier_leads(cfg: Dict[str, Any] | None = None) -> bool:
    """Whether the qualifier precedes the figure, as it does in English."""
    return bool(((cfg or {}).get("mining") or {}).get("qualifier_leads", False))


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def manifest_entry(path: Path) -> Dict[str, Any]:
    """Checksum and size for one artefact, so a build can be proven identical."""
    return {"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "lines": sum(1 for _ in path.open(encoding="utf-8")) if path.suffix == ".jsonl" else None}


# Corpus access

def corpus_documents(cfg: Dict[str, Any]) -> List[Path]:
    """Every PDF in the corpus. Suffix match is case-insensitive."""
    return sorted(p for p in cfg["corpus_dir"].rglob("*")
                  if p.is_file() and p.suffix.lower() == ".pdf")


def source_metadata(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Collector metadata keyed by path relative to the project root."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in ("index.jsonl", "index_codil.jsonl"):
        path = cfg["metadata_dir"] / name
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            out[rec["relative_path"]] = rec
    return out


def rel(cfg: Dict[str, Any], path: Path | str) -> str:
    """Corpus-relative id, e.g. data/03_safety_and_disaster/rule.pdf."""
    p = Path(path).resolve()
    for base in (cfg["corpus_dir"].parent, PROJECT):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return str(p)


DAPT_FILE = "dapt_training_data.jsonl"
# From v0.5.2 the generator routes a document it judges amendment-exposed to a
# retrieval corpus instead of the training writers, so that document has no
# DAPT file at all. Reading only the DAPT file made a quarter of the corpus
# invisible to the benchmark — and the quarter that matters most, since those
# are the documents the retrieval tracks exist to score.
RAG_FILE = "rag_corpus.jsonl"
CHUNK_FILES = (DAPT_FILE, RAG_FILE)
SFT_FILE = "sllm_training_data.jsonl"


def generated_documents(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    One record per document that produced training data.

    Chunk text is read from the generated DAPT file rather than re-extracted
    from the PDF. That is both far faster — no re-parsing, no OCR of scanned
    documents — and more accurate: the benchmark then describes exactly the text
    a model was trained on, rather than a second extraction that might differ.
    """
    docs: List[Dict[str, Any]] = []
    # One record per document folder. A document routed to `both` has two chunk
    # files holding the same text; the DAPT one wins so an item's provenance
    # keeps naming the file the model was trained from.
    by_folder: Dict[Path, Path] = {}
    for name in CHUNK_FILES:
        for path in sorted(cfg["generated_dir"].rglob(name)):
            by_folder.setdefault(path.parent, path)

    for folder, path in sorted(by_folder.items()):
        try:
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception as exc:
            log("corpus").warning("unreadable, skipping: %s (%s)", path, exc)
            continue
        # Row index and digest travel with the text. An evaluation item has to be
        chunk_rows = [{"row_index": i, "text": r["text"], "sha256": sha256_text(r["text"])}
                      for i, r in enumerate(rows) if r.get("text")]
        if not chunk_rows:
            continue
        docs.append({
            "stem": folder.name,
            "category": folder.relative_to(cfg["generated_dir"]).parts[0],
            "source_name": rows[0].get("source_name", folder.name + ".pdf"),
            "source_org": rows[0].get("source_org", ""),
            "source_date": str(rows[0].get("source_date", "")),
            "generated_dir": str(folder.relative_to(cfg["generated_dir"])),
            "dataset_file": str(path.relative_to(cfg["generated_dir"])),
            # train | both | retrieve, as the generator decided. An item mined
            # from a retrieved document is scored on retrieval, not on recall.
            "routing": (rows[0].get("routing") or {}).get("route")
                       if path.name == RAG_FILE else "train",
            "chunks": [c["text"] for c in chunk_rows],
            "chunk_rows": chunk_rows,
        })
    return docs


def corpus_path_for(cfg: Dict[str, Any], doc: Dict[str, Any]) -> str | None:
    """Locate the source PDF a generated document came from, if it is still there."""
    cand = cfg["corpus_dir"] / doc["generated_dir"]
    for p in (cand.with_suffix(".pdf"), cand.parent / doc["source_name"]):
        if p.is_file():
            return rel(cfg, p)
    hits = list((cfg["corpus_dir"] / doc["category"]).rglob(doc["stem"] + ".pdf"))
    return rel(cfg, hits[0]) if hits else None


def extractor(cfg: Dict[str, Any]):
    """The pipeline's own extractor, so chunking matches the training data."""
    sys.path.insert(0, str(cfg["pipeline_dir"]))
    from src.config import PipelineConfig       # noqa: PLC0415
    from src.pdf_extractor import PDFExtractor   # noqa: PLC0415
    return PDFExtractor(PipelineConfig.load_default(str(cfg["pipeline_dir"] / "config.json")))


def iter_chunks(cfg: Dict[str, Any], paths: Iterator[Path]):
    """(path, chunks) per document, skipping those that yield nothing."""
    ex = extractor(cfg)
    for p in paths:
        try:
            chunks = ex.extract_chunks(Path(p))
        except Exception as exc:          # a broken PDF is not fatal to a build
            log("corpus").warning("extract failed: %s (%s)", Path(p).name, exc)
            continue
        if chunks:
            yield Path(p), chunks
