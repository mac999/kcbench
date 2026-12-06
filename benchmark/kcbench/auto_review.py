#!/usr/bin/env python3
"""
Judge a review queue with a frontier model, beside the expert.

    python cb.py autoreview --queue review_queue.jsonl --dry-run
    python cb.py autoreview --queue review_queue.jsonl
    python cb.py autoreview --queue review_queue.jsonl --provider openai --limit 20
    python cb.py autoreview --queue review_queue.jsonl --fill

Each item goes to the model with its question, benchmark answer and source
excerpt, and comes back as the same three fields an expert fills in: verdict
(ok / broken / ambiguous), fixed answer and note. The result is stored on the
row as `ai_review`, next to the expert's fields and never in them, so the
review tab shows it as a suggestion and `review --apply` reads only what a
person decided. `--fill` is the exception: it copies the suggestion into rows
nobody has judged yet, marking the note with the model's name.

Items an expert already judged are skipped unless `--all` is given (useful to
measure how often the model agrees). Items that already carry an `ai_review`
are skipped unless `--redo` is given. The queue is written back every few items,
re-read each time so that verdicts saved from the review tab meanwhile are kept;
the version before the run is kept as .bak.

Settings live under "auto_review" in the config, one block per provider. API
keys do not: they are read from the secrets file ("secrets_file", default
~/.kcbench/secrets.json), then from the provider's usual environment variable.
The secrets file is plain JSON:

    {"anthropic_api_key": "sk-ant-...", "openai_api_key": "sk-..."}

With no key anywhere, the Anthropic client still uses an `ant auth login`
profile if one exists. Each provider needs its own package, which nothing else
in the benchmark uses: pip install anthropic, or pip install openai.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from kcbench.common import add_common_args, log, read_jsonl, resolve_config, utc_now

LOG = log("autoreview")

VERDICTS = ("ok", "broken", "ambiguous")

# Used when the config has no "auto_review" block, or leaves a key out.
SETTINGS_DEFAULTS: Dict[str, Any] = {
    "provider": "anthropic",
    "secrets_file": "~/.kcbench/secrets.json",
    "workers": 4,
    "checkpoint_every": 10,
    "anthropic": {"model": "claude-opus-5-5", "effort": "high",
                  "max_tokens": 16000, "fallbacks": "default"},
    "openai": {"model": "gpt-5", "reasoning_effort": "medium", "base_url": ""},
}

SYSTEM = """\
You check the answer key of a benchmark built from building, construction and \
safety regulations. Each item was mined automatically from a regulation \
excerpt: a question, the benchmark answer, and the excerpt it came from.

Decide whether the benchmark answer follows from the excerpt. Judge the answer \
key, not how hard the question is, and use nothing beyond the excerpt for the \
verdict.

verdict:
- ok: the answer follows from the excerpt and answers the question as asked.
- broken: the answer is wrong or incomplete, lists items that do not belong, \
cites the wrong clause, or the question cannot be answered from the excerpt.
- ambiguous: the excerpt supports more than one defensible answer.

When the benchmark answer is entail, contradict or neutral, it claims whether \
the case described in the question satisfies the excerpt's requirement; judge \
that claim. When it is an abstention such as "자료 없음" or "no data", it claims \
the excerpt does not contain the answer; judge that claim.

fixed_answer: only when the verdict is broken and the correct answer is clear \
from the excerpt, written in the same form as the benchmark answer (a JSON \
list stays a JSON list). Otherwise an empty string.
note: one or two sentences on what you checked and, if broken or ambiguous, \
what is wrong. Write it in the language of the question."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "fixed_answer": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["verdict", "fixed_answer", "note"],
    "additionalProperties": False,
}


class ReviewError(Exception):
    """One item could not be judged; the run goes on without it."""


# ── providers ─────────────────────────────────────────────────────────────
# One class per API. Adding a provider is a subclass and an entry in PROVIDERS;
# nothing else in this file names a vendor.

class Reviewer:
    name = ""
    package = ""
    env_key = ""

    def __init__(self, opts: Dict[str, Any], key: str | None, key_help: str = ""):
        self.opts = opts
        self.key_help = key_help
        try:
            self.sdk = __import__(self.package)
        except ImportError as exc:
            raise SystemExit(
                f"AI review stopped: the '{self.package}' package is not installed in "
                f"the Python that runs the benchmark ({sys.executable}).\n"
                f"Install it there and run again:\n"
                f"    \"{sys.executable}\" -m pip install {self.package}") from exc
        # A wrong key, model name or setting fails every item the same way, so
        # it stops the run instead of being retried item by item. TypeError is
        # what the SDK raises when it finds no credentials at all.
        self.fatal = tuple(getattr(self.sdk, n) for n in (
            "AuthenticationError", "PermissionDeniedError", "NotFoundError",
            "BadRequestError") if hasattr(self.sdk, n)) + (TypeError,)
        self.auth_errors = tuple(getattr(self.sdk, n) for n in (
            "AuthenticationError", "PermissionDeniedError") if hasattr(self.sdk, n)) + (TypeError,)
        self.client = self.make_client(key)

    def stop_message(self, exc: Exception) -> str:
        """Why the run stopped, with where the key is read from when it is a key problem."""
        msg = f"AI review stopped ({self.name}): {exc}"
        if isinstance(exc, self.auth_errors) and self.key_help:
            msg += "\n" + self.key_help
        return msg

    def make_client(self, key: str | None) -> Any:
        raise NotImplementedError

    def ask(self, system: str, user: str) -> Tuple[Dict[str, Any], str]:
        """The parsed verdict and the model that actually answered."""
        raise NotImplementedError


class AnthropicReviewer(Reviewer):
    name, package, env_key = "anthropic", "anthropic", "ANTHROPIC_API_KEY"

    def make_client(self, key):
        # No key: the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
        return self.sdk.Anthropic(api_key=key) if key else self.sdk.Anthropic()

    def ask(self, system, user):
        o = self.opts
        output_config: Dict[str, Any] = {"format": {"type": "json_schema", "schema": SCHEMA}}
        if o.get("effort"):
            output_config["effort"] = o["effort"]
        kw = dict(model=o["model"], max_tokens=int(o.get("max_tokens") or 16000),
                  system=system, messages=[{"role": "user", "content": user}],
                  output_config=output_config)
        if o.get("fallbacks"):
            # On a policy decline the API reruns the request on a fallback model.
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks=o["fallbacks"], **kw)
        else:
            resp = self.client.messages.create(**kw)
        if resp.stop_reason == "refusal":
            raise ReviewError("the model declined the item")
        if resp.stop_reason == "max_tokens":
            raise ReviewError("the reply hit max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return json.loads(text), resp.model


class OpenAIReviewer(Reviewer):
    name, package, env_key = "openai", "openai", "OPENAI_API_KEY"

    def make_client(self, key):
        kw: Dict[str, Any] = {}
        if key:
            kw["api_key"] = key
        if self.opts.get("base_url"):
            kw["base_url"] = self.opts["base_url"]
        try:
            return self.sdk.OpenAI(**kw)
        except self.sdk.OpenAIError as exc:
            raise SystemExit(f"AI review stopped (openai): no API key found.\n"
                             + self.key_help) from exc

    def ask(self, system, user):
        o = self.opts
        kw: Dict[str, Any] = dict(
            model=o["model"],
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "review_verdict", "strict": True, "schema": SCHEMA}})
        if o.get("reasoning_effort"):
            kw["reasoning_effort"] = o["reasoning_effort"]
        resp = self.client.chat.completions.create(**kw)
        msg = resp.choices[0].message
        if getattr(msg, "refusal", None):
            raise ReviewError(f"the model declined the item: {msg.refusal}")
        if resp.choices[0].finish_reason == "length":
            raise ReviewError("the reply hit the length limit")
        return json.loads(msg.content or ""), resp.model


PROVIDERS = {"anthropic": AnthropicReviewer, "openai": OpenAIReviewer}


# ── settings ──────────────────────────────────────────────────────────────

def settings_for(cfg: Dict[str, Any], provider: str | None,
                 model: str | None) -> Dict[str, Any]:
    """SETTINGS_DEFAULTS, then the config's "auto_review" block, then flags."""
    user = cfg.get("auto_review") or {}
    s = {k: v for k, v in SETTINGS_DEFAULTS.items() if not isinstance(v, dict)}
    s.update({k: v for k, v in user.items() if not isinstance(v, dict)})
    s["provider"] = provider or s["provider"]
    if s["provider"] not in PROVIDERS:
        raise SystemExit(f"unknown provider {s['provider']!r}; one of: "
                         + ", ".join(PROVIDERS))
    opts = dict(SETTINGS_DEFAULTS.get(s["provider"], {}))
    opts.update(user.get(s["provider"]) or {})
    if model:
        opts["model"] = model
    s["opts"] = {k: v for k, v in opts.items() if not k.startswith("_")}
    return s


def api_key(provider: str, env_key: str, secrets_file: str) -> str | None:
    """The secrets file first, then the environment; None lets the SDK decide."""
    path = Path(os.path.expanduser(secrets_file or ""))
    if secrets_file and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise SystemExit(f"{path} is not valid JSON: {exc}") from exc
        key = (data or {}).get(f"{provider}_api_key")
        if key:
            return key
    return os.environ.get(env_key) or None


def key_help(provider: str, env_key: str, secrets_file: str) -> str:
    """Where the key is looked for, for the message a key problem stops the run with."""
    path = Path(os.path.expanduser(secrets_file or "~/.kcbench/secrets.json"))
    state = "exists" if path.is_file() else "does not exist yet"
    return (f"The key is read from \"{provider}_api_key\" in {path} ({state}; "
            f"benchmark/secrets.example.json shows the format), "
            f"or from the {env_key} environment variable.")


# ── prompt and queue ──────────────────────────────────────────────────────

def _text(v: Any) -> str:
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return "" if v is None else str(v)


def item_prompt(row: Dict[str, Any]) -> str:
    parts = [("question", row.get("question_ko") or row.get("question_en")),
             ("benchmark_answer", row.get("answer")),
             ("item_type", row.get("eval_type")),
             ("document", row.get("document")),
             ("clause", row.get("clause")),
             ("threshold", row.get("threshold")),
             ("source_question", row.get("source_question")),
             ("excerpt", row.get("context"))]
    return "\n\n".join(f"<{k}>\n{_text(v)}\n</{k}>" for k, v in parts
                       if v not in (None, "", [], {}))


def judge(reviewer: Reviewer, row: Dict[str, Any], provider: str) -> Dict[str, Any]:
    try:
        out, model = reviewer.ask(SYSTEM, item_prompt(row))
    except json.JSONDecodeError as exc:
        raise ReviewError(f"the reply was not JSON: {exc}") from exc
    verdict = str(out.get("verdict", "")).strip()
    if verdict not in VERDICTS:
        raise ReviewError(f"unknown verdict {verdict!r}")
    return {"verdict": verdict,
            "fixed_answer": str(out.get("fixed_answer", "")).strip(),
            "note": str(out.get("note", "")).strip(),
            "provider": provider, "model": model, "at": utc_now()}


def write_back(path: Path, results: Dict[str, Dict[str, Any]], fill: bool) -> None:
    """Fold results into the queue as it is on disk now, not as it was read:
    the review tab may have saved a verdict while the run was going."""
    rows = read_jsonl(path)
    for r in rows:
        ai = results.get(r.get("id", ""))
        if not ai:
            continue
        r["ai_review"] = ai
        if fill and not (r.get("verdict") or "").strip():
            r["verdict"] = ai["verdict"]
            if not (r.get("fixed_answer") or "").strip():
                r["fixed_answer"] = ai["fixed_answer"]
            if not (r.get("note") or "").strip():
                r["note"] = f"[AI {ai['model']}] {ai['note']}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    tmp.replace(path)


def find_queue(name: str, cfg: Dict[str, Any]) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    in_out = Path(cfg["out_dir"]) / name
    if in_out.is_file():
        return in_out
    raise SystemExit(f"no such queue: {name} (looked here and in {cfg['out_dir']})")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Judge a review queue with a frontier model",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_common_args(ap)
    ap.add_argument("--queue", required=True, metavar="FILE",
                    help="the review queue (a path, or a file name in the out directory)")
    ap.add_argument("--provider", choices=sorted(PROVIDERS),
                    help="override auto_review.provider")
    ap.add_argument("--model", help="override the provider's model")
    ap.add_argument("--limit", type=int, help="judge at most this many items")
    ap.add_argument("--all", action="store_true",
                    help="also judge items an expert already judged")
    ap.add_argument("--redo", action="store_true",
                    help="judge again items that already carry an ai_review")
    ap.add_argument("--fill", action="store_true",
                    help="copy the AI verdict into items nobody has judged yet")
    ap.add_argument("--secrets", metavar="FILE", help="override auto_review.secrets_file")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the prompt for the first item and stop; no API call")
    args = ap.parse_args()
    cfg = resolve_config(args)
    s = settings_for(cfg, args.provider, args.model)
    # the SDKs' HTTP clients log every request at INFO; the progress lines say enough
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)

    queue = find_queue(args.queue, cfg)
    rows = read_jsonl(queue)
    todo = [r for r in rows
            if r.get("id")
            and (args.all or not (r.get("verdict") or "").strip())
            and (args.redo or not r.get("ai_review"))]
    if args.limit:
        todo = todo[:args.limit]
    LOG.info("%s: %d row(s), %d to judge with %s %s", queue.name, len(rows),
             len(todo), s["provider"], s["opts"].get("model"))
    if not todo:
        LOG.warning("nothing to judge: every row already has %s. Add --all to judge "
                    "expert-reviewed rows too, --redo to judge them again.",
                    "an AI review" if args.all else "an expert verdict or an AI review")
        return 0
    if args.dry_run:
        print("--- system ---\n" + SYSTEM + "\n\n--- user (" + todo[0]["id"] + ") ---\n"
              + item_prompt(todo[0]))
        return 0

    cls = PROVIDERS[s["provider"]]
    secrets = args.secrets or s.get("secrets_file", "")
    key = api_key(cls.name, cls.env_key, secrets)
    help_text = key_help(cls.name, cls.env_key, secrets)
    if not key:
        LOG.warning("no %s key in the secrets file or %s. %s", cls.name, cls.env_key, help_text)
    reviewer = cls(s["opts"], key, help_text)

    backup = queue.with_suffix(queue.suffix + ".bak")
    backup.write_bytes(queue.read_bytes())

    results: Dict[str, Dict[str, Any]] = {}
    failed: List[str] = []
    every = max(1, int(s.get("checkpoint_every") or 10))
    pending = 0
    with ThreadPoolExecutor(max_workers=max(1, int(s.get("workers") or 1))) as pool:
        futures = {pool.submit(judge, reviewer, r, s["provider"]): r["id"] for r in todo}
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                item_id = futures[fut]
                try:
                    results[item_id] = fut.result()
                    pending += 1
                except reviewer.fatal as exc:
                    raise SystemExit(reviewer.stop_message(exc)) from exc
                except Exception as exc:          # one bad item does not end the run
                    failed.append(item_id)
                    LOG.warning("%s: %s", item_id, exc)
                if pending >= every:
                    write_back(queue, results, args.fill)
                    pending = 0
                    LOG.info("%d/%d judged", n, len(todo))
        finally:
            for f in futures:
                f.cancel()
            if results:
                write_back(queue, results, args.fill)

    counts = Counter(v["verdict"] for v in results.values())
    LOG.info("judged %d, failed %d - %s (previous queue kept as .bak)", len(results),
             len(failed), ", ".join(f"{v} {counts[v]}" for v in VERDICTS))
    human = {r["id"]: r["verdict"].strip() for r in rows
             if r.get("id") and (r.get("verdict") or "").strip()}
    both = [(human[i], v["verdict"]) for i, v in results.items() if i in human]
    if both:
        agree = sum(1 for h, a in both if h == a)
        LOG.info("agreement with the expert on %d item(s): %d (%.0f%%)",
                 len(both), agree, 100 * agree / len(both))
    if args.fill:
        LOG.info("blank verdicts were filled from the AI review; "
                 "check them in the review tab before: python cb.py review --apply")
    return 1 if failed and not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
