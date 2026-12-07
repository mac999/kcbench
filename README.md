# kcbench

Build a frozen, provenance-verified benchmark from your own document corpus —
use cases, answer keys, mining rules and grading prompts all defined in
[`config_kr.json`](benchmark/config_kr.json) / [`config_us.json`](benchmark/config_us.json) — and score any Ollama-served LLM or
VLM on it, closed book,
open book or retrieved, to measure whether fine-tuning on that corpus
actually taught a model anything.

The question this answers is narrow on purpose: *did training help, and where?*
It compares a base checkpoint against a fine-tuned one on identical frozen
items. It is not a leaderboard. Items are mined from source documents by rule
and verified against the text they came from, not written by domain experts, so
an absolute score means little next to a published benchmark. The delta between
two checkpoints is the number that carries information.

The machinery is domain-agnostic: it takes a directory of chunked documents,
mines factual questions from them, holds out the source material, and scores a
model on what it withheld. It ships configured for the corpus it was built
against — Korean construction standards (KDS/KCS), safety regulation and IFC
building models — which is where the name comes from: **K**orean
**c**onstruction. Everything domain-specific is in the settings file and a handful
of prompt strings; see [Adapting it to another
domain](#adapting-it-to-another-domain).

To use it, start at [Install](#install). To see what it produces, read the
[worked example](#worked-example-1-korean-construction-corpus-basic): a two-stage
DAPT and SFT campaign on the corpus it was built for, reported stage by stage
against the metric each stage is supposed to move.

Everything also runs from a browser. `cb.py webview` serves a local page laid
out the way the benchmark is used: the frozen item sets and their answer keys on
the left, the checkpoints scored against them on the right, and in the middle
whatever you select — items, a render, or a run file drawn as charts. See
[The browser view](#the-browser-view).

![The kcbench console with the vlm track selected. The left panel lists each
item set with its item count and answer types; the middle pages through mined
items with the expected answer shown beside each question; the right lists the
scored checkpoints.](doc/webview1.png)

![The same console with the uc5 incident track open. Its card is badged
fuzzy-match and training-side 96, and the item below shows the Korean list its
answer key expects.](doc/webview2.png)

A hosted copy of that console is at the
[kcbench console demo](https://7kraze5zhvdtss-8888.proxy.runpod.net/):
read-only, showing the v0.5.4 key with a set of its runs already loaded, so the item sets and charts can
be browsed without installing anything. It runs on metered hardware and is
brought up only while someone needs it — if the link does not answer, it is
switched off rather than broken. To raise your own copy instead, see
[The browser view](#the-browser-view).

**Contents**

- [Install](#install) — dependencies, and the inference server
- [Use](#use) — the nineteen commands, and what each does
- [Layout](#layout) — what each file in the repository does
- [Metric reference](#metric-reference) — every number in a run file, defined and sourced
- [Revision history](#revision-history) — major revisions and the measurements behind them
- [Evaluation design](#evaluation-design--held-out-and-contaminated-probe-sets) — the held-out and probe sets, and why one is contaminated on purpose
- [Workflow](#workflow) — build, baseline, train, register, score, compare — in order
- [Data-centric development loop](#data-centric-development-loop) — what to do with the numbers, and the line against Goodharting
- [Track reference](#track-reference--item-counts-and-answer-types) — the shipped item sets, their sizes and answer types
- [Reading the worked examples](#reading-the-worked-examples) — what the synthetic provenance limits, and what the next phase tests
- [Worked example-1](#worked-example-1-korean-construction-corpus-basic) — DAPT and SFT on Korean construction regulation: what each stage moved, and why closed-book recall did not
- [Worked example-2](#worked-example-2-korean-construction-corpus-advanced) — document routing, preference and verifier tracks, and what a second generator release changed
- [Worked example-3](#worked-example-3-english-instantiation-29-cfr-1926) — the English dataset built from 29 CFR 1926, its settings file and its known defects
- [Worked example-4](#worked-example-4-does-a-larger-verified-training-set-train-a-better-model) — the v0.5.3 training data fine-tuned and compared against v0.5.2: where more data helped, and the task type that made it collapse
- [Worked example-5](#worked-example-5-does-the-v054-training-data-repair-the-collapse) — the v0.5.4 training data and answer key: what the repaired rows fixed, and the 43 refusal rows that still destabilise one seed in three
- [Retrieval ablation and item validity](#retrieval-ablation-and-item-validity) — where the detail lives
- [System design implications](#system-design-implications) — what the findings imply for the system that motivated them
- [Adapting it to another domain](#adapting-it-to-another-domain) — what to change when the corpus is not construction
- [Limits](#limits) — what this benchmark cannot decide

The longest sections live in their own files so this one stays readable:
[doc/worked-example.md](doc/worked-example.md) (the full campaign),
[doc/worked-example-2.md](doc/worked-example-2.md),
[doc/worked-example-3.md](doc/worked-example-3.md),
[doc/worked-example-4.md](doc/worked-example-4.md),
[doc/worked-example-5.md](doc/worked-example-5.md),
[doc/retrieval-and-validity.md](doc/retrieval-and-validity.md),
[doc/metrics.md](doc/metrics.md).

## Install

Python 3.11 or newer. The core depends on nothing but `requests`; everything
else is optional and imported only by the command that needs it.

```
python -m venv venv && . venv/bin/activate   # venv\Scripts\activate on Windows
pip install -r requirements.txt              # scoring and building
```

Or as a package, with extras per feature:

```
pip install -e ./benchmark                   # same core, importable anywhere
pip install -e "./benchmark[all]"            # plus the browser view, ppl, training
```

The extras are `[web]` (flask and openpyxl, the browser view), `[ppl]` (torch and
transformers, local perplexity) and `[train]` (those plus peft). Installing
the package does not move the data: the tool is documented against the
`ground_truth*/` answer keys in this repository, so run it from the checkout
either way — the `run_cli` launchers find the venv on their own.

Scoring goes through an [Ollama](https://ollama.com) server for `sft`, `vlm`
and the use-case tracks. `dapt` loads the checkpoint locally instead, because
perplexity needs logprobs over a fixed text rather than generation.

```
OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=4 ollama serve
ollama pull qwen3:8b                        # the model under test
```

`OLLAMA_MAX_LOADED_MODELS` must be at least 4: the model under test and the
three judges below stay loaded together. With fewer, the panel evicts itself
on every judged item and scoring runs several times slower, with the same
scores.

Two kinds of track need more than the model under test. Prose answers
(`uc7_requirement`, and `uc6` reasons) are graded by a judge panel, and
retrieval (`rag`, plus the sentence metric's semantic axis) needs an embedder;
without them those scores degrade silently — the panel shrinks and the run is
marked provisional rather than failing.

```
ollama pull exaone3.5:7.8b                  # judges: three lineages, so a
ollama pull glm4:9b                         #   majority is not unanimity
ollama pull gemma2:9b
ollama pull bge-m3                          # embedder for rag and sentence
ollama pull llama3.3:70b                    # optional, 42 GB: leads the panel
                                            #   when present, skipped when not
```

The panel is configured under `judges` in the settings file; judges sharing the
tested model's family are excluded automatically, so testing an exaone or glm
model needs one more family pulled in their place.

## Use

Everything runs through one entry point, `cb.py`. Each command takes its own
flags, shown by `python cb.py <command> -h`. Commands that take `--tracks` take
the names listed under [What each track contains](#track-reference--item-counts-and-answer-types).

Four answer keys ship with the repository. `ground_truth_v054/` is the current
one: the v0.5.3 corpus, holdout and split with the mining rules repaired after
the expert review, plus the uc8 citation track; pass it with
`-c config_kr_v054.json` and see
[worked example-5](#worked-example-5-does-the-v054-training-data-repair-the-collapse).
`ground_truth_v053/` is the unrepaired build of the same corpus, scored in
[worked example-4](#worked-example-4-does-a-larger-verified-training-set-train-a-better-model)
(`-c config_kr_v053.json`). `ground_truth_v052/` is the key the first published
scores were measured on and the default `out_dir`, built against the corpus
regenerated with generator v0.5.2 and scored in
[worked example-2](#worked-example-2-korean-construction-corpus-advanced).
`ground_truth/` is the first build, kept so worked example-1 stays
reproducible; point any command back at it from `benchmark/`:

```
python cb.py eval -m qwen3:8b --tag base -o ../ground_truth --closed-book
```

or set `out_dir` in a copy of the settings file. Both ship as evaluation sets only
-- questions, answers and citations. Their `train/` splits and raw-chunk files
carry source text and stay local; rebuild them from the corpus with `cb.py
build` and `split` as the [Workflow](#workflow) describes before training.

The dataset behind them is on
[Google Drive](https://drive.google.com/drive/folders/1Cz7S-QhXRwQgsajDDyjBAC8vK30jQQTN?usp=sharing).
In the shared folder, `data/` holds the source documents (the raw corpus),
`train_data/` the synthetic AI-ready training set generated from it,
`metadata/` the collector catalogues, `train_data_v053/` and `train_data_v054/`
the v0.5.3 and v0.5.4 regenerations of `train_data/`, and `scripts/`, `certs/` and `summary.md` how it
was collected. One command fetches the three data folders into place —
`./download_dataset.sh` (or `download_dataset.bat` on Windows) installs gdown
into the same interpreter the launchers use, downloads them, resumes if
interrupted, and is safe to re-run. `./download_dataset.sh v053` fetches
`train_data_v053/` instead of `train_data/`, into `train_data_v053/train_data`,
beside the shared `data/` and `metadata/`; score it with
`-c config_kr_v053.json`. `./download_dataset.sh v054` fetches the v0.5.4
training set into `train_data_v054/train_data`; it feeds the v0.5.4 training
split rather than a new key (the v0.5.4 key is mined from the v0.5.3 corpus),
so write the split with
`cb.py split -c config_kr_v054_gen_norefusal.json --out-train ../ground_truth_v054/train_gen054_norefusal`.
A trailing `generated` (`./download_dataset.sh v053 generated`) fetches the
regeneration alone, without `data/` and `metadata/`: enough to build the
retrieval corpus of the v0.5.4 key. `benchmark/tools_m1_export.py -c
config_kr_v054.json --out ../ref_sets_v054 --corpus` then writes the held-out
items as KCAX m1 reference sets and `corpus.jsonl`, the whole generated corpus
deduplicated by sha256, against which an item's `trace.chunk_sha256` marks its
gold chunk.
Downloading by hand works too: put the
three data folders into the repository as `train_data_v052/`, keeping their
names:

```
train_data_v052/
  data/          source documents        -> corpus_dir
  train_data/    synthetic training set  -> generated_dir
  metadata/      collector catalogues    -> metadata_dir
```

The suffix is the generator release that produced the set. A dataset
regenerated with a later release goes in its own folder -- the v0.5.3
regeneration is `train_data_v053/`, keyed by `ground_truth_v053/` and built
with `config_kr_v053.json` -- so two generations are never mixed in one tree.

Pick the variant with `-c`: `config_kr.json` for this corpus,
`config_us.json` for the English one (29 CFR 1926, under `train_data_us/`).
Neither is the default — with both present the tools ask which, because a
reproduction must not depend on which file happens to be named
`config.json`. Each variant names its own corpus, generated set and answer
key, so the two never write into each other. Pass `-c` each time, or set
`KCBENCH_CONFIG=<file>` to choose one when several are present and no `-c` is
given (the browser view sets it for the jobs it starts). The item sets
alone score any model closed or open book; the download additionally unlocks
`ppl` and `rag` (both read the held-out chunks), the image tracks (`vlm`,
`uc3_bim_site`), `verify`, and the full rebuild -- `cb.py build` and `split`
regenerate `track1_dapt.jsonl` and the training split deterministically from
the published `holdout.json`, which is what training reads.

| Command | What it does |
|---|---|
| `build` | run every build stage in order |
| `holdout` | reserve the evaluation documents |
| `tracks` | mine the dapt, sft and vlm items from the held-out documents |
| `probe` | mine the training-side probe set |
| `requirement` | mine the uc7 requirement items from threshold items |
| `citation` | derive the uc8 clause-citation items from keyed items |
| `usecases` | build the use-case tracks from the config registry |
| `split` | write the training split, holdout excluded |
| `verify` | trace every item to its source and prove nothing trains on it |
| `eval` | score a model over the generation tracks |
| `ppl` | score the dapt track's perplexity locally |
| `ece` | expected calibration error — is the model's confidence justified |
| `compare` | compare two runs, with a significance test |
| `rag` | score with retrieved context instead of the gold clause |
| `selfcheck` | hallucination signal from sampling consistency, no answer key |
| `volatility` | classify items by whether a revision changes the answer |
| `matrix` | score several models and tabulate |
| `sample` | draw a labelling sample for a human reviewer |
| `triage` | pick the items a human should review |
| `sheet` | render a review queue as a spreadsheet, or fold one back |
| `autoreview` | judge a review queue with Claude or OpenAI, as a suggestion beside the expert's verdict |
| `review` | apply review verdicts, kept across rebuilds |
| `export` | package the built benchmark, with an lm-eval-harness config |
| `webview` | browse and run the whole thing in a browser |

Build the benchmark from a corpus. `build` runs the stages in order: split the
holdout, mine the tracks, mine the probe, build the use-case tracks, write the
training split, verify provenance, then export.

```
python cb.py build
python cb.py build -i /data/my_corpus -o /tmp/bench --config my.json
```

Score a model, once per book setting:

```
python cb.py eval -m qwen3:8b       --tag base  --tracks sft --closed-book
python cb.py eval -m my-finetune:v1 --tag ft-v1 --tracks sft --closed-book
python cb.py ppl  -m ./out/my-dapt  --tag ft-v1-ppl        # the dapt track
```

Ask whether its confidence is worth anything — expected calibration error over
the same items:

```
python cb.py ece -m my-finetune:v1 --tag ft-v1-ece --tracks sft --closed-book
```

Compare them. This is the step that produces the answer:

```
python cb.py compare --base base --after ft-v1 --markdown report.md
```

Score several models side by side:

```
python cb.py matrix --models qwen3:8b,qwen3:14b,glm4:9b --tracks sft --book both
```

Long runs journal every scored item, so a run that dies resumes rather than
restarting. `run_resumable.sh` adds the retry loop around it:

```
./run_resumable.sh my-finetune:v1 ft-probe:probe ft-t2:2
```

Two guards stop a dead inference server from being scored as a bad model: a run
of failed calls aborts the track, and so does a run of blank replies, which is
what a server that answers but no longer generates looks like. Neither writes a
score file. The journal survives, so restarting picks up where it stopped.

### The browser view

`webview` serves a local page that runs these same commands and renders what
they produced. It is useful when you are reading items rather than scripting a
run — a mined question next to the passage it came from, a site photo beside the
item that asks about it, a run file as a scored dashboard instead of raw JSON.
Its review tab walks a `triage` queue item by item: the question, the keyed
answer and the source excerpt side by side, the surrounding passage one click
away, and a verdict saved back into the queue file (keyboard: 1/2/3 to judge,
arrows to move). The same queue downloads as a spreadsheet for a reviewer
outside the repository, and `cb.py sheet --merge` folds the filled workbook
back in.

The tab's AI review button runs `cb.py autoreview` on the open queue: Claude or
an OpenAI model judges each unjudged item against its excerpt and the result
is shown on the item as a suggestion, which counts only once it is adopted.
The model and provider are set under `auto_review` in the config (Settings
tab); API keys are read from `~/.kcbench/secrets.json` (format in
`benchmark/secrets.example.json`) or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`,
never from the config. Install the SDK of the provider you use:
`pip install anthropic` or `pip install openai`.

```
python cb.py autoreview --queue review_queue_demo.jsonl              # unjudged items only
python cb.py autoreview --queue Q --provider openai --model gpt-5   # override the config
python cb.py autoreview --queue Q --all --limit 5                   # expert-judged too; prints agreement
python cb.py autoreview --queue Q --redo                            # judge again over an earlier AI review
python cb.py autoreview --queue Q --fill                            # also copy into blank verdicts
python cb.py autoreview --queue Q --dry-run                         # print the prompt, call nothing
```

The result goes into each row's `ai_review` field; `--fill` is the only flag
that writes a verdict, and only where none exists. The queue is copied to
`.bak` before the first call, and `--secrets PATH` points at another key file.

```
python cb.py webview                       # opens http://127.0.0.1:8799
python cb.py webview --port 8800 --no-browser
webview.bat  --no-browser                  # the same, under a named environment
./webview.sh --no-browser
```

The two launchers exist because the page usually runs from a different
interpreter than the one on `PATH`. Both pass every argument through to
`cb.py webview` and check that Flask is installed before starting. The
interpreter is `KCBENCH_PY` if set, else a `venv/` or `.venv/` in the
repository root (either a Windows or a POSIX layout), else the `python` on
`PATH`; `webview.sh` also accepts `KCBENCH_VENV` for a venv kept elsewhere.
`run_cli` and `run_webview` at the repository root resolve the same way, so a
clone needs no absolute path anywhere.

| Flag | Default | What it does |
|---|---|---|
| `--port N` | `8799` | port to serve on |
| `--host ADDR` | `127.0.0.1` | interface to bind. Anything but localhost serves the corpus to the network and lets whoever reaches it start a command; the log says so when you do it |
| `--no-browser` | off | do not open a browser window on start |
| `--readonly` | off | a viewing demo: every route that runs a command or writes a file refuses, and the page hides those controls. What a public deployment should run |
| `--debug` | off | Flask's debug reloader, for working on the page itself |
| `-c, --config FILE` | `./config.json` when present | the settings file the page reads, edits and runs commands against; with several variants present, name one |
| `-o, --out-dir DIR` | from config | where run files are read from and commands write to |

It needs Flask, which nothing else in the benchmark does; `pip install flask`
and the module says so if it is missing. The review tab's spreadsheet download
also needs openpyxl (`pip install openpyxl`); without it the rest of the page
works and only that button reports the missing package. It takes the same path flags as every
other command (`-i`, `--corpus-dir`, `--metadata-dir`), so a page can be pointed
at any dataset variant the way a command can.

A clone is also a self-contained demo: the answer keys are in the repository
and `runs/demo-*.json` carry four scored runs with their per-item records
stripped, so the charts have something to draw without the dataset download.
The `Dockerfile` at the root packages exactly that — `docker build -t
kcbench-demo . && docker run -p 8799:8799 kcbench-demo` — serving the page
with `--readonly` on port 8799, small enough for the cheapest CPU host.

On a bare Ubuntu host, `./run_demo.sh [port]` does the same without Docker:
it installs Flask into the interpreter that will actually run the page
(Ubuntu images often carry two pythons, and `pip3` may not belong to
`python3`), steps over the distutils `blinker` that blocks a plain
`pip install flask`, and frees the port from a template's Jupyter. A RunPod
CPU pod runs the whole demo with one start command:

```
bash -c "apt-get update -qq; apt-get install -y -qq git python3-pip;
  git clone --depth 1 https://github.com/mac999/kcbench /app;
  bash /app/run_demo.sh 8888"
```

(8888 because that is the port a stock RunPod template already proxies;
any exposed HTTP port works.)

The [console demo](https://7kraze5zhvdtss-8888.proxy.runpod.net/)
linked at the top of this page is one such pod, kept off between uses.

The page is arranged the way the benchmark is used, not the way the disk is
laid out. On the left is the benchmark itself: one card per item set with its
count, answer types and how many items are training-side — the answer key,
which is what a before/after comparison rests on. Open one and its items read
with the expected answer on the same line as the question. The corpus and
generated data sit behind a second tab, since scoring never reads them, and
the settings file is editable in a third. On the right are the checkpoints scored
against those items, one card each; tick several and press Chart to draw them
on identical items, which is the only comparison this benchmark treats as
meaningful. The middle opens on the seven-step workflow from this README, each
step loading its command into the bar above, and thereafter shows whatever was
selected: paged records, a render or site photo on a canvas, a run file as bar
charts with 95% intervals, a `compare` file as a delta chart with its
significance. Selecting any folder that holds run files charts the folder. The
command bar across the top builds the argument line as you fill it in and shows
the `cb.py` invocation it will run; the log panel underneath streams the running
command live. Draggable splitters between all of it, dark and light themes,
Korean and English, all remembered per browser.

It is a reader and a launcher, not a second implementation: every number it
draws is read back out of a run file an ordinary command wrote, so the page
cannot disagree with what `cb.py` reports. It writes in two places only —
starting a command, and saving the settings file, which keeps a `.bak`. It binds to
localhost, refuses paths outside the directories the config names, and runs one
command at a time, because scoring loads a model and `ppl` loads a second copy
locally: on a unified-memory box, two at once is what kills long runs.

## Layout

```
benchmark/
  cb.py                  the only entry point: build, eval, ppl, compare, ...
  config_kr.json         Korean corpus settings; every tunable, overridden by flags
  config_us.json         English corpus settings (29 CFR 1926)
  run_resumable.sh       supervisor: retry, resume, stop when stuck
  webview.bat / .sh      start the browser view under the venv KCBENCH_PY names
  kcbench/
    build_holdout.py     choose the documents to withhold
    build_tracks.py      mine tracks 1-3 from the held-out documents
    build_probe.py       mine the probe from the trained-on documents
    build_usecases.py    build the use-case tracks from the config registry
    build_verdict.py     mine the verdict track from threshold items
    build_requirement.py mine the uc7 requirement track from threshold items
    build_citation.py    derive the uc8 citation track from keyed items
    mark_duplicates.py   mark held-out items that repeat a trained item
    build_all.py         run the build stages in order
    make_train_split.py  write the training split, holdout excluded
    verify_provenance.py prove where each item came from and that nothing trains on it
    evaluate.py          score a model over the generation tracks
    perplexity.py        score the dapt track locally
    compare.py           compare two runs, with a bootstrap significance test
    calibration.py       expected calibration error: is its confidence justified
    run_matrix.py        score several models and tabulate
    triage_items.py      pick the items a human should look at
    apply_review.py      fold human review decisions back into the set
    export_dataset.py    package the built benchmark, with an lm-eval-harness config
    rag_baseline.py      score with retrieved context instead of the gold clause
    selfcheck.py         sampling-consistency hallucination signal, no answer key
    webview.py           serve the browser view
    webui/               the page it serves: index.html, app.js, style.css
    common.py            config resolution, paths, shared helpers
  tools_breakdown.py     score by two axes at once, and a majority-class floor
  tools_subject_split.py split a run by whether the mined subject is well formed
  tools_rehead.py        repair a finished run's per-track summary without rescoring
  tools_m1_export.py     held-out items as KCAX m1 reference sets, with the retrieval corpus
training/
  dapt.py                stage 1, domain-adaptive pre-training
  sft.py                 stage 2, supervised fine-tuning
  merge.py               fold the adapter into the base weights
ground_truth_v052/       the answer key the published scores were measured on,
                         and the default out_dir. Item sets and holdout are
                         tracked; train/, runs/ and export/ are what the modules
                         build into it, kept local
ground_truth_v053/       the same, built from the v0.5.3 corpus with
                         -c config_kr_v053.json, scored in worked example-4
ground_truth_v054/       the current key: the v0.5.3 corpus with the repaired
                         mining rules and uc8, -c config_kr_v054.json; scored
                         in worked example-5
ground_truth/            the first answer key, kept so worked example-1 stays
                         reproducible (-o ../ground_truth)
ground_truth_us/         the English answer key for worked example-3, built from
                         29 CFR 1926 with -c config_us.json
train_data_v052/         the input side, downloaded from the Drive link in
                         Use: data/ (source documents), train_data/ (synthetic
                         training set), metadata/ -- the input-path defaults
train_data_v053/         the v0.5.3 regeneration of train_data/, sharing the
                         same corpus and catalogues
train_data_v054/         the v0.5.4 regeneration, split with
                         -c config_kr_v054_gen_norefusal.json
train_data_us/           the English input side, same three subdirectories,
                         collected by scripts/collect_ecfr.py
download_dataset.bat/.sh fetch the Drive dataset into train_data_v052/, resumable;
                         with v053, train_data_v053/train_data in place of its train_data/
run_cli.bat / .sh        run any cb.py command from the root under KCBENCH_PY
run_webview.bat / .sh    start the browser view the same way
```

`training/` is kept separate from `benchmark/` deliberately: an instrument that
shares code with the thing it measures stops being one.

## Metric reference

Every metric this benchmark reports — what it is, how it is graded, and where
the definition comes from — is in [doc/metrics.md](doc/metrics.md): answer
types and grading rules, reliability checks, calibration and consistency,
significance testing, and the two axes every score is read on.

## Revision history

Major revisions only, most recent first. Every change that moved a score is
recorded with the measurement that justified it; the numbers quoted throughout
this README come from the runs listed in the worked examples.

| Rev | Date | What changed |
|---|---|---|
| v4.6 | 2026-12-04 | The v0.5.4 training data fine-tuned and scored -- worked example-5. Full set and equal-size arms, seed repeats, and the equal-size arm retrained without its 43 refusal twins, which carry a seed-dependent verdict collapse. `split.exclude_task_types` leaves a task type out of the training split; `config_kr_v054_gen_norefusal.json` is the released v0.5.4 split without the twins. New uc8 citation track (`cb.py citation`, 255 items): the answer is graded by its own type and the clause apart (`citation`, `citation_section`, `both`). `cb.py rag` searches the whole generated corpus (26,706 chunks, bge-m3) and names the document as closed book does. Abstention also matches "판단할/판정할 수 없", the phrasing models trained on the twins use. The hosted demo shows the v0.5.4 key. |
| v4.5 | 2026-11-24 | Fourth answer key, v0.5.4 (`config_kr_v054.json`): the 48 keys the expert review marked defective or ambiguous fall into seven shapes, each now an admission rule in the miners, off by default so the v0.5.3 key still rebuilds byte for byte. Verdict tracks take held-out thresholds only and drop questions keyed both ways; `reviews.json` is honoured. The training split gained a `split` section -- nested fields hashed, n-gram near-duplicates of held-out text dropped, a validation set cut by document -- and the holdout can reserve whole regulation families. `sft.py` can train on the benchmark's own prompt layout (`--prompt-format`), stops serialising metadata as context (`--no-json-fallback`) and resumes its schedule. `compare` requires a document-cluster bootstrap interval to exclude zero before it calls a difference significant. |
| v4.4 | 2026-11-23 | Grading after the external review. Numeric items score the first figure written in the keyed unit (the old any-figure reading is kept as `correct_any`), with `hedged` and `qualifier_match` beside it; set entries ignore spacing and a trailing particle; judge replies are read by their first verdict word in either language. Held-out items that repeat a trained item are marked (`contamination: duplicate_of`), and `compare` adds a held-out-only table with the constant-answer score beside each metric. The run files behind the November 2026 manuscript are published with per-item scores under `reproduce/snapshot-2026-11/`. MIT licence. |
| v4.3 | 2026-11-08 | Expert review moved into the tool. The webview grew a review tab that walks a `triage` queue item by item -- question, keyed answer and source excerpt side by side, the surrounding passage one click away, a statute-portal link per item -- and saves each verdict straight into the queue file (previous version kept as `.bak`). `cb.py sheet` renders a queue as a workbook with English headers for a reviewer outside the repository and folds the filled sheet back in; the same workbook downloads from the review tab. Review queues no longer appear in the track listing, the read-only demo shows the review controls disabled instead of hiding them and bundles a 12-item example queue, and the webview endpoints gained a pytest suite (`benchmark/tests/`). |
| v4.2 | 2026-10-27 | Fine-tuning utility of the v0.5.3 data measured — worked example-4. Six data conditions and seed repeats under one LoRA recipe, declared in `training/experiments/exp_v053cmp.json` and run by `training/run_experiment.sh` (finished steps skipped, derived subsets rebuilt bit-exactly). Equal-size arms tie; the full set lifts recall tracks and collapses judgement tracks through its 18.4% refusal-row share; the collapse is seed-stochastic and survives both a 5% cap and single-epoch training. `sft.py` takes the shuffle seed and epoch count as arguments. |
| v4.1 | 2026-10-20 | Third answer key: the corpus regenerated with generator v0.5.3 and built as `ground_truth_v053/` with `config_kr_v053.json`. The generator change is on the training side -- per-document task offset, citable references named in the prompt, STaR verified against the source chunk -- and took STaR acceptance from 38.4% to 91.5%, so the training split grows from 16,866 to 25,227 rows while the question counts stay within a few percent. Chunking changed with it (`chunk_overlap` 200 to 100), so the item sets are new and the v052 scores are not comparable item for item; v052 is kept beside it. Two mining modules were restored after the v3.9 settings move left `enum_patterns` unimported, and `in_train` no longer demands a training row for an item mined from a retrieval-only document. |
| v4.0 | 2026-10-09 | Second dataset: 29 CFR 1926 collected, built and scored with `config_us.json`. Settings files split per dataset with no implicit default; a variant may `extends` a base. Language-dependent mining rules (units, qualifiers, enumeration, clause citation, subject direction, chunk boundary) moved into settings, Korean behaviour as the default. Per-track summary metric configurable via `eval.headline_metrics`, with one list shared by the summary and the paired comparison (`common.score_metrics`); `tools_rehead.py` repairs a finished run's summary without rescoring. `triage` now reads every track the config registers rather than two. |
| v3.9 | 2026-09-28 | Corpus regenerated with generator v0.5.2 (document routing, DPO/STaR/RLVR formats) and everything re-scored — worked example-2. Verdict scoring decomposed into `correct` / `abstained` / `off_vocab`; uc6 shown non-discriminating and repaired as `uc6_verdict_v2` (+0.26 for an 8B, +0.09 for a 70B, both above the constant-answer baseline). Retrieval reports coverage beside recall. Image tracks guarded against text-only models. Judge panel capped at its preferred size. Corpus-specific rules (volatility, uc7 mining, judge pool) moved into `config.json`. |
| v3.8 | 2026-09-26 | Grader registry; nameset match mode derived from the answer key (+0.20 uc1, +0.15 sft on the full sets — the largest measurement correction to date). Volatility classifier (`cb.py volatility`). Sentence grader under a 3-judge panel with same-family judges excluded (a qwen judge passed qwen answers +0.27 more often). uc7 requirement track mined from threshold items. |
| v3.7 | 2026-09-13 | uc6 verdict track: 810 compliance judgements, balanced entail/contradict, structured-answer grading. |
| v3.3–3.6 | 2026-08-20 ~ 25 | Four turns of the data-centric loop scored: SFT v1–v3 and a hard-negative abstention recipe (refuted). Thinking-mode control; nameset format-bias fix; per-track ECE and selfcheck baselines. |
| v3.2 | 2026-08-18 | Code published. Resumable runs, abort on consecutive generation failures, `repeats` 3 → 1 after greedy decoding proved deterministic. |
| v3 / v3.1 | 2026-08-16 | Use-case tracks (uc1–uc5) with baselines; item-set corrections (uc3 unknown labels dropped, uc1/uc5 enlarged). |
| v2 | 2026-08-15 | First complete harness: content-digest holdout, contamination verification, open-book / closed-book split, Wilson intervals and paired significance tests, deliberately contaminated probe set. |

## Evaluation design — held-out and contaminated probe sets

A benchmark carved out of the same corpus a model trained on answers only half
the question. If a fine-tuned model scores well on held-out documents, it
generalized. If it scores badly, you cannot tell whether training failed or
whether the answers were never in the training data to begin with.

So kcbench builds two sets from one corpus:

| Set | Drawn from | Question it answers |
|---|---|---|
| holdout tracks | documents withheld from training | does it generalize to unseen text |
| probe | documents the model trained on | did it acquire what was taught |

The probe is deliberately contaminated — every item carries
`split: "train"` and `contamination: "intentional"`, and probe scores must
never be reported as benchmark results. Its value is diagnostic, and it comes
from reading the two together:

| After training | Reading |
|---|---|
| probe up, holdout up | acquired and generalized |
| probe up, holdout flat | memorized the corpus, did not generalize |
| both flat | training did not take |

How contaminated each side really is is measured per build, not assumed:
`build_probe.py` checks each item's subject and answer against the training
rows and reports the share jointly present. On
[worked example-1](#worked-example-1-korean-construction-corpus-basic)'s build
that came out at 83% for the probe against 25% for the holdout tracks — the
separation the design needs — and a rebuild on another corpus reports its own
figures.

## Workflow

What the commands look like end to end, on the question this was built for:
*we assembled a corpus and fine-tuned on it — did that help?* Times are from a
GB10 workstation scoring an 8B model through Ollama. On one RTX PRO 6000
(96 GB) the same steps take roughly a quarter of that: a 2,202-row LoRA run in
45 minutes, and scoring one checkpoint open and closed book in 1.5-2 hours.

**1. Build the benchmark, once.** This splits the corpus, mines the items, and
writes the training split with the held-out documents removed. Run it before
any training: the split is what makes the later numbers mean anything.

```bash
python cb.py build -i /data/my_corpus --strict
```

`--strict` fails the build if an item turns out to be contaminated rather than
warning and continuing. Do not change `holdout.seed` after this point — a
different seed reserves different documents, and two runs on different items
are not comparable.

What the training split removes besides the held-out documents is set in the
`split` section of the settings file, and every setting defaults to the
original behaviour: `nested_fields` hashes every string a row carries,
`near_duplicate_ngram` and `near_duplicate_threshold` drop rows whose text
largely repeats a held-out chunk (an amendment notice beside the clause it
amends), `valid_fraction` cuts a validation set by document, and
`exclude_task_types` leaves whole task types out.
[config_kr_v054_gen_norefusal.json](benchmark/config_kr_v054_gen_norefusal.json)
uses all four; worked example-5 explains the last one.

**2. Baseline the checkpoint you are about to fine-tune.** Every number below
is meaningless without its "before". This is the step people skip and then
cannot interpret anything.

```bash
python cb.py ppl  -m Qwen/Qwen3-8B --tag base-ppl              # ~4.5 h, local weights
python cb.py eval -m qwen3:8b --tag base-closed --tracks sft --closed-book
python cb.py eval -m qwen3:8b --tag base-open   --tracks sft   # reading, not knowledge
python cb.py eval -m qwen3:8b --tag base-probe  --tracks probe --closed-book
```

The closed/open gap here tells you whether the corpus is worth training on at
all. If the model already answers closed-book, there is nothing to teach it; if
it cannot answer open-book, the items are broken rather than hard.

**3. Train, on `ground_truth/train/` and nothing else.** On a unified-memory machine,
train with nothing else on the box — a concurrent `cb.py ppl` loads a second
full copy of the model and a concurrent `cb.py eval` keeps Ollama resident, and
the three together have been enough to have the kernel kill the training run.
Add `--checkpointing` if memory is tight; [training/README.md](training/README.md)
has the budget.

```bash
python ../training/dapt.py                                     # stage 1
python ../training/sft.py --base ../training/out/qwen3-8b-dapt # stage 2
python ../training/merge.py -a ../training/out/qwen3-8b-sft -o ../training/out/merged
```

**4. Register the fine-tuned model the same way as its base.** This step is
easy to get wrong and it invalidates everything after it. A merged checkpoint
served without its chat template and stop tokens is prompted differently from
the base model it is being compared against, and the difference shows up as a
model failure that is not one.

```bash
ollama show qwen3:8b --modelfile > Modelfile.ft     # take the base's template
# edit FROM to point at the new gguf, keep TEMPLATE and every PARAMETER stop
ollama create my-ft:v1 -f Modelfile.ft
```

Check it before scoring: `ollama show my-ft:v1 --modelfile` must show a real
`TEMPLATE` and the `PARAMETER stop` lines, not `TEMPLATE {{ .Prompt }}`.

Llama-3.1 is the exception. Ollama renders a Llama GGUF with the chat template
embedded in the file, not the Modelfile `TEMPLATE`, and that template already
writes the "Cutting Knowledge Date" system block; a `SYSTEM` line in the
Modelfile adds it a second time and the model is prompted differently from
training. Use [training/Modelfile.llama31-sft](training/Modelfile.llama31-sft)
with only `FROM` changed, which reproduces the Hugging Face prompt token for
token. Qwen3 checkpoints use
[training/Modelfile.qwen3-sft4](training/Modelfile.qwen3-sft4).

To train, register and score several arms in one go, declare them in an
experiment file and run `training/run_experiment.sh`;
[training/README.md](training/README.md#running-an-experiment-file) covers the
file, and running arms side by side when there is more than one GPU.

**5. Score the fine-tuned checkpoint on the same items.** Same tracks, same
flags, same config as step 2.

```bash
python cb.py ppl  -m ../training/out/merged --tag ft-ppl
./run_resumable.sh my-ft:v1 ft-probe:probe ft-closed:sft
python cb.py eval -m my-ft:v1 --tag ft-open --tracks sft
```

`run_resumable.sh` journals each item and retries, which is what you want for a
multi-hour run. A bare `cb.py eval` is fine for anything under an hour.

**6. Compare. This is the answer.**

```bash
python cb.py compare --base base-ppl    --after ft-ppl    --markdown ppl.md
python cb.py compare --base base-closed --after ft-closed --markdown sft.md
python cb.py compare --base base-probe  --after ft-probe  --markdown probe.md
```

Read the three together, and read the probe against the held-out `sft` track:

| probe | sft (held out) | Reading |
|---|---|---|
| up | up | it learned the domain and generalised |
| up | flat | it memorised the corpus and did not generalise |
| flat | flat | training did not take — check perplexity moved at all |
| down | down | something broke. Suspect the harness before the model |

**7. Optional, once the above is understood.** Two questions the score cannot
answer:

```bash
python cb.py ece       -m my-ft:v1 --tag ft-ece --tracks sft --closed-book
python cb.py selfcheck -m my-ft:v1 --tag ft-sc  --tracks sft --closed-book
```

`ece` asks whether its confidence is worth anything — the dangerous failure is
being wrong and sure. `selfcheck` asks the same question without an answer key,
by sampling the model and seeing whether it tells the same story twice, so it
also works on the free-form answers no track can grade.

## Data-centric development loop

A benchmark like this is one half of a cycle; the other half is what you do
about the numbers. The intended loop is the standard data-centric one:

```
measure -> diagnose which capability is missing -> fix the TRAINING DATA
        -> retrain -> measure again, same frozen items
```

The instrument never changes inside the loop. What changes is the training set,
because that is where the diagnosis almost always points: in the worked example
below, closed-book recall stayed flat not because the model lacked capacity but
because 95% of the instruction pairs carried the source clause in the prompt —
the training taught extraction and the benchmark asked for recall. That is a
dataset design gap, and no amount of hyperparameter tuning fixes a task that
was never trained.

Editing training data in response to benchmark findings is legitimate practice
— FLAN and T0 mix zero-context and reading-comprehension formats deliberately,
and the knowledge-injection literature prescribes paraphrase diversity for
facts — but only on one side of a line:

| Legitimate | Goodharting |
|---|---|
| add the missing *format* or *capability* to the training data | plant the held-out answers in the training data |
| iterate against `probe` (intentionally contaminated, diagnostic) | iterate against the held-out tracks until they look good |
| re-measure on the same frozen items | change the items when the score disappoints |

kcbench enforces the line mechanically: the training split excludes held-out
text by content digest, `cb.py verify` re-proves it after any data change, and
the probe/holdout pair exists so that iteration pressure lands on the
deliberately contaminated set rather than the one that decides the result.

`training/augment_sft.py` is the tool this loop drives: it rewrites the
training pairs toward whatever the last measurement showed missing —
closed-book variants, full-enumeration pairs, LLM-generated paraphrases,
refusal targets. Every ratio and cap is a flag, because the right mixture is an
empirical question the next measurement answers; the flag table is in
[training/README.md](training/README.md), and the three measured turns it
produced are reported in [doc/worked-example.md](doc/worked-example.md#per-recipe-results).

A turn returns one of three things — a fix validated, a fix refuted, a tradeoff
surfaced — and all three are worth having. The worked example ran four turns,
augmenting the training pairs a different way each time, and got all three.

### Scope and known weaknesses

Good at: before/after deltas on frozen items; telling acquisition from
generalisation (probe vs holdout); catching harness faults (three were found by
its own runs: a serving-template mismatch, a reasoning-parse mismatch, and a
grader format bias); calibration and abstention, which scores alone miss.

Not good at: absolute rankings against public leaderboards (items are
rule-mined, not expert-written); judging free-form prose (extractive answer
types only — `selfcheck` is the reference-free aid there, and its own
validation showed consistency is no hallucination signal on a model that
hallucinates stably); vision beyond a smoke test (`vlm` is 10 items).

## Track reference — item counts and answer types

A track is one self-contained set of items with its own answer type and its own
score — the sense the word carries in TREC. Each answers a different question, so
they are read separately, never averaged into a single figure. Tracks are named
for what they test:

Counts are the current `ground_truth_v052` build's; a rebuild carries its own
(worked example-1's, for instance, mined 395 `sft` items from the earlier
corpus where this one mines 394).

| Track | Items | Answer type | What it measures |
|---|---:|---|---|
| `dapt` | held-out chunks | perplexity | fit to held-out text — did pre-training take |
| `sft` | 394 | numeric 320, nameset 74 | held-out QA — does it generalise to unseen regulation |
| `vlm` | 10 | nameset 6, mapping 4 | vision: element types from renders, model-to-photo mapping |
| `probe` | 400 | numeric 320, nameset 80 | training-side QA — did it acquire what it was taught. Diagnostic only |
| `uc1_safety` | 157 | numeric 85, nameset 72 | safety regulation lookup |
| `uc2_rebar_spec` | 150 | numeric 150 | specification limits and tolerances |
| `uc3_bim_site` | 39 | label 39 | render and site photo judged together |
| `uc4_faithfulness` | 160 | faithfulness 160 | abstention when the passage does not support an answer |
| `uc5_incident` | 118 | nameset 118 | causes and controls from incident reports |
| `uc6_verdict` | 810 | verdict 810 | compliance judgement against a stated threshold |
| `uc6_verdict_v2` | 810 | verdict 810 | the same judgement, rebuilt after uc6 scored non-discriminating |
| `uc7_requirement` | 128 | sentence 128 | state the requirement a clause imposes, graded by a judge panel |
| `uc7_requirement_v2` | 116 | sentence 116 | the same task, remined after the key set measured as the score's ceiling |
| `uc8_citation` | 255 (v0.5.4 key) | cited 255 | the answer, and the clause that states it, named apart |

Track counts must not be added up. Several tracks reuse one another's items
by design -- uc4 wraps track2 and uc1 questions in a supporting or swapped
clause, uc8 asks track2, uc1, uc2 and probe questions again with a citation,
uc7 v2 is remined from uc7 -- and the miners themselves overlap: uc1 shares 58
question-answer pairs with track2, and uc2 shares 70 with the probe. In the
v0.5.4 key the eleven text tracks hold 2,492 items but 1,598 distinct
question-answer pairs, and the four plain QA tracks (track2, probe, uc1, uc2)
880 items but 674. Quote the distinct count when the size of the benchmark is
the point, and read each track's score on its own.

`--tracks uc` runs every use-case track. Use-case tracks are registered in
the settings file, so adding one takes a config entry rather than a code change.

`dapt`, `sft` and `vlm` were originally numbered 1, 2 and 3, for the training
stage each diagnoses. The numbers are still accepted — `--tracks 2` is `--tracks
sft` — and run files still key on them, so scores from older runs stay
comparable. Nothing else needs them.

Seven answer types are graded: `numeric`, `nameset`, `label`, `faithfulness`,
`verdict`, `sentence` and `cited`, which grades the answer by its source item's
type and the cited clause number apart. The first five and `cited` are extractive; `sentence` scores a
prose answer on semantic similarity, whether anything required was omitted, and
whether anything unsupported was added, the last two voted by a panel of judge
models drawn from families other than the one under test.

Every type has precedent in a published benchmark — the mapping is in
[benchmark/README.md](benchmark/README.md#precedent-for-each-grading-type).
What each type scores, and what the rest of the numbers in a run file mean, is
set out in [doc/metrics.md](doc/metrics.md).

## Reading the worked examples

The campaigns below all ran on synthetic training data and synthetic answer keys,
and that provenance is their main limit: every key was mined by rules or a
model, and the largest score movements measured so far came from repairing
keys and graders — +0.15 to +0.26 on the affected tracks without touching a
weight — so the scores are a lower bound set by instrument quality as much as
by the model. What training measurably delivers is the
form and the language of the output: fine-tuning moved grounded use of a
supplied clause from 0.875 to between 0.938 and 0.988 across four checkpoints,
while declining an unsupporting clause fell from 0.950 to 0.688 — answers arrive formatted for the
pipeline that consumes them — and DAPT adapted the model to the domain's
terminology, cutting perplexity 40 % across all thirteen document categories.
The figures that amendments rewrite are served by retrieval rather than by
weights. Searching the held-out chunks, retrieval recovered a fifth to a
third of the closed-book gap where the corpus held the answer; searching the
whole generated corpus, it recovers about half on most tracks. Three
lessons from the campaigns generalise beyond one corpus. A defective track
reads exactly like a model failure until a contrast separates them: uc6 sat
below its constant-answer baseline for an 8B and a 70B model alike, and only
the open-against-closed comparison, then a key repair, showed the instrument
was measuring abstention rather than judgement. A prose answer cannot be
graded by similarity alone — embedding similarity reported 0.65 where the
share of answers actually stating the requirement was 0.02 — which is what
the judge panel is for. And an aggregate follows its composition: the headline
number is mostly a statement about whichever category and answer type
dominate the item set, so the per-type and per-category rows are the readable
result. The working hypothesis for the next phase — human-reinforced keys and
training data, fine-tuning and retrieval combined — is that the composite
moves well above these figures, and the instrument is now measured well
enough to tell whether it does.

## Worked example-1: Korean construction corpus (basic)

Qwen3-8B adapted to ~1 GB of Korean construction regulation in two stages —
domain-adaptive pretraining (DAPT) on 26,767 chunks, then supervised
fine-tuning (SFT) on 15,666 instruction pairs — and scored on every track. The
headlines are below; the full write-up, with all charts, per-recipe results and
score tables, is in [doc/worked-example.md](doc/worked-example.md).

**What it was for.** The metrics were not chosen as the right way to judge DAPT
or SFT. They were run to find out *which metrics register a difference at all*
when the training data changes — an experiment on the instrument as much as on
the model.

### Each stage moved the metric it should

| Stage | Objective | Metric | Result |
|---|---|---|---|
| **DAPT** | next-token prediction over raw clauses | `dapt` perplexity | **7.589 → 4.553, −40%**, all 13 categories |
| **SFT** | instruction following on mined pairs | grounded use of a supplied clause | **0.875 → 0.938–0.988** (v1–v4; 0.988 at v3 only) |
| **SFT** | — | `uc5` enumeration F1, open book | **0.468 → 0.565**, +0.10 [+0.03, +0.17] |
| **SFT** | — | expected calibration error (ECE) | **0.641 → 0.281** |
| **SFT** | — | blank replies on the probe | **28% after DAPT → 0%**, the base's rate |
| SFT | — | closed-book factual recall | +0.009, not distinguishable from noise |

These numbers come from the first campaign (key v0.5.1, checkpoints v1–v4,
September 2026). The key, the serving setup and the graders have changed since,
so compare them with one another, not with the v0.5.3 results in
`benchmark/CHANGELOG.md` (v4.1 and later) and `reproduce/snapshot-2026-11/`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/dapt-perplexity-dark.png">
  <img alt="Perplexity by document category, base versus after DAPT. Every one of the thirteen categories fell, the overall figure from 7.589 to 4.553." src="doc/dapt-perplexity-light.png">
</picture>

DAPT lowered perplexity in every category, furthest on the text least like
ordinary prose — specifications (KCS) 10.24 → 6.02 — which is the signature of
a model acquiring clause structure and domain terminology. SFT then improved
instruction following, calibration and grounded use of context supplied at
inference.

The single metric that did not move was closed-book factual recall. The rest of
this section is about why, because the reason is a property of the training
data rather than of fine-tuning.

### Why closed-book recall stayed flat

The SFT pairs were mined from Korean ministerial notices and technical
standards, and that corpus is dominated by clauses under active amendment.
Classifying the scored items by exposure to revision (`cb.py volatility`):

| Class | Items | Share |
|---|---:|---:|
| **volatile** — the answer changes when the instrument is reissued | 1,321 | 60.3% |
| **stable** — definitions, principles, calculation methods | 50 | 2.3% |
| unknown — no revision marker on the source document | 819 | 37.4% |

**60.3% of the closed-book measurement is taken on figures a future amendment
will invalidate.** Committing those to model weights is a design error whether
or not the optimisation succeeds: the resulting parameters are correct until
the next notice and silently wrong after it, and the model has no way to signal
which state it is in. The flat recall is therefore not evidence that SFT cannot
add knowledge — it is evidence that this particular content class was the wrong
thing to train, and the benchmark was measuring the wrong thing by scoring it
closed book.

An audit of the pairs against the items they are scored on found the same thing
from a second direction:

| Fault | Measured | Consequence |
|---|---|---|
| **Format mismatch** | 82% of training answers are prose; 81% of scored items ask for a bare figure | the model was never shown the task it is graded on. **More data does not fix this** |
| **Distribution mismatch** | equipment and services is 3.2% of training against 17.0% of the evaluation | the categories weighted most at scoring time are the thinnest in training |
| **Scale** | 13.0M tokens, one pass, LoRA rank 64 | roughly three orders of magnitude below the budgets at which DAPT is reported to add knowledge |

Across a 3,000-pair sample **no training instruction asks for a bare number at
all**, so a model holding the fact can still score zero for expressing it the
way it was taught to. Duplication, verbatim copying and question-type collapse
were all checked and found healthy, so they are not candidate explanations.

### Retrieval is the right mechanism for the volatile class

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/rag-dark.png">
  <img alt="Numeric accuracy for the untrained base model under six retrieval conditions: closed book 0.147, RAG with an English-centred embedder 0.144, RAG bge-m3 top-3 0.397, bge-m3 top-10 0.481, arctic-embed2 top-10 0.478, open book 0.944." src="doc/rag-light.png">
</picture>

| Condition | recall@k | numeric accuracy |
|---|---:|---:|
| closed book, no retrieval | — | 0.147 |
| RAG, English-centred embedder, top-10 | 0.041 | 0.144 |
| RAG, `bge-m3` (multilingual), top-10 | 0.400 | **0.481** |
| open book (oracle retrieval) | 1.000 | 0.944 |

On the same items, changing the embedder moved accuracy 0.334 where four SFT
recipes moved it 0.009. That comparison is fair only for this content class,
and the reason it is so lopsided is the same reason the SFT result was flat:
for text that is written down and periodically revised, retrieval keeps the
answer current at the cost of a re-index, while training bakes in a value that
goes stale. It says nothing about tasks where the target is a behaviour rather
than a fact.

An embedder that cannot search the corpus language buys nothing and fails
silently — it returns passages, the model answers, and only the score reveals
the passages were unrelated. Verify recall@k against a held-out set before
trusting anything downstream.

### Stage selection by target metric

| If the metric that matters is… | Stage | Evidence here |
|---|---|---|
| perplexity on domain text | **DAPT** | −40%, the largest single move in the campaign |
| closed-book recall of volatile figures | **RAG** | +0.334 against +0.009 over four SFT recipes |
| grounded use of supplied context | **SFT** | 0.875 → 0.938–0.988 across checkpoints |
| output format, instruction following | **SFT** | blank replies 28% after DAPT → 0% |
| confidence calibration | **SFT** | ECE 0.641 → 0.281 |
| abstention when unsupported | **none — preserve it** | the untrained base scored highest of five checkpoints |

The last row cost the most to learn: abstention degraded monotonically the more
directly it was trained.

> **Size your own run against this before generalising from it.** The negative
> result is specific to a 13.0M-token corpus, a rank-64 adapter, and an
> evaluation set that is 60.3% amendment-exposed. What transfers is the method
> — classify your items by revision exposure before deciding what to train, and
> score the volatile class on retrieval rather than on memory.

Full detail — scoring protocol, the four-recipe ablation, per-recipe results,
complete score tables, and the dataset's known limits — is in
[doc/worked-example.md](doc/worked-example.md). The retrieval sweep and the
item-validity audit are in
[doc/retrieval-and-validity.md](doc/retrieval-and-validity.md).

## Worked example-2: Korean construction corpus (advanced)

The same corpus and the same held-out item set, regenerated with
[gen_aec_syn_data](https://github.com/mac999/gen_aec_syn_data) v0.5.2. That
release routes each source document to training, to a retrieval corpus, or to
both, and emits preference (DPO), self-taught (STaR) and verifier-reward (RLVR)
formats. Generation took 12 h 15 min over 1,957 documents. Full detail, charts
and tables are in [doc/worked-example-2.md](doc/worked-example-2.md).

**What it was for.** Routing changes what a model is trained on. The question
was whether the benchmark can see that change, and what it says about the
benchmark when it cannot.

### Against worked example-1: what moved, and why

The items are the same, so every score movement between the two examples is a
**measurement correction, not a model or data improvement**. Same model
(qwen3:8b), same decoding, same open-book condition:

| Track / type | example-1 | example-2 | Change | Cause |
|---|---:|---:|---:|---|
| uc1 safety, nameset | 0.4726 | 0.6764 | **+0.2038** | match mode derived from the key |
| sft, nameset | 0.5869 | 0.7330 | **+0.1461** | match mode derived from the key |
| uc5 incident, nameset | 0.4683 | 0.4572 | −0.0111 | already fuzzy; control |
| uc2 threshold, numeric | 0.9667 | 0.9667 | 0.0000 | control |
| uc1 safety, numeric | 0.9412 | 0.9294 | −0.0118 | control |
| sft, numeric | 0.9437 | 0.9500 | +0.0063 | control |
| uc4 faithfulness | 0.9125 | 0.9062 | −0.0063 | control |
| track1 perplexity | 7.5887 | 7.5677 | −0.021 | control |

The two nameset gains are the v3.8 match-mode correction measured on the full
sets — uc1 and track2 keyed prose answers but were graded with exact match.
Everything that correction does not touch moves by less than 0.012, which is
what says the +0.15/+0.20 is grading and not drift. Example-1's headline
findings survive re-measurement unchanged: open book still clears 0.90 on the
keyed tracks, closed book still collapses, and perplexity is where it was.

### New in example-2: what is measured that example-1 could not

| Measurement | What it adds |
|---|---|
| Sentence answers (uc7) | five axes — semantic, figure, covered, supported, grounded — under a 3-judge panel with agreement recorded; example-1 had no way to grade a prose requirement |
| Verdict decomposition (uc6) | `abstained` and `off_vocab` split a decline from a misjudgement; `evidence_hit` carries its own denominator instead of averaging unmeasurable items as zero |
| Routing axis | every item carries the route (train / both / retrieve) of its source document, joined from the generator by chunk digest |
| Volatility axis | the rule classification is stamped on the item files and reported per level |
| Retrieval coverage | `gold_in_corpus` and `recall_given_present` beside `recall_at_k`, so a retriever miss is not confused with a corpus that never held the answer |
| Classification baseline | verdict tracks are reported against the majority-class constant, not against zero |
| Judge provenance | the run file records the panel, the excluded family and whether the run is provisional |

The repaired verdict track (`uc6_verdict_v2`) is also new — the original scored
below its constant-answer baseline for both an 8B and a 70B model, and the
repair moves both above it without leaking the key.

### Routing rewrote the training split and left the questions alone

Every item in uc1, uc2, uc4, uc5, uc6 and uc7 carries the same id in both
builds, because the holdout was reused. So v0.5.2 changes the training side
only, and a score comparison across the two would measure nothing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/split-composition-dark.png">
  <img alt="Training split rows by track, v0.4 against v0.5.2. DAPT falls from 26,767 to 8,928 and SFT from 15,666 to 5,386; STaR, DPO and RLVR are new at 2,103, 2,490 and 5,386." src="doc/split-composition-light.png">
</picture>

Documents the generator judged amendment-exposed no longer produce training
rows; they go to a retrieval corpus of 22,347 chunks that did not exist before.
File counts match the routing exactly, and `cb.py verify` passes 5,724 items on
all four contamination checks.

### One track was not measuring what it claimed

Re-scored with corrected graders, withholding the clause costs every track
between 0.45 and 0.87 — except one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/open-vs-closed-v052-dark.png">
  <img alt="Open-book against closed-book score by track. Every track falls sharply when the clause is withheld except uc6 verdict, which moves 0.019 and stays below the 0.500 a constant answer scores." src="doc/open-vs-closed-v052-light.png">
</picture>

uc6 moves 0.0185 (McNemar p = 0.452) and both conditions sit below the 0.500 a
constant answer scores on its balanced two-label key. uc6 is 810 of 2,317
scored text items, and only the open-against-closed contrast exposes this.

Three defects in how the item was written, each measured: the question named no
subject, so 58% of items sat in a passage holding two or more figures in the
item's unit; the reply schema offered two verdicts the key never uses, and the
model took one on 33% of items; and evidence was keyed on the document title,
which the model is never shown, leaving that column measurable on 12 of 810.

None of that is in what the item asks, so it is repairable. `uc6_verdict_v2`
rebuilds the same thresholds with the subject named, the schema restricted to
the keyed verdicts, and evidence asked for only where a clause id exists.

| Items | qwen3:8b | llama3.3:70b |
|---|---:|---:|
| Original | 0.3960 | 0.5320 |
| Repaired | **0.6600** | **0.6200** |
| Change | **+0.264** (p < 0.0001) | **+0.088** (p = 0.016) |

The original track was defective rather than difficult — a 70B model scored
0.5320 on it, the constant answer plus noise — and what it measured was not
competence. On the original items the two models differ significantly
(p = 0.0017); on the repaired items they do not (p = 0.337). The gap was
abstention, not reasoning. Naming the subject does not leak the answer: the
limit appears in 6 of 810 subjects and the qualifier in none.

### A sentence key needs a judge panel, not similarity

| | semantic | covered | supported | grounded | judge agreement |
|---|---:|---:|---:|---:|---:|
| Open book | 0.832 | 0.797 | 0.781 | 0.711 | 0.918 |
| Closed book | 0.654 | 0.070 | 0.055 | 0.023 | 0.974 |

Closed book, embedding similarity reports 0.654 where the proportion of answers
that actually state the requirement is 0.023 — a factor of 28. The model writes
sentences about the right subject that do not state the requirement, which is
the failure a keyword or embedding score cannot see.

### Retrieval measures the corpus, not the retriever

`cb.py rag` averages 0.1915 over the five text tracks it covers — barely above
closed book. Read as a retrieval result that is wrong. The baseline searches the
held-out chunks, and items are mined from both sides of the contamination line,
so **for half of them the chunk the answer came from is not in the corpus at
all**. Conditioned on it being present, the retriever finds it 29–45% of the
time at k=10; the raw recall column hides that behind a ceiling.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/rag-coverage-dark.png">
  <img alt="Closed book, retrieved and open book score for five tracks ordered by how much of their gold evidence is in the searched corpus. Retrieval recovers a third of the open-book gap at full coverage and nothing at five percent coverage." src="doc/rag-coverage-light.png">
</picture>

Where the answer is in the corpus, retrieval recovers a fifth to a third of the
distance between closed and open book. Where it is not, it adds nothing and
slightly hurts. The run now reports `gold_in_corpus` and `recall_given_present`
beside `recall_at_k` so the two failures are not read as one.

Those figures search the held-out chunks only. Searching the whole generated
corpus instead (26,706 chunks, bge-m3) puts every gold chunk in reach, and
retrieval then closes about half of the gap on track2, uc1 and uc5 and a fifth
on uc2 -- [worked example-5](doc/worked-example-5.md#retrieval-over-the-whole-generated-corpus).

### Report the axes separately, and inside an answer type

The generator routes a document by its title and metadata; `cb.py volatility`
classifies an item by its answer. Joined on chunk digest they agree on 89.4% of
items with Cohen's kappa **0.016** — the agreement is base rate, and neither
validates the other. Both axes are also confounded with answer type: read
marginally, `train` leads `retrieve` 0.740 to 0.688, but within answer type
`retrieve` is higher in three of five, because `train` holds more of the easiest
type and `retrieve` more of the hardest.

## Worked example-3: English instantiation (29 CFR 1926)

A second dataset built with the same code and one settings file,
[benchmark/config_us.json](benchmark/config_us.json): OSHA's construction
standards, 236 sections collected from the eCFR API by
[scripts/collect_ecfr.py](scripts/collect_ecfr.py). The BIM assets are reused
from the Korean corpus, so the image track is off here. The full write-up — results,
the defects this run exposed and the comparison against the Korean campaigns —
is in [doc/worked-example-3.md](doc/worked-example-3.md).

```
python scripts/collect_ecfr.py                       # 236 sections -> train_data_us/
python benchmark/cb.py build -c benchmark/config_us.json
python benchmark/cb.py eval  -c benchmark/config_us.json -m qwen3:8b -t us-open
python benchmark/cb.py eval  -c benchmark/config_us.json -m qwen3:8b -t us-closed --closed-book
```

| | |
|---|---|
| Sections | 236 |
| Chunks | 12,540 |
| Held-out documents | 101 |
| Routing train / both / retrieve | 135 / 19 / 82 |
| Generated rows | DAPT 1,438 · SFT 3,175 · STaR 3,175 (1,736 rejected) · DPO 1,020 · RLVR 3,175 · RAG 3,622 |
| Benchmark items | 916 over eight tracks, plus a 340-item repaired uc6 variant |
| Generation time | 1 h 51 min on one GB10 |

uc3 is disabled: no IFC was collected for this corpus.

### What the English settings file sets

`config_kr.json` carries none of these and keeps the built-in Korean defaults.
Each is a corpus or language property rather than a code path, so porting the
pipeline is a settings exercise.

| Setting | What it names |
|---|---|
| `input_extensions` | which file types the collector and chunker read |
| `informative_script` | the script a chunk must contain to count as text |
| `mining.units`, `mining.qualifiers`, `mining.verdict_qualifiers` | the unit and threshold-qualifier vocabulary a figure is mined with |
| `mining.qualifier_leads` | whether a qualifier may precede its figure |
| `mining.item_lang` | the language item text is rendered in |
| `enumeration.*` | list markers, lead-ins and clause headings |
| `enumeration.require_start_at_one` | whether a list must begin at 1 to be mined |
| `clause_format.*` | how a clause is cited, and where to read its number when the body does not cite itself |
| `abstain_token` | the word an item accepts for "not stated" |
| `subject.direction` | where the subject sits relative to the figure |
| `chunk_boundary` | the boundary chunk overlap realigns to |
| `subject_quality.*` | what counts as a well-formed mined subject |
| `eval.headline_metrics` | which per-item metric stands for a track's score |
| `review_sheet.*`, `triage.*` | how the human-review sample is drawn and exported |

### Known defects in this build

- `cb.py verify` fails `in_train`, 34 of 57. Twenty-three use-case items were
  mined from documents the router sent to `retrieve`, which emit no training
  data, but the split has two values -- `holdout` and `train` -- so they are
  labelled `train`. Whole-track and headline scores pool every item and are
  unaffected; the `by_split` rows move by about 0.004. The fix is a third split
  value and a rebuild.
- Most items carry no clause citation: 14 of 93 in track2, none in uc1 or the
  probe, and the 14 are formatted wrongly. CFR states a section number in its
  heading and refers to neighbours in the body, so mining the body alone finds
  little. `clause_format.from_document` and a corrected
  `enumeration.clause` are in the settings file but applying them needs a
  rebuild. `provenance.jsonl` carries document, chunk digest and character
  offsets, so traceability itself is unaffected.
- 28 % of mined subjects are fragments rather than complete noun phrases.
  [benchmark/tools_subject_split.py](benchmark/tools_subject_split.py) splits a
  run by subject quality.
- uc2 has 21 items and uc5 has 26. Wilson intervals there are wide.
- Every answer key was mined by rule or model; none has been reviewed by a
  domain expert.

## Worked example-4: does a larger verified training set train a better model?

Generator v0.5.3 grew the verified training split from 2,202 rows to 12,725.
This example fine-tunes Qwen3-8B on six data conditions under one LoRA recipe
and scores every arm open and closed book on the v053 key: the v0.5.2 rows,
the v0.5.3 rows subsampled to the same count, the full v0.5.3 set, and three
remedy or control arms, with seed repeats of the small arms. The full account
— per-arm tables, the paired tests, and the diagnosis — is in
[doc/worked-example-4.md](doc/worked-example-4.md); the experiment is declared
arm by arm in
[training/experiments/exp_v053cmp.json](training/experiments/exp_v053cmp.json)
and reruns with `training/run_experiment.sh`.

Open book, headline per track (first seed):

| Track | base | v052 | n2202 | v053 | v053cap | v053e1 |
|---|---:|---:|---:|---:|---:|---:|
| probe | 0.733 | 0.790 | 0.793 | 0.808 | 0.779 | 0.810 |
| track2 sft | 0.795 | 0.820 | 0.808 | 0.830 | 0.795 | 0.823 |
| uc4 faithfulness | 0.931 | 0.956 | 0.944 | 0.725 | 0.675 | 0.825 |
| uc6 verdict v2 | 0.631 | 0.779 | 0.754 | 0.244 | 0.297 | 0.364 |

What it found, briefly. At equal size the new rows are no better than the old
ones — the tripled STaR acceptance certifies consistency with the source, not
training value. The full set helps recall-style tracks and collapses the
judgement tracks: 18.4% of its rows are the generator's refusal task type
(0.7% in v052), and the trained model abstains on 60% of uc6_v2 items with
the source clause in context. Capping that share at 5% does not repair it;
one epoch instead of two attenuates it without repairing it; and the seed
repeats show the collapse is stochastic — the same 2,202-row subsample lands
at 8%, 18% or 84% abstention depending on nothing but the shuffle seed, while
the v052 arms stay at 2–6% under every seed. The composition of a training
set, not the per-row quality, is what this phase measured.
Generator v0.5.4 rebuilt the refusal rows in response;
[worked example-5](#worked-example-5-does-the-v054-training-data-repair-the-collapse)
measures what that changed.

## Worked example-5: does the v0.5.4 training data repair the collapse?

Generator v0.5.4 rebuilt the refusal rows as verified twins of grounded
answers and capped their share at 8% (1.9% of the verified rows after the
split), and the answer key was repaired after the expert review as v0.5.4.
This example scores worked example-4's arms on the repaired key, trains
Qwen3-8B on the full v0.5.4 set and on a 2,202-row subsample under three
seeds, and retrains the subsample without its refusal rows. The full account
is in [doc/worked-example-5.md](doc/worked-example-5.md); the arms are
declared in `training/experiments/exp_v054.json`, `exp_v054data.json` and
`exp_v054data_norefusal.json`.

Open book, headline per track on the v0.5.4 key (first seed), and the share
of uc6 items the model declined to judge:

| Track | base | v052 | v053-full | v054-n2202 | v054-n2202, no refusal | v054-full |
|---|---:|---:|---:|---:|---:|---:|
| probe | 0.794 | 0.837 | 0.864 | 0.865 | 0.875 | 0.828 |
| track2 sft | 0.863 | 0.898 | 0.898 | 0.887 | 0.899 | 0.885 |
| uc4 faithfulness | 0.919 | 0.940 | 0.709 | 0.960 | 0.907 | 0.828 |
| uc6 verdict v1 | 0.476 | 0.622 | 0.107 | 0.612 | 0.663 | 0.293 |
| uc6 verdict v2 | 0.733 | 0.820 | 0.260 | 0.738 | 0.750 | 0.448 |
| uc6 declined (v1 / v2) | 22% / 6% | 4% / 2% | 95% / 50% | 14% / 12% | 8% / 5% | 41% / 8% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/uc6-abstention-v054-dark.png">
  <img alt="Share of uc6 items declined, one dot per training seed. The v0.5.4 equal-size arm spreads from 9% to 69% across three seeds; without its 43 refusal rows both seeds stay under 10%." src="doc/uc6-abstention-v054-light.png">
</picture>

What it found, briefly. The collapse of worked example-4 is not an artefact of
the old key: the full v0.5.3 arm still declines 95% of uc6 v1 items on the
repaired one. The full v0.5.4 set collapses less (uc6 v2 0.260 to 0.448,
significant by document) and still sits below the untrained base. At equal
size the three seeds decline 14%, 69% and 9% of uc6 v1 items, so the
instability of worked example-4 survives the rebuilt rows. It is carried by
the 43 refusal twins in the subsample. The seed-7 model copies their wording
onto verdict items whose clause it quotes, and without them the decline
rate stays at 4-8% under both seeds tried. The price is uc4: on items whose
passage lacks the answer, correct declines fall from 95-97% to 81-88%. The
released v0.5.4 split leaves the twins out (`config_kr_v054_gen_norefusal.json`),
and repairing them is left to the next data release.
On uc8 the v0.5.4 arms keep base's rate of citing the right clause
(0.81-0.84 against 0.78) while answering more items right; the full v0.5.3
arm lost citations significantly (0.70).

## Retrieval ablation and item validity

How much of a score the retriever decides rather than the model, and how much
of the item set is measurable without an expert reviewer:
[doc/retrieval-and-validity.md](doc/retrieval-and-validity.md). The headline —
a better embedder bought 0.334 accuracy where four training recipes bought
0.009 — is in the worked example above.

## System design implications

Three findings from the campaign above constrain how the agent that motivated it
should be built. DAPT and SFT moved the metrics they target — domain perplexity,
instruction following, calibration, grounded use of supplied context — while
closed-book recall of amendment-exposed figures stayed flat, so the content
class matters more than the training recipe. On that class retrieval quality is
worth more than any recipe tried: a good embedder bought roughly 0.33 accuracy
where four data recipes bought none. And every attempt to train refusal made
refusal worse, at every dose.

[solution.md](solution.md) works those through into design decisions: why the
generating and the verifying roles are better separated than trained into one
set of weights, and four ways to implement that split in ascending order of cost
— starting with detaching the adapter, since the un-adapted base model is
already the best abstainer measured here. It covers what the abstention collapse
is best explained by and the one grader check that should precede believing it,
why the retrieval budget comes first and what recall target is worth chasing,
the latency arithmetic for the machine these runs were made on (an NVIDIA DGX
Spark, GB10 Grace Blackwell), and a list of what to validate before committing
to any of it.

Those are that project's conclusions rather than the benchmark's — the
benchmark only supplies the numbers, and the document opens by saying what they
are conditioned on: a 13.0M-token corpus of synthetic pairs mined largely from
regulation under active amendment, a rank-64 adapter, 128 GB of GPU memory, and
one base model. Change any of those and the answers
may change. The reasoning transfers further than the figures do.

## Adapting it to another domain

Everything tunable lives in a settings file, and every value there is overridden
by the matching command-line flag. Two ship —
[benchmark/config_kr.json](benchmark/config_kr.json) for the Korean corpus and
[benchmark/config_us.json](benchmark/config_us.json) for the English one — and
with more than one present the tools refuse to guess: pass `-c`. A variant that
needs to hold one setting fixed can name a base with `extends` and carry only
what it changes. The parts worth knowing:

- `corpus_dir`, `generated_dir`, `out_dir` — where documents are read and
  artefacts are written. The `images` paths carried by `vlm` and `uc3` items are
  relative to **`generated_dir`**, not `corpus_dir`: the renders and site photos
  are produced alongside the chunked text, so a run whose `generated_dir` does
  not hold them scores those tracks as unanswerable rather than failing loudly.
  `ground_truth/uc3_cross_image.jsonl` ships with the repository; the images it
  names do not, for the same licensing reason the `dapt` chunks are withheld.
- `holdout` — what fraction of chunks to withhold, per-document caps, and the
  seed. The seed is what makes a split reproducible.
- `track2_sft`, `probe` — how many items to mine, per-document caps, and the
  filters that decide whether a mined fact is answerable: numeric uniqueness,
  subject length bounds, minimum set size for nameset items.
- `usecases` — a registry. Adding a use-case track is a config entry plus a
  track file; `cb.py eval --tracks uc` picks up whatever is enabled without a
  code change.
- `eval` — endpoint, context and prediction lengths, temperature, repeats,
  numeric tolerance, and the two dead-server guards.

What is domain-specific and would need editing: the prompt strings for the
vision tracks in `kcbench/build_tracks.py` and `build_usecases.py`, which name IFC
classes and construction site photos, and the IFC reader itself.

The text tracks assume more about **language** than about subject matter: unit
and qualifier vocabulary, enumeration patterns, clause citation, sentence word
order and what counts as informative text are all settings whose defaults are
Korean. The English instantiation,
[worked example-3](#worked-example-3-english-instantiation-29-cfr-1926),
lists the ones a second language needed.

Prompts default to Korean because the reference corpus is Korean regulation and
translating the terms changes the question. Every item carries an English
prompt as well (`question_en`, and `answer_en` for numeric units), so
`--lang en` scores the same answer key in English.

## Limits

Items are mined and verified by rule, not authored by domain experts. That
makes the set cheap to rebuild and easy to audit — `cb.py verify`
traces every item to its source span — but it also means the questions test
recall of stated facts rather than judgement. `vlm` is small (10 items) and
should be read as a smoke test rather than a measurement. The use-case tracks
range from 39 to 160 items, which is in line with per-task sizes in published
benchmarks but still small enough that single-digit differences are noise;
`cb.py compare` runs a bootstrap test so that this is visible rather than
assumed.

The corpus itself is not distributed. Source documents are Korean government
standards and regulations, and the training split and `dapt` chunks are
derived closely enough from them that redistribution is a licensing question
rather than a technical one. The evaluation sets are included: they hold mined
question-answer pairs and citations, not the source text.
