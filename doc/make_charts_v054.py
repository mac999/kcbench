"""Charts for worked example-5, drawn from the run files rather than typed in.

    python doc/make_charts_v054.py            # from the repository root

Reads ground_truth_v054/runs/*.json (written by run_experiment.sh and cb.py rag)
and writes doc/*-v054-{light,dark}.png. An arm whose run file is missing is left
out of the chart rather than drawn as zero.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RUNS = Path("ground_truth_v054/runs")
OUT = Path("doc")

THEME = {
 "light": dict(surf="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e0dfda",
               cat=["#2a78d6", "#eb6834", "#1f9e6e", "#8c5cc7", "#b8860b", "#c2477a"],
               ramp=["#9adcff", "#5594e5", "#11549f"]),
 "dark":  dict(surf="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#3a3a37",
               cat=["#3987e5", "#d95926", "#2bb583", "#a47be0", "#d4a72c", "#e06a9a"],
               ramp=["#99dbff", "#4f8dde", "#004792"]),
}
LW = 11.0

# Runs scored before 908f403 recorded a prose "판단할/판정할 수 없습니다" as an
# answer. The decline opens the reply, so the stored first 400 characters are
# enough to recount it; for later runs this changes nothing.
_DECLINE = re.compile(r"판[단정]할\s*수\s*없")


def load(tag):
    p = RUNS / f"{tag}.json"
    return json.loads(p.read_text()) if p.is_file() else None


# Track keys in a run file against their names in its headline block. A track
# with two item types (probe, track2, uc1) has one headline over both; reading
# a single type's mean would understate it.
# cb.py rag names track2 by its alias "sft".
def headline(run, key, rag=False):
    name = ("sft" if rag else "track2_sft") if key == "2" else key
    return run["headline"][f"{name}_rag_score" if rag else f"{name}_score"]


def abstained(track):
    det = track["detail"]
    n = 0.0
    for r in det:
        s = r.get("sample_reply", "").lstrip()
        n += max(r["score"].get("abstained", 0.0),
                 float(bool(_DECLINE.search(s)) and not s.startswith("{")))
    return n / len(det)


def rbar(ax, x0, x1, y, color, lw=LW, z=3):
    ax.plot([x0, x1], [y, y], linewidth=lw, color=color, solid_capstyle="round",
            zorder=z, clip_on=False)


def frame(t, figsize, title, subtitle, xlabel, legend):
    p = THEME[t]
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(p["surf"]); ax.set_facecolor(p["surf"])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("bottom")
    ax.tick_params(axis="x", colors=p["ink2"], labelsize=11, length=0, pad=7)
    ax.tick_params(axis="y", colors=p["ink"], labelsize=11.5, length=0, pad=8)
    ax.xaxis.grid(True, color=p["grid"], linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=p["ink2"], fontsize=10.5, labelpad=16)
    fig.text(0.035, 0.972, title, color=p["ink"], fontsize=15.5,
             fontweight="bold", va="top", ha="left")
    fig.text(0.035, 0.895, subtitle, color=p["ink2"], fontsize=11.5,
             va="top", ha="left", linespacing=1.45)
    if legend:
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=9,
                          markerfacecolor=c, markeredgecolor="none", label=l)
                   for l, c in legend]
        lg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.032, 0.775),
                        frameon=False, ncol=len(legend), fontsize=11.5,
                        handletextpad=0.5, columnspacing=1.8)
        for txt in lg.get_texts(): txt.set_color(p["ink"])
    return fig, ax, p


# ---------- chart 1: uc6 abstention by arm and seed
# label, run tags (one per seed)
ABST_ARMS = [
    ("base", ["v054-base"]),
    ("v052", ["v054-v052"]),
    ("v053-n2202", ["v054-n2202"]),
    ("v053-full", ["v054-v053"]),
    ("v054-n2202", ["v054data-n2202", "v054data-n2202-s2", "v054data-n2202-s3"]),
    ("v054-n2202, no refusal rows", ["v054data-nr", "v054data-nr-s2", "v054data-nr-s3"]),
    ("v054-full", ["v054data-full"]),
]


def chart_abstention(t):
    rows = []
    for label, tags in ABST_ARMS:
        vals = []
        for tag in tags:
            run = load(f"{tag}-open")
            if run:
                tr = run["tracks"]
                vals.append((100 * abstained(tr["uc6_verdict"]),
                             100 * abstained(tr["uc6_verdict_v2"])))
        if vals:
            rows.append((label, vals))
    if not rows:
        return
    pal = THEME[t]
    fig, ax, p = frame(
        t, (9.6, 5.6),
        "Same rows, different seed: abstention on answerable verdict items",
        "Share of uc6 items, passage attached, that the model declined to judge. One dot per\n"
        "training seed; every item is answerable from its passage, so any decline is an error.",
        "declined, % of items",
        [("uc6 verdict v1", pal["cat"][0]), ("uc6 verdict v2", pal["cat"][1])])
    y = np.arange(len(rows))[::-1] * 1.0
    off = 0.17
    for yi, (label, vals) in zip(y, rows):
        for k, o in ((0, off), (1, -off)):
            xs = [v[k] for v in vals]
            ax.plot([min(xs), max(xs)], [yi + o, yi + o], color=p["grid"],
                    linewidth=3, zorder=2, solid_capstyle="round")
            ax.scatter(xs, [yi + o] * len(xs), s=60, color=p["cat"][k], zorder=3,
                       linewidths=0)
            ax.text(max(xs) + 1.5, yi + o, " / ".join(f"{x:.0f}" for x in xs),
                    va="center", ha="left", fontsize=9.5, color=p["ink2"])
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 105); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([25, 50, 75, 100])
    fig.subplots_adjust(left=0.27, right=0.975, top=0.645, bottom=0.11)
    fig.savefig(OUT / f"uc6-abstention-v054-{t}.png", facecolor=p["surf"])
    plt.close(fig)


# ---------- chart 2: open-book headline per track
TRACK_ARMS = [("base", "v054-base"), ("v052", "v054-v052"),
              ("v053-full", "v054-v053"), ("v054-n2202", "v054data-n2202"),
              ("v054-n2202, no refusal", "v054data-nr"), ("v054-full", "v054data-full")]
TRACKS = [("probe", "probe"), ("track2 sft", "2"), ("uc4 faithfulness", "uc4_faithfulness"),
          ("uc5 incident", "uc5_incident"), ("uc6 verdict v1", "uc6_verdict"),
          ("uc6 verdict v2", "uc6_verdict_v2"), ("uc7 requirement v2", "uc7_requirement_v2")]


def chart_tracks(t):
    arms = [(l, load(f"{tag}-open")) for l, tag in TRACK_ARMS]
    arms = [(l, tr) for l, tr in arms if tr]
    if not arms:
        return
    pal = THEME[t]
    fig, ax, p = frame(
        t, (9.6, 6.0),
        "v0.5.4 rows soften the full-set collapse without removing it",
        "Open book, headline metric per track, first seed. Recall-style tracks (probe, sft) rise with\n"
        "any training; the judgement tracks (uc4, uc5, uc6) are where the data versions part.",
        "score",
        [(l, pal["cat"][i]) for i, (l, _) in enumerate(arms)])
    y = np.arange(len(TRACKS))[::-1] * 1.0
    for yi, (name, key) in zip(y, TRACKS):
        xs = [headline(run, key) for _, run in arms]
        ax.plot([min(xs), max(xs)], [yi, yi], color=p["grid"], linewidth=3, zorder=2)
        # arms sit on small vertical offsets so equal scores stay visible
        dy = np.linspace(0.22, -0.22, len(xs))
        for i, x in enumerate(xs):
            ax.scatter([x], [yi + dy[i]], s=55, color=p["cat"][i], zorder=3 + i, linewidths=0)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in TRACKS])
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.6, len(TRACKS) - 0.4)
    ax.set_xticks([0.25, 0.50, 0.75, 1.0])
    fig.subplots_adjust(left=0.215, right=0.975, top=0.645, bottom=0.10)
    fig.savefig(OUT / f"tracks-v054-{t}.png", facecolor=p["surf"])
    plt.close(fig)


# ---------- chart 3: citation against answer, open book
CITE_ARMS = [("Qwen3 base", "uc8-qbase"), ("Qwen3 v052", "uc8-qv052"),
             ("Qwen3 v053-n2202", "uc8-qn2202"), ("Qwen3 v053-full", "uc8-qv053"),
             ("Qwen3 v054-n2202", "uc8-v054data-n2202"),
             ("Qwen3 v054-n2202, no refusal", "uc8-v054data-nr"),
             ("Qwen3 v054-full", "uc8-v054data-full")]


def chart_citation(t):
    rows = []
    for label, tag in CITE_ARMS:
        run = load(f"{tag}-open")
        if run:
            b = run["tracks"]["uc8_citation"]["by_type"]["cited"]
            rows.append((label, b.get("correct", 0.0), b["citation"]))
    if not rows:
        return
    pal = THEME[t]
    fig, ax, p = frame(
        t, (9.6, 5.8),
        "Training raises the answer and can lower the clause it cites",
        "uc8 citation track, passage attached: the keyed answer, and whether the reply names the\n"
        "clause heading the answer sits under. Both are read off the same reply.",
        "share of items",
        [("answer correct", pal["cat"][0]), ("clause cited", pal["cat"][1])])
    y = np.arange(len(rows))[::-1] * 1.0
    off = 0.19
    for yi, (label, a, c) in zip(y, rows):
        for val, o, col in ((a, off, p["cat"][0]), (c, -off, p["cat"][1])):
            rbar(ax, 0, val, yi + o, col, lw=8.0)
            ax.text(val + 0.012, yi + o, f"{val:.3f}", va="center", ha="left",
                    fontsize=9.5, color=p["ink2"])
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.08); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.25, 0.50, 0.75, 1.0])
    fig.subplots_adjust(left=0.285, right=0.975, top=0.645, bottom=0.10)
    fig.savefig(OUT / f"citation-v054-{t}.png", facecolor=p["surf"])
    plt.close(fig)


# ---------- chart 4: closed, retrieved, open
RAG_TRACKS = [("track2 sft", "2", "2"), ("uc1 safety", "uc1_safety", "uc1_safety"),
              ("uc2 rebar spec", "uc2_rebar_spec", "uc2_rebar_spec"),
              ("uc5 incident", "uc5_incident", "uc5_incident")]


def chart_rag(t):
    cl, op, rg = load("v054-base-closed"), load("v054-base-open"), load("rag-qbase")
    if not (cl and op and rg):
        return
    rows = [(name, rg["tracks"][rk]["recall_at_k"], headline(cl, k),
             headline(rg, rk, rag=True), headline(op, k))
            for name, k, rk in RAG_TRACKS]
    c8, o8, r8 = load("uc8-qbase-closed"), load("uc8-qbase-open"), load("rag8-qbase")
    if c8 and o8 and r8:
        rows.append(("uc8 clause cited", r8["tracks"]["uc8_citation"]["recall_at_k"],
                     headline(c8, "uc8_citation"), headline(r8, "uc8_citation", rag=True),
                     headline(o8, "uc8_citation")))
    pal = THEME[t]
    fig, ax, p = frame(
        t, (9.6, 5.4),
        "Retrieval from the whole corpus closes about half the gap",
        "Qwen3-8B base. The retriever searches all 26,706 generated chunks with bge-m3 and the\n"
        "question names its document, as closed book does; the passage is the only difference.",
        "score",
        [("closed book", pal["ramp"][0]), ("retrieved, top 3", pal["ramp"][1]),
         ("open book", pal["ramp"][2])])
    y = np.arange(len(rows))[::-1] * 1.0
    offs = (0.26, 0.0, -0.26)
    for yi, (name, rec, a, b, c) in zip(y, rows):
        for o, val, col in zip(offs, (a, b, c), p["ramp"]):
            rbar(ax, 0, val, yi + o, col, lw=8.0)
            ax.text(val + 0.012, yi + o, f"{val:.3f}", va="center", ha="left",
                    fontsize=9.5, color=p["ink2"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}\nrecall@3 {r[1]:.2f}" for r in rows])
    ax.set_xlim(0, 1.08); ax.set_ylim(-0.75, len(rows) - 0.25)
    ax.set_xticks([0.25, 0.50, 0.75, 1.0])
    fig.subplots_adjust(left=0.215, right=0.975, top=0.645, bottom=0.11)
    fig.savefig(OUT / f"rag-v054-{t}.png", facecolor=p["surf"])
    plt.close(fig)


if __name__ == "__main__":
    for t in ("light", "dark"):
        chart_abstention(t); chart_tracks(t); chart_citation(t); chart_rag(t)
    print("ok")
