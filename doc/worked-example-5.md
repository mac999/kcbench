# Worked example-5: does the v0.5.4 training data repair the collapse?

[Worked example-4](worked-example-4.md) traced a collapse of the judgement
tracks to the generator's refusal task type: 18.4% of the v0.5.3 verified rows
taught the model to decline, and the trained model declined most verdict items
whose clause was in front of it. Generator v0.5.4 answered that on the data
side. Refusal rows are now built as twins of verified grounded answers (the
same question, a context with the gold chunk removed, a templated decline),
their share of the verified output is capped at 8%, rows from benchmark
holdout documents are withheld at generation time, and every row carries its
document id and position. Over the same period the answer key was repaired
after the expert review, as the v0.5.4 key.

This example asks whether the new rows fix what worked example-4 found. The
answer is partly. The full v0.5.4 set collapses less than the full v0.5.3 set
but still falls below the v0.5.2 arm on every judgement track. The equal-size
arm recovers, but under one seed in three it still declines most verdict
items. That instability is carried by 43 rows, 2% of the subsample: the
refusal twins. Without them the decline rate stays at v0.5.2 levels under both
seeds tried. The price is that the model now answers some questions whose
passage does not hold the answer. The released v0.5.4 training split leaves
the refusal twins out, and repairing them is left to the next data release.

## Setup

The recipe is worked example-4's, unchanged: Qwen3-8B, LoRA r=64 alpha=128,
lr 5e-5 cosine, max length 3072, effective batch 32, 2 epochs, merged and
served through ollama as Q4_K_M with the base model's template. Every arm is
scored open and closed book on the v0.5.4 key (`config_kr_v054_ft.json`),
thinking off, one sample per item.

The v0.5.4 key keeps the v0.5.3 corpus, holdout and split and changes the
mining rules. None of the 48 items the expert review marked defective or
ambiguous survives it. Track sizes: track2 211, probe 392, uc1 129, uc2 148,
uc4 151, uc5 120, uc6 410 / 400 (v1 / v2), uc7 146 / 130, and the new uc8
citation track 255.

The v0.5.4 training data were split with `config_kr_v054_gen.json`. Nested
fields are hashed, 12-gram near-duplicates of held-out text are dropped (1,082
rows) and a 10% validation set is cut by document. That leaves 12,212 STaR
rows, 232 of them refusal twins (1.9%, against 18.4% in v0.5.3), and no row
shares text with a held-out chunk.

Paired differences use the exact McNemar test for binary metrics and a
bootstrap for means. A difference is called significant below only when the
document-cluster bootstrap interval also excludes zero: items from one
document move together, so per-item tests alone overstate the evidence.

Abstention is read from the stored replies, not taken from the run files'
`abstained` field. Models trained on the v0.5.4 twins decline in their own
words ("제시된 조문만으로는 판단할 수 없습니다"), which the grader's abstention
pattern did not match until 908f403. Under the old pattern one arm recorded
2.9% abstention on uc6 v1 where its replies declined 69% of the time.
`doc/make_charts_v054.py` applies the corrected reading to every arm alike,
and arms trained before v0.5.4 move by less than a point.

| Arm | Training data | Rows | Seed | Steps | Final loss |
|---|---|---:|---|---:|---:|
| base | — | — | — | — | — |
| v052 | v0.5.2 STaR | 2,202 | 20260814 | 136 | 0.51 |
| v053-n2202 | v0.5.3 STaR, subsampled to 2,202 | 2,202 | 20260814 | 136 | 0.44 |
| v053-full | v0.5.3 STaR, all rows | 12,725 | 20260814 | 794 | 0.36 |
| v054-n2202 | v0.5.4 STaR, subsampled to 2,202 | 2,202 | 20260814 / 7 / 42 | 136 | 0.458 / 0.452 / 0.468 |
| v054-n2202, no refusal | the same subsample without its 43 refusal rows | 2,159 | 20260814 / 7 | 134 | 0.441 / 0.456 |
| v054-full | v0.5.4 STaR, all rows | 12,212 | 20260814 | 762 | 0.390 |

The v052 and v053 arms are worked example-4's checkpoints, rescored on the
v0.5.4 key. Arm names give the version
of the training data, which is separate from the version of the key.

## Headline result

Open book, headline metric per track. The v054-n2202 and no-refusal rows are
the first seed. Abstention is the share of uc6 items the model declined to
judge (v1 / v2).

| Track | base | v052 | v053-n2202 | v053-full | v054-n2202 | v054 no refusal | v054-full |
|---|---:|---:|---:|---:|---:|---:|---:|
| probe | 0.794 | 0.837 | 0.880 | 0.864 | 0.865 | 0.875 | 0.828 |
| track2 sft | 0.863 | 0.898 | 0.899 | 0.898 | 0.887 | 0.899 | 0.885 |
| uc1 safety | 0.813 | 0.829 | 0.865 | 0.870 | 0.865 | 0.877 | 0.833 |
| uc4 faithfulness | 0.919 | 0.940 | 0.947 | 0.709 | 0.960 | 0.907 | 0.828 |
| uc5 incident | 0.431 | 0.582 | 0.410 | 0.323 | 0.420 | 0.381 | 0.324 |
| uc6 verdict v1 | 0.476 | 0.622 | 0.568 | 0.107 | 0.612 | 0.663 | 0.293 |
| uc6 verdict v2 | 0.733 | 0.820 | 0.780 | 0.260 | 0.738 | 0.750 | 0.448 |
| uc7 requirement v2 | 0.777 | 0.769 | 0.815 | 0.785 | 0.815 | 0.823 | 0.815 |
| uc6 abstention | 22% / 6% | 4% / 2% | 21% / 8% | 95% / 50% | 14% / 12% | 8% / 5% | 41% / 8% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="tracks-v054-dark.png">
  <img alt="Open-book headline per track for six arms. Recall tracks sit close together; uc4, uc5 and uc6 separate the full-set arms from the equal-size arms." src="tracks-v054-light.png">
</picture>

Closed book changes little. Every arm stays between 0.06 and 0.09 on track2
and the probe, as in worked example-4, so the training data here change how
a model reads a passage, not what it recalls without one.

## The repaired key keeps the v0.5.3 collapse

Scored on the v0.5.4 key, the full v0.5.3 arm still declines 95% of uc6 v1
items and 50% of v2 items, and uc4 falls from 0.940 (v052) to 0.709. The
repaired mining rules removed the defective items, but the collapse was never
an artefact of them. It is a property of the trained model and reproduces on
the cleaner key.

## The full v0.5.4 set collapses less, and still collapses

Against the full v0.5.3 arm, the full v0.5.4 arm gains on every judgement
track: uc4 +0.119, uc6 v1 +0.185, uc6 v2 +0.188, all significant by document.
Against the untrained base it still loses: uc4 -0.156, uc6 v1 -0.183, uc6 v2
-0.285, uc5 -0.108, all significant. Cutting the refusal share from 18.4% to
1.9% removed most of the damage but not all of it. The full v0.5.4 set holds
232 refusal twins, five times as many as the equal-size subsample.

## The same 2,202 rows, three seeds

At equal size the v0.5.4 rows match the v0.5.3 rows. Against the v053-n2202
arm no track moves significantly. Against v052 the v054-n2202 arm loses on
uc5 (-0.161) and uc6 v2 (-0.083), both significant, and gains on the probe's
nameset items (+0.052), the same pattern worked example-4 found for the v0.5.3
subsample.

The seed repeats are where v0.5.4 was meant to differ. In worked example-4 one
v0.5.3 subsample declined 8%, 18% or 84% of uc6 items depending only on the
shuffle seed. On the v0.5.4 subsample the three seeds land at 14%, 69% and 9%
(v1), and the seed-7 arm's uc6 v1 score falls to 0.251, against 0.612 and
0.656 for the other two seeds. The other tracks hardly move between seeds:
probe 0.857-0.865, track2 0.887-0.900, uc7 v2 0.815-0.831. Building the
refusal rows as verified twins did not remove the instability.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="uc6-abstention-v054-dark.png">
  <img alt="Share of uc6 items declined, one dot per seed. The v0.5.4 equal-size arm spreads from 9% to 69%; without its refusal rows both seeds stay under 10%." src="uc6-abstention-v054-light.png">
</picture>

## 43 rows carry the instability

The seed-7 arm's declines are not a general loss of reading. They copy the
refusal template. Its most common uc6 reply is "제시된 조문만으로는 판단할 수
없습니다. 조문의 전체 내용이 필요합니다", and many go on to quote the clause that
settles the question ("… 2.5.2.1에 따르면 바닥면적 400㎡ 미만의 …") and still
decline. The model learned the wording of the twins, not the condition under
which they apply.

To test this, the same subsample was retrained without its 43 refusal rows
(2,159 rows), under the first two seeds.

| Seed | Arm | uc6 v1 | uc6 v2 | uc6 abstention | uc4 | uc4, answer absent | uc4, answer present |
|---|---|---:|---:|---:|---:|---:|---:|
| 20260814 | with refusal rows | 0.612 | 0.738 | 14% / 12% | 0.960 | 0.973 | 0.947 |
| 20260814 | without | 0.663 | 0.750 | 8% / 5% | 0.907 | 0.880 | 0.934 |
| 7 | with refusal rows | 0.251 | 0.505 | 69% / 28% | 0.927 | 0.947 | 0.908 |
| 7 | without | 0.571 | 0.618 | 4% / 1% | 0.874 | 0.813 | 0.934 |

Under seed 7, removing the twins lifts uc6 v1 by 0.320 and v2 by 0.113, both
significant, and abstention falls to v0.5.2 levels. Under the first seed, which
had not collapsed, uc6 moves within noise. The probe, track2 and uc7 do not move
under either seed.

The cost is uc4, and it falls entirely on the 75 items whose passage does not
hold the answer. There the correct reply is to decline, and the share of
correct declines drops from 97% and 95% to 88% and 81%. On items whose passage
does hold the answer, uc4 is unchanged (0.934 under both seeds). The twins
teach the behaviour a retrieval system needs, declining when the retrieved
text does not answer, and with this design they also teach it where it does
not belong.

Two seeds are enough to show that the twins can produce the collapse. They are
not enough to say how often the version without them escapes it. The third
seed was not run. Experiments continue on faster hardware, with a second model
family.

## Retrieval over the whole generated corpus

The RAG baseline now searches the whole generated corpus: 26,706 chunks,
deduplicated by content, with bge-m3 embeddings. Before, it searched the
held-out chunks only. It also names the source document, as the closed-book
prompt does, so the two settings differ only in the passage. Qwen3-8B base:

| Track | Closed | RAG | Open | Recall@3 |
|---|---:|---:|---:|---:|
| track2 sft | 0.083 | 0.503 | 0.863 | 0.39 |
| uc1 safety | 0.090 | 0.448 | 0.813 | 0.36 |
| uc2 rebar spec | 0.128 | 0.290 | 0.967 | 0.22 |
| uc5 incident | 0.002 | 0.196 | 0.431 | 0.62 |
| uc8 citation | 0.008 | 0.196 | 0.776 | 0.30 |

Retrieval closes about half of the closed-to-open gap on track2, uc1 and
uc5, a fifth on uc2 and a quarter on uc8. The trained arms score within 0.02
of base under RAG on track2 and uc1, so the retriever sets the RAG score,
not the training data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="rag-v054-dark.png">
  <img alt="Closed book, RAG over the full generated corpus, and open book for five tracks. RAG sits roughly halfway on track2, uc1 and uc5." src="rag-v054-light.png">
</picture>

## Citation: training stops costing the clause number

uc8 asks for the answer and the clause it comes from (255 items, open book;
closed book every arm cites the right clause on at most 1% of items). Open
book, Qwen3-8B:

| Arm | Clause cited | Answer correct | Both |
|---|---:|---:|---:|
| base | 0.776 | 0.858 | 0.642 |
| v052 | 0.694 | 0.931 | 0.638 |
| v053-full | 0.698 | 0.941 | 0.653 |
| v053-n2202 | 0.788 | 0.959 | 0.750 |
| v054-n2202 | 0.812 | 0.950 | 0.763 |
| v054-n2202, no refusal (seed 1 / 2) | 0.812 / 0.839 | 0.941 / 0.941 | 0.763 / 0.784 |
| v054-full | 0.808 | 0.950 | 0.754 |

Every trained arm answers more items right than base. The v052 and v053-full
arms pay for it in citations: v053-full drops the clause on 39 items base cited
and gains 19 (document-cluster interval -0.142 to -0.019). The v0.5.4 arms do
not pay. v054-n2202 cites significantly more than v052 (38 gained, 8 lost;
interval +0.063 to +0.177), and no v0.5.4 arm is distinguishable from base on
the citation half. Leaving out the refusal twins changes neither half: 5
gained and 5 lost under seed 1, 9 and 2 under seed 2.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="citation-v054-dark.png">
  <img alt="Answer correct and clause cited on uc8 for seven Qwen3 arms. Every trained arm answers more items right than base; the v052 and v053-full arms cite the clause less often, the v0.5.4 arms do not." src="citation-v054-light.png">
</picture>

## What this example adds

- The refusal collapse of worked example-4 is not a key artefact. It
  reproduces on the repaired key.
- Verified refusal twins at 2% of the rows still produce it under one seed in
  three. The cause is the twins' wording, which the model copies onto verdict
  items whose passage answers them.
- Removing the twins stabilises the verdict tracks under both seeds tried and
  costs 9-15 points of correct declines on unanswerable uc4 items. Whether a
  deployment can afford that depends on whether it retrieves.
- The v0.5.4 rows no longer trade the clause number for the answer: citation
  stays at base level while answer accuracy rises, where the v053 full set
  lost citations significantly.
- The released v0.5.4 training split leaves the twins out:
  `config_kr_v054_gen_norefusal.json` (`split.exclude_task_types`), written to
  `ground_truth_v054/train_gen054_norefusal/`. The split these arms were
  trained on still rebuilds from `config_kr_v054_gen.json`.
- For the next generator release, the twins should be paired with an
  answerable version of the same question, kept away from verdict-style
  questions, and written without the clause pointer that the trained model
  copies.

## Reproducing it

The arms are declared in `training/experiments/exp_v054.json` (the v053-data
arms rescored), `exp_v054data.json` (v054-n2202 three seeds, v054-full) and
`exp_v054data_norefusal.json`. The citation scoring is in `exp_uc8_v054.json`.
`run_experiment.sh` runs each file and skips finished steps. Build the
training split first:

```
python cb.py split -c config_kr_v054_gen.json --out-train ../ground_truth_v054/train_gen054
```

The charts are drawn from the run files by `doc/make_charts_v054.py`, which
also applies the abstention reading described under Setup.
