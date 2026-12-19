"""Paired cue-benefit tests for each model (paper Section 4.4 and Table 5).

For every vocoded recording, the with-cue and without-cue versions of the same word, speaker and
channel number are paired. Reports the mean difference, a bootstrap 95% CI, a sign-flip
permutation p-value and the smallest effect detectable with 80% power (2.8 standard errors),
under raw and calibrated scoring.
Usage:  python analysis/cue_benefit_tests.py [--type word|sentence]
"""
import argparse, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--type", default="word"); a = ap.parse_args()
s = pd.read_csv("baselines/option_scores.csv")
tr = pd.read_csv("tasks/trials.csv")
rec = pd.read_csv("metadata/recordings.csv")
d = s.merge(tr[["trial_id", "target_item_id"]], on="trial_id").merge(
    rec[["recording_id", "speaker", "item_id", "type", "condition", "processing", "channels", "pitch_cue", "split"]], on="recording_id")
d = d[(d.task == "tone") & (d.split == "core")]
d["scores"] = d.option_scores.str.split("|").apply(lambda v: np.array(v, float))
d["opts"] = d.option_item_ids.str.split("|")
d["ti"] = [o.index(t) for o, t in zip(d.opts, d.target_item_id)]
d["raw"] = [int(np.argmax(v) == i) for v, i in zip(d.scores, d.ti)]
d["cal"] = 0
for _, g in d.groupby(["model", "speaker", "condition", "set_id"]):
    L = np.vstack(g.scores.values); L = L - L.mean(0)
    d.loc[g.index, "cal"] = (L.argmax(1) == g.ti.values).astype(int)
rng = np.random.default_rng(3)
v = d[(d.type == a.type) & (d.processing == "vocoded")]
rows = []
for m, g in v.groupby("model"):
    for sc in ["raw", "cal"]:
        p = g.pivot_table(index=["item_id", "speaker", "channels"], columns="pitch_cue", values=sc).dropna()
        x = (p[True] - p[False]).values; n = len(x)
        flips = rng.choice([-1, 1], size=(20000, n)); null = (flips * x).mean(1)
        pv = ((np.abs(null) >= abs(x.mean())).sum() + 1) / 20001
        bs = [rng.choice(x, n).mean() for _ in range(5000)]
        rows.append(dict(model=m, scoring=sc, pairs=n, cue_benefit=100 * x.mean(),
                         ci_low=100 * np.percentile(bs, 2.5), ci_high=100 * np.percentile(bs, 97.5), p=pv,
                         detectable_80pct=100 * 2.8 * x.std(ddof=1) / np.sqrt(n)))
pd.set_option("display.width", 200)
print(f"Cue benefit on vocoded {a.type}s, percentage points\n")
print(pd.DataFrame(rows).round(3).to_string(index=False))
