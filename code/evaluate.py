#!/usr/bin/env python3
"""Score a model on the benchmark.

Input: a CSV with one row per trial the model was run on:
    model, trial_id, option_scores
where option_scores holds one number per option, separated by "|", in the order of
tasks/trials.csv (option_item_ids). Higher = the model prefers that option (for example a
log-probability or a CTC log-likelihood of the option's text given the audio).

Two scorings are reported:
  raw         the option with the highest score is the model's answer (the human task).
  calibrated  each option's mean score over the trials of its set (same model, task, speaker
              and condition) is subtracted first. This removes fixed preferences for a
              spelling, but cannot lift a model that ignores the audio above chance.

Usage:
  python code/evaluate.py --scores baselines/option_scores.csv
  python code/evaluate.py --scores my_scores.csv --permutations 2000 --out results/
"""
import argparse, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(scores_path):
    trials = pd.read_csv(os.path.join(ROOT, "tasks", "trials.csv"))
    rec = pd.read_csv(os.path.join(ROOT, "metadata", "recordings.csv"))
    s = pd.read_csv(scores_path)
    need = {"model", "trial_id", "option_scores"}
    if not need <= set(s.columns):
        sys.exit(f"scores file needs columns {sorted(need)}")
    s = s[["model", "trial_id", "option_scores"]].merge(trials, on="trial_id", how="left", validate="many_to_one")
    if s.task.isna().any():
        sys.exit(f"{int(s.task.isna().sum())} trial_ids not found in tasks/trials.csv")
    s = s.merge(rec[["recording_id", "speaker", "type", "condition", "processing", "channels", "pitch_cue"]],
                on="recording_id", how="left")
    s["opts"] = s.option_item_ids.str.split("|")
    s["sc"] = s.option_scores.astype(str).str.split("|").map(lambda v: np.array([float(x) for x in v]))
    bad = s.sc.map(len) != s.opts.map(len)
    if bad.any():
        sys.exit(f"{int(bad.sum())} rows have a different number of scores than options")
    s["ti"] = [o.index(t) for o, t in zip(s.opts, s.target_item_id)]
    s["n_options"] = s.opts.map(len)
    s["raw"] = [int(np.argmax(v) == t) for v, t in zip(s.sc, s.ti)]
    s["calibrated"] = 0
    s["choice_cal"] = -1
    for _, g in s.groupby(["model", "task", "set_id", "speaker", "condition"]):
        L = np.stack(g.sc.values)
        c = (L - L.mean(0)).argmax(1)
        s.loc[g.index, "choice_cal"] = c
        s.loc[g.index, "calibrated"] = (c == g.ti.values).astype(int)
    s["cond_group"] = np.where(s.processing == "clear", "clear",
                               np.where(s.pitch_cue.astype(str).str.lower() == "true", "vocoded+cue", "vocoded"))
    return s


def permutation_p(g, n, rng):
    """Two-sided test of calibrated accuracy against chance: shuffle which recording is the
    target within each set x speaker x condition, keep the model's calibrated choices."""
    C, T, idx = [], [], []
    for _, gg in g.groupby(["set_id", "speaker", "condition"]):
        idx.append(np.arange(len(C), len(C) + len(gg)))
        C += list(gg.choice_cal); T += list(gg.ti)
    C, T = np.array(C), np.array(T)
    obs = (C == T).mean()
    null = np.empty(n)
    for b in range(n):
        Tp = T.copy()
        for ix in idx:
            Tp[ix] = T[rng.permutation(ix)]
        null[b] = (C == Tp).mean()
    tail = (null >= obs) if obs >= null.mean() else (null <= obs)
    return min(1.0, 2 * (tail.sum() + 1) / (n + 1))


def summarise(s, perms=0):
    from scipy.stats import binomtest
    rng = np.random.default_rng(0)
    out = []
    for (m, task, typ, split, cg), g in s.groupby(["model", "task", "type", "split", "cond_group"]):
        chance = float((1 / g.n_options).mean())
        row = {"model": m, "task": task, "type": typ, "split": split, "condition": cg, "n": len(g),
               "chance": round(chance, 3), "raw": round(g.raw.mean(), 3), "calibrated": round(g.calibrated.mean(), 3),
               "p_raw": binomtest(int(g.raw.sum()), len(g), chance).pvalue}
        if perms:
            row["p_calibrated"] = permutation_p(g, perms, rng)
        out.append(row)
    return pd.DataFrame(out)


def headline(s):
    """Benchmark summary per model (core split, words): tone accuracy clear and vocoded,
    the pitch-cue gain, segment accuracy vocoded, and the segment-minus-tone gap in
    chance-normalised accuracy, (acc - chance) / (1 - chance)."""
    w = s[(s.split == "core") & (s.type == "word")]
    rows = []
    for m, g in w.groupby("model"):
        r = {"model": m}
        for sc in ("raw", "calibrated"):
            def acc(task, cg):
                x = g[(g.task == task) & (g.cond_group.isin(cg))]
                return (x[sc].mean(), (1 / x.n_options).mean()) if len(x) else (np.nan, np.nan)
            tc, _ = acc("tone", ["clear"])
            tv, ch_t = acc("tone", ["vocoded"])
            tq, _ = acc("tone", ["vocoded+cue"])
            sv, ch_s = acc("segmental", ["vocoded", "vocoded+cue"])
            tvall, _ = acc("tone", ["vocoded", "vocoded+cue"])
            norm = lambda a, c: (a - c) / (1 - c)
            r.update({f"tone_clear_{sc}": tc, f"tone_vocoded_{sc}": tv, f"tone_vocoded_cue_{sc}": tq,
                      f"cue_gain_{sc}": tq - tv, f"segments_vocoded_{sc}": sv,
                      f"segment_minus_tone_gap_{sc}": norm(sv, ch_s) - norm(tvall, ch_t)})
        rows.append(r)
    return pd.DataFrame(rows)


def human_reference():
    h = pd.read_csv(os.path.join(ROOT, "human", "trials.csv"))
    rec = pd.read_csv(os.path.join(ROOT, "metadata", "recordings.csv"))
    h = h[h.included].merge(rec[["recording_id", "type", "processing", "pitch_cue"]], on="recording_id")
    h["condition"] = np.where(h.processing == "clear", "clear",
                              np.where(h.pitch_cue.astype(str).str.lower() == "true", "vocoded+cue", "vocoded"))
    return (h.groupby(["type", "condition"]).correct.mean().round(3).rename("human_accuracy").reset_index())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--permutations", type=int, default=0, help="shuffles for calibrated p-values (e.g. 2000)")
    ap.add_argument("--out", default=None, help="folder for CSV outputs")
    a = ap.parse_args()
    s = load(a.scores)
    summ = summarise(s, a.permutations)
    head = headline(s)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\nHeadline (core split, words; accuracy as proportions)")
    print(head.round(3).to_string(index=False))
    print("\nHuman listeners (13 included), proportion correct")
    print(human_reference().to_string(index=False))
    print("\nBy task, type and condition")
    print(summ.round(4).to_string(index=False))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        head.to_csv(os.path.join(a.out, "headline.csv"), index=False)
        summ.to_csv(os.path.join(a.out, "by_condition.csv"), index=False)
        s.drop(columns=["opts", "sc"]).to_csv(os.path.join(a.out, "per_trial.csv"), index=False)
        print(f"\nWrote {a.out}/headline.csv, by_condition.csv, per_trial.csv")


if __name__ == "__main__":
    main()
