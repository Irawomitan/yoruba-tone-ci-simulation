"""Reproduce the human-listener results of the paper (Section 4.1, Table 1).

Usage:  python analysis/human_analysis.py            (from the repository root)
Needs:  pip install numpy pandas scipy statsmodels
"""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.stats import ttest_rel, binomtest
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

t = pd.read_csv("human/trials.csv")
rec = pd.read_csv("metadata/recordings.csv")
sets = pd.read_csv("tasks/sets.csv")
d = t.merge(rec[["recording_id", "speaker", "item_id", "type", "condition", "processing", "channels", "pitch_cue"]],
            on="recording_id").merge(sets[["set_id", "n_options", "used_in_human_practice"]], on="set_id")
d["chance"] = 1 / d.n_options
main = d[d.included]
w = main[(main.type == "word") & (main.processing == "vocoded")].copy()
w["f0"] = w.pitch_cue.astype(bool).astype(int)
w["log2ch"] = np.log2(w.channels)
pct = lambda x: f"{100 * x:.1f}%"

print("== Unprocessed ==")
for typ in ["word", "sentence"]:
    print(f"  {typ}s: {pct(main[(main.type == typ) & (main.processing == 'clear')].correct.mean())}")

print("\n== Vocoded words ==")
print(f"  without cue {pct(w[w.f0 == 0].correct.mean())}, with cue {pct(w[w.f0 == 1].correct.mean())}, chance {pct(w.chance.mean())}")
per = w.groupby(["listener", "f0"]).correct.mean().unstack()
gain = per[1] - per[0]
tt = ttest_rel(per[1], per[0])
print(f"  every listener improved: {(gain > 0).all()}, range {100*gain.min():.0f} to {100*gain.max():.0f} points, "
      f"mean {100*gain.mean():.1f}; t({len(gain)-1}) = {tt.statistic:.2f}, p = {tt.pvalue:.2g}, dz = {gain.mean()/gain.std(ddof=1):.2f}")
by_rec = w.groupby(["item_id", "speaker", "f0"]).correct.mean().unstack()
diff = by_rec[1] - by_rec[0]
up, down = int((diff > 0).sum()), int((diff < 0).sum())
print(f"  recordings helped by the cue: {up} of {len(diff)} (hurt {down}); sign test p = {binomtest(up, up + down).pvalue:.2g}")
for cue in [0, 1]:
    print(f"  cue={cue}: " + ", ".join(f"{int(c)} ch {pct(w[(w.f0 == cue) & (w.channels == c)].correct.mean())}" for c in [4, 8, 16]))

print("\n== Table 1: GEE logistic model (grouped by listener, exchangeable) ==")
w["log2ch_c"] = w.log2ch - 3            # centre at 8 channels, so the cue term is the cue effect at 8 channels
gee = smf.gee("correct ~ f0 * log2ch_c + C(speaker)", groups="listener", data=w,
              family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
ci = gee.conf_int()
for name, label in [("f0", "Pitch cue (at 8 channels)"), ("log2ch_c", "Doubling channels (no cue)"),
                    ("f0:log2ch_c", "Cue x channels interaction"), ("C(speaker)[T.SPK2]", "Lower-pitched speaker")]:
    print(f"  {label:28s} OR {np.exp(gee.params[name]):.2f}  [{np.exp(ci.loc[name, 0]):.2f}, {np.exp(ci.loc[name, 1]):.2f}]  p = {gee.pvalues[name]:.2g}")
with_cue = gee.params["log2ch_c"] + gee.params["f0:log2ch_c"]
print(f"  doubling channels with the cue: OR {np.exp(with_cue):.2f}")

print("\n== Mixed model, crossed random intercepts for listener and recording (variational Bayes) ==")
w["rec_item"] = w.item_id + "_" + w.speaker
g = BinomialBayesMixedGLM.from_formula("correct ~ f0 * log2ch_c + C(speaker)",
                                       {"listener": "0 + C(listener)", "item": "0 + C(rec_item)"}, w).fit_vb()
for n, m, s in zip(g.model.exog_names, g.fe_mean, g.fe_sd):
    if n != "Intercept":
        print(f"  {n:20s} OR {np.exp(m):.2f}  approx. 95% CrI [{np.exp(m - 1.96*s):.2f}, {np.exp(m + 1.96*s):.2f}]")
print("  random-effect SDs (listener, item):", np.round(np.exp(g.vcp_mean), 2))

print("\n== Vocoded sentences ==")
s = main[(main.type == "sentence") & (main.processing == "vocoded")]
ps = s.groupby(["listener", "pitch_cue"]).correct.mean().unstack()
tt = ttest_rel(ps[True], ps[False])
print(f"  without cue {pct(s[~s.pitch_cue.astype(bool)].correct.mean())}, with cue {pct(s[s.pitch_cue.astype(bool)].correct.mean())}, "
      f"chance {pct(s.chance.mean())}; t({len(ps)-1}) = {tt.statistic:.2f}, p = {tt.pvalue:.2g}")

print("\n== Speakers (vocoded words) ==")
print((w.groupby(["speaker", "f0"]).correct.mean().unstack() * 100).round(1).to_string())

print("\n== Learning across the three vocoded word parts ==")
bl = w.groupby(["listener", "block", "f0"]).correct.mean().unstack()
bl["gain"] = bl[1] - bl[0]
acc = w.groupby(["listener", "block"]).correct.mean()
a1, a3 = acc.xs("words1", level=1), acc.xs("words3", level=1)
g1, g3 = bl.xs("words1", level=1).gain, bl.xs("words3", level=1).gain
print(f"  accuracy {pct(a1.mean())} -> {pct(a3.mean())} (p = {ttest_rel(a1, a3).pvalue:.2g}); "
      f"cue gain {100*g1.mean():.1f} -> {100*g3.mean():.1f} points (p = {ttest_rel(g1, g3).pvalue:.2g})")

print("\n== Sensitivity: cue odds ratio at 8 channels and interaction p ==")
def fit(df):
    m = smf.gee("correct ~ f0 * log2ch_c + C(speaker)", groups="listener", data=df,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    return np.exp(m.params["f0"]), m.pvalues["f0:log2ch_c"]
allw = d[(d.type == "word") & (d.processing == "vocoded")].copy()
allw["f0"] = allw.pitch_cue.astype(bool).astype(int); allw["log2ch_c"] = np.log2(allw.channels) - 3
hardest = main[(main.type == "word") & (main.processing == "clear")].groupby("set_id").correct.mean().idxmin()
variants = {
    "main analysis (13 listeners)": w,
    "excluded listener added (14)": allw,
    "without the in-person listener (L01)": w[w.listener != "L01"],
    "without listeners L10 and L13 (possible session problems)": w[~w.listener.isin(["L10", "L13"])],
    f"without the hardest word set ({hardest})": w[w.set_id != hardest],
    "without the three practice sets": w[~w.used_in_human_practice.astype(str).eq("True")],
}
for k, df in variants.items():
    orr, p = fit(df)
    extra = ""
    if "practice" in k:
        extra = f"  (cue {pct(df[df.f0 == 0].correct.mean())} -> {pct(df[df.f0 == 1].correct.mean())})"
    print(f"  {k:58s} OR {orr:.2f}, interaction p = {p:.2g}{extra}")
