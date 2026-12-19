"""Draw the paper's two figures from the released data.

Usage:  python analysis/figures.py      (writes fig1_channels.pdf and fig2_cue.pdf)
Needs:  pip install numpy pandas matplotlib
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, GREY, LIGHT, INK = "#2563C9", "#8A8F98", "#C9CCD1", "#222"

t = pd.read_csv("human/trials.csv"); rec = pd.read_csv("metadata/recordings.csv"); sets = pd.read_csv("tasks/sets.csv")
d = t.merge(rec, on="recording_id").merge(sets[["set_id", "n_options"]], on="set_id")
d = d[d.included & (d.type == "word")]
w = d[d.processing == "vocoded"]
chance = 100 * (1 / w.n_options).mean()
clear = 100 * d[d.processing == "clear"].correct.mean()

# Figure 1: listeners by channels, with and without the cue (mean of listeners +- 1 SE)
p = w.groupby(["listener", "pitch_cue", "channels"]).correct.mean().reset_index()
s = p.groupby(["pitch_cue", "channels"]).correct.agg(["mean", "std", "count"]).reset_index()
s["se"] = s["std"] / np.sqrt(s["count"])
fig, ax = plt.subplots(figsize=(3.3, 2.2))
for cue, col, lab in [(False, GREY, "Vocoded, no cue"), (True, BLUE, "Vocoded + pitch cue")]:
    r = s[s.pitch_cue == cue]
    ax.errorbar(r.channels, 100 * r["mean"], yerr=100 * r.se, color=col, lw=2, marker="o", ms=5, capsize=2, elinewidth=1)
    ax.text(17.5, 100 * r["mean"].iloc[-1], lab, color=INK, va="center", fontsize=7.5)
for y, lab in [(clear, f"Unprocessed ({clear:.0f}%)"), (chance, f"Chance ({chance:.0f}%)")]:
    ax.axhline(y, color="#999", lw=0.8, ls=(0, (3, 3))); ax.text(3.7, y + 1.5, lab, color="#555", fontsize=7)
ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16]); ax.set_xticklabels(["4", "8", "16"]); ax.set_xlim(3.6, 40)
ax.set_ylim(30, 95); ax.set_ylabel("Words identified (%)"); ax.set_xlabel("Vocoder channels"); ax.spines["bottom"].set_bounds(4, 16)
fig.tight_layout(pad=0.3); fig.savefig("fig1_channels.pdf")

# Figure 2: tone identification for listeners and three models (raw scoring)
sc = pd.read_csv("baselines/option_scores.csv").merge(pd.read_csv("tasks/trials.csv")[["trial_id", "target_item_id"]], on="trial_id")
sc = sc.merge(rec[["recording_id", "type", "processing", "pitch_cue", "split"]], on="recording_id")
sc = sc[(sc.task == "tone") & (sc.type == "word") & (sc.split == "core")]
sc["correct"] = [int(o.split("|")[int(np.argmax(np.array(v.split("|"), float)))] == tgt)
                 for o, v, tgt in zip(sc.option_item_ids, sc.option_scores, sc.target_item_id)]
cond = lambda df: [100 * df[df.processing == "clear"].correct.mean(),
                   100 * df[(df.processing == "vocoded") & ~df.pitch_cue].correct.mean(),
                   100 * df[(df.processing == "vocoded") & df.pitch_cue].correct.mean()]
groups = [("Human\nlisteners", cond(d))]
for key, lab in [("mms-1b-all + yor adapter", "MMS\nreleased"),
                 ("mms-1b-all, adapter fine-tuned on vocoded speech + pitch cue (this work)", "MMS fine-tuned\nwith the cue"),
                 ("whisper-large-v3", "Whisper\nlarge-v3")]:
    groups.append((lab, cond(sc[sc.model == key])))
conds = [("Clear speech", LIGHT), ("Vocoded, no cue", GREY), ("Vocoded + pitch cue", BLUE)]
fig, ax = plt.subplots(figsize=(3.3, 2.3)); bw = 0.26
for gi, (g, vals) in enumerate(groups):
    for ci, ((c, col), v) in enumerate(zip(conds, vals)):
        x = gi + (ci - 1) * (bw + 0.03); ax.bar(x, v, bw, color=col, edgecolor="white", linewidth=0.5)
        ax.text(x, max(v, chance) + 1.5, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
ax.axhline(chance, color="#777", lw=0.8, ls=(0, (3, 3))); ax.set_xlim(-1.05, 3.5)
ax.text(-1.0, chance + 1.5, "chance", fontsize=6.5, color="#555")
ax.set_xticks(range(4)); ax.set_xticklabels([g for g, _ in groups], fontsize=7); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 100); ax.set_ylabel("Tone identification, words (%)"); ax.set_yticks([0, 25, 50, 75, 100])
ax.legend(handles=[Patch(color=c, label=l) for l, c in conds], fontsize=6.5, frameon=False, ncol=3,
          loc="upper center", bbox_to_anchor=(0.5, 1.12), handlelength=1, columnspacing=1)
fig.tight_layout(pad=0.3); fig.savefig("fig2_cue.pdf")
print("wrote fig1_channels.pdf and fig2_cue.pdf")
