#!/usr/bin/env python3
"""Regenerate every processed condition from the clear recordings, with the exact recipe
used for the benchmark: noise vocoder (vocoder.py), optional ideal pitch cue set 6 dB above
the vocoder output in 80-400 Hz, level matched to the clear token, peaks limited.
Useful for making new conditions (other channel numbers, envelope cut-offs, cue levels).

  python code/make_stimuli.py --out regenerated/ [--channels 4 8 16 32] [--env 50 400] [--cue-db 6]
"""
import argparse, os, sys
import numpy as np, pandas as pd, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vocoder import vocode, f0_cue, FS, rms, bandpass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--channels", type=int, nargs="+", default=[4, 8, 16, 32])
ap.add_argument("--env", type=int, nargs="+", default=[50, 400])
ap.add_argument("--cue-db", type=float, default=6.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rec = pd.read_csv(os.path.join(ROOT, "metadata", "recordings.csv"))
for r in rec[rec.condition == "clear"].itertuples():
    x, sr = sf.read(os.path.join(ROOT, r.file))
    assert sr == FS
    cue = f0_cue(x, FS)
    for ch in a.channels:
        for env in a.env:
            y0 = vocode(x, FS, ch, env, add_f0=False)
            g = rms(bandpass(y0, 80, 400, FS)) / (rms(bandpass(cue, 80, 400, FS)) + 1e-12) * 10 ** (a.cue_db / 20)
            for use in (False, True):
                y = y0 + cue * g if use else y0
                y = y * rms(x) / (rms(y) + 1e-12)
                pk = np.max(np.abs(y)); y = y * 0.95 / pk if pk > 0.95 else y
                code = f"v{ch}" + ("" if env == 50 else f"_e{env}") + ("_cue" if use else "")
                sf.write(os.path.join(a.out, f"{r.speaker}_{r.item_id}_{code}.wav"), y, FS, subtype="PCM_16")
    print(r.recording_id, flush=True)
