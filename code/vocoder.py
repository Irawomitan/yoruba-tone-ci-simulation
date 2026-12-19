"""
ci_vocoder.py — Cochlear-implant simulation (channel vocoder) for a
tonal-language speech study.

What it does
------------
Takes normal speech and processes it the way a cochlear implant does:
  1. Split the sound into N frequency bands (spaced like the cochlea).
  2. In each band, keep only the slow loudness pattern (the "envelope").
  3. Use each envelope to modulate noise in the same band, then add them up.
The result sounds robotic and whispery: that is roughly the information an
implant user's auditory nerve receives.

Experimental conditions (the parts that matter for TONE)
--------------------------------------------------------
  --env-cutoff 50   -> envelope smoothed heavily: almost no pitch information.
  --env-cutoff 400  -> envelope keeps fast fluctuations: weak pitch cues from
                       voice periodicity (like some implant strategies).
  --f0-cue          -> adds a low-frequency tone that follows the speaker's
                       pitch (simulates residual low-frequency hearing /
                       an explicit pitch-encoding strategy).

Usage
-----
  Single file:
    python ci_vocoder.py in.wav out.wav --channels 8
  Whole study (every word x every condition, plus a CSV manifest):
    python ci_vocoder.py --batch recordings/ stimuli/

Requirements:  pip install numpy scipy soundfile librosa
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

FS = 22050          # working sample rate (Hz)
LOW_HZ, HIGH_HZ = 100.0, 8000.0


# --------------------------------------------------------------------------
# Band edges spaced along the cochlea (Greenwood 1990 human map)
# --------------------------------------------------------------------------
def greenwood_edges(n_channels, low=LOW_HZ, high=HIGH_HZ):
    A, a, k = 165.4, 2.1, 0.88
    pos = lambda f: np.log10(f / A + k) / a          # Hz -> cochlear place
    freq = lambda x: A * (10 ** (a * x) - k)         # place -> Hz
    places = np.linspace(pos(low), pos(high), n_channels + 1)
    return freq(places)


def bandpass(x, lo, hi, fs, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def lowpass(x, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


# --------------------------------------------------------------------------
# Pitch (F0) cue: a low sine wave that follows the speaker's voice pitch
# --------------------------------------------------------------------------
def f0_cue(x, fs, level_db=-12.0):
    import librosa
    hop = 256
    f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=400, sr=fs, hop_length=hop)
    f0 = np.where(voiced, f0, 0.0)
    f0 = np.nan_to_num(f0)
    # stretch frame-level pitch to sample level
    t_frames = np.arange(len(f0)) * hop
    t = np.arange(len(x))
    f0_s = np.interp(t, t_frames, f0)
    amp = (f0_s > 0).astype(float)
    amp = lowpass(amp, 30, fs, order=2).clip(0, 1)   # smooth on/offsets
    phase = 2 * np.pi * np.cumsum(f0_s) / fs
    cue = amp * np.sin(phase)
    return cue * rms(x) * 10 ** (level_db / 20) / (rms(cue) + 1e-12)


# --------------------------------------------------------------------------
# The vocoder
# --------------------------------------------------------------------------
def vocode(x, fs, n_channels=8, env_cutoff=50.0, carrier="noise",
           add_f0=False, seed=0):
    rng = np.random.default_rng(seed)
    edges = greenwood_edges(n_channels)
    out = np.zeros_like(x)
    t = np.arange(len(x)) / fs
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = bandpass(x, lo, hi, fs)
        env = lowpass(np.maximum(band, 0), min(env_cutoff, (hi - lo)), fs)
        env = np.maximum(env, 0)
        if carrier == "noise":
            c = bandpass(rng.standard_normal(len(x)), lo, hi, fs)
        else:  # sine at the band's centre frequency
            c = np.sin(2 * np.pi * np.sqrt(lo * hi) * t)
        y = bandpass(env * c, lo, hi, fs)          # keep output in-band
        out += y * rms(band) / (rms(y) + 1e-12)    # match band level
    if add_f0:
        out += f0_cue(x, fs)
    out *= rms(x) / (rms(out) + 1e-12)             # match overall level
    peak = np.max(np.abs(out))
    return out / peak * 0.95 if peak > 0.95 else out


def load(path):
    import librosa
    x, _ = librosa.load(path, sr=FS, mono=True)
    return x


# --------------------------------------------------------------------------
# Batch mode: build the full stimulus set for the experiment
# --------------------------------------------------------------------------
CONDITIONS = {
    "channels": [4, 8, 16, 32],
    "env_cutoff": [50, 400],
    "f0_cue": [False, True],
}


def batch(in_dir, out_dir):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files found in {in_dir}")
    rows = []
    for f in files:
        x = load(f)
        sf.write(out_dir / f"{f.stem}__unprocessed.wav", x, FS)
        rows.append([f.stem, "unprocessed", "", "", "", f"{f.stem}__unprocessed.wav"])
        for ch, cut, f0 in itertools.product(*CONDITIONS.values()):
            name = f"{f.stem}__ch{ch}_env{cut}_{'f0' if f0 else 'nof0'}.wav"
            y = vocode(x, FS, ch, cut, add_f0=f0)
            sf.write(out_dir / name, y, FS)
            rows.append([f.stem, "vocoded", ch, cut, int(f0), name])
        print(f"done: {f.name}")
    with open(out_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word_id", "type", "channels", "env_cutoff_hz", "f0_cue", "file"])
        w.writerows(rows)
    print(f"\n{len(rows)} stimulus files + manifest.csv written to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Cochlear-implant simulation vocoder")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--batch", action="store_true", help="process a whole folder")
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--env-cutoff", type=float, default=50.0)
    p.add_argument("--carrier", choices=["noise", "sine"], default="noise")
    p.add_argument("--f0-cue", action="store_true")
    a = p.parse_args()
    if a.batch:
        batch(a.input, a.output)
    else:
        y = vocode(load(a.input), FS, a.channels, a.env_cutoff, a.carrier, a.f0_cue)
        sf.write(a.output, y, FS)
        print(f"wrote {a.output}")
