#!/usr/bin/env python3
"""Run a speech model on the benchmark and write option scores for evaluate.py.

For each trial, the model scores every written option given the audio:
  mms         Meta MMS (CTC) with a language adapter: CTC log-likelihood of the option text
  whisper:S   openai-whisper size S (small, medium, large-v3, ...): log-probability of the
              option text after a Yoruba transcription prompt
  hf-whisper:REPO   a Hugging Face Whisper checkpoint (e.g. a Yoruba fine-tune), same scoring
  random      random scores (a chance-level sanity check; needs no downloads)

Examples:
  python code/score_models.py --model mms --out scores_mms.csv
  python code/score_models.py --model whisper:large-v3 --split core --out scores_wl.csv
  python code/evaluate.py --scores scores_mms.csv

Audio is read from audio/ (22,050 Hz) and resampled to 16 kHz with a polyphase filter.
The published baselines were scored the same way.
"""
import argparse, os, re, sys, time, unicodedata, wave
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUNCT = re.compile(r"[.,!?;:\"“”'’]")


def load16k(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if sr != 16000:
        from math import gcd
        g = gcd(16000, sr)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def mms_scorer(repo="facebook/mms-1b-all", lang="yor", device="cpu"):
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    proc = AutoProcessor.from_pretrained(repo, target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(repo, target_lang=lang, ignore_mismatched_sizes=True)
    model.load_adapter(lang)
    model.to(device).eval()
    tok = proc.tokenizer

    def enc(t, form):
        return tok(unicodedata.normalize(form, PUNCT.sub("", t).lower()).strip()).input_ids

    @torch.no_grad()
    def score(audio, options):
        x = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(device)
        lp = torch.log_softmax(model(x).logits[0].float(), -1)
        forms = {f: [enc(o, f) for o in options] for f in ("NFC", "NFD")}
        form = min(forms, key=lambda f: sum(i.count(tok.unk_token_id) for i in forms[f]))
        out = []
        for ids in forms[form]:
            nll = torch.nn.functional.ctc_loss(lp.unsqueeze(1), torch.tensor([ids], device=device),
                                               torch.tensor([lp.shape[0]]), torch.tensor([len(ids)]),
                                               blank=tok.pad_token_id, reduction="sum", zero_infinity=True)
            out.append(-float(nll))
        return out
    return score


def whisper_scorer(size, device="cpu"):
    import torch, whisper
    model = whisper.load_model(size, device=device).eval()
    tok = whisper.tokenizer.get_tokenizer(model.is_multilingual, language="yo", task="transcribe")
    prefix = list(tok.sot_sequence_including_notimestamps)
    dtype = next(model.parameters()).dtype

    @torch.no_grad()
    def score(audio, options):
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio), n_mels=model.dims.n_mels).to(device)
        feats = model.embed_audio(mel.unsqueeze(0).to(dtype))
        out = []
        for o in options:
            ids = tok.encode(" " + o) + [tok.eot]
            seq = prefix + ids
            lp = torch.log_softmax(model.logits(torch.tensor([seq[:-1]], device=device), feats)[0].float(), -1)
            pos = torch.arange(len(prefix) - 1, len(seq) - 1, device=device)
            out.append(float(lp[pos, torch.tensor(ids, device=device)].sum()))
        return out
    return score


def hf_whisper_scorer(repo, device="cpu"):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    proc = AutoProcessor.from_pretrained(repo)
    model = WhisperForConditionalGeneration.from_pretrained(repo).to(device).eval()
    tok = proc.tokenizer
    try:
        tok.set_prefix_tokens(language="yoruba", task="transcribe", predict_timestamps=False)
    except Exception:
        pass
    prefix = list(getattr(tok, "prefix_tokens", [model.config.decoder_start_token_id]))

    @torch.no_grad()
    def score(audio, options):
        f = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        enc = model.model.encoder(f).last_hidden_state
        out = []
        for o in options:
            ids = tok(o, add_special_tokens=False).input_ids + [tok.eos_token_id]
            seq = prefix + ids
            lp = torch.log_softmax(model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([seq[:-1]], device=device)).logits[0].float(), -1)
            pos = torch.arange(len(prefix) - 1, len(seq) - 1, device=device)
            out.append(float(lp[pos, torch.tensor(ids, device=device)].sum()))
        return out
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None, help="model name written to the output (default: --model)")
    ap.add_argument("--split", default="core", choices=["core", "extended", "all"])
    ap.add_argument("--task", default="all", choices=["tone", "segmental", "all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    if a.model == "mms":
        score = mms_scorer(device=device)
    elif a.model.startswith("whisper:"):
        score = whisper_scorer(a.model.split(":", 1)[1], device)
    elif a.model.startswith("hf-whisper:"):
        score = hf_whisper_scorer(a.model.split(":", 1)[1], device)
    elif a.model == "random":
        rng = np.random.default_rng(0)
        score = lambda audio, options: list(rng.normal(size=len(options)))
    else:
        sys.exit("unknown --model")
    trials = pd.read_csv(os.path.join(ROOT, "tasks", "trials.csv"))
    rec = pd.read_csv(os.path.join(ROOT, "metadata", "recordings.csv")).set_index("recording_id")
    if a.split != "all":
        trials = trials[trials.split == a.split]
    if a.task != "all":
        trials = trials[trials.task == a.task]
    rows, cache, t0 = [], {}, time.time()
    for k, r in enumerate(trials.itertuples(), 1):
        if r.recording_id not in cache:
            cache = {r.recording_id: load16k(os.path.join(ROOT, rec.loc[r.recording_id, "file"]))}
        sc = score(cache[r.recording_id], r.option_texts.split("|"))
        rows.append({"model": a.name or a.model, "trial_id": r.trial_id, "option_scores": "|".join(f"{v:.4f}" for v in sc)})
        if k % 200 == 0:
            print(f"{k}/{len(trials)}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {len(rows)} trials to {a.out}")


if __name__ == "__main__":
    main()
