# Husband, Hoe or Vehicle? Yoruba tone through a cochlear implant simulation: data and code

A benchmark for asking whether a speech model hears **lexical tone**, not just words. In Yoruba,
*ọkọ́* (hoe), *ọkọ* (husband) and *ọkọ̀* (vehicle) differ only in tone. Each trial plays one
recording and asks the model to choose among written options that differ only in tone (the
**tone task**) or only in one consonant or vowel with the tones held fixed (the **segmental
control**). Every recording also comes in noise-vocoded versions that simulate a cochlear
implant, with and without an ideal pitch cue, and native-listener responses to the same
recordings are included as a human reference.

Forced choice between written options separates hearing from spelling: a model is scored on
which option it prefers for the audio, not on whether it writes tone marks.

> Status: anonymised for review. Paper: *Husband, Hoe or Vehicle? Yoruba Tone Through a
> Cochlear Implant, for Humans and Speech Models* (under review).

## Contents

| Folder | What it holds |
|---|---|
| `audio/core/` | 1,008 recordings: 72 items × 2 speakers × 7 conditions heard by human listeners |
| `audio/extended/` | 1,440 recordings: 10 further vocoder conditions, no human data |
| `metadata/items.csv` | 49 words and 23 sentences: text, English gloss, tone pattern, tone set |
| `metadata/recordings.csv` | one row per audio file: speaker, item, condition, channels, envelope cut-off, pitch cue, duration |
| `tasks/sets.csv` | 30 tone sets (19 word, 11 sentence) and 14 segmental sets |
| `tasks/trials.csv` | 3,434 trials: recording, option set, option texts, target |
| `human/trials.csv` | 6,776 anonymised responses from 14 native listeners (13 in the main analysis) |
| `human/listeners.csv` | age band, gender, headphones, test version, inclusion |
| `human/recording_accuracy.csv` | human accuracy per core recording |
| `baselines/option_scores.csv` | option scores from 8 models on all core trials |
| `code/` | `score_models.py` (run a model), `evaluate.py` (score it), `vocoder.py` and `make_stimuli.py` (regenerate or extend the conditions) |
| `analysis/` | scripts that reproduce the paper's human results, cue-benefit tests and figures |
| `listening_test/` | the browser-based listening test used with the human listeners (single HTML file with all audio) |
| `notebooks/` | the Kaggle notebooks as run for the paper: model scoring, segmental control, MMS fine-tuning |
| `results/finetune/` | fine-tuning setup and held-out character error rates (paper Table 6) |

## Quick start

```bash
pip install numpy pandas scipy soundfile        # evaluation only
python code/evaluate.py --scores baselines/option_scores.csv     # reproduce the paper's model results

pip install torch transformers openai-whisper   # to run models
python code/score_models.py --model mms --out scores_mms.csv
python code/score_models.py --model whisper:large-v3 --out scores_wl.csv
python code/evaluate.py --scores scores_mms.csv --permutations 2000
```

To test your own model, write one row per trial with `model`, `trial_id` and `option_scores`
(one number per option, `|`-separated, in the order of `option_item_ids` in `tasks/trials.csv`;
higher means preferred), then run `evaluate.py`. `--model random` gives a chance-level check.

## Reproducing the paper

```bash
pip install -r requirements.txt
python code/evaluate.py --scores baselines/option_scores.csv --permutations 2000   # model tables (Tables 2-5)
python analysis/human_analysis.py                    # Section 4.1 and Table 1
python analysis/cue_benefit_tests.py                 # cue benefit with CIs, words (Section 4.4)
python analysis/cue_benefit_tests.py --type sentence # the same for sentences
python analysis/figures.py                           # Figures 1 and 2
```

The notebooks in `notebooks/` regenerate `baselines/option_scores.csv` on a Kaggle GPU; they
expect the 16 kHz audio in a Kaggle dataset (any copy of `audio/core/` resampled to 16 kHz works).

## Tasks and conditions

**Tone task.** 2,448 trials, one per recording. Options are the members of the item's tone set
(2 or 3 options; chance 39% for words, 48% for sentences). Sets differ only in tone, for example
*ìlú / ìlù* (town / drum) or *Ìlú náà dára / Ìlù náà dára* (The town / drum is good).

**Segmental control.** 986 trials on 27 words. Options share the target's tones and differ in
one consonant (12 sets, e.g. *ìlú / ìrú*, *ọwọ̀ / ọkọ̀ / ọrọ̀*) or vowel (2 sets: *ọwọ́ / owó*,
*ọ̀wọ̀ / òwò*). Chance 48%. Every option is itself a recorded item.

**Conditions** (`condition` in `metadata/recordings.csv`):

| Code | Processing | Split |
|---|---|---|
| `clear` | unprocessed | core |
| `v4`, `v8`, `v16` | noise vocoder, 4 / 8 / 16 channels, 50 Hz envelope | core |
| `v4_cue`, `v8_cue`, `v16_cue` | the same + ideal pitch cue | core |
| `v32`, `v32_cue` | 32 channels, 50 Hz envelope, without / with cue | extended |
| `v{4,8,16,32}_e400[_cue]` | 400 Hz envelope (keeps some periodicity), without / with cue | extended |

Vocoder: bands from 100 to 8,000 Hz spaced along the cochlea (Greenwood function), 4th-order
Butterworth filters, envelopes by half-wave rectification and low-pass filtering, noise carriers
filtered into the same bands, output matched to the clear token's level. Pitch cue: a sine that
follows the speaker's voice pitch (pYIN, from the clear token), sounding only where the voice is
voiced, set 6 dB above the vocoder output in the 80 to 400 Hz range. `code/make_stimuli.py`
regenerates every file bit-for-bit from the clear recordings.

## Scoring

`evaluate.py` reports two scorings and a headline per model.

- **Raw:** the highest-scoring option is the answer. This is the human task.
- **Calibrated:** each option's mean score over the trials of its set (same model, task, speaker
  and condition) is subtracted before choosing. Speech models often prefer one spelling for every
  recording (82 to 94% of sets in our baselines; humans 3.6%), which hides what they hear.
  Calibration removes a constant preference but cannot lift a model that ignores the audio above
  chance. It can, however, produce below-chance accuracy from audio-dependent preferences that
  run against tone, so **report both, and rely on results that hold under both.**
- **Headline** (core split, words): tone accuracy on clear, vocoded and vocoded + cue speech; the
  **cue gain** (vocoded + cue minus vocoded); segment accuracy on vocoded speech; and the
  **segment–tone gap** in chance-normalised accuracy, (acc − chance) / (1 − chance).
- **Tests:** exact binomial tests against chance for raw accuracy; with `--permutations N`, a
  two-sided permutation test for calibrated accuracy (targets shuffled within set × speaker ×
  condition, because calibrated choices within a set are not independent).

## Baselines (core split, words, % correct, raw / calibrated)

| Model | Tone, clear | Tone, vocoded | Tone, vocoded + cue | Cue gain | Segments, vocoded |
|---|---|---|---|---|---|
| Human listeners (13) | 88 | 62 | 79 | +16 | — |
| Whisper small | 40 / 32 | 39 / 42 | 39 / 44 | 0 / +1 | 68 / 77 |
| Whisper medium | 43 / 48 | 38 / 41 | 36 / 42 | −2 / +1 | 63 / 85 |
| Whisper large-v3 | 42 / 44 | 39 / 41 | 39 / 40 | 0 / −1 | 55 / 68 |
| Ẹtí (Yoruba Whisper small fine-tune) | 44 / 60 | 40 / 44 | 41 / 49 | +1 / +5 | 75 / 93 |
| MMS-1B-all, Yoruba adapter | 53 / 61 | 36 / 29 | 38 / 26 | +2 / −3 | 55 / 68 |
| MMS, adapter fine-tuned on clean speech | 53 / 85 | 40 / 46 | 39 / 42 | 0 / −3 | 65 / 70 |
| MMS, adapter fine-tuned on vocoded speech | 53 / 76 | 47 / 51 | 46 / 52 | −1 / 0 | 87 / 94 |
| MMS, adapter fine-tuned on vocoded speech + cue | 55 / 83 | 48 / 58 | 50 / 57 | +2 / −1 | 89 / 98 |
| Chance | 39 | 39 | 39 | 0 | 48 |

The three fine-tuned MMS adapters were trained on OpenSLR 86 (no benchmark speakers or
recordings) processed with the same vocoder. Segment accuracy pools both cue conditions.

## Speakers and recording

Two adult native speakers of Standard Yoruba: `SPK1` (higher voice, median pitch about 247 Hz)
and `SPK2` (lower voice, about 129 Hz). Studio condenser microphone, quiet room, 48 kHz / 16 bit,
no processing; each item read three times in isolation and the middle token kept. Tokens were
trimmed, resampled to 22,050 Hz and normalised to −23 dBFS RMS. A native speaker checked every
item's spelling, tone marks and meaning. Words average 0.71 s (0.28 to 1.43), sentences 1.61 s.

## Human listeners

Fourteen adult native Yoruba speakers (age 18 to 28; reported here in 3-year bands) took the
test in 2026: twelve online with their own earphones after a headphone check, one in person
without headphones, one excluded from the main analysis for a reported hearing difficulty
(`included = False`). Each heard every word from both speakers in three of the six vocoded
conditions, all sentences in rotated conditions, and all unprocessed items last, chose from the
written options shown with English glosses (one replay allowed, no feedback after six practice
trials), and gave 484 responses. Practice used tone sets TW10, TW11 and TW16, with feedback
(`used_in_human_practice` in `tasks/sets.csv`). Response times are as recorded in the browser.
Listener codes (L01 to L14) are not linked to any identity; dates and exact ages are removed.
L01 took the in-person version, L06 is the excluded listener, and L10 and L13 are the two
listeners whose sessions showed possible quality problems (used in the sensitivity analyses).

## Intended use and limits

For evaluating whether speech models identify Yoruba lexical tone, how that survives spectral
degradation, and whether models can use pitch delivered separately; and for comparison with
human listeners. Not a clinical test: the vocoder simulates implant processing and the listeners
had normal hearing. Small by design: two speakers and 72 items, so results describe these
contrasts and voices, not Yoruba speech at large. Isolated words lack the context that helps
models trained on running speech. Do not train on the benchmark recordings if you report results
on it.

## Consent, licence and citation

Speakers agreed to public release of their recordings. Listeners were adults (18 or older) who
signed an informed consent form, and their responses are released anonymised. The study was not
reviewed by an institutional ethics committee.

Data (audio, metadata, responses, scores): **CC BY 4.0** (`LICENSE`).
Code (`code/`): **MIT** (`code/LICENSE`).

```
@inproceedings{anonymous2027husband,
  title  = {Husband, Hoe or Vehicle? Yoruba Tone Through a Cochlear Implant, for Humans and Speech Models},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```
