# Notebooks (as run for the paper, on Kaggle with a GPU)

| Notebook | What it does | Output |
|---|---|---|
| `yoruba_machine_listeners.ipynb` | Scores Whisper small/medium/large-v3, the Yoruba Whisper fine-tune and MMS on the tone test | per-model option scores |
| `yoruba_segmental_control.ipynb` | Scores the same recordings on the segmental control sets | segmental option scores |
| `yoruba_finetune_vocoded.ipynb` | Fine-tunes the MMS Yoruba adapter on OpenSLR 86 processed with the study vocoder (clean, vocoded, vocoded + cue), then scores each version | option scores, `results/finetune/` |

All option scores are collected in `baselines/option_scores.csv`. To score a new model without
Kaggle, use `code/score_models.py`.
