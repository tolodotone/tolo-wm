# Tolo world model bench

Scoring code, baselines and results for action-conditioned world models on frames from [Tolo](https://play.tolo.one), a browser game with a deterministic engine. Each frame has exact ground truth from the engine, so a predicted video can be checked against what really happens.

The hosted version is the world model track of [Tolo Arena](https://play.tolo.one/arena). There a model gets 16 context frames and 8 s of future actions at 320x180, and is scored on held-out levels drawn fresh for every run.

## Results so far

All numbers are on 50 held-out levels at 128x72 and 10 fps, with an open-loop rollout after real context frames. Lower LPIPS is better. "Copy last" repeats the last real frame.

| Model | Params | LPIPS at 0.5 s | LPIPS at 2 s | Turns read back right |
|---|---|---|---|---|
| Copy last frame | 0 | 0.376 | 0.464 | 50% (chance) |
| Regression v1, 3 seeds | 3.9M | 0.312 to 0.319 | 0.413 to 0.425 | 94 to 95% |
| Diffusion v2, own-frame training | 4.0M | 0.374 | 0.440 | 65 to 70% |
| Matrix-Game 2.0, zero-shot | 1.8B | 0.367 | 0.500 | not measured |

Matrix-Game 2.0 was scored on 148 of the windows, where copy-last gets 0.370 and 0.459.

What we learned:

- SSIM alone ranks a blurry model far ahead. LPIPS and a sharpness score show the blur.
- The regression model follows the controls: give it another clip's actions and it gets worse at every horizon.
- The diffusion model is sharp but mostly ignores the mouse. "Turns read back right" runs an inverse dynamics model on the predicted video and checks the turn direction against the real input.
- An open 1.8B world model, zero-shot, is no better than copy-last from 1 s on.

Full reports, with tables, charts, samples and checksums:

- [Run 1: regression baseline](results/wm-baseline-v1/README.md)
- [Run 2: diffusion, perceptual metrics, inverse dynamics](results/wm-diffusion-idm-v1/README.md)
- [Run 3: A100 night run and Matrix-Game 2.0](results/wm-night-v1/README.md)

## Speedrun

One open challenge: a model that is sharp, follows the controls and beats copy-last at 2s ahead, then the smallest such model. Rules and the current table are in [SPEEDRUN.md](SPEEDRUN.md). Live page: [tolo.one/speedrun](https://tolo.one/speedrun).

## Scripts

| Script | What it does |
|---|---|
| `scripts/wm_train.py` | Trains the regression next-frame model |
| `scripts/wm_edm.py` | Trains the diffusion next-frame model (EDM recipe) |
| `scripts/wm_idm.py` | Trains an inverse dynamics model that reads keys and mouse from video |
| `scripts/wm_eval.py` | Scores a model on the held-out split: SSIM, PSNR, LPIPS, sharpness, shuffled actions |
| `scripts/wm_ctrl.py` | Reads actions back from a model's predicted video with the IDM |
| `scripts/speedrun.py` | Scores any model against the speedrun bar, given a `predict()` function |
| `scripts/wm_score_npy.py` | Scores rollouts saved as `.npy` from any other model |
| `scripts/wm_mg2.py` | Runs Matrix-Game 2.0 on our windows |
| `scripts/wm_compare.py`, `scripts/wm_report.py` | Build the result folders |

```bash
pip install -r requirements.txt
WM_SMALL=1 python scripts/wm_train.py sample data/wm-model 200
python scripts/wm_eval.py sample data/wm-model data/wm-eval
```

`sample/` holds eight episodes, five for training and three held out, so the scripts run end to end on a laptop. `WM_SMALL=1` trains at 64x36. Real runs need the full dataset and a GPU.

## Data

The format is in [docs/data-format.md](docs/data-format.md). The full dataset is on Hugging Face under CC BY 4.0: [tolo-one/tolo-wm-episodes](https://huggingface.co/datasets/tolo-one/tolo-wm-episodes), 1,877 episodes and 158,457 frames (about 4.4 hours at 10 fps) across rooms, sea, sky and forest. Baseline weights are at [tolo-one/tolo-wm-baselines](https://huggingface.co/tolo-one/tolo-wm-baselines). The levels behind official Arena scores stay private, so they stay held out.

## License

Code is MIT. The sample episodes and result files are CC BY 4.0. The scenes use CC0 assets from Poly Haven, ambientCG and Quaternius.
