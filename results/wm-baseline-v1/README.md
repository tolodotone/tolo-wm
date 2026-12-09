# Tolo world model baseline v1

An action-conditioned next-frame model trained only on Tolo engine data, scored on levels it never saw. This is the first full GPU run of the pipeline: data generation, training and evaluation all ran unattended on a rented RTX 3080 Ti on 2026-12-08.

## Result in one line

On 50 held-out levels, the model's SSIM is higher than the copy-last-frame baseline in **99% of clips at 0.5 s ahead** and **87% at 2.0 s ahead**. Every gap has a 95% confidence interval well above zero. When the model is given another clip's actions instead of the real ones, its SSIM drops by 0.09 to 0.15, so its predictions depend on the controls.

![SSIM by horizon](figures/ssim-by-horizon.svg)

## Scores on held-out levels

The scores below come from 407 windows across 50 held-out levels, at 128×72 and 10 fps, with 4 real context frames followed by an open-loop rollout.

| Ahead | Model SSIM (95% CI) | Copy-last SSIM | Shuffled actions SSIM | Gain over copy (95% CI) | Beats copy | Model PSNR | Copy PSNR |
|---|---|---|---|---|---|---|---|
| 0.1 s | 0.836 (0.825 to 0.846) | 0.663 | 0.749 | +0.173 (+0.166 to +0.182) | 99% | 28.11 dB | 22.57 dB |
| 0.5 s | 0.739 (0.728 to 0.751) | 0.507 | 0.586 | +0.232 (+0.222 to +0.244) | 99% | 24.41 dB | 19.20 dB |
| 1.0 s | 0.663 (0.648 to 0.679) | 0.461 | 0.531 | +0.201 (+0.189 to +0.216) | 95% | 22.53 dB | 18.53 dB |
| 2.0 s | 0.584 (0.571 to 0.599) | 0.422 | 0.491 | +0.162 (+0.145 to +0.181) | 87% | 20.93 dB | 17.98 dB |

| Action dependence: SSIM with true actions minus SSIM with shuffled actions | 0.1 s | 0.5 s | 1.0 s | 2.0 s |
|---|---|---|---|---|
| Mean (95% CI) | +0.087 (+0.076 to +0.101) | +0.153 (+0.141 to +0.166) | +0.132 (+0.120 to +0.146) | +0.093 (+0.078 to +0.107) |

![PSNR by horizon](figures/psnr-by-horizon.svg)

### How it was scored

- **Held-out split:** a level is held out when `crc32(id) % 100 < 15`. The rule is fixed and does not depend on file order. `dataset.json` records `split_check: true`, which confirms that no held-out level appears in training.
- **Rollout:** the model starts from 4 real frames and then feeds back its own predictions for 20 steps. It never sees a real frame after the start, which is how Arena scores world models.
- **Copy last:** repeats the last real frame. A model that has not learned motion scores close to this.
- **Shuffled actions:** the same model and context, given the action sequence from a clip of a different level. This tests whether the actions change the prediction.
- **Confidence intervals:** 2000 bootstrap resamples of whole levels. All windows from one level are resampled together, so the intervals are not narrowed by counting near-duplicate windows as independent.
- **Beats copy:** the share of windows where the model's SSIM is higher than copy-last's at that step.

## Samples

Each sheet shows, top to bottom, the engine's real frames, the model's prediction and copy-last, at 0.1, 0.5, 1.0 and 2.0 s ahead. The sheets are spread evenly across the evaluation windows and were not chosen by hand. The GIFs play the engine (left) and the model (right) side by side for 2 s.

| | |
|---|---|
| ![](samples/sample-1.png) | ![](samples/sample-2.png) |
| ![](samples/sample-3.png) | ![](samples/sample-4.png) |
| ![](samples/sample-5.png) | ![](samples/sample-6.png) |

The model follows camera turns and forward motion: walls and floor lines move as they do in the engine. Fine texture blurs out after about 1 s, and new geometry entering the view is not invented with detail.

## Data

| | |
|---|---|
| Episodes | 400 (350 train, 50 held out) |
| Frames | 30,581 at 320×180, 10 fps, downscaled to 128×72 for this model |
| Source | Solver bot runs on generated levels that the bot cleared, sim `sim-1.0` |
| Level sizes | 142 small, 135 medium, 123 large |
| Themes | night 107, foundry 100, garden 97, workshop 96 |
| Bot difficulty | 159 easy, 240 medium, 1 hard |
| Integrity | Every frame's sim tick and state hash were checked against a second sim running the same inputs, and an episode with any mismatch was dropped |
| Dataset SHA-256 | `c33f251408712ad02252de4ad829b5785a2bdd5127e1700d51f45d20977198b2` (hash of the sorted per-file hash list) |

No third-party scans or assets with unclear licences are in these frames. Every level is procedurally generated, and `meta.json` in each episode holds the full level and the generator seed, so any episode can be rebuilt exactly.

## Model and training

| | |
|---|---|
| Architecture | U-Net, 3.94M parameters, FiLM action conditioning in every residual block, predicts a change from the last frame |
| Input | last 4 frames + 11-dim action (9 key bits, mouse dx/dy) |
| Loss | L1 + 0.5 × (1 − SSIM) over a 4-step training rollout |
| Optimiser | AdamW, OneCycle to 1e-3, 20,000 steps, batch 24, seed 7 |
| Training time | 54 min 25 s on one RTX 3080 Ti |
| Weights SHA-256 | `063f5a09f3449bcd9c56800aeff4c1f346afe67e7a351717c86d2a9938265eb5` (15 MB, kept out of git) |

![Training loss](figures/training-loss.svg)

## Run and cost

| Stage (UTC, 2026-12-08) | |
|---|---|
| 07:13:38 | setup, 32 CPUs, 16 data workers |
| 07:13:57 to 07:26:57 | 400 episodes rendered and verified (13 min) |
| 07:26:57 to 08:21:45 | training (55 min) |
| 08:23 | evaluation and environment capture |

The setup-to-done run took 68 minutes, about **$0.20** at the instance's $0.179/hr. That does not include the time the instance was rented before or after the run. Details are in `run.json` and `environment.txt`: Threadripper PRO 3955WX, 125 GB RAM, Python 3.12.16, torch 2.14.1+cu132, Node 22.

## Limits

- The data comes from the solver bot, not from human play. Bot movement is more regular than human movement.
- The model was trained and scored at 128×72 over 2 s. The Arena world model track asks for 320×180 over 8 s, so these numbers are not Arena scores.
- Only SSIM and PSNR are reported. There are no perceptual or 3D-consistency metrics yet.
- These are results from one training seed. The confidence intervals cover variation across levels, not variation between training runs.
- Predictions blur over time, which is typical of a model trained on a regression loss at this size.

## Reproduce

The engine that renders the episodes is not public. With the dataset in `data/wm-bot`, the model is trained and scored with:

```bash
python scripts/wm_train.py data/wm-bot data/wm-model 20000
python scripts/wm_eval.py data/wm-bot data/wm-model data/wm-eval
```

To verify this folder: `shasum -a 256 -c SHA256SUMS`.

## Files

| File | What it is |
|---|---|
| `eval.json` | full evaluation: every horizon 1 to 20 for the model, copy-last and shuffled actions, plus the held-out level ids |
| `train-results.json` | scores that the training script logged at the end of training |
| `dataset.json` | dataset counts and the split check |
| `run.json` | stage times and cost |
| `environment.txt` | hardware, library versions and the dataset and weights hashes, as recorded on the GPU box |
| `train.log` | the training log, with loss every 250 steps |
| `results-table.md` | the score table above, generated from `eval.json` |
| `figures/`, `samples/` | the charts and the evaluation samples |
| `SHA256SUMS` | checksums of every file above |
