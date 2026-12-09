# Diffusion world model and inverse dynamics, run 2

The second GPU run on 2026-12-08 used the same rented RTX 3080 Ti and the same 400-episode dataset as [baseline v1](../wm-baseline-v1/README.md). The dataset SHA-256 is identical: `c33f2514…77198b2`. The run tested three things suggested by recent papers:

1. A diffusion world model in the EDM recipe from DIAMOND (arXiv 2405.12399), with context-noise augmentation from GameNGen (arXiv 2408.14837). The aim was to fix the blur of the regression model.
2. Perceptual and sharpness metrics, so that blur shows up in the scores instead of being rewarded by SSIM.
3. An inverse dynamics model (IDM) that reads the keys and mouse from video, trained on increasing amounts of verified engine data.

Data, training and scoring took 33 minutes of GPU time, about **$0.10** at $0.179/hr.

## Findings

1. **The new metrics show the blur of v1.** Its predictions keep only 12 to 25% of the high-frequency detail of the engine frames, where 1.0 would be as sharp as the engine. At 0.1 s ahead, v1 is no better than copy-last-frame on LPIPS: 0.198 (95% CI 0.185 to 0.211) against 0.182. SSIM had ranked v1 far ahead at that horizon (0.836 against 0.663). From 0.5 s ahead v1 does beat copy-last on LPIPS (0.312 against 0.376). Its LPIPS also gets worse when its actions are shuffled, so it does follow the controls.
2. **The diffusion model in this run is a negative result.** It is about 3 to 4 times sharper than v1 (sharpness 0.40 to 0.51), but it is worse than both v1 and copy-last on every accuracy metric at every horizon. It draws plausible textures such as brick walls that are not in the scene, and its rollouts drift away from the scene. Shuffling its actions barely changes its output: LPIPS rises by +0.008 at 2.0 s, against +0.062 for v1. So it has not learned to follow the controls. This run does not show that diffusion is the wrong approach. It shows that this recipe, at this budget, does not beat the regression model. The causes and the next steps are listed under "Diffusion: why it likely failed".
3. **The inverse dynamics model reads common inputs almost perfectly, and its mouse accuracy grows with data.**
   - W and RUN reach F1 0.991.
   - Mouse dx R² rises from 0.35 to 0.57, and turn-direction accuracy from 87% to 93%, as training grows from 2 to 45 minutes of play.
   - The rare keys are hard: JUMP is in 1.9% of frames and scores F1 0.30, USE is in 1.2% and scores 0.53.
   - The bot never pressed A, S, D or CROUCH, so these cannot be measured on bot data. That gap is a direct argument for human gameplay data.

## World model scores on held-out levels

The scores cover 50 held-out levels and 407 windows. Each window starts from 4 real frames and rolls out open loop. Diffusion is sampled with 3 Euler steps and a fixed seed. "Action effect" is LPIPS with shuffled actions minus LPIPS with true actions; a larger value means the model depends more on the controls.

| Ahead | Model | SSIM | PSNR | LPIPS (95% CI) | Sharpness | Beats copy (SSIM) | Action effect on LPIPS |
|---|---|---|---|---|---|---|---|
| 0.1 s | Regression v1 | 0.836 | 28.11 dB | 0.198 (0.185 to 0.211) | 0.25 | 99% | +0.061 |
| 0.1 s | Diffusion (EDM) | 0.557 | 22.00 dB | 0.234 (0.221 to 0.248) | 0.43 | 24% | +0.045 |
| 0.1 s | Copy last frame | 0.663 | 22.57 dB | 0.182 | 1.00 | | |
| 0.5 s | Regression v1 | 0.739 | 24.41 dB | 0.312 (0.299 to 0.325) | 0.13 | 99% | +0.106 |
| 0.5 s | Diffusion (EDM) | 0.348 | 15.13 dB | 0.520 (0.507 to 0.533) | 0.40 | 10% | +0.033 |
| 0.5 s | Copy last frame | 0.507 | 19.20 dB | 0.376 | 1.00 | | |
| 1.0 s | Regression v1 | 0.663 | 22.53 dB | 0.363 (0.350 to 0.374) | 0.13 | 95% | +0.086 |
| 1.0 s | Diffusion (EDM) | 0.312 | 13.27 dB | 0.603 (0.593 to 0.611) | 0.48 | 10% | +0.014 |
| 1.0 s | Copy last frame | 0.461 | 18.53 dB | 0.421 | 1.00 | | |
| 2.0 s | Regression v1 | 0.584 | 20.93 dB | 0.425 (0.415 to 0.436) | 0.12 | 87% | +0.062 |
| 2.0 s | Diffusion (EDM) | 0.322 | 12.38 dB | 0.611 (0.596 to 0.624) | 0.51 | 20% | +0.008 |
| 2.0 s | Copy last frame | 0.422 | 17.98 dB | 0.464 | 1.00 | | |

![LPIPS by horizon](figures/lpips-by-horizon.svg)
![Sharpness by horizon](figures/sharp-by-horizon.svg)

The SSIM and PSNR curves are in [figures/ssim-by-horizon.svg](figures/ssim-by-horizon.svg) and [figures/psnr-by-horizon.svg](figures/psnr-by-horizon.svg). The sample sheets in `samples/regression-v1/` and `samples/diffusion/` are spread evenly across windows and were not picked by hand.

| Regression v1 | Diffusion (EDM) |
|---|---|
| ![](samples/regression-v1/sample-2.png) | ![](samples/diffusion/sample-2.png) |

### Diffusion: why it likely failed

These are hypotheses, not tested.

- **Training budget.** The model got 30,000 single-step updates in 31 minutes. DIAMOND trains its models for far longer, and the CS:GO model for days.
- **No rollout training.** The model never saw its own outputs while training, but it is rolled out for 20 steps at test time. The v1 regressor trains through 4-step rollouts.
- **Weak action signal.** The action vector is added to the noise embedding, and the near-zero action effect suggests the model learned to ignore it. Classifier-free guidance on the action, or giving the action a separate path into the network, are the usual fixes.
- **Sampler.** The sampler took 3 steps from sigma 5. The result with 10 steps is below.

**The 10-step sampler check rules out the sampler.** The same weights, sampled with 10 steps (`eval-diffusion-10-steps.json`), reach sharpness 0.89 to 0.96, almost as sharp as the engine. Accuracy does not improve: LPIPS is 0.238 at 0.1 s and 0.605 at 2.0 s, and the model beats copy-last on SSIM in only 4 to 12% of windows. More sampling steps add detail but not correctness, so the next attempt should change training, not sampling.

## Inverse dynamics

The IDM is a CNN with 1.98M parameters. It sees frames t-2 to t+2 at 128×72 and predicts the 9 key bits plus mouse dx and dy for frame t. Each row below is trained for 6,000 steps on a random subset of the training levels and scored on the same 50 held-out levels (3,491 frames).

| Training data | Levels | Frames | Key macro F1 | Exact key set | Mouse dx R2 | Turn direction |
|---|---|---|---|---|---|---|
| 2.0 min | 18 | 1214 | 0.677 | 95.7% | 0.346 | 86.8% |
| 6.0 min | 52 | 3628 | 0.765 | 96.4% | 0.471 | 92.3% |
| 17.5 min | 140 | 10486 | 0.765 | 96.9% | 0.527 | 93.5% |
| 44.8 min | 350 | 26890 | 0.704 | 96.5% | 0.574 | 93.3% |

Per key at 44.8 minutes, for the keys that appear in the test frames:

| Key | Share of test frames | F1 | Precision | Recall |
|---|---|---|---|---|
| W | 87.1% | 0.991 | 0.987 | 0.995 |
| RUN | 87.1% | 0.991 | 0.987 | 0.995 |
| JUMP | 1.9% | 0.299 | 0.591 | 0.200 |
| USE | 1.2% | 0.533 | 0.941 | 0.372 |

![IDM by data](figures/idm-data-curve.svg)

Macro F1 is the mean over only four keys, two of which are rare. It moves with the roughly 66 jump frames and 42 use frames in the test set, and it does not rise steadily with data. Every row also gets the same 6,000 steps, so the largest subset is the least trained per example. Mouse R² is the steadier signal. The paper "Pixels to Keys" (arXiv 2609.37907) reports the same rare-key weakness.

## Do the world models follow the controls? Actions read back by the IDM

This is a follow-up check on the same box, a few minutes after the main run. Each world model rolls out 20 frames from 4 real frames on the 50 held-out levels. The IDM above, trained on 45 minutes of play, then reads keys and mouse back from the predicted video, and these are compared with the commanded actions. That gives 7326 frames, 1574 of which have a turn. The same read on the engine's own frames is the ceiling, and on a frozen last frame the floor. This is the idea behind the GameWorld Score of Matrix-Game, but with an IDM trained and checked against verified engine labels.

| Video read by the IDM | Turn direction | Mouse dx R2 | W F1 | JUMP F1 | USE F1 |
|---|---|---|---|---|---|
| Engine frames (ceiling) | 92.6% | 0.618 | 0.990 | 0.102 | 0.488 |
| Regression v1 | 94.2% | 0.675 | 0.972 | 0.288 | 0.314 |
| Diffusion (EDM) | 66.2% | 0.035 | 0.939 | 0.000 | 0.017 |
| Copy last frame (floor) | 49.7% | -0.001 | 0.772 | 0.000 | 0.011 |

- **Regression v1 encodes the controls as well as the engine does.** Its turns read back the right way in 94.2% of frames, against 92.6% for the engine and 49.7% (chance) for a frozen frame. Its mouse R² (0.675) is even above the engine's (0.618). That does not mean v1 is better than the engine: its frames are a clean function of the action, without the bot's real-world noise, so the IDM reads them more easily. Read-back measures whether the action is visible in the video, not whether the video is right; it has to be used next to the accuracy scores above, never alone.
- **The diffusion model mostly ignores the mouse.** Turn direction reads back right in 66.2% of frames, and mouse R² is 0.035. This agrees with its near-zero action effect on LPIPS.
- **JUMP and USE are too rare to score reliably.** The IDM's F1 on them is low even on engine frames.

Script: `scripts/wm_ctrl.py`. Results: `control/regression-v1.json` and `control/diffusion.json`. The diffusion rollouts use 3 sampler steps with seed 3.

## Inverse dynamics trained longer

The rows in the IDM table above all got 6,000 steps, and macro F1 dropped on the largest subset. A follow-up run trained the IDM on all 350 training levels for 20,000 steps (251 s) and scored it on the same 50 held-out levels (`idm-long.json`, weights SHA-256 `68afbd1089b9354a025b1d553160a75c200bcd955d9fbc92cde9a2fc7de905df`, matched after download):

| IDM, 44.8 min of play | Key macro F1 | Exact key set | Mouse dx R2 | Turn direction | W | RUN | JUMP | USE |
|---|---|---|---|---|---|---|---|---|
| 6,000 steps | 0.704 | 96.5% | 0.574 | 93.3% | 0.991 | 0.991 | 0.299 | 0.533 |
| 20,000 steps | **0.929** | **98.5%** | **0.657** | **97.0%** | 0.995 | 0.995 | **0.837** | **0.889** |

So the drop came from under-training, not from the data. Given enough steps, the IDM reads the rare keys well: JUMP rises from 0.30 to 0.84 and USE from 0.53 to 0.89. The action read-back check above used the 6,000-step IDM. With this one, its rare-key columns would be more reliable.

## Provenance

| | SHA-256 |
|---|---|
| Dataset (400 episodes) | `c33f251408712ad02252de4ad829b5785a2bdd5127e1700d51f45d20977198b2` |
| Regression v1 weights | `063f5a09f3449bcd9c56800aeff4c1f346afe67e7a351717c86d2a9938265eb5` |
| Diffusion weights | `ede27dfe74b042dd612c8bd3125b405cf930e27182729ab4c37db73f5319c86e` |
| IDM weights | `ab40491eb5787079eba079fc3291a163a84bd20e610bc5c0f1be14aab3d06075` |

The weights hashes were computed on the GPU box and match the downloaded copies. The weights are kept out of git. `environment.txt` lists the hardware and library versions, `run.json` the stage times and cost, and `logs/` the training logs. To verify this folder, run `shasum -a 256 -c SHA256SUMS`.

## Reproduce

```bash
python scripts/wm_edm.py data/wm-bot data/wm-edm 30000
python scripts/wm_idm.py data/wm-bot data/wm-idm
python scripts/wm_eval.py data/wm-bot data/wm-edm data/wm-eval-edm
```

The scripts are `scripts/wm_edm.py` (diffusion), `wm_idm.py` (inverse dynamics), `wm_eval.py` (scoring with LPIPS and sharpness) and `wm_compare.py` (this folder).
