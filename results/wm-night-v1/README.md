# Night run on an A100, scored afterwards on a laptop

On 2026-12-08 we rented one vast.ai box (instance 64752497) with an NVIDIA A100-SXM4-80GB and 128 CPU cores (AMD EPYC 7513). The run went from 11:26 to 15:48 UTC. The CPUs rendered more episodes. The GPU trained the next world models and ran Matrix-Game 2.0 on our data.

The GPU work finished by 14:17 UTC. After that the GPU sat idle while the CPUs kept rendering explorer episodes. We stopped the run by hand at 15:48 UTC, before its IDM sweep, its four-world model, its scoring and its cross-world scoring stages. Matrix-Game 2.0 was scored on the box. The four models trained in this run were scored afterwards on a Mac CPU with the same scripts, the same 50 held-out levels and the same 407 windows as [run 2](../wm-diffusion-idm-v1/README.md).

## Findings

1. **Diffusion v2 is a large step up from the diffusion model of run 2.** At 0.5 s, LPIPS fell from 0.520 to 0.374 to 0.391, and PSNR rose from 15.1 dB to about 21.1 dB. v2 changed several things at once (action planes, predicting the change from the last frame, 60,000 steps at batch 64 instead of 30,000 at batch 32), so this run does not say which one helped.
2. **With own-frame training, diffusion v2 now beats copy-last-frame on LPIPS at 2 s.** It scores 0.440 (95% CI 0.425 to 0.450), against 0.464 for copy-last, and from 1 s on it keeps about 4 to 8 times the sharpness of regression v1.
3. **Regression v1 is still the most accurate model at every horizon.** At 2 s its LPIPS is 0.413 to 0.425. It also still follows the controls far better.
4. **The diffusion models still mostly ignore the mouse.** Read back by the IDM, their turns go the right way in 65 to 70% of frames, against 94 to 95% for v1 and 50% (chance) for a frozen frame. With own-frame training the action effect on LPIPS at 2 s is only +0.008. The sharpness gain came with weaker control.
5. **Regression v1 is reproducible across seeds.** Seeds 11 and 23 land within the confidence interval of run 1 at every horizon.
6. **Matrix-Game 2.0, zero-shot, is no better than copy-last on our frames.** It does react to our actions a little. Details are in the section below.

## What finished

| Stage | Output | Ended (UTC) | Notes |
|---|---|---|---|
| Matrix-Game 2.0 on held-out windows | `wm-mg2`, `eval-mg2` | 13:19 | 148 windows on 45 levels. Scores are below. |
| Regression v1, seed 11 | `v1-seed11/model.pt` | 13:30 | 20,000 steps on 350 episodes, 7,415 s |
| Regression v1, seed 23 | `v1-seed23/model.pt` | 13:29 | 20,000 steps on 350 episodes, 7,351 s |
| Diffusion v2 (EDM, action planes, delta) | `edm-v2/model.pt` | 14:05 | 60,000 steps, batch 64, context noise 0.3, 9,513 s |
| Diffusion v2 with own-frame training 0.5 | `edm-v2-self/model.pt` | 14:17 | Same as above with `self` 0.5, 10,257 s |
| More bot episodes | `wm-more` | about 11:55 | 816 complete episodes |
| Explorer episodes, room | `ex-room` | about 12:28 | 264 complete episodes |
| Explorer episodes, sea | `ex-sea` | about 13:44 | 205 complete episodes |
| Explorer episodes, sky | `ex-sky` | about 15:01 | 117 complete episodes |
| Explorer episodes, forest | `ex-forest` | stopped | 75 complete episodes |

The two v1 seeds and the two diffusion models were trained on the same first 400 bot episodes as earlier runs (`wm-bot`).

An episode is complete only if its folder has `meta.json`. Many sea, sky and forest folders do not have one. Their logs show why: the page timed out or the frame server returned 500, and the episode was skipped. The script would have deleted those folders after rendering. We kept everything as it was on the box, so filter on `meta.json`.

The forest episodes that were rendering at 15:48 were cut off. They have no `meta.json`.

## World model scores on held-out levels

The setup is the same as in run 2: 4 real context frames, then an open-loop rollout. Diffusion uses 3 Euler steps with a fixed seed. "Action effect" is LPIPS with shuffled actions minus LPIPS with the true actions. Run 1 and run 2 rows are copied from the earlier reports.

| Ahead | Model | SSIM | PSNR | LPIPS (95% CI) | Sharpness | Beats copy (SSIM) | Action effect |
|---|---|---|---|---|---|---|---|
| 0.1 s | Regression v1, run 1 | 0.836 | 28.11 dB | 0.198 (0.185 to 0.211) | 0.26 | 99% | +0.060 |
| 0.1 s | Regression v1, seed 11 | 0.833 | 27.94 dB | 0.205 (0.191 to 0.219) | 0.24 | 99% | +0.060 |
| 0.1 s | Regression v1, seed 23 | 0.834 | 28.05 dB | 0.201 (0.187 to 0.214) | 0.25 | 99% | +0.061 |
| 0.1 s | Diffusion, run 2 | 0.557 | 22.00 dB | 0.234 | 0.43 | 24% | +0.045 |
| 0.1 s | Diffusion v2 | 0.740 | 25.58 dB | 0.184 (0.171 to 0.198) | 0.48 | 95% | +0.035 |
| 0.1 s | Diffusion v2, own-frame | 0.724 | 24.94 dB | 0.196 (0.184 to 0.210) | 0.47 | 91% | +0.029 |
| 0.1 s | Copy last frame | | | 0.182 | 1.00 | | |
| 0.5 s | Regression v1, run 1 | 0.739 | 24.41 dB | 0.312 (0.299 to 0.325) | 0.13 | 99% | +0.106 |
| 0.5 s | Regression v1, seed 11 | 0.736 | 24.38 dB | 0.319 (0.306 to 0.331) | 0.12 | 99% | +0.104 |
| 0.5 s | Regression v1, seed 23 | 0.733 | 24.29 dB | 0.317 (0.304 to 0.329) | 0.12 | 99% | +0.102 |
| 0.5 s | Diffusion, run 2 | 0.348 | 15.13 dB | 0.520 | 0.40 | 10% | +0.033 |
| 0.5 s | Diffusion v2 | 0.553 | 21.22 dB | 0.391 (0.378 to 0.404) | 0.35 | 73% | +0.029 |
| 0.5 s | Diffusion v2, own-frame | 0.559 | 21.09 dB | 0.374 (0.362 to 0.387) | 0.39 | 76% | +0.025 |
| 0.5 s | Copy last frame | | | 0.376 | 1.00 | | |
| 1.0 s | Regression v1, run 1 | 0.663 | 22.53 dB | 0.363 (0.350 to 0.374) | 0.13 | 95% | +0.087 |
| 1.0 s | Regression v1, seed 11 | 0.659 | 22.55 dB | 0.370 (0.358 to 0.382) | 0.12 | 94% | +0.082 |
| 1.0 s | Regression v1, seed 23 | 0.658 | 22.41 dB | 0.367 (0.354 to 0.378) | 0.12 | 95% | +0.085 |
| 1.0 s | Diffusion, run 2 | 0.312 | 13.27 dB | 0.603 | 0.48 | 10% | +0.014 |
| 1.0 s | Diffusion v2 | 0.495 | 20.27 dB | 0.451 (0.437 to 0.465) | 0.42 | 63% | +0.013 |
| 1.0 s | Diffusion v2, own-frame | 0.506 | 20.06 dB | 0.416 (0.402 to 0.430) | 0.50 | 68% | +0.017 |
| 1.0 s | Copy last frame | | | 0.421 | 1.00 | | |
| 2.0 s | Regression v1, run 1 | 0.584 | 20.93 dB | 0.425 (0.415 to 0.436) | 0.12 | 87% | +0.062 |
| 2.0 s | Regression v1, seed 11 | 0.581 | 21.22 dB | 0.413 (0.399 to 0.425) | 0.12 | 84% | +0.062 |
| 2.0 s | Regression v1, seed 23 | 0.582 | 21.07 dB | 0.425 (0.414 to 0.437) | 0.10 | 86% | +0.054 |
| 2.0 s | Diffusion, run 2 | 0.322 | 12.38 dB | 0.611 | 0.51 | 20% | +0.008 |
| 2.0 s | Diffusion v2 | 0.470 | 19.64 dB | 0.490 (0.477 to 0.500) | 0.62 | 68% | +0.013 |
| 2.0 s | Diffusion v2, own-frame | 0.477 | 19.56 dB | 0.440 (0.425 to 0.450) | 0.82 | 69% | +0.008 |
| 2.0 s | Copy last frame | | | 0.464 | 1.00 | | |

## Do the models follow the controls? Actions read back by the IDM

The IDM is the one from run 2 trained on 45 minutes of play (weights SHA-256 `ab40491e…f3d06075`). It reads keys and mouse back from 20-frame rollouts on the same 7,326 frames, 1,574 of them with a turn. The engine row was recomputed here and matches run 2 exactly, so the rows are comparable.

| Video read by the IDM | Turn direction | Mouse dx R² | W F1 | JUMP F1 | USE F1 |
|---|---|---|---|---|---|
| Engine frames (ceiling) | 92.6% | 0.618 | 0.990 | 0.102 | 0.488 |
| Regression v1, run 1 | 94.2% | 0.675 | 0.972 | 0.288 | 0.314 |
| Regression v1, seed 11 | 94.2% | 0.659 | 0.970 | 0.245 | 0.326 |
| Regression v1, seed 23 | 94.9% | 0.682 | 0.975 | 0.253 | 0.195 |
| Diffusion, run 2 | 66.2% | 0.035 | 0.939 | 0.000 | 0.017 |
| Diffusion v2 | 69.6% | 0.124 | 0.924 | 0.124 | 0.049 |
| Diffusion v2, own-frame | 64.9% | 0.024 | 0.961 | 0.129 | 0.049 |
| Copy last frame (floor) | 49.7% | -0.001 | 0.772 | 0.000 | 0.011 |

As in run 2, read-back only measures whether the action is visible in the video, not whether the video is right. JUMP and USE are too rare to rank models on.

The scoring ran on CPU with torch 2.8.0 on macOS; run 1 and run 2 were scored on CUDA. The engine rows match exactly, and the v1 seeds land close to run 1.

## Matrix-Game 2.0 on Tolo

Matrix-Game 2.0 (universal, distilled weights) was run zero-shot on 148 held-out windows from 45 levels. Frames were resized to 128x72 for scoring. Data is 10 fps, so horizon 1 is 0.1 s and 20 is 2 s. "Shuffled" means the same model with the actions of another window. "Recon" is our frames passed through its VAE, the best it could do.

| Ahead | SSIM model | SSIM copy-last | LPIPS model (95% CI) | LPIPS copy-last | LPIPS shuffled | LPIPS recon | Beats copy |
|---|---|---|---|---|---|---|---|
| 0.1 s | 0.643 | 0.658 | 0.181 (0.159 to 0.201) | 0.180 | 0.186 | 0.181 | 28% |
| 0.5 s | 0.496 | 0.514 | 0.367 (0.350 to 0.383) | 0.370 | 0.405 | 0.372 | 38% |
| 1.0 s | 0.423 | 0.465 | 0.440 (0.417 to 0.462) | 0.420 | 0.457 | 0.421 | 27% |
| 2.0 s | 0.351 | 0.428 | 0.500 (0.483 to 0.515) | 0.459 | 0.501 | 0.460 | 26% |

At 0.5 s its LPIPS is close to copy-last, and with shuffled actions LPIPS gets worse by 0.038. So it does react to our actions. From 1 s on it is worse than copy-last on both metrics. The full curve is in `results/eval-mg2.json`.

## Still to do

1. Make diffusion follow the mouse. Candidates are classifier-free guidance on the actions (`WM_CFG=2`, already in `wm_eval.py`) and a stronger action path. Diffusion v2 is sharp enough now; control is what it lacks.
2. Train the IDM sweep and the four-world model on all complete episodes, on the next GPU box, and score across worlds.

## Files

- Raw data: 3.0 GB in 323,507 files, kept out of git until the dataset release.
- `MANIFEST.sha256` in that folder hashes every file. It was made on the box after the stop. Its own SHA-256 is `907ae675e043312b5cb5ca9c914584f3867dbfb4d5e1685e9e3267f3db786f73`. All 323,507 entries matched after the download.
- This folder holds the training and scoring logs (`logs/`; render logs are left out), training and scoring JSON (`results/`), IDM read-back (`control/`), the stage times (`night-stage.txt`) and the hardware and library versions with weight hashes (`night-env.txt`).

## Weights

| Model | SHA-256 |
|---|---|
| v1 seed 11 | `676de78a57af2a8eeab81bbf449f0d408f9cd62b17d80ad903ea8e5f4513b15c` |
| v1 seed 23 | `20977faef470b604613dd447adbfafc91422b9196acf2f977dc1a5538385586a` |
| Diffusion v2 | `3265f11ef99a553474cfc91983fbacbe802da2b27f0f9b641a98a2bed130c072` |
| Diffusion v2, own-frame 0.5 | `67f95b85317863d3237e8d171467fcf245fea1cc00709e280af3a6389022be08` |
| v1 from the first vast run (copy) | `063f5a09f3449bcd9c56800aeff4c1f346afe67e7a351717c86d2a9938265eb5` |

## Lesson for the next run

The GPU finished in under 3 hours and then waited about 1.5 hours on CPU rendering, because the IDM and scoring stages only start once all rendering is done. Next time, start scoring as soon as each model is trained, and cap rendering time.
