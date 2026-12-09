# Speedrun: sharp and controllable

No world model we have tested is both. Our regression baseline follows the mouse but blurs. Our diffusion baseline stays sharp but mostly ignores the mouse. The speedrun asks for one model that does both, then for the smallest one.

## The bar

Scored at 2s ahead (20 frames at 10 fps, 128x72), after 16 real context frames, on every held-out window:

1. **Better than copying the last frame:** mean LPIPS of the frame at 2s is lower than the last context frame's.
2. **Follows the mouse:** an inverse dynamics model reads the turn direction back from the predicted video. It has to match the real input on at least 90% of turning frames. The engine's own frames score 92.6% on this read-back, so 90% is close to the ceiling.
3. **Keeps the detail:** the frame at 2s keeps at least half the high-frequency energy of the engine frame.

Clearing all three sets the first record. After that, a record is a smaller model (fewer parameters) that clears all three.

## Where things stand

| Entry | Params | LPIPS at 2s | Copy-last | Turns right | Detail kept | Clears the bar |
|---|---|---|---|---|---|---|
| Copy last frame | 0 | 0.464 | 0.464 | 49.7% | 1.00 | no |
| Regression v1, seed 11 | 3.9M | 0.413 | 0.464 | 94.2% | 0.12 | no, blurry |
| Regression v1, seed 23 | 3.9M | 0.425 | 0.464 | 94.9% | 0.10 | no, blurry |
| Diffusion v2 | 4.0M | 0.490 | 0.464 | 69.6% | 0.62 | no |
| Diffusion v2, own-frame training | 4.0M | 0.440 | 0.464 | 64.9% | 0.82 | no, ignores the mouse |

These come from the run 3 report, on 50 held-out levels and 407 windows. `speedrun.py` scores the same way.

## How to enter

1. Write a `predict(context, actions)` function in a Python file. `context` is a uint8 array of shape (16, 72, 128, 3). `actions` is a list of 20 dicts with `k`, `dx` and `dy`, one per future frame (see [docs/data-format.md](docs/data-format.md)). Return a uint8 array of shape (20, 72, 128, 3). Set `PARAMS` to your parameter count. `scripts/entry_copy_last.py` is a working template.
2. Score it on the public dev split: the held-out episodes in [the dataset](https://huggingface.co/datasets/tolo-one/tolo-wm-episodes) (`held_out` is true in `episodes.jsonl`).

   ```bash
   python scripts/speedrun.py data/wm-bot my_entry.py idm.pt out
   ```

   `idm.pt` is in [the baseline weights](https://huggingface.co/tolo-one/tolo-wm-baselines).
3. Open an issue on this repo with a link to your code and weights under an open license, and your `speedrun.json`.

We rerun every entry on fresh levels rendered by the engine that nobody has seen, with the same generator and the same script. That rerun is the record. Training on the public dev split is allowed but won't help on the fresh levels.

## Rules

- Code and weights must be public under an open license before a record counts.
- Train on anything you like, including your own play or other datasets.
- The model may only see the 16 context frames and the 20 actions. No engine state, no future frames.
- Ties go to the earlier entry.

## Prizes

We are raising a prize pool for this. If it is funded, prizes go to records in this table, including records set before the money arrives.
