# Data format

One folder per episode.

| File | Contents |
|---|---|
| `meta.json` | Episode id, source (`bot` or `explorer`), engine version, fps, frame size, frame count and the level layout |
| `frames/NNNN.jpg` | One 320x180 frame per step, at 10 fps |
| `frames/NNNN.ids` | Object mask for that frame: one bit per pixel (7,200 bytes), low bit first, rows from the top. A bit is set where a movable body or a pickup is drawn |
| `actions.jsonl` | One line per frame |
| `inputs.b64` | Every engine tick of input, packed. With the engine version, it replays the episode exactly |

Each line of `actions.jsonl`:

```json
{"frame":0,"tick":6,"action":{"k":33,"dx":0,"dy":0},"pos":[-0.5,0.94,8.35],"yaw":0,"pitch":0,"grounded":false,"keys":0,"done":false}
```

- `action` covers the 6 engine ticks (60 Hz) behind that frame. `k` is every key held in any of them, `dx` and `dy` are the summed mouse counts.
- Key bits: 1 W, 2 A, 4 S, 8 D, 16 jump, 32 run, 64 crouch, 128 use, 256 rewind.
- Camera turn: yaw changes by `-dx * 0.0022` rad and pitch by `-dy * 0.0022` rad, pitch clamped to ±1.45.
- `pos`, `yaw`, `pitch` and `grounded` are the player state from the engine after that frame. `keys` and `done` are quest progress.

The held-out split is a hash of the episode id, never the file order:

```python
zlib.crc32(name.encode()) % 100 < 15
```
