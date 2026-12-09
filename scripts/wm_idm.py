# Usage: python wm_idm.py <data> <out> [steps], guesses keys from video
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/wm-bot")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/wm-idm")
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
# The share of training levels to use, to see how accuracy grows with data.
FRACS = [float(x) for x in os.environ.get("IDM_FRACS", "0.05,0.15,0.4,1").split(",")]
W, H = 128, 72
BEFORE, AFTER = 2, 2
KEYS = ["W", "A", "S", "D", "JUMP", "RUN", "CROUCH", "USE", "REWIND"]
BATCH = 64
dev = torch.device(os.environ.get("WM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


def load(ep):
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    keys = np.array([[(r["action"]["k"] >> i) & 1 for i in range(len(KEYS))] for r in rows], dtype=np.float32)
    mouse = np.array([[r["action"]["dx"] / 800, r["action"]["dy"] / 200] for r in rows], dtype=np.float32)
    return frames, keys, mouse


def held_out(name):
    return zlib.crc32(name.encode()) % 100 < 15


class IDM(nn.Module):
    def __init__(self):
        super().__init__()
        n = BEFORE + 1 + AFTER
        layers, c = [], 3 * n
        for o in (48, 96, 160, 256):
            layers += [nn.Conv2d(c, o, 4, stride=2, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU()]
            c = o
        self.enc = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(c, 256), nn.SiLU(), nn.Linear(256, len(KEYS) + 2))

    def forward(self, x):
        return self.head(self.enc(x).mean(dim=(2, 3)))


# Frames t-2..t+2 around the action that turned frame t-1 into frame t.
def windows(eps):
    return [(i, t) for i, (_, f, _, _) in enumerate(eps) for t in range(BEFORE, len(f) - AFTER)]


def stack(eps, picks):
    x = np.stack([eps[i][1][t - BEFORE : t + AFTER + 1] for i, t in picks])
    x = torch.from_numpy(x).to(dev).permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 255.0
    k = torch.from_numpy(np.stack([eps[i][2][t] for i, t in picks])).to(dev)
    m = torch.from_numpy(np.stack([eps[i][3][t] for i, t in picks])).to(dev)
    return x, k, m


@torch.no_grad()
def score(net, eps):
    net.eval()
    ws = windows(eps)
    pk, tk, pm, tm = [], [], [], []
    for s in range(0, len(ws), 256):
        x, k, m = stack(eps, ws[s : s + 256])
        out = net(x)
        pk.append((out[:, : len(KEYS)] > 0).float().cpu())
        tk.append(k.cpu())
        pm.append(out[:, len(KEYS) :].cpu())
        tm.append(m.cpu())
    pk, tk, pm, tm = (torch.cat(v).numpy() for v in (pk, tk, pm, tm))
    keys = {}
    for j, name in enumerate(KEYS):
        pos = int(tk[:, j].sum())
        if pos == 0:
            continue
        tp = float((pk[:, j] * tk[:, j]).sum())
        prec = tp / max(float(pk[:, j].sum()), 1)
        rec = tp / pos
        keys[name] = {"f1": 2 * prec * rec / max(prec + rec, 1e-9), "precision": prec, "recall": rec, "positives": pos, "share": pos / len(tk)}
    r2 = 1 - ((pm[:, 0] - tm[:, 0]) ** 2).sum() / max(((tm[:, 0] - tm[:, 0].mean()) ** 2).sum(), 1e-9)
    turning = np.abs(tm[:, 0]) > 1e-6
    sign = float((np.sign(pm[turning, 0]) == np.sign(tm[turning, 0])).mean()) if turning.any() else None
    net.train()
    return {"windows": len(tk), "keys": keys, "macro_f1": float(np.mean([v["f1"] for v in keys.values()])), "exact_keys": float((pk == tk).all(1).mean()), "mouse_dx_r2": float(r2), "turn_sign_acc": sign}


def train(eps, test, steps, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    net = IDM().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    ws = windows(eps)
    for step in range(1, steps + 1):
        x, k, m = stack(eps, random.sample(ws, min(BATCH, len(ws))))
        if random.random() < 0.5:
            x, m = x.flip(3), m * torch.tensor([-1.0, 1.0], device=dev)
            k = k[:, [0, 3, 2, 1, 4, 5, 6, 7, 8]]
        out = net(x)
        loss = F.binary_cross_entropy_with_logits(out[:, : len(KEYS)], k) + 20 * F.mse_loss(out[:, len(KEYS) :], m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"  step {step} loss {loss.item():.4f}", flush=True)
    return net


eps = sorted(p for p in DATA.iterdir() if (p / "meta.json").exists())
train_eps = [(p.name, *load(p)) for p in eps if not held_out(p.name)]
test_eps = [(p.name, *load(p)) for p in eps if held_out(p.name)]
print(f"{len(train_eps)} train, {len(test_eps)} held out levels on {dev}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
curve = []
rng = random.Random(1)
order = train_eps[:]
rng.shuffle(order)
for frac in FRACS:
    sub = order[: max(1, round(len(order) * frac))]
    frames = sum(len(f) for _, f, _, _ in sub)
    t0 = time.time()
    print(f"fraction {frac}: {len(sub)} levels, {frames} frames", flush=True)
    net = train(sub, test_eps, STEPS, 7)
    res = score(net, test_eps)
    row = {"fraction": frac, "levels": len(sub), "frames": frames, "minutes_of_play": round(frames / 600, 1), "seconds": round(time.time() - t0), **res}
    curve.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "keys"}), flush=True)
    if frac == FRACS[-1]:
        torch.save({"state": net.state_dict(), "w": W, "h": H, "keys": KEYS, "before": BEFORE, "after": AFTER}, OUT / "idm.pt")
(OUT / "results.json").write_text(json.dumps({"steps": STEPS, "batch": BATCH, "test_levels": len(test_eps), "curve": curve}, indent=1))
