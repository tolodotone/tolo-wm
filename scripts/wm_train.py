# Usage: python wm_train.py <data> <out> [steps], data from wm-data.mts
import json
import math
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
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/wm-model")
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
import os

# WM_SMALL=1 trades size for speed so it trains on a laptop CPU.
SMALL = os.environ.get("WM_SMALL") == "1"
W, H = (64, 36) if SMALL else (128, 72)
CH = 24 if SMALL else 48
BATCH = 8 if SMALL else 24
CTX = 4
ROLL = 2 if SMALL else 4
SEED = int(os.environ.get("WM_SEED", "7"))
KEY_BITS = 9
ACT = KEY_BITS + 2
# WM_DEVICE=cpu and WM_THREADS=2 keep the machine usable while it trains.
dev = torch.device(os.environ.get("WM_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
torch.set_num_threads(int(os.environ.get("WM_THREADS", "0")) or torch.get_num_threads())
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def action_vec(a):
    bits = [(a["k"] >> i) & 1 for i in range(KEY_BITS)]
    return bits + [max(-1.0, min(1.0, a["dx"] / 800)), max(-1.0, min(1.0, a["dy"] / 200))]


def load(ep):
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    acts = np.array([action_vec(r["action"]) for r in rows], dtype=np.float32)
    return frames, acts


# Held out by a hash of the id, so the split never depends on file order.
def held_out(name):
    return zlib.crc32(name.encode()) % 100 < 15


eps = sorted(p for p in DATA.iterdir() if (p / "meta.json").exists())
train, test = [], []
for ep in eps:
    (test if held_out(ep.name) else train).append((ep.name, *load(ep)))
print(f"{len(train)} train, {len(test)} held out episodes, {sum(len(f) for _, f, _ in train)} train frames on {dev}")


def to_t(x):
    return torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0


class FiLM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm = nn.GroupNorm(8, ch)
        self.film = nn.Linear(128, ch * 2)

    def forward(self, x, a):
        g, b = self.film(a).chunk(2, dim=1)
        h = F.silu(self.norm(self.conv1(x)))
        h = h * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return x + self.conv2(F.silu(h))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.Sequential(nn.Linear(ACT, 128), nn.SiLU(), nn.Linear(128, 128))
        c = CH
        self.e1 = nn.Conv2d(3 * CTX, c, 3, padding=1)
        self.e2 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)
        self.e3 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)
        self.mid = nn.ModuleList([FiLM(c * 4) for _ in range(2 if SMALL else 4)])
        self.d3 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.r2 = FiLM(c * 2)
        self.d2 = nn.ConvTranspose2d(c * 4, c, 4, stride=2, padding=1)
        self.r1 = FiLM(c)
        self.out = nn.Conv2d(c * 2, 3, 3, padding=1)

    def forward(self, ctx, a):
        e = self.act(a)
        h1 = F.silu(self.e1(ctx))
        h2 = F.silu(self.e2(h1))
        h = F.silu(self.e3(h2))
        for m in self.mid:
            h = m(h, e)
        h = self.r2(F.silu(self.d3(h)), e)
        h = self.r1(F.silu(self.d2(torch.cat([h, h2], 1))), e)
        delta = self.out(torch.cat([h, h1], 1))
        return (ctx[:, -3:] + delta).clamp(0, 1)


def batch(n):
    xs, acts, ys = [], [], []
    for _ in range(n):
        _, f, a = random.choice(train)
        t = random.randint(CTX, len(f) - ROLL)
        xs.append(f[t - CTX : t])
        acts.append(a[t : t + ROLL])
        ys.append(f[t : t + ROLL])
    x = torch.from_numpy(np.stack(xs)).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
    y = torch.from_numpy(np.stack(ys)).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
    return x, torch.from_numpy(np.stack(acts)).to(dev), y


def rollout(net, ctx, acts):
    frames = list(ctx.unbind(1))
    preds = []
    for i in range(acts.shape[1]):
        p = net(torch.cat(frames[-CTX:], 1), acts[:, i])
        preds.append(p)
        frames.append(p)
    return torch.stack(preds, 1)


def ssim(a, b):
    k = torch.tensor([math.exp(-((i - 5) ** 2) / (2 * 1.5**2)) for i in range(11)], device=a.device)
    k = (k / k.sum())[:, None] @ (k / k.sum())[None, :]
    k = k.expand(a.shape[1], 1, 11, 11).contiguous()
    blur = lambda x: F.conv2d(x, k, padding=5, groups=a.shape[1])
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean(dim=(1, 2, 3))


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10))


net = Net().to(dev)
params = sum(p.numel() for p in net.parameters())
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.1)
t0 = time.time()
for step in range(1, STEPS + 1):
    x, a, y = batch(BATCH)
    p = rollout(net, x, a)
    loss = F.l1_loss(p, y) + 0.5 * (1 - ssim(p.flatten(0, 1), y.flatten(0, 1))).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0:
        print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)


# Rolls out from real context only, the same way Arena scores a model.
@torch.no_grad()
def evaluate(horizons=(1, 5, 10, 20)):
    net.eval()
    res = {h: {"model": {"psnr": [], "ssim": []}, "copy": {"psnr": [], "ssim": []}} for h in horizons}
    start = 16
    for _, f, a in test:
        for s in range(start, len(f) - max(horizons) + 1, 10):
            ctx = to_t(f[s - CTX : s])[None]
            acts = torch.from_numpy(a[s : s + max(horizons)]).to(dev)[None]
            pred = rollout(net, ctx, acts)[0]
            truth = to_t(f[s : s + max(horizons)])
            last = to_t(f[s - 1 : s])
            for h in horizons:
                g, tr = pred[h - 1 : h], truth[h - 1 : h]
                res[h]["model"]["psnr"].append(psnr(g, tr).item())
                res[h]["model"]["ssim"].append(ssim(g, tr).item())
                res[h]["copy"]["psnr"].append(psnr(last, tr).item())
                res[h]["copy"]["ssim"].append(ssim(last, tr).item())
    out = {}
    for h, r in res.items():
        m, c = r["model"], r["copy"]
        beats = float(np.mean([a > b for a, b in zip(m["ssim"], c["ssim"])])) if m["ssim"] else None
        out[str(h)] = {"windows": len(m["psnr"]), "model_psnr": float(np.mean(m["psnr"])), "copy_psnr": float(np.mean(c["psnr"])), "model_ssim": float(np.mean(m["ssim"])), "copy_ssim": float(np.mean(c["ssim"])), "beats_copy_ssim": beats}
    return out


scores = evaluate()
OUT.mkdir(parents=True, exist_ok=True)
torch.save({"state": net.state_dict(), "w": W, "h": H, "ctx": CTX, "act": ACT}, OUT / "model.pt")
report = {"params": params, "size": [W, H], "small": SMALL, "steps": STEPS, "device": str(dev), "train_episodes": len(train), "test_episodes": [n for n, _, _ in test], "seconds": round(time.time() - t0), "horizon_frames": scores}
(OUT / "results.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
