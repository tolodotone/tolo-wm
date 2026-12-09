# Usage: python wm_eval.py <data> <model dir> <out>, scores held-out levels
import json
import math
import os
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/wm-bot")
MODEL = Path(sys.argv[2] if len(sys.argv) > 2 else "data/wm-model")
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "data/wm-eval")
HORIZON = 20
STRIDE = 5
START = 16
BOOT = 2000
KEY_BITS = 9
dev = torch.device(os.environ.get("WM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
torch.set_num_threads(int(os.environ.get("WM_THREADS", "0")) or torch.get_num_threads())
ck = torch.load(MODEL / "model.pt", map_location="cpu")
W, H, CTX, ACT = ck["w"], ck["h"], ck["ctx"], ck["act"]
SMALL = W == 64
CH = 24 if SMALL else 48
EDM = ck.get("kind") == "edm"
# WM_STEPS and WM_CSIG set the sampler for diffusion models only.
STEPS = int(os.environ.get("WM_STEPS", "3"))
CSIG = float(os.environ.get("WM_CSIG", "0"))
CFG = float(os.environ.get("WM_CFG", "1"))
gen = torch.Generator(device="cpu").manual_seed(3)


def action_vec(a):
    bits = [(a["k"] >> i) & 1 for i in range(KEY_BITS)]
    return bits + [max(-1.0, min(1.0, a["dx"] / 800)), max(-1.0, min(1.0, a["dy"] / 200))]


def load(ep):
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    return frames, np.array([action_vec(r["action"]) for r in rows], dtype=np.float32)


# Same split as training: a hash of the id, never the file order.
def held_out(name):
    return zlib.crc32(name.encode()) % 100 < 15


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
        return (ctx[:, -3:] + self.out(torch.cat([h, h1], 1))).clamp(0, 1)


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


def to_t(x):
    return torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0


def step(c, a):
    if EDM:
        noise = torch.randn((1, 3, H, W), generator=gen).to(dev)
        return edm.sample(net, c, a, STEPS, CSIG, noise=noise, cfg=CFG)[0]
    return net(c, a)[0]


@torch.no_grad()
def rollout(ctx, acts):
    frames = list(ctx.unbind(0))
    out = []
    for i in range(acts.shape[0]):
        p = step(torch.cat(frames[-CTX:], 0)[None], acts[i : i + 1])
        out.append(p)
        frames.append(p)
    return torch.stack(out)


# High-frequency energy of the prediction over the truth, 1.0 is as sharp.
def sharp(p, t):
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=p.dtype, device=p.device).expand(3, 1, 3, 3)
    e = lambda x: F.conv2d(x, k, groups=3).pow(2).mean(dim=(1, 2, 3))
    return e(p) / e(t).clamp_min(1e-8)


try:
    import lpips

    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
except Exception:
    lp = None
if EDM:
    import wm_edm as edm

    net = edm.Denoiser(**ck.get("opts", {})).to(dev)
else:
    net = Net().to(dev)
net.load_state_dict(ck["state"])
net.eval()
eps = [p for p in sorted(DATA.iterdir()) if (p / "meta.json").exists() and held_out(p.name)]
test = [(p.name, *load(p)) for p in eps]
rng = random.Random(11)
windows = [(i, s) for i, (_, f, _) in enumerate(test) for s in range(START, len(f) - HORIZON + 1, STRIDE)]
all_acts = [a[s : s + HORIZON] for _, (_, _, a) in [(None, t) for t in test] for s in range(START, len(a) - HORIZON + 1, STRIDE)]

# Shuffled actions come from another window, so only the actions differ.
names = ["model", "copy", "shuffled"]
METRICS = ["ssim", "psnr", "sharp"] + (["lpips"] if lp else [])
score = {n: {m: [] for m in METRICS} for n in names}
ep_of = []
keep = {}
for wi, (i, s) in enumerate(windows):
    _, f, a = test[i]
    ctx = to_t(f[s - CTX : s])
    truth = to_t(f[s : s + HORIZON])
    acts = torch.from_numpy(a[s : s + HORIZON]).to(dev)
    other = rng.choice([j for j in range(len(windows)) if windows[j][0] != i] or [wi])
    preds = {"model": rollout(ctx, acts), "copy": ctx[-1:].expand(HORIZON, -1, -1, -1), "shuffled": rollout(ctx, torch.from_numpy(all_acts[other]).to(dev))}
    for n, p in preds.items():
        score[n]["ssim"].append(ssim(p, truth).cpu().numpy())
        score[n]["psnr"].append(psnr(p, truth).cpu().numpy())
        score[n]["sharp"].append(sharp(p, truth).cpu().numpy())
        if lp:
            with torch.no_grad():
                score[n]["lpips"].append(lp(p * 2 - 1, truth * 2 - 1).flatten().cpu().numpy())
    ep_of.append(i)
    keep[wi] = (truth.cpu(), preds["model"].cpu(), preds["copy"].cpu())

ep_of = np.array(ep_of)
arr = {n: {m: np.stack(v[m]) for m in v} for n, v in score.items()}
boot = np.random.default_rng(5)
ids = np.unique(ep_of)


# Resamples whole levels, so windows from one level never count as separate.
def ci(fn):
    vals = []
    for _ in range(BOOT):
        pick = boot.choice(ids, size=len(ids), replace=True)
        rows = np.concatenate([np.where(ep_of == e)[0] for e in pick])
        vals.append(fn(rows))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


curve = {n: {m: arr[n][m].mean(0).round(4).tolist() for m in METRICS} for n in names}
marks = {}
for h in (1, 5, 10, 20):
    k = h - 1
    m, c, s = arr["model"]["ssim"][:, k], arr["copy"]["ssim"][:, k], arr["shuffled"]["ssim"][:, k]
    marks[str(h)] = {
        "model_ssim": float(m.mean()), "model_ssim_ci": ci(lambda r: m[r].mean()),
        "copy_ssim": float(c.mean()), "copy_ssim_ci": ci(lambda r: c[r].mean()),
        "shuffled_ssim": float(s.mean()),
        "gain_over_copy": float((m - c).mean()), "gain_over_copy_ci": ci(lambda r: (m - c)[r].mean()),
        "gain_over_shuffled": float((m - s).mean()), "gain_over_shuffled_ci": ci(lambda r: (m - s)[r].mean()),
        "beats_copy": float((m > c).mean()),
        "model_psnr": float(arr["model"]["psnr"][:, k].mean()), "copy_psnr": float(arr["copy"]["psnr"][:, k].mean()),
        "model_sharp": float(arr["model"]["sharp"][:, k].mean()),
    }
    if lp:
        lm, lc = arr["model"]["lpips"][:, k], arr["copy"]["lpips"][:, k]
        marks[str(h)].update({"model_lpips": float(lm.mean()), "model_lpips_ci": ci(lambda r: lm[r].mean()), "copy_lpips": float(lc.mean()), "shuffled_lpips": float(arr["shuffled"]["lpips"][:, k].mean())})

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
SHOW = (1, 5, 10, 20)
UP = 3


def img(t):
    x = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(x).resize((W * UP, H * UP), Image.NEAREST)


# Rows are truth, model and copy-last; columns are frames ahead.
picks = [round(i * (len(windows) - 1) / 5) for i in range(6)] if len(windows) >= 6 else list(range(len(windows)))
for n, wi in enumerate(picks):
    truth, model, copy = keep[wi]
    pad, label = 6, 86
    sheet = Image.new("RGB", (label + len(SHOW) * (W * UP + pad), 22 + 3 * (H * UP + pad)), (16, 16, 18))
    d = ImageDraw.Draw(sheet)
    for ci_, h in enumerate(SHOW):
        d.text((label + ci_ * (W * UP + pad) + 4, 5), f"+{h / 10:.1f} s", fill=(220, 220, 220))
    for ri, (name, seq) in enumerate((("Engine", truth), ("Model", model), ("Copy last", copy))):
        y = 22 + ri * (H * UP + pad)
        d.text((6, y + H * UP // 2 - 6), name, fill=(220, 220, 220))
        for ci_, h in enumerate(SHOW):
            sheet.paste(img(seq[h - 1]), (label + ci_ * (W * UP + pad), y))
    sheet.save(OUT / "samples" / f"sample-{n + 1}.png")
    frames = [Image.fromarray(np.concatenate([np.asarray(img(truth[k])), np.full((H * UP, 6, 3), 16, np.uint8), np.asarray(img(model[k]))], 1)) for k in range(HORIZON)]
    frames[0].save(OUT / "samples" / f"rollout-{n + 1}.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)

report = {
    "model_dir": str(MODEL), "size": [W, H], "context_frames": CTX, "horizon_frames": HORIZON, "fps": 10,
    "params": sum(p.numel() for p in net.parameters()), "device": str(dev), "torch": torch.__version__,
    "kind": "edm" if EDM else "regression", "sampler_steps": STEPS if EDM else None, "context_noise_at_test": CSIG if EDM else None, "cfg": CFG if EDM else None,
    "test_episodes": [n for n, _, _ in test], "windows": len(windows), "window_stride": STRIDE, "bootstrap": BOOT,
    "at_horizon": marks, "curve": curve,
}
(OUT / "eval.json").write_text(json.dumps(report, indent=1))
print(json.dumps({"windows": len(windows), "episodes": len(test), "at_horizon": marks}, indent=1))
