# Usage: python wm_edm.py <data> <out> [steps], diffusion next-frame model
import json
import math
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

W, H = 128, 72
CH = 48
CTX = 4
KEY_BITS = 9
ACT = KEY_BITS + 2
SD = 0.5
SIG_MIN, SIG_MAX, RHO = 2e-3, 5.0, 7.0


def action_vec(a):
    bits = [(a["k"] >> i) & 1 for i in range(KEY_BITS)]
    return bits + [max(-1.0, min(1.0, a["dx"] / 800)), max(-1.0, min(1.0, a["dy"] / 200))]


def load(ep):
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    return frames, np.array([action_vec(r["action"]) for r in rows], dtype=np.float32)


def held_out(name):
    return zlib.crc32(name.encode()) % 100 < 15


def fourier(x, n=64):
    f = torch.exp(torch.linspace(0, math.log(1000), n // 2, device=x.device))
    a = x[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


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


# Same U-Net as the regressor, plus the noisy target and two noise levels.
class Denoiser(nn.Module):
    def __init__(self, v2=False, delta=False):
        super().__init__()
        # v2 also feeds the action as image planes and can drop it for guidance.
        self.v2, self.delta = v2, delta
        extra = ACT + 1 if v2 else 0
        self.act = nn.Sequential(nn.Linear(ACT + (1 if v2 else 0), 128), nn.SiLU(), nn.Linear(128, 128))
        self.noise = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        c = CH
        self.e1 = nn.Conv2d(3 * (CTX + 1) + extra, c, 3, padding=1)
        self.e2 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)
        self.e3 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)
        self.mid = nn.ModuleList([FiLM(c * 4) for _ in range(4)])
        self.d3 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.r2 = FiLM(c * 2)
        self.d2 = nn.ConvTranspose2d(c * 4, c, 4, stride=2, padding=1)
        self.r1 = FiLM(c)
        self.out = nn.Conv2d(c * 2, 3, 3, padding=1)

    def raw(self, x, ctx, a, sig, csig):
        e = self.act(a) + self.noise(torch.cat([fourier(sig.log() / 4), fourier(csig * 4)], 1))
        planes = [a[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])] if self.v2 else []
        h1 = F.silu(self.e1(torch.cat([x, ctx, *planes], 1)))
        h2 = F.silu(self.e2(h1))
        h = F.silu(self.e3(h2))
        for m in self.mid:
            h = m(h, e)
        h = self.r2(F.silu(self.d3(h)), e)
        h = self.r1(F.silu(self.d2(torch.cat([h, h2], 1))), e)
        return self.out(torch.cat([h, h1], 1))

    # EDM preconditioning: the net predicts a scaled mix of clean and noise.
    def forward(self, noisy, ctx, a, sig, csig):
        s = sig[:, None, None, None]
        c_skip = SD**2 / (s**2 + SD**2)
        c_out = s * SD / (s**2 + SD**2).sqrt()
        c_in = 1 / (s**2 + SD**2).sqrt()
        return c_skip * noisy + c_out * self.raw(c_in * noisy, ctx, a, sig, csig)


def sigmas(n, dev):
    i = torch.arange(n, device=dev) / max(n - 1, 1)
    s = (SIG_MAX ** (1 / RHO) + i * (SIG_MIN ** (1 / RHO) - SIG_MAX ** (1 / RHO))) ** RHO
    return torch.cat([s, s.new_zeros(1)])


# v2 actions carry a last flag: 1 when the action is given, 0 when dropped.
def with_flag(net, a, keep=None):
    if not net.v2:
        return a
    keep = torch.ones(a.shape[0], 1, device=a.device) if keep is None else keep
    return torch.cat([a * keep, keep], 1)


# Frames come in as 0..1 and go out as 0..1, the net works in -1..1.
@torch.no_grad()
def sample(net, ctx, a, steps=3, csig=0.0, noise=None, cfg=1.0):
    b = ctx.shape[0]
    c = ctx * 2 - 1
    last = c[:, -3:]
    cs = torch.full((b,), csig, device=ctx.device)
    if csig > 0:
        c = c + csig * torch.randn_like(c)
    sig = sigmas(steps, ctx.device)
    ac = with_flag(net, a)
    au = with_flag(net, a, torch.zeros(b, 1, device=a.device)) if net.v2 and cfg != 1.0 else None
    x = (noise if noise is not None else torch.randn((b, 3, ctx.shape[2], ctx.shape[3]), device=ctx.device)) * sig[0]
    for i in range(steps):
        den = net(x, c, ac, sig[i].expand(b), cs)
        if au is not None:
            u = net(x, c, au, sig[i].expand(b), cs)
            den = u + cfg * (den - u)
        x = x + (x - den) / sig[i] * (sig[i + 1] - sig[i])
    out = last + x if net.delta else x
    return ((out + 1) / 2).clamp(0, 1)


def main():
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "data/wm-bot")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/wm-edm")
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
    # WM_CTXNOISE is the most noise put on context frames while training.
    ctx_noise = float(os.environ.get("WM_CTXNOISE", "0"))
    # WM_V2 adds action planes, WM_DELTA denoises the change from last frame.
    v2, delta = os.environ.get("WM_V2") == "1", os.environ.get("WM_DELTA") == "1"
    # WM_SELF is the share of samples whose last context frame is the model's.
    self_p = float(os.environ.get("WM_SELF", "0"))
    batch_n = int(os.environ.get("WM_BATCH", "32"))
    dev = torch.device(os.environ.get("WM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(int(os.environ.get("WM_THREADS", "0")) or torch.get_num_threads())
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    eps = sorted(p for p in data.iterdir() if (p / "meta.json").exists())
    train = [(p.name, *load(p)) for p in eps if not held_out(p.name)]
    print(f"{len(train)} train episodes on {dev}, context noise {ctx_noise}", flush=True)
    net = Denoiser(v2, delta).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, steps + 1):
        xs, ys, acts = [], [], []
        for _ in range(batch_n):
            _, f, a = random.choice(train)
            t = random.randint(CTX + 1, len(f) - 1)
            xs.append(f[t - CTX - 1 : t])
            ys.append(f[t])
            acts.append(np.stack([a[t - 1], a[t]]))
        full = torch.from_numpy(np.stack(xs)).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
        both = torch.from_numpy(np.stack(acts)).to(dev)
        a = both[:, 1]
        # Late in training, swap in the model's own frame so it learns to recover.
        if self_p > 0 and step > steps * 0.3:
            pick = torch.rand(batch_n, device=dev) < self_p
            if pick.any():
                net.eval()
                own = sample(net, full[pick, :CTX].flatten(1, 2), both[pick, 0], steps=2)
                net.train()
                full[pick, CTX] = own
        ctx = full[:, 1:].flatten(1, 2) * 2 - 1
        y = torch.from_numpy(np.stack(ys)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        if delta:
            y = y - ctx[:, -3:]
        if v2:
            a = with_flag(net, a, (torch.rand(batch_n, 1, device=dev) > 0.1).float())
        csig = torch.rand(batch_n, device=dev) * ctx_noise
        ctx = ctx + csig[:, None, None, None] * torch.randn_like(ctx)
        sig = (torch.randn(batch_n, device=dev) * 1.2 - 0.4).exp()
        s = sig[:, None, None, None]
        den = net(y + s * torch.randn_like(y), ctx, a, sig, csig)
        loss = (((s**2 + SD**2) / (s * SD) ** 2) * (den - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    opts = {"v2": v2, "delta": delta}
    torch.save({"kind": "edm", "opts": opts, "state": net.state_dict(), "w": W, "h": H, "ctx": CTX, "act": ACT, "ctx_noise": ctx_noise, "self": self_p}, out / "model.pt")
    params = sum(p.numel() for p in net.parameters())
    (out / "results.json").write_text(json.dumps({"kind": "edm", "params": params, "steps": steps, "batch": batch_n, "ctx_noise": ctx_noise, "self": self_p, **opts, "device": str(dev), "train_episodes": len(train), "seconds": round(time.time() - t0)}, indent=1))
    print(f"saved {out}, {params} params, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
