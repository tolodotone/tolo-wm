# Usage: python wm_ctrl.py <data> <model> <idm.pt> <out>, reads actions back
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DATA, MODEL, IDM_PT, OUT = (Path(a) for a in sys.argv[1:5])
HORIZON, STRIDE, START = 20, 5, 16
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# WM_CFG above 1 guides diffusion toward the given action.
CFG = float(os.environ.get("WM_CFG", "1"))
ck = torch.load(MODEL / "model.pt", map_location="cpu")
ik = torch.load(IDM_PT, map_location="cpu")
W, H, CTX, ACT = ck["w"], ck["h"], ck["ctx"], ck["act"]
KEYS = ik["keys"]
B, A = ik["before"], ik["after"]


def load(ep):
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    act = np.array([[(r["action"]["k"] >> i) & 1 for i in range(9)] + [max(-1.0, min(1.0, r["action"]["dx"] / 800)), max(-1.0, min(1.0, r["action"]["dy"] / 200))] for r in rows], dtype=np.float32)
    return frames, act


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
        return x + self.conv2(F.silu(h * (1 + g[:, :, None, None]) + b[:, :, None, None]))


# The regression world model from wm_train.py, full size.
class Net(nn.Module):
    def __init__(self, c=48):
        super().__init__()
        self.act = nn.Sequential(nn.Linear(ACT, 128), nn.SiLU(), nn.Linear(128, 128))
        self.e1 = nn.Conv2d(3 * CTX, c, 3, padding=1)
        self.e2 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)
        self.e3 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)
        self.mid = nn.ModuleList([FiLM(c * 4) for _ in range(4)])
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


class IDM(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 3 * (B + 1 + A)
        for o in (48, 96, 160, 256):
            layers += [nn.Conv2d(c, o, 4, stride=2, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU()]
            c = o
        self.enc = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(c, 256), nn.SiLU(), nn.Linear(256, len(KEYS) + 2))

    def forward(self, x):
        return self.head(self.enc(x).mean(dim=(2, 3)))


EDM = ck.get("kind") == "edm"
if EDM:
    import wm_edm

    net = wm_edm.Denoiser(**ck.get("opts", {})).to(dev).eval()
else:
    net = Net().to(dev).eval()
net.load_state_dict(ck["state"])
torch.manual_seed(3)
idm = IDM().to(dev).eval()
idm.load_state_dict(ik["state"])
to_t = lambda x: torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0


# Reads each predicted frame whose whole 5-frame window is in the clip.
@torch.no_grad()
def read(seq):
    xs = [seq[i - B : i + A + 1].flatten(0, 1) for i in range(CTX, len(seq) - A)]
    return idm(torch.stack(xs))


eps = [p for p in sorted(DATA.iterdir()) if (p / "meta.json").exists() and zlib.crc32(p.name.encode()) % 100 < 15]
got = {n: {"keys": [], "dx": []} for n in ("engine", "model", "copy")}
want = {"keys": [], "dx": []}
for ep in eps:
    f, a = load(ep)
    for s in range(START, len(f) - HORIZON + 1, STRIDE):
        ctx = to_t(f[s - CTX : s])
        acts = torch.from_numpy(a[s : s + HORIZON]).to(dev)
        frames = list(ctx.unbind(0))
        with torch.no_grad():
            for i in range(HORIZON):
                c = torch.cat(frames[-CTX:], 0)[None]
                frames.append(wm_edm.sample(net, c, acts[i : i + 1], 3, cfg=CFG)[0] if EDM else net(c, acts[i : i + 1])[0])
        seqs = {"engine": torch.cat([ctx, to_t(f[s : s + HORIZON])]), "model": torch.stack(frames), "copy": torch.cat([ctx, ctx[-1:].expand(HORIZON, -1, -1, -1)])}
        n = HORIZON - A
        for k, seq in seqs.items():
            out = read(seq).cpu().numpy()
            got[k]["keys"].append(out[:, : len(KEYS)] > 0)
            got[k]["dx"].append(out[:, len(KEYS)])
        want["keys"].append(a[s : s + n, : len(KEYS)] > 0.5)
        want["dx"].append(a[s : s + n, len(KEYS)])

tk, tdx = np.concatenate(want["keys"]), np.concatenate(want["dx"])
turn = np.abs(tdx) > 1e-6
res = {"windows_frames": int(len(tk)), "cfg": CFG if EDM else None, "note": "IDM trained on engine frames only; engine is the ceiling, copy-last the floor"}
for k, v in got.items():
    pk, pdx = np.concatenate(v["keys"]), np.concatenate(v["dx"])
    row = {"mouse_dx_r2": float(1 - ((pdx - tdx) ** 2).sum() / ((tdx - tdx.mean()) ** 2).sum()), "turn_sign_acc": float((np.sign(pdx[turn]) == np.sign(tdx[turn])).mean()), "turn_frames": int(turn.sum())}
    for j, name in enumerate(KEYS):
        pos = tk[:, j].sum()
        if pos == 0:
            continue
        tp = (pk[:, j] & tk[:, j]).sum()
        prec, rec = tp / max(pk[:, j].sum(), 1), tp / pos
        row[f"{name}_f1"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    res[k] = row
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "control.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
