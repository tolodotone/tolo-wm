# Usage: python speedrun.py <data> <predict.py> <idm.pt> <out>
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DATA, ENTRY, IDM_PT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
W, H, CTX, HORIZON, STRIDE, START = 128, 72, 16, 20, 5, 16
# A record has to clear all three at 2s ahead.
TURN_MIN, SHARP_MIN = 0.90, 0.5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

spec = importlib.util.spec_from_file_location("entry", ENTRY)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)

import lpips

lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
ik = torch.load(IDM_PT, map_location="cpu")
KEYS, B, A = ik["keys"], ik["before"], ik["after"]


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


idm = IDM().to(dev).eval()
idm.load_state_dict(ik["state"])


def to_t(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev).permute(0, 3, 1, 2).float() / 255.0


def sharp(p, t):
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=p.dtype, device=p.device).expand(3, 1, 3, 3)
    e = lambda x: F.conv2d(x, k, groups=3).pow(2).mean(dim=(1, 2, 3))
    return e(p) / e(t).clamp_min(1e-8)


@torch.no_grad()
def read_dx(seq):
    xs = [seq[i - B : i + A + 1].flatten(0, 1) for i in range(CTX, len(seq) - A)]
    return idm(torch.stack(xs))[:, len(KEYS)].cpu().numpy()


eps = [p for p in sorted(DATA.iterdir()) if (p / "meta.json").exists() and zlib.crc32(p.name.encode()) % 100 < 15]
lp_model, lp_copy, sh, got_dx, want_dx = [], [], [], [], []
for ep in eps:
    rows = [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]
    frames = np.stack([np.asarray(Image.open(ep / "frames" / f"{r['frame']:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for r in rows])
    for s in range(START, len(frames) - HORIZON + 1, STRIDE):
        ctx = frames[s - CTX : s]
        acts = [r["action"] for r in rows[s : s + HORIZON]]
        pred = np.asarray(entry.predict(ctx.copy(), acts), dtype=np.uint8)
        assert pred.shape == (HORIZON, H, W, 3), f"predict must return {(HORIZON, H, W, 3)}, got {pred.shape}"
        p, t = to_t(pred), to_t(frames[s : s + HORIZON])
        last = to_t(ctx[-1:])
        with torch.no_grad():
            lp_model.append(lp(p[-1:] * 2 - 1, t[-1:] * 2 - 1).item())
            lp_copy.append(lp(last * 2 - 1, t[-1:] * 2 - 1).item())
            sh.append(sharp(p[-1:], t[-1:]).item())
        got_dx.append(read_dx(torch.cat([to_t(ctx), p])))
        want_dx.append(np.array([max(-1.0, min(1.0, a["dx"] / 800)) for a in acts[: HORIZON - A]]))

pdx, tdx = np.concatenate(got_dx), np.concatenate(want_dx)
turn = np.abs(tdx) > 1e-6
res = {
    "entry": str(ENTRY),
    "params": getattr(entry, "PARAMS", None),
    "windows": len(lp_model),
    "episodes": len(eps),
    "lpips_2s": float(np.mean(lp_model)),
    "copy_lpips_2s": float(np.mean(lp_copy)),
    "turn_acc": float((np.sign(pdx[turn]) == np.sign(tdx[turn])).mean()),
    "sharp_2s": float(np.mean(sh)),
}
res["record"] = res["lpips_2s"] < res["copy_lpips_2s"] and res["turn_acc"] >= TURN_MIN and res["sharp_2s"] >= SHARP_MIN
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "speedrun.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
