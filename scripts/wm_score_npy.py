# Usage: python wm_score_npy.py <data> <preds> <out>, scores saved rollouts
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA, PRED, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W, H, BOOT = 128, 72, 2000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
idx = json.loads((PRED / "index.json").read_text())


def frame(ep, n):
    return np.asarray(Image.open(DATA / ep / "frames" / f"{n:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR))


def t(x):
    return torch.from_numpy(np.asarray(x)).to(dev).permute(0, 3, 1, 2).float() / 255.0


def ssim(a, b):
    k = torch.tensor([math.exp(-((i - 5) ** 2) / (2 * 1.5**2)) for i in range(11)], device=a.device)
    k = ((k / k.sum())[:, None] @ (k / k.sum())[None, :]).expand(3, 1, 11, 11).contiguous()
    blur = lambda x: F.conv2d(x, k, padding=5, groups=3)
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))).mean(dim=(1, 2, 3))


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10))


def sharp(p, q):
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=p.dtype, device=p.device).expand(3, 1, 3, 3)
    e = lambda x: F.conv2d(x, k, groups=3).pow(2).mean(dim=(1, 2, 3))
    return e(p) / e(q).clamp_min(1e-8)


try:
    import lpips

    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
except Exception:
    lp = None

rows = {n: {m: [] for m in ("ssim", "psnr", "sharp", "lpips")} for n in ("model", "copy", "shuffled", "recon")}
eps = []
with torch.no_grad():
    for w in idx["windows"]:
        acts = [json.loads(l) for l in (DATA / w["episode"] / "actions.jsonl").read_text().splitlines() if l]
        truth = t(np.load(PRED / w["truth"]))
        last = t(frame(w["episode"], acts[w["start"] - 1]["frame"])[None]).expand(len(truth), -1, -1, -1)
        preds = {"model": t(np.load(PRED / w["pred"])), "copy": last}
        if "shuffled" in w:
            preds["shuffled"] = t(np.load(PRED / w["shuffled"]))
        preds["recon"] = t(np.load(PRED / w["recon"])[None]).expand(len(truth), -1, -1, -1)
        for n, p in preds.items():
            rows[n]["ssim"].append(ssim(p, truth).cpu().numpy())
            rows[n]["psnr"].append(psnr(p, truth).cpu().numpy())
            rows[n]["sharp"].append(sharp(p, truth).cpu().numpy())
            if lp:
                rows[n]["lpips"].append(lp(p * 2 - 1, truth * 2 - 1).flatten().cpu().numpy())
        eps.append(w["episode"])

ep_of = np.array(eps)
ids = np.unique(ep_of)
rng = np.random.default_rng(5)


# Resamples whole levels, the same way wm_eval.py does.
def ci(v):
    vals = [v[np.concatenate([np.where(ep_of == e)[0] for e in rng.choice(ids, len(ids))])].mean() for _ in range(BOOT)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


arr = {n: {m: np.stack(v) for m, v in r.items() if v} for n, r in rows.items() if r["ssim"]}
marks = {}
for h in (1, 5, 10, 20):
    k = h - 1
    m = {f"{n}_{q}": float(arr[n][q][:, k].mean()) for n in arr for q in arr[n]}
    m["beats_copy"] = float((arr["model"]["ssim"][:, k] > arr["copy"]["ssim"][:, k]).mean())
    if "lpips" in arr["model"]:
        m["model_lpips_ci"] = ci(arr["model"]["lpips"][:, k])
    marks[str(h)] = m
report = {"source": idx.get("model"), "windows": len(eps), "levels": len(ids), "at_horizon": marks, "curve": {n: {q: arr[n][q].mean(0).round(4).tolist() for q in arr[n]} for n in arr}, "run": {k: v for k, v in idx.items() if k != "windows"}}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "eval.json").write_text(json.dumps(report, indent=1))
print(json.dumps({"windows": len(eps), "at_horizon": marks}, indent=1))
