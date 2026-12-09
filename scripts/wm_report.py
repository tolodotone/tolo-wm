# Usage: python wm_report.py <pulled run dir> <out dir> [$ per hour]
import hashlib
import json
import re
import shutil
import sys
import zlib
from collections import Counter
from pathlib import Path

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "data/vast")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../../docs/results/wm-baseline-v1")
PRICE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)

ev = json.loads((RUN / "wm-eval-vast" / "eval.json").read_text())
res = json.loads((RUN / "wm-model-vast" / "results.json").read_text())
log = (RUN / "wm-train-vast.log").read_text()
loss = [(int(a), float(b)) for a, b in re.findall(r"step (\d+) loss ([\d.]+)", log)]

eps = sorted(p for p in (RUN / "wm-bot").iterdir() if (p / "meta.json").exists())
metas = [json.loads((p / "meta.json").read_text()) for p in eps]
test = set(ev["test_episodes"])
data = {
    "episodes": len(metas),
    "frames": sum(m["frames"] for m in metas),
    "train_episodes": sum(m["id"] not in test for m in metas),
    "test_episodes": len(test),
    "fps": metas[0]["fps"], "size": [metas[0]["width"], metas[0]["height"]],
    "sim_version": sorted({m["sim_version"] for m in metas}),
    "bot_tier": dict(Counter(m["bot_tier"] for m in metas)),
    "level_size": dict(Counter(m["size"] for m in metas)),
    "theme": dict(Counter(m["level"]["theme"] for m in metas)),
    "split_rule": "crc32(id) % 100 < 15 is held out",
    "split_check": all((zlib.crc32(m["id"].encode()) % 100 < 15) == (m["id"] in test) for m in metas),
}
(OUT / "dataset.json").write_text(json.dumps(data, indent=1))

# Times in the stage log are UTC clock times from the box.
stages = [l.split(" ", 1) for l in (RUN / "vast-stage.txt").read_text().splitlines() if re.match(r"\d\d:\d\d:\d\d ", l)]
secs = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])
span = (secs(stages[-1][0]) - secs(stages[0][0])) % 86400 if len(stages) > 1 else 0
run = {"stages": [{"utc": t, "stage": s} for t, s in stages], "wall_seconds": span, "train_seconds": res.get("seconds"), "price_per_hour": PRICE, "cost_usd": round(span / 3600 * PRICE, 3)}
(OUT / "run.json").write_text(json.dumps(run, indent=1))

COL = {"model": "#2a6fdb", "copy": "#9a9a9a", "shuffled": "#d9822b"}
NAME = {"model": "Model, true actions", "copy": "Copy last frame", "shuffled": "Model, shuffled actions"}


def chart(series, ylab, xlab, path, xs=None, title=""):
    w, h, l, r, t, b = 640, 360, 56, 16, 34, 44
    vals = [v for s in series.values() for v in s]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    n = max(len(s) for s in series.values())
    xs = xs or list(range(1, n + 1))
    X = lambda i: l + (w - l - r) * (xs[i] - xs[0]) / ((xs[-1] - xs[0]) or 1)
    Y = lambda v: t + (h - t - b) * (1 - (v - lo) / (hi - lo))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif" font-size="12">', f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{l}" y="20" font-size="14" font-weight="600">{title}</text>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        o.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eee"/><text x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.3g}</text>')
    for k in range(5):
        i = round(k * (len(xs) - 1) / 4)
        o.append(f'<text x="{X(i):.1f}" y="{h - b + 18}" text-anchor="middle" fill="#555">{xs[i]:g}</text>')
    o.append(f'<text x="{(l + w - r) / 2}" y="{h - 8}" text-anchor="middle" fill="#333">{xlab}</text>')
    o.append(f'<text x="14" y="{(t + h - b) / 2}" transform="rotate(-90 14 {(t + h - b) / 2})" text-anchor="middle" fill="#333">{ylab}</text>')
    for j, (k, s) in enumerate(series.items()):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{COL.get(k, "#2a6fdb")}" stroke-width="2"/>')
        if len(series) > 1:
            o.append(f'<rect x="{w - r - 190}" y="{t + 6 + j * 18}" width="12" height="3" fill="{COL[k]}"/><text x="{w - r - 172}" y="{t + 11 + j * 18}" fill="#333">{NAME[k]}</text>')
    o.append("</svg>")
    path.write_text("\n".join(o))


chart({k: ev["curve"][k]["ssim"] for k in COL}, "SSIM", "frames ahead (10 fps)", OUT / "figures" / "ssim-by-horizon.svg", title="Held-out levels: SSIM by frames ahead")
chart({k: ev["curve"][k]["psnr"] for k in COL}, "PSNR (dB)", "frames ahead (10 fps)", OUT / "figures" / "psnr-by-horizon.svg", title="Held-out levels: PSNR by frames ahead")
if loss:
    chart({"model": [v for _, v in loss]}, "loss", "training step", OUT / "figures" / "training-loss.svg", xs=[s for s, _ in loss], title="Training loss (L1 + 0.5 x (1 - SSIM))")

for f in sorted((RUN / "wm-eval-vast" / "samples").iterdir()):
    shutil.copy(f, OUT / "samples" / f.name)
shutil.copy(RUN / "wm-eval-vast" / "eval.json", OUT / "eval.json")
shutil.copy(RUN / "wm-model-vast" / "results.json", OUT / "train-results.json")
shutil.copy(RUN / "wm-train-vast.log", OUT / "train.log")
if (RUN / "vast-env.txt").exists():
    shutil.copy(RUN / "vast-env.txt", OUT / "environment.txt")

rows = ["| Ahead | Model SSIM (95% CI) | Copy-last SSIM | Shuffled actions SSIM | Gain over copy (95% CI) | Beats copy | Model PSNR | Copy PSNR |", "|---|---|---|---|---|---|---|---|"]
for h, m in ev["at_horizon"].items():
    c, g = m["model_ssim_ci"], m["gain_over_copy_ci"]
    rows.append(f"| {int(h) / 10:.1f} s | {m['model_ssim']:.3f} ({c[0]:.3f} to {c[1]:.3f}) | {m['copy_ssim']:.3f} | {m['shuffled_ssim']:.3f} | +{m['gain_over_copy']:.3f} ({g[0]:+.3f} to {g[1]:+.3f}) | {m['beats_copy'] * 100:.0f}% | {m['model_psnr']:.2f} dB | {m['copy_psnr']:.2f} dB |")
(OUT / "results-table.md").write_text("\n".join(rows) + "\n")

# Checksums of everything in the folder, written last.
sums = []
for f in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
    sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(OUT)}")
(OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
print(json.dumps({"dataset": data, "run": run}, indent=1))
print("\n".join(rows))
