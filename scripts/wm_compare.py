# Usage: python wm_compare.py <pulled run dir> <out dir> [$ per hour]
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "data/vast2")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../../docs/results/wm-diffusion-idm-v1")
PRICE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
for d in ("figures", "samples/regression-v1", "samples/diffusion", "logs"):
    (OUT / d).mkdir(parents=True, exist_ok=True)

v1 = json.loads((RUN / "eval-v1" / "eval.json").read_text())
dm = json.loads((RUN / "eval-edm-b" / "eval.json").read_text())
idm = json.loads((RUN / "wm-idm" / "results.json").read_text())
COL = {"v1": "#9a9a9a", "edm": "#2a6fdb", "copy": "#d9822b", "f1": "#c1121f", "r2": "#2a6fdb"}
NAME = {"v1": "Regression v1", "edm": "Diffusion (EDM)", "copy": "Copy last frame", "f1": "Key macro F1", "r2": "Mouse dx R2"}


def chart(series, ylab, xlab, path, xs, title, ref=None):
    w, h, l, r, t, b = 640, 360, 56, 16, 34, 44
    vals = [v for s in series.values() for v in s] + ([ref] if ref is not None else [])
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    X = lambda i: l + (w - l - r) * (xs[i] - xs[0]) / ((xs[-1] - xs[0]) or 1)
    Y = lambda v: t + (h - t - b) * (1 - (v - lo) / (hi - lo))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif" font-size="12">', f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{l}" y="20" font-size="14" font-weight="600">{title}</text>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        o.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eee"/><text x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.3g}</text>')
    for i in sorted({round(k * (len(xs) - 1) / 4) for k in range(5)}):
        o.append(f'<text x="{X(i):.1f}" y="{h - b + 18}" text-anchor="middle" fill="#555">{xs[i]:g}</text>')
    o.append(f'<text x="{(l + w - r) / 2}" y="{h - 8}" text-anchor="middle" fill="#333">{xlab}</text>')
    o.append(f'<text x="14" y="{(t + h - b) / 2}" transform="rotate(-90 14 {(t + h - b) / 2})" text-anchor="middle" fill="#333">{ylab}</text>')
    if ref is not None:
        o.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" stroke="#333" stroke-dasharray="4 4"/>')
    for j, (k, s) in enumerate(series.items()):
        o.append(f'<polyline points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s))}" fill="none" stroke="{COL[k]}" stroke-width="2"/>')
        o.append(f'<rect x="{w - r - 170}" y="{t + 6 + j * 18}" width="12" height="3" fill="{COL[k]}"/><text x="{w - r - 152}" y="{t + 11 + j * 18}" fill="#333">{NAME[k]}</text>')
    o.append("</svg>")
    path.write_text("\n".join(o))


hs = list(range(1, 21))
for m, lab in (("lpips", "LPIPS, lower is better"), ("ssim", "SSIM"), ("psnr", "PSNR (dB)"), ("sharp", "sharpness vs engine, 1.0 is as sharp")):
    ser = {"v1": v1["curve"]["model"][m], "edm": dm["curve"]["model"][m]}
    if m != "sharp":
        ser["copy"] = dm["curve"]["copy"][m]
    chart(ser, lab, "frames ahead (10 fps)", OUT / "figures" / f"{m}-by-horizon.svg", hs, f"Held-out levels: {lab}", ref=1.0 if m == "sharp" else None)
mins = [c["minutes_of_play"] for c in idm["curve"]]
chart({"f1": [c["macro_f1"] for c in idm["curve"]], "r2": [c["mouse_dx_r2"] for c in idm["curve"]]}, "score on held-out levels", "minutes of verified play in training", OUT / "figures" / "idm-data-curve.svg", mins, "Inverse dynamics: accuracy by training data")

rows = ["| Ahead | Model | SSIM | PSNR | LPIPS (95% CI) | Sharpness | Beats copy (SSIM) | Action effect on LPIPS |", "|---|---|---|---|---|---|---|---|"]
for h in ("1", "5", "10", "20"):
    for name, e in (("Regression v1", v1), ("Diffusion (EDM)", dm)):
        m = e["at_horizon"][h]
        c = m["model_lpips_ci"]
        rows.append(f"| {int(h) / 10:.1f} s | {name} | {m['model_ssim']:.3f} | {m['model_psnr']:.2f} dB | {m['model_lpips']:.3f} ({c[0]:.3f} to {c[1]:.3f}) | {m['model_sharp']:.2f} | {m['beats_copy'] * 100:.0f}% | +{m['shuffled_lpips'] - m['model_lpips']:.3f} |")
    m = dm["at_horizon"][h]
    rows.append(f"| {int(h) / 10:.1f} s | Copy last frame | {m['copy_ssim']:.3f} | {m['copy_psnr']:.2f} dB | {m['copy_lpips']:.3f} | 1.00 | | |")
idm_rows = ["| Training data | Levels | Frames | Key macro F1 | Exact key set | Mouse dx R2 | Turn direction |", "|---|---|---|---|---|---|---|"]
for c in idm["curve"]:
    idm_rows.append(f"| {c['minutes_of_play']} min | {c['levels']} | {c['frames']} | {c['macro_f1']:.3f} | {c['exact_keys'] * 100:.1f}% | {c['mouse_dx_r2']:.3f} | {c['turn_sign_acc'] * 100:.1f}% |")
key_rows = ["| Key | Share of test frames | F1 | Precision | Recall |", "|---|---|---|---|---|"]
for k, v in idm["curve"][-1]["keys"].items():
    key_rows.append(f"| {k} | {v['share'] * 100:.1f}% | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} |")
(OUT / "results-tables.md").write_text("\n".join(rows) + "\n\n" + "\n".join(idm_rows) + "\n\n" + "\n".join(key_rows) + "\n")

for src, dst in (("eval-v1", "regression-v1"), ("eval-edm-b", "diffusion")):
    for f in sorted((RUN / src / "samples").iterdir()):
        shutil.copy(f, OUT / "samples" / dst / f.name)
shutil.copy(RUN / "eval-v1" / "eval.json", OUT / "eval-regression-v1.json")
shutil.copy(RUN / "eval-edm-b" / "eval.json", OUT / "eval-diffusion.json")
shutil.copy(RUN / "wm-edm-b" / "results.json", OUT / "train-diffusion.json")
shutil.copy(RUN / "wm-idm" / "results.json", OUT / "idm.json")
for f in ("wm-edm-b.log", "wm-idm.log", "edm-stage.txt"):
    if (RUN / f).exists():
        shutil.copy(RUN / f, OUT / "logs" / f)
if (RUN / "env.txt").exists():
    shutil.copy(RUN / "env.txt", OUT / "environment.txt")

stages = [l.split(" ", 1) for l in (RUN / "edm-stage.txt").read_text().splitlines() if re.match(r"\d\d:\d\d:\d\d ", l)]
secs = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])
span = (secs(stages[-1][0]) - secs(stages[0][0])) % 86400
(OUT / "run.json").write_text(json.dumps({"stages": [{"utc": t, "stage": s} for t, s in stages], "wall_seconds": span, "price_per_hour": PRICE, "cost_usd": round(span / 3600 * PRICE, 3)}, indent=1))

# Checksums of everything in the folder, written last.
sums = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(OUT)}" for f in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS")]
(OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
print((OUT / "results-tables.md").read_text())
print(json.dumps({"wall_seconds": span, "cost_usd": round(span / 3600 * PRICE, 3)}))
