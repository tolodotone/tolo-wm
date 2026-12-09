# Usage: python wm_mg2.py <data> <matrix-game-2 dir> <out>, zero-shot MG2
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
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/wm-bot").resolve()
REPO = Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/Matrix-Game/Matrix-Game-2").resolve()
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "data/wm-mg2").resolve()
WEIGHTS = Path(os.environ.get("MG_WEIGHTS") or REPO / "Matrix-Game-2.0").resolve()
CONFIG = os.environ.get("MG_CONFIG", "configs/inference_yaml/inference_universal.yaml")
CKPT = Path(os.environ.get("MG_CKPT") or WEIGHTS / "base_distilled_model" / "base_distill.safetensors")
# Playback rate we assume for MG2 output; their own exporter writes 12 fps.
MG_FPS = float(os.environ.get("MG_FPS", "12"))
MOUSE_SCALE = float(os.environ.get("MG_MOUSE_SCALE", "1"))
MOUSE_CLIP = float(os.environ.get("MG_MOUSE_CLIP", "0"))
SHUFFLED = os.environ.get("MG_SHUFFLED", "1") == "1"
LIMIT = int(os.environ.get("MG_LIMIT", "0"))
# Every k-th window, so a short run still covers every held-out level.
EVERY = max(1, int(os.environ.get("MG_EVERY", "1")))
SAVE_FULL = os.environ.get("MG_SAVE_FULL", "0") == "1"
COMPILE = os.environ.get("MG_COMPILE", "1") == "1"
SEED = int(os.environ.get("MG_SEED", "42"))

HORIZON, STRIDE, START, CTX = 20, 5, 16, 4
W, H = 128, 72
DATA_FPS = 10
MG_H, MG_W = 352, 640
LOOK_SENS = 0.0022
# Skywork: one mouse unit is 15 degrees of camera turn.
DEG_PER_UNIT = 15.0
KEY_W, KEY_A, KEY_S, KEY_D = 1, 2, 4, 8


def held_out(name):
    return zlib.crc32(name.encode()) % 100 < 15


def rows_of(ep):
    return [json.loads(l) for l in (ep / "actions.jsonl").read_text().splitlines() if l]


def small(ep, i):
    return np.asarray(Image.open(ep / "frames" / f"{i:04d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR))


# Smallest block-aligned latent count whose frames cover the horizon.
def plan():
    j_of = [round((k + 1) * MG_FPS / DATA_FPS) for k in range(HORIZON)]
    lat = math.ceil(max(j_of) / 4) + 1
    lat = math.ceil(lat / 3) * 3
    return j_of, lat, 1 + 4 * (lat - 1)


J_OF, LATENTS, NPIX = plan()


# Frame 0 is the given image; frame j sits j / MG_FPS seconds after it.
def our_step(j):
    return min(HORIZON - 1, max(0, math.ceil(j * DATA_FPS / MG_FPS - 1e-9) - 1))


def mouse_units(deg):
    v = deg / DEG_PER_UNIT * MOUSE_SCALE
    return max(-MOUSE_CLIP, min(MOUSE_CLIP, v)) if MOUSE_CLIP > 0 else v


# Turn inside MG frame j, from our steps by time overlap, total kept.
def turn(acts, j, key, sign):
    lo, hi = (j - 1) / MG_FPS, j / MG_FPS
    deg = 0.0
    for m, a in enumerate(acts):
        part = max(0.0, min(hi, (m + 1) / DATA_FPS) - max(lo, m / DATA_FPS)) * DATA_FPS
        deg += part * math.degrees(sign * a[key] * LOOK_SENS)
    return deg


# Keys are [W, S, A, D]; mouse is [pitch up, yaw right] per MG frame.
def conditions(prev, acts):
    keys = np.zeros((NPIX, 4), np.float32)
    mouse = np.zeros((NPIX, 2), np.float32)
    for j in range(NPIX):
        a = prev if j == 0 else acts[our_step(j)]
        k = a["k"]
        keys[j] = [bool(k & KEY_W), bool(k & KEY_S), bool(k & KEY_A), bool(k & KEY_D)]
        if j > 0:
            mouse[j] = [mouse_units(turn(acts, j, "dy", -1)), mouse_units(turn(acts, j, "dx", 1))]
    return keys, mouse


eps = [p for p in sorted(DATA.iterdir()) if (p / "meta.json").exists() and held_out(p.name)]
episodes = [(p, rows_of(p)) for p in eps]
windows = [(i, s) for i, (_, r) in enumerate(episodes) for s in range(START, len(r) - HORIZON + 1, STRIDE)]
# Same draw order as wm_eval.py, so shuffled pairs match its control.
rng = random.Random(11)
others = [rng.choice([j for j in range(len(windows)) if windows[j][0] != i] or [wi]) for wi, (i, _) in enumerate(windows)]
todo = list(range(0, len(windows), EVERY))[: LIMIT or None]
print(json.dumps({"episodes": len(episodes), "windows": len(windows), "running": len(todo), "latents": LATENTS, "mg_frames": NPIX, "frame_map": J_OF}), flush=True)

sys.path.insert(0, str(REPO))
os.chdir(REPO)
from demo_utils.vae_block3 import VAEDecoderWrapper
from pipeline import CausalInferencePipeline
from utils.wan_wrapper import WanDiffusionWrapper
from wan.vae.wanx_vae import get_wanx_vae_wrapper

dev = torch.device("cuda")
dt = torch.bfloat16
cfg = OmegaConf.load(CONFIG)
MODE = cfg.pop("mode")
assert MODE == "universal", "only the universal model takes mouse input"
gen_model = WanDiffusionWrapper(**getattr(cfg, "model_kwargs", {}), is_causal=True)
decoder = VAEDecoderWrapper()
vae_sd = torch.load(WEIGHTS / "Wan2.1_VAE.pth", map_location="cpu")
decoder.load_state_dict({k: v for k, v in vae_sd.items() if "decoder." in k or "conv2" in k})
decoder.to(dev, torch.float16).requires_grad_(False).eval()
if COMPILE:
    decoder.compile(mode="max-autotune-no-cudagraphs")
pipe = CausalInferencePipeline(cfg, generator=gen_model, vae_decoder=decoder)
pipe.generator.load_state_dict(load_file(str(CKPT)))
pipe = pipe.to(device=dev, dtype=dt)
pipe.vae_decoder.to(torch.float16)
vae = get_wanx_vae_wrapper(str(WEIGHTS), torch.float16)
vae.requires_grad_(False)
vae.eval()
vae = vae.to(dev, dt)


# Stretch 320x180 to 640x352 and back, a 2% squash with no crop.
@torch.no_grad()
def encode(img):
    x = np.asarray(img.convert("RGB").resize((MG_W, MG_H), Image.BILINEAR)).astype(np.float32) / 127.5 - 1
    x = torch.from_numpy(x).permute(2, 0, 1)[None, :, None].to(dev, dt)
    pad = torch.zeros_like(x).repeat(1, 1, 4 * (LATENTS - 1), 1, 1)
    lat = vae.encode(torch.cat([x, pad], 2), device=dev, tiled=True, tile_size=[44, 80], tile_stride=[23, 38]).to(dev)
    mask = torch.ones_like(lat)
    mask[:, :, 1:] = 0
    return torch.cat([mask[:, :4], lat], 1).to(dt), vae.clip.encode_video(x).to(dt)


@torch.no_grad()
def generate(cond, ctx, keys, mouse, seed):
    torch.manual_seed(seed)
    noise = torch.randn([1, 16, LATENTS, MG_H // 8, MG_W // 8], device=dev, dtype=dt)
    d = {"cond_concat": cond, "visual_context": ctx, "keyboard_cond": torch.from_numpy(keys)[None].to(dev, dt), "mouse_cond": torch.from_numpy(mouse)[None].to(dev, dt)}
    video = torch.cat(pipe.inference(noise=noise, conditional_dict=d, return_latents=False, mode=MODE), dim=1)[0]
    return ((video.float() + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def shrink(f):
    return np.asarray(Image.fromarray(f).resize((W, H), Image.BILINEAR))


def pick(full):
    return np.stack([shrink(full[j]) for j in J_OF])


OUT.mkdir(parents=True, exist_ok=True)
index_path = OUT / "index.json"
done = {w["window"]: w for w in json.loads(index_path.read_text())["windows"]} if index_path.exists() else {}
header = {
    "model": "Matrix-Game-2.0 universal", "config": CONFIG, "checkpoint": str(CKPT), "repo": str(REPO),
    "mg_fps": MG_FPS, "data_fps": DATA_FPS, "latents": LATENTS, "mg_frames": NPIX, "frame_map": J_OF,
    "mouse_scale": MOUSE_SCALE, "mouse_clip": MOUSE_CLIP, "deg_per_unit": DEG_PER_UNIT, "look_sens": LOOK_SENS,
    "size": [W, H], "mg_size": [MG_W, MG_H], "horizon": HORIZON, "stride": STRIDE, "start": START, "context_frames_used": 1, "every": EVERY,
    "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "seed": SEED,
}
t_all = time.time()
for n, wi in enumerate(todo):
    if wi in done and (OUT / done[wi]["pred"]).exists():
        continue
    i, s = windows[wi]
    ep, rows = episodes[i]
    t0 = time.time()
    cond, ctx = encode(Image.open(ep / "frames" / f"{rows[s - 1]['frame']:04d}.jpg"))
    acts = [r["action"] for r in rows[s : s + HORIZON]]
    keys, mouse = conditions(rows[s - 1]["action"], acts)
    full = generate(cond, ctx, keys, mouse, SEED + wi)
    tag = f"w{wi:04d}"
    np.save(OUT / f"{tag}.npy", pick(full))
    np.save(OUT / f"{tag}-truth.npy", np.stack([small(ep, rows[s + k]["frame"]) for k in range(HORIZON)]))
    np.save(OUT / f"{tag}-recon.npy", shrink(full[0]))
    if SAVE_FULL:
        np.save(OUT / f"{tag}-full.npy", full)
    entry = {"window": wi, "episode": ep.name, "start": s, "pred": f"{tag}.npy", "truth": f"{tag}-truth.npy", "recon": f"{tag}-recon.npy"}
    if SHUFFLED:
        oi, os_ = windows[others[wi]]
        o_acts = [r["action"] for r in episodes[oi][1][os_ : os_ + HORIZON]]
        k2, m2 = conditions(rows[s - 1]["action"], o_acts)
        np.save(OUT / f"{tag}-shuf.npy", pick(generate(cond, ctx, k2, m2, SEED + wi)))
        entry.update({"shuffled": f"{tag}-shuf.npy", "other_window": others[wi]})
    entry["seconds"] = round(time.time() - t0, 2)
    done[wi] = entry
    header["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    index_path.write_text(json.dumps({**header, "windows": [done[k] for k in sorted(done)]}, indent=1))
    print(f"{n + 1}/{len(todo)} {ep.name}@{s} {entry['seconds']}s peak {header['peak_gb']} GB", flush=True)
print(json.dumps({"windows": len(done), "minutes": round((time.time() - t_all) / 60, 1), "peak_gb": header.get("peak_gb")}))
