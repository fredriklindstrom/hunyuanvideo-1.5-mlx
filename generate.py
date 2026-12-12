#!/usr/bin/env python3
r"""HunyuanVideo 1.5 (480p) on Apple Silicon, MLX only.

  python generate.py --models-dir ~/models/HunyuanVideo-1.5 --variant 480p_t2v_distilled \
      --prompt "..." --seed 42 --out out/x.mp4
  python generate.py --variant 480p_i2v_step_distilled --image start.png --prompt "..." --out out/y.mp4
      (with HY15_MODELS set instead of --models-dir)

Writes <out>.mp4, <out>.json (settings + measurements) and <out>.latents.npy.
The model weights are not part of this repository and are licensed separately by Tencent: see README.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hy15mlx import loading  # noqa: E402
from hy15mlx.pipeline import DEFAULTS, Settings, generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", help="weights directory from download.sh (default: $HY15_MODELS)")
    ap.add_argument("--variant", required=True, choices=sorted(DEFAULTS))
    ap.add_argument("--prompt", help="prompt text")
    ap.add_argument("--prompt-file", help="read the prompt from a UTF-8 file instead")
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--image", help="start frame (i2v variants)")
    ap.add_argument("--frames", type=int, default=121, help="4k+1; 121 = 5.04 s at 24 fps")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--shift", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--height", type=int, help="t2v only; default is the 640 bucket for 16:9 (480x848)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--no-vae-tiling", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompt = Path(a.prompt_file).read_text(encoding="utf-8").strip() if a.prompt_file else a.prompt
    if not prompt:
        ap.error("--prompt or --prompt-file is required")
    s = Settings(prompt=prompt, variant=a.variant, negative_prompt=a.negative_prompt, image=a.image,
                 frames=a.frames, steps=a.steps, guidance=a.guidance, shift=a.shift, seed=a.seed,
                 height=a.height, width=a.width, fps=a.fps, vae_tiled=not a.no_vae_tiling)
    if a.models_dir:
        loading.set_models_dir(a.models_dir)
    try:
        loading.models_dir()
    except (RuntimeError, FileNotFoundError) as e:
        ap.error(str(e))
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:8.1f}s] {m}", flush=True)  # noqa: E731
    rec = generate(s, Path(a.out), log)
    print(json.dumps({k: rec[k] for k in ("video", "s_per_step", "total", "output")}, indent=2))


if __name__ == "__main__":
    main()
