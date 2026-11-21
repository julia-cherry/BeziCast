"""BeziCast image and video inference with fixed public presets."""

from __future__ import annotations
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["flux1", "hunyuan-video"], required=True)
    p.add_argument("--preset", choices=["quality", "fast", "turbo"], default="quality")
    p.add_argument("--prompt", required=True)
    p.add_argument("--weights", type=Path, help="Local model weight directory.")
    p.add_argument("--output", type=Path, help="Output .png or .mp4 path.")
    p.add_argument("--seed", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--frames", type=int, help="HunyuanVideo only; must be 4k+1.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--dry-run", action="store_true", help="Print the effective preset without loading models."
    )
    return p.parse_args()


def resolve(args):
    cfg = json.loads((ROOT / "configs" / args.model / (args.preset + ".json")).read_text())
    for option, key in [
        ("seed", "seed"),
        ("width", "width"),
        ("height", "height"),
        ("steps", "num_steps"),
        ("frames", "frames"),
    ]:
        value = getattr(args, option)
        if value is not None:
            cfg["inference"][key] = value
    x = cfg["inference"]
    if args.frames is not None and args.model == "flux1":
        raise ValueError("--frames is only supported by HunyuanVideo")
    if not args.prompt.strip():
        raise ValueError("Prompt must not be empty")
    if any(x[k] <= 0 or x[k] % 16 for k in ["width", "height"]):
        raise ValueError("Width and height must be positive multiples of 16")
    if x["num_steps"] < 1:
        raise ValueError("Steps must be positive")
    if x["seed"] < 0:
        raise ValueError("Seed must be non-negative")
    if args.model == "hunyuan-video" and (x["frames"] < 1 or (x["frames"] - 1) % 4):
        raise ValueError("Frames must be 4k+1")
    args.weights = (args.weights or ROOT / "weights" / args.model).resolve()
    args.output = (
        args.output
        or Path("outputs") / (args.model + (".png" if args.model == "flux1" else ".mp4"))
    ).resolve()
    expected = ".png" if args.model == "flux1" else ".mp4"
    if args.output.suffix.lower() != expected:
        raise ValueError("Output must end with " + expected)
    return cfg


def require_files(root, paths):
    missing = [str(root / p) for p in paths if not (root / p).exists()]
    if missing:
        raise FileNotFoundError("Missing model resources:\n" + "\n".join(missing))


def require_backend_dependencies(model):
    if model == "flux1":
        module = "imwatermark"
        instructions = "python -m pip install --no-deps invisible-watermark==0.2.0"
    else:
        module = "flash_attn"
        instructions = (
            "python -m pip install ninja\n"
            "python -m pip install flash-attn==2.7.4.post1 --no-build-isolation"
        )
    try:
        importlib.import_module(module)
    except (ImportError, OSError) as error:
        raise RuntimeError(
            f"Cannot load {module}, required for {model}. "
            "Install the base requirements first, then run:\n"
            f"{instructions}\n"
            f"Original import error: {error}"
        ) from error


def flux(args, cfg):
    require_files(
        args.weights,
        [
            "flux1-dev/flux1-dev.safetensors",
            "flux1-dev/ae.safetensors",
            "t5-v1_1-xxl",
            "clip-vit-large-patch14",
        ],
    )
    for name, rel in [
        ("FLUX_DEV", "flux1-dev/flux1-dev.safetensors"),
        ("AE", "flux1-dev/ae.safetensors"),
        ("FLUX_T5", "t5-v1_1-xxl"),
        ("FLUX_CLIP", "clip-vit-large-patch14"),
    ]:
        os.environ[name] = str(args.weights / rel)
    os.environ["FLUX_PRETRAINED_DIR"] = str(args.weights)
    sys.path.insert(0, str(ROOT / "backends/flux1"))
    import torch
    from einops import rearrange
    from PIL import Image
    from flux.sampling import get_noise, prepare, get_schedule, unpack
    from flux.ideas import denoise_cache
    from flux.util import load_t5, load_clip, load_flow_model, load_ae, embed_watermark

    device = torch.device("cuda")
    x = cfg["inference"]
    t5 = load_t5(device, max_length=512)
    clip = load_clip(device)
    model = load_flow_model("flux-dev", device=device)
    ae = load_ae("flux-dev", device=device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        noise = get_noise(
            1, x["height"], x["width"], device=device, dtype=torch.bfloat16, seed=x["seed"]
        )
        inp = prepare(t5, clip, noise, prompt=[args.prompt])
        ts = get_schedule(x["num_steps"], inp["img"].shape[1], shift=True)
        latent = denoise_cache(
            model, **inp, timesteps=ts, guidance=x["guidance"], cache_kwargs=cfg["cache"]
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pixels = ae.decode(unpack(latent.float(), x["height"], x["width"]))
        pixels = embed_watermark(pixels.clamp(-1, 1).float())
        pixels = rearrange(pixels, "b c h w -> b h w c")
        image = Image.fromarray((127.5 * (pixels[0] + 1)).cpu().byte().numpy())
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    image.save(args.output)
    return seconds


def hunyuan(args, cfg):
    require_files(
        args.weights,
        [
            "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt",
            "hunyuan-video-t2v-720p/vae",
            "text_encoder",
            "text_encoder_2",
        ],
    )
    os.environ["MODEL_BASE"] = str(args.weights)
    sys.path.insert(0, str(ROOT / "backends/hunyuan_video"))
    import torch
    from hyvideo.config import parse_args as backend_args
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid

    x = cfg["inference"]
    argv = [
        "--model-base",
        str(args.weights),
        "--dit-weight",
        str(args.weights / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"),
        "--prompt",
        args.prompt,
        "--seed",
        str(x["seed"]),
        "--video-size",
        str(x["height"]),
        str(x["width"]),
        "--video-length",
        str(x["frames"]),
        "--infer-steps",
        str(x["num_steps"]),
        "--embedded-cfg-scale",
        str(x["guidance"]),
        "--flow-shift",
        "7.0",
        "--flow-reverse",
        "--ulysses-degree",
        "1",
        "--ring-degree",
        "1",
        "--vae-tile-sample-tsize",
        "32",
    ]
    for key, value in cfg["cache"].items():
        if value is False:
            continue
        argv += ["--" + key.replace("_", "-")]
        if value is not True:
            argv.append(str(value))
    old = sys.argv
    try:
        sys.argv = [old[0]] + argv
        opts = backend_args()
    finally:
        sys.argv = old
    sampler = HunyuanVideoSampler.from_pretrained(args.weights, args=opts)
    opts = sampler.args
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = sampler.predict(
        prompt=args.prompt,
        height=x["height"],
        width=x["width"],
        video_length=x["frames"],
        seed=x["seed"],
        negative_prompt=opts.neg_prompt,
        infer_steps=x["num_steps"],
        guidance_scale=opts.cfg_scale,
        num_videos_per_prompt=1,
        flow_shift=opts.flow_shift,
        batch_size=1,
        embedded_guidance_scale=x["guidance"],
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    save_videos_grid(outputs["samples"][0].unsqueeze(0), str(args.output), fps=24)
    return seconds


def main():
    args = parse_args()
    cfg = resolve(args)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable GPU is required.")
    require_backend_dependencies(args.model)
    if not args.overwrite and (args.output.exists() or args.output.with_suffix(".json").exists()):
        raise FileExistsError("Output already exists; choose another path or pass --overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seconds = (flux if args.model == "flux1" else hunyuan)(args, cfg)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(cfg, prompt=args.prompt, elapsed_seconds=seconds), indent=2, ensure_ascii=False
        )
        + "\n"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
