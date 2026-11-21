from __future__ import annotations

# Modified for BeziCast: Bezier inference integration and portable loading.
import argparse
from .constants import *
import re
from .modules.models import HUNYUAN_VIDEO_CONFIG


def parse_args(namespace=None):
    parser = argparse.ArgumentParser(description="HunyuanVideo inference script")

    parser = add_network_args(parser)
    parser = add_extra_models_args(parser)
    parser = add_denoise_schedule_args(parser)
    parser = add_inference_args(parser)
    parser = add_parallel_args(parser)

    args = parser.parse_args(namespace=namespace)
    args = sanity_check_args(args)

    return args


def add_network_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="HunyuanVideo network args")

    # Main model
    group.add_argument(
        "--model",
        type=str,
        choices=list(HUNYUAN_VIDEO_CONFIG.keys()),
        default="HYVideo-T/2-cfgdistill",
    )
    group.add_argument(
        "--latent-channels",
        type=str,
        default=16,
        help="Number of latent channels of DiT. If None, it will be determined by `vae`. If provided, "
        "it still needs to match the latent channels of the VAE model.",
    )
    group.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=PRECISIONS,
        help="Precision mode. Options: fp32, fp16, bf16. Applied to the backbone model and optimizer.",
    )

    # RoPE
    group.add_argument("--rope-theta", type=int, default=256, help="Theta used in RoPE.")
    return parser


def add_extra_models_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        title="Extra models args, including vae, text encoders and tokenizers)"
    )

    # - VAE
    group.add_argument(
        "--vae",
        type=str,
        default="884-16c-hy",
        choices=list(VAE_PATH),
        help="Name of the VAE model.",
    )
    group.add_argument(
        "--vae-precision",
        type=str,
        default="fp16",
        choices=PRECISIONS,
        help="Precision mode for the VAE model.",
    )
    group.add_argument(
        "--vae-tiling",
        action="store_true",
        help="Enable tiling for the VAE model to save GPU memory.",
    )
    group.set_defaults(vae_tiling=True)
    group.add_argument(
        "--vae-tile-sample-size",
        type=int,
        default=None,
        help="Override VAE spatial tile sample size for tiled decode/encode.",
    )
    group.add_argument(
        "--vae-tile-sample-tsize",
        type=int,
        default=None,
        help="Override VAE temporal tile sample size for tiled decode/encode.",
    )

    group.add_argument(
        "--text-encoder",
        type=str,
        default="llm",
        choices=list(TEXT_ENCODER_PATH),
        help="Name of the text encoder model.",
    )
    group.add_argument(
        "--text-encoder-precision",
        type=str,
        default="fp16",
        choices=PRECISIONS,
        help="Precision mode for the text encoder model.",
    )
    group.add_argument(
        "--text-states-dim",
        type=int,
        default=4096,
        help="Dimension of the text encoder hidden states.",
    )
    group.add_argument(
        "--text-len", type=int, default=256, help="Maximum length of the text input."
    )
    group.add_argument(
        "--tokenizer",
        type=str,
        default="llm",
        choices=list(TOKENIZER_PATH),
        help="Name of the tokenizer model.",
    )
    group.add_argument(
        "--prompt-template",
        type=str,
        default="dit-llm-encode",
        choices=PROMPT_TEMPLATE,
        help="Image prompt template for the decoder-only text encoder model.",
    )
    group.add_argument(
        "--prompt-template-video",
        type=str,
        default="dit-llm-encode-video",
        choices=PROMPT_TEMPLATE,
        help="Video prompt template for the decoder-only text encoder model.",
    )
    group.add_argument(
        "--hidden-state-skip-layer",
        type=int,
        default=2,
        help="Skip layer for hidden states.",
    )
    group.add_argument(
        "--apply-final-norm",
        action="store_true",
        help="Apply final normalization to the used text encoder hidden states.",
    )

    # - CLIP
    group.add_argument(
        "--text-encoder-2",
        type=str,
        default="clipL",
        choices=list(TEXT_ENCODER_PATH),
        help="Name of the second text encoder model.",
    )
    group.add_argument(
        "--text-encoder-precision-2",
        type=str,
        default="fp16",
        choices=PRECISIONS,
        help="Precision mode for the second text encoder model.",
    )
    group.add_argument(
        "--text-states-dim-2",
        type=int,
        default=768,
        help="Dimension of the second text encoder hidden states.",
    )
    group.add_argument(
        "--tokenizer-2",
        type=str,
        default="clipL",
        choices=list(TOKENIZER_PATH),
        help="Name of the second tokenizer model.",
    )
    group.add_argument(
        "--text-len-2",
        type=int,
        default=77,
        help="Maximum length of the second text input.",
    )

    return parser


def add_denoise_schedule_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Denoise schedule args")

    group.add_argument(
        "--denoise-type",
        type=str,
        default="flow",
        help="Denoise type for noised inputs.",
    )

    # Flow Matching
    group.add_argument(
        "--flow-shift",
        type=float,
        default=7.0,
        help="Shift factor for flow matching schedulers.",
    )
    group.add_argument(
        "--flow-reverse",
        action="store_true",
        help="If reverse, learning/sampling from t=1 -> t=0.",
    )
    group.add_argument(
        "--flow-solver",
        type=str,
        default="euler",
        help="Solver for flow matching.",
    )
    group.add_argument(
        "--use-linear-quadratic-schedule",
        action="store_true",
        help="Use linear quadratic schedule for flow matching."
        "Following MovieGen (https://ai.meta.com/static-resource/movie-gen-research-paper)",
    )
    group.add_argument(
        "--linear-schedule-end",
        type=int,
        default=25,
        help="End step for linear quadratic schedule for flow matching.",
    )

    return parser


def add_inference_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Inference args")

    # ======================== Model loads ========================
    group.add_argument(
        "--model-base",
        type=str,
        default="ckpts",
        help="Root path of all the models, including t2v models and extra models.",
    )
    group.add_argument(
        "--dit-weight",
        type=str,
        default="ckpts/hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt",
        help="Path to the HunyuanVideo model. If None, search the model in the args.model_root."
        "1. If it is a file, load the model directly."
        "2. If it is a directory, search the model in the directory. Support two types of models: "
        "1) named `pytorch_model_*.pt`"
        "2) named `*_model_states.pt`, where * can be `mp_rank_00`.",
    )
    group.add_argument(
        "--model-resolution",
        type=str,
        default="540p",
        choices=["540p", "720p"],
        help="Root path of all the models, including t2v models and extra models.",
    )
    group.add_argument(
        "--load-key",
        type=str,
        default="module",
        help="Key to load the model states. 'module' for the main model, 'ema' for the EMA model.",
    )
    group.add_argument(
        "--use-cpu-offload",
        action="store_true",
        help="Use CPU offload for the model load.",
    )

    # ======================== Inference general setting ========================
    group.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference and evaluation.",
    )
    group.add_argument(
        "--infer-steps",
        type=int,
        default=50,
        help="Number of denoising steps for inference.",
    )
    group.add_argument(
        "--disable-autocast",
        action="store_true",
        help="Disable autocast for denoising loop and vae decoding in pipeline sampling.",
    )
    group.add_argument(
        "--save-path",
        type=str,
        default="./results",
        help="Path to save the generated samples.",
    )
    group.add_argument(
        "--save-path-suffix",
        type=str,
        default="",
        help="Suffix for the directory of saved samples.",
    )
    group.add_argument(
        "--name-suffix",
        type=str,
        default="",
        help="Suffix for the names of saved samples.",
    )
    group.add_argument(
        "--num-videos",
        type=int,
        default=1,
        help="Number of videos to generate for each prompt.",
    )
    # ---sample size---
    group.add_argument(
        "--video-size",
        type=int,
        nargs="+",
        default=(720, 1280),
        help="Video size for training. If a single value is provided, it will be used for both height "
        "and width. If two values are provided, they will be used for height and width "
        "respectively.",
    )
    group.add_argument(
        "--video-length",
        type=int,
        default=129,
        help="How many frames to sample from a video. if using 3d vae, the number should be 4n+1",
    )
    # --- prompt ---
    group.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt for sampling during evaluation.",
    )
    group.add_argument("--seed", type=int, default=None, help="Seed for evaluation.")

    # Classifier-Free Guidance
    group.add_argument("--neg-prompt", type=str, default=None, help="Negative prompt for sampling.")
    group.add_argument(
        "--cfg-scale", type=float, default=1.0, help="Classifier free guidance scale."
    )
    group.add_argument(
        "--embedded-cfg-scale",
        type=float,
        default=6.0,
        help="Embeded classifier free guidance scale.",
    )

    group.add_argument(
        "--reproduce",
        action="store_true",
        help="Enable reproducibility by setting random seeds and deterministic algorithms.",
    )

    group.add_argument(
        "--cache-mode",
        type=str,
        default="our_bezier",
        choices=["full", "our_bezier"],
        help="Cache predictor mode. full computes every denoising step without cache.",
    )
    group.add_argument(
        "--fit-window",
        type=int,
        default=6,
        help="Hidden-state Bezier history window length for --cache-mode our_bezier.",
    )
    group.add_argument(
        "--fresh-threshold",
        type=int,
        default=5,
        help="Full-compute interval for cache modes; for our_bezier this is the Bezier refresh window.",
    )
    group.add_argument(
        "--bezier-u-max",
        type=float,
        default=1.5,
        help="Clamp for Bezier extrapolation parameter u.",
    )
    group.add_argument(
        "--bezier-blend-alpha",
        type=float,
        default=1.0,
        help="Bezier weight in a mixture with linear extrapolation of the last two real hidden states.",
    )
    group.add_argument(
        "--bezier-ridge-lambda",
        type=float,
        default=5e-1,
        help="Ridge regularization strength for hidden-state Bezier fitting.",
    )
    group.add_argument(
        "--bezier-num-control-points",
        type=int,
        default=4,
        help="Number of Bezier control points for hidden-state prediction.",
    )
    group.add_argument(
        "--bezier-coordinate-mode",
        type=str,
        default="t",
        choices=["t", "step", "logsnr"],
        help="Coordinate used as the hidden-state Bezier curve parameter.",
    )
    group.add_argument(
        "--bezier-simplex-guardrail",
        action="store_true",
        help="Enable convex-hull guardrail by projecting risky equivalent Bezier weights to the simplex.",
    )
    group.add_argument(
        "--bezier-guardrail-l1-threshold",
        type=float,
        default=2.5,
        help="Activate the simplex guardrail when the equivalent-weight L1 norm exceeds this value.",
    )
    group.add_argument(
        "--bezier-guardrail-negative-threshold",
        type=float,
        default=0.5,
        help="Activate the simplex guardrail when negative equivalent-weight mass exceeds this value.",
    )
    group.add_argument(
        "--bezier-guardrail-max-beta",
        type=float,
        default=0.3,
        help="Maximum soft-blending weight toward the simplex-projected convex combination.",
    )
    group.add_argument(
        "--bezier-guardrail-mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "fixed", "hard"],
        help="Repair rule after risk activation: continuous adaptive beta, fixed beta, or hard simplex projection.",
    )
    group.add_argument(
        "--bezier-guardrail-fixed-beta",
        type=float,
        default=0.0,
        help="Fixed blend weight used when --bezier-guardrail-mode=fixed.",
    )
    group.add_argument(
        "--first-enhance-override",
        type=int,
        default=None,
        help="Override the number of initial full-compute warmup steps.",
    )
    group.add_argument(
        "--hidden-state-start-step",
        type=int,
        default=5,
        help="First step allowed to use hidden-state Bezier prediction.",
    )

    group.add_argument(
        "--num-videos-per-prompt",
        type=str,
        default=5,
        help="Number of videos to generate per prompt.",
    )

    group.add_argument(
        "--index-start",
        type=int,
        default=0,
        help="Start index of prompts to process (inclusive).",
    )

    group.add_argument(
        "--index-end",
        type=int,
        default=0,
        help="End index of prompts to process (inclusive).",
    )

    return parser


def add_parallel_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Parallel args")

    # ======================== Model loads ========================
    group.add_argument(
        "--ulysses-degree",
        type=int,
        default=1,
        help="Ulysses degree.",
    )
    group.add_argument(
        "--ring-degree",
        type=int,
        default=1,
        help="Ulysses degree.",
    )

    return parser


def sanity_check_args(args):
    # VAE channels
    vae_pattern = r"\d{2,3}-\d{1,2}c-\w+"
    if not re.match(vae_pattern, args.vae):
        raise ValueError(
            f"Invalid VAE model: {args.vae}. Must be in the format of '{vae_pattern}'."
        )
    vae_channels = int(args.vae.split("-")[1][:-1])
    if args.latent_channels is None:
        args.latent_channels = vae_channels
    if vae_channels != args.latent_channels:
        raise ValueError(
            f"Latent channels ({args.latent_channels}) must match the VAE channels ({vae_channels})."
        )
    if args.fit_window < 1:
        raise ValueError("--fit-window must be >= 1.")
    if args.fresh_threshold < 1:
        raise ValueError("--fresh-threshold must be >= 1.")
    if args.bezier_u_max <= 0:
        raise ValueError("--bezier-u-max must be > 0.")
    if not 0.0 <= args.bezier_blend_alpha <= 1.0:
        raise ValueError("--bezier-blend-alpha must be in [0, 1].")
    if args.bezier_ridge_lambda < 0:
        raise ValueError("--bezier-ridge-lambda must be >= 0.")
    if args.bezier_num_control_points < 4:
        raise ValueError("--bezier-num-control-points must be >= 4.")
    if args.bezier_guardrail_l1_threshold <= 0:
        raise ValueError("--bezier-guardrail-l1-threshold must be > 0.")
    if args.bezier_guardrail_negative_threshold < 0:
        raise ValueError("--bezier-guardrail-negative-threshold must be >= 0.")
    if not 0 <= args.bezier_guardrail_max_beta <= 1:
        raise ValueError("--bezier-guardrail-max-beta must be in [0, 1].")
    if not 0 <= args.bezier_guardrail_fixed_beta <= 1:
        raise ValueError("--bezier-guardrail-fixed-beta must be in [0, 1].")
    if args.cache_mode == "our_bezier" and args.fit_window < args.bezier_num_control_points:
        raise ValueError(
            "--fit-window must be >= --bezier-num-control-points for --cache-mode our_bezier."
        )
    if args.first_enhance_override is not None and args.first_enhance_override < 1:
        raise ValueError("--first-enhance-override must be >= 1.")
    if args.hidden_state_start_step is not None and args.hidden_state_start_step < 0:
        raise ValueError("--hidden-state-start-step must be >= 0.")
    return args
