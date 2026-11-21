from __future__ import annotations

# Modified for BeziCast: Bezier inference integration and portable loading.
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from huggingface_hub import hf_hub_download
from imwatermark import WatermarkEncoder
from PIL import ExifTags, Image
from safetensors.torch import load_file as load_sft

from flux.model import Flux, FluxParams
from flux.modules.autoencoder import AutoEncoder, AutoEncoderParams
from flux.modules.conditioner import HFEmbedder

DEFAULT_PRETRAINED_ROOT = Path(
    os.getenv(
        "FLUX_PRETRAINED_DIR",
        "./weights/flux1",
    )
)


def _existing_path(value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    return str(path) if path.exists() else None


def _existing_env_file(var_name: str) -> str | None:
    value = _existing_path(os.getenv(var_name))
    if value is None:
        return None
    return value if Path(value).is_file() else None


def _existing_env_dir(var_name: str) -> str | None:
    value = _existing_path(os.getenv(var_name))
    if value is None:
        return None
    return value if Path(value).is_dir() else None


def _default_file(*parts: str) -> str | None:
    path = DEFAULT_PRETRAINED_ROOT.joinpath(*parts)
    return str(path) if path.exists() else None


def _default_dir(*parts: str) -> str | None:
    path = DEFAULT_PRETRAINED_ROOT.joinpath(*parts)
    return str(path) if path.is_dir() else None


def save_image(
    nsfw_classifier,
    name: str,
    output_name: str,
    idx: int,
    x: torch.Tensor,
    add_sampling_metadata: bool,
    prompt: str,
    nsfw_threshold: float = 0.85,
) -> int:
    fn = output_name.format(idx=idx)
    print(f"Saving {fn}")
    # bring into PIL format and save
    x = x.clamp(-1, 1)
    x = embed_watermark(x.float())
    x = rearrange(x[0], "c h w -> h w c")

    img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
    nsfw_score = [x["score"] for x in nsfw_classifier(img) if x["label"] == "nsfw"][0]

    if nsfw_score < nsfw_threshold:
        exif_data = Image.Exif()
        exif_data[ExifTags.Base.Software] = "AI generated;txt2img;flux"
        exif_data[ExifTags.Base.Make] = "Black Forest Labs"
        exif_data[ExifTags.Base.Model] = name
        if add_sampling_metadata:
            exif_data[ExifTags.Base.ImageDescription] = prompt
        img.save(fn, exif=exif_data, quality=95, subsampling=0)
        idx += 1
    else:
        print("Your generated image may contain NSFW content.")

    return idx


@dataclass
class ModelSpec:
    params: FluxParams
    ae_params: AutoEncoderParams
    ckpt_path: str | None
    ae_path: str | None
    repo_id: str | None
    repo_flow: str | None
    repo_ae: str | None


configs = {
    "flux-dev": ModelSpec(
        repo_id="black-forest-labs/FLUX.1-dev",
        repo_flow="flux1-dev.safetensors",
        repo_ae="ae.safetensors",
        ckpt_path=_existing_env_file("FLUX_DEV")
        or _default_file("flux1-dev", "flux1-dev.safetensors"),
        params=FluxParams(
            in_channels=64,
            out_channels=64,
            vec_in_dim=768,
            context_in_dim=4096,
            hidden_size=3072,
            mlp_ratio=4.0,
            num_heads=24,
            depth=19,
            depth_single_blocks=38,
            axes_dim=[16, 56, 56],
            theta=10000,
            qkv_bias=True,
            guidance_embed=True,
        ),
        ae_path=_existing_env_file("AE") or _default_file("flux1-dev", "ae.safetensors"),
        ae_params=AutoEncoderParams(
            resolution=256,
            in_channels=3,
            ch=128,
            out_ch=3,
            ch_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            z_channels=16,
            scale_factor=0.3611,
            shift_factor=0.1159,
        ),
    )
}


def print_load_warning(missing: list[str], unexpected: list[str]) -> None:
    if len(missing) > 0 and len(unexpected) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
        print("\n" + "-" * 79 + "\n")
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))
    elif len(missing) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
    elif len(unexpected) > 0:
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))


def load_flow_model(
    name: str, device: str | torch.device = "cuda", hf_download: bool = True, verbose: bool = False
) -> Flux:
    if name != "flux-dev":
        raise ValueError("This release supports FLUX.1-dev.")
    ckpt_path = configs[name].ckpt_path
    if ckpt_path is None and hf_download:
        ckpt_path = hf_hub_download(configs[name].repo_id, configs[name].repo_flow)
    if ckpt_path is None:
        raise FileNotFoundError("FLUX.1-dev checkpoint is required.")
    print("Loading FLUX.1-dev")
    with torch.device("meta"):
        model = Flux(configs[name].params).to(torch.bfloat16)
    sd = load_sft(ckpt_path, device=str(device))
    model.load_state_dict(sd, strict=True, assign=True)
    return model


def load_t5(device: str | torch.device = "cuda", max_length: int = 512) -> HFEmbedder:
    # max length 64, 128, 256 and 512 should work (if your sequence is short enough)
    t5_path = _existing_env_dir("FLUX_T5") or _default_dir("t5-v1_1-xxl") or "google/t5-v1_1-xxl"
    return HFEmbedder(t5_path, max_length=max_length, torch_dtype=torch.bfloat16).to(device)


def load_clip(device: str | torch.device = "cuda") -> HFEmbedder:
    clip_path = (
        _existing_env_dir("FLUX_CLIP")
        or _default_dir("clip-vit-large-patch14")
        or "openai/clip-vit-large-patch14"
    )
    return HFEmbedder(clip_path, max_length=77, torch_dtype=torch.bfloat16).to(device)


def load_ae(
    name: str, device: str | torch.device = "cuda", hf_download: bool = True
) -> AutoEncoder:
    ckpt_path = configs[name].ae_path
    if ckpt_path is None and hf_download:
        ckpt_path = hf_hub_download(configs[name].repo_id, configs[name].repo_ae)
    if ckpt_path is None:
        raise FileNotFoundError("FLUX autoencoder checkpoint is required.")
    print("Loading FLUX autoencoder")
    with torch.device("meta"):
        ae = AutoEncoder(configs[name].ae_params)
    sd = load_sft(ckpt_path, device=str(device))
    ae.load_state_dict(sd, strict=True, assign=True)
    return ae


class WatermarkEmbedder:
    def __init__(self, watermark):
        self.watermark = watermark
        self.num_bits = len(WATERMARK_BITS)
        self.encoder = WatermarkEncoder()
        self.encoder.set_watermark("bits", self.watermark)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """
        Adds a predefined watermark to the input image

        Args:
            image: ([N,] B, RGB, H, W) in range [-1, 1]

        Returns:
            same as input but watermarked
        """
        image = 0.5 * image + 0.5
        squeeze = len(image.shape) == 4
        if squeeze:
            image = image[None, ...]
        n = image.shape[0]
        image_np = rearrange((255 * image).detach().cpu(), "n b c h w -> (n b) h w c").numpy()[
            :, :, :, ::-1
        ]
        # torch (b, c, h, w) in [0, 1] -> numpy (b, h, w, c) [0, 255]
        # watermarking libary expects input as cv2 BGR format
        for k in range(image_np.shape[0]):
            image_np[k] = self.encoder.encode(image_np[k], "dwtDct")
        image = torch.from_numpy(
            rearrange(image_np[:, :, :, ::-1], "(n b) h w c -> n b c h w", n=n)
        ).to(image.device)
        image = torch.clamp(image / 255, min=0.0, max=1.0)
        if squeeze:
            image = image[0]
        image = 2 * image - 1
        return image


# A fixed 48-bit message that was chosen at random
WATERMARK_MESSAGE = 0b001010101111111010000111100111001111010100101110
# bin(x)[2:] gives bits of x as str, use int to convert them to 0/1
WATERMARK_BITS = [int(bit) for bit in bin(WATERMARK_MESSAGE)[2:]]
embed_watermark = WatermarkEmbedder(WATERMARK_BITS)
