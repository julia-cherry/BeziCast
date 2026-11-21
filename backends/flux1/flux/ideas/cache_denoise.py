from __future__ import annotations

# Modified for BeziCast: Bezier inference integration and portable loading.
import torch
from torch import Tensor
from ..model import Flux
from ..modules.cache_functions import cache_init


def denoise_cache(
    model: Flux,
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    timesteps: list[float],
    guidance: float = 4.0,
    cache_kwargs: dict | None = None,
    return_metadata: bool = False,
):
    cache_dic, current = cache_init(timesteps, model_kwargs=cache_kwargs)
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)
    current["num_steps"] = len(timesteps) - 1
    for step, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        current["step"] = step
        current["t"] = t_curr
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        pred = model(
            img=img,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec,
            cache_dic=cache_dic,
            current=current,
            guidance=guidance_vec,
        )
        img = img + (t_prev - t_curr) * pred
    if return_metadata:
        steps = list(dict.fromkeys(current["activated_steps"]))
        return img, {
            "activated_steps": steps,
            "num_full_steps": len(steps),
            "forecast_method": "bezier",
            "forecast_target": "hidden_state",
        }
    return img
