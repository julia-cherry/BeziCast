from __future__ import annotations

# Modified for BeziCast: Bezier inference integration and portable loading.

import math
import warnings
from collections import deque
from typing import Dict, List

import torch

HIDDEN_STATE_KEY = "final_hidden_state"


def _num_control_points(cache_dic: Dict) -> int:
    return max(4, int(cache_dic.get("bezier_num_control_points", 4)))


def _as_float(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().item())
    return float(value)


def _coordinate_from_current(cache_dic: Dict, current: Dict) -> float:
    mode = str(cache_dic.get("bezier_coordinate_mode", "t"))
    if mode == "t":
        return _as_float(current.get("t", current["step"]))
    if mode == "step":
        return float(current["step"])
    if mode == "logsnr":
        t = min(
            max(_as_float(current.get("t", current["step"])), 1e-5),
            1.0 - 1e-5,
        )
        return 2.0 * (math.log1p(-t) - math.log(t))
    raise ValueError(f"Unsupported bezier_coordinate_mode: {mode}")


def _ensure_hist_slot(hist_root: Dict, key: str, fit_window: int) -> None:
    if key not in hist_root:
        hist_root[key] = {
            "features": deque(maxlen=fit_window),
            "steps": deque(maxlen=fit_window),
            "times": deque(maxlen=fit_window),
            "warned_short_history": False,
        }


def bernstein_basis(
    u: float,
    *,
    num_control_points: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    degree = num_control_points - 1
    values = [
        math.comb(degree, i) * (u**i) * ((1.0 - u) ** (degree - i))
        for i in range(num_control_points)
    ]
    return torch.tensor(values, device=device, dtype=dtype)


def build_bezier_design_matrix(
    u_values: torch.Tensor | List[float],
    *,
    num_control_points: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not isinstance(u_values, torch.Tensor):
        u_values = torch.tensor(u_values, dtype=torch.float32)
    u = u_values.to(device=device, dtype=torch.float32)
    rows = [
        bernstein_basis(
            float(ui),
            num_control_points=num_control_points,
            device=device,
            dtype=torch.float32,
        )
        for ui in u
    ]
    return torch.stack(rows, dim=0).to(dtype=dtype)


def _compute_solver_operator(A: torch.Tensor, ridge_lambda: float) -> torch.Tensor:
    if ridge_lambda is None or ridge_lambda <= 0:
        return torch.linalg.pinv(A)

    ata = A.transpose(0, 1) @ A
    eye = torch.eye(ata.shape[0], device=A.device, dtype=A.dtype)
    rhs = A.transpose(0, 1)
    try:
        return torch.linalg.solve(ata + float(ridge_lambda) * eye, rhs)
    except Exception:
        return torch.linalg.pinv(A)


def compute_u_for_prediction(
    history_coords: List[float],
    current_coord: float,
    *,
    u_max: float = 1.5,
    eps: float = 1e-8,
) -> float:
    c_first = float(history_coords[0])
    c_last = float(history_coords[-1])
    denom = c_last - c_first
    if abs(denom) < eps:
        return 1.0
    return min((float(current_coord) - c_first) / denom, float(u_max))


def _compute_interpolation_weights(
    *,
    history_coords: List[float],
    current_coord: float,
    device: torch.device,
    u_max: float,
    ridge_lambda: float,
    num_control_points: int,
) -> torch.Tensor:
    coords = torch.tensor(history_coords, device=device, dtype=torch.float32)
    denom = coords[-1] - coords[0]
    if denom.abs() < 1e-8:
        u_hist = torch.full(
            (len(history_coords),),
            0.5,
            device=device,
            dtype=torch.float32,
        )
    else:
        u_hist = (coords - coords[0]) / denom

    design = build_bezier_design_matrix(
        u_hist,
        num_control_points=num_control_points,
        device=device,
        dtype=torch.float32,
    )
    solver = _compute_solver_operator(design, ridge_lambda=ridge_lambda)
    u_pred = compute_u_for_prediction(
        history_coords,
        current_coord,
        u_max=u_max,
    )
    basis = bernstein_basis(
        u_pred,
        num_control_points=num_control_points,
        device=device,
        dtype=torch.float32,
    )
    return basis @ solver


def _project_to_simplex(weights: torch.Tensor) -> torch.Tensor:
    """Project equivalent history weights onto the probability simplex."""
    v = weights.detach().float()
    n = v.numel()
    if n <= 0:
        raise ValueError("Cannot project an empty weight vector to simplex.")
    if n == 1:
        return torch.ones_like(v)

    sorted_v, _ = torch.sort(v, descending=True)
    cssv = torch.cumsum(sorted_v, dim=0) - 1.0
    ind = torch.arange(1, n + 1, device=v.device, dtype=v.dtype)
    cond = sorted_v - cssv / ind > 0
    if bool(cond.any()):
        rho = torch.nonzero(cond, as_tuple=False)[-1, 0]
        theta = cssv[rho] / (rho.to(dtype=v.dtype) + 1.0)
    else:
        theta = cssv[-1] / float(n)
    return torch.clamp(v - theta, min=0.0)


def _simplex_guardrail_beta(cache_dic: Dict, current: Dict, weights: torch.Tensor) -> float:
    if not bool(cache_dic.get("bezier_simplex_guardrail", False)):
        return 0.0

    max_beta = float(cache_dic.get("bezier_guardrail_max_beta", 0.0))
    if max_beta <= 0.0:
        return 0.0

    w = weights.detach().float()
    l1_threshold = max(1e-8, float(cache_dic.get("bezier_guardrail_l1_threshold", 2.5)))
    negative_threshold = float(cache_dic.get("bezier_guardrail_negative_threshold", 0.5))
    l1_risk = max(0.0, (float(w.abs().sum().item()) - l1_threshold) / l1_threshold)
    negative_mass = float(torch.clamp(-w, min=0.0).sum().item())
    if negative_threshold <= 0.0:
        negative_risk = 1.0 if negative_mass > 0.0 else 0.0
    else:
        negative_risk = max(0.0, (negative_mass - negative_threshold) / negative_threshold)
    risk = max(l1_risk, negative_risk)
    mode = str(cache_dic.get("bezier_guardrail_mode", "adaptive")).lower()
    if risk <= 0.0:
        beta = 0.0
    elif mode == "hard":
        beta = 1.0
    elif mode == "fixed":
        beta = min(
            1.0,
            max(0.0, float(cache_dic.get("bezier_guardrail_fixed_beta", 0.0))),
        )
    else:
        beta = min(max_beta, risk * max_beta)

    return beta


def _predict_from_hist(cache_dic: Dict, hist: Dict, current: Dict) -> torch.Tensor:
    feats = list(hist["features"])
    coords = list(hist["times"])
    num_control_points = _num_control_points(cache_dic)

    if len(feats) < num_control_points:
        if cache_dic.get("bezier_last_value_fallback", True) and feats:
            if not hist["warned_short_history"]:
                warnings.warn(
                    "[BeziCast-HunyuanVideo] hidden-state history length "
                    f"{len(feats)} < {num_control_points}; falling back to last real feature."
                )
                hist["warned_short_history"] = True
            return feats[-1]
        raise RuntimeError(
            "[BeziCast-HunyuanVideo] hidden-state history is too short for "
            f"{num_control_points} Bezier control points."
        )

    with torch.no_grad():
        device = feats[0].device
        dtype = feats[0].dtype
        current_coord = _coordinate_from_current(cache_dic=cache_dic, current=current)
        coord_key = tuple(round(float(x), 8) for x in coords)
        step_cache = cache_dic.setdefault("_bezier_step_cache", {})
        step_key = (
            "hidden_state",
            str(cache_dic.get("bezier_coordinate_mode", "t")),
            int(current["step"]),
            round(float(current_coord), 8),
            coord_key,
        )
        weights = step_cache.get(step_key)
        if weights is None:
            weights = _compute_interpolation_weights(
                history_coords=coords,
                current_coord=current_coord,
                device=device,
                u_max=float(cache_dic.get("bezier_u_max", 1.5)),
                ridge_lambda=float(cache_dic.get("bezier_ridge_lambda", 5e-1)),
                num_control_points=num_control_points,
            )
            step_cache[step_key] = weights

        history = torch.stack(feats, dim=0)
        pred = torch.einsum("k,kbld->bld", weights.to(dtype=dtype), history)
        guardrail_beta = _simplex_guardrail_beta(cache_dic, current, weights)
        if guardrail_beta > 0.0:
            safe_weights = _project_to_simplex(weights).to(device=history.device, dtype=dtype)
            safe_pred = torch.einsum("k,kbld->bld", safe_weights, history)
            pred = (1.0 - guardrail_beta) * pred + guardrail_beta * safe_pred
        alpha = float(cache_dic.get("bezier_blend_alpha", 1.0))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("bezier_blend_alpha must be in [0, 1]")
        if alpha < 1.0:
            # Same coordinate and operation order as the FLUX blend. Histories
            # contain only real full-step states; no predicted states are added.
            delta = float(coords[-1]) - float(coords[-2])
            if abs(delta) < 1e-8:
                linear_pred = feats[-1]
            else:
                u = (float(current_coord) - float(coords[-2])) / delta
                linear_pred = feats[-2] + (feats[-1] - feats[-2]) * u
            pred = alpha * pred + (1.0 - alpha) * linear_pred
    return pred


def hidden_state_cache_init(cache_dic: Dict) -> None:
    fit_window = int(cache_dic.get("fit_window", 6))
    hist_root = cache_dic.setdefault("hidden_state_bezier_hist", {})
    _ensure_hist_slot(hist_root, HIDDEN_STATE_KEY, fit_window)


def hidden_state_update_history(cache_dic: Dict, current: Dict, feat: torch.Tensor) -> None:
    hidden_state_cache_init(cache_dic)
    hist = cache_dic["hidden_state_bezier_hist"][HIDDEN_STATE_KEY]
    hist["features"].append(feat.detach())
    hist["steps"].append(int(current["step"]))
    hist["times"].append(_coordinate_from_current(cache_dic=cache_dic, current=current))


def hidden_state_bezier_formula(cache_dic: Dict, current: Dict) -> torch.Tensor:
    if (
        "hidden_state_bezier_hist" not in cache_dic
        or HIDDEN_STATE_KEY not in cache_dic["hidden_state_bezier_hist"]
    ):
        raise RuntimeError(
            "[BeziCast-HunyuanVideo] hidden-state history is missing; "
            "no full step has populated the Bezier cache."
        )
    return _predict_from_hist(
        cache_dic,
        cache_dic["hidden_state_bezier_hist"][HIDDEN_STATE_KEY],
        current,
    )
