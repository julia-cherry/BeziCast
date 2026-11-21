from __future__ import annotations

# Modified for BeziCast: Bezier inference integration and portable loading.

import warnings
from collections import deque
import math
from typing import Dict, List, Tuple

import torch

HIDDEN_STATE_KEY = "final_hidden_state"


def _num_control_points(cache_dic: Dict) -> int:
    return max(4, int(cache_dic.get("bezier_num_control_points", 4)))


def _basis_name(cache_dic: Dict) -> str:
    basis = str(cache_dic.get("bezier_basis", "bernstein")).lower()
    if basis not in {"bernstein"}:
        raise ValueError(f"Unsupported local forecasting basis: {basis}")
    return basis


def _build_time_weights(
    num_points: int,
    *,
    mode: str = "uniform",
    min_weight: float = 0.5,
    power: float = 1.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if num_points <= 0:
        raise ValueError("num_points must be positive.")
    if mode == "uniform" or num_points == 1:
        return torch.ones((num_points,), device=device, dtype=dtype)

    positions = torch.linspace(0.0, 1.0, steps=num_points, device=device, dtype=dtype)
    min_weight = float(min_weight)
    power = float(power)
    if min_weight <= 0.0 or min_weight > 1.0:
        raise ValueError("time_weight_min must be in (0, 1].")
    if power <= 0.0:
        raise ValueError("time_weight_power must be > 0.")

    if mode == "tail":
        return min_weight + (1.0 - min_weight) * positions.pow(power)
    raise ValueError(f"Unsupported time_weight_mode: {mode}")


def _bezier_coordinate_mode(cache_dic: Dict) -> str:
    return str(cache_dic.get("bezier_coordinate_mode", "t"))


def _clamp_unit_interval(value: float, eps: float = 1e-5) -> float:
    value = float(value)
    return min(max(value, eps), 1.0 - eps)


def _coordinate_from_current(cache_dic: Dict, current: Dict) -> float:
    mode = _bezier_coordinate_mode(cache_dic)
    if mode == "t":
        return float(current["t"])
    if mode == "step":
        return float(current["step"])
    if mode == "logsnr":
        t = _clamp_unit_interval(float(current["t"]))
        return 2.0 * (math.log1p(-t) - math.log(t))
    raise ValueError(f"Unsupported bezier_coordinate_mode: {mode}")


def _project_to_simplex(weights: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of a small weight vector onto the probability simplex."""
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


def _weight_guardrail_risk(
    weights: torch.Tensor,
    *,
    l1_threshold: float,
    negative_threshold: float,
) -> float:
    w = weights.detach().float()
    weight_l1 = float(w.abs().sum().item())
    negative_mass = float(torch.clamp(-w, min=0.0).sum().item())

    l1_threshold = max(1e-8, float(l1_threshold))
    negative_threshold = float(negative_threshold)
    l1_risk = max(0.0, (weight_l1 - l1_threshold) / l1_threshold)
    if negative_threshold <= 0.0:
        negative_risk = 1.0 if negative_mass > 0.0 else 0.0
    else:
        negative_risk = max(0.0, (negative_mass - negative_threshold) / negative_threshold)

    return max(l1_risk, negative_risk)


def _simplex_guardrail_state(cache_dic: Dict, weights: torch.Tensor) -> Tuple[float, float]:
    if not bool(cache_dic.get("bezier_simplex_guardrail", False)):
        return 0.0, 0.0

    max_beta = float(cache_dic.get("bezier_guardrail_max_beta", 0.0))
    if max_beta <= 0.0:
        return 0.0, 0.0

    risk = _weight_guardrail_risk(
        weights,
        l1_threshold=float(cache_dic.get("bezier_guardrail_l1_threshold", 2.5)),
        negative_threshold=float(cache_dic.get("bezier_guardrail_negative_threshold", 0.5)),
    )
    risk_threshold = max(0.0, float(cache_dic.get("bezier_guardrail_risk_threshold", 0.0)))
    risk_width = max(1e-8, float(cache_dic.get("bezier_guardrail_risk_width", 1.0)))
    mode = str(cache_dic.get("bezier_guardrail_mode", "adaptive")).lower()
    if risk <= risk_threshold:
        beta = 0.0
    elif mode == "hard":
        beta = 1.0
    elif mode == "fixed":
        beta = min(1.0, max(0.0, float(cache_dic.get("bezier_guardrail_fixed_beta", 0.0))))
    else:
        beta = max_beta * min(1.0, (risk - risk_threshold) / risk_width)
    return risk, beta


def _ensure_hist_slot(hist_root: Dict, key, fit_window: int) -> None:
    if key not in hist_root:
        hist_root[key] = {
            "features": deque(maxlen=fit_window),
            "steps": deque(maxlen=fit_window),
            "times": deque(maxlen=fit_window),
            "warned_short_history": False,
        }


def _predict_from_hist(cache_dic: Dict, hist: Dict, current: Dict, label: str) -> torch.Tensor:
    feats = list(hist["features"])
    coords = list(hist["times"])
    num_control_points = _num_control_points(cache_dic)
    basis_name = _basis_name(cache_dic)
    if len(feats) < num_control_points:
        if cache_dic.get("bezier_last_value_fallback", True) and len(feats) > 0:
            if not hist["warned_short_history"]:
                warnings.warn(
                    f"[BeziCast-FLUX] {label}: history length {len(feats)} < {num_control_points}, falling back to last real feature."
                )
                hist["warned_short_history"] = True
            return feats[-1]
        raise RuntimeError(
            f"[BeziCast-FLUX] history too short for Bezier order {num_control_points - 1} on {label}: have {len(feats)} items, need >= {num_control_points}."
        )
    with torch.no_grad():
        device = feats[0].device
        dtype = feats[0].dtype
        current_coord = _coordinate_from_current(cache_dic=cache_dic, current=current)
        coord_key = tuple((round(float(x), 8) for x in coords))
        step_cache = cache_dic.setdefault("_bezier_step_cache", {})
        step_key = (
            label,
            basis_name,
            _bezier_coordinate_mode(cache_dic),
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
                u_max=cache_dic.get("bezier_u_max", 1.5),
                ridge_lambda=cache_dic.get("bezier_ridge_lambda", 0.0),
                control_mode=cache_dic.get("bezier_control_mode", "free"),
                num_control_points=num_control_points,
                time_weight_mode=cache_dic.get("bezier_time_weight_mode", "uniform"),
                time_weight_min=float(cache_dic.get("bezier_time_weight_min", 0.5)),
                time_weight_power=float(cache_dic.get("bezier_time_weight_power", 1.0)),
                curvature_reg_lambda=float(cache_dic.get("bezier_curvature_reg_lambda", 0.0)),
                basis=basis_name,
            )
            step_cache[step_key] = weights
        H = torch.stack(feats, dim=0)
        weights_for_pred = weights.to(dtype=dtype)
        pred = torch.einsum("k,kbld->bld", weights_for_pred, H)
        use_simplex_guardrail = bool(cache_dic.get("bezier_simplex_guardrail", False))
        if use_simplex_guardrail:
            safe_weights = _project_to_simplex(weights).to(device=H.device, dtype=dtype)
            safe_pred = torch.einsum("k,kbld->bld", safe_weights, H)
            guardrail_risk, guardrail_beta = _simplex_guardrail_state(
                cache_dic=cache_dic, weights=weights
            )
            if guardrail_beta > 0.0:
                pred = (1.0 - guardrail_beta) * pred + guardrail_beta * safe_pred
        blend_alpha = float(cache_dic.get("bezier_blend_alpha", 1.0))
        if blend_alpha < 1.0:
            blend_alpha = max(0.0, min(1.0, blend_alpha))
            linear_pred = _linear_prediction_from_hist(
                feats=feats, times=coords, current_coord=current_coord
            )
            pred = blend_alpha * pred + (1.0 - blend_alpha) * linear_pred
    return pred


def _linear_prediction_from_hist(
    feats: List[torch.Tensor],
    times: List[float],
    current_coord: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    if len(feats) < 2:
        return feats[-1]
    t0 = float(times[-2])
    t1 = float(times[-1])
    denom = t1 - t0
    if abs(denom) < eps:
        return feats[-1]
    u = (float(current_coord) - t0) / denom
    return feats[-2] + (feats[-1] - feats[-2]) * u


def bernstein_basis(
    u: float,
    num_control_points: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    u = float(u)
    degree = int(num_control_points) - 1
    v = 1.0 - u
    values = []
    for i in range(num_control_points):
        coeff = float(math.comb(degree, i))
        values.append(coeff * (v ** (degree - i)) * (u**i))
    out = torch.tensor(values, dtype=dtype if dtype is not None else torch.float32)
    if device is not None:
        out = out.to(device=device)
    return out


def build_bezier_design_matrix(
    u_values: torch.Tensor | List[float],
    num_control_points: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not isinstance(u_values, torch.Tensor):
        u_values = torch.tensor(u_values, dtype=torch.float32)
    u = u_values.to(device=device, dtype=torch.float32)
    rows = [
        bernstein_basis(
            float(ui), num_control_points=num_control_points, device=device, dtype=torch.float32
        )
        for ui in u
    ]
    A = torch.stack(rows, dim=0)
    if dtype is not None:
        A = A.to(dtype=dtype)
    return A


def _build_basis_design_matrix(
    basis: str,
    u_values: torch.Tensor | List[float],
    num_control_points: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if basis == "bernstein":
        return build_bezier_design_matrix(u_values, num_control_points, device=device, dtype=dtype)
    raise ValueError(f"Unsupported local forecasting basis: {basis}")


def _basis_vector(
    basis: str, u: float, num_control_points: int, device: torch.device
) -> torch.Tensor:
    if basis == "bernstein":
        return bernstein_basis(
            u, num_control_points=num_control_points, device=device, dtype=torch.float32
        )
    raise ValueError(f"Unsupported local forecasting basis: {basis}")


def _build_second_difference_matrix(
    num_control_points: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if num_control_points < 3:
        return torch.zeros((0, num_control_points), device=device, dtype=dtype)
    D = torch.zeros((num_control_points - 2, num_control_points), device=device, dtype=dtype)
    for i in range(num_control_points - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def _compute_solver_operator(
    A: torch.Tensor,
    ridge_lambda: float = 0.0,
    sample_weights: torch.Tensor | None = None,
    curvature_reg_lambda: float = 0.0,
) -> torch.Tensor:
    """
    Return a [4, K] operator that maps history features H[K, ...] to cubic
    Bezier control points P[4, ...].

    ridge_lambda = 0.0 -> Moore-Penrose pseudoinverse
    ridge_lambda > 0   -> ridge-regularized least squares:
        (A^T A + lambda I)^(-1) A^T
    """
    if sample_weights is not None:
        weights = sample_weights.to(device=A.device, dtype=A.dtype)
        weights_sq = weights.square()
        D = torch.diag(weights_sq)
        ATA = A.transpose(0, 1) @ D @ A
        ATD = A.transpose(0, 1) @ D
    else:
        ATA = A.transpose(0, 1) @ A
        ATD = A.transpose(0, 1)

    reg = ATA
    if ridge_lambda is not None and ridge_lambda > 0:
        eye = torch.eye(ATA.shape[0], device=A.device, dtype=A.dtype)
        reg = reg + float(ridge_lambda) * eye
    if curvature_reg_lambda is not None and curvature_reg_lambda > 0:
        D = _build_second_difference_matrix(A.shape[1], device=A.device, dtype=A.dtype)
        if D.numel() > 0:
            reg = reg + float(curvature_reg_lambda) * (D.transpose(0, 1) @ D)
    try:
        return torch.linalg.solve(reg, ATD)
    except Exception:
        # Fall back to pseudoinverse if the solve fails unexpectedly.
        if sample_weights is None:
            return torch.linalg.pinv(A)
        weighted_A = weights.unsqueeze(1) * A
        return torch.linalg.pinv(weighted_A) @ torch.diag(weights)


def compute_u_for_prediction(
    history_coords: List[float],
    current_coord: float,
    u_max: float = 1.5,
    eps: float = 1e-8,
) -> float:
    c_first = float(history_coords[0])
    c_last = float(history_coords[-1])
    denom = c_last - c_first
    if abs(denom) < eps:
        return 1.0
    u_pred = (float(current_coord) - c_first) / denom
    u_pred = min(u_pred, u_max)
    return u_pred


def _compute_interpolation_weights(
    history_coords: List[float],
    current_coord: float,
    device: torch.device,
    u_max: float = 1.5,
    ridge_lambda: float = 0.0,
    control_mode: str = "free",
    num_control_points: int = 4,
    time_weight_mode: str = "uniform",
    time_weight_min: float = 0.5,
    time_weight_power: float = 1.0,
    curvature_reg_lambda: float = 0.0,
    basis: str = "bernstein",
) -> torch.Tensor:
    if control_mode != "free":
        raise ValueError("BeziCast uses free Bernstein control points.")
    basis = str(basis).lower()
    K = len(history_coords)
    coords = torch.tensor(history_coords, device=device, dtype=torch.float32)
    c0, c1 = (coords[0], coords[-1])
    denom = c1 - c0
    if denom.abs() < 1e-08:
        u_hist = torch.full((K,), 0.5, device=device, dtype=torch.float32)
    else:
        u_hist = (coords - c0) / denom
    A = _build_basis_design_matrix(
        basis, u_hist, num_control_points=num_control_points, device=device, dtype=torch.float32
    )
    sample_weights = _build_time_weights(
        K,
        mode=time_weight_mode,
        min_weight=time_weight_min,
        power=time_weight_power,
        device=device,
        dtype=torch.float32,
    )
    solver = _compute_solver_operator(
        A,
        ridge_lambda=ridge_lambda,
        sample_weights=sample_weights,
        curvature_reg_lambda=curvature_reg_lambda,
    )
    u_pred = compute_u_for_prediction(history_coords, current_coord, u_max=u_max)
    basis_values = _basis_vector(
        basis, u_pred, num_control_points=num_control_points, device=device
    )
    return basis_values @ solver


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
            "[BeziCast-FLUX] hidden_state history is missing; hidden_state_cache_init/update_history was never called."
        )
    hist = cache_dic["hidden_state_bezier_hist"][HIDDEN_STATE_KEY]
    return _predict_from_hist(cache_dic, hist, current, label="final_hidden_state")
