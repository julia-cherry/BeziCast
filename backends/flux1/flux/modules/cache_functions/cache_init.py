from __future__ import annotations


# Modified for BeziCast: Bezier inference integration and portable loading.
def cache_init(timesteps, model_kwargs=None):
    model_kwargs = model_kwargs or {}
    cache_dic = {
        "forecast_method": "bezier",
        "forecast_target": "hidden_state",
        "scheduler_mode": "fixed",
        "cache_counter": 0,
    }
    cache_dic["fit_window"] = model_kwargs.get("fit_window", 6)
    cache_dic["bezier_basis"] = str(model_kwargs.get("bezier_basis", "bernstein")).lower()
    cache_dic["bezier_u_max"] = model_kwargs.get("bezier_u_max", 1.5)
    cache_dic["bezier_ridge_lambda"] = model_kwargs.get("bezier_ridge_lambda", 0.0)
    cache_dic["bezier_control_mode"] = model_kwargs.get("bezier_control_mode", "free")
    cache_dic["bezier_num_control_points"] = int(model_kwargs.get("bezier_num_control_points", 4))
    cache_dic["bezier_curvature_reg_lambda"] = float(
        model_kwargs.get("bezier_curvature_reg_lambda", 0.0)
    )
    cache_dic["bezier_time_weight_mode"] = model_kwargs.get("bezier_time_weight_mode", "uniform")
    cache_dic["bezier_time_weight_min"] = float(model_kwargs.get("bezier_time_weight_min", 0.5))
    cache_dic["bezier_time_weight_power"] = float(model_kwargs.get("bezier_time_weight_power", 1.0))
    cache_dic["bezier_coordinate_mode"] = model_kwargs.get("bezier_coordinate_mode", "t")
    cache_dic["bezier_blend_alpha"] = float(model_kwargs.get("bezier_blend_alpha", 1.0))
    cache_dic["bezier_simplex_guardrail"] = bool(
        model_kwargs.get("bezier_simplex_guardrail", False)
    )
    cache_dic["bezier_guardrail_l1_threshold"] = float(
        model_kwargs.get("bezier_guardrail_l1_threshold", 2.5)
    )
    cache_dic["bezier_guardrail_negative_threshold"] = float(
        model_kwargs.get("bezier_guardrail_negative_threshold", 0.5)
    )
    cache_dic["bezier_guardrail_max_beta"] = float(
        model_kwargs.get("bezier_guardrail_max_beta", 0.3)
    )
    cache_dic["bezier_guardrail_mode"] = str(
        model_kwargs.get("bezier_guardrail_mode", "adaptive")
    ).lower()
    cache_dic["bezier_guardrail_fixed_beta"] = float(
        model_kwargs.get("bezier_guardrail_fixed_beta", 0.0)
    )
    cache_dic["bezier_guardrail_risk_threshold"] = float(
        model_kwargs.get("bezier_guardrail_risk_threshold", 0.0)
    )
    cache_dic["bezier_guardrail_risk_width"] = float(
        model_kwargs.get("bezier_guardrail_risk_width", 1.0)
    )
    cache_dic["bezier_last_value_fallback"] = model_kwargs.get("bezier_last_value_fallback", True)
    cache_dic["bezier_tail_full_steps"] = model_kwargs.get("bezier_tail_full_steps", 0)
    cache_dic["first_enhance"] = int(model_kwargs.get("first_enhance_override") or 8)
    cache_dic["fresh_threshold"] = int(model_kwargs.get("fresh_threshold", 6))
    if cache_dic["first_enhance"] < 1 or cache_dic["fresh_threshold"] < 1:
        raise ValueError("Warmup and refresh interval must be positive.")
    current = {"final_time": timesteps[-2], "activated_steps": [0]}
    return cache_dic, current
