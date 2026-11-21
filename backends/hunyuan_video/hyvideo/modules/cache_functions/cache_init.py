from __future__ import annotations


# Modified for BeziCast: Bezier inference integration and portable loading.
def cache_init(num_steps, model_kwargs=None):
    model_kwargs = model_kwargs or {}
    cache_dic = {
        "forecast_method": "bezier",
        "forecast_target": "hidden_state",
        "scheduler_mode": "fixed",
        "cache_counter": 0,
    }
    cache_dic["fit_window"] = int(model_kwargs.get("fit_window", 6))
    cache_dic["bezier_u_max"] = float(model_kwargs.get("bezier_u_max", 1.5))
    cache_dic["bezier_ridge_lambda"] = float(model_kwargs.get("bezier_ridge_lambda", 0.5))
    cache_dic["bezier_num_control_points"] = int(model_kwargs.get("bezier_num_control_points", 4))
    cache_dic["bezier_coordinate_mode"] = model_kwargs.get("bezier_coordinate_mode", "t")
    cache_dic["bezier_blend_alpha"] = float(model_kwargs.get("bezier_blend_alpha", 1.0))
    cache_dic["bezier_last_value_fallback"] = bool(
        model_kwargs.get("bezier_last_value_fallback", True)
    )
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
    cache_dic["hidden_state_start_step"] = model_kwargs.get("hidden_state_start_step", None)
    cache_dic["first_enhance"] = int(model_kwargs.get("first_enhance_override") or 5)
    cache_dic["fresh_threshold"] = int(model_kwargs.get("fresh_threshold", 5))
    if cache_dic["first_enhance"] < 1 or cache_dic["fresh_threshold"] < 1:
        raise ValueError("Warmup and refresh interval must be positive.")
    cache_dic["cache_mode"] = model_kwargs.get("cache_mode", "our_bezier")
    if cache_dic["cache_mode"] not in ("full", "our_bezier"):
        raise ValueError("Supported cache modes: full, our_bezier.")
    start = cache_dic["hidden_state_start_step"]
    cache_dic["hidden_state_start_step"] = (
        cache_dic["first_enhance"] if start is None else min(int(start), cache_dic["first_enhance"])
    )
    current = {"num_steps": num_steps, "activated_steps": [0]}
    return cache_dic, current
