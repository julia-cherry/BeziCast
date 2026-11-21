from __future__ import annotations


# Modified for BeziCast: Bezier inference integration and portable loading.
def cal_type(cache_dic, current):
    """Choose a full Transformer pass or a BeziCast prediction."""
    step = current["step"]
    tail = int(cache_dic.get("bezier_tail_full_steps", 0) or 0)
    full = (
        cache_dic.get("cache_mode") == "full"
        or step < cache_dic["first_enhance"]
        or cache_dic["cache_counter"] == cache_dic["fresh_threshold"] - 1
        or (tail > 0 and step >= current["num_steps"] - tail)
    )
    if full:
        current["type"] = "full"
        cache_dic["cache_counter"] = 0
        current["activated_steps"].append(step)
    else:
        current["type"] = "bezier_predict"
        cache_dic["cache_counter"] += 1
