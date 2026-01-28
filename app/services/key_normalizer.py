from typing import Optional

VALID_CONDITIONS = {"MOISTURE", "ELASTICITY", "PORE", "PIGMENTATION"}
VALID_REGIONS = {
    "FOREHEAD", "LEFTCHEEK", "RIGHTCHEEK",
    "LEFTEYE", "RIGHTEYE", "LIP", "MOUTH"
}

def normalize_key(key: str) -> Optional[str]:
    parts = key.split("_")
    if len(parts) < 2:
        return None

    cond = parts[0].upper()
    region = parts[1].upper()

    # ❌ CHIN / FRONT 제거 (백에서 지원 안 함)
    if region in {"CHIN", "FRONT"}:
        return None

    # ConditionType 정규화
    if cond == "PORES":
        cond = "PORE"
    elif cond == "SPOTS":
        cond = "PIGMENTATION"

    # 백 enum에 없는 조건은 제거
    if cond not in VALID_CONDITIONS:
        return None

    # 백에서 지원하지 않는 region 제거
    if region not in VALID_REGIONS:
        return None

    # 나머지 suffix는 그대로 유지
    return "_".join([cond, region] + [p.upper() for p in parts[2:]])
