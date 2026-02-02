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

    # 1) condition 정규화 (백 enum 맞추기)
    if cond == "PORES":
        cond = "PORE"
    elif cond == "SPOTS":
        cond = "PIGMENTATION"
    elif cond == "WRINKLE":
        # ✅ 아직 백에 WRINKLE 없으니 임시로 pigmentation로 태움
        cond = "PIGMENTATION"

    if cond not in VALID_CONDITIONS:
        return None

    # 2) region 정규화
    # ✅ CHIN은 버리면 안 됨 -> 백에서 쓰는 lip로 매핑
    if region == "CHIN":
        region = "LIP"

    # ✅ SPOTS_FRONT 같은 건 FRONT를 region으로 쓰는데, 백 region에 FRONT 없음
    # 이 경우는 "PIGMENTATION_FOREHEAD" 같은 데로 보내기 애매하니,
    # 그냥 "PIGMENTATION_FOREHEAD"로 고정해서 살려(전체 점수용)
    if region == "FRONT":
        region = "FOREHEAD"

    if region not in VALID_REGIONS:
        return None

    # 3) suffix는 그대로(대문자)
    # WRINKLE_LEFTEYE_Rz=Rtm 같은 경우 '=' 포함이면 split에서 안 깨지지만, 대문자 유지
    suffix = [p.upper() for p in parts[2:]]

    return "_".join([cond, region] + suffix)
