import random

def normalize_result(raw: dict) -> dict:
    # 수분 (4부위 평균)
    moisture = (
        raw["MOISTURE_FOREHEAD"]
        + raw["MOISTURE_LEFTCHEEK"]
        + raw["MOISTURE_RIGHTCHEEK"]
        + raw["MOISTURE_CHIN"]
    ) // 4

    # 탄력
    elasticity = (
        raw["ELASTICITY_FOREHEAD_Q0"]
        + raw["ELASTICITY_LEFTCHEEK_Q0"]
        + raw["ELASTICITY_RIGHTCHEEK_Q0"]
        + raw["ELASTICITY_CHIN_Q0"]
    ) // 4

    # 모공
    pore = (
        raw["PORES_LEFTCHEEK"]
        + raw["PORES_RIGHTCHEEK"]
    ) // 2

    # 색소침착
    pigmentation = raw["SPOTS_FRONT"]

    skin_type_code = random.choice([
        "NORMAL", "DRY", "OILY", "COMBINATION"
    ])

    # ⭐ Spring DTO에 맞춘 camelCase
    return {
        "skinTypeCode": skin_type_code,
        "conditions": [
            {"conditionType": "MOISTURE", "value": int(moisture)},
            {"conditionType": "ELASTICITY", "value": int(elasticity)},
            {"conditionType": "PORE", "value": int(pore)},
            {"conditionType": "PIGMENTATION", "value": int(pigmentation)},
        ]
    }
