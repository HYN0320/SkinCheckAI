import torch
from app.services.image_service import download_image
from app.dependencies import MODEL
from app.model.preprocess import preprocess
from app.services.label_loader import load_label_columns_from_json
from app.services.key_normalizer import normalize_key

LABEL_JSON_PATH = "app/services/predictions6.json"
LABEL_COLUMNS = load_label_columns_from_json(LABEL_JSON_PATH)

# =========================
# Utils
# =========================
def _clip(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))

def _mean_existing(metrics: dict, keys: list[str]) -> float | None:
    vals = [metrics[k] for k in keys if k in metrics and metrics[k] is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)

def _as_int_0_100(v: float | None) -> int | None:
    if v is None:
        return None
    return int(round(_clip(float(v), 0, 100)))

def _skin_type_code(moisture: int | None, pore: int | None,
                    th_moisture: int = 55, th_pore: int = 50) -> str:
    """
    기준(추천):
    - pore >= th_pore : 지성 경향
    - moisture < th_moisture : 건성 경향
    둘 다면 복합성으로 처리
    """
    if moisture is None or pore is None:
        return "NORMAL"  # 정보 부족 시 기본값

    is_oily = pore >= th_pore
    is_dry = moisture < th_moisture

    if is_oily and is_dry:
        return "COMBINATION"
    if is_oily:
        return "OILY"
    if is_dry:
        return "DRY"
    return "NORMAL"


# =========================
# 1) raw metrics: model output -> 0~100 dict
# =========================
def analyze_metrics(image_url: str) -> dict:
    """
    return: metrics dict (key normalized) values 0~100 int
    """
    img = download_image(image_url)
    x = preprocess(img)

    with torch.no_grad():
        logits = MODEL(x)  # (1, 79)
        # ✅ 네 로그 기준: logits 자체가 이미 0~1 범위로 나옴
        # 안전장치로만 clip
        probs = logits.clamp(0, 1)
        probs_list = probs.detach().cpu().squeeze(0).tolist()

    if len(probs_list) != len(LABEL_COLUMNS):
        raise RuntimeError(f"pred({len(probs_list)}) != labels({len(LABEL_COLUMNS)})")

    # 디버그
    print("[DBG][MODEL] output shape:", tuple(logits.shape))
    print("[DBG][MODEL] output min/max:", float(logits.min()), float(logits.max()))
    print("[DBG][MODEL] output sample:", probs_list[:5])

    metrics = {}
    for i, label in enumerate(LABEL_COLUMNS):
        k = normalize_key(label)
        if k is None:
            continue
        metrics[k] = int(round(probs_list[i] * 100))  # 0~1 -> 0~100

    print("WRINKLE vals:",
      metrics.get("PIGMENTATION_LEFTEYE_RQ"),
      metrics.get("PIGMENTATION_RIGHTEYE_RQ"))
    
    print("MOISTURE_LIP:", metrics.get("MOISTURE_LIP"))
    print("ELASTICITY_LIP_Q2:", metrics.get("ELASTICITY_LIP_Q2"))
    print("PORE:", metrics.get("PORE_LEFTCHEEK"), metrics.get("PORE_RIGHTCHEEK"))

    return metrics

# =========================
# 2) Summary scores (전체 4개 타입)
# =========================
def compute_scores(metrics: dict) -> dict:
    """
    metrics: raw metrics 0~100 int dict
    return:
      {
        "skinTypeCode": "...",
        "scores": {...},      # 내부 확인용
        "conditions": [...],  # 백엔드용
      }
    """

    # ✅ 1) 수분: 4부위 평균
    moisture_keys = [
        "MOISTURE_FOREHEAD",
        "MOISTURE_LEFTCHEEK",
        "MOISTURE_RIGHTCHEEK",
        "MOISTURE_LIP",
    ]
    moisture = _as_int_0_100(_mean_existing(metrics, moisture_keys))

    # ✅ 2) 탄력: Q2만 (4부위 평균)
    elasticity_keys = [
        "ELASTICITY_FOREHEAD_Q2",
        "ELASTICITY_LEFTCHEEK_Q2",
        "ELASTICITY_RIGHTCHEEK_Q2",
        "ELASTICITY_LIP_Q2",
    ]
    elasticity = _as_int_0_100(_mean_existing(metrics, elasticity_keys))

    # ✅ 3) 모공: 볼 2부위 평균 (역점수 X)
    pore_keys = ["PORE_LEFTCHEEK", "PORE_RIGHTCHEEK"]
    pore = _as_int_0_100(_mean_existing(metrics, pore_keys))

    # ✅ 4) 주름: 눈가 Rq만 (좌/우 평균) (일단 pigmentation으로 이름만)
    wrinkle_keys = ["PIGMENTATION_LEFTEYE_RQ", "PIGMENTATION_RIGHTEYE_RQ"]
    wrinkle = _as_int_0_100(_mean_existing(metrics, wrinkle_keys))

    # skinTypeCode (moisture/pore 기반)
    skin_type = _skin_type_code(moisture, pore)

    # ✅ 백엔드가 아직 WRINKLE enum이 없으니 임시로 PIGMENTATION 자리에 wrinkle를 넣음
    # (나중에 백엔드에서 WRINKLE 추가되면 conditionType만 바꾸면 끝)
    conditions = [
        {"conditionType": "MOISTURE", "value": moisture if moisture is not None else 0},
        {"conditionType": "ELASTICITY", "value": elasticity if elasticity is not None else 0},
        {"conditionType": "PORE", "value": pore if pore is not None else 0},
        {"conditionType": "PIGMENTATION", "value": wrinkle if wrinkle is not None else 0},
    ]

    return {
        "skinTypeCode": skin_type,
        "scores": {  # 내부 확인용(원하면 프론트로 빼도 됨)
            "moisture": moisture,
            "elasticity": elasticity,
            "pore": pore,
            "wrinkle": wrinkle,
        },
        "conditions": conditions,
    }

# =========================
# 3) Region scores (부위별)
# =========================
def compute_region_scores(metrics: dict) -> list[dict]:
    """
    region별로:
      - moisture: 해당부위
      - elasticity: 해당부위 Q2
      - pore: 볼만
      - pigment: 임시(주름은 눈가라 region 모델이랑 안 맞아서 여기선 None/고정 처리)
    """
    regions = []

    # forehead
    regions.append({
        "region": "forehead",
        "scores": {
            "moisture": _as_int_0_100(metrics.get("MOISTURE_FOREHEAD")),
            "elasticity": _as_int_0_100(metrics.get("ELASTICITY_FOREHEAD_Q2")),
            "pore": None,
            "pigment": None,
        }
    })

    # left cheek
    regions.append({
        "region": "leftCheek",
        "scores": {
            "moisture": _as_int_0_100(metrics.get("MOISTURE_LEFTCHEEK")),
            "elasticity": _as_int_0_100(metrics.get("ELASTICITY_LEFTCHEEK_Q2")),
            "pore": _as_int_0_100(metrics.get("PORE_LEFTCHEEK")),
            "pigment": None,
        }
    })
 
    # right cheek
    regions.append({
        "region": "rightCheek",
        "scores": {
            "moisture": _as_int_0_100(metrics.get("MOISTURE_RIGHTCHEEK")),
            "elasticity": _as_int_0_100(metrics.get("ELASTICITY_RIGHTCHEEK_Q2")),
            "pore": _as_int_0_100(metrics.get("PORE_RIGHTCHEEK")),
            "pigment": None,
        }
    })

    # chin(백앤드랑 동일하게 lip)
    regions.append({
        "region": "LIP",
        "scores": {
            "moisture": _as_int_0_100(metrics.get("MOISTURE_LIP")),
            "elasticity": _as_int_0_100(metrics.get("ELASTICITY_LIP_Q2")),
            "pore": None,
            "pigment": None,
        }
    })

    # eyes(주름은 눈가라 별도 region으로 내려주고 싶으면 여기 추가)
    # 백엔드 region이 forehead/cheek/chin 중심이면 생략해도 OK

    return regions


# =========================
# 4) 최종: analyze + summary
# =========================
def analyze_with_scores(image_url: str) -> dict:
    """
    백엔드 /ai/analyze 로 내려줄 최종 형태로 만들기
    """
    metrics = analyze_metrics(image_url)
    summary = compute_scores(metrics)
    regions = compute_region_scores(metrics)

    # 백엔드가 기대하는 형태(예: skinTypeCode + conditions)
    # regions가 필요하면 같이 내려도 되지만,
    # 백엔드 DTO에 없으면 /raw로만 주는 게 안전함.
    return {
        "skinTypeCode": summary["skinTypeCode"],
        "conditions": summary["conditions"],
        # 필요 시 프론트용/디버그용으로만:
        "regions": regions,
        "debugScores": summary["scores"],
    }
