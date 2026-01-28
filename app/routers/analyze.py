from fastapi import APIRouter, HTTPException
from app.schemas.analysis import AnalyzeRequest, AiAnalysisResponse
from app.dependencies import MODEL
from app.services.inference_service import analyze_metrics

router = APIRouter(prefix="/ai", tags=["AI Analysis"])

def map_metrics_to_conditions(metrics: dict):
  key_map = {
    "MOISTURE": ["moisture"],
    "ELASTICITY": ["elasticity"],
    "PORE": ["pore"],
    "PIGMENTATION": ["pigment", "tone"],
  }

  conditions = []
  lower = {str(k).lower(): v for k, v in metrics.items()}

  for target, keywords in key_map.items():
    for lk, val in lower.items():
      if any(kw in lk for kw in keywords):
        conditions.append({"conditionType": target, "value": int(val)})
        break

  return conditions


@router.post("/analyze", response_model=AiAnalysisResponse)
def analyze(req: AnalyzeRequest):
    if MODEL is None:
        raise HTTPException(status_code=500, detail="MODEL not loaded")

    metrics = analyze_metrics(req.imageUrl)
    conditions = map_metrics_to_conditions(metrics)

    if not conditions:
        raise HTTPException(
            status_code=500,
            detail={"message": "conditions empty", "metrics_keys": list(metrics.keys())}
        )

    return {
        "skinTypeCode": "NORMAL",  # 추후 계산 로직 들어갈 자리
        "conditions": conditions,
    }


@router.post("/analyze/raw")
def analyze_raw(req: AnalyzeRequest):
    return {"metrics": analyze_metrics(req.imageUrl)}