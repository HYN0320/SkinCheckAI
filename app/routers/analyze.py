from fastapi import APIRouter, HTTPException
from app.schemas.analysis import AnalyzeRequest, AiAnalysisResponse
from app.dependencies import MODEL
from app.services.inference_service import analyze_metrics, compute_scores, compute_region_scores

router = APIRouter(prefix="/ai", tags=["AI Analysis"])

@router.post("/analyze", response_model=AiAnalysisResponse)
def analyze(req: AnalyzeRequest):
    """
    ✅ 백엔드에 안전한 응답만 반환:
      - skinTypeCode
      - conditions (MOISTURE/ELASTICITY/PORE/PIGMENTATION(임시=wrinkle))
    """
    if MODEL is None:
        raise HTTPException(status_code=500, detail="MODEL not loaded")

    metrics = analyze_metrics(req.imageUrl)
    summary = compute_scores(metrics)

    # compute_scores가 이미 conditions까지 만들어줌
    return {
        "skinTypeCode": summary["skinTypeCode"],
        "conditions": summary["conditions"],
    }


@router.post("/analyze/raw")
def analyze_raw(req: AnalyzeRequest):
    """
    ✅ 프론트/디버그용 상세:
      - metrics: 0~100 raw metrics
      - regions: 부위별 점수(수분/탄력Q2/모공)
      - debugScores: 전체 집계 점수(수분/탄력/모공/주름)
      - skinTypeCode: 동일하게 포함(편의)
    """
    if MODEL is None:
        raise HTTPException(status_code=500, detail="MODEL not loaded")

    metrics = analyze_metrics(req.imageUrl)
    summary = compute_scores(metrics)
    regions = compute_region_scores(metrics)

    return {
        "metrics": metrics,
        "regions": regions,
        "debugScores": summary["scores"],
        "skinTypeCode": summary["skinTypeCode"],
        "conditions": summary["conditions"],
    }
