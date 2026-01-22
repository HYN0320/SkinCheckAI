from fastapi import FastAPI
from pydantic import BaseModel
import json
import random

from ai_server.normalizer.skin_normalizer import normalize_result

app = FastAPI(title="SkinCheck AI Server")

DUMMY_PATH = "ai_server/dummy/predictions6.json"


# =========================
# Request DTO
# =========================
class AnalyzeRequest(BaseModel):
    imageUrl: str   # Spring이 보내는 값


@app.get("/")
def root():
    return {"status": "ok"}


# =========================
# 1️⃣ 기존 요약 분석 API
# =========================
@app.post("/ai/analyze")
def analyze(req: AnalyzeRequest):
    """
    Spring → AI 서버
    요약 분석 결과 (정규화됨)
    """
    with open(DUMMY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw = random.choice(data)

    # ✅ 기존 로직 그대로 유지
    return normalize_result(raw)


# =========================
# 2️⃣ ⭐ 부위별 raw 분석 API (신규)
# =========================
@app.post("/ai/analyze/raw")
def analyze_raw(req: AnalyzeRequest):
    with open(DUMMY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw = random.choice(data)

    raw.pop("image", None)  # ⭐ 이 줄 추가

    return {
        "metrics": raw
    }
