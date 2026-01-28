from pydantic import BaseModel
from typing import List, Literal

ConditionType = Literal["MOISTURE", "ELASTICITY", "PORE", "PIGMENTATION"]
SkinTypeCode = Literal["NORMAL", "DRY", "OILY", "COMBINATION", "SENSITIVE"]

class AnalyzeRequest(BaseModel):
    imageUrl: str

class ConditionResult(BaseModel):
    conditionType: ConditionType
    value: int

class AiAnalysisResponse(BaseModel):
    skinTypeCode: SkinTypeCode
    conditions: List[ConditionResult]
