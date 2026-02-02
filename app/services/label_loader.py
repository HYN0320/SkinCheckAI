import json
from typing import List

def load_label_columns_from_json(json_path: str) -> List[str]:
  with open(json_path, "r", encoding="utf-8") as f:
      data = json.load(f)

  if not data or not isinstance(data, list):
      raise ValueError("Invalid label json format")

  sample = data[0]

  # image 컬럼 제외
  keys = [k for k in sample.keys() if k != "image"]

  # ⚠️ 순서 고정 (중요)
#   keys.sort()

  return keys
