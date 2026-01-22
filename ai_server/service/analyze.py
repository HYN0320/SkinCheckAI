from ai_server.normalizer.skin_normalizer import normalize_result
import json, random

DUMMY_PATH = "ai_server/dummy/predictions.json"

def analyze_image():
    with open(DUMMY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw = random.choice(data)
    return normalize_result(raw)
