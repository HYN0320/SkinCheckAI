import torch
from app.services.image_service import download_image
from app.dependencies import MODEL
from app.model.preprocess import preprocess
from app.services.label_loader import load_label_columns_from_json
from app.services.key_normalizer import normalize_key

LABEL_JSON_PATH = "app/services/predictions6.json"
LABEL_COLUMNS = load_label_columns_from_json(LABEL_JSON_PATH)

def analyze_metrics(image_url: str) -> dict:
    img = download_image(image_url)
    x = preprocess(img)

    with torch.no_grad():
        logits = MODEL(x)                              # (1, 79)
        probs = torch.sigmoid(logits)                  # (1, 79) 0~1
        probs_list = probs.detach().cpu().squeeze(0).tolist()

    if len(probs_list) != len(LABEL_COLUMNS):
        raise RuntimeError(f"pred({len(probs_list)}) != labels({len(LABEL_COLUMNS)})")

    # ✅ 디버그(이미지 바꿀 때 값이 바뀌는지 확인)
    print("[DBG] input mean/std:", x.mean().item(), x.std().item())
    print("[DBG] logits min/max:", logits.min().item(), logits.max().item())
    print("[DBG] probs  min/max:", probs.min().item(), probs.max().item())

    metrics = {}
    for i, label in enumerate(LABEL_COLUMNS):
        k = normalize_key(label)
        if k is None:
            continue
        metrics[k] = int(round(probs_list[i] * 100))

    return metrics