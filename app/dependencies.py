import os
import torch
from app.model.ResNetRegressor import ResNetRegressor

MODEL_PATH = "app/model/resnet_model_final.pt"
INPUT_SHAPE = (3, 256, 256)

def _unwrap_state_dict(obj):
    """
    torch.save(model.state_dict()) -> dict(키=파라미터명)
    torch.save({"state_dict": ..., ...}) -> dict 안에 state_dict
    torch.save(model) -> nn.Module (이건 여기서 거부)
    """
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict) and any(isinstance(k, str) for k in obj.keys()):
        return obj
    return None

def _detect_num_labels(state_dict: dict) -> int:
    """
    ResNet 계열에서 out_features(=num_labels) 찾아내기.
    우선순위:
      - fc.weight
      - backbone.fc.weight
      - classifier.weight
      - head.weight
    """
    candidates = [
        "fc.weight",
        "backbone.fc.weight",
        "classifier.weight",
        "head.weight",
        "regressor.weight",
        "out.weight",
    ]

    for k in candidates:
        if k in state_dict and hasattr(state_dict[k], "shape") and len(state_dict[k].shape) == 2:
            return int(state_dict[k].shape[0])

    # 마지막 수단: weight 중 2D인 것 중 "마지막 레이어로 보이는" 걸 하나 잡음
    two_d = [(k, v) for k, v in state_dict.items()
             if isinstance(k, str) and hasattr(v, "shape") and len(v.shape) == 2 and k.endswith(".weight")]
    if not two_d:
        raise ValueError("Cannot detect num_labels: no 2D weight tensors in state_dict")

    # 가장 뒤쪽 키를 우선으로 (대개 헤드가 뒤쪽에 위치)
    k, v = sorted(two_d, key=lambda x: x[0])[-1]
    print(f"[WARN] num_labels inferred from last 2D weight: {k} -> {v.shape}")
    return int(v.shape[0])

def load_model():
    if (not os.path.exists(MODEL_PATH)) or os.path.getsize(MODEL_PATH) == 0:
        print(f"[FAIL] missing/empty: {MODEL_PATH}")
        return None

    try:
        obj = torch.load(MODEL_PATH, map_location="cpu")
        state_dict = _unwrap_state_dict(obj)

        if state_dict is None:
            print("[FAIL] Not a state_dict. type:", type(obj))
            return None

        num_labels = _detect_num_labels(state_dict)
        print(f"[INFO] detected num_labels = {num_labels}")

        # ✅ ResNetRegressor 생성 (네 모델 클래스 시그니처에 맞춰 수정)
        model = ResNetRegressor(num_labels=num_labels)

        # DataParallel 저장본이면 "module." prefix 제거
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        model.eval()

        print("[OK] model loaded (state_dict)")
        print("  missing keys:", len(missing))
        print("  unexpected keys:", len(unexpected))
        if missing:
            print("  missing (sample):", missing[:10])
        if unexpected:
            print("  unexpected (sample):", unexpected[:10])

        return model

    except Exception as e:
        print(f"[FAIL] model load error: {e}")
        return None

MODEL = load_model()
