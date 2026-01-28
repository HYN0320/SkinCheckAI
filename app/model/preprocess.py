import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def preprocess(img) -> torch.Tensor:
    arr = np.array(img).astype("float32") / 255.0  # HWC, RGB, 0~1
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)

    # ✅ Normalize
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x