import sys
import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.optim as optim
import json
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
import glob

class ResNetRegressor(nn.Module):
    def __init__(self, num_labels=None, dataset=None, freeze_backbone=True):
        super(ResNetRegressor, self).__init__()

        # dataset이 주어지면 자동으로 라벨 컬럼 개수 계산
        if dataset is not None and num_labels is None:
            num_labels = len(dataset.label_columns)

        # ✅ 사전학습된 ResNet-18 불러오기
        self.backbone = models.resnet18(pretrained=True)

        # ✅ 백본 동결 여부 (전이학습 초기 단계에서 유용)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # ✅ 마지막 FC 레이어 교체 (회귀용)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_labels)

    def forward(self, x):
        # ResNet forward 그대로 사용
        x = self.backbone(x)
        # 출력은 회귀값 → sigmoid 대신 그대로 사용 (정규화된 라벨과 매칭)
        print("[DBG][MODEL] output shape:", x.shape)
        print("[DBG][MODEL] output min/max:", x.min().item(), x.max().item())
        print("[DBG][MODEL] output sample:", x[0, :5].detach().cpu().tolist())
        return x