from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


IMAGENET_DOMESTIC_CAT_IDS = (281, 282, 283, 284, 285)
DEFAULT_CROP_FRACS = (1.0, 0.9, 0.8, 0.7)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.10),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.15),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.head(self.features(x))


def parse_fracs(csv_text: str) -> List[float]:
    values = []
    for token in csv_text.split(","):
        token = token.strip()
        if not token:
            continue
        frac = float(token)
        if frac <= 0.0 or frac > 1.0:
            raise ValueError(f"Crop fraction must be in (0, 1], got {frac}")
        values.append(frac)
    if not values:
        raise ValueError("No crop fractions were provided")
    return values


def build_crops(img: Image.Image, fracs: Sequence[float]) -> List[Image.Image]:
    w, h = img.size
    crops = []
    seen_boxes = set()
    for frac in fracs:
        if frac >= 0.999:
            boxes = [(0, 0, w, h)]
        else:
            cw = max(1, int(round(w * frac)))
            ch = max(1, int(round(h * frac)))
            x_left = 0
            x_center = max(0, (w - cw) // 2)
            x_right = max(0, w - cw)
            y_top = 0
            y_center = max(0, (h - ch) // 2)
            y_bottom = max(0, h - ch)
            boxes = [
                (x_left, y_top, x_left + cw, y_top + ch),
                (x_right, y_top, x_right + cw, y_top + ch),
                (x_left, y_bottom, x_left + cw, y_bottom + ch),
                (x_right, y_bottom, x_right + cw, y_bottom + ch),
                (x_center, y_center, x_center + cw, y_center + ch),
            ]
        for box in boxes:
            if box not in seen_boxes:
                seen_boxes.add(box)
                crops.append(img.crop(box))
    return crops


@dataclass
class PredictionResult:
    prediction: str
    prob_cat: float
    backend: str
    aggregation: str
    threshold: float
    crops_used: int
    crop_probs: List[float]


class CatClassifier:
    def __init__(
        self,
        backend: str = "imagenet",
        model_path: str = "cifar_cat_model.pt",
        device: str | None = None,
    ):
        if backend not in ("imagenet", "cifar"):
            raise ValueError(f"Unsupported backend: {backend}")

        self.backend = backend
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.default_threshold = 0.08 if backend == "imagenet" else 0.50
        self.default_agg = "max" if backend == "imagenet" else "mean"

        if backend == "imagenet":
            weights = models.ResNet50_Weights.DEFAULT
            self.tf = weights.transforms()
            self.model = models.resnet50(weights=weights).to(self.device)
            self.model.eval()
        else:
            ckpt = torch.load(model_path, map_location=self.device)
            mean = ckpt["normalize_mean"]
            std = ckpt["normalize_std"]
            self.tf = transforms.Compose(
                [
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            )
            self.model = SmallCNN().to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        img: Image.Image,
        threshold: float | None = None,
        agg: str | None = None,
        crop_fracs: Sequence[float] | None = None,
    ) -> PredictionResult:
        if img.mode != "RGB":
            img = img.convert("RGB")

        agg = agg or self.default_agg
        if agg not in ("max", "mean"):
            raise ValueError(f"Aggregation must be 'max' or 'mean', got {agg}")

        threshold = self.default_threshold if threshold is None else float(threshold)
        crop_fracs = list(crop_fracs) if crop_fracs is not None else list(DEFAULT_CROP_FRACS)
        crops = build_crops(img, crop_fracs)
        xb = torch.stack([self.tf(c) for c in crops], dim=0).to(self.device)

        if self.backend == "imagenet":
            probs = torch.softmax(self.model(xb), dim=1)
            cat_probs = probs[:, list(IMAGENET_DOMESTIC_CAT_IDS)].sum(dim=1)
        else:
            cat_probs = torch.sigmoid(self.model(xb).squeeze(1))

        if agg == "max":
            prob_cat = cat_probs.max().item()
        else:
            prob_cat = cat_probs.mean().item()

        prediction = "cat" if prob_cat >= threshold else "not_cat"
        return PredictionResult(
            prediction=prediction,
            prob_cat=prob_cat,
            backend=self.backend,
            aggregation=agg,
            threshold=threshold,
            crops_used=len(crops),
            crop_probs=cat_probs.cpu().tolist(),
        )
