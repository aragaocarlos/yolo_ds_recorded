import torch
import cv2
import numpy as np
from torchvision import transforms
from .reid_model import ReIDModel


class ReIDExtractor:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # ⚠️ num_classes NÃO IMPORTA aqui
        self.model = ReIDModel(num_classes=1)
        state = torch.load(model_path, map_location=self.device)

        # 🔥 REMOVE CLASSIFIER DO CHECKPOINT
        state = {
            k: v for k, v in state.items()
            if not k.startswith("classifier.")
        }

        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((256, 128)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    @torch.no_grad()
    def __call__(self, frame, bboxes):
        features = []

        for x, y, w, h in bboxes:
            x, y, w, h = map(int, [x, y, w, h])
            crop = frame[y:y+h, x:x+w]

            if crop.size == 0:
                features.append(np.zeros(128, dtype=np.float32))
                continue

            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = self.transform(crop).unsqueeze(0).to(self.device)

            _, feat = self.model(crop)
            features.append(feat.cpu().numpy().flatten())

        return np.asarray(features, dtype=np.float32)
