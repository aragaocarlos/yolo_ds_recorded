import torch.nn as nn
from torchvision import models
import torch.nn.functional as F


class ReIDModel(nn.Module):
    def __init__(self, num_classes=1000, embedding_dim=128):
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        self.embedding = nn.Linear(512, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.01)
        nn.init.constant_(self.embedding.bias, 0)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)

        feat = self.embedding(x)
        feat = F.normalize(feat)

        logits = self.classifier(feat)
        return logits, feat
