"""Definição das três arquiteturas avaliadas: Custom CNN, MobileNetV2 e ResNet-50."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """Rede Neural Convolucional autoral leve com 4 blocos convolucionais 3x3.

    Estrutura:
        - 4 blocos [Conv2d(3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)]
        - AdaptiveAvgPool2d(1x1)
        - Cabeça classificatória [Dropout -> Linear(256, 128) -> ReLU -> Dropout -> Linear(128, 1)]

    A saída retorna o logit bruto para uso com BCEWithLogitsLoss (matematicamente
    equivalente à ativação Sigmoid seguida de Binary Cross-Entropy).
    """

    def __init__(self, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x).squeeze(1)


class BinaryTransferWrapper(nn.Module):
    """Encapsula modelos torchvision garantindo saída escalar 1D (batch,) para BCEWithLogitsLoss."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(1)


def build_mobilenet_v2(pretrained: bool = True, dropout_rate: float = 0.3) -> nn.Module:
    """Constrói a MobileNetV2 com pesos ImageNet e cabeça binária."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    in_features = net.classifier[1].in_features
    net.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, 1),
    )
    return BinaryTransferWrapper(net)


def build_resnet50(pretrained: bool = True, dropout_rate: float = 0.3) -> nn.Module:
    """Constrói a ResNet-50 com pesos ImageNet e cabeça binária."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    net = models.resnet50(weights=weights)
    in_features = net.fc.in_features
    net.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, 1),
    )
    return BinaryTransferWrapper(net)


def build_model(
    model_name: str,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
) -> nn.Module:
    """Fábrica unificada de modelos suportados pelo benchmark."""
    key = model_name.lower().strip()
    if key in {"custom_cnn", "customcnn"}:
        return CustomCNN(dropout_rate=dropout_rate)
    if key in {"mobilenetv2", "mobilenet_v2"}:
        return build_mobilenet_v2(pretrained=pretrained, dropout_rate=dropout_rate)
    if key in {"resnet50", "resnet-50", "resnet_50"}:
        return build_resnet50(pretrained=pretrained, dropout_rate=dropout_rate)
    raise ValueError(
        f"Arquitetura desconhecida: '{model_name}'. "
        "Opções válidas: 'custom_cnn', 'mobilenetv2', 'resnet50'."
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Retorna total de parâmetros e parâmetros treináveis do modelo."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}
