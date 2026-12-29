"""Lightweight 1D CNN for tabular multi-class network intrusion detection.

Architecture cleanly separates:
  - self.feature_extractor: shared Conv1D + BN + ReLU + Pooling + projection layers
  - self.classifier: final Linear(fc_hidden_dim, num_classes) classification head

Keeping the classification head isolated ensures stable output class ordering and
cleanly supports parameter-level inspection in subsequent phases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class FedGuardCNN1D(nn.Module):
    """Lightweight 1D CNN producing raw logits of shape [batch_size, num_classes]."""

    def __init__(
        self,
        num_features: int = 69,
        num_classes: int = 7,
        conv_channels: tuple[int, ...] | list[int] = (32, 64, 64),
        kernel_size: int = 3,
        adaptive_pool_output_size: int = 4,
        fc_hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError(f"num_features must be > 0, got {num_features}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        if len(conv_channels) < 1:
            raise ValueError("conv_channels must contain at least one channel count.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size should be a positive odd integer, got {kernel_size}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.config: dict[str, Any] = {
            "num_features": int(num_features),
            "num_classes": int(num_classes),
            "conv_channels": [int(c) for c in conv_channels],
            "kernel_size": int(kernel_size),
            "adaptive_pool_output_size": int(adaptive_pool_output_size),
            "fc_hidden_dim": int(fc_hidden_dim),
            "dropout": float(dropout),
        }

        padding = kernel_size // 2
        layers: list[nn.Module] = []
        in_ch = 1
        cur_len = num_features
        for i, out_ch in enumerate(self.config["conv_channels"]):
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            # Apply MaxPool1d(2) on earlier blocks while sequence length stays >= 4
            if i < len(self.config["conv_channels"]) - 1 and cur_len >= 4:
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
                cur_len = cur_len // 2
            in_ch = out_ch

        layers.append(nn.AdaptiveAvgPool1d(output_size=adaptive_pool_output_size))
        layers.append(nn.Flatten(start_dim=1))
        layers.append(nn.Linear(in_ch * adaptive_pool_output_size, fc_hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(p=dropout))

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(fc_hidden_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Accept [B, F] or [B, 1, F] tensor and return shared representation [B, fc_hidden_dim]."""
        if x.ndim == 2:
            if x.shape[1] != self.config["num_features"]:
                raise ValueError(
                    f"Expected {self.config['num_features']} input features, got {x.shape[1]}"
                )
            x = x.unsqueeze(1)
        elif x.ndim == 3:
            if x.shape[1] != 1 or x.shape[2] != self.config["num_features"]:
                raise ValueError(
                    f"Expected shape [B, 1, {self.config['num_features']}], got {tuple(x.shape)}"
                )
        else:
            raise ValueError(f"Expected 2D [B, F] or 3D [B, 1, F] input, got shape {tuple(x.shape)}")
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits of shape [B, num_classes]."""
        feats = self.extract_features(x)
        return self.classifier(feats)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        fe_total = sum(p.numel() for p in self.feature_extractor.parameters())
        cls_total = sum(p.numel() for p in self.classifier.parameters())
        return {
            "total": int(total),
            "trainable": int(trainable),
            "feature_extractor": int(fe_total),
            "classifier_head": int(cls_total),
        }

    def feature_extractor_state_keys(self) -> list[str]:
        return [k for k in self.state_dict().keys() if k.startswith("feature_extractor.")]

    def classifier_state_keys(self) -> list[str]:
        return [k for k in self.state_dict().keys() if k.startswith("classifier.")]


def build_model_from_config(model_cfg: dict[str, Any]) -> FedGuardCNN1D:
    return FedGuardCNN1D(
        num_features=int(model_cfg["num_features"]),
        num_classes=int(model_cfg["num_classes"]),
        conv_channels=list(model_cfg["conv_channels"]),
        kernel_size=int(model_cfg["kernel_size"]),
        adaptive_pool_output_size=int(model_cfg["adaptive_pool_output_size"]),
        fc_hidden_dim=int(model_cfg["fc_hidden_dim"]),
        dropout=float(model_cfg["dropout"]),
    )


def save_checkpoint(
    path: Path | str,
    model: FedGuardCNN1D,
    class_names: list[str],
    feature_columns: list[str],
    epoch: int,
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": dict(model.config),
        "class_names": list(class_names),
        "feature_columns": list(feature_columns),
        "epoch": int(epoch),
        "metrics": dict(metrics),
    }
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, dest)
    return dest


def load_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[FedGuardCNN1D, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model_from_config(ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
