"""Rotinas de treinamento reproduzível com Adam, BCEWithLogitsLoss e Early Stopping."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import ExperimentConfig


def set_seed(seed: int = 42) -> None:
    """Fixa todas as sementes aleatórias para máxima reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> Tuple[float, float]:
    """Executa uma época de treino (se optimizer != None) ou validação."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            preds = (torch.sigmoid(logits) >= 0.5).float()
            total_correct += (preds == targets).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def train_model(
    model_key: str,
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    config: ExperimentConfig,
    device: torch.device,
) -> Tuple[Path, Dict[str, object]]:
    """Treina um modelo com Early Stopping baseado na perda de validação."""
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.checkpoints_dir / f"best_{model_key}.pth"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.perf_counter()

    epoch_bar = tqdm(range(1, config.max_epochs + 1), desc=f"Treinando {model_key}")
    for epoch in epoch_bar:
        train_loss, train_acc = run_epoch(
            model, dataloaders["train"], criterion, device, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_acc = run_epoch(
            model, dataloaders["val"], criterion, device, optimizer=None, scaler=None
        )

        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_acc"].append(round(val_acc, 6))

        epoch_bar.set_postfix(
            tr_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_acc * 100:.2f}%",
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.early_stopping_patience:
                print(
                    f"[{model_key}] Early Stopping acionado na época {epoch} "
                    f"(melhor val_loss={best_val_loss:.4f} na época {best_epoch})."
                )
                break

    total_train_time_s = time.perf_counter() - start_time
    train_report = {
        "model_key": model_key,
        "best_epoch": best_epoch,
        "epochs_executed": len(history["train_loss"]),
        "best_val_loss": round(best_val_loss, 6),
        "total_train_time_s": round(total_train_time_s, 2),
        "history": history,
    }

    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    history_path = config.metrics_dir / f"history_{model_key}.json"
    history_path.write_text(json.dumps(train_report, indent=2, ensure_ascii=False), encoding="utf-8")

    return checkpoint_path, train_report
