"""Avaliação diagnóstica, benchmark de latência e geração de figuras em 300 DPI."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .models import count_parameters

MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "resnet50": "ResNet-50",
}

MODEL_COLORS = {
    "custom_cnn": "#1f4e79",
    "mobilenetv2": "#2e8b57",
    "resnet50": "#c0392b",
}


def collect_environment_info(output_path: Path) -> Dict[str, object]:
    """Registra hardware e versões de software para reprodutibilidade científica."""
    info: Dict[str, object] = {
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


@torch.no_grad()
def predict_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Executa inferência no conjunto de teste cego retornando rótulos e probabilidades."""
    model.eval()
    y_true: List[np.ndarray] = []
    y_prob: List[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        y_prob.append(probs)
        y_true.append(targets.numpy())

    return np.concatenate(y_true).astype(int), np.concatenate(y_prob)


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    device: torch.device,
    image_size: int = 128,
    warmup_iters: int = 50,
    measure_iters: int = 1000,
) -> Tuple[float, float]:
    """Mede latência média e desvio padrão por imagem (ms) sobre 1.000 iterações."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    for _ in range(warmup_iters):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings_ms: List[float] = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def evaluate_model(
    model_key: str,
    model: nn.Module,
    checkpoint_path: Path,
    test_loader: DataLoader,
    train_report: Dict[str, object],
    config: ExperimentConfig,
    device: torch.device,
) -> Dict[str, object]:
    """Carrega o melhor checkpoint e calcula todas as métricas clínicas e computacionais."""
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)

    y_true, y_prob = predict_test_set(model, test_loader, device)
    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_roc = float(roc_auc_score(y_true, y_prob))

    lat_mean_ms, lat_std_ms = measure_inference_latency(
        model,
        device=device,
        image_size=config.image_size,
        warmup_iters=config.latency_warmup_iters,
        measure_iters=config.latency_measure_iters,
    )

    params = count_parameters(model)
    size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)

    return {
        "model_key": model_key,
        "model_label": MODEL_LABELS.get(model_key, model_key),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_sensitivity": float(recall_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "specificity": float(specificity),
        "f1_score": float(f1_score(y_true, y_pred)),
        "auc_roc": auc_roc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "latency_mean_ms": round(lat_mean_ms, 4),
        "latency_std_ms": round(lat_std_ms, 4),
        "model_size_mb": round(size_mb, 2),
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "best_epoch": int(train_report["best_epoch"]),
        "epochs_executed": int(train_report["epochs_executed"]),
        "total_train_time_s": float(train_report["total_train_time_s"]),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def plot_sample_cells(
    splits: Dict[str, Tuple[List[str], List[int]]],
    output_path: Path,
) -> None:
    """Gera grade 2x4 com amostras reais de eritrócitos saudáveis e parasitados."""
    paths, labels = splits["train"]
    parasitized = [p for p, y in zip(paths, labels) if y == 1][:4]
    uninfected = [p for p, y in zip(paths, labels) if y == 0][:4]

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), dpi=300)
    for col, img_path in enumerate(parasitized):
        with Image.open(img_path) as im:
            axes[0, col].imshow(im.convert("RGB"))
        axes[0, col].set_title(f"Parasitada #{col + 1}", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

    for col, img_path in enumerate(uninfected):
        with Image.open(img_path) as im:
            axes[1, col].imshow(im.convert("RGB"))
        axes[1, col].set_title(f"Saudável #{col + 1}", fontsize=10, fontweight="bold")
        axes[1, col].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    histories: Dict[str, Dict[str, object]],
    output_path: Path,
) -> None:
    """Plota curvas de perda (Loss) e acurácia de validação por época."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    for model_key, report in histories.items():
        hist = report["history"]
        epochs = range(1, len(hist["train_loss"]) + 1)
        label = MODEL_LABELS.get(model_key, model_key)
        color = MODEL_COLORS.get(model_key, None)

        axes[0].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.55, color=color, label=f"{label} (Treino)")
        axes[0].plot(epochs, hist["val_loss"], linewidth=2.2, color=color, label=f"{label} (Validação)")

        axes[1].plot(epochs, [a * 100 for a in hist["train_acc"]], linestyle="--", alpha=0.55, color=color, label=f"{label} (Treino)")
        axes[1].plot(epochs, [a * 100 for a in hist["val_acc"]], linewidth=2.2, color=color, label=f"{label} (Validação)")

    axes[0].set_title("Evolução da Perda (Binary Cross-Entropy)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda (Loss)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Evolução da Acurácia (%)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia (%)")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    results: List[Dict[str, object]],
    output_path: Path,
) -> None:
    """Plota matrizes de confusão lado a lado dos 3 modelos no conjunto de teste cego."""
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4.2), dpi=300)
    if len(results) == 1:
        axes = [axes]

    class_names = ["Saudável\n(Negativo)", "Parasitada\n(Positivo)"]
    for ax, res in zip(axes, results):
        cm_dict = res["confusion_matrix"]
        matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{res['model_label']}\n(Acurácia: {res['accuracy'] * 100:.2f}%)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Classe Predita")
        ax.set_ylabel("Classe Real")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    results: List[Dict[str, object]],
    output_path: Path,
) -> None:
    """Plota Curvas ROC comparativas e valores de AUC."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)

    for res in results:
        key = res["model_key"]
        fpr = res["roc_curve"]["fpr"]
        tpr = res["roc_curve"]["tpr"]
        ax.plot(
            fpr,
            tpr,
            linewidth=2.3,
            color=MODEL_COLORS.get(key, None),
            label=f"{res['model_label']} (AUC = {res['auc_roc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Classificador Aleatório (AUC = 0,50)")
    ax.set_title("Curvas ROC Comparativas no Conjunto de Teste Cego", fontsize=11, fontweight="bold")
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([0.0, 1.01])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_tradeoff(
    results: List[Dict[str, object]],
    output_path: Path,
) -> None:
    """Plota o compromisso entre F1-Score, Latência de Inferência (ms) e Tamanho (MB)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    labels = [r["model_label"] for r in results]
    colors = [MODEL_COLORS.get(r["model_key"], "#1f4e79") for r in results]
    latencies = [r["latency_mean_ms"] for r in results]
    f1s = [r["f1_score"] * 100 for r in results]
    sizes = [r["model_size_mb"] for r in results]

    # Painel 1: Dispersão Latência vs F1-Score (tamanho da bolha proporcional ao tamanho em MB)
    x_pad = max(1.5, (max(latencies) - min(latencies)) * 0.22)
    y_pad = max(0.25, (max(f1s) - min(f1s)) * 0.28)
    axes[0].set_xlim(min(latencies) - x_pad * 0.45, max(latencies) + x_pad * 0.65)
    axes[0].set_ylim(min(f1s) - y_pad * 0.65, max(f1s) + y_pad * 0.85)

    for idx, (lbl, col, lat, f1_val, sz) in enumerate(zip(labels, colors, latencies, f1s, sizes)):
        bubble_size = 140 + (sz / max(sizes)) * 420
        axes[0].scatter(
            lat,
            f1_val,
            s=bubble_size,
            color=col,
            alpha=0.88,
            edgecolors="black",
            linewidth=1.2,
        )
        # Posicionamento inteligente para evitar sobreposição com bordas e título
        if lat == min(latencies):
            xytext, ha = (14, 14), "left"
        elif f1_val == max(f1s):
            xytext, ha = (-18, -28), "right"
        else:
            xytext, ha = (-16, 14), "right"
        axes[0].annotate(
            f"{lbl}\n({f1_val:.2f}% | {lat:.2f} ms)",
            (lat, f1_val),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75),
        )

    # Legenda com marcadores de tamanho uniforme para visual limpo
    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w", label=f"{lbl} ({sz:.2f} MB)",
            markerfacecolor=col, markeredgecolor="black", markersize=8
        )
        for lbl, col, sz in zip(labels, colors, sizes)
    ]
    axes[0].set_title("Compromisso: F1-Score vs. Latência de Inferência", fontsize=10.5, fontweight="bold", pad=10)
    axes[0].set_xlabel("Latência Média por Imagem (ms) — Menor é melhor")
    axes[0].set_ylabel("F1-Score (%) — Maior é melhor")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(handles=handles, fontsize=8.5, loc="lower right", frameon=True)

    # Painel 2: Barras de Tamanho do Modelo em Disco (MB)
    bars = axes[1].bar(labels, sizes, color=colors, edgecolor="black", linewidth=0.8, width=0.52)
    for bar, sz in zip(bars, sizes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sizes) * 0.02, f"{sz:.2f} MB", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    axes[1].set_title("Tamanho Físico do Modelo Compilado (MB)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Espaço em Disco (MB)")
    axes[1].set_ylim(0, max(sizes) * 1.18)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_comparison_tables(
    results: List[Dict[str, object]],
    metrics_dir: Path,
) -> pd.DataFrame:
    """Exporta tabela comparativa final em CSV e JSON limpo."""
    rows = []
    clean_json = []
    for r in results:
        rows.append({
            "Arquitetura": r["model_label"],
            "Acurácia (%)": round(r["accuracy"] * 100, 2),
            "Sensibilidade/Recall (%)": round(r["recall_sensitivity"] * 100, 2),
            "Precisão (%)": round(r["precision"] * 100, 2),
            "Especificidade (%)": round(r["specificity"] * 100, 2),
            "F1-Score (%)": round(r["f1_score"] * 100, 2),
            "AUC-ROC": round(r["auc_roc"], 4),
            "VP": r["confusion_matrix"]["tp"],
            "VN": r["confusion_matrix"]["tn"],
            "FP": r["confusion_matrix"]["fp"],
            "FN": r["confusion_matrix"]["fn"],
            "Latência Média (ms)": r["latency_mean_ms"],
            "Desvio Latência (ms)": r["latency_std_ms"],
            "Tamanho (MB)": r["model_size_mb"],
            "Parâmetros Totais": r["total_params"],
            "Melhor Época": r["best_epoch"],
            "Tempo de Treino (s)": r["total_train_time_s"],
        })
        item = {k: v for k, v in r.items() if k != "roc_curve"}
        clean_json.append(item)

    df = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(metrics_dir / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    (metrics_dir / "comparison_summary.json").write_text(
        json.dumps(clean_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df
