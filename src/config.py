"""Configurações globais e hiperparâmetros padronizados do experimento."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Hiperparâmetros comuns aplicados igualmente a todas as arquiteturas."""

    seed: int = 42
    image_size: int = 128
    batch_size: int = 64
    num_workers: int = 2
    max_epochs: int = 25
    learning_rate: float = 1e-4
    early_stopping_patience: int = 5
    dropout_rate: float = 0.3

    # Particionamento estratificado (70% treino / 15% validação / 15% teste cego)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Benchmark de latência de inferência
    latency_warmup_iters: int = 50
    latency_measure_iters: int = 1000

    # Diretórios padrão
    results_dir: Path = Path("results")
    figures_dir: Path = Path("results/figures")
    metrics_dir: Path = Path("results/metrics")
    checkpoints_dir: Path = Path("checkpoints")


DEFAULT_CONFIG = ExperimentConfig()
