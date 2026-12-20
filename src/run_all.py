"""Script principal que orquestra todo o pipeline experimental do TCC."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import torch

from .config import ExperimentConfig
from .dataset import (
    collect_and_validate_images,
    create_dataloaders,
    create_stratified_splits,
    find_dataset_root,
    save_dataset_summary,
)
from .evaluate import (
    collect_environment_info,
    evaluate_model,
    plot_confusion_matrices,
    plot_efficiency_tradeoff,
    plot_roc_curves,
    plot_sample_cells,
    plot_training_curves,
    save_comparison_tables,
)
from .models import build_model
from .train import set_seed, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo de CNNs para classificação de células de malária."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Caminho para a pasta contendo 'Parasitized' e 'Uninfected'.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["custom_cnn", "mobilenetv2", "resnet50"],
        help="Modelos a treinar e avaliar.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Número máximo de épocas por modelo (padrão: 25).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Tamanho do mini-batch (padrão: 64).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Pula a abertura prévia de cada imagem para acelerar reexecuções.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
    )

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_info = collect_environment_info(config.metrics_dir / "environment_info.json")
    print(f"Dispositivo selecionado: {device} | GPU: {env_info['gpu_name']}")

    dataset_root = find_dataset_root(args.data_dir)
    print(f"Dataset localizado em: {dataset_root}")

    image_paths, labels, stats = collect_and_validate_images(
        dataset_root, verify_integrity=not args.skip_verify
    )
    print(f"Imagens válidas: {stats['total_valid']} | Removidas/ignoradas: {stats['ignored_non_image'] + stats['corrupted_removed']}")

    splits = create_stratified_splits(image_paths, labels, config)
    save_dataset_summary(stats, splits, config.metrics_dir / "dataset_summary.json")
    plot_sample_cells(splits, config.figures_dir / "amostras_dataset.png")

    dataloaders = create_dataloaders(splits, config)

    histories: Dict[str, Dict[str, object]] = {}
    results: List[Dict[str, object]] = []

    for model_key in args.models:
        print(f"\n{'=' * 60}\nIniciando experimento: {model_key}\n{'=' * 60}")
        set_seed(config.seed)
        model = build_model(model_key, pretrained=True, dropout_rate=config.dropout_rate)
        ckpt_path, train_report = train_model(model_key, model, dataloaders, config, device)
        histories[model_key] = train_report

        eval_result = evaluate_model(
            model_key=model_key,
            model=model,
            checkpoint_path=ckpt_path,
            test_loader=dataloaders["test"],
            train_report=train_report,
            config=config,
            device=device,
        )
        results.append(eval_result)

    df = save_comparison_tables(results, config.metrics_dir)
    plot_training_curves(histories, config.figures_dir / "curvas_treinamento.png")
    plot_confusion_matrices(results, config.figures_dir / "matrizes_confusao.png")
    plot_roc_curves(results, config.figures_dir / "curvas_roc.png")
    plot_efficiency_tradeoff(results, config.figures_dir / "tradeoff_eficiencia.png")

    print("\n=== TABELA COMPARATIVA FINAL ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
