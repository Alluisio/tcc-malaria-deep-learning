"""Aquisição, validação de integridade, particionamento estratificado e DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import ExperimentConfig

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_TO_IDX = {"Uninfected": 0, "Parasitized": 1}
IDX_TO_CLASS = {0: "Saudável (Uninfected)", 1: "Parasitada (Parasitized)"}


def find_dataset_root(base_dir: Optional[Path] = None) -> Path:
    """Localiza automaticamente a pasta contendo 'Parasitized' e 'Uninfected'.

    Lida com a estrutura aninhada comum do dataset no Kaggle
    (ex.: cell_images/cell_images/Parasitized vs. cell_images/Parasitized)
    sem duplicar amostras.
    """
    candidates: List[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir))

    candidates.extend([
        Path("/kaggle/input/cell-images-for-detecting-malaria/cell_images/cell_images"),
        Path("/kaggle/input/cell-images-for-detecting-malaria/cell_images"),
        Path("data/cell_images/cell_images"),
        Path("data/cell_images"),
        Path("cell_images/cell_images"),
        Path("cell_images"),
    ])

    for cand in candidates:
        if (cand / "Parasitized").is_dir() and (cand / "Uninfected").is_dir():
            return cand

    # Busca recursiva controlada se um diretório base foi fornecido
    if base_dir is not None and Path(base_dir).exists():
        for p_dir in sorted(Path(base_dir).rglob("Parasitized")):
            parent = p_dir.parent
            if p_dir.is_dir() and (parent / "Uninfected").is_dir():
                return parent

    raise FileNotFoundError(
        "Não foi possível localizar as pastas 'Parasitized' e 'Uninfected'. "
        "Informe o caminho correto via --data-dir."
    )


def collect_and_validate_images(
    dataset_root: Path,
    verify_integrity: bool = True,
) -> Tuple[List[str], List[int], Dict[str, int]]:
    """Coleta imagens válidas e remove arquivos corrompidos ou não-imagem (ex.: Thumbs.db)."""
    image_paths: List[str] = []
    labels: List[int] = []
    stats = {
        "total_scanned": 0,
        "ignored_non_image": 0,
        "corrupted_removed": 0,
        "valid_parasitized": 0,
        "valid_uninfected": 0,
    }

    for class_name, label in CLASS_TO_IDX.items():
        class_dir = dataset_root / class_name
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            stats["total_scanned"] += 1

            if file_path.suffix.lower() not in VALID_EXTENSIONS:
                stats["ignored_non_image"] += 1
                continue

            if verify_integrity:
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                except Exception:
                    stats["corrupted_removed"] += 1
                    continue

            image_paths.append(str(file_path))
            labels.append(label)
            if label == 1:
                stats["valid_parasitized"] += 1
            else:
                stats["valid_uninfected"] += 1

    stats["total_valid"] = len(image_paths)
    return image_paths, labels, stats


def build_transforms(image_size: int = 128) -> Tuple[transforms.Compose, transforms.Compose]:
    """Cria pipelines de pré-processamento e data augmentation conforme a Metodologia."""
    train_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.RandomAffine(degrees=0, translate=(0.10, 0.10)),
        transforms.ToTensor(),  # Normaliza pixels RGB para [0, 1]
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),  # Normaliza pixels RGB para [0, 1]
    ])
    return train_transform, eval_transform


class MalariaCellDataset(Dataset):
    """Dataset PyTorch para lâminas individuais de eritrócitos."""

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = transforms.ToTensor()(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor, label


def create_stratified_splits(
    image_paths: List[str],
    labels: List[int],
    config: ExperimentConfig,
) -> Dict[str, Tuple[List[str], List[int]]]:
    """Divide a base estratificadamente em 70% treino, 15% validação e 15% teste cego."""
    temp_ratio = config.val_ratio + config.test_ratio
    x_train, x_temp, y_train, y_temp = train_test_split(
        image_paths,
        labels,
        test_size=temp_ratio,
        stratify=labels,
        random_state=config.seed,
    )

    test_share_of_temp = config.test_ratio / temp_ratio
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=test_share_of_temp,
        stratify=y_temp,
        random_state=config.seed,
    )

    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


def create_dataloaders(
    splits: Dict[str, Tuple[List[str], List[int]]],
    config: ExperimentConfig,
) -> Dict[str, DataLoader]:
    """Instancia DataLoaders reproduzíveis para treino, validação e teste."""
    train_tf, eval_tf = build_transforms(config.image_size)
    pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    datasets = {
        "train": MalariaCellDataset(*splits["train"], transform=train_tf),
        "val": MalariaCellDataset(*splits["val"], transform=eval_tf),
        "test": MalariaCellDataset(*splits["test"], transform=eval_tf),
    }

    use_persistent = config.num_workers > 0
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
        ),
    }


def save_dataset_summary(
    stats: Dict[str, int],
    splits: Dict[str, Tuple[List[str], List[int]]],
    output_path: Path,
) -> Dict[str, object]:
    """Salva estatísticas completas do dataset e das partições em JSON."""
    summary = {
        "integrity_stats": stats,
        "splits": {
            name: {
                "total": len(y),
                "parasitized": int(sum(y)),
                "uninfected": int(len(y) - sum(y)),
            }
            for name, (_, y) in splits.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
