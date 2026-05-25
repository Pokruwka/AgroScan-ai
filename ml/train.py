"""
Скрипт обучения модели классификации болезней растений.
Использует Transfer Learning на базе MobileNetV2 (лёгкая модель,
хорошо работает на мобильных устройствах и серверах без GPU).

Запуск:
    python ml/train.py --data_dir ./data --epochs 20 --batch_size 32
"""

import argparse
import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models

# Импортируем наш кастомный датасет
from dataset import PlantDiseaseDataset


def build_model(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    """
    Загружает предобученный MobileNetV2 и заменяет головной классификатор.

    Args:
        num_classes:     количество классов (2: healthy / late_blight)
        freeze_backbone: если True — замораживаем веса backbone и учим только classifier.
                         Это ускоряет обучение и предотвращает переобучение на малых датасетах.

    Returns:
        Модель с настроенным классификатором.
    """
    # weights=DEFAULT загружает актуальные предобученные веса ImageNet
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    if freeze_backbone:
        # Замораживаем все слои backbone — градиенты не будут вычисляться
        for param in model.features.parameters():
            param.requires_grad = False

    # Узнаём размер входа оригинального классификатора
    in_features = model.classifier[1].in_features  # 1280 для MobileNetV2

    # Заменяем оригинальный линейный слой на более глубокий классификатор
    # с Dropout для регуляризации (важно при малом датасете)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
        # Softmax НЕ добавляем — CrossEntropyLoss принимает logits
    )

    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """
    Один проход по train-выборке.

    Returns:
        (средний loss, accuracy в процентах)
    """
    model.train()  # Включаем BatchNorm и Dropout в режим обучения

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        # Переносим тензоры на нужное устройство (CPU или CUDA)
        images = images.to(device)
        labels = labels.to(device)

        # Обнуляем градиенты перед каждым батчем
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)           # [batch_size, num_classes]
        loss = criterion(outputs, labels) # скалярное значение loss

        # Backward pass + шаг оптимизатора
        loss.backward()
        optimizer.step()

        # Аккумулируем метрики
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, dim=1)  # индекс макс. логита
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        # Прогресс каждые 10 батчей
        if (batch_idx + 1) % 10 == 0:
            print(
                f"  Батч [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()  # Отключаем вычисление градиентов для валидации
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Валидация модели на val-выборке.

    Returns:
        (средний loss, accuracy в процентах)
    """
    model.eval()  # Отключаем Dropout, переводим BatchNorm в inference-режим

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def main(args: argparse.Namespace) -> None:
    # ── Устройство ──────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else  # Apple Silicon
        "cpu"
    )
    print(f"Используемое устройство: {device}")

    # ── Датасеты и DataLoader-ы ──────────────────────────────────────────────
    train_dataset = PlantDiseaseDataset(root_dir=args.data_dir, split="train")
    val_dataset = PlantDiseaseDataset(root_dir=args.data_dir, split="val")

    print(f"Train: {len(train_dataset)} изображений")
    print(f"Val:   {len(val_dataset)} изображений")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,            # перемешиваем train для стохастического SGD
        num_workers=args.workers, # параллельная загрузка данных
        pin_memory=(device.type == "cuda"),  # ускоряет transfer на GPU
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,           # val всегда в одном порядке
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    # ── Модель ───────────────────────────────────────────────────────────────
    model = build_model(num_classes=2, freeze_backbone=True)
    model = model.to(device)

    # ── Loss и оптимизатор ───────────────────────────────────────────────────
    # label_smoothing=0.1 — регуляризация, уменьшает overconfidence модели
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Оптимизируем только параметры с requires_grad=True (размороженные слои)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=1e-4,  # L2-регуляризация
    )

    # Cosine Annealing: плавно снижает lr от args.lr до ~0 за T_max эпох
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ── Цикл обучения ────────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("\n" + "=" * 60)
    print("Начало обучения")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nЭпоха [{epoch}/{args.epochs}]  lr={current_lr:.6f}")

        # Обучение
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Валидация
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Шаг планировщика после каждой эпохи
        scheduler.step()

        # Сохраняем историю
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start
        print(
            f"  Train — Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%\n"
            f"  Val   — Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%\n"
            f"  Время эпохи: {epoch_time:.1f}с"
        )

        # Сохраняем лучшую модель по val_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_model_weights,
                    "val_acc": best_val_acc,
                    "val_loss": val_loss,
                    "class_to_idx": PlantDiseaseDataset.CLASS_TO_IDX,
                    "idx_to_class": PlantDiseaseDataset.IDX_TO_CLASS,
                },
                args.output,
            )
            print(f"  ✓ Лучшая модель сохранена → {args.output} (val_acc={best_val_acc:.2f}%)")

    print("\n" + "=" * 60)
    print(f"Обучение завершено. Лучшая val_acc: {best_val_acc:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgroScan AI — обучение модели")
    parser.add_argument(
        "--data_dir", type=str, default="./data",
        help="Путь к директории с данными (должна содержать train/ и val/)"
    )
    parser.add_argument(
        "--output", type=str, default="best_model.pth",
        help="Путь для сохранения лучших весов модели"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    main(args)