"""
Модуль инференса: загружает обученную модель и классифицирует изображение.
Может использоваться как standalone-скрипт или импортироваться в FastAPI.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path


# ── Константы ────────────────────────────────────────────────────────────────

IDX_TO_CLASS = {
    0: "Healthy",
    1: "Late Blight",
}

# Трансформации идентичны val-трансформациям из dataset.py
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(model_path: str, device: torch.device) -> nn.Module:
    """
    Загружает архитектуру MobileNetV2 и восстанавливает сохранённые веса.

    Args:
        model_path: путь к файлу best_model.pth
        device:     устройство для инференса

    Returns:
        Модель в режиме eval() на указанном устройстве.
    """
    # Воссоздаём ту же архитектуру, что использовалась при обучении
    model = models.mobilenet_v2(weights=None)  # веса загрузим из файла
    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, 2),  # 2 класса: healthy, late_blight
    )

    # Загружаем checkpoint (словарь, сохранённый в train.py)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)
    model.eval()  # Критически важно: выключает Dropout и BatchNorm-статистику

    return model


def predict(
    image_path: str,
    model: nn.Module,
    device: torch.device,
) -> dict:
    """
    Классифицирует изображение растения.

    Args:
        image_path: путь к файлу изображения
        model:      предзагруженная модель в режиме eval()
        device:     устройство (cpu / cuda)

    Returns:
        Словарь с ключами:
            - class_idx   (int):   0 или 1
            - class_name  (str):   "Healthy" или "Late Blight"
            - confidence  (float): уверенность от 0.0 до 1.0
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {image_path}")

    # Открываем и конвертируем в RGB (защита от RGBA-png и серых изображений)
    image = Image.open(path).convert("RGB")

    # Применяем pipeline трансформаций и добавляем batch-измерение
    # unsqueeze(0): [C, H, W] -> [1, C, H, W]
    tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():  # Отключаем граф автодифференцирования — экономим память
        logits = model(tensor)                          # [1, 2]
        probabilities = torch.softmax(logits, dim=1)    # [1, 2] — сумма = 1.0
        confidence, class_idx = torch.max(probabilities, dim=1)

    class_idx = class_idx.item()       # tensor -> int
    confidence = confidence.item()     # tensor -> float

    return {
        "class_idx": class_idx,
        "class_name": IDX_TO_CLASS[class_idx],
        "confidence": round(confidence, 4),
    }


def predict_from_pil(
    pil_image: Image.Image,
    model: nn.Module,
    device: torch.device,
) -> dict:
    """
    Вариант predict() для уже открытого PIL-изображения.
    Используется в FastAPI, где изображение приходит из памяти (UploadFile),
    а не с диска.

    Args:
        pil_image: объект PIL.Image.Image
        model:     предзагруженная модель
        device:    устройство

    Returns:
        Словарь с class_idx, class_name, confidence (аналогично predict())
    """
    image = pil_image.convert("RGB")
    tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, class_idx = torch.max(probabilities, dim=1)

    class_idx = class_idx.item()
    confidence = confidence.item()

    return {
        "class_idx": class_idx,
        "class_name": IDX_TO_CLASS[class_idx],
        "confidence": round(confidence, 4),
    }


# ── Запуск как standalone-скрипт ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Использование: python predict.py <путь_к_модели> <путь_к_изображению>")
        sys.exit(1)

    model_path = sys.argv[1]
    image_path = sys.argv[2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    result = predict(image_path, model, device)

    print(f"\nРезультат классификации:")
    print(f"  Класс:      {result['class_name']} (idx={result['class_idx']})")
    print(f"  Уверенность: {result['confidence'] * 100:.1f}%")