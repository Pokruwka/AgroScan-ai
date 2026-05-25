"""
Кастомный Dataset для загрузки изображений болезней растений.
Поддерживает аугментацию для условий плохой освещённости в теплицах.
"""

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PlantDiseaseDataset(Dataset):
    """
    Ожидаемая структура папки data/:
        data/
            train/
                healthy/       <- класс 0
                late_blight/   <- класс 1
            val/
                healthy/
                late_blight/
    """

    # Маппинг имён папок -> числовые метки
    CLASS_TO_IDX = {
        "healthy": 0,
        "late_blight": 1,
    }

    # Человекочитаемые названия классов (используются в predict.py и API)
    IDX_TO_CLASS = {
        0: "Healthy",
        1: "Late Blight",
    }

    def __init__(self, root_dir: str, split: str = "train"):
        """
        Args:
            root_dir: путь к корневой папке датасета (например, './data')
            split:    'train' или 'val'
        """
        self.root_dir = os.path.join(root_dir, split)
        self.split = split
        self.samples = []  # список кортежей (путь_к_файлу, метка)

        # Рекурсивно собираем все изображения из подпапок
        for class_name, label in self.CLASS_TO_IDX.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(
                    f"Папка класса не найдена: {class_dir}\n"
                    f"Убедитесь, что структура данных соответствует документации."
                )
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.samples.append(
                        (os.path.join(class_dir, fname), label)
                    )

        if len(self.samples) == 0:
            raise RuntimeError(
                f"В директории {self.root_dir} не найдено ни одного изображения."
            )

        # Трансформации: train — с аугментацией, val — только нормализация
        self.transform = self._build_transform(split)

    def _build_transform(self, split: str) -> transforms.Compose:
        """
        Строит pipeline трансформаций.

        Аугментации для train специально подобраны под условия теплиц:
        - ColorJitter: компенсирует неравномерное освещение ламп и тени
        - RandomRotation: листья могут быть повёрнуты в любую сторону
        - RandomHorizontalFlip + RandomVerticalFlip: нет «правильной» ориентации
        - GaussianBlur: имитирует запотевание объектива смартфона
        """
        # Нормализация по статистике ImageNet — стандарт для Transfer Learning
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]

        if split == "train":
            return transforms.Compose([
                # Ресайз с небольшим запасом, затем случайная обрезка до 224
                transforms.Resize(256),
                transforms.RandomCrop(224),

                # Геометрические аугментации
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=30),

                # Цветовые аугментации для плохого освещения теплицы
                # brightness: перепады яркости ламп
                # contrast:   тени от конструкций теплицы
                # saturation: цветовой баланс при разных типах ламп
                # hue:        небольшой сдвиг цвета при старых лампах
                transforms.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.3,
                    hue=0.1,
                ),

                # Имитация расфокуса смартфона в теплице
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),

                # Случайное стирание части изображения (имитация листьев друг на друге)
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
            ])
        else:
            # val/test: только приведение к стандартному формату, без случайностей
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]

        # Открываем изображение и конвертируем в RGB
        # (PNG могут быть RGBA, JPEG иногда приходят в оттенках серого)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, label