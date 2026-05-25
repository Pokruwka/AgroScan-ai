"""
Скрипт для подготовки датасета PlantVillage.
Берёт нужные классы, делит на train/val (80/20) и раскладывает по папкам.
Запуск: python prepare_data.py --source ./PlantVillage
"""

import os
import shutil
import random
import argparse
from pathlib import Path

def prepare_dataset(source_dir: str, output_dir: str = "./data", val_ratio: float = 0.2):
    # Ищем папки с томатами — они называются "Tomato_*" в PlantVillage
    source = Path(source_dir)
    
    # Маппинг: папки источника → наши классы
    class_mapping = {
        # Здоровые томаты
        "Tomato_healthy": "healthy",
        
        # Фитофтороз
        "Tomato_Late_blight": "late_blight",
        "Tomato__Late_blight": "late_blight",
    }
    
    random.seed(42)  # фиксируем seed для воспроизводимости
    
    stats = {"healthy": 0, "late_blight": 0}
    
    for source_folder, target_class in class_mapping.items():
        # Ищем папку в источнике (может быть в подпапке)
        found_dirs = list(source.rglob(source_folder))
        
        if not found_dirs:
            print(f"⚠️  Папка не найдена: {source_folder} — пропускаем")
            continue
            
        source_class_dir = found_dirs[0]
        print(f"Обрабатываем: {source_class_dir}")
        
        # Собираем все изображения
        images = [
            f for f in source_class_dir.iterdir()
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}
        ]
        
        if not images:
            print(f"⚠️  В папке {source_folder} нет изображений — пропускаем")
            continue
        
        # Перемешиваем и делим на train/val
        random.shuffle(images)
        split_idx = int(len(images) * (1 - val_ratio))
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Копируем файлы
        for split, img_list in [("train", train_images), ("val", val_images)]:
            dest_dir = Path(output_dir) / split / target_class
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            for img_path in img_list:
                shutil.copy2(img_path, dest_dir / img_path.name)
        
        stats[target_class] += len(images)
        print(f"  ✓ {target_class}: {len(train_images)} train, {len(val_images)} val")
    
    print(f"\n✅ Датасет готов в папке {output_dir}/")
    print(f"   Всего: healthy={stats['healthy']}, late_blight={stats['late_blight']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Папка с PlantVillage датасетом")
    parser.add_argument("--output", default="./data")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    args = parser.parse_args()
    prepare_dataset(args.source, args.output, args.val_ratio)