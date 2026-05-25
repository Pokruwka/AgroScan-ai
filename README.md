# AgroScan AI — Инструкция по запуску

## Предварительные требования
- Python 3.10+
- pip или conda
- (опционально) CUDA-совместимая GPU для ускорения обучения

---

## Шаг 1: Клонирование и создание окружения

```bash
# Клонируем репозиторий
git clone https://github.com/your-org/agroscan-ai.git
cd agroscan-ai

# Создаём изолированное виртуальное окружение
python -m venv venv

# Активируем окружение
# Linux / macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# Устанавливаем зависимости
pip install -r requirements.txt