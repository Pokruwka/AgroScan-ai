"""
FastAPI-сервер AgroScan AI.

Запуск:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

Или из папки backend/:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
import uvicorn

from inference import ModelSingleton, run_inference


# ── Путь к файлу весов ────────────────────────────────────────────────────────
# Можно переопределить через переменную окружения MODEL_PATH
MODEL_PATH = os.getenv("MODEL_PATH", "best_model.pth")

# Максимальный размер загружаемого файла (10 МБ)
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024

# Допустимые MIME-типы изображений
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


# ── Lifespan: загрузка и выгрузка ресурсов ───────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Современный способ управления жизненным циклом приложения в FastAPI.
    Код до yield — startup, после yield — shutdown.
    """
    # STARTUP: загружаем модель один раз
    print("[Startup] Инициализация модели...")
    ModelSingleton.initialize(MODEL_PATH)
    print("[Startup] Сервер готов к работе.")

    yield  # Приложение работает здесь

    # SHUTDOWN: освобождаем ресурсы (при необходимости)
    print("[Shutdown] Завершение работы сервера.")


# ── Создание приложения ───────────────────────────────────────────────────────

app = FastAPI(
    title="AgroScan AI API",
    description="API для классификации болезней растений методами компьютерного зрения",
    version="1.0.0",
    lifespan=lifespan,
)


# ── CORS-настройки ────────────────────────────────────────────────────────────
# Разрешаем запросы с любого localhost-порта (для разработки)
# В продакшене замените allow_origins на конкретный домен фронтенда!
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:3000",   # React dev server
        "http://localhost:5173",   # Vite dev server
        "http://localhost:8080",
        "http://127.0.0.1",
        "http://127.0.0.1:5500",   # VS Code Live Server
        "null",                    # Для открытия HTML-файла напрямую (file://)
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ── Эндпоинты ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    """Проверка работоспособности сервера."""
    return {"status": "ok", "service": "AgroScan AI", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
async def health_check():
    """Расширенная проверка состояния (используется мониторингом)."""
    try:
        ModelSingleton.get_model()
        model_status = "loaded"
    except RuntimeError:
        model_status = "not_loaded"

    return {
        "status": "ok",
        "model_status": model_status,
        "model_path": MODEL_PATH,
    }


@app.post("/api/v1/scan", tags=["Inference"])
async def scan_plant(
    file: UploadFile = File(..., description="Фотография листа растения (JPEG, PNG, WebP)")
):
    """
    Основной эндпоинт классификации.

    Принимает изображение, запускает ML-инференс и возвращает:
    - название болезни (или "Healthy")
    - уверенность модели в процентах
    - подробные рекомендации по лечению/профилактике
    """

    # ── Валидация типа файла ──────────────────────────────────────────────────
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Неподдерживаемый тип файла: {file.content_type}. "
                f"Допустимые форматы: JPEG, PNG, WebP, BMP."
            ),
        )

    # ── Чтение файла в память ─────────────────────────────────────────────────
    file_bytes = await file.read()

    # Проверяем размер файла
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Файл слишком большой. Максимальный размер: 10 МБ.",
        )

    # ── Декодирование изображения ─────────────────────────────────────────────
    try:
        # BytesIO позволяет работать с байтами как с файлом — без записи на диск
        pil_image = Image.open(io.BytesIO(file_bytes))

        # Принудительно декодируем изображение, чтобы поймать ошибки сразу
        pil_image.load()

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=422,
            detail="Не удалось декодировать изображение. Файл повреждён или не является изображением.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Ошибка обработки изображения: {str(exc)}",
        )

    # ── ML-инференс ───────────────────────────────────────────────────────────
    try:
        result = run_inference(pil_image)
    except Exception as exc:
        # Логируем полную ошибку на сервере, клиенту — краткое сообщение
        print(f"[ERROR] Ошибка инференса: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Внутренняя ошибка сервера при анализе изображения. Попробуйте ещё раз.",
        )

    # ── Формирование ответа ───────────────────────────────────────────────────
    return JSONResponse(
        status_code=200,
        content={
            "status": result["status"],
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "recommendation": result["recommendation"],
        },
    )


# ── Запуск напрямую (python main.py) ─────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Автоперезагрузка при изменении кода (только для разработки)
    )