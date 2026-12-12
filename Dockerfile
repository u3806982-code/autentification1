ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MODEL_ROOT=/models

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

# Модели скачиваются при сборке и входят в образ: демонстрация работает офлайн.
COPY scripts/fetch_models.py scripts/fetch_models.py
RUN python scripts/fetch_models.py && rm -f /models/models/*.zip

COPY app app
COPY cad_stub cad_stub
COPY config config

RUN useradd --system --uid 10001 svc && chown -R svc /srv /models
USER svc
EXPOSE 8000 8100
CMD ["uvicorn", "app.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
