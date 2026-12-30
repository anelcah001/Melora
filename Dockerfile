FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY melora_api ./melora_api
COPY web ./web
RUN pip install --no-cache-dir ".[ai-speech]"
EXPOSE 8000
CMD ["sh", "-c", "uvicorn melora_api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
