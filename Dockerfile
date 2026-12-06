FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Hugging Face Spaces ejecuta el contenedor con el usuario 1000.
RUN useradd --create-home --uid 1000 appuser
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY models ./models

USER appuser
EXPOSE 7860

# Render define PORT; Hugging Face Spaces usa 7860.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
