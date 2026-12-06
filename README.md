---
title: Clasificador CIFAR-10
emoji: 🖼️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
---

# Clasificador CIFAR-10

API e interfaz web para un MobileNetV2 en ONNX (FastAPI + ONNX Runtime, sin TensorFlow).

## Uso local (Python 3.12+)

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Interfaz en <https://evaluacion4-cifar10.onrender.com> y documentación de la API en `/docs`. Pruebas: `pytest`.

## API

| Endpoint | Descripción |
|---|---|
| `GET /` | Interfaz web |
| `GET /health` | `{"status": "ok", "model_version": "v1.0-onnx-fp32"}` |
| `POST /predict` | Imagen en el campo `file` (multipart/form-data) |

```bash
curl -F "file=@foto.jpg" http://localhost:8000/predict
```

```json
{
  "clase_predicha": "gato",
  "confianza": 0.91,
  "top_3": [
    {"clase": "gato", "confianza": 0.91},
    {"clase": "perro", "confianza": 0.06},
    {"clase": "rana", "confianza": 0.01}
  ],
  "latencia_ms": 8.4
}
```

`latencia_ms` incluye validación, preprocesamiento e inferencia, no la subida.

| Error | Causa |
|---|---|
| 400 | Archivo ausente, vacío o corrupto |
| 413 | Más de 5 MB o de 25 megapíxeles |
| 415 | No es JPEG, PNG ni WEBP |

Las imágenes se procesan solo en memoria.

## Despliegue

- **Render**: New → Web Service → conecta el repositorio (detecta el `Dockerfile`). Health check: `/health`.
- **Hugging Face Spaces**: crea un Space de tipo Docker y sube el proyecto. La cabecera de este
  README ya lo configura. Usa la CLI, porque un `git push` normal puede rechazar el `.onnx` por ser binario:

  ```bash
  hf upload USUARIO/NOMBRE_SPACE . . --repo-type space --exclude ".venv/*"
  ```
